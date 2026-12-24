"""Scores Hearsay on hundreds of made-up questions, by the kind of trap each one sets.

    uv run python scripts/big-eval.py [--set work|hard|memory|near|loose|busy|by-hand] [--show]

For every miss it says whether search failed to find the message or the model misread it, since
only the second kind could improve by training the model. The held sets are for the final comparison
of finished versions: they print totals only, so nobody tunes on it.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from by_hand import by_hand, by_hand_judge
from loose import loose_judge, loose_worlds, stray_yes_no
from loose_held import HELD_LOOSE
from made_up import SETS, judge, worlds
from made_up_words import HELD
from near_miss import near_judge, near_worlds
from near_miss_held import HELD_NEAR

from hearsay import answer, engine, paths
from hearsay.evaluate import synthetic
from hearsay.feed import Chat
from hearsay.look import Look
from hearsay.meaning import Index, LiteRtEmbedder
from hearsay.model import DEFAULT_MODEL
from hearsay.rank import Ranker


def found(
    model: answer.ChatModel,
    chats: Sequence[Chat],
    ranker: Ranker,
    case: dict[str, Any],
    now: datetime,
    steps: int,
) -> bool:
    """Every message that settles the question was in an excerpt the model read; it reads the
    second one only when the first says nothing."""
    look = Look(chats, ranker)
    read = 0
    for show in (look.first, look.second):
        if read < steps and show(case["question"]):
            read += 1
            answer.prompt(model, look, case["question"], now)  # leaves out what does not fit
            text = "\n".join(c.messages[i].text for c, rows in look.shown for i in rows)
            if all(need in text for need in case["needs"]):
                return True
    return False


def _judge(case: dict[str, Any], said: str) -> str:
    if case["verdict"] == "by hand":
        return by_hand_judge(case, said)
    if case["verdict"] == "loose":
        return loose_judge(case, said)
    return near_judge(case, said) if case.get("near") else judge(case, said)


def report(rows: Sequence[dict[str, Any]]) -> None:
    columns = ("right", "unclear", "wrong", "not found")
    print(f"\n{'kind':26}{''.join(f'{c:>11}' for c in columns)}{'search missed':>15}")
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    for kind in [*kinds, "all"]:
        mine = [r for r in rows if kind in (r["kind"], "all")]
        counts = Counter(r["outcome"] for r in mine)
        missed = sum(not r["found"] for r in mine)
        line = "".join(f"{counts[c]:>11}" for c in columns)
        print(f"{kind:26}{line}{missed:>15}   of {len(mine)}")
    bad = [r for r in rows if r["outcome"] in ("wrong", "not found")]
    print(f"\nmisses: {len(bad)}, of which search missed: {sum(not r['found'] for r in bad)}")
    stray = sum(stray_yes_no(r["question"], r["answer"]) for r in rows)
    print(f"open questions answered with a stray yes or no: {stray}")
    for reworded in (False, True):
        mine = [r for r in rows if r["reworded"] is reworded]
        right = sum(r["outcome"] == "right" for r in mine)
        print(f"{'reworded' if reworded else 'same words'}: {right} right of {len(mine)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    names = [*SETS, "near", "held-near", "loose", "busy", "held-loose", "by-hand"]
    parser.add_argument("--set", choices=names, default="work")
    parser.add_argument("--count", type=int, default=300, help="by-hand always runs all 122")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--show", action="store_true", help="print every answer not right")
    parser.add_argument("--save", type=Path, help="write each question's outcome as JSON")
    parser.add_argument("--cpu", action="store_true", help="for a machine with no Apple GPU")
    args = parser.parse_args()
    if args.cpu:
        lm: Any = importlib.import_module("litert_lm")
        lm.Backend.GPU = lm.Backend.CPU
    if args.set.startswith("held") and (args.show or args.save):
        parser.error("the held set shows totals only")
    if args.set == "near":
        documents = near_worlds(args.count, args.seed)
    elif args.set == "held-near":
        documents = near_worlds(args.count, args.seed, HELD_NEAR, HELD)
    elif args.set in ("loose", "busy"):
        documents = loose_worlds(args.count, args.seed, busy=args.set == "busy")
    elif args.set == "held-loose":
        documents = loose_worlds(args.count, args.seed, HELD_LOOSE, HELD)
    elif args.set == "by-hand":
        documents = [by_hand()]
    else:
        documents = worlds(args.count, args.seed, args.set)
    made = [synthetic(d) for d in documents]
    embedder = LiteRtEmbedder(paths.compiled())
    ranked: list[list[Ranker]] = []
    with TemporaryDirectory() as scratch:
        for number, (document, (_, chats)) in enumerate(zip(documents, made, strict=True)):
            index = Index(Path(scratch) / f"{number}.npz")
            index.add(chats, embedder, float("inf"))
            ranked.append([index.ranker(c["question"], chats, embedder) for c in document["cases"]])
    embedder.close()
    model = engine.load(args.model)
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for document, (now, chats), rankers in zip(documents, made, ranked, strict=True):
        for case, ranker in zip(document["cases"], rankers, strict=True):
            result = answer.ask(model, chats, case["question"], now=now, ranker=ranker)
            said = result.answer
            row = {
                "kind": case["kind"],
                "question": case["question"],
                "reworded": case["reworded"],
                "needs": case["needs"],
                "answer": said,
                "outcome": _judge(case, said),
                "found": found(model, chats, ranker, case, now, result.steps),
            }
            rows.append(row)
            if args.show and row["outcome"] != "right":
                where = "" if row["found"] else " (search missed)"
                print(f"{row['kind']}: {row['outcome']}{where}\n  Q {row['question']}")
                print(f"  A {said}\n  needs {row['needs']}", flush=True)
    model.close()
    report(rows)
    print(f"{(time.monotonic() - started) / len(rows):.1f} s a question")
    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
