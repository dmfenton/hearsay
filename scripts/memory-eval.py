"""Scores what notes add: the same made-up questions with and without them.

    uv run python scripts/memory-eval.py [--set work|hard|memory] [--count 120] [--notes FILE]

The answering model first reads every made-up chat and writes its notes (`hearsay.crawl`), which
--notes keeps, so another run only answers. Then each arm answers the same questions:

    none    as Hearsay does today
    search  notes only help find messages
    people  notes only say who people are and add messages from other chats
    both    all of it, as `hearsay ask` does once `hearsay remember` has run

--search-only skips the answers and counts the questions whose needed messages were all shown.
"""

from __future__ import annotations

import argparse
import importlib
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from loose import loose_judge, loose_worlds
from made_up import SETS, judge, worlds

from hearsay import answer, engine, notes, paths
from hearsay.crawl import crawl
from hearsay.evaluate import synthetic
from hearsay.feed import Chat
from hearsay.meaning import Index, LiteRtEmbedder
from hearsay.model import DEFAULT_MODEL
from hearsay.notes import Memory
from hearsay.rank import Ranker

ARMS = ("none", "search", "people", "both")
OUTCOMES = ("right", "unclear", "wrong", "not found")
type World = tuple[datetime, tuple[Chat, ...]]


class Shown:
    """Stands in for the model: keeps what it was shown, and counts whether that was enough."""

    def __init__(self) -> None:
        self.prompt = ""

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        self.prompt = messages[-1]["content"]
        return '{"changes": "", "answer": "shown"}'

    def close(self) -> None:
        pass


def before(chats: Sequence[Chat], cut: str | None) -> list[Chat]:
    """The messages up to a world's cut-off, so that notes can be older than the texts."""
    if cut is None:
        return list(chats)
    moment = datetime.fromisoformat(cut)
    early = (replace(c, messages=tuple(m for m in c.messages if m.at <= moment)) for c in chats)
    return [c for c in early if c.messages]


def take_notes(
    documents: Sequence[dict[str, Any]], made: Sequence[World], model_id: str, folder: Path
) -> list[Memory]:
    """One memory a world, saved as it goes; a world already saved is not read again."""
    files = [folder / f"{number}.json" for number in range(len(made))]
    missing = [n for n, file in enumerate(files) if not file.exists()]
    if missing:
        model = engine.load(model_id)
        started = time.monotonic()
        total: Counter[str] = Counter()
        for number in missing:
            chats = before(made[number][1], documents[number].get("notes_until"))
            memory, tally = crawl(model, chats, Memory())
            notes.save(memory, files[number], model_id)
            for name in ("calls", "messages", "kept", "dropped", "unreadable"):
                total[name] += getattr(tally, name)
        model.close()
        seconds = time.monotonic() - started
        print(f"notes: {dict(total)}, {seconds:.0f} s, {seconds / total['calls']:.1f} s a call")
    return [notes.load(file, model_id) for file in files]


def rank(
    documents: Sequence[dict[str, Any]],
    made: Sequence[World],
    memories: Sequence[Memory],
    *,
    labelled: bool,
) -> list[list[Ranker]]:
    embedder = LiteRtEmbedder(paths.compiled())
    ranked = []
    with TemporaryDirectory() as scratch:
        for number, (_, chats) in enumerate(made):
            memory = memories[number]
            seen = memory.labelled(chats) if labelled else chats
            index = Index(Path(scratch) / f"{number}.npz")
            index.add(seen, embedder, float("inf"))
            asked = [case["question"] for case in documents[number]["cases"]]
            if labelled:
                asked = [memory.question(question, chats) for question in asked]
            ranked.append([index.ranker(question, seen, embedder) for question in asked])
    embedder.close()
    return ranked


def _shown(model: Shown, case: dict[str, Any]) -> str:
    seen = model.prompt.split("\n\nQuestion: ")[0]
    model.prompt = ""
    return "right" if all(" ".join(n.split()) in seen for n in case["needs"]) else "not found"


def report(rows: Sequence[dict[str, Any]], arms: Sequence[str]) -> None:
    print(f"\n{'right, by kind':26}{''.join(f'{arm:>9}' for arm in arms)}")
    kinds = list(dict.fromkeys(row["kind"] for row in rows))
    for kind in kinds:
        mine = [row for row in rows if row["kind"] == kind]
        right = (sum(row[arm]["outcome"] == "right" for row in mine) for arm in arms)
        print(f"{kind:26}{''.join(f'{n:>9}' for n in right)}   of {len(mine)}")
    for outcome in OUTCOMES:
        counts = (sum(row[arm]["outcome"] == outcome for row in rows) for arm in arms)
        print(f"{'all: ' + outcome:26}{''.join(f'{n:>9}' for n in counts)}   of {len(rows)}")
    for arm in arms:
        seconds = sorted(row[arm]["seconds"] for row in rows)
        print(f"{arm}: median {seconds[len(seconds) // 2]:.1f} s a question")
        if arm != "none" and "none" in arms:
            pairs = [(r["none"]["outcome"] == "right", r[arm]["outcome"] == "right") for r in rows]
            won, lost = pairs.count((False, True)), pairs.count((True, False))
            print(f"  against none: {won} gained, {lost} lost")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=[*SETS, "loose", "busy"], default="work")
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--notes", type=Path, help="a folder to keep the notes in between runs")
    parser.add_argument("--show", action="store_true", help="print each question an arm changed")
    parser.add_argument("--search-only", action="store_true", help="no answers, see above")
    parser.add_argument("--cpu", action="store_true", help="for a machine with no Apple GPU")
    args = parser.parse_args()
    if args.cpu:
        lm: Any = importlib.import_module("litert_lm")
        lm.Backend.GPU = lm.Backend.CPU
    if args.set.startswith("held") and args.show:
        parser.error("the held set shows totals only")
    documents = (
        loose_worlds(args.count, args.seed, busy=args.set == "busy")
        if args.set in ("loose", "busy")
        else worlds(args.count, args.seed, args.set)
    )
    judging = loose_judge if args.set in ("loose", "busy") else judge
    made = [synthetic(document) for document in documents]
    with TemporaryDirectory() as scratch:
        root = args.notes or Path(scratch)
        folder = root / f"{args.set}-{args.seed}-{args.model.rsplit('/', 1)[-1]}-v{notes.VERSION}"
        folder.mkdir(parents=True, exist_ok=True)
        memories = (
            [Memory()] * len(made)
            if args.arms == ["none"]
            else take_notes(documents, made, args.model, folder)
        )
    plain = rank(documents, made, memories, labelled=False)
    labelled = rank(documents, made, memories, labelled=True)
    model = Shown() if args.search_only else engine.load(args.model)
    rows: list[dict[str, Any]] = []
    for number, (now, chats) in enumerate(made):
        for place, case in enumerate(documents[number]["cases"]):
            row: dict[str, Any] = {"kind": case["kind"], "question": case["question"]}
            for arm in args.arms:
                ranker = (labelled if arm in ("search", "both") else plain)[number][place]
                started = time.monotonic()
                said = answer.ask(
                    model,
                    chats,
                    case["question"],
                    now=now,
                    ranker=ranker,
                    memory=memories[number] if arm in ("people", "both") else None,
                ).answer
                row[arm] = {
                    "answer": said,
                    "outcome": _shown(model, case)
                    if isinstance(model, Shown)
                    else judging(case, said),
                    "seconds": time.monotonic() - started,
                }
            rows.append(row)
            if args.show and any(row[arm]["outcome"] != "right" for arm in args.arms):
                print(f"{row['kind']}\n  Q {row['question']}\n  needs {case['needs']}")
                for arm in args.arms:
                    print(f"  {arm}: {row[arm]['outcome']}: {row[arm]['answer']}", flush=True)
    model.close()
    report(rows, args.arms)


if __name__ == "__main__":
    main()
