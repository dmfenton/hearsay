"""How often search puts the needed message in the excerpt, by words alone and with meaning.

    uv run python scripts/search-eval.py [--weights embeddinggemma.litertlm] [--misses]

`reworded.json` asks in other words than the texts use; the scored sets, whose questions mostly
share words with the answer, show whether meaning makes them worse.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from hearsay.brief import Line
from hearsay.evaluate import SETS, cases, synthetic
from hearsay.feed import Chat
from hearsay.meaning import QUERY, LiteRtEmbedder, MeaningRanker, Vector, passages, standouts
from hearsay.rank import Ranker
from hearsay.tools import TextTools

# The sets whose chats `reworded.json` was written against.
POOL = SETS[:4]

type Vectors = dict[str, Sequence[Vector]]
type RankerFor = Callable[[str], Ranker | None]
WEIGHTS = (0.5, 1.0, 1.5)


def _together() -> tuple[datetime, tuple[Chat, ...]]:
    """The chats of every scored set in one place, so each question has many to miss in."""
    chats: list[Chat] = []
    for number, name in enumerate(POOL):
        now, found = synthetic(cases(name))
        chats += [replace(c, id=f"{number}{c.id}") for c in found]
    return now, tuple(chats)


def _shown(tools: TextTools) -> str:
    return "\n".join(Line(c, i).text for c, rows in tools.shown for i in rows).casefold()


def _score(
    chats: Sequence[Chat], asked: Sequence[tuple[str, list[str]]], ranker_for: RankerFor
) -> list[tuple[str, str]]:
    """For each question: in the first excerpt, in the second look, or missed."""
    outcomes = []
    for question, needs in asked:
        tools = TextTools(chats, ranker=ranker_for(question))
        tools.opening_look(question)
        shown = _shown(tools)
        outcome = "first" if all(n in shown for n in needs) else "missed"
        if outcome == "missed" and tools.second_look(question):
            shown += _shown(tools)
            outcome = "second" if all(n in shown for n in needs) else "missed"
        outcomes.append((outcome, question))
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, help="an embedding model in .litertlm form")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--misses", action="store_true")
    args = parser.parse_args()
    _, chats = _together()
    reworded = [(c["question"], [c["needs"].casefold()]) for c in cases("reworded.json")["cases"]]
    scored = [
        (c["question"], c["expect_all"])
        for name in POOL
        for c in cases(name)["cases"]
        if c.get("expect_all")
    ]

    def report(label: str, ranker_for: RankerFor) -> None:
        for title, asked in (("reworded", reworded), ("scored", scored)):
            outcomes = _score(chats, asked, ranker_for)
            counts = {k: sum(o == k for o, _ in outcomes) for k in ("first", "second", "missed")}
            print(f"{label:22} {title:9} {counts} of {len(asked)}")
            if args.misses:
                for outcome, question in outcomes:
                    if outcome != "first":
                        print(f"      {outcome}: {question}")

    report("words", lambda _: None)
    if args.weights is None:
        return
    with TemporaryDirectory() as cache:
        started = time.monotonic()
        embedder = LiteRtEmbedder(args.weights, Path(cache), gpu=not args.cpu)
        print(f"embedder loaded in {time.monotonic() - started:.1f}s")
        started = time.monotonic()
        vectors: Vectors = {c.id: embedder.embed(passages(c)) for c in chats}
        count = sum(len(rows) for rows in vectors.values())
        print(f"{count} messages embedded in {time.monotonic() - started:.1f}s")
        questions = {q: embedder.embed([QUERY.format(q)])[0] for q, _ in [*reworded, *scored]}
        stands = {q: standouts(v, vectors) for q, v in questions.items()}
        embedder.close()
        for weight in WEIGHTS:
            report(
                f"words + meaning x{weight}",
                lambda q, w=weight: MeaningRanker(chats, stands[q], w),
            )


if __name__ == "__main__":
    main()
