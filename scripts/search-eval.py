"""How often search puts the needed message in the excerpt, by words alone and with meaning.

    uv run python scripts/search-eval.py [--meaning] [--misses]

The reworded sets ask in other words than the texts use; the scored sets, whose questions mostly
share words with the answer, show whether meaning makes them worse.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from hearsay import paths
from hearsay.answer import Line
from hearsay.evaluate import SETS, cases, synthetic
from hearsay.feed import Chat
from hearsay.look import Look
from hearsay.meaning import Index, LiteRtEmbedder
from hearsay.rank import Ranker

type Asked = Sequence[tuple[str, list[str]]]
type RankerFor = Callable[[str], Ranker | None]


def _together() -> tuple[Chat, ...]:
    """The chats of every scored set in one place, so each question has many to miss in."""
    return tuple(
        replace(chat, id=f"{number}{chat.id}")
        for number, name in enumerate(SETS)
        for chat in synthetic(cases(name))[1]
    )


def _questions() -> dict[str, Asked]:
    asked: dict[str, Asked] = {
        name: [(c["question"], [c["needs"].casefold()]) for c in cases(f"{name}.json")["cases"]]
        for name in ("reworded", "reworded-more")
    }
    asked["scored"] = [
        (c["question"], c["expect_all"])
        for name in SETS
        for c in cases(name)["cases"]
        if c.get("expect_all")
    ]
    return asked


def _outcome(look: Look, question: str, needs: Sequence[str]) -> str:
    """In the first excerpt, in the second, or missed."""
    for title, show in (("first", look.first), ("second", look.second)):
        if show(question):
            text = "\n".join(Line(c, i).text for c, rows in look.shown for i in rows).casefold()
            if all(need in text for need in needs):
                return title
    return "missed"


def _report(chats: Sequence[Chat], label: str, ranker_for: RankerFor, misses: bool) -> None:
    for title, asked in _questions().items():
        outcomes = [(_outcome(Look(chats, ranker_for(q)), q, needs), q) for q, needs in asked]
        counts = {k: sum(o == k for o, _ in outcomes) for k in ("first", "second", "missed")}
        print(f"{label:16} {title:14} {counts} of {len(asked)}")
        for outcome, question in outcomes if misses else ():
            if outcome != "first":
                print(f"      {outcome}: {question}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meaning", action="store_true", help="also with search by meaning")
    parser.add_argument("--misses", action="store_true")
    args = parser.parse_args()
    chats = _together()
    by_words = Ranker(chats)
    _report(chats, "words", lambda _: by_words, args.misses)
    if not args.meaning:
        return
    embedder = LiteRtEmbedder(paths.compiled())
    with TemporaryDirectory() as scratch:
        index = Index(Path(scratch) / "meaning.npz")
        started = time.monotonic()
        index.add(chats, embedder, float("inf"))
        count = sum(len(c.messages) for c in chats)
        print(f"{count} messages embedded in {time.monotonic() - started:.1f}s")
        _report(chats, "words + meaning", lambda q: index.ranker(q, chats, embedder), args.misses)
    embedder.close()


if __name__ == "__main__":
    main()
