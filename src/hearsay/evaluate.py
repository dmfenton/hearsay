"""`hearsay eval`: score a model on made-up chats full of the traps real plans have.

A plan moved and then turned down, a time changed, an errand no longer needed, a cancellation
in a group chat, a question the texts don't answer, and a busy chat that is only noise.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

from hearsay import answer, dates, engine, paths
from hearsay.feed import Chat, from_rows
from hearsay.meaning import Index, LiteRtEmbedder
from hearsay.rank import Ranker


class Traced:
    """Prints each model reply (shortened) to stderr, to see how an answer went."""

    def __init__(self, model: answer.ChatModel) -> None:
        self._model = model

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        reply = self._model.chat(messages, max_tokens)
        print("   >", " ".join(reply.split())[:240], file=sys.stderr, flush=True)
        return reply

    def tokens(self, text: str) -> int:
        return self._model.tokens(text)


def _filler(raw: Mapping[str, Any]) -> list[list[Any]]:
    """Everyday chatter around the messages that matter: `lines` in turn, from `people` in turn,
    one every `hours` for `days`."""
    count = int(raw["days"] * 24 / raw["hours"])
    lines, people = raw["lines"], raw["people"]
    return [
        [(i + 0.5) * raw["hours"] / 24, people[i % len(people)], lines[i % len(lines)]]
        for i in range(count)
    ]


def synthetic(document: Mapping[str, Any]) -> tuple[datetime, tuple[Chat, ...]]:
    now = datetime.fromisoformat(document["now"])
    chats = tuple(
        Chat(
            id=f"c{index:08x}",
            service="whatsapp" if raw.get("service") == "whatsapp" else "imessage",
            name=raw["name"],
            messages=from_rows(
                [
                    *(raw["messages"] * int(raw.get("repeat", 1))),
                    *(_filler(raw["filler"]) if "filler" in raw else []),
                ],
                now,
            ),
        )
        for index, raw in enumerate(document["chats"], start=1)
    )
    return now, chats


# The set every model is chosen by, a longer one that tells close models apart, one written
# after the lookup fixes that the longer one led to, one of long, busy chats, and one kept back
# until the short prompt was chosen.
SETS = ("cases.json", "more.json", "fresh.json", "busy.json", "held.json")


def cases(name: str = SETS[0]) -> Mapping[str, Any]:
    text = resources.files("hearsay").joinpath("evals", name).read_text()
    loaded: Mapping[str, Any] = json.loads(text)
    return loaded


_DATED = re.compile(
    # Not "Monday to Wednesday, January 11 to 13", where the first number is the Monday.
    rf"(?<!to )\b({'|'.join(dates.WEEKDAYS)}),?\s+\(?(?:the\s+)?([a-z]+)\s+(\d{{1,2}})",
    re.IGNORECASE,
)


def weekdays_match(text: str, now: datetime) -> bool:
    """No "Saturday, January 17" when that is a Sunday."""
    for weekday, month, number in _DATED.findall(text):
        if month[:3].casefold() in dates.MONTHS:
            day = dates.month_day(month, int(number), now.date())
            if day is None or dates.WEEKDAYS[day.weekday()] != weekday.casefold():
                return False
    return True


def passed(case: Mapping[str, Any], said: str, now: datetime) -> bool:
    text = said.casefold()
    return (
        weekdays_match(said, now)
        and all(term in text for term in case.get("expect_all", []))
        and (not case.get("expect_any") or any(term in text for term in case["expect_any"]))
        and not any(term in text for term in case.get("expect_none", []))
    )


def rankers(embedder: LiteRtEmbedder, name: str, scratch: Path) -> tuple[list[Ranker], float]:
    """One set's search by meaning, a ranker per question, and the seconds it took to embed."""
    document = cases(name)
    _, chats = synthetic(document)
    started = time.monotonic()
    index = Index(scratch / f"{name}.npz")
    index.add(chats, embedder, float("inf"))
    seconds = time.monotonic() - started
    return [index.ranker(c["question"], chats, embedder) for c in document["cases"]], seconds


def run(
    model: answer.ChatModel, document: Mapping[str, Any], ranked: Sequence[Ranker | None]
) -> int:
    now, chats = synthetic(document)
    score = 0
    for case, ranker in zip(document["cases"], ranked, strict=True):
        started = time.monotonic()
        result = answer.ask(model, chats, case["question"], now=now, ranker=ranker)
        ok = passed(case, result.answer, now)
        score += ok
        seconds = time.monotonic() - started
        mark = "\033[32m✓\033[0m" if ok else "\033[31m✗\033[0m"
        print(f"{mark} {seconds:5.1f}s  {case['question']}\n          {result.answer}")
    print(f"\nscore: {score}/{len(document['cases'])}")
    return score


def main(model_id: str, *, trace: bool = False, words_only: bool = False) -> int:
    found: dict[str, Sequence[Ranker | None]] = {
        name: [None] * len(cases(name)["cases"]) for name in SETS
    }
    if not words_only:
        # The search model is closed before the answering model loads, as for a real question.
        embedder = LiteRtEmbedder(paths.compiled())
        with tempfile.TemporaryDirectory() as scratch:
            for name in SETS:
                found[name], seconds = rankers(embedder, name, Path(scratch))
                print(f"{name} embedded in {seconds:.1f}s")
        embedder.close()
    started = time.monotonic()
    loaded = engine.load(model_id)
    print(f"model loaded in {time.monotonic() - started:.1f}s")
    model: answer.ChatModel = Traced(loaded) if trace else loaded
    score = 0
    for name, ranked in found.items():
        print(f"\n{name}")
        score += run(model, cases(name), ranked)
    loaded.close()
    count = sum(len(ranked) for ranked in found.values())
    print(f"\ntotal: {score}/{count}")
    return 0 if score == count else 1
