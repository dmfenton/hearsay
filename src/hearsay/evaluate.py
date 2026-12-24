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

from hearsay import agent, answer, dates, engine
from hearsay.feed import Chat, from_rows


class Traced:
    """Prints each model reply (shortened) to stderr, to see how an answer went."""

    def __init__(self, model: agent.ChatModel) -> None:
        self._model = model

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        reply = self._model.chat(messages, max_tokens)
        print("   >", " ".join(reply.split())[:240], file=sys.stderr, flush=True)
        return reply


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
    rf"\b({'|'.join(dates.WEEKDAYS)}),?\s+\(?(?:the\s+)?([a-z]+)\s+(\d{{1,2}})", re.IGNORECASE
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


def run(model: agent.ChatModel, document: Mapping[str, Any], *, dig: bool = True) -> int:
    now, chats = synthetic(document)
    score = 0
    for case in document["cases"]:
        started = time.monotonic()
        result = answer.ask(model, chats, case["question"], now=now, dig=dig)
        ok = passed(case, result.answer, now)
        score += ok
        seconds = time.monotonic() - started
        mark = "\033[32m✓\033[0m" if ok else "\033[31m✗\033[0m"
        print(f"{mark} {seconds:5.1f}s {result.steps:2} calls  {case['question']}")
        print(f"          {result.answer}")
    print(f"\nscore: {score}/{len(document['cases'])}")
    return score


def main(model_id: str, *, trace: bool = False) -> int:
    with tempfile.TemporaryDirectory() as scratch:
        # The same saved read of the instructions a real question starts from.
        started = time.monotonic()
        loaded = engine.load(model_id, Path(scratch) / "prepared.safetensors", agent.PREFIX)
        print(f"loaded in {time.monotonic() - started:.1f}s")
        model: agent.ChatModel = Traced(loaded) if trace else loaded
        failed = 0
        for name in SETS:
            document = cases(name)
            print(f"\n{name}")
            failed += len(document["cases"]) - run(model, document)
        loaded.close()
    return 1 if failed else 0
