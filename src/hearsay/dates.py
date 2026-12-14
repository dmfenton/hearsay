"""Relative days in a message, worked out from the day it was sent.

Small models get calendar arithmetic wrong ("next Saturday" said on a Friday): code does it and
the model reads the result beside the message, e.g. `[next Saturday = Sat Jan 16]`.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_PATTERN = re.compile(
    r"\b(?:(this|next|on)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b"
    r"|\b(today|tonight|tomorrow|tmrw|yesterday)\b",
    re.IGNORECASE,
)
_OFFSETS = {"today": 0, "tonight": 0, "tomorrow": 1, "tmrw": 1, "yesterday": -1}
# limit: a long message rarely names more than a few days; more would crowd the line.
MAX_NOTES = 3


def resolve(phrase: str, sent: date) -> date:
    words = phrase.casefold().split()
    if words[-1] in _OFFSETS:
        return sent + timedelta(days=_OFFSETS[words[-1]])
    weekday = WEEKDAYS.index(words[-1].rstrip("s"))
    if words[0] == "next":
        # The day in the week after the one the message was sent in (weeks start on Monday).
        monday = sent - timedelta(days=sent.weekday())
        return monday + timedelta(days=7 + weekday)
    # "Saturday", "this Saturday", "on Saturday": the coming one, never the day it was sent.
    ahead = (weekday - sent.weekday()) % 7 or 7
    return sent + timedelta(days=ahead)


def notes(text: str, sent: date) -> str:
    """` [next Saturday = Sat Jan 16]` for each relative day in the text, or ""."""
    found: list[str] = []
    for match in _PATTERN.finditer(text):
        phrase = " ".join(match.group(0).split())
        day = resolve(phrase, sent)
        note = f"{phrase} = {day:%a %b} {day.day}"
        if note not in found:
            found.append(note)
    return "".join(f" [{n}]" for n in found[:MAX_NOTES])
