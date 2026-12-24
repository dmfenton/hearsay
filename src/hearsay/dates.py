"""The days a message names, worked out from the day it was sent.

Small models get calendar arithmetic wrong ("next Saturday" said on a Friday): code does it and
the model reads the result beside the message, e.g. `[next Saturday = Sat Jan 16]`. A date gets
its weekday the same way: `[the 27th = Wed Jan 27]`.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DAY = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
# "Jan 15", "January 15th"; months are capitalized, so "may 5 of us come" is no date.
_MONTH = (
    r"(?P<month>(?-i:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*)\.?\s+"
    r"(?P<month_day>\d{1,2})(?:st|nd|rd|th)?\b(?!:)"
)
# "the 27th", but not "the 2nd time" or "the 3rd floor".
_ORDINAL = (
    r"the\s+(?P<day>\d{1,2})(?:st|nd|rd|th)\b"
    r"(?=\s*(?:$|[,.?!;)]|(?:at|or|and|is|works|if|for|from|then|instead|won't|could)\b))"
)
# After a weekday a number is a date whatever follows: "Monday the 18th now", "Saturday 23rd".
_WEEKDAY_ORDINAL = rf"(?:{_DAY}),?\s+(?:the\s+)?(?P<weekday_day>\d{{1,2}})(?:st|nd|rd|th)\b"
# A weekday beside a date is that date, never the coming weekday: "Friday Jan 15".
_PATTERN = re.compile(
    rf"\b{_WEEKDAY_ORDINAL}"
    rf"|\b(?:(?:{_DAY}),?\s+)?(?:{_MONTH}|{_ORDINAL})"
    rf"|\b(?:(?:this|next|on)\s+)?(?:{_DAY})s?\b"
    r"|\b(?:today|tonight|tomorrow|tmrw|yesterday)\b",
    re.IGNORECASE,
)
_OFFSETS = {"today": 0, "tonight": 0, "tomorrow": 1, "tmrw": 1, "yesterday": -1}
# "Dec 30" said within this many days after it is the one that just passed.
JUST_PASSED = 60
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


def _on(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def month_day(month: str, day: int, sent: date) -> date | None:
    """The coming one, as plans are ahead, unless it was in the last weeks: "Dec 30 was fun"."""
    number = MONTHS.index(month[:3].casefold()) + 1
    years = (sent.year - 1, sent.year, sent.year + 1)
    days = [d for year in years if (d := _on(year, number, day)) is not None]
    return next((d for d in days if d >= sent - timedelta(days=JUST_PASSED)), None)


def day_of_month(day: int, sent: date) -> date | None:
    """The coming day with that number, from the day the message was sent."""
    for ahead in range(3):
        years, month = divmod(sent.month - 1 + ahead, 12)
        found = _on(sent.year + years, month + 1, day)
        if found is not None and found >= sent:
            return found
    return None


def notes(text: str, sent: date) -> str:
    """` [next Saturday = Sat Jan 16]` for each day the text names, or ""."""
    found: list[str] = []
    for match in _PATTERN.finditer(text):
        phrase = " ".join(match.group(0).split())
        day: date | None
        if match["month"]:
            day = month_day(match["month"], int(match["month_day"]), sent)
        elif number := match["weekday_day"] or match["day"]:
            day = day_of_month(int(number), sent)
        else:
            day = resolve(phrase, sent)
        if day is None:
            continue
        note = f"{phrase} = {day:%a %b} {day.day}"
        if note not in found:
            found.append(note)
    return "".join(f" [{n}]" for n in found[:MAX_NOTES])
