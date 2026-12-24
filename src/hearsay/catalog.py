"""Chats by the people in them."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

from hearsay.feed import Chat, participants

_WORD = re.compile(r"[\w']+", re.UNICODE)


def local(moment: datetime) -> datetime:
    """The moment in this Mac's time zone."""
    return moment.astimezone()


def words(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text)}


def named(chats: Sequence[Chat], name: str) -> list[Chat]:
    """The chats with this in their name or in one of their people's, newest first."""
    needle = name.casefold().strip()
    found = [
        c for c in chats if any(needle in label.casefold() for label in (c.name, *participants(c)))
    ]
    return sorted(found, key=lambda c: c.last_at, reverse=True)
