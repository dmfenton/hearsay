"""Chat metadata: which chats exist, who is in them, and when they were last active."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from hearsay.feed import ME, Chat, participants

# Rows find_chats returns to the local model.
MAX_ROWS = 10
# People named per chat row.
MAX_PARTICIPANTS = 8
# The chat list the model reads with every question: a one-to-one chat is about 12 tokens, a
# group about 30, so at most a few thousand tokens.
DIRECTORY_ROWS = 200
# limit: the directory is read on every question; a few names identify a group.
DIRECTORY_PEOPLE = 3

_WORD = re.compile(r"[\w']+", re.UNICODE)


def local(moment: datetime) -> datetime:
    """The moment in this Mac's time zone."""
    return moment.astimezone()


def words(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text)}


@dataclass(frozen=True, slots=True)
class ChatSummary:
    id: str
    service: str
    name: str
    participants: tuple[str, ...]
    messages: int
    last_at: datetime
    replied: bool
    mentions: int | None

    def line(self) -> str:
        people = ", ".join(self.participants[:MAX_PARTICIPANTS])
        row = (
            f"{self.id} {self.name} | {people} | {self.messages} messages, "
            f"last {local(self.last_at):%a %b %-d}"
        )
        return row if self.mentions is None else f"{row} | {self.mentions} mention it"


def people(chat: Chat, limit: int = MAX_PARTICIPANTS) -> str:
    """The chat's people for a heading: at most MAX_PARTICIPANTS names, then how many more.
    A big group can have hundreds of members; listing them all filled a real prompt with ~20k
    tokens of names."""
    everyone = participants(chat)
    shown = ", ".join(everyone[:limit])
    more = len(everyone) - limit
    return f"{shown} and {more} more" if more > 0 else shown


def _row(chat: Chat, mention: str | None) -> ChatSummary:
    wanted = words(mention) if mention else set()
    count = sum(wanted <= words(m.text) for m in chat.messages) if wanted else None
    return ChatSummary(
        id=chat.id,
        service=chat.service,
        name=chat.name,
        participants=participants(chat),
        messages=len(chat.messages),
        last_at=chat.last_at,
        replied=any(m.sender == ME for m in chat.messages),
        mentions=count,
    )


def _named(chat: Chat, needle: str) -> bool:
    return any(needle in label.casefold() for label in (chat.name, *participants(chat)))


def summarize(
    chats: Sequence[Chat], *, name: str | None = None, mention: str | None = None
) -> tuple[ChatSummary, ...]:
    """Newest first; `name` filters by chat or participant name, `mention` by words in a message."""
    needle = name.casefold().strip() if name else ""
    rows = [_row(c, mention) for c in chats if not needle or _named(c, needle)]
    rows = [r for r in rows if not mention or r.mentions]
    rows.sort(key=lambda r: r.last_at, reverse=True)
    return tuple(rows)


def _directory_row(chat: Chat) -> str:
    # The directory is read on every question, so a row is short: a one-to-one chat is just its
    # name, a group shows a few people (`look` and `read` show more).
    day = f"{local(chat.last_at):%a %b %-d}"
    if participants(chat) in ((), (chat.name,)):
        return f"{chat.id} {chat.name} | {day}"
    return f"{chat.id} {chat.name} | {people(chat, DIRECTORY_PEOPLE)} | {day}"


def directory(chats: Sequence[Chat]) -> str:
    """One line per chat, newest first: id, name, people and the day of its last message. Only
    day precision, so the text changes when a chat is new or busy on a new day, not per message,
    and the prepared read of it (`hearsay prepare`) stays valid."""
    rows = sorted(chats, key=lambda c: c.last_at, reverse=True)[:DIRECTORY_ROWS]
    return "\n".join(_directory_row(c) for c in rows)
