"""The tools the local model uses to look through your texts. Nothing here leaves the Mac."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hearsay.catalog import MAX_ROWS, ChatSummary, local, people, summarize, words
from hearsay.dates import notes
from hearsay.feed import Chat, Message, participants

# Tool results share the model's context with every earlier step; these keep a full search of
# 8 steps near 12,000 tokens.
SEARCH_HITS = 15
READ_MESSAGES = 40
TOOL_TEXT_CHARS = 300
# `look` opens at most this many of the person's chats, newest first.
LOOK_CHATS = 2
# `look` shows at most this many messages. The model reads them before every answer, so each
# message costs time: 24 compact lines took a live answer from 17 s to 10 s.
LOOK_MESSAGES = 24
# When a chat runs past LOOK_MESSAGES from the first mention, keep this many from the mention
# and fill the rest with the newest messages, where plans settle.
LOOK_FIRST = 6
# Messages before the first mention, for what it answers.
LOOK_BEFORE = 1
LOOK_TEXT_CHARS = 200
# Topic words shorter than this ("the", "is", "day") match too much to place a first mention.
TOPIC_WORD_CHARS = 4

# Words that say what is asked rather than what about.
_ASKING = frozenset(
    [
        "what",
        "when",
        "where",
        "which",
        "whose",
        "does",
        "didn't",
        "still",
        "need",
        "have",
        "there",
        "this",
        "that",
        "from",
        "will",
        "should",
        "going",
        "about",
        "time",
        "date",
        "day",
        "with",
        "anything",
        "something",
        "they",
        "them",
        "their",
        "been",
        "just",
        "your",
    ]
)
_CAPITALIZED = re.compile(r"\b[A-Z][a-z]+")


def _clip(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _line(ref: str, message: Message) -> str:
    moment = f"{local(message.at):%a %b %-d %H:%M}"
    text = _clip(message.text, TOOL_TEXT_CHARS)
    return (
        f"[{ref}] {moment} {message.sender}: {text}{notes(message.text, local(message.at).date())}"
    )


def _day_lines(chat: Chat, indexes: Sequence[int]) -> list[str]:
    """Compact lines for `look`: one heading per day, then "[n] HH:MM sender: text"."""
    lines: list[str] = []
    day = ""
    for previous, index in zip([None, *indexes], indexes, strict=False):
        if previous is not None and index != previous + 1:
            lines.append(f"... {index - previous - 1} messages not shown ...")
        message = chat.messages[index]
        moment = local(message.at)
        if f"{moment:%a %b %-d %Y}" != day:
            day = f"{moment:%a %b %-d %Y}"
            lines.append(f"{day}:")
        text = _clip(message.text, LOOK_TEXT_CHARS) + notes(message.text, moment.date())
        lines.append(f"[{index}] {moment:%H:%M} {message.sender}: {text}")
    return lines


def _topic(about: str) -> set[str]:
    return {w for w in words(about) if len(w) >= TOPIC_WORD_CHARS} - _ASKING


@dataclass
class TextTools:
    """The chats the local model may look through, and which ones it has opened."""

    chats: Sequence[Chat]
    opened: dict[str, Chat] = field(default_factory=dict)

    def _chat(self, ident: object) -> Chat | None:
        return next((c for c in self.chats if c.id == ident), None)

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        handlers = {
            "look": self._look,
            "search": self._search,
            "read": self._read,
            "find_chats": self._find,
        }
        handler = handlers.get(name)
        return handler(arguments) if handler else "error: unknown tool"

    def _find(self, arguments: Mapping[str, Any]) -> str:
        name = arguments.get("name") if isinstance(arguments.get("name"), str) else None
        text = arguments.get("words") if isinstance(arguments.get("words"), str) else None
        rows = summarize(self.chats, name=name or None, mention=text or None)
        return "\n".join(r.line() for r in rows[:MAX_ROWS]) or "no chats match"

    def _search(self, arguments: Mapping[str, Any]) -> str:
        wanted = words(str(arguments.get("words") or ""))
        if not wanted:
            return "error: words required"
        scope = arguments.get("chat_id")
        hits = [
            (message, f"{chat.id}.{index}", chat.name)
            for chat in self.chats
            if not scope or chat.id == scope
            for index, message in enumerate(chat.messages)
            if wanted <= words(message.text) | words(message.sender)
        ]
        if not hits:
            return "no messages match; try fewer or other words, or find_chats by name"
        hits.sort(key=lambda hit: hit[0].at)
        shown = hits[-SEARCH_HITS:]
        lines = [f"{_line(ref, message)} (chat: {name})" for message, ref, name in shown]
        more = len(hits) - len(shown)
        return "\n".join(([f"{more} older matches not shown"] if more else []) + lines)

    def _read(self, arguments: Mapping[str, Any]) -> str:
        ident = arguments.get("chat_id")
        chat = self._chat(ident)
        if chat is None:
            return "error: unknown chat_id; use find_chats"
        self.opened[chat.id] = chat
        start = max(0, len(chat.messages) - READ_MESSAGES)
        ref = arguments.get("from_ref")
        if ref == "first":
            start = 0
        elif isinstance(ref, str | int) and str(ref).split(".")[-1].isdigit():
            start = min(int(str(ref).split(".")[-1]), len(chat.messages) - 1)
        part = chat.messages[start : start + READ_MESSAGES]
        lines = [_line(f"{chat.id}.{start + i}", m) for i, m in enumerate(part)]
        after = len(chat.messages) - start - len(part)
        next_ref = f"{chat.id}.{start + len(part)}"
        tail = [f"{after} newer messages; read from [{next_ref}]"] if after else []
        return "\n".join([f"Chat {chat.name} with {people(chat)}:", *lines, *tail])

    def opening_look(self, question: str) -> tuple[dict[str, str], str] | None:
        """`look`, run by code before the model's first call, so a plain question needs only the
        answer step: for the first person the question names, else for the chat that mentions
        the question's topic most. None when neither matches."""
        named = [w for w in _CAPITALIZED.findall(question) if self._names_someone(w)]
        spoken = {form for w in named for form in (w.casefold(), f"{w.casefold()}'s")}
        about = " ".join(sorted(_topic(question.replace("\u2019", "'")) - spoken))
        name = self._full_name(question, named[0]) if named else self._busiest_on(_topic(about))
        if not name:
            return None
        arguments = {"name": name, "about": about}
        return arguments, self.call("look", arguments)

    def _names_someone(self, word: str) -> bool:
        """A whole word of a chat's name or of one of its people ("Is" is not "Chris")."""
        wanted = word.casefold()
        if wanted in _ASKING:
            return False
        return any(
            wanted in words(label)
            for chat in self.chats
            for label in (chat.name, *participants(chat))
        )

    def _full_name(self, question: str, first: str) -> str:
        """ "Sam Keller" when the question says so and a chat has that name: two people can share
        a first name."""
        found = re.search(rf"\b{re.escape(first)} [A-Z][a-z]+", question)
        return found[0] if found and summarize(self.chats, name=found[0]) else first

    def _busiest_on(self, topic: set[str]) -> str:
        """The chat where one message, with the chat's name, covers most of the topic's words
        ("book club", not "I'll book the court"), then the one that mentions them most."""
        best: tuple[int, int, str] = (0, 0, "")
        for chat in self.chats:
            title = words(chat.name)
            hits = [found for m in chat.messages if (found := topic & words(m.text))]
            covered = max((len(found | (topic & title)) for found in hits), default=0)
            best = max(best, (covered, len(hits), chat.name))
        return best[2] if best[0] else ""

    def _chats_of(self, name: str) -> tuple[ChatSummary, ...]:
        """Chats by one name, or by several people who share them ("Ines Duarte, Carl Roe")."""
        rows = summarize(self.chats, name=name) if name else ()
        parts = [part.strip() for part in name.split(",") if part.strip()]
        if rows or len(parts) < 2:
            return rows
        shared = set.intersection(*({r.id for r in summarize(self.chats, name=p)} for p in parts))
        return tuple(r for r in summarize(self.chats) if r.id in shared)

    def _look(self, arguments: Mapping[str, Any]) -> str:
        """The person's chats from the first mention of the topic through the newest messages;
        a search across all chats when no chat of theirs mentions it."""
        name = str(arguments.get("name") or "").strip()
        about = str(arguments.get("about") or "")
        topic = _topic(about)
        rows = self._chats_of(name)
        chats = [c for c in (self._chat(r.id) for r in rows[:LOOK_CHATS]) if c is not None]
        found = next((part for c in chats if (part := self._from_mention(c, topic))), "")
        if found:
            return found
        lead = f"No chat with {name} mentions it. " if rows else f"No chat matches {name!r}. "
        return lead + (self._search({"words": about}) if topic else "Give `about` words.")

    def _from_mention(self, chat: Chat, topic: set[str]) -> str:
        first = next((i for i, m in enumerate(chat.messages) if topic & words(m.text)), None)
        if first is None:
            return ""
        self.opened[chat.id] = chat
        indexes = list(range(max(0, first - LOOK_BEFORE), len(chat.messages)))
        if len(indexes) > LOOK_MESSAGES:
            skipped = len(indexes) - LOOK_MESSAGES
            indexes = indexes[:LOOK_FIRST] + indexes[LOOK_FIRST + skipped :]
        who = people(chat)
        heading = f"Chat {chat.name} with {who} (chat_id {chat.id}), from the first mention:"
        return "\n".join([heading, *_day_lines(chat, indexes)])
