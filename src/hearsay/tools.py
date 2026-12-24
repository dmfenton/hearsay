"""The tools the local model uses to look through your texts. Nothing here leaves the Mac."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import islice
from typing import Any

from hearsay.catalog import MAX_ROWS, ChatSummary, local, people, summarize, words
from hearsay.dates import WEEKDAYS, notes
from hearsay.feed import Chat, Message, participants
from hearsay.rank import ASKING, Ranker, stems, topic_words

# Tool results share the model's context with every earlier step; these keep a full search of
# 8 steps near 12,000 tokens.
SEARCH_HITS = 15
READ_MESSAGES = 40
TOOL_TEXT_CHARS = 300
# `look` opens at most this many chats, best match first.
LOOK_CHATS = 2
# `look` shows at most this many messages. The model reads them before every answer, so each
# message costs time: 24 compact lines took a live answer from 17 s to 10 s.
LOOK_MESSAGES = 24
# When a chat runs past its share of them, always keep this many of the newest, where plans
# settle; the rest go to the mentions, newest first.
LOOK_NEWEST = 6
# Messages before the first mention, for what it answers.
LOOK_BEFORE = 1
LOOK_TEXT_CHARS = 200
# A second chat is shown too when it matches at least this well beside the best one.
CLOSE_SECOND = 0.8
# Messages after a mention in a long chat, for the reply to it.
LOOK_AFTER = 2
# Partial matches `search` falls back to.
PARTIAL_HITS = 8
# With several people named, at most this many chats and messages (a group and two people).
PEOPLE_CHATS = 3
PEOPLE_MESSAGES = 36
ASKS_WHEN = re.compile(r"\b(when|schedule|what (time|days?)|which days?)\b", re.IGNORECASE)
_WHEN = re.compile(rf"\b({'|'.join(WEEKDAYS)})s?\b|\b\d{{1,2}}(:\d\d)?\s?[ap]m\b", re.IGNORECASE)
_CAPITALIZED = re.compile(r"\b[A-Z][a-z]+")


def _close(ranked: Sequence[tuple[float, Chat]]) -> list[Chat]:
    """The best chat, and the next when it matches nearly as well."""
    return [c for score, c in ranked[:LOOK_CHATS] if score >= CLOSE_SECOND * ranked[0][0]]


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


@dataclass
class TextTools:
    """The chats the local model may look through, and which ones it has opened."""

    chats: Sequence[Chat]
    opened: dict[str, Chat] = field(default_factory=dict)
    # The chats and message indexes the last look showed.
    shown: list[tuple[Chat, list[int]]] = field(default_factory=list)
    # The question asks for a day or an hour.
    asks_when: bool = False
    # Another way to rank than by words alone.
    ranker: Ranker | None = None

    @cached_property
    def _rank(self) -> Ranker:
        return self.ranker or Ranker(self.chats)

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
            return self._partial(str(arguments.get("words")), scope)
        hits.sort(key=lambda hit: hit[0].at)
        shown = hits[-SEARCH_HITS:]
        lines = [f"{_line(ref, message)} (chat: {name})" for message, ref, name in shown]
        more = len(hits) - len(shown)
        return "\n".join(([f"{more} older matches not shown"] if more else []) + lines)

    def _partial(self, text: str, scope: object) -> str:
        """The messages that match some of the words best, when none has them all."""
        topic = stems(" ".join(topic_words(text)))
        scored = [
            (score, message.at, _line(f"{chat.id}.{index}", message) + f" (chat: {chat.name})")
            for chat in self.chats
            if topic and (not scope or chat.id == scope)
            for index, (score, message) in enumerate(
                zip(self._rank.own(chat, topic), chat.messages, strict=True)
            )
            if score > 0
        ]
        if not scored:
            return "no messages match; try fewer or other words, or find_chats by name"
        best = sorted(scored, key=lambda hit: hit[:2], reverse=True)[:PARTIAL_HITS]
        lines = [line for _, _, line in sorted(best, key=lambda hit: hit[1])]
        return "\n".join(["No message has all the words; these have some:", *lines])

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
        answer step: for the people the question names, else for the chats that match its topic
        best. None when neither matches."""
        self.asks_when = bool(ASKS_WHEN.search(question))
        names: list[str] = []
        for word in _CAPITALIZED.findall(question):
            if self._names_someone(word) and not any(word in n.split() for n in names):
                names.append(self._full_name(question, word))
        spoken = words(" ".join(names))
        topic = [w for w in topic_words(question) if w not in spoken]
        about = " ".join(topic)
        if names:
            arguments = {"name": ", ".join(names), "about": about}
            return arguments, self.call("look", arguments)
        ranked = self._rank.best(stems(about), self.chats)
        if not ranked:
            return None
        return {"name": ranked[0][1].name, "about": about}, self._show(_close(ranked), about)

    def second_look(self, question: str) -> str:
        """Chats not opened yet that match at least half of the question's topic, or ""."""
        about = " ".join(topic_words(question))
        topic = stems(about)
        rest = [c for c in self.chats if c.id not in self.opened]
        half = self._rank.whole(topic) / 2
        ranked = [(score, c) for score, c in self._rank.best(topic, rest) if score >= half]
        return self._show(_close(ranked), about) if ranked else ""

    def _names_someone(self, word: str) -> bool:
        """A whole word of a chat's name or of one of its people ("Is" is not "Chris")."""
        wanted = word.casefold()
        if wanted in ASKING:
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

    def _chats_of(self, name: str) -> tuple[ChatSummary, ...]:
        """Chats by one name, or by several people who share them ("Ines Duarte, Carl Roe")."""
        rows = summarize(self.chats, name=name) if name else ()
        parts = [part.strip() for part in name.split(",") if part.strip()]
        if rows or len(parts) < 2:
            return rows
        shared = set.intersection(*({r.id for r in summarize(self.chats, name=p)} for p in parts))
        return tuple(r for r in summarize(self.chats) if r.id in shared)

    def _look(self, arguments: Mapping[str, Any]) -> str:
        """The person's messages about the topic, with what came right after and the newest ones;
        without a mention, a search across all chats and that person's newest messages."""
        name = str(arguments.get("name") or "").strip()
        about = str(arguments.get("about") or "")
        topic = stems(" ".join(topic_words(about)))
        rows = self._chats_of(name)
        theirs = [c for c in (self._chat(r.id) for r in rows) if c is not None]
        ranked = self._rank.best(topic, theirs)
        people_named = [p.strip() for p in name.split(",") if p.strip()]
        sure = ranked and ranked[0][0] >= self._rank.whole(topic) / 2
        if len(people_named) > 1 and not sure:
            # Several people, and no chat they share is clearly about it: each one's own chat too.
            own = [self._best_with(p, topic) for p in people_named]
            chosen = list({c.id: c for c in [*own, *theirs[:1]] if c is not None}.values())
            if chosen:
                return self._show(chosen[:PEOPLE_CHATS], about, name, limit=PEOPLE_MESSAGES)
        if ranked:
            return self._show(_close(ranked), about, name)
        if not theirs:
            lead = f"No chat matches {name!r}. "
            return lead + (self._search({"words": about}) if topic else "Give `about` words.")
        # Their own chat before a group they are in.
        closest = min(theirs, key=lambda c: len(participants(c)))
        newest = self._show([closest], "", limit=LOOK_MESSAGES // 2)
        if not topic:
            return newest
        return f"No chat with {name} mentions it. {self._search({'words': about})}\n{newest}"

    def _best_with(self, name: str, topic: frozenset[str]) -> Chat | None:
        theirs = [c for r in summarize(self.chats, name=name) if (c := self._chat(r.id))]
        ranked = self._rank.best(topic, theirs)
        if ranked and ranked[0][0] >= self._rank.whole(topic) / 2:
            return ranked[0][1]
        return min(theirs, key=lambda c: len(participants(c)), default=None)

    def _show(
        self, chats: Sequence[Chat], about: str, who: str = "", limit: int = LOOK_MESSAGES
    ) -> str:
        """Excerpts of these chats, sharing one message limit."""
        topic = stems(" ".join(topic_words(about)))
        lines: list[str] = []
        self.shown = []
        for chat in chats:
            self.opened[chat.id] = chat
            indexes = self._excerpt(chat, topic, who, limit // len(chats))
            self.shown.append((chat, indexes))
            start = "from the first mention" if topic else "newest messages"
            lines.append(f"Chat {chat.name} with {people(chat)} (chat_id {chat.id}), {start}:")
            lines += _day_lines(chat, indexes)
        return "\n".join(lines)

    @staticmethod
    def _tail(chat: Chat, limit: int) -> list[int]:
        return list(range(max(0, len(chat.messages) - limit), len(chat.messages)))

    def _scheduled(self, chat: Chat, who: str, limit: int) -> list[int]:
        """For "when" with no real mention of the topic: the messages that give days or hours, first
        those of the people asked about, then the newest ones."""
        asked = words(who)
        dated = [i for i, m in enumerate(chat.messages) if _WHEN.search(m.text)]
        dated.sort(key=lambda i: (bool(asked & words(chat.messages[i].sender)), i), reverse=True)
        kept = set(dated[: max(1, limit * 2 // 3)])
        newest = (i for i in range(len(chat.messages) - 1, -1, -1) if i not in kept)
        kept |= set(islice(newest, limit - len(kept)))
        return sorted(kept)

    def _excerpt(self, chat: Chat, topic: frozenset[str], who: str, limit: int) -> list[int]:
        scores = self._rank.own(chat, topic, who)
        best = max(scores, default=0.0)
        end = len(chat.messages)
        # Without the boost for who wrote it, which would make a word in passing a mention.
        plain = max(self._rank.own(chat, topic), default=0.0)
        if self.asks_when and plain < self._rank.whole(topic) / 2:
            return self._scheduled(chat, who, limit)
        if best <= 0:
            return self._tail(chat, limit)
        # A word or two in passing is no mention when another message says much more.
        mentions = [i for i, score in enumerate(scores) if score >= best / 2]
        first = max(0, mentions[0] - LOOK_BEFORE)
        if end - first <= limit:
            return list(range(first, end))
        kept = set(range(end - LOOK_NEWEST, end))
        # The best mention, the first, then the newest: a plan's start and where it went.
        top = max(mentions, key=lambda i: (scores[i], i))
        for index in (top, mentions[0], *reversed(mentions)):
            around = range(max(0, index - LOOK_BEFORE), min(end, index + LOOK_AFTER + 1))
            if len(kept | set(around)) <= limit:
                kept |= set(around)
        rest = (i for i in range(end - 1, -1, -1) if i not in kept)
        while len(kept) < limit:
            kept.add(next(rest))
        return sorted(kept)
