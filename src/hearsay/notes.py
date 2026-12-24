"""What Hearsay remembers between questions: what messages are about, and who people are.

The answering model writes these notes ahead of time (`crawl.py`). They only point: "Nana" is Ruth,
and "make it an hour later" is about the recital. What a plan came to is never noted, because a
first version that did gave old times as answers; the messages themselves say it. Every note names
its messages. When one is deleted or edited, the chat is read again; when they are all older than
the texts Hearsay reads, the note goes too. Notes live in one owner-only file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from hearsay.catalog import words
from hearsay.feed import Chat, Message, participants
from hearsay.rank import Ranker, stems, topic_words

# Raised when the notes would be written differently, so old ones are written again.
VERSION = 2
# At most this many lines on people are read before an answer.
SHOWN_PEOPLE = 6
# Messages of chats the search did not open that a note says are about the question.
ELSEWHERE_NOTES = 2
ELSEWHERE_MESSAGES = 4


@dataclass(frozen=True, slots=True)
class Source:
    """The message a note came from, without its text."""

    at: str
    key: str


@dataclass(frozen=True, slots=True)
class Note:
    """A plan, errand or fact, and the messages about it."""

    about: str
    # Other words someone might ask with.
    also: str
    sources: tuple[Source, ...]


@dataclass(frozen=True, slots=True)
class Person:
    """Who someone is, as a chat tells it: often someone else's chat ("our plumber, Hugo")."""

    name: str
    called: tuple[str, ...]
    # "sister", "piano teacher": a word that fits after "my".
    relation: str
    # Whose: another person's name, or "" for the owner.
    whose: str
    sources: tuple[Source, ...]

    @property
    def line(self) -> str:
        facts = [f"{self.whose or 'the owner'}'s {self.relation}"] if self.relation else []
        facts += [f"also called {' or '.join(self.called)}"] if self.called else []
        return f"{self.name}: {', '.join(facts)}."

    def phrases(self) -> list[str]:
        """How a question may put the relation, instead of the name."""
        if not self.relation:
            return []
        if self.whose:
            owners = dict.fromkeys((self.whose, self.whose.split()[0]))
            return [f"{owner}'s {self.relation}" for owner in owners]
        return [f"{word} {self.relation}" for word in ("my", "our", "the")]


@dataclass(frozen=True, slots=True)
class ChatNotes:
    # The time of the newest message read; later ones are still to be read.
    read_to: str = ""
    notes: tuple[Note, ...] = ()
    people: tuple[Person, ...] = ()


def source(message: Message) -> Source:
    at = message.at.isoformat()
    text = f"{at}\n{message.sender}\n{message.text}"
    return Source(at, hashlib.sha256(text.encode()).hexdigest()[:20])


def _word(text: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(text)}\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Memory:
    """The notes of every chat, by the chat's id."""

    chats: Mapping[str, ChatNotes] = field(default_factory=dict)

    def of(self, chat: Chat) -> ChatNotes:
        return self.chats.get(chat.id, ChatNotes())

    def having(self, chat: Chat, notes: ChatNotes) -> Memory:
        return Memory({**self.chats, chat.id: notes})

    def fit(self, chats: Sequence[Chat], since: datetime) -> Memory:
        """Only what these chats still back up."""
        kept: dict[str, ChatNotes] = {}
        for chat in chats:
            if chat.id in self.chats:
                found = _backed(self.chats[chat.id], chat, since)
                if found is not None:
                    kept[chat.id] = found
        return Memory(kept)

    def unread(self, chat: Chat) -> int:
        """The index of the chat's first message not read yet."""
        read_to = self.of(chat).read_to
        if not read_to:
            return 0
        moment = datetime.fromisoformat(read_to)
        return next((i for i, m in enumerate(chat.messages) if m.at > moment), len(chat.messages))

    def _people(self) -> Iterable[Person]:
        return (person for notes in self.chats.values() for person in notes.people)

    def question(self, question: str, chats: Sequence[Chat]) -> str:
        """The question with "Nana" or "my sister" as the name the chats use. A word that fits
        two people, or is itself a name in the chats, is left alone."""
        names = words(" ".join(label for c in chats for label in (c.name, *participants(c))))
        fits: dict[str, set[str]] = {}
        for person in self._people():
            for called in person.called:
                if not words(called) & names:
                    fits.setdefault(called.casefold(), set()).add(person.name)
            for phrase in person.phrases():
                fits.setdefault(phrase.casefold(), set()).add(person.name)
        question = question.replace("\u2019", "'")
        # The longest first, so "my sister in law" is not read as "my sister".
        for phrase in sorted(fits, key=len, reverse=True):
            if len(fits[phrase]) == 1:
                name = next(iter(fits[phrase]))
                question = _word(phrase).sub(lambda _, name=name: name, question)  # type: ignore[misc]
        return question

    def labelled(self, chats: Sequence[Chat]) -> tuple[Chat, ...]:
        """The same chats for searching only: a message that a note came from also carries what
        the note is about, in the note's words and in others."""
        return tuple(self._labelled(chat) for chat in chats)

    def _labelled(self, chat: Chat) -> Chat:
        labels: dict[str, list[str]] = {}
        for note in self.of(chat).notes:
            for found in note.sources:
                labels.setdefault(found.key, []).append(f"{note.about}, {note.also}".strip(", "))
        if not labels:
            return chat
        return replace(
            chat,
            messages=tuple(
                # First, because search by meaning reads only the start of a long message.
                replace(m, text=f"({'; '.join(about)}) {m.text}")
                if (about := labels.get(source(m).key))
                else m
                for m in chat.messages
            ),
        )

    def recall(
        self,
        question: str,
        chats: Sequence[Chat],
        shown: Sequence[tuple[Chat, list[int]]],
        ranker: Ranker,
    ) -> Recalled:
        """Who the people are, and the messages of other chats that a note puts at the question's
        topic, when they match it at least half as well as one with the whole topic."""
        topic = stems(" ".join(topic_words(question)))
        rows = {chat.id: set(indexes) for chat, indexes in shown}
        elsewhere: list[tuple[float, Chat, list[int]]] = []
        for chat in chats:
            notes = self.of(chat).notes
            if not notes or not topic or chat.id in rows:
                continue
            index = {source(m).key: i for i, m in enumerate(chat.messages)}
            scores = ranker.own(chat, topic)
            for note in notes:
                cited = sorted(index[s.key] for s in note.sources if s.key in index)
                score = max((scores[i] for i in cited), default=0.0)
                if score >= ranker.whole(topic) / 2:
                    elsewhere.append((score, chat, cited[-ELSEWHERE_MESSAGES:]))
        elsewhere.sort(key=lambda found: found[0], reverse=True)
        for _, chat, cited in elsewhere[:ELSEWHERE_NOTES]:
            rows.setdefault(chat.id, set()).update(cited)
        by_id = {chat.id: chat for chat in chats}
        messages = [(by_id[ident], sorted(indexes)) for ident, indexes in rows.items()]
        spoken = {n for chat, _ in messages for n in (chat.name, *participants(chat))}
        people = list(self._people())
        asked = [p.line for p in people if _word(p.name).search(question)]
        about = [*asked, *(p.line for p in people if p.name in spoken)]
        return Recalled(tuple(dict.fromkeys(about))[:SHOWN_PEOPLE], messages)


@dataclass(frozen=True, slots=True)
class Recalled:
    lines: tuple[str, ...]
    # The messages to show: those search chose, and those of other chats that notes point to.
    shown: list[tuple[Chat, list[int]]]


def _backed(notes: ChatNotes, chat: Chat, since: datetime) -> ChatNotes | None:
    """The notes with a message left, or None when a message they used was deleted or edited."""
    there = {source(m).key for m in chat.messages}

    def left(sources: Sequence[Source]) -> tuple[Source, ...]:
        return tuple(s for s in sources if s.key in there)

    used = [s for n in notes.notes for s in n.sources] + [
        s for p in notes.people for s in p.sources
    ]
    for found in used:
        if found.key not in there and datetime.fromisoformat(found.at) >= since:
            return None
    return ChatNotes(
        notes.read_to,
        tuple(replace(n, sources=s) for n in notes.notes if (s := left(n.sources))),
        tuple(replace(p, sources=s) for p in notes.people if (s := left(p.sources))),
    )


def _sources(raw: Any) -> tuple[Source, ...]:
    return tuple(Source(str(s["at"]), str(s["key"])) for s in raw)


def _chat_notes(raw: Any) -> ChatNotes:
    return ChatNotes(
        str(raw["read_to"]),
        tuple(Note(**{**n, "sources": _sources(n["sources"])}) for n in raw["notes"]),
        tuple(
            Person(**{**p, "sources": _sources(p["sources"]), "called": tuple(p["called"])})
            for p in raw["people"]
        ),
    )


def load(path: Path, model_id: str) -> Memory:
    """The saved notes, or none when there are none, or another model or version wrote them."""
    try:
        raw = json.loads(path.read_text())
        if (raw["version"], raw["model"]) != (VERSION, model_id):
            return Memory()
        return Memory({ident: _chat_notes(notes) for ident, notes in raw["chats"].items()})
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return Memory()


def save(memory: Memory, path: Path, model_id: str) -> None:
    chats = {ident: asdict(notes) for ident, notes in memory.chats.items()}
    partial = path.with_suffix(".partial")
    partial.unlink(missing_ok=True)
    with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        json.dump({"version": VERSION, "model": model_id, "chats": chats}, file)
    partial.replace(path)


type Saver = Callable[[Memory], None]
