"""Finds the messages a question is about, before the model reads anything."""

from __future__ import annotations

import heapq
import re
from collections.abc import Sequence
from datetime import datetime
from itertools import islice

from hearsay.catalog import named, words
from hearsay.dates import WEEKDAYS
from hearsay.feed import Chat, participants
from hearsay.rank import AGE_DISCOUNT, ASKING, Ranker, stems, topic_words

# A look opens at most this many chats, best match first.
LOOK_CHATS = 2
# A look shows at most this many messages. The model reads them before every answer, so each
# message costs time.
LOOK_MESSAGES = 24
# When a chat runs past its share of them, always keep this many of the newest, where plans
# settle; the rest go to the mentions, newest first.
LOOK_NEWEST = 6
# Messages before the first mention, for what it answers.
LOOK_BEFORE = 1
# A second chat is shown too when it matches at least this well beside the best one.
CLOSE_SECOND = 0.8
# Messages after a mention in a long chat, for the reply to it.
LOOK_AFTER = 2
# With several people named, at most this many chats and messages (a group and two people).
PEOPLE_CHATS = 3
PEOPLE_MESSAGES = 36
# The best few messages of this many more chats are shown too, when a question names nobody: asked
# in other words than the texts use, the right chat is often only third or fourth.
PEEKS = 4
PEEK_MESSAGES = 4
# A chat this far below the best one is no peek.
PEEK_FLOOR = 0.3
# When a question names nobody, the messages that match best are shown whichever chat they are in:
# this many not shown already, each with one message on either side.
STRAYS = 8
# A chat too long to show whole gets this many times its share, since what changes a plan there
# often doesn't name it and has to be picked out by its sound.
BUSY_ROOM = 2
# The newest messages always kept there.
BUSY_NEWEST = 4
# The extra room is for messages that match, or sound like a plan, at least this well; 1 lost
# changed plans in busy chats, and no floor showed a fifth more for nothing.
BUSY_FLOOR = 0.5
# When there is too much to read, a reply is worth this share of what it answers.
REPLY = 0.9
# The messages that match the question best go last, whatever they sound like.
BEST = 10
# Looking again: what being in the chat of someone named adds to a message, and the least it must
# be worth to be shown.
AGAIN_NAMED = 0.5
AGAIN_FLOOR = 0.4
ASKS_WHEN = re.compile(r"\b(when|schedule|what (time|days?)|which days?)\b", re.IGNORECASE)
_WHEN = re.compile(rf"\b({'|'.join(WEEKDAYS)})s?\b|\b\d{{1,2}}(:\d\d|\s?[ap]m)\b", re.IGNORECASE)
_CAPITALIZED = re.compile(r"\b[A-Z][a-z]+")


def _close(ranked: Sequence[tuple[float, Chat]]) -> list[Chat]:
    """The best chat, and the next when it matches nearly as well."""
    return [c for score, c in ranked[:LOOK_CHATS] if score >= CLOSE_SECOND * ranked[0][0]]


def _fresh(chat: Chat, index: int, newest: datetime) -> float:
    days = (newest - chat.messages[index].at).total_seconds() / 86_400
    return 1 - AGE_DISCOUNT * min(days / 30, 1)


class Look:
    """The messages shown for one question, chosen by code."""

    def __init__(self, chats: Sequence[Chat], ranker: Ranker | None = None) -> None:
        self._chats = chats
        self._rank = ranker or Ranker(chats)
        self.opened: dict[str, Chat] = {}
        # The last look showed only a few messages of these, so a second look may still open them.
        self.peeked: list[Chat] = []
        # The chats and message indexes the last look showed.
        self.shown: list[tuple[Chat, list[int]]] = []
        # The question asks for a day or an hour.
        self._asks_when = False
        self._topic: frozenset[str] = frozenset()
        # The messages earlier looks showed, by chat and index.
        self._read: set[tuple[str, int]] = set()

    def first(self, question: str) -> bool:
        """Show the chats of the people the question names, else the chats that match its topic
        best. False when neither matches."""
        self._asks_when = bool(ASKS_WHEN.search(question))
        names = self._named(question)
        spoken = words(" ".join(names))
        topic = stems(" ".join(w for w in topic_words(question) if w not in spoken))
        self._topic = topic
        if names:
            found = self._people(names, topic)
            self._told_by_others(names, topic)
            self._follow(question, topic)
            return found or bool(self.shown)
        ranked = self._rank.best(topic, self._chats)
        if not ranked:
            return False
        chosen = _close(ranked)
        self._show(chosen, topic)
        self._peek([s for s in ranked if s[1] not in chosen], topic, ranked[0][0])
        self._follow(question, topic)
        self._add_strays(topic)
        return True

    def least_useful(self) -> list[tuple[Chat, int]]:
        """What the last look showed, in the order to leave it out when it is too much to read:
        what matches the question and sounds like a plan least first, the best matches last."""
        own = {c.id: self._rank.own(c, self._topic) for c, _ in self.shown}
        best = max((max(scores, default=0.0) for scores in own.values()), default=0.0) or 1.0
        newest = max((c.last_at for c, _ in self.shown), default=None)
        if newest is None:
            return []
        matches = sorted(
            (own[c.id][i], c.messages[i].at, c.id, i) for c, rows in self.shown for i in rows
        )
        last = {(ident, index) for _, _, ident, index in matches[-BEST:]}
        worths: list[tuple[bool, float, datetime, Chat, int]] = []
        for chat, rows in self.shown:
            plans = self._rank.plans(chat) or [0.0] * len(chat.messages)
            worth = [
                (score / best + plan) * _fresh(chat, index, newest)
                for index, (score, plan) in enumerate(zip(own[chat.id], plans, strict=True))
            ]
            for index in rows:
                answered = REPLY * worth[index - 1] if index else 0.0
                value = max(worth[index], answered)
                kept = (chat.id, index) in last
                worths.append((kept, value, chat.messages[index].at, chat, index))
        return [(chat, index) for *_, chat, index in sorted(worths, key=lambda w: w[:3])]

    @property
    def topic(self) -> frozenset[str]:
        """The stems of what the last look was about."""
        return self._topic

    def leave_out(self, chat: Chat, index: int) -> None:
        self.shown = [
            (c, [i for i in rows if c.id != chat.id or i != index]) for c, rows in self.shown
        ]

    def _add_peek(self, chat: Chat, rows: Sequence[int]) -> None:
        self.peeked.append(chat)
        self.shown.append((chat, list(rows)))

    def _seen(self) -> set[str]:
        return {c.id for c, _ in self.shown}

    def _add_strays(self, topic: frozenset[str]) -> None:
        """The best messages of all that are not shown yet: a chat with one strong match can rank
        far below chats that touch on the topic often."""
        if not topic or not STRAYS:
            return
        seen = {(c.id, i) for c, rows in self.shown for i in rows}
        found = [
            (score, message.at, chat, index)
            for chat in self._chats
            for index, (score, message) in enumerate(
                zip(self._rank.own(chat, topic), chat.messages, strict=True)
            )
            if score > 0 and (chat.id, index) not in seen
        ]
        rows_of = {c.id: set(rows) for c, rows in self.shown}
        for _, _, chat, index in heapq.nlargest(STRAYS, found, key=lambda f: f[:2]):
            if chat.id not in rows_of:
                self._add_peek(chat, [])
            around = range(max(0, index - 1), min(len(chat.messages), index + 2))
            rows_of.setdefault(chat.id, set()).update(around)
        self.shown = [(c, sorted(rows_of[c.id])) for c, _ in self.shown]

    def _told_by_others(self, names: Sequence[str], topic: frozenset[str]) -> None:
        """What someone else wrote about the people asked about: "Petra says dinner is at 5 now"."""
        asked = stems(" ".join(names))
        seen = self._seen()
        told = [
            (score, message.at, index, chat)
            for chat in self._chats
            if chat.id not in seen and topic
            for index, (score, message) in enumerate(
                zip(self._rank.own(chat, topic), chat.messages, strict=True)
            )
            if asked & stems(message.text) and score >= self._rank.whole(topic) / 2
        ]
        for _, _, index, chat in sorted(told, key=lambda t: t[:2], reverse=True)[:1]:
            self._add_peek(chat, self._around(chat, index))

    def _follow(self, question: str, topic: frozenset[str]) -> None:
        """When the best message names someone the question doesn't ("we found an electrician,
        Desmond"), the answer may be in that person's own chat."""
        best = self._best_shown(topic)
        sources = self._naming(question) or ([best] if best else [])
        # Two people can share a nickname: the one whose own chat is about the topic is meant.
        found = [
            (self._rank.chat(theirs, topic), chat.messages[index].at, chat, index, theirs, name)
            for chat, index in sources
            for theirs, name in self._people_in(chat.messages[index].text, question)
        ]
        if not found:
            return
        _, _, chat, index, theirs, name = max(found, key=lambda f: f[:2])
        if not any(c.id == chat.id and index in rows for c, rows in self.shown):
            self._add_peek(chat, self._around(chat, index))
        if theirs.id not in self._seen():
            self._add_peek(theirs, self._few(theirs, topic, name))

    def _people_in(self, text: str, question: str) -> list[tuple[Chat, str]]:
        """The first person a message names and the question doesn't, with their closest chat."""
        for name in _CAPITALIZED.findall(text):
            if name not in question and self._names_someone(name):
                return [(min(named(self._chats, name), key=lambda c: len(participants(c))), name)]
        return []

    def _few(self, chat: Chat, topic: frozenset[str], who: str) -> Sequence[int]:
        """The best messages of someone the question doesn't name, or when that is about nothing in
        their chat, the ones that give days and hours."""
        scores = self._rank.own(chat, topic)
        top = max(range(len(scores)), key=lambda i: (scores[i], i))
        if scores[top] >= self._rank.whole(topic) / 2:
            return self._around(chat, top)
        return self._scheduled(chat, who, PEEK_MESSAGES)

    def _naming(self, question: str) -> list[tuple[Chat, int]]:
        """The messages with a name from the question that is nobody's in the chats, such as
        a nickname: "everyone calls Elin Sparky"."""
        others = question.split()[1:]
        unknown = {
            word.casefold()
            for word in _CAPITALIZED.findall(" ".join(others))
            if word.casefold() not in ASKING and not self._names_someone(word)
        }
        if not unknown:
            return []
        return [
            (chat, index)
            for chat in self._chats
            for index, message in enumerate(chat.messages)
            if unknown & words(message.text)
        ]

    def _best_shown(self, topic: frozenset[str]) -> tuple[Chat, int] | None:
        scored = [
            (scores[index], chat, index)
            for chat, rows in self.shown
            for scores in [self._rank.own(chat, topic)]
            for index in rows
        ]
        top = max(scored, key=lambda s: (s[0], s[1].messages[s[2]].at), default=None)
        return (top[1], top[2]) if top and topic and top[0] > 0 else None

    def _peek(self, rest: Sequence[tuple[float, Chat]], topic: frozenset[str], top: float) -> None:
        """Add the best messages of the next chats to what is shown."""
        for score, chat in rest[:PEEKS]:
            if score < PEEK_FLOOR * top:
                return
            scores = self._rank.own(chat, topic)
            best = max(range(len(scores)), key=lambda i: (scores[i], i))
            self._add_peek(chat, self._around(chat, best))

    @staticmethod
    def _around(chat: Chat, index: int) -> range:
        first = max(0, index - LOOK_BEFORE)
        return range(first, min(len(chat.messages), first + PEEK_MESSAGES))

    def second(self, question: str) -> bool:
        """Show chats not opened yet that match at least half of the question's topic."""
        self._topic = topic = stems(" ".join(topic_words(question)))
        rest = [c for c in self._chats if c.id not in self.opened]
        half = self._rank.whole(topic) / 2
        ranked = [(score, c) for score, c in self._rank.best(topic, rest) if score >= half]
        return bool(ranked) and self._show(_close(ranked), topic)

    def again(self, query: str, ranker: Ranker | None = None) -> bool:
        """Show the best messages no look has shown yet, from any chat, for new search words. The
        ranker is the search by meaning for those words; without it, words alone count. False when
        nothing left matches. A message left out of an earlier prompt was not shown."""
        self._read |= {(c.id, i) for c, rows in self.shown for i in rows}
        self._rank = ranker or Ranker(self._chats)
        names = self._named(query)
        spoken = words(" ".join(names))
        topic = stems(" ".join(w for w in topic_words(query) if w not in spoken))
        self._topic = topic
        theirs = {c.id for name in names for c in named(self._chats, name)}
        own = {c.id: self._rank.own(c, topic, " ".join(names)) for c in self._chats}
        whole = self._rank.whole(topic) or 1.0
        newest = max((c.last_at for c in self._chats if c.messages), default=None)
        best = max((max(scores, default=0.0) for scores in own.values()), default=0.0)
        if newest is None or (best <= 0 and not theirs):
            return False
        ranked: list[tuple[float, datetime, Chat, int]] = []
        for chat in self._chats:
            # What changes a plan often doesn't name it, so its sound counts, but only as far as
            # the chat is about the words at all.
            fit = max(own[chat.id], default=0.0) / best if best > 0 else 0.0
            named_here = AGAIN_NAMED if chat.id in theirs else 0.0
            plans = self._rank.plans(chat) or [0.0] * len(chat.messages)
            for index, (score, plan) in enumerate(zip(own[chat.id], plans, strict=True)):
                value = score / whole + named_here + plan * fit
                value *= _fresh(chat, index, newest)
                if value >= AGAIN_FLOOR and (chat.id, index) not in self._read:
                    ranked.append((value, chat.messages[index].at, chat, index))
        ranked.sort(key=lambda found: found[:2], reverse=True)
        kept: dict[str, set[int]] = {}
        for _, _, chat, index in ranked:
            rows = kept.setdefault(chat.id, set())
            rows |= {
                i
                for i in range(index - LOOK_BEFORE, index + 2)
                if 0 <= i < len(chat.messages) and (chat.id, i) not in self._read
            }
            if sum(map(len, kept.values())) >= LOOK_MESSAGES:
                break
        self.shown = [(c, sorted(kept[c.id])) for c in self._chats if c.id in kept]
        self.peeked = [c for c, _ in self.shown if c.id not in self.opened]
        return bool(self.shown)

    def _people(self, names: Sequence[str], topic: frozenset[str]) -> bool:
        """Their messages about the topic, with what came right after and the newest ones; without
        a mention, the newest messages."""
        who = " ".join(names)
        theirs = self._chats_of(names)
        ranked = self._rank.best(topic, theirs)
        sure = ranked and ranked[0][0] >= self._rank.whole(topic) / 2
        if len(names) > 1 and not sure:
            # Several people, and no chat they share is clearly about it: each one's own chat too.
            own = [self._best_with(name, topic) for name in names]
            chosen = list({c.id: c for c in [*own, *theirs[:1]] if c is not None}.values())
            if chosen:
                return self._show(chosen[:PEOPLE_CHATS], topic, who, limit=PEOPLE_MESSAGES)
        if ranked:
            return self._show(_close(ranked), topic, who)
        if not theirs:
            return False
        # Their own chat before a group they are in.
        closest = min(theirs, key=lambda c: len(participants(c)))
        return self._show([closest], frozenset(), limit=LOOK_MESSAGES // 2)

    def _chats_of(self, names: Sequence[str]) -> list[Chat]:
        """The chats these people share, newest first."""
        each = [named(self._chats, name) for name in names]
        shared = set.intersection(*({c.id for c in found} for found in each))
        return [c for c in each[0] if c.id in shared]

    def _best_with(self, name: str, topic: frozenset[str]) -> Chat | None:
        theirs = named(self._chats, name)
        ranked = self._rank.best(topic, theirs)
        if ranked and ranked[0][0] >= self._rank.whole(topic) / 2:
            return ranked[0][1]
        return min(theirs, key=lambda c: len(participants(c)), default=None)

    def _named(self, question: str) -> list[str]:
        """The people a question names."""
        names: list[str] = []
        for word in _CAPITALIZED.findall(question):
            if self._names_someone(word) and not any(word in n.split() for n in names):
                names.append(self._full_name(question, word))
        return names

    def _names_someone(self, word: str) -> bool:
        """A whole word of a chat's name or of one of its people ("Is" is not "Chris")."""
        wanted = word.casefold()
        if wanted in ASKING:
            return False
        return any(
            wanted in words(label)
            for chat in self._chats
            for label in (chat.name, *participants(chat))
        )

    def _full_name(self, question: str, first: str) -> str:
        """ "Sam Keller" when the question says so and a chat has that name: two people can share
        a first name."""
        found = re.search(rf"\b{re.escape(first)} [A-Z][a-z]+", question)
        return found[0] if found and named(self._chats, found[0]) else first

    def _show(
        self,
        chats: Sequence[Chat],
        topic: frozenset[str],
        who: str = "",
        limit: int = LOOK_MESSAGES,
    ) -> bool:
        """Excerpts of these chats, sharing one message limit."""
        self.opened |= {c.id: c for c in chats}
        self.peeked = []
        self.shown = [(c, self._excerpt(c, topic, who, limit // len(chats))) for c in chats]
        return True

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
        plans = self._rank.plans(chat)
        if limit < end and best > 0 and any(plans):
            return self._plan_talk(chat, scores, plans, limit * BUSY_ROOM)
        # Without the boost for who wrote it, which would make a word in passing a mention.
        plain = max(self._rank.own(chat, topic), default=0.0)
        if self._asks_when and plain < self._rank.whole(topic) / 2:
            return self._scheduled(chat, who, limit)
        if best <= 0:
            return self._tail(chat, limit)
        # A word or two in passing is no mention when another message says much more.
        mentions = [i for i, score in enumerate(scores) if score >= best / 2]
        first = max(0, mentions[0] - LOOK_BEFORE)
        if end - first <= limit:
            # What came earlier in a short stretch: "same place" and "I'll do yours" refer back.
            return self._tail(chat, limit)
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

    @staticmethod
    def _plan_talk(
        chat: Chat, scores: Sequence[float], plans: Sequence[float], limit: int
    ) -> list[int]:
        """From a long chat: the best match, then the messages that match or sound most like a plan,
        each with the reply to it. What changes a plan often doesn't name it ("ugh stuck at work,
        can we make it an hour later")."""
        messages, best = chat.messages, max(scores)

        def worth(index: int) -> tuple[bool, float]:
            fresh = _fresh(chat, index, messages[-1].at)
            return index == top, (scores[index] / best + plans[index]) * fresh

        top = max(range(len(scores)), key=lambda i: (scores[i], i))
        kept = set(range(max(0, len(messages) - BUSY_NEWEST), len(messages)))
        for index in sorted(range(len(messages)), key=worth, reverse=True):
            pair = {index, min(index + 1, len(messages) - 1)}
            if len(kept | pair) > limit / BUSY_ROOM and worth(index)[1] < BUSY_FLOOR:
                break
            if len(kept | pair) <= limit:
                kept |= pair
        return sorted(kept)
