"""Which messages a question is about.

Every topic word counts by how rare it is in the owner's texts, so in a busy month of messages
"dentist" finds the dentist and "coming" hardly matters. A message also gets some credit for
topic words in the messages around it, and newer messages win near-ties.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

from hearsay.dates import WEEKDAYS
from hearsay.feed import Chat

# Words that say what is asked, or when, rather than what about.
_ASKING = """
what when where which whose who whom why how does did didn't don't doesn't do still need have has
had there this that these those from will would should could can going gonna about time date day
days with without anything something someone anyone they them their theirs been just your yours
the and for are was were is isn't aren't am be being not now you our ours out off any his her hers
him she he its it in on at of to by or if so my me we us get got go say says said tell told know
think want some all into over than then too yes week weekend month today tonight tomorrow tmrw
yesterday next last ever already agree many much text texts message messages chat
"""
ASKING = frozenset(_ASKING.split()) | frozenset(WEEKDAYS)
_TOKEN = re.compile(r"\w[\w'\u2019]*", re.UNICODE)
# Topic words shorter than this say little, unless they are in capitals (an airport code).
TOPIC_WORD_CHARS = 3
# How far around a message its neighbours' words count, and for how much.
NEIGHBOURS = 2
NEIGHBOUR_WEIGHT = 0.5
# "When does Lucy land?": Lucy's own messages count this much more.
SPEAKER_WEIGHT = 1.5
# A month-old match counts this much less than one from the newest day.
AGE_DISCOUNT = 0.3


@lru_cache(maxsize=65_536)
def stem(word: str) -> str:
    """ "arriving", "arrives" and "arrive" as one word; crude, but the same for both sides."""
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    if len(word) > 3 and word[-1] == word[-2]:
        word = word[:-1]
    return word.removesuffix("e") if len(word) > 3 else word


def _plain(token: str) -> str:
    return token.casefold().replace("\u2019", "'").removesuffix("'s")


def stems(text: str) -> frozenset[str]:
    return frozenset(stem(_plain(token)) for token in _TOKEN.findall(text))


def topic_words(text: str) -> list[str]:
    """What a question is about, in order: no question words, days or very short words."""
    kept: list[str] = []
    for token in _TOKEN.findall(text):
        word = _plain(token)
        short = len(word) < TOPIC_WORD_CHARS and not (token.isupper() and len(word) > 1)
        if word not in ASKING and not short and word not in kept:
            kept.append(word)
    return kept


class Ranker:
    """Scores messages and chats against a question's topic."""

    def __init__(self, chats: Sequence[Chat]) -> None:
        self._chats = chats
        self._stems = {c.id: [stems(m.text) for m in c.messages] for c in chats}
        self._titles = {c.id: stems(c.name) for c in chats}
        self._counts = Counter(s for rows in self._stems.values() for row in rows for s in row)
        self._total = sum(len(rows) for rows in self._stems.values())
        self._newest = max((c.last_at for c in chats if c.messages), default=None)

    def _weight(self, found: frozenset[str]) -> float:
        return sum(math.log(1 + self._total / (1 + self._counts[s])) for s in found)

    def whole(self, topic: frozenset[str]) -> float:
        """The score of a message that covers the whole topic."""
        return self._weight(topic)

    def plans(self, chat: Chat) -> Sequence[float]:
        """How much each message sounds like it settles or changes a plan; empty when unknown."""
        return ()

    def own(self, chat: Chat, topic: frozenset[str], who: str = "") -> list[float]:
        """Each message's score by its own words; more when a person asked about wrote it."""
        asked = stems(who)
        return [
            self._weight(topic & row) * (SPEAKER_WEIGHT if asked & stems(m.sender) else 1)
            for row, m in zip(self._stems[chat.id], chat.messages, strict=True)
        ]

    def chat(self, chat: Chat, topic: frozenset[str]) -> float:
        """The chat's best message, with its neighbours, the chat's name and its age."""
        title = topic & self._titles[chat.id]
        rows = self._stems[chat.id]
        best = 0.0
        for index, row in enumerate(rows):
            found = topic & row
            if not found:
                continue
            around = rows[max(0, index - NEIGHBOURS) : index + NEIGHBOURS + 1]
            near = (topic & frozenset().union(*around)) - found - title
            score = self._weight(found | title) + NEIGHBOUR_WEIGHT * self._weight(near)
            if self._newest is not None:
                days = (self._newest - chat.messages[index].at).total_seconds() / 86_400
                score *= 1 - AGE_DISCOUNT * min(days / 30, 1)
            best = max(best, score)
        return best

    def best(self, topic: frozenset[str], among: Sequence[Chat]) -> list[tuple[float, Chat]]:
        """The chats that mention the topic, best first."""
        scored = [(self.chat(c, topic), c) for c in among] if topic else []
        return sorted((s for s in scored if s[0] > 0), key=lambda s: s[0], reverse=True)
