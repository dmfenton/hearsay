"""Search by meaning, an experiment beside `rank.py`: "tooth fixed" finds "appointment for a crown".

Each message is embedded with its neighbours, since "works for me" says nothing alone. How much a
message stands out for a question is added to its score by words, so names, codes and rare words
still count in full.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from hearsay.feed import Chat
from hearsay.rank import AGE_DISCOUNT, Ranker

type Vector = Sequence[float]
# Messages on each side that are embedded with one.
AROUND = 1
# limit: the prompts EmbeddingGemma was trained with for search.
QUERY = "task: search result | query: {}"
PASSAGE = "title: {} | text: {}"
# A message this many standard deviations above the usual similarity starts to count, and at
# FULL counts as much as one that has every word of the question, times the weight.
START = 1.5
FULL = 5.0
WEIGHT = 1.0


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> Sequence[Vector]: ...


class LiteRtEmbedder:
    """An embedding model on LiteRT-LM, the engine that also runs Gemma 4 E4B."""

    def __init__(self, weights: Path, cache: Path, *, size: int = 256, gpu: bool = True) -> None:
        lm: Any = importlib.import_module("litert_lm")
        backend = lm.Backend.GPU() if gpu else lm.Backend.CPU()
        self._engine: Any = lm.EmbeddingEngine(str(weights), backend=backend, cache_dir=str(cache))
        self._options: Any = lm.EmbeddingOptions(normalize=True, output_size=size)

    def embed(self, texts: Sequence[str]) -> Sequence[Vector]:
        return [self._engine.compute_embedding(t, self._options).embedding for t in texts]

    def close(self) -> None:
        self._engine.close()


def passages(chat: Chat) -> list[str]:
    """What is embedded for each message: it and its neighbours, under the chat's name."""
    texts = [f"{m.sender}: {m.text}" for m in chat.messages]
    return [
        PASSAGE.format(chat.name, "\n".join(texts[max(0, i - AROUND) : i + AROUND + 1]))
        for i in range(len(texts))
    ]


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def standouts(query: Vector, vectors: Mapping[str, Sequence[Vector]]) -> dict[str, list[float]]:
    """0 to 1 for each message of each chat: how far its similarity stands out from the rest."""
    raw = {ident: [_dot(query, v) for v in rows] for ident, rows in vectors.items()}
    every = [s for rows in raw.values() for s in rows]
    if len(every) < 2:
        return {ident: [0.0] * len(rows) for ident, rows in raw.items()}
    mean = sum(every) / len(every)
    spread = math.sqrt(sum((s - mean) ** 2 for s in every) / len(every)) or 1.0
    return {
        ident: [min(1.0, max(0.0, ((s - mean) / spread - START) / (FULL - START))) for s in rows]
        for ident, rows in raw.items()
    }


class MeaningRanker(Ranker):
    """Scores by words as before (1 is every topic word), plus what stands out by meaning."""

    def __init__(
        self, chats: Sequence[Chat], meaning: Mapping[str, Sequence[float]], weight: float = WEIGHT
    ) -> None:
        super().__init__(chats)
        self._meaning = meaning
        self._share = weight

    def whole(self, topic: frozenset[str]) -> float:
        return 1.0

    def own(self, chat: Chat, topic: frozenset[str], who: str = "") -> list[float]:
        full = super().whole(topic) or 1.0
        found = zip(super().own(chat, topic, who), self._meaning[chat.id], strict=True)
        return [words / full + self._share * meaning for words, meaning in found]

    def chat(self, chat: Chat, topic: frozenset[str]) -> float:
        by_words = super().chat(chat, topic) / (super().whole(topic) or 1.0)
        best = 0.0
        for message, meaning in zip(chat.messages, self._meaning[chat.id], strict=True):
            days = (self._newest - message.at).total_seconds() / 86_400 if self._newest else 0.0
            best = max(best, meaning * (1 - AGE_DISCOUNT * min(days / 30, 1)))
        return by_words + self._share * best
