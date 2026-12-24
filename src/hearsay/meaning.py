"""Search by meaning: "tooth fixed" finds "appointment for a crown".

Each message is embedded with its neighbours, since "works for me" says nothing alone, and by
itself, since neighbours about something else hide what it says. How much a message stands out for
a question is added to its score by words (`rank.py`), so names, codes and rare words still count
in full. The vectors are kept in one owner-only file, for the messages of the last 30 days, so
each message is embedded once.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import time
from collections.abc import Mapping, Sequence
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, Protocol
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from hearsay.answer import TEXT_CHARS
from hearsay.feed import Chat, Message
from hearsay.model import MEANING_MODEL, ModelUnavailable, weights_file
from hearsay.rank import AGE_DISCOUNT, Ranker

type Vectors = NDArray[np.float32]
# Messages on each side that are embedded with one.
AROUND = 1
# limit: the longest vector EmbeddingGemma 2 (270M) gives; 128 found clearly less.
SIZE = 768
# limit: the prompts EmbeddingGemma was trained with for search.
QUERY = "task: search result | query: {}"
PASSAGE = "title: {} | text: {}"
# A message this many standard deviations above the usual similarity starts to count, and at
# FULL counts as much as one that has every word of the question, times the weight.
START = 1.5
FULL = 5.0
WEIGHT = 2.0


class Embedder(Protocol):
    def embed(self, text: str) -> Sequence[float] | None:
        """None when the model refuses this text."""
        ...


class LiteRtEmbedder:
    """EmbeddingGemma on LiteRT-LM, the engine that also runs Gemma 4 E4B."""

    def __init__(self, cache: Path, weights: Path | None = None) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            lm: Any = importlib.import_module("litert_lm")
            lm.set_min_log_severity(lm.LogSeverity.ERROR)
            hub: Any = importlib.import_module("huggingface_hub")
            found = weights or hub.hf_hub_download(
                MEANING_MODEL, weights_file(MEANING_MODEL), local_files_only=True
            )
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._engine: Any = lm.EmbeddingEngine(
                str(found), backend=lm.Backend.GPU(), cache_dir=str(cache)
            )
            self._options: Any = lm.EmbeddingOptions(normalize=True, output_size=SIZE)
        except Exception as error:  # an absent package or weights are one typed state
            raise ModelUnavailable(type(error).__name__) from error

    def embed(self, text: str) -> Sequence[float] | None:
        try:
            vector: Sequence[float] = self._engine.compute_embedding(text, self._options).embedding
        except RuntimeError:  # its own error for a text it can't take, such as a very long one
            return None
        return vector

    def close(self) -> None:
        self._engine.close()


def passages(chat: Chat) -> list[str]:
    """What is embedded for each message: it and its neighbours, under the chat's name. Of a long
    one, only what the answering model is shown: the search model refuses texts of several
    thousand characters."""
    texts = [f"{m.sender}: {' '.join(m.text.split())[:TEXT_CHARS]}" for m in chat.messages]
    return [
        PASSAGE.format(chat.name, "\n".join(texts[max(0, i - AROUND) : i + AROUND + 1]))
        for i in range(len(texts))
    ]


def alone(message: Message) -> str:
    """What is embedded for a message by itself."""
    return PASSAGE.format("none", " ".join(message.text.split())[:TEXT_CHARS])


@cache
def _plan_weights() -> NDArray[np.float32]:
    with resources.files("hearsay").joinpath("plans.npy").open("rb") as file:
        weights: NDArray[np.float32] = np.load(file, allow_pickle=False)
    return weights


def plan_chance(vector: Sequence[float] | Vectors) -> float:
    """0 to 1: how much a message sounds like it settles or changes a plan ("can we make it an
    hour later"), not small talk. The weights come from scripts/train-plans.py."""
    weights = _plan_weights()
    return float(
        1 / (1 + np.exp(-(np.asarray(vector, dtype=np.float32) @ weights[:-1] + weights[-1])))
    )


def _deviations(similarities: NDArray[np.float64]) -> NDArray[np.float64]:
    """How many standard deviations each is above the usual; NaN stays NaN."""
    known = similarities[~np.isnan(similarities)]
    if not known.size:
        return similarities
    return (similarities - known.mean()) / (float(known.std()) or 1.0)


def _key(passage: str) -> bytes:
    return hashlib.sha256(f"{MEANING_MODEL} {SIZE}\n{passage}".encode()).digest()


class Index:
    """Two vectors for every message, with its neighbours and by itself, on disk between
    questions."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._rows: dict[bytes, Vectors] = {}
        try:
            with np.load(path, allow_pickle=False) as saved:
                keys, vectors = saved["keys"], saved["vectors"].astype(np.float32)
                self._rows = {bytes(k): v for k, v in zip(keys, vectors, strict=True)}
        except (
            OSError,
            ValueError,
            KeyError,
            EOFError,
            BadZipFile,
        ):  # none yet, or unreadable: start over
            pass

    def add(self, chats: Sequence[Chat], embedder: Embedder, seconds: float) -> int:
        """Embed messages that have no vector yet, newest first, for this long at most. Returns
        how many are left; the next question goes on with them. One the model refuses is found by
        its words alone."""
        rows = [
            (m.at, text)
            for chat in chats
            for m, passage in zip(chat.messages, passages(chat), strict=True)
            for text in (passage, alone(m))
        ]
        rows.sort(key=lambda row: row[0], reverse=True)
        missing = {key: text for _, text in rows if (key := _key(text)) not in self._rows}
        left = len(missing)
        ends = time.monotonic() + seconds
        for key, text in missing.items():
            if time.monotonic() >= ends:
                break
            left -= 1
            vector = embedder.embed(text)
            if vector is not None:
                self._rows[key] = np.asarray(vector, dtype=np.float32)
        return left

    def keep_only(self, chats: Sequence[Chat]) -> None:
        """Forget every message that is not in these chats."""
        current = {_key(text) for chat in chats for text in passages(chat)}
        current |= {_key(alone(m)) for chat in chats for m in chat.messages}
        self._rows = {key: row for key, row in self._rows.items() if key in current}

    def save(self) -> None:
        if not self._rows:
            self._path.unlink(missing_ok=True)
            return
        partial = self._path.with_suffix(".partial.npz")
        partial.unlink(missing_ok=True)
        with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            np.savez(
                f,
                keys=np.frombuffer(b"".join(self._rows), dtype=np.uint8).reshape(-1, 32),
                vectors=np.stack(list(self._rows.values())).astype(np.float16),
            )
        partial.replace(self._path)

    def standouts(
        self, queries: Sequence[Sequence[float]], chats: Sequence[Chat]
    ) -> dict[str, list[float]]:
        """0 to 1 for each message of each chat: how far its similarity to the closest of the
        questions stands out from the rest. 0 for one with no vector yet."""
        asked = np.asarray(queries, dtype=np.float32).T
        blank = np.full(SIZE, np.nan, dtype=np.float32)

        def deviations(texts: Sequence[str]) -> NDArray[np.float64]:
            rows = [self._rows.get(_key(text), blank) for text in texts]
            similar = np.array(rows, dtype=np.float32).reshape(-1, SIZE) @ asked
            return np.stack([_deviations(column) for column in similar.T.astype(np.float64)])

        both = np.stack(
            [
                deviations([text for chat in chats for text in passages(chat)]),
                deviations([alone(m) for chat in chats for m in chat.messages]),
            ]
        )
        # The average of the two, or the one there is; 0 for neither.
        average = np.nansum(both, axis=0) / np.maximum((~np.isnan(both)).sum(axis=0), 1)
        closest = average.max(axis=0)
        rest = iter(np.clip((closest - START) / (FULL - START), 0.0, 1.0).tolist())
        return {chat.id: [next(rest) for _ in chat.messages] for chat in chats}

    def ranker(
        self,
        question: str,
        chats: Sequence[Chat],
        embedder: Embedder,
        askings: Sequence[str] = (),
    ) -> Ranker:
        """Askings are other ways to ask the question."""
        embedded = [embedder.embed(QUERY.format(asked)) for asked in (question, *askings)]
        queries = [query for query in embedded if query is not None]
        if not queries:
            return Ranker(chats)
        return MeaningRanker(chats, self.standouts(queries, chats), self.plans(chats))

    def plans(self, chats: Sequence[Chat]) -> dict[str, list[float]]:
        """How much each message sounds like a plan; 0 for one not embedded yet."""

        def chance(message: Message) -> float:
            row = self._rows.get(_key(alone(message)))
            return 0.0 if row is None else plan_chance(row)

        return {chat.id: [chance(m) for m in chat.messages] for chat in chats}


class MeaningRanker(Ranker):
    """Scores by words as before (1 is every topic word), plus what stands out by meaning."""

    def __init__(
        self,
        chats: Sequence[Chat],
        meaning: Mapping[str, Sequence[float]],
        plans: Mapping[str, Sequence[float]] | None = None,
        weight: float = WEIGHT,
    ) -> None:
        super().__init__(chats)
        self._meaning = meaning
        self._plans = plans or {}
        self._share = weight

    def plans(self, chat: Chat) -> Sequence[float]:
        return self._plans.get(chat.id, ())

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
