"""One question in, one short answer out. The texts never leave this process."""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime

from hearsay import answer, engine, feed, paths, reword
from hearsay.meaning import Index, LiteRtEmbedder
from hearsay.model import DEFAULT_MODEL, RETIRED_PICKS, ModelUnavailable

# A question, not a pasted document.
QUESTION_CHARS = 500
# limit: how long one question may spend on messages not embedded yet, about 300 of them. The
# newest go first; the rest wait for the next question and are found by their words until then.
EMBED_SECONDS = 10.0
# Setup saves the vectors this often, so stopping it loses little.
SAVE_EVERY_SECONDS = 30.0


class InputError(ValueError):
    """A short reason the arguments were refused."""


def _settings() -> dict[str, object]:
    try:
        settings = json.loads(paths.settings_file().read_text())
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def saved_model() -> str | None:
    chosen = _settings().get("model")
    return chosen if isinstance(chosen, str) and chosen else None


def chosen_by_hand() -> bool:
    """The owner named the saved model, so setup keeps it. Before 1.1.0 nothing recorded that; an
    old automatic pick counts as automatic."""
    by_hand = _settings().get("by_hand")
    return by_hand if isinstance(by_hand, bool) else saved_model() not in (None, *RETIRED_PICKS)


def save_model(model_id: str, *, by_hand: bool) -> None:
    settings = {"model": model_id, "by_hand": by_hand}
    paths.settings_file().write_text(json.dumps(settings, indent=2) + "\n")


def model_id() -> str:
    return saved_model() or DEFAULT_MODEL


def ask(question: str, *, days: int = feed.MAX_DAYS) -> dict[str, object]:
    if not question.strip() or len(question) > QUESTION_CHARS:
        raise InputError("question_empty_or_too_long")
    if not 1 <= days <= feed.MAX_DAYS:
        raise InputError("days_out_of_range")
    started = time.monotonic()
    now = datetime.now(UTC)
    # The helper's fresh read of the texts (several seconds) runs while the search model loads.
    with ThreadPoolExecutor(max_workers=1) as pool, one_model(wait=True):
        reading = pool.submit(feed.load, days=days, now=now)
        embedder = _embedder()
        try:
            texts = reading.result()
            if texts.state == "unavailable":
                return {"status": "texts_unavailable", "sources": dict(texts.sources)}
            index = _index(embedder, texts, whole=days == feed.MAX_DAYS)
            ranker = None
            if index and embedder and reword.said_plainly(texts.chats, question):
                ranker = index.ranker(question, texts.chats, embedder)
                # Closed before the answering model loads, so their memory doesn't add up.
                embedder.close()
                embedder = None
            try:
                model = engine.load(model_id())
            except ModelUnavailable as error:
                return {"status": "model_unavailable", "reason": str(error)}
            try:
                if index and embedder:
                    ranker = reword.ranker(model, index, embedder, texts.chats, question)
                    embedder.close()
                    embedder = None
                result = answer.ask(model, texts.chats, question, now=now, ranker=ranker)
            finally:
                model.close()
        finally:
            if embedder is not None:
                embedder.close()
    seconds = round(time.monotonic() - started, 1)
    return {**result.as_json(), "feed": texts.state, "seconds": seconds}


def _embedder() -> LiteRtEmbedder | None:
    """None until setup has downloaded it: then words alone find the messages."""
    try:
        return LiteRtEmbedder(paths.compiled())
    except ModelUnavailable:
        return None


def _index(embedder: LiteRtEmbedder | None, texts: feed.Feed, *, whole: bool) -> Index | None:
    if embedder is None:
        return None
    index = Index(paths.index_file())
    index.add(texts.chats, embedder, EMBED_SECONDS)
    if whole:  # a question about fewer days must not drop the older ones
        index.keep_only(texts.chats)
    index.save()
    return index


@contextmanager
def one_model(wait: bool) -> Iterator[bool]:
    """Hold the model lock: one Hearsay model on this Mac at a time (each is several GB).
    Yields False at once, without the lock, when wait is False and another holds it."""
    with paths.model_lock().open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def prepare(progress: Callable[[int], None] = lambda left: None) -> str:
    """The slow first times, done once by setup: embed the last 30 days of messages, and have
    LiteRT-LM compile the answering model for this Mac. Returns a short status."""
    with one_model(wait=True):
        embedder = _embedder()
        if embedder is None:
            return "model_unavailable"
        try:
            texts = feed.load()
            if texts.state == "unavailable":
                return "texts_unavailable"
            index = Index(paths.index_file())
            index.keep_only(texts.chats)
            left = 1
            while left:
                left = index.add(texts.chats, embedder, SAVE_EVERY_SECONDS)
                index.save()
                progress(left)
        finally:
            embedder.close()
        try:
            engine.load(model_id()).close()
        except ModelUnavailable:
            return "model_unavailable"
    return "prepared"
