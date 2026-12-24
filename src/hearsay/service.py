"""One question in, one short answer out. The texts never leave this process."""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from hearsay import answer, crawl, engine, feed, notes, paths
from hearsay.meaning import Index, LiteRtEmbedder
from hearsay.model import DEFAULT_MODEL, RETIRED_PICKS, ModelUnavailable
from hearsay.rank import Ranker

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
    with ThreadPoolExecutor(max_workers=1) as pool, _asking(), one_model(wait=True):
        reading = pool.submit(feed.load, days=days, now=now)
        embedder = _embedder()
        try:
            texts = reading.result()
            if texts.state == "unavailable":
                return {"status": "texts_unavailable", "sources": dict(texts.sources)}
            memory = _memory(texts, now=now, days=days)
            ranker = _ranker(embedder, texts, question, memory, whole=days == feed.MAX_DAYS)
        finally:
            # Closed before the answering model loads, so their memory never adds up.
            if embedder is not None:
                embedder.close()
        try:
            model = engine.load(model_id())
        except ModelUnavailable as error:
            return {"status": "model_unavailable", "reason": str(error)}
        try:
            result = answer.ask(model, texts.chats, question, now=now, ranker=ranker, memory=memory)
        finally:
            model.close()
    seconds = round(time.monotonic() - started, 1)
    return {**result.as_json(), "feed": texts.state, "seconds": seconds}


def _memory(texts: feed.Feed, *, now: datetime, days: int = feed.MAX_DAYS) -> notes.Memory:
    """The notes these messages still back up; none until `hearsay remember` has run."""
    saved = notes.load(paths.notes_file(), model_id())
    return saved.fit(texts.chats, now - timedelta(days=days))


def _embedder() -> LiteRtEmbedder | None:
    """None until setup has downloaded it: then words alone find the messages."""
    try:
        return LiteRtEmbedder(paths.compiled())
    except ModelUnavailable:
        return None


def _ranker(
    embedder: LiteRtEmbedder | None,
    texts: feed.Feed,
    question: str,
    memory: notes.Memory,
    *,
    whole: bool,
) -> Ranker:
    chats = memory.labelled(texts.chats)
    if embedder is None:
        return Ranker(chats)
    index = Index(paths.index_file())
    index.add(chats, embedder, EMBED_SECONDS)
    if whole:  # a question about fewer days must not drop the older ones
        index.keep_only(chats)
    index.save()
    return index.ranker(memory.question(question, texts.chats), chats, embedder)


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


@contextmanager
def _asking() -> Iterator[None]:
    """Tells `remember` that a question is waiting for the model."""
    with paths.asking_lock().open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _question_waits() -> bool:
    with paths.asking_lock().open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
        return False


def remember(minutes: float) -> dict[str, object]:
    """Read the messages that came since the last time and keep notes on them, for this long at
    most. Makes way for a question after the stretch it is on, and goes on the next time."""
    started = time.monotonic()
    ends = started + minutes * 60
    with one_model(wait=True):
        texts = feed.load()
        if texts.state == "unavailable":
            return {"status": "texts_unavailable"}
        memory = _memory(texts, now=datetime.now(UTC))
        if all(memory.unread(chat) == len(chat.messages) for chat in texts.chats):
            # Still saved: notes whose messages are gone must go too.
            notes.save(memory, paths.notes_file(), model_id())
            return {"status": "up_to_date"}
        try:
            model = engine.load(model_id())
        except ModelUnavailable as error:
            return {"status": "model_unavailable", "reason": str(error)}
        try:
            memory, tally = crawl.crawl(
                model,
                texts.chats,
                memory,
                save=lambda now: notes.save(now, paths.notes_file(), model_id()),
                stop=lambda: time.monotonic() >= ends or _question_waits(),
            )
        finally:
            model.close()
    left = sum(len(chat.messages) - memory.unread(chat) for chat in texts.chats)
    seconds = round(time.monotonic() - started, 1)
    counts = {"messages": tally.messages, "notes": tally.kept, "left": left, "seconds": seconds}
    return {"status": "partly_read" if left else "read", **counts}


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
