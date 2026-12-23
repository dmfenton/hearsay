"""One question in, one short answer out. The texts never leave this process."""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime

from hearsay import agent, engine, feed, paths
from hearsay.model import DEFAULT_MODEL, ModelUnavailable

# A question, not a pasted document.
QUESTION_CHARS = 500


class InputError(ValueError):
    """A short reason the arguments were refused."""


def saved_model() -> str | None:
    try:
        settings = json.loads(paths.settings_file().read_text())
    except (OSError, ValueError):
        return None
    chosen = settings.get("model") if isinstance(settings, dict) else None
    return chosen if isinstance(chosen, str) and chosen else None


def model_id() -> str:
    return saved_model() or DEFAULT_MODEL


def ask(question: str, *, days: int = feed.MAX_DAYS) -> dict[str, object]:
    if not question.strip() or len(question) > QUESTION_CHARS:
        raise InputError("question_empty_or_too_long")
    if not 1 <= days <= feed.MAX_DAYS:
        raise InputError("days_out_of_range")
    started = time.monotonic()
    now = datetime.now(UTC)
    # The helper's fresh read of the texts (several seconds) runs while the model loads.
    with ThreadPoolExecutor(max_workers=1) as pool:
        reading = pool.submit(feed.load, days=days, now=now)
        with one_model(wait=True):
            try:
                model = engine.load(model_id(), paths.prepared_file(), agent.PREFIX)
            except ModelUnavailable as error:
                return {"status": "model_unavailable", "reason": str(error)}
            texts = reading.result()
            if texts.state == "unavailable":
                return {"status": "texts_unavailable", "sources": dict(texts.sources)}
            result = agent.ask(model, texts.chats, question, now=now)
            model.close()
    seconds = round(time.monotonic() - started, 1)
    return {**result.as_json(), "feed": texts.state, "seconds": seconds}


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


def prepare() -> dict[str, object]:
    """Have the model read its fixed instructions once and keep that work on disk, so every
    question starts there. Setup runs it; the first question after an upgrade does it too.
    Nothing runs in the background: between questions Hearsay holds no model in memory."""
    with one_model(wait=True):
        try:
            model = engine.load(model_id(), paths.prepared_file(), agent.PREFIX)
        except ModelUnavailable as error:
            return {"status": "model_unavailable", "reason": str(error)}
        changed = model.prepare()
    return {"status": "prepared" if changed else "unchanged"}
