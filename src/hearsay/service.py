"""One question in, one short answer out. The texts never leave this process."""

from __future__ import annotations

import fcntl
import json
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from hearsay import agent, feed, paths
from hearsay.model import DEFAULT_MODEL, MlxModel, ModelUnavailable

# A question, not a pasted document.
QUESTION_CHARS = 500


class InputError(ValueError):
    """A short reason the arguments were refused."""


def model_id() -> str:
    try:
        settings = json.loads(paths.settings_file().read_text())
    except (OSError, ValueError):
        return DEFAULT_MODEL
    chosen = settings.get("model")
    return chosen if isinstance(chosen, str) and chosen else DEFAULT_MODEL


def ask(question: str, *, days: int = feed.MAX_DAYS) -> dict[str, object]:
    if not question.strip() or len(question) > QUESTION_CHARS:
        raise InputError("question_empty_or_too_long")
    if not 1 <= days <= feed.MAX_DAYS:
        raise InputError("days_out_of_range")
    started = time.monotonic()
    now = datetime.now(UTC)
    texts = feed.load(days=days, now=now)
    if texts.state == "unavailable":
        return {"status": "texts_unavailable", "sources": dict(texts.sources)}
    with one_model(wait=True):
        try:
            model = MlxModel(model_id(), paths.prepared_file())
        except ModelUnavailable as error:
            return {"status": "model_unavailable", "reason": str(error)}
        result = agent.ask(model, texts.chats, question, now=now)
    seconds = round(time.monotonic() - started, 1)
    return {**result.as_json(), "feed": texts.state, "seconds": seconds}


# Read-ahead is optional work: skip a run rather than push the Mac into swap. macOS reports
# memory pressure as 1 (normal), 2 (warning) or 4 (critical); compressed and inactive memory
# make "free" look low on any busy Mac, so pressure is the signal that matters.
CRITICAL_PRESSURE = 4


def memory_pressure() -> int | None:
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            capture_output=True,
            text=True,
        ).stdout
    except OSError:
        return None
    return int(out.strip()) if out.strip().isdigit() else None


@contextmanager
def one_model(wait: bool) -> Iterator[bool]:
    """Hold the model lock: one Hearsay model on this Mac at a time (each is 9 to 14 GB).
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


def prepare(force: bool = False) -> dict[str, object]:
    """Have the model read the instructions and chat list before any question, so a question
    pays only for itself. Runs every 15 minutes; returns at once when nothing changed, and
    skips a run while a question is being answered or the Mac is under critical memory
    pressure. `hearsay setup` forces the first one."""
    now = datetime.now(UTC)
    texts = feed.load(now=now)
    if texts.state == "unavailable":
        return {"status": "texts_unavailable"}
    with one_model(wait=force) as held:
        if not held:
            return {"status": "skipped_busy"}
        try:
            model = MlxModel(model_id(), paths.prepared_file())
        except ModelUnavailable as error:
            return {"status": "model_unavailable", "reason": str(error)}
        system = agent.system_prompt(texts.chats, now)
        if not model.is_prepared(system):
            pressure = memory_pressure()
            if not force and pressure is not None and pressure >= CRITICAL_PRESSURE:
                return {"status": "skipped_low_memory"}
        changed = model.prepare(system)
    return {"status": "prepared" if changed else "unchanged"}
