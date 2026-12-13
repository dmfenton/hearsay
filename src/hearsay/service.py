"""One question in, one short answer out. The texts never leave this process."""

from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import UTC, datetime

from hearsay import agent, feed, paths
from hearsay.model import DEFAULT_MODEL, MODELS, MlxModel, ModelUnavailable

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
    try:
        model = MlxModel(model_id(), paths.prepared_file())
    except ModelUnavailable as error:
        return {"status": "model_unavailable", "reason": str(error)}
    result = agent.ask(model, texts.chats, question, now=now)
    seconds = round(time.monotonic() - started, 1)
    return {**result.as_json(), "feed": texts.state, "seconds": seconds}


# Read-ahead is optional work: skip a run rather than push the Mac into swap. It needs the
# weights plus a little room for the prompt.
PREPARE_HEADROOM_GB = 2.0


def available_gb() -> float | None:
    """Memory the system could hand out now (free, inactive and purgeable pages), or None."""
    try:
        out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True).stdout
    except OSError:
        return None
    size = re.search(r"page size of (\d+) bytes", out)
    pages = {k: int(v) for k, v in re.findall(r"Pages (\w+):\s+(\d+)", out)}
    if size is None:
        return None
    free = sum(pages.get(k, 0) for k in ("free", "inactive", "purgeable", "speculative"))
    return free * int(size.group(1)) / 1024**3


def prepare() -> dict[str, object]:
    """Have the model read the instructions and chat list before any question, so a question
    pays only for itself. Runs every 15 minutes; returns at once when nothing changed, and
    skips a run when another big job (say, a second local model) is using the memory."""
    now = datetime.now(UTC)
    texts = feed.load(now=now)
    if texts.state == "unavailable":
        return {"status": "texts_unavailable"}
    try:
        model = MlxModel(model_id(), paths.prepared_file())
    except ModelUnavailable as error:
        return {"status": "model_unavailable", "reason": str(error)}
    system = agent.system_prompt(texts.chats, now)
    if not model.is_prepared(system):
        need = next((c.gigabytes for c in MODELS if c.id == model_id()), 0.0)
        free = available_gb()
        if free is not None and free < need + PREPARE_HEADROOM_GB:
            return {"status": "skipped_low_memory"}
    changed = model.prepare(system)
    return {"status": "prepared" if changed else "unchanged"}
