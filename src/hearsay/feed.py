"""Your chats, as the Hearsay helper app last read them.

Only the signed helper app (`Hearsay.app`) holds Full Disk Access. launchd runs it on request;
it reads Messages and WhatsApp read-only and writes one owner-only file. This module asks it for
a fresh read and loads that file. Nothing here touches the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from hearsay import paths

ME = "Me"
# A read newer than this is used as is; older ones are refreshed before a question.
FRESH_SECONDS = 60
# How long to wait for the helper to finish a read (30 days of chats takes about a second).
REFRESH_WAIT_SECONDS = 20
# The helper reads at most this many days back.
MAX_DAYS = 30

type FeedState = Literal["fresh", "stale", "unavailable"]
type Service = Literal["imessage", "whatsapp"]


@dataclass(frozen=True, slots=True)
class Message:
    at: datetime
    sender: str
    text: str


@dataclass(frozen=True, slots=True)
class Chat:
    id: str
    service: Service
    name: str
    messages: tuple[Message, ...]
    known: bool = True

    @property
    def last_at(self) -> datetime:
        return self.messages[-1].at


@dataclass(frozen=True, slots=True)
class Feed:
    chats: tuple[Chat, ...]
    state: FeedState
    sources: Mapping[str, str]
    generated_at: datetime | None


def _moment(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("bad time")
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _chat(raw: Mapping[str, Any], since: datetime) -> Chat | None:
    messages = tuple(
        Message(_moment(m["at"]), str(m.get("from") or "Unknown"), str(m.get("text") or ""))
        for m in raw.get("messages", [])
        if isinstance(m, Mapping) and str(m.get("text") or "").strip()
    )
    people = list(dict.fromkeys(m.sender for m in messages if m.sender != ME))
    messages = tuple(sorted((m for m in messages if m.at >= since), key=lambda m: m.at))
    if not messages:
        return None
    name = str(raw.get("name") or "").strip() or ", ".join(people[:4]) or "Unnamed chat"
    service: Service = "whatsapp" if raw.get("service") == "whatsapp" else "imessage"
    # A short handle the model can copy without mistakes.
    ident = "c" + hashlib.sha256(str(raw["id"]).encode()).hexdigest()[:8]
    return Chat(ident, service, name, messages, raw.get("known") is not False)


def parse(document: Mapping[str, Any], *, now: datetime, days: int = MAX_DAYS) -> Feed:
    """A feed from the helper's export. Chats from strangers you never answered are left out:
    they are almost always spam and only crowd the model's chat list."""
    since = now - timedelta(days=min(max(days, 1), MAX_DAYS))
    chats = (_chat(raw, since) for raw in document.get("chats", []) if isinstance(raw, Mapping))
    kept = tuple(
        sorted(
            (c for c in chats if c is not None and c.known), key=lambda c: c.last_at, reverse=True
        )
    )
    generated = _moment(document["generated_at"]) if document.get("generated_at") else None
    sources = {str(k): str(v) for k, v in dict(document.get("sources") or {}).items()}
    stale = generated is None or now - generated > timedelta(minutes=30)
    state: FeedState = "stale" if stale else "fresh"
    if sources.get("messages") not in (None, "ok") and sources.get("whatsapp") != "ok":
        state = "unavailable"
    return Feed(kept, state, sources, generated)


def _generated(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def refresh(path: Path, *, wait: float = REFRESH_WAIT_SECONDS, force: bool = False) -> bool:
    """Ask launchd to run the helper now and wait for its new read. False when it could not."""
    before = _generated(path)
    if not force and time.time() - before < FRESH_SECONDS:
        return True
    target = f"gui/{os.getuid()}/{paths.EXPORT_LABEL}"
    try:
        started = subprocess.run(["/bin/launchctl", "kickstart", target], capture_output=True)
    except OSError:  # not a Mac
        return False
    if started.returncode != 0:
        return False
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if _generated(path) > before:
            return True
        time.sleep(0.1)
    return False


def load(*, days: int = MAX_DAYS, now: datetime | None = None, fresh: bool = True) -> Feed:
    path = paths.export_file()
    if fresh:
        refresh(path)
    moment = now or datetime.now(UTC)
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError):
        return Feed((), "unavailable", {"messages": "not_read_yet"}, None)
    return parse(document, now=moment, days=days)


def participants(chat: Chat) -> tuple[str, ...]:
    return tuple(dict.fromkeys(m.sender for m in chat.messages if m.sender != ME))


def from_rows(rows: Iterable[Sequence[Any]], now: datetime) -> tuple[Message, ...]:
    """Synthetic messages from [days_ago, sender, text] rows (evals and tests)."""
    return tuple(
        sorted(
            (Message(now - timedelta(days=float(d)), str(s), str(t)) for d, s, t in rows),
            key=lambda m: m.at,
        )
    )
