"""Where Hearsay keeps its files. Everything lives in one owner-only folder on this Mac."""

from __future__ import annotations

import os
from pathlib import Path

BUNDLE_ID = "net.dmfenton.hearsay"
# The helper app holds Full Disk Access; launchd runs it so macOS attributes the read to it.
EXPORT_LABEL = f"{BUNDLE_ID}.export"
# Retired in 1.0.1 (it re-read the chat list every 15 minutes); setup removes it.
PREPARE_LABEL = f"{BUNDLE_ID}.prepare"
# Serves the MCP tool over HTTP on this Mac's loopback, for `hearsay remote` (see remote.py).
SERVE_LABEL = f"{BUNDLE_ID}.serve"
APP_NAMES = ("/Applications/Hearsay.app", "~/Applications/Hearsay.app")


def support() -> Path:
    override = os.environ.get("HEARSAY_HOME")
    root = Path(override) if override else Path.home() / "Library/Application Support/Hearsay"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def export_file() -> Path:
    """The helper's latest read of your chats (owner-only, replaced on every refresh)."""
    return support() / "texts.json"


def index_file() -> Path:
    """What each of your last 30 days of messages is about, as numbers (owner-only)."""
    return support() / "meaning.npz"


def notes_file() -> Path:
    """What the model noted on plans and people, for `hearsay remember` (owner-only)."""
    return support() / "notes.json"


def asking_lock() -> Path:
    """Held by a question from start to end, so reading ahead makes way for it."""
    return support() / "asking.lock"


def retired_file() -> Path:
    """The model's saved read of its instructions, before 1.2.0; setup removes it."""
    return support() / "prepared.safetensors"


def compiled() -> Path:
    """LiteRT-LM's compiled programs for this Mac's GPU, so only the first start compiles them."""
    return support() / "litert-cache"


def remote_file() -> Path:
    """The remote URL's secret and how it is shared (owner-only)."""
    return support() / "remote.json"


def model_lock() -> Path:
    """Held while a model is loaded, so two never load at once."""
    return support() / "model.lock"


def settings_file() -> Path:
    return support() / "settings.json"


def app() -> Path | None:
    for name in APP_NAMES:
        path = Path(name).expanduser()
        if path.exists():
            return path
    return None


def helper() -> Path | None:
    found = app()
    return found / "Contents/MacOS/Hearsay" if found else None


def launch_agents() -> Path:
    return Path.home() / "Library/LaunchAgents"
