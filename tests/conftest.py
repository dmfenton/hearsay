from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pytest

from hearsay.evaluate import cases, synthetic
from hearsay.feed import Chat


class Scripted:
    """A stand-in model that replies from a script and records what it was shown."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, str]]] = []

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)


@pytest.fixture
def world() -> tuple[datetime, tuple[Chat, ...]]:
    return synthetic(cases())


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HEARSAY_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TZ", "America/New_York")
    return tmp_path / "home"


def answer(text: str, ledger: str = "-") -> str:
    return json.dumps({"tool": "answer", "arguments": {"ledger": ledger, "answer": text}})
