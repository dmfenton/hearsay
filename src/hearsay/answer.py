"""Answer one question: the short prompt first, then the tools if that finds nothing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

from hearsay import agent, brief
from hearsay.agent import NOT_FOUND, Answer, ChatModel
from hearsay.feed import Chat
from hearsay.rank import Ranker
from hearsay.tools import TextTools


def ask(
    model: ChatModel,
    chats: Sequence[Chat],
    question: str,
    *,
    now: datetime,
    ranker: Ranker | None = None,
    dig: bool = True,
) -> Answer:
    """`dig` lets the model search for itself when the short prompt finds nothing."""
    tools = TextTools(chats, ranker=ranker)
    answer, calls = brief.ask(model, tools, question, now)
    if answer not in ("", NOT_FOUND):
        return Answer("answered", answer, tuple(tools.opened.values()), calls)
    if not dig:
        return Answer("not_found", NOT_FOUND, tuple(tools.opened.values()), calls)
    found = agent.ask(model, chats, question, now=now)
    opened = {c.id: c for c in (*tools.opened.values(), *found.chats)}
    return replace(found, chats=tuple(opened.values()), steps=calls + found.steps)
