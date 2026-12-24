"""Reads by_hand.txt: 122 questions over 52 made-up chats, each written by hand.

In the file, "# name, name" starts a chat, "day hour sender: text" is a message sent that day of
January 2027, and "? kind | question | rules | right answer | wrong answer" is a question. Rules
are the terms an answer must hold (`all`), hold one of (`any`) and not hold (`none`).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from hearsay.evaluate import passed

NOW = datetime(2027, 1, 10, 15, tzinfo=UTC)
MISSING = "not found;not say;not mention;not contain;no information;don't have any"
_RULE = re.compile(r"\b(all|any|none)=(.*?)(?=\s(?:all|any|none)=|$)")


def _question(line: str) -> dict[str, Any]:
    kind, question, rules, right, wrong = (p.strip() for p in line.split(" | "))
    case: dict[str, Any] = {"kind": kind, "question": question, "right": right, "wrong": wrong}
    for name, terms in _RULE.findall(rules):
        text = MISSING if terms == "MISSING" else terms
        case[f"expect_{name}"] = [t.strip().casefold() for t in text.split(";")]
    return {**case, "verdict": "by hand", "reworded": False, "needs": []}


def by_hand() -> dict[str, Any]:
    chats: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    path = Path(__file__).with_name("by_hand.txt")
    for number, line in enumerate(path.read_text().splitlines()):
        if line.startswith("# "):
            chats.append({"name": line[2:], "messages": []})
        elif line.startswith("? "):
            cases.append(_question(line[2:]))
        else:
            head, text = line.split(": ", 1)
            day, hour, sender = head.split(" ", 2)
            sent = datetime(2027, 1, int(day), int(hour) + 5, tzinfo=UTC)
            ago = NOW - sent - timedelta(seconds=number)
            chats[-1]["messages"].append((ago / timedelta(days=1), sender, text))
    return {"now": NOW.isoformat(), "chats": chats, "cases": cases}


def by_hand_judge(case: dict[str, Any], said: str) -> str:
    if passed(case, said, NOW):
        return "right"
    return "not found" if said.startswith("Not found") else "wrong"
