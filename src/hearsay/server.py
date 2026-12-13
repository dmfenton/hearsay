"""The MCP server: one tool, `ask_texts`. Your AI sends a question and gets back a short answer.

The answer comes from a separate `hearsay ask` process, so the model's memory (about 15 GB) is
given back the moment each answer is written instead of sitting in your MCP client all day.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from hearsay import __version__

INSTRUCTIONS = """Hearsay answers questions about the user's text messages (iMessage, SMS and \
WhatsApp) with a model that runs on their Mac. You never see the messages, only a short answer \
and the names of the chats it came from. Ask one specific question at a time and name the \
person and topic, for example "When is dinner with Sam?" or "What did the plumber quote?". \
An answer takes about 10 seconds."""

# One answer at a time: each loads the model (9 to 14 GB), and two at once would swap.
_one_at_a_time = asyncio.Lock()

server = MCPServer(name="hearsay", title="Hearsay", instructions=INSTRUCTIONS, version=__version__)

_MESSAGES = {
    "texts_unavailable": "Hearsay can't read the texts on this Mac yet. Run `hearsay setup`.",
    "model_unavailable": "Hearsay's local model isn't installed. Run `hearsay setup`.",
    "no_answer": "The local model couldn't settle on an answer. Try a narrower question.",
}


def _reply(result: dict[str, Any]) -> str:
    status = str(result.get("status"))
    if status in ("answered", "not_found"):
        chats = [str(c) for c in result.get("chats_read") or []]
        source = f"\n(From: {', '.join(chats)}.)" if chats else ""
        return f"{result.get('answer', '')}{source}"
    return _MESSAGES.get(status, "Hearsay couldn't answer that.")


async def _ask(question: str, days: int) -> dict[str, Any]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "hearsay",
        "ask",
        "--json",
        "--days",
        str(days),
        question,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await process.communicate()
    except asyncio.CancelledError:
        process.kill()
        raise
    try:
        decoded = json.loads(output)
    except ValueError:
        return {"status": "failed"}
    return decoded if isinstance(decoded, dict) else {"status": "failed"}


@server.tool(
    title="Ask my texts",
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False, idempotent_hint=True),
)
async def ask_texts(question: str, days: int = 30) -> str:
    """Answer a question from the user's text messages. A model on their Mac reads the texts
    and returns one or two sentences; the messages themselves never leave the Mac.

    question: one specific question naming the person and topic, e.g. "What time is dinner
        with Sam on Friday?"
    days: how far back to look, 1 to 30 (default 30).
    """
    async with _one_at_a_time:
        return _reply(await _ask(question, max(1, min(days, 30))))


def run() -> None:
    server.run("stdio")
