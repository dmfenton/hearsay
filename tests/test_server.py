"""The MCP server over real stdio, as an MCP client starts it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _rpc(process: subprocess.Popen[str], message: dict[str, object]) -> dict[str, object]:
    assert process.stdin and process.stdout
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()
    while True:
        line = process.stdout.readline()
        decoded = json.loads(line)
        if decoded.get("id") == message.get("id"):
            return decoded


def test_handshake_lists_one_tool_and_answers_without_texts(home):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "HEARSAY_HOME": str(home)}
    process = subprocess.Popen(
        [sys.executable, "-m", "hearsay", "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    try:
        init = _rpc(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            },
        )
        assert init["result"]["serverInfo"]["name"] == "hearsay"
        ready = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        process.stdin.write(json.dumps(ready) + "\n")
        tools = _rpc(process, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listed = tools["result"]["tools"]
        assert [t["name"] for t in listed] == ["ask_texts"]
        assert listed[0]["annotations"]["readOnlyHint"] is True
        called = _rpc(
            process,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "ask_texts", "arguments": {"question": "When is dinner?"}},
            },
        )
        text = called["result"]["content"][0]["text"]
        assert "hearsay setup" in text
    finally:
        process.kill()
