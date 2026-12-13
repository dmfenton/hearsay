"""Remote access: the secret URL, and the MCP server over real HTTP on loopback."""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

from hearsay import paths, remote

ROOT = Path(__file__).resolve().parents[1]
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def test_secret_is_private_long_and_kept():
    first = remote.load()
    assert len(first.token) >= 40
    mode = stat.S_IMODE(paths.remote_file().stat().st_mode)
    assert mode == 0o600
    assert remote.load().token == first.token
    assert remote.url() is None  # created, but not shared yet


def test_url_only_while_shared():
    shared = remote.save(replace(remote.load(), scope="funnel", host="mac.tail1.ts.net"))
    assert remote.url() == f"https://mac.tail1.ts.net/mcp/{shared.token}"
    remote.save(replace(shared, scope=None))
    assert remote.url() is None


def _post(url: str, body: dict[str, object]) -> tuple[int, str]:
    # A Tailscale hostname, as Funnel forwards it.
    headers = {**HEADERS, "Host": "mac.tail1.ts.net"}
    request = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, ""


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_serve_answers_only_at_the_secret_path(home):
    port = _free_port()
    secret = remote.save(replace(remote.load(), port=port)).token
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "HEARSAY_HOME": str(home)}
    process = subprocess.Popen(
        [sys.executable, "-m", "hearsay", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.1)
        assert _post(f"{base}/mcp", INIT)[0] == 404
        assert _post(f"{base}/mcp/not-the-secret", INIT)[0] == 404
        status, body = _post(f"{base}/mcp/{secret}", INIT)
        assert status == 200
        assert json.loads(body)["result"]["serverInfo"]["name"] == "hearsay"
        call = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "ask_texts", "arguments": {"question": "When is dinner?"}},
        }
        _, answered = _post(f"{base}/mcp/{secret}", call)
        assert "hearsay setup" in json.loads(answered)["result"]["content"][0]["text"]
    finally:
        process.kill()


def test_own_tunnel_url_is_loopback():
    shared = remote.save(replace(remote.load(), scope="loopback", host=None))
    assert remote.url() == f"http://127.0.0.1:{shared.port}/mcp/{shared.token}"
