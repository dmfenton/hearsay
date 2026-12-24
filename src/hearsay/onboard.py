"""`hearsay setup`: everything after the install, one step at a time, safe to re-run."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from hearsay import feed, model, paths, remote, service
from hearsay.launchd import command, install_agent, remove_agent

BOLD, DIM, GREEN, YELLOW, RESET = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[0m"
# How long setup waits for you to allow Full Disk Access before it stops waiting.
ACCESS_WAIT_SECONDS = 600
# Desktop apps that read an `mcpServers` JSON file. Setup adds Hearsay to the ones installed.
MCP_CONFIGS = {
    "Claude desktop app (restart it)": (
        "~/Library/Application Support/Claude/claude_desktop_config.json"
    ),
    "Cursor": "~/.cursor/mcp.json",
    "LM Studio (restart it)": "~/.lmstudio/mcp.json",
}


def _say(mark: str, text: str, color: str = GREEN) -> None:
    print(f"  {color}{mark}{RESET} {text}", flush=True)


def _step(title: str) -> None:
    print(f"\n{BOLD}{title}{RESET}", flush=True)


def memory_gb() -> float:
    out = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
    return int(out.stdout.strip() or 0) / 1024**3


def check_mac() -> bool:
    _step("1. This Mac")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        _say("✗", "Hearsay needs a Mac with Apple silicon (M1 or later).", YELLOW)
        return False
    major = int(platform.mac_ver()[0].split(".")[0] or 0)
    if major < 14:
        _say("✗", "Hearsay needs macOS 14 Sonoma or later.", YELLOW)
        return False
    _say("✓", f"Apple silicon, macOS {platform.mac_ver()[0]}, {memory_gb():.0f} GB memory")
    if paths.helper() is None:
        _say("✗", "Hearsay.app is not in Applications. Run the installer again.", YELLOW)
        return False
    _say("✓", "Hearsay.app is installed")
    return True


def choose_model(requested: str | None) -> str:
    _step("2. The local model")
    saved = service.saved_model()
    by_hand = bool(requested) or service.chosen_by_hand()
    if requested:
        chosen = requested
    elif saved and by_hand:
        chosen = saved
        _say("→", "Keeping your choice (change it with: hearsay setup --model <id>)", DIM)
    else:
        pick = model.choose(memory_gb())
        chosen = pick.id
        _say("→", f"{pick.label}, {pick.gigabytes:.0f} GB, picked for this Mac's memory", DIM)
    service.save_model(chosen, by_hand=by_hand)
    for wanted in (chosen, model.MEANING_MODEL):
        if not model.downloaded(wanted):
            _say("↓", "Downloading weights once. Nothing is uploaded.", DIM)
            model.download(wanted)
        _say("✓", f"{wanted} is downloaded")
    return chosen


def install_agents() -> None:
    _step("3. Background helpers")
    helper = paths.helper()
    assert helper is not None
    # launchd runs the signed helper itself, so macOS asks for (and remembers) Full Disk Access
    # for Hearsay alone, not for your terminal or your AI app.
    install_agent(paths.EXPORT_LABEL, [str(helper), "--export"], {"RunAtLoad": False})
    _say("✓", "Texts reader: runs only when a question needs fresh texts")
    # Before 1.0.1 a read-ahead agent ran every 15 minutes; nothing runs in the background now.
    remove_agent(paths.PREPARE_LABEL)
    paths.retired_file().unlink(missing_ok=True)


def _sources() -> dict[str, str]:
    path = paths.export_file()
    feed.refresh(path, wait=10, force=True)
    try:
        return dict(json.loads(path.read_text()).get("sources") or {})
    except (OSError, ValueError):
        return {}


def grant_access() -> bool:
    _step("4. Permission to read your texts")
    sources = _sources()
    if sources.get("messages") != "ok":
        _say("→", "Opening Hearsay to walk you through Full Disk Access…", DIM)
        subprocess.run(["/usr/bin/open", "-a", str(paths.app())])
        deadline = time.monotonic() + ACCESS_WAIT_SECONDS
        while sources.get("messages") != "ok" and time.monotonic() < deadline:
            time.sleep(3)
            sources = _sources()
    if sources.get("messages") != "ok":
        _say("✗", "Hearsay can't read Messages yet. Allow it in the Hearsay window, then rerun.")
        return False
    _say("✓", "Messages")
    whatsapp = sources.get("whatsapp")
    if whatsapp == "ok":
        _say("✓", "WhatsApp")
    else:
        _say("–", "WhatsApp (not installed on this Mac)", DIM)
    if sources.get("contacts") == "ok":
        _say("✓", "Contacts, for names instead of phone numbers")
    else:
        _say("–", "Contacts not allowed: chats show phone numbers", DIM)
    return True


def _read_config(path: Path) -> dict[str, object] | None:
    """The app's config, {} if it has none yet, or None if it can't be read safely."""
    if not path.exists():
        return {}
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return config if isinstance(config, dict) else None


def add_to_config(path: Path) -> bool:
    """Add Hearsay to one app's mcpServers, leaving everything else in the file as it was."""
    if not path.parent.exists():
        return False
    config = _read_config(path)
    servers = config.setdefault("mcpServers", {}) if config is not None else None
    if not isinstance(servers, dict):
        return False
    servers["hearsay"] = {"command": command(), "args": ["mcp"]}
    path.write_text(json.dumps(config, indent=2) + "\n")
    return True


def remove_from_config(path: Path) -> None:
    config = _read_config(path)
    servers = config.get("mcpServers") if config else None
    if isinstance(servers, dict) and servers.pop("hearsay", None) is not None:
        path.write_text(json.dumps(config, indent=2) + "\n")


def _claude_code() -> bool:
    claude = shutil.which("claude")
    if claude is None:
        return False
    subprocess.run([claude, "mcp", "remove", "--scope", "user", "hearsay"], capture_output=True)
    added = subprocess.run(
        [claude, "mcp", "add", "--scope", "user", "hearsay", "--", command(), "mcp"],
        capture_output=True,
    )
    return added.returncode == 0


def connect_clients() -> None:
    _step("5. Connect your AI apps")
    found = False
    for name, config in MCP_CONFIGS.items():
        if add_to_config(Path(config).expanduser()):
            found = True
            _say("✓", name)
    if _claude_code():
        found = True
        _say("✓", "Claude Code")
    if not found:
        _say("–", "No local MCP app found on this Mac", DIM)
    snippet = json.dumps({"hearsay": {"command": command(), "args": ["mcp"]}})
    _say("→", f"Any other local MCP app: {snippet}", DIM)
    _say("→", "ChatGPT, claude.ai or your phone: `hearsay remote on` (see the README)", DIM)


def read_ahead() -> None:
    _step("6. Get ready to search")
    _say("…", "Indexing your last 30 days of texts on this Mac, once. It can take minutes…", DIM)

    def progress(left: int) -> None:
        if left:
            _say("…", f"{left} messages to go", DIM)

    status = service.prepare(progress)
    if status == "prepared":
        _say("✓", "Ready. Between questions Hearsay holds no model in memory.")
    else:
        _say("–", f"Not finished ({status}). Questions will go on with it.", YELLOW)


def setup(requested_model: str | None = None) -> int:
    print(f"\n{BOLD}Hearsay setup{RESET}  {DIM}your texts stay on this Mac{RESET}")
    if not check_mac():
        return 1
    choose_model(requested_model)
    install_agents()
    if not grant_access():
        return 1
    connect_clients()
    read_ahead()
    print(f'\n{BOLD}Done.{RESET} Try it:  hearsay ask "When is dinner with Sam?"\n')
    return 0


def doctor() -> int:
    """What is in place, in one screen."""
    print(f"\n{BOLD}Hearsay doctor{RESET}")
    app = paths.app()
    _say("✓" if app else "✗", f"Hearsay.app: {app or 'missing'}")
    chosen = service.model_id()
    _say("✓" if model.downloaded(chosen) else "✗", f"Model: {chosen}")
    for label in (paths.EXPORT_LABEL,):
        loaded = subprocess.run(
            ["/bin/launchctl", "print", f"gui/{os.getuid()}/{label}"], capture_output=True
        )
        _say("✓" if loaded.returncode == 0 else "✗", f"Agent {label}")
    texts = feed.load()
    for name, state in sorted(texts.sources.items()):
        _say("✓" if state == "ok" else "–", f"{name}: {state}")
    _say("✓" if texts.state == "fresh" else "–", f"{len(texts.chats)} chats, feed {texts.state}")
    indexed = model.downloaded(model.MEANING_MODEL) and paths.index_file().exists()
    _say("✓" if indexed else "–", f"Search by meaning: {'on' if indexed else 'run hearsay setup'}")
    url = remote.url()
    _say("✓" if url else "–", f"Remote: {'on (hearsay remote url)' if url else 'off'}")
    return 0


def uninstall() -> int:
    remote.off(quiet=True)
    for label in (paths.EXPORT_LABEL, paths.PREPARE_LABEL, paths.SERVE_LABEL):
        remove_agent(label)
    shutil.rmtree(paths.support(), ignore_errors=True)
    for config in MCP_CONFIGS.values():
        remove_from_config(Path(config).expanduser())
    if claude := shutil.which("claude"):
        subprocess.run([claude, "mcp", "remove", "--scope", "user", "hearsay"], capture_output=True)
    print("Removed Hearsay's agents, files and MCP entries.")
    print("Left in place: Hearsay.app, the model weights (~/.cache/huggingface), the CLI")
    print("(remove with: rm -rf /Applications/Hearsay.app && uv tool uninstall hearsay)")
    return 0
