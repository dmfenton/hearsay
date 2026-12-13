"""`hearsay setup`: everything after the install, one step at a time, safe to re-run."""

from __future__ import annotations

import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

from hearsay import feed, model, paths, service

BOLD, DIM, GREEN, YELLOW, RESET = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[0m"
# How long setup waits for you to allow Full Disk Access before it stops waiting.
ACCESS_WAIT_SECONDS = 600
CLAUDE_DESKTOP_CONFIG = (
    Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
)


def _say(mark: str, text: str, color: str = GREEN) -> None:
    print(f"  {color}{mark}{RESET} {text}", flush=True)


def _step(title: str) -> None:
    print(f"\n{BOLD}{title}{RESET}", flush=True)


def command() -> str:
    """The installed `hearsay` launcher, for LaunchAgents and MCP clients."""
    found = shutil.which("hearsay")
    return found or str(Path.home() / ".local/bin/hearsay")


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
    if requested:
        chosen = requested
    else:
        pick = model.choose(memory_gb())
        chosen = pick.id
        _say("→", f"{pick.label}, {pick.gigabytes:.0f} GB, picked for this Mac's memory", DIM)
    paths.settings_file().write_text(json.dumps({"model": chosen}, indent=2) + "\n")
    if model.downloaded(chosen):
        _say("✓", f"{chosen} is downloaded")
        return chosen
    _say("↓", "Downloading the weights once. This is the only download; nothing is uploaded.", DIM)
    model.download(chosen)
    _say("✓", f"{chosen} is downloaded")
    return chosen


def _agent(label: str, arguments: list[str], extra: dict[str, object]) -> Path:
    log = paths.support() / "logs"
    log.mkdir(mode=0o700, exist_ok=True)
    plist = paths.launch_agents() / f"{label}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    document: dict[str, object] = {
        "Label": label,
        "ProgramArguments": arguments,
        "AssociatedBundleIdentifiers": [paths.BUNDLE_ID],
        "ProcessType": "Background",
        "StandardOutPath": str(log / f"{label}.log"),
        "StandardErrorPath": str(log / f"{label}.log"),
        **extra,
    }
    with plist.open("wb") as handle:
        plistlib.dump(document, handle)
    domain = f"gui/{os.getuid()}"
    subprocess.run(["/bin/launchctl", "bootout", f"{domain}/{label}"], capture_output=True)
    for _ in range(3):  # launchd can still be tearing the old job down
        if subprocess.run(["/bin/launchctl", "bootstrap", domain, str(plist)]).returncode == 0:
            break
        time.sleep(1)
    return plist


def install_agents() -> None:
    _step("3. Background helpers")
    helper = paths.helper()
    assert helper is not None
    # launchd runs the signed helper itself, so macOS asks for (and remembers) Full Disk Access
    # for Hearsay alone, not for your terminal or your AI app.
    _agent(paths.EXPORT_LABEL, [str(helper), "--export"], {"RunAtLoad": False})
    _say("✓", "Texts reader: runs only when a question needs fresh texts")
    _agent(
        paths.PREPARE_LABEL,
        [command(), "prepare"],
        {"StartInterval": 900, "RunAtLoad": True, "Nice": 10, "LowPriorityIO": True},
    )
    _say("✓", "Read-ahead: every 15 minutes, the model pre-reads its instructions and chat list")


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


def _desktop() -> bool:
    if not CLAUDE_DESKTOP_CONFIG.parent.exists():
        return False
    try:
        config = json.loads(CLAUDE_DESKTOP_CONFIG.read_text())
    except (OSError, ValueError):
        config = {}
    servers = config.setdefault("mcpServers", {})
    servers["hearsay"] = {"command": command(), "args": ["mcp"]}
    CLAUDE_DESKTOP_CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    return True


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
    _step("5. Connect Claude")
    if _desktop():
        _say("✓", "Claude desktop app (restart it to load Hearsay)")
    if _claude_code():
        _say("✓", "Claude Code")
    snippet = json.dumps({"hearsay": {"command": command(), "args": ["mcp"]}})
    _say("→", f"Any other MCP client: {snippet}", DIM)


def read_ahead() -> None:
    _step("6. First read-ahead")
    _say("…", "The model reads its instructions and your chat list once (about a minute)…", DIM)
    result = service.prepare()
    _say("✓", f"Ready ({result.get('status')})")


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
    for label in (paths.EXPORT_LABEL, paths.PREPARE_LABEL):
        loaded = subprocess.run(
            ["/bin/launchctl", "print", f"gui/{os.getuid()}/{label}"], capture_output=True
        )
        _say("✓" if loaded.returncode == 0 else "✗", f"Agent {label}")
    texts = feed.load()
    for name, state in sorted(texts.sources.items()):
        _say("✓" if state == "ok" else "–", f"{name}: {state}")
    _say("✓" if texts.state == "fresh" else "–", f"{len(texts.chats)} chats, feed {texts.state}")
    prepared = paths.prepared_file()
    saved = prepared.exists()
    _say("✓" if saved else "–", f"Read-ahead file: {'saved' if saved else 'not yet'}")
    return 0


def uninstall() -> int:
    domain = f"gui/{os.getuid()}"
    for label in (paths.EXPORT_LABEL, paths.PREPARE_LABEL):
        subprocess.run(["/bin/launchctl", "bootout", f"{domain}/{label}"], capture_output=True)
        (paths.launch_agents() / f"{label}.plist").unlink(missing_ok=True)
    shutil.rmtree(paths.support(), ignore_errors=True)
    if CLAUDE_DESKTOP_CONFIG.exists():
        config = json.loads(CLAUDE_DESKTOP_CONFIG.read_text())
        config.get("mcpServers", {}).pop("hearsay", None)
        CLAUDE_DESKTOP_CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    if claude := shutil.which("claude"):
        subprocess.run([claude, "mcp", "remove", "--scope", "user", "hearsay"], capture_output=True)
    print("Removed Hearsay's agents, files and MCP entries.")
    print("Left in place: Hearsay.app, the model weights (~/.cache/huggingface), the CLI")
    print("(remove with: rm -rf /Applications/Hearsay.app && uv tool uninstall hearsay)")
    return 0
