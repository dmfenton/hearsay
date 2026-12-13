"""Hearsay's LaunchAgents: written to ~/Library/LaunchAgents and loaded for this user."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import time
from pathlib import Path

from hearsay import paths


def command() -> str:
    """The installed `hearsay` launcher, for LaunchAgents and MCP clients."""
    found = shutil.which("hearsay")
    return found or str(Path.home() / ".local/bin/hearsay")


def install_agent(label: str, arguments: list[str], extra: dict[str, object]) -> Path:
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


def remove_agent(label: str) -> None:
    subprocess.run(["/bin/launchctl", "bootout", f"gui/{os.getuid()}/{label}"], capture_output=True)
    (paths.launch_agents() / f"{label}.plist").unlink(missing_ok=True)


def restart_agent(label: str) -> None:
    target = f"gui/{os.getuid()}/{label}"
    subprocess.run(["/bin/launchctl", "kickstart", "-k", target], capture_output=True)
