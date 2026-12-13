"""`hearsay serve` and `hearsay remote`: reach Hearsay from ChatGPT, claude.ai or your phone.

Cloud apps can only call MCP servers at a public HTTPS URL. `hearsay serve` runs the same one
tool over HTTP on this Mac's loopback, and Tailscale Funnel gives it an HTTPS address. The
address carries a long random secret in its path; nothing answers without it. The texts and
the model still never leave the Mac: only the question comes in and the short answer goes out.
"""

from __future__ import annotations

import json
import secrets
import shutil
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from hearsay import paths
from hearsay.launchd import command, install_agent, remove_agent, restart_agent

# limit: any free loopback port works; Tailscale forwards its HTTPS port 443 here.
PORT = 8765
# limit: 32 random bytes (256 bits) makes the URL's secret unguessable.
TOKEN_BYTES = 32
TAILSCALE_APP = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
# funnel: the public internet; serve: your tailnet only; loopback: your own tunnel points here.
Scope = Literal["funnel", "serve", "loopback"]
SCOPES = ("funnel", "serve", "loopback")
BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"


@dataclass(frozen=True)
class Remote:
    token: str
    port: int = PORT
    scope: Scope | None = None
    host: str | None = None  # this Mac's Tailscale name, e.g. mac.tail1234.ts.net


def load() -> Remote:
    """The saved settings, creating the secret on first use."""
    path = paths.remote_file()
    try:
        saved = json.loads(path.read_text())
        return Remote(
            token=str(saved["token"]),
            port=int(saved.get("port") or PORT),
            scope=saved.get("scope") if saved.get("scope") in SCOPES else None,
            host=saved.get("host") or None,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return save(Remote(token=secrets.token_urlsafe(TOKEN_BYTES)))


def save(remote: Remote) -> Remote:
    path = paths.remote_file()
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    path.write_text(json.dumps(asdict(remote), indent=2) + "\n")
    return remote


def endpoint(remote: Remote) -> str:
    return f"/mcp/{remote.token}"


def url(remote: Remote | None = None) -> str | None:
    """The address to paste into an AI app, or None while remote access is off."""
    if not paths.remote_file().exists() and remote is None:
        return None
    remote = remote or load()
    if remote.scope == "loopback":
        return f"http://127.0.0.1:{remote.port}{endpoint(remote)}"
    if remote.scope is None or remote.host is None:
        return None
    return f"https://{remote.host}{endpoint(remote)}"


def serve() -> None:
    """Serve `ask_texts` over streamable HTTP on loopback (launchd keeps this running)."""
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    from hearsay.server import server

    remote = load()
    app = server.streamable_http_app(
        streamable_http_path=endpoint(remote),
        stateless_http=True,
        json_response=True,
        # Requests arrive through Tailscale with its hostname, so a Host allow-list would only
        # repeat what the secret path already guarantees.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        host="127.0.0.1",
    )
    # No access log: request lines carry the secret path.
    uvicorn.run(app, host="127.0.0.1", port=remote.port, log_level="warning", access_log=False)


def tailscale() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    return TAILSCALE_APP if Path(TAILSCALE_APP).exists() else None


def _host(cli: str) -> str | None:
    status = subprocess.run([cli, "status", "--json"], capture_output=True, text=True)
    try:
        name = json.loads(status.stdout)["Self"]["DNSName"]
    except (ValueError, KeyError, TypeError):
        return None
    return str(name).rstrip(".") or None


def _share(cli: str, scope: Scope, port: int) -> bool:
    # Runs in your terminal: on first use Tailscale prints a link to allow HTTPS or Funnel.
    return subprocess.run([cli, scope, "--bg", str(port)]).returncode == 0


def _unshare(cli: str, scope: Scope) -> None:
    subprocess.run([cli, scope, "--https=443", "off"], capture_output=True)


def _serve_agent() -> None:
    install_agent(paths.SERVE_LABEL, [command(), "serve"], {"RunAtLoad": True, "KeepAlive": True})


def on_loopback() -> int:
    """Serve on this Mac only, for a tunnel you run yourself (Cloudflare Tunnel, ngrok…)."""
    remote = load()
    if remote.scope in ("funnel", "serve") and (cli := tailscale()):
        _unshare(cli, remote.scope)
    _serve_agent()
    remote = save(replace(remote, scope="loopback", host=None))
    print(f"\n{BOLD}Hearsay is serving on this Mac at:{RESET}\n\n  {url(remote)}\n")
    print(
        f"Point your tunnel at http://127.0.0.1:{remote.port}, then add {DIM}/mcp/<secret>{RESET}"
    )
    print("to its address, e.g. cloudflared tunnel --url http://127.0.0.1:8765")
    print(f"{DIM}The path is the password. Stop: hearsay remote off{RESET}")
    return 0


def on(tailnet_only: bool = False) -> int:
    cli = tailscale()
    if cli is None:
        print("Hearsay uses Tailscale to give this Mac an HTTPS address.")
        print("Install it from https://tailscale.com/download/mac, sign in, then rerun.")
        return 1
    host = _host(cli)
    if host is None:
        print("Tailscale isn't signed in on this Mac. Open Tailscale, sign in, then rerun.")
        return 1
    remote = load()
    scope: Scope = "serve" if tailnet_only else "funnel"
    if remote.scope in ("funnel", "serve") and remote.scope != scope:
        _unshare(cli, remote.scope)
    _serve_agent()
    if not _share(cli, scope, remote.port):
        print("Tailscale didn't share the port. Follow its message above, then rerun.")
        return 1
    remote = save(replace(remote, scope=scope, host=host))
    where = "devices on your tailnet" if tailnet_only else "ChatGPT, claude.ai and your phone"
    print(f"\n{BOLD}Hearsay is reachable from {where}.{RESET}")
    print(f"Add this URL as a custom connector, with no authentication:\n\n  {url(remote)}\n")
    print(f"{DIM}Treat it like a password: anyone with it can ask your texts questions.")
    print(f"New URL: hearsay remote rotate · Stop: hearsay remote off{RESET}")
    return 0


def off(quiet: bool = False) -> int:
    if paths.remote_file().exists():
        remote = load()
        cli = tailscale()
        if remote.scope in ("funnel", "serve") and cli:
            _unshare(cli, remote.scope)
        save(replace(remote, scope=None))
    remove_agent(paths.SERVE_LABEL)
    if not quiet:
        print("Remote access is off. Only apps on this Mac can reach Hearsay.")
    return 0


def rotate() -> int:
    """A new secret: the old URL stops working at once."""
    remote = save(replace(load(), token=secrets.token_urlsafe(TOKEN_BYTES)))
    if remote.scope is None:
        print("New secret saved. Turn remote access on with: hearsay remote on")
        return 0
    restart_agent(paths.SERVE_LABEL)
    print(f"The old URL no longer works. The new one:\n\n  {url(remote)}\n")
    return 0


def show() -> int:
    address = url()
    if address is None:
        print("Remote access is off. Turn it on with: hearsay remote on")
        return 1
    print(address)
    return 0
