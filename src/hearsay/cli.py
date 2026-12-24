"""`hearsay`: ask your texts from the terminal, run the MCP server, or set things up."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from hearsay import __version__, feed, onboard, remote, service

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hearsay",
        description="Ask your texts. A model on this Mac reads them; only the answer comes out.",
    )
    parser.add_argument("--version", action="version", version=f"hearsay {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="Answer a question from your texts, on this Mac")
    ask.add_argument("question")
    ask.add_argument("--days", type=int, default=feed.MAX_DAYS, help="How far back (1-30)")
    ask.add_argument("--json", action="store_true", help="Print the result as JSON")
    commands.add_parser("mcp", help="Run the MCP server over stdio (your AI app starts this)")
    commands.add_parser("serve", help="Run the MCP server over HTTP on loopback (for remote)")
    remote = commands.add_parser("remote", help="Reach Hearsay from ChatGPT, claude.ai or a phone")
    remote.add_argument("action", choices=("on", "off", "url", "rotate"))
    reach = remote.add_mutually_exclusive_group()
    reach.add_argument(
        "--tailnet-only", action="store_true", help="Share with your Tailscale devices, not the web"
    )
    reach.add_argument(
        "--own-tunnel",
        action="store_true",
        help="Serve on 127.0.0.1 only, for your own tunnel (Cloudflare Tunnel, ngrok)",
    )
    setup = commands.add_parser("setup", help="Download the model, allow access, connect your AI")
    setup.add_argument(
        "--model", help="A model id (MLX or LiteRT-LM) to use instead of the automatic pick"
    )
    commands.add_parser("doctor", help="Show what is installed and working")
    commands.add_parser(
        "prepare", help="Get search and the model ready ahead of a question (setup runs this)"
    )
    remember = commands.add_parser(
        "remember", help="Read ahead and keep private notes on plans and people (experimental)"
    )
    remember.add_argument("--minutes", type=float, default=60, help="Stop after this long")
    evaluate = commands.add_parser("eval", help="Score a model on the bundled synthetic chats")
    evaluate.add_argument("--model", help="A model id (default: the configured one)")
    evaluate.add_argument("--trace", action="store_true", help="Print each model reply")
    evaluate.add_argument("--words-only", action="store_true", help="Without search by meaning")
    commands.add_parser("uninstall", help="Remove agents, files and MCP entries")
    return parser


def _ask(question: str, days: int, as_json: bool) -> int:
    try:
        result = service.ask(question, days=days)
    except service.InputError as error:
        print(json.dumps({"status": "refused", "reason": str(error)}))
        return 2
    if as_json:
        print(json.dumps(result, ensure_ascii=False))
        return 0
    status = result.get("status")
    if status in ("answered", "not_found", "no_answer"):
        print(f"\n{BOLD}{result['answer']}{RESET}")
        read = result.get("chats_read")
        chats = ", ".join(str(c) for c in read) if isinstance(read, list) and read else "none"
        print(f"{DIM}read: {chats} · {result['seconds']} s · on this Mac{RESET}\n")
        return 0
    print(f"Hearsay isn't ready ({status}). Run `hearsay setup`.", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "ask":
        return _ask(args.question, args.days, args.json)
    if args.command == "mcp":
        from hearsay.server import run

        run()
        return 0
    if args.command == "serve":
        remote.serve()
        return 0
    if args.command == "remote":
        actions = {"off": remote.off, "url": remote.show, "rotate": remote.rotate}
        if args.action == "on" and args.own_tunnel:
            return remote.on_loopback()
        if args.action == "on":
            return remote.on(tailnet_only=args.tailnet_only)
        return actions[args.action]()
    if args.command == "setup":
        return onboard.setup(args.model)
    if args.command == "doctor":
        return onboard.doctor()
    if args.command == "prepare":
        print(json.dumps({"status": service.prepare()}))
        return 0
    if args.command == "remember":
        print(json.dumps(service.remember(args.minutes)))
        return 0
    if args.command == "eval":
        from hearsay.evaluate import main as evaluate

        return evaluate(
            args.model or service.model_id(), trace=args.trace, words_only=args.words_only
        )
    return onboard.uninstall()
