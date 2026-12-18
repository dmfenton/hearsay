#!/usr/bin/env python3
"""Refuse household-private words (family names, places, health terms) in this repository.

The words themselves never live in a repository. They come from, in order:

- `PRIVATE_TERMS`: newline-separated terms; CI sets it from the repository secret of that name.
- `PRIVATE_TERMS_FILE`: a path to such a list.
- `~/.config/fenton/private-terms`: the owner's own list on his Macs (mode 0600).

One term per line. `#` starts a comment. A term matches whole words, ignoring case; prefix it
with `=` to match its exact case (for a name that is also an ordinary word). Spaces in a term
match any run of whitespace.

Findings name the file, line and term number, never the term or the line, so a CI log or a
terminal transcript does not repeat what it guards.

The same check is copied into dmfenton/tasks, dmfenton/work-intake and dmfenton/hearsay; keep
them in step. It runs on the macOS system Python 3.9 and uses only the standard library.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from re import Pattern
from typing import NamedTuple

DEFAULT_LIST = Path.home() / ".config" / "fenton" / "private-terms"


class Finding(NamedTuple):
    where: str
    line: int
    term: int


def load_terms() -> tuple[list[Pattern[str]], str]:
    """Return the compiled terms and where they came from ("" when there is no list)."""
    text: str | None = None
    origin = ""
    if os.environ.get("PRIVATE_TERMS", "").strip():
        text, origin = os.environ["PRIVATE_TERMS"], "PRIVATE_TERMS"
    elif os.environ.get("PRIVATE_TERMS_FILE"):
        path = Path(os.environ["PRIVATE_TERMS_FILE"]).expanduser()
        text, origin = path.read_text(encoding="utf-8"), "PRIVATE_TERMS_FILE"
    elif DEFAULT_LIST.is_file():
        text, origin = DEFAULT_LIST.read_text(encoding="utf-8"), str(DEFAULT_LIST)
    if text is None:
        return [], ""
    patterns: list[Pattern[str]] = []
    for raw in text.splitlines():
        term = raw.split("#", 1)[0].strip()
        if not term:
            continue
        exact = term.startswith("=")
        term = term[1:].strip() if exact else term
        body = r"\s+".join(re.escape(word) for word in term.split())
        patterns.append(re.compile(r"(?<!\w)" + body + r"(?!\w)", 0 if exact else re.IGNORECASE))
    return patterns, origin


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True, errors="replace"
    ).stdout


def added_lines(diff: str) -> Iterator[tuple[str, int, str]]:
    """Yield (path, line number, text) for every added line of a zero-context diff."""
    path = ""
    number = 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            target = line[4:]
            path = target[2:] if target.startswith("b/") else ""
        elif line.startswith("@@"):
            match = re.search(r"\+(\d+)", line)
            number = int(match.group(1)) if match else 0
        elif line.startswith("+") and path:
            yield path, number, line[1:]
            number += 1


def scan(lines: Iterator[tuple[str, int, str]], terms: list[Pattern[str]]) -> list[Finding]:
    findings = []
    for where, number, text in lines:
        for index, pattern in enumerate(terms, start=1):
            if pattern.search(text):
                findings.append(Finding(where, number, index))
    return findings


def tracked_lines(root: Path) -> Iterator[tuple[str, int, str]]:
    for name in git(root, "ls-files", "-z").split("\0"):
        path = root / name
        if not name or path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            yield name, number, line


def message_lines(where: str, text: str) -> Iterator[tuple[str, int, str]]:
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.startswith("#"):
            yield where, number, line


def collect(root: Path, args: argparse.Namespace) -> Iterator[tuple[str, int, str]]:
    if args.message_file:
        yield from message_lines("commit message", Path(args.message_file).read_text("utf-8"))
        return
    if args.all:
        yield from tracked_lines(root)
        return
    if args.base:
        base = git(root, "merge-base", "HEAD", args.base).strip()
        yield from added_lines(
            git(root, "diff", "-U0", "--no-color", "--no-ext-diff", base, "HEAD")
        )
        for commit in git(root, "rev-list", f"{base}..HEAD").split():
            yield from message_lines(
                f"commit {commit[:12]}", git(root, "log", "-1", "--format=%B", commit)
            )
        return
    yield from added_lines(git(root, "diff", "--cached", "-U0", "--no-color", "--no-ext-diff"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refuse household-private words.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base", help="check lines added and commit messages since this ref")
    mode.add_argument("--all", action="store_true", help="check every tracked file")
    mode.add_argument("--message-file", help="check a commit message (commit-msg hook)")
    parser.add_argument(
        "--require-list", action="store_true", help="fail when no private-terms list is set (CI)"
    )
    args = parser.parse_args(argv)
    terms, origin = load_terms()
    if not terms:
        if args.require_list:
            print(
                "private terms: no list; set the PRIVATE_TERMS repository secret", file=sys.stderr
            )
            return 1
        print(
            f"private terms: skipped, no list at {DEFAULT_LIST} (CI checks every pull request)",
            file=sys.stderr,
        )
        return 0
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    findings = scan(collect(root, args), terms)
    if not findings:
        return 0
    for finding in findings:
        print(
            f"{finding.where}:{finding.line}: private term #{finding.term} from {origin}",
            file=sys.stderr,
        )
    print(
        "private terms: household-private words found. Use a role ('spouse', 'nanny') or the "
        "repository's made-up names instead (AGENTS.md, Privacy), and keep real facts in the "
        "private household profile.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
