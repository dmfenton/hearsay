"""Score the bundled chats with or without the tools behind the short prompt, and with thinking.

uv run python scripts/brief-eval.py [--model ID] [--no-dig] [--thinking N] [--set cases.json]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from hearsay import agent, engine
from hearsay.evaluate import SETS, Traced, cases, run
from hearsay.litert import LiteRtModel
from hearsay.model import DEFAULT_MODEL


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--set", action="append", dest="sets", help="default: every bundled set")
    parser.add_argument("--no-dig", action="store_true", help="the short prompt alone")
    parser.add_argument("--thinking", type=int, default=0, help="most tokens to think for")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        loaded = engine.load(args.model, Path(scratch) / "prepared.safetensors", agent.PREFIX)
        if isinstance(loaded, LiteRtModel):
            loaded.thinking = args.thinking
        model: agent.ChatModel = Traced(loaded) if args.trace else loaded
        score = count = 0
        for name in args.sets or SETS:
            print(f"\n{name}")
            document = cases(name)
            score += run(model, document, dig=not args.no_dig)
            count += len(document["cases"])
        loaded.close()
    print(f"\ntotal: {score}/{count}")


if __name__ == "__main__":
    main()
