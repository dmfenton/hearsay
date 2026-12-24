"""Score the smaller steps (`hearsay/steps.py`) on made-up chats: both answers, what the check
keeps, and what it hands to the larger model.

    uv run python scripts/steps-eval.py --set cases.json --set more.json [--trace] [--big]
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from hearsay import agent, engine
from hearsay.evaluate import SETS, Traced, cases, passed, synthetic
from hearsay.litert import LiteRtModel
from hearsay.model import DEFAULT_MODEL
from hearsay.steps import Steps

SMALL = "litert-community/gemma-4-E2B-it-litert-lm"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=SMALL)
    parser.add_argument("--set", action="append", dest="sets", help="default: every bundled set")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--thinking", type=int, default=0, help="most tokens to think for")
    parser.add_argument("--big", action="store_true", help="then ask E4B what was handed over")
    args = parser.parse_args()
    handed: list[tuple[str, int]] = []
    totals = dict.fromkeys(("quick", "settled", "kept", "kept_right", "solo_kept", "solo_right"), 0)
    count = 0
    seconds: list[float] = []
    with TemporaryDirectory() as scratch:
        prepared = Path(scratch) / "prepared.safetensors"
        small = engine.load(args.model, prepared, agent.PREFIX)
        if isinstance(small, LiteRtModel):
            small.thinking = args.thinking
        model: agent.ChatModel = Traced(small) if args.trace else small
        for name in args.sets or SETS:
            document = cases(name)
            now, chats = synthetic(document)
            print(f"\n{name}")
            for index, case in enumerate(document["cases"]):
                started = time.monotonic()
                trial = Steps(model, chats, case["question"], now).run()
                seconds.append(time.monotonic() - started)
                quick, settled = (passed(case, a, now) for a in (trial.quick, trial.settled))
                kept = trial.kept is not None
                right = kept and passed(case, trial.kept or "", now)
                count += 1
                # The first answer with the check against the messages, without a second opinion.
                solo = trial.quick_grounded
                values = (quick, settled, kept, right, solo, solo and quick)
                for key, value in zip(totals, values, strict=True):
                    totals[key] += value
                if not kept:
                    handed.append((name, index))
                outcome = "handed over" if not kept else "kept, right" if right else "KEPT, WRONG"
                print(f"[{outcome}] {seconds[-1]:.1f}s {trial.steps} calls  {case['question']}")
                print(f"   {'ok ' if quick else 'BAD'} whole excerpt: {trial.quick}")
                print(f"   {'ok ' if settled else 'BAD'} picked first:  {trial.settled}")
                print(f"   {trial.reason}")
        small.close()
        print(f"\n{count} questions: {totals}, handed over {len(handed)}")
        print(f"seconds: median {statistics.median(seconds):.1f}, max {max(seconds):.1f}")
        if not args.big or not handed:
            return
        large = engine.load(DEFAULT_MODEL, prepared, agent.PREFIX)
        rescued = 0
        for name, index in handed:
            document = cases(name)
            now, chats = synthetic(document)
            case = document["cases"][index]
            answer = agent.ask(large, chats, case["question"], now=now).answer
            right = passed(case, answer, now)
            rescued += right
            print(f"{'ok ' if right else 'BAD'} E4B: {case['question']}\n    {answer}")
        large.close()
        print(f"\nwith E4B's help: {totals['kept_right'] + rescued}/{count}")


if __name__ == "__main__":
    main()
