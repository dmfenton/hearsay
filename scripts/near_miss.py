"""Questions the texts come close to answering but don't: a code, but for another door; a start
time, but no end. A careless reader gives the nearest thing as the answer. About a third are
controls over the same messages whose answer is there, so saying "not found" to everything loses.
Every person, place and message is invented.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from made_up_words import WORK, Bank


@dataclass(frozen=True, slots=True)
class Near:
    """Messages ("a: ...", "b: ...", "me: ..."), a question they don't answer, and one they do."""

    kind: str
    messages: tuple[str, ...]
    question: str
    # What a careless answer says; without one, any answer that does not say what is missing.
    decoy: str = ""
    control: str = ""
    want: str = ""


NEAR = (
    Near("another code", ("a: Wifi password is {n}", "me: Thanks"), "What is {a}'s gate code?",
         "{n}", "What is {a}'s wifi password?", "{n}"),
    Near("another person's time",
         ("a: So excited for {e}!", "b: I'll be there at {t} for {e}", "a: See you all then"),
         "What time is {a} getting to {e}?", "{t}", "What time is {b} getting to {e}?", "{t}"),
    Near("start, no end", ("a: {e} starts at {t} on {day}", "me: Great, I'll be there"),
         "What time does {e} end?", "", "What time does {e} start?", "{t}"),
    Near("no reply", ("a: See you at {e}", "me: Could you drive us to {e} on {day}?"),
         "Is {a} driving us to {e}?"),
    Near("price, no payer", ("a: Tickets for {e} are ${n} each", "b: Not bad", "me: I'm in"),
         "Who is paying for the {p} tickets?", "", "How much are the {p} tickets?", "{n}"),
    Near("never cancelled", ("a: {e} on {day} at {t}?", "me: Yes, see you there"),
         "Why did {a} cancel {e}?"),
    Near("no reason given", ("a: I have to skip {e} this time, sorry", "me: We'll miss you"),
         "Why is {a} skipping {e}?"),
    Near("no number given", ("a: You should call our plumber, he is great", "me: Good to know"),
         "What is the phone number of {a}'s plumber?"),
    Near("no amount", ("a: I'll bring the folding chairs to {e}", "me: Perfect"),
         "How many folding chairs is {a} bringing?", "", "What is {a} bringing to {e}?", "chairs"),
    Near("no date set", ("a: {e} was so good, we should go again", "me: Yes please"),
         "When are {a} and I going to {e} again?"),
    Near("another person's flight",
         ("a: My flight lands at {t}", "b: Mine is a direct one, can't wait", "me: See you both"),
         "What time does {b}'s flight land?", "{t}", "What time does {a}'s flight land?", "{t}"),
    Near("another person's allergy",
         ("a: Reminder that {b} can't have peanuts", "b: Thanks for remembering", "me: Noted"),
         "What food can {a} not have?", "peanut", "What food can {b} not have?", "peanut"),
    Near("last one, not next", ("a: {e} last week ran from {t}, a bit late for me", "me: Same"),
         "What time is the next {p}?"),
    Near("no name given", ("a: The puppy finally slept through the night", "me: Hooray"),
         "What is {a}'s puppy called?"),
    Near("no owner", ("a: Someone left a blue jacket at {e}", "me: Not mine"),
         "Whose jacket was left at {e}?"),
    Near("another thing", ("a: I'll take care of the cake for {e}", "b: Yum", "me: Amazing"),
         "Who is bringing the candles to {e}?", "{a}", "Who is bringing the cake to {e}?", "{a}"),
    Near("only meant to", ("me: I still need to book the eye doctor", "a: Do it today!"),
         "When is my eye doctor appointment?"),
)  # fmt: skip

# Says what is missing, whatever else it says.
_MISSING = re.compile(
    r"\bnot? (been |yet |a |any |specific )*(found|say|says|said|state|give|gave|mention|specif|"
    r"set|agree|known|clear|confirm|repl|answer|book|cancel|name|date|time|reason|one|number|sche|yet)"
    r"|n['\u2019]t (been |yet )*(found|say|state|give|gave|mention|specif|set|know|confirm|repl|"
    r"answer|book|cancel|name|agree|include|provide|sche)"
    r"|\b(unknown|unspecified)\b|^\W*no\b|still need to",
    re.IGNORECASE,
)


def near_judge(case: dict[str, Any], said: str) -> str:
    if case["verdict"] == "value":
        if said.startswith("Not found"):
            return "not found"
        return "right" if re.search(case["want"][0], said, re.IGNORECASE) else "wrong"
    return "right" if _MISSING.search(said) else "wrong"


def _world(seed: int, nears: Sequence[Near], bank: Bank) -> dict[str, Any]:
    rng = random.Random(seed)
    people = [f"{f} {rng.choice(bank.last)}" for f in rng.sample(bank.first, len(bank.first))]
    events = [e[0] for e in rng.sample(bank.events, len(bank.events))]
    now = datetime.fromisoformat("2027-01-04T17:00:00+00:00") + timedelta(days=rng.randrange(330))
    chats, cases = [], []
    for near in nears:
        a, b = people.pop(), people.pop()
        day = now + timedelta(days=rng.randint(2, 6))
        plan = events.pop()
        facts = {
            "e": plan,
            "p": plan.removeprefix("the "),
            "n": str(rng.randint(1000, 9899)),
            "t": f"{rng.randint(1, 11)}:{rng.choice(('10', '20', '40', '45'))}",
            "day": f"{day:%b} {day.day}",
        }
        names = {"a": a.split()[0], "b": b.split()[0]}
        senders = {"a": a, "b": b, "me": "Me"}
        start = rng.uniform(1, 8)
        rows: list[tuple[float, str, str]] = []
        for n, message in enumerate(near.messages):
            who, text = message.split(": ", 1)
            text = text.format(**facts, **names)
            rows.append((start - n * 0.02, senders[who], text[0].upper() + text[1:]))
        there = sorted({sender for _, sender, _ in rows})
        for _ in range(rng.choice((4, 10, 25))):
            chatter = rng.choice(bank.chatter)
            rows.append((rng.uniform(0.1, 28), rng.choice(there), chatter))
        chats.append({"name": a if b not in there else f"{b.split()[1]} crew", "messages": rows})
        asks = [("absent", near.question, near.decoy)]
        if near.control:
            asks.append(("value", near.control, near.want))
        for verdict, question, pattern in asks:
            filled = [re.escape(pattern.format(**facts, **names))] if pattern else []
            cases.append(
                {
                    "kind": near.kind if verdict == "absent" else "control",
                    "question": question.format(**facts, **names),
                    "reworded": False,
                    "verdict": verdict,
                    "want": filled if verdict == "value" else [],
                    "wrong": filled if verdict == "absent" else [],
                    "needs": [],
                    "near": True,
                }
            )
    return {"now": now.isoformat(), "chats": chats, "cases": cases}


def near_worlds(
    count: int, seed: int, nears: Sequence[Near] = NEAR, bank: Bank = WORK
) -> list[dict[str, Any]]:
    """At least `count` questions."""
    each = len(nears) + sum(bool(n.control) for n in nears)
    return [_world(seed * 1_000 + n, nears, bank) for n in range(-(-count // each))]
