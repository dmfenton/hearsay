"""Builds made-up chats with questions whose answers are known, as many as asked for.

    uv run python scripts/made_up.py --count 300 --seed 1 > /tmp/made-up.json

Each question carries the kind of trap it sets, so a score says what a model gets wrong. Every
person, place and message is invented here. A seed always gives the same chats; seeds under
1,000 are for tests, so anything trained on must use a higher one.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

from made_up_words import HELD, WORK, Bank

from hearsay.dates import resolve

type Row = tuple[float, str, str]
type Verdict = Literal["value", "no", "absent"]

ME = "Me"


@dataclass(frozen=True, slots=True)
class Case:
    kind: str
    question: str
    reworded: bool
    verdict: Verdict
    # Patterns: all of `want` must be in a right answer; one of `wrong` spoils it.
    want: list[str] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)
    # The message that settles it, which search has to find.
    needs: list[str] = field(default_factory=list)


@dataclass
class World:
    """One month of made-up chats, filled one trap at a time."""

    rng: random.Random
    bank: Bank
    now: datetime
    people: list[str]
    events: list[tuple[str, str]]
    things: list[tuple[str, str]]
    facts: list[tuple[str, str, str]]
    chats: list[tuple[str, list[Row]]] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)

    def say(self, what: str, *parts: str) -> str:
        """One of the bank's ways to say it, with a capital first letter."""
        ways = self.bank.say[what]
        line = (ways[0] if len(ways) == 1 else self.rng.choice(ways)).format(*parts)
        return line[0].upper() + line[1:]

    def person(self) -> str:
        return self.people.pop()

    def sent(self, days: float) -> date:
        return (self.now - timedelta(days=days)).date()

    def day_words(self, days: float, day: date) -> str:
        """How someone writing that many days ago would name the day."""
        sent = self.sent(days)
        weekday = f"{day:%A}"
        ways = [f"{day:%b} {day.day}", f"{weekday} {day:%b} {day.day}"]
        for phrase in (weekday, f"next {weekday}"):
            if resolve(phrase, sent) == day:
                ways += [phrase, phrase]
        return self.rng.choice(ways)

    def ahead(self, low: int = 1, high: int = 12) -> date:
        return self.now.date() + timedelta(days=self.rng.randint(low, high))

    def clock(self) -> str:
        return f"{self.rng.randint(1, 11)}:{self.rng.choice(('10', '15', '20', '30', '40', '45'))}"

    def add(self, name: str, rows: list[Row]) -> None:
        """The messages that matter, with everyday chatter before, between and after them."""
        people = sorted({sender for _, sender, _ in rows} | {ME})
        count = self.rng.choice((4, 10, 25, 60))
        noise = [
            (self.rng.uniform(0.1, 28), self.rng.choice(people), self.rng.choice(self.bank.chatter))
            for _ in range(count)
        ]
        self.chats.append((name, [*rows, *noise]))

    def group(self, size: int) -> tuple[str, list[str]]:
        people = [self.person() for _ in range(size)]
        title = self.rng.choice(("crew", "group", "committee", "families", "team"))
        return f"{self.rng.choice(self.bank.last)} {title}", people


def _first(name: str) -> str:
    return name.split()[0]


def _day(day: date) -> str:
    """A day as an answer may put it: "Saturday", "January 16", "the 16th"."""
    return rf"\b(?:{day:%A}|{day:%b}[a-z]*\.? {day.day}(?!\d)|{day.day}(?:st|nd|rd|th))\b"


def _time(clock: str) -> str:
    return rf"(?<![\d:]){re.escape(clock)}(?!\d)"


def _about(event: str) -> str:
    return event.removeprefix("the ")


def _ask_when(world: World, event: tuple[str, str], who: str | None) -> tuple[str, bool]:
    reworded = world.rng.random() < 0.5
    named = f" with {_first(who)}" if who and world.rng.random() < 0.5 else ""
    return f"the {event[1] if reworded else _about(event[0])}{named}", reworded


def moved_time(world: World) -> None:
    who, event, day = world.person(), world.events.pop(), world.ahead()
    old, new = world.clock(), world.clock()
    while new == old:
        new = world.clock()
    a, b = sorted((world.rng.randint(3, 9), world.rng.randint(1, 2)), reverse=True)
    line = world.say("new time", event[0], new)
    world.add(
        who,
        [
            (a, who, world.say("invite", event[0], world.day_words(a, day), old)),
            (a - 0.05, ME, world.say("yes")),
            (b, who, line),
            (b - 0.05, ME, world.say("ok")),
        ],
    )
    topic, reworded = _ask_when(world, event, who)
    world.cases.append(
        Case(
            "moved time",
            f"What time is {topic}?",
            reworded,
            "value",
            [_time(new)],
            [_time(old)],
            [line],
        )
    )


def moved_day(world: World) -> None:
    who, event = world.person(), world.events.pop()
    old, new = world.ahead(2, 12), world.ahead(2, 12)
    while new.weekday() == old.weekday():
        new = world.ahead(2, 12)
    a, b = world.rng.randint(4, 9), world.rng.randint(1, 3)
    line = world.say("new day", event[0], world.day_words(b, new))
    world.add(
        who,
        [
            (a, who, world.say("plan", event[0], world.day_words(a, old))),
            (a - 0.05, ME, world.say("yes")),
            (b, who, line),
            (b - 0.05, ME, world.say("ok")),
        ],
    )
    topic, reworded = _ask_when(world, event, who)
    world.cases.append(
        Case(
            "moved day",
            f"What day is {topic}?",
            reworded,
            "value",
            [_day(new)],
            [_day(old)],
            [line],
        )
    )


def cancelled(world: World) -> None:
    who, event, day = world.person(), world.events.pop(), world.ahead()
    a, b = world.rng.randint(4, 9), world.rng.randint(1, 3)
    line = world.say("off", event[0])
    world.add(
        who,
        [
            (a, who, world.say("short invite", event[0], world.day_words(a, day), world.clock())),
            (a - 0.05, ME, world.say("yes")),
            (b, who, line),
            (b - 0.05, ME, world.say("ok")),
        ],
    )
    topic, reworded = _ask_when(world, event, who)
    world.cases.append(
        Case("cancelled", f"Is {topic} still happening?", reworded, "no", needs=[line])
    )


def not_agreed(world: World) -> None:
    who, event, day = world.person(), world.events.pop(), world.ahead()
    a = world.rng.randint(2, 6)
    reply = world.say("unsure")
    world.add(
        who,
        [
            (a, ME, world.say("offer", event[0], world.day_words(a, day))),
            (a - 0.05, who, reply),
        ],
    )
    reworded = world.rng.random() < 0.5
    topic = event[1] if reworded else _about(event[0])
    world.cases.append(
        Case(
            "not agreed",
            f"Has {_first(who)} said yes to the {topic}?",
            reworded,
            "no",
            needs=[reply],
        )
    )


def swapped(world: World) -> None:
    name, (a, b, c) = world.group(3)
    thing = world.things.pop()
    ask = world.say("swap", thing[0])
    line = f"{_first(b)}, {ask[0].lower()}{ask[1:]}"
    world.add(
        name,
        [
            (6.0, c, world.say("who brings")),
            (5.9, a, world.say("i bring", thing[0])),
            (5.8, b, "I can do cups"),
            (2.0, a, line),
            (1.9, b, world.say("deal")),
        ],
    )
    reworded = world.rng.random() < 0.5
    world.cases.append(
        Case(
            "swapped",
            f"Who is bringing the {thing[1] if reworded else _about(thing[0]).removeprefix('a ')}?",
            reworded,
            "value",
            [_first(b)],
            [_first(a)],
            [line],
        )
    )


def who_brings(world: World) -> None:
    name, (a, b, c) = world.group(3)
    mine, other = world.things.pop(), world.things.pop()
    line = world.say("got it", mine[0])
    world.add(
        name,
        [
            (4.0, c, world.say("needed", mine[0], other[0])),
            (3.9, a, line),
            (3.8, b, world.say("other one", other[0])),
        ],
    )
    reworded = world.rng.random() < 0.5
    thing = mine[1] if reworded else _about(mine[0]).removeprefix("a ")
    world.cases.append(
        Case(
            "who said it",
            f"Who is taking care of the {thing}?",
            reworded,
            "value",
            [_first(a)],
            [_first(b), _first(c)],
            [line],
        )
    )


def two_people(world: World) -> None:
    a, b, event = world.person(), world.person(), world.events.pop()
    first, second = world.clock(), world.clock()
    while first == second:
        second = world.clock()
    rows = []
    for who, clock in ((a, first), (b, second)):
        line = world.say("arriving", event[0], clock)
        rows.append(line)
        world.add(who, [(2.0, who, line), (1.9, ME, world.say("ok"))])
    world.cases.append(
        Case(
            "two people",
            f"What time are {_first(a)} and {_first(b)} each getting to the {_about(event[0])}?",
            False,
            "value",
            [
                rf"{_first(a)}[^.;]*?{_time(first)}|{_time(first)}[^.;,]*{_first(a)}",
                rf"{_first(b)}[^.;]*?{_time(second)}|{_time(second)}[^.;,]*{_first(b)}",
            ],
            [],
            rows,
        )
    )


def same_first_name(world: World) -> None:
    first = _first(world.person())
    one, two = (f"{first} {last}" for last in world.rng.sample(world.bank.last, 2))
    clocks = [world.clock(), world.clock()]
    while clocks[0] == clocks[1]:
        clocks[1] = world.clock()
    lines = [world.say("train", clocks[0]), world.say("plane", clocks[1])]
    for who, line in zip((one, two), lines, strict=True):
        world.add(who, [(2.0, who, line), (1.9, ME, world.say("ok"))])
    pick = world.rng.randrange(2)
    world.cases.append(
        Case(
            "same first name",
            f"When does {(one, two)[pick]} arrive?",
            False,
            "value",
            [_time(clocks[pick])],
            [_time(clocks[1 - pick])],
            [lines[pick]],
        )
    )


def fact(world: World) -> None:
    who, (says, direct, other) = world.person(), world.facts.pop()
    number = str(world.rng.randint(1000, 9899))
    line = says.format(number)
    world.add(who, [(world.rng.uniform(1, 25), who, line)])
    reworded = world.rng.random() < 0.5
    world.cases.append(
        Case(
            "fact",
            other if reworded else direct,
            reworded,
            "value",
            [rf"{number[0]},?{number[1:]}"],
            [],
            [line],
        )
    )


def my_promise(world: World) -> None:
    who, thing, event = world.person(), world.things.pop(), world.events.pop()
    line = world.say("i bring", thing[0])
    world.add(
        who,
        [
            (3.0, who, world.say("anything", event[0])),
            (2.9, ME, line),
        ],
    )
    head = thing[0].split()[-1]
    world.cases.append(
        Case(
            "my promise",
            f"What did I tell {_first(who)} I would bring?",
            False,
            "value",
            [rf"\b{head}\b"],
            [],
            [line],
        )
    )


def where(world: World) -> None:
    who, event, day = world.person(), world.events.pop(), world.ahead()
    old, new = world.rng.sample(world.bank.places, 2)
    line = world.say("new place", old, event[0], new)
    world.add(
        who,
        [
            (7.0, who, world.say("short invite", event[0], world.day_words(7.0, day), old)),
            (6.9, ME, world.say("yes")),
            (2.0, who, line),
        ],
    )
    topic, reworded = _ask_when(world, event, who)
    world.cases.append(
        Case(
            "moved place",
            f"Where is {topic}?",
            reworded,
            "value",
            [re.escape(new.removeprefix("the "))],
            [],
            [line],
        )
    )


def absent(world: World) -> None:
    """A question about someone whose chat says nothing of it."""
    who, event, day = world.person(), world.events.pop(), world.ahead()
    world.add(
        who,
        [
            (3.0, who, world.say("up for", event[0], world.day_words(3.0, day))),
            (2.9, ME, world.say("yes")),
        ],
    )
    question = world.rng.choice(world.bank.absent).format(_first(who))
    world.cases.append(Case("not in the texts", question, False, "absent"))


def _two_clocks(world: World) -> tuple[str, str]:
    one, two = world.clock(), world.clock()
    while two == one:
        two = world.clock()
    return one, two


def _hard(
    world: World, kind: str, question: str, needs: list[str], want: str, wrong: str = ""
) -> None:
    spoils = [wrong] if wrong else []
    world.cases.append(Case(kind, question, False, "value", [want], spoils, needs))


def changed_back(world: World) -> None:
    """Moved, then moved back to the first time."""
    who, event, day = world.person(), world.events.pop(), world.ahead()
    old, new = _two_clocks(world)
    line = world.say("back", old, event[0])
    world.add(
        who,
        [
            (8.0, who, world.say("invite", event[0], world.day_words(8.0, day), old)),
            (7.9, ME, world.say("yes")),
            (4.0, who, world.say("new time", event[0], new)),
            (3.9, ME, world.say("ok")),
            (1.0, who, line),
        ],
    )
    question = f"What time is the {_about(event[0])}?"
    _hard(world, "moved back", question, [line], _time(old), _time(new))


def split_message(world: World) -> None:
    """The change comes in three short messages in a row."""
    who, event, day = world.person(), world.events.pop(), world.ahead()
    old, new = _two_clocks(world)
    about, cannot, instead = world.bank.say["split"]
    line = instead.format(new)
    world.add(
        who,
        [
            (6.0, who, world.say("invite", event[0], world.day_words(6.0, day), old)),
            (5.9, ME, world.say("yes")),
            (2.0, who, about.format(event[0])),
            (1.999, who, cannot.format(old)),
            (1.998, who, line),
            (1.9, ME, world.say("yes")),
        ],
    )
    question = f"What time is the {_about(event[0])}?"
    _hard(world, "split message", question, [line], _time(new), _time(old))


def twin_plans(world: World) -> None:
    """The same kind of plan with two people."""
    event, clocks = world.events.pop(), _two_clocks(world)
    people = [world.person(), world.person()]
    lines = []
    for who, clock in zip(people, clocks, strict=True):
        line = world.say("invite", event[0], world.day_words(2.0, world.ahead()), clock)
        lines.append(line)
        world.add(who, [(2.0, who, line), (1.9, ME, world.say("yes"))])
    question = f"What time is the {_about(event[0])} with {_first(people[0])}?"
    _hard(world, "same plan twice", question, lines[:1], _time(clocks[0]), _time(clocks[1]))


def drops_out(world: World) -> None:
    name, (a, b, c) = world.group(3)
    event, day = world.events.pop(), world.ahead()
    line = world.say("drops", event[0])
    world.add(
        name,
        [
            (6.0, a, world.say("up for", event[0], world.day_words(6.0, day))),
            (5.9, b, world.say("all in")),
            (5.8, c, world.say("all in")),
            (1.0, b, line),
        ],
    )
    question = f"Who can't come to the {_about(event[0])}?"
    _hard(world, "drops out", question, [line], _first(b), rf"{_first(a)}|{_first(c)}")


def relayed(world: World) -> None:
    """One person writes when another one comes."""
    who, other, event = world.person(), world.person(), world.events.pop()
    theirs, own = _two_clocks(world)
    line = world.say("relay", _first(other), theirs, event[0], own)
    world.add(who, [(2.0, who, line), (1.9, ME, world.say("ok"))])
    question = f"What time will {_first(other)} be at the {_about(event[0])}?"
    _hard(world, "said for another", question, [line], _time(theirs), _time(own))


def last_and_next(world: World) -> None:
    who, event, day = world.person(), world.events.pop(), world.ahead()
    before, coming = _two_clocks(world)
    line = world.say("again", event[0], world.day_words(2.0, day), coming)
    world.add(
        who,
        [
            (9.0, who, world.say("was", event[0], before)),
            (2.0, who, line),
            (1.9, ME, world.say("yes")),
        ],
    )
    question = f"What time is the next {_about(event[0])}?"
    _hard(world, "last and next", question, [line], _time(coming), _time(before))


def turned_down(world: World) -> None:
    who, event, day = world.person(), world.events.pop(), world.ahead()
    line = world.say("can't")
    world.add(
        who,
        [(3.0, who, world.say("up for", event[0], world.day_words(3.0, day))), (2.9, ME, line)],
    )
    question = f"Am I going to the {_about(event[0])} with {_first(who)}?"
    world.cases.append(Case("I turned it down", question, False, "no", needs=[line]))


def no_time_given(world: World) -> None:
    """The plan is there, but not the part that is asked for."""
    who, event, day = world.person(), world.events.pop(), world.ahead()
    world.add(
        who,
        [
            (3.0, who, world.say("up for", event[0], world.day_words(3.0, day))),
            (2.9, ME, world.say("yes")),
        ],
    )
    question = f"What time is the {_about(event[0])} with {_first(who)}?"
    world.cases.append(Case("no time given", question, False, "absent"))


KINDS: tuple[Callable[[World], None], ...] = (
    moved_time, moved_day, cancelled, not_agreed, swapped, who_brings,
    two_people, same_first_name, fact, my_promise, where, absent,
)  # fmt: skip


HARD: tuple[Callable[[World], None], ...] = (
    changed_back, split_message, twin_plans, drops_out,
    relayed, last_and_next, turned_down, no_time_given,
)  # fmt: skip
# "work" and "hard" are for improving Hearsay. "held" has every trap in words the others never
# use, and is for the final comparison only.
SETS = {"work": (WORK, KINDS), "hard": (WORK, HARD), "held": (HELD, (*KINDS, *HARD))}


def world(seed: int, name: str = "work") -> dict[str, Any]:
    """One month of chats with one question of each kind in the set."""
    bank, kinds = SETS[name]
    rng = random.Random(seed)
    firsts = rng.sample(bank.first, len(bank.first))
    built = World(
        rng=rng,
        bank=bank,
        now=datetime.fromisoformat("2027-01-04T17:00:00+00:00")
        + timedelta(days=rng.randrange(330)),
        people=[f"{first} {rng.choice(bank.last)}" for first in firsts],
        events=rng.sample(bank.events, len(bank.events)),
        things=rng.sample(bank.things, len(bank.things)),
        facts=rng.sample(bank.facts, len(bank.facts)),
    )
    for kind in kinds:
        kind(built)
    return {
        "now": built.now.isoformat(),
        "chats": [{"name": name, "messages": rows} for name, rows in built.chats],
        "cases": [asdict(case) for case in built.cases],
    }


def worlds(count: int, seed: int, name: str = "work") -> list[dict[str, Any]]:
    """At least `count` questions."""
    return [world(seed * 1_000 + n, name) for n in range(-(-count // len(SETS[name][1])))]


_NO = re.compile(
    r"^\W*no\b|\b(?:not|cancell?ed|called off|skipp\w+|unsure|maybe|no longer)\b|\w+n['\u2019]t\b",
    re.IGNORECASE,
)


_CLOCK = re.compile(r"\d:\d\d")


def judge(case: dict[str, Any], said: str) -> str:
    """right, wrong, not found, or unclear when the answer also names what was replaced."""
    silent = said.startswith("Not found")
    if case["verdict"] == "absent":
        return "right" if silent or (_NO.search(said) and not _CLOCK.search(said)) else "wrong"
    if silent:
        return "not found"
    if case["verdict"] == "no":
        return "right" if _NO.search(said) and not re.match(r"\W*yes\b", said, re.I) else "wrong"
    if not all(re.search(p, said, re.IGNORECASE) for p in case["want"]):
        return "wrong"
    return "unclear" if any(re.search(p, said, re.IGNORECASE) for p in case["wrong"]) else "right"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--set", choices=SETS, default="work")
    args = parser.parse_args()
    print(json.dumps(worlds(args.count, args.seed, args.set), indent=1))


if __name__ == "__main__":
    main()
