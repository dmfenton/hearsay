"""Builds made-up chats with questions whose answers are known, as many as asked for.

    uv run python scripts/made_up.py --count 300 --seed 1 > /tmp/made-up.json

Each question carries the kind of trap it sets, so a score says what a model gets wrong. Every
person, place and message is invented here. A seed always gives the same chats; seeds under
1,000 are for tests, so anything trained on must use a higher one.
"""
# ruff: noqa: SIM905  (word lists read better as text)

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

from hearsay.dates import resolve

type Row = tuple[float, str, str]
type Verdict = Literal["value", "no", "absent"]

ME = "Me"
FIRST = """Greta Ruben Hana Ravi Emma Theo Priya Odette Milo Ingrid Tomas Yuki Farid Lena Oscar
Bea Hugo Cleo Arlo Tess Nadia Pablo Sunita Kofi Elin Marco Dara Felix Amara Jonas Wren Silas Noor
Petra Desmond Luz Anton Mirela Callum Thandi""".split()
LAST = """Voss Sato Okafor Menon Lund Castro Grant Shah Bell Strand Marsh Finch Rowe Lind Haas Pike
Ferro Quist Adair Novak Brandt Osei Tran Whitlock Serrano Kemp Duarte Holm Ibarra Falk""".split()
PLACES = """Blue Fig|Lucia's|the Copper Kettle|Birch Pond|Lantern House|the Old Mill|Juniper Hall
|Harbor Deli|Pine Street Gym|the Corner Cup|Marlow Park|the Glass Barn|Saffron Table|Elm Library
|the Tin Roof|Quarry Lake""".replace("\n", "").split("|")
# What the texts call a plan, and other words for it.
EVENTS = (
    ("dinner", "evening meal"),
    ("tennis", "racket game"),
    ("the dentist", "teeth cleaning"),
    ("book club", "reading group"),
    ("the recital", "piano performance"),
    ("brunch", "late breakfast"),
    ("the bake sale", "cake fundraiser"),
    ("pottery class", "clay lesson"),
    ("the hike", "mountain walk"),
    ("the birthday party", "celebration for turning a year older"),
    ("movie night", "film evening"),
    ("the haircut", "trim at the barber"),
    ("the vet visit", "animal doctor visit"),
    ("the open house", "house showing"),
    ("choir practice", "singing rehearsal"),
    ("the oil change", "car service"),
    ("game night", "board games evening"),
    ("swim lessons", "pool lessons"),
    ("the cookout", "barbecue"),
    ("the garden cleanup", "yard work day"),
    ("yoga", "stretching class"),
    ("the furniture delivery", "arrival of the new couch"),
    ("the museum trip", "visit to the art exhibit"),
    ("the farmers market", "vegetable stalls outing"),
)
THINGS = (
    ("the folding chairs", "extra seats"),
    ("a salad", "greens"),
    ("the speaker", "thing that plays music"),
    ("the cooler", "ice box"),
    ("paper plates", "disposable dishes"),
    ("the tent", "camping shelter"),
    ("dessert", "something sweet"),
    ("the projector", "thing for showing the slides"),
    ("the ladder", "thing to climb up on"),
    ("firewood", "logs to burn"),
    ("the first aid kit", "bandages"),
    ("lemonade", "cold drinks"),
    ("the jumper cables", "leads for a dead car battery"),
    ("sunscreen", "lotion for the sun"),
    ("the card table", "small table that folds up"),
    ("bagels", "breakfast bread"),
)
FACTS = (
    ("The gate code is {}", "What is the gate code?", "What do I type to open the fence?"),
    ("Wifi password is {}", "What is the wifi password?", "How do I get on their internet?"),
    (
        "The locker combination is {}",
        "What is the locker combination?",
        "How do I open my gym box?",
    ),
    ("The plumber quoted ${}", "What did the plumber quote?", "How much to fix the pipes?"),
    ("We are in room {}", "Which room are they in?", "Which door do I knock on?"),
    (
        "The confirmation number is {}",
        "What is the confirmation number?",
        "What is the booking ID?",
    ),
    ("Tickets come to ${} total", "How much are the tickets?", "What does getting in cost?"),
    (
        "The spare key box opens with {}",
        "What opens the spare key box?",
        "How do I get the extra key?",
    ),
)
ABSENT = (
    "What is {}'s shoe size?",
    "What color is {}'s new bike?",
    "What did {} say about the election?",
    "Which airline is {} flying?",
    "What is {}'s cat called?",
    "How much did {} pay for the apartment?",
    "What allergy does {} have?",
    "Where did {} go to college?",
)
CHATTER = """That made me laugh so hard|Long day, going to bed early|Did you see the sunset?
|Traffic was awful this morning|Coffee machine is broken again|Ha, classic|So good to hear
|My phone keeps dying|Just got home|The soup turned out great|Can't believe it's this cold
|Thinking of you|That show got weird in season two|Finally finished the laundry
|How was your weekend?|Pretty good, slept a lot|Same here honestly|I owe you one|No worries at all
|Look at this recipe when you get a chance|Work is wild right now|The bus was late again
|Sending a photo later|I found the missing sock|My knee is better, thanks for asking
|We ran out of milk|New neighbors seem nice|That song is stuck in my head|What a game last night
|I need a nap|The dog ate my sandwich|On my way|Sounds fun|Call you in a bit
|I started that podcast you mentioned|Rain all day here""".replace("\n", "").split("|")
YES = ("Yes!", "Works for me", "Sure, see you then", "Perfect", "I'm in", "Sounds good", "Great")
OK = ("No problem", "Got it", "Ok, thanks for telling me", "That's fine", "All good", "Noted")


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
    now: datetime
    people: list[str]
    events: list[tuple[str, str]]
    things: list[tuple[str, str]]
    facts: list[tuple[str, str, str]]
    chats: list[tuple[str, list[Row]]] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)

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
            (self.rng.uniform(0.1, 28), self.rng.choice(people), self.rng.choice(CHATTER))
            for _ in range(count)
        ]
        self.chats.append((name, [*rows, *noise]))

    def group(self, size: int) -> tuple[str, list[str]]:
        people = [self.person() for _ in range(size)]
        title = self.rng.choice(("crew", "group", "committee", "families", "team"))
        return f"{self.rng.choice(LAST)} {title}", people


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
    settle = world.rng.choice(
        (
            f"Small change, can we do {new} instead?",
            f"Running behind that day, make it {new}?",
            f"They moved us to {new}, hope that's ok",
            f"{new} is better for me after all, ok?",
        )
    )
    world.add(
        who,
        [
            (a, who, f"Are you free for {event[0]} {world.day_words(a, day)} at {old}?"),
            (a - 0.05, ME, world.rng.choice(YES)),
            (b, who, f"About {event[0]}. {settle}"),
            (b - 0.05, ME, world.rng.choice(OK)),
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
            [f"About {event[0]}. {settle}"],
        )
    )


def moved_day(world: World) -> None:
    who, event = world.person(), world.events.pop()
    old, new = world.ahead(2, 12), world.ahead(2, 12)
    while new.weekday() == old.weekday():
        new = world.ahead(2, 12)
    a, b = world.rng.randint(4, 9), world.rng.randint(1, 3)
    line = world.rng.choice(
        (
            "Something came up. Could we move {} to {}?",
            "So sorry, {} has to be {} now",
            "Update: {} is {} instead",
        )
    ).format(event[0], world.day_words(b, new))
    line = line[0].upper() + line[1:]
    world.add(
        who,
        [
            (a, who, f"Let's do {event[0]} {world.day_words(a, old)}"),
            (a - 0.05, ME, world.rng.choice(YES)),
            (b, who, line),
            (b - 0.05, ME, world.rng.choice(OK)),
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
    line = world.rng.choice(
        (
            "I have to call off {}, I'm sick",
            "No {} this time, sorry. Too much going on",
            "Bad news, {} isn't happening",
            "We're skipping {} after all",
        )
    ).format(_about(event[0]) if world.rng.random() < 0.3 else event[0])
    world.add(
        who,
        [
            (a, who, f"{event[0]} {world.day_words(a, day)} at {world.clock()}?".capitalize()),
            (a - 0.05, ME, world.rng.choice(YES)),
            (b, who, line),
            (b - 0.05, ME, world.rng.choice(OK)),
        ],
    )
    topic, reworded = _ask_when(world, event, who)
    world.cases.append(
        Case("cancelled", f"Is {topic} still happening?", reworded, "no", needs=[line])
    )


def not_agreed(world: World) -> None:
    who, event, day = world.person(), world.events.pop(), world.ahead()
    a = world.rng.randint(2, 6)
    reply = world.rng.choice(
        (
            "Hmm, let me check and get back to you",
            "Not sure yet, I'll see",
            "Maybe! I have to look at my week",
        )
    )
    world.add(
        who,
        [
            (a, ME, f"Want to do {event[0]} {world.day_words(a, day)}?"),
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
    ask = world.rng.choice(("can you do {} instead of me?", "swap? You take {}, I'll take cups"))
    line = f"{_first(b)}, " + ask.format(thing[0])
    world.add(
        name,
        [
            (6.0, c, "Who can bring what?"),
            (5.9, a, f"I'll bring {thing[0]}"),
            (5.8, b, "I can do cups"),
            (2.0, a, line),
            (1.9, b, world.rng.choice(("Sure, happy to", "Yes, deal", "Ok I'll do it"))),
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
    world.add(
        name,
        [
            (4.0, c, f"Still need someone for {mine[0]} and {other[0]}"),
            (3.9, a, f"I've got {mine[0]}"),
            (3.8, b, f"Then I'll handle {other[0]}"),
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
            [f"I've got {mine[0]}"],
        )
    )


def two_people(world: World) -> None:
    a, b, event = world.person(), world.person(), world.events.pop()
    first, second = world.clock(), world.clock()
    while first == second:
        second = world.clock()
    rows = []
    for who, clock in ((a, first), (b, second)):
        line = world.rng.choice(("I'll get to {} at {}", "For {}, I can be there at {}")).format(
            event[0], clock
        )
        rows.append(line)
        world.add(who, [(2.0, who, line), (1.9, ME, world.rng.choice(OK))])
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
    one, two = (f"{first} {last}" for last in world.rng.sample(LAST, 2))
    clocks = [world.clock(), world.clock()]
    while clocks[0] == clocks[1]:
        clocks[1] = world.clock()
    lines = [f"My train gets in at {clocks[0]}", f"We land at {clocks[1]}, see you soon"]
    for who, line in zip((one, two), lines, strict=True):
        world.add(who, [(2.0, who, line), (1.9, ME, world.rng.choice(OK))])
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
    line = f"I'll bring {thing[0]}"
    world.add(
        who,
        [
            (3.0, who, f"Can you bring anything to {event[0]}? I have drinks covered"),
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
    old, new = world.rng.sample(PLACES, 2)
    line = (
        f"{old} is closed, so {event[0]} is at {new}".replace("the ", "The ", 1)
        if (old.startswith("the "))
        else f"{old} is closed, so {event[0]} is at {new}"
    )
    world.add(
        who,
        [
            (7.0, who, f"{event[0]} {world.day_words(7.0, day)} at {old}?".capitalize()),
            (6.9, ME, world.rng.choice(YES)),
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
            (3.0, who, f"Up for {event[0]} {world.day_words(3.0, day)}?"),
            (2.9, ME, world.rng.choice(YES)),
        ],
    )
    question = world.rng.choice(ABSENT).format(_first(who))
    world.cases.append(Case("not in the texts", question, False, "absent"))


KINDS: tuple[Callable[[World], None], ...] = (
    moved_time, moved_day, cancelled, not_agreed, swapped, who_brings,
    two_people, same_first_name, fact, my_promise, where, absent,
)  # fmt: skip


def world(seed: int) -> dict[str, Any]:
    """One month of chats with one question of each kind."""
    rng = random.Random(seed)
    firsts = rng.sample(FIRST, len(FIRST))
    built = World(
        rng=rng,
        now=datetime.fromisoformat("2027-01-04T17:00:00+00:00")
        + timedelta(days=rng.randrange(330)),
        people=[f"{first} {rng.choice(LAST)}" for first in firsts],
        events=rng.sample(EVENTS, len(EVENTS)),
        things=rng.sample(THINGS, len(THINGS)),
        facts=rng.sample(FACTS, len(FACTS)),
    )
    for kind in KINDS:
        kind(built)
    return {
        "now": built.now.isoformat(),
        "chats": [{"name": name, "messages": rows} for name, rows in built.chats],
        "cases": [asdict(case) for case in built.cases],
    }


def worlds(count: int, seed: int) -> list[dict[str, Any]]:
    """At least `count` questions."""
    return [world(seed * 1_000 + n) for n in range(-(-count // len(KINDS)))]


_NO = re.compile(
    r"^\W*no\b|\b(?:not|cancell?ed|called off|skipp\w+|unsure|maybe|no longer)\b|\w+n['\u2019]t\b",
    re.IGNORECASE,
)


def judge(case: dict[str, Any], said: str) -> str:
    """right, wrong, not found, or unclear when the answer also names what was replaced."""
    silent = said.startswith("Not found")
    if case["verdict"] == "absent":
        return "right" if silent else "wrong"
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
    args = parser.parse_args()
    print(json.dumps(worlds(args.count, args.seed), indent=1))


if __name__ == "__main__":
    main()
