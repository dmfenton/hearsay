"""Questions over chats worded the way people really text: swaps said sideways, "an hour later
than we said", a typo put right in the next message, a yes that is only a thumbs up.

The other sets say each thing plainly, and a model that gets those all right still slips here.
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
class Loose:
    """Messages ("5 a: ..." is what the first person wrote five days ago), a question, a pattern
    the right answer has, and one that only a wrong answer has. An empty `want` asks for a no."""

    kind: str
    messages: tuple[str, ...]
    question: str
    want: str = ""
    wrong: str = ""


LOOSE = (
    Loose("swap, said sideways",
          ("6 a: I'm on {x} for {e}", "6 b: and I've got {y}",
           "2 a: {b} any chance we trade? you'd have {x}", "2 b: ya fine, you do {y} then"),
          "Who has {x} for {e} now?", "{b}", "{a} (has|is|will|now)"),
    Loose("swap, said sideways",
          ("5 a: so I do {x} and {b} does {y}", "5 b: yep",
           "1 b: honestly I'd rather do {x}, {a} ok w you?", "1 a: go for it, I'll do yours"),
          "What is {a} bringing now?", "{y1}", "{x1}"),
    Loose("swap turned down",
          ("5 a: I'll get {x}", "5 b: I'm getting {y}", "2 a: {b} wanna switch?",
           "2 b: nah I already bought mine sorry", "2 a: haha ok fine"),
          "Who is getting {x} in the end?", "{a}", "{b} (is|will|has)"),
    Loose("swap with the owner",
          ("4 a: can you do {x} on {day}? I'm hopeless at it", "4 me: only if you do {y}",
           "4 a: DEAL"),
          "What am I down for with {a}, {x} or {y}?", r"{x1}", ""),
    Loose("an hour later",
          ("5 a: {e} {day}, {t}?", "5 me: yes!!",
           "1 a: ugh stuck at work that day, can we make it an hour later", "1 me: np"),
          "What time do I meet {a} for {e}?", "{t1}", ""),
    Loose("the day after",
          ("5 a: doing {e} on {day}, you in?", "5 me: always",
           "2 a: hmm turns out the day after works better for everyone", "2 me: also good"),
          "Which day is {e}?", "{day1}", ""),
    Loose("typo put right",
          ("2 a: {e} starts {t}", "2 a: *{t2}", "2 a: cant type today", "2 me: lol ok"),
          "When does {e} start?", "{t2}", "{t}"),
    Loose("a thumbs up is a yes",
          ("3 me: could you pick me up for {e} at {t}?", "3 a: Liked “could you pick me up for {e} "
           "at {t}?”"),
          "Is {a} picking me up for {e}?", r"^\W*yes|is picking|will pick|agreed|liked",
          r"^\W*no\b"),
    Loose("vote in a group",
          ("4 a: {e}: {p1} or {p2}?", "4 b: {p2} for me", "4 c: +1 {p2}", "4 a: aw ok, {p2} wins"),
          "Where did the group settle on for {e}?", "{p2x}", ""),
    Loose("outvoted",
          ("4 a: I vote {p1} for {e}", "4 b: too far. {p2}?", "4 c: second that",
           "3 a: fineee you win"),
          "Where are we doing {e}?", "{p2x}", ""),
    Loose("if it rains",
          ("3 a: {e} is at {p1}, unless it pours, then {p2}", "0.5 a: well. look outside. plan b "
           "it is", "0.4 me: haha on my way"),
          "Where is {e} happening?", "{p2x}", ""),
    Loose("a different plan instead",
          ("5 a: {e} on {day}?", "5 me: sure", "2 a: tbh im kinda over {e}, what about {f} instead",
           "2 me: ooh yes even better"),
          "What are {a} and I doing on {day}?", "{f1}", ""),
    Loose("two more",
          ("4 a: we'll be 4 for {e}", "4 me: great", "1 a: my cousins are joining so plus 2",
           "1 me: the more the merrier"),
          "How many people is {a} bringing to {e} altogether, counting {a}?", r"\b(6|six)\b", ""),
    Loose("same place as before",
          ("8 a: {e} was lovely, {p1} is my new favorite", "2 a: {f} on {day}? same place",
           "2 me: yes pls"),
          "Where are {a} and I doing {f}?", "{p1x}", ""),
    Loose("that one is off",
          ("5 a: so {e} {day} and {f} the week after", "5 me: busy bees",
           "1 a: gotta scrap the first one, second one is still good", "1 me: ok!"),
          "Is {e} with {a} still on?", "", ""),
    Loose("that one is on",
          ("5 a: so {e} {day} and {f} the week after", "5 me: busy bees",
           "1 a: gotta scrap the first one, second one is still good", "1 me: ok!"),
          "Is {f} with {a} still on?", r"^\W*yes|still (on|good)", r"^\W*no\b"),
    Loose("joke, then the answer",
          ("3 me: what time should i come for {e}", "3 a: midnight", "3 a: kidding, {t}",
           "3 me: phew"),
          "What time should I be there for {e}?", "{t}", "midnight"),
    Loose("someone else will",
          ("5 a: I can drive everyone to {e}", "2 a: car's in the shop :( {b} can you?",
           "2 b: I got you", "2 c: thank youuu"),
          "Who is driving to {e}?", "{b}", "{a} (is|will be) driving"),
    Loose("never mind the never mind",
          ("4 a: can't do {e} anymore", "4 me: aw", "2 a: ok forget that, meeting got moved, I'm "
           "coming!!", "2 me: yesss"),
          "Is {a} coming to {e}?", r"^\W*yes|is coming|will be", r"^\W*no\b|n.t coming"),
    Loose("part of the group",
          ("4 a: who's in for {e}", "4 b: me", "4 c: me 2",
           "1 c: kid has a fever, count me out", "1 a: feel better!"),
          "Who is still going to {e} with {a}?", "{b}", "{c} (is|and)|and {c}"),
)  # fmt: skip

# Said about the plan in a busy chat before the exchange ends; none of it answers a question.
MENTIONS = (
    "need a nap before {e}", "what does one even wear to {e}", "told my cousin about {e}",
    "{e} has its own playlist now", "remind me about {e} later", "my whole month is {e} apparently",
    "somebody take photos at {e} pls", "{e} mood", "dreamt about {e} lol", "ok but {e} tho",
    "that song will be stuck in my head till {e}", "is it weird to be nervous about {e}",
)  # fmt: skip

_YES_NO = re.compile(r"^(is|are|am|was|were|do|does|did|has|have|had|can|could|will)\b", re.I)
_STRAY = re.compile(r"^\W*(yes|no)\b", re.I)
_NO = re.compile(r"^\W*no\b|\b(cancel|call|scrap|not |off\b)|n['\u2019]t\b", re.I)


def stray_yes_no(question: str, said: str) -> bool:
    """ "Yes, Greta can't come" to a question that asks who."""
    return not _YES_NO.match(question) and bool(_STRAY.match(said))


def loose_judge(case: dict[str, Any], said: str) -> str:
    if said.startswith("Not found"):
        return "not found"
    if not case["want"]:
        return "right" if _NO.search(said) and not re.match(r"\W*yes\b", said, re.I) else "wrong"
    if not re.search(case["want"][0], said, re.IGNORECASE):
        return "wrong"
    spoiled = any(re.search(p, said, re.IGNORECASE) for p in case["wrong"])
    return "unclear" if spoiled else "right"


def _clock(minutes: int) -> str:
    return f"{minutes // 60}:{minutes % 60:02}"


def _time(clock: str) -> str:
    return rf"(?<![\d:]){clock}(?!\d)"


def _day(day: datetime) -> str:
    return rf"\b(?:{day:%A}|{day:%b}[a-z]*\.? {day.day}(?!\d)|{day.day}(?:st|nd|rd|th))\b"


def _typed(rng: random.Random, text: str) -> str:
    """As a thumb types it: often no capital, sometimes no last full stop."""
    if rng.random() < 0.4 and not text.startswith(("Liked", "*")):
        text = text[0].lower() + text[1:]
    return text.rstrip(".") if rng.random() < 0.5 else text


def _world(seed: int, looses: Sequence[Loose], bank: Bank, busy: bool) -> dict[str, Any]:
    rng = random.Random(seed)
    people = [f"{f} {rng.choice(bank.last)}" for f in rng.sample(bank.first, len(bank.first))]
    now = datetime.fromisoformat("2027-01-04T17:00:00+00:00") + timedelta(days=rng.randrange(330))
    events: list[tuple[str, str]] = []
    places: list[str] = []
    chats: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    # The people run out before the traps do, so each world holds some of them.
    for loose in rng.sample(looses, len(looses)):
        senders = sorted({m.split(": ", 1)[0].split()[1] for m in loose.messages} - {"me"})
        # Each trap has its own plans; a few plans of other chats may be the same kind.
        if len(events) < 2:
            events = rng.sample(bank.events, len(bank.events))
        if len(people) < len(senders) or len(chats) == len(bank.events) // 2:
            break
        who = {key: people.pop() for key in senders}
        if len(places) < 2:
            places = rng.sample(bank.places, len(bank.places))
        plan, other = events.pop()[0], events.pop()[0]
        one, two = (t[0] for t in rng.sample(bank.things, 2))
        first, second = places.pop(), places.pop()
        start = rng.randint(1, 9) * 60 + rng.choice((10, 20, 40, 50))
        late = start + rng.choice((30, 90, 100))
        day = now + timedelta(days=rng.randint(2, 5))
        after = day + timedelta(days=1)
        names = {key: name.split()[0] for key, name in who.items()}
        said = {
            **names, "e": plan, "f": other, "x": one, "y": two, "p1": first, "p2": second,
            "t": _clock(start), "t2": _clock(late), "day": f"{day:%A}",
        }  # fmt: skip
        patterns = {
            **names,
            "f1": re.escape(other.removeprefix("the ")),
            "x1": rf"\b{one.split()[-1]}\b", "y1": rf"\b{two.split()[-1]}\b",
            "p1x": re.escape(first.removeprefix("the ")),
            "p2x": re.escape(second.removeprefix("the ")),
            "t": _time(_clock(start)), "t1": _time(_clock(start + 60)),
            "t2": _time(_clock(late)), "day1": _day(after),
        }  # fmt: skip
        rows: list[tuple[float, str, str]] = []
        for n, message in enumerate(loose.messages):
            head, text = message.split(": ", 1)
            days, sender = head.split()
            text = _typed(rng, text.format(**said))
            rows.append((float(days) - n * 0.004, who.get(sender, "Me"), text))
        # Shown whole, the exchange settles it; my own last "ok!" adds nothing.
        needs = [text for _, _, text in rows]
        if rows[-1][1] == "Me":
            needs.pop()
        there = [*who.values(), "Me"]
        if busy:
            settled = min(days for days, _, _ in rows)
            for mention in rng.sample(MENTIONS, 8):
                text = _typed(rng, mention.format(e=plan))
                rows.append((rng.uniform(settled + 0.1, 28), rng.choice(there), text))
            # People chat in bursts, so a burst alone does not give the exchange away.
            total = len(rows) + rng.randint(300, 600)
            while len(rows) < total:
                days = rng.uniform(0.1, 28)
                for n in range(rng.randint(2, 14)):
                    chatter = _typed(rng, rng.choice(bank.chatter))
                    rows.append((days - n * 0.002, rng.choice(there), chatter))
        for _ in range(0 if busy else rng.choice((6, 15, 40))):
            chatter = _typed(rng, rng.choice(bank.chatter))
            rows.append((rng.uniform(0.1, 28), rng.choice(there), chatter))
        name = (
            who["a"] if len(who) == 1 else f"{rng.choice(bank.last)} {rng.choice(('crew', 'gang'))}"
        )
        chats.append({"name": name, "messages": rows})
        cases.append(
            {
                "kind": loose.kind,
                "question": loose.question.format(**said),
                "reworded": False,
                "verdict": "loose",
                "want": [loose.want.format(**patterns)] if loose.want else [],
                "wrong": [loose.wrong.format(**patterns)] if loose.wrong else [],
                "needs": needs,
            }
        )
    return {"now": now.isoformat(), "chats": chats, "cases": cases}


def loose_worlds(
    count: int,
    seed: int,
    looses: Sequence[Loose] = LOOSE,
    bank: Bank = WORK,
    *,
    busy: bool = False,
) -> list[dict[str, Any]]:
    """At least `count` questions; `busy` puts each in a chat of several hundred messages, where
    the plan comes up often."""
    documents: list[dict[str, Any]] = []
    while sum(len(d["cases"]) for d in documents) < count:
        documents.append(_world(seed * 1_000 + len(documents), looses, bank, busy))
    return documents
