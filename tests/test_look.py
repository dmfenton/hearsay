from __future__ import annotations

from datetime import datetime

import pytest

from hearsay import evaluate
from hearsay.answer import Line
from hearsay.feed import Chat, from_rows
from hearsay.look import LOOK_MESSAGES, Look


def _text(look: Look) -> str:
    return "\n".join(Line(c, i).text for c, rows in look.shown for i in rows)


def _names(look: Look) -> list[str]:
    return [chat.name for chat, _ in look.shown]


def _set(name: str):
    return evaluate.synthetic(evaluate.cases(name))[1]


def test_a_named_person_and_topic(world):
    look = Look(world[1])
    assert look.first("When is game night with Theo?")
    assert _names(look) == ["Theo Grant, Priya Shah"]
    # The first mention and the newest message, where the plan ended up.
    assert "Game night at our place" in _text(look) and "February it is" in _text(look)


def test_without_a_name_the_topic_decides(world):
    look = Look(world[1])
    assert look.first("Are swim lessons on this Wednesday?")
    assert _names(look)[0] == "Dolphins swim team"


def test_capitalized_question_words_are_not_people(world):
    assert not Look(world[1]).first("Is there anything new?")


def test_an_excerpt_is_bounded(world):
    look = Look(world[1])
    assert look.first("Does Max have tickets?")
    assert sum(len(rows) for _, rows in look.shown) == LOOK_MESSAGES


def test_a_person_who_never_mentions_it_shows_their_newest(world):
    look = Look(world[1])
    assert look.first("Did Omar find the goggles?")
    chat, rows = look.shown[0]
    assert rows[-1] == len(chat.messages) - 1 and len(rows) <= LOOK_MESSAGES // 2


def test_two_people_with_one_first_name_are_told_apart():
    look = Look(_set("more.json"))
    assert look.first("What time does Sam Keller\u2019s flight land?")
    assert _names(look) == ["Sam Keller"] and "3:20pm" in _text(look)


def test_the_chat_that_covers_the_topic_wins():
    look = Look(_set("more.json"))
    assert look.first("When is the next book club?")
    assert _names(look)[0] == "Book club" and "14 Alder Court" in _text(look)


def test_several_people_open_the_chat_they_share():
    look = Look(_set("more.json"))
    assert look.first("Are Ana or Ben bringing dessert?")
    assert _names(look)[0] == "Ana Silva, Ben Cho"


def test_a_second_look_needs_half_of_the_topic():
    look = Look(_set("busy.json"))
    assert not look.second("When does my passport expire?")
    assert look.second("Where is the anniversary dinner?") and "Lantern House" in _text(look)


@pytest.mark.parametrize("name", evaluate.SETS)
def test_the_first_look_shows_the_answer(name):
    """What the model must quote is in the excerpt code picks."""
    chats = _set(name)
    for case in evaluate.cases(name)["cases"]:
        look = Look(chats)
        look.first(case["question"])
        for term in case.get("expect_all", []):
            assert term in _text(look).casefold(), case["question"]


def _five_dinners() -> tuple[Chat, ...]:
    now = datetime.fromisoformat("2027-01-20T17:00:00+00:00")
    rows = [
        ("Ravi Sato", "Dinner dinner plans, dinner reservation booked"),
        ("Greta Voss", "The dinner reservation is at the Blue Fig"),
        ("Hugo Bell", "Lovely dinner yesterday"),
    ]
    return tuple(
        Chat(f"c{n}", "imessage", who, from_rows([[3, who, text], [2, who, "Long day"]], now))
        for n, (who, text) in enumerate(rows)
    )


def test_the_next_chats_are_peeked_at_and_can_still_be_opened():
    chats = _five_dinners()
    look = Look(chats)
    assert look.first("When is the dinner reservation with music?")
    assert {c.name for c in look.peeked} == {"Hugo Bell"}
    assert "Lovely dinner" in _text(look) and "c2" not in look.opened


def test_no_peeks_when_someone_is_named():
    look = Look(_five_dinners())
    assert look.first("Where is dinner with Greta?")
    assert _names(look) == ["Greta Voss"] and not look.peeked


def _spread_out(*rows: tuple[str, str]) -> tuple[Chat, ...]:
    now = datetime.fromisoformat("2027-01-20T17:00:00+00:00")
    return tuple(
        Chat(
            f"c{n}",
            "imessage",
            who,
            from_rows([[5, who, "Hi"], [3, who, text], [1, who, "Ok"]], now),
        )
        for n, (who, text) in enumerate(rows)
    )


@pytest.mark.parametrize(
    ("question", "rows", "answer"),
    [
        (
            "What time is tennis with Petra?",
            [("Petra Lund", "Tennis at 4:10?"), ("Milo Pike", "Petra says tennis is at 5:40 now")],
            "5:40 now",
        ),
        (
            "When is the electrician coming?",
            [
                ("Milo Pike", "We found a new electrician, Desmond"),
                ("Desmond Rowe", "I can be there at 2:45"),
            ],
            "2:45",
        ),
        (
            "When does Hana's sister get in?",
            [("Hana Sato", "My sister Cleo is in town soon"), ("Cleo Sato", "My train is at 7:30")],
            "7:30",
        ),
        (
            "What time is Sparky getting to brunch?",
            [
                ("Milo Pike", "Everyone at work calls Elin Sparky"),
                ("Elin Holm", "For brunch, I can be there at 6:45"),
            ],
            "6:45",
        ),
        (
            "What time is Sparky getting to brunch?",
            [
                ("Milo Pike", "Everyone at work calls Elin Sparky"),
                ("Elin Holm", "For brunch, I can be there at 6:45"),
                ("Greta Voss", "You know Silas goes by Sparky now?"),
                ("Silas Kemp", "For the hike, I can be there at 3:30"),
            ],
            "calls Elin Sparky",
        ),
    ],
)
def test_facts_in_two_chats_are_shown_together(question, rows, answer):
    look = Look(_spread_out(*rows))
    assert look.first(question) and answer in _text(look)


def test_room_left_over_goes_to_what_came_earlier():
    """ "Same place" refers back to a message about something else."""
    now = datetime.fromisoformat("2027-01-20T17:00:00+00:00")
    rows = [
        [8, "Hana Sato", "The recital was lovely, Quarry Lake is my new favorite"],
        *[[6 - n / 2, "Me", "Long day"] for n in range(6)],
        [2, "Hana Sato", "Pottery class on Friday? Same place"],
        [1, "Me", "Yes please"],
    ]
    look = Look([Chat("c1", "imessage", "Hana Sato", from_rows(rows, now))])
    assert look.first("Where are Hana and I doing pottery class?")
    assert "Quarry Lake" in _text(look)


def test_looking_again_shows_only_what_was_not_shown_from_any_chat():
    now = datetime.fromisoformat("2027-01-20T17:00:00+00:00")
    long = [[29 - n / 20, "Hana Sato", f"Long day number {n}"] for n in range(500)]
    long[100] = [24, "Hana Sato", "The vet can see Biscuit at 4:10"]
    vet = [[3, "Milo Pike", "Our vet moved to Elm Street"], [2.9, "Me", "good to know"]]
    chats = (
        Chat("c1", "imessage", "Hana Sato", from_rows(long, now)),
        Chat("c2", "imessage", "Milo Pike", from_rows(vet, now)),
    )
    look = Look(chats)
    assert look.first("What did Hana say about her day?")
    first = {(c.id, i) for c, rows in look.shown for i in rows}
    assert ("c1", 100) not in first
    assert look.again("vet Biscuit")
    second = {(c.id, i) for c, rows in look.shown for i in rows}
    assert ("c1", 100) in second and ("c2", 0) in second and not first & second
    assert look.again("vet Biscuit") is False


def test_looking_again_brings_back_what_a_prompt_left_out(world):
    look = Look(world[1])
    assert look.first("What time is lunch with Grandpa Joe on Sunday?")
    chat, rows = look.shown[0]
    index = max(rows, key=lambda i: "lunch" in chat.messages[i].text.casefold())
    look.leave_out(chat, index)
    assert look.again("lunch Grandpa Joe")
    assert any(c.id == chat.id and index in rows for c, rows in look.shown)


def test_looking_again_for_what_nobody_said_finds_nothing(world):
    look = Look(world[1])
    assert not look.again("zzz qqq")


def _touching(count: int) -> tuple[Chat, ...]:
    """Chats that touch on boats all the time, and an old message about one that ranks below."""
    now = datetime.fromisoformat("2027-01-20T17:00:00+00:00")
    people = ["Ana", "Bram", "Cleo", "Dov", "Esme", "Finn", "Gus", "Hal", "Iris", "Jude"][:count]
    chats = [
        Chat(who, "imessage", who, from_rows([[1, who, "The boat again"], [0.9, who, "ok"]], now))
        for who in people
    ]
    old = [[29, "Milo Pike", "Slip 14 is where the boat sits"], [28, "Me", "thanks"]]
    return (*chats, Chat("milo", "imessage", "Milo Pike", from_rows(old, now)))


def test_a_strong_match_is_shown_from_a_chat_that_ranks_low():
    look = Look(_touching(10))
    assert look.first("Where is the boat?")
    assert "Slip 14" in _text(look) and "milo" in {c.id for c in look.peeked}


def test_strays_stay_out_when_someone_is_named():
    look = Look(_touching(4))
    assert look.first("What did Ana say about the boat?")
    assert _names(look) == ["Ana"]
