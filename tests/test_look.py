from __future__ import annotations

import pytest

from hearsay import evaluate
from hearsay.answer import Line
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
