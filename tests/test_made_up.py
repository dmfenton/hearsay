"""The made-up question builder: the same seed gives the same chats, and every question can be
answered from them."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from by_hand import by_hand, by_hand_judge
from loose import LOOSE, loose_judge, loose_worlds, stray_yes_no  # noqa: E402
from loose_held import HELD_LOOSE  # noqa: E402
from made_up import SETS, judge, worlds  # noqa: E402
from made_up_words import HELD, WORK, Bank  # noqa: E402
from near_miss import NEAR, near_judge, near_worlds  # noqa: E402
from near_miss_held import HELD_NEAR  # noqa: E402

from hearsay.evaluate import synthetic, weekdays_match  # noqa: E402


def test_a_seed_always_gives_the_same_chats() -> None:
    assert worlds(24, 3) == worlds(24, 3)
    assert worlds(12, 3) != worlds(12, 4)


@pytest.mark.parametrize("name", SETS)
def test_every_question_is_settled_by_a_message_in_its_chats(name: str) -> None:
    documents = worlds(240, 5, name)
    assert sum(len(d["cases"]) for d in documents) >= 240
    for document in documents:
        assert len({c["kind"] for c in document["cases"]}) == len(SETS[name][1])
        _, chats = synthetic(document)
        texts = {m.text for chat in chats for m in chat.messages}
        for case in document["cases"]:
            assert set(case["needs"]) <= texts


def test_the_judge_tells_a_replaced_time_from_the_current_one() -> None:
    case = {"verdict": "value", "want": [r"\b7:30\b"], "wrong": [r"\b6:15\b"]}
    assert judge(case, "It is at 7:30.") == "right"
    assert judge(case, "It is at 6:15.") == "wrong"
    assert judge(case, "It moved from 6:15 to 7:30.") == "unclear"
    assert judge(case, "Not found in the texts.") == "not found"


def test_the_judge_reads_a_no() -> None:
    case = {"verdict": "no", "want": [], "wrong": []}
    assert judge(case, "No, Greta is sick.") == "right"
    assert judge(case, "Yes, it is still on.") == "wrong"
    assert judge({"verdict": "absent"}, "Not found in the texts.") == "right"
    assert judge({"verdict": "absent"}, "Size 9.") == "wrong"


def test_the_held_back_words_are_not_in_the_others() -> None:
    assert not set(HELD.first) & set(WORK.first)
    assert not set(HELD.places) & set(WORK.places)
    assert not {e[0] for e in HELD.events} & {e[0] for e in WORK.events}
    assert HELD.say.keys() == WORK.say.keys()
    for what, ways in HELD.say.items():
        assert not set(ways) & set(WORK.say[what])


@pytest.mark.parametrize("nears,bank", [(NEAR, WORK), (HELD_NEAR, HELD)])
def test_a_near_miss_control_is_answered_by_its_chats(nears: tuple, bank: Bank) -> None:
    for document in near_worlds(60, 5, nears, bank):
        texts = "\n".join(text for chat in document["chats"] for _, _, text in chat["messages"])
        people = {name for chat in document["chats"] for _, name, _ in chat["messages"]}
        for case in document["cases"]:
            assert "{" not in case["question"]
            if case["verdict"] == "value":
                found = re.search(case["want"][0], texts + " ".join(people), re.IGNORECASE)
                assert found, case["question"]


def test_the_near_judge_wants_what_is_missing_said() -> None:
    case = {"verdict": "absent"}
    assert near_judge(case, "Not found in the texts.") == "right"
    assert near_judge(case, "Greta did not say why.") == "right"
    assert near_judge(case, "Because the coffee machine is broken.") == "wrong"


@pytest.mark.parametrize("looses,bank", [(LOOSE, WORK), (HELD_LOOSE, HELD)])
def test_loose_questions_are_filled_in_and_settled_by_their_chats(
    looses: tuple, bank: Bank
) -> None:
    for document in loose_worlds(80, 5, looses, bank):
        _, chats = synthetic(document)
        texts = {m.text for chat in chats for m in chat.messages}
        for case in document["cases"]:
            assert "{" not in case["question"]
            assert set(case["needs"]) <= texts


def test_busy_chats_are_long_and_keep_the_plan_coming_up() -> None:
    for document in loose_worlds(20, 5, busy=True):
        for chat, case in zip(document["chats"], document["cases"], strict=True):
            texts = {text for _, _, text in chat["messages"]}
            assert len(chat["messages"]) > 300
            assert set(case["needs"]) <= texts


def test_the_loose_judge() -> None:
    case = {"want": [r"\b7:20\b"], "wrong": []}
    assert loose_judge(case, "You meet Petra at 7:20.") == "right"
    assert loose_judge(case, "You meet Petra at 6:20.") == "wrong"
    assert loose_judge({"want": [], "wrong": []}, "No, it was scrapped.") == "right"
    assert stray_yes_no("Who can't come?", "Yes, Greta can't come.")
    assert not stray_yes_no("Is it on?", "Yes, it is.")


def test_the_hand_written_questions_accept_their_right_answer_only() -> None:
    document = by_hand()
    assert len(document["cases"]) == 122
    for case in document["cases"]:
        assert by_hand_judge(case, case["right"]) == "right", case["question"]
        assert by_hand_judge(case, case["wrong"]) != "right", case["question"]


def test_a_range_of_weekdays_is_not_a_wrong_date() -> None:
    now = synthetic(by_hand())[0]
    assert weekdays_match("From Monday to Wednesday, January 11 to 13.", now)
    assert not weekdays_match("On Saturday, January 17.", now)
