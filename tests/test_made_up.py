"""The made-up question builder: the same seed gives the same chats, and every question can be
answered from them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from made_up import SETS, judge, worlds  # noqa: E402
from made_up_words import HELD, WORK  # noqa: E402
from near_miss import near_judge, near_worlds  # noqa: E402

from hearsay.evaluate import synthetic  # noqa: E402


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


def test_near_misses_have_a_judge_that_knows_a_missing_answer() -> None:
    document = near_worlds(1, 3)[0]
    absent = next(c for c in document["cases"] if c["kind"] == "another code")
    control = document["cases"][document["cases"].index(absent) + 1]
    code = control["want"][0]
    assert near_worlds(1, 3)[0] == document
    assert near_judge(absent, f"The gate code is {code}.") == "wrong"
    assert near_judge(absent, "The texts do not mention a gate code.") == "right"
    assert near_judge(control, f"It is {code}.") == "right"
    assert near_judge(control, "Not found in the texts.") == "not found"
