from __future__ import annotations

import pytest
from conftest import Scripted

from hearsay.reword import ASKINGS, askings, said_plainly


@pytest.mark.parametrize(
    "reply",
    [
        "When is the vet?\nWhen is the dog's checkup?\nWhen do we see the vet?\nOne too many?",
        '1. "When is the vet?"\n\n2. When is the dog\'s checkup?\n- When do we see the vet?',
    ],
)
def test_other_askings_are_read_one_a_line(reply):
    found = askings(Scripted([reply]), "When does the dog go to the doctor?")
    assert found[0] == "When is the vet?" and len(found) == ASKINGS
    assert found[1] == "When is the dog's checkup?"


def test_nothing_usable_is_no_askings():
    assert askings(Scripted([" \n"]), "When does the dog go to the doctor?") == []


def test_only_a_question_in_other_words_needs_them(world):
    chats = world[1]
    assert said_plainly(chats, "What time is lunch with Grandpa Joe on Sunday?")
    assert not said_plainly(chats, "When does our hound visit the doctor?")
