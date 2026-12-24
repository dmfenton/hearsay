from __future__ import annotations

import json

import pytest
from conftest import Scripted

from hearsay import evaluate
from hearsay.steps import Line, Steps, agree, facts
from hearsay.tools import TextTools

LUNCH = "What time is lunch with Grandpa Joe on Sunday?"


def _picks(chats, term):
    tools = TextTools(chats)
    tools.opening_look(LUNCH)
    rows = [c.messages[i] for c, indexes in tools.shown for i in indexes]
    return [{"n": n} for n, m in enumerate(rows, 1) if term in m.text]


def _replies(chats, quick, settled):
    return [
        json.dumps({"changes": "", "answer": quick}),
        json.dumps({"messages": _picks(chats, "1:15")}),
        json.dumps({"n": 1, "answer": settled}),
    ]


def test_two_answers_that_agree_are_kept(world):
    now, chats = world
    model = Scripted(_replies(chats, "Lunch is at 1:15.", "It moved to 1:15 PM."))
    trial = Steps(model, chats, LUNCH, now).run()
    assert trial.kept is not None and "1:15" in trial.kept
    assert trial.steps == 3
    # The last step reads fewer messages than the first.
    assert len(model.seen[2][1]["content"]) <= len(model.seen[0][1]["content"])


def test_answers_that_differ_are_handed_over(world):
    now, chats = world
    model = Scripted(_replies(chats, "Lunch is at noon.", "Lunch is at 1:15."))
    assert Steps(model, chats, LUNCH, now).run().kept is None


def test_a_time_no_message_gives_is_handed_over(world):
    now, chats = world
    model = Scripted(_replies(chats, "Lunch is at 3:40.", "Lunch is at 3:40 PM."))
    trial = Steps(model, chats, LUNCH, now).run()
    assert trial.kept is None
    assert "not in the messages" in trial.reason


def test_facts_have_one_form():
    assert facts("Saturday, January 16, 2027 at 5:00 PM") == {"sat", "16", "5"}
    assert facts("Sat Jan 16 at 5") == {"sat", "16", "5"}
    assert facts("4:40pm, code 0852") == {"4m40", "0852"}


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("You are bringing dessert.", "You are bringing the drinks.", False),
        ("You are bringing dessert.", "Dessert, since Ben took the drinks.", True),
        ("Yes, on Tuesday.", "No, it is off.", False),
        ("It is on Saturday.", "It is on Saturday at 8.", True),
        ("Not found in the texts.", "It is on Saturday.", False),
    ],
)
def test_agreement(first, second, same):
    assert agree(first, second, "What am I bringing?") is same


@pytest.mark.parametrize("name", [*evaluate.SETS, "held.json"])
def test_shown_messages_hold_the_answer(name):
    document = evaluate.cases(name)
    _, chats = evaluate.synthetic(document)
    for case in document["cases"]:
        tools = TextTools(chats)
        tools.opening_look(case["question"])
        assert tools.shown or "not found" in str(case.get("expect_any"))


def test_a_bare_list_of_picks_is_read(world):
    now, chats = world
    replies = _replies(chats, "Lunch is at 1:15.", "Lunch is at 1:15.")
    replies[1] = json.dumps(json.loads(replies[1])["messages"])
    assert Steps(Scripted(replies), chats, LUNCH, now).run().kept is not None


def test_a_yes_or_no_question_needs_both_to_say_it():
    question = "Did I agree to go?"
    assert not agree("You proposed the trip.", "You only asked.", question)
    assert not agree("Yes, you did.", "You said so.", question)
    assert agree("No, you have not replied.", "No, you never replied.", question)


def test_code_says_who_speaks_and_which_day_is_the_same():
    _, chats = evaluate.synthetic(evaluate.cases("busy.json"))
    lines = [Line(c, i) for c in chats for i in range(len(c.messages))]
    lucy = next(line for line in lines if "4:40" in line.message.text)
    assert "[the same day = Tue Jan 19]" in lucy.text
    climbing = next(line for line in lines if "Mine is climbing" in line.message.text)
    assert "[I = Jonah Quill]" in climbing.text
