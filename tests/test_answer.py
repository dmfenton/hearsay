from __future__ import annotations

import json

import pytest
from conftest import Scripted
from conftest import answer as tool_answer

from hearsay import answer, evaluate
from hearsay.brief import Line, read_answer
from hearsay.tools import TextTools

LUNCH = "What time is lunch with Grandpa Joe on Sunday?"


def _brief(text: str) -> str:
    return json.dumps({"changes": "", "answer": text})


def test_the_short_prompt_answers_in_one_call(world):
    now, chats = world
    model = Scripted([_brief("It moved to 1:15.")])
    result = answer.ask(model, chats, LUNCH, now=now)
    assert (result.status, result.answer, result.steps) == ("answered", "It moved to 1:15.", 1)
    system, user = model.seen[0]
    assert "Sunday January 10, 2027" in system["content"]
    assert "1:15" in user["content"] and user["content"].endswith(LUNCH)
    assert [c.name for c in result.chats] == ["Grandpa Joe"]


@pytest.mark.parametrize("first", [_brief("Not found in the texts."), "no JSON here"])
def test_the_tools_take_over_when_it_finds_nothing(world, first):
    now, chats = world
    model = Scripted([first, tool_answer("Lunch is at 1:15.")])
    result = answer.ask(model, chats, LUNCH, now=now)
    assert (result.status, result.answer) == ("answered", "Lunch is at 1:15.")
    assert result.steps == 2


def test_without_the_tools_nothing_found_stands(world):
    now, chats = world
    model = Scripted([_brief("The texts do not mention lunch.")])
    result = answer.ask(model, chats, LUNCH, now=now, dig=False)
    assert (result.status, result.steps) == ("not_found", 1)


def test_an_answer_is_read_from_its_json():
    assert read_answer('```json\n{"changes": "a", "answer": "Noon."}\n```') == "Noon."
    assert read_answer('{"changes": "cut off') == ""
    assert read_answer("[1, 2]") == ""


@pytest.mark.parametrize("name", evaluate.SETS)
def test_every_answerable_question_is_shown_messages(name):
    document = evaluate.cases(name)
    _, chats = evaluate.synthetic(document)
    for case in document["cases"]:
        tools = TextTools(chats)
        tools.opening_look(case["question"])
        assert tools.shown or "not found" in str(case.get("expect_any"))


def test_code_says_who_speaks_and_which_day_is_the_same():
    _, chats = evaluate.synthetic(evaluate.cases("busy.json"))
    lines = [Line(c, i) for c in chats for i in range(len(c.messages))]
    lucy = next(line for line in lines if "4:40" in line.message.text)
    assert "[the same day = Tue Jan 19]" in lucy.text
    climbing = next(line for line in lines if "Mine is climbing" in line.message.text)
    assert "[I = Jonah Quill]" in climbing.text
