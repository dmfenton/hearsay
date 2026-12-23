from __future__ import annotations

import json

from conftest import Scripted, answer

from hearsay import agent


def test_plain_question_needs_one_model_call(world):
    now, chats = world
    model = Scripted([answer("Lunch moved to 1:15.")])
    result = agent.ask(model, chats, "What time is lunch with Grandpa Joe on Sunday?", now=now)
    assert result.status == "answered"
    assert result.steps == 1
    shown = model.seen[0]
    # Code ran `look` for the named person before the model's first call.
    assert json.loads(shown[2]["content"])["tool"] == "look"
    assert "1:15" in shown[3]["content"]
    assert [c.name for c in result.chats] == ["Grandpa Joe"]


def test_tool_loop_then_answer(world):
    now, chats = world
    call = json.dumps({"tool": "search", "arguments": {"words": "goggles"}})
    model = Scripted([call, answer("Ellie asked about goggles.")])
    result = agent.ask(model, chats, "Who asked about goggles?", now=now)
    assert result.steps == 2
    assert "Result of search" in model.seen[1][-1]["content"]
    assert "goggles" in model.seen[1][-1]["content"]


def test_answer_without_reading_is_sent_back(world):
    now, chats = world
    read = json.dumps({"tool": "read", "arguments": {"chat_id": chats[2].id}})
    model = Scripted([answer("Probably Tuesday."), read, answer("82 Harbor Lane, 3B.")])
    result = agent.ask(model, chats, "zzz?", now=now)
    assert model.seen[1][-1]["content"] == "Read the relevant chat first."
    assert result.answer == "82 Harbor Lane, 3B."


def test_not_found_is_its_own_status(world):
    now, chats = world
    model = Scripted([answer("Not found in the texts.")])
    result = agent.ask(model, chats, "When is my car service appointment?", now=now)
    assert result.status == "not_found"


def test_repeated_call_is_nudged(world):
    now, chats = world
    call = json.dumps({"tool": "find_chats", "arguments": {"name": "Omar"}})
    model = Scripted([call, call, answer("Not found in the texts.")])
    agent.ask(model, chats, "zzz?", now=now)
    assert "already have this result" in model.seen[2][-1]["content"]


def test_step_budget(world):
    now, chats = world
    calls = [json.dumps({"tool": "search", "arguments": {"words": f"w{i}"}}) for i in range(9)]
    result = agent.ask(Scripted(calls), chats, "zzz?", now=now)
    assert result.status == "no_answer"


def test_gemma_native_call_syntax():
    call = agent.parse_call('<|tool_call>call:find_chats{name: "Omar"}<tool_call|>')
    assert call is not None and call[:2] == ("find_chats", {"name": "Omar"})


def test_text_after_a_call_is_dropped():
    call = agent.parse_call('{"tool": "look", "arguments": {"name": "Leo"}} and then I guess')
    assert call is not None and call[2] == '{"tool": "look", "arguments": {"name": "Leo"}}'


def test_system_prompt_has_no_message_text(world):
    now, chats = world
    prompt = agent.system_prompt(chats, now)
    assert "Theo Grant, Priya Shah" in prompt
    assert "Wingspan" not in prompt
    assert "Sunday January 10, 2027" in prompt
    assert prompt.startswith(agent.PREFIX)  # the fixed part the model reads once
    assert "{" not in agent.PREFIX.split("- look")[0]


def test_not_found_in_other_words_is_one_status():
    assert agent._not_found("I could not find a car service appointment.") == agent.NOT_FOUND
    assert agent._not_found("There is no mention of a car service.") == agent.NOT_FOUND
    assert agent._not_found("Sunday at 1:15.") == "Sunday at 1:15."


def test_silent_texts_are_not_found():
    assert agent._not_found("The texts do not mention Hana's shoe size.") == agent.NOT_FOUND
    kept = "The texts do not say when, but Omar said soon."
    assert agent._not_found(kept) == kept


def test_not_found_with_nothing_opened_ends_at_once(world):
    now, chats = world
    model = Scripted([answer("The texts do not mention a zzz.")])
    result = agent.ask(model, chats, "zzz?", now=now)
    assert (result.status, result.steps) == ("not_found", 1)


def test_a_guess_is_sent_back_only_once(world):
    now, chats = world
    model = Scripted([answer("Tuesday."), answer("Tuesday.")])
    result = agent.ask(model, chats, "zzz?", now=now)
    assert (result.status, result.steps) == ("not_found", 2)
