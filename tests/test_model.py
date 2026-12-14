from __future__ import annotations

from hearsay import model
from hearsay.model import MODELS, choose, reply_complete, visible_reply
from hearsay.turns import continuation, next_turns


def test_choose_by_memory():
    assert choose(24).id == MODELS[0].id
    assert choose(16).id == MODELS[0].id
    assert choose(8).id == MODELS[1].id
    assert all(c.gigabytes < 8 for c in MODELS)  # no default model needs a big Mac


def test_reply_complete_stops_at_a_whole_call():
    assert reply_complete('<|channel>thought<channel|>{"tool": "look", "arguments": {}}')
    assert not reply_complete('{"tool": "look", "arguments": {')
    assert reply_complete('<|tool_call>call:look{name: "Leo"}<tool_call|>')
    assert visible_reply("<|channel>thought x<channel|> hi<end_of_turn>") == "hi"


def test_continuation_only_after_the_models_reply():
    system = {"role": "system", "content": "s"}
    user = {"role": "user", "content": "q"}
    reply = {"role": "assistant", "content": "r"}
    result = {"role": "user", "content": "x"}
    assert continuation([system, user], [system, user, reply, result]) == [result]
    assert continuation([system, user], [system, user, result]) is None
    assert continuation([], [system]) is None


def test_next_turns_builds_from_template_pieces():
    def render(messages, generation_prompt):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if generation_prompt else "")

    system = {"role": "system", "content": "s"}
    users = [{"role": "user", "content": "x"}]
    assert next_turns(render, system, users, "") == "</><user>x</><assistant>"
    assert next_turns(render, system, users, "</>") == "<user>x</><assistant>"


def test_one_model_at_a_time():
    from hearsay import service

    with service.one_model(wait=False) as first:
        assert first
        with service.one_model(wait=False) as second:
            assert not second
    with service.one_model(wait=False) as again:
        assert again


def test_saved_read_key_names_the_model():
    """Two models with one chat template render the same head; neither may load the other's read."""
    big, small = (object.__new__(model.MlxModel), object.__new__(model.MlxModel))
    big._model_id, small._model_id = "org/big", "org/small"
    assert big._key("head") != small._key("head")
    assert big._key("head") == big._key("head")
