from __future__ import annotations

from hearsay.model import MODELS, choose, reply_complete, visible_reply
from hearsay.turns import continuation, next_turns


def test_choose_by_memory():
    assert choose(24).id == MODELS[0].id
    assert choose(36).id == MODELS[0].id
    assert choose(16).id == MODELS[1].id
    assert choose(8).id == MODELS[1].id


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


def test_memory_pressure_from_sysctl(monkeypatch):
    import subprocess

    from hearsay import service

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "4\n", "")
    )
    assert service.memory_pressure() == 4


def test_read_ahead_skips_while_a_question_holds_the_model():
    from hearsay import service

    with service.one_model(wait=False) as first:
        assert first
        with service.one_model(wait=False) as second:
            assert not second
    with service.one_model(wait=False) as again:
        assert again
