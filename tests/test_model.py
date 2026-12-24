from __future__ import annotations

from hearsay.model import MODELS, choose, reply_complete, visible_reply


def test_choose_by_memory():
    assert choose(24).id == MODELS[0].id
    assert choose(16).id == MODELS[0].id
    assert choose(8).id == MODELS[1].id
    assert all(c.gigabytes < 8 for c in MODELS)  # no default model needs a big Mac


def test_reply_complete_stops_at_a_whole_object():
    assert reply_complete('<|channel>thought<channel|>{"changes": "", "answer": "Noon"}')
    assert reply_complete('```json\n{"answer": "Noon"}')
    assert not reply_complete('{"changes": {"a": 1}')
    assert visible_reply("<|channel>thought x<channel|> hi<end_of_turn>") == "hi"


def test_one_model_at_a_time():
    from hearsay import service

    with service.one_model(wait=False) as first:
        assert first
        with service.one_model(wait=False) as second:
            assert not second
    with service.one_model(wait=False) as again:
        assert again
