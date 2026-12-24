from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from hearsay import evaluate, litert
from hearsay.model import ModelUnavailable, is_litert, weights_file

LITERT = "litert-community/gemma-4-E4B-it-litert-lm"


class Conversation:
    def __init__(self, messages, replies):
        self.messages, self.replies = messages, replies
        self.sent, self.cancelled, self.closed = [], False, False

    def send_message_stream(self, prompt, max_output_tokens):
        self.sent.append(prompt)
        self.limit = max_output_tokens
        for piece in self.replies.pop(0):
            yield SimpleNamespace(
                to_json=lambda p=piece: {"content": [{"type": "text", "text": p}]}
            )

    def cancel_process(self):
        self.cancelled = True

    def close(self):
        self.closed = True


@pytest.fixture
def engine(monkeypatch, tmp_path):
    opened, replies = [], []

    def create_conversation(messages, **settings):
        opened.append(Conversation(messages, replies))
        opened[-1].thinking = settings.get("thinking_config")
        return opened[-1]

    fake = SimpleNamespace(
        Engine=lambda *_, **__: SimpleNamespace(
            create_conversation=create_conversation, close=lambda: None
        ),
        Backend=SimpleNamespace(GPU=lambda: None),
        SpeculativeDecodingConfig=lambda mode: mode,
        SpeculativeDecodingMode=SimpleNamespace(ON=1),
        SamplerConfig=lambda **_: None,
        ThinkingConfig=lambda **config: config,
        LogSeverity=SimpleNamespace(ERROR=4),
        set_min_log_severity=lambda _: None,
    )
    hub = SimpleNamespace(hf_hub_download=lambda *_, **__: "weights")
    monkeypatch.setitem(sys.modules, "litert_lm", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    model = litert.LiteRtModel(LITERT, tmp_path / "cache")
    return SimpleNamespace(model=model, opened=opened, replies=replies)


SYSTEM = {"role": "system", "content": "s"}
QUESTION = {"role": "user", "content": "q"}


def test_thinking_is_off_unless_given_a_budget_of_its_own(engine):
    engine.replies += [["done"], ["done"]]
    engine.model.chat([SYSTEM, QUESTION], 10)
    engine.model.thinking = 256
    engine.model.chat([SYSTEM, QUESTION], 10)
    plain, thinks = engine.opened
    assert (plain.thinking, plain.limit) == (None, 10)
    assert thinks.thinking == {"enable_thinking": True, "thinking_token_budget": 256}
    assert thinks.limit == 266


def test_a_reply_stops_at_its_whole_json(engine):
    reply = '{"changes": "", "answer": "Noon"}'
    engine.replies += [[reply[:20], reply[20:], *["more"] * 20]]
    assert engine.model.chat([SYSTEM, QUESTION], 10) == reply
    asked = engine.opened[0]
    assert asked.cancelled
    assert (asked.messages, asked.sent) == ([SYSTEM], ["q"])


def test_a_follow_up_goes_on_in_the_same_conversation(engine):
    engine.replies += [["Noon"], ["Yes"], ["Later"]]
    first = [SYSTEM, QUESTION]
    said = engine.model.chat(first, 10)
    again = [*first, {"role": "assistant", "content": said}, {"role": "user", "content": "sure?"}]
    assert engine.model.chat(again, 10) == "Yes"
    assert len(engine.opened) == 1 and engine.opened[0].sent == ["q", "sure?"]
    engine.model.chat(first, 10)
    assert len(engine.opened) == 2 and engine.opened[0].closed


def test_a_follow_up_that_gets_nothing_is_asked_again_afresh(engine):
    engine.replies += [["Noon"], [], ["Yes"]]
    said = engine.model.chat([SYSTEM, QUESTION], 10)
    again = [SYSTEM, QUESTION, {"role": "assistant", "content": said}, QUESTION]
    assert engine.model.chat(again, 10) == "Yes"
    assert [c.messages for c in engine.opened] == [[SYSTEM], again[:-1]]


def test_model_ids_name_their_engine_and_file():
    assert is_litert(LITERT) and not is_litert("mlx-community/gemma-4-e2b-it-4bit")
    assert weights_file(LITERT) == "gemma-4-E4B-it.litertlm"


def test_missing_package_is_a_typed_state(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "litert_lm", None)
    with pytest.raises(ModelUnavailable):
        litert.LiteRtModel(LITERT, tmp_path)


def test_bundled_question_sets_load():
    for name in evaluate.SETS:
        document = evaluate.cases(name)
        _, chats = evaluate.synthetic(document)
        assert chats and all(c["question"] for c in document["cases"])


def test_eval_fails_a_weekday_that_is_not_its_date():
    now, _ = evaluate.synthetic(evaluate.cases())
    assert evaluate.weekdays_match("It is on Sunday, January 17th.", now)
    assert not evaluate.weekdays_match("It is on Saturday, January 17th.", now)
    assert not evaluate.weekdays_match("this Wednesday (January 11th)", now)
