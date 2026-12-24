from __future__ import annotations

import json

import pytest
from conftest import Scripted
from test_meaning import Points

from hearsay import engine, feed, paths, service
from hearsay.model import ModelUnavailable

LUNCH = "What time is lunch with Grandpa Joe on Sunday?"


@pytest.fixture
def mac(world, monkeypatch):
    """Made-up texts and stand-in models, and the order they are opened and closed in."""
    now, chats = world
    order: list[str] = []

    class Embedder(Points):
        def close(self):
            order.append("search closed")

    class Model(Scripted):
        def close(self):
            order.append("model closed")

    def load(_):
        order.append("model loaded")
        return Model([json.dumps({"changes": "", "answer": "At 1:15."})])

    texts = feed.Feed(chats, "fresh", {"messages": "ok"}, now)
    monkeypatch.setattr(feed, "load", lambda **_: texts)
    monkeypatch.setattr(service, "LiteRtEmbedder", lambda _: Embedder())
    monkeypatch.setattr(engine, "load", load)
    return order


def test_the_search_model_is_gone_before_the_model_loads(mac):
    result = service.ask(LUNCH)
    assert (result["status"], result["answer"]) == ("answered", "At 1:15.")
    assert mac == ["search closed", "model loaded", "model closed"]
    assert paths.index_file().exists()


def test_without_the_search_model_words_still_answer(mac, monkeypatch):
    def absent(_):
        raise ModelUnavailable("LocalEntryNotFoundError")

    monkeypatch.setattr(service, "LiteRtEmbedder", absent)
    assert service.ask(LUNCH)["status"] == "answered"
    assert not paths.index_file().exists()


def test_setup_embeds_everything_first(mac):
    left: list[int] = []
    assert service.prepare(left.append) == "prepared"
    assert left == [0]
    assert mac == ["search closed", "model loaded", "model closed"]


def test_remember_reads_everything_once(mac, monkeypatch):
    class Reader:
        def chat(self, messages, max_tokens):
            return '{"topics": [], "people": []}'

        def close(self):
            mac.append("model closed")

    monkeypatch.setattr(engine, "load", lambda _: Reader())
    first = service.remember(60)
    assert (first["status"], first["left"], mac) == ("read", 0, ["model closed"])
    assert service.remember(60) == {"status": "up_to_date"}
    assert mac == ["model closed"]
