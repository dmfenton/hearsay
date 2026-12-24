from __future__ import annotations

from hearsay.meaning import MeaningRanker, passages, standouts
from hearsay.tools import TextTools


def _vectors(chats, term):
    """Everything points one way but the passage with the term."""
    return {c.id: [[0.0, 1.0] if term in m.text else [1.0, 0.0] for m in c.messages] for c in chats}


def test_passages_carry_the_neighbours_and_the_chat(world):
    _, chats = world
    chat = next(c for c in chats if c.name == "Grandpa Joe")
    first = passages(chat)[0]
    assert "Grandpa Joe" in first
    assert chat.messages[1].text in first


def test_meaning_finds_what_words_miss(world):
    _, chats = world
    question = "Where is the party at the new home?"
    stands = standouts([0.0, 1.0], _vectors(chats, "82 Harbor"))
    tools = TextTools(chats, ranker=MeaningRanker(chats, stands))
    opened = tools.opening_look(question)
    assert opened is not None and "82 Harbor" in opened[1]


def test_without_a_standout_words_decide(world):
    _, chats = world
    question = "What time is lunch with Grandpa Joe on Sunday?"
    flat = {c.id: [0.0] * len(c.messages) for c in chats}
    by_words = TextTools(chats).opening_look(question)
    assert TextTools(chats, ranker=MeaningRanker(chats, flat)).opening_look(question) == by_words
