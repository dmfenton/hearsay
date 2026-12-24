from __future__ import annotations

import stat
from dataclasses import replace

import pytest

from hearsay.look import Look
from hearsay.meaning import SIZE, Index, passages

LUNCH = "What time is lunch with Grandpa Joe on Sunday?"


class Points:
    """Everything points one way but text with the term."""

    def __init__(self, *terms: str) -> None:
        self.terms, self.seen = terms, []

    def embed(self, text: str) -> list[float]:
        self.seen.append(text)
        hit = any(term in text for term in self.terms)
        return [float(hit), float(not hit), *[0.0] * (SIZE - 2)]


def test_passages_carry_the_neighbours_and_the_chat(world):
    chat = next(c for c in world[1] if c.name == "Grandpa Joe")
    first = passages(chat)[0]
    assert "Grandpa Joe" in first and chat.messages[1].text in first


def test_meaning_finds_what_words_miss(world, tmp_path):
    _, chats = world
    question = "Where is the party at the fresh abode?"
    embedder = Points("82 Harbor", "abode")
    index = Index(tmp_path / "meaning.npz")
    assert index.add(chats, embedder, float("inf")) == 0
    look = Look(chats, index.ranker(question, chats, embedder))
    assert look.first(question)
    shown = " ".join(c.messages[i].text for c, rows in look.shown for i in rows)
    assert "82 Harbor" in shown


def test_without_a_standout_words_decide(world, tmp_path):
    _, chats = world
    embedder = Points()
    index = Index(tmp_path / "meaning.npz")
    index.add(chats, embedder, float("inf"))
    plain, ranked = Look(chats), Look(chats, index.ranker(LUNCH, chats, embedder))
    plain.first(LUNCH)
    ranked.first(LUNCH)
    assert ranked.shown == plain.shown


def test_each_message_is_embedded_once_and_kept_private(world, tmp_path):
    _, chats = world
    path = tmp_path / "meaning.npz"
    index = Index(path)
    index.add(chats, Points(), float("inf"))
    index.save()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not any(m.text.encode() in path.read_bytes() for m in chats[0].messages)
    again = Points()
    assert Index(path).add(chats, again, float("inf")) == 0 and again.seen == []


def test_messages_that_are_gone_are_forgotten(world, tmp_path):
    _, chats = world
    path = tmp_path / "meaning.npz"
    index = Index(path)
    index.add(chats, Points(), float("inf"))
    index.keep_only(chats[:1])
    index.save()
    again = Points()
    Index(path).add(chats, again, float("inf"))
    assert again.seen and not set(again.seen) & set(passages(chats[0]))
    index.keep_only([])
    index.save()
    assert not path.exists()


def test_out_of_time_leaves_the_rest_for_later(world, tmp_path):
    _, chats = world
    index = Index(tmp_path / "meaning.npz")
    left = index.add(chats, Points(), 0.0)
    assert left > 0
    # With no vectors at all, meaning says nothing and words still work.
    look = Look(chats, index.ranker(LUNCH, chats, Points()))
    assert look.first(LUNCH) and look.shown[0][0].name == "Grandpa Joe"


@pytest.mark.parametrize("content", [b"not an index", b"PK\x03\x04 cut off", b""])
def test_an_unreadable_file_starts_over(world, tmp_path, content):
    path = tmp_path / "meaning.npz"
    path.write_bytes(content)
    assert Index(path).add(world[1], Points(), 0.0) > 0


def test_a_long_message_is_cut_to_what_the_model_is_shown(world):
    chat = world[1][0]
    long = replace(chat, messages=tuple(replace(m, text="word " * 5_000) for m in chat.messages))
    assert max(len(p) for p in passages(long)) < 1_000


def test_a_text_the_model_refuses_is_left_to_its_words(world, tmp_path):
    class Refuses(Points):
        def embed(self, text):
            return None

    chats = world[1]
    index = Index(tmp_path / "meaning.npz")
    assert index.add(chats, Refuses(), float("inf")) == 0
    look = Look(chats, index.ranker(LUNCH, chats, Refuses()))
    assert look.first(LUNCH) and look.shown[0][0].name == "Grandpa Joe"
