from __future__ import annotations

import stat
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from hearsay.feed import Chat, from_rows
from hearsay.look import BUSY_ROOM, LOOK_MESSAGES, Look
from hearsay.meaning import SIZE, Index, MeaningRanker, _key, passages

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


def _busy() -> tuple[Chat, ...]:
    """A plan, dozens of messages, then a change that does not name it."""
    now = datetime.fromisoformat("2027-01-20T17:00:00+00:00")
    rows = [
        [12, "Hana Sato", "Tennis on Friday at 4:10?"],
        [5, "Hana Sato", "stuck at work, an hour later ok?"],
        [4.995, "Me", "sure"],
        *[[28 * n / 200, "Hana Sato", f"Long day number {n}"] for n in range(200)],
    ]
    return (Chat("c1", "imessage", "Hana Sato", from_rows(rows, now)),)


def test_a_change_that_does_not_name_the_plan_is_found_in_a_busy_chat():
    chats = _busy()
    question = "What time is tennis with Hana?"
    nothing = [0.0] * len(chats[0].messages)
    sounds = [float("hour later" in m.text) for m in chats[0].messages]
    for plans, found in ((nothing, False), (sounds, True)):
        look = Look(chats, MeaningRanker(chats, {"c1": nothing}, {"c1": plans}))
        assert look.first(question)
        rows = look.shown[0][1]
        text = " ".join(chats[0].messages[i].text for i in rows)
        assert ("an hour later" in text) is found and len(rows) <= LOOK_MESSAGES * BUSY_ROOM
        assert "4:10" in text


@pytest.mark.parametrize(
    ("asked", "shown"),
    [
        ("Pottery on Friday? Same place", [0, 1, 7, 8, 9, 10, 11]),
        ("Pottery on Friday?", [9, 10, 11]),
    ],
)
def test_a_chat_is_read_further_back_only_when_a_message_refers_back(asked, shown):
    now = datetime.fromisoformat("2027-01-20T17:00:00+00:00")
    rows = [
        [8, "Hana Sato", "The recital is at Quarry Lake"],
        *[[7 - n / 2, "Me", f"Long day number {n}"] for n in range(9)],
        [2, "Hana Sato", asked],
        [1, "Me", "Yes please"],
    ]
    chats = (Chat("c1", "imessage", "Hana Sato", from_rows(rows, now)),)
    sounds = [float("recital" in m.text) for m in chats[0].messages]
    look = Look(chats, MeaningRanker(chats, {"c1": [0.0] * len(sounds)}, {"c1": sounds}))
    assert look.first("Where are Hana and I doing pottery?")
    assert look.shown[0][1] == shown


def test_how_much_a_message_sounds_like_a_plan_is_kept(world, tmp_path):
    _, chats = world
    path = tmp_path / "meaning.npz"
    index = Index(path)
    index.add(chats, Points(), float("inf"))
    index.save()
    plans = Index(path).plans(chats)
    assert plans == index.plans(chats)
    assert all(0 < chance < 1 for rows in plans.values() for chance in rows)


def test_an_index_of_passages_only_is_filled_in(world, tmp_path):
    _, chats = world
    path = tmp_path / "meaning.npz"
    index = Index(path)
    index.add(chats, Points(), float("inf"))
    index.save()
    with np.load(path) as saved:  # what 1.2 kept
        wanted = {_key(text) for chat in chats for text in passages(chat)}
        rows = [bytes(k) in wanted for k in saved["keys"]]
        np.savez(path, keys=saved["keys"][rows], vectors=saved["vectors"][rows])
    old, again = Index(path), Points()
    assert not any(any(rows) for rows in old.plans(chats).values())
    old.standouts([1.0] + [0.0] * (SIZE - 1), chats)  # passages alone still count
    assert old.add(chats, again, float("inf")) == 0
    # Only each message by itself is embedded, not its passage again.
    assert again.seen and all(text.startswith("title: none") for text in again.seen)


def test_what_a_message_says_by_itself_counts_beside_its_passage(world, tmp_path):
    chats = world[1]
    asked = [1.0] + [0.0] * (SIZE - 1)
    index = Index(tmp_path / "meaning.npz")
    index.add(chats, Points("82 Harbor"), float("inf"))
    hits = [
        (share, "82 Harbor" in m.text)
        for chat in chats
        for share, m in zip(index.standouts(asked, chats)[chat.id], chat.messages, strict=True)
        if share
    ]
    # Its neighbours stand out too, since their passages hold it, but less.
    assert any(says for _, says in hits) and not all(says for _, says in hits)
    assert min(s for s, says in hits if says) > max(s for s, says in hits if not says)
