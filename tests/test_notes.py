from __future__ import annotations

import json
import stat
from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from conftest import Scripted

from hearsay import answer, notes, paths, service
from hearsay.crawl import STRETCH, crawl
from hearsay.feed import Chat, from_rows
from hearsay.look import Look
from hearsay.notes import Memory
from hearsay.rank import Ranker

NOW = datetime.fromisoformat("2027-01-10T17:00:00+00:00")
SINCE = NOW - timedelta(days=30)


def _chat(name: str, *rows: tuple[float, str, str]) -> Chat:
    return Chat(f"id {name}", "imessage", name, from_rows(rows, NOW))


RUTH = _chat(
    "Ruth Lund",
    (5, "Me", "Hi Nana! Recital Friday at 6:30?"),
    (4.9, "Ruth Lund", "Lovely"),
    (2, "Ruth Lund", "Can we make it 7:15 instead?"),
)
BEA = _chat("Bea Marsh", (1, "Bea Marsh", "Ruth says count her out for that evening"))


def _reply(*found: dict, people: tuple[dict, ...] = ()) -> str:
    return json.dumps({"notes": list(found), "people": list(people)})


def _note(**changed) -> dict:
    return {
        "old": 0,
        "about": "recital",
        "also": "piano performance",
        "now": "Fri Jan 8 at 7:15",
        "state": "agreed",
        "from": [1, 3],
        **changed,
    }


NANA = {
    "name": "Ruth Lund",
    "called": "Nana",
    "relation": "grandmother",
    "whose": "Owner",
    "from": [1],
}


def _remembered(*replies: str, chats=(RUTH,)) -> Memory:
    return crawl(Scripted(replies), chats, Memory())[0]


def test_a_note_names_its_messages_and_is_read_once():
    model = Scripted([_reply(_note(), people=(NANA,))])
    memory, tally = crawl(model, [RUTH], Memory())
    (note,) = memory.of(RUTH).notes
    assert note.line == "recital: Fri Jan 8 at 7:15 (agreed)."
    assert [s.key for s in note.sources] == [notes.source(RUTH.messages[i]).key for i in (0, 2)]
    assert (tally.calls, tally.messages, tally.kept) == (1, 3, 2)
    assert crawl(Scripted([]), [RUTH], memory)[1].calls == 0


@pytest.mark.parametrize(
    "bad",
    [{"now": "Fri Jan 8 at 9:45"}, {"from": []}, {"from": [40]}, {"state": "maybe"}, {"about": ""}],
)
def test_a_note_its_messages_do_not_back_is_dropped(bad):
    memory, tally = crawl(Scripted([_reply(_note(**bad))]), [RUTH], Memory())
    assert memory.of(RUTH).notes == ()
    assert tally.dropped == 1


def test_a_later_message_changes_the_note_it_belongs_to():
    early = replace(RUTH, messages=RUTH.messages[:2])
    first = _reply(_note(now="Fri Jan 8 at 6:30", **{"from": [1]}))
    memory = _remembered(first, chats=(early,))
    model = Scripted([_reply(_note(old=1, **{"from": [3]}))])
    memory, _ = crawl(model, [RUTH], memory)
    assert "1. recital: Fri Jan 8 at 6:30 (agreed)." in model.seen[0][1]["content"]
    (note,) = memory.of(RUTH).notes
    assert note.line == "recital: Fri Jan 8 at 7:15 (agreed). Earlier: Fri Jan 8 at 6:30."
    assert len(note.sources) == 2


def test_a_long_chat_is_read_in_stretches_and_can_stop_between_them():
    long = _chat("Bea Marsh", *((d / 10, "Bea Marsh", f"note {d}") for d in range(STRETCH + 5)))
    saved: list[Memory] = []
    stops = iter([False, True])
    memory, tally = crawl(
        Scripted([_reply()]), [long], Memory(), save=saved.append, stop=lambda: next(stops)
    )
    assert (tally.messages, memory.unread(long), saved) == (STRETCH, STRETCH, [memory])
    assert crawl(Scripted([_reply()]), [long], memory)[1].messages == 5


def test_a_reply_that_cannot_be_read_does_not_hold_up_the_rest():
    memory, tally = crawl(Scripted(["no JSON", _reply()]), [RUTH, BEA], Memory())
    assert tally.unreadable == 1
    assert memory.unread(RUTH) == len(RUTH.messages)


def test_a_nickname_or_relation_becomes_the_name():
    memory = _remembered(_reply(people=(NANA,)))
    for asked in ("When is nana coming?", "When is my grandmother coming?"):
        assert memory.question(asked, [RUTH]) == "When is Ruth Lund coming?"
    # Someone the chats do call Nana, or two who share it, leave the question as it is.
    other = _chat("Nana Osei", (1, "Nana Osei", "hello"))
    assert memory.question("Is Nana in?", [RUTH, other]) == "Is Nana in?"
    twin = _chat("Petra Lund", (1, "Petra Lund", "It's Nana"))
    both = _remembered(
        _reply(people=({**NANA, "name": "Petra Lund"},)),
        _reply(people=(NANA,)),
        chats=(RUTH, twin),
    )
    assert both.question("Is Nana in?", [RUTH, twin]) == "Is Nana in?"


def test_only_people_and_names_the_chat_holds_are_kept():
    made_up = {**NANA, "called": "Gigi", "relation": ""}
    stranger = {**NANA, "name": "Hugo Falk"}
    memory, tally = crawl(Scripted([_reply(people=(made_up, stranger))]), [RUTH], Memory())
    assert (memory.of(RUTH).people, tally.dropped) == ((), 2)


def test_people_are_often_named_by_someone_else():
    chat = _chat("Bea Marsh", (3, "Bea Marsh", "My roommate Hugo is in town. Our plumber is Ruth"))
    hugo = _chat("Hugo Falk", (1, "Hugo Falk", "Train gets in at 4:20"))
    found = (
        {"name": "Hugo", "called": "", "relation": "roommate", "whose": "Bea Marsh", "from": [1]},
        {"name": "Ruth", "called": "", "relation": "plumber", "whose": "Owner", "from": [1]},
    )
    chats = (RUTH, chat, hugo)
    memory, _ = crawl(Scripted([_reply(), _reply(), _reply(people=found)]), chats, Memory())
    assert [p.name for p in memory.of(chat).people] == ["Hugo Falk", "Ruth Lund"]
    asked = "When does Bea\u2019s roommate get in?"
    assert memory.question(asked, chats) == "When does Hugo Falk get in?"
    assert memory.question("Is the plumber coming?", chats) == "Is Ruth Lund coming?"
    model = Scripted([json.dumps({"changes": "", "answer": "At 4:20."})])
    answer.ask(model, chats, asked, now=NOW, memory=memory)
    assert "- Hugo Falk: Bea Marsh's roommate." in model.seen[0][1]["content"]


def test_a_deleted_message_takes_the_notes_with_it():
    memory = _remembered(_reply(_note()))
    assert memory.fit([RUTH], SINCE) == memory
    deleted = replace(RUTH, messages=RUTH.messages[1:])
    assert memory.fit([deleted], SINCE).unread(deleted) == 0
    assert memory.fit([], SINCE) == Memory()
    # One that is only older than what is read leaves the rest of the note standing.
    aged = memory.fit([deleted], RUTH.messages[1].at)
    assert len(aged.of(deleted).notes[0].sources) == 1
    assert memory.fit([replace(RUTH, messages=())], NOW).of(RUTH).notes == ()


def test_notes_help_search_by_the_words_they_add():
    memory = _remembered(_reply(_note()))
    noise = _chat("Hugo Falk", *((d / 9, "Hugo Falk", "same here honestly") for d in range(60)))
    chats, question = (RUTH, noise), "What time is the piano performance?"
    assert not Look(chats, Ranker(chats)).first(question)
    look = Look(chats, Ranker(memory.labelled(chats)))
    assert look.first(question)
    assert look.shown[0] == (RUTH, [0, 1, 2])


def test_the_model_reads_notes_and_news_from_another_chat():
    off = _note(
        about="recital, evening with Ruth", now="Ruth is not coming", state="off", **{"from": [1]}
    )
    memory = _remembered(_reply(off), _reply(_note(), people=(NANA,)), chats=(RUTH, BEA))
    model = Scripted([json.dumps({"changes": "", "answer": "No."})])
    chats = (RUTH, BEA)
    result = answer.ask(
        model,
        chats,
        "Is Nana at the recital?",
        now=NOW,
        ranker=Ranker(memory.labelled(chats)),
        memory=memory,
    )
    user = model.seen[0][1]["content"]
    assert "- Ruth Lund: the owner's grandmother, also called Nana." in user
    assert "- recital: Fri Jan 8 at 7:15 (agreed)." in user
    assert "Ruth is not coming (called off)" in user
    # The message behind the news stands there too, and its chat is named as read.
    assert "count her out" in user and "piano performance" not in user
    assert {c.name for c in result.chats} == {"Ruth Lund", "Bea Marsh"}
    assert user.endswith("Question: Is Nana at the recital?")


def test_without_notes_the_model_reads_what_it_always_did(world):
    now, chats = world
    asked = "What time is lunch with Grandpa Joe on Sunday?"
    reply = json.dumps({"changes": "", "answer": "At 1:15."})
    plain, empty = Scripted([reply]), Scripted([reply])
    answer.ask(plain, chats, asked, now=now)
    answer.ask(empty, chats, asked, now=now, memory=Memory())
    assert plain.seen == empty.seen


def test_notes_are_kept_private_and_start_over_with_another_model():
    memory = _remembered(_reply(_note(), people=(NANA,)))
    path = paths.notes_file()
    notes.save(memory, path, "a")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert notes.load(path, "a") == memory
    assert notes.load(path, "b") == Memory()
    path.write_text('{"version": 1}')
    assert notes.load(path, "a") == Memory()


def test_reading_ahead_makes_way_for_a_question():
    assert not service._question_waits()
    with service._asking():
        assert service._question_waits()
    assert not service._question_waits()
