from __future__ import annotations

import pytest

from hearsay import evaluate
from hearsay.tools import LOOK_MESSAGES, TextTools


def test_opening_look_names_the_person_and_topic(world):
    _, chats = world
    opening = TextTools(chats).opening_look("When is game night with Theo?")
    assert opening is not None
    arguments, result = opening
    assert arguments == {"name": "Theo", "about": "game night"}
    assert result.startswith("Chat Theo Grant, Priya Shah")
    # Starts one message before the first mention, keeps the newest, and is compact.
    assert "Game night at our place" in result
    assert "February it is" in result
    assert "Thu Dec 31 2026:" in result


def test_opening_look_without_a_name_uses_the_busiest_chat(world):
    _, chats = world
    opening = TextTools(chats).opening_look("Are swim lessons on this Wednesday?")
    assert opening is not None
    assert opening[0]["name"] == "Dolphins swim team"


def test_capitalized_question_words_are_not_people(world):
    _, chats = world
    assert TextTools(chats).opening_look("Is there anything new?") is None


def test_look_is_bounded(world):
    _, chats = world
    tools = TextTools(chats)
    result = tools.call("look", {"name": "Max", "about": "tickets"})
    shown = [line for line in result.splitlines() if line.startswith("[")]
    assert len(shown) == LOOK_MESSAGES
    assert "messages not shown" in result


def test_look_falls_back_to_search(world):
    _, chats = world
    result = TextTools(chats).call("look", {"name": "Omar", "about": "goggles"})
    assert result.startswith("No chat with Omar mentions it.")
    assert "Ellie Moss" in result


def test_read_and_refs(world):
    _, chats = world
    tools = TextTools(chats)
    nina = next(c for c in chats if c.name == "Nina Alvarez")
    result = tools.call("read", {"chat_id": nina.id, "from_ref": f"{nina.id}.2"})
    assert result.splitlines()[1].startswith(f"[{nina.id}.2]")
    assert nina.id in tools.opened


def test_unknown_tool_and_chat(world):
    _, chats = world
    tools = TextTools(chats)
    assert tools.call("delete", {}) == "error: unknown tool"
    assert tools.call("read", {"chat_id": "nope"}).startswith("error")


def test_headings_cap_a_big_groups_people():
    """A group with hundreds of members shows a few names and a count, not every name."""
    from datetime import UTC, datetime

    from hearsay.catalog import MAX_PARTICIPANTS, people
    from hearsay.feed import Chat, Message

    at = datetime(2027, 1, 10, tzinfo=UTC)
    messages = tuple(Message(at=at, sender=f"Person {i}", text="hi") for i in range(300))
    chat = Chat(id="c1", service="imessage", name="Big", known=True, messages=messages)
    line = people(chat)
    assert line.endswith(f"and {300 - MAX_PARTICIPANTS} more")
    assert line.count(",") == MAX_PARTICIPANTS - 1


def test_directory_rows_stay_short(world):
    from hearsay import catalog

    now, chats = world
    rows = catalog.directory(chats).splitlines()
    one_to_one = next(r for r in rows if " Omar " in f" {r} ")
    assert one_to_one.count("|") == 1  # just the name and the day
    assert all(len(r) < 120 for r in rows)


def _more():
    _, chats = evaluate.synthetic(evaluate.cases("more.json"))
    return TextTools(chats)


def test_opening_look_tells_two_people_with_one_first_name_apart():
    opening = _more().opening_look("What time does Sam Keller\u2019s flight land?")
    assert opening is not None
    assert opening[0] == {"name": "Sam Keller", "about": "flight land"}
    assert "3:20pm" in opening[1]


def test_opening_look_prefers_the_chat_that_covers_the_topic():
    opening = _more().opening_look("When is the next book club?")
    assert opening is not None
    assert opening[0]["name"] == "Book club"
    assert "14 Alder Court" in opening[1]


def test_look_takes_several_people():
    result = _more().call("look", {"name": "Ana Silva, Ben Cho", "about": "dessert"})
    assert result.startswith("Chat Ana Silva, Ben Cho")
    result = _more().call("look", {"name": "Ines Duarte, Carl Lindqvist", "about": "host"})
    assert result.startswith("Chat Book club")


@pytest.mark.parametrize("name", evaluate.SETS)
def test_opening_look_shows_the_answer(name):
    """What the model must quote is in the excerpt code picks before its first call."""
    _, chats = evaluate.synthetic(evaluate.cases(name))
    for case in evaluate.cases(name)["cases"]:
        opening = TextTools(chats).opening_look(case["question"])
        shown = opening[1].casefold() if opening else ""
        for term in case.get("expect_all", []):
            assert term in shown, case["question"]


def test_second_look_needs_half_of_the_topic():
    _, chats = evaluate.synthetic(evaluate.cases("busy.json"))
    tools = TextTools(chats)
    assert tools.second_look("When does my passport expire?") == ""
    assert "Lantern House" in tools.second_look("Where is the anniversary dinner?")
