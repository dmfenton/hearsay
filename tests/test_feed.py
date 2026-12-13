from __future__ import annotations

from datetime import UTC, datetime, timedelta

from hearsay import feed

NOW = datetime(2027, 1, 10, 15, tzinfo=UTC)


def _at(days: float) -> str:
    return (NOW - timedelta(days=days)).isoformat()


def _document() -> dict[str, object]:
    return {
        "schema": 1,
        "generated_at": _at(0.001),
        "sources": {"messages": "ok", "whatsapp": "not_installed", "contacts": "ok"},
        "chats": [
            {
                "id": "a",
                "service": "imessage",
                "name": "",
                "known": True,
                "messages": [
                    {"at": _at(2), "from": "Sam Rivera", "text": "Dinner Friday?"},
                    {"at": _at(1.5), "from": "Me", "text": "Yes!"},
                    {"at": _at(1), "from": "Me", "text": "   "},
                ],
            },
            {
                "id": "b",
                "service": "imessage",
                "name": "",
                "known": False,
                "messages": [
                    {"at": _at(0.5), "from": "+15550100", "text": "You won a prize"},
                ],
            },
            {
                "id": "c",
                "service": "whatsapp",
                "name": "Band",
                "messages": [
                    {"at": _at(45), "from": "Kai", "text": "old news"},
                ],
            },
            {
                "id": "d",
                "service": "whatsapp",
                "name": "Book club",
                "messages": [
                    {"at": _at(0.2), "from": "Kai", "text": "Chapter 4 for Thursday"},
                ],
            },
        ],
    }


def test_parse_keeps_known_recent_chats_newest_first():
    parsed = feed.parse(_document(), now=NOW)
    assert [c.name for c in parsed.chats] == ["Book club", "Sam Rivera"]
    assert parsed.state == "fresh"
    sam = parsed.chats[1]
    assert [m.text for m in sam.messages] == ["Dinner Friday?", "Yes!"]
    assert sam.id.startswith("c") and len(sam.id) == 9


def test_days_narrow_the_window():
    parsed = feed.parse(_document(), now=NOW, days=1)
    assert [c.name for c in parsed.chats] == ["Book club"]


def test_no_access_is_unavailable():
    document = _document() | {"sources": {"messages": "no_access", "whatsapp": "not_installed"}}
    assert feed.parse(document, now=NOW).state == "unavailable"


def test_old_read_is_stale():
    document = _document() | {"generated_at": _at(1)}
    assert feed.parse(document, now=NOW).state == "stale"


def test_missing_file_is_unavailable():
    assert feed.load(fresh=False).state == "unavailable"
