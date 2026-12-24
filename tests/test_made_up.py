"""The made-up question builder: the same seed gives the same chats, and every question can be
answered from them."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from made_up import KINDS, judge, worlds  # noqa: E402

from hearsay.evaluate import synthetic  # noqa: E402


def test_a_seed_always_gives_the_same_chats() -> None:
    assert worlds(24, 3) == worlds(24, 3)
    assert worlds(12, 3) != worlds(12, 4)


def test_every_question_is_settled_by_a_message_in_its_chats() -> None:
    documents = worlds(120, 5)
    assert sum(len(d["cases"]) for d in documents) == 120
    for document in documents:
        assert len({c["kind"] for c in document["cases"]}) == len(KINDS)
        _, chats = synthetic(document)
        texts = {m.text for chat in chats for m in chat.messages}
        for case in document["cases"]:
            assert set(case["needs"]) <= texts


def test_the_judge_tells_a_replaced_time_from_the_current_one() -> None:
    case = {"verdict": "value", "want": [r"\b7:30\b"], "wrong": [r"\b6:15\b"]}
    assert judge(case, "It is at 7:30.") == "right"
    assert judge(case, "It is at 6:15.") == "wrong"
    assert judge(case, "It moved from 6:15 to 7:30.") == "unclear"
    assert judge(case, "Not found in the texts.") == "not found"


def test_the_judge_reads_a_no() -> None:
    case = {"verdict": "no", "want": [], "wrong": []}
    assert judge(case, "No, Greta is sick.") == "right"
    assert judge(case, "Yes, it is still on.") == "wrong"
    assert judge({"verdict": "absent"}, "Not found in the texts.") == "right"
    assert judge({"verdict": "absent"}, "Size 9.") == "wrong"
