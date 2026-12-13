"""Feed a local model only the new turns of one question's tool loop.

Each tool step re-sends the whole conversation. Re-reading it from the start cost about half of
an answer's time on an M2 Mac, so the model keeps its prompt cache for the
question and is given only the text after its own last reply. Chat templates re-render earlier
replies differently from what the model generated (Gemma 4 drops the empty thought channel), so
the new text is built from template pieces rather than by comparing two full renderings.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

type Message = Mapping[str, str]
type Render = Callable[[Sequence[Message], bool], str]

_MARK = "\u0000reply\u0000"


def continuation(previous: Sequence[Message], messages: Sequence[Message]) -> list[Message] | None:
    """The user turns after the model's reply, when `messages` only extends `previous` that way."""
    n = len(previous)
    if n == 0 or len(messages) < n + 2 or list(messages[:n]) != list(previous):
        return None
    if messages[n]["role"] != "assistant":
        return None
    users = list(messages[n + 1 :])
    return users if all(m["role"] == "user" for m in users) else None


def next_turns(render: Render, system: Message, users: Sequence[Message], stop_text: str) -> str:
    """Text that closes the model's reply (less the stop token it already wrote), then `users`
    and the opening of its next reply, all as the model's own template writes them."""
    sample = [system, {"role": "user", "content": "?"}, {"role": "assistant", "content": _MARK}]
    close = render(sample, False).split(_MARK, 1)[1]
    if stop_text and close.startswith(stop_text):
        close = close[len(stop_text) :]
    head = render([system], False)
    body = render([system, *users], True)
    if not body.startswith(head):
        raise ValueError("template_not_incremental")
    return close + body[len(head) :]
