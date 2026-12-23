"""An experiment: the local model through Google's LiteRT-LM on the Mac's GPU instead of MLX.

On a 24 GB M2, Gemma 4 E4B scored the same as on MLX with a smaller memory footprint, and its
multi-token prediction drafts several tokens at a time. Install with `hearsay[litert]`.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hearsay.agent import parse_call
from hearsay.model import ModelUnavailable, reply_complete, visible_reply, weights_file
from hearsay.turns import Message, continuation

# The engine reserves room for this many tokens (the prompt, tool results and replies of one
# question) when it loads.
CONTEXT_TOKENS = 16_384


def _text(part: Any) -> str:
    content = part.to_json().get("content", [])
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content if isinstance(c, dict))


class LiteRtModel:
    """One engine per process and one conversation per question: a call that only adds turns
    after the model's own reply sends just those turns."""

    def __init__(self, model_id: str, cache: Path) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            self._lm: Any = importlib.import_module("litert_lm")
            hub: Any = importlib.import_module("huggingface_hub")
            weights = hub.hf_hub_download(model_id, weights_file(model_id), local_files_only=True)
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._engine: Any = self._lm.Engine(
                weights,
                backend=self._lm.Backend.GPU(),
                max_num_tokens=CONTEXT_TOKENS,
                # Compiled GPU programs, so only the first load compiles them.
                cache_dir=str(cache),
                speculative_decoding_config=self._lm.SpeculativeDecodingConfig(
                    mode=self._lm.SpeculativeDecodingMode.ON
                ),
            )
        except Exception as error:  # an absent package or weights are one typed state
            raise ModelUnavailable(type(error).__name__) from error
        self._conversation: Any = None
        self._seen: list[Message] = []

    def prepare(self) -> bool:
        """LiteRT-LM can't save a read prompt to disk, so there is nothing to prepare."""
        return False

    def close(self) -> None:
        if self._conversation is not None:
            self._conversation.close()
            self._conversation = None
        self._engine.close()

    def _next(self, messages: Sequence[Message]) -> str:
        """The text to send, after opening a new conversation when the last can't go on."""
        users = continuation(self._seen, messages) if self._conversation is not None else None
        if users is not None:
            return "\n\n".join(m["content"] for m in users)
        if self._conversation is not None:
            self._conversation.close()
        self._conversation = self._engine.create_conversation(
            messages=[dict(m) for m in messages[:-1]],
            # Always the likeliest token, as with MLX.
            sampler_config=self._lm.SamplerConfig(top_k=1, temperature=0.0),
            automatic_tool_calling=False,
        )
        return messages[-1]["content"]

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        prompt = self._next(messages)
        self._seen = []  # until this reply is complete the conversation is not reusable
        text, stopped = "", False
        for part in self._conversation.send_message_stream(prompt, max_output_tokens=max_tokens):
            if stopped:
                continue  # drain what was already on its way
            text += _text(part)
            # Stop at a whole answer. A stopped conversation can't be continued, so other tool
            # calls run to their own end.
            if text.rstrip().endswith(("}", ">")) and reply_complete(text):
                call = parse_call(visible_reply(text))
                if call is not None and call[0] == "answer":
                    stopped = True
                    self._conversation.cancel_process()
        if not stopped:
            self._seen = list(messages)
        return visible_reply(text)
