"""The local model through Google's LiteRT-LM, on the Mac's GPU.

The same Gemma 4 E4B as on MLX, with as few mistakes on the bundled eval, but it loads faster,
takes less memory, and drafts several tokens at a time (multi-token prediction).
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hearsay.model import ModelUnavailable, reply_complete, visible_reply, weights_file
from hearsay.turns import Message, continuation

# The engine reserves room for this many tokens (the prompt, tool results and replies of one
# question) when it loads.
CONTEXT_TOKENS = 16_384
# Pieces a reply may run on after its whole tool call before it is stopped.
GRACE_PARTS = 16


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
            self._lm.set_min_log_severity(self._lm.LogSeverity.ERROR)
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
        # Tokens the model may think for before each reply; 0 leaves thinking off.
        self.thinking = 0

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
            **self._thinks(),
        )
        return messages[-1]["content"]

    def _thinks(self) -> dict[str, Any]:
        if not self.thinking:
            return {}
        config = self._lm.ThinkingConfig(enable_thinking=True, thinking_token_budget=self.thinking)
        return {"thinking_config": config}

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        prompt = self._next(messages)
        self._seen = []  # until this reply is complete the conversation is not reusable
        text, whole, extra, stopped = "", "", 0, False
        # Thoughts count toward the output limit, so they get their own room.
        limit = max_tokens + self.thinking
        for part in self._conversation.send_message_stream(prompt, max_output_tokens=limit):
            if whole:
                extra += 1
                # A model that ends its turn by itself leaves a conversation that can go on; one
                # that rambles past its call is stopped, and the next turn starts a new one.
                if extra > GRACE_PARTS and not stopped:
                    stopped = True
                    self._conversation.cancel_process()
                continue
            text += _text(part)
            if text.rstrip().endswith(("}", ">")) and reply_complete(text):
                whole = text
        if not stopped:
            self._seen = list(messages)
        return visible_reply(whole or text)
