"""Gemma on Google's LiteRT-LM engine, on this Mac's GPU. Weights are read offline."""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hearsay.model import ModelUnavailable, reply_complete, visible_reply, weights_file

# The engine reserves room for this many tokens when it loads.
# limit: 48 messages of 200 characters with their notes, the prompt, the answer and the second look
# at it are under 7,000.
CONTEXT_TOKENS = 8_192


def _text(part: Any) -> str:
    content = part.to_json().get("content", [])
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content if isinstance(c, dict))


class LiteRtModel:
    """One engine per process, closed before it exits."""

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
        # Tokens the model may think for before each reply; 0 leaves thinking off.
        self.thinking = 0
        # The last conversation and what was said in it, for a follow-up question.
        self._open: Any = None
        self._said: list[dict[str, str]] = []

    def _forget(self) -> None:
        if self._open is not None:
            self._open.close()
        self._open = None

    def close(self) -> None:
        self._forget()
        self._engine.close()

    def _thinks(self) -> dict[str, Any]:
        if not self.thinking:
            return {}
        config = self._lm.ThinkingConfig(enable_thinking=True, thinking_token_budget=self.thinking)
        return {"thinking_config": config}

    def _conversation(self, before: list[dict[str, str]]) -> Any:
        """The open one when these messages are what was said in it, so a follow-up doesn't read
        them all again; else a new one."""
        if self._open is None or self._said != before:
            self._forget()
            self._said = before
            self._open = self._engine.create_conversation(
                messages=before,
                # Always the likeliest token, as with MLX.
                sampler_config=self._lm.SamplerConfig(top_k=1, temperature=0.0),
                automatic_tool_calling=False,
                **self._thinks(),
            )
        return self._open

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        before = [dict(m) for m in messages[:-1]]
        goes_on = self._open is not None and self._said == before
        reply = self._reply(self._conversation(before), messages[-1]["content"], max_tokens)
        if goes_on and not reply:
            # Stopping the last reply early now and then also stops the next one before it starts.
            self._forget()
            reply = self._reply(self._conversation(before), messages[-1]["content"], max_tokens)
        self._said = [*before, dict(messages[-1]), {"role": "assistant", "content": reply}]
        return reply

    def _reply(self, conversation: Any, asked: str, max_tokens: int) -> str:
        # Thoughts count toward the output limit, so they get their own room.
        limit = max_tokens + self.thinking
        text, whole = "", ""
        try:
            for part in conversation.send_message_stream(asked, max_output_tokens=limit):
                if whole:  # stopped; what is left of the stream is dropped
                    continue
                text += _text(part)
                if text.rstrip().endswith("}") and reply_complete(text):
                    whole = text
                    conversation.cancel_process()
        except BaseException:
            self._forget()
            raise
        return visible_reply(whole or text)
