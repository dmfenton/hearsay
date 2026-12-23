"""Which local model to use, and the ones that run on Apple's MLX (`litert.py` has the rest).
Weights are downloaded once and read offline."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hearsay.turns import Message, continuation, next_turns


class ModelUnavailable(RuntimeError):
    """The local model could not be loaded; the reason is a short code."""


@dataclass(frozen=True, slots=True)
class Choice:
    id: str
    label: str
    gigabytes: float
    min_memory_gb: int


# The smallest models that pass the bundled eval, picked for memory while answering (between
# questions none is loaded). Gemma 4 E4B made 2 mistakes in 33 questions on LiteRT-LM and 3 on
# MLX, where it also took a third longer and 1 to 2 GB more. The 12B is three times slower. On
# Macs with less than 16 GB, Gemma 4 E2B (about 3 GB) can lead with a superseded date in a long
# back-and-forth. The 26B mixture of experts needs 14 GB and swapped a busy 24 GB Mac.
MODELS = (
    Choice("litert-community/gemma-4-E4B-it-litert-lm", "Gemma 4 E4B (LiteRT-LM)", 3.5, 16),
    Choice("mlx-community/gemma-4-e2b-it-4bit", "Gemma 4 E2B (4-bit)", 3.6, 8),
)
# What setup picked by itself before 1.1.0; a Mac that still has it moves to the new pick.
RETIRED_PICKS = ("mlx-community/gemma-4-e4b-it-qat-OptiQ-4bit",)
DEFAULT_MODEL = MODELS[0].id
# Tokens per prefill pass (mlx_lm generate_step's default).
PREFILL_STEP = 2048
_LITERT = "-litert-lm"


def choose(memory_gb: float) -> Choice:
    """The fastest model that leaves this Mac room to breathe."""
    return next((c for c in MODELS if memory_gb >= c.min_memory_gb), MODELS[-1])


# Gemma 4 opens a reply with a (possibly empty) thought channel: <|channel>thought ...<channel|>.
_THOUGHT = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)


def visible_reply(raw: str) -> str:
    text = _THOUGHT.sub("", raw)
    for token in ("<end_of_turn>", "<|return|>", "<|end|>", "<|call|>"):
        text = text.replace(token, "")
    return text.strip()


def reply_complete(raw: str) -> bool:
    """A reply that already holds one whole tool call. Generation stops right there: what a
    model writes after its call is dropped anyway, and Gemma 4 sometimes never closes its turn
    after one, running to the token cap."""
    body = visible_reply(raw)
    if body.endswith("<tool_call|>"):
        return True
    if not (body.startswith("{") and body.endswith("}")):
        return False
    try:
        json.JSONDecoder().raw_decode(body)
    except ValueError:
        return False
    return True


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class MlxModel:
    """An open-weight model through MLX, loaded once per process.

    The prompt cache lives for one question: a call that only adds turns after the model's own
    reply feeds just those turns (`turns.py`); anything else starts from
    the saved read of the fixed instructions.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        prepared: Path | None = None,
        prefix: str | None = None,
    ) -> None:
        # Read the downloaded weights only: no download, no telemetry.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            self._mlx: Any = importlib.import_module("mlx_lm")
            self._model, self._tokenizer = self._mlx.load(model_id, lazy=True)
            self._caches: Any = importlib.import_module("mlx_lm.models.cache")
        except Exception as error:  # an absent package or weights are one typed state
            raise ModelUnavailable(type(error).__name__) from error
        self._cache: Any = None
        self._seen: list[Message] = []
        self._stop_text = ""
        self._prepared = prepared
        # The start of every system prompt that never changes: read once, kept on disk.
        self._prefix = prefix
        self._model_id = model_id

    def close(self) -> None:
        """Nothing to release: MLX frees the model with the process."""

    def _head(self, rendered: str) -> str | None:
        """The rendered prompt up to the end of the fixed prefix, or None without one."""
        if not self._prefix:
            return None
        at = rendered.find(self._prefix)
        return rendered[: at + len(self._prefix)] if at >= 0 else None

    def _key(self, head: str) -> str:
        # Models that share a chat template render the same head, but their saved reads differ
        # in shape: the key names the model too, so one never loads another's.
        return _digest(f"{self._model_id}\n{head}")

    def _saved_head(self) -> str | None:
        probe = self._render([{"role": "system", "content": f"{self._prefix}\n\n."}], False)
        return self._head(probe)

    def is_prepared(self) -> bool:
        """The saved read of the prefix matches it (reads only the file's header)."""
        head = self._saved_head()
        return head is not None and self._load_prepared(self._key(head)) is not None

    def prepare(self) -> bool:
        """Read the fixed prefix and save that work to `prepared` (owner-only). False when the
        saved work already matches, or there is nothing to prepare."""
        head = self._saved_head()
        if self._prepared is None or head is None:
            return False
        key = self._key(head)
        if self._load_prepared(key) is not None:
            return False
        cache = self._caches.make_prompt_cache(self._model)
        tokens = self._tokenizer.encode(head, add_special_tokens=False)
        mx: Any = importlib.import_module("mlx.core")
        # The last token goes in alone: a multi-token pass leaves each sliding-window layer
        # holding its window plus that pass, while a one-token step trims it back to the window.
        passes = [*range(0, len(tokens) - 1, PREFILL_STEP), len(tokens) - 1]
        for start, end in zip(passes, [*passes[1:], len(tokens)], strict=True):
            self._model(mx.array(tokens[start:end])[None], cache=cache)
            mx.eval([c.state for c in cache])
        partial = self._prepared.with_suffix(".partial.safetensors")
        self._caches.save_prompt_cache(str(partial), cache, {"key": key})
        partial.chmod(0o600)
        partial.replace(self._prepared)
        return True

    def _load_prepared(self, key: str) -> Any:
        if self._prepared is None or not self._prepared.exists():
            return None
        try:
            cache, metadata = self._caches.load_prompt_cache(
                str(self._prepared), return_metadata=True
            )
        except Exception:  # an unreadable file is the same as none: read the prompt again
            return None
        return cache if metadata.get("key") == key else None

    def _render(self, messages: Sequence[Message], generation_prompt: bool) -> str:
        return str(
            self._tokenizer.apply_chat_template(
                list(messages),
                add_generation_prompt=generation_prompt,
                enable_thinking=False,
                tokenize=False,
            )
        )

    def _prompt(self, messages: Sequence[Message]) -> str:
        users = continuation(self._seen, messages)
        if users is not None and self._cache is not None:
            try:
                return next_turns(self._render, messages[0], users, self._stop_text)
            except ValueError:
                pass
        whole = self._render(messages, True)
        head = self._head(whole)
        if head is not None:
            # First question after an install or upgrade saves the prefix for every later one.
            prepared = self._load_prepared(self._key(head))
            if prepared is None and self.prepare():
                prepared = self._load_prepared(self._key(head))
            if prepared is not None:
                self._cache = prepared
                return whole[len(head) :]
        self._cache = self._caches.make_prompt_cache(self._model)
        return whole

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        prompt = self._tokenizer.encode(self._prompt(messages), add_special_tokens=False)
        self._seen = []  # until this reply is complete the cache is not reusable
        text, last = "", None
        for last in self._mlx.stream_generate(
            self._model, self._tokenizer, prompt, max_tokens=max_tokens, prompt_cache=self._cache
        ):
            text += last.text
            if last.text.endswith(("}", ">")) and reply_complete(text):
                break
        stopped = last is not None and last.finish_reason == "stop"
        self._stop_text = self._tokenizer.decode([last.token]) if last and stopped else ""
        self._seen = list(messages)
        return visible_reply(text)


def is_litert(model_id: str) -> bool:
    """Google publishes its LiteRT-LM weights in repositories named <model>-litert-lm."""
    return model_id.endswith(_LITERT)


def weights_file(model_id: str) -> str:
    """The desktop GPU file; the same repository also holds phone, web and NPU builds."""
    return model_id.rsplit("/", 1)[-1].removesuffix(_LITERT) + ".litertlm"


def download(model_id: str) -> Path:
    """The one network step: the public model weights. Never a question or a message."""
    hub: Any = importlib.import_module("huggingface_hub")
    if is_litert(model_id):
        return Path(hub.hf_hub_download(model_id, weights_file(model_id)))
    return Path(hub.snapshot_download(model_id))


def downloaded(model_id: str) -> bool:
    hub: Any = importlib.import_module("huggingface_hub")
    try:
        if is_litert(model_id):
            hub.hf_hub_download(model_id, weights_file(model_id), local_files_only=True)
        else:
            hub.snapshot_download(model_id, local_files_only=True)
    except Exception:
        return False
    return True
