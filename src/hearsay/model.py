"""Which local model to use, and the ones that run on Apple's MLX (`litert.py` has the rest).
Weights are downloaded once and read offline."""

from __future__ import annotations

import importlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ModelUnavailable(RuntimeError):
    """The local model could not be loaded; the reason is a short code."""


@dataclass(frozen=True, slots=True)
class Choice:
    id: str
    label: str
    gigabytes: float
    min_memory_gb: int


# The smallest models that pass the bundled eval, picked for memory while answering (between
# questions none is loaded). Of 63 questions, Gemma 4 E4B got 60 right and E2B 57. E2B on MLX got
# 51, with three times the memory. The 12B is three times slower, and the 26B mixture of experts
# needs 14 GB and swapped a busy 24 GB Mac.
MODELS = (
    Choice("litert-community/gemma-4-E4B-it-litert-lm", "Gemma 4 E4B (LiteRT-LM)", 3.5, 16),
    Choice("litert-community/gemma-4-E2B-it-litert-lm", "Gemma 4 E2B (LiteRT-LM)", 2.5, 8),
)
# What setup picked by itself in earlier versions; a Mac that still has one moves to the new pick.
RETIRED_PICKS = (
    "mlx-community/gemma-4-e4b-it-qat-OptiQ-4bit",
    "mlx-community/gemma-4-e2b-it-4bit",
)
DEFAULT_MODEL = MODELS[0].id
_LITERT = "-litert-lm"
# Finds messages by meaning (`meaning.py`), on every Mac: 165 MB, Apache 2.0.
MEANING_MODEL = "litert-community/embeddinggemma-2-text-270m-litert-lm"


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
    """A reply that already holds one whole JSON object. Generation stops right there: Gemma 4
    sometimes never closes its turn after one, running to the token cap."""
    body = visible_reply(raw).removeprefix("```json").lstrip()
    if not (body.startswith("{") and body.endswith("}")):
        return False
    try:
        json.JSONDecoder().raw_decode(body)
    except ValueError:
        return False
    return True


class MlxModel:
    """An open-weight model through MLX, loaded once per process."""

    def __init__(self, model_id: str) -> None:
        # Read the downloaded weights only: no download, no telemetry.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            self._mlx: Any = importlib.import_module("mlx_lm")
            self._model, self._tokenizer = self._mlx.load(model_id, lazy=True)
        except Exception as error:  # an absent package or weights are one typed state
            raise ModelUnavailable(type(error).__name__) from error

    def close(self) -> None:
        """Nothing to release: MLX frees the model with the process."""

    def tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int) -> str:
        rendered = self._tokenizer.apply_chat_template(
            list(messages), add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        prompt = self._tokenizer.encode(rendered, add_special_tokens=False)
        text = ""
        for part in self._mlx.stream_generate(
            self._model, self._tokenizer, prompt, max_tokens=max_tokens
        ):
            text += part.text
            if part.text.endswith("}") and reply_complete(text):
                break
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
