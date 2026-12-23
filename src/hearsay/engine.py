"""Pick the engine a model id belongs to: MLX, or LiteRT-LM as an experiment."""

from __future__ import annotations

from pathlib import Path

from hearsay.litert import LiteRtModel
from hearsay.model import MlxModel, is_litert


def load(model_id: str, prepared: Path, prefix: str) -> MlxModel | LiteRtModel:
    if is_litert(model_id):
        return LiteRtModel(model_id, prepared.with_name("litert-cache"))
    return MlxModel(model_id, prepared, prefix)
