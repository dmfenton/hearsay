"""Pick the engine a model id belongs to: LiteRT-LM or MLX."""

from __future__ import annotations

from hearsay import paths
from hearsay.litert import LiteRtModel
from hearsay.model import MlxModel, is_litert


def load(model_id: str) -> MlxModel | LiteRtModel:
    if is_litert(model_id):
        return LiteRtModel(model_id, paths.compiled())
    return MlxModel(model_id)
