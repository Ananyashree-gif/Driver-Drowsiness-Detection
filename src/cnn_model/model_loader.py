"""Loads the trained CNN if (and only if) it really exists. No silent fall-backs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.utils.config import CnnConfig, project_path

NOT_TRAINED = "CNN MODEL NOT TRAINED"
NO_TENSORFLOW = "TENSORFLOW NOT INSTALLED (CNN unavailable)"


@dataclass
class CnnLoadResult:
    model: object | None
    status: str                 # "READY" or a clear failure message
    meta: dict | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None


def load_cnn(cfg: CnnConfig | None = None) -> CnnLoadResult:
    cfg = cfg or CnnConfig()
    mp = project_path(cfg.model_path)
    if not Path(mp).exists():
        return CnnLoadResult(None, NOT_TRAINED)
    try:
        from tensorflow import keras   # lazy import
    except ImportError:
        return CnnLoadResult(None, NO_TENSORFLOW)
    try:
        model = keras.models.load_model(str(mp))
    except Exception as exc:  # corrupt / incompatible file
        return CnnLoadResult(None, f"CNN MODEL COULD NOT BE LOADED: {exc}")
    meta = None
    metap = project_path(cfg.meta_path)
    if Path(metap).exists():
        try:
            meta = json.loads(Path(metap).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = None
    return CnnLoadResult(model, "READY", meta)
