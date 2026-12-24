"""Lazy, memory-conscious loader for local IndicTrans2 distilled checkpoints."""

from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

ModelDirection = Literal["en-indic", "indic-en"]

COMMON_REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "configuration_indictrans.py",
    "modeling_indictrans.py",
    "tokenization_indictrans.py",
    "tokenizer_config.json",
    "dict.SRC.json",
    "dict.TGT.json",
    "model.SRC",
    "model.TGT",
    "model.safetensors",
)

REQUIRED_FILES_BY_DIRECTION: dict[ModelDirection, tuple[str, ...]] = {
    "en-indic": COMMON_REQUIRED_FILES + ("special_tokens_map.json",),
    "indic-en": COMMON_REQUIRED_FILES,
}


class ModelUnavailableError(RuntimeError):
    """Raised when required local model checkpoint files are missing."""


class ModelLoadError(RuntimeError):
    """Raised when loading a model or tokenizer fails."""


@dataclass
class LoadedModelBundle:
    direction: ModelDirection
    tokenizer: Any
    model: Any
    device: str


def find_missing_model_files(direction: ModelDirection, model_dir: Path) -> list[str]:
    """Return missing or empty required files for a checkpoint directory."""
    if not model_dir.is_dir():
        return list(REQUIRED_FILES_BY_DIRECTION[direction])

    missing: list[str] = []
    for filename in REQUIRED_FILES_BY_DIRECTION[direction]:
        path = model_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(filename)
    return missing


class IndicTransModelLoader:
    """Manages CPU FP32 IndicTrans2 checkpoints with lazy loading and locking."""

    def __init__(
        self,
        en_indic_path: Path,
        indic_en_path: Path,
        device: str = "cpu",
        keep_both_models_loaded: bool = False,
    ) -> None:
        self._paths: dict[ModelDirection, Path] = {
            "en-indic": Path(en_indic_path),
            "indic-en": Path(indic_en_path),
        }
        self._device = device
        self._keep_both = keep_both_models_loaded
        self._bundles: dict[ModelDirection, LoadedModelBundle] = {}
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def get_model_path(self, direction: ModelDirection) -> Path:
        return self._paths[direction]

    def validate_model_path(self, direction: ModelDirection) -> Path:
        model_dir = self._paths[direction]
        missing = find_missing_model_files(direction, model_dir)
        if missing:
            logger.warning(
                "Model '%s' at '%s' is missing required file(s): %s",
                direction,
                model_dir,
                ", ".join(missing),
            )
            raise ModelUnavailableError(
                f"Translation model '{direction}' is unavailable because required checkpoint files are missing."
            )
        return model_dir

    def get_status(self) -> dict[ModelDirection, dict[str, Any]]:
        """Report on-disk availability and in-memory state without loading models."""
        with self._lock:
            return {
                direction: {
                    "available": len(find_missing_model_files(direction, path)) == 0,
                    "loaded": direction in self._bundles,
                }
                for direction, path in self._paths.items()
            }

    def _evict_other_models(self, keep_direction: ModelDirection) -> None:
        evicted = False
        for direction in list(self._bundles.keys()):
            if direction != keep_direction:
                del self._bundles[direction]
                evicted = True
        if evicted:
            gc.collect()

    def load(self, direction: ModelDirection) -> LoadedModelBundle:
        """Load (or return cached) tokenizer and model for the requested direction."""
        with self._lock:
            existing = self._bundles.get(direction)
            if existing is not None:
                return existing

            model_dir = self.validate_model_path(direction)

            if not self._keep_both:
                self._evict_other_models(keep_direction=direction)

            try:
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                # trust_remote_code=True is required by AI4Bharat's custom
                # tokenization_indictrans.py, configuration_indictrans.py,
                # and modeling_indictrans.py modules in each checkpoint.
                tokenizer = AutoTokenizer.from_pretrained(
                    str(model_dir),
                    trust_remote_code=True,
                    local_files_only=True,
                )
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    str(model_dir),
                    trust_remote_code=True,
                    local_files_only=True,
                    torch_dtype=torch.float32,
                    attn_implementation="eager",
                )
                model.to(self._device)
                model.eval()
            except ModelUnavailableError:
                raise
            except Exception as exc:
                logger.exception(
                    "Failed to load IndicTrans2 model '%s': %s", direction, exc
                )
                raise ModelLoadError(
                    f"Translation model '{direction}' could not be loaded on the server."
                ) from exc

            bundle = LoadedModelBundle(
                direction=direction,
                tokenizer=tokenizer,
                model=model,
                device=self._device,
            )
            self._bundles[direction] = bundle
            return bundle

    def unload_all(self) -> None:
        """Release any loaded checkpoints from memory."""
        with self._lock:
            if self._bundles:
                self._bundles.clear()
                gc.collect()
