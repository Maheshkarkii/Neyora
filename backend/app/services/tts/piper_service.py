"""Local offline Nepali TTS service powered by Piper ONNX (ne_NP-chitwan-medium)."""

from __future__ import annotations

import io
import logging
import threading
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class TTSError(RuntimeError):
    """Base error for text-to-speech synthesis."""


class TTSValidationError(TTSError):
    """Raised when TTS input text or language is invalid."""


class TTSModelUnavailableError(TTSError):
    """Raised when the local Piper voice files are missing or cannot load."""


class TTSInferenceError(TTSError):
    """Raised when WAV synthesis fails unexpectedly."""


@dataclass(frozen=True)
class NepaliTTSResult:
    wav_bytes: bytes
    sample_rate: int
    duration_seconds: float


class PiperTTSService:
    """Thread-safe lazy wrapper around Piper's Nepali ne_NP ONNX voice."""

    def __init__(
        self,
        model_path: Path,
        config_path: Path,
        max_chars: int = 1000,
    ) -> None:
        self._model_path = Path(model_path)
        self._config_path = Path(config_path)
        self._max_chars = max_chars
        self._voice: Any = None
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._voice is not None

    def is_available(self) -> bool:
        return (
            self._model_path.is_file()
            and self._model_path.stat().st_size > 0
            and self._config_path.is_file()
            and self._config_path.stat().st_size > 0
        )

    def _get_voice(self) -> Any:
        if self._voice is not None:
            return self._voice

        if not self.is_available():
            raise TTSModelUnavailableError(
                "Local Nepali voice model is not available on the server."
            )

        try:
            from piper_tts import PiperVoice

            logger.info("Loading Piper Nepali TTS voice '%s'", self._model_path.name)
            self._voice = PiperVoice.load(
                str(self._model_path),
                config_path=str(self._config_path),
            )
            return self._voice
        except Exception as exc:
            logger.exception("Failed to load Piper Nepali TTS voice: %s", exc)
            raise TTSModelUnavailableError(
                "Local Nepali voice model could not be loaded on the server."
            ) from exc

    def synthesize(self, text: str, language: str = "ne") -> NepaliTTSResult:
        if language != "ne":
            raise TTSValidationError(
                "Backend Piper TTS currently supports Nepali ('ne') only."
            )

        cleaned = (text or "").strip()
        if not cleaned:
            raise TTSValidationError("Text must not be empty.")

        if len(cleaned) > self._max_chars:
            raise TTSValidationError(
                f"Text exceeds maximum speech synthesis length of {self._max_chars} characters."
            )

        with self._lock:
            voice = self._get_voice()
            buffer = io.BytesIO()
            try:
                with wave.open(buffer, "wb") as wav_file:
                    voice.synthesize_wav(cleaned, wav_file)
                wav_bytes = buffer.getvalue()
                with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
                    sample_rate = reader.getframerate()
                    duration = (
                        reader.getnframes() / float(sample_rate)
                        if sample_rate
                        else 0.0
                    )
            except TTSError:
                raise
            except Exception as exc:
                logger.exception("Piper Nepali synthesis failed: %s", exc)
                raise TTSInferenceError(
                    "Failed to synthesize Nepali speech. Please try again."
                ) from exc

        if not wav_bytes:
            raise TTSInferenceError("Speech synthesis produced empty audio.")

        return NepaliTTSResult(
            wav_bytes=wav_bytes,
            sample_rate=sample_rate,
            duration_seconds=round(duration, 3),
        )


@lru_cache
def get_tts_service() -> PiperTTSService:
    settings = get_settings()
    return PiperTTSService(
        model_path=settings.tts_piper_model_path,
        config_path=settings.tts_piper_config_path,
        max_chars=settings.tts_max_chars,
    )
