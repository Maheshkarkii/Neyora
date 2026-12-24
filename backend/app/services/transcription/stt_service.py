"""Local speech-to-text transcription service powered by faster-whisper."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)

SUPPORTED_STT_LANGUAGES: frozenset[str] = frozenset({"en", "ne"})

SUPPORTED_AUDIO_MIME_TYPES: frozenset[str] = frozenset(
    {
        "audio/webm",
        "video/webm",  # Some browsers label MediaRecorder audio/webm blobs as video/webm
        "audio/ogg",
        "audio/opus",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/mpeg",
        "audio/mp3",
        "audio/mp4",
        "audio/m4a",
        "audio/x-m4a",
        "audio/aac",
        "audio/flac",
        "audio/x-flac",
    }
)

MIME_TO_EXTENSION: dict[str, str] = {
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".mp4",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
}

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(MIME_TO_EXTENSION.values())


class STTError(RuntimeError):
    """Base exception for speech-to-text errors."""


class AudioValidationError(STTError):
    """Raised when uploaded audio or request parameters are invalid."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class STTModelLoadError(STTError):
    """Raised when the Whisper model cannot be initialized."""


class STTInferenceError(STTError):
    """Raised when transcription fails unexpectedly."""


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    detected_language: str
    duration_seconds: float
    audio_duration_seconds: float


def normalize_content_type(content_type: str | None) -> str:
    """Strip parameters such as ';codecs=opus' from a MIME content type."""
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def resolve_audio_suffix(filename: str | None, content_type: str | None) -> str:
    """Validate audio file format and return a safe temporary file extension."""
    mime = normalize_content_type(content_type)
    ext = Path(filename).suffix.lower() if filename else ""

    if mime in SUPPORTED_AUDIO_MIME_TYPES:
        return ext if ext in SUPPORTED_AUDIO_EXTENSIONS else MIME_TO_EXTENSION[mime]

    if ext in SUPPORTED_AUDIO_EXTENSIONS and mime in ("", "application/octet-stream"):
        return ext

    raise AudioValidationError(
        "Unsupported audio format. Please upload WebM, OGG, WAV, MP3, M4A, MP4, or FLAC audio.",
        status_code=415,
    )


def inspect_audio_duration(file_path: Path) -> float:
    """Validate that the file contains decodable audio and return its duration in seconds."""
    try:
        import av

        with av.open(str(file_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioValidationError(
                    "The uploaded file does not contain a valid audio track.",
                    status_code=400,
                )

            stream = audio_streams[0]
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / float(av.time_base)

            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
                if duration > 0:
                    return duration

            # Browser MediaRecorder WebM streams often omit container duration metadata.
            total_duration = 0.0
            for frame in container.decode(stream):
                if frame.sample_rate and frame.samples:
                    total_duration += frame.samples / frame.sample_rate
            return total_duration
    except AudioValidationError:
        raise
    except Exception as exc:
        logger.warning("Audio validation failed during decode: %s", exc)
        raise AudioValidationError(
            "Invalid or corrupted audio file. Please try recording again.",
            status_code=400,
        ) from exc


class STTService:
    """Thread-safe lazy wrapper around faster-whisper running on CPU with INT8."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        download_root: Path | None = None,
        beam_size: int = 5,
        max_file_size_bytes: int = 10 * 1024 * 1024,
        max_duration_seconds: float = 120.0,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._download_root = Path(download_root) if download_root else None
        self._beam_size = beam_size
        self._max_file_size_bytes = max_file_size_bytes
        self._max_duration_seconds = max_duration_seconds
        self._model: Any = None
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def max_file_size_bytes(self) -> int:
        return self._max_file_size_bytes

    def validate_language(self, language: str) -> str:
        normalized = (language or "").strip().lower()
        if normalized not in SUPPORTED_STT_LANGUAGES:
            raise AudioValidationError(
                "Unsupported language. Use 'en' for English or 'ne' for Nepali.",
                status_code=422,
            )
        return normalized

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel

            if self._download_root is not None:
                self._download_root.mkdir(parents=True, exist_ok=True)

            logger.info(
                "Loading Whisper model '%s' (device=%s, compute_type=%s)",
                self._model_size,
                self._device,
                self._compute_type,
            )
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
                download_root=str(self._download_root) if self._download_root else None,
            )
            return self._model
        except Exception as exc:
            logger.exception("Failed to load faster-whisper model: %s", exc)
            raise STTModelLoadError(
                "Speech-to-text model could not be loaded on the server."
            ) from exc

    def _validate_audio_duration(self, file_path: Path) -> float:
        duration = inspect_audio_duration(file_path)
        if duration <= 0.0:
            raise AudioValidationError(
                "The uploaded audio recording appears to be empty.",
                status_code=400,
            )
        if duration > self._max_duration_seconds:
            raise AudioValidationError(
                f"Audio duration exceeds the maximum allowed limit of {int(self._max_duration_seconds)} seconds.",
                status_code=400,
            )
        return duration

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        language: str,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> TranscriptionResult:
        """Validate, safely persist to a temp file, transcribe, and always clean up."""
        validated_language = self.validate_language(language)

        if not audio_bytes:
            raise AudioValidationError("Audio file is empty.", status_code=400)

        if len(audio_bytes) > self._max_file_size_bytes:
            max_mb = self._max_file_size_bytes / (1024 * 1024)
            raise AudioValidationError(
                f"Audio file exceeds the maximum size limit of {max_mb:.0f} MB.",
                status_code=413,
            )

        suffix = resolve_audio_suffix(filename=filename, content_type=content_type)
        temp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                prefix="neyora_stt_",
                delete=False,
            ) as temp_file:
                temp_file.write(audio_bytes)
                temp_path = Path(temp_file.name)

            audio_duration = self._validate_audio_duration(temp_path)

            with self._lock:
                model = self._get_model()
                start_time = time.perf_counter()
                try:
                    segments, info = model.transcribe(
                        str(temp_path),
                        language=validated_language,
                        beam_size=self._beam_size,
                        vad_filter=True,
                    )
                    transcript = " ".join(
                        segment.text.strip()
                        for segment in segments
                        if segment.text and segment.text.strip()
                    ).strip()
                except STTError:
                    raise
                except Exception as exc:
                    logger.exception("Whisper transcription failed: %s", exc)
                    raise STTInferenceError(
                        "Failed to transcribe the audio recording. Please try again."
                    ) from exc

                elapsed = round(time.perf_counter() - start_time, 3)
                detected_lang = getattr(info, "language", None) or validated_language

            return TranscriptionResult(
                text=transcript,
                language=validated_language,
                detected_language=detected_lang,
                duration_seconds=elapsed,
                audio_duration_seconds=round(audio_duration, 3),
            )
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not delete temporary audio file: %s", exc)


@lru_cache
def get_stt_service() -> STTService:
    settings = get_settings()
    return STTService(
        model_size=settings.stt_model_size,
        device=settings.stt_device,
        compute_type=settings.stt_compute_type,
        download_root=settings.stt_download_root,
        beam_size=settings.stt_beam_size,
        max_file_size_bytes=settings.stt_max_file_size_bytes,
        max_duration_seconds=settings.stt_max_duration_seconds,
    )
