"""Speech-to-text service package."""

from app.services.transcription.stt_service import (
    AudioValidationError,
    STTError,
    STTInferenceError,
    STTModelLoadError,
    STTService,
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_AUDIO_MIME_TYPES,
    SUPPORTED_STT_LANGUAGES,
    TranscriptionResult,
    get_stt_service,
)

__all__ = [
    "AudioValidationError",
    "STTError",
    "STTInferenceError",
    "STTModelLoadError",
    "STTService",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "SUPPORTED_AUDIO_MIME_TYPES",
    "SUPPORTED_STT_LANGUAGES",
    "TranscriptionResult",
    "get_stt_service",
]
