"""Local Nepali TTS service package."""

from app.services.tts.piper_service import (
    NepaliTTSResult,
    PiperTTSService,
    TTSError,
    TTSInferenceError,
    TTSModelUnavailableError,
    TTSValidationError,
    get_tts_service,
)

__all__ = [
    "NepaliTTSResult",
    "PiperTTSService",
    "TTSError",
    "TTSInferenceError",
    "TTSModelUnavailableError",
    "TTSValidationError",
    "get_tts_service",
]
