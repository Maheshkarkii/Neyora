"""Speech-to-text transcription API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.config import get_settings
from app.core.rate_limit import make_rate_limit_dependency
from app.schemas.transcription import TranscriptionResponse
from app.services.transcription import (
    AudioValidationError,
    STTInferenceError,
    STTModelLoadError,
    STTService,
    get_stt_service,
)

router = APIRouter(tags=["transcription"])

_transcribe_rate_limit = make_rate_limit_dependency(
    bucket="transcribe",
    limit_getter=lambda: get_settings().rate_limit_transcribe_per_min,
    enabled_getter=lambda: get_settings().rate_limit_enabled,
)


@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    dependencies=[Depends(_transcribe_rate_limit)],
)
async def transcribe_audio(
    audio: UploadFile = File(..., description="Audio recording file (WebM, OGG, WAV, MP3, M4A, MP4, FLAC)."),
    language: str = Form(..., description="Selected source language ('en' or 'ne')."),
    service: STTService = Depends(get_stt_service),
) -> TranscriptionResponse:
    max_bytes = service.max_file_size_bytes
    try:
        # Read at most max_bytes + 1 to enforce size limit before saving to disk.
        audio_bytes = await audio.read(max_bytes + 1)
    finally:
        await audio.close()

    try:
        result = service.transcribe_bytes(
            audio_bytes=audio_bytes,
            language=language,
            filename=audio.filename,
            content_type=audio.content_type,
        )
    except AudioValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc
    except STTModelLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except STTInferenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return TranscriptionResponse(
        text=result.text,
        language=result.language,  # type: ignore[arg-type]
        detected_language=result.detected_language,
        duration_seconds=result.duration_seconds,
        audio_duration_seconds=result.audio_duration_seconds,
    )
