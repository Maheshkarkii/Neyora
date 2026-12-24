"""Local Nepali text-to-speech API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.core.config import get_settings
from app.core.rate_limit import make_rate_limit_dependency
from app.schemas.tts import TTSRequest
from app.services.tts import (
    PiperTTSService,
    TTSInferenceError,
    TTSModelUnavailableError,
    TTSValidationError,
    get_tts_service,
)

router = APIRouter(tags=["tts"])

_tts_rate_limit = make_rate_limit_dependency(
    bucket="tts",
    limit_getter=lambda: get_settings().rate_limit_tts_per_min,
    enabled_getter=lambda: get_settings().rate_limit_enabled,
)


@router.post(
    "/tts",
    responses={200: {"content": {"audio/wav": {}}}},
    dependencies=[Depends(_tts_rate_limit)],
)
def synthesize_nepali_speech(
    payload: TTSRequest,
    service: PiperTTSService = Depends(get_tts_service),
) -> Response:
    try:
        result = service.synthesize(text=payload.text, language=payload.language)
    except TTSValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except TTSModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TTSInferenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return Response(
        content=result.wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Audio-Duration": str(result.duration_seconds),
            "X-Audio-Sample-Rate": str(result.sample_rate),
            "Cache-Control": "no-store",
        },
    )
