"""Translation API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.translation import TranslateRequest, TranslateResponse
from app.services.translation import (
    ModelLoadError,
    ModelUnavailableError,
    TranslationInferenceError,
    TranslationService,
    TranslationValidationError,
    get_translation_service,
)

router = APIRouter(tags=["translation"])


@router.post("/translate", response_model=TranslateResponse)
def translate_text(
    payload: TranslateRequest,
    service: TranslationService = Depends(get_translation_service),
) -> TranslateResponse:
    try:
        translated = service.translate(
            text=payload.text,
            source_language=payload.source_language,
            target_language=payload.target_language,
        )
    except TranslationValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (ModelUnavailableError, ModelLoadError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TranslationInferenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return TranslateResponse(
        translated_text=translated,
        source_language=payload.source_language,
        target_language=payload.target_language,
    )
