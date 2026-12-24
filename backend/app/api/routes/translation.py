"""Translation API endpoints."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import get_settings
from app.core.rate_limit import make_rate_limit_dependency
from app.schemas.translation import TranslateRequest, TranslateResponse
from app.services.history import HistoryRepository, get_history_repository
from app.services.translation import (
    ModelLoadError,
    ModelUnavailableError,
    TranslationInferenceError,
    TranslationService,
    TranslationValidationError,
    get_translation_service,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["translation"])

_translate_rate_limit = make_rate_limit_dependency(
    bucket="translate",
    limit_getter=lambda: get_settings().rate_limit_translate_per_min,
    enabled_getter=lambda: get_settings().rate_limit_enabled,
)


@router.post(
    "/translate",
    response_model=TranslateResponse,
    dependencies=[Depends(_translate_rate_limit)],
)
def translate_text(
    payload: TranslateRequest,
    service: TranslationService = Depends(get_translation_service),
    history: HistoryRepository = Depends(get_history_repository),
) -> TranslateResponse:
    try:
        translated, alternatives = service.translate_with_alternatives(
            text=payload.text,
            source_language=payload.source_language,
            target_language=payload.target_language,
            include_alternatives=payload.include_alternatives,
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
        logger.exception("Translation inference error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Translation failed unexpectedly. Please try again.",
        ) from exc

    # Automatically persist successful translation pairs (no audio stored).
    try:
        history.add_entry(
            source_text=payload.text,
            translated_text=translated,
            source_language=payload.source_language,
            target_language=payload.target_language,
        )
    except Exception as exc:
        logger.warning("Failed to persist translation to history: %s", exc)

    return TranslateResponse(
        translated_text=translated,
        source_language=payload.source_language,
        target_language=payload.target_language,
        alternatives=alternatives,
    )
