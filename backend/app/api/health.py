"""Health check endpoint."""

from fastapi import APIRouter, Depends

from app.schemas.translation import HealthResponse
from app.services.translation import TranslationService, get_translation_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    service: TranslationService = Depends(get_translation_service),
) -> HealthResponse:
    health = service.get_health_status()
    return HealthResponse(
        status="ok",
        device=health["device"],
        models=health["models"],
    )
