"""FastAPI application entrypoint for Neyora."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.routes.transcription import router as transcription_router
from app.api.routes.translation import router as translation_router
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Health endpoints (neither triggers model loading)
    application.include_router(health_router)
    application.include_router(health_router, prefix="/api")

    # Versioned API endpoints
    application.include_router(translation_router, prefix="/api/v1")
    application.include_router(transcription_router, prefix="/api/v1")

    return application


app = create_app()
