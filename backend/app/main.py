"""FastAPI application entrypoint for Neyora."""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.routes.history import router as history_router
from app.api.routes.transcription import router as transcription_router
from app.api.routes.translation import router as translation_router
from app.api.routes.tts import router as tts_router
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "microphone=(self)")
        return response

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Audio-Duration", "X-Audio-Sample-Rate", "Retry-After"],
    )

    # Health endpoints (neither triggers model loading)
    application.include_router(health_router)
    application.include_router(health_router, prefix="/api")

    # Versioned API endpoints
    application.include_router(translation_router, prefix="/api/v1")
    application.include_router(transcription_router, prefix="/api/v1")
    application.include_router(history_router, prefix="/api/v1")
    application.include_router(tts_router, prefix="/api/v1")

    return application


app = create_app()
