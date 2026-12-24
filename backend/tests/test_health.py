"""Health check endpoint tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services.translation import (
    IndicTransModelLoader,
    TranslationService,
    get_translation_service,
)


def _make_stub_service(tmp_path: Path) -> TranslationService:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
        device="cpu",
    )
    return TranslationService(model_loader=loader)


def test_root_and_api_health_do_not_load_models(tmp_path: Path) -> None:
    stub = _make_stub_service(tmp_path)
    app.dependency_overrides[get_translation_service] = lambda: stub
    try:
        client = TestClient(app)
        for path in ("/health", "/api/health"):
            response = client.get(path)
            assert response.status_code == 200
            body = response.json()
            assert body["status"] == "ok"
            assert body["device"] == "cpu"
            assert body["models"]["en-indic"]["loaded"] is False
            assert body["models"]["indic-en"]["loaded"] is False
            assert body["models"]["en-indic"]["available"] is False
            assert body["models"]["indic-en"]["available"] is False
    finally:
        app.dependency_overrides.clear()
