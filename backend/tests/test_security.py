"""Focused security, privacy, rate-limiting, and SQLite reliability tests."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.rate_limit import SlidingWindowRateLimiter, get_rate_limiter
from app.main import app
from app.services.history import HistoryRepository, get_history_repository
from app.services.translation import (
    IndicTransModelLoader,
    TranslationService,
    get_translation_service,
)


def test_security_headers_and_no_path_leak_in_health(tmp_path: Path) -> None:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    stub = TranslationService(model_loader=loader)
    app.dependency_overrides[get_translation_service] = lambda: stub
    try:
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert response.headers["permissions-policy"] == "microphone=(self)"

        body = response.json()
        assert "path" not in body["models"]["en-indic"]
        assert "path" not in body["models"]["indic-en"]
        assert str(tmp_path) not in response.text
    finally:
        app.dependency_overrides.clear()


def test_production_cors_strips_wildcard() -> None:
    prod_settings = Settings(
        app_env="production",
        cors_origins="https://neyora.example, *, http://localhost:3000",
    )
    assert prod_settings.is_production is True
    assert "*" not in prod_settings.cors_origins_list
    assert "https://neyora.example" in prod_settings.cors_origins_list


def test_sliding_window_rate_limiter_unit() -> None:
    limiter = SlidingWindowRateLimiter(enabled=True, window_seconds=60.0)
    assert limiter.check("127.0.0.1", "translate", max_requests=2) == 0
    assert limiter.check("127.0.0.1", "translate", max_requests=2) == 0
    retry_after = limiter.check("127.0.0.1", "translate", max_requests=2)
    assert retry_after >= 1
    # Different bucket or client is unaffected
    assert limiter.check("127.0.0.1", "tts", max_requests=2) == 0
    assert limiter.check("10.0.0.2", "translate", max_requests=2) == 0


def test_translate_endpoint_enforces_rate_limit(tmp_path: Path, monkeypatch) -> None:
    limiter = get_rate_limiter()
    limiter.reset()

    monkeypatch.setattr(
        "app.api.routes.translation.get_settings",
        lambda: Settings(rate_limit_enabled=True, rate_limit_translate_per_min=2),
    )

    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    tokenizer = MagicMock(
        return_value={
            "input_ids": MagicMock(to=lambda _: None),
            "attention_mask": MagicMock(to=lambda _: None),
        }
    )
    tokenizer.batch_decode.return_value = ["नमस्कार"]
    model = MagicMock()
    model.generate.return_value = [[1, 2]]
    loader.load = lambda direction: SimpleNamespace(  # type: ignore[method-assign]
        direction=direction,
        tokenizer=tokenizer,
        model=model,
        device="cpu",
    )
    pp = MagicMock()
    pp.preprocess.side_effect = lambda sents, **_k: sents
    pp.postprocess.side_effect = lambda sents, **_k: sents
    service = TranslationService(model_loader=loader, preprocessor=pp)
    repo = HistoryRepository(db_path=tmp_path / "rl_history.db")

    app.dependency_overrides[get_translation_service] = lambda: service
    app.dependency_overrides[get_history_repository] = lambda: repo
    try:
        client = TestClient(app)
        payload = {"text": "Hello", "source_language": "en", "target_language": "ne"}
        assert client.post("/api/v1/translate", json=payload).status_code == 200
        assert client.post("/api/v1/translate", json=payload).status_code == 200
        resp_429 = client.post("/api/v1/translate", json=payload)
        assert resp_429.status_code == 429
        assert int(resp_429.headers["retry-after"]) >= 1
    finally:
        app.dependency_overrides.clear()
        limiter.reset()


def test_sqlite_closes_handles_cleanly_on_windows() -> None:
    # Previously raised PermissionError [WinError 32] on Windows exit.
    with tempfile.TemporaryDirectory() as td:
        repo = HistoryRepository(Path(td) / "clean.db")
        item = repo.add_entry("Hello", "नमस्कार", "en", "ne")
        assert repo.get_entry(item.id) is not None
        assert repo.delete_entry(item.id) is True


def test_sqlite_handles_concurrent_writes_safely(tmp_path: Path) -> None:
    repo = HistoryRepository(tmp_path / "concurrent.db")
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for idx in range(5):
                repo.add_entry(
                    f"Message {worker_id}-{idx}",
                    f"सन्देश {worker_id}-{idx}",
                    "en",
                    "ne",
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    _, total = repo.list_entries(limit=50)
    assert total == 20
