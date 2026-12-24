"""Unit and API tests for SQLite translation history persistence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.main import app
from app.services.history import (
    HistoryRepository,
    build_default_title,
    get_history_repository,
)
from app.services.translation import (
    IndicTransModelLoader,
    TranslationService,
    get_translation_service,
)


def _make_mock_translation_service(tmp_path: Path, output_text: str) -> TranslationService:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    tokenizer = MagicMock(return_value={"input_ids": MagicMock(to=lambda _: None), "attention_mask": MagicMock(to=lambda _: None)})
    tokenizer.batch_decode.return_value = [output_text]
    model = MagicMock()
    model.generate.return_value = [[1, 2, 3]]
    loader.load = lambda direction: SimpleNamespace(  # type: ignore[method-assign]
        direction=direction,
        tokenizer=tokenizer,
        model=model,
        device="cpu",
    )
    preprocessor = MagicMock()
    preprocessor.preprocess.side_effect = lambda sents, **_k: sents
    preprocessor.postprocess.side_effect = lambda sents, **_k: sents
    return TranslationService(model_loader=loader, preprocessor=preprocessor)


def test_build_default_title_truncates_cleanly() -> None:
    assert build_default_title("Hello   world") == "Hello world"
    long_text = "word " * 20
    title = build_default_title(long_text)
    assert len(title) <= 48
    assert title.endswith("…")


def test_history_persists_across_repository_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "neyora_history.db"
    repo_one = HistoryRepository(db_path=db_path)
    created = repo_one.add_entry(
        source_text="Good morning",
        translated_text="शुभ प्रभात",
        source_language="en",
        target_language="ne",
    )

    # Simulate backend restart by constructing a brand-new repository instance
    repo_two = HistoryRepository(db_path=db_path)
    items, total = repo_two.list_entries()
    assert total == 1
    assert items[0].id == created.id
    assert items[0].translated_text == "शुभ प्रभात"


def test_translate_autosaves_and_history_crud_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    repo = HistoryRepository(db_path=db_path)
    translator = _make_mock_translation_service(
        tmp_path, "नमस्कार, तपाईँलाई कस्तो छ?"
    )

    app.dependency_overrides[get_history_repository] = lambda: repo
    app.dependency_overrides[get_translation_service] = lambda: translator
    try:
        client = TestClient(app)

        # Empty history initially
        empty_resp = client.get("/api/v1/history")
        assert empty_resp.status_code == 200
        assert empty_resp.json() == {"items": [], "total": 0}

        # Translate auto-saves to SQLite
        tr_resp = client.post(
            "/api/v1/translate",
            json={
                "text": "Hello, how are you?",
                "source_language": "en",
                "target_language": "ne",
            },
        )
        assert tr_resp.status_code == 200

        # List returns saved item
        list_resp = client.get("/api/v1/history?limit=10")
        assert list_resp.status_code == 200
        body = list_resp.json()
        assert body["total"] == 1
        item = body["items"][0]
        item_id = item["id"]
        assert item["source_text"] == "Hello, how are you?"
        assert item["translated_text"] == "नमस्कार, तपाईँलाई कस्तो छ?"
        assert item["source_language"] == "en"
        assert item["target_language"] == "ne"
        assert item["created_at"]

        # Get specific item
        get_resp = client.get(f"/api/v1/history/{item_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == item_id

        # Missing item -> 404
        assert client.get("/api/v1/history/99999").status_code == 404
        # Invalid id -> 422
        assert client.get("/api/v1/history/0").status_code == 422

        # Rename item
        rename_resp = client.patch(
            f"/api/v1/history/{item_id}",
            json={"title": "  Greeting   phrase  "},
        )
        assert rename_resp.status_code == 200
        assert rename_resp.json()["title"] == "Greeting phrase"

        # Blank rename rejected
        assert (
            client.patch(
                f"/api/v1/history/{item_id}",
                json={"title": "   "},
            ).status_code
            == 422
        )
        assert (
            client.patch(
                "/api/v1/history/99999",
                json={"title": "Missing"},
            ).status_code
            == 404
        )

        # Second entry for clear-all verification
        repo.add_entry("नेपाल सुन्दर छ।", "Nepal is beautiful.", "ne", "en")
        assert client.get("/api/v1/history").json()["total"] == 2

        # Delete individual entry
        assert client.delete(f"/api/v1/history/{item_id}").status_code == 204
        assert client.delete(f"/api/v1/history/{item_id}").status_code == 404
        assert client.get("/api/v1/history").json()["total"] == 1

        # Clear all history
        clear_resp = client.delete("/api/v1/history")
        assert clear_resp.status_code == 200
        assert clear_resp.json() == {"deleted_count": 1}
        assert client.get("/api/v1/history").json() == {"items": [], "total": 0}
    finally:
        app.dependency_overrides.clear()
