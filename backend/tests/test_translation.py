"""Unit and API tests for the IndicTrans2 translation layer (mocked inference)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.history import HistoryRepository, get_history_repository
from app.services.translation import (
    IndicTransModelLoader,
    ModelUnavailableError,
    TranslationInferenceError,
    TranslationService,
    TranslationValidationError,
    get_translation_service,
)
from app.services.translation.model_loader import (
    REQUIRED_FILES_BY_DIRECTION,
    find_missing_model_files,
)
from app.services.translation.preprocessing import (
    build_translation_batches,
    get_flores_tag,
    normalize_input_text,
    reassemble_paragraphs,
    resolve_direction,
    split_text_segments,
)


def _populate_dummy_checkpoint(model_dir: Path, direction: str) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_FILES_BY_DIRECTION[direction]:
        (model_dir / filename).write_bytes(b"stub")


class _FakeTensor:
    def to(self, _device: str) -> "_FakeTensor":
        return self


class _FakePreprocessor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def preprocess(
        self, sentences: list[str], source_language: str, target_language: str
    ) -> list[str]:
        self.calls.append((f"{source_language}->{target_language}", sentences))
        return [
            f"{get_flores_tag(source_language)} {get_flores_tag(target_language)} {s}"
            for s in sentences
        ]

    def postprocess(self, decoded_sentences: list[str], target_language: str) -> list[str]:
        self.calls.append((f"post:{target_language}", decoded_sentences))
        return [s.strip() for s in decoded_sentences]


def _make_mock_bundle(direction: str, outputs: list[str]):
    tokenizer = MagicMock(
        return_value={
            "input_ids": _FakeTensor(),
            "attention_mask": _FakeTensor(),
        }
    )
    tokenizer.batch_decode.return_value = outputs
    model = MagicMock()
    model.generate.return_value = [[1, 2, 3]]
    return SimpleNamespace(
        direction=direction,
        tokenizer=tokenizer,
        model=model,
        device="cpu",
    )


def test_language_direction_and_tags() -> None:
    assert resolve_direction("en", "ne") == "en-indic"
    assert resolve_direction("ne", "en") == "indic-en"
    assert get_flores_tag("en") == "eng_Latn"
    assert get_flores_tag("ne") == "npi_Deva"

    with pytest.raises(ValueError):
        resolve_direction("en", "en")
    with pytest.raises(ValueError):
        resolve_direction("fr", "ne")
    with pytest.raises(ValueError):
        resolve_direction("en", "hi")


def test_split_text_segments_preserves_unicode() -> None:
    segments = split_text_segments("  नमस्ते साथी  \n\n  कस्तो छ? \n")
    assert segments == ["नमस्ते साथी", "कस्तो छ?"]


def test_long_paragraph_chunking_and_reassembly() -> None:
    long_line = (
        "Nepal is a landlocked country in the Himalayas. "
        "Mount Everest is the highest peak in the world. "
        "Pokhara is famous for Phewa Lake and mountain views. "
        "Lumbini is the birthplace of Lord Buddha. "
        "Chitwan National Park protects Bengal tigers and one-horned rhinos. "
        "Kathmandu has ancient temples and rich cultural heritage."
    )
    chunks, counts = build_translation_batches(f"{long_line}\n\nSecond paragraph.", max_chunk_chars=150)
    assert len(counts) == 2
    assert counts[0] >= 2
    assert counts[1] == 1
    assert reassemble_paragraphs(chunks, counts) == f"{long_line}\nSecond paragraph."


def test_normalize_input_text_handles_nbsp_and_crlf() -> None:
    assert normalize_input_text("  म\u00a0राम्रो\u00a0छु।\r\n") == "म राम्रो छु।"


def test_model_path_validation_reports_missing_files(tmp_path: Path) -> None:
    en_dir = tmp_path / "en-indic"
    ne_dir = tmp_path / "indic-en"
    loader = IndicTransModelLoader(en_indic_path=en_dir, indic_en_path=ne_dir)

    missing = find_missing_model_files("en-indic", en_dir)
    assert "model.safetensors" in missing
    assert "special_tokens_map.json" in missing

    with pytest.raises(ModelUnavailableError):
        loader.validate_model_path("en-indic")

    _populate_dummy_checkpoint(en_dir, "en-indic")
    assert loader.validate_model_path("en-indic") == en_dir
    assert loader.get_status()["en-indic"]["available"] is True
    assert loader.get_status()["en-indic"]["loaded"] is False
    assert loader.get_status()["indic-en"]["available"] is False


def test_service_translates_both_directions_with_mocks(tmp_path: Path) -> None:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    bundles = {
        "en-indic": _make_mock_bundle("en-indic", ["नमस्कार, तपाईंलाई कस्तो छ?"]),
        "indic-en": _make_mock_bundle("indic-en", ["Hello, how are you?"]),
    }
    loader.load = lambda direction: bundles[direction]  # type: ignore[method-assign]

    preprocessor = _FakePreprocessor()
    service = TranslationService(model_loader=loader, preprocessor=preprocessor)

    en_to_ne = service.translate("Hello, how are you?", "en", "ne")
    assert en_to_ne == "नमस्कार, तपाईंलाई कस्तो छ?"

    ne_to_en = service.translate("नमस्कार, तपाईंलाई कस्तो छ?", "ne", "en")
    assert ne_to_en == "Hello, how are you?"


def test_service_rejects_empty_and_invalid_input(tmp_path: Path) -> None:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    service = TranslationService(model_loader=loader, max_input_chars=20)

    with pytest.raises(TranslationValidationError):
        service.translate("   ", "en", "ne")

    with pytest.raises(TranslationValidationError):
        service.translate("a" * 25, "en", "ne")

    with pytest.raises(TranslationValidationError):
        service.translate("Hello", "en", "en")


def test_api_translate_validation_and_success(tmp_path: Path) -> None:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    loader.load = lambda direction: _make_mock_bundle(  # type: ignore[method-assign]
        direction,
        ["नमस्कार, तपाईंलाई कस्तो छ?"]
        if direction == "en-indic"
        else ["Nepal is a beautiful country."],
    )
    service = TranslationService(
        model_loader=loader,
        preprocessor=_FakePreprocessor(),
    )

    app.dependency_overrides[get_translation_service] = lambda: service
    app.dependency_overrides[get_history_repository] = lambda: HistoryRepository(
        db_path=tmp_path / "test_history.db"
    )
    try:
        client = TestClient(app)

        # English -> Nepali
        resp_en_ne = client.post(
            "/api/v1/translate",
            json={
                "text": "Hello, how are you?",
                "source_language": "en",
                "target_language": "ne",
            },
        )
        assert resp_en_ne.status_code == 200
        assert resp_en_ne.json() == {
            "translated_text": "नमस्कार, तपाईंलाई कस्तो छ?",
            "source_language": "en",
            "target_language": "ne",
            "alternatives": [],
        }

        # Nepali -> English
        resp_ne_en = client.post(
            "/api/v1/translate",
            json={
                "text": "नेपाल एक सुन्दर देश हो।",
                "source_language": "ne",
                "target_language": "en",
            },
        )
        assert resp_ne_en.status_code == 200
        assert resp_ne_en.json()["translated_text"] == "Nepal is a beautiful country."

        # Empty / whitespace text rejected
        resp_empty = client.post(
            "/api/v1/translate",
            json={
                "text": "   ",
                "source_language": "en",
                "target_language": "ne",
            },
        )
        assert resp_empty.status_code == 422

        # Identical languages rejected
        resp_same = client.post(
            "/api/v1/translate",
            json={
                "text": "Hello",
                "source_language": "en",
                "target_language": "en",
            },
        )
        assert resp_same.status_code == 422

        # Unsupported language rejected
        resp_unsupported = client.post(
            "/api/v1/translate",
            json={
                "text": "Hello",
                "source_language": "en",
                "target_language": "hi",
            },
        )
        assert resp_unsupported.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_api_returns_503_when_model_missing(tmp_path: Path) -> None:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "missing-en-indic",
        indic_en_path=tmp_path / "missing-indic-en",
    )
    service = TranslationService(
        model_loader=loader,
        preprocessor=_FakePreprocessor(),
    )
    app.dependency_overrides[get_translation_service] = lambda: service
    app.dependency_overrides[get_history_repository] = lambda: HistoryRepository(
        db_path=tmp_path / "test_history.db"
    )
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/translate",
            json={
                "text": "Hello",
                "source_language": "en",
                "target_language": "ne",
            },
        )
        assert response.status_code == 503
        detail = response.json()["detail"]
        assert "unavailable" in detail.lower()
        assert str(tmp_path) not in detail
    finally:
        app.dependency_overrides.clear()


def test_api_returns_500_on_inference_error(tmp_path: Path) -> None:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    service = TranslationService(model_loader=loader)
    service.translate_with_alternatives = MagicMock(  # type: ignore[method-assign]
        side_effect=TranslationInferenceError("boom")
    )
    app.dependency_overrides[get_translation_service] = lambda: service
    app.dependency_overrides[get_history_repository] = lambda: HistoryRepository(
        db_path=tmp_path / "test_history.db"
    )
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/translate",
            json={
                "text": "Hello",
                "source_language": "en",
                "target_language": "ne",
            },
        )
        assert response.status_code == 500
        assert "boom" not in response.json()["detail"]
        assert "failed unexpectedly" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_service_returns_deduplicated_alternatives_for_single_segment(tmp_path: Path) -> None:
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )
    loader.load = lambda direction: _make_mock_bundle(  # type: ignore[method-assign]
        direction,
        [
            "बाहिर निकै चिसो छ।",
            "बाहिर निकै चिसो छ।",
            "बाहिर धेरै चिसो छ।",
        ],
    )
    service = TranslationService(
        model_loader=loader,
        preprocessor=_FakePreprocessor(),
    )
    primary, alternatives = service.translate_with_alternatives(
        "It is very cold outside.",
        "en",
        "ne",
        include_alternatives=True,
    )
    assert primary == "बाहिर निकै चिसो छ।"
    assert alternatives == ["बाहिर धेरै चिसो छ।"]

    # Multi-paragraph inputs skip alternatives cleanly.
    _, multi_alts = service.translate_with_alternatives(
        "First line.\nSecond line.",
        "en",
        "ne",
        include_alternatives=True,
    )
    assert multi_alts == []


def test_pure_python_processor_resets_stale_placeholders_and_avoids_prefix_collision() -> None:
    from app.services.translation.preprocessing import PurePythonIndicProcessor

    processor = PurePythonIndicProcessor(inference=True)
    # First batch puts placeholder state into queue, simulating a crash before postprocess.
    processor.preprocess_batch(
        ["Email old@example.com for details."],
        src_lang="eng_Latn",
        tgt_lang="npi_Deva",
    )

    # Next batch must discard stale state so old@example.com never leaks into it.
    processor.preprocess_batch(
        ["Email new@example.com for details."],
        src_lang="eng_Latn",
        tgt_lang="npi_Deva",
    )
    restored = processor.postprocess_batch(["<ID1> लाई इमेल गर्नुहोस्।"], lang="npi_Deva")
    assert restored == ["new@example.com लाई इमेल गर्नुहोस्।"]

    # 10+ entities must replace longer keys first (e.g. "आईडी 10" before "आईडी 1").
    import re

    many_emails = " ".join(f"user{i}@example.com" for i in range(1, 12))
    processor.preprocess_batch([many_emails], src_lang="eng_Latn", tgt_lang="npi_Deva")
    multi_restored = processor.postprocess_batch(
        ["आईडी 1 र आईडी 10 र आईडी 11"],
        lang="npi_Deva",
    )
    matched = re.findall(r"user\d+@example\.com", multi_restored[0])
    assert len(matched) == 3
    assert len(set(matched)) == 3
    assert "example.com0" not in multi_restored[0]
    assert "example.com1" not in multi_restored[0]


def test_stage17_preprocessing_protects_numbers_times_urls_emails_and_mixed_input() -> None:
    from app.services.translation.preprocessing import PurePythonIndicProcessor

    pp = PurePythonIndicProcessor(inference=True)

    # NE -> EN: DevanagariNormalizer must not corrupt '3:00', 'f:10', 'u:20' into '\1ः'.
    ne_mixed = "आज मेरो meeting काठमाडौंमा 3:00 PM मा छ र कोड f:10 वा u:20।"
    pre_ne = pp.preprocess_batch([ne_mixed], src_lang="npi_Deva", tgt_lang="eng_Latn")[0]
    assert "\\1" not in pre_ne
    assert "ः" not in pre_ne
    assert "meeting" in pre_ne
    assert "काठमाडौंमा" in pre_ne
    assert "< ID1 >" in pre_ne
    restored_ne = pp.postprocess_batch(
        ["Today my meeting is in Kathmandu at <ID1> PM and code f:10 or u:20."],
        lang="eng_Latn",
    )[0]
    assert "3:00" in restored_ne

    # NE -> EN: Devanagari comma-grouped number + date must stay atomic (not split as 8,<ID1>).
    ne_num = "सगरमाथाको उचाइ ८,८४८.८६ मिटर र मिति २०८३/०९/११ हो।"
    pre_ne_num = pp.preprocess_batch([ne_num], src_lang="npi_Deva", tgt_lang="eng_Latn")[0]
    assert "8 ," not in pre_ne_num
    assert "8," not in pre_ne_num
    restored_ne_num = pp.postprocess_batch(
        ["The height of Everest is <ID2> meters and the date is <ID1>."],
        lang="eng_Latn",
    )[0]
    assert "8,848.86" in restored_ne_num
    assert "2083/09/11" in restored_ne_num

    # EN -> NE: comma-grouped Western & South Asian numbers, short time, decimals, URL, IP URL, email.
    en_complex = (
        "At 5:00 PM, Rs. 1,25,000.50 or $1,234,567.89 (49.99) via "
        "https://example.com/a?x=1&y=2, http://192.168.1.1/api, or dev+test@neyora.ai."
    )
    pp.preprocess_batch([en_complex], src_lang="eng_Latn", tgt_lang="npi_Deva")
    values = set(next(iter(pp._placeholder_maps.queue)).values())
    pp.reset_state()
    for expected in (
        "5:00",
        "1,25,000.50",
        "1,234,567.89",
        "49.99",
        "https://example.com/a?x=1&y=2",
        "http://192.168.1.1/api",
        "dev+test@neyora.ai",
    ):
        assert expected in values, f"Missing protected token: {expected} in {values}"

    # Pure decimals must never be split out of comma-grouped numbers.
    assert "848.86" not in values
    assert "567.89" not in values

    # Unicode punctuation & named entities remain intact without accidental placeholder substitution.
    en_entities = "“Laxmi Prasad Devkota” wrote Muna Madan—in Kathmandu, Nepal!"
    pre_ent = pp.preprocess_batch([en_entities], src_lang="eng_Latn", tgt_lang="npi_Deva")[0]
    assert "< ID" not in pre_ent
    assert "Laxmi Prasad Devkota" in pre_ent
    assert "Kathmandu" in pre_ent
    pp.reset_state()


def test_stage17_failed_inference_resets_preprocessor_state(tmp_path: Path) -> None:
    from app.services.translation.preprocessing import IndicTextPreprocessor

    preprocessor = IndicTextPreprocessor()
    loader = IndicTransModelLoader(
        en_indic_path=tmp_path / "en-indic",
        indic_en_path=tmp_path / "indic-en",
    )

    failing_bundle = _make_mock_bundle("en-indic", ["unused"])
    failing_bundle.model.generate.side_effect = RuntimeError("mock generate failure")
    loader.load = lambda _d: failing_bundle  # type: ignore[method-assign]

    service = TranslationService(model_loader=loader, preprocessor=preprocessor)
    with pytest.raises(TranslationInferenceError):
        service.translate("Email leak@example.com now.", "en", "ne")

    # Next successful translation must not inherit placeholder state from the failed run.
    ok_bundle = _make_mock_bundle("en-indic", ["<ID1> मा इमेल गर्नुहोस्।"])
    loader.load = lambda _d: ok_bundle  # type: ignore[method-assign]
    result = service.translate("Email clean@example.com now.", "en", "ne")
    assert "clean@example.com" in result
    assert "leak@example.com" not in result
