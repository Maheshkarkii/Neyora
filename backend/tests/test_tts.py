"""Unit and API tests for the local Nepali Piper TTS endpoint (mocked voice)."""

from __future__ import annotations

import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.tts import (
    PiperTTSService,
    TTSInferenceError,
    TTSModelUnavailableError,
    TTSValidationError,
    get_tts_service,
)


class _FakePiperVoice:
    def synthesize_wav(self, _text: str, wav_file: wave.Wave_write) -> None:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 11025)  # 0.5s silence


def _make_mock_tts_service(tmp_path: Path, max_chars: int = 1000) -> PiperTTSService:
    model_path = tmp_path / "voice.onnx"
    config_path = tmp_path / "voice.onnx.json"
    model_path.write_bytes(b"stub")
    config_path.write_bytes(b"{}")
    service = PiperTTSService(
        model_path=model_path,
        config_path=config_path,
        max_chars=max_chars,
    )
    service._voice = _FakePiperVoice()
    return service


def test_api_tts_nepali_returns_wav(tmp_path: Path) -> None:
    service = _make_mock_tts_service(tmp_path)
    app.dependency_overrides[get_tts_service] = lambda: service
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/tts",
            json={"text": "नमस्कार, नेपाल एक सुन्दर देश हो।", "language": "ne"},
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.content.startswith(b"RIFF")
        assert float(response.headers["x-audio-duration"]) == pytest.approx(0.5, abs=0.05)
        assert response.headers["x-audio-sample-rate"] == "22050"
    finally:
        app.dependency_overrides.clear()


def test_api_tts_validation_rejects_empty_and_english(tmp_path: Path) -> None:
    service = _make_mock_tts_service(tmp_path)
    app.dependency_overrides[get_tts_service] = lambda: service
    try:
        client = TestClient(app)
        assert (
            client.post("/api/v1/tts", json={"text": "   ", "language": "ne"}).status_code
            == 422
        )
        assert (
            client.post("/api/v1/tts", json={"text": "Hello", "language": "en"}).status_code
            == 422
        )
    finally:
        app.dependency_overrides.clear()


def test_service_rejects_overlength_text(tmp_path: Path) -> None:
    service = _make_mock_tts_service(tmp_path, max_chars=10)
    with pytest.raises(TTSValidationError):
        service.synthesize("नमस्कार साथीहरू आरामै हुनुहुन्छ?", language="ne")


def test_api_tts_returns_503_when_model_missing(tmp_path: Path) -> None:
    service = PiperTTSService(
        model_path=tmp_path / "missing.onnx",
        config_path=tmp_path / "missing.onnx.json",
    )
    app.dependency_overrides[get_tts_service] = lambda: service
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/tts",
            json={"text": "नमस्कार", "language": "ne"},
        )
        assert response.status_code == 503
        assert "not available" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_api_tts_sanitizes_inference_errors(tmp_path: Path) -> None:
    service = _make_mock_tts_service(tmp_path)
    fake = MagicMock()
    fake.synthesize_wav.side_effect = RuntimeError("internal C:/secret/path boom")
    service._voice = fake

    app.dependency_overrides[get_tts_service] = lambda: service
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/tts",
            json={"text": "नमस्कार", "language": "ne"},
        )
        assert response.status_code == 500
        assert "secret" not in response.json()["detail"]
        assert "C:/" not in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()
