"""Unit and API tests for the faster-whisper speech-to-text layer (mocked model)."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.transcription import (
    AudioValidationError,
    STTInferenceError,
    STTModelLoadError,
    STTService,
    get_stt_service,
)
from app.services.transcription.stt_service import (
    normalize_content_type,
    resolve_audio_suffix,
)


def _make_wav_bytes(duration_seconds: float = 0.5, sample_rate: int = 16000) -> bytes:
    """Create a valid minimal PCM WAV buffer without external dependencies."""
    num_frames = int(duration_seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * num_frames)
    return buffer.getvalue()


def _make_mock_service(
    transcript: str = "Hello, how are you?",
    detected_language: str = "en",
    max_file_size_bytes: int = 10 * 1024 * 1024,
    max_duration_seconds: float = 120.0,
) -> tuple[STTService, MagicMock]:
    service = STTService(
        model_size="small",
        device="cpu",
        compute_type="int8",
        max_file_size_bytes=max_file_size_bytes,
        max_duration_seconds=max_duration_seconds,
    )
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (
        [SimpleNamespace(text=transcript)],
        SimpleNamespace(language=detected_language),
    )
    service._model = mock_model
    return service, mock_model


def test_mime_normalization_handles_mediarecorder_codecs() -> None:
    assert normalize_content_type("audio/webm;codecs=opus") == "audio/webm"
    assert normalize_content_type("Audio/OGG; codecs=opus") == "audio/ogg"
    assert resolve_audio_suffix("recording.webm", "audio/webm;codecs=opus") == ".webm"
    assert resolve_audio_suffix(None, "audio/mp4") == ".mp4"

    with pytest.raises(AudioValidationError):
        resolve_audio_suffix("notes.txt", "text/plain")


def test_api_transcribe_english_valid() -> None:
    service, mock_model = _make_mock_service(
        transcript="Good morning, how are you?",
        detected_language="en",
    )
    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        wav_bytes = _make_wav_bytes(duration_seconds=0.5)
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("recording.wav", wav_bytes, "audio/wav")},
            data={"language": "en"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "Good morning, how are you?"
        assert body["language"] == "en"
        assert body["detected_language"] == "en"
        assert body["duration_seconds"] >= 0
        assert body["audio_duration_seconds"] == pytest.approx(0.5, abs=0.05)
        mock_model.transcribe.assert_called_once()
        # Ensure requested language was passed through
        assert mock_model.transcribe.call_args.kwargs["language"] == "en"
    finally:
        app.dependency_overrides.clear()


def test_api_transcribe_nepali_valid() -> None:
    service, mock_model = _make_mock_service(
        transcript="नमस्कार, तपाईँलाई कस्तो छ?",
        detected_language="ne",
    )
    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        wav_bytes = _make_wav_bytes(duration_seconds=0.6)
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("speech.wav", wav_bytes, "audio/wav")},
            data={"language": "ne"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "नमस्कार, तपाईँलाई कस्तो छ?"
        assert body["language"] == "ne"
        assert body["detected_language"] == "ne"
        assert mock_model.transcribe.call_args.kwargs["language"] == "ne"
    finally:
        app.dependency_overrides.clear()


def test_api_transcribe_rejects_empty_audio() -> None:
    service, _ = _make_mock_service()
    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("empty.webm", b"", "audio/webm")},
            data={"language": "en"},
        )
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_api_transcribe_rejects_unsupported_format() -> None:
    service, _ = _make_mock_service()
    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("notes.txt", b"not audio", "text/plain")},
            data={"language": "en"},
        )
        assert response.status_code == 415
        assert "unsupported" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_api_transcribe_rejects_oversized_audio() -> None:
    service, _ = _make_mock_service(max_file_size_bytes=1024)
    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("huge.wav", b"x" * 2048, "audio/wav")},
            data={"language": "en"},
        )
        assert response.status_code == 413
        assert "size" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_api_transcribe_rejects_invalid_language() -> None:
    service, _ = _make_mock_service()
    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        wav_bytes = _make_wav_bytes(duration_seconds=0.3)
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("speech.wav", wav_bytes, "audio/wav")},
            data={"language": "fr"},
        )
        assert response.status_code == 422
        assert "unsupported language" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_api_transcribe_handles_corrupted_audio_and_cleans_temp_file() -> None:
    service, _ = _make_mock_service()
    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("bad.webm", b"not-a-real-webm", "audio/webm")},
            data={"language": "en"},
        )
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "corrupted" in detail.lower() or "invalid" in detail.lower()
        # Never expose local temp file paths
        assert "neyora_stt_" not in detail
        assert "C:\\" not in detail
    finally:
        app.dependency_overrides.clear()


def test_api_transcribe_handles_model_load_and_inference_failures() -> None:
    service, mock_model = _make_mock_service()
    mock_model.transcribe.side_effect = RuntimeError("internal C:/secret/path boom")

    app.dependency_overrides[get_stt_service] = lambda: service
    try:
        client = TestClient(app)
        wav_bytes = _make_wav_bytes(duration_seconds=0.3)

        resp_500 = client.post(
            "/api/v1/transcribe",
            files={"audio": ("speech.wav", wav_bytes, "audio/wav")},
            data={"language": "en"},
        )
        assert resp_500.status_code == 500
        # Ensure internal exception / paths are sanitized
        assert "secret" not in resp_500.json()["detail"]
        assert "C:/" not in resp_500.json()["detail"]

        # Simulate model load failure
        failing_service = STTService()
        failing_service._get_model = MagicMock(  # type: ignore[method-assign]
            side_effect=STTModelLoadError(
                "Speech-to-text model could not be loaded on the server."
            )
        )
        app.dependency_overrides[get_stt_service] = lambda: failing_service
        resp_503 = client.post(
            "/api/v1/transcribe",
            files={"audio": ("speech.wav", wav_bytes, "audio/wav")},
            data={"language": "en"},
        )
        assert resp_503.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_service_rejects_audio_exceeding_max_duration() -> None:
    service, _ = _make_mock_service(max_duration_seconds=0.4)
    wav_bytes = _make_wav_bytes(duration_seconds=1.0)
    with pytest.raises(AudioValidationError) as exc_info:
        service.transcribe_bytes(
            audio_bytes=wav_bytes,
            language="en",
            filename="long.wav",
            content_type="audio/wav",
        )
    assert "duration" in str(exc_info.value).lower()


def test_temp_file_deleted_after_failure() -> None:
    service, mock_model = _make_mock_service()
    captured_paths: list[Path] = []

    def fail_and_capture(path: str, **_kwargs):
        captured_paths.append(Path(path))
        raise RuntimeError("boom")

    mock_model.transcribe.side_effect = fail_and_capture
    wav_bytes = _make_wav_bytes(duration_seconds=0.3)

    with pytest.raises(STTInferenceError):
        service.transcribe_bytes(
            audio_bytes=wav_bytes,
            language="en",
            filename="speech.wav",
            content_type="audio/wav",
        )

    assert len(captured_paths) == 1
    assert not captured_paths[0].exists()
