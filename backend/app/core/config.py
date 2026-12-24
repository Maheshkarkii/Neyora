"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = BACKEND_ROOT / "models" / "indictrans2"
DEFAULT_WHISPER_DIR = BACKEND_ROOT / "models" / "whisper"
DEFAULT_PIPER_DIR = BACKEND_ROOT / "models" / "tts" / "piper"
DEFAULT_DATA_DIR = BACKEND_ROOT / "data"


class Settings(BaseSettings):
    app_name: str = "Neyora API"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Translation model configuration (IndicTrans2)
    indictrans_en_indic_path: Path = DEFAULT_MODELS_DIR / "en-indic"
    indictrans_indic_en_path: Path = DEFAULT_MODELS_DIR / "indic-en"
    translation_device: str = "cpu"
    translation_num_beams: int = 5
    translation_max_length: int = 256
    translation_max_input_chars: int = 2000
    keep_both_models_loaded: bool = False

    # Speech-to-text configuration (faster-whisper)
    stt_model_size: str = "small"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_download_root: Path = DEFAULT_WHISPER_DIR
    stt_beam_size: int = 5
    stt_max_file_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    stt_max_duration_seconds: float = 120.0  # 2 minutes

    # Local conversation history (SQLite)
    history_db_path: Path = DEFAULT_DATA_DIR / "neyora_history.db"

    # Local Nepali TTS configuration (Piper ONNX)
    tts_piper_model_path: Path = DEFAULT_PIPER_DIR / "ne_NP-chitwan-medium.onnx"
    tts_piper_config_path: Path = DEFAULT_PIPER_DIR / "ne_NP-chitwan-medium.onnx.json"
    tts_max_chars: int = 1000

    # Rate limiting (per client IP, per minute)
    rate_limit_enabled: bool = True
    rate_limit_translate_per_min: int = 30
    rate_limit_transcribe_per_min: int = 15
    rate_limit_tts_per_min: int = 30

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]
        # Never allow wildcard CORS origins in production.
        if self.is_production:
            return [origin for origin in origins if origin != "*"]
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
