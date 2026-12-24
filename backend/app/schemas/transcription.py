"""Pydantic schemas for speech-to-text transcription endpoints."""

from typing import Literal

from pydantic import BaseModel, Field

SupportedLanguage = Literal["en", "ne"]


class TranscriptionResponse(BaseModel):
    text: str = Field(..., description="Transcribed text.")
    language: SupportedLanguage = Field(..., description="Requested source language.")
    detected_language: str = Field(
        ...,
        description="Language reported by the Whisper model.",
    )
    duration_seconds: float = Field(
        ...,
        ge=0.0,
        description="Time spent running transcription in seconds.",
    )
    audio_duration_seconds: float = Field(
        ...,
        ge=0.0,
        description="Validated duration of the uploaded audio clip in seconds.",
    )
