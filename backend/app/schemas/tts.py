"""Pydantic schemas for local Nepali TTS endpoints."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TTSRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Nepali text to synthesize into WAV audio.",
    )
    language: Literal["ne"] = Field(
        default="ne",
        description="Target speech language ('ne' for local Nepali Piper TTS).",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Text must not be empty or whitespace only.")
        return stripped
