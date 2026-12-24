"""Request and response schemas for translation and health endpoints."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

LanguageCode = Literal["en", "ne"]
ModelDirection = Literal["en-indic", "indic-en"]


class TranslateRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Input text to translate.",
    )
    source_language: LanguageCode = Field(
        ...,
        description="Source language code ('en' for English, 'ne' for Nepali).",
    )
    target_language: LanguageCode = Field(
        ...,
        description="Target language code ('en' for English, 'ne' for Nepali).",
    )
    include_alternatives: bool = Field(
        default=False,
        description="When true for single-segment text, include distinct beam-search alternatives.",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Text must not be empty or whitespace only.")
        return stripped

    @model_validator(mode="after")
    def languages_must_differ(self) -> "TranslateRequest":
        if self.source_language == self.target_language:
            raise ValueError("source_language and target_language must be different.")
        return self


class TranslateResponse(BaseModel):
    translated_text: str
    source_language: LanguageCode
    target_language: LanguageCode
    alternatives: list[str] = Field(default_factory=list)


class ModelStatus(BaseModel):
    available: bool
    loaded: bool


class HealthResponse(BaseModel):
    status: Literal["ok"]
    device: str
    models: dict[ModelDirection, ModelStatus]
