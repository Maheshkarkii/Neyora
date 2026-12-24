"""Pydantic schemas for saved translation history endpoints."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

LanguageCode = Literal["en", "ne"]


class HistoryItemResponse(BaseModel):
    id: int
    title: str
    source_text: str
    translated_text: str
    source_language: LanguageCode
    target_language: LanguageCode
    created_at: str


class HistoryListResponse(BaseModel):
    items: list[HistoryItemResponse]
    total: int


class RenameHistoryRequest(BaseModel):
    title: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="Updated display title for the saved translation.",
    )

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        stripped = " ".join(value.split())
        if not stripped:
            raise ValueError("Title must not be empty or whitespace only.")
        return stripped


class ClearHistoryResponse(BaseModel):
    deleted_count: int
