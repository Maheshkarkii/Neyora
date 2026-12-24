"""Saved translation history API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status

from app.schemas.history import (
    ClearHistoryResponse,
    HistoryItemResponse,
    HistoryListResponse,
    RenameHistoryRequest,
)
from app.services.history import HistoryItem, HistoryRepository, get_history_repository

router = APIRouter(prefix="/history", tags=["history"])


def _to_response(item: HistoryItem) -> HistoryItemResponse:
    return HistoryItemResponse(
        id=item.id,
        title=item.title,
        source_text=item.source_text,
        translated_text=item.translated_text,
        source_language=item.source_language,  # type: ignore[arg-type]
        target_language=item.target_language,  # type: ignore[arg-type]
        created_at=item.created_at,
    )


@router.get("", response_model=HistoryListResponse)
def list_history(
    limit: int = Query(default=50, ge=1, le=200, description="Maximum items to return."),
    repo: HistoryRepository = Depends(get_history_repository),
) -> HistoryListResponse:
    items, total = repo.list_entries(limit=limit)
    return HistoryListResponse(
        items=[_to_response(item) for item in items],
        total=total,
    )


@router.get("/{item_id}", response_model=HistoryItemResponse)
def get_history_item(
    item_id: int = Path(..., ge=1),
    repo: HistoryRepository = Depends(get_history_repository),
) -> HistoryItemResponse:
    item = repo.get_entry(item_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="History item not found.",
        )
    return _to_response(item)


@router.patch("/{item_id}", response_model=HistoryItemResponse)
def rename_history_item(
    payload: RenameHistoryRequest,
    item_id: int = Path(..., ge=1),
    repo: HistoryRepository = Depends(get_history_repository),
) -> HistoryItemResponse:
    updated = repo.rename_entry(item_id, payload.title)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="History item not found.",
        )
    return _to_response(updated)


@router.delete("/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_history_item(
    item_id: int = Path(..., ge=1),
    repo: HistoryRepository = Depends(get_history_repository),
) -> Response:
    deleted = repo.delete_entry(item_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="History item not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("", response_model=ClearHistoryResponse)
def clear_history(
    repo: HistoryRepository = Depends(get_history_repository),
) -> ClearHistoryResponse:
    deleted_count = repo.clear_all()
    return ClearHistoryResponse(deleted_count=deleted_count)
