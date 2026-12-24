"""SQLite persistence repository for Neyora translation history."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from app.core.config import get_settings

MAX_TITLE_LENGTH = 48


@dataclass(frozen=True)
class HistoryItem:
    id: int
    title: str
    source_text: str
    translated_text: str
    source_language: str
    target_language: str
    created_at: str


def build_default_title(source_text: str) -> str:
    """Create a concise readable title from the original translation text."""
    single_line = " ".join(source_text.split())
    if len(single_line) <= MAX_TITLE_LENGTH:
        return single_line
    return single_line[: MAX_TITLE_LENGTH - 1].rstrip() + "…"


class HistoryRepository:
    """Thread-safe local SQLite store for saved English <-> Nepali translations."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.RLock()
        self._ensure_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection, commit/rollback atomically, and always close it."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._lock:
            with self._connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS translations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL,
                        source_text TEXT NOT NULL,
                        translated_text TEXT NOT NULL,
                        source_language TEXT NOT NULL CHECK (source_language IN ('en', 'ne')),
                        target_language TEXT NOT NULL CHECK (target_language IN ('en', 'ne')),
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_translations_created_at
                    ON translations (created_at DESC, id DESC)
                    """
                )

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> HistoryItem:
        return HistoryItem(
            id=int(row["id"]),
            title=str(row["title"]),
            source_text=str(row["source_text"]),
            translated_text=str(row["translated_text"]),
            source_language=str(row["source_language"]),
            target_language=str(row["target_language"]),
            created_at=str(row["created_at"]),
        )

    def add_entry(
        self,
        source_text: str,
        translated_text: str,
        source_language: str,
        target_language: str,
        title: str | None = None,
    ) -> HistoryItem:
        clean_source = source_text.strip()
        clean_translated = translated_text.strip()
        entry_title = (
            title.strip()
            if title and title.strip()
            else build_default_title(clean_source)
        )
        created_at = datetime.now(timezone.utc).isoformat()

        with self._lock:
            with self._connection() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO translations
                        (title, source_text, translated_text, source_language, target_language, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry_title,
                        clean_source,
                        clean_translated,
                        source_language,
                        target_language,
                        created_at,
                    ),
                )
                entry_id = int(cursor.lastrowid)
                row = conn.execute(
                    "SELECT * FROM translations WHERE id = ?",
                    (entry_id,),
                ).fetchone()

        return self._row_to_item(row)

    def list_entries(self, limit: int = 50) -> tuple[list[HistoryItem], int]:
        with self._lock:
            with self._connection() as conn:
                total_row = conn.execute(
                    "SELECT COUNT(*) AS count FROM translations"
                ).fetchone()
                total = int(total_row["count"]) if total_row else 0
                rows = conn.execute(
                    """
                    SELECT * FROM translations
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_item(row) for row in rows], total

    def get_entry(self, entry_id: int) -> HistoryItem | None:
        with self._lock:
            with self._connection() as conn:
                row = conn.execute(
                    "SELECT * FROM translations WHERE id = ?",
                    (entry_id,),
                ).fetchone()
        return self._row_to_item(row) if row else None

    def rename_entry(self, entry_id: int, title: str) -> HistoryItem | None:
        clean_title = " ".join(title.split())
        with self._lock:
            with self._connection() as conn:
                cursor = conn.execute(
                    "UPDATE translations SET title = ? WHERE id = ?",
                    (clean_title, entry_id),
                )
                if cursor.rowcount == 0:
                    return None
                row = conn.execute(
                    "SELECT * FROM translations WHERE id = ?",
                    (entry_id,),
                ).fetchone()
        return self._row_to_item(row) if row else None

    def delete_entry(self, entry_id: int) -> bool:
        with self._lock:
            with self._connection() as conn:
                cursor = conn.execute(
                    "DELETE FROM translations WHERE id = ?",
                    (entry_id,),
                )
                return cursor.rowcount > 0

    def clear_all(self) -> int:
        with self._lock:
            with self._connection() as conn:
                cursor = conn.execute("DELETE FROM translations")
                return int(cursor.rowcount)


@lru_cache
def get_history_repository() -> HistoryRepository:
    settings = get_settings()
    return HistoryRepository(db_path=settings.history_db_path)
