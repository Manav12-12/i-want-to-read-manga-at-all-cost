from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from manga_agent.models import GlossaryEntry, PageTranslationResult


def compute_page_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class Storage:
    """SQLite WAL persistence for glossary entries, rolling page history, and translation cache."""

    def __init__(self, db_path: Path | str, max_history_per_series: int = 50) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        self.max_history_per_series = max(1, int(max_history_per_series))
        self._lock = threading.RLock()

        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            ":memory:" if self._is_memory else str(self.db_path),
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS glossary_entries (
                    series_id TEXT NOT NULL,
                    jp_term TEXT NOT NULL,
                    en_term TEXT NOT NULL,
                    category TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    PRIMARY KEY (series_id, jp_term)
                );

                CREATE TABLE IF NOT EXISTS page_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    series_id TEXT NOT NULL,
                    page_index INTEGER NOT NULL,
                    lines_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                );

                CREATE INDEX IF NOT EXISTS idx_page_history_series_id
                    ON page_history (series_id, id DESC);

                CREATE TABLE IF NOT EXISTS translation_cache (
                    page_hash TEXT NOT NULL,
                    series_id TEXT NOT NULL,
                    page_index INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    PRIMARY KEY (page_hash, series_id)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def upsert_glossary(self, entry: GlossaryEntry) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO glossary_entries (series_id, jp_term, en_term, category, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(series_id, jp_term) DO UPDATE SET
                    en_term = excluded.en_term,
                    category = excluded.category,
                    notes = excluded.notes,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                """,
                (
                    entry.series_id,
                    entry.jp_term,
                    entry.en_term,
                    entry.category,
                    entry.notes,
                ),
            )
            self._conn.commit()

    def lookup_glossary(
        self, series_id: str, query: str = "", limit: int = 50
    ) -> list[GlossaryEntry]:
        if limit <= 0:
            return []

        cleaned = query.strip()
        with self._lock:
            if not cleaned:
                rows = self._conn.execute(
                    """
                    SELECT series_id, jp_term, en_term, category, notes
                    FROM glossary_entries
                    WHERE series_id = ?
                    ORDER BY jp_term ASC
                    LIMIT ?
                    """,
                    (series_id, int(limit)),
                ).fetchall()
            else:
                pattern = f"%{_escape_like(cleaned)}%"
                rows = self._conn.execute(
                    """
                    SELECT series_id, jp_term, en_term, category, notes
                    FROM glossary_entries
                    WHERE series_id = ?
                      AND (
                          jp_term LIKE ? ESCAPE '\\'
                          OR en_term LIKE ? ESCAPE '\\'
                          OR notes LIKE ? ESCAPE '\\'
                      )
                    ORDER BY
                        CASE WHEN jp_term = ? THEN 0 ELSE 1 END,
                        jp_term ASC
                    LIMIT ?
                    """,
                    (series_id, pattern, pattern, pattern, cleaned, int(limit)),
                ).fetchall()

        return [
            GlossaryEntry(
                series_id=str(row["series_id"]),
                jp_term=str(row["jp_term"]),
                en_term=str(row["en_term"]),
                category=str(row["category"]),
                notes=str(row["notes"]),
            )
            for row in rows
        ]

    def append_page_history(
        self, series_id: str, page_index: int, lines: list[str]
    ) -> None:
        payload = json.dumps([str(line) for line in lines], ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO page_history (series_id, page_index, lines_json)
                VALUES (?, ?, ?)
                """,
                (series_id, int(page_index), payload),
            )
            self._conn.execute(
                """
                DELETE FROM page_history
                WHERE series_id = ?
                  AND id NOT IN (
                      SELECT id FROM page_history
                      WHERE series_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (series_id, series_id, self.max_history_per_series),
            )
            self._conn.commit()

    def get_recent_history(
        self, series_id: str, limit: int = 3
    ) -> list[tuple[int, list[str]]]:
        if limit <= 0:
            return []

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT page_index, lines_json
                FROM page_history
                WHERE series_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (series_id, int(limit)),
            ).fetchall()

        rows.reverse()
        return [
            (int(row["page_index"]), [str(line) for line in json.loads(row["lines_json"])])
            for row in rows
        ]

    def put_cached_translation(self, result: PageTranslationResult) -> None:
        if not result.is_reusable():
            return
        payload = result.to_dict()
        payload["cache_hit"] = False
        encoded = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO translation_cache (page_hash, series_id, page_index, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(page_hash, series_id) DO UPDATE SET
                    page_index = excluded.page_index,
                    payload_json = excluded.payload_json,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                """,
                (result.page_hash, result.series_id, int(result.page_index), encoded),
            )
            self._conn.commit()

    def get_cached_translation(
        self, page_hash: str, series_id: str
    ) -> PageTranslationResult | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT payload_json
                FROM translation_cache
                WHERE page_hash = ? AND series_id = ?
                """,
                (page_hash, series_id),
            ).fetchone()

        if row is None:
            return None

        try:
            loaded = PageTranslationResult.from_json(row["payload_json"])
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
            return None
        if loaded.page_hash != page_hash or loaded.series_id != series_id or not loaded.is_reusable():
            return None
        loaded.cache_hit = True
        return loaded
