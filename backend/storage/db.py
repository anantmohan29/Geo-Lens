"""SQLite persistence for investigation records.

One row per Investigation. The full Pydantic record is stored as JSON in
`payload`, with indexed columns duplicated for cheap listing without a
full deserialize.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from models.schemas import Investigation

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "investigations.sqlite3"

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS investigations (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    image_url       TEXT NOT NULL,
    top_label       TEXT,
    top_lat         REAL,
    top_lon         REAL,
    top_provider    TEXT,
    top_confidence  REAL,
    processing_ms   INTEGER,
    n_predictions   INTEGER,
    payload         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_investigations_created_at
    ON investigations (created_at DESC);
"""


@contextmanager
def _conn():
    with _lock:
        c = sqlite3.connect(DB_PATH)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()


def init() -> None:
    with _conn() as c:
        c.executescript(SCHEMA)


def _top_label(inv: Investigation) -> str:
    top = inv.top_candidate
    if not top:
        return "(no prediction)"
    p = top.place or {}
    return p.get("city") or p.get("state") or p.get("country") or f"{top.lat:.3f},{top.lon:.3f}"


def save(inv: Investigation) -> None:
    top = inv.top_candidate
    with _conn() as c:
        c.execute(
            """
            INSERT OR REPLACE INTO investigations
              (id, created_at, image_url, top_label, top_lat, top_lon,
               top_provider, top_confidence, processing_ms, n_predictions, payload)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                inv.id,
                inv.created_at.isoformat(),
                inv.image_url,
                _top_label(inv),
                top.lat if top else None,
                top.lon if top else None,
                top.provider if top else None,
                top.confidence if top else None,
                inv.processing_ms,
                len(inv.predictions),
                inv.model_dump_json(),
            ),
        )


def list_recent(limit: int = 50, offset: int = 0) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            """
            SELECT id, created_at, image_url, top_label, top_lat, top_lon,
                   top_provider, top_confidence, processing_ms, n_predictions
            FROM investigations
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    return [dict(r) for r in rows]


def get(inv_id: str) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT payload FROM investigations WHERE id = ?",
            (inv_id,),
        ).fetchone()
    if not row:
        return None
    return json.loads(row["payload"])


def delete(inv_id: str) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM investigations WHERE id = ?", (inv_id,))
        return cur.rowcount > 0


def count() -> int:
    with _conn() as c:
        return c.execute("SELECT COUNT(*) AS n FROM investigations").fetchone()["n"]
