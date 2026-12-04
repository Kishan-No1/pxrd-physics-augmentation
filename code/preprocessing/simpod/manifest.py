"""SQLite-backed resumability manifest.

Mirrors the upsert/meta pattern used by cod-visualizer's
``src/data/cache.py``: one row per processed COD ID plus a small key/value
``meta`` table for run bookkeeping. Before processing a CIF, the orchestrator
checks ``is_processed``; already-``ok`` IDs are skipped so re-running after
more prefixes are synced only touches newly-discovered CIFs.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

STATUS_OK = "ok"
STATUS_PARSE_ERROR = "skipped_parse_error"
STATUS_ATOM_FILTER = "skipped_atom_filter"
STATUS_XRD_ERROR = "skipped_xrd_error"
# Predicted-expensive by the cost pre-filter; skipped by the main pool and
# handled by the slow lane (see cost_filter.py, scripts/run_slow_lane.py).
STATUS_DEFERRED = "deferred_expensive"
# Slow lane exhausted even its generous per-structure timeout.
STATUS_TIMEOUT = "skipped_timeout"
# Excluded by a principled, hardware-independent structural criterion: the
# estimated diffraction complexity (reflections x unit-cell atoms) exceeds a
# documented threshold, making full simulation computationally intractable.
# This is the publishable replacement for the wall-clock-timeout exclusion.
STATUS_EXCLUDED_INTRACTABLE = "excluded_intractable"


def pending_deferred_ids(db_path: Path) -> list[str]:
    """COD IDs marked deferred_expensive and not yet resolved by the slow lane."""
    if not Path(db_path).exists():
        return []
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT cod_id FROM processed WHERE status = ?", (STATUS_DEFERRED,)
        ).fetchall()
    return [r["cod_id"] for r in rows]


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS processed (
              cod_id TEXT PRIMARY KEY,
              status TEXT NOT NULL,
              n_atoms INTEGER,
              reason TEXT,
              timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")


def record(db_path: Path, cod_id: str, status: str, *, n_atoms: int | None = None, reason: str | None = None) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO processed (cod_id, status, n_atoms, reason, timestamp) VALUES (?, ?, ?, ?, ?)",
            (cod_id, status, n_atoms, reason, datetime.now(timezone.utc).isoformat()),
        )


def record_many(db_path: Path, rows: list[tuple[str, str, int | None, str | None]]) -> None:
    """Batch-insert many (cod_id, status, n_atoms, reason) rows in one commit.

    Far less I/O than calling ``record`` per structure (one connection + one
    transaction per batch instead of per row), which matters at 100K+ scale.
    """
    if not rows:
        return
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO processed (cod_id, status, n_atoms, reason, timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            [(cid, status, n_atoms, reason, ts) for (cid, status, n_atoms, reason) in rows],
        )


def is_processed(db_path: Path, cod_id: str, *, retry_failed: bool = False) -> bool:
    if not Path(db_path).exists():
        return False
    with _connect(db_path) as conn:
        row = conn.execute("SELECT status FROM processed WHERE cod_id = ?", (cod_id,)).fetchone()
    if row is None:
        return False
    if retry_failed and row["status"] != STATUS_OK:
        return False
    return True


def summary(db_path: Path) -> dict[str, int]:
    if not Path(db_path).exists():
        return {}
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT status, COUNT(*) as n FROM processed GROUP BY status").fetchall()
    return {r["status"]: r["n"] for r in rows}
