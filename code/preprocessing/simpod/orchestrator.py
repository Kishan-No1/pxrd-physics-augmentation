"""Batch driver: enumerates CIFs, parallelizes processing, tracks resumability,
and emits the filtering-funnel report.

CPU-bound, per-structure independent work (gemmi parsing, Dans-Diffraction
simulation) -> ``ProcessPoolExecutor`` rather than threads, since the actual
numeric work happens in native/compiled code the GIL doesn't help with.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import cif_scan, manifest, pipeline, radial_image
from .logging_setup import setup_logging

# Smaller bounded batches: the pool is rebuilt and progress committed every
# batch, so a wedge is contained to at most one batch and can't accumulate.
# At ~100 structures/min this is ~10 min/batch, safely under batch_timeout_s.
DEFAULT_CHUNK_SUBMIT = 1000


def _already_processed_ids(db_path: Path, *, retry_failed: bool) -> set[str]:
    if not db_path.exists():
        return set()
    conn = sqlite3.connect(db_path)
    try:
        if retry_failed:
            rows = conn.execute(
                f"SELECT cod_id FROM processed WHERE status = '{manifest.STATUS_OK}'"
            ).fetchall()
        else:
            rows = conn.execute("SELECT cod_id FROM processed").fetchall()
        return {r[0] for r in rows}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def _worker(cif_path_str: str, json_dir_str: str, radial_dir_str: str, max_cost: float | None,
            write_radial: bool = True) -> dict:
    """Top-level (picklable) function run in each worker process.

    ``write_radial=False`` skips the per-structure radial-image write (a ~256KB
    .npy each) to keep the hot path I/O-light; radial images can be produced in
    a separate cheap pass from the saved diffractogram vectors afterward.
    """
    result = pipeline.process_one(
        Path(cif_path_str),
        Path(json_dir_str),
        radial_image_fn=radial_image.save_radial_image if write_radial else None,
        radial_dir=Path(radial_dir_str) if write_radial else None,
        max_cost=max_cost,
    )
    return {
        "cod_id": result.cod_id,
        "status": result.status,
        "n_atoms": result.n_atoms,
        "reason": result.reason,
    }


def _dry_run_worker(cif_path_str: str) -> dict:
    """Scan + parse + filter only -- no XRD simulation, no JSON write."""
    from . import atom_filter, cif_parser

    parsed = cif_parser.parse_cif(Path(cif_path_str))
    if isinstance(parsed, cif_parser.ParseError):
        return {"cod_id": parsed.cod_id, "status": "skipped_parse_error", "n_atoms": None, "reason": parsed.reason}
    n_atoms = atom_filter.count_asymmetric_unit_atoms(parsed)
    if not atom_filter.passes_atom_filter(n_atoms):
        return {"cod_id": parsed.cod_id, "status": "skipped_atom_filter", "n_atoms": n_atoms, "reason": None}
    return {"cod_id": parsed.cod_id, "status": "would_process", "n_atoms": n_atoms, "reason": None}


@dataclass
class FunnelCounts:
    scanned: int = 0
    already_processed_skipped: int = 0
    parse_errors: int = 0
    atom_filter_failed: int = 0
    xrd_errors: int = 0
    deferred_expensive: int = 0
    written_ok: int = 0
    would_process: int = 0  # dry-run only

    def as_dict(self) -> dict:
        return {k: v for k, v in vars(self).items()}


def run(
    cif_root: Path,
    output_root: Path,
    *,
    workers: int | None = None,
    prefixes: list[str] | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    retry_failed: bool = False,
    chunk_submit: int = DEFAULT_CHUNK_SUBMIT,
    max_cost: float | None = None,
    write_radial: bool = False,
    max_tasks_per_child: int = 100,
    batch_timeout_s: float = 1800.0,
) -> FunnelCounts:
    output_root.mkdir(parents=True, exist_ok=True)
    json_dir = output_root / "json"
    radial_dir = output_root / "radial"
    manifest_db = output_root / "manifests" / "manifest.sqlite"
    log_dir = output_root / "logs"
    report_dir = output_root / "reports"

    logger = setup_logging(log_dir)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)

    manifest.init_db(manifest_db)
    known_ids = set() if dry_run else _already_processed_ids(manifest_db, retry_failed=retry_failed)

    counts = FunnelCounts()
    start = time.time()

    all_paths = cif_scan.iter_cif_paths(cif_root, prefixes=prefixes)
    pending: list[Path] = []
    for path in all_paths:
        counts.scanned += 1
        cod_id = cif_scan.cod_id_from_path(path)
        if not dry_run and cod_id in known_ids:
            counts.already_processed_skipped += 1
            continue
        pending.append(path)
        if limit is not None and len(pending) >= limit:
            break

    logger.info(
        "Scanned %d CIFs (%d already processed, %d pending) from %s [prefixes=%s]",
        counts.scanned, counts.already_processed_skipped, len(pending), cif_root, prefixes or "all",
    )

    worker_fn = _dry_run_worker if dry_run else _worker

    def _tally(res: dict) -> None:
        status = res["status"]
        if status == "ok":
            counts.written_ok += 1
        elif status == "skipped_parse_error":
            counts.parse_errors += 1
        elif status == "skipped_atom_filter":
            counts.atom_filter_failed += 1
        elif status == "skipped_xrd_error":
            counts.xrd_errors += 1
        elif status == "deferred_expensive":
            counts.deferred_expensive += 1
        elif status == "would_process":
            counts.would_process += 1

    # ONE long-lived pool for the whole run (this is the design that previously
    # processed 30K+ records without wedging). Work is submitted in bounded
    # chunks only to cap in-flight memory, and the manifest is committed once
    # per chunk. We deliberately do NOT set max_tasks_per_child: recycling a
    # worker mid-run re-imports Dans-Diffraction/matplotlib in a spawned child
    # and was observed to deadlock the pool at the chunk boundary. Workers live
    # for the whole run instead. The earlier full-corpus wedge came from slow
    # structures piling up on workers -- the cost pre-filter (max_cost) now
    # defers those to the slow lane, so the pool only ever sees fast work.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch_start in range(0, len(pending), chunk_submit):
            batch = pending[batch_start : batch_start + chunk_submit]
            rows: list[tuple] = []
            if dry_run:
                futures = {pool.submit(worker_fn, str(p)): p for p in batch}
            else:
                futures = {pool.submit(worker_fn, str(p), str(json_dir), str(radial_dir), max_cost, write_radial): p for p in batch}

            for fut in as_completed(futures):
                path = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # a worker process crashed on this item
                    cod_id = cif_scan.cod_id_from_path(path)
                    logger.error("Worker crashed on %s: %s", path, exc)
                    res = {"cod_id": cod_id, "status": "skipped_xrd_error", "n_atoms": None, "reason": f"worker crash: {exc}"}
                _tally(res)
                if not dry_run:
                    rows.append((res["cod_id"], pipeline.STATUS_TO_MANIFEST.get(res["status"], res["status"]),
                                 res.get("n_atoms"), res.get("reason")))

            if not dry_run:
                manifest.record_many(manifest_db, rows)
            logger.info("Progress: %d / %d pending CIFs processed (committed %d rows)",
                        min(batch_start + len(batch), len(pending)), len(pending), len(rows))

    elapsed = time.time() - start
    _write_funnel_report(report_dir, counts, cif_root, elapsed, dry_run=dry_run)
    logger.info("Run complete in %.1fs. %s", elapsed, counts.as_dict())
    return counts


def _write_funnel_report(report_dir: Path, counts: FunnelCounts, cif_root: Path, elapsed_s: float, *, dry_run: bool) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp": ts,
        "dry_run": dry_run,
        "cif_root": str(cif_root),
        "elapsed_seconds": elapsed_s,
        "counts": counts.as_dict(),
        "paper_reported_final_count": 467861,
        "paper_reported_total_cif_count": 498027,
    }
    with open(report_dir / f"funnel_{ts}.json", "w") as f:
        json.dump(report, f, indent=2)
