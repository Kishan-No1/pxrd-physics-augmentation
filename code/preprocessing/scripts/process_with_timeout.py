#!/usr/bin/env python3
"""Process remaining CIFs with per-structure timeout to avoid hangs.

Processes each CIF in isolation with a 60-second timeout. If a structure
takes longer (likely an infinite loop or hang in XRD simulation), it's
skipped and logged, but processing continues.

Usage:
    python3 scripts/process_with_timeout.py --cif-root cif/ --output-root output/
"""

import argparse
import logging
import sqlite3
import sys
import time
from pathlib import Path
from multiprocessing import Process, Queue

sys.path.insert(0, str(Path(__file__).parent.parent))

from simpod import cif_scan, manifest, pipeline, config
from simpod.logging_setup import setup_logging


def process_single_cif(cif_path: Path, json_dir: Path, result_queue: Queue) -> None:
    """Process one CIF, put result in queue (runs in isolated process)."""
    try:
        result = pipeline.process_one(cif_path, json_dir)
        result_queue.put({
            "cod_id": result.cod_id,
            "status": result.status,
            "n_atoms": result.n_atoms,
            "reason": result.reason,
        })
    except Exception as e:
        result_queue.put({
            "cod_id": cif_scan.cod_id_from_path(cif_path),
            "status": "skipped_xrd_error",
            "n_atoms": None,
            "reason": f"worker exception: {e}",
        })


def process_with_timeout(cif_path: Path, json_dir: Path, timeout_s: int = 60) -> dict:
    """Process one CIF with timeout. Returns result dict or timeout marker."""
    queue: Queue = Queue()
    worker = Process(target=process_single_cif, args=(cif_path, json_dir, queue))
    worker.start()
    worker.join(timeout=timeout_s)

    if worker.is_alive():
        # Timeout occurred
        worker.terminate()
        worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join()
        return {
            "cod_id": cif_scan.cod_id_from_path(cif_path),
            "status": "skipped_timeout",
            "n_atoms": None,
            "reason": f"timeout after {timeout_s}s",
        }

    if not queue.empty():
        return queue.get()
    else:
        return {
            "cod_id": cif_scan.cod_id_from_path(cif_path),
            "status": "skipped_xrd_error",
            "n_atoms": None,
            "reason": "worker exited with no result",
        }


def main():
    parser = argparse.ArgumentParser(
        description="Process remaining CIFs with timeout (avoids hangs)"
    )
    parser.add_argument("--cif-root", type=Path, default=Path("cif"))
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--timeout", type=int, default=60, help="Timeout per structure (seconds)")
    parser.add_argument("--prefixes", type=str, default="1,2", help="Comma-separated prefix list")
    args = parser.parse_args()

    paths = config.Paths(cif_root=args.cif_root, output_root=args.output_root)
    json_dir = paths.json_dir
    json_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(paths.log_dir, name="timeout_processor")

    # Load already-processed IDs
    conn = sqlite3.connect(paths.manifest_db)
    try:
        rows = conn.execute("SELECT cod_id FROM processed").fetchall()
        already_done = {r[0] for r in rows}
    except sqlite3.OperationalError:
        already_done = set()
    finally:
        conn.close()

    logger.info("Already processed: %d CIFs", len(already_done))

    # Scan for ALL CIFs in prefixes (ignore already_done to catch any missed)
    prefixes = args.prefixes.split(",") if args.prefixes else None
    all_cifs = list(cif_scan.iter_cif_paths(args.cif_root, prefixes=prefixes))
    pending = [p for p in all_cifs if cif_scan.cod_id_from_path(p) not in already_done]

    logger.info("Total CIFs available: %d", len(all_cifs))
    logger.info("Total CIFs to process (not in manifest): %d", len(pending))

    counts = {
        "ok": 0,
        "timeout": 0,
        "parse_error": 0,
        "atom_filter": 0,
        "xrd_error": 0,
    }

    start = time.time()

    for i, cif_path in enumerate(pending):
        logger.info("Processing [%d/%d]: %s", i + 1, len(pending), cif_path.name)

        result = process_with_timeout(cif_path, json_dir, timeout_s=args.timeout)
        status = result["status"]

        if status == "ok":
            counts["ok"] += 1
        elif status == "skipped_timeout":
            counts["timeout"] += 1
            logger.warning("TIMEOUT on %s", cif_path.name)
        elif status == "skipped_parse_error":
            counts["parse_error"] += 1
        elif status == "skipped_atom_filter":
            counts["atom_filter"] += 1
        elif status == "skipped_xrd_error":
            counts["xrd_error"] += 1

        # Record in manifest
        manifest.record(
            paths.manifest_db,
            result["cod_id"],
            pipeline.STATUS_TO_MANIFEST.get(status, status),
            n_atoms=result.get("n_atoms"),
            reason=result.get("reason"),
        )

        if (i + 1) % 100 == 0:
            logger.info("Progress: %d / %d. Counts: %s", i + 1, len(pending), counts)

    elapsed = time.time() - start
    logger.info(
        "Complete in %.1fs. Final counts: %s",
        elapsed,
        counts,
    )
    print(f"\n✓ Processed {len(pending)} remaining CIFs in {elapsed:.1f}s")
    print(f"  OK: {counts['ok']}")
    print(f"  Timeout: {counts['timeout']}")
    print(f"  Parse errors: {counts['parse_error']}")
    print(f"  Atom filter: {counts['atom_filter']}")
    print(f"  XRD errors: {counts['xrd_error']}")


if __name__ == "__main__":
    main()
