#!/usr/bin/env python3
"""Backfill radial images for JSON records already written by a prior run,
without re-running CIF parsing/Dans-Diffraction simulation.

Deliberately decoupled from ``orchestrator.py``/``manifest.sqlite``:
  - reads only from ``output/json/`` (never touches the live run's write path)
  - writes only to ``output/radial/`` (a path the live ``run_pipeline.py``
    process wasn't touching before this fix, and each worker here writes a
    distinct PNG file, so there's no file-level contention)
  - tracks resumability by checking for the destination PNG on disk instead
    of a shared SQLite manifest, so it never opens/writes manifest.sqlite
    and can't hit "database is locked" against a concurrently running
    ``run_pipeline.py`` process.

Safe to run alongside a live ``run_pipeline.py --workers N`` job: pick
``--workers`` so N + this script's workers stays comfortably under the
machine's core count (see --workers default below).

Example:
    python3 scripts/backfill_radial_images.py --limit 20   # smoke test
    python3 scripts/backfill_radial_images.py --workers 2  # full backfill
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simpod import radial_image
from simpod.config import default_paths
from simpod.xrd_simulate import Pattern

import numpy as np


def _radial_png_path(radial_dir: Path, cod_id: str) -> Path:
    return radial_dir / cod_id[0] / f"{cod_id}.png"


def _process_one(json_path_str: str, radial_dir_str: str) -> dict:
    json_path = Path(json_path_str)
    radial_dir = Path(radial_dir_str)
    with open(json_path) as f:
        record = json.load(f)

    cod_id = record["id"]
    dest = _radial_png_path(radial_dir, cod_id)
    if dest.exists():
        return {"cod_id": cod_id, "status": "skipped_exists"}

    diffractogram = record["diffractogram"]
    pattern = Pattern(
        two_theta_deg=np.asarray(diffractogram["two_theta_deg"], dtype=float),
        intensity=np.asarray(diffractogram["intensity"], dtype=float),
    )
    ref = radial_image.save_radial_image(cod_id, pattern, radial_dir)

    # Keep the JSON record's radial_image field in sync with what's on disk.
    record["radial_image"] = ref
    tmp = json_path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f)
    tmp.replace(json_path)

    return {"cod_id": cod_id, "status": "ok"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Kept low by default (2) to leave headroom for a concurrently running run_pipeline.py",
    )
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many records (smoke test)")
    args = parser.parse_args()

    paths = default_paths()
    output_root = args.output_root or paths.output_root
    json_dir = output_root / "json"
    radial_dir = output_root / "radial"
    radial_dir.mkdir(parents=True, exist_ok=True)

    json_paths = sorted(json_dir.glob("*/*.json"))
    if args.limit is not None:
        json_paths = json_paths[: args.limit]

    print(f"Backfilling radial images for {len(json_paths)} JSON records (workers={args.workers})")
    start = time.time()
    counts = {"ok": 0, "skipped_exists": 0, "error": 0}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one, str(p), str(radial_dir)): p for p in json_paths}
        for i, fut in enumerate(as_completed(futures), start=1):
            path = futures[fut]
            try:
                res = fut.result()
                counts[res["status"]] = counts.get(res["status"], 0) + 1
            except Exception as exc:
                counts["error"] += 1
                print(f"ERROR on {path}: {exc}")
            if i % 500 == 0:
                print(f"  {i}/{len(json_paths)} done, {counts}")

    elapsed = time.time() - start
    print(f"Done in {elapsed:.1f}s: {counts}")


if __name__ == "__main__":
    main()
