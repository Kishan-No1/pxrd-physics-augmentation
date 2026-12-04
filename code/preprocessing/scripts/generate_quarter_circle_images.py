#!/usr/bin/env python3
"""Table 3 prep: generate quarter-circle radial images for fold members only.

The paper's Table 3 compares complete-circle vs quarter-circle radial images
on SwinV2. We already have complete-circle PNGs for the whole corpus; this
script generates the quarter-circle variant (radial_image.py's ``quarter=True``,
added 2026-08-02) for only the ~125K structures that appear in the paper-
protocol folds (fold0 + fold1 + shared test), not the full 492K corpus --
disk is at 97% full (29GB free at project start) and Table 3 only needs the
fold members.

Written to a SEPARATE tree (output/radial_quarter/) rather than overwriting
the complete-circle PNGs, so both variants coexist and nothing is destroyed.

Run:
    python3 scripts/generate_quarter_circle_images.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from simpod import radial_image
from simpod.config import default_paths
from simpod.xrd_simulate import Pattern


def _process_one(json_path_str: str, dest_root_str: str) -> dict:
    json_path = Path(json_path_str)
    dest_root = Path(dest_root_str)
    with open(json_path) as f:
        rec = json.load(f)
    cod_id = rec["id"]

    dest = dest_root / cod_id[0] / f"{cod_id}.png"
    if dest.exists():
        return {"cod_id": cod_id, "status": "skipped_exists"}

    diff = rec.get("diffractogram") or {}
    inten = diff.get("intensity")
    tt = diff.get("two_theta_deg")
    if not inten:
        return {"cod_id": cod_id, "status": "no_diffractogram"}

    pattern = Pattern(two_theta_deg=np.asarray(tt, dtype=np.float64),
                       intensity=np.asarray(inten, dtype=np.float64))
    radial_image.save_radial_image(cod_id, pattern, dest_root, quarter=True)
    return {"cod_id": cod_id, "status": "ok"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds-path", type=Path,
                    default=Path(__file__).resolve().parent.parent.parent / "training" / "output" / "folds.parquet")
    ap.add_argument("--json-dir", type=Path, default=None)
    ap.add_argument("--dest-root", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    paths = default_paths()
    json_dir = args.json_dir or paths.output_root / "json"
    dest_root = args.dest_root or paths.output_root / "radial_quarter"
    dest_root.mkdir(parents=True, exist_ok=True)

    folds = pd.read_parquet(args.folds_path)
    cod_ids = folds["cod_id"].unique().tolist()
    if args.limit:
        cod_ids = cod_ids[: args.limit]
    print(f"Fold members (unique across fold0+fold1+test): {len(cod_ids):,}")

    json_paths = [str(json_dir / cid[0] / f"{cid}.json") for cid in cod_ids]
    json_paths = [p for p in json_paths if Path(p).exists()]
    print(f"With JSON on disk: {len(json_paths):,}")

    counts = {"ok": 0, "skipped_exists": 0, "no_diffractogram": 0, "error": 0}
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one, p, str(dest_root)): p for p in json_paths}
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                res = fut.result()
                counts[res["status"]] = counts.get(res["status"], 0) + 1
            except Exception as exc:
                counts["error"] += 1
                print(f"ERROR on {futures[fut]}: {exc}")
            if i % 10000 == 0:
                print(f"  {i:,}/{len(json_paths):,} done, {counts}")

    print(f"\nDone in {time.time()-start:.1f}s: {counts}")
    print(f"Quarter-circle images -> {dest_root}")


if __name__ == "__main__":
    main()
