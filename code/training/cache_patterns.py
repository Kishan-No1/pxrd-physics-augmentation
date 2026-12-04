#!/usr/bin/env python3
"""Cache the 10,824-point diffractograms as a flat memmap for the 1D model.

WHY THIS IS NECESSARY
---------------------
The 1D CNN's whole advantage is that it is CHEAPER than the image models
(0.264 s/step vs Swin's 0.637) while seeing ~100% of diffraction peaks instead
of 26%. That advantage evaporates if every sample costs a ~9 ms JSON parse:
at batch 64 that is ~0.6 s of I/O per step, which would make the model
I/O-bound and slower than the thing it is meant to beat.

So we pay the parse once, up front, into a float16 memmap:
    125,000 rows x 10,824 points x 2 bytes = ~2.7 GB
float16 is deliberate. Intensities are already max-normalised to [0, 1], where
float16 has ~3 decimal digits of precision -- far finer than the 8-bit (1/255)
quantisation the radial PNG pipeline applies to the very same data. So this
costs nothing in fidelity relative to the image path, and halves both disk and
memory bandwidth.

Row order is the row order of the folds parquet, so `dataset_1d` can index the
memmap directly with a dataframe's positional index and needs no lookup table.

Run:
    python3 training/cache_patterns.py
    python3 training/cache_patterns.py --limit 500     # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

N_POINTS = 10_824


def _load_one(args: tuple[str, str]) -> tuple[int, np.ndarray | None]:
    """Returns (row_index, intensity) so results can be written to the right
    memmap row regardless of completion order."""
    idx_str, json_path = args
    try:
        with open(json_path) as f:
            inten = json.load(f)["diffractogram"]["intensity"]
    except Exception:
        return int(idx_str), None
    arr = np.asarray(inten, dtype=np.float32)
    if arr.shape[0] != N_POINTS:
        return int(idx_str), None
    return int(idx_str), arr.astype(np.float16)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=Path, default=repo / "training/output/folds.parquet")
    ap.add_argument("--json-dir", type=Path, default=repo / "preprocessing/output/json")
    ap.add_argument("--out", type=Path, default=repo / "training/output/patterns_f16.npy")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    folds = pd.read_parquet(args.folds).reset_index(drop=True)
    if args.limit:
        folds = folds.head(args.limit).reset_index(drop=True)
    n = len(folds)
    print(f"caching {n:,} patterns -> {args.out}  ({n * N_POINTS * 2 / 1e9:.2f} GB float16)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float16, shape=(n, N_POINTS))

    jobs = [(str(i), str(args.json_dir / c[0] / f"{c}.json"))
            for i, c in enumerate(folds["cod_id"])]

    bad: list[int] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (idx, arr) in enumerate(pool.map(_load_one, jobs, chunksize=256), start=1):
            if arr is None:
                bad.append(idx)
            else:
                mm[idx] = arr
            if done % 20000 == 0:
                print(f"  {done:,}/{n:,}")
    mm.flush()

    # Persist the row order so the dataset can assert alignment rather than assume it.
    order = args.out.with_suffix(".order.parquet")
    folds[["cod_id", "sg_number", "split"]].to_parquet(order, index=False)

    print(f"\nwrote {args.out}")
    print(f"  rows: {n:,}   failed: {len(bad)}")
    if bad:
        print(f"  WARNING: {len(bad)} rows are all-zero (failed to load): {bad[:10]}")
    print(f"  order sidecar -> {order}")


if __name__ == "__main__":
    main()
