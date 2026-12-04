#!/usr/bin/env python3
"""Baselines and ceilings for the real-experimental-pattern evaluation.

WHY THIS EXISTS
---------------
"6/20 top-5 on real patterns" means nothing on its own. Three reference points
turn it into a claim a reviewer can check, and all three come from the training
fold table rather than from any model:

1. CLASS-PRIOR PREDICTOR -- a constant model that always emits the five most
   frequent space groups in the training set. It learns nothing about
   diffraction. Any model that does not beat it has demonstrated nothing.

2. ATTAINABLE CEILING -- the fraction of real patterns whose space group has
   ANY training support. A class with zero training examples can never be
   predicted, so those patterns are lost before inference begins. Our own
   folds.parquet has zero examples of space groups 2, 14, 15 and 19 (the
   rarest-first allocator in build_folds.py exhausted its quota before reaching
   the head of the distribution), which caps real-data accuracy at 14/20 by
   construction. Reporting a raw fraction against a ceiling below 100% without
   saying so would overstate the difficulty of the remaining errors.

3. CRYSTAL-SYSTEM CEILING -- a model that identifies the crystal system
   perfectly and then guesses within it. Space groups are nested in 7 crystal
   systems of very unequal size, so top-5 within the correct system is free
   accuracy that carries no space-group information.

Run:
    python3 training/real_baselines.py                       # papersplit vs ours
    python3 training/real_baselines.py --out training/output/real_baselines.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

REPO = Path(__file__).resolve().parent.parent

# International Tables space-group number ranges per crystal system.
CRYSTAL_SYSTEMS = {
    "triclinic": (1, 2), "monoclinic": (3, 15), "orthorhombic": (16, 74),
    "tetragonal": (75, 142), "trigonal": (143, 167), "hexagonal": (168, 194),
    "cubic": (195, 230),
}


def crystal_system(sg: int) -> str:
    for name, (lo, hi) in CRYSTAL_SYSTEMS.items():
        if lo <= sg <= hi:
            return name
    raise ValueError(f"space group {sg} out of range 1-230")


def load_real_labels(labels_csv: Path) -> list[dict]:
    with open(labels_csv) as f:
        return [{"sample": r.get("sample", Path(r["filename"]).stem),
                 "sg": int(r["space_group_it_number"]),
                 "coverage": float(r.get("grid_coverage_pct", "nan"))} for r in csv.DictReader(f)]


def _rel(path: Path) -> str:
    """Repo-relative when possible, absolute otherwise. Callers pass whatever the
    shell gave them, which may be relative to a different cwd."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO))
    except ValueError:
        return str(resolved)


def analyse(folds_path: Path, real: list[dict]) -> dict:
    folds = pd.read_parquet(folds_path)
    train = folds[folds["split"] != "test"]
    counts = train["sg_number"].value_counts()
    n = len(real)

    top5_prior = [int(sg) for sg in counts.head(5).index]
    prior_hits = [r["sample"] for r in real if r["sg"] in top5_prior]
    top1_prior = top5_prior[0]

    supported = [r for r in real if counts.get(r["sg"], 0) > 0]
    unsupported = [r for r in real if counts.get(r["sg"], 0) == 0]

    # Crystal-system ceiling: perfect system id, then the 5 most frequent space
    # groups within that system. Correct whenever the true group is in that top 5.
    sys_hits = 0
    for r in real:
        system = crystal_system(r["sg"])
        lo, hi = CRYSTAL_SYSTEMS[system]
        within = counts[(counts.index >= lo) & (counts.index <= hi)]
        if r["sg"] in list(within.head(5).index):
            sys_hits += 1

    return {
        "folds_path": _rel(folds_path),
        "n_train": int(len(train)),
        "n_real": n,
        "prior_top5_space_groups": top5_prior,
        "prior_top1_space_group": top1_prior,
        "prior_top1_hits": sum(1 for r in real if r["sg"] == top1_prior),
        "prior_top5_hits": len(prior_hits),
        "prior_top5_pct": round(100.0 * len(prior_hits) / n, 1),
        "prior_top5_samples": prior_hits,
        "attainable": len(supported),
        "attainable_pct": round(100.0 * len(supported) / n, 1),
        "unattainable_samples": [f"{r['sample']} (SG {r['sg']})" for r in unsupported],
        "crystal_system_ceiling_top5": sys_hits,
        "crystal_system_ceiling_pct": round(100.0 * sys_hits / n, 1),
        "train_support": {str(r["sg"]): int(counts.get(r["sg"], 0)) for r in real},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-csv", type=Path, default=REPO / "training/real_data20/labels.csv")
    ap.add_argument("--folds-path", type=Path, action="append", default=None,
                    help="Repeatable. Default: papersplit and our own split, for comparison.")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    folds_paths = a.folds_path or [REPO / "training/output/folds_papersplit.parquet",
                                   REPO / "training/output/folds.parquet"]
    real = load_real_labels(a.labels_csv)
    print(f"{len(real)} real patterns from {_rel(a.labels_csv)}\n")

    results = []
    for fp in folds_paths:
        r = analyse(fp, real)
        results.append(r)
        print(f"=== {r['folds_path']}  ({r['n_train']:,} training rows) ===")
        print(f"  class-prior predictor (always emit SG {r['prior_top5_space_groups']}):")
        print(f"      top-1 {r['prior_top1_hits']}/{r['n_real']}   "
              f"top-5 {r['prior_top5_hits']}/{r['n_real']} = {r['prior_top5_pct']}%")
        print(f"  attainable ceiling (SG has any training support): "
              f"{r['attainable']}/{r['n_real']} = {r['attainable_pct']}%")
        if r["unattainable_samples"]:
            print(f"      UNREACHABLE: {', '.join(r['unattainable_samples'])}")
        print(f"  crystal-system ceiling (perfect system id, top-5 within it): "
              f"{r['crystal_system_ceiling_top5']}/{r['n_real']} = {r['crystal_system_ceiling_pct']}%")
        print()

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"labels_csv": _rel(a.labels_csv), "results": results},
                  open(a.out, "w"), indent=2)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
