#!/usr/bin/env python3
"""Build the 20-pattern real experimental dataset from ``Exp_data/``.

PROVENANCE
----------
Sergio Rincon (corresponding author of Rincon et al. 2025, Sci Data 12:1186)
sent this set on 2026-09-09 in reply to our request for the experimental
patterns behind their Table 4, with the caveat that he is "fairly confident
this is the one we used ... though I still cannot guarantee it matches
exactly". We therefore never claim to be scoring on THEIR Table 4 set -- only
on 20 real patterns provided by them.

The first 10 of these were already in training/real_data/ from the earlier
partial set. This script rebuilds all 20 into training/real_data20/ and
ASSERTS that the 10 overlapping samples reproduce the old labels exactly, so
the new labelling is validated against work that has already been reported.

LABELS
------
Each Exp_data subdirectory carries a ``Space group.txt`` holding one
Hermann-Mauguin symbol. We map symbol -> International Tables number using
``Dans_Diffraction`` -- deliberately the same package the paper used to
simulate the training patterns, so the label convention on the real data is
identical to the label convention the model was trained against. Any symbol
that does not resolve is a hard error; nothing is guessed.

2-THETA COVERAGE
----------------
The model consumes a fixed 5-90 deg grid (config.TWO_THETA_GRID_DEG). Real
instruments do not all scan that range: this set spans 2-110 deg with wildly
different windows, and only 3 of 20 cover 5-90 fully. ``np.interp`` (used by
evaluate_real.parse_real_pattern) flat-extrapolates outside the measured
window, so between 1% and 41% of the model's input is fabricated depending on
the sample. That is a real limitation of evaluating on this data, it applies
identically to every checkpoint, and it is recorded per-pattern here as
``grid_coverage_pct`` so results can be stratified by it rather than the
caveat being remembered later.

Run:
    python3 training/build_real_dataset.py
    python3 training/build_real_dataset.py --check   # verify only, write nothing
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.simpod.config import TWO_THETA_MAX_DEG, TWO_THETA_MIN_DEG

REPO = Path(__file__).resolve().parent.parent
LABEL_FILENAME = "Space group.txt"


def hm_to_it_number() -> dict[str, int]:
    """Hermann-Mauguin symbol -> International Tables number, from the paper's
    own simulation package rather than a hand-typed table.

    Symbols are compared with whitespace stripped, since the files write e.g.
    "P4/nmm " with a trailing space and Dans_Diffraction writes "P 21/c" style
    spacing inconsistently across entries.
    """
    from Dans_Diffraction import functions_crystallography as fc

    table: dict[str, int] = {}
    for number in range(1, 231):
        name = fc.spacegroup(number)["space group name"]
        table.setdefault(_normalize_symbol(name), number)
    if len(table) != 230:
        raise SystemExit(f"expected 230 space-group symbols from Dans_Diffraction, got {len(table)}")
    return table


def _normalize_symbol(symbol: str) -> str:
    return "".join(symbol.split())


def slugify(name: str) -> str:
    """ASCII-safe directory name. 'Organico-1' rather than 'Organico-1' with a
    combining acute, so the filename survives tar-over-ssh to the Linux
    instance and appears identically in every table we publish.
    """
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c) and (c.isalnum() or c in "-_."))


def coverage_pct(two_theta: np.ndarray) -> float:
    """Percentage of the model's 5-90 deg input grid that this pattern actually
    measured. The remainder is flat-extrapolated at evaluation time."""
    lo = max(float(two_theta.min()), TWO_THETA_MIN_DEG)
    hi = min(float(two_theta.max()), TWO_THETA_MAX_DEG)
    return 100.0 * max(0.0, hi - lo) / (TWO_THETA_MAX_DEG - TWO_THETA_MIN_DEG)


def collect(exp_dir: Path, symbol_table: dict[str, int]) -> list[dict]:
    rows = []
    for sample_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        label_path = sample_dir / LABEL_FILENAME
        if not label_path.exists():
            raise SystemExit(f"{sample_dir}: no '{LABEL_FILENAME}'")
        symbol = label_path.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
        sg_number = symbol_table.get(_normalize_symbol(symbol))
        if sg_number is None:
            raise SystemExit(
                f"{sample_dir}: space-group symbol {symbol!r} does not resolve to an "
                f"International Tables number. Refusing to guess -- check the file."
            )

        candidates = [p for p in sample_dir.iterdir() if p.is_file() and p.name != LABEL_FILENAME]
        if len(candidates) != 1:
            raise SystemExit(f"{sample_dir}: expected exactly 1 pattern file, found {len(candidates)}: "
                             f"{[p.name for p in candidates]}")
        source = candidates[0]

        raw = np.loadtxt(source, comments="#", delimiter=None)
        if raw.ndim != 2 or raw.shape[1] < 2:
            raise SystemExit(f"{source}: not two-column (2theta, intensity), got shape {raw.shape}")
        two_theta = raw[:, 0]
        if not np.all(np.diff(two_theta) > 0):
            raise SystemExit(f"{source}: 2theta column is not strictly increasing")

        slug = slugify(sample_dir.name)
        rows.append({
            "filename": f"{slug}.xy",
            "sample": slug,
            "hm_symbol": symbol,
            "space_group_it_number": sg_number,
            "two_theta_min": round(float(two_theta.min()), 4),
            "two_theta_max": round(float(two_theta.max()), 4),
            "n_points": len(two_theta),
            "grid_coverage_pct": round(coverage_pct(two_theta), 1),
            "source_file": str(source.relative_to(REPO)),
        })
    return rows


def cross_check_against_existing(rows: list[dict], legacy_csv: Path) -> int:
    """The 10 patterns from the earlier partial set must come out with the same
    space group. If they do not, either the symbol table or the earlier labels
    are wrong, and every real-data number we have already reported is suspect.
    """
    if not legacy_csv.exists():
        print(f"  (no legacy labels at {legacy_csv}, skipping cross-check)")
        return 0
    legacy = {}
    with open(legacy_csv) as f:
        for row in csv.DictReader(f):
            legacy[Path(row["filename"]).stem] = int(row["space_group_it_number"])

    checked = 0
    for row in rows:
        old = legacy.get(row["sample"])
        if old is None:
            continue
        if old != row["space_group_it_number"]:
            raise SystemExit(
                f"LABEL MISMATCH for {row['sample']}: legacy labels.csv says {old}, "
                f"Dans_Diffraction says {row['space_group_it_number']} for symbol "
                f"{row['hm_symbol']!r}. Resolve before using either dataset."
            )
        checked += 1
    return checked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-dir", type=Path, default=REPO / "Exp_data")
    ap.add_argument("--out-dir", type=Path, default=REPO / "training" / "real_data20")
    ap.add_argument("--legacy-labels", type=Path, default=REPO / "training" / "real_data" / "labels.csv")
    ap.add_argument("--check", action="store_true", help="validate and report, write nothing")
    args = ap.parse_args()

    if not args.exp_dir.exists():
        raise SystemExit(f"--exp-dir not found: {args.exp_dir}")

    rows = collect(args.exp_dir, hm_to_it_number())
    print(f"{len(rows)} samples read from {args.exp_dir}")

    checked = cross_check_against_existing(rows, args.legacy_labels)
    print(f"cross-check vs legacy labels: {checked} overlapping samples, all space groups agree")

    hdr = f"{'sample':22s} {'symbol':10s} {'SG':>4} {'2th range':>16} {'pts':>6} {'grid cov':>9}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in sorted(rows, key=lambda x: x["grid_coverage_pct"]):
        rng = f"{r['two_theta_min']:.1f}-{r['two_theta_max']:.1f}"
        print(f"{r['sample']:22s} {r['hm_symbol']:10s} {r['space_group_it_number']:4d} "
              f"{rng:>16} {r['n_points']:6d} {r['grid_coverage_pct']:8.1f}%")

    n_full = sum(1 for r in rows if r["grid_coverage_pct"] >= 99.5)
    print(f"\n{n_full}/{len(rows)} patterns cover the full 5-90 deg model input; the rest are "
          f"flat-extrapolated outside their measured window.")

    if args.check:
        print("\n--check: nothing written.")
        return

    pattern_dir = args.out_dir / "patterns"
    pattern_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        shutil.copyfile(REPO / r["source_file"], pattern_dir / r["filename"])

    labels_path = args.out_dir / "labels.csv"
    with open(labels_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nwrote {len(rows)} patterns to {pattern_dir}")
    print(f"wrote {labels_path}")


if __name__ == "__main__":
    main()
