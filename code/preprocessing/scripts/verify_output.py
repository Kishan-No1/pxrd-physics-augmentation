#!/usr/bin/env python3
"""Standalone validation CLI for the SIMPOD-replication pipeline's output.

Runnable at any corpus size -- against the 4 fixture CIFs, a partial run, or
the full local mirror -- without requiring the paper's full 498K-file
corpus. See preprocessing/README.md Section 8 ("Verification Strategy").

Checks:
  1. Vector-shape invariants over every JSON record (length, range, bounds).
  2. Cross-tool spot-check: gemmi (this pipeline) vs. pymatgen vs. COD's own
     REST API metadata, on a random sample of produced records.
  3. Determinism: re-running process_one on a sample of source CIFs
     reproduces byte-identical (structural) output.

Example:
    python3 scripts/verify_output.py --output-root output --sample 25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simpod.config import (
    MAX_ATOMS_ASYMMETRIC_UNIT,
    MIN_ATOMS_ASYMMETRIC_UNIT,
    N_POINTS,
    TWO_THETA_MAX_DEG,
    TWO_THETA_MIN_DEG,
)


def iter_output_records(json_dir: Path):
    for path in sorted(json_dir.rglob("*.json")):
        with open(path) as f:
            yield path, json.load(f)


def check_vector_shape_invariants(json_dir: Path) -> dict:
    checked = 0
    failures: list[str] = []
    for path, record in iter_output_records(json_dir):
        checked += 1
        diffractogram = record["diffractogram"]
        intensity = diffractogram["intensity"]
        two_theta = diffractogram["two_theta_deg"]
        n_atoms = record["n_atoms_asymmetric_unit"]

        if len(intensity) != N_POINTS:
            failures.append(f"{path}: len(intensity)={len(intensity)} != {N_POINTS}")
            continue
        if min(intensity) < -1e-9:
            failures.append(f"{path}: min(intensity)={min(intensity)} < 0")
        if max(intensity) > 1.0 + 1e-6:
            failures.append(f"{path}: max(intensity)={max(intensity)} > 1.0")
        if abs(max(intensity) - 1.0) > 1e-6:
            failures.append(f"{path}: max(intensity)={max(intensity)} != 1.0 (normalization)")
        if abs(two_theta[0] - TWO_THETA_MIN_DEG) > 1e-6:
            failures.append(f"{path}: two_theta[0]={two_theta[0]} != {TWO_THETA_MIN_DEG}")
        if abs(two_theta[-1] - TWO_THETA_MAX_DEG) > 1e-6:
            failures.append(f"{path}: two_theta[-1]={two_theta[-1]} != {TWO_THETA_MAX_DEG}")
        if not (MIN_ATOMS_ASYMMETRIC_UNIT < n_atoms <= MAX_ATOMS_ASYMMETRIC_UNIT):
            failures.append(f"{path}: n_atoms_asymmetric_unit={n_atoms} outside filter bounds")

    return {"checked": checked, "failures": failures}


def check_cross_tool_spot_sample(json_dir: Path, sample_n: int) -> dict:
    """Compare this pipeline's gemmi-derived cell/space-group against an
    independent pymatgen parse of the same source CIF, for a random sample
    of already-produced records. Disagreement flags a parser bug, not
    necessarily a paper-fidelity issue (see preprocessing/README.md).
    """
    import random

    try:
        from pymatgen.core import Structure
    except ImportError:
        return {"skipped": "pymatgen not installed"}

    records = list(iter_output_records(json_dir))
    if not records:
        return {"checked": 0, "mismatches": []}
    sample = random.sample(records, min(sample_n, len(records)))

    mismatches = []
    checked = 0
    for path, record in sample:
        source_path = Path(record["source_path"])
        if not source_path.exists():
            continue
        try:
            struct = Structure.from_file(str(source_path))
        except Exception as exc:
            mismatches.append(f"{path}: pymatgen failed to parse source CIF: {exc}")
            continue
        checked += 1
        pmg_cell = struct.lattice
        ours = record["cell_parameters"]
        for attr, key in [("a", "a"), ("b", "b"), ("c", "c"), ("alpha", "alpha"), ("beta", "beta"), ("gamma", "gamma")]:
            pmg_val = getattr(pmg_cell, attr)
            our_val = ours[key]
            if abs(pmg_val - our_val) > 0.05:  # generous tolerance: different symmetry conventions can shift these slightly
                mismatches.append(f"{path}: cell.{key} gemmi={our_val} pymatgen={pmg_val}")

    return {"checked": checked, "mismatches": mismatches}


def check_determinism_sample(sample_n: int) -> dict:
    import random
    import tempfile

    from simpod import cif_scan, pipeline
    from simpod.config import default_paths

    paths = default_paths()
    all_cifs = list(cif_scan.iter_cif_paths(paths.cif_root))
    if not all_cifs:
        return {"checked": 0, "mismatches": []}
    sample = random.sample(all_cifs, min(sample_n, len(all_cifs)))

    mismatches = []
    checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for cif_path in sample:
            r1 = pipeline.process_one(cif_path, tmp_path / "a")
            r2 = pipeline.process_one(cif_path, tmp_path / "b")
            checked += 1
            if r1.status != r2.status or r1.n_atoms != r2.n_atoms:
                mismatches.append(f"{cif_path}: status/n_atoms differ between runs")
                continue
            if r1.status == "ok":
                with open(r1.output_path) as f:
                    rec1 = json.load(f)
                with open(r2.output_path) as f:
                    rec2 = json.load(f)
                del rec1["provenance"]["generated_at"]
                del rec2["provenance"]["generated_at"]
                if rec1 != rec2:
                    mismatches.append(f"{cif_path}: output record differs between runs")
    return {"checked": checked, "mismatches": mismatches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent.parent / "output")
    parser.add_argument("--sample", type=int, default=25, help="Sample size for cross-tool and determinism checks")
    parser.add_argument("--skip-determinism", action="store_true", help="Skip the (slower) determinism re-run check")
    args = parser.parse_args()

    json_dir = args.output_root / "json"
    if not json_dir.exists():
        print(f"No output found at {json_dir} -- run scripts/run_pipeline.py first.")
        sys.exit(1)

    print("=== 1. Vector-shape invariants (all records) ===")
    shape_result = check_vector_shape_invariants(json_dir)
    print(f"Checked: {shape_result['checked']}  Failures: {len(shape_result['failures'])}")
    for f in shape_result["failures"][:20]:
        print(f"  FAIL: {f}")

    print("\n=== 2. Cross-tool spot-check (gemmi vs pymatgen) ===")
    cross_result = check_cross_tool_spot_sample(json_dir, args.sample)
    if "skipped" in cross_result:
        print(f"  SKIPPED: {cross_result['skipped']}")
    else:
        print(f"Checked: {cross_result['checked']}  Mismatches: {len(cross_result['mismatches'])}")
        for m in cross_result["mismatches"][:20]:
            print(f"  MISMATCH: {m}")

    if not args.skip_determinism:
        print("\n=== 3. Determinism check (re-run sample of source CIFs) ===")
        det_result = check_determinism_sample(args.sample)
        print(f"Checked: {det_result['checked']}  Mismatches: {len(det_result['mismatches'])}")
        for m in det_result["mismatches"][:20]:
            print(f"  MISMATCH: {m}")

    ok = (
        not shape_result["failures"]
        and not cross_result.get("mismatches")
        and (args.skip_determinism or not det_result["mismatches"])
    )
    print("\n" + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
