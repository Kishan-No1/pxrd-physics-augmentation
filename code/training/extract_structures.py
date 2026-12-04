#!/usr/bin/env python3
"""Extract per-structure crystallography from the clean JSON records into one parquet.

The 10,824-point diffractograms are left out: they are already in
patterns_f16_papersplit.npy (row order = patterns_f16_papersplit.order.parquet),
which is also the exact input the augmentation generator reads. What this file
adds is everything else a new model might use: Hermann-Mauguin symbol, cell,
composition, asymmetric-unit coordinates, and the simulation settings.

    python3 training/extract_structures.py
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def _one(job):
    cod_id, json_root = job
    d = json.loads((Path(json_root) / cod_id[0] / f"{cod_id}.json").read_text())
    cell, dg, prov = d["cell_parameters"], d["diffractogram"], d.get("provenance", {})
    src = d.get("source_path", "")
    return {
        "cod_id": cod_id,
        "hm_symbol": d["space_group"]["hm_symbol"],
        "it_number": d["space_group"]["it_number"],
        **{k: cell[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")},
        "chemical_formula_sum": d["chemical_formula_sum"],
        "atom_types": json.dumps(d["atom_types"]),
        "atomic_content": json.dumps(d["atomic_content"]),
        "n_atoms_asymmetric_unit": d["n_atoms_asymmetric_unit"],
        "atomic_coordinates": json.dumps(d["atomic_coordinates"]),
        "source_cif": "cif/" + src.split("/cif/", 1)[1] if "/cif/" in src else src,
        "wavelength_angstrom": dg["wavelength_angstrom"],
        "peak_width_deg": dg["peak_width_deg"],
        "n_points": dg["n_points"],
        "two_theta_min": dg["two_theta_deg"][0],
        "two_theta_max": dg["two_theta_deg"][-1],
        "cif_parser": prov.get("cif_parser"),
        "xrd_simulator": prov.get("xrd_simulator"),
        "pipeline_version": prov.get("pipeline_version"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=Path, default=REPO / "training/output/folds_papersplit.parquet")
    ap.add_argument("--json-root", type=Path, default=REPO / "preprocessing/output/json")
    ap.add_argument("--out", type=Path, default=REPO / "training/output/structures_papersplit.parquet")
    ap.add_argument("--grid-out", type=Path, default=REPO / "training/output/two_theta_grid_10824.npy")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    folds = pd.read_parquet(args.folds, columns=["cod_id", "sg_number", "split"])
    ids = folds.cod_id.astype(str).tolist()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_one, [(i, str(args.json_root)) for i in ids], chunksize=256))
    df = pd.DataFrame(rows).merge(folds.astype({"cod_id": str}), on="cod_id", how="left")
    mismatch = int((df.it_number != df.sg_number).sum())
    grids = df[["n_points", "two_theta_min", "two_theta_max"]].drop_duplicates()
    print(f"{len(df):,} structures; label mismatches vs fold table: {mismatch}; distinct 2theta grids: {len(grids)}")
    if mismatch:
        raise SystemExit("space-group labels disagree with the fold table")
    df.drop(columns="sg_number").to_parquet(args.out, index=False)
    first = json.loads((args.json_root / ids[0][0] / f"{ids[0]}.json").read_text())
    np.save(args.grid_out, np.asarray(first["diffractogram"]["two_theta_deg"], dtype=np.float64))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB) and {args.grid_out}")


if __name__ == "__main__":
    main()
