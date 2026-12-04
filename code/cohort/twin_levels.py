#!/usr/bin/env python3
"""Twin levels of the cohort against the fold-0 models' training data (pre-registration §6.6).

Run from cod/ with the cohort environment, after build_cohort.py build:

    cohort/.venv/bin/python cohort/twin_levels.py --build real_data_external/cohort

Levels, checked in this order for every cohort pattern:
- train-twin: the pattern's COD ID is a fold-0 row, or its structure matches a fold-0 structure
  with the same reduced formula under pymatgen's StructureMatcher (default tolerances);
- val-twin: the same tests match only fold-1 structures;
- ambiguous: no structure is available but a fold-0 or fold-1 entry has the same reduced formula
  and space group; or the composition cannot be reduced (solid solution, partial occupancy) and
  so cannot be matched. Every opXRD CNRS pattern (extracted from COD) is at least ambiguous;
- none: no match at any level.

A pattern that has a structure is decided by StructureMatcher; a formula-only match does not
make it ambiguous. Fold structures come from training/output/structures_papersplit.parquet
(cell and asymmetric unit) through their source CIF in cod/cif/, parsed by pymatgen.

Writes <build>/labels/twin_levels.csv and adds it to labels/SHA256SUMS. Amendment A item (b).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
COD = HERE.parent
sys.path.insert(0, str(HERE))
import labels as lb  # noqa: E402

DEFAULT_STRUCTURES = COD / "training/output/structures_papersplit.parquet"
FOLD_LEVEL = {"fold0": "train-twin", "fold1": "val-twin"}


def fold_index(path: Path) -> dict[str, list[dict]]:
    """reduced formula -> fold-0/fold-1 entries (cod_id, it_number, split, source_cif)."""
    import pandas as pd
    df = pd.read_parquet(path, columns=["cod_id", "it_number", "chemical_formula_sum", "source_cif", "split"])
    df = df[df.split.isin(FOLD_LEVEL)]
    index: dict[str, list[dict]] = defaultdict(list)
    cache: dict[str, str | None] = {}
    for cod_id, sg, formula, cif, split in zip(df.cod_id, df.it_number, df.chemical_formula_sum, df.source_cif, df.split):
        if formula not in cache:
            cache[formula] = lb.reduced_formula(formula)
        red = cache[formula]
        if red:
            index[red].append({"cod_id": str(cod_id), "it_number": int(sg), "split": split, "source_cif": cif})
    return index


def load_fold_structure(entry: dict, cif_root: Path, cache: dict):
    key = entry["cod_id"]
    if key not in cache:
        try:
            from pymatgen.io.cif import CifParser
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = CifParser(cif_root / entry["source_cif"]).parse_structures(primitive=False)[0]
                s.remove_oxidation_states()   # compare elements only (§12, 2026-11-13)
                cache[key] = s
        except Exception:
            cache[key] = None
    return cache[key]


def decide(row: dict, structure, index: dict, cod_split: dict, cif_root: Path, cache: dict, matcher) -> tuple[str, str]:
    """(level, evidence) for one cohort pattern."""
    split = cod_split.get(row["cod_id"] or "")
    if split in FOLD_LEVEL and split == "fold0":
        return "train-twin", f"COD ID {row['cod_id']} is a fold-0 row"
    formula = row["reduced_formula"] or None
    label = int(row["label"])
    is_cnrs = "CNRS" in (row["contributor"] or "").upper()
    if structure is not None:
        # The released opXRD structures carry explicit zero charges (Cs0+), the fold CIFs plain
        # elements (Cs); StructureMatcher's default comparator treats those as different species,
        # so oxidation states are removed on both sides before matching (§12, 2026-11-13).
        structure = structure.copy()
        structure.remove_oxidation_states()
        formula = structure.composition.reduced_formula
        hits = {"fold0": None, "fold1": None}
        for entry in index.get(formula, []):
            if hits[entry["split"]]:
                continue
            fold_s = load_fold_structure(entry, cif_root, cache)
            if fold_s is not None and matcher.fit(structure, fold_s):
                hits[entry["split"]] = entry["cod_id"]
            if hits["fold0"]:
                break
        if hits["fold0"]:
            return "train-twin", f"StructureMatcher match to fold-0 COD {hits['fold0']}"
        if hits["fold1"] or split == "fold1":
            return "val-twin", f"match to fold-1 COD {hits['fold1'] or row['cod_id']}"
        return ("ambiguous", "CNRS (extracted from COD): never none") if is_cnrs else ("none", "no structure match")
    if split == "fold1":
        return "val-twin", f"COD ID {row['cod_id']} is a fold-1 row"
    if formula is None:
        return "ambiguous", "composition cannot be reduced (solid solution or partial occupancy)"
    same = [e for e in index.get(formula, []) if e["it_number"] == label]
    if same:
        return "ambiguous", f"formula and space group match {len(same)} fold entries; no structure to compare"
    if is_cnrs:
        return "ambiguous", "CNRS (extracted from COD): never none"
    return "none", "no formula-and-space-group match, no structure"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", type=Path, required=True, help="the build_cohort.py output folder")
    ap.add_argument("--structures", type=Path, default=DEFAULT_STRUCTURES)
    ap.add_argument("--cif-root", type=Path, default=COD)
    args = ap.parse_args()
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    lab = args.build / "labels"
    with open(lab / "labels.csv") as f:
        labels = {r["pattern_id"]: int(r["space_group_it_number"]) for r in csv.DictReader(f)}
    with open(lab / "metadata.csv") as f:
        meta = list(csv.DictReader(f))
    index = fold_index(args.structures)
    cod_split = {e["cod_id"]: e["split"] for entries in index.values() for e in entries}
    matcher, cache, rows = StructureMatcher(), {}, []
    for r in meta:
        r = {**r, "label": labels[r["pattern_id"]]}
        sp = lab / "structures" / f"{r['pattern_id']}.json"
        structure = Structure.from_dict(json.loads(sp.read_text())) if sp.exists() else None
        level, evidence = decide(r, structure, index, cod_split, args.cif_root, cache, matcher)
        rows.append({"pattern_id": r["pattern_id"], "twin_level": level, "evidence": evidence,
                     "in_P": r["in_P"], "cluster_id": r["cluster_id"]})
    with open(lab / "twin_levels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["pattern_id", "twin_level"])
        w.writeheader()
        w.writerows(rows)
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(lab).as_posix()}"
             for p in sorted(lab.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (lab / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    counts = Counter(r["twin_level"] for r in rows)
    counts_p = Counter(r["twin_level"] for r in rows if r["in_P"] == "True")
    print(json.dumps({"all": dict(counts), "P": dict(counts_p)}, indent=2))


if __name__ == "__main__":
    main()
