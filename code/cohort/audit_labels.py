#!/usr/bin/env python3
"""Label audit (pre-registration §6.4): the 30 sampled included patterns are checked against their
source records, by code paths independent of the builder's label route.

    cohort/.venv/bin/python cohort/audit_labels.py --build real_data_external/cohort

- RRUFF: the sample's DIF file is re-read from DIF.zip (matched by the file-name ID), its
  SPACE GROUP line is converted with gemmi directly, and the DIF's mineral name is compared with
  the XY file's.
- opXRD: the original JSON is re-read, and the space group is computed from the stated lattice and
  atom sites with spglib called directly (symprec 0.05 Å, between the builder's two tolerances).
  As an outside check, the structure is looked up among the COD entries of SIMPOD (all splits) by
  reduced formula and StructureMatcher; when found, COD's own space group is compared too.

label_correct = 1 when every available check agrees with the cohort label, else 0. Writes
labels/label_audit_result.csv and refreshes labels/SHA256SUMS.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JAC = HERE.parent
sys.path.insert(0, str(HERE))
import sources as src  # noqa: E402  (only for the xrdpattern JSON decoding helpers)

SG_LINE = re.compile(r"^\s*SPACE GROUP:\s*(.+?)\s*$", re.M)


def gemmi_number(symbol: str) -> int | None:
    import gemmi
    s = symbol.replace("_", "").split(":")[0].strip()
    g = gemmi.find_spacegroup_by_name(s)
    return int(g.number) if g is not None else None


def audit_rruff(row: dict, rruff_dir: Path) -> dict:
    rid = row["source_id"].split("!")[-1].split("__")[1]
    with zipfile.ZipFile(rruff_dir / "DIF.zip") as z:
        names = [n for n in z.namelist() if f"__{rid}__" in n and n.endswith(".txt")]
        if not names:
            return {"check": f"no DIF file for {rid}", "source_value": "", "label_correct": 0}
        texts = [z.read(n).decode("utf-8", "replace") for n in names]
    symbols = sorted({m.group(1).split()[0] for t in texts for m in [SG_LINE.search(t)] if m})
    numbers = sorted({gemmi_number(s) for s in symbols} - {None})
    dif_name = texts[0].strip().splitlines()[0].strip()
    name_ok = dif_name.lower() == (row["mineral_name"] or "").strip().lower()
    # The label is the space group; a mineral-name difference between the XY and DIF files of one
    # sample ID (e.g. a renamed species) is recorded as a note, not as a label error.
    ok = numbers == [int(row["label"])]
    return {"check": f"DIF {names[0].split('__')[0]} ({len(names)} file); mineral name {'matches' if name_ok else 'differs (note): DIF says ' + dif_name}",
            "source_value": f"{'/'.join(symbols)} -> {numbers}", "label_correct": int(ok)}


def opxrd_structure(row: dict, opxrd_dir: Path):
    member = row["source_id"].split("!")[-1]
    with zipfile.ZipFile(opxrd_dir / "opxrd.zip") as z:
        d = src._decode(json.loads(z.read(member)))
    lab = src._decode(d.get("label") or d.get("powder_experiment"))
    phase = src._decode(src._decode(lab["phases"])[0])
    return src._structure(phase)


def audit_opxrd(row: dict, opxrd_dir: Path, cod_index: dict, matcher) -> dict:
    import spglib
    s = opxrd_structure(row, opxrd_dir)
    if s is None:
        return {"check": "structure unreadable", "source_value": "", "label_correct": 0}
    s = s.copy()
    s.remove_oxidation_states()
    ordered = s.copy()
    # spglib needs one type per site: a disordered site gets a type for its species mix.
    kinds = {}
    types = [kinds.setdefault(site.species.formula, len(kinds) + 1) for site in ordered]
    ds = spglib.get_symmetry_dataset((ordered.lattice.matrix, ordered.frac_coords, types), symprec=0.05,
                                     angle_tolerance=5.0)
    n_spg = int(ds.number) if ds is not None else None
    checks, ok = [f"spglib {n_spg}"], n_spg == int(row["label"])
    cod = None
    for e in cod_index.get(s.composition.reduced_formula, []):
        try:
            from pymatgen.io.cif import CifParser
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fs = CifParser(JAC / e["source_cif"]).parse_structures(primitive=False)[0]
            fs.remove_oxidation_states()
            if matcher.fit(s, fs):
                cod = e
                break
        except Exception:
            continue
    if cod:
        checks.append(f"COD {cod['cod_id']} ({cod['split']}) {cod['it_number']}")
        ok = ok and cod["it_number"] == int(row["label"])
    else:
        checks.append("no COD entry in SIMPOD matched")
    return {"check": "; ".join(checks), "source_value": str(n_spg), "label_correct": int(ok)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--in-dir", type=Path, default=JAC / "real_data_external")
    ap.add_argument("--structures", type=Path, default=JAC / "training/output/structures_papersplit.parquet")
    args = ap.parse_args()
    import pandas as pd
    from pymatgen.analysis.structure_matcher import StructureMatcher
    import labels as lb

    lab = args.build / "labels"
    sample = list(csv.DictReader(open(lab / "label_audit_sample.csv")))
    df = pd.read_parquet(args.structures, columns=["cod_id", "it_number", "chemical_formula_sum", "source_cif", "split"])
    need = set()
    for r in sample:
        if r["source"] == "opxrd":
            s = opxrd_structure(r, args.in_dir / "opxrd")
            if s is not None:
                need.add(s.composition.reduced_formula)
    cod_index: dict[str, list[dict]] = {}
    for cod_id, sg, formula, cif, split in zip(df.cod_id, df.it_number, df.chemical_formula_sum, df.source_cif, df.split):
        red = lb.reduced_formula(formula)
        if red in need:
            cod_index.setdefault(red, []).append({"cod_id": str(cod_id), "it_number": int(sg), "source_cif": cif, "split": split})
    matcher = StructureMatcher()
    out = []
    for r in sample:
        res = (audit_rruff(r, args.in_dir / "rruff") if r["source"] == "rruff"
               else audit_opxrd(r, args.in_dir / "opxrd", cod_index, matcher))
        out.append({"pattern_id": r["pattern_id"], "source": r["source"], "label": r["label"],
                    "label_route": r["label_route"], **res})
    with open(lab / "label_audit_result.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(lab).as_posix()}"
             for p in sorted(lab.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (lab / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    wrong = [o for o in out if not o["label_correct"]]
    print(json.dumps({"audited": len(out), "errors": len(wrong),
                      "by_source": {s: sum(1 for o in out if o["source"] == s) for s in ("rruff", "opxrd")},
                      "with_cod_check": sum(1 for o in out if o["check"].count("COD ") and "no COD" not in o["check"]),
                      "errors_detail": [{k: o[k] for k in ("pattern_id", "label", "source_value", "check")} for o in wrong]},
                     indent=2))


if __name__ == "__main__":
    main()
