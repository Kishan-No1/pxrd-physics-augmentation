#!/usr/bin/env python3
"""UNREGISTERED exploratory analysis, Tier 2 item 7 of RESULTS_AUDIT_PLAN.md (2026-11-21).

How novel is the H2-out stratum? 317 of its 327 patterns have no structure, so twin level "none" means that no fold-0
or fold-1 entry shares the pattern's reduced formula AND space group. A stricter, structure-type proxy that ignores
the chemical elements: no fold-0 entry with the same anonymized formula (e.g. ABC3) and the same space group
("type-novel"), and the strictest, no fold-0 entry with the same anonymized formula at all ("stoichiometry-novel").
Also: the H2-out vs rest comparison within RRUFF only, since the none stratum is 97% RRUFF.

Run from JAC/:  cohort/.venv/bin/python -I training/exploratory_novelty.py   (pymatgen lives in the cohort venv)
"""
from __future__ import annotations

import csv
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COH = ROOT / "real_data_external/cohort/labels"
PRED = ROOT / "real_data_external/predictions"
OUT = ROOT / "real_data_external/analysis_unregistered"
rng = np.random.default_rng(7)


def anon(formula: str):
    from pymatgen.core import Composition
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = Composition(formula.replace("_", ""))
            return c.anonymized_formula if len(c) else None
    except Exception:
        return None


def main() -> None:
    for line in (PRED / "SHA256SUMS").read_text().splitlines():
        h, n = line.split(maxsplit=1)
        if n.startswith("primary/") and n.endswith(".csv") and ("psaug521" in n or "psclean521" in n):
            if hashlib.sha256((PRED / n).read_bytes()).hexdigest() != h:
                raise SystemExit(f"hash mismatch {n}")
    folds = pd.read_parquet(ROOT / "training/output/folds_papersplit.parquet", columns=["formula", "sg_number", "split"])
    f0 = folds[folds.split == "fold0"]
    cache = {}
    keys_sg, keys_any = set(), set()
    for fm, sg in zip(f0.formula, f0.sg_number):
        if fm not in cache:
            cache[fm] = anon(fm)
        a = cache[fm]
        if a:
            keys_sg.add((a, int(sg))); keys_any.add(a)
    meta = {r["pattern_id"]: r for r in csv.DictReader(open(COH / "metadata.csv"))}
    y = {r["pattern_id"]: int(r["space_group_it_number"]) for r in csv.DictReader(open(COH / "labels.csv"))}
    tw = {r["pattern_id"]: r["twin_level"] for r in csv.DictReader(open(COH / "twin_levels.csv"))}
    P = sorted(i for i, m in meta.items() if m["in_P"] == "True")
    none = [i for i in P if tw[i] == "none"]
    cls = {}
    for i in none:
        a = anon(meta[i]["reduced_formula"] or meta[i]["formula_text"] or "")
        cls[i] = "unparsed" if a is None else ("stoichiometry-novel" if a not in keys_any else
                                               ("type-novel" if (a, y[i]) not in keys_sg else "type-seen"))

    def hits(t, ids):
        R = {r["pattern_id"]: [int(r[f"pred{k}"]) for k in range(1, 6)] for r in csv.DictReader(open(PRED / "primary" / f"{t}.csv"))}
        return np.array([int(y[i] in R[i]) for i in ids], float)

    def delta(ids):
        if not ids:
            return None
        sfx = lambda s: "" if s == 0 else f"_s{s}"  # noqa: E731
        x = np.mean([hits(f"psaug521_fold0{sfx(s)}", ids) - hits(f"psclean521_fold0{sfx(s)}", ids) for s in range(5)], 0)
        cl = np.mean([hits(f"psclean521_fold0{sfx(s)}", ids) for s in range(5)])
        ag = np.mean([hits(f"psaug521_fold0{sfx(s)}", ids) for s in range(5)])
        m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        return {"n": len(ids), "clean_top5": float(cl), "aug_top5": float(ag), "delta": float(x.mean()),
                "ci": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}

    res = {"note": "UNREGISTERED exploratory (2026-11-21). Anonymized formula ignores elements (ABC3 etc.).",
           "none_with_structure": sum(meta[i]["has_structure"] == "True" for i in none),
           "classes": {k: sum(v == k for v in cls.values()) for k in sorted(set(cls.values()))},
           "all_none": delta(none),
           "type_novel_or_stricter": delta([i for i in none if cls[i] in ("type-novel", "stoichiometry-novel")]),
           "stoichiometry_novel": delta([i for i in none if cls[i] == "stoichiometry-novel"]),
           "type_seen": delta([i for i in none if cls[i] == "type-seen"])}
    rr = [i for i in P if meta[i]["source"] == "rruff"]
    res["within_rruff"] = {"none": delta([i for i in rr if tw[i] == "none"]), "rest": delta([i for i in rr if tw[i] != "none"])}
    op = [i for i in P if meta[i]["source"] == "opxrd"]
    res["within_opxrd"] = {"none": delta([i for i in op if tw[i] == "none"]), "rest": delta([i for i in op if tw[i] != "none"])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "novelty.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
