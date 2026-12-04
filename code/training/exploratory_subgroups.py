#!/usr/bin/env python3
"""UNREGISTERED exploratory analysis (written 2026-11-20, after Stage 3; carries no confirmatory weight).

How crystallographically close are the wrong answers? For every pattern in P, every seed 0-4 and each arm
(Swin-T augmented/clean, 1D CNN augmented/clean, class-prior baseline), the top-1 prediction is put in the first
matching category:
  exact
  same lattice + Laue class   same Bravais lattice and Laue class as the truth: the same set of allowed peak
                              positions, so the groups differ only in systematic absences and intensities
  maximal relation            one is a maximal subgroup of the other (pymatgen tables), lattice or Laue class differ
                              (may cross crystal systems, so 1 - "other system" is NOT the crystal-system accuracy;
                              that is reported separately, computed directly)
  same crystal system         otherwise in the true crystal system
  other system
For top-5 misses: the share with at least one candidate of the true lattice + Laue class, and with at least one
candidate in the true crystal system. The any-index group-subgroup relation is also reported but is not a useful
"near miss" measure: P1 and P-1 are subgroups of almost every group.
Prediction files are checked against predictions/SHA256SUMS first and are only read.

Run from JAC/:  cohort/.venv/bin/python training/exploratory_subgroups.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics as st
from collections import Counter
from pathlib import Path

from pymatgen.symmetry.groups import SpaceGroup

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "real_data_external/predictions/primary"
LAB = ROOT / "real_data_external/cohort/labels"
OUT = ROOT / "real_data_external/analysis_unregistered"
SEEDS = range(5)
PRIOR = [14, 2, 15, 19, 4]          # class-prior baseline (results.json, reports.class_prior_baseline_top5)


def verify_hashes() -> None:
    checked = 0
    for line in (ROOT / "real_data_external/predictions/SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(maxsplit=1)
        if not name.startswith("primary/"):
            continue
        checked += 1
        if hashlib.sha256((PRED.parent / name).read_bytes()).hexdigest() != h:
            raise SystemExit(f"hash mismatch: {name}")
    if checked < 100:
        raise SystemExit(f"only {checked} primary files in SHA256SUMS")


GROUPS = {n: SpaceGroup.from_int_number(n) for n in range(1, 231)}
SYSTEM = {n: g.crystal_system for n, g in GROUPS.items()}
_rel: dict[tuple[int, int], bool] = {}


def related(a: int, b: int) -> bool:
    """True if a and b are distinct and one is a (proper) subgroup of the other."""
    if a == b:
        return False
    k = (min(a, b), max(a, b))
    if k not in _rel:
        ga, gb = GROUPS[a], GROUPS[b]
        _rel[k] = bool(ga.is_subgroup(gb) or gb.is_subgroup(ga))
    return _rel[k]


LAUE = {"1": "-1", "-1": "-1", "2": "2/m", "m": "2/m", "2/m": "2/m", "222": "mmm", "mm2": "mmm", "mmm": "mmm",
        "4": "4/m", "-4": "4/m", "4/m": "4/m", "422": "4/mmm", "4mm": "4/mmm", "-42m": "4/mmm", "4/mmm": "4/mmm",
        "3": "-3", "-3": "-3", "32": "-3m", "3m": "-3m", "-3m": "-3m", "6": "6/m", "-6": "6/m", "6/m": "6/m",
        "622": "6/mmm", "6mm": "6/mmm", "-6m2": "6/mmm", "6/mmm": "6/mmm", "23": "m-3", "m-3": "m-3",
        "432": "m-3m", "-43m": "m-3m", "m-3m": "m-3m"}
CENTRING = {n: {"A": "C", "B": "C"}.get(g.symbol[0], g.symbol[0]) for n, g in GROUPS.items()}
LATTICE_LAUE = {n: (SYSTEM[n] if SYSTEM[n] not in ("trigonal", "hexagonal") else "hex", CENTRING[n], LAUE[g.point_group])
                for n, g in GROUPS.items()}
_MAX = {int(k): set(v) for k, v in json.load(open(Path(__import__("pymatgen.symmetry", fromlist=["x"]).__file__).parent
                                                  / "symm_data.json"))["maximal_subgroups"].items()}


def maximal(a: int, b: int) -> bool:
    return a != b and (a in _MAX[b] or b in _MAX[a])


def tag(arm: str, s: int) -> str:
    if arm.startswith("cnn1d"):
        return f"{arm}_fold0_s{s}"
    return f"{arm}_fold0" + ("" if s == 0 else f"_s{s}")


def read_preds(name: str) -> dict[str, list[int]]:
    with open(PRED / f"{name}.csv") as f:
        return {r["pattern_id"]: [int(r[f"pred{i}"]) for i in range(1, 6)] for r in csv.DictReader(f)}


CATS = ("exact", "same_lattice_laue", "maximal_relation", "same_system", "other_system")


def summarize(P: list[str], truth: dict[str, int], preds: dict[str, list[int]]) -> dict:
    top1 = Counter()
    miss = ll5 = sys5 = 0
    anyrel = 0
    for i in P:
        t, p = truth[i], preds[i]
        if p[0] == t:
            top1["exact"] += 1
        elif LATTICE_LAUE[p[0]] == LATTICE_LAUE[t]:
            top1["same_lattice_laue"] += 1
        elif maximal(p[0], t):
            top1["maximal_relation"] += 1
        elif SYSTEM[p[0]] == SYSTEM[t]:
            top1["same_system"] += 1
        else:
            top1["other_system"] += 1
        anyrel += p[0] != t and related(p[0], t)
        top1["_system"] += SYSTEM[p[0]] == SYSTEM[t]
        if t not in p:
            miss += 1
            ll5 += any(LATTICE_LAUE[q] == LATTICE_LAUE[t] for q in p)
            sys5 += any(SYSTEM[q] == SYSTEM[t] for q in p)
    n = len(P)
    return {"n": n, "top1": {k: top1[k] / n for k in CATS}, "top1_any_index_related": anyrel / n,
            "top1_same_system_any": top1["_system"] / n,
            "top5_misses": miss, "misses_with_lattice_laue_candidate": ll5 / miss if miss else None,
            "misses_with_same_system_candidate": sys5 / miss if miss else None}


def main() -> None:
    verify_hashes()
    meta = {r["pattern_id"]: r for r in csv.DictReader(open(LAB / "metadata.csv"))}
    truth = {r["pattern_id"]: int(r["space_group_it_number"]) for r in csv.DictReader(open(LAB / "labels.csv"))}
    P = sorted(i for i, m in meta.items() if m["in_P"] == "True")
    arms = {"Swin-T augmented": "psaug521", "Swin-T clean": "psclean521",
            "1D CNN augmented": "cnn1d_aug", "1D CNN clean": "cnn1d_clean"}
    res: dict = {"note": "UNREGISTERED exploratory analysis written after Stage 3; no confirmatory weight.",
                 "n_P": len(P), "relation_source": "pymatgen maximal-subgroup tables (any index, either direction)"}
    for label, arm in arms.items():
        per_seed = [summarize(P, truth, read_preds(tag(arm, s))) for s in SEEDS]
        res[label] = {
            "top1": {k: st.mean(d["top1"][k] for d in per_seed) for k in per_seed[0]["top1"]},
            "top1_any_index_related": st.mean(d["top1_any_index_related"] for d in per_seed),
            "top1_same_system_any": st.mean(d["top1_same_system_any"] for d in per_seed),
            "misses_with_lattice_laue_candidate": st.mean(d["misses_with_lattice_laue_candidate"] for d in per_seed),
            "misses_with_same_system_candidate": st.mean(d["misses_with_same_system_candidate"] for d in per_seed),
            "top5_miss_rate": st.mean(d["top5_misses"] / d["n"] for d in per_seed),
            "per_seed": per_seed}
    res["class-prior baseline"] = summarize(P, truth, {i: PRIOR for i in P})
    # chance references over P: a uniformly random other group shares the true lattice + Laue class / is related
    res["uniform_random_lattice_laue_rate"] = st.mean(
        sum(LATTICE_LAUE[g] == LATTICE_LAUE[truth[i]] for g in range(1, 231) if g != truth[i]) / 229 for i in P)
    res["uniform_random_any_index_related_rate"] = st.mean(
        sum(related(g, truth[i]) for g in range(1, 231)) / 229 for i in P)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "subgroups.json").write_text(json.dumps(res, indent=1))
    lines = ["# Wrong answers and group-subgroup relations (UNREGISTERED, exploratory)", "",
             f"P, n = {len(P)}; seeds 0-4 averaged; relations from pymatgen maximal-subgroup tables.", "",
             "Top-1 prediction, first matching category (share of P):", "",
             "| Arm | exact | same lattice + Laue class | maximal sub/supergroup | same crystal system | other system | "
             "top-5 misses with a same lattice + Laue candidate | top-5 misses with a same-system candidate |",
             "|---|---|---|---|---|---|---|---|"]
    for label in list(arms) + ["class-prior baseline"]:
        d = res[label]
        t = d["top1"]
        lines.append(f"| {label} | " + " | ".join(f"{100*t[k]:.1f}%" for k in CATS) + " | "
                     f"{100*d['misses_with_lattice_laue_candidate']:.1f}% | {100*d['misses_with_same_system_candidate']:.1f}% |")
    lines += ["", f"Chance references (mean over P): a uniformly random other space group shares the true lattice + Laue "
                  f"class {100*res['uniform_random_lattice_laue_rate']:.1f}% of the time and is group-subgroup related at "
                  f"any index {100*res['uniform_random_any_index_related_rate']:.1f}% of the time (not a useful near-miss "
                  f"measure: P1 and P-1 are subgroups of almost every group).",
              "", "Top-1 in the true crystal system (computed directly): " + "; ".join(
                  f"{lab} {100*res[lab]['top1_same_system_any']:.1f}%" for lab in list(arms) + ["class-prior baseline"]),
              "", "Top-1 group-subgroup related at any index (share of P): " + "; ".join(
                  f"{lab} {100*res[lab]['top1_any_index_related']:.1f}%" for lab in list(arms) + ["class-prior baseline"])]
    (OUT / "subgroups.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
