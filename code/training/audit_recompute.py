#!/usr/bin/env python3
"""Audit (2026-11-21): recompute the confirmatory and descriptive results with fresh, minimal code that shares nothing
with run_analysis.py / prereg_stats.py, and compare with real_data_external/analysis/results.json.

Reads the top-5 lists from the prediction CSVs (not the softmax files), labels.csv, metadata.csv and twin_levels.csv.
The original 20 are not read. Also checks that the local prediction hashes equal the ones committed for the
scoring-predictions tag (stage1_repo/preregistration/stage3/PREDICTIONS_SHA256SUMS).

Run from JAC/:  .venv/bin/python -I training/audit_recompute.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "real_data_external/predictions"
COH = ROOT / "real_data_external/cohort/labels"
R = json.loads((ROOT / "real_data_external/analysis/results.json").read_text())
rng = np.random.default_rng(1)


def rows(name):
    return {r["pattern_id"]: [int(r[f"pred{i}"]) for i in range(1, 6)] for r in csv.DictReader(open(PRED / "primary" / f"{name}.csv"))}


def sfx(s):
    return "" if s == 0 else f"_s{s}"


ARMS = {"H1": (lambda s: f"psaug521_fold0{sfx(s)}", lambda s: f"psclean521_fold0{sfx(s)}"),
        "H3a": (lambda s: f"abl_full{sfx(s)}", lambda s: f"abl_no_broadening{sfx(s)}"),
        "H3b": (lambda s: f"abl_full{sfx(s)}", lambda s: f"abl_no_background{sfx(s)}"),
        "H5": (lambda s: f"cnn1d_aug_fold0_s{s}", lambda s: f"cnn1d_clean_fold0_s{s}")}


def main() -> None:
    out = {"checks": []}
    mine = {l.split(maxsplit=1)[1]: l.split()[0] for l in (PRED / "SHA256SUMS").read_text().splitlines() if l.strip()}
    tagged = {l.split(maxsplit=1)[1]: l.split()[0] for l in
              (ROOT / "stage1_repo/preregistration/stage3/PREDICTIONS_SHA256SUMS").read_text().splitlines() if l.strip()}
    bad = [n for n in mine if hashlib.sha256((PRED / n).read_bytes()).hexdigest() != mine[n]]
    out["hashes"] = {"files": len(mine), "equal_to_tagged_list": mine == tagged, "files_not_matching_hash": bad}

    meta = {r["pattern_id"]: r for r in csv.DictReader(open(COH / "metadata.csv"))}
    y = {r["pattern_id"]: int(r["space_group_it_number"]) for r in csv.DictReader(open(COH / "labels.csv"))}
    tw = {r["pattern_id"]: r["twin_level"] for r in csv.DictReader(open(COH / "twin_levels.csv"))}
    P = sorted(i for i, m in meta.items() if m["in_P"] == "True")
    none = [i for i in P if tw[i] == "none"]
    tt = [i for i in P if tw[i] == "train-twin"]
    cu = [i for i in P if meta[i]["cu_native"] == "True"]

    def d(hyp, ids):
        a, c = ARMS[hyp]
        per = []
        for s in range(5):
            A, C = rows(a(s)), rows(c(s))
            per.append([int(y[i] in A[i]) - int(y[i] in C[i]) for i in ids])
        return np.mean(per, 0)

    def signflip(x, B=20000):
        t = lambda v: v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))  # noqa: E731
        obs = abs(t(x))
        sg = rng.choice([-1, 1], size=(B, len(x)))
        xs = sg * x
        ts = np.abs(xs.mean(1) / (xs.std(1, ddof=1) / np.sqrt(len(x))))
        return (1 + (ts >= obs).sum()) / (B + 1)

    def boot(x, B=10000):
        m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
        return np.percentile(m, [2.5, 97.5])

    ref = {"H1": R["family1"]["H1"], "H2-out": R["family1"]["H2-out"], "H3a": R["family2"]["H3a"],
           "H3b": R["family2"]["H3b"], "H5": R["family2"]["H5"], "H2-in": R["reports"]["H2-in"],
           "cu_native": R["sensitivity_H1"]["cu_native_only"]}
    for name, hyp, ids in (("H1", "H1", P), ("H2-out", "H1", none), ("H3a", "H3a", P), ("H3b", "H3b", P), ("H5", "H5", P),
                           ("H2-in", "H1", tt), ("cu_native", "H1", cu)):
        x = d(hyp, ids)
        lo, hi = boot(x)
        r = ref[name]
        e = {"n": len(ids), "estimate": float(x.mean()), "registered_estimate": r["estimate"],
             "estimate_equal": abs(x.mean() - r["estimate"]) < 1e-12, "ci_fresh": [float(lo), float(hi)],
             "ci_registered": [r["lo"], r["hi"]], "p_fresh": float(signflip(x)), "p_registered": r.get("p")}
        e["ci_close"] = abs(lo - r["lo"]) < 0.006 and abs(hi - r["hi"]) < 0.006
        out[name] = e
        out["checks"].append((name, e["estimate_equal"], e["ci_close"]))

    acc = {}
    for tagname in [f"psaug521_fold0{sfx(s)}" for s in range(5)] + [f"psclean521_fold0{sfx(s)}" for s in range(5)] + \
            [f"cnn1d_aug_fold0_s{s}" for s in range(5)] + [f"cnn1d_clean_fold0_s{s}" for s in range(5)]:
        A = rows(tagname)
        acc[tagname] = {"top1": sum(y[i] == A[i][0] for i in P), "top5": sum(y[i] in A[i] for i in P)}
    reg = R["reports"]["accuracy_P"]
    mism = []
    for k, v in acc.items():
        rr = reg.get(k)
        if rr is None:
            mism.append((k, "missing in results.json"))
            continue
        for kk in ("top1", "top5"):
            rk = rr[kk].get("k", None)
            if rk is not None and rk != v[kk]:
                mism.append((k, kk, v[kk], rk))
    out["accuracy_counts"] = {"models": len(acc), "mismatches": mism}
    prior = [14, 2, 15, 19, 4]
    out["class_prior"] = {"fresh": sum(y[i] in prior for i in P), "registered": R["reports"]["class_prior_baseline_top5"]["k"]}
    from collections import Counter
    freq = [c for c, _ in Counter(y[i] for i in P).most_common(5)]
    out["cohort_frequency"] = {"fresh": sum(y[i] in freq for i in P), "registered": R["reports"]["cohort_frequency_reference_top5"]["k"]}
    out["n"] = {"P": len(P), "none": len(none), "train_twin": len(tt), "cu_native": len(cu), "registered": R["n"]}
    ok = out["hashes"]["equal_to_tagged_list"] and not bad and all(a and b for _, a, b in out["checks"]) and not mism and \
        out["class_prior"]["fresh"] == out["class_prior"]["registered"] and \
        out["cohort_frequency"]["fresh"] == out["cohort_frequency"]["registered"]
    out["ALL_MATCH"] = bool(ok)
    dst = ROOT / "docs/journal_extension/audit"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "recompute.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
