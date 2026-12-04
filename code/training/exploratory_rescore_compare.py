#!/usr/bin/env python3
"""Compare the UNREGISTERED rescoring variants (broaden, ka2) with the registered primary predictions on P.
Run from JAC/:  .venv/bin/python -I training/exploratory_rescore_compare.py"""
import csv, hashlib, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
COH = ROOT / "real_data_external/cohort/labels"
meta = {r["pattern_id"]: r for r in csv.DictReader(open(COH / "metadata.csv"))}
y = {r["pattern_id"]: int(r["space_group_it_number"]) for r in csv.DictReader(open(COH / "labels.csv"))}
P = sorted(i for i, m in meta.items() if m["in_P"] == "True")
fw = {r["pattern_id"]: float(r["fwhm_deg"]) if r["fwhm_deg"] else np.nan for r in
      csv.DictReader(open(ROOT / "real_data_external/analysis_exploratory/cohort_stats/per_pattern.csv"))}
rng = np.random.default_rng(3)
def hits(d, t, ids):
    R = {r["pattern_id"]: [int(r[f"pred{k}"]) for k in range(1, 6)] for r in csv.DictReader(open(d / f"{t}.csv"))}
    return np.array([[int(y[i] == R[i][0]), int(y[i] in R[i])] for i in ids], float)
def sfx(s): return "" if s == 0 else f"_s{s}"
ARMS = {"swin_clean": lambda s: f"psclean521_fold0{sfx(s)}", "swin_aug": lambda s: f"psaug521_fold0{sfx(s)}",
        "cnn_clean": lambda s: f"cnn1d_clean_fold0_s{s}", "cnn_aug": lambda s: f"cnn1d_aug_fold0_s{s}"}
out = {"note": "UNREGISTERED exploratory rescoring (2026-11-21); P only; mean over seeds 0-4"}
subsets = {"broaden": {"all_P": P, "changed (FWHM < 0.1414 deg)": [i for i in P if fw[i] < 0.14142139159264416]},
           "ka2": {"all_P": P, "changed (Cu-native)": [i for i in P if meta[i]["cu_native"] == "True"]}}
for v, subs in subsets.items():
    d = ROOT / "real_data_external/predictions_unregistered" / v
    for line in (d / "SHA256SUMS").read_text().splitlines():
        h, n = line.split(maxsplit=1)
        assert hashlib.sha256((d / n).read_bytes()).hexdigest() == h, n
    out[v] = {}
    for sname, ids in subs.items():
        e = {"n": len(ids)}
        for arm, f in ARMS.items():
            base = np.mean([hits(ROOT / "real_data_external/predictions/primary", f(s), ids) for s in range(5)], 0)
            var = np.mean([hits(d, f(s), ids) for s in range(5)], 0)
            diff = var[:, 1] - base[:, 1]
            m = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
            e[arm] = {"registered_top1": base[:, 0].mean(), "variant_top1": var[:, 0].mean(),
                      "registered_top5": base[:, 1].mean(), "variant_top5": var[:, 1].mean(),
                      "top5_change": diff.mean(), "top5_change_ci": [np.percentile(m, 2.5), np.percentile(m, 97.5)]}
        e["swin_gain_variant"] = e["swin_aug"]["variant_top5"] - e["swin_clean"]["variant_top5"]
        e["cnn_gain_variant"] = e["cnn_aug"]["variant_top5"] - e["cnn_clean"]["variant_top5"]
        out[v][sname] = e
js = json.loads(json.dumps(out, default=float))
(ROOT / "real_data_external/analysis_unregistered/rescore.json").write_text(json.dumps(js, indent=1))
for v in ("broaden", "ka2"):
    for sname, e in js[v].items():
        print(v, sname, "n", e["n"], " | ".join(f"{a}: {100*e[a]['registered_top5']:.1f}->{100*e[a]['variant_top5']:.1f} ({100*e[a]['top5_change']:+.1f} [{100*e[a]['top5_change_ci'][0]:+.1f},{100*e[a]['top5_change_ci'][1]:+.1f}])" for a in ARMS),
              f"| gain swin {100*e['swin_gain_variant']:+.1f} cnn {100*e['cnn_gain_variant']:+.1f}")
