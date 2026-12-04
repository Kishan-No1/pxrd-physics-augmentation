"""Planted-effect prediction folders in score_cohort.py's CSV format, for Amendment A item (d):
analysis outputs on simulated mock cohorts. No model is run and no measured pattern is read.
Written 2026-11-16 (D-39) from the Nov 15 rehearsal helper; zlib.crc32 replaces Python's
randomized hash() so every output is reproducible.

    python fake_preds.py BUILD OUT DELTA_PP --o20-labels CSV --models CSV [--seeds 0,1,2,3,4] [--no-1d]
"""
import argparse
import csv
import hashlib
import zlib
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("build", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("delta_pp", type=float)
ap.add_argument("--o20-labels", type=Path, required=True)
ap.add_argument("--models", type=Path, required=True)
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--no-1d", action="store_true")
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
labels = {r["pattern_id"]: int(r["space_group_it_number"]) for r in csv.DictReader(open(a.build / "labels/labels.csv"))}
labels.update({f"O-{Path(r['filename']).stem}": int(r["space_group_it_number"]) for r in csv.DictReader(open(a.o20_labels))})
ids = sorted(labels)
models = list(csv.DictReader(open(a.models)))
rng = np.random.default_rng(1)
base = {i: rng.random() for i in ids}          # pattern difficulty, shared across models
a.out.mkdir(parents=True)


def preds(label, correct, r):
    others = [c for c in r.permutation(np.arange(1, 231)) if c != label][:5]
    if correct:
        others[int(r.integers(0, 5))] = label
    return others


effects = {("primary", "aug"): a.delta_pp, ("ablation", "full"): a.delta_pp, ("ablation", "no_background"): 0.0,
           ("cnn1d", "aug"): 0.0}
for m in models:
    s = int(m["seed"])
    if s not in seeds or (a.no_1d and m["role"] == "cnn1d"):
        continue
    eff = effects.get((m["role"], m["arm"]), 0.0) / 100
    r = np.random.default_rng(1000 + s)          # same draws per seed across arms, so arms are paired
    r_tag = np.random.default_rng(zlib.crc32(m["tag"].encode()))
    with open(a.out / f"{m['tag']}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pattern_id", "pred1", "pred2", "pred3", "pred4", "pred5"])
        for i in ids:
            u = r.random()
            w.writerow([i, *preds(labels[i], u < 0.35 * (0.5 + base[i]) + eff, r_tag)])
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(a.out.iterdir())]
(a.out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
