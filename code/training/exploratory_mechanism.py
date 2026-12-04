#!/usr/bin/env python3
"""UNREGISTERED exploratory analysis (written 2026-11-21, after Stage 3; no confirmatory weight).

What do the models predict on measured patterns, and what does augmentation change?
  A. Distribution of top-1 predictions over crystal systems and space groups on P, per arm (Swin-T clean/aug,
     1D CNN clean/aug, each ablation model), against the true distribution. "Collapse" = share of P assigned
     to the single most-predicted group; total-variation distance (TVD) between predicted and true
     crystal-system shares.
  B. Top-1 recall per true crystal system, Swin-T clean vs augmented.
  C. Selective accuracy: top-1 / top-5 accuracy on the patterns whose top softmax probability is in the most
     confident q% (q = 10..100), Swin-T clean vs augmented.
  D. OpenAlphaDiffract (unregistered, as-is input; see exploratory_alphadiffract.py): same distribution
     statistics, and overlap of correct top-5 sets with augmented Swin-T (majority over seeds).
Every number is a mean over seeds 0-4 unless stated. Only P (public cohort) is read; the original 20 rows in
the prediction files are skipped. Prediction files are checked against predictions/SHA256SUMS first.

Run from JAC/:  .venv/bin/python -I training/exploratory_mechanism.py
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COH = ROOT / "real_data_external/cohort"
PRED = ROOT / "real_data_external/predictions/primary"
OUT = ROOT / "real_data_external/analysis_unregistered"
SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
SEEDS = range(5)
ARMS = {
    "swin_clean": lambda s: f"psclean521_fold0{'' if s == 0 else f'_s{s}'}",
    "swin_aug": lambda s: f"psaug521_fold0{'' if s == 0 else f'_s{s}'}",
    "cnn1d_clean": lambda s: f"cnn1d_clean_fold0_s{s}",
    "cnn1d_aug": lambda s: f"cnn1d_aug_fold0_s{s}",
    **{f"abl_{e}": (lambda e: lambda s: f"abl_{e}{'' if s == 0 else f'_s{s}'}")(e)
       for e in ("full", "no_broadening", "no_background", "no_noise", "no_zero_shift", "no_texture")},
}


def system_of(sg: int) -> str:
    for hi, name in ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"),
                     (167, "trigonal"), (194, "hexagonal"), (230, "cubic")):
        if sg <= hi:
            return name
    raise ValueError(sg)


def verify_hashes() -> None:
    checked = 0
    for line in (PRED.parent / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(maxsplit=1)
        if name.startswith("primary/"):
            checked += 1
            if hashlib.sha256((PRED.parent / name).read_bytes()).hexdigest() != h:
                raise SystemExit(f"hash mismatch: {name}")
    if checked < 100:
        raise SystemExit(f"only {checked} primary files in SHA256SUMS")


def load(name: str, P: set[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(open(PRED / f"{name}.csv")))
    sm = np.load(PRED / f"{name}.softmax.npy")
    if len(rows) != sm.shape[0]:
        raise SystemExit(f"{name}: csv/softmax length mismatch")
    keep = [k for k, r in enumerate(rows) if r["pattern_id"] in P]
    ids = [rows[k]["pattern_id"] for k in keep]
    top5 = np.array([[int(rows[k][f"pred{i}"]) for i in range(1, 6)] for k in keep])
    if not np.array_equal(np.argsort(-sm[keep], axis=1)[:, :1] + 1, top5[:, :1]):
        raise SystemExit(f"{name}: softmax argmax disagrees with pred1")
    return ids, top5, sm[keep].max(axis=1)


def dist_stats(top1: np.ndarray, true_sys: dict[str, float]) -> dict:
    n = len(top1)
    c = collections.Counter(int(g) for g in top1)
    sysc = collections.Counter(system_of(int(g)) for g in top1)
    shares = {s: sysc[s] / n for s in SYSTEMS}
    return {"distinct_groups": len(c),
            "top_groups": [[g, v / n] for g, v in c.most_common(5)],
            "share_P-1": c[2] / n, "share_P21c": c[14] / n,
            "most_common_share": c.most_common(1)[0][1] / n,
            "system_shares": shares,
            "tvd_systems_vs_truth": 0.5 * sum(abs(shares[s] - true_sys[s]) for s in SYSTEMS)}


def mean_dicts(ds: list[dict]) -> dict:
    out = {}
    for k, v in ds[0].items():
        if isinstance(v, dict):
            out[k] = mean_dicts([d[k] for d in ds])
        elif isinstance(v, (int, float)):
            out[k] = float(np.mean([d[k] for d in ds]))
    return out


def main() -> None:
    verify_hashes()
    meta = {r["pattern_id"]: r for r in csv.DictReader(open(COH / "labels/metadata.csv"))}
    truth = {r["pattern_id"]: int(r["space_group_it_number"]) for r in csv.DictReader(open(COH / "labels/labels.csv"))}
    P = {i for i, m in meta.items() if m["in_P"] == "True"}
    tc = collections.Counter(system_of(truth[i]) for i in P)
    true_sys = {s: tc[s] / len(P) for s in SYSTEMS}
    tg = collections.Counter(truth[i] for i in P)
    res = {"note": "UNREGISTERED exploratory analysis after Stage 3 (2026-11-21); P only; mean over seeds 0-4.",
           "n_P": len(P), "true_system_shares": true_sys, "true_share_P-1": tg[2] / len(P),
           "true_share_P21c": tg[14] / len(P), "true_top_groups": [[g, v / len(P)] for g, v in tg.most_common(5)],
           "arms": {}, "recall_by_system": {}, "selective": {}}

    loaded = {}
    for arm, fn in ARMS.items():
        per_seed, acc1, acc5 = [], [], []
        for s in SEEDS:
            ids, top5, conf = load(fn(s), P)
            t = np.array([truth[i] for i in ids])
            loaded[(arm, s)] = (ids, top5, conf, t)
            per_seed.append(dist_stats(top5[:, 0], true_sys))
            acc1.append(float(np.mean(top5[:, 0] == t)))
            acc5.append(float(np.mean((top5 == t[:, None]).any(1))))
        d = mean_dicts(per_seed)
        d["top_groups_seed0"] = per_seed[0]["top_groups"]
        d["distinct_groups_per_seed"] = [x["distinct_groups"] for x in per_seed]
        d["top1"], d["top5"] = float(np.mean(acc1)), float(np.mean(acc5))
        res["arms"][arm] = d

    for arm in ("swin_clean", "swin_aug"):
        rec = {s: [] for s in SYSTEMS}
        qs = list(range(10, 101, 10))
        sel1 = {q: [] for q in qs}
        sel5 = {q: [] for q in qs}
        for s in SEEDS:
            ids, top5, conf, t = loaded[(arm, s)]
            tsys = np.array([system_of(int(g)) for g in t])
            for sy in SYSTEMS:
                m = tsys == sy
                rec[sy].append(float(np.mean(top5[m, 0] == t[m])))
            order = np.argsort(-conf, kind="stable")
            for q in qs:
                k = order[: max(1, round(len(order) * q / 100))]
                sel1[q].append(float(np.mean(top5[k, 0] == t[k])))
                sel5[q].append(float(np.mean((top5[k] == t[k, None]).any(1))))
        res["recall_by_system"][arm] = {sy: float(np.mean(v)) for sy, v in rec.items()}
        res["selective"][arm] = {str(q): {"top1": float(np.mean(sel1[q])), "top5": float(np.mean(sel5[q]))} for q in qs}
    res["recall_by_system"]["n"] = {s: tc[s] for s in SYSTEMS}

    oad_rows = [r for r in csv.DictReader(open(OUT / "alphadiffract_predictions.csv")) if r["variant"] == "asis"]
    oad = {r["pattern_id"]: [int(r[f"pred{i}"]) for i in range(1, 6)] for r in oad_rows if r["pattern_id"] in P}
    if len(oad) != len(P):
        raise SystemExit("OpenAlphaDiffract predictions do not cover P")
    ids = sorted(P)
    o_top1 = np.array([oad[i][0] for i in ids])
    res["openalphadiffract"] = dist_stats(o_top1, true_sys)
    o_hit = np.array([truth[i] in oad[i] for i in ids])
    hits = []
    for s in SEEDS:
        sid, top5, _, t = loaded[("swin_aug", s)]
        pos = {p: k for k, p in enumerate(sid)}
        hits.append(np.array([truth[i] in top5[pos[i]] for i in ids]))
    s_hit = np.sum(hits, axis=0) >= 3
    res["openalphadiffract"]["top5_overlap_with_swin_aug_majority"] = {
        "both": float(np.mean(o_hit & s_hit)), "oad_only": float(np.mean(o_hit & ~s_hit)),
        "swin_only": float(np.mean(~o_hit & s_hit)), "neither": float(np.mean(~o_hit & ~s_hit)),
        "either": float(np.mean(o_hit | s_hit))}
    tsys = np.array([system_of(truth[i]) for i in ids])
    res["openalphadiffract"]["recall_by_system"] = {
        sy: float(np.mean(o_top1[tsys == sy] == np.array([truth[i] for i in ids])[tsys == sy])) for sy in SYSTEMS}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mechanism.json").write_text(json.dumps(res, indent=1))

    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    L = ["# What the models predict on measured patterns (UNREGISTERED, exploratory)", "", res["note"], "",
         f"True shares in P (n = {len(P)}): P-1 {pc(res['true_share_P-1'])}, P2₁/c {pc(res['true_share_P21c'])}; "
         + ", ".join(f"{s} {pc(true_sys[s])}" for s in SYSTEMS), "",
         "## A. Top-1 prediction distribution", "",
         "| Arm | top-1 | top-5 | predicted P-1 | predicted P2₁/c | most common group | distinct groups (per seed) | TVD vs true systems |",
         "|---|---|---|---|---|---|---|---|"]
    for arm, d in res["arms"].items():
        L.append(f"| {arm} | {pc(d['top1'])} | {pc(d['top5'])} | {pc(d['share_P-1'])} | {pc(d['share_P21c'])} | "
                 f"{pc(d['most_common_share'])} | {d['distinct_groups_per_seed']} | {d['tvd_systems_vs_truth']:.2f} |")
    o = res["openalphadiffract"]
    L.append(f"| OpenAlphaDiffract (single model) | – | – | {pc(o['share_P-1'])} | {pc(o['share_P21c'])} | "
             f"{pc(o['most_common_share'])} | {o['distinct_groups']} | {o['tvd_systems_vs_truth']:.2f} |")
    L += ["", "Predicted crystal-system shares:", "", "| Arm | " + " | ".join(SYSTEMS) + " |",
          "|---|" + "---|" * len(SYSTEMS), "| truth | " + " | ".join(pc(true_sys[s]) for s in SYSTEMS) + " |"]
    for arm in ("swin_clean", "swin_aug", "cnn1d_clean", "cnn1d_aug"):
        L.append(f"| {arm} | " + " | ".join(pc(res['arms'][arm]['system_shares'][s]) for s in SYSTEMS) + " |")
    L.append("| OpenAlphaDiffract | " + " | ".join(pc(o['system_shares'][s]) for s in SYSTEMS) + " |")
    L += ["", "## B. Top-1 recall by true crystal system (Swin-T)", "", "| System | n | clean | augmented | OpenAlphaDiffract |",
          "|---|---|---|---|---|"]
    for s in SYSTEMS:
        L.append(f"| {s} | {tc[s]} | {pc(res['recall_by_system']['swin_clean'][s])} | "
                 f"{pc(res['recall_by_system']['swin_aug'][s])} | {pc(o['recall_by_system'][s])} |")
    L += ["", "## C. Selective accuracy (most confident q% of P, by top softmax probability)", "",
          "| q | clean top-1 | clean top-5 | aug top-1 | aug top-5 |", "|---|---|---|---|---|"]
    for q in res["selective"]["swin_clean"]:
        c, a = res["selective"]["swin_clean"][q], res["selective"]["swin_aug"][q]
        L.append(f"| {q}% | {pc(c['top1'])} | {pc(c['top5'])} | {pc(a['top1'])} | {pc(a['top5'])} |")
    ov = o["top5_overlap_with_swin_aug_majority"]
    L += ["", "## D. Top-5 hits: OpenAlphaDiffract vs augmented Swin-T (correct in ≥3 of 5 seeds)", "",
          f"both {pc(ov['both'])}, OpenAlphaDiffract only {pc(ov['oad_only'])}, Swin-T only {pc(ov['swin_only'])}, "
          f"neither {pc(ov['neither'])}; either {pc(ov['either'])}."]
    (OUT / "mechanism.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
