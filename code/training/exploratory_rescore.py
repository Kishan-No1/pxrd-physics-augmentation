#!/usr/bin/env python3
"""UNREGISTERED exploratory re-scoring, Tier 2 items 8-9 of RESULTS_AUDIT_PLAN.md (written 2026-11-21, after Stage 3).

Scores P (the public cohort's primary set only; the original 20 are never read) with the hash-locked Swin-T and 1D
CNN clean/augmented checkpoints (seeds 0-4) under two input variants. Nothing confirmatory changes.

  broaden  Measured peaks narrower than the simulator's (FWHM 0.01 Å⁻¹ in Q ≈ 0.1414° at low angle) are broadened
           to that width before scoring: Gaussian convolution of FWHM sqrt(0.1414² − f²) on the model grid, where f
           is the pattern's median measured FWHM from the registered cohort statistics (per_pattern.csv, computed
           from the patterns, no labels). Patterns with f ≥ 0.1414° are unchanged.
  ka2      Rachinger Kα₂ stripping on Cu-native patterns (λ₁ 1.540562 Å, λ₂ 1.544390 Å, I₂/I₁ = 0.5), applied on
           the model grid before normalization; converted patterns are unchanged.

Inputs are otherwise exactly the registered primary input (edge fill, float image). Output:
real_data_external/predictions_unregistered/<variant>/<tag>.csv, .softmax.npy, run.json, SHA256SUMS.

Run from JAC/:  .venv/bin/python -I training/exploratory_rescore.py --variant broaden|ka2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.simpod.config import TWO_THETA_GRID_DEG, TWO_THETA_MAX_DEG, TWO_THETA_MIN_DEG  # noqa: E402
from preprocessing.simpod.xrd_simulate import Pattern, normalize_max  # noqa: E402
from training.eval_utils import pick_device  # noqa: E402
from training.evaluate_real import pattern_to_model_input_1d  # noqa: E402
from training.score_cohort import image_input, load_model, rank  # noqa: E402

COH = ROOT / "real_data_external/cohort"
CK = ROOT / "training/output/checkpoints"
SIM_FWHM = 0.14142139159264416
L1, L2, R21 = 1.540562, 1.544390, 0.5
STEP = float(TWO_THETA_GRID_DEG[1] - TWO_THETA_GRID_DEG[0])
TAGS = [f"psclean521_fold0{'' if s == 0 else f'_s{s}'}" for s in range(5)] + \
       [f"psaug521_fold0{'' if s == 0 else f'_s{s}'}" for s in range(5)] + \
       [f"cnn1d_clean_fold0_s{s}" for s in range(5)] + [f"cnn1d_aug_fold0_s{s}" for s in range(5)]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def raw_grid(path: Path) -> np.ndarray:
    raw = np.loadtxt(path, comments="#", delimiter=None)
    x, y = raw[:, 0], raw[:, 1]
    m = (x >= TWO_THETA_MIN_DEG) & (x <= TWO_THETA_MAX_DEG)
    return np.interp(TWO_THETA_GRID_DEG, x[m], y[m])


def broaden(y: np.ndarray, f: float) -> np.ndarray:
    if not np.isfinite(f) or f >= SIM_FWHM:
        return y
    sigma = np.sqrt(SIM_FWHM ** 2 - f ** 2) / 2.3548 / STEP
    half = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(y, half, mode="edge")
    return np.convolve(pad, k, mode="valid")


def strip_ka2(y: np.ndarray) -> np.ndarray:
    th = np.radians(TWO_THETA_GRID_DEG) / 2
    s1 = np.sin(th) * L1 / L2
    src = np.where(s1 < 1, np.degrees(2 * np.arcsin(np.clip(s1, 0, 1))), np.nan)
    out = y.astype(np.float64).copy()
    for i in range(len(out)):
        t = src[i]
        if np.isfinite(t) and t >= TWO_THETA_GRID_DEG[0]:
            j = (t - TWO_THETA_GRID_DEG[0]) / STEP
            j0 = int(j); w = j - j0
            v = out[j0] * (1 - w) + (out[j0 + 1] * w if j0 + 1 < len(out) else 0.0)
            out[i] = out[i] - R21 * v
    return np.clip(out, 0.0, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("broaden", "ka2"), required=True)
    args = ap.parse_args()
    out = ROOT / "real_data_external/predictions_unregistered" / args.variant
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} not empty")
    out.mkdir(parents=True, exist_ok=True)
    man = [r for r in csv.DictReader(open(COH / "unlabeled/manifest.csv")) if r["in_P"] == "True"]
    meta = {r["pattern_id"]: r for r in csv.DictReader(open(COH / "labels/metadata.csv"))}
    fw = {r["pattern_id"]: float(r["fwhm_deg"]) if r["fwhm_deg"] else np.nan for r in
          csv.DictReader(open(ROOT / "real_data_external/analysis_exploratory/cohort_stats/per_pattern.csv"))}
    pats, changed = {}, 0
    for r in man:
        p = COH / "unlabeled" / r["file"]
        if sha(p) != r["sha256"]:
            raise SystemExit(f"hash differs: {p}")
        y = raw_grid(p)
        if args.variant == "broaden":
            y2 = broaden(y, fw.get(r["pattern_id"], np.nan))
        else:
            y2 = strip_ka2(y) if meta[r["pattern_id"]]["cu_native"] == "True" else y
        changed += int(not np.array_equal(y, y2))
        pats[r["pattern_id"]] = Pattern(two_theta_deg=TWO_THETA_GRID_DEG.copy(), intensity=normalize_max(y2))
    device = pick_device()
    torch.set_grad_enabled(False)
    run = {"variant": args.variant, "unregistered": True, "device": str(device), "n_patterns": len(pats),
           "n_changed": changed, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": {}}
    img_cache = {}
    for tag in TAGS:
        hits = [h for h in sorted(CK.glob(f"*_{tag}_best.pt")) if "_attempt" not in h.name]
        if len(hits) != 1:
            raise SystemExit(f"checkpoint for {tag}: {hits}")
        model, modality, size = load_model(hits[0], device)
        ids, probs_all, preds = [], [], []
        for pid, pat in pats.items():
            if modality == "1d":
                x = pattern_to_model_input_1d(pat)
            else:
                if pid not in img_cache:
                    img_cache[pid] = image_input(pat, size, False)[:, :1].half()
                x = img_cache[pid].float().repeat(1, 3, 1, 1)
            pr = torch.softmax(model(x.to(device)).float(), dim=1)[0].cpu().numpy().astype(np.float64)
            ids.append(pid); probs_all.append(pr.astype(np.float32)); preds.append([c + 1 for c in rank(pr)])
        with open(out / f"{tag}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["pattern_id", "pred1", "pred2", "pred3", "pred4", "pred5"])
            for pid, p in zip(ids, preds):
                w.writerow([pid, *p])
        np.save(out / f"{tag}.softmax.npy", np.stack(probs_all))
        run["models"][tag] = {"checkpoint": hits[0].name, "sha256": sha(hits[0]), "modality": modality}
        print(f"{datetime.now():%H:%M:%S} scored {tag}", flush=True)
    run["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "run.json").write_text(json.dumps(run, indent=1))
    (out / "SHA256SUMS").write_text("\n".join(f"{sha(p)}  {p.name}" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS") + "\n")
    print("done", args.variant, "changed", changed)


if __name__ == "__main__":
    main()
