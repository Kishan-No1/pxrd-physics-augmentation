#!/usr/bin/env python3
"""Exploratory input variants for Stage 3 (pre-registration §9.4, §7.1): SNIP background subtraction
and LP reweighting. Written 2026-11-16 (D-39), after Stage 1, before any model saw a measured pattern.

    .venv/bin/python training/score_exploratory.py --variant snip|lp \\
        --manifest real_data_external/cohort/unlabeled/manifest.csv \\
        --original20-dir training/real_data20/patterns \\
        --checkpoint-dir training/output/checkpoints --models <primary-models.csv> \\
        --out real_data_external/predictions/explore_snip [--metadata real_data_external/cohort/labels/metadata.csv]

Same output as training/score_cohort.py (whose helpers it imports unchanged): per model `<tag>.csv`
(top-5 IT numbers) and `<tag>.softmax.npy`, then run.json and SHA256SUMS. It runs in the same blind
session as the registered passes, and its hashes go into the same `scoring-predictions` commit.
Nothing here is confirmatory.

- snip: `evaluate_real.parse_real_pattern(path, preprocess="snip")`, the registered SNIP code.
- lp:   undo the source wavelength's Lorentz-polarization factor and apply Cu's (§7.1 says no LP
        correction is applied in the registered input; this is the exploratory check). For a point at
        2θ_Cu with d = 1.5406 / (2 sin θ_Cu) and θ_src = arcsin(λ_src / (2 d)),
            I' = I · LP(θ_Cu) / LP(θ_src),   LP(θ) = (1 + cos² 2θ) / (sin² θ cos θ)
        (unpolarized beam, no monochromator term). Cu-native patterns and the original 20 (Cu) are
        unchanged. λ_src and cu_native come from the build's metadata.csv; only those two columns are
        read (no space-group label is in that file; labels.csv is never opened).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.simpod.config import TWO_THETA_GRID_DEG, TWO_THETA_MAX_DEG, TWO_THETA_MIN_DEG  # noqa: E402
from preprocessing.simpod.xrd_simulate import Pattern, XrdSimulationError, normalize_max  # noqa: E402
from training.eval_utils import pick_device  # noqa: E402
from training.evaluate_real import parse_real_pattern, pattern_to_model_input_1d  # noqa: E402
from training.score_cohort import image_input, load_model, patterns, rank, sha256  # noqa: E402

CU = 1.5406


def lp_factor(theta_rad: np.ndarray) -> np.ndarray:
    return (1.0 + np.cos(2 * theta_rad) ** 2) / (np.sin(theta_rad) ** 2 * np.cos(theta_rad))


def lp_ratio(two_theta_cu_deg: np.ndarray, lam_src: float) -> np.ndarray:
    """LP(θ_Cu) / LP(θ_src) for points on the Cu scale; NaN where θ_src does not exist."""
    th_cu = np.radians(two_theta_cu_deg) / 2
    d = CU / (2 * np.sin(th_cu))
    s = lam_src / (2 * d)
    out = np.full_like(th_cu, np.nan)
    ok = (s > 0) & (s < 1)
    out[ok] = lp_factor(th_cu[ok]) / lp_factor(np.arcsin(s[ok]))
    return out


def parse_lp(path: Path, lam_src: float | None) -> Pattern:
    """parse_real_pattern (edge fill, float) with the LP reweighting applied before interpolation.
    With lam_src None or Cu this is exactly parse_real_pattern(path)."""
    if lam_src is None or abs(lam_src - CU) < 1e-6:
        return parse_real_pattern(path)
    raw = np.loadtxt(path, comments="#", delimiter=None)
    x_all, y_all = raw[:, 0], raw[:, 1]
    in_range = (x_all >= TWO_THETA_MIN_DEG) & (x_all <= TWO_THETA_MAX_DEG)
    if in_range.sum() < 2:
        raise XrdSimulationError(f"{path}: fewer than 2 points in [{TWO_THETA_MIN_DEG}, {TWO_THETA_MAX_DEG}] deg")
    x, y = x_all[in_range], y_all[in_range]
    r = lp_ratio(x, lam_src)
    keep = np.isfinite(r)
    if keep.sum() < 2:
        raise XrdSimulationError(f"{path}: LP reweighting left fewer than 2 points")
    resampled = np.interp(TWO_THETA_GRID_DEG, x[keep], y[keep] * r[keep])
    return Pattern(two_theta_deg=TWO_THETA_GRID_DEG.copy(), intensity=normalize_max(resampled))


def source_wavelengths(metadata: Path) -> dict[str, float | None]:
    """pattern_id -> λ_src for converted patterns (None for Cu-native). Reads two columns only."""
    out = {}
    with open(metadata) as f:
        for r in csv.DictReader(f):
            out[r["pattern_id"]] = None if r["cu_native"] == "True" else float(r["lambda_src"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", choices=("snip", "lp"), required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--original20-dir", type=Path)
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, help="the build's labels/metadata.csv (lp only: lambda_src, cu_native)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.variant == "lp" and not args.metadata:
        raise SystemExit("--variant lp needs --metadata")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; predictions are written once")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else pick_device()
    items = patterns(args.manifest, args.original20_dir)
    lam = source_wavelengths(args.metadata) if args.variant == "lp" else {}
    with open(args.models) as f:
        roles = list(csv.DictReader(f))

    inputs, skipped = {}, {}
    for pid, path in items:
        try:
            inputs[pid] = (parse_real_pattern(path, preprocess="snip") if args.variant == "snip"
                           else parse_lp(path, lam.get(pid)))
        except (XrdSimulationError, ValueError) as exc:
            skipped[pid] = str(exc)
    run = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "variant": args.variant,
           "exploratory": True, "device": str(device), "precision": "fp32", "torch": torch.__version__,
           "python": platform.python_version(), "manifest_sha256": sha256(args.manifest),
           "metadata_sha256": sha256(args.metadata) if args.metadata else None,
           "n_patterns": len(items), "n_lp_reweighted": sum(v is not None for v in lam.values()),
           "parse_failures": skipped, "models": {}, "missing_checkpoints": []}
    torch.set_grad_enabled(False)
    for role in roles:
        suffix = ".pt" if role["tag"].endswith("_bestalt") else "_best.pt"
        hits = [h for h in sorted(args.checkpoint_dir.glob(f"*_{role['tag']}{suffix}")) if "_attempt" not in h.name]
        if len(hits) != 1:
            run["missing_checkpoints"].append({"tag": role["tag"], "found": [h.name for h in hits]})
            continue
        model, modality, input_size = load_model(hits[0], device)
        ids, probs_all, preds = [], [], []
        for pid, pattern in inputs.items():
            x = (pattern_to_model_input_1d(pattern) if modality == "1d"
                 else image_input(pattern, input_size, False))
            probs = torch.softmax(model(x.to(device)).float(), dim=1)[0].cpu().numpy().astype(np.float64)
            ids.append(pid); probs_all.append(probs.astype(np.float32)); preds.append([c + 1 for c in rank(probs)])
        with open(args.out / f"{role['tag']}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pattern_id", "pred1", "pred2", "pred3", "pred4", "pred5"])
            for pid, p in zip(ids, preds):
                w.writerow([pid, *p])
        np.save(args.out / f"{role['tag']}.softmax.npy", np.stack(probs_all))
        run["models"][role["tag"]] = {"checkpoint": hits[0].name, "sha256": sha256(hits[0]), "modality": modality}
        print(f"scored {role['tag']} ({len(ids)} patterns, {args.variant})")
    run["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.out / "run.json").write_text(json.dumps(run, indent=2))
    lines = [f"{sha256(p)}  {p.name}" for p in sorted(args.out.iterdir()) if p.name != "SHA256SUMS"]
    (args.out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} (exploratory, {args.variant})")


if __name__ == "__main__":
    main()
