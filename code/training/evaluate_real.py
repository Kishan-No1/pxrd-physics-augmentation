#!/usr/bin/env python3
"""Evaluate one or more trained checkpoints against REAL experimental XRD
patterns -- the actual test the project cares about (the paper's own 35%
top-5 benchmark is a real-data number, not a synthetic-test-set number).

DATA
----
``training/real_data20/`` holds the 20 patterns sent by the corresponding
author on 2026-09-09, built by ``training/build_real_dataset.py``.
``training/real_data/`` is the earlier 10-pattern subset, kept so previously
reported numbers stay reproducible. Checkpoints from either modality are
accepted: image checkpoints are rasterised exactly as in preprocessing;
1D-CNN checkpoints (ckpt["modality"] == "1d") receive the resampled pattern
directly.

INPUT FORMAT
  --real-data-dir: a directory of raw two-column ASCII patterns (2theta,
    intensity), one file per structure, extension-agnostic (.xy/.dat/.txt).
  --labels-csv: a CSV with `filename,space_group_it_number` giving the KNOWN
    ground-truth space group for each pattern -- without it "accuracy" cannot
    be computed at all. An optional `grid_coverage_pct` column (written by
    build_real_dataset.py) enables the coverage stratification below.

Every real pattern is resampled onto the exact same fixed grid and
max-normalization convention as the simulated patterns (config.TWO_THETA_GRID_DEG,
xrd_simulate.normalize_max) before being rasterized by the SAME
radial_image.generate_radial_image used throughout preprocessing -- so the
model sees real data in exactly the representation it was trained on.

2-THETA COVERAGE, AND WHY --fill EXISTS
---------------------------------------
The model's input grid is fixed at 5-90 deg, but real instruments scan what
they scan: in this set only 3 of 20 patterns cover 5-90 fully, and one covers
just 59%. Outside the measured window there is no data, so something has to be
invented. ``--fill edge`` (default, and what every previously reported number
used) lets np.interp flat-extrapolate the boundary value; ``--fill zero`` puts
zeros there instead. Neither is "correct" -- the point of having both is to
show that a clean-vs-augmented conclusion does not rest on the choice. Results
are also broken out by coverage, since a pattern that is 41% invented is
weaker evidence than one that is not.

STATISTICS
----------
Real data is n=20, matching the paper's own experimental set. A Wilson
confidence interval is printed beside every raw fraction along with an explicit
"not statistically powered" caveat -- baked into the tool's output rather than
left as a footnote to remember later. Per-pattern predictions are written with
--out so paired tests (McNemar, see training/paired_test.py) can be run across
checkpoints without re-running inference.

Example:
    python3 training/evaluate_real.py \\
        --real-data-dir training/real_data20/patterns \\
        --labels-csv training/real_data20/labels.csv \\
        --checkpoint training/output/checkpoints/swin_pretrainedTrue_clean521_fold0_best.pt \\
        --checkpoint training/output/checkpoints/swin_pretrainedTrue_aug521_fold0_best.pt \\
        --out training/output/real20_predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy import stats

from preprocessing.simpod.config import TWO_THETA_GRID_DEG, TWO_THETA_MAX_DEG, TWO_THETA_MIN_DEG
from preprocessing.simpod.radial_image import generate_radial_image
from preprocessing.simpod.xrd_simulate import Pattern, XrdSimulationError, normalize_max
from training.config import INPUT_SIZE
from training.eval_utils import pick_device
from training.model import build_model
from training.model_1d import build_model_1d

COVERAGE_BANDS = ((99.5, 100.01, "full (>=99.5%)"), (85.0, 99.5, "high (85-99.5%)"),
                  (75.0, 85.0, "medium (75-85%)"), (0.0, 75.0, "low (<75%)"))


def parse_real_pattern(path: Path, fill: str = "edge", preprocess: str = "none") -> Pattern:
    """Two-column ASCII (2theta, intensity), any whitespace/comma delimiter,
    '#'-prefixed comment lines ignored. Resamples onto the same fixed grid
    and normalization the simulated patterns use, so downstream code (radial
    image generation, model input) is representation-identical to training.

    ``fill`` controls what happens outside the measured 2theta window: "edge"
    holds the boundary intensity (np.interp's default), "zero" writes zeros.
    See the module docstring.
    """
    raw = np.loadtxt(path, comments="#", delimiter=None)
    two_theta_raw, intensity_raw = raw[:, 0], raw[:, 1]

    in_range = (two_theta_raw >= TWO_THETA_MIN_DEG) & (two_theta_raw <= TWO_THETA_MAX_DEG)
    if in_range.sum() < 2:
        raise XrdSimulationError(f"{path}: fewer than 2 points in [{TWO_THETA_MIN_DEG}, {TWO_THETA_MAX_DEG}] deg")

    x, y = two_theta_raw[in_range], intensity_raw[in_range]
    kw = {"left": 0.0, "right": 0.0} if fill == "zero" else {}
    resampled = np.interp(TWO_THETA_GRID_DEG, x, y, **kw)
    if preprocess == "snip":
        # Subtract on the model's own grid, so what the network sees is exactly
        # the corrected pattern and nothing else changes.
        resampled = np.clip(resampled - snip_background(resampled), 0.0, None)
    normalized = normalize_max(resampled)
    return Pattern(two_theta_deg=TWO_THETA_GRID_DEG.copy(), intensity=normalized)


def snip_background(intensity: np.ndarray, iterations: int = 40) -> np.ndarray:
    """SNIP background estimate (Ryan et al. 1988), the standard non-parametric
    baseline for spectra and powder patterns.

    WHY THIS IS HERE. The obvious objection to our result is that augmentation
    is not doing anything special -- real patterns simply have a background that
    simulated ones lack, and any competent preprocessing would remove it. If
    subtracting the background from the real patterns lets the CLEAN model
    recover the same structures the augmented model does, the contribution is a
    preprocessing step, not a training method. This lets that be tested rather
    than argued about, at zero training cost.

    Works in log-log-sqrt (LLS) space where a background is close to linear, and
    clips each point down to the mean of its neighbours at increasing
    half-widths, which erodes peaks while leaving slowly varying structure.
    """
    y = np.clip(intensity, 0.0, None)
    lls = np.log(np.log(np.sqrt(y + 1.0) + 1.0) + 1.0)
    w = lls.copy()
    for p in range(1, iterations + 1):
        shifted = np.minimum((np.roll(w, p) + np.roll(w, -p)) / 2.0, w)
        shifted[:p] = w[:p]           # edges have no symmetric neighbour pair
        shifted[-p:] = w[-p:]
        w = shifted
    return (np.exp(np.exp(w) - 1.0) - 1.0) ** 2 - 1.0


def load_labels(labels_csv: Path) -> dict[str, dict]:
    """filename -> full row. Only `space_group_it_number` is required;
    `grid_coverage_pct` is used for stratification when present."""
    with open(labels_csv) as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


def pattern_to_model_input(pattern: Pattern, input_size: int = INPUT_SIZE) -> torch.Tensor:
    """Rasterise and feed at the SAME input size the checkpoint was trained at.

    This used to hardcode INPUT_SIZE (224). A model trained at native 521 that
    is fed a 224 crop of the same physics scores garbage, so the size now comes
    from the checkpoint. generate_radial_image already returns 521x521, which is
    what the paper's dataloader feeds, so input_size == 521 skips resampling
    entirely rather than round-tripping through an interpolate.
    """
    image = generate_radial_image(pattern)  # (521, 521) float32 [0,1]
    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    if tensor.shape[-1] != input_size:
        tensor = torch.nn.functional.interpolate(tensor, size=(input_size, input_size),
                                                 mode="bilinear", align_corners=False)
    return tensor.repeat(1, 3, 1, 1)  # (1,3,H,W)


def pattern_to_model_input_1d(pattern: Pattern) -> torch.Tensor:
    """1D-CNN input: the max-normalised pattern on the paper's 10,824-point
    grid, no rasterisation. The training memmap stores float16, and
    Diffractogram1DDataset casts float16 -> float32 per sample, so the real
    pattern is round-tripped through float16 here to keep the representation
    identical to training (float64 -> float16 -> float32 is NOT the same as
    float64 -> float32 for the small values that make up the background).
    """
    x = pattern.intensity.astype(np.float16).astype(np.float32)
    return torch.from_numpy(x).unsqueeze(0).unsqueeze(0)  # (1,1,L) == batched (B,1,L)


def evaluate_checkpoint(ckpt_path: Path, real_files: list[Path], labels: dict[str, dict],
                        device: torch.device, fill: str = "edge", preprocess: str = "none") -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Checkpoints written by train.py carry "modality"; older image-only
    # checkpoints predate the key and default to "image".
    modality = ckpt.get("modality", "image")
    # Checkpoints written before --input-size existed were all trained at 224.
    input_size = int(ckpt.get("input_size", INPUT_SIZE))
    if modality == "1d":
        model = build_model_1d(ckpt["backbone"]).to(device)
        to_input = pattern_to_model_input_1d
    else:
        model = build_model(ckpt["backbone"], pretrained=False).to(device)
        to_input = lambda pat: pattern_to_model_input(pat, input_size)
    model.load_state_dict(ckpt["model"])
    model.eval()

    rows: list[dict] = []
    skipped: list[str] = []

    with torch.no_grad():
        for path in real_files:
            meta = labels.get(path.name)
            if meta is None:
                skipped.append(f"{path.name}: no ground-truth label in labels CSV")
                continue
            try:
                pattern = parse_real_pattern(path, fill=fill, preprocess=preprocess)
            except (XrdSimulationError, ValueError) as exc:
                skipped.append(f"{path.name}: {exc}")
                continue

            true_sg = int(meta["space_group_it_number"])
            true_class = true_sg - 1  # IT number 1..230 -> class id 0..229
            logits = model(to_input(pattern).to(device))
            pred5 = logits.topk(5, dim=1)[1][0].tolist()

            rows.append({
                "checkpoint": ckpt_path.name,
                "preprocess": preprocess,
                "sample": meta.get("sample", path.stem),
                "space_group_it_number": true_sg,
                "hm_symbol": meta.get("hm_symbol", ""),
                "grid_coverage_pct": float(meta.get("grid_coverage_pct", float("nan"))),
                # stored as IT numbers so the CSV is readable without knowing
                # the 0-based class convention
                **{f"pred{i+1}": c + 1 for i, c in enumerate(pred5)},
                "correct_top1": int(pred5[0] == true_class),
                "correct_top5": int(true_class in pred5),
            })

    return {
        "checkpoint": str(ckpt_path),
        "modality": modality,
        "input_size": input_size,
        "fill": fill,
        "preprocess": preprocess,
        "n_scored": len(rows),
        "top1_correct": sum(r["correct_top1"] for r in rows),
        "top5_correct": sum(r["correct_top5"] for r in rows),
        "rows": rows,
        "skipped": skipped,
    }


def _wilson(correct: int, n: int) -> tuple[float, float]:
    ci = stats.binomtest(correct, n).proportion_ci(method="wilson")
    return 100 * ci.low, 100 * ci.high


def _report(result: dict) -> None:
    n = result["n_scored"]
    print(f"\n=== {result['checkpoint']}  [modality={result['modality']}, "
          f"input={result['input_size']}, fill={result['fill']}, "
          f"prep={result['preprocess']}] ===")
    if n == 0:
        print("  No patterns scored (check --labels-csv and pattern file names).")
        for s in result["skipped"]:
            print(f"  skipped: {s}")
        return

    # NOTE: sweep_augmentation.py scrapes "top1: c/n" and "top5: c/n" from this
    # output with a regex -- keep the shape of these two lines.
    for label, correct in [("top1", result["top1_correct"]), ("top5", result["top5_correct"])]:
        lo, hi = _wilson(correct, n)
        print(f"  {label}: {correct}/{n} = {100.0*correct/n:.1f}%  (Wilson 95% CI: [{lo:.1f}%, {hi:.1f}%])")

    rows = result["rows"]
    if any(not np.isnan(r["grid_coverage_pct"]) for r in rows):
        print("  by 2theta coverage of the 5-90 deg model input:")
        for lo_c, hi_c, name in COVERAGE_BANDS:
            band = [r for r in rows if lo_c <= r["grid_coverage_pct"] < hi_c]
            if not band:
                continue
            print(f"    {name:18s} n={len(band):2d}  top1 {sum(r['correct_top1'] for r in band)}/{len(band)}"
                  f"  top5 {sum(r['correct_top5'] for r in band)}/{len(band)}")

    if n < 100:
        print(f"  CAVEAT: n={n} is small -- treat this result as ANECDOTAL, not a statistically "
              f"powered comparison. A 1-2 example swing changes the reported percentage by "
              f"several points; use the CI above, not the point estimate, when comparing checkpoints.")
    if result["skipped"]:
        print(f"  ({len(result['skipped'])} files skipped, see below)")
        for s in result["skipped"]:
            print(f"    - {s}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-data-dir", type=Path, required=True)
    ap.add_argument("--labels-csv", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True,
                    help="Repeatable: pass once per checkpoint to compare (e.g. clean and augmented)")
    ap.add_argument("--fill", choices=("edge", "zero"), default="edge",
                    help="How to fill 2theta outside the measured window. 'edge' (default) is what "
                         "every previously reported number used; 'zero' is the sensitivity check.")
    ap.add_argument("--preprocess", choices=("none", "snip"), default="none",
                    help="'snip' subtracts a SNIP background from each real pattern before "
                         "rasterising. The control for 'would ordinary preprocessing have done "
                         "what augmentation did?'")
    ap.add_argument("--out", type=Path, default=None,
                    help="Write per-pattern predictions here (CSV), for paired tests")
    args = ap.parse_args()

    if not args.real_data_dir.exists():
        raise SystemExit(f"--real-data-dir not found: {args.real_data_dir}. "
                          f"Run training/build_real_dataset.py first.")

    labels = load_labels(args.labels_csv)
    real_files = sorted(p for p in args.real_data_dir.iterdir() if p.is_file())
    device = pick_device()
    print(f"device={device}  real files found={len(real_files)}  labeled={len(labels)}  "
          f"fill={args.fill}  preprocess={args.preprocess}")

    all_rows = []
    for ckpt_path in args.checkpoint:
        result = evaluate_checkpoint(ckpt_path, real_files, labels, device,
                                    fill=args.fill, preprocess=args.preprocess)
        _report(result)
        all_rows.extend(result["rows"])

    if args.out and all_rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nwrote {len(all_rows)} per-pattern predictions to {args.out}")


if __name__ == "__main__":
    main()
