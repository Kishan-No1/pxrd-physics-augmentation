#!/usr/bin/env python3
"""§9.4 last item: augmentation ranges compared with statistics measured on the cohort (peak FWHM,
background fraction, signal-to-noise). Exploratory; computed after scoring and never used for tuning.
Written 2026-11-16 (D-39), before any model saw a measured pattern; tested on simulated patterns.

    .venv/bin/python training/cohort_stats.py --build real_data_external/cohort --out real_data_external/analysis_exploratory/cohort_stats

Reads the unlabeled manifest's Cu-equivalent files and two metadata columns (source, cu_native); no
label. Per pattern in P (the full cohort with --all):

- background_peak_ratio: SNIP background (evaluate_real.snip_background, the registered code) on the
  model's 5-90° grid, max-normalized, as max(background) / max(pattern). The augmentation draws the same
  quantity (augment_config.BACKGROUND_PEAK_RATIO_RANGE 0.05-0.30, applied with probability 0.9).
- background_area_fraction: background area / pattern area on the grid.
- fwhm_deg (median of the up-to-5 strongest background-subtracted peaks, half-maximum crossings,
  linear interpolation) at their 2θ, against the augmentation's total-FWHM envelope at the same angle:
  Caglioti instrument term, size term and strain term at their range limits, added in quadrature with
  the simulated patterns' own width (0.14°, D-09). Converted patterns' widths are on the Cu scale but were
  measured at another wavelength (§7.1), so they are reported separately.
- counts_equivalent: the augmentation's Poisson model gives a relative standard deviation sqrt(I / C)
  at normalized intensity I, so C = median(I) / var(residual) on the raw points below half maximum,
  residual = data - 7-point running median. Compared with COUNTS_AT_MAX_LOG_RANGE (500-5000). Interpolated
  or smoothed source data understate noise, so C is an upper estimate.

Zero shift and preferred orientation cannot be measured without a reference structure; they are listed
as not measured. Writes per_pattern.csv and summary.json (quantiles by source and radiation, and the
fraction of patterns inside each augmentation range).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.simpod import augment_config as ac  # noqa: E402
from training.evaluate_real import parse_real_pattern, snip_background  # noqa: E402

BASE_FWHM_DEG = 0.14          # simulated peak width (Dans 0.01 Å⁻¹ at Cu, D-09)
CU = 1.5406


def fwhm_envelope(two_theta_deg: float) -> tuple[float, float]:
    """Smallest and largest total FWHM the augmentation can produce at this angle (strength 1)."""
    t = math.tan(math.radians(two_theta_deg / 2))

    # Same terms as augment.apply_broadening: a Gaussian blur of total FWHM sqrt(inst² + size² + strain²),
    # strain = 4·η·tanθ·180/π, on a simulated peak of width BASE_FWHM_DEG (widths add in quadrature).
    def total(u, v, w, size, strain):
        inst = max(u * t * t + v * t + w, 1e-8) ** 0.5
        st = 4 * strain * t * 180 / math.pi
        return math.sqrt(BASE_FWHM_DEG ** 2 + inst ** 2 + size ** 2 + st ** 2)
    lo = total(ac.CAGLIOTI_U_RANGE[0], ac.CAGLIOTI_V_RANGE[0], ac.CAGLIOTI_W_RANGE[0],
               ac.SIZE_BROADENING_FWHM_DEG_RANGE[0], ac.STRAIN_FRACTION_RANGE[0])
    hi = total(ac.CAGLIOTI_U_RANGE[1], ac.CAGLIOTI_V_RANGE[1], ac.CAGLIOTI_W_RANGE[1],
               ac.SIZE_BROADENING_FWHM_DEG_RANGE[1], ac.STRAIN_FRACTION_RANGE[1])
    return min(lo, hi), max(lo, hi)


def peak_fwhms(x: np.ndarray, y: np.ndarray, n: int = 5) -> list[tuple[float, float]]:
    """(2θ, FWHM) of the n strongest peaks of a background-subtracted, max-normalized curve."""
    idx, _ = find_peaks(y, prominence=0.05)
    out = []
    for i in sorted(idx, key=lambda k: -y[k])[:n]:
        half = y[i] / 2
        l = i
        while l > 0 and y[l] > half:
            l -= 1
        r = i
        while r < len(y) - 1 and y[r] > half:
            r += 1
        if l == 0 or r == len(y) - 1:
            continue
        xl = x[l] + (half - y[l]) * (x[l + 1] - x[l]) / (y[l + 1] - y[l])
        xr = x[r - 1] + (y[r - 1] - half) * (x[r] - x[r - 1]) / (y[r - 1] - y[r])
        out.append((float(x[i]), float(xr - xl)))
    return out


def counts_equivalent(path: Path) -> float | None:
    raw = np.loadtxt(path, comments="#", delimiter=None)
    y = raw[:, 1].astype(float)
    if len(y) < 50 or y.max() <= 0:
        return None
    y = y / y.max()
    resid = y - median_filter(y, size=7, mode="nearest")
    low = y < 0.5
    v = float(np.var(resid[low])) if low.sum() > 20 else 0.0
    return float(np.median(y[low]) / v) if v > 0 else None


def measure(path: Path) -> dict:
    p = parse_real_pattern(path)
    x, y = p.two_theta_deg, p.intensity
    bg = snip_background(y)
    net = np.clip(y - bg, 0, None)
    peaks = peak_fwhms(x, net / net.max()) if net.max() > 0 else []
    fw = float(np.median([w for _, w in peaks])) if peaks else None
    inside = [lo <= w <= hi for t, w in peaks for lo, hi in [fwhm_envelope(t)]]
    return {"background_peak_ratio": float(bg.max() / y.max()), "background_area_fraction": float(bg.sum() / y.sum()),
            "fwhm_deg": fw, "fwhm_at_deg": float(np.median([t for t, _ in peaks])) if peaks else None,
            "fwhm_within_aug_envelope": float(np.mean(inside)) if inside else None,
            "counts_equivalent": counts_equivalent(path)}


def summarize(rows: list[dict]) -> dict:
    def q(vals):
        v = np.array([x for x in vals if x is not None and np.isfinite(x)])
        if not len(v):
            return None
        return {"n": int(len(v)), **{f"p{k}": float(np.percentile(v, k)) for k in (5, 25, 50, 75, 95)}}

    def frac(vals, lo, hi):
        v = [x for x in vals if x is not None]
        return float(np.mean([lo <= x <= hi for x in v])) if v else None
    bg = [r["background_peak_ratio"] for r in rows]
    cts = [r["counts_equivalent"] for r in rows]
    fwi = [r["fwhm_within_aug_envelope"] for r in rows]
    return {"n": len(rows), "background_peak_ratio": q(bg), "background_area_fraction": q([r["background_area_fraction"] for r in rows]),
            "fwhm_deg": q([r["fwhm_deg"] for r in rows]), "counts_equivalent": q(cts),
            "within_aug_range": {"background_peak_ratio": frac(bg, *ac.BACKGROUND_PEAK_RATIO_RANGE),
                                 "counts_equivalent": frac(cts, *ac.COUNTS_AT_MAX_LOG_RANGE),
                                 "peaks_within_fwhm_envelope_mean": float(np.mean([x for x in fwi if x is not None])) if any(x is not None for x in fwi) else None}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all", action="store_true", help="every cohort pattern, not only P")
    a = ap.parse_args()
    if (a.out / "summary.json").exists():
        raise SystemExit(f"{a.out}/summary.json exists; computed once")
    meta = {}
    with open(a.build / "labels/metadata.csv") as f:
        for r in csv.DictReader(f):
            meta[r["pattern_id"]] = {"source": r["source"], "cu_native": r["cu_native"] == "True", "in_P": r["in_P"] == "True"}
    rows = []
    with open(a.build / "unlabeled/manifest.csv") as f:
        for r in csv.DictReader(f):
            m = meta[r["pattern_id"]]
            if not (a.all or m["in_P"]):
                continue
            try:
                s = measure(a.build / "unlabeled" / r["file"])
            except Exception as exc:          # a pattern that fails here is reported, never dropped silently
                s = {"error": str(exc)}
            rows.append({"pattern_id": r["pattern_id"], "source": m["source"], "cu_native": m["cu_native"], **s})
    ok = [r for r in rows if "error" not in r]
    groups = {"all": ok}
    for src in sorted({r["source"] for r in ok}):
        groups[src] = [r for r in ok if r["source"] == src]
    groups["Cu-native"] = [r for r in ok if r["cu_native"]]
    groups["converted"] = [r for r in ok if not r["cu_native"]]
    summary = {"exploratory": True, "patterns": len(rows), "errors": len(rows) - len(ok),
               "augmentation_ranges": {"background_peak_ratio": ac.BACKGROUND_PEAK_RATIO_RANGE,
                                       "counts_at_max": ac.COUNTS_AT_MAX_LOG_RANGE,
                                       "fwhm_envelope_deg_at_30_60_90": {t: fwhm_envelope(t) for t in (30, 60, 90)}},
               "not_measured": {"zero_shift": "needs a reference structure", "preferred_orientation": "needs a reference structure"},
               "groups": {k: summarize(v) for k, v in groups.items() if v}}
    a.out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(a.out / "per_pattern.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    g = summary["groups"]["all"]
    print(f"{len(ok)} patterns: background ratio median {g['background_peak_ratio']['p50']:.3f} "
          f"(inside 0.05-0.30: {g['within_aug_range']['background_peak_ratio']:.0%}); "
          f"FWHM median {g['fwhm_deg']['p50'] if g['fwhm_deg'] else float('nan'):.3f} deg; "
          f"counts-equivalent median {g['counts_equivalent']['p50'] if g['counts_equivalent'] else float('nan'):.0f}")


if __name__ == "__main__":
    main()
