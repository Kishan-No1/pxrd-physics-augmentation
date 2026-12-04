#!/usr/bin/env python3
"""Figures 6-7 for the draft (2026-11-21), from UNREGISTERED / exploratory outputs; same style as make_draft_figures.py.
Run from JAC/:  .venv/bin/python -I docs/manuscript/drafts/make_mechanism_figures.py

Fig. 6 (unregistered): (a) predicted vs true crystal-system shares on P, Swin-T clean and augmented;
       (b) share of P predicted as P-1, by training corpus (clean, full augmentation, each single-effect removal).
Fig. 7: (a) augmented − clean top-5 by true crystal system (registered exploratory breakdown, §9.4);
       (b) selective accuracy of Swin-T clean vs augmented (unregistered).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/manuscript/drafts/figures"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200})
INK, MUTED, A, B = "#222222", "#777777", "#1f5fa8", "#c4572a"
SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
SHORT = ["tric.", "mono.", "orth.", "tetr.", "trig.", "hex.", "cubic"]

M = json.loads((ROOT / "real_data_external/analysis_unregistered/mechanism.json").read_text())
E = json.loads((ROOT / "real_data_external/analysis_exploratory/results_exploratory.json").read_text())


def fig6() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(SYSTEMS)); w = 0.27
    series = [("True", M["true_system_shares"], "#bbbbbb"), ("Clean", M["arms"]["swin_clean"]["system_shares"], A),
              ("Augmented", M["arms"]["swin_aug"]["system_shares"], B)]
    for k, (lab, d, c) in enumerate(series):
        a1.bar(x + (k - 1) * w, [100 * d[s] for s in SYSTEMS], w, color=c, label=lab)
    a1.set_xticks(x); a1.set_xticklabels(SHORT, fontsize=7.5); a1.set_ylabel("Share of P (%)")
    a1.set_title("(a) Top-1 crystal system, Swin-T", fontsize=8); a1.legend(frameon=False, fontsize=7)
    corp = [("clean", "swin_clean"), ("full", "abl_full"), ("− broadening", "abl_no_broadening"),
            ("− background", "abl_no_background"), ("− noise", "abl_no_noise"), ("− shift", "abl_no_zero_shift"),
            ("− reweighting", "abl_no_texture")]
    v = [100 * M["arms"][k]["share_P-1"] for _, k in corp]
    cols = [A, B] + [MUTED] * 5
    a2.barh(range(len(corp))[::-1], v, color=cols)
    for i, val in zip(range(len(corp))[::-1], v):
        a2.text(val + 1, i, f"{val:.0f}%", va="center", fontsize=7)
    a2.axvline(100 * M["true_share_P-1"], color=INK, lw=0.8, ls="--")
    T1 = json.loads((ROOT / "real_data_external/analysis_unregistered/tier1.json").read_text())
    a2.axvline(100 * T1["T2_prior_fix"]["train_share_P-1"], color=INK, lw=0.8, ls=":")
    a2.set_yticks(range(len(corp))[::-1]); a2.set_yticklabels([l for l, _ in corp], fontsize=7.5)
    a2.set_xlabel("Share of P predicted P-1 (%)"); a2.set_xlim(0, 80)
    a2.set_title("(b) Training corpus (Swin-T)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig6_collapse.png"); plt.close(fig)


def fig7() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8))
    bd = E["breakdowns"]["crystal_system"]
    for i, s in enumerate(SYSTEMS):
        d = bd[s]
        a1.plot([100 * d["lo"], 100 * d["hi"]], [i, i], color=INK, lw=1.2)
        a1.plot(100 * d["estimate"], i, "o", color=B, ms=4)
    a1.axvline(0, color=MUTED, lw=0.8)
    a1.set_yticks(range(len(SYSTEMS))); a1.set_yticklabels([f"{s} ({bd[s]['n']})" for s in SYSTEMS], fontsize=7.5)
    a1.invert_yaxis(); a1.set_xlabel("Augmented − clean top-5 (pp), 95% interval")
    a1.set_title("(a) By true crystal system (exploratory)", fontsize=8)
    qs = [int(q) for q in M["selective"]["swin_aug"]]
    for arm, c, lab in (("swin_clean", A, "clean"), ("swin_aug", B, "augmented")):
        a2.plot(qs, [100 * M["selective"][arm][str(q)]["top5"] for q in qs], "-", color=c, label=f"{lab}, top-5")
        a2.plot(qs, [100 * M["selective"][arm][str(q)]["top1"] for q in qs], "--", color=c, label=f"{lab}, top-1")
    a2.set_xlabel("Most confident patterns kept (% of P)"); a2.set_ylabel("Accuracy (%)")
    a2.set_ylim(0, 92); a2.set_xlim(100, 10)
    a2.set_title("(b) Accuracy vs confidence, Swin-T (unregistered)", fontsize=8)
    a2.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig7_systems_confidence.png"); plt.close(fig)


if __name__ == "__main__":
    fig6(); fig7()


def fig8() -> None:
    """Fig. 8 (registered exploratory §9.4): augmentation ranges against statistics measured on P."""
    import pandas as pd
    S = json.loads((ROOT / "real_data_external/analysis_exploratory/cohort_stats/summary.json").read_text())
    ar = S["augmentation_ranges"]
    meta = pd.read_csv(ROOT / "real_data_external/cohort/labels/metadata.csv", dtype=str).set_index("pattern_id")
    P = meta.index[meta["in_P"] == "True"]
    ps = pd.read_csv(ROOT / "real_data_external/analysis_exploratory/cohort_stats/per_pattern.csv",
                     dtype={"pattern_id": str}).set_index("pattern_id").loc[P]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.6, 2.6))
    env = ar["fwhm_envelope_deg_at_30_60_90"]
    xs = np.array([30.0, 60.0, 90.0]); lo = np.array([env[k][0] for k in ("30", "60", "90")])
    hi = np.array([env[k][1] for k in ("30", "60", "90")])
    xx = np.linspace(5, 90, 50)
    a1.fill_between(xx, np.interp(xx, xs, lo), np.interp(xx, xs, hi), color=B, alpha=0.18, lw=0, label="training range")
    for so, mk in (("rruff", "o"), ("opxrd", "^")):
        m = ps["source"] == so
        a1.plot(ps.loc[m, "fwhm_at_deg"], ps.loc[m, "fwhm_deg"], mk, ms=1.8, color=INK, alpha=0.45,
                label="RRUFF" if so == "rruff" else "opXRD")
    a1.set_yscale("log"); a1.set_xlabel("2θ of measured peak (°)"); a1.set_ylabel("FWHM (°)")
    a1.set_title("(a) Peak width", fontsize=8); a1.legend(frameon=False, fontsize=6, markerscale=2)
    v = ps["background_peak_ratio"].to_numpy(float)
    a2.hist(np.clip(v, 1e-3, 1.5), bins=np.logspace(-3, 0.2, 30), color=MUTED)
    a2.axvspan(*ar["background_peak_ratio"], color=B, alpha=0.18, lw=0)
    a2.set_xscale("log"); a2.set_xlabel("Background / strongest peak"); a2.set_ylabel("Patterns")
    a2.set_title("(b) Background", fontsize=8)
    c = ps["counts_equivalent"].to_numpy(float); c = c[np.isfinite(c) & (c > 0)]
    a3.hist(c, bins=np.logspace(1, 8, 30), color=MUTED)
    a3.axvspan(*ar["counts_at_max"], color=B, alpha=0.18, lw=0)
    a3.set_xscale("log"); a3.set_xlabel("Counts at strongest peak")
    a3.set_title("(c) Counting statistics", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig8_ranges.png"); plt.close(fig)


if __name__ == "__main__" and "--fig8" in __import__("sys").argv:
    fig8()
