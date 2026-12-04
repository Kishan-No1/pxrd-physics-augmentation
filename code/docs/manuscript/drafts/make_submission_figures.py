#!/usr/bin/env python3
"""Submission figures (2026-11-26, editor chat): Figs 1-8 redrawn at one J. Appl. Cryst. column (8.8 cm).

Same data, same values, same panels and wording as the draft figures (make_draft_figures.py,
make_mechanism_figures.py); only the layout changes, so every figure fits one column with lettering of
at least 6 pt (about 1.5 mm or more) at final size, as the Notes for Authors §4.3.2-4.3.3 ask.
Multi-panel figures are stacked vertically; Fig. 1 becomes a vertical flow; Fig. 4 puts each estimate
under its label, which also removes the clipping of the H3a/H3b labels in the draft version.
Output: 600 d.p.i. PNG, LZW TIFF and vector PDF in docs/manuscript/figures/submission/.

Run from JAC/:  .venv/bin/python -I docs/manuscript/drafts/make_submission_figures.py
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs/manuscript/figures/submission"
OUT.mkdir(parents=True, exist_ok=True)
COL = 8.8 / 2.54                       # one column, inches
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
INK, MUTED, A, B = "#222222", "#777777", "#1f5fa8", "#c4572a"
SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
SHORT = ["tric.", "mono.", "orth.", "tetr.", "trig.", "hex.", "cubic"]
RES = json.loads((ROOT / "real_data_external/analysis/results.json").read_text())
M = json.loads((ROOT / "real_data_external/analysis_unregistered/mechanism.json").read_text())
E = json.loads((ROOT / "real_data_external/analysis_exploratory/results_exploratory.json").read_text())


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=600)
    fig.savefig(OUT / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def fig1() -> None:
    steps = [("Stage 1, 13 Nov 2026", "Hypotheses, cohort rules, analysis\ncode, hashes of existing models"),
             ("Download and\ncohort build", "opXRD + RRUFF; labels hashed apart;\nfinal build 20 Nov"),
             ("Training, 15–17 Nov", "38 new models\n(no measured data on the machines)"),
             ("Amendment A, 20 Nov", "Cohort manifest, all 55 model\nhashes, scoring device, power"),
             ("Stage 3:\nblind scoring", "One run; prediction hashes tagged\nbefore labels are opened"),
             ("Analysis (once)", "Registered tests, intervals\nand outcome classes")]
    n = len(steps)
    fig, ax = plt.subplots(figsize=(COL, 3.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, n); ax.axis("off")
    for i, (head, body) in enumerate(steps):
        y = n - 1 - i
        ax.add_patch(plt.Rectangle((0.01, y + 0.1), 0.98, 0.72, fill=False, ec=INK, lw=0.7))
        ax.text(0.04, y + 0.46, head, ha="left", va="center", fontsize=7, weight="bold", linespacing=1.1)
        ax.text(0.45, y + 0.46, body, ha="left", va="center", fontsize=6.5, color=INK, linespacing=1.15)
        if i < n - 1:
            ax.annotate("", xy=(0.5, y - 0.18), xytext=(0.5, y + 0.1), arrowprops=dict(arrowstyle="->", lw=0.7))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "fig1_design")


def fig2() -> None:
    f = json.loads((ROOT / "real_data_external/cohort/flow.json").read_text())
    fl = f["flow"]
    read = sum(v for k, v in fl.items() if k.startswith("read/"))
    rows = [("Files read (opXRD JSON, RRUFF RAW,\nProcessed, DIF)", read),
            ("Not a measured X-ray powder pattern (rule 1)", -(fl["excluded/r1_calculated"] + fl["excluded/r1_calculated_dif"]
                                                              + fl["excluded/r1_contributor_excluded"] + fl["excluded/not_a_powder_pattern_file"]
                                                              + fl["excluded/parse_failed"])),
            ("Not single-phase or unlabelled (rule 2)", -(fl["excluded/r2_multiphase"] + fl["excluded/r2_unlabelled"])),
            ("No valid space-group label (rule 3)", -fl["excluded/r3_no_valid_label"]),
            ("Wavelength unknown (rule 4)", -fl["excluded/r4_no_wavelength"]),
            ("Insufficient angular coverage (rule 5)", -fl["excluded/r5_coverage"]),
            ("RRUFF Processed file where a RAW file exists", -fl["excluded/s61_processed_but_raw_exists"]),
            ("Eligible", fl["eligible_after_6.3"]),
            ("Matches one of the 20 development patterns", -fl["excluded/s65_matches_original20"]),
            ("Cohort", f["n_cohort"]),
            (f"P: one per structure cluster\n(RRUFF {f['P_by_source']['rruff']}, opXRD {f['P_by_source']['opxrd']})", f["n_P"])]
    fig, ax = plt.subplots(figsize=(COL, 3.1)); ax.axis("off"); ax.set_ylim(0, 1); ax.set_xlim(0, 1)
    for i, (lab, v) in enumerate(rows):
        y = 0.96 - 0.92 * i / (len(rows) - 1)
        bold = lab.startswith(("Files", "Eligible", "Cohort", "P:"))
        ax.text(0.0, y, lab, fontsize=6.8, weight="bold" if bold else "normal", va="center", linespacing=1.1,
                color=INK if bold or v >= 0 else MUTED)
        ax.text(1.0, y, f"{v:+,}" if v < 0 else f"{v:,}", fontsize=6.8, ha="right", va="center",
                weight="bold" if bold else "normal", color=INK if bold else MUTED)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03)
    save(fig, "fig2_cohort")


def fig3() -> None:
    from preprocessing.simpod.augment import augment_pattern, effect_streams, sample_params
    from preprocessing.simpod.config import TWO_THETA_GRID_DEG
    from preprocessing.simpod.xrd_simulate import Pattern
    order = pd.read_parquet(ROOT / "training/output/patterns_f16_papersplit.order.parquet")
    mm = np.load(ROOT / "training/output/patterns_f16_papersplit.npy", mmap_mode="r")
    idx = int(np.flatnonzero(order["split"].to_numpy() == "fold0")[0])
    clean = Pattern(two_theta_deg=TWO_THETA_GRID_DEG.copy(), intensity=np.asarray(mm[idx], dtype=np.float64))
    p = sample_params(np.random.default_rng(7))
    on = dict(background_applied=True, broadening_applied=True, zero_shift_applied=True, noise_applied=True,
              preferred_orientation_applied=True)
    full = dataclasses.replace(p, **on)
    alone = {k: dataclasses.replace(p, **{kk: (kk == k) for kk in on}) for k in on}
    names = {"broadening_applied": "Peak broadening", "preferred_orientation_applied": "Intensity reweighting",
             "background_applied": "Background", "zero_shift_applied": "Angular shift",
             "noise_applied": "Counting noise"}
    panels = [("Calculated pattern (no augmentation)", clean.intensity),
              ("All effects", augment_pattern(clean, full, None, effect_streams(7)).intensity)]
    panels += [(names[k], augment_pattern(clean, alone[k], None, effect_streams(7)).intensity) for k in names]
    fig, axes = plt.subplots(len(panels), 1, figsize=(COL, 5.6), sharex=True)
    for ax, (t, y) in zip(axes, panels):
        ax.plot(TWO_THETA_GRID_DEG, y, lw=0.45, color=A if t.startswith("Calc") else B)
        ax.set_title(t, fontsize=6.8, loc="left", pad=1.5); ax.set_yticks([]); ax.set_xlim(5, 90)
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel("2θ (°, Cu Kα)")
    fig.text(0.015, 0.5, "Normalized intensity", rotation=90, va="center", fontsize=6.8)
    fig.tight_layout(rect=(0.03, 0, 1, 1), h_pad=0.35)
    save(fig, "fig3_augmentation")
    (OUT / "fig3_source.txt").write_text(f"COD {order['cod_id'].iloc[idx]}, space group {order['sg_number'].iloc[idx]}, "
                                         f"fold-0 row {idx}; parameters from sample_params(default_rng(7)), all effects forced on\n")


def fig4() -> None:
    r = RES
    rows = [("H1: Swin-T, P", r["family1"]["H1"]), ("H2-out: Swin-T, twin level none", r["family1"]["H2-out"]),
            ("H2-in: Swin-T, train-twins", r["reports"]["H2-in"]),
            ("H3a: broadening removed", r["family2"]["H3a"]),
            ("H3b: background removed", r["family2"]["H3b"]),
            ("H5: 1D CNN, P", r["family2"]["H5"])]
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    lo_all = min(100 * d["lo"] for _, d in rows); hi_all = max(100 * d["hi"] for _, d in rows)
    labels = []
    for i, (lab, d) in enumerate(rows[::-1]):
        e, lo, hi = 100 * d["estimate"], 100 * d["lo"], 100 * d["hi"]
        ax.plot([lo, hi], [i, i], color=INK, lw=1.0)
        ax.plot(e, i, "o", color=B if "H2-in" not in lab else MUTED, ms=4)
        cls = d.get("class", {}).get("outcome", "descriptive")
        labels.append(f"{lab}\n{e:+.1f} ({lo:+.1f}, {hi:+.1f}) {cls}")
    ax.axvline(0, color=MUTED, lw=0.7); ax.axvline(3, color=MUTED, lw=0.7, ls="--")
    ax.set_xlim(min(-2, lo_all - 2), hi_all + 2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=6.3, linespacing=1.15)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Top-5 difference (pp), 95% interval\n(H3a, H3b: full − removal; dashed: 3 pp)",
                  fontsize=6.3)
    fig.tight_layout()
    save(fig, "fig4_confirmatory")


def fig5() -> None:
    acc = RES["reports"]["accuracy_P"]

    def top5(tag):
        d = acc[tag]["top5"]
        return 100 * d.get("acc", d.get("rate", d["k"] / d["n"] if "k" in d else np.nan))
    seeds = range(5)
    sfx = lambda s: "" if s == 0 else f"_s{s}"  # noqa: E731
    sw = [top5(f"psaug521_fold0{sfx(s)}") - top5(f"psclean521_fold0{sfx(s)}") for s in seeds]
    od = [top5(f"cnn1d_aug_fold0_s{s}") - top5(f"cnn1d_clean_fold0_s{s}") for s in seeds]
    arms = ["no_broadening", "no_background", "no_noise", "no_zero_shift", "no_texture"]
    lab = {"no_broadening": "broadening", "no_background": "background", "no_noise": "noise",
           "no_zero_shift": "shift", "no_texture": "reweighting"}
    abl = {a: [top5(f"abl_full{sfx(s)}") - top5(f"abl_{a}{sfx(s)}") for s in seeds] for a in arms}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 4.0))
    a1.plot(list(seeds), sw, "o-", color=B, label="Swin-T", ms=3.5, lw=1)
    a1.plot(list(seeds), od, "s-", color=A, label="1D CNN", ms=3.5, lw=1)
    a1.axhline(0, color=MUTED, lw=0.7); a1.set_xticks(list(seeds)); a1.set_xlabel("Training seed")
    a1.set_ylabel("Augmented − clean\ntop-5 (pp)"); a1.legend(frameon=False)
    a1.set_title("(a) Gain per seed pair (measured, P)", loc="left")
    m = [np.mean(abl[a]) for a in arms]; sd = [np.std(abl[a], ddof=1) for a in arms]
    a2.bar(range(len(arms)), m, yerr=sd, color=MUTED, capsize=2.5, error_kw={"lw": 0.7})
    for i, a in enumerate(arms):
        a2.plot([i] * 5, abl[a], ".", color=INK, ms=2.5)
    a2.axhline(0, color=INK, lw=0.6); a2.set_xticks(range(len(arms))); a2.set_xticklabels([lab[a] for a in arms], rotation=25, ha="right", rotation_mode="anchor")
    a2.set_ylabel("Full − removal\ntop-5 (pp)"); a2.set_title("(b) Effect removed (measured, P)", loc="left")
    fig.tight_layout(h_pad=1.0)
    save(fig, "fig5_seeds")
    (OUT / "fig5_values.json").write_text(json.dumps({"swin": sw, "cnn1d": od, "ablation": abl}, indent=1))


def fig6() -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 4.4), gridspec_kw={"height_ratios": [1, 1.1]})
    x = np.arange(len(SYSTEMS)); w = 0.27
    series = [("True", M["true_system_shares"], "#bbbbbb"), ("Clean", M["arms"]["swin_clean"]["system_shares"], A),
              ("Augmented", M["arms"]["swin_aug"]["system_shares"], B)]
    for k, (lab, d, c) in enumerate(series):
        a1.bar(x + (k - 1) * w, [100 * d[s] for s in SYSTEMS], w, color=c, label=lab,
               hatch="////" if lab == "Augmented" else None, edgecolor="white" if lab == "Augmented" else None,
               lw=0)
    a1.set_xticks(x); a1.set_xticklabels(SHORT); a1.set_ylabel("Share of P (%)")
    a1.set_title("(a) Top-1 crystal system, Swin-T", loc="left"); a1.legend(frameon=False)
    corp = [("clean", "swin_clean"), ("full", "abl_full"), ("− broadening", "abl_no_broadening"),
            ("− background", "abl_no_background"), ("− noise", "abl_no_noise"), ("− shift", "abl_no_zero_shift"),
            ("− reweighting", "abl_no_texture")]
    v = [100 * M["arms"][k]["share_P-1"] for _, k in corp]
    cols = [A, B] + [MUTED] * 5
    a2.barh(range(len(corp))[::-1], v, color=cols)
    for i, val in zip(range(len(corp))[::-1], v):
        a2.text(val + 1, i, f"{val:.0f}%", va="center", fontsize=6.5)
    a2.axvline(100 * M["true_share_P-1"], color=INK, lw=0.7, ls="--")
    T1 = json.loads((ROOT / "real_data_external/analysis_unregistered/tier1.json").read_text())
    a2.axvline(100 * T1["T2_prior_fix"]["train_share_P-1"], color=INK, lw=0.7, ls=":")
    a2.set_yticks(range(len(corp))[::-1]); a2.set_yticklabels([l for l, _ in corp])
    a2.set_xlabel("Share of P predicted P-1 (%)"); a2.set_xlim(0, 80)
    a2.set_title("(b) Training corpus (Swin-T)", loc="left")
    fig.tight_layout(h_pad=1.0)
    save(fig, "fig6_collapse")


def fig7() -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 4.6))
    bd = E["breakdowns"]["crystal_system"]
    for i, s in enumerate(SYSTEMS):
        d = bd[s]
        a1.plot([100 * d["lo"], 100 * d["hi"]], [i, i], color=INK, lw=1.0)
        a1.plot(100 * d["estimate"], i, "o", color=B, ms=3.5)
    a1.axvline(0, color=MUTED, lw=0.7)
    a1.set_yticks(range(len(SYSTEMS))); a1.set_yticklabels([f"{s} ({bd[s]['n']})" for s in SYSTEMS])
    a1.invert_yaxis(); a1.set_xlabel("Augmented − clean top-5 (pp), 95% interval")
    a1.set_title("(a) By true crystal system (exploratory)", loc="left")
    qs = [int(q) for q in M["selective"]["swin_aug"]]
    for arm, c, lab in (("swin_clean", A, "clean"), ("swin_aug", B, "augmented")):
        mk = "o" if arm == "swin_aug" else None
        a2.plot(qs, [100 * M["selective"][arm][str(q)]["top5"] for q in qs], "-", color=c, lw=1, marker=mk, ms=2.5,
                label=f"{lab}, top-5")
        a2.plot(qs, [100 * M["selective"][arm][str(q)]["top1"] for q in qs], "--", color=c, lw=1, marker=mk, ms=2.5,
                label=f"{lab}, top-1")
    a2.set_xlabel("Most confident patterns kept (% of P)"); a2.set_ylabel("Accuracy (%)")
    a2.set_ylim(0, 92); a2.set_xlim(100, 10)
    a2.set_title("(b) Accuracy vs confidence, Swin-T\n(unregistered)", loc="left")
    a2.legend(frameon=False, ncol=2, loc="upper left", fontsize=6.2)
    fig.tight_layout(h_pad=1.0)
    save(fig, "fig7_systems_confidence")


def fig8() -> None:
    S = json.loads((ROOT / "real_data_external/analysis_exploratory/cohort_stats/summary.json").read_text())
    ar = S["augmentation_ranges"]
    meta = pd.read_csv(ROOT / "real_data_external/cohort/labels/metadata.csv", dtype=str).set_index("pattern_id")
    P = meta.index[meta["in_P"] == "True"]
    ps = pd.read_csv(ROOT / "real_data_external/analysis_exploratory/cohort_stats/per_pattern.csv",
                     dtype={"pattern_id": str}).set_index("pattern_id").loc[P]
    fig = plt.figure(figsize=(COL, 4.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    a1 = fig.add_subplot(gs[0, :]); a2 = fig.add_subplot(gs[1, 0]); a3 = fig.add_subplot(gs[1, 1])
    env = ar["fwhm_envelope_deg_at_30_60_90"]
    xs = np.array([30.0, 60.0, 90.0]); lo = np.array([env[k][0] for k in ("30", "60", "90")])
    hi = np.array([env[k][1] for k in ("30", "60", "90")])
    xx = np.linspace(5, 90, 50)
    a1.fill_between(xx, np.interp(xx, xs, lo), np.interp(xx, xs, hi), color=B, alpha=0.18, lw=0, label="training range")
    for so, mk in (("rruff", "o"), ("opxrd", "^")):
        m = ps["source"] == so
        a1.plot(ps.loc[m, "fwhm_at_deg"], ps.loc[m, "fwhm_deg"], mk, ms=1.3, color=INK, alpha=0.45,
                label="RRUFF" if so == "rruff" else "opXRD")
    a1.set_yscale("log"); a1.set_xlabel("2θ of measured peak (°)"); a1.set_ylabel("FWHM (°)")
    a1.set_title("(a) Peak width", loc="left"); a1.legend(frameon=False, markerscale=2.5, fontsize=6.2)
    v = ps["background_peak_ratio"].to_numpy(float)
    a2.hist(np.clip(v, 1e-3, 1.5), bins=np.logspace(-3, 0.2, 30), color=MUTED)
    a2.axvspan(*ar["background_peak_ratio"], color=B, alpha=0.18, lw=0)
    a2.set_xscale("log"); a2.set_xlabel("Background /\nstrongest peak"); a2.set_ylabel("Patterns")
    a2.set_title("(b) Background", loc="left")
    c = ps["counts_equivalent"].to_numpy(float); c = c[np.isfinite(c) & (c > 0)]
    a3.hist(c, bins=np.logspace(1, 8, 30), color=MUTED)
    a3.axvspan(*ar["counts_at_max"], color=B, alpha=0.18, lw=0)
    a3.set_xscale("log"); a3.set_xlabel("Counts at\nstrongest peak")
    a3.set_title("(c) Counting statistics", loc="left")
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    save(fig, "fig8_ranges")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f()
    print("figures in", OUT)
