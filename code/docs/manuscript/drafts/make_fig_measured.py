#!/usr/bin/env python3
"""Figure of measured patterns (added 2026-11-29 after Smilgies's comment M7; unregistered, descriptive).

Selection rule, fixed before plotting: for each source group (RRUFF raw scans, opXRD CNRS/PSL,
opXRD HKUST), the first pattern by identifier that is in P, is not a train-twin, has a true space
group other than P-1, and for which the seed-0 clean Swin-T answered P-1 at top-1 while the seed-0
augmented Swin-T answered the true group at top-1.

Each panel shows the measured pattern as scored (Cu Ka1-equivalent file from the cohort build) and a
calculated reference: for opXRD, the profile simulated from the entry's stated structure with the
training simulator (Dans_Diffraction, SIMPOD settings); for RRUFF, which states no structure, the
reflection list of the sample's DIF file, converted to Cu Ka1 through d.

Two steps, because pymatgen and Dans_Diffraction live in different environments (run from JAC/):
  cohort/.venv/bin/python -I docs/manuscript/drafts/make_fig_measured.py cif
  .venv/bin/python -I docs/manuscript/drafts/make_fig_measured.py plot
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "real_data_external"
OUT = ROOT / "docs/manuscript/figures/submission"
SRC = OUT / "fig_measured_src"
GROUPS = [("rruff", "RAW", "RRUFF"), ("opxrd", "json", "CNRS"), ("opxrd", "json", "Hongkong")]


def select():
    import pandas as pd
    m = pd.read_csv(R / "cohort/labels/metadata.csv").drop(columns=["twin_level"])
    lab = pd.read_csv(R / "cohort/labels/labels.csv")
    tw = pd.read_csv(R / "cohort/labels/twin_levels.csv")[["pattern_id", "twin_level"]]
    pr = {}
    for arm, f in (("clean", "psclean521_fold0.csv"), ("aug", "psaug521_fold0.csv")):
        p = pd.read_csv(R / "predictions/primary" / f)
        pr[arm] = p.rename(columns={"pred1": f"{arm}1"})[["pattern_id", f"{arm}1"]]
    d = m.merge(lab, on="pattern_id").merge(tw, on="pattern_id").merge(pr["clean"], on="pattern_id")
    d = d.merge(pr["aug"], on="pattern_id")
    sg = d["space_group_it_number"]
    k = d[(d.in_P == True) & (d.twin_level != "train-twin") & (sg != 2) & (d.clean1 == 2) & (d.aug1 == sg)]  # noqa: E712
    picks = []
    for src, kind, contrib in GROUPS:
        g = k[(k.source == src) & (k.kind == kind) & k.contributor.str.contains(contrib, regex=False)]
        picks.append(g.sort_values("pattern_id").iloc[0].to_dict())
    return picks


def write_cifs():
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    SRC.mkdir(parents=True, exist_ok=True)
    picks = select()
    for p in picks:
        if p["source"] == "opxrd":
            s = Structure.from_dict(json.loads((R / "cohort/labels/structures" / f"{p['pattern_id']}.json").read_text()))
            CifWriter(s).write_file(SRC / f"{p['pattern_id']}.cif")
    (SRC / "selection.json").write_text(json.dumps(
        [{k: p[k] for k in ("pattern_id", "source", "source_id", "contributor", "mineral_name", "reduced_formula",
                            "symbol", "space_group_it_number", "twin_level", "clean1", "aug1", "coverage", "cu_native")}
         for p in picks], indent=1, default=str))
    print("wrote", SRC)


def hill(f: str) -> str:
    import re
    el = {}
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        el[e] = el.get(e, 0) + int(n or 1)
    order = (["C", "H"] + sorted(k for k in el if k not in ("C", "H"))) if "C" in el else list(el)  # Hill for organics
    return "".join(e + (f"$_{{{el[e]}}}$" if el[e] > 1 else "") for e in order)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from preprocessing.simpod.xrd_simulate import simulate_pattern
    sys.path.insert(0, str(Path(__file__).parent))
    from make_submission_figures import COL, INK, A, B, save  # noqa: F401  (shared style)
    picks = json.loads((SRC / "selection.json").read_text())
    names = {"P2_1/n": "P2$_1$/n"}
    fig, axes = plt.subplots(len(picks), 1, figsize=(COL, 4.9), sharex=True)
    for ax, p, letter in zip(axes, picks, "abc"):
        x, y = np.loadtxt(R / "cohort/unlabeled/patterns" / f"{p['pattern_id']}.xy", unpack=True)
        keep = (x >= 5) & (x <= 90)
        x, y = x[keep], y[keep]
        y = (y - y.min()) / (y.max() - y.min())
        ax.plot(x, y + 1.15, lw=0.5, color=B, label="measured, as scored")
        if p["source"] == "opxrd":
            c = simulate_pattern(SRC / f"{p['pattern_id']}.cif")
            ax.plot(c.two_theta_deg, c.intensity, lw=0.5, color=A, label="calculated from stated structure")
            src = f"opXRD, {'CNRS/PSL University' if 'CNRS' in p['contributor'] else 'HKUST (Guangzhou)'}"
            what = hill(p["reduced_formula"]) if "C" in p["reduced_formula"] else hill(p["reduced_formula"].replace("WO3", "WO3"))
        else:
            member = p["source_id"].split("!")[1].split("__Powder__")[0] + "__Powder__DIF_File__"
            with zipfile.ZipFile(R / "rruff/DIF.zip") as z:
                nm = [n for n in z.namelist() if n.startswith(member)][0]
                txt = z.read(nm).decode("latin-1")
            rows = []
            for line in txt.splitlines():
                f = line.split()
                if len(f) == 6:
                    try:
                        rows.append((float(f[1]), float(f[2])))
                    except ValueError:
                        pass
            inten, dsp = np.array(rows).T
            arg = 1.5406 / (2 * dsp)
            ok = arg < 1
            tth = np.degrees(2 * np.arcsin(arg[ok]))
            ax.vlines(tth, 0, inten[ok] / inten.max(), lw=0.6, color=A, label="calculated reflections (DIF)")
            src = f"RRUFF {p['source_id'].split('__')[1].split('-')[0]}, raw scan"
            what = f"{p['mineral_name']}, Ag$_2$S" if p["mineral_name"] == "Acanthite" else p["mineral_name"]
        true = names.get(p["symbol"], "P2$_1$/c") if p["space_group_it_number"] == 14 else str(p["symbol"])
        ax.set_title(f"({letter}) {src}: {what}", fontsize=6.8, loc="left", pad=1.5)
        ax.text(0.99, 0.97, f"true {true} (no. {p['space_group_it_number']})\nclean: P$\\bar{{1}}$   augmented: no. {p['aug1']}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=INK)
        ax.set_yticks([]); ax.set_xlim(5, 90); ax.set_ylim(-0.05, 2.35)
        ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=B, lw=0.8), Line2D([], [], color=A, lw=0.8),
          Line2D([], [], color=A, lw=0, marker="|", ms=6, mew=0.9)]
    fig.legend(hs, ["measured, as scored", "calculated from stated structure (b, c)", "calculated reflections, RRUFF DIF (a)"],
               loc="upper center", ncol=1, frameon=False, fontsize=6.2, bbox_to_anchor=(0.55, 1.0), handlelength=1.4)
    axes[-1].set_xlabel("2θ (°, Cu Kα$_1$)")
    fig.text(0.015, 0.5, "Normalized intensity (offset)", rotation=90, va="center", fontsize=6.8)
    fig.tight_layout(rect=(0.03, 0, 1, 0.915), h_pad=0.4)
    save(fig, "fig_measured")
    print("saved fig_measured")


if __name__ == "__main__":
    {"cif": write_cifs, "plot": plot}[sys.argv[1]]()
