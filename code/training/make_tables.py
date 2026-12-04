#!/usr/bin/env python3
"""Manuscript tables and figures from the Stage 3 outputs (D-39). Numbers reach the paper only through
these generated files, never typed by hand.

    .venv/bin/python training/make_tables.py --analysis real_data_external/analysis \\
        [--exploratory real_data_external/analysis_exploratory] [--synthetic docs/journal_extension/results/synthetic_dedup.json] \\
        --out docs/manuscript

Writes tables/confirmatory.tex, tables/sensitivity.tex, tables/accuracy.tex, tables/cohort.tex,
tables/synthetic.tex (if given), tables/exploratory.tex (if given) and figures/forest.pdf.
Effect sizes and intervals lead (§9.5); "significant" appears nowhere in the generated text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PP = lambda x: f"{100 * x:+.1f}"  # noqa: E731


def ci(d: dict) -> str:
    return f"{PP(d['estimate'])} [{PP(d['lo'])}, {PP(d['hi'])}]"


def table(path: Path, caption: str, label: str, cols: str, header: list[str], rows: list[list[str]]) -> None:
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    path.write_text(f"""\\begin{{table}}[t]\\centering\\small
\\caption{{{caption}}}\\label{{{label}}}
\\begin{{tabular}}{{{cols}}}\\toprule
{' & '.join(header)} \\\\\\midrule
{body}
\\bottomrule\\end{{tabular}}\\end{{table}}
""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--exploratory", type=Path)
    ap.add_argument("--synthetic", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = json.loads((a.analysis / "results.json").read_text())
    tdir, fdir = a.out / "tables", a.out / "figures"
    tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    tex = lambda s: s.replace("_", r"\_").replace("%", r"\%")  # noqa: E731

    hyp = {**r["family1"], **r["family2"]}
    rows, forest = [], []
    for h in ("H1", "H2-out", "H3a", "H3b", "H5"):
        d = hyp.get(h)
        if not d or not d.get("tested", "estimate" in d):
            rows.append([h, "--", "--", "--", tex(d.get("reason", "not tested") if d else "not tested")]); continue
        p = d.get("p_holm", d["p"])
        rows.append([h, str(d["n"]), ci(d), f"{p:.3g}", d["class"]["outcome"]])
        forest.append((h, d))
    table(tdir / "confirmatory.tex", "Confirmatory comparisons as defined in §4 (treatment minus reference top-5 accuracy, pp, 95\\% interval). "
          "Family 2 p-values are Holm-adjusted.", "tab:confirmatory", "lrrrl",
          ["Hypothesis", "$n$", "$\\Delta$ [95\\% CI]", "$p$", "Outcome"], rows)

    s = r["sensitivity_H1"]
    srows = [["Two-way bootstrap", "--", f"[{PP(s['two_way_bootstrap']['lo'])}, {PP(s['two_way_bootstrap']['hi'])}]", "--"],
             ["Seeds with $\\Delta_s>0$", "--", f"{s['seeds_with_positive_delta']} of {len(s['per_seed_delta'])}", "--"],
             ["Contributor-clustered sign flip", str(s["contributor_clustered"]["n_clusters"]), "--",
              f"{s['contributor_clustered']['p']:.3g}"]]
    for k, name in (("all_included", "All included patterns"), ("cu_native_only", "Cu-native only"),
                    ("zero_fill", "Zero fill"), ("input_8bit", "8-bit input")):
        d = s[k]
        if d.get("tested"):
            srows.append([name, str(d["n"]), ci(d), f"{d['p']:.3g}"]); forest.append((f"H1: {name}", d))
    table(tdir / "sensitivity.tex", "Sensitivity analyses of H1 (§9.2).", "tab:sensitivity", "lrrr",
          ["Analysis", "$n$", "$\\Delta$ [95\\% CI]", "$p$"], srows)

    acc = r["reports"]["accuracy_P"]
    arows = [[tex(t), f"{100 * v['top5']['acc']:.1f} [{100 * v['top5']['lo']:.1f}, {100 * v['top5']['hi']:.1f}]"
              if isinstance(v.get("top5"), dict) else "--"] for t, v in sorted(acc.items())]
    table(tdir / "accuracy.tex", "Top-5 accuracy on P with Wilson 95\\% intervals, every model.", "tab:accuracy",
          "lr", ["Model", "Top-5 (\\%)"], arows)

    cd = r["reports"]["cohort_description"]
    crows = [[tex(k), tex(json.dumps(v)[:80])] for k, v in cd.items()]
    table(tdir / "cohort.tex", "Measured cohort (§9.3).", "tab:cohort", "lp{10cm}", ["Item", "Value"], crows)

    if a.synthetic and a.synthetic.exists():
        sy = json.loads(a.synthetic.read_text())
        syrows = [[tex(t), f"{m['full_top5']:.2f}", f"{m['dedup_top5']:.2f}", f"{m['dup_top5']:.1f}"]
                  for t, m in sy["models"].items() if "dedup_top5" in m]
        table(tdir / "synthetic.tex", f"Synthetic test top-5 (\\%): full ({sy['n_test']:,} rows) and deduplicated "
              f"({sy['n_dedup']:,} rows; {sy['n_duplicate']} rows share a structure or pattern key with training).",
              "tab:synthetic", "lrrr", ["Model", "Full", "Deduplicated", "Duplicate rows"], syrows)
    if a.exploratory and (a.exploratory / "results_exploratory.json").exists():
        ex = json.loads((a.exploratory / "results_exploratory.json").read_text())
        erows = []
        for e, d in ex["removals"].items():
            if "estimate" in d: erows.append([f"Removal of {tex(e)}", str(d["n"]), ci(d)])
        for v in ("explore_snip", "explore_lp"):
            for k, d in ex.get(v, {}).items():
                if "estimate" in d: erows.append([tex(f"{v}: {k}"), str(d["n"]), ci(d)])
        if "estimate" in ex.get("P_plus_original20", {}):
            erows.append(["P plus the original 20", str(ex["P_plus_original20"]["n"]), ci(ex["P_plus_original20"])])
        table(tdir / "exploratory.tex", "Exploratory comparisons (§9.4; no confirmatory claims).", "tab:exploratory",
              "lrr", ["Comparison", "$n$", "$\\Delta$ [95\\% CI]"], erows)

    fig, ax = plt.subplots(figsize=(6, 0.4 * len(forest) + 1))
    for i, (name, d) in enumerate(reversed(forest)):
        ax.errorbar(100 * d["estimate"], i, xerr=[[100 * (d["estimate"] - d["lo"])], [100 * (d["hi"] - d["estimate"])]],
                    fmt="o", color="black", capsize=3)
    ax.set_yticks(range(len(forest)), [n for n, _ in reversed(forest)])
    for x in (-3, 0, 3):
        ax.axvline(x, color="grey", lw=0.8, ls="--" if x else "-")
    ax.set_xlabel("Augmented minus clean top-5 accuracy (pp), 95% interval")
    fig.tight_layout(); fig.savefig(fdir / "forest.pdf"); plt.close(fig)
    print(f"wrote {sorted(p.name for p in tdir.iterdir())} and figures/forest.pdf")


if __name__ == "__main__":
    main()
