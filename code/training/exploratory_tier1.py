#!/usr/bin/env python3
"""UNREGISTERED exploratory analyses, Tier 1 of RESULTS_AUDIT_PLAN.md (written 2026-11-21, after Stage 3).

Uses only the hash-checked Stage 3 prediction files (primary/), the label file, the cohort metadata and the registered
cohort statistics (analysis_exploratory/cohort_stats/). Nothing is re-scored; the original 20 rows are skipped.

  T1  augmentation ranges vs measured statistics (summary of the registered §9.4 output, for the paper)
  T2  is augmentation a prior fix? EM label-shift adjustment (Saerens, Latinne & Decaestecker 2002) of every model's
      softmax using only the unlabelled P; plus an oracle adjustment to the true P class frequencies (uses labels;
      an upper bound for any prior correction)
  T3  per-pattern gain (augmented − clean, and full − removal for each ablation) by tertiles of measured background
      ratio, FWHM and count level, with pattern-bootstrap 95% intervals
  T4  H2-out vs H1: composition of the twin-level "none" stratum and a crystal-system-standardized Δ
  T5  top-k accuracy k = 1..10 and five-seed softmax ensembles

Run from JAC/:  .venv/bin/python -I training/exploratory_tier1.py
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COH = ROOT / "real_data_external/cohort"
PRED = ROOT / "real_data_external/predictions/primary"
STATS = ROOT / "real_data_external/analysis_exploratory/cohort_stats"
OUT = ROOT / "real_data_external/analysis_unregistered"
SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
SEEDS = range(5)
RNG = np.random.default_rng(20261121)


def tag(arm: str, s: int) -> str:
    return {"swin_clean": f"psclean521_fold0{'' if s == 0 else f'_s{s}'}",
            "swin_aug": f"psaug521_fold0{'' if s == 0 else f'_s{s}'}",
            "cnn_clean": f"cnn1d_clean_fold0_s{s}", "cnn_aug": f"cnn1d_aug_fold0_s{s}"}.get(
        arm, f"abl_{arm}{'' if s == 0 else f'_s{s}'}")


ABL = ["full", "no_broadening", "no_background", "no_noise", "no_zero_shift", "no_texture"]


def system_of(sg: int) -> str:
    for hi, name in ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"),
                     (167, "trigonal"), (194, "hexagonal"), (230, "cubic")):
        if sg <= hi:
            return name
    raise ValueError(sg)


def verify_hashes() -> None:
    n = 0
    for line in (PRED.parent / "SHA256SUMS").read_text().splitlines():
        if line.strip() and line.split(maxsplit=1)[1].startswith("primary/"):
            h, name = line.split(maxsplit=1)
            n += 1
            if hashlib.sha256((PRED.parent / name).read_bytes()).hexdigest() != h:
                raise SystemExit(f"hash mismatch: {name}")
    if n < 100:
        raise SystemExit("too few primary hashes")


def boot_ci(x: np.ndarray, B: int = 4000) -> list[float]:
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def topk_hits(sm: np.ndarray, y0: np.ndarray, k: int) -> np.ndarray:
    """y0: 0-based class index. Ties broken towards the lower index (stable sort)."""
    order = np.argsort(-sm, axis=1, kind="stable")[:, :k]
    return (order == y0[:, None]).any(1)


def em_prior(sm: np.ndarray, prior_train: np.ndarray, strength: float = 1.0, iters: int = 500,
             tol: float = 1e-9) -> np.ndarray:
    """MAP-EM label-shift adjustment: Saerens et al. (2002) with a Dirichlet prior centred on the training prior whose
    weight equals `strength` times the number of patterns (plain EM, strength 0, collapses on these miscalibrated
    models). Uses no labels."""
    n = len(sm)
    pi = prior_train.copy()
    for _ in range(iters):
        adj = sm * (pi / prior_train)
        adj /= adj.sum(1, keepdims=True)
        new = (adj.sum(0) + strength * n * prior_train) / (n + strength * n)
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            break
    adj = sm * (pi / prior_train)
    return adj / adj.sum(1, keepdims=True)


def p1_matched(sm: np.ndarray, target_share: float) -> np.ndarray:
    """Scale the P-1 probability (class index 1) by the factor that makes the share of top-1 P-1 answers on the
    unlabelled patterns equal its training-set share. Uses no labels."""
    lo, hi = 1e-6, 1.0
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        t = sm.copy(); t[:, 1] *= mid
        if np.mean(np.argmax(t, 1) == 1) > target_share:
            hi = mid
        else:
            lo = mid
    t = sm.copy(); t[:, 1] *= lo
    return t / t.sum(1, keepdims=True)


def main() -> None:
    verify_hashes()
    meta = pd.read_csv(COH / "labels/metadata.csv", dtype=str).set_index("pattern_id")
    lab = pd.read_csv(COH / "labels/labels.csv", dtype={"pattern_id": str}).set_index("pattern_id")
    twin = pd.read_csv(COH / "labels/twin_levels.csv", dtype=str).set_index("pattern_id")["twin_level"]
    P = sorted(meta.index[meta["in_P"] == "True"])
    rows0 = list(csv.DictReader(open(PRED / f"{tag('swin_clean', 0)}.csv")))
    pos = {r["pattern_id"]: k for k, r in enumerate(rows0)}
    keep = np.array([pos[i] for i in P])
    y = lab.loc[P, "space_group_it_number"].to_numpy(int)
    y0 = y - 1
    sysP = np.array([system_of(int(g)) for g in y])

    sm = {}
    for arm in ["swin_clean", "swin_aug", "cnn_clean", "cnn_aug"] + ABL:
        for s in SEEDS:
            t = tag(arm, s)
            r = [x["pattern_id"] for x in csv.DictReader(open(PRED / f"{t}.csv"))]
            if r != [x["pattern_id"] for x in rows0]:
                raise SystemExit(f"row order differs: {t}")
            sm[(arm, s)] = np.load(PRED / f"{t}.softmax.npy")[keep].astype(np.float64)
    hit5 = {k: topk_hits(v, y0, 5).astype(float) for k, v in sm.items()}
    hit1 = {k: topk_hits(v, y0, 1).astype(float) for k, v in sm.items()}
    acc = lambda h, arm: float(np.mean([h[(arm, s)].mean() for s in SEEDS]))  # noqa: E731
    res = {"note": "UNREGISTERED exploratory (Tier 1, 2026-11-21); P only; means over seeds 0-4.", "n_P": len(P)}

    # T1
    cs = json.loads((STATS / "summary.json").read_text())
    res["T1_ranges"] = {"augmentation_ranges": cs["augmentation_ranges"], "measured_all": cs["groups"]["all"],
                        "by_source": {k: v for k, v in cs["groups"].items() if k != "all"}}

    # T2
    folds = pd.read_parquet(ROOT / "training/output/folds_papersplit.parquet", columns=["sg_number", "split"])
    cnt = folds.loc[folds["split"] == "fold0", "sg_number"].value_counts()
    prior_train = np.array([cnt.get(c, 0) for c in range(1, 231)], float)
    prior_train = (prior_train + 1) / (prior_train + 1).sum()
    prior_true = np.bincount(y0, minlength=230).astype(float)
    prior_true = (prior_true + 1e-6) / (prior_true + 1e-6).sum()
    T2 = {"methods": {"raw": "no adjustment",
                      "map_em_s0.1": "MAP-EM, Dirichlet weight 0.1 x n (unlabelled)",
                      "map_em_s1": "MAP-EM, Dirichlet weight 1 x n (unlabelled)",
                      "p1_matched": "P-1 scaled to its training share of top-1 answers (unlabelled)",
                      "oracle_true_prior": "rescaled to the true class frequencies of P (uses labels)"},
          "plain_em_note": "plain EM (no Dirichlet prior) collapses: top-5 below 1% for Swin-T, so it is not reported"}
    for arm in ["swin_clean", "swin_aug", "cnn_clean", "cnn_aug"]:
        out = {k: {"top1": [], "top5": [], "share_P-1": []} for k in T2["methods"]}
        for s in SEEDS:
            x = sm[(arm, s)]
            o = x * (prior_true / prior_train); o /= o.sum(1, keepdims=True)
            for k, adj in (("raw", x), ("map_em_s0.1", em_prior(x, prior_train, 0.1)), ("map_em_s1", em_prior(x, prior_train, 1.0)),
                           ("p1_matched", p1_matched(x, float(prior_train[1]))), ("oracle_true_prior", o)):
                out[k]["top1"].append(topk_hits(adj, y0, 1).mean()); out[k]["top5"].append(topk_hits(adj, y0, 5).mean())
                out[k]["share_P-1"].append(float(np.mean(np.argmax(adj, 1) == 1)))
        T2[arm] = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in out.items()}
    for fam, (c, g) in {"swin": ("swin_clean", "swin_aug"), "cnn": ("cnn_clean", "cnn_aug")}.items():
        T2[f"{fam}_gain_top5"] = {k: T2[g][k]["top5"] - T2[c][k]["top5"] for k in T2["methods"]}
        T2[f"{fam}_best_clean_fix_vs_aug_raw_top5"] = max(T2[c][k]["top5"] for k in T2["methods"] if k != "oracle_true_prior") - T2[g]["raw"]["top5"]
    T2["train_share_P-1"] = float(prior_train[1])
    res["T2_prior_fix"] = T2

    # T3
    ps = pd.read_csv(STATS / "per_pattern.csv", dtype={"pattern_id": str}).set_index("pattern_id").loc[P]
    d_aug = np.mean([hit5[("swin_aug", s)] - hit5[("swin_clean", s)] for s in SEEDS], 0)
    d_abl = {r: np.mean([hit5[("full", s)] - hit5[(r, s)] for s in SEEDS], 0) for r in ABL[1:]}
    T3 = {}
    for prop in ["background_peak_ratio", "fwhm_deg", "counts_equivalent"]:
        v = ps[prop].to_numpy(float)
        ok = np.isfinite(v)
        q = np.nanpercentile(v[ok], [100 / 3, 200 / 3])
        bins = np.where(~ok, -1, np.digitize(v, q))
        T3[prop] = {"cuts": [float(x) for x in q], "bins": {}}
        for b, name in enumerate(["low", "mid", "high"]):
            m = bins == b
            e = {"n": int(m.sum()), "range": [float(np.nanmin(v[m])), float(np.nanmax(v[m]))],
                 "aug_minus_clean": {"est": float(d_aug[m].mean()), "ci": boot_ci(d_aug[m])},
                 "clean_top5": float(np.mean([hit5[("swin_clean", s)][m].mean() for s in SEEDS])),
                 "aug_top5": float(np.mean([hit5[("swin_aug", s)][m].mean() for s in SEEDS]))}
            for r in ABL[1:]:
                e[f"full_minus_{r}"] = {"est": float(d_abl[r][m].mean()), "ci": boot_ci(d_abl[r][m])}
            T3[prop]["bins"][name] = e
    res["T3_gain_vs_properties"] = T3
    srcP = meta.loc[P, "source"].to_numpy()
    T3b = {}
    for prop, eff in (("fwhm_deg", "no_broadening"), ("counts_equivalent", "no_noise"), ("background_peak_ratio", "no_background")):
        for so in sorted(set(srcP)):
            m = srcP == so
            v = ps[prop].to_numpy(float)[m]
            b = np.digitize(v, np.nanpercentile(v, [100 / 3, 200 / 3]))
            T3b[f"{prop}/{so}"] = [{"n": int((b == k).sum()),
                                    "aug_minus_clean": float(d_aug[m][b == k].mean()),
                                    f"full_minus_{eff}": float(d_abl[eff][m][b == k].mean()),
                                    f"full_minus_{eff}_ci": boot_ci(d_abl[eff][m][b == k])} for k in range(3)]
    res["T3b_within_source"] = T3b

    # T4
    tw = twin.reindex(P).to_numpy()
    none = tw == "none"
    src = meta.loc[P, "source"].to_numpy()
    comp = {}
    for nm, m in (("none", none), ("rest", ~none)):
        comp[nm] = {"n": int(m.sum()),
                    "systems": {s: float(np.mean(sysP[m] == s)) for s in SYSTEMS},
                    "sources": {k: float(np.mean(src[m] == k)) for k in sorted(set(src))},
                    "clean_top5": float(np.mean([hit5[("swin_clean", s)][m].mean() for s in SEEDS])),
                    "aug_top5": float(np.mean([hit5[("swin_aug", s)][m].mean() for s in SEEDS])),
                    "delta": float(d_aug[m].mean())}
    w_all = {s: float(np.mean(sysP == s)) for s in SYSTEMS}
    per_sys_none = {s: float(d_aug[none & (sysP == s)].mean()) if (none & (sysP == s)).sum() else None for s in SYSTEMS}
    per_sys_rest = {s: float(d_aug[~none & (sysP == s)].mean()) if (~none & (sysP == s)).sum() else None for s in SYSTEMS}
    std_none = sum(w_all[s] * per_sys_none[s] for s in SYSTEMS if per_sys_none[s] is not None) / \
        sum(w_all[s] for s in SYSTEMS if per_sys_none[s] is not None)
    std_rest = sum(w_all[s] * per_sys_rest[s] for s in SYSTEMS if per_sys_rest[s] is not None)
    res["T4_h2out"] = {"composition": comp, "delta_by_system_none": per_sys_none, "delta_by_system_rest": per_sys_rest,
                       "n_by_system_none": {s: int((none & (sysP == s)).sum()) for s in SYSTEMS},
                       "system_standardized_delta_none": std_none, "system_standardized_delta_rest": std_rest,
                       "by_twin_level": {lv: {"n": int((tw == lv).sum()), "delta": float(d_aug[tw == lv].mean()),
                                              "clean_top5": float(np.mean([hit5[("swin_clean", s)][tw == lv].mean() for s in SEEDS])),
                                              "aug_top5": float(np.mean([hit5[("swin_aug", s)][tw == lv].mean() for s in SEEDS]))}
                                         for lv in sorted(set(tw))}}

    # T5
    T5 = {"topk": {}, "seed_ensemble": {}}
    for arm in ["swin_clean", "swin_aug", "cnn_clean", "cnn_aug"]:
        T5["topk"][arm] = {k: float(np.mean([topk_hits(sm[(arm, s)], y0, k).mean() for s in SEEDS])) for k in range(1, 11)}
        ens = np.mean([sm[(arm, s)] for s in SEEDS], 0)
        T5["seed_ensemble"][arm] = {f"top{k}": float(topk_hits(ens, y0, k).mean()) for k in (1, 3, 5, 10)}
    T5["prior_baseline_topk"] = {}
    order_prior = np.argsort(-prior_train, kind="stable")
    for k in range(1, 11):
        T5["prior_baseline_topk"][k] = float(np.mean(np.isin(y0, order_prior[:k])))
    res["T5_topk"] = T5

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tier1.json").write_text(json.dumps(res, indent=1))
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    pp = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    L = ["# Tier 1 exploratory analyses (UNREGISTERED)", "", res["note"], "", "## T2 Prior fix (top-1 / top-5 / share answered P-1)", "",
         "| Arm | " + " | ".join(T2["methods"]) + " |", "|---|" + "---|" * len(T2["methods"])]
    for arm in ["swin_clean", "swin_aug", "cnn_clean", "cnn_aug"]:
        L.append(f"| {arm} | " + " | ".join(f"{pc(T2[arm][k]['top1'])} / {pc(T2[arm][k]['top5'])} / {pc(T2[arm][k]['share_P-1'])}"
                                       for k in T2["methods"]) + " |")
    L.append("")
    for k, v in T2["methods"].items():
        L.append(f"- {k}: {v}")
    L.append(f"- {T2['plain_em_note']}; training share of P-1 {pc(T2['train_share_P-1'])}")
    for fam in ("swin", "cnn"):
        L.append(f"- {fam}: augmented − clean top-5 under each method: " + ", ".join(f"{k} {pp(v)}" for k, v in T2[f'{fam}_gain_top5'].items())
                 + f"; best unlabelled clean fix minus raw augmented {pp(T2[f'{fam}_best_clean_fix_vs_aug_raw_top5'])}")
    L += ["", "## T3 Gain by measured property (tertiles of P)", ""]
    for prop, d in T3.items():
        L.append(f"### {prop} (cuts {d['cuts'][0]:.3g}, {d['cuts'][1]:.3g})")
        L.append("| bin | n | range | clean top-5 | aug top-5 | aug − clean (95% CI) | full − no_background | full − no_broadening | full − no_noise |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for b, e in d["bins"].items():
            f = lambda k: f"{pp(e[k]['est'])} ({pp(e[k]['ci'][0])}, {pp(e[k]['ci'][1])})"  # noqa: E731
            L.append(f"| {b} | {e['n']} | {e['range'][0]:.3g}–{e['range'][1]:.3g} | {pc(e['clean_top5'])} | {pc(e['aug_top5'])} | "
                     f"{f('aug_minus_clean')} | {f('full_minus_no_background')} | {f('full_minus_no_broadening')} | {f('full_minus_no_noise')} |")
        L.append("")
    T4 = res["T4_h2out"]
    L += ["## T4 H2-out composition", ""]
    for nm, c in T4["composition"].items():
        L.append(f"- {nm}: n {c['n']}, clean {pc(c['clean_top5'])}, aug {pc(c['aug_top5'])}, Δ {pp(c['delta'])}; systems "
                 + ", ".join(f"{s} {pc(v)}" for s, v in c["systems"].items()) + "; sources "
                 + ", ".join(f"{s} {pc(v)}" for s, v in c["sources"].items()))
    L.append(f"- system-standardized Δ: none {pp(T4['system_standardized_delta_none'])}, rest {pp(T4['system_standardized_delta_rest'])}")
    L.append("- by twin level: " + "; ".join(f"{k} n {v['n']} clean {pc(v['clean_top5'])} aug {pc(v['aug_top5'])} Δ {pp(v['delta'])}"
                                        for k, v in T4["by_twin_level"].items()))
    L += ["", "## T5 Top-k and seed ensembles", "", "| k | " + " | ".join(T5["topk"]) + " | prior baseline |",
          "|---|" + "---|" * (len(T5["topk"]) + 1)]
    for k in range(1, 11):
        L.append(f"| {k} | " + " | ".join(pc(T5["topk"][a][k]) for a in T5["topk"]) + f" | {pc(T5['prior_baseline_topk'][k])} |")
    L.append("")
    for a, e in T5["seed_ensemble"].items():
        L.append(f"- five-seed ensemble {a}: " + ", ".join(f"{k} {pc(v)}" for k, v in e.items()))
    (OUT / "tier1.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
