#!/usr/bin/env python3
"""§9.4 exploratory analyses of Stage 3 (labelled exploratory; no confirmatory claims). Written
2026-11-16 (D-39), before any model saw a measured pattern; tested on simulated predictions only.

    .venv/bin/python training/exploratory_analysis.py --pred-dir real_data_external/predictions \\
        --build real_data_external/cohort --out real_data_external/analysis_exploratory

Reads the prediction folders written by score_cohort.py / score_exploratory.py (each SHA256SUMS must
verify) and the labels, and writes results_exploratory.json and .md once. Comparisons use the same
paired statistics as the confirmatory analysis (prereg_stats.confirmatory) but are never tested
against a family-wise α and are not classified as confirmatory outcomes.

Items (§9.4): conformal sets (LAC and APS, α = 0.10, 30% calibration stratified by source, 1,000
splits); calibration (ECE, reliability bins); the noise, zero-shift and texture removals; breakdowns
by radiation, coverage bin, crystal system and label source; SNIP and LP input variants; fold-0 +
fold-1 ensembles and the alternative-selection clean models; RRUFF patterns without a stated
wavelength (counted); the original 20 pooled with P. The augmentation-range comparison uses cohort
statistics and is in training/cohort_stats.py.

APS here is the non-randomized form: score = cumulative softmax mass down to and including the true
class; a set holds classes in descending order until the mass before a class reaches q̂.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training import prereg_stats as ps  # noqa: E402
from training.evaluate_real import COVERAGE_BANDS  # noqa: E402
from training.run_analysis import (COD, DEFAULT_MODELS, Arms, _csv, comparison, crystal_system,  # noqa: E402
                                   load_predictions, verify)

ALPHA, CAL_FRAC, SPLITS, ECE_BINS = 0.10, 0.30, 1000, 15
PRIMARY = (("primary", "aug"), ("primary", "clean"))


def softmax_rows(folder: Path, tag: str) -> tuple[list[str], np.ndarray] | None:
    npy, csvf = folder / f"{tag}.softmax.npy", folder / f"{tag}.csv"
    if not npy.exists():
        return None
    ids = [r["pattern_id"] for r in _csv(csvf)]
    return ids, np.load(npy).astype(np.float64)


def conformal(probs: np.ndarray, y: np.ndarray, strata: np.ndarray, rng) -> dict:
    """LAC and APS over SPLITS random calibration/test splits, stratified by source."""
    n = len(y)
    p_true = probs[np.arange(n), y]
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    rank_true = np.argmax(order == y[:, None], axis=1)
    aps_score = cum[np.arange(n), rank_true]
    lac_score = 1.0 - p_true
    out = {m: {"coverage": [], "size": [], "empty": []} for m in ("LAC", "APS")}
    groups = {s: np.flatnonzero(strata == s) for s in np.unique(strata)}
    for _ in range(SPLITS):
        cal = np.concatenate([rng.choice(ix, size=max(1, int(round(CAL_FRAC * len(ix)))), replace=False)
                              for ix in groups.values() if len(ix) > 1])
        test = np.setdiff1d(np.arange(n), cal)
        if len(test) == 0:
            continue
        level = min(1.0, math.ceil((len(cal) + 1) * (1 - ALPHA)) / len(cal))
        q_lac = np.quantile(lac_score[cal], level, method="higher")
        sets = (1.0 - probs[test]) <= q_lac
        out["LAC"]["coverage"].append(float(np.mean(lac_score[test] <= q_lac)))
        out["LAC"]["size"].append(float(sets.sum(1).mean()))
        out["LAC"]["empty"].append(float(np.mean(sets.sum(1) == 0)))
        q_aps = np.quantile(aps_score[cal], level, method="higher")
        before = cum[test] - sorted_p[test]                 # mass before each ranked class
        size = (before < q_aps).sum(1)
        out["APS"]["coverage"].append(float(np.mean(before[np.arange(len(test)), rank_true[test]] < q_aps)))
        out["APS"]["size"].append(float(size.mean()))
        out["APS"]["empty"].append(float(np.mean(size == 0)))
    summ = {}
    for m, d in out.items():
        summ[m] = {k: {"median": float(np.median(v)), "p2.5": float(np.percentile(v, 2.5)),
                       "p97.5": float(np.percentile(v, 97.5))} for k, v in d.items() if v}
    return summ


def calibration(probs: np.ndarray, y: np.ndarray) -> dict:
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, ECE_BINS + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            bins.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                         "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return {"ece": float(ece), "bins": bins, "n": int(len(y))}


def cmp(arms, treat, ref, ids, min_seeds=1):
    out = comparison(arms, treat, ref, ids, min_seeds=min_seeds)
    if isinstance(out, dict):
        return out
    r = out[0]
    return {k: r[k] for k in ("estimate", "lo", "hi", "p", "seeds", "tested") if k in r} | {"n": len(ids)}


def acc_matrix(probs_by_seed: dict[int, np.ndarray], y: np.ndarray, k: int = 5) -> np.ndarray:
    cols = []
    for s in sorted(probs_by_seed):
        top = np.argsort(-probs_by_seed[s], axis=1, kind="stable")[:, :k]
        cols.append((top == y[:, None]).any(1).astype(float))
    return np.asarray(cols).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--original20-labels", type=Path, default=COD / "training/real_data20/labels.csv")
    ap.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if (a.out / "results_exploratory.json").exists():
        raise SystemExit(f"{a.out}/results_exploratory.json exists; the analysis runs once")
    folders = {n: a.pred_dir / n for n in ("primary", "explore_snip", "explore_lp") if (a.pred_dir / n).exists()}
    hashes = {n: verify(f) for n, f in folders.items()}
    preds = {n: load_predictions(f) for n, f in folders.items()}
    lab = a.build / "labels"
    labels = {r["pattern_id"]: int(r["space_group_it_number"]) for r in _csv(lab / "labels.csv")}
    route = {r["pattern_id"]: r.get("label_route", "") for r in _csv(lab / "labels.csv")}
    meta = {r["pattern_id"]: r for r in _csv(lab / "metadata.csv")}
    for r in _csv(a.original20_labels):
        labels[f"O-{Path(r['filename']).stem}"] = int(r["space_group_it_number"])
    models = _csv(a.models)
    tag_of = {(m["role"], m["arm"], int(m["seed"])): m["tag"] for m in models}
    P = sorted(i for i, m in meta.items() if m["in_P"] == "True")
    o20 = sorted(i for i in labels if i.startswith("O-") and i in next(iter(preds["primary"].values()), {}))
    arms = Arms(preds["primary"], models, labels)
    res = {"written": datetime.now(timezone.utc).isoformat(timespec="seconds"), "exploratory": True,
           "prediction_hashes": hashes, "n_P": len(P), "n_original20": len(o20)}

    # Removals of noise, zero shift and texture (ablation full vs each removal, seeds 0-4).
    res["removals"] = {e: cmp(arms, ("ablation", "full"), ("ablation", f"no_{e}"), P)
                       for e in ("noise", "zero_shift", "texture")}

    # Breakdowns of the primary comparison.
    def strata(fn):
        groups = {}
        for i in P:
            groups.setdefault(fn(i), []).append(i)
        return {str(k): cmp(arms, *PRIMARY, v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}

    def cov_band(i):
        c = float(meta[i]["coverage"] or 0)
        return next(name for lo, hi, name in COVERAGE_BANDS if lo <= c < hi)
    res["breakdowns"] = {
        "radiation": strata(lambda i: "Cu-native" if meta[i]["cu_native"] == "True" else "converted"),
        "coverage": strata(cov_band),
        "crystal_system": strata(lambda i: crystal_system(labels[i])),
        "label_source": strata(lambda i: route.get(i, "")),
    }

    # SNIP and LP input variants.
    for v in ("explore_snip", "explore_lp"):
        if v in preds:
            av = Arms(preds[v], models, labels)
            mixed = Arms({**{f"{t}": p for t, p in preds["primary"].items()},
                          **{f"{t}@{v}": p for t, p in preds[v].items()}},
                         [m | {"arm": m["arm"] + f"@{v}", "tag": m["tag"] + f"@{v}"} for m in models] + models, labels)
            res[v] = {"aug_vs_clean": cmp(av, *PRIMARY, P),
                      "clean_variant_vs_clean": cmp(mixed, ("primary", f"clean@{v}"), ("primary", "clean"), P),
                      "aug_variant_vs_aug": cmp(mixed, ("primary", f"aug@{v}"), ("primary", "aug"), P)}

    # The original 20 pooled with P; RRUFF patterns without a stated wavelength.
    res["P_plus_original20"] = cmp(arms, *PRIMARY, P + o20)
    res["rruff_no_wavelength_included_as_cu"] = {"n": 0, "note": "§6.3 rule 4 excluded no RRUFF pattern for a missing "
                                                 "wavelength in this cohort; nothing to add"}

    # Softmax-based items: conformal, calibration, ensembles, alternative selection.
    pf = folders["primary"]
    y_of = lambda ids: np.array([labels[i] - 1 for i in ids])  # noqa: E731
    rng = np.random.default_rng(ps.PREREG_SEED)
    conf, calib = {}, {}
    for m in models:
        sm = softmax_rows(pf, m["tag"])
        if sm is None:
            continue
        ids, probs = sm
        idx = [k for k, i in enumerate(ids) if i in set(P)]
        sub_ids = [ids[k] for k in idx]
        probs_P, y = probs[idx], y_of(sub_ids)
        strata_src = np.array([meta[i]["source"] for i in sub_ids])
        conf[m["tag"]] = conformal(probs_P, y, strata_src, rng)
        calib[m["tag"]] = calibration(probs_P, y)
    res["conformal"] = conf or {"note": "no softmax files in the primary folder"}
    res["calibration"] = calib or {"note": "no softmax files in the primary folder"}

    ens = {}
    for arm in ("clean", "aug"):
        t0, t1 = tag_of.get(("primary", arm, 0)), tag_of.get(("exploratory", f"{arm}_fold1", 0))
        s0, s1 = (softmax_rows(pf, t) if t else None for t in (t0, t1))
        if s0 and s1 and s0[0] == s1[0]:
            idx = [k for k, i in enumerate(s0[0]) if i in set(P)]
            ids = [s0[0][k] for k in idx]
            ens[arm] = {"probs": (s0[1][idx] + s1[1][idx]) / 2, "ids": ids}
    if len(ens) == 2:
        y = y_of(ens["aug"]["ids"])
        a_m, c_m = acc_matrix({0: ens["aug"]["probs"]}, y), acc_matrix({0: ens["clean"]["probs"]}, y)
        r = ps.confirmatory(a_m, c_m)
        res["ensembles_fold0_fold1"] = {k: r[k] for k in ("estimate", "lo", "hi", "p") if k in r} | {
            "aug_top5": float(a_m.mean()), "clean_top5": float(c_m.mean()), "n": len(y)}
    else:
        res["ensembles_fold0_fold1"] = {"note": "softmax for fold-0 and fold-1 seed-0 models not available"}
    alt = {}
    for s in (0, 3, 4):
        t_alt, t_ref = tag_of.get(("exploratory", "clean_bestalt", s)), tag_of.get(("primary", "clean", s))
        if t_alt in preds["primary"] and t_ref in preds["primary"]:
            hits = lambda t: np.array([[float(labels[i] in preds["primary"][t][i][:5])] for i in P])  # noqa: E731
            r = ps.confirmatory(hits(t_alt), hits(t_ref))
            alt[f"seed{s}"] = {k: r[k] for k in ("estimate", "lo", "hi", "p") if k in r}
    res["alternative_selection_clean"] = alt or {"note": "alternative-selection models not scored"}

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results_exploratory.json").write_text(json.dumps(res, indent=2, default=float))
    lines = ["# Stage 3 exploratory analyses (§9.4; no confirmatory claims)", "",
             f"n(P) = {len(P)}, original 20 scored: {len(o20)}", ""]

    def fmt(d):
        if not d.get("tested", True) and "estimate" not in d:
            return f"not computed ({d.get('reason', d.get('note', ''))})"
        return f"Δ = {100 * d['estimate']:.2f} pp, 95% CI ({100 * d['lo']:.2f}, {100 * d['hi']:.2f}), p = {d['p']:.4g}" + (
            f", n = {d['n']}" if "n" in d else "")
    lines += ["## Removals (full vs removal)"] + [f"- {e}: {fmt(d)}" for e, d in res["removals"].items()]
    for k, g in res["breakdowns"].items():
        lines += ["", f"## Primary comparison by {k}"] + [f"- {s}: {fmt(d)}" for s, d in g.items()]
    for v in ("explore_snip", "explore_lp"):
        if v in res:
            lines += ["", f"## {v}"] + [f"- {k}: {fmt(d)}" for k, d in res[v].items()]
    lines += ["", f"## P plus the original 20: {fmt(res['P_plus_original20'])}",
              f"## Ensembles fold 0 + fold 1: {fmt(res['ensembles_fold0_fold1']) if 'estimate' in res['ensembles_fold0_fold1'] else res['ensembles_fold0_fold1'].get('note')}"]
    if conf:
        lines += ["", "## Conformal sets (α = 0.10): median coverage / mean set size"]
        lines += [f"- {t}: LAC {d['LAC']['coverage']['median']:.3f} / {d['LAC']['size']['median']:.1f}; "
                  f"APS {d['APS']['coverage']['median']:.3f} / {d['APS']['size']['median']:.1f}" for t, d in conf.items()]
        lines += ["", "## Calibration (ECE, top-1)"] + [f"- {t}: {d['ece']:.3f}" for t, d in calib.items()]
    (a.out / "results_exploratory.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
