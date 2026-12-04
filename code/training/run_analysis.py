#!/usr/bin/env python3
"""The single-pass Stage 3 analysis (pre-registration §4, §9.1-9.3, §10 step 3).

    .venv/bin/python training/run_analysis.py \\
        --pred real_data_external/predictions/primary \\
        --pred-zero real_data_external/predictions/zero_fill \\
        --pred-8bit real_data_external/predictions/input_8bit \\
        --build real_data_external/cohort --out real_data_external/analysis

Reads the prediction folders written by score_cohort.py (their SHA256SUMS must verify), then
the label file, and writes results.json and results.md once. Uses prereg_stats for every test,
interval and outcome class; nothing here is tuned.

Confirmatory (§4): Family 1 = H1 then H2-out (fixed sequence); Family 2 = H3a, H3b, H5 (Holm).
Seeds: a comparison uses the seeds for which both checkpoints were scored; fewer than 5 is the
§4 contingency and is reported (H1 needs at least seeds 0-2; H5 is withdrawn if no 1D model
was scored, §14). §9.2 sensitivities of H1 and §9.3 reports follow. §9.4 exploratory analyses
and the synthetic-test numbers of §9.3 come from other scripts and training logs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

COD = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(COD))
from training import prereg_stats as ps  # noqa: E402

CLASS_PRIOR = [14, 2, 15, 19, 4]      # §9.3 class-prior baseline
DEFAULT_MODELS = COD / "training/prereg_models.csv"


def _csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def verify(folder: Path) -> str:
    sums = folder / "SHA256SUMS"
    if not sums.exists():
        raise SystemExit(f"{folder}: no SHA256SUMS; predictions must be hashed before labels are read")
    for line in sums.read_text().splitlines():
        h, name = line.split("  ", 1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{folder / name}: hash differs from SHA256SUMS")
    return hashlib.sha256(sums.read_bytes()).hexdigest()


def load_predictions(folder: Path) -> dict[str, dict[str, list[int]]]:
    out = {}
    for p in sorted(folder.glob("*.csv")):
        out[p.stem] = {r["pattern_id"]: [int(r[f"pred{i}"]) for i in range(1, 6)] for r in _csv(p)}
    return out


class Arms:
    """Correctness matrices (n_patterns, n_seeds) for a role/arm over a pattern list."""

    def __init__(self, preds: dict, models: list[dict], labels: dict[str, int]):
        self.preds, self.labels = preds, labels
        self.tags = defaultdict(dict)
        for m in models:
            self.tags[(m["role"], m["arm"])][int(m["seed"])] = m["tag"]

    def seeds(self, *keys) -> list[int]:
        sets = [{s for s, t in self.tags[k].items() if t in self.preds} for k in keys]
        return sorted(set.intersection(*sets)) if sets else []

    def correct(self, key, seeds, ids, k: int = 5) -> np.ndarray:
        cols = []
        for s in seeds:
            p = self.preds[self.tags[key][s]]
            cols.append([int(self.labels[i] in p[i][:k]) for i in ids])
        return np.asarray(cols, dtype=float).T


def comparison(arms: Arms, treat, ref, ids, *, min_seeds: int, clusters=None) -> dict:
    seeds = arms.seeds(treat, ref)
    if len(seeds) < min_seeds or len(ids) < 2:
        return {"tested": False, "reason": f"{len(seeds)} seed pairs scored, {len(ids)} patterns", "seeds": seeds}
    a, c = arms.correct(treat, seeds, ids), arms.correct(ref, seeds, ids)
    r = ps.confirmatory(a, c, clusters=clusters)
    r.update(seeds=seeds, tested=True)
    return r, a, c


def crystal_system(sg: int) -> str:
    for upper, name in ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"),
                        (167, "trigonal"), (194, "hexagonal"), (230, "cubic")):
        if sg <= upper:
            return name
    raise ValueError(sg)


def _audit_rate(path: Path) -> dict:
    """label_audit_result.csv: the 30 audited patterns with a 0/1 `label_correct` column (§6.4)."""
    rows = _csv(path)
    wrong = sum(1 for r in rows if r["label_correct"].strip() in ("0", "false", "False"))
    return {"audited": len(rows), "errors": wrong, "error_rate": wrong / len(rows) if rows else None}


def accuracy(arms: Arms, tag: str, ids, k: int) -> dict:
    p = arms.preds[tag]
    hits = sum(int(arms.labels[i] in p[i][:k]) for i in ids)
    lo, hi = ps.wilson_ci(hits, len(ids)) if ids else (None, None)
    return {"k": hits, "n": len(ids), "acc": hits / len(ids) if ids else None, "lo": lo, "hi": hi}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred", type=Path, required=True, help="primary predictions (edge fill, float input)")
    ap.add_argument("--pred-zero", type=Path, help="zero-fill predictions (§9.2)")
    ap.add_argument("--pred-8bit", type=Path, help="8-bit-input predictions (§9.2)")
    ap.add_argument("--build", type=Path, required=True, help="build_cohort.py output (labels/ read here)")
    ap.add_argument("--original20-labels", type=Path, default=COD / "training/real_data20/labels.csv")
    ap.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if (args.out / "results.json").exists():
        raise SystemExit(f"{args.out}/results.json exists; the analysis runs once (§10)")

    # 1. Predictions first, verified against their committed hashes; then labels.
    pred_hashes = {"primary": verify(args.pred)}
    preds = load_predictions(args.pred)
    side = {}
    for name, folder in (("zero_fill", args.pred_zero), ("input_8bit", args.pred_8bit)):
        if folder:
            pred_hashes[name] = verify(folder)
            side[name] = load_predictions(folder)
    lab = args.build / "labels"
    labels = {r["pattern_id"]: int(r["space_group_it_number"]) for r in _csv(lab / "labels.csv")}
    meta = {r["pattern_id"]: r for r in _csv(lab / "metadata.csv")}
    twin = {r["pattern_id"]: r["twin_level"] for r in _csv(lab / "twin_levels.csv")}
    for r in _csv(args.original20_labels):
        labels[f"O-{Path(r['filename']).stem}"] = int(r["space_group_it_number"])
    models = _csv(args.models)
    arms = Arms(preds, models, labels)

    cohort = sorted(meta)
    P = [i for i in cohort if meta[i]["in_P"] == "True"]
    none = [i for i in P if twin.get(i) == "none"]
    train_twin = [i for i in P if twin.get(i) == "train-twin"]
    cu = [i for i in P if meta[i]["cu_native"] == "True"]
    o20 = sorted(i for i in labels if i.startswith("O-") and i in next(iter(preds.values()), {}))
    res: dict = {"written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "prediction_hashes": pred_hashes,
                 "labels_sha256": hashlib.sha256((lab / "labels.csv").read_bytes()).hexdigest(),
                 "n": {"cohort": len(cohort), "P": len(P), "P_none": len(none), "P_train_twin": len(train_twin),
                       "P_cu_native": len(cu), "original20": len(o20)},
                 "underpowered": {"H1": len(P) < 100, "H2-out": len(none) < 30}}

    # 2. Family 1: H1, then H2-out (fixed sequence).
    prim = (("primary", "aug"), ("primary", "clean"))
    out = comparison(arms, *prim, P, min_seeds=3)
    if isinstance(out, dict):
        raise SystemExit(f"H1 cannot be tested: {out['reason']}")
    h1, a1, c1 = out
    h1["class"] = asdict(ps.classify(h1["p"], h1["estimate"], h1["lo"], h1["hi"]))
    fam1 = {"H1": h1}
    if h1["class"]["passes"]:
        out = comparison(arms, *prim, none, min_seeds=3)
        if isinstance(out, dict):
            fam1["H2-out"] = out
        else:
            h2 = out[0]
            h2["class"] = asdict(ps.classify(h2["p"], h2["estimate"], h2["lo"], h2["hi"]))
            fam1["H2-out"] = h2
    else:
        fam1["H2-out"] = {"tested": False, "reason": "H1's test did not pass (fixed sequence)"}
    res["family1"] = fam1

    # 3. Family 2: H3a, H3b, H5, Holm over the members that could be tested.
    members = {"H3a": (("ablation", "full"), ("ablation", "no_broadening"), 3),
               "H3b": (("ablation", "full"), ("ablation", "no_background"), 3),
               "H5": (("cnn1d", "aug"), ("cnn1d", "clean"), 1)}
    fam2, tested = {}, {}
    for name, (t, r, k) in members.items():
        out = comparison(arms, t, r, P, min_seeds=k)
        if isinstance(out, dict):
            fam2[name] = out
        else:
            tested[name] = out[0]
    if tested:
        adj = ps.holm([v["p"] for v in tested.values()])
        for (name, v), p_adj in zip(tested.items(), adj):
            v["p_holm"] = float(p_adj)
            v["class"] = asdict(ps.classify(p_adj, v["estimate"], v["lo"], v["hi"]))
            fam2[name] = v
    res["family2"] = fam2

    # 4. §9.2 sensitivity analyses of H1.
    seeds = h1["seeds"]
    sens = {"two_way_bootstrap": ps.two_way_bootstrap_ci(a1, c1)}
    per_seed = (a1 - c1).mean(axis=0)
    sens["per_seed_delta"] = {str(s): float(v) for s, v in zip(seeds, per_seed)}
    sens["seeds_with_positive_delta"] = int((per_seed > 0).sum())
    contrib = [meta[i]["contributor"] for i in P]
    sens["contributor_clustered"] = ps.sign_flip_test(ps.pattern_differences(a1, c1), clusters=contrib)
    for name, ids in (("all_included", cohort), ("cu_native_only", cu)):
        out = comparison(arms, *prim, ids, min_seeds=3)
        sens[name] = out if isinstance(out, dict) else out[0]
    for name, p in side.items():
        sub = Arms(p, models, labels)
        out = comparison(sub, *prim, P, min_seeds=3)
        sens[name] = out if isinstance(out, dict) else out[0]
    res["sensitivity_H1"] = sens

    # 5. §9.3 reports.
    rep: dict = {"accuracy_P": {}, "accuracy_original20": {}}
    for tag in sorted(preds):
        rep["accuracy_P"][tag] = {"top1": accuracy(arms, tag, P, 1), "top5": accuracy(arms, tag, P, 5)}
        if o20:
            rep["accuracy_original20"][tag] = {"top5": accuracy(arms, tag, o20, 5)}
    prior = sum(int(labels[i] in CLASS_PRIOR) for i in P)
    rep["class_prior_baseline_top5"] = {"k": prior, "n": len(P), "classes": CLASS_PRIOR}
    freq = [c for c, _ in Counter(labels[i] for i in P).most_common(5)]
    rep["cohort_frequency_reference_top5"] = {"k": sum(int(labels[i] in freq) for i in P), "n": len(P),
                                              "classes": freq}
    t0a, t0c = arms.tags[("primary", "aug")].get(0), arms.tags[("primary", "clean")].get(0)
    if t0a in preds and t0c in preds:
        cont = {}
        for name, ids in (("P", P), ("original20", o20)):
            if not ids:
                continue
            a = [int(labels[i] in preds[t0a][i]) for i in ids]
            c = [int(labels[i] in preds[t0c][i]) for i in ids]
            both = sum(x and y for x, y in zip(a, c))
            ao = sum(x and not y for x, y in zip(a, c))
            co = sum(y and not x for x, y in zip(a, c))
            nei = len(ids) - both - ao - co
            diff, lo, hi = ps.newcombe_paired_ci(both, ao, co, nei)
            cont[name] = {"aug_only": ao, "clean_only": co, "both": both, "neither": nei,
                          "mcnemar_p": ps.mcnemar_exact(ao, co), "diff": diff, "lo": lo, "hi": hi}
        rep["continuity_seed0"] = cont
    out = comparison(arms, *prim, train_twin, min_seeds=3)
    rep["H2-in"] = out if isinstance(out, dict) else out[0]
    by_source = defaultdict(list)
    for i in P:
        m = meta[i]
        key = f"opXRD/{m['contributor']}" if m["source"] == "opxrd" else f"RRUFF/{m['kind']}"
        by_source[key].append(i)
    rep["per_source_H1_arms"] = {}
    for key, ids in sorted(by_source.items()):
        rep["per_source_H1_arms"][key] = {
            "n": len(ids),
            "aug_mean_top5": float(arms.correct(("primary", "aug"), seeds, ids).mean()),
            "clean_mean_top5": float(arms.correct(("primary", "clean"), seeds, ids).mean())}
    cov = np.array([float(meta[i]["coverage"]) for i in P]) if P else np.array([0.0])
    audit = args.build / "labels" / "label_audit_result.csv"
    rep["cohort_description"] = {
        "sources": dict(Counter(meta[i]["source"] for i in P)),
        "contributors": dict(Counter(meta[i]["contributor"] for i in P)),
        "radiation": {"cu_native": len(cu), "converted": len(P) - len(cu)},
        "coverage_pct": {"min": float(cov.min()), "median": float(np.median(cov)), "max": float(cov.max())},
        "space_groups": dict(sorted(Counter(labels[i] for i in P).items())),
        "crystal_systems": dict(Counter(crystal_system(labels[i]) for i in P)),
        "label_routes": dict(Counter(r["label_route"] for r in _csv(lab / "labels.csv"))),
        "twin_levels_P": dict(Counter(twin.get(i, "missing") for i in P)),
        "label_audit": (_audit_rate(audit) if audit.exists() else "label_audit_result.csv not found")}
    res["reports"] = rep

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    lines = ["# Stage 3 results", "", f"n(P) = {len(P)}, n(none) = {len(none)}, seeds = {seeds}", ""]
    for fam in ("family1", "family2"):
        for name, r in res[fam].items():
            if r.get("tested", True) and "class" in r:
                c = r["class"]
                lines.append(f"- **{name}**: Δ = {100 * r['estimate']:.2f} pp, 95% CI ({100 * r['lo']:.2f}, "
                             f"{100 * r['hi']:.2f}), p = {c['p']:.4g}: {c['outcome']}"
                             + (" (reversal)" if c["reversal"] else "")
                             + (" (test and interval disagree)" if c["test_interval_disagree"] else ""))
            else:
                lines.append(f"- **{name}**: not tested ({r.get('reason')})")
    (args.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
