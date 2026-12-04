#!/usr/bin/env python3
"""McNemar's exact test on paired real-pattern predictions.

WHY PAIRED
----------
Two checkpoints are scored on the SAME 20 experimental patterns, so their
errors are correlated: a pattern that is hard (a 41%-extrapolated organic in a
space group with 19 training examples) is hard for both. Comparing two
independent binomial proportions throws that pairing away and is the wrong
test. McNemar conditions on the discordant pairs -- the patterns where exactly
one model is right -- which is where all the information about a difference
lives.

WHY EXACT
---------
With n=20 there are typically fewer than 10 discordant pairs. The chi-square
approximation is not valid there; the exact binomial test on the discordant
count is. scipy's mcnemar equivalent is a binomtest(b, b+c, 0.5).

WHAT TO REPORT
--------------
The discordant counts b and c, the exact two-sided p-value, and the sample
names in each cell. With n=20 this test is underpowered: it takes roughly 6
discordant pairs all favouring one model to reach p<0.05. A non-significant
result here means "not enough data", not "no difference", and must never be
described as a trend.

Run:
    python3 training/paired_test.py --predictions training/output/real20_predictions.csv
    python3 training/paired_test.py --predictions ... --metric correct_top1
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy import stats

REPO = Path(__file__).resolve().parent.parent


def load(predictions_csv: Path, metric: str) -> dict[str, dict[str, int]]:
    """checkpoint -> {sample: 0/1}"""
    by_ckpt: dict[str, dict[str, int]] = {}
    with open(predictions_csv) as f:
        for row in csv.DictReader(f):
            by_ckpt.setdefault(row["checkpoint"], {})[row["sample"]] = int(row[metric])
    return by_ckpt


def mcnemar(a: dict[str, int], b: dict[str, int]) -> dict:
    """a and b map sample -> correct(0/1). Only samples present in both count."""
    shared = sorted(set(a) & set(b))
    only_a = [s for s in shared if a[s] == 1 and b[s] == 0]
    only_b = [s for s in shared if a[s] == 0 and b[s] == 1]
    both = sum(1 for s in shared if a[s] == 1 and b[s] == 1)
    neither = sum(1 for s in shared if a[s] == 0 and b[s] == 0)
    n_disc = len(only_a) + len(only_b)
    # Exact two-sided binomial on the discordant pairs. With zero discordant
    # pairs the models are indistinguishable on this data and p is 1 by
    # definition; binomtest(0, 0) would raise.
    p = 1.0 if n_disc == 0 else stats.binomtest(len(only_a), n_disc, 0.5).pvalue
    return {"n_paired": len(shared), "both_correct": both, "neither_correct": neither,
            "only_first": len(only_a), "only_second": len(only_b),
            "only_first_samples": only_a, "only_second_samples": only_b,
            "n_discordant": n_disc, "p_exact_two_sided": p}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True,
                    help="CSV written by evaluate_real.py --out")
    ap.add_argument("--metric", default="correct_top5", choices=("correct_top5", "correct_top1"))
    ap.add_argument("--pair", nargs=2, action="append", default=None,
                    help="Two checkpoint names to compare. Repeatable. Default: all pairs.")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    by_ckpt = load(a.predictions, a.metric)
    names = list(by_ckpt)
    print(f"{len(names)} checkpoints, metric={a.metric}, from {a.predictions.name}\n")
    for n in names:
        v = by_ckpt[n]
        print(f"  {sum(v.values()):2d}/{len(v):2d}  {n}")

    pairs = a.pair or list(itertools.combinations(names, 2))
    results = []
    for first, second in pairs:
        if first not in by_ckpt or second not in by_ckpt:
            raise SystemExit(f"unknown checkpoint in --pair: {first} / {second}")
        r = mcnemar(by_ckpt[first], by_ckpt[second]) | {"first": first, "second": second,
                                                        "metric": a.metric}
        results.append(r)
        print(f"\n=== {first}\n    vs {second}")
        print(f"  both correct {r['both_correct']}   neither {r['neither_correct']}   "
              f"only first {r['only_first']}   only second {r['only_second']}")
        if r["only_first_samples"]:
            print(f"    only first : {', '.join(r['only_first_samples'])}")
        if r["only_second_samples"]:
            print(f"    only second: {', '.join(r['only_second_samples'])}")
        print(f"  discordant pairs = {r['n_discordant']}, exact two-sided p = {r['p_exact_two_sided']:.4f}")
        if r["n_discordant"] < 6:
            print(f"  UNDERPOWERED: {r['n_discordant']} discordant pairs cannot reach p<0.05 "
                  f"(6 all in one direction is the minimum). Report the counts, not a verdict.")

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"predictions": str(a.predictions), "metric": a.metric, "pairs": results},
                  open(a.out, "w"), indent=2)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
