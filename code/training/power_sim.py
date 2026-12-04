#!/usr/bin/env python3
"""Power simulation for H1 and H2-out at the realized cohort size (pre-registration §6.7).

Uses no outcomes: only n(P), n(none) and the conference paper's discordance rate (25%: 5 of
20 patterns were discordant for the seed-0 pair). For each true effect Delta, every pattern and
seed pair is discordant with probability 0.25, and a discordant pair favours augmentation with
probability 0.5 + Delta / (2 * 0.25). Two bounds on the correlation across seeds:
- independent: each seed pair draws its own outcome (optimistic: averaging across seeds helps);
- shared: a pattern has the same outcome for every seed pair (pessimistic: S = 1 in effect).
The test is prereg_stats.sign_flip_test, the H1 test; power for H2-out is the joint
probability that H1 passes and then H2-out passes on the n(none) subset (fixed sequence, §4).

    .venv/bin/python training/power_sim.py --n 400 --n-none 60 --out power.json

--sim-B sets the sign-flip draws per simulated test (default 2,000, enough for power to about
+/-1.5 points; the registered B = 100,000 applies to the real test). Simulation seed: 20261115.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.prereg_stats import ALPHA, PREREG_SEED, sign_flip_test  # noqa: E402

DISCORDANCE = 0.25


def simulate_d(rng, n: int, S: int, delta: float, shared: bool) -> np.ndarray:
    q = 0.5 + delta / (2 * DISCORDANCE)
    if not 0 <= q <= 1:
        raise ValueError(f"effect {delta} impossible at discordance {DISCORDANCE}")
    cols = 1 if shared else S
    disc = rng.random((n, cols)) < DISCORDANCE
    sign = np.where(rng.random((n, cols)) < q, 1.0, -1.0)
    return (disc * sign).mean(axis=1)


def passes(d: np.ndarray, B: int) -> bool:
    if np.all(d == 0):
        return False
    return sign_flip_test(d, B=B)["p"] < ALPHA and d.mean() > 0


def run(n: int, n_none: int, S: int, effects: list[float], reps: int, B: int) -> dict:
    out = {"n_P": n, "n_none": n_none, "S": S, "discordance": DISCORDANCE, "reps": reps,
           "sim_B": B, "alpha": ALPHA, "seed": PREREG_SEED, "results": []}
    for model in ("independent", "shared"):
        for delta in effects:
            rng = np.random.default_rng(PREREG_SEED)
            h1 = h2 = 0
            for _ in range(reps):
                d = simulate_d(rng, n, S, delta, model == "shared")
                if passes(d, B):
                    h1 += 1
                    if n_none >= 2 and passes(d[:n_none], B):
                        h2 += 1
            out["results"].append({"seed_model": model, "delta_pp": round(100 * delta, 2),
                                   "power_H1": h1 / reps, "power_H2out_joint": h2 / reps,
                                   "underpowered_flag_n": n < 100 or n_none < 30})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, required=True, help="n(P)")
    ap.add_argument("--n-none", type=int, required=True, help="patterns in P with twin level none")
    ap.add_argument("--S", type=int, default=5)
    ap.add_argument("--effects-pp", type=float, nargs="+", default=[3.0, 5.0, 8.0])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--sim-B", type=int, default=2000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    res = run(args.n, args.n_none, args.S, [e / 100 for e in args.effects_pp], args.reps, args.sim_B)
    text = json.dumps(res, indent=2)
    if args.out:
        args.out.write_text(text)
    for r in res["results"]:
        print(f"{r['seed_model']:11s} delta={r['delta_pp']:>4} pp  H1 {r['power_H1']:.3f}  H2-out {r['power_H2out_joint']:.3f}")


if __name__ == "__main__":
    main()
