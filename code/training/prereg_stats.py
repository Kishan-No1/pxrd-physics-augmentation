"""Statistics for the pre-registered external validation (pre-registration §4 and §9).

Every function is a pure function of arrays: no file I/O, no model code. The
Stage 3 analysis script feeds it per-pattern top-5 correctness and writes the
results; the unit tests in training/tests/test_prereg_stats.py pin its
behaviour on known cases before any measured pattern is scored.

Conventions
-----------
* Correctness matrices are (n_patterns, n_seeds) arrays of 0/1, one column per
  seed pair, columns aligned between the two arms being compared.
* Effects are proportions internally (0.03 = 3 percentage points). Callers
  convert to percentage points for reporting.
* Randomness: every procedure builds its own ``numpy.random.default_rng(20261115)``
  (PCG64), the generator named in §4. A procedure's result therefore does not
  depend on which other procedures ran before it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

PREREG_SEED = 20261115
SIGN_FLIP_B = 100_000
BOOTSTRAP_B = 10_000
ALPHA = 0.05
SESOI = 0.03            # smallest effect of interest: 3 percentage points
LEVEL = 0.95
_TIE_RTOL = 1e-12       # |T*| >= |T_obs| up to floating-point rounding


# --------------------------------------------------------------------- inputs
def pattern_differences(aug, clean) -> np.ndarray:
    """d_i = (1/S) sum_s (a_is - c_is) for each pattern i (§4, H1 test).

    ``aug`` and ``clean`` are (n, S) 0/1 arrays with matching seed columns. The
    mean of d over patterns equals the estimand Delta = (1/S) sum_s
    [Acc5(aug_s) - Acc5(clean_s)].
    """
    a = np.asarray(aug, dtype=float)
    c = np.asarray(clean, dtype=float)
    if a.ndim == 1:
        a, c = a[:, None], c[:, None]
    if a.shape != c.shape:
        raise ValueError(f"arms differ in shape: {a.shape} vs {c.shape}")
    if not np.isin(a, (0.0, 1.0)).all() or not np.isin(c, (0.0, 1.0)).all():
        raise ValueError("correctness must be 0/1")
    return (a - c).mean(axis=1)


def _paired_t(x: np.ndarray) -> np.ndarray:
    """Paired t statistic of the last axis. Zero spread gives 0 if the mean is
    0 and +/-inf otherwise, so an all-zero sample is 'no evidence' (p = 1)."""
    n = x.shape[-1]
    m = x.mean(axis=-1)
    sd = x.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = m / (sd / np.sqrt(n))
    degenerate = np.where(m > 0, np.inf, np.where(m < 0, -np.inf, 0.0))
    return np.where(sd == 0, degenerate, t)


# ------------------------------------------------------------ confirmatory
def sign_flip_test(d, *, B: int = SIGN_FLIP_B, seed: int = PREREG_SEED,
                   clusters=None, chunk: int = 5_000) -> dict:
    """Two-sided paired sign-flip randomization test (§4, H1).

    The statistic is the paired t of d. Each of B draws flips the sign of every
    d_i independently with probability 1/2 (or of every *cluster* of patterns
    together when ``clusters`` is given, the contributor-clustered sensitivity
    analysis of §9.2). p = (1 + #{|T*| >= |T_obs|}) / (B + 1).
    """
    d = np.asarray(d, dtype=float)
    n = d.size
    if n < 2:
        raise ValueError("need at least two patterns")
    t_obs = float(_paired_t(d))
    if clusters is None:
        groups = np.arange(n)
    else:
        if len(clusters) != n:
            raise ValueError("one cluster label per pattern")
        _, groups = np.unique(np.asarray(clusters), return_inverse=True)
    n_groups = int(groups.max()) + 1
    rng = np.random.default_rng(seed)
    threshold = abs(t_obs) * (1 - _TIE_RTOL)
    count = done = 0
    while done < B:
        m = min(chunk, B - done)
        signs = rng.integers(0, 2, size=(m, n_groups)) * 2.0 - 1.0
        t = _paired_t(signs[:, groups] * d)
        count += int(np.count_nonzero(np.abs(t) >= threshold))
        done += m
    return {"t_obs": t_obs, "p": (1 + count) / (B + 1), "n": n, "B": B, "seed": seed,
            "n_clusters": n_groups if clusters is not None else None}


def bootstrap_ci(d, *, B: int = BOOTSTRAP_B, seed: int = PREREG_SEED,
                 level: float = LEVEL, chunk: int = 1_000) -> dict:
    """95% percentile bootstrap interval for mean(d), resampling patterns (§4)."""
    d = np.asarray(d, dtype=float)
    n = d.size
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    done = 0
    while done < B:
        m = min(chunk, B - done)
        means[done:done + m] = d[rng.integers(0, n, size=(m, n))].mean(axis=1)
        done += m
    tail = (1 - level) / 2
    lo, hi = np.quantile(means, [tail, 1 - tail])
    return {"estimate": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "level": level, "B": B, "seed": seed}


def two_way_bootstrap_ci(aug, clean, *, B: int = BOOTSTRAP_B, seed: int = PREREG_SEED,
                         level: float = LEVEL) -> dict:
    """Sensitivity analysis of §9.2: resample patterns AND seed pairs together."""
    a = np.asarray(aug, dtype=float)
    c = np.asarray(clean, dtype=float)
    n, S = a.shape
    rng = np.random.default_rng(seed)
    deltas = np.empty(B)
    for b in range(B):
        rows = rng.integers(0, n, size=n)
        cols = rng.integers(0, S, size=S)
        deltas[b] = (a[np.ix_(rows, cols)] - c[np.ix_(rows, cols)]).mean()
    tail = (1 - level) / 2
    lo, hi = np.quantile(deltas, [tail, 1 - tail])
    return {"estimate": float((a - c).mean()), "lo": float(lo), "hi": float(hi),
            "level": level, "B": B, "seed": seed}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (Family 2, §4), in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


@dataclass(frozen=True)
class Outcome:
    outcome: str            # supported | supported but small | inconclusive | contradicted
    passes: bool            # p < alpha and estimate > 0
    reversal: bool          # p < alpha and estimate < 0
    test_interval_disagree: bool
    p: float
    estimate: float
    lo: float
    hi: float


def classify(p: float, estimate: float, lo: float, hi: float, *,
             alpha: float = ALPHA, sesoi: float = SESOI) -> Outcome:
    """Outcome class of a confirmatory result (§4, 'Outcome classes').

    The test alone decides significance; the interval is compared only with
    the smallest effect of interest. The four classes are exhaustive and
    mutually exclusive. ``p`` is the Holm-adjusted p in Family 2.
    """
    passes = bool(p < alpha and estimate > 0)
    reaches = bool(hi >= sesoi)
    if passes:
        outcome = "supported" if reaches else "supported but small"
    else:
        outcome = "inconclusive" if reaches else "contradicted"
    interval_excludes_zero = not (lo <= 0.0 <= hi)
    return Outcome(outcome=outcome, passes=passes,
                   reversal=bool(p < alpha and estimate < 0),
                   test_interval_disagree=bool((p < alpha) != interval_excludes_zero),
                   p=float(p), estimate=float(estimate), lo=float(lo), hi=float(hi))


def confirmatory(aug, clean, *, clusters=None) -> dict:
    """Estimate, sign-flip p and bootstrap interval for one comparison.

    Classification is left to the caller, because Family 2 must first
    Holm-adjust the p-values of all its members.
    """
    d = pattern_differences(aug, clean)
    test = sign_flip_test(d, clusters=clusters)
    ci = bootstrap_ci(d)
    return {"n": int(d.size), "S": int(np.asarray(aug).shape[1]) if np.asarray(aug).ndim == 2 else 1,
            "estimate": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"],
            "p": test["p"], "t_obs": test["t_obs"]}


def family1(h1_aug, h1_clean, h2_aug, h2_clean) -> dict:
    """H1, then H2-out only if H1's test passes (fixed sequence, §4)."""
    h1 = confirmatory(h1_aug, h1_clean)
    h1["class"] = asdict(classify(h1["p"], h1["estimate"], h1["lo"], h1["hi"]))
    if not h1["class"]["passes"]:
        return {"H1": h1, "H2-out": {"tested": False,
                                     "reason": "H1's test did not pass (fixed sequence)"}}
    h2 = confirmatory(h2_aug, h2_clean)
    h2["class"] = asdict(classify(h2["p"], h2["estimate"], h2["lo"], h2["hi"]))
    h2["tested"] = True
    return {"H1": h1, "H2-out": h2}


def family2(comparisons: dict) -> dict:
    """Holm over the Family 2 members (H3a, H3b, H5).

    ``comparisons`` maps a name to (treatment, reference) correctness matrices,
    oriented so a positive estimate is the predicted direction: for H3a/H3b the
    treatment is the full-augmentation arm and the reference the removal arm;
    for H5 it is the augmented 1D CNN against the clean one.
    """
    results = {name: confirmatory(t, r) for name, (t, r) in comparisons.items()}
    names = list(results)
    adjusted = holm([results[k]["p"] for k in names])
    for name, p_adj in zip(names, adjusted):
        r = results[name]
        r["p_holm"] = float(p_adj)
        r["class"] = asdict(classify(p_adj, r["estimate"], r["lo"], r["hi"]))
    return results


# --------------------------------------------------- continuity and reporting
def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant counts (§9.3 continuity)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def wilson_ci(k: int, n: int, level: float = LEVEL) -> tuple[float, float]:
    """Wilson score interval for k successes in n (§9.3 accuracy intervals)."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = stats.norm.ppf(1 - (1 - level) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def newcombe_paired_ci(both: int, first_only: int, second_only: int, neither: int,
                       level: float = LEVEL) -> tuple[float, float, float]:
    """Newcombe hybrid score interval for a paired difference of proportions.

    Method 10 of Newcombe (1998, Stat. Med. 17:2635), built from the Wilson
    intervals of the two marginal proportions and their estimated correlation
    phi = (ad - bc) / sqrt(row and column totals), with phi = 0 when a total is
    zero. No continuity correction is applied to phi. Returns
    (difference, lo, hi) for first minus second, e.g. augmented minus clean.
    """
    a, b, c, d = both, first_only, second_only, neither
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson_ci(a + b, n, level)
    l2, u2 = wilson_ci(a + c, n, level)
    denom = np.sqrt(float((a + b) * (c + d) * (a + c) * (b + d)))
    phi = 0.0 if denom == 0 else (a * d - b * c) / denom
    theta = p1 - p2
    delta = np.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = np.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return float(theta), float(max(-1.0, theta - delta)), float(min(1.0, theta + eps))


def seed_t_interval(values, level: float = LEVEL) -> dict:
    """Mean and t interval over seeds (§9.3: synthetic cost of augmentation)."""
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    if v.size < 2:
        return {"mean": m, "lo": None, "hi": None, "S": int(v.size)}
    half = stats.t.ppf(1 - (1 - level) / 2, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return {"mean": m, "lo": float(m - half), "hi": float(m + half), "S": int(v.size)}
