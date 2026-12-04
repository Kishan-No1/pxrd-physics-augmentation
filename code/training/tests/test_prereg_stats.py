"""Pin the pre-registered statistics on known cases before any data is scored.

Run from the cod/ folder:  .venv/bin/python -m pytest training/tests -q
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training import prereg_stats as ps  # noqa: E402


# ------------------------------------------------------------------ inputs
def test_pattern_differences_is_the_estimand():
    rng = np.random.default_rng(1)
    aug = rng.integers(0, 2, size=(50, 5))
    clean = rng.integers(0, 2, size=(50, 5))
    d = ps.pattern_differences(aug, clean)
    per_seed = aug.mean(axis=0) - clean.mean(axis=0)
    assert d.shape == (50,)
    assert d.mean() == pytest.approx(per_seed.mean())


def test_pattern_differences_rejects_bad_input():
    with pytest.raises(ValueError):
        ps.pattern_differences(np.ones((4, 5)), np.ones((4, 4)))
    with pytest.raises(ValueError):
        ps.pattern_differences(np.full((4, 5), 2), np.ones((4, 5)))


# --------------------------------------------------------------- sign flip
def _exact_sign_flip_p(d):
    t_obs = abs(float(ps._paired_t(np.asarray(d, float))))
    hits = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(d)):
        hits += abs(float(ps._paired_t(np.array(signs) * d))) >= t_obs * (1 - 1e-12)
    return hits / 2 ** len(d)


def test_sign_flip_matches_full_enumeration():
    d = np.array([0.6, 0.2, 0.4, -0.2, 0.8, 0.0, 0.4, 0.6, -0.4, 0.2])
    exact = _exact_sign_flip_p(d)
    mc = ps.sign_flip_test(d)["p"]
    # Monte Carlo SE at B = 100,000 is below 0.002 for any p.
    assert mc == pytest.approx(exact, abs=0.006)


def test_sign_flip_all_zero_is_no_evidence():
    assert ps.sign_flip_test(np.zeros(30))["p"] == 1.0


def test_sign_flip_is_reproducible_and_seeded():
    d = np.random.default_rng(2).normal(0.05, 0.4, size=200)
    assert ps.sign_flip_test(d)["p"] == ps.sign_flip_test(d)["p"]
    assert ps.sign_flip_test(d)["seed"] == 20261115


def test_sign_flip_strong_effect_and_null():
    rng = np.random.default_rng(3)
    strong = rng.normal(0.2, 0.3, size=300)
    null = rng.choice([-0.2, 0.2], size=300)
    assert ps.sign_flip_test(strong)["p"] < 0.001
    assert ps.sign_flip_test(null - null.mean())["p"] > 0.5


def test_singleton_clusters_equal_the_unclustered_test():
    d = np.random.default_rng(4).normal(0.03, 0.3, size=120)
    plain = ps.sign_flip_test(d)
    clustered = ps.sign_flip_test(d, clusters=np.arange(120))
    assert plain["p"] == clustered["p"]


def test_clustering_widens_uncertainty_for_correlated_labs():
    rng = np.random.default_rng(5)
    lab_effect = np.repeat(rng.normal(0.0, 0.3, size=6), 50)   # 6 labs, 50 patterns each
    d = lab_effect + rng.normal(0.02, 0.05, size=300)
    assert ps.sign_flip_test(d, clusters=np.repeat(np.arange(6), 50))["p"] > ps.sign_flip_test(d)["p"]


# --------------------------------------------------------------- bootstrap
def test_bootstrap_contains_estimate_and_is_reproducible():
    d = np.random.default_rng(6).normal(0.04, 0.3, size=400)
    a = ps.bootstrap_ci(d)
    assert a["lo"] < a["estimate"] < a["hi"]
    assert a == ps.bootstrap_ci(d)


def test_bootstrap_narrows_with_more_patterns():
    rng = np.random.default_rng(7)
    small = ps.bootstrap_ci(rng.normal(0, 0.3, size=100))
    large = ps.bootstrap_ci(rng.normal(0, 0.3, size=1600))
    assert (large["hi"] - large["lo"]) < 0.5 * (small["hi"] - small["lo"])


def test_two_way_bootstrap_is_wider_than_pattern_only_when_seeds_vary():
    rng = np.random.default_rng(8)
    n, S = 300, 5
    seed_shift = np.array([0.15, -0.15, 0.10, -0.10, 0.0])     # strong seed-to-seed swing
    aug = (rng.random((n, S)) < 0.45 + seed_shift).astype(int)
    clean = (rng.random((n, S)) < 0.40).astype(int)
    one = ps.bootstrap_ci(ps.pattern_differences(aug, clean))
    two = ps.two_way_bootstrap_ci(aug, clean, B=2000)
    assert (two["hi"] - two["lo"]) > (one["hi"] - one["lo"])


# --------------------------------------------------------------------- Holm
def test_holm_textbook_example():
    assert ps.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert ps.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


# ------------------------------------------------------------- outcome rules
@pytest.mark.parametrize("p,est,lo,hi,expected", [
    (0.001, 0.05, 0.02, 0.08, "supported"),
    (0.001, 0.015, 0.005, 0.025, "supported but small"),   # the old overlap case
    (0.20, 0.01, -0.02, 0.04, "inconclusive"),
    (0.40, 0.002, -0.015, 0.02, "contradicted"),
    (0.001, -0.05, -0.08, -0.02, "contradicted"),           # significant reversal
])
def test_outcome_classes(p, est, lo, hi, expected):
    assert ps.classify(p, est, lo, hi).outcome == expected


def test_reversal_and_disagreement_flags():
    rev = ps.classify(0.001, -0.05, -0.08, -0.02)
    assert rev.reversal and not rev.passes
    clash = ps.classify(0.03, 0.02, -0.001, 0.04)              # test passes, interval touches 0
    assert clash.outcome == "supported" and clash.test_interval_disagree
    agree = ps.classify(0.03, 0.02, 0.001, 0.04)
    assert not agree.test_interval_disagree


def test_upper_limit_exactly_at_threshold_counts_as_reaching_it():
    assert ps.classify(0.001, 0.02, 0.01, 0.03).outcome == "supported"


def test_family1_gates_h2_out():
    rng = np.random.default_rng(9)
    null = (rng.random((200, 5)) < 0.4).astype(int), (rng.random((200, 5)) < 0.4).astype(int)
    out = ps.family1(*null, *null)
    if not out["H1"]["class"]["passes"]:
        assert out["H2-out"]["tested"] is False


def test_family2_uses_holm_adjusted_p():
    rng = np.random.default_rng(10)
    big = (rng.random((400, 5)) < 0.6).astype(int), (rng.random((400, 5)) < 0.3).astype(int)
    none = (rng.random((400, 5)) < 0.4).astype(int), (rng.random((400, 5)) < 0.4).astype(int)
    out = ps.family2({"H3a": big, "H3b": none, "H5": none})
    for r in out.values():
        assert r["p_holm"] >= r["p"]
        assert r["class"]["p"] == r["p_holm"]
    assert out["H3a"]["class"]["outcome"] == "supported"


# --------------------------------------------------- continuity and reporting
def test_mcnemar_reproduces_the_conference_p():
    # 5 augmented-only and 0 clean-only successes: p = 0.0625 (conference paper).
    assert ps.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert ps.mcnemar_exact(0, 0) == 1.0


def test_wilson_closed_form_at_zero():
    lo, hi = ps.wilson_ci(0, 20)
    z2 = 1.959963984540054 ** 2
    assert lo == 0.0
    assert hi == pytest.approx(z2 / (20 + z2))


def test_newcombe_brackets_the_difference_and_is_antisymmetric():
    # Conference table: 6 both correct, 5 augmented-only, 0 clean-only, 9 neither.
    theta, lo, hi = ps.newcombe_paired_ci(6, 5, 0, 9)
    assert theta == pytest.approx(0.25)
    assert -1 <= lo < theta < hi <= 1
    t2, lo2, hi2 = ps.newcombe_paired_ci(6, 0, 5, 9)
    assert (t2, lo2, hi2) == pytest.approx((-theta, -hi, -lo))


def test_seed_t_interval():
    out = ps.seed_t_interval([-3.3, -2.9, -3.6, -3.1, -3.0])
    assert out["lo"] < out["mean"] < out["hi"] and out["S"] == 5


# -------------------------------------------------------- mock cohort, end to end
def test_mock_cohort_with_a_real_gain_is_supported():
    rng = np.random.default_rng(11)
    n, S = 800, 5
    base = rng.random((n, 1)) < 0.35                     # patterns both arms get
    gain = rng.random((n, S)) < 0.08                     # extra hits from augmentation
    loss = rng.random((n, S)) < 0.01
    clean = np.repeat(base, S, axis=1).astype(int)
    aug = np.clip(clean + gain - loss, 0, 1).astype(int)
    r = ps.confirmatory(aug, clean)
    c = ps.classify(r["p"], r["estimate"], r["lo"], r["hi"])
    # Gains land only on patterns the clean arm missed (65%) and losses only on
    # those it got (35%): expected Delta = 0.08 * 0.65 - 0.01 * 0.35 = 0.0485.
    assert r["estimate"] == pytest.approx(0.0485, abs=0.015)
    assert c.outcome == "supported"
