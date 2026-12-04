"""Tests for training/cohort_stats.py on simulated patterns with known width, background and noise."""

import numpy as np

from training import cohort_stats as cs


def _pattern(tmp_path, fwhm=0.3, bg_ratio=0.2, counts=2000.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(5.0, 90.0, 0.01)
    s = fwhm / 2.3548
    peaks = sum(a * np.exp(-0.5 * ((x - c) / s) ** 2) for c, a in ((25, 1.0), (38, 0.6), (52, 0.45), (64, 0.3), (77, 0.25)))
    bg = bg_ratio * (0.6 + 0.4 * np.exp(-(x - 5) / 40))              # smooth, highest at low angle
    y = peaks + bg
    y = rng.poisson(y / y.max() * counts).astype(float)
    p = tmp_path / "sim.xy"
    np.savetxt(p, np.column_stack([x, y]))
    return p


def test_envelope_is_ordered_and_includes_the_simulated_width():
    for t in (10, 30, 60, 89):
        lo, hi = cs.fwhm_envelope(t)
        assert cs.BASE_FWHM_DEG <= lo < hi < 2.0


def test_measures_known_width_background_and_counts(tmp_path):
    m = cs.measure(_pattern(tmp_path))
    assert abs(m["fwhm_deg"] - 0.3) < 0.06
    assert 0.1 < m["background_peak_ratio"] < 0.35
    assert 700 < m["counts_equivalent"] < 6000


def test_noisier_pattern_gives_fewer_counts(tmp_path):
    a = cs.measure(_pattern(tmp_path, counts=5000))["counts_equivalent"]
    b = cs.measure(_pattern(tmp_path, counts=500, seed=1))["counts_equivalent"]
    assert a > 2 * b


def test_summary_fractions(tmp_path):
    rows = [{"background_peak_ratio": 0.1, "background_area_fraction": 0.2, "fwhm_deg": 0.2,
             "fwhm_within_aug_envelope": 1.0, "counts_equivalent": 1000.0},
            {"background_peak_ratio": 0.5, "background_area_fraction": 0.4, "fwhm_deg": 0.9,
             "fwhm_within_aug_envelope": 0.0, "counts_equivalent": 100.0}]
    s = cs.summarize(rows)
    assert s["within_aug_range"]["background_peak_ratio"] == 0.5
    assert s["within_aug_range"]["counts_equivalent"] == 0.5
