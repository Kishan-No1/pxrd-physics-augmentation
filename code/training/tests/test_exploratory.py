"""Tests for training/score_exploratory.py (SNIP and LP exploratory input variants, §9.4). Simulated files only."""

import numpy as np

from training import score_exploratory as se
from training.evaluate_real import parse_real_pattern


def _pattern(tmp_path, name="p.xy", lo=5.0, hi=90.0):
    x = np.linspace(lo, hi, 4000)
    y = 50 + 1000 * np.exp(-0.5 * ((x - 30) / 0.1) ** 2) + 400 * np.exp(-0.5 * ((x - 60) / 0.15) ** 2) + 20 * np.exp(-x / 30)
    p = tmp_path / name
    np.savetxt(p, np.column_stack([x, y]))
    return p


def test_lp_ratio_is_one_for_cu():
    tt = np.linspace(6, 89, 50)
    assert np.allclose(se.lp_ratio(tt, se.CU), 1.0)


def test_lp_factor_positive():
    th = np.radians(np.linspace(3, 44, 40))
    assert np.all(se.lp_factor(th) > 0)


def test_parse_lp_identical_to_registered_parse_for_cu_and_native(tmp_path):
    p = _pattern(tmp_path)
    ref = parse_real_pattern(p).intensity
    assert np.array_equal(se.parse_lp(p, None).intensity, ref)
    assert np.array_equal(se.parse_lp(p, se.CU).intensity, ref)


def test_parse_lp_changes_converted_patterns_and_drops_unreachable_points(tmp_path):
    p = _pattern(tmp_path)
    ref = parse_real_pattern(p).intensity
    mo = se.parse_lp(p, 0.7107).intensity          # Mo source: every Cu-scale point has a source angle
    assert np.all(np.isfinite(mo)) and mo.max() == 1.0 and not np.allclose(mo, ref)
    r = se.lp_ratio(np.array([89.0]), 2.29)        # Cr source: 2θ_Cu 89° (d 1.10 Å) has no Cr angle
    assert np.isnan(r[0])


def test_snip_variant_uses_registered_code(tmp_path):
    p = _pattern(tmp_path)
    a = parse_real_pattern(p, preprocess="snip").intensity
    assert a.max() == 1.0 and not np.allclose(a, parse_real_pattern(p).intensity)


def test_source_wavelengths_reads_two_columns(tmp_path):
    m = tmp_path / "metadata.csv"
    m.write_text("pattern_id,lambda_src,cu_native,mineral_name\nC1,1.5406,True,x\nC2,0.7107,False,y\n")
    assert se.source_wavelengths(m) == {"C1": None, "C2": 0.7107}
