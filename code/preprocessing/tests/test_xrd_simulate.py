import numpy as np
from pathlib import Path

from simpod import xrd_simulate
from simpod.config import N_POINTS, TWO_THETA_MAX_DEG, TWO_THETA_MIN_DEG

FIXTURES = Path(__file__).parent / "fixtures"


def test_simulate_pattern_shape_and_range():
    pattern = xrd_simulate.simulate_pattern(FIXTURES / "sample_valid.cif")
    assert pattern.intensity.shape == (N_POINTS,)
    assert pattern.two_theta_deg.shape == (N_POINTS,)
    assert pattern.two_theta_deg[0] == TWO_THETA_MIN_DEG
    assert pattern.two_theta_deg[-1] == TWO_THETA_MAX_DEG


def test_simulate_pattern_normalized_to_unit_interval():
    pattern = xrd_simulate.simulate_pattern(FIXTURES / "sample_valid.cif")
    assert pattern.intensity.min() >= 0.0
    assert np.isclose(pattern.intensity.max(), 1.0)


def test_normalize_max_clips_and_scales():
    raw = np.array([0.0, 5.0, 10.0])
    normed = xrd_simulate.normalize_max(raw)
    assert np.allclose(normed, [0.0, 0.5, 1.0])


def test_normalize_max_rejects_all_zero():
    import pytest

    with pytest.raises(xrd_simulate.XrdSimulationError):
        xrd_simulate.normalize_max(np.zeros(5))


def test_simulate_pattern_deterministic():
    p1 = xrd_simulate.simulate_pattern(FIXTURES / "sample_valid.cif")
    p2 = xrd_simulate.simulate_pattern(FIXTURES / "sample_valid.cif")
    assert np.allclose(p1.intensity, p2.intensity)
