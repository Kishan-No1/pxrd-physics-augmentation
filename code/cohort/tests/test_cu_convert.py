"""§7.1 wavelength conversion, tested on simulated patterns (the pre-registration requires this)."""

import numpy as np
import pytest

import cu_convert as cc
import synth


@pytest.mark.parametrize("anode", ["Mo", "Co", "Fe", "Ag"])
@pytest.mark.parametrize("make", [synth.nacl, synth.silicon, synth.cscl])
def test_converted_peaks_land_on_cu_peaks(anode, make):
    """Bragg peaks simulated at the anode's Ka1 and converted must sit exactly where the same
    structure's peaks fall at Cu Ka1 = 1.5406 A."""
    s = make()
    src = cc.source_wavelength(*cc.ANODES[anode])
    assert src.anode == anode and src.lambda_src == cc.ANODES[anode][0]
    x_src, _ = synth.peaks(s, src.lambda_src, 2, 178)
    x_conv, _ = cc.to_cu(x_src, np.ones_like(x_src), src)
    x_cu, _ = synth.peaks(s, cc.CU_KA1, 2, 178)
    x_conv = x_conv[(x_conv >= 5) & (x_conv <= 170)]
    # A longer source wavelength (Co, Fe) reaches fewer d-spacings by 178 deg, so compare with the Cu
    # peaks inside the range the converted pattern covers.
    x_cu = x_cu[(x_cu >= 5) & (x_cu <= min(170, x_conv.max() + 1e-6))]
    assert len(x_conv) == len(x_cu) > 3
    np.testing.assert_allclose(x_conv, x_cu, atol=1e-6)


def test_profile_maximum_moves_with_the_peak():
    s = synth.silicon()
    src = cc.source_wavelength(0.70930)
    x, y = synth.profile(s, src.lambda_src, 3, 45)
    xc, yc = cc.to_cu(x, y, src)
    strongest_cu = synth.peaks(s, cc.CU_KA1, 5, 90)
    target = strongest_cu[0][np.argmax(strongest_cu[1])]
    assert abs(xc[np.argmax(yc)] - target) < 0.05
    assert len(yc) == len(y)                               # Mo 3-45 deg all lands inside the Cu range
    np.testing.assert_allclose(np.sort(yc), np.sort(y))    # no intensity correction (§7.1)


def test_cu_data_is_not_converted():
    x = np.linspace(5, 90, 500)
    y = np.random.default_rng(0).random(500)
    for wl in [(1.54056, 1.54439), (1.5418, None), (1.54439, 1.54056)]:   # Ka1/Ka2 in either order, Ka mean
        src = cc.source_wavelength(*wl)
        assert src.is_cu and src.how == "anode_ka1"
        xc, yc = cc.to_cu(x, y, src)
        np.testing.assert_array_equal(xc, x)
        np.testing.assert_array_equal(yc, y)


def test_xrdpattern_order_and_non_anode_wavelengths():
    mo = cc.source_wavelength(0.71359, 0.70930)          # xrdpattern lists Mo as (Ka2, Ka1)
    assert mo.anode == "Mo" and mo.lambda_src == 0.70930
    sync = cc.source_wavelength(1.2398, None)             # 10 keV synchrotron
    assert sync.anode is None and sync.how == "stated_primary" and sync.lambda_src == 1.2398
    assert cc.source_wavelength(None, None) is None
    assert cc.source_wavelength(float("nan")) is None


def test_points_beyond_the_cu_limit_are_dropped_and_output_is_increasing():
    src = cc.source_wavelength(0.70930)                    # Mo: 2theta_src > ~59 deg maps past 180 at Cu
    x = np.concatenate([np.linspace(80, 3, 400), [20.0]])  # descending, with a duplicate
    y = np.arange(x.size, dtype=float)
    xc, yc = cc.to_cu(x, y, src)
    assert np.all(np.diff(xc) > 0)
    assert xc.max() < 180
    d = 0.70930 / (2 * np.sin(np.deg2rad(x / 2)))
    assert len(xc) == len(np.unique(x[1.5406 / (2 * d) <= 1]))


def test_coverage_rule_boundaries():
    x = np.linspace(5, 47.5, 200)                          # exactly 50% of 5-90, exactly 200 points
    assert cc.coverage_pct(x) == pytest.approx(50.0)
    assert cc.passes_coverage(x)
    assert not cc.passes_coverage(np.linspace(5, 47.5, 199))
    assert not cc.passes_coverage(np.linspace(5, 47.0, 400))
    assert cc.points_in_grid(np.linspace(0, 100, 101)) == 86


def test_written_file_reads_back_like_the_frozen_loader(tmp_path):
    x = np.linspace(5, 90, 300)
    y = np.linspace(1, 2, 300)
    p = tmp_path / "a.xy"
    cc.write_xy(p, x, y)
    raw = np.loadtxt(p, comments="#", delimiter=None)    # what evaluate_real.parse_real_pattern does
    np.testing.assert_allclose(raw[:, 0], x, atol=1e-6)
    np.testing.assert_allclose(raw[:, 1], y, rtol=1e-7)
