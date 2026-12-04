from pathlib import Path

import numpy as np

from simpod import augment, xrd_simulate
from simpod.config import N_POINTS

FIXTURES = Path(__file__).parent / "fixtures"


def _clean_pattern():
    return xrd_simulate.simulate_pattern(FIXTURES / "sample_valid.cif")


def _all_effects_params(rng, **overrides):
    """Build a params object with every effect forced on, for isolation tests."""
    p = augment.sample_params(rng)
    forced = {
        "background_applied": True,
        "broadening_applied": True,
        "zero_shift_applied": True,
        "noise_applied": True,
        "preferred_orientation_applied": True,
    }
    forced.update(overrides)
    return augment.AugmentationParams(**{**p.__dict__, **forced})


def test_augment_pattern_preserves_shape_and_range():
    pattern = _clean_pattern()
    rng = np.random.default_rng(0)
    params = _all_effects_params(rng)
    augmented = augment.augment_pattern(pattern, params, rng)

    assert augmented.intensity.shape == (N_POINTS,)
    assert augmented.two_theta_deg.shape == (N_POINTS,)
    assert augmented.intensity.min() >= 0.0
    assert augmented.intensity.max() <= 1.0
    assert np.isclose(augmented.intensity.max(), 1.0)  # renormalized


def test_augment_pattern_deterministic_given_seed():
    pattern = _clean_pattern()
    rng1 = np.random.default_rng(42)
    params1 = augment.sample_params(rng1)
    result1 = augment.augment_pattern(pattern, params1, np.random.default_rng(42))

    rng2 = np.random.default_rng(42)
    params2 = augment.sample_params(rng2)
    result2 = augment.augment_pattern(pattern, params2, np.random.default_rng(42))

    assert params1 == params2
    assert np.allclose(result1.intensity, result2.intensity)


def test_no_effects_applied_returns_renormalized_clean_pattern():
    pattern = _clean_pattern()
    rng = np.random.default_rng(0)
    params = augment.AugmentationParams(
        background_applied=False, background_degree=2, background_peak_ratio=0.1,
        background_halo_applied=False, background_halo_center_deg=20.0,
        background_halo_fwhm_deg=15.0, background_halo_amplitude_ratio=0.0,
        broadening_applied=False, caglioti_u=0.005, caglioti_v=-0.002, caglioti_w=0.003,
        size_fwhm_deg=0.05, strain_fraction=0.001,
        zero_shift_applied=False, zero_shift_deg=0.0,
        noise_applied=False, counts_at_max=1000.0,
        preferred_orientation_applied=False, march_r=0.9,
    )
    result = augment.augment_pattern(pattern, params, rng)
    assert np.allclose(result.intensity, pattern.intensity, atol=1e-6)


def test_background_effect_changes_pattern():
    pattern = _clean_pattern()
    rng = np.random.default_rng(1)
    params = _all_effects_params(
        rng,
        broadening_applied=False, zero_shift_applied=False,
        noise_applied=False, preferred_orientation_applied=False,
        background_applied=True, background_peak_ratio=0.3,
    )
    result = augment.augment_pattern(pattern, params, rng)
    assert not np.allclose(result.intensity, pattern.intensity, atol=1e-4)


def test_broadening_effect_changes_pattern():
    pattern = _clean_pattern()
    rng = np.random.default_rng(2)
    params = _all_effects_params(
        rng,
        background_applied=False, zero_shift_applied=False,
        noise_applied=False, preferred_orientation_applied=False,
        broadening_applied=True,
    )
    result = augment.augment_pattern(pattern, params, rng)
    assert not np.allclose(result.intensity, pattern.intensity, atol=1e-4)


def test_zero_shift_effect_changes_pattern():
    pattern = _clean_pattern()
    rng = np.random.default_rng(3)
    params = _all_effects_params(
        rng,
        background_applied=False, broadening_applied=False,
        noise_applied=False, preferred_orientation_applied=False,
        zero_shift_applied=True, zero_shift_deg=0.05,
    )
    result = augment.augment_pattern(pattern, params, rng)
    assert not np.allclose(result.intensity, pattern.intensity, atol=1e-4)


def test_noise_effect_changes_pattern():
    pattern = _clean_pattern()
    rng = np.random.default_rng(4)
    params = _all_effects_params(
        rng,
        background_applied=False, broadening_applied=False,
        zero_shift_applied=False, preferred_orientation_applied=False,
        noise_applied=True, counts_at_max=800.0,
    )
    result = augment.augment_pattern(pattern, params, rng)
    assert not np.allclose(result.intensity, pattern.intensity, atol=1e-4)


# --- Leave-one-out ablation controls -----------------------------------------
# These guard the property the ablation study's validity rests on: a corpus
# generated with one effect disabled must differ from the full corpus in that
# effect ALONE. Two things could break it -- the disabled flag leaking into
# another effect's parameters, and (subtler) the disabled effect's skipped rng
# draws shifting the stream every later effect reads from.

_SEED = 12345
_FLAGS_BY_EFFECT = {
    "background": {"background_applied", "background_halo_applied"},
    "broadening": {"broadening_applied"},
    "zero_shift": {"zero_shift_applied"},
    "noise": {"noise_applied"},
    "texture": {"preferred_orientation_applied"},
}


def test_disabling_one_effect_changes_only_that_effects_flags():
    full = augment.sample_params(np.random.default_rng(_SEED), 1.0)
    for effect in augment.EFFECT_NAMES:
        variant = augment.sample_params(np.random.default_rng(_SEED), 1.0, disabled=(effect,))
        changed = {k for k in full.__dict__ if getattr(full, k) != getattr(variant, k)}
        assert changed <= _FLAGS_BY_EFFECT[effect], (
            f"disabling {effect!r} also changed {sorted(changed - _FLAGS_BY_EFFECT[effect])}"
        )


def test_effect_streams_are_independent():
    """Consuming one effect's stream must not move any other effect's."""
    used = augment.effect_streams(_SEED)
    used["background"].uniform(-1.0, 1.0, size=4)
    used["texture"].integers(0, 10)
    fresh = augment.effect_streams(_SEED)
    scale = np.full(6, 5.0)
    assert np.array_equal(used["noise"].poisson(scale), fresh["noise"].poisson(scale))


def test_single_shared_stream_would_have_been_confounded():
    """Documents WHY effect_streams exists: the old single-rng path does couple
    the effects, so this is the failure mode being designed out."""
    consumed = np.random.default_rng(_SEED)
    consumed.uniform(-1.0, 1.0, size=4)  # what add_background would have drawn
    untouched = np.random.default_rng(_SEED)
    scale = np.full(6, 5.0)
    assert not np.array_equal(consumed.poisson(scale), untouched.poisson(scale))


def test_disabling_every_effect_reproduces_the_clean_pattern():
    clean = _clean_pattern()
    params = augment.sample_params(np.random.default_rng(_SEED), 1.0, disabled=augment.EFFECT_NAMES)
    out = augment.augment_pattern(clean, params, np.random.default_rng(0),
                                  streams=augment.effect_streams(_SEED))
    expected = xrd_simulate.normalize_max(np.clip(clean.intensity, 0.0, None))
    assert np.allclose(out.intensity, expected, atol=1e-12)


def test_unknown_effect_name_is_rejected():
    import pytest
    with pytest.raises(ValueError, match="unknown effect"):
        augment.sample_params(np.random.default_rng(0), 1.0, disabled=("bogus",))
