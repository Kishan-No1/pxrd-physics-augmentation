"""Physics-informed augmentation of clean simulated powder patterns.

Turns a clean xrd_simulate.Pattern into a distorted one carrying five
independent, randomly-toggled effects meant to resemble real experimental
XRD artifacts the paper's clean synthetic training data never included:

  1. additive background (polynomial baseline + optional amorphous halo)
  2. variable peak broadening (instrumental Caglioti + sample size/strain)
  3. 2theta zero-point shift
  4. intensity noise (Poisson counting statistics, not additive Gaussian --
     variance scales with signal, matching real detector behavior)
  5. preferred-orientation-like intensity reweighting

Effect 5 is an APPROXIMATION: true March-Dollase preferred-orientation
correction needs per-reflection hkl indices and a real texture axis, which
xrd_simulate.simulate_pattern discards after resampling onto the fixed
grid (see xrd_simulate.py's `_reflections` throwaway). Re-deriving hkl would
mean re-running Dans-Diffraction per structure, undoing the whole point of
building this stage on top of already-simulated JSON records. Instead, this
module peak-detects on the resampled 1D curve and reweights each detected
peak's local neighborhood by a March-Dollase-shaped factor, using peak-to-
peak index distance as a proxy for the angle between a reflection and an
arbitrary "preferred" direction. This produces a plausible, non-uniform
peak-intensity redistribution -- not a physically exact texture correction.
Every record's `augmentation.preferred_orientation.method` field is stamped
"peak_proxy_approximation" so this is never confused with the real thing.

No changes are needed anywhere else in the pipeline: `augment_pattern`
returns a normal `xrd_simulate.Pattern`, so `radial_image.generate_radial_image`
(and everything downstream) consumes it exactly like a clean pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import augment_config as ac
from .config import TWO_THETA_STEP_DEG
from .xrd_simulate import Pattern, normalize_max

_FWHM_TO_SIGMA = 1.0 / 2.3548200450309493  # Gaussian FWHM = 2.3548 * sigma

# The five independently-firing effects, in the order sample_params draws them.
# Used by --disable-effect and by the leave-one-out ablation corpora.
EFFECT_NAMES = ("background", "broadening", "zero_shift", "noise", "texture")


def effect_streams(seed: int) -> dict[str, np.random.Generator]:
    """One independent RNG per effect, derived from a single seed.

    THIS IS WHAT MAKES THE LEAVE-ONE-OUT ABLATION A CONTROLLED EXPERIMENT.
    add_background, apply_counting_noise and apply_preferred_orientation each
    draw from their rng and each returns early when their effect is off. With
    one shared stream, switching background off would shift every subsequent
    draw, so a "no background" corpus would differ from the full corpus in the
    noise and texture applied too -- five confounded corpora instead of five
    controlled ones. Independent streams make removing an effect a genuine
    one-variable change: every other effect sees the exact same random numbers
    it would have seen in the full corpus.

    numpy's SeedSequence.spawn is the supported way to derive statistically
    independent child streams from one seed.
    """
    children = np.random.SeedSequence(seed).spawn(len(EFFECT_NAMES))
    return {name: np.random.default_rng(child) for name, child in zip(EFFECT_NAMES, children)}


@dataclass(frozen=True)
class AugmentationParams:
    """Every sampled value for one structure's augmentation recipe.

    Serialized verbatim into the output record's `augmentation` field so any
    odd-looking augmented pattern can be traced back to exactly what was
    applied and with what parameters.
    """

    background_applied: bool
    background_degree: int
    background_peak_ratio: float
    background_halo_applied: bool
    background_halo_center_deg: float
    background_halo_fwhm_deg: float
    background_halo_amplitude_ratio: float

    broadening_applied: bool
    caglioti_u: float
    caglioti_v: float
    caglioti_w: float
    size_fwhm_deg: float
    strain_fraction: float

    zero_shift_applied: bool
    zero_shift_deg: float

    noise_applied: bool
    counts_at_max: float

    preferred_orientation_applied: bool
    march_r: float

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["preferred_orientation_method"] = "peak_proxy_approximation"
        return d


def sample_params(rng: np.random.Generator, strength: float = 1.0,
                  disabled: tuple[str, ...] = ()) -> AugmentationParams:
    """Draw one augmentation recipe. Each effect independently on/off per its
    own probability, per augment_config.py, so the corpus is heterogeneous.

    ``strength`` scales every MAGNITUDE *after* the draw and never touches the
    RNG stream: every random value is drawn exactly once, in the same order,
    regardless of strength. So for a fixed seed, strengths 0.5 and 1.0 fire the
    same effects with the same underlying random numbers and differ only in how
    hard each effect is applied. That is what makes a strength sweep one
    controlled variable rather than five unrelated corpora. Probabilities are
    NOT scaled: which structures receive which effects is held fixed.

    Scaling conventions (strength = s):
      * additive amplitudes (background, halo)          x s
      * broadening widths (size FWHM, microstrain)      x s
      * Caglioti U/V/W -- these are FWHM^2 coefficients, so x s^2, making the
        resulting FWHM scale linearly with s like the other widths
      * 2theta zero-shift (signed)                      x s
      * counting noise: counts_at_max / s -- fewer counts = noisier, since
        Poisson SNR ~ sqrt(counts)
      * March-Dollase r -> 1 - (1 - r) * s, floored at 0.3 (r = 1 is no
        texture; s > 1 can push below the config range, so a hard floor applies)

    ``strength == 0`` switches every effect OFF (each apply_* returns early on
    its flag), so it reproduces the clean pattern exactly. The sweep uses that
    as its zero point and as a pipeline-identity check.

    ``disabled`` names effects to force off for a leave-one-out ablation corpus.
    Like ``strength``, it is applied AFTER every draw, so the corpora differ only
    in the named effect. Pair it with ``effect_streams`` (see above) so the
    disabled effect's skipped rng draws cannot perturb the others either.
    """
    if strength < 0:
        raise ValueError(f"strength must be >= 0, got {strength}")
    unknown = set(disabled) - set(EFFECT_NAMES)
    if unknown:
        raise ValueError(f"unknown effect(s) to disable: {sorted(unknown)}; expected {EFFECT_NAMES}")
    s = float(strength)
    on = s > 0.0
    off = set(disabled)
    deg_lo, deg_hi = ac.BACKGROUND_POLY_DEGREE_RANGE

    # --- draws: identical sequence at every strength (see docstring) ---
    background_applied = (rng.random() < ac.PROB_BACKGROUND) and on and "background" not in off
    background_degree = int(rng.integers(deg_lo, deg_hi + 1))
    background_peak_ratio = float(rng.uniform(*ac.BACKGROUND_PEAK_RATIO_RANGE))
    background_halo_applied = (rng.random() < ac.BACKGROUND_HALO_PROB) and on and "background" not in off
    background_halo_center_deg = float(rng.uniform(*ac.BACKGROUND_HALO_CENTER_DEG_RANGE))
    background_halo_fwhm_deg = float(rng.uniform(*ac.BACKGROUND_HALO_FWHM_DEG_RANGE))
    background_halo_amplitude_ratio = float(rng.uniform(*ac.BACKGROUND_HALO_AMPLITUDE_RATIO_RANGE))
    broadening_applied = (rng.random() < ac.PROB_BROADENING) and on and "broadening" not in off
    caglioti_u = float(rng.uniform(*ac.CAGLIOTI_U_RANGE))
    caglioti_v = float(rng.uniform(*ac.CAGLIOTI_V_RANGE))
    caglioti_w = float(rng.uniform(*ac.CAGLIOTI_W_RANGE))
    size_fwhm_deg = float(rng.uniform(*ac.SIZE_BROADENING_FWHM_DEG_RANGE))
    strain_fraction = float(rng.uniform(*ac.STRAIN_FRACTION_RANGE))
    zero_shift_applied = (rng.random() < ac.PROB_ZERO_SHIFT) and on and "zero_shift" not in off
    zero_shift_deg = float(rng.uniform(*ac.ZERO_SHIFT_DEG_RANGE))
    noise_applied = (rng.random() < ac.PROB_NOISE) and on and "noise" not in off
    counts_at_max = float(np.exp(rng.uniform(*np.log(ac.COUNTS_AT_MAX_LOG_RANGE))))
    preferred_orientation_applied = (rng.random() < ac.PROB_PREFERRED_ORIENTATION) and on and "texture" not in off
    march_r = float(rng.uniform(*ac.MARCH_R_RANGE))

    # --- post-draw magnitude scaling ---
    return AugmentationParams(
        background_applied=background_applied,
        background_degree=background_degree,
        background_peak_ratio=background_peak_ratio * s,
        background_halo_applied=background_halo_applied,
        background_halo_center_deg=background_halo_center_deg,
        background_halo_fwhm_deg=background_halo_fwhm_deg,
        background_halo_amplitude_ratio=background_halo_amplitude_ratio * s,
        broadening_applied=broadening_applied,
        caglioti_u=caglioti_u * s * s,
        caglioti_v=caglioti_v * s * s,
        caglioti_w=caglioti_w * s * s,
        size_fwhm_deg=size_fwhm_deg * s,
        strain_fraction=strain_fraction * s,
        zero_shift_applied=zero_shift_applied,
        zero_shift_deg=zero_shift_deg * s,
        noise_applied=noise_applied,
        counts_at_max=(counts_at_max / s) if on else counts_at_max,
        preferred_orientation_applied=preferred_orientation_applied,
        march_r=float(max(0.3, min(1.0, 1.0 - (1.0 - march_r) * s))),
    )


def add_background(two_theta: np.ndarray, intensity: np.ndarray, params: AugmentationParams, rng: np.random.Generator) -> np.ndarray:
    if not params.background_applied:
        return intensity

    x = np.linspace(-1.0, 1.0, two_theta.size)
    coeffs = rng.uniform(-1.0, 1.0, size=params.background_degree + 1)
    raw = np.polynomial.polynomial.polyval(x, coeffs)
    raw -= raw.min()  # keep background non-negative
    peak = raw.max()
    baseline = (raw / peak) * params.background_peak_ratio if peak > 0 else np.zeros_like(raw)

    if params.background_halo_applied:
        sigma = params.background_halo_fwhm_deg * _FWHM_TO_SIGMA
        halo = np.exp(-0.5 * ((two_theta - params.background_halo_center_deg) / sigma) ** 2)
        baseline = baseline + halo * params.background_halo_amplitude_ratio

    return intensity + baseline


def _variable_width_gaussian_blur(intensity: np.ndarray, sigma_px: np.ndarray, n_segments: int = 16) -> np.ndarray:
    """Space-varying Gaussian blur: blend several fixed-width blurs (one per
    segment, sigma = local average) with triangular crossfade weights, rather
    than a single global convolution -- since FWHM genuinely varies with 2theta
    per the Caglioti relation, a single fixed-width convolve would be wrong at
    both ends of the pattern.
    """
    n = intensity.size
    edges = np.linspace(0, n, n_segments + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    x = np.arange(n, dtype=float)

    weights = np.zeros((n_segments, n))
    for i, c in enumerate(centers):
        w = np.zeros(n)
        left = centers[i - 1] if i > 0 else None
        right = centers[i + 1] if i < n_segments - 1 else None
        if left is None:
            w[x <= c] = 1.0
        else:
            mask = (x >= left) & (x <= c)
            w[mask] = (x[mask] - left) / (c - left)
        if right is None:
            w[x >= c] = np.maximum(w[x >= c], 1.0)
        else:
            mask = (x >= c) & (x <= right)
            w[mask] = np.maximum(w[mask], (right - x[mask]) / (right - c))
        weights[i] = w
    weights /= weights.sum(axis=0, keepdims=True)

    out = np.zeros(n)
    for i in range(n_segments):
        lo, hi = int(edges[i]), int(edges[i + 1])
        seg_sigma = max(float(sigma_px[lo:hi].mean()), 1e-6) if hi > lo else 1e-6
        out += weights[i] * gaussian_filter1d(intensity, sigma=seg_sigma)
    return out


def apply_broadening(two_theta: np.ndarray, intensity: np.ndarray, params: AugmentationParams) -> np.ndarray:
    if not params.broadening_applied:
        return intensity

    theta_rad = np.radians(two_theta / 2.0)
    tan_theta = np.tan(theta_rad)

    fwhm_sq_inst = params.caglioti_u * tan_theta**2 + params.caglioti_v * tan_theta + params.caglioti_w
    fwhm_inst = np.sqrt(np.clip(fwhm_sq_inst, 1e-8, None))
    fwhm_size = np.full_like(tan_theta, params.size_fwhm_deg)
    fwhm_strain = params.strain_fraction * np.abs(tan_theta) * (180.0 / np.pi) * 4.0

    fwhm_total_deg = np.sqrt(fwhm_inst**2 + fwhm_size**2 + fwhm_strain**2)
    sigma_deg = fwhm_total_deg * _FWHM_TO_SIGMA
    sigma_px = sigma_deg / TWO_THETA_STEP_DEG

    return _variable_width_gaussian_blur(intensity, sigma_px)


def apply_zero_shift(two_theta: np.ndarray, intensity: np.ndarray, params: AugmentationParams) -> np.ndarray:
    if not params.zero_shift_applied:
        return intensity
    return np.interp(two_theta - params.zero_shift_deg, two_theta, intensity, left=0.0, right=0.0)


def apply_counting_noise(intensity: np.ndarray, params: AugmentationParams, rng: np.random.Generator) -> np.ndarray:
    if not params.noise_applied:
        return intensity
    scaled = np.clip(intensity, 0.0, None) * params.counts_at_max
    noisy_counts = rng.poisson(scaled)
    return noisy_counts / params.counts_at_max


def apply_preferred_orientation(intensity: np.ndarray, params: AugmentationParams, rng: np.random.Generator) -> np.ndarray:
    if not params.preferred_orientation_applied:
        return intensity

    peak = intensity.max()
    if peak <= 0:
        return intensity
    peaks, _ = find_peaks(intensity, prominence=ac.PEAK_PROMINENCE_RATIO * peak)
    if peaks.size == 0:
        return intensity

    pref_idx = rng.choice(peaks)
    distances = np.abs(peaks.astype(float) - pref_idx)
    max_dist = distances.max()
    alpha = (distances / max_dist) * (np.pi / 2.0) if max_dist > 0 else np.zeros_like(distances)

    r = params.march_r
    weight = (r**2 * np.cos(alpha) ** 2 + np.sin(alpha) ** 2 / r) ** (-1.5)

    out = intensity.copy()
    window = 5  # +/- points around each peak's index treated as its neighborhood
    for peak_idx, w in zip(peaks, weight):
        lo = max(0, peak_idx - window)
        hi = min(intensity.size, peak_idx + window + 1)
        out[lo:hi] = out[lo:hi] * w
    return out


def augment_pattern(pattern: Pattern, params: AugmentationParams, rng: np.random.Generator,
                    streams: dict[str, np.random.Generator] | None = None) -> Pattern:
    """Apply all requested effects in physical order, then renormalize to
    [0,1] via the same convention xrd_simulate.py uses for clean patterns.

    ``streams`` (from ``effect_streams``) gives each effect its own generator so
    a disabled effect cannot shift the random numbers the others receive -- see
    that function. Omitting it keeps the original single-stream behaviour, which
    is what the existing output_augmented_s* corpora were generated with; do not
    mix the two within one comparison.
    """
    two_theta = pattern.two_theta_deg
    intensity = pattern.intensity
    r = (lambda name: streams[name]) if streams is not None else (lambda name: rng)

    intensity = apply_broadening(two_theta, intensity, params)
    intensity = apply_preferred_orientation(intensity, params, r("texture"))
    intensity = add_background(two_theta, intensity, params, r("background"))
    intensity = apply_zero_shift(two_theta, intensity, params)
    intensity = apply_counting_noise(intensity, params, r("noise"))

    normalized = normalize_max(np.clip(intensity, 0.0, None))
    return Pattern(two_theta_deg=two_theta.copy(), intensity=normalized)
