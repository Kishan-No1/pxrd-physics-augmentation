"""Physics-informed augmentation constants.

Mirrors config.py's pattern of keeping every numeric knob in one auditable
place. These values are NOT from the paper (the paper's synthetic patterns
are deliberately clean) -- they are engineering defaults grounded in typical
laboratory Bragg-Brentano powder-diffractometer behavior, chosen so the
augmented corpus resembles real experimental artifacts without being tuned to
any specific instrument. See augment.py module docstring for how each range
is used.

Per-effect probabilities: each of the 5 effects fires independently per
structure (not "all 5 always on"), so the augmented corpus is heterogeneous
like real experimental data -- most real patterns show broadening and some
background, but not every pattern has strong texture or a large zero-shift.
"""

from __future__ import annotations

# --- Effect application probabilities (independent per structure) -----------
PROB_BACKGROUND = 0.9
PROB_BROADENING = 1.0  # every real instrument broadens peaks to some degree
PROB_ZERO_SHIFT = 0.7
PROB_NOISE = 0.9
PROB_PREFERRED_ORIENTATION = 0.4

# --- Additive background ------------------------------------------------------
BACKGROUND_POLY_DEGREE_RANGE = (2, 3)  # inclusive
# Background contribution at the pattern's peak, as a fraction of max intensity
# (ratio-based so it's scale-invariant regardless of a structure's absolute
# simulated intensity -- patterns are already max-normalized to 1).
BACKGROUND_PEAK_RATIO_RANGE = (0.05, 0.30)
BACKGROUND_HALO_PROB = 0.3  # amorphous/glass-capillary halo, not always present
BACKGROUND_HALO_CENTER_DEG_RANGE = (15.0, 35.0)
BACKGROUND_HALO_FWHM_DEG_RANGE = (10.0, 20.0)
BACKGROUND_HALO_AMPLITUDE_RATIO_RANGE = (0.0, 0.15)

# --- Instrumental broadening (Caglioti FWHM^2 = U*tan^2(theta) + V*tan(theta) + W) -
# Typical lab Bragg-Brentano instrumental-resolution-function ranges (deg^2).
CAGLIOTI_U_RANGE = (0.001, 0.02)
CAGLIOTI_V_RANGE = (-0.01, 0.001)
CAGLIOTI_W_RANGE = (0.001, 0.01)

# --- Sample broadening (size + microstrain) -----------------------------------
# Scherrer-type size broadening: constant-in-2theta FWHM contribution (deg),
# corresponding to roughly 30-300 nm crystallites at Cu-Ka via FWHM ~= K*lambda/(L*cos(theta)).
SIZE_BROADENING_FWHM_DEG_RANGE = (0.02, 0.3)
# Strain broadening scales as eta * tan(theta); eta is fractional microstrain.
STRAIN_FRACTION_RANGE = (0.0, 0.005)

# --- 2theta zero-point shift ---------------------------------------------------
ZERO_SHIFT_DEG_RANGE = (-0.05, 0.05)

# --- Counting-statistics noise (Poisson, signal-dependent variance) -----------
# Synthetic "counts at peak" target -- higher means less relative noise.
COUNTS_AT_MAX_LOG_RANGE = (500.0, 5000.0)  # log-uniform

# --- Preferred orientation (March-Dollase, approximated on the resampled curve) -
# r=1 -> no texture; r<1 -> increasing texture. Restricted to a mild-to-moderate
# range since r much below ~0.7 is visually extreme for typical powders.
MARCH_R_RANGE = (0.7, 1.0)
# Minimum peak prominence (relative to pattern max) for scipy.signal.find_peaks
# to consider a local maximum a "peak" worth reweighting.
PEAK_PROMINENCE_RATIO = 0.02
