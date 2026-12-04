"""Powder XRD simulation via Dans-Diffraction, matching the paper's parameters.

Paper: "The powder diffractograms were simulated using a 2theta range between
5 degrees and 90 degrees, with 10,824 total intensity points (simulating a
step size around 0.008 degrees) and default parameters from the Dans
Diffraction package, that uses copper (Cu) as the source with a wavelength
of 1.5406 Angstrom and 0.01 degree peak width... normalizing the
diffractograms from their maximum intensity, we constrained all intensity
values to be within the [0, 1] interval."

Empirically verified against this codebase's fixtures: calling
``Crystal.Scatter.powder`` with ``wavelength_a=1.5406``, ``min_twotheta=5``,
``max_twotheta=90`` and Dans-Diffraction's untouched default ``peak_width``
(its class default is literally ``0.01``, matching the paper's stated value)
produces a native, non-uniformly-spaced grid of ~10,822-10,824 points with a
mean step of ~0.00785 degrees -- i.e. the paper's parameters are exactly
Dans-Diffraction's defaults on this wavelength/range, and the point count
falls out naturally rather than being independently chosen. Because the
native point count varies slightly per structure (peak_width-dependent range
extension), every pattern is resampled onto one fixed, evenly-spaced
``N_POINTS``-point 2theta grid (see config.py) via linear interpolation so
every output record has the same vector length -- this resampling step is
the most plausible role for PyAstronomy per the paper's package list (see
Open Item #3 in preprocessing/README.md); plain numpy interpolation is used
here since it is physics-equivalent for this purpose.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    N_POINTS,
    PEAK_WIDTH_DEG,
    TWO_THETA_GRID_DEG,
    TWO_THETA_MAX_DEG,
    TWO_THETA_MIN_DEG,
    WAVELENGTH_CU_KA_ANGSTROM,
)


@dataclass(frozen=True)
class Pattern:
    two_theta_deg: np.ndarray  # shape (N_POINTS,)
    intensity: np.ndarray  # shape (N_POINTS,), normalized to [0, 1]


class XrdSimulationError(RuntimeError):
    """Raised when Dans-Diffraction cannot produce a usable pattern for a CIF."""


def simulate_pattern(cif_path: Path) -> Pattern:
    """Simulate a Cu Ka powder pattern for the structure in ``cif_path``.

    Resamples Dans-Diffraction's native output onto the fixed
    ``config.TWO_THETA_GRID_DEG`` grid and normalizes by max intensity.
    """
    import Dans_Diffraction as dif  # imported lazily: heavy, matplotlib-backed import

    try:
        # Dans-Diffraction prints progress/warnings straight to stdout for
        # large structures (reflection-splitting, deuterium substitution,
        # etc.) independent of the `output=False` flag below, which only
        # silences setup_scatter's settings dump. Captured here so a batch
        # run over 100K+ files doesn't flood the console/log.
        with contextlib.redirect_stdout(io.StringIO()):
            xtl = dif.Crystal(str(cif_path))
            xtl.Scatter.setup_scatter(
                scattering_type="xray",
                wavelength_a=WAVELENGTH_CU_KA_ANGSTROM,
                min_twotheta=TWO_THETA_MIN_DEG,
                max_twotheta=TWO_THETA_MAX_DEG,
                output=False,
            )
            native_tth, native_inten, _reflections = xtl.Scatter.powder(
                scattering_type="xray",
                units="tth",
                peak_width=PEAK_WIDTH_DEG,
                powder_average=True,
            )
    except Exception as exc:
        raise XrdSimulationError(f"{type(exc).__name__}: {exc}") from exc

    native_tth = np.asarray(native_tth, dtype=float)
    native_inten = np.asarray(native_inten, dtype=float)
    if native_tth.size == 0 or not np.isfinite(native_inten).any():
        raise XrdSimulationError("Dans-Diffraction returned an empty/non-finite pattern")

    resampled = np.interp(TWO_THETA_GRID_DEG, native_tth, native_inten)
    normalized = normalize_max(resampled)
    return Pattern(two_theta_deg=TWO_THETA_GRID_DEG.copy(), intensity=normalized)


def normalize_max(intensity: np.ndarray) -> np.ndarray:
    """Normalize by maximum intensity to [0, 1], per the paper's method."""
    peak = intensity.max()
    if not np.isfinite(peak) or peak <= 0:
        raise XrdSimulationError("pattern has non-positive/non-finite maximum intensity")
    normalized = intensity / peak
    return np.clip(normalized, 0.0, 1.0)
