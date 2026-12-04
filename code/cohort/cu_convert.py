"""Wavelength handling for the measured cohort (pre-registration §6.3 rules 4-5, §7.1).

Every included pattern is written as a Cu-equivalent two-column file: 2theta in degrees on
the Cu Ka1 scale (1.5406 A), strictly increasing. Cu Ka data is copied unchanged (Ka2 is not
stripped). Any other wavelength is converted through d-spacing,

    d = lambda_src / (2 sin theta_src),   2theta_Cu = 2 arcsin(1.5406 / (2 d)),

and points with 1.5406 / (2 d) > 1 are dropped. No Lorentz-polarization, absorption or
intensity correction is applied (§7.1), so converted patterns keep their source intensities.

Choice of lambda_src (fixed here, before any data is downloaded): when the stated wavelength(s)
match a laboratory anode's Ka lines within 0.5%, lambda_src is that anode's Ka1 line, the line
the Cu target grid also uses. Otherwise (synchrotron, Ga-jet, any single stated value)
lambda_src is the stated primary wavelength. The anode table is pymatgen's / xrdpattern's
Ka1 and Ka2 values.

The coverage rule (§6.3 rule 5) uses the same span formula as the conference paper's
`training/build_real_dataset.py::coverage_pct`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CU_KA1 = 1.5406                 # target grid (§7.1)
GRID_MIN_DEG, GRID_MAX_DEG = 5.0, 90.0
MIN_COVERAGE_PCT = 50.0         # §6.3 rule 5
MIN_POINTS_IN_GRID = 200        # §6.3 rule 5
ANODE_MATCH_REL_TOL = 0.005

# (Ka1, Ka2) in angstrom.
ANODES: dict[str, tuple[float, float]] = {
    "Cu": (1.54056, 1.54439),
    "Mo": (0.70930, 0.71359),
    "Co": (1.78896, 1.79285),
    "Fe": (1.93604, 1.93998),
    "Cr": (2.28970, 2.29361),
    "Ag": (0.559421, 0.563813),
}


@dataclass(frozen=True)
class SourceWavelength:
    lambda_src: float           # angstrom, used for the conversion
    anode: str | None           # "Cu", "Mo", ... or None for a non-anode wavelength
    how: str                    # "anode_ka1" or "stated_primary"

    @property
    def is_cu(self) -> bool:
        return self.anode == "Cu"


def _match_anode(value: float) -> str | None:
    for anode, (ka1, ka2) in ANODES.items():
        lo, hi = ka1 * (1 - ANODE_MATCH_REL_TOL), ka2 * (1 + ANODE_MATCH_REL_TOL)
        if lo <= value <= hi:
            return anode
    return None


def source_wavelength(primary: float | None, secondary: float | None = None) -> SourceWavelength | None:
    """Decide lambda_src from the stated wavelength(s). None if no usable wavelength is stated."""
    stated = [w for w in (primary, secondary) if w is not None and math.isfinite(w) and w > 0]
    if not stated:
        return None
    anodes = {_match_anode(w) for w in stated}
    if len(anodes) == 1 and None not in anodes:
        anode = anodes.pop()
        return SourceWavelength(ANODES[anode][0], anode, "anode_ka1")
    first = primary if primary is not None and math.isfinite(primary) and primary > 0 else stated[0]
    return SourceWavelength(float(first), _match_anode(first), "stated_primary")


def to_cu(two_theta_deg: np.ndarray, intensity: np.ndarray, src: SourceWavelength) -> tuple[np.ndarray, np.ndarray]:
    """Return (2theta_Cu, intensity), sorted by 2theta, duplicates and non-finite points removed.

    Cu Ka data keeps its 2theta values. Other data is converted through d-spacing.
    """
    x = np.asarray(two_theta_deg, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(f"2theta and intensity must be 1-D arrays of equal length, got {x.shape} and {y.shape}")
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (x < 180)
    x, y = x[ok], y[ok]
    if not src.is_cu:
        theta = np.deg2rad(x / 2.0)
        d = src.lambda_src / (2.0 * np.sin(theta))
        s = CU_KA1 / (2.0 * d)
        keep = s <= 1.0
        x, y = np.rad2deg(2.0 * np.arcsin(s[keep])), y[keep]
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if x.size:
        first = np.concatenate(([True], np.diff(x) > 0))   # drop repeated 2theta values, keep the first
        x, y = x[first], y[first]
    return x, y


def coverage_pct(two_theta_cu: np.ndarray) -> float:
    """Share of the 5-90 deg model grid spanned by the pattern (same formula as build_real_dataset.py)."""
    if two_theta_cu.size == 0:
        return 0.0
    lo = max(float(two_theta_cu.min()), GRID_MIN_DEG)
    hi = min(float(two_theta_cu.max()), GRID_MAX_DEG)
    return 100.0 * max(0.0, hi - lo) / (GRID_MAX_DEG - GRID_MIN_DEG)


def points_in_grid(two_theta_cu: np.ndarray) -> int:
    return int(((two_theta_cu >= GRID_MIN_DEG) & (two_theta_cu <= GRID_MAX_DEG)).sum())


def passes_coverage(two_theta_cu: np.ndarray) -> bool:
    return coverage_pct(two_theta_cu) >= MIN_COVERAGE_PCT and points_in_grid(two_theta_cu) >= MIN_POINTS_IN_GRID


def write_xy(path, two_theta_cu: np.ndarray, intensity: np.ndarray) -> None:
    """Two-column whitespace text, readable by evaluate_real.parse_real_pattern (np.loadtxt)."""
    with open(path, "w") as f:
        for a, b in zip(two_theta_cu, intensity):
            f.write(f"{a:.6f} {b:.8g}\n")
