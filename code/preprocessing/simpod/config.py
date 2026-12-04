"""Paper-derived constants for the SIMPOD-replication pipeline.

Ground truth: Rincon et al., 2025, "A new benchmark for machine learning
applied to powder X-ray diffraction", Scientific Data 12:1186,
DOI 10.1038/s41597-025-05534-3.

    "We only selected crystal structures with more than 4 atoms in the
    asymmetric unit... and up to 256 atoms due to computational cost.
    The powder diffractograms were simulated using a 2theta range between
    5 degrees and 90 degrees, with 10,824 total intensity points (simulating
    a step size around 0.008 degrees) and default parameters from the Dans
    Diffraction package, that uses copper (Cu) as the source with a
    wavelength of 1.5406 Angstrom and 0.01 degree peak width. By normalizing
    the diffractograms from their maximum intensity, we constrained all
    intensity values to be within the [0, 1] interval."

Every numeric parameter pulled directly from that paragraph lives here, and
nowhere else, so the pipeline can be audited against the paper in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PAPER_DOI = "10.1038/s41597-025-05534-3"

# --- Atom-count filter (asymmetric unit) ------------------------------------
# "more than 4 atoms" -> strictly greater than 4, i.e. minimum 5.
MIN_ATOMS_ASYMMETRIC_UNIT = 4
# "up to 256 atoms" -> OPEN ITEM: interpreted as inclusive (<=256). See
# preprocessing/README.md "Open Items" for the documented rationale.
MAX_ATOMS_ASYMMETRIC_UNIT = 256

# --- Powder XRD simulation ---------------------------------------------------
TWO_THETA_MIN_DEG = 5.0
TWO_THETA_MAX_DEG = 90.0
N_POINTS = 10824
WAVELENGTH_CU_KA_ANGSTROM = 1.5406
PEAK_WIDTH_DEG = 0.01

# Derived, not hardcoded: computed once so any future edit to the range/point
# count above automatically keeps this in sync.
TWO_THETA_STEP_DEG = (TWO_THETA_MAX_DEG - TWO_THETA_MIN_DEG) / (N_POINTS - 1)
TWO_THETA_GRID_DEG = np.linspace(TWO_THETA_MIN_DEG, TWO_THETA_MAX_DEG, N_POINTS)

# Intensity normalization target (max-intensity normalization -> [0, 1]).
NORMALIZE_MIN = 0.0
NORMALIZE_MAX = 1.0

# --- Radial image ------------------------------------------------------------
# Paper equations (1)-(3) + Methods text: "we set v = 260, k = 5, and c = 20."
# Confirmed against the released implementation, BCV-Uniandes/SIMPOD
# (Data_Creation/Data_Utils.py, save_powder_image): downsample the diffractogram
# to 1250 points via torch.nn.functional.interpolate's default (nearest-neighbor,
# not linear), then map each pixel to a radius bin z = round(k * sqrt(x^2+y^2))
# over a [-v, v] grid, and write intensity[z - c] into that bin (bins outside
# [c, c+len) stay 0). No smoothing/blur is applied in the released code -- the
# paper explicitly notes the resulting images "could present artefacts along
# the horizontal and vertical axes derived from the ... creation process",
# which is a signature of this exact discrete nearest-bin construction.
RADIAL_V = 260
RADIAL_K = 5
RADIAL_C = 20
RADIAL_DOWNSAMPLE_POINTS = 1250
RADIAL_IMAGE_SIZE = 2 * RADIAL_V + 1  # 521

# --- Cost pre-filter (root-cause fix for simulation hangs) -------------------
# Empirically, Dans-Diffraction powder-simulation wall time is bimodal: ~97-98%
# of filter-passing structures finish in <5s, while a ~2-3% tail of high-
# symmetry / large-cell structures take 60-90s+. The atom-count filter above
# does NOT catch these -- e.g. COD 1535675 has only 17 asymmetric-unit atoms
# (passes the filter) but space group Fd-3m (192 symmetry ops) expands to 3264
# atoms in the full cell and takes ~70s. The structure-factor sum cost scales
# as O(reflections x full-cell-atoms), both of which are readable from the CIF
# header in ~15ms without simulating. We compute a cheap proxy and route the
# expensive tail to a separate "slow lane" so the main parallel pool only ever
# sees fast structures and cannot stall.
#
# Proxy = n_reflections_est * full_cell_atoms, where
#   full_cell_atoms   = n_asym_sites * n_symmetry_ops (incl. centring)
#   n_reflections_est = (4/3) pi q_max^3 * V_cell / (2 pi)^3   (Ewald sphere)
#   q_max             = 4 pi sin(theta_max) / lambda
# Validated separation on timed structures: fast <= 4.7e6, slow (69-70s) >= 6.1e7.
COST_Q_MAX = 4.0 * np.pi * np.sin(np.radians(TWO_THETA_MAX_DEG / 2.0)) / WAVELENGTH_CU_KA_ANGSTROM
# Structures with proxy above this are deferred to the slow lane. Lowered to
# 1e7 after the full corpus proved to contain far more moderately-slow
# structures (higher COD prefixes are inorganic/large-cell) than the organic
# prefix-1 sample it was first calibrated on -- keeping this low keeps the main
# pool genuinely fast, and the deferred tail is drained by the slow lane (which
# has its own hard per-structure timeout). Tunable at runtime via --max-cost.
COST_PROXY_MAX = 1.0e7

# --- Pipeline plumbing --------------------------------------------------------
PIPELINE_VERSION = "0.1.0"


@dataclass(frozen=True)
class Paths:
    cif_root: Path
    output_root: Path

    @property
    def json_dir(self) -> Path:
        return self.output_root / "json"

    @property
    def radial_dir(self) -> Path:
        return self.output_root / "radial"

    @property
    def manifest_db(self) -> Path:
        return self.output_root / "manifests" / "manifest.sqlite"

    @property
    def log_dir(self) -> Path:
        return self.output_root / "logs"

    @property
    def report_dir(self) -> Path:
        return self.output_root / "reports"


def default_paths(repo_root: Path | None = None) -> Paths:
    """Paths rooted at cod/preprocessing/ by default (this file's grandparent)."""
    base = repo_root or Path(__file__).resolve().parent.parent
    return Paths(cif_root=base.parent / "cif", output_root=base / "output")
