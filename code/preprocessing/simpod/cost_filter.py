"""Cheap, simulation-free predictor of powder-simulation cost.

Root-cause fix for the pipeline "clogging" observed during batch runs: a small
minority of structures (high symmetry and/or large unit cell) take 60-90s+ in
Dans-Diffraction while the vast majority finish in <5s. The expensive ones are
identifiable from the CIF header alone -- cell volume and space-group
multiplicity -- in ~15ms, without running the simulation. Routing them to a
separate slow lane keeps the main parallel pool fed with only fast structures
so it cannot stall.

See ``config.py`` (COST_PROXY_MAX section) for the derivation and the empirical
fast/slow separation the threshold is calibrated against.
"""

from __future__ import annotations

import math

import gemmi

from .cif_parser import ParsedStructure
from .config import COST_PROXY_MAX, COST_Q_MAX


def _cell_volume(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> float:
    """Triclinic unit-cell volume from lattice parameters (Angstrom^3)."""
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    vol_factor = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
    # Guard against tiny negative values from degenerate/garbage cells.
    return a * b * c * math.sqrt(vol_factor) if vol_factor > 0 else 0.0


def _symmetry_multiplicity(space_group_hm: str | None) -> int:
    """Number of symmetry operations incl. centring (full-cell / asym-unit ratio)."""
    if not space_group_hm:
        return 1
    try:
        sg = gemmi.SpaceGroup(space_group_hm)
    except (ValueError, RuntimeError):
        return 1
    return len(sg.operations()) if sg else 1


def cost_proxy(parsed: ParsedStructure) -> float:
    """Return the dimensionless cost proxy (reflections_est * full_cell_atoms).

    Higher means a more expensive powder simulation. Computed from header
    geometry only -- no simulation, no atomic-scattering evaluation.
    """
    volume = _cell_volume(
        parsed.cell_a, parsed.cell_b, parsed.cell_c,
        parsed.cell_alpha, parsed.cell_beta, parsed.cell_gamma,
    )
    if volume <= 0:
        return 0.0
    mult = _symmetry_multiplicity(parsed.space_group_hm)
    full_cell_atoms = parsed.n_atoms_asymmetric_unit * mult
    n_refl_est = (4.0 / 3.0) * math.pi * (COST_Q_MAX ** 3) * volume / (2.0 * math.pi) ** 3
    return n_refl_est * full_cell_atoms


def is_expensive(parsed: ParsedStructure, *, max_cost: float = COST_PROXY_MAX) -> bool:
    """True if this structure should be deferred to the slow lane."""
    return cost_proxy(parsed) > max_cost
