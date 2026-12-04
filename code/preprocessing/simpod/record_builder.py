"""Assemble the final per-structure JSON-serializable record.

Field set matches the paper's stated extraction targets: ID, space group,
cell parameters (a, b, c, alpha, beta, gamma), atom types, atomic
coordinates, atomic content, plus the simulated diffractogram and (once
available) a pointer to the radial image.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from .cif_parser import ParsedStructure
from .config import PEAK_WIDTH_DEG, PIPELINE_VERSION, WAVELENGTH_CU_KA_ANGSTROM
from .xrd_simulate import Pattern


def build_record(
    parsed: ParsedStructure,
    pattern: Pattern,
    *,
    radial_image_ref: dict[str, Any] | None,
    cif_parser_version: str,
    xrd_simulator_version: str,
) -> dict[str, Any]:
    return {
        "id": parsed.cod_id,
        "source_path": str(parsed.source_path),
        "space_group": {
            "hm_symbol": parsed.space_group_hm,
            "it_number": parsed.space_group_number,
        },
        "cell_parameters": {
            "a": parsed.cell_a,
            "b": parsed.cell_b,
            "c": parsed.cell_c,
            "alpha": parsed.cell_alpha,
            "beta": parsed.cell_beta,
            "gamma": parsed.cell_gamma,
        },
        "atom_types": parsed.atom_types,
        "atomic_content": parsed.atomic_content,
        "n_atoms_asymmetric_unit": parsed.n_atoms_asymmetric_unit,
        "atomic_coordinates": [
            {
                "label": s.label,
                "element": s.element,
                "x": s.x,
                "y": s.y,
                "z": s.z,
                "occupancy": s.occupancy,
            }
            for s in parsed.sites
        ],
        "chemical_formula_sum": parsed.chemical_formula_sum,
        "diffractogram": {
            "two_theta_deg": pattern.two_theta_deg.tolist(),
            "intensity": pattern.intensity.tolist(),
            "n_points": len(pattern.intensity),
            "wavelength_angstrom": WAVELENGTH_CU_KA_ANGSTROM,
            "peak_width_deg": PEAK_WIDTH_DEG,
        },
        "radial_image": radial_image_ref,
        "provenance": {
            "cif_parser": cif_parser_version,
            "xrd_simulator": xrd_simulator_version,
            "pipeline_version": PIPELINE_VERSION,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
    }
