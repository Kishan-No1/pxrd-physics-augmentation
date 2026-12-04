"""Asymmetric-unit atom-count filter.

Paper: "We only selected crystal structures with more than 4 atoms in the
asymmetric unit... and up to 256 atoms due to computational cost."

Boundary interpretation (OPEN ITEM, see preprocessing/README.md):
"more than 4" -> strictly greater than 4 (unambiguous, minimum 5).
"up to 256"   -> interpreted as inclusive, <=256.

Disorder/partial-occupancy sites (OPEN ITEM): every ``_atom_site`` row is
counted once, the simplest literal reading of "atoms in the asymmetric
unit." ``count_unique_disorder_collapsed`` below is a diagnostic-only
secondary count (same label prefix before a disorder-group suffix isn't a
reliable signal across all CIFs, so this collapses on exact fractional
coordinate coincidence instead) logged for comparison, never used to decide
pass/fail.
"""

from __future__ import annotations

from .cif_parser import ParsedStructure
from .config import MAX_ATOMS_ASYMMETRIC_UNIT, MIN_ATOMS_ASYMMETRIC_UNIT


def count_asymmetric_unit_atoms(parsed: ParsedStructure) -> int:
    return parsed.n_atoms_asymmetric_unit


def passes_atom_filter(n_atoms: int) -> bool:
    return MIN_ATOMS_ASYMMETRIC_UNIT < n_atoms <= MAX_ATOMS_ASYMMETRIC_UNIT


def count_unique_disorder_collapsed(parsed: ParsedStructure, *, tol: float = 1e-4) -> int:
    """Diagnostic-only: how many sites remain after collapsing near-identical
    fractional coordinates (candidate disorder duplicates). Not used to
    enforce the filter -- see module docstring.
    """
    seen: set[tuple[float, float, float]] = set()
    for s in parsed.sites:
        key = (round(s.x / tol), round(s.y / tol), round(s.z / tol))
        seen.add(key)
    return len(seen)
