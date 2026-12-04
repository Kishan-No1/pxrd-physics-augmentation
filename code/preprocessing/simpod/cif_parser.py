"""Structural extraction from CIF files, gemmi primary (matches the paper's
tool choice), with an optional pymatgen backend used only for cross-checking
during verification (see scripts/verify_output.py), never as the bulk path.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import gemmi


@dataclass(frozen=True)
class Site:
    label: str
    element: str
    x: float
    y: float
    z: float
    occupancy: float


@dataclass(frozen=True)
class ParsedStructure:
    cod_id: str
    source_path: Path
    space_group_hm: str | None
    space_group_number: int | None
    cell_a: float
    cell_b: float
    cell_c: float
    cell_alpha: float
    cell_beta: float
    cell_gamma: float
    sites: list[Site]
    chemical_formula_sum: str | None
    block_name: str

    @property
    def n_atoms_asymmetric_unit(self) -> int:
        return len(self.sites)

    @property
    def atom_types(self) -> list[str]:
        seen: list[str] = []
        for s in self.sites:
            if s.element not in seen:
                seen.append(s.element)
        return seen

    @property
    def atomic_content(self) -> dict[str, int]:
        return dict(Counter(s.element for s in self.sites))


@dataclass(frozen=True)
class ParseError:
    cod_id: str
    source_path: Path
    reason: str


def _resolve_space_group_number(hm_symbol: str | None) -> int | None:
    if not hm_symbol:
        return None
    try:
        sg = gemmi.SpaceGroup(hm_symbol)
    except (ValueError, RuntimeError):
        return None
    return sg.number if sg else None


def parse_cif(path: Path, *, cod_id: str | None = None) -> ParsedStructure | ParseError:
    """Parse one CIF file with gemmi. Never raises; failures come back typed."""
    resolved_id = cod_id or path.stem.lstrip("0") or "0"
    try:
        doc = gemmi.cif.read(str(path))
        block = doc.sole_block()
        st = gemmi.make_small_structure_from_block(block)
    except Exception as exc:  # gemmi raises plain ValueError/RuntimeError on malformed CIFs
        return ParseError(cod_id=resolved_id, source_path=path, reason=f"{type(exc).__name__}: {exc}")

    # block.name vs resolved_id mismatches are not a hard failure (some
    # historical COD entries have mismatched block names); both are carried
    # in the returned record (cod_id, block_name) so the caller can log a
    # warning on mismatch without this module owning logging concerns.
    try:
        cell = st.cell
        sites = [
            Site(
                label=s.label,
                element=s.element.name,
                x=s.fract.x,
                y=s.fract.y,
                z=s.fract.z,
                occupancy=s.occ,
            )
            for s in st.sites
        ]
    except Exception as exc:
        return ParseError(cod_id=resolved_id, source_path=path, reason=f"site extraction failed: {type(exc).__name__}: {exc}")

    if not sites:
        return ParseError(cod_id=resolved_id, source_path=path, reason="no _atom_site rows found")

    formula_raw = block.find_value("_chemical_formula_sum")
    formula = gemmi.cif.as_string(formula_raw) if formula_raw else None

    hm_symbol = st.spacegroup_hm or None

    return ParsedStructure(
        cod_id=resolved_id,
        source_path=path,
        space_group_hm=hm_symbol,
        space_group_number=_resolve_space_group_number(hm_symbol),
        cell_a=cell.a,
        cell_b=cell.b,
        cell_c=cell.c,
        cell_alpha=cell.alpha,
        cell_beta=cell.beta,
        cell_gamma=cell.gamma,
        sites=sites,
        chemical_formula_sum=formula,
        block_name=block.name,
    )
