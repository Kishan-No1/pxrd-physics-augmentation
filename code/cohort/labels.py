"""Space-group labels for the measured cohort (pre-registration §6.3 rule 3, §6.4).

A label is an International Tables number 1-230:
- from a Hermann-Mauguin symbol, through the conference paper's Dans_Diffraction conversion
  (`training/build_real_dataset.py::hm_to_it_number`, imported unchanged);
- from a CIF, through gemmi (only when no symbol is given);
- from an integer field that already holds an IT number (opXRD's `spacegroup`), if 1-230.

Symbol clean-up, fixed here before any data is downloaded: the paper's conversion strips
whitespace; we also drop "_" subscript marks (RRUFF writes P2_1/c, Dans writes P21/c) and a
trailing ":setting" suffix (Fd-3m:1, R-3m:H). Nothing else is rewritten.

Non-standard settings (P2_1/n, Pbnm, ...) are not in the paper's 230-entry table. Since Nov 12
§6.3 rule 3 maps them through gemmi's space-group table (mode "registered"). Mode
"standard_only" is the earlier wording, kept so the effect of the change can be counted.
"""

from __future__ import annotations

import functools
import re
import sys
from pathlib import Path

COD = Path(__file__).resolve().parents[1]
if str(COD) not in sys.path:
    sys.path.insert(0, str(COD))

MODES = ("registered", "standard_only")


@functools.lru_cache(maxsize=1)
def dans_table() -> dict[str, int]:
    from training.build_real_dataset import hm_to_it_number
    return hm_to_it_number()


def clean_symbol(symbol: str) -> str:
    s = symbol.strip().strip("'\"")
    s = s.split(":", 1)[0]
    s = s.replace("_", "")
    return "".join(s.split())


def sg_from_symbol(symbol: str | None, mode: str = "registered") -> tuple[int | None, str]:
    """(IT number or None, how). `how` names the route or the reason for failure."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not symbol or not symbol.strip():
        return None, "missing"
    key = clean_symbol(symbol)
    number = dans_table().get(key)
    if number is not None:
        return number, "dans"
    if mode == "registered":
        import gemmi
        g = gemmi.find_spacegroup_by_name(key)
        if g is not None:
            return int(g.number), "gemmi_setting"
    return None, "unmapped_symbol"


def sg_from_number(value) -> tuple[int | None, str]:
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return None, "unparseable_number"
    return (n, "it_number") if 1 <= n <= 230 else (None, "number_out_of_range")


def sg_from_cif(cif_text: str) -> tuple[int | None, str]:
    """IT number from a CIF through gemmi: the explicit IT-number tag if present, else the H-M symbol."""
    import gemmi
    try:
        block = gemmi.cif.read_string(cif_text).sole_block()
    except Exception as exc:  # gemmi raises RuntimeError / ValueError on bad CIFs
        return None, f"cif_unreadable: {exc.__class__.__name__}"
    for tag in ("_space_group_IT_number", "_symmetry_Int_Tables_number"):
        value = block.find_value(tag)
        if value not in (None, "?", "."):
            n, how = sg_from_number(gemmi.cif.as_string(value))
            if n is not None:
                return n, "cif_it_number"
    for tag in ("_space_group_name_H-M_alt", "_symmetry_space_group_name_H-M"):
        value = block.find_value(tag)
        if value not in (None, "?", "."):
            g = gemmi.find_spacegroup_by_name(gemmi.cif.as_string(value))
            if g is not None:
                return int(g.number), "cif_hm"
    return None, "cif_no_space_group"


STRUCTURE_SYMPREC = (0.01, 0.1)   # Å; fixed Nov 13 before any space-group value was read (§12)
STRUCTURE_ANGLE_TOL = 5.0         # degrees


def sg_from_structure(structure) -> tuple[int | None, str]:
    """IT number from a stated crystal structure (lattice + atom sites) when the file gives no
    space group (opXRD CNRS and HKUST). pymatgen's SpacegroupAnalyzer (spglib) must return the same
    number at both tolerances; otherwise the label is treated as ambiguous and the pattern excluded."""
    if structure is None:
        return None, "missing"
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        numbers = {SpacegroupAnalyzer(structure, symprec=s, angle_tolerance=STRUCTURE_ANGLE_TOL).get_space_group_number()
                   for s in STRUCTURE_SYMPREC}
    except Exception as exc:
        return None, f"structure_symmetry_failed: {exc.__class__.__name__}"
    if len(numbers) != 1:
        return None, "structure_tolerance_disagree"
    return sg_from_number(numbers.pop())[0], "structure_spglib"


def resolve(candidates: list[tuple[int | None, str]]) -> tuple[int | None, str]:
    """Combine label candidates for one pattern: all parsed values must agree (§6.3 rule 3)."""
    parsed = {n for n, _ in candidates if n is not None}
    if not parsed:
        reasons = ",".join(sorted({how for _, how in candidates})) or "missing"
        return None, f"no_label({reasons})"
    if len(parsed) > 1:
        return None, f"conflicting_labels({sorted(parsed)})"
    n = parsed.pop()
    how = "+".join(sorted({how for m, how in candidates if m == n}))
    return n, how


_FORMULA_MARKUP = re.compile(r"\^[^^]*\^")   # RRUFF charge marks such as Fe^2+^


def reduced_formula(text: str | None) -> str | None:
    """pymatgen reduced formula, or None when the formula has sites like (Mg,Fe) that pymatgen
    cannot parse (those patterns can only be matched as 'ambiguous', §6.6)."""
    if not text or not str(text).strip():
        return None
    s = _FORMULA_MARKUP.sub("", str(text)).replace("_", "").replace(" ", "")
    if "," in s or "□" in s:
        return None
    try:
        from pymatgen.core import Composition
        return Composition(s).reduced_formula
    except Exception:
        return None
