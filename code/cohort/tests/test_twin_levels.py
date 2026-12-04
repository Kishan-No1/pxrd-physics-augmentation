"""§6.6 twin-level decisions, on a hand-made fold index (no SIMPOD files needed)."""

from pymatgen.analysis.structure_matcher import StructureMatcher

import synth
import twin_levels as tl


class FakeIndex(dict):
    pass


def _decide(row, structure=None, index=None, cod_split=None, fold_structs=None):
    cache = dict(fold_structs or {})
    return tl.decide({"cod_id": "", "reduced_formula": "", "label": 225, "contributor": "RRUFF", **row},
                     structure, index or {}, cod_split or {}, None, cache, StructureMatcher())[0]


NACL_FOLD0 = {"NaCl": [{"cod_id": "1000001", "it_number": 225, "split": "fold0", "source_cif": "x"}]}
NACL_FOLD1 = {"NaCl": [{"cod_id": "1000002", "it_number": 225, "split": "fold1", "source_cif": "y"}]}


def test_cod_id_rows():
    assert _decide({"cod_id": "7"}, cod_split={"7": "fold0"}) == "train-twin"
    assert _decide({"cod_id": "7", "reduced_formula": "NaCl"}, cod_split={"7": "fold1"}) == "val-twin"


def test_structure_match_decides():
    s = synth.nacl()
    assert _decide({}, s, NACL_FOLD0, fold_structs={"1000001": synth.nacl()}) == "train-twin"
    assert _decide({}, s, NACL_FOLD1, fold_structs={"1000002": synth.nacl()}) == "val-twin"
    # same formula, different structure (CsCl-type NaCl): no match -> none, not ambiguous
    from pymatgen.core import Lattice, Structure
    other = Structure.from_spacegroup("Pm-3m", Lattice.cubic(3.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert _decide({}, s, {"NaCl": NACL_FOLD0["NaCl"]}, fold_structs={"1000001": other}) == "none"


def test_without_structure():
    assert _decide({"reduced_formula": "NaCl"}, index=NACL_FOLD0) == "ambiguous"
    assert _decide({"reduced_formula": "NaCl", "label": 221}, index=NACL_FOLD0) == "none"   # SG differs
    assert _decide({"reduced_formula": ""}) == "ambiguous"                                   # solid solution
    assert _decide({"reduced_formula": "KCl"}, index=NACL_FOLD0) == "none"


def test_cnrs_is_never_none():
    assert _decide({"reduced_formula": "KCl", "contributor": "CNRS"}) == "ambiguous"
    assert _decide({"contributor": "CNRS"}, synth.cscl(), {}) == "ambiguous"


def test_zero_charge_decoration_does_not_block_a_match():
    # Released opXRD structures carry explicit zero charges (Na0+); fold CIFs give plain elements.
    s = synth.nacl()
    s.add_oxidation_state_by_element({"Na": 0, "Cl": 0})
    assert "0+" in s[0].species_string
    assert _decide({}, s, NACL_FOLD0, fold_structs={"1000001": synth.nacl()}) == "train-twin"
