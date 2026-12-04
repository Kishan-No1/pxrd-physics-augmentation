"""§6.3 rule 3 label conversion."""

import gemmi
import pytest

import labels as lb


def test_the_paper_table_and_gemmi_agree_on_all_230_standard_symbols():
    table = lb.dans_table()
    assert sorted(table.values()) == list(range(1, 231))
    for symbol, number in table.items():
        g = gemmi.find_spacegroup_by_name(symbol)
        assert g is not None and g.number == number, symbol


@pytest.mark.parametrize("symbol,number", [
    ("P2_1/c", 14), ("P 21/c", 14), ("Fd-3m:1", 227), ("R-3m:H", 166), ("P6_3/mmc", 194),
    ("  Pnma ", 62), ("P3_221", 154), ("I4_1/amd", 141),
])
def test_registered_mode_maps_standard_symbols(symbol, number):
    assert lb.sg_from_symbol(symbol, "registered") == (number, "dans")


@pytest.mark.parametrize("symbol,number", [("P2_1/n", 14), ("Pbnm", 62), ("P 1 21/n 1", 14), ("A2/a", 15)])
def test_non_standard_settings_map_through_gemmi(symbol, number):
    assert lb.sg_from_symbol(symbol, "registered") == (number, "gemmi_setting")
    assert lb.sg_from_symbol(symbol, "standard_only") == (None, "unmapped_symbol")


def test_garbage_symbols_stay_unmapped():
    for junk in ("unknown", "n/a", "Q99", "--"):
        assert lb.sg_from_symbol(junk, "registered")[0] is None


def test_missing_and_numbers():
    assert lb.sg_from_symbol(None) == (None, "missing")
    assert lb.sg_from_symbol("  ") == (None, "missing")
    assert lb.sg_from_number("225") == (225, "it_number")
    assert lb.sg_from_number(0)[0] is None and lb.sg_from_number(231)[0] is None
    assert lb.sg_from_number("x")[0] is None


def test_cif_routes():
    cif = "data_t\n_space_group_IT_number 62\n_cell_length_a 5\n"
    assert lb.sg_from_cif(cif) == (62, "cif_it_number")
    cif = "data_t\n_symmetry_space_group_name_H-M 'P 21/n'\n"
    assert lb.sg_from_cif(cif) == (14, "cif_hm")
    assert lb.sg_from_cif("data_t\n_cell_length_a 5\n") == (None, "cif_no_space_group")
    assert lb.sg_from_cif("not a cif")[0] is None


def test_resolve_requires_agreement():
    assert lb.resolve([(14, "dans"), (14, "it_number")]) == (14, "dans+it_number")
    n, how = lb.resolve([(14, "dans"), (15, "it_number")])
    assert n is None and how.startswith("conflicting_labels")
    n, how = lb.resolve([(None, "unmapped_symbol")])
    assert n is None and "unmapped_symbol" in how
    assert lb.resolve([])[0] is None


@pytest.mark.parametrize("text,reduced", [
    ("NaAlSi_3_O_8", "NaAlSi3O8"), ("Fe^2+^Fe^3+^_2_O_4", "Fe3O4"), ("SiO_2_", "SiO2"),
    ("Na2 Cl2", "NaCl"), ("(Mg,Fe)_2_SiO_4_", None), ("", None), (None, None),
])
def test_reduced_formula(text, reduced):
    assert lb.reduced_formula(text) == reduced
