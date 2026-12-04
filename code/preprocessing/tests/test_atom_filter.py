from pathlib import Path

from simpod import atom_filter, cif_parser

FIXTURES = Path(__file__).parent / "fixtures"


def _parse(name: str) -> cif_parser.ParsedStructure:
    result = cif_parser.parse_cif(FIXTURES / name)
    assert isinstance(result, cif_parser.ParsedStructure)
    return result


def test_small_structure_fails_filter():
    parsed = _parse("sample_small.cif")
    n = atom_filter.count_asymmetric_unit_atoms(parsed)
    assert n <= 4
    assert not atom_filter.passes_atom_filter(n)


def test_valid_structure_passes_filter():
    parsed = _parse("sample_valid.cif")
    n = atom_filter.count_asymmetric_unit_atoms(parsed)
    assert 4 < n <= 256
    assert atom_filter.passes_atom_filter(n)


def test_too_large_structure_fails_filter():
    parsed = _parse("sample_too_large.cif")
    n = atom_filter.count_asymmetric_unit_atoms(parsed)
    assert n > 256
    assert not atom_filter.passes_atom_filter(n)


def test_boundary_values():
    assert not atom_filter.passes_atom_filter(4)
    assert atom_filter.passes_atom_filter(5)
    assert atom_filter.passes_atom_filter(256)
    assert not atom_filter.passes_atom_filter(257)
