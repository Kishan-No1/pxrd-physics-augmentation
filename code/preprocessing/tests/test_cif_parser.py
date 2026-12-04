from pathlib import Path

from simpod import cif_parser

FIXTURES = Path(__file__).parent / "fixtures"


def test_parses_valid_cif():
    result = cif_parser.parse_cif(FIXTURES / "sample_valid.cif")
    assert isinstance(result, cif_parser.ParsedStructure)
    assert result.n_atoms_asymmetric_unit > 0
    assert result.cell_a > 0
    assert result.space_group_hm


def test_extracts_atom_types_and_content():
    result = cif_parser.parse_cif(FIXTURES / "sample_valid.cif")
    assert isinstance(result, cif_parser.ParsedStructure)
    assert set(result.atom_types) == set(result.atomic_content)
    assert sum(result.atomic_content.values()) == result.n_atoms_asymmetric_unit


def test_malformed_cif_returns_parse_error_not_exception():
    result = cif_parser.parse_cif(FIXTURES / "sample_malformed.cif")
    assert isinstance(result, cif_parser.ParseError)
    assert result.reason


def test_cod_id_defaults_to_filename_stem():
    result = cif_parser.parse_cif(FIXTURES / "sample_valid.cif")
    assert isinstance(result, cif_parser.ParsedStructure)
    assert result.cod_id == "sample_valid"
