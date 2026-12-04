from pathlib import Path

from simpod import cif_scan


def test_iter_cif_paths_finds_fixtures(tmp_path):
    (tmp_path / "1" / "50" / "14").mkdir(parents=True)
    f = tmp_path / "1" / "50" / "14" / "1501493.cif"
    f.write_text("data_1501493\n")
    (tmp_path / "2" / "00" / "01").mkdir(parents=True)
    g = tmp_path / "2" / "00" / "01" / "2000123.cif"
    g.write_text("data_2000123\n")

    found = sorted(cif_scan.iter_cif_paths(tmp_path))
    assert found == [f, g]


def test_iter_cif_paths_respects_prefix_filter(tmp_path):
    (tmp_path / "1" / "50" / "14").mkdir(parents=True)
    f = tmp_path / "1" / "50" / "14" / "1501493.cif"
    f.write_text("data_1501493\n")
    (tmp_path / "2" / "00" / "01").mkdir(parents=True)
    (tmp_path / "2" / "00" / "01" / "2000123.cif").write_text("data_2000123\n")

    found = list(cif_scan.iter_cif_paths(tmp_path, prefixes=["1"]))
    assert found == [f]


def test_cod_id_from_path_strips_leading_zeros():
    assert cif_scan.cod_id_from_path(Path("0001577317.cif")) == "1577317"
    assert cif_scan.cod_id_from_path(Path("1577317.cif")) == "1577317"
