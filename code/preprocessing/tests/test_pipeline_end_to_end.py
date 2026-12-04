import json
from pathlib import Path

from simpod import json_writer, pipeline, radial_image
from simpod.config import RADIAL_IMAGE_SIZE

FIXTURES = Path(__file__).parent / "fixtures"


def test_valid_cif_produces_json_record(tmp_path):
    result = pipeline.process_one(FIXTURES / "sample_valid.cif", tmp_path)
    assert result.status == "ok"
    assert result.output_path is not None
    assert result.output_path.exists()

    with open(result.output_path) as f:
        record = json.load(f)

    assert record["id"] == result.cod_id
    assert record["n_atoms_asymmetric_unit"] == result.n_atoms
    assert len(record["diffractogram"]["intensity"]) == 10824
    assert record["diffractogram"]["two_theta_deg"][0] == 5.0
    assert record["diffractogram"]["two_theta_deg"][-1] == 90.0
    assert 0.0 <= min(record["diffractogram"]["intensity"])
    assert max(record["diffractogram"]["intensity"]) <= 1.0 + 1e-9
    assert record["radial_image"] is None


def test_small_cif_skipped_by_atom_filter(tmp_path):
    result = pipeline.process_one(FIXTURES / "sample_small.cif", tmp_path)
    assert result.status == "skipped_atom_filter"
    assert result.output_path is None
    assert not any(tmp_path.rglob("*.json"))


def test_too_large_cif_skipped_by_atom_filter(tmp_path):
    result = pipeline.process_one(FIXTURES / "sample_too_large.cif", tmp_path)
    assert result.status == "skipped_atom_filter"
    assert result.output_path is None


def test_malformed_cif_skipped_by_parse_error(tmp_path):
    result = pipeline.process_one(FIXTURES / "sample_malformed.cif", tmp_path)
    assert result.status == "skipped_parse_error"
    assert result.reason
    assert result.output_path is None


def test_json_output_is_sharded_by_first_digit(tmp_path):
    result = pipeline.process_one(FIXTURES / "sample_valid.cif", tmp_path)
    expected = json_writer.json_path_for(tmp_path, result.cod_id)
    assert result.output_path == expected
    assert expected.parent.name == result.cod_id[0]


def test_pipeline_with_radial_image_wired_in(tmp_path):
    result = pipeline.process_one(
        FIXTURES / "sample_valid.cif",
        tmp_path / "json",
        radial_image_fn=radial_image.save_radial_image,
        radial_dir=tmp_path / "radial",
    )
    assert result.status == "ok"
    with open(result.output_path) as f:
        record = json.load(f)
    assert record["radial_image"] is not None
    assert Path(record["radial_image"]["path"]).exists()
    assert record["radial_image"]["shape"] == [RADIAL_IMAGE_SIZE, RADIAL_IMAGE_SIZE]


def test_pipeline_deterministic_output(tmp_path):
    r1 = pipeline.process_one(FIXTURES / "sample_valid.cif", tmp_path / "a")
    r2 = pipeline.process_one(FIXTURES / "sample_valid.cif", tmp_path / "b")
    with open(r1.output_path) as f:
        rec1 = json.load(f)
    with open(r2.output_path) as f:
        rec2 = json.load(f)
    # provenance.generated_at legitimately differs run to run; compare everything else.
    del rec1["provenance"]["generated_at"]
    del rec2["provenance"]["generated_at"]
    assert rec1 == rec2
