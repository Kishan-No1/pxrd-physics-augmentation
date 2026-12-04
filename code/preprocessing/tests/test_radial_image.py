from pathlib import Path

import numpy as np
from PIL import Image

from simpod import radial_image, xrd_simulate
from simpod.config import RADIAL_IMAGE_SIZE

FIXTURES = Path(__file__).parent / "fixtures"


def _pattern():
    return xrd_simulate.simulate_pattern(FIXTURES / "sample_valid.cif")


def test_generate_radial_image_shape_and_range():
    img = radial_image.generate_radial_image(_pattern())
    assert img.shape == (RADIAL_IMAGE_SIZE, RADIAL_IMAGE_SIZE)
    assert img.dtype == np.float32
    assert img.min() >= 0.0
    assert img.max() <= 1.0


def test_generate_radial_image_deterministic():
    pattern = _pattern()
    img1 = radial_image.generate_radial_image(pattern)
    img2 = radial_image.generate_radial_image(pattern)
    assert np.allclose(img1, img2)


def test_save_radial_image_writes_png_and_returns_ref(tmp_path):
    pattern = _pattern()
    ref = radial_image.save_radial_image("1577317", pattern, tmp_path)
    assert ref["shape"] == [RADIAL_IMAGE_SIZE, RADIAL_IMAGE_SIZE]
    assert "note" in ref
    saved_path = Path(ref["path"])
    assert saved_path.exists()
    assert saved_path.suffix == ".png"
    assert saved_path.parent.name == "1"  # sharded by first digit of cod_id
    loaded = np.array(Image.open(saved_path))
    assert loaded.shape == (RADIAL_IMAGE_SIZE, RADIAL_IMAGE_SIZE)
    assert loaded.dtype == np.uint8


def test_radial_image_is_center_symmetric():
    # Azimuthally uniform by construction -> rotating 90deg should match closely.
    img = radial_image.generate_radial_image(_pattern())
    rotated = np.rot90(img)
    assert np.allclose(img, rotated, atol=0.05)


def test_bins_outside_pattern_range_are_zero():
    # Bins below c or at/above c + downsample_points are never written, per
    # the released implementation (no fill/interpolation for those pixels).
    img = radial_image.generate_radial_image(_pattern())
    assert img[0, 0] == 0.0  # corner pixel maps to a radius bin far past the data
