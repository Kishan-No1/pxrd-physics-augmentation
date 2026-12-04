"""Radial-image rasterization of the 1D powder pattern -- paper-exact.

Paper equations (1)-(3): build x = [-v, ..., v] (s = 2v+1 values), form the
matrix W where w_ab = floor(k*sqrt(a^2+b^2)) (rounded, per the released code),
and let I(h) = i[h] for h in [0, d) else 0. The image is Z = I(W - c). The
paper sets v=260, k=5, c=20, giving a 521x521 image, and first downsamples the
diffractogram from 10,824 points to a shorter vector before this step.

Confirmed against the released code, BCV-Uniandes/SIMPOD
(Data_Creation/Data_Utils.py, save_powder_image):
    intensities2 = torch.nn.functional.interpolate(intensities2, 1250).view(1250)
    x, y = np.meshgrid(range(-260, 261), range(-260, 261))
    z = np.round(((x**2 + y**2)**0.5) * 5)
    Z = np.zeros_like(z)
    for i in range(20, 20 + len(intensities2)):
        Z[z == i] = intensities2[i - 20]
    # saved as 8-bit PNG

torch.nn.functional.interpolate defaults to mode="nearest" when no mode is
given, so the downsample is nearest-neighbor, not linear -- reproduced below
with plain numpy index rounding (physics-equivalent, no torch dependency
needed for this one-line op). No blur/anti-aliasing is applied: the paper
itself notes the resulting images "could present artefacts along the
horizontal and vertical axes derived from the ... creation process", which is
exactly the aliasing signature of this discrete nearest-bin mapping -- so
reproducing it faithfully (not smoothing it away) is the point.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .config import RADIAL_C, RADIAL_DOWNSAMPLE_POINTS, RADIAL_IMAGE_SIZE, RADIAL_K, RADIAL_V
from .xrd_simulate import Pattern


def _nearest_downsample(intensity: np.ndarray, out_points: int) -> np.ndarray:
    """Nearest-neighbor resample, matching torch.nn.functional.interpolate's default mode."""
    src_len = intensity.shape[0]
    src_idx = np.floor(np.arange(out_points) * src_len / out_points).astype(int)
    src_idx = np.clip(src_idx, 0, src_len - 1)
    return intensity[src_idx]


def _radius_bin_grid(v: int, k: int, *, quarter: bool = False) -> np.ndarray:
    """``quarter=False`` (default): x = [-v, ..., v] -- full disc, (2v+1, 2v+1).

    ``quarter=True`` (Table 3 / "1/4 of Circles"): per the paper's own
    description, "We created these images by replacing x with
    x' = [0, 1, 2, ..., 2v-1, 2v]". Both axes non-negative means only one
    quadrant of the disc is populated -- literally a quarter of the same
    circle at the same radius scale, still a (2v+1, 2v+1) array (matching the
    paper's Table 3, which compares two *fixed-size* image variants, not a
    cropped/smaller one).
    """
    coords = np.arange(0, 2 * v + 1) if quarter else np.arange(-v, v + 1)
    xx, yy = np.meshgrid(coords, coords)
    return np.round(np.hypot(xx, yy) * k).astype(int)


def generate_radial_image(
    pattern: Pattern,
    *,
    v: int = RADIAL_V,
    k: int = RADIAL_K,
    c: int = RADIAL_C,
    downsample_points: int = RADIAL_DOWNSAMPLE_POINTS,
    quarter: bool = False,
) -> np.ndarray:
    """Reproject the 1D pattern onto a ``(2v+1, 2v+1)`` radial raster, per the paper's Eqs. (1)-(3).

    Returns a float array in [0, 1]; bins outside ``[c, c + downsample_points)``
    stay 0, matching the released implementation exactly (no interpolation
    fill, no smoothing). ``quarter=True`` reproduces Table 3's "1/4 of Circles"
    variant (see ``_radius_bin_grid``); default path is byte-identical to
    before this flag was added.
    """
    downsampled = _nearest_downsample(pattern.intensity, downsample_points)
    z = _radius_bin_grid(v, k, quarter=quarter)

    image = np.zeros_like(z, dtype=np.float64)
    bin_idx = z - c
    valid = (bin_idx >= 0) & (bin_idx < downsample_points)
    image[valid] = downsampled[bin_idx[valid]]

    return np.clip(image, 0.0, 1.0).astype(np.float32)


def save_radial_image(cod_id: str, pattern: Pattern, radial_dir: Path, *, quarter: bool = False) -> dict:
    """Generate and save the radial image as an 8-bit PNG; returns the JSON `radial_image` field."""
    image = generate_radial_image(pattern, quarter=quarter)
    prefix = cod_id[0]
    dest_dir = radial_dir / prefix
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{cod_id}.png"

    image_u8 = np.round(image * 255.0).astype(np.uint8)
    Image.fromarray(image_u8, mode="L").save(dest)

    variant = "quarter-circle (Table 3, x'=[0..2v])" if quarter else "complete-circle (Eqs. 1-3, x=[-v..v])"
    return {
        "path": str(dest),
        "shape": list(image.shape),
        "note": f"paper-exact reconstruction, {variant}, v=260 k=5 c=20; see BCV-Uniandes/SIMPOD Data_Utils.py",
    }
