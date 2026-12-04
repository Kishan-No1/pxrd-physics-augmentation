"""PyTorch dataset over SIMPOD radial images for space-group classification.

Reads the compact index (see build_index.py), loads each 521x521 grayscale
radial PNG, resizes it to the backbone's expected input, and replicates the
single channel to 3 so ImageNet-pretrained backbones work unchanged.

Label convention: space-group IT numbers are 1..230; the model's class ids are
0..229 (id = it_number - 1). This keeps the mapping trivial and reversible, and
the full 230-wide head stays paper-comparable even on a subset that only shows
~222 groups.

NOTE ON AUGMENTATION: for the clean baseline, `augment=None`. The physics-
informed augmentation from the project plan (background, peak broadening, 2theta
shift, intensity noise, preferred orientation) belongs *upstream* on the 1D
pattern, not here as pixel jitter -- so this dataset deliberately does no
random image augmentation, keeping the baseline honest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from training.config import INPUT_SIZE


class RadialImageDataset(Dataset):
    def __init__(self, index_df, *, input_size: int = INPUT_SIZE, radial_root_override: Path | None = None):
        """``radial_root_override`` swaps the ``.../radial/<prefix>/<id>.png``
        directory component for an alternate tree (e.g. ``radial_quarter``,
        Table 3's "1/4 of Circles" variant) without needing a separate index --
        the index's ``sg_number``/``cod_id`` columns are identical either way,
        only the image source differs. Paths are rewritten at construction
        time, not per-``__getitem__``, so this costs nothing in the hot path.
        """
        paths = index_df["png_path"].to_numpy()
        if radial_root_override is not None:
            paths = np.array([
                str(radial_root_override / Path(p).parent.name / Path(p).name) for p in paths
            ])
        self._paths = paths
        # class id = IT number - 1  (1..230 -> 0..229)
        self._labels = (index_df["sg_number"].to_numpy() - 1).astype(np.int64)
        self._input_size = input_size

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, i: int):
        img = Image.open(self._paths[i]).convert("L")  # grayscale
        if img.size != (self._input_size, self._input_size):
            img = img.resize((self._input_size, self._input_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # [0,1]
        tensor = torch.from_numpy(arr).unsqueeze(0).repeat(3, 1, 1)  # (3,H,W)
        return tensor, int(self._labels[i])
