"""PyTorch dataset over the cached 1D diffractograms (see cache_patterns.py).

Reads rows straight out of the float16 memmap, so a sample costs a ~21 KB
slice rather than a ~9 ms JSON parse. Same label convention as dataset.py:
IT number 1..230 -> class id 0..229.

TWO THINGS THIS FILE GETS RIGHT ON PURPOSE
------------------------------------------
1. ALIGNMENT IS ASSERTED, NOT ASSUMED. The memmap's row order is whatever
   cache_patterns.py was given; the sidecar `.order.parquet` records it. On
   construction we map the dataframe's cod_ids to memmap rows via that sidecar
   and cross-check the space-group labels row for row. A silent misalignment
   would train on shuffled labels and yield a plausible-looking but
   meaningless model -- precisely the "accuracy looks fine, is actually the
   prior" failure that already cost this project a day.

2. THE MEMMAP IS OPENED LAZILY, PER PROCESS. macOS DataLoader workers use the
   spawn start method, which pickles the Dataset into each worker. A numpy
   memmap held as an attribute gets pickled as a full in-memory copy -- with
   12 workers that is 12 x 2.7 GB and the machine falls over. Holding only the
   PATH and opening on first __getitem__ means each worker gets its own
   memmap handle, and the OS page cache shares the underlying pages for free.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class Diffractogram1DDataset(Dataset):
    def __init__(self, index_df: pd.DataFrame, cache_path: Path):
        self._cache_path = Path(cache_path)
        self._mm: np.ndarray | None = None  # opened lazily, per worker process

        order = pd.read_parquet(self._cache_path.with_suffix(".order.parquet"))
        pos = pd.Series(np.arange(len(order)), index=order["cod_id"].to_numpy())

        missing = ~index_df["cod_id"].isin(pos.index)
        if missing.any():
            raise ValueError(
                f"{int(missing.sum())} cod_ids in the dataframe are not in the pattern cache "
                f"{self._cache_path} -- rebuild the cache from the same folds parquet"
            )
        self._rows = pos.loc[index_df["cod_id"].to_numpy()].to_numpy()

        cached_sg = order["sg_number"].to_numpy()[self._rows]
        if not np.array_equal(cached_sg, index_df["sg_number"].to_numpy()):
            raise ValueError("space-group labels in dataframe disagree with the cache sidecar")

        self._labels = (index_df["sg_number"].to_numpy() - 1).astype(np.int64)

        # 3. NO UNWRITTEN ROWS. A compact augmented cache marks a row it has not
        #    written yet with NaN in column 0 (generate_augmented_radial_images.py).
        #    Training on such a row would turn the loss into NaN mid-run; refusing
        #    here costs one strided read and fails before any GPU time is spent.
        #    The handle is local and dropped, so pickling stays lazy (point 2).
        mm = np.load(self._cache_path, mmap_mode="r")
        unwritten = np.isnan(np.asarray(mm[np.sort(self._rows), 0], dtype=np.float32))
        del mm
        if unwritten.any():
            raise ValueError(f"{int(unwritten.sum())} selected rows of {self._cache_path} are "
                             f"unwritten (NaN marker) -- the cache was not fully generated")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, i: int):
        if self._mm is None:
            self._mm = np.load(self._cache_path, mmap_mode="r")
        x = torch.from_numpy(np.asarray(self._mm[self._rows[i]], dtype=np.float32))
        return x.unsqueeze(0), int(self._labels[i])  # (1, L)
