"""Stratified train/test split over space-group labels.

The space-group distribution is severely long-tailed (in the current subset,
SG 14 has ~6,700 examples while several groups have exactly 1). A naive random
split would put some classes only in the test set, where the model has never
seen them -- guaranteed wrong and not a meaningful measure of generalization.

Rules:
  * A class with >= MIN_EXAMPLES_FOR_TEST examples is split by TEST_FRACTION,
    stratified so both sides keep the class.
  * A class with a single example goes entirely to TRAIN, so every class that
    appears in TEST is one the model had a chance to learn.
The split is deterministic given the seed so baseline and augmented runs use
the exact same test structures (a fair before/after comparison).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from training.config import MIN_EXAMPLES_FOR_TEST, SEED, TEST_FRACTION


def stratified_split(
    df: pd.DataFrame,
    *,
    test_fraction: float = TEST_FRACTION,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []

    for _sg, group in df.groupby("sg_number"):
        idx = group.index.to_numpy()
        rng.shuffle(idx)
        if len(idx) < MIN_EXAMPLES_FOR_TEST:
            train_idx.extend(idx.tolist())
            continue
        n_test = max(1, int(round(len(idx) * test_fraction)))
        n_test = min(n_test, len(idx) - 1)  # always leave >=1 for train
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())

    train_df = df.loc[train_idx].reset_index(drop=True)
    test_df = df.loc[test_idx].reset_index(drop=True)
    return train_df, test_df
