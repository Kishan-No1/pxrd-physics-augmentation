#!/usr/bin/env python3
"""Build the fold table for the AUGMENTED training experiment.

THE ONE THING THIS FILE EXISTS TO GET RIGHT
-------------------------------------------
Training rows point at AUGMENTED images; the test split keeps pointing at the
CLEAN ones. Augmenting the test set too would answer the wrong question -- it
would measure "has the model learned to like augmented images", not "does
training on augmented data generalize better to data it has never seen". The
whole value of the experiment is that only ONE thing changes between the
baseline and this run, and that thing is the training distribution.

Everything else -- which cod_ids are in which fold, the group ids, the shared
25K test set -- is copied verbatim from folds.parquet, so the augmented run and
the clean baseline are scored on byte-identical evaluation data and their
numbers are directly comparable.

Rows whose augmented image was not generated (e.g. a pattern that failed
augmentation and fell back to clean) are dropped rather than silently mixed in,
so the training set is unambiguously "all augmented".

Run:
    python3 training/build_augmented_folds.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=Path, default=REPO / "training/output/folds.parquet")
    ap.add_argument("--augmented-radial", type=Path,
                    default=REPO / "preprocessing/output_augmented/radial")
    ap.add_argument("--output", type=Path,
                    default=REPO / "training/output/folds_augmented.parquet")
    ap.add_argument("--train-splits", nargs="+", default=["fold0", "fold1"])
    args = ap.parse_args()

    df = pd.read_parquet(args.folds)
    print(f"source folds: {df.split.value_counts().to_dict()}")

    is_train = df["split"].isin(args.train_splits)
    # Absolute, so the rewritten rows match the clean table's convention and the
    # invariant check below can compare against the root unambiguously.
    aug_root = args.augmented_radial.resolve()
    aug_path = df["cod_id"].map(lambda c: str(aug_root / c[0] / f"{c}.png"))
    exists = aug_path.map(lambda p: Path(p).exists())

    missing = int((is_train & ~exists).sum())
    if missing:
        print(f"WARNING: {missing:,} training rows have no augmented image -- dropping them "
              f"so the training set is unambiguously all-augmented")

    out = df.copy()
    out.loc[is_train, "png_path"] = aug_path[is_train]
    out = out[~(is_train & ~exists)].reset_index(drop=True)

    # Prove the invariant rather than trusting it. The check is against the
    # augmented root actually passed in, not a hardcoded "output_augmented"
    # substring: the leave-one-out ablation corpora live under names like
    # output_aug_ps_noise, and a substring check tuned to one naming convention
    # fails on every other one.
    root = str(aug_root)
    tr = out[out.split.isin(args.train_splits)]
    te = out[out.split == "test"]
    assert len(tr) > 0, f"no training rows survived -- is {args.augmented_radial} populated?"
    assert tr["png_path"].str.startswith(root).all(), "a training row is not augmented"
    assert not te["png_path"].str.startswith(root).any(), "a TEST row got augmented"
    assert set(te["cod_id"]) == set(df[df.split == "test"]["cod_id"]), "test set membership changed"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"\nwrote {args.output}")
    print(f"  train rows (AUGMENTED): {len(tr):,}")
    print(f"  test rows  (CLEAN):     {len(te):,}   <- identical to the baseline's test set")
    print(f"  sample train path: {tr['png_path'].iloc[0]}")
    print(f"  sample test  path: {te['png_path'].iloc[0]}")


if __name__ == "__main__":
    main()
