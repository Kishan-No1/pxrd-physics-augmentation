#!/usr/bin/env python3
"""Write re-rooted COPIES of the fold and index tables for this checkout.

The tables in training/output/ store absolute image paths from the machines the
project was built on (``.../Desktop/Kishan/Echelon/cod/...`` and
``.../Ramesh/KP/Echelon/cod/...``). The project now lives at a different path,
so those paths no longer resolve. The originals are frozen with the conference
results and are never edited; this script writes corrected copies to
``training/output/rerooted/<same name>`` instead.

Only the ``png_path`` column changes. Row order, every other column and the
dtypes are asserted unchanged, and a sample of rewritten paths is checked on
disk so a table whose images are not on this machine is reported, not hidden.

Usage:
    python3 training/reroot_paths.py                 # all folds*/index* tables
    python3 training/reroot_paths.py --check 2000    # larger existence sample
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "training" / "output"
# Everything up to and including the old ".../cod/" that precedes the
# preprocessing tree. Lazy, so a path that happens to contain "cod/" twice keeps
# the later part intact.
OLD_PREFIX = re.compile(r"^.*?/cod/(?=preprocessing/)")


def reroot(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    out = df.copy()
    new = out["png_path"].str.replace(OLD_PREFIX, f"{root}/", regex=True)
    unmatched = ~out["png_path"].str.contains(OLD_PREFIX, regex=True)
    if unmatched.any():
        raise ValueError(f"{int(unmatched.sum())} png_path values do not match the old "
                         f"'.../cod/preprocessing/...' layout, e.g. {out.loc[unmatched, 'png_path'].iloc[0]}")
    out["png_path"] = new
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=int, default=500, help="rows per table checked on disk")
    ap.add_argument("--dest", type=Path, default=OUT / "rerooted")
    args = ap.parse_args()

    tables = sorted(p for p in OUT.glob("*.parquet")
                    if p.name.startswith(("folds", "index")))
    if not tables:
        sys.exit(f"no folds*/index* tables in {OUT}")
    args.dest.mkdir(parents=True, exist_ok=True)

    report = {}
    for src in tables:
        df = pd.read_parquet(src)
        if "png_path" not in df.columns:
            print(f"{src.name}: no png_path column, skipped")
            continue
        new = reroot(df, REPO)
        # Nothing but png_path may differ.
        other = [c for c in df.columns if c != "png_path"]
        assert list(new.columns) == list(df.columns)
        assert new[other].equals(df[other]), f"{src.name}: a non-path column changed"
        sample = new.sample(min(args.check, len(new)), random_state=0)["png_path"]
        present = int(sum(Path(p).exists() for p in sample))
        dst = args.dest / src.name
        new.to_parquet(dst, index=False)
        report[src.name] = {"rows": len(new), "sampled": len(sample), "present": present}
        flag = "" if present == len(sample) else "   <- images not all on this machine"
        print(f"{src.name}: {len(new):,} rows, {present}/{len(sample)} sampled images present{flag}")

    (args.dest / "REROOT_REPORT.json").write_text(json.dumps(
        {"root": str(REPO), "tables": report}, indent=2))
    print(f"\nwrote {len(report)} re-rooted copies to {args.dest} (originals untouched)")


if __name__ == "__main__":
    main()
