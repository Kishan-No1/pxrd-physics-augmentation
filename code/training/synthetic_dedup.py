#!/usr/bin/env python3
"""§9.3 synthetic test accuracy on the full test set and on the deduplicated subset. Written 2026-11-16
(D-39). Synthetic data only; no measured pattern is read.

    .venv/bin/python training/synthetic_dedup.py --out docs/journal_extension/results/synthetic_dedup.json
        [--check-full psclean521_fold0 cnn1d_clean_fold0_s0] [--limit-models N]

The 312 duplicate test rows are the test rows whose structure_key or pattern_key also occurs in fold 0
or fold 1 (310 by structure, 180 by pattern). Training logged only the aggregate test accuracy, so each
checkpoint re-scores the 312 rows here (fp32, the Stage 3 device), and

    deduplicated accuracy = (correct on the full test set, from the run's result file - correct on the 312) / 24,184.

`--check-full TAG ...` re-scores the full test set for those models and reports the difference from the
result file, which checks that this device reproduces training's evaluation.

Result files: new runs in training/output (after the merge) or the pod pull folders; the frozen
conference runs in cod/training/output (read only). `_bestalt` models use the result file's
`alt_selection` block.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.dataset import RadialImageDataset  # noqa: E402
from training.dataset_1d import Diffractogram1DDataset  # noqa: E402
from training.eval_utils import pick_device, predict_models  # noqa: E402
from training.score_cohort import load_model  # noqa: E402

FOLDS = ROOT / "training/output/folds_papersplit.parquet"
RADIAL = ROOT / "preprocessing/output/radial"
CACHE = ROOT / "training/output/patterns_f16_papersplit.npy"
CKPT = ROOT / "training/output/checkpoints"
RESULT_DIRS = [ROOT / "training/output", *sorted((ROOT / "training/output/journal_pull").glob("P*")),
               ROOT.parent / "cod/training/output"]


def duplicate_rows(folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = folds[folds["split"] != "test"], folds[folds["split"] == "test"].reset_index(drop=True)
    dup = te["structure_key"].isin(set(tr["structure_key"])) | te["pattern_key"].isin(set(tr["pattern_key"]))
    return te, te[dup].reset_index(drop=True)


def result_for(tag: str) -> dict | None:
    base = tag[: -len("_bestalt")] if tag.endswith("_bestalt") else tag
    for d in RESULT_DIRS:
        p = d / f"result_{base}.json"
        if p.exists():
            r = json.loads(p.read_text())
            r = r["alt_selection"] if tag.endswith("_bestalt") else r
            return {"top1": r["top1"], "top5": r["top5"], "file": str(p.relative_to(ROOT.parent))}
    return None


def correct(model, modality, input_size, rows: pd.DataFrame, device) -> tuple[int, int]:
    ds = (Diffractogram1DDataset(rows, CACHE) if modality == "1d"
          else RadialImageDataset(rows, input_size=input_size, radial_root_override=RADIAL))
    pred5, labels = predict_models([model], DataLoader(ds, batch_size=32, shuffle=False, num_workers=0), device)
    top1 = int((pred5[:, 0] == labels).sum())
    top5 = int((pred5 == labels[:, None]).any(1).sum())
    return top1, top5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", type=Path, default=ROOT / "training/prereg_models.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-full", nargs="*", default=[])
    ap.add_argument("--limit-models", type=int)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = torch.device(a.device) if a.device else pick_device()
    folds = pd.read_parquet(FOLDS)
    test, dup = duplicate_rows(folds)
    n, nd = len(test), len(dup)
    torch.set_grad_enabled(False)
    out = {"n_test": n, "n_duplicate": nd, "n_dedup": n - nd, "device": str(device), "models": {}}
    roles = list(csv.DictReader(open(a.models)))[: a.limit_models]
    for m in roles:
        tag = m["tag"]
        suffix = ".pt" if tag.endswith("_bestalt") else "_best.pt"
        hits = [h for h in CKPT.glob(f"*_{tag}{suffix}") if "_attempt" not in h.name]
        res = result_for(tag)
        if len(hits) != 1 or res is None:
            out["models"][tag] = {"missing": {"checkpoint": len(hits), "result_file": res is not None}}
            continue
        model, modality, size = load_model(hits[0], device)
        d1, d5 = correct(model, modality, size, dup, device)
        full1, full5 = round(res["top1"] * n / 100), round(res["top5"] * n / 100)
        row = {"full_top1": res["top1"], "full_top5": res["top5"], "dup_correct_top1": d1, "dup_correct_top5": d5,
               "dedup_top1": 100 * (full1 - d1) / (n - nd), "dedup_top5": 100 * (full5 - d5) / (n - nd),
               "dup_top5": 100 * d5 / nd, "result_file": res["file"]}
        if tag in a.check_full:
            f1, f5 = correct(model, modality, size, test, device)
            row["check_full_here_top5"] = 100 * f5 / n
            row["check_full_diff_pp"] = 100 * f5 / n - res["top5"]
        out["models"][tag] = row
        print(f"{tag}: full {res['top5']:.2f} -> dedup {row['dedup_top5']:.2f} (duplicates {row['dup_top5']:.1f})"
              + (f"; full re-scored here {row['check_full_here_top5']:.2f} ({row['check_full_diff_pp']:+.3f} pp)"
                 if "check_full_diff_pp" in row else ""), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
