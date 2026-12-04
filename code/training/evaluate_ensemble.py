#!/usr/bin/env python3
"""Score the paper's ACTUAL Table 2 quantity: the two-fold model ensemble.

WHY THIS EXISTS
---------------
The paper's released evaluation code (Space_Group_Prediction/Test.py in
github.com/BCV-Uniandes/SIMPOD) loads BOTH fold checkpoints and scores their
averaged logits:

    output1 = model1(x); output2 = model2(x)
    final_output = (output1 + output2)/2

So every published Table 2 number is a two-model ensemble on the shared 25,000
test set. Our replication has been reporting the *mean of two independent
single-model scores*, which is a strictly weaker quantity and not what they
report. This script computes the correct one from checkpoints we already have,
with no training at all.

WHAT IT REPORTS
---------------
Per (backbone, pretrained) pair, in ONE pass over the test set:

    fold0 solo | fold1 solo | mean-of-solos (our old number) | ENSEMBLE (paper protocol)

Both models are run per batch and the three statistics are accumulated from the
same forward passes, so this costs two model-forwards per batch rather than
four.

HONEST CAVEAT, PRINTED WITH THE RESULTS
---------------------------------------
Our checkpoints were selected by best top-5 *on the test set*, whereas the paper
selects on the held-out other fold. The ensemble number below therefore inherits
our selection bias and is not yet a clean comparison -- it isolates the
reporting-protocol difference only. Fixing the selection protocol requires
retraining and is a separate step.

Usage:
    python3 training/evaluate_ensemble.py                    # every available pair
    python3 training/evaluate_ensemble.py --backbone swin --pretrained
    python3 training/evaluate_ensemble.py --input-size 521   # native, no resize
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from training.config import INPUT_SIZE, PATHS
from training.dataset import RadialImageDataset
from training.eval_utils import pick_device
from training.model import build_model

PAPER_TABLE2 = {
    ("alexnet", False): (40.03, 79.22), ("alexnet", True): (41.38, 80.40),
    ("resnet", False): (40.52, 79.35), ("resnet", True): (42.99, 80.98),
    ("densenet", False): (42.12, 80.51), ("densenet", True): (44.51, 81.68),
    ("swin", False): (41.50, 80.81), ("swin", True): (44.98, 82.69),
    ("swinv2", False): (42.11, 81.12), ("swinv2", True): (45.32, 82.79),
}


def checkpoint_path(backbone: str, pretrained: bool, fold: int, tag_prefix: str | None = None) -> Path:
    """Checkpoint names follow train.py: {backbone}_pretrained{bool}{_tag}_best.pt.

    The Table-2 cells were tagged `fold0`/`fold1`, but the cloud queue tags its
    cells `clean521_fold0`, `aug521_fold1`, and so on. Without --tag-prefix this
    silently found nothing and the ensemble column came back empty after the
    training had already been paid for.
    """
    tag = f"{tag_prefix}_fold{fold}" if tag_prefix else f"fold{fold}"
    return PATHS.checkpoint_dir / f"{backbone}_pretrained{pretrained}_{tag}_best.pt"


def load_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    """Returns the model and how its epoch was selected. The selection rule is
    read from the checkpoint rather than assumed: cells run before --val-fold
    existed were selected on the TEST set and are upward-biased, while cells run
    since are selected on the held-out fold. Printing one blanket caveat for
    both would put a false statement in our own results file."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["backbone"], pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("selected_on", "test")


@torch.no_grad()
def score_pair(m0, m1, loader, device, keep_predictions: bool = False) -> dict:
    """One pass over the test set accumulating solo0, solo1 and ensemble
    counts from the SAME forward passes.

    With ``keep_predictions`` the ensemble's per-sample top-5 is retained too,
    so a paired test across arms can be run without a second inference pass.
    The loader is ``shuffle=False``, so row i of the returned tensor is row i of
    the test dataframe.
    """
    acc = {k: [0, 0] for k in ("solo0", "solo1", "ens")}  # [top1, top5]
    total = 0
    kept: list[torch.Tensor] = []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        l0, l1 = m0(images), m1(images)
        for key, logits in (("solo0", l0), ("solo1", l1), ("ens", (l0 + l1) / 2)):
            _, pred5 = logits.topk(5, dim=1)
            correct = pred5.eq(labels.view(-1, 1))
            acc[key][0] += correct[:, 0].sum().item()
            acc[key][1] += correct.any(dim=1).sum().item()
            if key == "ens" and keep_predictions:
                kept.append(pred5.cpu())
        total += labels.size(0)
    out = {k: (100.0 * v[0] / total, 100.0 * v[1] / total) for k, v in acc.items()} | {"n": total}
    if keep_predictions:
        out["pred5"] = torch.cat(kept)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds-path", type=Path, default=PATHS.training_output / "folds.parquet")
    ap.add_argument("--backbone", default=None, help="default: every backbone with a fold0+fold1 pair")
    ap.add_argument("--pretrained", action="store_true", default=None)
    ap.add_argument("--tag-prefix", default=None,
                    help="Cell tag before the fold suffix, e.g. 'clean521' finds "
                         "swin_pretrainedTrue_clean521_fold{0,1}_best.pt. Omit for the "
                         "original Table-2 checkpoints tagged plain fold0/fold1.")
    ap.add_argument("--input-size", type=int, default=INPUT_SIZE,
                    help="521 = native, no resize (what the paper's dataloader feeds)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="cap test rows (verification runs)")
    ap.add_argument("--out", type=Path, default=PATHS.training_output / "results_ensemble.json")
    ap.add_argument("--out-predictions", type=Path, default=None,
                    help="Write the ENSEMBLE's per-sample top-5 on the synthetic test set here "
                         "(CSV joined to cod_id), for paired tests across arms.")
    a = ap.parse_args()

    device = pick_device()
    folds = pd.read_parquet(a.folds_path)
    test_df = folds[folds["split"] == "test"].reset_index(drop=True)
    if a.limit:
        test_df = test_df.head(a.limit).reset_index(drop=True)
    ds = RadialImageDataset(test_df, input_size=a.input_size)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                        pin_memory=(device.type == "cuda"),
                        **({"persistent_workers": True, "prefetch_factor": 4} if a.workers > 0 else {}))
    print(f"device={device}  test rows={len(test_df):,}  input_size={a.input_size}"
          f"{'  (native, NO resize)' if a.input_size == 521 else '  (resized)'}")

    combos = ([(a.backbone, bool(a.pretrained))] if a.backbone
              else [(b, p) for b in ("alexnet", "resnet", "densenet", "swin") for p in (True, False)])
    rows = []
    prediction_rows_written = False
    for bb, pre in combos:
        p0 = checkpoint_path(bb, pre, 0, a.tag_prefix)
        p1 = checkpoint_path(bb, pre, 1, a.tag_prefix)
        if not (p0.exists() and p1.exists()):
            print(f"  skip {bb} pretrained={pre}: missing fold checkpoint "
                  f"({p0.name if not p0.exists() else p1.name})")
            continue
        t0 = time.time()
        m0, sel0 = load_model(p0, device)
        m1, sel1 = load_model(p1, device)
        selection = sel0 if sel0 == sel1 else f"{sel0}+{sel1}"
        r = score_pair(m0, m1, loader, device, keep_predictions=a.out_predictions is not None)
        if a.out_predictions is not None:
            pred5 = r.pop("pred5")
            for i, col in enumerate(("pred1", "pred2", "pred3", "pred4", "pred5")):
                # stored as IT numbers (1..230), matching evaluate_real.py's CSV
                test_df[col] = pred5[:, i].numpy() + 1
            test_df["checkpoint"] = f"{bb}_pretrained{pre}_{a.tag_prefix or ''}_ENSEMBLE"
            test_df["correct_top1"] = (test_df["pred1"] == test_df["sg_number"]).astype(int)
            test_df["correct_top5"] = pred5.add(1).eq(
                torch.as_tensor(test_df["sg_number"].to_numpy()).view(-1, 1)).any(dim=1).numpy().astype(int)
            cols = ["checkpoint", "cod_id", "sg_number", "pred1", "pred2", "pred3", "pred4",
                    "pred5", "correct_top1", "correct_top5"]
            hdr = not a.out_predictions.exists() or not prediction_rows_written
            a.out_predictions.parent.mkdir(parents=True, exist_ok=True)
            test_df[cols].to_csv(a.out_predictions, mode="a" if not hdr else "w",
                                 header=hdr, index=False)
            prediction_rows_written = True
            print(f"     predictions -> {a.out_predictions}")
        paper1, paper5 = PAPER_TABLE2.get((bb, pre), (None, None))
        mean_solo5 = (r["solo0"][1] + r["solo1"][1]) / 2
        rows.append({"backbone": bb, "pretrained": pre, "n_test": r["n"],
                     "input_size": a.input_size,
                     "fold0_top1": r["solo0"][0], "fold0_top5": r["solo0"][1],
                     "fold1_top1": r["solo1"][0], "fold1_top5": r["solo1"][1],
                     "mean_of_solos_top5": mean_solo5,
                     "ensemble_top1": r["ens"][0], "ensemble_top5": r["ens"][1],
                     "ensemble_gain_top5": r["ens"][1] - mean_solo5,
                     "paper_top1": paper1, "paper_top5": paper5,
                     "folds_path": str(a.folds_path),
                     "selection": selection})
        print(f"  {bb:9s} pretrained={str(pre):5s}  solo {r['solo0'][1]:.2f}/{r['solo1'][1]:.2f}"
              f"  mean {mean_solo5:.2f}  ENSEMBLE {r['ens'][1]:.2f}"
              f"  (+{r['ens'][1]-mean_solo5:.2f})  [{time.time()-t0:.0f}s]")

    if not rows:
        raise SystemExit("no checkpoint pairs found")

    w = f"{'model':22s} {'mean-of-solos':>14} {'ENSEMBLE':>10} {'gain':>7} {'paper':>8} {'remaining gap':>14}"
    print("\n" + w + "\n" + "-" * len(w))
    for r in sorted(rows, key=lambda x: -x["ensemble_top5"]):
        label = f"{r['backbone']}{' (pretrained)' if r['pretrained'] else ''}"
        pg = f"{r['ensemble_top5'] - r['paper_top5']:+.2f}" if r["paper_top5"] else "   n/a"
        pp = f"{r['paper_top5']:.2f}%" if r["paper_top5"] else "  n/a"
        print(f"{label:22s} {r['mean_of_solos_top5']:13.2f}% {r['ensemble_top5']:9.2f}% "
              f"{r['ensemble_gain_top5']:+6.2f} {pp:>8} {pg:>14}")

    rules = {r["selection"] for r in rows}
    if rules - {"val_fold"}:
        print(f"\nCAVEAT: selection rule(s) in play: {sorted(rules)}. Any cell marked 'test' had its")
        print("epoch chosen by best top-5 ON THE TEST SET, which is upward-biased by ~2-8pp; the")
        print("paper selects on the held-out other fold. Such a cell isolates the reporting-")
        print("protocol difference (ensemble vs mean-of-solos) only, not a clean comparison.")
    else:
        print("\nSelection: best top-5 on the held-out other fold, matching the paper's protocol.")
        print(f"Scored on the {rows[0]['n_test']:,}-row test set of {Path(a.folds_path).name}.")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"protocol": "paper Test.py: logit-average of fold0 and fold1 models",
               "input_size": a.input_size, "rows": rows}, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
