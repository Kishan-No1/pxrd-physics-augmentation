#!/usr/bin/env python3
"""Train the baseline space-group classifier on clean SIMPOD radial images.

Reports top-1 and top-5 accuracy (the paper's two metrics). Uses Apple MPS if
available, else CUDA, else CPU. Saves the best-by-top5 checkpoint.

Typical use:
    python3 training/build_index.py          # once, builds the index
    python3 training/train.py --smoke        # 1 quick epoch on a subset, sanity check
    python3 training/train.py                 # full baseline run (Swin, pretrained)
    python3 training/train.py --backbone swinv2 --no-pretrained

This is the CLEAN baseline (project plan step 1). After confirming it behaves
sensibly, the augmented run reuses the SAME split (deterministic seed) so the
before/after comparison is fair.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.config import (
    BATCH_SIZE,
    DEFAULT_BACKBONE,
    EARLY_STOP_MIN_DELTA,
    EARLY_STOP_MIN_EPOCHS,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    INPUT_SIZE,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    NUM_WORKERS,
    PATHS,
    PRETRAINED,
    SEED,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from training.dataset import RadialImageDataset
from training.eval_utils import evaluate, pick_device
from training.model import BACKBONES, build_model
from training.dataset_1d import Diffractogram1DDataset
from training.model_1d import build_model_1d
from training.split import stratified_split


# Fixed, deliberately NOT --seed: every run in a study must validate on the same
# rows or a seed-replicate spread conflates model variance with sampling variance.
VAL_SUBSAMPLE_SEED = 20260909


def _post_warmup(history: list[dict], warmup: int) -> list[float]:
    return [h["top5"] for h in history if h["epoch"] > warmup]


def _tail_mean(history: list[dict], warmup: int) -> float | None:
    v = _post_warmup(history, warmup)
    return round(sum(v) / len(v), 3) if v else None


def _tail_sd(history: list[dict], warmup: int) -> float | None:
    v = _post_warmup(history, warmup)
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return round((sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)  # noqa: E501
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=list(BACKBONES))
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=PRETRAINED)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--amp", action="store_true",
                    help="bfloat16 autocast on CUDA. Roughly halves step time on A100/H100 at "
                         "521px. bf16 has the same exponent range as fp32 so no gradient scaler "
                         "is needed and it does not underflow the way fp16 does. Ignored on MPS "
                         "and CPU. NOTE: this changes numerics slightly, so a run with --amp is "
                         "not bit-comparable to one without -- keep a whole table consistent.")
    ap.add_argument("--val-fold", action="store_true",
                    help="Select the best epoch on the OTHER fold (validation), the way the paper's "
                         "Train.py does, instead of on the shared test set. Selecting on test -- our "
                         "long-standing behaviour -- is upward-biased: test top-5 swings ~4pp per "
                         "epoch while the binomial noise at n=25,000 is only ~0.6pp, so the max over "
                         "~20 epochs sits well above a typical epoch. Test metrics are still logged "
                         "each epoch for the record; they just no longer drive selection. Costs one "
                         "extra 50,000-row evaluation per epoch.")
    ap.add_argument("--paper-preset", action="store_true",
                    help="Set every optimizer-level knob to the values in the paper's released "
                         "Train.py: Adam (not AdamW), lr 1e-5, batch 32, ReduceLROnPlateau(0.9, "
                         "patience 2) stepped on TRAIN loss, no weight decay, no label smoothing, "
                         "no warmup, 25 epochs. Individual flags below still win if passed "
                         "explicitly, which is what the bisect phase uses.")
    ap.add_argument("--optimizer", choices=("adamw", "adam"), default="adamw")
    ap.add_argument("--scheduler", choices=("cosine", "plateau"), default="cosine")
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTHING)
    ap.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS)
    ap.add_argument("--input-size", type=int, default=INPUT_SIZE,
                    help="Square input edge fed to the model. The radial PNGs are 521x521 on disk "
                         "and the paper's dataloader (Load_data.py: ToTensor + gray2rgb) applies NO "
                         "resize, so --input-size 521 is the paper-faithful setting and skips "
                         "resampling entirely. Our long-standing default of 224 downsamples.")
    ap.add_argument("--index-path", type=Path, default=PATHS.index_path,
                    help="Which index parquet to train on (clean vs. augmented). "
                         "Split logic/seed is identical either way, so pointing this at "
                         "index_augmented.parquet reproduces the exact same train/test "
                         "cod_id membership as the clean run, for a fair comparison.")
    ap.add_argument("--tag", default=None,
                    help="Suffix for the checkpoint filename, to avoid overwriting another run's "
                         "checkpoint (e.g. --tag augmented -> swin_pretrainedTrue_augmented_best.pt)")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 2000 train / 500 test, 1 epoch, to verify the pipeline end to end")
    ap.add_argument("--result-json", type=Path, default=None,
                    help="Write this run's final metrics as JSON here. Used by run_benchmark.py to "
                         "collect a sweep cell's result without parsing stdout.")
    ap.add_argument("--folds-path", type=Path, default=None,
                    help="Use the paper's persisted 2-fold protocol (training/output/folds.parquet) "
                         "instead of re-splitting the index. Membership is read from the 'split' "
                         "column, so every model in the sweep sees byte-identical partitions and "
                         "no duplicate group straddles train/test.")
    ap.add_argument("--fold", type=int, default=0, choices=(0, 1),
                    help="Which training fold to use when --folds-path is given (test set is shared).")
    ap.add_argument("--radial-variant", choices=("complete", "quarter"), default="complete",
                    help="Table 3: 'quarter' reads from preprocessing/output/radial_quarter/ "
                         "instead of the default complete-circle radial/ tree. Requires "
                         "scripts/generate_quarter_circle_images.py to have been run for the "
                         "structures in use.")
    ap.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE,
                    help="Stop after this many consecutive epochs with no meaningful top-5 gain "
                         "(0 disables early stopping and always runs to --epochs).")
    ap.add_argument("--min-epochs", type=int, default=EARLY_STOP_MIN_EPOCHS,
                    help="Never early-stop before this epoch (protects slow-warmup runs).")
    ap.add_argument("--modality", choices=("image", "1d"), default="image",
                    help="'image': the paper's radial-image path (default). '1d': the EXTENSION -- a "
                         "1D CNN over the raw 10,824-point diffractogram read from the pattern cache. "
                         "Sees ~100%% of diffraction peaks vs 26%% at 224px; see model_1d.py.")
    ap.add_argument("--pattern-cache", type=Path, default=PATHS.training_output / "patterns_f16.npy",
                    help="float16 memmap written by cache_patterns.py (only used with --modality 1d).")
    ap.add_argument("--eval-pattern-cache", type=Path, default=None,
                    help="1D only: the memmap the VALIDATION and TEST rows are read from. Defaults "
                         "to --pattern-cache. When training on an augmented cache, point this at "
                         "the CLEAN cache so epoch selection runs on clean fold-1 rows and the "
                         "synthetic test stays clean (pre-registration section 5.2(C)). Without "
                         "--val-fold the 1D path selects on the test set, as the conference-era "
                         "1D runs did.")
    ap.add_argument("--checkpoint-dir", type=Path, default=PATHS.checkpoint_dir,
                    help="Where checkpoints are written. Defaults to training/output/checkpoints; "
                         "smoke and dry runs point it elsewhere so the frozen directory is untouched.")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="Seeds torch, numpy, python-random AND the DataLoader's shuffle "
                         "generator and workers. Required for seed replicates: without it every "
                         "run shares one seed and repeated runs cannot estimate variance.")
    ap.add_argument("--val-folds-path", type=Path, default=None,
                    help="Fold table the --val-fold validation rows come from. Defaults to "
                         "--folds-path. Point it elsewhere to validate on a DIFFERENT rendering "
                         "of the same held-out structures -- e.g. train on a leave-one-out "
                         "augmentation corpus while every ablation arm is scored on one shared "
                         "fully-augmented validation set, so an arm trained without noise is not "
                         "also validated without noise.")
    ap.add_argument("--val-limit", type=int, default=0,
                    help="Score epoch selection on a fixed random subsample of this many "
                         "validation rows (0 = the whole fold). Selection only needs to RANK "
                         "epochs, and epoch-to-epoch top-5 swings are ~4pp while the binomial "
                         "SE at n=10,000 is ~0.4pp -- a 10x margin. Evaluating both validation "
                         "sets in full costs +57%% per epoch at 521px, which is real money on a "
                         "rented card. The subsample is drawn with a FIXED seed independent of "
                         "--seed, so every run in a study validates on identical rows.")
    ap.add_argument("--val2-folds-path", type=Path, default=None,
                    help="Optional SECOND validation set, logged every epoch and given its own "
                         "'_bestalt' checkpoint, but never used for selection or early stopping. "
                         "Lets one run report both selection rules (e.g. clean-validation for the "
                         "paper's protocol and augmented-validation for robustness) without "
                         "paying for a second run.")
    args = ap.parse_args()

    if args.paper_preset:
        # Only fill in knobs the caller did NOT set explicitly, so
        # "--paper-preset --lr 1e-4" isolates a single deviation for the bisect.
        given = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
        preset = {"--optimizer": ("optimizer", "adam"), "--scheduler": ("scheduler", "plateau"),
                  "--lr": ("lr", 1e-5), "--batch-size": ("batch_size", 32),
                  "--weight-decay": ("weight_decay", 0.0),
                  "--label-smoothing": ("label_smoothing", 0.0),
                  "--warmup-epochs": ("warmup_epochs", 0), "--epochs": ("epochs", 25)}
        applied = {}
        for flag, (attr, value) in preset.items():
            if flag not in given:
                setattr(args, attr, value)
                applied[attr] = value
        print(f"paper preset applied: {applied}")
        if given & set(preset):
            print(f"  explicitly overridden (kept): {sorted(given & set(preset))}")

    if args.modality == "1d":
        # Not one of the image backbones: name it explicitly so checkpoints and
        # result JSONs are distinguishable, and ImageNet pretraining is N/A.
        args.backbone = "cnn1d"
        args.pretrained = False

    # Seed every RNG the run touches, not just torch's: the DataLoader's shuffle
    # order, numpy (used by the datasets and by smoke-mode sampling) and python's
    # random all feed into a run's trajectory. Without this a "--seed 1" replicate
    # would differ from "--seed 0" only in the model head's init.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    loader_generator = torch.Generator().manual_seed(args.seed)
    device = pick_device()
    print(f"device={device} backbone={args.backbone} pretrained={args.pretrained} index={args.index_path}")

    if args.folds_path is not None:
        # Paper protocol: partitions were decided once by build_folds.py and are
        # read verbatim here, so a sweep cannot silently re-randomize between cells.
        if not args.folds_path.exists():
            raise SystemExit(f"Folds not found at {args.folds_path}. Run: python3 training/build_folds.py")
        folds = pd.read_parquet(args.folds_path)
        train_df = folds[folds["split"] == f"fold{args.fold}"].reset_index(drop=True)
        test_df = folds[folds["split"] == "test"].reset_index(drop=True)
        df = folds
        print(f"protocol folds: fold{args.fold} -> {len(train_df):,} train / "
              f"{len(test_df):,} shared test "
              f"({train_df['sg_number'].nunique()} space groups in train)")
    else:
        if not args.index_path.exists():
            raise SystemExit(f"Index not found at {args.index_path}. Run: python3 training/build_index.py")
        df = pd.read_parquet(args.index_path)
        train_df, test_df = stratified_split(df)
        print(f"split: {len(train_df)} train / {len(test_df)} test "
              f"({df['sg_number'].nunique()} space groups present)")

    epochs = args.epochs
    if args.smoke:
        train_df = train_df.sample(min(2000, len(train_df)), random_state=SEED).reset_index(drop=True)
        test_df = test_df.sample(min(500, len(test_df)), random_state=SEED).reset_index(drop=True)
        epochs = 1
        print(f"SMOKE: {len(train_df)} train / {len(test_df)} test, 1 epoch")

    if args.val_fold and args.folds_path is None:
        raise SystemExit("--val-fold needs --folds-path: the validation rows are the other fold "
                         "of a persisted fold table.")
    val_ds = val2_ds = None
    other = 1 - args.fold

    def _held_out(table_path, label):
        """The held-out fold, read from `table_path`. Defaults to the training
        table, so behaviour is unchanged unless a different one is named.
        Shared by the image and 1D paths, so both validate on the same rows."""
        if table_path is None:
            vdf = folds[folds["split"] == f"fold{other}"].reset_index(drop=True)
            src = args.folds_path
        else:
            if not table_path.exists():
                raise SystemExit(f"--{label}-folds-path not found: {table_path}")
            vdf = pd.read_parquet(table_path)
            vdf = vdf[vdf["split"] == f"fold{other}"].reset_index(drop=True)
            src = table_path
        if args.smoke:
            vdf = vdf.sample(min(500, len(vdf)), random_state=args.seed).reset_index(drop=True)
        elif args.val_limit and args.val_limit < len(vdf):
            # VAL_SUBSAMPLE_SEED, not args.seed: seed replicates must be
            # compared on the same validation rows, or the seed spread mixes
            # model variance with validation-set variance.
            vdf = vdf.sample(args.val_limit, random_state=VAL_SUBSAMPLE_SEED).reset_index(drop=True)
        return vdf, src

    if args.modality == "1d":
        eval_cache = args.eval_pattern_cache or args.pattern_cache
        for c in {args.pattern_cache, eval_cache}:
            if not c.exists():
                raise SystemExit(f"Pattern cache not found at {c}. "
                                 f"Run: python3 training/cache_patterns.py")
        if args.val2_folds_path is not None:
            raise SystemExit("--val2-folds-path is image-only; the 1D runs use one validation set.")
        train_ds = Diffractogram1DDataset(train_df, args.pattern_cache)
        # Test rows come from the evaluation cache so the synthetic test is clean
        # even when the training cache is an augmented one.
        test_ds = Diffractogram1DDataset(test_df, eval_cache)
        print(f"modality: 1d  (train cache {args.pattern_cache}; eval cache {eval_cache})")
        if args.val_fold:
            val_df, val_src = _held_out(args.val_folds_path, "val")
            val_ds = Diffractogram1DDataset(val_df, eval_cache)
            print(f"validation: fold{other} ({len(val_df):,} rows) from {Path(val_src).name}, "
                  f"read from {eval_cache.name}, drives epoch selection; the "
                  f"{len(test_df):,}-row test set is logged but NOT selected on")
    else:
        radial_override = None
        if args.radial_variant == "quarter":
            radial_override = PATHS.preprocessing_output_root / "radial_quarter"
            print(f"radial variant: quarter-circle ({radial_override})")

        if args.val_fold:
            val_df, val_src = _held_out(args.val_folds_path, "val")
            val_ds = RadialImageDataset(val_df, input_size=args.input_size,
                                        radial_root_override=radial_override)
            print(f"validation: fold{other} ({len(val_df):,} rows) from {Path(val_src).name} "
                  f"drives epoch selection; the {len(test_df):,}-row test set is logged but "
                  f"NOT selected on")
        if args.val2_folds_path is not None:
            if not args.val_fold:
                raise SystemExit("--val2-folds-path requires --val-fold (it is a second "
                                 "validation set, not a replacement for the first).")
            val2_df, val2_src = _held_out(args.val2_folds_path, "val2")
            val2_ds = RadialImageDataset(val2_df, input_size=args.input_size,
                                         radial_root_override=radial_override)
            print(f"validation 2: fold{other} ({len(val2_df):,} rows) from {Path(val2_src).name} "
                  f"is logged and checkpointed as '_bestalt' but NEVER selected on")
        train_ds = RadialImageDataset(train_df, input_size=args.input_size,
                                      radial_root_override=radial_override)
        test_ds = RadialImageDataset(test_df, input_size=args.input_size,
                                     radial_root_override=radial_override)
        native = " (native, NO resize)" if args.input_size == 521 else " (resized from 521)"
        print(f"input size: {args.input_size}x{args.input_size}{native}")
    # Decoding 521x521 PNGs is CPU-bound. On a fast CUDA card the GPU finishes a
    # step well before the next batch is ready, so pinned memory + persistent
    # workers + a deeper prefetch are the difference between a saturated GPU and
    # one idling on rented time. pin_memory is CUDA-only (it is a no-op cost on
    # MPS, so it is gated).
    use_amp = bool(args.amp) and device.type == "cuda"
    if args.amp and not use_amp:
        print("--amp requested but device is not CUDA; running in full precision")
    elif use_amp:
        print("precision: bfloat16 autocast (CUDA)")
    # pin_memory is a safe, well-trodden win on CUDA. persistent_workers +
    # a deep prefetch is NOT: at 24 workers on a container it sent the loader
    # into a worker respawn loop -- main process at 141% CPU, worker PIDs
    # churning, zero batches produced, GPU pinned at 99% on stale work, no
    # progress for 30+ minutes. Opt in with LOADER_PERSISTENT=1 only if you
    # have verified it on that specific machine.
    # PLAIN DataLoader. This exact configuration ran 16+ cells across two Macs
    # without incident; every "optimisation" added on top of it deadlocked on
    # CUDA at the epoch boundary, where the train loader tears its workers down
    # and the eval loader spawns its own:
    #   * persistent_workers + prefetch_factor=4 @ 24 workers -> hung epoch 1
    #   * pin_memory alone @ 12 workers            -> hung epoch 9
    # Both presented identically: main process spinning at ~150% CPU, workers
    # alive, zero batches produced, no log output. pin_memory's pinning thread
    # racing worker shutdown is the likely culprit. It is worth ~5-10% and cost
    # two restarts, so it is opt-in and off by default.
    import os as _os
    dl_kw = dict(num_workers=args.workers)
    if args.workers > 0 and _os.environ.get("LOADER_PIN") == "1":
        dl_kw["pin_memory"] = device.type == "cuda"
        print("loader: pin_memory enabled (opt-in)")
    if args.workers > 0 and _os.environ.get("LOADER_PERSISTENT") == "1":
        dl_kw.update(persistent_workers=True, prefetch_factor=4)
        print("loader: persistent workers + prefetch 4 (opt-in)")
    # generator= makes the shuffle order a function of --seed rather than of
    # whatever the global torch RNG happened to be after model init, so two runs
    # that differ only in --seed differ in data order too.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, generator=loader_generator, **dl_kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **dl_kw)
    val_loader = val2_loader = None
    if args.val_fold and val_ds is not None:
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **dl_kw)
    if val2_ds is not None:
        val2_loader = DataLoader(val2_ds, batch_size=args.batch_size, shuffle=False, **dl_kw)

    if args.modality == "1d":
        model = build_model_1d("cnn1d").to(device)
    else:
        model = build_model(args.backbone, pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.optimizer == "adam":
        # The paper uses plain Adam with betas (0.9, 0.999) and no weight decay.
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "plateau":
        # The paper steps this on the TRAIN loss (Train.py: scheduler.step(train_loss)).
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.9, patience=2, mode="min")
    else:
        # Cosine decay runs over the epochs AFTER warmup, so the two schedules
        # compose instead of fighting: LR ramps 0 -> args.lr across warmup_epochs,
        # then decays from args.lr to ~0 across the remainder. NOTE: T_max depends
        # on the epoch CAP, so two runs compared head-to-head must share --epochs
        # or their LR trajectories differ and the comparison is confounded.
        cosine_epochs = max(1, epochs - args.warmup_epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_epochs)

    # Per-STEP linear warmup. Applied per step rather than per epoch because the
    # damage this prevents happens in the first few dozen steps: at full LR from
    # step 1, a pretrained transformer's features are wrecked before the first
    # epoch boundary is ever reached, after which it only ever predicts the class
    # prior (see the LEARNING_RATE note in config.py for the measured evidence).
    warmup_steps = args.warmup_epochs * max(1, len(train_loader))

    def apply_warmup(global_step: int) -> None:
        if warmup_steps <= 0 or global_step >= warmup_steps:
            return
        scale = (global_step + 1) / warmup_steps
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale

    global_step = 0

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_top5 = -1.0
    best_top1 = -1.0
    best_val5 = None
    best_sel5 = -1.0   # the metric selection actually maximises (val if --val-fold, else test)
    best_epoch = -1
    best_alt5 = -1.0   # best on the alternate validation set, reported not selected
    best_alt_epoch = -1
    best_alt_top5 = None
    best_alt_top1 = None

    variant_suffix = "_quarter" if args.radial_variant == "quarter" else ""
    tag_suffix = (f"_{args.tag}" if args.tag else "") + variant_suffix

    def save_checkpoint(kind: str, epoch: int, top1: float, top5: float, selected_on: str) -> Path:
        """One writer for both selection rules, so a '_bestalt' checkpoint can
        never end up carrying different metadata from a '_best' one.

        "modality" lets evaluate_real.py rebuild the right architecture
        (build_model vs build_model_1d) from the checkpoint alone; "input_size"
        stops a 521-trained model being fed a 224 crop and scored as noise.
        """
        path = args.checkpoint_dir / f"{args.backbone}_pretrained{args.pretrained}{tag_suffix}_{kind}.pt"
        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "top1": top1, "top5": top5, "backbone": args.backbone,
                    "modality": args.modality, "input_size": args.input_size,
                    "seed": args.seed, "tag": args.tag,
                    "folds_path": str(args.folds_path) if args.folds_path else None,
                    "selected_on": selected_on}, path)
        return path
    epochs_without_gain = 0
    stopped_early = False
    epoch = 0
    history: list[dict] = []
    run_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        t0 = time.time()
        for step, (images, labels) in enumerate(train_loader, 1):
            apply_warmup(global_step)
            global_step += 1
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = criterion(model(images), labels)
            else:
                loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                # A technical failure under the pre-registration (section 5.2):
                # stop at once with a distinct exit code so the queue can restart
                # the run from scratch, instead of training on for hours with NaN
                # weights that early stopping would only catch at epoch 12.
                print(f"FATAL: non-finite loss ({loss_value}) at epoch {epoch} step {step}")
                sys.exit(3)
            running += loss_value
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running/step:.3f} lr={optimizer.param_groups[0]['lr']:.2e} "
                      f"({(time.time()-t0)/step:.2f}s/step)")
        # Only start decaying once warmup is done, or cosine would claw the LR
        # back down while warmup is still ramping it up.
        if args.scheduler == "plateau":
            scheduler.step(running / max(1, len(train_loader)))   # paper steps on TRAIN loss
        elif epoch > args.warmup_epochs:
            scheduler.step()

        top1, top5 = evaluate(model, test_loader, device)
        avg_loss = running / max(1, len(train_loader))
        # `sel5` is what drives checkpointing and early stopping. With --val-fold
        # that is the held-out other fold (the paper's protocol); otherwise it is
        # the test set, which is what we did historically and is biased.
        if val_loader is not None:
            val1, val5 = evaluate(model, val_loader, device)
            sel1, sel5 = val1, val5
        else:
            val1 = val5 = None
            sel1, sel5 = top1, top5
        # The alternate validation set never touches sel5. It exists so one run
        # can report two selection rules -- the paper's clean-fold protocol and a
        # robustness-oriented augmented-fold rule -- instead of being re-run.
        val2_1 = val2_5 = None
        if val2_loader is not None:
            val2_1, val2_5 = evaluate(model, val2_loader, device)
        val_str = f" val_top1={val1:.2f}% val_top5={val5:.2f}%" if val5 is not None else ""
        val2_str = f" val2_top5={val2_5:.2f}%" if val2_5 is not None else ""
        print(f"[epoch {epoch}] train_loss={avg_loss:.3f} "
              f"test_top1={top1:.2f}% test_top5={top5:.2f}%{val_str}{val2_str} ({time.time()-t0:.0f}s)")

        # Per-epoch history. Reporting only the best epoch is upward-biased when
        # test accuracy oscillates: measured sd is ~4pp per epoch on both the 1D
        # CNN and augmented Swin, while the binomial noise on a 25,000-row
        # estimate is only ~0.6pp -- so the swing is in the weights, and
        # max-over-epochs sits ~4-9pp above a typical epoch. Keeping the history
        # lets a comparison across runs (e.g. the augmentation-strength sweep)
        # use a variance-aware statistic instead of one lucky epoch.
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4),
                        "top1": top1, "top5": top5, "val_top1": val1, "val_top5": val5,
                        "val2_top1": val2_1, "val2_top5": val2_5})
        # "Meaningful" improvement gates BOTH the checkpoint-worthy best and the
        # early-stop counter, so sub-noise wiggles neither reset patience nor
        # churn the checkpoint.
        improved = sel5 > best_sel5 + EARLY_STOP_MIN_DELTA
        if sel5 > best_sel5:
            best_sel5 = sel5
            best_top5 = top5
            best_top1 = top1
            best_val5 = val5
            best_epoch = epoch
            ckpt = save_checkpoint("best", epoch, top1, top5,
                                   "val_fold" if val_loader is not None else "test")
            sel_str = f", selected on val_top5={sel5:.2f}%" if val_loader is not None else ""
            print(f"  saved {ckpt} (test top5={top5:.2f}%{sel_str})")

        # Alternate rule: same weights, different epoch. Selection-only -- it
        # cannot affect early stopping or the reported best.
        if val2_5 is not None and val2_5 > best_alt5:
            best_alt5 = val2_5
            best_alt_epoch = epoch
            best_alt_top5 = top5
            best_alt_top1 = top1
            save_checkpoint("bestalt", epoch, top1, top5, "val2_fold")

        if improved:
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
            metric = "val top5" if val_loader is not None else "test top5"
            print(f"  no meaningful {metric} gain ({epochs_without_gain}/{args.patience}) "
                  f"[best {metric}={best_sel5:.2f}%]")

        if (args.patience > 0 and epoch >= args.min_epochs
                and epochs_without_gain >= args.patience):
            stopped_early = True
            metric = "val top-5" if val_loader is not None else "test top-5"
            print(f"EARLY STOP at epoch {epoch}: {metric} flat for {args.patience} epochs "
                  f"(best {metric}={best_sel5:.2f}% @ epoch {best_epoch}).")
            break

    epochs_completed = epoch
    sel_note = " [selected on the held-out val fold]" if val_loader is not None else " [selected on TEST -- biased]"
    print(f"done. best test top5={best_top5:.2f}% (epoch {best_epoch}, ran {epochs_completed}/{epochs}){sel_note}")

    if args.result_json is not None:
        # Report the top-1 from the SAME epoch as the best top-5 (rather than the
        # max of each independently), so the pair is a real model state and not a
        # flattering mix of two different checkpoints.
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.result_json, "w") as f:
            json.dump({
                "backbone": args.backbone,
                "modality": args.modality,
                "pretrained": bool(args.pretrained),
                "fold": args.fold if args.folds_path is not None else None,
                "protocol": "paper_2fold" if args.folds_path is not None else "stratified_split",
                "top1": best_top1,
                "top5": best_top5,
                "val_top5": best_val5,
                "selected_on": "val_fold" if val_loader is not None else "test",
                "best_epoch": best_epoch,
                "epochs_run": epochs_completed,
                "epochs_cap": epochs,
                "stopped_early": stopped_early,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "smoke": bool(args.smoke),
                "elapsed_s": time.time() - run_start,
                # PROVENANCE. index_path used to be written unconditionally, which
                # named index.parquet for runs that actually trained from a fold
                # table -- actively misleading when reading old results back. The
                # fold table, tag and seed are what identify a cell (clean vs
                # augmented vs papersplit lives in the fold table, nowhere else).
                "index_path": str(args.index_path) if args.folds_path is None else None,
                "folds_path": str(args.folds_path) if args.folds_path else None,
                "val_folds_path": str(args.val_folds_path) if args.val_folds_path else None,
                "val2_folds_path": str(args.val2_folds_path) if args.val2_folds_path else None,
                "tag": args.tag,
                "seed": args.seed,
                "val_fold": bool(args.val_fold),
                "val_limit": args.val_limit or None,
                "patience": args.patience,
                "min_epochs": args.min_epochs,
                "workers": args.workers,
                "radial_variant": args.radial_variant,
                # Alternate selection rule: the epoch the second validation set
                # would have chosen, and the test metrics there. Reported so the
                # selection rule is a write-up choice, not a re-run.
                "alt_selection": None if best_alt_epoch < 0 else {
                    "selected_on": "val2_fold",
                    "best_epoch": best_alt_epoch,
                    "val2_top5": best_alt5,
                    "top1": best_alt_top1,
                    "top5": best_alt_top5,
                },
                "input_size": args.input_size,
                # 1D provenance: which memmaps fed training and evaluation.
                "pattern_cache": str(args.pattern_cache) if args.modality == "1d" else None,
                "eval_pattern_cache": (str(args.eval_pattern_cache or args.pattern_cache)
                                       if args.modality == "1d" else None),
                # Hardware provenance: the pre-registration fixes one GPU type for
                # every new run and records it per run.
                "device": str(device),
                "device_name": (torch.cuda.get_device_name(0)
                                if device.type == "cuda" else str(device)),
                "torch_version": torch.__version__,
                "checkpoint_dir": str(args.checkpoint_dir),
                "batch_size": args.batch_size,
                "lr": args.lr,
                "optimizer": args.optimizer,
                "scheduler": args.scheduler,
                "weight_decay": args.weight_decay,
                "label_smoothing": args.label_smoothing,
                "warmup_epochs": args.warmup_epochs,
                "paper_preset": bool(args.paper_preset),
                "amp": bool(use_amp),
                # Variance-aware summary over the post-warmup epochs, so cells can
                # be compared without letting one lucky epoch drive the result.
                "history": history,
                "top5_tail_mean": _tail_mean(history, WARMUP_EPOCHS),
                "top5_tail_sd": _tail_sd(history, WARMUP_EPOCHS),
            }, f, indent=2)
        print(f"wrote result json -> {args.result_json}")


if __name__ == "__main__":
    main()
