#!/bin/bash
# Run this ON the cloud GPU instance, once, after the code+data have been synced.
#
# Assumes a standard PyTorch GPU image (RunPod / Lambda / Vast all offer one with
# CUDA + torch preinstalled). We deliberately do NOT reinstall torch: the image's
# build is matched to its driver, and replacing it is the most common way to end
# up with a "CUDA not available" instance.
set -euo pipefail

echo "=== GPU visible? ==="
nvidia-smi || { echo "FATAL: no GPU visible. Wrong instance type or driver issue."; exit 1; }

echo ""
echo "=== torch sees CUDA? ==="
python3 -c "
import torch
print(f'  torch {torch.__version__}')
print(f'  cuda available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  device: {torch.cuda.get_device_name(0)}')
    vram = torch.cuda.get_device_properties(0).total_memory/1e9
    print(f'  vram: {vram:.1f} GB')
    # 521x521 is ~5.4x the activations of 224x224. Batch 32 is the validated
    # setting; batch 64 needs roughly 40 GB.
    print(f'  suggested BATCH: {64 if vram > 38 else 32}')
else:
    raise SystemExit('FATAL: torch cannot see the GPU')
"

echo ""
echo "=== network check (pip needs DNS, and this pod booted without it) ==="
# MEASURED on a restarted pod: /etc/resolv.conf pointed at Docker's internal
# resolver 127.0.0.11 whose upstream was 127.0.0.1, so every hostname failed
# while raw IPs were reachable. pip then could not install anything and every
# training cell died instantly with ModuleNotFoundError. Repair it in place --
# this container is disposable and the file is regenerated on each boot.
if ! timeout 8 getent hosts pypi.org >/dev/null 2>&1; then
    echo "  DNS is broken; pointing at public resolvers"
    cp /etc/resolv.conf /etc/resolv.conf.bak 2>/dev/null || true
    printf "nameserver 1.1.1.1\nnameserver 8.8.8.8\n" > /etc/resolv.conf
    timeout 8 getent hosts pypi.org >/dev/null 2>&1 \
        && echo "  DNS repaired" \
        || echo "  WARNING: DNS still broken -- pip installs will fail"
else
    echo "  DNS OK"
fi

echo ""
echo "=== installing the few deps the base image usually lacks ==="
# Newer base images (Ubuntu 24.04 / Python 3.12) mark the system Python as
# externally managed (PEP 668) and refuse plain `pip install`, which with
# `set -e` kills this script outright. --break-system-packages is the correct
# escape hatch inside a disposable container.
PIPFLAGS="--quiet --break-system-packages"
pip install $PIPFLAGS pandas pyarrow pillow scipy 2>/dev/null \
  || pip install --quiet pandas pyarrow pillow scipy
python3 -c "import torchvision; print(f'  torchvision {torchvision.__version__}')" \
    || pip install $PIPFLAGS torchvision
python3 -c "import pandas, pyarrow, scipy, PIL; print('  deps OK')"

echo ""
echo "=== rewriting image paths in ALL fold tables for this machine ==="
python3 - <<'PY'
import pandas as pd
from pathlib import Path

root = str(Path.cwd())
# folds_papersplit is the only table the current plan trains from, so it is the
# only one whose images MUST be present. The default sync manifest no longer
# ships images for folds.parquet or folds_augmented.parquet (Phase B is
# sidelined and augmented corpora are regenerated here), so those are rewritten
# on a best-effort basis and left alone if their images did not come across --
# failing the whole setup over a table nothing uses would be wrong.
REQUIRED = "folds_papersplit.parquet"
ok = {}
for name in ("folds.parquet", "folds_augmented.parquet", "folds_papersplit.parquet"):
    p = Path("training/output") / name
    if not p.exists():
        print(f"  {name}: absent, skipping")
        continue
    f = pd.read_parquet(p)
    before = f["png_path"].iloc[0]
    # Paths were absolute on the Mac (.../cod/preprocessing/...). Re-root them
    # here. Idempotent: re-running on an already-rewritten table is a no-op.
    f["png_path"] = root + "/" + f["png_path"].str.replace(r"^.*/cod/", "", regex=True)
    missing = sum(0 if Path(x).exists() else 1 for x in f["png_path"].head(800))
    ok[name] = missing == 0
    if missing:
        msg = f"  {name}: {missing}/800 sampled images MISSING -- not rewritten"
        if name == REQUIRED:
            raise SystemExit(
                f"FATAL:{msg}\n"
                f"  Expected them under {root}/preprocessing/...\n"
                f"  This is the table every chunk trains from. Check that the image\n"
                f"  transfer landed (cloud/sync_to_instance.sh step 2), then re-run."
            )
        print(msg + " (unused by the current plan, continuing)")
        continue
    f.to_parquet(p, index=False)
    print(f"  {name}: {len(f):,} rows, splits={f.split.value_counts().to_dict()}")
    print(f"     was {before}")
    print(f"     now {f['png_path'].iloc[0]}")

if not ok.get(REQUIRED):
    raise SystemExit(f"FATAL: {REQUIRED} not found under training/output/ -- nothing can run.")

cache = Path("training/output/patterns_f16_papersplit.npy")
if cache.exists():
    order = pd.read_parquet(cache.with_suffix(".order.parquet"))
    folds = pd.read_parquet(Path("training/output") / REQUIRED)
    same = (order["cod_id"].to_numpy() == folds["cod_id"].to_numpy()).all()
    print(f"  pattern cache: {cache.stat().st_size/1e9:.2f} GB, "
          f"row order matches {REQUIRED}: {same}")
    if not same:
        raise SystemExit("FATAL: pattern cache row order does not match the fold table; "
                         "augmented corpora generated from it would be mislabelled.")
else:
    print("  pattern cache: ABSENT -- augmented corpora cannot be generated here. "
          "Re-run cloud/sync_to_instance.sh step 1b.")
PY

echo ""
echo "=== real experimental patterns present? (needed for the Table 4 numbers) ==="
ls training/real_data/patterns 2>/dev/null | wc -l | xargs echo "  patterns:"
test -f training/real_data/labels.csv && echo "  labels.csv: present" || echo "  labels.csv: MISSING (Table 4 eval will be skipped)"

echo ""
echo "=== throughput probe: what will this actually cost? ==="
# Times a real training step at 521px for the batch sizes worth using, so you
# see cost-per-cell BEFORE committing hours. Takes about a minute.
python3 - <<'PY'
import time, torch, torch.nn as nn, sys
sys.path.insert(0, ".")
from training.model import build_model
if not torch.cuda.is_available():
    raise SystemExit("  (no CUDA, skipping probe)")
dev = torch.device("cuda")
vram = torch.cuda.get_device_properties(0).total_memory / 1e9
STEPS_PER_EPOCH = {32: 1562, 64: 781}
print(f"  card has {vram:.0f} GB")
best = None
for bs in (32, 64):
    if bs == 64 and vram < 38:
        print(f"  batch {bs}: skipped (needs ~40 GB; 521px activations are ~5.4x a 224px run)")
        continue
    try:
        torch.cuda.empty_cache()
        m = build_model("swin", pretrained=True).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.05)
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        x = torch.randn(bs, 3, 521, 521, device=dev)
        y = torch.randint(0, 230, (bs,), device=dev)
        ts = []
        for i in range(4):
            t0 = time.time()
            opt.zero_grad(); crit(m(x), y).backward(); opt.step()
            torch.cuda.synchronize(); ts.append(time.time() - t0)
        step = sum(ts[1:]) / 3                      # drop the warm-up step
        epoch_h = step * STEPS_PER_EPOCH[bs] / 3600
        print(f"  batch {bs}: {step:.3f} s/step -> {epoch_h*60:.0f} min/epoch, "
              f"~{epoch_h*20:.1f} h per cell (20 epochs), ~{epoch_h*20*4:.0f} h for Phase A")
        if best is None or epoch_h < best[1]:
            best = (bs, epoch_h)
        del m, opt, x, y
    except RuntimeError as e:
        print(f"  batch {bs}: FAILED ({str(e)[:70]}) -- use the smaller batch")
if best:
    print(f"\n  => run with BATCH={best[0]}   (Phase A ~{best[1]*20*4:.0f} GPU-hours)")
    print(f"     GPU-bound check: if the observed min/epoch during training is much")
    print(f"     worse than above, the loader is starving the card -- raise WORKERS.")
PY

echo ""
echo "=== SETUP COMPLETE ==="
echo "Launch the experiment queue with:"
echo "  nohup bash cloud/run_experiments_cloud.sh > run.log 2>&1 &"
echo "  tail -f run.log"
