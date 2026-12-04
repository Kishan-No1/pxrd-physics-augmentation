#!/usr/bin/env bash
# Journal extension: the 38 pre-registered training runs (pre-registration §5.2).
#
#   GROUP=A    primary arms, seeds 3-4 (clean + augmented)              4 runs
#   GROUP=B    six ablation arms x seeds 1-4                             24 runs
#   GROUP=C    1D CNN, clean + augmented x seeds 0-4                     10 runs
#   GROUP=ALL  A, then B, then C
#   GROUP=CHECK  only the measured-data and GPU checks, then exit
#
# Run one group per pod to finish in about a day of wall-clock time.
#
# Rules this script enforces (pre-registration section in brackets):
#   * No measured pattern may be on this machine [5.2 Exposure, 10]. The run
#     refuses to start if training/real_data*, Exp_data or measured-pattern
#     files are present, e.g. left on a network volume by the conference runs.
#   * One GPU type for every run [5.2]: the card's name must contain EXPECT_GPU.
#   * Every completed run is used. A run is restarted once from scratch, same
#     seed, only after a technical failure: a crash, a non-finite loss (train.py
#     exits 3), or stopping before epoch 12 [5.2 Integrity rules].
#   * Every checkpoint is hashed into training/output/journal_manifest.jsonl,
#     failed attempts included [5.2]. Nothing in this script reads a result to
#     decide whether to keep a run.
#
# Usage on the pod (after cloud/sync_journal.sh and cloud/setup_instance.sh):
#   GROUP=A WORKERS=16 SHUTDOWN_WHEN_DONE=1 nohup bash cloud/run_journal.sh > journal_A.log 2>&1 &
# Laptop dry run (no GPU, tiny corpora, writes only under SMOKE_DIR):
#   SMOKE=1 SMOKE_DIR=/tmp/jsmoke CLEAN_FOLDS=training/output/rerooted/folds_papersplit.parquet \
#     SEEDS_A=3 SEEDS_B=1 EFFECTS=broadening SEEDS_C="0 1" GROUP=ALL bash cloud/run_journal.sh
set -uo pipefail

GROUP="${GROUP:?set GROUP=A, B, C, ALL or CHECK}"
EPOCHS="${EPOCHS:-30}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-$(command -v nproc >/dev/null && echo $(( $(nproc) < 16 ? $(nproc) : 16 )) || echo 8)}"
AMP="${AMP:-1}"
GEN_WORKERS="${GEN_WORKERS:-$(( WORKERS > 0 ? WORKERS : 1 ))}"   # the generator needs >= 1 process
VAL_LIMIT="${VAL_LIMIT:-10000}"
KEEP_CORPORA="${KEEP_CORPORA:-0}"
SHUTDOWN_WHEN_DONE="${SHUTDOWN_WHEN_DONE:-0}"
EXPECT_GPU="${EXPECT_GPU:-RTX 4090}"
SEEDS_A="${SEEDS_A:-3 4}"
SEEDS_B="${SEEDS_B:-1 2 3 4}"
# Ordered by expected importance, as in the conference ablation, so a cut keeps
# the arms that matter most. Broadening and background are confirmatory (H3a/b).
EFFECTS="${EFFECTS:-broadening background noise texture zero_shift}"
SEEDS_C="${SEEDS_C:-0 1 2 3 4}"
SMOKE="${SMOKE:-0}"
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1
FAILED_STEPS=0

CLEAN_FOLDS="${CLEAN_FOLDS:-training/output/folds_papersplit.parquet}"
CLEAN_CACHE="${CLEAN_CACHE:-training/output/patterns_f16_papersplit.npy}"
SIZE=521; SMOKE_FLAG=""; GEN_LIMIT_FLAG=""; OUT_PREFIX=""
if [ "$SMOKE" = "1" ]; then
  SMOKE_DIR="${SMOKE_DIR:?SMOKE=1 needs SMOKE_DIR, so nothing lands in training/output}"
  OUT="$SMOKE_DIR/output"
  AUG_ROOT_BASE="$SMOKE_DIR/aug_ps"
  ONED_ROOT_BASE="$SMOKE_DIR/aug_ps1d"
  SIZE=224; SMOKE_FLAG="--smoke"; GEN_LIMIT_FLAG="--limit ${GEN_LIMIT:-400}"; OUT_PREFIX="smoke_"
  echo "*** SMOKE MODE: 224px, 1 epoch, tiny corpora, output under $SMOKE_DIR. Not real results. ***"
else
  OUT=training/output
  AUG_ROOT_BASE=preprocessing/output_aug_ps
  ONED_ROOT_BASE=preprocessing/output_aug_ps1d
fi
CKPT="$OUT/checkpoints"
LOGDIR="$OUT/logs"
MANIFEST="$OUT/journal_manifest.jsonl"
mkdir -p "$CKPT" "$LOGDIR"
AMP_FLAG=""; [ "$AMP" = "1" ] && AMP_FLAG="--amp"

# ------------------------------------------------------------------ guards ---
assert_no_measured_data () {
  local hits
  hits=$( { for d in training/real_data training/real_data20 Exp_data; do [ -e "$d" ] && echo "$d"; done
            find . \( -path ./preprocessing -o -path ./.venv -o -path "./$OUT" \) -prune -o \
                 -type f \( -iname '*.xy' -o -iname '*.xye' -o -iname '*.brml' -o -iname '*.raw' \) -print 2>/dev/null | head -5
          } )
  if [ -n "$hits" ]; then
    echo "MEASURED DATA PRESENT on this machine:"; echo "$hits" | sed 's/^/  /'
    if [ "$SMOKE" = "1" ]; then
      echo "  (SMOKE on a workstation: reported, not blocking. On a pod this stops the run.)"
    else
      echo "FATAL: the pre-registration forbids measured patterns on the training pods (5.2, 10)."
      echo "       Delete them on this pod (e.g. rm -rf training/real_data training/real_data20), then re-run."
      exit 2
    fi
  else
    echo "measured-data check: none present"
  fi
}

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
assert_gpu () {
  if [ "$SMOKE" = "1" ]; then echo "GPU check skipped in SMOKE (${GPU_NAME:-no CUDA GPU})"; return 0; fi
  case "$GPU_NAME" in
    *"$EXPECT_GPU"*) echo "GPU: $GPU_NAME (matches EXPECT_GPU=$EXPECT_GPU)" ;;
    *) echo "FATAL: GPU is '${GPU_NAME:-none}', but every run must use '$EXPECT_GPU' (5.2)."; exit 2 ;;
  esac
}

for f in "$CLEAN_FOLDS" "$CLEAN_CACHE" "${CLEAN_CACHE%.npy}.order.parquet"; do
  [ -f "$f" ] || { echo "MISSING required input: $f -- run cloud/sync_journal.sh"; exit 1; }
done
echo "=== journal group $GROUP | epochs=$EPOCHS batch=$BATCH workers=$WORKERS amp=$AMP ==="
date -u +"start %Y-%m-%dT%H:%M:%SZ"
assert_no_measured_data
assert_gpu
[ "$GROUP" = "CHECK" ] && { echo "CHECK done."; exit 0; }

# ---------------------------------------------------------------- manifest ---
# One JSON line per attempt: checkpoint and result hashes, GPU, exit status.
record () {   # $1 tag  $2 attempt  $3 status  $4 exit code
  $PY - "$MANIFEST" "$CKPT" "$OUT" "$OUT_PREFIX" "$1" "$2" "$3" "$4" "$GPU_NAME" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
manifest, ckpt, out, prefix, tag, attempt, status, rc, gpu = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
full = prefix + tag
cks = sorted(p for p in Path(ckpt).glob(f"*_{full}_*.pt")
             if "_attempt" not in p.name or status != "ok")
rj = Path(out) / f"{prefix}result_{tag}.json"
row = {"tag": tag, "attempt": int(attempt), "status": status, "exit_code": int(rc),
       "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu": gpu or None,
       "checkpoints": {p.name: sha(p) for p in cks},
       "result_json": {rj.name: sha(rj)} if rj.exists() else {}}
if rj.exists():
    d = json.load(open(rj))
    row.update(best_epoch=d.get("best_epoch"), epochs_run=d.get("epochs_run"),
               device_name=d.get("device_name"), seed=d.get("seed"))
with open(manifest, "a") as f:
    f.write(json.dumps(row) + "\n")
PY
}

# A completed run must have reached epoch 12 (early stopping cannot fire before
# it), unless the epoch cap itself is lower (smoke runs).
completed_enough () {
  $PY - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d["epochs_run"] >= min(12, d["epochs_cap"]) else 1)
PY
}

# --------------------------------------------------------------------- runs ---
# $1 kind (image|1d)  $2 tag  $3 training fold table  $4 seed  $5.. extra flags
run_cell () {
  local kind=$1 tag=$2 folds=$3 seed=$4; shift 4
  local rj="$OUT/${OUT_PREFIX}result_${tag}.json"
  if [ -f "$rj" ]; then echo "== $tag: result exists, skipping"; return 0; fi
  local attempt rc log
  for attempt in 1 2; do
    log="$LOGDIR/${OUT_PREFIX}${tag}_attempt${attempt}.log"
    echo "== $tag: attempt $attempt (seed $seed, $(date -u +%H:%M:%SZ))"
    if [ "$kind" = "1d" ]; then
      $PY training/train.py --modality 1d --folds-path "$folds" --fold 0 --seed "$seed" \
          --batch-size "$BATCH" --epochs "$EPOCHS" --workers "$WORKERS" \
          --val-fold --val-limit "$VAL_LIMIT" --checkpoint-dir "$CKPT" \
          --tag "${OUT_PREFIX}${tag}" --result-json "$rj" $AMP_FLAG $SMOKE_FLAG "$@" > "$log" 2>&1
    else
      $PY training/train.py --backbone swin --pretrained --folds-path "$folds" --fold 0 --seed "$seed" \
          --input-size "$SIZE" --batch-size "$BATCH" --epochs "$EPOCHS" --workers "$WORKERS" \
          --val-fold --val-limit "$VAL_LIMIT" --checkpoint-dir "$CKPT" \
          --tag "${OUT_PREFIX}${tag}" --result-json "$rj" $AMP_FLAG $SMOKE_FLAG "$@" > "$log" 2>&1
    fi
    rc=$?
    if [ "$rc" -eq 0 ] && [ -f "$rj" ] && completed_enough "$rj"; then
      record "$tag" "$attempt" ok "$rc"
      $PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"   done: epoch {d['best_epoch']}/{d['epochs_run']}, val_top5={d['val_top5']}\")" "$rj"
      return 0
    fi
    echo "!! $tag attempt $attempt: technical failure (exit $rc), see $log"
    # Keep the failed attempt's checkpoints under a distinct name, hash them,
    # and clear the result so the restart starts from scratch.
    for c in "$CKPT"/*_"${OUT_PREFIX}${tag}"_best*.pt; do
      case "$c" in *_attempt*) continue ;; esac     # an earlier attempt, already renamed
      [ -e "$c" ] && mv "$c" "${c%.pt}_attempt${attempt}_failed.pt"
    done
    record "$tag" "$attempt" failed "$rc"
    rm -f "$rj"
  done
  FAILED_STEPS=$((FAILED_STEPS+1)); return 1
}

# ------------------------------------------------------------------ corpora ---
# Variant names: full (draw 0), full_sN (draw N), <effect>_sN (draw N without
# one effect). Effects draw from independent streams, so a removal corpus equals
# the full corpus of the same draw in every other effect.
variant_flags () {
  local v=$1 base seed
  case "$v" in
    *_s[0-9]*) seed="${v##*_s}"; base="${v%_s*}" ;;
    *)         seed=0; base="$v" ;;
  esac
  local flags="--seed $seed"
  [ "$base" != "full" ] && flags="$flags --disable-effect $base"
  echo "$flags"
}

table_images_present () {
  $PY - "$1" <<'PY'
import os, sys
import pandas as pd
d = pd.read_parquet(sys.argv[1]); t = d[d["split"] != "test"]
s = t.sample(min(200, len(t)), random_state=0)
sys.exit(0 if all(os.path.exists(p) for p in s["png_path"]) else 1)
PY
}

cache_complete () {   # no NaN marker left in the training rows of a compact cache
  $PY - "$1" "$CLEAN_FOLDS" <<'PY'
import sys, numpy as np, pandas as pd
mm = np.load(sys.argv[1], mmap_mode="r"); f = pd.read_parquet(sys.argv[2])
rows = np.where(f["split"].to_numpy() != "test")[0]
sys.exit(1 if np.isnan(np.asarray(mm[rows, 0], dtype=np.float32)).any() else 0)
PY
}

generate () {   # $1 variant  $2 root  $3 log
  $PY preprocessing/scripts/generate_augmented_radial_images.py \
      --folds-path "$CLEAN_FOLDS" --splits fold0 fold1 \
      --compact --clean-from-cache --clean-cache "$CLEAN_CACHE" \
      --augmented-root "$2" --workers "$GEN_WORKERS" --strength 1.0 \
      $(variant_flags "$1") $GEN_LIMIT_FLAG > "$3" 2>&1
}

# Image corpus: PNGs plus a fold table. Its compact cache is not needed.
make_corpus () {
  local v=$1 root="${AUG_ROOT_BASE}_$1" folds="$OUT/${OUT_PREFIX}folds_ps_aug_$1.parquet"
  local log="$LOGDIR/${OUT_PREFIX}gen_$1.log"
  if [ -f "$folds" ] && table_images_present "$folds"; then
    echo "-- corpus $v: present, skipping"; return 0
  fi
  rm -f "$folds"
  echo "-- corpus $v: generating ($(variant_flags "$v"))"
  generate "$v" "$root" "$log" \
    || { echo "!! corpus $v FAILED, see $log"; FAILED_STEPS=$((FAILED_STEPS+1)); return 1; }
  rm -f "$root/patterns_f16.npy" "$root/patterns_f16.order.parquet"
  $PY training/build_augmented_folds.py --folds "$CLEAN_FOLDS" \
      --augmented-radial "$root/radial" --output "$folds" >> "$log" 2>&1 \
    || { echo "!! fold table for $v FAILED"; FAILED_STEPS=$((FAILED_STEPS+1)); return 1; }
  echo "-- corpus $v: ready"
}

drop_corpus () {
  [ "$KEEP_CORPORA" = "1" ] && return 0
  rm -rf "${AUG_ROOT_BASE}_$1/radial"
}

# 1D corpus: the compact cache of the same draw, plus a fold table for row
# membership. Its PNGs are deleted once the table is built (the 1D model never
# reads them), so it lives under its own root and never shadows an image corpus.
make_corpus_1d () {
  local v=$1 root="${ONED_ROOT_BASE}_$1" folds="$OUT/${OUT_PREFIX}folds_ps1d_aug_$1.parquet"
  local log="$LOGDIR/${OUT_PREFIX}gen1d_$1.log"
  if [ -f "$folds" ] && [ -f "$root/patterns_f16.npy" ] && { [ "$SMOKE" = "1" ] || cache_complete "$root/patterns_f16.npy"; }; then
    echo "-- 1D corpus $v: present, skipping"; return 0
  fi
  rm -f "$folds"
  echo "-- 1D corpus $v: generating ($(variant_flags "$v"))"
  generate "$v" "$root" "$log" \
    || { echo "!! 1D corpus $v FAILED, see $log"; FAILED_STEPS=$((FAILED_STEPS+1)); return 1; }
  $PY training/build_augmented_folds.py --folds "$CLEAN_FOLDS" \
      --augmented-radial "$root/radial" --output "$folds" >> "$log" 2>&1 \
    || { echo "!! 1D fold table for $v FAILED"; FAILED_STEPS=$((FAILED_STEPS+1)); return 1; }
  rm -rf "$root/radial"
  echo "-- 1D corpus $v: ready"
}

drop_corpus_1d () {
  [ "$KEEP_CORPORA" = "1" ] && return 0
  rm -f "${ONED_ROOT_BASE}_$1/patterns_f16.npy"
}

# ------------------------------------------------------------------- groups ---
AUG0="$OUT/${OUT_PREFIX}folds_ps_aug_full.parquet"   # draw 0: shared validation

group_A () {   # primary arms, seeds 3-4 (5.2 A)
  make_corpus full || return 1
  for s in $SEEDS_A; do
    # Clean arm also logs the draw-0 augmented validation (exploratory '_bestalt').
    run_cell image "psclean521_fold0_s$s" "$CLEAN_FOLDS" "$s" --val2-folds-path "$AUG0"
    make_corpus "full_s$s" || continue
    # Augmented arm: draw s, selected on the clean fold-1 validation, as seeds 1-2.
    run_cell image "psaug521_fold0_s$s" "$OUT/${OUT_PREFIX}folds_ps_aug_full_s$s.parquet" "$s" \
             --val-folds-path "$CLEAN_FOLDS" --val2-folds-path "$AUG0"
    drop_corpus "full_s$s"
  done
}

group_B () {   # ablation arms x seeds 1-4, all selected on draw-0 augmented fold 1 (5.2 B)
  make_corpus full || return 1
  for s in $SEEDS_B; do
    make_corpus "full_s$s" || continue
    run_cell image "abl_full_s$s" "$OUT/${OUT_PREFIX}folds_ps_aug_full_s$s.parquet" "$s" \
             --val-folds-path "$AUG0"
    drop_corpus "full_s$s"
    for e in $EFFECTS; do
      make_corpus "${e}_s$s" || continue
      run_cell image "abl_no_${e}_s$s" "$OUT/${OUT_PREFIX}folds_ps_aug_${e}_s$s.parquet" "$s" \
               --val-folds-path "$AUG0"
      drop_corpus "${e}_s$s"
    done
  done
}

group_C () {   # 1D CNN, seeds 0-4, selected on clean fold 1 from the clean cache (5.2 C)
  for s in $SEEDS_C; do
    run_cell 1d "cnn1d_clean_fold0_s$s" "$CLEAN_FOLDS" "$s" --pattern-cache "$CLEAN_CACHE"
    local v="full"; [ "$s" != "0" ] && v="full_s$s"
    make_corpus_1d "$v" || continue
    run_cell 1d "cnn1d_aug_fold0_s$s" "$OUT/${OUT_PREFIX}folds_ps1d_aug_$v.parquet" "$s" \
             --pattern-cache "${ONED_ROOT_BASE}_$v/patterns_f16.npy" \
             --eval-pattern-cache "$CLEAN_CACHE" --val-folds-path "$CLEAN_FOLDS"
    drop_corpus_1d "$v"
  done
}

case "$GROUP" in
  A) group_A ;;
  B) group_B ;;
  C) group_C ;;
  ALL) group_A; group_B; group_C ;;
  *) echo "GROUP must be A, B, C, ALL or CHECK"; exit 1 ;;
esac

echo; echo "=== manifest: $MANIFEST ==="
[ -f "$MANIFEST" ] && $PY - "$MANIFEST" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = [r["tag"] for r in rows if r["status"] == "ok"]
bad = [f'{r["tag"]}#{r["attempt"]}' for r in rows if r["status"] != "ok"]
print(f"  completed runs: {len(ok)}   failed attempts: {len(bad)} {bad if bad else ''}")
PY
date -u +"done %Y-%m-%dT%H:%M:%SZ"

stop_this_pod () {
  case "$(pwd)" in /workspace/*) : ;; *) echo "not under /workspace; not stopping the pod"; return 1 ;; esac
  local pod key
  pod="${RUNPOD_POD_ID:-$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^RUNPOD_POD_ID=//p' | head -1)}"
  key="${RUNPOD_API_KEY:-$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^RUNPOD_API_KEY=//p' | head -1)}"
  sync
  if [ -n "$pod" ] && command -v runpodctl >/dev/null 2>&1; then
    RUNPOD_API_KEY="$key" runpodctl stop pod "$pod" && sleep 30
  fi
  if [ -n "$pod" ] && [ -n "$key" ]; then
    curl -s -X POST "https://api.runpod.io/graphql?api_key=$key" -H 'Content-Type: application/json' \
         -d "{\"query\":\"mutation{podStop(input:{podId:\\\"$pod\\\"}){id desiredStatus}}\"}" >/dev/null 2>&1 && sleep 30
  fi
  kill -TERM 1 2>/dev/null || true
  echo "WARNING: still running. Stop this pod from the RunPod console."
}

if [ "$SHUTDOWN_WHEN_DONE" = "1" ] && [ "$SMOKE" != "1" ]; then
  echo "SHUTDOWN_WHEN_DONE=1: stopping the pod in 5 minutes. Cancel with: pkill -f run_journal"
  sleep 300
  stop_this_pod
fi

if [ "$FAILED_STEPS" -gt 0 ]; then
  echo "!! $FAILED_STEPS step(s) FAILED in group $GROUP"; exit 1
fi
