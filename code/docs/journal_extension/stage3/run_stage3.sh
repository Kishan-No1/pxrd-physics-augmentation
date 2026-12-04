#!/usr/bin/env bash
# Stage 3, the single blind pass (pre-registration §3, §8-§10). Written 2026-11-16 (D-39). Run from JAC/.
#
#   bash docs/journal_extension/stage3/run_stage3.sh score     # all scoring passes; never opens a label
#   (Kishan publishes the prediction hashes: commit + tag `scoring-predictions` in the public repo)
#   bash docs/journal_extension/stage3/run_stage3.sh analyze   # labels joined, analysis runs once
#
# score: refuses unless the final build exists and the public repo has the `prereg-amendmentA` tag.
#   Registered passes (§9.1-9.2), every model in training/prereg_models.csv, fp32, one device (MPS):
#     primary (edge fill, float input), zero_fill (--fill zero), input_8bit (--input-8bit).
#   Exploratory input variants (§9.4; training/score_exploratory.py), the 10 primary models:
#     explore_snip, explore_lp.
#   If the exploratory set (§12) is not empty, its manifest is scored by the primary pass too.
#   A finished pass (its SHA256SUMS written) is never rerun; an interrupted one is moved aside and rerun. Then
#   predictions/SHA256SUMS (every file of every pass) is written and copied to the public repo clone
#   (preregistration/stage3/), with the steps to commit and tag. About 3.5 h on this Mac.
# analyze: refuses unless the `scoring-predictions` tag exists on GitHub and every prediction file
#   still matches predictions/SHA256SUMS; then training/run_analysis.py (refuses a second run) and
#   the exploratory analyses.
#
# Rehearsal on simulated data: REHEARSAL=1 BUILD=<sim build> O20DIR=<sim stand-ins>
#   O20LABELS=<their labels> OUT=<scratch dir>. Skips the tag checks and refuses any path under
#   real_data_external/ or training/real_data20/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
REPO=stage1_repo
BUILD="${BUILD:-real_data_external/cohort}"
EXPL="${EXPL:-real_data_external/exploratory}"
O20DIR="${O20DIR:-training/real_data20/patterns}"
O20LABELS="${O20LABELS:-training/real_data20/labels.csv}"
OUT="${OUT:-real_data_external}"
PRED="$OUT/predictions"
CKPT="${CKPT:-training/output/checkpoints}"
MODELS=training/prereg_models.csv
DEVICE="${DEVICE:-mps}"
REHEARSAL="${REHEARSAL:-0}"
CMD="${1:-}"
say () { printf '\n== [%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }
die () { echo "STOP: $*"; exit 1; }

if [ "$REHEARSAL" = 1 ]; then
  for p in "$BUILD" "$EXPL" "$O20DIR" "$O20LABELS" "$OUT"; do
    case "$p" in *real_data_external*|*real_data20*) die "rehearsal must not touch measured data ($p)";; esac
  done
fi

remote_tag () {   # $1 tag; 0 if it exists on GitHub
  git -C "$REPO" ls-remote --tags origin "refs/tags/$1" 2>/dev/null | grep -q "refs/tags/$1$"
}

primary_models () {
  awk -F, 'NR==1 || $1=="primary"' "$MODELS" > "$1"
}

case "$CMD" in
score)
  say "checks"
  "$PY" - "$BUILD/flow.json" "$REHEARSAL" <<'PY' || exit 1
import json, sys
f = json.load(open(sys.argv[1]))
if f.get("provisional") and sys.argv[2] != "1":
    sys.exit("STOP: the build is provisional; run cohort/final_build.sh --run first")
print(f"build: cohort {f['n_cohort']}, P {f['n_P']}, provisional={f.get('provisional')}")
PY
  if [ "$REHEARSAL" != 1 ]; then
    remote_tag prereg-amendmentA || die "the public repo has no 'prereg-amendmentA' tag: register Amendment A first (§3)"
    # Before the registered window (Dec 14-18) the §12 row moving Stage 3 must already be in the text.
    if [ "$(date -u +%Y%m%d)" -lt 20261214 ]; then
      grep -q "Stage 3 moved" PREREGISTRATION_external_validation.md \
        || die "Stage 3 is registered for 2026-12-14 to 12-18: add the §12 row moving it (\"Stage 3 moved ...\") first"
    fi
  fi
  [ -f "$PRED/SHA256SUMS" ] && die "$PRED is already hashed; Stage 3 scoring runs once"
  free_gb=$(df -Pk . | awk 'NR==2 {printf "%d", $4/1048576}')
  [ "$free_gb" -ge 5 ] || die "only ${free_gb} GB free"
  mkdir -p "$PRED"
  PM="$PRED/.primary_models.csv"; primary_models "$PM"
  M="$BUILD/unlabeled/manifest.csv"
  base=(--manifest "$M" --original20-dir "$O20DIR" --checkpoint-dir "$CKPT" --device "$DEVICE")
  # Resume after a technical interruption (2026-11-20, before Amendment A): a pass whose folder has its
  # SHA256SUMS (written last) finished and is never rerun. A pass folder without it was interrupted: it is
  # moved, unhashed, to $OUT/predictions_incomplete/ (kept, logged in RESTARTS.log) and that pass runs again
  # from scratch with the same models and inputs. No label is opened before every pass has finished.
  INC="$OUT/predictions_incomplete"
  run_pass () {   # $1 pass name, $2 label; rest: the command
    local name=$1 label=$2; shift 2
    if [ -f "$PRED/$name/SHA256SUMS" ]; then say "$label: finished earlier, kept (not rerun)"; return 0; fi
    if [ -d "$PRED/$name" ] && [ -n "$(ls -A "$PRED/$name")" ]; then
      mkdir -p "$INC"; local dest="$INC/${name}_$(date -u +%Y%m%dT%H%M%SZ)"
      mv "$PRED/$name" "$dest"
      echo "$(date -u +%FT%TZ) $name interrupted: moved to $dest ($(ls "$dest" | wc -l | tr -d ' ') files); pass rerun" >> "$INC/RESTARTS.log"
      say "$label: unfinished folder moved to $dest; rerunning this pass"
    fi
    say "$label"; "$@"
  }
  run_pass primary "pass 1/5 primary" \
    "$PY" -u training/score_cohort.py "${base[@]}" --models "$MODELS" --out "$PRED/primary"
  run_pass zero_fill "pass 2/5 zero_fill" \
    "$PY" -u training/score_cohort.py "${base[@]}" --models "$MODELS" --out "$PRED/zero_fill" --fill zero
  run_pass input_8bit "pass 3/5 input_8bit" \
    "$PY" -u training/score_cohort.py "${base[@]}" --models "$MODELS" --out "$PRED/input_8bit" --input-8bit
  run_pass explore_snip "pass 4/5 explore_snip" \
    "$PY" -u training/score_exploratory.py --variant snip "${base[@]}" --models "$PM" --out "$PRED/explore_snip"
  run_pass explore_lp "pass 5/5 explore_lp" \
    "$PY" -u training/score_exploratory.py --variant lp "${base[@]}" --models "$PM" --out "$PRED/explore_lp" \
      --metadata "$BUILD/labels/metadata.csv"
  [ -f "$INC/RESTARTS.log" ] && { echo "restarts (record in §12 before tagging):"; cat "$INC/RESTARTS.log"; }
  NEXP=0; [ -f "$EXPL/flow.json" ] && NEXP=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['n'])" "$EXPL/flow.json")
  if [ "$NEXP" -gt 0 ]; then
    say "exploratory set ($NEXP patterns), primary pass"
    "$PY" -u training/score_cohort.py --manifest "$EXPL/unlabeled/manifest.csv" --checkpoint-dir "$CKPT" \
        --device "$DEVICE" --models "$MODELS" --out "$PRED/exploratory_set"
  else
    echo "exploratory set: empty, not scored"
  fi
  say "prediction hashes"
  ( cd "$PRED" && find . -type f ! -name SHA256SUMS ! -name '.*' | sort | sed 's#^\./##' \
      | while read -r f; do shasum -a 256 "$f"; done > SHA256SUMS )
  echo "$(wc -l < "$PRED/SHA256SUMS") files; SHA256SUMS sha256 $(shasum -a 256 "$PRED/SHA256SUMS" | cut -d' ' -f1)"
  for d in "$PRED"/*/; do "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1], 'models', len(r['models']), 'missing', len(r['missing_checkpoints']), 'parse failures', len(r['parse_failures']), 'device', r['device'])" "$d/run.json"; done
  if [ "$REHEARSAL" != 1 ]; then
    mkdir -p "$REPO/preregistration/stage3"
    cp "$PRED/SHA256SUMS" "$REPO/preregistration/stage3/PREDICTIONS_SHA256SUMS"
    for d in "$PRED"/*/; do cp "$d/run.json" "$REPO/preregistration/stage3/run_$(basename "$d").json"; done
    cat <<EOF

NEXT (Kishan, before anything opens a label):
  1. In GitHub (web upload or GitHub Desktop), commit $REPO/preregistration/stage3/ to main:
     "Stage 3: hashes of the prediction files (before labels)".
  2. Create the tag 'scoring-predictions' on that commit (Releases -> Draft a new release; or tag only).
  3. Then: bash docs/journal_extension/stage3/run_stage3.sh analyze
EOF
  fi
  ;;
analyze)
  [ -f "$PRED/SHA256SUMS" ] || die "no predictions/SHA256SUMS; run 'score' first"
  if [ "$REHEARSAL" != 1 ]; then
    remote_tag scoring-predictions || die "no 'scoring-predictions' tag on GitHub: publish the prediction hashes first (§10.2)"
    cmp -s "$PRED/SHA256SUMS" "$REPO/preregistration/stage3/PREDICTIONS_SHA256SUMS" \
      || die "predictions/SHA256SUMS differs from the copy staged for the public repo"
  fi
  ( cd "$PRED" && shasum -a 256 -c --quiet SHA256SUMS ) || die "a prediction file changed after hashing"
  say "confirmatory analysis (runs once)"
  "$PY" training/run_analysis.py --pred "$PRED/primary" --pred-zero "$PRED/zero_fill" --pred-8bit "$PRED/input_8bit" \
      --build "$BUILD" --original20-labels "$O20LABELS" --out "$OUT/analysis"
  if [ -f training/exploratory_analysis.py ]; then
    say "exploratory analyses (§9.4)"
    "$PY" training/exploratory_analysis.py --pred-dir "$PRED" --build "$BUILD" --original20-labels "$O20LABELS" \
        --out "$OUT/analysis_exploratory"
  else
    echo "training/exploratory_analysis.py not written yet: §9.4 analyses pending"
  fi
  say "cohort statistics vs augmentation ranges (§9.4)"
  "$PY" training/cohort_stats.py --build "$BUILD" --out "$OUT/analysis_exploratory/cohort_stats"
  say "manuscript tables and figures"
  MS=docs/manuscript; [ "$REHEARSAL" = 1 ] && MS="$OUT/manuscript"
  SYN=docs/journal_extension/results/synthetic_dedup.json
  "$PY" training/make_tables.py --analysis "$OUT/analysis" --exploratory "$OUT/analysis_exploratory" \
      $( [ -f "$SYN" ] && echo --synthetic "$SYN" ) --out "$MS"
  echo; echo "results: $OUT/analysis/results.md"
  ;;
*)
  sed -n 2,24p "$0"; exit 1 ;;
esac
