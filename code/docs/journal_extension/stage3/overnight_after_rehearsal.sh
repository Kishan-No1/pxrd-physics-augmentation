#!/usr/bin/env bash
# Runs after the Stage 3 device rehearsal finishes (night of 2026-11-16, D-39). Run from JAC/:
#   caffeinate -i bash docs/journal_extension/stage3/overnight_after_rehearsal.sh
# Simulated patterns and synthetic data only; no measured pattern, no label.
#  1. waits for stage3_rehearsal/progress.json to say "finished" (stops if rehearsal.log says FAILED);
#  2. Stage 3 test with all 55 merged checkpoints: run_stage3.sh score + analyze with REHEARSAL=1 on the
#     simulated mock cohort (amendmentA/mock), into stage3/rehearsal_55/;
#  3. §9.3 synthetic test, full and deduplicated, for all 55 models, with full-test device checks for
#     one 1D model and one pod-trained Swin-T model -> docs/journal_extension/results/synthetic_dedup.json;
#  4. Amendment A pre-check: prepare_amendmentA.py collect + check into amendmentA/bundle_precheck/
#     (the real bundle is collected on Nov 19 after the final build).
# Each step's output goes to stage3/overnight.log; a macOS notification at the end or on failure.
set -uo pipefail
cd "$(dirname "$0")/../../.."
R=docs/journal_extension/amendmentA/stage3_rehearsal
D=docs/journal_extension/stage3
M=docs/journal_extension/amendmentA/mock
LOG=$D/overnight.log
PY=.venv/bin/python
log () { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
notify () { printf '\a'; osascript -e "display notification \"$*\" with title \"PXRD overnight\" sound name \"Glass\"" >/dev/null 2>&1 || true; }

# Test switches (sandbox rehearsal of this chain, 2026-11-16): SKIP_WAIT=1 skips step 1's wait;
# DEDUP_EXTRA replaces the full-test device checks.
DEDUP_EXTRA="${DEDUP_EXTRA:---check-full cnn1d_clean_fold0_s0 psaug521_fold0_s3}"
log "waiting for the device rehearsal to finish"
while [ "${SKIP_WAIT:-0}" != 1 ]; do
  grep -q '"stage":"finished"' "$R/progress.json" 2>/dev/null && break
  if grep -q "FAILED" "$R/rehearsal.log" 2>/dev/null; then
    log "device rehearsal FAILED; nothing else run"; notify "rehearsal FAILED: nothing else run"; exit 1
  fi
  sleep 60
done
log "device rehearsal finished; starting"
FAILS=0

log "1/3 Stage 3 test with all 55 checkpoints (simulated cohort)"
OUT=$D/rehearsal_55
if [ -e "$OUT" ]; then log "  $OUT exists; skipped"; else
  export REHEARSAL=1 BUILD=$M/sim_build EXPL=$OUT/no_exploratory O20DIR=$M/sim_original20 O20LABELS=$M/sim_original20_labels.csv OUT
  { bash $D/run_stage3.sh score && bash $D/run_stage3.sh analyze; } >> "$LOG" 2>&1 || { log "  FAILED (see above)"; FAILS=$((FAILS+1)); }
  "$PY" - "$OUT" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path
o = Path(sys.argv[1]) / "predictions"
for d in sorted(p for p in o.iterdir() if p.is_dir()):
    r = json.loads((d / "run.json").read_text())
    print(f"  {d.name}: models {len(r['models'])}, missing {len(r['missing_checkpoints'])}, parse failures {len(r['parse_failures'])}, device {r['device']}")
PY
  unset REHEARSAL BUILD EXPL O20DIR O20LABELS OUT
fi

log "2/3 synthetic test, full and deduplicated, 55 models"
SYN=docs/journal_extension/results/synthetic_dedup.json
if [ -e "$SYN" ]; then log "  $SYN exists; skipped"; else
  "$PY" training/synthetic_dedup.py --out "$SYN" $DEDUP_EXTRA 2>&1 | grep -v Warning | tee -a "$LOG" \
    || { log "  FAILED"; FAILS=$((FAILS+1)); }
  "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); m=d['models']; print('  scored', sum('dedup_top5' in v for v in m.values()), 'of', len(m), '; missing', [k for k,v in m.items() if 'missing' in v])" "$SYN" 2>&1 | tee -a "$LOG"
fi

log "3/3 Amendment A pre-check (bundle_precheck; the real bundle comes after the Nov 19 build)"
PREP_BUNDLE=docs/journal_extension/amendmentA/bundle_precheck "$PY" docs/journal_extension/amendmentA/prepare_amendmentA.py collect >> "$LOG" 2>&1 \
  || { log "  collect FAILED"; FAILS=$((FAILS+1)); }
PREP_BUNDLE=docs/journal_extension/amendmentA/bundle_precheck "$PY" docs/journal_extension/amendmentA/prepare_amendmentA.py check 2>&1 | tee -a "$LOG"
log "  (expected NOT READY items before Nov 19: provisional build, §12 rows, staging, <DATE>)"

log "done; $FAILS step(s) failed"
notify "overnight checks done; $FAILS failed (see stage3/overnight.log)"
