#!/usr/bin/env bash
# RESUME copy (2026-11-17, watchdog): identical to run_rehearsal.sh except that a pass whose
# SHA256SUMS already exists is kept, not rescored. Started only by cloud/overnight_watchdog.py.
# Stage 3 rehearsal on SIMULATED patterns only (2026-11-16). Run from JAC/:
#   caffeinate -i bash docs/journal_extension/amendmentA/stage3_rehearsal/run_rehearsal.sh
#
# No measured pattern is read: sim_cohort/ holds the 189 simulated files of the Nov 12 dry run
# (cohort/tests/synth.py mock downloads), listed 1,759 times; sim_original20/ holds 20 of them
# renamed, to exercise --original20-dir. The real cohort, the original 20 (Exp_data) and every
# label file are never opened (§5.2, §10).
#
# 1. Waits until P2's pull is verified DONE with the four seed-4 runs (D-36), checking every 60 s,
#    and starts at once (2026-11-16: no fixed hour, so the Mac is not idle). Optional START_UTC adds
#    an earliest start time.
# 2. Merges the three pods' verified runs into training/output (cloud/pull_journal.sh --merge).
# 3. Checks each of the 55 tags in training/prereg_models.csv maps to exactly one checkpoint.
# 4. Pass A and pass B: every model, MPS, fp32. Pass C: every model on CPU.
#    progress.json is rewritten after each scored model (read by cloud/eta_report.py).
# 5. Compares A with B (bit-identical?) and A with C (same top-5?), times each model, and writes
#    summary.json for Amendment A item (f). Notifies (bell + macOS notification) at the end or on
#    any failure.
set -uo pipefail
cd "$(dirname "$0")/../../../.."   # JAC/
R=docs/journal_extension/amendmentA/stage3_rehearsal
MANIFEST="$R/sim_cohort/manifest.csv"; MODELS=training/prereg_models.csv
# TEST=1: no wait, no merge, no map check; 60 patterns, 2 frozen ONCON models; output in $R/test_run
if [ "${TEST:-0}" = "1" ]; then
  T="$R/test_run"; rm -rf "$T"; mkdir -p "$T"
  head -61 "$MANIFEST" | sed 's#,patterns/#,../sim_cohort/patterns/#' > "$T/manifest.csv"; MANIFEST="$T/manifest.csv"
  awk -F, 'NR==1 || $5=="psclean521_fold0" || $5=="psaug521_fold1"' training/prereg_models.csv > "$T/models.csv"; MODELS="$T/models.csv"
  R="$T"
fi
START_UTC="${START_UTC:-}"
PY=.venv/bin/python
LOG="$R/rehearsal.log"; ORIG20=docs/journal_extension/amendmentA/stage3_rehearsal/sim_original20
log () { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
notify () { printf '\a'; osascript -e "display notification \"$*\" with title \"Stage 3 rehearsal\" sound name \"Glass\"" >/dev/null 2>&1 || true; }
fail () { log "FAILED: $*"; notify "FAILED: $*"; exit 1; }

p2_seed4_done () {
  bash cloud/pull_journal.sh --verify "${P2NAME:-P2}" >/dev/null 2>&1 || return 1
  P2NAME="${P2NAME:-P2}" python3 - <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(f"training/output/journal_pull/{os.environ['P2NAME']}/journal_manifest.jsonl")]
ok = {r["tag"] for r in rows if r["status"] == "ok"}
need = {f"abl_no_{e}_s4" for e in ("background", "noise", "texture", "zero_shift")}
sys.exit(0 if need <= ok else 1)
PY
}

if [ "${TEST:-0}" != "1" ]; then
start_s=0; [ -n "$START_UTC" ] && start_s=$(date -j -u -f %Y-%m-%dT%H:%M:%SZ "$START_UTC" +%s)
log "waiting for P2's seed-4 runs to be verified on this Mac${START_UTC:+ (and for $START_UTC)}"
printf '{"stage":"waiting for P2","since":"%s"}\n' "$(date -u +%FT%TZ)" > "$R/progress.json"
while :; do
  if [ "$(date +%s)" -ge "$start_s" ] && p2_seed4_done; then break; fi
  sleep "${POLL_S:-60}"
done
log "P2 verified with all four seed-4 runs; starting"
[ "${TRIGGER_TEST:-0}" = "1" ] && exit 0   # test of the wait loop only (P2NAME points at a stub)

free_gb=$(df -Pk . | awk 'NR==2 {printf "%d", $4/1048576}')
[ "$free_gb" -ge 8 ] || fail "only ${free_gb} GB free; need 8 GB for the merge and the predictions"

log "merge"
printf '{"stage":"merging","since":"%s"}\n' "$(date -u +%FT%TZ)" > "$R/progress.json"
bash cloud/pull_journal.sh --merge 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "merge reported errors (see $LOG)"

log "checkpoint map"
python3 - <<'PY' 2>&1 | tee -a "$LOG"
import csv, sys
from pathlib import Path
d = Path("training/output/checkpoints"); bad = []
rows = list(csv.DictReader(open("training/prereg_models.csv")))
for r in rows:
    t = r["tag"]; suf = ".pt" if t.endswith("_bestalt") else "_best.pt"
    hits = [h.name for h in d.glob(f"*_{t}{suf}") if "_attempt" not in h.name]
    if len(hits) != 1: bad.append((t, hits))
print(f"{len(rows) - len(bad)} of {len(rows)} tags map to exactly one checkpoint")
for b in bad: print("  !!", b)
sys.exit(1 if bad else 0)
PY
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "some registered models have no unique checkpoint (see $LOG)"
fi

score () {   # $1 pass name  $2 device  $3 models csv
  local out="$R/pass_$1"
  if [ -f "$out/SHA256SUMS" ] && [ -f "$R/pass_$1.timing" ]; then log "pass $1 already complete; kept"; return; fi
  rm -rf "$out"
  log "pass $1 on $2 ($(($(wc -l < "$3") - 1)) models)"
  local t0 n=0 total; t0=$(date +%s); total=$(($(wc -l < "$3") - 1))
  echo "$(date +%s) START" > "$R/pass_$1.timing"
  "$PY" -u training/score_cohort.py --manifest "$MANIFEST" --original20-dir "$ORIG20" \
      --checkpoint-dir training/output/checkpoints --models "$3" --out "$out" --device "$2" 2>&1 \
    | while IFS= read -r line; do
        now=$(date +%s); echo "$now $line"
        case "$line" in scored\ *) n=$((n + 1))
          printf '{"stage":"pass %s","device":"%s","done":%d,"total":%d,"t0":%d,"now":%d}\n' \
                 "$1" "$2" "$n" "$total" "$t0" "$now" > "$R/progress.json";; esac
      done >> "$R/pass_$1.timing"
  [ -f "$out/SHA256SUMS" ] || fail "pass $1 did not finish (see $R/pass_$1.timing)"
  log "pass $1 done in $(( ($(date +%s) - t0) / 60 )) min"
}

score A mps "$MODELS"
score B mps "$MODELS"
score C cpu "$MODELS"

log "compare"
"$PY" - "$R" <<'PY' 2>&1 | tee -a "$LOG"
import csv, json, sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1])
def sums(p):
    return {l.split()[1]: l.split()[0] for l in (R / p / "SHA256SUMS").read_text().split("\n") if l and "run.json" not in l}
a, b = sums("pass_A"), sums("pass_B")
run = json.loads((R / "pass_A/run.json").read_text())
def per_model(p):
    lines = [l.split(" ", 1) for l in (R / p).read_text().splitlines()]
    t = [(int(s), m) for s, m in lines if m.startswith("scored ")]
    starts = [int(lines[0][0])] + [s for s, _ in t[:-1]]   # line 0 is the START marker
    return {m.split()[1]: s - s0 for (s, m), s0 in zip(t, starts)}
tA = per_model("pass_A.timing")
cmp_c = {}
for f in sorted((R / "pass_C").glob("*.csv")):
    tag = f.stem
    pa = np.load(R / "pass_A" / f"{tag}.softmax.npy"); pc = np.load(R / "pass_C" / f"{tag}.softmax.npy")
    ra = list(csv.reader(open(R / "pass_A" / f.name)))[1:]; rc = list(csv.reader(open(f)))[1:]
    cmp_c[tag] = {"top5_identical": sum(x == y for x, y in zip(ra, rc)), "n": len(ra),
                  "max_abs_softmax_diff": float(np.abs(pa - pc).max())}
summary = {
    "data": "SIMULATED patterns only (no measured data): 189 dry-run files listed 1,759 times + 20 simulated stand-ins",
    "n_patterns": run["n_patterns"], "parse_failures": len(run["parse_failures"]),
    "models_scored": len(run["models"]), "missing_checkpoints": run["missing_checkpoints"],
    "device": run["device"], "precision": run["precision"], "torch": run["torch"], "python": run["python"],
    "mps_repeat_bit_identical": a == b,
    "mps_repeat_files_differing": sorted(k for k in a if a.get(k) != b.get(k)),
    "mps_vs_cpu_all_top5_identical": all(v["top5_identical"] == v["n"] for v in cmp_c.values()),
    "mps_vs_cpu_models": len(cmp_c),
    "mps_vs_cpu_max_abs_softmax_diff": max((v["max_abs_softmax_diff"] for v in cmp_c.values()), default=None),
    "mps_vs_cpu": cmp_c,
    "seconds_per_model_pass_A": tA, "pass_A_total_min": round(sum(tA.values()) / 60, 1),
}
(R / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k not in ("seconds_per_model_pass_A", "mps_vs_cpu")}, indent=2))
PY
printf '{"stage":"finished","since":"%s"}\n' "$(date -u +%FT%TZ)" > "$R/progress.json"
log "finished; summary in $R/summary.json"
notify "finished: see summary.json"
