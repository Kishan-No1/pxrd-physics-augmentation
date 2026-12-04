#!/usr/bin/env bash
# Pod-side guard around cloud/run_journal.sh, so that no rented hour is wasted.
#
#   cd /workspace/cod && nohup bash cloud/pod_guard.sh A C > guard.log 2>&1 &
#   cd /workspace/cod && SEEDS_B="1 2" nohup bash cloud/pod_guard.sh B > guard.log 2>&1 &
#
# Written 2026-11-13 (D-32) from the conference runs' failures (cod/MANUSCRIPT_NOTES.md
# sections 11, 12.6, 13.3, 15). It changes nothing in run_journal.sh, which the
# pre-registration hash-locks. It adds only the operational safety net:
#
#   1. Preflight, before any paid hour is spent on training: the pod can stop itself
#      (pod id, pod-scoped API key and runpodctl or the API all checked), enough
#      disk, setup_instance.sh has re-rooted the fold table, run_journal's own
#      GPU and measured-data checks pass, and the exact runs are printed.
#   2. Interrupted attempts: a checkpoint left without a result (pod stopped, credit
#      ran out, host lost) is moved to checkpoints/interrupted/ and hashed into the
#      manifest as status "interrupted" before the run starts again.
#   3. Stall watchdog: if no log under training/output/logs grows for STALL_MIN
#      minutes, the hung train.py or generator process is killed. run_journal.sh
#      then handles it as the technical failure it is (one restart, same seed).
#   4. Optional hard cap: MAX_HOURS > 0 ends the work after that many hours.
#   5. Auto-stop: however the work ends (done, failed, killed, capped), the pod is
#      stopped GRACE_S seconds later. `touch NO_STOP` in the repo root cancels it.
#      The stop tries `runpodctl pod stop`, then the legacy `runpodctl stop pod`,
#      then the RunPod API. Stopping keeps /workspace; the GPU stops billing.
#
# Env: SEEDS_B, EFFECTS, WORKERS, etc. pass through to run_journal.sh.
#      STALL_MIN (25), GRACE_S (300), MAX_HOURS (0 = off), MIN_FREE_GB (35),
#      ALLOW_NO_AUTOSTOP (0), SMOKE (0; laptop test, needs SMOKE_DIR, never stops).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="${PY:-python3}"
SMOKE="${SMOKE:-0}"
STALL_MIN="${STALL_MIN:-25}"
GRACE_S="${GRACE_S:-300}"
MAX_HOURS="${MAX_HOURS:-0}"
MIN_FREE_GB="${MIN_FREE_GB:-35}"
ALLOW_NO_AUTOSTOP="${ALLOW_NO_AUTOSTOP:-0}"
WATCH_EVERY="${WATCH_EVERY:-60}"
export PY SMOKE

if [ "$#" -eq 0 ]; then echo "usage: pod_guard.sh GROUP [GROUP ...]   (GROUP = A, B or C)"; exit 1; fi
for g in "$@"; do
  case "$g" in A|B|C) ;; *) echo "FATAL: unknown group '$g' (A, B or C)"; exit 1 ;; esac
done
# run_journal.sh reads SEEDS_B with ${SEEDS_B:-1 2 3 4}: an EMPTY value silently means
# all four seeds. Refuse it, so a typo cannot launch 24 runs instead of none.
if [ "${SEEDS_B+set}" = "set" ] && [ -z "${SEEDS_B// /}" ]; then
  echo "FATAL: SEEDS_B is set but empty; run_journal.sh would run all four seeds. Unset it or give seeds."; exit 1
fi

if [ "$SMOKE" = "1" ]; then
  SMOKE_DIR="${SMOKE_DIR:?SMOKE=1 needs SMOKE_DIR}"; export SMOKE_DIR
  OUT="$SMOKE_DIR/output"; PREFIX="smoke_"
else
  OUT=training/output; PREFIX=""
fi
LOGDIR="$OUT/logs"; CKPT="$OUT/checkpoints"; MANIFEST="$OUT/journal_manifest.jsonl"
STATUS="$OUT/guard_status.txt"
mkdir -p "$LOGDIR" "$CKPT"
STARTED=$(date +%s)
say () { echo "[guard $(date -u +%H:%M:%SZ)] $*"; }
status () { printf '%s utc=%s %s\n' "$1" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${2:-}" >> "$STATUS"; }

# ------------------------------------------------------------ pod identity ---
from_pid1 () { { tr '\0' '\n' < /proc/1/environ; } 2>/dev/null | sed -n "s/^$1=//p" | head -1; }
POD="${RUNPOD_POD_ID:-$(from_pid1 RUNPOD_POD_ID)}"
KEY="${RUNPOD_API_KEY:-$(from_pid1 RUNPOD_API_KEY)}"

api () {   # $1 GraphQL query; prints the response
  # The pod-scoped key works only as a Bearer header; RunPod rejects it as ?api_key= (found on P1, 2026-11-15).
  curl -s -m 20 -X POST "https://api.runpod.io/graphql" -H "Authorization: Bearer $KEY" \
       -H 'Content-Type: application/json' -d "{\"query\":\"$1\"}" 2>/dev/null
}

can_control_pod () {
  [ -n "$POD" ] && [ -n "$KEY" ] || return 1
  if command -v runpodctl >/dev/null 2>&1; then
    RUNPOD_API_KEY="$KEY" runpodctl pod get "$POD" >/dev/null 2>&1 && { echo "runpodctl (pod get)"; return 0; }
    RUNPOD_API_KEY="$KEY" runpodctl get pod "$POD" >/dev/null 2>&1 && { echo "runpodctl (legacy get pod)"; return 0; }
  fi
  command -v curl >/dev/null 2>&1 && api "query{pod(input:{podId:\\\"$POD\\\"}){id desiredStatus}}" | grep -q "\"$POD\"" \
    && { echo "RunPod API"; return 0; }
  return 1
}

stop_pod () {
  if [ "$SMOKE" = "1" ]; then say "SMOKE: would stop the pod now (not stopping)"; status STOP_SKIPPED smoke; return 0; fi
  if [ -e NO_STOP ]; then say "NO_STOP file present: leaving the pod running. Stop it yourself."; status STOP_CANCELLED; return 0; fi
  sync
  status STOPPING "pod=$POD"
  say "stopping pod $POD"
  if command -v runpodctl >/dev/null 2>&1; then
    RUNPOD_API_KEY="$KEY" runpodctl pod stop "$POD" && sleep 60
    RUNPOD_API_KEY="$KEY" runpodctl stop pod "$POD" && sleep 60
  fi
  api "mutation{podStop(input:{podId:\\\"$POD\\\"}){id desiredStatus}}" >/dev/null && sleep 60
  say "WARNING: the pod is still running after every stop method. Stop it from the RunPod console NOW."
  status STOP_FAILED
}

# ---------------------------------------------------------------- preflight ---
say "preflight: groups $* | SEEDS_B=${SEEDS_B:-1 2 3 4 (default)} | SMOKE=$SMOKE"
: > "$STATUS"; status PREFLIGHT "groups=$*"
if [ "$SMOKE" != "1" ]; then
  case "$(pwd)" in /workspace/*) ;; *) echo "FATAL: run from under /workspace (the container disk is wiped on stop)"; exit 1 ;; esac
  if how=$(can_control_pod); then
    say "auto-stop: pod $POD can be stopped via $how"
  elif [ "$ALLOW_NO_AUTOSTOP" = "1" ]; then
    say "WARNING: cannot verify auto-stop (ALLOW_NO_AUTOSTOP=1). You must stop this pod by hand."
  else
    echo "FATAL: this pod cannot verify that it can stop itself (pod id '${POD:-none}', key ${KEY:+present}${KEY:-missing})."
    echo "       A finished pod would keep billing. Fix it, or set ALLOW_NO_AUTOSTOP=1 and watch the pod yourself."
    exit 1
  fi
  "$PY" - training/output/folds_papersplit.parquet <<'PY' || exit 1
import os, sys
import pandas as pd
f = pd.read_parquet(sys.argv[1], columns=["png_path"])
p = f["png_path"].iloc[0]
if not os.path.exists(p):
    sys.exit(f"FATAL: fold table not re-rooted for this pod ({p} missing). Run: bash cloud/setup_instance.sh")
print("fold table re-rooted: ok")
PY
fi
cpus=$(command -v nproc >/dev/null && nproc || sysctl -n hw.ncpu 2>/dev/null || echo "?")
free_gb=$(df -Pk . | awk 'NR==2 {printf "%d", $4/1048576}')
say "vCPUs: $cpus | free disk here: ${free_gb} GB"
if [ "$cpus" != "?" ] && [ "$cpus" -lt 8 ] 2>/dev/null; then
  say "WARNING: fewer than 8 vCPUs; PNG decoding may starve the GPU (it bills while idle)"
fi
if [ "$SMOKE" != "1" ] && [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  echo "FATAL: ${free_gb} GB free, need ${MIN_FREE_GB} GB (clean images + two corpora + checkpoints)"; exit 1
fi
GROUP=CHECK bash cloud/run_journal.sh || { echo "FATAL: run_journal.sh CHECK failed (see above)"; exit 1; }

# The runs this pod will do, read back from run_journal.sh's own defaults.
"$PY" - "$OUT" "$PREFIX" "${SEEDS_A:-3 4}" "${SEEDS_B:-1 2 3 4}" \
      "${EFFECTS:-broadening background noise texture zero_shift}" "${SEEDS_C:-0 1 2 3 4}" "$@" <<'PY'
import os, sys
out, prefix, sa, sb, eff, sc, *groups = sys.argv[1:]
tags = []
for g in groups:
    if g == "A":
        for s in sa.split(): tags += [f"psclean521_fold0_s{s}", f"psaug521_fold0_s{s}"]
    if g == "B":
        for s in sb.split():
            tags.append(f"abl_full_s{s}"); tags += [f"abl_no_{e}_s{s}" for e in eff.split()]
    if g == "C":
        for s in sc.split(): tags += [f"cnn1d_clean_fold0_s{s}", f"cnn1d_aug_fold0_s{s}"]
done = [t for t in tags if os.path.exists(os.path.join(out, f"{prefix}result_{t}.json"))]
print(f"[guard] plan: {len(tags)} runs, {len(done)} already finished (skipped), {len(tags)-len(done)} to train")
for t in tags:
    print(f"   {'done ' if t in done else 'to do'}  {t}")
PY

# --------------------------------------------- record interrupted attempts ---
"$PY" - "$CKPT" "$OUT" "$PREFIX" "$MANIFEST" <<'PY'
import hashlib, json, re, sys, time
from pathlib import Path
ckpt, out, prefix, manifest = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
moved = {}
for p in sorted(ckpt.glob("*.pt")):
    m = re.match(r".+?_pretrained(?:True|False)_(.+)_(best|bestalt)\.pt$", p.name)
    if not m or "_attempt" in p.name:
        continue
    full = m.group(1)
    tag = full[len(prefix):] if prefix and full.startswith(prefix) else full
    if (out / f"{prefix}result_{tag}.json").exists():
        continue
    dest = ckpt / "interrupted" / f"{p.stem}_interrupted{stamp}.pt"
    dest.parent.mkdir(exist_ok=True)
    p.rename(dest)
    moved.setdefault(tag, {})[dest.name] = sha(dest)
for tag, cks in moved.items():
    row = {"tag": tag, "attempt": 0, "status": "interrupted", "exit_code": -1,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu": None,
           "checkpoints": cks, "result_json": {},
           "note": "checkpoint found without a result at guard start (pod stopped, credit "
                   "exhausted or host lost mid-run); moved to checkpoints/interrupted/; "
                   "the run starts again from scratch, same seed"}
    with open(manifest, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[guard] interrupted attempt recorded: {tag} ({len(cks)} checkpoint(s))")
if not moved:
    print("[guard] no interrupted attempts to record")
PY

# ----------------------------------------------------------------- watchdog ---
newest_log_age_min () {
  "$PY" - "$LOGDIR" <<'PY'
import os, sys, time
d = sys.argv[1]
ts = [os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d)] if os.path.isdir(d) else []
print(int((time.time() - max(ts)) // 60) if ts else 0)
PY
}
WORK_RE='training/train\.py|generate_augmented_radial_images\.py|build_augmented_folds\.py'

watchdog () {
  local age kills=0
  while sleep "$WATCH_EVERY"; do
    if [ "$MAX_HOURS" != "0" ]; then
      if [ $(( $(date +%s) - STARTED )) -ge $(( MAX_HOURS * 3600 )) ]; then
        say "MAX_HOURS=$MAX_HOURS reached: ending the work"; status CAPPED
        pkill -TERM -f run_journal.sh; pkill -TERM -f "$WORK_RE"; return
      fi
    fi
    age=$(newest_log_age_min)
    [ "${age:-0}" -lt "$STALL_MIN" ] && continue
    if pgrep -f "$WORK_RE" >/dev/null; then
      kills=$((kills+1))
      say "STALL: no log output for ${age} min; killing the hung process (stall $kills)"
      status STALL "age_min=$age kill=$kills"
      echo "[guard $(date -u +%H:%M:%SZ)] STALL: killed after ${age} min without log output" >> "$LOGDIR/${PREFIX}guard_stalls.log"
      pkill -TERM -f "$WORK_RE"; sleep 60; pkill -KILL -f "$WORK_RE"
    else
      # Nothing is training or generating and nothing has logged for STALL_MIN:
      # the queue itself is stuck. End it; the pod then stops.
      say "STALL: the queue has been silent for ${age} min with nothing running; ending it"
      status STALL_QUEUE "age_min=$age"
      pkill -TERM -f run_journal.sh; return
    fi
  done
}

# -------------------------------------------------------------------- run ---
WATCHDOG_PID=""
finish () {
  local rc=$?
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null
  say "work ended (exit $rc) after $(( ($(date +%s) - STARTED) / 60 )) min"
  status DONE "exit=$rc minutes=$(( ($(date +%s) - STARTED) / 60 ))"
  if [ "$SMOKE" != "1" ]; then
    say "stopping the pod in ${GRACE_S}s. Cancel with: touch $(pwd)/NO_STOP"
    sleep "$GRACE_S"
  fi
  stop_pod
}
trap finish EXIT
trap 'say "guard received a stop signal"; exit 143' TERM INT HUP

watchdog & WATCHDOG_PID=$!
RC=0
for g in "$@"; do
  say "=== group $g ==="; status RUNNING "group=$g"
  GROUP="$g" SHUTDOWN_WHEN_DONE=0 bash cloud/run_journal.sh 2>&1 | tee -a "$LOGDIR/${PREFIX}journal_$g.log"
  rc=${PIPESTATUS[0]}
  say "group $g exit $rc"
  [ "$rc" -ne 0 ] && RC=$rc
done
exit "$RC"
