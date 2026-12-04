#!/usr/bin/env bash
# Laptop side: pull each pod's results every few minutes and verify them, so an
# abrupt end (credit exhausted, host lost, pod stopped) costs at most the run in
# flight, and you know exactly when a pod can be terminated.
#
#   bash cloud/pull_journal.sh P1 root@<HOST> <PORT>          # loop until that pod is done
#   ONCE=1 bash cloud/pull_journal.sh P1 root@<HOST> <PORT>   # one pull + verify
#   bash cloud/pull_journal.sh --verify P1                    # verify what is already here
#   bash cloud/pull_journal.sh --merge                        # copy verified runs into training/output
#
# Written 2026-11-13 (D-32). Each pod goes to its own staging folder,
# training/output/journal_pull/<NAME>/, so nothing local is overwritten: not the
# fold tables (conference lesson, MANUSCRIPT_NOTES 14.6) and not the frozen ONCON
# checkpoints cloned into training/output/checkpoints. Only results, logs, the
# manifest, the guard status and checkpoints are pulled; never *.parquet or *.npy.
# Keep the laptop awake while it runs: caffeinate -i bash cloud/pull_journal.sh ...
# Since 2026-11-15 the loop also restarts a dead guard (guard_cmd.sh on the pod) and, after the
# work ends, keeps watching until the pod is unreachable (stopped); it alerts (bell + macOS
# notification) when a pod is still up 15 min after the work ended, or is lost mid-work.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO"
STAGE=training/output/journal_pull
PY=python3
# The key registered in RunPod is ~/.ssh/id_ed25519_runpod, not the default id_ed25519 (2026-11-15).
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}"
KEYOPT=""; [ -f "$SSH_KEY" ] && KEYOPT="-i $SSH_KEY -o IdentitiesOnly=yes"

verify () {   # $1 pod name; prints a summary; exit 0 only if the pod is DONE and fully verified
  "$PY" - "$STAGE/$1" <<'PY'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1]); man = d / "journal_manifest.jsonl"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
rows = [json.loads(l) for l in open(man)] if man.exists() else []
ok = [r for r in rows if r["status"] == "ok"]
bad = [f'{r["tag"]}#{r["attempt"]}:{r["status"]}' for r in rows if r["status"] != "ok"]
problems = []
for r in rows:
    for name, h in {**r["checkpoints"], **r["result_json"]}.items():
        sub = "checkpoints" if name.endswith(".pt") else "."
        p = d / sub / name
        if r["status"] == "interrupted":
            p = d / "checkpoints" / "interrupted" / name
        if not p.exists():
            problems.append(f"missing {name}")
        elif sha(p) != h:
            problems.append(f"hash differs {name}")
status = (d / "guard_status.txt").read_text().strip().splitlines() if (d / "guard_status.txt").exists() else []
last = status[-1] if status else "no guard status yet"
# Done only if a DONE line follows the latest PREFLIGHT: a guard started again later (a restart,
# or the D-36 seed-4 chain on P2, 2026-11-16) means more work is coming.
last_pre = max((i for i, l in enumerate(status) if l.startswith("PREFLIGHT")), default=-1)
done = any(l.startswith("DONE") for l in status[last_pre + 1:])
print(f"  runs finished: {len(ok)} | other attempts: {len(bad)} {bad if bad else ''}")
print(f"  files verified against the pod manifest: {'all' if not problems else str(len(problems)) + ' problem(s): ' + ', '.join(problems[:4])}")
print(f"  guard: {last}")
sys.exit(0 if done and not problems and rows else 1)
PY
}

pull_once () {   # $1 name $2 remote $3 port $4 remote dir
  mkdir -p "$STAGE/$1"
  rsync -az --no-o --no-g --partial -e "ssh -p $3 -o ConnectTimeout=20 -o BatchMode=yes $KEYOPT" \
        --include='/*result_*.json' --include='/journal_manifest.jsonl' --include='/guard_status.txt' \
        --include='/logs/***' --include='/checkpoints/***' --exclude='*' \
        "$2:$4/training/output/" "$STAGE/$1/" 2>&1 | tail -2
  return "${PIPESTATUS[0]}"
}

if [ "${1:-}" = "--verify" ]; then
  NAME="${2:?usage: --verify NAME}"; echo "== $NAME"; verify "$NAME"; exit $?
fi

if [ "${1:-}" = "--merge" ]; then
  # Copy every verified, finished run into training/output and training/output/checkpoints.
  # Refuses to overwrite a different file; writes one combined manifest with a "pod" field.
  "$PY" - "$STAGE" training/output <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
stage, out = Path(sys.argv[1]), Path(sys.argv[2])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
combined, copied, same, errors = [], 0, 0, []
for pod in sorted(p for p in stage.iterdir() if p.is_dir()):
    man = pod / "journal_manifest.jsonl"
    if not man.exists():
        continue
    for line in open(man):
        r = json.loads(line); r["pod"] = pod.name; combined.append(r)
        if r["status"] != "ok":
            continue
        for name, h in {**r["checkpoints"], **r["result_json"]}.items():
            src = pod / ("checkpoints" if name.endswith(".pt") else ".") / name
            dst = out / ("checkpoints" if name.endswith(".pt") else ".") / name
            if not src.exists() or sha(src) != h:
                errors.append(f"{pod.name}/{name}: not verified, not copied"); continue
            if dst.exists():
                if sha(dst) == h: same += 1
                else: errors.append(f"{dst} exists with different content: not overwritten")
                continue
            shutil.copy2(src, dst); copied += 1
tags = {}
for r in combined:
    if r["status"] == "ok":
        tags.setdefault(r["tag"], []).append(r["pod"])
dups = {t: p for t, p in tags.items() if len(p) > 1}
if dups:
    errors.append(f"same run finished on more than one pod: {dups}")
with open(out / "journal_manifest_all.jsonl", "w") as f:
    for r in combined:
        f.write(json.dumps(r) + "\n")
print(f"copied {copied} file(s), {same} already present and identical; {len(tags)} finished runs; "
      f"manifest rows {len(combined)} -> {out / 'journal_manifest_all.jsonl'}")
for e in errors:
    print("  !!", e)
sys.exit(1 if errors else 0)
PY
  exit $?
fi

NAME="${1:?usage: pull_journal.sh NAME user@host [port] [remote-dir]}"
REMOTE="${2:?usage: pull_journal.sh NAME user@host [port] [remote-dir]}"
PORT="${3:-22}"
DIR="${4:-/workspace/cod}"
# Every 60 s (2026-11-15): the guard stops the pod 5 min after the work ends, so a 300 s loop
# could miss the last pull.
EVERY="${EVERY:-60}"
STOP_WAIT_MIN="${STOP_WAIT_MIN:-15}"   # after DONE: alert if the pod is still up this long
LOST_ALERT="${LOST_ALERT:-10}"         # alert after this many unreachable pulls in a row (work not done)
RESTARTS_MAX="${RESTARTS_MAX:-3}"      # automatic guard restarts allowed (cloud/../guard_cmd.sh on the pod)

rsh () { ssh -n -p "$PORT" -o ConnectTimeout=20 -o BatchMode=yes $KEYOPT "$REMOTE" "$@"; }
alert () {   # terminal bell + macOS notification; never fails
  echo "!!! [$(date +%H:%M)] $NAME: $*"; printf '\a'
  osascript -e "display notification \"$*\" with title \"RunPod $NAME\" sound name \"Sosumi\"" >/dev/null 2>&1 || true
}

echo "pulling $NAME from $REMOTE:$DIR every ${EVERY}s into $STAGE/$NAME (Ctrl-C to stop)"
echo "also: restarts a dead guard (up to $RESTARTS_MAX times), and after the work ends watches until the pod has stopped"
done_at=""; restarts=0; misses=0; lost_alerted=0
while true; do
  stamp=$(date +%H:%M)
  if pull_once "$NAME" "$REMOTE" "$PORT" "$DIR" >/dev/null; then
    reach=1; misses=0; lost_alerted=0; echo "[$stamp] $NAME synced"
  else
    reach=0; misses=$((misses + 1)); echo "[$stamp] $NAME unreachable ($misses in a row); keeping what is here"
  fi

  if verify "$NAME"; then
    if [ -z "$done_at" ]; then
      done_at=$(date +%s)
      echo; echo "*** $NAME: work DONE and every file verified against its manifest. ***"
      echo "*** Watching until the guard has stopped the pod (it waits 5 min, then stops it). ***"
    fi
  elif [ -n "$done_at" ]; then
    done_at=""; echo "[$stamp] $NAME: a new guard started after DONE (more work queued); watching it as before"
  fi

  if [ -n "$done_at" ]; then
    if [ "$reach" = 0 ]; then
      alert "work done and verified; the pod has stopped. Terminate it in the RunPod console (a stopped pod bills for its disk)."
      exit 0
    fi
    last=$(tail -1 "$STAGE/$NAME/guard_status.txt" 2>/dev/null)
    waited=$(( ($(date +%s) - done_at) / 60 ))
    if [ "$waited" -ge "$STOP_WAIT_MIN" ] || echo "$last" | grep -q '^STOP_FAILED\|^STOP_CANCELLED'; then
      alert "work done but the pod is STILL RUNNING after ${waited} min (guard: ${last%% *}). Stop it in the RunPod console NOW."
    fi
  elif [ "$reach" = 1 ]; then
    # Guard health: a container restart or a SIGKILL leaves the pod billing with no guard.
    health=$(rsh "cd $DIR && { pgrep -f '[c]loud/pod_guard.sh' >/dev/null && echo UP || echo DOWN; }; tail -1 training/output/guard_status.txt 2>/dev/null; test -f guard_cmd.sh && echo HAS_CMD")
    if echo "$health" | head -1 | grep -q '^DOWN'; then
      last=$(echo "$health" | sed -n 2p)
      if ! echo "$last" | grep -q '^DONE\|^STOP'; then
        if echo "$health" | grep -q '^HAS_CMD' && [ "$restarts" -lt "$RESTARTS_MAX" ]; then
          restarts=$((restarts + 1))
          rsh "cd $DIR && (setsid bash guard_cmd.sh >> guard.log 2>&1 < /dev/null &); echo restarted" >/dev/null
          alert "the guard was not running (last status: ${last%% *}); restarted it ($restarts of $RESTARTS_MAX). Finished runs are kept."
        else
          alert "the guard is NOT running and was not restarted (last status: ${last%% *}). The pod may be idle and billing: check it now."
        fi
      fi
    fi
  elif [ "$misses" -ge "$LOST_ALERT" ] && [ "$lost_alerted" = 0 ]; then
    lost_alerted=1
    alert "unreachable for $misses pulls before the work finished: stopped, out of credit, or host lost. Check the RunPod console."
  fi

  [ "${ONCE:-0}" = "1" ] && exit 1
  sleep "$EVERY"
done
