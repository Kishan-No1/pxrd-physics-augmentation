#!/usr/bin/env python3
"""Overnight watchdog for the Stage 3 device rehearsal and the checks that follow it (2026-11-17, D-40/D-37).

Keeps the two simulated-data jobs going until docs/journal_extension/stage3/overnight.log says "done"
with 0 failed steps (or the retry budget is spent), checking every 2 minutes. Runs detached
(nohup caffeinate), so it does not depend on the Claude app. Simulated patterns only: it starts
nothing that reads measured data, a label, or Exp_data, and never edits code.

Rules
- Rehearsal (run_rehearsal*.sh) not running, not finished: it FAILED or died. Up to 2 resumes with
  run_rehearsal_resume.sh, which keeps any pass whose SHA256SUMS already exists. If the old
  overnight chain is still waiting it is stopped first (it would quit on the old FAILED line
  anyway); the chain is started afresh once the rehearsal finishes.
- Rehearsal finished and overnight chain not running and not done: start it with SKIP_WAIT=1.
- Chain died mid-step, or ended "done; N step(s) failed" with N > 0: move the failed or partial
  step's output aside (renamed *_failed_<UTC>, never deleted) and rerun the chain once with
  SKIP_WAIT=1. Steps whose output exists are skipped by the chain itself.
- Every action and give-up is logged to overnight_logs/watchdog.log; alerts start with "!!!"
  and raise a macOS notification. Stop it with: pkill -f overnight_watchdog
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

JAC = Path(__file__).resolve().parent.parent
D = JAC / "docs/journal_extension"
R = D / "amendmentA/stage3_rehearsal"
S3 = D / "stage3"
LOGS = D / "overnight_logs"
WLOG = LOGS / "watchdog.log"
OVLOG = S3 / "overnight.log"
STATE = LOGS / "watchdog_state.json"
MAX_REH, MAX_OV, POLL = 2, 1, 120


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(WLOG, "a") as f:
        f.write(line + "\n")
    if msg.startswith("!!!"):
        subprocess.run(["osascript", "-e", f'display notification "{msg[4:80]}" with title "PXRD watchdog" sound name "Glass"'],
                       capture_output=True)


def running(pattern: str) -> bool:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def progress_stage() -> str:
    try:
        return json.loads((R / "progress.json").read_text()).get("stage", "")
    except Exception:
        return ""


def ov_text() -> str:
    return OVLOG.read_text() if OVLOG.exists() else ""


def last_ov_run(text: str) -> str:
    """Text of the latest chain run (from its last 'device rehearsal finished; starting' line)."""
    i = text.rfind("device rehearsal finished; starting")
    return text[i:] if i >= 0 else ""


def detach(cmd: str, out: str, env: str = "") -> None:
    subprocess.run(["bash", "-c", f"cd '{JAC}' && ( {env} nohup caffeinate -i {cmd} >> '{LOGS / out}' 2>&1 & )"])


def move_aside(p: Path) -> None:
    if p.exists():
        dst = p.with_name(f"{p.name}_failed_{now().replace(':', '')}")
        p.rename(dst)
        log(f"moved partial output aside: {p.relative_to(JAC)} -> {dst.name}")


def load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {"reh_resumes": 0, "ov_reruns": 0}


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st))


def main() -> None:
    st = load()
    log(f"watchdog started (pid {subprocess.os.getpid()}); state {st}")
    quiet = 0
    while True:
        text = ov_text()
        run = last_ov_run(text)
        m = re.search(r"done; (\d+) step\(s\) failed", run)
        reh_alive = running("stage3_rehearsal/run_rehearsal")
        ov_alive = running("stage3/overnight_after_rehearsal.sh")
        stage = progress_stage()

        if m and int(m.group(1)) == 0:
            log("overnight chain done with 0 failed steps; watchdog exiting")
            return

        if stage != "finished":
            if not reh_alive:
                if st["reh_resumes"] >= MAX_REH:
                    log(f"!!! rehearsal stopped again after {MAX_REH} resumes; giving up (see rehearsal.log)")
                    return
                if ov_alive:
                    subprocess.run(["pkill", "-f", "stage3/overnight_after_rehearsal.sh"])
                    log("stopped the waiting overnight chain (restarted after the rehearsal finishes)")
                st["reh_resumes"] += 1
                save(st)
                log(f"!!! rehearsal not running at stage '{stage}'; resume {st['reh_resumes']}/{MAX_REH}")
                detach("bash docs/journal_extension/amendmentA/stage3_rehearsal/run_rehearsal_resume.sh", "rehearsal.out")
                time.sleep(30)
        else:
            if not ov_alive:
                failed_steps = []
                if m:   # chain finished with failures
                    failed_steps = [k for k, pat in (("1", r"1/3[\s\S]*?FAILED[\s\S]*?2/3"), ("2", r"2/3[\s\S]*?FAILED[\s\S]*?3/3"),
                                                     ("3", r"3/3[\s\S]*?collect FAILED")) if re.search(pat, run)]
                elif run:   # chain started but died mid-step: the last step it began is partial
                    begun = re.findall(r"\] ([123])/3 ", run)
                    failed_steps = begun[-1:] if begun else []
                if run or not text.strip() or "device rehearsal finished" not in text:
                    if run and st["ov_reruns"] >= MAX_OV:
                        log(f"!!! overnight chain incomplete after {MAX_OV} rerun(s) (steps {failed_steps}); giving up")
                        return
                    for k in failed_steps:
                        if k == "1":
                            move_aside(S3 / "rehearsal_55")
                        elif k == "2":
                            move_aside(D / "results/synthetic_dedup.json")
                        elif k == "3":
                            move_aside(D / "amendmentA/bundle_precheck")
                    if run:
                        st["ov_reruns"] += 1
                        save(st)
                    log(f"{'!!! ' if run else ''}starting overnight chain (SKIP_WAIT=1){' rerun ' + str(st['ov_reruns']) + ', failed steps ' + str(failed_steps) if run else ''}")
                    detach("bash docs/journal_extension/stage3/overnight_after_rehearsal.sh", "overnight.out", "SKIP_WAIT=1")
                    time.sleep(30)

        quiet += 1
        if quiet % 15 == 0:   # every ~30 min
            log(f"ok: rehearsal stage '{progress_stage()}', rehearsal running {running('stage3_rehearsal/run_rehearsal')}, "
                f"chain running {running('stage3/overnight_after_rehearsal.sh')}")
        time.sleep(POLL)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # never die silently
        log(f"!!! watchdog crashed: {exc!r}")
        sys.exit(1)
