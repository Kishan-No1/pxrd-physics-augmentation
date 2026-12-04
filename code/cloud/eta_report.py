#!/usr/bin/env python3
"""Progress and finish-time estimate for P2 (D-36 chain) and the Stage 3 rehearsal (D-37).

    python3 cloud/eta_report.py          # run from JAC/; prints a short report and appends it to
                                         # docs/journal_extension/amendmentA/stage3_rehearsal/progress.log

Read-only, local files only (no SSH): what the P2 pull loop has copied into
training/output/journal_pull/P2/, and the rehearsal's progress.json / rehearsal.log. Written 2026-11-16.

P2's queue: seeds 1-2 (12 runs) then P3's four seed-4 runs (16 in all). Expected case: each remaining run
takes the mean start-to-start cycle measured so far (runs stop at epoch 12, the registered minimum).
Worst case: every remaining run trains 30 epochs.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

P2 = Path("training/output/journal_pull/P2")
RH = Path("docs/journal_extension/amendmentA/stage3_rehearsal")
QUEUE = [f"abl_{a}_s{s}" for s in (1, 2) for a in
         ("full", "no_broadening", "no_background", "no_noise", "no_texture", "no_zero_shift")]
QUEUE += [f"abl_no_{e}_s4" for e in ("background", "noise", "texture", "zero_shift")]
GEN_MIN, STOP_MIN = 11, 6          # corpus build before a run; guard grace + stop
MPS_S_PER_MODEL, CPU_FACTOR, N_MODELS = 65, 2.2, 55   # measured Nov 16 (0.035 s/pattern, 1,779 patterns)
PAC = timezone(timedelta(hours=-8))
now = datetime.now(timezone.utc)


def fmt(t: datetime | None) -> str:
    return "?" if t is None else f"{t:%a %H:%M} UTC ({t.astimezone(PAC):%a %-I:%M %p} Pacific)"


def p2_report() -> tuple[list[str], datetime | None]:
    status = (P2 / "guard_status.txt").read_text().split("\n") if (P2 / "guard_status.txt").exists() else []
    rows = [json.loads(l) for l in open(P2 / "journal_manifest.jsonl")] if (P2 / "journal_manifest.jsonl").exists() else []
    done = {r["tag"] for r in rows if r["status"] == "ok"}
    failed = [f'{r["tag"]}#{r["attempt"]}' for r in rows if r["status"] not in ("ok",)]
    # journal_B.log stamps carry no date. Anchor on P2's first guard start: every guard start
    # empties guard_status.txt (pod_guard.sh preflight), so the D-36 chain erases the original line.
    base = datetime(2026, 11, 15, 21, 54, tzinfo=timezone.utc)
    starts, day, prev = {}, base.date(), None
    for line in (P2 / "logs/journal_B.log").read_text().splitlines():
        m = re.match(r"== (\S+): attempt \d+ \(seed \d+, (\d\d):(\d\d):(\d\d)Z\)", line)
        if not m:
            continue
        t = datetime(day.year, day.month, day.day, int(m[2]), int(m[3]), int(m[4]), tzinfo=timezone.utc)
        if prev and t < prev:
            t += timedelta(days=1); day = t.date()
        starts[m[1]] = prev = t
    order = [t for t in QUEUE if t in starts]
    cycles = [(starts[b] - starts[a]).total_seconds() / 60 for a, b in zip(order, order[1:])]
    cycle = sum(cycles[-6:]) / len(cycles[-6:]) if cycles else 127.0
    train = cycle - GEN_MIN
    n_done = sum(t in done for t in QUEUE)
    current = next((t for t in reversed(order) if t not in done), None)
    left_after = [t for t in QUEUE if t not in done and t != current]
    seed4_started = any(t.endswith("_s4") for t in order)
    extra = 0 if seed4_started else GEN_MIN + STOP_MIN   # chain: grace, then full_s4 rebuilt before its skip
    # Project forward from the current run's start (not from now), so stale data still gives the
    # schedule the pod is following on its own; never earlier than now + 5 min.
    anchor = starts[current] if current else (starts[order[-1]] + timedelta(minutes=train) if order else now)
    state = (f"training {current} (started {fmt(starts[current])})" if current else "building the next corpus")
    rest = len(left_after) if current else len(left_after) - 1
    first = train if current else GEN_MIN + train
    eta = worst = None
    if n_done < len(QUEUE):
        eta = max(anchor + timedelta(minutes=first + rest * cycle + extra + STOP_MIN), now + timedelta(minutes=5))
        w = train / 12 * 30
        worst = max(anchor + timedelta(minutes=(w if current else GEN_MIN + w) + rest * (GEN_MIN + w) + extra + STOP_MIN),
                    now + timedelta(minutes=5))
    newest = max((p.stat().st_mtime for p in P2.rglob("*") if p.is_file()), default=0)
    as_of = datetime.fromtimestamp(newest, timezone.utc)
    stale = (now - as_of).total_seconds() / 60
    lines = [f"P2: {n_done}/{len(QUEUE)} runs done{' (failed attempts: ' + ', '.join(failed) + ')' if failed else ''}; "
             f"{state}; {cycle:.0f} min per run; last status: {(status[-2] if len(status) > 1 else '?').split(' utc')[0]}",
             f"P2 data as of {fmt(as_of)}" + (f"  !! {stale:.0f} min old: pulls not reaching the pod" if stale > 15 else ""),
             f"P2 expected DONE: {fmt(eta) if eta else 'done'}" + (f"; worst case {fmt(worst)}" if worst else "")]
    return lines, eta


def rehearsal_report(p2_eta: datetime | None) -> list[str]:
    prog = json.loads((RH / "progress.json").read_text()) if (RH / "progress.json").exists() else {"stage": "not started"}
    st = prog.get("stage", "?")
    mps_pass, cpu_pass = N_MODELS * MPS_S_PER_MODEL / 60, N_MODELS * MPS_S_PER_MODEL * CPU_FACTOR / 60
    if st.startswith("pass"):
        p = st.split()[1]; done, total = prog["done"], prog["total"]
        rate = (prog["now"] - prog["t0"]) / max(done, 1) / 60
        left = (total - done) * rate + {"A": mps_pass + cpu_pass, "B": cpu_pass, "C": 0}[p]
        eta = now + timedelta(minutes=left)
        return [f"Rehearsal: pass {p} ({prog['device']}) {done}/{total} models, {rate * 60:.0f} s per model",
                f"Rehearsal expected finish: {fmt(eta)}"]
    if st == "finished":
        return ["Rehearsal: FINISHED; summary.json written"]
    start = (p2_eta or now) + timedelta(minutes=10)
    return [f"Rehearsal: {st} (starts about 2 min after P2's last run is verified)",
            f"Rehearsal expected finish: {fmt(start + timedelta(minutes=2 * mps_pass + cpu_pass))} "
            f"(MPS {mps_pass:.0f} min x2, CPU {cpu_pass:.0f} min)"]


lines, p2_eta = p2_report()
lines += rehearsal_report(p2_eta)
report = f"[{now:%Y-%m-%d %H:%M} UTC]\n" + "\n".join(lines)
print(report)
RH.mkdir(parents=True, exist_ok=True)
with open(RH / "progress.log", "a") as f:
    f.write(report + "\n\n")
