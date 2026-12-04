#!/usr/bin/env python3
"""Self-healing supervisor for the SIMPOD preprocessing run.

Designed to be started (by launchd) while the COD download is still in flight,
run unattended for as long as it takes, and never get permanently stuck.

Phases:
  0. GATE   - wait until the CIF download is complete (sentinel file, or the
              on-disk CIF count rising above a floor and then holding steady).
  1. MAIN   - run the parallel pipeline with the cost pre-filter engaged, so the
              worker pool only ever sees fast structures. Supervised: if the
              process crashes it's restarted (resuming from the manifest); if it
              makes no manifest progress for STALL_MINUTES it's killed and
              restarted, and the cost threshold is tightened so more borderline
              structures get deferred rather than stalling the pool again.
  2. SLOW   - drain the deferred (expensive) structures with a hard per-item
              timeout so even a pathological CIF can't block completion.
  3. REPORT - write a final funnel summary from the manifest.

Everything keys off the SQLite manifest, so any restart -- of a phase, of this
supervisor, or of the machine -- resumes exactly where it left off and never
reprocesses finished work.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simpod import manifest
from simpod.config import COST_PROXY_MAX, default_paths
from simpod.logging_setup import setup_logging

HERE = Path(__file__).resolve().parent

# Gate defaults.
# The count-based gate is only a *fallback*; the reliable trigger is the
# sentinel file (see SENTINEL_NAME). The floor is set near the expected full
# corpus (~500K CIFs) so the fallback can only fire when the download is clearly
# near-complete -- never on a mid-download plateau. Stability must also hold for
# GATE_STABLE_POLLS to guard against a brief pause being read as "done".
DEFAULT_MIN_FILES = 450_000
GATE_POLL_S = 60
GATE_STABLE_POLLS = 10          # count must hold steady this many polls (~10 min)
SENTINEL_NAME = "DOWNLOAD_COMPLETE"

# Main-lane supervision defaults
STALL_MINUTES = 30              # generous: covers the initial 500K-file scan
PROGRESS_CHECK_S = 120
MAX_MAIN_ATTEMPTS = 12
COST_TIGHTEN_FACTOR = 0.7
COST_FLOOR = 3.0e6             # don't defer structures known to be fast (<5s)


def count_cifs(cif_root: Path) -> int:
    n = 0
    for _root, _dirs, files in os.walk(cif_root):
        n += sum(1 for f in files if f.endswith(".cif"))
    return n


def manifest_total(db: Path) -> int:
    return sum(manifest.summary(db).values()) if db.exists() else 0


def wait_for_download(cif_root: Path, min_files: int, logger) -> int:
    sentinel = cif_root / SENTINEL_NAME
    prev, stable = -1, 0
    while True:
        if sentinel.exists():
            n = count_cifs(cif_root)
            logger.info("GATE: sentinel %s present (%d CIFs) -> proceeding", sentinel, n)
            return n
        n = count_cifs(cif_root)
        if n >= min_files:
            stable = stable + 1 if n == prev else 0
            logger.info("GATE: %d CIFs (>= floor %d), stable %d/%d polls", n, min_files, stable, GATE_STABLE_POLLS)
            if stable >= GATE_STABLE_POLLS:
                logger.info("GATE: download looks complete at %d CIFs -> proceeding", n)
                return n
        else:
            logger.info("GATE: %d CIFs (< floor %d), waiting for download", n, min_files)
        prev = n
        time.sleep(GATE_POLL_S)


# Tracks the lane subprocess currently running, so a SIGTERM to the supervisor
# (e.g. from `launchctl bootout` during a reconfigure) can tear its whole
# process group down first instead of orphaning the worker pool.
_ACTIVE_PROC = None


def _install_sigterm_handler(logger) -> None:
    def _handle(signum, _frame):
        logger.warning("supervisor received signal %d -> tearing down active lane", signum)
        if _ACTIVE_PROC is not None:
            _kill_tree(_ACTIVE_PROC, logger)
        sys.exit(143)
    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)


def _kill_tree(proc, logger) -> None:
    """Kill the lane process and its pool workers explicitly (children first).

    We deliberately do NOT use start_new_session / killpg here: making the lane
    a session leader was found to deadlock its ProcessPoolExecutor (workers
    spawn, then the pool wedges with 0 progress). Instead we enumerate the
    lane's direct children (the spawned pool workers) and kill them before the
    parent, so nothing is orphaned and the pool is never made a session leader.
    """
    pid = proc.pid
    try:
        out = subprocess.check_output(["pgrep", "-P", str(pid)], text=True)
        kids = [int(x) for x in out.split()]
    except (subprocess.CalledProcessError, ValueError):
        kids = []
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for k in kids:  # workers first so they can't reparent to init
            try:
                os.kill(k, sig)
            except ProcessLookupError:
                pass
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=8)
            # reap any worker that still slipped through
            for k in kids:
                try:
                    os.kill(k, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return
        except subprocess.TimeoutExpired:
            logger.warning("lane %d survived %s, escalating", pid, sig)


def run_main_lane(cif_root: Path, output_root: Path, workers: int, max_cost: float,
                  stall_minutes: float, logger, *, limit: int | None = None,
                  prefixes: str | None = None) -> None:
    db = output_root / "manifests" / "manifest.sqlite"
    attempt = 0
    while attempt < MAX_MAIN_ATTEMPTS:
        attempt += 1
        cmd = [sys.executable, str(HERE / "run_pipeline.py"),
               "--cif-root", str(cif_root), "--output-root", str(output_root),
               "--workers", str(workers), "--max-cost", repr(max_cost)]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        if prefixes:
            cmd += ["--prefixes", prefixes]
        logger.info("MAIN attempt %d: %s", attempt, " ".join(cmd))
        # NOTE: no start_new_session -- see _kill_tree docstring; setsid here
        # deadlocks the lane's ProcessPoolExecutor.
        proc = subprocess.Popen(cmd)
        global _ACTIVE_PROC
        _ACTIVE_PROC = proc
        last_count = manifest_total(db)
        last_progress = time.time()
        stalled = False

        while True:
            try:
                rc = proc.wait(timeout=PROGRESS_CHECK_S)
                break  # process exited on its own
            except subprocess.TimeoutExpired:
                n = manifest_total(db)
                if n > last_count:
                    last_count, last_progress = n, time.time()
                    logger.info("MAIN progress: %d processed", n)
                elif time.time() - last_progress > stall_minutes * 60:
                    logger.warning("MAIN stalled: no progress for %.0f min, killing lane tree", stall_minutes)
                    _kill_tree(proc, logger); stalled = True; break

        if not stalled and proc.returncode == 0:
            logger.info("MAIN complete (attempt %d, %d processed)", attempt, manifest_total(db))
            return
        if stalled:
            new_cost = max(COST_FLOOR, max_cost * COST_TIGHTEN_FACTOR)
            logger.warning("MAIN restart: tightening cost threshold %.2e -> %.2e", max_cost, new_cost)
            max_cost = new_cost
        else:
            logger.warning("MAIN exited rc=%s, restarting (resumes from manifest)", proc.returncode)
        time.sleep(5)
    logger.error("MAIN gave up after %d attempts; slow lane will still run on what's deferred", MAX_MAIN_ATTEMPTS)


def run_slow_lane(cif_root: Path, output_root: Path, workers: int, timeout_s: int, logger) -> None:
    db = output_root / "manifests" / "manifest.sqlite"
    n_deferred = len(manifest.pending_deferred_ids(db))
    if n_deferred == 0:
        logger.info("SLOW: no deferred structures, skipping")
        return
    cmd = [sys.executable, str(HERE / "run_slow_lane.py"),
           "--cif-root", str(cif_root), "--output-root", str(output_root),
           "--workers", str(workers), "--timeout", str(timeout_s)]
    logger.info("SLOW: draining %d deferred structures: %s", n_deferred, " ".join(cmd))
    # Retry the whole lane a couple of times; each pass only retries what's still deferred.
    for attempt in range(1, 4):
        rc = subprocess.run(cmd).returncode
        remaining = len(manifest.pending_deferred_ids(db))
        logger.info("SLOW attempt %d done (rc=%s), %d still deferred", attempt, rc, remaining)
        if remaining == 0 or rc == 0:
            return


def write_report(output_root: Path, cif_root: Path, logger) -> None:
    db = output_root / "manifests" / "manifest.sqlite"
    summary = manifest.summary(db)
    report_dir = output_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    import json
    report = {"timestamp": ts, "cif_root": str(cif_root), "manifest_summary": summary,
              "total_processed": sum(summary.values())}
    (report_dir / f"resilient_{ts}.json").write_text(json.dumps(report, indent=2))
    logger.info("REPORT: %s", summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cif-root", type=Path, default=None)
    ap.add_argument("--output-root", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--slow-workers", type=int, default=4)
    ap.add_argument("--max-cost", type=float, default=COST_PROXY_MAX)
    ap.add_argument("--slow-timeout", type=int, default=300)
    ap.add_argument("--stall-minutes", type=float, default=STALL_MINUTES)
    ap.add_argument("--min-files", type=int, default=DEFAULT_MIN_FILES)
    ap.add_argument("--skip-gate", action="store_true", help="Start immediately, don't wait for the download")
    ap.add_argument("--limit", type=int, default=None, help="Cap pending CIFs in the main lane (testing)")
    ap.add_argument("--prefixes", type=str, default=None, help="Restrict to these ID prefixes, e.g. 1,2")
    args = ap.parse_args()

    paths = default_paths()
    cif_root = args.cif_root or paths.cif_root
    output_root = args.output_root or paths.output_root
    logger = setup_logging(output_root / "logs", name="supervisor")
    _install_sigterm_handler(logger)

    logger.info("=== SIMPOD resilient supervisor starting ===")
    logger.info("cif_root=%s output_root=%s workers=%d max_cost=%.2e",
                cif_root, output_root, args.workers, args.max_cost)

    if not args.skip_gate:
        wait_for_download(cif_root, args.min_files, logger)
    else:
        logger.info("GATE skipped by flag")

    run_main_lane(cif_root, output_root, args.workers, args.max_cost, args.stall_minutes, logger,
                  limit=args.limit, prefixes=args.prefixes)
    run_slow_lane(cif_root, output_root, args.slow_workers, args.slow_timeout, logger)
    write_report(output_root, cif_root, logger)
    logger.info("=== SIMPOD resilient supervisor finished ===")


if __name__ == "__main__":
    main()
