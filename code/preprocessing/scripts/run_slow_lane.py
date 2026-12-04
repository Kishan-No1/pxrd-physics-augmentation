#!/usr/bin/env python3
"""Slow lane: process the cost-deferred (expensive) structures safely.

The main pool defers high-symmetry / large-cell structures (cost proxy above
``config.COST_PROXY_MAX``) so it never stalls. Those land in the manifest with
status ``deferred_expensive``. This script drains them with a *generous* hard
per-structure timeout, so even a genuinely pathological CIF (infinite loop in
the simulator) can't block the run -- it's recorded as ``skipped_timeout`` and
we move on.

Each structure runs in its own subprocess with a hard timeout. We use the
``spawn`` start method (not fork) because the lane is parallelized with a
thread pool, and forking from a multithreaded process is unsafe on macOS with
matplotlib/Objective-C in the import chain. Spawn re-imports the library (~3s)
per structure, but that overhead is negligible against these structures'
60-300s cost, and it's crash-safe. ``max_cost=None`` forces the deferred
structures through the full pipeline.

Idempotent and resumable: a structure that succeeds is rewritten to ``ok`` in
the manifest, so re-running only retries what's still ``deferred_expensive``.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simpod import cif_scan, cif_parser, cost_filter, manifest, pipeline
from simpod.config import default_paths
from simpod.logging_setup import setup_logging

DEFAULT_TIMEOUT_S = 300  # generous: the slowest observed real structure was ~70s
DEFAULT_WORKERS = 4      # a few concurrent -- these are the minority, keep RAM/CPU sane


def _worker(cif_path_str: str, json_dir_str: str, q: mp.Queue) -> None:
    # Runs in a spawned child. max_cost=None -> no cost filter, force it through.
    res = pipeline.process_one(Path(cif_path_str), Path(json_dir_str), max_cost=None)
    q.put({"cod_id": res.cod_id, "status": res.status, "n_atoms": res.n_atoms, "reason": res.reason})


def _process_with_timeout(ctx, cif_path: Path, json_dir: Path, timeout_s: int) -> dict:
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_worker, args=(str(cif_path), str(json_dir), q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(5)
        if p.is_alive():
            p.kill()
            p.join()
        return {"cod_id": cif_scan.cod_id_from_path(cif_path), "status": "skipped_timeout",
                "n_atoms": None, "reason": f"exceeded slow-lane timeout {timeout_s}s"}
    if not q.empty():
        return q.get()
    return {"cod_id": cif_scan.cod_id_from_path(cif_path), "status": "skipped_xrd_error",
            "n_atoms": None, "reason": "worker exited without result"}


def _find_path(cif_root: Path, cod_id: str) -> Path | None:
    # COD id -> cif/<d>/<dd>/<dd>/<id>.cif ; id is zero-stripped in the manifest.
    padded = cod_id.zfill(7)
    cand = cif_root / padded[0] / padded[1:3] / padded[3:5] / f"{padded}.cif"
    if cand.exists():
        return cand
    hits = list(cif_root.glob(f"*/*/*/{padded}.cif"))
    return hits[0] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cif-root", type=Path, default=None)
    ap.add_argument("--output-root", type=Path, default=None)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most this many deferred structures this invocation "
                         "(bounded chunks give an external watchdog natural checkpoints).")
    ap.add_argument("--max-cost-exclude", type=float, default=None,
                    help="Structural pre-exclusion: deferred structures whose cost proxy "
                         "exceeds this are recorded excluded_intractable without simulating "
                         "(hardware-independent, reproducible exclusion criterion).")
    args = ap.parse_args()

    paths = default_paths()
    cif_root = args.cif_root or paths.cif_root
    output_root = args.output_root or paths.output_root
    json_dir = output_root / "json"
    manifest_db = output_root / "manifests" / "manifest.sqlite"
    logger = setup_logging(output_root / "logs", name="slow_lane")

    deferred = manifest.pending_deferred_ids(manifest_db)
    total_deferred = len(deferred)
    if args.limit is not None:
        deferred = deferred[: args.limit]
    logger.info("Slow lane: %d of %d deferred_expensive structures this run (timeout=%ds each)",
                len(deferred), total_deferred, args.timeout)
    if not deferred:
        print("slow lane: nothing to do")
        return

    ctx = mp.get_context("spawn")
    counts = {"ok": 0, "skipped_timeout": 0, "skipped_xrd_error": 0, "not_found": 0, "excluded_intractable": 0}
    start = time.time()
    done = 0

    def _run_one(cod_id: str) -> dict:
        cif_path = _find_path(cif_root, cod_id)
        if cif_path is None:
            return {"cod_id": cod_id, "status": "not_found", "n_atoms": None, "reason": "CIF not on disk"}
        # Principled structural pre-exclusion (hardware-independent, reproducible):
        # parse the header (~15ms) and skip structures whose estimated diffraction
        # complexity exceeds the threshold, instead of wasting a full timeout on a
        # simulation that is near-certain not to finish.
        if args.max_cost_exclude is not None:
            parsed = cif_parser.parse_cif(cif_path)
            if not isinstance(parsed, cif_parser.ParseError):
                proxy = cost_filter.cost_proxy(parsed)
                if proxy > args.max_cost_exclude:
                    return {"cod_id": cod_id, "status": "excluded_intractable", "n_atoms": None,
                            "reason": f"cost_proxy={proxy:.3e} > {args.max_cost_exclude:.3e} (intractable)"}
        return _process_with_timeout(ctx, cif_path, json_dir, args.timeout)

    # Threads only wait on subprocess joins (no GIL contention); the heavy work
    # is in the spawned children. Manifest writes happen here on the main thread.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_one, cid): cid for cid in deferred}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res["status"] != "not_found":
                manifest.record(manifest_db, res["cod_id"],
                                pipeline.STATUS_TO_MANIFEST.get(res["status"], res["status"]),
                                n_atoms=res.get("n_atoms"), reason=res.get("reason"))
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            logger.info("slow lane [%d/%d] %s -> %s", done, len(deferred), res["cod_id"], res["status"])

    logger.info("Slow lane complete in %.0fs: %s", time.time() - start, counts)
    print(f"slow lane done: {counts}")


if __name__ == "__main__":
    main()
