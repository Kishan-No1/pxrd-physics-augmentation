#!/usr/bin/env python3
"""CLI entry point for the SIMPOD-replication preprocessing pipeline.

Example:
    python3 scripts/run_pipeline.py --dry-run --limit 1000
    python3 scripts/run_pipeline.py --workers 8
    python3 scripts/run_pipeline.py --prefixes 1,2 --retry-failed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simpod import orchestrator
from simpod.config import default_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif-root", type=Path, default=None, help="Root of the COD CIF tree (default: cod/cif/)")
    parser.add_argument("--output-root", type=Path, default=None, help="Output directory (default: preprocessing/output/)")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes (default: cpu_count - 1)")
    parser.add_argument("--prefixes", type=str, default=None, help="Comma-separated ID prefixes to process, e.g. 1,2 (default: all present)")
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many pending CIFs (for quick test runs)")
    parser.add_argument("--dry-run", action="store_true", help="Scan + parse + filter only; no simulation, no JSON written")
    parser.add_argument("--retry-failed", action="store_true", help="Re-attempt previously failed/filtered IDs, not just new ones")
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Cost pre-filter: defer structures whose cost proxy exceeds this to the slow lane "
        "(default: off; set to config.COST_PROXY_MAX, e.g. 3e7, to keep the pool from stalling)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = default_paths()
    cif_root = args.cif_root or paths.cif_root
    output_root = args.output_root or paths.output_root
    prefixes = args.prefixes.split(",") if args.prefixes else None

    counts = orchestrator.run(
        cif_root,
        output_root,
        workers=args.workers,
        prefixes=prefixes,
        limit=args.limit,
        dry_run=args.dry_run,
        retry_failed=args.retry_failed,
        max_cost=args.max_cost,
    )
    print(counts.as_dict())


if __name__ == "__main__":
    main()
