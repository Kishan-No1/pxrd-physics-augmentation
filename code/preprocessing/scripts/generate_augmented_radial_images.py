#!/usr/bin/env python3
"""Generate a physics-informed-augmented sibling dataset from the clean,
already-processed JSON records -- no CIF re-parsing, no Dans-Diffraction
re-simulation. Modeled directly on backfill_radial_images.py's decoupling:

  - reads only from the clean ``output/json/`` tree
  - writes only to a separate ``output_augmented/{json,radial}/`` tree
  - never touches ``manifest.sqlite``; resumability is a destination-file
    existence check, so this can never collide with anything else touching
    the clean output root or its manifest.

Every structure the clean run kept is guaranteed to appear in the augmented
output too (on augmentation failure, falls back to the clean pattern,
renormalized, with `augmentation.error` recorded) -- so the augmented and
clean datasets have identical membership, which is required for the
downstream stratified split to produce the exact same train/test partition
on both.

Seeding: each structure gets a deterministic seed derived from ``--seed``
and its cod_id (via a stable hash), so re-running is reproducible and
parallel workers never share RNG state.

Example:
    python3 scripts/generate_augmented_radial_images.py --limit 20   # smoke test
    python3 scripts/generate_augmented_radial_images.py --workers 4  # full run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import shutil

# Compact mode: per-worker-process cache of the open r+ memmap, so ~100K calls
# don't each re-mmap a 2.6 GB file. Populated lazily inside the worker.
_MM: dict[str, np.ndarray] = {}


def _open_rw(path: str) -> np.ndarray:
    if path not in _MM:
        _MM[path] = np.load(path, mmap_mode="r+")
    return _MM[path]

from simpod import augment, radial_image
from simpod.config import TWO_THETA_GRID_DEG, default_paths
from simpod.xrd_simulate import Pattern, XrdSimulationError


def _seed_for(cod_id: str, seed_base: int) -> int:
    digest = hashlib.sha256(f"{seed_base}:{cod_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def _augmented_json_path(augmented_json_dir: Path, cod_id: str) -> Path:
    return augmented_json_dir / cod_id[0] / f"{cod_id}.json"


def _process_one(json_path_str: str, augmented_json_dir_str: str, augmented_radial_dir_str: str,
                 seed_base: int, strength: float = 1.0,
                 cache_path_str: str | None = None, row_idx: int = -1,
                 disabled: tuple[str, ...] = (), clean_cache_str: str | None = None,
                 cod_id_hint: str | None = None) -> dict:
    """One record. Two storage modes:

      * LEGACY (cache_path_str is None): full augmented JSON (both 10,824-point
        arrays serialised as text, ~440 KB each) + PNG. ~59 GB per 100K records
        -- this is what blew the disk budget on the first sweep attempt.
      * COMPACT (cache_path_str given): write the augmented intensity into row
        `row_idx` of a float16 memmap + PNG, and hand the provenance dict back
        for the caller to append to a JSONL. ~8 GB per 100K records.

    In compact mode, NaN in column 0 of a row means "not yet written": the
    memmap was pre-filled with NaN on the training rows, so a resumed run
    skips exactly the rows a previous run finished, and an incomplete corpus
    is DETECTABLE (the caller asserts no NaN remains) instead of being a silent
    clean/augmented mixture.
    """
    json_path = Path(json_path_str)
    augmented_radial_dir = Path(augmented_radial_dir_str)
    compact = cache_path_str is not None
    from_cache = clean_cache_str is not None

    if from_cache:
        # Clean pattern read from the float16 cache instead of the 423 KB JSON.
        # This is what lets the corpora be regenerated on a rented instance from
        # a 2 GB file rather than 41 GB of JSON.
        #
        # MEASURED, not assumed. Rendering the same 25 structures from JSON
        # (float64) and from this cache (float16) with every effect disabled
        # gives PNGs differing by at most 1/255 on 0.06% of pixels -- pure 8-bit
        # rounding at the tie boundary. With effects on, the difference grows to
        # 20/255 on 10% of pixels, but that is the Poisson noise DRAW diverging:
        # a float16-sized change in lambda yields a different integer sample of
        # the same distribution. One noise realisation is as valid as another,
        # so the corpora are statistically equivalent -- but they are not
        # bit-identical, so a family of corpora being compared to each other
        # (the leave-one-out ablation) must all be generated the same way.
        record = None
        cod_id = cod_id_hint
    else:
        with open(json_path) as f:
            record = json.load(f)
        cod_id = record["id"]

    if compact:
        mm = _open_rw(cache_path_str)
        if not np.isnan(mm[row_idx, 0]):
            return {"cod_id": cod_id, "status": "skipped_exists"}
    else:
        augmented_json_dir = Path(augmented_json_dir_str)
        dest_json = _augmented_json_path(augmented_json_dir, cod_id)
        if dest_json.exists():
            return {"cod_id": cod_id, "status": "skipped_exists"}

    if from_cache:
        diffractogram = None
        clean_mm = np.load(clean_cache_str, mmap_mode="r")
        clean_pattern = Pattern(
            two_theta_deg=TWO_THETA_GRID_DEG.copy(),
            intensity=np.asarray(clean_mm[row_idx], dtype=float),
        )
    else:
        diffractogram = record["diffractogram"]
        clean_pattern = Pattern(
            two_theta_deg=np.asarray(diffractogram["two_theta_deg"], dtype=float),
            intensity=np.asarray(diffractogram["intensity"], dtype=float),
        )

    seed = _seed_for(cod_id, seed_base)
    rng = np.random.default_rng(seed)
    params = augment.sample_params(rng, strength=strength, disabled=disabled)
    # One independent stream per effect: a disabled effect's skipped draws must
    # not shift the random numbers the surviving effects receive, or the
    # leave-one-out corpora differ in more than the one effect being ablated.
    streams = augment.effect_streams(seed)

    try:
        augmented_pattern = augment.augment_pattern(clean_pattern, params, rng, streams=streams)
        augmentation_block = {**params.to_dict(), "seed": seed, "strength": strength,
                              "disabled": list(disabled), "fallback_to_clean": False}
    except (XrdSimulationError, FloatingPointError, ValueError) as exc:
        # Never drop a structure: fall back to the clean pattern so augmented
        # and clean datasets keep identical membership (required for a fair
        # stratified-split comparison downstream).
        augmented_pattern = clean_pattern
        augmentation_block = {"seed": seed, "strength": strength, "disabled": list(disabled),
                              "fallback_to_clean": True, "error": f"{type(exc).__name__}: {exc}"}

    radial_ref = radial_image.save_radial_image(cod_id, augmented_pattern, augmented_radial_dir)

    if compact:
        mm[row_idx] = augmented_pattern.intensity.astype(np.float16)
        return {"cod_id": cod_id, "status": "ok",
                "fallback": augmentation_block.get("fallback_to_clean", False),
                "provenance": {"cod_id": cod_id, "row": row_idx, **augmentation_block}}

    if record is None:
        raise SystemExit("--clean-from-cache requires --compact (there is no source JSON to copy)")
    augmented_record = dict(record)
    augmented_record["diffractogram"] = {
        **diffractogram,
        "two_theta_deg": augmented_pattern.two_theta_deg.tolist(),
        "intensity": augmented_pattern.intensity.tolist(),
    }
    augmented_record["radial_image"] = radial_ref
    augmented_record["augmentation"] = augmentation_block

    dest_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_json.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(augmented_record, f)
    tmp.replace(dest_json)

    return {"cod_id": cod_id, "status": "ok", "fallback": augmentation_block.get("fallback_to_clean", False)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None, help="Clean dataset root (default: preprocessing/output)")
    parser.add_argument("--augmented-root", type=Path, default=None, help="Augmented dataset root (default: preprocessing/output_augmented)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2, help="Kept low by default to leave headroom if anything else is running")
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many records (smoke test)")
    parser.add_argument("--folds-path", type=Path, default=None,
                        help="Restrict generation to cod_ids in this folds parquet. Without it, all "
                             "492K corpus records are augmented, which is ~29GB and mostly wasted.")
    parser.add_argument("--splits", nargs="+", default=["fold0", "fold1"],
                        help="Which splits to augment. Defaults to the TRAINING folds only: the test "
                             "split must stay CLEAN, or the experiment measures 'does the model like "
                             "augmented images' rather than 'does augmentation improve generalization "
                             "to unseen data'.")
    parser.add_argument("--clean-from-cache", action="store_true",
                        help="Read CLEAN patterns from --clean-cache instead of the JSON tree. "
                             "Requires --compact and --folds-path. Lets the whole augmented corpus "
                             "family be regenerated from a ~2 GB cache rather than ~41 GB of JSON "
                             "-- the difference between minutes and hours of paid transfer when "
                             "generating on a rented instance.")
    parser.add_argument("--disable-effect", action="append", default=[], choices=list(augment.EFFECT_NAMES),
                        help="Repeatable. Force this effect off for a leave-one-out ablation "
                             "corpus. Each effect draws from its own RNG stream, so a corpus "
                             "generated with --disable-effect noise is identical to the full "
                             "corpus in every other effect, not merely similar.")
    parser.add_argument("--strength", type=float, default=1.0,
                        help="Global augmentation-magnitude multiplier (see augment.sample_params). "
                             "1.0 = the configured defaults; 0.0 = every effect off (identity). Sweep "
                             "runs MUST also pass a distinct --augmented-root per strength, or the "
                             "skip-if-exists resumability will silently reuse another strength's output.")
    parser.add_argument("--compact", action="store_true",
                        help="Write augmented patterns into a float16 memmap (+ PNGs + provenance JSONL) "
                             "instead of a ~440 KB JSON per record. ~8 GB per strength instead of ~59 GB. "
                             "Requires --folds-path: memmap row order IS the folds order.")
    parser.add_argument("--clean-cache", type=Path,
                        default=Path(__file__).resolve().parent.parent.parent / "training/output/patterns_f16.npy",
                        help="Clean pattern cache (cache_patterns.py) the compact memmap is pre-filled from, "
                             "so test rows stay clean by construction.")
    parser.add_argument("--pattern-cache-out", type=Path, default=None,
                        help="Compact-mode memmap path (default: <augmented-root>/patterns_f16.npy).")
    args = parser.parse_args()

    paths = default_paths()
    output_root = args.output_root or paths.output_root
    augmented_root = args.augmented_root or (output_root.parent / "output_augmented")
    json_dir = output_root / "json"
    augmented_json_dir = augmented_root / "json"
    augmented_radial_dir = augmented_root / "radial"
    augmented_radial_dir.mkdir(parents=True, exist_ok=True)
    if not args.compact:
        augmented_json_dir.mkdir(parents=True, exist_ok=True)

    # Jobs are (json_path, folds_row_index). In compact mode the row index is
    # what places each pattern in the memmap, so jobs MUST come from the folds
    # parquet in its own order, never from a directory glob.
    folds = None
    if args.folds_path is not None:
        folds = pd.read_parquet(args.folds_path).reset_index(drop=True)
        sel = folds.index[folds["split"].isin(args.splits)].to_numpy()
        jobs = [(str(json_dir / folds.cod_id[i][0] / f"{folds.cod_id[i]}.json"), int(i)) for i in sel]
        if args.clean_from_cache:
            print(f"Restricted to splits {args.splits}: {len(sel):,} rows, clean patterns from cache")
        else:
            jobs = [j for j in jobs if Path(j[0]).exists()]
            print(f"Restricted to splits {args.splits}: {len(sel):,} rows -> {len(jobs):,} JSONs on disk")
    else:
        if args.compact:
            raise SystemExit("--compact requires --folds-path (memmap row order is the folds order)")
        jobs = [(str(p), -1) for p in sorted(json_dir.glob("*/*.json"))]
    if args.limit is not None and args.limit < len(jobs):
        # Evenly spaced, NOT the first N. --limit is a smoke-test flag, and the
        # folds parquet is ordered so a contiguous head lands entirely in one
        # fold -- which produces a corpus with an empty validation fold and a
        # confusing downstream failure.
        step = len(jobs) / args.limit
        jobs = [jobs[int(i * step)] for i in range(args.limit)]

    if args.clean_from_cache and not (args.compact and args.folds_path is not None):
        raise SystemExit("--clean-from-cache requires --compact and --folds-path (row order in the "
                         "cache is the folds order, and there is no source JSON to copy).")

    cache_path = prov_path = None
    if args.compact:
        cache_path = args.pattern_cache_out or (augmented_root / "patterns_f16.npy")
        prov_path = augmented_root / "augmentation_provenance.jsonl"
        clean = args.clean_cache
        # The memmap's rows are indexed by folds-parquet position; that is only
        # meaningful if this folds parquet is the one the clean cache was built
        # from. Assert it rather than trust it.
        order = pd.read_parquet(clean.with_suffix(".order.parquet"))
        if not np.array_equal(order["cod_id"].to_numpy(), folds["cod_id"].to_numpy()):
            raise SystemExit("--folds-path row order differs from the clean cache sidecar; "
                             "rebuild training/cache_patterns.py from this folds parquet first")
        train_rows = folds.index[folds["split"].isin(args.splits)].to_numpy()
        if not cache_path.exists():
            print(f"pre-filling {cache_path} from clean cache ({clean.stat().st_size / 1e9:.2f} GB) ...")
            shutil.copyfile(clean, cache_path)
            shutil.copyfile(clean.with_suffix(".order.parquet"), cache_path.with_suffix(".order.parquet"))
            mm = np.load(cache_path, mmap_mode="r+")
            mm[train_rows] = np.float16("nan")  # sentinel: not yet augmented
            mm.flush()
            del mm
            print(f"  {len(train_rows):,} training rows -> NaN sentinel; "
                  f"{len(folds) - len(train_rows):,} test rows left CLEAN")
        else:
            print(f"resuming into existing {cache_path}")

    print(f"Generating augmented data for {len(jobs)} records (workers={args.workers}, seed={args.seed}, "
          f"strength={args.strength}, compact={args.compact}, "
          f"disabled={args.disable_effect or 'none'})")
    start = time.time()
    counts = {"ok": 0, "skipped_exists": 0, "fallback_to_clean": 0, "error": 0}
    prov_f = open(prov_path, "a") if prov_path else None

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_process_one, jp, str(augmented_json_dir), str(augmented_radial_dir),
                        args.seed, args.strength, str(cache_path) if cache_path else None, ri,
                        tuple(args.disable_effect),
                        str(args.clean_cache) if args.clean_from_cache else None,
                        folds.cod_id[ri] if args.clean_from_cache else None): jp
            for jp, ri in jobs
        }
        for i, fut in enumerate(as_completed(futures), start=1):
            path = futures[fut]
            try:
                res = fut.result()
                counts[res["status"]] = counts.get(res["status"], 0) + 1
                if res.get("fallback"):
                    counts["fallback_to_clean"] += 1
                if prov_f is not None and "provenance" in res:
                    prov_f.write(json.dumps(res["provenance"]) + "\n")
            except Exception as exc:
                counts["error"] += 1
                print(f"ERROR on {path}: {exc}")
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} done, {counts}")
    if prov_f is not None:
        prov_f.close()

    elapsed = time.time() - start
    print(f"Done in {elapsed:.1f}s: {counts}")

    if args.compact:
        mm = np.load(cache_path, mmap_mode="r")
        pending = int(np.isnan(mm[train_rows, 0]).sum())
        done_rows = len(train_rows) - pending
        if pending and args.limit is None:
            raise SystemExit(f"INCOMPLETE: {pending:,} training rows still NaN in {cache_path} "
                             f"-- do NOT train on this; re-run to resume")
        print(f"pattern cache {cache_path}: {done_rows:,}/{len(train_rows):,} training rows augmented"
              + (f" ({pending:,} pending -- expected under --limit)" if pending else ""))
        print(f"provenance -> {prov_path}")


if __name__ == "__main__":
    main()
