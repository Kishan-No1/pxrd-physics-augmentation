#!/usr/bin/env python3
"""Stage 3 preflight (2026-11-20): everything that could stop the blind scoring session, checked before it starts.
Run from JAC/ with the scoring environment:

    .venv/bin/python docs/journal_extension/stage3/preflight_stage3.py

No model ever sees a measured pattern here, and no label file is opened:
 1. every manifest file matches its hash, and the original 20 are present (score_cohort.patterns);
 2. every measured pattern goes through each input route the five passes use (edge fill, zero fill, 8-bit,
    SNIP, LP) and the 1D route; each result must be finite and of the right shape; any exception, of any
    type, is reported (score_cohort catches only XrdSimulationError/ValueError, so another type would stop
    a pass);
 3. every model in training/prereg_models.csv resolves to exactly one checkpoint, whose SHA-256 equals the
    one Amendment A registered (checkpoints_new.tsv or checkpoints_frozen_5.1.json), loads on the scoring
    device, and gives a finite softmax for an all-zero input of its shape (not a measured pattern);
 4. free disk space and the machine's power source.
Exit 0 only if nothing would stop the session.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from training.evaluate_real import parse_real_pattern, pattern_to_model_input_1d  # noqa: E402
from training.config import INPUT_SIZE  # noqa: E402
from training.score_cohort import image_input, load_model, patterns, sha256  # noqa: E402
from training.score_exploratory import parse_lp, source_wavelengths  # noqa: E402

BUILD = ROOT / "real_data_external/cohort"
O20 = ROOT / "training/real_data20/patterns"
CKPT = ROOT / "training/output/checkpoints"
MODELS = ROOT / "training/prereg_models.csv"
AMD = ROOT / "stage1_repo/preregistration/amendmentA"


def registered_hashes() -> dict[str, str]:
    out = {}
    with open(AMD / "checkpoints_new.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            name = r.get("file") or r.get("checkpoint") or r.get("name")
            out[Path(name).name] = r["sha256"]
    frozen = json.loads((AMD / "checkpoints_frozen_5.1.json").read_text())
    items = frozen if isinstance(frozen, list) else frozen.get("checkpoints", frozen)
    if isinstance(items, dict):
        items = [{"file": k, **(v if isinstance(v, dict) else {"sha256": v})} for k, v in items.items()]
    for r in items:
        name = r.get("file") or r.get("checkpoint") or r.get("name")
        out[Path(name).name] = r.get("sha256") or r.get("sha256_now") or r.get("registered")
    return out


def main() -> int:
    problems: list[str] = []
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type != "mps":
        problems.append("MPS is not available: Amendment A registered mps as the scoring device")

    # 1. inputs and hashes
    items = patterns(BUILD / "unlabeled/manifest.csv", O20)
    n_o20 = sum(pid.startswith("O-") for pid, _ in items)
    print(f"1. {len(items)} patterns ({len(items) - n_o20} cohort + {n_o20} original 20); manifest hashes match")
    if n_o20 != 20:
        problems.append(f"original 20: found {n_o20} files")

    # 2. every input route
    lam = source_wavelengths(BUILD / "labels/metadata.csv")
    routes = {
        "edge": lambda p, pid: parse_real_pattern(p),
        "zero": lambda p, pid: parse_real_pattern(p, fill="zero"),
        "snip": lambda p, pid: parse_real_pattern(p, preprocess="snip"),
        "lp": lambda p, pid: parse_lp(p, lam.get(pid)),
    }
    expected_fail = {}   # route -> {pid: msg}: failures score_cohort records as parse failures
    for route, fn in routes.items():
        expected_fail[route] = {}
        for pid, path in items:
            try:
                pat = fn(path, pid)
            except Exception as exc:  # noqa: BLE001
                from preprocessing.simpod.xrd_simulate import XrdSimulationError
                if isinstance(exc, (XrdSimulationError, ValueError)):
                    expected_fail[route][pid] = f"{type(exc).__name__}: {exc}"
                else:
                    problems.append(f"{route} {pid}: {type(exc).__name__} would stop the pass: {exc}")
                continue
            if not np.all(np.isfinite(pat.intensity)):
                problems.append(f"{route} {pid}: non-finite intensity")
                continue
            if route == "edge":
                for q in (False, True):
                    x = image_input(pat, INPUT_SIZE, q)
                    if not torch.isfinite(x).all():
                        problems.append(f"image (8-bit={q}) {pid}: non-finite")
                x1 = pattern_to_model_input_1d(pat)
                if not torch.isfinite(x1).all():
                    problems.append(f"1d {pid}: non-finite")
        print(f"2. route {route}: {len(items) - len(expected_fail[route])} parse, "
              f"{len(expected_fail[route])} recorded as parse failures")
        for pid, msg in list(expected_fail[route].items())[:3]:
            print(f"     e.g. {pid}: {msg[:120]}")

    # 3. checkpoints
    reg = registered_hashes()
    with open(MODELS) as f:
        roles = list(csv.DictReader(f))
    torch.set_grad_enabled(False)
    ok = 0
    for role in roles:
        suffix = ".pt" if role["tag"].endswith("_bestalt") else "_best.pt"
        hits = [h for h in sorted(CKPT.glob(f"*_{role['tag']}{suffix}")) if "_attempt" not in h.name]
        if len(hits) != 1:
            problems.append(f"model {role['tag']}: {len(hits)} checkpoint files")
            continue
        h = sha256(hits[0])
        if reg.get(hits[0].name) != h:
            problems.append(f"model {role['tag']}: {hits[0].name} hash {h[:12]} != registered "
                            f"{str(reg.get(hits[0].name))[:12]}")
        try:
            model, modality, size = load_model(hits[0], device)
            x = (torch.zeros(1, 1, 10824) if modality == "1d" else torch.zeros(1, 3, size, size))
            p = torch.softmax(model(x.to(device)).float(), dim=1)
            if not torch.isfinite(p).all() or p.shape[1] != 230:
                problems.append(f"model {role['tag']}: output {tuple(p.shape)} finite={bool(torch.isfinite(p).all())}")
            else:
                ok += 1
        except Exception as exc:  # noqa: BLE001
            problems.append(f"model {role['tag']}: {type(exc).__name__}: {exc}")
        del hits
    print(f"3. models: {ok}/{len(roles)} resolve, match Amendment A, load on {device} and give a finite 230-way output")

    # 4. disk and power
    free = shutil.disk_usage(ROOT).free / 1e9
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    print(f"4. free disk {free:.1f} GB; power: {batt.splitlines()[0] if batt else 'unknown'}")
    if free < 5:
        problems.append(f"only {free:.1f} GB free")

    print("\nPREFLIGHT " + ("OK" if not problems else f"FAILED ({len(problems)})"))
    for p in problems[:40]:
        print("  -", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
