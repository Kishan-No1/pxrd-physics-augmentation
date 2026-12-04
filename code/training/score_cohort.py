#!/usr/bin/env python3
"""Blind Stage 3 scoring (pre-registration §5.4, §8, §10). Reads NO labels.

    .venv/bin/python training/score_cohort.py \\
        --manifest real_data_external/cohort/unlabeled/manifest.csv \\
        --original20-dir training/real_data20/patterns \\
        --checkpoint-dir training/output/checkpoints --models training/prereg_models.csv \\
        --out real_data_external/predictions/primary [--fill zero] [--input-8bit]

Scores the cohort and the conference paper's 20 patterns in one run (§3, Stage 3), with every
model listed in prereg_models.csv, fp32, on one device (§5.4). Per model it writes
`<tag>.csv` (pattern_id, pred1..pred5 as IT numbers) and `<tag>.softmax.npy` (rows in the CSV's
order, 230 columns, class i = IT number i + 1), then `SHA256SUMS` and `run.json` (device, torch
version, checkpoint and manifest hashes, settings). Those hashes are committed and tagged
`scoring-predictions` before the label file is opened (§10).

Ranking: classes are ordered by softmax probability, ties broken by the lower class index
(§2 "Top-k correct"), which torch.topk does not guarantee.

Model input is exactly evaluate_real.py's: parse_real_pattern (edge fill; zero fill with
--fill zero, §9.2), the float radial image via pattern_to_model_input, or
pattern_to_model_input_1d. --input-8bit quantizes the radial image as in training,
np.round(img * 255) / 255 (§5.4 sensitivity); it does not apply to 1D models.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.simpod.radial_image import generate_radial_image  # noqa: E402
from preprocessing.simpod.xrd_simulate import XrdSimulationError  # noqa: E402
from training.config import INPUT_SIZE  # noqa: E402
from training.eval_utils import pick_device  # noqa: E402
from training.evaluate_real import parse_real_pattern, pattern_to_model_input_1d  # noqa: E402
from training.model import build_model  # noqa: E402
from training.model_1d import build_model_1d  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rank(probs: np.ndarray, k: int = 5) -> list[int]:
    """Top-k class indices by probability, ties to the lower index."""
    order = np.lexsort((np.arange(probs.size), -probs))
    return order[:k].tolist()


def image_input(pattern, input_size: int, quantize: bool) -> torch.Tensor:
    """pattern_to_model_input, with the optional 8-bit quantization of the radial image."""
    image = generate_radial_image(pattern)
    if quantize:
        image = np.round(image * 255) / 255
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    if tensor.shape[-1] != input_size:
        tensor = torch.nn.functional.interpolate(tensor, size=(input_size, input_size),
                                                 mode="bilinear", align_corners=False)
    return tensor.repeat(1, 3, 1, 1)


def load_model(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    modality = ckpt.get("modality", "image")
    input_size = int(ckpt.get("input_size", INPUT_SIZE))
    model = (build_model_1d(ckpt["backbone"]) if modality == "1d"
             else build_model(ckpt["backbone"], pretrained=False)).to(device).float()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, modality, input_size


def patterns(manifest: Path, original20_dir: Path | None) -> list[tuple[str, Path]]:
    with open(manifest) as f:
        rows = list(csv.DictReader(f))
    if any(k not in ("pattern_id", "file", "sha256", "in_P") for k in rows[0]):
        raise SystemExit(f"{manifest} has columns beyond the unlabeled manifest; refusing (§10)")
    items = []
    for r in rows:
        p = manifest.parent / r["file"]
        if sha256(p) != r["sha256"]:
            raise SystemExit(f"{p}: hash differs from the manifest")
        items.append((r["pattern_id"], p))
    if original20_dir:
        items += [(f"O-{p.stem}", p) for p in sorted(original20_dir.iterdir()) if p.is_file()]
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--original20-dir", type=Path)
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fill", choices=("edge", "zero"), default="edge")
    ap.add_argument("--input-8bit", action="store_true")
    ap.add_argument("--device", default=None, help="cpu, mps or cuda; default: pick_device()")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; predictions are written once")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else pick_device()
    items = patterns(args.manifest, args.original20_dir)
    with open(args.models) as f:
        roles = list(csv.DictReader(f))

    inputs: dict[str, object] = {}
    skipped: dict[str, str] = {}
    for pid, path in items:
        try:
            inputs[pid] = parse_real_pattern(path, fill=args.fill)
        except (XrdSimulationError, ValueError) as exc:
            skipped[pid] = str(exc)

    run = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "device": str(device),
           "precision": "fp32", "torch": torch.__version__, "python": platform.python_version(),
           "fill": args.fill, "input_8bit": args.input_8bit, "manifest_sha256": sha256(args.manifest),
           "n_patterns": len(items), "parse_failures": skipped, "models": {}, "missing_checkpoints": []}
    torch.set_grad_enabled(False)
    for role in roles:
        suffix = ".pt" if role["tag"].endswith("_bestalt") else "_best.pt"
        hits = sorted(args.checkpoint_dir.glob(f"*_{role['tag']}{suffix}"))
        hits = [h for h in hits if "_attempt" not in h.name]
        if len(hits) != 1:
            run["missing_checkpoints"].append({"tag": role["tag"], "found": [h.name for h in hits]})
            continue
        ckpt = hits[0]
        model, modality, input_size = load_model(ckpt, device)
        ids, probs_all, preds = [], [], []
        for pid, pattern in inputs.items():
            x = (pattern_to_model_input_1d(pattern) if modality == "1d"
                 else image_input(pattern, input_size, args.input_8bit))
            probs = torch.softmax(model(x.to(device)).float(), dim=1)[0].cpu().numpy().astype(np.float64)
            ids.append(pid)
            probs_all.append(probs.astype(np.float32))
            preds.append([c + 1 for c in rank(probs)])
        with open(args.out / f"{role['tag']}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pattern_id", "pred1", "pred2", "pred3", "pred4", "pred5"])
            for pid, p in zip(ids, preds):
                w.writerow([pid, *p])
        np.save(args.out / f"{role['tag']}.softmax.npy", np.stack(probs_all))
        run["models"][role["tag"]] = {"checkpoint": ckpt.name, "sha256": sha256(ckpt), "modality": modality}
        print(f"scored {role['tag']} ({len(ids)} patterns)")
    run["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.out / "run.json").write_text(json.dumps(run, indent=2))
    lines = [f"{sha256(p)}  {p.name}" for p in sorted(args.out.iterdir()) if p.name != "SHA256SUMS"]
    (args.out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}; commit SHA256SUMS and tag scoring-predictions BEFORE opening labels")


if __name__ == "__main__":
    main()
