"""Shared top-1/top-5 evaluation, used by both train.py and evaluate_real.py
so the two scripts can never silently diverge on how accuracy is computed."""

from __future__ import annotations

import time

import torch


@torch.no_grad()
def predict_models(models, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample top-5 predictions for an ENSEMBLE of models.

    Returns ``(pred5, labels)`` as CPU int64 tensors of shape (N, 5) and (N,),
    in loader order. With ``shuffle=False`` -- which every evaluation loader in
    this repo uses -- row i corresponds to row i of the dataframe the dataset
    was built from, so predictions can be joined back to ``cod_id`` without
    carrying ids through the dataloader.

    Per-batch logits are averaged across models before the topk, which is
    exactly what the paper's Test.py does: it loads the fold1 and fold2
    checkpoints and scores ``(output1 + output2)/2``. Every published Table 2
    number is therefore a two-model ensemble, not a single model. Averaging
    logits (not softmax probabilities) matches their code; for topk ordering
    the mean and the sum are equivalent, the mean is used for exactness.

    Class ids are 0-based here, as everywhere in training; add 1 to recover an
    International Tables space-group number.
    """
    for m in models:
        m.eval()
    if len(loader) == 0:
        raise ValueError(
            "empty evaluation loader -- the dataset has no rows (or fewer than one batch). "
            "Usually a fold table whose split has no members: check that the augmented corpus "
            "covers BOTH folds, not just the one being trained on."
        )
    preds, targets = [], []
    # Heartbeat. Evaluation is silent by nature, so on a rented card a stalled
    # eval loader looks exactly like a slow one -- and the two DataLoader
    # deadlocks this project already hit both happened at an epoch boundary
    # where loaders are torn down and respawned. Printing every 60s makes the
    # log continuous, so "no output for 5 minutes" is an unambiguous stall
    # signal rather than a guess.
    t0 = last = time.time()
    for i, (images, labels) in enumerate(loader, 1):
        images = images.to(device)
        logits = torch.stack([m(images) for m in models]).mean(dim=0)
        _, pred5 = logits.topk(5, dim=1)
        preds.append(pred5.cpu())
        targets.append(labels.cpu())
        now = time.time()
        if now - last >= 60.0:
            print(f"    eval {i}/{len(loader)} batches ({now - t0:.0f}s)", flush=True)
            last = now
    return torch.cat(preds), torch.cat(targets)


def topk_rates(pred5: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    """Top-1/top-5 percentages from per-sample predictions.

    The paper's Test.py sums over the 5 predicted indices; since topk returns 5
    distinct classes, that is equivalent to ``.any()`` over the row.
    """
    correct = pred5.eq(labels.view(-1, 1))
    total = labels.numel()
    return 100.0 * correct[:, 0].sum().item() / total, 100.0 * correct.any(dim=1).sum().item() / total


@torch.no_grad()
def evaluate_models(models, loader, device) -> tuple[float, float]:
    """Top-1/top-5 for an ENSEMBLE of models.

    Delegates to ``predict_models`` so the aggregate rates and the per-sample
    predictions written for the paired statistics can never disagree -- the
    same reason this module exists at all. A one-element list is the
    single-model case, and ``evaluate`` delegates here.
    """
    return topk_rates(*predict_models(models, loader, device))


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, float]:
    return evaluate_models([model], loader, device)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
