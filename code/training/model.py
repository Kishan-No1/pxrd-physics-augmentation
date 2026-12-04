"""Backbone factory: the paper's five CV architectures with a 230-way head.

Uses torchvision's implementations (the paper is PyTorch-based). The classifier
head is replaced with a fresh Linear(->230). When `pretrained=True`, ImageNet
weights load for the feature extractor -- the paper reports pretraining helps.

The paper (Table 2) names five architecture *families* -- AlexNet, ResNet,
DenseNet, Swin, Swin V2 -- but not the depth/width of the middle three. We use
the canonical reference variants (resnet50, densenet121) and the tiny Swins, and
flag those depths as a documented assumption rather than a paper-stated fact.

Head location differs per family, which is why the swap is table-driven rather
than a single hardcoded attribute:
  * alexnet / densenet -> `.classifier` (Sequential for alexnet, Linear for densenet)
  * resnet             -> `.fc`
  * swin / swinv2      -> `.head`
"""

from __future__ import annotations

import torch.nn as nn
import torchvision.models as tvm

from training.config import NUM_SPACE_GROUPS

# name -> (constructor, ImageNet weights enum, head attribute)
_BACKBONES = {
    "alexnet": (tvm.alexnet, tvm.AlexNet_Weights.IMAGENET1K_V1, "classifier"),
    "resnet": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V1, "fc"),
    "densenet": (tvm.densenet121, tvm.DenseNet121_Weights.IMAGENET1K_V1, "classifier"),
    "swin": (tvm.swin_t, tvm.Swin_T_Weights.IMAGENET1K_V1, "head"),
    "swinv2": (tvm.swin_v2_t, tvm.Swin_V2_T_Weights.IMAGENET1K_V1, "head"),
}

BACKBONES = tuple(_BACKBONES)


def _replace_head(model: nn.Module, head_attr: str, num_classes: int) -> None:
    """Swap the final classifier for a fresh Linear(->num_classes), in place.

    AlexNet's `.classifier` is a Sequential whose *last* element is the Linear;
    every other family here exposes the Linear directly.
    """
    head = getattr(model, head_attr)
    if isinstance(head, nn.Sequential):
        last_idx = len(head) - 1
        head[last_idx] = nn.Linear(head[last_idx].in_features, num_classes)
    else:
        setattr(model, head_attr, nn.Linear(head.in_features, num_classes))


def build_model(backbone: str, *, pretrained: bool, num_classes: int = NUM_SPACE_GROUPS) -> nn.Module:
    if backbone not in _BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; choose from {sorted(_BACKBONES)}")
    ctor, weights, head_attr = _BACKBONES[backbone]
    model = ctor(weights=weights if pretrained else None)
    _replace_head(model, head_attr, num_classes)
    return model
