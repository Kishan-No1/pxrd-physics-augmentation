"""1D CNN over the raw diffractogram -- the information-recovery extension.

WHY THIS EXISTS (and why it is not in the paper)
------------------------------------------------
The paper's five backbones all consume the 521x521 radial image. Measured over
40 real structures, the pipeline that feeds them retains only 26% of the
diffraction peaks by the time the model sees a 224x224 tensor (52% at the full
521x521 raster; the rasterisation itself is the lossy step, and our resize
halves it again). Space groups within a crystal system are distinguished by
SYSTEMATIC ABSENCES -- which specific reflections are missing -- so discarding
three quarters of the peaks removes precisely the evidence the task needs.

A 1D model reads the 10,824-point pattern directly and sees ~100% of the peaks.
Measured on this machine it is also 2.4x FASTER than Swin-T (0.264 vs 0.637
s/step at batch 64), because a 1D convolution over 10,824 points is far cheaper
than 2D attention over 224^2.

This is a deliberate EXTENSION, not part of the replication. The paper's Table 1
does evaluate 1D data, but via H2O AutoML on ~512 average-pooled features --
21x pooling, which destroys peak structure much as the rasteriser does. A
convolutional model on the full-resolution pattern is a different proposition
and, as far as we can tell, untested on this benchmark.

DESIGN NOTES
------------
* Kernel 7 with stride-2 pooling: the receptive field after 6 blocks spans
  ~450 raw points (~3.5 deg 2theta), wide enough to relate neighbouring
  reflections while still resolving individual peaks (typical peak width is
  0.01 deg = ~1.3 points).
* BatchNorm throughout: intensities are max-normalised to [0,1] and extremely
  sparse (most bins ~0), so per-channel normalisation matters more here than
  it does for natural images.
* Global average pooling, not flatten: makes the head independent of input
  length, so the same model accepts the 1,250-point downsampled pattern or the
  full 10,824 without change.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from training.config import NUM_SPACE_GROUPS


class ConvBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int = 7, pool: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(cin, cout, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(cout),
            nn.ReLU(inplace=True),
            nn.Conv1d(cout, cout, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Diffractogram1DCNN(nn.Module):
    """6-stage 1D CNN. 8.35M params (measured), comparable to DenseNet-121's 8M."""

    def __init__(self, num_classes: int = NUM_SPACE_GROUPS, width: int = 64, dropout: float = 0.3):
        super().__init__()
        chans = [1, width, width * 2, width * 4, width * 4, width * 8, width * 8]
        self.features = nn.Sequential(*[
            ConvBlock1d(chans[i], chans[i + 1]) for i in range(6)
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(chans[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        return self.head(self.features(x))


def build_model_1d(name: str = "cnn1d", *, num_classes: int = NUM_SPACE_GROUPS, **kw) -> nn.Module:
    """Mirrors training/model.py's build_model signature so train.py can switch
    on --modality without special-casing construction."""
    if name != "cnn1d":
        raise ValueError(f"unknown 1D model {name!r}; only 'cnn1d' exists")
    return Diffractogram1DCNN(num_classes=num_classes, **kw)
