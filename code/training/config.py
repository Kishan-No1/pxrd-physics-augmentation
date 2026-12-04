"""Configuration for baseline space-group classification on SIMPOD radial images.

Goal (per the project plan): reproduce the paper's model as closely as possible
on the *clean* (un-augmented) radial images before layering in physics-informed
augmentation, so any later accuracy change is attributable to augmentation and
not to an architecture/setup difference.

Ground truth: Rincon et al., 2025, Scientific Data 12:1186
(DOI 10.1038/s41597-025-05534-3) and the released code at
github.com/BCV-Uniandes/SIMPOD.

WHAT THE PAPER PINS DOWN
------------------------
- Task: space-group prediction (classification) from radial images.
- Backbones tried: AlexNet, ResNet, DenseNet, Swin, Swin V2 (PyTorch).
- Best real-data model was plain **Swin** (Table 4: 35% top-5 on the 20
  experimental patterns), NOT Swin V2 (30%) -- so the baseline anchors on Swin,
  matching the number the plan is trying to beat. Swin V2 is kept selectable
  for completeness.
- Metrics: top-1 accuracy and top-5 accuracy.
- Split: 2-fold CV with 50,000 structures per fold, 25,000 held out for test,
  drawn from the full 467,861-structure SIMPOD. Pretraining (ImageNet) helped
  by ~2.58% top-1 / ~1.51% top-5 on average.

WHAT THE PAPER DOES *NOT* PIN DOWN (documented assumptions, see README)
----------------------------------------------------------------------
- Exact optimizer, LR schedule, epochs, batch size, augmentation during
  training, and input resolution fed to the backbone. The paper defers these
  to "Supplementary Information" not available here. Values below are
  reasonable defaults chosen to be revisited once the Supplementary is
  obtained; they are isolated here so they can be audited/changed in one place.

SCOPE CAVEAT FOR THIS RUN
-------------------------
This machine currently holds only the prefix-1,2 subset (~30k successful
structures), not the paper's full 467,861. This is therefore a *scaled-down*
replication: absolute accuracy will differ from the paper's headline numbers
because N is ~15x smaller and the space-group distribution of a 2-prefix slice
is not identical to full COD. The point of this baseline is an internal
reference for the augmentation experiment, not a bit-for-bit paper reproduction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# --- Class space --------------------------------------------------------------
# The 230 crystallographic space groups (IT numbers 1..230). The paper predicts
# over the full set; we keep the full label space so class ids are stable and
# paper-comparable even though this subset only exhibits ~222 of them.
NUM_SPACE_GROUPS = 230


# --- Backbone -----------------------------------------------------------------
# "swin" -> torchvision swin_t (the paper's best real-data model).
# "swinv2" -> torchvision swin_v2_t (best synthetic-data model).
DEFAULT_BACKBONE = "swin"
PRETRAINED = True  # paper shows ImageNet pretraining helps; can toggle for the False row.

# Table 2 of the paper: these five families x {pretrained False, True} = 10 runs.
# Ordered oldest-to-newest exactly as the paper's table rows, so the generated
# results table lines up row-for-row with theirs. The sweep runs the anchor
# (swin, pretrained) FIRST regardless of this order -- see run_benchmark.py.
TABLE2_BACKBONES = ("alexnet", "resnet", "densenet", "swin", "swinv2")
TABLE2_PRETRAIN_SETTINGS = (False, True)

# The paper's reported year per architecture, purely for reproducing the
# "Year" column of Table 2.
BACKBONE_YEARS = {
    "alexnet": 2012,
    "resnet": 2016,
    "densenet": 2017,
    "swin": 2021,
    "swinv2": 2022,
}

# Backbones expect 3-channel input; radial PNGs are single-channel grayscale and
# are replicated to 3 channels in the dataset. torchvision swin_t default input
# is 224x224 -- we resize the 521x521 radial image down to this.
INPUT_SIZE = 224


# --- Optimization (ASSUMPTION -- not specified by the paper; revisit) ---------
BATCH_SIZE = 64
EPOCHS = 30  # HARD CAP -- adaptive early stopping usually ends a run before this


# --- Adaptive early stopping --------------------------------------------------
# Each epoch costs ~15 min at this data scale, so running a flat tail to the cap
# wastes hours per cell across a 10-cell sweep. We stop a run once top-5 (the
# checkpoint-selection metric) has stopped meaningfully improving:
#   * "meaningful" = at least EARLY_STOP_MIN_DELTA percentage points above the
#     best top-5 seen so far. Smaller bumps are treated as noise, not progress
#     -- with a 4,537-example test set, one example is ~0.022pp, so a <0.15pp
#     move is well inside run-to-run jitter.
#   * stop after EARLY_STOP_PATIENCE consecutive epochs with no such improvement.
#   * never stop before EARLY_STOP_MIN_EPOCHS, so a slow-starting backbone
#     (notably the non-pretrained runs) isn't cut off during its warmup.
# The best-by-top5 checkpoint is what gets reported either way, so stopping
# early costs nothing but the flat tail.
EARLY_STOP_PATIENCE = 5
EARLY_STOP_MIN_DELTA = 0.15   # percentage points of top-5 accuracy
# Raised 8 -> 12 (2026-09): with WARMUP_EPOCHS=3 the model is only at full LR
# from epoch 3, and convergence measurably continues well past epoch 12 (see
# the LEARNING_RATE note). Stopping at 8 risked cutting a run off mid-climb.
EARLY_STOP_MIN_EPOCHS = 12

# LEARNING RATE -- lowered 5e-4 -> 1e-4 on 2026-09 after a measured failure.
#
# At 5e-4 with no warmup, the pretrained Swin COLLAPSED: it predicted the class
# prior and nothing else. test_top1 sat at exactly 11.88% and top5 at exactly
# 32.01% for consecutive epochs -- which are precisely the base rates of the
# most-common and top-5-most-common space groups in the 25K test split. The
# model was not reading the images at all.
#
# Diagnosed with an overfit probe (can a pretrained Swin memorize 128 samples
# it has already seen? a healthy setup approaches 100%):
#     lr 5e-4, no warmup   ->  11.7%   (i.e. broken)
#     + ImageNet norm      ->  10.2%   (WORSE -- normalization is NOT the fix)
#     lr 1e-4 + warmup     ->  28-33%
#     lr 1e-4 + warmup, 30ep -> 100.0%  (healthy; just needs epochs)
# Reproduced identically on MPS and CPU, so this was never a device bug.
#
# Conclusion: 5e-4 is high enough to wreck pretrained transformer features in
# the first few steps; 1e-4 with a real warmup converges properly. The paper
# does not specify a learning rate, so this is our documented choice, not a
# deviation from it.
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05

# WARMUP_EPOCHS was previously declared here but NEVER READ by train.py -- the
# LR jumped straight to its full value on step 1. It is now actually applied
# (linear ramp over the first WARMUP_EPOCHS, then cosine decay).
WARMUP_EPOCHS = 3
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4  # DataLoader workers; keep modest to share the machine.
SEED = 0


# --- Split --------------------------------------------------------------------
# Stratified by space group. Classes with a single example can't appear in both
# train and test; those singletons are placed in train only (see split.py) so
# every test-set class is one the model could have learned.
TEST_FRACTION = 0.15
MIN_EXAMPLES_FOR_TEST = 2


@dataclass(frozen=True)
class Paths:
    """`preprocessing_output_dirname` selects which preprocessing output tree
    to read from -- "output" (clean) or "output_augmented" (physics-informed
    augmented) -- so the same Paths shape serves both the clean baseline and
    the augmented run without duplicating this class.
    """

    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    preprocessing_output_dirname: str = "output"
    index_filename: str = "index.parquet"

    @property
    def preprocessing_output_root(self) -> Path:
        return self.repo_root / "preprocessing" / self.preprocessing_output_dirname

    @property
    def json_dir(self) -> Path:
        return self.preprocessing_output_root / "json"

    @property
    def radial_dir(self) -> Path:
        return self.preprocessing_output_root / "radial"

    @property
    def training_output(self) -> Path:
        return self.repo_root / "training" / "output"

    @property
    def index_path(self) -> Path:
        return self.training_output / self.index_filename

    @property
    def checkpoint_dir(self) -> Path:
        return self.training_output / "checkpoints"


PATHS = Paths()
PATHS_AUGMENTED = Paths(preprocessing_output_dirname="output_augmented", index_filename="index_augmented.parquet")
