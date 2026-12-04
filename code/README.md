# Code for the journal paper

Code for *Physics-informed augmentation improves space-group classification of measured powder diffraction patterns* (K. Paschapur, submitted to J. Appl. Cryst.). The paths below are the paths the pre-registration hashes refer to.

## Check the code against the registration

Every file locked by the registration is here unchanged. From this folder:

```bash
grep -v -E "  (training/output/|cohort/original20)" ../preregistration/amendmentA/code.sha256 | shasum -a 256 -c
```

All 102 lines should print `OK`. Five lines are left out on purpose:
- three training-data inputs (`training/output/*`): the fold table and the cached simulated patterns (about 2.7 GB), rebuilt from the simulated COD patterns by `training/cache_patterns.py` and checkable against the same hashes;
- two lists of the 20 development patterns' formulas (`cohort/original20*.csv`): they describe samples provided privately by the SIMPOD authors, so they are not redistributed.

## What is where

| Folder | What it does | Paper |
|---|---|---|
| `preprocessing/` | Powder pattern simulation (Dans_Diffraction), radial images, physics-informed augmentation | Sections 3.1, 3.3–3.4 |
| `training/` | Training (`train.py`, `model.py`, `model_1d.py`), blind scoring (`score_cohort.py`), registered analysis (`run_analysis.py`, `prereg_stats.py`), synthetic deduplication | Sections 3.3–3.5, 4 |
| `cohort/` | Download log, cohort builder (Cu Kα₁ conversion, labels, clusters, twin levels), label audit | Section 3.2 |
| `cloud/` | Scripts that ran the 38 training runs on rented GPUs | Section 3.5 |
| `docs/journal_extension/` | Registration tooling (Stage 1, Amendment A, Stage 3 runner and preflight) | Section 4.1 |
| `training/exploratory_*.py`, `training/audit_recompute.py` | Unregistered analyses written after Stage 3 (marked as such in each file), and an independent recomputation of the confirmatory results | Sections 5.8–5.12 |
| `docs/manuscript/drafts/make_*.py` | Figures | Figs 1–9 |

## Environments

- Cohort builder: `cohort/pyproject.toml` with the lock file `cohort/uv.lock`.
- Training and scoring: the package versions are frozen in `../preregistration/amendmentA/freeze_scoring.txt` (scoring device and precision in `device.json`).

## Data and models

Checkpoints of the 38 new runs, the cohort manifest and labels, and the per-pattern predictions are in a separate Zenodo dataset record: doi:10.5281/zenodo.24844357. opXRD is CC BY 4.0 (Zenodo record 15298026); RRUFF files are referenced by their RRUFF identifiers and must be downloaded from RRUFF.

## Licence

Code: MIT (`LICENSE`). Pre-registration files: CC BY 4.0 (see the top-level README).
