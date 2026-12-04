"""Stage 3 scripts: tie-breaking, crystal systems, power simulation, the model role map."""

import csv
from pathlib import Path

import numpy as np
import pytest

from training import power_sim, run_analysis
from training.score_cohort import rank

COD = Path(__file__).resolve().parents[2]


def test_rank_breaks_ties_by_lower_class_index():
    p = np.zeros(230)
    p[[7, 3, 200]] = 0.2
    p[50] = 0.3
    assert rank(p, 5) == [50, 3, 7, 200, 0]


def test_crystal_system_boundaries():
    cs = run_analysis.crystal_system
    assert [cs(n) for n in (1, 2, 3, 15, 16, 74, 75, 142, 143, 167, 168, 194, 195, 230)] == [
        "triclinic", "triclinic", "monoclinic", "monoclinic", "orthorhombic", "orthorhombic", "tetragonal",
        "tetragonal", "trigonal", "trigonal", "hexagonal", "hexagonal", "cubic", "cubic"]
    with pytest.raises(ValueError):
        cs(231)


def test_power_sim_effect_and_null():
    rng = np.random.default_rng(0)
    d = power_sim.simulate_d(rng, 20000, 5, 0.05, shared=False)
    assert abs(d.mean() - 0.05) < 0.005
    assert abs(power_sim.simulate_d(rng, 20000, 5, 0.0, shared=True).mean()) < 0.01
    with pytest.raises(ValueError):
        power_sim.simulate_d(rng, 10, 5, 0.30, shared=False)
    null = power_sim.run(100, 30, 5, [0.0], reps=200, B=500)
    assert all(r["power_H1"] < 0.06 for r in null["results"])


def test_role_map_covers_every_registered_model():
    rows = list(csv.DictReader(open(COD / "training/prereg_models.csv")))
    tags = [r["tag"] for r in rows]
    assert len(tags) == len(set(tags)) == 55
    def seeds(role, arm):
        return sorted(int(r["seed"]) for r in rows if (r["role"], r["arm"]) == (role, arm))
    for key in [("primary", "clean"), ("primary", "aug"), ("cnn1d", "clean"), ("cnn1d", "aug")] + \
               [("ablation", a) for a in ("full", "no_broadening", "no_background", "no_noise", "no_zero_shift", "no_texture")]:
        assert seeds(*key) == [0, 1, 2, 3, 4], key
    # The 15 frozen checkpoints of §5.1 must each resolve to exactly one file through the map's tags.
    frozen = COD / "training/output/checkpoints"
    s51 = ["psclean521_fold0", "psaug521_fold0", "psclean521_fold1", "psaug521_fold1", "psclean521_fold0_s1",
           "psaug521_fold0_s1", "psclean521_fold0_s2", "psaug521_fold0_s2", "psclean521_fold0_bestalt", "abl_full",
           "abl_no_broadening", "abl_no_background", "abl_no_noise", "abl_no_zero_shift", "abl_no_texture"]
    assert set(s51) <= set(tags)
    if frozen.exists():
        for tag in s51:
            suffix = ".pt" if tag.endswith("_bestalt") else "_best.pt"
            assert len(list(frozen.glob(f"*_{tag}{suffix}"))) == 1, tag
