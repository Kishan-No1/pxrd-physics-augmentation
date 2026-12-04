#!/usr/bin/env python3
"""Sanity-check smoke test: is the preprocessed data actually ML-ready?

Pulls a random sample of 'ok' structures straight from the manifest (not a
fixed slice), loads their JSON records, and trains a small classifier to
predict crystal system (7 classes, derived from the space-group IT number)
from the diffractogram vector alone. This is not a real research model --
it's a fast integrity check with two purposes:

  1. Structural: every sampled JSON parses, has a 10,824-point diffractogram,
     intensities in [0,1], and an atom count inside the paper's filter.
  2. Physical: if the simulated diffractograms genuinely encode the crystal
     structure (as opposed to being garbage/noise from a broken simulator),
     a trivial classifier should predict crystal system well above the
     majority-class baseline. Crystal system is a strong determinant of
     peak positions, so this is a low bar the real physics should clear
     easily -- failing it would mean the simulation step is broken.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

PREP_DIR = Path(__file__).resolve().parent.parent
MANIFEST_DB = PREP_DIR / "output" / "manifests" / "manifest.sqlite"
JSON_DIR = PREP_DIR / "output" / "json"
N_SAMPLES = 4000
DOWNSAMPLE_STRIDE = 8  # 10824 -> ~1353 features
SEED = 42

# IT space-group-number ranges -> crystal system (standard crystallography).
IT_RANGES = [
    (1, 2, "triclinic"),
    (3, 15, "monoclinic"),
    (16, 74, "orthorhombic"),
    (75, 142, "tetragonal"),
    (143, 167, "trigonal"),
    (168, 194, "hexagonal"),
    (195, 230, "cubic"),
]


def crystal_system(it_number: int) -> str | None:
    for lo, hi, name in IT_RANGES:
        if lo <= it_number <= hi:
            return name
    return None


def json_path_for(cod_id: str) -> Path:
    return JSON_DIR / cod_id[0] / f"{cod_id}.json"


def sample_ok_ids(n: int) -> list[str]:
    conn = sqlite3.connect(MANIFEST_DB)
    rows = conn.execute(
        "SELECT cod_id FROM processed WHERE status = 'ok' ORDER BY RANDOM() LIMIT ?", (n,)
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    print(f"Sampling {N_SAMPLES} random 'ok' structures from the manifest...")
    ids = sample_ok_ids(N_SAMPLES)
    print(f"  got {len(ids)} candidate IDs")

    X, y, skipped = [], [], Counter()
    struct_check_fail = 0

    for cod_id in ids:
        path = json_path_for(cod_id)
        if not path.exists():
            skipped["missing_file"] += 1
            continue
        try:
            with open(path) as f:
                rec = json.load(f)
        except Exception:
            skipped["bad_json"] += 1
            continue

        diff = rec.get("diffractogram", {})
        intensity = diff.get("intensity")
        n_atoms = rec.get("n_atoms_asymmetric_unit")
        sg = rec.get("space_group", {})
        it_number = sg.get("it_number")

        # --- structural sanity checks (integrity, not ML) ---
        ok = True
        if not intensity or len(intensity) != 10824:
            ok = False
        elif not (4 < (n_atoms or 0) <= 256):
            ok = False
        elif it_number is None:
            ok = False
        else:
            arr = np.asarray(intensity, dtype=np.float64)
            if np.isnan(arr).any() or arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6:
                ok = False
            elif not np.isclose(arr.max(), 1.0, atol=1e-3):
                ok = False
        if not ok:
            struct_check_fail += 1
            skipped["failed_struct_check"] += 1
            continue

        label = crystal_system(it_number)
        if label is None:
            skipped["unmapped_it_number"] += 1
            continue

        X.append(arr[::DOWNSAMPLE_STRIDE])
        y.append(label)

    print(f"\nUsable samples: {len(X)} / {len(ids)}  (skipped: {dict(skipped)})")
    print(f"Structural integrity failures: {struct_check_fail}")

    if len(X) < 200:
        print("FAIL: too few usable samples to run a meaningful smoke test.")
        sys.exit(1)

    X = np.vstack(X)
    y = np.array(y)

    label_counts = Counter(y)
    print(f"\nClass distribution (crystal system): {dict(label_counts)}")
    majority_baseline = label_counts.most_common(1)[0][1] / len(y)
    print(f"Majority-class baseline accuracy: {majority_baseline:.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # class_weight='balanced' + macro-F1 as the headline metric: with ~half
    # the sample monoclinic, raw accuracy is dominated by the majority class
    # and tells us almost nothing about whether the minor classes carry
    # real signal.
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=20, class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print(f"\n=== Real model ===")
    print(f"Test accuracy: {acc:.3f}  |  macro-F1: {f1_macro:.3f}  (train={len(X_train)}, test={len(X_test)})")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Shuffled-label control: proves the signal isn't a leakage artifact.
    y_train_shuffled = np.random.permutation(y_train)
    clf_shuf = RandomForestClassifier(
        n_estimators=300, max_depth=20, class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    clf_shuf.fit(X_train, y_train_shuffled)
    y_pred_shuf = clf_shuf.predict(X_test)
    acc_shuf = accuracy_score(y_test, y_pred_shuf)
    f1_macro_shuf = f1_score(y_test, y_pred_shuf, average="macro", zero_division=0)
    print(f"Shuffled-label control -- accuracy: {acc_shuf:.3f}  macro-F1: {f1_macro_shuf:.3f} "
          f"(should be near chance)")

    print(f"\n=== Verdict ===")
    signal_ok = f1_macro > f1_macro_shuf + 0.10
    struct_ok = struct_check_fail / len(ids) < 0.05
    print(f"Structural integrity: {'PASS' if struct_ok else 'FAIL'} "
          f"({struct_check_fail}/{len(ids)} failed checks)")
    print(f"Physical signal present: {'PASS' if signal_ok else 'FAIL'} "
          f"(real macro-F1={f1_macro:.3f} vs shuffled macro-F1={f1_macro_shuf:.3f})")
    if struct_ok and signal_ok:
        print("\nOVERALL: PASS -- preprocessed data is structurally valid and ML-ready.")
    else:
        print("\nOVERALL: FAIL -- investigate before proceeding.")
        sys.exit(1)


if __name__ == "__main__":
    main()
