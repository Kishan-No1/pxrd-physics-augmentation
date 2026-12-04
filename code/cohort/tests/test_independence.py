"""§6.5 independence rule, including the 2026-11-15 fallback for original-20 samples whose formula
is unknown (§12) and the element-set comparison for formula text that cannot be reduced."""

import csv
from pathlib import Path

import pytest

import build_cohort as bc

HERE = Path(__file__).resolve().parent
COHORT = HERE.parent


def row(sid, label, formula=None, text=None):
    return {"source": "rruff", "source_id": sid, "sample_id": "", "data_hash": sid, "label": label,
            "reduced_formula": formula, "formula_text": text, "contributor": "RRUFF",
            "temp_K": None, "flags": [], "measurement_date": None}


def removed(kept, original20, fallback=None):
    return {r["source_id"]: why for r, why in bc.independence_removals(kept, original20, fallback)}


def test_element_set_reads_rruff_notation():
    assert bc.element_set("(Mg,Fe^2+^)_2_SiO_4_") == {"Mg", "Fe", "Si", "O"}
    assert bc.element_set("Ni(C_2_O_4_)·2H_2_O") == {"Ni", "C", "O", "H"}
    assert bc.element_set("CoCO3") == {"Co", "C", "O"}
    assert bc.element_set("REE") == frozenset() and bc.element_set(None) == frozenset()


def test_registered_rule_and_unreducible_formula_text():
    o20 = {("SnO", 129), ("Bi2S3", 62)}
    kept = [row("a", 129, "SnO"),                       # registered match
            row("b", 62, None, "(Bi,Sb)_2_S_3_"),        # element set Bi,Sb,S != Bi,S: kept
            row("c", 62, None, "Bi_2_S_3_ (impure)"),    # element set Bi,S + SG 62: removed
            row("d", 129, "SnO2")]                       # other formula: kept
    assert removed(kept, o20) == {"a": "s65_matches_original20", "c": "s65_matches_original20_elements"}


def test_fallback_rules():
    fb = [{"sample": "Org", "rule": "organic", "elements": frozenset(), "require_any": frozenset(), "sg": 14},
          {"sample": "BSFC", "rule": "composition_within", "elements": frozenset({"Ba", "Sr", "Fe", "Cu", "O"}),
           "require_any": frozenset({"Fe", "Cu"}), "sg": 221},
          {"sample": "Ba6Mn5", "rule": "shares_element", "elements": frozenset({"Ba", "Mn"}),
           "require_any": frozenset(), "sg": 194}]
    kept = [row("org14", 14, "C6H12O6"),        # organic in SG 14: removed
            row("inorg14", 14, "CaSO4"),         # inorganic in SG 14: kept
            row("org15", 15, "C6H12O6"),         # organic, other SG: kept
            row("srfe", 221, "SrFeO3"),          # within Ba-Sr-Fe-Cu-O and has Fe: removed
            row("srti", 221, "SrTiO3"),          # Ti outside the set: kept
            row("bao", 221, "BaO"),              # within the set but no Fe or Cu: kept
            row("mn194", 194, "MnAs"),           # shares Mn: removed
            row("ni194", 194, "NiAs"),           # shares nothing: kept
            row("blank194", 194, None, "")]      # composition unknown, same SG: removed
    got = removed(kept, set(), fb)
    assert set(got) == {"org14", "srfe", "mn194", "blank194"}
    assert set(got.values()) == {"s65_fallback_unknown_original20"}


def test_fallback_file_covers_every_unknown_sample():
    o20 = COHORT / "original20.csv"
    _, unknown = bc.load_original20(o20)
    fb = bc.load_fallback(COHORT / "original20_fallback.csv", o20, unknown)
    # len(unknown) was 13 until Sergio's reply (2026-11-16, 10 formulas); follow the file, not a count.
    assert sorted(f["sample"] for f in fb) == sorted(unknown) and len(fb) == len(unknown)
    sg = {r["sample"]: int(r["space_group_it_number"]) for r in csv.DictReader(open(o20))}
    assert all(f["sg"] == sg[f["sample"]] for f in fb)


def test_fallback_applies_only_to_samples_still_unknown(tmp_path):
    o20 = tmp_path / "o20.csv"
    rows = list(csv.DictReader(open(COHORT / "original20.csv")))
    _, before = bc.load_original20(COHORT / "original20.csv")
    if not before:
        pytest.skip("every original-20 formula is known")
    answered = before[0]
    for r in rows:
        if r["sample"] == answered:
            r["reduced_formula"] = "GdCaO2"         # an answer arrived for one more sample
    with open(o20, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    _, unknown = bc.load_original20(o20)
    fb = bc.load_fallback(COHORT / "original20_fallback.csv", o20, unknown)
    assert len(fb) == len(before) - 1 and answered not in {f["sample"] for f in fb}


def test_missing_fallback_row_refuses(tmp_path):
    bad = tmp_path / "fb.csv"
    bad.write_text("sample,rule,elements,require_any,basis\nBaSrFeCu,organic,,,x\n")
    _, unknown = bc.load_original20(COHORT / "original20.csv")
    with pytest.raises(SystemExit):
        bc.load_fallback(bad, COHORT / "original20.csv", unknown)
