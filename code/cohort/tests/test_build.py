"""End-to-end cohort build on a synthetic download folder that mimics real_data_external/."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sources as src
import synth

BUILDER = Path(__file__).resolve().parents[1] / "build_cohort.py"
SI, NACL, CSCL = synth.silicon(), synth.nacl(), synth.cscl()


def _cu(s, lo=5, hi=90):
    return synth.profile(s, 1.5406, lo, hi)


@pytest.fixture(scope="module")
def download(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("real_data_external")
    (root / "rruff").mkdir()
    (root / "opxrd").mkdir()
    x, y = _cu(SI)
    xn, yn = _cu(NACL)
    xp, yp = _cu(CSCL, 5, 60)
    xs, ys = _cu(SI, 60, 90)
    rruff = {
        # Halite: RAW + Processed + DIF -> RAW kept, Processed removed (§6.1)
        "Halite__R070292-1__Powder__Xray_Data_XY_RAW__7090.txt": synth.rruff_xy("Halite", "R070292-1", "NaCl", xn, yn),
        "Halite__R070292-1__Powder__Xray_Data_XY_Processed__7092.txt": synth.rruff_xy("Halite", "R070292-1", "NaCl", xn, yn),
        "Halite__R070292-1__Powder__DIF_File__7091.txt": synth.rruff_dif("Halite", "R070292-1", "Fm-3m"),
        # CsCl-type, Processed only -> kept and flagged Processed; wavelength in the XY header
        "Testite__R111111-1__Powder__Xray_Data_XY_Processed__1.txt":
            synth.rruff_xy("Testite", "R111111-1", "CsCl", xp, yp, {"WAVELENGTH": "1.5418"}),
        "Testite__R111111-1__Powder__DIF_File__2.txt": synth.rruff_dif("Testite", "R111111-1", "Pm-3m", None),
        # non-standard setting -> mapped through gemmi (registered since Nov 12), excluded in standard_only mode
        "Monoite__R222222-1__Powder__Xray_Data_XY_RAW__3.txt": synth.rruff_xy("Monoite", "R222222-1", "CaSO4", x, y),
        "Monoite__R222222-1__Powder__DIF_File__4.txt": synth.rruff_dif("Monoite", "R222222-1", "P2_1/n"),
        # no wavelength anywhere -> rule 4
        "Nowave__R333333-1__Powder__Xray_Data_XY_RAW__5.txt": synth.rruff_xy("Nowave", "R333333-1", "KCl", xn, yn),
        "Nowave__R333333-1__Powder__DIF_File__6.txt": synth.rruff_dif("Nowave", "R333333-1", "Fm-3m", None),
        # 60-90 deg only -> rule 5
        "Narrow__R444444-1__Powder__Xray_Data_XY_RAW__7.txt": synth.rruff_xy("Narrow", "R444444-1", "Ge", xs, ys),
        "Narrow__R444444-1__Powder__DIF_File__8.txt": synth.rruff_dif("Narrow", "R444444-1", "Fd-3m"),
        # silicon, matches the 'original 20' entry -> independence rule
        "Silicon__R555555-1__Powder__Xray_Data_XY_RAW__9.txt": synth.rruff_xy("Silicon", "R555555-1", "Si", x, y),
        "Silicon__R555555-1__Powder__DIF_File__10.txt": synth.rruff_dif("Silicon", "R555555-1", "Fd-3m"),
        # not powder X-ray
        "Halite__R070292-1__Raman_Data_RAW__11.txt": "##NAMES=Halite\n100, 5\n##END=\n",
    }
    (root / "rruff" / "XY_RAW.zip").write_bytes(synth.zip_bytes(rruff))

    mo_x, mo_y = synth.profile(NACL, 0.70930, 2.5, 42)
    j = synth.xrdpattern_json
    contributors = {
        "CNRS/7215603.json": j(xn, yn, institution="CNRS", filename="7215603.cif", spacegroup=41,
                               composition="NaCl", primary=1.54056, secondary=1.54439, structure=NACL),
        "CNRS/7999999.json": j(xn[:3000], yn[:3000], institution="CNRS", filename="7999999.cif", spacegroup=225,
                               composition="Na4Cl4", primary=1.54056, secondary=1.54439, structure=NACL),
        "USC/mo_nacl.json": j(mo_x, mo_y, institution="USC", filename="mo_nacl.xy", spacegroup=225,
                              composition="NaCl", primary=0.71359, secondary=0.70930),
        "USC/series_300K.json": j(xp, yp, institution="USC", filename="s1.xy", spacegroup=221, composition="CsCl",
                                  primary=1.54056, temp_K=300, measurement_date="2020-01-02"),
        "USC/series_500K.json": j(xp, yp * 1.1, institution="USC", filename="s2.xy", spacegroup=221,
                                  composition="CsCl", primary=1.54056, temp_K=500, measurement_date="2020-01-01"),
        # same compound, same contributor, no temperature: a separate measurement, not part of the series
        "USC/undated_cscl.json": j(xp, yp * 0.9, institution="USC", filename="u.xy", spacegroup=221,
                                   composition="CsCl", primary=1.54056),
        "USC/copy_of_rruff.json": j(xn, yn, institution="USC", filename="R070292_halite.xy", spacegroup=225,
                                    composition="NaCl", primary=1.54056),
        "HKUST/nowl.json": j(x, y, institution="HKUST(GZ)", filename="h1.xy", spacegroup=227, composition="Ge"),
        "HKUST/multi.json": j(x, y, institution="HKUST(GZ)", filename="h2.xy", spacegroup=227, composition="Ge",
                              n_phases=2, primary=1.54056),
        "INT/unlabelled.json": j(x, y, institution="INT", filename="i.xy", n_phases=0, primary=1.54056),
        "LBNL/film.json": j(x, y, institution="LBNL", filename="l.xy", spacegroup=221, composition="CsPbI3",
                            primary=1.2398),
        "IKFT/sim.json": j(x, y, institution="IKFT", filename="k.xy", spacegroup=227, composition="C",
                           primary=1.54056, is_simulated=True),
        "USC/broken.json": "{not json",
    }
    inner = synth.zip_bytes(contributors)
    (root / "opxrd" / "opxrd.zip").write_bytes(synth.zip_bytes({"opxrd/all.zip": inner}))

    folds = pd.DataFrame({"cod_id": ["7215603", "1234567"], "sg_number": [41, 2], "split": ["fold0", "fold1"]})
    folds.to_parquet(root / "folds.parquet")
    others = ["Ne", "Ar", "Kr", "Xe", "He", "Rn", "LiF", "KBr", "RbI", "CsF", "MgO", "CaO", "SrO", "BaO",
              "ZnS", "CdS", "GaN", "InP", "AlP"]
    (root / "original20.csv").write_text("sample,reduced_formula,space_group_it_number\nsi,Si,227\n"
                                         + "".join(f"x{k},{f},{k + 1}\n" for k, f in enumerate(others)))
    return root


def _build(download: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(BUILDER), "build", "--in-dir", str(download), "--out-dir", str(out),
                           "--folds", str(download / "folds.parquet"), "--original20",
                           str(download / "original20.csv"), *extra], capture_output=True, text=True)


def _rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def built(download, tmp_path_factory):
    out = tmp_path_factory.mktemp("cohort")
    res = _build(download, out)
    assert res.returncode == 0, res.stderr
    return out


def test_formats_parse(download):
    recs = list(src.iter_records(download / "rruff", download / "opxrd"))
    by = {r.source_id.split("!")[-1].split("/")[-1]: r for r in recs}
    raw = by["Halite__R070292-1__Powder__Xray_Data_XY_RAW__7090.txt"]
    assert (raw.kind, raw.sample_id, raw.sg_symbol, raw.wavelength_origin) == ("RAW", "R070292-1", "Fm-3m", "rruff_dif")
    assert raw.formula_text == "NaCl" and raw.two_theta.size > 1000
    assert "raw_exists" in by["Halite__R070292-1__Powder__Xray_Data_XY_Processed__7092.txt"].flags
    assert by["Testite__R111111-1__Powder__Xray_Data_XY_Processed__1.txt"].wavelength_origin == "file"
    cnrs = by["7215603.json"]
    assert (cnrs.contributor, cnrs.cod_id, cnrs.sg_number_field, cnrs.n_phases) == ("CNRS", "7215603", "41", 1)
    assert cnrs.structure is not None and cnrs.structure.composition.reduced_formula == "NaCl"
    assert cnrs.wavelength_primary == 1.54056 and cnrs.two_theta.size == len(_cu(NACL)[0])
    assert by["nowl.json"].wavelength_origin == "contributor_doc"
    assert "contributor_excluded" in by["film.json"].flags
    assert by["broken.json"].parse_error


def test_scoring_inputs_carry_no_labels(built):
    manifest = _rows(built / "unlabeled" / "manifest.csv")
    assert list(manifest[0]) == ["pattern_id", "file", "sha256", "in_P"]
    for row in manifest:
        assert (built / "unlabeled" / row["file"]).exists()
        assert row["pattern_id"].startswith("M")
    names = {p.name for p in (built / "unlabeled").rglob("*")}
    assert not any("label" in n or "Halite" in n for n in names)


def test_inclusion_and_exclusions(built):
    meta = {r["source_id"].split("!")[-1].split("/")[-1]: r for r in _rows(built / "labels" / "metadata.csv")}
    excl = {r["source_id"].split("!")[-1].split("/")[-1]: r["rule"] for r in _rows(built / "labels" / "exclusions.csv")}
    assert set(meta) == {"Halite__R070292-1__Powder__Xray_Data_XY_RAW__7090.txt",
                         "Testite__R111111-1__Powder__Xray_Data_XY_Processed__1.txt",
                         "Monoite__R222222-1__Powder__Xray_Data_XY_RAW__3.txt",
                         "7215603.json", "7999999.json", "mo_nacl.json", "series_300K.json", "nowl.json",
                         "undated_cscl.json"}
    assert excl["Halite__R070292-1__Powder__Xray_Data_XY_Processed__7092.txt"] == "s61_processed_but_raw_exists"
    assert excl["Halite__R070292-1__Powder__DIF_File__7091.txt"] == "r1_calculated_dif"
    assert excl["Halite__R070292-1__Raman_Data_RAW__11.txt"] == "not_a_powder_pattern_file"
    assert excl["Nowave__R333333-1__Powder__Xray_Data_XY_RAW__5.txt"] == "r4_no_wavelength"
    assert excl["Narrow__R444444-1__Powder__Xray_Data_XY_RAW__7.txt"] == "r5_coverage"
    assert excl["Silicon__R555555-1__Powder__Xray_Data_XY_RAW__9.txt"] == "s65_matches_original20"
    assert excl["copy_of_rruff.json"] == "s65_same_measurement_as_rruff"
    assert excl["series_500K.json"] == "s65_series_not_first_ambient"
    assert excl["film.json"] == "r1_contributor_excluded"
    assert excl["sim.json"] == "r1_calculated"
    assert excl["multi.json"] == "r2_multiphase"
    assert excl["unlabelled.json"] == "r2_unlabelled"
    assert excl["broken.json"] == "parse_failed"

    assert meta["mo_nacl.json"]["cu_native"] == "False" and meta["mo_nacl.json"]["anode"] == "Mo"
    assert meta["7215603.json"]["cu_native"] == "True"
    assert meta["Testite__R111111-1__Powder__Xray_Data_XY_Processed__1.txt"]["kind"] == "Processed"
    assert meta["7215603.json"]["twin_level"] == "train-twin"
    assert meta["7215603.json"]["cod_sg_agrees"] == "True"
    assert meta["7999999.json"]["twin_level"] == "pending_at_least_ambiguous"


def test_clusters_and_primary_set(built):
    meta = {r["source_id"].split("!")[-1].split("/")[-1]: r for r in _rows(built / "labels" / "metadata.csv")}
    # 7215603 (label 41) and 7999999 (label 225) differ in label but share a NaCl structure -> one cluster;
    # halite RAW, mo_nacl and 7999999 share (NaCl, 225) -> same cluster too
    nacl = ["7215603.json", "7999999.json", "mo_nacl.json", "Halite__R070292-1__Powder__Xray_Data_XY_RAW__7090.txt"]
    assert len({meta[k]["cluster_id"] for k in nacl}) == 1
    in_p = [k for k in nacl if meta[k]["in_P"] == "True"]
    assert len(in_p) == 1
    best = max(float(meta[k]["coverage"]) for k in nacl)
    assert float(meta[in_p[0]]["coverage"]) == best
    # equal coverage across sources: RRUFF wins the tie, whatever the archive names are
    cscl = ["Testite__R111111-1__Powder__Xray_Data_XY_Processed__1.txt", "series_300K.json", "undated_cscl.json"]
    assert len({meta[k]["cluster_id"] for k in cscl}) == 1
    assert [k for k in cscl if meta[k]["in_P"] == "True"] == [cscl[0]]
    flow = json.loads((built / "flow.json").read_text())
    assert flow["n_P"] == flow["n_clusters"] == len({r["cluster_id"] for r in meta.values()})
    assert flow["provisional"] is False


def test_labels_and_audit(built):
    labels = {r["pattern_id"]: r for r in _rows(built / "labels" / "labels.csv")}
    meta = {r["pattern_id"]: r for r in _rows(built / "labels" / "metadata.csv")}
    by_name = {meta[p]["source_id"].split("!")[-1].split("/")[-1]: labels[p] for p in labels}
    assert by_name["7215603.json"]["space_group_it_number"] == "41"
    assert by_name["Halite__R070292-1__Powder__Xray_Data_XY_RAW__7090.txt"]["label_route"] == "dans"
    audit = _rows(built / "labels" / "label_audit_sample.csv")
    assert len(audit) == len(labels)     # fewer than 30 patterns: all of them


def test_files_are_cu_equivalent_and_build_is_reproducible(built, download, tmp_path):
    for p in (built / "unlabeled" / "patterns").glob("*.xy"):
        raw = np.loadtxt(p, comments="#", delimiter=None)
        assert raw.shape[1] == 2 and np.all(np.diff(raw[:, 0]) > 0)
    again = tmp_path / "again"
    assert _build(download, again).returncode == 0
    for part in ("unlabeled", "labels"):
        assert (again / part / "SHA256SUMS").read_text() == (built / part / "SHA256SUMS").read_text()


def test_build_refuses_to_overwrite_and_needs_independence(built, download, tmp_path):
    res = _build(download, built)
    assert res.returncode != 0 and "already holds a build" in res.stderr
    res = subprocess.run([sys.executable, str(BUILDER), "build", "--in-dir", str(download),
                          "--out-dir", str(tmp_path / "x")], capture_output=True, text=True)
    assert res.returncode != 0 and "--original20" in res.stderr


def test_standard_only_mode_drops_non_standard_symbols(download, tmp_path):
    out = tmp_path / "standard_only"
    assert _build(download, out, "--sg-mode", "standard_only").returncode == 0
    meta = [r["source_id"] for r in _rows(out / "labels" / "metadata.csv")]
    assert not any("Monoite" in s for s in meta)
    excl = {r["source_id"].split("!")[-1]: r["rule"] for r in _rows(out / "labels" / "exclusions.csv")}
    assert excl["Monoite__R222222-1__Powder__Xray_Data_XY_RAW__3.txt"] == "r3_no_valid_label"


def test_inventory_writes_only_metadata(download, tmp_path):
    out = tmp_path / "inv"
    res = subprocess.run([sys.executable, str(BUILDER), "inventory", "--in-dir", str(download), "--out-dir", str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert [p.name for p in out.iterdir()] == ["inventory.json"]
    inv = json.loads((out / "inventory.json").read_text())
    assert inv["first_failing_rule"]["registered"]["eligible"] == inv["first_failing_rule"]["standard_only"]["eligible"] + 1
    assert "rruff:DIF:SPACE GROUP" in inv["header_keys"]


def test_exploratory_set_holds_only_fallback_removals(download, tmp_path):
    """§12 (2026-11-19): with --exploratory-out, the patterns removed only by the §6.5 fallback are
    written in the cohort layout (X00001...), and the cohort itself is byte-identical to a build
    without the option."""
    o20 = tmp_path / "o20.csv"
    rows = (download / "original20.csv").read_text().splitlines()
    rows[-1] = "unk,unknown,221"                       # one sample with unknown formula, SG 221
    o20.write_text("\n".join(rows) + "\n")
    fb = tmp_path / "fb.csv"
    fb.write_text("sample,rule,elements,require_any,basis\nunk,shares_element,Cs,,test\n")
    common = ("--original20", str(o20), "--independence-fallback", str(fb), "--final")
    plain, with_x, explore = tmp_path / "plain", tmp_path / "withx", tmp_path / "explore"
    assert _build(download, plain, *common).returncode == 0
    res = _build(download, with_x, *common, "--exploratory-out", str(explore))
    assert res.returncode == 0, res.stderr
    for part in ("unlabeled", "labels"):
        assert (plain / part / "SHA256SUMS").read_text() == (with_x / part / "SHA256SUMS").read_text()
    excl = {r["source_id"].split("/")[-1]: r["rule"] for r in _rows(with_x / "labels" / "exclusions.csv")}
    fallback_ids = {k for k, v in excl.items() if v == "s65_fallback_unknown_original20"}
    assert fallback_ids                                 # the CsCl patterns in SG 221
    meta = _rows(explore / "labels" / "metadata.csv")
    assert {m["source_id"].split("/")[-1] for m in meta} == fallback_ids
    assert all(m["pattern_id"].startswith("X") for m in meta)
    man = _rows(explore / "unlabeled" / "manifest.csv")
    assert list(man[0]) == ["pattern_id", "file", "sha256", "in_P"] and len(man) == len(meta)
    assert all((explore / "unlabeled" / m["file"]).exists() for m in man)
    assert {r["fallback_samples"] for r in _rows(explore / "labels" / "fallback_match.csv")} == {"unk"}
    flow = json.loads((with_x / "flow.json").read_text())
    assert flow["exploratory_set"]["n"] == len(meta) and not flow["provisional"]
    res = _build(download, tmp_path / "again", *common, "--exploratory-out", str(explore))
    assert res.returncode != 0 and "already holds an exploratory set" in res.stderr
    res = _build(download, tmp_path / "nofb", "--exploratory-out", str(tmp_path / "e2"))
    assert res.returncode != 0 and "needs --independence-fallback" in res.stderr
