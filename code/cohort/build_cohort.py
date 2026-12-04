#!/usr/bin/env python3
"""Cohort builder for the pre-registered external validation (workstream W3; pre-registration
§6, §7.1 and §10). Run from cod/ with the cohort environment, after Stage 1 and the downloads:

    cohort/.venv/bin/python cohort/build_cohort.py inventory
    cohort/.venv/bin/python cohort/build_cohort.py build --original20 cohort/original20.csv

`inventory` reads every file and writes only `inventory.json`: counts by source, contributor
and file kind, parse failures, header keys, wavelength and label availability, and how many
files each rule would remove. It checks that the real files match the formats `sources.py`
was written for, and it uses metadata only (§6.2).

`build` writes real_data_external/cohort/ (local only; the real_data* guards keep it off the
cloud pods):

    unlabeled/patterns/M00001.xy ...  Cu-equivalent two-column files (§7.1)
    unlabeled/manifest.csv            pattern_id, file, sha256, in_P. The only input scoring reads (§10)
    unlabeled/SHA256SUMS
    labels/labels.csv                 pattern_id, space_group_it_number, label_route, symbol
    labels/metadata.csv               source, contributor, radiation, coverage, cluster, twin level, ...
    labels/exclusions.csv             every input file not in the cohort, with the rule that removed it
    labels/label_audit_sample.csv     30 included patterns, default_rng(20261115) (§6.4)
    labels/SHA256SUMS                 hashed apart from unlabeled/ (Amendment A item a)
    flow.json                         counts at every step, settings, and the builder's code hashes

With --exploratory-out DIR, the patterns removed only by the §6.5 fallback (§12, 2026-11-15) go
to DIR in the same layout (IDs X00001...), plus labels/fallback_match.csv: the exploratory set
of §12 (2026-11-19), scored blind like the cohort and never part of the confirmatory analysis.

Still to come, and marked in the output: twin levels by StructureMatcher against the SIMPOD
fold structures (§6.6; only the COD-ID part is done here), and the original 20's reduced
formulas for the independence rule (§6.5), which `--original20` supplies.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COD = HERE.parent
sys.path.insert(0, str(HERE))

import cu_convert as cc  # noqa: E402
import labels as lb  # noqa: E402
import sources as src  # noqa: E402

SEED = 20261115
AUDIT_N = 30
AMBIENT_K = (283.15, 308.15)
DEFAULT_IN = COD / "real_data_external"
DEFAULT_FOLDS = COD / "training/output/rerooted/folds_papersplit.parquet"
CODE_FILES = ["cu_convert.py", "labels.py", "sources.py", "build_cohort.py"]
_RRUFF_ID = re.compile(r"R\d{6}(?:[-.]\d+)?")


# ---------------------------------------------------------------- §6.3 rules for one record

def check(rec: src.Record, sg_mode: str, rruff_wavelength: str) -> tuple[list[str], dict]:
    """All failing rules for one record, in rule order, and what was derived on the way."""
    reasons: list[str] = []
    info: dict = {}
    if rec.kind not in ("RAW", "Processed", "json", "DIF"):
        return ["not_a_powder_pattern_file"], info
    if rec.parse_error:
        reasons.append("parse_failed")
    if rec.kind == "DIF":
        reasons.append("r1_calculated_dif")
    if "calculated" in rec.flags or rec.is_simulated:
        reasons.append("r1_calculated")
    if "neutron" in rec.flags or "electron" in rec.flags:
        reasons.append("r1_not_xray")
    if "thin_film" in rec.flags or "grazing" in rec.flags:
        reasons.append("r1_thin_film_or_grazing")
    if "contributor_excluded" in rec.flags:
        reasons.append("r1_contributor_excluded")
    if "raw_exists" in rec.flags:
        reasons.append("s61_processed_but_raw_exists")

    # Rule 2. A RRUFF powder file is one mineral specimen; opXRD states its phases.
    if rec.source == "opxrd":
        if not rec.n_phases:
            reasons.append("r2_unlabelled")
        elif rec.n_phases > 1:
            reasons.append("r2_multiphase")

    # Rule 3.
    cands: list[tuple[int | None, str]] = []
    if rec.sg_symbol:
        cands.append(lb.sg_from_symbol(rec.sg_symbol, sg_mode))
    if rec.sg_number_field is not None:
        cands.append(lb.sg_from_number(rec.sg_number_field))
    if not cands and rec.cif_text:
        cands.append(lb.sg_from_cif(rec.cif_text))
    if not cands and rec.source == "opxrd" and rec.structure is not None:
        cands.append(lb.sg_from_structure(rec.structure))   # deviation logged Nov 13 (§12)
    if "conflicting_dif_space_groups" in rec.flags:
        cands.append((None, "conflicting_dif"))
        number, route = None, "conflicting_dif"
    else:
        number, route = lb.resolve(cands)
    info.update(label=number, label_route=route)
    if number is None:
        reasons.append("r3_conflicting_label" if "conflicting" in route else "r3_no_valid_label")

    # Rule 4.
    primary = rec.wavelength_primary
    if rec.wavelength_origin == "rruff_dif" and rruff_wavelength == "xy":
        primary = None
    wl = cc.source_wavelength(primary, rec.wavelength_secondary)
    info["wavelength"] = wl
    if wl is None:
        reasons.append("r4_no_wavelength")

    # Rule 5.
    if wl is not None and rec.two_theta is not None and rec.intensity is not None:
        try:
            tt, inten = cc.to_cu(rec.two_theta, rec.intensity, wl)
        except ValueError:
            tt, inten = np.array([]), np.array([])
        info.update(tt=tt, inten=inten, coverage=cc.coverage_pct(tt), n_grid=cc.points_in_grid(tt))
        if not cc.passes_coverage(tt):
            reasons.append("r5_coverage")
    elif rec.two_theta is None and not rec.parse_error and rec.kind in ("RAW", "Processed", "json"):
        reasons.append("r5_no_data")
    return reasons, info


def data_hash(tt: np.ndarray, inten: np.ndarray) -> str:
    peak = float(np.max(np.abs(inten))) or 1.0
    arr = np.stack([np.round(tt, 3), np.round(inten / peak, 4)])
    return hashlib.sha256(arr.tobytes()).hexdigest()[:20]


# ---------------------------------------------------------------- §6.5, clusters, twin levels

def load_original20(path: Path) -> tuple[set[tuple[str, int]], list[str]]:
    """(reduced formula, IT number) keys of the conference paper's 20 patterns, and the samples
    whose formula is still 'unknown' (a final build refuses to run while any remain)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    keys, unknown = set(), []
    for row in rows:
        if row["reduced_formula"].strip().lower() == "unknown":
            unknown.append(row.get("sample", "?"))
            continue
        formula = lb.reduced_formula(row["reduced_formula"])
        if formula is None:
            raise SystemExit(f"{path}: cannot parse formula {row['reduced_formula']!r}")
        keys.add((formula, int(row["space_group_it_number"])))
    if len(rows) != 20:
        raise SystemExit(f"{path} has {len(rows)} rows, expected 20")
    return keys, unknown


_ELEMENT_TOKEN = re.compile(r"[A-Z][a-z]?")
FALLBACK_RULES = ("organic", "composition_within", "shares_element")


def element_set(text: str | None) -> frozenset[str]:
    """Element symbols named in a formula, including RRUFF notation the formula parser cannot
    reduce (e.g. (Mg,Fe)_2_SiO_4_). Empty when nothing is known."""
    from pymatgen.core.periodic_table import Element
    s = lb._FORMULA_MARKUP.sub("", text or "")
    return frozenset(t for t in _ELEMENT_TOKEN.findall(s) if Element.is_valid_symbol(t))


def row_elements(r: dict) -> frozenset[str]:
    return element_set(r.get("reduced_formula") or r.get("formula_text"))


def load_fallback(path: Path, original20_path: Path, unknown: list[str]) -> list[dict]:
    """§6.5 fallback (§12, 2026-11-15): for each original-20 sample whose formula is still unknown,
    a stricter exclusion that needs no exact formula. Every unknown sample must have a row."""
    sg = {row["sample"]: int(row["space_group_it_number"]) for row in csv.DictReader(open(original20_path))}
    rules = {}
    for row in csv.DictReader(open(path)):
        if row["rule"] not in FALLBACK_RULES:
            raise SystemExit(f"{path}: unknown rule {row['rule']!r} for {row['sample']}")
        rules[row["sample"]] = {"sample": row["sample"], "rule": row["rule"],
                                "elements": frozenset(row["elements"].split()),
                                "require_any": frozenset(row["require_any"].split())}
    missing = [s for s in unknown if s not in rules]
    if missing:
        raise SystemExit(f"{path}: no fallback rule for {missing}")
    return [{**rules[s], "sg": sg[s]} for s in unknown]


def fallback_matches(fb: dict, elements: frozenset[str]) -> bool:
    """True when a pattern in the unknown sample's space group could be the same compound."""
    if not elements:                       # composition unknown: excluded on the space group alone
        return True
    if fb["rule"] == "organic":            # an organic sample: any compound with C and H
        return {"C", "H"} <= elements
    if fb["rule"] == "composition_within":  # e.g. a Ba-Sr-Fe-Cu oxide of unknown stoichiometry
        return elements <= fb["elements"] and bool(elements & fb["require_any"])
    return bool(elements & fb["elements"])  # shares_element: any element named for the sample


def independence_removals(kept: list[dict], original20: set | None,
                          fallback: list[dict] | None = None) -> list[tuple[dict, str]]:
    """The §6.5 independence rule. Known original-20 samples: reduced formula and space group
    match; a pattern whose formula text cannot be reduced is compared by element set and space
    group instead. Unknown samples (fallback): see fallback_matches."""
    removed: list[tuple[dict, str]] = []
    if original20 is None:
        return removed
    known_elements = {(element_set(f), sg) for f, sg in original20}
    for r in kept:
        if r["reduced_formula"]:
            if (r["reduced_formula"], r["label"]) in original20:
                removed.append((r, "s65_matches_original20"))
                continue
        else:
            el = row_elements(r)
            if el and (el, r["label"]) in known_elements:
                removed.append((r, "s65_matches_original20_elements"))
                continue
        for fb in fallback or []:
            if r["label"] == fb["sg"] and fallback_matches(fb, row_elements(r)):
                removed.append((r, "s65_fallback_unknown_original20"))
                break
    return removed


def apply_s65(kept: list[dict], original20: set | None, fallback: list[dict] | None = None) -> list[tuple[dict, str]]:
    """Return (row, reason) for the rows §6.5 removes. Mutates nothing."""
    removed = independence_removals(kept, original20, fallback)
    gone: set[str] = {r["source_id"] for r, _ in removed}

    # RRUFF IDs are compared on their 6-digit base (R070292), since other sources may drop the -1 suffix.
    rruff_ids = {r["sample_id"][:7] for r in kept if r["source"] == "rruff" and r["source_id"] not in gone and r["sample_id"]}
    rruff_hashes = {r["data_hash"] for r in kept if r["source"] == "rruff" and r["source_id"] not in gone}
    for r in kept:
        if r["source"] != "opxrd" or r["source_id"] in gone:
            continue
        ids = {m[:7] for m in _RRUFF_ID.findall(f"{r['sample_id'] or ''} {r['source_id']}")}
        if ids & rruff_ids or r["data_hash"] in rruff_hashes:
            removed.append((r, "s65_same_measurement_as_rruff"))
            gone.add(r["source_id"])

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in kept:
        if r["source"] == "opxrd" and r["source_id"] not in gone:
            groups[(r["contributor"], r["reduced_formula"] or r["formula_text"], r["label"])].append(r)
    for group in groups.values():
        # Series members state a temperature or carry an in-situ flag; another measurement of the
        # same compound without either is a separate pattern, not part of the series.
        members = [m for m in group if m["temp_K"] is not None or "in_situ" in m["flags"]]
        temps = {m["temp_K"] for m in members if m["temp_K"] is not None}
        if len(members) < 2 or not (len(temps) > 1 or any("in_situ" in m["flags"] for m in members)):
            continue
        ordered = sorted(members, key=lambda m: (m["measurement_date"] is None, m["measurement_date"] or "", m["source_id"]))
        ambient = [m for m in ordered if m["temp_K"] is None or AMBIENT_K[0] <= m["temp_K"] <= AMBIENT_K[1]]
        keep = ambient[0]["source_id"] if ambient else None
        for m in ordered:
            if m["source_id"] != keep:
                removed.append((m, "s65_series_not_first_ambient" if keep else "s65_series_no_ambient"))
                gone.add(m["source_id"])
    return removed


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def assign_clusters(rows: list[dict]) -> None:
    """Structure clusters (§2): connected components of StructureMatcher matches, equal RRUFF
    mineral names, and equal (reduced formula, space group). Then P: one pattern per cluster,
    widest 2theta coverage; ties go to RRUFF before opXRD (as for duplicate measurements, §6.5),
    then to the lowest source ID, so the choice never depends on how a download was named."""
    uf = _UnionFind(len(rows))
    by_key: dict[tuple, int] = {}
    for i, r in enumerate(rows):
        keys = []
        if r["source"] == "rruff" and r["mineral_name"]:
            keys.append(("mineral", r["mineral_name"].strip().lower()))
        if r["reduced_formula"]:
            keys.append(("formula_sg", r["reduced_formula"], r["label"]))
        for k in keys:
            if k in by_key:
                uf.union(i, by_key[k])
            else:
                by_key[k] = i
    with_structure = [i for i, r in enumerate(rows) if r.get("structure") is not None]
    if len(with_structure) > 1:
        from pymatgen.analysis.structure_matcher import StructureMatcher
        sm = StructureMatcher()
        by_comp: dict[str, list[int]] = defaultdict(list)
        for i in with_structure:
            by_comp[rows[i]["structure"].composition.reduced_formula].append(i)
        for members in by_comp.values():
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    i, j = members[a], members[b]
                    if uf.find(i) != uf.find(j) and sm.fit(rows[i]["structure"], rows[j]["structure"]):
                        uf.union(i, j)
    roots = sorted({uf.find(i) for i in range(len(rows))})
    cluster_of_root = {root: f"C{n + 1:05d}" for n, root in enumerate(roots)}
    members: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        r["cluster_id"] = cluster_of_root[uf.find(i)]
        members[r["cluster_id"]].append(i)
    for idx in members.values():
        best = min(idx, key=lambda i: (-rows[i]["coverage"], rows[i]["source"] != "rruff", rows[i]["source_id"]))
        for i in idx:
            rows[i]["in_P"] = i == best


def cod_twin(rows: list[dict], folds_path: Path) -> None:
    """The COD-ID part of §6.6, and the COD space-group check of §6.4. Patterns without a COD
    ID in the fold table wait for the structure match (twin_levels, not yet written)."""
    for r in rows:
        r["cod_split"], r["cod_sg_agrees"] = "", ""
        r["twin_level"] = "pending_structure_match"
    if not folds_path.exists():
        print(f"warning: {folds_path} not found; COD-ID twin levels skipped", file=sys.stderr)
        return
    import pandas as pd
    folds = pd.read_parquet(folds_path, columns=["cod_id", "sg_number", "split"])
    by_id = {str(c): (s, int(n)) for c, s, n in zip(folds.cod_id, folds.split, folds.sg_number)}
    for r in rows:
        hit = by_id.get(str(r["cod_id"])) if r["cod_id"] else None
        if hit:
            split, sg = hit
            r["cod_split"], r["cod_sg_agrees"] = split, str(sg == r["label"])
            if split == "fold0":
                r["twin_level"] = "train-twin"
            elif split == "fold1":
                r["twin_level"] = "val-twin"
        if r["twin_level"] == "pending_structure_match" and src.contributor_key(r["contributor"]) == "CNRS":
            r["twin_level"] = "pending_at_least_ambiguous"


# ---------------------------------------------------------------- commands

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _code_hashes() -> dict[str, str]:
    return {name: _sha256_file(HERE / name) for name in CODE_FILES}


def _roots(in_dir: Path) -> tuple[Path, Path]:
    return in_dir / "rruff", in_dir / "opxrd"


def cmd_inventory(args) -> None:
    rruff_root, opxrd_root = _roots(args.in_dir)
    files = Counter()
    contributors = Counter()
    header_keys = Counter()
    wavelength = Counter()
    flags = Counter()
    errors: list[str] = []
    first_reason = {mode: Counter() for mode in lb.MODES}
    unmapped_symbols = Counter()
    n = 0
    for rec in src.iter_records(rruff_root, opxrd_root):
        n += 1
        files[(rec.source, rec.kind)] += 1
        contributors[(rec.source, rec.contributor)] += 1
        header_keys.update(f"{rec.source}:{k}" for k in rec.header_keys)
        wavelength[(rec.source, rec.wavelength_origin or "none")] += 1
        flags.update(f"{rec.source}:{f}" for f in rec.flags)
        if rec.parse_error and len(errors) < 25:
            errors.append(f"{rec.source_id}: {rec.parse_error}")
        for mode in lb.MODES:
            reasons, info = check(rec, mode, args.rruff_wavelength)
            first_reason[mode][reasons[0] if reasons else "eligible"] += 1
            if mode == "registered" and rec.sg_symbol and info.get("label") is None:
                unmapped_symbols[lb.clean_symbol(rec.sg_symbol)] += 1
        if n % 5000 == 0:
            print(f"  {n} files", file=sys.stderr)
    out = {
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": str(args.in_dir), "n_files": n,
        "files_by_source_kind": {f"{s}/{k}": c for (s, k), c in sorted(files.items())},
        "contributors": {f"{s}/{c}": k for (s, c), k in contributors.most_common()},
        "wavelength_origin": {f"{s}/{o}": c for (s, o), c in sorted(wavelength.items())},
        "flags": dict(flags.most_common()),
        "first_failing_rule": {mode: dict(c.most_common()) for mode, c in first_reason.items()},
        "unmapped_symbols_registered_mode": dict(unmapped_symbols.most_common(60)),
        "header_keys": dict(header_keys.most_common(80)),
        "parse_errors_first_25": errors,
        "rruff_wavelength_policy": args.rruff_wavelength,
        "code": _code_hashes(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "inventory.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"{n} files read; wrote {path}")
    for mode, c in out["first_failing_rule"].items():
        print(f"  {mode}: eligible {c.get('eligible', 0)}")


META_COLS = ["pattern_id", "source", "source_id", "file_sha256", "kind", "contributor", "sample_id",
             "mineral_name", "formula_text", "reduced_formula", "cod_id", "cod_split", "cod_sg_agrees",
             "lambda_src", "anode", "lambda_how", "wavelength_origin", "cu_native", "coverage", "n_grid",
             "temp_K", "measurement_date", "cluster_id", "in_P", "twin_level", "has_structure"]


def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in cols})


def _write_set(out: Path, rows: list[dict], exclusions: list[dict] | None) -> None:
    """Write one build folder: unlabeled/ (patterns, manifest) and labels/ (labels, metadata,
    structures, audit sample), each with its own SHA256SUMS. rows need pattern_id and a staged file."""
    (out / "unlabeled" / "patterns").mkdir(parents=True)
    (out / "labels" / "structures").mkdir(parents=True)
    for r in rows:   # kept for the §6.6 structure match (twin_levels.py)
        if r["structure"] is not None:
            (out / "labels" / "structures" / f"{r['pattern_id']}.json").write_text(json.dumps(r["structure"].as_dict()))
    for r in rows:
        dest = out / "unlabeled" / "patterns" / f"{r['pattern_id']}.xy"
        r["staged"].replace(dest)
        r["xy_sha256"] = _sha256_file(dest)
    _write_csv(out / "unlabeled" / "manifest.csv",
               [{**r, "file": f"patterns/{r['pattern_id']}.xy", "sha256": r["xy_sha256"]} for r in rows],
               ["pattern_id", "file", "sha256", "in_P"])
    _write_csv(out / "labels" / "labels.csv",
               [{**r, "space_group_it_number": r["label"]} for r in rows],
               ["pattern_id", "space_group_it_number", "label_route", "symbol"])
    _write_csv(out / "labels" / "metadata.csv",
               [{**r, "has_structure": r["structure"] is not None} for r in rows], META_COLS)
    if exclusions is not None:
        _write_csv(out / "labels" / "exclusions.csv", sorted(exclusions, key=lambda e: e["source_id"]),
                   ["source", "source_id", "file_sha256", "rule", "all_failing_rules", "detail"])
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(rows), size=min(AUDIT_N, len(rows)), replace=False).tolist()) if rows else []
    _write_csv(out / "labels" / "label_audit_sample.csv", [rows[i] for i in pick],
               ["pattern_id", "source", "source_id", "sample_id", "mineral_name", "formula_text",
                "label", "label_route", "symbol", "cod_id"])
    _write_sums(out)


def _write_sums(out: Path) -> None:
    for part in ("unlabeled", "labels"):
        lines = [f"{_sha256_file(p)}  {p.relative_to(out / part).as_posix()}"
                 for p in sorted((out / part).rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
        (out / part / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def _write_exploratory(out: Path, rows: list[dict], fallback: list[dict], folds: Path) -> dict:
    """The exploratory set (§12, 2026-11-19): patterns removed only by the §6.5 fallback, written in
    the cohort's layout (pattern IDs X00001...) so the same blind scoring and analysis code reads
    them. Clusters and P are formed within the set. Never part of the confirmatory cohort."""
    if (out / "unlabeled").exists() or (out / "labels").exists():
        raise SystemExit(f"{out} already holds an exploratory set; remove it first (never after Amendment A)")
    assign_clusters(rows)
    cod_twin(rows, folds)
    for n, r in enumerate(rows, start=1):
        r["pattern_id"] = f"X{n:05d}"
        r["fallback_samples"] = " ".join(fb["sample"] for fb in fallback
                                         if r["label"] == fb["sg"] and fallback_matches(fb, row_elements(r)))
        r["organic"] = {"C", "H"} <= row_elements(r)
    _write_set(out, rows, None)
    _write_csv(out / "labels" / "fallback_match.csv", rows, ["pattern_id", "fallback_samples", "organic"])
    _write_sums(out)
    p_rows = [r for r in rows if r["in_P"]]
    by_sample = Counter(s for r in rows for s in r["fallback_samples"].split())
    summary = {
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "what": "exploratory set (§12, 2026-11-19): removed by the §6.5 fallback only; not confirmatory",
        "path": str(out), "n": len(rows), "n_P": len(p_rows), "n_clusters": len({r["cluster_id"] for r in rows}),
        "by_source": dict(Counter(r["source"] for r in rows)), "P_by_source": dict(Counter(r["source"] for r in p_rows)),
        "organic": sum(r["organic"] for r in rows), "P_organic": sum(r["organic"] for r in p_rows),
        "by_original20_sample": dict(sorted(by_sample.items())),
        "twin_levels": dict(Counter(r["twin_level"] for r in rows)),
        "labels_sha256": _sha256_file(out / "labels" / "labels.csv"),
        "manifest_sha256": _sha256_file(out / "unlabeled" / "manifest.csv"),
        "code": _code_hashes(),
    }
    (out / "flow.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("n", "n_P", "by_source", "organic", "by_original20_sample")}, indent=2))
    return summary


def cmd_build(args) -> None:
    out = args.out_dir
    if (out / "unlabeled").exists() or (out / "labels").exists():
        if not args.force:
            raise SystemExit(f"{out} already holds a build; pass --force to replace it (never after Amendment A)")
        shutil.rmtree(out / "unlabeled", ignore_errors=True)
        shutil.rmtree(out / "labels", ignore_errors=True)
    original20, unknown20 = None, []
    if args.original20:
        original20, unknown20 = load_original20(args.original20)
    elif not args.skip_independence:
        raise SystemExit("--original20 CSV (reduced_formula, space_group_it_number) is required; "
                         "--skip-independence makes a provisional build without the §6.5 independence rule")
    if args.exploratory_out and not args.independence_fallback:
        raise SystemExit("--exploratory-out needs --independence-fallback")
    fallback = None
    if args.independence_fallback:
        if not args.original20:
            raise SystemExit("--independence-fallback needs --original20")
        fallback = load_fallback(args.independence_fallback, args.original20, unknown20)
    if args.final and (original20 is None or (unknown20 and fallback is None)):
        raise SystemExit(f"--final needs every original-20 formula or --independence-fallback; "
                         f"still unknown: {unknown20 or 'all (skipped)'}")
    if unknown20 and fallback is None:
        print(f"warning: provisional build, original-20 formulas unknown for {len(unknown20)} samples", file=sys.stderr)
    staging = out / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    rruff_root, opxrd_root = _roots(args.in_dir)

    exclusions: list[dict] = []
    kept: list[dict] = []
    flow = Counter()
    for rec in src.iter_records(rruff_root, opxrd_root):
        flow[f"read/{rec.source}/{rec.kind}"] += 1
        reasons, info = check(rec, args.sg_mode, args.rruff_wavelength)
        if reasons:
            flow[f"excluded/{reasons[0]}"] += 1
            exclusions.append({"source": rec.source, "source_id": rec.source_id, "file_sha256": rec.file_sha256,
                               "rule": reasons[0], "all_failing_rules": ";".join(reasons),
                               "detail": rec.parse_error or info.get("label_route", "")})
            continue
        staged = staging / (hashlib.sha1(rec.source_id.encode()).hexdigest() + ".xy")
        cc.write_xy(staged, info["tt"], info["inten"])
        wl = info["wavelength"]
        kept.append({
            "source": rec.source, "source_id": rec.source_id, "file_sha256": rec.file_sha256,
            "kind": rec.kind, "contributor": rec.contributor, "sample_id": rec.sample_id,
            "mineral_name": rec.mineral_name, "formula_text": rec.formula_text,
            "reduced_formula": lb.reduced_formula(rec.formula_text) or
                               (rec.structure.composition.reduced_formula if rec.structure is not None else None),
            "label": info["label"], "label_route": info["label_route"], "symbol": rec.sg_symbol or "",
            "cod_id": rec.cod_id, "lambda_src": wl.lambda_src, "anode": wl.anode or "", "lambda_how": wl.how,
            "wavelength_origin": rec.wavelength_origin, "cu_native": wl.is_cu,
            "coverage": round(info["coverage"], 2), "n_grid": info["n_grid"],
            "temp_K": rec.temp_K, "measurement_date": rec.measurement_date, "flags": rec.flags,
            "data_hash": data_hash(info["tt"], info["inten"]), "structure": rec.structure, "staged": staged,
        })
    flow["eligible_after_6.3"] = len(kept)

    removed = apply_s65(kept, original20, fallback)
    gone = {r["source_id"] for r, _ in removed}
    explore_ids = ({r["source_id"] for r, why in removed if why == "s65_fallback_unknown_original20"}
                   if args.exploratory_out else set())
    for r, reason in removed:
        flow[f"excluded/{reason}"] += 1
        exclusions.append({"source": r["source"], "source_id": r["source_id"], "file_sha256": r["file_sha256"],
                           "rule": reason, "all_failing_rules": reason, "detail": ""})
        if r["source_id"] not in explore_ids:
            r["staged"].unlink(missing_ok=True)
    cohort = sorted((r for r in kept if r["source_id"] not in gone), key=lambda r: r["source_id"])
    flow["cohort"] = len(cohort)

    assign_clusters(cohort)
    cod_twin(cohort, args.folds)
    for n, r in enumerate(cohort, start=1):
        r["pattern_id"] = f"M{n:05d}"
    _write_set(out, cohort, exclusions)

    explore_summary = None
    if args.exploratory_out:
        explore = sorted((r for r in kept if r["source_id"] in explore_ids), key=lambda r: r["source_id"])
        explore_summary = _write_exploratory(args.exploratory_out, explore, fallback, args.folds)
    shutil.rmtree(staging, ignore_errors=True)

    p_rows = [r for r in cohort if r["in_P"]]
    summary = {
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provisional": original20 is None or (bool(unknown20) and fallback is None),
        "settings": {"sg_mode": args.sg_mode, "rruff_wavelength": args.rruff_wavelength,
                     "independence_rule": ("SKIPPED" if original20 is None else
                                           f"applied; fallback (§12, 2026-11-15) for {unknown20}" if fallback else
                                           f"applied; formulas unknown for {unknown20}" if unknown20 else "applied"),
                     "twin_levels": "COD-ID part only; structure match pending", "seed": SEED},
        "flow": dict(sorted(flow.items())),
        "n_cohort": len(cohort), "n_P": len(p_rows), "n_clusters": len({r["cluster_id"] for r in cohort}),
        "P_by_source": dict(Counter(r["source"] for r in p_rows)),
        "P_by_contributor": dict(Counter(r["contributor"] for r in p_rows)),
        "P_cu_native": sum(bool(r["cu_native"]) for r in p_rows),
        "P_rruff_processed": sum(r["kind"] == "Processed" for r in p_rows),
        "twin_levels": dict(Counter(r["twin_level"] for r in cohort)),
        "labels_sha256": _sha256_file(out / "labels" / "labels.csv"),
        "manifest_sha256": _sha256_file(out / "unlabeled" / "manifest.csv"),
        "code": _code_hashes(),
    }
    if explore_summary is not None:
        summary["exploratory_set"] = {k: explore_summary[k] for k in ("path", "n", "n_P", "manifest_sha256", "labels_sha256")}
    (out / "flow.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("provisional", "n_cohort", "n_P", "P_by_source", "twin_levels")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "build"):
        p = sub.add_parser(name)
        p.add_argument("--in-dir", type=Path, default=DEFAULT_IN, help="holds rruff/ and opxrd/")
        p.add_argument("--out-dir", type=Path, default=None, help="default: <in-dir>/cohort")
        p.add_argument("--rruff-wavelength", choices=("xy_or_dif", "xy"), default="xy_or_dif",
                       help="xy_or_dif: a RRUFF XY file without a wavelength takes its sample's DIF wavelength")
        if name == "build":
            p.add_argument("--sg-mode", choices=lb.MODES, default="registered")
            p.add_argument("--original20", type=Path, help="CSV: reduced_formula, space_group_it_number")
            p.add_argument("--skip-independence", action="store_true")
            p.add_argument("--independence-fallback", type=Path,
                           help="CSV of fallback rules for original-20 samples whose formula is unknown (§12, 2026-11-15)")
            p.add_argument("--exploratory-out", type=Path,
                           help="also write the patterns removed only by the fallback here, as the exploratory set (§12, 2026-11-19)")
            p.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
            p.add_argument("--force", action="store_true")
            p.add_argument("--final", action="store_true",
                           help="the Amendment A build: refuses unknown original-20 formulas or a skipped rule")
    args = ap.parse_args()
    args.out_dir = args.out_dir or args.in_dir / "cohort"
    {"inventory": cmd_inventory, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
