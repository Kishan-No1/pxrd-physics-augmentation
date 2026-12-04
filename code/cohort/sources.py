"""Readers for the two measured sources (pre-registration §6.1), producing one Record per file.

Inputs are read where download_measured.py puts them, `real_data_external/{opxrd,rruff}/`,
straight from the zip archives (nested zips one level deep), so nothing is unpacked to disk.

RRUFF: powder files named `<Mineral>__<RRUFF ID>__Powder__<kind>__<n>.txt`, with `##KEY=VALUE`
header lines, `2theta, intensity` data lines and `##END=`. Kinds: Xray_Data_XY_RAW,
Xray_Data_XY_Processed and DIF_File. A DIF file is a calculated pattern (excluded, §6.3 rule 1),
but it is part of the same sample's RRUFF record, so its SPACE GROUP is the sample's label
(§6.4) and its X-RAY WAVELENGTH is used when the XY file states none.

opXRD: JSON files written by the `xrdpattern` library (aimat-lab/xrdpattern). Nested objects
are stored as JSON strings inside the JSON and numbers as strings; `_decode` undoes both.
Fields used: two_theta_values, intensities, label.{phases, xray_info, is_simulated,
temp_K}, phases[i].{spacegroup, chemical_composition, lattice, basis}, xray_info.{primary_
wavelength, secondary_wavelength}, metadata.{institution, contributor_name, filename, tags,
measurement_date}.

Both formats were written from public documentation, not from the data (nothing is downloaded
before Stage 1). `build_cohort.py inventory` checks them against the real files first.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from cu_convert import ANODES  # noqa: E402

SKIP_NAMES = {"DOWNLOAD_LOG.jsonl", ".DS_Store"}
SKIP_SUFFIXES = {".part", ".md5", ".sha256"}

# Contributor facts from the opXRD paper (Hollarek et al. 2025, Table 2 and data descriptions).
# exclude: whole contributors whose documentation describes thin-film, grazing-incidence or
# in-situ series (§6.3 rule 1). anode: the documented laboratory source, used only when an
# entry states no wavelength (§6.3 rule 4). INT used Cu or a Ga-jet, so no default.
OPXRD_CONTRIBUTORS: dict[str, dict] = {
    "LBNL": {"exclude": "thin films measured in situ, grazing incidence (opXRD paper)"},
    "EMPA": {"exclude": "all thin films on borosilicate glass (opXRD paper)"},
    "HKUST": {"anode": "Cu"},
    "IKFT": {"anode": "Cu"},
    "INT": {},
    "USC": {},
    "CNRS": {"from_cod": True},
}

_FLAG_PATTERNS = {
    "thin_film": re.compile(r"thin[\s_-]?film", re.I),
    "grazing": re.compile(r"grazing|GIWAXS|GIXRD", re.I),
    "in_situ": re.compile(r"in[\s_-]?situ|operando", re.I),
    "neutron": re.compile(r"neutron", re.I),
    "electron": re.compile(r"electron\s+diffraction", re.I),
}
_RRUFF_CALCULATED = re.compile(r"\bXPOW\b|\bATOMS\b|calculated", re.I)   # §6.3 rule 1
_RRUFF_NAME = re.compile(r"^(?P<name>.+?)__(?P<rid>R\d{6}(?:[-.]\d+)?)__(?P<rest>.+?)\.txt$", re.I)
_RRUFF_ID = re.compile(r"R\d{6}(?:[-.]\d+)?")
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_DIF_LINE = re.compile(r"^\s*([A-Z][A-Z0-9 \-/()]*?)\s*:\s*(.*?)\s*$")
_FLOAT = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


@dataclass
class Record:
    source: str                         # "rruff" or "opxrd"
    source_id: str                      # unique and stable: archive member path
    container: str                      # file or zip path the bytes came from
    file_sha256: str
    kind: str                           # RAW, Processed, DIF, other (rruff) / json (opxrd)
    contributor: str
    sample_id: str | None = None        # RRUFF ID, or opXRD metadata.filename
    mineral_name: str | None = None
    formula_text: str | None = None
    sg_symbol: str | None = None
    sg_number_field: str | None = None
    cif_text: str | None = None
    cod_id: str | None = None
    wavelength_primary: float | None = None
    wavelength_secondary: float | None = None
    wavelength_origin: str | None = None    # file, rruff_dif, contributor_doc
    is_simulated: bool = False
    n_phases: int | None = None
    flags: list[str] = field(default_factory=list)
    temp_K: float | None = None
    measurement_date: str | None = None
    structure: object | None = None     # pymatgen Structure when the entry has one
    two_theta: np.ndarray | None = None
    intensity: np.ndarray | None = None
    header_keys: list[str] = field(default_factory=list)
    parse_error: str | None = None


# ---------------------------------------------------------------- input walking

def iter_inputs(root: Path) -> Iterator[tuple[str, str, bytes]]:
    """Yield (source_id, container, bytes) for every file under root, descending into zips."""
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                yield from _iter_zip(zf, prefix=rel, container=str(path))
        else:
            yield rel, str(path), path.read_bytes()


def _iter_zip(zf: zipfile.ZipFile, prefix: str, container: str) -> Iterator[tuple[str, str, bytes]]:
    for info in sorted(zf.infolist(), key=lambda i: i.filename):
        name = info.filename
        if info.is_dir() or "__MACOSX" in name or PurePosixPath(name).name in SKIP_NAMES:
            continue
        data = zf.read(info)
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                yield from _iter_zip(inner, prefix=f"{prefix}!{name}", container=container)
        else:
            yield f"{prefix}!{name}", container, data


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _first_float(text: str | None) -> float | None:
    if text is None:
        return None
    m = _FLOAT.search(str(text))
    return float(m.group()) if m else None


def _flags_from_text(text: str) -> list[str]:
    return sorted(name for name, pat in _FLAG_PATTERNS.items() if pat.search(text))


# ---------------------------------------------------------------- RRUFF

def rruff_kind(rest: str) -> str:
    r = rest.lower()
    if "powder" not in r:
        return "other"
    if "xy_raw" in r:
        return "RAW"
    if "xy_processed" in r:
        return "Processed"
    if "dif" in r:
        return "DIF"
    return "other"


def parse_rruff(source_id: str, container: str, data: bytes) -> Record:
    name = PurePosixPath(source_id.split("!")[-1]).name
    m = _RRUFF_NAME.match(name)
    kind = rruff_kind(m.group("rest")) if m else "other"
    rec = Record(source="rruff", source_id=source_id, container=container, file_sha256=sha256(data),
                 kind=kind, contributor="RRUFF",
                 sample_id=m.group("rid").replace(".", "-") if m else None,
                 mineral_name=m.group("name").replace("_", " ") if m else None)
    if kind == "other":
        rec.parse_error = "not a RRUFF powder X-ray file"
        return rec
    text = data.decode("utf-8", errors="replace")
    header: dict[str, str] = {}
    dif: dict[str, str] = {}
    xs, ys = [], []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("##"):
            if s.upper().startswith("##END"):
                break
            key, _, value = s[2:].partition("=")
            header[key.strip().upper()] = value.strip()
            continue
        if kind == "DIF":
            dm = _DIF_LINE.match(line)
            if dm:
                dif[dm.group(1).strip().upper()] = dm.group(2)
            continue
        parts = re.split(r"[,\s;]+", s)
        if len(parts) >= 2:
            try:
                xs.append(float(parts[0]))
                ys.append(float(parts[1]))
            except ValueError:
                pass
    rec.header_keys = sorted(header) + sorted(f"DIF:{k}" for k in dif)
    rec.mineral_name = header.get("NAMES") or rec.mineral_name
    rid = _RRUFF_ID.search(header.get("RRUFFID", ""))
    if rid:
        rec.sample_id = rid.group().replace(".", "-")
    rec.formula_text = header.get("IDEAL CHEMISTRY")
    wl_key = next((k for k in header if "WAVELENGTH" in k), None) or next((k for k in dif if "WAVELENGTH" in k), None)
    if wl_key:
        rec.wavelength_primary = _first_float(header.get(wl_key, dif.get(wl_key)))
        rec.wavelength_origin = "file" if rec.wavelength_primary is not None else None
    if kind == "DIF":
        rec.sg_symbol = dif.get("SPACE GROUP")
        rec.flags.append("calculated")
    header_text = " ".join(f"{k} {v}" for k, v in header.items())
    if _RRUFF_CALCULATED.search(header_text):
        rec.flags.append("calculated")
    rec.flags = sorted(set(rec.flags) | set(_flags_from_text(header_text)))
    if kind != "DIF":
        if len(xs) < 2:
            rec.parse_error = f"only {len(xs)} data points"
        else:
            rec.two_theta, rec.intensity = np.asarray(xs), np.asarray(ys)
    return rec


def attach_dif(r: Record, difs: list[Record]) -> None:
    """Give an XY record its sample's DIF space group (label, §6.4) and, when the XY file states
    no wavelength, the DIF's wavelength (origin "rruff_dif")."""
    symbols = sorted({d.sg_symbol.strip() for d in difs if d.sg_symbol and d.sg_symbol.strip()})
    if len(symbols) == 1:
        r.sg_symbol = symbols[0]
    elif len(symbols) > 1:
        r.flags.append("conflicting_dif_space_groups")
    if r.wavelength_primary is None:
        wls = sorted({d.wavelength_primary for d in difs if d.wavelength_primary is not None})
        if len(wls) == 1:
            r.wavelength_primary, r.wavelength_origin = wls[0], "rruff_dif"


# ---------------------------------------------------------------- opXRD

def _decode(value):
    """Undo xrdpattern's nested JSON-in-string encoding."""
    if isinstance(value, str):
        t = value.strip()
        if t[:1] in ("{", "[") and t[-1:] in ("}", "]"):
            try:
                return _decode(json.loads(t))
            except ValueError:
                return value
        return value
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        return {k: _decode(v) for k, v in value.items()}
    return value


def _opt_float(value) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def contributor_key(name: str) -> str | None:
    up = name.upper()
    for key in OPXRD_CONTRIBUTORS:
        if re.search(rf"(^|[^A-Z]){key}([^A-Z]|$)", up):
            return key
    return None


def _structure(phase: dict):
    """pymatgen Structure from an xrdpattern CrystalStructure, or None."""
    lattice, basis = phase.get("lattice"), phase.get("basis")
    if not lattice or not basis:
        return None
    try:
        from pymatgen.core import Lattice, Structure
        if isinstance(lattice, dict) and "matrix" in lattice:
            lat = Lattice(lattice["matrix"])
        elif isinstance(lattice, dict) and all(k in lattice for k in ("a", "b", "c", "alpha", "beta", "gamma")):
            lat = Lattice.from_parameters(*(float(lattice[k]) for k in ("a", "b", "c", "alpha", "beta", "gamma")))
        elif isinstance(lattice, list) and len(lattice) == 3:
            lat = Lattice([[float(v) for v in row] for row in lattice])
        elif isinstance(lattice, str) and len(nums := _NUMBER.findall(lattice)) in (6, 9):
            # opXRD files as released (xrdpattern 0.9.7) write the lattice as "(a, b, c, alpha, beta, gamma)".
            v = [float(x) for x in nums]
            lat = Lattice.from_parameters(*v) if len(v) == 6 else Lattice([v[0:3], v[3:6], v[6:9]])
        else:
            return None
        sites = basis.get("atom_sites") if isinstance(basis, dict) else basis
        # Atom sites at the same fractional position (a disordered site listed once per species)
        # are merged into one site with partial occupancies, so symmetry analysis sees one site.
        merged: dict[tuple, dict] = {}
        for site in sites:
            s = site if isinstance(site, dict) else _decode(site)
            x, y, z = (_opt_float(s.get(k)) for k in ("x", "y", "z"))
            symbol = s.get("symbol") or s.get("species_str")
            if None in (x, y, z) or not symbol:
                return None
            occ = _opt_float(s.get("occupancy"))
            key = tuple(round(c % 1.0, 4) % 1.0 for c in (x, y, z))
            sp = merged.setdefault(key, {})
            sp[symbol] = sp.get(symbol, 0.0) + (occ if occ is not None else 1.0)
        if not merged:
            return None
        return Structure(lat, list(merged.values()), [list(k) for k in merged])
    except Exception:
        return None


def parse_opxrd(source_id: str, container: str, data: bytes) -> Record:
    parts = source_id.split("!")
    inner = parts[-1]
    top = PurePosixPath(inner).parts[0] if len(PurePosixPath(inner).parts) > 1 else ""
    rec = Record(source="opxrd", source_id=source_id, container=container, file_sha256=sha256(data),
                 kind="json", contributor=top or "unknown")
    if not inner.lower().endswith(".json"):
        rec.kind, rec.parse_error = "other", "not a JSON pattern file"
        return rec
    try:
        d = _decode(json.loads(data))
        meta = d.get("metadata") or {}
        # The released files (xrdpattern 0.9.7) call this block "label"; the library source read
        # before Stage 1 called it "powder_experiment". Both are read (deviation logged Nov 13, §12).
        exp_key = "label" if "label" in d else "powder_experiment"
        exp = _decode(d.get(exp_key)) or {}
        xray = _decode(exp.get("xray_info")) or {}
        phases = [_decode(p) for p in (_decode(exp.get("phases")) or [])]
        rec.header_keys = sorted(d) + [f"{exp_key}.{k}" for k in sorted(exp)] + [f"metadata.{k}" for k in sorted(meta)]
        rec.contributor = meta.get("institution") or meta.get("contributor_name") or rec.contributor
        rec.sample_id = meta.get("filename")
        rec.measurement_date = meta.get("measurement_date")
        tags = meta.get("tags") or []
        rec.flags = _flags_from_text(" ".join([str(t) for t in tags] + [str(rec.sample_id or ""), top]))
        rec.is_simulated = str(exp.get("is_simulated", False)).lower() in ("true", "1")
        rec.temp_K = _opt_float(exp.get("temp_K"))
        rec.wavelength_primary = _opt_float(xray.get("primary_wavelength"))
        rec.wavelength_secondary = _opt_float(xray.get("secondary_wavelength"))
        if rec.wavelength_primary is not None or rec.wavelength_secondary is not None:
            rec.wavelength_origin = "file"
        rec.n_phases = len(phases)
        if phases:
            p0 = phases[0] if isinstance(phases[0], dict) else {}
            rec.sg_number_field = None if p0.get("spacegroup") is None else str(p0.get("spacegroup"))
            rec.formula_text = p0.get("chemical_composition")
            rec.structure = _structure(p0)
        key = contributor_key(f"{rec.contributor} {top}")
        if key == "CNRS":
            m = re.search(r"(?<!\d)(\d{7})(?!\d)", f"{rec.sample_id or ''} {inner}")
            rec.cod_id = m.group(1) if m else None
        rec.two_theta = np.asarray([float(v) for v in d["two_theta_values"]], dtype=np.float64)
        rec.intensity = np.asarray([float(v) for v in d["intensities"]], dtype=np.float64)
    except Exception as exc:
        rec.parse_error = f"{exc.__class__.__name__}: {exc}"[:300]
    return rec


def apply_contributor_docs(rec: Record) -> None:
    """Documented contributor facts: whole-contributor exclusions and default anodes (§6.3)."""
    key = contributor_key(rec.contributor)
    doc = OPXRD_CONTRIBUTORS.get(key or "", {})
    if "exclude" in doc and "contributor_excluded" not in rec.flags:
        rec.flags.append("contributor_excluded")
    if rec.wavelength_origin is None and "anode" in doc:
        rec.wavelength_primary = ANODES[doc["anode"]][0]
        rec.wavelength_origin = "contributor_doc"


# ---------------------------------------------------------------- entry point

def _rruff_name_kind(source_id: str) -> tuple[str | None, str]:
    m = _RRUFF_NAME.match(PurePosixPath(source_id.split("!")[-1]).name)
    return (m.group("rid").replace(".", "-"), rruff_kind(m.group("rest"))) if m else (None, "other")


def iter_records(rruff_root: Path | None, opxrd_root: Path | None) -> Iterator[Record]:
    """Stream one Record per input file, so memory holds one pattern at a time.

    RRUFF is read twice: first the DIF files (labels, wavelengths) and the list of samples that
    have a RAW file, then the XY files. A Processed file whose sample also has a RAW file is
    flagged `raw_exists` (§6.1: Processed only when no RAW file exists). DIF and non-powder
    records are yielded too, so the build can count and log them.
    """
    if rruff_root and rruff_root.exists():
        difs: dict[str, list[Record]] = {}
        raw_ids: set[str] = set()
        for sid, cont, data in iter_inputs(rruff_root):
            rid, kind = _rruff_name_kind(sid)
            if kind == "DIF":
                rec = parse_rruff(sid, cont, data)
                # Joined on the file-name ID (e.g. R060227-9), which the XY and DIF files of one
                # sample share. Released XY headers give RRUFFID without the suffix (R060227) and
                # DIF files have no header, so a header-based key never matched (fixed Nov 13, §12).
                difs.setdefault(rid or "", []).append(rec)
                yield rec
            elif kind == "RAW" and rid:
                raw_ids.add(rid)
        for sid, cont, data in iter_inputs(rruff_root):
            rid, kind = _rruff_name_kind(sid)
            if kind == "DIF":
                continue
            rec = parse_rruff(sid, cont, data)
            if kind in ("RAW", "Processed"):
                attach_dif(rec, difs.get(rid or "", []))
                if kind == "Processed" and rid in raw_ids:
                    rec.flags.append("raw_exists")
            yield rec
    if opxrd_root and opxrd_root.exists():
        for sid, cont, data in iter_inputs(opxrd_root):
            rec = parse_opxrd(sid, cont, data)
            apply_contributor_docs(rec)
            yield rec
