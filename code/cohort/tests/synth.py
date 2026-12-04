"""Synthetic inputs for the cohort-builder tests: simulated patterns written in the RRUFF and
opXRD (xrdpattern) file formats. No measured data is used anywhere in these tests."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Lattice, Structure


def nacl() -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def silicon() -> Structure:
    return Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.431), ["Si"], [[0, 0, 0]])


def cscl() -> Structure:
    return Structure.from_spacegroup("Pm-3m", Lattice.cubic(4.12), ["Cs", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def peaks(structure: Structure, wavelength: float, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    p = XRDCalculator(wavelength=wavelength).get_pattern(structure, two_theta_range=(lo, hi))
    return np.asarray(p.x), np.asarray(p.y)


def profile(structure: Structure, wavelength: float, lo: float, hi: float, step: float = 0.02,
            fwhm: float = 0.12, background: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(lo, hi + step / 2, step)
    px, py = peaks(structure, wavelength, lo, hi)
    sigma = fwhm / 2.3548
    y = background + sum(h * np.exp(-0.5 * ((x - c) / sigma) ** 2) for c, h in zip(px, py))
    return x, y


def rruff_xy(name: str, rid: str, formula: str, x, y, extra_header: dict | None = None) -> str:
    lines = [f"##NAMES={name}", f"##RRUFFID={rid.replace('-', '.')}", f"##IDEAL CHEMISTRY={formula}",
             "##LOCALITY=synthetic test", "##STATUS=test fixture"]
    lines += [f"##{k}={v}" for k, v in (extra_header or {}).items()]
    lines += [f"{a:.4f}, {b:.3f}" for a, b in zip(x, y)]
    lines.append("##END=")
    return "\n".join(lines) + "\n"


def rruff_dif(name: str, rid: str, space_group: str, wavelength: float | None = 1.541838) -> str:
    lines = [f"##NAMES={name}", f"##RRUFFID={rid.replace('-', '.')}",
             "      CELL PARAMETERS:    5.6400   5.6400   5.6400   90.000   90.000   90.000",
             f"      SPACE GROUP: {space_group}"]
    if wavelength is not None:
        lines.append(f"      X-RAY WAVELENGTH:     {wavelength}")
    lines += ["      2-THETA      INTENSITY    D-SPACING   H   K   L",
              "      27.37        8.71        3.2563   1   1   1", "##END="]
    return "\n".join(lines) + "\n"


def xrdpattern_json(x, y, *, institution: str, filename: str, spacegroup: int | None = None,
                    composition: str | None = None, primary: float | None = None,
                    secondary: float | None = None, n_phases: int = 1, is_simulated: bool = False,
                    temp_K: float | None = None, structure: Structure | None = None,
                    measurement_date: str | None = None) -> str:
    """The encoding xrdpattern's JsonDataclass writes: nested objects as JSON strings, numbers as strings."""
    def sites(s):   # one AtomSite per species on a site, with its occupancy (disordered sites)
        x, y, z = (float(v) for v in s.frac_coords)
        return [json.dumps({"x": x, "y": y, "z": z, "occupancy": float(occ),
                            "symbol": getattr(sp, "symbol", str(sp)), "wyckoff_letter": None})
                for sp, occ in s.species.items()]
    phase = {
        "lattice": json.dumps({"matrix": structure.lattice.matrix.tolist()}) if structure is not None else None,
        "basis": json.dumps([t for s in structure for t in sites(s)]) if structure is not None else None,
        "spacegroup": None if spacegroup is None else str(spacegroup),
        "chemical_composition": composition, "wyckoff_symbols": None, "phase_fraction": None,
    }
    experiment = {
        "phases": [json.dumps(phase)] * n_phases,
        "xray_info": json.dumps({"primary_wavelength": None if primary is None else str(primary),
                                 "secondary_wavelength": None if secondary is None else str(secondary)}),
        "is_simulated": is_simulated, "crystallite_size_nm": None,
        "temp_K": None if temp_K is None else str(temp_K),
    }
    meta = {"filename": filename, "institution": institution, "contributor_name": None,
            "original_file_format": "xy", "measurement_date": measurement_date, "tags": [],
            "xrdpattern_version": "0.9.9"}
    return json.dumps({"two_theta_values": [str(float(v)) for v in x], "intensities": [str(float(v)) for v in y],
                       "powder_experiment": json.dumps(experiment), "metadata": json.dumps(meta)})


def zip_bytes(members: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in members.items():
            zf.writestr(name, content)
    return buf.getvalue()
