"""The opXRD files as released (xrdpattern 0.9.7), found at the Nov 13 inventory: phases sit under
`label`, the lattice is a "(a, b, c, alpha, beta, gamma)" string, and CNRS/HKUST phases give a
structure but no space group. Deviation logged in §12 on 2026-11-13. Synthetic data only."""

import json

from pymatgen.core import Lattice, Structure

import labels as lb
import sources as src
from synth import cscl, nacl, silicon


def released_json(structure: Structure, *, disorder_first_site: bool = False, spacegroup=None) -> bytes:
    a, b, c = structure.lattice.abc
    al, be, ga = structure.lattice.angles
    basis = []
    for i, site in enumerate(structure):
        x, y, z = (float(v) for v in site.frac_coords)
        sym = site.specie.symbol
        if disorder_first_site and i == 0:   # one atom site per species, same position
            basis += [{"x": x, "y": y, "z": z, "occupancy": 0.5, "symbol": sym, "wyckoff_letter": None},
                      {"x": x, "y": y, "z": z, "occupancy": 0.5, "symbol": "K", "wyckoff_letter": None}]
        else:
            basis.append({"x": x, "y": y, "z": z, "occupancy": 1, "symbol": sym, "wyckoff_letter": None})
    phase = {"lattice": f"({a}, {b}, {c}, {al}, {be}, {ga})", "basis": json.dumps(basis),
             "spacegroup": spacegroup, "chemical_composition": None, "wyckoff_symbols": None, "phase_fraction": None}
    label = {"phases": [json.dumps(phase)], "xray_info": json.dumps({"primary_wavelength": 1.5406,
                                                                    "secondary_wavelength": None}),
             "is_simulated": False, "crystallite_size_nm": None, "temp_K": None}
    meta = {"filename": "None", "institution": "CNRS /PSL University", "contributor_name": "x",
            "original_file_format": "pdCIF (.cif)", "measurement_date": "None", "tags": "[]",
            "xrdpattern_version": "0.9.7"}
    return json.dumps({"two_theta_values": ["10.0", "20.0"], "intensities": ["1.0", "2.0"],
                       "label": json.dumps(label), "metadata": json.dumps(meta)}).encode()


def test_released_format_is_parsed_from_the_label_key():
    rec = src.parse_opxrd("opxrd.zip!CNRS/pattern_0.json", "opxrd.zip", released_json(nacl()))
    assert rec.parse_error is None
    assert rec.n_phases == 1 and rec.wavelength_primary == 1.5406 and rec.wavelength_origin == "file"
    assert rec.sg_number_field is None
    assert rec.structure is not None and rec.structure.composition.reduced_formula == "NaCl"
    assert any(k.startswith("label.") for k in rec.header_keys)


def test_disordered_sites_are_merged_before_symmetry_analysis():
    rec = src.parse_opxrd("opxrd.zip!CNRS/pattern_1.json", "opxrd.zip", released_json(nacl(), disorder_first_site=True))
    assert rec.structure is not None and len(rec.structure) == len(nacl())
    assert not rec.structure.is_ordered


def test_space_group_from_structure_matches_the_generating_group():
    assert lb.sg_from_structure(nacl()) == (225, "structure_spglib")
    assert lb.sg_from_structure(silicon()) == (227, "structure_spglib")
    assert lb.sg_from_structure(cscl()) == (221, "structure_spglib")
    rec = src.parse_opxrd("opxrd.zip!CNRS/pattern_2.json", "opxrd.zip", released_json(nacl()))
    assert lb.sg_from_structure(rec.structure) == (225, "structure_spglib")


def test_a_tolerance_dependent_structure_gets_no_label():
    # Cs moved 0.02 Å off the cube corner (0.04 Å between symmetry images): P4mm at 0.01 Å, Pm-3m at 0.1 Å.
    s = Structure(Lattice.cubic(4.12), ["Cs", "Cl"], [[0, 0, 0.02 / 4.12], [0.5, 0.5, 0.5]])
    assert lb.sg_from_structure(s) == (None, "structure_tolerance_disagree")
    assert lb.sg_from_structure(None) == (None, "missing")
