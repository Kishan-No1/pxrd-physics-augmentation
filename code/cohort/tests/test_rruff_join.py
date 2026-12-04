"""RRUFF files as released (found at the Nov 13 inventory): XY headers give RRUFFID without the
file name's suffix, and DIF files have no ## header. The XY-DIF join and the Processed-vs-RAW check
must use the file-name ID. Deviation logged in §12 on 2026-11-13. Synthetic data only."""

import io
import zipfile

import sources as src
import synth


def released_dif(name: str, space_group: str, wavelength: float = 1.541838) -> str:
    return (f"      {name}\n      Diffraction data computed using the structure from the paper listed below\n"
            "      CELL PARAMETERS:    5.6400   5.6400   5.6400   90.000   90.000   90.000\n"
            f"      SPACE GROUP: {space_group}\n      X-RAY WAVELENGTH:     {wavelength}\n"
            "      2-THETA      INTENSITY    D-SPACING   H   K   L\n      27.37        8.71        3.2563   1   1   1\n")


def released_xy(name: str, header_id: str, x, y) -> str:
    return (f"##NAMES={name}\n##RRUFFID={header_id}\n##IDEAL CHEMISTRY=NaCl\n"
            "##DIFFRACTION SAMPLE DESCRIPTION=Powder\n##FILETYPE=RAW Powder Diffraction\n"
            + "".join(f"{a:.4f}, {b:.3f}\n" for a, b in zip(x, y)) + "##END=\n")


def test_xy_gets_its_dif_label_and_wavelength_through_the_file_name_id(tmp_path):
    x, y = synth.profile(synth.nacl(), 1.541838, 5, 90)
    members = {
        "Halite__R060227-9__Powder__Xray_Data_XY_RAW__a.txt": released_xy("Halite", "R060227", x, y),
        "Halite__R060227-9__Powder__Xray_Data_XY_Processed__b.txt": released_xy("Halite", "R060227", x, y),
        "Sylvite__R070001-9__Powder__Xray_Data_XY_Processed__c.txt": released_xy("Sylvite", "R070001", x, y),
        "Halite__R060227-9__Powder__DIF_File__d.txt": released_dif("Halite", "Fm-3m"),
        "Sylvite__R070001-9__Powder__DIF_File__e.txt": released_dif("Sylvite", "Fm-3m"),
    }
    root = tmp_path / "rruff"
    root.mkdir()
    (root / "x.zip").write_bytes(synth.zip_bytes(members))
    recs = {r.source_id.split("!")[-1]: r for r in src.iter_records(root, None)}
    raw = recs["Halite__R060227-9__Powder__Xray_Data_XY_RAW__a.txt"]
    assert raw.sg_symbol == "Fm-3m" and raw.wavelength_primary == 1.541838 and raw.wavelength_origin == "rruff_dif"
    assert "raw_exists" in recs["Halite__R060227-9__Powder__Xray_Data_XY_Processed__b.txt"].flags
    only = recs["Sylvite__R070001-9__Powder__Xray_Data_XY_Processed__c.txt"]
    assert "raw_exists" not in only.flags and only.sg_symbol == "Fm-3m"
