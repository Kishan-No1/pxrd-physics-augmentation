"""Single-CIF processing: the unit the orchestrator parallelizes over.

Composes cif_parser -> atom_filter -> xrd_simulate -> (radial_image, if
available) -> record_builder -> json_writer, with each stage's failure
short-circuiting into a typed ``ProcessResult`` -- no exceptions escape to
the caller, so a batch run over ~100K+ CIFs never crashes on one bad file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gemmi

from . import atom_filter, cif_parser, cost_filter, json_writer, manifest, record_builder, xrd_simulate

try:
    import Dans_Diffraction as _dif

    _XRD_SIMULATOR_VERSION = f"Dans-Diffraction=={_dif.__version__}"
except ImportError:  # pragma: no cover - defensive, package is a hard dependency
    _XRD_SIMULATOR_VERSION = "Dans-Diffraction==unknown"

_CIF_PARSER_VERSION = f"gemmi=={gemmi.__version__}"

Status = Literal[
    "ok", "skipped_parse_error", "skipped_atom_filter", "skipped_xrd_error", "deferred_expensive"
]


@dataclass(frozen=True)
class ProcessResult:
    cod_id: str
    status: Status
    n_atoms: int | None = None
    reason: str | None = None
    output_path: Path | None = None


def process_one(
    cif_path: Path,
    json_dir: Path,
    *,
    radial_image_fn=None,
    radial_dir: Path | None = None,
    max_cost: float | None = None,
) -> ProcessResult:
    """Process a single CIF file end to end. Never raises.

    ``radial_image_fn``/``radial_dir`` are optional (the orchestrator wires
    in ``radial_image.save_radial_image`` for real runs) so this function
    stays independently testable without the radial-image dependency chain
    -- when omitted, ``radial_image`` in the output record is simply
    ``None``.

    ``max_cost`` enables the cost pre-filter: when set, structures whose cheap
    cost proxy (see cost_filter.py) exceeds it are returned as
    ``deferred_expensive`` without simulating, so the main parallel pool never
    stalls on the slow high-symmetry/large-cell tail. The slow lane calls this
    with ``max_cost=None`` to force those structures through.
    """
    parsed = cif_parser.parse_cif(cif_path)
    if isinstance(parsed, cif_parser.ParseError):
        return ProcessResult(cod_id=parsed.cod_id, status="skipped_parse_error", reason=parsed.reason)

    n_atoms = atom_filter.count_asymmetric_unit_atoms(parsed)
    if not atom_filter.passes_atom_filter(n_atoms):
        return ProcessResult(cod_id=parsed.cod_id, status="skipped_atom_filter", n_atoms=n_atoms)

    if max_cost is not None and cost_filter.is_expensive(parsed, max_cost=max_cost):
        proxy = cost_filter.cost_proxy(parsed)
        return ProcessResult(
            cod_id=parsed.cod_id,
            status="deferred_expensive",
            n_atoms=n_atoms,
            reason=f"cost_proxy={proxy:.2e} > {max_cost:.2e}",
        )

    try:
        pattern = xrd_simulate.simulate_pattern(cif_path)
    except xrd_simulate.XrdSimulationError as exc:
        return ProcessResult(cod_id=parsed.cod_id, status="skipped_xrd_error", n_atoms=n_atoms, reason=str(exc))

    radial_image_ref = None
    if radial_image_fn is not None and radial_dir is not None:
        radial_image_ref = radial_image_fn(parsed.cod_id, pattern, radial_dir)

    record = record_builder.build_record(
        parsed,
        pattern,
        radial_image_ref=radial_image_ref,
        cif_parser_version=_CIF_PARSER_VERSION,
        xrd_simulator_version=_XRD_SIMULATOR_VERSION,
    )
    output_path = json_writer.write_record(json_dir, parsed.cod_id, record)
    return ProcessResult(cod_id=parsed.cod_id, status="ok", n_atoms=n_atoms, output_path=output_path)


STATUS_TO_MANIFEST = {
    "ok": manifest.STATUS_OK,
    "skipped_parse_error": manifest.STATUS_PARSE_ERROR,
    "skipped_atom_filter": manifest.STATUS_ATOM_FILTER,
    "skipped_xrd_error": manifest.STATUS_XRD_ERROR,
    "deferred_expensive": manifest.STATUS_DEFERRED,
}
