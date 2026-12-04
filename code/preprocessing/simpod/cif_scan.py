"""Enumerate CIF files under the COD tree, prefix-agnostic.

COD lays CIF files out as ``cif/<first-digit>/<next2>/<next2>/<7-digit-id>.cif``.
This module never hardcodes which top-level prefix directories exist, so the
pipeline picks up newly-synced prefixes (e.g. after a future ``svn update``)
on its next run with no code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator


def iter_cif_paths(cif_root: Path, prefixes: Iterable[str] | None = None) -> Iterator[Path]:
    """Yield every ``.cif`` file under ``cif_root``.

    If ``prefixes`` is given, only those top-level prefix directories (e.g.
    ``["1", "2"]``) are scanned; otherwise every prefix directory currently
    present under ``cif_root`` is scanned.
    """
    if prefixes is not None:
        roots = [cif_root / p for p in prefixes]
    else:
        roots = sorted(p for p in cif_root.iterdir() if p.is_dir())

    for root in roots:
        if not root.is_dir():
            continue
        yield from sorted(root.rglob("*.cif"))


def cod_id_from_path(path: Path) -> str:
    """Extract the COD numeric ID from a CIF filename (robust to leading zeros)."""
    return path.stem.lstrip("0") or "0"
