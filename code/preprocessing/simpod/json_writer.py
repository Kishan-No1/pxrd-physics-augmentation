"""One JSON file per structure, sharded by ID prefix, written atomically.

Sharding avoids a single directory holding ~500K files (filesystem
slowdown); atomic temp-file-then-rename ensures a crash mid-write never
leaves a half-written file that the manifest would mistake for "done".
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _sharded_path(root: Path, cod_id: str, suffix: str) -> Path:
    prefix = cod_id[0]
    return root / prefix / f"{cod_id}{suffix}"


def json_path_for(json_dir: Path, cod_id: str) -> Path:
    return _sharded_path(json_dir, cod_id, ".json")


def write_record(json_dir: Path, cod_id: str, record: dict[str, Any]) -> Path:
    dest = json_path_for(json_dir, cod_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f)
    os.replace(tmp, dest)
    return dest
