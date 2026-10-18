"""Atomic JSON persistence for project outputs."""

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path


def _atomic_write_json(value: Mapping[str, object], path: Path) -> None:
    """Persist JSON through a temporary file, fsync, and atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
