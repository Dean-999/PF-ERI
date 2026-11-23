"""Compare reproduction artifacts and build their manifest records."""

import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .data.core import sha256_file

VOLATILE_KEYS = {"provenance", "generated_at", "generated_utc", "generated_at_utc", "git_commit", "source_revision"}
TOLERANCE = Decimal("1e-9")
MISSING = object()
CHECKPOINT_PROVENANCE = {
    "$.metadata.predictions_sha256",
    "$.metadata.metadata.input_manifest_sha256",
    "$.metadata.metadata.inputs",
}


def _key_path(parent: str, key: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
        return f"{parent}.{key}"
    return f"{parent}[{json.dumps(key)}]"


def _is_path(key: str, value: object) -> bool:
    return isinstance(value, str) and (
        value.startswith("/") or bool({"path", "folder"} & set(key.lower().split("_")))
    )


@dataclass
class _Comparison:
    max_difference: float = 0.0
    first_mismatch: str | None = None
    ignored_paths: list[str] = field(default_factory=list)

    def mismatch(self, path: str) -> None:
        if self.first_mismatch is None:
            self.first_mismatch = path

    def compare(self, left, right, path="$", ignored=frozenset()) -> None:
        if type(left) in (int, float, Decimal) and type(right) in (int, float, Decimal):
            if left == right:
                return
            difference = abs(left - right)
            if not math.isnan(difference):
                self.max_difference = max(self.max_difference, float(difference))
            tolerance = float(TOLERANCE) if isinstance(difference, float) else TOLERANCE
            if not difference <= tolerance:
                self.mismatch(path)
        elif type(left) is not type(right):
            self.mismatch(path)
        elif isinstance(left, dict):
            for key in sorted(left.keys() | right.keys()):
                child = _key_path(path, key)
                a, b = left.get(key, MISSING), right.get(key, MISSING)
                if key in VOLATILE_KEYS or child in ignored or _is_path(key, a) or _is_path(key, b):
                    self.ignored_paths.append(child)
                else:
                    self.compare(a, b, child, ignored)
        elif isinstance(left, list):
            if len(left) != len(right):
                self.mismatch(path)
            for index, (a, b) in enumerate(zip(left, right)):
                self.compare(a, b, f"{path}[{index}]", ignored)
        elif left != right:
            self.mismatch(path)


def _compare_npz(canonical: Path, regenerated: Path, comparison: _Comparison) -> None:
    with np.load(canonical, allow_pickle=False) as left, np.load(regenerated, allow_pickle=False) as right:
        for key in sorted(set(left.files) | set(right.files)):
            path = _key_path("$", key)
            if key not in left.files or key not in right.files:
                comparison.mismatch(path)
                continue
            a, b = left[key], right[key]
            if key == "metadata":
                comparison.compare(
                    json.loads(a.item(), parse_float=Decimal),
                    json.loads(b.item(), parse_float=Decimal),
                    path,
                    CHECKPOINT_PROVENANCE,
                )
            elif a.shape != b.shape or a.dtype != b.dtype:
                comparison.mismatch(path)
            else:
                comparison.compare(a.tolist(), b.tolist(), path)


def compare_artifact(canonical: Path, regenerated: Path) -> dict:
    """Return hashes, comparison metrics, and any file-read failure."""
    comparison = _Comparison()
    record = {
        "canonical_path": str(canonical),
        "regenerated_path": str(regenerated),
        "canonical_sha256": None,
        "regenerated_sha256": None,
    }
    for key, path in (("canonical_sha256", canonical), ("regenerated_sha256", regenerated)):
        try:
            record[key] = sha256_file(path)
        except OSError as error:
            record.setdefault("errors", []).append(str(error))
    if "errors" not in record:
        try:
            if canonical.suffix == ".npz":
                _compare_npz(canonical, regenerated, comparison)
            else:
                comparison.compare(
                    json.loads(canonical.read_bytes(), parse_float=Decimal),
                    json.loads(regenerated.read_bytes(), parse_float=Decimal),
                )
        except (OSError, ValueError, BadZipFile) as error:
            record["errors"] = [str(error)]
    if "errors" in record:
        comparison.mismatch("$")
    return {
        **record,
        "status": "MATCH" if comparison.first_mismatch is None else "MISMATCH",
        "max_numeric_difference": "Infinity" if math.isinf(comparison.max_difference) else comparison.max_difference,
        "first_mismatch_path": comparison.first_mismatch,
        "ignored_key_paths": comparison.ignored_paths,
        "ignored_key_paths_count": len(comparison.ignored_paths),
    }


def overall_status(artifacts: list[dict], stages: list[dict]) -> str:
    if artifacts and all(row["status"] == "MATCH" for row in artifacts) and all(
        stage["status"] == "PASS" for stage in stages
    ):
        return "REPRODUCED"
    return "NOT_REPRODUCED"
