"""Source manifest IO and stable identifiers for the M2 image resource."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import yaml


SOURCE_COLUMNS = {"path", "source", "unique_name", "encounter", "mask", "pose"}
SOURCES = ("foe_bohemia", "foe_carpaths", "snpa")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_path(value: str) -> str:
    path = Path(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe source image path: {value!r}")
    return path.as_posix()


def image_id(path: str) -> str:
    return Path(source_path(path)).stem


def read_source(path: Path) -> list[tuple[int, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = SOURCE_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"source metadata missing columns: {sorted(missing)}")
        rows = [(number, row) for number, row in enumerate(reader, 2)]
    paths = [source_path(row["path"]) for _, row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate source image paths")
    return sorted(rows, key=lambda item: source_path(item[1]["path"]))


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    return config


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
