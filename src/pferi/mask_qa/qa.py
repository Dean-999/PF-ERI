"""Conservative quality checks for CzechLynx COCO RLE masks."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


MASK_QUALITY_METHOD = "coco_rle_geometry_pose_containment"
MASK_QUALITY_VERSION = "m2_mask_qa_v1"
_STATUS_UNKNOWN = "UNKNOWN"


def _compressed_counts(encoded: str) -> list[int]:
    """Decode the compressed COCO RLE counts without allocating a mask."""
    counts: list[int] = []
    position = 0
    while position < len(encoded):
        value = 0
        shift = 0
        while True:
            code = ord(encoded[position]) - 48
            if not 0 <= code <= 63:
                raise ValueError("RLE contains an invalid character")
            position += 1
            value |= (code & 0x1F) << shift
            more = bool(code & 0x20)
            shift += 5
            if not more:
                break
            if position >= len(encoded):
                raise ValueError("RLE continuation is truncated")
        if value & (1 << (shift - 1)):
            value |= ~0 << shift
        if len(counts) > 2:
            value += counts[-2]
        if value < 0:
            raise ValueError("RLE contains a negative run length")
        counts.append(value)
    return counts


def _positive_ints(values: Any, label: str) -> tuple[int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"{label} must contain two positive integers")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError(f"{label} must contain two positive integers")
    return int(values[0]), int(values[1])


def _parse_rle(mask_text: str) -> tuple[int, int, list[int]]:
    if not isinstance(mask_text, str) or not mask_text.strip():
        raise ValueError("mask is missing")
    try:
        payload = json.loads(mask_text)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("mask is not valid JSON") from error
    if not isinstance(payload, Mapping):
        raise ValueError("mask must be a JSON object")
    height, width = _positive_ints(payload.get("size"), "mask size")
    encoded = payload.get("counts")
    if isinstance(encoded, str):
        counts = _compressed_counts(encoded)
    elif isinstance(encoded, list) and all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in encoded
    ):
        counts = [int(value) for value in encoded]
    else:
        raise ValueError("mask counts must be a list or compressed string")
    if sum(counts) != height * width:
        raise ValueError("mask RLE runs do not fill its declared canvas")
    return height, width, counts


def decode_mask(mask_text: str) -> np.ndarray:
    """Decode a COCO RLE JSON mask in ``(height, width)`` row/column order."""
    height, width, counts = _parse_rle(mask_text)
    flat = np.zeros(height * width, dtype=bool)
    cursor = 0
    foreground = False
    for count in counts:
        if foreground and count:
            flat[cursor : cursor + count] = True
        cursor += count
        foreground = not foreground
    return flat.reshape((height, width), order="F")


def _mask_area(counts: Sequence[int]) -> int:
    return int(sum(counts[1::2]))


def _point_values(counts: Sequence[int], total: int, indices: Sequence[int]) -> list[bool]:
    """Return foreground values for column-major flat indices."""
    values = [False] * len(indices)
    ordered = sorted(enumerate(indices), key=lambda item: item[1])
    run_end = 0
    run_foreground = False
    run_index = 0
    for output_index, target in ordered:
        if target < 0 or target >= total:
            continue
        while target >= run_end and run_index < len(counts):
            run_end += counts[run_index]
            run_foreground = run_index % 2 == 1
            run_index += 1
        values[output_index] = run_foreground
    return values


def _parse_pose(pose_text: str, width: int, height: int) -> tuple[list[tuple[float, float]] | None, str]:
    if not isinstance(pose_text, str) or not pose_text.strip():
        return None, "missing"
    try:
        payload = json.loads(pose_text)
    except (TypeError, json.JSONDecodeError):
        return None, "invalid"
    if not isinstance(payload, Mapping) or not payload:
        return None, "invalid"
    points: list[tuple[float, float]] = []
    for coordinates in payload.values():
        if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 2:
            return None, "invalid"
        x, y = coordinates
        if isinstance(x, bool) or isinstance(y, bool):
            return None, "invalid"
        try:
            x_float, y_float = float(x), float(y)
        except (TypeError, ValueError):
            return None, "invalid"
        if not math.isfinite(x_float) or not math.isfinite(y_float):
            return None, "invalid"
        if not 0 <= x_float < width or not 0 <= y_float < height:
            return None, "invalid"
        points.append((x_float, y_float))
    return (points or None), "valid"


def _rle_component_count(height: int, width: int, counts: Sequence[int]) -> int:
    """Count 4-connected components by sweeping foreground RLE intervals."""
    total = height * width
    area = _mask_area(counts)
    if area == 0:
        return 0
    if area == total:
        return 1

    columns: list[list[tuple[int, int]]] = [[] for _ in range(width)]
    cursor = 0
    foreground = False
    for count in counts:
        end = cursor + count
        if foreground:
            start = cursor
            while start < end:
                column, row = divmod(start, height)
                segment_end = min(end, (column + 1) * height)
                columns[column].append((row, segment_end - column * height))
                start = segment_end
        cursor = end
        foreground = not foreground

    parent: list[int] = []
    components = 0
    previous: list[tuple[int, int, int]] = []

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        nonlocal components
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root
            components -= 1

    for intervals in columns:
        merged: list[tuple[int, int]] = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))

        current: list[tuple[int, int, int]] = []
        for start, end in merged:
            node = len(parent)
            parent.append(node)
            components += 1
            current.append((start, end, node))

        previous_index = 0
        for current_start, current_end, current_node in current:
            while previous_index < len(previous) and previous[previous_index][1] <= current_start:
                previous_index += 1
            overlap_index = previous_index
            while overlap_index < len(previous) and previous[overlap_index][0] < current_end:
                union(current_node, previous[overlap_index][2])
                overlap_index += 1
        previous = current
    return components


def _empty_result(mask_available: bool, reason: str) -> dict[str, object]:
    return {
        "mask_available": mask_available,
        "mask_quality_status": _STATUS_UNKNOWN,
        "mask_quality_reason": reason,
        "mask_quality_method": MASK_QUALITY_METHOD,
        "mask_quality_version": MASK_QUALITY_VERSION,
        "animal_area_ratio": "",
        "mask_area_px": "",
        "mask_component_count": "",
        "pose_status": _STATUS_UNKNOWN,
        "pose_containment_status": _STATUS_UNKNOWN,
    }


def analyze_mask(
    mask_text: str,
    image_size: tuple[int, int] | None,
    pose_text: str = "",
) -> dict[str, object]:
    """Analyze mask geometry and conservative pose containment.

    ``image_size`` is ``(width, height)``.  Without it, only RLE-local checks
    run, so a non-anomalous mask remains ``UNKNOWN`` rather than being treated
    as valid.
    """
    mask_available = isinstance(mask_text, str) and bool(mask_text.strip())
    if not mask_available:
        return _empty_result(False, "missing_mask")
    try:
        height, width, counts = _parse_rle(mask_text)
    except ValueError:
        return {
            **_empty_result(True, "malformed_mask"),
            "mask_quality_status": "suspect",
        }

    total = height * width
    area = _mask_area(counts)
    result = _empty_result(True, "image_dimensions_unavailable")
    result["mask_area_px"] = area
    result["mask_component_count"] = _rle_component_count(height, width, counts)

    if area == 0:
        result["mask_quality_status"] = "suspect"
        result["mask_quality_reason"] = "empty_mask"
    elif area == total:
        result["mask_quality_status"] = "suspect"
        result["mask_quality_reason"] = "full_frame_mask"
    elif result["mask_component_count"] > 1:
        result["mask_quality_status"] = "suspect"
        result["mask_quality_reason"] = "multiple_components"

    declared_size = (width, height)
    requested_size: tuple[int, int] | None = None
    if image_size is not None:
        try:
            requested_size = _positive_ints(image_size, "image size")
        except ValueError:
            result["mask_quality_status"] = "suspect"
            result["mask_quality_reason"] = "dimension_mismatch"
        if requested_size is not None and requested_size != declared_size:
            result["mask_quality_status"] = "suspect"
            result["mask_quality_reason"] = "dimension_mismatch"

    pose_points, pose_status = _parse_pose(pose_text, width, height)
    result["pose_status"] = pose_status
    dimensions_match = image_size is None or requested_size == declared_size
    if pose_points is not None and dimensions_match:
        indices = [int(y) + int(x) * height for x, y in pose_points]
        inside = _point_values(counts, total, indices)
        result["pose_containment_status"] = "valid" if any(inside) else "suspect"
        if not any(inside) and result["mask_quality_status"] != "suspect":
            result["mask_quality_status"] = "suspect"
            result["mask_quality_reason"] = "pose_outside_mask"
    elif pose_status == "valid":
        result["pose_containment_status"] = _STATUS_UNKNOWN

    if requested_size != declared_size:
        return result

    if requested_size is not None:
        if result["mask_quality_status"] != "suspect":
            result["mask_quality_status"] = "valid"
            result["mask_quality_reason"] = "geometry_pass"
        if result["mask_quality_status"] == "valid":
            result["animal_area_ratio"] = area / total
    return result


__all__ = ["analyze_mask", "decode_mask"]
