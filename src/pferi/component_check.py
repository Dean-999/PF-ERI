"""Pure geometric diagnostics for fixed translations of delivered RGB crops."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from PIL import Image

from .pose import ANIMALPOSE_KEYPOINT_NAMES


_SHIFT = (8, 8)
_COORDINATE_FRAME = "DELIVERED_CROP_XY"


def translate_crop(crop: Image.Image) -> tuple[Image.Image, np.ndarray]:
    """Translate an RGB crop by eight pixels down and right, filling with black."""
    if not isinstance(crop, Image.Image):
        raise TypeError("crop must be a PIL image")
    if crop.mode != "RGB" or crop.width <= 0 or crop.height <= 0:
        raise ValueError("crop must be a nonempty RGB image")

    translated = Image.new("RGB", crop.size, (0, 0, 0))
    translated.paste(crop, _SHIFT)
    valid = np.zeros((crop.height, crop.width), dtype=np.bool_)
    valid[8:, 8:] = True
    return translated, valid


def _record(value, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _native_size(value, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{name} must contain width and height")
    if any(isinstance(dimension, bool) or not isinstance(dimension, Integral)
           for dimension in value):
        raise TypeError(f"{name} dimensions must be integers")
    width, height = map(int, value)
    if width <= 0 or height <= 0:
        raise ValueError(f"{name} dimensions must be positive")
    return width, height


def _require_frame(record: Mapping, name: str) -> None:
    if record.get("coordinate_frame") != _COORDINATE_FRAME:
        raise ValueError(f"{name} coordinate_frame must be {_COORDINATE_FRAME}")


def _points(value, name: str) -> np.ndarray:
    try:
        points = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must have shape N by 2") from error
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape N by 2")
    if not np.issubdtype(points.dtype, np.number) or np.issubdtype(
        points.dtype, np.complexfloating,
    ):
        raise TypeError(f"{name} must contain real numeric coordinates")
    with np.errstate(over="ignore", invalid="ignore"):
        points = points.astype(np.float64, copy=False)
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must be finite")
    return points


def _inside(points: np.ndarray, width: int, height: int) -> np.ndarray:
    return ((points[:, 0] >= 0) & (points[:, 0] < width)
            & (points[:, 1] >= 0) & (points[:, 1] < height))


def _retained(points: np.ndarray, width: int, height: int) -> np.ndarray:
    return ((points[:, 0] >= 0) & (points[:, 0] < width - 8)
            & (points[:, 1] >= 0) & (points[:, 1] < height - 8))


def _translated_valid(points: np.ndarray, width: int, height: int) -> np.ndarray:
    return ((points[:, 0] >= 8) & (points[:, 0] < width)
            & (points[:, 1] >= 8) & (points[:, 1] < height))


def _xy(point: np.ndarray) -> list[float]:
    return [float(point[0]), float(point[1])]


def _residual_summary(residuals: list[float]) -> tuple[str, float | None, float | None]:
    if not residuals:
        return "UNSUPPORTED", None, None
    values = np.asarray(residuals, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("computed residuals must be finite")
    return "SUPPORTED", float(np.median(values)), float(np.quantile(values, 0.9))


def matching_diagnostics(original_features, match_record) -> dict:
    """Measure local-match displacement against the known eight-pixel shift."""
    original = _record(original_features, "original_features")
    matches = _record(match_record, "match_record")
    _require_frame(original, "original_features")
    _require_frame(matches, "match_record")
    width, height = _native_size(original.get("native_size"), "original_features native_size")
    if (_native_size(matches.get("left_native_size"), "match_record left_native_size")
            != (width, height)
            or _native_size(matches.get("right_native_size"), "match_record right_native_size")
            != (width, height)):
        raise ValueError("matching records must share the unchanged native dimensions")

    detected = _points(original.get("keypoints"), "original_features keypoints")
    if not _inside(detected, width, height).all():
        raise ValueError("original_features keypoints must be inside native_size")
    left = _points(matches.get("left_keypoints"), "match_record left_keypoints")
    right = _points(matches.get("right_keypoints"), "match_record right_keypoints")
    if len(left) != len(right):
        raise ValueError("match_record endpoint arrays must have equal length")
    if (not _inside(left, width, height).all()
            or not _inside(right, width, height).all()):
        raise ValueError("match_record keypoints must be inside native_size")

    pair_indices = np.asarray(matches.get("pair_indices"))
    if (pair_indices.ndim != 2 or pair_indices.shape != (len(left), 2)
            or not np.issubdtype(pair_indices.dtype, np.integer)):
        raise ValueError("match_record pair_indices must have shape N by 2 and integer values")
    if (pair_indices < 0).any() or (pair_indices[:, 0] >= len(detected)).any():
        raise ValueError("match_record pair_indices contain an invalid original feature index")
    if (len(np.unique(pair_indices[:, 0])) != len(left)
            or len(np.unique(pair_indices[:, 1])) != len(right)):
        raise ValueError("match_record must not repeat matched feature endpoints")
    if not np.array_equal(left, detected[pair_indices[:, 0]]):
        raise ValueError("match_record left_keypoints must match original feature indices")

    detected_eligible = _retained(detected, width, height)
    match_eligible = _retained(left, width, height)
    residuals = np.hypot(
        right[match_eligible, 0] - left[match_eligible, 0] - 8,
        right[match_eligible, 1] - left[match_eligible, 1] - 8,
    )
    per_match_residuals = [
        {
            "match_index": int(index),
            "original_xy": _xy(left[index]),
            "translated_xy": _xy(right[index]),
            "residual_px": float(residual),
        }
        for index, residual in zip(np.flatnonzero(match_eligible), residuals)
    ]
    outside_indices = np.flatnonzero(~match_eligible).tolist()
    status, median, p90 = _residual_summary(residuals.tolist())
    original_eligible_count = int(detected_eligible.sum())
    eligible_matched_count = int(match_eligible.sum())

    return {
        "status": status,
        "support_status": "SUPPORTED" if original_eligible_count else "UNSUPPORTED",
        "coordinate_frame": _COORDINATE_FRAME,
        "native_size": [width, height],
        "translation_xy": list(_SHIFT),
        "original_detected_eligible_count": original_eligible_count,
        "eligible_matched_count": eligible_matched_count,
        "outside_origin_match_count": len(outside_indices),
        "outside_origin_match_indices": outside_indices,
        "per_match_residuals": per_match_residuals,
        "median_residual_px": median,
        "p90_residual_px": p90,
        "matched_support_fraction": (
            eligible_matched_count / original_eligible_count
            if original_eligible_count else None
        ),
    }


def pose_diagnostics(original_record, translated_record) -> dict:
    """Join AnimalPose points by fixed name and measure retained-point equivariance."""
    original = _record(original_record, "original_record")
    translated = _record(translated_record, "translated_record")
    _require_frame(original, "original_record")
    _require_frame(translated, "translated_record")
    width, height = _native_size(original.get("native_size"), "original_record native_size")
    if _native_size(translated.get("native_size"), "translated_record native_size") != (
        width, height,
    ):
        raise ValueError("pose records must share the unchanged native dimensions")

    def named_points(record: Mapping, label: str) -> dict[str, np.ndarray]:
        names = record.get("keypoint_names")
        if (not isinstance(names, (list, tuple))
                or any(not isinstance(name, str) for name in names)
                or len(names) != len(ANIMALPOSE_KEYPOINT_NAMES)
                or len(set(names)) != len(names)
                or set(names) != set(ANIMALPOSE_KEYPOINT_NAMES)):
            raise ValueError(f"{label} keypoint_names must contain the fixed AnimalPose20 names")
        points = _points(record.get("keypoints"), f"{label} keypoints")
        if len(points) != len(names):
            raise ValueError(f"{label} keypoints must match keypoint_names")
        return {name: points[index] for index, name in enumerate(names)}

    original_points = named_points(original, "original_record")
    translated_points = named_points(translated, "translated_record")
    raw_original = np.asarray([original_points[name] for name in ANIMALPOSE_KEYPOINT_NAMES])
    raw_translated = np.asarray([translated_points[name] for name in ANIMALPOSE_KEYPOINT_NAMES])
    original_eligible = _retained(raw_original, width, height)
    translated_eligible = _translated_valid(raw_translated, width, height)
    residuals = np.hypot(
        raw_translated[original_eligible, 0] - raw_original[original_eligible, 0] - 8,
        raw_translated[original_eligible, 1] - raw_original[original_eligible, 1] - 8,
    )
    residual_by_name = dict(zip(
        (name for name, eligible in zip(ANIMALPOSE_KEYPOINT_NAMES, original_eligible) if eligible),
        residuals,
    ))
    keypoint_diagnostics = {}
    for index, name in enumerate(ANIMALPOSE_KEYPOINT_NAMES):
        original_xy = raw_original[index]
        translated_xy = raw_translated[index]
        keypoint_diagnostics[name] = {
            "original_xy": _xy(original_xy),
            "translated_xy": _xy(translated_xy),
            "original_in_frame": bool(_inside(raw_original[index:index + 1], width, height)[0]),
            "translated_in_frame": bool(
                _inside(raw_translated[index:index + 1], width, height)[0]
            ),
            "original_eligible": bool(original_eligible[index]),
            "translated_eligible": bool(translated_eligible[index]),
            "residual_px": (
                float(residual_by_name[name]) if name in residual_by_name else None
            ),
        }

    residual_list = residuals.tolist()
    status, median, p90 = _residual_summary(residual_list)
    return {
        "status": status,
        "coordinate_frame": _COORDINATE_FRAME,
        "native_size": [width, height],
        "translation_xy": list(_SHIFT),
        "eligible_point_count_by_image": {
            "original": int(original_eligible.sum()),
            "translated": int(translated_eligible.sum()),
        },
        "eligible_names": [
            name for name, eligible in zip(ANIMALPOSE_KEYPOINT_NAMES, original_eligible)
            if eligible
        ],
        "excluded_names": [
            name for name, eligible in zip(ANIMALPOSE_KEYPOINT_NAMES, original_eligible)
            if not eligible
        ],
        "translated_excluded_names": [
            name for name, eligible in zip(ANIMALPOSE_KEYPOINT_NAMES, translated_eligible)
            if not eligible
        ],
        "keypoints": keypoint_diagnostics,
        "median_residual_px": median,
        "p90_residual_px": p90,
    }
