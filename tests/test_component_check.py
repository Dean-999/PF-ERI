import json

import numpy as np
import pytest
from PIL import Image

from pferi.component_check import (
    matching_diagnostics,
    pose_diagnostics,
    translate_crop,
)
from pferi.pose import ANIMALPOSE_KEYPOINT_NAMES


def _features(keypoints, size=(24, 24)):
    return {
        "coordinate_frame": "DELIVERED_CROP_XY",
        "native_size": list(size),
        "keypoints": np.asarray(keypoints, dtype=np.float32).reshape(-1, 2),
    }


def _matches(left, right, left_indices, *, size=(24, 24)):
    left_indices = np.asarray(left_indices, dtype=np.int64)
    return {
        "coordinate_frame": "DELIVERED_CROP_XY",
        "left_native_size": list(size),
        "right_native_size": list(size),
        "pair_indices": np.column_stack((left_indices, np.arange(len(left_indices)) * 3)),
        "left_keypoints": np.asarray(left, dtype=np.float32).reshape(-1, 2),
        "right_keypoints": np.asarray(right, dtype=np.float32).reshape(-1, 2),
    }


def test_translate_crop_preserves_pixels_and_marks_only_translated_source_area():
    pixels = np.zeros((12, 13, 3), dtype=np.uint8)
    pixels[:, :, :] = [21, 43, 65]
    pixels[0, 0] = [255, 0, 9]
    pixels[3, 3] = [1, 127, 254]

    translated, valid = translate_crop(Image.fromarray(pixels))
    result = np.asarray(translated)

    assert translated.mode == "RGB"
    assert translated.size == (13, 12)
    assert result[0, 0].tolist() == [0, 0, 0]
    assert result[7, 8].tolist() == [0, 0, 0]
    assert result[8, 8].tolist() == [255, 0, 9]
    assert result[11, 11].tolist() == [1, 127, 254]
    assert result[8, 12].tolist() == [21, 43, 65]
    assert valid.dtype == np.bool_
    assert valid.shape == (12, 13)
    assert valid.sum() == 4 * 5
    assert valid[8, 8] and valid[11, 11] and valid[11, 12]
    assert not valid[7, 8] and not valid[8, 7]


def test_matching_uses_strict_retained_boundaries_and_keeps_bad_targets_and_unmatched_support():
    original = _features([[15, 15], [16, 15], [15, 16], [4, 4]])
    matches = _matches(
        [[15, 15], [16, 15], [15, 16]],
        [[4, 23], [12, 12], [1, 1]],
        [0, 1, 2],
    )

    result = matching_diagnostics(original, matches)

    assert result["status"] == "SUPPORTED"
    assert result["original_detected_eligible_count"] == 2
    assert result["eligible_matched_count"] == 1
    assert result["outside_origin_match_count"] == 2
    assert result["outside_origin_match_indices"] == [1, 2]
    assert result["matched_support_fraction"] == 0.5
    assert result["per_match_residuals"] == [{
        "match_index": 0,
        "original_xy": [15.0, 15.0],
        "translated_xy": [4.0, 23.0],
        "residual_px": 19.0,
    }]
    assert result["median_residual_px"] == 19.0
    assert result["p90_residual_px"] == 19.0
    json.dumps(result)


def test_empty_matching_diagnostics_mark_zero_denominators_unsupported():
    empty_matches = _matches([], [], [], size=(24, 24))
    empty_original = _features([], size=(24, 24))
    no_detections = matching_diagnostics(empty_original, empty_matches)

    assert no_detections["status"] == "UNSUPPORTED"
    assert no_detections["support_status"] == "UNSUPPORTED"
    assert no_detections["median_residual_px"] is None
    assert no_detections["p90_residual_px"] is None
    assert no_detections["matched_support_fraction"] is None

    unmatched = matching_diagnostics(_features([[2, 3]]), empty_matches)
    assert unmatched["status"] == "UNSUPPORTED"
    assert unmatched["support_status"] == "SUPPORTED"
    assert unmatched["median_residual_px"] is None
    assert unmatched["matched_support_fraction"] == 0.0


def test_matching_rejects_nonfinite_coordinates_duplicate_endpoints_and_wrong_frames():
    original = _features([[2, 3]])
    bad_coordinates = _matches([[2, 3]], [[np.nan, 11]], [0])
    with pytest.raises(ValueError, match="finite"):
        matching_diagnostics(original, bad_coordinates)

    duplicate_endpoints = _matches([[2, 3], [2, 3]], [[10, 11], [10, 11]], [0, 0])
    with pytest.raises(ValueError, match="must not repeat"):
        matching_diagnostics(original, duplicate_endpoints)

    wrong_frame = _matches([[2, 3]], [[10, 11]], [0])
    wrong_frame["coordinate_frame"] = "RESIZED_XY"
    with pytest.raises(ValueError, match="coordinate_frame"):
        matching_diagnostics(original, wrong_frame)


def _pose_record(points, names=None, *, size=(32, 30)):
    if names is None:
        names = list(ANIMALPOSE_KEYPOINT_NAMES)
    return {
        "coordinate_frame": "DELIVERED_CROP_XY",
        "native_size": list(size),
        "keypoint_names": list(names),
        "keypoints": np.asarray(points, dtype=np.float32).reshape(-1, 2),
    }


def test_pose_joins_by_name_and_keeps_out_of_frame_targets_in_original_eligible_residuals():
    original_points = np.tile([28.0, 26.0], (20, 1))
    translated_points = original_points + 8
    original_points[0] = [23, 21]
    original_points[1] = [24, 21]  # x == W - 8 is excluded.
    original_points[2] = [1, 1]
    translated_points[0] = [31, 29]
    translated_points[1] = [32, 29]
    translated_points[2] = [-2, 5]  # Out of frame, still measured for original eligibility.
    reverse = list(reversed(range(20)))

    result = pose_diagnostics(
        _pose_record(original_points),
        _pose_record(translated_points[reverse], [ANIMALPOSE_KEYPOINT_NAMES[i] for i in reverse]),
    )

    assert result["status"] == "SUPPORTED"
    assert result["eligible_point_count_by_image"] == {"original": 2, "translated": 1}
    assert result["eligible_names"] == ["L_Eye", "L_EarBase"]
    assert "R_Eye" in result["excluded_names"]
    assert result["keypoints"]["L_Eye"]["translated_xy"] == [31.0, 29.0]
    assert result["keypoints"]["L_Eye"]["residual_px"] == 0.0
    ear = result["keypoints"]["L_EarBase"]
    assert ear["translated_xy"] == [-2.0, 5.0]
    assert ear["translated_in_frame"] is False
    assert ear["residual_px"] == pytest.approx(np.hypot(11, 4))
    assert result["median_residual_px"] == pytest.approx(np.hypot(11, 4) / 2)
    json.dumps(result)


def test_pose_zero_eligible_points_and_invalid_names_or_nonfinite_coordinates():
    original = np.tile([28.0, 26.0], (20, 1))
    translated = original + 8
    unsupported = pose_diagnostics(_pose_record(original), _pose_record(translated))
    assert unsupported["status"] == "UNSUPPORTED"
    assert unsupported["eligible_point_count_by_image"]["original"] == 0
    assert unsupported["median_residual_px"] is None
    assert unsupported["p90_residual_px"] is None
    assert len(unsupported["excluded_names"]) == 20

    bad_names = list(ANIMALPOSE_KEYPOINT_NAMES)
    bad_names[0] = "Unknown"
    with pytest.raises(ValueError, match="fixed AnimalPose20 names"):
        pose_diagnostics(_pose_record(original), _pose_record(translated, bad_names))

    bad_points = translated.copy()
    bad_points[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        pose_diagnostics(_pose_record(original), _pose_record(bad_points))
