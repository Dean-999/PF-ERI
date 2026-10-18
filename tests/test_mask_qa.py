from __future__ import annotations

import json

import numpy as np

from pferi.mask_qa import analyze_mask, decode_mask


def mask_text(size: tuple[int, int], counts: list[int] | str) -> str:
    return json.dumps({"size": list(size), "counts": counts})


def test_decode_compressed_coco_rle_fixture() -> None:
    decoded = decode_mask(mask_text((2, 3), "221O"))
    expected = np.array([[False, True, False], [False, True, True]])
    np.testing.assert_array_equal(decoded, expected)
    assert decoded.dtype == np.bool_


def test_missing_and_non_anomalous_without_image_dimensions_are_unknown() -> None:
    missing = analyze_mask("", None)
    unknown = analyze_mask(mask_text((2, 3), [2, 2, 1, 1]), None)
    assert missing["mask_available"] is False
    assert missing["mask_quality_status"] == "UNKNOWN"
    assert unknown["mask_quality_status"] == "UNKNOWN"
    assert unknown["animal_area_ratio"] == ""


def test_empty_full_and_dimension_mismatch_masks_are_suspect() -> None:
    empty = analyze_mask(mask_text((2, 3), [6]), (3, 2))
    full = analyze_mask(mask_text((2, 3), [0, 6]), (3, 2))
    mismatch = analyze_mask(mask_text((2, 3), [2, 2, 1, 1]), (4, 2))
    assert empty["mask_quality_status"] == "suspect"
    assert full["mask_quality_status"] == "suspect"
    assert mismatch["mask_quality_status"] == "suspect"
    assert mismatch["mask_quality_reason"] == "dimension_mismatch"
    assert mismatch["animal_area_ratio"] == ""


def test_matching_dimensions_pass_and_report_geometry() -> None:
    result = analyze_mask(mask_text((2, 3), [2, 2, 1, 1]), (3, 2))
    assert result["mask_quality_status"] == "valid"
    assert result["mask_quality_reason"] == "geometry_pass"
    assert result["animal_area_ratio"] == 0.5
    assert result["mask_area_px"] == 3
    assert result["mask_component_count"] == 1


def test_disconnected_foreground_components_are_suspect() -> None:
    result = analyze_mask(mask_text((3, 4), [0, 1, 10, 1, 0]), (4, 3))
    assert result["mask_quality_status"] == "suspect"
    assert result["mask_quality_reason"] == "multiple_components"
    assert result["mask_component_count"] == 2


def test_pose_only_flags_when_all_valid_keypoints_are_outside() -> None:
    outside = analyze_mask(
        mask_text((2, 3), [2, 2, 1, 1]),
        (3, 2),
        json.dumps({"nose": [0, 0], "tailbase": [2, 0]}),
    )
    inside = analyze_mask(
        mask_text((2, 3), [2, 2, 1, 1]),
        (3, 2),
        json.dumps({"nose": [1, 1]}),
    )
    invalid = analyze_mask(
        mask_text((2, 3), [2, 2, 1, 1]),
        (3, 2),
        json.dumps({"nose": [99, 99]}),
    )
    assert outside["mask_quality_status"] == "suspect"
    assert outside["pose_containment_status"] == "suspect"
    assert inside["mask_quality_status"] == "valid"
    assert inside["pose_containment_status"] == "valid"
    assert invalid["mask_quality_status"] == "valid"
    assert invalid["pose_containment_status"] == "UNKNOWN"


def test_malformed_mask_is_suspect() -> None:
    result = analyze_mask("{not-json", (3, 2))
    assert result["mask_available"] is True
    assert result["mask_quality_status"] == "suspect"
    assert result["mask_quality_reason"] == "malformed_mask"
