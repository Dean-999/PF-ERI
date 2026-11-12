import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pferi._vendor.xfeat.xfeat import XFeat
from pferi.local_matching import (
    extract_xfeat_features,
    load_xfeat,
    match_smnn_xfeat_features,
    match_xfeat_features,
)


ROOT = Path(__file__).resolve().parents[1]


class SyntheticExtractor:
    dev = torch.device("cpu")

    def __init__(self, outputs=()):
        self.outputs = list(outputs)
        self.inputs = []
        self.match_calls = 0

    def detectAndCompute(self, tensor):
        self.inputs.append(tensor.detach().clone())
        return [self.outputs.pop(0)]

    def match(self, left, right, min_cossim=0.82):
        self.match_calls += 1
        return XFeat.match(self, left, right, min_cossim=min_cossim)


def _output(keypoints, scores, descriptors):
    return {
        "keypoints": torch.as_tensor(keypoints, dtype=torch.float32).reshape(-1, 2),
        "scores": torch.as_tensor(scores, dtype=torch.float32).reshape(-1),
        "descriptors": torch.as_tensor(descriptors, dtype=torch.float32),
    }


def _records(left_descriptors, right_descriptors, *, left_points=None, right_points=None):
    if left_points is None:
        left_points = np.array([[5, 6], [11, 12], [17, 18]], dtype=np.float32)[:len(left_descriptors)]
    if right_points is None:
        right_points = np.array([[25, 26], [31, 32], [37, 38]], dtype=np.float32)[:len(right_descriptors)]
    outputs = [
        _output(left_points, np.ones(len(left_points)), left_descriptors),
        _output(right_points, np.ones(len(right_points)), right_descriptors),
    ]
    extractor = SyntheticExtractor(outputs)
    crops = [Image.new("RGB", (64, 48)), Image.new("RGB", (48, 64))]
    return extractor, extract_xfeat_features(extractor, crops)


def test_extraction_converts_rgb_to_float32_bchw_and_keeps_native_non_square_coordinates():
    pixels = np.full((40, 65, 3), [255, 128, 0], dtype=np.uint8)
    pixels[3, 7] = [0, 64, 255]
    pixels2 = np.full((35, 47, 3), [31, 127, 239], dtype=np.uint8)
    crops = [Image.fromarray(pixels), Image.fromarray(pixels2)]
    outputs = [
        _output([[64, 39]], [0.75], np.ones((1, 64))),
        _output([[46, 34]], [0.5], np.full((1, 64), 2)),
    ]
    extractor = SyntheticExtractor(outputs)

    records = extract_xfeat_features(extractor, crops)

    assert len(extractor.inputs) == 2
    for tensor, pixels in zip(extractor.inputs, (pixels, pixels2)):
        assert tensor.shape == (1, 3, *pixels.shape[:2])
        expected = pixels.astype(np.float32).transpose(2, 0, 1) / np.float32(255)
        assert tensor.dtype == torch.float32
        assert tensor.min() >= 0
        assert tensor.max() <= 1
        assert np.array_equal(tensor.numpy()[0], expected)
    assert records[0]["native_size"] == [65, 40]
    assert records[0]["coordinate_frame"] == "DELIVERED_CROP_XY"
    assert np.array_equal(records[0]["keypoints"], [[64, 39]])
    assert records[1]["native_size"] == [47, 35]
    assert np.array_equal(records[1]["keypoints"], [[46, 34]])
    for record in records:
        for field, shape in (("keypoints", (1, 2)), ("scores", (1,)), ("descriptors", (1, 64))):
            assert record[field].shape == shape
            assert record[field].dtype == np.float32
            assert record[field].flags.owndata
            assert np.isfinite(record[field]).all()


@pytest.mark.parametrize(
    ("output", "exception", "message"),
    [
        (_output([[1, 2]], [1], np.ones((1, 63))), ValueError, "descriptors must have shape"),
        (_output([[1, 2]], [], np.ones((1, 64))), ValueError, "equal length"),
        (_output([[1, 2]], [np.nan], np.ones((1, 64))), ValueError, "scores must be finite"),
        (_output([[1, 2]], [1], np.full((1, 64), np.nan)), ValueError, "descriptors must be finite"),
        (_output([[-1, 2]], [1], np.ones((1, 64))), ValueError, "native bounds"),
        (_output([[65, 2]], [1], np.ones((1, 64))), ValueError, "native bounds"),
    ],
)
def test_extraction_rejects_malformed_upstream_features(output, exception, message):
    extractor = SyntheticExtractor([output])
    with pytest.raises(exception, match=message):
        extract_xfeat_features(extractor, [Image.new("RGB", (65, 40))])


def test_extraction_rejects_wrong_tensor_type_and_preserves_producer_failures():
    malformed = _output([[1, 2]], [1], np.ones((1, 64)))
    malformed["scores"] = np.ones((1,), dtype=np.float32)
    with pytest.raises(TypeError, match="scores must be a floating-point torch.Tensor"):
        extract_xfeat_features(SyntheticExtractor([malformed]), [Image.new("RGB", (64, 64))])

    class FailingExtractor:
        def detectAndCompute(self, _tensor):
            raise RuntimeError("injected producer failure")

    with pytest.raises(RuntimeError, match="injected producer failure"):
        extract_xfeat_features(FailingExtractor(), [Image.new("RGB", (64, 64))])


def test_mnn_is_mutual_and_permutation_and_swap_preserve_coordinate_pairs():
    left = np.zeros((3, 64), dtype=np.float32)
    right = np.zeros((3, 64), dtype=np.float32)
    left[:3, :2] = [[1, 0], [0.99, 0.1], [0, 1]]
    right[:3, :2] = [[1, 0], [0, 1], [-1, 0]]
    left[:3, :2] /= np.linalg.norm(left[:3, :2], axis=1, keepdims=True)
    right[:3, :2] /= np.linalg.norm(right[:3, :2], axis=1, keepdims=True)
    left_points = np.array([[5, 6], [11, 12], [17, 18]], dtype=np.float32)
    right_points = np.array([[25, 26], [31, 32], [37, 38]], dtype=np.float32)
    extractor, records = _records(
        left, right, left_points=left_points, right_points=right_points,
    )

    result = match_xfeat_features(extractor, *records)

    assert result["status"] == "MATCHED"
    assert result["pair_indices"].tolist() == [[0, 0], [2, 1]]
    assert np.allclose(result["upstream_cosine_scores"], [1, 1])
    assert result["left_keypoints"].tolist() == [[5, 6], [17, 18]]
    assert result["right_keypoints"].tolist() == [[25, 26], [31, 32]]
    assert result["left_native_size"] == [64, 48]
    assert result["right_native_size"] == [48, 64]
    reversed_result = match_xfeat_features(extractor, records[1], records[0])
    assert set(map(tuple, reversed_result["left_keypoints"].tolist())) == {
        tuple(point) for point in result["right_keypoints"].tolist()
    }
    assert set(map(tuple, reversed_result["right_keypoints"].tolist())) == {
        tuple(point) for point in result["left_keypoints"].tolist()
    }

    permutation = [2, 0, 1]
    permuted_extractor, permuted = _records(
        left, right[permutation], left_points=left_points,
        right_points=right_points[permutation],
    )
    permuted_result = match_xfeat_features(permuted_extractor, *permuted)
    assert set(zip(map(tuple, permuted_result["left_keypoints"].tolist()),
                   map(tuple, permuted_result["right_keypoints"].tolist()))) == set(zip(
                       map(tuple, result["left_keypoints"].tolist()),
                       map(tuple, result["right_keypoints"].tolist()),
                   ))


def test_empty_features_skip_match_and_exact_threshold_is_strict():
    empty = np.empty((0, 64), dtype=np.float32)
    populated = np.eye(1, 64, dtype=np.float32)
    for left, right in ((empty, populated), (populated, empty), (empty, empty)):
        extractor, records = _records(left, right)
        result = match_xfeat_features(extractor, *records)
        assert result["status"] == "NO_KEYPOINTS"
        assert result["pair_indices"].shape == (0, 2)
        assert extractor.match_calls == 0

    extractor, records = _records(populated, populated)
    result = match_xfeat_features(extractor, *records, min_cossim=1.0)
    assert result["status"] == "NO_MATCHES"
    assert result["upstream_cosine_scores"].shape == (0,)
    assert extractor.match_calls == 1


@pytest.mark.parametrize(
    ("cutoff", "exception"),
    [(np.nan, ValueError), (-1.01, ValueError), (1.01, ValueError), (True, TypeError)],
)
def test_invalid_match_cutoff_is_rejected_before_empty_result(cutoff, exception):
    empty = np.empty((0, 64), dtype=np.float32)
    right = np.eye(1, 64, dtype=np.float32)
    extractor, records = _records(empty, right)

    with pytest.raises(exception, match="min_cossim"):
        match_xfeat_features(extractor, *records, min_cossim=cutoff)
    assert extractor.match_calls == 0


def test_nonpositive_cutoff_disables_upstream_filter_and_reports_descriptor_dot():
    left = np.zeros((1, 64), dtype=np.float32)
    right = np.zeros((1, 64), dtype=np.float32)
    left[0, 0] = 1
    right[0, 0] = -1
    extractor, records = _records(left, right)

    filtered = match_xfeat_features(extractor, *records, min_cossim=0.82)
    unfiltered = match_xfeat_features(extractor, *records, min_cossim=0)

    assert filtered["status"] == "NO_MATCHES"
    assert unfiltered["status"] == "MATCHED"
    assert unfiltered["upstream_cosine_scores"].tolist() == [-1]

    left[0, 0] = 2
    right[0, 0] = 1
    extractor, records = _records(left, right)
    result = match_xfeat_features(extractor, *records, min_cossim=0.82)
    assert result["upstream_cosine_scores"].tolist() == [2]


@pytest.mark.parametrize(
    ("settings", "exception"),
    [
        ({"top_k": 0}, ValueError),
        ({"top_k": -1}, ValueError),
        ({"top_k": True}, TypeError),
        ({"top_k": 1.5}, TypeError),
        ({"detection_threshold": np.nan}, ValueError),
        ({"detection_threshold": -0.1}, ValueError),
        ({"detection_threshold": 1.1}, ValueError),
        ({"detection_threshold": True}, TypeError),
    ],
)
def test_load_rejects_invalid_settings_before_checkpoint_access(settings, exception):
    with pytest.raises(exception):
        load_xfeat(Path("missing-local-checkpoint.pt"), **settings)


def test_missing_checkpoint_is_rejected_before_constructor_and_local_file_is_passed_through(
    tmp_path, monkeypatch,
):
    from pferi._vendor.xfeat import xfeat as vendor_xfeat

    calls = []
    sentinel = object()

    def constructor(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(vendor_xfeat, "XFeat", constructor)
    with pytest.raises(FileNotFoundError, match="not a local file"):
        load_xfeat(tmp_path / "missing.pt")
    assert calls == []

    checkpoint = tmp_path / "local.pt"
    checkpoint.write_bytes(b"synthetic checkpoint placeholder")
    assert load_xfeat(checkpoint, top_k=17, detection_threshold=0.13) is sentinel
    assert calls == [{
        "weights": str(checkpoint), "top_k": 17, "detection_threshold": 0.13,
    }]


def test_import_does_not_import_torch_or_vendor_model():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import sys; import pferi.local_matching; "
        "assert 'torch' not in sys.modules; "
        "assert 'pferi._vendor.xfeat.xfeat' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=environment,
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def _brute_force_smnn(left, right, threshold):
    distances = np.linalg.norm(
        left.astype(np.float64)[:, None, :] - right.astype(np.float64)[None, :, :],
        axis=2,
    )

    def nearest_ratios(matrix):
        result = {}
        for row_index, row in enumerate(matrix):
            nearest = np.argsort(row, kind="stable")[:2]
            ratio = row[nearest[0]] / row[nearest[1]]
            if ratio <= threshold:
                result[row_index] = (int(nearest[0]), ratio)
        return result

    forward = nearest_ratios(distances)
    reverse = nearest_ratios(distances.T)
    return [
        (left_index, right_index, max(left_ratio, reverse[right_index][1]))
        for left_index, (right_index, left_ratio) in forward.items()
        if right_index in reverse and reverse[right_index][0] == left_index
    ]


def test_smnn_matches_brute_force_and_maps_swapped_and_permuted_native_coordinates():
    left = np.zeros((3, 64), dtype=np.float32)
    right = np.zeros((3, 64), dtype=np.float32)
    left[:, 0] = [0, 10, 30]
    right[:, 0] = [1, 18, 50]
    left_points = np.array([[2, 3], [10, 11], [30, 31]], dtype=np.float32)
    right_points = np.array([[20, 41], [30, 51], [40, 61]], dtype=np.float32)
    _, records = _records(left, right, left_points=left_points, right_points=right_points)

    result = match_smnn_xfeat_features(*records)
    expected = _brute_force_smnn(left, right, 0.95)

    assert result["method_version"] == "pferi.xfeat_smnn_ratio.1"
    assert result["coordinate_frame"] == "DELIVERED_CROP_XY"
    assert result["status"] == "MATCHED"
    assert result["left_native_size"] == [64, 48]
    assert result["right_native_size"] == [48, 64]
    assert result["pair_indices"].tolist() == [[i, j] for i, j, _ in expected] == [[0, 0], [1, 1]]
    assert np.allclose(result["distance_ratios"], [ratio for _, _, ratio in expected])
    assert result["left_keypoints"].tolist() == [[2, 3], [10, 11]]
    assert result["right_keypoints"].tolist() == [[20, 41], [30, 51]]
    assert "upstream_cosine_scores" not in result

    swapped = match_smnn_xfeat_features(records[1], records[0])
    assert set(zip(map(tuple, swapped["left_keypoints"]), map(tuple, swapped["right_keypoints"]))) == {
        (tuple(right_points[j]), tuple(left_points[i])) for i, j, _ in expected
    }
    assert np.allclose(swapped["distance_ratios"], result["distance_ratios"])

    permutation = [2, 0, 1]
    _, permuted = _records(
        left, right[permutation], left_points=left_points,
        right_points=right_points[permutation],
    )
    permuted_result = match_smnn_xfeat_features(*permuted)
    assert set(zip(map(tuple, permuted_result["left_keypoints"]),
                   map(tuple, permuted_result["right_keypoints"]))) == set(zip(
                       map(tuple, result["left_keypoints"]),
                       map(tuple, result["right_keypoints"]),
                   ))


def test_smnn_cutoff_is_inclusive_and_zero_over_zero_ratios_are_rejected():
    left = np.zeros((2, 64), dtype=np.float32)
    right = np.zeros((2, 64), dtype=np.float32)
    left[:, 0] = [0, 10]
    right[:, 0] = [1, 2]
    _, records = _records(left, right)

    boundary = match_smnn_xfeat_features(*records, ratio_threshold=0.5)
    below_cutoff = float(np.nextafter(np.float32(0.5), np.float32(0.0)))
    below = match_smnn_xfeat_features(*records, ratio_threshold=below_cutoff)
    assert boundary["status"] == "MATCHED"
    assert boundary["pair_indices"].tolist() == [[0, 0]]
    assert boundary["distance_ratios"].tolist() == [0.5]
    assert below["status"] == "NO_MATCHES"
    assert below["pair_indices"].shape == (0, 2)

    duplicate_right = np.zeros((2, 64), dtype=np.float32)
    duplicate_left = np.zeros((2, 64), dtype=np.float32)
    duplicate_left[1, 0] = 1
    _, duplicate_records = _records(duplicate_left, duplicate_right)
    duplicate_result = match_smnn_xfeat_features(*duplicate_records)
    assert duplicate_result["status"] == "NO_MATCHES"
    assert duplicate_result["distance_ratios"].shape == (0,)


def test_smnn_nonzero_ties_fail_below_one_and_pass_at_one():
    left = np.zeros((2, 64), dtype=np.float32)
    right = np.zeros((2, 64), dtype=np.float32)
    left[:, 0] = [0, 10]
    right[:, 0] = [-1, 1]
    _, records = _records(left, right)

    rejected = match_smnn_xfeat_features(*records, ratio_threshold=0.99)
    accepted = match_smnn_xfeat_features(*records, ratio_threshold=1.0)
    assert rejected["status"] == "NO_MATCHES"
    assert accepted["status"] == "MATCHED"
    assert accepted["pair_indices"].shape == (1, 2)
    assert accepted["pair_indices"][0, 0] == 0
    assert accepted["pair_indices"][0, 1] in (0, 1)
    assert accepted["distance_ratios"].tolist() == [1.0]


def test_smnn_empty_and_one_candidate_sides_report_insufficient_neighbors():
    empty = np.empty((0, 64), dtype=np.float32)
    one = np.eye(1, 64, dtype=np.float32)
    populated = np.eye(2, 64, dtype=np.float32)
    for left, right in ((empty, populated), (one, populated), (populated, one), (empty, empty)):
        _, records = _records(left, right)
        result = match_smnn_xfeat_features(*records)
        assert result["status"] == "INSUFFICIENT_NEIGHBORS"
        assert result["pair_indices"].shape == (0, 2)
        assert result["left_keypoints"].shape == (0, 2)
        assert result["right_keypoints"].shape == (0, 2)
        assert result["distance_ratios"].shape == (0,)


@pytest.mark.parametrize(
    ("cutoff", "exception"),
    [
        (np.nan, ValueError),
        (np.inf, ValueError),
        (-0.01, ValueError),
        (1.01, ValueError),
        (True, TypeError),
    ],
)
def test_smnn_invalid_cutoff_is_rejected_before_empty_result(cutoff, exception):
    empty = np.empty((0, 64), dtype=np.float32)
    _, records = _records(empty, empty)

    with pytest.raises(exception, match="ratio_threshold"):
        match_smnn_xfeat_features(*records, ratio_threshold=cutoff)


