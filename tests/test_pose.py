import builtins
import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pferi import pose


def _model(names=None, *, bgr_to_rgb=True):
    names = pose.ANIMALPOSE_KEYPOINT_NAMES if names is None else names
    return SimpleNamespace(
        dataset_meta={"keypoint_id2name": dict(enumerate(names))},
        cfg={"model": {"data_preprocessor": {"bgr_to_rgb": bgr_to_rgb}}},
    )


def _sample(keypoints=None, scores=None, *, visible=None):
    if keypoints is None:
        keypoints = np.zeros((1, 20, 2), dtype=np.float32)
    if scores is None:
        scores = np.ones((1, 20), dtype=np.float32)
    return SimpleNamespace(pred_instances=SimpleNamespace(
        keypoints=keypoints,
        keypoint_scores=scores,
        keypoints_visible=visible,
    ))


def test_import_is_lazy(monkeypatch):
    original_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name == "mmpose" or name.startswith("mmpose."):
            raise AssertionError("importing the adapter must not import MMPose")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    assert importlib.reload(pose).__name__ == "pferi.pose"


def test_loader_checks_local_files_before_lazy_import(tmp_path, monkeypatch):
    config = tmp_path / "config.py"
    config.write_text("config", encoding="utf-8")
    original_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name == "mmpose" or name.startswith("mmpose."):
            raise AssertionError("invalid local paths must be rejected before MMPose import")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    with pytest.raises(FileNotFoundError, match="checkpoint is not a local file"):
        pose.load_animalpose(config, tmp_path / "missing.pth")


def test_loader_passes_explicit_files_and_device_without_cfg_options(tmp_path, monkeypatch):
    config = tmp_path / "config.py"
    checkpoint = tmp_path / "weights.pth"
    config.write_text("config", encoding="utf-8")
    checkpoint.write_bytes(b"synthetic checkpoint placeholder")
    calls = []
    model = _model()

    def init_model(config_arg, checkpoint_arg, **kwargs):
        calls.append((config_arg, checkpoint_arg, kwargs))
        return model

    mmpose = ModuleType("mmpose")
    mmpose.__path__ = []
    apis = ModuleType("mmpose.apis")
    apis.init_model = init_model
    monkeypatch.setitem(sys.modules, "mmpose", mmpose)
    monkeypatch.setitem(sys.modules, "mmpose.apis", apis)

    assert pose.load_animalpose(config, checkpoint, device="cpu") is model
    assert calls == [(str(config), str(checkpoint), {"device": "cpu"})]


def test_loader_rejects_non_animalpose20_metadata(tmp_path, monkeypatch):
    config = tmp_path / "config.py"
    checkpoint = tmp_path / "weights.pth"
    config.write_text("config", encoding="utf-8")
    checkpoint.write_bytes(b"synthetic checkpoint placeholder")
    wrong_order = list(pose.ANIMALPOSE_KEYPOINT_NAMES)
    wrong_order[0], wrong_order[1] = wrong_order[1], wrong_order[0]
    apis = ModuleType("mmpose.apis")
    apis.init_model = lambda *args, **kwargs: _model(wrong_order)
    mmpose = ModuleType("mmpose")
    mmpose.__path__ = []
    monkeypatch.setitem(sys.modules, "mmpose", mmpose)
    monkeypatch.setitem(sys.modules, "mmpose.apis", apis)

    with pytest.raises(ValueError, match="ordered AnimalPose20 taxonomy"):
        pose.load_animalpose(config, checkpoint)


def test_extract_converts_rgb_once_uses_full_xyxy_box_and_preserves_points():
    pixels = np.array(
        [[[11, 22, 33], [44, 55, 66], [77, 88, 99], [101, 102, 103], [4, 5, 6]],
         [[7, 8, 9], [10, 11, 12], [13, 14, 15], [16, 17, 18], [19, 20, 21]],
         [[22, 23, 24], [25, 26, 27], [28, 29, 30], [31, 32, 33], [34, 35, 36]]],
        dtype=np.uint8,
    )
    crop = Image.fromarray(pixels, mode="RGB")
    points = np.column_stack((np.arange(20) + 0.25, np.arange(20) + 0.5)).astype(np.float64)
    points[0] = [-0.25, 1.5]
    points[1] = [4.75, 2.75]
    raw_points = points[None, ...].copy()
    raw_scores = np.linspace(0.05, 0.95, 20, dtype=np.float32)[None, :]
    alias = np.full((1, 20), 0.99, dtype=np.float32)
    calls = []

    def inference(model, image_bgr, *, bboxes, bbox_format):
        calls.append((model, image_bgr, bboxes, bbox_format))
        return [_sample(raw_points, raw_scores, visible=alias)]

    records = pose.extract_animalpose_keypoints(_model(), [crop], inference=inference)
    assert len(calls) == 1
    _, image_bgr, bboxes, bbox_format = calls[0]
    assert image_bgr.dtype == np.uint8
    assert image_bgr.shape == (3, 5, 3)
    assert image_bgr.flags.c_contiguous and all(stride > 0 for stride in image_bgr.strides)
    np.testing.assert_array_equal(image_bgr[0, 0], [33, 22, 11])
    assert bboxes.dtype == np.float32
    np.testing.assert_array_equal(bboxes, [[0, 0, 5, 3]])
    assert bbox_format == "xyxy"

    record = records[0]
    assert record["method_version"] == pose.POSE_METHOD_VERSION
    assert record["coordinate_frame"] == "DELIVERED_CROP_XY"
    assert record["native_size"] == [5, 3]
    assert record["keypoint_names"] == list(pose.ANIMALPOSE_KEYPOINT_NAMES)
    assert record["keypoints"].dtype == np.float32
    assert record["keypoints"].shape == (20, 2)
    np.testing.assert_array_equal(record["keypoints"], raw_points[0].astype(np.float32))
    assert not np.shares_memory(record["keypoints"], raw_points)
    assert record["scores"].dtype == np.float32
    np.testing.assert_array_equal(record["scores"], raw_scores[0])
    assert not np.array_equal(record["scores"], alias[0])
    assert record["in_frame"].dtype == np.bool_
    np.testing.assert_array_equal(
        record["in_frame"],
        ((record["keypoints"][:, 0] >= 0) & (record["keypoints"][:, 0] < 5)
         & (record["keypoints"][:, 1] >= 0) & (record["keypoints"][:, 1] < 3)),
    )
    np.testing.assert_array_equal(record["keypoints"][0], [-0.25, 1.5])


@pytest.mark.parametrize(
    ("model", "match"),
    [
        (_model(tuple(reversed(pose.ANIMALPOSE_KEYPOINT_NAMES))), "ordered AnimalPose20 taxonomy"),
        (_model(pose.ANIMALPOSE_KEYPOINT_NAMES[:17]), "ordered AnimalPose20 taxonomy"),
        (_model(bgr_to_rgb=False), "bgr_to_rgb must be True"),
        (SimpleNamespace(dataset_meta={"keypoint_id2name": dict(enumerate(
            pose.ANIMALPOSE_KEYPOINT_NAMES))}), "must declare model.data_preprocessor.bgr_to_rgb"),
    ],
)
def test_model_contract_fails_before_inference(model, match):
    crop = Image.new("RGB", (5, 3))
    called = False

    def inference(*args, **kwargs):
        nonlocal called
        called = True
        return [_sample()]

    with pytest.raises(ValueError, match=match):
        pose.extract_animalpose_keypoints(model, [crop], inference=inference)
    assert not called


@pytest.mark.parametrize(
    ("keypoints", "scores", "error", "message"),
    [
        (np.zeros((1, 19, 2), dtype=np.float32), np.zeros((1, 20), dtype=np.float32),
         ValueError, "keypoints must have shape"),
        (np.zeros((1, 20, 2), dtype=np.float32), np.zeros((1, 19), dtype=np.float32),
         ValueError, "keypoint_scores must have shape"),
        (np.full((1, 20, 2), np.nan, dtype=np.float32), np.zeros((1, 20), dtype=np.float32),
         ValueError, "keypoints must be finite"),
        (np.zeros((1, 20, 2), dtype=np.float32), np.full((1, 20), np.inf, dtype=np.float32),
         ValueError, "keypoint_scores must be finite"),
        (np.zeros((1, 20, 2), dtype=object), np.zeros((1, 20), dtype=np.float32),
         TypeError, "keypoints must contain floating-point values"),
        (np.zeros((1, 20, 2), dtype=np.int32), np.zeros((1, 20), dtype=np.float32),
         TypeError, "keypoints must contain floating-point values"),
    ],
)
def test_malformed_model_outputs_remain_visible(keypoints, scores, error, message):
    crop = Image.new("RGB", (5, 3))
    with pytest.raises(error, match=message):
        pose.extract_animalpose_keypoints(
            _model(), [crop], inference=lambda *args, **kwargs: [_sample(keypoints, scores)],
        )


@pytest.mark.parametrize("samples", [[], [_sample(), _sample()]])
def test_wrong_sample_count_fails(samples):
    crop = Image.new("RGB", (5, 3))
    with pytest.raises(ValueError, match="exactly one sample"):
        pose.extract_animalpose_keypoints(
            _model(), [crop], inference=lambda *args, **kwargs: samples,
        )


@pytest.mark.parametrize(
    ("crops", "error", "message"),
    [
        ([], ValueError, "at least one crop"),
        ((), TypeError, "must be a list"),
        (["not an image"], TypeError, "must be PIL images"),
        ([Image.new("L", (5, 3))], ValueError, "nonempty RGB"),
    ],
)
def test_invalid_crops_fail_before_inference(crops, error, message):
    called = False

    def inference(*args, **kwargs):
        nonlocal called
        called = True
        return [_sample()]

    with pytest.raises(error, match=message):
        pose.extract_animalpose_keypoints(_model(), crops, inference=inference)
    assert not called


def test_injected_inference_exception_is_not_hidden():
    crop = Image.new("RGB", (5, 3))

    def inference(*args, **kwargs):
        raise RuntimeError("synthetic inference failure")

    with pytest.raises(RuntimeError, match="synthetic inference failure"):
        pose.extract_animalpose_keypoints(_model(), [crop], inference=inference)
