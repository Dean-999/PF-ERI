import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pferi.data.core import sha256_file
from pferi import matcher


ROOT = Path(__file__).resolve().parents[1]
INSPECTOR = ROOT / "scripts" / "inspect_matcher.py"


def _gray_crop(values):
    return Image.fromarray(np.repeat(values[..., None], 3, axis=2), mode="RGB")


def _config():
    return {
        "method_version": matcher.COMMON_MATCHER_COMPONENT_VERSION,
        "model": {
            "model_id": matcher.MIEWID_MODEL_ID,
            "revision": matcher.MIEWID_MODEL_REVISION,
            "embedding_dimension": 2152,
            "device": "cpu",
            "dtype": "float32",
            "processor_config": {
                "resize": [440, 440], "interpolation": "bilinear", "antialias": True,
                "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
            },
        },
        "source_mask_condition": "DATASET_ASSISTED_UNVALIDATED",
        "crop_method": "native_mask_bounding_rectangle_rgb",
        "normalization_dtype": "float64",
    }


def _sources(folder):
    folder.mkdir(parents=True, exist_ok=True)
    image_paths, mask_paths, images = [], [], []
    for role in ("a", "b"):
        pixels = np.zeros((5, 6, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(6, dtype=np.uint8)
        pixels[:, :, 1] = np.arange(5, dtype=np.uint8)[:, None]
        pixels[2, 2] = (91, 42, 211)  # Interior background remains visible in the rectangle.
        mask = np.zeros((5, 6), dtype=np.uint8)
        mask[1, 1] = 255
        mask[3, 4] = 255
        image_path, mask_path = folder / f"image_{role}.png", folder / f"mask_{role}.png"
        Image.fromarray(pixels, mode="RGB").save(image_path)
        Image.fromarray(mask, mode="L").save(mask_path)
        image_paths.append(image_path)
        mask_paths.append(mask_path)
        images.append(pixels)
    return image_paths, mask_paths, images


def _run(tmp_path, extract_features, *, output_name="run", image_paths=None, mask_paths=None):
    if image_paths is None:
        image_paths, mask_paths, _ = _sources(tmp_path / "sources")
    return matcher.run_common_matcher_pair(
        *image_paths, tmp_path / output_name, mask_a=mask_paths[0], mask_b=mask_paths[1],
        extract_features=extract_features, config=_config(), provenance={"test": "synthetic"},
    )


def _snapshot_tree(root):
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _inspect_cli(tmp_path, folder):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(INSPECTOR), str(folder)], cwd=tmp_path, env=environment,
        capture_output=True, text=True, check=False,
    )


def _inspect_with_guards(folder, monkeypatch):
    from pferi import io
    from pferi.data import core

    def forbidden(*_args, **_kwargs):
        raise AssertionError("matcher inspection invoked execution or persistence")

    for module, name in (
        (matcher, "load_miewid_model"),
        (matcher, "extract_miewid_features"),
        (matcher, "run_common_matcher_pair"),
        (io, "_atomic_write_json"),
        (core, "write_csv"),
    ):
        monkeypatch.setattr(module, name, forbidden)

    monkeypatch.setattr(sys, "argv", [str(INSPECTOR), str(folder)])
    runpy.run_path(str(INSPECTOR), run_name="inspect_matcher")["main"]()


@pytest.mark.parametrize("component_status", ["COMPLETED", "FAILED"])
def test_inspector_cli_success_is_read_only_and_uses_saved_features(
    tmp_path, monkeypatch, component_status,
):
    features = np.zeros((2, 2152), dtype=np.float32)
    features[:, 0] = 1
    if component_status == "FAILED":
        features[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            _run(tmp_path, lambda _crops: features)
    else:
        _run(tmp_path, lambda _crops: features)
    before = _snapshot_tree(tmp_path)

    completed = _inspect_cli(tmp_path, tmp_path / "run")
    assert completed.returncode == 0, completed.stderr
    assert f'"status": "{component_status}"' in completed.stdout
    assert '"identity_verification": "NOT_ASSESSED"' in completed.stdout
    assert '"scientific_status": "UNVALIDATED"' in completed.stdout
    assert _snapshot_tree(tmp_path) == before

    _inspect_with_guards(tmp_path / "run", monkeypatch)
    assert _snapshot_tree(tmp_path) == before


def test_inspector_cli_failure_is_read_only_and_uses_no_execution_or_writers(tmp_path, monkeypatch):
    features = np.zeros((2, 2152), dtype=np.float32)
    features[:, 0] = 1
    _run(tmp_path, lambda _crops: features)

    result_path = tmp_path / "run" / "result.json"
    result = json.loads(result_path.read_text())
    result["score"] = 0.5
    result_path.write_text(json.dumps(result))
    before_failure = _snapshot_tree(tmp_path)

    failed = _inspect_cli(tmp_path, tmp_path / "run")
    assert failed.returncode != 0
    assert "score changed" in failed.stderr
    assert _snapshot_tree(tmp_path) == before_failure

    with pytest.raises(ValueError, match="score changed"):
        _inspect_with_guards(tmp_path / "run", monkeypatch)
    assert _snapshot_tree(tmp_path) == before_failure


def test_runner_binds_exact_native_rgb_rectangles_and_loader_replays_score(tmp_path):
    image_paths, mask_paths, images = _sources(tmp_path / "sources")
    features = np.zeros((2, 2152), dtype=np.float32)
    features[:, 0] = 1
    seen = []

    def extract(crops):
        seen.extend(crops)
        return features

    result = _run(tmp_path, extract, image_paths=image_paths, mask_paths=mask_paths)
    assert result["status"] == "COMPLETED"
    assert result["score"] == 1.0
    assert result["identity_verification"] == "NOT_ASSESSED"
    assert len(seen) == 2
    for role, crop, image in zip(("a", "b"), seen, images):
        assert crop.mode == "RGB"
        assert crop.size == (4, 3)
        assert np.array_equal(np.asarray(crop), image[1:4, 1:5])
        assert tuple(crop.getpixel((1, 1))) == (91, 42, 211)
        assert (tmp_path / "run" / f"crop_{role}.png").is_file()

    input_record = json.loads((tmp_path / "run" / "input.json").read_text())
    assert input_record["inputs"]["a"]["bbox_xyxy_exclusive"] == [1, 1, 5, 4]
    assert input_record["inputs"]["a"]["source_image_sha256"] == sha256_file(image_paths[0])
    assert input_record["inputs"]["a"]["source_mask_sha256"] == sha256_file(mask_paths[0])
    assert np.load(tmp_path / "run" / "rawfeatures.npy", allow_pickle=False).dtype == np.float32
    assert np.load(tmp_path / "run" / "normalizedfeatures.npy", allow_pickle=False).dtype == np.float64
    loaded = matcher.load_common_matcher_pair(tmp_path / "run")
    assert loaded["score"] == result["score"]
    assert loaded["status"] == "COMPLETED"


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        (np.eye(1, 2152, dtype=np.float32)[0], 1.0),
        (-np.eye(1, 2152, dtype=np.float32)[0], -1.0),
        (np.eye(1, 2152, k=1, dtype=np.float32)[0], 0.0),
    ],
)
def test_normalization_uses_float64_and_unclamped_cosine(second, expected):
    raw = np.zeros((2, 2152), dtype=np.float32)
    raw[0, 0] = 1
    raw[1] = second
    normalized, score = matcher.normalize_common_matcher_features(raw)
    assert normalized.dtype == np.float64
    assert score == expected


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (np.ones((1, 2152), dtype=np.float32), "exactly 2x2152"),
        (np.ones((2, 2152), dtype=np.float64), "exactly 2x2152"),
        (np.full((2, 2152), np.nan, dtype=np.float32), "finite"),
        (np.zeros((2, 2152), dtype=np.float32), "nonzero norms"),
    ],
)
def test_invalid_features_persist_failure_and_rethrow(tmp_path, features, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, lambda _crops: features)
    result = json.loads((tmp_path / "run" / "result.json").read_text())
    assert result["status"] == "FAILED"
    assert result["failure_stage"] == "feature_validation"
    assert result["score"] is None
    assert matcher.load_common_matcher_pair(tmp_path / "run")["status"] == "FAILED"


def test_source_mutation_is_a_persisted_failure_and_existing_output_is_preserved(tmp_path):
    image_paths, mask_paths, _ = _sources(tmp_path / "sources")

    def mutate_source(_crops):
        Image.new("RGB", (6, 5), color="red").save(image_paths[0])
        features = np.zeros((2, 2152), dtype=np.float32)
        features[:, 0] = 1
        return features

    with pytest.raises(ValueError, match="changed during feature extraction"):
        _run(tmp_path, mutate_source, image_paths=image_paths, mask_paths=mask_paths)
    failed = matcher.load_common_matcher_pair(tmp_path / "run")
    assert failed["status"] == "FAILED"
    assert failed["failure_stage"] == "source_mutation_check"
    assert failed["score"] is None

    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("preserve")
    with pytest.raises(FileExistsError):
        _run(tmp_path, lambda _crops: None, output_name="existing")
    assert sentinel.read_text() == "preserve"


def test_masks_require_binary_grayscale_png_but_allow_full_foreground(tmp_path):
    image_paths, mask_paths, _ = _sources(tmp_path / "sources")
    raw = np.zeros((2, 2152), dtype=np.float32)
    raw[:, 0] = 1

    rgb_mask = np.zeros((5, 6, 3), dtype=np.uint8)
    rgb_mask[1, 1] = (255, 255, 255)
    Image.fromarray(rgb_mask, mode="RGB").save(mask_paths[0])
    called = []
    with pytest.raises(ValueError, match="grayscale PNG"):
        _run(tmp_path, lambda crops: called.append(crops), output_name="rgb_mask",
             image_paths=image_paths, mask_paths=mask_paths)
    assert not called
    assert matcher.load_common_matcher_pair(tmp_path / "rgb_mask")["status"] == "FAILED"

    gray_mask = np.zeros((5, 6), dtype=np.uint8)
    gray_mask[1, 1] = 7
    Image.fromarray(gray_mask, mode="L").save(mask_paths[0])
    with pytest.raises(ValueError, match="binary PNG/L"):
        _run(tmp_path, lambda crops: called.append(crops), output_name="gray_mask",
             image_paths=image_paths, mask_paths=mask_paths)
    assert not called

    Image.fromarray(np.full((5, 6), 255, dtype=np.uint8), mode="L").save(mask_paths[0])
    result = _run(tmp_path, lambda _crops: raw, output_name="full_mask",
                  image_paths=image_paths, mask_paths=mask_paths)
    assert result["status"] == "COMPLETED"
    assert result["source_bindings"]["a"]["bbox_xyxy_exclusive"] == [0, 0, 6, 5]
    assert matcher.load_common_matcher_pair(tmp_path / "full_mask")["status"] == "COMPLETED"


def test_loader_rejects_artifact_and_result_metadata_tampering(tmp_path):
    features = np.zeros((2, 2152), dtype=np.float32)
    features[:, 0] = 1
    _run(tmp_path, lambda _crops: features)

    result_path = tmp_path / "run" / "result.json"
    result = json.loads(result_path.read_text())
    result["score"] = 0.5
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="score changed"):
        matcher.load_common_matcher_pair(tmp_path / "run")

    result["score"] = 1.0
    result["source_bindings"]["a"]["bbox_xyxy_exclusive"] = [0, 0, 6, 5]
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="metadata differs"):
        matcher.load_common_matcher_pair(tmp_path / "run")

    result["source_bindings"]["a"]["bbox_xyxy_exclusive"] = [1, 1, 5, 4]
    result_path.write_text(json.dumps(result))
    crop_path = tmp_path / "run" / "crop_a.png"
    Image.new("RGB", (4, 3), color="black").save(crop_path)
    with pytest.raises(ValueError, match="artifact changed"):
        matcher.load_common_matcher_pair(tmp_path / "run")


def test_common_crop_quality_matches_independent_five_point_variance():
    rgb = np.array([
        [[31, 43, 57], [37, 48, 62], [43, 52, 66], [49, 57, 70]],
        [[34, 46, 59], [41, 51, 65], [47, 55, 69], [53, 60, 73]],
        [[38, 49, 63], [44, 54, 68], [51, 59, 72], [57, 64, 77]],
        [[42, 53, 67], [48, 58, 71], [55, 62, 76], [61, 68, 80]],
    ], dtype=np.uint8)
    crop = Image.fromarray(rgb, mode="RGB")

    measured = matcher.measure_common_crop_quality(crop)
    gray = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    laplacian = (gray[:-2, 1:-1] + gray[2:, 1:-1]
                 + gray[1:-1, :-2] + gray[1:-1, 2:]
                 - 4 * gray[1:-1, 1:-1])
    assert measured == {
        "method_version": "m3.quality.common_native_laplacian.1",
        "status": "MEASURED",
        "value": float(laplacian.var()),
        "reason": None,
        "crop_size": [4, 4],
        "contrast": float(gray.std()),
        "exposure_clipping": 0.0,
    }


@pytest.mark.parametrize(
    ("pixels", "reason"),
    [
        (np.full((4, 5), 12, dtype=np.uint8), "UNIFORM_INTENSITY"),
        (np.indices((4, 5)).sum(axis=0).astype(np.uint8) % 2 * 255,
         "COMPLETE_EXPOSURE_CLIPPING"),
        (np.arange(6, dtype=np.uint8).reshape(2, 3) + 30,
         "INSUFFICIENT_SPATIAL_SUPPORT"),
    ],
)
def test_common_crop_quality_preserves_unknown_reasons(pixels, reason):
    measured = matcher.measure_common_crop_quality(_gray_crop(pixels))
    assert measured["status"] == "UNKNOWN"
    assert measured["value"] is None
    assert measured["reason"] == reason


def test_dark_textured_native_crop_is_measured_when_content_bounds_are_unresolved():
    pixels = (np.arange(64, dtype=np.uint8).reshape(8, 8) % 17) + 1
    rgb = np.repeat(pixels[..., None], 3, axis=2)

    from pferi.stage1.measure import content_bounds

    assert content_bounds(rgb) is None
    measured = matcher.measure_common_crop_quality(Image.fromarray(rgb, mode="RGB"))
    assert measured["status"] == "MEASURED"
    assert measured["value"] is not None
    assert measured["contrast"] > 0
    assert measured["exposure_clipping"] == 0.0


def test_common_crop_laplacian_proxy_drops_after_fixed_lowpass_on_synthetic_texture():
    y, x = np.mgrid[:64, :64]
    texture = np.rint(110 + 32 * np.sin(x * 0.8) + 24 * np.sin(y * 0.7))
    kernel = np.array([1, 2, 1], dtype=np.float64)
    padded = np.pad(texture, 1, mode="edge")
    lowpass = sum(
        kernel[dy + 1] * kernel[dx + 1]
        * padded[dy + 1:dy + 65, dx + 1:dx + 65]
        for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    ) / 16

    sharp_quality = matcher.measure_common_crop_quality(
        _gray_crop(texture.astype(np.uint8)),
    )["value"]
    smooth_quality = matcher.measure_common_crop_quality(
        _gray_crop(np.rint(lowpass).astype(np.uint8)),
    )["value"]
    assert sharp_quality is not None and smooth_quality is not None
    assert sharp_quality > smooth_quality


def test_common_crop_laplacian_proxy_is_sensitive_to_synthetic_noise():
    y, x = np.mgrid[:48, :48]
    texture = np.rint(110 + 18 * np.sin(x / 6) + 14 * np.sin(y / 7))
    noise = np.random.default_rng(17).integers(-12, 13, size=texture.shape)

    clean_quality = matcher.measure_common_crop_quality(
        _gray_crop(texture.astype(np.uint8)),
    )["value"]
    noisy_quality = matcher.measure_common_crop_quality(
        _gray_crop((texture + noise).astype(np.uint8)),
    )["value"]
    assert clean_quality is not None and noisy_quality is not None
    assert noisy_quality > clean_quality


@pytest.mark.parametrize("crop", [Image.new("L", (4, 4)), np.zeros((4, 4, 3), dtype=np.uint8)])
def test_common_crop_quality_rejects_non_rgb_pil_inputs(crop):
    with pytest.raises(ValueError, match="PIL RGB"):
        matcher.measure_common_crop_quality(crop)


def test_single_laplacian_sample_and_partial_clipping_remain_computable():
    single = matcher.measure_common_crop_quality(
        _gray_crop(np.arange(9, dtype=np.uint8).reshape(3, 3) + 40))
    assert single["status"] == "MEASURED" and single["value"] == 0.0
    pixels = np.where(np.indices((4, 4)).sum(axis=0) % 2, 255, 30).astype(np.uint8)
    partial = matcher.measure_common_crop_quality(_gray_crop(pixels))
    assert partial["status"] == "MEASURED"
    assert partial["exposure_clipping"] == 0.5


@pytest.mark.parametrize('color', [(3, 90, 170), (100, 30, 210), (70, 70, 70)])
def test_spatially_constant_rgb_is_unknown_despite_floating_contrast_roundoff(color):
    crop = Image.new('RGB', (4, 3), color)
    measured = matcher.measure_common_crop_quality(crop)
    assert measured['status'] == 'UNKNOWN'
    assert measured['reason'] == 'UNIFORM_INTENSITY' and measured['value'] is None
