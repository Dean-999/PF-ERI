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


def test_native_region_rgb_uses_fractional_edges_in_the_offset_native_crop():
    y, x = np.mgrid[:11, :17]
    source = np.stack((x, y, (13 * x + 7 * y) % 256), axis=2).astype(np.uint8)
    support = np.zeros((11, 17), dtype=bool)
    support[3, 4] = support[8, 12] = True
    body_bbox, body_crop = matcher.native_mask_rectangle_rgb(
        Image.fromarray(source, mode="RGB"), support,
    )

    assert body_bbox == [4, 3, 13, 9]
    assert body_crop.size == (9, 6)
    bbox, region_crop = matcher.native_region_rgb(body_crop, [0.3, 0.2, 0.61, 0.77])
    assert bbox == [2, 1, 6, 5]
    assert region_crop.mode == "RGB"
    assert np.array_equal(np.asarray(region_crop), source[4:8, 6:10])

    full_bbox, full_crop = matcher.native_region_rgb(body_crop, [0, 0, 1, 1])
    assert full_bbox == [0, 0, 9, 6]
    assert np.array_equal(np.asarray(full_crop), source[3:9, 4:13])


def test_native_region_rgb_preserves_tiny_native_texture_before_global_resize():
    texture = (np.indices((32, 32)).sum(axis=0) % 2 * 255).astype(np.uint8)
    pixels = np.full((880, 880), 128, dtype=np.uint8)
    pixels[300:332, 300:332] = texture
    native = Image.fromarray(np.repeat(pixels[..., None], 3, axis=2), mode="RGB")
    region = [300 / 880, 300 / 880, 332 / 880, 332 / 880]

    native_bbox, native_detail = matcher.native_region_rgb(native, region)
    # PIL's bilinear resize is a software surrogate, not a torchvision parity check.
    resized = native.resize((440, 440), resample=Image.Resampling.BILINEAR)
    resized_bbox, resized_detail = matcher.native_region_rgb(resized, region)

    assert native_bbox == [300, 300, 332, 332]
    assert resized_bbox == [150, 150, 166, 166]
    assert set(np.unique(np.asarray(native_detail))) == {0, 255}
    assert np.asarray(resized_detail).std() < 1


@pytest.mark.parametrize("crop", [Image.new("L", (4, 4)), np.zeros((4, 4, 3), dtype=np.uint8)])
def test_native_region_rgb_rejects_non_rgb_pil_inputs(crop):
    with pytest.raises(ValueError, match="PIL RGB"):
        matcher.native_region_rgb(crop, [0, 0, 1, 1])


@pytest.mark.parametrize(
    "region",
    [
        (0, 0, 1, 1), [], [0, 0, 1], [False, 0, 1, 1],
        [0, 0, 1, float("nan")], [0, 0, float("inf"), 1],
        [-0.1, 0, 1, 1], [0, 0, 1, 1.1], [0.5, 0, 0.5, 1],
    ],
)
def test_native_region_rgb_rejects_invalid_normalized_regions(region):
    with pytest.raises(ValueError):
        matcher.native_region_rgb(Image.new("RGB", (4, 3)), region)


def test_extract_miewid_feature_tensors_supports_trainable_heads_without_encoder_grads():
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")

    seen = []

    class Processor:
        def __call__(self, image):
            pixels = np.asarray(image).copy()
            seen.append(pixels)
            return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(3, 2152)
            self.batch_norm = torch.nn.BatchNorm1d(2152)
            self.dropout = torch.nn.Dropout(0.9)
            self.input_device_dtype = None

        def forward(self, batch):
            self.input_device_dtype = (batch.device, batch.dtype)
            return self.dropout(self.batch_norm(self.projection(batch.flatten(1))))

    images = [
        Image.fromarray(np.array([[[50, 100, 150]]], dtype=np.uint8), mode="RGB"),
        Image.fromarray(np.array([[[60, 110, 170]]], dtype=np.uint8), mode="RGB"),
    ]
    processor = Processor()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Encoder().to(device=device, dtype=torch.float64).train()
    with torch.no_grad():
        model.projection.weight.fill_(0.1)
        model.projection.bias.zero_()
    running_mean = model.batch_norm.running_mean.clone()
    running_var = model.batch_norm.running_var.clone()
    batches_tracked = model.batch_norm.num_batches_tracked.clone()

    with torch.inference_mode():
        features = matcher.extract_miewid_feature_tensors((processor, model), images)

    assert features.shape == (2, 2152)
    assert features.dtype == torch.float64
    assert features.device == device
    assert not features.requires_grad and not torch.is_inference(features)
    assert model.input_device_dtype == (device, torch.float64)
    assert not model.training and not model.dropout.training and not model.batch_norm.training
    assert torch.equal(model.batch_norm.running_mean, running_mean)
    assert torch.equal(model.batch_norm.running_var, running_var)
    assert torch.equal(model.batch_norm.num_batches_tracked, batches_tracked)
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert [pixels.tolist() for pixels in seen] == [np.asarray(image).tolist() for image in images]

    head = torch.nn.Linear(2152, 1, device=device, dtype=features.dtype)
    with torch.no_grad():
        head.weight.fill_(1)
    head(features).square().sum().backward()
    assert head.weight.grad is not None and torch.count_nonzero(head.weight.grad).item() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_extract_miewid_feature_tensors_rejects_empty_images_and_invalid_outputs():
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")

    class Model(torch.nn.Module):
        def __init__(self, output):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.output = output

        def forward(self, _batch):
            return self.output

    processor = lambda _image: torch.zeros(3)
    images = [Image.new("RGB", (1, 1)), Image.new("RGB", (1, 1))]
    valid = torch.ones((2, 2152))

    with pytest.raises(ValueError, match="at least one image"):
        matcher.extract_miewid_feature_tensors((processor, Model(valid)), [])

    for output, message in (
        (np.ones((2, 2152), dtype=np.float32), "torch Tensor"),
        (torch.ones((1, 2152)), "exactly 2x2152"),
        (torch.ones((2, 2151)), "exactly 2x2152"),
        (torch.ones((2, 2152), dtype=torch.int64), "floating point"),
        (torch.full((2, 2152), float("nan")), "finite"),
    ):
        with pytest.raises(ValueError, match=message):
            matcher.extract_miewid_feature_tensors((processor, Model(output)), images)


def test_extract_miewid_feature_tensors_propagates_processor_and_model_failures():
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")

    class Model(torch.nn.Module):
        def __init__(self, fail=False):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.fail = fail

        def forward(self, batch):
            if self.fail:
                raise RuntimeError("model failure")
            return batch.new_ones((len(batch), 2152))

    image = Image.new("RGB", (1, 1))

    def failing_processor(_image):
        raise RuntimeError("processor failure")

    with pytest.raises(RuntimeError, match="processor failure"):
        matcher.extract_miewid_feature_tensors((failing_processor, Model()), [image])
    with pytest.raises(RuntimeError, match="model failure"):
        matcher.extract_miewid_feature_tensors((lambda _image: torch.zeros(3), Model(fail=True)), [image])


def test_legacy_miewid_feature_api_remains_numpy_inference_output():
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, batch):
            assert torch.is_inference_mode_enabled()
            return batch.new_ones((len(batch), 2152))

    features = matcher.extract_miewid_features(
        (lambda _image: torch.zeros(3), Model()), [Image.new("RGB", (1, 1))],
    )
    assert isinstance(features, np.ndarray)
    assert features.shape == (1, 2152) and features.dtype == np.float32


def test_miewid_processor_preserves_native_roi_texture_before_global_resize():
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for tensor checks")
    try:
        __import__("torchvision")
    except ModuleNotFoundError as error:
        if error.name != "torchvision":
            raise
        pytest.skip(f"optional torchvision is not installed: {error}")

    pixels = np.full((880, 880, 3), 128, dtype=np.uint8)
    checkerboard = (np.indices((32, 32)).sum(axis=0) % 2 * 255).astype(np.uint8)
    pixels[300:332, 300:332] = checkerboard[..., None]
    native = Image.fromarray(pixels, mode="RGB")
    region = [300 / 880, 300 / 880, 332 / 880, 332 / 880]
    _, native_roi = matcher.native_region_rgb(native, region)
    global_resized = native.resize((440, 440), resample=Image.Resampling.BILINEAR)
    _, global_roi = matcher.native_region_rgb(global_resized, region)

    processor = matcher.miewid_processor()
    processed_roi = processor(native_roi)
    resized_pixels = np.asarray(
        native_roi.resize((440, 440), resample=Image.Resampling.BILINEAR),
    ).copy()
    expected = torch.from_numpy(resized_pixels).permute(2, 0, 1).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    expected = (expected - mean) / std
    globally_resized_features = processor(global_roi)

    assert np.array_equal(np.asarray(native_roi), np.repeat(checkerboard[..., None], 3, axis=2))
    assert processed_roi.shape == (3, 440, 440)
    torch.testing.assert_close(processed_roi, expected, rtol=0, atol=0)
    assert processed_roi.std(dim=(1, 2)).mean() > globally_resized_features.std(dim=(1, 2)).mean()


def test_native_region_grid_partitions_non_square_crop_and_conserves_region_area():
    grid = matcher.native_region_grid(Image.new("RGB", (7, 5)), [0.3, 0.2, 0.8, 0.9], (2, 3))

    assert grid["method_version"] == "pferi.native_region_grid.1"
    assert grid["native_size"] == [7, 5]
    assert grid["region_bbox_xyxy_exclusive"] == [2, 1, 6, 5]
    assert grid["grid_shape"] == [2, 3]
    assert grid["cell_bounds_xyxy_exclusive"].dtype == np.int64
    assert grid["cell_bounds_xyxy_exclusive"].tolist() == [
        [0, 0, 2, 2], [2, 0, 4, 2], [4, 0, 7, 2],
        [0, 2, 2, 5], [2, 2, 4, 5], [4, 2, 7, 5],
    ]
    assert grid["cell_pixel_counts"].dtype == np.int64
    assert grid["cell_pixel_counts"].tolist() == [4, 4, 6, 6, 6, 9]
    assert grid["region_pixel_counts"].dtype == np.int64
    assert grid["region_pixel_counts"].tolist() == [0, 2, 2, 0, 6, 6]
    assert grid["capacity"].dtype == np.float64
    assert grid["capacity"].tolist() == pytest.approx([4 / 35, 4 / 35, 6 / 35, 6 / 35, 6 / 35, 9 / 35])
    assert grid["region_fraction"].dtype == np.float64
    assert grid["region_fraction"].tolist() == pytest.approx([0, 0.5, 1 / 3, 0, 1, 2 / 3])
    assert np.dot(grid["capacity"], grid["region_fraction"]) == pytest.approx(16 / 35)

    coverage = np.zeros((5, 7), dtype=np.uint8)
    for x0, y0, x1, y1 in grid["cell_bounds_xyxy_exclusive"]:
        assert not coverage[y0:y1, x0:x1].any()
        coverage[y0:y1, x0:x1] += 1
    assert np.all(coverage == 1)


def test_native_region_grid_full_roi_and_numpy_integer_shape():
    grid = matcher.native_region_grid(
        Image.new("RGB", (7, 5)), [0, 0, 1, 1], [np.int64(2), np.int32(3)],
    )

    assert np.all(grid["region_pixel_counts"] == grid["cell_pixel_counts"])
    assert np.all(grid["region_fraction"] == 1)
    assert grid["capacity"].sum() == pytest.approx(1)
    assert grid["cell_pixel_counts"].sum() == 35


def test_native_region_grid_fractional_edges_and_last_native_pixel():
    crop = Image.new("RGB", (7, 5))

    fractional = matcher.native_region_grid(crop, [0.31, 0.2, 0.71, 0.8], (2, 3))
    assert fractional["region_bbox_xyxy_exclusive"] == [2, 1, 5, 4]
    assert fractional["region_pixel_counts"].sum() == 9

    last_pixel = matcher.native_region_grid(crop, [6 / 7, 4 / 5, 1, 1], (2, 3))
    assert last_pixel["region_bbox_xyxy_exclusive"] == [6, 4, 7, 5]
    assert last_pixel["region_pixel_counts"].tolist() == [0, 0, 0, 0, 0, 1]


def test_dinov2_correspondence_input_matches_resize_normalization_and_preserves_delivered_image():
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for tensor checks")
    pixels = np.arange(5 * 3 * 3, dtype=np.uint8).reshape(3, 5, 3)
    crop = Image.fromarray(pixels, mode="RGB")
    exif = crop.getexif()
    exif[274] = 6
    crop.info["exif"] = exif.tobytes()
    original_pixels = np.asarray(crop).copy()
    original_exif = crop.info["exif"]

    prepared = matcher.dinov2_correspondence_input(crop)
    expected = np.asarray(
        crop.resize((448, 448), resample=Image.Resampling.BILINEAR), dtype=np.float32,
    ) / np.float32(255.0)
    expected = (expected - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)) / np.asarray(
        [0.229, 0.224, 0.225], dtype=np.float32,
    )

    assert prepared["pixel_values"].shape == (3, 448, 448)
    assert prepared["pixel_values"].dtype == torch.float32
    torch.testing.assert_close(
        prepared["pixel_values"], torch.from_numpy(expected.transpose(2, 0, 1).copy()),
        rtol=0, atol=0,
    )
    assert prepared["native_size"] == [5, 3]
    assert crop.size == (5, 3)
    assert np.array_equal(np.asarray(crop), original_pixels)
    assert crop.info["exif"] == original_exif


def test_dinov2_correspondence_input_binds_nonsquare_patch_cells_in_row_major_order():
    pytest.importorskip("torch", reason="optional matcher runtime required for tensor checks")
    crop = Image.new("RGB", (5, 3))

    prepared = matcher.dinov2_correspondence_input(crop)
    bounds = prepared["token_bounds_xyxy_exclusive"]
    expected = np.asarray([
        [column * 5 / 32, row * 3 / 32,
         (column + 1) * 5 / 32, (row + 1) * 3 / 32]
        for row in range(32) for column in range(32)
    ], dtype=np.float64)

    assert prepared["processor_size"] == [448, 448]
    assert prepared["interpolation_method"] == "PIL.Image.Resampling.BILINEAR"
    assert prepared["token_grid_shape"] == [32, 32]
    assert prepared["scale_xy"] == [448 / 5, 448 / 3]
    assert prepared["orientation"] == "AS_DELIVERED_RGB"
    assert prepared["method_version"] == matcher.DINOV2_CORRESPONDENCE_METHOD_VERSION
    assert bounds.dtype == np.float64
    assert bounds.shape == (1024, 4)
    assert np.array_equal(bounds, expected)
    grid = bounds.reshape(32, 32, 4)
    assert np.array_equal(grid[:, :-1, 2], grid[:, 1:, 0])
    assert np.array_equal(grid[:-1, :, 3], grid[1:, :, 1])
    assert np.sum((bounds[:, 2] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 1])) == pytest.approx(15)


def test_extract_dinov2_patch_features_freezes_injected_backbone_and_returns_patch_tokens():
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")
    from types import SimpleNamespace

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="dinov2", hidden_size=384, patch_size=14, num_hidden_layers=12,
            )
            self.anchor = torch.nn.Parameter(torch.ones(()))
            self.received = None
            self.grad_enabled = None

        def forward(self, pixel_values):
            self.received = pixel_values
            self.grad_enabled = torch.is_grad_enabled()
            tokens = pixel_values.new_full((len(pixel_values), 1025, 384), 2)
            tokens[:, 0, :] = 1
            return SimpleNamespace(last_hidden_state=tokens + self.anchor)

    crops = [Image.new("RGB", (5, 3)), Image.new("RGB", (2, 7))]
    model = Backbone().double().train()
    with pytest.raises(ValueError, match="nonempty list"):
        matcher.extract_dinov2_patch_features(model, [])
    with pytest.raises(TypeError, match="torch module"):
        matcher.extract_dinov2_patch_features(None, crops)
    result = matcher.extract_dinov2_patch_features(model, crops)

    assert model.received.shape == (2, 3, 448, 448)
    assert model.received.dtype == torch.float32 and model.received.device.type == "cpu"
    assert model.grad_enabled is False
    assert not model.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
    features = result["patch_features"]
    assert isinstance(features, np.ndarray)
    assert features.shape == (2, 1024, 384) and features.dtype == np.float32
    assert np.isfinite(features).all() and np.all(features == 3)
    assert [binding["native_size"] for binding in result["input_bindings"]] == [[5, 3], [2, 7]]
    assert all("pixel_values" not in binding for binding in result["input_bindings"])


@pytest.mark.parametrize("crop", [Image.new("L", (4, 3)), np.zeros((3, 4, 3), dtype=np.uint8)])
def test_dinov2_correspondence_input_rejects_non_rgb_and_non_pil_inputs(crop):
    with pytest.raises(ValueError, match="nonempty PIL RGB"):
        matcher.dinov2_correspondence_input(crop)


@pytest.mark.parametrize(
    ("field", "value"),
    [("model_type", "dinov2_with_registers"), ("hidden_size", 768),
     ("patch_size", 16), ("num_hidden_layers", 11)],
)
def test_extract_dinov2_patch_features_rejects_mismatched_configs(field, value):
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")
    from types import SimpleNamespace

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config = {"model_type": "dinov2", "hidden_size": 384,
                      "patch_size": 14, "num_hidden_layers": 12}
            config[field] = value
            self.config = SimpleNamespace(**config)

        def forward(self, **_kwargs):
            raise AssertionError("invalid config must fail before inference")

    with pytest.raises(ValueError, match="config must match dinov2-small"):
        matcher.extract_dinov2_patch_features(Backbone(), [Image.new("RGB", (2, 2))])


@pytest.mark.parametrize(
    ("shape", "dtype", "device", "nonfinite", "message"),
    [((1, 384), None, "cpu", False, "Bx1025x384"),
     ((1, 1026, 384), None, "cpu", False, "Bx1025x384"),
     ((1, 1025, 383), None, "cpu", False, "Bx1025x384"),
     ((1, 1025, 384), "int64", "cpu", False, "float32"),
     ((1, 1025, 384), None, "cpu", True, "finite"),
     ((1, 1025, 384), None, "meta", False, "on CPU")],
)
def test_extract_dinov2_patch_features_rejects_wrong_token_shape_dtype_and_nonfinite(
    shape, dtype, device, nonfinite, message,
):
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")
    from types import SimpleNamespace

    class Backbone(torch.nn.Module):
        config = SimpleNamespace(
            model_type="dinov2", hidden_size=384, patch_size=14, num_hidden_layers=12,
        )

        def forward(self, pixel_values):
            output_dtype = getattr(torch, dtype) if dtype else torch.float32
            values = torch.ones(shape, dtype=output_dtype, device=device)
            if nonfinite:
                values[0, 2, 0] = float("nan")
            return SimpleNamespace(last_hidden_state=values)

    with pytest.raises(ValueError, match=message):
        matcher.extract_dinov2_patch_features(Backbone(), [Image.new("RGB", (2, 2))])


def test_load_dinov2_correspondence_backbone_uses_pinned_local_only_model(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")
    transformers = pytest.importorskip("transformers", reason="optional matcher runtime required for loader checks")

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

    model = Backbone().train()
    calls = []

    def fake_from_pretrained(_cls, *args, **kwargs):
        calls.append((args, kwargs))
        return model

    monkeypatch.setattr(
        transformers.AutoModel, "from_pretrained", classmethod(fake_from_pretrained),
    )
    cache_dir = tmp_path / "cache"
    loaded = matcher.load_dinov2_correspondence_backbone(cache_dir)

    assert calls == [((matcher.DINOV2_MODEL_ID,), {
        "revision": matcher.DINOV2_MODEL_REVISION,
        "cache_dir": str(cache_dir), "local_files_only": True, "use_safetensors": True,
    })]
    assert loaded is model and not loaded.training
    assert loaded.weight.device.type == "cpu" and loaded.weight.dtype == torch.float32
    assert not loaded.weight.requires_grad


def test_native_region_grid_matches_native_region_rgb_on_offset_body_crop_without_mutation():
    y, x = np.mgrid[:11, :17]
    source = np.stack((x, y, (13 * x + 7 * y) % 256), axis=2).astype(np.uint8)
    support = np.zeros((11, 17), dtype=bool)
    support[3, 4] = support[8, 12] = True
    body_bbox, body_crop = matcher.native_mask_rectangle_rgb(
        Image.fromarray(source, mode="RGB"), support,
    )
    original_crop, region = body_crop.copy(), [0.3, 0.2, 0.61, 0.77]
    expected_bbox, _ = matcher.native_region_rgb(body_crop, region)

    grid = matcher.native_region_grid(body_crop, region, (2, 3))

    assert grid["native_size"] == [9, 6]
    assert grid["region_bbox_xyxy_exclusive"] == expected_bbox == [2, 1, 6, 5]
    x0, y0, x1, y1 = grid["region_bbox_xyxy_exclusive"]
    assert [body_bbox[0] + x0, body_bbox[1] + y0,
            body_bbox[0] + x1, body_bbox[1] + y1] == [6, 4, 10, 8]
    assert np.array_equal(np.asarray(body_crop), np.asarray(original_crop))
    assert region == [0.3, 0.2, 0.61, 0.77]


@pytest.mark.parametrize(
    "crop", [Image.new("L", (4, 4)), np.zeros((4, 4, 3), dtype=np.uint8), Image.new("RGB", (0, 4))],
)
def test_native_region_grid_rejects_non_rgb_or_empty_inputs(crop):
    with pytest.raises(ValueError, match="PIL RGB"):
        matcher.native_region_grid(crop, [0, 0, 1, 1], (1, 1))


@pytest.mark.parametrize("region", [None, (0, 0, 1, 1), [0, 0, 0, 0.5]])
def test_native_region_grid_uses_native_region_validation(region):
    with pytest.raises(ValueError):
        matcher.native_region_grid(Image.new("RGB", (4, 3)), region, (1, 1))


@pytest.mark.parametrize(
    "grid_shape",
    [
        None, "2x3", [], [1], (1, 2, 3), False, (True, 2), (np.bool_(False), 1),
        (0, 1), (-1, 2), (6, 1), (1, 8), (1.0, 2),
    ],
)
def test_native_region_grid_rejects_invalid_grid_shapes(grid_shape):
    with pytest.raises(ValueError):
        matcher.native_region_grid(Image.new("RGB", (7, 5)), [0, 0, 1, 1], grid_shape)
