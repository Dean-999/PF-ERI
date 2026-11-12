"""Pinned MiewID features and common native pair-matcher contracts."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path


MIEWID_MODEL_ID = "conservationxlabs/miewid-msv3"
MIEWID_MODEL_REVISION = "4f1d7f2b521149e5fe34bb85f377248ce9971a7d"
DINOV2_MODEL_ID = "facebook/dinov2-small"
DINOV2_MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINOV2_CORRESPONDENCE_METHOD_VERSION = "pferi.dinov2_correspondence_input.1"
COMMON_MATCHER_COMPONENT_VERSION = "m3.common_matcher.component.1"
COMMON_CROP_QUALITY_VERSION = "m3.quality.common_native_laplacian.1"
_COMMON_MATCHER_FEATURE_DIMENSION = 2152
_COMMON_MATCHER_ASSETS = {
    "a": {"image": "image_a.png", "mask": "mask_a.png", "crop": "crop_a.png"},
    "b": {"image": "image_b.png", "mask": "mask_b.png", "crop": "crop_b.png"},
}


def dinov2_correspondence_input(crop):
    """Prepare one delivered native RGB crop and bind its native patch cells."""
    import numpy as np
    import torch
    from PIL import Image

    if not isinstance(crop, Image.Image) or crop.mode != "RGB" or not crop.width or not crop.height:
        raise ValueError("DINOv2 correspondence input expects a nonempty PIL RGB image")

    processor_size = 448
    grid_size = 32
    native_width, native_height = crop.size
    resized = crop.resize(
        (processor_size, processor_size), resample=Image.Resampling.BILINEAR,
    )
    pixels = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    pixels = (pixels - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)) / np.asarray(
        [0.229, 0.224, 0.225], dtype=np.float32,
    )
    chw = np.transpose(pixels, (2, 0, 1)).copy()
    bounds = np.asarray([
        [column * native_width / grid_size, row * native_height / grid_size,
         (column + 1) * native_width / grid_size, (row + 1) * native_height / grid_size]
        for row in range(grid_size) for column in range(grid_size)
    ], dtype=np.float64)
    return {
        "pixel_values": torch.from_numpy(chw),
        "native_size": [native_width, native_height],
        "processor_size": [processor_size, processor_size],
        "interpolation_method": "PIL.Image.Resampling.BILINEAR",
        "token_grid_shape": [grid_size, grid_size],
        "token_bounds_xyxy_exclusive": bounds,
        "scale_xy": [processor_size / native_width, processor_size / native_height],
        "orientation": "AS_DELIVERED_RGB",
        "method_version": DINOV2_CORRESPONDENCE_METHOD_VERSION,
    }


def load_dinov2_correspondence_backbone(cache_dir):
    """Load the pinned DINOv2 backbone from local Hugging Face cache files."""
    import torch
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        DINOV2_MODEL_ID, revision=DINOV2_MODEL_REVISION, cache_dir=str(cache_dir),
        local_files_only=True, use_safetensors=True,
    )
    backbone = backbone.to(device="cpu", dtype=torch.float32).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone


def extract_dinov2_patch_features(backbone, crops):
    """Extract the 1024 spatial DINOv2 patch tokens for delivered native crops."""
    import numpy as np
    import torch

    if not isinstance(crops, list) or not crops:
        raise ValueError("DINOv2 patch extraction requires a nonempty list of crops")
    if not isinstance(backbone, torch.nn.Module):
        raise TypeError("DINOv2 patch extraction requires a torch module")
    config = getattr(backbone, "config", None)
    if (getattr(config, "model_type", None) != "dinov2"
            or getattr(config, "hidden_size", None) != 384
            or getattr(config, "patch_size", None) != 14
            or getattr(config, "num_hidden_layers", None) != 12):
        raise ValueError("DINOv2 backbone config must match dinov2-small")

    inputs = [dinov2_correspondence_input(crop) for crop in crops]
    batch = torch.stack([item["pixel_values"] for item in inputs])
    backbone = backbone.to(device="cpu", dtype=torch.float32).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    with torch.no_grad():
        output = backbone(pixel_values=batch)
    features = getattr(output, "last_hidden_state", None)
    if not isinstance(features, torch.Tensor):
        raise ValueError("DINOv2 backbone must return last_hidden_state as a torch Tensor")
    if features.shape != (len(crops), 1025, 384):
        raise ValueError("DINOv2 last_hidden_state must have shape Bx1025x384")
    if features.dtype != torch.float32:
        raise ValueError("DINOv2 last_hidden_state must be float32")
    if features.device.type != "cpu":
        raise ValueError("DINOv2 last_hidden_state must be on CPU")
    if not torch.isfinite(features).all():
        raise ValueError("DINOv2 last_hidden_state must be finite")
    return {
        "patch_features": features.detach().numpy()[:, 1:, :].copy(),
        "input_bindings": [
            {key: value for key, value in item.items() if key != "pixel_values"}
            for item in inputs
        ],
    }


def miewid_model_config(cache_dir):
    """Describe the official pinned animal re-identification checkpoint."""
    from .data.core import sha256_file

    snapshot = (Path(cache_dir) / "models--conservationxlabs--miewid-msv3"
                / "snapshots" / MIEWID_MODEL_REVISION)
    return {
        "model_id": MIEWID_MODEL_ID, "revision": MIEWID_MODEL_REVISION,
        "embedding_dimension": 2152, "feature": "official_extract_feat_backbone_GeM_batchnorm",
        "device": "cpu", "dtype": "float32", "training_image_overlap": "UNKNOWN",
        "processor_config": {"resize": [440, 440], "interpolation": "bilinear",
            "antialias": True, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "initialization": "skip redundant ImageNet initialization; strict full checkpoint load",
        "model_artifacts": {name: {"path": str(snapshot / name), "sha256": sha256_file(snapshot / name)}
            for name in ("config.json", "README.md", "modeling_miewid.py", "configuration_miewid.py",
                         "heads.py", "model.safetensors")},
    }


def miewid_processor():
    """Build the pinned MiewID image resize, tensor, and normalization pipeline."""
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((440, 440)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_miewid_model(cache_dir):
    """Use audited official model code and strictly load all tensors offline."""
    from unittest.mock import patch

    import timm
    import torch
    from safetensors.torch import load_model
    from transformers import AutoConfig, AutoModel

    config = miewid_model_config(cache_dir)
    snapshot = Path(config["model_artifacts"]["config.json"]["path"]).parent
    torch.set_num_threads(4)
    official = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=True)
    create_model = timm.create_model

    def uninitialized_backbone(*args, **kwargs):
        # Official code hardcodes pretrained=True; every tensor is replaced below.
        kwargs["pretrained"] = False
        return create_model(*args, **kwargs)

    with patch.object(timm, "create_model", uninitialized_backbone):
        model = AutoModel.from_config(official, trust_remote_code=True)
    load_model(model, str(snapshot / "model.safetensors"), strict=True)
    model = model.to(device="cpu", dtype=torch.float32).eval()
    return miewid_processor(), model


def extract_miewid_features(models, images):
    import torch

    processor, model = models
    batch = torch.stack([processor(image) for image in images])
    with torch.inference_mode():
        return model(batch).cpu().numpy()


def extract_miewid_feature_tensors(models, images):
    """Extract detached MiewID embeddings for downstream trainable heads."""
    import torch

    processor, model = models
    parameter = next(model.parameters())
    model.eval()
    with torch.inference_mode(False), torch.no_grad():
        processed = [processor(image) for image in images]
        if not processed:
            raise ValueError("MiewID feature extraction requires at least one image")
        batch = torch.stack(processed).to(device=parameter.device, dtype=parameter.dtype)
        features = model(batch)
    if not isinstance(features, torch.Tensor):
        raise ValueError("MiewID features must be a torch Tensor")
    if features.shape != (len(processed), _COMMON_MATCHER_FEATURE_DIMENSION):
        raise ValueError(
            f"MiewID features must be exactly {len(processed)}x{_COMMON_MATCHER_FEATURE_DIMENSION}"
        )
    if not features.is_floating_point():
        raise ValueError("MiewID features must be floating point")
    if not torch.isfinite(features).all():
        raise ValueError("MiewID features must be finite")
    return features.detach()


def _laplacian_variance(gray):
    if min(gray.shape) < 3:
        return None
    center = gray[1:-1, 1:-1]
    values = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * center
    return float(values.var()) if values.size else None


def _region_metrics(rgb):
    import numpy as np

    gray = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    if gray.size == 0:
        return {"brightness": None, "contrast": None, "blur": None, "exposure_clipping": None}
    clipped = np.any((rgb.reshape(-1, 3) == 0) | (rgb.reshape(-1, 3) == 255), axis=1)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "blur": _laplacian_variance(gray),
        "exposure_clipping": float(clipped.mean()),
    }


def measure_common_crop_quality(crop):
    """Measure native RGB crop detail without making an identity claim."""
    import numpy as np
    from PIL import Image

    if not isinstance(crop, Image.Image) or crop.mode != "RGB":
        raise ValueError("common crop quality expects a PIL RGB image")
    rgb = np.asarray(crop)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("common crop quality expects an RGB uint8 image")

    metrics = _region_metrics(rgb)
    contrast = metrics["contrast"]
    exposure_clipping = metrics["exposure_clipping"]
    value = metrics["blur"]
    if contrast == 0 or np.all(rgb == rgb[0, 0]):
        status, value, reason = "UNKNOWN", None, "UNIFORM_INTENSITY"
    elif exposure_clipping == 1:
        status, value, reason = "UNKNOWN", None, "COMPLETE_EXPOSURE_CLIPPING"
    elif value is None:
        status, value, reason = "UNKNOWN", None, "INSUFFICIENT_SPATIAL_SUPPORT"
    else:
        status, value, reason = "MEASURED", float(value), None

    return {
        "method_version": COMMON_CROP_QUALITY_VERSION,
        "status": status,
        "value": value,
        "reason": reason,
        "crop_size": [crop.width, crop.height],
        "contrast": contrast,
        "exposure_clipping": exposure_clipping,
    }


def normalize_common_matcher_features(raw_features):
    """Return float64 L2-normalized features and their unclamped cosine score."""
    import numpy as np

    raw = np.asarray(raw_features)
    expected_shape = (2, _COMMON_MATCHER_FEATURE_DIMENSION)
    if raw.shape != expected_shape or raw.dtype != np.dtype("float32"):
        raise ValueError("common matcher features must be exactly 2x2152 float32")
    if not np.isfinite(raw).all():
        raise ValueError("common matcher features must be finite")
    values = raw.astype(np.float64)
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms == 0):
        raise ValueError("common matcher features must have nonzero norms")
    normalized = values / norms[:, None]
    score = float(np.dot(normalized[0], normalized[1]))
    return normalized, score


def _validate_common_matcher_config(config):
    if not isinstance(config, dict):
        raise ValueError("common matcher config must be a mapping")
    if (config.get("method_version") != COMMON_MATCHER_COMPONENT_VERSION
            or config.get("source_mask_condition") != "DATASET_ASSISTED_UNVALIDATED"
            or config.get("crop_method") != "native_mask_bounding_rectangle_rgb"
            or config.get("normalization_dtype") != "float64"):
        raise ValueError("common matcher config does not match the frozen component contract")
    model = config.get("model")
    expected_processor = {
        "resize": [440, 440], "interpolation": "bilinear", "antialias": True,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    }
    if (not isinstance(model, dict) or model.get("model_id") != MIEWID_MODEL_ID
            or model.get("revision") != MIEWID_MODEL_REVISION
            or model.get("embedding_dimension") != _COMMON_MATCHER_FEATURE_DIMENSION
            or model.get("device") != "cpu" or model.get("dtype") != "float32"
            or model.get("processor_config") != expected_processor):
        raise ValueError("common matcher config does not bind the pinned MiewID contract")


def native_mask_rectangle_rgb(image, support):
    """Crop validated native RGB pixels to a nonempty, same-size boolean mask."""
    import numpy as np

    ys, xs = np.nonzero(support)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return bbox, image.crop(tuple(bbox))


def _validate_region(value, where):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{where} must contain four normalized coordinates")
    for index, coord in enumerate(value):
        if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(coord):
            raise ValueError(f"{where}[{index}] must be a finite number")
    x0, y0, x1, y1 = value
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"{where} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")


def native_region_rgb(crop, region):
    """Crop a normalized region from a delivered native RGB crop without resizing."""
    from PIL import Image

    if not isinstance(crop, Image.Image) or crop.mode != "RGB" or not crop.width or not crop.height:
        raise ValueError("native region crop expects a nonempty PIL RGB image")
    _validate_region(region, "native region")
    x0, y0, x1, y1 = region
    bbox = [math.floor(x0 * crop.width), math.floor(y0 * crop.height),
            math.ceil(x1 * crop.width), math.ceil(y1 * crop.height)]
    return bbox, crop.crop(tuple(bbox))


def native_region_grid(crop, region, grid_shape):
    """Partition a native RGB crop into cells and count its normalized ROI pixels."""
    import numpy as np

    region_bbox, _ = native_region_rgb(crop, region)
    if not isinstance(grid_shape, (list, tuple)) or len(grid_shape) != 2:
        raise ValueError("native region grid shape must contain rows and columns")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
           for value in grid_shape):
        raise ValueError("native region grid dimensions must be integers")

    rows, columns = map(int, grid_shape)
    width, height = crop.size
    if rows <= 0 or columns <= 0 or rows > height or columns > width:
        raise ValueError("native region grid dimensions must fit nonempty crop cells")

    y_edges = [row * height // rows for row in range(rows + 1)]
    x_edges = [column * width // columns for column in range(columns + 1)]
    cell_bounds = np.array([
        [x_edges[column], y_edges[row], x_edges[column + 1], y_edges[row + 1]]
        for row in range(rows) for column in range(columns)
    ], dtype=np.int64)
    cell_pixel_counts = (
        (cell_bounds[:, 2] - cell_bounds[:, 0])
        * (cell_bounds[:, 3] - cell_bounds[:, 1])
    ).astype(np.int64)
    rx0, ry0, rx1, ry1 = region_bbox
    intersection_width = np.maximum(
        0, np.minimum(cell_bounds[:, 2], rx1) - np.maximum(cell_bounds[:, 0], rx0),
    )
    intersection_height = np.maximum(
        0, np.minimum(cell_bounds[:, 3], ry1) - np.maximum(cell_bounds[:, 1], ry0),
    )
    region_pixel_counts = (intersection_width * intersection_height).astype(np.int64)

    return {
        "method_version": "pferi.native_region_grid.1",
        "native_size": [width, height],
        "region_bbox_xyxy_exclusive": region_bbox,
        "grid_shape": [rows, columns],
        "cell_bounds_xyxy_exclusive": cell_bounds,
        "cell_pixel_counts": cell_pixel_counts,
        "region_pixel_counts": region_pixel_counts,
        "capacity": cell_pixel_counts.astype(np.float64) / (width * height),
        "region_fraction": region_pixel_counts.astype(np.float64) / cell_pixel_counts,
    }


def _common_matcher_input(image_path, mask_path, output_folder, role):
    import numpy as np
    from PIL import Image

    from .data.core import sha256_file

    image_path, mask_path = Path(image_path), Path(mask_path)
    image_hash, mask_hash = sha256_file(image_path), sha256_file(mask_path)
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")
        image.load()
    with Image.open(mask_path) as source_mask:
        if source_mask.format != "PNG" or source_mask.mode != "L":
            raise ValueError(f"common matcher mask {role} must be an 8-bit grayscale PNG")
        mask = source_mask.copy()
    if sha256_file(image_path) != image_hash or sha256_file(mask_path) != mask_hash:
        raise ValueError(f"common matcher source {role} changed while being decoded")
    if mask.size != image.size:
        raise ValueError(f"common matcher image and mask dimensions differ for source {role}")
    mask_values = np.asarray(mask)
    if not np.isin(mask_values, (0, 255)).all() or not np.any(mask_values != 0):
        raise ValueError(f"common matcher mask {role} must be nonempty binary PNG/L support")
    bbox, crop = native_mask_rectangle_rgb(image, mask_values != 0)
    names = _COMMON_MATCHER_ASSETS[role]
    for asset, pixels in ((names["image"], image), (names["mask"], mask),
                          (names["crop"], crop)):
        pixels.save(output_folder / asset, format="PNG")
    return {
        "source_image_sha256": image_hash,
        "source_mask_sha256": mask_hash,
        "image_asset": names["image"],
        "mask_asset": names["mask"],
        "crop_asset": names["crop"],
        "bbox_xyxy_exclusive": bbox,
        "native_size": [image.width, image.height],
    }, crop


def _common_matcher_artifact_hashes(output_folder):
    from .data.core import sha256_file

    return {
        path.name: sha256_file(path)
        for path in sorted(output_folder.iterdir())
        if path.is_file() and path.name not in {"result.json", "input.json"}
    }


def run_common_matcher_pair(image_a, image_b, output_folder, *, mask_a, mask_b,
                            extract_features, config, provenance):
    """Save and score one bound pair using only native RGB mask-rectangle crops."""
    import json
    from datetime import datetime, timezone

    from .data.core import sha256_file
    from .io import _atomic_write_json

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=False)
    result_path = output_folder / "result.json"
    result = {
        "schema_version": COMMON_MATCHER_COMPONENT_VERSION,
        "method_version": COMMON_MATCHER_COMPONENT_VERSION,
        "status": "RUNNING",
        "identity_verification": "NOT_ASSESSED",
        "scientific_status": "UNVALIDATED",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "score": None,
        "error": None,
        "artifacts_sha256": {},
    }
    _atomic_write_json(result, result_path)
    stage = "input_validation"
    try:
        _validate_common_matcher_config(config)
        if not isinstance(provenance, dict):
            raise ValueError("common matcher provenance must be a mapping")
        # Require JSON-safe, finite metadata before any model callback is invoked.
        json.dumps({"config": config, "provenance": provenance}, allow_nan=False)
        result["config"] = deepcopy(config)
        result["provenance"] = deepcopy(provenance)
        prepared = {}
        crops = []
        for role, image_path, mask_path in (
                ("a", image_a, mask_a), ("b", image_b, mask_b)):
            binding, crop = _common_matcher_input(
                image_path, mask_path, output_folder, role,
            )
            prepared[role] = binding
            crops.append(crop)
        input_artifacts = {
            name: sha256_file(output_folder / name)
            for group in _COMMON_MATCHER_ASSETS.values() for name in group.values()
        }
        input_record = {
            "schema_version": COMMON_MATCHER_COMPONENT_VERSION,
            "method_version": COMMON_MATCHER_COMPONENT_VERSION,
            "inputs": prepared,
            "artifacts_sha256": input_artifacts,
            "config": deepcopy(config),
            "provenance": deepcopy(provenance),
        }
        input_path = output_folder / "input.json"
        _atomic_write_json(input_record, input_path)
        result["input_sha256"] = sha256_file(input_path)
        result["source_bindings"] = deepcopy(prepared)
        _atomic_write_json(result, result_path)

        stage = "feature_extraction"
        raw_features = extract_features(crops)
        stage = "feature_validation"
        normalized, score = normalize_common_matcher_features(raw_features)
        stage = "source_mutation_check"
        for role, image_path, mask_path in (
                ("a", image_a, mask_a), ("b", image_b, mask_b)):
            binding = prepared[role]
            if (sha256_file(Path(image_path)) != binding["source_image_sha256"]
                    or sha256_file(Path(mask_path)) != binding["source_mask_sha256"]):
                raise ValueError(f"common matcher source {role} changed during feature extraction")

        stage = "feature_persistence"
        import numpy as np

        with (output_folder / "rawfeatures.npy").open("wb") as handle:
            np.save(handle, np.asarray(raw_features), allow_pickle=False)
        with (output_folder / "normalizedfeatures.npy").open("wb") as handle:
            np.save(handle, normalized, allow_pickle=False)
        result["score"] = score
        result["artifacts_sha256"] = _common_matcher_artifact_hashes(output_folder)
        result["status"] = "COMPLETED"
        result["completed_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(result, result_path)
        return result
    except Exception as error:
        result["status"] = "FAILED"
        result["score"] = None
        result["failure_stage"] = stage
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        try:
            result["artifacts_sha256"] = _common_matcher_artifact_hashes(output_folder)
            if (output_folder / "input.json").is_file():
                result["input_sha256"] = sha256_file(output_folder / "input.json")
            _atomic_write_json(result, result_path)
        except Exception as persist_error:
            error.add_note(f"could not persist common matcher failure record: {persist_error}")
        raise


def load_common_matcher_pair(output_folder):
    """Verify a saved pair and replay crops, normalization, and cosine from its assets."""
    import json

    import numpy as np
    from PIL import Image

    from .data.core import sha256_file

    output_folder = Path(output_folder)
    result_path = output_folder / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (result.get("schema_version") != COMMON_MATCHER_COMPONENT_VERSION
            or result.get("method_version") != COMMON_MATCHER_COMPONENT_VERSION
            or result.get("identity_verification") != "NOT_ASSESSED"
            or result.get("scientific_status") != "UNVALIDATED"
            or result.get("status") not in {"COMPLETED", "FAILED"}):
        raise ValueError("common matcher result schema or status mismatch")
    if (result["status"] == "COMPLETED"
            and (result.get("error") is not None or result.get("score") is None)):
        raise ValueError("completed common matcher result lacks a score or contains an error")
    if (result["status"] == "FAILED"
            and (not isinstance(result.get("error"), dict) or result.get("score") is not None)):
        raise ValueError("failed common matcher result lacks its failure or contains a score")
    artifact_hashes = result.get("artifacts_sha256")
    if not isinstance(artifact_hashes, dict):
        raise ValueError("common matcher artifact hashes are missing")
    for name, digest in artifact_hashes.items():
        artifact = output_folder / name
        if (Path(name).name != name or not artifact.is_file()
                or sha256_file(artifact) != digest):
            raise ValueError(f"common matcher artifact changed: {name}")
    if result.get("input_sha256") is not None:
        input_path = output_folder / "input.json"
        if sha256_file(input_path) != result["input_sha256"]:
            raise ValueError("common matcher input binding changed")
        input_record = json.loads(input_path.read_text(encoding="utf-8"))
        if (input_record.get("schema_version") != COMMON_MATCHER_COMPONENT_VERSION
                or input_record.get("method_version") != COMMON_MATCHER_COMPONENT_VERSION
                or input_record.get("inputs") != result.get("source_bindings")
                or input_record.get("config") != result.get("config")
                or input_record.get("provenance") != result.get("provenance")):
            raise ValueError("common matcher metadata differs from its input binding")
        _validate_common_matcher_config(input_record["config"])
        input_artifacts = input_record.get("artifacts_sha256")
        expected_input_artifacts = {
            name for group in _COMMON_MATCHER_ASSETS.values() for name in group.values()
        }
        if (not isinstance(input_artifacts, dict)
                or set(input_artifacts) != expected_input_artifacts
                or any(artifact_hashes.get(name) != digest
                       for name, digest in input_artifacts.items())):
            raise ValueError("common matcher source assets differ from their input binding")
        for role, names in _COMMON_MATCHER_ASSETS.items():
            binding = input_record["inputs"][role]
            if any(binding.get(key) != name for key, name in (
                    ("image_asset", names["image"]), ("mask_asset", names["mask"]),
                    ("crop_asset", names["crop"]))):
                raise ValueError(f"common matcher {role} asset binding is invalid")
            if any(name not in artifact_hashes for name in names.values()):
                raise ValueError(f"common matcher {role} assets are incomplete")
            with Image.open(output_folder / names["image"]) as image_source:
                if image_source.format != "PNG":
                    raise ValueError(f"common matcher {role} archived image is not PNG")
                image = image_source.copy()
            with Image.open(output_folder / names["mask"]) as mask_source:
                if mask_source.format != "PNG":
                    raise ValueError(f"common matcher {role} archived mask is not PNG")
                mask = mask_source.copy()
            with Image.open(output_folder / names["crop"]) as crop_source:
                if crop_source.format != "PNG":
                    raise ValueError(f"common matcher {role} archived crop is not PNG")
                saved_crop = crop_source.copy()
            if image.mode != "RGB" or mask.mode != "L" or saved_crop.mode != "RGB":
                raise ValueError(f"common matcher {role} asset modes are invalid")
            if image.size != mask.size or list(image.size) != binding.get("native_size"):
                raise ValueError(f"common matcher {role} native dimensions changed")
            mask_values = np.asarray(mask)
            if not np.isin(mask_values, (0, 255)).all() or not np.any(mask_values != 0):
                raise ValueError(f"common matcher {role} archived mask is not binary support")
            ys, xs = np.nonzero(mask_values)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            if bbox != binding.get("bbox_xyxy_exclusive"):
                raise ValueError(f"common matcher {role} mask rectangle changed")
            reconstructed_crop = image.crop(tuple(bbox))
            if not np.array_equal(np.asarray(reconstructed_crop), np.asarray(saved_crop)):
                raise ValueError(f"common matcher {role} saved crop differs from its source asset")
        if result["status"] == "COMPLETED":
            expected_artifacts = {
                *[name for group in _COMMON_MATCHER_ASSETS.values() for name in group.values()],
                "rawfeatures.npy", "normalizedfeatures.npy",
            }
            if set(artifact_hashes) != expected_artifacts:
                raise ValueError("common matcher completed artifacts are incomplete or unexpected")
            raw = np.load(output_folder / "rawfeatures.npy", allow_pickle=False)
            stored_normalized = np.load(output_folder / "normalizedfeatures.npy", allow_pickle=False)
            normalized, score = normalize_common_matcher_features(raw)
            if (stored_normalized.dtype != np.dtype("float64")
                    or not np.array_equal(stored_normalized, normalized)
                    or result.get("score") != score):
                raise ValueError("common matcher feature normalization or score changed")
    elif result["status"] == "COMPLETED":
        raise ValueError("completed common matcher result lacks an input binding")
    elif result.get("input_sha256") is None and (output_folder / "input.json").exists():
        raise ValueError("common matcher input binding hash is missing")
    return result
