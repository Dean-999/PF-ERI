"""Read-only adapters for saved image-feature caches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pferi import legacy_probe, matcher
from pferi.data.core import sha256_file, source_path


_FEATURE_DIMENSION = 2152
_MIEWID_FEATURE = "official_extract_feat_backbone_GeM_batchnorm"
_MIEWID_PROCESSOR_CONFIG = {
    "resize": [440, 440], "interpolation": "bilinear", "antialias": True,
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
}


def _is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _json_object(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"saved cache artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"saved cache metadata must be a JSON object: {path}")
    return value


def _safe_cache_file(folder: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"saved {label} path is missing")
    relative = Path(value.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"saved {label} path escapes its cache folder")
    try:
        path = (folder / relative).resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError(f"saved {label} file is missing: {value}") from error
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError(f"saved {label} path escapes its cache folder")
    return path


def _bound_hash(path: Path, expected: object, label: str) -> str:
    if not _is_sha256(expected):
        raise ValueError(f"saved {label} checksum is missing or invalid")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"saved {label} artifact changed")
    return actual


def _read_feature_arrays(path: Path) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        missing = {"image_ids", "features"} - set(cache.files)
        if missing:
            raise ValueError(f"saved feature cache is missing arrays: {sorted(missing)}")
        image_ids = cache["image_ids"]
        features = cache["features"]

    if image_ids.ndim != 1 or image_ids.dtype.kind != "U":
        raise ValueError("saved feature IDs must be a one-dimensional string array")
    ids = image_ids.tolist()
    if not ids or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("saved feature IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("saved feature cache contains duplicate image IDs")
    if (features.dtype != np.dtype("float32")
            or features.shape != (len(ids), _FEATURE_DIMENSION)):
        raise ValueError("saved features must be an Nx2152 float32 matrix")
    if not np.isfinite(features).all():
        raise ValueError("saved features must be finite")
    norms = np.linalg.norm(features.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("saved features must have finite nonzero norms")
    return ids, features


def _artifact_binding(path: Path, digest: str | None = None) -> dict:
    return {"path": str(path), "sha256": digest or sha256_file(path)}


def _validate_miewid_model_config(config: object, label: str) -> dict:
    if not isinstance(config, dict):
        raise ValueError(f"{label} is missing its MiewID model configuration")
    expected = {
        "model_id": matcher.MIEWID_MODEL_ID,
        "revision": matcher.MIEWID_MODEL_REVISION,
        "embedding_dimension": _FEATURE_DIMENSION,
        "feature": _MIEWID_FEATURE,
        "device": "cpu",
        "dtype": "float32",
        "processor_config": _MIEWID_PROCESSOR_CONFIG,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{label} MiewID configuration differs at {key!r}")
    return config


def _load_legacy_probe(folder: Path) -> dict:
    if not folder.is_dir():
        raise ValueError(f"saved probe folder does not exist: {folder}")
    try:
        run, plan = legacy_probe._load_run(folder)
    except (FileNotFoundError, KeyError) as error:
        raise ValueError(f"saved probe metadata is incomplete: {folder}") from error
    if plan.get("schema_version") != "pferi.legacy_probe_plan.1":
        raise ValueError("incompatible saved probe plan")
    if run.get("status") != "COMPLETED":
        raise ValueError("saved feature cache requires a COMPLETED probe run")

    config = plan.get("config")
    encoder = run.get("encoder")
    if not isinstance(config, dict) or not isinstance(encoder, dict):
        raise ValueError("saved probe is missing its input or encoder configuration")
    input_condition = config.get("input_condition")
    if input_condition != legacy_probe.INPUT_CONDITION:
        raise ValueError("saved probe input condition is incompatible")
    encoder = _validate_miewid_model_config(encoder, "saved probe")

    artifacts = run.get("artifacts")
    if not isinstance(artifacts, dict) or "features.npz" not in artifacts:
        raise ValueError("saved probe does not bind features.npz")
    try:
        feature_path = legacy_probe._bound_artifact(folder, run, "features.npz")
    except (FileNotFoundError, KeyError) as error:
        raise ValueError("saved probe feature artifact is missing or unbound") from error
    image_ids, features = _read_feature_arrays(feature_path)

    bindings = plan.get("bindings")
    display_images = bindings.get("display_images") if isinstance(bindings, dict) else None
    if not isinstance(display_images, dict):
        raise ValueError("saved probe has no reviewed-image ID bindings")
    image_records = {}
    for row_index, image_id in enumerate(image_ids):
        if image_id not in display_images:
            raise ValueError(f"saved probe feature ID is not bound by its plan: {image_id}")
        record = display_images[image_id]
        if not isinstance(record, dict):
            raise ValueError(f"saved probe image binding is invalid: {image_id}")
        source = record.get("path")
        source_hash = record.get("sha256")
        if source is not None and not isinstance(source, str):
            raise ValueError(f"saved probe source path is invalid: {image_id}")
        if source_hash is not None and not _is_sha256(source_hash):
            raise ValueError(f"saved probe source checksum is invalid: {image_id}")
        image_records[image_id] = {
            "row_index": row_index, "source_path": source,
            "individual_id": None, "source_image_sha256": source_hash,
            "crop_path": None, "crop_sha256": None, "pixel_box": None, "crop_size": None,
        }

    run_path, plan_path = folder / "run.json", folder / "plan.json"
    return {
        "kind": "legacy_probe", "folder": str(folder), "input_condition": input_condition,
        "model_id": encoder["model_id"], "revision": encoder["revision"],
        "processor_config": encoder["processor_config"],
        "feature_name": encoder["feature"], "embedding_dimension": encoder["embedding_dimension"],
        "image_records": image_records, "features": features,
        "artifact_bindings": {
            "run.json": _artifact_binding(run_path),
            "plan.json": _artifact_binding(plan_path, run["plan_sha256"]),
            "features.npz": _artifact_binding(feature_path, artifacts["features.npz"]),
        },
    }


def _load_retrieval(folder: Path) -> dict:
    if not folder.is_dir():
        raise ValueError(f"saved retrieval folder does not exist: {folder}")
    manifest_path, results_path = folder / "manifest.json", folder / "results.json"
    manifest = _json_object(manifest_path)
    results = _json_object(results_path)
    if (manifest.get("schema_version") != "m4.retrieval.manifest.1"
            or results.get("schema_version") != "m4.retrieval.results.1"):
        raise ValueError("incompatible saved retrieval metadata")
    config = manifest.get("config")
    crop_method = config.get("crop_method") if isinstance(config, dict) else None
    if crop_method != "source_mask_native_bounding_rectangle":
        raise ValueError(f"unsupported saved retrieval crop method: {crop_method!r}")
    input_condition = "DATASET_MASK_BBOX_NATIVE_RGB"

    manifest_hash = _bound_hash(manifest_path, results.get("manifest_sha256"), "manifest")
    models = results.get("models")
    miewid = models.get("miewid") if isinstance(models, dict) else None
    if not isinstance(miewid, dict) or miewid.get("status") != "COMPLETED":
        raise ValueError("saved retrieval MiewID features are not completed")
    model_config = _validate_miewid_model_config(miewid.get("model_config"), "saved retrieval")
    embeddings = miewid.get("embeddings")
    if not isinstance(embeddings, dict):
        raise ValueError("saved retrieval does not bind MiewID embeddings")
    feature_path = _safe_cache_file(folder, embeddings.get("path"), "MiewID embeddings")
    feature_hash = _bound_hash(feature_path, embeddings.get("sha256"), "MiewID embeddings")
    image_ids, features = _read_feature_arrays(feature_path)

    images = manifest.get("images")
    if not isinstance(images, list):
        raise ValueError("saved retrieval manifest has no image records")
    ready_by_id: dict[str, list[dict]] = {}
    for record in images:
        if not isinstance(record, dict):
            continue
        if record.get("status") == "READY" and isinstance(record.get("image_id"), str):
            ready_by_id.setdefault(record["image_id"], []).append(record)

    image_records = {}
    for row_index, image_id in enumerate(image_ids):
        matches = ready_by_id.get(image_id, [])
        if len(matches) != 1:
            raise ValueError(f"saved feature ID must bind exactly one READY manifest image: {image_id}")
        record = matches[0]
        source = record.get("source_path")
        individual_id = record.get("individual_id")
        source_hash = record.get("original_sha256")
        crop_path_value = record.get("crop_path")
        crop_hash = record.get("crop_sha256")
        pixel_box, crop_size = record.get("pixel_box"), record.get("crop_size")
        if not isinstance(source, str) or not isinstance(individual_id, str) or not individual_id.strip():
            raise ValueError(f"saved READY manifest image has incomplete source identity: {image_id}")
        source = source_path(source)
        if not _is_sha256(source_hash) or not _is_sha256(crop_hash):
            raise ValueError(f"saved READY manifest image has invalid checksums: {image_id}")
        if (not isinstance(pixel_box, list) or len(pixel_box) != 4
                or any(type(value) is not int for value in pixel_box)):
            raise ValueError(f"saved READY manifest image has an invalid pixel box: {image_id}")
        if (not isinstance(crop_size, list) or len(crop_size) != 2
                or any(type(value) is not int or value <= 0 for value in crop_size)):
            raise ValueError(f"saved READY manifest image has an invalid crop size: {image_id}")
        crop_path = _safe_cache_file(folder, crop_path_value, f"crop for {image_id}")
        actual_crop_hash = sha256_file(crop_path)
        if actual_crop_hash != crop_hash:
            raise ValueError(f"saved retrieval crop changed: {image_id}")
        with Image.open(crop_path) as crop:
            if crop.format != "PNG" or crop.size != tuple(crop_size):
                raise ValueError(f"saved retrieval crop format or size changed: {image_id}")
            crop.verify()
        image_records[image_id] = {
            "row_index": row_index, "source_path": source,
            "individual_id": individual_id, "source_image_sha256": source_hash,
            "crop_path": crop_path_value, "crop_sha256": crop_hash,
            "pixel_box": pixel_box, "crop_size": crop_size,
        }

    return {
        "kind": "retrieval", "folder": str(folder), "input_condition": input_condition,
        "model_id": model_config["model_id"], "revision": model_config["revision"],
        "processor_config": model_config["processor_config"],
        "feature_name": model_config["feature"],
        "embedding_dimension": model_config["embedding_dimension"],
        "image_records": image_records, "features": features,
        "artifact_bindings": {
            "manifest.json": _artifact_binding(manifest_path, manifest_hash),
            "results.json": _artifact_binding(results_path),
            "miewid_embeddings.npz": _artifact_binding(feature_path, feature_hash),
        },
    }


def load_saved_image_cache(folder: Path, *, kind: str) -> dict:
    """Load a validated saved feature cache without changing files or loading models."""
    folder = Path(folder).resolve()
    if kind == "legacy_probe":
        return _load_legacy_probe(folder)
    if kind == "retrieval":
        return _load_retrieval(folder)
    raise ValueError("kind must be 'legacy_probe' or 'retrieval'")
