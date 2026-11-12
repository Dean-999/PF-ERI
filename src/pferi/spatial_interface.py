"""Prepare, extract, and replay the bounded native-crop DINO interface."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import shutil
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from pferi import matcher, risk_preparation
from pferi.data import feature_cache
from pferi.data.core import sha256_file, source_path
from pferi.data.inventory import REGION_VALIDATION_SOURCES
from pferi.data.review_materials import _crop_image
from pferi.io import _atomic_write_json


PIPELINE_VERSION = "pferi.spatial_interface.1"
METHOD_VERSION = "pferi.dinov2_spatial_interface.1"
PLAN_SCHEMA = "pferi.spatial_interface_plan.1"
RUN_SCHEMA = "pferi.spatial_interface_run.1"
REPORT_SCHEMA = "pferi.spatial_interface_report.1"
TOKEN_ARTIFACT = "patch_features.npz"
IMPLEMENTATION_FILES = (
    "src/pferi/spatial_interface.py",
    "src/pferi/risk_preparation.py",
    "src/pferi/data/risk.py",
    "src/pferi/data/inventory.py",
    "src/pferi/data/core.py",
    "src/pferi/data/feature_cache.py",
    "src/pferi/data/review_materials.py",
    "src/pferi/matcher.py",
    "src/pferi/io.py",
    "scripts/check_spatial_input.py",
)
_CONFIG = {
    "device": "cpu",
    "dtype": "float32",
    "processor_size": [448, 448],
    "token_grid_shape": [32, 32],
    "token_shape_per_image": [1024, 384],
    "batch_size": 2,
    "max_seconds": 120,
    "feature_pooling": "NONE",
    "feature_normalization": "NONE",
    "token_layer": "last_hidden_state_after_final_layernorm_without_cls",
    "input_normalization_mean": [0.485, 0.456, 0.406],
    "input_normalization_std": [0.229, 0.224, 0.225],
    "auxiliary_delta": False,
}


_root = risk_preparation._root
_canonical_hash = risk_preparation._canonical_hash
_read_json = risk_preparation._read_json
_timestamp = risk_preparation._timestamp


def _implementation_bindings() -> dict[str, str]:
    result = {}
    for relative in IMPLEMENTATION_FILES:
        path = _root() / relative
        if not path.is_file():
            raise FileNotFoundError(f"spatial implementation file is missing: {relative}")
        result[relative] = sha256_file(path)
    return result


def _assert_implementation(bindings: object) -> None:
    if not isinstance(bindings, dict) or bindings != _implementation_bindings():
        raise ValueError("spatial implementation changed since preparation")


def _assert_manifest(manifest: object, label: str) -> None:
    if not isinstance(manifest, dict):
        raise ValueError(f"{label} input manifest is invalid")
    changed = []
    for name, binding in manifest.items():
        if (not isinstance(binding, dict) or not isinstance(binding.get("path"), str)
                or not isinstance(binding.get("sha256"), str)):
            raise ValueError(f"{label} input binding is invalid: {name}")
        if sha256_file(Path(binding["path"])) != binding["sha256"]:
            changed.append(name)
    if changed:
        raise ValueError(f"{label} inputs changed: {sorted(changed)}")


def _file_binding(path: Path) -> dict:
    return {"path": str(path.resolve(strict=True)), "sha256": sha256_file(path)}


def _manifest_bindings(manifest: dict) -> dict:
    return {name: dict(value) for name, value in sorted(manifest.items())}


def _local_model_spec(model_cache: str | Path | None) -> dict:
    if not model_cache:
        raise ValueError("spatial preparation requires the pinned local DINOv2 cache")
    cache = Path(model_cache).resolve(strict=True)
    if not cache.is_dir():
        raise ValueError("pinned DINOv2 model cache is not a directory")
    model_dir = (
        f"models--{matcher.DINOV2_MODEL_ID.replace('/', '--')}"
        f"/snapshots/{matcher.DINOV2_MODEL_REVISION}"
    )
    config_path = feature_cache._safe_cache_file(
        cache, f"{model_dir}/config.json", "pinned DINOv2 config",
    )
    weights_path = feature_cache._safe_cache_file(
        cache, f"{model_dir}/model.safetensors", "pinned DINOv2 weights",
    )
    config = _read_json(config_path)
    if (config.get("model_type") != "dinov2" or config.get("hidden_size") != 384
            or config.get("patch_size") != 14 or config.get("num_hidden_layers") != 12):
        raise ValueError("local DINOv2 config does not match the pinned small backbone")
    return {
        "model_id": matcher.DINOV2_MODEL_ID,
        "revision": matcher.DINOV2_MODEL_REVISION,
        "cache_dir": str(cache),
        "config": _file_binding(config_path),
        "weights": _file_binding(weights_path),
    }


def _json_input_binding(crop: Image.Image) -> dict:
    return _jsonize_input_binding(matcher.dinov2_correspondence_input(crop))


def _jsonize_input_binding(raw: dict) -> dict:
    expected = {
        "native_size", "processor_size", "interpolation_method",
        "token_grid_shape", "token_bounds_xyxy_exclusive", "scale_xy", "orientation",
        "method_version",
    }
    if (not isinstance(raw, dict)
            or frozenset(raw) not in {frozenset(expected), frozenset(expected | {"pixel_values"})}):
        raise ValueError("DINOv2 input binding has an unexpected schema")
    binding = {key: value for key, value in raw.items() if key != "pixel_values"}
    bounds = np.asarray(binding["token_bounds_xyxy_exclusive"], dtype=np.float64)
    if bounds.shape != (1024, 4) or not np.isfinite(bounds).all():
        raise ValueError("DINOv2 input returned invalid native token bounds")
    binding["token_bounds_xyxy_exclusive"] = bounds.tolist()
    return binding


def _source_token_bounds(binding: dict, bbox: list[int], native_size: list[int]) -> list[list[float]]:
    bounds = np.asarray(binding["token_bounds_xyxy_exclusive"], dtype=np.float64)
    source = bounds + np.asarray([bbox[0], bbox[1], bbox[0], bbox[1]], dtype=np.float64)
    if (source.shape != (1024, 4) or not np.isfinite(source).all()
            or np.any(source[:, 0] < bbox[0]) or np.any(source[:, 1] < bbox[1])
            or np.any(source[:, 2] > bbox[2]) or np.any(source[:, 3] > bbox[3])
            or np.any(source[:, 2] > native_size[0]) or np.any(source[:, 3] > native_size[1])):
        raise ValueError("DINOv2 token footprint escapes its native source box")
    return source.tolist()


def _crop_record(score_folder: Path, plan: dict, metadata_by_id: dict,
                 image_id: str, role_selections: dict) -> tuple[dict, Image.Image]:
    source = plan["images"].get(image_id)
    metadata = metadata_by_id.get(image_id)
    if not isinstance(source, dict) or not isinstance(metadata, dict):
        raise ValueError(f"selected spatial image is missing native source metadata: {image_id}")
    source_binding = metadata.get("source_binding")
    if not isinstance(source_binding, dict):
        raise ValueError(f"selected spatial image has no crop source binding: {image_id}")
    source_path_value = source_path(source.get("source_path"))
    source_file = Path(plan["image_root"]) / source_path_value
    source_hash = sha256_file(source_file)
    if source_hash != source.get("source_image_sha256") or source_hash != source_binding.get("source_image_sha256"):
        raise ValueError(f"selected spatial source image changed: {image_id}")
    mask_text = source.get("mask_text")
    if (not isinstance(mask_text, str)
            or hashlib.sha256(mask_text.encode("utf-8")).hexdigest() != source.get("mask_sha256")
            or source_binding.get("source_mask_rle_sha256") != source.get("mask_sha256")):
        raise ValueError(f"selected spatial source mask binding changed: {image_id}")

    crop_path = feature_cache._safe_cache_file(score_folder, metadata.get("crop_artifact"),
                                                f"native crop for {image_id}")
    crop_hash = feature_cache._bound_hash(
        crop_path, metadata.get("crop_artifact_sha256"), f"native crop for {image_id}",
    )
    with Image.open(crop_path) as image:
        if image.format != "PNG" or image.mode != "RGB" or list(image.size) != metadata.get("crop_size"):
            raise ValueError(f"selected spatial crop format or size changed: {image_id}")
        image.load()
        crop = image.copy()
    rgb_hash = hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()
    if rgb_hash != source_binding.get("crop_rgb_sha256"):
        raise ValueError(f"selected spatial crop RGB binding changed: {image_id}")

    current_binding, source_rgb = _crop_image(source_file, mask_text)
    if (current_binding != source_binding
            or not np.array_equal(np.asarray(crop), source_rgb)):
        raise ValueError(f"selected spatial crop no longer matches its native source: {image_id}")
    bbox, native_size, crop_size = (
        source_binding.get("bbox_xyxy_exclusive"), source_binding.get("native_size"),
        list(crop.size),
    )
    if (not isinstance(bbox, list) or len(bbox) != 4 or any(type(value) is not int for value in bbox)
            or not isinstance(native_size, list) or len(native_size) != 2
            or any(type(value) is not int or value <= 0 for value in native_size)
            or bbox[0] < 0 or bbox[1] < 0 or bbox[2] > native_size[0] or bbox[3] > native_size[1]
            or bbox[2] - bbox[0] != crop.width or bbox[3] - bbox[1] != crop.height):
        raise ValueError(f"selected spatial crop has invalid native dimensions: {image_id}")
    with Image.open(source_file) as original:
        if list(original.size) != native_size:
            raise ValueError(f"selected spatial source dimensions changed: {image_id}")

    input_binding = _json_input_binding(crop)
    if input_binding.get("native_size") != crop_size:
        raise ValueError(f"selected spatial processor binding has the wrong crop size: {image_id}")
    item = {
        "image_id": image_id,
        "source": source["source"],
        "source_role": source.get("role"),
        "source_extrema": role_selections[image_id],
        "aspect_ratio": [crop.width, crop.height],
        "source_image_path": str(source_file.resolve(strict=True)),
        "source_image_sha256": source_hash,
        "source_mask_rle_sha256": source["mask_sha256"],
        "source_bbox_xyxy_exclusive": bbox,
        "source_native_size": native_size,
        "crop_artifact": metadata["crop_artifact"],
        "crop_artifact_sha256": crop_hash,
        "crop_rgb_sha256": rgb_hash,
        "crop_size": crop_size,
        "input_binding": input_binding,
        "token_bounds_source_xyxy_exclusive": _source_token_bounds(
            input_binding, bbox, native_size,
        ),
    }
    return item, crop


def _nominate(plan: dict, metadata_by_id: dict) -> tuple[list[dict], list[str], dict]:
    candidates = {source: [] for source in REGION_VALIDATION_SOURCES}
    plan_images = plan.get("images")
    if not isinstance(plan_images, dict):
        raise ValueError("native score plan images must be a mapping")
    for image_id, row in plan_images.items():
        if not isinstance(row, dict) or type(row.get("metadata_eligible")) is not bool:
            raise ValueError("native score plan contains a malformed image eligibility record")
        if row["metadata_eligible"] is False:
            continue
        if not isinstance(image_id, str) or not image_id or row.get("image_id") != image_id:
            raise ValueError("eligible native score image has an invalid ID binding")
        source = row.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"eligible native score image has an invalid source: {image_id}")
        if source not in candidates:
            continue
        metadata = metadata_by_id.get(image_id)
        binding = metadata.get("source_binding") if isinstance(metadata, dict) else None
        crop_size = metadata.get("crop_size") if isinstance(metadata, dict) else None
        if (metadata is None or metadata.get("image_id") != image_id
                or not isinstance(binding, dict) or not isinstance(crop_size, list) or len(crop_size) != 2):
            raise ValueError(f"eligible native score image has incomplete crop metadata: {image_id}")
        width, height = crop_size
        bbox = binding.get("bbox_xyxy_exclusive")
        native_size = binding.get("native_size")
        if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
                or not isinstance(bbox, list) or len(bbox) != 4
                or any(type(value) is not int for value in bbox)
                or not isinstance(native_size, list) or len(native_size) != 2
                or any(type(value) is not int or value <= 0 for value in native_size)
                or bbox[0] < 0 or bbox[1] < 0 or bbox[2] > native_size[0] or bbox[3] > native_size[1]
                or bbox[2] - bbox[0] != width or bbox[3] - bbox[1] != height):
            raise ValueError(f"eligible native score image has invalid crop geometry: {image_id}")
        candidates[source].append((image_id, width, height))
    missing = [source for source, rows in candidates.items() if not rows]
    if missing:
        raise ValueError(f"native scores lack required region validation sources: {missing}")

    selections, selected_ids, extrema_by_id = [], set(), {}
    for source in REGION_VALIDATION_SOURCES:
        rows = candidates[source]
        minimum = min(rows, key=lambda row: (Fraction(row[1], row[2]), row[0]))
        maximum = min(rows, key=lambda row: (-Fraction(row[1], row[2]), row[0]))
        source_ids = sorted({minimum[0], maximum[0]})
        selections.append({
            "source": source,
            "minimum_image_id": minimum[0],
            "minimum_ratio": [minimum[1], minimum[2]],
            "maximum_image_id": maximum[0],
            "maximum_ratio": [maximum[1], maximum[2]],
            "selected_image_ids": source_ids,
        })
        selected_ids.update(source_ids)
        extrema_by_id.setdefault(minimum[0], []).append("MINIMUM_ASPECT_RATIO")
        extrema_by_id.setdefault(maximum[0], []).append("MAXIMUM_ASPECT_RATIO")
    ordered = sorted(selected_ids)
    if len(ordered) > 6:
        raise AssertionError("three source extrema selections exceeded six native crops")
    return selections, ordered, extrema_by_id


def _score_inputs(score_folder: Path) -> tuple[dict, dict, dict, dict]:
    score_folder = Path(score_folder).resolve(strict=True)
    score_run = risk_preparation._load_run(score_folder, "extract", completed=True)
    plan = _read_json(score_folder / "plan.json")
    metadata = _read_json(score_folder / "image_metadata.json")
    if plan.get("schema_version") != risk_preparation.risk.PLAN_SCHEMA:
        raise ValueError("native score plan schema mismatch")
    if metadata.get("schema_version") != "pferi.risk_image_metadata.1" or not isinstance(metadata.get("images"), list):
        raise ValueError("native score image metadata schema mismatch")
    metadata_by_id = {}
    for row in metadata["images"]:
        if not isinstance(row, dict) or not isinstance(row.get("image_id"), str):
            raise ValueError("native score image metadata record is invalid")
        if row["image_id"] in metadata_by_id:
            raise ValueError(f"duplicate native score image metadata: {row['image_id']}")
        metadata_by_id[row["image_id"]] = row
    return score_folder, score_run, plan, metadata_by_id


def _source_score_bindings(score_folder: Path) -> dict:
    return {
        name: _file_binding(score_folder / name)
        for name in ("plan.json", "run.json", "plan_run.json", "image_metadata.json")
    }


def _make_plan(score_folder: Path, score_run: dict, source_plan: dict,
               metadata_by_id: dict, deadline: float) -> dict:
    selections, image_ids, extrema_by_id = _nominate(source_plan, metadata_by_id)
    model_spec = _local_model_spec(source_plan.get("model_cache"))
    images = []
    for image_id in image_ids:
        _check_deadline(deadline, "native crop preparation")
        item, crop = _crop_record(score_folder, source_plan, metadata_by_id, image_id, extrema_by_id)
        images.append(item)

    input_manifest = _source_score_bindings(score_folder)
    input_manifest.update({
        f"crop:{item['image_id']}": {
            "path": str((score_folder / item["crop_artifact"]).resolve(strict=True)),
            "sha256": item["crop_artifact_sha256"],
        }
        for item in images
    })
    input_manifest.update({
        f"source_image:{item['image_id']}": {
            "path": item["source_image_path"], "sha256": item["source_image_sha256"],
        }
        for item in images
    })
    input_manifest.update({
        "dinov2_config": model_spec["config"],
        "dinov2_weights": model_spec["weights"],
    })
    source_manifest = source_plan.get("input_manifest", {})
    if (source_manifest != score_run.get("input_manifest")
            or score_run.get("input_manifest_sha256") != (
                risk_preparation._canonical_hash(source_manifest) if source_manifest else None
            )):
        raise ValueError("native score plan input manifest differs from its run")
    source_manifest_hash = risk_preparation._canonical_hash(source_manifest) if source_manifest else None
    config_sha = _canonical_hash({"interface_config": _CONFIG, "model_spec": model_spec})
    implementation = _implementation_bindings()
    plan = {
        "schema_version": PLAN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION,
        "generated_at": _timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "source": {
            "score_folder": str(score_folder),
            "image_root": str(Path(source_plan["image_root"]).resolve(strict=True)),
            "score_run_schema_version": score_run["schema_version"],
            "score_pipeline_version": score_run["pipeline_version"],
            "score_artifacts": _source_score_bindings(score_folder),
            "source_input_manifest": source_manifest,
            "source_input_manifest_sha256": source_manifest_hash,
            "source_implementation_bindings": score_run["implementation_bindings"],
            "source_current_implementation_sha256": score_run["current_implementation_sha256"],
            "source_plan_sha256": _file_binding(score_folder / "plan.json")["sha256"],
            "source_run_sha256": _file_binding(score_folder / "run.json")["sha256"],
            "source_metadata_sha256": _file_binding(score_folder / "image_metadata.json")["sha256"],
        },
        "source_selections": selections,
        "images": images,
        "model_spec": model_spec,
        "config": _CONFIG,
        "config_sha256": config_sha,
        "input_manifest": _manifest_bindings(input_manifest),
        "input_manifest_sha256": _canonical_hash(input_manifest),
        "source_input_manifest_sha256": source_manifest_hash,
        "implementation_bindings": implementation,
        "current_implementation_sha256": _canonical_hash(implementation),
        "training_run_admitted": False,
        "scientific_status": "NOT_EVALUATED",
    }
    return plan


def _check_deadline(deadline: float, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"spatial interface exceeded its cooperative {stage} deadline")


def _protected_paths(*paths: str | Path | None) -> list[Path]:
    protected = [_root() / "local_data/history"]
    protected.extend(Path(path) for path in paths if path is not None)
    return protected


def _spatial_run(folder: Path, stage: str, status: str, *, plan: dict | None,
                 artifacts: set[str], producer_kind: str | None = None,
                 error: dict | None = None, failure_stage: str | None = None,
                 extra: dict | None = None) -> dict:
    bindings = plan["implementation_bindings"] if plan else _implementation_bindings()
    manifest = plan["input_manifest"] if plan else {}
    run = {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION,
        "generated_at": _timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "stage": stage,
        "status": status,
        "config_sha256": plan.get("config_sha256") if plan else None,
        "input_manifest": manifest,
        "input_manifest_sha256": _canonical_hash(manifest) if manifest else None,
        "implementation_bindings": bindings,
        "current_implementation_sha256": _canonical_hash(bindings),
        "artifacts_sha256": {
            name: sha256_file(folder / name) for name in sorted(artifacts)
            if (folder / name).is_file()
        },
        "producer_kind": producer_kind,
        "training_run_admitted": False,
    }
    if plan is not None:
        run.update({
            "plan_sha256": sha256_file(folder / "plan.json"),
            "selected_image_ids": [image["image_id"] for image in plan["images"]],
            "planned_image_count": len(plan["images"]),
            "model_load_attempt_count": 0,
            "model_load_count": 0,
            "batch_attempt_count": 0,
            "batch_count": 0,
            "batch_sizes": [],
            "raw_feature_bytes": 0,
        })
    if error is not None:
        run["error"] = error
    if failure_stage is not None:
        run["failure_stage"] = failure_stage
    if extra:
        run.update(extra)
    _atomic_write_json(run, folder / "run.json")
    return run


def _runtime_versions() -> dict[str, str]:
    versions = {}
    for name in ("numpy", "Pillow", "torch", "transformers", "safetensors", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return versions


def _token_arrays(path: Path, plan: dict) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        if set(cache.files) != {"image_ids", "patch_features"}:
            raise ValueError("spatial token cache must contain only image_ids and patch_features")
        raw_ids, features = cache["image_ids"], cache["patch_features"]
    if raw_ids.ndim != 1 or raw_ids.dtype.kind != "U":
        raise ValueError("spatial cache image IDs must be a one-dimensional string array")
    image_ids = raw_ids.tolist()
    expected_ids = [image["image_id"] for image in plan["images"]]
    if image_ids != expected_ids:
        raise ValueError("spatial cache image order differs from the prepared plan")
    if features.dtype != np.dtype("float32") or features.shape != (len(expected_ids), 1024, 384):
        raise ValueError("spatial cache must contain Nx1024x384 float32 raw patch tokens")
    if not np.isfinite(features).all():
        raise ValueError("spatial cache patch tokens must be finite")
    return image_ids, features


def _report(run: dict, plan: dict | None = None, features: np.ndarray | None = None) -> dict:
    stage, status = run["stage"], run["status"]
    selected_ids = (
        [image["image_id"] for image in plan["images"]] if plan is not None
        else run.get("selected_image_ids", [])
    )
    report = {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": run["pipeline_version"],
        "method_version": run["method_version"],
        "stage": stage,
        "status": status,
        "generated_at": run["generated_at"],
        "git_commit": run.get("git_commit"),
        "config_sha256": run.get("config_sha256"),
        "input_manifest_sha256": run.get("input_manifest_sha256"),
        "current_implementation_sha256": run.get("current_implementation_sha256"),
        "producer_kind": run.get("producer_kind"),
        "runtime_versions": run.get("runtime_versions"),
        "elapsed_seconds": run.get("elapsed_seconds"),
        "elapsed_scope": run.get("elapsed_scope"),
        "selected_image_ids": selected_ids,
        "counts": {
            "image_count": len(selected_ids),
            "batch_count": run.get("batch_count", 0),
            "batch_attempt_count": run.get("batch_attempt_count", 0),
            "batch_sizes": run.get("batch_sizes", []),
            "model_load_attempt_count": run.get("model_load_attempt_count", 0),
            "model_load_count": run.get("model_load_count", 0),
            "raw_feature_bytes": int(features.nbytes) if features is not None else 0,
        },
        "scientific_status": "NOT_EVALUATED",
        "anatomy_evaluated": False,
        "detail_evaluated": False,
        "utility_evaluated": False,
        "training_run_admitted": False,
    }
    if stage == "prepare" and status == "COMPLETED":
        report["scientific_status"] = "MODEL_FREE_PLAN_READY"
    elif stage == "extract" and status == "COMPLETED":
        report["scientific_status"] = (
            "SYNTHETIC_TEST_ONLY" if run.get("producer_kind") == "SYNTHETIC_TEST"
            else "RAW_SPATIAL_INTERFACE_ONLY"
        )
    if run.get("error") is not None:
        report["error"] = run["error"]
    if run.get("failure_stage") is not None:
        report["failure_stage"] = run["failure_stage"]
    return report


def _save_report(folder: Path, run: dict, plan: dict | None = None,
                 features: np.ndarray | None = None) -> dict:
    report = _report(run, plan, features)
    _atomic_write_json(report, folder / "report.json")
    return report


def _validate_plan(plan: dict, *, deadline: float | None = None) -> list[Image.Image]:
    if (plan.get("schema_version") != PLAN_SCHEMA or plan.get("pipeline_version") != PIPELINE_VERSION
            or plan.get("method_version") != METHOD_VERSION or plan.get("config") != _CONFIG):
        raise ValueError("spatial plan schema, method, or fixed configuration mismatch")
    implementation = plan.get("implementation_bindings")
    if plan.get("current_implementation_sha256") != _canonical_hash(implementation):
        raise ValueError("spatial plan implementation fingerprint mismatch")
    _assert_implementation(implementation)
    if plan.get("input_manifest_sha256") != _canonical_hash(plan.get("input_manifest")):
        raise ValueError("spatial plan input manifest fingerprint mismatch")
    _assert_manifest(plan["input_manifest"], "spatial plan")

    source = plan.get("source")
    if not isinstance(source, dict):
        raise ValueError("spatial plan source binding is missing")
    source_manifest = source.get("source_input_manifest")
    expected_manifest_hash = risk_preparation._canonical_hash(source_manifest) if source_manifest else None
    if (source.get("source_input_manifest_sha256") != expected_manifest_hash
            or plan.get("source_input_manifest_sha256") != expected_manifest_hash):
        raise ValueError("spatial source input manifest fingerprint mismatch")
    _assert_manifest(source_manifest, "native score source")

    score_folder = Path(source["score_folder"]).resolve(strict=True)
    score_folder, score_run, source_plan, metadata_by_id = _score_inputs(score_folder)
    expected_score_bindings = _source_score_bindings(score_folder)
    if source.get("score_artifacts") != expected_score_bindings:
        raise ValueError("native score plan, run, or metadata binding changed")
    if (source.get("score_run_schema_version") != score_run["schema_version"]
            or source.get("score_pipeline_version") != score_run["pipeline_version"]
            or source.get("source_implementation_bindings") != score_run["implementation_bindings"]
            or source.get("source_current_implementation_sha256") != score_run["current_implementation_sha256"]):
        raise ValueError("native score run provenance changed")

    selections, selected_ids, extrema = _nominate(source_plan, metadata_by_id)
    if plan.get("source_selections") != selections:
        raise ValueError("spatial plan extrema differ from the native score metadata")
    images = plan.get("images")
    if (not isinstance(images, list) or any(not isinstance(row, dict) for row in images)
            or [row.get("image_id") for row in images] != selected_ids):
        raise ValueError("spatial plan selected image order differs from its source extrema")
    model_spec = _local_model_spec(source_plan.get("model_cache"))
    if plan.get("model_spec") != model_spec:
        raise ValueError("pinned DINOv2 config or weights binding changed")
    if plan.get("config_sha256") != _canonical_hash({"interface_config": _CONFIG, "model_spec": model_spec}):
        raise ValueError("spatial interface config fingerprint mismatch")

    input_images = []
    for expected_id, saved in zip(selected_ids, images):
        if deadline is not None:
            _check_deadline(deadline, "spatial plan replay")
        current, crop = _crop_record(score_folder, source_plan, metadata_by_id, expected_id, extrema)
        if saved != current:
            raise ValueError(f"spatial crop or coordinate binding changed: {expected_id}")
        input_images.append(crop)

    expected_manifest = _source_score_bindings(score_folder)
    expected_manifest.update({
        f"crop:{image_id}": {
            "path": str((score_folder / metadata_by_id[image_id]["crop_artifact"]).resolve(strict=True)),
            "sha256": metadata_by_id[image_id]["crop_artifact_sha256"],
        }
        for image_id in selected_ids
    })
    expected_manifest.update({
        f"source_image:{row['image_id']}": {
            "path": row["source_image_path"], "sha256": row["source_image_sha256"],
        }
        for row in images
    })
    expected_manifest.update({"dinov2_config": model_spec["config"], "dinov2_weights": model_spec["weights"]})
    if plan.get("input_manifest") != _manifest_bindings(expected_manifest):
        raise ValueError("spatial plan input manifest differs from its source artifacts")
    if plan.get("training_run_admitted") is not False:
        raise ValueError("spatial plan may not admit a training run")
    return input_images


def _load_run(folder: Path) -> tuple[dict, dict | None]:
    if Path(folder).is_symlink():
        raise ValueError("spatial output folder may not be a symbolic link")
    folder = Path(folder).resolve(strict=True)
    run = _read_json(folder / "run.json")
    if run.get("schema_version") != RUN_SCHEMA or run.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("spatial run schema or pipeline version mismatch")
    if run.get("stage") not in {"prepare", "extract"} or run.get("status") not in {
        "RUNNING", "COMPLETED", "FAILED", "INCOMPLETE",
    }:
        raise ValueError("spatial run stage or status is invalid")
    manifest, bindings, artifacts = (
        run.get("input_manifest"), run.get("implementation_bindings"), run.get("artifacts_sha256"),
    )
    if (not isinstance(manifest, dict)
            or run.get("input_manifest_sha256") != (_canonical_hash(manifest) if manifest else None)):
        raise ValueError("spatial run input manifest fingerprint mismatch")
    if (not isinstance(bindings, dict)
            or run.get("current_implementation_sha256") != _canonical_hash(bindings)):
        raise ValueError("spatial run implementation fingerprint mismatch")
    if not isinstance(artifacts, dict):
        raise ValueError("spatial run artifact hashes are missing")
    if run["status"] == "RUNNING":
        raise ValueError("spatial run is still RUNNING")
    expected = {"plan.json"} if (folder / "plan.json").is_file() else set()
    if run["stage"] == "extract" and run["status"] == "COMPLETED":
        expected.add(TOKEN_ARTIFACT)
    if set(artifacts) != expected:
        raise ValueError("spatial run artifacts are incomplete, unexpected, or promotable after failure")
    for name, digest in artifacts.items():
        path = feature_cache._safe_cache_file(folder, name, "spatial")
        if sha256_file(path) != digest:
            raise ValueError(f"spatial artifact changed: {name}")
    plan = _read_json(folder / "plan.json") if "plan.json" in expected else None
    if plan is not None:
        if (run.get("plan_sha256") != sha256_file(folder / "plan.json")
                or run.get("method_version") != METHOD_VERSION
                or run.get("config_sha256") != plan.get("config_sha256")):
            raise ValueError("spatial run plan binding mismatch")
    elif run.get("method_version") != METHOD_VERSION:
        raise ValueError("spatial run method version mismatch")
    allowed = {"run.json", "report.json", "plan.json", TOKEN_ARTIFACT}
    if any(path.name not in allowed and not _is_atomic_temp(path.name) for path in folder.iterdir()):
        raise ValueError("spatial output contains unbound files")
    return run, plan


def _is_atomic_temp(name: str) -> bool:
    return (name.startswith((".plan.json.", ".run.json.", ".report.json."))
            and name.endswith(".tmp"))


def _assert_run_plan(run: dict, plan: dict) -> None:
    image_ids = [image["image_id"] for image in plan["images"]]
    if (run.get("method_version") != plan.get("method_version")
            or run.get("config_sha256") != plan.get("config_sha256")
            or run.get("input_manifest") != plan.get("input_manifest")
            or run.get("input_manifest_sha256") != plan.get("input_manifest_sha256")
            or run.get("implementation_bindings") != plan.get("implementation_bindings")
            or run.get("current_implementation_sha256") != plan.get("current_implementation_sha256")
            or run.get("selected_image_ids") != image_ids
            or run.get("training_run_admitted") is not False
            or plan.get("training_run_admitted") is not False):
        raise ValueError("spatial run bindings differ from its exact plan")


def _check_saved_report(folder: Path, run: dict, plan: dict | None,
                        features: np.ndarray | None) -> dict:
    expected = _report(run, plan, features)
    report_path = folder / "report.json"
    if not report_path.is_file() or _read_json(report_path) != expected:
        raise ValueError("spatial report differs from its run and artifacts")
    return expected


def prepare_spatial_interface(score_folder, output) -> dict:
    """Prepare a model-free, six-crop DINO input and coordinate plan."""
    started = time.monotonic()
    deadline = started + 60
    score_folder, score_run, source_plan, metadata_by_id = _score_inputs(Path(score_folder))
    _check_deadline(deadline, "spatial preparation")
    plan = _make_plan(score_folder, score_run, source_plan, metadata_by_id, deadline)
    _check_deadline(deadline, "spatial preparation")
    protected = _protected_paths(score_folder, source_plan.get("image_root"), source_plan.get("model_cache"))
    folder = risk_preparation._check_output(Path(output), protected)
    folder.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(plan, folder / "plan.json")
    run = _spatial_run(
        folder, "prepare", "COMPLETED", plan=plan, artifacts={"plan.json"},
        extra={
            "elapsed_seconds": time.monotonic() - started,
            "elapsed_scope": "LIBRARY_API_CALL_BODY_EXCLUDING_PROCESS_IMPORTS",
        },
    )
    _save_report(folder, run, plan)
    return _check_saved_report(folder, run, plan, None)


def _validate_backbone_result(result, expected_bindings: list[dict], batch_size: int) -> np.ndarray:
    if not isinstance(result, dict) or set(result) != {"patch_features", "input_bindings"}:
        raise ValueError("DINOv2 extractor returned an invalid result mapping")
    features = result["patch_features"]
    if not isinstance(features, np.ndarray) or features.dtype != np.dtype("float32"):
        raise ValueError("DINOv2 patch tokens must be a float32 NumPy array")
    if features.shape != (batch_size, 1024, 384) or not np.isfinite(features).all():
        raise ValueError("DINOv2 patch tokens must be finite Nx1024x384 float32")
    raw_bindings = result["input_bindings"]
    if not isinstance(raw_bindings, list) or len(raw_bindings) != batch_size:
        raise ValueError("DINOv2 returned an invalid input binding list")
    actual_bindings = [_jsonize_input_binding(binding) for binding in raw_bindings]
    if actual_bindings != expected_bindings:
        raise ValueError("DINOv2 returned input bindings differ from the prepared plan")
    return features


def extract_spatial_interface(plan_folder, output, *, backbone=None) -> dict:
    """Extract raw DINO patch tokens; an injected backbone is synthetic test output."""
    started = time.monotonic()
    deadline = started + _CONFIG["max_seconds"]
    plan_folder = Path(plan_folder).resolve(strict=True)
    plan_run, plan = _load_run(plan_folder)
    if plan_run.get("stage") != "prepare" or plan_run.get("status") != "COMPLETED" or plan is None:
        raise ValueError("spatial extraction requires a COMPLETED prepared plan")
    _assert_run_plan(plan_run, plan)
    crops = _validate_plan(plan, deadline=deadline)
    if plan_run.get("artifacts_sha256") != {"plan.json": sha256_file(plan_folder / "plan.json")}:
        raise ValueError("prepared spatial plan artifact binding changed")
    _check_saved_report(plan_folder, plan_run, plan, None)
    _check_deadline(deadline, "spatial extraction setup")
    protected = _protected_paths(
        plan_folder, plan["source"]["score_folder"], plan["source"]["image_root"],
        plan["model_spec"]["cache_dir"],
    )
    folder = risk_preparation._check_output(Path(output), protected)
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(plan_folder / "plan.json", folder / "plan.json")
    producer_kind = "PINNED_DINOV2_USER_LOCAL" if backbone is None else "SYNTHETIC_TEST"
    run = _spatial_run(
        folder, "extract", "RUNNING", plan=plan, artifacts={"plan.json"},
        producer_kind=producer_kind,
        extra={
            "runtime_versions": _runtime_versions(),
            "elapsed_seconds": 0.0,
            "elapsed_scope": "LIBRARY_API_CALL_BODY_EXCLUDING_PROCESS_IMPORTS",
        },
    )
    _save_report(folder, run, plan)
    stage = "model_load"
    try:
        if backbone is None:
            _check_deadline(deadline, stage)
            run["model_load_attempt_count"] = 1
            run["elapsed_seconds"] = time.monotonic() - started
            _atomic_write_json(run, folder / "run.json")
            _save_report(folder, run, plan)
            backbone = matcher.load_dinov2_correspondence_backbone(plan["model_spec"]["cache_dir"])
            run["model_load_count"] = 1
            run["elapsed_seconds"] = time.monotonic() - started
            _atomic_write_json(run, folder / "run.json")
            _save_report(folder, run, plan)
        _check_deadline(deadline, stage)

        stage = "patch_extraction"
        features, batch_sizes = [], []
        expected_bindings = [image["input_binding"] for image in plan["images"]]
        for start in range(0, len(crops), _CONFIG["batch_size"]):
            _check_deadline(deadline, stage)
            batch_crops = crops[start:start + _CONFIG["batch_size"]]
            batch_number = len(batch_sizes)
            batch_bindings = expected_bindings[start:start + len(batch_crops)]
            run["batch_attempt_count"] = run.get("batch_attempt_count", 0) + 1
            run["elapsed_seconds"] = time.monotonic() - started
            _atomic_write_json(run, folder / "run.json")
            result = matcher.extract_dinov2_patch_features(backbone, batch_crops)
            batch_features = _validate_backbone_result(result, batch_bindings, len(batch_crops))
            features.append(batch_features)
            batch_sizes.append(len(batch_crops))
            run["batch_count"] = len(batch_sizes)
            run["batch_sizes"] = list(batch_sizes)
            run["elapsed_seconds"] = time.monotonic() - started
            _atomic_write_json(run, folder / "run.json")
            _check_deadline(deadline, f"after patch batch {batch_number + 1}")

        raw_features = np.concatenate(features, axis=0)
        _check_deadline(deadline, "before token persistence")
        _assert_manifest(plan["input_manifest"], "spatial extraction")
        _assert_manifest(plan["source"]["source_input_manifest"], "native score source")
        _assert_implementation(plan["implementation_bindings"])
        with (folder / TOKEN_ARTIFACT).open("wb") as handle:
            np.savez(handle, image_ids=np.asarray(
                [image["image_id"] for image in plan["images"]], dtype=np.str_,
            ), patch_features=raw_features)
        image_ids, replayed = _token_arrays(folder / TOKEN_ARTIFACT, plan)
        if image_ids != [image["image_id"] for image in plan["images"]] or not np.array_equal(replayed, raw_features):
            raise ValueError("persisted spatial tokens differ from the raw extraction")
        _check_deadline(deadline, "after token persistence")
        run.update(
            status="COMPLETED", completed_at=_timestamp(),
            batch_count=len(batch_sizes), batch_sizes=batch_sizes,
            raw_feature_bytes=int(replayed.nbytes),
            elapsed_seconds=time.monotonic() - started,
            artifacts_sha256={
                "plan.json": sha256_file(folder / "plan.json"),
                TOKEN_ARTIFACT: sha256_file(folder / TOKEN_ARTIFACT),
            },
        )
        _atomic_write_json(run, folder / "run.json")
        _save_report(folder, run, plan, replayed)
        report = spatial_interface_report(folder)
        _check_deadline(deadline, "after artifact replay")
        run["elapsed_seconds"] = time.monotonic() - started
        _atomic_write_json(run, folder / "run.json")
        _save_report(folder, run, plan, replayed)
        _check_deadline(deadline, "after replay report persistence")
        return _check_saved_report(folder, run, plan, replayed)
    except Exception as error:
        (folder / TOKEN_ARTIFACT).unlink(missing_ok=True)
        run.update(
            status="INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
            failure_stage=stage,
            elapsed_seconds=time.monotonic() - started,
            error={"type": type(error).__name__, "message": str(error)},
            artifacts_sha256={"plan.json": sha256_file(folder / "plan.json")},
        )
        _atomic_write_json(run, folder / "run.json")
        _save_report(folder, run, plan)
        raise


def spatial_interface_report(folder) -> dict:
    """Replay a saved plan or extraction without loading any model."""
    folder = Path(folder).resolve(strict=True)
    run, plan = _load_run(folder)
    features = None
    if plan is not None:
        _assert_run_plan(run, plan)
    if run["status"] == "COMPLETED":
        if plan is None:
            raise ValueError("completed spatial output has no plan")
        _validate_plan(plan)
        _assert_implementation(run["implementation_bindings"])
        if run["stage"] == "prepare":
            if set(run["artifacts_sha256"]) != {"plan.json"}:
                raise ValueError("prepared spatial plan has unexpected artifacts")
        else:
            image_ids, features = _token_arrays(folder / TOKEN_ARTIFACT, plan)
            expected_ids = [image["image_id"] for image in plan["images"]]
            expected_batches = [min(_CONFIG["batch_size"], len(expected_ids) - start)
                                for start in range(0, len(expected_ids), _CONFIG["batch_size"])]
            synthetic = run.get("producer_kind") == "SYNTHETIC_TEST"
            if run.get("producer_kind") not in {"SYNTHETIC_TEST", "PINNED_DINOV2_USER_LOCAL"}:
                raise ValueError("spatial extraction producer kind is invalid")
            if (image_ids != expected_ids or run.get("selected_image_ids") != expected_ids
                    or run.get("planned_image_count") != len(expected_ids)
                    or run.get("batch_sizes") != expected_batches
                    or run.get("batch_attempt_count") != len(expected_batches)
                    or run.get("batch_count") != len(expected_batches)
                    or run.get("model_load_count") != (0 if synthetic else 1)
                    or run.get("model_load_attempt_count") != (0 if synthetic else 1)
                    or run.get("raw_feature_bytes") != features.nbytes):
                raise ValueError("spatial extraction metadata differs from its raw token cache")
            if run.get("training_run_admitted") is not False:
                raise ValueError("spatial extraction may not admit a training run")
    else:
        if TOKEN_ARTIFACT in run["artifacts_sha256"] or (folder / TOKEN_ARTIFACT).exists():
            raise ValueError("incomplete spatial extraction must not retain promotable tokens")
        if run.get("status") in {"FAILED", "INCOMPLETE"} and not isinstance(run.get("error"), dict):
            if run.get("stage") != "prepare" or plan is not None:
                raise ValueError("failed spatial run is missing its visible error")
    return _check_saved_report(folder, run, plan, features)


def record_spatial_interface_timeout(output, stage, seconds) -> dict:
    """Record the parent worker's timeout without touching unrecognized output."""
    if stage not in {"prepare", "extract"}:
        raise ValueError("spatial timeout stage must be prepare or extract")
    limit = 60 if stage == "prepare" else _CONFIG["max_seconds"]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0 or seconds > limit:
        raise ValueError(f"spatial timeout seconds must be positive and at most {limit}")
    folder = Path(output).absolute()
    if folder.is_symlink():
        raise ValueError("spatial timeout output may not be a symbolic link")
    if folder.exists() and not folder.is_dir():
        raise ValueError("spatial timeout output must be a directory")
    if not folder.exists():
        return _transient_timeout_report(stage, seconds)
    run_path = folder / "run.json"
    plan_path = folder / "plan.json"
    if run_path.is_file():
        run = _read_json(run_path)
        if (run.get("schema_version") != RUN_SCHEMA or run.get("pipeline_version") != PIPELINE_VERSION
                or run.get("stage") != stage):
            raise ValueError("spatial timeout output belongs to another stage or schema")
        allowed = {"run.json", "report.json", "plan.json", TOKEN_ARTIFACT}
        if any(path.name not in allowed and not _is_atomic_temp(path.name) for path in folder.iterdir()):
            raise ValueError("spatial timeout output contains unrecognized files")
        if run.get("status") not in {"RUNNING", "COMPLETED", "FAILED", "INCOMPLETE"}:
            raise ValueError("spatial timeout run status is invalid")
        plan = _read_json(plan_path) if plan_path.is_file() else None
        if plan is not None and plan.get("schema_version") != PLAN_SCHEMA:
            raise ValueError("spatial timeout output has an unrecognized plan")
        if stage == "extract":
            (folder / TOKEN_ARTIFACT).unlink(missing_ok=True)
        run.update(
            status="INCOMPLETE", timeout_seconds=seconds,
            elapsed_seconds=None,
            elapsed_scope="LIBRARY_API_CALL_BODY_EXCLUDING_PROCESS_IMPORTS",
            failure_stage="parent_worker_timeout",
            error={"type": "TimeoutError", "message": f"spatial {stage} worker exceeded {seconds:g} seconds"},
            artifacts_sha256={"plan.json": sha256_file(plan_path)} if plan_path.is_file() else {},
        )
        _atomic_write_json(run, run_path)
        return _save_report(folder, run, plan)
    entries = list(folder.iterdir())
    own_temps = all(path.name == "plan.json" or _is_atomic_temp(path.name) for path in entries)
    if not own_temps or (entries and not plan_path.is_file() and not any(_is_atomic_temp(path.name) for path in entries)):
        raise ValueError("spatial timeout output has no owned run metadata and contains unknown files")
    if not plan_path.is_file() and (not entries or all(_is_atomic_temp(path.name) for path in entries)):
        return _transient_timeout_report(stage, seconds)
    plan = _read_json(plan_path) if plan_path.is_file() else None
    if plan is not None and plan.get("schema_version") != PLAN_SCHEMA:
        raise ValueError("spatial timeout output has an unrecognized plan")
    run = {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION,
        "generated_at": _timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "stage": stage,
        "status": "INCOMPLETE",
        "config_sha256": plan.get("config_sha256") if plan else None,
        "input_manifest": plan.get("input_manifest", {}) if plan else {},
        "input_manifest_sha256": _canonical_hash(plan["input_manifest"]) if plan and plan.get("input_manifest") else None,
        "implementation_bindings": plan.get("implementation_bindings") if plan else _implementation_bindings(),
        "current_implementation_sha256": plan.get("current_implementation_sha256") if plan else _canonical_hash(_implementation_bindings()),
        "artifacts_sha256": {"plan.json": sha256_file(plan_path)} if plan_path.is_file() else {},
        "producer_kind": None,
        "training_run_admitted": False,
        "timeout_seconds": seconds,
        "elapsed_seconds": None,
        "elapsed_scope": "LIBRARY_API_CALL_BODY_EXCLUDING_PROCESS_IMPORTS",
        "failure_stage": "parent_worker_timeout",
        "error": {"type": "TimeoutError", "message": f"spatial {stage} worker exceeded {seconds:g} seconds"},
    }
    if plan is not None:
        run.update({
            "plan_sha256": sha256_file(plan_path),
            "selected_image_ids": [image["image_id"] for image in plan.get("images", [])],
            "planned_image_count": len(plan.get("images", [])),
            "model_load_attempt_count": 0,
            "model_load_count": 0,
            "batch_attempt_count": 0,
            "batch_count": 0,
            "batch_sizes": [],
            "raw_feature_bytes": 0,
        })
    _atomic_write_json(run, run_path)
    return _save_report(folder, run, plan)


def _transient_timeout_report(stage: str, seconds: float) -> dict:
    bindings = _implementation_bindings()
    run = {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION,
        "generated_at": _timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "stage": stage,
        "status": "INCOMPLETE",
        "config_sha256": None,
        "input_manifest": {},
        "input_manifest_sha256": None,
        "implementation_bindings": bindings,
        "current_implementation_sha256": _canonical_hash(bindings),
        "artifacts_sha256": {},
        "producer_kind": None,
        "training_run_admitted": False,
        "timeout_seconds": seconds,
        "failure_stage": "parent_worker_timeout",
        "error": {"type": "TimeoutError", "message": f"spatial {stage} worker exceeded {seconds:g} seconds"},
    }
    return _report(run)
