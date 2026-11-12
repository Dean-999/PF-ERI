"""Prepare and replay the frozen full-cohort raw DINO token cache."""

from __future__ import annotations

import io
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from pferi import matcher, risk, risk_preparation, spatial_interface
from pferi.data.core import sha256_file
from pferi.data.feature_cache import _safe_cache_file
from pferi.data.inventory import _is_unknown
from pferi.io import _atomic_write_json


PIPELINE_VERSION = "pferi.spatial_risk_preparation.1"
METHOD_VERSION = "pferi.dinov2_full_cohort_raw_tokens.1"
PLAN_SCHEMA = "pferi.spatial_risk_population_plan.1"
RUN_SCHEMA = "pferi.spatial_risk_population_run.1"
REPORT_SCHEMA = "pferi.spatial_risk_population_report.1"
CACHE_ARTIFACT = "patch_features.npz"
THRESHOLD = 0.22459454708274787
_EXPECTED_COUNTS = {
    "image_count": 288,
    "fit_image_count": 192,
    "tune_image_count": 96,
    "group_count": 144,
    "fit_group_count": 96,
    "tune_group_count": 48,
    "pair_count": 3840,
    "fit_pair_count": 3072,
    "tune_pair_count": 768,
    "pair_weight_total": 7392,
    "fit_image_incidence_weight": 62,
}
_MAX_SECONDS = 600
_RSS_LIMIT_BYTES = 4 * 1024**3
_OUTPUT_LIMIT_BYTES = 8 * 1024**3
_TOKEN_SHAPE = (1024, 384)
_BATCH_SIZE = 2
_IMPLEMENTATION_FILES = (
    "src/pferi/spatial_risk_preparation.py",
    "src/pferi/risk.py",
    "scripts/prepare_spatial_risk.py",
)


_root = risk_preparation._root
_canonical_hash = risk_preparation._canonical_hash
_timestamp = risk_preparation._timestamp
_read_json = risk_preparation._read_json


def _config() -> dict:
    return {
        "cohort": dict(_EXPECTED_COUNTS),
        "threshold": THRESHOLD,
        "model_id": matcher.DINOV2_MODEL_ID,
        "model_revision": matcher.DINOV2_MODEL_REVISION,
        "processor_size": [448, 448],
        "token_grid_shape": [32, 32],
        "token_shape_per_image": list(_TOKEN_SHAPE),
        "device": "cpu",
        "dtype": "float32",
        "batch_size": _BATCH_SIZE,
        "max_batches": _EXPECTED_COUNTS["image_count"] // _BATCH_SIZE,
        "raw_feature_bytes": _EXPECTED_COUNTS["image_count"] * 1024 * 384 * 4,
        "max_seconds": _MAX_SECONDS,
        "rss_limit_bytes": _RSS_LIMIT_BYTES,
        "output_limit_bytes": _OUTPUT_LIMIT_BYTES,
        "feature_pooling": "NONE",
        "feature_normalization": "NONE",
        "token_layer": "last_hidden_state_after_final_layernorm_without_cls",
        "cache_arrays": ["image_ids", "patch_features"],
        "training_run_admitted": False,
    }


def _file_binding(path: Path) -> dict:
    return {"path": str(path.resolve(strict=True)), "sha256": sha256_file(path)}


def _manifest_bindings(manifest: dict) -> dict:
    return {name: dict(value) for name, value in sorted(manifest.items())}


def _implementation_bindings() -> dict[str, str]:
    bindings = spatial_interface._implementation_bindings()
    spatial_interface._assert_implementation(bindings)
    for relative in _IMPLEMENTATION_FILES:
        path = _root() / relative
        if not path.is_file():
            raise FileNotFoundError(f"spatial risk implementation file is missing: {relative}")
        bindings[relative] = sha256_file(path)
    return dict(sorted(bindings.items()))


def _assert_implementation(bindings: object) -> None:
    if not isinstance(bindings, dict) or bindings != _implementation_bindings():
        raise ValueError("spatial risk implementation changed since preparation")


def _assert_manifest(manifest: object, label: str) -> None:
    spatial_interface._assert_manifest(manifest, label)


def _artifact_bindings(folder: Path, run: dict, *, target: bool = False) -> dict:
    names = set(run["artifacts_sha256"])
    names.update({"run.json", "report.json"})
    if not target:
        names.update({"plan.json", "plan_run.json"})
    result = {}
    for name in sorted(names):
        path = _safe_cache_file(folder, name, "population source artifact")
        result[name] = _file_binding(path)
    return result


def _dependency_roles(source_plan: dict) -> tuple[list[str], dict[str, str], dict]:
    images = source_plan.get("images")
    pairs = source_plan.get("pairs")
    if not isinstance(images, dict) or not isinstance(pairs, list):
        raise ValueError("frozen risk score plan lacks image or pair mappings")
    endpoints = set()
    roles: dict[str, str] = {}
    dependencies = {}
    groups_by_role = {"FIT": set(), "TUNE": set()}
    for image_id, image in images.items():
        if (not isinstance(image, dict) or image.get("image_id") != image_id
                or image.get("metadata_eligible") is not True):
            raise ValueError(f"frozen risk image record is invalid: {image_id}")
        role = image.get("role")
        if role not in {"FIT", "TUNE"}:
            raise ValueError(f"frozen risk image has an unsupported role: {image_id}")
        roles[image_id] = role
        groups_by_role[role].add(image.get("group_id"))
        keys = [("group", image.get("group_id")), ("identity", image.get("individual_id"))]
        encounter = image.get("encounter_id")
        if not _is_unknown(encounter):
            keys.append(("encounter", image.get("source"), encounter))
        for key in keys:
            if key[-1] is None:
                raise ValueError(f"frozen risk image lacks allocation metadata: {image_id}")
            if key in dependencies and dependencies[key] != role:
                raise ValueError(f"frozen risk dependency crosses FIT/TUNE roles: {key}")
            dependencies[key] = role
    for row in pairs:
        if not isinstance(row, dict):
            raise ValueError("frozen risk pair row is invalid")
        image_a, image_b, role = row.get("image_a"), row.get("image_b"), row.get("role")
        if image_a not in roles or image_b not in roles or role not in {"FIT", "TUNE"}:
            raise ValueError("frozen risk pair references an unknown endpoint or role")
        if roles[image_a] != role or roles[image_b] != role:
            raise ValueError("frozen risk pair crosses FIT/TUNE endpoint roles")
        endpoints.update((image_a, image_b))
    weights = [Fraction(str(row["weight"])) for row in pairs]
    incidence = {image_id: Fraction(0) for image_id, role in roles.items() if role == "FIT"}
    for row in pairs:
        if row["role"] == "FIT":
            weight = Fraction(str(row["weight"]))
            incidence[row["image_a"]] += weight
            incidence[row["image_b"]] += weight
    return sorted(endpoints), roles, {
        "group_count": len(groups_by_role["FIT"] | groups_by_role["TUNE"]),
        "fit_group_count": len(groups_by_role["FIT"]),
        "tune_group_count": len(groups_by_role["TUNE"]),
        "pair_weight_total": float(sum(weights, Fraction(0))),
        "fit_image_incidence_weight": sorted({float(value) for value in incidence.values()}),
    }


def _load_population_sources(score_folder, target_folder) -> dict:
    score_folder, score_run, source_plan, metadata_by_id = spatial_interface._score_inputs(
        Path(score_folder),
    )
    target_folder = Path(target_folder).resolve(strict=True)
    target_run = risk_preparation._load_run(target_folder, "targets", completed=True)
    if target_run.get("producer_kind") != score_run.get("producer_kind"):
        raise ValueError("frozen risk target and score producers differ")

    learning_data = risk.load_risk_learning_data(score_folder, target_folder, feature_kind="global")
    if learning_data["threshold"] != THRESHOLD:
        raise ValueError("frozen TUNE threshold differs from the declared M threshold")

    target = _read_json(target_folder / "targets.json")
    target_manifest = target_run.get("input_manifest")
    source_manifest = source_plan.get("input_manifest", {})
    if (not isinstance(source_manifest, dict)
            or source_manifest != score_run.get("input_manifest")
            or score_run.get("input_manifest_sha256") != (
                _canonical_hash(source_manifest) if source_manifest else None
            )):
        raise ValueError("frozen score source manifest differs from its run")
    _assert_manifest(source_manifest, "frozen score source")
    _assert_manifest(target_manifest, "frozen target source")

    endpoint_ids, roles, allocation_counts = _dependency_roles(source_plan)
    source_image_ids = sorted(source_plan["images"])
    role_counts = {role: sum(value == role for value in roles.values()) for role in ("FIT", "TUNE")}
    pair_roles = learning_data["roles"].tolist()
    pair_counts = {role: pair_roles.count(role) for role in ("FIT", "TUNE")}
    pair_rows = source_plan["pairs"]
    if ([row.get("pair_id") for row in pair_rows] != learning_data["pair_ids"]
            or [row.get("role") for row in pair_rows] != pair_roles
            or not np.array_equal(np.asarray([row["weight"] for row in pair_rows], dtype=np.float64),
                                  learning_data["weights"])):
        raise ValueError("frozen pair IDs, roles, or weights differ from loaded target rows")
    counts = {
        "image_count": len(endpoint_ids),
        "fit_image_count": role_counts["FIT"],
        "tune_image_count": role_counts["TUNE"],
        "group_count": allocation_counts["group_count"],
        "fit_group_count": allocation_counts["fit_group_count"],
        "tune_group_count": allocation_counts["tune_group_count"],
        "pair_count": len(learning_data["pair_ids"]),
        "fit_pair_count": pair_counts["FIT"],
        "tune_pair_count": pair_counts["TUNE"],
        "pair_weight_total": allocation_counts["pair_weight_total"],
        "fit_image_incidence_weight": allocation_counts["fit_image_incidence_weight"][0]
        if len(allocation_counts["fit_image_incidence_weight"]) == 1 else None,
    }
    expected_counts = {key: value for key, value in _EXPECTED_COUNTS.items()
                       if key not in {"pair_weight_total", "fit_image_incidence_weight"}}
    if (endpoint_ids != source_image_ids
            or any(counts[key] != value for key, value in expected_counts.items())
            or counts["pair_weight_total"] != _EXPECTED_COUNTS["pair_weight_total"]
            or counts["fit_image_incidence_weight"] != _EXPECTED_COUNTS["fit_image_incidence_weight"]
            or len(learning_data["targets"]) != _EXPECTED_COUNTS["pair_count"]
            or len(target.get("pairs", [])) != _EXPECTED_COUNTS["pair_count"]
            or target.get("threshold") != THRESHOLD):
        raise ValueError(f"frozen full-cohort counts or threshold differ: {counts}")
    if target.get("training_run_admitted") is not False:
        raise ValueError("frozen risk targets may not admit a training run")

    score_artifacts = spatial_interface._source_score_bindings(score_folder)
    score_artifacts.update(_artifact_bindings(score_folder, score_run))
    target_artifacts = _artifact_bindings(target_folder, target_run, target=True)
    return {
        "score_folder": score_folder,
        "target_folder": target_folder,
        "score_run": score_run,
        "target_run": target_run,
        "score_plan": source_plan,
        "target": target,
        "metadata_by_id": metadata_by_id,
        "roles": roles,
        "image_ids": endpoint_ids,
        "counts": counts,
        "score_artifacts": score_artifacts,
        "target_artifacts": target_artifacts,
        "score_manifest": source_manifest,
        "target_manifest": target_manifest,
    }


def _build_input_manifest(sources: dict, images: list[dict], model_spec: dict) -> dict:
    manifest = {}
    for name, binding in sources["score_artifacts"].items():
        manifest[f"score:{name}"] = binding
    for name, binding in sources["target_artifacts"].items():
        manifest[f"target:{name}"] = binding
    for prefix, source_manifest in (("score_input", sources["score_manifest"]),
                                    ("target_input", sources["target_manifest"])):
        manifest.update({f"{prefix}:{name}": binding for name, binding in source_manifest.items()})
    for image in images:
        image_id = image["image_id"]
        manifest[f"crop:{image_id}"] = {
            "path": str((sources["score_folder"] / image["crop_artifact"]).resolve(strict=True)),
            "sha256": image["crop_artifact_sha256"],
        }
        manifest[f"source_image:{image_id}"] = {
            "path": image["source_image_path"], "sha256": image["source_image_sha256"],
        }
    manifest["dinov2_config"] = model_spec["config"]
    manifest["dinov2_weights"] = model_spec["weights"]
    return _manifest_bindings(manifest)


def _make_plan(sources: dict, output: Path, deadline: float) -> dict:
    score_plan = sources["score_plan"]
    model_spec = spatial_interface._local_model_spec(score_plan.get("model_cache"))
    all_endpoints = {image_id: ["ALL_FROZEN_TARGET_ENDPOINTS"] for image_id in sources["image_ids"]}
    images = []
    for image_id in sources["image_ids"]:
        spatial_interface._check_deadline(deadline, "full-cohort crop preparation")
        item, _ = spatial_interface._crop_record(
            sources["score_folder"], score_plan, sources["metadata_by_id"], image_id,
            all_endpoints,
        )
        item.pop("source_extrema")
        item["population_selection"] = "ALL_FROZEN_TARGET_ENDPOINTS"
        item["source_role"] = sources["roles"][image_id]
        images.append(item)
    input_manifest = _build_input_manifest(sources, images, model_spec)
    implementation = _implementation_bindings()
    config = _config()
    config_sha = _canonical_hash({"population_config": config, "model_spec": model_spec})
    source_manifest_hash = _canonical_hash(sources["score_manifest"]) if sources["score_manifest"] else None
    target_manifest_hash = _canonical_hash(sources["target_manifest"]) if sources["target_manifest"] else None
    return {
        "schema_version": PLAN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION,
        "generated_at": _timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "source": {
            "score_folder": str(sources["score_folder"]),
            "target_folder": str(sources["target_folder"]),
            "image_root": str(Path(score_plan["image_root"]).resolve(strict=True)),
            "model_cache": model_spec["cache_dir"],
            "score_run_schema_version": sources["score_run"]["schema_version"],
            "score_pipeline_version": sources["score_run"]["pipeline_version"],
            "score_producer_kind": sources["score_run"]["producer_kind"],
            "target_producer_kind": sources["target_run"]["producer_kind"],
            "score_artifacts": sources["score_artifacts"],
            "target_artifacts": sources["target_artifacts"],
            "score_input_manifest": sources["score_manifest"],
            "score_input_manifest_sha256": source_manifest_hash,
            "target_input_manifest": sources["target_manifest"],
            "target_input_manifest_sha256": target_manifest_hash,
            "score_implementation_bindings": sources["score_run"]["implementation_bindings"],
            "score_current_implementation_sha256": sources["score_run"]["current_implementation_sha256"],
            "target_implementation_bindings": sources["target_run"]["implementation_bindings"],
            "target_current_implementation_sha256": sources["target_run"]["current_implementation_sha256"],
            "score_run_sha256": sha256_file(sources["score_folder"] / "run.json"),
            "target_run_sha256": sha256_file(sources["target_folder"] / "run.json"),
        },
        "prepared_plan_folder": str(output),
        "cohort": {"counts": sources["counts"], "threshold": THRESHOLD},
        "images": images,
        "model_spec": model_spec,
        "config": config,
        "config_sha256": config_sha,
        "input_manifest": input_manifest,
        "input_manifest_sha256": _canonical_hash(input_manifest),
        "implementation_bindings": implementation,
        "current_implementation_sha256": _canonical_hash(implementation),
        "training_run_admitted": False,
        "scientific_status": "NOT_EVALUATED",
    }


def _protected_paths(*paths) -> list[Path]:
    return [Path(_root()) / "local_data/history", *(Path(path) for path in paths if path is not None)]


def _check_deadline(deadline: float, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"spatial risk exceeded its {stage} deadline")


def _rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _check_resources(folder: Path | None = None) -> None:
    rss = _rss_bytes()
    if rss > _RSS_LIMIT_BYTES:
        raise MemoryError(f"cooperative RSS ceiling exceeded: {rss} > {_RSS_LIMIT_BYTES} bytes")
    if folder is not None:
        output_bytes = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
        if output_bytes > _OUTPUT_LIMIT_BYTES:
            raise OSError(f"cooperative output ceiling exceeded: {output_bytes} > {_OUTPUT_LIMIT_BYTES} bytes")


def _run_record(folder: Path, stage: str, status: str, *, plan: dict | None,
                artifacts: set[str], producer_kind: str | None = None,
                extra: dict | None = None, error: Exception | None = None,
                failure_stage: str | None = None) -> dict:
    bindings = plan["implementation_bindings"] if plan else _implementation_bindings()
    manifest = plan["input_manifest"] if plan else {}
    record = {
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
        ids = [image["image_id"] for image in plan["images"]]
        record.update({
            "plan_sha256": sha256_file(folder / "plan.json"),
            "prepared_plan_folder": plan["prepared_plan_folder"],
            "selected_image_ids": ids,
            "planned_image_count": len(ids),
            "model_load_attempt_count": 0,
            "model_load_count": 0,
            "batch_attempt_count": 0,
            "batch_count": 0,
            "batch_sizes": [],
            "raw_feature_bytes": 0,
        })
    if error is not None:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
    if failure_stage is not None:
        record["failure_stage"] = failure_stage
    if extra:
        record.update(extra)
    _write_json(folder, record, folder / "run.json")
    return record


def _output_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def _json_payload_size(value: dict) -> int:
    return len((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _write_json(folder: Path, value: dict, path: Path) -> None:
    payload_size = _json_payload_size(value)
    if _output_bytes(folder) + payload_size > _OUTPUT_LIMIT_BYTES:
        raise OSError("spatial risk metadata exceeds the cooperative output ceiling")
    _atomic_write_json(value, path)


def _report_record(run: dict, plan: dict | None, features: np.ndarray | None = None) -> dict:
    ids = [image["image_id"] for image in plan["images"]] if plan else run.get("selected_image_ids", [])
    return {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": run["pipeline_version"],
        "method_version": run["method_version"],
        "stage": run["stage"],
        "status": run["status"],
        "generated_at": run["generated_at"],
        "git_commit": run.get("git_commit"),
        "config_sha256": run.get("config_sha256"),
        "input_manifest_sha256": run.get("input_manifest_sha256"),
        "current_implementation_sha256": run.get("current_implementation_sha256"),
        "producer_kind": run.get("producer_kind"),
        "elapsed_seconds": run.get("elapsed_seconds"),
        "elapsed_scope": run.get("elapsed_scope"),
        "selected_image_ids": ids,
        "counts": {
            "image_count": len(ids),
            "pair_count": plan["cohort"]["counts"]["pair_count"] if plan else run.get("planned_pair_count", 0),
            "fit_pair_count": plan["cohort"]["counts"]["fit_pair_count"] if plan else run.get("fit_pair_count", 0),
            "tune_pair_count": plan["cohort"]["counts"]["tune_pair_count"] if plan else run.get("tune_pair_count", 0),
            "batch_count": run.get("batch_count", 0),
            "batch_attempt_count": run.get("batch_attempt_count", 0),
            "batch_sizes": run.get("batch_sizes", []),
            "model_load_attempt_count": run.get("model_load_attempt_count", 0),
            "model_load_count": run.get("model_load_count", 0),
            "raw_feature_bytes": int(features.nbytes) if features is not None else 0,
        },
        "cache_semantics": "RAW_DINOV2_PATCH_TOKENS_NOT_GROUND_TRUTH",
        "identity_group_and_target_values_are_features": False,
        "anatomy_evaluated": False,
        "utility_evaluated": False,
        "training_run_admitted": False,
        "scientific_status": (
            "MODEL_FREE_PLAN_READY" if run["stage"] == "prepare" and run["status"] == "COMPLETED"
            else "SYNTHETIC_TEST_ONLY" if run.get("producer_kind") == "SYNTHETIC_TEST"
            and run["status"] == "COMPLETED"
            else "RAW_SPATIAL_CACHE_ONLY" if run["status"] == "COMPLETED"
            else run["status"]
        ),
        **({"error": run["error"]} if run.get("error") else {}),
        **({"failure_stage": run["failure_stage"]} if run.get("failure_stage") else {}),
    }


def _save_report(folder: Path, run: dict, plan: dict | None,
                 features: np.ndarray | None = None) -> dict:
    report = _report_record(run, plan, features)
    _write_json(folder, report, folder / "report.json")
    return report


def _load_cache(path: Path, plan: dict) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        if set(cache.files) != {"image_ids", "patch_features"}:
            raise ValueError("population raw cache must contain only image_ids and patch_features")
        raw_ids, features = cache["image_ids"], cache["patch_features"]
    expected_ids = [image["image_id"] for image in plan["images"]]
    if raw_ids.ndim != 1 or raw_ids.dtype.kind != "U" or raw_ids.tolist() != expected_ids:
        raise ValueError("population cache image IDs differ from the exact sorted plan")
    if features.dtype != np.dtype("float32") or features.shape != (len(expected_ids), *_TOKEN_SHAPE):
        raise ValueError("population cache must contain finite Nx1024x384 float32 raw patch tokens")
    if not np.isfinite(features).all():
        raise ValueError("population cache patch tokens must be finite")
    return expected_ids, features


def _validate_plan(plan: dict, *, deadline: float | None = None) -> dict:
    if (plan.get("schema_version") != PLAN_SCHEMA or plan.get("pipeline_version") != PIPELINE_VERSION
            or plan.get("method_version") != METHOD_VERSION or plan.get("config") != _config()):
        raise ValueError("spatial risk plan schema or fixed configuration mismatch")
    implementation = plan.get("implementation_bindings")
    if plan.get("current_implementation_sha256") != _canonical_hash(implementation):
        raise ValueError("spatial risk implementation fingerprint mismatch")
    _assert_implementation(implementation)
    if plan.get("input_manifest_sha256") != _canonical_hash(plan.get("input_manifest")):
        raise ValueError("spatial risk input manifest fingerprint mismatch")
    _assert_manifest(plan["input_manifest"], "spatial risk plan")
    if plan.get("training_run_admitted") is not False:
        raise ValueError("spatial risk plan may not admit a training run")

    source = plan.get("source")
    if not isinstance(source, dict):
        raise ValueError("spatial risk plan source binding is missing")
    sources = _load_population_sources(source["score_folder"], source["target_folder"])
    expected_source = {
        "score_folder": str(sources["score_folder"]),
        "target_folder": str(sources["target_folder"]),
        "score_run_schema_version": sources["score_run"]["schema_version"],
        "score_pipeline_version": sources["score_run"]["pipeline_version"],
        "score_producer_kind": sources["score_run"]["producer_kind"],
        "target_producer_kind": sources["target_run"]["producer_kind"],
        "score_artifacts": sources["score_artifacts"],
        "target_artifacts": sources["target_artifacts"],
        "score_input_manifest": sources["score_manifest"],
        "score_input_manifest_sha256": _canonical_hash(sources["score_manifest"]) if sources["score_manifest"] else None,
        "target_input_manifest": sources["target_manifest"],
        "target_input_manifest_sha256": _canonical_hash(sources["target_manifest"]) if sources["target_manifest"] else None,
        "score_implementation_bindings": sources["score_run"]["implementation_bindings"],
        "score_current_implementation_sha256": sources["score_run"]["current_implementation_sha256"],
        "target_implementation_bindings": sources["target_run"]["implementation_bindings"],
        "target_current_implementation_sha256": sources["target_run"]["current_implementation_sha256"],
        "score_run_sha256": sha256_file(sources["score_folder"] / "run.json"),
        "target_run_sha256": sha256_file(sources["target_folder"] / "run.json"),
    }
    if any(source.get(key) != value for key, value in expected_source.items()):
        raise ValueError("spatial risk source score or target provenance changed")
    if plan.get("cohort") != {"counts": sources["counts"], "threshold": THRESHOLD}:
        raise ValueError("spatial risk cohort or frozen threshold changed")

    score_plan = sources["score_plan"]
    model_spec = spatial_interface._local_model_spec(score_plan.get("model_cache"))
    if plan.get("model_spec") != model_spec:
        raise ValueError("pinned DINOv2 config or weights binding changed")
    expected_config_hash = _canonical_hash({"population_config": _config(), "model_spec": model_spec})
    if plan.get("config_sha256") != expected_config_hash:
        raise ValueError("spatial risk config fingerprint mismatch")
    if str(Path(score_plan["image_root"]).resolve(strict=True)) != source.get("image_root"):
        raise ValueError("spatial risk native image root changed")
    if model_spec["cache_dir"] != source.get("model_cache"):
        raise ValueError("spatial risk model cache path changed")

    images = plan.get("images")
    if not isinstance(images, list) or [row.get("image_id") for row in images] != sources["image_ids"]:
        raise ValueError("spatial risk endpoint IDs or order differ from frozen target rows")
    all_endpoints = {image_id: ["ALL_FROZEN_TARGET_ENDPOINTS"] for image_id in sources["image_ids"]}
    for image_id, saved in zip(sources["image_ids"], images):
        if deadline is not None:
            _check_deadline(deadline, "source and crop replay")
        current, crop = spatial_interface._crop_record(
            sources["score_folder"], score_plan, sources["metadata_by_id"], image_id,
            all_endpoints,
        )
        current.pop("source_extrema")
        current["population_selection"] = "ALL_FROZEN_TARGET_ENDPOINTS"
        current["source_role"] = sources["roles"][image_id]
        if current != saved:
            raise ValueError(f"spatial risk native crop or coordinate binding changed: {image_id}")
        del crop
    expected_manifest = _build_input_manifest(sources, images, model_spec)
    if plan.get("input_manifest") != expected_manifest:
        raise ValueError("spatial risk input manifest differs from current frozen source artifacts")
    prepared_path = Path(plan.get("prepared_plan_folder", ""))
    if not prepared_path.is_absolute():
        raise ValueError("spatial risk prepared plan path is invalid")
    return sources


def _check_saved_report(folder: Path, run: dict, plan: dict | None,
                        features: np.ndarray | None) -> dict:
    expected = _report_record(run, plan, features)
    if not (folder / "report.json").is_file() or _read_json(folder / "report.json") != expected:
        raise ValueError("spatial risk report differs from its saved run and cache")
    return expected


def _load_run(folder: Path) -> tuple[dict, dict | None]:
    if Path(folder).is_symlink():
        raise ValueError("spatial risk output may not be a symbolic link")
    folder = Path(folder).resolve(strict=True)
    run = _read_json(folder / "run.json")
    if run.get("schema_version") != RUN_SCHEMA or run.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("spatial risk run schema or pipeline version mismatch")
    if run.get("stage") not in {"prepare", "extract"} or run.get("status") not in {
        "RUNNING", "COMPLETED", "FAILED", "INCOMPLETE",
    }:
        raise ValueError("spatial risk run stage or status is invalid")
    if run["status"] == "RUNNING":
        raise ValueError("spatial risk run is still RUNNING")
    manifest, bindings, artifacts = run.get("input_manifest"), run.get("implementation_bindings"), run.get("artifacts_sha256")
    if (not isinstance(manifest, dict)
            or run.get("input_manifest_sha256") != (_canonical_hash(manifest) if manifest else None)
            or not isinstance(bindings, dict)
            or run.get("current_implementation_sha256") != _canonical_hash(bindings)
            or not isinstance(artifacts, dict)):
        raise ValueError("spatial risk run provenance is malformed")
    plan = _read_json(folder / "plan.json") if (folder / "plan.json").is_file() else None
    expected_artifacts = {"plan.json"} if plan is not None else set()
    if run["stage"] == "extract" and run["status"] == "COMPLETED":
        expected_artifacts.add(CACHE_ARTIFACT)
    if set(artifacts) != expected_artifacts:
        raise ValueError("spatial risk run artifacts are incomplete or promotable after failure")
    for name, digest in artifacts.items():
        path = _safe_cache_file(folder, name, "spatial risk")
        if sha256_file(path) != digest:
            raise ValueError(f"spatial risk artifact changed: {name}")
    allowed = {"plan.json", "run.json", "report.json", CACHE_ARTIFACT}
    if any(path.name not in allowed and not _is_atomic_temp(path.name) for path in folder.iterdir()):
        raise ValueError("spatial risk output contains unknown files")
    if (run["status"] in {"FAILED", "INCOMPLETE"}
            and not isinstance(run.get("error"), dict)):
        raise ValueError("failed spatial risk run is missing visible failure metadata")
    if plan is not None:
        if (run.get("plan_sha256") != sha256_file(folder / "plan.json")
                or run.get("method_version") != METHOD_VERSION
                or run.get("config_sha256") != plan.get("config_sha256")):
            raise ValueError("spatial risk run plan binding mismatch")
    elif run.get("status") == "COMPLETED":
        raise ValueError("completed spatial risk run has no plan")
    return run, plan


def _is_atomic_temp(name: str) -> bool:
    return (name.startswith((".plan.json.", ".run.json.", ".report.json.", f".{CACHE_ARTIFACT}."))
            and name.endswith(".tmp"))


def _assert_run_plan(run: dict, plan: dict) -> None:
    ids = [image["image_id"] for image in plan["images"]]
    if (run.get("method_version") != plan.get("method_version")
            or run.get("config_sha256") != plan.get("config_sha256")
            or run.get("input_manifest") != plan.get("input_manifest")
            or run.get("input_manifest_sha256") != plan.get("input_manifest_sha256")
            or run.get("implementation_bindings") != plan.get("implementation_bindings")
            or run.get("current_implementation_sha256") != plan.get("current_implementation_sha256")
            or run.get("selected_image_ids") != ids
            or run.get("training_run_admitted") is not False
            or plan.get("training_run_admitted") is not False):
        raise ValueError("spatial risk run bindings differ from its exact plan")


def prepare_spatial_risk(scores, targets, output) -> dict:
    """Bind every frozen target endpoint and native crop without a model."""
    started = time.monotonic()
    deadline = started + 60
    score_folder = Path(scores).resolve(strict=True)
    target_folder = Path(targets).resolve(strict=True)
    output_path = risk_preparation._check_output(
        Path(output), _protected_paths(score_folder, target_folder),
    )
    sources = _load_population_sources(score_folder, target_folder)
    spatial_interface._assert_manifest(sources["score_manifest"], "frozen score source")
    spatial_interface._assert_manifest(sources["target_manifest"], "frozen target source")
    source_plan = sources["score_plan"]
    protected = _protected_paths(
        score_folder, target_folder, source_plan["image_root"], source_plan.get("model_cache"),
    )
    output_path = risk_preparation._check_output(output_path, protected)
    plan = _make_plan(sources, output_path, deadline)
    _check_deadline(deadline, "model-free plan preparation")
    _check_resources()
    if _json_payload_size(plan) > _OUTPUT_LIMIT_BYTES:
        raise OSError("spatial risk plan exceeds the cooperative output ceiling")
    output_path.mkdir(parents=True, exist_ok=False)
    try:
        _check_resources(output_path)
        _write_json(output_path, plan, output_path / "plan.json")
        run = _run_record(
            output_path, "prepare", "COMPLETED", plan=plan, artifacts={"plan.json"},
            extra={"elapsed_seconds": time.monotonic() - started,
                   "elapsed_scope": "LIBRARY_API_CALL_BODY_EXCLUDING_PROCESS_IMPORTS"},
        )
        _save_report(output_path, run, plan)
        _check_resources(output_path)
        return spatial_risk_preparation_report(output_path)
    except Exception as error:
        if (output_path / "plan.json").is_file():
            try:
                run = _run_record(
                    output_path, "prepare", "INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
                    plan=plan, artifacts={"plan.json"}, error=error, failure_stage="plan_persistence",
                    extra={"elapsed_seconds": time.monotonic() - started,
                           "elapsed_scope": "LIBRARY_API_CALL_BODY_EXCLUDING_PROCESS_IMPORTS"},
                )
                _save_report(output_path, run, plan)
            except Exception as record_error:
                raise error from record_error
        raise


def _write_cache(folder: Path, image_ids: list[str], features: np.ndarray) -> None:
    payload = io.BytesIO()
    np.savez(payload, image_ids=np.asarray(image_ids, dtype=np.str_), patch_features=features)
    view = payload.getbuffer()
    try:
        if _output_bytes(folder) + view.nbytes > _OUTPUT_LIMIT_BYTES:
            raise OSError("raw spatial cache would exceed the cooperative output ceiling")
        _check_resources(folder)
        descriptor, name = tempfile.mkstemp(prefix=f".{CACHE_ARTIFACT}.", suffix=".tmp", dir=folder)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                if handle.write(view) != view.nbytes:
                    raise OSError("incomplete raw spatial cache write")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, folder / CACHE_ARTIFACT)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    finally:
        view.release()
        payload.close()


def extract_spatial_risk(plan, output, *, backbone=None) -> dict:
    """Extract a user-local full-cohort raw cache under fixed resource limits."""
    started = time.monotonic()
    deadline = started + _MAX_SECONDS
    plan_folder = Path(plan)
    if plan_folder.is_symlink():
        raise ValueError("spatial risk plan may not be a symbolic link")
    plan_folder = plan_folder.resolve(strict=True)
    plan_run, plan_data = _load_run(plan_folder)
    if plan_run.get("stage") != "prepare" or plan_run.get("status") != "COMPLETED" or plan_data is None:
        raise ValueError("spatial risk extraction requires a completed prepared plan")
    _assert_run_plan(plan_run, plan_data)
    if plan_run.get("artifacts_sha256") != {"plan.json": sha256_file(plan_folder / "plan.json")}:
        raise ValueError("prepared spatial risk plan artifact binding changed")
    source_plan_folder = Path(plan_data["prepared_plan_folder"]).resolve(strict=True)
    if source_plan_folder != plan_folder:
        raise ValueError("spatial risk plan path differs from its preparation receipt")
    sources = _validate_plan(plan_data, deadline=deadline)
    if _check_saved_report(plan_folder, plan_run, plan_data, None) is None:
        raise AssertionError("prepared spatial risk report replay failed")
    _check_deadline(deadline, "full-cohort extraction setup")
    protected = _protected_paths(
        plan_folder, plan_data["source"]["score_folder"], plan_data["source"]["target_folder"],
        plan_data["source"]["image_root"], plan_data["source"]["model_cache"],
    )
    output_folder = risk_preparation._check_output(Path(output), protected)
    output_folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(plan_folder / "plan.json", output_folder / "plan.json")
    producer_kind = "PINNED_DINOV2_USER_LOCAL" if backbone is None else "SYNTHETIC_TEST"
    run = _run_record(
        output_folder, "extract", "RUNNING", plan=plan_data, artifacts={"plan.json"},
        producer_kind=producer_kind,
        extra={"runtime_versions": spatial_interface._runtime_versions(),
               "elapsed_seconds": 0.0,
            "elapsed_scope": "LIBRARY_API_CALL_BODY_EXCLUDING_PROCESS_IMPORTS"},
    )
    _save_report(output_folder, run, plan_data)
    stage = "model_load"
    try:
        _check_resources(output_folder)
        if backbone is None:
            _check_deadline(deadline, stage)
            run["model_load_attempt_count"] = 1
            run["elapsed_seconds"] = time.monotonic() - started
            _write_json(output_folder, run, output_folder / "run.json")
            _save_report(output_folder, run, plan_data)
            backbone = matcher.load_dinov2_correspondence_backbone(plan_data["source"]["model_cache"])
            run["model_load_count"] = 1
            run["elapsed_seconds"] = time.monotonic() - started
            _write_json(output_folder, run, output_folder / "run.json")
            _save_report(output_folder, run, plan_data)
        _check_deadline(deadline, stage)

        stage = "patch_extraction"
        image_ids = [row["image_id"] for row in plan_data["images"]]
        features = np.empty((len(image_ids), *_TOKEN_SHAPE), dtype=np.float32)
        expected_bindings = [row["input_binding"] for row in plan_data["images"]]
        batch_sizes = []
        for start in range(0, len(image_ids), _BATCH_SIZE):
            _check_deadline(deadline, stage)
            batch_ids = image_ids[start:start + _BATCH_SIZE]
            crops = []
            for image_id in batch_ids:
                row = plan_data["images"][start + len(crops)]
                current, crop = spatial_interface._crop_record(
                    sources["score_folder"], sources["score_plan"], sources["metadata_by_id"],
                    image_id, {image_id: ["ALL_FROZEN_TARGET_ENDPOINTS"]},
                )
                current.pop("source_extrema")
                current["population_selection"] = "ALL_FROZEN_TARGET_ENDPOINTS"
                current["source_role"] = sources["roles"][image_id]
                if current != row:
                    raise ValueError(f"spatial risk native crop changed during extraction: {image_id}")
                crops.append(crop)
            _check_deadline(deadline, stage)
            run["batch_attempt_count"] += 1
            run["elapsed_seconds"] = time.monotonic() - started
            _write_json(output_folder, run, output_folder / "run.json")
            _save_report(output_folder, run, plan_data)
            result = matcher.extract_dinov2_patch_features(backbone, crops)
            batch_features = spatial_interface._validate_backbone_result(
                result, expected_bindings[start:start + len(batch_ids)], len(batch_ids),
            )
            features[start:start + len(batch_ids)] = batch_features
            batch_sizes.append(len(batch_ids))
            run.update(batch_count=len(batch_sizes), batch_sizes=list(batch_sizes),
                       elapsed_seconds=time.monotonic() - started)
            _write_json(output_folder, run, output_folder / "run.json")
            _check_deadline(deadline, f"after patch batch {len(batch_sizes)}")
            _check_resources(output_folder)

        _check_deadline(deadline, "before raw cache persistence")
        _assert_manifest(plan_data["input_manifest"], "spatial risk extraction")
        _assert_implementation(plan_data["implementation_bindings"])
        _write_cache(output_folder, image_ids, features)
        cached_ids, replayed = _load_cache(output_folder / CACHE_ARTIFACT, plan_data)
        if cached_ids != image_ids or not np.array_equal(replayed, features):
            raise ValueError("persisted population cache differs from extracted raw tokens")
        _check_resources(output_folder)
        run.update(
            status="COMPLETED", completed_at=_timestamp(),
            raw_feature_bytes=int(replayed.nbytes), elapsed_seconds=time.monotonic() - started,
            artifacts_sha256={
                "plan.json": sha256_file(output_folder / "plan.json"),
                CACHE_ARTIFACT: sha256_file(output_folder / CACHE_ARTIFACT),
            },
        )
        _write_json(output_folder, run, output_folder / "run.json")
        _save_report(output_folder, run, plan_data, replayed)
        report = spatial_risk_preparation_report(output_folder)
        _check_deadline(deadline, "after raw cache replay")
        run["elapsed_seconds"] = time.monotonic() - started
        _write_json(output_folder, run, output_folder / "run.json")
        _save_report(output_folder, run, plan_data, replayed)
        _check_deadline(deadline, "after final report persistence")
        return _check_saved_report(output_folder, run, plan_data, replayed)
    except Exception as error:
        (output_folder / CACHE_ARTIFACT).unlink(missing_ok=True)
        for path in output_folder.glob(f".{CACHE_ARTIFACT}.*.tmp"):
            path.unlink(missing_ok=True)
        run.update(
            status="INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
            failure_stage=stage, elapsed_seconds=time.monotonic() - started,
            error={"type": type(error).__name__, "message": str(error)},
            artifacts_sha256={"plan.json": sha256_file(output_folder / "plan.json")},
        )
        _write_json(output_folder, run, output_folder / "run.json")
        _save_report(output_folder, run, plan_data)
        raise


def spatial_risk_preparation_report(folder) -> dict:
    """Replay the exact saved population plan or raw-token cache without a model."""
    deadline = time.monotonic() + 60
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError("spatial risk output may not be a symbolic link")
    folder = folder.resolve(strict=True)
    run, plan = _load_run(folder)
    features = None
    if plan is not None:
        _assert_run_plan(run, plan)
        if plan.get("prepared_plan_folder") != str(folder):
            if run["stage"] != "extract":
                raise ValueError("spatial risk preparation plan folder binding changed")
            source_plan_folder = Path(plan["prepared_plan_folder"]).resolve(strict=True)
            source_run, source_plan = _load_run(source_plan_folder)
            if (source_run.get("stage") != "prepare" or source_run.get("status") != "COMPLETED"
                    or source_plan != plan or source_run.get("plan_sha256") != sha256_file(folder / "plan.json")):
                raise ValueError("raw cache is not bound to the exact prepared plan")
            _assert_run_plan(source_run, source_plan)
            _check_saved_report(source_plan_folder, source_run, source_plan, None)
        _validate_plan(plan, deadline=deadline)
        _assert_implementation(run["implementation_bindings"])
        if run["status"] == "COMPLETED":
            if run["stage"] == "prepare":
                if set(run["artifacts_sha256"]) != {"plan.json"}:
                    raise ValueError("prepared population plan has unexpected artifacts")
            else:
                ids, features = _load_cache(folder / CACHE_ARTIFACT, plan)
                expected_ids = [image["image_id"] for image in plan["images"]]
                expected_batches = [min(_BATCH_SIZE, len(expected_ids) - start)
                                    for start in range(0, len(expected_ids), _BATCH_SIZE)]
                synthetic = run.get("producer_kind") == "SYNTHETIC_TEST"
                if run.get("producer_kind") not in {"SYNTHETIC_TEST", "PINNED_DINOV2_USER_LOCAL"}:
                    raise ValueError("population cache producer kind is invalid")
                if (ids != expected_ids or run.get("selected_image_ids") != expected_ids
                        or run.get("planned_image_count") != len(expected_ids)
                        or run.get("batch_sizes") != expected_batches
                        or run.get("batch_attempt_count") != len(expected_batches)
                        or run.get("batch_count") != len(expected_batches)
                        or run.get("model_load_attempt_count") != (0 if synthetic else 1)
                        or run.get("model_load_count") != (0 if synthetic else 1)
                        or run.get("raw_feature_bytes") != features.nbytes):
                    raise ValueError("population cache run metadata differs from its raw token cache")
                if run.get("training_run_admitted") is not False:
                    raise ValueError("population cache may not admit training")
        elif CACHE_ARTIFACT in run["artifacts_sha256"] or (folder / CACHE_ARTIFACT).exists():
            raise ValueError("failed or incomplete population run must not retain promotable tokens")
        elif run["status"] in {"FAILED", "INCOMPLETE"} and not isinstance(run.get("error"), dict):
            raise ValueError("failed population run is missing visible failure metadata")
    if time.monotonic() >= deadline:
        raise TimeoutError("spatial risk report replay exceeded its cooperative 60-second deadline")
    _check_resources(folder)
    return _check_saved_report(folder, run, plan, features)


def record_spatial_risk_timeout(output, stage, seconds) -> dict:
    """Mark a parent-worker timeout and discard any unpromotable partial cache."""
    limits = {"prepare": 60, "extract": _MAX_SECONDS}
    if stage not in limits or seconds != limits[stage]:
        raise ValueError("spatial risk timeout stage or limit is invalid")
    folder = Path(output)
    if not folder.exists() and not folder.is_symlink():
        return {
            "schema_version": REPORT_SCHEMA, "stage": stage, "status": "INCOMPLETE",
            "scientific_status": "INCOMPLETE", "report_path": None,
            "error": {"type": "TimeoutError", "message": f"worker exceeded {seconds} seconds"},
        }
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("spatial risk timeout output is not a regular directory")
    allowed = {"plan.json", "run.json", "report.json", CACHE_ARTIFACT}
    if any(path.name not in allowed and not _is_atomic_temp(path.name) for path in folder.iterdir()):
        raise ValueError("spatial risk timeout output contains unknown files")
    for path in folder.glob(f".{CACHE_ARTIFACT}.*.tmp"):
        path.unlink(missing_ok=True)
    for path in folder.iterdir():
        if path.is_file() and _is_atomic_temp(path.name):
            path.unlink(missing_ok=True)
    (folder / CACHE_ARTIFACT).unlink(missing_ok=True)
    plan = _read_json(folder / "plan.json") if (folder / "plan.json").is_file() else None
    previous = _read_json(folder / "run.json") if (folder / "run.json").is_file() else {}
    if not isinstance(previous, dict):
        raise ValueError("spatial risk timeout run metadata is invalid")
    error = TimeoutError(f"worker exceeded {seconds} seconds")
    if plan is not None:
        run = _run_record(
            folder, stage, "INCOMPLETE", plan=plan, artifacts={"plan.json"},
            producer_kind=previous.get("producer_kind"), error=error,
            failure_stage=previous.get("failure_stage", stage),
            extra={key: value for key, value in previous.items() if key in {
                "runtime_versions", "elapsed_seconds", "elapsed_scope", "batch_attempt_count",
                "batch_count", "batch_sizes", "model_load_count", "model_load_attempt_count",
                "raw_feature_bytes",
            }},
        )
        _save_report(folder, run, plan)
        return _report_record(run, plan)
    record = {
        "schema_version": RUN_SCHEMA, "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION, "generated_at": _timestamp(),
        "git_commit": risk_preparation._git_commit(_root()), "stage": stage,
        "status": "INCOMPLETE", "config_sha256": None, "input_manifest": {},
        "input_manifest_sha256": None, "implementation_bindings": _implementation_bindings(),
        "current_implementation_sha256": None, "artifacts_sha256": {},
        "producer_kind": None, "training_run_admitted": False,
        "error": {"type": type(error).__name__, "message": str(error)},
        "failure_stage": stage,
    }
    record["current_implementation_sha256"] = _canonical_hash(record["implementation_bindings"])
    _write_json(folder, record, folder / "run.json")
    _save_report(folder, record, None)
    return _report_record(record, None)
