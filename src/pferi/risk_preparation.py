"""Persist development-only risk data, scores, targets, and replayable reports."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from pferi import matcher
from pferi.data import feature_cache, risk
from pferi.data.core import sha256_file, source_path
from pferi.data.review_materials import _crop_image
from pferi.io import _atomic_write_json


PIPELINE_VERSION = "pferi.risk_preparation.1"
RUN_SCHEMA = "pferi.risk_preparation_run.1"
REPORT_SCHEMA = "pferi.risk_preparation_report.1"
IMPLEMENTATION_FILES = (
    "src/pferi/risk_preparation.py",
    "src/pferi/data/risk.py",
    "scripts/prepare_risk.py",
    "src/pferi/data/core.py",
    "src/pferi/data/inventory.py",
    "src/pferi/data/review_materials.py",
    "src/pferi/matcher.py",
    "src/pferi/mask_qa/qa.py",
    "src/pferi/io.py",
)
_ARTIFACTS = {
    "catalog": {"catalog.json"},
    "nominate": {"selection.json", "nomination.json"},
    "prepare": {"plan.json"},
    "extract": {"plan.json", "plan_run.json", "image_metadata.json", "scores.json", "features.npz"},
    "targets": {"targets.json"},
}
_SCORE_PRODUCERS = {"SYNTHETIC_TEST", "PINNED_MIEWID_USER_LOCAL"}


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_commit(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
        text=True, check=True,
    )
    return result.stdout.strip()


def _implementation_bindings(root: Path) -> dict[str, str]:
    bindings = {}
    for relative in IMPLEMENTATION_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"risk implementation file is missing: {relative}")
        bindings[relative] = sha256_file(path)
    return bindings


def _assert_implementation(run: dict, root: Path) -> None:
    expected = run.get("implementation_bindings")
    if not isinstance(expected, dict) or expected != _implementation_bindings(root):
        raise ValueError("risk plan implementation changed since preparation")


def _assert_manifest_current(input_manifest: dict) -> None:
    changed = []
    for name, binding in input_manifest.items():
        if (not isinstance(binding, dict) or not isinstance(binding.get("path"), str)
                or not isinstance(binding.get("sha256"), str)):
            raise ValueError(f"risk input manifest binding is invalid: {name}")
        if sha256_file(Path(binding["path"])) != binding["sha256"]:
            changed.append(name)
    if changed:
        raise ValueError(f"risk plan inputs changed: {sorted(changed)}")


def _assert_plan_images(plan: dict) -> None:
    root = Path(plan["image_root"])
    for image_id, image in plan["images"].items():
        if image.get("image_id") != image_id or image.get("metadata_eligible") is not True:
            raise ValueError(f"risk plan image binding is invalid: {image_id}")
        path = root / source_path(image["source_path"])
        if sha256_file(path) != image["source_image_sha256"]:
            raise ValueError(f"risk source image changed: {image_id}")
        mask_text = image.get("mask_text")
        if not isinstance(mask_text, str) or hashlib.sha256(mask_text.encode("utf-8")).hexdigest() != image["mask_sha256"]:
            raise ValueError(f"risk source mask changed: {image_id}")


def _check_output(output: Path, protected: list[Path]) -> Path:
    output = Path(output).absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"risk output folder already exists: {output}")
    target = output.resolve()
    for root in protected:
        root = root.resolve()
        if target == root or root in target.parents:
            raise ValueError(f"risk output folder may not be inside protected input tree {root}")
    return target


def _config_sha(input_manifest: dict) -> str | None:
    binding = input_manifest.get("resources_config")
    return binding.get("sha256") if isinstance(binding, dict) else None


def _write_run(folder: Path, stage: str, status: str, artifacts: set[str], *,
               input_manifest: dict | None = None, implementation_bindings: dict | None = None,
               config_sha256: str | None = None, error: dict | None = None,
               extra: dict | None = None) -> dict:
    root = _root()
    input_manifest = input_manifest or {}
    implementation_bindings = implementation_bindings or _implementation_bindings(root)
    run = {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": _timestamp(),
        "git_commit": _git_commit(root),
        "stage": stage,
        "status": status,
        "config_sha256": config_sha256 if config_sha256 is not None else _config_sha(input_manifest),
        "input_manifest": input_manifest,
        "input_manifest_sha256": _canonical_hash(input_manifest) if input_manifest else None,
        "implementation_bindings": implementation_bindings,
        "current_implementation_sha256": _canonical_hash(implementation_bindings),
        "artifacts_sha256": {
            name: sha256_file(folder / name) for name in sorted(artifacts)
            if (folder / name).is_file()
        },
        "training_run_admitted": False,
    }
    if error is not None:
        run["error"] = error
    if extra:
        run.update(extra)
    _atomic_write_json(run, folder / "run.json")
    return run


def _report(folder: Path, run: dict) -> dict:
    stage, status = run["stage"], run["status"]
    report = {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": run.get("pipeline_version"),
        "stage": stage,
        "status": status,
        "generated_at": run.get("generated_at"),
        "git_commit": run.get("git_commit"),
        "config_sha256": run.get("config_sha256"),
        "input_manifest_sha256": run.get("input_manifest_sha256"),
        "current_implementation_sha256": run.get("current_implementation_sha256"),
        "training_run_admitted": False,
        "scientific_status": "NOT_EVALUATED",
    }
    if stage == "catalog" and status == "COMPLETED":
        catalog = _read_json(folder / "catalog.json")
        report["counts"] = catalog["counts"]
        report["roles_assigned"] = False
    elif stage == "nominate" and status == "COMPLETED":
        nomination = _read_json(folder / "nomination.json")
        report["counts"] = nomination["counts"]
        report["counts_by_role"] = nomination["counts_by_role"]
        report["source_scope"] = nomination["scope"]
        report["real_scores"] = "NOT_EXTRACTED"
        report["independent_test_certified"] = False
    elif stage == "prepare" and status == "COMPLETED":
        plan = _read_json(folder / "plan.json")
        report["counts"] = {
            "image_count": len(plan["images"]),
            "pair_count": len(plan["pairs"]),
            "fit_pair_count": sum(pair["role"] == "FIT" for pair in plan["pairs"]),
            "tune_pair_count": sum(pair["role"] == "TUNE" for pair in plan["pairs"]),
        }
        report["source_scope"] = plan["source_scope"]
    elif stage == "extract":
        plan_path = folder / "plan.json"
        counts = {"planned_image_count": None, "planned_pair_count": None,
                  "scored_image_count": None, "scored_pair_count": None}
        if status == "COMPLETED":
            plan = _read_json(plan_path)
            counts.update(planned_image_count=len(plan["images"]), planned_pair_count=len(plan["pairs"]))
        else:
            counts.update(
                planned_image_count=run.get("planned_image_count"),
                planned_pair_count=run.get("planned_pair_count"),
            )
        if status == "COMPLETED":
            scores = _read_json(folder / "scores.json")["pairs"]
            images = _read_json(folder / "image_metadata.json")["images"]
            counts.update(
                scored_image_count=len(images), scored_pair_count=len(scores),
                fit_pair_count=sum(pair["role"] == "FIT" for pair in scores),
                tune_pair_count=sum(pair["role"] == "TUNE" for pair in scores),
            )
        report["counts"] = counts
        report["producer_kind"] = run.get("producer_kind")
        report["risk_targets"] = "NOT_DERIVED"
        if status == "COMPLETED":
            report["source_scope"] = _read_json(folder / "plan.json")["source_scope"]
        if status != "COMPLETED" and run.get("error") is not None:
            report["error"] = run["error"]
    elif stage == "targets" and status == "COMPLETED":
        targets = _read_json(folder / "targets.json")
        report["threshold"] = targets["threshold"]
        report["threshold_method"] = targets["threshold_method"]
        report["tune_weighted_error"] = targets["tune_weighted_error"]
        report["counts"] = targets["counts"]
        report["target_status"] = targets["target_status"]
        report["cal_test_evaluation"] = "NOT_EVALUATED"
    else:
        report["counts"] = {
            "planned_image_count": None, "planned_pair_count": None,
            "scored_image_count": None, "scored_pair_count": None,
        }
        if run.get("error") is not None:
            report["error"] = run["error"]
    if run.get("failure_stage") is not None:
        report["failure_stage"] = run["failure_stage"]
    return report


def _save_report(folder: Path, run: dict) -> dict:
    report = _report(folder, run)
    _atomic_write_json(report, folder / "report.json")
    return report


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"risk artifact must be a JSON object: {path}")
    return value


def _crop_artifact(image_id: str) -> str:
    return f"crops/{hashlib.sha256(image_id.encode('utf-8')).hexdigest()}.png"


def _extract_artifact_names(folder: Path) -> set[str]:
    names = set(_ARTIFACTS["extract"])
    metadata_path = folder / "image_metadata.json"
    if metadata_path.is_file():
        records = _read_json(metadata_path).get("images")
        if not isinstance(records, list):
            raise ValueError("risk image metadata must contain an image list")
        for record in records:
            if not isinstance(record, dict) or record.get("crop_artifact") != _crop_artifact(record.get("image_id", "")):
                raise ValueError("risk crop artifact path differs from its image ID")
            names.add(record["crop_artifact"])
    return names


def _load_run(folder: Path, stage: str | None = None, *, completed: bool = False) -> dict:
    folder = Path(folder).resolve(strict=True)
    run = _read_json(folder / "run.json")
    if run.get("schema_version") != RUN_SCHEMA or run.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("risk run schema or pipeline version mismatch")
    if stage is not None and run.get("stage") != stage:
        raise ValueError(f"risk run must be stage {stage!r}")
    if run.get("status") not in {"RUNNING", "COMPLETED", "FAILED", "INCOMPLETE"}:
        raise ValueError("risk run status is invalid")
    if completed and run["status"] != "COMPLETED":
        raise ValueError(f"risk {run.get('stage')} run is not COMPLETED")
    manifest = run.get("input_manifest")
    bindings = run.get("implementation_bindings")
    if (not isinstance(manifest, dict)
            or run.get("input_manifest_sha256") != (_canonical_hash(manifest) if manifest else None)):
        raise ValueError("risk run input manifest fingerprint mismatch")
    if (not isinstance(bindings, dict)
            or run.get("current_implementation_sha256") != _canonical_hash(bindings)):
        raise ValueError("risk run implementation fingerprint mismatch")
    artifacts = run.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("risk run artifact hashes are missing")
    expected = (_extract_artifact_names(folder) if run.get("stage") == "extract"
                else _ARTIFACTS.get(run.get("stage"), set()))
    if run.get("status") == "COMPLETED" and set(artifacts) != expected:
        raise ValueError("completed risk run artifacts are incomplete or unexpected")
    for name, expected in artifacts.items():
        path = feature_cache._safe_cache_file(folder, name, "risk")
        if sha256_file(path) != expected:
            raise ValueError(f"risk artifact changed: {name}")
    report = _report(folder, run)
    if not (folder / "report.json").is_file() or _read_json(folder / "report.json") != report:
        raise ValueError("risk report differs from its saved run and artifacts")
    return run


def write_risk_catalog(config, output) -> dict:
    """Write a metadata-only catalog without roles, crops, or model calls."""
    catalog = risk.build_risk_catalog(Path(config))
    manifest = catalog["input_manifest"]
    _assert_manifest_current(manifest)
    root = _root()
    implementation = _implementation_bindings(root)
    folder = _check_output(Path(output), [Path(catalog["image_root"]), root / "local_data/history"]
                           + ([Path(catalog["model_cache"])] if catalog["model_cache"] else []))
    folder.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(catalog, folder / "catalog.json")
    run = _write_run(folder, "catalog", "COMPLETED", {"catalog.json"},
                     input_manifest=manifest, implementation_bindings=implementation)
    return _save_report(folder, run)


def write_risk_plan(config, selection, output) -> dict:
    """Write an explicit pair plan without assigning or sampling roles."""
    plan = risk.prepare_risk_plan(Path(config), Path(selection))
    _assert_manifest_current(plan["input_manifest"])
    _assert_plan_images(plan)
    root = _root()
    implementation = _implementation_bindings(root)
    protected = [Path(plan["image_root"]), root / "local_data/history"]
    if plan["model_cache"]:
        protected.append(Path(plan["model_cache"]))
    folder = _check_output(Path(output), protected)
    folder.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(plan, folder / "plan.json")
    run = _write_run(folder, "prepare", "COMPLETED", {"plan.json"},
                     input_manifest=plan["input_manifest"], implementation_bindings=implementation)
    return _save_report(folder, run)


def write_risk_nomination(design_path, output) -> dict:
    """Freeze a source-bound metadata nomination without pixels or model scores."""
    root = _root()
    design_path = Path(design_path).resolve()
    design_hash = sha256_file(design_path)
    design = _read_json(design_path)
    catalog_folder = (root / design["source_catalog"]).resolve()
    history = (root / "local_data/history").resolve()
    if catalog_folder == history or history in catalog_folder.parents:
        raise ValueError("risk nomination may not use a preserved-history catalog")
    catalog_run = _load_run(catalog_folder, "catalog", completed=True)
    _assert_manifest_current(catalog_run["input_manifest"])
    resources = (root / design["resources_config"]).resolve()
    catalog = _read_json(catalog_folder / "catalog.json")
    if risk.build_risk_catalog(resources) != catalog:
        raise ValueError("saved risk catalog differs from the active resource catalog")
    selection, nomination = risk.nominate_risk_selection(catalog, design)
    manifest = {
        **catalog_run["input_manifest"],
        "nomination_design": {"path": str(design_path), "sha256": design_hash},
        "source_catalog_run": {"path": str(catalog_folder / "run.json"),
                               "sha256": sha256_file(catalog_folder / "run.json")},
        "source_catalog": {"path": str(catalog_folder / "catalog.json"),
                           "sha256": sha256_file(catalog_folder / "catalog.json")},
    }
    _assert_manifest_current(manifest)
    protected = [Path(catalog["image_root"]), history, catalog_folder]
    if catalog["model_cache"]:
        protected.append(Path(catalog["model_cache"]))
    folder = _check_output(Path(output), protected)
    folder.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(selection, folder / "selection.json")
    _atomic_write_json(nomination, folder / "nomination.json")
    run = _write_run(folder, "nominate", "COMPLETED", _ARTIFACTS["nominate"],
                     input_manifest=manifest, config_sha256=design_hash)
    return _save_report(folder, run)


def _model_artifacts(model_spec: dict, producer_kind: str, model_cache: str | None) -> list[tuple[Path, str]]:
    if not isinstance(model_spec, dict) or not model_spec:
        raise ValueError("model_spec must be a nonempty mapping")
    json.dumps(model_spec, allow_nan=False)
    if producer_kind == "SYNTHETIC_TEST":
        return []
    if producer_kind != "PINNED_MIEWID_USER_LOCAL":
        raise ValueError(f"producer_kind must be one of {sorted(_SCORE_PRODUCERS)}")
    if not model_cache:
        raise ValueError("pinned MiewID scoring requires a model cache")
    expected = matcher.miewid_model_config(Path(model_cache))
    if model_spec != expected:
        raise ValueError("model_spec does not match the pinned local MiewID configuration")
    feature_cache._validate_miewid_model_config(model_spec, "risk score run")
    return [
        (Path(binding["path"]), binding["sha256"])
        for binding in model_spec["model_artifacts"].values()
    ]


def _assert_model_artifacts(artifacts: list[tuple[Path, str]]) -> None:
    for path, expected in artifacts:
        if sha256_file(path) != expected:
            raise ValueError(f"pinned MiewID model artifact changed: {path}")


def _validate_feature_batch(value, count: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.shape != (count, 2152) or raw.dtype != np.dtype("float32"):
        raise ValueError(f"risk feature batch must be exactly {count}x2152 float32")
    if not np.isfinite(raw).all():
        raise ValueError("risk feature batch must be finite")
    norms = np.linalg.norm(raw.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("risk feature batch must have finite nonzero norms")
    return raw


def _write_extract_failure(folder: Path, run: dict, error: Exception, stage: str) -> None:
    for name in ("features.npz", "scores.json", "image_metadata.json"):
        (folder / name).unlink(missing_ok=True)
    if (folder / "crops").exists():
        shutil.rmtree(folder / "crops")
    artifacts = {name for name in ("plan.json", "plan_run.json") if (folder / name).is_file()}
    run.update(
        status="INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
        failure_stage=stage,
        error={"type": type(error).__name__, "message": str(error)},
        artifacts_sha256={name: sha256_file(folder / name) for name in sorted(artifacts)},
    )
    _atomic_write_json(run, folder / "run.json")
    _save_report(folder, run)


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("risk feature extraction exceeded extraction_max_seconds")


def _check_crop_artifacts(folder: Path, records: list[dict]) -> None:
    for record in records:
        path = feature_cache._safe_cache_file(folder, record["crop_artifact"], "risk crop")
        feature_cache._bound_hash(path, record["crop_artifact_sha256"], "risk crop")


def extract_risk_scores(plan_folder, output, *, extract_features, model_spec, producer_kind) -> dict:
    """Extract deduplicated features and native pair cosines with a bounded callback."""
    plan_folder = Path(plan_folder)
    plan_run = _load_run(plan_folder, "prepare", completed=True)
    plan = _read_json(plan_folder / "plan.json")
    if plan.get("schema_version") != risk.PLAN_SCHEMA:
        raise ValueError("risk plan schema mismatch")
    root = _root()
    _assert_implementation(plan_run, root)
    _assert_manifest_current(plan["input_manifest"])
    _assert_plan_images(plan)
    if not callable(extract_features):
        raise ValueError("extract_features must be a callback")
    if producer_kind not in _SCORE_PRODUCERS:
        raise ValueError(f"producer_kind must be one of {sorted(_SCORE_PRODUCERS)}")
    model_artifacts = _model_artifacts(model_spec, producer_kind, plan.get("model_cache"))
    _assert_model_artifacts(model_artifacts)

    output_folder = _check_output(Path(output), [Path(plan["image_root"]), root / "local_data/history"]
                                  + ([Path(plan["model_cache"])] if plan.get("model_cache") else []))
    output_folder.mkdir(parents=True, exist_ok=False)
    plan_bytes = (plan_folder / "plan.json").read_bytes()
    plan_run_bytes = (plan_folder / "run.json").read_bytes()
    (output_folder / "plan.json").write_bytes(plan_bytes)
    (output_folder / "plan_run.json").write_bytes(plan_run_bytes)
    run = _write_run(
        output_folder, "extract", "RUNNING", {"plan.json", "plan_run.json"},
        input_manifest=plan["input_manifest"], implementation_bindings=plan_run["implementation_bindings"],
        extra={"producer_kind": producer_kind, "model_spec": model_spec,
               "planned_pair_count": len(plan["pairs"]), "planned_image_count": len(plan["images"])},
    )
    _save_report(output_folder, run)

    stage = "native_crop_decode"
    deadline = time.monotonic() + plan["extraction_max_seconds"]
    try:
        image_ids = sorted(plan["images"])
        image_records, role_by_id, crop_roles = [], {}, {}
        (output_folder / "crops").mkdir()
        for image_id in image_ids:
            _check_deadline(deadline)
            image = plan["images"][image_id]
            binding, rgb = _crop_image(Path(plan["image_root"]) / source_path(image["source_path"]),
                                       image["mask_text"])
            if (binding["source_image_sha256"] != image["source_image_sha256"]
                    or binding["source_mask_rle_sha256"] != image["mask_sha256"]):
                raise ValueError(f"risk plan native crop binding changed: {image_id}")
            crop = Image.fromarray(rgb, mode="RGB")
            role_by_id[image_id] = image["role"]
            crop_key = (crop.width, crop.height, binding["crop_rgb_sha256"])
            previous = crop_roles.get(crop_key)
            if previous is not None and previous[1] != image["role"]:
                raise ValueError(f"identical native crops cross FIT/TUNE roles: {image_id}")
            crop_roles[crop_key] = (image_id, image["role"])
            crop_path = output_folder / _crop_artifact(image_id)
            crop.save(crop_path, format="PNG")
            image_records.append({
                "image_id": image_id, "source_binding": binding,
                "quality": matcher.measure_common_crop_quality(crop),
                "crop_artifact": crop_path.relative_to(output_folder).as_posix(),
                "crop_artifact_sha256": sha256_file(crop_path),
                "crop_size": [crop.width, crop.height],
            })
            del rgb, crop
            _check_deadline(deadline)

        for pair in plan["pairs"]:
            left, right = pair["image_a"], pair["image_b"]
            if role_by_id[left] != role_by_id[right]:
                raise ValueError(f"risk pair {pair['pair_id']!r} crosses FIT/TUNE roles")

        _atomic_write_json({"schema_version": "pferi.risk_image_metadata.1", "images": image_records},
                           output_folder / "image_metadata.json")
        artifacts = _extract_artifact_names(output_folder)
        run["artifacts_sha256"] = {
            name: sha256_file(output_folder / name) for name in sorted(artifacts)
            if (output_folder / name).is_file()
        }
        _atomic_write_json(run, output_folder / "run.json")

        _assert_manifest_current(plan["input_manifest"])
        _assert_implementation(plan_run, root)
        _assert_plan_images(plan)
        _assert_model_artifacts(model_artifacts)
        _check_crop_artifacts(output_folder, image_records)

        stage = "feature_extraction"
        features = np.empty((len(image_ids), 2152), dtype=np.float32)
        record_by_id = {record["image_id"]: record for record in image_records}
        for start in range(0, len(image_ids), 8):
            _check_deadline(deadline)
            batch_ids = image_ids[start:start + 8]
            batch_records = [record_by_id[image_id] for image_id in batch_ids]
            crops = []
            for record in batch_records:
                crop_path = feature_cache._safe_cache_file(
                    output_folder, record["crop_artifact"], "risk crop",
                )
                feature_cache._bound_hash(crop_path, record["crop_artifact_sha256"], "risk crop")
                with Image.open(crop_path) as source:
                    if source.format != "PNG" or source.mode != "RGB" or list(source.size) != record["crop_size"]:
                        raise ValueError(f"saved native crop binding changed: {record['image_id']}")
                    source.load()
                    crops.append(source.copy())
            batch_features = extract_features(crops)
            _check_deadline(deadline)
            for crop, record in zip(crops, batch_records):
                digest = hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()
                if digest != record["source_binding"]["crop_rgb_sha256"]:
                    raise ValueError(f"feature callback changed native crop pixels: {record['image_id']}")
            _check_crop_artifacts(output_folder, batch_records)
            features[start:start + len(batch_ids)] = _validate_feature_batch(batch_features, len(batch_ids))
            del crops
        stage = "source_mutation_check"
        _check_deadline(deadline)
        _assert_manifest_current(plan["input_manifest"])
        _assert_implementation(plan_run, root)
        _assert_plan_images(plan)
        _assert_model_artifacts(model_artifacts)
        _check_crop_artifacts(output_folder, image_records)

        stage = "feature_persistence"
        with (output_folder / "features.npz").open("wb") as handle:
            np.savez(handle, image_ids=np.asarray(image_ids, dtype=np.str_), features=features)
        del features
        cached_ids, cached_features = feature_cache._read_feature_arrays(output_folder / "features.npz")
        if cached_ids != image_ids:
            raise ValueError("persisted risk feature IDs differ from the extraction order")
        features_by_id = {image_id: cached_features[index] for index, image_id in enumerate(cached_ids)}
        score_pairs = []
        for pair in plan["pairs"]:
            _, score = matcher.normalize_common_matcher_features(np.stack((
                features_by_id[pair["image_a"]], features_by_id[pair["image_b"]],
            )))
            score_pairs.append({
                "pair_id": pair["pair_id"], "image_a": pair["image_a"], "image_b": pair["image_b"],
                "role": pair["role"], "weight": pair["weight"],
                "identity_reference": pair["identity_reference"], "score": score,
            })
        _check_deadline(deadline)
        _atomic_write_json({"schema_version": "pferi.risk_pair_scores.1", "pairs": score_pairs},
                           output_folder / "scores.json")
        _check_deadline(deadline)
        _assert_manifest_current(plan["input_manifest"])
        _assert_implementation(plan_run, root)
        _assert_plan_images(plan)
        _assert_model_artifacts(model_artifacts)
        _check_crop_artifacts(output_folder, image_records)
        artifacts = _extract_artifact_names(output_folder)
        _check_deadline(deadline)
        run.update(
            status="COMPLETED", completed_at=_timestamp(),
            artifacts_sha256={name: sha256_file(output_folder / name) for name in sorted(artifacts)},
        )
        _atomic_write_json(run, output_folder / "run.json")
        return _save_report(output_folder, run)
    except Exception as error:
        _write_extract_failure(output_folder, run, error, stage)
        raise


def _weighted_tune_threshold(pairs: list[dict]) -> tuple[float, Fraction, Fraction, list[str]]:
    tune = [pair for pair in pairs if pair["role"] == "TUNE"]
    labels = {pair["identity_reference"] for pair in tune}
    if labels != {0, 1}:
        raise ValueError("TUNE pairs must contain both identity_reference classes")
    groups: dict[float, list[Fraction]] = {}
    for pair in tune:
        score = pair["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("TUNE scores must be finite numbers")
        if pair["identity_reference"] not in (0, 1):
            raise ValueError("identity_reference must be 0 or 1")
        weight = pair["weight"]
        groups.setdefault(float(score), [Fraction(0), Fraction(0)])[pair["identity_reference"]] += Fraction(weight)
    thresholds = sorted(groups)
    total = sum((sum(group) for group in groups.values()), Fraction(0))
    error_weight = sum((groups[score][0] for score in thresholds), Fraction(0))
    best_threshold, best_error = thresholds[0], error_weight
    for index, score in enumerate(thresholds):
        negative_weight, positive_weight = groups[score]
        error_weight += positive_weight - negative_weight
        threshold = (thresholds[index + 1] if index + 1 < len(thresholds)
                     else float(np.nextafter(score, math.inf)))
        if error_weight < best_error:
            best_threshold, best_error = threshold, error_weight
    return best_threshold, best_error, total, [pair["pair_id"] for pair in tune]


def _weighted_counts(pairs: list[dict], threshold: float) -> dict:
    output = {}
    for role in ("FIT", "TUNE"):
        rows = [pair for pair in pairs if pair["role"] == role]
        counts = {"pair_count": len(rows), "proposal": {"0": 0, "1": 0},
                  "error": {"0": 0, "1": 0}, "identity_reference": {"0": 0, "1": 0},
                  "conditional_error": {
                      "0": {"correct": 0, "error": 0},
                      "1": {"correct": 0, "error": 0},
                  }}
        for pair in rows:
            proposal = int(pair["score"] >= threshold)
            error = int(proposal != pair["identity_reference"])
            counts["proposal"][str(proposal)] += 1
            counts["error"][str(error)] += 1
            counts["identity_reference"][str(pair["identity_reference"])] += 1
            counts["conditional_error"][str(proposal)]["error" if error else "correct"] += 1
        output[role] = counts
    return output


def prepare_risk_targets(score_folder, output) -> dict:
    """Freeze the weighted TUNE threshold and derive transparent FIT/TUNE targets."""
    score_folder = Path(score_folder)
    run = _load_run(score_folder, "extract", completed=True)
    plan = _read_json(score_folder / "plan.json")
    pairs = _read_json(score_folder / "scores.json").get("pairs")
    image_ids, features = feature_cache._read_feature_arrays(score_folder / "features.npz")
    if not isinstance(pairs, list) or not isinstance(plan.get("pairs"), list):
        raise ValueError("completed risk score run lacks pair rows")
    if image_ids != sorted(plan["images"]):
        raise ValueError("saved risk feature IDs differ from the bound plan")
    by_image = {image_id: features[index] for index, image_id in enumerate(image_ids)}
    if len(pairs) != len(plan["pairs"]):
        raise ValueError("saved risk score rows differ from the bound plan")
    for row, source in zip(pairs, plan["pairs"]):
        if any(row.get(key) != source.get(key) for key in (
                "pair_id", "image_a", "image_b", "role", "weight", "identity_reference")):
            raise ValueError(f"saved risk score binding differs from plan pair {source['pair_id']!r}")
        _, exact_score = matcher.normalize_common_matcher_features(np.stack((
            by_image[source["image_a"]], by_image[source["image_b"]],
        )))
        if row.get("score") != exact_score:
            raise ValueError(f"saved risk score differs from features for pair {source['pair_id']!r}")

    threshold, tune_error_weight, tune_total_weight, tune_pair_ids = _weighted_tune_threshold(pairs)
    target_status = ("SYNTHETIC_TEST_TARGETS" if run["producer_kind"] == "SYNTHETIC_TEST"
                     else "DEVELOPMENT_TARGETS_UNVALIDATED")
    rows = []
    for pair in pairs:
        proposal = int(pair["score"] >= threshold)
        error_target = int(proposal != pair["identity_reference"])
        rows.append({**pair, "proposal": proposal, "error_target": error_target,
                     "target_status": target_status})
    targets = {
        "schema_version": "pferi.risk_targets.1",
        "threshold": threshold,
        "threshold_method": "MINIMUM_WEIGHTED_TUNE_IDENTITY_CLASSIFICATION_ERROR",
        "tune_pair_ids": tune_pair_ids,
        "tune_weighted_error": float(tune_error_weight / tune_total_weight),
        "source_score_run_sha256": sha256_file(score_folder / "run.json"),
        "source_plan_sha256": sha256_file(score_folder / "plan.json"),
        "target_status": target_status,
        "source_scope": plan["source_scope"],
        "pairs": rows,
        "counts": _weighted_counts(pairs, threshold),
        "unsupported_support": {
            "proposal_support": "COUNTS_ONLY_NO_RISK_MODEL_FITTED",
            "error_support": "COUNTS_ONLY_NO_RISK_MODEL_FITTED",
        },
        "training_run_admitted": False,
        "cal_test_evaluation": "NOT_EVALUATED",
    }
    root = _root()
    folder = _check_output(Path(output), [Path(plan["image_root"]), root / "local_data/history"]
                           + ([Path(plan["model_cache"])] if plan.get("model_cache") else []))
    folder.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(targets, folder / "targets.json")
    target_manifest = dict(plan["input_manifest"])
    target_manifest["score_run"] = {
        "path": str((score_folder / "run.json").resolve()),
        "sha256": sha256_file(score_folder / "run.json"),
    }
    implementation = _implementation_bindings(root)
    run = _write_run(folder, "targets", "COMPLETED", {"targets.json"},
                     input_manifest=target_manifest, implementation_bindings=implementation,
                     extra={"producer_kind": run["producer_kind"],
                            "source_score_run_sha256": targets["source_score_run_sha256"]})
    return _save_report(folder, run)


def regenerate_risk_report(folder) -> dict:
    """Verify saved hashes and replay the report without model calls or image decoding."""
    run = _load_run(Path(folder))
    return _report(Path(folder), run)


def record_risk_timeout(output, stage, seconds) -> dict:
    """Mark a timed-out stage incomplete and remove its promotable artifacts."""
    folder = Path(output).absolute()
    if folder.is_symlink():
        raise ValueError(f"risk timeout output may not be a symbolic link: {folder}")
    if stage not in _ARTIFACTS:
        raise ValueError(f"unknown risk timeout stage: {stage}")
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=False)
        root = _root()
        implementation = _implementation_bindings(root)
        run = {
            "schema_version": RUN_SCHEMA, "pipeline_version": PIPELINE_VERSION,
            "generated_at": _timestamp(), "git_commit": _git_commit(root), "stage": stage,
            "status": "INCOMPLETE", "config_sha256": None, "input_manifest": {},
            "input_manifest_sha256": None, "implementation_bindings": implementation,
            "current_implementation_sha256": _canonical_hash(implementation),
            "artifacts_sha256": {}, "training_run_admitted": False,
        }
    else:
        run_path = folder / "run.json"
        if not run_path.is_file():
            for name in _ARTIFACTS[stage]:
                (folder / name).unlink(missing_ok=True)
            if stage == "extract":
                if (folder / "crops").exists():
                    shutil.rmtree(folder / "crops")
            root = _root()
            implementation = _implementation_bindings(root)
            run = {
                "schema_version": RUN_SCHEMA, "pipeline_version": PIPELINE_VERSION,
                "generated_at": _timestamp(), "git_commit": _git_commit(root), "stage": stage,
                "status": "INCOMPLETE", "config_sha256": None, "input_manifest": {},
                "input_manifest_sha256": None, "implementation_bindings": implementation,
                "current_implementation_sha256": _canonical_hash(implementation),
                "artifacts_sha256": {}, "training_run_admitted": False,
            }
        else:
            run = _read_json(run_path)
            if run.get("schema_version") != RUN_SCHEMA or run.get("stage") != stage:
                raise ValueError("timeout stage does not match its risk run")
            for name in _ARTIFACTS[stage]:
                if name not in {"plan.json", "plan_run.json"} or stage != "extract":
                    (folder / name).unlink(missing_ok=True)
            if stage == "extract":
                if (folder / "crops").exists():
                    shutil.rmtree(folder / "crops")
            artifacts = {name for name in _ARTIFACTS[stage] if (folder / name).is_file()}
            run["artifacts_sha256"] = {
                name: sha256_file(folder / name) for name in sorted(artifacts)
            }
    run.update(
        status="INCOMPLETE", failure_stage="external_timeout", timeout_seconds=seconds,
        error={"type": "TimeoutError", "message": f"external {stage} command exceeded {seconds} seconds"},
    )
    _atomic_write_json(run, folder / "run.json")
    return _save_report(folder, run)
