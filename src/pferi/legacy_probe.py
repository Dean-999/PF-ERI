"""User-local legacy-rating probe; metadata checks and report reads never load models."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from pferi import matcher
from pferi.data.core import image_id, load_config, sha256_file, source_path
from pferi.data.inventory import build_raw_identity_inventory
from pferi.data.legacy import (
    INPUT_CONDITION, METHOD_VERSION, NUMERIC_FIELDS,
    load_legacy_resources, summarize_legacy_resources,
)
from pferi.io import _atomic_write_json


ROOT = Path(__file__).resolve().parents[2]
PROBE_VERSION = "pferi.legacy_rating_probe.1"
VIEW_CLASSES = ("incompatible", "partial", "compatible")
TRAINING = {"epochs": 100, "batch_size": 32, "learning_rate": 0.001, "weight_decay": 0.01}
BUDGET = {"encoder_seconds": 7200, "head_seconds": 3600}


def _path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def check_probe(config_path: Path) -> tuple[dict, dict, dict]:
    """Validate the frozen configuration and actual inputs without model imports or writes."""
    config = load_config(config_path)
    expected = {
        "schema_version": "pferi.legacy_probe_config.1", "input_condition": INPUT_CONDITION,
        "seed": 20261019, "fold_count": 3, "training": TRAINING, "budget": BUDGET,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"probe configuration {key!r} differs from the frozen protocol")
    for key in ("resources_config", "legacy_root", "capacity_audit"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"probe configuration needs a nonblank {key}")
    resource_path = _path(config["resources_config"])
    resources_config = load_config(resource_path)
    paths = resources_config["paths"]
    metadata_path, image_root = _path(paths["metadata_csv"]), _path(paths["image_root"])
    exposure_path = _path(paths["exposure"])
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    exposure = _read_json(exposure_path)
    inventory = build_raw_identity_inventory(
        rows,
        available_image_ids={
            image_id(source_path(row["path"])) for row in rows
            if (image_root / source_path(row["path"])).is_file()
        },
        development_image_ids=set(exposure["image_ids"]),
        legacy_flagged_identity_ids=set(), metadata_assigned_identity_ids=set(),
    )
    legacy = load_legacy_resources(_path(config["legacy_root"]), inventory)
    audit_path = _path(config["capacity_audit"])
    audit = _read_json(audit_path)
    if (audit.get("schema_version") != "pferi.legacy_resource_capacity.1"
            or audit.get("method_version") != METHOD_VERSION):
        raise ValueError("capacity audit has an incompatible schema/method")
    for relative, digest in audit["implementation_sha256"].items():
        if sha256_file(ROOT / source_path(relative)) != digest:
            raise ValueError(f"capacity audit implementation changed: {relative}")
    for key, path in (("resources_config", resource_path), ("metadata_csv", metadata_path),
                      ("recorded_exposure", exposure_path)):
        recorded = audit["inputs"][key]
        if Path(recorded["path"]).resolve() != path or sha256_file(path) != recorded["sha256"]:
            raise ValueError(f"capacity audit input changed: {key}")
    for name, record in legacy["source_files"].items():
        if record["sha256"] != audit["inputs"]["legacy_csvs"][name]["sha256"]:
            raise ValueError(f"legacy source changed since the capacity audit: {name}")
    if legacy["verified_display_files"] != audit["inputs"]["verified_legacy_display_images"]["files"]:
        raise ValueError("reviewed image bindings differ from the capacity audit")
    capacity = summarize_legacy_resources(
        legacy, inventory, recorded_image_ids=exposure["image_ids"],
        recorded_identity_ids=exposure["individual_ids"],
    )
    candidate = capacity["allocation_feasibility"]["methods"]["identity_assignment"]["by_k"]["3"]
    recorded_candidate = audit["capacity"]["allocation_feasibility"]["methods"]["identity_assignment"]["by_k"]["3"]
    if candidate != recorded_candidate or candidate["status"] != "SUPPORTED_CANDIDATE":
        raise ValueError("three-fold allocation differs from the recorded candidate")
    for fold in candidate["folds"]:
        overlap = fold["fitting_validation_overlap"]
        if (overlap["known_source_encounter_group_overlap_count"]
                or overlap["verified_display_hash_overlap_count"]):
            raise ValueError(f"known fitting/validation crossing in {fold['fold']}")
        for role in ("fitting", "validation"):
            support = fold["support_by_role"][role]
            if not support["pair_count"]:
                raise ValueError(f"empty {role} population in {fold['fold']}")
        for assessor in fold["support_by_role"]["fitting"]["assessor_support"].values():
            if any(not field["observed_count"] for field in assessor["numeric_fields"].values()):
                raise ValueError("fitting fold lacks a required numeric target")
            if any(not assessor["viewpoint_category_counts"].get(view) for view in VIEW_CLASSES):
                raise ValueError("fitting fold lacks a known viewpoint class")
    bindings = {
        "config_path": str(config_path.resolve()), "config_sha256": sha256_file(config_path),
        "capacity_audit_path": str(audit_path), "capacity_audit_sha256": sha256_file(audit_path),
        "legacy_root": legacy["source_root"], "source_files": legacy["source_files"],
        "display_images": legacy["verified_display_files"],
        "provider_metadata_sha256": sha256_file(metadata_path),
        "exposure_sha256": sha256_file(exposure_path),
        "model_cache": str(_path(paths["model_cache"])),
    }
    return config, legacy, {"bindings": bindings, "allocation": candidate}


def _cases(legacy: dict, candidate: dict) -> dict:
    by_id = {pair["raw_linkage"]["canonical_pair_id"]: pair for pair in legacy["pairs"]}
    cases = {}
    for fold in candidate["folds"]:
        for pair_id in fold["pair_ids_by_role"]["validation"]:
            pair = by_id[pair_id]
            left, right = (pair[side]["image"] for side in ("left", "right"))
            a, b = left["provider_binding"], right["provider_binding"]
            cases[pair_id] = {
                "fold": fold["fold"], "annotation_packet_id": pair["annotation_packet_id"],
                "identity_class": "SAME" if a["individual_id"] == b["individual_id"] else "DIFF",
                "sources": sorted({a["source"], b["source"]}),
                "left_image_id": left["image_id"], "right_image_id": right["image_id"],
                "raw_annotations": pair["raw_annotations"],
            }
    return cases


def _constant(fitting_pairs: list) -> dict:
    values = [[] for _ in NUMERIC_FIELDS]
    counts = np.zeros(3, dtype=np.int64)
    for pair in fitting_pairs:
        for row in pair["raw_annotations"].values():
            if row is None or row["technical_problem_flag"].lower() == "yes":
                continue
            for index, field in enumerate(NUMERIC_FIELDS):
                if row[field].strip():
                    values[index].append(float(row[field]))
            view = row["viewpoint_compatibility_class"]
            if view in VIEW_CLASSES:
                counts[VIEW_CLASSES.index(view)] += 1
    if any(not value for value in values) or np.any(counts == 0):
        raise ValueError("constant control lacks required fitting support")
    visible = float(np.median(values[0] + values[1]))
    occlusion = float(np.median(values[2] + values[3]))
    return {
        "fractions": [visible, visible, occlusion, occlusion, float(np.median(values[4]))],
        "viewpoint_probabilities": (counts / counts.sum()).tolist(),
    }


def _pair_features(pairs: list, features: np.ndarray, indices: dict) -> np.ndarray:
    return np.asarray([
        [features[indices[pair[side]["image"]["image_id"]]] for side in ("left", "right")]
        for pair in pairs
    ], dtype=np.float32)


def _prediction(pair_id: str, method: str, fractions, probabilities) -> dict:
    return {
        "pair_id": pair_id, "method": method, "status": "PREDICTED", "failure_reason": None,
        "fractions": np.asarray(fractions).tolist(),
        "viewpoint_probabilities": np.asarray(probabilities).tolist(),
    }


def run_probe(config_path: Path, output: Path) -> dict:
    """Execute the frozen user-local probe once, refusing an existing output directory."""
    config, legacy, prepared = check_probe(config_path)
    output = output.resolve()
    protected = (_path(config["legacy_root"]), ROOT / "local_data/history",
                 _path(load_config(_path(config["resources_config"]))["paths"]["image_root"]))
    if any(output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("probe outputs must not be placed in source or protected data")
    if output.exists():
        raise FileExistsError(f"probe output already exists: {output}")
    # Importing the optional tensor runtime is confined to explicit execution.
    import torch
    from pferi.evidence import fit_head, make_targets, predict_head, save_checkpoint

    if str(torch.__version__).split("+", 1)[0] != "2.8.0":
        raise ValueError("the frozen probe requires the declared torch==2.8.0 runtime")

    plan = {
        "schema_version": "pferi.legacy_probe_plan.1", "pipeline_version": PROBE_VERSION,
        "config": config, "original_pair_count": len(legacy["pairs"]), **prepared,
        "protocol_sha256": sha256_file(ROOT / "prd/pferi.md"),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip(),
        "implementation_sha256": {
            relative: sha256_file(ROOT / relative) for relative in (
                "src/pferi/legacy_probe.py", "src/pferi/evidence.py", "src/pferi/evaluation.py",
                "src/pferi/matcher.py", "src/pferi/data/legacy.py", "src/pferi/stage1/measure.py",
                "src/pferi/io.py", "scripts/legacy_probe.py",
            )
        },
    }
    output.mkdir(parents=True)
    _atomic_write_json(plan, output / "plan.json")
    run = {
        "schema_version": "pferi.legacy_probe_run.1", "pipeline_version": PROBE_VERSION,
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "RUNNING",
        "phase": "encoder", "plan_sha256": sha256_file(output / "plan.json"),
        "artifacts": {}, "fits": [], "timings": {}, "failure": None,
        "runtime": {"python": platform.python_version(), "packages": {
            distribution.metadata["Name"]: distribution.version
            for distribution in importlib.metadata.distributions()
            if distribution.metadata["Name"].lower() in {
                "torch", "torchvision", "transformers", "timm", "safetensors", "numpy", "pillow", "pyyaml",
            }
        }},
    }
    predictions = {
        "schema_version": "pferi.legacy_probe_predictions.1", "run_status": "INCOMPLETE",
        "cases": _cases(legacy, plan["allocation"]), "predictions": [],
    }

    def persist():
        _atomic_write_json(predictions, output / "predictions.json")
        run["artifacts"]["predictions.json"] = sha256_file(output / "predictions.json")
        _atomic_write_json(run, output / "run.json")

    persist()
    phase_started = time.monotonic()
    try:
        deadline = phase_started + config["budget"]["encoder_seconds"]
        run["encoder"] = matcher.miewid_model_config(plan["bindings"]["model_cache"])
        models = matcher.load_miewid_model(plan["bindings"]["model_cache"])
        image_ids, embeddings, qualities = [], [], []
        for legacy_id, record in sorted(legacy["verified_display_files"].items()):
            if time.monotonic() >= deadline:
                raise TimeoutError("encoder budget exhausted")
            path = Path(legacy["source_root"]) / record["path"]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"reviewed image changed before extraction: {legacy_id}")
            with Image.open(io.BytesIO(data)) as source:
                image = source.convert("RGB")
            quality = matcher.measure_common_crop_quality(image)
            if quality["status"] != "MEASURED":
                raise ValueError(f"quality control unavailable for {legacy_id}: {quality['reason']}")
            raw = np.asarray(matcher.extract_miewid_features(models, [image]))
            if raw.shape != (1, 2152) or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError(f"invalid encoder features for {legacy_id}")
            norm = np.linalg.norm(raw.astype(np.float64))
            if norm == 0:
                raise ValueError(f"zero encoder feature for {legacy_id}")
            image_ids.append(legacy_id)
            embeddings.append((raw[0] / norm).astype(np.float32))
            qualities.append([image.width, image.height, quality["value"],
                              quality["contrast"], quality["exposure_clipping"]])
            if time.monotonic() >= deadline:
                raise TimeoutError("encoder budget exhausted")
        del models
        features, quality_features = np.asarray(embeddings, dtype=np.float32), np.asarray(qualities, dtype=np.float32)
        if not np.isfinite(quality_features).all():
            raise ValueError("nonfinite quality features")
        np.savez_compressed(output / "features.npz", image_ids=np.asarray(image_ids),
                            features=features, quality=quality_features)
        run["artifacts"]["features.npz"] = sha256_file(output / "features.npz")
        run["timings"]["encoder_seconds"] = time.monotonic() - phase_started
        run["phase"] = "heads"
        phase_started = time.monotonic()
        deadline = phase_started + config["budget"]["head_seconds"]
        persist()
        indices = {name: index for index, name in enumerate(image_ids)}
        pairs_by_id = {pair["raw_linkage"]["canonical_pair_id"]: pair for pair in legacy["pairs"]}
        for fold in plan["allocation"]["folds"]:
            fitting = [pairs_by_id[name] for name in fold["pair_ids_by_role"]["fitting"]]
            validation_ids = fold["pair_ids_by_role"]["validation"]
            validation = [pairs_by_id[name] for name in validation_ids]
            fitting_images = sorted({
                indices[pair[side]["image"]["image_id"]] for pair in fitting for side in ("left", "right")
            })
            mean = quality_features[fitting_images].mean(axis=0, dtype=np.float64)
            scale = quality_features[fitting_images].std(axis=0, dtype=np.float64)
            # A constant fitting feature has no fitted variance; use StandardScaler's unit-scale convention.
            scale[scale == 0] = 1
            scaled_quality = ((quality_features - mean) / scale).astype(np.float32)
            for method, matrix in (("evidence", features), ("quality", scaled_quality)):
                started = time.monotonic()
                model, history = fit_head(
                    torch.from_numpy(_pair_features(fitting, matrix, indices)), make_targets(fitting),
                    seed=config["seed"], deadline=deadline, **config["training"],
                )
                name = f"{fold['fold']}_{method}.pt"
                metadata = {
                    "probe_version": PROBE_VERSION, "input_condition": INPUT_CONDITION,
                    "method": method, "fold": fold["fold"], "training": config["training"],
                    "seed": config["seed"], "plan_sha256": run["plan_sha256"],
                    "features_sha256": run["artifacts"]["features.npz"],
                    "encoder": run["encoder"],
                    "scaling": {"mean": mean.tolist(), "scale": scale.tolist()} if method == "quality" else None,
                }
                save_checkpoint(output / name, model, metadata)
                run["artifacts"][name] = sha256_file(output / name)
                values = predict_head(model, torch.from_numpy(_pair_features(validation, matrix, indices)))
                predictions["predictions"].extend(
                    _prediction(pair_id, method, values["fractions"][i], values["viewpoint_probabilities"][i])
                    for i, pair_id in enumerate(validation_ids)
                )
                run["fits"].append({
                    "fold": fold["fold"], "method": method, "epochs": len(history),
                    "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                    "seconds": time.monotonic() - started, "epoch_losses": history,
                })
                persist()
            constant = _constant(fitting)
            name = f"{fold['fold']}_constant.json"
            _atomic_write_json(constant, output / name)
            run["artifacts"][name] = sha256_file(output / name)
            predictions["predictions"].extend(
                _prediction(pair_id, "constant", constant["fractions"], constant["viewpoint_probabilities"])
                for pair_id in validation_ids
            )
            if time.monotonic() >= deadline:
                raise TimeoutError("head budget exhausted")
            persist()
        run["timings"]["head_seconds"] = time.monotonic() - phase_started
        run["status"], run["phase"] = "COMPLETED", "completed"
        predictions["run_status"] = "COMPLETED"
        persist()
        report = regenerate_report(output)
        _atomic_write_json(report, output / "report.json")
        return report
    except (Exception, KeyboardInterrupt) as error:
        run["timings"][f"{run['phase']}_seconds"] = time.monotonic() - phase_started
        run["status"] = "INCOMPLETE" if isinstance(error, (TimeoutError, KeyboardInterrupt)) else "FAILED"
        run["failure"] = {"type": type(error).__name__, "message": str(error), "phase": run["phase"]}
        predictions["run_status"] = "INCOMPLETE"
        persist()
        raise


def _bound_artifact(folder: Path, run: dict, name: str) -> Path:
    path = folder / name
    if sha256_file(path) != run["artifacts"][name]:
        raise ValueError(f"saved probe artifact changed: {name}")
    return path


def _load_run(folder: Path) -> tuple[dict, dict]:
    run = _read_json(folder / "run.json")
    if run.get("schema_version") != "pferi.legacy_probe_run.1" or run.get("pipeline_version") != PROBE_VERSION:
        raise ValueError("incompatible probe run")
    if sha256_file(folder / "plan.json") != run["plan_sha256"]:
        raise ValueError("saved probe plan changed")
    plan = _read_json(folder / "plan.json")
    return run, plan


def regenerate_report(folder: Path) -> dict:
    """Recompute descriptive results from bound saved predictions, without importing torch."""
    from pferi.evaluation import evaluate_legacy_predictions

    run, plan = _load_run(folder)
    predictions = _read_json(_bound_artifact(folder, run, "predictions.json"))
    if (run["status"] == "COMPLETED") != (predictions["run_status"] == "COMPLETED"):
        raise ValueError("saved run and prediction completion states disagree")
    report = evaluate_legacy_predictions(predictions)
    report["provenance"] = {"plan_sha256": run["plan_sha256"], "pipeline_version": PROBE_VERSION,
                            "git_commit": plan["git_commit"], "prediction_sha256": run["artifacts"]["predictions.json"]}
    report["costs"] = {"timings": run["timings"], "fits": run["fits"],
                       "historical_annotation_effort": "UNKNOWN", "additional_annotation": 0}
    report["population"] = {
        "original_pair_count": plan["original_pair_count"],
        "validation_pair_count": len(predictions["cases"]),
        "never_validated_pair_ids": plan["allocation"]["never_validated_pair_ids"],
        "scope": "EXPLORATORY_RETAINED_LEGACY_PAIRS_NOT_FULL_E_OR_IDENTITY_UTILITY",
    }
    return report


def predict_saved_pair(folder: Path, fold: str, left: str, right: str) -> dict:
    """Predict a pair of cached reviewed-image IDs with a saved evidence head."""
    import torch
    from pferi.evidence import load_checkpoint, predict_head

    run, plan = _load_run(folder)
    if run["status"] != "COMPLETED" or fold not in {item["fold"] for item in plan["allocation"]["folds"]}:
        raise ValueError("prediction requires a completed run and a recorded fold")
    name = f"{fold}_evidence.pt"
    model, metadata = load_checkpoint(_bound_artifact(folder, run, name))
    if (metadata["plan_sha256"] != run["plan_sha256"]
            or metadata["features_sha256"] != run["artifacts"]["features.npz"]
            or metadata["input_condition"] != INPUT_CONDITION or metadata["method"] != "evidence"
            or metadata["fold"] != fold):
        raise ValueError("checkpoint is incompatible with the recorded probe")
    with np.load(_bound_artifact(folder, run, "features.npz"), allow_pickle=False) as cache:
        indices = {str(value): i for i, value in enumerate(cache["image_ids"])}
        if left not in indices or right not in indices:
            raise ValueError("prediction image ID is absent from the bound feature cache")
        pair = cache["features"][[indices[left], indices[right]]][None, :, :]
    values = predict_head(model, torch.from_numpy(pair))
    return {
        "schema_version": "pferi.legacy_probe_inference.1", "fold": fold, "image_ids": [left, right],
        "input_condition": INPUT_CONDITION,
        "fractions": dict(zip(NUMERIC_FIELDS, values["fractions"][0].tolist())),
        "viewpoint_probabilities": dict(zip(VIEW_CLASSES, values["viewpoint_probabilities"][0].tolist())),
        "checkpoint_sha256": run["artifacts"][name],
        "scope": "LEGACY_RATING_PREDICTION_NO_IDENTITY_DECISION_OR_CURRENT_E_STATES",
    }
