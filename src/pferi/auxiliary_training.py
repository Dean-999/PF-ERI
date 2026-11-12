"""Prepare, run, and report the fixed original-task auxiliary encoder trial."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import yaml
from PIL import Image, ImageOps

from pferi.data.core import sha256_file, source_path
from pferi.data.evidence import IMAGE_FACTOR_CLASSES as AUXILIARY_CLASSES
from pferi.data.inventory import _is_unknown
from pferi.auxiliary_execution import (
    BudgetExhausted,
    RESULT_SCHEMA,
    budget_usage,
    create_approval,
    finalize_attempt,
    fsync_directory,
    persistent_mount_profile,
    reserve_attempt,
    verify_approval,
    verify_persistent_root,
    write_json as _durable_write_json,
)

from pferi.auxiliary_coordination import (
    Ownership, bind_logical_job, coordinated_job, ownership_status, verify_ownership,
)
from pferi.auxiliary_validation import (
    inspect_coordination_qualification, require_coordination_qualification,
)


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_VERSION = "pferi.auxiliary_training.2"
CONFIG_SCHEMA = "pferi.auxiliary_training_config.2"
DATASET_SCHEMA = "pferi.image_factor_supervision.1"
PLAN_SCHEMA = "pferi.auxiliary_training_plan.2"
RUN_SCHEMA = "pferi.auxiliary_training_run.2"
LEGACY_RUN_SCHEMA = "pferi.auxiliary_training_run.1"
REPORT_SCHEMA = "pferi.auxiliary_training_report.1"
PACKAGE_SCHEMA = "pferi.modelscope_auxiliary_package.2"
AUXILIARY_DELTA_SCHEMA = "pferi.image_factor_auxiliary_encoder.checkpoint.1"
AUXILIARY_DELTA_VERSION = "pferi.image_factor_auxiliary_encoder.1"
AUXILIARY_DELTA_ROLE = "AUXILIARY_ENCODER_NOT_COMPLETE_E"
DATASET_SHA256 = "90aa01a12efefa8ab056666134e45aa1f8d1fd2c76a1653f83249a8a1fdf5d9c"
MAX_SECONDS = 900
PARENT_FINALIZATION_GUARD_SECONDS = 60
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
IMPLEMENTATION_FILES = (
    "src/pferi/auxiliary_training.py",
    "src/pferi/auxiliary_execution.py",
    "src/pferi/auxiliary_coordination.py",
    "src/pferi/auxiliary_validation.py",
    "src/pferi/auxiliary_state.py",
    "src/pferi/evidence.py",
    "src/pferi/data/evidence.py",
    "src/pferi/data/inventory.py",
    "src/pferi/data/legacy.py",
    "src/pferi/data/core.py",
    "src/pferi/data/__init__.py",
    "src/pferi/io.py",
    "src/pferi/__init__.py",
    "scripts/train_auxiliary.py",
)
PACKAGE_FILES = (
    "AGENTS.md",
    "README.md",
    "prd/pferi.md",
    "pyproject.toml",
    "uv.lock",
    "scripts/inspect_resources.py",
    "scripts/audit_auxiliary.py",
    "tests/test_auxiliary_execution.py",
    "tests/test_auxiliary_state.py",
    "tests/test_auxiliary_training.py",
    "tests/test_auxiliary_coordination.py",
    "tests/test_auxiliary_validation.py",
    "tests/test_evidence_model.py",
    *IMPLEMENTATION_FILES,
)


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _project_path(root: Path, value: object, field: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"configuration {field!r} must be a nonblank relative path")
    raw = Path(value.replace("\\", "/"))
    if raw.is_absolute() or ".." in raw.parts:
        raise ValueError(f"configuration {field!r} must stay under the project root")
    resolved = (root / raw).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"configuration {field!r} resolves outside the project root")
    return resolved, raw.as_posix()


def _read_config(config_path: Path, root: Path) -> tuple[dict, Path, Path, str, str]:
    config_path = Path(config_path).resolve(strict=True)
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"auxiliary training configuration must be a mapping: {config_path}")
    expected_top = {
        "schema_version", "dataset", "legacy_root", "expected_dataset_sha256", "seed",
        "validation_fraction", "model", "training", "budget", "expected_gpu_name",
    }
    if set(config) != expected_top:
        raise ValueError(f"auxiliary training configuration keys differ from the frozen protocol: {sorted(set(config) ^ expected_top)}")
    frozen = {
        "schema_version": CONFIG_SCHEMA,
        "dataset": "local_data/learning/legacy_auxiliary.json",
        "legacy_root": "local_data/learning/legacy",
        "expected_dataset_sha256": DATASET_SHA256,
        "seed": 20261026,
        "validation_fraction": 0.2,
        "model": {
            "id": "facebook/dinov2-small",
            "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
            "input_size": 448,
            "hidden_size": 384,
            "num_hidden_layers": 12,
            "patch_size": 14,
        },
        "training": {"epochs": 20, "batch_size": 4, "learning_rate": 0.0001, "weight_decay": 0.01},
        "budget": {
            "max_seconds": MAX_SECONDS,
            "cumulative_max_seconds": 7200,
            "checkpoint_guard_seconds": 60,
            "shutdown_guard_seconds": 10,
        },
        "expected_gpu_name": "NVIDIA A10",
    }
    for key, value in frozen.items():
        if config.get(key) != value:
            raise ValueError(f"auxiliary training configuration {key!r} differs from the frozen protocol")
    root = Path(root).resolve(strict=True)
    dataset_path, dataset_relative = _project_path(root, config["dataset"], "dataset")
    legacy_root, legacy_relative = _project_path(root, config["legacy_root"], "legacy_root")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"auxiliary dataset is missing: {dataset_path}")
    if not legacy_root.is_dir():
        raise FileNotFoundError(f"auxiliary legacy image root is missing: {legacy_root}")
    return config, dataset_path, legacy_root, dataset_relative, legacy_relative


def _implementation_hashes(root: Path) -> dict[str, str]:
    missing = [relative for relative in IMPLEMENTATION_FILES if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"auxiliary implementation files are missing: {missing}")
    return {relative: sha256_file(root / relative) for relative in IMPLEMENTATION_FILES}


def _git_base_commit(root: Path, implementation_hashes: dict[str, str]) -> str:
    package_manifest = root / "manifest.json"
    if package_manifest.is_file():
        manifest = json.loads(package_manifest.read_text(encoding="utf-8"))
        commit = manifest.get("git_base_commit")
        files = manifest.get("files")
        if (manifest.get("schema_version") != PACKAGE_SCHEMA
                or not isinstance(commit, str) or len(commit) != 40
                or any(character not in "0123456789abcdef" for character in commit)
                or not isinstance(files, dict)):
            raise ValueError("ModelScope package manifest has an unsupported structure")
        for relative, digest in implementation_hashes.items():
            if files.get(relative) != digest:
                raise ValueError(f"packaged implementation changed after manifest creation: {relative}")
        return commit
    top_level = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=root, check=False, capture_output=True, text=True,
    )
    if top_level.returncode == 0 and Path(top_level.stdout.strip()).resolve() == root.resolve():
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True,
        )
        commit = result.stdout.strip()
        if len(commit) == 40 and all(character in "0123456789abcdef" for character in commit):
            return commit
    raise ValueError("could not bind the source Git commit or package-manifest commit")


def _check_record(record: object, index: int) -> dict:
    where = f"auxiliary dataset record {index}"
    if not isinstance(record, dict):
        raise ValueError(f"{where} must be an object")
    required = {
        "expanded_image_id", "cohort", "source_binding", "source_annotation_status",
        "source_uncertainty_flag", "targets", "target_mask", "input",
        "phase4_version_changed_fields", "blocked_reasons",
    }
    if set(record) != required:
        raise ValueError(f"{where} has unsupported or missing fields")
    if not isinstance(record["expanded_image_id"], str) or not record["expanded_image_id"].strip():
        raise ValueError(f"{where} has a blank expanded_image_id")
    if not isinstance(record["cohort"], str):
        raise ValueError(f"{where} has an invalid cohort")
    if not isinstance(record["source_binding"], dict):
        raise ValueError(f"{where} source_binding must be an object")
    if set(record["targets"]) != set(AUXILIARY_CLASSES) or set(record["target_mask"]) != set(AUXILIARY_CLASSES):
        raise ValueError(f"{where} target fields differ from the original Phase 4 vocabulary")
    if any(not isinstance(value, str) for value in record["targets"].values()):
        raise ValueError(f"{where} target values must be original strings")
    if any(not isinstance(value, bool) for value in record["target_mask"].values()):
        raise ValueError(f"{where} target masks must be booleans")
    if not isinstance(record["input"], dict) or not isinstance(record["phase4_version_changed_fields"], list):
        raise ValueError(f"{where} input or Phase 4 version fields are invalid")
    if not isinstance(record["blocked_reasons"], list):
        raise ValueError(f"{where} blocked_reasons must be a list")
    return record


def _prepare_auxiliary(config_path: Path, root: Path) -> tuple[dict, dict, list[dict], list[dict]]:
    root = Path(root).resolve(strict=True)
    config, dataset_path, legacy_root, dataset_relative, legacy_relative = _read_config(config_path, root)
    config_sha = sha256_file(config_path)
    dataset_sha = sha256_file(dataset_path)
    if dataset_sha != config["expected_dataset_sha256"]:
        raise ValueError(f"auxiliary dataset SHA-256 differs from the frozen source: {dataset_relative}")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if (not isinstance(dataset, dict) or dataset.get("schema_version") != DATASET_SCHEMA
            or dataset.get("purpose") != "ORIGINAL_TASK_AUXILIARY"
            or dataset.get("source_id") != "legacy_candidate_supervision_resources_2026-10-19"
            or dataset.get("roles_assigned") is not False
            or dataset.get("current_e_targets_derived") is not False
            or not isinstance(dataset.get("records"), list)):
        raise ValueError("auxiliary dataset does not satisfy the pinned source-only contract")
    records = [_check_record(record, index) for index, record in enumerate(dataset["records"])]
    record_ids = [record["expanded_image_id"] for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("auxiliary dataset contains duplicate expanded_image_id values")

    phase4_files = []
    selected = []
    image_paths = set()
    for record in records:
        if record["cohort"] != "phase4_original_500":
            if any(record["target_mask"].values()):
                raise ValueError("only original Phase 4 records may carry auxiliary training masks")
            continue
        input_record = record["input"]
        if (not isinstance(input_record, dict)
                or input_record.get("status") != "VERIFIED_MATCH"
                or input_record.get("condition") != "ORIGINAL_PHASE4_PACKET_JPEG"):
            raise ValueError(f"Phase 4 input is not a verified original packet JPEG: {record['expanded_image_id']}")
        relative = source_path(input_record.get("path", ""))
        if relative in image_paths:
            raise ValueError(f"duplicate Phase 4 input path: {relative}")
        image_paths.add(relative)
        image_path = (legacy_root / relative).resolve(strict=True)
        if not image_path.is_relative_to(legacy_root.resolve(strict=True)) or not image_path.is_file():
            raise ValueError(f"Phase 4 input resolves outside the configured legacy root: {relative}")
        digest = input_record.get("sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"Phase 4 input has an invalid SHA-256: {record['expanded_image_id']}")
        if sha256_file(image_path) != digest:
            raise ValueError(f"Phase 4 JPEG hash differs from the pinned dataset: {relative}")
        package_path = f"{legacy_relative}/{relative}"
        phase4_files.append({
            "record_id": record["expanded_image_id"],
            "legacy_relative_path": relative,
            "project_relative_path": package_path,
            "sha256": digest,
        })

        masks = record["target_mask"]
        if any(masks.values()):
            binding = record["source_binding"]
            non_target_blockers = [
                reason for reason in record["blocked_reasons"]
                if not (isinstance(reason, str) and reason.startswith("blank_target:"))
            ]
            if (record["source_annotation_status"] != "complete"
                    or record["source_uncertainty_flag"] != "no"
                    or record["phase4_version_changed_fields"]
                    or non_target_blockers):
                raise ValueError(f"masked target contradicts its source qualification: {record['expanded_image_id']}")
            if (binding.get("status") != "BOUND"
                    or any(not isinstance(binding.get(key), str) or _is_unknown(binding.get(key))
                           for key in ("individual_id", "source", "encounter_id"))):
                raise ValueError(f"masked target lacks known identity/source/encounter provenance: {record['expanded_image_id']}")
            for field, classes in AUXILIARY_CLASSES.items():
                if masks[field] and record["targets"][field] not in classes:
                    raise ValueError(f"unsupported original Phase 4 class {record['targets'][field]!r} for {field}")
            selected.append({
                "record_id": record["expanded_image_id"],
                "cohort": record["cohort"],
                "project_relative_path": package_path,
                "sha256": digest,
                "source_binding": binding,
                "targets": record["targets"],
                "target_mask": masks,
            })

    if len(phase4_files) != 500 or len(records) != 1000:
        raise ValueError("pinned auxiliary dataset must contain 1,000 records and 500 verified Phase 4 JPEGs")
    if not selected:
        raise ValueError("auxiliary source contains no fully qualified Phase 4 targets")
    identity_ids = {item["source_binding"]["individual_id"] for item in selected}
    validation_count = math.ceil(config["validation_fraction"] * len(identity_ids))
    if validation_count < 1 or validation_count >= len(identity_ids):
        raise ValueError("identity holdout leaves an empty fitting or validation population")
    ranked_identities = sorted(
        identity_ids,
        key=lambda identity: (
            hashlib.sha256(f"{config['seed']}:{identity}".encode("utf-8")).hexdigest(), identity,
        ),
    )
    validation_ids = set(ranked_identities[:validation_count])
    for item in selected:
        item["split"] = "validation" if item["source_binding"]["individual_id"] in validation_ids else "fit"
    fitting = [item for item in selected if item["split"] == "fit"]
    validation = [item for item in selected if item["split"] == "validation"]
    fit_identities = {item["source_binding"]["individual_id"] for item in fitting}
    validation_identity_ids = {item["source_binding"]["individual_id"] for item in validation}
    fit_hashes = {item["sha256"] for item in fitting}
    validation_hashes = {item["sha256"] for item in validation}
    fit_groups = {
        (item["source_binding"]["source"], item["source_binding"]["encounter_id"])
        for item in fitting
    }
    validation_groups = {
        (item["source_binding"]["source"], item["source_binding"]["encounter_id"])
        for item in validation
    }
    if fit_identities & validation_identity_ids:
        raise ValueError("global individual IDs cross the fitting/validation split")
    if fit_hashes & validation_hashes:
        raise ValueError("exact Phase 4 image hashes cross the fitting/validation split")
    if fit_groups & validation_groups:
        raise ValueError("known (source, encounter) groups cross the fitting/validation split")

    supports = {}
    for field, classes in AUXILIARY_CLASSES.items():
        field_support = {}
        for label in classes:
            source_count = sum(item["target_mask"][field] and item["targets"][field] == label for item in selected)
            fit_count = sum(item["split"] == "fit" and item["target_mask"][field]
                            and item["targets"][field] == label for item in selected)
            validation_support = sum(item["split"] == "validation" and item["target_mask"][field]
                                     and item["targets"][field] == label for item in selected)
            field_support[label] = {
                "source_count": source_count,
                "source_status": "SUPPORTED" if source_count else "SOURCE_UNSUPPORTED",
                "fit_count": fit_count,
                "fit_status": "PRESENT" if fit_count else "ABSENT",
                "validation_count": validation_support,
                "validation_status": "PRESENT" if validation_support else "ABSENT",
            }
        supports[field] = field_support

    all_records = []
    split_by_record = {item["record_id"]: item["split"] for item in selected}
    for record in records:
        all_records.append({
            "record_id": record["expanded_image_id"],
            "cohort": record["cohort"],
            "input": record["input"],
            "source_binding": record["source_binding"],
            "source_annotation_status": record["source_annotation_status"],
            "source_uncertainty_flag": record["source_uncertainty_flag"],
            "targets": record["targets"],
            "target_mask": record["target_mask"],
            "phase4_version_changed_fields": record["phase4_version_changed_fields"],
            "blocked_reasons": record["blocked_reasons"],
            "split": split_by_record.get(record["expanded_image_id"]),
        })

    implementation_hashes = _implementation_hashes(root)
    plan = {
        "schema_version": PLAN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "config": config,
        "config_relative_path": str(Path(config_path).resolve().relative_to(root)) if Path(config_path).resolve().is_relative_to(root) else str(Path(config_path).resolve()),
        "config_sha256": config_sha,
        "dataset": {"project_relative_path": dataset_relative, "sha256": dataset_sha, "schema_version": DATASET_SCHEMA,
                    "record_count": len(records), "source_id": dataset["source_id"]},
        "legacy_root_project_relative_path": legacy_relative,
        "source_selection": {
            "selected_count": len(selected),
            "selected_identity_count": len(identity_ids),
            "fit_count": len(fitting),
            "fit_identity_count": len(fit_identities),
            "validation_count": len(validation),
            "validation_identity_count": len(validation_identity_ids),
            "identity_rank": [
                {"individual_id": identity,
                 "rank_sha256": hashlib.sha256(f"{config['seed']}:{identity}".encode("utf-8")).hexdigest(),
                 "split": "validation" if identity in validation_ids else "fit"}
                for identity in ranked_identities
            ],
            "split_method": "IDENTITY_HASH_RANK_HOLDOUT",
            "future_locked_test": False,
        },
        "classes": {field: list(classes) for field, classes in AUXILIARY_CLASSES.items()},
        "class_support": supports,
        "phase4_images": phase4_files,
        "selected_records": selected,
        "all_record_provenance": all_records,
        "fingerprints": {
            "dataset_sha256": dataset_sha,
            "config_sha256": config_sha,
            "phase4_images_sha256": _canonical_sha256(phase4_files),
            "implementation_sha256": implementation_hashes,
            "implementation_manifest_sha256": _canonical_sha256(implementation_hashes),
            "git_base_commit": _git_base_commit(root, implementation_hashes),
        },
        "scope": "ORIGINAL_TASK_AUXILIARY_DEVELOPMENT_VALIDATION_NOT_E_OR_IDENTITY_VALIDITY",
    }
    return config, plan, selected, phase4_files


def prepare_auxiliary(config_path: Path = ROOT / "configs/auxiliary_training.yaml", *, root: Path = ROOT) -> dict:
    """Verify the pinned source, every Phase 4 JPEG, the split, and class support without model imports."""
    _, plan, _, _ = _prepare_auxiliary(config_path, root)
    return plan


def _plan_sha256(plan: dict) -> str:
    return _canonical_sha256(plan)


def _check_summary(plan: dict) -> dict:
    selection = plan["source_selection"]
    return {
        "status": "METADATA_AND_INPUTS_CHECKED_NOT_MODEL_VALIDATED",
        "plan": {
            "schema_version": plan["schema_version"],
            "pipeline_version": plan["pipeline_version"],
            "sha256": _plan_sha256(plan),
            "seed": plan["config"]["seed"],
            "validation_fraction": plan["config"]["validation_fraction"],
            "split_method": selection["split_method"],
            "future_locked_test": selection["future_locked_test"],
        },
        "dataset": plan["dataset"],
        "source_selection": {key: value for key, value in selection.items() if key != "identity_rank"},
        "phase4_verified_image_count": len(plan["phase4_images"]),
        "class_support": plan["class_support"],
        "learning_roles_registered": False,
        "current_e_targets_derived": False,
    }


def check_auxiliary(
    config_path: Path = ROOT / "configs/auxiliary_training.yaml",
    *,
    persistent_root: Path | None = None,
    root: Path = ROOT,
) -> dict:
    summary = _check_summary(prepare_auxiliary(config_path, root=root))
    summary["persistent_storage"] = (
        verify_persistent_root(persistent_root)
        if persistent_root is not None
        else {"status": "UNVERIFIED_NOT_REQUESTED", "restart_durability": "NOT_VERIFIED"}
    )
    if persistent_root is not None:
        summary["coordination_qualification"] = inspect_coordination_qualification(
            persistent_root, summary["persistent_storage"],
        )
    return summary


def _read_json(path: Path, context: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{context} cannot be read: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{context} must contain a JSON object")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_progress(attempt_path: Path, stage: str | None = None, **updates) -> None:
    progress_path = Path(attempt_path) / "progress.json"
    progress = _read_json(progress_path, "auxiliary session progress")
    if stage is not None:
        progress["stage"] = stage
    progress.update({"updated_at_utc": _utc_now(), **updates})
    _durable_write_json(progress_path, progress)


def _sync_auxiliary_checkpoint(folder: Path) -> None:
    """Flush the safetensors payload and both directory entries before completion."""
    folder = Path(folder)
    tensor_path = folder / "checkpoint.safetensors"
    with tensor_path.open("rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    fsync_directory(folder)
    fsync_directory(folder.parent)


def _load_image_tensor(path: Path, image_size: int, torch, device):
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    pixels = (pixels - np.asarray(IMAGE_MEAN, dtype=np.float32)) / np.asarray(IMAGE_STD, dtype=np.float32)
    chw = np.transpose(pixels, (2, 0, 1)).copy()
    return torch.from_numpy(chw).to(device=device, dtype=torch.float32)


def _fit_fixed_epochs(
    model,
    optimizer,
    train_indices: list[int],
    labels: dict,
    masks: dict,
    load_batch: Callable[[list[int]], object],
    loss_function: Callable[[dict, dict, dict], dict],
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    start_epoch: int = 0,
    history: list[float] | None = None,
    order_history: list[str] | None = None,
    shuffle_generator=None,
    checkpoint_callback: Callable[[int, list[float], list[str], float], None] | None = None,
    can_start_epoch: Callable[[int], bool] | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> list[float]:
    """Run fixed shuffled AdamW epochs and publish only complete-epoch checkpoints."""
    import torch

    if shuffle_generator is None:
        shuffle_generator = torch.Generator(device="cpu").manual_seed(seed)
    history = [] if history is None else list(history)
    order_history = [] if order_history is None else list(order_history)
    if (isinstance(start_epoch, bool) or not isinstance(start_epoch, int)
            or start_epoch != len(history) or start_epoch != len(order_history)
            or not 0 <= start_epoch <= epochs):
        raise ValueError("resume epoch, loss history, and shuffle-order history must agree")
    for epoch in range(start_epoch, epochs):
        if can_start_epoch is not None and not can_start_epoch(epoch + 1):
            break
        epoch_started = time.monotonic()
        model.train()
        order = torch.randperm(len(train_indices), generator=shuffle_generator).tolist()
        order_digest = hashlib.sha256(
            json.dumps(order, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        order_history.append(order_digest)
        epoch_total = 0.0
        epoch_records = 0
        batch_count = math.ceil(len(order) / batch_size)
        for start in range(0, len(order), batch_size):
            indices = [train_indices[order[position]] for position in range(start, min(start + batch_size, len(order)))]
            image_batch = load_batch(indices)
            index_tensor = torch.tensor(indices, dtype=torch.int64, device=image_batch.device)
            batch_labels = {field: value.index_select(0, index_tensor) for field, value in labels.items()}
            batch_masks = {field: value.index_select(0, index_tensor) for field, value in masks.items()}
            optimizer.zero_grad(set_to_none=True)
            terms = loss_function(model(image_batch), batch_labels, batch_masks)
            loss = terms["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite auxiliary loss at epoch {epoch + 1}")
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"nonfinite gradient for {name} at epoch {epoch + 1}")
            optimizer.step()
            epoch_total += float(loss.detach().item()) * len(indices)
            epoch_records += len(indices)
            if progress_callback is not None:
                progress_callback({
                    "epoch": epoch + 1,
                    "batch": min(start // batch_size + 1, batch_count),
                    "batch_count": batch_count,
                    "completed_epoch": len(history),
                    "records_seen_in_epoch": epoch_records,
                })
        history.append(epoch_total / epoch_records)
        epoch_seconds = time.monotonic() - epoch_started
        if checkpoint_callback is not None:
            checkpoint_callback(epoch + 1, list(history), list(order_history), epoch_seconds)
    if start_epoch == epochs and len(history) != epochs:
        raise ValueError("completed run is missing one or more committed epoch losses")
    return history


def _device_metadata(torch, expected_gpu_name: str) -> dict:
    if platform.python_version_tuple()[:2] != ("3", "11"):
        raise RuntimeError(f"training requires Python 3.11; found {platform.python_version()}")
    if str(torch.__version__).split("+", 1)[0] != "2.8.0":
        raise RuntimeError(f"training requires torch 2.8.0; found {torch.__version__}")
    transformer_version = importlib.metadata.version("transformers")
    if transformer_version != "4.57.1":
        raise RuntimeError(f"training requires transformers 4.57.1; found {transformer_version}")
    package_versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "Pillow", "PyYAML", "safetensors", "huggingface-hub")
    }
    if not torch.cuda.is_available():
        raise RuntimeError("the fixed auxiliary run requires CUDA; CPU fallback is disabled")
    device_index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device_index)
    gpu_name = torch.cuda.get_device_name(device_index)
    if gpu_name != expected_gpu_name:
        raise RuntimeError(f"training requires {expected_gpu_name}; found {gpu_name}")
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    ).stdout.strip().splitlines()
    if not driver or any(not item.strip() for item in driver):
        raise RuntimeError("nvidia-smi did not report a driver version")
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "transformers_version": transformer_version,
        "package_versions": package_versions,
        "cuda_runtime_version": torch.version.cuda,
        "cuda_driver_versions": [item.strip() for item in driver],
        "gpu_name": gpu_name,
        "gpu_device_index": device_index,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "gpu_compute_capability": list(torch.cuda.get_device_capability(device_index)),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def _validate_model_config(backbone, model_spec: dict) -> None:
    model_config = backbone.config
    actual = {
        "hidden_size": getattr(model_config, "hidden_size", None),
        "num_hidden_layers": getattr(model_config, "num_hidden_layers", None),
        "patch_size": getattr(model_config, "patch_size", None),
    }
    for key in actual:
        if actual[key] != model_spec[key]:
            raise ValueError(f"downloaded model {key} differs from the pinned configuration")


def _evaluate(model, records: list[dict], image_loader: Callable[[dict], object], class_names: dict, batch_size: int) -> dict:
    import torch

    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            group = records[start:start + batch_size]
            pixels = torch.stack([image_loader(record) for record in group])
            logits = model(pixels)
            if set(logits) != set(class_names):
                raise ValueError("auxiliary model outputs differ from the frozen class fields")
            for index, record in enumerate(group):
                record_prediction = {
                    "record_id": record["record_id"],
                    "sha256": record["sha256"],
                    "labels": {},
                    "masks": {},
                    "probabilities": {},
                    "log_probabilities": {},
                }
                for field, classes in class_names.items():
                    score = logits[field][index]
                    if score.shape != (len(classes),) or not torch.isfinite(score).all():
                        raise FloatingPointError(f"invalid auxiliary logits for {field}")
                    log_prob = torch.log_softmax(score, dim=0)
                    record_prediction["labels"][field] = record["targets"][field] if record["target_mask"][field] else None
                    record_prediction["masks"][field] = bool(record["target_mask"][field])
                    record_prediction["probabilities"][field] = torch.exp(log_prob).cpu().tolist()
                    record_prediction["log_probabilities"][field] = log_prob.cpu().tolist()
                predictions.append(record_prediction)
    return {"schema_version": "pferi.auxiliary_validation_predictions.1", "records": predictions}


def _report_from_predictions(plan: dict, predictions: dict, run_status: str) -> dict:
    classes_by_field = plan["classes"]
    expected = {
        item["record_id"]: item
        for item in plan["selected_records"] if item["split"] == "validation"
    }
    actual_ids = [row.get("record_id") for row in predictions["records"]]
    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected):
        raise ValueError("saved predictions do not exactly cover the held-out identity records")
    for row in predictions["records"]:
        record = expected[row["record_id"]]
        if row.get("sha256") != record["sha256"]:
            raise ValueError(f"saved prediction image hash differs for {row['record_id']}")
        for field in classes_by_field:
            label = record["targets"][field] if record["target_mask"][field] else None
            if (row.get("labels", {}).get(field) != label
                    or row.get("masks", {}).get(field) is not record["target_mask"][field]):
                raise ValueError(f"saved target or mask differs for {row['record_id']} field {field}")
    fit_counts = {
        field: [plan["class_support"][field][label]["fit_count"] for label in classes]
        for field, classes in classes_by_field.items()
    }
    validation_rows = predictions["records"]
    field_reports = {}
    for field, classes in classes_by_field.items():
        supports = [0] * len(classes)
        correct = total = 0
        model_loss = baseline_loss = 0.0
        prior_counts = fit_counts[field]
        prior_denominator = sum(prior_counts) + 0.5 * len(classes)
        prior_probabilities = [(count + 0.5) / prior_denominator for count in prior_counts]
        class_index = {label: index for index, label in enumerate(classes)}
        for row in validation_rows:
            if not row["masks"][field]:
                continue
            label = row["labels"][field]
            if label not in class_index:
                raise ValueError(f"saved validation label is outside the pinned {field} classes")
            truth = class_index[label]
            probabilities = row["probabilities"][field]
            log_probabilities = row["log_probabilities"][field]
            if len(probabilities) != len(classes) or len(log_probabilities) != len(classes):
                raise ValueError(f"saved validation probabilities have an invalid shape for {field}")
            predicted = max(range(len(classes)), key=probabilities.__getitem__)
            correct += predicted == truth
            supports[truth] += 1
            total += 1
            model_loss -= log_probabilities[truth]
            baseline_loss -= math.log(prior_probabilities[truth])
        recalls = {
            label: (None if supports[index] == 0 else sum(
                row["masks"][field] and class_index[row["labels"][field]] == index
                and max(range(len(classes)), key=row["probabilities"][field].__getitem__) == index
                for row in validation_rows
            ) / supports[index])
            for index, label in enumerate(classes)
        }
        support_detail = {}
        for index, label in enumerate(classes):
            support_detail[label] = {
                "source_count": plan["class_support"][field][label]["source_count"],
                "source_status": plan["class_support"][field][label]["source_status"],
                "fit_count": prior_counts[index],
                "validation_count": supports[index],
                "validation_recall": recalls[label],
            }
        field_reports[field] = {
            "validation_count": total,
            "accuracy": correct / total if total else None,
            "categorical_log_loss": model_loss / total if total else None,
            "fitted_smoothed_prior_log_loss": baseline_loss / total if total else None,
            "classes": support_detail,
        }
    active = [field_reports[field] for field in sorted(field_reports) if field_reports[field]["categorical_log_loss"] is not None]
    model_mean = sum(value["categorical_log_loss"] for value in active) / len(active) if active else None
    prior_mean = sum(value["fitted_smoothed_prior_log_loss"] for value in active) / len(active) if active else None
    if run_status != "COMPLETED":
        disposition = "INCOMPLETE_RUN"
    elif model_mean is None or prior_mean is None:
        disposition = "NO_IMPROVEMENT_UNDER_FIXED_RUN"
    else:
        disposition = "DESCRIPTIVE_IMPROVEMENT_ONLY" if model_mean < prior_mean else "NO_IMPROVEMENT_UNDER_FIXED_RUN"
    return {
        "schema_version": REPORT_SCHEMA,
        "status": run_status,
        "decision": disposition,
        "scope": "DEVELOPMENT_VALIDATION_ONLY_NOT_FRESH_LOCKED_TEST_E_IDENTITY_VALIDITY_OR_CURRENT_E",
        "plan_sha256": _plan_sha256(plan),
        "validation_records": len(validation_rows),
        "mean_categorical_log_loss": model_mean,
        "mean_fitted_smoothed_prior_log_loss": prior_mean,
        "fields": field_reports,
    }


def _training_bindings(plan: dict, hardware: dict, base_backbone_sha256: str) -> dict:
    config = plan["config"]
    return {
        "schema_version": "pferi.auxiliary_training_bindings.1",
        "pipeline_version": PIPELINE_VERSION,
        "plan_sha256": _plan_sha256(plan),
        "source_fingerprints": plan["fingerprints"],
        "source_image_sha256_by_record": {
            item["record_id"]: item["sha256"] for item in plan["phase4_images"]
        },
        "classes": plan["classes"],
        "model": {
            "id": config["model"]["id"],
            "revision": config["model"]["revision"],
            "base_backbone_sha256": base_backbone_sha256,
        },
        "preprocessing": {
            "input_size": config["model"]["input_size"],
            "image_mode": "EXIF_ORIENTED_FULL_FRAME_RGB",
            "resize": "BILINEAR",
            "normalization_mean": list(IMAGE_MEAN),
            "normalization_std": list(IMAGE_STD),
        },
        "training": config["training"],
        "seed": config["seed"],
        "environment": hardware,
    }


def _known_epoch_durations(job_root: Path) -> list[float]:
    candidates = []
    for attempt in sorted((Path(job_root) / "attempts").glob("attempt_[0-9][0-9][0-9][0-9]")):
        progress_path = attempt / "progress.json"
        if not progress_path.is_file():
            continue
        progress = _read_json(progress_path, f"progress for {attempt.name}")
        values = progress.get("epoch_durations_seconds", [])
        if not isinstance(values, list):
            raise ValueError(f"epoch duration history is invalid in {attempt.name}")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"epoch duration history is invalid in {attempt.name}")
        candidates.append((len(values), attempt.name, [float(value) for value in values]))
    return max(candidates, default=(0, "", []))[2]


def _worker(job_root: Path, attempt_path: Path, project_root: Path, hard_deadline: float) -> None:
    worker_started = time.monotonic()
    job_root = Path(job_root)
    attempt_path = Path(attempt_path)
    root = Path(project_root).resolve(strict=True)
    owner_token = os.environ.get("PFERI_AUXILIARY_OWNER_TOKEN", "")
    verify_ownership(job_root, owner_token)

    def progress(*args, **updates):
        verify_ownership(job_root, owner_token)
        _write_progress(*args, **updates)

    run = _read_json(job_root / "run.json", "auxiliary job summary")
    plan = _read_json(job_root / "plan.json", "auxiliary plan")
    if _plan_sha256(plan) != run.get("plan_sha256"):
        raise ValueError("auxiliary plan changed before worker startup")
    selected = plan["selected_records"]
    image_paths = {}
    for item in plan["phase4_images"]:
        path = (root / item["project_relative_path"]).resolve(strict=True)
        if not path.is_relative_to(root) or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Phase 4 input changed before worker startup: {item['project_relative_path']}")
        image_paths[item["record_id"]] = path
    progress(attempt_path, "CHECKING_RUNTIME", completed_epoch=0)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import random

    import torch
    from transformers import AutoModel

    config = plan["config"]
    device_meta = _device_metadata(torch, config["expected_gpu_name"])
    device = torch.device("cuda", device_meta["gpu_device_index"])
    progress(attempt_path, "SETTING_DETERMINISM", hardware=device_meta, completed_epoch=0)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(device)

    progress(attempt_path, "LOADING_PINNED_BACKBONE", hardware=device_meta, completed_epoch=0)
    model_spec = config["model"]
    model_load_started = time.monotonic()
    backbone = AutoModel.from_pretrained(
        model_spec["id"], revision=model_spec["revision"], use_safetensors=True,
        trust_remote_code=False, attn_implementation="eager",
    )
    _validate_model_config(backbone, model_spec)
    backbone = backbone.float()
    from pferi.auxiliary_state import (
        find_training_checkpoint,
        model_fingerprint,
        restore_training_checkpoint,
        save_training_checkpoint,
    )
    from pferi.evidence import (
        ImageFactorAuxiliaryEncoder,
        auxiliary_factor_loss,
        save_auxiliary_checkpoint,
    )

    base_fingerprint = model_fingerprint(backbone)
    bindings = _training_bindings(plan, device_meta, base_fingerprint)
    bindings_path = job_root / "bindings.json"
    if bindings_path.exists():
        existing_bindings = _read_json(bindings_path, "persistent auxiliary model/environment bindings")
        if existing_bindings != bindings:
            raise ValueError("loaded backbone, source, configuration, or runtime profile differs from the persistent job bindings")
    else:
        verify_ownership(job_root, owner_token)
        _durable_write_json(bindings_path, bindings, exclusive=True)
    bindings_sha256 = sha256_file(bindings_path)
    progress(
        attempt_path, "INITIALIZING_TRAINING_STATE", hardware=device_meta,
        base_backbone_sha256=base_fingerprint, bindings_sha256=bindings_sha256, completed_epoch=0,
    )
    backbone = backbone.to(device)
    model = ImageFactorAuxiliaryEncoder(backbone).to(device=device, dtype=torch.float32)
    model_load_seconds = time.monotonic() - model_load_started
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("auxiliary encoder has no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable, lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    shuffle_generator = torch.Generator(device="cpu").manual_seed(seed)

    class_indexes = {
        field: {label: index for index, label in enumerate(classes)}
        for field, classes in AUXILIARY_CLASSES.items()
    }
    labels = {
        field: torch.tensor(
            [class_indexes[field][record["targets"][field]] if record["target_mask"][field] else -1
             for record in selected],
            dtype=torch.int64, device=device,
        )
        for field in AUXILIARY_CLASSES
    }
    masks = {
        field: torch.tensor([record["target_mask"][field] for record in selected], dtype=torch.bool, device=device)
        for field in AUXILIARY_CLASSES
    }
    record_index = {record["record_id"]: index for index, record in enumerate(selected)}
    fit_indices = [record_index[item["record_id"]] for item in selected if item["split"] == "fit"]
    validation_records = [item for item in selected if item["split"] == "validation"]

    checkpoint_root = job_root / "checkpoints"
    latest = find_training_checkpoint(checkpoint_root, expected_bindings=bindings)
    if latest is None:
        history = []
        order_history = []
        completed_epoch = 0
        verify_ownership(job_root, owner_token)
        latest = save_training_checkpoint(
            checkpoint_root, model, optimizer, shuffle_generator,
            completed_epoch=0, history=history, bindings=bindings, order_history=order_history,
        )
    else:
        restored = restore_training_checkpoint(
            Path(latest["checkpoint_path"]), model, optimizer, shuffle_generator,
            expected_bindings=bindings,
        )
        history = restored["history"]
        order_history = restored["order_history"]
        if order_history is None:
            raise ValueError("persistent checkpoint is missing deterministic epoch-order history")
        completed_epoch = restored["completed_epoch"]
    checkpoint_path = Path(latest["checkpoint_path"])
    epoch_durations = _known_epoch_durations(job_root)
    if completed_epoch < len(epoch_durations):
        epoch_durations = epoch_durations[:completed_epoch]
    progress(
        attempt_path, "CHECKPOINT_RESTORED", hardware=device_meta,
        completed_epoch=completed_epoch, checkpoint_path=str(checkpoint_path),
        checkpoint_manifest_sha256=latest["manifest_sha256"],
        training_loss_history=history, epoch_durations_seconds=epoch_durations,
        bindings_sha256=bindings_sha256,
    )

    def load_batch(indices: list[int]):
        return torch.stack([
            _load_image_tensor(image_paths[selected[index]["record_id"]], model_spec["input_size"], torch, device)
            for index in indices
        ])

    budget = config["budget"]
    checkpoint_guard = budget["checkpoint_guard_seconds"]
    last_progress = time.monotonic()
    progress_history = list(history)

    def can_start_epoch(next_epoch: int) -> bool:
        estimate = epoch_durations[-1] if epoch_durations else 0.0
        return time.monotonic() + estimate + checkpoint_guard < hard_deadline

    def checkpoint_epoch(epoch: int, losses: list[float], orders: list[str], epoch_seconds: float) -> None:
        nonlocal latest, progress_history, order_history
        verify_ownership(job_root, owner_token)
        latest = save_training_checkpoint(
            checkpoint_root, model, optimizer, shuffle_generator,
            completed_epoch=epoch, history=losses, bindings=bindings, order_history=orders,
        )
        epoch_durations.append(epoch_seconds)
        progress_history = list(losses)
        order_history = list(orders)
        progress(
            attempt_path, f"TRAINING_EPOCH_{epoch}", status="RUNNING",
            completed_epoch=epoch, checkpoint_path=latest["checkpoint_path"],
            checkpoint_manifest_sha256=latest["manifest_sha256"],
            training_loss_history=losses, epoch_durations_seconds=epoch_durations,
        )
        print(f"committed epoch {epoch}/{config['training']['epochs']}", flush=True)

    def update_batch_progress(batch: dict) -> None:
        nonlocal last_progress
        now = time.monotonic()
        if now - last_progress < 5:
            return
        last_progress = now
        progress(
            attempt_path, "TRAINING_FIXED_EPOCHS", status="RUNNING",
            completed_epoch=len(progress_history), in_progress_epoch=batch["epoch"],
            batch_progress=batch,
            training_loss_history=progress_history, epoch_durations_seconds=epoch_durations,
        )
        print(
            f"epoch {batch['epoch']}/{config['training']['epochs']} batch "
            f"{batch['batch']}/{batch['batch_count']}", flush=True,
        )

    training_started = time.monotonic()
    history = _fit_fixed_epochs(
        model, optimizer, fit_indices, labels, masks, load_batch, auxiliary_factor_loss,
        epochs=config["training"]["epochs"], batch_size=config["training"]["batch_size"],
        seed=seed, start_epoch=completed_epoch, history=history, order_history=order_history,
        shuffle_generator=shuffle_generator,
        checkpoint_callback=checkpoint_epoch,
        can_start_epoch=can_start_epoch,
        progress_callback=update_batch_progress,
    )
    training_seconds = time.monotonic() - training_started
    if len(history) < config["training"]["epochs"]:
        progress(
            attempt_path, "PAUSED_AT_EPOCH_BOUNDARY", status="PAUSED",
            completed_epoch=len(history), training_loss_history=history,
            epoch_durations_seconds=epoch_durations,
            checkpoint_path=str(latest["checkpoint_path"]),
            checkpoint_manifest_sha256=latest["manifest_sha256"],
        )
        return

    progress(attempt_path, "VALIDATING_FINAL_EPOCH", status="RUNNING", completed_epoch=len(history))
    validation_started = time.monotonic()
    predictions = _evaluate(
        model, validation_records,
        lambda record: _load_image_tensor(image_paths[record["record_id"]], model_spec["input_size"], torch, device),
        {field: list(classes) for field, classes in AUXILIARY_CLASSES.items()},
        config["training"]["batch_size"],
    )
    validation_seconds = time.monotonic() - validation_started
    verify_ownership(job_root, owner_token)
    _durable_write_json(attempt_path / "predictions.json", predictions, exclusive=True)
    verify_ownership(job_root, owner_token)
    _durable_write_json(attempt_path / "training_curves.json", {
        "schema_version": "pferi.auxiliary_training_curves.2",
        "epochs": list(range(1, len(history) + 1)),
        "training_loss": history,
        "epoch_order_sha256": order_history,
        "validation_used_for_training_choices": False,
    }, exclusive=True)
    progress(attempt_path, "SAVING_FINAL_DELTA", status="RUNNING", completed_epoch=len(history))
    checkpoint_started = time.monotonic()
    verify_ownership(job_root, owner_token)
    save_auxiliary_checkpoint(model, attempt_path / "checkpoint", model_spec)
    _sync_auxiliary_checkpoint(attempt_path / "checkpoint")
    checkpoint_seconds = time.monotonic() - checkpoint_started
    torch.cuda.synchronize(device)
    progress(
        attempt_path, "AWAITING_PARENT_FINALIZATION", status="FINALIZING",
        completed_epoch=len(history), checkpoint_path=str(latest["checkpoint_path"]),
        checkpoint_manifest_sha256=latest["manifest_sha256"],
        hardware=device_meta,
        timings={
            "backbone_load_including_download_seconds": model_load_seconds,
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
            "checkpoint_write_seconds": checkpoint_seconds,
            "worker_seconds": time.monotonic() - worker_started,
        },
        peak_memory_bytes={
            "allocated": int(torch.cuda.max_memory_allocated(device)),
            "reserved": int(torch.cuda.max_memory_reserved(device)),
        },
    )


def _worker_entry(job_root: Path, attempt_path: Path, project_root: Path, hard_deadline: float) -> None:
    attempt_path = Path(attempt_path)
    try:
        _worker(job_root, attempt_path, project_root, hard_deadline)
    except BaseException as error:
        failure = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        try:
            verify_ownership(job_root, os.environ.get("PFERI_AUXILIARY_OWNER_TOKEN", ""))
            _write_progress(
                attempt_path,
                status="PAUSED" if isinstance(error, TimeoutError) else "FAILED",
                failure=failure,
            )
        finally:
            traceback.print_exc()
        raise


def _worker_command(
    job_root: Path,
    attempt_path: Path,
    hard_deadline: float,
    root: Path = ROOT,
    *, owner_token: str = "",
) -> list[str]:
    code = """import os
import signal
import sys
import time
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PFERI_AUXILIARY_OWNER_TOKEN'] = sys.argv[6]
def _timeout(signum, frame):
    raise TimeoutError('session hard deadline reached')
signal.signal(signal.SIGALRM, _timeout)
deadline = float(sys.argv[5])
signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
sys.path.insert(0, sys.argv[3])
from pferi.auxiliary_training import _worker_entry
_worker_entry(sys.argv[1], sys.argv[2], sys.argv[4], deadline)
"""
    return [
        sys.executable, "-c", code, str(job_root), str(attempt_path),
        str(Path(root).resolve() / "src"), str(Path(root).resolve()), str(hard_deadline), owner_token,
    ]


class WorkerTerminationUnconfirmed(RuntimeError):
    """The parent cannot finalize/refund while its worker may survive."""

    worker_unreaped = True


def _stop_process(process: subprocess.Popen, *, terminate_timeout: float = 5.0) -> int:
    if process.poll() is not None:
        return process.returncode
    try:
        process.terminate()
    except ProcessLookupError:
        pass
    try:
        return process.wait(timeout=terminate_timeout)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        return process.wait(timeout=terminate_timeout)


def _run_worker_process(
    command: list[str], attempt_path: Path, timeout: float, *,
    root: Path = ROOT, ownership: Ownership,
) -> dict:
    ownership.verify()
    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with (attempt_path / "stdout.log").open("ab") as stdout, (attempt_path / "stderr.log").open("ab") as stderr:
        process = subprocess.Popen(
            command, cwd=root, env=env, stdout=stdout, stderr=stderr,
            pass_fds=(ownership.lock_fd,),
        )
        timed_out = False
        try:
            ownership.mark_worker_started(process.pid)
            exit_code = process.wait(timeout=max(0.0, timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                exit_code = _stop_process(process)
            except BaseException as stop_error:
                raise WorkerTerminationUnconfirmed(
                    "worker termination is unconfirmed; retain ownership and charge the full reserved grant"
                ) from stop_error
        except BaseException as error:
            try:
                error.worker_exit_code = _stop_process(process)
                ownership.mark_worker_exited(error.worker_exit_code, clean=False)
            except BaseException as stop_error:
                raise WorkerTerminationUnconfirmed(
                    "interrupted parent could not confirm worker termination; retain the full grant"
                ) from stop_error
            raise
        ownership.mark_worker_exited(exit_code, clean=exit_code == 0 and not timed_out)
        stdout.flush()
        stderr.flush()
        os.fsync(stdout.fileno())
        os.fsync(stderr.fileno())
    return {"exit_code": exit_code, "timed_out": timed_out}


def _artifacts(output: Path, *, exclude_result: bool = False) -> dict[str, str]:
    return {
        item.relative_to(output).as_posix(): sha256_file(item)
        for item in sorted(output.rglob("*"))
        if item.is_file()
        and item.name != "execution.lock"
        and item.name != "progress.json"
        and not (exclude_result and item.name == "result.json")
    }


def _file_tail(path: Path, maximum_bytes: int = 4000) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - maximum_bytes))
        return handle.read(maximum_bytes).decode("utf-8", errors="replace")


def _validate_session_seconds(max_seconds: int, budget: dict) -> None:
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, int) or not 1 <= max_seconds <= budget["max_seconds"]:
        raise ValueError(f"--max-seconds must be a positive integer no greater than {budget['max_seconds']}")
    minimum_reserve = budget["shutdown_guard_seconds"] + PARENT_FINALIZATION_GUARD_SECONDS
    if max_seconds <= minimum_reserve:
        raise ValueError(
            f"--max-seconds must exceed the {minimum_reserve}-second shutdown and parent-finalization reserve"
        )


def _validate_job_location(job_root: Path, persistent: dict, project_root: Path, plan: dict | None = None) -> Path:
    storage_root = Path(persistent["path"]).resolve(strict=True)
    job_root = Path(job_root).expanduser().resolve(strict=False)
    if job_root == storage_root or not job_root.is_relative_to(storage_root):
        raise ValueError("auxiliary job output must be a child of the explicitly verified persistent NAS root")
    project_root = Path(project_root).resolve(strict=True)
    protected = [(project_root / "local_data").resolve()]
    if plan is not None:
        protected.extend([
            (project_root / plan["legacy_root_project_relative_path"]).resolve(),
            (project_root / plan["dataset"]["project_relative_path"]).resolve().parent,
        ])
    if any(job_root.is_relative_to(path) for path in protected):
        raise ValueError("auxiliary job output must stay outside the project dataset and frozen local data")
    mount_path = job_root if job_root.exists() else job_root.parent
    while not mount_path.exists() and mount_path != mount_path.parent:
        mount_path = mount_path.parent
    if not mount_path.is_dir():
        raise ValueError(f"auxiliary job ancestor is not a directory: {mount_path}")
    job_mount = persistent_mount_profile(mount_path)
    if any(
        job_mount.get(key) != persistent.get(key)
        for key in ("mountpoint", "filesystem_type", "mount_source_sha256")
    ):
        raise RuntimeError("auxiliary job path resolves to a different mount than the verified persistent NAS root")
    return job_root


def _storage_profile_matches(saved: dict, current: dict) -> bool:
    keys = ("path", "mountpoint", "filesystem_type", "mount_source_sha256")
    return all(saved.get(key) == current.get(key) for key in keys)


def _run_summary_write(job_root: Path, run: dict) -> None:
    run["updated_at_utc"] = _utc_now()
    _durable_write_json(Path(job_root) / "run.json", run)


def _mark_budget_violation(run: dict, entry: dict, observed_elapsed: float, cap_seconds: int, session_status: str) -> dict:
    violation = {
        "status": "PROGRAM_BUDGET_EXCEEDED",
        "session_status_before_violation": session_status,
        "program_budget_seconds": cap_seconds,
        "observed_elapsed_seconds": float(observed_elapsed),
        "observed_overrun_seconds": max(0.0, float(observed_elapsed) - cap_seconds),
        "limit": "PROGRAM_CONTROLLED_WALL_TIME; OS_OR_NAS_BLOCKING_MAY_OVERRUN_THIS_BOUND",
    }
    entry["observed_elapsed_seconds"] = float(observed_elapsed)
    entry["budget_violation"] = violation
    run["budget_violation"] = violation
    run["status"] = "BUDGET_VIOLATION"
    run["session_status_before_budget_violation"] = session_status
    run["failure"] = {
        "type": "SessionBudgetExceeded",
        "message": "the accepted program session exceeded --max-seconds; further grants are blocked",
    }
    run["finished_at_utc"] = None
    run["report_path"] = None
    return violation


def _require_v2_run(job_root: Path) -> dict:
    run = _read_json(Path(job_root) / "run.json", "auxiliary job summary")
    if run.get("schema_version") == LEGACY_RUN_SCHEMA:
        raise ValueError(
            "schema-1 auxiliary runs have no optimizer or RNG checkpoint state and cannot be resumed; start a new job"
        )
    if run.get("schema_version") != RUN_SCHEMA:
        raise ValueError("auxiliary job summary has an unsupported schema")
    attempts = run.get("attempts")
    if (not isinstance(attempts, list)
            or any(not isinstance(item, dict) or not isinstance(item.get("attempt_id"), str)
                   for item in attempts)
            or len({item["attempt_id"] for item in attempts}) != len(attempts)):
        raise ValueError("auxiliary job summary has an invalid or duplicate session history")
    return run


def _expected_static_bindings(plan: dict) -> dict:
    config = plan["config"]
    return {
        "schema_version": "pferi.auxiliary_training_bindings.1",
        "pipeline_version": PIPELINE_VERSION,
        "plan_sha256": _plan_sha256(plan),
        "source_fingerprints": plan["fingerprints"],
        "source_image_sha256_by_record": {
            item["record_id"]: item["sha256"] for item in plan["phase4_images"]
        },
        "classes": plan["classes"],
        "model": {"id": config["model"]["id"], "revision": config["model"]["revision"]},
        "preprocessing": {
            "input_size": config["model"]["input_size"],
            "image_mode": "EXIF_ORIENTED_FULL_FRAME_RGB",
            "resize": "BILINEAR",
            "normalization_mean": list(IMAGE_MEAN),
            "normalization_std": list(IMAGE_STD),
        },
        "training": config["training"],
        "seed": config["seed"],
    }


def _validate_saved_bindings(job_root: Path, plan: dict) -> dict | None:
    path = Path(job_root) / "bindings.json"
    if not path.is_file():
        checkpoints = Path(job_root) / "checkpoints"
        if checkpoints.is_dir() and any(checkpoints.glob("epoch_[0-9][0-9][0-9][0-9]")):
            raise ValueError("published training checkpoints exist without their persistent model/environment bindings")
        return None
    bindings = _read_json(path, "persistent auxiliary model/environment bindings")
    expected = _expected_static_bindings(plan)
    for key, value in expected.items():
        if key == "model":
            observed = bindings.get("model")
            if not isinstance(observed, dict) or any(observed.get(name) != item for name, item in value.items()):
                raise ValueError("persistent auxiliary pretrained model identity differs from the current plan")
        elif bindings.get(key) != value:
            raise ValueError(f"persistent auxiliary {key} binding differs from the current source or protocol")
    if not isinstance(bindings.get("model", {}).get("base_backbone_sha256"), str):
        raise ValueError("persistent auxiliary bindings have no verified pretrained backbone fingerprint")
    base_hash = bindings["model"]["base_backbone_sha256"]
    if len(base_hash) != 64 or any(character not in "0123456789abcdef" for character in base_hash):
        raise ValueError("persistent auxiliary pretrained backbone fingerprint is invalid")
    if not isinstance(bindings.get("environment"), dict):
        raise ValueError("persistent auxiliary bindings have no runtime environment profile")
    return bindings


def _checkpoint_status(job_root: Path, bindings: dict | None) -> dict | None:
    from pferi.auxiliary_state import find_training_checkpoint

    checkpoint_root = Path(job_root) / "checkpoints"
    if not checkpoint_root.exists():
        return None
    return find_training_checkpoint(checkpoint_root, expected_bindings=bindings)


def _validate_resume_checkpoint_state(
    job_root: Path,
    run: dict,
    checkpoint: dict | None,
    bindings: dict | None,
) -> dict | None:
    """Require the published state to preserve every durable completed-epoch claim."""
    run_epoch = run.get("completed_epoch", 0)
    if isinstance(run_epoch, bool) or not isinstance(run_epoch, int) or not 0 <= run_epoch <= 20:
        raise ValueError("persistent auxiliary run has an invalid completed-epoch summary")

    references = []
    summary_checkpoint = run.get("latest_checkpoint")
    if summary_checkpoint is not None:
        if (not isinstance(summary_checkpoint, dict)
                or isinstance(summary_checkpoint.get("completed_epoch"), bool)
                or not isinstance(summary_checkpoint.get("completed_epoch"), int)
                or summary_checkpoint["completed_epoch"] != run_epoch
                or not isinstance(summary_checkpoint.get("manifest_sha256"), str)):
            raise ValueError("persistent auxiliary latest-checkpoint summary is inconsistent")
        references.append((run_epoch, summary_checkpoint["manifest_sha256"], "run summary"))

    logical_binding = run.get("logical_job")
    if logical_binding is not None and (
        not isinstance(logical_binding, dict)
        or not isinstance(logical_binding.get("job_root"), str)
        or not Path(logical_binding["job_root"]).is_absolute()
    ):
        raise ValueError("persistent logical job path binding is invalid")
    reference_root = Path(logical_binding["job_root"]) if logical_binding is not None else Path(job_root)
    attempts_root = Path(job_root) / "attempts"
    if attempts_root.exists():
        for attempt_path in sorted(attempts_root.glob("attempt_[0-9][0-9][0-9][0-9]")):
            progress_path = attempt_path / "progress.json"
            if not progress_path.is_file():
                raise ValueError(f"persistent session progress is missing: {attempt_path.name}")
            progress = _read_json(progress_path, f"progress for {attempt_path.name}")
            if (progress.get("schema_version") != "pferi.auxiliary_execution.1"
                    or progress.get("attempt_id") != attempt_path.name):
                raise ValueError(f"persistent session progress is invalid: {attempt_path.name}")
            progress_epoch = progress.get("completed_epoch", 0)
            if (isinstance(progress_epoch, bool) or not isinstance(progress_epoch, int)
                    or not 0 <= progress_epoch <= 20):
                raise ValueError(f"persistent session progress has an invalid epoch: {attempt_path.name}")
            checkpoint_path = progress.get("checkpoint_path")
            manifest_sha = progress.get("checkpoint_manifest_sha256")
            if checkpoint_path is None and manifest_sha is None:
                if progress_epoch > 0:
                    raise ValueError(
                        f"persistent session progress claims completed epoch {progress_epoch} without its checkpoint reference"
                    )
                continue
            expected_path = reference_root / "checkpoints" / f"epoch_{progress_epoch:04d}"
            if (not isinstance(checkpoint_path, str)
                    or Path(checkpoint_path).resolve(strict=False) != expected_path.resolve(strict=False)
                    or not isinstance(manifest_sha, str)
                    or len(manifest_sha) != 64
                    or any(character not in "0123456789abcdef" for character in manifest_sha)):
                raise ValueError(f"persistent session checkpoint reference is invalid: {attempt_path.name}")
            references.append((progress_epoch, manifest_sha, attempt_path.name))

    floor = max([run_epoch, *(epoch for epoch, _, _ in references)])
    if checkpoint is None:
        if floor > 0 or references:
            raise ValueError("persistent auxiliary checkpoint tree is missing a previously committed epoch")
        return None
    current_epoch = checkpoint.get("completed_epoch")
    if (isinstance(current_epoch, bool) or not isinstance(current_epoch, int)
            or not 0 <= current_epoch <= 20):
        raise ValueError("persistent auxiliary checkpoint has an invalid completed epoch")
    if current_epoch < floor:
        raise ValueError(
            f"persistent auxiliary checkpoint regressed to epoch {current_epoch}; durable records require epoch {floor}"
        )

    if references:
        reference_epoch = max(epoch for epoch, _, _ in references)
        reference_hashes = {digest for epoch, digest, _ in references if epoch == reference_epoch}
        if len(reference_hashes) != 1:
            raise ValueError(f"persistent auxiliary records disagree about epoch {reference_epoch}")
        expected_hash = next(iter(reference_hashes))
        from pferi.auxiliary_state import inspect_training_checkpoint

        referenced_checkpoint = inspect_training_checkpoint(
            Path(job_root) / "checkpoints" / f"epoch_{reference_epoch:04d}",
            expected_bindings=bindings,
        )
        if referenced_checkpoint["manifest_sha256"] != expected_hash:
            raise ValueError(f"persistent auxiliary epoch {reference_epoch} differs from its durable progress record")
        if current_epoch == reference_epoch and checkpoint.get("manifest_sha256") != expected_hash:
            raise ValueError(f"persistent auxiliary latest checkpoint differs from epoch {reference_epoch} reference")
    return checkpoint


def _attempt_entry(run: dict, attempt_id: str) -> dict:
    for item in run.get("attempts", []):
        if item.get("attempt_id") == attempt_id:
            return item
    raise ValueError(f"auxiliary job summary does not list {attempt_id}")


def _execute_session(
    job_root: Path,
    *,
    config: dict,
    plan: dict,
    max_seconds: int,
    root: Path,
    ownership: Ownership,
) -> dict:
    ownership.verify()
    budget = config["budget"]
    _validate_session_seconds(max_seconds, budget)
    session_started = time.monotonic()
    session_deadline = session_started + max_seconds
    shutdown_guard = budget["shutdown_guard_seconds"]
    worker_deadline = session_deadline - shutdown_guard - PARENT_FINALIZATION_GUARD_SECONDS
    attempt_path, grant, grant_sha, usage = reserve_attempt(
        job_root, max_seconds,
        cumulative_cap_seconds=budget["cumulative_max_seconds"],
        maximum_session_seconds=budget["max_seconds"],
        started_at_utc=_utc_now(),
    )
    run = _require_v2_run(job_root)
    entry = {
        "attempt_id": grant["attempt_id"],
        "grant_sha256": grant_sha,
        "result_sha256": None,
        "status": "RUNNING",
    }
    bindings = _validate_saved_bindings(job_root, plan)
    checkpoint_before = _checkpoint_status(job_root, bindings)
    run["attempts"].append(entry)
    run.update({
        "status": "RUNNING",
        "stage": "CHECKING_RUNTIME",
        "current_attempt_id": grant["attempt_id"],
        "requested_max_seconds": max_seconds,
        "completed_epoch": (checkpoint_before or {}).get("completed_epoch", 0),
        "latest_checkpoint": checkpoint_before,
        "failure": None,
        "budget": usage,
        "session_envelope": {
            "requested_max_seconds": max_seconds,
            "worker_deadline_seconds_after_start": max_seconds - shutdown_guard - PARENT_FINALIZATION_GUARD_SECONDS,
            "shutdown_reserve_seconds": shutdown_guard,
            "parent_finalization_reserve_seconds": PARENT_FINALIZATION_GUARD_SECONDS,
            "bound": "PROGRAM_CONTROLLED_WALL_TIME; OS_OR_NAS_BLOCKING_MAY_OVERRUN_THIS_BOUND",
        },
    })
    _run_summary_write(job_root, run)
    progress_updates = {"completed_epoch": run["completed_epoch"]}
    if checkpoint_before is not None:
        progress_updates.update({
            "checkpoint_path": checkpoint_before["checkpoint_path"],
            "checkpoint_manifest_sha256": checkpoint_before["manifest_sha256"],
        })
    _write_progress(attempt_path, "CHECKING_RUNTIME", status="RUNNING", **progress_updates)

    failure = None
    process_result = None
    caught_error = None
    report = None
    terminal_status = "FAILED"
    if time.monotonic() >= worker_deadline:
        for name in ("stdout.log", "stderr.log"):
            (attempt_path / name).touch(exist_ok=True)
        process_result = {"exit_code": None, "timed_out": True}
        failure = {
            "type": "SessionDeadlineExpired",
            "message": "the session entered its shutdown reserve before the worker could start",
        }
    else:
        try:
            process_result = _run_worker_process(
                _worker_command(job_root, attempt_path, worker_deadline, root, owner_token=ownership.token),
                attempt_path,
                max(0.0, worker_deadline - time.monotonic()),
                root=root,
                ownership=ownership,
            )
        except BaseException as error:
            if getattr(error, "worker_unreaped", False):
                raise
            caught_error = error
            failure = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
    exit_code = (
        process_result["exit_code"] if process_result is not None
        else getattr(caught_error, "worker_exit_code", None)
    )
    try:
        progress = _read_json(attempt_path / "progress.json", "auxiliary session progress")
    except ValueError:
        progress = {}
    progress_failure = progress.get("failure")
    if failure is None and isinstance(progress_failure, dict):
        failure = progress_failure

    stderr_tail = _file_tail(attempt_path / "stderr.log")
    timed_out = bool(process_result and process_result["timed_out"]) or (
        exit_code not in (None, 0)
        and (
            "session hard deadline reached" in stderr_tail
            or time.monotonic() >= worker_deadline
        )
    )
    checkpoint = checkpoint_before
    interrupted = isinstance(caught_error, (KeyboardInterrupt, SystemExit))
    if timed_out or interrupted or (
        isinstance(progress_failure, dict) and progress_failure.get("type") == "TimeoutError"
    ):
        terminal_status = "PAUSED"
        if failure is None:
            failure = {
                "type": "SessionDeadlineExpired",
                "message": "the user-selected session grant ended; committed epochs remain resumable",
            }
            if stderr_tail:
                failure["stderr_tail"] = stderr_tail
    elif (process_result is not None and exit_code == 0
          and progress.get("stage") == "PAUSED_AT_EPOCH_BOUNDARY"):
        terminal_status = "PAUSED"
    elif (process_result is not None and exit_code == 0
          and progress.get("stage") == "AWAITING_PARENT_FINALIZATION"
          and progress.get("completed_epoch") == config["training"]["epochs"]):
        try:
            bindings = _validate_saved_bindings(job_root, plan)
            checkpoint = _checkpoint_status(job_root, bindings)
            if checkpoint is None or checkpoint["completed_epoch"] != config["training"]["epochs"]:
                raise ValueError("worker reported completion without a valid epoch-20 full-state checkpoint")
            predictions = _read_json(attempt_path / "predictions.json", "final validation predictions")
            report = _report_from_predictions(plan, predictions, "COMPLETED")
            _durable_write_json(attempt_path / "report.json", report, exclusive=True)
            terminal_status = "COMPLETED"
        except BaseException as error:
            interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
            if interrupted:
                caught_error = error
            terminal_status = "PAUSED" if interrupted else "FAILED"
            failure = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
    else:
        if failure is None:
            failure = {
                "type": "WorkerProcessError",
                "message": (
                    f"auxiliary worker exited with status {exit_code}"
                    if exit_code not in (None, 0)
                    else "worker exited without the required resumable or finalization stage"
                ),
            }
            if stderr_tail:
                failure["stderr_tail"] = stderr_tail
        terminal_status = "FAILED"

    if not timed_out and terminal_status != "COMPLETED":
        try:
            checkpoint = _checkpoint_status(job_root, _validate_saved_bindings(job_root, plan))
        except BaseException as error:
            interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
            if interrupted:
                caught_error = error
            terminal_status = "PAUSED" if interrupted else "FAILED"
            report = None
            failure = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }

    ownership.verify()
    finished = _utc_now()
    artifact_hashes = {}
    progress["status"] = terminal_status
    progress["updated_at_utc"] = finished
    progress["finished_at_utc"] = finished
    progress["failure"] = failure
    _durable_write_json(attempt_path / "progress.json", progress)
    if not timed_out and time.monotonic() < session_deadline:
        artifact_hashes = _artifacts(attempt_path, exclude_result=True)
    actual_elapsed = time.monotonic() - session_started
    if actual_elapsed > max_seconds:
        terminal_status = "BUDGET_VIOLATION"
        progress["status"] = terminal_status
        progress["failure"] = failure = {
            "type": "SessionBudgetExceeded",
            "message": "parent finalization exceeded the accepted --max-seconds program budget",
        }
        progress["budget_violation"] = True
        _durable_write_json(attempt_path / "progress.json", progress)
        finished = _utc_now()
    result, result_sha = finalize_attempt(
        attempt_path,
        grant_sha256=grant_sha,
        actual_elapsed_seconds=actual_elapsed,
        terminal_status=terminal_status,
        finished_at_utc=finished,
        process_exit_code=exit_code,
        failure=failure,
    )
    entry.update({
        "result_sha256": result_sha,
        "terminal_status": terminal_status,
        "charged_seconds": result["charged_seconds"],
        "artifacts": artifact_hashes,
    })
    observed_elapsed = time.monotonic() - session_started
    entry["observed_elapsed_seconds"] = observed_elapsed
    run.update({
        "status": terminal_status,
        "stage": progress.get("stage", terminal_status),
        "process_exit_code": exit_code,
        "completed_epoch": (checkpoint or {}).get("completed_epoch", 0),
        "latest_checkpoint": checkpoint,
        "failure": failure,
        "finished_at_utc": finished if terminal_status == "COMPLETED" else None,
        "report_path": f"attempts/{grant['attempt_id']}/report.json" if terminal_status == "COMPLETED" else None,
    })
    if observed_elapsed > max_seconds and not run.get("budget_violation"):
        _mark_budget_violation(run, entry, observed_elapsed, max_seconds, terminal_status)
    run["budget"] = budget_usage(
        job_root, budget["cumulative_max_seconds"], run_override=run,
    )
    _run_summary_write(job_root, run)
    observed_elapsed = time.monotonic() - session_started
    if observed_elapsed > max_seconds and not run.get("budget_violation"):
        _mark_budget_violation(run, entry, observed_elapsed, max_seconds, terminal_status)
        run["budget"] = budget_usage(
            job_root, budget["cumulative_max_seconds"], run_override=run,
        )
        _run_summary_write(job_root, run)
    if caught_error is not None:
        if interrupted:
            raise caught_error
        if not isinstance(caught_error, TimeoutError):
            raise RuntimeError(failure["message"]) from caught_error
    if run.get("budget_violation"):
        raise RuntimeError("session exceeded --max-seconds; the recorded job is blocked from further grants")
    if terminal_status == "FAILED":
        raise RuntimeError(failure["message"] if failure else "auxiliary session failed")
    return report if report is not None else run


def run_auxiliary(
    config_path: Path = ROOT / "configs/auxiliary_training.yaml",
    output: Path | None = None,
    *,
    persistent_root: Path,
    max_seconds: int,
    root: Path = ROOT,
) -> dict:
    if output is None:
        raise ValueError("training requires a new job directory under --persistent-root")
    root = Path(root).resolve(strict=True)
    _validate_session_seconds(max_seconds, {
        "max_seconds": MAX_SECONDS, "shutdown_guard_seconds": 10,
    })
    storage = verify_persistent_root(persistent_root)
    job_root = _validate_job_location(output, storage, root)
    require_coordination_qualification(persistent_root, storage)
    if os.path.lexists(job_root):
        raise FileExistsError(f"auxiliary job output already exists: {job_root}")
    logical_job = bind_logical_job(Path(storage["mountpoint"]), job_root, create=True)
    storage_root = Path(storage["path"]).resolve(strict=True)
    parent = storage_root
    for component in job_root.parent.relative_to(storage_root).parts:
        child = parent / component
        try:
            child.mkdir()
        except FileExistsError:
            if not child.is_dir():
                raise
        else:
            fsync_directory(parent)
        parent = child
    job_root.mkdir(exist_ok=False)
    fsync_directory(job_root.parent)
    with coordinated_job(job_root, operation="train") as ownership:
        run = {
            "schema_version": RUN_SCHEMA,
            "pipeline_version": PIPELINE_VERSION,
            "logical_job": logical_job,
            "status": "PREPARING",
            "stage": "PREPARING",
            "created_at_utc": _utc_now(),
            "updated_at_utc": _utc_now(),
            "config_path": str(Path(config_path).resolve()),
            "config_sha256": None,
            "plan_sha256": None,
            "approval_sha256": None,
            "persistent_storage": storage,
            "current_attempt_id": None,
            "attempts": [],
            "completed_epoch": 0,
            "budget": None,
            "failure": None,
        }
        _durable_write_json(job_root / "run.json", run, exclusive=True)
        try:
            config, plan, _, _ = _prepare_auxiliary(config_path, root)
            _validate_session_seconds(max_seconds, config["budget"])
            _validate_job_location(job_root, storage, root, plan)
            plan_sha = _plan_sha256(plan)
            _durable_write_json(job_root / "plan.json", plan, exclusive=True)
            approval_sha = create_approval(
                job_root, config["budget"]["cumulative_max_seconds"], run["created_at_utc"],
            )
            run.update({
                "status": "PREPARED",
                "stage": "PLAN_RECORDED",
                "config_sha256": plan["config_sha256"],
                "plan_sha256": plan_sha,
                "approval_sha256": approval_sha,
                "budget": budget_usage(job_root, config["budget"]["cumulative_max_seconds"]),
            })
            _run_summary_write(job_root, run)
        except BaseException as error:
            run.update({
                "status": "FAILED",
                "stage": run.get("stage", "PREPARING"),
                "finished_at_utc": _utc_now(),
                "failure": {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
            })
            _run_summary_write(job_root, run)
            raise
        return _execute_session(
            job_root, config=config, plan=plan, max_seconds=max_seconds, root=root,
            ownership=ownership,
        )


def resume_auxiliary(
    run_path: Path,
    *,
    persistent_root: Path,
    max_seconds: int,
    config_path: Path = ROOT / "configs/auxiliary_training.yaml",
    root: Path = ROOT,
) -> dict:
    root = Path(root).resolve(strict=True)
    config, _, _, _, _ = _read_config(config_path, root)
    _validate_session_seconds(max_seconds, config["budget"])
    storage = verify_persistent_root(persistent_root)
    job_root = _validate_job_location(run_path, storage, root)
    if not job_root.is_dir():
        raise FileNotFoundError(f"persistent auxiliary job directory is missing: {job_root}")
    saved_run = _require_v2_run(job_root)
    if saved_run.get("budget_violation") or saved_run.get("status") == "BUDGET_VIOLATION":
        raise RuntimeError("this auxiliary job exceeded its accepted session budget and cannot be resumed")
    if saved_run.get("status") == "COMPLETED":
        raise RuntimeError("this auxiliary job has completed all 20 epochs and cannot be resumed")
    available = budget_usage(job_root, config["budget"]["cumulative_max_seconds"])["remaining_seconds"]
    if available <= 0:
        raise BudgetExhausted("the approved cumulative auxiliary training budget is exhausted")
    if max_seconds > available:
        raise BudgetExhausted(
            f"requested session grant exceeds the {available}s budget remaining; choose a smaller explicit --max-seconds"
        )
    require_coordination_qualification(persistent_root, storage)
    logical_job = bind_logical_job(Path(storage["mountpoint"]), job_root, create=False)
    with coordinated_job(job_root, operation="resume") as ownership:
        run = _require_v2_run(job_root)
        if run.get("logical_job") != logical_job:
            raise ValueError("logical job binding differs; a copied or renamed path cannot renew the budget")
        if run.get("budget_violation") or run.get("status") == "BUDGET_VIOLATION":
            raise RuntimeError("this auxiliary job exceeded its accepted session budget and cannot be resumed")
        if run.get("status") == "COMPLETED":
            raise RuntimeError("this auxiliary job has completed all 20 epochs and cannot be resumed")
        if not _storage_profile_matches(run.get("persistent_storage", {}), storage):
            raise RuntimeError("active NAS mount profile differs from the persistent job's recorded mount")
        _, approval_sha = verify_approval(job_root, config["budget"]["cumulative_max_seconds"])
        if approval_sha != run.get("approval_sha256"):
            raise ValueError("persistent cumulative-budget approval record changed")
        budget_usage(job_root, config["budget"]["cumulative_max_seconds"])
        config, plan, _, _ = _prepare_auxiliary(config_path, root)
        if _plan_sha256(plan) != run.get("plan_sha256"):
            raise ValueError("source data, implementation, split, or scientific configuration differs from the persistent job plan")
        stored_plan = _read_json(job_root / "plan.json", "persistent auxiliary plan")
        if _plan_sha256(stored_plan) != run.get("plan_sha256"):
            raise ValueError("persistent auxiliary plan changed after job creation")
        bindings = _validate_saved_bindings(job_root, plan)
        checkpoint = _checkpoint_status(job_root, bindings)
        checkpoint = _validate_resume_checkpoint_state(job_root, run, checkpoint, bindings)
        if checkpoint is not None:
            run["completed_epoch"] = checkpoint["completed_epoch"]
            run["latest_checkpoint"] = checkpoint
        run["persistent_storage"] = storage
        _run_summary_write(job_root, run)
        return _execute_session(
            job_root, config=config, plan=plan, max_seconds=max_seconds, root=root,
            ownership=ownership,
        )


def status_auxiliary(run_path: Path) -> dict:
    job_root = Path(run_path).expanduser().resolve(strict=True)
    run = _read_json(job_root / "run.json", "auxiliary job summary")
    if run.get("schema_version") == LEGACY_RUN_SCHEMA:
        return {
            "schema_version": LEGACY_RUN_SCHEMA,
            "status": run.get("status", "UNKNOWN"),
            "stage": run.get("stage"),
            "resume_available": False,
            "message": "schema-1 run has no optimizer/RNG state and cannot be resumed",
        }
    if run.get("schema_version") != RUN_SCHEMA:
        raise ValueError("auxiliary job summary has an unsupported schema")
    claim = ownership_status(job_root)
    result = {
        "schema_version": RUN_SCHEMA,
        "status": run.get("status"),
        "stage": run.get("stage"),
        "current_attempt_id": run.get("current_attempt_id"),
        "ownership": claim,
        "ownership_admission": "NO_ACTIVE_CLAIM_OBSERVED_NOT_A_LIVENESS_GUARANTEE" if claim["status"] == "EMPTY" else "BLOCKED_EXISTING_OR_UNREADABLE_CLAIM",
        "completed_epoch": run.get("completed_epoch", 0),
        "budget": budget_usage(job_root, 7200),
        "failure": run.get("failure"),
        "budget_violation": run.get("budget_violation"),
        "persistent_storage": run.get("persistent_storage"),
    }
    attempt_id = run.get("current_attempt_id")
    if isinstance(attempt_id, str):
        progress_path = job_root / "attempts" / attempt_id / "progress.json"
        if progress_path.is_file():
            result["progress"] = _read_json(progress_path, "auxiliary session progress")
    bindings_path = job_root / "bindings.json"
    bindings = _read_json(bindings_path, "persistent auxiliary bindings") if bindings_path.is_file() else None
    checkpoint = _checkpoint_status(job_root, bindings)
    if checkpoint is not None:
        result["latest_checkpoint"] = {
            key: checkpoint[key]
            for key in (
                "completed_epoch", "checkpoint_path", "manifest_sha256",
                "payload_sha256", "bindings_sha256",
            )
        }
    return result


def regenerate_report(run_path: Path) -> dict:
    """Regenerate the descriptive report from saved predictions without model imports or writes."""
    run_path = Path(run_path).resolve(strict=True)
    run = _read_json(run_path / "run.json", "auxiliary run metadata")
    if run.get("schema_version") == LEGACY_RUN_SCHEMA:
        if not (run_path / "plan.json").is_file():
            return {
                "schema_version": REPORT_SCHEMA,
                "status": run.get("status", "INCOMPLETE"),
                "decision": "INCOMPLETE_RUN",
                "scope": "DEVELOPMENT_VALIDATION_ONLY_NOT_FRESH_LOCKED_TEST_E_IDENTITY_VALIDITY_OR_CURRENT_E",
                "plan_sha256": run.get("plan_sha256"),
                "failure": run.get("failure"),
                "metrics": None,
            }
        plan = _read_json(run_path / "plan.json", "auxiliary plan")
        if _plan_sha256(plan) != run.get("plan_sha256"):
            raise ValueError("legacy auxiliary plan changed after the run was created")
        artifacts = run.get("artifacts", {})
        for name in ("plan.json", "predictions.json"):
            expected = artifacts.get(name)
            path = run_path / name
            if not isinstance(expected, str) or not path.is_file() or sha256_file(path) != expected:
                if name == "predictions.json" and run.get("status") != "COMPLETED":
                    return {
                        "schema_version": REPORT_SCHEMA,
                        "status": run.get("status", "INCOMPLETE"),
                        "decision": "INCOMPLETE_RUN",
                        "scope": "DEVELOPMENT_VALIDATION_ONLY_NOT_FRESH_LOCKED_TEST_E_IDENTITY_VALIDITY_OR_CURRENT_E",
                        "plan_sha256": run.get("plan_sha256"),
                        "failure": run.get("failure"),
                        "metrics": None,
                    }
                raise ValueError(f"legacy auxiliary run artifact changed or is missing: {name}")
        predictions_path = run_path / "predictions.json"
        if not predictions_path.is_file() or run.get("status") != "COMPLETED":
            return {
                "schema_version": REPORT_SCHEMA,
                "status": run.get("status", "INCOMPLETE"),
                "decision": "INCOMPLETE_RUN",
                "scope": "DEVELOPMENT_VALIDATION_ONLY_NOT_FRESH_LOCKED_TEST_E_IDENTITY_VALIDITY_OR_CURRENT_E",
                "plan_sha256": run.get("plan_sha256"),
                "failure": run.get("failure"),
                "metrics": None,
            }
        predictions = _read_json(predictions_path, "legacy auxiliary predictions")
        if (predictions.get("schema_version") != "pferi.auxiliary_validation_predictions.1"
                or not isinstance(predictions.get("records"), list)):
            raise ValueError("legacy auxiliary predictions have an unsupported schema")
        return _report_from_predictions(plan, predictions, "COMPLETED")
    if run.get("schema_version") != RUN_SCHEMA:
        raise ValueError("auxiliary run metadata has an unsupported schema")
    if run.get("status") != "COMPLETED":
        return {
            "schema_version": REPORT_SCHEMA,
            "status": run.get("status", "INCOMPLETE"),
            "decision": "INCOMPLETE_RUN",
            "scope": "DEVELOPMENT_VALIDATION_ONLY_NOT_FRESH_LOCKED_TEST_E_IDENTITY_VALIDITY_OR_CURRENT_E",
            "plan_sha256": run.get("plan_sha256"),
            "failure": run.get("failure"),
            "metrics": None,
        }
    plan = _read_json(run_path / "plan.json", "auxiliary plan")
    if _plan_sha256(plan) != run.get("plan_sha256"):
        raise ValueError("auxiliary plan changed after the run was created")
    cumulative_cap = plan["config"]["budget"]["cumulative_max_seconds"]
    _, approval_sha = verify_approval(run_path, cumulative_cap)
    if approval_sha != run.get("approval_sha256"):
        raise ValueError("completed auxiliary budget approval changed")
    usage = budget_usage(run_path, cumulative_cap)
    if (run.get("budget_violation") or usage["charged_seconds"] > cumulative_cap
            or any(item["budget_violation"] or item["charged_seconds"] > item["reserved_seconds"]
                   for item in usage["attempts"])):
        raise ValueError("completed auxiliary job exceeds its approved budget")
    attempt_id = run.get("current_attempt_id")
    if not isinstance(attempt_id, str):
        raise ValueError("completed auxiliary job has no final session record")
    entry = _attempt_entry(run, attempt_id)
    attempt_path = run_path / "attempts" / attempt_id
    if entry.get("terminal_status") != "COMPLETED":
        raise ValueError("completed auxiliary job points to a non-completed session")
    result_path = attempt_path / "result.json"
    grant_path = attempt_path / "grant.json"
    if (not result_path.is_file() or not grant_path.is_file()
            or entry.get("result_sha256") != sha256_file(result_path)
            or entry.get("grant_sha256") != sha256_file(grant_path)):
        raise ValueError("completed auxiliary session has a missing or changed result/grant record")
    session_result = _read_json(result_path, "completed auxiliary session result")
    if (session_result.get("schema_version") != RESULT_SCHEMA
            or session_result.get("attempt_id") != attempt_id
            or session_result.get("grant_sha256") != entry["grant_sha256"]
            or session_result.get("terminal_status") != "COMPLETED"
            or session_result.get("process_exit_code") != 0):
        raise ValueError("completed auxiliary session result is not a trustworthy completion record")
    artifacts = entry.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("completed auxiliary session has no artifact hash map")
    artifact_names = (
        "predictions.json", "report.json", "training_curves.json",
        "checkpoint/checkpoint.json", "checkpoint/checkpoint.safetensors",
    )
    for name in artifact_names:
        path = attempt_path / name
        if not path.is_file() or artifacts.get(name) != sha256_file(path):
            raise ValueError(f"completed auxiliary session artifact changed or is missing: {name}")

    bindings = _validate_saved_bindings(run_path, plan)
    if bindings is None:
        raise ValueError("completed auxiliary job has no persistent model/environment bindings")
    state_checkpoint = _checkpoint_status(run_path, bindings)
    state_checkpoint = _validate_resume_checkpoint_state(run_path, run, state_checkpoint, bindings)
    if (run.get("completed_epoch") != 20 or state_checkpoint is None
            or state_checkpoint["completed_epoch"] != 20):
        raise ValueError("completed auxiliary job has no intact epoch-20 training state")

    curves = _read_json(attempt_path / "training_curves.json", "auxiliary training curves")
    required_curve_fields = {
        "schema_version", "epochs", "training_loss", "epoch_order_sha256",
        "validation_used_for_training_choices",
    }
    if (set(curves) != required_curve_fields
            or curves.get("schema_version") != "pferi.auxiliary_training_curves.2"
            or curves.get("epochs") != list(range(1, 21))
            or curves.get("training_loss") != state_checkpoint["history"]
            or not isinstance(curves.get("epoch_order_sha256"), list)
            or len(curves["epoch_order_sha256"]) != 20
            or _canonical_sha256(curves["epoch_order_sha256"]) != state_checkpoint["order_history_sha256"]
            or curves.get("validation_used_for_training_choices") is not False):
        raise ValueError("completed auxiliary training curves do not match all 20 committed epochs")

    delta = _read_json(attempt_path / "checkpoint/checkpoint.json", "final auxiliary delta metadata")
    required_delta_fields = {
        "schema_version", "model_version", "role", "classes", "model_spec",
        "trainable_names", "tensor_sha256",
    }
    expected_trainable_names = [item["name"] for item in state_checkpoint["trainable_parameters"]]
    tensor_sha = delta.get("tensor_sha256")
    if (set(delta) != required_delta_fields
            or delta.get("schema_version") != AUXILIARY_DELTA_SCHEMA
            or delta.get("model_version") != AUXILIARY_DELTA_VERSION
            or delta.get("role") != AUXILIARY_DELTA_ROLE
            or delta.get("classes") != plan["classes"]
            or delta.get("model_spec") != plan["config"]["model"]
            or delta.get("trainable_names") != expected_trainable_names
            or not isinstance(tensor_sha, str) or len(tensor_sha) != 64
            or any(character not in "0123456789abcdef" for character in tensor_sha)
            or tensor_sha != sha256_file(attempt_path / "checkpoint/checkpoint.safetensors")):
        raise ValueError("completed auxiliary portable delta metadata or tensor hash is invalid")

    predictions = _read_json(attempt_path / "predictions.json", "auxiliary validation predictions")
    if (predictions.get("schema_version") != "pferi.auxiliary_validation_predictions.1"
            or not isinstance(predictions.get("records"), list)):
        raise ValueError("completed auxiliary predictions have an unsupported schema")
    report = _report_from_predictions(plan, predictions, "COMPLETED")
    saved_report = _read_json(attempt_path / "report.json", "saved auxiliary report")
    if saved_report != report:
        raise ValueError("saved auxiliary report differs from its validation predictions")
    return report


def export_auxiliary_results(run_path: Path, output: Path) -> dict:
    """Export every persistent job file, including all resume checkpoints and attempts."""
    run_root = Path(run_path).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    if output.resolve(strict=False).is_relative_to(run_root):
        raise ValueError("auxiliary result archive must be outside the persistent job directory")
    if os.path.lexists(output):
        raise FileExistsError(f"auxiliary result archive already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    run = _require_v2_run(run_root)
    storage_path = run.get("persistent_storage", {}).get("path")
    if not isinstance(storage_path, str):
        raise ValueError("export requires the original persistent-root binding")
    storage = verify_persistent_root(Path(storage_path))
    require_coordination_qualification(Path(storage_path), storage)
    logical_job = bind_logical_job(Path(storage["mountpoint"]), run_root, create=False)
    if run.get("logical_job") != logical_job:
        raise ValueError("export logical job binding differs from its namespace authorization")
    with coordinated_job(run_root, operation="export") as ownership:
        ownership.verify()
        return _write_auxiliary_results_archive(run_root, output)


def _write_auxiliary_results_archive(run_root: Path, output: Path) -> dict:
    members = {
        path.relative_to(run_root).as_posix(): path
        for path in sorted(run_root.rglob("*"))
        if path.is_file() and path.name != "execution.lock"
    }
    file_hashes = {name: sha256_file(path) for name, path in members.items()}
    manifest = {
        "schema_version": "pferi.auxiliary_training_export.1",
        "snapshot_scope": "OFFLINE_POINT_IN_TIME_EXPORT_NOT_LIVE_OWNERSHIP_OR_RENEWED_BUDGET_AUTHORIZATION",
        "run_schema_version": _read_json(run_root / "run.json", "auxiliary job summary").get("schema_version"),
        "files": file_hashes,
    }
    with tempfile.TemporaryDirectory(prefix=".pferi-auxiliary-export-", dir=output.parent) as temporary:
        archive_path = Path(temporary) / "results.zip"
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, source in sorted(members.items()):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                with source.open("rb") as input_handle, archive.open(info, "w", force_zip64=True) as output_handle:
                    shutil.copyfileobj(input_handle, output_handle)
            info = ZipInfo("export_manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, _json_bytes(manifest), compress_type=ZIP_DEFLATED, compresslevel=6)
        created = False
        try:
            with archive_path.open("rb") as source, output.open("xb") as destination:
                created = True
                shutil.copyfileobj(source, destination)
                destination.flush()
                os.fsync(destination.fileno())
            fsync_directory(output.parent)
        except BaseException:
            if created:
                output.unlink(missing_ok=True)
            raise
    return {
        "status": "EXPORTED_ALL_JOB_STATES",
        "path": str(output),
        "sha256": sha256_file(output),
        "file_count": len(file_hashes),
        "checkpoint_state_count": sum(name.startswith("checkpoints/epoch_") and name.endswith("/state.pt") for name in members),
    }


def _package_members(root: Path, config_path: Path, plan: dict) -> tuple[dict[str, Path | bytes], bytes]:
    members: dict[str, Path | bytes] = {}
    for relative in PACKAGE_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"ModelScope package input is missing: {relative}")
        members[relative] = path
    config, _, _, dataset_relative, legacy_relative = _read_config(config_path, root)
    packaged_config = dict(config)
    packaged_config["dataset"] = dataset_relative
    packaged_config["legacy_root"] = legacy_relative
    config_bytes = Path(config_path).read_bytes()
    original = yaml.safe_load(config_bytes)
    if original.get("dataset") != dataset_relative or original.get("legacy_root") != legacy_relative:
        config_bytes = yaml.safe_dump(packaged_config, sort_keys=False, allow_unicode=True).encode("utf-8")
    members["configs/auxiliary_training.yaml"] = config_bytes
    dataset_file = root / plan["dataset"]["project_relative_path"]
    members[plan["dataset"]["project_relative_path"]] = dataset_file
    for image in plan["phase4_images"]:
        members[image["project_relative_path"]] = root / image["project_relative_path"]
    if "manifest.json" in members:
        raise ValueError("package manifest path collides with an included source file")
    if len(members) != len(set(members)):
        raise ValueError("ModelScope package contains duplicate paths")
    return members, config_bytes


def package_modelscope(
    output: Path,
    config_path: Path = ROOT / "configs/auxiliary_training.yaml",
    *,
    root: Path = ROOT,
) -> dict:
    """Build and exclusively publish a source-bound ModelScope ZIP without model imports."""
    root = Path(root).resolve(strict=True)
    output = Path(output).expanduser().absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"ModelScope package output already exists: {output}")
    _, plan, _, _ = _prepare_auxiliary(config_path, root)
    protected = ((root / plan["legacy_root_project_relative_path"]).resolve(),
                 (root / plan["dataset"]["project_relative_path"]).resolve().parent)
    if any(output.resolve().is_relative_to(path) for path in protected):
        raise ValueError("ModelScope package output must be outside the dataset and legacy image root")
    output.parent.mkdir(parents=True, exist_ok=True)
    members, config_bytes = _package_members(root, config_path, plan)
    with tempfile.TemporaryDirectory(prefix=".pferi-modelscope-", dir=output.parent) as temporary:
        staging = Path(temporary) / "root"
        staging.mkdir()
        for relative, source in members.items():
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(source, bytes):
                destination.write_bytes(source)
            else:
                shutil.copyfile(source, destination)
            expected = next((item["sha256"] for item in plan["phase4_images"]
                             if item["project_relative_path"] == relative), None)
            if relative == plan["dataset"]["project_relative_path"]:
                expected = plan["dataset"]["sha256"]
            if expected is not None and sha256_file(destination) != expected:
                raise ValueError(f"ModelScope staged input hash changed: {relative}")
        files = {
            relative: sha256_file(staging / relative)
            for relative in sorted(members)
        }
        package_manifest = {
            "schema_version": PACKAGE_SCHEMA,
            "pipeline_version": PIPELINE_VERSION,
            "git_base_commit": plan["fingerprints"]["git_base_commit"],
            "plan_sha256": _plan_sha256(plan),
            "dataset_sha256": plan["dataset"]["sha256"],
            "source_config_sha256": plan["config_sha256"],
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "phase4_images_sha256": plan["fingerprints"]["phase4_images_sha256"],
            "files": files,
        }
        (staging / "manifest.json").write_bytes(_json_bytes(package_manifest))
        archive_temp = Path(temporary) / "package.zip"
        with ZipFile(archive_temp, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for path in sorted(staging.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(staging).as_posix()
                info = ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
        created = False
        try:
            with archive_temp.open("rb") as source, output.open("xb") as destination:
                created = True
                shutil.copyfileobj(source, destination)
                destination.flush()
                os.fsync(destination.fileno())
        except BaseException:
            if created:
                output.unlink(missing_ok=True)
            raise
    return {
        "status": "PACKAGED_NOT_MODEL_VALIDATED",
        "path": str(output),
        "sha256": sha256_file(output),
        "file_count": len(files),
        "phase4_image_count": len(plan["phase4_images"]),
        "manifest_sha256": hashlib.sha256(_json_bytes(package_manifest)).hexdigest(),
        "plan_sha256": package_manifest["plan_sha256"],
    }
