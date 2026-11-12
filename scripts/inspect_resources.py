"""Inspect CzechLynx resources, source supervision and explicit local feature inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pferi.data.core import image_id, load_config, sha256_file, source_path
from pferi.data.evidence import load_learning_bundle, summarize_learning_bundle
from pferi.data.inventory import (
    _is_unknown,
    build_raw_identity_inventory,
    summarize_learning_capacity,
    summarize_supervision_capacity,
)
from pferi.data.legacy import (
    LEGACY_AUXILIARY_SOURCE_ID,
    READINESS_OWNER_SOURCE_ID,
    audit_native_workbooks,
    load_legacy_resources,
    load_readiness_resources,
    inspect_auxiliary_evidence_transfer,
    prepare_image_factor_supervision,
    summarize_legacy_resources,
    verify_readiness_displays,
)


EXPOSURE_SCHEMA = "pferi.recorded_exposure.1"


def _profile_summary(report, folder):
    report_path = Path(folder) / "report.json"
    return {
        **{key: report[key] for key in (
            "schema_version", "status", "disposition", "scientific_status", "pair_id",
            "counts", "timing", "resources", "worker", "training_run_admitted", "error",
            "parent_watchdog_observed", "feature_producer",
            "maximum_normalized_width", "width_failures",
        ) if key in report},
        "report_path": str(report_path) if report_path.is_file() else None,
    }


def _run_correspondence_profile(args, argv):
    if not args.profile_worker:
        if args.correspondence_profile is not None and (
            args.profile_output.exists() or args.profile_output.is_symlink()
        ):
            raise FileExistsError(f"profile output already exists: {args.profile_output}")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[name] = "1"
        forwarded = list(sys.argv[1:] if argv is None else argv)
        started = time.monotonic()
        try:
            worker = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), *forwarded, "--profile-worker"],
                capture_output=True, text=True, timeout=60,
            )
        except subprocess.TimeoutExpired:
            if args.correspondence_profile is None:
                print("Correspondence profile replay exceeded 60 seconds.", file=sys.stderr)
            else:
                from pferi.data.review_answers import record_correspondence_profile_timeout

                report = record_correspondence_profile_timeout(
                    args.profile_output, wall_seconds=time.monotonic() - started,
                )
                print(json.dumps(_profile_summary(report, args.profile_output),
                                 indent=2, sort_keys=True, allow_nan=False))
            return 124
        wall_seconds = time.monotonic() - started
        if worker.stderr:
            print(worker.stderr, end="", file=sys.stderr)
        if (args.correspondence_profile is not None
                and (args.profile_output / "run.json").is_file()):
            from pferi.data.review_answers import record_correspondence_profile_worker_exit

            report = record_correspondence_profile_worker_exit(
                args.profile_output, wall_seconds, worker.returncode,
            )
            print(json.dumps(_profile_summary(report, args.profile_output),
                             indent=2, sort_keys=True, allow_nan=False))
            if report.get("status") != "COMPLETED" and worker.returncode == 0:
                return 1
        else:
            if args.correspondence_profile is not None and worker.returncode == 0:
                raise RuntimeError("profile worker returned successfully without an owned run")
            if worker.stdout:
                print(worker.stdout, end="")
        return worker.returncode

    from pferi.data.review_answers import (
        inspect_correspondence_profile,
        write_correspondence_profile,
    )

    if args.correspondence_profile is not None:
        report = write_correspondence_profile(
            args.correspondence_profile, args.profile_targets, args.profile_output,
        )
        folder = args.profile_output
    else:
        report = inspect_correspondence_profile(args.correspondence_profile_report)
        folder = args.correspondence_profile_report
    print(json.dumps(_profile_summary(report, folder), indent=2, sort_keys=True, allow_nan=False))
    return 0


def _pose_source_summary(report, folder):
    return {
        **{key: report[key] for key in (
            "schema_version", "status", "scientific_status", "counts", "execution",
        ) if key in report},
        "report_path": str(Path(folder) / "report.json"),
        "run_path": str(Path(folder) / "run.json"),
        "worker_logs": str(Path(folder) / "worker"),
    }


def _pose_source_fresh_output(output):
    output = _pose_source_output_path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"pose-source output already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "worker").mkdir()
    return output


def _pose_source_output_path(output):
    root = Path(__file__).resolve().parents[1]
    output = Path(output).absolute()
    allowed_parent = (root / "outputs/m2/component_check").resolve()
    if output.parent.resolve() != allowed_parent or output.name != "source_agreement":
        raise ValueError(f"pose-source output must be {allowed_parent / 'source_agreement'}")
    return output


def _run_pose_source_agreement(args, argv):
    from pferi.data.review_answers import (
        POSE_SOURCE_AGREEMENT_SCHEMA, POSE_SOURCE_IMPLEMENTATION_FILES, POSE_SOURCE_LIMITS,
        inspect_pose_source_agreement,
    )
    from pferi.component_check_run import _bounded_process
    from pferi.io import _atomic_write_json
    from pferi.risk_preparation import _git_commit

    root = Path(__file__).resolve().parents[1]
    output = Path(args.pose_source_output).absolute()
    if args.pose_source_agreement_worker:
        receipt_path = output / "run.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt.get("schema_version") != POSE_SOURCE_AGREEMENT_SCHEMA
                or receipt.get("status") != "RUNNING"
                or receipt.get("supervisor_pid") != os.getppid()
                or Path(receipt.get("output_directory", "")).resolve() != output.resolve()
                or Path(receipt.get("requested_inputs", {}).get("run", "")).resolve()
                != Path(args.pose_source_agreement).resolve()
                or Path(receipt.get("requested_inputs", {}).get("plan", "")).resolve()
                != Path(args.pose_source_plan).resolve()
                or Path(receipt.get("requested_inputs", {}).get("config", "")).resolve()
                != Path(args.config).resolve()
                or (args.complete_pose_source_agreement
                    and (receipt.get("completion") or {}).get("status") != "RUNNING")
                or (not args.complete_pose_source_agreement
                    and ("completion" in receipt or "initial_attempt" in receipt))
                or (output / "report.json").exists()):
            raise ValueError("pose-source worker requires its active fresh-output supervisor")
        report = inspect_pose_source_agreement(
            args.config, args.pose_source_plan, args.pose_source_agreement,
        )
        _atomic_write_json(report, output / "report.json")
        return 0

    requested_inputs = {
        "run": str(Path(args.pose_source_agreement).resolve()),
        "plan": str(Path(args.pose_source_plan).resolve()),
        "config": str(Path(args.config).resolve()),
    }
    if args.complete_pose_source_agreement:
        output = _pose_source_output_path(output)
        receipt_path = output / "run.json"
        if (not output.is_dir() or output.is_symlink() or not receipt_path.is_file()
                or (output / "report.json").exists() or (output / "report.json").is_symlink()
                or (output / "worker_contract").exists() or (output / "worker_contract").is_symlink()):
            raise ValueError("pose-source completion requires the original failed output without a report")
        members = list(output.rglob("*"))
        if (any(path.is_symlink() for path in members)
                or {path.relative_to(output).as_posix() for path in members if path.is_file()}
                != {"run.json", "worker/stdout.log", "worker/stderr.log"}
                or {path.relative_to(output).as_posix() for path in members if path.is_dir()}
                != {"worker"}):
            raise ValueError("pose-source completion requires only the original run receipt and worker logs")
        initial_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        old_error = initial_receipt.get("error", {})
        expected_message = f"component worker exited 1; see {output / 'worker' / 'stderr.log'}"
        if (initial_receipt.get("schema_version") != POSE_SOURCE_AGREEMENT_SCHEMA
                or initial_receipt.get("status") != "FAILED"
                or initial_receipt.get("failure_stage") != "supervised_worker"
                or old_error != {"type": "RuntimeError", "message": expected_message}
                or initial_receipt.get("requested_inputs") != requested_inputs
                or Path(initial_receipt.get("output_directory", "")).resolve() != output.resolve()
                or "initial_attempt" in initial_receipt or "completion" in initial_receipt):
            raise ValueError("pose-source completion does not match the original supervised failure request")
        stderr_path = output / "worker" / "stderr.log"
        known_failure = "ValueError: approved in-crop midline candidate set changed: 00092_lynx_176"
        if not stderr_path.read_text(encoding="utf-8").rstrip().endswith(known_failure):
            raise ValueError("pose-source completion requires the recorded source-schema contract failure")
        prior_seconds = initial_receipt.get("child_wall_seconds")
        if (isinstance(prior_seconds, bool) or not isinstance(prior_seconds, (int, float))
                or not 0 <= prior_seconds < POSE_SOURCE_LIMITS["overall_seconds"]):
            raise ValueError("original pose-source child time leaves no valid completion grant")
        remaining_seconds = POSE_SOURCE_LIMITS["overall_seconds"] - prior_seconds
        original_receipt_sha256 = sha256_file(receipt_path)
        initial_logs = {
            name: {"path": f"worker/{name}.log", "sha256": sha256_file(output / "worker" / f"{name}.log")}
            for name in ("stdout", "stderr")
        }
        implementation_sha256 = {
            name: sha256_file(root / name) for name in POSE_SOURCE_IMPLEMENTATION_FILES
        }
        now = datetime.now(timezone.utc).isoformat()
        completion = {
            "status": "RUNNING", "started_at_utc": now, "git_commit": _git_commit(root),
            "implementation_sha256": implementation_sha256,
            "prior_child_wall_seconds": prior_seconds,
            "child_wall_seconds_granted": remaining_seconds,
            "cumulative_child_wall_seconds_limit": POSE_SOURCE_LIMITS["overall_seconds"],
            "resource_limits": {
                "rss_limit_bytes": POSE_SOURCE_LIMITS["rss_limit_bytes"],
                "output_limit_bytes": POSE_SOURCE_LIMITS["output_limit_bytes"],
            },
            "budget_scope": (
                "ACCUMULATED_SUPERVISOR_CHARGED_CHILD_SECONDS_ACROSS_INITIAL_AND_COMPLETION_ATTEMPTS; "
                "INACTIVE_CODE_REVIEW_AND_TEST_TIME_EXCLUDED; ORIGINAL_WALL_CLOCK_WINDOW_DID_NOT_CONTINUE"
            ),
            "child_time_scope": (
                "SUCCESS_USES_BOUNDED_PROCESS_ELAPSED_SECONDS; "
                "FAILURE_OR_INTERRUPT_USES_SUPERVISOR_MONOTONIC_INTERVAL_THROUGH_HANDLER"
            ),
            "repair": (
                "USE_APPROVED_REFERENCE_FIELD_unambiguous_in_crop_midline_names; "
                "RETRY_THE_SAME_SAVED_ANALYSIS_ONCE_AFTER_SOURCE_CONTRACT_FIX"
            ),
            "worker_logs": "worker_contract",
        }
        receipt = dict(initial_receipt)
        receipt.pop("error", None)
        receipt.pop("failure_stage", None)
        receipt.pop("worker", None)
        receipt.pop("child_wall_seconds", None)
        receipt.update(
            status="RUNNING", generated_at_utc=now, git_commit=completion["git_commit"],
            supervisor_pid=os.getpid(), initial_attempt={
                "receipt": initial_receipt, "receipt_sha256": original_receipt_sha256,
                "worker_logs": initial_logs,
            },
            completion=completion,
            measurement_scope=(
                "COMPLETION_CHILD_SUPERVISION_CALL_AND_POST_EXIT_TREE_SCAN; "
                "CHARGED_CHILD_SECONDS_ACCUMULATE_WITH_INITIAL_ATTEMPT; "
                "CODE_REVIEW_AND_TEST_TIME_EXCLUDED"
            ),
            output_measurement_scope=(
                "TOTAL_OUTPUT_TREE_BYTES_DURING_CHILD_SUPERVISION_AND_AFTER_COMPLETED_RECEIPT_WRITE; "
                "FAILURE_RECEIPT_REWRITE_IF_OVER_LIMIT_IS_OUTSIDE_FINAL_SCAN"
            ),
        )
        _atomic_write_json(receipt, receipt_path)
        worker_folder = output / "worker_contract"
        command = [
            sys.executable, str(Path(__file__).resolve()),
            *(sys.argv[1:] if argv is None else argv), "--pose-source-agreement-worker",
        ]
        started = time.monotonic()
        observed_child_seconds = None
        try:
            worker_folder.mkdir()
            observation = _bounded_process(
                command, worker_folder, remaining_seconds,
                rss_limit=POSE_SOURCE_LIMITS["rss_limit_bytes"],
                output_limit=POSE_SOURCE_LIMITS["output_limit_bytes"],
            )
            observed_child_seconds = observation["elapsed_seconds"]
            report_path = output / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if (report.get("schema_version") != POSE_SOURCE_AGREEMENT_SCHEMA
                    or report.get("status") != "COMPLETED"
                    or report.get("calculation_implementation_sha256") != implementation_sha256):
                raise ValueError("pose-source completion report does not match its calculation bindings")
            child_seconds = observation["elapsed_seconds"]
            completion.update(
                status="COMPLETED", worker=observation, child_wall_seconds=child_seconds,
                cumulative_child_wall_seconds=prior_seconds + child_seconds,
                report_sha256=sha256_file(report_path),
            )
            if completion["cumulative_child_wall_seconds"] > POSE_SOURCE_LIMITS["overall_seconds"]:
                raise TimeoutError("pose-source cumulative active child time exceeded 60 seconds")
            receipt.update(
                status="COMPLETED", completion=completion,
                child_wall_seconds=completion["cumulative_child_wall_seconds"],
                input_manifest=report["input_manifest"],
                input_manifest_sha256=report["input_manifest_sha256"],
                report_sha256=completion["report_sha256"],
                calculation_summary={key: report[key] for key in (
                    "schema_version", "status", "scientific_status", "counts", "execution",
                ) if key in report},
            )
            _atomic_write_json(receipt, receipt_path)
            output_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
            if output_bytes > POSE_SOURCE_LIMITS["output_limit_bytes"]:
                raise OSError("pose-source output exceeded 1 MiB after final receipt write")
            summary = _pose_source_summary(report, output)
            summary.update(
                initial_failure={
                    "failure_stage": initial_receipt["failure_stage"],
                    "error": old_error,
                    "stderr_sha256": initial_logs["stderr"]["sha256"],
                },
                completion={key: completion[key] for key in (
                    "status", "prior_child_wall_seconds", "child_wall_seconds",
                    "cumulative_child_wall_seconds", "child_wall_seconds_granted",
                )},
            )
            summary["worker_logs"] = str(worker_folder)
            print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
            return 0
        except KeyboardInterrupt:
            elapsed = (observed_child_seconds if observed_child_seconds is not None
                       else time.monotonic() - started)
            completion.update(
                status="INCOMPLETE", child_wall_seconds=elapsed,
                cumulative_child_wall_seconds=prior_seconds + elapsed,
                failure_stage="supervised_worker_interrupted",
                error={"type": "KeyboardInterrupt", "message": "owner interrupted the supervised worker"},
            )
            receipt.update(status="INCOMPLETE", failure_stage=completion["failure_stage"],
                           error=completion["error"], completion=completion,
                           child_wall_seconds=completion["cumulative_child_wall_seconds"])
            _atomic_write_json(receipt, receipt_path)
            print(json.dumps(_pose_source_summary(receipt, output), indent=2, sort_keys=True))
            return 130
        except Exception as error:
            elapsed = (observed_child_seconds if observed_child_seconds is not None
                       else time.monotonic() - started)
            is_budget_stop = isinstance(error, (TimeoutError, MemoryError)) or "output exceeded" in str(error)
            completion.update(
                status="INCOMPLETE" if is_budget_stop else "FAILED",
                child_wall_seconds=elapsed,
                cumulative_child_wall_seconds=prior_seconds + elapsed,
                failure_stage="supervised_worker", error={"type": type(error).__name__, "message": str(error)},
            )
            receipt.update(
                status=completion["status"], failure_stage=completion["failure_stage"],
                error=completion["error"], completion=completion,
                child_wall_seconds=completion["cumulative_child_wall_seconds"],
            )
            _atomic_write_json(receipt, receipt_path)
            print(json.dumps(_pose_source_summary(receipt, output), indent=2, sort_keys=True))
            return 124 if isinstance(error, TimeoutError) else 125 if is_budget_stop else 1

    output = _pose_source_fresh_output(output)
    receipt = {
        "schema_version": POSE_SOURCE_AGREEMENT_SCHEMA,
        "pipeline_version": POSE_SOURCE_AGREEMENT_SCHEMA,
        "status": "RUNNING", "stage": "saved_pose_source_agreement",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(root), "output_directory": str(output.resolve()),
        "supervisor_pid": os.getpid(), "requested_inputs": requested_inputs,
        "resource_limits": POSE_SOURCE_LIMITS,
        "measurement_scope": (
            "SUPERVISED_CHILD_LAUNCH_THROUGH_EXIT_AND_POST_EXIT_OUTPUT_SCAN; "
            "EXCLUDES_PARENT_IMPORTS_ARGUMENT_PARSING_OUTPUT_DIRECTORY_CREATION_INITIAL_RECEIPT_WRITE_AND_FINAL_RECEIPT_WRITES"
        ),
        "output_measurement_scope": (
            "RECURSIVE_OUTPUT_TREE_FILE_BYTES_AFTER_COMPLETED_RECEIPT_WRITE; "
            "FAILURE_RECEIPT_REWRITE_IF_OVER_LIMIT_IS_OUTSIDE_THIS_OBSERVATION"
        ),
    }
    _atomic_write_json(receipt, output / "run.json")
    command = [
        sys.executable, str(Path(__file__).resolve()),
        *(sys.argv[1:] if argv is None else argv), "--pose-source-agreement-worker",
    ]
    started = time.monotonic()
    try:
        observation = _bounded_process(
            command, output / "worker", POSE_SOURCE_LIMITS["overall_seconds"],
            rss_limit=POSE_SOURCE_LIMITS["rss_limit_bytes"],
            output_limit=POSE_SOURCE_LIMITS["output_limit_bytes"],
        )
        report_path = output / "report.json"
        if not report_path.is_file():
            raise RuntimeError("pose-source worker exited without its report")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("schema_version") != POSE_SOURCE_AGREEMENT_SCHEMA
                or report.get("status") != "COMPLETED"):
            raise ValueError("pose-source worker wrote an unsupported or incomplete report")
        receipt.update(
            status="COMPLETED", input_manifest=report["input_manifest"],
            input_manifest_sha256=report["input_manifest_sha256"],
            report_sha256=sha256_file(report_path), worker=observation,
            child_wall_seconds=time.monotonic() - started,
        )
        _atomic_write_json(receipt, output / "run.json")
        output_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        if output_bytes > POSE_SOURCE_LIMITS["output_limit_bytes"]:
            receipt.update(
                status="INCOMPLETE", failure_stage="final_output_limit",
                error={"type": "OutputLimitError", "message": "pose-source output exceeded 1 MiB after final receipt write"},
            )
            _atomic_write_json(receipt, output / "run.json")
            print(json.dumps(_pose_source_summary(receipt, output), indent=2, sort_keys=True))
            return 125
        print(json.dumps(_pose_source_summary(report, output), indent=2, sort_keys=True, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        receipt.update(
            status="INCOMPLETE", failure_stage="supervised_worker_interrupted",
            error={"type": "KeyboardInterrupt", "message": "owner interrupted the supervised worker"},
            child_wall_seconds=time.monotonic() - started,
        )
        _atomic_write_json(receipt, output / "run.json")
        print(json.dumps(_pose_source_summary(receipt, output), indent=2, sort_keys=True))
        return 130
    except Exception as error:
        is_budget_stop = isinstance(error, (TimeoutError, MemoryError)) or "output exceeded" in str(error)
        receipt.update(
            status="INCOMPLETE" if is_budget_stop else "FAILED",
            failure_stage="supervised_worker",
            error={"type": type(error).__name__, "message": str(error)},
            child_wall_seconds=time.monotonic() - started,
        )
        _atomic_write_json(receipt, output / "run.json")
        print(json.dumps(_pose_source_summary(receipt, output), indent=2, sort_keys=True))
        return 124 if isinstance(error, TimeoutError) else 125 if is_budget_stop else 1


def inspect_correspondence_source(config_path, review_folder, case_id, assessor_id,
                                  *, extract=False, cache_dir=None, backbone=None):
    """Inspect one bound source pair; pretrained extraction is user-local only."""
    import numpy as np

    from pferi import matcher
    from pferi.data.review_answers import load_evidence_development

    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    if cache_dir is None:
        cache_dir = _resource_path(root, load_config(Path(config_path))["paths"]["model_cache"], "model_cache")
    data = load_evidence_development(config_path, [review_folder])
    selected = [sample for sample in data["samples"]
                if sample["source"]["case_id"] == case_id
                and sample["source"]["assessor_id"] == assessor_id]
    if len(selected) != 1:
        raise ValueError("correspondence selection must identify exactly one source observation")
    sample = selected[0]
    crops = [sample["images"][side] for side in ("a", "b")]
    full_grids = [matcher.native_region_grid(crop, [0, 0, 1, 1], (4, 4)) for crop in crops]
    query_grids = [matcher.native_region_grid(crop, sample["regions"][side], (4, 4))
                   if sample["regions"][side] is not None else None
                   for side, crop in zip(("a", "b"), crops)]
    support = (np.outer(query_grids[0]["region_fraction"], query_grids[1]["region_fraction"])
               if all(grid is not None for grid in query_grids) else None)
    model_loads = 0
    feature_source = "NOT_EXTRACTED"
    costs = None
    if extract:
        from pferi.correspondence import dinov2_patch_costs
        if backbone is None:
            backbone = matcher.load_dinov2_correspondence_backbone(cache_dir)
            model_loads = 1
            feature_source = "PINNED_LOCAL_BASE"
        else:
            feature_source = "INJECTED_TEST_BACKBONE"
        extracted = matcher.extract_dinov2_patch_features(backbone, crops)
        bindings = extracted["input_bindings"]
        costs = dinov2_patch_costs(crops, extracted["patch_features"])
    else:
        if backbone is not None:
            raise ValueError("an injected backbone requires extract=True")
        bindings = [{key: value for key, value in matcher.dinov2_correspondence_input(crop).items()
                     if key != "pixel_values"} for crop in crops]

    manifest = {key: sample[key] for key in ("source", "input_bindings", "regions", "targets", "exclusions")}
    feature_config = {
        "model_id": matcher.DINOV2_MODEL_ID, "revision": matcher.DINOV2_MODEL_REVISION,
        "processor_size": [448, 448], "dtype": "float32", "device": "cpu",
        "interpolation": "PIL.Image.Resampling.BILINEAR", "orientation": "AS_DELIVERED_RGB",
        "normalization_mean": [0.485, 0.456, 0.406], "normalization_std": [0.229, 0.224, 0.225],
        "patch_grid_shape": [32, 32], "patch_size": 14,
        "token_layer": "last_hidden_state_after_final_layernorm_without_cls",
        "grid_shape": [4, 4], "pooling": "native_footprint_area_weighted_mean_then_l2",
        "cost": "squared_euclidean_after_pooled_l2", "auxiliary_delta": False,
    }
    report = {
        "schema_version": "pferi.correspondence_input_check.1",
        "pipeline_version": matcher.DINOV2_CORRESPONDENCE_METHOD_VERSION,
        "status": "FEATURE_COST_INTERFACE_ONLY" if extract else "MODEL_FREE_INPUT_PREFLIGHT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                     capture_output=True, text=True).stdout.strip(),
        "implementation_sha256": {name: sha256_file(root / name) for name in (
            "scripts/inspect_resources.py", "src/pferi/matcher.py", "src/pferi/correspondence.py",
            "src/pferi/data/review_answers.py", "src/pferi/data/review_materials.py",
            "src/pferi/data/evidence.py", "src/pferi/data/core.py",
        )},
        "resources_config_sha256": sha256_file(Path(config_path)),
        "input_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "config_sha256": hashlib.sha256(json.dumps(feature_config, sort_keys=True).encode()).hexdigest(),
        "feature_config": feature_config, "input_manifest": manifest,
        "base_snapshot_directory_present": (Path(cache_dir) / "models--facebook--dinov2-small"
                                             / "snapshots" / matcher.DINOV2_MODEL_REVISION).is_dir(),
        "processor_bindings": bindings, "native_grids": full_grids,
        "query_grids": query_grids, "support": support,
        "query_status": "AVAILABLE" if support is not None else "MISSING_REGION",
        "costs": None if costs is None else costs["costs"],
        "cost_method_version": None if costs is None else costs["method_version"],
        "row_capacity": full_grids[0]["capacity"], "col_capacity": full_grids[1]["capacity"],
        "pooling_weight_sums": None if costs is None else costs["pooling_weights"].sum(axis=2),
        "descriptor_norms": None if costs is None else np.linalg.norm(costs["descriptors"], axis=2),
        "execution": {"model_loads": model_loads, "encoder_batches": int(extract),
                      "feature_source": feature_source, "optimizer_steps": 0, "lp_calls": 0,
                      "elapsed_seconds": time.monotonic() - started},
        "runtime": {name: importlib.metadata.version(name) for name in ("numpy", "Pillow", "torch")},
        "anatomical_validity": "NOT_EVALUATED", "marking_resolution": "NOT_EVALUATED",
        "identity_utility": "NOT_EVALUATED", "independent_references_created": False,
        "training_run_admitted": False, "transport_controls": "NOT_SELECTED",
    }
    if extract:
        report["runtime"].update({name: importlib.metadata.version(name) for name in (
            "transformers", "scipy", "safetensors", "huggingface-hub",
        )})
    return json.loads(json.dumps(report, default=lambda value: value.tolist(), allow_nan=False))


def _resource_path(repository_root: Path, value, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"resource path {name!r} must be a nonblank string")
    path = Path(value)
    return path if path.is_absolute() else repository_root / path


def _exposure_ids(path: Path) -> tuple[set[str], set[str], dict]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("schema_version") != EXPOSURE_SCHEMA:
        raise ValueError(f"exposure record must use schema {EXPOSURE_SCHEMA!r}")
    ids = {}
    for field in ("image_ids", "individual_ids"):
        values = record.get(field)
        if not isinstance(values, list) or any(
            not isinstance(value, str) or _is_unknown(value) for value in values
        ):
            raise ValueError(f"exposure {field} must be a list of known, nonblank IDs")
        if len(values) != len(set(values)):
            raise ValueError(f"exposure {field} contains duplicate IDs")
        ids[field] = set(values)
    for field in ("historical_access", "checkpoint_overlap"):
        if field not in record:
            raise ValueError(f"exposure record is missing {field!r}")
    return ids["image_ids"], ids["individual_ids"], record


def inspect_resources(
    config_path: Path,
    *,
    learning_bundle: Path | None = None,
    supervision: bool = False,
    legacy_resources: Path | None = None,
    legacy_auxiliary: bool = False,
) -> None:
    if sum((supervision, learning_bundle is not None, legacy_resources is not None)) > 1:
        raise ValueError("resource inspection output modes are mutually exclusive")
    if legacy_auxiliary and legacy_resources is None:
        raise ValueError("--legacy-auxiliary requires --legacy-resources")
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(config_path)
    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("resource configuration must contain a paths mapping")
    metadata_path = _resource_path(repository_root, paths.get("metadata_csv"), "metadata_csv")
    image_root = _resource_path(repository_root, paths.get("image_root"), "image_root")
    exposure_path = _resource_path(repository_root, paths.get("exposure"), "exposure")

    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if "path" not in (reader.fieldnames or []):
            raise ValueError("provider metadata is missing the 'path' column")
        provider_rows = list(reader)

    available_image_ids = set()
    for provider_row, row in enumerate(provider_rows, 2):
        raw_path = row.get("path")
        if not isinstance(raw_path, str):
            raise ValueError(f"provider row {provider_row} has an invalid path")
        relative_path = source_path(raw_path)
        if (image_root / relative_path).is_file():
            available_image_ids.add(image_id(relative_path))

    exposure_image_ids, exposure_individual_ids, exposure_record = _exposure_ids(exposure_path)
    inventory = build_raw_identity_inventory(
        provider_rows,
        available_image_ids=available_image_ids,
        # This legacy inventory argument records historical exposure, not a future split.
        development_image_ids=exposure_image_ids,
        legacy_flagged_identity_ids=set(),
        metadata_assigned_identity_ids=set(),
    )
    identity_by_image = {
        row["image_id"]: row["individual_id"] for row in inventory["images"]
    }
    mapped_exposure_individual_ids = {
        identity_by_image[image] for image in exposure_image_ids
    }
    if mapped_exposure_individual_ids != exposure_individual_ids:
        missing = sorted(mapped_exposure_individual_ids - exposure_individual_ids)
        extra = sorted(exposure_individual_ids - mapped_exposure_individual_ids)
        raise ValueError(
            "exposure individual_ids do not agree with the image-to-identity mapping "
            f"(missing={missing}, extra={extra})"
        )
    if legacy_resources is not None:
        legacy_root = (
            legacy_resources if legacy_resources.is_absolute()
            else repository_root / legacy_resources
        )
        legacy = load_legacy_resources(legacy_root, inventory)
        if legacy_auxiliary:
            dataset = prepare_image_factor_supervision(
                legacy, repository_root / "sources" / "migration.json", LEGACY_AUXILIARY_SOURCE_ID,
            )
            dataset.update({
                "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
                    "+00:00", "Z"
                ),
                "git_commit": subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=repository_root, check=True,
                    capture_output=True, text=True,
                ).stdout.strip(),
                "implementation_sha256": {
                    relative: sha256_file(repository_root / relative)
                    for relative in (
                        "scripts/inspect_resources.py", "src/pferi/data/legacy.py",
                        "src/pferi/data/inventory.py", "src/pferi/data/core.py",
                    )
                },
            })
            dataset["inputs"].update({
                "resources_config": {"path": str(config_path.resolve()), "sha256": sha256_file(config_path)},
                "metadata_csv": {"path": str(metadata_path.resolve()), "sha256": sha256_file(metadata_path)},
                "recorded_exposure": {"path": str(exposure_path.resolve()), "sha256": sha256_file(exposure_path)},
            })
            print(json.dumps(dataset, indent=2, sort_keys=True))
            return
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        audit = {
            "schema_version": "pferi.legacy_resource_capacity.1",
            "method_version": legacy["method_version"],
            "status": "METADATA_ONLY_NOT_QUALIFIED",
            "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
                "+00:00", "Z"
            ),
            "git_commit": commit,
            "implementation_sha256": {
                relative: sha256_file(repository_root / relative)
                for relative in (
                    "scripts/inspect_resources.py", "src/pferi/data/legacy.py",
                    "src/pferi/data/inventory.py", "src/pferi/data/core.py",
                )
            },
            "inputs": {
                "resources_config": {"path": str(config_path.resolve()), "sha256": sha256_file(config_path)},
                "metadata_csv": {"path": str(metadata_path.resolve()), "sha256": sha256_file(metadata_path)},
                "recorded_exposure": {"path": str(exposure_path.resolve()), "sha256": sha256_file(exposure_path)},
                "legacy_csvs": {
                    name: {
                        "path": str(legacy_root.resolve() / source["path"]),
                        "sha256": source["sha256"],
                        "row_count": source["row_count"],
                    }
                    for name, source in legacy["source_files"].items()
                },
                "verified_legacy_display_images": {
                    "count": len(legacy["verified_display_files"]),
                    "files": legacy["verified_display_files"],
                },
            },
            "capacity": summarize_legacy_resources(
                legacy,
                inventory,
                recorded_image_ids=exposure_image_ids,
                recorded_identity_ids=exposure_individual_ids,
            ),
        }
        print(json.dumps(audit, indent=2, sort_keys=True))
        return
    if supervision:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        audit = {
            "schema_version": "pferi.supervision_capacity.1",
            "method_version": "pferi.raw_annotation_capacity.1",
            "status": "METADATA_ONLY_NOT_QUALIFIED",
            "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
                "+00:00", "Z"
            ),
            "git_commit": commit,
            "implementation_sha256": {
                relative: sha256_file(repository_root / relative)
                for relative in (
                    "scripts/inspect_resources.py", "src/pferi/data/inventory.py",
                    "src/pferi/data/core.py",
                )
            },
            "inputs": {
                name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
                for name, path in (
                    ("resources_config", config_path),
                    ("metadata_csv", metadata_path),
                    ("recorded_exposure", exposure_path),
                )
            },
            "capacity": summarize_supervision_capacity(
                provider_rows, recorded_identity_ids=exposure_individual_ids
            ),
        }
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    summary = inventory["summary"]
    remaining_images = summary["raw_image_count"] - len(exposure_image_ids)
    remaining_identities = summary["raw_identity_count"] - len(exposure_individual_ids)
    unexposed_eligible_images = sum(
        row["metadata_eligible"] and row["individual_id"] not in exposure_individual_ids
        for row in inventory["images"]
    )
    unexposed_eligible_identities = sum(
        identity["metadata_eligible_image_count"] > 0
        and identity["individual_id"] not in exposure_individual_ids
        for identity in inventory["identities"]
    )

    print("CzechLynx raw identity inventory (metadata only)")
    print(
        f"Raw: images={summary['raw_image_count']}, identities={summary['raw_identity_count']}, "
        f"available_files={len(available_image_ids)}"
    )
    print(
        f"Recorded exposure: images={len(exposure_image_ids)}, "
        f"identities={len(exposure_individual_ids)}, "
        f"historical_access={exposure_record['historical_access']}, "
        f"checkpoint_overlap={exposure_record['checkpoint_overlap']}"
    )
    print(
        f"Outside recorded exposure: image_ids={remaining_images}, "
        f"identity_ids={remaining_identities}"
    )
    print(
        f"Metadata eligible: images={summary['metadata_eligible_image_count']}, "
        f"identities={summary['metadata_eligible_identity_count']}"
    )
    print(
        f"Metadata eligible outside recorded exposure: images={unexposed_eligible_images}, "
        f"identities={unexposed_eligible_identities}"
    )
    for source, counts in summary["by_source"].items():
        print(
            f"{source}: images={counts['raw_image_count']}, "
            f"identities={counts['raw_identity_count']}, "
            f"eligible_images={counts['metadata_eligible_image_count']}, "
            f"eligible_identities={counts['metadata_eligible_identity_count']}"
        )
    print("Partition selection: NO_PARTITION_SELECTED")
    print(
        f"Identity reference: {config['reference_basis']}; "
        f"independent field validation: {config['independent_field_validation']}"
    )
    print("Evidence annotations: NOT_READY")
    print(
        "Current inventory flags: legacy history and stopped-preparation assignments "
        "were not imported; archived history remains at local_data/history/source."
    )
    capacity = summarize_learning_capacity(inventory)
    identity_capacity = capacity["identity_encounter_capacity_by_exposure"]
    print("Learning capacity (raw metadata only; future roles unassigned)")
    print(
        f"Known (source, encounter) groups: {capacity['known_source_encounter_group_count']}; "
        f"multi-image: {capacity['multi_image_encounter_group_count']}; "
        "spanning multiple official identities: "
        f"{capacity['multi_identity_encounter_group_count']}"
    )
    print(f"Images with unknown encounters: {capacity['unknown_encounter_image_count']}")
    print(
        "Identities with >=2 distinct known encounters: "
        f"recorded_exposure={identity_capacity['recorded_exposure']['with_at_least_2_known_encounters']}/"
        f"{identity_capacity['recorded_exposure']['identity_count']}; "
        f"no_recorded_exposure={identity_capacity['no_recorded_exposure']['with_at_least_2_known_encounters']}/"
        f"{identity_capacity['no_recorded_exposure']['identity_count']}"
    )
    if learning_bundle is not None:
        bundle = load_learning_bundle(learning_bundle, inventory)
        print("Supplied learning bundle (structural checks only; references unqualified)")
        print(json.dumps(summarize_learning_bundle(bundle, inventory), indent=2))


def main(argv: list[str] | None = None) -> int:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=repository_root / "configs" / "resources.yaml",
        help="resource configuration (default: configs/resources.yaml)",
    )
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--correspondence-profile", type=Path,
        help="profile the elected fixed FIT pair from a saved spatial run; no model or fitting",
    )
    output_mode.add_argument(
        "--correspondence-profile-report", type=Path,
        help="verify a saved numeric profile without a solver or model",
    )
    parser.add_argument("--profile-targets", type=Path, help="completed native risk-target folder")
    parser.add_argument("--profile-output", type=Path, help="fresh numeric-profile output directory")
    parser.add_argument("--profile-worker", action="store_true", help=argparse.SUPPRESS)
    output_mode.add_argument(
        "--pose-source-agreement", type=Path,
        help="compare the original saved AnimalPose predictions with the approved source midline points",
    )
    parser.add_argument("--pose-source-plan", type=Path, help="approved saved component plan")
    parser.add_argument("--pose-source-output", type=Path, help="fresh saved pose-source agreement output")
    parser.add_argument(
        "--complete-pose-source-agreement", action="store_true",
        help="complete the one recorded source-contract worker failure within the original child-time budget",
    )
    parser.add_argument("--pose-source-agreement-worker", action="store_true", help=argparse.SUPPRESS)
    output_mode.add_argument(
        "--learning-bundle", type=Path,
        help="validate a supplied private learning JSON bundle without writing or selecting roles",
    )
    output_mode.add_argument(
        "--supervision",
        action="store_true",
        help="print a metadata-only supervision-capacity JSON audit",
    )
    output_mode.add_argument(
        "--legacy-resources",
        type=Path,
        help="inspect a copied local_data/learning/legacy root without writing or assigning roles",
    )
    output_mode.add_argument(
        "--evidence-transfer", type=Path,
        help="inspect an existing auxiliary run for metadata-only E transfer preparation",
    )
    parser.add_argument("--evidence-run", type=Path,
                        help="completed partial E run directory for --evidence-transfer")
    parser.add_argument("--auxiliary-dataset", type=Path,
                        help="source-masked auxiliary JSON (default: local_data/learning/legacy_auxiliary.json)")
    parser.add_argument(
        "--legacy-auxiliary", action="store_true",
        help="print source-masked original image-factor supervision; requires --legacy-resources",
    )
    output_mode.add_argument(
        "--native-workbooks",
        type=Path,
        help="compare registered native Numbers workbooks with candidate CSVs without modifying inputs",
    )
    output_mode.add_argument(
        "--readiness-resources",
        type=Path,
        help="summarize preserved raw pair-readiness responses without writing or deriving targets",
    )
    output_mode.add_argument(
        "--readiness-display-replay",
        type=Path,
        help="recreate and verify preserved reviewer-display PNG hashes without writing images",
    )
    output_mode.add_argument(
        "--processing-output", type=Path,
        help="write a fresh full-library ledger from configured saved caches; no model execution",
    )
    output_mode.add_argument(
        "--processing-report", type=Path,
        help="print a report from a saved processing ledger without changing it",
    )
    output_mode.add_argument(
        "--evidence-binding", type=Path, nargs="*",
        help="audit existing human-review folders against current native pixels; creates no targets",
    )
    output_mode.add_argument(
        "--evidence-development", type=Path, nargs="*",
        help="check source supervision, actual region pixels and categorical loss without a model",
    )
    output_mode.add_argument(
        "--correspondence-source", type=Path,
        help="preflight one bound source observation without loading a model",
    )
    output_mode.add_argument(
        "--correspondence-landmarks", type=Path,
        help="bind source landmarks to a saved correspondence report without model or solver calls",
    )
    output_mode.add_argument(
        "--correspondence-diagnostic", type=Path,
        help="compare saved coarse costs with a position control on bound landmarks",
    )
    output_mode.add_argument(
        "--correspondence-selection", type=Path,
        help="compare one-plan, local-margin and query-gap selectors at exact common coverages",
    )
    output_mode.add_argument(
        "--anchor-geometry", type=Path,
        help="compare fixed-anchor, affine and crop-position transfer on non-anchor landmarks",
    )
    output_mode.add_argument(
        "--region-affine", type=Path,
        help="inspect affine transfer of existing assessed rectangles without a model",
    )
    parser.add_argument("--region-affine-output", type=Path, help="fresh region geometry output directory")
    output_mode.add_argument(
        "--evidence-group-capacity", type=Path,
        help="check two-role state capacity from a saved binding audit without assigning roles",
    )
    parser.add_argument("--evidence-development-check", type=Path,
                        help="saved source-development check paired with the binding audit")
    parser.add_argument("--landmark-binding", type=Path, help="saved binding for cost or geometry diagnostics")
    parser.add_argument("--correspondence-case", help="exact existing case ID")
    parser.add_argument("--correspondence-assessor", help="exact existing assessor ID")
    parser.add_argument("--correspondence-cache-dir", type=Path, help="local pinned base-model cache")
    parser.add_argument("--extract-correspondence", action="store_true",
                        help="user-local, offline CPU extraction for one pair; no fitting or anatomy assessment")
    parser.add_argument("--correspondence-output", type=Path, help="fresh extraction output directory")
    parser.add_argument(
        "--component-folder", type=Path,
        help="include retained partial component first exports in an evidence binding/development check",
    )
    args = parser.parse_args(argv)
    pose_source_mode = (
        args.pose_source_agreement is not None or args.pose_source_plan is not None
        or args.pose_source_output is not None or args.pose_source_agreement_worker
        or args.complete_pose_source_agreement
    )
    if pose_source_mode:
        allowed = {"config", "pose_source_agreement", "pose_source_plan",
                   "pose_source_output", "pose_source_agreement_worker",
                   "complete_pose_source_agreement"}
        if any(value is not None and value is not False
               for key, value in vars(args).items() if key not in allowed):
            parser.error("pose-source agreement accepts only its declared saved inputs")
        if (args.pose_source_agreement is None or args.pose_source_plan is None
                or args.pose_source_output is None):
            parser.error("pose-source agreement requires its saved run, plan and fresh output")
        return _run_pose_source_agreement(args, argv)
    profile_mode = args.correspondence_profile is not None or args.correspondence_profile_report is not None
    if profile_mode:
        allowed = {"config", "correspondence_profile", "correspondence_profile_report",
                   "profile_targets", "profile_output", "profile_worker"}
        if any(value is not None and value is not False
               for key, value in vars(args).items() if key not in allowed):
            parser.error("numeric profile accepts only its declared saved inputs")
        if args.config != parser.get_default("config"):
            parser.error("numeric profile uses its bound source configuration")
        if args.correspondence_profile is not None:
            if args.profile_targets is None or args.profile_output is None:
                parser.error("--correspondence-profile requires --profile-targets and --profile-output")
        elif args.profile_targets is not None or args.profile_output is not None:
            parser.error("profile replay accepts only --correspondence-profile-report")
        return _run_correspondence_profile(args, argv)
    if args.profile_targets is not None or args.profile_output is not None or args.profile_worker:
        parser.error("profile options require a numeric-profile mode")
    if args.evidence_transfer is None:
        if args.evidence_run is not None or args.auxiliary_dataset is not None:
            parser.error("--evidence-run and --auxiliary-dataset require --evidence-transfer")
    else:
        forbidden = (
            args.evidence_development_check, args.region_affine_output, args.landmark_binding,
            args.correspondence_case, args.correspondence_assessor, args.correspondence_cache_dir,
            args.extract_correspondence, args.correspondence_output, args.component_folder,
            args.legacy_auxiliary,
        )
        if any(value is not None and value is not False for value in forbidden):
            parser.error("--evidence-transfer cannot be combined with other inspection inputs")
        if args.evidence_run is None:
            parser.error("--evidence-transfer requires --evidence-run")
        dataset_path = args.auxiliary_dataset or repository_root / "local_data" / "learning" / "legacy_auxiliary.json"
        report = inspect_auxiliary_evidence_transfer(
            dataset_path, args.evidence_transfer, args.evidence_run,
        )
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.evidence_group_capacity is not None:
        if args.evidence_development_check is None:
            parser.error("--evidence-group-capacity requires --evidence-development-check")
        forbidden = (
            args.landmark_binding, args.region_affine_output, args.correspondence_case,
            args.correspondence_assessor, args.correspondence_cache_dir, args.extract_correspondence,
            args.correspondence_output, args.component_folder, args.legacy_auxiliary,
        )
        if any(value is not None and value is not False for value in forbidden):
            parser.error("saved group capacity cannot be combined with other inspection inputs")
        from pferi.data.review_answers import inspect_evidence_group_capacity
        result = inspect_evidence_group_capacity(
            args.config, args.evidence_group_capacity, args.evidence_development_check,
        )
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.evidence_development_check is not None:
        parser.error("--evidence-development-check requires --evidence-group-capacity")
    if args.region_affine is not None:
        if args.landmark_binding is None or args.region_affine_output is None:
            parser.error("--region-affine requires --landmark-binding and --region-affine-output")
    elif args.region_affine_output is not None:
        parser.error("--region-affine-output requires --region-affine")
    if (args.correspondence_landmarks is not None or args.correspondence_diagnostic is not None
            or args.correspondence_selection is not None or args.anchor_geometry is not None
            or args.region_affine is not None):
        correspondence_options = (
            args.correspondence_source, args.correspondence_case, args.correspondence_assessor,
            args.correspondence_cache_dir, args.extract_correspondence, args.correspondence_output,
        )
        if (any(value is not None and value is not False for value in correspondence_options)
                or args.component_folder is not None or args.legacy_resources is not None
                or args.legacy_auxiliary):
            parser.error("saved correspondence inspection cannot be combined with other inspection inputs")
        if (args.correspondence_diagnostic is not None or args.correspondence_selection is not None
                or args.anchor_geometry is not None or args.region_affine is not None):
            if args.landmark_binding is None:
                parser.error("saved cost/selection/geometry diagnostic requires --landmark-binding")
            if args.region_affine is not None:
                from pferi.data.review_answers import inspect_region_affine, write_region_affine
                if args.region_affine_output.exists():
                    parser.error("region geometry output directory must be fresh")
                result = write_region_affine(
                    inspect_region_affine(args.config, args.region_affine, args.landmark_binding),
                    args.region_affine_output,
                )
            elif args.anchor_geometry is not None:
                from pferi.data.review_answers import inspect_anchor_geometry
                result = inspect_anchor_geometry(args.config, args.anchor_geometry, args.landmark_binding)
            elif args.correspondence_selection is not None:
                from pferi.data.review_answers import inspect_correspondence_selection
                result = inspect_correspondence_selection(
                    args.config, args.correspondence_selection, args.landmark_binding,
                )
            else:
                from pferi.data.review_answers import inspect_correspondence_diagnostic
                result = inspect_correspondence_diagnostic(
                    args.config, args.correspondence_diagnostic, args.landmark_binding,
                )
        else:
            if args.landmark_binding is not None:
                parser.error("--landmark-binding requires a cost, selection or geometry diagnostic")
            from pferi.data.review_answers import inspect_correspondence_landmarks
            result = inspect_correspondence_landmarks(args.config, args.correspondence_landmarks)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.landmark_binding is not None:
        parser.error("--landmark-binding requires a cost, selection or geometry diagnostic")
    correspondence_options = (args.correspondence_case, args.correspondence_assessor,
                              args.correspondence_cache_dir, args.extract_correspondence,
                              args.correspondence_output)
    if args.correspondence_source is None and any(value is not None and value is not False
                                                 for value in correspondence_options):
        parser.error("correspondence options require --correspondence-source")
    if args.correspondence_source is not None:
        if not args.correspondence_case or not args.correspondence_assessor:
            parser.error("provide --correspondence-case and --correspondence-assessor")
        if args.component_folder is not None or args.legacy_auxiliary:
            parser.error("correspondence inspection accepts one existing review folder")
        if args.extract_correspondence != (args.correspondence_output is not None):
            parser.error("--extract-correspondence and --correspondence-output must be supplied together")
        inputs = (args.config, args.correspondence_source,
                  args.correspondence_case, args.correspondence_assessor)
        if args.extract_correspondence:
            inspect_correspondence_source(*inputs, cache_dir=args.correspondence_cache_dir)
            args.correspondence_output.mkdir(parents=True, exist_ok=False)
            worker_code = (
                "import json,runpy,sys; from pathlib import Path; "
                "module=runpy.run_path(sys.argv[1]); "
                "result=module['inspect_correspondence_source']("
                "Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5],"
                "extract=True,cache_dir=Path(sys.argv[6]) if sys.argv[6] else None); "
                "print(json.dumps(result,allow_nan=False))"
            )
            command = [sys.executable, "-c", worker_code, str(Path(__file__).resolve()),
                       str(args.config), str(args.correspondence_source), args.correspondence_case,
                       args.correspondence_assessor, str(args.correspondence_cache_dir or "")]
            try:
                worker = subprocess.run(command, capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired as error:
                (args.correspondence_output / "worker.stderr.txt").write_bytes(error.stderr or b"")
                raise RuntimeError("correspondence extraction exceeded its 120-second process ceiling") from error
            (args.correspondence_output / "worker.stderr.txt").write_text(worker.stderr)
            if worker.returncode:
                raise RuntimeError(f"correspondence extraction failed ({worker.returncode}): {worker.stderr}")
            result = json.loads(worker.stdout)
            from pferi.io import _atomic_write_json
            _atomic_write_json(result, args.correspondence_output / "report.json")
        else:
            result = inspect_correspondence_source(
                *inputs, cache_dir=args.correspondence_cache_dir,
            )
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.legacy_auxiliary and args.legacy_resources is None:
        parser.error("--legacy-auxiliary requires --legacy-resources")
    if args.component_folder is not None and args.evidence_binding is None and args.evidence_development is None:
        parser.error("--component-folder requires --evidence-binding or --evidence-development")
    if args.evidence_binding is not None or args.evidence_development is not None:
        folders = args.evidence_binding if args.evidence_binding is not None else args.evidence_development
        if not folders and args.component_folder is None:
            parser.error("provide an existing review or component folder")
        if args.evidence_binding is not None:
            from pferi.data.review_answers import audit_evidence_binding
            result = audit_evidence_binding(args.config, folders, args.component_folder)
        else:
            from pferi.data.review_answers import load_evidence_development
            from pferi.evidence import check_evidence_development
            result = check_evidence_development(load_evidence_development(args.config, folders, args.component_folder))
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.native_workbooks is not None:
        native_root = (
            args.native_workbooks if args.native_workbooks.is_absolute()
            else repository_root / args.native_workbooks
        )
        print(json.dumps(
            audit_native_workbooks(native_root, repository_root=repository_root),
            indent=2, sort_keys=True,
        ))
        return 0
    if args.readiness_resources is not None:
        readiness = load_readiness_resources(
            args.readiness_resources, source_id=READINESS_OWNER_SOURCE_ID,
        )
        print(json.dumps({
            "root": readiness["root"],
            "source_id": readiness["source_id"],
            "source_files": readiness["source_files"],
            "summary": readiness["summary"],
        }, indent=2, sort_keys=True))
        return 0
    if args.readiness_display_replay is not None:
        readiness = load_readiness_resources(
            args.readiness_display_replay, source_id=READINESS_OWNER_SOURCE_ID,
        )
        print(json.dumps(verify_readiness_displays(readiness), indent=2, sort_keys=True))
        return 0
    if args.processing_output is not None:
        from pferi.data.processing import write_processing_ledger
        print(json.dumps(write_processing_ledger(args.config, args.processing_output), indent=2))
        return 0
    if args.processing_report is not None:
        from pferi.data.processing import regenerate_processing_report
        print(json.dumps(regenerate_processing_report(args.processing_report), indent=2))
        return 0
    inspect_resources(
        args.config,
        learning_bundle=args.learning_bundle,
        supervision=args.supervision,
        legacy_resources=args.legacy_resources,
        legacy_auxiliary=args.legacy_auxiliary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
