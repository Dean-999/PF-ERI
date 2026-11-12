"""Saved-array runtime qualification for the fixed sparse correspondence batch."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path


PIPELINE_VERSION = "pferi.correspondence_batch_profile.1"
RUN_SCHEMA = "pferi.correspondence_batch_profile_run.1"
REPORT_SCHEMA = "pferi.correspondence_batch_profile_report.1"
CERTIFICATE_SCHEMA = "pferi.correspondence_batch_profile_certificates.1"
OUTPUT_RELATIVE = Path("outputs/m2/correspondence_batch_profile")
HISTORICAL_RELATIVE = Path("outputs/m2/correspondence_profile")
PAIR_ID = "fit_snpa_0016_0021"
ENDPOINTS = ["39563_lynx_090", "37969_lynx_086"]
TIMEOUT_SECONDS = 60.0
RSS_LIMIT_BYTES = 4 * 1024**3
OUTPUT_LIMIT_BYTES = 8 * 1024**3
PLANNING_SCREEN_SECONDS = 0.46875
MAX_NORMALIZED_WIDTH = Fraction(1, 10_000_000)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)
_ARTIFACTS = {"inputs.npz", "certificates.json.gz"}
_ALLOWED_FILES = {"run.json", "report.json", *_ARTIFACTS}
_ARRAY_NAMES = {
    "costs", "row_capacity", "col_capacity", "descriptors",
    "grid_bounds_normalized", "native_bounds_crop", "native_bounds_source",
}


def _old_profile():
    from pferi.data import review_answers

    return review_answers


def _json_hash(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _runtime_record(declared_hostname, declared_processor):
    import numpy as np
    import scipy

    actual = {
        "hostname": socket.gethostname(),
        "processor": platform.processor(),
    }
    declared = {"hostname": declared_hostname, "processor": declared_processor}
    if any(not isinstance(value, str) or not value for value in declared.values()):
        raise ValueError("declared hostname and processor are required")
    if declared != actual:
        raise ValueError("declared hostname or processor differs from this workstation")
    runtime = {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "machine": platform.machine(),
        **actual,
        "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "thread_scope": "ENVIRONMENT_CONTROLS_NOT_A_TOTAL_OS_OR_SOLVER_THREAD_MEASUREMENT",
        "competing_workload": "NOT_ASSESSED_BY_PROFILER",
    }
    _validate_runtime_record(runtime, declared)
    return runtime


def _validate_runtime_record(runtime, declared):
    expected = {
        "python": "3.12.13", "numpy": "2.5.4", "scipy": "1.18.1",
        "platform": "macOS-27.2-arm64-arm-64bit", "machine": "arm64",
        "thread_scope": "ENVIRONMENT_CONTROLS_NOT_A_TOTAL_OS_OR_SOLVER_THREAD_MEASUREMENT",
    }
    if not isinstance(runtime, dict) or any(runtime.get(key) != value for key, value in expected.items()):
        raise ValueError("saved runtime tuple differs from the elected workstation condition")
    if any(runtime.get(key) != value for key, value in declared.items()):
        raise ValueError("saved runtime differs from its declared workstation")
    threads = runtime.get("thread_environment")
    if not isinstance(threads, dict) or any(threads.get(name) != "1" for name in THREAD_VARIABLES):
        raise ValueError("saved runtime numerical thread caps differ from the elected condition")
    if not isinstance(runtime.get("competing_workload"), str):
        raise ValueError("saved competing-workload observation is invalid")


def _file_binding(label, path):
    from pferi.data.core import sha256_file

    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"batch profile input is not a file: {label}")
    return {"path": str(path), "sha256": sha256_file(path)}


def _source_bindings(spatial_run, targets_folder, deadline):
    """Validate the elected inputs and compare them with the frozen original profile."""
    from pferi import risk_preparation

    old = _old_profile()
    root = risk_preparation._root()
    old_folder = root / HISTORICAL_RELATIVE
    old_folder, old_run = old._profile_load_run(old_folder)
    if old_run.get("status") != "COMPLETED":
        raise ValueError("historical correspondence profile is not completed")
    old_report = old.inspect_correspondence_profile(old_folder)
    if old_report.get("status") != "COMPLETED":
        raise ValueError("historical correspondence profile replay is not completed")
    old_implementation = old_run.get("implementation_bindings")
    current_old_implementation = old._profile_implementation_bindings(root)
    if current_old_implementation != old_implementation:
        raise ValueError("protected historical profile implementation changed")

    context = old._profile_source_context(spatial_run, targets_folder, deadline)
    if (context["input_manifest"] != old_run.get("input_manifest")
            or context["endpoints"] != old_run.get("endpoints")
            or context["config"] != old_run.get("config")):
        raise ValueError("supplied source or targets differ from the frozen historical profile")
    risk_preparation._assert_manifest_current(context["input_manifest"])
    historical_arrays = old._profile_load_arrays(old_folder)
    expected_arrays = old._profile_source_arrays(context)
    for name in _ARRAY_NAMES:
        import numpy as np

        if not np.array_equal(expected_arrays[name], historical_arrays[name]):
            raise ValueError(f"saved source array differs from the historical profile: {name}")

    input_manifest = dict(context["input_manifest"])
    for name in ("run.json", "report.json", "inputs.npz", "certificates.json.gz"):
        input_manifest[f"historical_profile:{name}"] = _file_binding(
            f"historical profile {name}", old_folder / name,
        )
    return {
        "root": root, "context": context, "arrays": expected_arrays,
        "input_manifest": input_manifest, "config": context["config"],
        "historical": {
            "path": str(old_folder),
            "run_sha256": input_manifest["historical_profile:run.json"]["sha256"],
            "report_sha256": input_manifest["historical_profile:report.json"]["sha256"],
            "inputs_sha256": input_manifest["historical_profile:inputs.npz"]["sha256"],
            "certificates_sha256": input_manifest["historical_profile:certificates.json.gz"]["sha256"],
            "implementation_bindings": old_implementation,
            "pair_body_seconds": old_run.get("timing", {}).get("pair_body_seconds"),
        },
    }


def _implementation_bindings(root, historical_bindings):
    from pferi.data.core import sha256_file

    old = _old_profile()
    actual_historical = old._profile_implementation_bindings(root)
    if actual_historical != historical_bindings:
        raise ValueError("protected historical profile implementation changed")
    files = {
        "src/pferi/correspondence_batch_profile.py",
        "src/pferi/correspondence_batch.py",
        "scripts/profile_correspondence_batch.py",
    }
    bindings = dict(actual_historical)
    for relative in sorted(files):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"batch profile implementation file is missing: {relative}")
        bindings[relative] = sha256_file(path)
    return bindings


def _fixed_config(runtime, declared_workstation, context_config):
    from pferi.data import review_answers

    return {
        "pair_id": PAIR_ID, "endpoints": ENDPOINTS,
        "grid_shape": [8, 8], "edge_count": 4096,
        "capacity_exact": "1/64", "rejection_cost": 1.0,
        "regional_query_count": 16, "regional_threshold": 0.125,
        "regional_normalizer": 0.25, "global_query_count": 1,
        "global_threshold": 0.5, "global_normalizer": 1.0,
        "maximum_normalized_width": float(MAX_NORMALIZED_WIDTH),
        "batch_lp_call_count": 35, "reverse_solve_count": 0,
        "planning_screen_seconds": PLANNING_SCREEN_SECONDS,
        "watchdog_seconds": TIMEOUT_SECONDS, "rss_limit_bytes": RSS_LIMIT_BYTES,
        "output_limit_bytes": OUTPUT_LIMIT_BYTES,
        "declared_workstation": declared_workstation,
        "runtime": runtime,
        "historical_profile_pipeline_version": review_answers.CORRESPONDENCE_PROFILE_PIPELINE_VERSION,
        "source_config": context_config,
    }


def _transpose_arrays(arrays):
    import numpy as np

    return {
        "costs": arrays["costs"].T.copy(),
        "row_capacity": arrays["col_capacity"].copy(),
        "col_capacity": arrays["row_capacity"].copy(),
        "descriptors": arrays["descriptors"][::-1].copy(),
        "grid_bounds_normalized": arrays["grid_bounds_normalized"].copy(),
        "native_bounds_crop": arrays["native_bounds_crop"][::-1].copy(),
        "native_bounds_source": arrays["native_bounds_source"][::-1].copy(),
    }


def _transpose_certificate(certificate):
    certificate = copy.deepcopy(certificate)
    transposed = []
    for edge, mass in certificate["primal"]:
        row, column = divmod(edge, 64)
        transposed.append([column * 64 + row, mass])
    transposed.sort(key=lambda item: item[0])
    return {
        **certificate, "primal": transposed,
        "row_multipliers": certificate["col_multipliers"],
        "col_multipliers": certificate["row_multipliers"],
    }


def transpose_fixed_query_batch(result):
    """Transpose sparse indices and duals, preserving exact objective records."""
    from pferi import correspondence_batch as batch

    queries = batch._fixed_queries()
    by_region = {
        (query["kind"], query["source_quadrant"], query["target_quadrant"]): query
        for query in result["queries"]
    }
    transposed_queries = []
    for query in queries:
        metadata = query["metadata"]
        source = metadata["source_quadrant"]
        target = metadata["target_quadrant"]
        original_key = (metadata["kind"], target, source)
        original = by_region[original_key]
        value = copy.deepcopy(original)
        value.update(metadata)
        value["maximum_support"]["witness"] = [
            [column * 64 + row, mass]
            for edge, mass in original["maximum_support"]["witness"]
            for row, column in [divmod(edge, 64)]
        ]
        value["maximum_support"]["witness"].sort(key=lambda item: item[0])
        proof = value["maximum_support"]["proof"]
        proof["row_cut_exact"], proof["column_cut_exact"] = (
            proof["column_cut_exact"], proof["row_cut_exact"],
        )
        for event_name in ("down", "up"):
            value[event_name]["certificate"] = _transpose_certificate(
                original[event_name]["certificate"],
            )
        transposed_queries.append(value)
    return {
        "schema_version": result["schema_version"], "lp_call_count": result["lp_call_count"],
        "base": {
            "certificate": _transpose_certificate(result["base"]["certificate"]),
            "minimum_cost": copy.deepcopy(result["base"]["minimum_cost"]),
        },
        "queries": transposed_queries,
    }


def _widths(result):
    widths = []
    failures = []
    for query in result["queries"]:
        normalizer = Fraction(query["normalizer"])
        for direction in ("down", "up"):
            gap = query[direction]["gap"]
            exact = (Fraction(gap["upper_exact"]) - Fraction(gap["lower_exact"])) / normalizer
            if exact < 0:
                raise ValueError("batch normalized interval width is negative")
            width = float(exact)
            widths.append(width)
            if exact > MAX_NORMALIZED_WIDTH:
                failures.append({
                    "query": query["name"], "direction": direction,
                    "normalized_width": width,
                })
    return widths, failures


def _validate_bundle(result):
    widths, failures = _widths(result)
    return {"widths": widths, "width_failures": failures}


def _transpose_bundle(bundle, arrays):
    from pferi import correspondence_batch as batch

    if set(bundle) != {"schema_version", "pair_id", "method_version", "forward", "transpose"}:
        raise ValueError("batch profile certificate bundle fields differ from schema")
    if (bundle["schema_version"] != CERTIFICATE_SCHEMA or bundle["pair_id"] != PAIR_ID
            or bundle["method_version"] != "pferi.fixed_query_batch.1"):
        raise ValueError("batch profile certificate bundle binding mismatch")
    forward, reverse = bundle["forward"], bundle["transpose"]
    batch.verify_fixed_query_batch_gaps(forward, arrays["costs"])
    expected_reverse = transpose_fixed_query_batch(forward)
    if expected_reverse != reverse:
        raise ValueError("transposed sparse bundle differs from the exact witness transformation")
    batch.verify_fixed_query_batch_gaps(reverse, arrays["costs"].T)
    return {
        "forward": _validate_bundle(forward),
        "transpose": _validate_bundle(reverse),
    }


def _artifact_payloads(arrays, forward, reverse):
    import io
    import numpy as np

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    input_payload = buffer.getvalue()
    certificate_value = {
        "schema_version": CERTIFICATE_SCHEMA, "pair_id": PAIR_ID,
        "method_version": "pferi.fixed_query_batch.1",
        "forward": forward, "transpose": reverse,
    }
    certificate_payload = gzip.compress(json.dumps(
        certificate_value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8"), mtime=0)
    return input_payload, certificate_payload


def _read_certificate_bundle(folder):
    try:
        payload = gzip.decompress((folder / "certificates.json.gz").read_bytes())
        bundle = json.loads(payload)
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("batch profile certificates are not valid lossless gzip JSON") from error
    if not isinstance(bundle, dict):
        raise ValueError("batch profile certificate bundle is invalid")
    return bundle


def _arrays_from_artifact(folder, expected=None):
    import numpy as np

    with np.load(folder / "inputs.npz", allow_pickle=False) as saved:
        if set(saved.files) != _ARRAY_NAMES:
            raise ValueError("batch profile input array schema mismatch")
        arrays = {name: saved[name] for name in saved.files}
    expected_shapes = {
        "costs": (64, 64), "row_capacity": (64,), "col_capacity": (64,),
        "descriptors": (2, 64, 384), "grid_bounds_normalized": (64, 4),
        "native_bounds_crop": (2, 64, 4), "native_bounds_source": (2, 64, 4),
    }
    if any(arrays[name].shape != shape for name, shape in expected_shapes.items()):
        raise ValueError("batch profile input array shape mismatch")
    if any(arrays[name].dtype != np.dtype("float64") for name in _ARRAY_NAMES):
        raise ValueError("batch profile inputs must use float64 arrays")
    if any(not np.isfinite(arrays[name]).all() for name in _ARRAY_NAMES):
        raise ValueError("batch profile input arrays must be finite")
    if expected is not None:
        for name in _ARRAY_NAMES:
            if not np.array_equal(arrays[name], expected[name]):
                raise ValueError(f"batch profile input array differs from bound source: {name}")
    return arrays


def _counts_template():
    return {
        "batch_call_entry_count": 0, "batch_call_completion_count": 0,
        "solver_entry_count": 0, "solver_completion_count": 0,
        "completed_query_count": 0, "reverse_optimization_count": 0,
        "expected_solver_call_count": 35,
    }


def _report(folder, run, validation=None):
    timing = run.get("timing", {})
    status = run.get("status")
    if status != "COMPLETED":
        disposition = "INCOMPLETE" if status in {"RUNNING", "INCOMPLETE"} else "FAILED"
        counts = run.get("counts", _counts_template())
    elif not run.get("resource_gate_passed", False):
        disposition, counts = "RESOURCE_LIMIT_EXCEEDED", run["counts"]
    elif validation is not None and validation["width_failures"]:
        disposition, counts = "NUMERICAL_REPAIR_REQUIRED", run["counts"]
    elif timing.get("pair_body_seconds", float("inf")) > PLANNING_SCREEN_SECONDS:
        disposition, counts = "COMPUTATION_REPAIR_REQUIRED", run["counts"]
    else:
        disposition, counts = "PROFILE_FITS_PLANNING_SCREEN", run["counts"]
    worker = run.get("worker") or {}
    report = {
        "schema_version": REPORT_SCHEMA, "pipeline_version": PIPELINE_VERSION,
        "stage": "batch_profile", "status": status, "disposition": disposition,
        "scientific_status": "NOT_EVALUATED", "generated_at": run.get("generated_at"),
        "git_commit": run.get("git_commit"), "pair_id": PAIR_ID,
        "endpoints": run.get("endpoints"), "config_sha256": run.get("config_sha256"),
        "input_manifest_sha256": run.get("input_manifest_sha256"),
        "current_implementation_sha256": run.get("current_implementation_sha256"),
        "implementation_bindings": run.get("implementation_bindings"),
        "historical_profile": run.get("historical_profile"),
        "counts": counts, "timing": timing, "resources": run.get("resources"),
        "worker": run.get("worker"), "runtime": run.get("runtime"),
        "declared_workstation": run.get("declared_workstation"),
        "parent_receipt_observed": bool(worker),
        "parent_watchdog_triggered": bool(worker.get("watchdog_triggered", False)),
        "feature_producer": run.get("feature_producer"),
        "maximum_normalized_width": None, "width_failures": [],
        "independent_references_created": False, "utility_metric_created": False,
        "identity_accuracy_evaluated": False, "training_run_admitted": False,
    }
    if validation is not None:
        report["maximum_normalized_width"] = max(validation["widths"], default=None)
        report["width_failures"] = validation["width_failures"]
    for key in ("failure_stage", "lp_count_status", "solver_activity_observation", "error"):
        if run.get(key) is not None:
            report[key] = run[key]
    return report


def _write_report(folder, run, validation=None, *, enforce=True):
    old = _old_profile()
    report = _report(folder, run, validation)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    old._profile_resource_state(folder, len(payload), enforce=enforce)
    old._profile_atomic_bytes(folder, "report.json", payload)
    return report


def _record_failure(folder, run, error, phase, *, incomplete=None):
    is_incomplete = isinstance(error, (TimeoutError, MemoryError)) if incomplete is None else incomplete
    run.update(
        status="INCOMPLETE" if is_incomplete else "FAILED", failure_stage=phase,
        error={"type": type(error).__name__, "message": str(error)},
    )
    if run.get("active_solver_label"):
        run["solver_activity_observation"] = "IN_FLIGHT_UNOBSERVED"
    elif run.get("solver_activity_observation") != "UNOBSERVED_CHILD_BEFORE_DURABLE_RUN":
        run["solver_activity_observation"] = "NO_IN_FLIGHT_BOUNDARY_AT_LAST_DURABLE_RECEIPT"
    run["lp_count_status"] = "DURABLE_LOWER_BOUND_NOT_QUALIFYING"
    run["artifacts_sha256"] = {}
    if (folder / "inputs.npz").is_file():
        from pferi.data.core import sha256_file

        run["artifacts_sha256"]["inputs.npz"] = sha256_file(folder / "inputs.npz")
    run["resource_gate_passed"] = False if isinstance(error, MemoryError) else run.get("resource_gate_passed", False)
    old = _old_profile()
    old._profile_discard_certificates(folder)
    run["resources"] = {
        **old._profile_resource_state(folder, enforce=False),
        "rss_limit_bytes": RSS_LIMIT_BYTES, "output_limit_bytes": OUTPUT_LIMIT_BYTES,
    }
    run.pop("active_solver_label", None)
    run.pop("active_phase", None)
    old._profile_write_json(run, folder, enforce_resources=False)
    return _write_report(folder, run, enforce=False)


def _check_deadline(deadline, phase):
    if time.monotonic() >= deadline:
        raise TimeoutError(f"batch profile exceeded its cooperative {phase} deadline")


def _assert_solver_counts(run, result):
    counts = run["counts"]
    expected = {
        "batch_call_entry_count": 1, "batch_call_completion_count": 1,
        "solver_entry_count": 35, "solver_completion_count": 35,
        "completed_query_count": 17, "reverse_optimization_count": 0,
    }
    if result.get("lp_call_count") != 35 or any(counts.get(key) != value for key, value in expected.items()):
        raise ValueError("observed solver-boundary counts differ from the elected 35-call contract")


def write_correspondence_batch_profile(
    spatial_run, targets_folder, output=None, *, declared_hostname, declared_processor,
    import_seconds=0.0,
):
    """Run one saved-array batch profile and persist both exact witness orientations."""
    api_started = time.perf_counter()
    api_import_started = api_started
    import numpy as np

    from pferi import correspondence as correspondence
    from pferi import correspondence_batch as batch
    from pferi import risk_preparation

    api_import_seconds = time.perf_counter() - api_import_started
    deadline = time.monotonic() + TIMEOUT_SECONDS
    phase = "runtime_validation"
    folder = None
    run = None
    timing = {}
    try:
        runtime = _runtime_record(declared_hostname, declared_processor)
        phase = "source_validation"
        source_started = time.perf_counter()
        source = _source_bindings(spatial_run, targets_folder, deadline)
        old_bindings = source["historical"]["implementation_bindings"]
        implementation = _implementation_bindings(source["root"], old_bindings)
        config = _fixed_config(
            runtime, {"hostname": declared_hostname, "processor": declared_processor}, source["config"],
        )
        config_sha256 = _json_hash(config)
        input_sha256 = _json_hash(source["input_manifest"])
        source_validation_seconds = time.perf_counter() - source_started
        initial_setup_started = time.perf_counter()
        protected = [*source["context"]["protected_paths"], source["root"] / HISTORICAL_RELATIVE]
        folder = risk_preparation._check_output(
            output or source["root"] / OUTPUT_RELATIVE,
            [Path(spatial_run), Path(targets_folder), *protected],
        )
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.mkdir(exist_ok=False)
        run = {
            "schema_version": RUN_SCHEMA, "pipeline_version": PIPELINE_VERSION,
            "stage": "batch_profile", "status": "RUNNING",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": risk_preparation._git_commit(source["root"]),
            "pair_id": PAIR_ID, "endpoints": ENDPOINTS,
            "config": config, "config_sha256": config_sha256,
            "input_manifest": source["input_manifest"], "input_manifest_sha256": input_sha256,
            "implementation_bindings": implementation,
            "current_implementation_sha256": _json_hash(implementation),
            "historical_profile": source["historical"],
            "historical_implementation_bindings": old_bindings,
            "runtime": runtime,
            "declared_workstation": {"hostname": declared_hostname, "processor": declared_processor},
            "feature_producer": source["context"].get("spatial_run", {}).get("producer_kind"),
            "counts": _counts_template(), "artifacts_sha256": {},
            "resource_gate_passed": False,
            "resources": {"rss_limit_bytes": RSS_LIMIT_BYTES, "output_limit_bytes": OUTPUT_LIMIT_BYTES},
            "timing": {"import_seconds": float(import_seconds),
                       "profile_dependency_import_seconds": api_import_seconds,
                       "total_import_seconds": float(import_seconds) + api_import_seconds,
                       "source_validation_seconds": source_validation_seconds},
            "lp_count_status": "DURABLE_LOWER_BOUND_DURING_EXECUTION",
            "solver_activity_observation": "NO_SOLVER_BOUNDARY_ENTERED",
        }
        _old_profile()._profile_write_json(run, folder)
        run["timing"]["initial_receipt_setup_seconds"] = time.perf_counter() - initial_setup_started
        pair_started = time.perf_counter()

        phase = run["active_phase"] = "input_construction_and_historical_array_comparison"
        phase_started = time.perf_counter()
        arrays = _old_profile()._profile_source_arrays(source["context"])
        for name in _ARRAY_NAMES:
            if not np.array_equal(arrays[name], source["arrays"][name]):
                raise ValueError(f"reconstructed source array differs from the frozen profile: {name}")
        input_phase = time.perf_counter() - phase_started
        _check_deadline(deadline, phase)

        counts = run["counts"]
        real_solve = correspondence._solve

        def counted_solve(*args, **kwargs):
            counts["solver_entry_count"] += 1
            run["active_solver_label"] = str(args[0] if args else "unknown")
            try:
                value = real_solve(*args, **kwargs)
            except Exception:
                counts["solver_failure_count"] = counts.get("solver_failure_count", 0) + 1
                run["solver_activity_observation"] = "SOLVER_BOUNDARY_FAILED"
                raise
            else:
                counts["solver_completion_count"] += 1
                return value
            finally:
                run.pop("active_solver_label", None)

        correspondence._solve = counted_solve
        try:
            phase = run["active_phase"] = "batch_solve_and_certificate_construction"
            phase_started = time.perf_counter()
            counts["batch_call_entry_count"] += 1
            _old_profile()._profile_write_json(run, folder)
            forward = batch.fixed_query_batch_gaps(arrays["costs"])
            counts["batch_call_completion_count"] += 1
            counts["completed_query_count"] = 17
            run["solver_activity_observation"] = "NO_SOLVER_BOUNDARY_ACTIVE"
            _old_profile()._profile_write_json(run, folder)
            solve_phase = time.perf_counter() - phase_started
        finally:
            correspondence._solve = real_solve
        _assert_solver_counts(run, forward)
        _check_deadline(deadline, phase)

        phase = run["active_phase"] = "sparse_transposition"
        phase_started = time.perf_counter()
        reverse = transpose_fixed_query_batch(forward)
        transpose_phase = time.perf_counter() - phase_started
        _check_deadline(deadline, phase)

        phase = run["active_phase"] = "prewrite_exact_verification"
        phase_started = time.perf_counter()
        bundle = {
            "schema_version": CERTIFICATE_SCHEMA, "pair_id": PAIR_ID,
            "method_version": "pferi.fixed_query_batch.1",
            "forward": forward, "transpose": reverse,
        }
        validation = _transpose_bundle(bundle, arrays)
        verify_phase = time.perf_counter() - phase_started
        _check_deadline(deadline, phase)

        phase = run["active_phase"] = "artifact_serialization_and_write"
        phase_started = time.perf_counter()
        input_payload, certificate_payload = _artifact_payloads(arrays, forward, reverse)
        old = _old_profile()
        old._profile_resource_state(folder, len(input_payload) + len(certificate_payload))
        old._profile_atomic_bytes(folder, "inputs.npz", input_payload)
        old._profile_resource_state(folder, len(certificate_payload))
        old._profile_atomic_bytes(folder, "certificates.json.gz", certificate_payload)
        write_phase = time.perf_counter() - phase_started
        _check_deadline(deadline, phase)

        phase = run["active_phase"] = "artifact_hash_and_readback_validation"
        phase_started = time.perf_counter()
        from pferi.data.core import sha256_file

        artifacts = {name: sha256_file(folder / name) for name in sorted(_ARTIFACTS)}
        arrays_read = _arrays_from_artifact(folder, arrays)
        bundle_read = _read_certificate_bundle(folder)
        if bundle_read != bundle:
            raise ValueError("read-back sparse certificate bundle differs from the persisted witnesses")
        readback_validation = _transpose_bundle(bundle_read, arrays_read)
        if readback_validation != validation:
            raise ValueError("read-back certificate validation differs from pre-write validation")
        if {name: sha256_file(folder / name) for name in sorted(_ARTIFACTS)} != artifacts:
            raise ValueError("batch profile artifact changed during read-back verification")
        readback_phase = time.perf_counter() - phase_started
        pair_body_seconds = time.perf_counter() - pair_started
        _check_deadline(deadline, phase)
        risk_preparation._assert_manifest_current(source["input_manifest"])
        resources = old._profile_resource_state(folder)
        if resources["peak_rss_bytes"] > RSS_LIMIT_BYTES or resources["output_bytes"] > OUTPUT_LIMIT_BYTES:
            raise MemoryError("batch profile exceeded the elected cooperative resource limits")
        timing = {
            **run["timing"],
            "api_elapsed_seconds": time.perf_counter() - api_started,
            "pair_body_seconds": pair_body_seconds,
            "pair_body_phase_seconds": {
                "input_construction_and_historical_array_comparison": input_phase,
                "batch_solve_and_certificate_construction": solve_phase,
                "sparse_transposition": transpose_phase,
                "prewrite_exact_verification": verify_phase,
                "artifact_serialization_and_write": write_phase,
                "artifact_hash_and_readback_validation": readback_phase,
            },
            "pair_body_unassigned_overhead_seconds": pair_body_seconds - sum((
                input_phase, solve_phase, transpose_phase, verify_phase, write_phase, readback_phase,
            )),
            "pair_body_elapsed_scope": (
                "SOURCE_ARRAY_RECONSTRUCTION_THROUGH_HASHED_ARRAY_AND_FORWARD_TRANSPOSE_WITNESS_READBACK"
            ),
            "api_elapsed_scope": (
                "PROFILE_API_ENTRY_BEFORE_NUMERICAL_IMPORTS_THROUGH_ARTIFACT_READBACK_BEFORE_PARENT_RECEIPT"
            ),
            "planning_screen_seconds": PLANNING_SCREEN_SECONDS,
        }
        run.update(
            status="COMPLETED", counts={
                **counts, "pair_count": 1, "query_count": 17,
                "feature_count": 34, "maximum_support_witness_count": 17,
                "base_certificate_count": 1, "event_certificate_count": 34,
            },
            artifacts_sha256=artifacts, resource_gate_passed=True,
            resources={
                **resources, "rss_limit_bytes": RSS_LIMIT_BYTES,
                "output_limit_bytes": OUTPUT_LIMIT_BYTES,
            },
            timing=timing, widths=validation["forward"]["widths"],
            width_failures=validation["forward"]["width_failures"],
            numerical_gate_passed=not validation["forward"]["width_failures"],
            active_phase="completed_before_parent_receipt",
            lp_count_status="EXACT_35_ENTRIES_AND_COMPLETIONS",
            solver_activity_observation="NO_SOLVER_BOUNDARY_ACTIVE",
        )
        run["resource_gate_passed"] = (
            resources["peak_rss_bytes"] <= RSS_LIMIT_BYTES
            and resources["output_bytes"] <= OUTPUT_LIMIT_BYTES
        )
        run.pop("active_phase", None)
        old._profile_write_json(run, folder)
        report = _write_report(folder, run, validation["forward"])
        return report
    except Exception as error:
        if folder is not None and run is not None and folder.exists():
            run["timing"] = {
                **run.get("timing", {}), **timing,
                "api_elapsed_seconds_to_failure": time.perf_counter() - api_started,
            }
            _record_failure(folder, run, error, phase)
        raise


def _load_run(folder):
    from pferi.data import core

    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError("batch profile output folder may not be a symbolic link")
    folder = folder.resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("batch profile output must be a directory")
    if any((folder / name).is_symlink() for name in ("run.json", "report.json")):
        raise ValueError("batch profile run and report may not be symbolic links")
    names = {path.name for path in folder.iterdir()}
    unknown = names - _ALLOWED_FILES
    unknown -= {
        name for name in names if name.startswith((".run.json.", ".report.json.", ".inputs.npz.", ".certificates.json.gz."))
        and name.endswith(".tmp")
    }
    if unknown:
        raise ValueError("batch profile output contains unrecognized files")
    run, _ = _old_profile()._read_json(folder / "run.json")
    if (not isinstance(run, dict) or run.get("schema_version") != RUN_SCHEMA
            or run.get("pipeline_version") != PIPELINE_VERSION
            or run.get("stage") != "batch_profile"
            or run.get("status") not in {"RUNNING", "COMPLETED", "FAILED", "INCOMPLETE"}):
        raise ValueError("batch profile run schema, pipeline, stage, or status is invalid")
    artifacts = run.get("artifacts_sha256")
    if not isinstance(artifacts, dict) or set(artifacts) - _ARTIFACTS:
        raise ValueError("batch profile artifact bindings are invalid")
    if run["status"] == "COMPLETED" and set(artifacts) != _ARTIFACTS:
        raise ValueError("completed batch profile artifacts are incomplete")
    for name, digest in artifacts.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or core.sha256_file(path) != digest:
            raise ValueError(f"batch profile artifact changed: {name}")
    return folder, run


def _validate_parent_receipt(run):
    import math

    worker = run.get("worker")
    if (not isinstance(worker, dict)
            or set(worker) != {"wall_seconds", "returncode", "deadline_seconds", "watchdog_triggered"}
            or isinstance(worker.get("wall_seconds"), bool)
            or not isinstance(worker.get("wall_seconds"), (int, float))
            or not math.isfinite(worker["wall_seconds"])
            or worker["wall_seconds"] < 0 or worker["wall_seconds"] > TIMEOUT_SECONDS
            or type(worker.get("returncode")) is not int or worker["returncode"] != 0
            or worker.get("deadline_seconds") != TIMEOUT_SECONDS
            or worker.get("watchdog_triggered") is not False):
        raise ValueError("completed batch profile lacks a successful parent worker receipt")
    timing = run.get("timing", {})
    measured = (
        "import_seconds", "profile_dependency_import_seconds", "total_import_seconds",
        "source_validation_seconds", "initial_receipt_setup_seconds",
        "api_elapsed_seconds", "pair_body_seconds", "child_wall_seconds",
        "parent_entry_to_first_receipt_report_publication_seconds",
    )
    for key in measured:
        value = timing.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"completed batch profile has invalid measured timing: {key}")
    if timing["child_wall_seconds"] != worker.get("wall_seconds"):
        raise ValueError("parent child-wall timing differs from its worker receipt")
    if timing["total_import_seconds"] != (
        timing["import_seconds"] + timing["profile_dependency_import_seconds"]
    ):
        raise ValueError("batch profile import timing components do not sum")
    if (timing.get("child_wall_scope") != "PARENT_OBSERVED_SUBPROCESS_START_THROUGH_SUCCESSFUL_WORKER_EXIT"
            or timing.get("parent_entry_elapsed_scope") != (
                "FROM_PARENT_MAIN_ENTRY_AFTER_STANDARD_LIBRARY_IMPORTS_THROUGH_COMPLETED_FIRST_PARENT_RECEIPT_AND_REPORT_PUBLICATION; "
                "EXCLUDES_FINAL_TIMING_RECEIPT_PERSISTENCE_STDOUT_AND_PROCESS_EXIT"
            )
            or timing.get("final_timing_receipt_persistence_scope") != "EXCLUDED_FROM_MEASURED_PARENT_ENDPOINT"):
        raise ValueError("completed batch profile parent timing scope is missing or changed")


def _completed_validation(folder, run, source, *, require_parent_receipt):
    if require_parent_receipt:
        _validate_parent_receipt(run)
    if run.get("current_implementation_sha256") != _json_hash(run.get("implementation_bindings")):
        raise ValueError("batch profile implementation fingerprint mismatch")
    current = _implementation_bindings(
        source["root"], run.get("historical_implementation_bindings", {}),
    )
    if current != run.get("implementation_bindings"):
        raise ValueError("batch profile implementation changed since generation")
    if run.get("input_manifest_sha256") != _json_hash(run.get("input_manifest")):
        raise ValueError("batch profile input manifest fingerprint mismatch")
    if source["input_manifest"] != run.get("input_manifest"):
        raise ValueError("batch profile source input manifest changed")
    if source["historical"] != run.get("historical_profile"):
        raise ValueError("historical profile artifacts or protected bindings changed")
    _validate_runtime_record(run.get("runtime"), run.get("declared_workstation", {}))
    expected_config = _fixed_config(run["runtime"], run["declared_workstation"], source["config"])
    if run.get("config") != expected_config or run.get("config_sha256") != _json_hash(expected_config):
        raise ValueError("batch profile condition configuration changed")
    if run.get("endpoints") != source["context"]["endpoints"]:
        raise ValueError("batch profile endpoint order changed")
    arrays = _arrays_from_artifact(folder, source["arrays"])
    bundle = _read_certificate_bundle(folder)
    validation = _transpose_bundle(bundle, arrays)
    counts = run.get("counts", {})
    if any(counts.get(key) != value for key, value in {
        "batch_call_entry_count": 1, "batch_call_completion_count": 1,
        "solver_entry_count": 35, "solver_completion_count": 35,
        "completed_query_count": 17, "reverse_optimization_count": 0,
        "pair_count": 1, "query_count": 17, "feature_count": 34,
    }.items()):
        raise ValueError("completed batch profile solver counters differ from the elected contract")
    if run.get("widths") != validation["forward"]["widths"] or run.get("width_failures") != validation["forward"]["width_failures"]:
        raise ValueError("batch profile width record differs from exact witnesses")
    if run.get("numerical_gate_passed") != (not validation["forward"]["width_failures"]):
        raise ValueError("batch profile numerical gate differs from exact widths")
    resources = run.get("resources")
    if (not isinstance(resources, dict)
            or type(resources.get("peak_rss_bytes")) is not int
            or type(resources.get("output_bytes")) is not int
            or resources.get("rss_limit_bytes") != RSS_LIMIT_BYTES
            or resources.get("output_limit_bytes") != OUTPUT_LIMIT_BYTES
            or resources["peak_rss_bytes"] < 0 or resources["output_bytes"] < 0
            or resources["peak_rss_bytes"] > RSS_LIMIT_BYTES
            or resources["output_bytes"] > OUTPUT_LIMIT_BYTES
            or run.get("resource_gate_passed") is not True):
        raise ValueError("completed batch profile did not pass its resource gate")
    return validation["forward"]


def inspect_correspondence_batch_profile(folder):
    """Replay saved bindings, exact certificates, and report without solver calls."""
    folder, run = _load_run(folder)
    validation = None
    if run["status"] == "COMPLETED":
        deadline = time.monotonic() + TIMEOUT_SECONDS
        source = _source_bindings(
            Path(run["input_manifest"]["spatial_run"]["path"]).parent,
            Path(run["input_manifest"]["targets_run"]["path"]).parent, deadline,
        )
        validation = _completed_validation(folder, run, source, require_parent_receipt=True)
    report = _report(folder, run, validation)
    saved, _ = _old_profile()._read_json(folder / "report.json")
    if saved != report:
        raise ValueError("batch profile report differs from its run, inputs, and certificates")
    return report


def _finish_parent_failure(folder, run, *, parent_started):
    old = _old_profile()
    old._profile_write_json(run, folder, enforce_resources=False)
    _write_report(folder, run, enforce=False)
    elapsed = time.perf_counter() - parent_started
    run.setdefault("timing", {}).update({
        "parent_entry_to_first_receipt_report_publication_seconds": elapsed,
        "parent_entry_elapsed_scope": (
            "FROM_PARENT_MAIN_ENTRY_AFTER_STANDARD_LIBRARY_IMPORTS_THROUGH_COMPLETED_FIRST_FAILURE_RECEIPT_AND_REPORT_PUBLICATION; "
            "EXCLUDES_FINAL_TIMING_RECEIPT_PERSISTENCE_STDOUT_AND_PROCESS_EXIT"
        ),
        "final_timing_receipt_persistence_scope": "EXCLUDED_FROM_MEASURED_PARENT_ENDPOINT",
    })
    old._profile_write_json(run, folder, enforce_resources=False)
    return _write_report(folder, run, enforce=False)


def _parent_output_folder(output, protected_paths):
    from pferi import risk_preparation

    folder = Path(output).expanduser().absolute()
    if folder.is_symlink():
        raise ValueError("batch profile parent output may not be a symbolic link")
    if not folder.exists():
        folder = risk_preparation._check_output(folder, list(map(Path, protected_paths)))
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.mkdir(exist_ok=False)
        return folder, None
    if not folder.is_dir():
        raise ValueError("batch profile parent output is not a directory")
    run_path = folder / "run.json"
    if run_path.is_file():
        return _load_run(folder)
    temporary = [
        path for path in folder.iterdir()
        if path.name.startswith((".run.json.", ".report.json.", ".inputs.npz.", ".certificates.json.gz."))
        and path.name.endswith(".tmp")
    ]
    if any(path.name not in {item.name for item in temporary} for path in folder.iterdir()):
        raise ValueError("batch profile output without a run contains unrecognized files")
    for path in temporary:
        path.unlink(missing_ok=True)
    return folder, None


def _new_parent_run(status, *, declared_hostname, declared_processor, import_seconds,
                    failure_stage, error_type, error_message):
    from pferi import risk_preparation

    return {
        "schema_version": RUN_SCHEMA, "pipeline_version": PIPELINE_VERSION,
        "stage": "batch_profile", "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": risk_preparation._git_commit(risk_preparation._root()),
        "pair_id": PAIR_ID, "endpoints": ENDPOINTS,
        "declared_workstation": {"hostname": declared_hostname, "processor": declared_processor},
        "runtime": None, "counts": _counts_template(), "artifacts_sha256": {},
        "resources": {"output_bytes": 0, "peak_rss_bytes": None,
                      "rss_limit_bytes": RSS_LIMIT_BYTES, "output_limit_bytes": OUTPUT_LIMIT_BYTES},
        "timing": {"import_seconds": import_seconds},
        "solver_activity_observation": "UNOBSERVED_CHILD_BEFORE_DURABLE_RUN",
        "lp_count_status": "DURABLE_LOWER_BOUND_NO_SOLVER_BOUNDARY_OBSERVED",
        "failure_stage": failure_stage,
        "error": {"type": error_type, "message": error_message},
        "resource_gate_passed": False,
    }


def make_timeout_receipt(output, *, wall_seconds, declared_hostname, declared_processor,
                         import_seconds=0.0, parent_started=None, protected_paths=()):
    """Persist timeout status and durable count lower bounds without certifying output."""
    folder, run = _parent_output_folder(output, protected_paths)
    if run is None:
        run = _new_parent_run(
            "INCOMPLETE", declared_hostname=declared_hostname, declared_processor=declared_processor,
            import_seconds=import_seconds, failure_stage="parent_watchdog_before_worker_receipt",
            error_type="TimeoutError",
            error_message="worker exceeded the 60-second watchdog before its first durable run receipt",
        )
    elif run["status"] in {"RUNNING", "COMPLETED"}:
        run["status"] = "INCOMPLETE"
        run["failure_stage"] = "parent_watchdog"
        run["error"] = {"type": "TimeoutError", "message": "batch profile worker exceeded the 60-second watchdog"}
        run["lp_count_status"] = "DURABLE_LOWER_BOUND_NOT_QUALIFYING"
        run["solver_activity_observation"] = (
            "IN_FLIGHT_UNOBSERVED" if run.get("active_phase") == "batch_solve_and_certificate_construction"
            else "NO_IN_FLIGHT_SOLVER_BOUNDARY_AT_LAST_DURABLE_RECEIPT"
        )
    run["worker"] = {
        "wall_seconds": float(wall_seconds), "returncode": -1,
        "deadline_seconds": TIMEOUT_SECONDS, "watchdog_triggered": True,
    }
    run.setdefault("timing", {}).update({
        "child_wall_seconds": float(wall_seconds),
        "child_wall_scope": "PARENT_OBSERVED_SUBPROCESS_START_THROUGH_TIMEOUT",
    })
    run.pop("active_solver_label", None)
    run.pop("active_phase", None)
    return _finish_parent_failure(folder, run, parent_started=parent_started or time.perf_counter())


def record_worker_exit(output, *, wall_seconds, returncode, error_type="WorkerExitError",
                       error_message=None, declared_hostname="", declared_processor="",
                       import_seconds=0.0, parent_started=None, protected_paths=()):
    """Keep worker failures visible; never promote them from the parent."""
    folder, run = _parent_output_folder(output, protected_paths)
    if run is None:
        status = "INCOMPLETE" if error_type == "TimeoutError" else "FAILED"
        run = _new_parent_run(
            status, declared_hostname=declared_hostname, declared_processor=declared_processor,
            import_seconds=import_seconds, failure_stage="worker_exit_before_first_durable_run_receipt",
            error_type=error_type,
            error_message=error_message or "worker failed before writing its run receipt",
        )
    else:
        if run["status"] == "RUNNING":
            run["status"] = "INCOMPLETE" if error_type == "TimeoutError" else "FAILED"
            run["failure_stage"] = "worker_exit_before_completion"
            run["error"] = {"type": error_type, "message": error_message or f"worker exited with code {returncode}"}
            run["lp_count_status"] = "DURABLE_LOWER_BOUND_NOT_QUALIFYING"
            run["solver_activity_observation"] = (
                "IN_FLIGHT_UNOBSERVED" if run.get("active_phase") == "batch_solve_and_certificate_construction"
                else "NO_IN_FLIGHT_SOLVER_BOUNDARY_AT_LAST_DURABLE_RECEIPT"
            )
        elif run["status"] == "COMPLETED" and returncode != 0:
            run["status"] = "FAILED"
            run["failure_stage"] = "worker_exit_after_validation"
            run["error"] = {"type": error_type, "message": error_message or f"worker exited with code {returncode}"}
    run.pop("active_solver_label", None)
    run.pop("active_phase", None)
    run["worker"] = {
        "wall_seconds": float(wall_seconds), "returncode": int(returncode),
        "deadline_seconds": TIMEOUT_SECONDS, "watchdog_triggered": False,
    }
    run.setdefault("timing", {}).update({
        "child_wall_seconds": float(wall_seconds),
        "child_wall_scope": "PARENT_OBSERVED_SUBPROCESS_START_THROUGH_WORKER_EXIT",
    })
    return _finish_parent_failure(folder, run, parent_started=parent_started or time.perf_counter())


def complete_parent_receipt(folder, *, wall_seconds, import_seconds, parent_started):
    """Validate once, publish the parent receipt, then persist its scoped timing."""
    folder, run = _load_run(folder)
    if run["status"] != "COMPLETED":
        raise ValueError("parent cannot certify a non-completed batch profile")
    try:
        deadline = time.monotonic() + TIMEOUT_SECONDS
        source = _source_bindings(
            Path(run["input_manifest"]["spatial_run"]["path"]).parent,
            Path(run["input_manifest"]["targets_run"]["path"]).parent, deadline,
        )
        validation = _completed_validation(folder, run, source, require_parent_receipt=False)
        expected_report = _report(folder, run, validation)
        saved_report, _ = _old_profile()._read_json(folder / "report.json")
        if saved_report != expected_report:
            raise ValueError("worker report differs from validated run and certificates")
        run["worker"] = {
            "wall_seconds": float(wall_seconds), "returncode": 0,
            "deadline_seconds": TIMEOUT_SECONDS, "watchdog_triggered": False,
        }
        run["timing"].update({
            "import_seconds": float(import_seconds),
            "child_wall_seconds": float(wall_seconds),
            "child_wall_scope": "PARENT_OBSERVED_SUBPROCESS_START_THROUGH_SUCCESSFUL_WORKER_EXIT",
        })
        run["timing"]["parent_entry_elapsed_scope"] = (
            "FROM_PARENT_MAIN_ENTRY_AFTER_STANDARD_LIBRARY_IMPORTS_THROUGH_COMPLETED_FIRST_PARENT_RECEIPT_AND_REPORT_PUBLICATION; "
            "EXCLUDES_FINAL_TIMING_RECEIPT_PERSISTENCE_STDOUT_AND_PROCESS_EXIT"
        )
        old = _old_profile()
        old._profile_write_json(run, folder)
        _write_report(folder, run, validation)
        elapsed = time.perf_counter() - parent_started
        run["timing"]["parent_entry_to_first_receipt_report_publication_seconds"] = elapsed
        run["timing"]["final_timing_receipt_persistence_scope"] = "EXCLUDED_FROM_MEASURED_PARENT_ENDPOINT"
        _validate_parent_receipt(run)
        old._profile_write_json(run, folder)
        return _write_report(folder, run, validation)
    except Exception as error:
        _record_failure(folder, run, error, "parent_receipt_validation_or_publication")
        raise

