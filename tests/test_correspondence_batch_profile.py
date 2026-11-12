import copy
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from pferi import correspondence as correspondence
from pferi import correspondence_batch as batch
from pferi import correspondence_batch_profile as profile
from pferi.data import review_answers


def _source_material(root):
    rng = np.random.default_rng(20261030)
    raw_pair = rng.standard_normal((2, 1024, 384)).astype(np.float32)
    token_bounds = np.asarray([
        [column, row, column + 1, row + 1]
        for row in range(32) for column in range(32)
    ], dtype=np.float64)
    source_tokens = token_bounds + np.asarray([100, 200, 100, 200], dtype=np.float64)
    images = {}
    for image_id in profile.ENDPOINTS:
        images[image_id] = {
            "crop_size": [32, 32], "source_bbox_xyxy_exclusive": [100, 200, 132, 232],
            "input_binding": {"token_bounds_xyxy_exclusive": token_bounds.tolist()},
            "token_bounds_source_xyxy_exclusive": source_tokens.tolist(),
        }
    context = {
        "raw_pair": raw_pair, "endpoints": profile.ENDPOINTS,
        "spatial_images": images, "protected_paths": [root / "protected"],
        "config": {"source_config_sha256": "synthetic"},
        "spatial_run": {"producer_kind": "SYNTHETIC_TEST"},
    }
    arrays = review_answers._profile_source_arrays(context)
    spatial = root / "spatial"
    targets = root / "targets"
    spatial.mkdir(parents=True)
    targets.mkdir()
    spatial_run = spatial / "run.json"
    targets_run = targets / "run.json"
    spatial_run.write_text("synthetic spatial run\n")
    targets_run.write_text("synthetic targets run\n")
    old_bindings = {"src/pferi/data/review_answers.py": "a" * 64}
    historical = {
        "path": str(root / "historical"), "run_sha256": "b" * 64,
        "report_sha256": "c" * 64, "inputs_sha256": "d" * 64,
        "certificates_sha256": "e" * 64,
        "implementation_bindings": old_bindings, "pair_body_seconds": 8.703154542,
    }
    input_manifest = {
        "spatial_run": {"path": str(spatial_run), "sha256": hashlib.sha256(spatial_run.read_bytes()).hexdigest()},
        "targets_run": {"path": str(targets_run), "sha256": hashlib.sha256(targets_run.read_bytes()).hexdigest()},
    }
    return {
        "root": root, "context": context, "arrays": arrays,
        "input_manifest": input_manifest, "config": context["config"],
        "historical": historical,
    }, spatial, targets


@pytest.fixture(scope="module")
def _completed_profile(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("batch-profile")
    source, spatial, targets = _source_material(root)
    old_bindings = source["historical"]["implementation_bindings"]
    implementation = {
        **old_bindings, "src/pferi/correspondence_batch_profile.py": "f" * 64,
        "src/pferi/correspondence_batch.py": "1" * 64,
        "scripts/profile_correspondence_batch.py": "2" * 64,
    }
    runtime = {
        "python": "3.12.13", "numpy": "2.5.4", "scipy": "1.18.1",
        "platform": "macOS-27.2-arm64-arm-64bit", "machine": "arm64",
        "hostname": "synthetic-host", "processor": "synthetic-processor",
        "thread_environment": dict.fromkeys(profile.THREAD_VARIABLES, "1"),
        "thread_scope": "ENVIRONMENT_CONTROLS_NOT_A_TOTAL_OS_OR_SOLVER_THREAD_MEASUREMENT",
        "competing_workload": "SYNTHETIC_FIXTURE",
    }
    patch = pytest.MonkeyPatch()
    patch.setattr(profile, "_source_bindings", lambda *args: source)
    patch.setattr(profile, "_implementation_bindings", lambda root, historical: implementation)
    patch.setattr(profile, "_runtime_record", lambda *args: runtime)
    from pferi import risk_preparation
    patch.setattr(risk_preparation, "_git_commit", lambda root: "synthetic-commit")
    batch_calls, solver_calls = [], []
    real_batch, real_solver = batch.fixed_query_batch_gaps, correspondence._solve

    def counted_batch(*args, **kwargs):
        batch_calls.append(1)
        return real_batch(*args, **kwargs)

    def counted_solver(*args, **kwargs):
        solver_calls.append(args[0] if args else "unknown")
        return real_solver(*args, **kwargs)

    patch.setattr(batch, "fixed_query_batch_gaps", counted_batch)
    patch.setattr(correspondence, "_solve", counted_solver)
    output = root / "run"
    profile.write_correspondence_batch_profile(
        spatial, targets, output, declared_hostname="synthetic-host",
        declared_processor="synthetic-processor", import_seconds=0.01,
    )
    report = profile.complete_parent_receipt(
        output, wall_seconds=0.2, import_seconds=0.01,
        parent_started=time.perf_counter() - 0.1,
    )
    request.addfinalizer(patch.undo)
    return {
        "root": root, "source": source, "output": output, "report": report,
        "batch_calls": batch_calls, "solver_calls": solver_calls,
        "implementation": implementation, "spatial": spatial, "targets": targets,
    }


def _copy_run(case, tmp_path, name="copy"):
    output = tmp_path / name
    shutil.copytree(case["output"], output)
    return output


def test_synthetic_profile_counts_one_batch_and_all_35_solver_entries(_completed_profile):
    case = _completed_profile
    run = json.loads((case["output"] / "run.json").read_text())
    assert case["report"]["status"] == "COMPLETED"
    assert case["batch_calls"] == [1]
    assert len(case["solver_calls"]) == 35
    assert run["counts"]["solver_entry_count"] == 35
    assert run["counts"]["solver_completion_count"] == 35
    assert run["counts"]["completed_query_count"] == 17
    assert run["counts"]["reverse_optimization_count"] == 0
    assert run["counts"]["feature_count"] == 34
    assert case["report"]["parent_receipt_observed"] is True
    assert case["report"]["parent_watchdog_triggered"] is False
    timing = run["timing"]
    assert math.isfinite(timing["initial_receipt_setup_seconds"])
    assert timing["initial_receipt_setup_seconds"] >= 0
    assert timing["api_elapsed_seconds"] >= sum(
        timing[key] for key in (
            "profile_dependency_import_seconds", "source_validation_seconds",
            "initial_receipt_setup_seconds", "pair_body_seconds",
        )
    )
    assert set(path.name for path in case["output"].iterdir()) == {
        "run.json", "report.json", "inputs.npz", "certificates.json.gz",
    }


def test_heterogeneous_sparse_transpose_is_exact_and_solver_free(_completed_profile, monkeypatch):
    case = _completed_profile
    with np.load(case["output"] / "inputs.npz", allow_pickle=False) as saved:
        costs = saved["costs"]
    bundle = profile._read_certificate_bundle(case["output"])
    forward, reverse = bundle["forward"], bundle["transpose"]
    assert not np.array_equal(costs, costs.T)

    def no_solver(*args, **kwargs):
        pytest.fail("transpose or verification called the solver")

    monkeypatch.setattr(correspondence, "_solve", no_solver)
    expected = profile.transpose_fixed_query_batch(forward)
    assert expected == reverse
    assert profile.transpose_fixed_query_batch(reverse) == forward
    assert [query["name"] for query in reverse["queries"]] == [
        query["metadata"]["name"] for query in batch._fixed_queries()
    ]
    assert batch.verify_fixed_query_batch_gaps(forward, costs)
    assert batch.verify_fixed_query_batch_gaps(reverse, costs.T)
    arrays = profile._arrays_from_artifact(case["output"])
    validation = profile._transpose_bundle(bundle, arrays)
    assert len(validation["forward"]["widths"]) == 34
    transposed_arrays = profile._transpose_arrays(arrays)
    assert np.array_equal(transposed_arrays["row_capacity"], arrays["col_capacity"])
    assert np.array_equal(transposed_arrays["col_capacity"], arrays["row_capacity"])
    assert np.array_equal(transposed_arrays["native_bounds_crop"], arrays["native_bounds_crop"][::-1])
    assert np.array_equal(transposed_arrays["native_bounds_source"], arrays["native_bounds_source"][::-1])


def test_saved_replay_checks_all_bindings_without_a_solver(_completed_profile, monkeypatch):
    case = _completed_profile

    def no_solver(*args, **kwargs):
        pytest.fail("replay called the solver")

    monkeypatch.setattr(correspondence, "_solve", no_solver)
    assert profile.inspect_correspondence_batch_profile(case["output"]) == case["report"]


def test_replay_rejects_counts_source_arrays_and_implementation_drift(_completed_profile, tmp_path, monkeypatch):
    case = _completed_profile
    wrong_counts = _copy_run(case, tmp_path, "wrong-counts")
    run_path = wrong_counts / "run.json"
    run = json.loads(run_path.read_text())
    run["counts"]["solver_entry_count"] = 34
    run_path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="solver counters"):
        profile.inspect_correspondence_batch_profile(wrong_counts)

    wrong_arrays = _copy_run(case, tmp_path, "wrong-arrays")
    with np.load(wrong_arrays / "inputs.npz", allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    arrays["costs"][0, 0] += 1
    np.savez(wrong_arrays / "inputs.npz", **arrays)
    from pferi.data.core import sha256_file
    run = json.loads((wrong_arrays / "run.json").read_text())
    run["artifacts_sha256"]["inputs.npz"] = sha256_file(wrong_arrays / "inputs.npz")
    (wrong_arrays / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="differs from bound source"):
        profile.inspect_correspondence_batch_profile(wrong_arrays)

    changed = dict(case["implementation"])
    changed["src/pferi/correspondence_batch.py"] = "9" * 64
    monkeypatch.setattr(profile, "_implementation_bindings", lambda *args: changed)
    with pytest.raises(ValueError, match="implementation changed"):
        profile.inspect_correspondence_batch_profile(case["output"])


def test_replay_rejects_certificate_and_report_tampering(_completed_profile, tmp_path):
    case = _completed_profile
    changed_cert = _copy_run(case, tmp_path, "tampered-certificates")
    with (changed_cert / "certificates.json.gz").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        profile.inspect_correspondence_batch_profile(changed_cert)

    changed_report = _copy_run(case, tmp_path, "tampered-report")
    (changed_report / "report.json").write_text("{}\n")
    with pytest.raises(ValueError, match="report differs"):
        profile.inspect_correspondence_batch_profile(changed_report)


@pytest.mark.parametrize(("key", "value", "message"), [
    ("numpy", "wrong-version", "runtime tuple"),
    ("OMP_NUM_THREADS", "2", "thread caps"),
])
def test_completed_replay_rejects_runtime_and_thread_cap_drift(
    _completed_profile, tmp_path, key, value, message,
):
    case = _completed_profile
    output = _copy_run(case, tmp_path, f"wrong-{key}")
    path = output / "run.json"
    run = json.loads(path.read_text())
    if key in profile.THREAD_VARIABLES:
        run["runtime"]["thread_environment"][key] = value
    else:
        run["runtime"][key] = value
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match=message):
        profile.inspect_correspondence_batch_profile(output)


def test_completed_replay_requires_parent_receipt_and_measured_endpoint(_completed_profile, tmp_path):
    case = _completed_profile
    output = _copy_run(case, tmp_path, "missing-worker-receipt")
    path = output / "run.json"
    run = json.loads(path.read_text())
    run["worker"] = None
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="successful parent worker receipt"):
        profile.inspect_correspondence_batch_profile(output)

    output = _copy_run(case, tmp_path, "missing-parent-timing")
    path = output / "run.json"
    run = json.loads(path.read_text())
    del run["timing"]["parent_entry_to_first_receipt_report_publication_seconds"]
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="invalid measured timing"):
        profile.inspect_correspondence_batch_profile(output)

    output = _copy_run(case, tmp_path, "over-watchdog-worker-wall")
    path = output / "run.json"
    run = json.loads(path.read_text())
    run["worker"]["wall_seconds"] = 60.1
    run["timing"]["child_wall_seconds"] = 60.1
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="successful parent worker receipt"):
        profile.inspect_correspondence_batch_profile(output)


def test_completed_replay_rejects_resource_receipt_above_caps(_completed_profile, tmp_path):
    case = _completed_profile
    output = _copy_run(case, tmp_path, "over-resource-limit")
    path = output / "run.json"
    run = json.loads(path.read_text())
    run["resources"]["peak_rss_bytes"] = profile.RSS_LIMIT_BYTES + 1
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="resource gate"):
        profile.inspect_correspondence_batch_profile(output)


def test_parent_receipt_write_failure_demotes_worker_completion(_completed_profile, tmp_path, monkeypatch):
    case = _completed_profile
    output = _copy_run(case, tmp_path, "receipt-write-failure")
    run_path = output / "run.json"
    run = json.loads(run_path.read_text())
    run.pop("worker")
    for key in (
        "child_wall_seconds", "child_wall_scope",
        "parent_entry_to_first_receipt_report_publication_seconds",
        "parent_entry_elapsed_scope", "final_timing_receipt_persistence_scope",
    ):
        run["timing"].pop(key, None)
    review_answers._profile_write_json(run, output)
    arrays = profile._arrays_from_artifact(output)
    validation = profile._transpose_bundle(profile._read_certificate_bundle(output), arrays)
    profile._write_report(output, run, validation["forward"])
    original = review_answers._profile_resource_state

    def fail_enforced_write(folder, additional_bytes=0, *, enforce=True):
        if enforce:
            raise MemoryError("synthetic parent receipt output guard")
        return original(folder, additional_bytes, enforce=False)

    monkeypatch.setattr(review_answers, "_profile_resource_state", fail_enforced_write)
    with pytest.raises(MemoryError, match="parent receipt output guard"):
        profile.complete_parent_receipt(
            output, wall_seconds=0.2, import_seconds=0.01,
            parent_started=time.perf_counter() - 0.1,
        )
    failed = json.loads(run_path.read_text())
    assert failed["status"] == "INCOMPLETE"
    assert failed["failure_stage"] == "parent_receipt_validation_or_publication"
    assert not (output / "certificates.json.gz").exists()
    assert profile.inspect_correspondence_batch_profile(output)["status"] == "INCOMPLETE"


def test_parent_receipt_final_timing_write_failure_is_not_replayable(
    _completed_profile, tmp_path, monkeypatch,
):
    case = _completed_profile
    output = _copy_run(case, tmp_path, "final-timing-write-failure")
    run_path = output / "run.json"
    run = json.loads(run_path.read_text())
    run.pop("worker")
    for key in (
        "child_wall_seconds", "child_wall_scope",
        "parent_entry_to_first_receipt_report_publication_seconds",
        "parent_entry_elapsed_scope", "final_timing_receipt_persistence_scope",
    ):
        run["timing"].pop(key, None)
    review_answers._profile_write_json(run, output)
    arrays = profile._arrays_from_artifact(output)
    validation = profile._transpose_bundle(profile._read_certificate_bundle(output), arrays)
    profile._write_report(output, run, validation["forward"])
    original = review_answers._profile_resource_state
    enforced_writes = 0

    def fail_final_write(folder, additional_bytes=0, *, enforce=True):
        nonlocal enforced_writes
        if enforce:
            enforced_writes += 1
            if enforced_writes == 3:
                raise MemoryError("synthetic final timing receipt guard")
        return original(folder, additional_bytes, enforce=False)

    monkeypatch.setattr(review_answers, "_profile_resource_state", fail_final_write)
    with pytest.raises(MemoryError, match="final timing receipt guard"):
        profile.complete_parent_receipt(
            output, wall_seconds=0.2, import_seconds=0.01,
            parent_started=time.perf_counter() - 0.1,
        )
    run = json.loads(run_path.read_text())
    assert run["status"] == "INCOMPLETE"
    assert run["failure_stage"] == "parent_receipt_validation_or_publication"
    assert profile.inspect_correspondence_batch_profile(output)["status"] == "INCOMPLETE"


def test_solver_failure_is_saved_with_observed_partial_counts(_completed_profile, tmp_path, monkeypatch):
    case = _completed_profile

    def failed_solver(*args, **kwargs):
        raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(correspondence, "_solve", failed_solver)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="synthetic solver failure"):
        profile.write_correspondence_batch_profile(
            case["spatial"], case["targets"], output,
            declared_hostname="synthetic-host", declared_processor="synthetic-processor",
        )
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "FAILED"
    assert run["counts"]["solver_entry_count"] == 1
    assert run["counts"]["solver_completion_count"] == 0
    assert run["failure_stage"] == "batch_solve_and_certificate_construction"
    assert not (output / "certificates.json.gz").exists()


def test_cli_watchdog_records_no_output_timeout_and_thread_caps(_completed_profile, tmp_path, monkeypatch, capsys):
    script_path = Path(__file__).resolve().parents[1] / "scripts/profile_correspondence_batch.py"
    spec = importlib.util.spec_from_file_location("profile_correspondence_batch_cli", script_path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    case = _completed_profile
    output = tmp_path / "timeout"

    def timeout(command, **kwargs):
        assert kwargs["timeout"] == 60
        assert all(kwargs["env"][name] == "1" for name in profile.THREAD_VARIABLES)
        raise subprocess.TimeoutExpired(command, 60)

    monkeypatch.setattr(cli.subprocess, "run", timeout)
    status = cli.main([
        "--spatial-run", str(case["spatial"]), "--targets", str(case["targets"]),
        "--output", str(output), "--declared-hostname", "synthetic-host",
        "--declared-processor", "synthetic-processor",
    ])
    summary = json.loads(capsys.readouterr().out)
    run = json.loads((output / "run.json").read_text())
    assert status == 124
    assert summary["status"] == "INCOMPLETE"
    assert run["counts"]["solver_entry_count"] == 0
    assert run["solver_activity_observation"] == "UNOBSERVED_CHILD_BEFORE_DURABLE_RUN"
    assert run["worker"]["watchdog_triggered"] is True
    assert summary["report_path"] == str(output / "report.json")


def test_watchdog_keeps_last_durable_counts_and_marks_active_call_unobserved(_completed_profile, tmp_path):
    case = _completed_profile
    output = _copy_run(case, tmp_path, "partial-timeout")
    run_path = output / "run.json"
    run = json.loads(run_path.read_text())
    run.update(status="RUNNING", active_phase="batch_solve_and_certificate_construction")
    run["counts"].update(solver_entry_count=8, solver_completion_count=7)
    run_path.write_text(json.dumps(run))
    report = profile.make_timeout_receipt(
        output, wall_seconds=60.0, declared_hostname="synthetic-host",
        declared_processor="synthetic-processor",
    )
    receipt = json.loads(run_path.read_text())
    assert report["status"] == "INCOMPLETE"
    assert receipt["counts"]["solver_entry_count"] == 8
    assert receipt["counts"]["solver_completion_count"] == 7
    assert receipt["solver_activity_observation"] == "IN_FLIGHT_UNOBSERVED"


def test_parent_records_timeout_when_child_created_no_durable_run(_completed_profile, tmp_path):
    output = tmp_path / "interrupted-before-run"
    output.mkdir()
    (output / ".run.json.interrupted.tmp").write_text("partial")
    report = profile.make_timeout_receipt(
        output, wall_seconds=60.0, declared_hostname="synthetic-host",
        declared_processor="synthetic-processor",
    )
    run = json.loads((output / "run.json").read_text())
    assert report["status"] == "INCOMPLETE"
    assert run["counts"]["solver_entry_count"] == 0
    assert run["solver_activity_observation"] == "UNOBSERVED_CHILD_BEFORE_DURABLE_RUN"
    assert not (output / ".run.json.interrupted.tmp").exists()


def test_parent_records_worker_failure_before_any_run_receipt(tmp_path):
    output = tmp_path / "source-failure"
    report = profile.record_worker_exit(
        output, wall_seconds=1.0, returncode=1, error_type="ValueError",
        error_message="synthetic source binding failure",
        declared_hostname="synthetic-host", declared_processor="synthetic-processor",
    )
    run = json.loads((output / "run.json").read_text())
    assert report["status"] == "FAILED"
    assert run["counts"]["solver_entry_count"] == 0
    assert run["failure_stage"] == "worker_exit_before_first_durable_run_receipt"
    assert run["error"]["message"] == "synthetic source binding failure"


def test_cli_refuses_existing_and_protected_output_paths(_completed_profile, tmp_path, monkeypatch):
    script_path = Path(__file__).resolve().parents[1] / "scripts/profile_correspondence_batch.py"
    spec = importlib.util.spec_from_file_location("profile_correspondence_batch_protect", script_path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    case = _completed_profile
    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "keep"
    sentinel.write_text("safe")
    with pytest.raises(FileExistsError):
        cli._output_path(existing, case["spatial"], case["targets"])
    with pytest.raises(ValueError, match="protected"):
        cli._output_path(case["spatial"] / "nested", case["spatial"], case["targets"])
    assert sentinel.read_text() == "safe"


@pytest.mark.parametrize(("seconds", "expected"), [
    (0.1, "PROFILE_FITS_PLANNING_SCREEN"),
    (0.46875, "PROFILE_FITS_PLANNING_SCREEN"),
    (0.468750000001, "COMPUTATION_REPAIR_REQUIRED"),
])
def test_planning_screen_has_fixed_inclusive_boundary(_completed_profile, seconds, expected):
    run = {
        "status": "COMPLETED", "resource_gate_passed": True,
        "timing": {"pair_body_seconds": seconds}, "counts": {},
    }
    validation = {"widths": [0.0], "width_failures": []}
    assert profile._report(Path("."), run, validation)["disposition"] == expected


def test_exact_width_and_resource_gates(_completed_profile):
    case = _completed_profile
    bundle = profile._read_certificate_bundle(case["output"])
    exact_boundary = copy.deepcopy(bundle["forward"])
    gap = exact_boundary["queries"][0]["down"]["gap"]
    gap.update(lower_exact="0/1", upper_exact="1/40000000")
    widths, failures = profile._widths(exact_boundary)
    assert widths[0] == 1e-7 and failures == []
    gap["upper_exact"] = "1/39999999"
    _, failures = profile._widths(exact_boundary)
    assert failures[0]["query"] == exact_boundary["queries"][0]["name"]

    run = {
        "status": "COMPLETED", "resource_gate_passed": False,
        "timing": {"pair_body_seconds": 0.1}, "counts": {},
    }
    assert profile._report(Path("."), run, {"widths": [], "width_failures": []})["disposition"] == "RESOURCE_LIMIT_EXCEEDED"
    run["resource_gate_passed"] = True
    assert profile._report(Path("."), run, {"widths": [1.0], "width_failures": [{"normalized_width": 1.0}]})["disposition"] == "NUMERICAL_REPAIR_REQUIRED"


def test_resource_guard_failure_remains_incomplete(_completed_profile, tmp_path, monkeypatch):
    case = _completed_profile
    original = review_answers._profile_resource_state

    def over_limit(folder, additional_bytes=0, *, enforce=True):
        if enforce:
            raise MemoryError("synthetic RSS ceiling")
        return original(folder, additional_bytes, enforce=False)

    monkeypatch.setattr(review_answers, "_profile_resource_state", over_limit)
    output = tmp_path / "resource-limit"
    with pytest.raises(MemoryError, match="synthetic RSS ceiling"):
        profile.write_correspondence_batch_profile(
            case["spatial"], case["targets"], output,
            declared_hostname="synthetic-host", declared_processor="synthetic-processor",
        )
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "INCOMPLETE"
    assert run["resource_gate_passed"] is False
    assert run["counts"]["solver_entry_count"] == 0

