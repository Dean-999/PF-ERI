import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pferi import relation_screen, relation_screen_run as screen, risk_preparation, spatial_risk_training
from scripts import check_relation_screen as cli


def _bundle(seed=41):
    rng = np.random.default_rng(seed)
    groups = [f"g{index:02d}" for index in range(8)]
    ranked = sorted(groups, key=lambda group: (
        hashlib.sha256(json.dumps(
            ["pferi.grouped_relation_cv.1", 20261030, "fixture-source", group],
            separators=(",", ":"),
        ).encode()).hexdigest(), group,
    ))
    diagonal_proposals = {}
    for fold, block in enumerate(np.array_split(np.asarray(ranked, dtype=object), 4)):
        for proposal, group in enumerate(block.tolist()):
            diagonal_proposals[group] = proposal

    endpoints, proposals, targets, pair_ids = [], [], [], []
    for left in groups:
        for right in groups:
            same = int(left == right)
            proposal = diagonal_proposals[left] if same else int(left > right)
            endpoints.append((left, right))
            proposals.append(proposal)
            targets.append(proposal ^ same)
            pair_ids.append(f"fit-{left}-{right}")
    endpoints.append(("tune-a", "tune-b"))
    proposals.append(0)
    targets.append(1)
    pair_ids.append("tune-decoy")

    count = len(pair_ids)
    shared = rng.normal(size=(count, 46)).astype(np.float64)
    shared[:, 0] = rng.normal(size=count)
    arrays = {
        "image_ids": np.asarray(["unused"], dtype="U"),
        "pair_ids": np.asarray(pair_ids, dtype="U"),
        "pair_indices": np.zeros((count, 2), dtype=np.int64),
        "shared_scalars": shared,
        "global_gaps": rng.normal(size=(count, 2)).astype(np.float64),
        "regional_gaps": rng.normal(size=(count, 32)).astype(np.float64),
    }
    roles = np.asarray(["FIT"] * 64 + ["TUNE"], dtype="U")
    data = {
        "pair_ids": np.asarray(pair_ids, dtype="U"),
        "roles": roles,
        "targets": np.asarray(targets, dtype=np.int64),
        "proposals": np.asarray(proposals, dtype=np.int64),
        "source_labels": np.asarray(["fixture-source"] * count, dtype="U"),
        "endpoint_groups": endpoints,
    }
    return {
        "arrays": arrays,
        "data": data,
        "run": {
            "status": "COMPLETED", "producer_kind": "SYNTHETIC_TEST",
            "input_manifest": {"fixture": "relation-screen"},
            "cache_folder": "", "artifacts_sha256": {},
        },
        "plan": {
            "prepared_plan_folder": "",
            "source": {},
        },
    }


def _artifact_hashes(bundle):
    digest = hashlib.sha256()
    for name in sorted(bundle["arrays"]):
        value = np.ascontiguousarray(bundle["arrays"][name])
        digest.update(name.encode())
        digest.update(value.dtype.str.encode())
        digest.update(value.tobytes())
    for name in ("targets", "proposals", "roles", "pair_ids", "source_labels"):
        value = np.ascontiguousarray(bundle["data"][name])
        digest.update(name.encode())
        digest.update(value.dtype.str.encode())
        digest.update(value.tobytes())
    digest.update(json.dumps(bundle["data"]["endpoint_groups"]).encode())
    base = digest.hexdigest()
    return {name: hashlib.sha256(f"{name}:{base}".encode()).hexdigest()
            for name in spatial_risk_training.FEATURE_FILES}


def _register(monkeypatch, tmp_path, bundle, name):
    folder = tmp_path / f"features-{name}"
    folder.mkdir()
    cache = tmp_path / f"cache-{name}"
    prepared = tmp_path / f"prepared-{name}"
    cache.mkdir()
    prepared.mkdir()
    source = {}
    for key in ("score_folder", "target_folder", "image_root", "model_cache"):
        value = tmp_path / f"{name}-{key}"
        value.mkdir()
        source[key] = str(value)
    bundle["run"]["cache_folder"] = str(cache)
    bundle["plan"]["prepared_plan_folder"] = str(prepared)
    bundle["plan"]["source"] = source
    registry = getattr(monkeypatch, "_relation_feature_registry", None)
    if registry is None:
        registry = {}
        monkeypatch._relation_feature_registry = registry

        def load(path):
            key = Path(path).resolve()
            return registry[key], _artifact_hashes(registry[key])

        monkeypatch.setattr(spatial_risk_training, "_load_features", load)
    registry[folder.resolve()] = bundle
    return folder


def _prepared(monkeypatch, tmp_path, bundle, name):
    features = _register(monkeypatch, tmp_path, bundle, name)
    plan_folder = tmp_path / f"plan-{name}"
    report = screen.prepare_relation_screen(features, plan_folder)
    assert report["status"] == "COMPLETED"
    return features, plan_folder


def _new_parent(plan_folder, run_folder, monkeypatch):
    plan, _, plan_folder = screen._read_plan_files(plan_folder)
    monkeypatch.setattr(risk_preparation, "_git_commit", lambda root: "synthetic-git")
    runtime = screen._runtime("SYNTHETIC_TEST", configure=True)
    run = screen._fit_run_base(plan, plan_folder, run_folder, runtime)
    run_folder.mkdir()
    screen._write_json(run_folder / "run.json", run, extra=run_folder)
    return run


def _record_child(run_folder, run, child):
    folder = run_folder / f"fold-{child['fold']}" / child["arm"]
    hashes = {name: screen.sha256_file(folder / name)
              for name in ("run.json", "checkpoint.npz", "predictions.npz")}
    run["fit_results"].append({
        "fold": child["fold"], "arm": child["arm"], "folder": str(folder),
        "status": "COMPLETED", "process_wall_seconds": child["process_wall_seconds"],
        "artifacts_sha256": hashes,
    })
    screen._write_json(run_folder / "run.json", run, extra=run_folder, replace=True)


def _fit_one(plan_folder, run_folder, run, fold, arm):
    child = screen.fit_relation_screen_child(plan_folder, run_folder, fold, arm)
    _record_child(run_folder, run, child)
    return child


def test_public_prepare_child_fit_and_saved_report_replay(monkeypatch, tmp_path):
    features, plan_folder = _prepared(monkeypatch, tmp_path, _bundle(), "base")
    plan, _, _ = screen._read_plan_files(plan_folder)
    assert len(plan["rows"]["row_ids"]) == 64
    assert len(plan["rows"]["scores"]) == 64
    assert plan["counts"]["fit_group_count"] == 8
    assert plan["counts"]["sources"]["fixture-source"]["group_count"] == 8
    assert all(item["counts"]["train_rows"] == 36 for item in plan["folds"])
    assert all(item["counts"]["check_rows"] == 4 for item in plan["folds"])
    assert screen.inspect_relation_screen_plan(plan_folder)["tune_rows_used"] == 0

    run_folder = tmp_path / "run-base"
    run = _new_parent(plan_folder, run_folder, monkeypatch)
    for identity in plan["fit_order"]:
        _fit_one(plan_folder, run_folder, run, identity["fold"], identity["arm"])
    run.update(
        status="REPORTING", final_status="COMPLETED", elapsed_seconds=1.0,
        preflight_seconds=0.0,
        resources={"peak_rss_bytes": screen._rss_bytes(),
                   "condition_output_bytes": screen._output_bytes(run_folder),
                   "rss_limit_bytes": screen.RSS_LIMIT_BYTES,
                   "output_limit_bytes": screen.OUTPUT_LIMIT_BYTES},
    )
    screen._write_json(run_folder / "run.json", run, extra=run_folder, replace=True)
    report = screen.relation_screen_report(run_folder, finalize=True)
    assert report["stage"] == "report"
    assert report["model_loaded"] is False
    assert report["tune_usage"] == "NONE"
    assert report["fit_pair_count"] == 64
    assert report["check_pair_count"] == 16
    assert report["fit_group_count"] == 8
    assert len(report["fixed_prediction_leave_one_group_out"]) == 8
    assert set(report["aggregate_metrics_by_arm"]) == {"S", "C", "G", "R"}
    assert set(report["paired_differences_R_minus_comparator"]) == {"S", "C", "G"}

    report_bytes = (run_folder / "report.json").read_bytes()
    run_bytes = (run_folder / "run.json").read_bytes()
    # Change only fold-0 check values/labels and the TUNE decoy; neither may alter fold-0 FIT state.
    changed = copy.deepcopy(_bundle())
    fold0_check = np.asarray(plan["folds"][0]["check_rows"], dtype=np.int64)
    source_rows = np.asarray(plan["rows"]["source_row_indices"], dtype=np.int64)
    for row in fold0_check:
        source_row = source_rows[row]
        changed["data"]["targets"][source_row] ^= 1
        changed["data"]["proposals"][source_row] ^= 1
        changed["arrays"]["shared_scalars"][source_row] += 1000
        changed["arrays"]["global_gaps"][source_row] += 1000
        changed["arrays"]["regional_gaps"][source_row] += 1000
    changed["data"]["targets"][64] ^= 1
    changed["data"]["proposals"][64] ^= 1
    changed["arrays"]["shared_scalars"][64] -= 1000
    changed["arrays"]["global_gaps"][64] -= 1000
    changed["arrays"]["regional_gaps"][64] -= 1000
    _, changed_plan_folder = _prepared(monkeypatch, tmp_path, changed, "changed")
    changed_plan, _, _ = screen._read_plan_files(changed_plan_folder)
    changed_run_folder = tmp_path / "run-changed"
    changed_run = _new_parent(changed_plan_folder, changed_run_folder, monkeypatch)
    _fit_one(changed_plan_folder, changed_run_folder, changed_run, 0, "S")
    _fit_one(changed_plan_folder, changed_run_folder, changed_run, 0, "C")
    for arm in ("S", "C"):
        baseline = screen._load_npz(
            run_folder / "fold-0" / arm / "checkpoint.npz",
            {"anchor_coef", "anchor_bias", "anchor_mean", "anchor_scale",
             "correction_coef", "correction_mean", "correction_scale"},
        )
        changed_state = screen._load_npz(
            changed_run_folder / "fold-0" / arm / "checkpoint.npz", set(baseline),
        )
        assert all(np.array_equal(baseline[key], changed_state[key]) for key in baseline)

    report_path = run_folder / "report.json"
    tampered_report = report_bytes + b" "
    try:
        report_path.write_bytes(tampered_report)
        with pytest.raises(ValueError, match="saved relation screen report"):
            screen.relation_screen_report(run_folder)
        assert report_path.read_bytes() == tampered_report
    finally:
        report_path.write_bytes(report_bytes)

    checkpoint_path = run_folder / "fold-0" / "S" / "checkpoint.npz"
    checkpoint_bytes = checkpoint_path.read_bytes()
    tampered_checkpoint = checkpoint_bytes + b"tamper"
    try:
        checkpoint_path.write_bytes(tampered_checkpoint)
        with pytest.raises(ValueError, match="fit artifacts changed"):
            screen.relation_screen_report(run_folder)
        assert checkpoint_path.read_bytes() == tampered_checkpoint
    finally:
        checkpoint_path.write_bytes(checkpoint_bytes)

    with monkeypatch.context() as replay_guard:
        for name in ("fit_anchor", "fit_correction", "predict_anchor", "predict_correction"):
            replay_guard.setattr(relation_screen, name,
                                 lambda *args, _name=name, **kwargs: (_ for _ in ()).throw(
                                     AssertionError(f"report replay called {_name}")))
        replay = screen.relation_screen_report(run_folder)
        assert replay == report
        assert (run_folder / "report.json").read_bytes() == report_bytes
        assert (run_folder / "run.json").read_bytes() == run_bytes


def test_prepare_and_run_outputs_cannot_overlap_feature_or_plan_trees(monkeypatch, tmp_path):
    features, plan_folder = _prepared(monkeypatch, tmp_path, _bundle(), "protected-output")
    attempted = []

    def unexpected_fit(*args, **kwargs):
        attempted.append((args, kwargs))
        raise AssertionError("protected run output reached a fit worker")

    monkeypatch.setattr(screen.subprocess, "run", unexpected_fit)
    prepare_output = features / "attempt"
    with pytest.raises(ValueError, match="overlaps protected"):
        screen.prepare_relation_screen(features, prepare_output)
    assert not prepare_output.exists()

    run_output = plan_folder / "attempt"
    with pytest.raises(ValueError, match="overlaps protected"):
        screen.fit_relation_screen(plan_folder, run_output)
    assert not run_output.exists()
    assert attempted == []


def _fake_child(command, *, fail_at=None, index=0, **kwargs):
    if "--fit-child" not in command:
        run_folder = Path(command[command.index("--run") + 1])
        run = json.loads((run_folder / "run.json").read_text())
        run["status"] = "COMPLETED"
        run.pop("final_status", None)
        (run_folder / "run.json").write_text(json.dumps(run))
        (run_folder / "report.json").write_text("{}")
        return subprocess.CompletedProcess(command, 0, "report done\n", "")
    output = Path(command[command.index("--output") + 1])
    fold = int(command[command.index("--fold") + 1])
    arm = command[command.index("--arm") + 1]
    folder = output / f"fold-{fold}" / arm
    folder.mkdir(parents=True)
    (folder / "checkpoint.npz").write_bytes(b"synthetic checkpoint")
    (folder / "predictions.npz").write_bytes(b"synthetic predictions")
    if index == fail_at:
        run = {"status": "FAILED", "error": {"type": "SyntheticError", "message": "stop"}}
        status = 2
    else:
        hashes = {name: screen.sha256_file(folder / name)
                  for name in ("checkpoint.npz", "predictions.npz")}
        run = {"status": "COMPLETED", "artifacts_sha256": hashes}
        status = 0
    (folder / "run.json").write_text(json.dumps(run))
    return subprocess.CompletedProcess(command, status, "", "synthetic worker")


@pytest.mark.parametrize("fail_at,expected_status,expected_calls", [(None, "COMPLETED", 17), (2, "FAILED", 3)])
def test_fit_parent_runs_exact_schedule_and_stops_on_first_child_failure(
        monkeypatch, tmp_path, fail_at, expected_status, expected_calls):
    features, plan_folder = _prepared(monkeypatch, tmp_path, _bundle(), f"schedule-{fail_at}")
    calls = []

    def fake_run(command, **kwargs):
        if "--preflight-worker" in command:
            assert kwargs["timeout"] == 60
            return subprocess.CompletedProcess(command, 0, "preflight done\n", "")
        if "--fit-child" in command:
            calls.append((int(command[command.index("--fold") + 1]),
                          command[command.index("--arm") + 1], kwargs["timeout"]))
        return _fake_child(command, fail_at=fail_at,
                           index=len(calls) - 1 if "--fit-child" in command else -1, **kwargs)

    monkeypatch.setattr(risk_preparation, "_git_commit", lambda root: "synthetic-git")
    monkeypatch.setattr(screen.subprocess, "run", fake_run)
    run_folder = tmp_path / f"schedule-run-{fail_at}"
    result = screen.fit_relation_screen(plan_folder, run_folder)
    assert result["status"] == expected_status
    assert len(calls) == (16 if fail_at is None else expected_calls)
    assert [(fold, arm) for fold, arm, _ in calls] == [
        (identity["fold"], identity["arm"]) for identity in screen._expected_fit_order()[:len(calls)]
    ]
    assert all(seconds == 30 for _, _, seconds in calls)
    if fail_at is not None:
        assert result["failure_stage"] == "fit:0:G"
        assert result["fit_results"][-1]["error"]["type"] == "SyntheticError"
    else:
        assert [item["status"] for item in result["fit_results"]] == ["COMPLETED"] * 16


def test_plan_tamper_source_drift_and_config_drift_fail_closed(monkeypatch, tmp_path):
    features, plan_folder = _prepared(monkeypatch, tmp_path, _bundle(), "tamper")
    original = (plan_folder / "report.json").read_bytes()
    (plan_folder / "report.json").write_bytes(original + b" ")
    with pytest.raises(ValueError, match="saved plan report"):
        screen.inspect_relation_screen_plan(plan_folder)
    (plan_folder / "report.json").write_bytes(original)

    bundle = monkeypatch._relation_feature_registry[features.resolve()]
    bundle["arrays"]["shared_scalars"][0, 1] += 1
    with pytest.raises(ValueError, match="feature inputs changed"):
        screen.inspect_relation_screen_plan(plan_folder)

    bundle["arrays"]["shared_scalars"][0, 1] -= 1
    original_config = screen._config
    monkeypatch.setattr(screen, "_config", lambda: {**original_config(), "l2_coefficient": 9.0})
    with pytest.raises(ValueError, match="config changed"):
        screen.inspect_relation_screen_plan(plan_folder)


def test_fit_failure_receipt_and_cooperative_resource_gates(monkeypatch, tmp_path):
    _, plan_folder = _prepared(monkeypatch, tmp_path, _bundle(), "failure")
    plan, _, _ = screen._read_plan_files(plan_folder)
    run_folder = tmp_path / "failure-run"
    run = _new_parent(plan_folder, run_folder, monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic optimizer failure")

    monkeypatch.setattr(relation_screen, "fit_anchor", fail)
    with pytest.raises(RuntimeError, match="synthetic optimizer failure"):
        screen.fit_relation_screen_child(plan_folder, run_folder, 0, "S")
    receipt = json.loads((run_folder / "fold-0" / "S" / "run.json").read_text())
    assert receipt["status"] == "FAILED"
    assert receipt["error"]["message"] == "synthetic optimizer failure"

    monkeypatch.setattr(screen, "_rss_bytes", lambda: screen.RSS_LIMIT_BYTES + 1)
    with pytest.raises(MemoryError, match="RSS ceiling"):
        screen._check_resources(tmp_path)
    monkeypatch.setattr(screen, "_rss_bytes", lambda: 0)
    monkeypatch.setattr(screen, "_output_bytes", lambda extra=None: screen.OUTPUT_LIMIT_BYTES)
    with pytest.raises(OSError, match="output ceiling"):
        screen._check_resources(tmp_path, pending_bytes=1)


def test_cli_complete_job_watchdog_kills_inherited_process_group_and_records_receipt(
        monkeypatch, tmp_path, capsys):
    _, plan_folder = _prepared(monkeypatch, tmp_path, _bundle(), "watchdog")
    output = tmp_path / "watchdog-run"
    driver = tmp_path / "watchdog_driver.py"
    process_ids = tmp_path / "watchdog-process-ids.json"
    worker_marker = tmp_path / "worker-late-marker"
    grandchild_marker = tmp_path / "grandchild-late-marker"
    driver.write_text(
        "import pathlib, subprocess, sys, time\n"
        "worker_marker, grandchild_marker, process_ids = map(pathlib.Path, sys.argv[1:])\n"
        "program = 'import pathlib,sys,time; time.sleep(1.25); pathlib.Path(sys.argv[1]).write_text(\"late\")'\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', program, str(grandchild_marker)])\n"
        "process_ids.write_text(__import__('json').dumps([__import__('os').getpid(), grandchild.pid]))\n"
        "print('worker-started', flush=True)\n"
        "print('worker-warning', file=sys.stderr, flush=True)\n"
        "time.sleep(1.25)\n"
        "worker_marker.write_text('late')\n",
        encoding="utf-8",
    )
    result = cli._command(
        driver, [str(worker_marker), str(grandchild_marker), str(process_ids)],
        0.75, stage="fit", output=output, plan_folder=plan_folder,
    )
    assert result == 124
    time.sleep(0.65)
    assert not worker_marker.exists()
    assert not grandchild_marker.exists()
    worker_pid, grandchild_pid = json.loads(process_ids.read_text())
    for pid in (worker_pid, grandchild_pid):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    captured = capsys.readouterr()
    assert "worker-started" in captured.out
    assert "worker-warning" in captured.err
    receipt = json.loads((output / "run.json").read_text())
    assert receipt["status"] == "INCOMPLETE"
    assert receipt["error"]["type"] == "TimeoutError"


def test_cli_keyboard_interrupt_kills_group_records_reason_and_reraises(
        monkeypatch, tmp_path, capsys):
    _, plan_folder = _prepared(monkeypatch, tmp_path, _bundle(), "interrupt-watchdog")
    output = tmp_path / "interrupt-run"
    driver = tmp_path / "interrupt_driver.py"
    process_ids = tmp_path / "interrupt-process-ids.json"
    worker_marker = tmp_path / "interrupt-worker-late-marker"
    grandchild_marker = tmp_path / "interrupt-grandchild-late-marker"
    driver.write_text(
        "import pathlib, subprocess, sys, time\n"
        "worker_marker, grandchild_marker, process_ids = map(pathlib.Path, sys.argv[1:])\n"
        "program = 'import pathlib,sys,time; time.sleep(0.8); pathlib.Path(sys.argv[1]).write_text(\"late\")'\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', program, str(grandchild_marker)])\n"
        "process_ids.write_text(__import__('json').dumps([__import__('os').getpid(), grandchild.pid]))\n"
        "time.sleep(0.8)\n"
        "worker_marker.write_text('late')\n",
        encoding="utf-8",
    )
    real_popen = cli.subprocess.Popen
    spawned = {}

    class InterruptingProcess:
        def __init__(self, *args, **kwargs):
            self.process = real_popen(*args, **kwargs)
            spawned["process"] = self.process
            self.pid = self.process.pid
            deadline = time.monotonic() + 5
            while not process_ids.is_file() and time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise AssertionError("synthetic worker exited before its grandchild was ready")
                time.sleep(0.01)
            if not process_ids.is_file():
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.communicate()
                raise AssertionError("synthetic worker did not start its grandchild")
            self.interrupt = True

        def communicate(self, timeout=None):
            if self.interrupt:
                self.interrupt = False
                raise KeyboardInterrupt("synthetic Ctrl-C")
            return self.process.communicate(timeout=timeout)

        @property
        def returncode(self):
            return self.process.returncode

    monkeypatch.setattr(cli.subprocess, "Popen", InterruptingProcess)
    try:
        with pytest.raises(KeyboardInterrupt, match="synthetic Ctrl-C"):
            cli._command(
                driver, [str(worker_marker), str(grandchild_marker), str(process_ids)],
                10, stage="fit", output=output, plan_folder=plan_folder,
            )
        worker_pid, grandchild_pid = json.loads(process_ids.read_text())
        for pid in (worker_pid, grandchild_pid):
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        time.sleep(0.9)
        assert not worker_marker.exists()
        assert not grandchild_marker.exists()
        receipt = json.loads((output / "run.json").read_text())
        assert receipt["status"] == "INCOMPLETE"
        assert receipt["error"]["type"] == "KeyboardInterrupt"
        assert "synthetic Ctrl-C" in receipt["error"]["message"]
        captured = capsys.readouterr()
        assert "KeyboardInterrupt" in captured.err
        assert "synthetic Ctrl-C" in captured.err
    finally:
        if process_ids.is_file():
            for pid in json.loads(process_ids.read_text()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if "process" in spawned:
            spawned["process"].communicate(timeout=2)
