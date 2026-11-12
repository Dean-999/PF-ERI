import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from pferi import risk, risk_preparation, risk_training
from test_risk_preparation import _extract, _feature_map, _plan


def _trial(tmp_path, monkeypatch):
    _, _, _, _, markers, _, _, _ = _plan(tmp_path, monkeypatch)
    feature_map = _feature_map()

    def extract(crops):
        ids = [markers[int(np.asarray(crop)[0, 0, 0])] for crop in crops]
        features = [feature_map[image_id].copy() for image_id in ids]
        if "fit_b2" in ids:
            features[ids.index("fit_b2")] *= -1
        return np.stack(features)

    score_folder, _, _, _ = _extract(tmp_path, markers, callback=extract)
    target_folder = tmp_path / "targets"
    risk_preparation.prepare_risk_targets(score_folder, target_folder)
    config = json.loads((risk_training._root() / "configs/risk_training.json").read_text())
    config.update(score_folder=str(score_folder), target_folder=str(target_folder),
                  max_seconds=30, fit_max_seconds=10)
    config["models"]["score_logistic"]["steps"] = 2
    config["models"]["global_logistic"]["steps"] = 2
    config["models"]["global_shallow"]["steps"] = 2
    config_path = tmp_path / "risk_training.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path, score_folder, target_folder


def _expected_risks(score, constant, global_logistic, global_shallow):
    coverage_keys = ("0.25", "0.5", "0.75")

    def per_proposal(value):
        values = [value] * 6 if isinstance(value, (int, float)) else value
        return {
            "0": dict(zip(coverage_keys, values[:3])),
            "1": dict(zip(coverage_keys, values[3:])),
        }

    return {
        "score_logistic": per_proposal(score),
        "fit_constant": per_proposal(constant),
        "global_logistic": per_proposal(global_logistic),
        "global_shallow": per_proposal(global_shallow),
    }


def _logistic_models(score_gradient=0.0, global_gradient=0.0):
    return {
        "score_logistic": {
            "final_gradient_status": "FINITE",
            "final_gradient_inf_norm": score_gradient,
        },
        "global_logistic": {
            "final_gradient_status": "FINITE",
            "final_gradient_inf_norm": global_gradient,
        },
    }


def test_synthetic_trial_round_trip_replays_without_loading_a_model(tmp_path, monkeypatch):
    config_path, _, _ = _trial(tmp_path, monkeypatch)
    plan_folder, run_folder = tmp_path / "training_plan", tmp_path / "training_run"
    plan_report = risk_training.prepare_risk_trial(config_path, plan_folder)
    assert plan_report["computational_status"] == "COMPLETED"
    assert plan_report["counts"]["fit_proposal_counts"] == {"0": 1, "1": 2}
    plan = json.loads((plan_folder / "plan.json").read_text())
    assert plan["parameter_counts"] == {
        "score_logistic": 4, "global_logistic": 8632, "global_shallow": 69090,
    }
    assert plan["feature_dimensions"] == {"score": 1, "global": 4315}
    assert plan["counts"]["role_proposal_error_cells"]["FIT"]["0"]["error_count"] == 1

    report = risk_training.run_risk_trial(plan_folder, run_folder)
    assert report["computational_status"] == "COMPLETED"
    assert report["synthetic_fixture"] is True
    assert report["scientific_scope"] == "GLOBAL_DIAGNOSTIC_ONLY_NOT_PRIMARY_SPATIAL_COMPARATOR"
    assert report["fit_metrics_scope"] == "TRAINING_DIAGNOSTICS_NOT_EVALUATION"
    assert "global_logistic" in report["fit_metrics"]
    assert set(report["runtime_versions"]) == {
        "python", "numpy", "torch", "safetensors", "numpy_blas_backend", "macos",
    }
    assert report["numerical_runtime"]["accelerate_blas_threading_mode"] == "SINGLE_THREADED"
    assert report["numerical_runtime"]["torch_intraop_threads"] == 1
    assert report["tune_metrics"]["fit_constant"]["0"]["bce"] is None
    assert report["tune_metrics"]["fit_constant"]["0"]["bce_status"] == "INFINITE"
    assert report["tune_metrics"]["fit_constant"]["1"]["status"] == "SUPPORTED"

    with np.load(run_folder / "predictions.npz", allow_pickle=False) as predictions:
        for model_name in ("score_logistic", "global_logistic", "global_shallow"):
            restored = risk_training.load_risk_trial_checkpoint(run_folder, model_name)
            data = risk.load_risk_learning_data(
                json.loads((plan_folder / "plan.json").read_text())["score_folder"],
                json.loads((plan_folder / "plan.json").read_text())["target_folder"],
                feature_kind=restored["metadata"]["feature_kind"],
            )
            features = risk.transform_features(data["features"], restored["standardizer"])
            with torch.no_grad():
                logits = restored["model"]._predict_validated(
                    torch.from_numpy(features), torch.from_numpy(data["proposals"]),
                ).numpy()
            np.testing.assert_array_equal(logits, predictions[f"{model_name}_logits"])

    before = {path.relative_to(run_folder).as_posix(): path.read_bytes()
              for path in run_folder.rglob("*") if path.is_file()}
    monkeypatch.setattr(risk, "ProposalRiskHead", lambda *_: pytest.fail("report replay loaded a model"))
    replayed = risk_training.regenerate_risk_trial_report(run_folder)
    assert replayed == report
    after = {path.relative_to(run_folder).as_posix(): path.read_bytes()
             for path in run_folder.rglob("*") if path.is_file()}
    assert after == before


def test_config_and_implementation_drift_refuse_to_run(tmp_path, monkeypatch):
    config_path, _, _ = _trial(tmp_path, monkeypatch)
    plan_folder = tmp_path / "training_plan"
    risk_training.prepare_risk_trial(config_path, plan_folder)

    config = json.loads(config_path.read_text())
    frozen_config = json.loads(config_path.read_text())
    config["models"]["global_shallow"]["steps"] = 1
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="input.*changed|config differs"):
        risk_training.run_risk_trial(plan_folder, tmp_path / "config_drift_run")
    assert not (tmp_path / "config_drift_run").exists()

    config_path.write_text(json.dumps(frozen_config), encoding="utf-8")
    with monkeypatch.context() as drift:
        drift.setattr(risk_training, "_implementation_bindings", lambda _root: {"drift": "changed"})
        with pytest.raises(ValueError, match="implementation"):
            risk_training.run_risk_trial(plan_folder, tmp_path / "implementation_drift_run")
    assert not (tmp_path / "implementation_drift_run").exists()

    with monkeypatch.context() as drift:
        drift.setattr(risk_training, "_runtime_versions", lambda: {"python": "changed"})
        with pytest.raises(ValueError, match="runtime versions changed"):
            risk_training.run_risk_trial(plan_folder, tmp_path / "runtime_drift_run")
    assert not (tmp_path / "runtime_drift_run").exists()

    target_path = Path(frozen_config["target_folder"]) / "targets.json"
    target_path.write_bytes(target_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="inputs changed"):
        risk_training.run_risk_trial(plan_folder, tmp_path / "source_drift_run")
    assert not (tmp_path / "source_drift_run").exists()


def test_timeout_run_keeps_partial_evidence_and_cannot_restore(tmp_path, monkeypatch):
    config_path, _, _ = _trial(tmp_path, monkeypatch)
    plan_folder, run_folder = tmp_path / "training_plan", tmp_path / "training_run"
    risk_training.prepare_risk_trial(config_path, plan_folder)

    def stop_before_fit(*_args, **_kwargs):
        raise TimeoutError("synthetic timeout")

    monkeypatch.setattr(risk, "fit_risk_head", stop_before_fit)
    with pytest.raises(TimeoutError, match="synthetic timeout"):
        risk_training.run_risk_trial(plan_folder, run_folder)
    run = json.loads((run_folder / "run.json").read_text())
    assert run["status"] == "INCOMPLETE"
    assert (run_folder / "config.json").is_file()
    assert risk_training.regenerate_risk_trial_report(run_folder)["comparative_disposition"] == "NOT_EVALUATED"
    with pytest.raises(ValueError, match="not COMPLETED"):
        risk_training.load_risk_trial_checkpoint(run_folder, "score_logistic")

    parent_timeout = tmp_path / "parent_timeout"
    parent_timeout.mkdir()
    partial = parent_timeout / "partial.bin"
    partial.write_bytes(b"preserved")
    timeout_report = risk_training.record_risk_training_timeout(parent_timeout, "run", 30)
    assert timeout_report["computational_status"] == "INCOMPLETE"
    assert partial.read_bytes() == b"preserved"
    assert risk_training.regenerate_risk_trial_report(parent_timeout) == timeout_report
    with pytest.raises(ValueError, match="not COMPLETED"):
        risk_training.load_risk_trial_checkpoint(parent_timeout, "score_logistic")


def test_preparation_requires_fresh_output(tmp_path, monkeypatch):
    config_path, _, _ = _trial(tmp_path, monkeypatch)
    plan_folder = tmp_path / "training_plan"
    risk_training.prepare_risk_trial(config_path, plan_folder)
    with pytest.raises(FileExistsError):
        risk_training.prepare_risk_trial(config_path, plan_folder)


def test_disposition_tie_selects_logistic_and_advantage_is_strict_per_class():
    expected = _expected_risks(0.5, 0.6, 0.2, 0.2)
    disposition, selected, means = risk_training._disposition(
        expected, _logistic_models(), 1e-5,
    )
    assert means["global_logistic"] == means["global_shallow"]
    assert selected == "global_logistic"
    assert disposition == "DESCRIPTIVE_GLOBAL_ADVANTAGE"


def test_disposition_reports_no_advantage_and_mixed_cases():
    no_advantage = _expected_risks(0.2, 0.25, 0.5, 0.6)
    assert risk_training._disposition(no_advantage, _logistic_models(), 1e-5)[0] == (
        "NO_ADVANTAGE_UNDER_FIXED_GLOBAL_CONDITION"
    )

    mixed = _expected_risks(0.5, 0.4, [0.2, 0.2, 0.2, 0.2, 0.2, 0.8], 0.35)
    assert risk_training._disposition(mixed, _logistic_models(), 1e-5)[0] == (
        "MIXED_OR_INCONCLUSIVE_GLOBAL_CONDITION"
    )


def test_optimization_stationarity_overrides_favorable_comparison():
    favorable = _expected_risks(0.5, 0.6, 0.2, 0.3)
    models = _logistic_models(global_gradient=1e-4)
    disposition, selected, _ = risk_training._disposition(favorable, models, 1e-5)
    assert selected == "global_logistic"
    assert disposition == "INCONCLUSIVE_OPTIMIZATION"


def test_cli_process_timeout_invalidates_early_and_late_runs(tmp_path, monkeypatch, capsys):
    config_path, _, _ = _trial(tmp_path, monkeypatch)
    plan_folder = tmp_path / "training_plan"
    risk_training.prepare_risk_trial(config_path, plan_folder)
    script = risk_training._root() / "scripts/train_risk.py"
    spec = importlib.util.spec_from_file_location("train_risk_cli_test", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    original_run = subprocess.run
    timeouts = []

    def timeout_worker(command, *args, **kwargs):
        if len(command) >= 2 and Path(command[1]).resolve() == script.resolve():
            timeouts.append(kwargs["timeout"])
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                assert kwargs["env"][name] == "1"
            if Path(command[command.index("--output") + 1]).name == "late":
                risk_training.run_risk_trial(plan_folder, tmp_path / "late")
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", timeout_worker)
    early_output = tmp_path / "early"
    assert cli.main(["run", "--plan", str(plan_folder), "--output", str(early_output)]) == 124
    early_summary = json.loads(capsys.readouterr().out)
    assert early_summary["computational_status"] == "INCOMPLETE"
    assert early_summary["comparative_disposition"] == "NOT_EVALUATED"
    assert not list(early_output.glob("*.safetensors"))
    with pytest.raises(ValueError, match="not COMPLETED"):
        risk_training.load_risk_trial_checkpoint(early_output, "score_logistic")

    late_output = tmp_path / "late"
    assert cli.main(["run", "--plan", str(plan_folder), "--output", str(late_output)]) == 124
    late_summary = json.loads(capsys.readouterr().out)
    assert late_summary["computational_status"] == "INCOMPLETE"
    assert late_summary["report_path"] == str(late_output / "report.json")
    assert (late_output / "score_logistic.safetensors").is_file()
    assert json.loads((late_output / "run.json").read_text())["status"] == "INCOMPLETE"
    with pytest.raises(ValueError, match="not COMPLETED"):
        risk_training.load_risk_trial_checkpoint(late_output, "score_logistic")
    assert timeouts == [30, 30]


def test_cli_uses_bounded_subprocesses_and_prints_compact_summaries(tmp_path, monkeypatch):
    config_path, _, _ = _trial(tmp_path, monkeypatch)
    plan_folder, run_folder = tmp_path / "training_plan", tmp_path / "training_run"
    script = risk_training._root() / "scripts/train_risk.py"
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def invoke(*arguments):
        result = subprocess.run(
            [sys.executable, str(script), *map(str, arguments)], capture_output=True,
            text=True, timeout=60, env=environment,
        )
        assert result.returncode == 0, result.stderr
        summary = json.loads(result.stdout)
        assert set(summary) <= {
            "stage", "computational_status", "comparative_disposition", "counts",
            "selected_global_model", "report_path", "error",
        }
        return summary

    plan = invoke("prepare", "--config", config_path, "--output", plan_folder)
    assert plan["stage"] == "prepare" and plan["computational_status"] == "COMPLETED"
    run = invoke("run", "--plan", plan_folder, "--output", run_folder)
    assert run["stage"] == "run" and run["computational_status"] == "COMPLETED"
    report = invoke("report", "--run", run_folder)
    assert report["report_path"] == run["report_path"]


@pytest.mark.parametrize("setter_status,readback", [(-1, 1), (0, 0)])
def test_numerical_runtime_rejects_refused_or_unverified_blas_mode(monkeypatch, setter_status, readback):
    backend = Mock()
    backend.BLASSetThreading.return_value = setter_status
    backend.BLASGetThreading.return_value = readback
    monkeypatch.setattr(risk_training.ctypes, "CDLL", lambda *_: backend)
    with pytest.raises(RuntimeError, match="Accelerate rejected|no longer satisfies"):
        risk_training._numerical_runtime(configure=True)


def test_cli_records_backend_limits_and_blas_api_readback(tmp_path, monkeypatch):
    config_path, _, _ = _trial(tmp_path, monkeypatch)
    plan_folder = tmp_path / "controlled_plan"
    script = risk_training._root() / "scripts/train_risk.py"
    result = subprocess.run(
        [sys.executable, str(script), "prepare", "--config", str(config_path), "--output", str(plan_folder)],
        text=True, capture_output=True, timeout=60,
        env={**os.environ, "VECLIB_MAXIMUM_THREADS": "7", "OPENBLAS_NUM_THREADS": "7"},
    )
    assert result.returncode == 0, result.stderr
    control = json.loads((plan_folder / "plan.json").read_text())["numerical_runtime"]
    assert control["numpy_blas_backend"] == "accelerate"
    assert control["accelerate_blas_threading_mode"] == "SINGLE_THREADED"
    assert control["torch_intraop_threads"] == 1
    assert set(control["requested_environment_limits"].values()) == {"1"}
