import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from pferi import risk, spatial_risk, spatial_risk_training as training
from scripts import train_spatial_risk as cli


def _bundle(seed=23):
    rng = np.random.default_rng(seed)
    pair_indices = np.asarray([
        [0, 1], [2, 3], [0, 2], [1, 3],
        [4, 5], [6, 7], [4, 6], [5, 7],
    ], dtype=np.int64)
    roles = np.asarray(["FIT"] * 4 + ["TUNE"] * 4)
    weights = np.arange(1, 9, dtype=np.float64)
    tokens = rng.normal(size=(8, 1024, 384)).astype(np.float32)
    costs = rng.random((8, 64, 64), dtype=np.float64)
    shared = rng.normal(size=(8, 46))
    global_gaps = rng.random((8, 2))
    regional_gaps = rng.random((8, 32))
    targets = np.asarray([0, 1, 1, 0, 0, 1, 0, 1], dtype=np.int64)
    proposals = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    arrays = {
        "image_ids": np.asarray([f"image-{i}" for i in range(8)]),
        "pair_ids": np.asarray([f"pair-{i}" for i in range(8)]),
        "pair_indices": pair_indices,
        "costs": costs,
        "shared_scalars": shared,
        "global_gaps": global_gaps,
        "regional_gaps": regional_gaps,
    }
    data = {
        "targets": targets,
        "proposals": proposals,
        "weights": weights,
        "roles": roles,
        "pair_ids": arrays["pair_ids"].copy(),
        "endpoint_groups": [
            ("fit-0", "fit-1"), ("fit-2", "fit-3"),
            ("fit-0", "fit-2"), ("fit-1", "fit-3"),
            ("tune-0", "tune-1"), ("tune-1", "tune-2"),
            ("tune-2", "tune-3"), ("tune-0", "tune-3"),
        ],
        "source_labels": np.asarray(["source-a", "source-b"] * 4),
    }
    standardizers = {
        "token": spatial_risk.fit_raw_token_standardizer(tokens, pair_indices, weights, roles),
        **spatial_risk.fit_pair_standardizers(
            costs, shared, global_gaps, regional_gaps, weights, roles,
        ),
    }
    return {
        "arrays": arrays,
        "standardizers": standardizers,
        "tokens": tokens,
        "data": data,
        "run": {
            "status": "COMPLETED", "producer_kind": "SYNTHETIC_TEST",
            "synthetic_fixture": True, "input_manifest": {"fixture": "synthetic"},
            "cache_folder": "", "artifacts_sha256": {},
        },
        "plan": {
            "prepared_plan_folder": "",
            "source": {key: "" for key in (
                "score_folder", "target_folder", "image_root", "model_cache",
            )},
            "cohort": {"counts": {}},
        },
    }


def _mock_feature_loader(monkeypatch, folder, bundle):
    folder.mkdir(parents=True, exist_ok=True)
    artifacts = {name: f"{name}-sha256" for name in training.FEATURE_FILES}
    monkeypatch.setattr(training, "_load_features", lambda path: (bundle, artifacts))
    return artifacts


def _parent_run(folder, bundle, artifacts, *, run_id="synthetic-parent"):
    bindings = {"synthetic.py": "synthetic-sha256"}
    feature_binding = training._feature_binding(folder, bundle, artifacts)
    config = training._config()
    manifest = {
        "feature_folder": feature_binding["folder"],
        "feature_artifacts_sha256": artifacts,
        "feature_input_manifest_sha256": feature_binding["feature_input_manifest_sha256"],
    }
    return {
        "schema_version": training.RUN_SCHEMA,
        "pipeline_version": training.PIPELINE_VERSION,
        "stage": "fit",
        "status": "RUNNING",
        "run_id": run_id,
        "generated_at": "2026-10-31T12:00:00Z",
        "git_commit": "synthetic-git",
        "features_folder": str(folder.resolve()),
        "feature_binding": feature_binding,
        "prior_global_diagnostic_reference": {"status": "NOT_APPLICABLE_SYNTHETIC_FIXTURE"},
        "input_manifest": manifest,
        "input_manifest_sha256": training._canonical_hash(manifest),
        "config": config,
        "config_sha256": training._canonical_hash(config),
        "fit_order": training._expected_fit_order(),
        "fit_results": [],
        "implementation_bindings": bindings,
        "current_implementation_sha256": training._canonical_hash(bindings),
        "runtime_versions": training._runtime_versions(),
    }


def _write_parent(folder, run):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")


def test_spatial_fit_round_trip_and_tune_perturbation_do_not_change_fit_state(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(training, "TRAIN_STEPS", 2)
    monkeypatch.setattr(training, "_runtime", lambda configure=False: {"torch_intraop_threads": 1})
    bindings = {"synthetic.py": "synthetic-sha256"}
    monkeypatch.setattr(training, "_code_bindings", lambda root=None: bindings)
    bundle_a = _bundle()
    bundle_b = _bundle()
    bundle_b["tokens"][4:] += 0.75
    bundle_b["arrays"]["costs"][4:] *= 0.5
    bundle_b["arrays"]["shared_scalars"][4:] += 4
    bundle_b["arrays"]["regional_gaps"][4:] *= 0.25
    feature_folder = tmp_path / "features"
    artifacts = _mock_feature_loader(monkeypatch, feature_folder, bundle_a)

    output_models = []
    for index, bundle in enumerate((bundle_a, bundle_b)):
        monkeypatch.setattr(training, "_load_features", lambda path, b=bundle: (b, artifacts))
        comparison = tmp_path / f"comparison-{index}"
        _write_parent(comparison, _parent_run(feature_folder, bundle_a, artifacts,
                                               run_id=f"synthetic-parent-{index}"))
        arm_folder = comparison / f"seed-{training.SEEDS[0]}" / "direct16"
        run = training.fit_spatial_risk_child(
            feature_folder, arm_folder, "direct16", training.SEEDS[0], comparison,
        )
        assert run["status"] == "COMPLETED"
        assert run["fit"]["optimizer_updates"] == 2
        assert run["checkpoint_round_trip_prediction_parity"] is True
        assert run["parameter_count"] == training._EXPECTED_PARAMETER_COUNTS["direct16"]
        assert run["initialization"]["common_initialization_parity"] is True
        assert run["parameter_counts"] == training._EXPECTED_PARAMETER_COUNTS
        with np.load(arm_folder / "predictions.npz", allow_pickle=False) as predictions:
            assert predictions["pair_ids"].tolist() == bundle["data"]["pair_ids"].tolist()
            assert predictions["proposals"].tolist() == bundle["data"]["proposals"].tolist()
            assert predictions["roles"].tolist() == bundle["data"]["roles"].tolist()
            assert predictions["logits"].dtype == np.float64
        output_models.append(load_file(str(arm_folder / "checkpoint.safetensors"), device="cpu"))
    assert output_models[0].keys() == output_models[1].keys()
    assert all(torch.equal(output_models[0][key], output_models[1][key]) for key in output_models[0])
    torch.set_num_threads(threads)


def test_actual_feature_write_load_and_synthetic_fit_path(tmp_path, monkeypatch):
    from pferi import spatial_risk_features, spatial_risk_preparation

    monkeypatch.setattr(training, "TRAIN_STEPS", 2)
    monkeypatch.setattr(training, "_runtime", lambda configure=False: {"torch_intraop_threads": 1})
    monkeypatch.setitem(spatial_risk_preparation._EXPECTED_COUNTS, "pair_count", 3)
    cache = tmp_path / "cache"
    cache.mkdir()
    plan_folder = tmp_path / "plan"
    score_folder = tmp_path / "scores"
    target_folder = tmp_path / "targets"
    image_root = tmp_path / "images"
    model_cache = tmp_path / "model-cache"
    for folder in (plan_folder, score_folder, target_folder, image_root, model_cache):
        folder.mkdir()

    raw_plan = {
        "prepared_plan_folder": str(plan_folder),
        "input_manifest": {},
        "source": {
            "score_folder": str(score_folder), "target_folder": str(target_folder),
            "image_root": str(image_root), "model_cache": str(model_cache),
        },
    }
    for name, payload in (
        ("plan.json", json.dumps(raw_plan).encode()),
        ("run.json", b"synthetic raw-cache run"),
        ("report.json", b"synthetic raw-cache report"),
        (spatial_risk_preparation.CACHE_ARTIFACT, b"synthetic raw-token binding"),
    ):
        (cache / name).write_bytes(payload)
    raw_run = {
        "producer_kind": "SYNTHETIC_TEST",
        "artifacts_sha256": {
            name: spatial_risk_features.sha256_file(cache / name)
            for name in ("plan.json", "run.json", "report.json", spatial_risk_preparation.CACHE_ARTIFACT)
        },
    }

    rng = np.random.default_rng(731)
    tokens = rng.normal(scale=0.01, size=(6, 1024, 384)).astype(np.float32)
    tokens[0, :, 0] += 1.0
    tokens[1, :, 0] -= 1.0
    tokens[2, :, 1] += 1.0
    tokens[3, :, 1] -= 1.0
    tokens[4, :, 2] += 1.0
    tokens[5, :, 2] -= 1.0
    ids = [f"synthetic-{index}" for index in range(6)]
    pair_indices = np.asarray([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    pair_ids = ["fit-a", "fit-b", "tune-a"]
    roles = np.asarray(["FIT", "FIT", "TUNE"])
    weights = np.asarray([1.0, 2.0, 1.0], dtype=np.float64)
    data = {
        "targets": np.asarray([0, 1, 0], dtype=np.int64),
        "proposals": np.asarray([0, 1, 0], dtype=np.int64),
        "weights": weights,
        "roles": roles,
        "pair_ids": pair_ids,
        "endpoint_groups": [("fit-0", "fit-1"), ("fit-2", "fit-3"), ("tune-0", "tune-1")],
        "source_labels": np.asarray(["synthetic-source"] * 3),
    }
    qualities = np.asarray([
        [[1.0, 0.2, 0.1, 32.0, 32.0], [4.0, 0.6, 0.3, 48.0, 40.0]],
        [[2.0, 0.4, 0.2, 40.0, 36.0], [3.0, 0.5, 0.25, 44.0, 38.0]],
        [[2.0, 0.4, 0.2, 40.0, 36.0], [3.0, 0.5, 0.25, 44.0, 38.0]],
    ], dtype=np.float64)
    manifest = spatial_risk_features._source_manifest(cache, raw_plan, raw_run)
    context = {
        "cache_folder": cache, "run": raw_run, "plan": raw_plan,
        "tokens": tokens, "image_ids": ids, "pair_indices": pair_indices,
        "pair_ids": pair_ids, "m_scores": np.asarray([0.1, 0.9, 0.4]),
        "qualities": qualities, "data": data, "manifest": manifest,
    }
    monkeypatch.setattr(spatial_risk_features, "_load_bound_context",
                        lambda folder, deadline, *, deep: context)
    feature_folder = tmp_path / "features"
    report = spatial_risk_features.write_spatial_risk_features(cache, feature_folder)
    assert report["status"] == "COMPLETED"
    loaded, artifacts = training._load_features(feature_folder)
    assert loaded["arrays"]["pair_ids"].tolist() == pair_ids
    assert loaded["data"]["roles"].tolist() == roles.tolist()
    assert artifacts["features.npz"] == report["artifacts_sha256"]["features.npz"]

    comparison = tmp_path / "comparison"
    root_run = training._new_parent_run(feature_folder, loaded, artifacts)
    _write_parent(comparison, root_run)
    arm_folder = comparison / f"seed-{training.SEEDS[0]}" / "direct16"
    fit_run = training.fit_spatial_risk_child(
        feature_folder, arm_folder, "direct16", training.SEEDS[0], comparison,
    )
    assert fit_run["status"] == "COMPLETED"
    assert fit_run["fit"]["optimizer_updates"] == 2
    with np.load(arm_folder / "predictions.npz", allow_pickle=False) as saved:
        assert saved["pair_ids"].tolist() == pair_ids
        assert saved["roles"].tolist() == roles.tolist()


def test_fixed_arm_parameter_counts_and_common_initialization():
    torch.manual_seed(20261030)
    arms = spatial_risk.make_spatial_risk_arms()
    assert training._parameter_counts(arms) == training._EXPECTED_PARAMETER_COUNTS
    assert training._initialization_audit(arms)["common_initialization_parity"] is True


def _schedule_tree(tmp_path, monkeypatch, process):
    bundle = _bundle()
    feature_folder = tmp_path / "features"
    artifacts = _mock_feature_loader(monkeypatch, feature_folder, bundle)
    bundle["run"]["cache_folder"] = str(tmp_path / "cache")
    bundle["plan"]["prepared_plan_folder"] = str(tmp_path / "plan")
    for name, path in (
        ("score_folder", tmp_path / "scores"), ("target_folder", tmp_path / "targets"),
        ("image_root", tmp_path / "images"), ("model_cache", tmp_path / "model"),
    ):
        bundle["plan"]["source"][name] = str(path)
    for path in (tmp_path / "cache", tmp_path / "plan", tmp_path / "scores",
                 tmp_path / "targets", tmp_path / "images", tmp_path / "model"):
        path.mkdir()
    monkeypatch.setattr(training, "_runtime", lambda configure=False: {"torch_intraop_threads": 1})
    monkeypatch.setattr(training, "_code_bindings", lambda root=None: {"synthetic.py": "sha"})
    monkeypatch.setattr(training.risk_preparation, "_git_commit", lambda root: "synthetic-git")
    monkeypatch.setattr(training.subprocess, "run", process)
    return feature_folder, artifacts, bundle


def _fake_successful_child(command, **kwargs):
    folder = Path(command[command.index("--output") + 1])
    folder.mkdir(parents=True)
    (folder / "checkpoint.safetensors").write_bytes(b"synthetic checkpoint")
    (folder / "predictions.npz").write_bytes(b"synthetic predictions")
    hashes = {name: training.sha256_file(folder / name)
              for name in ("checkpoint.safetensors", "predictions.npz")}
    (folder / "run.json").write_text(json.dumps({"status": "COMPLETED", "artifacts_sha256": hashes}))
    return subprocess.CompletedProcess(command, 0, "fit done\n", "")


def test_twelve_fit_children_run_in_frozen_order_with_300_second_ceiling(tmp_path, monkeypatch):
    calls = []

    def successful_child(command, **kwargs):
        calls.append((command, kwargs))
        return _fake_successful_child(command, **kwargs)

    feature_folder, _, _ = _schedule_tree(tmp_path, monkeypatch, successful_child)
    run = training.run_spatial_risk_fits(feature_folder, tmp_path / "comparison", tmp_path / "script.py")
    expected = [(seed, arm) for seed in training.SEEDS for arm in training.ARM_ORDER]
    assert run["status"] == "COMPLETED"
    assert [(item["seed"], item["arm"]) for item in run["fit_results"]] == expected
    assert all(item["status"] == "COMPLETED" for item in run["fit_results"])
    assert len(calls) == 12
    assert [(
        int(call[0][call[0].index("--seed") + 1]),
        call[0][call[0].index("--arm") + 1],
    ) for call in calls] == expected
    assert all(call[1]["timeout"] == 300 for call in calls)


def test_failed_fit_stops_without_retry_or_later_children(tmp_path, monkeypatch):
    calls = []

    def fail_third(command, **kwargs):
        calls.append(command)
        if len(calls) < 3:
            return _fake_successful_child(command, **kwargs)
        return subprocess.CompletedProcess(command, 2, "", "fit failed")

    feature_folder, _, _ = _schedule_tree(tmp_path, monkeypatch, fail_third)
    run = training.run_spatial_risk_fits(feature_folder, tmp_path / "comparison", tmp_path / "script.py")
    assert len(calls) == 3
    assert run["status"] == "FAILED"
    assert len(run["fit_results"]) == 3
    assert run["fit_results"][-1]["status"] == "FAILED"
    saved = json.loads((tmp_path / "comparison/run.json").read_text())
    assert saved["failure_stage"] == f"fit:{training.SEEDS[0]}:global_mass16"


def test_fit_timeout_is_recorded_as_incomplete_and_stops(tmp_path, monkeypatch):
    calls = []

    def timeout_first(command, **kwargs):
        calls.append(command)
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({"status": "RUNNING"}))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    feature_folder, _, _ = _schedule_tree(tmp_path, monkeypatch, timeout_first)
    run = training.run_spatial_risk_fits(feature_folder, tmp_path / "comparison", tmp_path / "script.py")
    assert len(calls) == 1
    assert run["status"] == "INCOMPLETE"
    child = json.loads((Path(run["fit_results"][0]["folder"]) / "run.json").read_text())
    assert child["status"] == "INCOMPLETE"
    assert child["error"]["type"] == "TimeoutError"


def test_child_recorded_deadline_is_not_reclassified_as_failed(tmp_path, monkeypatch):
    calls = []

    def deadline_child(command, **kwargs):
        calls.append(command)
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({
            "status": "INCOMPLETE",
            "error": {"type": "TimeoutError", "message": "deadline during fit"},
        }))
        return subprocess.CompletedProcess(command, 1, "", "fit deadline")

    feature_folder, _, _ = _schedule_tree(tmp_path, monkeypatch, deadline_child)
    run = training.run_spatial_risk_fits(feature_folder, tmp_path / "comparison", tmp_path / "script.py")
    assert len(calls) == 1
    assert run["status"] == "INCOMPLETE"
    child = run["fit_results"][0]
    assert child["status"] == "INCOMPLETE"
    assert child["error"] == {"type": "TimeoutError", "message": "deadline during fit"}


def test_comparison_output_cannot_be_created_inside_feature_cache_tree(tmp_path, monkeypatch):
    feature_folder = tmp_path / "features"
    bundle = _bundle()
    artifacts = _mock_feature_loader(monkeypatch, feature_folder, bundle)
    cache = tmp_path / "cache"
    plan = tmp_path / "plan"
    for path in (cache, plan):
        path.mkdir()
    bundle["run"]["cache_folder"] = str(cache)
    bundle["plan"]["prepared_plan_folder"] = str(plan)
    bundle["plan"]["source"] = {
        key: str(tmp_path / key) for key in ("score_folder", "target_folder", "image_root", "model_cache")
    }
    monkeypatch.setattr(training, "_runtime", lambda configure=False: {"torch_intraop_threads": 1})
    for output in (cache / "comparison", feature_folder / "comparison"):
        with pytest.raises(ValueError, match="protected input"):
            training.run_spatial_risk_fits(feature_folder, output, tmp_path / "script.py")
        assert not output.exists()


def test_whole_tie_risk_coverage_and_unsupported_proposal_are_analytical():
    metrics = risk.risk_metrics(
        np.zeros(4), np.asarray([1, 0, 1, 0]), np.asarray([0, 0, 1, 1]),
        np.asarray([1.0, 3.0, 2.0, 2.0]),
    )
    for coverage in training._COVERAGES:
        assert risk.risk_at_coverage(metrics["0"]["curve"], coverage) == pytest.approx(0.25)
        assert risk.risk_at_coverage(metrics["1"]["curve"], coverage) == pytest.approx(0.5)
    compact = training._compact_metric(np.asarray([0.0]), np.asarray([0]),
                                       np.asarray([0]), np.asarray([1.0]))
    assert compact["1"]["status"] == "UNSUPPORTED"
    assert compact["1"]["risk_at_coverage"] == {str(value): None for value in training._COVERAGES}


def _comparison_metrics():
    values = {}
    for seed in training.SEEDS:
        values[str(seed)] = {}
        for arm in training.ARM_ORDER:
            values[str(seed)][arm] = {
                proposal: {
                    "status": "SUPPORTED", "bce": 0.5, "brier": 0.2,
                    "risk_at_coverage": {"0.25": 0.3, "0.5": 0.3, "0.75": 0.3},
                }
                for proposal in ("0", "1")
            }
        values[str(seed)]["crossing16"]["0"]["risk_at_coverage"]["0.25"] = 0.2
        values[str(seed)]["crossing16"]["1"]["risk_at_coverage"]["0.5"] = 0.2
    return values


def test_descriptive_dispositions_cover_positive_mixed_and_optimization_inconclusive():
    metrics = _comparison_metrics()
    reduced = [{"fit_objective_reduced": True} for _ in range(12)]
    assert training._descriptive_lead(metrics, reduced) == "DESCRIPTIVE_SPATIAL_ADVANTAGE"
    metrics[str(training.SEEDS[1])]["crossing16"]["0"]["bce"] = 0.9
    assert training._descriptive_lead(metrics, reduced) == "MIXED_OR_NO_DESCRIPTIVE_LEAD"
    reduced[-1]["fit_objective_reduced"] = False
    assert training._descriptive_lead(metrics, reduced) == "OPTIMIZATION_INCONCLUSIVE"


def _write_report_fixture(tmp_path, monkeypatch, *, logits=None):
    bundle = _bundle()
    feature_folder = tmp_path / "features"
    artifacts = _mock_feature_loader(monkeypatch, feature_folder, bundle)
    bindings = {"synthetic.py": "synthetic-sha256"}
    runtime = {"python": "synthetic"}
    monkeypatch.setattr(training, "_code_bindings", lambda root=None: bindings)
    monkeypatch.setattr(training, "_runtime_versions", lambda: runtime)
    monkeypatch.setattr(training, "_load_features", lambda path: (bundle, artifacts))
    comparison = tmp_path / "comparison"
    run_id = "report-synthetic-parent"
    root_run = _parent_run(feature_folder, bundle, artifacts, run_id=run_id)
    root_run.update(
        status="COMPLETED", fit_order=training._expected_fit_order(),
        fit_child_max_seconds=300, report_max_seconds=60,
        prior_global_diagnostic_reference={"status": "NOT_APPLICABLE_SYNTHETIC_FIXTURE"},
        implementation_bindings=bindings,
        current_implementation_sha256=training._canonical_hash(bindings),
        runtime_versions=runtime,
    )
    fit_results = []
    for identity in training._expected_fit_order():
        folder = comparison / f"seed-{identity['seed']}" / identity["arm"]
        folder.mkdir(parents=True)
        checkpoint = folder / "checkpoint.safetensors"
        checkpoint.write_bytes(f"synthetic-{identity['seed']}-{identity['arm']}".encode())
        prediction = folder / "predictions.npz"
        model_logits = np.asarray(logits if logits is not None else [0.0] * len(bundle["data"]["roles"]), dtype=np.float64)
        np.savez_compressed(
            prediction,
            pair_ids=np.asarray(bundle["data"]["pair_ids"], dtype="U"),
            proposals=np.asarray(bundle["data"]["proposals"], dtype=np.int64),
            roles=np.asarray(bundle["data"]["roles"], dtype="U"),
            logits=model_logits,
        )
        hashes = {name: training.sha256_file(folder / name)
                  for name in ("checkpoint.safetensors", "predictions.npz")}
        child = {
            "schema_version": training.FIT_SCHEMA,
            "pipeline_version": training.PIPELINE_VERSION,
            "stage": "fit", "status": "COMPLETED",
            "parent_run_id": run_id, "arm": identity["arm"], "seed": identity["seed"],
            "git_commit": root_run["git_commit"],
            "config_sha256": root_run["config_sha256"],
            "config": root_run["config"],
            "feature_binding": root_run["feature_binding"],
            "implementation_bindings": bindings,
            "runtime_versions": runtime,
            "parameter_counts": training._EXPECTED_PARAMETER_COUNTS,
            "parameter_count": training._EXPECTED_PARAMETER_COUNTS[identity["arm"]],
            "initialization": {"common_initialization_parity": True},
            "checkpoint_round_trip_prediction_parity": True,
            "fit": {
                "initial_regularized_fit_objective": 1.0,
                "final_regularized_fit_objective": 0.9,
                "fit_objective_reduced": True,
                "final_gradient_inf_norm": 0.01,
                "optimizer_updates": 100,
            },
            "artifacts_sha256": hashes,
        }
        (folder / "run.json").write_text(json.dumps(child), encoding="utf-8")
        result_hashes = {name: training.sha256_file(folder / name)
                         for name in ("run.json", "checkpoint.safetensors", "predictions.npz")}
        fit_results.append({
            **identity, "status": "COMPLETED", "folder": str(folder),
            "process_wall_seconds": 10.0, "artifacts_sha256": result_hashes,
        })
    root_run["fit_results"] = fit_results
    comparison.mkdir(exist_ok=True)
    (comparison / "run.json").write_text(json.dumps(root_run), encoding="utf-8")
    return comparison, bundle, root_run


def test_public_report_replays_saved_predictions_with_source_and_group_summaries(tmp_path, monkeypatch):
    comparison, bundle, root_run = _write_report_fixture(tmp_path, monkeypatch)
    bundle["data"]["source_labels"][4:] = np.asarray(
        ["source-a", "source-a", "source-b", "source-c"], dtype="U8",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("public report replay must not load or execute a model")

    monkeypatch.setattr(training, "load_file", forbidden)
    monkeypatch.setattr(training, "_predict", forbidden)
    report = training.spatial_risk_comparison_report(comparison)
    assert report["status"] == "COMPLETED"
    assert report["generated_at"] == root_run["generated_at"]
    assert "elapsed_seconds" not in report
    assert report["tune_pair_count"] == 4
    assert report["synthetic_fixture"] is True
    assert report["prior_global_diagnostic_reference"]["status"] == "NOT_APPLICABLE_SYNTHETIC_FIXTURE"
    assert len(report["paired_differences_crossing16_minus_comparator"]) == 3
    assert len(report["leave_one_tune_group_out"]) == 4
    assert all(item["removed_pair_count"] == 2
               for item in report["leave_one_tune_group_out"].values())
    assert report["source_specific_support"]["source-a"]["0"]["pair_count"] == 1
    assert report["source_specific_support"]["source-b"]["1"]["status"] == "UNSUPPORTED"
    source_metrics = report["source_specific_metrics_by_seed_and_arm"]
    assert set(source_metrics) == {"source-a", "source-b", "source-c"}
    assert all(set(source_metrics[source]) == {str(seed) for seed in training.SEEDS}
               for source in source_metrics)
    assert all(set(source_metrics[source][str(seed)]) == set(training.ARM_ORDER)
               for source in source_metrics for seed in training.SEEDS)
    source_b_cell = source_metrics["source-b"][str(training.SEEDS[0])]["crossing16"]
    assert source_b_cell["0"]["bce"] == pytest.approx(np.log(2.0))
    assert source_b_cell["1"]["status"] == "UNSUPPORTED"
    assert source_b_cell["1"]["risk_at_coverage"] == {str(value): None for value in training._COVERAGES}
    report_path = comparison / "report.json"
    first_bytes = report_path.read_bytes()
    saved = json.loads(first_bytes)
    assert saved["comparison_run_sha256"] == training.sha256_file(comparison / "run.json")
    replay = training.spatial_risk_comparison_report(comparison)
    assert replay == report
    assert report_path.read_bytes() == first_bytes


@pytest.mark.parametrize("field", ("metric", "timestamp"))
def test_public_report_replay_refuses_and_preserves_tampered_report(tmp_path, monkeypatch, field):
    comparison, _, _ = _write_report_fixture(tmp_path, monkeypatch)
    training.spatial_risk_comparison_report(comparison)
    report_path = comparison / "report.json"
    report = json.loads(report_path.read_text())
    if field == "metric":
        report["tune_metrics_by_seed_and_arm"][str(training.SEEDS[0])]["crossing16"]["0"]["bce"] += 0.01
    else:
        report["generated_at"] = "2026-11-01T00:00:00Z"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    tampered_bytes = report_path.read_bytes()

    with pytest.raises(ValueError, match="report differs from replayed predictions"):
        training.spatial_risk_comparison_report(comparison)
    assert report_path.read_bytes() == tampered_bytes


def test_public_report_rejects_checkpoint_prediction_schema_order_and_code_drift(tmp_path, monkeypatch):
    comparison, _, root_run = _write_report_fixture(tmp_path, monkeypatch)
    first = Path(root_run["fit_results"][0]["folder"])
    (first / "checkpoint.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash changed"):
        training.spatial_risk_comparison_report(comparison)

    comparison, _, root_run = _write_report_fixture(tmp_path / "order", monkeypatch)
    root_run["fit_results"].reverse()
    (comparison / "run.json").write_text(json.dumps(root_run), encoding="utf-8")
    with pytest.raises(ValueError, match="fit order"):
        training.spatial_risk_comparison_report(comparison)

    comparison, _, _ = _write_report_fixture(tmp_path / "code", monkeypatch)
    monkeypatch.setattr(training, "_code_bindings", lambda root=None: {"synthetic.py": "changed"})
    with pytest.raises(ValueError, match="implementation changed"):
        training.spatial_risk_comparison_report(comparison)


def test_public_report_rejects_prediction_and_schema_tamper(tmp_path, monkeypatch):
    comparison, _, root_run = _write_report_fixture(tmp_path, monkeypatch)
    prediction = Path(root_run["fit_results"][0]["folder"]) / "predictions.npz"
    prediction.write_bytes(b"tampered predictions")
    with pytest.raises(ValueError, match="hash changed"):
        training.spatial_risk_comparison_report(comparison)

    comparison, _, root_run = _write_report_fixture(tmp_path / "schema", monkeypatch)
    root_run["schema_version"] = "wrong"
    (comparison / "run.json").write_text(json.dumps(root_run), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        training.spatial_risk_comparison_report(comparison)


def test_public_report_rejects_feature_source_manifest_drift(tmp_path, monkeypatch):
    comparison, bundle, _ = _write_report_fixture(tmp_path, monkeypatch)
    bundle["run"]["input_manifest"] = {"fixture": "changed"}
    with pytest.raises(ValueError, match="feature producer or inputs changed"):
        training.spatial_risk_comparison_report(comparison)


def test_fit_cli_uses_one_7200_second_feature_worker(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    output = tmp_path / "features"
    calls = []

    def timed_out(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(cli.subprocess, "run", timed_out)
    assert cli.main(["features", "--cache", str(cache), "--output", str(output)]) == 124
    assert len(calls) == 1
    assert calls[0][1]["timeout"] == 7200
    assert "--worker" in calls[0][0]


def test_run_cli_orders_features_fit_report_and_stops_on_first_failure(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    calls = []

    def run_stage(script, args, seconds, **kwargs):
        calls.append((args[0], seconds))
        return 1 if len(calls) == 1 else 0

    monkeypatch.setattr(cli, "_command", run_stage)
    result = cli.main([
        "run", "--cache", str(cache), "--features-output", str(tmp_path / "features"),
        "--output", str(tmp_path / "comparison"),
    ])
    assert result == 1
    assert calls == [("features", 7200)]


def test_run_cli_uses_normal_stage_watchdogs_in_features_fit_report_order(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    events = []

    def run_stage(script, args, seconds, *, output=None, stage=None, **kwargs):
        events.append((stage, seconds))
        if stage == "features":
            output.mkdir()
        return 0

    def fit_stage(features, output, script):
        events.append(("fit", "twelve children"))
        output.mkdir()
        return {"status": "COMPLETED", "fit_order": [], "fit_results": []}

    monkeypatch.setattr(cli, "_command", run_stage)
    monkeypatch.setattr(training, "run_spatial_risk_fits", fit_stage)
    result = cli.main([
        "run", "--cache", str(cache), "--features-output", str(tmp_path / "features"),
        "--output", str(tmp_path / "comparison"),
    ])
    assert result == 0
    assert events == [("features", 7200), ("fit", "twelve children"), ("report", 60)]


def test_report_cli_uses_one_60_second_model_free_worker(tmp_path, monkeypatch):
    run_folder = tmp_path / "comparison"
    run_folder.mkdir()
    calls = []

    def completed(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "report done\n", "")

    monkeypatch.setattr(cli.subprocess, "run", completed)
    assert cli.main(["report", "--run", str(run_folder)]) == 0
    assert len(calls) == 1
    assert calls[0][1]["timeout"] == 60
    assert "--report-worker" in calls[0][0]


def test_empty_and_unsupported_influence_cells_remain_unavailable():
    compact = training._compact_metric(
        np.asarray([], dtype=np.float64), np.asarray([], dtype=np.int64),
        np.asarray([], dtype=np.int64), np.asarray([], dtype=np.float64),
    )
    assert all(compact[proposal]["status"] == "UNSUPPORTED" for proposal in ("0", "1"))
    source = training._source_support(
        np.asarray(["a", "a"]), np.asarray([1, 0]), np.asarray([0, 0]),
        np.asarray([2.0, 1.0]), np.asarray([0, 1]),
    )
    assert source["a"]["1"]["status"] == "UNSUPPORTED"
    assert source["a"]["1"]["pair_count"] == 0


def test_prior_global_reference_is_pinned_to_exact_sources_cohort_and_report_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "_root", lambda: tmp_path)
    run_folder = tmp_path / "outputs/m2/risk_training/run"
    run_folder.mkdir(parents=True)
    counts = {key: value for key, value in {
        "image_count": 4, "pair_count": 3, "fit_pair_count": 2,
        "tune_pair_count": 1, "group_count": 4,
    }.items()}
    run = {
        "schema_version": "pferi.risk_training_run.1", "stage": "run", "status": "COMPLETED",
        "source_score_run_sha256": "scores-sha", "source_target_run_sha256": "targets-sha",
    }
    report = {
        "schema_version": "pferi.risk_training_report.1", "counts": counts,
        "comparative_disposition": "MIXED_OR_INCONCLUSIVE_GLOBAL_CONDITION",
    }
    (run_folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (run_folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    features = {
        "run": {"producer_kind": "PINNED_DINOV2_USER_LOCAL"},
        "plan": {
            "source": {"score_run_sha256": "scores-sha", "target_run_sha256": "targets-sha"},
            "cohort": {"counts": counts},
        },
    }
    pinned = training._prior_global_reference(features)
    assert pinned["status"] == "MATCHED"
    assert pinned["reference_models"] == ["score_logistic", "fit_constant", "global_logistic", "global_shallow"]
    (run_folder / "report.json").write_text(json.dumps({**report, "comparative_disposition": "changed"}),
                                             encoding="utf-8")
    with pytest.raises(ValueError, match="hashes changed"):
        training._prior_global_reference(features, pinned)
