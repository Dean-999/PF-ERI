import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors import safe_open

from pferi import correspondence_training as training
from pferi import correspondence_archive as archive
from pferi.correspondence_learning import build_adapter
from pferi.data import correspondence_training as preparation
from pferi.data.core import sha256_file
from pferi.data.saved_point_comparison import digest

SCRIPT = Path(__file__).parents[1] / "scripts/train_correspondence.py"
SPEC = importlib.util.spec_from_file_location("train_correspondence", SCRIPT)
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


@pytest.fixture(autouse=True)
def numerical_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_reference_builder_preserves_both_frozen_cohorts_and_rejects_role_drift(monkeypatch, tmp_path):
    from fractions import Fraction
    context = {"plan": {"images": {}, "group_roles": {}}, "targets": [], "provider": {},
               "crops": {}, "cache_images": {}}
    points = {"nose": (Fraction(2), Fraction(2)), "throat": (Fraction(4), Fraction(6)),
              "withers": (Fraction(7), Fraction(4)), "tailbase": (Fraction(8), Fraction(8))}
    baselines = {"FIT": [], "TUNE": []}
    for role, counts in (("FIT", (170, 64)), ("TUNE", (28, 18))):
        for source, count in zip(("foe_carpaths", "snpa"), counts):
            ids = [f"{role}_{source}_{end}" for end in (0, 1)]
            for image in ids:
                group = f"group_{image}"
                context["plan"]["images"][image] = {
                    "image_id": image, "role": role, "source": source, "group_id": group,
                    "source_path": image}
                context["plan"]["group_roles"][group] = role
                context["provider"][image] = {}
                context["crops"][image] = context["cache_images"][image] = {}
            for index in range(count):
                pair_id = f"{role}_{source}_{index}"
                context["targets"].append({"pair_id": pair_id, "image_a": ids[0], "image_b": ids[1], "role": role})
                for direction, ends in (("A_TO_B", ids), ("B_TO_A", ids[::-1])):
                    for name, token, cell in (("withers", 135, 9), ("tailbase", 264, 18)):
                        baselines[role].append({"pair_id": pair_id, "direction": direction, "landmark": name,
                                                "image_ids": ends, "source_token": token, "reference_cell": cell,
                                                "fine_token": token, "target_token": token})
    files = {}
    for role, rows in baselines.items():
        path = tmp_path / f"{role}.json"
        path.write_text(json.dumps({"rows": rows}))
        files[role] = (str(path), sha256_file(path))
    monkeypatch.setattr(preparation, "BASELINES", files)
    monkeypatch.setattr(preparation, "_native_points", lambda *args: (points, [32, 32]))

    pairs = preparation.references(context, {})

    assert len(pairs) == 280
    assert sum(p["role"] == "FIT" for p in pairs) == 234
    assert sum(p["role"] == "TUNE" for p in pairs) == 46
    assert pairs[0]["tokens"]["nose"] == [66, 66]
    assert pairs[0]["baseline_tokens"]["A_TO_B"] == {"withers": 135, "tailbase": 264}
    context["plan"]["images"][pairs[0]["image_ids"][0]]["role"] = "TUNE"
    with pytest.raises(ValueError, match="source or role"):
        preparation.references(context, {})


def test_fit_reads_only_declared_training_names_and_refuses_tune():
    class TrainingTargets(dict):
        def __getitem__(self, name):
            if name not in ("nose", "throat"):
                pytest.fail("held-out landmark entered fitting")
            return super().__getitem__(name)
    torch.manual_seed(7)
    features = {"a": torch.randn((8, 4), dtype=torch.float64), "b": torch.randn((8, 4), dtype=torch.float64)}
    pair = {"role": "FIT", "image_ids": ["a", "b"],
            "tokens": TrainingTargets(nose=[0, 3], throat=[1, 4])}
    config = {**preparation.CONFIG, "epochs": 2, "temperature": 0.7}
    model = build_adapter("linear", feature_dim=4, bottleneck_dim=2).double()

    result = training.fit_engine(model, features, [pair], config, 7)

    assert result["updates"] == 2
    assert len(result["curves"]) == 3
    assert result["train_names"] == ["nose", "throat"]
    assert result["curves"][-1]["fit_cross_entropy"] < result["curves"][0]["fit_cross_entropy"]
    with pytest.raises(ValueError, match="FIT-only"):
        training.fit_engine(model, features, [{**pair, "role": "TUNE"}], config, 7)


def synthetic_plan(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    ids, grids, pairs = [], [], []
    for role in ("FIT", "TUNE"):
        base = rng.normal(size=(1024, 384)).astype(np.float32)
        image_ids = [f"{role}_a", f"{role}_b"]
        ids.extend(image_ids)
        grids.extend([base, np.roll(base, 10, axis=0)])
        tokens = {name: [i, i+10] for i, name in enumerate(preparation.LANDMARKS)}
        xy = {name: [[(t % 32 + 0.5)/32, (t//32 + 0.5)/32] for t in values]
              for name, values in tokens.items()}
        cells = {name: [(t//32//4)*8+(t%32//4) for t in values] for name, values in tokens.items()}
        pairs.append({"pair_id": role, "role": role, "source": "foe_carpaths", "image_ids": image_ids,
                      "groups": [f"{role}_group_a", f"{role}_group_b"], "tokens": tokens,
                      "reference_xy": xy, "reference_cells": cells, "native_sizes": [[320, 320], [320, 320]],
                      "baseline_tokens": {"A_TO_B": {n: tokens[n][1] for n in preparation.CONFIG["check_names"]},
                                          "B_TO_A": {n: tokens[n][0] for n in preparation.CONFIG["check_names"]}}})
    cache = tmp_path / "cache/tokens.npz"
    cache.parent.mkdir()
    np.savez(cache, image_ids=np.asarray(ids), patch_features=np.stack(grids))
    config = {**copy.deepcopy(preparation.CONFIG), "epochs": 2, "seeds": [7]}
    monkeypatch.setattr(preparation, "CONFIG", config)
    from pferi import risk_training
    monkeypatch.setattr(risk_training, "_numerical_runtime", lambda **kwargs: {"synthetic": True})
    manifest = {str(cache): sha256_file(cache)}
    plan = {"schema_version": "pferi.correspondence_learning_plan.1", "pipeline_version": "correspondence_learning_1",
            "status": "PREPARED", "config": config, "config_sha256": digest(config), "git_commit": "fixture",
            "input_manifest": manifest, "input_manifest_sha256": digest(manifest),
            "implementation_sha256": preparation.code_bindings(), "pairs": pairs, "references_sha256": digest(pairs),
            "raw_cache": str(cache), "raw_image_ids": ids, "pair_counts": {"FIT": 1, "TUNE": 1},
            "endpoint_groups": {"FIT": ["FIT_group_a", "FIT_group_b"], "TUNE": ["TUNE_group_a", "TUNE_group_b"]},
            "conflicting_train_query_count": {"FIT": 0, "TUNE": 0},
            "producer_kind": "SYNTHETIC_FIXTURE", "synthetic_fixture": True,
            "model_calls": 0, "feature_extraction_calls": 0, "fit_calls": 0, "assessor_calls": 0}
    path = tmp_path / "plan.json"
    preparation.write_json(path, plan)
    monkeypatch.setattr(preparation, "prepare_payload", lambda: plan)
    return path, plan


def test_complete_synthetic_training_checkpoint_inference_and_report_replay(tmp_path, monkeypatch):
    plan_path, plan = synthetic_plan(tmp_path, monkeypatch)
    output = tmp_path / "run"

    def child(command, *, check, timeout):
        assert check and timeout == 600
        options = dict(zip(command[3::2], command[4::2]))
        training.fit(Path(options["--plan"]), Path(options["--output"]), options["--arm"],
                     int(options["--seed"]), options["--plan-sha"])
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(cli.subprocess, "run", child)

    result = cli.run(plan_path, output)

    assert result["synthetic_fixture"] is True
    assert result["fit_completed_count"] == 2
    assert result["status"] == "INCONCLUSIVE"  # SNPA is deliberately absent in this software fixture.
    assert training.report(plan_path, output) == result
    for arm in plan["config"]["arms"]:
        sub = output / f"{arm}_7"
        fit = json.loads((sub / "fit.json").read_text())
        assert fit["checkpoint_replay"] == "EXACT"
        assert fit["updates"] == 2
        loaded = training.load_adapter(sub / "model.safetensors", fit["checkpoint_metadata"])
        assert not loaded.training
        with pytest.raises(ValueError, match="metadata"):
            training.load_adapter(sub / "model.safetensors", {**fit["checkpoint_metadata"], "seed": 8})
    with pytest.raises(FileExistsError, match="overwrite"):
        cli.run(plan_path, output)
    checkpoint = output / "linear_7/model.safetensors"
    checkpoint.write_bytes(checkpoint.read_bytes()[:-1])
    with pytest.raises(ValueError, match="artifact differs"):
        training.report(plan_path, output)


def test_parent_timeout_is_incomplete_and_stops_the_sequence(tmp_path, monkeypatch):
    plan_path, _ = synthetic_plan(tmp_path, monkeypatch)
    calls = []
    def timeout(command, **kwargs):
        calls.append(command)
        child_folder = Path(command[command.index("--output") + 1])
        child_folder.mkdir()
        preparation.write_json(child_folder / "progress.json", {
            "epoch": 1, "updates": 1, "fit_cross_entropy": 0.5})
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])
    monkeypatch.setattr(cli.subprocess, "run", timeout)
    output = tmp_path / "run"

    with pytest.raises(subprocess.TimeoutExpired):
        cli.run(plan_path, output)

    receipt = json.loads((output / "run.json").read_text())
    assert receipt["status"] == "INCOMPLETE"
    assert receipt["fit_completed_count"] == 0
    assert receipt["error"]["type"] == "TimeoutExpired"
    assert receipt["last_fit_progress"] == {"epoch": 1, "updates": 1, "fit_cross_entropy": 0.5}
    assert receipt["update_observation"] == "LAST_DURABLE_EPOCH_LOWER_BOUND"
    assert len(calls) == 1
    assert not (output / "report.json").exists()


def test_plan_mutation_and_changed_raw_baseline_are_visible(tmp_path, monkeypatch):
    path, plan = synthetic_plan(tmp_path, monkeypatch)
    features = training.load_tokens(plan)
    changed = copy.deepcopy(plan["pairs"])
    changed[0]["baseline_tokens"]["A_TO_B"]["withers"] = 999
    with pytest.raises(ValueError, match="raw baseline"):
        training.evaluate(None, features, changed)
    damaged = copy.deepcopy(plan)
    damaged["pairs"][0]["tokens"]["nose"][1] = 13
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="references or code"):
        preparation.validate_plan(path)


@pytest.mark.parametrize("field, value", [
    ("producer_kind", "PINNED_DINOV2_USER_LOCAL"), ("synthetic_fixture", False),
    ("pipeline_version", "wrong"), ("git_commit", "invented"),
    ("model_calls", 1), ("feature_extraction_calls", 1), ("fit_calls", 1), ("assessor_calls", 1),
])
def test_reconstruction_rejects_changed_provenance_before_training(tmp_path, monkeypatch, field, value):
    path, plan = synthetic_plan(tmp_path, monkeypatch)
    damaged = {**plan, field: value}
    path.write_text(json.dumps(damaged))

    with pytest.raises(ValueError, match=f"reconstructed {field}"):
        preparation.validate_plan(path, reconstruct=True)


def test_immutable_writer_and_protected_output_do_not_replace_sources(tmp_path):
    path = tmp_path / "input.json"
    preparation.write_json(path, {"original": True})
    with pytest.raises(FileExistsError):
        preparation.write_json(path, {"original": False})
    assert json.loads(path.read_text()) == {"original": True}
    cache = tmp_path / "cache/tokens.npz"
    cache.parent.mkdir()
    with pytest.raises(ValueError, match="protected"):
        cli.fresh_output(cache.parent / "run", tmp_path / "plan.json",
                         {"raw_cache": str(cache), "input_manifest": {str(path): "sha"}})


def test_private_fit_reentry_does_not_add_failure_to_a_frozen_folder(tmp_path, monkeypatch):
    output = tmp_path / "fit"
    output.mkdir()
    marker = output / "model.safetensors"
    marker.write_bytes(b"frozen")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "_fit", "--output", str(output)])
    monkeypatch.setattr(training, "fit", lambda *args: pytest.fail("frozen fit was entered"))

    with pytest.raises(FileExistsError, match="overwrite"):
        cli.main()

    assert list(output.iterdir()) == [marker]
    assert marker.read_bytes() == b"frozen"


def test_gate_checks_all_strata_groups_and_both_controls():
    predictions = {arm: [] for arm in ("raw", "linear", "bottleneck")}
    for source in ("foe_carpaths", "snpa"):
        for direction in preparation.DIRECTIONS:
            for groups in (["a", "b"], ["a", "c"], ["b", "c"]):
                for arm in predictions:
                    predictions[arm].append({"role": "TUNE", "source": source, "direction": direction,
                                             "landmark": "withers", "groups": groups, "reference_cell": 0,
                                             "parent_cell": 0 if arm == "bottleneck" else 1,
                                             "normalized_native_error": 0.1 if arm == "bottleneck" else 0.2})
    assert training.summarize(predictions, preparation.CONFIG)["status"] == "ADVANCE_DEVELOPMENT_CANDIDATE"
    for arm in predictions:
        predictions[arm][2]["parent_cell"] = 1 if arm == "bottleneck" else 0
    assert training.summarize(predictions, preparation.CONFIG)["status"] == "NO_CONSISTENT_DEVELOPMENT_GAIN"


def preservation_plan(tmp_path, monkeypatch, *, coefficients=(0, 1)):
    config = copy.deepcopy(preparation.PRESERVATION_CONFIG)
    config.update(feature_dim=384, bottleneck_dim=2, epochs=1, seeds=[7], selection_seed=19,
                  coefficients=list(coefficients),
                  parameter_counts={"linear": 384 * 384 + 384, "bottleneck": 2 * 384 + 2 + 384 * 2 + 384})
    pairs = []

    def add_pair(pair_id, role, source, groups):
        image_ids = [f"{pair_id}_a", f"{pair_id}_b"]
        tokens = {name: [index, index + 8] for index, name in enumerate(preparation.LANDMARKS)}
        xy = {name: [[(token % 32 + 0.5) / 32, (token // 32 + 0.5) / 32] for token in values]
              for name, values in tokens.items()}
        cells = {name: [(token // 32 // 4) * 8 + (token % 32 // 4) for token in values]
                 for name, values in tokens.items()}
        pairs.append({"pair_id": pair_id, "role": role, "source": source, "image_ids": image_ids,
                      "groups": groups, "tokens": tokens, "reference_xy": xy,
                      "reference_cells": cells, "native_sizes": [[320, 320], [320, 320]],
                      "baseline_tokens": {direction: {name: None for name in config["check_names"]}
                                          for direction in preparation.DIRECTIONS}})

    supported_sources = ("foe_carpaths", "snpa")
    for source in supported_sources:
        for index in range(3):
            add_pair(f"FIT_{source}_same_{index}", "FIT", source,
                     [f"{source}_group_{index}", f"{source}_group_{index}"])
        for left, right in ((0, 1), (0, 2), (1, 2)):
            add_pair(f"FIT_{source}_mixed_{left}_{right}", "FIT", source,
                     [f"{source}_group_{left}", f"{source}_group_{right}"])
    for source in ("foe_bohemia", *supported_sources):
        for left, right in ((0, 1), (1, 2), (2, 0)):
            add_pair(f"TUNE_{source}_{left}_{right}", "TUNE", source,
                     [f"{source}_tune_{left}", f"{source}_tune_{right}"])

    folds = preparation.build_selection_folds(pairs)
    cache = tmp_path / "cache/tokens.npz"
    cache.parent.mkdir()
    frozen = tmp_path / "frozen"
    plan = {
        "schema_version": "pferi.correspondence_preservation_plan.1",
        "pipeline_version": "correspondence_preservation_1", "status": "PREPARED",
        "config": config, "config_sha256": digest(config), "git_commit": "synthetic",
        "input_manifest": {}, "input_manifest_sha256": digest({}),
        "implementation_sha256": {"synthetic": "binding"}, "pairs": pairs,
        "references_sha256": digest(pairs), "folds": folds,
        "selection_folds_sha256": digest(folds), "raw_cache": str(cache),
        "raw_image_ids": sorted({image for pair in pairs for image in pair["image_ids"]}),
        "endpoint_groups": {"FIT": [], "TUNE": []}, "conflicting_train_query_count": {"FIT": 0, "TUNE": 0},
        "pair_counts": {role: sum(pair["role"] == role for pair in pairs) for role in ("FIT", "TUNE")},
        "producer_kind": "SYNTHETIC_FIXTURE", "synthetic_fixture": True,
        "original_input_manifest_sha256": "synthetic", "original_plan_path": "synthetic-plan",
        "original_plan_sha256": "synthetic", "original_run_folder": str(frozen),
        "original_run_sha256": "synthetic", "original_report_path": "synthetic-report",
        "original_report_sha256": "synthetic", "original_run_artifacts_sha256": {},
        "implementation_archive": "synthetic-archive", "implementation_archive_sha256": "synthetic",
        "model_calls": 0, "feature_extraction_calls": 0, "fit_calls": 0, "assessor_calls": 0,
    }
    path = tmp_path / "preservation-plan.json"
    preparation.write_json(path, plan)
    monkeypatch.setattr(preparation, "validate_plan", lambda *_args, **_kwargs: plan)

    rng = np.random.default_rng(51)
    raw_a = torch.from_numpy(rng.normal(size=(1024, 384)).astype(np.float64))
    raw_b = torch.roll(raw_a, 1, dims=0)
    features = {image: raw_a if image.endswith("_a") else raw_b for image in plan["raw_image_ids"]}
    return path, plan, features


def test_synthetic_preservation_report_keeps_active_dispatch(tmp_path, monkeypatch):
    path, _plan, _features = preservation_plan(tmp_path, monkeypatch)
    expected = {"active_report": True}
    monkeypatch.setattr(training, "_report_preservation", lambda *_args: expected)
    monkeypatch.setattr(training, "replay_preservation_report",
                        lambda *_args: pytest.fail("synthetic report used the frozen archive"))

    assert training.report(path, tmp_path / "run") == expected


def test_frozen_preservation_report_wrapper_uses_archived_report(tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"schema_version": "pferi.correspondence_preservation_plan.1"}))
    expected = {"archived_report": True}
    monkeypatch.setattr(archive, "PRESERVATION_PLAN_SHA256", sha256_file(path))
    monkeypatch.setattr(training, "replay_preservation_report", lambda *_args: (expected, None))
    monkeypatch.setattr(training, "_report_preservation",
                        lambda *_args: pytest.fail("frozen report used active implementation"))

    assert training.report(path, tmp_path / "run") == expected


def test_frozen_preservation_cli_prints_archived_child_stdout(tmp_path, monkeypatch, capsys):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"schema_version": "pferi.correspondence_preservation_plan.1",
                                     "synthetic_fixture": False}))
    output = tmp_path / "run"
    completed = subprocess.CompletedProcess([], 0, stdout="archived report child\n")
    monkeypatch.setattr(archive, "PRESERVATION_PLAN_SHA256", sha256_file(plan_path))
    monkeypatch.setattr(training, "replay_preservation_report",
                        lambda plan, folder: ({"status": "NO_SELECTED_PRESERVATION"}, completed))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "report", "--condition", "preservation",
                                       "--plan", str(plan_path), "--output", str(output)])

    cli.main()

    assert capsys.readouterr().out == completed.stdout
    assert not (output / "report.json").exists()


def synthetic_preservation_fit_engine(model, _features, pairs, config, _seed, progress=None):
    coefficient = config.get("preservation_weight")
    with torch.no_grad():
        if hasattr(model, "projection"):
            model.projection.bias[0] = 0.125
        else:
            model.up.bias[0] = 0.25 if coefficient else 0.0625
    updates = config["epochs"] * len(pairs)
    curves = []
    for epoch, cross_entropy, preservation in ((0, 2.0, 0.8), (config["epochs"], 1.0, 0.5)):
        record = {"epoch": epoch, "updates": epoch * len(pairs),
                  "fit_cross_entropy": cross_entropy,
                  "fit_joint_objective": cross_entropy + (coefficient or 0) * preservation}
        if coefficient:
            record["fit_preservation_cross_entropy"] = preservation
            if epoch == 0:
                record["fit_teacher_entropy"] = 0.7
        curves.append(record)
        if progress:
            progress(record)
    checks = {"supervised_cross_entropy_decreased": True, "joint_objective_decreased": True}
    return {"status": "COMPLETED", "curves": curves, "updates": updates,
            "pair_order_sha256": "synthetic-order", "train_names": config["train_names"],
            "optimization_metric": "fit_joint_objective", "optimization_checks": checks}


def synthetic_selection_loss(model, _features, _pair, _config):
    if hasattr(model, "projection"):
        return torch.tensor(0.9 if model.projection.bias[0] != 0 else 1.0, dtype=torch.float64)
    marker = float(model.up.bias[0])
    return torch.tensor(0.5 if marker == 0.25 else 0.95 if marker == 0.0625 else 1.0,
                        dtype=torch.float64)


def synthetic_frozen_run(plan, features, folder):
    folder.mkdir()
    preparation.write_json(folder / "baseline.json", {"rows": training.evaluate(None, features, plan["pairs"])})
    for arm in plan["config"]["arms"]:
        seed = plan["config"]["seeds"][0]
        torch.manual_seed(seed)
        model = build_adapter(arm, feature_dim=384, bottleneck_dim=2).double()
        with torch.no_grad():
            if arm == "linear":
                model.projection.bias[0] = 0.125
            else:
                model.up.bias[0] = 0.0625
        metadata = {"schema_version": "pferi.correspondence_adapter.1", "arm": arm, "seed": seed,
                    "feature_dim": 384, "bottleneck_dim": 2, "plan_sha256": "synthetic-original",
                    "dtype": "float64"}
        sub = folder / f"{arm}_{seed}"
        sub.mkdir()
        training.save_adapter(model, sub / "model.safetensors", metadata)
        preparation.write_json(sub / "fit.json", {"checkpoint_metadata": metadata})
        preparation.write_json(sub / "predictions.json", {"rows": training.evaluate(model, features, plan["pairs"])})


def test_zero_preservation_weight_has_exact_loss_gradient_and_order_parity():
    torch.manual_seed(13)
    features = {name: torch.randn((8, 4), dtype=torch.float64) for name in ("a", "b")}
    pair = {"role": "FIT", "image_ids": ["a", "b"],
            "tokens": {"nose": [0, 2], "throat": [1, 3]}}
    base = {**preparation.CONFIG, "feature_dim": 4, "bottleneck_dim": 2, "epochs": 2,
            "train_names": ["nose", "throat"], "temperature": 0.7}
    plain, zero = build_adapter("linear", 4, 2).double(), build_adapter("linear", 4, 2).double()
    zero.load_state_dict(plain.state_dict())
    plain_loss = training.pair_loss(plain, features, pair, base)
    zero_config = {**base, "preservation_weight": 0}
    components = training.pair_components(zero, features, pair, zero_config)
    zero_loss = training.pair_loss(zero, features, pair, zero_config)
    assert components[1] is None and components[2] is components[0] and components[3] is None
    plain_loss.backward()
    zero_loss.backward()
    assert torch.equal(plain_loss, zero_loss)
    assert all(torch.equal(left.grad, right.grad) for left, right in zip(plain.parameters(), zero.parameters()))

    fitted_plain, fitted_zero = build_adapter("linear", 4, 2).double(), build_adapter("linear", 4, 2).double()
    fitted_zero.load_state_dict(fitted_plain.state_dict())
    plain_result = training.fit_engine(fitted_plain, features, [pair], base, 31)
    zero_result = training.fit_engine(fitted_zero, features, [pair], {**base, "preservation_weight": 0}, 31)
    assert plain_result["pair_order_sha256"] == zero_result["pair_order_sha256"]
    assert [row["fit_cross_entropy"] for row in plain_result["curves"]] == [
        row["fit_cross_entropy"] for row in zero_result["curves"]]
    assert all(torch.equal(left, right) for left, right in zip(fitted_plain.parameters(), fitted_zero.parameters()))


@pytest.mark.parametrize("arm", ["linear", "bottleneck"])
def test_positive_preservation_weight_updates_real_model_and_both_objectives(arm):
    torch.manual_seed(7)
    raw = torch.randn((8, 4), dtype=torch.float64)
    features = {"a": raw, "b": raw.roll(1, 0)}
    pair = {"role": "FIT", "image_ids": ["a", "b"],
            "tokens": {"nose": [0, 1], "throat": [1, 2]}}
    config = {**preparation.CONFIG, "epochs": 2, "temperature": 0.7,
              "preservation_weight": 1}
    model = build_adapter(arm, 4, 2).double()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    result = training.fit_engine(model, features, [pair], config, 7)

    assert result["status"] == "COMPLETED" and result["updates"] == 2
    assert all(result["optimization_checks"].values())
    first, last = result["curves"][0], result["curves"][-1]
    assert first["fit_teacher_entropy"] == pytest.approx(first["fit_preservation_cross_entropy"])
    assert last["fit_cross_entropy"] < first["fit_cross_entropy"]
    assert last["fit_joint_objective"] < first["fit_joint_objective"]
    for curve in result["curves"]:
        assert curve["fit_preservation_cross_entropy"] >= 0
        assert curve["fit_joint_objective"] == pytest.approx(
            curve["fit_cross_entropy"] + curve["fit_preservation_cross_entropy"])
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_fit_engine_updates_only_trainable_parameters_with_a_frozen_prefix():
    torch.manual_seed(7)
    raw = torch.randn((8, 4), dtype=torch.float64)
    features = {"a": raw, "b": raw.roll(1, 0)}
    pair = {"role": "FIT", "image_ids": ["a", "b"],
            "tokens": {"nose": [0, 1], "throat": [1, 2]}}
    prefix = torch.nn.Linear(4, 4, bias=False).double()
    prefix.weight.data.copy_(torch.eye(4, dtype=torch.float64))
    prefix.requires_grad_(False)
    model = torch.nn.Sequential(prefix, build_adapter("linear", 4, 2).double())
    frozen_before = prefix.weight.detach().clone()
    tail_before = model[1].projection.weight.detach().clone()

    result = training.fit_engine(model, features, [pair],
                                 {**preparation.CONFIG, "epochs": 2, "temperature": 0.7}, 7)

    assert result["status"] == "COMPLETED"
    assert result["curves"][-1]["fit_cross_entropy"] < result["curves"][0]["fit_cross_entropy"]
    assert torch.equal(prefix.weight, frozen_before) and prefix.weight.grad is None
    assert not torch.equal(model[1].projection.weight, tail_before)


def test_joint_improvement_does_not_admit_worsened_supervised_fit(monkeypatch):
    model = torch.nn.Linear(1, 1, bias=False).double()
    torch.nn.init.zeros_(model.weight)

    def conflicting_components(current, _features, _pair, _config, *, teacher_entropy=False):
        value = current.weight.sum()
        supervised, preservation = 2 - value, 1 + 2 * value
        return supervised, preservation, supervised + preservation, value.new_tensor(1)

    monkeypatch.setattr(training, "pair_components", conflicting_components)
    config = {**preparation.CONFIG, "epochs": 1, "preservation_weight": 1}
    result = training.fit_engine(model, {}, [{"role": "FIT"}], config, 7)

    assert result["optimization_checks"] == {
        "supervised_cross_entropy_decreased": False, "joint_objective_decreased": True}
    assert result["status"] == "OPTIMIZATION_NOT_ESTABLISHED"


def test_selection_fit_loads_only_fold_fit_images_and_validates_supervised_landmarks(tmp_path, monkeypatch):
    path, plan, all_features = preservation_plan(tmp_path, monkeypatch)
    fold, train, validation = training._fold_pairs(plan, 0)
    assert fold["excluded_pair_ids"]
    expected_ids = {image for pair in train + validation for image in pair["image_ids"]}
    excluded_ids = {image for pair in plan["pairs"] if pair["pair_id"] in fold["excluded_pair_ids"]
                    for image in pair["image_ids"]}
    tune_ids = {image for pair in plan["pairs"] if pair["role"] == "TUNE" for image in pair["image_ids"]}
    accessed, validation_weights = [], []
    monkeypatch.setattr(training, "load_tokens", lambda _plan, pairs: (
        accessed.extend(pair["pair_id"] for pair in pairs),
        {image: all_features[image] for pair in pairs for image in pair["image_ids"]})[1])
    original_pair_loss = training.pair_loss

    class TrainingTargets(dict):
        def __getitem__(self, name):
            if name not in ("nose", "throat"):
                pytest.fail("selection validation read a nontraining landmark")
            return super().__getitem__(name)

    validation_ids = {pair["pair_id"] for pair in validation}
    for pair in plan["pairs"]:
        if pair["role"] == "FIT":
            pair["tokens"] = TrainingTargets(pair["tokens"])

    def checked_loss(model, features, pair, config):
        if pair["pair_id"] in validation_ids:
            assert config["train_names"] == ["nose", "throat"]
            validation_weights.append(config["preservation_weight"])
            assert config["preservation_weight"] == 0
        return original_pair_loss(model, features, pair, config)

    monkeypatch.setattr(training, "pair_loss", checked_loss)
    monkeypatch.setattr(training, "fit_engine", synthetic_preservation_fit_engine)
    from pferi import risk_training
    monkeypatch.setattr(risk_training, "_numerical_runtime", lambda **_kwargs: {"synthetic": True})
    monkeypatch.setattr(risk_training, "_runtime_versions", lambda: {"synthetic": True})
    training.fit(path, tmp_path / "selection-fit", "bottleneck", plan["config"]["selection_seed"],
                 sha256_file(path), phase="selection", fold=0, coefficient=1)

    assert set(accessed) == {pair["pair_id"] for pair in train + validation}
    assert not set(accessed) & set(fold["excluded_pair_ids"])
    assert not set(accessed) & {pair["pair_id"] for pair in plan["pairs"] if pair["role"] == "TUNE"}
    assert set(validation_weights) == {0}
    assert not expected_ids & (excluded_ids | tune_ids)


def _selection_jobs(config, *, bottleneck_zero=6.0, bottleneck_positive=4.0):
    jobs = []
    sources = training.SUPPORTED_SOURCES
    for fold in (0, 1, 2):
        initial = ([{"pair_id": f"{fold}_a_{index}", "source": sources[0], "cross_entropy": 1.0}
                    for index in range(3)]
                   + [{"pair_id": f"{fold}_b", "source": sources[1], "cross_entropy": 9.0}])
        for arm in config["arms"]:
            for coefficient in config["coefficients"]:
                score = (5.0 if arm == "linear" else
                         bottleneck_zero if coefficient == 0 else bottleneck_positive)
                rows = ([{"pair_id": f"{fold}_v_{index}", "source": sources[0], "cross_entropy": score - 2.0}
                         for index in range(3)]
                        + [{"pair_id": f"{fold}_v_b", "source": sources[1], "cross_entropy": score + 2.0}])
                jobs.append({"arm": arm, "coefficient": coefficient, "fold": fold,
                             "fit": {"status": "COMPLETED", "pair_order_sha256": "same-order"},
                             "validation": {"initial_rows": copy.deepcopy(initial), "rows": rows}})
    return jobs


def test_selection_is_source_balanced_breaks_coefficient_ties_low_and_blocks_raw_nonimprovement():
    plan = {"config": {"arms": ["linear", "bottleneck"], "coefficients": [0, 1],
                       "selection_seed": 19, "config_sha256": "config"},
            "config_sha256": "config", "folds": [{"fold": fold} for fold in (0, 1, 2)],
            "selection_folds_sha256": "folds"}
    selected = training._selection_payload(plan, "plan", _selection_jobs(plan["config"]))
    assert selected["raw_validation"]["score"] == 5.0  # equal source weighting, not 3.0 pair pooling
    assert selected["selected"] == {"linear": 0, "bottleneck": 1}
    assert selected["decision"]["status"] == "SELECTED_PRESERVATION"

    zero = training._selection_payload(
        plan, "plan", _selection_jobs(plan["config"], bottleneck_zero=4.0, bottleneck_positive=6.0))
    assert zero["decision"]["reason"] == "SELECTED_ZERO"
    nonbetter = training._selection_payload(
        plan, "plan", _selection_jobs(plan["config"], bottleneck_zero=9.0, bottleneck_positive=5.0))
    assert nonbetter["selected"]["bottleneck"] == 1
    assert nonbetter["decision"]["reason"] == "NOT_BETTER_THAN_RAW_VALIDATION"

    inconsistent = _selection_jobs(plan["config"])
    inconsistent[-1]["validation"]["initial_rows"][0]["cross_entropy"] += 1
    with pytest.raises(ValueError, match="identity initialization"):
        training._selection_payload(plan, "plan", inconsistent)


def test_private_final_fit_rejects_negative_selection_before_loading_features(tmp_path, monkeypatch):
    path, plan, _ = preservation_plan(tmp_path, monkeypatch)
    root = tmp_path / "run"
    root.mkdir()
    selection_path = root / "selection.json"
    preparation.write_json(selection_path, {
        "status": "COMPLETED", "plan_sha256": sha256_file(path),
        "decision": {"status": "NO_SELECTED_PRESERVATION"}, "selected": {"linear": 0},
    })
    monkeypatch.setattr(training, "load_tokens", lambda *_args, **_kwargs: pytest.fail("features were loaded"))
    output = root / "refit/linear_7"
    with pytest.raises(ValueError, match="sealed arm selection"):
        training.fit(path, output, "linear", 7, sha256_file(path), phase="final", coefficient=0,
                     selection_sha256=sha256_file(selection_path))
    assert not output.exists()


def _dispatch_synthetic_child(monkeypatch, output, plan, *, selection_decision_seen=None):
    calls = []

    def child(command, *, check, timeout):
        options = {command[index]: command[index + 1] for index in range(len(command) - 1)
                   if command[index].startswith("--")}
        phase = options["--phase"]
        expected_timeout = plan["config"]["selection_fit_max_seconds" if phase == "selection"
                                         else "final_fit_max_seconds"]
        assert check and timeout == expected_timeout
        folder = Path(options["--output"])
        root = folder.parent.parent
        if phase == "selection":
            assert not (root / "selection.json").exists()
        else:
            selection = json.loads((root / "selection.json").read_bytes())
            assert selection["decision"]["status"] == "SELECTED_PRESERVATION"
            if selection_decision_seen is not None:
                selection_decision_seen.append(selection["decision"]["status"])
        calls.append((phase, folder))
        training.fit(Path(options["--plan"]), folder, options["--arm"], int(options["--seed"]),
                     options["--plan-sha"], phase=phase,
                     fold=int(options["--fold"]) if "--fold" in options else None,
                     coefficient=int(options["--coefficient"]),
                     selection_sha256=options.get("--selection-sha"))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", child)
    return calls


def test_preservation_run_seals_selection_refits_replays_and_preserves_linear_zero(tmp_path, monkeypatch):
    path, plan, features = preservation_plan(tmp_path, monkeypatch)
    frozen = Path(plan["original_run_folder"])
    synthetic_frozen_run(plan, features, frozen)
    active_pairs = []
    monkeypatch.setattr(training, "load_tokens", lambda _plan, pairs=None: (
        active_pairs.append([pair["pair_id"] for pair in pairs]) if pairs is not None else None,
        {image: features[image] for pair in (plan["pairs"] if pairs is None else pairs)
         for image in pair["image_ids"]})[1])
    monkeypatch.setattr(training, "pair_loss", synthetic_selection_loss)
    monkeypatch.setattr(training, "fit_engine", synthetic_preservation_fit_engine)
    from pferi import risk_training
    monkeypatch.setattr(risk_training, "_numerical_runtime", lambda **_kwargs: {"synthetic": True})
    monkeypatch.setattr(risk_training, "_runtime_versions", lambda: {"synthetic": True})
    final_selection_seen = []
    output = tmp_path / "run"
    calls = _dispatch_synthetic_child(monkeypatch, output, plan,
                                      selection_decision_seen=final_selection_seen)

    result = cli.run(path, output)

    selection = json.loads((output / "selection.json").read_bytes())
    assert selection["selected"] == {"linear": 0, "bottleneck": 1}
    assert final_selection_seen == ["SELECTED_PRESERVATION"] * 2
    assert [phase for phase, _ in calls].count("final") == 2
    assert all(not any(pair_id.startswith("TUNE_") for pair_id in ids)
               for ids in active_pairs if len(ids) < len(plan["pairs"]))
    linear_rows = json.loads((output / "refit/linear_7/predictions.json").read_bytes())["rows"]
    frozen_linear_rows = json.loads((frozen / "linear_7/predictions.json").read_bytes())["rows"]
    assert linear_rows == frozen_linear_rows
    assert result["selection"]["decision"]["status"] == "SELECTED_PRESERVATION"
    assert result["final_fit_completed_count"] == 2
    assert training.report(path, output) == result
    with pytest.raises(FileExistsError, match="overwrite"):
        cli.run(path, output)

    validation = output / "selection/linear_coefficient_0_fold_0/validation.json"
    validation.write_bytes(validation.read_bytes() + b" ")
    with pytest.raises(ValueError, match="artifact changed"):
        training.report(path, output)


def test_zero_selected_preservation_exits_without_refit_or_tune_features(tmp_path, monkeypatch):
    path, plan, features = preservation_plan(tmp_path, monkeypatch, coefficients=(0,))
    active_pairs = []

    def load(_plan, pairs=None):
        if pairs is not None:
            active_pairs.append([pair["pair_id"] for pair in pairs])
        return {image: features[image] for pair in (plan["pairs"] if pairs is None else pairs)
                for image in pair["image_ids"]}

    def score(model, _features, _pair, _config):
        if hasattr(model, "projection"):
            return torch.tensor(0.9 if model.projection.bias[0] else 1.0, dtype=torch.float64)
        return torch.tensor(0.5 if model.up.bias[0] == 0.0625 else 1.0, dtype=torch.float64)

    monkeypatch.setattr(training, "load_tokens", load)
    monkeypatch.setattr(training, "pair_loss", score)
    monkeypatch.setattr(training, "fit_engine", synthetic_preservation_fit_engine)
    from pferi import risk_training
    monkeypatch.setattr(risk_training, "_numerical_runtime", lambda **_kwargs: {"synthetic": True})
    monkeypatch.setattr(risk_training, "_runtime_versions", lambda: {"synthetic": True})
    output = tmp_path / "no-refit"
    calls = _dispatch_synthetic_child(monkeypatch, output, plan)

    result = cli.run(path, output)

    assert result["status"] == "NO_SELECTED_PRESERVATION"
    assert result["selection"]["decision"]["reason"] == "SELECTED_ZERO"
    assert all(phase == "selection" for phase, _ in calls)
    assert not (output / "refit").exists()
    assert not (output / "baseline.json").exists()
    assert not (output / "diagnostics.json").exists()
    assert all(not any(pair_id.startswith("TUNE_") for pair_id in ids) for ids in active_pairs)


def test_preservation_timeout_keeps_last_progress_and_reraises(tmp_path, monkeypatch):
    path, _plan, _features = preservation_plan(tmp_path, monkeypatch)
    output = tmp_path / "timed-out"

    def timeout(command, **kwargs):
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir(parents=True)
        preparation.write_json(folder / "progress.json", {"epoch": 1, "updates": 3, "fit_cross_entropy": 0.4})
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(cli.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        cli.run(path, output)

    receipt = json.loads((output / "run.json").read_bytes())
    assert receipt["status"] == "INCOMPLETE"
    assert receipt["error"]["type"] == "TimeoutExpired"
    assert receipt["last_fit_progress"] == {"epoch": 1, "updates": 3, "fit_cross_entropy": 0.4}
    assert receipt["update_observation"] == "LAST_DURABLE_EPOCH_LOWER_BOUND"
    assert receipt["selection_fit_completed_count"] == 0
    assert not (output / "report.json").exists()


BACKBONE_IMAGE_COUNT = 12
BACKBONE_GATE_ARMS = ("raw", "bottleneck", "backbone")


def _write_png(path: Path, seed: int) -> None:
    from PIL import Image

    pixels = np.random.default_rng(seed).integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="RGB").save(path, format="PNG")


def _synthetic_dinov2(_model_spec):
    """Random DINOv2-S-shaped backbone; no weight file is read."""
    from transformers import Dinov2Config, Dinov2Model

    torch.manual_seed(20261107)
    config = Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                          intermediate_size=1536, patch_size=14, image_size=518, layerscale_value=1.0)
    return Dinov2Model(config).float().eval()


def _perturbed_dinov2(model_spec):
    """Same architecture whose full forward differs from prefix plus tail by about 1e-3."""
    model = _synthetic_dinov2(model_spec)
    full_forward = model.forward

    def forward(*args, **kwargs):
        output = full_forward(*args, **kwargs)
        return SimpleNamespace(last_hidden_state=output.last_hidden_state + 1e-3)

    model.forward = forward
    return model


def _patch_synthetic_model(patch) -> None:
    from pferi import risk_training

    patch.setattr(training, "_load_dinov2_backbone", _synthetic_dinov2)
    patch.setattr(risk_training, "_numerical_runtime", lambda **kwargs: {"synthetic": True})


def _use_payload(patch, payload: dict) -> None:
    patch.setattr(preparation, "_prepare_backbone_payload", lambda: copy.deepcopy(payload))


def _backbone_rows(image_root: Path) -> dict:
    """Twelve one-photo groups alternating between two sources, so every fold pool has two groups per source."""
    rows = {}
    for index in range(BACKBONE_IMAGE_COUNT):
        source = "foe_carpaths" if index % 2 == 0 else "snpa"
        image_id = f"img{index:02d}"
        relative = f"{source}/{image_id}.png"
        path = image_root / relative
        _write_png(path, index)
        shift = index % 4
        rows[image_id] = {
            "image_id": image_id, "source_path": relative, "source": source,
            "individual_id": f"{source}-{index:02d}", "encounter_id": "e0", "group_id": f"g{index:02d}",
            "native_size": [40, 40], "bbox_xyxy_exclusive": [6, 6, 34, 34], "crop_size": [28, 28],
            "source_points_native": {"nose": [12 + shift, 14], "throat": [18, 24 + shift],
                                     "withers": [9, 28 - shift], "tailbase": [26 - shift, 10]},
            "source_image_sha256": sha256_file(path),
        }
    return rows


def backbone_fixture(tmp_path: Path, patch) -> tuple[Path, dict]:
    """Write a synthetic backbone plan whose image, model and fold bindings are real files and hashes."""
    image_root = tmp_path / "images"
    rows = _backbone_rows(image_root)
    model_dir = tmp_path / "model"
    config_path, weights_path = model_dir / "config.json", model_dir / "model.safetensors"
    model_dir.mkdir(parents=True)
    config_path.write_text('{"model_type": "dinov2"}\n', encoding="utf-8")
    weights_path.write_bytes(b"synthetic weights are never read")
    model_spec = {"model_id": "synthetic/dinov2", "revision": "synthetic", "cache_dir": str(model_dir),
                  "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
                  "weights": {"path": str(weights_path), "sha256": sha256_file(weights_path)}}
    inputs = {str(image_root / row["source_path"]): row["source_image_sha256"] for row in rows.values()}
    for binding in (model_spec["config"], model_spec["weights"]):
        inputs[binding["path"]] = binding["sha256"]
    config = copy.deepcopy(preparation.BACKBONE_CONFIG)
    group_folds, folds = preparation.backbone_folds(rows, config["selection_folds"])
    payload = {
        "schema_version": "pferi.correspondence_backbone_plan.1", "pipeline_version": "correspondence_backbone_1",
        "status": "PREPARED", "generated_at_utc": "2026-11-11T00:00:00+00:00", "git_commit": "synthetic-fixture",
        "config": config, "config_sha256": digest(config),
        "input_manifest": inputs, "input_manifest_sha256": digest(inputs),
        "implementation_sha256": preparation.code_bindings("backbone"),
        "image_root": str(image_root), "model_spec": model_spec, "images": rows,
        "sources": sorted({row["source"] for row in rows.values()}), "unsupported_sources": ["foe_bohemia"],
        "group_folds": group_folds, "folds": folds,
        "references_sha256": digest({"images": rows, "folds": folds}),
        "pair_counts": {"train_exposures": sum(len(fold["train_pairs"]) for fold in folds),
                        "validation_pairs": sum(len(fold["validation_pairs"]) for fold in folds)},
        "conflicting_train_query_count": {str(fold["fold"]): sum(
            pair["tokens"]["nose"][side] == pair["tokens"]["throat"][side]
            and pair["tokens"]["nose"][1 - side] != pair["tokens"]["throat"][1 - side]
            for pair in fold["train_pairs"] for side in (0, 1)) for fold in folds},
        "capacity": {"frame_images": len(rows), "frame_groups": len(rows), "by_source": {},
                     "crop_train_name_images": len(rows), "crop_train_name_groups": len(rows)},
        "producer_kind": "SYNTHETIC_FIXTURE", "synthetic_fixture": True,
        "model_calls": 0, "feature_extraction_calls": 0, "fit_calls": 0, "assessor_calls": 0,
    }
    payload = json.loads(json.dumps(payload))
    plan_path = tmp_path / "backbone" / "plan.json"
    preparation.write_json(plan_path, payload)
    _use_payload(patch, payload)
    _patch_synthetic_model(patch)
    return plan_path, payload


def _child_options(command: list) -> dict:
    return {command[index]: command[index + 1] for index in range(3, len(command), 2)}


def in_process_child(patch, calls: list):
    """Dispatch each child command through the real CLI in this process, as a failed child would exit."""
    def child(command, *, check, timeout):
        assert check is True
        calls.append((command[2], timeout, _child_options(command)))
        patch.setattr(sys, "argv", [str(SCRIPT), *command[2:]])
        try:
            cli.main()
        except Exception as error:
            raise subprocess.CalledProcessError(1, command) from error
        return subprocess.CompletedProcess(command, 0)
    return child


def _restamp_cache(folder: Path, **arrays) -> None:
    """Replace named cache arrays and rebind the cache receipt, isolating the axis checks."""
    feature_path, cache_path = folder / "features.npz", folder / "cache.json"
    with np.load(feature_path, allow_pickle=False) as archive_file:
        values = {name: archive_file[name] for name in archive_file.files}
    values.update(arrays)
    with feature_path.open("wb") as handle:
        np.savez(handle, **values)
    cache = json.loads(cache_path.read_bytes())
    cache["files_sha256"] = {"features.npz": sha256_file(feature_path)}
    cache["array_shapes"] = {"prefix_tokens": list(values["prefix_tokens"].shape),
                             "patch_features": list(values["patch_features"].shape)}
    cache_path.write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")


@pytest.fixture(scope="module")
def completed_backbone(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("completed_backbone")
    with pytest.MonkeyPatch.context() as patch:
        plan_path, payload = backbone_fixture(tmp_path, patch)
        calls = []
        patch.setattr(cli.subprocess, "run", in_process_child(patch, calls))
        output = tmp_path / "run"
        result = cli.run(plan_path, output)
    return {"plan": plan_path, "payload": payload, "run": output, "result": result, "calls": calls}


def test_backbone_folds_isolate_groups_and_refuse_missing_pool_support(tmp_path):
    rows = _backbone_rows(tmp_path / "images")
    _group_folds, folds = preparation.backbone_folds(rows, 3)
    groups = {row["group_id"] for row in rows.values()}
    for fold in folds:
        train, validation = set(fold["train_groups"]), set(fold["validation_groups"])
        assert not train & validation and train | validation == groups
        assert all(set(pair["groups"]) <= validation for pair in fold["validation_pairs"])
        assert all(set(pair["groups"]) <= train and pair["groups"][0] != pair["groups"][1]
                   for pair in fold["train_pairs"])
    snpa_single_group = {key: row for key, row in rows.items() if row["source"] == "snpa" and row["group_id"] == "g01"}
    with pytest.raises(ValueError, match="fewer than two groups"):
        preparation.backbone_pairs(snpa_single_group, "FIT", "single")
    with_one_snpa_group = {key: row for key, row in rows.items()
                           if row["source"] == "foe_carpaths" or row["group_id"] == "g01"}
    with pytest.raises(ValueError, match="missing training or validation source support"):
        preparation.backbone_folds(with_one_snpa_group, 3)


def test_backbone_plan_bindings_reject_changed_inputs_and_implementation_drift(tmp_path, monkeypatch):
    plan_path, payload = backbone_fixture(tmp_path, monkeypatch)
    assert preparation.validate_plan(plan_path)["producer_kind"] == "SYNTHETIC_FIXTURE"
    drift = copy.deepcopy(payload)
    drift["implementation_sha256"]["src/pferi/correspondence_training.py"] = "0" * 64
    drift_path = tmp_path / "drift" / "plan.json"
    preparation.write_json(drift_path, drift)
    with pytest.raises(ValueError, match="configuration, implementation or references differ"):
        preparation.validate_plan(drift_path)
    _write_png(tmp_path / "images" / "snpa" / "img01.png", 555)
    with pytest.raises(ValueError, match="backbone input changed"):
        preparation.validate_plan(plan_path)


def test_backbone_cache_verifies_completed_features_and_matches_bottleneck_identity(completed_backbone, monkeypatch):
    _use_payload(monkeypatch, completed_backbone["payload"])
    plan_path, run = completed_backbone["plan"], completed_backbone["run"]
    plan = preparation.validate_plan(plan_path)
    plan_sha = sha256_file(plan_path)
    cache = training.verify_backbone_cache(plan, run / "cache", plan_sha)
    assert cache["first_image_full_tail_parity"] == "EXACT"
    assert cache["image_ids"] == sorted(plan["images"])
    assert cache["array_shapes"] == {"prefix_tokens": [BACKBONE_IMAGE_COUNT, 1025, 384],
                                     "patch_features": [BACKBONE_IMAGE_COUNT, 1024, 384]}
    _rows, raw_ce = training.backbone_raw_baseline(plan, run / "cache", plan_sha)
    for fold in plan["folds"]:
        fit = json.loads((run / f"fold_{fold['fold']}" / "bottleneck" / "fit.json").read_bytes())
        assert fit["initial_validation_cross_entropy"] == pytest.approx(raw_ce[fold["fold"]], abs=1e-7)


def test_backbone_cache_refuses_full_model_parity_failure(tmp_path, monkeypatch):
    plan_path, _payload = backbone_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(training, "_load_dinov2_backbone", _perturbed_dinov2)
    folder = tmp_path / "cache"
    with pytest.raises(ValueError, match="maximum absolute difference") as error:
        training.cache_backbone_features(plan_path, folder, sha256_file(plan_path))
    observed = float(re.search(r"maximum absolute difference ([0-9.e+-]+)", str(error.value)).group(1))
    assert 9e-4 < observed < 1.1e-3
    assert not (folder / "cache.json").exists()


def test_backbone_cache_refuses_non_fit_roles_changed_sources_and_existing_folders(tmp_path, monkeypatch):
    plan_path, payload = backbone_fixture(tmp_path, monkeypatch)
    damaged = copy.deepcopy(payload)
    damaged["images"]["img00"]["role"] = "TUNE"
    damaged["references_sha256"] = digest({"images": damaged["images"], "folds": damaged["folds"]})
    damaged_path = tmp_path / "damaged" / "plan.json"
    preparation.write_json(damaged_path, damaged)
    with pytest.raises(ValueError, match="non-FIT image"):
        training.cache_backbone_features(damaged_path, tmp_path / "role-cache", sha256_file(damaged_path))

    existing = tmp_path / "existing-cache"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        training.cache_backbone_features(plan_path, existing, sha256_file(plan_path))

    plan = preparation.validate_plan(plan_path)
    _write_png(tmp_path / "images" / "foe_carpaths" / "img00.png", 999)
    with pytest.raises(ValueError, match="backbone source image changed: img00"):
        training._backbone_input(plan, "img00")


@pytest.mark.parametrize("damage", ["features_bytes", "cache_binding", "wrong_shape"])
def test_backbone_cache_tamper_is_rejected(completed_backbone, monkeypatch, tmp_path, damage):
    _use_payload(monkeypatch, completed_backbone["payload"])
    plan_path, run = completed_backbone["plan"], completed_backbone["run"]
    plan = preparation.validate_plan(plan_path)
    folder = tmp_path / "cache"
    shutil.copytree(run / "cache", folder)
    if damage == "features_bytes":
        data = bytearray((folder / "features.npz").read_bytes())
        data[-1] ^= 1
        (folder / "features.npz").write_bytes(bytes(data))
        message = "plan or source bindings differ"
    elif damage == "cache_binding":
        cache = json.loads((folder / "cache.json").read_bytes())
        cache["config_sha256"] = "0" * 64
        (folder / "cache.json").write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")
        message = "plan or source bindings differ"
    else:
        _restamp_cache(folder, patch_features=np.zeros((BACKBONE_IMAGE_COUNT, 1023, 384), dtype=np.float32))
        message = "axes, dtype, values or parity receipt differ"
    with pytest.raises(ValueError, match=message):
        training.verify_backbone_cache(plan, folder, sha256_file(plan_path))


@pytest.mark.parametrize("arm", ["bottleneck", "backbone"])
def test_backbone_fits_record_exact_reload_and_declared_trainable_parameters(completed_backbone, monkeypatch, arm):
    _use_payload(monkeypatch, completed_backbone["payload"])
    plan = preparation.validate_plan(completed_backbone["plan"])
    run = completed_backbone["run"]
    for fold in plan["folds"]:
        fit = json.loads((run / f"fold_{fold['fold']}" / arm / "fit.json").read_bytes())
        assert fit["status"] == "COMPLETED" and fit["checkpoint_replay"] == "EXACT"
        assert fit["updates"] == plan["config"]["epochs"] * len(fold["train_pairs"])
        with safe_open(run / f"fold_{fold['fold']}" / arm / "model.safetensors", framework="pt") as handle:
            names = sorted(handle.keys())
            count = sum(handle.get_tensor(name).numel() for name in names)
        if arm == "bottleneck":
            assert names == ["down.bias", "down.weight", "up.bias", "up.weight"]
        else:
            assert names and all(name.startswith(("backbone.encoder.layer.10.", "backbone.encoder.layer.11.",
                                                 "backbone.layernorm.")) for name in names)
            assert any(name.startswith("backbone.encoder.layer.11.") for name in names)
            assert any(name.startswith("backbone.layernorm.") for name in names)
        assert count == plan["config"]["parameter_counts"][arm] == fit["parameter_count"]


def test_validation_and_check_names_leave_trained_backbone_weights_unchanged(completed_backbone, monkeypatch, tmp_path):
    _use_payload(monkeypatch, completed_backbone["payload"])
    _patch_synthetic_model(monkeypatch)
    plan_path, run = completed_backbone["plan"], completed_backbone["run"]
    plan_sha = sha256_file(plan_path)
    plan = preparation.validate_plan(plan_path)
    changed = copy.deepcopy(plan)
    fold_record = changed["folds"][0]
    for pair in fold_record["validation_pairs"]:
        for name in preparation.LANDMARKS:
            pair["tokens"][name] = [(token + 37) % 1024 for token in pair["tokens"][name]]
    for pair in fold_record["train_pairs"]:
        for name in ("withers", "tailbase"):
            pair["tokens"][name] = [(token + 91) % 1024 for token in pair["tokens"][name]]
    validation_ids = sorted({image for pair in fold_record["validation_pairs"] for image in pair["image_ids"]})
    perturbed_cache = tmp_path / "perturbed-cache"
    shutil.copytree(run / "cache", perturbed_cache)
    with np.load(run / "cache" / "features.npz", allow_pickle=False) as archive_file:
        image_ids = archive_file["image_ids"].tolist()
        prefixes = archive_file["prefix_tokens"].copy()
        patches = archive_file["patch_features"].copy()
    for image in validation_ids:
        prefixes[image_ids.index(image)] += 0.5
        patches[image_ids.index(image)] += 0.5
    _restamp_cache(perturbed_cache, prefix_tokens=prefixes, patch_features=patches)
    for arm in ("bottleneck", "backbone"):
        folder = tmp_path / f"fit-{arm}"
        receipt = training._fit_backbone(plan_path, folder, changed, arm, plan["config"]["seeds"][0], plan_sha,
                                         phase="backbone", fold=0, coefficient=None, selection_sha256=None,
                                         cache_folder=perturbed_cache, started=time.monotonic())
        reference = run / "fold_0" / arm
        reference_fit = json.loads((reference / "fit.json").read_bytes())
        assert receipt["final_validation_cross_entropy"] != reference_fit["final_validation_cross_entropy"]
        with safe_open(folder / "model.safetensors", framework="pt") as trained, \
                safe_open(reference / "model.safetensors", framework="pt") as expected:
            assert sorted(trained.keys()) == sorted(expected.keys())
            for name in expected.keys():
                assert torch.equal(trained.get_tensor(name), expected.get_tensor(name)), name


@pytest.mark.parametrize("arm", ["bottleneck", "backbone"])
def test_backbone_fit_refuses_a_checkpoint_that_does_not_reload_its_predictions(
        completed_backbone, monkeypatch, tmp_path, arm):
    _use_payload(monkeypatch, completed_backbone["payload"])
    _patch_synthetic_model(monkeypatch)
    plan_path, run = completed_backbone["plan"], completed_backbone["run"]
    plan = preparation.validate_plan(plan_path)
    real_load = training.load_file

    def perturbed_load(path, device="cpu"):
        return {name: tensor + 0.25 for name, tensor in real_load(path, device=device).items()}

    monkeypatch.setattr(training, "load_file", perturbed_load)
    with pytest.raises(ValueError, match="does not reproduce validation outputs"):
        training._fit_backbone(plan_path, tmp_path / "fit", plan, arm, plan["config"]["seeds"][0],
                               sha256_file(plan_path), phase="backbone", fold=0, coefficient=None,
                               selection_sha256=None, cache_folder=run / "cache", started=time.monotonic())
    assert not (tmp_path / "fit" / "fit.json").exists()


def test_backbone_resource_ceilings_stop_with_visible_errors(tmp_path):
    (tmp_path / "artifact.bin").write_bytes(b"x" * 64)
    config = dict(preparation.BACKBONE_CONFIG)
    assert training.check_resources(tmp_path, config)["observed_output_bytes"] == 64
    with pytest.raises(MemoryError, match="RSS ceiling exceeded"):
        training.check_resources(tmp_path, {**config, "rss_limit_bytes": 1})
    with pytest.raises(OSError, match="output ceiling exceeded"):
        training.check_resources(tmp_path, {**config, "output_limit_bytes": 63})


def test_backbone_run_records_a_resource_ceiling_stop_as_incomplete(tmp_path, monkeypatch):
    plan_path, _payload = backbone_fixture(tmp_path, monkeypatch)
    calls = []

    def child(command, *, check, timeout):
        calls.append(command[2])
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir(parents=True)
        for name in ("cache.json", "features.npz", "progress.json"):
            (folder / name).write_bytes(name.encode())
        return subprocess.CompletedProcess(command, 0)

    def exceeded(_folder, _config):
        raise MemoryError("adapter RSS ceiling exceeded: 5000000000")

    monkeypatch.setattr(cli.subprocess, "run", child)
    monkeypatch.setattr(training, "check_resources", exceeded)
    output = tmp_path / "run"
    with pytest.raises(MemoryError):
        cli.run(plan_path, output)
    receipt = json.loads((output / "run.json").read_bytes())
    assert receipt["status"] == "INCOMPLETE" and receipt["failed_stage"] == "cache"
    assert receipt["error"]["type"] == "MemoryError" and receipt["fit_completed_count"] == 0
    assert calls == ["_cache"] and not (output / "baseline.json").exists()


def test_backbone_fold_rejects_overlapping_train_and_validation_groups(completed_backbone):
    plan = copy.deepcopy(completed_backbone["payload"])
    record = plan["folds"][0]
    record["validation_groups"] = sorted(set(record["validation_groups"]) | {record["train_groups"][0]})
    with pytest.raises(ValueError, match="overlapping endpoint groups"):
        training._backbone_fold(plan, 0)


def test_complete_backbone_run_is_frozen_in_order_and_replays_its_report(completed_backbone, monkeypatch):
    _use_payload(monkeypatch, completed_backbone["payload"])
    plan_path, run, result = completed_backbone["plan"], completed_backbone["run"], completed_backbone["result"]
    calls = completed_backbone["calls"]
    assert [(stage, timeout) for stage, timeout, _ in calls] == [
        ("_cache", 600), ("_fit", 300), ("_fit", 900), ("_fit", 300), ("_fit", 900), ("_fit", 300), ("_fit", 900)]
    assert [(options.get("--fold"), options.get("--arm")) for stage, _, options in calls[1:]] == [
        ("0", "bottleneck"), ("0", "backbone"), ("1", "bottleneck"), ("1", "backbone"),
        ("2", "bottleneck"), ("2", "backbone")]
    assert result["schema_version"] == "pferi.correspondence_backbone_report.1"
    assert result["fit_completed_count"] == 6 and result["synthetic_fixture"] is True
    assert training.report(plan_path, run) == result
    receipt = json.loads((run / "run.json").read_bytes())
    assert receipt["status"] == "COMPLETED" and receipt["cache_completed"] is True
    assert receipt["fit_completed_count"] == 6 and receipt["model_spec"] == completed_backbone["payload"]["model_spec"]
    assert len(receipt["artifacts_sha256"]) == 1 + 3 + 6 * 5
    assert json.loads((run / "report.json").read_bytes()) == result


def test_backbone_report_refuses_tampered_fold_predictions(completed_backbone, monkeypatch, tmp_path):
    _use_payload(monkeypatch, completed_backbone["payload"])
    tampered = tmp_path / "tampered"
    shutil.copytree(completed_backbone["run"], tampered)
    predictions = tampered / "fold_1" / "backbone" / "predictions.json"
    payload = json.loads(predictions.read_bytes())
    payload["rows"][0]["normalized_native_error"] += 0.25
    predictions.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="backbone run artifact changed: fold_1/backbone/predictions.json"):
        training.report(completed_backbone["plan"], tampered)


def test_backbone_report_cli_summarizes_and_refuses_a_different_saved_report(completed_backbone, monkeypatch,
                                                                              capsys, tmp_path):
    _use_payload(monkeypatch, completed_backbone["payload"])
    plan, run, result = completed_backbone["plan"], completed_backbone["run"], completed_backbone["result"]
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "report", "--condition", "backbone",
                                      "--plan", str(plan), "--output", str(run)])
    cli.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary == {"status": result["status"], "reason": result["reason"], "fit_completed_count": 6,
                       "synthetic_fixture": True, "report_path": str(run / "report.json")}
    different = tmp_path / "different"
    shutil.copytree(run, different)
    saved = json.loads((different / "report.json").read_bytes())
    saved["status"] = "ADVANCE_BACKBONE_DEVELOPMENT"
    (different / "report.json").write_text(json.dumps(saved, sort_keys=True), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "report", "--condition", "backbone",
                                      "--plan", str(plan), "--output", str(different)])
    with pytest.raises(ValueError, match="saved adapter report differs from its replay"):
        cli.main()


def test_backbone_prepare_and_run_refuse_existing_outputs(tmp_path, monkeypatch):
    plan_path, payload = backbone_fixture(tmp_path, monkeypatch)
    target = tmp_path / "prepared" / "plan.json"
    argv = [str(SCRIPT), "prepare", "--condition", "backbone", "--plan", str(target)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert json.loads(target.read_bytes())["schema_version"] == "pferi.correspondence_backbone_plan.1"
    monkeypatch.setattr(preparation, "_prepare_backbone_payload", lambda: pytest.fail("existing plan recomputed"))
    with pytest.raises(FileExistsError, match="overwrite"):
        cli.main()
    existing = tmp_path / "existing-run"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="overwrite"):
        cli.run(plan_path, existing)


def test_backbone_cache_timeout_is_incomplete_and_starts_no_fit(tmp_path, monkeypatch):
    plan_path, _payload = backbone_fixture(tmp_path, monkeypatch)
    calls = []

    def timeout(command, *, check, timeout):
        calls.append(command)
        assert check is True and timeout == 600
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir()
        preparation.write_json(folder / "progress.json", {
            "schema_version": "pferi.correspondence_backbone_cache_progress.1",
            "processed_images": 3, "planned_images": BACKBONE_IMAGE_COUNT, "last_image_id": "img02"})
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(cli.subprocess, "run", timeout)
    output = tmp_path / "run"
    with pytest.raises(subprocess.TimeoutExpired):
        cli.run(plan_path, output)
    receipt = json.loads((output / "run.json").read_bytes())
    assert receipt["status"] == "INCOMPLETE" and receipt["failed_stage"] == "cache"
    assert receipt["error"]["type"] == "TimeoutExpired"
    assert receipt["cache_completed"] is False and receipt["fit_completed_count"] == 0
    assert receipt["last_durable_progress"]["processed_images"] == 3
    assert receipt["progress_observation"] == "LAST_DURABLE_PROGRESS_LOWER_BOUND"
    assert len(calls) == 1
    assert not (output / "baseline.json").exists() and not (output / "report.json").exists()


def test_backbone_cache_failure_writes_failure_receipt_and_is_not_retried(tmp_path, monkeypatch):
    plan_path, _payload = backbone_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(training, "_load_dinov2_backbone", _perturbed_dinov2)
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", in_process_child(monkeypatch, calls))
    output = tmp_path / "run"
    with pytest.raises(subprocess.CalledProcessError):
        cli.run(plan_path, output)
    failure = json.loads((output / "cache" / "failure.json").read_bytes())
    assert failure["type"] == "ValueError" and "maximum absolute difference" in failure["detail"]
    receipt = json.loads((output / "run.json").read_bytes())
    assert receipt["status"] == "INCOMPLETE" and receipt["failed_stage"] == "cache"
    assert receipt["error"]["type"] == "CalledProcessError" and receipt["cache_completed"] is False
    assert "cache/failure.json" in receipt["artifacts_sha256"]
    assert len(calls) == 1 and not (output / "baseline.json").exists()


def test_backbone_fit_timeout_keeps_verified_cache_and_stops_the_sequence(tmp_path, monkeypatch):
    plan_path, _payload = backbone_fixture(tmp_path, monkeypatch)
    calls = []
    real_child = in_process_child(monkeypatch, calls)

    def child(command, *, check, timeout):
        if command[2] == "_cache":
            return real_child(command, check=check, timeout=timeout)
        calls.append((command[2], timeout, _child_options(command)))
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir(parents=True)
        preparation.write_json(folder / "progress.json", {"arm": "bottleneck", "epoch": 1, "updates": 8})
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(cli.subprocess, "run", child)
    output = tmp_path / "run"
    with pytest.raises(subprocess.TimeoutExpired):
        cli.run(plan_path, output)
    receipt = json.loads((output / "run.json").read_bytes())
    assert receipt["status"] == "INCOMPLETE" and receipt["failed_stage"] == "fit"
    assert (receipt["fold"], receipt["arm"]) == (0, "bottleneck")
    assert receipt["cache_completed"] is True and receipt["fit_completed_count"] == 0
    assert receipt["last_durable_progress"] == {"arm": "bottleneck", "epoch": 1, "updates": 8}
    assert "cache/cache.json" in receipt["artifacts_sha256"] and "baseline.json" in receipt["artifacts_sha256"]
    assert [(stage, timeout) for stage, timeout, _ in calls] == [("_cache", 600), ("_fit", 300)]
    assert not (output / "report.json").exists() and not (output / "fold_0" / "backbone").exists()


def test_backbone_report_failure_keeps_completed_fits_and_allows_model_free_report(tmp_path, monkeypatch):
    plan_path, _payload = backbone_fixture(tmp_path, monkeypatch)
    calls = []

    def child(command, *, check, timeout):
        calls.append(command[2])
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir(parents=True)
        names = (("cache.json", "features.npz", "progress.json") if command[2] == "_cache"
                 else cli.BACKBONE_FIT_FILES)
        for name in names:
            (folder / name).write_bytes(name.encode())
        return subprocess.CompletedProcess(command, 0)

    def failed_report(_plan, _folder):
        raise TimeoutError("report budget")

    monkeypatch.setattr(cli.subprocess, "run", child)
    monkeypatch.setattr(training, "backbone_raw_baseline", lambda *_: ([], {}))
    monkeypatch.setattr(training, "report", failed_report)
    output = tmp_path / "run"
    with pytest.raises(TimeoutError):
        cli.run(plan_path, output)
    receipt = json.loads((output / "run.json").read_bytes())
    assert receipt["status"] == "COMPLETED" and receipt["cache_completed"] is True
    assert receipt["fit_completed_count"] == 6 and "failed_stage" not in receipt
    assert receipt["report_status"] == "INCOMPLETE" and receipt["report_error"]["type"] == "TimeoutError"
    assert calls == ["_cache", *["_fit"] * 6] and not (output / "report.json").exists()


def test_backbone_report_regenerates_after_a_report_only_failure(completed_backbone, monkeypatch, tmp_path):
    _use_payload(monkeypatch, completed_backbone["payload"])
    run = tmp_path / "run"
    shutil.copytree(completed_backbone["run"], run)
    (run / "report.json").unlink()
    receipt = json.loads((run / "run.json").read_bytes())
    receipt.update(report_status="INCOMPLETE", report_error={"type": "TimeoutError", "detail": "budget"})
    (run / "run.json").write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "report", "--condition", "backbone",
                                      "--plan", str(completed_backbone["plan"]), "--output", str(run)])
    cli.main()
    regenerated = json.loads((run / "report.json").read_bytes())
    original = completed_backbone["result"]
    assert regenerated["run_sha256"] == sha256_file(run / "run.json") != original["run_sha256"]
    assert {key: value for key, value in regenerated.items() if key != "run_sha256"} == \
        {key: value for key, value in original.items() if key != "run_sha256"}


def _gate_predictions(hits):
    """Prefix hit counts: the first hits-many queries of each cell are exact."""
    return _positioned_gate_predictions(lambda *cell: set(range(hits(*cell))))


def _positioned_gate_predictions(hit_positions, error_shift=lambda *_cell: 0.0):
    """Checked-shape rows: four primary and two held-out queries per fold, source and arm.

    hit_positions(arm, fold, source, kind) returns the zero-based query positions of that cell that are exact;
    error_shift(arm, fold, source, kind) is added to every normalized error of that cell.
    """
    predictions = {arm: [] for arm in BACKBONE_GATE_ARMS}
    for fold in (0, 1, 2):
        for source in ("foe_carpaths", "snpa"):
            for arm in BACKBONE_GATE_ARMS:
                queries = [("nose", "A_TO_B"), ("throat", "B_TO_A"), ("nose", "B_TO_A"), ("throat", "A_TO_B"),
                           ("withers", "A_TO_B"), ("tailbase", "B_TO_A")]
                for index, (landmark, direction) in enumerate(queries):
                    kind = "heldout" if landmark in ("withers", "tailbase") else "primary"
                    position = index - 4 if kind == "heldout" else index
                    hit = position in hit_positions(arm, fold, source, kind)
                    predictions[arm].append({
                        "fold": fold, "source": source, "landmark": landmark, "direction": direction,
                        "groups": [f"{source}-{fold}-{index % 2}", f"{source}-{fold}-{2 + index % 2}"],
                        "parent_cell": 7 if hit else 0, "reference_cell": 7,
                        "normalized_native_error": (0.1 if hit else 0.4)
                                                   + error_shift(arm, fold, source, kind)})
    return predictions


def _decide(predictions, *, optimization_failures=()):
    return training._backbone_decision(preparation.BACKBONE_CONFIG, ["foe_carpaths", "snpa"], [0, 1, 2],
                                       predictions, list(optimization_failures))


def _default_hits(arm, fold, source, kind):
    limits = {"primary": {"raw": 1, "bottleneck": 2, "backbone": 3},
              "heldout": {"raw": 0, "bottleneck": 1, "backbone": 2}}
    return limits[kind][arm]


def test_backbone_gate_advances_only_when_backbone_strictly_wins_in_every_source_fold_and_guard():
    decision = _decide(_gate_predictions(_default_hits))
    assert decision["status"] == "ADVANCE_BACKBONE_DEVELOPMENT" and decision["reason"] is None
    assert decision["gate"]["passed"] is True
    assert decision["pooled"]["snpa"]["primary"]["backbone"]["parent_cell_hits"] > \
        decision["pooled"]["snpa"]["primary"]["bottleneck"]["parent_cell_hits"]


def test_backbone_gate_reports_a_tie_in_one_source_as_no_consistent_gain():
    def tied(arm, fold, source, kind):
        if source == "snpa" and kind == "primary" and arm in ("raw", "backbone"):
            return 2
        return _default_hits(arm, fold, source, kind)

    decision = _decide(_gate_predictions(tied))
    assert decision["status"] == "NO_CONSISTENT_BACKBONE_GAIN"
    assert decision["gate"]["source_pooled_primary_passed"] is False
    assert decision["pooled"]["snpa"]["primary"]["backbone"]["parent_cell_hits"] == \
        decision["pooled"]["snpa"]["primary"]["raw"]["parent_cell_hits"]


def test_backbone_gate_rejects_a_single_fold_regression_even_when_pooled_hits_improve():
    def regressed(arm, fold, source, kind):
        if (fold, source, kind) == (2, "foe_carpaths", "primary") and arm in ("bottleneck", "backbone"):
            return 0
        return _default_hits(arm, fold, source, kind)

    decision = _decide(_gate_predictions(regressed))
    assert decision["status"] == "NO_CONSISTENT_BACKBONE_GAIN"
    assert decision["gate"]["source_pooled_primary_passed"] is True
    assert decision["gate"]["no_primary_fold_hit_regression"] is False


def test_backbone_gate_is_inconclusive_when_a_validation_source_has_no_queries():
    predictions = _gate_predictions(_default_hits)
    for arm in BACKBONE_GATE_ARMS:
        predictions[arm] = [row for row in predictions[arm] if not (row["fold"] == 1 and row["source"] == "snpa")]
    decision = _decide(predictions)
    assert decision["status"] == "INCONCLUSIVE" and decision["reason"] == "VALIDATION_SUPPORT_INSUFFICIENT"


def test_backbone_gate_is_inconclusive_when_an_optimization_is_not_established():
    decision = _decide(_gate_predictions(_default_hits), optimization_failures=[{"arm": "backbone", "fold": 2}])
    assert decision["status"] == "INCONCLUSIVE" and decision["reason"] == "OPTIMIZATION_NOT_ESTABLISHED"


def _snpa_cells(hits=None, shifts=None):
    """Override snpa cells (all folds) of the default advancing condition; keys are (arm, kind)."""
    hits, shifts = hits or {}, shifts or {}

    def hit_count(arm, fold, source, kind):
        if source == "snpa" and (arm, kind) in hits:
            return hits[(arm, kind)]
        return _default_hits(arm, fold, source, kind)

    def shift(arm, fold, source, kind):
        return shifts.get((arm, kind), 0.0) if source == "snpa" else 0.0

    return hit_count, shift


def _fold_cells(overrides):
    """Override primary hit counts per (arm, fold) in snpa; other cells keep the advancing default."""
    def hit_count(arm, fold, source, kind):
        if source == "snpa" and kind == "primary" and (arm, fold) in overrides:
            return overrides[(arm, fold)]
        return _default_hits(arm, fold, source, kind)
    return hit_count, lambda *_cell: 0.0


# Each case breaks exactly one clause of the frozen gate; default primary errors are raw 0.325,
# bottleneck 0.25, backbone 0.175 and held-out errors raw 0.4, bottleneck 0.25, backbone 0.1.
SINGLE_CLAUSE_CASES = {
    "primary_hits_not_strictly_above_raw": (
        _snpa_cells(hits={("raw", "primary"): 3}), "source_pooled_primary_passed"),
    "primary_hits_not_strictly_above_bottleneck": (
        _snpa_cells(hits={("bottleneck", "primary"): 3}), "source_pooled_primary_passed"),
    "primary_error_above_raw": (
        _snpa_cells(shifts={("bottleneck", "primary"): 0.2, ("backbone", "primary"): 0.16}),
        "source_pooled_primary_passed"),
    "primary_error_above_bottleneck": (
        _snpa_cells(shifts={("backbone", "primary"): 0.1}), "source_pooled_primary_passed"),
    "heldout_hits_below_raw": (
        _snpa_cells(hits={("raw", "heldout"): 1, ("bottleneck", "heldout"): 0, ("backbone", "heldout"): 0},
                    shifts={("raw", "heldout"): 0.2}), "source_pooled_primary_passed"),
    "heldout_hits_below_bottleneck": (
        _snpa_cells(hits={("bottleneck", "heldout"): 2, ("backbone", "heldout"): 1},
                    shifts={("bottleneck", "heldout"): 0.2}), "source_pooled_primary_passed"),
    "heldout_error_above_raw": (
        _snpa_cells(shifts={("bottleneck", "heldout"): 0.3, ("backbone", "heldout"): 0.31}),
        "source_pooled_primary_passed"),
    "heldout_error_above_bottleneck": (
        _snpa_cells(shifts={("backbone", "heldout"): 0.2}), "source_pooled_primary_passed"),
    "fold_hits_below_raw": (
        _fold_cells({("raw", 0): 3, ("bottleneck", 0): 1, ("backbone", 0): 2, ("backbone", 1): 4,
                     ("backbone", 2): 4}), "no_primary_fold_hit_regression"),
    "fold_hits_below_bottleneck": (
        _fold_cells({("bottleneck", 0): 3, ("backbone", 0): 2, ("backbone", 1): 4, ("backbone", 2): 4}),
        "no_primary_fold_hit_regression"),
}


@pytest.mark.parametrize("case", sorted(SINGLE_CLAUSE_CASES))
def test_backbone_gate_rejects_each_single_clause_violation(case):
    (hits, shift), failed_key = SINGLE_CLAUSE_CASES[case]
    decision = _decide(_positioned_gate_predictions(lambda *cell: set(range(hits(*cell))), shift))
    assert decision["status"] == "NO_CONSISTENT_BACKBONE_GAIN" and decision["reason"] is None
    assert decision["gate"]["passed"] is False and decision["gate"][failed_key] is False
    others = {"source_pooled_primary_passed", "no_primary_fold_hit_regression",
              "no_negative_single_group_omission_contrast"} - {failed_key}
    assert all(decision["gate"][key] is True for key in others)
    if case.startswith("heldout_"):
        assert decision["heldout"]["snpa"]["passed"] is False and decision["heldout"]["foe_carpaths"]["passed"]


def test_backbone_gate_rejects_a_negative_contrast_against_the_bottleneck_after_group_deletion():
    positions = {("backbone", 0): {1, 3}, ("bottleneck", 0): {0, 2}, ("backbone", 1): {0}}

    def cell_hits(arm, fold, source, kind):
        if source == "snpa" and kind == "primary":
            return positions.get((arm, fold), set())
        return set(range(_default_hits(arm, fold, source, kind)))

    decision = _decide(_positioned_gate_predictions(cell_hits))
    assert decision["status"] == "NO_CONSISTENT_BACKBONE_GAIN"
    assert decision["gate"]["source_pooled_primary_passed"] is True
    assert decision["gate"]["no_primary_fold_hit_regression"] is True
    assert decision["gate"]["no_negative_single_group_omission_contrast"] is False
    omitted = decision["single_group_omission"]["snpa:snpa-0-1"]
    assert omitted["metrics"]["backbone"]["parent_cell_hits"] >= omitted["metrics"]["raw"]["parent_cell_hits"]
    assert omitted["metrics"]["backbone"]["parent_cell_hits"] < omitted["metrics"]["bottleneck"]["parent_cell_hits"]


def test_backbone_gate_rejects_a_negative_contrast_after_deleting_one_validation_group():
    # Snpa fold 0 ties in full, but its backbone hits sit on the queries of group snpa-0-1 (positions 1 and 3).
    # Deleting that group leaves the backbone behind raw on the retained queries, while the pooled and fold guards pass.
    positions = {("backbone", 0): {1, 3}, ("raw", 0): {0, 2}, ("backbone", 1): {0}}

    def cell_hits(arm, fold, source, kind):
        if source == "snpa" and kind == "primary":
            return positions.get((arm, fold), set())
        return set(range(_default_hits(arm, fold, source, kind)))

    decision = _decide(_positioned_gate_predictions(cell_hits))
    assert decision["gate"]["source_pooled_primary_passed"] is True
    assert decision["gate"]["no_primary_fold_hit_regression"] is True
    assert decision["gate"]["no_negative_single_group_omission_contrast"] is False
    omitted = decision["single_group_omission"]["snpa:snpa-0-1"]
    assert omitted["omitted_group"] == "snpa-0-1" and omitted["backbone_not_worse_hits_vs_both"] is False
    assert omitted["metrics"]["backbone"]["parent_cell_hits"] < omitted["metrics"]["raw"]["parent_cell_hits"]
