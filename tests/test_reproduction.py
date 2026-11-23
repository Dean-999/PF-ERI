from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pferi.reproduction import compare_artifact, overall_status


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/reproduce.py"


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_json_ignores_recursive_provenance_and_relocated_paths(tmp_path):
    canonical = tmp_path / "canonical.json"
    regenerated = tmp_path / "regenerated.json"
    _json(canonical, {
        "metadata": {
            "generated_at": "2026-01-01T00:00:00Z",
            "generated_at_utc": "2026-01-01T00:00:00Z",
            "provenance": {"git_commit": "old"},
            "source_revision": "old-revision",
            "input_path": "data/old/image.png",
            "root": "/old/project/data",
        },
        "result": {"count": 3},
    })
    _json(regenerated, {
        "metadata": {
            "generated_at": "2026-11-23T00:00:00Z",
            "generated_at_utc": "2026-11-23T00:00:00Z",
            "provenance": {"git_commit": "new"},
            "source_revision": "new-revision",
            "input_path": "data/new/image.png",
            "root": "/new/project/data",
        },
        "result": {"count": 3},
    })

    comparison = compare_artifact(canonical, regenerated)

    assert comparison["status"] == "MATCH"
    assert comparison["first_mismatch_path"] is None
    assert len(comparison["canonical_sha256"]) == 64
    assert len(comparison["regenerated_sha256"]) == 64
    assert comparison["canonical_sha256"] != comparison["regenerated_sha256"]
    assert comparison["ignored_key_paths_count"] == len(comparison["ignored_key_paths"])
    assert {
        "$.metadata.generated_at_utc",
        "$.metadata.generated_at",
        "$.metadata.provenance",
        "$.metadata.source_revision",
        "$.metadata.input_path",
        "$.metadata.root",
    } <= set(comparison["ignored_key_paths"])


def test_json_numeric_difference_above_tolerance_reports_first_path(tmp_path):
    canonical = tmp_path / "canonical.json"
    regenerated = tmp_path / "regenerated.json"
    _json(canonical, {"outer": [{"value": 0.0}], "z_later": 0.0})
    _json(regenerated, {"outer": [{"value": 0.000000002}], "z_later": 0.000000003})

    comparison = compare_artifact(canonical, regenerated)

    assert comparison["status"] == "MISMATCH"
    assert comparison["first_mismatch_path"] == "$.outer[0].value"
    assert comparison["max_numeric_difference"] == pytest.approx(3e-9)


@pytest.mark.parametrize(
    ("regenerated_value", "expected_status", "expected_path"),
    [
        (0, "MATCH", None),
        ("0.000000001", "MATCH", None),
        ("0.000000001000000001", "MISMATCH", "$.value"),
    ],
)
def test_json_numeric_tolerance_boundary(tmp_path, regenerated_value, expected_status, expected_path):
    canonical = tmp_path / "canonical.json"
    regenerated = tmp_path / "regenerated.json"
    _json(canonical, {"value": 0})
    regenerated.write_text(f'{{"value":{regenerated_value}}}', encoding="utf-8")

    comparison = compare_artifact(canonical, regenerated)

    assert comparison["status"] == expected_status
    assert comparison["first_mismatch_path"] == expected_path


def test_json_reports_lexically_first_missing_key(tmp_path):
    canonical = tmp_path / "canonical.json"
    regenerated = tmp_path / "regenerated.json"
    _json(canonical, {"z": 1, "a": 1})
    _json(regenerated, {"z": 1, "b": 1})

    comparison = compare_artifact(canonical, regenerated)

    assert comparison["status"] == "MISMATCH"
    assert comparison["first_mismatch_path"] == "$.a"


@pytest.mark.parametrize(
    ("canonical_value", "regenerated_value", "expected_path"),
    [
        ({"value": 1}, {"value": "1"}, "$.value"),
        ({"outer": {"weights": [1, 2]}}, {"outer": {"weights": [1]}}, "$.outer.weights"),
    ],
)
def test_json_reports_changed_type_or_list_length_at_the_container(
    tmp_path, canonical_value, regenerated_value, expected_path
):
    canonical = tmp_path / "canonical.json"
    regenerated = tmp_path / "regenerated.json"
    _json(canonical, canonical_value)
    _json(regenerated, regenerated_value)

    comparison = compare_artifact(canonical, regenerated)

    assert comparison["status"] == "MISMATCH"
    assert comparison["first_mismatch_path"] == expected_path


def test_npz_compares_weights_and_ignores_checkpoint_provenance(tmp_path):
    canonical = tmp_path / "canonical.npz"
    regenerated = tmp_path / "regenerated.npz"
    metadata = {
        "schema_version": "test",
        "predictions_sha256": "old-predictions",
        "metadata": {
            "generated_at_utc": "2026-01-01T00:00:00Z",
            "input_manifest_sha256": "old-manifest",
            "inputs": {"source_path": "/old/data/images.csv"},
        },
    }
    np.savez(canonical, weights=np.array([1.0, 2.0], dtype=np.float32),
             metadata=np.asarray(json.dumps(metadata)))
    metadata["predictions_sha256"] = "new-predictions"
    metadata["metadata"]["generated_at_utc"] = "2026-11-23T00:00:00Z"
    metadata["metadata"]["input_manifest_sha256"] = "new-manifest"
    metadata["metadata"]["inputs"]["source_path"] = "/new/data/images.csv"
    np.savez(regenerated, weights=np.array([1.0, 2.5], dtype=np.float32),
             metadata=np.asarray(json.dumps(metadata)))

    comparison = compare_artifact(canonical, regenerated)

    assert comparison["status"] == "MISMATCH"
    assert comparison["first_mismatch_path"] == "$.weights[1]"
    assert comparison["max_numeric_difference"] == pytest.approx(0.5)
    assert {
        "$.metadata.predictions_sha256",
        "$.metadata.metadata.generated_at_utc",
        "$.metadata.metadata.input_manifest_sha256",
        "$.metadata.metadata.inputs",
    } <= set(comparison["ignored_key_paths"])


@pytest.mark.parametrize(
    ("artifacts", "stages", "expected"),
    [
        ([{"status": "MATCH"}], [{"status": "PASS"}], "REPRODUCED"),
        ([{"status": "MISMATCH"}], [{"status": "PASS"}], "NOT_REPRODUCED"),
        ([{"status": "MATCH"}], [{"status": "FAIL"}], "NOT_REPRODUCED"),
    ],
)
def test_overall_status_requires_matching_artifacts_and_passing_stages(artifacts, stages, expected):
    assert overall_status(artifacts, stages) == expected


def _load_cli():
    spec = importlib.util.spec_from_file_location("reproduce_script", SCRIPT)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def _stage_map(stages):
    return {name: (command, artifacts) for name, command, artifacts in stages}


def _option(command, name):
    return Path(command[command.index(name) + 1])


def test_pipeline_uses_canonical_inputs_and_scratch_outputs(tmp_path):
    cli = _load_cli()
    stages, _skipped, _learned_inputs = cli._pipeline(tmp_path, include_holdout=True, include_learned=True)
    by_name = _stage_map(stages)
    scratch = tmp_path

    assert _option(by_name["pair_plan"][0], "--output") == scratch / "pair_scoring/plan.json"
    for name, artifact in (
        ("pair_scores", "pair_scoring/scores.json"),
        ("counterfactual_scores", "pair_scoring/counterfactual_scores.json"),
        ("holdout_diagnostic_scores", "pair_scoring/holdout_diagnostic_scores.json"),
    ):
        command = by_name[name][0]
        assert _option(command, "--plan") == cli.CANONICAL / "pair_scoring/plan.json"
        assert _option(command, "--features") == cli.FEATURES
        assert _option(command, "--output") == scratch / artifact

    side = by_name["side_estimator"][0]
    assert _option(side, "--plan") == cli.CANONICAL / "pair_scoring/plan.json"
    assert _option(side, "--features") == cli.FEATURES
    assert _option(side, "--output") == scratch / "side_estimator"

    cross_fit, artifacts = by_name["side_cross_fit"]
    assert "--cross-fit" in cross_fit
    assert _option(cross_fit, "--plan") == cli.CANONICAL / "pair_scoring/plan.json"
    assert _option(cross_fit, "--features") == cli.FEATURES
    assert _option(cross_fit, "--output") == scratch / "side_cross_fit"
    assert artifacts == ("side_estimator/fit_out_of_fold.json",)

    for name in ("side_save_checkpoint", "side_verify_checkpoint"):
        command = by_name[name][0]
        assert _option(command, "--plan") == cli.CANONICAL / "pair_scoring/plan.json"
        assert _option(command, "--features") == cli.FEATURES
        assert _option(command, "--output") == scratch / "side_estimator"
        assert _option(command, "--checkpoint") == scratch / "side_estimator/checkpoint.npz"

    for name, (command, artifacts) in by_name.items():
        if name.startswith("q1_") or name.startswith("q2_"):
            assert _option(command, "--plan") == cli.CANONICAL / "pair_scoring/plan.json"
            assert _option(command, "--features") == cli.FEATURES
            assert _option(command, "--scores") == cli.CANONICAL / "pair_scoring/scores.json"
            assert _option(command, "--predictions") == cli.CANONICAL / "side_estimator/predictions.json"
            assert _option(command, "--output") == scratch / artifacts[0]
        if name.startswith("q2_"):
            assert _option(command, "--out-of-fold") == cli.CANONICAL / "side_estimator/fit_out_of_fold.json"
        if name in ("q2_learned", "q2_learned_balanced"):
            learned = "learned_balanced" if name.endswith("balanced") else "learned"
            assert _option(command, "--output") == scratch / f"q2/{learned}.json"
        if name.startswith("q1_"):
            assert _option(command, "--counterfactual-scores") == cli.CANONICAL / "pair_scoring/counterfactual_scores.json"
            assert _option(command, "--holdout-diagnostic") == cli.CANONICAL / "pair_scoring/holdout_diagnostic_scores.json"


@pytest.mark.parametrize("include_holdout", [False, True])
@pytest.mark.parametrize("include_learned", [False, True])
def test_pipeline_toggles_do_not_change_canonical_learned_inputs(tmp_path, include_holdout, include_learned):
    cli = _load_cli()
    stages, skipped, learned_inputs = cli._pipeline(tmp_path, include_holdout, include_learned)
    names = {name for name, _command, _artifacts in stages}
    skipped = set(skipped)

    assert ("q1_holdout" in names) is include_holdout
    assert ("q1_holdout" in skipped) is not include_holdout
    assert ("q2_holdout" in names) is include_holdout
    assert ("q2_holdout" in skipped) is not include_holdout
    assert ("q2_learned" in names) is include_learned
    assert ("q2_learned" in skipped) is not include_learned
    assert ("q2_learned_balanced" in names) is include_learned
    assert ("q2_learned_balanced" in skipped) is not include_learned
    assert all(info["source"] == "canonical" for info in learned_inputs.values())
    for name, command, _artifacts in stages:
        if command[1] == "scripts/compare_gates.py":
            learned = "learned_balanced" if name == "q2_holdout_p4_balanced" else "learned"
            canonical = cli.CANONICAL / f"q2/{learned}.json"
            assert _option(command, "--learned") == canonical
            assert learned_inputs[name]["path"] == str(canonical)


def test_reproduce_refuses_nonempty_scratch_without_changing_it(tmp_path):
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--scratch", str(tmp_path), "--allow-dirty"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "scratch folder is not empty" in result.stderr
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == [Path("sentinel.txt")]
    assert not (tmp_path / "manifest.json").exists()


def test_cli_cross_fit_links_canonical_predictions_and_compares_scratch_artifact(tmp_path, monkeypatch):
    cli = _load_cli()
    canonical = tmp_path / "canonical"
    (canonical / "side_estimator").mkdir(parents=True)
    _json(canonical / "side_estimator/predictions.json", {"predictions": []})
    _json(canonical / "side_estimator/fit_out_of_fold.json", {"predictions": [1]})
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(cli, "CANONICAL", canonical)
    monkeypatch.setattr(cli, "_git", lambda *args: "commit" if args[0] == "rev-parse" else "")
    stages, _, _ = cli._pipeline(scratch, False, False)
    stage = next(row for row in stages if row[0] == "side_cross_fit")
    monkeypatch.setattr(cli, "_pipeline", lambda *_args: ([stage], [], {}))

    def run(command, *, cwd, check):
        assert cwd == ROOT
        assert check is True
        assert "--cross-fit" in command
        output = _option(command, "--output")
        predictions = output / "predictions.json"
        assert predictions.is_symlink()
        assert predictions.resolve() == canonical / "side_estimator/predictions.json"
        _json(output / "fit_out_of_fold.json", {"predictions": [1]})
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", run)

    exit_code = cli.main(["--scratch", str(scratch), "--allow-dirty"])

    manifest = json.loads((scratch / "manifest.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert not (scratch / "side_cross_fit/predictions.json").exists()
    artifact, = manifest["artifacts"]
    assert artifact["canonical_path"] == str(canonical / "side_estimator/fit_out_of_fold.json")
    assert artifact["regenerated_path"] == str(scratch / "side_cross_fit/fit_out_of_fold.json")
    assert artifact["status"] == "MATCH"
    assert manifest["overall_status"] == "REPRODUCED"
    assert manifest["reproduction_mode"] == "STAGE_WISE"
    note = manifest["reproduction_note"].lower()
    assert "volatile fields" in note
    assert "feature extraction" in note
    assert "cross-fit" in note
    assert "canonical learned files" in note


def test_cli_records_verification_failure_after_prior_artifact_generation(tmp_path, monkeypatch):
    cli = _load_cli()

    canonical = tmp_path / "canonical"
    canonical.mkdir()
    _json(canonical / "report.json", {"count": 4})
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(cli, "CANONICAL", canonical)
    monkeypatch.setattr(cli, "_git", lambda *args: "commit" if args[0] == "rev-parse" else "")

    def pipeline(_scratch, _include_holdout, _include_learned):
        return [
            ("generate", ["generate"], ("report.json",)),
            ("verify_checkpoint", ["verify"], ()),
        ], [], {}

    monkeypatch.setattr(cli, "_pipeline", pipeline)
    commands = []

    def run(command, *, cwd, check):
        commands.append(command)
        assert cwd == ROOT
        assert check is True
        if command == ["generate"]:
            _json(scratch / "report.json", {"count": 4})
            return subprocess.CompletedProcess(command, 0)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(cli.subprocess, "run", run)
    compared_paths = []
    compare = cli.compare_artifact

    def compare_and_record(canonical_path, regenerated_path):
        compared_paths.append((canonical_path, regenerated_path))
        return compare(canonical_path, regenerated_path)

    monkeypatch.setattr(cli, "compare_artifact", compare_and_record)

    exit_code = cli.main(["--scratch", str(scratch), "--allow-dirty"])

    manifest = json.loads((scratch / "manifest.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert commands == [["generate"], ["verify"]]
    assert compared_paths == [(canonical / "report.json", scratch / "report.json")]
    assert [stage["status"] for stage in manifest["stages"]] == ["PASS", "FAILED"]
    assert manifest["artifacts"][0]["status"] == "MATCH"
    assert manifest["overall_status"] == "NOT_REPRODUCED"


def test_reproduce_refuses_scratch_inside_outputs_other_than_the_dedicated_folder():
    other = ROOT / "outputs" / "m2" / "q1"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--scratch", str(other), "--allow-dirty"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "outputs/m2/reproduction or outside outputs and local_data" in result.stderr
    assert not (other / "manifest.json").exists()
