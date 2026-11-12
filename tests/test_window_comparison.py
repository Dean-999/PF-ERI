import importlib.util
import json
import sys
from math import exp, hypot
from pathlib import Path

import numpy as np
import pytest

from pferi.data import saved_fine_grid_comparison as comparison


SCRIPT = Path(__file__).parents[1] / "scripts" / "check_saved_fine_grid.py"
SPEC = importlib.util.spec_from_file_location("check_saved_fine_grid", SCRIPT)
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


def _run_cli(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *argv])
    monkeypatch.setattr(cli.subprocess, "check_output", lambda *args, **kwargs: "fixture-commit")


@pytest.mark.parametrize("mode", ["--prepare-window", "--run-window"])
def test_window_cli_writes_fixed_provenance_and_refuses_overwrite(
    monkeypatch, tmp_path, capsys, mode,
):
    plan_path = tmp_path / "window_point_comparison" / "plan.json"
    report_path = tmp_path / "window_point_comparison" / "report.json"
    monkeypatch.setattr(comparison, "WINDOW_PLAN", plan_path)
    monkeypatch.setattr(comparison, "WINDOW_REPORT", report_path)
    calls = []

    def operation(inputs):
        calls.append(inputs)
        inputs["synthetic-input"] = "sha256"
        if mode == "--prepare-window":
            return {"status": "PREPARED", "query_count": 4, "eligible_pair_count": 2}
        return {"status": "COMPLETED", "query_count": 4, "rows": []}

    method = "prepare_window" if mode == "--prepare-window" else "compare_window"
    monkeypatch.setattr(comparison, method, operation)
    _run_cli(monkeypatch, [mode])

    cli.main()

    output = plan_path if mode == "--prepare-window" else report_path
    report = json.loads(output.read_text())
    expected_schema = (
        "pferi.window_point_plan.1" if mode == "--prepare-window"
        else "pferi.window_point_report.1"
    )
    expected_pipeline = (
        "window_point_plan_1" if mode == "--prepare-window"
        else "window_point_comparison_1"
    )
    assert len(calls) == 1
    assert report["schema_version"] == expected_schema
    assert report["pipeline_version"] == expected_pipeline
    assert report["status"] == ("PREPARED" if mode == "--prepare-window" else "COMPLETED")
    assert report["config"] == comparison.WINDOW_CONFIG
    assert report["config_sha256"] == comparison.digest(comparison.WINDOW_CONFIG)
    assert report["input_manifest"] == {"synthetic-input": "sha256"}
    assert report["input_manifest_sha256"] == comparison.digest(report["input_manifest"])
    assert report["git_commit"] == "fixture-commit"
    assert report["generated_at_utc"]
    assert report["elapsed_seconds"] >= 0
    assert all(report[name] == 0 for name in (
        "model_calls", "feature_extraction_calls", "lp_calls", "fit_calls", "assessor_calls",
    ))
    expected_sources = {
        str(Path(path.__file__)) for path in (
            cli, comparison, cli.saved_fine_grid_scoring, cli.saved_point_comparison,
            cli.saved_point_scoring, cli.core,
        )
    }
    assert set(report["implementation_sha256"]) == expected_sources
    assert str(Path(cli.mask_qa_qa.__file__)) not in report["implementation_sha256"]

    summary = json.loads(capsys.readouterr().out)
    if mode == "--prepare-window":
        assert summary["query_count"] == 4
        assert summary["eligible_pair_count"] == 2
    else:
        assert summary["query_count"] == 4
        assert summary["status"] == "COMPLETED"

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        cli.main()
    assert calls == [{"synthetic-input": "sha256"}]


@pytest.mark.parametrize(
    "argv",
    [
        ["--prepare-window", "--run-window"],
        ["--prepare-window", "--run-foreground"],
    ],
)
def test_window_modes_remain_mutually_exclusive(monkeypatch, argv):
    _run_cli(monkeypatch, argv)
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_window_failure_writes_exception_receipt_before_nonzero_exit(
    monkeypatch, tmp_path, capsys,
):
    output = tmp_path / "window_point_comparison" / "report.json"
    monkeypatch.setattr(comparison, "WINDOW_REPORT", output)

    def fail(_inputs):
        raise ValueError("synthetic invalid window plan")

    monkeypatch.setattr(comparison, "compare_window", fail)
    _run_cli(monkeypatch, ["--run-window"])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 1
    report = json.loads(output.read_text())
    assert report["status"] == "INCONCLUSIVE"
    assert report["error"] == {
        "type": "ValueError", "detail": "synthetic invalid window plan",
    }
    assert json.loads(capsys.readouterr().out)["error"] == report["error"]


def test_window_score_soft_mean_crosses_cell_boundary_with_aspect_ratio_error():
    source = np.zeros((1024, 384), dtype=np.float32)
    source[:, 0] = 1
    target = np.zeros_like(source)
    target[:, 1] = 1
    peak = 10 * 32 + 3
    target[peak] = source[0]
    near_peak = np.zeros(384, dtype=np.float32)
    near_peak[:2] = [0.999, np.sqrt(1 - 0.999**2)]
    target[peak + 1] = near_peak
    target[peak + 2] = near_peak
    reference_xy = [0.14, 10.5 / 32]
    query = {
        "source_token": 0, "fine_token": peak, "fine_parent_cell": 16,
        "reference_xy": reference_xy, "reference_cell": 17,
        "target_size": [1280, 720],
    }

    row = comparison._score_window_query(query, source, target)

    weights = np.full((5, 5), exp(-50))
    weights[2, 2] = 1
    weights[2, 3:5] = exp(-0.05)
    x_centers, y_centers = np.meshgrid(np.arange(1.5, 6, 1), np.arange(8.5, 13, 1))
    expected_soft = [
        float(np.sum(weights * x_centers) / weights.sum() / 32),
        float(np.sum(weights * y_centers) / weights.sum() / 32),
    ]
    expected_positions = {
        "hard": [3.5 / 32, 10.5 / 32],
        "soft": expected_soft,
        "uniform": [7 / 64, 21 / 64],
    }
    expected_errors = {
        arm: hypot((xy[0] - reference_xy[0]) * 1280, (xy[1] - reference_xy[1]) * 720)
        / hypot(1280, 720)
        for arm, xy in expected_positions.items()
    }
    assert row["positions"]["soft"] == pytest.approx(expected_soft, abs=1e-7)
    assert row["cells"] == {"hard": 16, "soft": 17, "uniform": 16}
    assert row["reference_in_window_hull"] is True
    assert row["normalized_native_error"] == pytest.approx(expected_errors, abs=1e-7)
    assert row["normalized_native_error"]["soft"] < row["normalized_native_error"]["hard"]


def _summary_rows(*, group_reversal=False):
    rows = []
    group_pairs = [("a", "b"), ("a", "c"), ("b", "c")]
    for source in comparison.SOURCES:
        for direction in comparison.DIRECTIONS:
            for index, groups in enumerate(group_pairs):
                soft_cell = 0
                hard_cell = uniform_cell = 1
                if group_reversal and source == "foe_carpaths" and direction == "A_TO_B" and index == 2:
                    soft_cell = 1
                    hard_cell = uniform_cell = 0
                rows.append({
                    "pair_id": f"{source}-{direction}-{index}", "source": source,
                    "direction": direction, "landmark": "withers", "groups": list(groups),
                    "reference_cell": 0,
                    "cells": {"soft": soft_cell, "hard": hard_cell, "uniform": uniform_cell},
                    "reference_in_window_hull": False,
                    "normalized_native_error": {"soft": 0.1, "hard": 0.2, "uniform": 0.3},
                })
    return rows


def test_window_summary_requires_gain_without_group_reversal_and_keeps_hull_denominator():
    status, strata = comparison.summarize_window(_summary_rows())

    assert status == "ADVANCE_DEVELOPMENT_CANDIDATE"
    selected = next(s for s in strata if (s["source"], s["direction"]) == ("foe_carpaths", "A_TO_B"))
    assert selected["queries"] == 3
    assert selected["reference_in_window_hull"] == 0
    assert selected["hits"] == {"soft": 3, "hard": 0, "uniform": 0}
    assert all(record["queries"] == 1 for record in selected["leave_one_group_out"].values())

    reversed_status, reversed_strata = comparison.summarize_window(_summary_rows(group_reversal=True))
    assert reversed_status == "NO_CONSISTENT_DEVELOPMENT_GAIN"
    reversed_selected = next(
        s for s in reversed_strata if (s["source"], s["direction"]) == ("foe_carpaths", "A_TO_B")
    )
    assert reversed_selected["hits"]["soft"] == 2
    assert reversed_selected["hits"]["hard"] == 1
    assert reversed_selected["leave_one_group_out"]["a"]["hits"]["soft"] == 0
    assert reversed_selected["leave_one_group_out"]["a"]["hits"]["hard"] == 1


def _window_plan(*, implementation_sha256=None, query_count=0):
    root = Path(comparison.__file__).resolve().parents[3]
    source_paths = [root / name for name in (
        "scripts/check_saved_fine_grid.py",
        "src/pferi/data/saved_fine_grid_comparison.py",
        "src/pferi/saved_fine_grid_scoring.py",
        "src/pferi/data/saved_point_comparison.py",
        "src/pferi/saved_point_scoring.py",
        "src/pferi/data/core.py",
    )]
    hashes = implementation_sha256 or {str(path): comparison.sha256_file(path) for path in source_paths}
    manifest = {}
    return {
        "schema_version": "pferi.window_point_plan.1", "status": "PREPARED",
        "config": comparison.WINDOW_CONFIG,
        "config_sha256": comparison.digest(comparison.WINDOW_CONFIG),
        "input_manifest": manifest, "input_manifest_sha256": comparison.digest(manifest),
        "implementation_sha256": hashes, "queries": [], "query_count": query_count,
        "eligible_pair_count": 0,
    }


def test_window_compare_rejects_stale_implementation_before_scoring(monkeypatch, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_window_plan(implementation_sha256={
        path: "stale" for path in _window_plan()["implementation_sha256"]
    })))
    monkeypatch.setattr(comparison, "WINDOW_PLAN", plan_path)
    monkeypatch.setattr(comparison, "_score_window_query", lambda *args: pytest.fail("scoring ran"))

    with pytest.raises(ValueError, match="implementation differs"):
        comparison.compare_window({})


def test_window_compare_rejects_changed_query_count_before_scoring(monkeypatch, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_window_plan(query_count=1)))
    monkeypatch.setattr(comparison, "WINDOW_PLAN", plan_path)
    monkeypatch.setattr(comparison, "_context", lambda inputs: {})
    monkeypatch.setattr(comparison, "_window_queries", lambda context, inputs: [])
    monkeypatch.setattr(comparison, "normalize_grid", lambda *args: pytest.fail("normalization ran"))
    monkeypatch.setattr(comparison, "_score_window_query", lambda *args: pytest.fail("scoring ran"))

    with pytest.raises(ValueError, match="full reference cohort differs"):
        comparison.compare_window({})


def test_window_compare_scores_valid_synthetic_plan(monkeypatch, tmp_path):
    plan_path = tmp_path / "plan.json"
    query = {
        "pair_id": "pair-1", "source": "foe_carpaths", "direction": "A_TO_B",
        "landmark": "withers", "image_ids": ["source", "target"], "groups": ["a", "b"],
        "source_token": 0, "fine_token": 0, "fine_parent_cell": 0,
        "reference_xy": [0.5 / 32, 0.5 / 32], "reference_cell": 0,
        "target_size": [1280, 720],
    }
    plan = _window_plan(query_count=1)
    plan.update(queries=[query], eligible_pair_count=1)
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr(comparison, "WINDOW_PLAN", plan_path)
    source = np.zeros((1024, 384), dtype=np.float32)
    source[:, 0] = 1
    target = np.zeros_like(source)
    target[:, 1] = 1
    target[0] = source[0]
    grids = [object(), object()]
    monkeypatch.setattr(comparison, "_context", lambda inputs: {
        "raw_ids": ["source", "target"], "tokens": grids,
    })
    monkeypatch.setattr(comparison, "_window_queries", lambda context, inputs: [query])
    monkeypatch.setattr(comparison, "normalize_grid", lambda grid: source if grid is grids[0] else target)

    result = comparison.compare_window({})

    assert result["query_count"] == 1
    assert result["status"] == "INCONCLUSIVE"
    assert result["rows"][0]["cells"] == {"hard": 0, "soft": 0, "uniform": 0}
    assert result["rows"][0]["reference_in_window_hull"] is True
