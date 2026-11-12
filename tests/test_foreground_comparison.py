import importlib.util
import json
import sys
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


def _foreground_query(*, source="foe_carpaths", direction="A_TO_B", groups=None,
                      fine_cell=0, fine_masked_cell=1):
    return {
        "pair_id": "pair", "pair_index": 0, "image_ids": ["source", "target"],
        "source": source, "direction": direction, "landmark": "withers",
        "groups": groups or ["a", "b"], "reference_cell": 7,
        "source_cell": 0, "source_token": 0, "reference_token": 0,
        "reference_fine_allowed": True, "reference_coarse_allowed": True,
        "coarse_cell": 0, "coarse_masked_cell": 0,
        "fine_parent_cell": fine_cell, "fine_masked_parent_cell": fine_masked_cell,
    }


def test_default_cli_keeps_saved_comparison_output_and_no_overwrite(monkeypatch, tmp_path):
    output = tmp_path / "saved_fine_grid_comparison" / "report.json"
    monkeypatch.setattr(cli, "OUTPUT", output)
    calls = []

    def compare(inputs):
        calls.append(inputs.copy())
        return {"status": "COMPLETED", "accounting": {"fit_pairs": 1}}

    monkeypatch.setattr(cli.comparison, "compare", compare)
    _run_cli(monkeypatch, [])

    cli.main()

    report = json.loads(output.read_text())
    assert calls == [{}]
    assert report["schema_version"] == "pferi.saved_fine_grid_comparison_report.1"
    assert report["config"] == comparison.CONFIG
    assert report["status"] == "COMPLETED"
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        cli.main()
    assert calls == [{}]
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--prepare-foreground", "--run-foreground"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert calls == [{}]


@pytest.mark.parametrize("mode", ["--prepare-foreground", "--run-foreground"])
def test_foreground_cli_uses_fixed_paths_config_and_provenance(monkeypatch, tmp_path, mode):
    plan_path = tmp_path / "foreground_point_comparison" / "plan.json"
    report_path = tmp_path / "foreground_point_comparison" / "report.json"
    monkeypatch.setattr(cli.comparison, "FOREGROUND_PLAN", plan_path)
    monkeypatch.setattr(cli, "FOREGROUND_REPORT", report_path)
    calls = []

    def operation(inputs):
        calls.append(inputs)
        inputs["synthetic-input"] = "sha256"
        status = "PREPARED" if mode == "--prepare-foreground" else "REPAIR_REQUIRED"
        return {"status": status, "query_count": 2}

    method = "prepare_foreground" if mode == "--prepare-foreground" else "compare_foreground"
    monkeypatch.setattr(cli.comparison, method, operation)
    _run_cli(monkeypatch, [mode])

    if mode == "--run-foreground":
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 1
    else:
        cli.main()

    output = plan_path if mode == "--prepare-foreground" else report_path
    report = json.loads(output.read_text())
    expected_schema = ("pferi.foreground_point_plan.1" if mode == "--prepare-foreground"
                      else "pferi.foreground_point_report.1")
    assert len(calls) == 1
    assert report["schema_version"] == expected_schema
    assert report["status"] == ("PREPARED" if mode == "--prepare-foreground" else "REPAIR_REQUIRED")
    assert report["config"] == comparison.FOREGROUND_CONFIG
    assert report["config_sha256"] == comparison.digest(comparison.FOREGROUND_CONFIG)
    assert report["input_manifest"] == {"synthetic-input": "sha256"}
    assert str(Path(cli.mask_qa_qa.__file__)) in report["implementation_sha256"]
    assert str(Path(cli.core.__file__)) in report["implementation_sha256"]


def test_compare_foreground_rejects_excluded_references_before_prediction(
    monkeypatch, tmp_path,
):
    query = _foreground_query(fine_cell=0, fine_masked_cell=None)
    query["reference_fine_allowed"] = False
    query["reference_coarse_allowed"] = False
    empty_candidates = {
        "source": {"coarse": np.ones(64, dtype=bool), "fine": np.ones(1024, dtype=bool)},
        "target": {"coarse": np.zeros(64, dtype=bool), "fine": np.zeros(1024, dtype=bool)},
    }
    plan = {
        "schema_version": "pferi.foreground_point_plan.1", "status": "PREPARED",
        "config": comparison.FOREGROUND_CONFIG,
        "config_sha256": comparison.digest(comparison.FOREGROUND_CONFIG),
        "input_manifest": {}, "input_manifest_sha256": comparison.digest({}),
        "implementation_sha256": {"fixture.py": "fixture-hash"}, "queries": [query],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr(comparison, "FOREGROUND_PLAN", plan_path)
    monkeypatch.setattr(comparison, "sha256_file", lambda path: "fixture-hash")
    monkeypatch.setattr(comparison, "_context", lambda inputs: {
        "costs": np.ones((1, 64, 64)), "tokens": [object(), object()],
        "raw_ids": ["source", "target"],
    })
    monkeypatch.setattr(comparison, "_foreground_queries", lambda context: ([query], empty_candidates))
    monkeypatch.setattr(comparison, "normalize_grid", lambda tokens: tokens)
    def prediction_must_not_run(*args, **kwargs):
        raise AssertionError("excluded reference reached prediction")

    monkeypatch.setattr(comparison, "fine_prediction", prediction_must_not_run)
    with pytest.raises(ValueError, match="excludes references"):
        comparison.compare_foreground({})


def test_foreground_summary_keeps_unavailable_predictions_in_denominator():
    row = _foreground_query(fine_masked_cell=None)
    row["coarse_masked_cell"] = None
    row["reference_fine_allowed"] = False
    status, strata = comparison.summarize_foreground([row])
    assert status == "REPAIR_REQUIRED"
    stratum = next(s for s in strata if (s["source"], s["direction"]) == ("foe_carpaths", "A_TO_B"))
    assert stratum["queries"] == 1
    assert stratum["coarse"]["unavailable"] == 1
    assert stratum["fine"]["unavailable"] == 1


def test_foreground_group_omission_reversal_prevents_advance():
    rows = []
    for source in comparison.SOURCES:
        for direction in comparison.DIRECTIONS:
            for groups in (["a", "b"], ["a", "c"], ["b", "c"]):
                selected = (source, direction) == ("foe_carpaths", "A_TO_B")
                reversal = selected and groups == ["b", "c"]
                rows.append(_foreground_query(
                    source=source, direction=direction, groups=groups,
                    fine_cell=7 if reversal else 0,
                    fine_masked_cell=0 if reversal else 7,
                ))

    status, strata = comparison.summarize_foreground(rows)

    assert status == "NO_CONSISTENT_DEVELOPMENT_GAIN"
    selected = next(s for s in strata if (s["source"], s["direction"]) == ("foe_carpaths", "A_TO_B"))
    assert selected["fine"]["net_hits"] == 1
    assert selected["leave_one_group_out"]["a"]["fine"]["net_hits"] == -1
