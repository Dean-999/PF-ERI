import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pferi.data.legacy import NUMERIC_FIELDS
from pferi.evaluation import METHODS, VIEWPOINT_LABELS, evaluate_legacy_predictions


def _raw(value, viewpoint="compatible", *, technical=False, missing_fields=()):
    return {
        **{field: "" if technical or field in missing_fields else str(value) for field in NUMERIC_FIELDS},
        "viewpoint_compatibility_class": "" if technical else viewpoint,
        "technical_problem_flag": "yes" if technical else "no",
    }


def _case(index, *, fold="fold-1", identity="SAME", sources=None, a=0.1, b=0.2, viewpoint="compatible"):
    return {
        "fold": fold,
        "annotation_packet_id": f"packet-{index}",
        "identity_class": identity,
        "sources": sources or ["source-a"],
        "raw_annotations": {
            "annotator_a": _raw(a, viewpoint),
            "annotator_b": _raw(b, viewpoint),
        },
    }


def _prediction(pair_id, method, *, fractions=None, truth="compatible", confidence=None):
    if fractions is None:
        fractions = {"evidence": 0.15, "quality": 0.5, "constant": 0.7}[method]
    if confidence is None:
        confidence = 0.8 if method == "evidence" else 1 / 3
    probabilities = [(1 - confidence) / 2] * len(VIEWPOINT_LABELS)
    probabilities[VIEWPOINT_LABELS.index(truth)] = confidence
    return {
        "pair_id": pair_id,
        "method": method,
        "status": "PREDICTED",
        "fractions": [fractions] * len(NUMERIC_FIELDS),
        "viewpoint_probabilities": probabilities,
        "failure_reason": None,
    }


def _document(cases, predictions, run_status="COMPLETED"):
    return {
        "schema_version": "pferi.legacy_probe_predictions.1",
        "cases": cases,
        "predictions": predictions,
        "run_status": run_status,
    }


def _complete_document(*, evidence=0.15, control=0.7):
    cases, predictions = {}, []
    labels = ("incompatible", "partial", "compatible", "partial")
    for index, (identity, truth) in enumerate(zip(("SAME", "DIFF", "SAME", "DIFF"), labels), 1):
        pair_id = f"pair-{index}"
        cases[pair_id] = _case(index, identity=identity, viewpoint=truth)
        for method in METHODS:
            value = evidence if method == "evidence" else control
            pred = _prediction(pair_id, method, fractions=value, truth=truth)
            predictions.append(pred)
    return _document(cases, predictions)


def test_pools_oof_pairs_and_keeps_assessor_metrics_separate():
    cases, predictions = {}, []
    for index in range(1, 5):
        pair_id = f"pair-{index}"
        cases[pair_id] = _case(
            index, fold="fold-1" if index < 4 else "fold-2",
            identity="SAME" if index % 2 else "DIFF",
            sources=["source-a", "source-b"] if index == 1 else ["source-a"],
            a=0, b=0.2,
        )
        for method in METHODS:
            prediction = _prediction(pair_id, method, truth="compatible")
            if method == "evidence":
                prediction["fractions"] = [0] * 5 if index < 4 else [1] * 5
            predictions.append(prediction)

    report = evaluate_legacy_predictions(_document(cases, predictions))
    evidence = report["methods"]["evidence"]["assessors"]
    assert evidence["annotator_a"]["macro_mae"] == pytest.approx(0.25)
    assert evidence["annotator_b"]["macro_mae"] == pytest.approx(0.35)
    assert evidence["annotator_a"]["by_fold"]["fold-1"]["macro_mae"] == 0
    assert evidence["annotator_a"]["by_fold"]["fold-2"]["macro_mae"] == 1
    assert evidence["annotator_a"]["fold_ranges"]["macro_mae"] == {
        "min": 0, "max": 1, "supported_fold_count": 2, "status": "SUPPORTED",
    }
    assert evidence["annotator_a"]["viewpoint"]["log_loss"]["value"] == pytest.approx(-math.log(0.8))
    assert evidence["annotator_a"]["by_source"]["source-b"]["admitted_pair_count"] == 1
    assert report["overall_aggregation"] == "POOLED_DISTINCT_CASES"
    assert report["source_strata_may_overlap"] is True


def test_macro_mae_weights_five_field_means_equally_when_support_differs():
    cases = {"pair-1": _case(1), "pair-2": _case(2)}
    cases["pair-1"]["raw_annotations"]["annotator_a"] = _raw(0, missing_fields=NUMERIC_FIELDS[1:])
    cases["pair-2"]["raw_annotations"]["annotator_a"] = _raw(0)
    predictions = []
    for pair_id, fractions in (("pair-1", [1] * 5), ("pair-2", [0] * 5)):
        for method in METHODS:
            prediction = _prediction(pair_id, method)
            if method == "evidence":
                prediction["fractions"] = fractions
            predictions.append(prediction)

    report = evaluate_legacy_predictions(_document(cases, predictions))
    metrics = report["methods"]["evidence"]["assessors"]["annotator_a"]
    assert metrics["fraction_fields"][NUMERIC_FIELDS[0]]["mae"] == pytest.approx(0.5)
    assert all(metrics["fraction_fields"][field]["mae"] == 0 for field in NUMERIC_FIELDS[1:])
    assert metrics["macro_mae"] == pytest.approx(0.1)


def test_complete_probe_can_be_promising_for_both_assessors():
    report = evaluate_legacy_predictions(_complete_document())
    assert report["decision"]["status"] == "PROMISING_EXPLORATORY"
    assert report["scientific_status"] == "EXPLORATORY_LEGACY_RATING_PROBE_ONLY"
    assert report["r_acceptance"] is None
    for comparisons in report["comparisons"].values():
        assert all(metric["passes_both_controls"] is True for metric in comparisons.values())


def test_complete_but_worse_evidence_does_not_advance():
    report = evaluate_legacy_predictions(_complete_document(evidence=0.8, control=0.15))
    assert report["decision"]["status"] == "NO_ADVANCE_UNDER_FIXED_PROBE"
    assert report["comparisons"]["annotator_a"]["overall_macro_mae"]["conditions"] == {
        "quality": False, "constant": False,
    }


def test_complete_run_with_unsupported_targets_is_inconclusive():
    cases = {"pair-1": _case(1), "pair-2": _case(2, identity="DIFF")}
    for case in cases.values():
        for assessor in ("annotator_a", "annotator_b"):
            case["raw_annotations"][assessor] = _raw(0, "unknown", missing_fields=NUMERIC_FIELDS)
    predictions = [_prediction(pair_id, method) for pair_id in cases for method in METHODS]
    report = evaluate_legacy_predictions(_document(cases, predictions))
    assert report["decision"]["status"] == "INCONCLUSIVE_SUPPORT"


def test_unknown_missing_technical_zero_probability_and_missing_predictions_stay_visible():
    cases = {
        "missing": _case(1),
        "technical": _case(2),
        "unknown": _case(3),
        "zero": _case(4),
    }
    cases["missing"]["raw_annotations"]["annotator_a"] = None
    cases["technical"]["raw_annotations"]["annotator_a"] = _raw(0, technical=True)
    cases["unknown"]["raw_annotations"]["annotator_a"] = _raw(0, "unknown", missing_fields=NUMERIC_FIELDS)
    cases["zero"]["raw_annotations"]["annotator_a"] = _raw(0, "compatible")
    predictions = []
    for pair_id in cases:
        for method in METHODS:
            pred = _prediction(pair_id, method, truth="compatible")
            if pair_id == "zero" and method == "evidence":
                pred["viewpoint_probabilities"] = [0, 1, 0]
            if pair_id == "unknown" and method == "quality":
                pred = {
                    "pair_id": pair_id, "method": method, "status": "TECHNICAL_FAILURE",
                    "fractions": None, "viewpoint_probabilities": None, "failure_reason": "inference_error",
                }
            if pair_id == "zero" and method == "constant":
                continue
            predictions.append(pred)

    report = evaluate_legacy_predictions(_document(cases, predictions))
    a = report["methods"]["evidence"]["assessors"]["annotator_a"]
    assert a["viewpoint_target_status_counts"] == {
        "OBSERVED": 1, "MISSING_RESPONSE": 1, "TECHNICAL_FAILURE": 1,
        "MISSING_VALUE": 0, "EXPLICIT_UNKNOWN": 1,
    }
    assert a["fraction_target_status_counts"][NUMERIC_FIELDS[0]]["MISSING_RESPONSE"] == 1
    assert a["fraction_target_status_counts"][NUMERIC_FIELDS[0]]["TECHNICAL_FAILURE"] == 1
    assert a["fraction_target_status_counts"][NUMERIC_FIELDS[0]]["MISSING_VALUE"] == 1
    assert a["viewpoint"]["log_loss"] == {
        "value": None, "status": "INFINITE_ZERO_PROBABILITY", "zero_probability_count": 1,
    }
    assert report["methods"]["quality"]["assessors"]["annotator_a"]["failure_count"] == 1
    assert report["methods"]["constant"]["assessors"]["annotator_a"]["prediction_status_counts"]["MISSING_PREDICTION"] == 1
    assert report["decision"]["status"] == "INCOMPLETE"


@pytest.mark.parametrize("mutate", [
    lambda row: row.update(viewpoint_probabilities=[0.2, 0.2, 0.2]),
    lambda row: row.update(viewpoint_probabilities=[1e308, 1e308, 1e308]),
    lambda row: row.update(status="TECHNICAL_FAILURE", failure_reason="broken"),
    lambda row: row.update(fractions=[0, 0, 0, 0, float("nan")]),
    lambda row: row.update(fractions=[0, 0, 0, 0, 1.01]),
])
def test_rejects_malformed_predictions(mutate):
    doc = _complete_document()
    mutate(doc["predictions"][0])
    with pytest.raises(ValueError):
        evaluate_legacy_predictions(doc)


def test_rejects_duplicate_and_unknown_predictions():
    doc = _complete_document()
    doc["predictions"].append(dict(doc["predictions"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_legacy_predictions(doc)
    doc = _complete_document()
    doc["predictions"][0]["pair_id"] = "not-a-case"
    with pytest.raises(ValueError, match="unknown pair_id"):
        evaluate_legacy_predictions(doc)


def test_reporter_runs_without_torch_or_model_imports():
    script = '''
import builtins

original_import = builtins.__import__
forbidden = ("torch", "torchvision", "transformers", "timm", "pferi.matcher", "pferi.evidence", "pferi.legacy_probe")
def guarded_import(name, *args, **kwargs):
    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
        raise AssertionError(f"unexpected model import: {name}")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import

from pferi.data.legacy import NUMERIC_FIELDS
from pferi.evaluation import evaluate_legacy_predictions
case = {
    "fold": "fold-1", "annotation_packet_id": "packet-1", "identity_class": "SAME",
    "sources": ["source-a"],
    "raw_annotations": {
        annotator: {**{field: "0.1" for field in NUMERIC_FIELDS},
                    "viewpoint_compatibility_class": "compatible", "technical_problem_flag": "no"}
        for annotator in ("annotator_a", "annotator_b")
    },
}
predictions = [
    {"pair_id": "pair-1", "method": method, "status": "PREDICTED",
     "fractions": [0.1] * 5, "viewpoint_probabilities": [0.1, 0.1, 0.8], "failure_reason": None}
    for method in ("evidence", "quality", "constant")
]
report = evaluate_legacy_predictions({
    "schema_version": "pferi.legacy_probe_predictions.1", "cases": {"pair-1": case},
    "predictions": predictions, "run_status": "COMPLETED",
})
assert report["method_success_counts"] == {"evidence": 1, "quality": 1, "constant": 1}
'''
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-c", script], cwd=root, env=env, check=True)
