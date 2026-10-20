"""Evaluation for saved predictions from the frozen legacy-rating probe."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping

from pferi.data.legacy import NUMERIC_FIELDS


SCHEMA_VERSION = "pferi.legacy_probe_predictions.1"
METHODS = ("evidence", "quality", "constant")
ASSESSORS = ("annotator_a", "annotator_b")
VIEWPOINT_LABELS = ("incompatible", "partial", "compatible")
IDENTITY_CLASSES = ("SAME", "DIFF", "UNKNOWN")
_STATUSES = ("PREDICTED", "TECHNICAL_FAILURE", "MISSING_PREDICTION")
_TARGET_STATES = ("OBSERVED", "MISSING_RESPONSE", "TECHNICAL_FAILURE", "MISSING_VALUE")


def _text(value, context):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _finite_number(value):
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _raw_response(response, context):
    if response is None:
        return
    if not isinstance(response, Mapping):
        raise ValueError(f"{context} must be an object or null")
    flag = response.get("technical_problem_flag")
    if not isinstance(flag, str) or flag.strip().lower() not in {"yes", "no"}:
        raise ValueError(f"{context} has an invalid technical_problem_flag")
    flag = flag.strip().lower()
    values = {}
    for field in NUMERIC_FIELDS:
        value = response.get(field)
        if not isinstance(value, str):
            raise ValueError(f"{context} field {field!r} must be a string")
        if value.strip():
            try:
                number = float(value)
            except ValueError as error:
                raise ValueError(f"{context} field {field!r} is not numeric") from error
            if not math.isfinite(number) or not 0 <= number <= 1:
                raise ValueError(f"{context} field {field!r} must be finite and in [0, 1]")
            values[field] = value
        else:
            values[field] = ""
    viewpoint = response.get("viewpoint_compatibility_class")
    if not isinstance(viewpoint, str):
        raise ValueError(f"{context} has an invalid viewpoint_compatibility_class")
    if viewpoint.strip() and viewpoint not in (*VIEWPOINT_LABELS, "unknown"):
        raise ValueError(f"{context} has an invalid viewpoint_compatibility_class")
    if flag == "yes" and (any(values.values()) or viewpoint.strip()):
        raise ValueError(f"{context} has targets despite a technical problem")


def _validate_document(document):
    if not isinstance(document, Mapping):
        raise ValueError("prediction document must be an object")
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    cases = document.get("cases")
    if not isinstance(cases, Mapping) or not cases:
        raise ValueError("cases must be a non-empty object")
    for pair_id, case in cases.items():
        _text(pair_id, "pair_id")
        if not isinstance(case, Mapping):
            raise ValueError(f"case {pair_id!r} must be an object")
        _text(case.get("fold"), f"case {pair_id!r} fold")
        _text(case.get("annotation_packet_id"), f"case {pair_id!r} annotation_packet_id")
        if case.get("identity_class") not in IDENTITY_CLASSES:
            raise ValueError(f"case {pair_id!r} has an invalid identity_class")
        sources = case.get("sources")
        if not isinstance(sources, list) or any(not isinstance(s, str) or not s.strip() for s in sources):
            raise ValueError(f"case {pair_id!r} sources must be a list of non-empty strings")
        if len(sources) != len(set(sources)):
            raise ValueError(f"case {pair_id!r} has duplicate sources")
        raw = case.get("raw_annotations")
        if not isinstance(raw, Mapping) or set(raw) != set(ASSESSORS):
            raise ValueError(f"case {pair_id!r} must contain both raw assessor records")
        for assessor in ASSESSORS:
            _raw_response(raw[assessor], f"case {pair_id!r} {assessor}")

    if not isinstance(document.get("run_status"), str) or document["run_status"] not in {"COMPLETED", "INCOMPLETE"}:
        raise ValueError("run_status must be COMPLETED or INCOMPLETE")
    predictions = document.get("predictions")
    if not isinstance(predictions, list):
        raise ValueError("predictions must be a list")
    by_pair_method = {}
    required = {"pair_id", "method", "status", "fractions", "viewpoint_probabilities", "failure_reason"}
    for row in predictions:
        if not isinstance(row, Mapping) or set(row) != required:
            raise ValueError("each prediction must have exactly the saved prediction fields")
        pair_id, method = row["pair_id"], row["method"]
        _text(pair_id, "prediction pair_id")
        if pair_id not in cases:
            raise ValueError(f"prediction has unknown pair_id {pair_id!r}")
        if method not in METHODS:
            raise ValueError(f"prediction has unknown method {method!r}")
        key = (pair_id, method)
        if key in by_pair_method:
            raise ValueError(f"duplicate prediction for pair {pair_id!r} and method {method!r}")
        status = row["status"]
        if status == "PREDICTED":
            fractions = row["fractions"]
            probabilities = row["viewpoint_probabilities"]
            if row["failure_reason"] is not None:
                raise ValueError("predicted records cannot have a failure_reason")
            if not isinstance(fractions, list) or len(fractions) != len(NUMERIC_FIELDS):
                raise ValueError("predicted records need five fractions")
            for value in fractions:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not _finite_number(value) or not 0 <= value <= 1:
                    raise ValueError("predicted fractions must be finite numbers in [0, 1]")
            if not isinstance(probabilities, list) or len(probabilities) != len(VIEWPOINT_LABELS):
                raise ValueError("predicted records need three viewpoint probabilities")
            if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not _finite_number(p) or p < 0 for p in probabilities):
                raise ValueError("viewpoint probabilities must be finite non-negative numbers")
            try:
                probability_sum = math.fsum(probabilities)
            except OverflowError as error:
                raise ValueError("viewpoint probabilities must sum to one within float32 tolerance") from error
            if not math.isclose(probability_sum, 1.0, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError("viewpoint probabilities must sum to one within float32 tolerance")
        elif status == "TECHNICAL_FAILURE":
            if row["fractions"] is not None or row["viewpoint_probabilities"] is not None:
                raise ValueError("technical failure records cannot contain numeric predictions")
            if row["failure_reason"] is not None:
                _text(row["failure_reason"], "failure_reason")
        else:
            raise ValueError(f"prediction has invalid status {status!r}")
        by_pair_method[key] = dict(row)

    for pair_id in cases:
        for method in METHODS:
            by_pair_method.setdefault((pair_id, method), {
                "pair_id": pair_id, "method": method, "status": "MISSING_PREDICTION",
                "fractions": None, "viewpoint_probabilities": None,
                "failure_reason": "MISSING_PREDICTION",
            })
    return cases, by_pair_method, document["run_status"]


def _target_state(response, field, *, viewpoint=False):
    if response is None:
        return "MISSING_RESPONSE"
    if response["technical_problem_flag"].strip().lower() == "yes":
        return "TECHNICAL_FAILURE"
    value = response["viewpoint_compatibility_class"] if viewpoint else response[field]
    if not value.strip():
        return "MISSING_VALUE"
    if viewpoint and value.strip() == "unknown":
        return "EXPLICIT_UNKNOWN"
    return "OBSERVED"


def _metrics(entries, assessor):
    status_counts = Counter(row["status"] for _, row in entries)
    failure_reasons = Counter(
        row["failure_reason"] or "UNSPECIFIED"
        for _, row in entries if row["status"] != "PREDICTED"
    )
    fraction_status = {field: Counter() for field in NUMERIC_FIELDS}
    viewpoint_status = Counter()
    field_errors = {field: [] for field in NUMERIC_FIELDS}
    confusion = [[0] * len(VIEWPOINT_LABELS) for _ in VIEWPOINT_LABELS]
    view_errors, log_losses, zero_count = [], [], 0
    for case, prediction in entries:
        response = case["raw_annotations"][assessor]
        for index, field in enumerate(NUMERIC_FIELDS):
            target_state = _target_state(response, field)
            fraction_status[field][target_state] += 1
            if target_state == "OBSERVED" and prediction["status"] == "PREDICTED":
                field_errors[field].append(abs(prediction["fractions"][index] - float(response[field])))
        view_state = _target_state(response, "", viewpoint=True)
        viewpoint_status[view_state] += 1
        if view_state == "OBSERVED" and prediction["status"] == "PREDICTED":
            truth = VIEWPOINT_LABELS.index(response["viewpoint_compatibility_class"].strip())
            probabilities = prediction["viewpoint_probabilities"]
            guess = max(range(len(probabilities)), key=probabilities.__getitem__)
            confusion[truth][guess] += 1
            view_errors.append(abs(truth - guess))
            if probabilities[truth] == 0:
                zero_count += 1
            else:
                log_losses.append(-math.log(probabilities[truth]))

    fields = {}
    for field, errors in field_errors.items():
        fields[field] = {"n": len(errors), "mae": math.fsum(errors) / len(errors) if errors else None,
                         "status": "SUPPORTED" if errors else "NO_SUPPORT"}
    supported_maes = [value["mae"] for value in fields.values() if value["mae"] is not None]
    macro_supported = len(supported_maes) == len(NUMERIC_FIELDS)
    view_n = sum(map(sum, confusion))
    log_status = ("NO_SUPPORT" if view_n == 0 else
                  "INFINITE_ZERO_PROBABILITY" if zero_count else "SUPPORTED")
    return {
        "admitted_pair_count": len(entries),
        "prediction_status_counts": {status: status_counts[status] for status in _STATUSES},
        "failure_reason_counts": dict(sorted(failure_reasons.items())),
        "success_count": status_counts["PREDICTED"],
        "failure_count": status_counts["TECHNICAL_FAILURE"] + status_counts["MISSING_PREDICTION"],
        "fraction_fields": fields,
        "macro_mae": math.fsum(supported_maes) / len(NUMERIC_FIELDS) if macro_supported else None,
        "macro_mae_status": "SUPPORTED" if macro_supported else "NO_SUPPORT",
        "fraction_target_status_counts": {
            field: {state: fraction_status[field][state] for state in _TARGET_STATES}
            for field in NUMERIC_FIELDS
        },
        "viewpoint_target_status_counts": {
            **{state: viewpoint_status[state] for state in _TARGET_STATES},
            "EXPLICIT_UNKNOWN": viewpoint_status["EXPLICIT_UNKNOWN"],
        },
        "viewpoint": {
            "labels": list(VIEWPOINT_LABELS), "n": view_n,
            "confusion_matrix": confusion,
            "accuracy": sum(confusion[i][i] for i in range(len(confusion))) / view_n if view_n else None,
            "ordinal_mae": math.fsum(view_errors) / view_n if view_n else None,
            "log_loss": {
                "value": None if not view_n or zero_count else math.fsum(log_losses) / view_n,
                "status": log_status, "zero_probability_count": zero_count,
            },
        },
    }


def _fold_ranges(by_fold):
    def range_for(values):
        supported = [value for value in values if value is not None]
        return {"min": min(supported) if supported else None,
                "max": max(supported) if supported else None,
                "supported_fold_count": len(supported),
                "status": "SUPPORTED" if supported else "NO_SUPPORT"}

    view_range = range_for([
        row["viewpoint"]["log_loss"]["value"] for row in by_fold.values()
        if row["viewpoint"]["log_loss"]["status"] == "SUPPORTED"
    ])
    infinite_folds = sum(
        row["viewpoint"]["log_loss"]["status"] == "INFINITE_ZERO_PROBABILITY"
        for row in by_fold.values()
    )
    if infinite_folds:
        view_range["status"] = "INFINITE_ZERO_PROBABILITY"
    view_range["infinite_fold_count"] = infinite_folds
    return {
        "macro_mae": range_for([row["macro_mae"] for row in by_fold.values()]),
        "fraction_field_mae": {
            field: range_for([row["fraction_fields"][field]["mae"] for row in by_fold.values()])
            for field in NUMERIC_FIELDS
        },
        "viewpoint_log_loss": view_range,
        "interpretation": "DESCRIPTIVE_MIN_MAX_NOT_CONFIDENCE_INTERVAL",
    }


def _comparison(metrics, metric_path, rule):
    def get(method):
        current = metrics[method]
        for key in metric_path:
            current = current[key]
        if isinstance(current, Mapping):
            return current.get("value"), current.get("status")
        if metric_path[-1] == "macro_mae":
            return current, metrics[method].get("macro_mae_status")
        return current, "SUPPORTED" if current is not None else "NO_SUPPORT"

    values, numeric = {}, {}
    for method in METHODS:
        value, status = get(method)
        values[method] = {"value": value, "status": status}
        numeric[method] = math.inf if status == "INFINITE_ZERO_PROBABILITY" else value
    conditions = {}
    for control in ("quality", "constant"):
        if any(values[method]["status"] == "NO_SUPPORT" for method in METHODS):
            conditions[control] = None
        else:
            conditions[control] = (numeric["evidence"] < numeric[control]
                                   if rule == "LESS_THAN" else numeric["evidence"] <= numeric[control])
    return {"rule": rule, "values": values, "conditions": conditions,
            "passes_both_controls": None if None in conditions.values() else all(conditions.values())}


def evaluate_legacy_predictions(document: dict) -> dict:
    """Summarize saved probe predictions without loading a model or writing files."""
    cases, predictions, run_status = _validate_document(document)
    output_methods, comparisons = {}, {}
    for method in METHODS:
        method_output = {"assessors": {}}
        for assessor in ASSESSORS:
            rows = [(case, predictions[(pair_id, method)]) for pair_id, case in cases.items()]
            folds = sorted({case["fold"] for case in cases.values()})
            identities = sorted({case["identity_class"] for case in cases.values()})
            sources = sorted({source for case in cases.values() for source in case["sources"]})
            by_fold = {key: _metrics([(c, p) for c, p in rows if c["fold"] == key], assessor) for key in folds}
            by_identity = {key: _metrics([(c, p) for c, p in rows if c["identity_class"] == key], assessor) for key in identities}
            by_source = {key: _metrics([(c, p) for c, p in rows if key in c["sources"]], assessor) for key in sources}
            summary = _metrics(rows, assessor)
            summary.update({"by_fold": by_fold, "by_identity_class": by_identity,
                            "by_source": by_source, "fold_ranges": _fold_ranges(by_fold)})
            method_output["assessors"][assessor] = summary
        output_methods[method] = method_output

    for assessor in ASSESSORS:
        comparisons[assessor] = {}
        for key, classes, path, rule in (
            ("overall_macro_mae", None, ("macro_mae",), "LESS_THAN"),
            ("same_macro_mae", "SAME", ("macro_mae",), "NO_GREATER_THAN"),
            ("diff_macro_mae", "DIFF", ("macro_mae",), "NO_GREATER_THAN"),
            ("overall_viewpoint_log_loss", None, ("viewpoint", "log_loss"), "NO_GREATER_THAN"),
        ):
            chosen = {}
            for method in METHODS:
                summary = output_methods[method]["assessors"][assessor]
                chosen[method] = summary if classes is None else summary["by_identity_class"].get(classes, _metrics([], assessor))
            comparisons[assessor][key] = _comparison(chosen, path, rule)

    full_success = {
        method: sum(predictions[(pair_id, method)]["status"] == "PREDICTED" for pair_id in cases)
        for method in METHODS
    }
    incomplete = run_status != "COMPLETED" or any(count != len(cases) for count in full_success.values())
    conditions = [item["passes_both_controls"] for assessor in comparisons.values() for item in assessor.values()]
    if incomplete:
        decision_status = "INCOMPLETE"
    elif any(value is None for value in conditions):
        decision_status = "INCONCLUSIVE_SUPPORT"
    elif all(conditions):
        decision_status = "PROMISING_EXPLORATORY"
    else:
        decision_status = "NO_ADVANCE_UNDER_FIXED_PROBE"
    return {
        "schema_version": "pferi.legacy_probe_evaluation.1",
        "scientific_status": "EXPLORATORY_LEGACY_RATING_PROBE_ONLY",
        "overall_aggregation": "POOLED_DISTINCT_CASES",
        "source_strata_may_overlap": True,
        "source_strata_note": "A case with multiple sources appears in each matching source stratum; counts are non-additive.",
        "r_acceptance": None,
        "run_status": run_status,
        "method_success_counts": full_success,
        "methods": output_methods,
        "comparisons": comparisons,
        "decision": {"status": decision_status, "conditions": comparisons,
                     "full_success_required": len(cases),
                     "incomplete_methods": [method for method, count in full_success.items()
                                            if count != len(cases)]},
    }
