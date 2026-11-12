"""Pure numerical core for the fixed score-anchored relation screen."""

from __future__ import annotations

import hashlib
import json
import math
import time
from fractions import Fraction

import numpy as np
import torch

from . import risk, spatial_risk


ARM_ORDER = ("S", "C", "G", "R")
L2 = 0.001
_COVERAGES = (("0.25", Fraction(1, 4)), ("0.5", Fraction(1, 2)),
              ("0.75", Fraction(3, 4)))
_OPTIMIZER_STEPS = 200
_OPTIMIZER_EVALUATIONS = 1000
_SEED = 20261030


class OptimizationInconclusive(RuntimeError):
    """A requested fit did not satisfy its frozen numerical checks."""


def _numeric_matrix(value, name: str, columns: int | None = None) -> np.ndarray:
    array = risk._numeric_array(value, name, dimensions=2).astype(np.float64, copy=False)
    if (columns is not None and array.shape[1] != columns) or not len(array):
        expected = f" with {columns} columns" if columns is not None else ""
        raise ValueError(f"{name} must be a nonempty matrix{expected}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _numeric_vector(value, name: str, count: int) -> np.ndarray:
    array = risk._numeric_array(value, name, dimensions=1).astype(np.float64, copy=False)
    if len(array) != count or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and match the row count")
    return array


def _training_rows(features, targets, proposals, weights):
    x = _numeric_matrix(features, "features")
    y = risk._binary_vector(targets, "targets", len(x))
    p = risk._binary_vector(proposals, "proposals", len(x))
    w = risk._weights_vector(weights, len(x))
    if set(map(int, p)) != {0, 1}:
        raise ValueError("FIT rows must support both proposal classes")
    if any(set(map(int, y[p == proposal])) != {0, 1} for proposal in (0, 1)):
        raise ValueError("FIT rows must support both error outcomes in each proposal class")
    return x, y, p, w


def _max_seconds(value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise TypeError("max_seconds must be finite and positive")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    return seconds


def _diagnostics(initial, final, gradient, iterations, evaluations, started):
    return {
        "initial_objective": float(initial),
        "final_objective": float(final),
        "gradient_inf_norm": float(gradient),
        "iterations": int(iterations),
        "evaluations": int(evaluations),
        "elapsed_seconds": time.monotonic() - started,
        "elapsed_scope": "INPUT_VALIDATION_STANDARDIZATION_OPTIMIZATION_FINAL_DIAGNOSTICS",
    }


def _check_fit_result(initial, final, gradient, iterations, evaluations):
    if (not all(math.isfinite(float(value)) for value in (initial, final, gradient))
            or final > initial or gradient > 1e-5 or iterations > _OPTIMIZER_STEPS
            or evaluations > _OPTIMIZER_EVALUATIONS):
        raise OptimizationInconclusive(
            "fit failed finite objective, nonincrease, stationarity, or budget checks"
        )


def project_features(shared: np.ndarray, global_gaps: np.ndarray,
                     regional_gaps: np.ndarray) -> dict[str, np.ndarray]:
    """Average the declared endpoint-swap views before separating score and relations."""
    shared_values = _numeric_matrix(shared, "shared", 46)
    global_values = _numeric_matrix(global_gaps, "global_gaps", 2)
    regional_values = _numeric_matrix(regional_gaps, "regional_gaps", 32)
    if len(global_values) != len(shared_values) or len(regional_values) != len(shared_values):
        raise ValueError("shared and gap row counts must match")

    projected_shared = (shared_values * 0.5
                        + spatial_risk.reverse_spatial_scalars(shared_values) * 0.5)
    projected_regional = (regional_values * 0.5
                          + spatial_risk.reverse_regional_gaps(regional_values) * 0.5)
    relations = projected_shared[:, 1:]
    result = {
        "score": projected_shared[:, :1].copy(),
        "C": relations.copy(),
        "G": np.concatenate((relations, global_values), axis=1),
        "R": np.concatenate((relations, projected_regional), axis=1),
    }
    if any(not np.isfinite(value).all() for value in result.values()):
        raise FloatingPointError("projected relation features are outside float64 range")
    return result


def fit_anchor(scores: np.ndarray, targets: np.ndarray, proposals: np.ndarray,
               weights: np.ndarray, *, max_seconds: float = 30) -> dict:
    """Fit and freeze the proposal-specific score-only affine risk anchor."""
    started = time.monotonic()
    seconds = _max_seconds(max_seconds)
    x, y, p, w = _training_rows(scores, targets, proposals, weights)
    if x.shape[1] != 1:
        raise ValueError("scores must have shape (N, 1)")
    remaining = started + seconds - time.monotonic()
    if remaining <= 0:
        raise OptimizationInconclusive("anchor fit exceeded max_seconds before optimization")
    try:
        fitted = risk.fit_risk_head(
            x, y, p, w, ["FIT"] * len(x), hidden_dimension=None,
            steps=_OPTIMIZER_STEPS, learning_rate=1.0, l2=L2, seed=_SEED,
            max_seconds=remaining, optimizer="lbfgs",
        )
    except (TimeoutError, FloatingPointError, RuntimeError) as error:
        raise OptimizationInconclusive(f"anchor fit did not complete: {error}") from error

    model = fitted["model"].network
    coef = model.weight.detach().numpy().copy()
    bias = model.bias.detach().numpy().copy()
    mean = fitted["standardizer"]["mean"].copy()
    scale = fitted["standardizer"]["scale"].copy()
    initial, final = fitted["initial_loss"], fitted["final_loss"]
    gradient = fitted["final_gradient_inf_norm"]
    iterations = fitted["optimizer_iterations"]
    evaluations = fitted["optimizer_evaluations"]
    _check_fit_result(initial, final, gradient, iterations, evaluations)
    if time.monotonic() - started > seconds:
        raise OptimizationInconclusive(f"anchor fit exceeded max_seconds={seconds:g}")
    return {
        "coef": coef,
        "bias": bias,
        "mean": mean,
        "scale": scale,
        "fit": _diagnostics(initial, final, gradient, iterations, evaluations, started),
    }


def _anchor_state(state: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    if not isinstance(state, dict) or set(state) != {"coef", "bias", "mean", "scale", "fit"}:
        raise ValueError("anchor state must contain coef, bias, mean, scale, and fit")
    coef = _numeric_matrix(state["coef"], "anchor coef", 1)
    bias = risk._numeric_array(state["bias"], "anchor bias", dimensions=1).astype(np.float64, copy=False)
    if (coef.shape != (2, 1) or bias.shape != (2,) or not np.isfinite(bias).all()
            or not isinstance(state["fit"], dict)):
        raise ValueError("anchor state dimensions or fit diagnostics are invalid")
    standardizer = {"mean": state["mean"], "scale": state["scale"]}
    risk.transform_features(np.zeros((1, 1), dtype=np.float64), standardizer)
    return coef, bias, standardizer


def predict_anchor(state: dict, scores: np.ndarray, proposals: np.ndarray) -> np.ndarray:
    """Return anchor logits using only its stored FIT moments and coefficients."""
    coef, bias, standardizer = _anchor_state(state)
    x = _numeric_matrix(scores, "scores", 1)
    p = risk._binary_vector(proposals, "proposals", len(x))
    standardized = risk.transform_features(x, standardizer)[:, 0]
    logits = coef[p, 0] * standardized + bias[p]
    if not np.isfinite(logits).all():
        raise FloatingPointError("anchor logits are nonfinite")
    return np.asarray(logits, dtype=np.float64)


def _correction_objective(coef: torch.Tensor, features: torch.Tensor,
                          offsets: torch.Tensor, targets: torch.Tensor,
                          proposals: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    logits = offsets + (features * coef[proposals]).sum(dim=1)
    return risk._loss_from_validated(logits, targets, weights) + 0.5 * L2 * coef.square().sum()


def fit_correction(features: np.ndarray, offsets: np.ndarray, targets: np.ndarray,
                   proposals: np.ndarray, weights: np.ndarray, *,
                   max_seconds: float = 30) -> dict:
    """Fit a proposal-routed linear correction with the anchor as a fixed offset."""
    started = time.monotonic()
    seconds = _max_seconds(max_seconds)
    x, y, p, w = _training_rows(features, targets, proposals, weights)
    o = _numeric_vector(offsets, "offsets", len(x))
    standardizer = risk.fit_standardizer(x, w, ["FIT"] * len(x))
    standardized = risk.transform_features(x, standardizer)
    if time.monotonic() - started >= seconds:
        raise OptimizationInconclusive("correction fit exceeded max_seconds before optimization")

    tensor_x = torch.from_numpy(standardized)
    tensor_o = torch.from_numpy(o)
    tensor_y = torch.from_numpy(y.astype(np.float64, copy=False))
    tensor_p = torch.from_numpy(p.astype(np.int64, copy=False))
    tensor_w = torch.from_numpy(w)
    coef = torch.nn.Parameter(torch.zeros((2, x.shape[1]), dtype=torch.float64, device="cpu"))
    engine = torch.optim.LBFGS(
        [coef], lr=1.0, max_iter=_OPTIMIZER_STEPS, max_eval=_OPTIMIZER_EVALUATIONS,
        tolerance_grad=1e-7, tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )
    deadline = started + seconds
    evaluations = 0

    def check_deadline():
        if time.monotonic() > deadline:
            raise OptimizationInconclusive(f"correction fit exceeded max_seconds={seconds:g}")

    try:
        check_deadline()
        initial = float(_correction_objective(
            coef, tensor_x, tensor_o, tensor_y, tensor_p, tensor_w,
        ).detach())
        if not math.isfinite(initial):
            raise OptimizationInconclusive("correction initial objective is nonfinite")

        def closure():
            nonlocal evaluations
            check_deadline()
            if evaluations >= _OPTIMIZER_EVALUATIONS:
                raise OptimizationInconclusive("correction L-BFGS evaluation budget exhausted")
            engine.zero_grad(set_to_none=True)
            objective = _correction_objective(
                coef, tensor_x, tensor_o, tensor_y, tensor_p, tensor_w,
            )
            if not torch.isfinite(objective):
                raise OptimizationInconclusive("correction objective is nonfinite")
            objective.backward()
            if coef.grad is None or not torch.isfinite(coef.grad).all():
                raise OptimizationInconclusive("correction objective gradient is nonfinite")
            evaluations += 1
            check_deadline()
            return objective

        engine.step(closure)
        iterations = int(engine.state[coef]["n_iter"])
        engine.zero_grad(set_to_none=True)
        final_tensor = _correction_objective(
            coef, tensor_x, tensor_o, tensor_y, tensor_p, tensor_w,
        )
        if not torch.isfinite(final_tensor):
            raise OptimizationInconclusive("correction final objective is nonfinite")
        final = float(final_tensor.detach())
        final_tensor.backward()
        gradient = float(coef.grad.abs().max())
        check_deadline()
    except OptimizationInconclusive:
        raise
    except (RuntimeError, FloatingPointError) as error:
        raise OptimizationInconclusive(f"correction fit did not complete: {error}") from error

    _check_fit_result(initial, final, gradient, iterations, evaluations)
    if time.monotonic() - started > seconds:
        raise OptimizationInconclusive(f"correction fit exceeded max_seconds={seconds:g}")
    coefficients = coef.detach().numpy().copy()
    if not np.isfinite(coefficients).all():
        raise OptimizationInconclusive("correction coefficients are nonfinite")
    return {
        "coef": coefficients,
        "mean": standardizer["mean"].copy(),
        "scale": standardizer["scale"].copy(),
        "fit": _diagnostics(initial, final, gradient, iterations, evaluations, started),
    }


def _correction_state(state: dict) -> tuple[np.ndarray, dict]:
    if not isinstance(state, dict) or set(state) != {"coef", "mean", "scale", "fit"}:
        raise ValueError("correction state must contain coef, mean, scale, and fit")
    coef = _numeric_matrix(state["coef"], "correction coef")
    if coef.shape[0] != 2 or not isinstance(state["fit"], dict):
        raise ValueError("correction state dimensions or fit diagnostics are invalid")
    standardizer = {"mean": state["mean"], "scale": state["scale"]}
    risk.transform_features(np.zeros((1, coef.shape[1]), dtype=np.float64), standardizer)
    return coef, standardizer


def predict_correction(state: dict, features: np.ndarray, offsets: np.ndarray,
                       proposals: np.ndarray) -> np.ndarray:
    """Return fixed-offset logits with no fitted residual intercept."""
    coef, standardizer = _correction_state(state)
    x = _numeric_matrix(features, "features", coef.shape[1])
    o = _numeric_vector(offsets, "offsets", len(x))
    p = risk._binary_vector(proposals, "proposals", len(x))
    standardized = risk.transform_features(x, standardizer)
    logits = o + (standardized * coef[p]).sum(axis=1)
    if not np.isfinite(logits).all():
        raise FloatingPointError("correction logits are nonfinite")
    return np.asarray(logits, dtype=np.float64)


def _string_matrix(value, name: str, columns: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=object)
    if array.ndim != (2 if columns is not None else 1):
        raise ValueError(f"{name} has an invalid number of dimensions")
    if columns is not None and array.shape[1] != columns:
        raise ValueError(f"{name} must have {columns} columns")
    if not len(array) or any(not isinstance(item, str) or not item.strip() for item in array.flat):
        raise ValueError(f"{name} must contain nonblank strings")
    return array


def make_folds(pair_ids, endpoint_groups: np.ndarray, sources, reference_same: np.ndarray,
               *, production: bool = True) -> list[dict]:
    """Build four deterministic source-stratified folds over complete group graphs."""
    if type(production) is not bool:
        raise TypeError("production must be a boolean")
    ids = _string_matrix(pair_ids, "pair_ids")
    endpoints = _string_matrix(endpoint_groups, "endpoint_groups", 2)
    source_values = _string_matrix(sources, "sources")
    n = len(ids)
    if len(endpoints) != n or len(source_values) != n:
        raise ValueError("pair IDs, endpoint groups, and sources must have matching lengths")
    if len(set(ids.tolist())) != n:
        raise ValueError("pair_ids must be unique")
    same = risk._binary_vector(reference_same, "reference_same", n)
    if not np.array_equal(same, (endpoints[:, 0] == endpoints[:, 1]).astype(np.int8)):
        raise ValueError("reference_same must match endpoint group identity")

    sources_sorted = sorted(set(source_values.tolist()))
    groups_by_source = {
        source: sorted(set(endpoints[source_values == source].reshape(-1).tolist()))
        for source in sources_sorted
    }
    group_sources = {}
    for source, groups in groups_by_source.items():
        for group in groups:
            group_sources.setdefault(group, set()).add(source)
    if any(len(group_sources[group]) > 1 for group in group_sources):
        raise ValueError("endpoint groups may not be assigned to multiple sources")
    if production:
        if len(sources_sorted) != 3 or any(len(groups) != 32 for groups in groups_by_source.values()):
            raise ValueError("production FIT must contain three complete 32-group sources")
    elif any(len(groups) < 8 for groups in groups_by_source.values()):
        raise ValueError("each synthetic source must contain at least eight groups")

    for source, groups in groups_by_source.items():
        observed = set()
        rows = np.flatnonzero(source_values == source)
        for row in rows:
            pair = tuple(endpoints[row].tolist())
            if pair in observed:
                raise ValueError(f"source {source!r} repeats a directed group pair")
            observed.add(pair)
        expected = {(left, right) for left in groups for right in groups}
        if observed != expected:
            raise ValueError(f"source {source!r} must contain its complete directed group graph")

    held_out_by_fold = [dict() for _ in range(4)]
    for source in sources_sorted:
        ranked = sorted(
            groups_by_source[source],
            key=lambda group: (
                hashlib.sha256(json.dumps(
                    ["pferi.grouped_relation_cv.1", 20261030, source, group],
                    separators=(",", ":"),
                ).encode()).hexdigest(),
                group,
            ),
        )
        for fold, block in enumerate(np.array_split(np.asarray(ranked, dtype=object), 4)):
            if len(block) < 2:
                raise ValueError("each check fold must contain at least two groups per source")
            held_out_by_fold[fold][source] = set(block.tolist())

    folds = []
    for fold in range(4):
        train_rows, check_rows, excluded_rows = [], [], []
        for row, (source, (left, right)) in enumerate(zip(source_values, endpoints)):
            held = held_out_by_fold[fold][source]
            left_check, right_check = left in held, right in held
            if left_check and right_check:
                check_rows.append(row)
            elif not left_check and not right_check:
                train_rows.append(row)
            else:
                excluded_rows.append(row)
        train = np.asarray(train_rows, dtype=np.int64)
        check = np.asarray(check_rows, dtype=np.int64)
        train_weights = np.asarray([
            len(groups_by_source[source_values[row]]) - len(held_out_by_fold[fold][source_values[row]]) - 1
            if same[row] else 1
            for row in train
        ], dtype=np.float64)
        check_weights = np.asarray([
            len(held_out_by_fold[fold][source_values[row]]) - 1 if same[row] else 1
            for row in check
        ], dtype=np.float64)
        train_same = same[train] == 1
        check_same = same[check] == 1
        train_same_weight = math.fsum(map(float, train_weights[train_same]))
        train_different_weight = math.fsum(map(float, train_weights[~train_same]))
        check_same_weight = math.fsum(map(float, check_weights[check_same]))
        check_different_weight = math.fsum(map(float, check_weights[~check_same]))
        counts = {
            "train_rows": len(train), "check_rows": len(check), "excluded_rows": len(excluded_rows),
            "train_groups": sum(len(groups_by_source[source]) - len(held_out_by_fold[fold][source])
                                for source in sources_sorted),
            "check_groups": sum(len(held_out_by_fold[fold][source]) for source in sources_sorted),
            "train_same_rows": int(train_same.sum()),
            "train_different_rows": int((~train_same).sum()),
            "check_same_rows": int(check_same.sum()),
            "check_different_rows": int((~check_same).sum()),
            "train_same_weight": train_same_weight,
            "train_different_weight": train_different_weight,
            "train_weight_sum": math.fsum((train_same_weight, train_different_weight)),
            "check_same_weight": check_same_weight,
            "check_different_weight": check_different_weight,
            "check_weight_sum": math.fsum((check_same_weight, check_different_weight)),
        }
        held_out_groups = [
            [source, group]
            for source in sources_sorted
            for group in sorted(held_out_by_fold[fold][source])
        ]
        folds.append({
            "fold": fold, "train_rows": train, "check_rows": check,
            "train_weights": train_weights, "check_weights": check_weights,
            "held_out_groups": held_out_groups, "counts": counts,
        })

    if production and any(
            (item["counts"]["train_rows"], item["counts"]["check_rows"],
             item["counts"]["excluded_rows"]) != (1728, 192, 1152)
            for item in folds):
        raise ValueError("production FIT allocation must match frozen row counts")
    return folds


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _exact_risk(logits: np.ndarray, targets: np.ndarray,
                weights: np.ndarray, coverage: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    integer_weights = [int(value) for value in weights]
    if any(value <= 0 or float(integer) != float(value)
           for value, integer in zip(weights, integer_weights)):
        raise ValueError("exact risk aggregation requires positive integer weights")
    total_weight = sum(integer_weights)
    accepted_weight = coverage * total_weight
    previous_weight = 0
    previous_error = 0
    for score in np.unique(logits):
        tied = logits == score
        tie_weight = sum(weight for weight, selected in zip(integer_weights, tied) if selected)
        tie_error = sum(weight for weight, selected, target in
                        zip(integer_weights, tied, targets) if selected and target == 1)
        needed = accepted_weight - previous_weight
        if needed <= tie_weight:
            fraction = needed / tie_weight
            error_mass = Fraction(previous_error) + fraction * tie_error
            return error_mass / accepted_weight, accepted_weight, error_mass
        previous_weight += tie_weight
        previous_error += tie_error
    raise AssertionError("positive coverage must be reached by the final tie")


def _weighted_fold_mean(values: list[float], masses: list[int]) -> float:
    total_mass = math.fsum(map(float, masses))
    magnitude = max(values, default=0.0)
    if magnitude == 0:
        return 0.0
    if math.isinf(magnitude):
        return math.inf
    return magnitude * math.fsum(
        (mass / total_mass) * (value / magnitude)
        for value, mass in zip(values, masses)
    )


def _fold_metrics(fold_rows, fold_weights, keep):
    if keep is None:
        return fold_rows, fold_weights
    selected = keep[fold_rows]
    return fold_rows[selected], fold_weights[selected]


def aggregate_metrics(targets: np.ndarray, proposals: np.ndarray, folds: list[dict],
                      logits: np.ndarray, *, keep: np.ndarray | None = None) -> dict:
    """Aggregate fold-local curves by expected error mass without pooling logits."""
    y = risk._binary_vector(targets, "targets", len(targets), allow_empty=True)
    p = risk._binary_vector(proposals, "proposals", len(y), allow_empty=True)
    n = len(y)
    if not isinstance(logits, np.ndarray) or logits.ndim != 1 or len(logits) != n or logits.dtype.kind not in "iuf":
        raise ValueError("logits must be a numeric vector matching targets")
    z = logits.astype(np.float64, copy=False)
    if not isinstance(folds, list) or len(folds) != 4:
        raise ValueError("folds must contain exactly four fold dictionaries")
    check_union = np.zeros(n, dtype=bool)
    normalized_folds = []
    for expected_fold, item in enumerate(folds):
        required = {"fold", "train_rows", "check_rows", "train_weights", "check_weights",
                    "held_out_groups", "counts"}
        if not isinstance(item, dict) or not required <= item.keys() or item["fold"] != expected_fold:
            raise ValueError("fold dictionaries must be ordered and contain the declared fields")
        rows = item["check_rows"]
        if not isinstance(rows, np.ndarray) or rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise ValueError("fold check_rows must be integer vectors")
        rows = rows.astype(np.int64, copy=False)
        if (np.any(rows < 0) or np.any(rows >= n) or len(np.unique(rows)) != len(rows)
                or check_union[rows].any()):
            raise ValueError("fold check rows must be valid and disjoint")
        weights = risk._weights_vector(item["check_weights"], len(rows), allow_empty=True)
        if any(not float(value).is_integer() for value in weights):
            raise ValueError("fold check weights must be integers for exact risk aggregation")
        check_union[rows] = True
        normalized_folds.append((rows, weights))
    if not np.isfinite(z[check_union]).all() or not np.isnan(z[~check_union]).all():
        raise ValueError("logits must be finite on check rows and NaN elsewhere")
    if keep is not None:
        if (not isinstance(keep, np.ndarray) or keep.shape != (n,) or keep.dtype.kind != "b"):
            raise ValueError("keep must be a boolean vector matching the original FIT rows")
    keep_values = keep

    output = {}
    for proposal in (0, 1):
        fold_summaries = {}
        fold_values = []
        for fold_index, (rows, weights) in enumerate(normalized_folds):
            rows, weights = _fold_metrics(rows, weights, keep_values)
            class_mask = p[rows] == proposal
            class_rows = rows[class_mask]
            if not len(class_rows):
                fold_summaries[str(fold_index)] = {
                    "status": "UNSUPPORTED", "pair_count": 0, "weight_sum": 0.0,
                    "error_count": 0, "error_weight": 0.0, "bce": None, "brier": None,
                    "risk_at_coverage": {key: None for key, _ in _COVERAGES},
                    "risk_exact": {key: None for key, _ in _COVERAGES},
                    "risk_mass_exact": {key: None for key, _ in _COVERAGES},
                }
                continue
            class_weights = weights[class_mask]
            integer_weights = [int(value) for value in class_weights]
            weight_sum = sum(integer_weights)
            class_targets, class_logits = y[class_rows], z[class_rows]
            score = risk.risk_metrics(
                class_logits, class_targets, np.full(len(class_rows), proposal, dtype=np.int8),
                class_weights,
            )[str(proposal)]
            exact, masses = {}, {}
            for key, coverage in _COVERAGES:
                exact[key], accepted, error = _exact_risk(
                    class_logits, class_targets, class_weights, coverage,
                )
                masses[key] = {"accepted": _fraction_text(accepted),
                               "error": _fraction_text(error)}
            fold_summary = {
                "status": "SUPPORTED", "pair_count": len(class_rows),
                "weight_sum": float(weight_sum),
                "error_count": int(class_targets.sum()),
                "error_weight": float(sum(weight for weight, target in
                                           zip(integer_weights, class_targets) if target == 1)),
                "bce": score["bce"], "brier": score["brier"],
                "risk_at_coverage": {key: float(value) for key, value in exact.items()},
                "risk_exact": {key: _fraction_text(value) for key, value in exact.items()},
                "risk_mass_exact": masses,
            }
            fold_summaries[str(fold_index)] = fold_summary
            fold_values.append((fold_summary, weight_sum))

        pair_count = sum(summary["pair_count"] for summary in fold_summaries.values())
        weight_sum_int = sum(int(summary["weight_sum"]) for summary in fold_summaries.values())
        error_count = sum(summary["error_count"] for summary in fold_summaries.values())
        error_weight_int = sum(int(summary["error_weight"]) for summary in fold_summaries.values())
        if not fold_values:
            output[str(proposal)] = {
                "status": "UNSUPPORTED", "bce": None, "brier": None,
                "weight_sum": float(weight_sum_int), "pair_count": pair_count,
                "error_count": error_count, "error_weight": float(error_weight_int),
                "risk_at_coverage": {key: None for key, _ in _COVERAGES},
                "risk_exact": {key: None for key, _ in _COVERAGES},
                "risk_mass_exact": {key: None for key, _ in _COVERAGES},
                "folds": fold_summaries,
            }
            continue

        global_exact, global_masses = {}, {}
        for key, coverage in _COVERAGES:
            total_accepted = Fraction(0)
            total_error = Fraction(0)
            for summary, _ in fold_values:
                accepted_text = summary["risk_mass_exact"][key]["accepted"]
                error_text = summary["risk_mass_exact"][key]["error"]
                total_accepted += Fraction(accepted_text)
                total_error += Fraction(error_text)
            global_exact[key] = total_error / total_accepted
            global_masses[key] = {"accepted": _fraction_text(total_accepted),
                                  "error": _fraction_text(total_error)}
        output[str(proposal)] = {
            "status": "SUPPORTED",
            "bce": _weighted_fold_mean([summary["bce"] for summary, _ in fold_values],
                                        [weight for _, weight in fold_values]),
            "brier": _weighted_fold_mean([summary["brier"] for summary, _ in fold_values],
                                          [weight for _, weight in fold_values]),
            "weight_sum": float(weight_sum_int), "pair_count": pair_count,
            "error_count": error_count, "error_weight": float(error_weight_int),
            "risk_at_coverage": {key: float(value) for key, value in global_exact.items()},
            "risk_exact": {key: _fraction_text(value) for key, value in global_exact.items()},
            "risk_mass_exact": global_masses, "folds": fold_summaries,
        }
    return output


def assess_screen(metrics_by_arm: dict) -> str:
    """Apply the frozen R-versus-each-arm gate using exact risk comparisons."""
    arms = ("S", "C", "G", "R")
    if not isinstance(metrics_by_arm, dict) or any(arm not in metrics_by_arm for arm in arms):
        return "INCONCLUSIVE"
    metrics = {arm: metrics_by_arm[arm] for arm in arms}
    for arm in arms:
        if not isinstance(metrics[arm], dict):
            return "INCONCLUSIVE"
        for proposal in ("0", "1"):
            cell = metrics[arm].get(proposal)
            if (not isinstance(cell, dict) or cell.get("status") != "SUPPORTED"
                    or cell.get("bce") is None or cell.get("brier") is None):
                return "INCONCLUSIVE"
            try:
                if not math.isfinite(float(cell["bce"])) or not math.isfinite(float(cell["brier"])):
                    return "INCONCLUSIVE"
            except (TypeError, ValueError, OverflowError):
                return "INCONCLUSIVE"
            risks = cell.get("risk_exact")
            if not isinstance(risks, dict) or any(key not in risks or risks[key] is None
                                                  for key, _ in _COVERAGES):
                return "INCONCLUSIVE"
            try:
                for key, _ in _COVERAGES:
                    if not isinstance(risks[key], str):
                        return "INCONCLUSIVE"
                    value = Fraction(risks[key])
                    if (risks[key] != _fraction_text(value) or value < 0 or value > 1):
                        return "INCONCLUSIVE"
            except (TypeError, ValueError, ZeroDivisionError):
                return "INCONCLUSIVE"

    candidate = metrics["R"]
    for comparator in ("S", "C", "G"):
        for proposal in ("0", "1"):
            relation = candidate[proposal]
            reference = metrics[comparator][proposal]
            if (relation["bce"] > reference["bce"] or relation["brier"] > reference["brier"]):
                return "NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN"
            strict = False
            for key, _ in _COVERAGES:
                relation_risk = Fraction(relation["risk_exact"][key])
                reference_risk = Fraction(reference["risk_exact"][key])
                if relation_risk > reference_risk:
                    return "NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN"
                strict |= relation_risk < reference_risk
            if not strict:
                return "NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN"
    return "INTERNAL_DEVELOPMENT_SCREEN_PASSED"
