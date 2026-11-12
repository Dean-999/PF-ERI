"""Role-isolated pair-risk fitting and descriptive metrics."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_ROLES = {"FIT", "TUNE"}
_INTEGER_TENSOR_DTYPES = {
    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
}


def _numeric_array(value, name: str, *, dimensions: int) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if value.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if value.dtype.kind not in "biuf":
        raise TypeError(f"{name} must contain real numeric values")
    return value


def _feature_array(features) -> np.ndarray:
    values = _numeric_array(features, "features", dimensions=2).astype(np.float64, copy=False)
    if values.shape[1] < 1:
        raise ValueError("features must have at least one coordinate")
    if not np.isfinite(values).all():
        raise ValueError("features must be finite")
    return values


def _binary_vector(values, name: str, count: int, *, allow_empty: bool = False) -> np.ndarray:
    array = _numeric_array(values, name, dimensions=1)
    if len(array) != count:
        raise ValueError(f"{name} length must match features")
    if not allow_empty and count == 0:
        raise ValueError("risk rows must be nonempty")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite binary values")
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return array.astype(np.int8, copy=False)


def _weights_vector(weights, count: int, *, allow_empty: bool = False) -> np.ndarray:
    array = _numeric_array(weights, "weights", dimensions=1)
    if array.dtype.kind == "b":
        raise TypeError("weights must be numeric, not boolean")
    if len(array) != count:
        raise ValueError("weights length must match features")
    if not allow_empty and count == 0:
        raise ValueError("risk rows must be nonempty")
    values = array.astype(np.float64, copy=False)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("weights must be positive and finite")
    return values


def _role_mask(roles, count: int) -> np.ndarray:
    if isinstance(roles, (str, bytes)) or not isinstance(roles, (Sequence, np.ndarray)):
        raise TypeError("roles must be a sequence of FIT/TUNE strings")
    values = np.asarray(roles, dtype=object)
    if values.ndim != 1 or len(values) != count:
        raise ValueError("roles length must match features")
    if any(not isinstance(value, str) or value not in _ROLES for value in values):
        raise ValueError("roles must contain only FIT or TUNE")
    return values == "FIT"


def _validated_rows(features, weights, roles):
    x = _feature_array(features)
    w = _weights_vector(weights, len(x))
    fit = _role_mask(roles, len(x))
    return x, w, fit


def _validated_labeled_rows(features, targets, proposals, weights, roles):
    x, w, fit = _validated_rows(features, weights, roles)
    y = _binary_vector(targets, "targets", len(x))
    p = _binary_vector(proposals, "proposals", len(x))
    return x, y, p, w, fit


def _weighted_population_standardizer(x: np.ndarray, weights: np.ndarray) -> dict:
    if len(x) == 0:
        raise ValueError("at least one FIT row is required to fit the standardizer")
    maximum_weight = float(np.max(weights))
    scaled_weights = weights / maximum_weight
    weight_sum = math.fsum(map(float, scaled_weights))
    weight_mantissa, weight_exponent = np.frexp(weights)
    maximum_mantissa, maximum_exponent = math.frexp(maximum_weight)
    sum_mantissa, sum_exponent = math.frexp(weight_sum)
    denominator_mantissa = maximum_mantissa * sum_mantissa
    denominator_exponent = maximum_exponent + sum_exponent
    root_mantissa, root_exponent = np.frexp(np.sqrt(weights))
    root_denominator_mantissa, root_denominator_exponent = math.frexp(
        math.sqrt(maximum_weight) * math.sqrt(weight_sum))
    mean = np.empty(x.shape[1], dtype=np.float64)
    scale = np.empty_like(mean)
    for column in range(x.shape[1]):
        values = x[:, column]
        if np.all(values == values[0]):
            mean[column], scale[column] = values[0], 1.0
            continue
        value_mantissa, value_exponent = np.frexp(values)
        # Combine exponents before rounding; a tiny weight can have a material weighted moment.
        contributions = np.ldexp(
            weight_mantissa * value_mantissa / denominator_mantissa,
            weight_exponent + value_exponent - denominator_exponent)
        mean[column] = math.fsum(map(float, contributions))
        with np.errstate(over="ignore"):
            centered = values - mean[column]
        if np.isfinite(centered).all():
            centered_mantissa, centered_exponent = np.frexp(centered)
            weighted_deviations = np.ldexp(
                root_mantissa * centered_mantissa / root_denominator_mantissa,
                root_exponent + centered_exponent - root_denominator_exponent)
        else:
            # Scale both terms before subtraction when the unweighted difference overflows.
            mean_mantissa, mean_exponent = math.frexp(float(mean[column]))
            weighted_deviations = np.ldexp(
                root_mantissa * value_mantissa / root_denominator_mantissa,
                root_exponent + value_exponent - root_denominator_exponent) - np.ldexp(
                root_mantissa * mean_mantissa / root_denominator_mantissa,
                root_exponent + mean_exponent - root_denominator_exponent)
        deviation = math.hypot(*map(float, weighted_deviations))
        if deviation == 0 or not math.isfinite(deviation):
            raise FloatingPointError("nonconstant standardizer scale is outside float64 range")
        scale[column] = deviation
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise FloatingPointError("standardizer statistics are outside float64 range")
    return {"mean": mean, "scale": scale}


def fit_standardizer(features: np.ndarray, weights: np.ndarray, roles: Sequence[str]) -> dict:
    """Fit weighted population statistics on FIT rows only."""
    x, w, fit = _validated_rows(features, weights, roles)
    return _weighted_population_standardizer(x[fit], w[fit])


def transform_features(features: np.ndarray, state: dict) -> np.ndarray:
    """Apply a fitted standardizer and return finite float64 features."""
    x = _feature_array(features)
    if not isinstance(state, dict) or set(state) != {"mean", "scale"}:
        raise ValueError("state must contain exactly mean and scale")
    mean = _numeric_array(state["mean"], "state mean", dimensions=1).astype(np.float64, copy=False)
    scale = _numeric_array(state["scale"], "state scale", dimensions=1).astype(np.float64, copy=False)
    if mean.shape != (x.shape[1],) or scale.shape != mean.shape:
        raise ValueError("standardizer dimensions must match features")
    if (not np.isfinite(mean).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0)):
        raise ValueError("standardizer mean must be finite and scale finite and positive")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        centered = x - mean
        transformed = centered / scale
        overflow = ~np.isfinite(transformed)
        if overflow.any():
            fallback = x / scale - mean / scale
            transformed[overflow] = fallback[overflow]
    if not np.isfinite(transformed).all():
        raise FloatingPointError("standardized features are outside float64 range")
    return np.asarray(transformed, dtype=np.float64)


def fit_constant_risks(targets: np.ndarray, proposals: np.ndarray, weights: np.ndarray,
                       roles: Sequence[str]) -> dict[str, float | None]:
    """Fit proposal-specific weighted error prevalences on FIT rows only."""
    target_array = _numeric_array(targets, "targets", dimensions=1)
    y = _binary_vector(target_array, "targets", len(target_array), allow_empty=True)
    p = _binary_vector(proposals, "proposals", len(y), allow_empty=True)
    w = _weights_vector(weights, len(y), allow_empty=True)
    fit = _role_mask(roles, len(y))
    output = {}
    for proposal in (0, 1):
        selected = fit & (p == proposal)
        if not selected.any():
            output[str(proposal)] = None
            continue
        selected_weights = w[selected]
        scaled_weights = selected_weights / np.max(selected_weights)
        numerator = math.fsum(map(float, scaled_weights[y[selected] == 1]))
        output[str(proposal)] = float(numerator / math.fsum(map(float, scaled_weights)))
    return output


def global_risk_pair_features(raw_features, quality) -> np.ndarray:
    """Build the frozen 4,315-coordinate global diagnostic, invariant to endpoint swap.

    Quality columns are native Laplacian, contrast, clipping, crop width and height.
    This representation contains no qualified local spatial evidence.
    """
    from .matcher import normalize_common_matcher_features

    quality = np.asarray(quality, dtype=np.float64)
    if quality.shape != (2, 5) or not np.isfinite(quality).all():
        raise ValueError("risk quality must be finite 2x5 measurements")
    if (np.any(quality[:, :2] < 0) or np.any(quality[:, 2] < 0)
            or np.any(quality[:, 2] > 1) or np.any(quality[:, 3:] <= 0)):
        raise ValueError("risk quality measurements are outside their defined ranges")
    unit, score = normalize_common_matcher_features(raw_features)
    return np.concatenate((
        unit.mean(axis=0), np.abs(unit[0] - unit[1]), [score],
        quality.mean(axis=0), np.abs(quality[0] - quality[1]),
    ))


def load_risk_learning_data(score_folder, target_folder, *, feature_kind: str) -> dict:
    """Read bound saved features/targets without decoding images or loading a model."""
    from pathlib import Path

    from . import risk_preparation as preparation
    from .data import feature_cache
    from .data.core import sha256_file
    from .data.inventory import _is_unknown
    from .matcher import COMMON_CROP_QUALITY_VERSION, normalize_common_matcher_features

    if feature_kind not in {"score", "global"}:
        raise ValueError("risk feature_kind must be score or global")
    score_folder, target_folder = Path(score_folder), Path(target_folder)
    score_run = preparation._load_run(score_folder, "extract", completed=True)
    target_run = preparation._load_run(target_folder, "targets", completed=True)
    producer = score_run.get("producer_kind")
    statuses = {
        "SYNTHETIC_TEST": "SYNTHETIC_TEST_TARGETS",
        "PINNED_MIEWID_USER_LOCAL": "DEVELOPMENT_TARGETS_UNVALIDATED",
    }
    if producer not in statuses or target_run.get("producer_kind") != producer:
        raise ValueError("risk target and score producers differ or are unsupported")
    preparation._assert_manifest_current(target_run["input_manifest"])
    target = preparation._read_json(target_folder / "targets.json")
    plan = preparation._read_json(score_folder / "plan.json")
    if (target.get("schema_version") != "pferi.risk_targets.1"
            or plan.get("schema_version") != "pferi.risk_pair_plan.1"
            or plan.get("input_condition") != "DATASET_MASK_BBOX_NATIVE_RGB"
            or target.get("target_status") != statuses[producer]
            or target.get("training_run_admitted") is not False
            or target.get("cal_test_evaluation") != "NOT_EVALUATED"
            or target.get("source_scope") != plan.get("source_scope")):
        raise ValueError("risk target scope or schema differs from its source condition")
    if (target.get("source_score_run_sha256") != sha256_file(score_folder / "run.json")
            or target_run.get("source_score_run_sha256") != target["source_score_run_sha256"]
            or target.get("source_plan_sha256") != sha256_file(score_folder / "plan.json")):
        raise ValueError("risk target is not bound to this exact score run and plan")
    images = plan["images"]
    ids, features = feature_cache._read_feature_arrays(score_folder / "features.npz")
    metadata = preparation._read_json(score_folder / "image_metadata.json")["images"]
    if ids != sorted(images) or [row["image_id"] for row in metadata] != ids:
        raise ValueError("risk feature/quality image ordering differs from the plan")
    by_image = {image_id: index for index, image_id in enumerate(ids)}
    dependency_roles = {}
    quality = {}
    for record in metadata:
        image_id = record["image_id"]
        image = images[image_id]
        role = image["role"]
        if role not in {"FIT", "TUNE"}:
            raise ValueError("risk learning only supports FIT/TUNE roles")
        keys = [("group", image["group_id"]), ("identity", image["individual_id"])]
        if not _is_unknown(image["encounter_id"]):
            keys.append(("encounter", image["source"], image["encounter_id"]))
        for key in keys:
            if key in dependency_roles and dependency_roles[key] != role:
                raise ValueError("risk learning dependencies cross FIT/TUNE roles")
            dependency_roles[key] = role
        if feature_kind == "global":
            q = record["quality"]
            if (q.get("status") != "MEASURED"
                    or q.get("method_version") != COMMON_CROP_QUALITY_VERSION):
                raise ValueError("global risk diagnostic requires measured native quality")
            quality[image_id] = [q["value"], q["contrast"], q["exposure_clipping"],
                                 *record["crop_size"]]
    scores = preparation._read_json(score_folder / "scores.json")["pairs"]
    rows = target["pairs"]
    if not rows or len(rows) != len(scores) or len(rows) != len(plan["pairs"]):
        raise ValueError("risk score/target/plan pair counts differ")
    threshold, error_weight, total_weight, tune_ids = preparation._weighted_tune_threshold(scores)
    if (target.get("threshold") != threshold
            or target.get("threshold_method") != "MINIMUM_WEIGHTED_TUNE_IDENTITY_CLASSIFICATION_ERROR"
            or target.get("tune_pair_ids") != tune_ids
            or target.get("tune_weighted_error") != float(error_weight / total_weight)
            or target.get("counts") != preparation._weighted_counts(scores, threshold)):
        raise ValueError("risk target threshold or support differs from frozen TUNE selection")
    matrix = np.empty((len(rows), 1 if feature_kind == "score" else 4315), dtype=np.float64)
    for index, (row, score_row, source) in enumerate(zip(rows, scores, plan["pairs"])):
        expected = {key: source[key] for key in (
            "pair_id", "image_a", "image_b", "role", "weight", "identity_reference",
        )}
        a, b = expected["image_a"], expected["image_b"]
        if (images[a]["role"] != expected["role"] or images[b]["role"] != expected["role"]
                or expected["identity_reference"] != int(
                    images[a]["individual_id"] == images[b]["individual_id"])):
            raise ValueError("risk pair role or identity reference differs from its endpoints")
        raw_pair = np.stack((features[by_image[a]], features[by_image[b]]))
        if feature_kind == "global":
            value = global_risk_pair_features(raw_pair, [quality[a], quality[b]])
            score = float(value[4304])
            matrix[index] = value
        else:
            _, score = normalize_common_matcher_features(raw_pair)
            matrix[index, 0] = score
        expected["score"] = score
        if score_row != expected:
            raise ValueError("risk saved pair score differs from its bound features/plan")
        proposal = int(score >= threshold)
        expected.update(proposal=proposal,
                        error_target=int(proposal != expected["identity_reference"]),
                        target_status=statuses[producer])
        if row != expected:
            raise ValueError("risk saved target differs from the frozen proposal and identity reference")
    return {
        "schema_version": "pferi.risk_learning_data.1",
        "feature_kind": feature_kind,
        "feature_layout": ("M_COSINE" if feature_kind == "score" else
                           "UNIT_MIEWID_MEAN_ABSDIFF_COSINE_QUALITY_MEAN_ABSDIFF"),
        "features": matrix,
        "targets": np.asarray([row["error_target"] for row in rows], dtype=np.int64),
        "proposals": np.asarray([row["proposal"] for row in rows], dtype=np.int64),
        "weights": np.asarray([row["weight"] for row in rows], dtype=np.float64),
        "roles": np.asarray([row["role"] for row in rows]),
        "pair_ids": [row["pair_id"] for row in rows],
        "endpoint_groups": [(images[row["image_a"]]["group_id"],
                             images[row["image_b"]]["group_id"]) for row in rows],
        "threshold": threshold,
        "producer_kind": producer,
        "source_score_run_sha256": sha256_file(score_folder / "run.json"),
        "source_target_run_sha256": sha256_file(target_folder / "run.json"),
        "scientific_scope": "GLOBAL_DIAGNOSTIC_ONLY_NOT_PRIMARY_SPATIAL_COMPARATOR",
        "training_run_admitted": False,
    }



class ProposalRiskHead(nn.Module):
    """Two-logit risk head that returns only the frozen proposal's logit."""

    def __init__(self, input_dimension: int, hidden_dimension: int | None = None):
        super().__init__()
        if isinstance(input_dimension, bool) or not isinstance(input_dimension, int) or input_dimension < 1:
            raise ValueError("input_dimension must be a positive integer")
        if hidden_dimension is not None and (
                isinstance(hidden_dimension, bool) or not isinstance(hidden_dimension, int)
                or hidden_dimension < 1):
            raise ValueError("hidden_dimension must be None or a positive integer")
        if hidden_dimension is None:
            self.network = nn.Linear(input_dimension, 2, device="cpu", dtype=torch.float64)
        else:
            self.network = nn.Sequential(
                nn.Linear(input_dimension, hidden_dimension, device="cpu", dtype=torch.float64),
                nn.ReLU(),
                nn.Linear(hidden_dimension, 2, device="cpu", dtype=torch.float64),
            )
        self.input_dimension = input_dimension
        self.hidden_dimension = hidden_dimension

    def forward(self, features: torch.Tensor, proposals: torch.Tensor) -> torch.Tensor:
        if (not isinstance(features, torch.Tensor) or features.ndim != 2
                or features.shape[1] != self.input_dimension
                or features.dtype != torch.float64 or features.device.type != "cpu"):
            raise ValueError("features must be an NxD CPU float64 tensor matching input_dimension")
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        if (not isinstance(proposals, torch.Tensor) or proposals.ndim != 1
                or len(proposals) != len(features) or proposals.device.type != "cpu"
                or proposals.dtype not in _INTEGER_TENSOR_DTYPES | {torch.bool}):
            raise ValueError("proposals must be an N-element CPU integer or boolean tensor")
        if not torch.all((proposals == 0) | (proposals == 1)):
            raise ValueError("proposals must contain only binary values 0 and 1")
        return self._predict_validated(features, proposals)

    def _predict_validated(self, features, proposals):
        return self.network(features).gather(1, proposals.to(torch.int64).unsqueeze(1)).squeeze(1)


def _finite_nonnegative(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite nonnegative number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite nonnegative number") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _risk_l2_penalty(model: ProposalRiskHead, coefficient: float) -> torch.Tensor:
    weights = [module.weight.square().sum() for module in model.modules() if isinstance(module, nn.Linear)]
    return 0.5 * coefficient * torch.stack(weights).sum()


def risk_l2_penalty(model: ProposalRiskHead, coefficient: float) -> torch.Tensor:
    """Return explicit L2 on linear weight matrices; biases are excluded."""
    if not isinstance(model, ProposalRiskHead):
        raise TypeError("model must be a ProposalRiskHead")
    return _risk_l2_penalty(model, _finite_nonnegative(coefficient, "coefficient"))


def _loss_from_validated(logits: torch.Tensor, targets: torch.Tensor,
                         weights: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(logits).all():
        raise FloatingPointError("risk logits must be finite")
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    scaled_weights = weights / weights.max()
    loss = torch.dot(scaled_weights / scaled_weights.sum(), losses)
    if not torch.isfinite(loss):
        raise FloatingPointError("weighted risk loss is nonfinite")
    return loss


def risk_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Compute weighted BCE-with-logits normalized by total weight."""
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not logits.is_floating_point()
            or logits.device.type != "cpu"):
        raise ValueError("logits must be a one-dimensional CPU floating tensor")
    if not isinstance(targets, torch.Tensor) or targets.ndim != 1 or len(targets) != len(logits):
        raise ValueError("targets must be a binary tensor matching logits")
    if not isinstance(weights, torch.Tensor) or weights.ndim != 1 or len(weights) != len(logits):
        raise ValueError("weights must be a positive tensor matching logits")
    if not len(logits):
        raise ValueError("risk loss requires at least one row")
    if targets.device.type != "cpu" or weights.device.type != "cpu":
        raise ValueError("risk loss inputs must be CPU tensors")
    if targets.is_complex() or weights.is_complex() or weights.dtype == torch.bool:
        raise ValueError("targets and weights must be real numeric tensors; weights cannot be boolean")
    y = targets.to(torch.float64)
    w = weights.to(torch.float64)
    z = logits.to(torch.float64)
    if (not torch.isfinite(y).all() or not torch.all((y == 0) | (y == 1))):
        raise ValueError("targets must contain only finite binary values 0 and 1")
    if not torch.isfinite(w).all() or not torch.all(w > 0):
        raise ValueError("weights must be positive and finite")
    return _loss_from_validated(z, y, w)


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def fit_risk_head(features: np.ndarray, targets: np.ndarray, proposals: np.ndarray,
                  weights: np.ndarray, roles: Sequence[str], *,
                  hidden_dimension: int | None, steps: int, learning_rate: float,
                  l2: float, seed: int, max_seconds: float, optimizer: str = "adam") -> dict:
    """Fit a CPU head using only FIT rows and a full-batch weighted objective."""
    started = time.monotonic()
    x, y, p, w, fit = _validated_labeled_rows(features, targets, proposals, weights, roles)
    if not fit.any():
        raise ValueError("at least one FIT row is required")
    if set(map(int, p[fit])) != {0, 1}:
        raise ValueError("FIT rows must support both proposal classes")
    if hidden_dimension is not None:
        _positive_integer(hidden_dimension, "hidden_dimension")
    if optimizer not in {"adam", "lbfgs"}:
        raise ValueError("optimizer must be adam or lbfgs")
    steps = _positive_integer(steps, "steps")
    if isinstance(learning_rate, (bool, np.bool_)) or not isinstance(learning_rate, (int, float, np.integer, np.floating)):
        raise TypeError("learning_rate must be finite and positive")
    learning_rate = float(learning_rate)
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    l2 = _finite_nonnegative(l2, "l2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(max_seconds, (bool, np.bool_)) or not isinstance(max_seconds, (int, float, np.integer, np.floating)):
        raise TypeError("max_seconds must be finite and positive")
    max_seconds = float(max_seconds)
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    deadline = started + max_seconds

    x_fit, y_fit, p_fit, w_fit = x[fit], y[fit], p[fit], w[fit]
    standardizer = _weighted_population_standardizer(x_fit, w_fit)
    standardized_fit = transform_features(x_fit, standardizer)
    tensor_x = torch.from_numpy(standardized_fit)
    tensor_y = torch.from_numpy(y_fit.astype(np.float64, copy=False))
    tensor_p = torch.from_numpy(p_fit.astype(np.int64, copy=False))
    tensor_w = torch.from_numpy(w_fit)

    def check_deadline():
        if time.monotonic() > deadline:
            raise TimeoutError(f"risk-head fit exceeded max_seconds={max_seconds:g}")

    check_deadline()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ProposalRiskHead(x.shape[1], hidden_dimension)
        if optimizer == "adam":
            engine = torch.optim.Adam(model.parameters(), lr=learning_rate)
        else:
            engine = torch.optim.LBFGS(
                model.parameters(), lr=learning_rate, max_iter=steps, max_eval=5 * steps,
                tolerance_grad=1e-7, tolerance_change=1e-12, line_search_fn="strong_wolfe",
            )

        def objective():
            logits = model._predict_validated(tensor_x, tensor_p)
            return _loss_from_validated(logits, tensor_y, tensor_w) + _risk_l2_penalty(model, l2)

        check_deadline()
        initial_loss = float(objective().detach())
        if not math.isfinite(initial_loss):
            raise FloatingPointError("initial risk objective is nonfinite")
        optimizer_evaluations = 0

        def closure():
            nonlocal optimizer_evaluations
            check_deadline()
            if optimizer == "lbfgs" and optimizer_evaluations >= 5 * steps:
                raise RuntimeError("L-BFGS objective evaluation budget exhausted")
            engine.zero_grad(set_to_none=True)
            loss = objective()
            if not torch.isfinite(loss):
                raise FloatingPointError("risk objective is nonfinite")
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()):
                raise FloatingPointError("risk objective gradient is nonfinite")
            optimizer_evaluations += 1
            check_deadline()
            return loss

        if optimizer == "adam":
            for _ in range(steps):
                closure()
                engine.step()
                check_deadline()
            optimizer_iterations = steps
        else:
            engine.step(closure)
            optimizer_iterations = engine.state[next(model.parameters())]["n_iter"]
        engine.zero_grad(set_to_none=True)
        final_objective = objective()
        final_loss = float(final_objective.detach())
        final_objective.backward()
        gradient_inf_norm = max(float(parameter.grad.abs().max()) for parameter in model.parameters())
        check_deadline()
        if not math.isfinite(final_loss) or not math.isfinite(gradient_inf_norm):
            raise FloatingPointError("final risk objective or gradient is nonfinite")
    return {
        "model": model,
        "standardizer": standardizer,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "optimizer_iterations": optimizer_iterations,
        "optimizer_evaluations": optimizer_evaluations,
        "objective_evaluations": optimizer_evaluations + 2,
        "final_gradient_inf_norm": gradient_inf_norm,
    }


def _logits_array(logits) -> np.ndarray:
    values = _numeric_array(logits, "logits", dimensions=1).astype(np.float64, copy=False)
    if np.isnan(values).any():
        raise ValueError("logits may be finite or infinite but not NaN")
    return values


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    if np.isinf(values).any():
        return math.inf
    magnitude = float(np.max(values)) if len(values) else 0.0
    if magnitude == 0:
        return 0.0
    scaled_weights = weights / np.max(weights)
    numerator = math.fsum(float(weight) * float(value / magnitude)
                          for weight, value in zip(scaled_weights, values))
    return float(numerator / math.fsum(map(float, scaled_weights)) * magnitude)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    probabilities = np.empty_like(values, dtype=np.float64)
    nonnegative = values >= 0
    probabilities[nonnegative] = 1 / (1 + np.exp(-values[nonnegative]))
    exponentials = np.exp(values[~nonnegative])
    probabilities[~nonnegative] = exponentials / (1 + exponentials)
    return probabilities


def risk_metrics(logits: np.ndarray, targets: np.ndarray, proposals: np.ndarray,
                 weights: np.ndarray) -> dict[str, dict]:
    """Report proposal-wise weighted errors, proper scores, and tied risk curves."""
    z = _logits_array(logits)
    y = _binary_vector(targets, "targets", len(z), allow_empty=True)
    p = _binary_vector(proposals, "proposals", len(z), allow_empty=True)
    w = _weights_vector(weights, len(z), allow_empty=True)
    output = {}
    for proposal in (0, 1):
        selected = p == proposal
        count = int(selected.sum())
        error_count = int(y[selected].sum())
        error_weight = math.fsum(map(float, w[selected & (y == 1)]))
        if not count:
            output[str(proposal)] = {
                "status": "UNSUPPORTED", "pair_count": 0, "weight_sum": 0.0,
                "error_count": 0, "error_weight": 0.0, "bce": None, "brier": None,
                "curve": [{"coverage": 0.0, "risk": None,
                           "accepted_pair_count": 0, "accepted_weight": 0.0}],
            }
            continue

        class_logits, class_targets, class_weights = z[selected], y[selected], w[selected]
        weight_sum = math.fsum(map(float, class_weights))
        if not math.isfinite(weight_sum):
            raise FloatingPointError("metric weight sum exceeds float64 range")
        bce_values = np.where(class_targets == 1,
                              np.logaddexp(0, -class_logits),
                              np.logaddexp(0, class_logits))
        probabilities = _sigmoid(class_logits)
        brier_values = (probabilities - class_targets) ** 2

        curve = [{"coverage": 0.0, "risk": None,
                  "accepted_pair_count": 0, "accepted_weight": 0.0}]
        accepted_count = 0
        accepted_weight = 0.0
        accepted_error_weight = 0.0
        for score in np.unique(class_logits):
            group = class_logits == score
            group_weights = class_weights[group]
            accepted_count += int(group.sum())
            accepted_weight = math.fsum((accepted_weight, *map(float, group_weights)))
            accepted_error_weight = math.fsum((accepted_error_weight,
                                                *map(float, group_weights[class_targets[group] == 1])))
            if accepted_count == count:
                accepted_weight, accepted_error_weight = weight_sum, error_weight
            curve.append({
                "coverage": accepted_weight / weight_sum,
                "risk": accepted_error_weight / accepted_weight,
                "accepted_pair_count": accepted_count,
                "accepted_weight": accepted_weight,
            })
        output[str(proposal)] = {
            "status": "SUPPORTED", "pair_count": count, "weight_sum": weight_sum,
            "error_count": error_count, "error_weight": error_weight,
            "bce": _weighted_mean(bce_values, class_weights),
            "brier": _weighted_mean(brier_values, class_weights),
            "curve": curve,
        }
    return output


def risk_at_coverage(curve: list[dict], coverage: float) -> float:
    """Ratio of expected error/accepted mass with independent boundary randomization."""
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)):
        raise ValueError("coverage must be a number in (0, 1]")
    if not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    if (not curve or curve[0]["coverage"] != 0 or curve[0]["risk"] is not None
            or curve[-1]["coverage"] != 1):
        raise ValueError("curve must cover zero through one with undefined origin risk")
    left_coverage, left_error_mass = 0.0, 0.0
    for point in curve[1:]:
        right_coverage, right_risk = point["coverage"], point["risk"]
        if (not math.isfinite(right_coverage) or not left_coverage < right_coverage <= 1
                or right_risk is None or not math.isfinite(right_risk) or not 0 <= right_risk <= 1):
            raise ValueError("curve must have increasing coverage and finite risks in [0, 1]")
        right_error_mass = right_coverage * right_risk
        if coverage <= right_coverage:
            fraction = (coverage - left_coverage) / (right_coverage - left_coverage)
            return ((1 - fraction) * left_error_mass + fraction * right_error_mass) / coverage
        left_coverage, left_error_mass = right_coverage, right_error_mass
    raise ValueError("curve does not support requested coverage")
