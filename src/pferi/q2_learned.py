"""Learned pair gates of Q2 stage B (docs/prd.md, "Q2 protocol": learned gate (e), learned risk comparator (f), P4).

Pure functions only. fit_learned takes already-loaded inputs and returns the learned document: every fit of (e) and
(f) with its lambda, diagnostics and the posterior P(same identity) of the TUNE and HOLDOUT main pairs. No HOLDOUT
label is an input. The CLI (scripts/fit_q2_learned.py) loads the files and adds provenance; q2_gate reads the document.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from pferi.p1_check import DEFAULT_SEED
from pferi.q2_gate import (
    CURVE_DRAWS, CURVE_FRACTIONS, DIFFERENT_IDENTITY, FULL_FRACTION, LEARNED_SCHEMA, OPTIMIZATION_FAILURE, OPTIMIZED,
    SAME_IDENTITY, _digest, _require,
)
from pferi.side_estimator import (
    FLANK_CLASSES, GRADIENT_TOLERANCE, LAMBDA_GRID, MAX_ITERATIONS, SIDE_CLASSES, MultinomialFit, pair_probabilities,
)


LEARNED_METHOD = "pferi.q2_learned_method.1"
DEFAULT_RESTARTS = 10
# The S1 grid extended downward (PRD amendment of 2026-11-22): the pair head has five unstandardized features,
# and on the TUNE development run (e) chose the smallest S1 value. Both (e) and (f) use this grid.
Q2_LAMBDA_GRID = (1e-5, 1e-4) + tuple(LAMBDA_GRID)
OBJECTIVE_TOLERANCE = 1e-9
# A class absent from S1 training has probability 0. Its logit is set to this value, so that its softmax probability
# is exp(-1000), which is 0 in float64, and the remaining probabilities equal the S1 softmax over the present classes.
ABSENT_CLASS_LOGIT = -1000.0
PAIR_FEATURES = 5
LEFT = SIDE_CLASSES.index("LEFT")
RIGHT = SIDE_CLASSES.index("RIGHT")


@dataclass(frozen=True, eq=False)
class PairRows:
    """Main pairs of one role as aligned arrays, ordered by pair_id. Labels are None for an unlabelled role."""

    pair_id: np.ndarray
    image_a: np.ndarray
    image_b: np.ndarray
    score: np.ndarray
    same: np.ndarray | None = None
    identity_a: np.ndarray | None = None
    identity_b: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.score.size)

    def select(self, mask: np.ndarray) -> PairRows:
        return PairRows(
            pair_id=self.pair_id[mask], image_a=self.image_a[mask], image_b=self.image_b[mask],
            score=self.score[mask],
            same=None if self.same is None else self.same[mask],
            identity_a=None if self.identity_a is None else self.identity_a[mask],
            identity_b=None if self.identity_b is None else self.identity_b[mask],
        )


def pair_rows(records: Sequence[Mapping[str, Any]], *, labelled: bool) -> PairRows:
    """Main pairs of one role. An unlabelled role reads neither pair_class nor identities."""
    ordered = sorted(records, key=lambda pair: pair["pair_id"])
    _require(bool(ordered), "a role needs at least one main pair")
    columns = {
        "pair_id": np.array([pair["pair_id"] for pair in ordered], dtype=str),
        "image_a": np.array([pair["image_a"] for pair in ordered], dtype=str),
        "image_b": np.array([pair["image_b"] for pair in ordered], dtype=str),
        "score": np.array([float(pair["score"]) for pair in ordered], dtype=float),
    }
    if not labelled:
        return PairRows(**columns)
    for pair in ordered:
        _require(pair["pair_class"] in (SAME_IDENTITY, DIFFERENT_IDENTITY),
                 f"pair {pair['pair_id']!r} has unknown pair_class {pair['pair_class']!r}")
        _require((pair["identity_a"] == pair["identity_b"]) == (pair["pair_class"] == SAME_IDENTITY),
                 f"pair {pair['pair_id']!r}: pair_class disagrees with the identities")
    return PairRows(
        **columns,
        same=np.array([pair["pair_class"] == SAME_IDENTITY for pair in ordered], dtype=bool),
        identity_a=np.array([pair["identity_a"] for pair in ordered], dtype=str),
        identity_b=np.array([pair["identity_b"] for pair in ordered], dtype=str),
    )


def pair_evidence(score: np.ndarray, same_flank: np.ndarray, opposite_flank: np.ndarray) -> np.ndarray:
    """Pair features [s, P_SAME, P_OPP, s P_SAME, s P_OPP]; LIMITED is omitted because the three sum to one."""
    return np.column_stack([score, same_flank, opposite_flank, score * same_flank, score * opposite_flank])


@dataclass(frozen=True, eq=False)
class PairBlock:
    """Pairs of one role: pair evidence z (for (e)) and the raw features of the images they use (for (f))."""

    pair_id: np.ndarray
    z: np.ndarray
    score: np.ndarray
    raw: np.ndarray
    index_a: np.ndarray
    index_b: np.ndarray
    same: np.ndarray | None

    def __len__(self) -> int:
        return int(self.score.size)


def _lookup(mapping: Mapping[str, Any], image: str, what: str) -> Any:
    _require(image in mapping, f"no {what} for image {image!r}")
    return mapping[image]


def pair_block(rows: PairRows, probability: Mapping[str, tuple[np.ndarray, float]],
           features: Mapping[str, np.ndarray]) -> PairBlock:
    _require(len(rows) > 0, "a block needs at least one pair")
    images = sorted(set(rows.image_a.tolist()) | set(rows.image_b.tolist()))
    position = {image: index for index, image in enumerate(images)}
    first = [_lookup(probability, image, "S1 probability") for image in rows.image_a.tolist()]
    second = [_lookup(probability, image, "S1 probability") for image in rows.image_b.tolist()]
    pairs = pair_probabilities(
        np.stack([side for side, _ in first]), np.array([flank for _, flank in first], dtype=float),
        np.stack([side for side, _ in second]), np.array([flank for _, flank in second], dtype=float),
    )
    return PairBlock(
        pair_id=rows.pair_id, z=pair_evidence(rows.score, pairs[:, 0], pairs[:, 1]), score=rows.score,
        raw=np.stack([_lookup(features, image, "feature row") for image in images]),
        index_a=np.array([position[image] for image in rows.image_a.tolist()], dtype=int),
        index_b=np.array([position[image] for image in rows.image_b.tolist()], dtype=int),
        same=rows.same,
    )


def training_block(rows: PairRows, probability: Mapping[str, tuple[np.ndarray, float]],
                    features: Mapping[str, np.ndarray], label: str) -> PairBlock:
    block = pair_block(rows, probability, features)
    _require(bool(block.same.any()) and not bool(block.same.all()),
             f"{label} training pairs need both same-identity and different-identity pairs")
    return block


# Learned gate (e): logistic head on the pair evidence.

@dataclass(frozen=True)
class PairHead:
    weights: np.ndarray
    bias: float
    objective: float
    converged: bool
    iterations: int


def _bce(eta: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pair cross-entropy of sigmoid(eta) against 0/1 targets, and its derivative with respect to eta."""
    return np.logaddexp(0.0, eta) - target * eta, expit(eta) - target


def _class_weights(target: np.ndarray) -> np.ndarray | None:
    count = target.size
    same = int(np.count_nonzero(target))
    different = count - same
    _require(same > 0 and different > 0, "class-balanced training needs both identity classes")
    if same == different:
        return None
    return np.where(target, count / (2 * same), count / (2 * different))


def fit_pair_head(z: np.ndarray, same: np.ndarray, lam: float, *, maxiter: int = MAX_ITERATIONS,
                  class_balanced: bool = False) -> PairHead:
    """Mean cross-entropy plus (lam / 2) ||w||^2 with the bias unpenalized, by L-BFGS-B from zero (convex)."""
    target = np.asarray(same, dtype=float)
    count = target.size
    pair_weights = _class_weights(target) if class_balanced else None

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        weights, bias = theta[:-1], theta[-1]
        loss, residual = _bce(z @ weights + bias, target)
        if pair_weights is not None:
            loss = pair_weights * loss
            residual = pair_weights * residual
        value = loss.mean() + 0.5 * lam * (weights @ weights)
        return value, np.append(z.T @ residual / count + lam * weights, residual.mean())

    result = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"gtol": GRADIENT_TOLERANCE, "maxiter": maxiter})
    return PairHead(weights=result.x[:-1].copy(), bias=float(result.x[-1]), objective=float(result.fun),
                    converged=bool(result.success), iterations=int(result.nit))


def _head_eta(head: PairHead, block: PairBlock) -> np.ndarray:
    return block.z @ head.weights + head.bias


# Learned risk comparator (f): per-image side and flank heads with the pair head, fitted jointly.

@dataclass(frozen=True)
class RiskModel:
    side_weights: np.ndarray  # (d, 5)
    side_bias: np.ndarray  # (5,)
    flank_weights: np.ndarray  # (d, 2); column 0 is YES
    flank_bias: np.ndarray  # (2,)
    head_weights: np.ndarray  # (5,)
    head_bias: float


def _pack(model: RiskModel) -> np.ndarray:
    return np.concatenate([model.side_weights.ravel(), model.side_bias, model.flank_weights.ravel(),
                           model.flank_bias, model.head_weights, [model.head_bias]])


def _unpack(theta: np.ndarray, dimension: int) -> RiskModel:
    side_end = dimension * len(SIDE_CLASSES)
    side_bias_end = side_end + len(SIDE_CLASSES)
    flank_end = side_bias_end + dimension * len(FLANK_CLASSES)
    flank_bias_end = flank_end + len(FLANK_CLASSES)
    head_end = flank_bias_end + PAIR_FEATURES
    return RiskModel(
        side_weights=theta[:side_end].reshape(dimension, len(SIDE_CLASSES)),
        side_bias=theta[side_end:side_bias_end],
        flank_weights=theta[side_bias_end:flank_end].reshape(dimension, len(FLANK_CLASSES)),
        flank_bias=theta[flank_end:flank_bias_end],
        head_weights=theta[flank_bias_end:head_end],
        head_bias=float(theta[head_end]),
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def _pair_terms(side: np.ndarray, flank: np.ndarray, index_a: np.ndarray,
                index_b: np.ndarray) -> tuple[np.ndarray, ...]:
    """Per pair: YES probabilities of both images, their LEFT and RIGHT probabilities, and the same- and
    opposite-side products of the two images (the pair formula of side_estimator.pair_probabilities)."""
    yes = flank[:, 0]
    left, right = side[:, LEFT], side[:, RIGHT]
    fa, fb = yes[index_a], yes[index_b]
    left_a, right_a, left_b, right_b = left[index_a], right[index_a], left[index_b], right[index_b]
    same_term = left_a * left_b + right_a * right_b
    opposite_term = left_a * right_b + right_a * left_b
    return fa, fb, left_a, right_a, left_b, right_b, same_term, opposite_term


def risk_eta(model: RiskModel, standardized: np.ndarray, index_a: np.ndarray, index_b: np.ndarray,
             score: np.ndarray) -> np.ndarray:
    """Logit of P(same identity) of each pair under the risk model."""
    side = _softmax(standardized @ model.side_weights + model.side_bias)
    flank = _softmax(standardized @ model.flank_weights + model.flank_bias)
    fa, fb, _, _, _, _, same_term, opposite_term = _pair_terms(side, flank, index_a, index_b)
    z = pair_evidence(score, fa * fb * same_term, fa * fb * opposite_term)
    return z @ model.head_weights + model.head_bias


def risk_objective(theta: np.ndarray, standardized: np.ndarray, index_a: np.ndarray, index_b: np.ndarray,
                    score: np.ndarray, target: np.ndarray, lam: float, *,
                    class_balanced: bool = False) -> tuple[float, np.ndarray]:
    """Mean cross-entropy plus (lam / 2) times the squared non-bias weights, with the analytic gradient: the chain
    rule runs through the pair head, the pair formula, the flank product and the two softmaxes."""
    model = _unpack(theta, standardized.shape[1])
    head = model.head_weights
    side = _softmax(standardized @ model.side_weights + model.side_bias)
    flank = _softmax(standardized @ model.flank_weights + model.flank_bias)
    fa, fb, left_a, right_a, left_b, right_b, same_term, opposite_term = _pair_terms(side, flank, index_a, index_b)
    pair_flank = fa * fb
    z = pair_evidence(score, pair_flank * same_term, pair_flank * opposite_term)
    loss, residual = _bce(z @ head + model.head_bias, target)
    if class_balanced:
        pair_weights = _class_weights(target)
        if pair_weights is not None:
            loss = pair_weights * loss
            residual = pair_weights * residual
    penalty = 0.5 * lam * (np.sum(model.side_weights ** 2) + np.sum(model.flank_weights ** 2) + head @ head)
    value = loss.mean() + penalty

    g = residual / target.size
    coupling_same = g * (head[1] + head[3] * score)
    coupling_opposite = g * (head[2] + head[4] * score)
    d_left_a = pair_flank * (coupling_same * left_b + coupling_opposite * right_b)
    d_right_a = pair_flank * (coupling_same * right_b + coupling_opposite * left_b)
    d_left_b = pair_flank * (coupling_same * left_a + coupling_opposite * right_a)
    d_right_b = pair_flank * (coupling_same * right_a + coupling_opposite * left_a)
    flank_coupling = coupling_same * same_term + coupling_opposite * opposite_term
    d_yes_a = fb * flank_coupling
    d_yes_b = fa * flank_coupling

    images = standardized.shape[0]
    grad_side = np.zeros((images, len(SIDE_CLASSES)))
    grad_side[:, LEFT] = (np.bincount(index_a, weights=d_left_a, minlength=images)
                          + np.bincount(index_b, weights=d_left_b, minlength=images))
    grad_side[:, RIGHT] = (np.bincount(index_a, weights=d_right_a, minlength=images)
                           + np.bincount(index_b, weights=d_right_b, minlength=images))
    grad_flank = np.zeros((images, len(FLANK_CLASSES)))
    grad_flank[:, 0] = (np.bincount(index_a, weights=d_yes_a, minlength=images)
                        + np.bincount(index_b, weights=d_yes_b, minlength=images))
    side_logits = side * (grad_side - np.sum(side * grad_side, axis=1, keepdims=True))
    flank_logits = flank * (grad_flank - np.sum(flank * grad_flank, axis=1, keepdims=True))
    gradient = RiskModel(
        side_weights=standardized.T @ side_logits + lam * model.side_weights,
        side_bias=side_logits.sum(axis=0),
        flank_weights=standardized.T @ flank_logits + lam * model.flank_weights,
        flank_bias=flank_logits.sum(axis=0),
        head_weights=z.T @ g + lam * head,
        head_bias=float(g.sum()),
    )
    return value, _pack(gradient)


def standardization(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the training images; a zero standard deviation becomes 1."""
    mean = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale == 0] = 1.0
    return mean, scale


def _restart_rng(seed: int, label: str, restart: int) -> np.random.Generator:
    """Generator of one restart: SeedSequence(seed) spawned by a stable key of the configuration, then the restart."""
    key = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "big")
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(key, restart)))


def _initial_model(rng: np.random.Generator, dimension: int) -> RiskModel:
    """Per-image weights N(0, 1/d) (variance 1/d), head weights N(0, 1) and zero biases."""
    image_scale = math.sqrt(1.0 / dimension)
    return RiskModel(
        side_weights=rng.normal(0.0, image_scale, size=(dimension, len(SIDE_CLASSES))),
        side_bias=np.zeros(len(SIDE_CLASSES)),
        flank_weights=rng.normal(0.0, image_scale, size=(dimension, len(FLANK_CLASSES))),
        flank_bias=np.zeros(len(FLANK_CLASSES)),
        head_weights=rng.normal(0.0, 1.0, size=PAIR_FEATURES),
        head_bias=0.0,
    )


@dataclass(frozen=True, eq=False)
class RiskFit:
    model: RiskModel
    objective: float
    mean: np.ndarray
    scale: np.ndarray
    lam: float
    restarts: tuple[Mapping[str, Any], ...]


def fit_risk_model(block: PairBlock, *, lam: float, restarts: int, label: str, seed: int = DEFAULT_SEED,
                   maxiter: int = MAX_ITERATIONS, class_balanced: bool = False) -> RiskFit:
    """Risk comparator (f) on training pairs: every parameter by L-BFGS-B from `restarts` seeded initializations; the
    finite-objective restart with the lowest final objective is kept; raises ValueError if none is finite.
    Standardization uses the images of these pairs only."""
    _require(block.same is not None, "the risk comparator needs identity labels")
    mean, scale = standardization(block.raw)
    standardized = (block.raw - mean) / scale
    target = block.same.astype(float)
    dimension = standardized.shape[1]
    records: list[dict[str, Any]] = []
    best = None
    objective_function = partial(risk_objective, class_balanced=class_balanced)
    for restart in range(restarts):
        start = _pack(_initial_model(_restart_rng(seed, label, restart), dimension))
        result = minimize(objective_function, start, args=(standardized, block.index_a, block.index_b, block.score,
                                                          target, lam),
                          jac=True, method="L-BFGS-B", options={"gtol": GRADIENT_TOLERANCE, "maxiter": maxiter})
        objective = float(result.fun)
        finite_objective = math.isfinite(objective)
        records.append({"restart": restart, "objective": objective,
                        "objective_finite": finite_objective, "converged": bool(result.success),
                        "iterations": int(result.nit)})
        if finite_objective and (best is None or objective < best.fun):
            best = result
    if best is None:
        raise ValueError(f"{label}: all {restarts} restart objectives are non-finite")
    return RiskFit(model=_unpack(best.x, dimension), objective=float(best.fun), mean=mean, scale=scale, lam=lam,
                   restarts=tuple(records))


def _risk_eta_for(fit: RiskFit, block: PairBlock) -> np.ndarray:
    return risk_eta(fit.model, (block.raw - fit.mean) / fit.scale, block.index_a, block.index_b, block.score)


def _full_head(fit: MultinomialFit, classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Weights and bias over all classes of an S1 head; a class absent from training gets zero weights and the bias
    ABSENT_CLASS_LOGIT."""
    weights = np.zeros((fit.mean.size, classes))
    bias = np.full(classes, ABSENT_CLASS_LOGIT)
    weights[:, fit.present] = fit.weights
    bias[fit.present] = fit.bias
    return weights, bias


def _rebase(weights: np.ndarray, bias: np.ndarray, fit: MultinomialFit, mean: np.ndarray,
            scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weights and bias of a head fitted on (x - fit.mean) / fit.scale, rewritten for (x - mean) / scale, so that the
    logits are unchanged: W' = W * (scale / fit.scale), b' = b + ((mean - fit.mean) / fit.scale) @ W."""
    return weights * (scale / fit.scale)[:, None], bias + ((mean - fit.mean) / fit.scale) @ weights


def equivalent_model(*, side_fit: MultinomialFit, flank_fit: MultinomialFit, mean: np.ndarray, scale: np.ndarray,
                     head: PairHead) -> RiskModel:
    """The risk-model point that reproduces the adopted S1 side and flank heads on the (f) standardization, with the
    (e) pair head."""
    side_weights, side_bias = _rebase(*_full_head(side_fit, len(SIDE_CLASSES)), side_fit, mean, scale)
    flank_weights, flank_bias = _rebase(*_full_head(flank_fit, len(FLANK_CLASSES)), flank_fit, mean, scale)
    return RiskModel(side_weights=side_weights, side_bias=side_bias, flank_weights=flank_weights,
                     flank_bias=flank_bias, head_weights=head.weights, head_bias=head.bias)


def equivalent_objective(block: PairBlock, *, side_fit: MultinomialFit, flank_fit: MultinomialFit, mean: np.ndarray,
                         scale: np.ndarray, head: PairHead, lam: float, class_balanced: bool = False) -> float:
    """(f) objective at the equivalent point, on the same training pairs and lambda."""
    model = equivalent_model(side_fit=side_fit, flank_fit=flank_fit, mean=mean, scale=scale, head=head)
    value, _ = risk_objective(_pack(model), (block.raw - mean) / scale, block.index_a, block.index_b, block.score,
                               block.same.astype(float), lam, class_balanced=class_balanced)
    return float(value)


def optimization_check(fit: RiskFit, equivalent: float) -> dict[str, Any]:
    """OPTIMIZATION_FAILURE when the fitted objective exceeds the equivalent point's by more than the tolerance."""
    status = OPTIMIZED if fit.objective <= equivalent + OBJECTIVE_TOLERANCE else OPTIMIZATION_FAILURE
    return {"status": status, "fitted_objective": fit.objective, "equivalent_objective": equivalent,
            "objective_tolerance": OBJECTIVE_TOLERANCE,
            "restarts": [
                dict(record, objective=repr(record["objective"])) if not record["objective_finite"]
                else dict(record)
                for record in fit.restarts
            ]}


# Identity subsets of the P4 learning curve.

def draw_orders(identities: Sequence[str], seed: int = DEFAULT_SEED) -> list[list[str]]:
    """One seeded permutation of the sorted FIT identities per subset draw."""
    children = np.random.SeedSequence(seed).spawn(CURVE_DRAWS)
    return [[identities[index] for index in np.random.default_rng(child).permutation(len(identities)).tolist()]
            for child in children]


def subset_identities(order: Sequence[str], fraction: float) -> frozenset[str]:
    """The first ceil(fraction * n) identities of a permutation, so the subsets are nested in fraction."""
    return frozenset(order[: math.ceil(fraction * len(order))])


def subset_pairs(rows: PairRows, members: frozenset[str]) -> PairRows:
    """The pairs whose two identities both belong to members; pairs with one identity outside are excluded."""
    inside = np.array([first in members and second in members
                       for first, second in zip(rows.identity_a.tolist(), rows.identity_b.tolist())], dtype=bool)
    return rows.select(inside)


# Document.

def _label(model: str, fraction: float, draw: int | None, lam: float) -> str:
    return f"{model}|fraction={fraction}|draw={'all' if draw is None else draw}|lam={lam!r}"


def _posterior(pair_ids: np.ndarray, probability: np.ndarray) -> dict[str, float | str]:
    return {pair_id: float(value) if math.isfinite(value) else repr(float(value))
            for pair_id, value in zip(pair_ids.tolist(), probability.tolist())}


def _mean_log_loss(eta: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(_bce(eta, target)[0]))


def _record(*, model: str, fraction: float, draw: int | None, lam: float, policy: str, label: str, train: PairBlock,
            tune: PairBlock, holdout: PairBlock, tune_eta: np.ndarray, holdout_eta: np.ndarray,
            extra: Mapping[str, Any]) -> dict[str, Any]:
    same_count = int(np.count_nonzero(train.same))
    return {
        "model": model, "fraction": fraction, "draw": draw, "lam": lam, "lambda_policy": policy, "label": label,
        "training_pairs": len(train), "training_images": int(train.raw.shape[0]),
        "training_class_counts": {SAME_IDENTITY: same_count, DIFFERENT_IDENTITY: len(train) - same_count},
        "tune_mean_log_loss": _mean_log_loss(tune_eta, tune.same.astype(float)),
        "posterior": {"TUNE": _posterior(tune.pair_id, expit(tune_eta)),
                      "HOLDOUT": _posterior(holdout.pair_id, expit(holdout_eta))},
        **extra,
    }


def _select_lambda(records: Sequence[Mapping[str, Any]]) -> float:
    """Lowest finite TUNE mean log-loss; ties go to the larger lambda; raises ValueError if none is finite."""
    finite = [record for record in records if math.isfinite(record["tune_mean_log_loss"])]
    _require(bool(finite), "no lambda has finite TUNE mean log-loss")
    return float(min(finite, key=lambda record: (record["tune_mean_log_loss"], -record["lam"]))["lam"])


def fit_learned(*, fit_pairs: PairRows, tune_pairs: PairRows, holdout_pairs: PairRows,
                fit_probability: Mapping[str, tuple[np.ndarray, float]],
                adopted_probability: Mapping[str, tuple[np.ndarray, float]], features: Mapping[str, np.ndarray],
                side_fit: MultinomialFit, flank_fit: MultinomialFit, restarts: int = DEFAULT_RESTARTS,
                seed: int = DEFAULT_SEED, maxiter: int = MAX_ITERATIONS, lam_grid: Sequence[float] = Q2_LAMBDA_GRID,
                progress: Callable[[str], None] | None = None, class_balanced: bool = False) -> dict[str, Any]:
    """Fits of (e) and (f) for the learned document (PRD "Q2 protocol", learned gates and P4).

    FIT pairs use fit_probability (out-of-fold S1 predictions); TUNE and HOLDOUT pairs use adopted_probability. features
    holds the raw feature row of every image used. lambda is chosen on TUNE log-loss over the full FIT grid, then reused
    for the 25% and 50% identity subsets. Each (f) fit records its optimization check against the equivalent point.
    """
    _require(fit_pairs.same is not None and tune_pairs.same is not None, "FIT and TUNE pairs need identity labels")
    _require(holdout_pairs.same is None, "HOLDOUT pairs must be unlabelled")
    _require(restarts >= 1, "restarts must be at least 1")
    report = progress or (lambda message: None)

    fit_block = training_block(fit_pairs, fit_probability, features, "FIT")
    tune = pair_block(tune_pairs, adopted_probability, features)
    holdout = pair_block(holdout_pairs, adopted_probability, features)

    fits: list[dict[str, Any]] = []
    e_heads: dict[float, PairHead] = {}
    e_grid: list[dict[str, Any]] = []
    for lam in lam_grid:
        head = fit_pair_head(fit_block.z, fit_block.same, lam, maxiter=maxiter, class_balanced=class_balanced)
        e_heads[lam] = head
        label = _label("e", FULL_FRACTION, None, lam)
        e_grid.append(_record(
            model="e", fraction=FULL_FRACTION, draw=None, lam=lam, policy="GRID", label=label, train=fit_block,
            tune=tune, holdout=holdout, tune_eta=_head_eta(head, tune), holdout_eta=_head_eta(head, holdout),
            extra={"head": _head_json(head)},
        ))
        report(f"{label}: TUNE mean log-loss {e_grid[-1]['tune_mean_log_loss']:.6f}")
    e_lambda = _select_lambda(e_grid)
    fits.extend(e_grid)

    f_grid: list[dict[str, Any]] = []
    for lam in lam_grid:
        label = _label("f", FULL_FRACTION, None, lam)
        f_grid.append(_risk_record(
            label=label, model="f", fraction=FULL_FRACTION, draw=None, lam=lam, policy="GRID", train=fit_block,
            tune=tune, holdout=holdout, e_head=e_heads[lam], side_fit=side_fit, flank_fit=flank_fit, seed=seed,
            restarts=restarts, maxiter=maxiter, class_balanced=class_balanced,
        ))
        report(f"{label}: TUNE mean log-loss {f_grid[-1]['tune_mean_log_loss']:.6f}, "
               f"{f_grid[-1]['optimization']['status']}")
    f_lambda = _select_lambda(f_grid)
    fits.extend(f_grid)

    identities = sorted(set(fit_pairs.identity_a.tolist()) | set(fit_pairs.identity_b.tolist()))
    orders = draw_orders(identities, seed)
    for fraction in CURVE_FRACTIONS:
        for draw, order in enumerate(orders):
            subset = training_block(subset_pairs(fit_pairs, subset_identities(order, fraction)), fit_probability,
                                    features, f"FIT {fraction} subset draw {draw}")
            label = _label("e", fraction, draw, e_lambda)
            head = fit_pair_head(subset.z, subset.same, e_lambda, maxiter=maxiter, class_balanced=class_balanced)
            fits.append(_record(
                model="e", fraction=fraction, draw=draw, lam=e_lambda, policy="REUSED_FULL_FIT", label=label,
                train=subset, tune=tune, holdout=holdout, tune_eta=_head_eta(head, tune),
                holdout_eta=_head_eta(head, holdout), extra={"head": _head_json(head)},
            ))
            report(f"{label}: TUNE mean log-loss {fits[-1]['tune_mean_log_loss']:.6f}")
            label = _label("f", fraction, draw, f_lambda)
            head_at_f = fit_pair_head(subset.z, subset.same, f_lambda, maxiter=maxiter, class_balanced=class_balanced)
            fits.append(_risk_record(
                label=label, model="f", fraction=fraction, draw=draw, lam=f_lambda, policy="REUSED_FULL_FIT",
                train=subset, tune=tune, holdout=holdout, e_head=head_at_f, side_fit=side_fit,
                flank_fit=flank_fit, seed=seed, restarts=restarts, maxiter=maxiter, class_balanced=class_balanced,
            ))
            report(f"{label}: TUNE mean log-loss {fits[-1]['tune_mean_log_loss']:.6f}, "
                   f"{fits[-1]['optimization']['status']}")

    for record in e_grid + f_grid:
        record["selected"] = record["lam"] == (e_lambda if record["model"] == "e" else f_lambda)
    for record in fits:
        if not math.isfinite(record["tune_mean_log_loss"]):
            record["tune_mean_log_loss"] = None
    config = {
        "restarts": restarts, "seed": seed, "max_iterations": maxiter, "gradient_tolerance": GRADIENT_TOLERANCE,
        "objective_tolerance": OBJECTIVE_TOLERANCE, "lambda_grid": [float(lam) for lam in lam_grid],
        "curve_fractions": list(CURVE_FRACTIONS), "curve_draws": CURVE_DRAWS,
        "absent_class_logit": ABSENT_CLASS_LOGIT,
        "class_balanced": class_balanced,
    }
    return {
        "schema_version": LEARNED_SCHEMA,
        "method_version": LEARNED_METHOD,
        "config": config,
        "config_sha256": _digest(config),
        "restarts": restarts,
        "seed": seed,
        "chosen_lambda": {"e": e_lambda, "f": f_lambda},
        "fit_identities": len(identities),
        "draw_orders": orders,
        "fits": fits,
    }


def _head_json(head: PairHead) -> dict[str, Any]:
    return {"weights": head.weights.tolist(), "bias": head.bias, "objective": head.objective,
            "converged": head.converged, "iterations": head.iterations}


def _risk_record(*, label: str, model: str, fraction: float, draw: int | None, lam: float, policy: str,
                 train: PairBlock, tune: PairBlock, holdout: PairBlock, e_head: PairHead, side_fit: MultinomialFit,
                 flank_fit: MultinomialFit, seed: int, restarts: int, maxiter: int,
                 class_balanced: bool) -> dict[str, Any]:
    fit = fit_risk_model(train, lam=lam, restarts=restarts, label=label, seed=seed, maxiter=maxiter,
                         class_balanced=class_balanced)
    equivalent = equivalent_objective(train, side_fit=side_fit, flank_fit=flank_fit, mean=fit.mean, scale=fit.scale,
                                      head=e_head, lam=lam, class_balanced=class_balanced)
    return _record(
        model=model, fraction=fraction, draw=draw, lam=lam, policy=policy, label=label, train=train, tune=tune,
        holdout=holdout, tune_eta=_risk_eta_for(fit, tune), holdout_eta=_risk_eta_for(fit, holdout),
        extra={"head": {"weights": fit.model.head_weights.tolist(), "bias": fit.model.head_bias,
                        "objective": fit.objective},
               "optimization": optimization_check(fit, equivalent)},
    )
