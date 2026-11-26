"""Side, visibility and flank estimator, stage S1 (PRD "Side and visibility estimator").

Three L2-regularized multinomial logistic heads are trained on frozen features of the provider mask crop:
side (LEFT, RIGHT, FRONT, REAR, OTHER, with pose weak labels for FIT images that have no human label),
visibility and flank (human labels only). The feature set and the side regularization strength are chosen by
identity-grouped 5-fold cross-validation on FIT human labels. TUNE labels are used only for the single test
evaluation, the pair-level check and the report.

estimate_sides takes already-loaded inputs. The CLI (scripts/estimate_sides.py) loads the
plan, features, masks, poses and labels, and adds provenance. Outputs are DERIVED_ESTIMATE values and never
contain human labels.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from pferi.mask_qa import decode_mask
from pferi.p1_check import (
    DEFAULT_REPLICATES, DEFAULT_SEED, INTERVAL_PERCENTILES, LIMITED, OPPOSITE_FLANK, SAME_FLANK, UNKNOWN,
    pair_category, pigeonhole_weights, validate_labels, validate_targets,
)
from pferi.pair_scoring import _atomic_write_npz


METHOD = "pferi.side_estimator.s1"
METHOD_VERSION = "pferi.side_estimator_method.1"
REPORT_SCHEMA = "pferi.side_estimator_report.1"
PREDICTIONS_SCHEMA = "pferi.side_estimator_predictions.1"
CHECKPOINT_SCHEMA = "pferi.side_estimator_checkpoint.1"
STATUS = "DERIVED_ESTIMATE"
SEED = DEFAULT_SEED
REPLICATES = DEFAULT_REPLICATES
ADOPTION_LOWER_BOUND = 0.80
ADOPTED = "ADOPTED"
NOT_ADOPTED = "NOT_ADOPTED"
FIT_ROLE = "FIT"
TUNE_ROLE = "TUNE"
TRAIN_LABEL_ROLE = "TRAIN"
TEST_LABEL_ROLE = "TEST"
SIDE_CLASSES = ("LEFT", "RIGHT", "FRONT", "REAR", "OTHER")
LATERAL_SIDES = ("LEFT", "RIGHT")
VISIBILITY_CLASSES = ("MOST", "PARTIAL", "MINIMAL")
FLANK_CLASSES = ("YES", "NO")
HEAD_CLASSES = {"side": SIDE_CLASSES, "visibility": VISIBILITY_CLASSES, "flank": FLANK_CLASSES}
PAIR_CATEGORIES = (SAME_FLANK, OPPOSITE_FLANK, LIMITED)
FEATURE_DIMENSIONS = {"silhouette": 256, "dino": 768, "miewid": 2152, "all": 3176}
FEATURE_SETS = tuple(FEATURE_DIMENSIONS)
FEATURE_SOURCES = {
    "silhouette": ("silhouette",), "dino": ("dino",), "miewid": ("miewid",), "all": ("dino", "miewid", "silhouette"),
}
LAMBDA_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
N_FOLDS = 5
SILHOUETTE_CELLS = 16
WEAK_REASONS = ("no_pose", "missing_point", "outside_box", "axis_not_horizontal")
MAX_ITERATIONS = 2000
GRADIENT_TOLERANCE = 1e-6
PREDICTION_BATCH = 2048


# Silhouette feature.

def _area_overlap(side: int, cells: int = SILHOUETTE_CELLS) -> np.ndarray:
    """Overlap of each source pixel with each output cell, in 1/cells pixel units (exact integers).

    Output cell j spans [j * side, (j + 1) * side) and source pixel i spans [cells * i, cells * (i + 1)), both
    in these units. Each row sums to side. Exact area coverage is used instead of PIL's BOX filter, which is
    not mirror-symmetric for non-integer scale factors.
    """
    cell = np.arange(cells)[:, None]
    pixel = np.arange(side)[None, :]
    low = np.maximum(cells * pixel, cell * side)
    high = np.minimum(cells * (pixel + 1), (cell + 1) * side)
    return np.maximum(high - low, 0)


def silhouette_feature(support: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return the 256 silhouette values of a boolean mask and its bounding box [x0, x1) x [y0, y1).

    The support is cropped to its bounding box, zero-padded to a square of side max(h, w) at offsets
    floor((side - h) / 2) and floor((side - w) / 2), and area-averaged to 16 x 16. Values are row-major.
    Every value is an exact area fraction, so a horizontal flip of a mask whose padding difference is even
    mirrors the feature exactly.
    """
    yy, xx = np.nonzero(support)
    if yy.size == 0:
        raise ValueError("mask support is empty")
    x0, x1 = int(xx.min()), int(xx.max()) + 1
    y0, y1 = int(yy.min()), int(yy.max()) + 1
    crop = support[y0:y1, x0:x1].astype(np.float64)
    height, width = crop.shape
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    overlap = _area_overlap(side).astype(np.float64)
    covered = overlap[:, top:top + height] @ crop @ overlap[:, left:left + width].T
    values = (covered / float(side * side)).astype(np.float32).reshape(-1)
    return values, (x0, y0, x1, y1)


# Pose and weak side labels.

def _finite_pair(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item)
                    for item in value))


def parse_pose(text: str) -> dict[str, tuple[float, float]]:
    """Provider pose: an empty string, or a JSON object mapping keypoint names to [x, y] in native pixels."""
    if not text.strip():
        return {}
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("provider pose must be a JSON object")
    points = {}
    for name, value in payload.items():
        if not _finite_pair(value):
            raise ValueError(f"provider pose point {name!r} must be [x, y] with finite numbers")
        points[name] = (float(value[0]), float(value[1]))
    return points


def unfiltered_side(points: Mapping[str, tuple[float, float]]) -> str | None:
    """Pose rule without filters: LEFT when the nose lies left of the tailbase, otherwise RIGHT.

    Returns None when either keypoint is missing.
    """
    if "nose" not in points or "tailbase" not in points:
        return None
    return "LEFT" if points["nose"][0] - points["tailbase"][0] < 0 else "RIGHT"


def pose_side(points: Mapping[str, tuple[float, float]]) -> str | None:
    """Matcher-independent side from the provider skeleton, without the mask-box check.

    LEFT when the nose lies left of the tail base, RIGHT otherwise; None without both keypoints or when the
    nose-to-tailbase axis is more vertical than horizontal (|dx| < |dy|) or has zero length.
    """
    if "nose" not in points or "tailbase" not in points:
        return None
    dx = points["nose"][0] - points["tailbase"][0]
    dy = points["nose"][1] - points["tailbase"][1]
    if (dx == 0 and dy == 0) or abs(dx) < abs(dy):
        return None
    return "LEFT" if dx < 0 else "RIGHT"


def _inside_box(point: tuple[float, float], bbox: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 <= point[0] < x1 and y0 <= point[1] < y1


def weak_side_decision(points: Mapping[str, tuple[float, float]],
                       bbox: tuple[int, int, int, int]) -> tuple[str | None, str | None]:
    """Filtered pose rule: (side, None) for a kept weak label, or (None, reason) for a removed candidate.

    Both keypoints must lie inside the half-open mask box, and the nose-to-tailbase axis must be at least as
    horizontal as vertical (|dx| >= |dy|). Coincident keypoints have no axis and are counted under the
    axis reason.
    """
    if not points:
        return None, "no_pose"
    if "nose" not in points or "tailbase" not in points:
        return None, "missing_point"
    nose, tailbase = points["nose"], points["tailbase"]
    if not (_inside_box(nose, bbox) and _inside_box(tailbase, bbox)):
        return None, "outside_box"
    dx = nose[0] - tailbase[0]
    dy = nose[1] - tailbase[1]
    if (dx == 0 and dy == 0) or abs(dx) < abs(dy):
        return None, "axis_not_horizontal"
    return ("LEFT" if dx < 0 else "RIGHT"), None


def weak_side_labels(fit_image_ids: Sequence[str], labelled_ids: Iterable[str],
                     points: Mapping[str, Mapping[str, tuple[float, float]]],
                     bboxes: Mapping[str, tuple[int, int, int, int]]) -> tuple[dict[str, str], dict[str, Any]]:
    """Weak LEFT/RIGHT labels for FIT images that have no human label record at all.

    Returns the kept labels and the candidate counts per outcome.
    """
    labelled = set(labelled_ids)
    candidates = [image for image in fit_image_ids if image not in labelled]
    kept: dict[str, str] = {}
    removed = dict.fromkeys(WEAK_REASONS, 0)
    for image in candidates:
        side, reason = weak_side_decision(points[image], bboxes[image])
        if side is None:
            removed[reason] += 1
        else:
            kept[image] = side
    stats = {
        "candidates": len(candidates),
        "kept": len(kept),
        "removed": removed,
        "kept_by_side": {side: sum(1 for value in kept.values() if value == side) for side in LATERAL_SIDES},
    }
    return kept, stats


def training_weights(is_weak: np.ndarray) -> np.ndarray:
    """Human rows weigh 1. Weak rows share the human total equally, so the two totals are equal."""
    is_weak = np.asarray(is_weak, dtype=bool)
    weights = np.ones(is_weak.shape[0])
    weak_count = int(is_weak.sum())
    if weak_count:
        weights[is_weak] = (is_weak.shape[0] - weak_count) / weak_count
    return weights


# Identity folds and feature matrices.

def identity_folds(identities: Iterable[str], seed: int = SEED) -> dict[str, int]:
    """Fold of each identity: the rank of its seeded digest modulo N_FOLDS, so each identity is in one fold."""
    ordered = sorted(
        set(identities),
        key=lambda identity: hashlib.sha256(f"{seed}:side_fold:{identity}".encode("utf-8")).hexdigest(),
    )
    return {identity: rank % N_FOLDS for rank, identity in enumerate(ordered)}


def feature_matrix(feature_set: str, image_ids: Sequence[str],
                   sources: Mapping[str, Mapping[str, np.ndarray]]) -> np.ndarray:
    """Rows of the named feature set, in image_ids order, as float64."""
    names = FEATURE_SOURCES[feature_set]
    rows = [np.concatenate([sources[name][image] for name in names]) for image in image_ids]
    return np.asarray(rows, dtype=np.float64).reshape(len(image_ids), FEATURE_DIMENSIONS[feature_set])


# Multinomial logistic regression.

@dataclass(frozen=True)
class MultinomialFit:
    n_classes: int
    present: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    lam: float
    converged: bool
    iterations: int
    rows: int


def _objective(theta: np.ndarray, features: np.ndarray, targets: np.ndarray, row_weight: np.ndarray,
               lam: float) -> tuple[float, np.ndarray]:
    """Weighted mean cross-entropy plus (lam / 2) * ||W||^2 (bias unpenalized), with its analytic gradient."""
    dimension, classes = features.shape[1], targets.shape[1]
    weights = theta[:dimension * classes].reshape(dimension, classes)
    bias = theta[dimension * classes:]
    logits = features @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    log_probability = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    loss = -np.sum(row_weight * np.sum(targets * log_probability, axis=1)) + 0.5 * lam * np.sum(weights * weights)
    residual = (np.exp(log_probability) - targets) * row_weight[:, None]
    gradient = np.concatenate([(features.T @ residual + lam * weights).ravel(), residual.sum(axis=0)])
    return loss, gradient


def fit_multinomial(features: np.ndarray, labels: np.ndarray, sample_weight: np.ndarray, *, n_classes: int,
                    lam: float) -> MultinomialFit:
    """Fit on standardized features (training-row mean and std; zero std becomes 1) by L-BFGS-B.

    Classes without training rows are dropped and get probability 0 at prediction. Non-convergence is
    recorded in the fit and does not raise.
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    rows, dimension = features.shape
    if rows == 0 or not sample_weight.sum() > 0:
        raise ValueError("a logistic fit needs training rows with positive total weight")
    present = np.unique(labels)
    targets = np.zeros((rows, present.size))
    targets[np.arange(rows), np.searchsorted(present, labels)] = 1.0
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    standard = (features - mean) / scale
    start = np.zeros(dimension * present.size + present.size)
    result = minimize(
        _objective, start, args=(standard, targets, sample_weight / sample_weight.sum(), lam), jac=True,
        method="L-BFGS-B", options={"gtol": GRADIENT_TOLERANCE, "maxiter": MAX_ITERATIONS},
    )
    split = dimension * present.size
    return MultinomialFit(
        n_classes=n_classes, present=present, mean=mean, scale=scale,
        weights=result.x[:split].reshape(dimension, present.size), bias=result.x[split:], lam=lam,
        converged=bool(result.success), iterations=int(result.nit), rows=rows,
    )


def predict_proba(fit: MultinomialFit, features: np.ndarray) -> np.ndarray:
    """Class probabilities over all n_classes; absent classes have probability 0."""
    standard = (np.asarray(features, dtype=np.float64) - fit.mean) / fit.scale
    logits = standard @ fit.weights + fit.bias
    logits -= logits.max(axis=1, keepdims=True)
    probability = np.exp(logits)
    probability /= probability.sum(axis=1, keepdims=True)
    full = np.zeros((probability.shape[0], fit.n_classes))
    full[:, fit.present] = probability
    return full


def _predict_all(fit: MultinomialFit, feature_set: str, image_ids: Sequence[str],
                 sources: Mapping[str, Mapping[str, np.ndarray]]) -> np.ndarray:
    blocks = [
        predict_proba(fit, feature_matrix(feature_set, image_ids[start:start + PREDICTION_BATCH], sources))
        for start in range(0, len(image_ids), PREDICTION_BATCH)
    ]
    return np.vstack(blocks)


# Cross-validation and selection.

def _fit_entry(head: str, feature_set: str, lam: float, fold: int | str, fit: MultinomialFit) -> dict[str, Any]:
    return {"head": head, "feature_set": feature_set, "lambda": lam, "fold": fold,
            "converged": fit.converged, "iterations": fit.iterations, "training_rows": fit.rows}


def _cross_validated(features: np.ndarray, target: np.ndarray, is_weak: np.ndarray, folds: np.ndarray, *,
                     trainable: np.ndarray, evaluable: np.ndarray, n_classes: int, lam: float, head: str,
                     feature_set: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Held-out class probabilities for evaluable rows, one identity-disjoint fold at a time."""
    probability = np.full((features.shape[0], n_classes), np.nan)
    entries = []
    for fold in range(N_FOLDS):
        train = trainable & (folds != fold)
        held_out = evaluable & (folds == fold)
        fit = fit_multinomial(features[train], target[train], training_weights(is_weak[train]),
                              n_classes=n_classes, lam=lam)
        entries.append(_fit_entry(head, feature_set, lam, fold, fit))
        if held_out.any():
            probability[held_out] = predict_proba(fit, features[held_out])
    return probability, entries


def _correct_count(probability: np.ndarray, target: np.ndarray, evaluable: np.ndarray) -> int:
    return int(np.sum(np.argmax(probability[evaluable], axis=1) == target[evaluable]))


def _mean_log_loss(probability: np.ndarray, target: np.ndarray, evaluable: np.ndarray) -> float:
    """Pooled mean negative log probability of the true class; inf when a true class was absent in training."""
    rows = np.flatnonzero(evaluable)
    if rows.size == 0:
        raise ValueError("no held-out rows to score")
    with np.errstate(divide="ignore"):
        return float(np.mean(-np.log(probability[rows, target[rows]])))


def choose_side_configuration(entries: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Most CV-correct lateral predictions. Ties go to fewer dimensions, then to the larger lambda."""
    return min(entries, key=lambda entry: (-entry["cv_lateral_correct"], entry["dimensions"], -entry["lambda"]))


def choose_lambda(entries: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Lowest pooled CV mean log loss. Ties go to the larger lambda."""
    return min(entries, key=lambda entry: (entry["cv_mean_log_loss"], -entry["lambda"]))


def adoption_status(lateral_lower_bound: float) -> str:
    """ADOPTED only when the lateral accuracy 95% lower bound reaches ADOPTION_LOWER_BOUND."""
    return ADOPTED if lateral_lower_bound >= ADOPTION_LOWER_BOUND else NOT_ADOPTED


# Intervals.

def _percentile_interval(values: Sequence[float]) -> list[float] | None:
    if not values:
        return None
    lower, upper = np.percentile(np.asarray(values, dtype=float), INTERVAL_PERCENTILES)
    return [float(lower), float(upper)]


def identity_interval(correct: Sequence[float], identities: Sequence[str], *, seed: int = SEED,
                      replicates: int = REPLICATES) -> dict[str, Any]:
    """Accuracy over rows with an identity-cluster bootstrap interval.

    Each replicate draws identities with replacement and computes sum(m_id * correct_id) / sum(m_id * n_id),
    where m_id is the draw count of identity id, correct_id its correct rows and n_id its rows.
    """
    correct_array = np.asarray(correct, dtype=float)
    names = sorted(set(identities))
    position = {name: index for index, name in enumerate(names)}
    codes = np.asarray([position[name] for name in identities], dtype=int)
    rows_per_identity = np.bincount(codes, minlength=len(names)).astype(float)
    correct_per_identity = np.bincount(codes, weights=correct_array, minlength=len(names))
    report: dict[str, Any] = {
        "correct": int(correct_array.sum()), "total": int(correct_array.size), "identities": len(names),
        "accuracy": None, "interval_95": None, "replicates": replicates, "undefined_replicates": 0,
    }
    if correct_array.size == 0:
        return report
    report["accuracy"] = float(correct_array.sum() / correct_array.size)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(names), size=len(names)), minlength=len(names))
        denominator = float(multiplicity @ rows_per_identity)
        if denominator == 0.0:
            report["undefined_replicates"] += 1
            continue
        values.append(float(multiplicity @ correct_per_identity) / denominator)
    report["interval_95"] = _percentile_interval(values)
    return report


def _pigeonhole_intervals(columns: Sequence[np.ndarray], index_a: np.ndarray, index_b: np.ndarray,
                          identity_count: int, *, seed: int, replicates: int) -> tuple[list, int]:
    """Two-way pigeonhole bootstrap intervals for pair-weighted means of several per-pair columns."""
    rng = np.random.default_rng(seed)
    samples: list[list[float]] = [[] for _ in columns]
    undefined = 0
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, identity_count, size=identity_count), minlength=identity_count)
        weight = pigeonhole_weights(multiplicity, index_a, index_b)
        total = float(weight.sum())
        if total == 0.0:
            undefined += 1
            continue
        for sample, column in zip(samples, columns):
            sample.append(float(weight @ column) / total)
    return [_percentile_interval(sample) for sample in samples], undefined


# Pair evidence.

def pair_probabilities(side_a: np.ndarray, flank_a: np.ndarray, side_b: np.ndarray,
                       flank_b: np.ndarray) -> np.ndarray:
    """(P_SAME_FLANK, P_OPPOSITE_FLANK, P_LIMITED) per pair, from side probabilities (..., 5) and P(flank YES).

    P_SAME = f1 f2 (p1L p2L + p1R p2R), P_OPP = f1 f2 (p1L p2R + p1R p2L), and P_LIMITED is the remainder.
    """
    left, right = SIDE_CLASSES.index("LEFT"), SIDE_CLASSES.index("RIGHT")
    flank = flank_a * flank_b
    same = flank * (side_a[..., left] * side_b[..., left] + side_a[..., right] * side_b[..., right])
    opposite = flank * (side_a[..., left] * side_b[..., right] + side_a[..., right] * side_b[..., left])
    return np.stack([same, opposite, 1.0 - same - opposite], axis=-1)


def pair_check(pairs: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, str]],
               predictions: Mapping[str, Mapping[str, Any]], identity_of: Mapping[str, str], *,
               seed: int = SEED, replicates: int = REPLICATES) -> dict[str, Any]:
    """Compare the most probable pair category with the human pair category on the given target pairs.

    predictions maps each image to its side probabilities ("side") and P(flank YES) ("flank_yes"). Pairs
    whose human category is UNKNOWN are excluded. Reported only; it does not affect adoption.
    """
    scored = []
    for pair in pairs:
        category = pair_category(labels.get(pair["image_a"]), labels.get(pair["image_b"]))
        if category != UNKNOWN:
            scored.append((pair, category))
    report: dict[str, Any] = {
        "target_pairs": len(pairs), "pairs": len(scored), "excluded_unknown_pairs": len(pairs) - len(scored),
        "categories": list(PAIR_CATEGORIES), "agreement": None, "confusion": None, "brier_same_flank": None,
        "identities": 0, "replicates": replicates, "undefined_replicates": 0,
    }
    if not scored:
        return report
    image_a = [pair["image_a"] for pair, _ in scored]
    image_b = [pair["image_b"] for pair, _ in scored]
    probability = pair_probabilities(
        np.asarray([predictions[image]["side"] for image in image_a], dtype=float),
        np.asarray([predictions[image]["flank_yes"] for image in image_a], dtype=float),
        np.asarray([predictions[image]["side"] for image in image_b], dtype=float),
        np.asarray([predictions[image]["flank_yes"] for image in image_b], dtype=float),
    )
    predicted = np.argmax(probability, axis=1)
    human = np.asarray([PAIR_CATEGORIES.index(category) for _, category in scored])
    agree = (predicted == human).astype(float)
    brier_terms = (probability[:, 0] - (human == 0).astype(float)) ** 2
    confusion = [[int(np.sum((human == row) & (predicted == column))) for column in range(3)] for row in range(3)]
    names = sorted({identity_of[image] for image in image_a + image_b})
    position = {name: index for index, name in enumerate(names)}
    index_a = np.asarray([position[identity_of[image]] for image in image_a], dtype=int)
    index_b = np.asarray([position[identity_of[image]] for image in image_b], dtype=int)
    (agreement_interval, brier_interval), undefined = _pigeonhole_intervals(
        [agree, brier_terms], index_a, index_b, len(names), seed=seed, replicates=replicates,
    )
    report.update({
        "agreement": {"value": float(agree.mean()), "interval_95": agreement_interval},
        "confusion": {"rows": "human", "columns": "predicted", "categories": list(PAIR_CATEGORIES),
                      "counts": confusion},
        "brier_same_flank": {"value": float(brier_terms.mean()), "interval_95": brier_interval},
        "identities": len(names), "undefined_replicates": undefined,
    })
    return report


# Orchestration.

def _require_coverage(image_ids: Sequence[str], sources: Mapping[str, Mapping[str, Any]]) -> None:
    for name, mapping in sources.items():
        missing = [image for image in image_ids if image not in mapping]
        if missing:
            raise ValueError(f"{len(missing)} planned images lack {name}, for example {missing[:5]}")


def _checked_labels(labels_doc: Mapping[str, Any], images: Mapping[str, Mapping[str, Any]]) -> dict[str, dict]:
    """First-pass human labels. TRAIN labels must sit on FIT plan images and TEST labels on TUNE ones."""
    labels = validate_labels(labels_doc)
    expected_role = {TRAIN_LABEL_ROLE: FIT_ROLE, TEST_LABEL_ROLE: TUNE_ROLE}
    for image, label in labels.items():
        if image not in images:
            raise ValueError(f"labelled image {image} is absent from the plan")
        if label.get("role") not in expected_role:
            raise ValueError(f"label for {image} has unknown role {label.get('role')!r}")
        if images[image]["role"] != expected_role[label["role"]]:
            raise ValueError(
                f"{label['role']} label for {image} sits on a {images[image]['role']} plan image")
    return {image: dict(label) for image, label in labels.items()}


def _field_targets(fit_ids: Sequence[str], labels: Mapping[str, Mapping[str, str]], field: str,
                   classes: Sequence[str]) -> np.ndarray:
    index = {value: position for position, value in enumerate(classes)}
    return np.asarray([
        index[labels[image][field]] if image in labels and labels[image][field] != UNKNOWN else -1
        for image in fit_ids
    ], dtype=int)


def _side_targets(fit_ids: Sequence[str], labels: Mapping[str, Mapping[str, str]],
                  weak: Mapping[str, str]) -> tuple[np.ndarray, np.ndarray]:
    index = {value: position for position, value in enumerate(SIDE_CLASSES)}
    target = np.full(len(fit_ids), -1, dtype=int)
    is_weak = np.zeros(len(fit_ids), dtype=bool)
    for row, image in enumerate(fit_ids):
        if image in labels:
            if labels[image]["side"] != UNKNOWN:
                target[row] = index[labels[image]["side"]]
        elif image in weak:
            target[row] = index[weak[image]]
            is_weak[row] = True
    return target, is_weak


def _select_side(fit_ids: Sequence[str], sources: Mapping[str, Mapping[str, np.ndarray]],
                 side_target: np.ndarray, is_weak: np.ndarray, folds: np.ndarray,
                 log: list[dict]) -> tuple[Mapping[str, Any], list[dict]]:
    """Feature set and side lambda by pooled CV lateral accuracy on FIT human labels."""
    trainable = side_target >= 0
    lateral = trainable & ~is_weak & np.isin(side_target, [SIDE_CLASSES.index(side) for side in LATERAL_SIDES])
    if not lateral.any():
        raise ValueError("FIT human labels contain no lateral image; the side head cannot be selected")
    entries = []
    for feature_set in FEATURE_SETS:
        features = feature_matrix(feature_set, fit_ids, sources)
        for lam in LAMBDA_GRID:
            probability, fits = _cross_validated(
                features, side_target, is_weak, folds, trainable=trainable, evaluable=lateral,
                n_classes=len(SIDE_CLASSES), lam=lam, head="side", feature_set=feature_set,
            )
            log.extend(fits)
            correct = _correct_count(probability, side_target, lateral)
            total = int(lateral.sum())
            entries.append({
                "feature_set": feature_set, "dimensions": FEATURE_DIMENSIONS[feature_set], "lambda": lam,
                "cv_lateral_correct": correct, "cv_lateral_total": total,
                "cv_lateral_accuracy": correct / total,
                "non_converged_folds": [entry["fold"] for entry in fits if not entry["converged"]],
            })
    return choose_side_configuration(entries), entries


def _json_loss(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of a log-loss table row with a non-finite loss (a class absent in training) written as null."""
    loss = entry["cv_mean_log_loss"]
    return {**entry, "cv_mean_log_loss": float(loss) if math.isfinite(loss) else None}


def _lambda_table(head: str, features: np.ndarray, target: np.ndarray, n_classes: int, folds: np.ndarray,
                  feature_set: str, log: list[dict]) -> list[dict[str, Any]]:
    """Pooled CV mean log loss of a human-label head over the lambda grid."""
    trainable = target >= 0
    no_weak = np.zeros(target.shape[0], dtype=bool)
    entries = []
    for lam in LAMBDA_GRID:
        probability, fits = _cross_validated(
            features, target, no_weak, folds, trainable=trainable, evaluable=trainable, n_classes=n_classes,
            lam=lam, head=head, feature_set=feature_set,
        )
        log.extend(fits)
        entries.append({
            "lambda": lam, "cv_rows": int(trainable.sum()),
            "cv_mean_log_loss": _mean_log_loss(probability, target, trainable),
            "non_converged_folds": [entry["fold"] for entry in fits if not entry["converged"]],
        })
    return entries


def _metric(rows: Sequence[str], correct: Sequence[bool], images: Mapping[str, Mapping[str, Any]], *,
            seed: int, replicates: int) -> dict[str, Any]:
    return identity_interval([float(value) for value in correct], [images[image]["identity"] for image in rows],
                             seed=seed, replicates=replicates)


def _majority_side(labels: Mapping[str, Mapping[str, str]]) -> str:
    counts = Counter(
        label["side"] for label in labels.values()
        if label["role"] == TRAIN_LABEL_ROLE and label["side"] != UNKNOWN
    )
    return max(SIDE_CLASSES, key=lambda side: (counts[side], -SIDE_CLASSES.index(side)))


@dataclass(frozen=True)
class _TrainingData:
    points: dict[str, dict[str, tuple[float, float]]]
    bboxes: dict[str, tuple[int, int, int, int]]
    sources: dict[str, Mapping[str, np.ndarray]]
    fit_ids: list[str]
    folds: np.ndarray
    weak_stats: dict[str, Any]
    side_target: np.ndarray
    is_weak: np.ndarray
    visibility_target: np.ndarray
    flank_target: np.ndarray


def _image_inputs(image_ids: Sequence[str], feature_sets: Mapping[str, Mapping[str, np.ndarray]],
                  mask_texts: Mapping[str, str], pose_texts: Mapping[str, str]) -> tuple[dict, dict, dict]:
    silhouettes = {image: silhouette_feature(decode_mask(mask_texts[image])) for image in image_ids}
    points = {image: parse_pose(pose_texts[image]) for image in image_ids}
    bboxes = {image: bbox for image, (_, bbox) in silhouettes.items()}
    sources = {
        "silhouette": {image: vector for image, (vector, _) in silhouettes.items()},
        "dino": feature_sets["dino"], "miewid": feature_sets["miewid"],
    }
    return sources, points, bboxes


def _training_data(images: Mapping[str, Mapping[str, Any]], image_ids: Sequence[str],
                   feature_sets: Mapping[str, Mapping[str, np.ndarray]], mask_texts: Mapping[str, str],
                   pose_texts: Mapping[str, str], labels: Mapping[str, Mapping[str, str]],
                   seed: int) -> _TrainingData:
    """Feature sources, FIT identity folds and the three head targets, shared by S1 and its cross-fit."""
    sources, points, bboxes = _image_inputs(image_ids, feature_sets, mask_texts, pose_texts)
    fit_ids = [image for image in image_ids if images[image]["role"] == FIT_ROLE]
    folds_by_identity = identity_folds((images[image]["identity"] for image in fit_ids), seed)
    folds = np.asarray([folds_by_identity[images[image]["identity"]] for image in fit_ids], dtype=int)
    weak, weak_stats = weak_side_labels(fit_ids, labels.keys(), points, bboxes)
    side_target, is_weak = _side_targets(fit_ids, labels, weak)
    return _TrainingData(
        points=points, bboxes=bboxes, sources=sources, fit_ids=fit_ids, folds=folds, weak_stats=weak_stats,
        side_target=side_target, is_weak=is_weak,
        visibility_target=_field_targets(fit_ids, labels, "visibility", VISIBILITY_CLASSES),
        flank_target=_field_targets(fit_ids, labels, "flank", FLANK_CLASSES),
    )


def estimate_sides(*, plan: Mapping[str, Any], feature_sets: Mapping[str, Mapping[str, np.ndarray]],
                   mask_texts: Mapping[str, str], pose_texts: Mapping[str, str], labels_doc: Mapping[str, Any],
                   targets_doc: Mapping[str, Any], seed: int = SEED,
                   replicates: int = REPLICATES) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run stage S1 and return (report, predictions). Pure: the same inputs give the same outputs.

    The plan supplies roles and identities. feature_sets supplies the MiewID and DINOv2 rows of every planned
    image, mask_texts its provider mask and pose_texts its provider pose. Missing rows fail loudly.
    """
    images = plan["images"]
    image_ids = sorted(images)
    _require_coverage(image_ids, {
        "MiewID features": feature_sets["miewid"], "DINOv2 features": feature_sets["dino"],
        "masks": mask_texts, "poses": pose_texts,
    })
    labels = _checked_labels(labels_doc, images)
    pairs = [pair for pair in validate_targets(targets_doc) if pair["role"] == TUNE_ROLE]
    for pair in pairs:
        for key in ("image_a", "image_b"):
            if pair[key] not in images:
                raise ValueError(f"target pair {pair['pair_id']!r} names an image absent from the plan")

    data = _training_data(images, image_ids, feature_sets, mask_texts, pose_texts, labels, seed)
    points, bboxes, sources, fit_ids, folds = data.points, data.bboxes, data.sources, data.fit_ids, data.folds
    weak_stats, side_target, is_weak = data.weak_stats, data.side_target, data.is_weak
    visibility_target, flank_target = data.visibility_target, data.flank_target

    fit_log: list[dict[str, Any]] = []
    chosen, side_entries = _select_side(fit_ids, sources, side_target, is_weak, folds, fit_log)
    chosen_set, side_lambda = chosen["feature_set"], chosen["lambda"]
    chosen_features = feature_matrix(chosen_set, fit_ids, sources)
    visibility_table = _lambda_table("visibility", chosen_features, visibility_target, len(VISIBILITY_CLASSES),
                                     folds, chosen_set, fit_log)
    flank_table = _lambda_table("flank", chosen_features, flank_target, len(FLANK_CLASSES), folds, chosen_set,
                                fit_log)
    visibility_lambda = choose_lambda(visibility_table)["lambda"]
    flank_lambda = choose_lambda(flank_table)["lambda"]

    side_trainable = side_target >= 0
    visibility_trainable = visibility_target >= 0
    flank_trainable = flank_target >= 0
    side_fit = fit_multinomial(chosen_features[side_trainable], side_target[side_trainable],
                               training_weights(is_weak[side_trainable]), n_classes=len(SIDE_CLASSES),
                               lam=side_lambda)
    visibility_fit = fit_multinomial(chosen_features[visibility_trainable], visibility_target[visibility_trainable],
                                     np.ones(int(visibility_trainable.sum())), n_classes=len(VISIBILITY_CLASSES),
                                     lam=visibility_lambda)
    flank_fit = fit_multinomial(chosen_features[flank_trainable], flank_target[flank_trainable],
                                np.ones(int(flank_trainable.sum())), n_classes=len(FLANK_CLASSES),
                                lam=flank_lambda)
    for head, fit, lam in (("side", side_fit, side_lambda), ("visibility", visibility_fit, visibility_lambda),
                           ("flank", flank_fit, flank_lambda)):
        fit_log.append(_fit_entry(head, chosen_set, lam, "final", fit))

    side_probability = _predict_all(side_fit, chosen_set, image_ids, sources)
    visibility_probability = _predict_all(visibility_fit, chosen_set, image_ids, sources)
    flank_probability = _predict_all(flank_fit, chosen_set, image_ids, sources)
    row_of = {image: row for row, image in enumerate(image_ids)}
    in_training = {
        image: bool(side_trainable[row] or visibility_trainable[row] or flank_trainable[row])
        for row, image in enumerate(fit_ids)
    }

    test_ids = [image for image in image_ids if image in labels and labels[image]["role"] == TEST_LABEL_ROLE]
    predicted_side = {image: SIDE_CLASSES[int(np.argmax(side_probability[row_of[image]]))] for image in test_ids}
    predicted_visibility = {
        image: VISIBILITY_CLASSES[int(np.argmax(visibility_probability[row_of[image]]))] for image in test_ids
    }
    predicted_flank = {image: FLANK_CLASSES[int(np.argmax(flank_probability[row_of[image]]))] for image in test_ids}
    lateral_ids = [image for image in test_ids if labels[image]["side"] in LATERAL_SIDES]
    if not lateral_ids:
        raise ValueError("TEST labels contain no lateral image; lateral accuracy is undefined")
    side_ids = [image for image in test_ids if labels[image]["side"] != UNKNOWN]
    visibility_ids = [image for image in test_ids if labels[image]["visibility"] != UNKNOWN]
    flank_ids = [image for image in test_ids if labels[image]["flank"] != UNKNOWN]
    lateral_metric = _metric(lateral_ids, [predicted_side[i] == labels[i]["side"] for i in lateral_ids], images,
                             seed=seed, replicates=replicates)
    status = adoption_status(lateral_metric["interval_95"][0])
    test = {
        "images": len(test_ids),
        "lateral": lateral_metric,
        "side": _metric(side_ids, [predicted_side[i] == labels[i]["side"] for i in side_ids], images,
                        seed=seed, replicates=replicates),
        "visibility": _metric(visibility_ids,
                              [predicted_visibility[i] == labels[i]["visibility"] for i in visibility_ids],
                              images, seed=seed, replicates=replicates),
        "flank": _metric(flank_ids, [predicted_flank[i] == labels[i]["flank"] for i in flank_ids], images,
                         seed=seed, replicates=replicates),
    }

    majority = _majority_side(labels)
    majority_correct = sum(labels[image]["side"] == majority for image in lateral_ids)
    pose_ids = [image for image in lateral_ids if {"nose", "tailbase"} <= points[image].keys()]
    pose_rule_correct = sum(unfiltered_side(points[image]) == labels[image]["side"] for image in pose_ids)
    estimator_correct = sum(predicted_side[image] == labels[image]["side"] for image in pose_ids)
    comparators = {
        "majority": {"side": majority, "lateral_correct": majority_correct, "lateral_total": len(lateral_ids),
                     "lateral_accuracy": majority_correct / len(lateral_ids)},
        "pose_rule": {
            "images": len(pose_ids), "pose_rule_correct": pose_rule_correct,
            "estimator_correct": estimator_correct,
            "pose_rule_accuracy": pose_rule_correct / len(pose_ids) if pose_ids else None,
            "estimator_accuracy": estimator_correct / len(pose_ids) if pose_ids else None,
        },
    }

    weak_check_ids = [image for image in labels if {"nose", "tailbase"} <= points[image].keys()]
    weak_check_known = [image for image in weak_check_ids if labels[image]["side"] != UNKNOWN]
    unfiltered_table = {side: dict.fromkeys(LATERAL_SIDES, 0) for side in SIDE_CLASSES}
    filtered_table = {side: {**dict.fromkeys(LATERAL_SIDES, 0), "REMOVED": 0} for side in SIDE_CLASSES}
    for image in weak_check_known:
        truth = labels[image]["side"]
        unfiltered_table[truth][unfiltered_side(points[image])] += 1
        kept_side, _ = weak_side_decision(points[image], bboxes[image])
        filtered_table[truth][kept_side or "REMOVED"] += 1

    pair_images = {pair[key] for pair in pairs for key in ("image_a", "image_b")}
    pair_predictions = {
        image: {"side": side_probability[row_of[image]], "flank_yes": float(flank_probability[row_of[image], 0])}
        for image in pair_images
    }
    pair_report = pair_check(pairs, labels, pair_predictions,
                             {image: images[image]["identity"] for image in pair_images},
                             seed=seed, replicates=replicates)

    parameters = {
        "seed": seed, "replicates": replicates, "interval_percentiles": list(INTERVAL_PERCENTILES),
        "lambda_grid": list(LAMBDA_GRID), "folds": N_FOLDS, "feature_dimensions": FEATURE_DIMENSIONS,
        "silhouette_cells": SILHOUETTE_CELLS, "weak_reasons": list(WEAK_REASONS),
        "max_iterations": MAX_ITERATIONS, "gradient_tolerance": GRADIENT_TOLERANCE,
        "adoption_lower_bound": ADOPTION_LOWER_BOUND,
    }
    report = {
        "schema_version": REPORT_SCHEMA,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "status": STATUS,
        "stage": "S1",
        "adoption": {
            "status": status,
            "rule": "lateral accuracy 95% identity-cluster lower bound >= adoption_lower_bound",
            "lateral_lower_bound_95": lateral_metric["interval_95"][0],
            "next_step": None if status == ADOPTED else "stage S2 is required before the estimator is used",
        },
        "selection": {
            "feature_set": chosen_set, "dimensions": FEATURE_DIMENSIONS[chosen_set],
            "side_lambda": side_lambda, "visibility_lambda": visibility_lambda, "flank_lambda": flank_lambda,
            "rule": "side: max pooled FIT CV lateral accuracy, ties to fewer dimensions then larger lambda; "
                    "visibility and flank: min pooled FIT CV mean log loss, ties to larger lambda",
        },
        "config_sha256": hashlib.sha256(json.dumps(parameters, sort_keys=True, separators=(",", ":"))
                                        .encode("utf-8")).hexdigest(),
        "parameters": parameters,
        "cv": {
            "side": side_entries,
            "visibility": [_json_loss(entry) for entry in visibility_table],
            "flank": [_json_loss(entry) for entry in flank_table],
        },
        "fits": fit_log,
        "non_converged_fits": [entry for entry in fit_log if not entry["converged"]],
        "training_rows": {
            "side": {"human": int(np.sum(side_trainable & ~is_weak)), "weak": int(is_weak.sum())},
            "visibility": {"human": int(visibility_trainable.sum())},
            "flank": {"human": int(flank_trainable.sum())},
        },
        "weak_labels": weak_stats,
        "weak_rule_check": {
            "images": len(weak_check_known),
            "excluded_unknown_side": len(weak_check_ids) - len(weak_check_known),
            "unfiltered": unfiltered_table,
            "filtered": filtered_table,
        },
        "test": test,
        "comparators": comparators,
        "pair_check": pair_report,
        "predictions": {"planned_images": len(image_ids), "in_training": sum(in_training.values())},
    }
    predictions = {
        "schema_version": PREDICTIONS_SCHEMA,
        "method": METHOD,
        "status": STATUS,
        "adoption_status": status,
        "chosen_feature_set": chosen_set,
        "chosen_lambda": {"side": side_lambda, "visibility": visibility_lambda, "flank": flank_lambda},
        "predictions": [
            {
                "image_id": image,
                "role": images[image]["role"],
                "side_probabilities": {side: float(side_probability[row, column])
                                       for column, side in enumerate(SIDE_CLASSES)},
                "visibility_probabilities": {value: float(visibility_probability[row, column])
                                             for column, value in enumerate(VISIBILITY_CLASSES)},
                "flank_yes_probability": float(flank_probability[row, 0]),
                "in_training": in_training.get(image, False),
            }
            for row, image in enumerate(image_ids)
        ],
    }
    return report, predictions


OUT_OF_FOLD_SCHEMA = "pferi.side_estimator_out_of_fold.1"


def cross_fit_predictions(*, plan: Mapping[str, Any], feature_sets: Mapping[str, Mapping[str, np.ndarray]],
                          mask_texts: Mapping[str, str], pose_texts: Mapping[str, str],
                          labels_doc: Mapping[str, Any], predictions_doc: Mapping[str, Any],
                          seed: int = SEED) -> dict[str, Any]:
    """Out-of-fold S1 predictions for every FIT image (PRD "Q2 protocol", cross-fitted evidence on FIT).

    The three heads are refitted on each identity-grouped FIT fold with the adopted feature set and lambdas,
    and each FIT image is predicted by the fold model that excludes its identity. Selection is not repeated.
    """
    if predictions_doc.get("schema_version") != PREDICTIONS_SCHEMA:
        raise ValueError(f"predictions schema must be {PREDICTIONS_SCHEMA!r}")
    if predictions_doc.get("adoption_status") != ADOPTED:
        raise ValueError("S1 predictions are not adopted; cross-fitting has nothing to imitate")
    feature_set = predictions_doc["chosen_feature_set"]
    lambdas = predictions_doc["chosen_lambda"]
    images = plan["images"]
    image_ids = sorted(images)
    _require_coverage(image_ids, {
        "MiewID features": feature_sets["miewid"], "DINOv2 features": feature_sets["dino"],
        "masks": mask_texts, "poses": pose_texts,
    })
    labels = _checked_labels(labels_doc, images)
    data = _training_data(images, image_ids, feature_sets, mask_texts, pose_texts, labels, seed)
    features = feature_matrix(feature_set, data.fit_ids, data.sources)
    heads = (
        ("side", data.side_target, data.is_weak, len(SIDE_CLASSES)),
        ("visibility", data.visibility_target, np.zeros(len(data.fit_ids), dtype=bool), len(VISIBILITY_CLASSES)),
        ("flank", data.flank_target, np.zeros(len(data.fit_ids), dtype=bool), len(FLANK_CLASSES)),
    )
    probability = {head: np.full((len(data.fit_ids), n_classes), np.nan) for head, _, _, n_classes in heads}
    log = []
    for fold in range(N_FOLDS):
        held_out = data.folds == fold
        for head, target, is_weak, n_classes in heads:
            train = (target >= 0) & ~held_out
            fit = fit_multinomial(features[train], target[train], training_weights(is_weak[train]),
                                  n_classes=n_classes, lam=float(lambdas[head]))
            log.append(_fit_entry(head, feature_set, float(lambdas[head]), fold, fit))
            probability[head][held_out] = predict_proba(fit, features[held_out])
    return {
        "schema_version": OUT_OF_FOLD_SCHEMA,
        "method": METHOD,
        "status": STATUS,
        "chosen_feature_set": feature_set,
        "chosen_lambda": dict(lambdas),
        "folds": N_FOLDS,
        "seed": seed,
        "fits": log,
        "non_converged_fits": [entry for entry in log if not entry["converged"]],
        "predictions": [
            {
                "image_id": image,
                "fold": int(data.folds[row]),
                "side_probabilities": {side: float(probability["side"][row, column])
                                       for column, side in enumerate(SIDE_CLASSES)},
                "visibility_probabilities": {value: float(probability["visibility"][row, column])
                                             for column, value in enumerate(VISIBILITY_CLASSES)},
                "flank_yes_probability": float(probability["flank"][row, 0]),
            }
            for row, image in enumerate(data.fit_ids)
        ],
    }


ADOPTED_HEAD_TOLERANCE = 1e-6


def adopted_heads(*, plan: Mapping[str, Any], feature_sets: Mapping[str, Mapping[str, np.ndarray]],
                  mask_texts: Mapping[str, str], pose_texts: Mapping[str, str], labels_doc: Mapping[str, Any],
                  predictions_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Refit all three heads on FIT and check that they reproduce the adopted probabilities."""
    if predictions_doc.get("schema_version") != PREDICTIONS_SCHEMA:
        raise ValueError(f"predictions schema must be {PREDICTIONS_SCHEMA!r}")
    if predictions_doc.get("adoption_status") != ADOPTED:
        raise ValueError("S1 predictions are not adopted")
    images = plan["images"]
    image_ids = sorted(images)
    _require_coverage(image_ids, {
        "MiewID features": feature_sets["miewid"], "DINOv2 features": feature_sets["dino"],
        "masks": mask_texts, "poses": pose_texts,
    })
    labels = _checked_labels(labels_doc, images)
    data = _training_data(images, image_ids, feature_sets, mask_texts, pose_texts, labels, SEED)
    feature_set = predictions_doc["chosen_feature_set"]
    lambdas = predictions_doc["chosen_lambda"]
    features = feature_matrix(feature_set, data.fit_ids, data.sources)
    side_trainable = data.side_target >= 0
    visibility_trainable = data.visibility_target >= 0
    flank_trainable = data.flank_target >= 0
    side_fit = fit_multinomial(features[side_trainable], data.side_target[side_trainable],
                               training_weights(data.is_weak[side_trainable]), n_classes=len(SIDE_CLASSES),
                               lam=float(lambdas["side"]))
    visibility_fit = fit_multinomial(features[visibility_trainable], data.visibility_target[visibility_trainable],
                                     np.ones(int(visibility_trainable.sum())), n_classes=len(VISIBILITY_CLASSES),
                                     lam=float(lambdas["visibility"]))
    flank_fit = fit_multinomial(features[flank_trainable], data.flank_target[flank_trainable],
                                np.ones(int(flank_trainable.sum())), n_classes=len(FLANK_CLASSES),
                                lam=float(lambdas["flank"]))
    fits = {"side": side_fit, "visibility": visibility_fit, "flank": flank_fit}
    records = predict_with_checkpoint(fits, feature_set, image_ids, data.sources)
    differences = prediction_differences(records, predictions_doc["predictions"])
    if max(differences.values()) > ADOPTED_HEAD_TOLERANCE:
        raise ValueError(f"refitted heads do not reproduce the adopted predictions: {differences}")
    return {**fits, "feature_set": feature_set, "sources": data.sources}


def save_checkpoint(path: Path, heads: Mapping[str, Any], *, predictions_sha256: str,
                    metadata: Mapping[str, Any]) -> None:
    """Write the three verified heads and their provenance as one atomic NumPy archive."""
    feature_set = heads["feature_set"]
    document = {
        "schema_version": CHECKPOINT_SCHEMA,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "feature_set": feature_set,
        "feature_dimensions": FEATURE_DIMENSIONS[feature_set],
        "class_names": HEAD_CLASSES,
        "predictions_sha256": predictions_sha256,
        "metadata": dict(metadata),
    }
    arrays = {
        f"{head}_{field.name}": np.asarray(getattr(heads[head], field.name))
        for head in HEAD_CLASSES for field in fields(MultinomialFit)
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        # Keep the overwrite check and atomic replacement together for concurrent saves.
        fcntl.flock(directory, fcntl.LOCK_EX)
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite existing output: {path}")
        _atomic_write_npz(path, metadata=np.asarray(json.dumps(document, allow_nan=False)), **arrays)
    finally:
        os.close(directory)


def load_checkpoint(path: Path) -> tuple[dict[str, MultinomialFit], dict[str, Any]]:
    """Read a checkpoint with NumPy's pickle support disabled."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            document = json.loads(archive["metadata"].item())
            if not isinstance(document, dict) or document.get("schema_version") != CHECKPOINT_SCHEMA:
                raise ValueError(f"checkpoint schema must be {CHECKPOINT_SCHEMA!r}")
            feature_set = document["feature_set"]
            dimension = FEATURE_DIMENSIONS.get(feature_set) if isinstance(feature_set, str) else None
            if (document["method"] != METHOD or document["method_version"] != METHOD_VERSION
                    or dimension is None or document["feature_dimensions"] != dimension
                    or document["class_names"] != {head: list(names) for head, names in HEAD_CLASSES.items()}):
                raise ValueError("checkpoint metadata does not match the S1 method")
            if not isinstance(document["predictions_sha256"], str) or not isinstance(document["metadata"], dict):
                raise ValueError("invalid checkpoint provenance")
            fits = {}
            for head, names in HEAD_CLASSES.items():
                values = {field.name: archive[f"{head}_{field.name}"] for field in fields(MultinomialFit)}
                for name in ("n_classes", "lam", "converged", "iterations", "rows"):
                    values[name] = values[name].item()
                present = values["present"]
                if (not isinstance(values["n_classes"], int) or values["n_classes"] != len(names)
                        or present.ndim != 1 or not present.size
                        or present.dtype.kind not in "iu" or np.any(present < 0) or np.any(present >= len(names))
                        or values["weights"].shape != (dimension, present.size)
                        or values["bias"].shape != (present.size,)
                        or values["mean"].shape != (dimension,) or values["scale"].shape != (dimension,)):
                    raise ValueError(f"checkpoint arrays have invalid dimensions or classes for {head}")
                fits[head] = MultinomialFit(**values)
    except KeyError as error:
        raise ValueError(f"checkpoint is missing {error.args[0]}") from error
    return fits, document


def predict_with_checkpoint(fits: Mapping[str, MultinomialFit], feature_set: str, image_ids: Sequence[str],
                            sources: Mapping[str, Mapping[str, np.ndarray]]) -> list[dict[str, Any]]:
    """Predict per-image derived evidence in input order."""
    if len(image_ids) == 0:
        return []
    probabilities = {head: _predict_all(fits[head], feature_set, image_ids, sources) for head in HEAD_CLASSES}
    return [
        {
            "image_id": image,
            "status": STATUS,
            "side_probabilities": dict(zip(SIDE_CLASSES, probabilities["side"][row].tolist())),
            "visibility_probabilities": dict(zip(VISIBILITY_CLASSES, probabilities["visibility"][row].tolist())),
            "flank_yes_probability": float(probabilities["flank"][row, 0]),
        }
        for row, image in enumerate(image_ids)
    ]


def prediction_differences(records: Sequence[Mapping[str, Any]],
                           reference: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Return the largest absolute probability difference per head over the planned images."""
    recorded = {record["image_id"]: record for record in reference}
    if len(recorded) != len(reference) or recorded.keys() != {record["image_id"] for record in records}:
        raise ValueError("S1 prediction records must cover every planned image exactly once")
    differences = dict.fromkeys(HEAD_CLASSES, 0.0)
    for record in records:
        expected = recorded[record["image_id"]]
        gaps = {
            "side": [abs(record["side_probabilities"][name] - expected["side_probabilities"][name])
                     for name in SIDE_CLASSES],
            "visibility": [abs(record["visibility_probabilities"][name] - expected["visibility_probabilities"][name])
                           for name in VISIBILITY_CLASSES],
            "flank": [abs(record["flank_yes_probability"] - expected["flank_yes_probability"])],
        }
        for head, values in gaps.items():
            if not all(map(math.isfinite, values)):
                raise ValueError(f"non-finite {head} probability for {record['image_id']}")
            differences[head] = max(differences[head], *values)
    return differences
