"""Q1 failure decomposition of fixed-matcher errors (PRD "Q1 protocol", frozen 2026-11-22).

Pure functions only. decompose_q1 takes already-loaded documents and returns the report; the output depends
only on those inputs, the seed and the replicate count. The CLI (scripts/decompose_q1.py) loads the files,
refuses unsafe runs and adds provenance.

Error types are analysed within one identity class: false splits over SAME_IDENTITY pairs and false merges
over DIFFERENT_IDENTITY pairs. Evidence categories come from the adopted S1 predictions. Most probable
category is the argmax of the pair probabilities, the first category winning ties.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pferi.p1_check import (
    DEFAULT_REPLICATES, DEFAULT_SEED, INTERVAL_PERCENTILES, LIMITED, OPPOSITE_FLANK, SAME_FLANK, UNKNOWN,
    pair_category, pigeonhole_weights, validate_labels, validate_targets, weighted_auc,
)
from pferi.pair_scoring import COUNTERFACTUAL_SCORES_SCHEMA, PLAN_SCHEMA, SCORES_SCHEMA, plan_sha256
from pferi.side_estimator import ADOPTED, PREDICTIONS_SCHEMA, SIDE_CLASSES, pair_probabilities


THRESHOLD = 0.22459454708274787
REPORT_SCHEMA = "pferi.q1_decomposition_report.1"
METHOD_VERSION = "pferi.q1_decomposition_method.1"
ROLES = ("FIT", "TUNE", "HOLDOUT")
CATEGORIES = (SAME_FLANK, OPPOSITE_FLANK, LIMITED)
SAME_INDEX = 0
POOLED = "POOLED"
SAME_IDENTITY = "SAME_IDENTITY"
DIFFERENT_IDENTITY = "DIFFERENT_IDENTITY"
# (error type, whether the analysed pairs are SAME_IDENTITY). A false split is a same-identity pair below the
# threshold; a false merge is a different-identity pair at or above it.
ERROR_TYPES = (("FALSE_SPLIT", True), ("FALSE_MERGE", False))
DECILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MARGIN_BINS = len(DECILE_LEVELS) + 1
SHARPNESS_QUANTILE = 2 / 3
ORIGINAL_TOLERANCE = 1e-12
# Corrected counts solve a linear system; anything above -NEGATIVE_TOLERANCE is treated as round-off zero.
NEGATIVE_TOLERANCE = 1e-9
PREDICTION_SUM_TOLERANCE = 1e-6
FIT_ROLE = "FIT"
TUNE_ROLE = "TUNE"
NOTES = (
    "Pairs are main pairs of the selected role only; diagnostic same-trap pairs are excluded.",
    "Raw reversal rate = reversed errors / errors in covered bins; net = (reversed - expected broken) / the same "
    "errors. Raw broken rate = broken correct pairs / all correct pairs of the class and category. Covered bins "
    "are those holding a correct pair of positive weight.",
    "The bootstrap reports every ratio in each error type's estimates tree, which also includes the corrected "
    "category rates; the protocol asks for the corrected attributable fraction.",
    "Background-only similarity, the trap criterion, the P2 sharpness check and the misclassification transport "
    "check are point estimates; the protocol's uncertainty list does not include them.",
    "Native sharpness UNKNOWN (null) values are excluded from the FIT threshold and from the P2 pairs.",
    "The transport check and the misclassification matrix use TUNE target pairs with a known human category. "
    "For role TUNE the matrix is estimated on the same pairs being analysed, which is a development reference.",
    "Reversal uses the matched threshold T_fg (PRD amendment of 2026-11-22); reversal at the original threshold "
    "is a sensitivity analysis. Reversal results describe dependence on pixels outside the mask; they describe "
    "shared-site background only when the positive control passes.",
    "Rank shift and the positive control use percentiles fixed at the point estimate; the bootstrap reweights "
    "pairs but does not re-rank them.",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _need(mapping: Mapping[str, Any], key: str, what: str) -> Any:
    _require(key in mapping, f"{what} {key!r} is absent")
    return mapping[key]


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator) / float(denominator) if denominator > 0 else None


def _count(value: float) -> int:
    """Counts at unit weights. Rounding removes floating-point noise from the sums."""
    return int(round(float(value)))


def _labelled(values: Sequence[Any]) -> dict[str, Any]:
    return dict(zip(CATEGORIES, values))


# Attributable fraction (PRD "Primary metric").

def expected_errors(n_by_category: Sequence[float], e_by_category: Sequence[float]) -> tuple[float | None, str | None]:
    """E0 = sum over categories of n_c times the SAME_FLANK rate. Undefined without SAME_FLANK pairs."""
    n = np.asarray(n_by_category, dtype=float)
    e = np.asarray(e_by_category, dtype=float)
    rate = _ratio(e[SAME_INDEX], n[SAME_INDEX])
    if rate is None:
        return None, "NO_SAME_FLANK_PAIRS"
    return float(n.sum()) * rate, None


def standardized_expected_errors(n_by_stratum: Any, e_by_stratum: Any,
                                 stratum_names: Sequence[str]) -> tuple[float | None, str | None]:
    """E0 summed within each stratum with that stratum's own SAME_FLANK rate.

    n_by_stratum and e_by_stratum have one row per stratum and one column per category. The result is null with
    the stratum named when a stratum has no SAME_FLANK pair, because no substitute rate is applied.
    """
    n = np.asarray(n_by_stratum, dtype=float).reshape(len(stratum_names), len(CATEGORIES))
    e = np.asarray(e_by_stratum, dtype=float).reshape(len(stratum_names), len(CATEGORIES))
    missing = [name for name, row in zip(stratum_names, n) if row[SAME_INDEX] <= 0]
    if missing:
        return None, "STRATUM_WITHOUT_SAME_FLANK: " + ", ".join(missing)
    rates = e[:, SAME_INDEX] / n[:, SAME_INDEX]
    return float(np.sum(n.sum(axis=1) * rates)), None


def _attributable(errors: float, expected: float | None, reason: str | None) -> tuple[float | None, str | None]:
    if expected is None:
        return None, reason
    if errors <= 0:
        return None, "NO_ERRORS"
    return (errors - expected) / errors, None


def _rate_ratio(errors: np.ndarray, pairs: np.ndarray, index: int) -> float | None:
    """r_c / r_SAME_FLANK; undefined when either rate is undefined or the SAME_FLANK rate is zero."""
    rate = _ratio(errors[index], pairs[index])
    same_rate = _ratio(errors[SAME_INDEX], pairs[SAME_INDEX])
    if rate is None or same_rate is None or same_rate == 0:
        return None
    return rate / same_rate


def attributable_fraction(n_by_category: Sequence[float],
                          e_by_category: Sequence[float]) -> tuple[float | None, str | None]:
    """Crude AF = (E - E0) / E for one identity class, with the reason when undefined."""
    expected, reason = expected_errors(n_by_category, e_by_category)
    return _attributable(float(np.sum(e_by_category)), expected, reason)


# Misclassification correction (PRD "Estimator misclassification").

def misclassification_matrix(human: Sequence[int], estimated: Sequence[int],
                             weights: Sequence[float]) -> np.ndarray | None:
    """M[h, e] = P(estimated e | human h), from weighted pairs. None when a human category has no weight."""
    counts = np.bincount(np.asarray(human, dtype=np.intp) * len(CATEGORIES) + np.asarray(estimated, dtype=np.intp),
                         weights=np.asarray(weights, dtype=float), minlength=len(CATEGORIES) ** 2)
    counts = counts.reshape(len(CATEGORIES), len(CATEGORIES))
    rows = counts.sum(axis=1)
    if np.any(rows <= 0):
        return None
    return counts / rows[:, None]


def _checked_matrix(matrix: np.ndarray) -> np.ndarray:
    try:
        np.linalg.inv(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("the misclassification matrix M is singular; the correction is undefined") from error
    return matrix


def corrected_counts(matrix: np.ndarray, observed: Sequence[float]) -> np.ndarray:
    """Solve M^T t = o for the human-category counts t. Raises numpy.linalg.LinAlgError when M is singular."""
    return np.linalg.solve(matrix.T, np.asarray(observed, dtype=float))


# Margin-matched reversal control (PRD "Background counterfactuals").

def margin_bins(distance: np.ndarray, error: np.ndarray, members: np.ndarray) -> tuple[np.ndarray, list[float] | None]:
    """Decile bins of |score - threshold| over the errors among members.

    Bins are left-closed: [0, q10), [q10, q20), ..., [q90, +inf]. The edges are the numpy quantiles of the
    errors' distances. Returns -1 outside members and the edges, or None when members hold no error.
    """
    bins = np.full(distance.shape, -1, dtype=np.intp)
    errors_here = members & error
    if not np.any(errors_here):
        return bins, None
    edges = np.quantile(distance[errors_here], DECILE_LEVELS)
    bins[members] = np.searchsorted(edges, distance[members], side="right")
    return bins, [float(edge) for edge in edges]


def _bin_sums(bins: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.bincount(bins[mask], weights=weights[mask], minlength=MARGIN_BINS)


def reversal_summary(bins: np.ndarray, error: np.ndarray, reversed_: np.ndarray, broken: np.ndarray,
                     weights: np.ndarray) -> dict[str, Any]:
    """Reversal and matched-control counts for one identity class and category.

    bins holds the margin bin of each member (-1 for non-members). A bin is covered when it holds correct pairs
    with positive weight. The control rate of a covered bin is broken correct pairs over correct pairs in the bin;
    expected_broken applies it to the errors in that bin.
    """
    member = bins >= 0
    correct = member & ~error
    errors_per_bin = _bin_sums(bins, member & error, weights)
    reversed_per_bin = _bin_sums(bins, member & error & reversed_, weights)
    correct_per_bin = _bin_sums(bins, correct, weights)
    broken_per_bin = _bin_sums(bins, correct & broken, weights)
    covered = correct_per_bin > 0
    control = np.zeros(MARGIN_BINS)
    np.divide(broken_per_bin, correct_per_bin, out=control, where=covered)
    return {
        "errors": float(errors_per_bin.sum()),
        "errors_covered": float(errors_per_bin[covered].sum()),
        "errors_uncovered": float(errors_per_bin[~covered].sum()),
        "reversed_covered": float(reversed_per_bin[covered].sum()),
        "expected_broken": float(np.sum(errors_per_bin[covered] * control[covered])),
        "correct": float(correct_per_bin.sum()),
        "broken": float(broken_per_bin.sum()),
        "per_bin": {
            "errors": errors_per_bin, "reversed": reversed_per_bin, "correct": correct_per_bin,
            "broken": broken_per_bin,
            "control_rate": [float(rate) if is_covered else None for rate, is_covered in zip(control, covered)],
        },
    }


def rank_shift_sums(bins: np.ndarray, error: np.ndarray, delta: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Errors' summed rank shift against the margin-matched expectation from correct pairs in the same bins.

    Returns sums over covered bins (bins holding correct pairs of positive weight), so categories can be pooled.
    """
    member = bins >= 0
    correct = member & ~error
    errors_per_bin = _bin_sums(bins, member & error, weights)
    error_delta = _bin_sums(bins, member & error, weights * delta)
    correct_per_bin = _bin_sums(bins, correct, weights)
    correct_delta = _bin_sums(bins, correct, weights * delta)
    covered = correct_per_bin > 0
    control = np.zeros(MARGIN_BINS)
    np.divide(correct_delta, correct_per_bin, out=control, where=covered)
    return {
        "errors_covered": float(errors_per_bin[covered].sum()),
        "error_delta": float(error_delta[covered].sum()),
        "expected_delta": float(np.sum(errors_per_bin[covered] * control[covered])),
    }


def _rank_shift_net(sums: Mapping[str, float]) -> float | None:
    return _ratio(sums["error_delta"] - sums["expected_delta"], sums["errors_covered"])


def positive_control_difference(pairs: _Pairs, delta: np.ndarray, w: np.ndarray) -> float | None:
    """Mean rank shift of same-trap minus different-trap DIFFERENT_IDENTITY pairs (PRD "Positive control")."""
    different = ~pairs.same
    same_trap = different & pairs.same_trap
    other = different & ~pairs.same_trap
    first = _ratio(float(np.sum(w[same_trap] * delta[same_trap])), float(w[same_trap].sum()))
    second = _ratio(float(np.sum(w[other] * delta[other])), float(w[other].sum()))
    if first is None or second is None:
        return None
    return first - second


_POOLED_KEYS = ("errors", "errors_covered", "errors_uncovered", "reversed_covered", "expected_broken", "correct",
                "broken")


def _pool(summaries: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    return {key: float(sum(summary[key] for summary in summaries)) for key in _POOLED_KEYS}


def _net_reversal(summary: Mapping[str, Any]) -> float | None:
    return _ratio(summary["reversed_covered"] - summary["expected_broken"], summary["errors_covered"])


def _summary_details(summary: Mapping[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {
        "errors": _count(summary["errors"]), "errors_covered": _count(summary["errors_covered"]),
        "errors_uncovered": _count(summary["errors_uncovered"]),
        "reversed_covered": _count(summary["reversed_covered"]),
        "expected_broken": float(summary["expected_broken"]), "correct": _count(summary["correct"]),
        "broken": _count(summary["broken"]),
        "raw_broken_rate": _ratio(summary["broken"], summary["correct"]),
    }
    if "per_bin" in summary:
        per_bin = summary["per_bin"]
        details["per_bin"] = {
            "errors": [_count(value) for value in per_bin["errors"]],
            "reversed": [_count(value) for value in per_bin["reversed"]],
            "correct": [_count(value) for value in per_bin["correct"]],
            "broken": [_count(value) for value in per_bin["broken"]],
            "control_rate": per_bin["control_rate"],
        }
    return details


# Pair and target data.

@dataclass(frozen=True)
class _Pairs:
    """Analysed main pairs of one role, in plan order."""

    same: np.ndarray
    stratum: np.ndarray
    strata: tuple[str, ...]
    probability: np.ndarray
    category: np.ndarray
    score: np.ndarray
    score_foreground: np.ndarray
    score_background: np.ndarray
    same_trap: np.ndarray
    index_a: np.ndarray
    index_b: np.ndarray
    identity_count: int
    weaker_sharpness: np.ndarray


@dataclass(frozen=True)
class _Targets:
    """TUNE target pairs with a known human category, for the misclassification matrix."""

    total: int
    excluded_unknown: int
    human: np.ndarray
    estimated: np.ndarray
    same: np.ndarray
    score: np.ndarray
    index_a: np.ndarray
    index_b: np.ndarray
    identity_count: int


@dataclass(frozen=True)
class _Derived:
    """Per-pair quantities fixed at the point estimate, including the margin bins of each class and category."""

    error: np.ndarray
    reversed_: np.ndarray
    broken: np.ndarray
    reversed_original: np.ndarray
    broken_original: np.ndarray
    rank_shift: np.ndarray
    foreground_threshold: float
    background: np.ndarray
    bins: dict[tuple[bool, int], np.ndarray]
    edges: dict[tuple[bool, int], list[float] | None]


def _codes(values: Sequence[str]) -> dict[str, int]:
    return {name: index for index, name in enumerate(sorted(set(values)))}


def _prediction_map(predictions_doc: Mapping[str, Any]) -> dict[str, tuple[np.ndarray, float]]:
    """Image -> (side probabilities in SIDE_CLASSES order, P(flank YES)) from the adopted S1 predictions."""
    _require(predictions_doc.get("schema_version") == PREDICTIONS_SCHEMA,
             f"predictions schema must be {PREDICTIONS_SCHEMA!r}")
    _require(predictions_doc.get("adoption_status") == ADOPTED,
             "S1 predictions are not adopted; the Q1 pair categories are undefined")
    mapping: dict[str, tuple[np.ndarray, float]] = {}
    for record in predictions_doc["predictions"]:
        image = record["image_id"]
        _require(image not in mapping, f"duplicate S1 predictions for {image!r}")
        side = record["side_probabilities"]
        _require(set(side) == set(SIDE_CLASSES), f"{image!r} side probabilities must name {SIDE_CLASSES}")
        vector = np.array([float(side[name]) for name in SIDE_CLASSES], dtype=float)
        _require(bool(np.all(vector >= 0) and abs(vector.sum() - 1.0) <= PREDICTION_SUM_TOLERANCE),
                 f"{image!r} side probabilities are not a distribution")
        flank = float(record["flank_yes_probability"])
        _require(0.0 <= flank <= 1.0, f"{image!r} flank probability is outside [0, 1]")
        mapping[image] = (vector, flank)
    return mapping


def _probabilities(image_a: Sequence[str], image_b: Sequence[str],
                   predictions: Mapping[str, tuple[np.ndarray, float]]) -> np.ndarray:
    """(n, 3) pair category probabilities (SAME_FLANK, OPPOSITE_FLANK, LIMITED)."""
    _require(len(image_a) > 0, "no pairs to assess")
    side_a = np.stack([_need(predictions, image, "S1 prediction for")[0] for image in image_a])
    side_b = np.stack([_need(predictions, image, "S1 prediction for")[0] for image in image_b])
    flank_a = np.array([_need(predictions, image, "S1 prediction for")[1] for image in image_a], dtype=float)
    flank_b = np.array([_need(predictions, image, "S1 prediction for")[1] for image in image_b], dtype=float)
    return pair_probabilities(side_a, flank_a, side_b, flank_b)


def _weaker_sharpness(sharpness: Mapping[str, float | None], image_a: str, image_b: str) -> float:
    values = (_need(sharpness, image_a, "sharpness of"), _need(sharpness, image_b, "sharpness of"))
    return float("nan") if any(value is None for value in values) else float(min(values))


def _check_provenance(plan: Mapping[str, Any], scores_doc: Mapping[str, Any],
                      counterfactual_doc: Mapping[str, Any]) -> None:
    _require(plan.get("schema_version") == PLAN_SCHEMA, f"plan schema must be {PLAN_SCHEMA!r}")
    digest = plan_sha256(dict(plan))
    for label, document, schema in (("scores", scores_doc, SCORES_SCHEMA),
                                    ("counterfactual scores", counterfactual_doc, COUNTERFACTUAL_SCORES_SCHEMA)):
        _require(document.get("schema_version") == schema, f"{label} schema must be {schema!r}")
        _require(document.get("plan_sha256") == digest, f"{label} were not produced from this plan")


def _build_pairs(plan: Mapping[str, Any], role: str, scores_doc: Mapping[str, Any],
                 counterfactual_doc: Mapping[str, Any], predictions: Mapping[str, tuple[np.ndarray, float]],
                 sharpness: Mapping[str, float | None]) -> _Pairs:
    images = plan["images"]
    scored = {pair["pair_id"]: pair for pair in scores_doc["pairs"]}
    counterfactual = {pair["pair_id"]: pair for pair in counterfactual_doc["pairs"]}
    for pair in plan["pairs"]:
        pair_id = pair["pair_id"]
        _require(pair_id in scored and pair_id in counterfactual, f"pair {pair_id!r} lacks scores")
        original = counterfactual[pair_id]
        _require(abs(original["score_original"] - scored[pair_id]["score"]) <= ORIGINAL_TOLERANCE,
                 f"pair {pair_id!r}: score_original differs from the scores.json score")
        _require(original["role"] == pair["role"] and original["pair_class"] == pair["pair_class"],
                 f"pair {pair_id!r}: counterfactual role or class differs from the plan")

    main = [pair for pair in plan["pairs"] if pair["role"] == role]
    _require(main, f"the plan has no main pairs with role {role!r}")
    for pair in main:
        _require(pair["pair_class"] in (SAME_IDENTITY, DIFFERENT_IDENTITY),
                 f"pair {pair['pair_id']!r} has unknown pair_class {pair['pair_class']!r}")
        same_identity = _need(images, pair["image_a"], "plan image")["identity"] == images[pair["image_b"]]["identity"]
        _require(same_identity == (pair["pair_class"] == SAME_IDENTITY),
                 f"pair {pair['pair_id']!r}: pair_class disagrees with the identities")

    image_a = [pair["image_a"] for pair in main]
    image_b = [pair["image_b"] for pair in main]
    identity_code = _codes([images[image]["identity"] for image in image_a + image_b])
    strata = tuple(sorted({pair["stratum"] for pair in main}))
    stratum_code = {name: index for index, name in enumerate(strata)}
    probability = _probabilities(image_a, image_b, predictions)
    return _Pairs(
        same=np.array([pair["pair_class"] == SAME_IDENTITY for pair in main], dtype=bool),
        stratum=np.array([stratum_code[pair["stratum"]] for pair in main], dtype=np.intp),
        strata=strata,
        probability=probability,
        category=np.argmax(probability, axis=1),
        score=np.array([scored[pair["pair_id"]]["score"] for pair in main], dtype=float),
        score_foreground=np.array([counterfactual[pair["pair_id"]]["score_foreground"] for pair in main], dtype=float),
        score_background=np.array([counterfactual[pair["pair_id"]]["score_background"] for pair in main], dtype=float),
        same_trap=np.array([bool(images[a]["trap_id"]) and images[a]["trap_id"] == images[b]["trap_id"]
                            for a, b in zip(image_a, image_b)], dtype=bool),
        index_a=np.array([identity_code[images[a]["identity"]] for a in image_a], dtype=np.intp),
        index_b=np.array([identity_code[images[b]["identity"]] for b in image_b], dtype=np.intp),
        identity_count=len(identity_code),
        weaker_sharpness=np.array([_weaker_sharpness(sharpness, a, b) for a, b in zip(image_a, image_b)],
                                  dtype=float),
    )


def _build_targets(plan: Mapping[str, Any], target_pairs: Sequence[Mapping[str, Any]],
                   labels: Mapping[str, Mapping[str, str]], predictions: Mapping[str, tuple[np.ndarray, float]]
                   ) -> _Targets:
    images = plan["images"]
    tune = [pair for pair in target_pairs if pair["role"] == TUNE_ROLE]
    _require(tune, "the targets contain no TUNE pairs")
    known: list[Mapping[str, Any]] = []
    human: list[int] = []
    excluded = 0
    for pair in tune:
        category = pair_category(labels.get(pair["image_a"]), labels.get(pair["image_b"]))
        if category == UNKNOWN:
            excluded += 1
            continue
        known.append(pair)
        human.append(CATEGORIES.index(category))
    _require(known, "no TUNE target pair has a known human category")
    image_a = [pair["image_a"] for pair in known]
    image_b = [pair["image_b"] for pair in known]
    identity_code = _codes([images[image]["identity"] for image in image_a + image_b])
    probability = _probabilities(image_a, image_b, predictions)
    return _Targets(
        total=len(tune),
        excluded_unknown=excluded,
        human=np.array(human, dtype=np.intp),
        estimated=np.argmax(probability, axis=1),
        same=np.array([pair["identity_reference"] == 1 for pair in known], dtype=bool),
        score=np.array([pair["score"] for pair in known], dtype=float),
        index_a=np.array([identity_code[images[a]["identity"]] for a in image_a], dtype=np.intp),
        index_b=np.array([identity_code[images[b]["identity"]] for b in image_b], dtype=np.intp),
        identity_count=len(identity_code),
    )


def _sharpness_threshold(plan: Mapping[str, Any], sharpness: Mapping[str, float | None]) -> tuple[float, int, int]:
    """Upper tertile of native sharpness over FIT planned images that have a value (UNKNOWN values are excluded)."""
    fit = [image for image, entry in plan["images"].items() if entry["role"] == FIT_ROLE]
    _require(fit, "the plan has no FIT images")
    values = [_need(sharpness, image, "sharpness of FIT image") for image in fit]
    measured = [value for value in values if value is not None]
    _require(measured, "no FIT image has a native sharpness value")
    return float(np.quantile(measured, SHARPNESS_QUANTILE)), len(measured), len(values) - len(measured)


def matched_threshold(counterfactual_doc: Mapping[str, Any]) -> tuple[float, float]:
    """T_fg: the s_fg quantile of TUNE main pairs at the fraction of TUNE main pairs with s_orig below T.

    Uses scores only, never identity labels, so the overall proposal rate under the fill equals the original one.
    Returns (T_fg, that fraction).
    """
    tune = [pair for pair in counterfactual_doc["pairs"] if pair["role"] == TUNE_ROLE]
    _require(tune, "the counterfactual scores hold no TUNE main pairs; T_fg is undefined")
    original = np.array([pair["score_original"] for pair in tune], dtype=float)
    foreground = np.array([pair["score_foreground"] for pair in tune], dtype=float)
    fraction = float(np.mean(original < THRESHOLD))
    return float(np.quantile(foreground, fraction)), fraction


def _percentiles(values: np.ndarray) -> np.ndarray:
    """Mid-rank percentiles in (0, 1); ties share their average rank."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(1, values.size + 1)
    unique, inverse = np.unique(values, return_inverse=True)
    sums = np.bincount(inverse, weights=ranks)
    counts = np.bincount(inverse)
    return (sums / counts)[inverse] / values.size


def _flips(pairs: _Pairs, error: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    correct_side = np.where(pairs.same, pairs.score_foreground >= threshold, pairs.score_foreground < threshold)
    return error & correct_side, ~error & ~correct_side


def _derive(pairs: _Pairs, foreground_threshold: float) -> _Derived:
    below = pairs.score < THRESHOLD
    error = np.where(pairs.same, below, ~below)
    reversed_, broken = _flips(pairs, error, foreground_threshold)
    reversed_original, broken_original = _flips(pairs, error, THRESHOLD)
    # A shared trap can only pull two images together, so the trap criterion applies to false merges only.
    background = reversed_ | (~pairs.same & pairs.same_trap)
    rank_shift = _percentiles(pairs.score) - _percentiles(pairs.score_foreground)
    distance = np.abs(pairs.score - THRESHOLD)
    bins: dict[tuple[bool, int], np.ndarray] = {}
    edges: dict[tuple[bool, int], list[float] | None] = {}
    for same in (True, False):
        for index in range(len(CATEGORIES)):
            members = (pairs.same == same) & (pairs.category == index)
            bins[(same, index)], edges[(same, index)] = margin_bins(distance, error, members)
    return _Derived(error=error, reversed_=reversed_, broken=broken, reversed_original=reversed_original,
                    broken_original=broken_original, rank_shift=rank_shift, foreground_threshold=foreground_threshold,
                    background=background, bins=bins, edges=edges)


# Statistics. Each function takes weights w; the point estimate uses unit weights.

def _correction(pairs: _Pairs, cls: np.ndarray, err: np.ndarray, w: np.ndarray,
                matrix: np.ndarray | None) -> dict[str, Any]:
    """Corrected category counts for one identity class, following the PRD misclassification rule."""
    observed = {
        "all": np.array([w[cls & (pairs.category == k)].sum() for k in range(len(CATEGORIES))], dtype=float),
        "errors": np.array([w[err & (pairs.category == k)].sum() for k in range(len(CATEGORIES))], dtype=float),
    }
    result: dict[str, Any] = {
        "estimated_counts": {key: [_count(value) for value in counts] for key, counts in observed.items()},
        "corrected_counts": None,
        "corrected_rates": dict.fromkeys(CATEGORIES),
        "attributable_fraction": None,
        "attributable_fraction_reason": None,
        "min_corrected_count": None,
    }
    if matrix is None:
        return {**result, "status": "UNDEFINED", "reason": "a human category has no weight in M"}
    try:
        corrected = {key: corrected_counts(matrix, counts) for key, counts in observed.items()}
    except np.linalg.LinAlgError:
        return {**result, "status": "SINGULAR", "reason": "M is singular"}
    lowest = min(float(counts.min()) for counts in corrected.values())
    if lowest < -NEGATIVE_TOLERANCE:
        return {**result, "status": "UNSTABLE", "reason": "a corrected count is negative",
                "min_corrected_count": lowest}
    t_all, t_err = corrected["all"], corrected["errors"]
    af, reason = attributable_fraction(t_all, t_err)
    return {
        **result,
        "status": "OK",
        "reason": None,
        "corrected_counts": {key: [float(value) for value in counts] for key, counts in corrected.items()},
        "corrected_rates": _labelled([_ratio(t_err[k], t_all[k]) for k in range(len(CATEGORIES))]),
        "attributable_fraction": af,
        "attributable_fraction_reason": reason,
        "min_corrected_count": lowest,
    }


def _error_block(pairs: _Pairs, derived: _Derived, w: np.ndarray, name: str, same: bool,
                 matrix: np.ndarray | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Statistics for one error type. Returns (ratio tree, counts and diagnostics).

    The ratio tree is the set of quantities bootstrapped in the uncertainty section. The details are reported at the
    point estimate only.
    """
    cls = pairs.same == same
    err = cls & derived.error
    cat = pairs.category
    weighted_probability = w[:, None] * pairs.probability
    n_c = np.array([w[cls & (cat == k)].sum() for k in range(len(CATEGORIES))], dtype=float)
    e_c = np.array([w[err & (cat == k)].sum() for k in range(len(CATEGORIES))], dtype=float)
    n_x = weighted_probability[cls].sum(axis=0)
    e_x = weighted_probability[err].sum(axis=0)
    n_total = float(w[cls].sum())
    e_total = float(w[err].sum())

    codes = np.unique(pairs.stratum[cls])
    names = [pairs.strata[int(code)] for code in codes]
    stratum_masks = [cls & (pairs.stratum == code) for code in codes]
    error_stratum_masks = [err & (pairs.stratum == code) for code in codes]
    shape = (len(codes), len(CATEGORIES))
    n_sc = np.array([[w[mask & (cat == k)].sum() for k in range(len(CATEGORIES))] for mask in stratum_masks],
                    dtype=float).reshape(shape)
    e_sc = np.array([[w[mask & (cat == k)].sum() for k in range(len(CATEGORIES))]
                     for mask in error_stratum_masks], dtype=float).reshape(shape)
    n_sc_x = np.array([weighted_probability[mask].sum(axis=0) for mask in stratum_masks], dtype=float).reshape(shape)
    e_sc_x = np.array([weighted_probability[mask].sum(axis=0) for mask in error_stratum_masks],
                      dtype=float).reshape(shape)

    crude_mp = expected_errors(n_c, e_c)
    crude_x = expected_errors(n_x, e_x)
    std_mp = standardized_expected_errors(n_sc, e_sc, names)
    std_x = standardized_expected_errors(n_sc_x, e_sc_x, names)
    af = {
        "crude_most_probable": _attributable(e_total, *crude_mp),
        "crude_expected": _attributable(e_total, *crude_x),
        "standardized_most_probable": _attributable(e_total, *std_mp),
        "standardized_expected": _attributable(e_total, *std_x),
    }

    summaries = {
        label: reversal_summary(derived.bins[(same, k)], derived.error, derived.reversed_, derived.broken, w)
        for k, label in enumerate(CATEGORIES)
    }
    pooled = _pool(list(summaries.values()))
    reversal_tree = {
        label: {"raw": _ratio(summary["reversed_covered"], summary["errors_covered"]), "net": _net_reversal(summary)}
        for label, summary in {**summaries, POOLED: pooled}.items()
    }
    original_summaries = [
        reversal_summary(derived.bins[(same, k)], derived.error, derived.reversed_original, derived.broken_original, w)
        for k in range(len(CATEGORIES))
    ]
    original_pooled = _pool(original_summaries)
    shift_sums = [rank_shift_sums(derived.bins[(same, k)], derived.error, derived.rank_shift, w)
                  for k in range(len(CATEGORIES))]
    shift_pooled = {key: sum(item[key] for item in shift_sums) for key in shift_sums[0]}

    correction = _correction(pairs, cls, err, w, matrix)

    evidence_limited = err & (cat != SAME_INDEX)
    same_category = err & (cat == SAME_INDEX)
    background = derived.background
    decomposition_counts = {
        "evidence_limited": float(w[evidence_limited].sum()),
        "background_associated": float(w[same_category & background].sum()),
        "residual": float(w[same_category & ~background].sum()),
    }
    cross_table = {
        "evidence_limited_and_background": float(w[evidence_limited & background].sum()),
        "evidence_limited_not_background": float(w[evidence_limited & ~background].sum()),
        "not_evidence_limited_and_background": float(w[same_category & background].sum()),
        "not_evidence_limited_not_background": float(w[same_category & ~background].sum()),
    }

    tree = {
        "rates": {
            "most_probable": _labelled([_ratio(e_c[k], n_c[k]) for k in range(len(CATEGORIES))]),
            "expected": _labelled([_ratio(e_x[k], n_x[k]) for k in range(len(CATEGORIES))]),
        },
        # Rate ratio against SAME_FLANK: unlike AF, it does not depend on the population's category mix.
        "rate_ratio_vs_same_flank": {
            "most_probable": _labelled([_rate_ratio(e_c, n_c, k) for k in range(len(CATEGORIES))]),
            "expected": _labelled([_rate_ratio(e_x, n_x, k) for k in range(len(CATEGORIES))]),
        },
        "attributable_fraction": {
            "crude": {"most_probable": af["crude_most_probable"][0], "expected": af["crude_expected"][0]},
            "source_standardized": {"most_probable": af["standardized_most_probable"][0],
                                    "expected": af["standardized_expected"][0]},
        },
        "error_shares": {
            "most_probable": _labelled([_ratio(value, e_total) for value in e_c]),
            "expected": _labelled([_ratio(value, e_total) for value in e_x]),
        },
        "decomposition_fractions": {key: _ratio(value, e_total) for key, value in decomposition_counts.items()},
        "reversal": reversal_tree,
        "reversal_at_original_threshold": {
            "raw": _ratio(original_pooled["reversed_covered"], original_pooled["errors_covered"]),
            "net": _net_reversal(original_pooled),
        },
        "rank_shift": {
            **{label: _rank_shift_net(sums) for label, sums in zip(CATEGORIES, shift_sums)},
            POOLED: _rank_shift_net(shift_pooled),
        },
        "misclassification_corrected": {
            "attributable_fraction": correction["attributable_fraction"],
            "rates": correction["corrected_rates"],
        },
    }
    details = {
        "pair_class": SAME_IDENTITY if same else DIFFERENT_IDENTITY,
        "pairs": _count(n_total),
        "errors": _count(e_total),
        "by_category": {
            label: {"pairs": _count(n_c[k]), "errors": _count(e_c[k]),
                    "expected_pairs": float(n_x[k]), "expected_errors": float(e_x[k])}
            for k, label in enumerate(CATEGORIES)
        },
        "by_stratum": {
            stratum: {
                "pairs": _count(w[mask].sum()), "errors": _count(w[error_mask].sum()),
                "pairs_by_category": _labelled([_count(value) for value in n_sc[index]]),
                "errors_by_category": _labelled([_count(value) for value in e_sc[index]]),
            }
            for index, (stratum, mask, error_mask) in enumerate(zip(names, stratum_masks, error_stratum_masks))
        },
        "expected_errors": {
            "crude_most_probable": crude_mp[0], "crude_expected": crude_x[0],
            "standardized_most_probable": std_mp[0], "standardized_expected": std_x[0],
        },
        "attributable_fraction_reasons": {key: value[1] for key, value in af.items()},
        "decomposition_counts": {key: _count(value) for key, value in decomposition_counts.items()},
        "cross_table": {key: _count(value) for key, value in cross_table.items()},
        "reversal": {
            "per_category": {
                label: {**_summary_details(summary), "bin_edges": derived.edges[(same, k)]}
                for k, (label, summary) in enumerate(summaries.items())
            },
            "pooled": _summary_details(pooled),
        },
        "misclassification_correction": correction,
    }
    return tree, details


POSITIVE_CONTROL = "POSITIVE_CONTROL"


def _statistics(pairs: _Pairs, derived: _Derived, w: np.ndarray, matrix: np.ndarray | None) -> dict[str, Any]:
    trees = {name: _error_block(pairs, derived, w, name, same, matrix)[0] for name, same in ERROR_TYPES}
    trees[POSITIVE_CONTROL] = {"rank_shift_difference": positive_control_difference(pairs, derived.rank_shift, w)}
    return trees


def _positive_control_report(pairs: _Pairs, derived: _Derived, interval: list[float] | None) -> dict[str, Any]:
    different = ~pairs.same
    report: dict[str, Any] = {}
    for label, mask in (("same_trap", different & pairs.same_trap), ("different_trap", different & ~pairs.same_trap)):
        report[label] = {
            "pairs": int(mask.sum()),
            "mean_rank_shift": float(derived.rank_shift[mask].mean()) if mask.any() else None,
            "merge_rate_original": _ratio(float((mask & (pairs.score >= THRESHOLD)).sum()), float(mask.sum())),
            "merge_rate_foreground_at_t_fg": _ratio(
                float((mask & (pairs.score_foreground >= derived.foreground_threshold)).sum()), float(mask.sum())),
        }
    difference = positive_control_difference(pairs, derived.rank_shift, np.ones(pairs.same.size))
    return {
        **report,
        "rank_shift_difference": difference,
        "interval_95": interval,
        "status": "UNDEFINED" if interval is None else ("PASS" if interval[0] > 0 else "FAIL"),
        "rule": "PASS when the 95% bootstrap interval of the same-trap minus different-trap mean rank shift lies "
                "above zero",
    }


def _leaves(tree: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, float | None]]:
    for key, value in tree.items():
        path = (*prefix, key)
        if isinstance(value, dict):
            yield from _leaves(value, path)
        else:
            yield "/".join(path), value


def _interval(samples: Sequence[float]) -> list[float] | None:
    if not samples:
        return None
    lower, upper = np.percentile(np.asarray(samples, dtype=float), INTERVAL_PERCENTILES)
    return [float(lower), float(upper)]


def _matrix_or_none(targets: _Targets, weights: np.ndarray) -> np.ndarray | None:
    return misclassification_matrix(targets.human, targets.estimated, weights)


def _bootstrap(pairs: _Pairs, derived: _Derived, targets: _Targets, *, replicates: int, seed: int,
               point: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Two-way pigeonhole bootstrap over identities, with M re-estimated from TUNE target identities.

    The HOLDOUT identities and the TUNE target identities use independent streams spawned from the same seed.
    Each replicate reports every ratio of the statistics tree; an undefined value is counted and excluded.
    """
    holdout_seed, tune_seed = np.random.SeedSequence(seed).spawn(2)
    holdout_rng = np.random.default_rng(holdout_seed)
    tune_rng = np.random.default_rng(tune_seed)
    samples = {path: [] for path, _ in _leaves(point)}
    undefined = dict.fromkeys(samples, 0)
    for _ in range(replicates):
        draws = np.bincount(holdout_rng.integers(0, pairs.identity_count, size=pairs.identity_count),
                            minlength=pairs.identity_count)
        w = pigeonhole_weights(draws, pairs.index_a, pairs.index_b)
        tune_draws = np.bincount(tune_rng.integers(0, targets.identity_count, size=targets.identity_count),
                                 minlength=targets.identity_count)
        tune_w = pigeonhole_weights(tune_draws, targets.index_a, targets.index_b)
        matrix = _matrix_or_none(targets, tune_w)
        for path, value in _leaves(_statistics(pairs, derived, w, matrix)):
            if value is None:
                undefined[path] += 1
            else:
                samples[path].append(value)
    return {
        path: {
            "point": _point_value(point, path),
            "interval_95": _interval(values),
            "defined_replicates": len(values),
            "undefined_replicates": undefined[path],
        }
        for path, values in samples.items()
    }


def _point_value(tree: Mapping[str, Any], path: str) -> float | None:
    node: Any = tree
    for key in path.split("/"):
        node = node[key]
    return node


def _background_only(pairs: _Pairs, derived: _Derived) -> dict[str, Any]:
    different = ~pairs.same
    false_merge = different & derived.error
    correct_rejection = different & ~derived.error
    scored = false_merge | correct_rejection
    background = pairs.score_background

    def summary(mask: np.ndarray) -> dict[str, Any]:
        return {"pairs": int(mask.sum()),
                "mean_score_background": float(background[mask].mean()) if mask.any() else None}

    return {
        "false_merges": summary(false_merge),
        "correct_rejections": summary(correct_rejection),
        "same_trap_different_identity": summary(different & pairs.same_trap),
        "different_trap_different_identity": summary(different & ~pairs.same_trap),
        "auc_false_merge_vs_correct_rejection": weighted_auc(
            background[scored], false_merge[scored], np.ones(int(scored.sum()))),
    }


def _trap_criterion(pairs: _Pairs, derived: _Derived) -> dict[str, int]:
    different = ~pairs.same
    return {
        "different_identity_pairs": int(different.sum()),
        "same_trap_different_identity_pairs": int((different & pairs.same_trap).sum()),
        "false_merges": int((different & derived.error).sum()),
        "same_trap_false_merges": int((different & derived.error & pairs.same_trap).sum()),
    }


def _sharpness_check(pairs: _Pairs, derived: _Derived, threshold: float, *, fit_with: int,
                     fit_without: int) -> dict[str, Any]:
    weaker = pairs.weaker_sharpness
    defined = ~np.isnan(weaker)
    above = defined & (weaker >= threshold)
    category = pairs.category
    error_types = {}
    for name, same in ERROR_TYPES:
        cls = (pairs.same == same) & above
        err = cls & derived.error
        by_category = {}
        for k, label in enumerate(CATEGORIES):
            pairs_here = _count((cls & (category == k)).sum())
            errors_here = _count((err & (category == k)).sum())
            by_category[label] = {"pairs": pairs_here, "errors": errors_here,
                                  "rate": _ratio(errors_here, pairs_here)}
        error_types[name] = {"pairs": _count(cls.sum()), "errors": _count(err.sum()), "by_category": by_category}
    return {
        "threshold": float(threshold),
        "quantile": SHARPNESS_QUANTILE,
        "fit_images_with_value": fit_with,
        "fit_images_without_value": fit_without,
        "main_pairs": int(weaker.size),
        "pairs_without_sharpness": int((~defined).sum()),
        "pairs_at_or_above_threshold": int(above.sum()),
        "error_types": error_types,
    }


def _misclassification_report(targets: _Targets, matrix: np.ndarray) -> dict[str, Any]:
    transport = {}
    for name, same in ERROR_TYPES:
        if same:
            mask = targets.same & (targets.score < THRESHOLD)
        else:
            mask = ~targets.same & (targets.score >= THRESHOLD)
        estimated = np.bincount(targets.estimated[mask], minlength=len(CATEGORIES))
        human = np.bincount(targets.human[mask], minlength=len(CATEGORIES))
        corrected = None
        status = "OK"
        try:
            solved = corrected_counts(matrix, estimated)
            if np.any(solved < -NEGATIVE_TOLERANCE):
                status = "UNSTABLE"
            else:
                corrected = [float(value) for value in solved]
        except np.linalg.LinAlgError:
            status = "SINGULAR"
        transport[name] = {
            "pairs": int(mask.sum()),
            "estimated_counts": _labelled([int(value) for value in estimated]),
            "corrected_counts": None if corrected is None else _labelled(corrected),
            "corrected_status": status,
            "human_counts": _labelled([int(value) for value in human]),
        }
    counts = np.bincount(targets.human * len(CATEGORIES) + targets.estimated,
                         minlength=len(CATEGORIES) ** 2).reshape(len(CATEGORIES), len(CATEGORIES))
    return {
        "matrix": {"rows": "human pair category", "columns": "estimated (most probable) category",
                   "categories": list(CATEGORIES), "values": matrix.tolist()},
        "counts": {"rows": "human pair category", "columns": "estimated (most probable) category",
                   "categories": list(CATEGORIES), "values": counts.tolist()},
        "tune_target_pairs": targets.total,
        "excluded_unknown_human": targets.excluded_unknown,
        "used_pairs": int(targets.human.size),
        "transport_check": transport,
    }


def _config(seed: int, replicates: int) -> dict[str, Any]:
    return {
        "threshold": THRESHOLD,
        "categories": list(CATEGORIES),
        "decile_levels": list(DECILE_LEVELS),
        "margin_bins": MARGIN_BINS,
        "sharpness_quantile": SHARPNESS_QUANTILE,
        "negative_tolerance": NEGATIVE_TOLERANCE,
        "original_score_tolerance": ORIGINAL_TOLERANCE,
        "interval_percentiles": list(INTERVAL_PERCENTILES),
        "required_predictions_status": ADOPTED,
        "seed": seed,
        "replicates": replicates,
        "bootstrap_streams": "SeedSequence(seed).spawn(2): [HOLDOUT identity draws, TUNE target identity draws]",
    }


def decompose_q1(*, plan: Mapping[str, Any], scores_doc: Mapping[str, Any],
                 counterfactual_doc: Mapping[str, Any], predictions_doc: Mapping[str, Any],
                 labels_doc: Mapping[str, Any], targets_doc: Mapping[str, Any],
                 sharpness: Mapping[str, float | None], role: str, seed: int = DEFAULT_SEED,
                 replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """Compute the Q1 report for one role. Pure: the same inputs and seed give the same report.

    sharpness maps each image of the analysed pairs and each FIT planned image to its native Laplacian sharpness,
    or to None when the extraction leaves the measure UNKNOWN.
    """
    _require(role in ROLES, f"role must be one of {ROLES}, got {role!r}")
    _require(replicates >= 1, "replicates must be at least 1")
    _check_provenance(plan, scores_doc, counterfactual_doc)
    labels = validate_labels(labels_doc)
    target_pairs = validate_targets(targets_doc)
    _require(float(targets_doc["threshold"]) == THRESHOLD, "targets threshold differs from the frozen Q1 threshold")
    predictions = _prediction_map(predictions_doc)
    threshold_q, fit_with, fit_without = _sharpness_threshold(plan, sharpness)

    pairs = _build_pairs(plan, role, scores_doc, counterfactual_doc, predictions, sharpness)
    targets = _build_targets(plan, target_pairs, labels, predictions)
    point_matrix = _matrix_or_none(targets, np.ones(targets.human.size))
    _require(point_matrix is not None,
             "a human category has no TUNE target pair; the misclassification matrix is undefined")
    _checked_matrix(point_matrix)

    foreground_threshold, tune_fraction_below = matched_threshold(counterfactual_doc)
    derived = _derive(pairs, foreground_threshold)
    unit = np.ones(pairs.same.size)
    point_trees: dict[str, Any] = {}
    details: dict[str, Any] = {}
    for name, same in ERROR_TYPES:
        point_trees[name], details[name] = _error_block(pairs, derived, unit, name, same, point_matrix)
    point_trees[POSITIVE_CONTROL] = {
        "rank_shift_difference": positive_control_difference(pairs, derived.rank_shift, unit)}

    statistics = _bootstrap(pairs, derived, targets, replicates=replicates, seed=seed, point=point_trees)
    positive_control = _positive_control_report(
        pairs, derived, statistics[f"{POSITIVE_CONTROL}/rank_shift_difference"]["interval_95"])
    config = _config(seed, replicates)
    return {
        "schema_version": REPORT_SCHEMA,
        "method_version": METHOD_VERSION,
        "role": role,
        "threshold": THRESHOLD,
        "seed": seed,
        "replicates": replicates,
        "config": config,
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
        "notes": list(NOTES),
        "population": {
            "main_pairs": int(pairs.same.size),
            "identities": pairs.identity_count,
            "pairs_by_identity_class": {SAME_IDENTITY: int(pairs.same.sum()),
                                        DIFFERENT_IDENTITY: int((~pairs.same).sum())},
            "pairs_by_most_probable_category": _labelled(
                [int((pairs.category == k).sum()) for k in range(len(CATEGORIES))]),
            "pairs_by_stratum": {name: int((pairs.stratum == code).sum())
                                 for code, name in enumerate(pairs.strata)},
        },
        "error_types": {
            name: {**details[name], "estimates": point_trees[name]} for name, _ in ERROR_TYPES
        },
        "misclassification": _misclassification_report(targets, point_matrix),
        "background": {
            "matched_threshold": {"t_fg": foreground_threshold, "tune_fraction_below_t": tune_fraction_below,
                                  "original_threshold": THRESHOLD},
            "mean_foreground_shift": {
                label: float(np.mean((pairs.score_foreground - pairs.score)[mask]))
                for label, mask in ((SAME_IDENTITY, pairs.same), (DIFFERENT_IDENTITY, ~pairs.same)) if mask.any()
            },
            "positive_control": positive_control,
            "trap_criterion": _trap_criterion(pairs, derived),
            "background_only": _background_only(pairs, derived),
        },
        "p2_sharpness": _sharpness_check(pairs, derived, threshold_q, fit_with=fit_with,
                                         fit_without=fit_without),
        "uncertainty": {
            "method": ("two-way pigeonhole bootstrap over the identities of the analysed main pairs; each replicate "
                       "re-estimates M from an independent pigeonhole resample of TUNE target identities"),
            "replicates": replicates,
            "seed": seed,
            "interval_percentiles": list(INTERVAL_PERCENTILES),
            "statistics": statistics,
        },
    }
