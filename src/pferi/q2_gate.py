"""Q2 pair-level gate comparison (docs/prd.md, "Q2 protocol"): stage A, and stage B when learned fits are given.

Pure functions only. compare_gates takes already-loaded documents and returns the report; the output depends only on
those inputs, the seed and the replicate count. The CLI (scripts/compare_gates.py) loads the files, refuses unsafe runs
and adds provenance. evaluate_gates compares any mapping of named methods, so a further gate joins the comparison by
supplying its per-pair arrays: the posterior of the proposal (POSTERIOR) or a filter value (VALUE). Stage B adds the
learned gate (e), the learned risk comparator (f) and the P4 learning curve from the fits of q2_learned.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pferi.data.core import SOURCES
from pferi.p1_check import (
    DEFAULT_REPLICATES, DEFAULT_SEED, INTERVAL_PERCENTILES, LIMITED, OPPOSITE_FLANK, SAME_FLANK, pigeonhole_weights,
)
from pferi.pair_scoring import PLAN_SCHEMA, SCORES_SCHEMA, plan_sha256
from pferi.q1_decomposition import _prediction_map
from pferi.side_estimator import OUT_OF_FOLD_SCHEMA, SIDE_CLASSES, pair_probabilities


THRESHOLD = 0.22459454708274787
REPORT_SCHEMA = "pferi.q2_gate_report.1"
LEARNED_SCHEMA = "pferi.q2_learned.1"
METHOD_VERSION = "pferi.q2_gate_method.1"
ROLES = ("TUNE", "HOLDOUT")
FIT_ROLE = "FIT"
SAME_IDENTITY = "SAME_IDENTITY"
DIFFERENT_IDENTITY = "DIFFERENT_IDENTITY"
CATEGORIES = (SAME_FLANK, OPPOSITE_FLANK, LIMITED)
FMR_LIMIT = 0.05
FSR_LIMIT = 0.10
PRACTICAL_GAIN = 0.05
FLANK_QUANTILES = (1 / 3, 2 / 3)
DISCARD_STEPS = 96
DISCARD_PERCENT_UNIT = 100
DISCARD_WIDTH = 0.01
MAX_DISCARD = 0.95
PREDICTION_SUM_TOLERANCE = 1e-6
INFINITY = "+inf"
POSTERIOR = "POSTERIOR"
VALUE = "VALUE"
PRIMARY = "PRIMARY"
DECISION_COMPARATOR = "DECISION_COMPARATOR"
REPORTED_ONLY = "REPORTED_ONLY"
SELECTED = "SELECTED"
INFEASIBLE = "INFEASIBLE"
LIMIT_VIOLATED = "LIMIT_VIOLATED"
ADVANCE = "ADVANCE"
INCONCLUSIVE = "INCONCLUSIVE"
NO_ADVANTAGE = "NO_ADVANTAGE"
UNDEFINED = "UNDEFINED"
SUPPORTED = "SUPPORTED"
NOT_SUPPORTED = "NOT_SUPPORTED"
OPTIMIZED = "OPTIMIZED"
OPTIMIZATION_FAILURE = "OPTIMIZATION_FAILURE"
CURVE_FRACTIONS = (0.25, 0.5)
FULL_FRACTION = 1.0
CURVE_DRAWS = 5
METHOD_LABELS = {
    "a": "matcher confidence: isotonic calibration of the score, one group",
    "b": "filter: weaker native sharpness, proposal unchanged",
    "c": "filter: weaker flank probability, proposal unchanged",
    "c_prime": "identifiability-conditional calibration: isotonic per weaker-flank tertile (FIT cut points)",
    "d": "category-conditional calibration: isotonic per most probable pair category",
    "e": "learned pair gate: logistic head on the S1 pair evidence and the score, fitted on FIT pairs",
    "f": "learned risk comparator: per-image side and flank heads with the pair head, fitted jointly on FIT "
         "identity labels",
}
ADVANCE_RULE = (
    "The primary gate (d) advances only if, on the evaluated role, (1) the 95% lower bound of its pooled coverage "
    "difference is above zero against every decision comparator, (2) every per-source point difference against every "
    "decision comparator is above zero, and (3) the 95% lower bounds of its false-merge and false-split rates do not "
    "exceed 0.05 and 0.10. If a lower bound exceeds a limit the status is LIMIT_VIOLATED; if a decision comparator's "
    "fitted model failed the optimization check the status is INCONCLUSIVE; if a needed interval is undefined it is "
    "UNDEFINED; if (1) holds but (2) fails it is INCONCLUSIVE; otherwise INCONCLUSIVE when some decision comparison "
    "whose interval includes zero has an upper bound of at least 0.05, and NO_ADVANTAGE when none does."
)
NOTES = (
    "TUNE results are in-sample for rule selection: each frozen TUNE rule was chosen on the same pairs.",
    "The HOLDOUT-oracle rule (selection on the evaluated role itself) is descriptive only and enters no decision.",
    "Methods (b), (c) and (e) are REPORTED_ONLY and enter no decision; the primary gate is (d) and the decision "
    "comparators are listed in decision_comparators.",
    "A threshold of +inf accepts nothing from its branch; an INFEASIBLE rule accepts nothing and has undefined rates.",
    "A pair with an UNKNOWN filter value is never accepted but stays in every coverage denominator.",
    "A rate with a zero denominator is null and excluded from its interval; undefined replicate counts are reported.",
    "Calibrations and rule selection use FIT and TUNE only; FIT pairs use out-of-fold S1 predictions.",
)


@dataclass(frozen=True, eq=False)
class PairTable:
    """The pairs of one role as aligned arrays, ordered by pair_id."""

    pair_id: np.ndarray
    same: np.ndarray
    score: np.ndarray
    stratum: np.ndarray
    identity_a: np.ndarray
    identity_b: np.ndarray
    category: np.ndarray
    weaker_flank: np.ndarray
    weaker_sharpness: np.ndarray

    @property
    def proposal_same(self) -> np.ndarray:
        return self.score >= THRESHOLD

    def __len__(self) -> int:
        return int(self.score.size)


@dataclass(frozen=True, eq=False)
class Method:
    """A gate comparator with per-pair arrays for the TUNE pairs and for the evaluated-role pairs.

    POSTERIOR methods hold the posterior of the matcher's proposal, accepted by two thresholds. VALUE methods hold a
    filter value accepted by one threshold while the proposal is unchanged. NaN marks an UNKNOWN value.
    """

    label: str
    kind: str
    status: str
    tune: np.ndarray
    evaluated: np.ndarray
    details: Mapping[str, Any] = field(default_factory=dict)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _lookup(mapping: Mapping[str, Any], image: str, what: str) -> Any:
    _require(image in mapping, f"no {what} for image {image!r}")
    return mapping[image]


def _number(value: Any) -> float | None:
    value = float(value)
    return None if math.isnan(value) else value


def _difference(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else first - second


def _ratio(numerator: Any, denominator: Any) -> float | None:
    return None if denominator == 0 else float(numerator) / float(denominator)


def _clean(value: Any) -> Any:
    """JSON-ready copy: numpy scalars become Python numbers, NaN becomes null and infinities become strings."""
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return INFINITY if value > 0 else "-inf"
    return value


def _digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# Isotonic calibration.

def isotonic_fit(scores: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators fit of 0/1 targets on scores, every pair weighted 1 and equal scores merged first.

    Returns the left endpoint (smallest score) and the value of each block, in ascending order.
    """
    _require(scores.size > 0, "isotonic calibration needs at least one pair")
    unique, inverse = np.unique(scores, return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    sums = np.bincount(inverse, weights=targets)
    lefts: list[float] = []
    block_sum: list[float] = []
    block_count: list[float] = []
    for left, total, count in zip(unique.tolist(), sums.tolist(), counts.tolist()):
        lefts.append(left)
        block_sum.append(total)
        block_count.append(count)
        while len(block_sum) > 1 and block_sum[-2] / block_count[-2] > block_sum[-1] / block_count[-1]:
            top_sum, top_count = block_sum.pop(), block_count.pop()
            lefts.pop()
            block_sum[-1] += top_sum
            block_count[-1] += top_count
    return np.array(lefts), np.array(block_sum) / np.array(block_count)


def isotonic_predict(fit: tuple[np.ndarray, np.ndarray], scores: np.ndarray) -> np.ndarray:
    """Value of the block with the largest left endpoint not above each score; scores below the first use its value."""
    lefts, values = fit
    index = np.searchsorted(lefts, scores, side="right") - 1
    return values[np.maximum(index, 0)]


def _isotonic_by_group(fit: PairTable, fit_groups: np.ndarray, n_groups: int) -> tuple[list, list[int]]:
    fits, counts = [], []
    for group in range(n_groups):
        mask = fit_groups == group
        _require(bool(mask.any()), f"calibration group {group} has no FIT pairs")
        fits.append(isotonic_fit(fit.score[mask], fit.same[mask].astype(float)))
        counts.append(int(mask.sum()))
    return fits, counts


def _same_probability(fits: Sequence[tuple[np.ndarray, np.ndarray]], groups: np.ndarray,
                      scores: np.ndarray) -> np.ndarray:
    probability = np.full(scores.size, np.nan)
    for group, fit in enumerate(fits):
        mask = groups == group
        probability[mask] = isotonic_predict(fit, scores[mask])
    return probability


def _calibrated(*, label: str, status: str, fit: PairTable, tune: PairTable, evaluated: PairTable, group_of,
                n_groups: int, cut_points: list[float] | None = None) -> Method:
    fits, fit_counts = _isotonic_by_group(fit, group_of(fit), n_groups)
    posterior = {}
    for key, table in (("tune", tune), ("evaluated", evaluated)):
        probability = _same_probability(fits, group_of(table), table.score)
        posterior[key] = np.where(table.proposal_same, probability, 1.0 - probability)
    details: dict[str, Any] = {
        "groups": n_groups,
        "fit_pairs_per_group": fit_counts,
        "isotonic_blocks_per_group": [int(lefts.size) for lefts, _ in fits],
    }
    if cut_points is not None:
        details["flank_cut_points"] = cut_points
    return Method(label=label, kind=POSTERIOR, status=status, tune=posterior["tune"],
                  evaluated=posterior["evaluated"], details=details)


def build_methods(fit: PairTable, tune: PairTable, evaluated: PairTable) -> dict[str, Method]:
    """Methods (a), (b), (c), (c_prime) and (d) of the Q2 protocol. Every calibration is fitted on FIT pairs only."""
    cuts = np.quantile(fit.weaker_flank, FLANK_QUANTILES)

    def no_group(table: PairTable) -> np.ndarray:
        return np.zeros(len(table), dtype=int)

    def flank_group(table: PairTable) -> np.ndarray:
        return np.digitize(table.weaker_flank, cuts)

    def category_group(table: PairTable) -> np.ndarray:
        return table.category

    return {
        "a": _calibrated(label=METHOD_LABELS["a"], status=DECISION_COMPARATOR, fit=fit, tune=tune,
                         evaluated=evaluated, group_of=no_group, n_groups=1),
        "b": Method(label=METHOD_LABELS["b"], kind=VALUE, status=REPORTED_ONLY,
                    tune=tune.weaker_sharpness, evaluated=evaluated.weaker_sharpness),
        "c": Method(label=METHOD_LABELS["c"], kind=VALUE, status=REPORTED_ONLY,
                    tune=tune.weaker_flank, evaluated=evaluated.weaker_flank),
        "c_prime": _calibrated(label=METHOD_LABELS["c_prime"], status=DECISION_COMPARATOR, fit=fit, tune=tune,
                               evaluated=evaluated, group_of=flank_group, n_groups=len(cuts) + 1,
                               cut_points=cuts.tolist()),
        "d": _calibrated(label=METHOD_LABELS["d"], status=PRIMARY, fit=fit, tune=tune, evaluated=evaluated,
                         group_of=category_group, n_groups=len(CATEGORIES)),
    }


def category_calibration(fit: PairTable) -> list[tuple[np.ndarray, np.ndarray]]:
    """The fits of method (d) on FIT pairs: one isotonic fit per most probable pair category, as build_methods fits
    them. isotonic_predict on the fit of a pair's category gives its calibrated P(same identity) from the score."""
    return _isotonic_by_group(fit, fit.category, len(CATEGORIES))[0]


# Accept rules and their selection on TUNE.

def _accepted_counts(values: np.ndarray, mask: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """For each ascending threshold, how many masked values are at least that threshold."""
    position = np.searchsorted(thresholds, values[mask], side="right")
    counts = np.bincount(position, minlength=thresholds.size + 1)
    return np.cumsum(counts[::-1])[::-1][1:]


def _feasible(tp: Any, fm: Any, fs: Any, tn: Any) -> tuple[np.ndarray, Any]:
    """Limits and at-least-one-pair-per-class test, with counts of accepted same-identity (tp, fs) and
    different-identity (fm, tn) pairs proposed SAME or DIFFERENT. Returns (eligible, accepted count)."""
    same_accepted = tp + fs
    different_accepted = fm + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        false_merge = fm / different_accepted
        false_split = fs / same_accepted
    eligible = ((same_accepted >= 1) & (different_accepted >= 1)
                & (false_merge <= FMR_LIMIT) & (false_split <= FSR_LIMIT))
    return eligible, tp + fm + fs + tn


def _select_two_thresholds(values: np.ndarray, proposal_same: np.ndarray, same: np.ndarray) -> dict[str, Any]:
    up, up_same = values[proposal_same], same[proposal_same]
    down, down_same = values[~proposal_same], same[~proposal_same]
    up_thresholds = np.append(np.unique(up), np.inf)
    down_thresholds = np.append(np.unique(down), np.inf)
    tp = _accepted_counts(up, up_same, up_thresholds)
    fm = _accepted_counts(up, ~up_same, up_thresholds)
    fs = _accepted_counts(down, down_same, down_thresholds)
    tn = _accepted_counts(down, ~down_same, down_thresholds)
    best: tuple[int, int, int] | None = None
    for index in range(up_thresholds.size):
        eligible, count = _feasible(tp[index], fm[index], fs, tn)
        if not eligible.any():
            continue
        count = np.where(eligible, count, -1)
        top = int(count.max())
        # Ascending thresholds: the last maximal index is the largest threshold, and a later i beats an earlier one.
        down_index = int(np.flatnonzero(count == top)[-1])
        if best is None or top >= best[0]:
            best = (top, index, down_index)
    if best is None:
        return {"status": INFEASIBLE, "t_same": None, "t_diff": None}
    _, index, down_index = best
    return {"status": SELECTED, "t_same": float(up_thresholds[index]), "t_diff": float(down_thresholds[down_index])}


def _select_one_threshold(values: np.ndarray, proposal_same: np.ndarray, same: np.ndarray) -> dict[str, Any]:
    known = ~np.isnan(values)
    known_values, proposal, identity = values[known], proposal_same[known], same[known]
    thresholds = np.append(np.unique(known_values), np.inf)
    tp = _accepted_counts(known_values, identity & proposal, thresholds)
    fm = _accepted_counts(known_values, ~identity & proposal, thresholds)
    fs = _accepted_counts(known_values, identity & ~proposal, thresholds)
    tn = _accepted_counts(known_values, ~identity & ~proposal, thresholds)
    eligible, count = _feasible(tp, fm, fs, tn)
    if not eligible.any():
        return {"status": INFEASIBLE, "threshold": None}
    count = np.where(eligible, count, -1)
    index = int(np.flatnonzero(count == count.max())[-1])
    return {"status": SELECTED, "threshold": float(thresholds[index])}


def select_rule(kind: str, values: np.ndarray, table: PairTable) -> dict[str, Any]:
    """The most permissive rule of the method's family meeting both limits on the pairs of table.

    Maximises the accepted count, then the larger threshold on the SAME-proposal branch, then on the DIFFERENT one.
    """
    if kind == POSTERIOR:
        _require(np.isfinite(values).all(), "posterior values must be finite")
        return _select_two_thresholds(values, table.proposal_same, table.same)
    return _select_one_threshold(values, table.proposal_same, table.same)


def accepted(kind: str, rule: Mapping[str, Any], values: np.ndarray, table: PairTable) -> np.ndarray:
    """Acceptance mask of a rule on the pairs of table, with values taken from the same method."""
    if rule["status"] == INFEASIBLE:
        return np.zeros(values.size, dtype=bool)
    if kind == POSTERIOR:
        return np.where(table.proposal_same, values >= rule["t_same"], values >= rule["t_diff"])
    return values >= rule["threshold"]


# Rates, weighted sums and the two-way bootstrap.

def _indicators(accept: np.ndarray, table: PairTable) -> np.ndarray:
    """Per pair: accepted, false-merge numerator, accepted different-identity, false-split numerator, accepted same."""
    same = table.same
    proposal_same = table.proposal_same
    different = ~same
    return np.column_stack([
        accept,
        accept & different & proposal_same,
        accept & different,
        accept & same & ~proposal_same,
        accept & same,
    ]).astype(float)


def _matrix(masks: Mapping[str, np.ndarray], table: PairTable, names: Sequence[str]) -> np.ndarray:
    """Five indicator columns per method, then the total weight and the same-identity weight of the role."""
    totals = np.column_stack([np.ones(len(table)), table.same.astype(float)])
    return np.concatenate([_indicators(masks[name], table) for name in names] + [totals], axis=1)


def weighted_sums(multiplicity: np.ndarray, index_a: np.ndarray, index_b: np.ndarray,
                  matrix: np.ndarray) -> np.ndarray:
    """Column sums of matrix with identity bootstrap weights from pigeonhole_weights."""
    return pigeonhole_weights(multiplicity, index_a, index_b) @ matrix


def bootstrap_sums(matrix: np.ndarray, index_a: np.ndarray, index_b: np.ndarray, identity_count: int, *,
                   replicates: int, seed: int) -> np.ndarray:
    """Two-way pigeonhole bootstrap over identities: one row of column sums per replicate. Rules stay frozen."""
    rng = np.random.default_rng(seed)
    sums = np.empty((replicates, matrix.shape[1]))
    for replicate in range(replicates):
        draw = rng.integers(0, identity_count, size=identity_count)
        multiplicity = np.bincount(draw, minlength=identity_count)
        sums[replicate] = weighted_sums(multiplicity, index_a, index_b, matrix)
    return sums


def _rates(sums: np.ndarray, count: int, *, balanced: bool = False) -> dict[str, np.ndarray]:
    """Rates for each of count methods; sums has five columns per method, then total and same-identity weight.

    Coverage is accepted weight over total weight. With balanced=True, used for bootstrap replicates of a 1:1 role,
    it is the mean of the two class coverages, preserving equal class weight as the class totals vary across
    replicates."""
    blocks = sums[..., : 5 * count].reshape(sums.shape[:-1] + (count, 5))
    total = sums[..., -2:-1]
    same_total = sums[..., -1:]
    accepted_, false_merge, accepted_different, false_split, accepted_same = (blocks[..., i] for i in range(5))
    with np.errstate(divide="ignore", invalid="ignore"):
        balanced_coverage = 0.5 * (accepted_same / same_total + accepted_different / (total - same_total))
        return {
            "coverage": balanced_coverage if balanced else accepted_ / total,
            "false_merge_rate": np.where(accepted_different > 0, false_merge / accepted_different, np.nan),
            "false_split_rate": np.where(accepted_same > 0, false_split / accepted_same, np.nan),
            "same_identity_coverage": accepted_same / same_total,
            "different_identity_coverage": accepted_different / (total - same_total),
        }


def _interval_block(values: np.ndarray) -> dict[str, Any]:
    defined = values[~np.isnan(values)]
    interval = None
    if defined.size:
        interval = [float(bound) for bound in np.percentile(defined, INTERVAL_PERCENTILES)]
    return {"interval_95": interval, "defined_replicates": int(defined.size),
            "undefined_replicates": int(values.size - defined.size)}


def _identity_codes(table: PairTable) -> tuple[np.ndarray, np.ndarray, int]:
    names, codes = np.unique(np.concatenate([table.identity_a, table.identity_b]), return_inverse=True)
    return codes[: len(table)], codes[len(table):], int(names.size)


def _point_summaries(masks: Mapping[str, np.ndarray], table: PairTable, names: Sequence[str]) -> dict[str, Any]:
    matrix = _matrix(masks, table, names)
    sums = matrix.sum(axis=0)
    rates = _rates(sums, len(names))
    blocks = sums[:-2].reshape(len(names), 5)
    total, same_total = float(sums[-2]), float(sums[-1])
    summaries = {}
    for index, name in enumerate(names):
        accepted_count, false_merges, accepted_different, false_splits, accepted_same = blocks[index]
        summaries[name] = {
            "pairs": int(total),
            "same_identity_pairs": int(same_total),
            "different_identity_pairs": int(total - same_total),
            "accepted_pairs": int(accepted_count),
            "accepted_same_identity": int(accepted_same),
            "accepted_different_identity": int(accepted_different),
            "false_merges": int(false_merges),
            "false_splits": int(false_splits),
            "coverage": _number(rates["coverage"][index]),
            "same_identity_coverage": _number(rates["same_identity_coverage"][index]),
            "different_identity_coverage": _number(rates["different_identity_coverage"][index]),
            "false_merge_rate": _number(rates["false_merge_rate"][index]),
            "false_split_rate": _number(rates["false_split_rate"][index]),
        }
    return summaries


def _population(table: PairTable) -> dict[str, Any]:
    categories = np.bincount(table.category, minlength=len(CATEGORIES))
    return {
        "pairs": len(table),
        SAME_IDENTITY: int(table.same.sum()),
        DIFFERENT_IDENTITY: int((~table.same).sum()),
        "by_category": {name: int(count) for name, count in zip(CATEGORIES, categories)},
        "identities": _identity_codes(table)[2],
    }


# Risk-coverage summaries (descriptive).

def _partial_area(values: Sequence[float | None]) -> float | None:
    """Trapezoid integral divided by the discard range of 0.95, the mean rate over that range."""
    if any(value is None for value in values):
        return None
    curve = np.asarray(values, dtype=float)
    integral = DISCARD_WIDTH * (curve[0] / 2 + curve[1:-1].sum() + curve[-1] / 2)
    return float(integral / MAX_DISCARD)


def risk_coverage(table: PairTable, values: np.ndarray) -> dict[str, Any]:
    """False-merge and false-split rates over discarded fractions 0.00 to 0.95.

    At discard fraction d, keep ceil((1 - d) * n) pairs by descending value, with UNKNOWN last as one block.
    A partially retained tie block contributes its counts in proportion to the fraction retained, giving the
    expected counts under uniformly random tie breaking.
    """
    _, block, block_size = np.unique(-values, return_inverse=True, return_counts=True, equal_nan=True)
    endpoints = np.r_[0, np.cumsum(block_size)]
    indicators = _indicators(np.ones(len(table), dtype=bool), table)
    counts = [
        np.r_[0, np.cumsum(np.bincount(block, weights=flags, minlength=block_size.size))]
        for flags in indicators[:, 1:].T
    ]
    points = []
    for percent in range(DISCARD_STEPS):
        kept = -((-(DISCARD_PERCENT_UNIT - percent) * len(table)) // DISCARD_PERCENT_UNIT)
        fm_num, fm_den, fs_num, fs_den = (np.interp(kept, endpoints, total) for total in counts)
        points.append({
            "discard_fraction": percent / DISCARD_PERCENT_UNIT,
            "kept_pairs": int(kept),
            "false_merge_rate": _ratio(fm_num, fm_den),
            "false_split_rate": _ratio(fs_num, fs_den),
        })
    return {
        "tie_rule": "PROPORTIONAL_COUNTS_WITHIN_TIES",
        "points": points,
        "partial_area_false_merge": _partial_area([point["false_merge_rate"] for point in points]),
        "partial_area_false_split": _partial_area([point["false_split_rate"] for point in points]),
    }


# Advance status.

def advance_status(*, false_merge_interval: Sequence[float] | None, false_split_interval: Sequence[float] | None,
                   difference_intervals: Mapping[str, Sequence[float] | None],
                   source_differences: Mapping[str, Mapping[str, float | None]],
                   failed_comparators: Sequence[str] = ()) -> str:
    """Status of the Q2 advance rule (ADVANCE_RULE) from the primary's rate intervals and the decision comparisons.

    A decision comparator in failed_comparators (its fitted model failed the optimization check) makes the status
    INCONCLUSIVE unless a limit is violated.
    """
    if ((false_merge_interval is not None and false_merge_interval[0] > FMR_LIMIT)
            or (false_split_interval is not None and false_split_interval[0] > FSR_LIMIT)):
        return LIMIT_VIOLATED
    if failed_comparators:
        return INCONCLUSIVE
    needed =[false_merge_interval, false_split_interval, *difference_intervals.values()]
    if any(interval is None for interval in needed):
        return UNDEFINED
    sources_positive = all(value is not None and value > 0
                           for by_source in source_differences.values() for value in by_source.values())
    pooled_positive = all(interval[0] > 0 for interval in difference_intervals.values())
    if pooled_positive:
        # Every pooled interval excludes zero, so a source with a non-positive point difference is inconsistency,
        # not absence of an effect.
        return ADVANCE if sources_positive else INCONCLUSIVE
    for interval in difference_intervals.values():
        if interval[0] <= 0 <= interval[1] and interval[1] >= PRACTICAL_GAIN:
            return INCONCLUSIVE
    return NO_ADVANTAGE


# Evaluation.

def evaluate_gates(*, tune: PairTable, evaluated: PairTable, methods: Mapping[str, Method], role: str,
                   seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES,
                   failed_comparators: Sequence[str] = ()) -> dict[str, Any]:
    """Frozen TUNE rules, their evaluation on the role, the HOLDOUT-oracle rules, risk-coverage curves, the
    two-way bootstrap, per-source differences and the advance status. Rules are chosen on TUNE for every method.
    failed_comparators names methods whose fitted model failed the optimization check."""
    names = list(methods)
    primaries = [name for name in names if methods[name].status == PRIMARY]
    _require(len(primaries) == 1, "exactly one PRIMARY method is required")
    primary = primaries[0]
    comparators = [name for name in names if name != primary]
    decision = [name for name in comparators if methods[name].status == DECISION_COMPARATOR]
    for name in names:
        method = methods[name]
        _require(method.kind in (POSTERIOR, VALUE), f"method {name!r} has unknown kind {method.kind!r}")
        _require(method.status in (PRIMARY, DECISION_COMPARATOR, REPORTED_ONLY),
                 f"method {name!r} has unknown status {method.status!r}")
        _require(method.tune.size == len(tune) and method.evaluated.size == len(evaluated),
                 f"method {name!r} does not give one value per pair")

    rules = {name: select_rule(methods[name].kind, methods[name].tune, tune) for name in names}
    oracle_rules = {name: select_rule(methods[name].kind, methods[name].evaluated, evaluated) for name in names}
    accept = {name: accepted(methods[name].kind, rules[name], methods[name].evaluated, evaluated) for name in names}
    oracle_accept = {name: accepted(methods[name].kind, oracle_rules[name], methods[name].evaluated, evaluated)
                     for name in names}
    tune_accept = {name: accepted(methods[name].kind, rules[name], methods[name].tune, tune) for name in names}
    tune_points = _point_summaries(tune_accept, tune, names)
    evaluation = _point_summaries(accept, evaluated, names)
    oracle = _point_summaries(oracle_accept, evaluated, names)

    index_a, index_b, identity_count = _identity_codes(evaluated)
    rates = _rates(bootstrap_sums(_matrix(accept, evaluated, names), index_a, index_b, identity_count,
                                  replicates=replicates, seed=seed), len(names), balanced=True)
    column = {name: index for index, name in enumerate(names)}
    bootstrap_methods = {
        name: {metric: _interval_block(rates[metric][:, column[name]])
               for metric in ("coverage", "false_merge_rate", "false_split_rate")}
        for name in names
    }
    point_difference = {name: _difference(evaluation[primary]["coverage"], evaluation[name]["coverage"])
                        for name in comparators}
    differences = {name: rates["coverage"][:, column[primary]] - rates["coverage"][:, column[name]]
                   for name in comparators}
    pooled = {
        name: {"primary": primary, "status": methods[name].status, "point": point_difference[name],
               **_interval_block(differences[name])}
        for name in comparators
    }
    decision_matrix = (np.column_stack([differences[name] for name in decision]) if decision
                       else np.zeros((replicates, 0)))
    defined = ~np.isnan(decision_matrix).any(axis=1)
    positive = np.all(decision_matrix > 0, axis=1)
    point_positive = all(point_difference[name] is not None and point_difference[name] > 0 for name in decision)
    reversal = float(np.mean(positive[defined] != point_positive)) if defined.any() else None

    per_source = {}
    for stratum in SOURCES:
        mask = evaluated.stratum == stratum
        count = int(mask.sum())
        coverage = {name: (float(accept[name][mask].mean()) if count else None) for name in names}
        per_source[stratum] = {
            "pairs": count,
            "coverage": coverage,
            "primary_minus_comparator": {name: _difference(coverage[primary], coverage[name])
                                         for name in comparators},
        }
    primary_rates = bootstrap_methods[primary]
    failed = [name for name in decision if name in failed_comparators]
    status = advance_status(
        false_merge_interval=primary_rates["false_merge_rate"]["interval_95"],
        false_split_interval=primary_rates["false_split_rate"]["interval_95"],
        difference_intervals={name: pooled[name]["interval_95"] for name in decision},
        source_differences={name: {stratum: per_source[stratum]["primary_minus_comparator"][name]
                                   for stratum in SOURCES} for name in decision},
        failed_comparators=failed,
    )
    reason = (f"learned comparator(s) {', '.join(failed)} failed the optimization check on the full FIT fit"
              if failed else None)
    return {
        "role": role,
        "primary": primary,
        "decision_comparators": decision,
        "population": {"TUNE": _population(tune), "evaluated": _population(evaluated)},
        "methods": {
            name: {
                "label": methods[name].label,
                "status": methods[name].status,
                "kind": methods[name].kind,
                "details": dict(methods[name].details),
                "rule": rules[name],
                "tune_in_sample": tune_points[name],
                "evaluation": evaluation[name],
                "oracle": {"rule": oracle_rules[name], "evaluation": oracle[name]},
            }
            for name in names
        },
        "oracle_coverage_difference": {name: _difference(oracle[primary]["coverage"], oracle[name]["coverage"])
                                       for name in comparators},
        "curves": {
            name: {
                "ranking": "POSTERIOR_DESCENDING" if methods[name].kind == POSTERIOR else "VALUE_DESCENDING",
                **risk_coverage(evaluated, methods[name].evaluated),
            }
            for name in names
        },
        "bootstrap": {
            "replicates": replicates,
            "seed": seed,
            "identities": identity_count,
            "methods": bootstrap_methods,
            "pooled_coverage_difference": pooled,
            "conclusion": {
                "all_decision_differences_positive_at_point": point_positive,
                "replicates_defined": int(defined.sum()),
                "conclusion_reversal_frequency": reversal,
            },
        },
        "per_source": per_source,
        "advance": {
            "status": status,
            "reason": reason,
            "failed_comparators": failed,
            "rule": ADVANCE_RULE,
            "false_merge_rate_interval_95": primary_rates["false_merge_rate"]["interval_95"],
            "false_split_rate_interval_95": primary_rates["false_split_rate"]["interval_95"],
        },
    }


# Learned gates (stage B): methods (e) and (f) and the P4 learning curve, from the fits of q2_learned.

def _proposal_posterior(posterior: Mapping[str, float], table: PairTable, role: str) -> np.ndarray:
    """Posterior of the proposal for the pairs of table: P(same identity) if the score proposes SAME, else 1 minus
    it."""
    values = []
    for pair_id in table.pair_id.tolist():
        _require(pair_id in posterior, f"learned fits hold no {role} posterior for pair {pair_id!r}")
        values.append(float(posterior[pair_id]))
    same = np.asarray(values, dtype=float)
    return np.where(table.proposal_same, same, 1.0 - same)


def _single_fit(fits: Sequence[Mapping[str, Any]], model: str, fraction: float, draw: int | None,
                lam: float) -> Mapping[str, Any]:
    matches = [fit for fit in fits if fit["model"] == model and fit["fraction"] == fraction
               and fit["draw"] == draw and fit["lam"] == lam]
    _require(len(matches) == 1,
             f"learned fits must hold exactly one {model} fit at fraction {fraction} draw {draw} lambda {lam}")
    return matches[0]


def _check_learned(learned: Mapping[str, Any], *, plan: Mapping[str, Any], scores_doc: Mapping[str, Any],
                   predictions_doc: Mapping[str, Any], out_of_fold_doc: Mapping[str, Any]) -> None:
    """Refuse learned fits that were not produced from these plan, scores, adopted predictions and out-of-fold
    predictions (digests are canonical JSON digests of the parsed documents)."""
    _require(learned.get("schema_version") == LEARNED_SCHEMA, f"learned schema must be {LEARNED_SCHEMA!r}")
    _require(learned.get("plan_sha256") == plan_sha256(dict(plan)), "learned gates were not fitted on this plan")
    _require(learned.get("scores_sha256") == _digest(scores_doc), "learned gates were not fitted on these scores")
    _require(learned.get("predictions_sha256") == _digest(predictions_doc),
             "learned gates were not fitted on these adopted S1 predictions")
    _require(learned.get("out_of_fold_sha256") == _digest(out_of_fold_doc),
             "learned gates were not fitted on these out-of-fold S1 predictions")


def learned_methods(learned: Mapping[str, Any], *, tune: PairTable, evaluated: PairTable,
                    role: str) -> tuple[dict[str, Method], list[str]]:
    """Methods (e) and (f) from the full-FIT fits at the lambda chosen on TUNE, and the decision comparators whose
    fitted model failed the optimization check on that fit."""
    chosen = learned["chosen_lambda"]
    fits = learned["fits"]
    e_fit = _single_fit(fits, "e", FULL_FRACTION, None, chosen["e"])
    f_fit = _single_fit(fits, "f", FULL_FRACTION, None, chosen["f"])
    methods = {
        "e": Method(
            label=METHOD_LABELS["e"], kind=POSTERIOR, status=REPORTED_ONLY,
            tune=_proposal_posterior(e_fit["posterior"]["TUNE"], tune, "TUNE"),
            evaluated=_proposal_posterior(e_fit["posterior"][role], evaluated, role),
            details={"lambda": e_fit["lam"], "tune_mean_log_loss": e_fit["tune_mean_log_loss"]},
        ),
        "f": Method(
            label=METHOD_LABELS["f"], kind=POSTERIOR, status=DECISION_COMPARATOR,
            tune=_proposal_posterior(f_fit["posterior"]["TUNE"], tune, "TUNE"),
            evaluated=_proposal_posterior(f_fit["posterior"][role], evaluated, role),
            details={"lambda": f_fit["lam"], "tune_mean_log_loss": f_fit["tune_mean_log_loss"],
                     "optimization": f_fit["optimization"]},
        ),
    }
    failed = ["f"] if f_fit["optimization"]["status"] == OPTIMIZATION_FAILURE else []
    return methods, failed


def curve_status(interval: Sequence[float] | None, failed_fits: Sequence[str]) -> tuple[str, str | None]:
    """P4 status and reason: INCONCLUSIVE whenever a (f) fit of the curve failed the optimization check."""
    if failed_fits:
        return INCONCLUSIVE, "optimization failure of (f) fit(s): " + ", ".join(failed_fits)
    if interval is None:
        return UNDEFINED, "no defined bootstrap replicate"
    if interval[0] > 0:
        return SUPPORTED, None
    if interval[1] < 0:
        return NOT_SUPPORTED, None
    return INCONCLUSIVE, None


def learning_curve(learned: Mapping[str, Any], *, tune: PairTable, evaluated: PairTable, role: str,
                   seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """P4: delta(fraction) is the mean over draws of coverage(e) minus coverage(f) on the evaluated role, each fit
    with the accept rule chosen on TUNE. The statistic is delta(0.25) minus delta(1.0), with the two-way identity
    bootstrap of the evaluated role and every fit held fixed, as in evaluate_gates."""
    chosen = learned["chosen_lambda"]
    fits = learned["fits"]
    groups: dict[float, list[tuple[int | None, Mapping[str, Any], Mapping[str, Any]]]] = {}
    for fraction in CURVE_FRACTIONS:
        draws = sorted({fit["draw"] for fit in fits if fit["fraction"] == fraction and fit["draw"] is not None})
        _require(draws == list(range(CURVE_DRAWS)), f"fraction {fraction} needs draws 0 to {CURVE_DRAWS - 1}")
        groups[fraction] = [(draw, _single_fit(fits, "e", fraction, draw, chosen["e"]),
                             _single_fit(fits, "f", fraction, draw, chosen["f"])) for draw in draws]
    groups[FULL_FRACTION] = [(None, _single_fit(fits, "e", FULL_FRACTION, None, chosen["e"]),
                              _single_fit(fits, "f", FULL_FRACTION, None, chosen["f"]))]

    names: list[str] = []
    masks: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    pairs_by_fraction: dict[float, list[tuple[str, str]]] = {}
    for fraction, group in groups.items():
        pairs_by_fraction[fraction] = []
        for draw, e_fit, f_fit in group:
            label = "all" if draw is None else str(draw)
            pair_names = []
            for model, fit in (("e", e_fit), ("f", f_fit)):
                name = f"{model}|{fraction}|{label}"
                tune_values = _proposal_posterior(fit["posterior"]["TUNE"], tune, "TUNE")
                evaluated_values = _proposal_posterior(fit["posterior"][role], evaluated, role)
                rule = select_rule(POSTERIOR, tune_values, tune)
                names.append(name)
                masks[name] = accepted(POSTERIOR, rule, evaluated_values, evaluated)
                pair_names.append(name)
                rows.append({
                    "name": name, "model": model, "fraction": fraction, "draw": draw, "lam": fit["lam"],
                    "optimization_status": fit["optimization"]["status"] if model == "f" else None,
                    "rule": rule, "coverage": float(masks[name].mean()),
                })
            pairs_by_fraction[fraction].append((pair_names[0], pair_names[1]))

    index_a, index_b, identity_count = _identity_codes(evaluated)
    sums = bootstrap_sums(_matrix(masks, evaluated, names), index_a, index_b, identity_count,
                          replicates=replicates, seed=seed)
    replicate_coverage = _rates(sums, len(names), balanced=True)["coverage"]
    column = {name: index for index, name in enumerate(names)}
    point_coverage = {row["name"]: row["coverage"] for row in rows}

    def delta(fraction: float, coverage_of) -> Any:
        return np.mean([coverage_of(e_name) - coverage_of(f_name)
                        for e_name, f_name in pairs_by_fraction[fraction]], axis=0)

    point = {fraction: float(delta(fraction, point_coverage.__getitem__)) for fraction in groups}
    replicate = {fraction: delta(fraction, lambda name: replicate_coverage[:, column[name]]) for fraction in groups}
    statistic_replicates = replicate[CURVE_FRACTIONS[0]] - replicate[FULL_FRACTION]
    interval = _interval_block(statistic_replicates)
    failed_fits = [row["name"] for row in rows if row["optimization_status"] == OPTIMIZATION_FAILURE]
    status, reason = curve_status(interval["interval_95"], failed_fits)
    return {
        "statistic_definition": f"delta({CURVE_FRACTIONS[0]}) - delta({FULL_FRACTION})",
        "definition": "delta(fraction) is the mean over draws of coverage(e) minus coverage(f) on the evaluated role",
        "lambda": {"e": chosen["e"], "f": chosen["f"], "policy": "chosen on full FIT and reused for subsets"},
        "fits": rows,
        "delta": {str(fraction): {"point": point[fraction], **_interval_block(replicate[fraction])}
                  for fraction in groups},
        "statistic": {"point": point[CURVE_FRACTIONS[0]] - point[FULL_FRACTION], **interval},
        "status": status,
        "reason": reason,
        "bootstrap": {"replicates": replicates, "seed": seed, "identities": identity_count},
    }


# Document-level entry point.

def same_trap_mask(pairs: Sequence[Mapping[str, Any]], images: Mapping[str, Mapping[str, Any]]) -> np.ndarray:
    """True for pairs sharing a trap. Both images must have a nonempty trap_id."""
    same_trap = []
    for pair in pairs:
        image_a, image_b = pair["image_a"], pair["image_b"]
        first, second = (images.get(image, {}).get("trap_id") for image in (image_a, image_b))
        _require(bool(first) and bool(second),
                 f"pair of images {image_a!r} and {image_b!r} has an empty or missing trap_id")
        same_trap.append(first == second)
    return np.array(same_trap, dtype=bool)


def _subset(table: PairTable, mask: np.ndarray) -> PairTable:
    return PairTable(**{name: getattr(table, name)[mask] for name in PairTable.__dataclass_fields__})


def trap_strata(methods: Mapping[str, Method], rules: Mapping[str, Mapping[str, Any]], evaluated: PairTable,
                same_trap: np.ndarray) -> dict[str, Any]:
    """Descriptive: each method's frozen TUNE rule evaluated within same-trap and different-trap pairs."""
    _require(same_trap.size == len(evaluated), "same_trap must give one value per evaluated pair")
    result = {}
    for label, mask in (("SAME_TRAP", same_trap), ("DIFFERENT_TRAP", ~same_trap)):
        if not mask.any():
            result[label] = None
            continue
        table = _subset(evaluated, mask)
        masks = {name: accepted(methods[name].kind, rules[name], methods[name].evaluated[mask], table)
                 for name in methods}
        result[label] = _point_summaries(masks, table, list(methods))
    return result


def _check_provenance(plan: Mapping[str, Any], scores_doc: Mapping[str, Any]) -> None:
    _require(plan.get("schema_version") == PLAN_SCHEMA, f"plan schema must be {PLAN_SCHEMA!r}")
    _require(scores_doc.get("schema_version") == SCORES_SCHEMA, f"scores schema must be {SCORES_SCHEMA!r}")
    _require(scores_doc.get("plan_sha256") == plan_sha256(dict(plan)), "scores were not produced from this plan")


def _out_of_fold_map(doc: Mapping[str, Any], predictions_doc: Mapping[str, Any]) -> dict[str, tuple[np.ndarray, float]]:
    """Image -> (side probabilities in SIDE_CLASSES order, P(flank YES)) from the out-of-fold S1 predictions."""
    _require(doc.get("schema_version") == OUT_OF_FOLD_SCHEMA, f"out-of-fold schema must be {OUT_OF_FOLD_SCHEMA!r}")
    _require(doc.get("chosen_feature_set") == predictions_doc["chosen_feature_set"]
             and dict(doc.get("chosen_lambda", {})) == dict(predictions_doc["chosen_lambda"]),
             "out-of-fold predictions were not fitted with the adopted S1 feature set and lambdas")
    mapping: dict[str, tuple[np.ndarray, float]] = {}
    for record in doc["predictions"]:
        image = record["image_id"]
        _require(image not in mapping, f"duplicate out-of-fold predictions for {image!r}")
        side = record["side_probabilities"]
        _require(set(side) == set(SIDE_CLASSES), f"{image!r} side probabilities must name {SIDE_CLASSES}")
        vector = np.array([float(side[name]) for name in SIDE_CLASSES], dtype=float)
        _require(bool(np.all(vector >= 0) and abs(vector.sum() - 1.0) <= PREDICTION_SUM_TOLERANCE),
                 f"{image!r} out-of-fold side probabilities are not a distribution")
        flank = float(record["flank_yes_probability"])
        _require(0.0 <= flank <= 1.0, f"{image!r} out-of-fold flank probability is outside [0, 1]")
        mapping[image] = (vector, flank)
    return mapping


def _weaker_sharpness(sharpness: Mapping[str, float | None], pair: Mapping[str, Any]) -> float:
    values = [_lookup(sharpness, image, "native sharpness") for image in (pair["image_a"], pair["image_b"])]
    return float("nan") if any(value is None for value in values) else float(min(values))


def validate_score_roles(pairs: Sequence[Mapping[str, Any]], identity_roles: Mapping[str, str]) -> None:
    """Require each used score row's role to match both identities in the plan."""
    for pair in pairs:
        role = pair["role"]
        _require(role == identity_roles.get(pair["identity_a"]) == identity_roles.get(pair["identity_b"]),
                 f"pair {pair['pair_id']!r}: score role {role!r} disagrees with plan identity_roles")


def pair_table(pairs: Sequence[Mapping[str, Any]], predictions: Mapping[str, tuple[np.ndarray, float]],
               sharpness: Mapping[str, float | None], *, source: str) -> PairTable:
    """Per-pair fields for one role. predictions (S1 or out-of-fold; source names them in errors) give the evidence
    category and the weaker flank probability; sharpness gives the weaker native sharpness."""
    _require(len(pairs) > 0, f"no pairs for {source}")
    ids = [pair["pair_id"] for pair in pairs]
    _require(len(set(ids)) == len(ids), "duplicate pair_id in the scores")
    for pair in pairs:
        _require(pair["pair_class"] in (SAME_IDENTITY, DIFFERENT_IDENTITY),
                 f"pair {pair['pair_id']!r} has unknown pair_class {pair['pair_class']!r}")
        _require((pair["identity_a"] == pair["identity_b"]) == (pair["pair_class"] == SAME_IDENTITY),
                 f"pair {pair['pair_id']!r}: pair_class disagrees with the identities")
    first = [_lookup(predictions, pair["image_a"], source) for pair in pairs]
    second = [_lookup(predictions, pair["image_b"], source) for pair in pairs]
    flank_a = np.array([flank for _, flank in first], dtype=float)
    flank_b = np.array([flank for _, flank in second], dtype=float)
    probability = pair_probabilities(np.stack([side for side, _ in first]), flank_a,
                                     np.stack([side for side, _ in second]), flank_b)
    return PairTable(
        pair_id=np.array(ids, dtype=str),
        same=np.array([pair["pair_class"] == SAME_IDENTITY for pair in pairs], dtype=bool),
        score=np.array([float(pair["score"]) for pair in pairs], dtype=float),
        stratum=np.array([pair["stratum"] for pair in pairs], dtype=str),
        identity_a=np.array([pair["identity_a"] for pair in pairs], dtype=str),
        identity_b=np.array([pair["identity_b"] for pair in pairs], dtype=str),
        category=np.argmax(probability, axis=1),
        weaker_flank=np.minimum(flank_a, flank_b),
        weaker_sharpness=np.array([_weaker_sharpness(sharpness, pair) for pair in pairs], dtype=float),
    )


def _config(seed: int, replicates: int) -> dict[str, Any]:
    return {
        "threshold": THRESHOLD,
        "fmr_limit": FMR_LIMIT,
        "fsr_limit": FSR_LIMIT,
        "practical_gain": PRACTICAL_GAIN,
        "flank_quantiles": list(FLANK_QUANTILES),
        "categories": list(CATEGORIES),
        "discard_percent": list(range(DISCARD_STEPS)),
        "max_discard": MAX_DISCARD,
        "source_strata": list(SOURCES),
        "interval_percentiles": list(INTERVAL_PERCENTILES),
        "method_labels": METHOD_LABELS,
        "advance_rule": ADVANCE_RULE,
        "seed": seed,
        "replicates": replicates,
    }


def compare_gates(*, plan: Mapping[str, Any], scores_doc: Mapping[str, Any], predictions_doc: Mapping[str, Any],
                  out_of_fold_doc: Mapping[str, Any], sharpness: Mapping[str, float | None], role: str,
                  seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES,
                  learned_doc: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The Q2 stage-A report for one evaluated role (TUNE or HOLDOUT). Pure: the same inputs give the same report.

    FIT pairs use out-of-fold S1 predictions; TUNE and the evaluated role use the adopted S1 predictions. With
    learned_doc (stage B, from q2_learned) the report adds methods (e) and (f), the (f) optimization check in the
    advance status, and the P4 learning curve; without it the report is the stage-A report.
    """
    _require(role in ROLES, f"role must be one of {ROLES}, got {role!r}")
    _require(replicates >= 1, "replicates must be at least 1")
    _check_provenance(plan, scores_doc)
    used_roles = {FIT_ROLE, "TUNE", role}
    used_pairs = [pair for pair in scores_doc["pairs"] if pair["role"] in used_roles]
    validate_score_roles(used_pairs, plan.get("identity_roles", {}))
    adopted = _prediction_map(predictions_doc)
    out_of_fold = _out_of_fold_map(out_of_fold_doc, predictions_doc)
    pairs = sorted(used_pairs, key=lambda pair: pair["pair_id"])

    def role_pairs(name: str) -> list[dict[str, Any]]:
        selected = [pair for pair in pairs if pair["role"] == name]
        _require(bool(selected), f"the scores hold no {name} pairs")
        return selected

    fit = pair_table(role_pairs(FIT_ROLE), out_of_fold, sharpness, source="out-of-fold S1 prediction")
    tune = pair_table(role_pairs("TUNE"), adopted, sharpness, source="S1 prediction")
    evaluated = pair_table(role_pairs(role), adopted, sharpness, source="S1 prediction")
    methods = build_methods(fit, tune, evaluated)
    failed: list[str] = []
    if learned_doc is not None:
        _check_learned(learned_doc, plan=plan, scores_doc=scores_doc, predictions_doc=predictions_doc,
                       out_of_fold_doc=out_of_fold_doc)
        learned_map, failed = learned_methods(learned_doc, tune=tune, evaluated=evaluated, role=role)
        methods.update(learned_map)
    body = evaluate_gates(tune=tune, evaluated=evaluated, methods=methods, role=role, seed=seed,
                          replicates=replicates, failed_comparators=failed)
    body["trap_strata"] = {
        "status": "DESCRIPTIVE_ONLY",
        "rule": "frozen TUNE rules evaluated within same-trap and different-trap pairs; enters no decision",
        "summaries": trap_strata(methods, {name: body["methods"][name]["rule"] for name in methods}, evaluated,
                                 same_trap_mask(role_pairs(role), plan["images"])),
    }
    if learned_doc is not None:
        body["learning_curve"] = learning_curve(learned_doc, tune=tune, evaluated=evaluated, role=role,
                                                seed=seed, replicates=replicates)
        body["learned"] = {"config_sha256": learned_doc["config_sha256"], "chosen_lambda": learned_doc["chosen_lambda"],
                           "restarts": learned_doc["restarts"]}
    body["population"] = {"FIT": _population(fit), **body["population"]}
    config = _config(seed, replicates)
    return _clean({
        "schema_version": REPORT_SCHEMA,
        "method_version": METHOD_VERSION,
        "threshold": THRESHOLD,
        "seed": seed,
        "replicates": replicates,
        "config": config,
        "config_sha256": _digest(config),
        "notes": list(NOTES),
        **body,
    })
