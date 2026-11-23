"""P1 check: is matcher discrimination lower outside SAME_FLANK pairs?

The statistic is D = AUC(SAME_FLANK) - AUC(OPPOSITE_FLANK or LIMITED), where AUC is the ROC AUC of the
matcher cosine score for same-identity (identity_reference 1) versus different-identity (0) pairs. The
intervals come from the two-way pigeonhole bootstrap over identities (Owen 2007), as specified in
docs/prd.md ("First-principles basis", "Discriminating checks and stop rule").

Pure functions only: the report depends on the targets document, the labels document, the identity
mapping and the seed. Provenance (file hashes, git commit, time) is added by the CLI.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pferi.data.core import image_id
from pferi.data.image_attributes import FIELD_VALUES, LABELS_SCHEMA

TARGETS_SCHEMA = "pferi.risk_targets.1"
REPORT_SCHEMA = "pferi.p1_check_report.1"
METHOD_VERSION = "pferi.p1_check_method.1"
DEFAULT_SEED = 20261112
DEFAULT_REPLICATES = 2000
INTERVAL_PERCENTILES = (2.5, 97.5)
SUPPORTED_LOWER_BOUND = 0.0
NOT_SUPPORTED_UPPER_BOUND = 0.05

SAME_FLANK = "SAME_FLANK"
OPPOSITE_FLANK = "OPPOSITE_FLANK"
LIMITED = "LIMITED"
UNKNOWN = "UNKNOWN"

SUPPORTED = "SUPPORTED"
NOT_SUPPORTED = "NOT_SUPPORTED"
INCONCLUSIVE = "INCONCLUSIVE"
INSUFFICIENT_SUPPORT = "INSUFFICIENT_SUPPORT"

_LATERAL = ("LEFT", "RIGHT")
_NON_LATERAL = ("FRONT", "REAR", "OTHER")
_FLANK = {"YES": True, "NO": False, "UNKNOWN": None}
_PAIR_KEYS = {
    "pair_id", "image_a", "image_b", "role", "identity_reference", "proposal", "error_target", "score", "weight",
}


def _kleene_and(*values: bool | None) -> bool | None:
    """Conjunction over True, False and None (None = undetermined)."""
    if any(value is False for value in values):
        return False
    if all(value is True for value in values):
        return True
    return None


def _side_relations(side_a: str, side_b: str) -> tuple[bool | None, bool | None]:
    """Truth values of 'same lateral side' and 'opposite lateral sides'; None when undetermined."""
    if side_a in _NON_LATERAL or side_b in _NON_LATERAL:
        return False, False
    if side_a in _LATERAL and side_b in _LATERAL:
        return side_a == side_b, side_a != side_b
    return None, None


def pair_category(label_a: Mapping[str, str] | None, label_b: Mapping[str, str] | None) -> str:
    """Classify a pair from its two first-pass human labels (PRD "Definitions").

    Precedence, in order:
    1. Either image unlabelled (None): UNKNOWN. Unlabelled images never make a pair LIMITED.
    2. SAME_FLANK: both sides LEFT or both RIGHT and both flanks YES. Visibility is not part of this rule.
    3. OPPOSITE_FLANK: both lateral, different sides, both flanks YES.
    4. LIMITED: neither SAME_FLANK nor OPPOSITE_FLANK can hold (each is known to be False), and at least
       one image has a known limiting value: side FRONT, REAR or OTHER, flank NO, or visibility MINIMAL.
       A side or flank that is not known (UNKNOWN) never makes a pair LIMITED by itself.
    5. UNKNOWN otherwise, i.e. SAME_FLANK or OPPOSITE_FLANK is still undetermined because a determining
       field is UNKNOWN, and no known limiting value settles the pair.

    Consequences of this precedence: a non-lateral side or flank NO makes both SAME and OPPOSITE False,
    so it always yields LIMITED. A MINIMAL image alone never yields LIMITED: when both images are lateral
    with flank YES the pair is SAME or OPPOSITE, so the visibility clause only matters together with a
    non-lateral side or flank NO, which already yield LIMITED. The rule follows the PRD text literally and
    is flagged for the owner.
    """
    if label_a is None or label_b is None:
        return UNKNOWN
    same_side, opposite_side = _side_relations(label_a["side"], label_b["side"])
    flanks = (_FLANK[label_a["flank"]], _FLANK[label_b["flank"]])
    same = _kleene_and(same_side, *flanks)
    opposite = _kleene_and(opposite_side, *flanks)
    if same is True:
        return SAME_FLANK
    if opposite is True:
        return OPPOSITE_FLANK
    limiting = any(
        label["side"] in _NON_LATERAL or label["flank"] == "NO" or label["visibility"] == "MINIMAL"
        for label in (label_a, label_b)
    )
    if same is False and opposite is False and limiting:
        return LIMITED
    return UNKNOWN


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_targets(targets_doc: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Check the frozen pair targets and return their pairs.

    The file is an external artifact, so its fields are checked at this boundary. The field meanings are
    cross-checked against each other: proposal must equal (score >= threshold) and error_target must equal
    (proposal != identity_reference).
    """
    _check(targets_doc.get("schema_version") == TARGETS_SCHEMA,
           f"targets schema must be {TARGETS_SCHEMA!r}, got {targets_doc.get('schema_version')!r}")
    threshold = targets_doc.get("threshold")
    _check(_is_finite_number(threshold), "targets threshold must be a finite number")
    pairs = targets_doc.get("pairs")
    _check(isinstance(pairs, list) and len(pairs) > 0, "targets must contain a nonempty pairs list")
    pair_ids: set[str] = set()
    for pair in pairs:
        _check(_PAIR_KEYS <= set(pair), f"pair {pair.get('pair_id')!r} lacks keys {sorted(_PAIR_KEYS - set(pair))}")
        pair_id = pair["pair_id"]
        _check(pair_id not in pair_ids, f"duplicate pair_id {pair_id!r}")
        pair_ids.add(pair_id)
        _check(pair["role"] in ("FIT", "TUNE"), f"pair {pair_id!r} has unknown role {pair['role']!r}")
        for key in ("identity_reference", "proposal", "error_target"):
            _check(_is_int(pair[key]) and pair[key] in (0, 1), f"pair {pair_id!r} field {key} must be 0 or 1")
        _check(_is_finite_number(pair["score"]), f"pair {pair_id!r} score must be a finite number")
        _check(_is_int(pair["weight"]) and pair["weight"] >= 0,
               f"pair {pair_id!r} weight must be a nonnegative integer")
        _check(pair["proposal"] == int(pair["score"] >= threshold),
               f"pair {pair_id!r}: proposal disagrees with score >= threshold")
        _check(pair["error_target"] == int(pair["proposal"] != pair["identity_reference"]),
               f"pair {pair_id!r}: error_target disagrees with proposal != identity_reference")
    return pairs


def validate_labels(labels_doc: Mapping[str, Any]) -> dict[str, Mapping[str, str]]:
    """Return the first-pass human labels (never retest_labels) after checking their schema and values."""
    _check(labels_doc.get("schema_version") == LABELS_SCHEMA,
           f"labels schema must be {LABELS_SCHEMA!r}, got {labels_doc.get('schema_version')!r}")
    labels = labels_doc.get("labels")
    _check(isinstance(labels, dict), "labels document must contain a labels mapping")
    for image, record in labels.items():
        _check(record.get("label_source") == "HUMAN_REFERENCE",
               f"label for {image!r} is not a HUMAN_REFERENCE label")
        for field, allowed in FIELD_VALUES.items():
            _check(record.get(field) in allowed, f"label for {image!r} has invalid {field} {record.get(field)!r}")
    return labels


def weighted_auc(scores: Sequence[float], positive: Sequence[bool], weights: Sequence[float]) -> float | None:
    """ROC AUC of scores for positives versus negatives with nonnegative pair weights.

    Equals sum over (positive p, negative n) of w_p * w_n * (1[s_p > s_n] + 0.5 * 1[s_p == s_n]) divided by
    (sum of positive weights) * (sum of negative weights). Ties count 0.5. Returns None when either class
    has zero total weight, because the statistic is then undefined.
    """
    scores_array = np.asarray(scores, dtype=float)
    positive_array = np.asarray(positive, dtype=bool)
    weights_array = np.asarray(weights, dtype=float)
    _check(scores_array.shape == positive_array.shape == weights_array.shape, "scores, labels and weights must align")
    _check(bool(np.all(np.isfinite(weights_array)) and np.all(weights_array >= 0)),
           "AUC weights must be finite and nonnegative")
    positive_total = float(weights_array[positive_array].sum())
    negative_total = float(weights_array[~positive_array].sum())
    if positive_total <= 0.0 or negative_total <= 0.0:
        return None
    _, inverse = np.unique(scores_array, return_inverse=True)
    size = int(inverse.max()) + 1
    positive_by_score = np.bincount(inverse, weights=np.where(positive_array, weights_array, 0.0), minlength=size)
    negative_by_score = np.bincount(inverse, weights=np.where(positive_array, 0.0, weights_array), minlength=size)
    negative_below = np.cumsum(negative_by_score) - negative_by_score
    favourable = float(np.sum(positive_by_score * (negative_below + 0.5 * negative_by_score)))
    return favourable / (positive_total * negative_total)


def pigeonhole_weights(multiplicity: Sequence[int], index_a: Sequence[int], index_b: Sequence[int]) -> np.ndarray:
    """Weight within-identity pairs by m[a] and between-identity pairs by m[a] * m[b].

    Identities are resampled once per replicate, as in the jointly exchangeable dyadic bootstrap
    (Davezies, D'Haultfoeuille and Guyonvarch, Annals of Statistics, 2021). Each drawn copy is a
    separate individual carrying its within-identity pairs once, as in an ordinary cluster
    bootstrap. Pairs between copies of the same identity have no observed data and are absent.
    """
    multiplicity_array = np.asarray(multiplicity, dtype=float)
    a, b = np.asarray(index_a, dtype=int), np.asarray(index_b, dtype=int)
    return multiplicity_array[a] * np.where(a == b, 1, multiplicity_array[b])


def _d_statistic(scores: np.ndarray, positive: np.ndarray, in_same: np.ndarray, in_negative: np.ndarray,
                 weights: np.ndarray) -> float | None:
    auc_same = weighted_auc(scores[in_same], positive[in_same], weights[in_same])
    auc_negative = weighted_auc(scores[in_negative], positive[in_negative], weights[in_negative])
    if auc_same is None or auc_negative is None:
        return None
    return auc_same - auc_negative


@dataclass(frozen=True)
class _Analysed:
    """Arrays over the analysed pairs (SAME_FLANK, OPPOSITE_FLANK or LIMITED), in a fixed order."""

    scores: np.ndarray
    positive: np.ndarray
    in_same: np.ndarray
    in_negative: np.ndarray
    design_weight: np.ndarray
    index_a: np.ndarray
    index_b: np.ndarray
    identity_count: int


def bootstrap_d(analysed: _Analysed, *, seed: int, replicates: int) -> dict[str, Any]:
    """Two-way pigeonhole bootstrap over identities for D, unweighted and design-weighted.

    Each replicate draws identity_count identities with replacement and uses pigeonhole_weights.
    The sensitivity variant multiplies those weights by the design weights. Replicates where either AUC
    is undefined are counted and excluded from the interval.
    """
    rng = np.random.default_rng(seed)
    unweighted: list[float] = []
    weighted: list[float] = []
    undefined_unweighted = 0
    undefined_weighted = 0
    for _ in range(replicates):
        draws = rng.integers(0, analysed.identity_count, size=analysed.identity_count)
        multiplicity = np.bincount(draws, minlength=analysed.identity_count)
        pair_weight = pigeonhole_weights(multiplicity, analysed.index_a, analysed.index_b)
        value = _d_statistic(analysed.scores, analysed.positive, analysed.in_same, analysed.in_negative, pair_weight)
        if value is None:
            undefined_unweighted += 1
        else:
            unweighted.append(value)
        value = _d_statistic(analysed.scores, analysed.positive, analysed.in_same, analysed.in_negative,
                             pair_weight * analysed.design_weight)
        if value is None:
            undefined_weighted += 1
        else:
            weighted.append(value)
    return {
        "replicates": replicates,
        "unweighted": {"values": unweighted, "undefined_replicates": undefined_unweighted},
        "design_weighted": {"values": weighted, "undefined_replicates": undefined_weighted},
    }


def _interval(values: Sequence[float]) -> list[float] | None:
    if not values:
        return None
    lower, upper = np.percentile(np.asarray(values, dtype=float), INTERVAL_PERCENTILES)
    return [float(lower), float(upper)]


def decide_p1(lower: float, upper: float) -> str:
    """Map the unweighted D 95% interval to a P1 decision.

    NOT_SUPPORTED: upper < 0.05, so any collapse is confidently too small to support a gate; this takes
    precedence over SUPPORTED when both bounds lie in (0, 0.05). SUPPORTED: lower > 0. INCONCLUSIVE: otherwise.
    """
    if upper < NOT_SUPPORTED_UPPER_BOUND:
        return NOT_SUPPORTED
    if lower > SUPPORTED_LOWER_BOUND:
        return SUPPORTED
    return INCONCLUSIVE


def _group_metrics(mask: np.ndarray, scores: np.ndarray, positive: np.ndarray, proposal: np.ndarray) -> dict[str, Any]:
    total = int(mask.sum())
    same_identity = int(np.sum(mask & positive))
    different_identity = total - same_identity
    false_merges = int(np.sum(mask & ~positive & (proposal == 1)))
    false_splits = int(np.sum(mask & positive & (proposal == 0)))
    return {
        "pairs": total,
        "same_identity_pairs": same_identity,
        "different_identity_pairs": different_identity,
        "auc": weighted_auc(scores[mask], positive[mask], np.ones(total)),
        "false_merge_rate": {
            "false_merges": false_merges,
            "different_identity_pairs": different_identity,
            "rate": false_merges / different_identity if different_identity else None,
        },
        "false_split_rate": {
            "false_splits": false_splits,
            "same_identity_pairs": same_identity,
            "rate": false_splits / same_identity if same_identity else None,
        },
    }


def run_p1_check(
    targets_doc: Mapping[str, Any],
    labels_doc: Mapping[str, Any],
    identity_of: Callable[[str], str],
    *,
    seed: int = DEFAULT_SEED,
    replicates: int = DEFAULT_REPLICATES,
) -> dict[str, Any]:
    """Compute the P1 report. Pure: the same inputs give the same report."""
    pairs = validate_targets(targets_doc)
    labels = validate_labels(labels_doc)
    threshold = float(targets_doc["threshold"])

    images = sorted({pair["image_a"] for pair in pairs} | {pair["image_b"] for pair in pairs})
    identities = {image: identity_of(image) for image in images}
    for pair in pairs:
        same_identity = identities[pair["image_a"]] == identities[pair["image_b"]]
        _check(pair["identity_reference"] == int(same_identity),
               f"pair {pair['pair_id']!r}: identity_reference disagrees with the identity mapping")

    categories: list[str] = []
    unknown_reasons: list[str | None] = []
    for pair in pairs:
        label_a = labels.get(pair["image_a"])
        label_b = labels.get(pair["image_b"])
        category = pair_category(label_a, label_b)
        categories.append(category)
        if category != UNKNOWN:
            unknown_reasons.append(None)
        elif label_a is None or label_b is None:
            unknown_reasons.append("UNLABELLED_IMAGE")
        else:
            unknown_reasons.append("UNDECIDABLE_FIELD")

    category_array = np.asarray(categories)
    scores = np.asarray([pair["score"] for pair in pairs], dtype=float)
    positive = np.asarray([pair["identity_reference"] == 1 for pair in pairs], dtype=bool)
    proposal = np.asarray([pair["proposal"] for pair in pairs], dtype=int)
    design_weight = np.asarray([pair["weight"] for pair in pairs], dtype=float)
    analysed = category_array != UNKNOWN

    category_reports: dict[str, Any] = {}
    for category in (SAME_FLANK, OPPOSITE_FLANK, LIMITED):
        category_reports[category] = _group_metrics(category_array == category, scores, positive, proposal)
    unknown_mask = category_array == UNKNOWN
    category_reports[UNKNOWN] = {
        "pairs": int(unknown_mask.sum()),
        "same_identity_pairs": int(np.sum(unknown_mask & positive)),
        "different_identity_pairs": int(np.sum(unknown_mask & ~positive)),
        "unlabelled_image_pairs": sum(reason == "UNLABELLED_IMAGE" for reason in unknown_reasons),
        "undecidable_field_pairs": sum(reason == "UNDECIDABLE_FIELD" for reason in unknown_reasons),
    }
    negative_pooled = _group_metrics(np.isin(category_array, (OPPOSITE_FLANK, LIMITED)), scores, positive, proposal)

    # Observed D and the bootstrap use analysed pairs only; identities are those appearing in them.
    analysed_pairs = [pair for pair, keep in zip(pairs, analysed) if keep]
    analysed_identities = sorted({identities[image] for pair in analysed_pairs
                                  for image in (pair["image_a"], pair["image_b"])})
    identity_index = {identity: index for index, identity in enumerate(analysed_identities)}
    analysed_arrays = _Analysed(
        scores=scores[analysed],
        positive=positive[analysed],
        in_same=category_array[analysed] == SAME_FLANK,
        in_negative=np.isin(category_array[analysed], (OPPOSITE_FLANK, LIMITED)),
        design_weight=design_weight[analysed],
        index_a=np.asarray([identity_index[identities[pair["image_a"]]] for pair in analysed_pairs], dtype=int),
        index_b=np.asarray([identity_index[identities[pair["image_b"]]] for pair in analysed_pairs], dtype=int),
        identity_count=len(analysed_identities),
    )
    observed_unweighted = _d_statistic(analysed_arrays.scores, analysed_arrays.positive, analysed_arrays.in_same,
                                       analysed_arrays.in_negative, np.ones(len(analysed_pairs)))
    observed_weighted = _d_statistic(analysed_arrays.scores, analysed_arrays.positive, analysed_arrays.in_same,
                                     analysed_arrays.in_negative, analysed_arrays.design_weight)

    # A group without both classes on the observed data leaves D undefined: no bootstrap, no decision.
    bootstrap = None
    interval_unweighted = None
    if observed_unweighted is not None:
        bootstrap = bootstrap_d(analysed_arrays, seed=seed, replicates=replicates)
        interval_unweighted = _interval(bootstrap["unweighted"]["values"])
        if interval_unweighted is None:
            raise RuntimeError("no bootstrap replicate has a defined D; the P1 decision cannot be computed")
        decision = decide_p1(interval_unweighted[0], interval_unweighted[1])
    else:
        decision = INSUFFICIENT_SUPPORT
    d_report: dict[str, Any] = {}
    for key, observed in (("unweighted", observed_unweighted), ("design_weighted", observed_weighted)):
        bootstrap_report = None
        if bootstrap is not None:
            undefined = bootstrap[key]["undefined_replicates"]
            bootstrap_report = {
                "replicates": replicates,
                "undefined_replicates": undefined,
                "defined_replicates": replicates - undefined,
                "interval_95": _interval(bootstrap[key]["values"]),
            }
        d_report[key] = {"observed": observed, "bootstrap": bootstrap_report}

    unlabelled_images = [image for image in images if image not in labels]
    labelled_images = [image for image in images if image in labels]
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "method_version": METHOD_VERSION,
        "statistic": "D = AUC(SAME_FLANK) - AUC(OPPOSITE_FLANK + LIMITED); AUC of matcher score for "
                     "identity_reference 1 versus 0",
        "parameters": {
            "seed": seed,
            "replicates": replicates,
            "interval_percentiles": list(INTERVAL_PERCENTILES),
            "threshold": threshold,
            "supported_if_lower_bound_above": SUPPORTED_LOWER_BOUND,
            "not_supported_if_upper_bound_below": NOT_SUPPORTED_UPPER_BOUND,
        },
        "pairs": {
            "total": len(pairs),
            "analysed": len(analysed_pairs),
            "unknown": int(unknown_mask.sum()),
            "roles": {role: sum(pair["role"] == role for pair in pairs) for role in ("FIT", "TUNE")},
        },
        "categories": category_reports,
        "negative_pooled": negative_pooled,
        "label_coverage": {
            "pair_images": len(images),
            "labelled_pair_images": len(labelled_images),
            "unlabelled_pair_images": len(unlabelled_images),
            "unknown_field_values": {
                field: sum(labels[image][field] == "UNKNOWN" for image in labelled_images)
                for field in FIELD_VALUES
            },
        },
        "identities_analysed": len(analysed_identities),
        "d": d_report,
        "decision": {
            "status": decision,
            "basis": "unweighted D, 95% two-way pigeonhole interval",
            "interval_95": interval_unweighted,
        },
    }
    return report


def provider_identity_map(provider_rows: Sequence[Mapping[str, str]], image_ids: Sequence[str]) -> dict[str, str]:
    """Identity of each image is its provider unique_name, which must equal the image id suffix after the first
    underscore (20684_lynx_006 -> lynx_006). Fails on a missing image or any mismatch.
    """
    by_image = {image_id(row["path"]): row["unique_name"] for row in provider_rows}
    identities: dict[str, str] = {}
    for image in sorted(set(image_ids)):
        _check(image in by_image, f"image {image!r} is absent from the provider table")
        identity = by_image[image]
        _check(identity == image.partition("_")[2],
               f"image {image!r}: provider unique_name {identity!r} is not its id suffix")
        identities[image] = identity
    return identities
