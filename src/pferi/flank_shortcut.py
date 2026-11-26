"""Flank shortcut: does the frozen matcher rank an animal's opposite flank above a stranger's same flank?

The statistic is the probability that a same-identity OPPOSITE_FLANK pair scores above a different-identity
SAME_FLANK pair (ties count 0.5), the ROC AUC of matcher scores between those two groups. A value of 0.5 means
the matcher cannot tell the two apart. Pair categories are the most probable S1 category. The interval comes
from the two-way pigeonhole bootstrap over identities shared with P1, Q1 and Q2.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pferi.p1_check import (
    DEFAULT_REPLICATES, DEFAULT_SEED, INTERVAL_PERCENTILES, LIMITED, OPPOSITE_FLANK, SAME_FLANK, pigeonhole_weights,
    weighted_auc,
)
from pferi.side_estimator import SIDE_CLASSES, pair_probabilities

CATEGORIES = (SAME_FLANK, OPPOSITE_FLANK, LIMITED)
SAME_IDENTITY = "SAME_IDENTITY"
DIFFERENT_IDENTITY = "DIFFERENT_IDENTITY"


def most_probable_categories(pairs: Sequence[Mapping[str, Any]],
                             predictions: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Most probable pair category from each image's S1 side probabilities and P(flank YES)."""
    def arrays(key: str) -> tuple[np.ndarray, np.ndarray]:
        records = [predictions[pair[key]] for pair in pairs]
        sides = np.array([[record["side_probabilities"][name] for name in SIDE_CLASSES] for record in records])
        return sides, np.array([record["flank_yes_probability"] for record in records], dtype=float)

    side_a, flank_a = arrays("image_a")
    side_b, flank_b = arrays("image_b")
    probabilities = pair_probabilities(side_a, flank_a, side_b, flank_b)
    return [CATEGORIES[index] for index in np.argmax(probabilities, axis=1)]


def human_side_records(labels: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, Any]]:
    """One-hot side records from human labels; UNKNOWN side or a flank other than YES yields LIMITED pairs."""
    records = {}
    for image, label in labels.items():
        probabilities = dict.fromkeys(SIDE_CLASSES, 0.0)
        if label["side"] in probabilities:
            probabilities[label["side"]] = 1.0
        records[image] = {"side_probabilities": probabilities,
                          "flank_yes_probability": 1.0 if label["flank"] == "YES" else 0.0}
    return records


def outcome(result: Mapping[str, Any]) -> str:
    """The frozen rule: shortcut interval contains 0.5 and the control interval lies entirely above it."""
    shortcut, control = result["interval_95"], (result["control"] or {}).get("interval_95")
    if shortcut is None or control is None:
        return "INCONCLUSIVE"
    if shortcut[0] <= 0.5 <= shortcut[1] and control[0] > shortcut[1]:
        return "SHORTCUT_PRESENT"
    if shortcut[0] > 0.5:
        return "NOT_PRESENT"
    return "INCONCLUSIVE"


def flank_shortcut(pairs: Sequence[Mapping[str, Any]], predictions: Mapping[str, Mapping[str, Any]], *,
                   seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """Summarise one role's main pairs: cell sizes and median scores, and the shortcut AUC with its interval."""
    categories = most_probable_categories(pairs, predictions)
    cells: dict[str, dict[str, Any]] = {}
    for identity_class in (SAME_IDENTITY, DIFFERENT_IDENTITY):
        for category in CATEGORIES:
            scores = [pair["score"] for pair, assigned in zip(pairs, categories)
                      if pair["pair_class"] == identity_class and assigned == category]
            cells[f"{identity_class}/{category}"] = {
                "pairs": len(scores), "median_score": float(np.median(scores)) if scores else None,
            }

    shortcut = _auc_interval(pairs, categories, OPPOSITE_FLANK, seed=seed, replicates=replicates)
    control = (_auc_interval(pairs, categories, SAME_FLANK, seed=seed, replicates=replicates)
               if cells[f"{SAME_IDENTITY}/{SAME_FLANK}"]["pairs"] else None)
    if control is not None:
        control["statistic"] = ("Recognition control: P(score of a same-identity SAME_FLANK pair > score of a "
                                "different-identity SAME_FLANK pair)")
    return {
        "statistic": "P(score of a same-identity OPPOSITE_FLANK pair > score of a different-identity SAME_FLANK pair)",
        **shortcut,
        "replicates": replicates,
        "seed": seed,
        "control": control,
        "cells": cells,
    }


CELLS = ("SS", "SO", "DS", "DO")
RANK_CONTRASTS = {"flank_among_strangers": ("DS", "DO"), "cross_flank_identity": ("SO", "DO"),
                  "recognition_control": ("SS", "DS"), "shortcut": ("SO", "DS")}
DIFFERENCES = {"flank_among_strangers": (("DS", 1), ("DO", -1)), "flank_among_genuine": (("SS", 1), ("SO", -1)),
               "cross_flank_identity": (("SO", 1), ("DO", -1)), "within_flank_identity": (("SS", 1), ("DS", -1)),
               "interaction": (("SS", 1), ("SO", -1), ("DS", -1), ("DO", 1)), "shortcut_gap": (("SO", 1), ("DS", -1))}


def decomposition(pairs: Sequence[Mapping[str, Any]], categories: Sequence[str], *, threshold: float | None,
                  seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """Identity-by-flank 2 x 2 decomposition of matcher scores (PRD, "Identity-by-flank decomposition").

    Cells: S/D for same/different identity, S/O for SAME_FLANK/OPPOSITE_FLANK; LIMITED pairs are dropped.
    Rank contrasts are weighted AUCs, decision contrasts are differences of the shares proposed SAME
    (score >= threshold), score contrasts are differences of mean scores. All use the same bootstrap draws.
    """
    if len(categories) != len(pairs):
        raise ValueError("one category per pair is required")
    relation = {SAME_FLANK: "S", OPPOSITE_FLANK: "O"}
    kept = [(pair, ("S" if pair["pair_class"] == SAME_IDENTITY else "D") + relation[category])
            for pair, category in zip(pairs, categories) if category in relation]
    if any((pair["pair_class"] == SAME_IDENTITY) != (pair["identity_a"] == pair["identity_b"]) for pair, _ in kept):
        raise ValueError("pair_class disagrees with the pair identities")
    scores = np.array([pair["score"] for pair, _ in kept], dtype=float)
    cell = np.array([name for _, name in kept])
    members = {name: cell == name for name in CELLS}
    if not all(mask.any() for mask in members.values()):
        raise ValueError("every cell of the decomposition needs at least one pair")
    identities = sorted({pair[key] for pair, _ in kept for key in ("identity_a", "identity_b")})
    index = {identity: position for position, identity in enumerate(identities)}
    index_a = np.array([index[pair["identity_a"]] for pair, _ in kept], dtype=int)
    index_b = np.array([index[pair["identity_b"]] for pair, _ in kept], dtype=int)
    proposed = None if threshold is None else (scores >= threshold).astype(float)

    def estimate(weights: np.ndarray) -> dict[str, dict[str, float]] | None:
        totals = {name: float(weights[mask].sum()) for name, mask in members.items()}
        if min(totals.values()) <= 0:
            return None
        levels = {"score": {name: float(weights[mask] @ scores[mask]) / totals[name] for name, mask in members.items()}}
        if proposed is not None:
            levels["decision"] = {name: float(weights[mask] @ proposed[mask]) / totals[name]
                                  for name, mask in members.items()}
        result = {"rank": {}}
        for name, (high, low) in RANK_CONTRASTS.items():
            use = members[high] | members[low]
            result["rank"][name] = weighted_auc(scores[use], members[high][use], weights[use])
        for level, means in levels.items():
            result[f"{level}_cells"] = means
            result[level] = {name: sum(sign * means[c] for c, sign in terms) for name, terms in DIFFERENCES.items()}
        return result

    point = estimate(np.ones(len(kept)))
    rng = np.random.default_rng(seed)
    draws, undefined = [], 0
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(identities), size=len(identities)), minlength=len(identities))
        value = estimate(pigeonhole_weights(multiplicity, index_a, index_b))
        if value is None:
            undefined += 1
        else:
            draws.append(value)

    def summarise(group: str) -> dict[str, dict[str, Any]]:
        return {name: {"point": point[group][name],
                       "interval_95": [float(v) for v in np.percentile([d[group][name] for d in draws],
                                                                        INTERVAL_PERCENTILES)] if draws else None}
                for name in point[group]}

    report = {"pairs": {name: int(mask.sum()) for name, mask in members.items()}, "identities": len(identities),
              "replicates": replicates, "seed": seed, "undefined_replicates": undefined, "threshold": threshold}
    for group in point:
        report[group] = summarise(group)
    report["outcome"] = decomposition_outcome(report)
    return report


def paired_rank_contrasts(pairs: Sequence[Mapping[str, Any]], categories: Sequence[str],
                          scores: Mapping[str, Sequence[float]], reference: str, *,
                          seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """The rank contrasts of the decomposition for several scores of the same pairs, with shared bootstrap draws.

    Returns each method's contrasts and each method's difference from the reference method.
    """
    if reference not in scores or len(categories) != len(pairs):
        raise ValueError("the reference must be scored and every pair needs a category")
    relation = {SAME_FLANK: "S", OPPOSITE_FLANK: "O"}
    keep = np.array([category in relation for category in categories])
    cell = np.array([("S" if pair["pair_class"] == SAME_IDENTITY else "D") + relation[category]
                     for pair, category in zip(pairs, categories) if category in relation])
    values = {name: np.asarray(column, dtype=float)[keep] for name, column in scores.items()}
    if any(len(column) != len(pairs) for column in scores.values()):
        raise ValueError("every score column must have one value per pair")
    if not all(np.isfinite(column).all() for column in values.values()):
        raise ValueError("scores must be finite for every compared pair")
    members = {name: cell == name for name in CELLS}
    if not all(mask.any() for mask in members.values()):
        raise ValueError("every cell of the decomposition needs at least one pair")
    kept = [pair for pair, flag in zip(pairs, keep) if flag]
    identities = sorted({pair[key] for pair in kept for key in ("identity_a", "identity_b")})
    index = {identity: position for position, identity in enumerate(identities)}
    index_a = np.array([index[pair["identity_a"]] for pair in kept], dtype=int)
    index_b = np.array([index[pair["identity_b"]] for pair in kept], dtype=int)

    def estimate(weights):
        out = {}
        for method, column in values.items():
            out[method] = {}
            for name, (high, low) in RANK_CONTRASTS.items():
                use = members[high] | members[low]
                out[method][name] = weighted_auc(column[use], members[high][use], weights[use])
        return out

    point = estimate(np.ones(len(kept)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(identities), size=len(identities)), minlength=len(identities))
        value = estimate(pigeonhole_weights(multiplicity, index_a, index_b))
        if all(v is not None for m in value.values() for v in m.values()):
            draws.append(value)

    def interval(get):
        return [float(v) for v in np.percentile([get(d) for d in draws], INTERVAL_PERCENTILES)] if draws else None

    methods = {method: {name: {"point": point[method][name],
                               "interval_95": interval(lambda d, m=method, n=name: d[m][n])}
                        for name in RANK_CONTRASTS} for method in values}
    differences = {method: {name: {"point": point[method][name] - point[reference][name],
                                   "interval_95": interval(lambda d, m=method, n=name: d[m][n] - d[reference][n])}
                            for name in RANK_CONTRASTS} for method in values if method != reference}
    return {"pairs": {name: int(mask.sum()) for name, mask in members.items()}, "identities": len(identities),
            "replicates": replicates, "defined_replicates": len(draws), "seed": seed, "reference": reference,
            "methods": methods, "difference_from_reference": differences}


def decomposition_outcome(report: Mapping[str, Any]) -> str:
    """The frozen rule on the stranger flank effect, at rank and decision level."""
    rank = report["rank"]["flank_among_strangers"]["interval_95"]
    decision = (report.get("decision") or {}).get("flank_among_strangers", {}).get("interval_95")
    if rank is None or decision is None:
        return "INCONCLUSIVE"
    if rank[0] > 0.5 and decision[0] > 0:
        return "FLANK_BONUS_PRESENT"
    if rank[0] <= 0.5 and decision[0] <= 0:
        return "NOT_PRESENT"
    return "INCONCLUSIVE"


def _auc_interval(pairs: Sequence[Mapping[str, Any]], categories: Sequence[str], same_identity_category: str, *,
                  seed: int, replicates: int) -> dict[str, Any]:
    """AUC of same-identity pairs in one category against different-identity SAME_FLANK pairs, with its interval."""
    selected = [(pair, pair["pair_class"] == SAME_IDENTITY) for pair, category in zip(pairs, categories)
                if (pair["pair_class"], category) in ((SAME_IDENTITY, same_identity_category),
                                                      (DIFFERENT_IDENTITY, SAME_FLANK))]
    scores = np.array([pair["score"] for pair, _ in selected], dtype=float)
    positive = np.array([is_same for _, is_same in selected], dtype=bool)
    identities = sorted({pair[key] for pair, _ in selected for key in ("identity_a", "identity_b")})
    index = {identity: position for position, identity in enumerate(identities)}
    index_a = np.array([index[pair["identity_a"]] for pair, _ in selected], dtype=int)
    index_b = np.array([index[pair["identity_b"]] for pair, _ in selected], dtype=int)

    point = weighted_auc(scores, positive, np.ones(len(selected)))
    rng = np.random.default_rng(seed)
    values, undefined = [], 0
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(identities), size=len(identities)), minlength=len(identities))
        value = weighted_auc(scores, positive, pigeonhole_weights(multiplicity, index_a, index_b))
        if value is None:
            undefined += 1
        else:
            values.append(value)
    return {
        "point": point,
        "interval_95": [float(value) for value in np.percentile(values, INTERVAL_PERCENTILES)] if values else None,
        "identities": len(identities),
        "undefined_replicates": undefined,
    }
