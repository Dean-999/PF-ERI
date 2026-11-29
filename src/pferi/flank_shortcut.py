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
                          seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES,
                          keep_draws: bool = False) -> dict[str, Any]:
    """The rank contrasts of the decomposition for several scores of the same pairs, with shared bootstrap draws.

    Returns each method's contrasts and each method's difference from the reference method. With keep_draws the
    result also holds "draws": each defined bootstrap draw as an array per method and contrast, in draw order.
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

    def share(d, method):
        return (d[method]["flank_among_strangers"] - 0.5) / (d[reference]["flank_among_strangers"] - 0.5)

    # Only interpretable when the reference bonus is above 0.5 (PRD, side-direction erasure); a draw at or below
    # 0.5 would make the ratio undefined or reverse its meaning, so the share is then withheld entirely.
    bonus_interval = methods[reference]["flank_among_strangers"]["interval_95"]
    defined = (bonus_interval is not None and bonus_interval[0] > 0.5
               and all(d[reference]["flank_among_strangers"] > 0.5 for d in draws))
    residual = {method: ({"point": share(point, method), "interval_95": interval(lambda d, m=method: share(d, m))}
                         if defined else None)
                for method in values if method != reference}
    result = {"pairs": {name: int(mask.sum()) for name, mask in members.items()}, "identities": len(identities),
              "replicates": replicates, "defined_replicates": len(draws), "seed": seed, "reference": reference,
              "methods": methods, "difference_from_reference": differences, "residual_flank_share": residual}
    if keep_draws:
        result["draws"] = {method: {name: np.array([d[method][name] for d in draws]) for name in RANK_CONTRASTS}
                           for method in values}
    return result


def flank_point(pairs: Sequence[Mapping[str, Any]], categories: Sequence[str], scores: Sequence[float]) -> float:
    """Point estimate of P(DS > DO) with unit weights, as in the decomposition."""
    ds = np.array([p["pair_class"] == DIFFERENT_IDENTITY and c == SAME_FLANK for p, c in zip(pairs, categories)])
    do = np.array([p["pair_class"] == DIFFERENT_IDENTITY and c == OPPOSITE_FLANK for p, c in zip(pairs, categories)])
    use = ds | do
    return weighted_auc(np.asarray(scores, dtype=float)[use], ds[use], np.ones(int(use.sum())))


def side_means(vectors: np.ndarray, sides: Sequence[str], identities: Sequence[str]) -> dict[str, np.ndarray]:
    """Mean embedding per side with every identity weighted equally (each identity's mean, then their mean)."""
    sides, identities = np.asarray(sides), np.asarray(identities)
    means = {}
    for side in ("LEFT", "RIGHT"):
        members = sides == side
        if not members.any():
            raise ValueError(f"no {side} images to define the side direction")
        means[side] = np.mean([vectors[members & (identities == identity)].mean(axis=0)
                               for identity in np.unique(identities[members])], axis=0)
    return means


def side_direction(means: Mapping[str, np.ndarray]) -> np.ndarray:
    difference = means["LEFT"] - means["RIGHT"]
    norm = np.linalg.norm(difference)
    if norm == 0:
        raise ValueError("the side means coincide; no direction to erase")
    return difference / norm


def project(vectors: np.ndarray, direction: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """x - strength (x . u) u for every row; not renormalised, so the guardedness of Px is kept."""
    return vectors - strength * np.outer(vectors @ direction, direction)


def nearest_mean_balanced_accuracy(vectors: np.ndarray, sides: Sequence[str],
                                   means: Mapping[str, np.ndarray]) -> float:
    """Ties (equal distances up to rounding, as after a full projection) count as half correct."""
    sides = np.asarray(sides)
    margin = np.linalg.norm(vectors - means["RIGHT"], axis=1) - np.linalg.norm(vectors - means["LEFT"], axis=1)
    tolerance = 1e-12 * max(1.0, float(np.abs(margin).max(initial=0.0)))
    credit = np.where(np.abs(margin) <= tolerance, 0.5, (margin > 0) == (sides == "LEFT"))
    return float(np.mean([np.mean(credit[sides == side]) for side in ("LEFT", "RIGHT")]))


def control_directions(matrix: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Unit directions drawn from a Gaussian with the sample covariance of the rows of matrix."""
    centered = matrix - matrix.mean(axis=0)
    draws = np.random.default_rng(seed).standard_normal((count, len(matrix))) @ centered / np.sqrt(len(matrix) - 1)
    return draws / np.linalg.norm(draws, axis=1, keepdims=True)


def erasure_outcome(delta_interval, delta_point: float, residual: Mapping[str, Any] | None,
                    control_99: float) -> str:
    """The frozen rule of the side-direction erasure (PRD), for MiewID."""
    beats_control = delta_point > control_99
    if residual is not None and residual["interval_95"] is not None and residual["interval_95"][1] <= 0.25 \
            and beats_control:
        return "BONUS_ON_ONE_DIRECTION"
    if residual is not None and residual["interval_95"] is not None and delta_interval is not None \
            and delta_interval[0] > 0 and beats_control:
        return "PARTIAL"
    return "NOT_LOCALISED"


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


def cancellation_law(cross_flank_identity: float, flank_among_strangers: float) -> float:
    """Phi predicted by the equal-variance binormal model: Psi(Psi^-1(A_id,opp) - Psi^-1(A_flank)) (PRD, T1)."""
    from statistics import NormalDist

    normal = NormalDist()
    return normal.cdf(normal.inv_cdf(cross_flank_identity) - normal.inv_cdf(flank_among_strangers))


def law_outcome(errors: Sequence[float]) -> str:
    """The frozen T1 rule on the absolute prediction errors of the test conditions."""
    errors = np.abs(np.asarray(errors, dtype=float))
    if errors.max() > 0.05:
        return "NOT_SUPPORTED"
    return "LAW_SUPPORTED" if np.mean(errors <= 0.02) >= 0.9 else "LAW_APPROXIMATE"


def _cumulative(scores: np.ndarray, weights: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Total weight of scores at or above each threshold."""
    order = np.argsort(scores)
    tail = np.concatenate([np.cumsum(weights[order][::-1])[::-1], [0.0]])
    return tail[np.searchsorted(scores[order], thresholds, side="left")]


def oracle_category_thresholds(scores, genuine, categories, weights, target_recall: float) -> dict[str, Any]:
    """Category thresholds minimising overall false merges at overall recall >= target, chosen in hindsight (T2).

    Candidate thresholds are each category's genuine scores (plus +inf for proposing nothing): any other threshold
    has the same recall as the next genuine score above it and at least its false merges.
    """
    scores, genuine = np.asarray(scores, dtype=float), np.asarray(genuine, dtype=bool)
    categories, weights = np.asarray(categories), np.asarray(weights, dtype=float)
    total_genuine, total_strangers = weights[genuine].sum(), weights[~genuine].sum()
    tables = {}
    for category in CATEGORIES:
        member = categories == category
        thresholds = np.unique(np.concatenate([scores[member & genuine], [np.inf]]))[::-1]
        tables[category] = (thresholds,
                            _cumulative(scores[member & genuine], weights[member & genuine], thresholds),
                            _cumulative(scores[member & ~genuine], weights[member & ~genuine], thresholds))
    needed = target_recall * total_genuine - 1e-9
    _, tp_s, fp_s = tables[SAME_FLANK]
    _, tp_o, fp_o = tables[OPPOSITE_FLANK]
    t_l, tp_l, fp_l = tables[LIMITED]
    remaining = needed - (tp_s[:, None] + tp_o[None, :])
    position = np.searchsorted(tp_l, np.maximum(remaining, 0.0), side="left")
    feasible = position < len(tp_l)
    total = fp_s[:, None] + fp_o[None, :] + fp_l[np.minimum(position, len(tp_l) - 1)]
    total = np.where(feasible, total, np.inf)
    i, j = np.unravel_index(np.argmin(total), total.shape)
    chosen = {SAME_FLANK: (i, tables[SAME_FLANK]), OPPOSITE_FLANK: (j, tables[OPPOSITE_FLANK]),
              LIMITED: (position[i, j], tables[LIMITED])}
    rates = {}
    for category, (index, (_, tp, fp)) in chosen.items():
        member = categories == category
        strangers = weights[member & ~genuine].sum()
        rates[category] = float(fp[index] / strangers) if strangers > 0 else None
    return {"false_merge_rate": float(total[i, j] / total_strangers),
            "recall": float((tp_s[i] + tp_o[j] + tp_l[position[i, j]]) / total_genuine),
            "category_false_merge_rate": rates,
            # None means the category proposes nothing (threshold +inf).
            "thresholds": {category: (float(table[0][index]) if np.isfinite(table[0][index]) else None)
                           for category, (index, table) in chosen.items()}}


def binned_likelihood_ratio(scores, genuine, bins: int = 10) -> dict[str, Any]:
    """Genuine-to-stranger count ratio in score-quantile bins, and whether it never decreases (T2 diagnostic)."""
    scores, genuine = np.asarray(scores, dtype=float), np.asarray(genuine, dtype=bool)
    edges = np.quantile(scores, np.linspace(0, 1, bins + 1))
    index = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, bins - 1)
    ratios = [float(genuine[index == b].sum() / max(int((~genuine[index == b]).sum()), 1)) for b in range(bins)]
    return {"edges": [float(e) for e in edges], "ratios": ratios,
            "non_decreasing": bool(all(b >= a for a, b in zip(ratios, ratios[1:])))}


def pair_category_matrix(side_probabilities: np.ndarray, flank_yes: np.ndarray) -> np.ndarray:
    """Most probable S1 category index (CATEGORIES order) for every image pair, as an n x n int8 matrix."""
    left, right = SIDE_CLASSES.index("LEFT"), SIDE_CLASSES.index("RIGHT")
    flank = np.outer(flank_yes, flank_yes)
    same = flank * (np.outer(side_probabilities[:, left], side_probabilities[:, left])
                    + np.outer(side_probabilities[:, right], side_probabilities[:, right]))
    opposite = flank * (np.outer(side_probabilities[:, left], side_probabilities[:, right])
                        + np.outer(side_probabilities[:, right], side_probabilities[:, left]))
    return np.argmax(np.stack([same, opposite, 1.0 - same - opposite]), axis=0).astype(np.int8)


def catalogue_replay(vectors: np.ndarray, identities: Sequence[str], categories: np.ndarray, cut: float,
                     multiplicity: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Average-linkage clustering on cosine distance, cut where linkage similarity falls below cut (PRD).

    multiplicity weights pairs for the identity bootstrap: a same-identity pair by its identity's count, a stranger
    pair by the product of the two counts. Without it every pair has weight 1.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    identities = np.asarray(identities)
    labels = fcluster(linkage(vectors, method="average", metric="cosine"), t=1.0 - cut, criterion="distance")
    count = np.array([1.0 if multiplicity is None else multiplicity[identity] for identity in identities])
    upper = np.triu(np.ones((len(identities), len(identities)), dtype=bool), k=1)
    same_identity = identities[:, None] == identities[None, :]
    weight = np.where(same_identity, count[:, None], np.outer(count, count))
    merged = (labels[:, None] == labels[None, :]) & upper
    genuine, strangers = same_identity & upper, ~same_identity & upper
    same_flank = categories == CATEGORIES.index(SAME_FLANK)
    false_merges = merged & strangers
    per_cluster = {}
    for label, identity in zip(labels, identities):
        per_cluster.setdefault(label, set()).add(identity)
    return {"clusters": len(per_cluster), "identities": len(set(identities)),
            "mixed_clusters": sum(len(members) > 1 for members in per_cluster.values()),
            "recall": float(weight[merged & genuine].sum() / weight[genuine].sum()),
            "stranger_merge_rate": float(weight[false_merges].sum() / weight[strangers].sum()),
            "precision": float(weight[merged & genuine].sum() / weight[merged].sum()) if merged.any() else None,
            "same_flank_share_of_false_merges": (float(weight[false_merges & same_flank].sum()
                                                       / weight[false_merges].sum()) if false_merges.any() else None),
            "same_flank_share_of_strangers": float(weight[strangers & same_flank].sum() / weight[strangers].sum())}


def axis_bonus_terms(pairs: Sequence[Mapping[str, Any]], categories: Sequence[str], scores: Sequence[float],
                     products: Sequence[float], predicted: float | None, *, seed: int = DEFAULT_SEED,
                     replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """Score-level stranger bonus B, its exact side-axis term B_axis, B_axis / B and predicted / B (PRD, part B).

    products holds c_a c_b for each pair, the product of the two images' coordinates on the side direction.
    """
    use = np.array([p["pair_class"] == DIFFERENT_IDENTITY and c in (SAME_FLANK, OPPOSITE_FLANK)
                    for p, c in zip(pairs, categories)])
    kept = [p for p, flag in zip(pairs, use) if flag]
    same = np.array([c == SAME_FLANK for c, flag in zip(categories, use) if flag])
    score = np.asarray(scores, dtype=float)[use]
    product = np.asarray(products, dtype=float)[use]
    identities = sorted({p[key] for p in kept for key in ("identity_a", "identity_b")})
    index = {identity: position for position, identity in enumerate(identities)}
    index_a = np.array([index[p["identity_a"]] for p in kept])
    index_b = np.array([index[p["identity_b"]] for p in kept])

    def difference(values, weights):
        return (np.average(values[same], weights=weights[same])
                - np.average(values[~same], weights=weights[~same]))

    def estimate(weights):
        if weights[same].sum() == 0 or weights[~same].sum() == 0:
            return None
        bonus, axis = difference(score, weights), difference(product, weights)
        return {"bonus": bonus, "axis_term": axis, "axis_share": axis / bonus if bonus != 0 else None,
                "predicted_over_bonus": None if predicted is None or bonus == 0 else predicted / bonus}

    point = estimate(np.ones(len(kept)))
    if point is None:
        raise ValueError("both stranger cells (DS and DO) need pairs")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(identities), size=len(identities)), minlength=len(identities))
        value = estimate(pigeonhole_weights(multiplicity, index_a, index_b))
        if value is not None:
            draws.append(value)
    result = {"predicted_bonus": predicted, "pairs": {"DS": int(same.sum()), "DO": int((~same).sum())},
              "identities": len(identities), "defined_replicates": len(draws)}
    for name in point:
        values = [d[name] for d in draws if d[name] is not None]
        result[name] = None if point[name] is None else {"point": point[name],
                        "interval_95": [float(v) for v in np.percentile(values, INTERVAL_PERCENTILES)] if values else None}
    return result


def geometry_outcome(ratio_interval) -> str:
    """The frozen part-B rule on the interval of predicted / observed bonus."""
    if ratio_interval is None:
        return "NOT_PREDICTED"
    low, high = ratio_interval
    if 0.8 <= low and high <= 1.25:
        return "CLOSE"
    if 0.5 <= low and high <= 2.0:
        return "SAME_ORDER"
    return "NOT_PREDICTED"


def axis_outcome(alignment: float, null_99: float, delta_interval, delta_point: float, control_99: float,
                 residual: Mapping[str, Any] | None) -> str:
    """The frozen part-A rule: alignment beyond the null and a transfer erasure that beats its control."""
    if not (abs(alignment) > null_99 and delta_interval is not None and delta_interval[0] > 0
            and delta_point > control_99):
        return "SPECIES_SPECIFIC"
    if residual is None or residual["interval_95"] is None:
        return "SPECIES_SPECIFIC"  # the residual share is undefined, so the transfer cannot be graded
    return "SHARED_AXIS" if residual["interval_95"][1] <= 0.5 else "PARTLY_SHARED"


def retrieval_outcomes(vectors: np.ndarray, identities: Sequence[str], encounters: Sequence[str],
                       categories: np.ndarray) -> dict[str, np.ndarray]:
    """Per-query retrieval outcomes against all images of other encounters (PRD, ranked retrieval).

    Returns, for every query with a same-identity image in another encounter: top-1 and top-5 hits, whether the
    top-1 candidate is a stranger on the same flank, and the SAME_FLANK share among the query's stranger candidates.
    """
    identities, encounters = np.asarray(identities), np.asarray(encounters)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not (np.isfinite(vectors).all() and (norms > 0).all()):
        raise ValueError("retrieval needs finite, non-zero embeddings")
    unit = vectors / norms
    same_flank = CATEGORIES.index(SAME_FLANK)
    rows = {"query": [], "top1": [], "top5": [], "top1_stranger": [], "top1_same_flank_stranger": [],
            "stranger_same_flank_share": []}
    for start in range(0, len(unit), 512):
        block = unit[start:start + 512] @ unit.T
        for offset, similarity in enumerate(block):
            query = start + offset
            allowed = encounters != encounters[query]
            genuine = allowed & (identities == identities[query])
            if not genuine.any():
                continue
            strangers = allowed & (identities != identities[query])
            ranked = np.argsort(np.where(allowed, -similarity, np.inf), kind="stable")[:5]
            top = ranked[0]
            rows["query"].append(query)
            rows["top1"].append(bool(genuine[top]))
            rows["top5"].append(bool(genuine[ranked].any()))
            rows["top1_stranger"].append(bool(strangers[top]))
            rows["top1_same_flank_stranger"].append(bool(strangers[top] and categories[query, top] == same_flank))
            rows["stranger_same_flank_share"].append(float(np.mean(categories[query, strangers] == same_flank))
                                                     if strangers.any() else np.nan)
    return {key: np.asarray(value) for key, value in rows.items()}


def retrieval_summary(outcomes: Mapping[str, Mapping[str, np.ndarray]], query_identities: Sequence[str],
                      reference: str, *, seed: int, replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """Identity-bootstrap summary of retrieval outcomes for several scores on the same queries (fixed gallery)."""
    query_identities = np.asarray(query_identities)
    identities = sorted(set(query_identities))
    index = np.array([identities.index(i) for i in query_identities])

    def metrics(result, weights):
        stranger = result["top1_stranger"]
        values = {"top1": np.average(result["top1"], weights=weights),
                  "top5": np.average(result["top5"], weights=weights)}
        if weights[stranger].sum() > 0:
            values["same_flank_intrusion"] = np.average(result["top1_same_flank_stranger"][stranger],
                                                        weights=weights[stranger])
            values["same_flank_base_share"] = np.average(result["stranger_same_flank_share"][stranger],
                                                         weights=weights[stranger])
        else:
            values["same_flank_intrusion"] = values["same_flank_base_share"] = np.nan
        return values

    point = {name: metrics(result, np.ones(len(index))) for name, result in outcomes.items()}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(identities), size=len(identities)), minlength=len(identities))
        draws.append({name: metrics(result, multiplicity[index].astype(float)) for name, result in outcomes.items()})

    def interval(get):
        values = np.array([get(d) for d in draws], dtype=float)
        values = values[np.isfinite(values)]
        return [float(v) for v in np.percentile(values, INTERVAL_PERCENTILES)] if values.size else None

    names = point[reference].keys()
    return {"queries": int(len(index)), "identities": len(identities), "seed": seed, "replicates": replicates,
            "methods": {m: {k: {"point": float(point[m][k]), "interval_95": interval(lambda d, m=m, k=k: d[m][k])}
                            for k in names} for m in outcomes},
            "difference_from_reference": {
                m: {k: {"point": float(point[m][k] - point[reference][k]),
                        "interval_95": interval(lambda d, m=m, k=k: d[m][k] - d[reference][k])} for k in names}
                for m in outcomes if m != reference}}


def retrieval_outcome(top1_differences: Sequence[Sequence[float] | None]) -> str:
    """The frozen retrieval rule over the per-role top-1 difference intervals."""
    if any(interval is not None and interval[1] < 0 for interval in top1_differences):
        return "RETRIEVAL_LOSS"
    if all(interval is not None and interval[0] > 0 for interval in top1_differences):
        return "RETRIEVAL_GAIN"
    return "NO_RETRIEVAL_CHANGE"


PROBE_PENALTIES = tuple(10.0 ** k for k in range(-4, 3))


def fit_side_probe(vectors: np.ndarray, sides: Sequence[str], identities: Sequence[str],
                   penalty: float) -> tuple[np.ndarray, float]:
    """Identity-weighted L2 logistic regression for LEFT (1) against RIGHT (0); the bias is not penalised."""
    from scipy.optimize import minimize

    y = (np.asarray(sides) == "LEFT").astype(float)
    identities = np.asarray(identities)
    _, inverse, counts = np.unique(identities, return_inverse=True, return_counts=True)
    weight = 1.0 / counts[inverse]
    weight /= weight.sum()

    def objective(parameters):
        w, b = parameters[:-1], parameters[-1]
        z = vectors @ w + b
        loss = np.sum(weight * (np.logaddexp(0.0, z) - y * z)) + 0.5 * penalty * (w @ w)
        residual = weight * (1.0 / (1.0 + np.exp(-z)) - y)
        return loss, np.append(vectors.T @ residual + penalty * w, residual.sum())

    result = minimize(objective, np.zeros(vectors.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"maxiter": 5000})
    if not result.success:
        raise RuntimeError(f"side probe did not converge: {result.message}")
    return result.x[:-1], float(result.x[-1])


def choose_probe_penalty(vectors, sides, identities, *, seed: int, folds: int = 5) -> dict[str, Any]:
    """Identity-grouped cross-validation of the probe penalty on the weighted log loss."""
    identities = np.asarray(identities)
    sides = np.asarray(sides)
    groups = sorted(set(identities))
    order = np.random.default_rng(seed).permutation(len(groups))
    fold_of = {groups[i]: position % folds for position, i in enumerate(order)}
    fold = np.array([fold_of[i] for i in identities])
    losses = {}
    for penalty in PROBE_PENALTIES:
        total = 0.0
        for k in range(folds):
            train, test = fold != k, fold == k
            w, b = fit_side_probe(vectors[train], sides[train], identities[train], penalty)
            z = vectors[test] @ w + b
            y = (sides[test] == "LEFT").astype(float)
            _, inverse, counts = np.unique(identities[test], return_inverse=True, return_counts=True)
            weight = 1.0 / counts[inverse]
            total += np.sum(weight * (np.logaddexp(0.0, z) - y * z)) / weight.sum()
        losses[penalty] = total / folds
    best = min(losses, key=losses.get)
    return {"penalty": best, "cross_validated_log_loss": {str(k): float(v) for k, v in losses.items()}}


def balanced_accuracy_interval(correct: np.ndarray, sides: Sequence[str], identities: Sequence[str], *,
                               seed: int, replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """Balanced accuracy of per-image correctness with an identity-bootstrap interval."""
    correct, sides, identities = np.asarray(correct, dtype=float), np.asarray(sides), np.asarray(identities)
    groups = sorted(set(identities))
    index = np.array([groups.index(i) for i in identities])

    def balanced(weights):
        values = [np.average(correct[sides == side], weights=weights[sides == side])
                  for side in ("LEFT", "RIGHT") if weights[sides == side].sum() > 0]
        return float(np.mean(values)) if len(values) == 2 else np.nan

    point = balanced(np.ones(len(correct)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(groups), size=len(groups)), minlength=len(groups))
        draws.append(balanced(multiplicity[index].astype(float)))
    draws = np.array(draws)
    draws = draws[np.isfinite(draws)]
    return {"point": point, "interval_95": [float(v) for v in np.percentile(draws, INTERVAL_PERCENTILES)],
            "images": int(len(correct)), "identities": len(groups)}


def probe_outcome(miewid_intervals, megadescriptor_intervals) -> str:
    """The frozen strong-probe rule over both evaluation roles."""
    if all(i[0] > 0.8 for i in miewid_intervals) and all(i[1] < 0.6 for i in megadescriptor_intervals):
        return "CONTRAST_HOLDS"
    if all(i[0] > 0.6 for i in megadescriptor_intervals):
        return "SIDE_READABLE_IN_BOTH"
    return "INCONCLUSIVE"


def cross_flank_outcomes(vectors: np.ndarray, identities: Sequence[str], encounters: Sequence[str],
                         sides: Sequence[str | None]) -> dict[str, np.ndarray]:
    """Per-query retrieval of an animal's other flank (PRD, cross-flank retrieval).

    Lateral queries are ranked against lateral images of the opposite side from other encounters; queries
    whose identity has no such image are dropped. Returns top-1 and top-5 hits and the chance share.
    """
    identities, encounters = np.asarray(identities), np.asarray(encounters)
    sides = np.asarray([side if side in ("LEFT", "RIGHT") else "" for side in sides])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not (np.isfinite(vectors).all() and (norms > 0).all()):
        raise ValueError("cross-flank retrieval needs finite, non-zero embeddings")
    unit = vectors / norms
    rows = {"query": [], "top1": [], "top5": [], "chance": []}
    for query in np.flatnonzero(sides != ""):
        opposite = "RIGHT" if sides[query] == "LEFT" else "LEFT"
        gallery = np.flatnonzero((sides == opposite) & (encounters != encounters[query]))
        genuine = identities[gallery] == identities[query]
        if not genuine.any():
            continue
        ranked = np.argsort(-(unit[gallery] @ unit[query]), kind="stable")[:5]
        rows["query"].append(int(query))
        rows["top1"].append(bool(genuine[ranked[0]]))
        rows["top5"].append(bool(genuine[ranked].any()))
        rows["chance"].append(float(genuine.mean()))
    return {key: np.asarray(value) for key, value in rows.items()}


def weighted_metric_summary(outcomes: Mapping[str, Mapping[str, np.ndarray]], metrics: Sequence[str],
                            query_identities: Sequence[str], reference: str, *, seed: int,
                            replicates: int = DEFAULT_REPLICATES) -> dict[str, Any]:
    """Means of per-query metrics with an identity bootstrap over queries (fixed gallery), paired across methods."""
    query_identities = np.asarray(query_identities)
    groups = sorted(set(query_identities))
    index = np.searchsorted(groups, query_identities)

    def means(weights):
        return {m: {k: float(np.average(o[k].astype(float), weights=weights)) for k in metrics}
                for m, o in outcomes.items()}

    point = means(np.ones(len(index)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(0, len(groups), size=len(groups)), minlength=len(groups))
        draws.append(means(multiplicity[index].astype(float)))

    def interval(get):
        return [float(v) for v in np.percentile([get(d) for d in draws], INTERVAL_PERCENTILES)]

    return {"queries": int(len(index)), "identities": len(groups), "seed": seed, "replicates": replicates,
            "methods": {m: {k: {"point": point[m][k], "interval_95": interval(lambda d, m=m, k=k: d[m][k])}
                            for k in metrics} for m in outcomes},
            "difference_from_reference": {
                m: {k: {"point": point[m][k] - point[reference][k],
                        "interval_95": interval(lambda d, m=m, k=k: d[m][k] - d[reference][k])} for k in metrics}
                for m in outcomes if m != reference}}


def cross_flank_outcome(top1_differences) -> str:
    """The frozen cross-flank retrieval rule over the per-set top-1 difference intervals."""
    if any(i[1] < 0 for i in top1_differences):
        return "CROSS_FLANK_LOSS"
    if all(i[0] > 0 for i in top1_differences):
        return "CROSS_FLANK_GAIN"
    return "NO_CROSS_FLANK_CHANGE"
