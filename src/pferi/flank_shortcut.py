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
