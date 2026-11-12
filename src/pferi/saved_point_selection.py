"""Exact ranking scores and tie-aware coverage probabilities for saved costs."""

from fractions import Fraction

import numpy as np


def point_scores(matrix, source_cell, visual_cell):
    """Return exact selected-cost and local margin scores for a saved cost matrix."""
    if int(np.argmin(matrix[source_cell])) != visual_cell:
        raise ValueError("visual_cell is not the first row-major minimum")

    selected = Fraction.from_float(float(matrix[source_cell, visual_cell]))
    forward = min(
        Fraction.from_float(float(matrix[source_cell, other]))
        for other in range(matrix.shape[1]) if other != visual_cell
    ) - selected
    reciprocal = Fraction(0)
    if int(np.argmin(matrix[:, visual_cell])) == source_cell:
        reverse = min(
            Fraction.from_float(float(matrix[other, visual_cell]))
            for other in range(matrix.shape[0]) if other != source_cell
        ) - selected
        reciprocal = min(forward, reverse)
    return {"cost": -selected, "forward": forward, "reciprocal": reciprocal}


def acceptance_probabilities(scores, coverage):
    """Return exact equal-weight acceptance probabilities, sharing boundary ties."""
    scores = list(scores)
    if not scores:
        return []
    coverage = Fraction(coverage)
    if not 0 <= coverage <= 1:
        raise ValueError("coverage must be between zero and one")

    remaining = len(scores) * coverage
    probabilities = [Fraction(0) for _ in scores]
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and scores[ranked[end]] == scores[ranked[start]]:
            end += 1
        probability = min(Fraction(1), remaining / (end - start))
        for index in ranked[start:end]:
            probabilities[index] = probability
        remaining -= probability * (end - start)
        start = end
    return probabilities
