from fractions import Fraction as F

import numpy as np
import pytest

from pferi.saved_point_selection import acceptance_probabilities, point_scores


def test_point_scores_use_exact_margins_when_reverse_column_selects_source():
    costs = np.array([
        [4.0, 0.1, 0.4],
        [0.3, 0.5, 0.6],
        [0.4, 0.2, 0.7],
    ], dtype=np.float64)

    selected = F.from_float(0.1)
    assert point_scores(costs, 0, 1) == {
        "cost": -selected,
        "forward": F.from_float(0.4) - selected,
        "reciprocal": F.from_float(0.2) - selected,
    }


def test_point_scores_enforce_first_argmin_and_zero_nonreciprocal_margin():
    tied = np.array([[1.0, 1.0, 2.0], [3.0, 4.0, 5.0], [4.0, 3.0, 6.0]])
    with pytest.raises(ValueError, match="first row-major minimum"):
        point_scores(tied, 0, 1)
    assert point_scores(tied, 0, 0) == {
        "cost": F(-1), "forward": F(0), "reciprocal": F(0),
    }

    costs = np.array([[2.0, 0.0, 4.0], [1.0, -1.0, 3.0], [3.0, 1.0, 5.0]])
    assert point_scores(costs, 0, 1) == {
        "cost": F(0), "forward": F(2), "reciprocal": F(0),
    }


def test_reciprocal_margin_greater_than_twice_perturbation_preserves_both_choices():
    costs = np.array([
        [5.0, 1.0, 4.0],
        [3.0, 5.0, 6.0],
        [4.0, 3.0, 7.0],
    ], dtype=np.float64)
    epsilon = F(1, 2)
    scores = point_scores(costs, 0, 1)
    assert scores["reciprocal"] > 2 * epsilon

    perturbed = costs.copy()
    perturbed[0, 1] += float(epsilon)
    perturbed[0, [0, 2]] -= float(epsilon)
    perturbed[[1, 2], 1] -= float(epsilon)
    assert int(np.argmin(perturbed[0])) == 1
    assert int(np.argmin(perturbed[:, 1])) == 0


def test_acceptance_probabilities_split_boundary_ties_exactly():
    scores = [F(3), F(1), F(1), F(0)]
    assert acceptance_probabilities(scores, F(1, 2)) == [F(1), F(1, 2), F(1, 2), F(0)]
    assert acceptance_probabilities([F(0)] * 4, F(1, 4)) == [F(1, 4)] * 4
    assert acceptance_probabilities([], F(1, 2)) == []
