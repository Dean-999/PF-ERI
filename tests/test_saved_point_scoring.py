from fractions import Fraction as F

import numpy as np

from pferi.saved_point_scoring import score_point


def _points(nose, throat, withers, tailbase):
    return {
        "nose": nose,
        "throat": throat,
        "withers": withers,
        "tailbase": tailbase,
    }


def test_score_point_uses_source_row_exact_holdout_affine_and_reflection():
    source = _points((2, 2), (2, 8), (F(4), F(4)), (8, 2))
    target = _points((20, 4), (20, 16), (16, 8), (8, 4))
    costs = np.full((64, 64), 10.0, dtype=np.float64)
    costs[18, 21] = 0.0

    result = score_point(costs, source, target, (12, 12), (24, 24), "withers")

    assert result == {
        "reference_cell": 21,
        "source_cell": 18,
        "visual_cell": 21,
        "position_cell": 18,
        "affine_cell": 21,
        "affine_extrapolated": False,
        "visual_tie_count": 1,
    }


def test_score_point_chooses_row_major_visual_tie_and_reports_count():
    points = _points((1, 1), (1, 8), (8, 8), (8, 1))
    costs = np.full((64, 64), 1.0, dtype=np.float64)
    costs[0, 5] = costs[0, 7] = 0.0

    result = score_point(costs, points, points, (10, 10), (10, 10), "nose")

    assert result["source_cell"] == 0
    assert result["reference_cell"] == 0
    assert result["visual_cell"] == 5
    assert result["visual_tie_count"] == 2
    assert result["affine_cell"] == 0


def test_score_point_marks_extrapolation_and_out_of_crop_affine_prediction():
    source = _points((1, 1), (1, 4), (9, 9), (4, 1))
    target = _points((8, 1), (8, 2), (9, 9), (9, 1))
    costs = np.zeros((64, 64), dtype=np.float64)

    result = score_point(costs, source, target, (10, 10), (10, 10), "withers")

    assert result["affine_extrapolated"] is True
    assert result["affine_cell"] is None


def test_score_point_returns_none_when_either_anchor_triangle_is_collinear():
    source = _points((1, 1), (2, 2), (3, 3), (4, 4))
    target = _points((1, 1), (1, 4), (3, 3), (4, 1))
    costs = np.zeros((64, 64), dtype=np.float64)

    assert score_point(costs, source, target, (10, 10), (10, 10), "withers") is None

    source = _points((1, 1), (1, 4), (3, 3), (4, 1))
    target = _points((1, 1), (2, 2), (3, 3), (4, 4))
    assert score_point(costs, source, target, (10, 10), (10, 10), "withers") is None
