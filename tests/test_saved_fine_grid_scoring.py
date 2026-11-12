from fractions import Fraction as F

import numpy as np
import pytest

from pferi.saved_fine_grid_scoring import (
    fine_prediction,
    grid_cell,
    normalize_grid,
    window_soft_argmax,
)


def test_normalize_grid_returns_float64_unit_rows():
    tokens = np.ones((1024, 384), dtype=np.float32)
    tokens[0] = 0
    tokens[0, :2] = (3, 4)

    normalized = normalize_grid(tokens)

    assert normalized.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1)
    np.testing.assert_array_equal(normalized[0, :2], (0.6, 0.8))


@pytest.mark.parametrize(
    ("tokens", "message"),
    [
        (np.ones((1024, 383), dtype=np.float32), "1024x384"),
        (np.ones((1024, 384), dtype=np.float64), "1024x384"),
        (np.full((1024, 384), np.nan, dtype=np.float32), "finite"),
        (np.zeros((1024, 384), dtype=np.float32), "nonzero norm"),
    ],
)
def test_normalize_grid_rejects_invalid_tokens(tokens, message):
    with pytest.raises(ValueError, match=message):
        normalize_grid(tokens)


def test_grid_cell_uses_exact_half_open_native_ratios_for_nonsquare_crop():
    size = (10, 6)
    grid = (4, 3)

    assert grid_cell((F(5, 2), F(2)), size, grid) == 5
    assert grid_cell((F(5, 2) - F(1, 10), F(2)), size, grid) == 4
    assert grid_cell((F(5, 2), F(2) - F(1, 3)), size, grid) == 1
    assert grid_cell((0, 0), size, grid) == 0
    with pytest.raises(ValueError, match="half-open crop"):
        grid_cell((10, 0), size, grid)


def test_fine_prediction_uses_squared_distance_first_tie_and_parent_cell():
    source = np.zeros((1024, 384), dtype=np.float64)
    source[:, 0] = 1
    source[17] = 0
    source[17, 1] = 1
    target = np.zeros((1024, 384), dtype=np.float64)
    target[:, 0] = 1
    target[[173, 174]] = 0
    target[[173, 174], 1] = 1

    assert fine_prediction(source, target, 17) == (173, 11)

    all_candidates = np.ones(1024, dtype=bool)
    assert fine_prediction(source, target, 17, target_candidates=all_candidates) == (173, 11)
    retained_winner = np.zeros(1024, dtype=bool)
    retained_winner[[173, 400]] = True
    assert fine_prediction(source, target, 17, target_candidates=retained_winner) == (173, 11)
    all_candidates[173] = False
    assert fine_prediction(source, target, 17, target_candidates=all_candidates) == (174, 11)
    with pytest.raises(ValueError, match="nonempty"):
        fine_prediction(source, target, 17, target_candidates=np.zeros(1024, dtype=bool))


def test_foreground_cells_include_native_foreground_at_fractional_boundaries():
    from pferi.saved_fine_grid_scoring import foreground_token_candidates

    mask = np.zeros((3, 5), dtype=bool)
    mask[1, 2] = True
    # Both grid boundaries cut through the one foreground pixel.
    np.testing.assert_array_equal(
        foreground_token_candidates(mask, (2, 2)), np.ones(4, dtype=bool),
    )
    mask[:] = False
    mask[0, 0] = True
    np.testing.assert_array_equal(
        foreground_token_candidates(mask, (2, 2)), [True, False, False, False],
    )
    np.testing.assert_array_equal(
        foreground_token_candidates(np.zeros((3, 5), dtype=bool), (2, 2)),
        np.zeros(4, dtype=bool),
    )


def test_window_soft_argmax_radius_zero_returns_first_hard_peak_center():
    result = window_soft_argmax(np.array([[3, 3], [1, 0]]), radius=0, temperature=1)

    assert result == {
        "peak_index": 0,
        "normalized_xy": [0.25, 0.25],
        "window_bounds_xyxy_exclusive": [0, 0, 1, 1],
    }


def test_window_soft_argmax_symmetric_window_has_known_mean():
    similarity = np.array([[0, 1, 0], [1, 2, 1], [0, 1, 0]], dtype=float)

    result = window_soft_argmax(similarity, radius=1, temperature=1)

    assert result["peak_index"] == 4
    assert result["window_bounds_xyxy_exclusive"] == [0, 0, 3, 3]
    np.testing.assert_allclose(result["normalized_xy"], [0.5, 0.5])


def test_window_soft_argmax_clips_radius_at_nonsquare_edge():
    similarity = np.zeros((2, 4), dtype=float)
    similarity[1, 3] = 10

    result = window_soft_argmax(similarity, radius=1, temperature=1)

    assert result["peak_index"] == 7
    assert result["window_bounds_xyxy_exclusive"] == [2, 0, 4, 2]
    np.testing.assert_allclose(result["normalized_xy"], [0.875, 0.75], atol=1e-4)


def test_window_soft_argmax_is_invariant_to_constant_score_shift():
    similarity = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 1.0]])

    result = window_soft_argmax(similarity, radius=1, temperature=0.5)
    shifted = window_soft_argmax(similarity + 1024, radius=1, temperature=0.5)

    assert result["peak_index"] == shifted["peak_index"]
    assert result["window_bounds_xyxy_exclusive"] == shifted["window_bounds_xyxy_exclusive"]
    np.testing.assert_allclose(result["normalized_xy"], shifted["normalized_xy"])


def test_window_soft_argmax_does_not_leak_probability_outside_negative_window():
    similarity = -np.ones((5, 5))
    result = window_soft_argmax(similarity, radius=1, temperature=0.02)

    assert result["peak_index"] == 0
    assert result["window_bounds_xyxy_exclusive"] == [0, 0, 2, 2]
    np.testing.assert_allclose(result["normalized_xy"], [0.2, 0.2])

    zeroed_outside = np.zeros_like(similarity)
    zeroed_outside[:2, :2] = similarity[:2, :2]
    weights = np.exp((zeroed_outside - zeroed_outside.max()) / 0.02)
    leaked_mean_index = (weights.sum(axis=0) @ np.arange(5)) / weights.sum()
    np.testing.assert_allclose(leaked_mean_index, 48 / 21)
    restricted_mean_index = result["normalized_xy"][0] * 5 - 0.5
    assert 0 <= restricted_mean_index <= 1 < leaked_mean_index


@pytest.mark.parametrize(
    "similarity",
    [
        np.empty((0, 1)),
        np.ones(3),
        np.ones((2, 2), dtype=bool),
        np.ones((2, 2), dtype=complex),
        np.array([[1.0, np.inf]]),
        np.array([[1.0, np.nan]]),
    ],
)
def test_window_soft_argmax_rejects_invalid_similarity(similarity):
    with pytest.raises(ValueError):
        window_soft_argmax(similarity, radius=0, temperature=1)


@pytest.mark.parametrize("radius", [-1, 0.5, True, np.bool_(True)])
def test_window_soft_argmax_rejects_invalid_radius(radius):
    with pytest.raises(ValueError, match="radius"):
        window_soft_argmax(np.ones((1, 1)), radius=radius, temperature=1)


@pytest.mark.parametrize("temperature", [0, -1, True, np.nan, np.inf, "1"])
def test_window_soft_argmax_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        window_soft_argmax(np.ones((1, 1)), radius=0, temperature=temperature)


def test_local_average_can_move_a_correct_peak_across_a_parent_cell_boundary():
    similarity = np.full((1, 32), -1.0)
    similarity[0, 3] = 1.0
    similarity[0, 4:6] = 0.99

    result = window_soft_argmax(similarity, radius=2, temperature=0.02)

    assert result["peak_index"] // 4 == 0
    assert int(result["normalized_xy"][0] * 8) == 1

