import copy
import json
import math
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image, ImageFilter


pytest.importorskip("scipy")

from pferi import correspondence


def _solve(costs, support, row_capacity, col_capacity, *, rejection_cost=1.0, ambiguity_budget=0.0):
    return correspondence.partial_transport_evidence(
        costs,
        support,
        row_capacity,
        col_capacity,
        rejection_cost=rejection_cost,
        ambiguity_budget=ambiguity_budget,
    )


def _screened(
    costs,
    support,
    row_capacity,
    col_capacity,
    *,
    rejection_cost=1.0,
    ambiguity_budget=0.0,
    screening_error_budget=0.0,
):
    return correspondence.screened_partial_transport_evidence(
        costs,
        support,
        row_capacity,
        col_capacity,
        rejection_cost=rejection_cost,
        ambiguity_budget=ambiguity_budget,
        screening_error_budget=screening_error_budget,
    )


def _exact_certificate(result, key):
    return Fraction(result["exact_certificate"][key])


def _verify_screened(result, costs, support, row_capacity, col_capacity, *,
                     rejection_cost=1.0, ambiguity_budget=0.0,
                     screening_error_budget=0.0):
    return correspondence.verify_screened_partial_transport_evidence(
        result,
        costs,
        support,
        row_capacity,
        col_capacity,
        rejection_cost=rejection_cost,
        ambiguity_budget=ambiguity_budget,
        screening_error_budget=screening_error_budget,
    )


def _allocation(
    costs,
    row_region_fraction,
    col_region_fraction,
    row_capacity,
    col_capacity,
    *,
    rejection_cost=1.0,
    ambiguity_budget=0.0,
    screening_error_budget=0.0,
):
    return correspondence.screened_region_allocation_evidence(
        costs,
        row_region_fraction,
        col_region_fraction,
        row_capacity,
        col_capacity,
        rejection_cost=rejection_cost,
        ambiguity_budget=ambiguity_budget,
        screening_error_budget=screening_error_budget,
    )


def _verify_allocation(
    result,
    costs,
    row_region_fraction,
    col_region_fraction,
    row_capacity,
    col_capacity,
    *,
    rejection_cost=1.0,
    ambiguity_budget=0.0,
    screening_error_budget=0.0,
):
    return correspondence.verify_screened_region_allocation_evidence(
        result,
        costs,
        row_region_fraction,
        col_region_fraction,
        row_capacity,
        col_capacity,
        rejection_cost=rejection_cost,
        ambiguity_budget=ambiguity_budget,
        screening_error_budget=screening_error_budget,
    )


def _assert_feasible(result, costs, row_capacity, col_capacity, rejection_cost, budget):
    reduced_cost = np.asarray(costs) - 2 * rejection_cost
    optimum_reduced = np.sum(reduced_cost * result["optimal_plan"])
    for plan in (result["optimal_plan"], result["lower_plan"], result["upper_plan"]):
        assert np.all(plan >= -1e-8)
        assert np.all(plan.sum(axis=1) <= np.asarray(row_capacity) + 1e-8)
        assert np.all(plan.sum(axis=0) <= np.asarray(col_capacity) + 1e-8)
    for plan in (result["lower_plan"], result["upper_plan"]):
        assert np.sum(reduced_cost * plan) <= optimum_reduced + budget + 1e-8


def test_single_cell_rejection_and_ambiguity_budget_have_closed_form():
    narrow = _solve([[4.0]], [[1.0]], [1.0], [1.0], rejection_cost=1.0)
    broad = _solve(
        [[4.0]], [[1.0]], [1.0], [1.0], rejection_cost=1.0, ambiguity_budget=1.0
    )

    assert narrow["minimum_cost"] == pytest.approx(2.0)
    assert narrow["optimal_plan"][0, 0] == pytest.approx(0.0)
    assert narrow["lower"] == pytest.approx(0.0)
    assert narrow["upper"] == pytest.approx(0.0)
    assert broad["optimal_plan"][0, 0] == pytest.approx(0.0)
    assert broad["lower"] == pytest.approx(0.0)
    assert broad["upper"] == pytest.approx(0.5)


def test_fractional_product_query_does_not_identify_within_cell_regional_mass():
    coarse = _solve([[0.0]], [[0.25]], [1.0], [1.0])
    split = _solve(np.zeros((2, 2)), [[1.0, 0.0], [0.0, 0.0]],
                   [0.5, 0.5], [0.5, 0.5])

    assert (coarse["lower"], coarse["upper"]) == pytest.approx((0.25, 0.25))
    assert (split["lower"], split["upper"]) == pytest.approx((0.0, 0.5))
    assert split["minimum_cost"] == pytest.approx(coarse["minimum_cost"])
    for plan in (split["lower_plan"], split["upper_plan"]):
        assert plan.sum() == pytest.approx(coarse["optimal_plan"][0, 0])
    assert split["lower"] <= coarse["lower"] <= coarse["upper"] <= split["upper"]


def test_equal_cost_diagonal_and_cross_plans_bound_ambiguous_support():
    result = _solve(np.zeros((2, 2)), np.eye(2), [1.0, 1.0], [1.0, 1.0], rejection_cost=1.0)

    assert result["lower"] == pytest.approx(0.0)
    assert result["upper"] == pytest.approx(2.0)
    _assert_feasible(result, np.zeros((2, 2)), [1.0, 1.0], [1.0, 1.0], 1.0, 0.0)


def test_query_support_distinguishes_harmless_and_query_changing_optimal_ties():
    capacities = [1 / 3] * 3
    support = np.zeros((3, 3))
    support[0, 0] = 1.0
    harmless_costs = np.array([[0.0, 4.0, 4.0], [4.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    query_changing_costs = np.array(
        [[0.0, 0.0, 4.0], [0.0, 0.0, 4.0], [4.0, 4.0, 0.0]]
    )
    diagonal = np.eye(3) / 3
    harmless_swap = np.array([[1 / 3, 0.0, 0.0], [0.0, 0.0, 1 / 3], [0.0, 1 / 3, 0.0]])
    query_changing_swap = np.array(
        [[0.0, 1 / 3, 0.0], [1 / 3, 0.0, 0.0], [0.0, 0.0, 1 / 3]]
    )

    for costs, alternative in (
        (harmless_costs, harmless_swap),
        (query_changing_costs, query_changing_swap),
    ):
        for plan in (diagonal, alternative):
            assert np.sum(costs * plan) == pytest.approx(0.0)
            np.testing.assert_allclose(plan.sum(axis=0), capacities)
            np.testing.assert_allclose(plan.sum(axis=1), capacities)

    mean_harmless = (diagonal + harmless_swap) / 2
    mean_query_changing = (diagonal + query_changing_swap) / 2

    def entropy(plan):
        masses = plan[plan > 0]
        return -np.sum(masses * np.log(masses))

    assert entropy(mean_harmless) == pytest.approx(entropy(mean_query_changing))

    for costs, expected in (
        (harmless_costs, (1 / 3, 1 / 3)),
        (query_changing_costs, (0.0, 1 / 3)),
    ):
        full = _solve(costs, support, capacities, capacities, rejection_cost=1.0)
        screened = _screened(
            costs,
            support,
            capacities,
            capacities,
            rejection_cost=1.0,
            screening_error_budget=0.0,
        )

        assert full["minimum_cost"] == pytest.approx(0.0)
        assert full["maximum_transport_mass"] == pytest.approx(1.0)
        assert (full["lower"], full["upper"]) == pytest.approx(expected)
        _assert_feasible(full, costs, capacities, capacities, 1.0, 0.0)
        assert (screened["lower"], screened["upper"]) == pytest.approx(expected)
        assert screened["lower"] <= full["lower"] + 1e-8
        assert full["upper"] <= screened["upper"] + 1e-8
        assert screened["screening_error_bound"] == 0.0
        assert _verify_screened(
            screened,
            costs,
            support,
            capacities,
            capacities,
            rejection_cost=1.0,
            screening_error_budget=0.0,
        ) is True


@pytest.mark.parametrize(("ambiguity_budget", "expected_lower"), [(1 / 3, 1 / 6), (1 / 6, 1 / 4)])
def test_harmless_optimal_tie_support_boundary(ambiguity_budget, expected_lower):
    costs = [[0.0, 4.0, 4.0], [4.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    support = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    capacities = [1 / 3] * 3
    result = _solve(
        costs,
        support,
        capacities,
        capacities,
        rejection_cost=1.0,
        ambiguity_budget=ambiguity_budget,
    )

    assert result["lower"] == pytest.approx(expected_lower)


def test_unique_optimal_correspondence_collapses_support_interval():
    costs = np.array([[0.0, 10.0], [10.0, 0.0]])
    result = _solve(costs, np.eye(2), [1.0, 1.0], [1.0, 1.0], rejection_cost=10.0)

    assert result["lower"] == pytest.approx(2.0)
    assert result["upper"] == pytest.approx(2.0)
    assert np.allclose(result["optimal_plan"], np.eye(2))


@pytest.mark.parametrize("rejection_cost", [1 / 32, 1 / 16, 1 / 8, 1.0])
def test_scalar_rejection_does_not_repair_wrong_cost_ordering(rejection_cost):
    costs = np.array([[3 / 8, 1 / 8], [1 / 8, 3 / 8]])
    support = np.eye(2)
    capacities = [0.5, 0.5]
    result = _solve(
        costs, support, capacities, capacities,
        rejection_cost=rejection_cost, ambiguity_budget=0.0,
    )

    assert result["minimum_cost"] == pytest.approx(min(2 * rejection_cost, 1 / 8))
    assert result["lower"] == pytest.approx(0.0)
    assert result["upper"] == pytest.approx(0.0)
    assert np.sum(support * result["optimal_plan"]) == pytest.approx(0.0)
    assert np.sum(support * result["lower_plan"]) == pytest.approx(0.0)
    assert np.sum(support * result["upper_plan"]) == pytest.approx(0.0)

    if rejection_cost < 1 / 16:
        assert result["optimal_plan"].sum() == pytest.approx(0.0)
    elif rejection_cost > 1 / 16:
        np.testing.assert_allclose(result["optimal_plan"], [[0.0, 0.5], [0.5, 0.0]])


def test_cost_cloning_refinement_preserves_transport_evidence_bounds():
    costs = np.array([[0.125, 0.875], [0.75, 0.25]])
    support = np.array([[1.0, 0.25], [0.0, 0.75]])
    controls = dict(rejection_cost=0.375, ambiguity_budget=0.125)
    coarse = _solve(costs, support, [0.75, 0.25], [0.5, 0.5], **controls)
    refined = _solve(
        np.repeat(np.repeat(costs, 2, axis=0), 2, axis=1),
        np.repeat(np.repeat(support, 2, axis=0), 2, axis=1),
        [0.25, 0.5, 0.125, 0.125],
        [0.125, 0.375, 0.25, 0.25],
        **controls,
    )

    assert refined["minimum_cost"] == pytest.approx(coarse["minimum_cost"])
    assert refined["lower"] == pytest.approx(coarse["lower"])
    assert refined["upper"] == pytest.approx(coarse["upper"])


def test_nonsquare_unequal_and_zero_capacities_return_feasible_endpoints():
    costs = np.array([[0.0, 3.0, 1.0], [4.0, 0.0, 2.0]])
    support = np.array([[0.1, 0.7, 0.9], [0.2, 0.3, 0.4]])
    rows, columns = [1.0, 0.0], [0.25, 2.0, 0.0]
    result = _solve(costs, support, rows, columns, rejection_cost=5.0, ambiguity_budget=0.5)

    assert result["optimal_plan"].shape == costs.shape
    assert result["maximum_transport_mass"] == pytest.approx(1.0)
    _assert_feasible(result, costs, rows, columns, 5.0, 0.5)
    assert result["lower"] == pytest.approx(np.sum(support * result["lower_plan"]))
    assert result["upper"] == pytest.approx(np.sum(support * result["upper_plan"]))


def test_transpose_swaps_capacity_axes_without_changing_bounds():
    costs = np.array([[0.0, 1.0, 2.0], [1.5, 0.5, 0.25]])
    support = np.array([[0.0, 0.4, 1.0], [0.8, 0.2, 0.6]])
    rows, columns = [0.8, 1.2], [0.5, 0.7, 0.6]
    original = _solve(costs, support, rows, columns, rejection_cost=1.5, ambiguity_budget=0.8)
    transposed = _solve(
        costs.T, support.T, columns, rows, rejection_cost=1.5, ambiguity_budget=0.8
    )

    for key in ("minimum_cost", "lower", "upper", "maximum_transport_mass"):
        assert transposed[key] == pytest.approx(original[key])


def test_larger_ambiguity_budget_nests_support_interval():
    costs = np.array([[0.0, 1.0], [1.0, 0.0]])
    support = np.eye(2)
    exact = _solve(costs, support, [1.0, 1.0], [1.0, 1.0], ambiguity_budget=0.0)
    wider = _solve(costs, support, [1.0, 1.0], [1.0, 1.0], ambiguity_budget=2.0)

    assert wider["lower"] <= exact["lower"] + 1e-8
    assert wider["upper"] >= exact["upper"] - 1e-8


def test_joint_cost_rejection_and_budget_scaling_preserves_support_bounds():
    costs = np.array([[0.0, 1.0], [1.5, 0.25]])
    support = np.array([[0.1, 0.4], [0.9, 0.6]])
    rows, columns = [0.8, 1.2], [0.5, 0.7]
    base = _solve(costs, support, rows, columns, rejection_cost=1.5, ambiguity_budget=0.3)
    scale = 7.0
    scaled = _solve(
        scale * costs,
        support,
        rows,
        columns,
        rejection_cost=scale * 1.5,
        ambiguity_budget=scale * 0.3,
    )

    assert scaled["minimum_cost"] == pytest.approx(scale * base["minimum_cost"])
    for key in ("lower", "upper"):
        assert scaled[key] == pytest.approx(base[key])


def test_region_query_exposes_ambiguity_hidden_by_total_matching_mass():
    costs = np.zeros((2, 2))
    capacities = [0.5, 0.5]
    region_query = np.array([[1.0, 0.0], [0.0, 0.0]])
    total = _solve(costs, np.ones((2, 2)), capacities, capacities)
    region = _solve(costs, region_query, capacities, capacities)

    assert total["lower"] == pytest.approx(1.0)
    assert total["upper"] == pytest.approx(1.0)
    assert region["lower"] == pytest.approx(0.0)
    assert region["upper"] == pytest.approx(0.5)
    _assert_feasible(region, costs, capacities, capacities, 1.0, 0.0)


def test_zero_total_capacity_has_no_transport_and_keeps_rejection_cost():
    result = _solve([[0.0, 1.0]], [[1.0, 0.5]], [0.0], [0.4, 0.6])

    assert result["maximum_transport_mass"] == 0.0
    assert result["minimum_cost"] == pytest.approx(1.0)
    assert result["lower"] == result["upper"] == 0.0
    assert not result["optimal_plan"].any()
    assert not result["lower_plan"].any()
    assert not result["upper_plan"].any()


@pytest.mark.parametrize("budget", [1.0, 3.0])
def test_budget_distorted_at_large_capacity_scale_is_rejected(budget):
    with pytest.raises(ValueError, match="ambiguity_budget cannot be represented"):
        _solve([[0.0]], [[1.0]], [1e16], [1e16], ambiguity_budget=budget)


def test_representable_budget_at_large_capacity_scale_is_preserved():
    result = _solve([[0.0]], [[1.0]], [1e16], [1e16], ambiguity_budget=4.0)

    assert result["upper"] == 1e16
    assert result["lower"] == 1e16 - 2.0
    assert result["upper"] - result["lower"] == 2.0


def test_cost_perturbation_expanded_budget_contains_original_endpoints():
    costs = np.array([[0.0, 0.8], [1.0, 0.1]])
    changed = costs + np.array([[0.1, -0.1], [-0.05, 0.05]])
    support = np.array([[0.2, 1.0], [0.8, 0.4]])
    capacities, budget = [0.5, 0.5], 0.2
    before = _solve(costs, support, capacities, capacities, ambiguity_budget=budget)
    eta = np.max(np.abs(costs - changed))
    after = _solve(changed, support, capacities, capacities,
                   ambiguity_budget=budget + 2 * eta * before["maximum_transport_mass"])

    assert abs(before["minimum_cost"] - after["minimum_cost"]) <= eta + 1e-8
    assert after["lower"] <= before["lower"] + 1e-8
    assert after["upper"] >= before["upper"] - 1e-8


def test_support_score_perturbation_is_bounded_by_maximum_transport_mass():
    costs = np.zeros((2, 2))
    first_support = np.array([[0.1, 0.3], [0.6, 0.8]])
    second_support = first_support + np.array([[0.05, -0.02], [-0.03, 0.04]])
    first = _solve(costs, first_support, [1.0, 1.0], [1.0, 1.0], rejection_cost=1.0)
    second = _solve(costs, second_support, [1.0, 1.0], [1.0, 1.0], rejection_cost=1.0)
    bound = np.max(np.abs(first_support - second_support)) * first["maximum_transport_mass"]

    for key in ("lower", "upper"):
        assert abs(first[key] - second[key]) <= bound + 1e-8


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"costs": np.empty((0, 1))}, ValueError),
        ({"costs": np.zeros(2)}, ValueError),
        ({"costs": [[-1.0]]}, ValueError),
        ({"costs": [[np.inf]]}, ValueError),
        ({"support": [[1.1]]}, ValueError),
        ({"support": [[np.nan]]}, ValueError),
        ({"row_capacity": [1.0, 2.0]}, ValueError),
        ({"col_capacity": [-1.0]}, ValueError),
        ({"rejection_cost": True}, TypeError),
        ({"rejection_cost": 0.0}, ValueError),
        ({"rejection_cost": 1e308}, ValueError),
        ({"ambiguity_budget": False}, TypeError),
        ({"ambiguity_budget": -1.0}, ValueError),
        ({"ambiguity_budget": np.inf}, ValueError),
    ],
)
def test_invalid_inputs_are_rejected(changes, error):
    values = {
        "costs": [[0.0]],
        "support": [[1.0]],
        "row_capacity": [1.0],
        "col_capacity": [1.0],
        "rejection_cost": 1.0,
        "ambiguity_budget": 0.0,
    }
    with pytest.raises(error):
        correspondence.partial_transport_evidence(**(values | changes))


def test_solver_failure_is_reported_with_stage_context(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("forced solver failure")

    monkeypatch.setattr(correspondence, "linprog", fail)
    with pytest.raises(
        RuntimeError, match="minimum-cost LP solver raised ValueError: forced solver failure"
    ):
        _solve([[0.0]], [[1.0]], [1.0], [1.0])


def test_unsuccessful_solver_result_is_reported_with_status(monkeypatch):
    class FailedResult:
        success = False
        status = 2
        message = "forced infeasible result"

    monkeypatch.setattr(correspondence, "linprog", lambda *args, **kwargs: FailedResult())
    with pytest.raises(RuntimeError, match=r"minimum-cost LP solver failed \(status 2\)"):
        _solve([[0.0]], [[1.0]], [1.0], [1.0])


def test_screening_at_zero_budget_keeps_unique_cheap_diagonal_and_reduces_lp_variables(
    monkeypatch,
):
    variable_counts = []
    original = correspondence.linprog

    def record_variables(objective, *args, **kwargs):
        variable_counts.append(np.size(objective))
        return original(objective, *args, **kwargs)

    monkeypatch.setattr(correspondence, "linprog", record_variables)
    result = _screened(
        [[0.0, 10.0], [10.0, 0.0]],
        [[1.0, 0.0], [0.0, 1.0]],
        [1.0, 1.0],
        [1.0, 1.0],
        rejection_cost=1.0,
    )

    assert result["retained_mask"].tolist() == [[True, False], [False, True]]
    assert result["retained_edges"] == 2
    assert result["total_edges"] == 4
    assert variable_counts == [2, 2, 2]
    assert result["lp_calls"] == 3
    assert result["lower"] == result["upper"] == 2.0
    assert _exact_certificate(result, "lower") == 2
    assert _exact_certificate(result, "upper") == 2


def test_positive_budget_screening_encloses_full_interval_and_respects_error_budget():
    args = ([[0.0, 3.0]], [[0.0, 1.0]], [1.0], [1.0, 1.0])
    full = _solve(*args, rejection_cost=1.0, ambiguity_budget=0.5)
    screened = _screened(
        *args,
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.5,
    )

    assert screened["retained_mask"].tolist() == [[True, False]]
    assert screened["lower"] <= full["lower"] <= full["upper"] <= screened["upper"]
    assert screened["screening_error_bound"] == screened["screening_error_budget"]
    assert _exact_certificate(screened, "screening_error_bound") == Fraction(1, 2)
    assert _verify_screened(
        screened,
        *args,
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.5,
    ) is True


def test_negative_reduced_cost_counterexample_is_not_screened():
    result = _screened(
        [[0.0, 1.0], [1.0, 0.0]],
        [[1.0, 0.0], [0.0, 1.0]],
        [0.5, 0.5],
        [0.5, 0.5],
        rejection_cost=1.0,
        ambiguity_budget=0.2,
        screening_error_budget=1.0,
    )

    assert result["retained_edges"] == result["total_edges"] == 4
    assert result["retained_mask"].all()


def test_zero_reduced_cost_ties_and_positive_budget_with_zero_error_budget_are_kept():
    zero_tie = _screened(
        [[2.0]], [[1.0]], [1.0], [1.0], rejection_cost=1.0, screening_error_budget=1.0
    )
    positive_cost = _screened(
        [[3.0]],
        [[1.0]],
        [1.0],
        [1.0],
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.0,
    )

    assert zero_tie["retained_mask"].item()
    assert zero_tie["upper"] == 1.0
    assert positive_cost["retained_mask"].item()


def test_all_dropped_graph_returns_analytic_enclosure_without_solver_calls(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("empty retained graph must not call the LP solver")

    monkeypatch.setattr(correspondence, "linprog", fail)
    result = _screened(
        [[3.0, 4.0], [2.0, 3.0]],
        [[1.0, 0.5], [0.3, 0.8]],
        [1.0, 0.0],
        [2.0, 0.0],
        rejection_cost=1.0,
    )

    assert result["retained_edges"] == 0
    assert result["lp_calls"] == 0
    assert result["lower"] == result["upper"] == 0.0
    assert result["cost_lower_bound"] == result["cost_upper_bound"] == 3.0


def test_all_positive_edges_dropped_with_unequal_capacities_have_zero_support():
    result = _screened(
        [[3.0, 4.0], [5.0, 6.0]],
        [[1.0, 0.5], [0.3, 0.8]],
        [0.25, 1.5],
        [2.0, 0.5],
        rejection_cost=1.0,
    )

    assert result["retained_edges"] == 0
    assert result["upper"] == 0.0
    assert result["cost_optimality_gap"] == 0.0


def test_positive_budget_can_drop_every_edge_with_analytic_screening_error(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("empty retained graph must not call the LP solver")

    monkeypatch.setattr(correspondence, "linprog", fail)
    result = _screened(
        [[3.0]],
        [[1.0]],
        [1.0],
        [1.0],
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.5,
    )

    assert result["retained_edges"] == 0
    assert result["lp_calls"] == 0
    assert result["lower"] == 0.0
    assert result["upper"] == result["screening_error_bound"] == 0.5


@pytest.mark.parametrize(
    ("budget", "error"),
    [(False, TypeError), (np.bool_(True), TypeError), (-1.0, ValueError), (np.inf, ValueError)],
)
def test_screening_error_budget_is_validated(budget, error):
    with pytest.raises(error, match="screening_error_budget"):
        _screened([[0.0]], [[1.0]], [1.0], [1.0], screening_error_budget=budget)


def test_exact_certificate_brackets_known_single_cell_support_interval():
    result = _screened(
        [[0.0]], [[0.5]], [1.0], [1.0], rejection_cost=1.0, ambiguity_budget=0.5
    )
    exact_lower, exact_upper = Fraction(3, 8), Fraction(1, 2)

    assert _exact_certificate(result, "lower") <= exact_lower
    assert _exact_certificate(result, "upper") >= exact_upper
    assert Fraction.from_float(result["lower"]) <= exact_lower
    assert Fraction.from_float(result["upper"]) >= exact_upper
    assert _exact_certificate(result, "cost_lower_bound") <= 0
    assert _exact_certificate(result, "cost_upper_bound") >= 0
    assert _verify_screened(
        result,
        [[0.0]],
        [[0.5]],
        [1.0],
        [1.0],
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.0,
    ) is True


@pytest.mark.parametrize("budget", [1.0, 3.0])
def test_large_capacity_budget_cancellation_is_outward_certified_not_collapsed(budget):
    result = _screened(
        [[0.0]],
        [[1.0]],
        [1e16],
        [1e16],
        rejection_cost=1.0,
        ambiguity_budget=budget,
    )
    exact_lower = Fraction.from_float(1e16) - Fraction.from_float(budget) / 2
    exact_upper = Fraction.from_float(1e16)

    assert Fraction.from_float(result["lower"]) <= exact_lower
    assert Fraction.from_float(result["upper"]) >= exact_upper
    assert result["lower"] < result["upper"]
    assert _exact_certificate(result, "lower") <= exact_lower
    assert _exact_certificate(result, "upper") >= exact_upper


def test_screened_solver_failure_propagates(monkeypatch):
    calls = 0

    def fail_on_endpoint(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("forced endpoint failure")
        return original(*args, **kwargs)

    original = correspondence.linprog
    monkeypatch.setattr(correspondence, "linprog", fail_on_endpoint)
    with pytest.raises(
        RuntimeError,
        match="minimum-support LP solver raised ValueError: forced endpoint failure",
    ):
        _screened([[0.0]], [[1.0]], [1.0], [1.0])


def test_wrong_sign_solver_multipliers_remain_certified_by_box_correction(monkeypatch):
    original = correspondence.linprog

    def wrong_sign_marginals(*args, **kwargs):
        result = original(*args, **kwargs)
        result.ineqlin.marginals = np.ones_like(result.ineqlin.marginals)
        return result

    monkeypatch.setattr(correspondence, "linprog", wrong_sign_marginals)
    result = _screened([[0.0]], [[1.0]], [1.0], [1.0])

    assert _exact_certificate(result, "lower") <= 1
    assert _exact_certificate(result, "upper") >= 1
    assert result["lower"] <= 1.0 <= result["upper"]
    assert _exact_certificate(result, "upper") == 1


def test_cost_candidate_is_positive_part_and_globally_scaled_before_budgeting(monkeypatch):
    original = correspondence.linprog
    calls = 0

    def replace_candidate(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            result.x = np.array([1.0, -0.1])
        return result

    monkeypatch.setattr(correspondence, "linprog", replace_candidate)
    result = _screened(
        [[0.0], [0.0]],
        [[1.0], [1.0]],
        [0.5, 0.5],
        [1.0],
        rejection_cost=1.0,
    )

    assert result["lower"] <= 1.0 <= result["upper"]
    assert _exact_certificate(result, "lower") <= 1
    assert _exact_certificate(result, "upper") >= 1
    assert _exact_certificate(result, "cost_upper_bound") == 1
    assert _exact_certificate(result, "cost_optimality_gap") == 1


@pytest.mark.parametrize("bad_marginals", ["nonfinite", "shape", "missing"])
def test_invalid_solver_multipliers_are_reported_without_fallback(monkeypatch, bad_marginals):
    original = correspondence.linprog

    def invalid_marginals(*args, **kwargs):
        result = original(*args, **kwargs)
        if bad_marginals == "nonfinite":
            result.ineqlin.marginals = np.full_like(result.ineqlin.marginals, np.nan)
        elif bad_marginals == "shape":
            result.ineqlin.marginals = np.array([], dtype=np.float64)
        else:
            del result.ineqlin.marginals
        return result

    monkeypatch.setattr(correspondence, "linprog", invalid_marginals)
    with pytest.raises(RuntimeError, match="minimum-cost LP solver returned"):
        _screened([[0.0]], [[1.0]], [1.0], [1.0])


@pytest.mark.parametrize("shape", [(2, 3), (16, 16)])
def test_fixed_general_matrix_samples_stay_within_synthetic_size_limit(shape):
    size = shape[0] * shape[1]
    costs = (np.arange(size, dtype=np.float64).reshape(shape) % 7) / 2
    support = (np.arange(size, dtype=np.float64).reshape(shape) % 5) / 4
    row_capacity = np.linspace(0.25, 1.0, shape[0])
    col_capacity = np.linspace(0.5, 1.0, shape[1])
    result = _screened(
        costs,
        support,
        row_capacity,
        col_capacity,
        rejection_cost=1.0,
        ambiguity_budget=0.25,
        screening_error_budget=0.5,
    )
    full = _solve(
        costs,
        support,
        row_capacity,
        col_capacity,
        rejection_cost=1.0,
        ambiguity_budget=0.25,
    )

    assert max(shape) <= 16
    assert result["retained_mask"].shape == shape
    assert result["lower"] <= full["lower"] + 1e-8
    assert full["upper"] <= result["upper"] + 1e-8
    assert result["lower"] <= result["upper"]
    assert result["screening_error_bound"] <= 0.5


def test_screened_witness_verifies_for_retained_graph_and_json_roundtrip():
    args = ([[0.0, 3.0]], [[0.0, 1.0]], [1.0], [1.0, 1.0])
    result = _screened(
        *args, rejection_cost=1.0, ambiguity_budget=0.5, screening_error_budget=0.5
    )

    assert result["witness"]["schema_version"] == "pferi.screened_transport_witness.1"
    assert _verify_screened(
        result,
        *args,
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.5,
    ) is True

    round_tripped = json.loads(
        json.dumps(result | {"retained_mask": result["retained_mask"].tolist()})
    )
    assert _verify_screened(
        round_tripped,
        *args,
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.5,
    ) is True


def test_empty_retained_graph_exports_empty_witness_vectors_and_verifies():
    args = ([[3.0, 4.0]], [[1.0, 0.5]], [1.0], [1.0, 1.0])
    result = _screened(*args, rejection_cost=1.0)

    assert result["retained_edges"] == 0
    assert all(
        not result["witness"][key]
        for key in (
            "primal_plan",
            "cost_multipliers",
            "lower_multipliers",
            "upper_multipliers",
        )
    )
    assert _verify_screened(result, *args, rejection_cost=1.0) is True


def test_verifier_does_not_call_any_lp_solver(monkeypatch):
    args = ([[0.0, 3.0]], [[0.0, 1.0]], [1.0], [1.0, 1.0])
    result = _screened(
        *args, rejection_cost=1.0, ambiguity_budget=0.5, screening_error_budget=0.5
    )

    def fail(*args, **kwargs):
        raise AssertionError("verifier must not solve an LP")

    monkeypatch.setattr(correspondence, "linprog", fail)
    monkeypatch.setattr(correspondence, "_solve", fail)
    assert _verify_screened(
        result,
        *args,
        rejection_cost=1.0,
        ambiguity_budget=0.5,
        screening_error_budget=0.5,
    ) is True


def test_valid_weak_multipliers_are_accepted_with_a_looser_outer_interval():
    args = ([[0.0]], [[1.0]], [1.0], [1.0])
    result = _screened(*args, rejection_cost=1.0)
    result["witness"] = {
        "schema_version": "pferi.screened_transport_witness.1",
        "primal_plan": ["1/1"],
        "cost_multipliers": ["0/1", "0/1"],
        "lower_multipliers": ["0/1", "0/1", "0/1"],
        "upper_multipliers": ["0/1", "0/1", "0/1"],
    }
    result["exact_certificate"] = {
        "lower": "0/1",
        "upper": "1/1",
        "screening_error_bound": "0/1",
        "cost_lower_bound": "0/1",
        "cost_upper_bound": "0/1",
        "cost_optimality_gap": "0/1",
    }
    result.update(
        lower=0.0,
        upper=1.0,
        screening_error_bound=0.0,
        cost_lower_bound=0.0,
        cost_upper_bound=0.0,
        cost_optimality_gap=0.0,
    )

    exact = _solve(*args, rejection_cost=1.0)
    assert result["lower"] < exact["lower"] == exact["upper"] == result["upper"]
    assert _verify_screened(result, *args, rejection_cost=1.0) is True


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("exact_bound", ValueError),
        ("float_bound", ValueError),
        ("negative_plan", ValueError),
        ("over_capacity_plan", ValueError),
        ("negative_multiplier", ValueError),
        ("schema", ValueError),
        ("vector_length", ValueError),
        ("bad_fraction", ValueError),
        ("zero_denominator", ValueError),
        ("nonfinite_fraction", ValueError),
        ("mask", ValueError),
        ("control", ValueError),
    ],
)
def test_verifier_rejects_tampered_witness_and_claims(tamper, error):
    args = ([[0.0, 3.0]], [[0.0, 1.0]], [1.0], [1.0, 1.0])
    controls = dict(
        rejection_cost=1.0, ambiguity_budget=0.5, screening_error_budget=0.5
    )
    result = copy.deepcopy(_screened(*args, **controls))
    if tamper == "exact_bound":
        result["exact_certificate"]["lower"] = "99/1"
    elif tamper == "float_bound":
        result["lower"] += 0.1
    elif tamper == "negative_plan":
        result["witness"]["primal_plan"][0] = "-1/1"
    elif tamper == "over_capacity_plan":
        result["witness"]["primal_plan"][0] = "2/1"
    elif tamper == "negative_multiplier":
        result["witness"]["cost_multipliers"][0] = "-1/1"
    elif tamper == "schema":
        result["witness"]["schema_version"] = "pferi.screened_transport_witness.2"
    elif tamper == "vector_length":
        result["witness"]["lower_multipliers"].pop()
    elif tamper == "bad_fraction":
        result["witness"]["primal_plan"][0] = "1"
    elif tamper == "zero_denominator":
        result["witness"]["primal_plan"][0] = "1/0"
    elif tamper == "nonfinite_fraction":
        result["witness"]["primal_plan"][0] = "nan/1"
    elif tamper == "mask":
        result["retained_mask"][0, 0] = False
    else:
        result["screening_error_budget"] = 0.0

    with pytest.raises(error):
        _verify_screened(result, *args, **controls)


def test_zero_screening_error_keeps_positive_delta_and_encloses_full_reference():
    args = ([[0.0, 3.0]], [[0.0, 1.0]], [1.0], [1.0, 1.0])
    controls = dict(rejection_cost=1.0, ambiguity_budget=0.5)
    full = _solve(*args, **controls)
    screened = _screened(*args, **controls, screening_error_budget=0.0)

    assert screened["retained_edges"] == screened["total_edges"]
    assert screened["screening_error_bound"] == 0.0
    assert screened["lower"] <= full["lower"] + 1e-8
    assert full["upper"] <= screened["upper"] + 1e-8
    assert _verify_screened(
        screened, *args, **controls, screening_error_budget=0.0
    ) is True


def test_dinov2_patch_costs_uses_native_cells_and_continuous_footprint_areas():
    from fractions import Fraction

    crops = [Image.new("RGB", (7, 5)), Image.new("RGB", (5, 7))]
    features = np.ones((2, 1024, 384), dtype=np.float32)
    result = correspondence.dinov2_patch_costs(crops, features)

    grid = result["native_grids"][0]
    expected_bounds = np.array([
        [0, 0, 1, 1], [1, 0, 3, 1], [3, 0, 5, 1], [5, 0, 7, 1],
        [0, 1, 1, 2], [1, 1, 3, 2], [3, 1, 5, 2], [5, 1, 7, 2],
        [0, 2, 1, 3], [1, 2, 3, 3], [3, 2, 5, 3], [5, 2, 7, 3],
        [0, 3, 1, 5], [1, 3, 3, 5], [3, 3, 5, 5], [5, 3, 7, 5],
    ])
    np.testing.assert_array_equal(grid["cell_bounds_xyxy_exclusive"], expected_bounds)
    np.testing.assert_allclose(
        result["row_capacity"],
        np.array([1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 4, 4, 4]) / 35,
    )
    assert result["method_version"] == "pferi.dinov2_patch_costs.1"
    assert result["pooling"] == "native_footprint_area_weighted_mean_then_l2"
    assert result["costs"].dtype == result["descriptors"].dtype == np.float64
    assert result["pooling_weights"].dtype == np.float64
    assert result["costs"].shape == (16, 16)
    assert result["descriptors"].shape == (2, 16, 384)
    assert result["pooling_weights"].shape == (2, 16, 1024)
    np.testing.assert_allclose(result["pooling_weights"].sum(axis=2), 1.0, atol=1e-15)
    for capacity, cell_weights in zip(
        (result["row_capacity"], result["col_capacity"]), result["pooling_weights"],
    ):
        np.testing.assert_allclose(capacity @ cell_weights, np.full(1024, 1 / 1024), atol=1e-17)

    weights = result["pooling_weights"][0]
    assert weights[0, 0] == float(Fraction(35, 1024))
    assert weights[0, 4] == float(Fraction(20, 1024))
    assert weights[0, 6 * 32 + 4] == float(Fraction(8, 1024))
    assert weights[1, 4] == float(Fraction(15, 2048))
    assert weights[1, 6 * 32 + 13] == float(Fraction(10, 2048))
    np.testing.assert_allclose(
        result["descriptors"], np.ones((2, 16, 384)) / np.sqrt(384)
    )
    np.testing.assert_array_equal(result["costs"], np.zeros((16, 16)))


def test_dinov2_patch_costs_uses_raw_descriptors_and_squared_euclidean_cost():
    crops = [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))]
    features = np.zeros((2, 1024, 384), dtype=np.float32)
    features[0, :, 0] = 1
    features[1, :, 1] = 1

    result = correspondence.dinov2_patch_costs(crops, features)

    np.testing.assert_array_equal(result["descriptors"][0, :, 0], np.ones(16))
    np.testing.assert_array_equal(result["descriptors"][1, :, 1], np.ones(16))
    np.testing.assert_array_equal(result["costs"], np.full((16, 16), 2.0))
    np.testing.assert_array_equal(result["col_capacity"], result["row_capacity"])


def test_dinov2_parent_pooling_hides_within_cell_prototype_swaps():
    token_rows, token_columns = np.indices((32, 32))
    parent = (token_rows // 8) * 4 + token_columns // 8
    half = (token_columns % 8) // 4
    token_ids = np.arange(1024)
    prototype = (2 * parent + half).ravel()
    swapped_prototype = (2 * parent + 1 - half).ravel()
    image_a = np.zeros((1024, 384), dtype=np.float32)
    image_b_swapped = np.zeros_like(image_a)
    image_a[token_ids, prototype] = 1
    image_b_swapped[token_ids, swapped_prototype] = 1
    image_b_same = image_a.copy()
    crops = [Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))]
    same = correspondence.dinov2_patch_costs(crops, np.stack((image_a, image_b_same)))
    swapped = correspondence.dinov2_patch_costs(crops, np.stack((image_a, image_b_swapped)))

    expected_costs = np.full((16, 16), 2.0)
    np.fill_diagonal(expected_costs, 0.0)
    np.testing.assert_allclose(same["descriptors"], swapped["descriptors"])
    np.testing.assert_allclose(same["costs"], expected_costs)
    np.testing.assert_allclose(swapped["costs"], expected_costs)
    np.testing.assert_allclose(np.sum((image_a - image_b_same) ** 2, axis=1), 0.0)
    np.testing.assert_allclose(np.sum((image_a - image_b_swapped) ** 2, axis=1), 2.0)


def test_dinov2_patch_costs_transpose_when_inputs_are_swapped():
    rng = np.random.default_rng(82)
    crops = [Image.new("RGB", (7, 5)), Image.new("RGB", (5, 7))]
    features = rng.normal(size=(2, 1024, 384)).astype(np.float32)
    forward = correspondence.dinov2_patch_costs(crops, features)
    reverse = correspondence.dinov2_patch_costs(crops[::-1], features[::-1])

    np.testing.assert_allclose(reverse["costs"], forward["costs"].T)
    np.testing.assert_array_equal(reverse["row_capacity"], forward["col_capacity"])
    np.testing.assert_array_equal(reverse["col_capacity"], forward["row_capacity"])
    np.testing.assert_array_equal(
        reverse["descriptors"], forward["descriptors"][::-1]
    )


def test_dinov2_patch_costs_rejects_nonzero_tokens_that_pool_to_zero():
    crops = [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))]
    features = np.zeros((2, 1024, 384), dtype=np.float32)
    features[0, :, 1] = 1
    for row in range(8):
        for column in range(8):
            features[0, row * 32 + column, 1] = 0
            features[0, row * 32 + column, 0] = 1 if column < 4 else -1
    features[1, :, 0] = 1

    assert np.all(np.linalg.norm(features, axis=2) > 0)
    with pytest.raises(ValueError, match="nonzero norm"):
        correspondence.dinov2_patch_costs(crops, features)


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (np.zeros((2, 1024, 383), dtype=np.float32), "exactly"),
        (np.zeros((2, 1024, 384), dtype=np.float64), "exactly"),
        (np.full((2, 1024, 384), np.nan, dtype=np.float32), "finite"),
    ],
)
def test_dinov2_patch_costs_rejects_invalid_patch_features(features, message):
    crops = [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))]
    with pytest.raises(ValueError, match=message):
        correspondence.dinov2_patch_costs(crops, features)


@pytest.mark.parametrize(
    "crops",
    [
        [None, None],
        [Image.new("L", (4, 4))] * 2,
        [Image.new("RGB", (3, 4)), Image.new("RGB", (4, 4))],
        [Image.new("RGB", (4, 4))],
    ],
)
def test_dinov2_patch_costs_rejects_bad_crops(crops):
    features = np.ones((2, 1024, 384), dtype=np.float32)
    with pytest.raises(ValueError, match="crops"):
        correspondence.dinov2_patch_costs(crops, features)


def test_dinov2_patch_costs_has_no_roi_input_and_does_not_run_an_lp(monkeypatch):
    import inspect

    crops = [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))]
    features = np.ones((2, 1024, 384), dtype=np.float32)

    def unexpected_lp(*args, **kwargs):
        raise AssertionError("patch costs must not invoke an LP")

    monkeypatch.setattr(correspondence, "linprog", unexpected_lp)
    result = correspondence.dinov2_patch_costs(crops, features)

    assert tuple(inspect.signature(correspondence.dinov2_patch_costs).parameters) == (
        "crops", "patch_features"
    )
    with pytest.raises(TypeError):
        correspondence.dinov2_patch_costs(crops, features, roi=[0, 0, 1, 1])
    np.testing.assert_array_equal(result["costs"], np.zeros((16, 16)))


def test_dinov2_block_query_inputs_pools_processor_grid_and_orders_queries():
    features = np.zeros((2, 1024, 384), dtype=np.float32)
    token_rows, token_columns = np.indices((32, 32))
    features[:, :, 0] = (token_rows + 1).ravel()
    features[:, :, 1] = (token_columns + 1).ravel()
    features[:, :, 2] = 1
    block_tokens = [row * 32 + column for row in range(4) for column in range(4)]
    features[0, block_tokens, 2] = 0
    features[0, :4, 2] = [1e8, 1, -1e8, 1]
    features[1] = features[0]

    result = correspondence.dinov2_block_query_inputs(features)

    expected_means = np.zeros((64, 384), dtype=np.float64)
    expected_means[:, 2] = 1
    for row in range(8):
        for column in range(8):
            index = row * 8 + column
            expected_means[index, :2] = [4 * row + 2.5, 4 * column + 2.5]
    expected_means[0, 2] = 1 / 8
    expected_descriptors = expected_means / np.linalg.norm(
        expected_means, axis=1, keepdims=True
    )
    np.testing.assert_allclose(result["descriptors"][0], expected_descriptors)
    np.testing.assert_array_equal(result["descriptors"][1], result["descriptors"][0])
    assert result["method_version"] == "pferi.dinov2_block_query_inputs.1"
    assert result["descriptors"].shape == (2, 64, 384)
    assert result["descriptors"].dtype == result["costs"].dtype == np.float64
    np.testing.assert_array_equal(np.diag(result["costs"]), np.zeros(64))
    np.testing.assert_array_equal(result["costs"], result["costs"].T)
    np.testing.assert_array_equal(result["row_capacity"], np.full(64, 1 / 64))
    np.testing.assert_array_equal(result["col_capacity"], result["row_capacity"])

    expected_bounds = np.array(
        [
            [column / 8, row / 8, (column + 1) / 8, (row + 1) / 8]
            for row in range(8)
            for column in range(8)
        ]
    )
    np.testing.assert_array_equal(result["grid_bounds_normalized"], expected_bounds)
    assert result["grid_bounds_normalized"].shape == (64, 4)
    assert len(result["queries"]) == 17

    quadrant_ids = ((np.indices((8, 8))[0] >= 4) * 2 + (np.indices((8, 8))[1] >= 4)).ravel()
    for index, query in enumerate(result["queries"][:16]):
        source, target = divmod(index, 4)
        assert query["name"] == f"regional_{source}_{target}"
        assert query["kind"] == "REGIONAL"
        assert query["source_quadrant"] == source
        assert query["target_quadrant"] == target
        assert query["threshold"] == 1 / 8
        assert query["normalizer"] == 1 / 4
        assert query["support"].shape == (64, 64)
        assert query["support"].dtype == np.float64
        expected_support = np.outer(quadrant_ids == source, quadrant_ids == target)
        np.testing.assert_array_equal(query["support"], expected_support)
        assert query["support"].sum() == 256
        assert query["support"].sum(axis=1).max() == 16
        assert query["support"].sum(axis=0).max() == 16
        assert query["support"].sum(axis=1).max() / 64 == 1 / 4
    global_query = result["queries"][-1]
    assert global_query["name"] == "global_mass"
    assert global_query["kind"] == "GLOBAL_MASS"
    assert global_query["source_quadrant"] is global_query["target_quadrant"] is None
    assert global_query["threshold"] == 0.5
    assert global_query["normalizer"] == 1.0
    np.testing.assert_array_equal(global_query["support"], np.ones((64, 64)))


def test_dinov2_block_query_inputs_costs_transpose_with_raw_grid_order():
    features = np.random.default_rng(83).normal(size=(2, 1024, 384)).astype(np.float32)
    forward = correspondence.dinov2_block_query_inputs(features)
    reverse = correspondence.dinov2_block_query_inputs(features[::-1])

    np.testing.assert_array_equal(reverse["costs"], forward["costs"].T)
    np.testing.assert_array_equal(reverse["descriptors"], forward["descriptors"][::-1])


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (np.zeros((2, 1024, 383), dtype=np.float32), "exactly"),
        (np.zeros((2, 1024, 384), dtype=np.float64), "exactly"),
        (np.full((2, 1024, 384), np.nan, dtype=np.float32), "finite"),
        (np.full((2, 1024, 384), np.inf, dtype=np.float32), "finite"),
        (np.zeros((2, 1024, 384), dtype=np.float32), "nonzero norm"),
    ],
)
def test_dinov2_block_query_inputs_rejects_invalid_features(features, message):
    with pytest.raises(ValueError, match=message):
        correspondence.dinov2_block_query_inputs(features)


def test_dinov2_block_quadrant_query_max_support_and_tau_are_exact_fractions():
    features = np.ones((2, 1024, 384), dtype=np.float32)
    inputs = correspondence.dinov2_block_query_inputs(features)
    query = inputs["queries"][0]
    result = correspondence.partial_transport_query_gaps(
        inputs["costs"], query["support"], inputs["row_capacity"],
        inputs["col_capacity"], rejection_cost=1.0, threshold=query["threshold"],
    )

    assert result["maximum_query_support"]["lower_exact"] == "1/4"
    assert result["maximum_query_support"]["upper_exact"] == "1/4"
    assert result["threshold_exact"] == "1/8"
    assert result["down"]["status"] == result["up"]["status"] == "FINITE"
    assert correspondence.verify_partial_transport_query_gaps(
        result, inputs["costs"], query["support"], inputs["row_capacity"],
        inputs["col_capacity"], rejection_cost=1.0, threshold=query["threshold"],
    ) is True


def test_region_allocation_resolves_the_one_cell_mixing_counterexample():
    costs, rows, columns = [[0.0]], [1.0], [1.0]
    coarse = _solve(costs, [[0.25]], rows, columns, rejection_cost=1.0)
    allocation = _allocation(costs, [0.5], [0.5], rows, columns)

    assert (coarse["lower"], coarse["upper"]) == pytest.approx((0.25, 0.25))
    assert (allocation["lower"], allocation["upper"]) == pytest.approx((0.0, 0.5))
    assert allocation["cost_lower_bound"] == allocation["cost_upper_bound"] == 0.0


def test_binary_region_allocation_agrees_with_the_product_query():
    costs = np.array([[0.0, 0.5], [0.25, 0.0]])
    rows, columns = [0.5, 1.0], [0.75, 0.5]
    row_fraction, col_fraction = [1.0, 0.0], [0.0, 1.0]
    support = np.outer(row_fraction, col_fraction)
    controls = dict(
        rejection_cost=1.0,
        ambiguity_budget=0.25,
        screening_error_budget=0.0,
    )
    product = _screened(costs, support, rows, columns, **controls)
    allocation = _allocation(
        costs, row_fraction, col_fraction, rows, columns, **controls
    )

    assert (allocation["lower"], allocation["upper"]) == pytest.approx(
        (product["lower"], product["upper"])
    )


def test_region_allocation_handles_zero_and_full_regions():
    zero = _allocation([[0.0]], [0.0], [1.0], [0.75], [0.5])
    full = _allocation([[0.0]], [1.0], [1.0], [0.75], [0.5])

    assert (zero["lower"], zero["upper"]) == (0.0, 0.0)
    assert (full["lower"], full["upper"]) == pytest.approx((0.5, 0.5))


def test_region_allocation_bounds_partial_match_with_unequal_totals():
    costs = [[0.0]]
    rows, columns = [1.0], [0.5]
    allocation = _allocation(costs, [0.5], [0.5], rows, columns)
    product = _solve(costs, [[0.25]], rows, columns)

    assert (allocation["lower"], allocation["upper"]) == pytest.approx((0.0, 0.25))
    assert (product["lower"], product["upper"]) == pytest.approx((0.125, 0.125))
    assert (
        allocation["lower"]
        <= product["lower"]
        <= product["upper"]
        <= allocation["upper"]
    )


def test_region_allocation_respects_rejection_driven_partial_mass_budget():
    costs, rows, columns = [[4.0]], [1.0], [1.0]
    controls = dict(rejection_cost=1.0, ambiguity_budget=1.0)
    allocation = _allocation(costs, [0.5], [0.5], rows, columns, **controls)
    product = _solve(costs, [[0.25]], rows, columns, **controls)

    assert allocation["cost_lower_bound"] == pytest.approx(2.0)
    assert (allocation["lower"], allocation["upper"]) == pytest.approx((0.0, 0.5))
    assert (product["lower"], product["upper"]) == pytest.approx((0.0, 0.125))
    assert (
        allocation["lower"]
        <= product["lower"]
        <= product["upper"]
        <= allocation["upper"]
    )


def test_two_cell_allocation_projects_feasibly_and_encloses_product_query():
    costs = np.array([[0.0, 0.5], [0.25, 0.0]])
    rows, columns = [0.75, 0.5], [0.5, 0.75]
    row_fraction, col_fraction = [0.25, 0.75], [0.5, 0.25]
    controls = dict(
        rejection_cost=1.0, ambiguity_budget=0.25, screening_error_budget=0.0
    )
    allocation = _allocation(
        costs, row_fraction, col_fraction, rows, columns, **controls
    )
    assert allocation["retained_mask"].shape == (4, 4)
    assert allocation["total_edges"] == 16
    problem = correspondence._screened_region_allocation_problem_data(
        costs,
        row_fraction,
        col_fraction,
        rows,
        columns,
        controls["rejection_cost"],
        controls["ambiguity_budget"],
        controls["screening_error_budget"],
    )
    child_plan = [Fraction(0)] * problem["costs"].size
    for edge, mass in zip(
        problem["retained"], allocation["witness"]["primal_plan"]
    ):
        child_plan[int(edge)] = Fraction(mass)
    child_plan = np.asarray(child_plan, dtype=object).reshape(problem["costs"].shape)
    projected = [
        [
            sum(child_plan[2 * i + u, 2 * j + v] for u in range(2) for v in range(2))
            for j in range(len(columns))
        ]
        for i in range(len(rows))
    ]

    assert all(
        sum(projected[i]) <= Fraction.from_float(row_capacity)
        for i, row_capacity in enumerate(rows)
    )
    assert all(
        sum(projected[i][j] for i in range(len(rows)))
        <= Fraction.from_float(col_capacity)
        for j, col_capacity in enumerate(columns)
    )
    rejection = Fraction.from_float(controls["rejection_cost"])
    coarse_reduced = [
        Fraction.from_float(float(cost)) - 2 * rejection for cost in costs.ravel()
    ]
    child_reduced = [
        Fraction.from_float(float(cost)) - 2 * rejection
        for cost in problem["costs"].ravel()
    ]
    coarse_objective = sum(
        coarse_reduced[i * len(columns) + j] * projected[i][j]
        for i in range(len(rows))
        for j in range(len(columns))
    )
    child_objective = sum(
        value * mass for value, mass in zip(child_reduced, child_plan.ravel())
    )
    assert coarse_objective == child_objective

    product = _solve(
        costs,
        np.outer(row_fraction, col_fraction),
        rows,
        columns,
        rejection_cost=controls["rejection_cost"],
        ambiguity_budget=controls["ambiguity_budget"],
    )
    assert allocation["lower"] <= product["lower"] + 1e-8
    assert product["upper"] <= allocation["upper"] + 1e-8


def test_region_allocation_is_pair_transpose_symmetric():
    costs = np.array([[0.0, 0.5]])
    row_fraction, col_fraction = [0.25], [0.75, 0.5]
    rows, columns = [0.75], [0.5, 1.0]
    controls = dict(rejection_cost=1.0, ambiguity_budget=0.25)
    original = _allocation(costs, row_fraction, col_fraction, rows, columns, **controls)
    transposed = _allocation(
        costs.T, col_fraction, row_fraction, columns, rows, **controls
    )

    assert transposed["lower"] == pytest.approx(original["lower"])
    assert transposed["upper"] == pytest.approx(original["upper"])


def test_region_allocation_keeps_capacity_splits_and_constant_exact():
    problem = correspondence._screened_region_allocation_problem_data(
        [[0.25]], [0.3], [0.6], [0.7], [0.9], 1.25, 0.125, 0.0
    )
    row_capacity, row_fraction = Fraction.from_float(0.7), Fraction.from_float(0.3)
    col_capacity, col_fraction = Fraction.from_float(0.9), Fraction.from_float(0.6)

    assert problem["exact_rows"] == [
        row_capacity * (1 - row_fraction),
        row_capacity * row_fraction,
    ]
    assert problem["exact_columns"] == [
        col_capacity * (1 - col_fraction),
        col_capacity * col_fraction,
    ]
    assert sum(problem["exact_rows"]) == row_capacity
    assert sum(problem["exact_columns"]) == col_capacity
    assert problem["constant"] == Fraction.from_float(1.25) * (
        row_capacity + col_capacity
    )


def test_region_allocation_verifier_is_solver_free_and_rejects_tampering(monkeypatch):
    args = ([[0.25]], [0.3], [0.6], [0.7], [0.9])
    controls = dict(
        rejection_cost=1.0, ambiguity_budget=0.125, screening_error_budget=0.0
    )
    result = _allocation(*args, **controls)

    def fail(*args, **kwargs):
        raise AssertionError("allocation verifier must not solve an LP")

    monkeypatch.setattr(correspondence, "linprog", fail)
    monkeypatch.setattr(correspondence, "_solve", fail)
    assert _verify_allocation(result, *args, **controls) is True

    tampered = copy.deepcopy(result)
    tampered["witness"]["primal_plan"][0] = "100/1"
    with pytest.raises(ValueError, match="exceeds a row capacity"):
        _verify_allocation(tampered, *args, **controls)


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("row_region_fraction", [[0.5]], ValueError),
        ("row_region_fraction", [0.5, 0.25], ValueError),
        ("col_region_fraction", [], ValueError),
        ("row_region_fraction", [1.01], ValueError),
        ("col_region_fraction", [-0.01], ValueError),
        ("row_region_fraction", [np.nan], ValueError),
        ("col_region_fraction", ["0.5"], TypeError),
        ("row_region_fraction", [True], TypeError),
    ],
)
def test_region_allocation_rejects_invalid_fraction_inputs(key, value, error):
    inputs = {
        "costs": [[0.0]],
        "row_region_fraction": [0.5],
        "col_region_fraction": [0.5],
        "row_capacity": [1.0],
        "col_capacity": [1.0],
    }
    inputs[key] = value

    with pytest.raises(error):
        correspondence.screened_region_allocation_evidence(
            **inputs,
            rejection_cost=1.0,
            ambiguity_budget=0.0,
            screening_error_budget=0.0,
        )


def test_region_capacity_envelope_matches_fixed_and_interval_analytic_bounds():
    fixed = correspondence.region_capacity_envelope(
        [0.8, 0.2],
        [0.7, 0.3],
        [1.0, 0.0],
        [1.0, 0.0],
        transport_mass_lower=0.8,
        transport_mass_upper=0.8,
    )
    interval = correspondence.region_capacity_envelope(
        [0.8, 0.2],
        [0.7, 0.3],
        [1.0, 0.0],
        [1.0, 0.0],
        transport_mass_lower=0.2,
        transport_mass_upper=0.65,
    )

    assert fixed["lower"] > 0
    assert (fixed["lower"], fixed["upper"]) == pytest.approx((0.3, 0.7))
    assert (interval["lower"], interval["upper"]) == pytest.approx((0.0, 0.65))


def test_region_capacity_envelope_handles_unequal_zero_and_full_regions():
    unequal = correspondence.region_capacity_envelope(
        [1.0], [0.5], [0.5], [0.5],
        transport_mass_lower=0.5,
        transport_mass_upper=0.5,
    )
    zero_region = correspondence.region_capacity_envelope(
        [0.75], [0.5], [0.0], [1.0],
        transport_mass_lower=0.1,
        transport_mass_upper=0.5,
    )
    full_region = correspondence.region_capacity_envelope(
        [0.75], [0.5], [1.0], [1.0],
        transport_mass_lower=0.2,
        transport_mass_upper=0.5,
    )
    zero_total = correspondence.region_capacity_envelope(
        [0.0], [0.5], [0.5], [0.2],
        transport_mass_lower=0.0,
        transport_mass_upper=0.0,
    )

    assert (unequal["lower"], unequal["upper"]) == pytest.approx((0.0, 0.25))
    assert (zero_region["lower"], zero_region["upper"]) == (0.0, 0.0)
    assert (full_region["lower"], full_region["upper"]) == pytest.approx((0.2, 0.5))
    assert (zero_total["lower"], zero_total["upper"]) == (0.0, 0.0)


def test_region_capacity_envelope_preserves_exact_decimal_float_products():
    row_capacity = np.array([0.7, 0.2], dtype=np.float64)
    col_capacity = np.array([0.9, 0.5], dtype=np.float64)
    row_fraction = np.array([0.9, 0.8], dtype=np.float64)
    col_fraction = np.array([0.8, 0.9], dtype=np.float64)
    result = correspondence.region_capacity_envelope(
        row_capacity,
        col_capacity,
        row_fraction,
        col_fraction,
        transport_mass_lower=0.8,
        transport_mass_upper=0.89,
    )

    def exact(values):
        return [Fraction.from_float(float(value)) for value in values]

    rows, columns = exact(row_capacity), exact(col_capacity)
    row_fractions, col_fractions = exact(row_fraction), exact(col_fraction)
    row_total = sum(rows, Fraction(0))
    col_total = sum(columns, Fraction(0))
    row_region = sum(
        (capacity * fraction for capacity, fraction in zip(rows, row_fractions)),
        Fraction(0),
    )
    col_region = sum(
        (capacity * fraction for capacity, fraction in zip(columns, col_fractions)),
        Fraction(0),
    )
    expected_lower = max(
        Fraction(0),
        Fraction.from_float(0.8)
        - (row_total - row_region)
        - (col_total - col_region),
    )
    expected_upper = min(Fraction.from_float(0.89), row_region, col_region)

    assert set(result) == {"lower", "upper", "exact_bounds"}
    assert result["exact_bounds"] == {
        "lower": f"{expected_lower.numerator}/{expected_lower.denominator}",
        "upper": f"{expected_upper.numerator}/{expected_upper.denominator}",
    }
    assert Fraction.from_float(result["lower"]) <= expected_lower
    assert Fraction.from_float(result["upper"]) >= expected_upper


def test_region_capacity_envelope_rejects_interval_above_exact_total_near_roundoff():
    rounded_row_total = float(np.sum(np.array([0.1, 0.2], dtype=np.float64)))

    with pytest.raises(ValueError, match="exact capacity limit"):
        correspondence.region_capacity_envelope(
            [0.1, 0.2],
            [1.0],
            [0.0, 0.0],
            [0.0],
            transport_mass_lower=0.0,
            transport_mass_upper=rounded_row_total,
        )


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("row_capacity", [], ValueError),
        ("row_capacity", [[1.0]], ValueError),
        ("col_capacity", ["1.0"], TypeError),
        ("row_capacity", [np.nan], ValueError),
        ("col_capacity", [-0.1], ValueError),
        ("row_region_fraction", [], ValueError),
        ("row_region_fraction", [True], TypeError),
        ("row_region_fraction", [1.01], ValueError),
        ("col_region_fraction", [-0.01], ValueError),
        ("transport_mass_lower", True, TypeError),
        ("transport_mass_lower", -0.1, ValueError),
        ("transport_mass_lower", 1.1, ValueError),
        ("transport_mass_lower", np.nan, ValueError),
        ("transport_mass_upper", np.inf, ValueError),
        ("transport_mass_upper", "0.5", TypeError),
        ("transport_mass_upper", 1.1, ValueError),
    ],
)
def test_region_capacity_envelope_rejects_invalid_inputs(key, value, error):
    inputs = {
        "row_capacity": [1.0],
        "col_capacity": [1.0],
        "row_region_fraction": [0.5],
        "col_region_fraction": [0.5],
        "transport_mass_lower": 0.0,
        "transport_mass_upper": 1.0,
    }
    inputs[key] = value

    with pytest.raises(error):
        correspondence.region_capacity_envelope(
            inputs["row_capacity"],
            inputs["col_capacity"],
            inputs["row_region_fraction"],
            inputs["col_region_fraction"],
            transport_mass_lower=inputs["transport_mass_lower"],
            transport_mass_upper=inputs["transport_mass_upper"],
        )


@pytest.mark.parametrize(
    (
        "row_capacity",
        "col_capacity",
        "row_fraction",
        "col_fraction",
        "lower",
        "upper",
    ),
    [
        ([0.8, 0.2], [0.7, 0.3], [1.0, 0.0], [1.0, 0.0], 0.8, 0.8),
        ([0.8, 0.7], [0.5, 0.9], [0.25, 0.8], [0.7, 0.3], 0.4, 1.2),
    ],
)
def test_region_capacity_envelope_agrees_with_small_aggregate_lps(
    row_capacity, col_capacity, row_fraction, col_fraction, lower, upper
):
    from scipy.optimize import linprog

    row_capacity = np.asarray(row_capacity, dtype=np.float64)
    col_capacity = np.asarray(col_capacity, dtype=np.float64)
    row_fraction = np.asarray(row_fraction, dtype=np.float64)
    col_fraction = np.asarray(col_fraction, dtype=np.float64)
    result = correspondence.region_capacity_envelope(
        row_capacity,
        col_capacity,
        row_fraction,
        col_fraction,
        transport_mass_lower=lower,
        transport_mass_upper=upper,
    )

    row_parts = [
        np.sum(row_capacity * (1 - row_fraction)),
        np.sum(row_capacity * row_fraction),
    ]
    col_parts = [
        np.sum(col_capacity * (1 - col_fraction)),
        np.sum(col_capacity * col_fraction),
    ]
    constraints = np.zeros((6, 4), dtype=np.float64)
    constraints[0, :2] = 1
    constraints[1, 2:] = 1
    constraints[2, [0, 2]] = 1
    constraints[3, [1, 3]] = 1
    constraints[4, :] = 1
    constraints[5, :] = -1
    limits = [*row_parts, *col_parts, upper, -lower]
    min_region = linprog(
        [0, 0, 0, 1],
        A_ub=constraints,
        b_ub=limits,
        bounds=(0, None),
        method="highs",
    )
    max_region = linprog(
        [0, 0, 0, -1],
        A_ub=constraints,
        b_ub=limits,
        bounds=(0, None),
        method="highs",
    )

    assert min_region.success and max_region.success
    assert result["lower"] == pytest.approx(min_region.fun, abs=1e-8)
    assert result["upper"] == pytest.approx(-max_region.fun, abs=1e-8)


def test_region_capacity_envelope_is_transpose_and_permutation_invariant():
    rows, columns = [0.8, 0.7, 0.4], [0.5, 0.9, 0.6]
    row_fraction, col_fraction = [0.25, 0.8, 0.1], [0.7, 0.3, 0.5]
    controls = dict(transport_mass_lower=0.4, transport_mass_upper=1.0)
    original = correspondence.region_capacity_envelope(
        rows, columns, row_fraction, col_fraction, **controls
    )
    transposed = correspondence.region_capacity_envelope(
        columns, rows, col_fraction, row_fraction, **controls
    )
    permuted = correspondence.region_capacity_envelope(
        np.asarray(rows)[[2, 0, 1]],
        np.asarray(columns)[[1, 2, 0]],
        np.asarray(row_fraction)[[2, 0, 1]],
        np.asarray(col_fraction)[[1, 2, 0]],
        **controls,
    )

    assert transposed["exact_bounds"] == original["exact_bounds"]
    assert permuted["exact_bounds"] == original["exact_bounds"]


def _diagnostic_grid(native_size, bounds):
    return {
        "native_size": list(native_size),
        "cell_bounds_xyxy_exclusive": np.asarray(bounds, dtype=np.int64),
    }


def test_coarse_landmark_diagnostic_ranks_exact_ties_without_lp_or_model_calls(monkeypatch):
    grid_a = _diagnostic_grid((8, 4), [[0, 0, 8, 4]])
    grid_b = _diagnostic_grid((8, 6), [[0, 0, 4, 6], [4, 0, 8, 6]])

    def forbidden(*_args, **_kwargs):
        raise AssertionError("landmark ranking must not invoke an LP or model helper")

    monkeypatch.setattr(correspondence, "linprog", forbidden)
    monkeypatch.setattr(correspondence, "_solve", forbidden)
    monkeypatch.setattr(correspondence, "dinov2_patch_costs", forbidden)
    result = correspondence.coarse_landmark_cost_diagnostic(
        [[2.0, 2.0]], grid_a, grid_b,
        [{"name": "observed", "a_cell": 0, "b_cell": 1}],
    )

    pair = result["directions"]["a_to_b"]["cell_pairs"][0]
    expected_tie = {
        "rank_min": 1,
        "rank_max": 2,
        "minimum_cells": [0, 1],
        "selected_cell": 0,
        "strict_top1": False,
        "selected_top1": False,
    }
    assert pair["visual"] == expected_tie
    assert pair["position"] == expected_tie
    assert result["directions"]["a_to_b"]["strict_comparison"] == {
        "visual_only": 0, "position_only": 0, "both": 0, "neither": 1,
    }
    assert result["decision"] == "NO_ADVANTAGE_ON_THIS_PAIR"


def test_coarse_landmark_diagnostic_reports_cell_and_name_weighted_collision_ceiling():
    grid_a = _diagnostic_grid(
        (6, 2), [[0, 0, 2, 2], [2, 0, 4, 2], [4, 0, 6, 2]],
    )
    grid_b = _diagnostic_grid((4, 2), [[0, 0, 2, 2], [2, 0, 4, 2]])
    landmarks = [
        {"name": "A-one", "a_cell": 0, "b_cell": 0},
        {"name": "A-two", "a_cell": 0, "b_cell": 0},
        {"name": "A-three", "a_cell": 0, "b_cell": 1},
        {"name": "B-one", "a_cell": 1, "b_cell": 1},
        {"name": "B-two", "a_cell": 1, "b_cell": 1},
        {"name": "B-three", "a_cell": 1, "b_cell": 1},
        {"name": "C-one", "a_cell": 2, "b_cell": 0},
    ]

    result = correspondence.coarse_landmark_cost_diagnostic(
        [[0, 5], [0, 5], [5, 0]], grid_a, grid_b, landmarks,
    )
    direction = result["directions"]["a_to_b"]

    assert direction["point_count"] == 7
    assert direction["unique_cell_pair_count"] == 4
    assert direction["source_cell_count"] == 3
    assert direction["collision_source_cells"] == [{
        "source_cell": 0,
        "targets": [
            {"target_cell": 0, "point_names": ["A-one", "A-two"]},
            {"target_cell": 1, "point_names": ["A-three"]},
        ],
    }]
    assert direction["single_target_ceiling"] == {"cell_pair_hits": 3, "point_hits": 6}
    assert direction["visual"]["strict_cell_pair_hits"] == 1
    assert direction["visual"]["strict_point_hits"] == 2
    assert direction["visual"]["mean_cell_pair_rank_min"] == 1.75
    assert direction["visual"]["mean_point_rank_min"] == 12 / 7


def test_coarse_landmark_diagnostic_transpose_swaps_direction_summaries():
    grid_a = _diagnostic_grid((8, 4), [[0, 0, 4, 4], [4, 0, 8, 4]])
    grid_b = _diagnostic_grid(
        (6, 6), [[0, 0, 2, 6], [2, 0, 4, 6], [4, 0, 6, 6]],
    )
    costs = [[0.0, 1.0, 4.0], [2.0, 0.0, 0.0]]
    landmarks = [
        {"name": "one", "a_cell": 0, "b_cell": 1},
        {"name": "two", "a_cell": 1, "b_cell": 0},
        {"name": "three", "a_cell": 1, "b_cell": 2},
    ]

    forward = correspondence.coarse_landmark_cost_diagnostic(
        costs, grid_a, grid_b, landmarks,
    )
    reverse = correspondence.coarse_landmark_cost_diagnostic(
        np.asarray(costs).T, grid_b, grid_a,
        [{"name": p["name"], "a_cell": p["b_cell"], "b_cell": p["a_cell"]}
         for p in landmarks],
    )

    assert forward["directions"]["a_to_b"] == reverse["directions"]["b_to_a"]
    assert forward["directions"]["b_to_a"] == reverse["directions"]["a_to_b"]
    assert forward["decision"] == reverse["decision"]


@pytest.mark.parametrize(
    ("costs", "landmarks", "decision"),
    [
        (
            [[0.0, 1.0], [1.0, 0.0]],
            [{"name": "one", "a_cell": 0, "b_cell": 0},
             {"name": "two", "a_cell": 1, "b_cell": 1}],
            "RETAIN_COST_FOR_LARGER_QUALIFIED_DIAGNOSTIC_ONLY",
        ),
        (
            [[0.0, 1.0], [0.0, 1.0]],
            [{"name": "one", "a_cell": 0, "b_cell": 0}],
            "DIRECTION_DEPENDENT_OR_MIXED",
        ),
    ],
)
def test_coarse_landmark_diagnostic_disposition_uses_both_directions(
    costs, landmarks, decision,
):
    grid_a = _diagnostic_grid((2, 4), [[0, 0, 1, 4], [1, 0, 2, 4]])
    grid_b = _diagnostic_grid((4, 2), [[0, 0, 4, 1], [0, 1, 4, 2]])

    result = correspondence.coarse_landmark_cost_diagnostic(
        costs, grid_a, grid_b, landmarks,
    )

    assert result["decision"] == decision
    assert all(
        pair["position"]["strict_top1"] is False
        for direction in result["directions"].values()
        for pair in direction["cell_pairs"]
    )


def test_coarse_landmark_diagnostic_empty_and_invalid_inputs():
    one_cell = _diagnostic_grid((2, 2), [[0, 0, 2, 2]])
    empty = correspondence.coarse_landmark_cost_diagnostic([[0.0]], one_cell, one_cell, [])
    assert empty["decision"] == "INCONCLUSIVE_NO_SUPPORTED_QUERIES"
    assert empty["directions"]["a_to_b"]["visual"]["mean_point_rank_min"] is None
    assert empty["directions"]["a_to_b"]["single_target_ceiling"] == {
        "cell_pair_hits": 0, "point_hits": 0,
    }

    with pytest.raises(ValueError, match="nonnegative"):
        correspondence.coarse_landmark_cost_diagnostic([[-1.0]], one_cell, one_cell, [])
    with pytest.raises(ValueError, match="finite"):
        correspondence.coarse_landmark_cost_diagnostic([[np.nan]], one_cell, one_cell, [])
    with pytest.raises(ValueError, match="outside"):
        correspondence.coarse_landmark_cost_diagnostic(
            [[0.0]], one_cell, one_cell,
            [{"name": "out", "a_cell": 1, "b_cell": 0}],
        )
    with pytest.raises(ValueError, match="duplicate"):
        correspondence.coarse_landmark_cost_diagnostic(
            [[0.0]], one_cell, one_cell,
            [{"name": "same", "a_cell": 0, "b_cell": 0},
             {"name": "same", "a_cell": 0, "b_cell": 0}],
        )
    with pytest.raises(ValueError, match="nonblank"):
        correspondence.coarse_landmark_cost_diagnostic(
            [[0.0]], one_cell, one_cell,
            [{"name": " ", "a_cell": 0, "b_cell": 0}],
        )
    with pytest.raises(ValueError, match="inside native_size"):
        correspondence.coarse_landmark_cost_diagnostic(
            [[0.0]],
            _diagnostic_grid((2, 2), [[0, 0, 3, 2]]),
            one_cell,
            [],
        )


def test_selection_crossing_gap_encloses_the_analytic_harmless_and_harmful_cases():
    capacity = Fraction.from_float(1 / 3)
    harmless = [[0, 4, 4], [4, 0, 0], [4, 0, 0]]
    harmful = [[0, 0, 4], [0, 0, 4], [4, 4, 0]]
    for costs, expected in ((harmless, capacity), (harmful, Fraction(0))):
        result = correspondence.partial_transport_selection_diagnostic(
            costs, [1 / 3] * 3, [1 / 3] * 3,
            [{"name": "observed", "a_cell": 0, "b_cell": 0}], rejection_cost=1.0,
        )
        row = result["directions"]["a_to_b"]["rows"][0]
        event = row["crossing_certificate"]
        assert Fraction(event["gap"]["lower_exact"]) <= expected <= Fraction(event["gap"]["upper_exact"])
        candidate = [Fraction(0)] * 9
        for index, mass in zip(result["base_transport"]["retained_indices"], event["event_cost"]["primal_plan"]):
            candidate[index] = Fraction(mass)
        assert all(sum(candidate[3 * i:3 * i + 3]) <= capacity for i in range(3))
        assert all(sum(candidate[3 * i + j] for i in range(3)) <= capacity for j in range(3))
        i, j = event["edge"]
        assert candidate[3 * i + j] <= Fraction(event["threshold_exact"])
        value = 6 * capacity + sum((Fraction(costs[k // 3][k % 3]) - 2) * mass
                                   for k, mass in enumerate(candidate))
        assert value == Fraction(event["event_cost"]["upper_exact"])
        assert result["lp_calls"] == 3
        if costs == harmless:
            support = np.zeros((3, 3))
            support[0, 0] = 1
            below = _solve(costs, support, [1 / 3] * 3, [1 / 3] * 3,
                           ambiguity_budget=float(capacity / 2))
            above = _solve(costs, support, [1 / 3] * 3, [1 / 3] * 3,
                           ambiguity_budget=float(3 * capacity / 2))
            assert below["lower"] > float(capacity / 2)
            assert above["lower"] <= float(capacity / 2)


def test_selection_scores_ignore_target_labels_and_normalize_common_capacity_scale():
    costs = [[0.0, 1.0], [1.0, 0.0]]
    labels = [{"name": "one", "a_cell": 0, "b_cell": 0},
              {"name": "two", "a_cell": 1, "b_cell": 1}]
    run = lambda refs, mass: correspondence.partial_transport_selection_diagnostic(
        costs, [mass, mass], [mass, mass], refs, rejection_cost=2.0,
    )
    original = run(labels, 1.0)
    changed = run([dict(point, b_cell=1 - point["b_cell"]) for point in labels], 1.0)
    scaled = run(labels, 4.0)
    assert original["base_transport"] == changed["base_transport"]
    for direction in ("a_to_b", "b_to_a"):
        for row, other, larger in zip(original["directions"][direction]["rows"],
                                      changed["directions"][direction]["rows"],
                                      scaled["directions"][direction]["rows"]):
            assert row["predicted_target"] == other["predicted_target"]
            assert row["scores"] == other["scores"] == larger["scores"]
    assert original["directions"]["a_to_b"]["curves"]["single_plan"][0]["error_rate"] is None


def test_selection_curves_preserve_source_groups_ties_and_uncertain_order():
    def row(source, pairs, names, lower, upper):
        value = {"lower_exact": lower, "upper_exact": upper}
        return {"source_cell": source, "reference_cell_pair_count": pairs,
                "reference_point_count": names, "cell_pair_hits": 1, "point_hits": 1,
                "scores": {"single_plan": value, "query_gap": value}}

    tied = [row(0, 2, 3, "1/1", "1/1"), row(1, 1, 1, "1/1", "1/1"),
            row(2, 1, 1, "1/2", "1/2")]
    curve = correspondence._selection_threshold_curve(tied, "single_plan", 4, 5)
    assert [point["accepted_cell_pair_count"] for point in curve] == [0, 3, 4]
    assert curve[1]["accepted_source_cells"] == [0, 1]
    assert curve[1]["accepted_point_count"] == 4
    uncertain = [row(0, 1, 1, "1/1", "1/1"), row(1, 1, 1, "4/5", "11/10")]
    curve = correspondence._selection_threshold_curve(uncertain, "query_gap", 2, 2)
    assert curve[1]["accepted_cell_pair_count"] == 1
    assert not curve[1]["certified_order_separated"]
    assert curve[-1]["certified_order_separated"]


def test_query_gap_kernel_certifies_positive_cost_edge_for_upward_crossing():
    args = ([[3.0]], [[1.0]], [1.0], [1.0])
    controls = {"rejection_cost": 1.0, "threshold": 0.5}
    result = correspondence.partial_transport_query_gaps(*args, **controls)

    assert result["minimum_cost"]["lower_exact"] == "2/1"
    assert result["minimum_cost"]["upper_exact"] == "2/1"
    assert result["down"]["status"] == "FINITE"
    assert result["down"]["gap"]["lower_exact"] == "0/1"
    assert result["up"]["status"] == "FINITE"
    assert result["up"]["gap"]["lower_exact"] == "1/2"
    assert result["up"]["gap"]["upper_exact"] == "1/2"
    assert result["certificates"]["up"]["primal_plan"] == ["1/2"]
    assert correspondence.verify_partial_transport_query_gaps(
        result, *args, **controls
    ) is True
    json.dumps(result, allow_nan=False)


def test_query_gap_kernel_distinguishes_query_specific_optimal_ties():
    capacity = 1 / 3
    support = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    harmless = [[0.0, 4.0, 4.0], [4.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    harmful = [[0.0, 0.0, 4.0], [0.0, 0.0, 4.0], [4.0, 4.0, 0.0]]
    expected = [Fraction.from_float(capacity), Fraction(0)]
    for costs, gap in zip((harmless, harmful), expected):
        args = (costs, support, [capacity] * 3, [capacity] * 3)
        controls = {"rejection_cost": 1.0, "threshold": 1 / 6}
        result = correspondence.partial_transport_query_gaps(*args, **controls)
        certified = result["down"]["gap"]
        assert Fraction(certified["lower_exact"]) <= gap <= Fraction(certified["upper_exact"])
        assert result["down"]["gap"]["lower_exact"] == result["down"]["gap"]["upper_exact"]
        assert correspondence.verify_partial_transport_query_gaps(
            result, *args, **controls
        ) is True


def test_query_gap_kernel_supports_aggregate_queries_transpose_and_cost_scaling():
    costs = [[0.0, 1.0, 2.0], [3.0, 0.5, 1.0]]
    support = [[1.0, 0.5, 0.0], [0.25, 0.75, 1.0]]
    rows, columns = [1.0, 0.5], [0.6, 1.0, 1.0]
    controls = {"rejection_cost": 2.0, "threshold": 0.6}
    original = correspondence.partial_transport_query_gaps(
        costs, support, rows, columns, **controls
    )
    transposed = correspondence.partial_transport_query_gaps(
        np.asarray(costs).T, np.asarray(support).T, columns, rows, **controls
    )
    scaled = correspondence.partial_transport_query_gaps(
        np.asarray(costs) * 3, support, rows, columns,
        rejection_cost=6.0, threshold=controls["threshold"],
    )

    for key in ("down", "up"):
        assert original[key]["status"] == transposed[key]["status"] == "FINITE"
        original_lower = Fraction(original[key]["gap"]["lower_exact"])
        original_upper = Fraction(original[key]["gap"]["upper_exact"])
        transposed_lower = Fraction(transposed[key]["gap"]["lower_exact"])
        transposed_upper = Fraction(transposed[key]["gap"]["upper_exact"])
        scaled_lower = Fraction(scaled[key]["gap"]["lower_exact"])
        scaled_upper = Fraction(scaled[key]["gap"]["upper_exact"])
        assert max(original_lower, transposed_lower) <= min(original_upper, transposed_upper)
        assert max(scaled_lower, 3 * original_lower) <= min(scaled_upper, 3 * original_upper)
    assert correspondence.verify_partial_transport_query_gaps(
        original, costs, support, rows, columns, **controls
    ) is True


def test_query_gap_kernel_handles_zero_capacity_and_threshold_boundaries():
    zero_args = ([[3.0]], [[1.0]], [0.0], [0.0])
    zero = correspondence.partial_transport_query_gaps(
        *zero_args, rejection_cost=1.0, threshold=0.0
    )
    assert zero["maximum_query_support"]["upper_exact"] == "0/1"
    assert zero["down"]["gap"]["lower_exact"] == "0/1"
    assert zero["up"]["status"] == "FINITE"
    assert correspondence.verify_partial_transport_query_gaps(
        zero, *zero_args, rejection_cost=1.0, threshold=0.0
    ) is True

    args = ([[3.0]], [[1.0]], [1.0], [1.0])
    negative = correspondence.partial_transport_query_gaps(
        *args, rejection_cost=1.0, threshold=-0.25
    )
    assert negative["down"] == {
        "status": "INFEASIBLE", "infinite": True, "value": None, "gap": None,
    }
    assert negative["up"]["status"] == "FINITE"
    boundary = correspondence.partial_transport_query_gaps(
        *args, rejection_cost=1.0, threshold=1.0
    )
    above = correspondence.partial_transport_query_gaps(
        *args, rejection_cost=1.0, threshold=1.01
    )
    assert boundary["up"]["status"] == "FINITE"
    assert boundary["up"]["gap"]["lower_exact"] == "1/1"
    assert above["up"] == {
        "status": "INFEASIBLE", "infinite": True, "value": None, "gap": None,
    }
    for value, threshold in ((negative, -0.25), (boundary, 1.0), (above, 1.01)):
        assert correspondence.verify_partial_transport_query_gaps(
            value, *args, rejection_cost=1.0, threshold=threshold
        ) is True
        json.dumps(value, allow_nan=False)


def test_query_gap_verifier_accepts_weak_maximum_support_certificate_as_unknown():
    args = ([[3.0]], [[1.0]], [1.0], [1.0])
    controls = {"rejection_cost": 1.0, "threshold": 0.5}
    result = correspondence.partial_transport_query_gaps(*args, **controls)
    maximum = result["certificates"]["maximum_query"]
    maximum.update(
        primal_plan=["0/1"], row_multipliers=["0/1"], col_multipliers=["0/1"],
        objective_lower_exact="-1/1", objective_upper_exact="0/1",
        objective_lower=-1.0, objective_upper=0.0,
    )
    result["maximum_query_support"] = {
        "lower_exact": "0/1", "upper_exact": "1/1", "witness_exact": "0/1",
        "lower": 0.0, "upper": 1.0,
    }
    result["up"] = {
        "status": "UNKNOWN_FEASIBILITY", "infinite": False, "value": None, "gap": None,
    }
    result["certificates"]["up"] = None

    assert correspondence.verify_partial_transport_query_gaps(
        result, *args, **controls
    ) is True


@pytest.mark.parametrize("tamper", ["claim", "plan"])
def test_query_gap_verifier_rejects_tampered_certificates(tamper):
    args = ([[3.0]], [[1.0]], [1.0], [1.0])
    controls = {"rejection_cost": 1.0, "threshold": 0.5}
    result = copy.deepcopy(correspondence.partial_transport_query_gaps(*args, **controls))
    if tamper == "claim":
        result["up"]["gap"]["upper"] += 0.1
    else:
        result["certificates"]["up"]["primal_plan"] = ["1/1"]
    with pytest.raises(ValueError):
        correspondence.verify_partial_transport_query_gaps(result, *args, **controls)


def test_query_gap_verifier_is_solver_free_and_solver_failures_stay_visible(monkeypatch):
    args = ([[3.0]], [[1.0]], [1.0], [1.0])
    controls = {"rejection_cost": 1.0, "threshold": 0.5}
    result = correspondence.partial_transport_query_gaps(*args, **controls)

    def forbidden(*args, **kwargs):
        raise AssertionError("query-gap verification must not invoke an LP solver")

    monkeypatch.setattr(correspondence, "linprog", forbidden)
    monkeypatch.setattr(correspondence, "_solve", forbidden)
    assert correspondence.verify_partial_transport_query_gaps(
        result, *args, **controls
    ) is True

    def failed(*args, **kwargs):
        raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(correspondence, "_solve", failed)
    with pytest.raises(RuntimeError, match="synthetic solver failure"):
        correspondence.partial_transport_query_gaps(*args, **controls)


def test_query_gap_transpose_preserves_and_verifies_nonsquare_witnesses(monkeypatch):
    costs = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
    support = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    rows, columns = [1.0, 1.0], [1.0, 1.0, 1.0]
    controls = {"rejection_cost": 1.0, "threshold": 0.5}
    original = correspondence.partial_transport_query_gaps(
        costs, support, rows, columns, **controls
    )
    untouched = copy.deepcopy(original)
    transposed = correspondence.transpose_partial_transport_query_gaps(
        original, costs.shape
    )

    assert original == untouched
    assert transposed["up"]["gap"]["lower_exact"] == "3/2"
    for key in ("schema_version", "threshold", "threshold_exact", "minimum_cost",
                "maximum_query_support", "down", "up"):
        assert transposed[key] == original[key]
    for name in ("base", "maximum_query", "down", "up"):
        before = original["certificates"][name]
        after = transposed["certificates"][name]
        assert after["row_multipliers"] == before["col_multipliers"]
        assert after["col_multipliers"] == before["row_multipliers"]
        assert after["query_multiplier"] == before["query_multiplier"]
        assert after["primal_plan"] == [
            before["primal_plan"][row * 3 + column]
            for column in range(3)
            for row in range(2)
        ]
        for key in before:
            if key not in {"primal_plan", "row_multipliers", "col_multipliers"}:
                assert after[key] == before[key]

    def forbidden(*args, **kwargs):
        raise AssertionError("transposition and certificate replay must be solver-free")

    monkeypatch.setattr(correspondence, "linprog", forbidden)
    monkeypatch.setattr(correspondence, "_solve", forbidden)
    assert correspondence.verify_partial_transport_query_gaps(
        transposed, costs.T, support.T, columns, rows, **controls
    ) is True


@pytest.mark.parametrize(
    ("threshold", "nullable_direction"),
    [(1.01, "up"), (-0.25, "down")],
)
def test_query_gap_transpose_preserves_nullable_event_certificates(
    threshold, nullable_direction, monkeypatch
):
    costs = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
    support = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    rows, columns = [1.0, 1.0], [1.0, 1.0, 1.0]
    controls = {"rejection_cost": 1.0, "threshold": threshold}
    original = correspondence.partial_transport_query_gaps(
        costs, support, rows, columns, **controls
    )
    assert original["certificates"][nullable_direction] is None
    transposed = correspondence.transpose_partial_transport_query_gaps(
        original, costs.shape
    )
    assert transposed["certificates"][nullable_direction] is None

    def forbidden(*args, **kwargs):
        raise AssertionError("transposition and certificate replay must be solver-free")

    monkeypatch.setattr(correspondence, "linprog", forbidden)
    monkeypatch.setattr(correspondence, "_solve", forbidden)
    assert correspondence.verify_partial_transport_query_gaps(
        transposed, costs.T, support.T, columns, rows, **controls
    ) is True


@pytest.mark.parametrize("shape", [(0, 3), (2, -1), (2,), (2, 3, 4), (2.0, 3), (True, 3)])
def test_query_gap_transpose_rejects_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        correspondence.transpose_partial_transport_query_gaps({}, shape)


@pytest.mark.parametrize(
    "change", ["primal_plan", "row_multipliers", "col_multipliers"]
)
def test_query_gap_transpose_rejects_certificate_shape_mismatch(change):
    result = correspondence.partial_transport_query_gaps(
        [[3.0]], [[1.0]], [1.0], [1.0], rejection_cost=1.0, threshold=0.5
    )
    result["certificates"]["base"][change] = []
    with pytest.raises(ValueError, match="dimensions"):
        correspondence.transpose_partial_transport_query_gaps(result, (1, 1))


@pytest.mark.parametrize(
    ("args", "controls", "exception"),
    [
        (([[1.0]], [[1.1]], [1.0], [1.0]), {"rejection_cost": 1.0, "threshold": 0.0}, ValueError),
        (([[1.0]], [[1.0, 0.0]], [1.0], [1.0]), {"rejection_cost": 1.0, "threshold": 0.0}, ValueError),
        (([[1.0]], [[1.0]], [1.0], [1.0]), {"rejection_cost": 1.0, "threshold": True}, TypeError),
    ],
)
def test_query_gap_kernel_rejects_malformed_inputs(args, controls, exception):
    with pytest.raises(exception):
        correspondence.partial_transport_query_gaps(*args, **controls)


def test_selection_with_ties_or_no_predictions_has_no_invented_comparison():
    labels = [{"name": "one", "a_cell": 0, "b_cell": 0},
              {"name": "two", "a_cell": 1, "b_cell": 1}]
    for cost in (0.0, 5.0):
        result = correspondence.partial_transport_selection_diagnostic(
            np.full((2, 2), cost), [1.0, 1.0], [1.0, 1.0], labels,
            rejection_cost=1.0,
        )
        assert result["decision"] == "INCONCLUSIVE_COVERAGE_SUPPORT"
        assert result["directions"]["a_to_b"]["common_interior_coverages"] == []
        if cost == 5.0:
            assert result["lp_calls"] == 0
            assert all(row["status"] == "NO_PREDICTION"
                       for row in result["directions"]["a_to_b"]["rows"])
            assert result["directions"]["a_to_b"]["curves"]["query_gap"][0]["coverage"] == 0


@pytest.mark.parametrize("change", ["negative_capacity", "one_cell", "duplicate_name"])
def test_selection_rejects_invalid_inputs(change):
    costs, rows, columns = np.zeros((2, 2)), [1.0, 1.0], [1.0, 1.0]
    labels = [{"name": "one", "a_cell": 0, "b_cell": 0}]
    if change == "negative_capacity":
        rows = [1.0, -1.0]
    elif change == "one_cell":
        costs, rows = np.zeros((1, 2)), [1.0]
    else:
        labels *= 2
    with pytest.raises(ValueError):
        correspondence.partial_transport_selection_diagnostic(
            costs, rows, columns, labels, rejection_cost=2.0,
        )


def test_anatomical_anchor_coordinates_returns_nominal_ordered_coordinates_and_flags(monkeypatch):
    def forbidden_lp(*args, **kwargs):
        raise AssertionError("anchor coordinates must not invoke an LP")

    monkeypatch.setattr(correspondence, "linprog", forbidden_lp)
    points = [[1.0, 2.0], [5.0, 2.0], [1.0, 4.0], [3.0, 3.0], [7.0, 2.0]]
    result = correspondence.anatomical_anchor_coordinates(
        points,
        {"withers": [1.0, 2.0], "tailbase": [5.0, 2.0], "throat": [1.0, 4.0]},
    )

    assert result["method_version"] == "pferi.anatomical_anchor_coordinates.1"
    assert result["status"] == "available"
    assert result["reason"] is None
    assert result["coordinates"] == [[0.0, 0.0], [1.0, 0.0], [0.0, 0.5],
                                     [0.5, 0.25], [1.5, 0.0]]
    assert result["nominal_inside_anchor_triangle"] == [True, True, True, True, False]
    assert result["axis_length"] == 4.0
    assert result["transverse_conditioning"] == 0.5
    assert result["error_bound_status"] == "NOT_SUPPLIED_NOMINAL_UNCALIBRATED"
    assert not {"body_side", "common_extent", "detail", "identity_label"} & result.keys()
    json.dumps(result)


def test_anatomical_anchor_coordinates_are_similarity_and_reflection_invariant():
    points = np.array([[1.0, 2.0], [5.0, 2.0], [1.0, 4.0], [3.0, 3.0]])
    anchors = {"withers": [1.0, 2.0], "tailbase": [5.0, 2.0], "throat": [1.0, 4.0]}
    expected = correspondence.anatomical_anchor_coordinates(points, anchors)["coordinates"]

    for orthogonal in (
        np.array([[0.0, -1.0], [1.0, 0.0]]),
        np.array([[-1.0, 0.0], [0.0, 1.0]]),
        np.array([[0.0, 1.0], [1.0, 0.0]]),
    ):
        transformed_points = 3.5 * (points @ orthogonal.T) + [17.0, -8.0]
        transformed_anchors = {
            name: (3.5 * (np.asarray(value) @ orthogonal.T) + [17.0, -8.0]).tolist()
            for name, value in anchors.items()
        }
        actual = correspondence.anatomical_anchor_coordinates(
            transformed_points, transformed_anchors
        )["coordinates"]
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


def test_anchor_error_bound_can_resolve_or_withhold_nominal_orientation():
    points = [[0.5, 0.0]]
    uncertain = correspondence.anatomical_anchor_coordinates(
        points,
        {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0], "throat": [1.0, 1e-12]},
        anchor_error_bound=1e-12,
    )
    assert uncertain["status"] == "unavailable"
    assert uncertain["reason"] == "orientation_unresolved"
    assert uncertain["coordinates"] is None
    assert uncertain["nominal_inside_anchor_triangle"] == [True]
    assert uncertain["error_bound_status"] == "SUPPLIED_NOT_VALIDATED_ORIENTATION_UNRESOLVED"

    stable = correspondence.anatomical_anchor_coordinates(
        points,
        {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0], "throat": [0.0, 1.0]},
        anchor_error_bound=1e-12,
    )
    assert stable["status"] == "available"
    assert stable["anchor_error_bound"] == 1e-12
    assert stable["error_bound_status"] == "SUPPLIED_NOT_VALIDATED_ORIENTATION_RESOLVED"


def test_anchor_orientation_guard_preserves_the_exact_strict_boundary():
    anchors = {"withers": [0.0, 0.0], "tailbase": [4.0, 0.0], "throat": [0.0, 8.0]}
    at_boundary = correspondence.anatomical_anchor_coordinates(
        [[1.0, 1.0]], anchors, anchor_error_bound=1.0,
    )
    assert at_boundary["status"] == "unavailable"
    assert at_boundary["reason"] == "orientation_unresolved"
    below = correspondence.anatomical_anchor_coordinates(
        [[1.0, 1.0]], anchors, anchor_error_bound=np.nextafter(1.0, 0.0),
    )
    assert below["status"] == "available"
    assert below["anchor_error_bound"] == np.nextafter(1.0, 0.0)


def test_anchor_orientation_and_coordinates_use_exact_float64_geometry():
    throat_y = 10000000000000002.0
    anchors = {
        "withers": [0.0, 0.0],
        "tailbase": [1e16, 1e16],
        "throat": [1e16, throat_y],
    }
    result = correspondence.anatomical_anchor_coordinates([anchors["throat"]], anchors)

    assert result["status"] == "available"
    assert result["coordinates"][0][1] > 0.0
    assert result["nominal_inside_anchor_triangle"] == [True]
    unresolved = correspondence.anatomical_anchor_coordinates(
        [anchors["throat"]], anchors, anchor_error_bound=0.25
    )
    assert unresolved["reason"] == "orientation_unresolved"
    assert unresolved["coordinates"] is None


@pytest.mark.parametrize("missing", ["withers", "tailbase", "throat"])
def test_anchor_coordinates_report_each_missing_or_none_anchor(missing):
    anchors = {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0], "throat": [0.0, 1.0]}
    del anchors[missing]
    result = correspondence.anatomical_anchor_coordinates([[0.5, 0.5]], anchors)
    assert result["status"] == "unavailable"
    assert result["reason"] == f"missing_anchor:{missing}"
    assert result["coordinates"] is None

    anchors[missing] = None
    assert correspondence.anatomical_anchor_coordinates([[0.5, 0.5]], anchors)["reason"] == (
        f"missing_anchor:{missing}"
    )


@pytest.mark.parametrize(
    ("anchors", "reason"),
    [
        ({"withers": [0.0, 0.0], "tailbase": [0.0, 0.0], "throat": [1.0, 0.0]},
         "coincident_axis"),
        ({"withers": [0.0, 0.0], "tailbase": [1.0, 0.0], "throat": [2.0, 0.0]},
         "collinear_orientation"),
    ],
)
def test_anchor_coordinates_report_degenerate_frames(anchors, reason):
    result = correspondence.anatomical_anchor_coordinates([[0.5, 0.5]], anchors)
    assert result["status"] == "unavailable"
    assert result["reason"] == reason
    assert result["coordinates"] is None


def test_anchor_coordinate_error_bound_is_coordinatewise_not_rotation_invariant():
    anchors = {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0], "throat": [0.0, 1.0]}
    points = [[0.25, 0.25]]
    unrotated = correspondence.anatomical_anchor_coordinates(
        points, anchors, anchor_error_bound=0.15
    )
    rotation = np.array([[2**-0.5, -2**-0.5], [2**-0.5, 2**-0.5]])
    rotated = correspondence.anatomical_anchor_coordinates(
        np.asarray(points) @ rotation.T,
        {name: np.asarray(value) @ rotation.T for name, value in anchors.items()},
        anchor_error_bound=0.15,
    )
    assert unrotated["status"] == "available"
    assert rotated["status"] == "unavailable"
    assert rotated["reason"] == "orientation_unresolved"


def test_native_region_binding_and_blur_leave_fixed_geometry_unchanged():
    from pferi.matcher import native_region_rgb

    source = Image.new("RGB", (7, 5))
    source.putdata([(x * 30, y * 40, (x + y) * 20) for y in range(5) for x in range(7)])
    blurred = source.filter(ImageFilter.GaussianBlur(1.0))
    assert source.tobytes() != blurred.tobytes()
    region = [0.3, 0.2, 0.8, 0.9]
    bbox_a, roi_a = native_region_rgb(source, region)
    bbox_b, roi_b = native_region_rgb(blurred, region)
    assert bbox_a == bbox_b == [2, 1, 6, 5]
    assert roi_a.tobytes() != roi_b.tobytes()

    roi_corners_a = [[bbox_a[0], bbox_a[1]], [bbox_a[2], bbox_a[1]],
                     [bbox_a[2], bbox_a[3]], [bbox_a[0], bbox_a[3]]]
    roi_corners_b = [[bbox_b[0], bbox_b[1]], [bbox_b[2], bbox_b[1]],
                     [bbox_b[2], bbox_b[3]], [bbox_b[0], bbox_b[3]]]
    anchors = {"withers": [0.0, 0.0], "tailbase": [6.0, 0.0], "throat": [0.0, 5.0]}
    coordinates_a = correspondence.anatomical_anchor_coordinates(roi_corners_a, anchors)
    coordinates_b = correspondence.anatomical_anchor_coordinates(roi_corners_b, anchors)
    assert coordinates_a["coordinates"] == coordinates_b["coordinates"]


def test_non_similarity_projection_and_anatomical_side_limits_are_explicit():
    points = np.array([[1.0, 1.0]])
    anchors = {"withers": [0.0, 0.0], "tailbase": [4.0, 0.0], "throat": [0.0, 2.0]}
    baseline = correspondence.anatomical_anchor_coordinates(points, anchors)["coordinates"]

    anisotropic = correspondence.anatomical_anchor_coordinates(
        points * [2.0, 1.0],
        {name: np.asarray(value) * [2.0, 1.0] for name, value in anchors.items()},
    )["coordinates"]
    def project(xy):
        denominator = 1 + 0.25 * xy[0]
        return np.array([xy[0] / denominator, xy[1] / denominator])

    perspective = correspondence.anatomical_anchor_coordinates(
        [project(points[0])], {name: project(value) for name, value in anchors.items()}
    )["coordinates"]
    assert anisotropic != baseline
    assert perspective != baseline

    projection = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    anatomy_a = np.column_stack((projection, [0.0, 0.0, 0.0, 0.0]))
    anatomy_b = np.column_stack((projection, [0.0, 10.0, -3.0, 20.0]))
    assert np.array_equal(anatomy_a[:, :2], anatomy_b[:, :2])
    assert np.linalg.norm(anatomy_a[1] - anatomy_a[0]) != np.linalg.norm(
        anatomy_b[1] - anatomy_b[0]
    )
    first = correspondence.anatomical_anchor_coordinates(
        anatomy_a[:, :2], {"withers": projection[0], "tailbase": projection[1],
                           "throat": projection[2]}
    )
    second = correspondence.anatomical_anchor_coordinates(
        anatomy_b[:, :2], {"withers": projection[0], "tailbase": projection[1],
                           "throat": projection[2]}
    )
    assert first["coordinates"] == second["coordinates"]
    assert not {"body_side", "common_extent", "detail", "identity_label"} & first.keys()


@pytest.mark.parametrize(
    ("points", "anchors", "error_bound", "exception"),
    [
        ([[0.0, 0.0, 1.0]], {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0],
                            "throat": [0.0, 1.0]}, None, ValueError),
        (np.empty((0, 2)), {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0],
                           "throat": [0.0, 1.0]}, None, ValueError),
        ([[np.nan, 0.0]], {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0],
                          "throat": [0.0, 1.0]}, None, ValueError),
        ([[0.0, 0.0]], {"withers": [0.0, 0.0, 1.0], "tailbase": [1.0, 0.0],
                       "throat": [0.0, 1.0]}, None, ValueError),
        ([[0.0, 0.0]], {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0],
                       "throat": [0.0, 1.0], "side": "left"}, None, ValueError),
        ([[0.0, 0.0]], {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0],
                       "throat": [0.0, 1.0]}, True, TypeError),
        ([[0.0, 0.0]], {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0],
                       "throat": [0.0, 1.0]}, np.inf, ValueError),
        ([[0.0, 0.0]], {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0],
                       "throat": [0.0, 1.0]}, -1.0, ValueError),
    ],
)
def test_anchor_coordinate_adapter_rejects_malformed_inputs(
    points, anchors, error_bound, exception
):
    with pytest.raises(exception):
        correspondence.anatomical_anchor_coordinates(
            points, anchors, anchor_error_bound=error_bound
        )


@pytest.mark.parametrize("boolean_location", ["points", "anchor"])
def test_anchor_coordinate_adapter_rejects_mixed_boolean_coordinates(boolean_location):
    points = [[0.5, 0.5]]
    anchors = {"withers": [0.0, 0.0], "tailbase": [1.0, 0.0], "throat": [0.0, 1.0]}
    if boolean_location == "points":
        points = [[True, 0]]
    else:
        anchors["withers"] = [False, 0]
    with pytest.raises(TypeError, match="boolean coordinates"):
        correspondence.anatomical_anchor_coordinates(points, anchors)


@pytest.mark.parametrize("point_x, axis_x", [
    (np.finfo(np.float64).max, 0.5),
    (1e-308, 1e308),
])
def test_anchor_coordinate_adapter_fails_on_unrepresentable_transform_and_preserves_inputs(
    point_x, axis_x,
):
    points = np.array([[point_x, 0.0]])
    anchors = {
        "withers": np.array([0.0, 0.0]),
        "tailbase": np.array([axis_x, 0.0]),
        "throat": np.array([0.0, 1.0]),
    }
    points_before = points.copy()
    anchors_before = {name: value.copy() for name, value in anchors.items()}
    with pytest.raises(ValueError, match="transformed point 0 x coordinate"):
        correspondence.anatomical_anchor_coordinates(points, anchors)
    np.testing.assert_array_equal(points, points_before)
    for name in anchors:
        np.testing.assert_array_equal(anchors[name], anchors_before[name])

    ordinary_points = np.array([[0.5, 0.5]])
    ordinary_anchors = {
        "withers": np.array([0.0, 0.0]),
        "tailbase": np.array([1.0, 0.0]),
        "throat": np.array([0.0, 1.0]),
    }
    ordinary_points_before = ordinary_points.copy()
    ordinary_anchors_before = {name: value.copy() for name, value in ordinary_anchors.items()}
    ordinary = correspondence.anatomical_anchor_coordinates(ordinary_points, ordinary_anchors)
    assert ordinary["coordinates"] == [[0.5, 0.5]]
    np.testing.assert_array_equal(ordinary_points, ordinary_points_before)
    for name in ordinary_anchors:
        np.testing.assert_array_equal(ordinary_anchors[name], ordinary_anchors_before[name])


def test_anchor_geometry_diagnostic_same_image_ties_keep_duplicate_and_extrapolated_names(monkeypatch):
    def forbidden_lp(*args, **kwargs):
        raise AssertionError("anchor geometry diagnostics must not invoke an LP")

    monkeypatch.setattr(correspondence, "linprog", forbidden_lp)
    points = {
        "withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20],
        "held_a": [35, 10], "held_b": [35, 10],
    }
    result = correspondence.anchor_geometry_diagnostic(points, points, [100, 80], [100, 80])

    assert result["schema_version"] == "pferi.anchor_geometry_diagnostic.1"
    assert result["protocol"]["method_version"] == result["schema_version"]
    assert result["protocol"]["anchor_names"] == ["withers", "tailbase", "throat"]
    assert result["decision"] == "NO_GEOMETRY_ADVANTAGE_ON_THIS_PAIR"
    assert result["held_out_names"] == ["held_a", "held_b"]
    assert result["coincident_source_target_coordinate_pair_count"] == {
        "a_to_b": 1, "b_to_a": 1,
    }
    assert result["coincident_coordinate_groups"]["a_to_b"] == [{
        "names": ["held_a", "held_b"], "source_xy": [35.0, 10.0],
        "target_xy": [35.0, 10.0],
    }]
    assert result["nominal_triangle_flags"]["a"]["held_a"] is False
    assert result["nominal_triangle_flags"]["a"]["held_b"] is False
    for direction in result["directions"].values():
        assert set(direction["methods"]) == {"position", "anchor_frame", "affine"}
        for method in direction["methods"].values():
            assert [point["name"] for point in method["points"]] == ["held_a", "held_b"]
            assert method["mean_error"] == method["median_error"] == method["max_error"] == 0.0
    json.dumps(result, allow_nan=False)


def test_anchor_geometry_diagnostic_similarity_transfer_and_affine_tie():
    points_a = {
        "withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20],
        "held": [20, 15],
    }
    points_b = {name: [2 * xy[0] + 7, 2 * xy[1] + 5] for name, xy in points_a.items()}
    result = correspondence.anchor_geometry_diagnostic(points_a, points_b, [100, 80], [220, 170])

    assert result["decision"] == "REUSE_AFFINE"
    for direction in result["directions"].values():
        methods = direction["methods"]
        assert methods["position"]["mean_error"] > 0
        assert methods["anchor_frame"]["mean_error"] == 0
        assert methods["affine"]["mean_error"] == 0
        assert methods["anchor_frame"]["points"][0]["predicted_target_frame_xy"] == \
            methods["affine"]["points"][0]["predicted_target_frame_xy"]


def test_anchor_geometry_diagnostic_affine_beats_frame_under_anisotropic_transform():
    points_a = {
        "withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20],
        "held": [20, 15],
    }
    points_b = {name: [2 * xy[0] + 5, xy[1] + 7] for name, xy in points_a.items()}
    result = correspondence.anchor_geometry_diagnostic(points_a, points_b, [100, 100], [200, 200])

    assert result["decision"] == "REUSE_AFFINE"
    for direction in result["directions"].values():
        methods = direction["methods"]
        assert methods["affine"]["mean_error"] == methods["affine"]["median_error"] == 0.0
        assert methods["anchor_frame"]["mean_error"] > 0
        assert methods["position"]["mean_error"] > methods["affine"]["mean_error"]


def test_anchor_geometry_diagnostic_crop_position_uses_native_width_height_normalization():
    points_a = {
        "withers": [10, 5], "tailbase": [30, 5], "throat": [10, 15],
        "held": [20, 10],
    }
    points_b = {
        "withers": [20, 10], "tailbase": [60, 10], "throat": [20, 30],
        "held": [50, 25],
    }
    result = correspondence.anchor_geometry_diagnostic(points_a, points_b, [100, 50], [200, 100])
    point = result["directions"]["a_to_b"]["methods"]["position"]["points"][0]

    assert point["predicted_target_native_xy"] == [40.0, 20.0]
    assert point["target_frame_xy"] == [0.75, 0.375]
    assert point["predicted_target_frame_xy"] == [0.5, 0.25]
    assert point["residual_xy"] == [0.25, 0.125]
    assert point["error"] == math.hypot(0.25, 0.125)


def test_anchor_geometry_diagnostic_can_retain_anchor_frame_when_affine_is_worse():
    points_a = {
        "withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20],
        "held": [20, 15],
    }
    points_b = {
        "withers": [60, 60], "tailbase": [80, 60], "throat": [60, 80],
        "held": [70, 65],
    }
    result = correspondence.anchor_geometry_diagnostic(points_a, points_b, [100, 100], [200, 200])

    assert result["decision"] == "RETAIN_ANCHOR_FRAME"
    for direction in result["directions"].values():
        methods = direction["methods"]
        assert methods["anchor_frame"]["mean_error"] == 0.0
        assert methods["anchor_frame"]["mean_error"] < methods["affine"]["mean_error"]
        assert methods["position"]["mean_error"] > methods["affine"]["mean_error"]


def test_anchor_geometry_diagnostic_swapped_inputs_reverse_directions():
    points_a = {
        "withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20],
        "held_one": [20, 15], "held_two": [24, 17],
    }
    points_b = {
        "withers": [25, 17], "tailbase": [65, 17], "throat": [25, 27],
        "held_one": [49, 24], "held_two": [53, 26],
    }
    original = correspondence.anchor_geometry_diagnostic(points_a, points_b, [100, 100], [120, 100])
    swapped = correspondence.anchor_geometry_diagnostic(points_b, points_a, [120, 100], [100, 100])

    assert original["decision"] == swapped["decision"]
    for direction, reverse in (("a_to_b", "b_to_a"), ("b_to_a", "a_to_b")):
        assert original["coincident_source_target_coordinate_pair_count"][direction] == \
            swapped["coincident_source_target_coordinate_pair_count"][reverse]
        for method in ("position", "anchor_frame", "affine"):
            left = original["directions"][direction]["methods"][method]
            right = swapped["directions"][reverse]["methods"][method]
            for metric in ("mean_error", "median_error", "max_error"):
                assert left[metric] == right[metric]
            assert [point["name"] for point in left["points"]] == \
                [point["name"] for point in right["points"]]


@pytest.mark.parametrize(
    ("points_a", "points_b", "message"),
    [
        (
            {"withers": [10, 10], "tailbase": [30, 10], "held": [20, 15]},
            {"withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20], "held": [20, 15]},
            "missing_anchor:throat",
        ),
        (
            {"withers": [10, 10], "tailbase": [30, 10], "throat": [20, 10], "held": [20, 15]},
            {"withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20], "held": [20, 15]},
            "collinear_orientation",
        ),
    ],
)
def test_anchor_geometry_diagnostic_fails_visibly_for_missing_or_degenerate_anchors(
    points_a, points_b, message,
):
    with pytest.raises(ValueError, match=message):
        correspondence.anchor_geometry_diagnostic(points_a, points_b, [100, 100], [100, 100])


@pytest.mark.parametrize(
    ("points_a", "points_b", "size_a", "size_b", "exception", "message"),
    [
        ({}, {}, [0, 20], [20, 20], ValueError, "positive"),
        ({}, {}, [True, 20], [20, 20], TypeError, "boolean dimensions"),
        ({}, {}, [20, 20.5], [20, 20], TypeError, "integers"),
        ({"withers": [True, 1]}, {}, [20, 20], [20, 20], TypeError, "boolean coordinates"),
        ({"withers": [20, 1]}, {}, [20, 20], [20, 20], ValueError, "inside its native crop"),
        ({"withers": [1, 1, 2]}, {}, [20, 20], [20, 20], ValueError, "exactly two coordinates"),
        ({1: [1, 1]}, {}, [20, 20], [20, 20], ValueError, "point names"),
    ],
)
def test_anchor_geometry_diagnostic_rejects_invalid_sizes_and_point_mappings(
    points_a, points_b, size_a, size_b, exception, message,
):
    with pytest.raises(exception, match=message):
        correspondence.anchor_geometry_diagnostic(points_a, points_b, size_a, size_b)


def test_anchor_geometry_diagnostic_empty_held_out_set_is_inconclusive():
    points = {"withers": [10, 10], "tailbase": [30, 10], "throat": [10, 20]}
    result = correspondence.anchor_geometry_diagnostic(points, points, [100, 80], [100, 80])

    assert result["decision"] == "INCONCLUSIVE_NO_NON_ANCHOR_REFERENCES"
    assert result["held_out_names"] == []
    for direction in result["directions"].values():
        for method in direction["methods"].values():
            assert method["points"] == []
            assert method["mean_error"] is method["median_error"] is method["max_error"] is None


def test_affine_region_geometry_identity_is_exact_and_does_not_call_lp(monkeypatch):
    def forbidden_lp(*args, **kwargs):
        raise AssertionError("fixed-region geometry must not invoke an LP")

    monkeypatch.setattr(correspondence, "linprog", forbidden_lp)
    anchors = {"withers": [1, 1], "tailbase": [5, 1], "throat": [1, 5]}
    result = correspondence.affine_region_geometry(
        anchors, anchors, [2, 2, 6, 6], [2, 2, 6, 6], [10, 10], [10, 10]
    )

    assert result["schema_version"] == "pferi.affine_region_geometry.1"
    assert result["protocol"]["anchor_names"] == ["withers", "tailbase", "throat"]
    assert result["decision"] == "REGION_GEOMETRY_CHAIN_CHECKED"
    assert result["exact_reciprocal_coverage_consistent"] is True
    assert result["regions"]["a"]["native_area"] == 16.0
    assert result["regions"]["a"]["outside_anchor_triangle_area_fraction"] == 7 / 8
    for direction in result["directions"].values():
        assert direction["status"] == "AVAILABLE"
        assert direction["affine_determinant"] == 1.0
        assert direction["mapped_area"] == direction["target_area"] == 16.0
        assert direction["intersection_area"] == 16.0
        assert direction["coverage_of_mapped"] == direction["coverage_of_target"] == 1.0
        assert direction["intersection_over_union"] == 1.0
        assert direction["out_of_image_area_fraction"] == 0.0
        assert direction["exact_roundtrip_consistent"] is True
    json.dumps(result, allow_nan=False)


def test_affine_region_geometry_translation_clips_roi_and_image_and_swaps_reciprocal_coverages():
    anchors_a = {"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}
    anchors_b = {name: [xy[0] + 2, xy[1]] for name, xy in anchors_a.items()}
    result = correspondence.affine_region_geometry(
        anchors_a, anchors_b, [7, 1, 10, 5], [8, 1, 10, 5], [10, 10], [10, 10]
    )
    forward = result["directions"]["a_to_b"]
    reverse = result["directions"]["b_to_a"]

    assert forward["mapped_native_polygon_xy"] == [[9.0, 1.0], [12.0, 1.0], [12.0, 5.0], [9.0, 5.0]]
    assert forward["intersection_area"] == reverse["intersection_area"] == 4.0
    assert (forward["mapped_area"], forward["target_area"]) == (12.0, 8.0)
    assert (forward["coverage_of_mapped"], forward["coverage_of_target"]) == (1 / 3, 1 / 2)
    assert forward["intersection_over_union"] == 1 / 4
    assert forward["in_image_native_polygon_xy"] == [[9.0, 1.0], [10.0, 1.0], [10.0, 5.0], [9.0, 5.0]]
    assert forward["out_of_image_area_fraction"] == 2 / 3
    assert (reverse["coverage_of_mapped"], reverse["coverage_of_target"]) == (1 / 2, 1 / 3)
    assert result["exact_reciprocal_coverage_consistent"] is True

    swapped = correspondence.affine_region_geometry(
        anchors_b, anchors_a, [8, 1, 10, 5], [7, 1, 10, 5], [10, 10], [10, 10]
    )
    swapped_forward = swapped["directions"]["b_to_a"]
    assert swapped_forward["mapped_native_polygon_xy"] == forward["mapped_native_polygon_xy"]
    assert swapped_forward["coverage_of_mapped"] == forward["coverage_of_mapped"]
    assert swapped_forward["coverage_of_target"] == forward["coverage_of_target"]


def test_affine_region_geometry_shear_keeps_full_parallelogram():
    anchors_a = {"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}
    anchors_b = {name: [xy[0] + xy[1], xy[1]] for name, xy in anchors_a.items()}
    result = correspondence.affine_region_geometry(
        anchors_a, anchors_b, [2, 2, 4, 4], [4, 2, 8, 4], [10, 10], [10, 10]
    )
    direction = result["directions"]["a_to_b"]

    assert direction["affine_determinant"] == 1.0
    assert direction["mapped_native_polygon_xy"] == [[4.0, 2.0], [6.0, 2.0], [8.0, 4.0], [6.0, 4.0]]
    assert direction["mapped_area"] == 4.0
    assert direction["target_area"] == 8.0
    assert direction["intersection_area"] == 4.0
    assert direction["coverage_of_mapped"] == 1.0
    assert direction["coverage_of_target"] == 0.5


def test_affine_region_geometry_reflection_preserves_signed_determinant_and_area():
    anchors_a = {"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}
    anchors_b = {name: [6 - xy[0], xy[1]] for name, xy in anchors_a.items()}
    result = correspondence.affine_region_geometry(
        anchors_a, anchors_b, [2, 2, 4, 4], [2, 2, 4, 4], [10, 10], [10, 10]
    )
    direction = result["directions"]["a_to_b"]

    assert direction["affine_determinant"] == -1.0
    assert direction["mapped_native_polygon_xy"] == [[4.0, 2.0], [2.0, 2.0], [2.0, 4.0], [4.0, 4.0]]
    assert direction["mapped_area"] == direction["target_area"] == direction["intersection_area"] == 4.0


def test_affine_region_geometry_reports_zero_intersection_without_a_bbox_substitute():
    anchors = {"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}
    result = correspondence.affine_region_geometry(
        anchors, anchors, [1, 1, 2, 2], [8, 8, 9, 9], [10, 10], [10, 10]
    )
    direction = result["directions"]["a_to_b"]

    assert direction["intersection_native_polygon_xy"] == []
    assert direction["intersection_area"] == 0.0
    assert direction["coverage_of_mapped"] == direction["coverage_of_target"] == 0.0
    assert direction["intersection_over_union"] == 0.0


def test_affine_region_geometry_clips_triangle_even_when_all_roi_corners_are_outside():
    anchors = {"withers": [0, 2], "tailbase": [4, 2], "throat": [2, 3]}
    result = correspondence.affine_region_geometry(
        anchors, anchors, [1, 1, 3, 4], [1, 1, 3, 4], [5, 5], [5, 5]
    )

    assert result["regions"]["a"]["native_area"] == 6.0
    assert result["regions"]["a"]["outside_anchor_triangle_area_fraction"] == 3 / 4
    assert result["regions"]["b"]["outside_anchor_triangle_area_fraction"] == 3 / 4


def test_affine_region_geometry_missing_region_is_inconclusive_and_directions_unavailable():
    anchors = {"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}
    result = correspondence.affine_region_geometry(
        anchors, anchors, None, [2, 2, 4, 4], [10, 10], [10, 10]
    )

    assert result["regions"] == {"a": None, "b": {
        "native_polygon_xy": [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0]],
        "native_area": 4.0,
        "anchor_triangle_xy": [[1.0, 1.0], [3.0, 1.0], [1.0, 3.0]],
        "outside_anchor_triangle_area_fraction": 1.0,
    }}
    assert result["directions"] == {
        "a_to_b": {"status": "UNAVAILABLE_MISSING_REGION"},
        "b_to_a": {"status": "UNAVAILABLE_MISSING_REGION"},
    }
    assert result["exact_reciprocal_coverage_consistent"] is None
    assert result["decision"] == "INCONCLUSIVE_MISSING_REGION"


@pytest.mark.parametrize(
    ("anchors_a", "bbox_a", "size_a", "exception"),
    [
        ({"withers": [1, 1], "tailbase": [3, 1]}, [1, 1, 2, 2], [10, 10], ValueError),
        ({"withers": [1, 1], "tailbase": [3, 1], "throat": [2, 1]}, [1, 1, 2, 2], [10, 10], ValueError),
        ({"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}, [1, 1, 11, 2], [10, 10], ValueError),
        ({"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}, [1, 1, 2.0, 2], [10, 10], TypeError),
        ({"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}, [True, 1, 2, 2], [10, 10], TypeError),
        ({"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}, [2, 1, 2, 2], [10, 10], ValueError),
    ],
)
def test_affine_region_geometry_rejects_missing_degenerate_or_malformed_inputs(
    anchors_a, bbox_a, size_a, exception,
):
    anchors_b = {"withers": [1, 1], "tailbase": [3, 1], "throat": [1, 3]}
    with pytest.raises(exception):
        correspondence.affine_region_geometry(
            anchors_a, anchors_b, bbox_a, [1, 1, 2, 2], size_a, [10, 10]
        )
