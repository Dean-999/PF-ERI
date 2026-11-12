import copy
from fractions import Fraction as F
import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from pferi import correspondence as c
from pferi import correspondence_batch as batch


_CAPACITIES = np.full(64, 1 / 64, dtype=np.float64)


@pytest.fixture(scope="module")
def _uniform_three():
    costs = np.full((64, 64), 3.0, dtype=np.float64)
    return costs, batch.fixed_query_batch_gaps(costs)


@pytest.mark.parametrize(
    ("cost", "base", "regional_down", "regional_up", "global_down", "global_up"),
    [
        (0.0, "0/1", "0/1", "0/1", "1/1", "0/1"),
        (1.0, "1/1", "0/1", "0/1", "1/2", "0/1"),
        (3.0, "2/1", "0/1", "1/8", "0/1", "1/2"),
        (4.0, "2/1", "0/1", "1/4", "0/1", "1/1"),
    ],
)
def test_uniform_costs_have_the_analytic_fixed_query_gaps(
    cost, base, regional_down, regional_up, global_down, global_up
):
    costs = np.full((64, 64), cost, dtype=np.float64)
    result = batch.fixed_query_batch_gaps(costs)

    assert result["base"]["minimum_cost"]["lower_exact"] == base
    assert result["base"]["minimum_cost"]["upper_exact"] == base
    fixed_queries = c._block_transport_queries()
    assert [query["name"] for query in result["queries"]] == [
        query["name"] for query in fixed_queries
    ]
    for actual, fixed in zip(result["queries"], fixed_queries):
        assert actual["kind"] == fixed["kind"]
        assert actual["source_quadrant"] == fixed["source_quadrant"]
        assert actual["target_quadrant"] == fixed["target_quadrant"]
        assert actual["threshold"] == fixed["threshold"]
        assert actual["normalizer"] == fixed["normalizer"]
    assert all(query["maximum_support"]["lower_exact"] == "1/4" for query in result["queries"][:16])
    assert result["queries"][-1]["maximum_support"]["lower_exact"] == "1/1"

    def contains(interval, expected):
        return F(interval["lower_exact"]) <= F(expected) <= F(interval["upper_exact"])

    for query in result["queries"][:16]:
        assert contains(query["down"]["gap"], regional_down)
        assert contains(query["up"]["gap"], regional_up)
    assert contains(result["queries"][-1]["down"]["gap"], global_down)
    assert contains(result["queries"][-1]["up"]["gap"], global_up)
    if cost == 3.0:
        assert all(query["up"]["gap"]["lower_exact"] == "1/8" for query in result["queries"][:16])
        assert all(query["up"]["gap"]["upper_exact"] == "1/8" for query in result["queries"][:16])
        assert result["queries"][-1]["up"]["gap"]["lower_exact"] == "1/2"
        assert result["queries"][-1]["up"]["gap"]["upper_exact"] == "1/2"
    if cost == 4.0:
        assert all(query["up"]["gap"]["lower_exact"] == "1/4" for query in result["queries"][:16])
        assert all(query["up"]["gap"]["upper_exact"] == "1/4" for query in result["queries"][:16])
        assert result["queries"][-1]["up"]["gap"]["lower_exact"] == "1/1"
        assert result["queries"][-1]["up"]["gap"]["upper_exact"] == "1/1"
    assert batch.verify_fixed_query_batch_gaps(result, costs)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_batch_uses_exactly_35_full_graph_lp_calls_and_keeps_solver_failures_visible(monkeypatch):
    costs = np.full((64, 64), 3.0, dtype=np.float64)
    solve = c._solve
    calls = []

    def counted_solve(label, objective, matrix, limits):
        calls.append((label, np.shape(objective), matrix.shape))
        return solve(label, objective, matrix, limits)

    monkeypatch.setattr(c, "_solve", counted_solve)
    result = batch.fixed_query_batch_gaps(costs)
    assert len(calls) == 35
    assert calls[0] == ("batch-base-cost", (4096,), (128, 4096))
    assert all(shape == (4096,) and matrix == (129, 4096) for _, shape, matrix in calls[1:])
    assert batch.verify_fixed_query_batch_gaps(result, costs)
    assert len(calls) == 35

    def failed_solve(*args, **kwargs):
        raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(c, "_solve", failed_solve)
    with pytest.raises(RuntimeError, match="synthetic solver failure"):
        batch.fixed_query_batch_gaps(costs)


def test_tied_zero_reduced_cost_problem_keeps_zero_gaps():
    costs = np.full((64, 64), 2.0, dtype=np.float64)
    result = batch.fixed_query_batch_gaps(costs)
    for query in result["queries"]:
        assert query["down"]["gap"]["lower_exact"] == "0/1"
        assert query["down"]["gap"]["upper_exact"] == "0/1"
        assert query["up"]["gap"]["lower_exact"] == "0/1"
        assert query["up"]["gap"]["upper_exact"] == "0/1"
    assert batch.verify_fixed_query_batch_gaps(result, costs)


def test_sparse_bridge_matches_old_formula_and_verifies_all_queries_and_transposes(
    monkeypatch, _uniform_three
):
    costs, result = _uniform_three

    def no_solver(*args, **kwargs):
        pytest.fail("batch verification and bridge must not call the LP solver")

    monkeypatch.setattr(c, "_solve", no_solver)
    assert batch.verify_fixed_query_batch_gaps(result, costs)
    references = batch.reference_query_results(result, costs)
    queries = c._block_transport_queries()
    assert len(references) == len(queries) == 17
    for query, reference in zip(queries, references):
        assert c.verify_partial_transport_query_gaps(
            reference,
            costs,
            query["support"],
            _CAPACITIES,
            _CAPACITIES,
            rejection_cost=1.0,
            threshold=query["threshold"],
        )
        transposed = c.transpose_partial_transport_query_gaps(reference, (64, 64))
        assert c.verify_partial_transport_query_gaps(
            transposed,
            costs.T,
            query["support"].T,
            _CAPACITIES,
            _CAPACITIES,
            rejection_cost=1.0,
            threshold=query["threshold"],
        )


def test_seeded_heterogeneous_costs_overlap_an_independent_single_query_solve():
    costs = np.random.default_rng(20261030).integers(0, 7, size=(64, 64)).astype(np.float64)
    result = batch.fixed_query_batch_gaps(costs)
    query = c._block_transport_queries()[0]
    reference = c.partial_transport_query_gaps(
        costs,
        query["support"],
        _CAPACITIES,
        _CAPACITIES,
        rejection_cost=1.0,
        threshold=query["threshold"],
    )
    assert c.verify_partial_transport_query_gaps(
        reference,
        costs,
        query["support"],
        _CAPACITIES,
        _CAPACITIES,
        rejection_cost=1.0,
        threshold=query["threshold"],
    )

    batch_query = result["queries"][0]
    for left, right in (
        (result["base"]["minimum_cost"], reference["minimum_cost"]),
        (batch_query["maximum_support"], reference["maximum_query_support"]),
        (batch_query["down"]["gap"], reference["down"]["gap"]),
        (batch_query["up"]["gap"], reference["up"]["gap"]),
    ):
        assert F(left["lower_exact"]) <= F(right["upper_exact"])
        assert F(right["lower_exact"]) <= F(left["upper_exact"])


def test_verifier_accepts_a_feasible_non_dyadic_primal_mass(_uniform_three):
    costs, original = _uniform_three
    result = copy.deepcopy(original)
    problem, _ = batch._fixed_problem(costs)
    zero_duals = [F(0)] * 64
    base_certificate = batch._certificate(
        problem, [(0, F(1, 192))], zero_duals, zero_duals
    )
    result["base"]["certificate"] = base_certificate
    result["base"]["minimum_cost"] = batch._minimum_cost(problem, base_certificate)
    for query in result["queries"]:
        for event in ("down", "up"):
            query[event]["gap"] = batch._event_gap(
                problem, base_certificate, query[event]["certificate"]
            )

    assert result["base"]["certificate"]["primal"] == [[0, "1/192"]]
    assert batch.verify_fixed_query_batch_gaps(result, costs)


def test_integer_lower_matches_fraction_formula_for_subnormal_and_large_dyadics():
    subnormal = np.full((64, 64), np.nextafter(0.0, 1.0), dtype=np.float64)
    problem, queries = batch._fixed_problem(subnormal)
    rows = [F.from_float(np.nextafter(2.0, 0.0))] * 64
    columns = [F(0)] * 64
    fast = batch._fast_lagrangian_lower(problem, rows, columns)
    reference = c._lagrangian_lower(
        problem["exact_reduced_cost"],
        problem["edge_rows"],
        problem["edge_columns"],
        problem["edge_boxes"],
        problem["exact_rows"],
        problem["exact_columns"],
        rows,
        columns,
    )
    assert fast == reference

    zero_costs = np.zeros((64, 64), dtype=np.float64)
    problem, queries = batch._fixed_problem(zero_costs)
    signed_query = tuple(-value for value in queries[0]["coefficients"])
    gamma = F(1 << 500)
    limit = F(-1, 8)
    fast = batch._fast_lagrangian_lower(
        problem, [F(0)] * 64, [F(0)] * 64,
        query=signed_query, query_multiplier=gamma, limit=limit,
    )
    reference = c._lagrangian_lower(
        problem["exact_reduced_cost"],
        problem["edge_rows"],
        problem["edge_columns"],
        problem["edge_boxes"],
        problem["exact_rows"],
        problem["exact_columns"],
        [F(0)] * 64,
        [F(0)] * 64,
        reduced_cost=[F(value) for value in signed_query],
        budget_multiplier=gamma,
        budget_limit=limit,
    )
    assert fast == reference


@pytest.mark.parametrize(
    "replacement",
    [
        [[0, "-1/64"]],
        [[0, "0/1"]],
        [[0, "1/1024"], [0, "1/1024"]],
        [[4096, "1/1024"]],
        [[1, "1/1024"], [0, "1/1024"]],
    ],
)
def test_verifier_rejects_malformed_sparse_primal_edges(_uniform_three, replacement):
    costs, original = _uniform_three
    result = copy.deepcopy(original)
    result["base"]["certificate"]["primal"] = replacement
    with pytest.raises((TypeError, ValueError)):
        batch.verify_fixed_query_batch_gaps(result, costs)


def test_verifier_rejects_dual_query_count_summary_and_cost_tampering(_uniform_three):
    costs, original = _uniform_three
    mutations = []

    result = copy.deepcopy(original)
    result["base"]["certificate"]["row_multipliers"][0] = "1/3"
    mutations.append((result, costs))

    result = copy.deepcopy(original)
    result["queries"][0]["down"]["certificate"]["query_multiplier"] = "1/3"
    mutations.append((result, costs))

    result = copy.deepcopy(original)
    result["base"]["certificate"]["objective_lower_exact"] = "1/1"
    mutations.append((result, costs))

    result = copy.deepcopy(original)
    result["queries"][0]["name"] = "regional_9_9"
    mutations.append((result, costs))

    result = copy.deepcopy(original)
    result["queries"][0]["source_quadrant"] = 3
    mutations.append((result, costs))

    result = copy.deepcopy(original)
    result["queries"][0]["maximum_support"]["proof"]["row_cut_exact"] = "1/2"
    mutations.append((result, costs))

    result = copy.deepcopy(original)
    result["lp_call_count"] = 34
    mutations.append((result, costs))

    result = copy.deepcopy(original)
    result["queries"][0]["up"]["gap"]["upper_exact"] = "99/1"
    mutations.append((result, costs))

    changed_costs = costs.copy()
    changed_costs[:] = 4.0
    mutations.append((copy.deepcopy(original), changed_costs))

    for result, candidate_costs in mutations:
        with pytest.raises((TypeError, ValueError)):
            batch.verify_fixed_query_batch_gaps(result, candidate_costs)
