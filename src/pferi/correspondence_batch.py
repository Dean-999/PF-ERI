"""Shared certificates for the fixed 64-by-64 correspondence queries."""

from collections.abc import Mapping
from fractions import Fraction

import numpy as np

from . import correspondence as c


_SCHEMA = "pferi.fixed_query_batch.1"
_SHAPE = (64, 64)
_CAPACITY = Fraction(1, 64)
_REJECTION = Fraction(1)
_LP_CALL_COUNT = 35


def _fixed_queries():
    raw_queries = c._block_transport_queries()
    queries = []
    for actual in raw_queries:
        support = np.asarray(actual["support"], dtype=np.float64)
        coefficients = tuple(int(value) for value in support.ravel())
        metadata = {
            "name": actual["name"],
            "kind": actual["kind"],
            "source_quadrant": actual["source_quadrant"],
            "target_quadrant": actual["target_quadrant"],
            "threshold": float(actual["threshold"]),
            "threshold_exact": c._fraction_strings([c._fraction(actual["threshold"])])[0],
            "normalizer": float(actual["normalizer"]),
        }
        queries.append(
            {
                "metadata": metadata,
                "support": support,
                "coefficients": coefficients,
            }
        )
    return queries


def _fixed_problem(costs):
    capacities = np.full(64, 1 / 64, dtype=np.float64)
    problem = c._query_gap_problem(
        costs,
        np.zeros(_SHAPE, dtype=np.float64),
        capacities,
        capacities,
        1.0,
    )
    if problem["costs"].shape != _SHAPE:
        raise ValueError("costs must have shape 64x64")

    exact_costs = [value + 2 * _REJECTION for value in problem["exact_reduced_cost"]]
    cost_exponents = [_dyadic_exponent(value, "cost") for value in exact_costs]
    cost_exponent = max(cost_exponents, default=0)
    cost_integers = [
        value.numerator << (cost_exponent - exponent)
        for value, exponent in zip(exact_costs, cost_exponents)
    ]
    problem["exact_costs"] = exact_costs
    problem["cost_exponent"] = cost_exponent
    problem["cost_integers"] = cost_integers
    return problem, _fixed_queries()


def _dyadic_exponent(value, label):
    denominator = value.denominator
    if denominator & (denominator - 1):
        raise ValueError(f"{label} must be dyadic")
    return denominator.bit_length() - 1


def _scale_dyadic(value, exponent, label):
    value_exponent = _dyadic_exponent(value, label)
    if value_exponent > exponent:
        raise ValueError(f"{label} does not fit the exact integer lattice")
    return value.numerator << (exponent - value_exponent)


def _fast_lagrangian_lower(problem, row_multipliers, col_multipliers, *, query=None,
                           query_multiplier=None, limit=None):
    """Evaluate the full-edge Lagrangian lower bound on one exact integer lattice."""
    exponents = [problem["cost_exponent"]]
    exponents.extend(_dyadic_exponent(value, "row multiplier") for value in row_multipliers)
    exponents.extend(_dyadic_exponent(value, "column multiplier") for value in col_multipliers)
    if query_multiplier is not None:
        exponents.append(_dyadic_exponent(query_multiplier, "query multiplier"))
    exponent = max(exponents)
    scale = 1 << exponent
    rows = [_scale_dyadic(value, exponent, "row multiplier") for value in row_multipliers]
    columns = [_scale_dyadic(value, exponent, "column multiplier") for value in col_multipliers]
    gamma = (
        None if query_multiplier is None
        else _scale_dyadic(query_multiplier, exponent, "query multiplier")
    )

    numerator = -sum(rows) - sum(columns)
    if query_multiplier is not None:
        if query is None or limit is None:
            raise ValueError("query multiplier requires a query and event limit")
        scaled_limit = 64 * limit
        if scaled_limit.denominator != 1:
            raise ValueError("fixed event limit is not an exact capacity-lattice value")
        numerator -= scaled_limit.numerator * gamma

    two = 2 * scale
    residual_sum = 0
    for edge, cost_integer in enumerate(problem["cost_integers"]):
        row, column = divmod(edge, 64)
        residual = cost_integer << (exponent - problem["cost_exponent"])
        residual -= two
        residual += rows[row] + columns[column]
        if gamma is not None:
            residual += gamma * query[edge]
        if residual < 0:
            residual_sum += residual
    numerator += residual_sum
    return Fraction(numerator, 64 * scale)


def _sparse_plan(plan):
    return [
        (index, mass)
        for index, mass in enumerate(plan)
        if mass
    ]


def _serialize_sparse_plan(plan):
    return [[edge, c._fraction_strings([mass])[0]] for edge, mass in plan]


def _parse_sparse_plan(raw, label):
    if not isinstance(raw, list):
        raise TypeError(f"{label} must be a sparse plan list")
    parsed = []
    previous = -1
    for position, entry in enumerate(raw):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"{label}[{position}] must contain an edge index and mass")
        edge, mass_string = entry
        if type(edge) is not int or edge <= previous or edge >= 4096:
            raise ValueError(f"{label} edge indices must be unique, sorted and in range")
        mass = c._parse_fraction_string(mass_string, f"{label}[{position}] mass")
        if mass <= 0:
            raise ValueError(f"{label} masses must be strictly positive")
        parsed.append((edge, mass))
        previous = edge
    return parsed


def _sparse_support(plan, query):
    return sum((query[edge] * mass for edge, mass in plan), Fraction(0))


def _check_sparse_feasibility(problem, plan, *, query=None, limit=None):
    row_sums = [Fraction(0) for _ in range(64)]
    col_sums = [Fraction(0) for _ in range(64)]
    for edge, mass in plan:
        row, column = divmod(edge, 64)
        row_sums[row] += mass
        col_sums[column] += mass
    if any(total > capacity for total, capacity in zip(row_sums, problem["exact_rows"])):
        raise ValueError("sparse plan exceeds a row capacity")
    if any(total > capacity for total, capacity in zip(col_sums, problem["exact_columns"])):
        raise ValueError("sparse plan exceeds a column capacity")
    if query is not None and _sparse_support(plan, query) > limit:
        raise ValueError("sparse plan violates its query event")


def _certificate(problem, plan, row_multipliers, col_multipliers, *, query=None,
                 query_multiplier=None, limit=None):
    lower = _fast_lagrangian_lower(
        problem,
        row_multipliers,
        col_multipliers,
        query=query,
        query_multiplier=query_multiplier,
        limit=limit,
    )
    upper = sum(
        (problem["exact_reduced_cost"][edge] * mass for edge, mass in plan),
        Fraction(0),
    )
    if lower > upper:
        raise RuntimeError("batch LP certificate contradicts its feasible candidate")
    return {
        "primal": _serialize_sparse_plan(plan),
        "row_multipliers": c._fraction_strings(row_multipliers),
        "col_multipliers": c._fraction_strings(col_multipliers),
        "query_multiplier": (
            None if query_multiplier is None
            else c._fraction_strings([query_multiplier])[0]
        ),
        "objective_lower_exact": c._fraction_strings([lower])[0],
        "objective_upper_exact": c._fraction_strings([upper])[0],
        "objective_lower": c._outward_float(lower, lower=True),
        "objective_upper": c._outward_float(upper, lower=False),
    }


def _validate_certificate(problem, raw, *, query=None, limit=None):
    if not isinstance(raw, Mapping):
        raise TypeError("batch certificate must be a mapping")
    keys = {
        "primal", "row_multipliers", "col_multipliers", "query_multiplier",
        "objective_lower_exact", "objective_upper_exact", "objective_lower",
        "objective_upper",
    }
    if set(raw) != keys:
        raise ValueError("batch certificate fields do not match schema")
    plan = _parse_sparse_plan(raw["primal"], "batch certificate primal")
    rows = c._witness_vector(raw, "row_multipliers", 64)
    columns = c._witness_vector(raw, "col_multipliers", 64)
    for value in (*rows, *columns):
        _dyadic_exponent(value, "batch capacity multiplier")

    if query is None:
        if raw["query_multiplier"] is not None:
            raise ValueError("base certificate must not have a query multiplier")
        gamma = None
    else:
        gamma = c._parse_fraction_string(raw["query_multiplier"], "query multiplier")
        if gamma < 0:
            raise ValueError("query multiplier must be nonnegative")
        _dyadic_exponent(gamma, "query multiplier")

    _check_sparse_feasibility(problem, plan, query=query, limit=limit)
    expected = _certificate(
        problem, plan, rows, columns, query=query,
        query_multiplier=gamma, limit=limit,
    )
    _batch_match(raw, expected, "batch certificate")
    return {
        "plan": plan, "rows": rows, "columns": columns, "gamma": gamma,
        "record": expected,
    }


def _bound_record(lower, upper, label):
    if lower > upper:
        raise ValueError(f"{label} interval is inverted")
    return {
        "lower_exact": c._fraction_strings([lower])[0],
        "upper_exact": c._fraction_strings([upper])[0],
        "lower": c._outward_float(lower, lower=True),
        "upper": c._outward_float(upper, lower=False),
    }


def _minimum_cost(problem, certificate):
    lower = problem["constant"] + Fraction(certificate["objective_lower_exact"])
    upper = problem["constant"] + Fraction(certificate["objective_upper_exact"])
    return _bound_record(lower, upper, "base cost")


def _event_gap(problem, base, event):
    base_lower = problem["constant"] + Fraction(base["objective_lower_exact"])
    base_upper = problem["constant"] + Fraction(base["objective_upper_exact"])
    event_lower = problem["constant"] + Fraction(event["objective_lower_exact"])
    event_upper = problem["constant"] + Fraction(event["objective_upper_exact"])
    lower = max(Fraction(0), event_lower - base_upper)
    upper = event_upper - base_lower
    return _bound_record(lower, upper, "query crossing gap")


def _maximum_support_record(problem, query, witness):
    rows = [
        index for index in range(64)
        if any(query["coefficients"][index * 64 + j] for j in range(64))
    ]
    columns = [
        index for index in range(64)
        if any(query["coefficients"][i * 64 + index] for i in range(64))
    ]
    row_cut = sum((problem["exact_rows"][index] for index in rows), Fraction(0))
    col_cut = sum((problem["exact_columns"][index] for index in columns), Fraction(0))
    upper = min(row_cut, col_cut)
    support = _sparse_support(witness, query["coefficients"])
    if support != upper:
        raise ValueError("maximum-support witness does not attain the capacity-cut bound")
    _check_sparse_feasibility(problem, witness)
    return {
        "witness": _serialize_sparse_plan(witness),
        "witness_exact": c._fraction_strings([support])[0],
        "lower_exact": c._fraction_strings([support])[0],
        "upper_exact": c._fraction_strings([upper])[0],
        "lower": c._outward_float(support, lower=True),
        "upper": c._outward_float(upper, lower=False),
        "proof": {
            "kind": "CAPACITY_CUT",
            "row_cut_exact": c._fraction_strings([row_cut])[0],
            "column_cut_exact": c._fraction_strings([col_cut])[0],
            "upper_exact": c._fraction_strings([upper])[0],
        },
    }


def _analytic_maximum_witness(query):
    support = query["support"]
    if query["metadata"]["kind"] == "GLOBAL_MASS":
        return [(index * 65, _CAPACITY) for index in range(64)]
    rows = np.flatnonzero(np.any(support, axis=1))
    columns = np.flatnonzero(np.any(support, axis=0))
    return [(int(row) * 64 + int(column), _CAPACITY) for row, column in zip(rows, columns)]


def _fixed_metadata_entry(query):
    return dict(query["metadata"])


def _assemble_result(problem, queries, base_certificate, query_results):
    return {
        "schema_version": _SCHEMA,
        "lp_call_count": _LP_CALL_COUNT,
        "base": {
            "certificate": base_certificate,
            "minimum_cost": _minimum_cost(problem, base_certificate),
        },
        "queries": [
            {
                **_fixed_metadata_entry(query),
                "maximum_support": maximum,
                "down": {
                    "status": "FINITE",
                    "certificate": down,
                    "gap": _event_gap(problem, base_certificate, down),
                },
                "up": {
                    "status": "FINITE",
                    "certificate": up,
                    "gap": _event_gap(problem, base_certificate, up),
                },
            }
            for query, (maximum, down, up) in zip(queries, query_results)
        ],
    }


def _run_lp(problem, capacity_matrix, capacity_limits, objective, label, *, query=None,
            limit=None):
    if query is None:
        matrix, limits = capacity_matrix, capacity_limits
    else:
        matrix = c.vstack(
            (capacity_matrix, c.csr_matrix(np.asarray(query, dtype=np.float64).reshape(1, -1))),
            format="csr",
        )
        limits = np.concatenate((capacity_limits, [float(limit)])).astype(np.float64)
    result = c._solve(label, objective, matrix, limits)
    plan = c._feasible_candidate(
        result.x,
        problem["edge_rows"],
        problem["edge_columns"],
        problem["exact_rows"],
        problem["exact_columns"],
    )
    multiplier_count = 128 + int(query is not None)
    multipliers = c._multipliers(result, multiplier_count, label)
    return plan, multipliers[:64], multipliers[64:128], (
        multipliers[-1] if query is not None else None
    )


def fixed_query_batch_gaps(costs):
    """Build exact certificates for the fixed 17-query, 64-by-64 condition."""
    problem, queries = _fixed_problem(costs)
    capacity_matrix = c._capacity_matrix(_SHAPE)
    capacity_limits = np.concatenate((problem["row_capacity"], problem["col_capacity"]))
    objective = problem["float_reduced_cost"]

    base_plan, base_rows, base_columns, _ = _run_lp(
        problem, capacity_matrix, capacity_limits, objective, "batch-base-cost"
    )
    base_certificate = _certificate(
        problem, _sparse_plan(base_plan), base_rows, base_columns
    )

    query_results = []
    for query in queries:
        maximum_witness = _analytic_maximum_witness(query)
        maximum = _maximum_support_record(problem, query, maximum_witness)
        threshold = Fraction(query["metadata"]["threshold_exact"])
        maximum_support = Fraction(maximum["witness_exact"])
        if threshold > maximum_support:
            raise RuntimeError("fixed query threshold exceeds its analytic support witness")

        query_results_for_events = []
        for event_name, sign in (("down", 1), ("up", -1)):
            signed_query = tuple(sign * value for value in query["coefficients"])
            event_limit = threshold if event_name == "down" else -threshold
            candidate, rows, columns, gamma = _run_lp(
                problem,
                capacity_matrix,
                capacity_limits,
                objective,
                f"batch-{event_name}-{query['metadata']['name']}",
                query=signed_query,
                limit=event_limit,
            )
            event_plan = _sparse_plan(candidate)
            support = _sparse_support(event_plan, query["coefficients"])
            if event_name == "down" and support > threshold:
                factor = threshold / support
                event_plan = [(edge, mass * factor) for edge, mass in event_plan]
            elif event_name == "up" and support < threshold:
                if maximum_support <= support:
                    raise RuntimeError(
                        "analytic maximum-support witness cannot repair upward event"
                    )
                factor = (threshold - support) / (maximum_support - support)
                original = dict(event_plan)
                maximum_by_edge = dict(maximum_witness)
                event_plan = []
                for edge in sorted(original.keys() | maximum_by_edge.keys()):
                    mass = (1 - factor) * original.get(edge, Fraction(0))
                    mass += factor * maximum_by_edge.get(edge, Fraction(0))
                    if mass:
                        event_plan.append((edge, mass))
            event_query = signed_query
            certificate = _certificate(
                problem,
                event_plan,
                rows,
                columns,
                query=event_query,
                query_multiplier=gamma,
                limit=event_limit,
            )
            _check_sparse_feasibility(
                problem, event_plan, query=event_query, limit=event_limit
            )
            query_results_for_events.append(certificate)
        query_results.append((maximum, *query_results_for_events))

    return _assemble_result(problem, queries, base_certificate, query_results)


def _batch_match(actual, expected, label):
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or set(actual) != set(expected):
            raise ValueError(f"{label} fields are incomplete or unexpected")
        for key, value in expected.items():
            _batch_match(actual[key], value, f"{label} {key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{label} has the wrong shape")
        for index, (value, expected_value) in enumerate(zip(actual, expected)):
            _batch_match(value, expected_value, f"{label}[{index}]")
    elif isinstance(expected, float):
        if c._finite_scalar(label, actual) != expected:
            raise ValueError(f"{label} is inconsistent with its witnesses")
    elif expected is None:
        if actual is not None:
            raise ValueError(f"{label} must be null")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{label} is inconsistent with its witnesses")


def _validate_maximum_support(problem, query, raw):
    if not isinstance(raw, Mapping):
        raise TypeError("maximum-support record must be a mapping")
    witness = _parse_sparse_plan(raw.get("witness"), "maximum-support witness")
    _check_sparse_feasibility(problem, witness)
    expected = _maximum_support_record(problem, query, witness)
    _batch_match(raw, expected, "maximum-support record")
    return witness, expected


def _read_bundle(result, costs):
    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping")
    problem, queries = _fixed_problem(costs)
    if set(result) != {"schema_version", "lp_call_count", "base", "queries"}:
        raise ValueError("batch result fields do not match schema")
    if result.get("schema_version") != _SCHEMA:
        raise ValueError("batch result schema version is unsupported")
    if type(result.get("lp_call_count")) is not int or result["lp_call_count"] != _LP_CALL_COUNT:
        raise ValueError("batch result LP call count does not match the fixed contract")

    raw_base = result.get("base")
    if not isinstance(raw_base, Mapping) or set(raw_base) != {"certificate", "minimum_cost"}:
        raise ValueError("batch base record fields do not match schema")
    base = _validate_certificate(problem, raw_base["certificate"])
    expected_base_certificate = base["record"]
    base_cost = _minimum_cost(problem, expected_base_certificate)
    _batch_match(raw_base["minimum_cost"], base_cost, "base minimum cost")

    raw_queries = result.get("queries")
    if not isinstance(raw_queries, list) or len(raw_queries) != len(queries):
        raise ValueError("batch result must contain the 17 fixed queries in order")
    query_results = []
    for index, (raw_query, query) in enumerate(zip(raw_queries, queries)):
        if not isinstance(raw_query, Mapping):
            raise TypeError(f"batch query {index} must be a mapping")
        metadata = _fixed_metadata_entry(query)
        if set(raw_query) != set(metadata) | {"maximum_support", "down", "up"}:
            raise ValueError(f"query {index} fields do not match schema")
        _batch_match(
            {key: raw_query.get(key) for key in metadata}, metadata, f"query {index} metadata"
        )
        maximum_witness, maximum = _validate_maximum_support(
            problem, query, raw_query.get("maximum_support")
        )
        threshold = Fraction(metadata["threshold_exact"])
        if Fraction(maximum["witness_exact"]) < threshold:
            raise ValueError("fixed upward query is not established by maximum-support witness")

        events = []
        for event_name, sign in (("down", 1), ("up", -1)):
            raw_event = raw_query.get(event_name)
            if not isinstance(raw_event, Mapping) or set(raw_event) != {
                "status", "certificate", "gap"
            }:
                raise ValueError(f"query {event_name} fields do not match schema")
            if raw_event["status"] != "FINITE":
                raise ValueError(f"fixed query {event_name} event must be finite")
            signed_query = tuple(sign * value for value in query["coefficients"])
            limit = threshold if event_name == "down" else -threshold
            certificate = _validate_certificate(
                problem, raw_event["certificate"], query=signed_query, limit=limit
            )
            certificate_record = certificate["record"]
            gap = _event_gap(problem, expected_base_certificate, certificate_record)
            _batch_match(raw_event["gap"], gap, f"query {index} {event_name} gap")
            events.append(certificate)
        query_results.append((maximum_witness, *events))
    return problem, queries, base, query_results


def verify_fixed_query_batch_gaps(result, costs):
    """Verify all fixed-query witnesses without calling an LP solver."""
    _read_bundle(result, costs)
    return True


def _dense_plan(sparse):
    dense = [Fraction(0) for _ in range(4096)]
    for edge, mass in sparse:
        dense[edge] = mass
    return dense


def _reference_certificate(problem, certificate, *, query=None, limit=None):
    return c._query_gap_certificate(
        problem,
        problem["exact_reduced_cost"],
        _dense_plan(certificate["plan"]),
        certificate["rows"],
        certificate["columns"],
        query=query,
        limit=limit,
        query_multiplier=certificate["gamma"],
    )


def reference_query_results(result, costs):
    """Materialize the original 17 dense query results for slow reference checks."""
    problem, queries, base, query_results = _read_bundle(result, costs)
    shared_problem = c._query_gap_problem(
        problem["costs"],
        np.ones(_SHAPE, dtype=np.float64),
        problem["row_capacity"],
        problem["col_capacity"],
        1.0,
    )
    base_certificate = _reference_certificate(shared_problem, base)
    _assert_reference_bounds(result["base"]["certificate"], base_certificate)
    references = []

    for query, (maximum_witness, down, up) in zip(queries, query_results):
        metadata = query["metadata"]
        problem_for_query = c._query_gap_problem(
            problem["costs"],
            query["support"],
            problem["row_capacity"],
            problem["col_capacity"],
            1.0,
        )
        max_rows = [
            Fraction(int(metadata["kind"] == "GLOBAL_MASS" or query["support"][i].any()))
            for i in range(64)
        ]
        max_columns = [Fraction(0)] * 64
        maximum_certificate = c._query_gap_certificate(
            problem_for_query,
            [-value for value in problem_for_query["exact_support"]],
            _dense_plan(maximum_witness),
            max_rows,
            max_columns,
        )
        signed_down = problem_for_query["exact_support"]
        signed_up = [-value for value in signed_down]
        threshold = Fraction(metadata["threshold_exact"])
        down_certificate = _reference_certificate(
            problem_for_query, down, query=signed_down, limit=threshold
        )
        up_certificate = _reference_certificate(
            problem_for_query, up, query=signed_up, limit=-threshold
        )
        batch_query = result["queries"][len(references)]
        _assert_reference_bounds(batch_query["down"]["certificate"], down_certificate)
        _assert_reference_bounds(batch_query["up"]["certificate"], up_certificate)
        references.append(
            c._query_gap_result(
                problem_for_query,
                threshold,
                base_certificate,
                maximum_certificate,
                down_certificate,
                up_certificate,
            )
        )
    return references


def _assert_reference_bounds(batch_certificate, reference_certificate):
    for key in (
        "objective_lower_exact", "objective_upper_exact", "objective_lower", "objective_upper"
    ):
        if batch_certificate[key] != reference_certificate[key]:
            raise ValueError(f"batch {key} disagrees with the original Fraction formula")
