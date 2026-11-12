"""Numerical bounds over cost-plausible partial correspondences."""

import math
from collections.abc import Mapping
from copy import deepcopy
from fractions import Fraction
from numbers import Integral, Real
import re

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack


def dinov2_block_query_inputs(patch_features):
    """Build processor-grid block descriptors and fixed regional transport queries."""
    features = np.asarray(patch_features)
    if features.shape != (2, 1024, 384) or features.dtype != np.dtype("float32"):
        raise ValueError("patch_features must be exactly 2x1024x384 float32")
    if not np.isfinite(features).all():
        raise ValueError("patch_features must contain only finite values")

    descriptors = features.astype(np.float64).reshape(2, 8, 4, 8, 4, 384).mean(
        axis=(2, 4)
    ).reshape(2, 64, 384)
    norms = np.linalg.norm(descriptors, axis=2)
    if not np.isfinite(descriptors).all() or not np.isfinite(norms).all():
        raise ValueError("pooled block descriptors must be finite")
    if np.any(norms == 0):
        raise ValueError("every pooled block descriptor must have a nonzero norm")
    descriptors /= norms[:, :, None]

    differences = descriptors[0, :, None, :] - descriptors[1, None, :, :]
    costs = np.sum(differences * differences, axis=2, dtype=np.float64)
    if not np.isfinite(costs).all():
        raise ValueError("block costs must be finite")

    bounds = np.asarray(
        [
            [column / 8, row / 8, (column + 1) / 8, (row + 1) / 8]
            for row in range(8)
            for column in range(8)
        ],
        dtype=np.float64,
    )
    queries = _block_transport_queries()
    return {
        "method_version": "pferi.dinov2_block_query_inputs.1",
        "costs": costs,
        "row_capacity": np.full(64, 1 / 64, dtype=np.float64),
        "col_capacity": np.full(64, 1 / 64, dtype=np.float64),
        "descriptors": descriptors,
        "grid_bounds_normalized": bounds,
        "queries": queries,
    }


def _block_transport_queries():
    grid_rows, grid_columns = np.indices((8, 8))
    quadrants = ((grid_rows >= 4) * 2 + (grid_columns >= 4)).ravel()
    queries = [
        {
            "name": f"regional_{source}_{target}",
            "kind": "REGIONAL",
            "source_quadrant": source,
            "target_quadrant": target,
            "support": np.outer(quadrants == source, quadrants == target).astype(
                np.float64
            ),
            "threshold": 0.125,
            "normalizer": 0.25,
        }
        for source in range(4)
        for target in range(4)
    ]
    queries.append(
        {
            "name": "global_mass",
            "kind": "GLOBAL_MASS",
            "source_quadrant": None,
            "target_quadrant": None,
            "support": np.ones((64, 64), dtype=np.float64),
            "threshold": 0.5,
            "normalizer": 1.0,
        }
    )
    return queries


def dinov2_patch_costs(crops, patch_features):
    """Build native 4x4 descriptor costs from two raw DINOv2 token grids."""
    from PIL import Image

    from .matcher import native_region_grid

    if not isinstance(crops, (list, tuple)) or len(crops) != 2:
        raise ValueError("DINOv2 patch costs require exactly two crops")
    if any(
        not isinstance(crop, Image.Image)
        or crop.mode != "RGB"
        or crop.width < 4
        or crop.height < 4
        for crop in crops
    ):
        raise ValueError("DINOv2 patch costs require two PIL RGB crops at least 4x4")

    features = np.asarray(patch_features)
    if features.shape != (2, 1024, 384) or features.dtype != np.dtype("float32"):
        raise ValueError("patch_features must be exactly 2x1024x384 float32")
    if not np.isfinite(features).all():
        raise ValueError("patch_features must contain only finite values")

    native_grids = [
        native_region_grid(crop, [0, 0, 1, 1], (4, 4)) for crop in crops
    ]
    pooling_weights = []
    for grid in native_grids:
        width, height = grid["native_size"]
        weights = np.zeros((16, 1024), dtype=np.float64)
        for cell, (x0, y0, x1, y1) in enumerate(grid["cell_bounds_xyxy_exclusive"]):
            x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
            scaled_x0, scaled_y0 = x0 * 32, y0 * 32
            scaled_x1, scaled_y1 = x1 * 32, y1 * 32
            cell_area = (scaled_x1 - scaled_x0) * (scaled_y1 - scaled_y0)
            x_overlaps = [
                max(0, min(scaled_x1, (column + 1) * width)
                    - max(scaled_x0, column * width))
                for column in range(32)
            ]
            y_overlaps = [
                max(0, min(scaled_y1, (row + 1) * height)
                    - max(scaled_y0, row * height))
                for row in range(32)
            ]
            for row, overlap_y in enumerate(y_overlaps):
                for column, overlap_x in enumerate(x_overlaps):
                    weights[cell, row * 32 + column] = overlap_x * overlap_y / cell_area
        pooling_weights.append(weights)
    pooling_weights = np.stack(pooling_weights)
    descriptors = np.einsum(
        "sct,std->scd", pooling_weights, features.astype(np.float64), optimize=True
    )
    norms = np.linalg.norm(descriptors, axis=2)
    if not np.isfinite(descriptors).all() or not np.isfinite(norms).all():
        raise ValueError("pooled patch descriptors must be finite")
    if np.any(norms == 0):
        raise ValueError("every pooled patch descriptor must have a nonzero norm")
    descriptors /= norms[:, :, None]

    differences = descriptors[0, :, None, :] - descriptors[1, None, :, :]
    costs = np.sum(differences * differences, axis=2, dtype=np.float64)
    if not np.isfinite(costs).all():
        raise ValueError("patch costs must be finite")
    return {
        "method_version": "pferi.dinov2_patch_costs.1",
        "costs": costs,
        "row_capacity": native_grids[0]["capacity"],
        "col_capacity": native_grids[1]["capacity"],
        "descriptors": descriptors,
        "native_grids": native_grids,
        "pooling": "native_footprint_area_weighted_mean_then_l2",
        "pooling_weights": pooling_weights,
    }


# HiGHS' default primal feasibility tolerance also bounds permitted budget rounding.
_LP_FEASIBILITY_TOLERANCE = 1e-7


def _float_array(name, value, dimensions):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric array") from exc
    if array.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric values")
    try:
        array = np.asarray(array, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented as float64") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _finite_scalar(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar, not a boolean")
    try:
        value = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented as float64") from exc
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _solve(label, objective, matrix, limits):
    try:
        result = linprog(
            objective, A_ub=matrix, b_ub=limits, bounds=(0.0, None), method="highs",
            options={"primal_feasibility_tolerance": _LP_FEASIBILITY_TOLERANCE},
        )
    except Exception as exc:
        raise RuntimeError(f"{label} LP solver raised {type(exc).__name__}: {exc}") from exc
    if not result.success:
        raise RuntimeError(
            f"{label} LP solver failed (status {result.status}): {result.message}"
        )
    if result.x is None or np.shape(result.x) != np.shape(objective):
        raise RuntimeError(f"{label} LP solver returned no valid plan")
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise RuntimeError(f"{label} LP solver returned non-finite results")
    return result


def _validated_inputs(
    costs, support, row_capacity, col_capacity, rejection_cost, ambiguity_budget
):
    costs = _float_array("costs", costs, 2)
    support = _float_array("support", support, 2)
    row_capacity = _float_array("row_capacity", row_capacity, 1)
    col_capacity = _float_array("col_capacity", col_capacity, 1)
    rejection_cost = _finite_scalar("rejection_cost", rejection_cost)
    ambiguity_budget = _finite_scalar("ambiguity_budget", ambiguity_budget)

    if not costs.shape[0] or not costs.shape[1]:
        raise ValueError("costs must be nonempty")
    if support.shape != costs.shape:
        raise ValueError("support must have the same shape as costs")
    if row_capacity.shape != (costs.shape[0],):
        raise ValueError("row_capacity length must match the number of cost rows")
    if col_capacity.shape != (costs.shape[1],):
        raise ValueError("col_capacity length must match the number of cost columns")
    if np.any(costs < 0):
        raise ValueError("costs must be nonnegative")
    if np.any((support < 0) | (support > 1)):
        raise ValueError("support values must lie in [0, 1]")
    if np.any(row_capacity < 0) or np.any(col_capacity < 0):
        raise ValueError("capacities must be nonnegative")
    if rejection_cost <= 0:
        raise ValueError("rejection_cost must be strictly positive")
    if ambiguity_budget < 0:
        raise ValueError("ambiguity_budget must be nonnegative")
    return costs, support, row_capacity, col_capacity, rejection_cost, ambiguity_budget


def _objective_data(costs, row_capacity, col_capacity, rejection_cost):
    with np.errstate(over="ignore", invalid="ignore"):
        row_total = np.sum(row_capacity, dtype=np.float64)
        col_total = np.sum(col_capacity, dtype=np.float64)
        twice_rejection_cost = 2.0 * rejection_cost
        constant = rejection_cost * row_total + rejection_cost * col_total
        reduced_cost = costs - twice_rejection_cost
    if not np.isfinite([row_total, col_total, twice_rejection_cost, constant]).all():
        raise ValueError("capacities or rejection cost exceed float64 objective limits")
    if not np.isfinite(reduced_cost).all():
        raise ValueError("reduced costs exceed float64 objective limits")
    return row_total, col_total, constant, reduced_cost


def _capacity_matrix(shape, variable_indices=None):
    rows, columns = shape
    if variable_indices is None:
        variable_indices = np.arange(rows * columns)
    variable_indices = np.asarray(variable_indices, dtype=np.intp)
    edge_rows, edge_columns = np.divmod(variable_indices, columns)
    variable_columns = np.arange(variable_indices.size)
    matrix = coo_matrix(
        (
            np.ones(2 * variable_indices.size),
            (
                np.concatenate((edge_rows, rows + edge_columns)),
                np.concatenate((variable_columns, variable_columns)),
            ),
        ),
        shape=(rows + columns, variable_indices.size),
    ).tocsr()
    return matrix


def _fraction(value):
    return Fraction.from_float(float(value))


def _fraction_float(value, label):
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds float64 limits") from exc
    if not np.isfinite(result) or (value and result == 0.0):
        raise ValueError(f"{label} is not representable as a finite float64 value")
    return result


def anatomical_anchor_coordinates(points, anchors, *, anchor_error_bound=None):
    """Transform native-frame points using nominal withers/tailbase/throat anchors.

    The returned coordinates are geometric estimates in an uncalibrated 2D frame;
    transverse_conditioning is the nominal absolute throat transverse coordinate.
    anchor_error_bound is a caller-supplied, unvalidated coordinatewise absolute
    bound in the same native units; it only guards orientation stability.
    Availability and triangle flags do not classify anatomy, side or evidence.
    """
    def coordinate_array(name, value, dimensions):
        try:
            original = np.asarray(value, dtype=object)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a numeric array") from exc
        if any(isinstance(item, (bool, np.bool_)) for item in original.flat):
            raise TypeError(f"{name} must not contain boolean coordinates")
        return _float_array(name, value, dimensions)

    points = coordinate_array("points", points, 2)
    if not points.shape[0]:
        raise ValueError("points must be nonempty")
    if points.shape[1] != 2:
        raise ValueError("points must have exactly two coordinates per point")
    if not isinstance(anchors, Mapping):
        raise TypeError("anchors must be a mapping")

    names = ("withers", "tailbase", "throat")
    allowed = set(names)
    unknown = [name for name in anchors if name not in allowed]
    if unknown:
        raise ValueError(f"anchors contains unknown keys: {unknown!r}")

    epsilon = None
    if anchor_error_bound is not None:
        epsilon = _finite_scalar("anchor_error_bound", anchor_error_bound)
        if epsilon < 0:
            raise ValueError("anchor_error_bound must be nonnegative")

    parsed = {}
    for name in names:
        value = anchors.get(name)
        if value is None:
            continue
        coordinate = coordinate_array(f"anchors[{name!r}]", value, 1)
        if coordinate.shape != (2,):
            raise ValueError(f"anchors[{name!r}] must contain exactly two coordinates")
        parsed[name] = tuple(_fraction(value) for value in coordinate)

    error_bound_status = (
        "NOT_SUPPLIED_NOMINAL_UNCALIBRATED"
        if epsilon is None
        else "SUPPLIED_NOT_VALIDATED_NOT_ASSESSABLE"
    )
    result = {
        "method_version": "pferi.anatomical_anchor_coordinates.1",
        "status": "unavailable",
        "reason": None,
        "coordinates": None,
        "nominal_inside_anchor_triangle": None,
        "axis_length": None,
        "transverse_conditioning": None,
        "anchor_error_bound": epsilon,
        "error_bound_status": error_bound_status,
    }
    missing = [name for name in names if name not in parsed]
    if missing:
        result["reason"] = f"missing_anchor:{','.join(missing)}"
        return result

    withers = parsed["withers"]
    d = tuple(t - w for t, w in zip(parsed["tailbase"], withers))
    g = tuple(h - w for h, w in zip(parsed["throat"], withers))
    if d == (0, 0):
        result["reason"] = "coincident_axis"
        result["axis_length"] = 0.0
        return result

    dx, dy = (_fraction_float(value, "tailbase-withers axis component") for value in d)
    axis_length = math.hypot(dx, dy)
    if not math.isfinite(axis_length):
        raise ValueError("tailbase-withers axis length exceeds float64 limits")
    result["axis_length"] = axis_length

    determinant = d[0] * g[1] - d[1] * g[0]
    denominator = d[0] * d[0] + d[1] * d[1]
    if determinant == 0:
        result["reason"] = "collinear_orientation"
        result["transverse_conditioning"] = 0.0
        if epsilon is not None:
            result["error_bound_status"] = "SUPPLIED_NOT_VALIDATED_ORIENTATION_UNRESOLVED"
        return result

    transverse_conditioning = _fraction_float(
        abs(determinant) / denominator,
        "nominal normalized throat transverse offset",
    )
    result["transverse_conditioning"] = transverse_conditioning

    point_fractions = [tuple(_fraction(value) for value in point) for point in points]
    triangle_flags = []
    for point in point_fractions:
        q = tuple(value - origin for value, origin in zip(point, withers))
        beta = (q[0] * g[1] - q[1] * g[0]) / determinant
        gamma = (d[0] * q[1] - d[1] * q[0]) / determinant
        alpha = 1 - beta - gamma
        triangle_flags.append(alpha >= 0 and beta >= 0 and gamma >= 0)
    result["nominal_inside_anchor_triangle"] = triangle_flags

    if epsilon is not None:
        epsilon_fraction = _fraction(epsilon)
        error_bound = 2 * epsilon_fraction * (
            abs(d[0]) + abs(d[1]) + abs(g[0]) + abs(g[1])
        ) + 8 * epsilon_fraction * epsilon_fraction
        if abs(determinant) <= error_bound:
            result["reason"] = "orientation_unresolved"
            result["error_bound_status"] = "SUPPLIED_NOT_VALIDATED_ORIENTATION_UNRESOLVED"
            return result
        result["error_bound_status"] = "SUPPLIED_NOT_VALIDATED_ORIENTATION_RESOLVED"

    sign = 1 if determinant > 0 else -1
    transformed = []
    for index, point in enumerate(point_fractions):
        q = tuple(value - origin for value, origin in zip(point, withers))
        transformed.append([
            _fraction_float(
                (q[0] * d[0] + q[1] * d[1]) / denominator,
                f"transformed point {index} x coordinate",
            ),
            _fraction_float(
                sign * (d[0] * q[1] - d[1] * q[0]) / denominator,
                f"transformed point {index} y coordinate",
            ),
        ])
    result["coordinates"] = transformed
    result["status"] = "available"
    result["reason"] = None
    return result


def _outward_float(value, *, lower):
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise RuntimeError("certified bound exceeds float64 result limits") from exc
    if not np.isfinite(result):
        raise RuntimeError("certified bound exceeds float64 result limits")
    represented = Fraction.from_float(result)
    if (lower and represented > value) or (not lower and represented < value):
        result = float(np.nextafter(result, -np.inf if lower else np.inf))
        if not np.isfinite(result):
            raise RuntimeError("outward-rounded certified bound exceeds float64 result limits")
    return result


def _multipliers(result, count, label):
    try:
        values = np.asarray(result.ineqlin.marginals, dtype=np.float64)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{label} LP solver returned no valid inequality multipliers") from exc
    if values.shape != (count,) or not np.isfinite(values).all():
        raise RuntimeError(f"{label} LP solver returned invalid inequality multipliers")
    return [Fraction.from_float(max(0.0, -float(value))) for value in values]


def _feasible_candidate(candidate, edge_rows, edge_columns, row_capacity, col_capacity):
    plan = [max(Fraction(0), _fraction(value)) for value in candidate]
    row_sums = [Fraction(0) for _ in row_capacity]
    col_sums = [Fraction(0) for _ in col_capacity]
    for value, row, column in zip(plan, edge_rows, edge_columns):
        row_sums[row] += value
        col_sums[column] += value
    alpha = Fraction(1)
    for capacity, total in zip(row_capacity, row_sums):
        if total:
            alpha = min(alpha, capacity / total)
    for capacity, total in zip(col_capacity, col_sums):
        if total:
            alpha = min(alpha, capacity / total)
    return [alpha * value for value in plan]


def _lagrangian_lower(
    objective,
    edge_rows,
    edge_columns,
    capacities,
    row_capacity,
    col_capacity,
    row_multipliers,
    col_multipliers,
    *,
    reduced_cost=None,
    budget_multiplier=None,
    budget_limit=None,
):
    lower = -sum(
        (capacity * multiplier for capacity, multiplier in zip(row_capacity, row_multipliers)),
        Fraction(0),
    ) - sum(
        (capacity * multiplier for capacity, multiplier in zip(col_capacity, col_multipliers)),
        Fraction(0),
    )
    if budget_multiplier is not None:
        lower -= budget_limit * budget_multiplier
    for index, (row, column, box) in enumerate(zip(edge_rows, edge_columns, capacities)):
        coefficient = objective[index] + row_multipliers[row] + col_multipliers[column]
        if budget_multiplier is not None:
            coefficient += budget_multiplier * reduced_cost[index]
        lower += box * min(Fraction(0), coefficient)
    return lower


def _screened_problem_data(
    costs,
    support,
    row_capacity,
    col_capacity,
    rejection_cost,
    ambiguity_budget,
    screening_error_budget,
    *,
    exact_capacities=None,
):
    costs, support, row_capacity, col_capacity, rejection_cost, ambiguity_budget = (
        _validated_inputs(
            costs, support, row_capacity, col_capacity, rejection_cost, ambiguity_budget
        )
    )
    screening_error_budget = _finite_scalar(
        "screening_error_budget", screening_error_budget
    )
    if screening_error_budget < 0:
        raise ValueError("screening_error_budget must be nonnegative")

    rows, columns = costs.shape
    if exact_capacities is None:
        _, _, _, float_reduced_cost = _objective_data(
            costs, row_capacity, col_capacity, rejection_cost
        )
        exact_rows = [_fraction(value) for value in row_capacity]
        exact_columns = [_fraction(value) for value in col_capacity]
    else:
        exact_rows, exact_columns = exact_capacities
        with np.errstate(over="ignore", invalid="ignore"):
            twice_rejection_cost = 2.0 * rejection_cost
            float_reduced_cost = costs - twice_rejection_cost
        if not np.isfinite(twice_rejection_cost):
            raise ValueError("capacities or rejection cost exceed float64 objective limits")
        if not np.isfinite(float_reduced_cost).all():
            raise ValueError("reduced costs exceed float64 objective limits")
    exact_costs = [_fraction(value) for value in costs.ravel()]
    exact_support = [_fraction(value) for value in support.ravel()]
    exact_rejection = _fraction(rejection_cost)
    exact_budget = _fraction(ambiguity_budget)
    exact_screening_budget = _fraction(screening_error_budget)
    exact_reduced = [value - 2 * exact_rejection for value in exact_costs]

    retained = []
    dropped_positive = []
    for index, value in enumerate(exact_reduced):
        row, column = divmod(index, columns)
        if not exact_rows[row] or not exact_columns[column]:
            continue
        if value > 0 and (
            exact_budget == 0
            or (
                exact_screening_budget > 0
                and value * exact_screening_budget >= exact_budget
            )
        ):
            dropped_positive.append(index)
        else:
            retained.append(index)

    retained = np.asarray(retained, dtype=np.intp)
    edge_rows, edge_columns = np.divmod(retained, columns)
    exact_edge_rows = [int(value) for value in edge_rows]
    exact_edge_columns = [int(value) for value in edge_columns]
    edge_costs = [exact_reduced[index] for index in retained]
    edge_support = [exact_support[index] for index in retained]
    edge_boxes = [
        min(exact_rows[row], exact_columns[column])
        for row, column in zip(exact_edge_rows, exact_edge_columns)
    ]
    exact_eta = exact_budget * max(
        (exact_support[index] / exact_reduced[index] for index in dropped_positive),
        default=Fraction(0),
    )
    max_mass = min(sum(exact_rows, Fraction(0)), sum(exact_columns, Fraction(0)))
    exact_constant = exact_rejection * (
        sum(exact_rows, Fraction(0)) + sum(exact_columns, Fraction(0))
    )
    retained_mask = np.zeros(costs.size, dtype=bool)
    retained_mask[retained] = True

    return {
        "costs": costs,
        "support": support,
        "row_capacity": row_capacity,
        "col_capacity": col_capacity,
        "ambiguity_budget": ambiguity_budget,
        "screening_error_budget": screening_error_budget,
        "rows": rows,
        "columns": columns,
        "float_reduced_cost": float_reduced_cost,
        "exact_rows": exact_rows,
        "exact_columns": exact_columns,
        "exact_budget": exact_budget,
        "retained": retained,
        "retained_mask": retained_mask.reshape(costs.shape),
        "edge_rows": exact_edge_rows,
        "edge_columns": exact_edge_columns,
        "edge_costs": edge_costs,
        "edge_support": edge_support,
        "edge_boxes": edge_boxes,
        "eta": exact_eta,
        "max_mass": max_mass,
        "constant": exact_constant,
    }


def _screened_region_allocation_problem_data(
    costs,
    row_region_fraction,
    col_region_fraction,
    row_capacity,
    col_capacity,
    rejection_cost,
    ambiguity_budget,
    screening_error_budget,
):
    costs = _float_array("costs", costs, 2)
    row_region_fraction = _float_array("row_region_fraction", row_region_fraction, 1)
    col_region_fraction = _float_array("col_region_fraction", col_region_fraction, 1)
    costs, _, row_capacity, col_capacity, rejection_cost, ambiguity_budget = (
        _validated_inputs(
            costs,
            np.zeros(costs.shape, dtype=np.float64),
            row_capacity,
            col_capacity,
            rejection_cost,
            ambiguity_budget,
        )
    )
    _objective_data(costs, row_capacity, col_capacity, rejection_cost)
    if row_region_fraction.shape != row_capacity.shape:
        raise ValueError("row_region_fraction length must match the number of cost rows")
    if col_region_fraction.shape != col_capacity.shape:
        raise ValueError("col_region_fraction length must match the number of cost columns")
    if np.any((row_region_fraction < 0) | (row_region_fraction > 1)):
        raise ValueError("row_region_fraction values must lie in [0, 1]")
    if np.any((col_region_fraction < 0) | (col_region_fraction > 1)):
        raise ValueError("col_region_fraction values must lie in [0, 1]")

    exact_rows = []
    for capacity, fraction in zip(row_capacity, row_region_fraction):
        exact_capacity, exact_fraction = _fraction(capacity), _fraction(fraction)
        exact_rows.extend(
            (exact_capacity * (1 - exact_fraction), exact_capacity * exact_fraction)
        )
    exact_columns = []
    for capacity, fraction in zip(col_capacity, col_region_fraction):
        exact_capacity, exact_fraction = _fraction(capacity), _fraction(fraction)
        exact_columns.extend(
            (exact_capacity * (1 - exact_fraction), exact_capacity * exact_fraction)
        )

    child_costs = np.repeat(np.repeat(costs, 2, axis=0), 2, axis=1)
    child_support = np.zeros(child_costs.shape, dtype=np.float64)
    child_support[1::2, 1::2] = 1.0
    return _screened_problem_data(
        child_costs,
        child_support,
        [float(value) for value in exact_rows],
        [float(value) for value in exact_columns],
        rejection_cost,
        ambiguity_budget,
        screening_error_budget,
        exact_capacities=(exact_rows, exact_columns),
    )


def _screened_plan_cost(problem, primal_plan):
    primal_cost = sum(
        (cost * mass for cost, mass in zip(problem["edge_costs"], primal_plan)),
        Fraction(0),
    )
    beta = primal_cost + problem["exact_budget"]
    try:
        float_beta = float(beta)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            "feasible cost bound plus ambiguity_budget exceeds float64 limits"
        ) from exc
    if not np.isfinite(float_beta):
        raise ValueError("feasible cost bound plus ambiguity_budget exceeds float64 limits")
    return primal_cost, beta


def _screened_certificate_data(
    problem, primal_plan, cost_multipliers, lower_multipliers, upper_multipliers
):
    edge_rows = problem["edge_rows"]
    edge_columns = problem["edge_columns"]
    edge_costs = problem["edge_costs"]
    edge_support = problem["edge_support"]
    edge_boxes = problem["edge_boxes"]
    exact_rows = problem["exact_rows"]
    exact_columns = problem["exact_columns"]
    if problem["retained"].size:
        primal_cost, beta = _screened_plan_cost(problem, primal_plan)

        base_lower = _lagrangian_lower(
            edge_costs,
            edge_rows,
            edge_columns,
            edge_boxes,
            exact_rows,
            exact_columns,
            cost_multipliers[: problem["rows"]],
            cost_multipliers[problem["rows"] :],
        )
        lower_lagrangian = _lagrangian_lower(
            edge_support,
            edge_rows,
            edge_columns,
            edge_boxes,
            exact_rows,
            exact_columns,
            lower_multipliers[: problem["rows"]],
            lower_multipliers[problem["rows"] : problem["rows"] + problem["columns"]],
            reduced_cost=edge_costs,
            budget_multiplier=lower_multipliers[-1],
            budget_limit=beta,
        )
        upper_lagrangian = _lagrangian_lower(
            [-value for value in edge_support],
            edge_rows,
            edge_columns,
            edge_boxes,
            exact_rows,
            exact_columns,
            upper_multipliers[: problem["rows"]],
            upper_multipliers[problem["rows"] : problem["rows"] + problem["columns"]],
            reduced_cost=edge_costs,
            budget_multiplier=upper_multipliers[-1],
            budget_limit=beta,
        )
        exact_lower = max(Fraction(0), lower_lagrangian)
        exact_upper = min(problem["max_mass"], -upper_lagrangian + problem["eta"])
    else:
        primal_cost = base_lower = Fraction(0)
        exact_lower = Fraction(0)
        exact_upper = min(problem["max_mass"], problem["eta"])

    cost_lower = problem["constant"] + base_lower
    cost_upper = problem["constant"] + primal_cost
    cost_gap = primal_cost - base_lower
    if primal_cost < base_lower:
        raise RuntimeError("exact cost certificate contradicts its feasible candidate")
    if cost_gap < 0:
        raise RuntimeError("exact cost certificate has negative optimality gap")
    if exact_lower > exact_upper:
        raise RuntimeError("exact support certificate has lower bound above upper bound")

    exact_certificate = {
        "lower": f"{exact_lower.numerator}/{exact_lower.denominator}",
        "upper": f"{exact_upper.numerator}/{exact_upper.denominator}",
        "screening_error_bound": f"{problem['eta'].numerator}/{problem['eta'].denominator}",
        "cost_lower_bound": f"{cost_lower.numerator}/{cost_lower.denominator}",
        "cost_upper_bound": f"{cost_upper.numerator}/{cost_upper.denominator}",
        "cost_optimality_gap": f"{cost_gap.numerator}/{cost_gap.denominator}",
    }
    return {
        "exact_certificate": exact_certificate,
        "lower": _outward_float(exact_lower, lower=True),
        "upper": _outward_float(exact_upper, lower=False),
        "screening_error_bound": _outward_float(problem["eta"], lower=False),
        "cost_lower_bound": _outward_float(cost_lower, lower=True),
        "cost_upper_bound": _outward_float(cost_upper, lower=False),
        "cost_optimality_gap": _outward_float(cost_gap, lower=False),
    }


def _parse_fraction_string(value, label):
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a rational string")
    if not re.fullmatch(r"(?:0|-?[1-9][0-9]*)/[1-9][0-9]*", value):
        raise ValueError(f"{label} must be a canonical finite rational string")
    numerator, denominator = value.split("/")
    result = Fraction(int(numerator), int(denominator))
    if f"{result.numerator}/{result.denominator}" != value:
        raise ValueError(f"{label} must be reduced and canonical")
    return result


def _witness_vector(witness, key, expected_length):
    values = witness[key]
    if not isinstance(values, list):
        raise TypeError(f"witness {key} must be a list of rational strings")
    if len(values) != expected_length:
        raise ValueError(f"witness {key} must contain {expected_length} values")
    parsed = [
        _parse_fraction_string(value, f"witness {key}[{i}]")
        for i, value in enumerate(values)
    ]
    if any(value < 0 for value in parsed):
        raise ValueError(f"witness {key} values must be nonnegative")
    return parsed


def _fraction_strings(values):
    return [f"{value.numerator}/{value.denominator}" for value in values]


_QUERY_GAP_SCHEMA = "pferi.partial_transport_query_gaps.1"


def _query_gap_problem(costs, support, row_capacity, col_capacity, rejection_cost):
    costs, support, row_capacity, col_capacity, rejection_cost, _ = _validated_inputs(
        costs, support, row_capacity, col_capacity, rejection_cost, 0.0
    )
    _, _, _, float_reduced_cost = _objective_data(
        costs, row_capacity, col_capacity, rejection_cost
    )
    rows, columns = costs.shape
    exact_rows = [_fraction(value) for value in row_capacity]
    exact_columns = [_fraction(value) for value in col_capacity]
    exact_rejection = _fraction(rejection_cost)
    exact_reduced_cost = [
        _fraction(value) - 2 * exact_rejection for value in costs.ravel()
    ]
    exact_support = [_fraction(value) for value in support.ravel()]
    edge_rows, edge_columns = np.divmod(np.arange(costs.size), columns)
    edge_rows = [int(value) for value in edge_rows]
    edge_columns = [int(value) for value in edge_columns]
    return {
        "costs": costs,
        "support": support,
        "row_capacity": row_capacity,
        "col_capacity": col_capacity,
        "float_reduced_cost": float_reduced_cost.ravel(),
        "rows": rows,
        "columns": columns,
        "exact_rows": exact_rows,
        "exact_columns": exact_columns,
        "exact_rejection": exact_rejection,
        "exact_reduced_cost": exact_reduced_cost,
        "exact_support": exact_support,
        "edge_rows": edge_rows,
        "edge_columns": edge_columns,
        "edge_boxes": [
            min(exact_rows[row], exact_columns[column])
            for row, column in zip(edge_rows, edge_columns)
        ],
        "constant": exact_rejection * (
            sum(exact_rows, Fraction(0)) + sum(exact_columns, Fraction(0))
        ),
        "max_mass": min(
            sum(exact_rows, Fraction(0)), sum(exact_columns, Fraction(0))
        ),
    }


def _query_gap_solve(problem, label, objective, *, query=None, limit=None):
    rows, columns = problem["rows"], problem["columns"]
    matrix = _capacity_matrix(problem["costs"].shape)
    limits = np.concatenate((problem["row_capacity"], problem["col_capacity"]))
    if query is not None:
        float_query = np.asarray([float(value) for value in query], dtype=np.float64)
        matrix = vstack((matrix, csr_matrix(float_query.reshape(1, -1))), format="csr")
        limits = np.concatenate((limits, [float(limit)]))
    result = _solve(label, objective, matrix, limits)
    plan = _feasible_candidate(
        result.x,
        problem["edge_rows"],
        problem["edge_columns"],
        problem["exact_rows"],
        problem["exact_columns"],
    )
    multipliers = _multipliers(result, rows + columns + int(query is not None), label)
    return plan, multipliers[:rows], multipliers[rows:rows + columns], (
        multipliers[-1] if query is not None else None
    )


def _query_gap_certificate(problem, objective, plan, row_multipliers, col_multipliers,
                           *, query=None, limit=None, query_multiplier=None):
    lower = _lagrangian_lower(
        objective,
        problem["edge_rows"],
        problem["edge_columns"],
        problem["edge_boxes"],
        problem["exact_rows"],
        problem["exact_columns"],
        row_multipliers,
        col_multipliers,
        reduced_cost=query,
        budget_multiplier=query_multiplier,
        budget_limit=limit,
    )
    upper = sum(
        (coefficient * mass for coefficient, mass in zip(objective, plan)), Fraction(0)
    )
    if lower > upper:
        raise RuntimeError("query-gap LP certificate contradicts its feasible candidate")
    return {
        "primal_plan": _fraction_strings(plan),
        "row_multipliers": _fraction_strings(row_multipliers),
        "col_multipliers": _fraction_strings(col_multipliers),
        "query_multiplier": (
            None if query_multiplier is None else _fraction_strings([query_multiplier])[0]
        ),
        "objective_lower_exact": _fraction_strings([lower])[0],
        "objective_upper_exact": _fraction_strings([upper])[0],
        "objective_lower": _outward_float(lower, lower=True),
        "objective_upper": _outward_float(upper, lower=False),
    }


def _query_gap_plan(problem, certificate):
    return _witness_vector(certificate, "primal_plan", len(problem["edge_rows"]))


def _query_gap_support_bounds(problem, certificate):
    plan = _query_gap_plan(problem, certificate)
    witness = sum(
        (weight * mass for weight, mass in zip(problem["exact_support"], plan)),
        Fraction(0),
    )
    lower_objective = _parse_fraction_string(
        certificate["objective_lower_exact"], "maximum query objective lower bound"
    )
    upper = min(problem["max_mass"], -lower_objective)
    if upper < witness:
        raise RuntimeError("maximum-query support certificate contradicts its feasible candidate")
    return witness, upper


def _query_gap_result(problem, threshold, base, maximum_query, down, up):
    base_lower = problem["constant"] + _parse_fraction_string(
        base["objective_lower_exact"], "base objective lower bound"
    )
    base_upper = problem["constant"] + _parse_fraction_string(
        base["objective_upper_exact"], "base objective upper bound"
    )
    if base_lower > base_upper:
        raise RuntimeError("base cost certificate has an inverted interval")
    support_lower, support_upper = _query_gap_support_bounds(problem, maximum_query)
    base_cost = {
        "lower_exact": _fraction_strings([base_lower])[0],
        "upper_exact": _fraction_strings([base_upper])[0],
        "lower": _outward_float(base_lower, lower=True),
        "upper": _outward_float(base_upper, lower=False),
    }
    max_support = {
        "lower_exact": _fraction_strings([support_lower])[0],
        "upper_exact": _fraction_strings([support_upper])[0],
        "witness_exact": _fraction_strings([support_lower])[0],
        "lower": _outward_float(support_lower, lower=True),
        "upper": _outward_float(support_upper, lower=False),
    }

    def event(status, certificate):
        if status != "FINITE":
            return {
                "status": status,
                "infinite": status == "INFEASIBLE",
                "value": None,
                "gap": None,
            }
        event_lower = problem["constant"] + _parse_fraction_string(
            certificate["objective_lower_exact"], "event objective lower bound"
        )
        event_upper = problem["constant"] + _parse_fraction_string(
            certificate["objective_upper_exact"], "event objective upper bound"
        )
        gap_lower = max(Fraction(0), event_lower - base_upper)
        gap_upper = event_upper - base_lower
        if gap_lower > gap_upper:
            raise RuntimeError("query crossing gap certificate is inconsistent")
        return {
            "status": status,
            "infinite": False,
            "value": None,
            "gap": {
                "lower_exact": _fraction_strings([gap_lower])[0],
                "upper_exact": _fraction_strings([gap_upper])[0],
                "lower": _outward_float(gap_lower, lower=True),
                "upper": _outward_float(gap_upper, lower=False),
            },
        }

    down_status = "INFEASIBLE" if threshold < 0 else "FINITE"
    if (down is None) != (down_status == "INFEASIBLE"):
        raise RuntimeError("downward query status does not match its threshold")
    if threshold > support_upper:
        up_status = "INFEASIBLE"
    elif threshold > support_lower:
        up_status = "UNKNOWN_FEASIBILITY"
    else:
        up_status = "FINITE"
    if (up is None) != (up_status != "FINITE"):
        raise RuntimeError("upward query status does not match its support certificate")

    return {
        "schema_version": _QUERY_GAP_SCHEMA,
        "threshold": float(threshold),
        "threshold_exact": _fraction_strings([threshold])[0],
        "minimum_cost": base_cost,
        "maximum_query_support": max_support,
        "down": event(down_status, down),
        "up": event(up_status, up),
        "certificates": {
            "base": base,
            "maximum_query": maximum_query,
            "down": down,
            "up": up,
        },
    }


def partial_transport_query_gaps(
    costs,
    support,
    row_capacity,
    col_capacity,
    *,
    rejection_cost,
    threshold,
):
    """Certify outer costs for downward and upward partial-transport query crossings."""
    problem = _query_gap_problem(
        costs, support, row_capacity, col_capacity, rejection_cost
    )
    threshold = _fraction(_finite_scalar("threshold", threshold))
    base_plan, base_rows, base_columns, _ = _query_gap_solve(
        problem, "query-gap-base-cost", problem["float_reduced_cost"]
    )
    base = _query_gap_certificate(
        problem,
        problem["exact_reduced_cost"],
        base_plan,
        base_rows,
        base_columns,
    )
    float_support = problem["support"].ravel()
    maximum_plan, maximum_rows, maximum_columns, _ = _query_gap_solve(
        problem, "query-gap-maximum-support", -float_support
    )
    maximum_query = _query_gap_certificate(
        problem,
        [-value for value in problem["exact_support"]],
        maximum_plan,
        maximum_rows,
        maximum_columns,
    )
    support_witness, support_upper = _query_gap_support_bounds(problem, maximum_query)

    down = None
    if threshold >= 0:
        down_plan, down_rows, down_columns, down_multiplier = _query_gap_solve(
            problem,
            "query-gap-downward-event",
            problem["float_reduced_cost"],
            query=problem["exact_support"],
            limit=threshold,
        )
        down_support = sum(
            (weight * mass for weight, mass in zip(problem["exact_support"], down_plan)),
            Fraction(0),
        )
        if down_support > threshold:
            down_plan = [mass * threshold / down_support for mass in down_plan]
        down = _query_gap_certificate(
            problem,
            problem["exact_reduced_cost"],
            down_plan,
            down_rows,
            down_columns,
            query=problem["exact_support"],
            limit=threshold,
            query_multiplier=down_multiplier,
        )

    up = None
    if threshold <= support_witness:
        signed_support = [-value for value in problem["exact_support"]]
        up_plan, up_rows, up_columns, up_multiplier = _query_gap_solve(
            problem,
            "query-gap-upward-event",
            problem["float_reduced_cost"],
            query=signed_support,
            limit=-threshold,
        )
        up_support = sum(
            (weight * mass for weight, mass in zip(problem["exact_support"], up_plan)),
            Fraction(0),
        )
        if up_support < threshold:
            if support_witness < threshold:
                raise RuntimeError("maximum-query witness does not establish upward feasibility")
            alpha = (threshold - up_support) / (support_witness - up_support)
            maximum_plan = _query_gap_plan(problem, maximum_query)
            up_plan = [
                (1 - alpha) * mass + alpha * maximum_mass
                for mass, maximum_mass in zip(up_plan, maximum_plan)
            ]
        up = _query_gap_certificate(
            problem,
            problem["exact_reduced_cost"],
            up_plan,
            up_rows,
            up_columns,
            query=signed_support,
            limit=-threshold,
            query_multiplier=up_multiplier,
        )

    return _query_gap_result(problem, threshold, base, maximum_query, down, up)


def _query_gap_verify_certificate(problem, certificate, objective, *, query=None, limit=None):
    if not isinstance(certificate, Mapping):
        raise TypeError("query-gap certificate must be a mapping")
    expected_keys = {
        "primal_plan", "row_multipliers", "col_multipliers", "query_multiplier",
        "objective_lower_exact", "objective_upper_exact", "objective_lower", "objective_upper",
    }
    if set(certificate) != expected_keys:
        raise ValueError("query-gap certificate fields do not match schema")
    plan = _witness_vector(certificate, "primal_plan", len(problem["edge_rows"]))
    row_multipliers = _witness_vector(certificate, "row_multipliers", problem["rows"])
    col_multipliers = _witness_vector(certificate, "col_multipliers", problem["columns"])
    raw_query_multiplier = certificate["query_multiplier"]
    if query is None:
        if raw_query_multiplier is not None:
            raise ValueError("unconstrained query-gap certificate must have no query multiplier")
        query_multiplier = None
    else:
        query_multiplier = _parse_fraction_string(
            raw_query_multiplier, "query-gap certificate query_multiplier"
        )
        if query_multiplier < 0:
            raise ValueError("query-gap certificate query_multiplier must be nonnegative")

    row_sums = [Fraction(0) for _ in problem["exact_rows"]]
    col_sums = [Fraction(0) for _ in problem["exact_columns"]]
    for mass, row, column in zip(plan, problem["edge_rows"], problem["edge_columns"]):
        row_sums[row] += mass
        col_sums[column] += mass
    if any(total > cap for total, cap in zip(row_sums, problem["exact_rows"])):
        raise ValueError("query-gap certificate primal plan exceeds a row capacity")
    if any(total > cap for total, cap in zip(col_sums, problem["exact_columns"])):
        raise ValueError("query-gap certificate primal plan exceeds a column capacity")
    if query is not None and sum(
        (coefficient * mass for coefficient, mass in zip(query, plan)), Fraction(0)
    ) > limit:
        raise ValueError("query-gap certificate primal plan violates its query constraint")

    try:
        expected = _query_gap_certificate(
            problem,
            objective,
            plan,
            row_multipliers,
            col_multipliers,
            query=query,
            limit=limit,
            query_multiplier=query_multiplier,
        )
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid query-gap certificate: {exc}") from exc
    for key in ("primal_plan", "row_multipliers", "col_multipliers", "query_multiplier",
                "objective_lower_exact", "objective_upper_exact"):
        if certificate[key] != expected[key]:
            raise ValueError(f"query-gap certificate {key} is inconsistent with its witness")
    for key in ("objective_lower", "objective_upper"):
        actual = _finite_scalar(f"query-gap certificate {key}", certificate[key])
        if actual != expected[key]:
            raise ValueError(f"query-gap certificate {key} is inconsistent with its witness")
    return expected


def _query_gap_match(actual, expected, label):
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or set(actual) != set(expected):
            raise ValueError(f"{label} fields are incomplete or unexpected")
        for key, value in expected.items():
            _query_gap_match(actual[key], value, f"{label} {key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{label} has the wrong vector shape")
        for index, (value, expected_value) in enumerate(zip(actual, expected)):
            _query_gap_match(value, expected_value, f"{label}[{index}]")
    elif isinstance(expected, float):
        if _finite_scalar(label, actual) != expected:
            raise ValueError(f"{label} is inconsistent with its witnesses")
    elif expected is None:
        if actual is not None:
            raise ValueError(f"{label} must be null")
    elif isinstance(expected, bool):
        if not isinstance(actual, (bool, np.bool_)) or bool(actual) != expected:
            raise ValueError(f"{label} is inconsistent with its witnesses")
    elif not isinstance(actual, type(expected)) or actual != expected:
        raise ValueError(f"{label} is inconsistent with its witnesses")


def verify_partial_transport_query_gaps(
    result,
    costs,
    support,
    row_capacity,
    col_capacity,
    *,
    rejection_cost,
    threshold,
):
    """Verify rational query-crossing witnesses without invoking an LP solver."""
    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping")
    problem = _query_gap_problem(
        costs, support, row_capacity, col_capacity, rejection_cost
    )
    threshold = _fraction(_finite_scalar("threshold", threshold))
    certificates = result.get("certificates")
    if not isinstance(certificates, Mapping) or set(certificates) != {
        "base", "maximum_query", "down", "up"
    }:
        raise ValueError("result certificates are incomplete or unexpected")
    base = _query_gap_verify_certificate(
        problem, certificates["base"], problem["exact_reduced_cost"]
    )
    maximum_query = _query_gap_verify_certificate(
        problem,
        certificates["maximum_query"],
        [-value for value in problem["exact_support"]],
    )
    try:
        support_witness, support_upper = _query_gap_support_bounds(problem, maximum_query)
    except RuntimeError as exc:
        raise ValueError(f"invalid maximum-query certificate: {exc}") from exc

    down = None
    raw_down = certificates["down"]
    if threshold >= 0:
        down = _query_gap_verify_certificate(
            problem,
            raw_down,
            problem["exact_reduced_cost"],
            query=problem["exact_support"],
            limit=threshold,
        )
    elif raw_down is not None:
        raise ValueError("infeasible downward query must not include an event certificate")

    up = None
    raw_up = certificates["up"]
    if threshold <= support_witness:
        up = _query_gap_verify_certificate(
            problem,
            raw_up,
            problem["exact_reduced_cost"],
            query=[-value for value in problem["exact_support"]],
            limit=-threshold,
        )
    elif threshold <= support_upper:
        if raw_up is not None:
            raise ValueError("unresolved upward feasibility must not include an event certificate")
    elif raw_up is not None:
        raise ValueError("infeasible upward query must not include an event certificate")

    try:
        expected = _query_gap_result(problem, threshold, base, maximum_query, down, up)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid query-gap result: {exc}") from exc
    _query_gap_match(result, expected, "result")
    return True


def transpose_partial_transport_query_gaps(result, shape):
    """Transpose a query-gap result's lossless witnesses for an endpoint swap."""
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 2
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or value <= 0
            for value in shape
        )
    ):
        raise ValueError("shape must contain two positive integers")
    rows, columns = map(int, shape)
    transposed = deepcopy(result)
    for name in ("base", "maximum_query", "down", "up"):
        certificate = transposed["certificates"][name]
        if certificate is None:
            continue
        plan = certificate["primal_plan"]
        row_multipliers = certificate["row_multipliers"]
        col_multipliers = certificate["col_multipliers"]
        if (
            not isinstance(plan, list)
            or len(plan) != rows * columns
            or not isinstance(row_multipliers, list)
            or len(row_multipliers) != rows
            or not isinstance(col_multipliers, list)
            or len(col_multipliers) != columns
        ):
            raise ValueError(f"{name} certificate dimensions do not match shape")
        certificate["primal_plan"] = [
            plan[row * columns + column]
            for column in range(columns)
            for row in range(rows)
        ]
        certificate["row_multipliers"] = col_multipliers
        certificate["col_multipliers"] = row_multipliers
    return transposed


def partial_transport_evidence(
    costs,
    support,
    row_capacity,
    col_capacity,
    *,
    rejection_cost,
    ambiguity_budget,
):
    """Return the support interval across near-optimal partial transport plans.

    LP values and plans use float64. Inputs or derived objectives outside that
    numeric range are rejected instead of normalized or repaired.
    """
    costs, support, row_capacity, col_capacity, rejection_cost, ambiguity_budget = (
        _validated_inputs(
            costs, support, row_capacity, col_capacity, rejection_cost, ambiguity_budget
        )
    )
    row_total, col_total, constant, reduced_cost = _objective_data(
        costs, row_capacity, col_capacity, rejection_cost
    )
    capacity_matrix = _capacity_matrix(costs.shape)
    capacity_limits = np.concatenate((row_capacity, col_capacity))
    reduced_flat = reduced_cost.ravel()

    optimum = _solve("minimum-cost", reduced_flat, capacity_matrix, capacity_limits)
    budget_limit = float(optimum.fun) + ambiguity_budget
    if not np.isfinite(budget_limit):
        raise ValueError("optimal cost plus ambiguity_budget exceeds float64 limits")
    represented_budget = budget_limit - float(optimum.fun)
    if ambiguity_budget > 0 and (
        represented_budget <= 0
        or abs(represented_budget - ambiguity_budget) > _LP_FEASIBILITY_TOLERANCE
    ):
        raise ValueError("ambiguity_budget cannot be represented at the optimal cost within LP tolerance")
    near_optimal_matrix = vstack(
        (capacity_matrix, csr_matrix(reduced_flat.reshape(1, -1))), format="csr"
    )
    near_optimal_limits = np.concatenate((capacity_limits, [budget_limit]))

    support_flat = support.ravel()
    lower_result = _solve(
        "minimum-support", support_flat, near_optimal_matrix, near_optimal_limits
    )
    upper_result = _solve(
        "maximum-support", -support_flat, near_optimal_matrix, near_optimal_limits
    )

    minimum_cost = constant + float(optimum.fun)
    if not np.isfinite(minimum_cost):
        raise RuntimeError("minimum-cost objective exceeds float64 result limits")
    return {
        "minimum_cost": minimum_cost,
        "optimal_plan": optimum.x.reshape(costs.shape),
        "support_at_optimum": float(np.dot(support_flat, optimum.x)),
        "lower": float(lower_result.fun),
        "upper": -float(upper_result.fun),
        "lower_plan": lower_result.x.reshape(costs.shape),
        "upper_plan": upper_result.x.reshape(costs.shape),
        "maximum_transport_mass": float(min(row_total, col_total)),
    }


def screened_partial_transport_evidence(
    costs,
    support,
    row_capacity,
    col_capacity,
    *,
    rejection_cost,
    ambiguity_budget,
    screening_error_budget,
):
    """Return outward support bounds and an exact-rational certificate."""
    return _screened_partial_transport_for_problem(
        _screened_problem_data(
            costs,
            support,
            row_capacity,
            col_capacity,
            rejection_cost,
            ambiguity_budget,
            screening_error_budget,
        )
    )


def _screened_partial_transport_for_problem(problem):
    retained = problem["retained"]
    if retained.size:
        costs = problem["costs"]
        support = problem["support"]
        row_capacity = problem["row_capacity"]
        col_capacity = problem["col_capacity"]
        rows, columns = problem["rows"], problem["columns"]
        capacity_matrix = _capacity_matrix(costs.shape, retained)
        capacity_limits = np.concatenate((row_capacity, col_capacity))
        float_edge_costs = problem["float_reduced_cost"].ravel()[retained]
        cost_result = _solve(
            "minimum-cost", float_edge_costs, capacity_matrix, capacity_limits
        )
        primal_plan = _feasible_candidate(
            cost_result.x,
            problem["edge_rows"],
            problem["edge_columns"],
            problem["exact_rows"],
            problem["exact_columns"],
        )
        _, beta = _screened_plan_cost(problem, primal_plan)
        cost_multipliers = _multipliers(cost_result, rows + columns, "minimum-cost")

        near_optimal_matrix = vstack(
            (capacity_matrix, csr_matrix(float_edge_costs.reshape(1, -1))),
            format="csr",
        )
        near_optimal_limits = np.concatenate((capacity_limits, [float(beta)]))
        lower_result = _solve(
            "minimum-support",
            support.ravel()[retained],
            near_optimal_matrix,
            near_optimal_limits,
        )
        upper_result = _solve(
            "maximum-support",
            -support.ravel()[retained],
            near_optimal_matrix,
            near_optimal_limits,
        )
        lower_multipliers = _multipliers(
            lower_result, rows + columns + 1, "minimum-support"
        )
        upper_multipliers = _multipliers(
            upper_result, rows + columns + 1, "maximum-support"
        )
        lp_calls = 3
    else:
        primal_plan = []
        cost_multipliers = lower_multipliers = upper_multipliers = []
        lp_calls = 0

    certificate = _screened_certificate_data(
        problem, primal_plan, cost_multipliers, lower_multipliers, upper_multipliers
    )
    return {
        **certificate,
        "screening_error_budget": problem["screening_error_budget"],
        "retained_edges": int(retained.size),
        "total_edges": int(problem["costs"].size),
        "retained_mask": problem["retained_mask"],
        "lp_calls": lp_calls,
        "witness": {
            "schema_version": "pferi.screened_transport_witness.1",
            "primal_plan": _fraction_strings(primal_plan),
            "cost_multipliers": _fraction_strings(cost_multipliers),
            "lower_multipliers": _fraction_strings(lower_multipliers),
            "upper_multipliers": _fraction_strings(upper_multipliers),
        },
    }


def screened_region_allocation_evidence(
    costs,
    row_region_fraction,
    col_region_fraction,
    row_capacity,
    col_capacity,
    *,
    rejection_cost,
    ambiguity_budget,
    screening_error_budget,
):
    """Bound regional allocation by splitting each coarse cell into two children.

    Children are ordered nonregion then region within each coarse cell. Every child
    edge inherits its coarse cost; only region-to-region edges have support one.
    Child capacities use exact rational products of the validated float64 inputs;
    the LP receives their float64 conversions, while the certificate uses the exact
    splits. The result bounds region-to-region allocation mass and encloses the
    exact-fraction product-query interval; its independently rounded float64 outer
    product can differ by rounding. The retained mask has shape (2n, 2m), and witness
    plan entries follow its row-major retained-edge order.
    """
    problem = _screened_region_allocation_problem_data(
        costs,
        row_region_fraction,
        col_region_fraction,
        row_capacity,
        col_capacity,
        rejection_cost,
        ambiguity_budget,
        screening_error_budget,
    )
    return _screened_partial_transport_for_problem(problem)


def region_capacity_envelope(
    row_capacity,
    col_capacity,
    row_region_fraction,
    col_region_fraction,
    *,
    transport_mass_lower,
    transport_mass_upper,
):
    """Bound regional mass under a full-bipartite upper-marginal coupling.

    Validated float64 inputs are combined as exact fractions and bounds round
    outward. Requires 0 <= lower <= upper <= min(exact capacity totals), rejecting
    infeasible intervals. Reads no costs and makes no anatomical guarantee.
    """
    row_capacity = _float_array("row_capacity", row_capacity, 1)
    col_capacity = _float_array("col_capacity", col_capacity, 1)
    row_region_fraction = _float_array(
        "row_region_fraction", row_region_fraction, 1
    )
    col_region_fraction = _float_array(
        "col_region_fraction", col_region_fraction, 1
    )
    if not row_capacity.size or not col_capacity.size:
        raise ValueError("capacity arrays must be nonempty")
    if row_region_fraction.shape != row_capacity.shape:
        raise ValueError("row_region_fraction length must match row_capacity")
    if col_region_fraction.shape != col_capacity.shape:
        raise ValueError("col_region_fraction length must match col_capacity")
    if np.any(row_capacity < 0) or np.any(col_capacity < 0):
        raise ValueError("capacities must be nonnegative")
    if np.any((row_region_fraction < 0) | (row_region_fraction > 1)):
        raise ValueError("row_region_fraction values must lie in [0, 1]")
    if np.any((col_region_fraction < 0) | (col_region_fraction > 1)):
        raise ValueError("col_region_fraction values must lie in [0, 1]")

    row_total = sum((_fraction(value) for value in row_capacity), Fraction(0))
    col_total = sum((_fraction(value) for value in col_capacity), Fraction(0))
    row_region = sum(
        (
            _fraction(capacity) * _fraction(fraction)
            for capacity, fraction in zip(row_capacity, row_region_fraction)
        ),
        Fraction(0),
    )
    col_region = sum(
        (
            _fraction(capacity) * _fraction(fraction)
            for capacity, fraction in zip(col_capacity, col_region_fraction)
        ),
        Fraction(0),
    )

    mass_lower = _fraction(_finite_scalar("transport_mass_lower", transport_mass_lower))
    mass_upper = _fraction(_finite_scalar("transport_mass_upper", transport_mass_upper))
    if mass_lower < 0:
        raise ValueError("transport_mass_lower must be nonnegative")
    if mass_lower > mass_upper:
        raise ValueError("transport_mass_lower must not exceed transport_mass_upper")
    if mass_upper > min(row_total, col_total):
        raise ValueError("transport_mass_upper exceeds the exact capacity limit")

    exact_lower = max(
        Fraction(0), mass_lower - (row_total - row_region) - (col_total - col_region)
    )
    exact_upper = min(mass_upper, row_region, col_region)
    exact_bounds = _fraction_strings([exact_lower, exact_upper])
    return {
        "lower": _outward_float(exact_lower, lower=True),
        "upper": _outward_float(exact_upper, lower=False),
        "exact_bounds": {
            "lower": exact_bounds[0],
            "upper": exact_bounds[1],
        },
    }


def verify_screened_partial_transport_evidence(
    result,
    costs,
    support,
    row_capacity,
    col_capacity,
    *,
    rejection_cost,
    ambiguity_budget,
    screening_error_budget,
):
    """Verify a screened result's rational witness without running an LP solver.

    This checks mathematical consistency for the supplied coefficients. It does not
    attest solver history or provenance and shares certificate math with the producer.
    """
    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping")
    problem = _screened_problem_data(
        costs,
        support,
        row_capacity,
        col_capacity,
        rejection_cost,
        ambiguity_budget,
        screening_error_budget,
    )
    return _verify_screened_partial_transport_for_problem(result, problem)


def coarse_landmark_cost_diagnostic(costs, grid_a, grid_b, landmark_cells):
    """Rank observed cell pairs against saved costs and normalized cell positions."""
    costs = _float_array("costs", costs, 2)
    if not costs.shape[0] or not costs.shape[1]:
        raise ValueError("costs must be nonempty")
    if np.any(costs < 0):
        raise ValueError("costs must be nonnegative")

    def grid_centers(grid, name, cell_count):
        if not isinstance(grid, Mapping):
            raise TypeError(f"{name} must be a native region grid mapping")
        native_size = grid.get("native_size")
        if not isinstance(native_size, (list, tuple, np.ndarray)) or len(native_size) != 2:
            raise ValueError(f"{name} native_size must contain width and height")
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
               for value in native_size):
            raise TypeError(f"{name} native_size values must be integers")
        width, height = map(int, native_size)
        if width <= 0 or height <= 0:
            raise ValueError(f"{name} native_size dimensions must be positive")

        bounds = grid.get("cell_bounds_xyxy_exclusive")
        try:
            bounds = list(bounds)
        except TypeError as exc:
            raise TypeError(f"{name} cell bounds must be a sequence") from exc
        if len(bounds) != cell_count:
            raise ValueError(f"{name} cell bound count must match costs")
        centers = []
        for cell, bound in enumerate(bounds):
            if not isinstance(bound, (list, tuple, np.ndarray)) or len(bound) != 4:
                raise ValueError(f"{name} cell {cell} bounds must contain four integers")
            if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                   for value in bound):
                raise TypeError(f"{name} cell bounds must be integers")
            x0, y0, x1, y1 = map(int, bound)
            if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
                raise ValueError(f"{name} cell {cell} bounds must be nonempty and inside native_size")
            centers.append((Fraction(x0 + x1, 2 * width), Fraction(y0 + y1, 2 * height)))
        return centers

    a_centers = grid_centers(grid_a, "grid_a", costs.shape[0])
    b_centers = grid_centers(grid_b, "grid_b", costs.shape[1])
    if not isinstance(landmark_cells, list):
        raise TypeError("landmark_cells must be a list")
    names = set()
    observed_pairs = []
    for point in landmark_cells:
        if not isinstance(point, Mapping):
            raise TypeError("each landmark cell must be a mapping")
        if set(point) != {"name", "a_cell", "b_cell"}:
            raise ValueError("landmark cells must contain name, a_cell, and b_cell")
        name = point["name"]
        if not isinstance(name, str):
            raise TypeError("landmark names must be strings")
        if not name.strip():
            raise ValueError("landmark names must be nonblank")
        if name in names:
            raise ValueError(f"duplicate landmark name: {name}")
        names.add(name)
        cells = (point["a_cell"], point["b_cell"])
        if any(isinstance(cell, (bool, np.bool_)) or not isinstance(cell, Integral)
               for cell in cells):
            raise TypeError("landmark cell indices must be integers")
        a_cell, b_cell = map(int, cells)
        if not 0 <= a_cell < costs.shape[0] or not 0 <= b_cell < costs.shape[1]:
            raise ValueError("landmark cell index is outside its grid")
        observed_pairs.append((name, a_cell, b_cell))

    position_costs = [
        [
            (a_x - b_x) ** 2 + (a_y - b_y) ** 2
            for b_x, b_y in b_centers
        ]
        for a_x, a_y in a_centers
    ]

    def ranked(scores, target):
        minimum = min(scores)
        minimum_cells = [cell for cell, score in enumerate(scores) if score == minimum]
        target_score = scores[target]
        return {
            "rank_min": 1 + sum(score < target_score for score in scores),
            "rank_max": sum(score <= target_score for score in scores),
            "minimum_cells": minimum_cells,
            "selected_cell": minimum_cells[0],
            "strict_top1": minimum_cells == [target],
            "selected_top1": minimum_cells[0] == target,
        }

    def summarize(reverse):
        pairs = {}
        for name, a_cell, b_cell in observed_pairs:
            pair = (b_cell, a_cell) if reverse else (a_cell, b_cell)
            pairs.setdefault(pair, []).append(name)
        source_targets = {}
        for (source, target), point_names in pairs.items():
            source_targets.setdefault(source, {})[target] = point_names

        cell_pairs = []
        for (source, target), point_names in sorted(pairs.items()):
            visual_scores = costs[:, source] if reverse else costs[source, :]
            position_scores = (
                [position_costs[a_cell][source] for a_cell in range(costs.shape[0])]
                if reverse else position_costs[source]
            )
            cell_pairs.append({
                "source_cell": source,
                "target_cell": target,
                "point_names": list(point_names),
                "visual": ranked(visual_scores.tolist(), target),
                "position": ranked(position_scores, target),
            })

        def rank_summary(method):
            weights = [len(pair["point_names"]) for pair in cell_pairs]
            denominator = sum(weights)
            return {
                "strict_cell_pair_hits": sum(pair[method]["strict_top1"] for pair in cell_pairs),
                "selected_cell_pair_hits": sum(pair[method]["selected_top1"] for pair in cell_pairs),
                "strict_point_hits": sum(
                    len(pair["point_names"]) for pair in cell_pairs if pair[method]["strict_top1"]
                ),
                "selected_point_hits": sum(
                    len(pair["point_names"]) for pair in cell_pairs if pair[method]["selected_top1"]
                ),
                "mean_cell_pair_rank_min": (
                    sum(pair[method]["rank_min"] for pair in cell_pairs) / len(cell_pairs)
                    if cell_pairs else None
                ),
                "mean_cell_pair_rank_max": (
                    sum(pair[method]["rank_max"] for pair in cell_pairs) / len(cell_pairs)
                    if cell_pairs else None
                ),
                "mean_point_rank_min": (
                    sum(pair[method]["rank_min"] * weight for pair, weight in zip(cell_pairs, weights))
                    / denominator if denominator else None
                ),
                "mean_point_rank_max": (
                    sum(pair[method]["rank_max"] * weight for pair, weight in zip(cell_pairs, weights))
                    / denominator if denominator else None
                ),
            }

        visual = rank_summary("visual")
        position = rank_summary("position")
        strict_comparison = {
            "visual_only": sum(
                pair["visual"]["strict_top1"] and not pair["position"]["strict_top1"]
                for pair in cell_pairs
            ),
            "position_only": sum(
                pair["position"]["strict_top1"] and not pair["visual"]["strict_top1"]
                for pair in cell_pairs
            ),
            "both": sum(
                pair["visual"]["strict_top1"] and pair["position"]["strict_top1"]
                for pair in cell_pairs
            ),
            "neither": sum(
                not pair["visual"]["strict_top1"] and not pair["position"]["strict_top1"]
                for pair in cell_pairs
            ),
        }
        collisions = [
            {
                "source_cell": source,
                "targets": [
                    {"target_cell": target, "point_names": list(point_names)}
                    for target, point_names in sorted(targets.items())
                ],
            }
            for source, targets in sorted(source_targets.items()) if len(targets) > 1
        ]
        return {
            "point_count": len(observed_pairs),
            "unique_cell_pair_count": len(pairs),
            "source_cell_count": len(source_targets),
            "collision_source_cells": collisions,
            "single_target_ceiling": {
                "cell_pair_hits": len(source_targets),
                "point_hits": sum(max(map(len, targets.values())) for targets in source_targets.values()),
            },
            "cell_pairs": cell_pairs,
            "visual": visual,
            "position": position,
            "strict_comparison": strict_comparison,
        }

    a_to_b = summarize(False)
    b_to_a = summarize(True)
    if not observed_pairs:
        decision = "INCONCLUSIVE_NO_SUPPORTED_QUERIES"
    elif (
        a_to_b["visual"]["strict_cell_pair_hits"] > a_to_b["position"]["strict_cell_pair_hits"]
        and b_to_a["visual"]["strict_cell_pair_hits"] > b_to_a["position"]["strict_cell_pair_hits"]
    ):
        decision = "RETAIN_COST_FOR_LARGER_QUALIFIED_DIAGNOSTIC_ONLY"
    elif (
        a_to_b["visual"]["strict_cell_pair_hits"] <= a_to_b["position"]["strict_cell_pair_hits"]
        and b_to_a["visual"]["strict_cell_pair_hits"] <= b_to_a["position"]["strict_cell_pair_hits"]
    ):
        decision = "NO_ADVANTAGE_ON_THIS_PAIR"
    else:
        decision = "DIRECTION_DEPENDENT_OR_MIXED"
    return {
        "protocol": {
            "method_version": "pferi.coarse_landmark_cost_diagnostic.1",
            "metric": "saved float64 cost versus exact squared distance between normalized native cell centers",
            "tie": "ranks use exact comparisons; report both tie bounds, all minimum cells, and the smallest row-major minimum",
            "position_definition": "squared Euclidean distance between exact cell centers normalized by each crop width and height, computed from integer exclusive bounds",
            "directions": "a_to_b ranks each A row over all B cells; b_to_a uses the same matrix transposed over all A cells",
        },
        "directions": {"a_to_b": a_to_b, "b_to_a": b_to_a},
        "decision": decision,
    }


def _selection_threshold_curve(rows, method, total_pairs, total_points):
    available = [row for row in rows if row["scores"][method] is not None]
    levels = sorted({Fraction(row["scores"][method]["lower_exact"]) for row in available}, reverse=True)

    def point(accepted, threshold):
        rejected = [row for row in available if row not in accepted]
        count = sum(row["reference_cell_pair_count"] for row in accepted)
        hits = sum(row["cell_pair_hits"] for row in accepted)
        names = sum(row["reference_point_count"] for row in accepted)
        name_hits = sum(row["point_hits"] for row in accepted)
        separated = not accepted or not rejected or min(
            Fraction(row["scores"][method]["lower_exact"]) for row in accepted
        ) > max(Fraction(row["scores"][method]["upper_exact"]) for row in rejected)
        return {
            "threshold_exact": None if threshold is None else _fraction_strings([threshold])[0],
            "accepted_source_cells": sorted(row["source_cell"] for row in accepted),
            "accepted_cell_pair_count": count, "correct_count": hits, "error_count": count - hits,
            "coverage": count / total_pairs if total_pairs else None,
            "error_rate": (count - hits) / count if count else None,
            "accepted_point_count": names, "point_correct_count": name_hits,
            "point_error_count": names - name_hits,
            "point_coverage": names / total_points if total_points else None,
            "point_error_rate": (names - name_hits) / names if names else None,
            "certified_order_separated": separated,
        }

    curve = [point([], None)]
    for level in levels:
        curve.append(point([
            row for row in available if Fraction(row["scores"][method]["lower_exact"]) >= level
        ], level))
    return curve


def partial_transport_selection_diagnostic(
    costs, row_capacity, col_capacity, landmark_cells, *, rejection_cost,
):
    """Compare three selectors of one feasible numerical minimum-cost plan.

    The query score bounds the majority-support crossing cost per rejection and
    source-capacity unit. It is not a calibrated anatomical confidence score.
    """
    costs = _float_array("costs", costs, 2)
    problem = _screened_problem_data(
        costs, np.ones(costs.shape), row_capacity, col_capacity,
        rejection_cost, 0.0, 0.0,
    )
    rows, columns = costs.shape
    if min(rows, columns) < 2:
        raise ValueError("selection controls require at least two cells on each side")
    a, b = problem["exact_rows"], problem["exact_columns"]
    if any(value <= 0 for value in a + b):
        raise ValueError("selection diagnostic requires positive native cell capacities")
    if not isinstance(landmark_cells, list):
        raise TypeError("landmark_cells must be a list")
    observed, names = [], set()
    for point in landmark_cells:
        if not isinstance(point, Mapping) or set(point) != {"name", "a_cell", "b_cell"}:
            raise ValueError("landmark cells require name, a_cell, and b_cell")
        name = point["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("landmark names must be nonblank and unique")
        cells = point["a_cell"], point["b_cell"]
        if any(isinstance(cell, (bool, np.bool_)) or not isinstance(cell, Integral) for cell in cells):
            raise TypeError("landmark cell indices must be integers")
        i, j = map(int, cells)
        if not (0 <= i < rows and 0 <= j < columns):
            raise ValueError("landmark cell index is outside its grid")
        names.add(name)
        observed.append((name, i, j))

    retained = problem["retained"]
    matrix = _capacity_matrix(costs.shape, retained)
    limits = np.concatenate((problem["row_capacity"], problem["col_capacity"]))
    float_h = problem["float_reduced_cost"].ravel()[retained]
    h = problem["edge_costs"]
    lp_calls = 0

    def cost_certificate(query=None, threshold=None):
        nonlocal lp_calls
        constraint_matrix, constraint_limits = matrix, limits
        if query is not None:
            constraint_matrix = vstack((matrix, csr_matrix([[float(x) for x in query]])), format="csr")
            constraint_limits = np.concatenate((limits, [float(threshold)]))
        if retained.size:
            result = _solve("query-event-cost" if query is not None else "base-selection-cost",
                            float_h, constraint_matrix, constraint_limits)
            lp_calls += 1
            plan = _feasible_candidate(result.x, problem["edge_rows"], problem["edge_columns"], a, b)
            if query is not None:
                support = sum((weight * mass for weight, mass in zip(query, plan)), Fraction(0))
                if support > threshold:
                    plan = [mass * threshold / support for mass in plan]
            multipliers = _multipliers(result, rows + columns + int(query is not None), "selection-cost")
            lower = _lagrangian_lower(
                h, problem["edge_rows"], problem["edge_columns"], problem["edge_boxes"], a, b,
                multipliers[:rows], multipliers[rows:rows + columns],
                reduced_cost=query, budget_multiplier=multipliers[-1] if query is not None else None,
                budget_limit=threshold,
            )
            upper = sum((coefficient * mass for coefficient, mass in zip(h, plan)), Fraction(0))
        else:
            plan, multipliers, lower, upper = [], [], Fraction(0), Fraction(0)
        lower += problem["constant"]
        upper += problem["constant"]
        if lower > upper:
            raise RuntimeError("selection cost certificate contradicts its feasible candidate")
        exact = _fraction_strings([lower, upper, upper - lower])
        certificate = {
            "lower_exact": exact[0], "upper_exact": exact[1], "optimality_gap_exact": exact[2],
            "lower": _outward_float(lower, lower=True), "upper": _outward_float(upper, lower=False),
            "primal_plan": _fraction_strings(plan), "multipliers": _fraction_strings(multipliers),
        }
        return plan, lower, upper, certificate

    plan, base_lower, base_upper, base_certificate = cost_certificate()
    full_plan = [[Fraction(0) for _ in range(columns)] for _ in range(rows)]
    positions = {}
    for index, (edge, mass) in enumerate(zip(retained, plan)):
        i, j = divmod(int(edge), columns)
        full_plan[i][j] = mass
        positions[int(edge)] = index
    rho = _fraction(_finite_scalar("rejection_cost", rejection_cost))
    exact_costs = [[_fraction(value) for value in row] for row in costs]

    def score(lower, upper=None):
        upper = lower if upper is None else upper
        exact = _fraction_strings([lower, upper])
        return {"lower_exact": exact[0], "upper_exact": exact[1],
                "lower": _outward_float(lower, lower=True), "upper": _outward_float(upper, lower=False)}

    def direction(reverse):
        grouped = {}
        for name, i, j in observed:
            source, target = (j, i) if reverse else (i, j)
            grouped.setdefault(source, {}).setdefault(target, []).append(name)
        records = []
        for source, targets in sorted(grouped.items()):
            masses = [full_plan[i][source] for i in range(rows)] if reverse else full_plan[source]
            capacity = b[source] if reverse else a[source]
            prediction = masses.index(max(masses)) if any(masses) else None
            values = [exact_costs[i][source] for i in range(rows)] if reverse else exact_costs[source]
            scores = dict(single_plan=None, cost_margin=None, query_gap=None)
            crossing = None
            if prediction is not None:
                i, j = (prediction, source) if reverse else (source, prediction)
                query = [Fraction(0) for _ in retained]
                query[positions[i * columns + j]] = Fraction(1)
                threshold = capacity / 2
                _, event_lower, event_upper, event_certificate = cost_certificate(query, threshold)
                gap_lower, gap_upper = max(Fraction(0), event_lower - base_upper), event_upper - base_lower
                if gap_upper < gap_lower:
                    raise RuntimeError("query crossing gap certificate is inconsistent")
                scores = {
                    "single_plan": score(masses[prediction] / capacity),
                    "cost_margin": score(min(value for k, value in enumerate(values) if k != prediction)
                                         - values[prediction]),
                    "query_gap": score(gap_lower / (rho * capacity), gap_upper / (rho * capacity)),
                }
                crossing = {"edge": [i, j], "threshold_exact": _fraction_strings([threshold])[0],
                            "gap": score(gap_lower, gap_upper), "event_cost": event_certificate}
            records.append({
                "source_cell": source, "predicted_target": prediction,
                "status": "PREDICTED" if prediction is not None else "NO_PREDICTION",
                "source_capacity_exact": _fraction_strings([capacity])[0],
                "targets": [{"target_cell": target, "point_names": point_names}
                            for target, point_names in sorted(targets.items())],
                "reference_cell_pair_count": len(targets),
                "reference_point_count": sum(map(len, targets.values())),
                "cell_pair_hits": int(prediction in targets),
                "point_hits": len(targets.get(prediction, [])),
                "scores": scores, "crossing_certificate": crossing,
            })
        total_pairs = sum(row["reference_cell_pair_count"] for row in records)
        total_points = len(observed)
        curves = {method: _selection_threshold_curve(records, method, total_pairs, total_points)
                  for method in ("single_plan", "cost_margin", "query_gap")}
        by_count = {
            method: {point["accepted_cell_pair_count"]: point for point in curve
                     if method != "query_gap" or point["certified_order_separated"]}
            for method, curve in curves.items()
        }
        counts = sorted(set.intersection(*(set(points) for points in by_count.values())) - {0, total_pairs})
        common = [{
            "accepted_cell_pair_count": count,
            **{f"{method}_errors": by_count[method][count]["error_count"] for method in by_count},
        } for count in counts]
        if not common:
            verdict = "INCONCLUSIVE_NO_COMMON_INTERIOR_COVERAGE"
        else:
            no_worse = all(point["query_gap_errors"] <= min(point["single_plan_errors"], point["cost_margin_errors"])
                           for point in common)
            strict_gain = any(point["query_gap_errors"] < min(point["single_plan_errors"], point["cost_margin_errors"])
                              for point in common)
            verdict = "SUPPORTS_QUERY_GAP_SELECTION" if no_worse and strict_gain else "NO_ADVANTAGE"
        return {"reference_cell_pair_count": total_pairs, "reference_point_count": total_points,
                "rows": records, "curves": curves, "common_interior_coverages": common, "decision": verdict}

    directions = {"a_to_b": direction(False), "b_to_a": direction(True)}
    verdicts = [item["decision"] for item in directions.values()]
    if any(value.startswith("INCONCLUSIVE") for value in verdicts):
        decision = "INCONCLUSIVE_COVERAGE_SUPPORT"
    elif all(value == "SUPPORTS_QUERY_GAP_SELECTION" for value in verdicts):
        decision = "RETAIN_MECHANISM_FOR_LARGER_QUALIFIED_DIAGNOSTIC_ONLY"
    elif all(value == "NO_ADVANTAGE" for value in verdicts):
        decision = "NO_ADVANTAGE_ON_THIS_PAIR"
    else:
        decision = "DIRECTION_DEPENDENT_OR_MIXED"
    return {
        "protocol": {
            "method_version": "pferi.partial_transport_selection.1",
            "rejection_cost_exact": _fraction_strings([rho])[0],
            "prediction": "maximum flow in one exactly feasible numerical cost candidate; lowest index on ties",
            "query_gap": "downward crossing at source capacity / 2, normalized by rejection cost * source capacity",
            "comparison": "all exact common interior cell-pair coverages; inseparable source rows and exact score ties",
            "certified_order": "accepted lower scores must exceed rejected upper scores for gap cuts",
            "interpretation": "provider-label development screen; no anatomical confidence calibration",
        },
        "base_transport": {"cost": base_certificate,
                           "plan_exact": [_fraction_strings(row) for row in full_plan],
                           "retained_indices": [int(edge) for edge in retained],
                           "maximum_mass_optimum_guaranteed": all(value < 2 * rho for row in exact_costs for value in row)},
        "directions": directions, "decision": decision, "lp_calls": lp_calls,
    }


def verify_screened_region_allocation_evidence(
    result,
    costs,
    row_region_fraction,
    col_region_fraction,
    row_capacity,
    col_capacity,
    *,
    rejection_cost,
    ambiguity_budget,
    screening_error_budget,
):
    """Verify an allocation witness against exact splits of the float64 inputs."""
    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping")
    problem = _screened_region_allocation_problem_data(
        costs,
        row_region_fraction,
        col_region_fraction,
        row_capacity,
        col_capacity,
        rejection_cost,
        ambiguity_budget,
        screening_error_budget,
    )
    return _verify_screened_partial_transport_for_problem(result, problem)


def _verify_screened_partial_transport_for_problem(result, problem):
    witness = result.get("witness")
    if not isinstance(witness, Mapping):
        raise TypeError("result witness must be a mapping")
    witness_keys = {
        "schema_version",
        "primal_plan",
        "cost_multipliers",
        "lower_multipliers",
        "upper_multipliers",
    }
    if set(witness) != witness_keys:
        raise ValueError("witness fields do not match schema pferi.screened_transport_witness.1")
    if witness["schema_version"] != "pferi.screened_transport_witness.1":
        raise ValueError("unsupported screened transport witness schema_version")

    edge_count = int(problem["retained"].size)
    rows, columns = problem["rows"], problem["columns"]
    if edge_count:
        primal_plan = _witness_vector(witness, "primal_plan", edge_count)
        cost_multipliers = _witness_vector(witness, "cost_multipliers", rows + columns)
        lower_multipliers = _witness_vector(
            witness, "lower_multipliers", rows + columns + 1
        )
        upper_multipliers = _witness_vector(
            witness, "upper_multipliers", rows + columns + 1
        )
    else:
        primal_plan = _witness_vector(witness, "primal_plan", 0)
        cost_multipliers = _witness_vector(witness, "cost_multipliers", 0)
        lower_multipliers = _witness_vector(witness, "lower_multipliers", 0)
        upper_multipliers = _witness_vector(witness, "upper_multipliers", 0)

    row_sums = [Fraction(0) for _ in problem["exact_rows"]]
    col_sums = [Fraction(0) for _ in problem["exact_columns"]]
    for mass, row, column in zip(
        primal_plan, problem["edge_rows"], problem["edge_columns"]
    ):
        row_sums[row] += mass
        col_sums[column] += mass
    if any(total > capacity for total, capacity in zip(row_sums, problem["exact_rows"])):
        raise ValueError("witness primal_plan exceeds a row capacity")
    if any(total > capacity for total, capacity in zip(col_sums, problem["exact_columns"])):
        raise ValueError("witness primal_plan exceeds a column capacity")

    try:
        certificate = _screened_certificate_data(
            problem, primal_plan, cost_multipliers, lower_multipliers, upper_multipliers
        )
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid witness certificate: {exc}") from exc

    exact = result.get("exact_certificate")
    if not isinstance(exact, Mapping):
        raise TypeError("result exact_certificate must be a mapping")
    if set(exact) != set(certificate["exact_certificate"]):
        raise ValueError("result exact_certificate fields are incomplete or unexpected")
    for key, expected in certificate["exact_certificate"].items():
        actual = _parse_fraction_string(exact[key], f"exact_certificate {key}")
        if actual != Fraction(expected):
            raise ValueError(f"result exact_certificate {key} is inconsistent with witness")

    scalar_fields = (
        "lower",
        "upper",
        "screening_error_bound",
        "cost_lower_bound",
        "cost_upper_bound",
        "cost_optimality_gap",
    )
    for key in scalar_fields:
        actual = _finite_scalar(f"result {key}", result.get(key))
        if actual != certificate[key]:
            raise ValueError(f"result {key} is inconsistent with witness")
    actual_budget = _finite_scalar(
        "result screening_error_budget", result.get("screening_error_budget")
    )
    if actual_budget != problem["screening_error_budget"]:
        raise ValueError("result screening_error_budget does not match supplied controls")

    expected_counts = {
        "retained_edges": edge_count,
        "total_edges": int(problem["costs"].size),
        "lp_calls": 3 if edge_count else 0,
    }
    for key, expected in expected_counts.items():
        actual = result.get(key)
        if isinstance(actual, (bool, np.bool_)) or not isinstance(actual, Integral):
            raise TypeError(f"result {key} must be an integer")
        if actual != expected:
            raise ValueError(f"result {key} is inconsistent with supplied problem")
    mask = np.asarray(result.get("retained_mask"))
    if mask.dtype.kind != "b" or mask.shape != problem["retained_mask"].shape:
        raise ValueError("result retained_mask must be a boolean array with the cost shape")
    if not np.array_equal(mask, problem["retained_mask"]):
        raise ValueError("result retained_mask is inconsistent with supplied controls")
    return True


_ANCHOR_GEOMETRY_ANCHORS = ("withers", "tailbase", "throat")
_ANCHOR_GEOMETRY_METHOD_VERSION = "pferi.anchor_geometry_diagnostic.1"


def _anchor_geometry_size(name, value):
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a two-item width-height sequence") from exc
    if array.shape != (2,):
        raise ValueError(f"{name} must contain exactly width and height")
    if any(isinstance(item, (bool, np.bool_)) for item in array):
        raise TypeError(f"{name} must not contain boolean dimensions")
    if any(not isinstance(item, Integral) for item in array):
        raise TypeError(f"{name} dimensions must be integers")
    width, height = array.tolist()
    if width <= 0 or height <= 0:
        raise ValueError(f"{name} dimensions must be positive")
    for axis, dimension in zip(("width", "height"), (width, height)):
        represented = _finite_scalar(f"{name} {axis}", dimension)
        if int(represented) != dimension:
            raise ValueError(f"{name} {axis} is not exactly representable as float64")
    return width, height


def _anchor_geometry_points(name, value, size):
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must map point names to native x-y coordinates")
    points = {}
    width, height = size
    for point_name, coordinate in value.items():
        if not isinstance(point_name, str) or not point_name.strip():
            raise ValueError(f"{name} point names must be nonempty strings")
        try:
            array = np.asarray(coordinate, dtype=object)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name}[{point_name!r}] must be a two-item coordinate") from exc
        if array.shape != (2,):
            raise ValueError(f"{name}[{point_name!r}] must contain exactly two coordinates")
        if any(isinstance(item, (bool, np.bool_)) for item in array):
            raise TypeError(f"{name}[{point_name!r}] must not contain boolean coordinates")
        x, y = (
            _finite_scalar(f"{name}[{point_name!r}] {axis}", item)
            for axis, item in zip(("x", "y"), array)
        )
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"{name}[{point_name!r}] must lie inside its native crop")
        points[point_name] = (x, y)
    return points


def _anchor_geometry_frame(name, points):
    names = sorted(points)
    anchors = {anchor: points.get(anchor) for anchor in _ANCHOR_GEOMETRY_ANCHORS}
    frame = anatomical_anchor_coordinates([points[point_name] for point_name in names], anchors)
    if frame["status"] != "available":
        raise ValueError(f"{name} anchor frame is unavailable: {frame['reason']}")
    return (
        dict(zip(names, (tuple(point) for point in frame["coordinates"]))),
        dict(zip(names, frame["nominal_inside_anchor_triangle"])),
    )


def _anchor_geometry_affine_point(point, source_throat, target_throat, name):
    u, v = map(_fraction, point)
    us, vs = map(_fraction, source_throat)
    ut, vt = map(_fraction, target_throat)
    return (
        _fraction_float(u + v * (ut - us) / vs, f"{name} affine x prediction"),
        _fraction_float(v * vt / vs, f"{name} affine y prediction"),
    )


def _anchor_geometry_method_result(names, predictions, targets, *, predicted_native=None):
    points = []
    errors = []
    for index, (name, prediction, target) in enumerate(zip(names, predictions, targets)):
        residual = tuple(
            _fraction_float(
                _fraction(actual) - _fraction(estimate),
                f"{name} residual coordinate {axis}",
            )
            for axis, (actual, estimate) in enumerate(zip(target, prediction))
        )
        error = math.hypot(*residual)
        if not math.isfinite(error):
            raise ValueError(f"{name} residual norm exceeds float64 limits")
        point = {
            "name": name,
            "target_frame_xy": list(target),
            "predicted_target_frame_xy": list(prediction),
            "residual_xy": list(residual),
            "error": error,
        }
        if predicted_native is not None:
            point["predicted_target_native_xy"] = list(predicted_native[index])
        points.append(point)
        errors.append(error)

    if errors:
        try:
            mean = math.fsum(errors) / len(errors)
        except OverflowError as exc:
            raise ValueError("mean residual exceeds float64 limits") from exc
        ordered = sorted(errors)
        middle = len(ordered) // 2
        median = (
            ordered[middle]
            if len(ordered) % 2
            else ordered[middle - 1] + (ordered[middle] - ordered[middle - 1]) / 2
        )
        maximum = ordered[-1]
        if not math.isfinite(mean) or not math.isfinite(median):
            raise ValueError("residual summary exceeds float64 limits")
    else:
        mean = median = maximum = None
    return {
        "points": points,
        "mean_error": mean,
        "median_error": median,
        "max_error": maximum,
    }


def anchor_geometry_diagnostic(points_a, points_b, size_a, size_b):
    """Compare anchor-frame, normalized-crop and fixed three-anchor affine transfers.

    Coordinates are in each side's native crop frame. This nominal geometry screen
    reports held-out point residuals; it does not infer evidence labels or identity.
    """
    size_a = _anchor_geometry_size("size_a", size_a)
    size_b = _anchor_geometry_size("size_b", size_b)
    points_a = _anchor_geometry_points("points_a", points_a, size_a)
    points_b = _anchor_geometry_points("points_b", points_b, size_b)

    frame_a, flags_a = _anchor_geometry_frame("points_a", points_a)
    frame_b, flags_b = _anchor_geometry_frame("points_b", points_b)
    held_out_names = sorted(
        (set(points_a) & set(points_b)) - set(_ANCHOR_GEOMETRY_ANCHORS)
    )
    target_names = {
        "a_to_b": (points_a, points_b, frame_a, frame_b, size_a, size_b),
        "b_to_a": (points_b, points_a, frame_b, frame_a, size_b, size_a),
    }
    directions = {}
    duplicate_counts = {}
    duplicate_groups = {}
    for direction, (source, target, source_frame, target_frame, source_size, target_size) in target_names.items():
        names = held_out_names
        targets = [target_frame[name] for name in names]
        source_coords = [source[name] for name in names]

        predicted_native = [
            (
                _fraction_float(
                    _fraction(point[0])
                    * int(target_size[0]) / int(source_size[0]),
                    f"{direction} {name} crop-position x prediction",
                ),
                _fraction_float(
                    _fraction(point[1])
                    * int(target_size[1]) / int(source_size[1]),
                    f"{direction} {name} crop-position y prediction",
                ),
            )
            for name, point in zip(names, source_coords)
        ]
        if names:
            position_frame = anatomical_anchor_coordinates(
                predicted_native,
                {anchor: target[anchor] for anchor in _ANCHOR_GEOMETRY_ANCHORS},
            )
            if position_frame["status"] != "available":
                raise ValueError(
                    f"{direction} target anchor frame is unavailable: {position_frame['reason']}"
                )
            position_predictions = [tuple(point) for point in position_frame["coordinates"]]
            affine_predictions = [
                _anchor_geometry_affine_point(
                    source_frame[name],
                    source_frame["throat"],
                    target_frame["throat"],
                    f"{direction} {name}",
                )
                for name in names
            ]
            anchor_predictions = [source_frame[name] for name in names]
        else:
            position_predictions = affine_predictions = anchor_predictions = []

        directions[direction] = {
            "methods": {
                "position": _anchor_geometry_method_result(
                    names, position_predictions, targets, predicted_native=predicted_native,
                ),
                "anchor_frame": _anchor_geometry_method_result(
                    names, anchor_predictions, targets,
                ),
                "affine": _anchor_geometry_method_result(
                    names, affine_predictions, targets,
                ),
            },
        }

        pair_counts = {}
        for name in names:
            key = (source[name], target[name])
            pair_counts.setdefault(key, []).append(name)
        duplicate_counts[direction] = sum(
            len(group) * (len(group) - 1) // 2 for group in pair_counts.values()
        )
        duplicate_groups[direction] = [
            {"names": group, "source_xy": list(key[0]), "target_xy": list(key[1])}
            for key, group in pair_counts.items() if len(group) > 1
        ]

    if not held_out_names:
        decision = "INCONCLUSIVE_NO_NON_ANCHOR_REFERENCES"
    else:
        metrics = ("mean_error", "median_error")
        anchor_passes = all(
            directions[direction]["methods"]["anchor_frame"][metric]
            < directions[direction]["methods"]["position"][metric]
            for direction in directions for metric in metrics
        )
        affine_passes = all(
            directions[direction]["methods"]["affine"][metric]
            < directions[direction]["methods"]["position"][metric]
            for direction in directions for metric in metrics
        )
        if not anchor_passes and not affine_passes:
            decision = "NO_GEOMETRY_ADVANTAGE_ON_THIS_PAIR"
        else:
            comparison_metrics = ("mean_error", "median_error")
            anchor_vs_affine = [
                (
                    directions[direction]["methods"]["anchor_frame"][metric],
                    directions[direction]["methods"]["affine"][metric],
                )
                for direction in directions for metric in comparison_metrics
            ]
            affine_vs_anchor = [(affine, anchor) for anchor, affine in anchor_vs_affine]
            if anchor_passes and all(anchor <= affine for anchor, affine in anchor_vs_affine) \
                    and any(anchor < affine for anchor, affine in anchor_vs_affine):
                decision = "RETAIN_ANCHOR_FRAME"
            elif affine_passes and all(affine <= anchor for affine, anchor in affine_vs_anchor):
                decision = "REUSE_AFFINE"
            else:
                decision = "MIXED_GEOMETRY_CONTROLS"

    return {
        "schema_version": _ANCHOR_GEOMETRY_METHOD_VERSION,
        "protocol": {
            "method_version": _ANCHOR_GEOMETRY_METHOD_VERSION,
            "anchor_names": list(_ANCHOR_GEOMETRY_ANCHORS),
            "scored_names": "shared in-crop names excluding the three anchors",
            "units": "target_body_axis_lengths",
            "metric": "Euclidean norm of target-frame coordinate residual",
            "methods": {
                "position": "scale native x and y by target/source width and height, then use the target anchor frame",
                "anchor_frame": "predict the source anchor-frame coordinate as the target anchor-frame coordinate",
                "affine": "map (u,v) to (u+v*(ut-us)/vs, v*vt/vs) using the same three anchors",
            },
            "position_screen": "mean and median must be strictly lower than position in both directions",
            "anchor_frame_disposition": "RETAIN_ANCHOR_FRAME when it passes and is no worse than affine on all four metrics and strictly better on at least one",
            "affine_disposition": "REUSE_AFFINE when it passes and is no worse than anchor_frame on all four metrics, including ties",
            "no_method_passes": "NO_GEOMETRY_ADVANTAGE_ON_THIS_PAIR",
            "non_dominating_methods": "MIXED_GEOMETRY_CONTROLS",
            "no_held_out_names": "INCONCLUSIVE_NO_NON_ANCHOR_REFERENCES",
        },
        "directions": directions,
        "decision": decision,
        "held_out_names": held_out_names,
        "nominal_triangle_flags": {"a": flags_a, "b": flags_b},
        "coincident_coordinate_groups": duplicate_groups,
        "coincident_source_target_coordinate_pair_count": duplicate_counts,
    }


_AFFINE_REGION_GEOMETRY_VERSION = "pferi.affine_region_geometry.1"


def _affine_region_bbox(name, value, size):
    try:
        bounds = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a four-item integer rectangle") from exc
    if bounds.shape != (4,):
        raise ValueError(f"{name} must contain x0, y0, x1, y1")
    if any(isinstance(item, (bool, np.bool_)) for item in bounds):
        raise TypeError(f"{name} must not contain boolean bounds")
    if any(not isinstance(item, Integral) for item in bounds):
        raise TypeError(f"{name} bounds must be integers")
    x0, y0, x1, y1 = map(int, bounds)
    width, height = size
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"{name} must be a nonempty rectangle inside its native image")
    return x0, y0, x1, y1


def _affine_region_signed_area(polygon):
    return sum(
        (x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(
            polygon, polygon[1:] + polygon[:1]
        )),
        Fraction(0),
    ) / 2 if len(polygon) >= 3 else Fraction(0)


def _affine_region_area(polygon):
    return abs(_affine_region_signed_area(polygon))


def _affine_region_clean_polygon(polygon):
    cleaned = []
    for point in polygon:
        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _affine_region_clip(subject, clip):
    """Clip one exact convex polygon by another using rational intersections."""
    result = list(subject)
    orientation = 1 if _affine_region_signed_area(clip) > 0 else -1
    for edge_start, edge_end in zip(clip, clip[1:] + clip[:1]):
        if not result:
            break
        edge_x = edge_end[0] - edge_start[0]
        edge_y = edge_end[1] - edge_start[1]

        def distance(point):
            return orientation * (
                edge_x * (point[1] - edge_start[1])
                - edge_y * (point[0] - edge_start[0])
            )

        output = []
        previous = result[-1]
        previous_distance = distance(previous)
        for current in result:
            current_distance = distance(current)
            previous_inside = previous_distance >= 0
            current_inside = current_distance >= 0
            if previous_inside != current_inside:
                fraction = previous_distance / (previous_distance - current_distance)
                output.append(tuple(
                    previous[axis] + fraction * (current[axis] - previous[axis])
                    for axis in range(2)
                ))
            if current_inside:
                output.append(current)
            previous, previous_distance = current, current_distance
        result = _affine_region_clean_polygon(output)
    return _affine_region_clean_polygon(result)


def _affine_region_transform(source, target, label):
    source = [tuple(_fraction(value) for value in source[name])
              for name in _ANCHOR_GEOMETRY_ANCHORS]
    target = [tuple(_fraction(value) for value in target[name])
              for name in _ANCHOR_GEOMETRY_ANCHORS]
    source_x = tuple(source[1][axis] - source[0][axis] for axis in range(2))
    source_y = tuple(source[2][axis] - source[0][axis] for axis in range(2))
    target_x = tuple(target[1][axis] - target[0][axis] for axis in range(2))
    target_y = tuple(target[2][axis] - target[0][axis] for axis in range(2))
    source_determinant = source_x[0] * source_y[1] - source_y[0] * source_x[1]
    target_determinant = target_x[0] * target_y[1] - target_y[0] * target_x[1]
    if source_determinant == 0:
        raise ValueError(f"{label} anchors are collinear")
    if target_determinant == 0:
        raise ValueError(f"{label} target anchors are collinear")
    matrix = (
        (
            (target_x[0] * source_y[1] - target_y[0] * source_x[1])
            / source_determinant,
            (-target_x[0] * source_y[0] + target_y[0] * source_x[0])
            / source_determinant,
        ),
        (
            (target_x[1] * source_y[1] - target_y[1] * source_x[1])
            / source_determinant,
            (-target_x[1] * source_y[0] + target_y[1] * source_x[0])
            / source_determinant,
        ),
    )
    return source[0], target[0], matrix, target_determinant / source_determinant


def _affine_region_map_point(point, transform):
    source_origin, target_origin, matrix, _ = transform
    offset = tuple(point[axis] - source_origin[axis] for axis in range(2))
    return tuple(
        target_origin[row] + sum((matrix[row][column] * offset[column]
                                  for column in range(2)), Fraction(0))
        for row in range(2)
    )


def _affine_region_report_polygon(polygon, label):
    return [
        [_fraction_float(x, f"{label} x coordinate"),
         _fraction_float(y, f"{label} y coordinate")]
        for x, y in polygon
    ]


def _affine_region_direction(source_polygon, target_polygon, forward, reverse,
                             target_size, label):
    mapped = [_affine_region_map_point(point, forward) for point in source_polygon]
    if any(_affine_region_map_point(point, reverse) != source
           for point, source in zip(mapped, source_polygon)):
        raise ArithmeticError(f"{label} affine corner round trip is inconsistent")

    mapped_area = _affine_region_area(mapped)
    target_area = _affine_region_area(target_polygon)
    intersection = _affine_region_clip(mapped, target_polygon)
    intersection_area = _affine_region_area(intersection)
    image_polygon = [
        (Fraction(0), Fraction(0)),
        (Fraction(target_size[0]), Fraction(0)),
        (Fraction(target_size[0]), Fraction(target_size[1])),
        (Fraction(0), Fraction(target_size[1])),
    ]
    in_image = _affine_region_clip(mapped, image_polygon)
    in_image_area = _affine_region_area(in_image)
    if not mapped_area or not target_area or intersection_area > min(mapped_area, target_area):
        raise ArithmeticError(f"{label} polygon areas are inconsistent")
    if in_image_area > mapped_area:
        raise ArithmeticError(f"{label} image-clipped area exceeds mapped area")
    union_area = mapped_area + target_area - intersection_area
    determinant = forward[3]
    values = {
        "status": "AVAILABLE",
        "mapped_native_polygon_xy": _affine_region_report_polygon(mapped, label),
        "target_native_polygon_xy": _affine_region_report_polygon(target_polygon, label),
        "intersection_native_polygon_xy": _affine_region_report_polygon(intersection, label),
        "affine_determinant": _fraction_float(determinant, f"{label} affine determinant"),
        "mapped_area": _fraction_float(mapped_area, f"{label} mapped area"),
        "target_area": _fraction_float(target_area, f"{label} target area"),
        "intersection_area": _fraction_float(intersection_area, f"{label} intersection area"),
        "coverage_of_mapped": _fraction_float(
            intersection_area / mapped_area, f"{label} mapped coverage"
        ),
        "coverage_of_target": _fraction_float(
            intersection_area / target_area, f"{label} target coverage"
        ),
        "intersection_over_union": _fraction_float(
            intersection_area / union_area, f"{label} intersection over union"
        ),
        "in_image_native_polygon_xy": _affine_region_report_polygon(in_image, label),
        "out_of_image_area_fraction": _fraction_float(
            (mapped_area - in_image_area) / mapped_area,
            f"{label} out-of-image area fraction",
        ),
        "exact_roundtrip_consistent": True,
    }
    exact = {
        "coverage_of_mapped": intersection_area / mapped_area,
        "coverage_of_target": intersection_area / target_area,
    }
    return values, exact


def affine_region_geometry(anchors_a, anchors_b, bbox_a, bbox_b, size_a, size_b):
    """Report exact three-anchor affine overlap for two fixed native image regions."""
    size_a = _anchor_geometry_size("size_a", size_a)
    size_b = _anchor_geometry_size("size_b", size_b)
    anchors_a = _anchor_geometry_points("anchors_a", anchors_a, size_a)
    anchors_b = _anchor_geometry_points("anchors_b", anchors_b, size_b)
    for name, anchors in (("anchors_a", anchors_a), ("anchors_b", anchors_b)):
        if set(anchors) != set(_ANCHOR_GEOMETRY_ANCHORS):
            raise ValueError(f"{name} must contain exactly the three fixed anchors")
    # Validate both unique maps even when a region is absent, so degenerate anchors fail visibly.
    transform_ab = _affine_region_transform(anchors_a, anchors_b, "a_to_b")
    transform_ba = _affine_region_transform(anchors_b, anchors_a, "b_to_a")
    bbox_a = None if bbox_a is None else _affine_region_bbox("bbox_a", bbox_a, size_a)
    bbox_b = None if bbox_b is None else _affine_region_bbox("bbox_b", bbox_b, size_b)

    def region(bbox, anchors, label):
        if bbox is None:
            return None, None
        x0, y0, x1, y1 = bbox
        polygon = [
            (Fraction(x0), Fraction(y0)), (Fraction(x1), Fraction(y0)),
            (Fraction(x1), Fraction(y1)), (Fraction(x0), Fraction(y1)),
        ]
        triangle = [tuple(_fraction(value) for value in anchors[name])
                    for name in _ANCHOR_GEOMETRY_ANCHORS]
        area = _affine_region_area(polygon)
        inside_area = _affine_region_area(_affine_region_clip(polygon, triangle))
        if inside_area > area:
            raise ArithmeticError(f"{label} anchor-triangle intersection exceeds region area")
        return polygon, {
            "native_polygon_xy": _affine_region_report_polygon(polygon, f"{label} region"),
            "native_area": _fraction_float(area, f"{label} region area"),
            "anchor_triangle_xy": _affine_region_report_polygon(triangle, f"{label} anchor triangle"),
            "outside_anchor_triangle_area_fraction": _fraction_float(
                (area - inside_area) / area, f"{label} outside-anchor-triangle area fraction"
            ),
        }

    polygon_a, region_a = region(bbox_a, anchors_a, "a")
    polygon_b, region_b = region(bbox_b, anchors_b, "b")
    directions = {}
    exact_directions = {}
    for direction, source_polygon, target_polygon, forward, reverse, target_size in (
        ("a_to_b", polygon_a, polygon_b, transform_ab, transform_ba, size_b),
        ("b_to_a", polygon_b, polygon_a, transform_ba, transform_ab, size_a),
    ):
        if source_polygon is None or target_polygon is None:
            directions[direction] = {"status": "UNAVAILABLE_MISSING_REGION"}
        else:
            directions[direction], exact_directions[direction] = _affine_region_direction(
                source_polygon, target_polygon, forward, reverse, target_size, direction,
            )

    if len(exact_directions) == 2:
        forward, reverse = exact_directions["a_to_b"], exact_directions["b_to_a"]
        reciprocal_consistent = (
            forward["coverage_of_mapped"] == reverse["coverage_of_target"]
            and forward["coverage_of_target"] == reverse["coverage_of_mapped"]
        )
        if not reciprocal_consistent:
            raise ArithmeticError("reciprocal affine coverages are inconsistent")
        decision = "REGION_GEOMETRY_CHAIN_CHECKED"
    else:
        reciprocal_consistent = None
        decision = "INCONCLUSIVE_MISSING_REGION"
    return {
        "schema_version": _AFFINE_REGION_GEOMETRY_VERSION,
        "protocol": {
            "method_version": _AFFINE_REGION_GEOMETRY_VERSION,
            "anchor_names": list(_ANCHOR_GEOMETRY_ANCHORS),
            "region_bounds": "integer native-image edge coordinates [x0,y0,x1,y1], exclusive",
        },
        "regions": {"a": region_a, "b": region_b},
        "directions": directions,
        "exact_reciprocal_coverage_consistent": reciprocal_consistent,
        "decision": decision,
    }
