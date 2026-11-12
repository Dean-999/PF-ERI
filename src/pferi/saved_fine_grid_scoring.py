"""Model-free scoring for fine DINO token grids from a saved cache."""

from fractions import Fraction
from numbers import Integral, Real

import numpy as np


_TOKEN_SHAPE = (1024, 384)
_FINE_GRID_SIZE = (32, 32)


def normalize_grid(tokens):
    """Validate and L2-normalize one raw float32 32-by-32 token grid."""
    features = np.asarray(tokens)
    if features.shape != _TOKEN_SHAPE or features.dtype != np.dtype("float32"):
        raise ValueError("tokens must be exactly 1024x384 float32")
    if not np.isfinite(features).all():
        raise ValueError("tokens must contain only finite values")

    normalized = features.astype(np.float64)
    norms = np.linalg.norm(normalized, axis=1)
    if np.any(norms == 0):
        raise ValueError("every token must have a nonzero norm")
    normalized /= norms[:, None]
    return normalized


def grid_cell(point, size, grid):
    """Return a row-major cell for a native point in a half-open crop grid."""
    try:
        x, y = point
        width, height = size
        columns, rows = grid
    except (TypeError, ValueError) as error:
        raise ValueError("point, size and grid must each contain two values") from error
    if (not isinstance(columns, Integral) or not isinstance(rows, Integral)
            or columns <= 0 or rows <= 0):
        raise ValueError("grid dimensions must be positive integers")

    x, y, width, height = map(Fraction, (x, y, width, height))
    if width <= 0 or height <= 0:
        raise ValueError("crop dimensions must be positive")
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("point must lie inside the half-open crop")

    column = x * columns // width
    row = y * rows // height
    return int(row * columns + column)


def foreground_token_candidates(mask, grid=(32, 32)):
    """Retain cells whose conservative native pixel rectangle intersects a mask."""
    support = np.asarray(mask)
    if support.ndim != 2 or support.dtype != np.bool_ or not all(support.shape):
        raise ValueError("mask must be a nonempty two-dimensional boolean array")
    columns, rows = grid
    if any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0 for n in grid):
        raise ValueError("grid dimensions must be positive integers")
    height, width = support.shape
    candidates = np.empty(rows * columns, dtype=bool)
    for row in range(rows):
        y0 = row * height // rows
        y1 = ((row + 1) * height + rows - 1) // rows
        for column in range(columns):
            x0 = column * width // columns
            x1 = ((column + 1) * width + columns - 1) // columns
            candidates[row * columns + column] = support[y0:y1, x0:x1].any()
    return candidates


def fine_prediction(source_normalized, target_normalized, source_token, *, target_candidates=None):
    """Return the first nearest target token and its parent 8-by-8 cell."""
    source = np.asarray(source_normalized)
    target = np.asarray(target_normalized)
    if (source.shape != _TOKEN_SHAPE or target.shape != _TOKEN_SHAPE
            or source.dtype != np.dtype("float64")
            or target.dtype != np.dtype("float64")):
        raise ValueError("normalized grids must each be 1024x384 float64")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("normalized grids must contain only finite values")
    if (not isinstance(source_token, Integral) or isinstance(source_token, bool)
            or not 0 <= source_token < _TOKEN_SHAPE[0]):
        raise ValueError("source_token must be an index from 0 to 1023")

    candidates = np.arange(_TOKEN_SHAPE[0])
    if target_candidates is not None:
        allowed = np.asarray(target_candidates)
        if allowed.shape != (_TOKEN_SHAPE[0],) or allowed.dtype != np.bool_ or not allowed.any():
            raise ValueError("target candidates must be a nonempty 1024-element boolean selection")
        candidates = np.flatnonzero(allowed)
    differences = target[candidates] - source[source_token]
    squared_distances = np.sum(differences * differences, axis=1, dtype=np.float64)
    target_token = int(candidates[np.argmin(squared_distances)])
    row, column = divmod(target_token, _FINE_GRID_SIZE[0])
    parent_cell = (row // 4) * 8 + column // 4
    return target_token, parent_cell


def window_soft_argmax(similarity, *, radius, temperature):
    """Return the local soft-argmax position around the first row-major maximum."""
    scores = np.asarray(similarity)
    if scores.ndim != 2 or not all(scores.shape) or scores.dtype.kind not in "iuf":
        raise ValueError("similarity must be a nonempty two-dimensional real numeric array")
    if not np.isfinite(scores).all():
        raise ValueError("similarity must contain only finite values")
    if not isinstance(radius, Integral) or isinstance(radius, (bool, np.bool_)) or radius < 0:
        raise ValueError("radius must be a nonnegative integer")
    if not isinstance(temperature, Real) or isinstance(temperature, (bool, np.bool_)):
        raise ValueError("temperature must be a finite positive real number")
    try:
        temperature = np.longdouble(temperature)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("temperature must be a finite positive real number") from error
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive real number")

    height, width = scores.shape
    peak_index = int(np.argmax(scores))
    peak_row, peak_column = divmod(peak_index, width)
    x0 = max(0, peak_column - int(radius))
    y0 = max(0, peak_row - int(radius))
    x1 = min(width, peak_column + int(radius) + 1)
    y1 = min(height, peak_row + int(radius) + 1)
    local = scores[y0:y1, x0:x1]
    if local.dtype.kind in "iu":
        differences = (local.astype(object) - local.max()).astype(np.longdouble)
    else:
        local = local.astype(np.longdouble)
        with np.errstate(over="ignore", invalid="ignore"):
            differences = local - local.max()
    if not np.isfinite(differences).all():
        raise ValueError("similarity differences cannot be represented for softmax")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        weights = np.exp(differences / temperature)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("softmax normalization is not representable")
    probabilities = weights / total
    columns = np.arange(x0, x1, dtype=np.longdouble) + np.longdouble(0.5)
    rows = np.arange(y0, y1, dtype=np.longdouble) + np.longdouble(0.5)
    normalized_x = (probabilities.sum(axis=0) @ columns) / width
    normalized_y = (probabilities.sum(axis=1) @ rows) / height
    return {
        "peak_index": peak_index,
        "normalized_xy": [float(normalized_x), float(normalized_y)],
        "window_bounds_xyxy_exclusive": [x0, y0, x1, y1],
    }
