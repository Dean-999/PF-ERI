"""Model-free cell scoring for saved costs and four native crop landmarks."""

from fractions import Fraction


_LANDMARKS = ("nose", "throat", "withers", "tailbase")
_GRID_SIZE = 8


def _cell(point, size):
    x, y = point
    width, height = size
    column = (Fraction(x) * _GRID_SIZE // width)
    row = (Fraction(y) * _GRID_SIZE // height)
    return int(row * _GRID_SIZE + column)


def _affine_weights(point, anchors):
    (x0, y0), (x1, y1), (x2, y2) = (tuple(map(Fraction, anchors[name])) for name in anchors)
    x, y = map(Fraction, point)
    dx1, dy1 = x1 - x0, y1 - y0
    dx2, dy2 = x2 - x0, y2 - y0
    determinant = dx1 * dy2 - dx2 * dy1
    if determinant == 0:
        return None
    dx, dy = x - x0, y - y0
    weight1 = (dx * dy2 - dx2 * dy) / determinant
    weight2 = (dx1 * dy - dx * dy1) / determinant
    return 1 - weight1 - weight2, weight1, weight2


def score_point(costs, source_points, target_points, source_size, target_size, landmark):
    """Score one target landmark using source-row costs, normalized position, and affine transfer.

    Inputs are validated by the caller. Cell indices use row-major 8-by-8 half-open
    partitions of each crop; affine fitting excludes ``landmark`` on both sides.
    """
    source_cell = _cell(source_points[landmark], source_size)
    reference_cell = _cell(target_points[landmark], target_size)
    visual_costs = costs[source_cell]
    visual_min = min(visual_costs)
    visual_minima = [index for index, cost in enumerate(visual_costs) if cost == visual_min]

    anchors = {name: source_points[name] for name in _LANDMARKS if name != landmark}
    target_anchors = {name: target_points[name] for name in anchors}
    weights = _affine_weights(source_points[landmark], anchors)
    if weights is None or _affine_weights(target_points[landmark], target_anchors) is None:
        return None

    mapped = tuple(
        sum((weight * Fraction(target_anchors[name][axis])
             for weight, name in zip(weights, anchors)), Fraction(0))
        for axis in range(2)
    )
    width, height = target_size
    affine_inside = 0 <= mapped[0] < width and 0 <= mapped[1] < height
    affine_cell = _cell(mapped, target_size) if affine_inside else None

    return {
        "reference_cell": reference_cell,
        "source_cell": source_cell,
        "visual_cell": visual_minima[0],
        "position_cell": source_cell,
        "affine_cell": affine_cell,
        "affine_extrapolated": any(weight < 0 for weight in weights),
        "visual_tie_count": len(visual_minima),
    }
