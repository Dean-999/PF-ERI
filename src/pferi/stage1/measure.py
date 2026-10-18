"""Objective image measurements; no usability or blur classification threshold."""

from __future__ import annotations

import numpy as np


def _longest_run(values: np.ndarray) -> tuple[int, int] | None:
    edges = np.diff(np.pad(values.astype(np.int8), (1, 1)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if len(starts) == 0:
        return None
    index = int(np.argmax(ends - starts))
    return int(starts[index]), int(ends[index])


def content_bounds(image: np.ndarray, border_max: int = 20, row_fraction: float = 0.5) -> tuple[int, int, int, int] | None:
    """Find the longest dense image interval on each axis; bounds are x0,y0,x1,y1."""
    present = np.any(image > border_max, axis=2)
    rows = _longest_run(present.mean(axis=1) > row_fraction)
    columns = _longest_run(present.mean(axis=0) > row_fraction)
    if rows is None or columns is None:
        return None
    if rows[1] - rows[0] < image.shape[0] / 2 or columns[1] - columns[0] < image.shape[1] / 2:
        return None
    return columns[0], rows[0], columns[1], rows[1]


def _laplacian_variance(gray: np.ndarray, support: np.ndarray | None = None) -> float | None:
    if min(gray.shape) < 3:
        return None
    center = gray[1:-1, 1:-1]
    values = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * center
    if support is not None:
        interior = support[1:-1, 1:-1] & support[:-2, 1:-1] & support[2:, 1:-1] & support[1:-1, :-2] & support[1:-1, 2:]
        values = values[interior]
    return float(values.var()) if values.size else None


def _region_metrics(rgb: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | None]:
    gray = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    values = gray[mask] if mask is not None else gray.ravel()
    pixels = rgb[mask] if mask is not None else rgb.reshape(-1, 3)
    if values.size == 0:
        return {"brightness": None, "contrast": None, "blur": None, "exposure_clipping": None}
    clipped = np.any((pixels == 0) | (pixels == 255), axis=1)
    return {
        "brightness": float(values.mean()),
        "contrast": float(values.std()),
        "blur": _laplacian_variance(gray, mask),
        "exposure_clipping": float(clipped.mean()),
    }


def measure_image(image: np.ndarray, mask: np.ndarray | None = None, border_max: int = 20,
                  row_fraction: float = 0.5) -> dict[str, object]:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("expected RGB uint8 image")
    height, width = image.shape[:2]
    result: dict[str, object] = {"image_width_px": width, "image_height_px": height}
    bounds = content_bounds(image, border_max, row_fraction)
    if bounds is None:
        result.update(content_width_px=None, content_height_px=None, padding_fraction=None,
                      brightness=None, contrast=None, blur=None, exposure_clipping=None,
                      brightness_animal=None, contrast_animal=None, blur_animal=None,
                      blur_reliable="UNKNOWN", blur_failure_reason="content_region_unresolved")
        return result
    x0, y0, x1, y1 = bounds
    content = image[y0:y1, x0:x1]
    result.update(content_width_px=x1 - x0, content_height_px=y1 - y0,
                  padding_fraction=1 - ((x1 - x0) * (y1 - y0) / (width * height)))
    global_metrics = _region_metrics(content)
    result.update(global_metrics)
    if global_metrics["contrast"] == 0:
        result.update(blur_reliable="false", blur_failure_reason="uniform_intensity")
    elif global_metrics["exposure_clipping"] == 1:
        result.update(blur_reliable="false", blur_failure_reason="complete_exposure_clipping")
    elif global_metrics["blur"] is None:
        result.update(blur_reliable="false", blur_failure_reason="insufficient_spatial_support")
    else:
        result.update(blur_reliable="true", blur_failure_reason="")
    animal = _region_metrics(content, mask[y0:y1, x0:x1]) if mask is not None else {}
    for name in ("brightness", "contrast", "blur"):
        result[f"{name}_animal"] = animal.get(name)
    return result
