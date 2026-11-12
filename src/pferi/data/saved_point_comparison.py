"""Development-only comparison on bound visual costs and provider points."""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from pferi.data.core import read_source, sha256_file, source_path
from pferi.saved_point_scoring import score_point

SOURCES = ("foe_bohemia", "foe_carpaths", "snpa")
DIRECTIONS = ("A_TO_B", "B_TO_A")
TARGETS = ("withers", "tailbase")
NAMES = (*TARGETS, "nose", "throat")
METHODS = ("visual", "position", "affine")
CONFIG = {
    "role": "FIT", "grid_shape": [8, 8], "wall_seconds": 120, "targets": list(TARGETS),
    "tie_rule": "FIRST_ROW_MAJOR_MINIMUM", "reference": "PROVIDER_NOMINAL_CROP_POINT",
}


def digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _bound(path: Path, expected: str, inputs: dict) -> Path:
    if sha256_file(path) != expected:
        raise ValueError(f"input digest differs from saved receipt: {path}")
    inputs[str(path)] = expected
    return path


def _native_points(image: dict, crop: dict, cache: dict, provider: dict) -> tuple[dict, list[int]]:
    binding = crop["source_binding"]
    x0, y0, x1, y1 = binding["bbox_xyxy_exclusive"]
    width, height = x1 - x0, y1 - y0
    size = [width, height]
    if (image["role"] != cache["source_role"] or crop["crop_size"] != size
            or cache["crop_size"] != size or cache["source_bbox_xyxy_exclusive"] != [x0, y0, x1, y1]
            or cache["crop_artifact_sha256"] != crop["crop_artifact_sha256"]
            or cache["crop_rgb_sha256"] != binding["crop_rgb_sha256"]
            or cache["source_image_sha256"] != image["source_image_sha256"]
            or binding["source_image_sha256"] != image["source_image_sha256"]
            or cache["source_mask_rle_sha256"] != image["mask_sha256"]
            or binding["source_mask_rle_sha256"] != image["mask_sha256"]
            or cache["source"] != image["source"]
            or width <= 0 or height <= 0):
        raise ValueError(f"crop and feature bindings disagree: {image['image_id']}")
    token = cache["input_binding"]
    rows, cols = np.indices((32, 32))
    expected = np.stack((cols * width, rows * height, (cols + 1) * width,
                         (rows + 1) * height), axis=-1).reshape(1024, 4) / 32
    if (token["orientation"] != "AS_DELIVERED_RGB" or token["native_size"] != size
            or token["token_grid_shape"] != [32, 32]
            or np.asarray(token["token_bounds_xyxy_exclusive"]).shape != expected.shape
            or not np.allclose(token["token_bounds_xyxy_exclusive"], expected, atol=1e-10, rtol=0)):
        raise ValueError(f"crop coordinate convention disagrees: {image['image_id']}")
    if (provider["source"], provider["unique_name"], provider["encounter"]) != (
        image["source"], image["individual_id"], image["encounter_id"],
    ):
        raise ValueError(f"provider row disagrees: {image['image_id']}")
    pose = json.loads(provider["pose"]) if provider["pose"].strip() else {}
    if not isinstance(pose, dict):
        raise ValueError(f"invalid pose dictionary: {image['image_id']}")
    points = {}
    for name in NAMES:
        if name not in pose:
            continue
        xy = pose[name]
        if (not isinstance(xy, list) or len(xy) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in xy)):
            raise ValueError(f"invalid point {name}: {image['image_id']}")
        x, y = (Fraction(str(v)) for v in xy)
        if x0 <= x < x1 and y0 <= y < y1:
            points[name] = (x - x0, y - y0)
    return points, size


def _by_stratum(rows: list[dict]) -> list[dict]:
    output = []
    for source, direction, name in product(SOURCES, DIRECTIONS, TARGETS):
        subset = [r for r in rows if (r["source"], r["direction"], r["landmark"]) == (
            source, direction, name)]
        hits = {method: sum(r[f"{method}_cell"] == r["reference_cell"] for r in subset)
                for method in METHODS}
        paired = {}
        for baseline in METHODS[1:]:
            visual_only = sum(r["visual_cell"] == r["reference_cell"]
                              and r[f"{baseline}_cell"] != r["reference_cell"] for r in subset)
            baseline_only = sum(r["visual_cell"] != r["reference_cell"]
                                and r[f"{baseline}_cell"] == r["reference_cell"] for r in subset)
            paired[baseline] = {"visual_only": visual_only, "baseline_only": baseline_only,
                                "net_visual_hits": visual_only - baseline_only}
        output.append({"source": source, "direction": direction, "landmark": name,
                       "pair_count": len(subset), "hits": hits, "paired": paired,
                       "endpoint_group_count": len({g for r in subset for g in r["groups"]}),
                       "affine_extrapolated": sum(r["affine_extrapolated"] for r in subset),
                       "affine_out_of_crop": sum(r["affine_cell"] is None for r in subset)})
    return output


def compare(folder: Path) -> dict:
    run_path = folder / "run.json"
    run_bytes = run_path.read_bytes()
    run = json.loads(run_bytes)
    if (run["status"] != "COMPLETED" or run["producer_kind"] != "PINNED_DINOV2_USER_LOCAL"
            or run["method_version"] != "pferi.fixed_spatial_crossing_features.1"
            or digest(run["input_manifest"]) != run["input_manifest_sha256"]):
        raise ValueError("saved visual cost receipt is incomplete or incompatible")
    inputs = {str(run_path): hashlib.sha256(run_bytes).hexdigest()}
    paths = {}
    for name in ("score:plan.json", "score:image_metadata.json", "score_input:metadata_csv",
                 "target:targets.json", "cache:plan.json"):
        ref = run["input_manifest"][name]
        paths[name] = _bound(Path(ref["path"]), ref["sha256"], inputs)
    array_path = _bound(folder / "features.npz", run["artifacts_sha256"]["features.npz"], inputs)
    plan = json.loads(paths["score:plan.json"].read_bytes())
    crops = {r["image_id"]: r for r in json.loads(paths["score:image_metadata.json"].read_bytes())["images"]}
    cache = {r["image_id"]: r for r in json.loads(paths["cache:plan.json"].read_bytes())["images"]}
    targets = json.loads(paths["target:targets.json"].read_bytes())["pairs"]
    provider = {source_path(row["path"]): row for _, row in read_source(paths["score_input:metadata_csv"])}
    with np.load(array_path, allow_pickle=False) as arrays:
        image_ids, pair_ids = arrays["image_ids"], arrays["pair_ids"]
        indices, costs = arrays["pair_indices"], arrays["costs"]
    if (image_ids.ndim != 1 or image_ids.dtype.kind != "U" or pair_ids.dtype.kind != "U"
            or pair_ids.tolist() != [t["pair_id"] for t in targets]
            or len(set(pair_ids)) != len(targets) or len(set(image_ids)) != len(image_ids)
            or set(image_ids) != plan["images"].keys() or set(image_ids) != crops.keys()
            or set(image_ids) != cache.keys()
            or indices.shape != (len(targets), 2) or indices.dtype != np.dtype("int64")
            or np.any(indices < 0) or np.any(indices >= len(image_ids))
            or costs.shape != (len(targets), 64, 64) or costs.dtype != np.dtype("float64")):
        raise ValueError("saved cost matrix rows or image indices do not bind to the frozen inputs")
    if image_ids[indices].tolist() != [[t["image_a"], t["image_b"]] for t in targets]:
        raise ValueError("saved cost matrix axes disagree with ordered pair endpoints")
    if [(t["pair_id"], t["image_a"], t["image_b"], t["role"]) for t in targets] != [
        (t["pair_id"], t["image_a"], t["image_b"], t["role"]) for t in plan["pairs"]
    ]:
        raise ValueError("saved score plan and targets disagree")
    points = {
        i: _native_points(image, crops[i], cache[i], provider[image["source_path"]])
        for i, image in plan["images"].items() if image["role"] == "FIT"
    }

    rows = []
    accounting = {s: dict(fit_pairs=0, missing_four_points=0, collinear_point_comparisons=0)
                  for s in SOURCES}
    for t, matrix in zip(targets, costs, strict=True):
        if t["role"] != "FIT":
            continue
        a, b = (t["image_a"], t["image_b"])
        ia, ib = plan["images"][a], plan["images"][b]
        source = ia["source"]
        if ib["source"] != source or a == b:
            raise ValueError(f"invalid FIT endpoints: {t['pair_id']}")
        counts = accounting[source]
        counts["fit_pairs"] += 1
        if len(points[a][0]) != len(NAMES) or len(points[b][0]) != len(NAMES):
            counts["missing_four_points"] += 1
            continue
        if not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError(f"invalid visual costs: {t['pair_id']}")
        for direction, first, second, values in (
            ("A_TO_B", a, b, matrix), ("B_TO_A", b, a, matrix.T),
        ):
            first_points, first_size = points[first]
            second_points, second_size = points[second]
            for name in TARGETS:
                result = score_point(values, first_points, second_points, first_size, second_size, name)
                if result is None:
                    counts["collinear_point_comparisons"] += 1
                    continue
                rows.append({"pair_id": t["pair_id"], "source": source, "direction": direction,
                             "landmark": name, "image_ids": [first, second],
                             "groups": [ia["group_id"], ib["group_id"]], **result})

    strata = _by_stratum(rows)
    covered = [s for s in strata if s["source"] != "foe_bohemia"]
    status = "INCONCLUSIVE" if not all(s["pair_count"] for s in covered) else (
        "CONSISTENT_DESCRIPTIVE_LEAD" if all(
            p["net_visual_hits"] > 0 for s in covered for p in s["paired"].values()
        ) else "NO_CONSISTENT_DESCRIPTIVE_LEAD"
    )
    return {"status": status, "accounting": accounting, "strata": strata, "rows": rows,
            "input_manifest": inputs, "input_manifest_sha256": digest(inputs)}
