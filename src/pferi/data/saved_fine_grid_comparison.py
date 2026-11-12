"""Compare fine and pooled matching on one bound development cohort."""

import hashlib
import json
from collections import Counter
from itertools import product
from math import fsum, hypot
from pathlib import Path

import numpy as np

from pferi.data.core import read_source, sha256_file, source_path
from pferi.data.saved_point_comparison import (
    DIRECTIONS, NAMES, SOURCES, TARGETS, _bound, _native_points, digest,
)
from pferi.mask_qa import decode_mask
from pferi.saved_fine_grid_scoring import (
    fine_prediction, foreground_token_candidates, grid_cell, normalize_grid, window_soft_argmax,
)
from pferi.saved_point_scoring import _affine_weights

POINT_REPORT = Path("outputs/m2/saved_point_comparison/report.json")
CONFIG = {
    "point_report_sha256": "632c64343b336685151b6eb699408e306ac5657ede6c384b709958fe25da4eda",
    "role": "TUNE", "wall_seconds": 120, "query_grid": [32, 32], "reference_grid": [8, 8],
    "targets": list(TARGETS), "tie_rule": "FIRST_ROW_MAJOR_MINIMUM",
}


def _hit_counts(rows: list[dict]) -> dict:
    counts = Counter((r["coarse_cell"] == r["reference_cell"],
                      r["fine_parent_cell"] == r["reference_cell"]) for r in rows)
    return {"queries": len(rows), "coarse_hits": counts[True, True] + counts[True, False],
            "fine_hits": counts[True, True] + counts[False, True], "fine_only": counts[False, True],
            "coarse_only": counts[True, False], "net_hits": counts[False, True] - counts[True, False]}


def summarize(rows: list[dict]) -> tuple[str, list[dict]]:
    strata = []
    for source, direction in product(SOURCES, DIRECTIONS):
        subset = [r for r in rows if (r["source"], r["direction"]) == (source, direction)]
        groups = sorted({g for r in subset for g in r["groups"]})
        strata.append({
            "source": source, "direction": direction, "endpoint_groups": groups,
            **_hit_counts(subset),
            "by_landmark": {name: _hit_counts([r for r in subset if r["landmark"] == name])
                            for name in TARGETS},
            "leave_one_group_out": {g: _hit_counts([r for r in subset if g not in r["groups"]])
                                    for g in groups},
        })
    covered = [r for r in strata if r["source"] != "foe_bohemia"]
    if not all(r["queries"] for r in covered) or any(
        not omitted["queries"] for r in covered for omitted in r["leave_one_group_out"].values()
    ):
        status = "INCONCLUSIVE"
    elif all(r["net_hits"] > 0 and all(x["net_hits"] >= 0 for x in r["leave_one_group_out"].values())
             for r in covered):
        status = "ADVANCE_DEVELOPMENT_CANDIDATE"
    else:
        status = "NO_CONSISTENT_DEVELOPMENT_GAIN"
    return status, strata


def _context(inputs: dict) -> dict:
    prior = json.loads(_bound(POINT_REPORT, CONFIG["point_report_sha256"], inputs).read_bytes())
    manifest = prior["input_manifest"]
    if digest(manifest) != prior["input_manifest_sha256"]:
        raise ValueError("frozen point input manifest is inconsistent")
    paths = {Path(path).name: _bound(Path(path), sha, inputs)
             for path, sha in manifest.items() if Path(path).name not in ("run.json", "plan.json")}
    plan = json.loads(next(_bound(Path(path), sha, inputs).read_bytes() for path, sha in manifest.items()
                           if path.endswith("/scores/plan.json")))
    feature_run = json.loads(next(_bound(Path(path), sha, inputs).read_bytes() for path, sha in manifest.items()
                                  if path.endswith("/features/run.json")))
    refs = feature_run["input_manifest"]
    if digest(refs) != feature_run["input_manifest_sha256"]:
        raise ValueError("frozen feature manifest is inconsistent")
    cache_paths = {name: _bound(Path(refs[f"cache:{name}"]["path"]), refs[f"cache:{name}"]["sha256"], inputs)
                   for name in ("run.json", "plan.json", "patch_features.npz")}
    cache_run = json.loads(cache_paths["run.json"].read_bytes())
    if (cache_run["status"] != "COMPLETED" or cache_run["producer_kind"] != "PINNED_DINOV2_USER_LOCAL"
            or any(cache_run["artifacts_sha256"][name] != refs[f"cache:{name}"]["sha256"]
                   for name in ("plan.json", "patch_features.npz"))):
        raise ValueError("fine patch cache is not the completed source of the pooled features")
    cache_plan = json.loads(cache_paths["plan.json"].read_bytes())
    cache_images = {r["image_id"]: r for r in cache_plan["images"]}
    crops = {r["image_id"]: r for r in json.loads(paths["image_metadata.json"].read_bytes())["images"]}
    provider = {source_path(r["path"]): r for _, r in read_source(paths["czechlynx_real.csv"])}
    targets = json.loads(paths["targets.json"].read_bytes())["pairs"]
    pair_fields = ("pair_id", "image_a", "image_b", "role")
    if [tuple(t[k] for k in pair_fields) for t in targets] != [
        tuple(t[k] for k in pair_fields) for t in plan["pairs"]
    ]:
        raise ValueError("frozen pair plan and targets disagree")
    with np.load(paths["features.npz"], allow_pickle=False) as data:
        coarse_ids, pair_ids, indices, costs = (data[k] for k in ("image_ids", "pair_ids", "pair_indices", "costs"))
    with np.load(cache_paths["patch_features.npz"], allow_pickle=False) as data:
        raw_ids, tokens = data["image_ids"], data["patch_features"]
    if (list(raw_ids) != list(cache_images) or list(raw_ids) != cache_run["selected_image_ids"]
            or len(set(raw_ids)) != len(raw_ids) or set(raw_ids) != plan["images"].keys()
            or tokens.shape != (len(raw_ids), 1024, 384) or tokens.dtype != np.float32
            or len(set(coarse_ids)) != len(coarse_ids) or set(coarse_ids) != set(raw_ids)
            or pair_ids.tolist() != [t["pair_id"] for t in targets]
            or len(set(pair_ids)) != len(pair_ids)
            or indices.shape != (len(targets), 2) or indices.dtype != np.int64
            or np.any(indices < 0) or np.any(indices >= len(coarse_ids))
            or costs.shape != (len(targets), 64, 64) or costs.dtype != np.float64
            or coarse_ids[indices].tolist() != [[t["image_a"], t["image_b"]] for t in targets]):
        raise ValueError("saved array axes are inconsistent with the exact cache and pair IDs")
    return {"plan": plan, "crops": crops, "cache_images": cache_images,
            "provider": provider, "targets": targets, "costs": costs,
            "tokens": tokens, "raw_ids": raw_ids}


def compare(inputs: dict) -> dict:
    context = _context(inputs)
    plan, crops, cache_images, provider, targets, costs, tokens, raw_ids = (
        context[k] for k in ("plan", "crops", "cache_images", "provider",
                             "targets", "costs", "tokens", "raw_ids")
    )
    token_index = {i: k for k, i in enumerate(raw_ids)}
    points = {
        i: _native_points(r, crops[i], cache_images[i], provider[r["source_path"]])
        for i, r in plan["images"].items() if r["role"] == "TUNE"
    }
    normalized = {}
    accounting = Counter()
    rows = []
    for pair, matrix in zip(targets, costs, strict=True):
        if pair["role"] != "TUNE":
            continue
        a, b = pair["image_a"], pair["image_b"]
        ia, ib = plan["images"][a], plan["images"][b]
        source = ia["source"]
        if source != ib["source"] or a == b or any(
            plan["group_roles"][r["group_id"]] != "TUNE" for r in (ia, ib)
        ):
            raise ValueError(f"invalid TUNE endpoint binding: {pair['pair_id']}")
        accounting[source, "pairs"] += 1
        if any(len(points[i][0]) != len(NAMES) for i in (a, b)):
            accounting[source, "missing_four_points"] += 1
            continue
        if any(_affine_weights(points[i][0][name], {k: v for k, v in points[i][0].items() if k != name})
               is None for i in (a, b) for name in TARGETS):
            accounting[source, "collinear_pairs"] += 1
            continue
        if not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError(f"invalid pooled costs: {pair['pair_id']}")
        for i in (a, b):
            if i not in normalized:
                normalized[i] = normalize_grid(tokens[token_index[i]])
        accounting[source, "eligible_pairs"] += 1
        for direction, i, j, values in (("A_TO_B", a, b, matrix), ("B_TO_A", b, a, matrix.T)):
            pi, si = points[i]
            pj, sj = points[j]
            for name in TARGETS:
                coarse = grid_cell(pi[name], si, (8, 8))
                token = grid_cell(pi[name], si, (32, 32))
                fine, parent = fine_prediction(normalized[i], normalized[j], token)
                rows.append({
                    "pair_id": pair["pair_id"], "source": source, "direction": direction, "landmark": name,
                    "image_ids": [i, j], "groups": [ia["group_id"], ib["group_id"]],
                    "source_cell": coarse, "source_token": token, "target_token": fine,
                    "coarse_cell": int(np.argmin(values[coarse])), "fine_parent_cell": parent,
                    "reference_cell": grid_cell(pj[name], sj, (8, 8)),
                })
    if [accounting[s, "eligible_pairs"] for s in SOURCES] != [0, 28, 18] or len(rows) != 184:
        raise ValueError("eligible support differs from the frozen 46-pair preflight")
    status, strata = summarize(rows)
    return {"status": status, "strata": strata, "rows": rows,
            "accounting": {s: {k: accounting[s, k] for k in
                              ("pairs", "missing_four_points", "collinear_pairs", "eligible_pairs")}
                           for s in SOURCES}}


FOREGROUND_PLAN = Path("outputs/m2/foreground_point_comparison/plan.json")
FOREGROUND_CONFIG = {
    **CONFIG, "role": "FIT", "arms": ["coarse", "coarse_masked", "fine", "fine_masked"],
    "candidate_rule": "ANY_PROVIDER_FOREGROUND_IN_NATIVE_FLOOR_CEIL_RECTANGLE",
    "excluded_reference": "REPAIR_REQUIRED_FULL_DENOMINATOR",
    "admission": "FINE_MASKED_EXCEEDS_FINE_AND_MASKED_COARSE_WITHOUT_GROUP_REVERSAL",
}


def _foreground_queries(context: dict) -> tuple[list[dict], dict]:
    plan, provider = context["plan"], context["provider"]
    points = {
        i: _native_points(row, context["crops"][i], context["cache_images"][i],
                          provider[row["source_path"]])
        for i, row in plan["images"].items() if row["role"] == "FIT"
    }
    candidates = {}
    queries = []
    for index, pair in enumerate(context["targets"]):
        if pair["role"] != "FIT":
            continue
        a, b = pair["image_a"], pair["image_b"]
        ia, ib = plan["images"][a], plan["images"][b]
        if ia["source"] != ib["source"] or a == b or any(
            plan["group_roles"][row["group_id"]] != "FIT" for row in (ia, ib)
        ):
            raise ValueError("invalid FIT pair in the frozen foreground cohort")
        if any(len(points[i][0]) != len(NAMES) for i in (a, b)):
            continue
        if any(_affine_weights(points[i][0][name], {k: v for k, v in points[i][0].items() if k != name})
               is None for i in (a, b) for name in TARGETS):
            continue
        for i in (a, b):
            if i not in candidates:
                image = plan["images"][i]
                mask_text = provider[image["source_path"]]["mask"]
                if hashlib.sha256(mask_text.encode()).hexdigest() != image["mask_sha256"]:
                    raise ValueError(f"provider mask differs from frozen input: {i}")
                mask = decode_mask(mask_text)
                binding = context["crops"][i]["source_binding"]
                if list(mask.shape[::-1]) != binding["native_size"] or not mask.any():
                    raise ValueError(f"invalid native mask canvas: {i}")
                ys, xs = np.nonzero(mask)
                box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                if box != binding["bbox_xyxy_exclusive"]:
                    raise ValueError(f"provider mask crop differs from frozen input: {i}")
                l, t, r, btm = box
                crop_mask = mask[t:btm, l:r]
                candidates[i] = {
                    "coarse": foreground_token_candidates(crop_mask, (8, 8)),
                    "fine": foreground_token_candidates(crop_mask, (32, 32)),
                }
        for direction, i, j in (("A_TO_B", a, b), ("B_TO_A", b, a)):
            pi, si = points[i]
            pj, sj = points[j]
            for name in TARGETS:
                reference = grid_cell(pj[name], sj, (8, 8))
                reference_token = grid_cell(pj[name], sj, (32, 32))
                queries.append({
                    "pair_id": pair["pair_id"], "pair_index": index,
                    "source": ia["source"], "direction": direction, "landmark": name,
                    "groups": [ia["group_id"], ib["group_id"]], "image_ids": [i, j],
                    "source_cell": grid_cell(pi[name], si, (8, 8)),
                    "source_token": grid_cell(pi[name], si, (32, 32)),
                    "reference_cell": reference, "reference_token": reference_token,
                    "reference_fine_allowed": bool(candidates[j]["fine"][reference_token]),
                    "reference_coarse_allowed": bool(candidates[j]["coarse"][reference]),
                })
    counts = {s: len({r["pair_id"] for r in queries if r["source"] == s}) for s in SOURCES}
    if list(counts.values()) != [0, 170, 64] or len(queries) != 936:
        raise ValueError("foreground cohort differs from the frozen 234-pair FIT scope")
    return queries, candidates


def prepare_foreground(inputs: dict) -> dict:
    queries, _ = _foreground_queries(_context(inputs))
    excluded = sum(not r["reference_fine_allowed"] or not r["reference_coarse_allowed"] for r in queries)
    return {
        "status": "REPAIR_REQUIRED" if excluded else "PREPARED",
        "query_count": len(queries), "eligible_pair_count": len({r["pair_id"] for r in queries}),
        "excluded_reference_count": excluded, "queries": queries,
    }


def _foreground_counts(rows: list[dict]) -> dict:
    result = {"queries": len(rows)}
    for resolution, baseline, masked in (
        ("coarse", "coarse_cell", "coarse_masked_cell"),
        ("fine", "fine_parent_cell", "fine_masked_parent_cell"),
    ):
        original_hits = sum(r[baseline] == r["reference_cell"] for r in rows)
        masked_hits = sum(r[masked] == r["reference_cell"] for r in rows)
        result[resolution] = {
            "original_hits": original_hits, "masked_hits": masked_hits,
            "net_hits": masked_hits - original_hits,
            "masked_only": sum(r[masked] == r["reference_cell"] and r[baseline] != r["reference_cell"]
                               for r in rows),
            "original_only": sum(r[baseline] == r["reference_cell"] and r[masked] != r["reference_cell"]
                                 for r in rows),
            "unavailable": sum(r[masked] is None for r in rows),
        }
    return result


def summarize_foreground(rows: list[dict]) -> tuple[str, list[dict]]:
    strata = []
    for source, direction in product(SOURCES, DIRECTIONS):
        subset = [r for r in rows if (r["source"], r["direction"]) == (source, direction)]
        groups = sorted({g for r in subset for g in r["groups"]})
        strata.append({
            "source": source, "direction": direction, "endpoint_groups": groups,
            **_foreground_counts(subset),
            "by_landmark": {name: _foreground_counts([r for r in subset if r["landmark"] == name])
                            for name in TARGETS},
            "leave_one_group_out": {g: _foreground_counts([r for r in subset if g not in r["groups"]])
                                    for g in groups},
        })
    covered = [s for s in strata if s["source"] != "foe_bohemia"]
    if any(not r["reference_fine_allowed"] or not r["reference_coarse_allowed"] for r in rows):
        status = "REPAIR_REQUIRED"
    elif not all(s["queries"] for s in covered) or any(
        not x["queries"] for s in covered for x in s["leave_one_group_out"].values()
    ):
        status = "INCONCLUSIVE"
    elif all(
        s["fine"]["net_hits"] > 0
        and s["fine"]["masked_hits"] > s["coarse"]["masked_hits"]
        and s["coarse"]["net_hits"] >= 0
        and all(
            x["fine"]["net_hits"] >= 0 and x["coarse"]["net_hits"] >= 0
            and x["fine"]["masked_hits"] >= x["coarse"]["masked_hits"]
            for x in s["leave_one_group_out"].values()
        ) for s in covered
    ):
        status = "ADVANCE_DEVELOPMENT_CANDIDATE"
    else:
        status = "NO_CONSISTENT_DEVELOPMENT_GAIN"
    return status, strata


def compare_foreground(inputs: dict) -> dict:
    plan_bytes = FOREGROUND_PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    if (plan["schema_version"] != "pferi.foreground_point_plan.1" or plan["status"] != "PREPARED"
            or plan["config"] != FOREGROUND_CONFIG
            or digest(plan["config"]) != plan["config_sha256"]
            or digest(plan["input_manifest"]) != plan["input_manifest_sha256"]):
        raise ValueError("foreground plan is not prepared under the elected configuration")
    for filename, expected in plan["implementation_sha256"].items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError(f"foreground implementation differs from prepared plan: {filename}")
    context = _context(inputs)
    queries, candidates = _foreground_queries(context)
    if plan["input_manifest"] != inputs or plan["queries"] != queries:
        raise ValueError("foreground input or reference cohort differs from the prepared plan")
    excluded = sum(not r["reference_fine_allowed"] or not r["reference_coarse_allowed"] for r in queries)
    if excluded or plan["excluded_reference_count"] != excluded:
        raise ValueError("foreground plan excludes references or misstates the exclusion count")
    if (plan["query_count"] != len(queries)
            or plan["eligible_pair_count"] != len({r["pair_id"] for r in queries})):
        raise ValueError("foreground plan reference counts differ from the exact cohort")
    inputs[str(FOREGROUND_PLAN)] = hashlib.sha256(plan_bytes).hexdigest()
    token_index = {image: i for i, image in enumerate(context["raw_ids"])}
    normalized = {}
    rows = []
    for query in queries:
        i, j = query["image_ids"]
        matrix = context["costs"][query["pair_index"]]
        if query["direction"] == "B_TO_A":
            matrix = matrix.T
        if not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError("invalid pooled costs in the prepared foreground cohort")
        for image in (i, j):
            if image not in normalized:
                normalized[image] = normalize_grid(context["tokens"][token_index[image]])
        fine, fine_parent = fine_prediction(normalized[i], normalized[j], query["source_token"])
        allowed_fine = candidates[j]["fine"]
        fine_masked = fine_masked_parent = None
        if allowed_fine.any():
            fine_masked, fine_masked_parent = fine_prediction(
                normalized[i], normalized[j], query["source_token"], target_candidates=allowed_fine,
            )
        costs = matrix[query["source_cell"]]
        allowed_coarse = np.flatnonzero(candidates[j]["coarse"])
        coarse_masked = (int(allowed_coarse[np.argmin(costs[allowed_coarse])])
                         if len(allowed_coarse) else None)
        rows.append({
            **query, "coarse_cell": int(np.argmin(costs)), "coarse_masked_cell": coarse_masked,
            "fine_token": fine, "fine_parent_cell": fine_parent,
            "fine_masked_token": fine_masked, "fine_masked_parent_cell": fine_masked_parent,
        })
    status, strata = summarize_foreground(rows)
    return {"status": status, "strata": strata, "rows": rows, "query_count": len(rows)}


WINDOW_PLAN = Path("outputs/m2/window_point_comparison/plan.json")
WINDOW_REPORT = Path("outputs/m2/window_point_comparison/report.json")
WINDOW_CONFIG = {
    "foreground_report_sha256": "7b2887593a15fa657c18b49db66dee0bf9a66b3ee58a8486ff21eadf3e92453f",
    "role": "FIT", "wall_seconds": 120, "query_grid": [32, 32], "reference_grid": [8, 8],
    "arms": ["hard", "soft", "uniform"], "radius": 2, "temperature": 0.02,
    "radius_transfer": "FLOOR_32_TIMES_5_OVER_60_TOKEN_CENTER_OFFSETS",
    "similarity": "NEGATIVE_HALF_NORMALIZED_SQUARED_EUCLIDEAN_DISTANCE",
    "admission": "SOFT_EXCEEDS_BOTH_CONTROLS_IN_EACH_STRATUM_WITHOUT_GROUP_REVERSAL",
    "secondary_error": "NATIVE_EUCLIDEAN_DISTANCE_DIVIDED_BY_TARGET_CROP_DIAGONAL",
    "reference_denominator": "ALL_936_ORIGINAL_FIT_QUERIES",
}


def _window_queries(context: dict, inputs: dict) -> list[dict]:
    path = Path("outputs/m2/foreground_point_comparison/report.json")
    prior = json.loads(_bound(path, WINDOW_CONFIG["foreground_report_sha256"], inputs).read_bytes())
    images = context["plan"]["images"]
    target_points = {}
    queries = []
    fields = ("pair_id", "source", "direction", "landmark", "image_ids", "groups", "source_token",
              "reference_cell", "fine_token", "fine_parent_cell")
    for row in prior["rows"]:
        i, j = row["image_ids"]
        if any(images[k]["role"] != "FIT" for k in (i, j)):
            raise ValueError("window reference endpoint is outside original FIT")
        if j not in target_points:
            image = images[j]
            target_points[j] = _native_points(
                image, context["crops"][j], context["cache_images"][j],
                context["provider"][image["source_path"]],
            )
        points, size = target_points[j]
        point = points[row["landmark"]]
        if grid_cell(point, size, (8, 8)) != row["reference_cell"]:
            raise ValueError("window native reference differs from frozen parent cell")
        queries.append({**{k: row[k] for k in fields}, "target_size": size,
                        "reference_xy": [float(p / s) for p, s in zip(point, size, strict=True)]})
    counts = [sum(r["source"] == s and r["direction"] == d for r in queries)
              for s, d in product(SOURCES, DIRECTIONS)]
    if counts != [0, 0, 340, 340, 128, 128] or len({r["pair_id"] for r in queries}) != 234:
        raise ValueError("window cohort differs from the frozen 234-pair FIT scope")
    return queries


def prepare_window(inputs: dict) -> dict:
    queries = _window_queries(_context(inputs), inputs)
    return {"status": "PREPARED", "query_count": len(queries), "eligible_pair_count": 234,
            "queries": queries}


def _score_window_query(query: dict, source: np.ndarray, target: np.ndarray) -> dict:
    differences = target - source[query["source_token"]]
    distances = np.sum(differences * differences, axis=1, dtype=np.float64)
    refined = window_soft_argmax((-0.5 * distances).reshape(32, 32),
                                radius=WINDOW_CONFIG["radius"], temperature=WINDOW_CONFIG["temperature"])
    peak = refined["peak_index"]
    row, column = divmod(peak, 32)
    if peak != query["fine_token"] or (row // 4) * 8 + column // 4 != query["fine_parent_cell"]:
        raise ValueError("window hard peak differs from the frozen unmasked baseline")
    x0, y0, x1, y1 = refined["window_bounds_xyxy_exclusive"]
    positions = {"hard": [(column + 0.5) / 32, (row + 0.5) / 32],
                 "soft": refined["normalized_xy"], "uniform": [(x0 + x1) / 64, (y0 + y1) / 64]}
    ref = query["reference_xy"]
    width, height = query["target_size"]
    errors = {arm: hypot((xy[0] - ref[0]) * width, (xy[1] - ref[1]) * height) / hypot(width, height)
              for arm, xy in positions.items()}
    return {**query, "positions": positions,
            "cells": {arm: grid_cell(xy, (1, 1), (8, 8)) for arm, xy in positions.items()},
            "normalized_native_error": errors, "window_bounds_xyxy_exclusive": [x0, y0, x1, y1],
            "reference_in_window_hull": bool((x0 + 0.5) / 32 <= ref[0] <= (x1 - 0.5) / 32
                                             and (y0 + 0.5) / 32 <= ref[1] <= (y1 - 0.5) / 32)}


def _window_counts(rows: list[dict]) -> dict:
    hits = {arm: sum(r["cells"][arm] == r["reference_cell"] for r in rows)
            for arm in WINDOW_CONFIG["arms"]}
    return {"queries": len(rows), "hits": hits,
            "reference_in_window_hull": sum(r["reference_in_window_hull"] for r in rows),
            "mean_normalized_native_error": {
                arm: fsum(r["normalized_native_error"][arm] for r in rows) / len(rows) if rows else None
                for arm in WINDOW_CONFIG["arms"]},
            "soft_vs_control": {arm: {
                "net_hits": hits["soft"] - hits[arm],
                "gained": sum(r["cells"]["soft"] == r["reference_cell"]
                              and r["cells"][arm] != r["reference_cell"] for r in rows),
                "lost": sum(r["cells"]["soft"] != r["reference_cell"]
                            and r["cells"][arm] == r["reference_cell"] for r in rows),
            } for arm in ("hard", "uniform")}}


def summarize_window(rows: list[dict]) -> tuple[str, list[dict]]:
    strata = []
    for source, direction in product(SOURCES, DIRECTIONS):
        subset = [r for r in rows if (r["source"], r["direction"]) == (source, direction)]
        groups = sorted({g for r in subset for g in r["groups"]})
        strata.append({"source": source, "direction": direction, "endpoint_groups": groups,
                       **_window_counts(subset),
                       "by_landmark": {name: _window_counts([r for r in subset if r["landmark"] == name])
                                       for name in TARGETS},
                       "leave_one_group_out": {
                           g: _window_counts([r for r in subset if g not in r["groups"]]) for g in groups}})
    covered = [s for s in strata if s["source"] != "foe_bohemia"]
    if not all(s["queries"] for s in covered) or any(
        not x["queries"] for s in covered for x in s["leave_one_group_out"].values()
    ):
        status = "INCONCLUSIVE"
    elif all(s["hits"]["soft"] > s["hits"][arm] and all(
        x["hits"]["soft"] >= x["hits"][arm] for x in s["leave_one_group_out"].values()
    ) for s in covered for arm in ("hard", "uniform")):
        status = "ADVANCE_DEVELOPMENT_CANDIDATE"
    else:
        status = "NO_CONSISTENT_DEVELOPMENT_GAIN"
    return status, strata


def compare_window(inputs: dict) -> dict:
    plan_bytes = WINDOW_PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    if (plan["schema_version"] != "pferi.window_point_plan.1" or plan["status"] != "PREPARED"
            or plan["config"] != WINDOW_CONFIG or digest(plan["config"]) != plan["config_sha256"]
            or digest(plan["input_manifest"]) != plan["input_manifest_sha256"]):
        raise ValueError("window plan is not prepared under the proposed configuration")
    root = Path(__file__).resolve().parents[3]
    required = {root / p for p in (
        "scripts/check_saved_fine_grid.py", "src/pferi/data/saved_fine_grid_comparison.py",
        "src/pferi/saved_fine_grid_scoring.py", "src/pferi/data/saved_point_comparison.py",
        "src/pferi/saved_point_scoring.py", "src/pferi/data/core.py",
    )}
    if {Path(p).resolve() for p in plan["implementation_sha256"]} != required:
        raise ValueError("window plan implementation bindings are incomplete")
    for filename, expected in plan["implementation_sha256"].items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError(f"window implementation differs from prepared plan: {filename}")
    context = _context(inputs)
    queries = _window_queries(context, inputs)
    if (plan["input_manifest"] != inputs or plan["queries"] != queries
            or plan["query_count"] != len(queries)
            or plan["eligible_pair_count"] != len({r["pair_id"] for r in queries})):
        raise ValueError("window input or full reference cohort differs from prepared plan")
    inputs[str(WINDOW_PLAN)] = hashlib.sha256(plan_bytes).hexdigest()
    token_index = {image: i for i, image in enumerate(context["raw_ids"])}
    normalized = {}
    rows = []
    for query in queries:
        i, j = query["image_ids"]
        for image in (i, j):
            if image not in normalized:
                normalized[image] = normalize_grid(context["tokens"][token_index[image]])
        rows.append(_score_window_query(query, normalized[i], normalized[j]))
    status, strata = summarize_window(rows)
    return {"status": status, "query_count": len(rows), "strata": strata, "rows": rows}
