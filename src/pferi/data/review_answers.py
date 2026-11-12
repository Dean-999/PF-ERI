"""Collect independent offline answers and summarize them without editing originals."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import numbers
import os
import shutil
import statistics
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from pferi.data.core import sha256_file, source_path, load_config, read_source
from pferi.data.evidence import (
    _object, _list, _identifier, _finite_number, _reject_constant, _reject_duplicate_keys,
    _enum, _reason,
    load_learning_bundle, validate_learning_bundle, summarize_learning_bundle,
    derive_channel_state, COMPONENT_FIELDS, SOURCE_COMPONENT_PROTOCOL, source_component_target,
)
from pferi.data.review_materials import load_review_inventory, _crop_image
from pferi.data.review_page import _public_packet
from pferi.io import _atomic_write_json


SUMMARY_SCHEMA_VERSION = "pferi.review_summary.1"
SUMMARY_METHOD_VERSION = "pferi.review_answers_summary.1"
REFERENCE_RECOVERY_ANSWER_SCHEMA = "pferi.reference_recovery_answers.1"
COMPONENT_STATES = ("YES", "NO", "UNKNOWN")
CHANNEL_STATES = ("USABLE", "UNUSABLE", "UNKNOWN")
DETAIL_RANKS = ("A_CLEARER", "B_CLEARER", "INDISTINGUISHABLE", "UNASSESSABLE")


def inspect_correspondence_landmarks(config_path, saved_report_path):
    """Bind two source poses to a saved native 4 by 4 correspondence report."""
    from pferi import matcher

    root = Path(__file__).resolve().parents[3]
    config_path = Path(config_path).resolve()
    report_path = Path(saved_report_path).resolve()
    report, report_hash = _read_json(report_path)
    if not isinstance(report, dict) or report.get("schema_version") != "pferi.correspondence_input_check.1":
        raise ValueError("unsupported correspondence input report schema")
    if report.get("status") not in ("MODEL_FREE_INPUT_PREFLIGHT", "FEATURE_COST_INTERFACE_ONLY"):
        raise ValueError("unsupported correspondence input report status")

    manifest = report.get("input_manifest")
    feature_config = report.get("feature_config")
    if not isinstance(manifest, dict) or not isinstance(feature_config, dict):
        raise ValueError("correspondence report is missing its input manifest or feature config")
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    feature_config_hash = hashlib.sha256(json.dumps(feature_config, sort_keys=True).encode()).hexdigest()
    if report.get("input_manifest_sha256") != manifest_hash:
        raise ValueError("saved correspondence input manifest hash does not match")
    if report.get("config_sha256") != feature_config_hash:
        raise ValueError("saved correspondence feature config hash does not match")
    resources_config_hash = sha256_file(config_path)
    if resources_config_hash != report.get("resources_config_sha256"):
        raise ValueError("saved correspondence resource config binding changed")

    grid_shape = feature_config.get("grid_shape")
    if grid_shape != [4, 4]:
        raise ValueError("saved correspondence grid must be 4 by 4")
    saved_bindings = manifest.get("input_bindings")
    regions = manifest.get("regions")
    native_grids, query_grids = report.get("native_grids"), report.get("query_grids")
    if (not isinstance(saved_bindings, dict) or not isinstance(regions, dict)
            or not isinstance(native_grids, list) or len(native_grids) != 2
            or not isinstance(query_grids, list) or len(query_grids) != 2):
        raise ValueError("saved correspondence report is missing its two source bindings or grids")

    config = load_config(config_path)
    metadata_path = Path(config["paths"]["metadata_csv"])
    image_root = Path(config["paths"]["image_root"])
    if not metadata_path.is_absolute():
        metadata_path = root / metadata_path
    if not image_root.is_absolute():
        image_root = root / image_root
    metadata_path = metadata_path.resolve()
    image_root = image_root.resolve()
    rows = {source_path(row["path"]): row for _, row in read_source(metadata_path)}

    def json_value(value):
        return json.loads(json.dumps(value, default=lambda item: item.tolist(), allow_nan=False))

    sides = {}
    source_paths = []
    for index, side in enumerate(("a", "b")):
        saved_binding = saved_bindings.get(side)
        region = regions.get(side)
        if not isinstance(saved_binding, dict):
            raise ValueError(f"saved correspondence report is missing side {side}")
        saved_path = saved_binding.get("source_path")
        if not isinstance(saved_path, str):
            raise ValueError(f"saved correspondence report has no source path for side {side}")
        image_path = source_path(saved_path)
        source_paths.append(image_path)
        if image_path not in rows:
            raise ValueError(f"saved correspondence image is absent from current metadata: {image_path}")
        row = rows[image_path]
        for saved_key, metadata_key in (("source", "source"), ("individual_id", "unique_name"),
                                        ("split-pose", "split-pose")):
            if saved_key in saved_binding and saved_binding[saved_key] != row.get(metadata_key):
                raise ValueError(f"current metadata changed for {side}/{saved_key}")
        if "image_id" in saved_binding and saved_binding["image_id"] != Path(image_path).stem:
            raise ValueError(f"current metadata image ID changed for side {side}")

        expected_native = saved_binding.get("native_input")
        if not isinstance(expected_native, dict):
            raise ValueError(f"saved correspondence report is missing native binding for side {side}")
        actual_native, crop_rgb = _crop_image(image_root / image_path, row["mask"])
        if saved_binding.get("source_image_sha256") != expected_native.get("source_image_sha256"):
            raise ValueError(f"saved correspondence source image binding is inconsistent for side {side}")
        if actual_native != expected_native:
            raise ValueError(f"native source/mask/crop binding changed for side {side}: {image_path}")

        if region is None:
            if saved_binding.get("region_input") is not None:
                raise ValueError(f"saved correspondence ROI binding is inconsistent for side {side}")
            query_grid = None
        else:
            region_input = saved_binding.get("region_input")
            if not isinstance(region_input, dict) or region_input.get("normalized_region") != region:
                raise ValueError(f"saved correspondence ROI binding is inconsistent for side {side}")
            query_grid = matcher.native_region_grid(
                Image.fromarray(crop_rgb), region, tuple(grid_shape),
            )
            if (region_input.get("crop_size") != query_grid["native_size"]
                    or region_input.get("crop_pixel_box_xyxy_exclusive")
                    != query_grid["region_bbox_xyxy_exclusive"]):
                raise ValueError(f"saved correspondence ROI pixel bounds changed for side {side}")
        native_grid = matcher.native_region_grid(
            Image.fromarray(crop_rgb), [0, 0, 1, 1], tuple(grid_shape),
        )
        if json_value(native_grid) != native_grids[index]:
            raise ValueError(f"saved full native grid changed for side {side}")
        if json_value(query_grid) != query_grids[index]:
            raise ValueError(f"saved ROI grid changed for side {side}")

        image_file = image_root / image_path
        with Image.open(image_file) as source_image:
            orientation = source_image.getexif().get(274)
        width, height = actual_native["native_size"]
        left, top, right, bottom = actual_native["bbox_xyxy_exclusive"]
        raw_pose_text = row["pose"]
        if not isinstance(raw_pose_text, str):
            raise ValueError(f"pose metadata for side {side} must be text")
        if not raw_pose_text.strip():
            pose_status, raw_pose = "MISSING", None
        else:
            try:
                raw_pose = json.loads(
                    raw_pose_text, object_pairs_hook=_reject_duplicate_keys,
                    parse_constant=_reject_constant,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"malformed pose JSON for side {side} ({image_path}): {error}") from error
            if not isinstance(raw_pose, dict):
                raise ValueError(f"pose for side {side} must be a JSON object")
            pose_status = "EMPTY_OBJECT" if not raw_pose else "ANNOTATED"

        points = []
        if raw_pose:
            for name, xy in raw_pose.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"pose for side {side} contains a blank landmark name")
                if not isinstance(xy, list) or len(xy) != 2:
                    raise ValueError(f"pose landmark {name!r} on side {side} must have two finite real coordinates")
                if any(isinstance(value, bool) or not isinstance(value, numbers.Real) for value in xy):
                    raise ValueError(f"pose landmark {name!r} on side {side} must have two finite real coordinates")
                for value in xy:
                    try:
                        _finite_number(value, f"pose landmark {name!r} coordinate")
                    except ValueError as error:
                        raise ValueError(f"pose landmark {name!r} on side {side} must have two finite real coordinates") from error
                x, y = xy
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"pose landmark {name!r} on side {side} is outside its source image")
                crop_x, crop_y = x - left, y - top
                inverse_xy = [crop_x + left, crop_y + top]
                inverse_error = [inverse_xy[0] - x, inverse_xy[1] - y]
                in_crop = left <= x < right and top <= y < bottom
                in_region = None if query_grid is None else (
                    left + query_grid["region_bbox_xyxy_exclusive"][0] <= x
                    < left + query_grid["region_bbox_xyxy_exclusive"][2]
                    and top + query_grid["region_bbox_xyxy_exclusive"][1] <= y
                    < top + query_grid["region_bbox_xyxy_exclusive"][3]
                )
                cell_index = None
                if in_crop:
                    matches = [cell_index for cell_index, bounds in enumerate(native_grid["cell_bounds_xyxy_exclusive"])
                               if left + bounds[0] <= x < left + bounds[2]
                               and top + bounds[1] <= y < top + bounds[3]]
                    if len(matches) != 1:
                        raise ValueError(f"pose landmark {name!r} on side {side} has no unique native grid cell")
                    cell_index = matches[0]
                points.append({
                    "name": name, "source_xy": xy, "native_xy": [crop_x, crop_y],
                    "inverse_source_xy": inverse_xy, "inverse_translation_error_xy": inverse_error,
                    "inverse_translation_exact": inverse_xy == xy,
                    "in_native_crop": in_crop, "cell_index": cell_index, "in_region": in_region,
                })
        sides[side] = {
            "source_path": image_path, "source_image_sha256": actual_native["source_image_sha256"],
            "source_mask_rle_sha256": actual_native["source_mask_rle_sha256"],
            "native_size": actual_native["native_size"],
            "crop_size": [right - left, bottom - top],
            "bbox_xyxy_exclusive": actual_native["bbox_xyxy_exclusive"],
            "crop_rgb_sha256": actual_native["crop_rgb_sha256"], "pose_split": row.get("split-pose"),
            "pose_status": pose_status, "raw_pose": raw_pose, "points": points,
            "exif_orientation": orientation,
            "annotation_frame_status": "NOT_ESTABLISHED" if orientation in (None, 1)
            else "NOT_QUALIFIED_NONIDENTITY_EXIF",
            "counts": {
                "annotated_point_count": None if pose_status == "MISSING" else len(points),
                "inside_native_crop_count": None if pose_status == "MISSING"
                else sum(point["in_native_crop"] for point in points),
                "inside_roi_count": None if pose_status == "MISSING" or query_grid is None
                else sum(point["in_region"] for point in points),
            },
        }

    if source_paths[0] == source_paths[1]:
        raise ValueError("saved correspondence sides must bind distinct source images")

    if "MISSING" in (sides["a"]["pose_status"], sides["b"]["pose_status"]):
        common = {"status": "UNKNOWN_POSE_SUPPORT", "names": None, "point_mapping": None,
                  "common_named_point_count": None, "inside_both_crops_count": None,
                  "inside_both_rois_count": None}
    else:
        a_points = {point["name"]: point for point in sides["a"]["points"]}
        b_points = {point["name"]: point for point in sides["b"]["points"]}
        names = sorted(a_points.keys() & b_points.keys())
        mapped = [{
            "name": name,
            "inside_both_crops": a_points[name]["in_native_crop"] and b_points[name]["in_native_crop"],
            "inside_both_rois": None if regions["a"] is None or regions["b"] is None
            else a_points[name]["in_region"] and b_points[name]["in_region"],
        } for name in names]
        common = {
            "status": "ANNOTATED_NAME_INTERSECTION",
            "names": names, "point_mapping": mapped,
            "common_named_point_count": len(names),
            "inside_both_crops_count": sum(item["inside_both_crops"] for item in mapped),
            "inside_both_rois_count": None if regions["a"] is None or regions["b"] is None
            else sum(item["inside_both_rois"] for item in mapped),
        }

    implementation_files = (
        "scripts/inspect_resources.py", "src/pferi/data/review_answers.py",
        "src/pferi/data/review_materials.py", "src/pferi/matcher.py", "src/pferi/data/core.py",
        "src/pferi/data/evidence.py", "src/pferi/mask_qa/qa.py",
    )
    generated_at = datetime.now(timezone.utc).isoformat()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                            capture_output=True, text=True).stdout.strip()
    metadata_hash = sha256_file(metadata_path)
    current_input_manifest = {
        "saved_correspondence_report": {"path": str(report_path), "sha256": report_hash},
        "metadata_csv": {"path": str(metadata_path), "sha256": metadata_hash},
    }
    current_manifest_hash = hashlib.sha256(
        json.dumps(current_input_manifest, sort_keys=True).encode(),
    ).hexdigest()
    return {
        "schema_version": "pferi.correspondence_landmark_binding.1",
        "pipeline_version": "pferi.correspondence_landmark_binding.1",
        "status": "SOURCE_FRAME_CHECK_ONLY",
        "generated_at_utc": generated_at, "git_commit": commit,
        "input_manifest": current_input_manifest,
        "input_manifest_sha256": current_manifest_hash,
        "provenance": {
            "saved_report_path": str(report_path), "saved_report_sha256": report_hash,
            "saved_report_git_commit": report.get("git_commit"),
            "metadata_csv_sha256": metadata_hash,
            "resources_config_sha256": resources_config_hash,
            "feature_config_sha256": feature_config_hash,
            "saved_input_manifest_sha256": manifest_hash,
            "implementation_sha256": {name: sha256_file(root / name) for name in implementation_files},
        },
        "sides": sides, "common_named_points": common,
        "execution": {"model_loads": 0, "encoder_batches": 0, "optimizer_steps": 0, "lp_calls": 0},
        "anatomical_validity": "NOT_EVALUATED", "pose_conventions": "NOT_EVALUATED",
        "extent_validity": "NOT_EVALUATED", "source_coordinate_convention": "NOT_INFERRED",
        "independent_references_created": False, "training_run_admitted": False,
    }


def inspect_correspondence_diagnostic(config_path, saved_report_path, landmark_report_path):
    """Compare saved coarse costs with a position control on provider landmarks."""
    import importlib.metadata
    import platform
    import time

    from pferi.correspondence import coarse_landmark_cost_diagnostic

    started = time.monotonic()
    root = Path(__file__).resolve().parents[3]
    report_path, binding_path = Path(saved_report_path).resolve(), Path(landmark_report_path).resolve()
    saved, saved_hash = _read_json(report_path)
    binding, binding_hash = _read_json(binding_path)
    if not isinstance(saved, dict) or saved.get("status") != "FEATURE_COST_INTERFACE_ONLY":
        raise ValueError("cost diagnostic requires a saved feature-cost report")
    if (not isinstance(binding, dict)
            or binding.get("schema_version") != "pferi.correspondence_landmark_binding.1"
            or binding.get("status") != "SOURCE_FRAME_CHECK_ONLY"):
        raise ValueError("cost diagnostic requires a saved landmark-binding report")
    binding_manifest = binding.get("input_manifest")
    if (not isinstance(binding_manifest, dict)
            or hashlib.sha256(json.dumps(binding_manifest, sort_keys=True).encode()).hexdigest()
            != binding.get("input_manifest_sha256")):
        raise ValueError("landmark-binding input manifest hash does not match")
    if binding.get("provenance", {}).get("saved_report_sha256") != saved_hash:
        raise ValueError("landmark binding belongs to a different feature report")

    current = inspect_correspondence_landmarks(config_path, report_path)
    if any(binding.get(key) != current[key]
           for key in ("input_manifest", "sides", "common_named_points")):
        raise ValueError("saved landmark binding differs from current source/frame bindings")
    a_points = {point["name"]: point for point in current["sides"]["a"]["points"]}
    b_points = {point["name"]: point for point in current["sides"]["b"]["points"]}
    eligible, unavailable = [], []
    for name in sorted(a_points.keys() | b_points.keys()):
        reasons = []
        for side, points in (("a", a_points), ("b", b_points)):
            if name not in points:
                reasons.append(f"UNANNOTATED_{side.upper()}")
            elif not points[name]["in_native_crop"]:
                reasons.append(f"OUTSIDE_NATIVE_CROP_{side.upper()}")
        if reasons:
            unavailable.append({"name": name, "reasons": reasons})
        else:
            eligible.append({"name": name, "a_cell": a_points[name]["cell_index"],
                             "b_cell": b_points[name]["cell_index"]})
    ranked = coarse_landmark_cost_diagnostic(
        saved.get("costs"), saved["native_grids"][0], saved["native_grids"][1], eligible,
    )
    config = {
        "ranking": ranked["protocol"],
        "feature_config_sha256": saved["config_sha256"],
        "reference": "AS_SUPPLIED_NAMED_POINTS_WITH_UNQUALIFIED_ANATOMICAL_CONVENTIONS",
        "scope": "SINGLE_EXPOSED_PAIR_WHOLE_NATIVE_CROPS",
    }
    inputs = {
        "feature_report": {"path": str(report_path), "sha256": saved_hash},
        "landmark_binding_report": {"path": str(binding_path), "sha256": binding_hash},
        "metadata_csv": current["input_manifest"]["metadata_csv"],
    }
    implementation_files = (
        "src/pferi/correspondence.py", "scripts/inspect_resources.py",
        "src/pferi/data/review_answers.py", "src/pferi/data/review_materials.py",
        "src/pferi/matcher.py", "src/pferi/data/core.py", "src/pferi/data/evidence.py",
        "src/pferi/mask_qa/qa.py",
    )
    return {
        "schema_version": "pferi.correspondence_cost_diagnostic.1",
        "pipeline_version": ranked["protocol"]["method_version"],
        "status": "SINGLE_PAIR_PROVIDER_LABEL_DIAGNOSTIC", "decision": ranked["decision"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                     capture_output=True, text=True).stdout.strip(),
        "input_manifest": inputs,
        "input_manifest_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "implementation_sha256": {name: sha256_file(root / name) for name in implementation_files},
        "runtime": {"python": platform.python_version(), **{
            name: importlib.metadata.version(name) for name in ("numpy", "Pillow", "scipy")}},
        "source_observation": saved["input_manifest"]["source"],
        "source_pose_splits": {side: record["pose_split"] for side, record in current["sides"].items()},
        "input_support": {
            "source_pose_states": {side: record["pose_status"] for side, record in current["sides"].items()},
            "common_named_point_count": current["common_named_points"]["common_named_point_count"],
            "inside_both_rois_count": current["common_named_points"]["inside_both_rois_count"],
            "eligible_named_point_count": len(eligible), "unavailable_queries": unavailable,
        },
        "directions": ranked["directions"],
        "execution": {"model_loads": 0, "encoder_batches": 0, "optimizer_steps": 0,
                      "lp_calls": 0, "elapsed_seconds": time.monotonic() - started},
        "anatomical_validity": "NOT_EVALUATED", "pose_conventions": "NOT_EVALUATED",
        "roi_internal_correspondence": "NOT_EVALUATED", "identity_utility": "NOT_EVALUATED",
        "independent_evaluation": False, "training_run_admitted": False,
    }


def inspect_correspondence_selection(config_path, saved_report_path, landmark_report_path):
    """Run the frozen same-coverage screen using only saved feature/source data."""
    import time

    from pferi.correspondence import partial_transport_selection_diagnostic

    started = time.monotonic()
    report = inspect_correspondence_diagnostic(config_path, saved_report_path, landmark_report_path)
    saved, saved_hash = _read_json(Path(saved_report_path))
    if saved_hash != report["input_manifest"]["feature_report"]["sha256"]:
        raise ValueError("saved feature report changed during selection preflight")
    if any(value >= 4 for row in saved["costs"] for value in row):
        raise ValueError("fixed rho=2 stress condition requires every saved cost below four")
    landmarks = [
        {"name": name, "a_cell": pair["source_cell"], "b_cell": pair["target_cell"]}
        for pair in report["directions"]["a_to_b"]["cell_pairs"] for name in pair["point_names"]
    ]
    selected = partial_transport_selection_diagnostic(
        saved["costs"], saved["native_grids"][0]["capacity"],
        saved["native_grids"][1]["capacity"], landmarks,
        rejection_cost=2.0,
    )
    config = {
        "selection": selected["protocol"],
        "feature_config_sha256": saved["config_sha256"],
        "reference": report["config"]["reference"], "scope": report["config"]["scope"],
        "condition": "FIXED_RHO_2_MAXIMUM_MASS_STRESS_NOT_ANATOMICAL_CALIBRATION",
    }
    report.update({
        "schema_version": "pferi.correspondence_selection_diagnostic.1",
        "pipeline_version": selected["protocol"]["method_version"],
        "status": "SINGLE_PAIR_PROVIDER_LABEL_SELECTION_SCREEN", "decision": selected["decision"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "base_transport": selected["base_transport"], "directions": selected["directions"],
        "execution": {"model_loads": 0, "encoder_batches": 0, "optimizer_steps": 0,
                      "lp_calls": selected["lp_calls"], "elapsed_seconds": time.monotonic() - started},
    })
    return report


def inspect_anchor_geometry(config_path, saved_report_path, landmark_report_path):
    """Compare nominal anchor and affine transfer using bound provider points."""
    import time

    from pferi.correspondence import anatomical_anchor_coordinates, anchor_geometry_diagnostic

    started = time.monotonic()
    report = inspect_correspondence_diagnostic(config_path, saved_report_path, landmark_report_path)
    saved, saved_hash = _read_json(Path(saved_report_path))
    binding, binding_hash = _read_json(Path(landmark_report_path))
    if (saved_hash != report["input_manifest"]["feature_report"]["sha256"]
            or binding_hash != report["input_manifest"]["landmark_binding_report"]["sha256"]):
        raise ValueError("saved geometry inputs changed during preflight")
    eligible = {name for pair in report["directions"]["a_to_b"]["cell_pairs"]
                for name in pair["point_names"]}
    points = {
        side: {point["name"]: point["native_xy"] for point in binding["sides"][side]["points"]
               if point["name"] in eligible}
        for side in ("a", "b")
    }
    geometry = anchor_geometry_diagnostic(
        points["a"], points["b"], binding["sides"]["a"]["crop_size"],
        binding["sides"]["b"]["crop_size"],
    )
    region_geometry = {}
    for index, side in enumerate(("a", "b")):
        grid = saved["query_grids"][index]
        if grid is None:
            region_geometry[side] = None
            continue
        x0, y0, x1, y1 = grid["region_bbox_xyxy_exclusive"]
        anchors = {name: points[side][name] for name in ("withers", "tailbase", "throat")}
        region_geometry[side] = {
            "native_bbox_xyxy_exclusive": [x0, y0, x1, y1],
            "geometry": anatomical_anchor_coordinates(
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], anchors,
            ),
        }
    config = {
        "geometry": geometry["protocol"], "feature_config_sha256": saved["config_sha256"],
        "reference": report["config"]["reference"], "scope": report["config"]["scope"],
        "condition": "PROVIDER_POSE_ASSISTED_NOMINAL_UNCALIBRATED",
    }
    report.update({
        "schema_version": "pferi.anchor_geometry_diagnostic.1",
        "pipeline_version": geometry["protocol"]["method_version"],
        "status": "SINGLE_PAIR_PROVIDER_POSE_GEOMETRY_SCREEN", "decision": geometry["decision"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "directions": geometry["directions"], "held_out_names": geometry["held_out_names"],
        "nominal_triangle_flags": geometry["nominal_triangle_flags"],
        "coincident_coordinate_groups": geometry["coincident_coordinate_groups"],
        "coincident_source_target_coordinate_pair_count": geometry[
            "coincident_source_target_coordinate_pair_count"
        ],
        "region_geometry": region_geometry,
        "execution": {"model_loads": 0, "encoder_batches": 0, "optimizer_steps": 0,
                      "lp_calls": 0, "elapsed_seconds": time.monotonic() - started},
    })
    return report


def inspect_region_affine(config_path, saved_report_path, landmark_report_path):
    """Inspect the existing sampled rectangles under nominal three-anchor affine transfer."""
    import time

    from pferi.correspondence import affine_region_geometry

    started = time.monotonic()
    report = inspect_correspondence_diagnostic(config_path, saved_report_path, landmark_report_path)
    saved, saved_hash = _read_json(Path(saved_report_path))
    binding, binding_hash = _read_json(Path(landmark_report_path))
    if (saved_hash != report["input_manifest"]["feature_report"]["sha256"]
            or binding_hash != report["input_manifest"]["landmark_binding_report"]["sha256"]):
        raise ValueError("saved region geometry inputs changed during preflight")
    names = ("withers", "tailbase", "throat")
    anchors = {side: {point["name"]: point["native_xy"]
                      for point in binding["sides"][side]["points"] if point["name"] in names}
               for side in ("a", "b")}
    bounds = [None if grid is None else grid["region_bbox_xyxy_exclusive"]
              for grid in saved["query_grids"]]
    geometry = affine_region_geometry(
        anchors["a"], anchors["b"], *bounds,
        binding["sides"]["a"]["crop_size"], binding["sides"]["b"]["crop_size"],
    )
    root = Path(__file__).resolve().parents[3]
    image_root = Path(load_config(config_path)["paths"]["image_root"])
    if not image_root.is_absolute():
        image_root = root / image_root
    native_images = {
        side: {"path": str((image_root / source_path(record["source_path"])).resolve()),
               "sha256": record["source_image_sha256"],
               "crop_bbox_xyxy_exclusive": record["bbox_xyxy_exclusive"],
               "crop_size": record["crop_size"], "crop_rgb_sha256": record["crop_rgb_sha256"],
               "anchors": anchors[side]}
        for side, record in binding["sides"].items()
    }
    report["input_manifest"]["native_images"] = native_images
    report["input_manifest_sha256"] = hashlib.sha256(
        json.dumps(report["input_manifest"], sort_keys=True).encode(),
    ).hexdigest()
    config = {"geometry": geometry["protocol"], "overlay": "native_pixel_translation_only",
              "condition": "PROVIDER_POSE_ASSISTED_NOMINAL_UNCALIBRATED",
              "feature_config_sha256": saved["config_sha256"],
              "reference": report["config"]["reference"], "scope": "EXISTING_ASSESSED_REGIONS"}
    report.update({
        "schema_version": geometry["schema_version"], "pipeline_version": geometry["schema_version"],
        "status": "SINGLE_PAIR_NOMINAL_REGION_GEOMETRY", "decision": geometry["decision"],
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "regions": geometry["regions"], "directions": geometry["directions"],
        "exact_reciprocal_coverage_consistent": geometry["exact_reciprocal_coverage_consistent"],
        "source_judgments": saved["input_manifest"].get("targets"),
        "source_regions": saved["input_manifest"]["regions"],
        "execution": {"model_loads": 0, "encoder_batches": 0, "optimizer_steps": 0,
                      "lp_calls": 0, "elapsed_seconds": time.monotonic() - started},
    })
    return report


def write_region_affine(report, output_dir):
    """Render translation-only overlays from this report and save a fresh artifact set."""
    import math
    from PIL import ImageDraw, ImageFont

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    assets = {}
    for direction, target in (("a_to_b", "b"), ("b_to_a", "a")):
        record = report["input_manifest"]["native_images"][target]
        image_path = Path(record["path"])
        if sha256_file(image_path) != record["sha256"]:
            raise ValueError("source image changed before region overlay")
        with Image.open(image_path) as image:
            crop = image.convert("RGB").crop(tuple(record["crop_bbox_xyxy_exclusive"]))
        if (list(crop.size) != record["crop_size"]
                or hashlib.sha256(crop.tobytes()).hexdigest() != record["crop_rgb_sha256"]
                or sha256_file(image_path) != record["sha256"]):
            raise ValueError("native pixels changed before region overlay")
        result = report["directions"][direction]
        mapped = result.get("mapped_native_polygon_xy", [])
        width, height = crop.size
        left = math.floor(min([0, *(point[0] for point in mapped)]))
        top = math.floor(min([0, *(point[1] for point in mapped)]))
        right = math.ceil(max([width, *(point[0] for point in mapped)]))
        bottom = math.ceil(max([height, *(point[1] for point in mapped)]))
        origin = [20 - left, 100 - top]
        canvas = Image.new("RGB", (max(1000, right - left + 40), bottom - top + 120), "#252525")
        canvas.paste(crop, tuple(origin))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=16)
        draw.text((15, 8), f"{direction.upper()} | nominal affine estimate; no anatomical label", fill="white", font=font)
        draw.text((15, 32), "GREEN: original target ROI | ORANGE: mapped source ROI | PURPLE: anchor triangle", fill="white", font=font)
        draw.text((15, 56), "CYAN: image boundary | native pixels, translation only | anchor uncertainty uncalibrated", fill="white", font=font)

        def polygon(points, color):
            if points:
                xy = [(x + origin[0], y + origin[1]) for x, y in points]
                draw.line(xy + xy[:1], fill=color, width=3)

        polygon([[0, 0], [width, 0], [width, height], [0, height]], "cyan")
        polygon([record["anchors"][name] for name in ("withers", "tailbase", "throat")], "#ce93ff")
        region = report["regions"][target]
        if region is not None:
            polygon(region["native_polygon_xy"], "#55ff66")
        polygon(mapped, "#ff9c33")
        for name, (x, y) in record["anchors"].items():
            x, y = x + origin[0], y + origin[1]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="yellow")
            draw.text((x + 5, y + 3), name, fill="yellow", font=font)
        path = output_dir / (direction + ".png")
        canvas.save(path)
        assets[direction] = {"path": path.name, "sha256": sha256_file(path),
                             "target_side": target, "native_origin_canvas_xy": origin,
                             "canvas_size": list(canvas.size), "native_scale": 1}
    report = copy.deepcopy(report)
    report["overlays"] = assets
    _atomic_write_json(report, output_dir / "report.json")
    return report


def _validated_detail_export(record, packet):
    """Validate a separate relative-signal export; never create evidence targets."""
    _object(record, {"schema_version", "packet_id", "assessor_id", "session_wall_seconds", "judgments"}, "detail answers")
    if record["schema_version"] != "pferi.detail_trial_answers.1":
        raise ValueError("unsupported detail answer schema")
    for key in ("packet_id", "assessor_id"):
        if record[key] != packet[key]:
            raise ValueError(f"detail answer {key} does not match packet")
    if _finite_number(record["session_wall_seconds"], "session_wall_seconds") < 0:
        raise ValueError("session_wall_seconds must be nonnegative")
    cases = {case["case_id"]: case for case in packet["cases"]}
    judgments = {}
    for item in _list(record["judgments"], "judgments"):
        _object(item, {"case_id", "prior_exposure", "status", "components", "reason", "technical_failure"}, "detail judgment")
        case_id = _identifier(item["case_id"], "case_id")
        if case_id not in cases or case_id in judgments:
            raise ValueError("unknown or duplicate detail case_id")
        _enum(item["prior_exposure"], COMPONENT_STATES, "prior_exposure")
        _reason(item["reason"], "reason")
        status = _enum(item["status"], ("COMPLETE", "INCOMPLETE", "TECHNICAL_FAILURE"), "status")
        if status == "TECHNICAL_FAILURE":
            failure = _object(item["technical_failure"], {"stage", "reason"}, "technical_failure")
            if failure["stage"] != "image_delivery" or item["components"] is not None:
                raise ValueError("invalid detail delivery failure")
            _reason(failure["reason"], "technical failure reason")
        elif item["technical_failure"] is not None:
            raise ValueError("a scientific judgment cannot contain a delivery failure")
        elif status == "INCOMPLETE":
            if item["components"] is not None:
                raise ValueError("incomplete detail judgments have null components")
        else:
            components = _object(item["components"], {"visibility", "native_detail", "comparisons"}, "detail components")
            for key in ("visibility", "native_detail"):
                _enum(components[key], COMPONENT_STATES, key)
            expected = {comparison["comparison_id"] for comparison in cases[case_id]["comparisons"]}
            comparisons = {}
            for comparison in _list(components["comparisons"], "comparisons"):
                _object(comparison, {"comparison_id", "relative_detail"}, "comparison answer")
                identifier = _identifier(comparison["comparison_id"], "comparison_id")
                if identifier not in expected or identifier in comparisons:
                    raise ValueError("unknown or duplicate detail comparison_id")
                comparisons[identifier] = _enum(comparison["relative_detail"], DETAIL_RANKS, "relative_detail")
            if set(comparisons) != expected:
                raise ValueError("complete detail judgment is missing comparisons")
            if components["visibility"] != "YES" and (
                components["native_detail"] != "UNKNOWN" or any(rank != "UNASSESSABLE" for rank in comparisons.values())
            ):
                raise ValueError("unlocated detail requires UNKNOWN and UNASSESSABLE")
        judgments[case_id] = item
    return judgments


def summarize_detail_answers(folder, answer_paths):
    """Read both original ordinal exports; retain all cases and require rationale review."""
    from pferi.data.detail_trial import inspect_detail_trial

    root = Path(folder).resolve()
    preparation = inspect_detail_trial(root)["preparation"]
    answers, bindings, timing = {}, {}, {}
    for path in answer_paths:
        record, digest = _read_json(path)
        assessor = record.get("assessor_id") if isinstance(record, dict) else None
        if assessor not in preparation["packets"] or assessor in answers:
            raise ValueError("provide one original detail export from each distinct assessor")
        packet, _ = _read_json(root / preparation["packets"][assessor]["path"])
        answers[assessor] = _validated_detail_export(record, packet)
        bindings[assessor] = {"path": str(Path(path).resolve()), "sha256": digest}
        timing[assessor] = record["session_wall_seconds"]
    if set(answers) != {"assessor_a", "assessor_b"}:
        raise ValueError("both detail assessor exports are required")
    over_budget = {assessor: seconds > 600 for assessor, seconds in timing.items()}
    cases = []
    for selected in preparation["selected_cases"]:
        row = {
            "selection_id": selected["selection_id"], "source": selected["source"],
            "source_technical_failure": selected["technical_failure"], "judgments": {},
        }
        for assessor, packet in preparation["packets"].items():
            public_id = next((key for key, value in packet["case_mapping"].items()
                              if value == selected["selection_id"]), None)
            judgment = answers[assessor].get(public_id)
            if judgment is None:
                row["judgments"][assessor] = {"status": "MISSING"}
                continue
            mapped = {**judgment, "comparisons": []}
            if judgment["status"] == "COMPLETE":
                for comparison in judgment["components"]["comparisons"]:
                    mapping = packet["comparison_mapping"][public_id][comparison["comparison_id"]]
                    rank = comparison["relative_detail"]
                    if rank in ("A_CLEARER", "B_CLEARER"):
                        clearer_side = rank[0].lower()
                        canonical = "ORIGINAL_CLEARER" if clearer_side == mapping["original_side"] else "TRANSFORMED_CLEARER"
                    else:
                        canonical = rank
                    mapped["comparisons"].append({**comparison, "condition": mapping["condition"], "canonical_rank": canonical})
            row["judgments"][assessor] = mapped
        informative = selected["technical_failure"] is None and all(
            judgment["status"] == "COMPLETE" and judgment["prior_exposure"] == "NO"
            and judgment["components"]["visibility"] == "YES"
            and judgment["components"]["native_detail"] == "YES"
            for judgment in row["judgments"].values()
        )
        comparisons = [comparison for judgment in row["judgments"].values()
                       for comparison in judgment.get("comparisons", [])]
        row["categorical_flags"] = {
            "informative_pending_anatomical_review": informative,
            "sham_difference_claim": any(item["condition"] == "SHAM" and item["relative_detail"] in ("A_CLEARER", "B_CLEARER") for item in comparisons),
            "blur_reversal_on_informative_case": informative and any(item["condition"] == "GAUSSIAN_BLUR" and item["canonical_rank"] == "TRANSFORMED_CLEARER" for item in comparisons),
            "all_expected_pending_anatomical_review": informative and all(
                item["canonical_rank"] == ("ORIGINAL_CLEARER" if item["condition"] == "GAUSSIAN_BLUR" else "INDISTINGUISHABLE")
                for item in comparisons
            ),
        }
        cases.append(row)
    return {
        "schema_version": "pferi.detail_trial_summary.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preparation_sha256": sha256_file(root / "private/preparation.json"),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "raw_answers": bindings, "session_wall_seconds": timing,
        "session_exceeds_ceiling": over_budget,
        "budget_compliance": "NOT_ESTABLISHED" if any(over_budget.values()) else "WITHIN_SESSION_CEILING",
        "scientific_disposition": "PENDING_ANATOMICAL_BASIS_REVIEW",
        "automatic_adjudication": False, "training_targets_created": False,
        "selected_case_count": len(cases), "cases": cases,
        "categorical_flags": {
            "sham_difference_claim": any(row["categorical_flags"]["sham_difference_claim"] for row in cases),
            "blur_reversal_on_informative_case": any(row["categorical_flags"]["blur_reversal_on_informative_case"] for row in cases),
            "all_expected_pending_anatomical_review": not any(over_budget.values()) and len(cases) == 3 and all(row["categorical_flags"]["all_expected_pending_anatomical_review"] for row in cases),
        },
        "interpretation": "Stimulus-relative judgments only; no absolute evidence labels, attention-time estimate or real-pair utility claim.",
    }


def _read_json(path):
    raw = Path(path).read_bytes()
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"{path}: invalid review JSON: {error}") from error
    return value, hashlib.sha256(raw).hexdigest()


def _bound_file(root, record):
    path = root / source_path(record["path"])
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"artifact binding changed: {path}")
    return path


def _verified_preparation(preparation_folder):
    root = Path(preparation_folder)
    preparation_path = root / "private" / "preparation.json"
    preparation, preparation_hash = _read_json(preparation_path)
    if preparation.get("schema_version") != "pferi.qualification_preparation.1":
        raise ValueError("unsupported qualification preparation schema")
    for name, binding in preparation["inputs"].items():
        if sha256_file(Path(binding["path"])) != binding["sha256"]:
            raise ValueError(f"preparation input changed: {name}")
    inventory = load_review_inventory(Path(preparation["inputs"]["resources_config"]["path"]))
    bundle_path = _bound_file(root, preparation["learning_bundle"])
    bundle = load_learning_bundle(bundle_path, inventory)
    if any(case["judgments"] or case["resolution"] is not None for case in bundle["cases"]):
        raise ValueError("preparation bundle must contain the original empty judgments")
    config = load_config(Path(preparation["inputs"]["resources_config"]["path"]))
    image_root = Path(config["paths"]["image_root"])
    if not image_root.is_absolute():
        image_root = Path(__file__).resolve().parents[3] / image_root
    with Path(preparation["inputs"]["metadata_csv"]["path"]).open(
        encoding="utf-8-sig", newline="",
    ) as handle:
        masks = {source_path(row["path"]): row["mask"] for row in csv.DictReader(handle)}
    case_by_id = {case["case_id"]: case for case in bundle["cases"]}
    native_pixels = {}
    for case_id, bindings in preparation["source_bindings"].items():
        for role, expected in bindings.items():
            image_path = case_by_id[case_id]["images"][role]["source_path"]
            actual, pixels = _crop_image(image_root / image_path, masks[image_path])
            if actual != expected:
                raise ValueError(f"native source/crop binding changed: {case_id}/{role}")
            native_pixels[(case_id, role)] = pixels
    for asset in preparation["assets"]:
        asset_path = _bound_file(root, asset)
        expected_pixels = native_pixels[(asset["case_id"], asset["canonical_role"])]
        with Image.open(asset_path) as delivered:
            if delivered.mode != "RGB" or delivered.info:
                raise ValueError(f"delivered crop must be clean RGB with no metadata: {asset_path}")
            expected_size = (expected_pixels.shape[1], expected_pixels.shape[0])
            if delivered.size != expected_size or delivered.tobytes() != expected_pixels.tobytes():
                raise ValueError(f"delivered crop pixels differ from native source crop: {asset_path}")

    packets = {}
    for assessor, binding in preparation["packets"].items():
        packet_path = _bound_file(root, binding)
        page_path = packet_path.with_name("index.html")
        if sha256_file(page_path) != binding["page_sha256"]:
            raise ValueError(f"review page binding changed: {page_path}")
        _bound_file(root, {"path": binding["archive_path"], "sha256": binding["archive_sha256"]})
        packet, _ = _read_json(packet_path)
        packet = _public_packet(packet)
        if packet["assessor_id"] != assessor or packet["packet_id"] != binding["packet_id"]:
            raise ValueError("packet identity disagrees with preparation")
        public_cases = {case["case_id"] for case in packet["cases"]}
        if public_cases != set(binding["image_order"]):
            raise ValueError("packet case list disagrees with private display mapping")
        for order in binding["image_order"].values():
            _object(order, {"a", "b"}, "display mapping")
            if sorted(order.values()) != ["a", "b"]:
                raise ValueError("display mapping must be a permutation of a and b")
        packets[assessor] = (packet, binding)
    return preparation, preparation_hash, inventory, bundle, packets


def inspect_review_preparation(preparation_folder):
    """Verify recorded input/public-artifact bindings without collecting answers."""
    preparation, _, inventory, bundle, packets = _verified_preparation(preparation_folder)
    return {
        "status": "ARTIFACT_BINDINGS_VERIFIED", "evidence_references": "UNQUALIFIED",
        "formal_evaluation": False, "preparation_status": preparation["status"],
        "native_crop_count": sum(len(bindings) for bindings in preparation["source_bindings"].values()),
        "delivered_cases": {assessor: len(packet["cases"]) for assessor, (packet, _) in packets.items()},
        "learning": summarize_learning_bundle(bundle, inventory),
    }


def _map_answer_files(answer_paths, bundle, inventory, packets):
    """Validate original exports and reconstruct their canonical mapped judgments."""
    cases = {case["case_id"]: case for case in bundle["cases"]}
    seen_assessors, sources = set(), []
    for answer_path in answer_paths:
        answer_path = Path(answer_path)
        answers, answer_hash = _read_json(answer_path)
        _object(answers, {
            "schema_version", "packet_id", "assessor_id", "session_wall_seconds", "judgments",
        }, "answers")
        if answers["schema_version"] != "pferi.review_answers.1":
            raise ValueError("unsupported answer schema")
        assessor = _identifier(answers["assessor_id"], "answers.assessor_id")
        if assessor in seen_assessors:
            raise ValueError("duplicate assessor answer file")
        if assessor not in packets:
            raise ValueError("answer assessor was not assigned a packet")
        seen_assessors.add(assessor)
        packet, binding = packets[assessor]
        if answers["packet_id"] != packet["packet_id"]:
            raise ValueError("answer packet_id does not match the assigned packet")
        session_seconds = _finite_number(answers["session_wall_seconds"], "answers.session_wall_seconds")
        if session_seconds < 0:
            raise ValueError("answers.session_wall_seconds must be nonnegative")
        seen_cases = set()
        for judgment in _list(answers["judgments"], "answers.judgments"):
            _object(judgment, {
                "case_id", "prior_exposure", "elapsed_seconds", "status", "components", "reason",
            }, "answer judgment")
            case_id = _identifier(judgment["case_id"], "answer judgment.case_id")
            if case_id in seen_cases:
                raise ValueError("duplicate case in an assessor's answer file")
            if case_id not in binding["image_order"] or case_id not in cases:
                raise ValueError("answer case is absent from the assigned packet")
            seen_cases.add(case_id)
            components = copy.deepcopy(judgment["components"])
            if components is not None:
                _object(components, {"a", "b", "same_side", "common_extent"}, "answer components")
                order = binding["image_order"][case_id]
                components = {
                    **components,
                    **{canonical: components[display] for display, canonical in order.items()},
                }
            cases[case_id]["judgments"].append({
                "judgment_id": f"{assessor}:{case_id}", "assessor_id": assessor,
                **{key: judgment[key] for key in (
                    "prior_exposure", "elapsed_seconds", "status", "reason",
                )},
                "components": components,
            })
        if sha256_file(answer_path) != answer_hash:
            raise ValueError(f"answer file changed during collection: {answer_path}")
        sources.append({
            "path": str(answer_path.resolve()), "sha256": answer_hash,
            "assessor_id": assessor, "packet_id": packet["packet_id"],
            "session_wall_seconds": session_seconds,
        })
    validate_learning_bundle(bundle, inventory)
    return sources


def collect_review_answers(preparation_folder, answer_paths, output_folder):
    """Create a separately bound bundle; never resolve or overwrite judgments."""
    root, output_folder = Path(preparation_folder), Path(output_folder)
    if output_folder.exists():
        raise FileExistsError(f"collection output already exists: {output_folder}")
    if not output_folder.resolve().is_relative_to((root / "private").resolve()):
        raise ValueError("collected identity mappings must stay inside the preparation's private directory")
    if not 1 <= len(answer_paths) <= 2:
        raise ValueError("collect one or two original independent answer files")
    preparation, preparation_hash, inventory, bundle, packets = _verified_preparation(root)
    preparation_path = root / "private" / "preparation.json"

    sources = _map_answer_files(answer_paths, bundle, inventory, packets)
    output_folder.mkdir(parents=True, exist_ok=False)
    output_path = output_folder / "learning.json"
    _atomic_write_json(bundle, output_path)
    receipt = {
        "schema_version": "pferi.review_collection.1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True,
        ).strip(),
        "preparation_path": str(preparation_path.resolve()),
        "preparation_sha256": preparation_hash, "answers": sources,
        "learning_bundle": {"path": "learning.json", "sha256": sha256_file(output_path)},
        "automatic_resolution": False,
    }
    _atomic_write_json(receipt, output_folder / "collection.json")
    return receipt


def _flat_components(components):
    return {
        "visibility_a": components["a"]["visibility"],
        "detail_a": components["a"]["detail"],
        "visibility_b": components["b"]["visibility"],
        "detail_b": components["b"]["detail"],
        "same_side": components["same_side"],
        "common_extent": components["common_extent"],
    }


def _evidence_binding(config_path, review_folders=(), component_folder=None):
    """Verify source observations once and retain the native pixels for consumers."""
    from pferi.data.review_materials import _load_context, _verified_component_phase
    from pferi.data.inventory import _is_unknown
    from pferi.data.review_page import _component_resume_answers
    from pferi.matcher import native_region_rgb

    context = _load_context(Path(config_path), include_closed=False)
    inventory = context["inventory"]
    image_index = {image["image_id"]: image for image in inventory["images"]}
    inputs = dict(context["inputs"])
    cohorts, observations, crop_cache = [], [], {}
    supplements = []

    def read_bound(path, expected=None):
        path = Path(path).resolve()
        value, digest = _read_json(path)
        if expected is not None and digest != expected:
            raise ValueError(f"evidence audit binding changed: {path}")
        inputs[str(path)] = {"path": str(path), "sha256": digest}
        return value

    def current_crops(bundle, bindings):
        result = {}
        for case in bundle["cases"]:
            if case["technical_failure"] is not None:
                continue
            for side, image in case["images"].items():
                identifier = image["image_id"]
                if identifier not in crop_cache:
                    crop_cache[identifier] = _crop_image(
                        context["image_root"] / image["source_path"],
                        context["provider_rows"][identifier]["mask"],
                    )
                actual, pixels = crop_cache[identifier]
                if actual != bindings[case["case_id"]][side]:
                    raise ValueError(f"current native crop differs: {case['case_id']}/{side}")
                result[(case["case_id"], side)] = Image.fromarray(pixels)
        return result

    def add_observation(cohort, case, assessor, components, regions, pixels, status,
                        source_binding, prior_exposure, source_case_id=None):
        geometry = {}
        for side, region in regions.items():
            if region is None or case["technical_failure"] is not None or status == "TECHNICAL_FAILURE":
                geometry[side] = None
                continue
            crop = pixels[(case["case_id"], side)]
            box, patch = native_region_rgb(crop, region)
            binding = crop_cache[case["images"][side]["image_id"]][0]
            x, y, _, _ = binding["bbox_xyxy_exclusive"]
            geometry[side] = {
                "normalized_region": region, "crop_size": list(crop.size),
                "crop_pixel_box_xyxy_exclusive": box,
                "source_pixel_box_xyxy_exclusive": [box[0] + x, box[1] + y, box[2] + x, box[3] + y],
                "native_patch_size": list(patch.size),
                "native_patch_rgb_sha256": hashlib.sha256(patch.tobytes()).hexdigest(),
                "global_440_region_size_continuous": [
                    440 * (region[2] - region[0]), 440 * (region[3] - region[1]),
                ],
                "global_440_scale_xy": [440 / crop.width, 440 / crop.height],
                "applicability": "ORIGINAL_JUDGMENT_ON_RETAINED_MANUAL_REGION",
            }
        fields = {}
        for field in COMPONENT_FIELDS:
            value = components[field]
            if status == "TECHNICAL_FAILURE":
                observation_status = "TECHNICAL_FAILURE"
            elif status in {"MISSING", "INCOMPLETE"}:
                observation_status = status
            elif value is None:
                observation_status = "MISSING"
            elif not _component_complete(value):
                observation_status = "UNRESOLVED"
            else:
                observation_status = "OBSERVED"
            state = value["state"] if observation_status == "OBSERVED" else None
            condition = "APPLICABLE"
            if field.startswith("detail_"):
                side = field[-1]
                visible = components[f"visibility_{side}"]
                if visible is None:
                    condition = "REFERENCE_VISIBILITY_MISSING"
                elif not _component_complete(visible):
                    condition = "REFERENCE_VISIBILITY_UNRESOLVED"
                elif visible["state"] == "NO":
                    condition = "STRUCTURAL_VISIBILITY_NO"
                elif visible["state"] == "UNKNOWN":
                    condition = "REFERENCE_VISIBILITY_UNKNOWN"
                elif geometry[side] is None:
                    condition = "REGION_MISSING"
            elif field == "common_extent":
                side = components["same_side"]
                prerequisites = [components[key] for key in ("visibility_a", "visibility_b", "same_side")]
                if _component_complete(side) and side["state"] == "NO":
                    condition = "STRUCTURAL_OPPOSITE_SIDE"
                elif any(_component_complete(value) and value["state"] == "NO" for value in prerequisites):
                    condition = "STRUCTURAL_VISIBILITY_NO"
                elif any(value is None for value in prerequisites):
                    condition = "REFERENCE_COMPONENT_MISSING"
                elif any(not _component_complete(value) for value in prerequisites):
                    condition = "REFERENCE_COMPONENT_UNRESOLVED"
                elif any(value["state"] == "UNKNOWN" for value in prerequisites):
                    condition = "REFERENCE_COMPONENT_UNKNOWN"
                elif any(geometry[side] is None for side in ("a", "b")):
                    condition = "REGION_MISSING"
            fields[field] = {
                "observation_status": observation_status, "state": state,
                "condition": condition,
                "source_applicable": observation_status == "OBSERVED" and condition == "APPLICABLE",
                "training_mask": False,
            }
        observations.append({
            "cohort": cohort, "case_id": case["case_id"], "assessor_id": assessor,
            "source_case_id": source_case_id or case["case_id"],
            "source_export": source_binding, "prior_exposure": prior_exposure,
            "purpose": case["purpose"], "resolution_status": (
                case["resolution"]["status"] if case["resolution"] else "UNADJUDICATED"
            ),
            "images": {side: {**image_index[image["image_id"]],
                "recorded_image_exposure": image["image_id"] in context["recorded_image_ids"],
                "recorded_identity_exposure": image_index[image["image_id"]]["individual_id"] in context["recorded_identity_ids"],
                "source_image_sha256": crop_cache[image["image_id"]][0]["source_image_sha256"]
                if image["image_id"] in crop_cache else None}
                for side, image in case["images"].items()},
            "regions": geometry, "components": fields,
        })

    for folder in review_folders:
        root = Path(folder).resolve()
        prep = read_bound(root / "private/preparation.json")
        if prep["schema_version"] != "pferi.qualification_preparation.1":
            raise ValueError("evidence audit requires a qualification preparation")
        drift = []
        for name, binding in prep["inputs"].items():
            actual = sha256_file(Path(binding["path"]))
            inputs[binding["path"]] = {"path": binding["path"], "sha256": actual}
            if actual != binding["sha256"]:
                if name != "resources_config":
                    raise ValueError(f"historical evidence input changed: {name}")
                drift.append({"input": name, "path": binding["path"],
                              "expected_sha256": binding["sha256"], "actual_sha256": actual})
        empty = read_bound(_bound_file(root, prep["learning_bundle"]))
        validate_learning_bundle(empty, inventory)
        pixels = current_crops(empty, prep["source_bindings"])
        for asset in prep["assets"]:
            with Image.open(_bound_file(root, asset)) as delivered:
                crop = pixels[(asset["case_id"], asset["canonical_role"])]
                if delivered.mode != "RGB" or delivered.size != crop.size or delivered.tobytes() != crop.tobytes():
                    raise ValueError("delivered human-review pixels differ from current native crop")
        packets = {}
        for assessor, binding in prep["packets"].items():
            packet = _public_packet(read_bound(_bound_file(root, binding)))
            if packet["packet_id"] != binding["packet_id"] or packet["assessor_id"] != assessor:
                raise ValueError("evidence packet assignment changed")
            for public_case in packet["cases"]:
                if public_case["images"] is None:
                    continue
                for display, canonical in binding["image_order"][public_case["case_id"]].items():
                    asset = root / assessor / source_path(public_case["images"][display]["asset"])
                    with Image.open(asset) as delivered:
                        crop = pixels[(public_case["case_id"], canonical)]
                        if delivered.mode != "RGB" or delivered.size != crop.size or delivered.tobytes() != crop.tobytes():
                            raise ValueError("packet display mapping differs from current native crop")
            packets[assessor] = (packet, binding)
        collection = read_bound(root / "private/collected/collection.json")
        if collection["schema_version"] != "pferi.review_collection.1" or collection["automatic_resolution"] is not False:
            raise ValueError("evidence audit requires an original unresolved collection")
        if collection["preparation_sha256"] != inputs[str(root / "private/preparation.json")]["sha256"]:
            raise ValueError("evidence collection preparation changed")
        expected = copy.deepcopy(empty)
        paths = []
        for binding in collection["answers"]:
            read_bound(binding["path"], binding["sha256"])
            paths.append(Path(binding["path"]))
        if _map_answer_files(paths, expected, inventory, packets) != collection["answers"]:
            raise ValueError("evidence original export metadata changed")
        collected = read_bound(_bound_file(root / "private/collected", collection["learning_bundle"]))
        if collected != expected:
            raise ValueError("evidence collected judgments differ from original display mapping")
        exports = {item["assessor_id"]: item for item in collection["answers"]}
        for case in expected["cases"]:
            by_assessor = {item["assessor_id"]: item for item in case["judgments"]}
            for assessor in packets:
                judgment = by_assessor.get(assessor)
                status = "TECHNICAL_FAILURE" if case["technical_failure"] else judgment["status"] if judgment else "MISSING"
                flat = _flat_components(judgment["components"]) if judgment and judgment["components"] else {}
                add_observation(str(root), case, assessor,
                    {field: {"state": flat[field], "basis": judgment["reason"], "reuse_confirmed": False}
                     if field in flat else None for field in COMPONENT_FIELDS},
                    {side: judgment["components"][side]["region"] if flat else None for side in ("a", "b")},
                    pixels, status, exports.get(assessor), judgment["prior_exposure"] if judgment else None)
        cohorts.append({"folder": str(root), "case_count": len(expected["cases"]),
                        "declared_roles": expected["roles"],
                        "historical_config_drift": drift, "current_native_and_display_pixels": "VERIFIED",
                        "original_export_mapping": "VERIFIED"})

    if component_folder is not None:
        root = Path(component_folder).resolve()
        phase = _verified_component_phase(root, "primary")
        source = phase["source"]
        read_bound(root / "private/source.json", source["source_sha256"])
        read_bound(root / "private/primary_preparation.json", phase["preparation_sha256"])
        prep_root = Path(source["source"]["preparation"]["folder"])
        prep = read_bound(prep_root / "private/preparation.json", source["source"]["preparation"]["sha256"])
        bundle = read_bound(_bound_file(prep_root, prep["learning_bundle"]))
        validate_learning_bundle(bundle, inventory)
        source_cases = {case["case_id"]: case for case in bundle["cases"]}
        pixels = current_crops(bundle, {case["case_id"]: case["decoded"] for case in prep["source_bindings"]})
        continuation = read_bound(root / "continuation/private/preparation.json")
        if continuation["primary_preparation_sha256"] != phase["preparation_sha256"]:
            raise ValueError("component first-export preparation changed")
        for assessor, binding in continuation["assessors"].items():
            read_bound(root / "primary" / assessor / "packet.json",
                       phase["preparation"]["packets"][assessor]["sha256"])
            export = read_bound(root / "continuation" / source_path(binding["source_export_path"]), binding["source_export_sha256"])
            judgments = _component_resume_answers(export, phase["packets"][assessor])["judgments"]
            for selected in phase["preparation"]["cases"]:
                case = source_cases[selected["source_case_id"]]
                judgment = judgments.get(selected["case_id"])
                for side, image in (selected["images"] or {}).items():
                    with Image.open(root / "primary" / assessor / image["asset"]) as delivered:
                        crop = pixels[(case["case_id"], side)]
                        if delivered.mode != "RGB" or delivered.size != crop.size or delivered.tobytes() != crop.tobytes():
                            raise ValueError("component display differs from current native crop")
                status = "TECHNICAL_FAILURE" if case["technical_failure"] or (judgment and judgment["technical_failure"]) else "OBSERVED" if judgment else "MISSING"
                add_observation(str(root), case, assessor,
                    judgment["components"] if judgment else dict.fromkeys(COMPONENT_FIELDS),
                    judgment["regions"] if judgment else dict.fromkeys(("a", "b")), pixels, status,
                    {"path": str(root / "continuation" / binding["source_export_path"]), "sha256": binding["source_export_sha256"]},
                    judgment["prior_exposure"] if judgment else None, selected["case_id"])
        supplement_path = root / "private/supplement.json"
        if supplement_path.exists():
            export_bindings = {assessor: {"path": f"continuation/{binding['source_export_path']}",
                                         "sha256": binding["source_export_sha256"]}
                               for assessor, binding in continuation["assessors"].items()}
            supplement = _validated_owner_component_supplement(read_bound(supplement_path), phase, export_bindings)
            supplements.append({"path": str(supplement_path), "record": supplement,
                                "included_in_first_export_counts": False})
        cohorts.append({"folder": str(root), "case_count": len(phase["preparation"]["cases"]),
                        "declared_roles": bundle["roles"],
                        "current_native_and_display_pixels": "VERIFIED", "original_export_mapping": "VERIFIED",
                        "post_export_supplements": "SEPARATE_NOT_POOLED"})

    def capacity(rows, image_side=None):
        images = [row["images"][side] for row in rows for side in ((image_side,) if image_side else ("a", "b"))]
        return {"observation_count": len(rows),
                "unordered_image_pair_count": len({tuple(sorted(image["image_id"] for image in row["images"].values())) for row in rows}),
                "unique_image_count": len({image["image_id"] for image in images}),
                "unique_pixel_source_count": len({image["source_image_sha256"] for image in images if image["source_image_sha256"]}),
                "unique_identity_count": len({image["individual_id"] for image in images}),
                "recorded_exposure_identity_count": len({image["individual_id"] for image in images if image["recorded_identity_exposure"]}),
                "assessor_prior_exposure_counts": dict(Counter(row["prior_exposure"] for row in rows)),
                "known_acquisition_unit_count": len({(image["source"], image["encounter_id"]) for image in images if not _is_unknown(image["encounter_id"])}),
                "unknown_acquisition_image_count": len({image["image_id"] for image in images if _is_unknown(image["encounter_id"])})}

    support = {}
    for field in COMPONENT_FIELDS:
        side = field[-1] if field.startswith(("visibility_", "detail_")) else None
        eligible = [row for row in observations if row["components"][field]["source_applicable"]]
        support[field] = {
            "raw_status_counts": dict(Counter(row["components"][field]["observation_status"] for row in observations)),
            "raw_state_counts": {state: sum(row["components"][field]["state"] == state for row in observations) for state in COMPONENT_STATES},
            "condition_counts": dict(Counter(row["components"][field]["condition"] for row in observations)),
            "source_applicable": capacity(eligible, side),
            "source_applicable_by_state": {state: capacity([row for row in eligible if row["components"][field]["state"] == state], side) for state in COMPONENT_STATES},
            "admitted_training_target_count": 0,
            "resolution_status_counts": dict(Counter(row["resolution_status"] for row in observations)),
            "source_applicable_by_cohort": {cohort["folder"]: capacity([
                row for row in eligible if row["cohort"] == cohort["folder"]], side) for cohort in cohorts},
            "prospective_objective": "THREE_STATE_CE_ON_ADMITTED_REFERENCE_MASK",
        }
    audit = {"schema_version": "pferi.evidence_binding_audit.1", "pipeline_version": "pferi.evidence_binding.1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=context["repository_root"], text=True).strip(),
            "inputs": inputs, "config_sha256": context["inputs"]["resources_config"]["sha256"],
            "input_manifest_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "implementation_sha256": {name: sha256_file(context["repository_root"] / name) for name in (
                "src/pferi/data/review_answers.py", "src/pferi/data/review_materials.py", "src/pferi/data/evidence.py",
                "src/pferi/data/review_page.py", "src/pferi/data/inventory.py", "src/pferi/data/core.py",
                "src/pferi/mask_qa/qa.py", "src/pferi/annotation_producer.py", "src/pferi/matcher.py",
                "scripts/inspect_resources.py")},
            "cohorts": cohorts, "observations": observations, "component_support": support,
            "post_export_supplements": supplements,
            "region_support": {"bound_manual_region_count": sum(region is not None for row in observations for region in row["regions"].values()),
                               "source_applicable_by_side": {side: capacity([
                                   row for row in observations if row["regions"][side] is not None
                                   and row["components"][f"visibility_{side}"]["state"] == "YES"], side)
                                   for side in ("a", "b")},
                               "localization_objective": "UNSELECTED", "admitted_training_target_count": 0},
            "training_readiness": "HOLD", "model_calls": 0, "training_targets_created": False,
            "unmet_requirements": ["Admitted partial-component training producer/consumer and development roles.",
                "Independent component references on actual predicted regions and localization objective.",
                "Qualified real encoder/detail interface and M-error event support.",
                "Prospective E decision criteria, controls and compute budget."],
            "interpretation": "Source-applicable observations retain their original manually judged regions; counts are not qualified training targets or independent sample sizes. No predicted region inherits these labels."}
    return audit, crop_cache


def audit_evidence_binding(config_path, review_folders=(), component_folder=None):
    """Trace retained human observations to current native pixels; admit no targets."""
    audit, _ = _evidence_binding(config_path, review_folders, component_folder)
    return audit


def load_evidence_development(config_path, review_folders=(), component_folder=None):
    """Load bound source supervision and original-region pixels without a model."""
    from pferi.matcher import native_region_rgb

    audit, crop_cache = _evidence_binding(config_path, review_folders, component_folder)
    if not audit["observations"]:
        raise ValueError("component development requires existing source observations")
    native_images = {identifier: Image.fromarray(pixels) for identifier, (_, pixels) in crop_cache.items()}
    samples = []
    for observation in audit["observations"]:
        sample = source_component_target(observation)
        sample["images"] = {side: native_images.get(image["image_id"])
                            for side, image in observation["images"].items()}
        sample["region_images"] = {
            side: native_region_rgb(sample["images"][side], region)[1] if region is not None else None
            for side, region in sample["regions"].items()
        }
        sample["input_bindings"] = {
            side: {**image, "native_input": crop_cache[image["image_id"]][0]
                   if image["image_id"] in crop_cache else None,
                   "region_input": observation["regions"][side]}
            for side, image in observation["images"].items()
        }
        samples.append(sample)
    return {"protocol": SOURCE_COMPONENT_PROTOCOL, "audit": audit, "samples": samples,
            "independent_references_created": False, "training_run_admitted": False}


def inspect_evidence_group_capacity(config_path, audit_path, development_check_path):
    """Check known two-role state capacity of frozen observations without assigning roles."""
    import importlib.metadata
    import platform
    import time

    from pferi.data.inventory import summarize_evidence_group_capacity

    started = time.monotonic()
    root = Path(__file__).resolve().parents[3]
    audit_path, development_check_path = Path(audit_path).resolve(), Path(development_check_path).resolve()
    audit, audit_hash = _read_json(audit_path)
    check, check_hash = _read_json(development_check_path)
    if not isinstance(audit, dict) or audit.get("schema_version") != "pferi.evidence_binding_audit.1":
        raise ValueError("group capacity requires a saved evidence binding audit")
    if (not isinstance(check, dict) or check.get("schema_version") != "pferi.evidence_development_check.1"
            or check.get("status") != "DATA_TARGET_LOSS_CHAIN_PASSED"):
        raise ValueError("group capacity requires the saved source-development check")
    for key in ("inputs", "input_manifest_sha256", "config_sha256"):
        if audit[key] != check[key]:
            raise ValueError(f"group capacity source artifacts disagree on {key}")
    if hashlib.sha256(json.dumps(audit["inputs"], sort_keys=True, separators=(",", ":")).encode()).hexdigest() != audit["input_manifest_sha256"]:
        raise ValueError("saved source input manifest hash does not match")
    if sha256_file(Path(config_path)) != audit["config_sha256"]:
        raise ValueError("group capacity resources configuration changed")

    def key(record):
        return tuple(record[name] for name in ("cohort", "case_id", "assessor_id"))

    samples = {}
    for sample in check["samples"]:
        identifier = key(sample["source"])
        if identifier in samples:
            raise ValueError("duplicate development-check observation")
        samples[identifier] = sample
    observations = {}
    for observation in audit["observations"]:
        identifier = key(observation)
        if identifier in observations:
            raise ValueError("duplicate binding-audit observation")
        observations[identifier] = observation
        if identifier not in samples:
            raise ValueError("binding observation is missing from development check")
        expected = source_component_target(observation)
        sample = samples[identifier]
        if any(name not in sample or sample[name] != value for name, value in expected.items()):
            raise ValueError("development source targets or regions differ from the binding audit")
        for side, image in observation["images"].items():
            binding = sample["input_bindings"][side]
            if any(name not in binding or binding[name] != value for name, value in image.items()):
                raise ValueError("development image bindings differ from the binding audit")
    if samples.keys() != observations.keys():
        raise ValueError("development check contains observations absent from the binding audit")
    for field in COMPONENT_FIELDS:
        counts = {state: sum(row["components"][field]["source_applicable"]
                             and row["components"][field]["state"] == state
                             for row in observations.values()) for state in COMPONENT_STATES}
        if (check["component_state_counts"][field] != counts
                or check["component_counts"][field] != sum(counts.values())):
            raise ValueError("development component counts differ from observed source targets")
        saved_support = audit["component_support"][field]
        if (saved_support["source_applicable"]["observation_count"] != sum(counts.values())
                or any(saved_support["source_applicable_by_state"][state]["observation_count"] != count
                       for state, count in counts.items())):
            raise ValueError("binding component support differs from its source observations")

    metadata = audit["inputs"]["metadata_csv"]
    metadata_path = Path(metadata["path"])
    if sha256_file(metadata_path) != metadata["sha256"]:
        raise ValueError("group capacity metadata differs from the frozen source binding")
    provider_rows = [row for _, row in read_source(metadata_path)]
    if sha256_file(metadata_path) != metadata["sha256"]:
        raise ValueError("group capacity metadata changed during reading")
    capacity = summarize_evidence_group_capacity(audit["observations"], provider_rows)
    config = {
        "capacity": capacity["protocol"], "reference": "SOURCE_APPLICABLE_UNADJUDICATED_OBSERVATIONS",
        "retention": "ALL_SOURCE_CASES_AND_ASSESSORS", "roles": "FEASIBILITY_ONLY_NO_ASSIGNMENT",
        "metadata_closure": "ALL_ROWS_IN_THE_FROZEN_BOUND_PROVIDER_TABLE",
        "required_states": list(COMPONENT_STATES), "role_count": 2,
        "head_subset_family": ["visibility", "detail", "same_side"],
        "full_condition_slots": list(COMPONENT_FIELDS),
    }
    manifest = {
        "binding_audit": {"path": str(audit_path), "sha256": audit_hash},
        "development_check": {"path": str(development_check_path), "sha256": check_hash},
        "metadata_csv": metadata,
        "resources_config": {"path": str(Path(config_path).resolve()), "sha256": audit["config_sha256"]},
    }
    return {
        "schema_version": "pferi.evidence_group_capacity_report.1",
        "pipeline_version": capacity["schema_version"], "status": "KNOWN_DEPENDENCY_CAPACITY_ONLY",
        "decision": capacity["decision"]["full_condition_status"],
        "full_condition_known_feasible": capacity["decision"]["known_feasible"],
        "capacity": capacity["capacity"],
        "summary": {"source_observation_count": len(audit["observations"]),
                    "retained_case_count": len({(row["cohort"], row["case_id"]) for row in audit["observations"]}),
                    "sampled_image_count": len({image["image_id"] for row in audit["observations"] for image in row["images"].values()}),
                    "sampled_identity_count": len({image["individual_id"] for row in audit["observations"] for image in row["images"].values()}),
                    "known_dependency_group_count": len(capacity["capacity"]["groups"]),
                    "provider_image_count": len(provider_rows),
                    "provider_identity_count": len({row["unique_name"] for row in provider_rows})},
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "input_manifest": manifest,
        "input_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "config": config, "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "implementation_sha256": {name: sha256_file(root / name) for name in (
            "src/pferi/data/inventory.py", "src/pferi/data/review_answers.py", "src/pferi/data/evidence.py",
            "src/pferi/data/core.py", "scripts/inspect_resources.py",
        )},
        "source_provenance": {label: {key: record[key] for key in (
            "schema_version", "pipeline_version", "generated_at_utc", "git_commit", "input_manifest_sha256",
            "config_sha256", "implementation_sha256",
        )} for label, record in (("binding_audit", audit), ("development_check", check))},
        "runtime": {"python": platform.python_version(), "pandas": importlib.metadata.version("pandas")},
        "execution": {"model_loads": 0, "encoder_batches": 0, "optimizer_steps": 0,
                      "lp_calls": 0, "image_decodes": 0, "elapsed_seconds": time.monotonic() - started},
        "roles_assigned": False, "training_run_admitted": False,
        "independent_evidence_validity": "NOT_EVALUATED", "fixed_M_utility": "NOT_EVALUATED",
        "interpretation": "Known-dependency state-support feasibility only; no partition is assigned and no scientific or training admission follows.",
    }


def _distribution(values, categories):
    counts = Counter(values)
    return {category: counts[category] for category in categories}


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _agreement_summary(cases, assessor_ids):
    left_id, right_id = assessor_ids
    component_matches = dict.fromkeys(COMPONENT_FIELDS, 0)
    state_matches = 0
    all_component_matches = 0
    located_detail_matches = 0
    located_detail_denominator = 0
    complete_pairs = 0
    for case in cases:
        left, right = (case["assessors"][assessor] for assessor in (left_id, right_id))
        if left["status"] != "COMPLETE" or right["status"] != "COMPLETE":
            continue
        complete_pairs += 1
        left_components = _flat_components(left["components"])
        right_components = _flat_components(right["components"])
        for field in COMPONENT_FIELDS:
            component_matches[field] += left_components[field] == right_components[field]
        all_component_matches += left_components == right_components
        for side in ("a", "b"):
            if left["components"][side]["visibility"] == right["components"][side]["visibility"] == "YES":
                located_detail_denominator += 1
                located_detail_matches += left["components"][side]["detail"] == right["components"][side]["detail"]
        state_matches += left["derived_channel_state"] == right["derived_channel_state"]

    denominator = complete_pairs
    component_counts = {
        field: {
            "exact_matches": count,
            "denominator": denominator,
            "agreement_fraction": _fraction(count, denominator),
        }
        for field, count in component_matches.items()
    }
    pooled_matches = sum(component_matches.values())
    return {
        "eligible_complete_pair_cases": complete_pairs,
        "all_six_components_agree_cases": all_component_matches,
        "components": component_counts,
        "image_components": {
            name: {
                "exact_matches": component_matches[f"{name}_a"] + component_matches[f"{name}_b"],
                "denominator": denominator * 2,
                "agreement_fraction": _fraction(
                    component_matches[f"{name}_a"] + component_matches[f"{name}_b"], denominator * 2,
                ),
            }
            for name in ("visibility", "detail")
        },
        "detail_when_both_regions_located": {
            "exact_matches": located_detail_matches,
            "denominator": located_detail_denominator,
            "agreement_fraction": _fraction(located_detail_matches, located_detail_denominator),
        },
        "pooled_components": {
            "exact_matches": pooled_matches,
            "denominator": denominator * len(COMPONENT_FIELDS),
            "agreement_fraction": _fraction(pooled_matches, denominator * len(COMPONENT_FIELDS)),
        },
        "derived_judgment_state_agreement": {
            "exact_matches": state_matches,
            "denominator": denominator,
            "agreement_fraction": _fraction(state_matches, denominator),
            "interpretation": "agreement between independently derived judgment states; not adjudicated truth",
        },
    }


def summarize_review_answers(collection_folder):
    """Verify a collected qualification bundle and describe raw assessor judgments."""
    collection_root = Path(collection_folder).resolve()
    receipt_path = collection_root / "collection.json"
    receipt, receipt_hash = _read_json(receipt_path)
    _object(receipt, {
        "schema_version", "generated_at", "git_commit", "preparation_path",
        "preparation_sha256", "answers", "learning_bundle", "automatic_resolution",
    }, "collection receipt")
    if receipt["schema_version"] != "pferi.review_collection.1":
        raise ValueError("unsupported review collection schema")
    if receipt["automatic_resolution"] is not False:
        raise ValueError("review collection must record automatic_resolution=false")
    _identifier(receipt["generated_at"], "collection.generated_at")
    _identifier(receipt["git_commit"], "collection.git_commit")
    preparation_path = Path(_identifier(receipt["preparation_path"], "collection.preparation_path"))
    if not preparation_path.is_absolute() or preparation_path.name != "preparation.json" or preparation_path.parent.name != "private":
        raise ValueError("collection preparation_path must name a private preparation.json")
    preparation_root = preparation_path.parent.parent
    private_root = preparation_root / "private"
    if not collection_root.is_relative_to(private_root.resolve()):
        raise ValueError("collection must remain inside the preparation's private directory")
    if str(preparation_path.resolve()) != receipt["preparation_path"]:
        raise ValueError("collection preparation_path must be canonical")

    preparation, preparation_hash, inventory, empty_bundle, packets = _verified_preparation(preparation_root)
    if preparation_hash != receipt["preparation_sha256"]:
        raise ValueError("collection preparation binding changed")

    _object(receipt["learning_bundle"], {"path", "sha256"}, "collection.learning_bundle")
    bundle_path = _bound_file(collection_root, receipt["learning_bundle"])
    bundle, bundle_hash = _read_json(bundle_path)
    validate_learning_bundle(bundle, inventory)
    if sha256_file(bundle_path) != bundle_hash:
        raise ValueError(f"learning bundle changed while reading: {bundle_path}")

    answer_records = _list(receipt["answers"], "collection.answers", nonempty=True)
    if len(answer_records) > 2:
        raise ValueError("collection may bind one or two original answer files")
    answer_paths = []
    for index, record in enumerate(answer_records):
        _object(record, {"path", "sha256", "assessor_id", "packet_id", "session_wall_seconds"}, f"collection.answers[{index}]")
        answer_path = Path(_identifier(record["path"], f"collection.answers[{index}].path"))
        if not answer_path.is_absolute():
            raise ValueError("collected original answer paths must be absolute")
        _identifier(record["assessor_id"], f"collection.answers[{index}].assessor_id")
        _identifier(record["packet_id"], f"collection.answers[{index}].packet_id")
        _finite_number(record["session_wall_seconds"], f"collection.answers[{index}].session_wall_seconds")
        if not isinstance(record["sha256"], str) or sha256_file(answer_path) != record["sha256"]:
            raise ValueError(f"original answer binding changed: {answer_path}")
        answer_paths.append(answer_path)

    expected_bundle = copy.deepcopy(empty_bundle)
    mapped_sources = _map_answer_files(answer_paths, expected_bundle, inventory, packets)
    if mapped_sources != answer_records:
        raise ValueError("collection receipt answer records disagree with the original answer files")
    if expected_bundle != bundle:
        raise ValueError("collected learning bundle disagrees with canonical mappings from original answers")

    assessor_ids = sorted(packets)
    display_numbers = {
        assessor: {
            case["case_id"]: index
            for index, case in enumerate(packet["cases"], 1)
        }
        for assessor, (packet, _) in packets.items()
    }
    answer_sources = {source["assessor_id"]: source for source in mapped_sources}
    image_by_id = {image["image_id"]: image for image in inventory["images"]}
    case_records = []
    for case in bundle["cases"]:
        source = image_by_id[case["images"]["a"]["image_id"]]["source"]
        reference = case["identity_reference"]
        provider_class = reference["label"] if reference["status"] == "PROVIDER_LABEL" else reference["status"]
        raw_by_assessor = {judgment["assessor_id"]: judgment for judgment in case["judgments"]}
        assessor_records = {}
        for assessor in assessor_ids:
            judgment = raw_by_assessor.get(assessor)
            if judgment is None:
                assessor_records[assessor] = {
                    "displayed_case_number": display_numbers[assessor].get(case["case_id"]),
                    "status": "MISSING", "prior_exposure": None, "elapsed_seconds": None,
                    "components": None, "reason": None, "derived_channel_state": None,
                }
                continue
            components = judgment["components"]
            assessor_records[assessor] = {
                "displayed_case_number": display_numbers[assessor].get(case["case_id"]),
                "status": judgment["status"], "prior_exposure": judgment["prior_exposure"],
                "elapsed_seconds": judgment["elapsed_seconds"], "components": components,
                "reason": judgment["reason"],
                "derived_channel_state": derive_channel_state(components) if components is not None else None,
            }
        if all(assessor_records[assessor]["status"] == "COMPLETE" for assessor in assessor_ids):
            flat = {assessor: _flat_components(assessor_records[assessor]["components"]) for assessor in assessor_ids}
            differences = [field for field in COMPONENT_FIELDS if flat[assessor_ids[0]][field] != flat[assessor_ids[1]][field]]
        else:
            differences = None
        case_records.append({
            "case_id": case["case_id"], "source": source,
            "technical_failure": case["technical_failure"],
            "provider_reference_status": reference["status"],
            "provider_reference_class": provider_class,
            "assessors": assessor_records,
            "component_differences": differences,
        })

    assessor_summaries = {}
    complete_judgment_count = 0
    image_visibility, image_detail = [], []
    pair_components = {field: [] for field in COMPONENT_FIELDS[4:]}
    unknown_detail_context = {"structural_unlocated": 0, "located_visibility_yes": 0}
    for assessor in assessor_ids:
        records = [case["assessors"][assessor] for case in case_records]
        judgments = [record for record in records if record["status"] != "MISSING"]
        complete = [record for record in records if record["status"] == "COMPLETE"]
        complete_judgment_count += len(complete)
        for record in complete:
            components = record["components"]
            for side in ("a", "b"):
                image_visibility.append(components[side]["visibility"])
                detail = components[side]["detail"]
                image_detail.append(detail)
                if detail == "UNKNOWN":
                    context = "located_visibility_yes" if components[side]["visibility"] == "YES" else "structural_unlocated"
                    unknown_detail_context[context] += 1
            for field in pair_components:
                pair_components[field].append(components[field])
        source = answer_sources.get(assessor)
        elapsed = [record["elapsed_seconds"] for record in judgments]
        assessor_summaries[assessor] = {
            "case_counts": {status: sum(record["status"] == status for record in records) for status in ("COMPLETE", "INCOMPLETE", "MISSING")},
            "prior_exposure_counts": _distribution((record["prior_exposure"] for record in judgments), COMPONENT_STATES),
            "component_label_counts": {
                field: _distribution(
                    (_flat_components(record["components"])[field] for record in complete),
                    COMPONENT_STATES,
                )
                for field in COMPONENT_FIELDS
            },
            "derived_channel_state_counts": _distribution(
                (record["derived_channel_state"] for record in complete), CHANNEL_STATES,
            ),
            "session_wall_seconds": source["session_wall_seconds"] if source else None,
            "per_case_elapsed_seconds": {
                "judgment_count": len(elapsed),
                "sum": sum(elapsed),
                "median": statistics.median(elapsed) if elapsed else None,
            },
        }

    strata = {}
    for case in case_records:
        key = (case["source"], case["provider_reference_class"])
        strata.setdefault(key, []).append(case)
    stratified = []
    for (source, provider_class), cases in sorted(strata.items()):
        stratified.append({
            "source": source,
            "provider_reference_class": provider_class,
            "case_count": len(cases),
            "assessor_case_counts": {
                assessor: {
                    status: sum(case["assessors"][assessor]["status"] == status for case in cases)
                    for status in ("COMPLETE", "INCOMPLETE", "MISSING")
                }
                for assessor in assessor_ids
            },
            "agreement": _agreement_summary(cases, assessor_ids),
        })

    agreement = _agreement_summary(case_records, assessor_ids)
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "method_version": SUMMARY_METHOD_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True,
        ).strip(),
        "collection_generated_at": receipt["generated_at"],
        "collection_git_commit": receipt["git_commit"],
        "raw_mapping_verified": True,
        "automatic_adjudication": False,
        "interpretation": {
            "agreement_eligibility": "only pairs with two COMPLETE raw judgments; missing and incomplete cases are excluded",
            "derived_channel_state": "computed separately from each COMPLETE raw judgment; not adjudicated truth",
            "provider_reference_class": "official identity-reference class; not an evidence judgment or training label",
            "strata": "descriptive counts only; one case per stratum does not establish precision",
            "formal_evaluation": False,
        },
        "input_hashes": {
            "collection_receipt": receipt_hash,
            "preparation": preparation_hash,
            "preparation_inputs": {name: binding["sha256"] for name, binding in preparation["inputs"].items()},
            "learning_bundle": bundle_hash,
            "original_answers": {
                source["assessor_id"]: source["sha256"] for source in mapped_sources
            },
        },
        "assessors": assessor_summaries,
        "learning": summarize_learning_bundle(bundle, inventory),
        "agreement": agreement,
        "aggregate_distributions": {
            "complete_raw_judgments": complete_judgment_count,
            "images": {
                "visibility": _distribution(image_visibility, COMPONENT_STATES),
                "detail": _distribution(image_detail, COMPONENT_STATES),
                "unknown_detail_by_context": unknown_detail_context,
            },
            "pair_components": {
                field: _distribution(values, COMPONENT_STATES)
                for field, values in pair_components.items()
            },
        },
        "source_provider_strata": stratified,
        "cases": case_records,
    }


def _validated_reference_recovery_export(record, packet):
    """Validate one separate recovery export without deriving evidence labels."""
    from pferi.data.review_page import _RECOVERY_FIELD_KEYS, _reference_recovery_packet

    packet = _reference_recovery_packet(packet)
    _object(record, {
        "schema_version", "packet_id", "assessor_id", "session_wall_seconds", "judgments",
    }, "recovery answers")
    if record["schema_version"] != REFERENCE_RECOVERY_ANSWER_SCHEMA:
        raise ValueError("unsupported recovery answer schema")
    for key in ("packet_id", "assessor_id"):
        if record[key] != packet[key]:
            raise ValueError(f"recovery answer {key} does not match the assigned packet")
    session_seconds = _finite_number(record["session_wall_seconds"], "session_wall_seconds")
    if session_seconds < 0:
        raise ValueError("session_wall_seconds must be nonnegative")
    case_ids = {case["case_id"] for case in packet["cases"]}
    judgments = {}
    for item in _list(record["judgments"], "recovery judgments"):
        _object(item, {"case_id", "status", "fields", "technical_failure"}, "recovery judgment")
        case_id = _identifier(item["case_id"], "recovery judgment.case_id")
        if case_id not in case_ids or case_id in judgments:
            raise ValueError("unknown or duplicate recovery case_id")
        fields = _object(item["fields"], set(_RECOVERY_FIELD_KEYS), "recovery support fields")
        if any(not isinstance(fields[key], str) for key in _RECOVERY_FIELD_KEYS):
            raise ValueError("recovery support fields must be text")
        status = _enum(item["status"], (
            "SUPPLEMENTED", "UNRESOLVED", "TECHNICAL_FAILURE", "INCOMPLETE", "MISSING",
        ), "recovery status")
        failure = item["technical_failure"]
        any_text = any(fields[key].strip() for key in _RECOVERY_FIELD_KEYS)
        if status == "TECHNICAL_FAILURE":
            failure = _object(failure, {"stage", "reason"}, "recovery technical_failure")
            if failure["stage"] != "image_delivery":
                raise ValueError("recovery technical failure must be an image-delivery failure")
            _reason(failure["reason"], "recovery technical failure reason")
        elif failure is not None:
            raise ValueError("only a technical-failure recovery status may contain a failure")
        elif status == "SUPPLEMENTED":
            if any(not fields[key].strip() for key in _RECOVERY_FIELD_KEYS):
                raise ValueError("SUPPLEMENTED requires all six nonblank support fields")
        elif status == "MISSING" and any_text:
            raise ValueError("MISSING recovery judgments must have empty support fields")
        judgments[case_id] = item
    if set(judgments) != case_ids:
        raise ValueError("recovery export must distinguish every packet case, including missing work")
    return judgments


def _recovery_collection_output(target, output_folder):
    target = Path(target).resolve()
    private_root = (target / "private").resolve()
    requested = Path(output_folder).absolute()
    if requested.is_symlink():
        raise FileExistsError(f"recovery collection output is a symbolic link: {requested}")
    output = requested.resolve()
    if not output.is_relative_to(private_root):
        raise ValueError("recovery collection output must stay inside target/private")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"recovery collection output already exists: {output}")
    return target, output


def collect_reference_recovery_answers(recovery_folder, answer_paths, output_folder=None):
    """Bind two original recovery exports and record joint review as pending."""
    from pferi.data.review_materials import _verified_reference_recovery

    root = Path(recovery_folder).resolve()
    requested_output = output_folder or root / "private/collected"
    root, output = _recovery_collection_output(root, requested_output)
    verified = _verified_reference_recovery(root)
    answer_paths = list(answer_paths)
    if len(answer_paths) != 2:
        raise ValueError("reference recovery collection requires both assessor exports")
    input_records, seen_assessors = {}, set()
    for answer_path in answer_paths:
        answer_path = Path(answer_path)
        record, digest = _read_json(answer_path)
        raw = answer_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"recovery answer changed while reading: {answer_path}")
        assessor = record.get("assessor_id") if isinstance(record, dict) else None
        if assessor not in verified["packets"] or assessor in seen_assessors:
            raise ValueError("provide one original recovery export from each distinct assessor")
        packet, _ = verified["packets"][assessor]
        judgments = _validated_reference_recovery_export(record, packet)
        seen_assessors.add(assessor)
        input_records[assessor] = {
            "path": answer_path.resolve(), "sha256": digest, "bytes": raw,
            "record": record, "judgments": judgments,
        }
    if seen_assessors != {"assessor_a", "assessor_b"}:
        raise ValueError("both reference recovery assessor exports are required")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        staged_answers, timings, over_budget = {}, {}, {}
        for assessor in ("assessor_a", "assessor_b"):
            source = input_records[assessor]
            filename = f"answers_{assessor}.json"
            answer_path = staging / filename
            answer_path.write_bytes(source["bytes"])
            staged_record, staged_hash = _read_json(answer_path)
            if staged_hash != source["sha256"]:
                raise ValueError("saved recovery export differs from the exact source bytes")
            packet = verified["packets"][assessor][0]
            staged_answers[assessor] = _validated_reference_recovery_export(staged_record, packet)
            seconds = staged_record["session_wall_seconds"]
            timings[assessor] = seconds
            over_budget[assessor] = seconds > 600

        case_statuses = []
        for packet_case in verified["packets"]["assessor_a"][0]["cases"]:
            case_id = packet_case["case_id"]
            by_assessor = {
                assessor: staged_answers[assessor][case_id]["status"]
                for assessor in ("assessor_a", "assessor_b")
            }
            case_statuses.append({"case_id": case_id, "assessors": by_assessor})
        bindings = {
            assessor: {
                "path": f"answers_{assessor}.json", "sha256": input_records[assessor]["sha256"],
                "source_path": str(input_records[assessor]["path"]),
                "packet_id": verified["packets"][assessor][0]["packet_id"],
                "session_wall_seconds": timings[assessor],
            }
            for assessor in ("assessor_a", "assessor_b")
        }
        summary = {
            "schema_version": "pferi.reference_recovery_summary.1",
            "method_version": "pferi.reference_recovery_summary.1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "preparation_sha256": verified["receipt_hash"],
            "raw_exports_preserved": True, "automatic_adjudication": False,
            "training_targets_created": False,
            "session_wall_seconds": timings, "session_exceeds_ceiling": over_budget,
            "assessor_budget_compliance": (
                "NOT_ESTABLISHED" if any(over_budget.values()) else "WITHIN_ASSESSOR_LIMIT"
            ),
            "joint_review": "PENDING", "joint_wall_seconds": None,
            "joint_time_limit_seconds": 300,
            "scientific_disposition": "PENDING_JOINT_ANATOMICAL_REVIEW",
            "cases": case_statuses,
        }
        receipt = {
            "schema_version": "pferi.reference_recovery_collection.1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True,
            ).strip(),
            "preparation_path": str((root / "private/preparation.json").resolve()),
            "preparation_sha256": verified["receipt_hash"], "answers": bindings,
            "summary": {"path": "summary.json", "sha256": None},
            "automatic_adjudication": False, "training_targets_created": False,
            "joint_review": "PENDING", "joint_wall_seconds": None, "joint_time_limit_seconds": 300,
            "scientific_disposition": "PENDING_JOINT_ANATOMICAL_REVIEW",
        }
        _atomic_write_json(summary, staging / "summary.json")
        receipt["summary"]["sha256"] = sha256_file(staging / "summary.json")
        _atomic_write_json(receipt, staging / "collection.json")
        if output.exists():
            raise FileExistsError(f"recovery collection output appeared during collection: {output}")
        os.replace(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


WITNESS_REGION_ANSWER_SCHEMA = "pferi.witness_region_answers.1"
WITNESS_REGION_COLLECTION_SCHEMA = "pferi.witness_region_collection.1"
WITNESS_REGION_LIMIT_SECONDS = 2700.0
WITNESS_REGION_IMPLEMENTATION_FILES = (
    "src/pferi/data/review_answers.py",
    "src/pferi/data/review_materials.py",
    "src/pferi/data/review_page.py",
    "src/pferi/data/core.py",
    "src/pferi/risk_preparation.py",
    "src/pferi/io.py",
    "scripts/prepare_review.py",
)


def _verified_witness_region_source(preparation_folder):
    """Verify the completed region run, all saved outputs, and its current inputs."""
    from pferi.data.review_materials import _resource_path
    from pferi.risk_preparation import _assert_manifest_current, _canonical_hash

    source_folder = Path(preparation_folder)
    if source_folder.is_symlink():
        raise ValueError("witness region preparation may not be a symbolic link")
    source_folder = source_folder.resolve(strict=True)
    if not source_folder.is_dir():
        raise ValueError("witness region preparation must be a directory")
    run_root = source_folder.parent
    run_path = run_root / "run.json"
    run, run_sha256 = _read_json(run_path)
    output_directory = run.get("output_directory")
    if (run.get("schema_version") != "pferi.reference_witness_run.1"
            or run.get("pipeline_version") != "pferi.reference_witness.1"
            or run.get("stage") != "regions" or run.get("status") != "COMPLETED"
            or not isinstance(output_directory, str) or Path(output_directory).resolve() != run_root):
        raise ValueError("witness collection requires the completed reference-witness regions run")

    input_manifest = run.get("input_manifest")
    implementation = run.get("implementation_bindings")
    if (not isinstance(input_manifest, dict) or not input_manifest
            or run.get("input_manifest_sha256") != _canonical_hash(input_manifest)):
        raise ValueError("witness run input manifest fingerprint does not match")
    if (not isinstance(implementation, dict)
            or run.get("implementation_sha256") != _canonical_hash(implementation)):
        raise ValueError("witness run historical implementation fingerprint does not match")
    _assert_manifest_current(input_manifest)
    if (set(input_manifest) != {"resources_config", "nomination.json", "report.json", "nomination_run"}
            or run.get("config_sha256") != input_manifest["resources_config"].get("sha256")):
        raise ValueError("witness regions run source bindings are incomplete")

    artifacts = run.get("artifacts_sha256")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("witness regions run is missing its artifact hashes")
    actual_artifacts = {}
    for path in source_folder.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"witness region source contains a symbolic link: {path}")
        if path.is_file():
            actual_artifacts[path.relative_to(run_root).as_posix()] = sha256_file(path)
    if actual_artifacts != artifacts:
        raise ValueError("witness regions run artifacts are missing, changed, or unlisted")
    if "regions/private/preparation.json" not in artifacts:
        raise ValueError("witness regions run does not bind its private preparation")

    preparation_path = source_folder / "private" / "preparation.json"
    preparation, preparation_sha256 = _read_json(preparation_path)
    if (preparation.get("schema_version") != "pferi.witness_region_preparation.1"
            or preparation.get("status") != "PREPARED"
            or preparation.get("phase") != "IMAGE_REGION_PROPOSAL"
            or preparation.get("scientific_status") != "NOT_EVALUATED"
            or preparation.get("training_targets_created") != 0
            or preparation.get("model_calls") != 0):
        raise ValueError("unsupported witness region preparation receipt")
    preparation_manifest = preparation.get("input_manifest")
    if (not isinstance(preparation_manifest, dict) or not preparation_manifest
            or preparation.get("input_manifest_sha256") != _canonical_hash(preparation_manifest)):
        raise ValueError("witness preparation input manifest fingerprint does not match")
    _assert_manifest_current(preparation_manifest)
    if (preparation.get("config_sha256") != run["config_sha256"]
            or preparation.get("pipeline_version") != run["pipeline_version"]):
        raise ValueError("witness preparation disagrees with the completed source run")

    config_path = Path(input_manifest["resources_config"]["path"]).resolve(strict=True)
    config = load_config(config_path)
    repository_root = Path(__file__).resolve().parents[3]
    paths = config["paths"]
    image_root = _resource_path(repository_root, paths["image_root"], "image_root")
    model_cache = _resource_path(repository_root, paths["model_cache"], "model_cache") if paths.get("model_cache") else None
    return {
        "root": run_root, "folder": source_folder, "run_path": run_path,
        "run": run, "run_sha256": run_sha256, "artifacts": artifacts,
        "input_manifest": input_manifest,
        "preparation_path": preparation_path, "preparation": preparation,
        "preparation_sha256": preparation_sha256,
        "preparation_manifest": preparation_manifest,
        "image_root": image_root, "model_cache": model_cache,
        "repository_root": repository_root,
    }


def _witness_region_packets(source):
    preparation = source["preparation"]
    packet_ids = preparation.get("packet_ids")
    if not isinstance(packet_ids, dict) or set(packet_ids) != {"assessor_a", "assessor_b"}:
        raise ValueError("witness preparation is missing its assessor packet bindings")
    packets = {}
    for assessor in ("assessor_a", "assessor_b"):
        packet, _ = _read_json(source["folder"] / assessor / "packet.json")
        _object(packet, {
            "schema_version", "packet_id", "assessor_id", "rubric_version", "input_condition",
            "time_limit_minutes", "images",
        }, f"{assessor} witness packet")
        if (packet["schema_version"] != "pferi.witness_region_packet.1"
                or packet["assessor_id"] != assessor or packet["packet_id"] != packet_ids[assessor]
                or packet["rubric_version"] != "pferi.lateral_coat.1"
                or packet["input_condition"] != "DATASET_MASK_BBOX_NATIVE_RGB"
                or type(packet["time_limit_minutes"]) is not int or packet["time_limit_minutes"] != 45
                or not isinstance(packet["images"], list) or not packet["images"]):
            raise ValueError(f"{assessor} witness packet does not match its private preparation")
        item_ids, assets = set(), set()
        for item in packet["images"]:
            _object(item, {"item_id", "asset", "width", "height"}, "witness packet image")
            item_id = _identifier(item["item_id"], "witness packet item_id")
            if not isinstance(item["asset"], str):
                raise ValueError("witness packet asset must be a relative path")
            asset = source_path(item["asset"])
            if (item_id in item_ids or asset in assets or type(item["width"]) is not int
                    or type(item["height"]) is not int or item["width"] <= 0 or item["height"] <= 0):
                raise ValueError(f"{assessor} witness packet has invalid or duplicate images")
            item_ids.add(item_id)
            assets.add(asset)
            if f"regions/{assessor}/{asset}" not in source["artifacts"]:
                raise ValueError(f"{assessor} witness image is not bound by the source run: {asset}")
        for name in ("packet.json", "index.html"):
            if f"regions/{assessor}/{name}" not in source["artifacts"]:
                raise ValueError(f"{assessor} witness {name} is not bound by the source run")
        packets[assessor] = packet
    return packets


def _validated_witness_region_export(record, packet):
    """Validate one exact image-region export while preserving incomplete attempts."""
    _object(record, {
        "schema_version", "packet_id", "assessor_id", "rubric_version", "input_condition",
        "phase", "started_at_utc", "ended_at_utc", "setup_seconds", "session_wall_seconds",
        "total_assessor_seconds", "records",
    }, "witness region answers")
    for key, expected in (
        ("schema_version", WITNESS_REGION_ANSWER_SCHEMA),
        ("packet_id", packet["packet_id"]), ("assessor_id", packet["assessor_id"]),
        ("rubric_version", packet["rubric_version"]), ("input_condition", packet["input_condition"]),
        ("phase", "IMAGE_REGION_PROPOSAL"),
    ):
        if record[key] != expected:
            raise ValueError(f"witness answer {key} does not match its packet")

    def timestamp(value, where):
        if not isinstance(value, str):
            raise ValueError(f"{where} must be an offset-aware ISO timestamp")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"{where} must be an offset-aware ISO timestamp") from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{where} must be an offset-aware ISO timestamp")
        return parsed

    started = timestamp(record["started_at_utc"], "started_at_utc")
    ended = timestamp(record["ended_at_utc"], "ended_at_utc")
    elapsed = (ended - started).total_seconds()
    if elapsed < 0:
        raise ValueError("witness answer ended_at_utc precedes started_at_utc")
    setup = _finite_number(record["setup_seconds"], "setup_seconds")
    session = _finite_number(record["session_wall_seconds"], "session_wall_seconds")
    total = _finite_number(record["total_assessor_seconds"], "total_assessor_seconds")
    if setup < 0 or session < 0 or total < 0:
        raise ValueError("witness answer times must be nonnegative")
    if abs(float(session) - elapsed) > 0.001000001:
        raise ValueError("session_wall_seconds does not match the timestamps to millisecond precision")
    if abs(float(total) - (float(setup) + float(session))) > 0.001000001:
        raise ValueError("total_assessor_seconds does not match setup plus session time")

    expected_items = {item["item_id"] for item in packet["images"]}
    seen = set()
    answers = {}
    for index, item in enumerate(_list(record["records"], "witness answer records")):
        where = f"witness answer records[{index}]"
        _object(item, {
            "item_id", "status", "region", "prior_exposure", "support", "uncertainty", "delivery_failed",
        }, where)
        item_id = _identifier(item["item_id"], f"{where}.item_id")
        if item_id not in expected_items or item_id in seen:
            raise ValueError("witness answer has an unknown or duplicate item_id")
        seen.add(item_id)
        status = _enum(item["status"], (
            "PROPOSED", "UNASSESSED", "UNRESOLVED", "NO_ADMISSIBLE_REGION",
        ), f"{where}.status")
        region = item["region"]
        if status == "PROPOSED":
            _witness_region_geometry_issue(region, f"{where}.region")
        elif region is not None:
            raise ValueError(f"{where}.region must be null unless status is PROPOSED")
        if item["prior_exposure"] not in ("", "NO_RECALL", "RECALL", "UNCERTAIN"):
            raise ValueError(f"{where}.prior_exposure is invalid")
        if not isinstance(item["support"], str) or not isinstance(item["uncertainty"], str):
            raise ValueError(f"{where}.support and uncertainty must be text")
        if type(item["delivery_failed"]) is not bool:
            raise ValueError(f"{where}.delivery_failed must be a boolean")
        answers[item_id] = item
    if seen != expected_items:
        raise ValueError("witness answer item_ids do not exactly match its assigned packet")
    return answers


def _witness_region_geometry_issue(region, where):
    if region is None:
        return "INCOMPLETE_REGION"
    if not isinstance(region, list) or len(region) != 4:
        raise ValueError(f"{where} must be null or contain four coordinates")
    for index, value in enumerate(region):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{where}[{index}] must be numeric or null")
        _finite_number(value, f"{where}[{index}]")
    if any(value is None for value in region):
        return "INCOMPLETE_REGION"
    x0, y0, x1, y1 = region
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return "INVALID_PROPOSAL_GEOMETRY"
    return None


def _witness_region_records(source, parsed):
    preparation = source["preparation"]
    mappings = preparation.get("image_bindings")
    packet_ids = preparation.get("packet_ids")
    if (not isinstance(mappings, dict) or not isinstance(packet_ids, dict)
            or set(packet_ids) != {"assessor_a", "assessor_b"}):
        raise ValueError("witness preparation is missing private image or packet bindings")
    plan_binding = source["preparation_manifest"].get("plan")
    if not isinstance(plan_binding, dict):
        raise ValueError("witness preparation does not bind its source plan")
    plan, plan_sha256 = _read_json(Path(plan_binding["path"]))
    if plan_sha256 != plan_binding["sha256"]:
        raise ValueError("witness source plan binding changed")
    plan_images = plan.get("images")
    if not isinstance(plan_images, dict):
        raise ValueError("witness source plan is missing its image bindings")

    nomination_binding = preparation.get("nomination")
    if not isinstance(nomination_binding, dict):
        raise ValueError("witness preparation is missing its nomination binding")
    nomination_path = Path(nomination_binding["path"])
    nomination, nomination_sha256 = _read_json(nomination_path)
    if nomination_sha256 != nomination_binding["sha256"]:
        raise ValueError("witness nomination binding changed")
    selected_cases = nomination.get("selected_cases")
    if not isinstance(selected_cases, list):
        raise ValueError("witness nomination is missing selected source images")
    selected = {}
    for case in selected_cases:
        if not isinstance(case, dict) or not isinstance(case.get("images"), dict):
            raise ValueError("witness nomination contains an invalid selected case")
        for role in ("a", "b"):
            image = case["images"].get(role)
            if (not isinstance(image, dict) or not isinstance(image.get("image_id"), str)
                    or image["image_id"] in selected):
                raise ValueError("witness nomination contains an invalid or duplicate image binding")
            _identifier(case.get("pair_id"), "witness nomination pair_id")
            selected[image["image_id"]] = (case.get("pair_id"), role, image)

    records = []
    assessor_records = {}
    seen_items = set()
    for assessor in ("assessor_a", "assessor_b"):
        packet = source["packets"][assessor]
        answer = parsed[assessor]
        answers = _validated_witness_region_export(answer["record"], packet)
        rows = []
        for image in packet["images"]:
            item_id, asset = image["item_id"], source_path(image["asset"])
            if item_id in seen_items or item_id not in mappings:
                raise ValueError("witness item_id is not uniquely bound by private preparation")
            seen_items.add(item_id)
            private = mappings[item_id]
            _object(private, {"assessor_id", "image_id", "pair_id", "canonical_role", "binding", "asset_sha256"},
                    f"witness private image binding {item_id}")
            if (private["assessor_id"] != assessor or packet["packet_id"] != packet_ids[assessor]
                    or not isinstance(private["image_id"], str) or private["image_id"] not in selected):
                raise ValueError(f"witness private identity binding changed: {item_id}")
            pair_id, role, snapshot = selected[private["image_id"]]
            native = private["binding"]
            _object(native, {
                "source_image_sha256", "source_mask_rle_sha256", "native_size",
                "bbox_xyxy_exclusive", "crop_rgb_sha256",
            }, f"witness native source binding {item_id}")
            planned = plan_images.get(private["image_id"])
            if not isinstance(planned, dict):
                raise ValueError(f"witness image is absent from its bound source plan: {private['image_id']}")
            source_relative = source_path(snapshot["source_path"])
            if (private["pair_id"] != pair_id or private["canonical_role"] != role
                    or snapshot["image_id"] != private["image_id"]
                    or snapshot["source_image_sha256"] != native["source_image_sha256"]
                    or snapshot["mask_sha256"] != native["source_mask_rle_sha256"]
                    or snapshot["native_size"] != native["native_size"]
                    or snapshot["bbox_xyxy_exclusive"] != native["bbox_xyxy_exclusive"]
                    or planned.get("source_path") != source_relative
                    or planned.get("source_image_sha256") != native["source_image_sha256"]
                    or planned.get("mask_sha256") != native["source_mask_rle_sha256"]):
                raise ValueError(f"witness source-image binding changed: {item_id}")
            source_image_path = source["image_root"] / source_relative
            if sha256_file(source_image_path) != native["source_image_sha256"]:
                raise ValueError(f"witness source image changed: {source_relative}")

            size = native["native_size"]
            bbox = native["bbox_xyxy_exclusive"]
            if (not isinstance(size, list) or len(size) != 2
                    or any(type(value) is not int or value <= 0 for value in size)
                    or not isinstance(bbox, list) or len(bbox) != 4
                    or any(type(value) is not int for value in bbox)):
                raise ValueError(f"witness source dimensions are invalid: {item_id}")
            width, height = size
            left, top, right, bottom = bbox
            if not (0 <= left < right <= width and 0 <= top < bottom <= height
                    and image["width"] == right - left and image["height"] == bottom - top):
                raise ValueError(f"witness source crop bounds do not match its asset: {item_id}")
            expected_asset_sha256 = private["asset_sha256"]
            if (not isinstance(expected_asset_sha256, str)
                    or source["artifacts"].get(f"regions/{assessor}/{asset}") != expected_asset_sha256):
                raise ValueError(f"witness source asset changed: {item_id}")

            observation = answers[item_id]
            issues = []
            geometry_issue = (
                _witness_region_geometry_issue(observation["region"], f"witness region {item_id}")
                if observation["status"] == "PROPOSED" else None
            )
            if geometry_issue is not None:
                issues.append(geometry_issue)
            if observation["status"] == "UNASSESSED":
                issues.append("UNASSESSED")
            if not observation["prior_exposure"]:
                issues.append("PRIOR_EXPOSURE_NOT_RECORDED")
            if not observation["support"].strip():
                issues.append("ANATOMICAL_SUPPORT_NOT_RECORDED")
            if observation["delivery_failed"]:
                issues.append("IMAGE_DELIVERY_FAILED")
            region = copy.deepcopy(observation["region"])
            source_region = None if geometry_issue is not None or region is None else [
                float(left) + float(region[0]) * (right - left),
                float(top) + float(region[1]) * (bottom - top),
                float(left) + float(region[2]) * (right - left),
                float(top) + float(region[3]) * (bottom - top),
            ]
            row = {
                "assessor_id": assessor, "item_id": item_id,
                "pair_id": private["pair_id"], "canonical_role": private["canonical_role"],
                "source_image": {
                    "path": source_relative, "sha256": native["source_image_sha256"],
                    "native_size": list(size), "bbox_xyxy_exclusive": list(bbox),
                    "mask_rle_sha256": native["source_mask_rle_sha256"],
                },
                "source_asset": {
                    "path": f"{assessor}/{asset}", "sha256": expected_asset_sha256,
                    "width": image["width"], "height": image["height"],
                },
                "status": observation["status"], "region": region,
                "source_region_xyxy": source_region,
                "prior_exposure": observation["prior_exposure"],
                "support": observation["support"], "uncertainty": observation["uncertainty"],
                "delivery_failed": observation["delivery_failed"],
                "issues": issues, "usable_for_review": not issues,
            }
            records.append(row)
            rows.append(row)
        seconds = {key: answer["record"][key] for key in (
            "setup_seconds", "session_wall_seconds", "total_assessor_seconds",
            "started_at_utc", "ended_at_utc",
        )}
        remaining = max(0.0, WITNESS_REGION_LIMIT_SECONDS - seconds["total_assessor_seconds"])
        assessor_records[assessor] = {
            "packet_id": packet["packet_id"], "packet_path": f"{assessor}/packet.json",
            "export_path": f"exports/{assessor}.json",
            "source_export_path": answer["source_path"], "export_sha256": answer["sha256"],
            **seconds, "remaining_budget_seconds": remaining,
            "eligible_for_further_review": remaining > 0,
            "record_count": len(rows),
        }
    if seen_items != set(mappings):
        raise ValueError("witness private image bindings do not exactly match the two assessor packets")
    return records, assessor_records


def _witness_region_collection_output(output_folder, source):
    from pferi.data.review_materials import _check_output_path

    repository_root = source["repository_root"]
    target = _check_output_path(Path(output_folder), {
        "repository_root": repository_root,
        "image_root": source["image_root"], "model_cache": source["model_cache"],
    })
    if target == source["root"] or source["root"] in target.parents:
        raise ValueError("witness collection output may not be inside the source preparation run")
    return target


def _witness_region_collection_record(source, parsed, implementation_bindings, git_commit, generated_at):
    from pferi.risk_preparation import _canonical_hash

    records, assessors = _witness_region_records(source, parsed)
    exhausted = any(not item["eligible_for_further_review"] for item in assessors.values())
    input_manifest = {
        **source["input_manifest"],
        "source_run": {"path": str(source["run_path"].resolve()), "sha256": source["run_sha256"]},
        "source_preparation": {
            "path": str(source["preparation_path"].resolve()),
            "sha256": source["preparation_sha256"],
        },
        **{
            f"original_export_{assessor}": {
                "path": parsed[assessor]["source_path"], "sha256": parsed[assessor]["sha256"],
            }
            for assessor in ("assessor_a", "assessor_b")
        },
    }
    return {
        "schema_version": WITNESS_REGION_COLLECTION_SCHEMA,
        "pipeline_version": source["run"]["pipeline_version"],
        "generated_at_utc": generated_at, "git_commit": git_commit,
        "config_sha256": source["run"]["config_sha256"],
        "implementation_bindings": implementation_bindings,
        "implementation_fingerprint": _canonical_hash(implementation_bindings),
        "source_run": {"path": str(source["run_path"].resolve()), "sha256": source["run_sha256"]},
        "preparation_folder": str(source["folder"].resolve()),
        "source_preparation": {
            "path": str(source["preparation_path"].resolve()),
            "sha256": source["preparation_sha256"],
        },
        "input_manifest": input_manifest,
        "input_manifest_sha256": _canonical_hash(input_manifest),
        "source_run_input_manifest_sha256": source["run"]["input_manifest_sha256"],
        "preparation_input_manifest_sha256": source["preparation"]["input_manifest_sha256"],
        "source_artifacts_sha256": source["artifacts"],
        "assessor_time_limit_seconds": WITNESS_REGION_LIMIT_SECONDS,
        "assessors": assessors, "records": records,
        "budget_disposition": "BUDGET_EXHAUSTED" if exhausted else "WITHIN_BUDGET",
        "eligible_for_further_review": not exhausted,
        "assessor_identity_status": "REPORTED_ROLE_LABELS_ONLY",
        "independence_status": "NOT_ESTABLISHED",
        "anatomical_admissibility": "UNREVIEWED",
        "automatic_adjudication": False, "training_targets_created": False,
    }


def collect_witness_region_answers(preparation_folder, answer_paths, output_folder):
    """Seal two original region-proposal exports without anatomical adjudication."""
    from pferi.risk_preparation import _assert_manifest_current, _git_commit

    source = _verified_witness_region_source(preparation_folder)
    target = _witness_region_collection_output(output_folder, source)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"witness region collection output already exists: {target}")
    preparation = source["preparation"]
    packet_ids = preparation.get("packet_ids")
    image_bindings = preparation.get("image_bindings")
    if (not isinstance(packet_ids, dict) or set(packet_ids) != {"assessor_a", "assessor_b"}
            or not isinstance(image_bindings, dict)):
        raise ValueError("witness preparation is missing its assessor or image bindings")
    source["packets"] = _witness_region_packets(source)
    packets = source["packets"]

    answer_paths = list(answer_paths)
    if len(answer_paths) != 2:
        raise ValueError("witness region collection requires both assessor exports")
    parsed, seen = {}, set()
    for answer_path in answer_paths:
        original_path = Path(answer_path).resolve(strict=True)
        record, digest = _read_json(original_path)
        raw = original_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"witness answer changed while reading: {original_path}")
        assessor = record.get("assessor_id") if isinstance(record, dict) else None
        if not isinstance(assessor, str) or assessor not in packets or assessor in seen:
            raise ValueError("provide one original witness export from each distinct assessor")
        _validated_witness_region_export(record, packets[assessor])
        seen.add(assessor)
        parsed[assessor] = {
            "record": record, "sha256": digest, "bytes": raw,
            "source_path": str(original_path),
        }
    if seen != {"assessor_a", "assessor_b"}:
        raise ValueError("both witness assessor exports are required")

    implementation_bindings = {}
    repository_root = source["repository_root"]
    for relative in WITNESS_REGION_IMPLEMENTATION_FILES:
        path = repository_root / relative
        implementation_bindings[relative] = sha256_file(path)
    git_commit = _git_commit(repository_root)
    generated_at = datetime.now(timezone.utc).isoformat()
    collection = _witness_region_collection_record(
        source, parsed, implementation_bindings, git_commit, generated_at,
    )
    source_exports = {assessor: parsed[assessor]["sha256"] for assessor in parsed}

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        (staging / "exports").mkdir()
        for assessor in ("assessor_a", "assessor_b"):
            payload = parsed[assessor]["bytes"]
            export_path = staging / "exports" / f"{assessor}.json"
            export_path.write_bytes(payload)
            if sha256_file(export_path) != source_exports[assessor]:
                raise ValueError("witness copied export differs from its original source bytes")
        _atomic_write_json(collection, staging / "collection.json")
        for assessor in ("assessor_a", "assessor_b"):
            original_path = Path(parsed[assessor]["source_path"])
            if sha256_file(original_path) != source_exports[assessor]:
                raise ValueError(f"witness answer changed during collection: {original_path}")
        _assert_manifest_current(source["input_manifest"])
        _assert_manifest_current(source["preparation_manifest"])
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"witness collection output appeared during collection: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return collection


def load_witness_region_collection(folder):
    """Load a sealed region collection after replaying its source and export bindings."""
    from pferi.risk_preparation import _canonical_hash

    root = Path(folder)
    if root.is_symlink():
        raise ValueError("witness collection folder may not be a symbolic link")
    root = root.resolve(strict=True)
    collection, _ = _read_json(root / "collection.json")
    expected_fields = {
        "schema_version", "pipeline_version", "generated_at_utc", "git_commit", "config_sha256",
        "implementation_bindings", "implementation_fingerprint", "source_run", "source_preparation",
        "preparation_folder",
        "input_manifest", "input_manifest_sha256", "source_run_input_manifest_sha256",
        "preparation_input_manifest_sha256",
        "source_artifacts_sha256", "assessor_time_limit_seconds", "assessors", "records",
        "budget_disposition", "eligible_for_further_review", "assessor_identity_status",
        "independence_status", "anatomical_admissibility", "automatic_adjudication",
        "training_targets_created",
    }
    _object(collection, expected_fields, "witness region collection")
    if (collection["schema_version"] != WITNESS_REGION_COLLECTION_SCHEMA
            or collection["pipeline_version"] != "pferi.reference_witness.1"
            or collection["assessor_time_limit_seconds"] != WITNESS_REGION_LIMIT_SECONDS
            or collection["assessor_identity_status"] != "REPORTED_ROLE_LABELS_ONLY"
            or collection["independence_status"] != "NOT_ESTABLISHED"
            or collection["anatomical_admissibility"] != "UNREVIEWED"
            or collection["automatic_adjudication"] is not False
            or collection["training_targets_created"] is not False):
        raise ValueError("unsupported witness region collection state")
    if (not isinstance(collection["input_manifest"], dict)
            or collection["input_manifest_sha256"] != _canonical_hash(collection["input_manifest"])):
        raise ValueError("witness collection input manifest fingerprint does not match")
    implementation = collection["implementation_bindings"]
    if (not isinstance(implementation, dict)
            or set(implementation) != set(WITNESS_REGION_IMPLEMENTATION_FILES)
            or any(not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64
                   or any(char not in "0123456789abcdef" for char in digest)
                   for name, digest in implementation.items())
            or collection["implementation_fingerprint"] != _canonical_hash(implementation)):
        raise ValueError("witness collection implementation fingerprint does not match")
    source_run_binding = collection["source_run"]
    source_preparation_binding = collection["source_preparation"]
    _object(source_run_binding, {"path", "sha256"}, "witness source run binding")
    _object(source_preparation_binding, {"path", "sha256"}, "witness source preparation binding")
    if (not isinstance(source_run_binding["path"], str)
            or not isinstance(source_run_binding["sha256"], str)
            or not isinstance(source_preparation_binding["path"], str)
            or not isinstance(source_preparation_binding["sha256"], str)
            or not isinstance(collection["preparation_folder"], str)):
        raise ValueError("witness collection preparation folder must be a path")
    source = _verified_witness_region_source(collection["preparation_folder"])
    if (str(source["run_path"].resolve()) != source_run_binding["path"]
            or source["run_sha256"] != source_run_binding["sha256"]
            or str(source["preparation_path"].resolve()) != source_preparation_binding["path"]
            or source["preparation_sha256"] != source_preparation_binding["sha256"]
            or collection["source_artifacts_sha256"] != source["artifacts"]
            or collection["source_run_input_manifest_sha256"] != source["run"]["input_manifest_sha256"]
            or collection["preparation_input_manifest_sha256"]
            != source["preparation"]["input_manifest_sha256"]
            or collection["config_sha256"] != source["run"]["config_sha256"]):
        raise ValueError("witness collection source binding changed")

    if collection["preparation_folder"] != str(source["folder"].resolve()):
        raise ValueError("witness collection preparation folder binding changed")
    source["packets"] = _witness_region_packets(source)
    assessors = collection["assessors"]
    if not isinstance(assessors, dict) or set(assessors) != {"assessor_a", "assessor_b"}:
        raise ValueError("witness collection assessor records are incomplete")
    parsed = {}
    for assessor in ("assessor_a", "assessor_b"):
        binding = assessors[assessor]
        _object(binding, {
            "packet_id", "packet_path", "export_path", "source_export_path", "export_sha256",
            "setup_seconds", "session_wall_seconds", "total_assessor_seconds", "started_at_utc",
            "ended_at_utc", "remaining_budget_seconds", "eligible_for_further_review", "record_count",
        }, f"witness collection {assessor}")
        export_rel = source_path(binding["export_path"])
        if export_rel != f"exports/{assessor}.json":
            raise ValueError(f"witness {assessor} export path is invalid")
        export_path = root / export_rel
        record, digest = _read_json(export_path)
        if digest != binding["export_sha256"]:
            raise ValueError(f"witness copied export hash changed: {assessor}")
        raw = export_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"witness copied export changed while loading: {assessor}")
        _validated_witness_region_export(record, source["packets"][assessor])
        parsed[assessor] = {
            "record": record, "sha256": digest, "bytes": raw,
            "source_path": binding["source_export_path"],
        }
    expected = _witness_region_collection_record(
        source, parsed, implementation, collection["git_commit"], collection["generated_at_utc"],
    )
    if expected != collection:
        raise ValueError("witness collection records do not match its source exports")
    actual_files = {
        path.relative_to(root).as_posix() for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    if actual_files != {"collection.json", "exports/assessor_a.json", "exports/assessor_b.json"}:
        raise ValueError("witness collection contains missing, changed, or unlisted files")
    return collection


COMPONENT_REVIEW_ANSWER_SCHEMA = "pferi.component_review_answers.1"
COMPONENT_RESOLUTION_SCHEMA = "pferi.component_resolution.1"
COMPONENT_REFERENCE_SEAL_SCHEMA = "pferi.component_reference_seal.1"
COMPONENT_LOGIC_SCHEMA = "pferi.component_logic_review.1"
COMPONENT_LOGIC_METHOD_VERSION = "pferi.component_logic_review_method.1"


def _component_regions(value, where):
    _object(value, {"a", "b"}, where)
    result = {}
    for side in ("a", "b"):
        region = value[side]
        if region is None:
            result[side] = None
            continue
        if not isinstance(region, list) or len(region) != 4:
            raise ValueError(f"{where}.{side} must be null or four normalized coordinates")
        coordinates = [_finite_number(coordinate, f"{where}.{side}[{index}]")
                       for index, coordinate in enumerate(region)]
        x0, y0, x1, y1 = coordinates
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"{where}.{side} must be a valid normalized rectangle")
        result[side] = region
    return result


def _component_draft(value, where, *, allow_reuse):
    if value is None:
        return None
    _object(value, {"state", "basis", "reuse_confirmed"}, where)
    state = value["state"]
    if state is not None:
        _enum(state, COMPONENT_STATES, f"{where}.state")
    if not isinstance(value["basis"], str):
        raise ValueError(f"{where}.basis must be text")
    if type(value["reuse_confirmed"]) is not bool:
        raise ValueError(f"{where}.reuse_confirmed must be boolean")
    if not allow_reuse and value["reuse_confirmed"]:
        raise ValueError(f"{where} cannot reuse a prior observation in this phase")
    return value


def _component_complete(value):
    return value is not None and value["state"] in COMPONENT_STATES and bool(value["basis"].strip())


def _component_contradictions(components, where):
    for side in ("a", "b"):
        visibility = components[f"visibility_{side}"]
        detail = components[f"detail_{side}"]
        if (_component_complete(visibility) and visibility["state"] != "YES"
                and _component_complete(detail) and detail["state"] != "UNKNOWN"):
            raise ValueError(f"{where} gives non-UNKNOWN detail when visibility is not YES")
    side, extent = components["same_side"], components["common_extent"]
    if (_component_complete(side) and side["state"] == "NO"
            and _component_complete(extent) and extent["state"] != "NO"):
        raise ValueError(f"{where} contradicts structural opposite-side extent NO")
    if (_component_complete(side) and side["state"] != "NO"
            and _component_complete(extent) and extent["state"] != "UNKNOWN"
            and (side["state"] == "UNKNOWN" or any(
                _component_complete(components[f"visibility_{image}"])
                and components[f"visibility_{image}"]["state"] != "YES"
                for image in ("a", "b")))):
        raise ValueError(f"{where} gives non-UNKNOWN extent outside its applicable population")


def _validated_component_export(record, packet):
    from pferi.data.review_page import _component_review_packet

    packet = _component_review_packet(packet)
    _object(record, {"schema_version", "packet_id", "assessor_id", "phase",
                     "session_wall_seconds", "judgments"}, "component answers")
    if record["schema_version"] != COMPONENT_REVIEW_ANSWER_SCHEMA:
        raise ValueError("unsupported component answer schema")
    for key in ("packet_id", "assessor_id", "phase"):
        if record[key] != packet[key]:
            raise ValueError(f"component answer {key} does not match its assigned packet")
    seconds = _finite_number(record["session_wall_seconds"], "session_wall_seconds")
    if seconds < 0:
        raise ValueError("session_wall_seconds must be nonnegative")
    cases = {case["case_id"]: case for case in packet["cases"]}
    judgments = {}
    for index, value in enumerate(_list(record["judgments"], "component judgments")):
        where = f"component judgments[{index}]"
        _object(value, {"case_id", "prior_exposure", "recognition", "regions", "region_support",
                        "components", "technical_failure"}, where)
        case_id = _identifier(value["case_id"], f"{where}.case_id")
        if case_id not in cases or case_id in judgments:
            raise ValueError("unknown or duplicate component case_id")
        _enum(value["prior_exposure"], ("YES", "NO", "UNKNOWN"), f"{where}.prior_exposure")
        if value["recognition"] is not None:
            _enum(value["recognition"], ("YES", "NO", "UNKNOWN"), f"{where}.recognition")
        regions = _component_regions(value["regions"], f"{where}.regions")
        if packet["phase"] == "AUDIT" and regions != cases[case_id]["regions"]:
            raise ValueError("audit answer regions must equal the fixed packet proposals")
        region_support = value["region_support"]
        _object(region_support, {"a", "b"}, f"{where}.region_support")
        region_support = {
            side: _component_draft(
                region_support[side], f"{where}.region_support.{side}", allow_reuse=False,
            ) for side in ("a", "b")
        }
        if packet["phase"] == "PRIMARY" and any(
                region_support[side] is not None for side in ("a", "b")):
            raise ValueError("primary answers cannot record audit region support")
        components = value["components"]
        _object(components, set(COMPONENT_FIELDS), f"{where}.components")
        components = {
            field: _component_draft(
                components[field], f"{where}.components.{field}",
                allow_reuse=packet["phase"] == "AUDIT",
            ) for field in COMPONENT_FIELDS
        }
        _component_contradictions(components, where)
        failure = value["technical_failure"]
        if failure is not None:
            _object(failure, {"stage", "reason"}, f"{where}.technical_failure")
            _reason(failure["stage"], f"{where}.technical_failure.stage")
            _reason(failure["reason"], f"{where}.technical_failure.reason")
        judgments[case_id] = {
            **value, "regions": regions, "region_support": region_support,
            "components": components,
        }
    return judgments


def _component_answer_bindings(root, phase, answer_paths, phase_data):
    answer_paths = [Path(path).resolve() for path in answer_paths]
    if len(answer_paths) != 2 or len(set(answer_paths)) != 2:
        raise ValueError("component collection requires two distinct assessor exports")
    records, parsed, seen = {}, {}, set()
    for path in answer_paths:
        value, digest = _read_json(path)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"component answer changed while reading: {path}")
        assessor = value.get("assessor_id") if isinstance(value, dict) else None
        if assessor not in phase_data["packets"] or assessor in seen:
            raise ValueError("provide one assigned component export from each assessor")
        packet = phase_data["packets"][assessor]
        judgments = _validated_component_export(value, packet)
        seen.add(assessor)
        records[assessor] = {
            "source_path": str(path), "sha256": digest, "bytes": raw,
            "record": value, "judgments": judgments,
        }
        parsed[assessor] = judgments
    if seen != {"assessor_a", "assessor_b"}:
        raise ValueError("both assigned component assessor exports are required")
    return records, parsed


def _component_case_ledger(phase_data, parsed):
    cases = phase_data["preparation"]["cases"]
    return [
        {
            "case_id": case["case_id"],
            "stratum": case["stratum"],
            "assessors": {
                assessor: {
                    "status": "OBSERVED" if case["case_id"] in parsed[assessor] else "MISSING",
                    "prior_exposure": (parsed[assessor][case["case_id"]]["prior_exposure"]
                                       if case["case_id"] in parsed[assessor] else None),
                    "recognition": (parsed[assessor][case["case_id"]]["recognition"]
                                    if case["case_id"] in parsed[assessor] else None),
                    "technical_failure": (parsed[assessor][case["case_id"]]["technical_failure"]
                                          if case["case_id"] in parsed[assessor] else None),
                } for assessor in ("assessor_a", "assessor_b")
            },
        }
        for case in cases
    ]


def _component_reuse_links(root, records, parsed, phase_data):
    if phase_data["preparation"]["phase"] != "AUDIT":
        return []
    primary = _verified_component_collection(root, "primary")
    links = []
    for assessor in ("assessor_a", "assessor_b"):
        primary_judgments = primary["answers"][assessor]
        primary_binding = primary["collection"]["assessors"][assessor]
        for case_id, judgment in parsed[assessor].items():
            for field in COMPONENT_FIELDS:
                value = judgment["components"][field]
                if value is None or not value["reuse_confirmed"]:
                    continue
                prior = primary_judgments.get(case_id)
                source = prior["components"][field] if prior is not None else None
                if (not _component_complete(source) or not _component_complete(value)
                        or source["state"] != value["state"] or source["basis"] != value["basis"]):
                    raise ValueError("audit reuse must exactly confirm the assessor's own complete primary component")
                links.append({
                    "assessor_id": assessor, "case_id": case_id, "component": field,
                    "source_phase": "PRIMARY", "source_answer_sha256": primary_binding["sha256"],
                    "state": source["state"], "basis": source["basis"],
                    "counts_as_independent_observation": False,
                })
    return links


def _component_template(phase_data, phase, collection_sha256):
    return {
        "schema_version": COMPONENT_RESOLUTION_SCHEMA,
        "phase": phase.upper(), "collection_sha256": collection_sha256,
        "joint_wall_seconds": None,
        "resolutions": [
            {
                "case_id": case["case_id"], "regions": {"a": None, "b": None},
                "region_support": {"a": None, "b": None},
                "components": {field: None for field in COMPONENT_FIELDS},
            }
            for case in phase_data["preparation"]["cases"]
        ],
    }


def collect_component_answers(folder, phase, answer_paths):
    """Bind both original component exports and prepare a blank joint template."""
    from pferi.data.review_materials import _verified_component_phase

    if phase not in {"primary", "audit"}:
        raise ValueError("component phase must be primary or audit")
    root = Path(folder).resolve()
    phase_data = _verified_component_phase(root, phase)
    if phase == "audit":
        primary = _verified_component_collection(root, "primary")
        primary_seal = _verified_component_seal(root, "primary")
        preparation = phase_data["preparation"]
        if (preparation.get("primary_collection_sha256") != primary["collection_sha256"]
                or preparation.get("primary_seal_sha256") != primary_seal["seal_sha256"]
                or preparation.get("primary_preparation_sha256") != primary["preparation_sha256"]):
            raise ValueError("component audit no longer matches the sealed primary artifacts")
        if (primary["collection"].get("budget_disposition") != "WITHIN_LIMIT"
                or primary_seal["seal"].get("budget_disposition") != "WITHIN_LIMIT"):
            raise ValueError("primary budget exceeded; audit answers cannot be collected")
    collection_path = root / "private" / phase
    if collection_path.exists() or collection_path.is_symlink():
        raise FileExistsError(f"component {phase} collection already exists: {collection_path}")
    records, parsed = _component_answer_bindings(root, phase, answer_paths, phase_data)
    reuse_links = _component_reuse_links(root, records, parsed, phase_data)
    case_ledger = _component_case_ledger(phase_data, parsed)

    target_parent = root / "private"
    staging = Path(tempfile.mkdtemp(prefix=f".{phase}.", dir=target_parent))
    try:
        answer_bindings, timings, limits, exceeded = {}, {}, {}, {}
        for assessor in ("assessor_a", "assessor_b"):
            value = records[assessor]
            filename = f"answers_{assessor}.json"
            copied = staging / filename
            copied.write_bytes(value["bytes"])
            copied_record, copied_digest = _read_json(copied)
            if copied_digest != value["sha256"]:
                raise ValueError("copied component answer differs from its exact source bytes")
            _validated_component_export(copied_record, phase_data["packets"][assessor])
            seconds = copied_record["session_wall_seconds"]
            timings[assessor] = seconds
            limits[assessor] = phase_data["packets"][assessor]["time_limit_seconds"]
            exceeded[assessor] = seconds > limits[assessor]
            answer_bindings[assessor] = {
                "path": filename, "sha256": copied_digest,
                "source_path": value["source_path"],
                "packet_id": copied_record["packet_id"], "session_wall_seconds": seconds,
                "time_limit_seconds": limits[assessor],
            }
        budget_disposition = "BUDGET_EXCEEDED" if any(exceeded.values()) else "WITHIN_LIMIT"
        collection = {
            "schema_version": "pferi.component_review_collection.1",
            "phase": phase.upper(), "source_sha256": phase_data["source"]["source_sha256"],
            "preparation_sha256": phase_data["preparation_sha256"],
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "assessors": {
                assessor: {**answer_bindings[assessor], "over_budget": exceeded[assessor]}
                for assessor in ("assessor_a", "assessor_b")
            },
            "budget_limit_seconds": 1200, "assessor_time_limits_seconds": limits,
            "budget_disposition": budget_disposition,
            "case_ledger": case_ledger,
            "reuse_provenance": reuse_links,
            "automatic_resolution": False, "training_targets_created": False,
        }
        _atomic_write_json(collection, staging / "collection.json")
        collection_sha256 = sha256_file(staging / "collection.json")
        _atomic_write_json(
            _component_template(phase_data, phase, collection_sha256),
            staging / "resolution_template.json",
        )
        if collection_path.exists():
            raise FileExistsError(f"component {phase} collection appeared during collection: {collection_path}")
        os.replace(staging, collection_path)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "status": "COLLECTED", "phase": phase,
        "case_count": len(case_ledger), "budget_disposition": budget_disposition,
        "missing_by_assessor": {
            assessor: sum(case["assessors"][assessor]["status"] == "MISSING" for case in case_ledger)
            for assessor in ("assessor_a", "assessor_b")
        },
    }


def _verified_component_collection(folder, phase):
    from pferi.data.review_materials import _verified_component_phase

    root = Path(folder).resolve()
    phase_data = _verified_component_phase(root, phase)
    collection_path = root / "private" / phase / "collection.json"
    collection, collection_sha256 = _read_json(collection_path)
    if (collection.get("schema_version") != "pferi.component_review_collection.1"
            or collection.get("phase") != phase.upper()
            or collection.get("source_sha256") != phase_data["source"]["source_sha256"]
            or collection.get("preparation_sha256") != phase_data["preparation_sha256"]):
        raise ValueError(f"component {phase} collection binding changed")
    if collection.get("budget_limit_seconds") != 1200:
        raise ValueError(f"component {phase} assessor-session budget binding changed")
    answers = {}
    expected_over_budget = {}
    expected_limits = {}
    for assessor in ("assessor_a", "assessor_b"):
        binding = collection.get("assessors", {}).get(assessor)
        if not isinstance(binding, dict) or binding.get("packet_id") != phase_data["packets"][assessor]["packet_id"]:
            raise ValueError(f"component {phase} answer assignment changed for {assessor}")
        path = root / "private" / phase / source_path(binding["path"])
        record, digest = _read_json(path)
        if digest != binding.get("sha256"):
            raise ValueError(f"component {phase} raw answer binding changed for {assessor}")
        judgments = _validated_component_export(record, phase_data["packets"][assessor])
        if record["session_wall_seconds"] != binding.get("session_wall_seconds"):
            raise ValueError(f"component {phase} timing binding changed for {assessor}")
        expected_limit = phase_data["packets"][assessor]["time_limit_seconds"]
        expected_limits[assessor] = expected_limit
        if binding.get("time_limit_seconds") != expected_limit:
            raise ValueError(f"component {phase} time limit changed for {assessor}")
        expected_over_budget[assessor] = record["session_wall_seconds"] > expected_limit
        if binding.get("over_budget") is not expected_over_budget[assessor]:
            raise ValueError(f"component {phase} budget disposition changed for {assessor}")
        answers[assessor] = judgments
    expected_budget = "BUDGET_EXCEEDED" if any(expected_over_budget.values()) else "WITHIN_LIMIT"
    if (collection.get("budget_disposition") != expected_budget
            or collection.get("assessor_time_limits_seconds") != expected_limits):
        raise ValueError(f"component {phase} assessor-session budget disposition changed")
    expected_ledger = _component_case_ledger(phase_data, answers)
    if collection.get("case_ledger") != expected_ledger:
        raise ValueError(f"component {phase} missing-case ledger changed")
    if phase == "audit":
        expected_reuse = _component_reuse_links(root, {}, answers, phase_data)
        if collection.get("reuse_provenance") != expected_reuse:
            raise ValueError("component audit reuse provenance changed")
        primary_preparation = phase_data["preparation"]
        primary = _verified_component_collection(root, "primary")
        seal = _verified_component_seal(root, "primary")
        if (primary_preparation.get("primary_collection_sha256") != primary["collection_sha256"]
                or primary_preparation.get("primary_seal_sha256") != seal["seal_sha256"]):
            raise ValueError("component audit is not bound to the current primary collection and seal")
    return {"collection": collection, "collection_sha256": collection_sha256,
            "preparation_sha256": phase_data["preparation_sha256"],
            "answers": answers, "phase_data": phase_data}


def _component_resolution_record(value, where):
    if value is None:
        return None
    _object(value, {"state", "basis", "confirmed_by"}, where)
    _enum(value["state"], COMPONENT_STATES, f"{where}.state")
    _reason(value["basis"], f"{where}.basis")
    if value["confirmed_by"] != ["assessor_a", "assessor_b"]:
        raise ValueError(f"{where}.confirmed_by must name both assessors in order")
    return value


def _validate_component_resolution(record, phase, collection_data):
    collection = collection_data["collection"]
    phase_data = collection_data["phase_data"]
    _object(record, {"schema_version", "phase", "collection_sha256",
                     "joint_wall_seconds", "resolutions"}, "component resolution")
    if record["schema_version"] != COMPONENT_RESOLUTION_SCHEMA or record["phase"] != phase.upper():
        raise ValueError("unsupported component resolution schema or phase")
    if record["collection_sha256"] != collection_data["collection_sha256"]:
        raise ValueError("component resolution does not match the current collection")
    seconds = _finite_number(record["joint_wall_seconds"], "joint_wall_seconds")
    if seconds < 0:
        raise ValueError("joint_wall_seconds must be nonnegative")
    by_assessor = collection_data["answers"]
    packets = phase_data["packets"]
    case_ids = [case["case_id"] for case in phase_data["preparation"]["cases"]]
    resolutions = {}
    for index, item in enumerate(_list(record["resolutions"], "component resolutions")):
        where = f"component resolutions[{index}]"
        _object(item, {"case_id", "regions", "region_support", "components"}, where)
        case_id = _identifier(item["case_id"], f"{where}.case_id")
        if case_id not in case_ids or case_id in resolutions:
            raise ValueError("unknown or duplicate component resolution case_id")
        regions = _component_regions(item["regions"], f"{where}.regions")
        if phase == "audit":
            packet_case = next(case for case in packets["assessor_a"]["cases"] if case["case_id"] == case_id)
            if regions != packet_case["regions"]:
                raise ValueError("audit resolution regions must remain fixed to the proposed regions")
        region_support = item["region_support"]
        _object(region_support, {"a", "b"}, f"{where}.region_support")
        normalized_support = {}
        for side in ("a", "b"):
            observation = _component_resolution_record(region_support[side], f"{where}.region_support.{side}")
            if observation is not None:
                for assessor in ("assessor_a", "assessor_b"):
                    source = by_assessor[assessor].get(case_id)
                    source = source["region_support"][side] if source else None
                    if not _component_complete(source):
                        raise ValueError("region-support resolution needs both complete assessor observations")
            normalized_support[side] = observation
        components = item["components"]
        _object(components, set(COMPONENT_FIELDS), f"{where}.components")
        normalized_components = {}
        for field in COMPONENT_FIELDS:
            observation = _component_resolution_record(components[field], f"{where}.components.{field}")
            if observation is not None:
                for assessor in ("assessor_a", "assessor_b"):
                    source = by_assessor[assessor].get(case_id)
                    source = source["components"][field] if source else None
                    if not _component_complete(source):
                        raise ValueError("component resolution needs both complete assessor observations")
            normalized_components[field] = observation
        _component_contradictions(normalized_components, where)
        packet_case = next(case for case in packets["assessor_a"]["cases"] if case["case_id"] == case_id)
        if (packet_case["technical_failure"] is not None or any(
                by_assessor[assessor].get(case_id, {}).get("technical_failure") is not None
                for assessor in ("assessor_a", "assessor_b"))):
            if any(value is not None for value in (*normalized_components.values(), *normalized_support.values())):
                raise ValueError("technical-failure cases cannot supply resolved component references")
        for side in ("a", "b"):
            detail = normalized_components[f"detail_{side}"]
            if (detail is not None and detail["state"] in {"YES", "NO"}
                    and regions[side] is None):
                raise ValueError("resolved detail requires a bound joint inspection region")
        resolutions[case_id] = {
            "case_id": case_id, "regions": regions, "region_support": normalized_support,
            "components": normalized_components,
        }
    if set(resolutions) != set(case_ids):
        raise ValueError("component resolution must retain every assigned case")
    return {"record": record, "resolutions": resolutions, "joint_wall_seconds": seconds}


def _verified_component_seal(folder, phase):
    root = Path(folder).resolve()
    collection_data = _verified_component_collection(root, phase)
    phase_root = root / "private" / phase
    seal_path = phase_root / "seal.json"
    seal, seal_sha256 = _read_json(seal_path)
    if (seal.get("schema_version") != COMPONENT_REFERENCE_SEAL_SCHEMA
            or seal.get("phase") != phase.upper()
            or seal.get("collection_sha256") != collection_data["collection_sha256"]):
        raise ValueError(f"component {phase} seal binding changed")
    resolution_path = phase_root / "resolution.json"
    if sha256_file(resolution_path) != seal.get("resolution_sha256"):
        raise ValueError(f"component {phase} resolution binding changed")
    record, _ = _read_json(resolution_path)
    validated = _validate_component_resolution(record, phase, collection_data)
    if (validated["joint_wall_seconds"] != seal.get("joint_wall_seconds")
            or seal.get("joint_time_limit_seconds") != (180 if phase == "primary" else 120)
            or seal.get("source_sha256") != collection_data["phase_data"]["source"]["source_sha256"]
            or seal.get("preparation_sha256") != collection_data["phase_data"]["preparation_sha256"]
            or seal.get("budget_disposition") != ("BUDGET_EXCEEDED" if validated["joint_wall_seconds"] > (180 if phase == "primary" else 120) else "WITHIN_LIMIT")):
        raise ValueError(f"component {phase} joint timing disposition changed")
    return {"seal": seal, "seal_sha256": seal_sha256, "resolution": validated,
            "collection": collection_data}


def seal_component_references(folder, phase, resolution_path):
    """Seal one separately bound joint resolution without deriving support or labels."""
    from pferi.data.review_materials import _verified_component_phase

    if phase not in {"primary", "audit"}:
        raise ValueError("component phase must be primary or audit")
    root = Path(folder).resolve()
    phase_data = _verified_component_phase(root, phase)
    collection_data = _verified_component_collection(root, phase)
    if phase == "audit":
        primary_seal = _verified_component_seal(root, "primary")
        if (phase_data["preparation"].get("primary_seal_sha256") != primary_seal["seal_sha256"]
                or primary_seal["seal"].get("budget_disposition") != "WITHIN_LIMIT"):
            raise ValueError("audit seal requires the unchanged within-budget primary seal")
    seal_path = root / "private" / phase / "seal.json"
    if seal_path.exists() or seal_path.is_symlink():
        raise FileExistsError(f"component {phase} seal already exists: {seal_path}")
    resolution_source = Path(resolution_path).resolve()
    raw = resolution_source.read_bytes()
    record, _ = _read_json(resolution_source)
    validated = _validate_component_resolution(record, phase, collection_data)
    resolution_target = root / "private" / phase / "resolution.json"
    if resolution_target.exists():
        raise FileExistsError(f"component {phase} resolution is already sealed")
    try:
        with resolution_target.open("xb") as handle:
            handle.write(raw)
    except FileExistsError:
        raise FileExistsError(f"component {phase} resolution is already sealed") from None
    budget_limit = 180 if phase == "primary" else 120
    budget_disposition = "BUDGET_EXCEEDED" if validated["joint_wall_seconds"] > budget_limit else "WITHIN_LIMIT"
    seal = {
        "schema_version": COMPONENT_REFERENCE_SEAL_SCHEMA,
        "phase": phase.upper(), "collection_sha256": collection_data["collection_sha256"],
        "resolution_sha256": hashlib.sha256(raw).hexdigest(),
        "resolution_source_path": str(resolution_source),
        "source_sha256": phase_data["source"]["source_sha256"],
        "preparation_sha256": phase_data["preparation_sha256"],
        "joint_wall_seconds": validated["joint_wall_seconds"],
        "joint_time_limit_seconds": budget_limit,
        "budget_disposition": budget_disposition,
        "resolved_component_count": sum(
            value is not None for item in validated["resolutions"].values()
            for value in item["components"].values()
        ),
        "automatic_resolution": False, "training_targets_created": False,
    }
    try:
        _atomic_write_json(seal, seal_path)
    except Exception:
        resolution_target.unlink(missing_ok=True)
        raise
    return {"status": "SEALED" if budget_disposition == "WITHIN_LIMIT" else "SEALED_BUDGET_EXCEEDED",
            "phase": phase, "budget_disposition": budget_disposition,
            "seal_sha256": sha256_file(seal_path)}


def _component_phase_summary(phase, phase_data, collection_data=None, seal_data=None):
    cases = phase_data["preparation"]["cases"]
    rows = []
    for case in cases:
        row = {"case_id": case["case_id"], "stratum": case["stratum"],
               "source_case_id": case["source_case_id"], "producer_source": case["source"],
               "provider_reference_class": case["provider_reference_class"],
               "input_technical_failure": case["input_technical_failure"],
               "assessors": {}}
        for assessor in ("assessor_a", "assessor_b"):
            judgment = collection_data["answers"][assessor].get(case["case_id"]) if collection_data else None
            row["assessors"][assessor] = {
                "status": "NOT_COLLECTED" if collection_data is None else "MISSING" if judgment is None else "OBSERVED",
                "prior_exposure": judgment["prior_exposure"] if judgment else None,
                "recognition": judgment["recognition"] if judgment else None,
                "technical_failure": judgment["technical_failure"] if judgment else None,
                "regions": judgment["regions"] if judgment else None,
                "region_support": judgment["region_support"] if judgment else None,
                "components": judgment["components"] if judgment else None,
            }
        resolution = (seal_data["resolution"]["resolutions"].get(case["case_id"])
                      if seal_data else None)
        row["joint_resolution"] = resolution
        rows.append(row)
    observation_states = (*COMPONENT_STATES, "UNRESOLVED", "MISSING", "REUSED")
    raw_observations = {
        assessor: {field: Counter() for field in COMPONENT_FIELDS}
        for assessor in ("assessor_a", "assessor_b")
    }
    joint_observations = {field: Counter() for field in COMPONENT_FIELDS}
    conditional = {
        "detail_a": Counter(), "detail_b": Counter(), "common_extent": Counter(),
    }
    region_support = {side: Counter() for side in ("a", "b")}
    recognition = {
        assessor: Counter()
        for assessor in ("assessor_a", "assessor_b")
    }
    reuse_count = Counter()
    missing_judgments, unresolved_raw = Counter(), Counter()
    technical_by_assessor, input_technical_cases = Counter(), Counter()
    joint_missing, joint_unresolved = Counter(), Counter()
    for row in rows:
        if row["input_technical_failure"] is not None:
            input_technical_cases["cases"] += 1
        for assessor in ("assessor_a", "assessor_b"):
            observation = row["assessors"][assessor]
            if observation["status"] == "MISSING":
                missing_judgments[assessor] += 1
                recognition[assessor]["MISSING"] += 1
            elif observation["recognition"] is None:
                recognition[assessor]["MISSING"] += 1
            else:
                recognition[assessor][observation["recognition"]] += 1
            if observation["technical_failure"] is not None:
                technical_by_assessor[assessor] += 1
            if judgment := observation["components"]:
                for field in COMPONENT_FIELDS:
                    value = judgment[field]
                    if value is not None and value["reuse_confirmed"]:
                        reuse_count[field] += 1
                        raw_observations[assessor][field]["REUSED"] += 1
                        continue
                    if value is None:
                        raw_observations[assessor][field]["MISSING"] += 1
                    elif _component_complete(value):
                        raw_observations[assessor][field][value["state"]] += 1
                    else:
                        raw_observations[assessor][field]["UNRESOLVED"] += 1
                        unresolved_raw[assessor] += 1
            else:
                for field in COMPONENT_FIELDS:
                    raw_observations[assessor][field]["MISSING"] += 1
        resolution = row["joint_resolution"]
        if resolution is None:
            if seal_data is not None:
                for field in COMPONENT_FIELDS:
                    joint_missing[field] += 1
        else:
            for field in COMPONENT_FIELDS:
                value = resolution["components"][field]
                if _component_complete(value):
                    joint_observations[field][value["state"]] += 1
                elif value is None:
                    joint_missing[field] += 1
                else:
                    joint_unresolved[field] += 1
            for side in ("a", "b"):
                support = resolution["region_support"][side]
                support_state = (
                    support["state"] if _component_complete(support)
                    else "MISSING" if support is None else "UNRESOLVED"
                )
                region_support[side][support_state] += 1
            for side in ("a", "b"):
                visible = resolution["components"][f"visibility_{side}"]
                detail = resolution["components"][f"detail_{side}"]
                if _component_complete(visible) and visible["state"] == "NO":
                    conditional[f"detail_{side}"]["STRUCTURAL_VISIBILITY_NO"] += 1
                elif not _component_complete(visible) or visible["state"] != "YES":
                    conditional[f"detail_{side}"]["UNAVAILABLE"] += 1
                elif resolution["regions"][side] is None:
                    conditional[f"detail_{side}"]["REGION_UNLOCATED"] += 1
                elif phase == "audit" and (
                        not _component_complete(resolution["region_support"][side])
                        or resolution["region_support"][side]["state"] != "YES"):
                    conditional[f"detail_{side}"]["REGION_SUPPORT_UNAVAILABLE"] += 1
                else:
                    if _component_complete(detail):
                        conditional[f"detail_{side}"][detail["state"]] += 1
                    elif detail is None:
                        conditional[f"detail_{side}"]["MISSING"] += 1
                    else:
                        conditional[f"detail_{side}"]["UNRESOLVED"] += 1
            side = resolution["components"]["same_side"]
            extent = resolution["components"]["common_extent"]
            vis_a, vis_b = resolution["components"]["visibility_a"], resolution["components"]["visibility_b"]
            if _component_complete(side) and side["state"] == "NO":
                conditional["common_extent"]["STRUCTURAL_OPPOSITE_SIDE_NO"] += 1
            elif (_component_complete(side) and side["state"] == "YES"
                  and _component_complete(vis_a) and vis_a["state"] == "YES"
                  and _component_complete(vis_b) and vis_b["state"] == "YES"):
                if any(resolution["regions"][image] is None for image in ("a", "b")):
                    conditional["common_extent"]["REGION_UNLOCATED"] += 1
                elif phase == "audit" and any(
                        not _component_complete(resolution["region_support"][image])
                        or resolution["region_support"][image]["state"] != "YES"
                        for image in ("a", "b")):
                    conditional["common_extent"]["REGION_SUPPORT_UNAVAILABLE"] += 1
                elif _component_complete(extent):
                    conditional["common_extent"][extent["state"]] += 1
                elif extent is None:
                    conditional["common_extent"]["MISSING"] += 1
                else:
                    conditional["common_extent"]["UNRESOLVED"] += 1
            else:
                conditional["common_extent"]["UNAVAILABLE"] += 1
        if resolution is None and seal_data is not None:
            for side in ("a", "b"):
                region_support[side]["NOT_RESOLVED"] += 1
            for field in ("detail_a", "detail_b", "common_extent"):
                conditional[field]["NOT_RESOLVED"] += 1
        elif resolution is None:
            for side in ("a", "b"):
                region_support[side]["NOT_SEALED"] += 1
            for field in ("detail_a", "detail_b", "common_extent"):
                conditional[field]["NOT_SEALED"] += 1

    strata = {name: [row for row in rows if row["stratum"] == name] for name in ("STREAM", "CHALLENGE")}
    phase_collection = collection_data["collection"] if collection_data else None
    phase_seal = seal_data["seal"] if seal_data else None
    reuse_provenance = phase_collection["reuse_provenance"] if phase_collection else []
    joint_counts = {
        field: {
            state: joint_observations[field][state]
            for state in COMPONENT_STATES
        } for field in COMPONENT_FIELDS
    }
    for field in COMPONENT_FIELDS:
        joint_counts[field]["UNRESOLVED"] = joint_unresolved[field]
        joint_counts[field]["MISSING"] = joint_missing[field]
        if seal_data is None:
            joint_counts[field]["NOT_SEALED"] = len(rows)
    return {
        "phase": phase.upper(), "status": "NOT_COLLECTED" if collection_data is None else "COLLECTED",
        "assigned_case_count": len(rows),
        "strata": {name: {"assigned_case_count": len(items), "case_ids": [item["case_id"] for item in items]}
                   for name, items in strata.items()},
        "assessor_time_seconds": ({assessor: phase_collection["assessors"][assessor]["session_wall_seconds"]
                                   for assessor in ("assessor_a", "assessor_b")}
                                  if phase_collection else None),
        "assessor_time_limits_seconds": ({assessor: phase_data["packets"][assessor]["time_limit_seconds"]
                                          for assessor in ("assessor_a", "assessor_b")}
                                         if phase_collection else None),
        "joint_wall_seconds": phase_seal["joint_wall_seconds"] if phase_seal else None,
        "budget_disposition": {
            "assessor_sessions": phase_collection["budget_disposition"] if phase_collection else "NOT_COLLECTED",
            "joint_resolution": phase_seal["budget_disposition"] if phase_seal else "NOT_SEALED",
        },
        "recognition_counts": {
            assessor: {state: recognition[assessor][state] for state in (*COMPONENT_STATES, "MISSING")}
            for assessor in ("assessor_a", "assessor_b")
        },
        "recognition_is_not_inferred_from_prior_exposure": True,
        "recognition_qualifies_independent_support": False,
        "assessor_component_observation_counts": {
            assessor: {
                field: {state: raw_observations[assessor][field][state]
                        for state in observation_states}
                for field in COMPONENT_FIELDS
            } for assessor in ("assessor_a", "assessor_b")
        },
        "joint_resolution_counts": joint_counts,
        "conditional_eligibility_counts": {
            field: dict(counts) for field, counts in conditional.items()
        },
        "region_support_counts": {
            side: {state: region_support[side][state]
                   for state in (*COMPONENT_STATES, "UNRESOLVED", "MISSING", "NOT_RESOLVED", "NOT_SEALED")}
            for side in ("a", "b")
        },
        "missing_judgment_count_by_assessor": {
            assessor: missing_judgments[assessor] for assessor in ("assessor_a", "assessor_b")
        },
        "unresolved_raw_component_count_by_assessor": {
            assessor: unresolved_raw[assessor] for assessor in ("assessor_a", "assessor_b")
        },
        "unresolved_joint_component_count": sum(joint_unresolved.values()),
        "technical_failure_observation_count_by_assessor": {
            assessor: technical_by_assessor[assessor] for assessor in ("assessor_a", "assessor_b")
        },
        "input_technical_failure_case_count": input_technical_cases["cases"],
        "reuse_count_by_component": {field: reuse_count[field] for field in COMPONENT_FIELDS},
        "reuse_provenance": reuse_provenance,
        "reuse_adds_independent_observations": False,
        "cases": rows,
    }


def summarize_component_review(folder):
    """Generate a private descriptive report from the exact component artifacts."""
    from pferi.data.review_materials import _verified_component_phase, _verified_component_source

    root = Path(folder).resolve()
    source = _verified_component_source(root)
    phases = {}
    bindings = {"source_sha256": source["source_sha256"]}
    for phase in ("primary", "audit"):
        prep_path = root / "private" / f"{phase}_preparation.json"
        if not prep_path.is_file():
            if phase == "primary":
                raise FileNotFoundError("component primary preparation is missing")
            continue
        phase_data = _verified_component_phase(root, phase)
        collection_path = root / "private" / phase / "collection.json"
        collection_data = _verified_component_collection(root, phase) if collection_path.is_file() else None
        seal_path = root / "private" / phase / "seal.json"
        seal_data = _verified_component_seal(root, phase) if seal_path.is_file() else None
        phases[phase] = _component_phase_summary(phase, phase_data, collection_data, seal_data)
        bindings[f"{phase}_preparation_sha256"] = phase_data["preparation_sha256"]
        if collection_data:
            bindings[f"{phase}_collection_sha256"] = collection_data["collection_sha256"]
        if seal_data:
            bindings[f"{phase}_seal_sha256"] = seal_data["seal_sha256"]
    summary = {
        "schema_version": "pferi.component_review_summary.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_bindings": bindings,
        "producer": {
            "run_status": source["run"]["status"],
            "execution_mode": source["run"].get("execution_mode"),
            "quality_gate": source["report"].get("quality_gate"),
            "selection": source["source"]["selection"],
            "producer_labels_are_not_references": True,
        },
        "phases": phases,
        "recognition": "NOT_COLLECTED",
        "prior_exposure_is_not_recognition": True,
        "automatic_agreement_resolution": False,
        "automatic_label_reliability_claim": False,
        "scientific_acceptance_claim": False,
        "training_targets_created": False,
        "interpretation": (
            "Descriptive component-review accounting only. Missing, partial and technical outcomes are retained; "
            "explicit UNKNOWN is counted only when jointly resolved. No training target or scientific acceptance is generated."
        ),
    }
    _atomic_write_json(summary, root / "private/summary.json")
    return summary


def _component_logic_field(field, components):
    observation = components[field]
    if observation is None:
        return {
            "raw_observation": None, "effective_state": None, "status": "MISSING",
            "derivation": None, "conditional_support_disposition": "NOT_EVALUATED",
        }
    if not _component_complete(observation):
        return {
            "raw_observation": observation, "effective_state": None,
            "status": "INCOMPLETE_DRAFT", "derivation": None,
            "conditional_support_disposition": "NOT_EVALUATED",
        }

    state, rule, explanation = observation["state"], None, None
    if field in ("detail_a", "detail_b"):
        visibility = components[f"visibility_{field[-1]}"]
        if _component_complete(visibility) and visibility["state"] != "YES":
            state, rule = "UNKNOWN", "VISIBILITY_NOT_YES"
            explanation = "Complete detail is structurally UNKNOWN because complete visibility is not YES."
    elif field == "common_extent":
        same_side = components["same_side"]
        if _component_complete(same_side) and same_side["state"] == "NO":
            state, rule = "NO", "SAME_SIDE_NO"
            explanation = "Complete common extent is structurally NO because complete same-side is NO."
        elif _component_complete(same_side) and (
            same_side["state"] == "UNKNOWN"
            or same_side["state"] == "YES" and any(
                _component_complete(components[f"visibility_{side}"])
                and components[f"visibility_{side}"]["state"] != "YES"
                for side in ("a", "b")
            )
        ):
            state, rule = "UNKNOWN", "CONDITIONS_NOT_MET"
            explanation = "Complete common extent is structurally UNKNOWN outside its applicable population."

    structural_status = {
        "VISIBILITY_NOT_YES": "STRUCTURAL_NOT_APPLICABLE",
        "SAME_SIDE_NO": "STRUCTURAL_OPPOSITE_SIDE",
        "CONDITIONS_NOT_MET": "STRUCTURAL_NOT_APPLICABLE",
    }
    structural = rule is not None
    return {
        "raw_observation": observation, "effective_state": state,
        "status": structural_status[rule] if structural else "SOURCE_RECORDED",
        "derivation": {"rule": rule, "explanation": explanation} if structural else None,
        "conditional_support_disposition": "EXCLUDED_STRUCTURAL" if structural else "NOT_EVALUATED",
    }


def _validated_owner_component_supplement(record, phase_data, export_bindings):
    _object(record, {
        "schema_version", "source_type", "source_description", "assessor_id", "packet_id",
        "source_export_sha256", "case_id", "components", "independent_first_pass",
        "joint_resolution", "anatomically_verified",
    }, "component owner supplement")
    if record["schema_version"] != "pferi.component_review_owner_supplement.1":
        raise ValueError("unsupported component owner supplement schema")
    if record["source_type"] != "OWNER_RELAYED_POST_EXPORT":
        raise ValueError("unsupported component owner supplement source type")
    _reason(record["source_description"], "component owner supplement source_description")
    assessor = record["assessor_id"]
    if assessor not in ("assessor_a", "assessor_b"):
        raise ValueError("component owner supplement assessor is not assigned")
    packet = phase_data["packets"][assessor]
    if record["packet_id"] != packet["packet_id"]:
        raise ValueError("component owner supplement packet does not match its assigned packet")
    if record["case_id"] not in {case["case_id"] for case in packet["cases"]}:
        raise ValueError("component owner supplement case is not assigned to its packet")
    if record["source_export_sha256"] != export_bindings[assessor]["sha256"]:
        raise ValueError("component owner supplement is not bound to its original source export")
    if any(record[key] is not False for key in (
        "independent_first_pass", "joint_resolution", "anatomically_verified",
    )):
        raise ValueError("component owner supplement provenance flags must remain false")
    components = record["components"]
    if not isinstance(components, dict) or not components or set(components) - set(COMPONENT_FIELDS):
        raise ValueError("component owner supplement components are invalid")
    for field, value in components.items():
        _object(value, {"state", "basis"}, f"component owner supplement.{field}")
        _enum(value["state"], COMPONENT_STATES, f"component owner supplement.{field}.state")
        _reason(value["basis"], f"component owner supplement.{field}.basis")
    return record


def review_component_logic(folder):
    """Report only mechanical component implications from preserved first exports."""
    from pferi.data.review_materials import _verified_component_phase
    from pferi.data.review_page import _component_resume_answers

    root = Path(folder).resolve()
    phase_data = _verified_component_phase(root, "primary")
    continuation_root = root / "continuation"
    receipt_path = continuation_root / "private" / "preparation.json"
    receipt, receipt_sha256 = _read_json(receipt_path)
    _object(receipt, {
        "schema_version", "generated_at_utc", "primary_preparation_sha256", "timing_mode",
        "independent_first_pass", "annotation_cost_measured", "training_targets_created", "assessors",
    }, "component continuation preparation")
    if receipt["schema_version"] != "pferi.component_review_continuation_preparation.1":
        raise ValueError("unsupported component continuation preparation")
    if receipt["primary_preparation_sha256"] != phase_data["preparation_sha256"]:
        raise ValueError("component continuation does not bind the current primary preparation")
    if (receipt["timing_mode"] != "UNTIMED" or receipt["independent_first_pass"] is not False
            or receipt["annotation_cost_measured"] is not False
            or receipt["training_targets_created"] is not False):
        raise ValueError("component continuation provenance is invalid")
    assessor_receipts = _object(receipt["assessors"], {"assessor_a", "assessor_b"}, "continuation assessors")
    judgments_by_assessor, export_bindings = {}, {}
    for assessor in ("assessor_a", "assessor_b"):
        binding = _object(assessor_receipts[assessor], {
            "source_path", "source_export_path", "source_export_sha256", "page_path",
            "page_sha256", "archive_path", "archive_sha256",
        }, f"continuation {assessor} binding")
        relative_path = f"private/answers_{assessor}.json"
        if binding["source_export_path"] != relative_path:
            raise ValueError(f"component continuation source path changed for {assessor}")
        export_path = continuation_root / relative_path
        record, digest = _read_json(export_path)
        if digest != binding["source_export_sha256"]:
            raise ValueError(f"component continuation source export binding changed for {assessor}")
        judgments_by_assessor[assessor] = _component_resume_answers(
            record, phase_data["packets"][assessor],
        )["judgments"]
        export_bindings[assessor] = {
            "path": f"continuation/{relative_path}", "sha256": digest,
        }

    supplement_path = root / "private" / "supplement.json"
    supplement = None
    supplement_binding = None
    if supplement_path.exists() or supplement_path.is_symlink():
        supplement, supplement_sha256 = _read_json(supplement_path)
        supplement = _validated_owner_component_supplement(supplement, phase_data, export_bindings)
        supplement_binding = {"path": "private/supplement.json", "sha256": supplement_sha256}

    statuses = ("MISSING", "INCOMPLETE_DRAFT", "SOURCE_RECORDED",
                "STRUCTURAL_NOT_APPLICABLE", "STRUCTURAL_OPPOSITE_SIDE")
    status_counts = {
        assessor: {field: Counter() for field in COMPONENT_FIELDS}
        for assessor in ("assessor_a", "assessor_b")
    }
    state_counts = {
        assessor: {field: Counter() for field in COMPONENT_FIELDS}
        for assessor in ("assessor_a", "assessor_b")
    }
    observed_counts = Counter()
    missing_region_counts = {
        assessor: {side: 0 for side in ("a", "b")}
        for assessor in ("assessor_a", "assessor_b")
    }
    changed_fields, cases = [], []
    for case in phase_data["preparation"]["cases"]:
        case_id = case["case_id"]
        case_record = {"case_id": case_id, "assessors": {}}
        for assessor in ("assessor_a", "assessor_b"):
            judgment = judgments_by_assessor[assessor].get(case_id)
            components = judgment["components"] if judgment is not None else {
                field: None for field in COMPONENT_FIELDS
            }
            missing_regions = {
                side: judgment is None or judgment["regions"][side] is None
                for side in ("a", "b")
            }
            if judgment is not None:
                observed_counts[assessor] += 1
            for side in ("a", "b"):
                missing_region_counts[assessor][side] += missing_regions[side]
            component_records = {}
            for field in COMPONENT_FIELDS:
                result = _component_logic_field(field, components)
                component_records[field] = result
                status_counts[assessor][field][result["status"]] += 1
                if result["effective_state"] is not None:
                    state_counts[assessor][field][result["effective_state"]] += 1
                raw = result["raw_observation"]
                if raw is not None and _component_complete(raw) and result["effective_state"] != raw["state"]:
                    changed_fields.append({
                        "assessor_id": assessor, "case_id": case_id, "component": field,
                        "raw_state": raw["state"], "effective_state": result["effective_state"],
                    })
            case_record["assessors"][assessor] = {
                "judgment_status": "OBSERVED" if judgment is not None else "MISSING",
                "missing_region_flags": missing_regions,
                "components": component_records,
            }
        cases.append(case_record)

    logic = {
        "schema_version": COMPONENT_LOGIC_SCHEMA,
        "method_version": COMPONENT_LOGIC_METHOD_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_bindings": {
            "primary_preparation": {
                "path": "private/primary_preparation.json",
                "sha256": phase_data["preparation_sha256"],
            },
            "continuation_preparation": {
                "path": "continuation/private/preparation.json", "sha256": receipt_sha256,
            },
            "first_exports": export_bindings,
            "owner_relayed_supplement": supplement_binding,
        },
        "owner_relayed_supplement": None if supplement is None else {
            "record": supplement,
            "included_in_primary_logic": False,
            "included_in_conditional_support": False,
        },
        "counts": {
            "assigned_case_count": len(cases),
            "observed_case_count_by_assessor": {
                assessor: observed_counts[assessor] for assessor in ("assessor_a", "assessor_b")
            },
            "missing_region_count_by_assessor": missing_region_counts,
            "component_status_counts_by_assessor": {
                assessor: {
                    field: {status: status_counts[assessor][field][status] for status in statuses}
                    for field in COMPONENT_FIELDS
                } for assessor in ("assessor_a", "assessor_b")
            },
            "effective_state_counts_by_assessor": {
                assessor: {
                    field: {state: state_counts[assessor][field][state] for state in COMPONENT_STATES}
                    for field in COMPONENT_FIELDS
                } for assessor in ("assessor_a", "assessor_b")
            },
            "changed_field_count": len(changed_fields),
        },
        "changed_fields": changed_fields,
        "structural_results_conditioned_on_original_source_state": True,
        "anatomical_certification": False,
        "joint_resolution_created": False,
        "training_targets_created": False,
        "interpretation": (
            "Structural consequences are conditioned on the original source state. "
            "Unforced states remain source-recorded; no anatomy is certified and no joint resolution is made."
        ),
        "cases": cases,
    }
    _atomic_write_json(logic, root / "private/logic.json")
    return logic


CORRESPONDENCE_PROFILE_PIPELINE_VERSION = "pferi.correspondence_profile.1"
CORRESPONDENCE_PROFILE_RUN_SCHEMA = "pferi.correspondence_profile_run.1"
CORRESPONDENCE_PROFILE_REPORT_SCHEMA = "pferi.correspondence_profile_report.1"
_PROFILE_PAIR_ID = "fit_snpa_0016_0021"
_PROFILE_LIMIT_SECONDS = 60.0
_PROFILE_RSS_LIMIT_BYTES = 4 * 1024**3
_PROFILE_OUTPUT_LIMIT_BYTES = 8 * 1024**3
_PROFILE_MAX_NORMALIZED_WIDTH = 1e-7
_PROFILE_CONFIG = {
    "pair_id": _PROFILE_PAIR_ID,
    "method_version": "pferi.dinov2_block_query_inputs.1",
    "grid_shape": [8, 8],
    "pooling": "mean_disjoint_4x4_raw_tokens_then_l2_float64",
    "solver": "scipy.optimize.linprog(method=highs)",
    "rejection_cost": 1.0,
    "query_call_limit": 17,
    "lp_solve_upper_bound": 68,
    "regional_threshold": 0.125,
    "regional_normalizer": 0.25,
    "global_threshold": 0.5,
    "global_normalizer": 1.0,
    "max_normalized_width": _PROFILE_MAX_NORMALIZED_WIDTH,
    "cooperative_seconds": _PROFILE_LIMIT_SECONDS,
    "rss_limit_bytes": _PROFILE_RSS_LIMIT_BYTES,
    "output_limit_bytes": _PROFILE_OUTPUT_LIMIT_BYTES,
}
_PROFILE_ARTIFACTS = {"inputs.npz", "certificates.json.gz"}
_PROFILE_ALLOWED_FILES = {"run.json", "report.json", *_PROFILE_ARTIFACTS}
_PROFILE_INPUT_ARRAYS = {
    "costs", "row_capacity", "col_capacity", "descriptors",
    "grid_bounds_normalized", "native_bounds_crop", "native_bounds_source",
}


def _profile_hash(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _profile_implementation_bindings(root):
    from pferi import risk_preparation, spatial_interface

    files = set(risk_preparation.IMPLEMENTATION_FILES) | set(spatial_interface.IMPLEMENTATION_FILES)
    files.update({
        "src/pferi/data/review_answers.py", "src/pferi/data/feature_cache.py",
        "src/pferi/correspondence.py", "scripts/inspect_resources.py",
    })
    bindings = {}
    for relative in sorted(files):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"profile implementation file is missing: {relative}")
        bindings[relative] = sha256_file(path)
    return bindings


def _profile_check_deadline(deadline, stage):
    import time

    if time.monotonic() >= deadline:
        raise TimeoutError(f"correspondence profile exceeded its cooperative {stage} deadline")


def _profile_file_binding(label, path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"profile input is not a file: {label}")
    return {"path": str(path), "sha256": sha256_file(path)}


def _profile_source_context(spatial_run, targets_folder, deadline):
    import numpy as np

    from pferi import risk_preparation, spatial_interface

    spatial_folder, target_folder = Path(spatial_run).absolute(), Path(targets_folder).absolute()
    if spatial_folder.is_symlink() or target_folder.is_symlink():
        raise ValueError("profile input folders may not be symbolic links")
    _profile_check_deadline(deadline, "source validation")
    spatial_report = spatial_interface.spatial_interface_report(spatial_folder)
    if spatial_report.get("stage") != "extract" or spatial_report.get("status") != "COMPLETED":
        raise ValueError("profile requires a completed saved spatial extraction")
    spatial_run_data, spatial_plan = spatial_interface._load_run(spatial_folder)
    if spatial_run_data.get("stage") != "extract" or spatial_run_data.get("status") != "COMPLETED":
        raise ValueError("profile requires a completed saved spatial extraction")
    producer_kind = spatial_run_data.get("producer_kind")
    if producer_kind not in {"PINNED_DINOV2_USER_LOCAL", "SYNTHETIC_TEST"}:
        raise ValueError("spatial extraction producer is not an admitted saved-feature source")
    if spatial_report.get("producer_kind") != producer_kind:
        raise ValueError("spatial report producer differs from its saved run")

    _profile_check_deadline(deadline, "target validation")
    if not target_folder.exists() or not target_folder.is_dir():
        raise ValueError("profile targets folder must be an existing directory")
    target_run = risk_preparation._load_run(target_folder, "targets", completed=True)
    risk_preparation._assert_manifest_current(target_run["input_manifest"])
    targets = risk_preparation._read_json(target_folder / "targets.json")
    if targets.get("schema_version") != "pferi.risk_targets.1":
        raise ValueError("profile targets schema mismatch")
    if targets.get("training_run_admitted") is not False:
        raise ValueError("risk targets may not admit a training run")

    source = spatial_plan.get("source")
    if not isinstance(source, dict):
        raise ValueError("spatial plan has no native score source binding")
    source_score_folder = Path(source.get("score_folder", "")).resolve(strict=True)
    target_score_binding = target_run["input_manifest"].get("score_run")
    if (not isinstance(target_score_binding, dict)
            or not isinstance(target_score_binding.get("path"), str)
            or not isinstance(target_score_binding.get("sha256"), str)):
        raise ValueError("completed targets lack a native score run binding")
    target_score_run_path = Path(target_score_binding["path"]).resolve(strict=True)
    if target_score_run_path != (source_score_folder / "run.json").resolve(strict=True):
        raise ValueError("targets and spatial cache do not share the same native score run")
    score_run = risk_preparation._load_run(source_score_folder, "extract", completed=True)
    risk_preparation._assert_implementation(score_run, risk_preparation._root())
    score_plan_path = source_score_folder / "plan.json"
    score_plan = risk_preparation._read_json(score_plan_path)
    score_run_hash = sha256_file(source_score_folder / "run.json")
    score_plan_hash = sha256_file(score_plan_path)
    if (target_score_binding["sha256"] != score_run_hash
            or targets.get("source_score_run_sha256") != score_run_hash
            or target_run.get("source_score_run_sha256") != score_run_hash
            or targets.get("source_plan_sha256") != score_plan_hash
            or source.get("source_run_sha256") != score_run_hash
            or source.get("source_plan_sha256") != score_plan_hash):
        raise ValueError("targets and spatial cache do not bind the same completed native score plan")

    plan_pairs, target_pairs = score_plan.get("pairs"), targets.get("pairs")
    if not isinstance(plan_pairs, list) or not isinstance(target_pairs, list):
        raise ValueError("profile targets lack native score pair rows")
    pair_rows = [row for row in plan_pairs if isinstance(row, dict)
                 and row.get("pair_id") == _PROFILE_PAIR_ID]
    target_rows = [row for row in target_pairs if isinstance(row, dict)
                   and row.get("pair_id") == _PROFILE_PAIR_ID]
    if len(pair_rows) != 1 or len(target_rows) != 1:
        raise ValueError(f"the fixed profile pair {_PROFILE_PAIR_ID!r} must occur exactly once")
    pair, target_pair = pair_rows[0], target_rows[0]
    if (pair.get("role") != "FIT" or target_pair.get("role") != "FIT"
            or any(pair.get(key) != target_pair.get(key) for key in ("pair_id", "image_a", "image_b", "role"))):
        raise ValueError("fixed profile pair is not bound to the same FIT endpoints in targets")
    endpoints = [pair.get("image_a"), pair.get("image_b")]
    source_images = score_plan.get("images")
    if not isinstance(source_images, dict) or len(set(endpoints)) != 2:
        raise ValueError("fixed profile pair has malformed endpoints")
    for image_id in endpoints:
        image = source_images.get(image_id)
        if (not isinstance(image, dict) or image.get("role") != "FIT"
                or image.get("source") != "snpa"):
            raise ValueError(f"fixed profile endpoint is not an snpa FIT image: {image_id}")

    spatial_images = spatial_plan.get("images")
    if not isinstance(spatial_images, list):
        raise ValueError("spatial plan image list is invalid")
    image_by_id = {row.get("image_id"): row for row in spatial_images if isinstance(row, dict)}
    if any(image_id not in image_by_id for image_id in endpoints):
        raise ValueError("both fixed FIT pair endpoints must exist in the saved spatial token cache")
    image_ids, raw_features = spatial_interface._token_arrays(
        spatial_folder / spatial_interface.TOKEN_ARTIFACT, spatial_plan,
    )
    if image_ids != [row["image_id"] for row in spatial_images]:
        raise ValueError("saved raw token order differs from its spatial plan")
    feature_index = {image_id: index for index, image_id in enumerate(image_ids)}
    raw_pair = np.stack([raw_features[feature_index[image_id]] for image_id in endpoints])
    if raw_pair.shape != (2, 1024, 384) or raw_pair.dtype != np.dtype("float32"):
        raise ValueError("fixed FIT pair raw tokens must be 2x1024x384 float32")
    if not np.isfinite(raw_pair).all():
        raise ValueError("fixed FIT pair raw tokens must be finite")

    root = risk_preparation._root()
    input_manifest = {}
    for prefix, manifest in (("spatial_source", spatial_plan["input_manifest"]),
                             ("targets_source", target_run["input_manifest"])):
        for name, binding in manifest.items():
            input_manifest[f"{prefix}:{name}"] = dict(binding)
    direct_inputs = {
        "spatial_run": spatial_folder / "run.json",
        "spatial_plan": spatial_folder / "plan.json",
        "spatial_report": spatial_folder / "report.json",
        "spatial_tokens": spatial_folder / spatial_interface.TOKEN_ARTIFACT,
        "targets_run": target_folder / "run.json",
        "targets_report": target_folder / "report.json",
        "targets_json": target_folder / "targets.json",
        "native_score_plan": score_plan_path,
        "native_score_run": source_score_folder / "run.json",
        "native_score_report": source_score_folder / "report.json",
    }
    for name, path in direct_inputs.items():
        input_manifest[name] = _profile_file_binding(name, path)
    if (input_manifest["spatial_tokens"]["sha256"]
            != spatial_run_data["artifacts_sha256"][spatial_interface.TOKEN_ARTIFACT]
            or input_manifest["targets_json"]["sha256"]
            != target_run["artifacts_sha256"]["targets.json"]):
        raise ValueError("profile source artifacts changed during validation")
    for name, digest in score_run["artifacts_sha256"].items():
        binding = _profile_file_binding(name, source_score_folder / name)
        if binding["sha256"] != digest:
            raise ValueError(f"native score artifact binding changed: {name}")
        input_manifest[f"native_score_artifact:{name}"] = binding

    source = spatial_plan["source"]
    protected = [
        spatial_folder, target_folder, source_score_folder, root / "local_data/history",
        Path(source["image_root"]), Path(spatial_plan["model_spec"]["cache_dir"]),
        Path(score_plan["image_root"]),
    ]
    if score_plan.get("model_cache"):
        protected.append(Path(score_plan["model_cache"]))
    return {
        "spatial_folder": spatial_folder, "target_folder": target_folder,
        "score_folder": source_score_folder, "spatial_run": spatial_run_data,
        "spatial_plan": spatial_plan, "spatial_report": spatial_report,
        "target_run": target_run, "targets": targets, "score_run": score_run,
        "score_plan": score_plan, "pair": pair, "endpoints": endpoints,
        "spatial_images": image_by_id, "raw_pair": raw_pair,
        "input_manifest": input_manifest,
        "config": {
            **_PROFILE_CONFIG,
            "spatial_config_sha256": spatial_plan["config_sha256"],
            "target_config_sha256": target_run.get("config_sha256"),
            "source_score_producer_kind": score_run.get("producer_kind"),
            "spatial_feature_producer_kind": spatial_run_data.get("producer_kind"),
        },
        "protected_paths": protected,
    }


def _profile_native_bounds(context, normalized_bounds):
    import numpy as np

    normalized_bounds = np.asarray(normalized_bounds, dtype=np.float64)
    expected_normalized = np.asarray([
        [column / 8, row / 8, (column + 1) / 8, (row + 1) / 8]
        for row in range(8) for column in range(8)
    ], dtype=np.float64)
    if normalized_bounds.shape != (64, 4) or not np.array_equal(normalized_bounds, expected_normalized):
        raise ValueError("profile grid coordinates differ from the fixed normalized 8x8 processor grid")
    crop_bounds, source_bounds = [], []
    for image_id in context["endpoints"]:
        image = context["spatial_images"][image_id]
        binding = image.get("input_binding")
        if not isinstance(binding, dict):
            raise ValueError(f"spatial plan has no processor binding for {image_id}")
        width, height = image.get("crop_size", [None, None])
        bbox = image.get("source_bbox_xyxy_exclusive")
        tokens = np.asarray(binding.get("token_bounds_xyxy_exclusive"), dtype=np.float64)
        source_tokens = np.asarray(image.get("token_bounds_source_xyxy_exclusive"), dtype=np.float64)
        if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
                or not isinstance(bbox, list) or len(bbox) != 4
                or tokens.shape != (1024, 4) or source_tokens.shape != (1024, 4)
                or not np.isfinite(tokens).all() or not np.isfinite(source_tokens).all()):
            raise ValueError(f"spatial plan native token coordinates are invalid for {image_id}")
        token_grid = tokens.reshape(32, 32, 4)
        source_token_grid = source_tokens.reshape(32, 32, 4)
        coarse = np.asarray([
            [token_grid[row * 4, column * 4, 0], token_grid[row * 4, column * 4, 1],
             token_grid[row * 4 + 3, column * 4 + 3, 2], token_grid[row * 4 + 3, column * 4 + 3, 3]]
            for row in range(8) for column in range(8)
        ], dtype=np.float64)
        source_coarse = np.asarray([
            [source_token_grid[row * 4, column * 4, 0], source_token_grid[row * 4, column * 4, 1],
             source_token_grid[row * 4 + 3, column * 4 + 3, 2], source_token_grid[row * 4 + 3, column * 4 + 3, 3]]
            for row in range(8) for column in range(8)
        ], dtype=np.float64)
        scale = np.asarray([width, height, width, height], dtype=np.float64)
        expected_crop = normalized_bounds * scale
        bbox_offset = np.asarray([bbox[0], bbox[1], bbox[0], bbox[1]], dtype=np.float64)
        expected_source = expected_crop + bbox_offset
        if not np.array_equal(coarse, expected_crop) or not np.array_equal(source_coarse, expected_source):
            raise ValueError(f"native coarse coordinates do not match the bound crop and source box: {image_id}")
        crop_bounds.append(expected_crop)
        source_bounds.append(expected_source)
    return np.stack(crop_bounds), np.stack(source_bounds)


def _profile_output_bytes(folder):
    return sum(path.stat().st_size for path in folder.iterdir() if path.is_file())


def _profile_resource_state(folder, additional_bytes=0, *, enforce=True):
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(peak if sys.platform == "darwin" else peak * 1024)
    output_bytes = _profile_output_bytes(folder) + additional_bytes
    if enforce and peak_bytes > _PROFILE_RSS_LIMIT_BYTES:
        raise MemoryError(f"profile peak RSS exceeded {_PROFILE_RSS_LIMIT_BYTES} bytes")
    if enforce and output_bytes > _PROFILE_OUTPUT_LIMIT_BYTES:
        raise MemoryError(f"profile output exceeded {_PROFILE_OUTPUT_LIMIT_BYTES} bytes")
    return {
        "peak_rss_bytes": peak_bytes, "output_bytes": output_bytes,
        "output_bytes_scope": "DIRECTORY_SNAPSHOT_AT_CHECK_BEFORE_FINAL_STATUS_METADATA_AND_PARENT_RECEIPT",
    }


def _profile_atomic_bytes(folder, name, payload):
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=folder)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, folder / name)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _profile_write_json(run, folder, *, enforce_resources=True):
    payload = json.dumps(run, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    _profile_resource_state(folder, len(payload), enforce=enforce_resources)
    _profile_atomic_bytes(folder, "run.json", payload)


def _profile_file_names(folder):
    return {
        path.name for path in folder.iterdir()
        if path.name not in _PROFILE_ALLOWED_FILES and not (
            path.name.startswith((".run.json.", ".report.json.", ".inputs.npz.", ".certificates.json.gz."))
            and path.name.endswith(".tmp")
        )
    }


def _profile_load_run(folder):
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError("profile output folder may not be a symbolic link")
    folder = folder.resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("profile output must be a directory")
    if _profile_file_names(folder):
        raise ValueError("profile output contains unrecognized files")
    run, _ = _read_json(folder / "run.json")
    if (not isinstance(run, dict)
            or run.get("schema_version") != CORRESPONDENCE_PROFILE_RUN_SCHEMA
            or run.get("pipeline_version") != CORRESPONDENCE_PROFILE_PIPELINE_VERSION
            or run.get("stage") != "profile"
            or run.get("status") not in {"RUNNING", "COMPLETED", "FAILED", "INCOMPLETE"}):
        raise ValueError("profile run schema, pipeline, stage, or status is invalid")
    artifacts = run.get("artifacts_sha256")
    if not isinstance(artifacts, dict) or set(artifacts) - _PROFILE_ARTIFACTS:
        raise ValueError("profile run artifact bindings are invalid")
    if run["status"] == "COMPLETED" and set(artifacts) != _PROFILE_ARTIFACTS:
        raise ValueError("completed profile artifacts are incomplete")
    for name, digest in artifacts.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"profile artifact changed: {name}")
    worker = run.get("worker")
    if worker is not None and (
        not isinstance(worker, dict) or set(worker) != {"wall_seconds", "returncode", "deadline_seconds"}
        or isinstance(worker.get("wall_seconds"), bool)
        or not isinstance(worker.get("wall_seconds"), (int, float))
        or not isinstance(worker.get("returncode"), int) or isinstance(worker.get("returncode"), bool)
        or worker.get("deadline_seconds") != _PROFILE_LIMIT_SECONDS
    ):
        raise ValueError("profile worker receipt is invalid")
    if worker is not None:
        import math
        if not math.isfinite(worker["wall_seconds"]) or worker["wall_seconds"] < 0:
            raise ValueError("profile worker receipt time is invalid")
        if run["status"] == "COMPLETED" and worker["returncode"] != 0:
            raise ValueError("completed profile has an unsuccessful worker receipt")
    return folder, run


def _profile_load_arrays(folder, expected=None):
    import numpy as np

    with np.load(folder / "inputs.npz", allow_pickle=False) as saved:
        if set(saved.files) != _PROFILE_INPUT_ARRAYS:
            raise ValueError("profile input array schema mismatch")
        arrays = {name: saved[name] for name in saved.files}
    expected_shapes = {
        "costs": (64, 64), "row_capacity": (64,), "col_capacity": (64,),
        "descriptors": (2, 64, 384), "grid_bounds_normalized": (64, 4),
        "native_bounds_crop": (2, 64, 4), "native_bounds_source": (2, 64, 4),
    }
    if any(arrays[name].shape != shape for name, shape in expected_shapes.items()):
        raise ValueError("profile input arrays have invalid shapes")
    if any(arrays[name].dtype != np.dtype("float64") for name in arrays):
        raise ValueError("profile input arrays must be float64")
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("profile input arrays must be finite")
    if expected is not None:
        for name in _PROFILE_INPUT_ARRAYS:
            if not np.array_equal(arrays[name], expected[name]):
                raise ValueError(f"profile input array differs from its bound source: {name}")
    return arrays


def _profile_load_certificates(folder):
    import gzip

    try:
        payload = gzip.decompress((folder / "certificates.json.gz").read_bytes())
        value = json.loads(payload)
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("profile certificate artifact is not valid lossless gzip JSON") from error
    if (not isinstance(value, dict)
            or value.get("schema_version") != "pferi.correspondence_profile_certificates.1"
            or value.get("method_version") != "pferi.dinov2_block_query_inputs.1"
            or value.get("pair_id") != _PROFILE_PAIR_ID
            or not isinstance(value.get("queries"), list) or len(value["queries"]) != 17):
        raise ValueError("profile certificate schema or query count mismatch")
    return value


def _profile_validate_artifacts(folder, run, expected_inputs=None):
    from fractions import Fraction
    import numpy as np

    from pferi.correspondence import (
        _block_transport_queries, transpose_partial_transport_query_gaps,
        verify_partial_transport_query_gaps,
    )

    folder = Path(folder)
    arrays = _profile_load_arrays(folder, expected_inputs)
    certificates = _profile_load_certificates(folder)
    queries = certificates["queries"]
    expected_names = [f"regional_{source}_{target}" for source in range(4) for target in range(4)]
    if [query.get("name") for query in queries] != expected_names + ["global_mass"]:
        raise ValueError("profile query order differs from its fixed protocol")
    config = run.get("config")
    if (run.get("pair_id") != _PROFILE_PAIR_ID or not isinstance(config, dict)
            or any(config.get(key) != value for key, value in _PROFILE_CONFIG.items())
            or run.get("config_sha256") != _profile_hash(config)):
        raise ValueError("profile run pair or fixed configuration mismatch")
    completed_lp_count, width_failures, unknown_count, finite_count = 0, [], 0, 0
    widths = []
    for query, expected_query in zip(queries, _block_transport_queries()):
        if set(query) != {"name", "kind", "source_quadrant", "target_quadrant",
                          "support", "threshold", "normalizer", "result", "reverse_result"}:
            raise ValueError("profile query record has unexpected fields")
        support = np.asarray(query["support"], dtype=np.float64)
        threshold, normalizer = query["threshold"], query["normalizer"]
        if support.shape != (64, 64) or not np.isfinite(support).all():
            raise ValueError("profile query support mask is invalid")
        if (not np.array_equal(support, expected_query["support"])
                or any(query[key] != value for key, value in expected_query.items()
                       if key != "support")):
            raise ValueError("profile query differs from its fixed protocol")
        if query["reverse_result"] != transpose_partial_transport_query_gaps(query["result"], (64, 64)):
            raise ValueError("profile reverse witness differs from the declared transposition")
        for result, costs, row_capacity, col_capacity, event_support in (
            (query["result"], arrays["costs"], arrays["row_capacity"], arrays["col_capacity"], support),
            (query["reverse_result"], arrays["costs"].T, arrays["col_capacity"], arrays["row_capacity"], support.T),
        ):
            verify_partial_transport_query_gaps(
                result, costs, event_support, row_capacity, col_capacity,
                rejection_cost=1.0, threshold=threshold,
            )
            if result.get("schema_version") != "pferi.partial_transport_query_gaps.1":
                raise ValueError("profile contains an unsupported query-gap result")
            certs = result.get("certificates")
            if not isinstance(certs, dict) or set(certs) != {"base", "maximum_query", "down", "up"}:
                raise ValueError("profile query witnesses are incomplete")
        result = query["result"]
        completed_lp_count += sum(certificate is not None for certificate in result["certificates"].values())
        if result["down"]["status"] != "FINITE" or result["up"]["status"] != "FINITE":
            unknown_count += 1
            continue
        finite_count += 1
        for direction in ("down", "up"):
            gap = result[direction]["gap"]
            exact_width = (Fraction(gap["upper_exact"]) - Fraction(gap["lower_exact"])) / Fraction(normalizer)
            width = float(exact_width)
            if not np.isfinite(width) or exact_width < 0:
                raise ValueError("profile crossing width is invalid")
            widths.append(width)
            if exact_width > Fraction(1, 10_000_000):
                width_failures.append({"query": query["name"], "direction": direction,
                                       "normalized_width": width})
    if completed_lp_count > 68:
        raise ValueError("profile certificate count exceeds its 68-LP contract")
    return {
        "arrays": arrays, "certificates": certificates,
        "counts": {
            "pair_count": 1, "query_call_count": len(queries), "query_call_limit": 17,
            "completed_lp_count": completed_lp_count, "lp_solve_upper_bound": 68,
            "reverse_optimization_count": 0, "finite_query_count": finite_count,
            "unknown_or_nonfinite_query_count": unknown_count,
            "normalized_crossing_count": len(widths),
            "normalized_width_failure_count": len(width_failures), "feature_count": len(widths),
        },
        "widths": widths, "width_failures": width_failures,
        "numerical_gate_passed": finite_count == 17 and unknown_count == 0 and not width_failures,
    }


def _profile_report(folder, run, validation=None):
    if run.get("status") == "COMPLETED" and validation is None:
        validation = _profile_validate_artifacts(folder, run)
    timing, resources = run.get("timing", {}), run.get("resources", {})
    if run.get("status") != "COMPLETED":
        disposition = "INCOMPLETE" if run.get("status") in {"RUNNING", "INCOMPLETE"} else "FAILED"
        counts = run.get("counts", {
            "pair_count": 1, "query_call_count": run.get("query_calls_completed", 0),
            "query_call_limit": 17, "completed_lp_count": run.get("completed_lp_count"),
            "lp_solve_upper_bound": 68, "reverse_optimization_count": 0,
        })
    elif not run.get("resource_gate_passed", False):
        disposition, counts = "RESOURCE_LIMIT_EXCEEDED", validation["counts"]
    elif not validation["numerical_gate_passed"]:
        disposition, counts = "NUMERICAL_REPAIR_REQUIRED", validation["counts"]
    elif timing.get("pair_body_seconds", float("inf")) > 3600 / (2 * 3840):
        disposition, counts = "COMPUTATION_REPAIR_REQUIRED", validation["counts"]
    else:
        disposition, counts = "PROFILE_FITS_PLANNING_SCREEN", validation["counts"]
    report = {
        "schema_version": CORRESPONDENCE_PROFILE_REPORT_SCHEMA,
        "pipeline_version": run.get("pipeline_version"),
        "stage": run.get("stage"), "status": run.get("status"),
        "disposition": disposition, "scientific_status": "NOT_EVALUATED",
        "generated_at": run.get("generated_at"), "git_commit": run.get("git_commit"),
        "config_sha256": run.get("config_sha256"),
        "input_manifest_sha256": run.get("input_manifest_sha256"),
        "current_implementation_sha256": run.get("current_implementation_sha256"),
        "pair_id": run.get("pair_id", _PROFILE_PAIR_ID), "counts": counts,
        "timing": timing, "resources": resources, "worker": run.get("worker"),
        "parent_watchdog_observed": run.get("worker") is not None,
        "feature_producer": run.get("feature_producer"),
        "independent_references_created": False, "utility_metric_created": False,
        "identity_accuracy_evaluated": False, "training_run_admitted": False,
    }
    if validation is not None:
        report["maximum_normalized_width"] = max(validation["widths"], default=None)
        report["width_failures"] = validation["width_failures"]
    for key in ("failure_stage", "timeout_seconds", "lp_count_status", "error"):
        if run.get(key) is not None:
            report[key] = run[key]
    return report


def _profile_write_report(folder, run, validation=None, *, enforce_resources=True):
    report = _profile_report(folder, run, validation)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    _profile_resource_state(folder, len(payload), enforce=enforce_resources)
    _profile_atomic_bytes(folder, "report.json", payload)
    return report


def _profile_discard_certificates(folder):
    for path in folder.iterdir():
        if path.name == "certificates.json.gz" or (
            path.name.startswith((".certificates.json.gz.", ".inputs.npz."))
            and path.name.endswith(".tmp")
        ):
            path.unlink(missing_ok=True)


def _profile_record_error(folder, run, error, stage, *, timeout=False):
    _profile_discard_certificates(folder)
    input_path = folder / "inputs.npz"
    artifacts = {"inputs.npz": sha256_file(input_path)} if input_path.is_file() else {}
    is_incomplete = timeout or isinstance(error, (TimeoutError, MemoryError))
    run.update(
        status="INCOMPLETE" if is_incomplete else "FAILED", failure_stage=stage,
        artifacts_sha256=artifacts, error={"type": type(error).__name__, "message": str(error)},
    )
    if isinstance(error, MemoryError):
        run["resource_gate_passed"] = False
    run["resources"] = {
        **_profile_resource_state(folder, enforce=False),
        "rss_limit_bytes": _PROFILE_RSS_LIMIT_BYTES,
        "output_limit_bytes": _PROFILE_OUTPUT_LIMIT_BYTES,
    }
    _profile_write_json(run, folder, enforce_resources=False)
    return _profile_write_report(folder, run, enforce_resources=False)


def write_correspondence_profile(spatial_run, targets_folder, output):
    """Profile the elected FIT pair from saved raw DINO grids without loading a model."""
    import gzip
    import io
    import importlib.metadata
    import platform
    import time

    import numpy as np

    from pferi import risk_preparation
    from pferi.correspondence import (
        dinov2_block_query_inputs, partial_transport_query_gaps,
        transpose_partial_transport_query_gaps, verify_partial_transport_query_gaps,
    )

    api_started = time.perf_counter()
    deadline = time.monotonic() + _PROFILE_LIMIT_SECONDS
    phase = "source_validation"
    context = _profile_source_context(spatial_run, targets_folder, deadline)
    output_folder = risk_preparation._check_output(Path(output), context["protected_paths"])
    output_folder.mkdir(parents=True, exist_ok=False)
    root = risk_preparation._root()
    implementation = _profile_implementation_bindings(root)
    config_sha = _profile_hash(context["config"])
    run = {
        "schema_version": CORRESPONDENCE_PROFILE_RUN_SCHEMA,
        "pipeline_version": CORRESPONDENCE_PROFILE_PIPELINE_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": risk_preparation._git_commit(root),
        "stage": "profile", "status": "RUNNING", "pair_id": _PROFILE_PAIR_ID,
        "config": context["config"], "config_sha256": config_sha,
        "input_manifest": context["input_manifest"],
        "input_manifest_sha256": _profile_hash(context["input_manifest"]),
        "implementation_bindings": implementation,
        "current_implementation_sha256": _profile_hash(implementation),
        "artifacts_sha256": {},
        "feature_producer": (
            "SYNTHETIC_TEST" if context["spatial_run"]["producer_kind"] == "SYNTHETIC_TEST"
            else "SAVED_PINNED_DINOV2_FEATURES"
        ),
        "source_score_producer_kind": context["score_run"].get("producer_kind"),
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            **{name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
            "thread_environment": {name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            )},
            "thread_scope": "ENVIRONMENT_CONTROLS_NOT_A_TOTAL_OS_OR_SOLVER_THREAD_MEASUREMENT",
        },
        "endpoints": context["endpoints"], "training_run_admitted": False,
        "active_phase": phase, "query_calls_attempted": 0,
        "query_calls_completed": 0, "completed_lp_count": 0,
    }
    _profile_write_json(run, output_folder, enforce_resources=False)
    _profile_write_report(output_folder, run, enforce_resources=False)
    profile_started = time.perf_counter()
    timings = {
        "input_block_construction_seconds": 0.0, "kernel_calls_seconds": 0.0,
        "certificate_verification_seconds": 0.0, "serialization_write_seconds": 0.0,
        "readback_validation_seconds": 0.0,
    }
    queries_completed = 0
    completed_lp_count = 0
    try:
        phase = run["active_phase"] = "input_block_construction"
        _profile_check_deadline(deadline, phase)
        _profile_resource_state(output_folder)
        phase_started = time.perf_counter()
        block = dinov2_block_query_inputs(context["raw_pair"])
        native_bounds_crop, native_bounds_source = _profile_native_bounds(
            context, block["grid_bounds_normalized"],
        )
        timings["input_block_construction_seconds"] = time.perf_counter() - phase_started
        required_block_keys = {
            "method_version", "costs", "row_capacity", "col_capacity", "descriptors",
            "grid_bounds_normalized", "queries",
        }
        if set(block) != required_block_keys or len(block["queries"]) != 17:
            raise ValueError("DINOv2 block/query input contract mismatch")
        arrays = {
            "costs": np.asarray(block["costs"], dtype=np.float64),
            "row_capacity": np.asarray(block["row_capacity"], dtype=np.float64),
            "col_capacity": np.asarray(block["col_capacity"], dtype=np.float64),
            "descriptors": np.asarray(block["descriptors"], dtype=np.float64),
            "grid_bounds_normalized": np.asarray(block["grid_bounds_normalized"], dtype=np.float64),
            "native_bounds_crop": native_bounds_crop, "native_bounds_source": native_bounds_source,
        }
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("profile numeric inputs must be finite")
        if (arrays["costs"].shape != (64, 64)
                or arrays["row_capacity"].shape != (64,) or arrays["col_capacity"].shape != (64,)
                or arrays["descriptors"].shape != (2, 64, 384)):
            raise ValueError("DINOv2 block/query inputs have invalid shapes")

        query_records = []
        for query in block["queries"]:
            phase = run["active_phase"] = f"query:{query.get('name', 'unknown')}"
            _profile_check_deadline(deadline, phase)
            run["query_calls_attempted"] += 1
            _profile_write_json(run, output_folder)
            kernel_started = time.perf_counter()
            result = partial_transport_query_gaps(
                arrays["costs"], query["support"], arrays["row_capacity"], arrays["col_capacity"],
                rejection_cost=1.0, threshold=query["threshold"],
            )
            timings["kernel_calls_seconds"] += time.perf_counter() - kernel_started
            certs = result["certificates"]
            completed_lp_count += sum(certificate is not None for certificate in certs.values())
            queries_completed += 1
            run.update(query_calls_completed=queries_completed, completed_lp_count=completed_lp_count)
            _profile_write_json(run, output_folder)
            phase_started = time.perf_counter()
            reverse_result = transpose_partial_transport_query_gaps(result, (64, 64))
            verify_partial_transport_query_gaps(
                result, arrays["costs"], query["support"], arrays["row_capacity"], arrays["col_capacity"],
                rejection_cost=1.0, threshold=query["threshold"],
            )
            verify_partial_transport_query_gaps(
                reverse_result, arrays["costs"].T, np.asarray(query["support"]).T,
                arrays["col_capacity"], arrays["row_capacity"],
                rejection_cost=1.0, threshold=query["threshold"],
            )
            timings["certificate_verification_seconds"] += time.perf_counter() - phase_started
            certs = result.get("certificates")
            if not isinstance(certs, dict) or set(certs) != {"base", "maximum_query", "down", "up"}:
                raise ValueError(f"query {query['name']} returned incomplete certificates")
            query_records.append({
                "name": query["name"], "kind": query["kind"],
                "source_quadrant": query["source_quadrant"],
                "target_quadrant": query["target_quadrant"],
                "support": np.asarray(query["support"], dtype=np.float64).tolist(),
                "threshold": float(query["threshold"]), "normalizer": float(query["normalizer"]),
                "result": result, "reverse_result": reverse_result,
            })
            run["resources"] = _profile_resource_state(output_folder)
            _profile_check_deadline(deadline, phase)

        phase = run["active_phase"] = "artifact_serialization_write"
        phase_started = time.perf_counter()
        input_buffer = io.BytesIO()
        np.savez(input_buffer, **arrays)
        input_payload = input_buffer.getvalue()
        certificate_value = {
            "schema_version": "pferi.correspondence_profile_certificates.1",
            "pair_id": _PROFILE_PAIR_ID, "method_version": block["method_version"],
            "queries": query_records,
        }
        certificate_json = json.dumps(
            certificate_value, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        certificate_payload = gzip.compress(certificate_json, mtime=0)
        _profile_resource_state(output_folder, len(input_payload) + len(certificate_payload))
        _profile_atomic_bytes(output_folder, "inputs.npz", input_payload)
        _profile_resource_state(output_folder, len(certificate_payload))
        _profile_atomic_bytes(output_folder, "certificates.json.gz", certificate_payload)
        timings["serialization_write_seconds"] = time.perf_counter() - phase_started

        phase = run["active_phase"] = "artifact_readback_validation"
        phase_started = time.perf_counter()
        run.update(
            status="COMPLETED",
            artifacts_sha256={name: sha256_file(output_folder / name) for name in sorted(_PROFILE_ARTIFACTS)},
            resource_gate_passed=True, query_calls_completed=queries_completed,
            completed_lp_count=completed_lp_count, failure_lp_count=0,
        )
        validation = _profile_validate_artifacts(output_folder, run, arrays)
        timings["readback_validation_seconds"] = time.perf_counter() - phase_started
        pair_body_seconds = time.perf_counter() - profile_started
        _profile_check_deadline(deadline, phase)
        risk_preparation._assert_manifest_current(run["input_manifest"])
        resources = _profile_resource_state(output_folder)
        if validation["counts"]["query_call_count"] != 17 or completed_lp_count > 68:
            raise ValueError("profile exceeded the elected query or LP contract")
        run.update(
            active_phase="completed", counts=validation["counts"],
            timing={
                **timings, "pair_body_seconds": pair_body_seconds,
                "api_body_seconds": time.perf_counter() - api_started,
                "api_body_elapsed_scope": "FROM_PROFILE_API_ENTRY_THROUGH_ARTIFACT_READBACK_BEFORE_FINAL_REPORT_PERSISTENCE",
                "pair_body_elapsed_scope": "BLOCK_COSTS_17_QUERIES_BIDIRECTIONAL_VERIFICATION_CERTIFICATE_WRITE_AND_READBACK",
                "planning_screen_seconds": 3600 / (2 * 3840),
            },
            resources={**resources, "resource_gate_passed": True,
                       "rss_limit_bytes": _PROFILE_RSS_LIMIT_BYTES,
                       "output_limit_bytes": _PROFILE_OUTPUT_LIMIT_BYTES},
            resource_gate_passed=resources["peak_rss_bytes"] <= _PROFILE_RSS_LIMIT_BYTES
            and resources["output_bytes"] <= _PROFILE_OUTPUT_LIMIT_BYTES,
        )
        if not run["resource_gate_passed"]:
            raise MemoryError("profile resource gate exceeded its cooperative limit")
        del run["active_phase"]
        _profile_write_json(run, output_folder)
        return _profile_write_report(output_folder, run, validation)
    except Exception as error:
        run["timing"] = {
            **timings, "pair_body_seconds_to_failure": time.perf_counter() - profile_started,
            "api_body_seconds_to_failure": time.perf_counter() - api_started,
        }
        run["lp_count_status"] = (
            "EXACT_FOR_RETURNED_QUERIES" if run["query_calls_attempted"] == queries_completed
            else "PARTIAL_ATTEMPT_NOT_OBSERVED"
        )
        _profile_record_error(output_folder, run, error, phase,
                              timeout=isinstance(error, TimeoutError))
        raise


def _profile_source_arrays(context):
    from pferi.correspondence import dinov2_block_query_inputs

    block = dinov2_block_query_inputs(context["raw_pair"])
    native_crop, native_source = _profile_native_bounds(context, block["grid_bounds_normalized"])
    return {
        "costs": block["costs"], "row_capacity": block["row_capacity"],
        "col_capacity": block["col_capacity"], "descriptors": block["descriptors"],
        "grid_bounds_normalized": block["grid_bounds_normalized"],
        "native_bounds_crop": native_crop, "native_bounds_source": native_source,
    }


def inspect_correspondence_profile(folder):
    """Replay a saved profile and its upstream source bindings without models or LP solves."""
    import time

    from pferi import risk_preparation

    output_folder, run = _profile_load_run(folder)
    if run["status"] == "COMPLETED":
        if run.get("current_implementation_sha256") != _profile_hash(run.get("implementation_bindings")):
            raise ValueError("profile implementation fingerprint mismatch")
        if run.get("implementation_bindings") != _profile_implementation_bindings(risk_preparation._root()):
            raise ValueError("profile implementation changed since generation")
        if run.get("input_manifest_sha256") != _profile_hash(run.get("input_manifest")):
            raise ValueError("profile input manifest fingerprint mismatch")
        risk_preparation._assert_manifest_current(run["input_manifest"])
        context = _profile_source_context(
            Path(run["input_manifest"]["spatial_run"]["path"]).parent,
            Path(run["input_manifest"]["targets_run"]["path"]).parent,
            time.monotonic() + _PROFILE_LIMIT_SECONDS,
        )
        if context["endpoints"] != run.get("endpoints"):
            raise ValueError("profile endpoint order differs from current bound source")
        if context["input_manifest"] != run["input_manifest"] or context["config"] != run["config"]:
            raise ValueError("profile source manifest or configuration differs from its bound inputs")
        expected = _profile_source_arrays(context)
        _profile_load_arrays(output_folder, expected)
    report = _profile_report(output_folder, run)
    saved_report, _ = _read_json(output_folder / "report.json")
    if saved_report != report:
        raise ValueError("profile report differs from its saved run, inputs, and witnesses")
    return report


def _profile_transient_timeout(seconds, wall_seconds=None):
    from pferi import risk_preparation

    worker = None if wall_seconds is None else {
        "wall_seconds": float(wall_seconds), "returncode": -1,
        "deadline_seconds": _PROFILE_LIMIT_SECONDS,
    }
    return {
        "schema_version": CORRESPONDENCE_PROFILE_REPORT_SCHEMA,
        "pipeline_version": CORRESPONDENCE_PROFILE_PIPELINE_VERSION,
        "stage": "profile", "status": "INCOMPLETE", "disposition": "INCOMPLETE",
        "scientific_status": "NOT_EVALUATED", "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": risk_preparation._git_commit(risk_preparation._root()),
        "pair_id": _PROFILE_PAIR_ID,
        "counts": {"pair_count": 1, "query_call_count": 0, "query_call_limit": 17,
                    "completed_lp_count": None, "lp_solve_upper_bound": 68,
                    "reverse_optimization_count": 0},
        "timing": {"pair_body_seconds": None, "api_body_seconds": None,
                   "worker_wall_seconds": wall_seconds},
        "resources": {"peak_rss_bytes": None, "output_bytes": 0,
                      "rss_limit_bytes": _PROFILE_RSS_LIMIT_BYTES,
                      "output_limit_bytes": _PROFILE_OUTPUT_LIMIT_BYTES},
        "worker": worker, "timeout_seconds": seconds,
        "failure_stage": "parent_worker_timeout",
        "error": {"type": "TimeoutError", "message": f"profile worker exceeded {seconds:g} seconds"},
        "training_run_admitted": False,
    }


def record_correspondence_profile_timeout(output, seconds=60, *, wall_seconds=None):
    """Record a timed-out profile, without creating absent output or touching unknown files."""
    import math

    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds <= 0 or seconds > _PROFILE_LIMIT_SECONDS):
        raise ValueError("profile timeout seconds must be positive and at most 60")
    if (wall_seconds is not None
            and (isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float))
                 or not math.isfinite(wall_seconds) or wall_seconds < 0)):
        raise ValueError("profile worker wall seconds must be finite and nonnegative")
    folder = Path(output).absolute()
    if folder.is_symlink():
        raise ValueError("profile timeout output may not be a symbolic link")
    if not folder.exists():
        return _profile_transient_timeout(seconds, wall_seconds)
    if not folder.is_dir():
        raise ValueError("profile timeout output must be a directory")
    if _profile_file_names(folder):
        raise ValueError("profile timeout output has no recognized run or contains unknown files")
    if not (folder / "run.json").is_file():
        return _profile_transient_timeout(seconds, wall_seconds)
    run, _ = _read_json(folder / "run.json")
    if (run.get("schema_version") != CORRESPONDENCE_PROFILE_RUN_SCHEMA
            or run.get("pipeline_version") != CORRESPONDENCE_PROFILE_PIPELINE_VERSION
            or run.get("stage") != "profile"):
        raise ValueError("profile timeout output belongs to another stage or schema")
    _profile_discard_certificates(folder)
    input_path = folder / "inputs.npz"
    artifacts = {"inputs.npz": sha256_file(input_path)} if input_path.is_file() else {}
    run.update(
        status="INCOMPLETE", timeout_seconds=float(seconds),
        failure_stage="parent_worker_timeout",
        error={"type": "TimeoutError", "message": f"profile worker exceeded {seconds:g} seconds"},
        artifacts_sha256=artifacts,
        lp_count_status="PARTIAL_ATTEMPT_NOT_OBSERVED",
    )
    if "resources" in run:
        run["resources"]["measurement_scope"] = "LAST_SAVED_CHECK_BEFORE_TIMEOUT_NOT_FINAL_PEAK_OR_FOLDER_SIZE"
    if wall_seconds is not None:
        run["worker"] = {"wall_seconds": float(wall_seconds), "returncode": -1,
                         "deadline_seconds": _PROFILE_LIMIT_SECONDS}
    _profile_write_json(run, folder, enforce_resources=False)
    return _profile_write_report(folder, run, enforce_resources=False)


def record_correspondence_profile_worker_exit(output, wall_seconds, returncode):
    """Attach the parent worker receipt and demote a nonzero exit from apparent success."""
    import math

    if (isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float))
            or not math.isfinite(wall_seconds) or wall_seconds < 0):
        raise ValueError("profile worker wall seconds must be finite and nonnegative")
    if isinstance(returncode, bool) or not isinstance(returncode, int):
        raise ValueError("profile worker return code must be an integer")
    folder, run = _profile_load_run(output)
    run["worker"] = {
        "wall_seconds": float(wall_seconds), "returncode": returncode,
        "deadline_seconds": _PROFILE_LIMIT_SECONDS,
    }
    if run.get("status") == "COMPLETED" and returncode != 0:
        _profile_discard_certificates(folder)
        artifacts = {"inputs.npz": sha256_file(folder / "inputs.npz")} if (folder / "inputs.npz").is_file() else {}
        run.update(
            status="FAILED", artifacts_sha256=artifacts, failure_stage="parent_worker_exit",
            error={"type": "WorkerExitError", "message": f"profile worker exited with code {returncode}"},
        )
    elif run.get("status") == "RUNNING":
        _profile_discard_certificates(folder)
        run.update(
            status="FAILED", failure_stage="parent_worker_exit",
            artifacts_sha256=({"inputs.npz": sha256_file(folder / "inputs.npz")}
                             if (folder / "inputs.npz").is_file() else {}),
            error={"type": "WorkerExitError", "message": f"profile worker exited with code {returncode} before completion"},
        )
    failed = run["status"] != "COMPLETED"
    _profile_write_json(run, folder, enforce_resources=not failed)
    return _profile_write_report(folder, run, enforce_resources=not failed)


POSE_SOURCE_AGREEMENT_SCHEMA = "pferi.pose_source_agreement.1"
POSE_SOURCE_MIDLINE_ALIASES = {
    "nose": "Nose", "throat": "Throat", "tailbase": "TailBase", "withers": "Withers",
}
POSE_SOURCE_LIMITS = {
    "overall_seconds": 60, "rss_limit_bytes": 512 * 1024**2,
    "output_limit_bytes": 1 * 1024**2,
}
POSE_SOURCE_IMPLEMENTATION_FILES = (
    "scripts/inspect_resources.py", "src/pferi/data/review_answers.py",
    "src/pferi/data/core.py", "src/pferi/data/review_materials.py",
    "src/pferi/component_check_run.py", "src/pferi/pose.py", "src/pferi/io.py",
    "src/pferi/risk_preparation.py",
)


def inspect_pose_source_agreement(config_path, plan_folder, run_folder, *, reference_ledger_path=None):
    """Compare only the original saved AnimalPose records with bound midline source points."""
    import numpy as np

    from pferi import component_check_run, pose
    from pferi.risk_preparation import _git_commit

    root = Path(__file__).resolve().parents[3]
    config_path = Path(config_path).resolve(strict=True)
    plan_folder, run_folder = Path(plan_folder).resolve(strict=True), Path(run_folder).resolve(strict=True)
    plan_path, run_path = plan_folder / "plan.json", run_folder / "run.json"
    reference_ledger_path = Path(reference_ledger_path or root / "sources/pferi_strategy_research.json").resolve(strict=True)
    ledger, _ = _read_json(reference_ledger_path)
    try:
        reference = ledger["ready_annotated_reference_lookup"]["component_pose_reference_check"]
    except (KeyError, TypeError) as error:
        raise ValueError("approved component-pose reference node is missing") from error
    reference_config = reference.get("config")
    reference_inputs = reference.get("input_manifest")
    if (not isinstance(reference_config, dict) or not isinstance(reference_inputs, dict)
            or reference.get("config_sha256") != _profile_hash(reference_config)
            or reference.get("input_manifest_sha256") != _profile_hash(reference_inputs)):
        raise ValueError("approved component-pose reference config or input manifest hash changed")
    if (reference.get("schema_version") != "pferi.pose_reference_applicability.1"
            or reference.get("status") != "OPERATIONAL_FRAME_SUPPORTED_SEMANTIC_CROSSWALK_PARTIAL"
            or reference_config.get("coordinate_basis")
            != "OFFICIAL_VIEWER_RAW_DECODED_RASTER_XY_BEFORE_CROP"
            or reference_config.get("crop_transform")
            != "crop_xy = source_xy - [bbox_left, bbox_top]"
            or reference_config.get("scope")
            != "SIX_EXPOSED_FIT_SOURCE_REFERENCE_APPLICABILITY_ONLY"
            or reference_config.get("prediction_errors_computed") is not False
            or reference_config.get("new_model_execution_admitted") is not False
            or reference_config.get("new_annotation_admitted") is not False
            or reference_config.get("unambiguous_midline_aliases") != POSE_SOURCE_MIDLINE_ALIASES
            or reference.get("semantic_crosswalk", {}).get("unambiguous_midline_aliases")
            != POSE_SOURCE_MIDLINE_ALIASES):
        raise ValueError("approved component-pose reference basis changed")
    bound_inputs = {}
    for name, binding in reference_inputs.items():
        if (not isinstance(binding, dict) or not isinstance(binding.get("path"), str)
                or not isinstance(binding.get("sha256"), str)):
            raise ValueError(f"approved component-pose input binding is invalid: {name}")
        path = Path(binding["path"]).resolve(strict=True)
        actual = sha256_file(path)
        if actual != binding["sha256"]:
            raise ValueError(f"approved component-pose input changed: {name}")
        bound_inputs[name] = {"path": str(path), "sha256": actual}

    required_bindings = {
        "metadata_csv", "provider_download_csv", "component_plan", "component_run",
        "saved_pose_records", "historical_landmark_binding", "crop_implementation",
        "model_keypoint_contract",
    }
    if not required_bindings.issubset(bound_inputs):
        raise ValueError("approved component-pose reference lacks required input bindings")
    if (bound_inputs["component_plan"]["path"] != str(plan_path)
            or bound_inputs["component_run"]["path"] != str(run_path)):
        raise ValueError("requested plan/run differ from the approved component-pose reference")

    plan = component_check_run._load_plan(plan_folder)
    plan_hash = sha256_file(plan_path)
    if plan_hash != bound_inputs["component_plan"]["sha256"]:
        raise ValueError("approved component plan changed")
    run, run_hash = _read_json(run_path)
    run_config, run_inputs = run.get("config"), run.get("input_manifest")
    if (run_hash != bound_inputs["component_run"]["sha256"]
            or run.get("schema_version") != component_check_run.VERSION
            or run.get("pipeline_version") != component_check_run.VERSION
            or run.get("status") != "COMPLETED"
            or run.get("active_backend") != "animalpose"
            or run.get("completed_backends") != ["xfeat", "animalpose"]
            or run_config != component_check_run.CONFIG
            or run.get("config_sha256") != component_check_run._canonical_hash(run_config)
            or not isinstance(run_inputs, dict)
            or run.get("input_manifest_sha256") != component_check_run._canonical_hash(run_inputs)
            or run.get("implementation_sha256") != plan.get("implementation_sha256")
            or run.get("image_ids") != [item.get("image_id") for item in plan.get("images", [])]):
        raise ValueError("completed component run, plan or implementation binding changed")
    if run.get("input_manifest", {}).get("plan") != {"path": str(plan_path), "sha256": plan_hash}:
        raise ValueError("completed component run does not bind the approved plan")

    raw_path = run_folder / "animalpose" / "raw.json"
    arrays_path = run_folder / "animalpose" / "arrays.npz"
    raw_hash, arrays_hash = sha256_file(raw_path), sha256_file(arrays_path)
    artifacts = run.get("artifacts_sha256", {})
    if (raw_hash != bound_inputs["saved_pose_records"]["sha256"]
            or raw_hash != artifacts.get("animalpose/raw.json")
            or arrays_hash != artifacts.get("animalpose/arrays.npz")):
        raise ValueError("saved AnimalPose raw/array artifacts changed")
    raw, _ = _read_json(raw_path)
    if (raw.get("schema_version") != component_check_run.VERSION or raw.get("backend") != "animalpose"
            or not isinstance(raw.get("images"), list)):
        raise ValueError("unsupported saved AnimalPose record schema")

    images = plan.get("images")
    reference_images = reference.get("images")
    if (not isinstance(images, list) or len(images) != 6
            or not isinstance(reference_images, list) or len(reference_images) != 6
            or len(raw["images"]) != 12):
        raise ValueError("pose-source agreement requires the fixed six-image/twelve-record run")
    if set(run.get("image_ids", [])) != {item.get("image_id") for item in reference_images}:
        raise ValueError("approved reference and component plan have different six-image scope")

    config = load_config(config_path)
    paths = config.get("paths")
    if not isinstance(paths, dict) or not isinstance(paths.get("metadata_csv"), str) or not isinstance(paths.get("image_root"), str):
        raise ValueError("resource config must name metadata_csv and image_root")
    metadata_path = Path(paths["metadata_csv"])
    image_root = Path(paths["image_root"])
    metadata_path = (root / metadata_path).resolve() if not metadata_path.is_absolute() else metadata_path.resolve()
    image_root = (root / image_root).resolve() if not image_root.is_absolute() else image_root.resolve()
    if (str(metadata_path) != bound_inputs["metadata_csv"]["path"]
            or bound_inputs["provider_download_csv"]["sha256"] != bound_inputs["metadata_csv"]["sha256"]):
        raise ValueError("configured source metadata differs from the approved provider export")

    source_by_path = {source_path(item["source_path"]): item for item in reference_images}
    if len(source_by_path) != 6:
        raise ValueError("approved source reference contains duplicate image paths")
    rows = {}
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "source", "unique_name", "encounter", "mask", "pose"}.issubset(reader.fieldnames or []):
            raise ValueError("source metadata is missing fields needed by the approved reference")
        for row in reader:
            if row.get("path", "").replace("\\", "/") in source_by_path:
                key = source_path(row["path"])
                if key in rows:
                    raise ValueError(f"source metadata repeats an approved image: {key}")
                rows[key] = row
    if rows.keys() != source_by_path.keys():
        raise ValueError("source metadata does not contain the exact six approved images")

    keypoint_indices = {name: index for index, name in enumerate(pose.ANIMALPOSE_KEYPOINT_NAMES)}
    candidate_count = eligible_count = annotated_count = 0
    image_reports = []
    with np.load(arrays_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {
            f"image_{index}_{field}" for index in range(12)
            for field in ("keypoints", "scores", "in_frame")
        }:
            raise ValueError("saved AnimalPose arrays do not match the twelve-record run")
        original_predictions = []
        for index, item in enumerate(images):
            record_index = 2 * index
            record = raw["images"][record_index]
            if (record.get("method_version") != pose.POSE_METHOD_VERSION
                    or record.get("coordinate_frame") != "DELIVERED_CROP_XY"
                    or record.get("native_size") != item.get("native_size")
                    or record.get("keypoint_names") != list(pose.ANIMALPOSE_KEYPOINT_NAMES)):
                raise ValueError(f"saved original prediction contract changed: {item.get('image_id')}")
            array_keys = {
                "keypoints": f"image_{record_index}_keypoints",
                "scores": f"image_{record_index}_scores",
                "in_frame": f"image_{record_index}_in_frame",
            }
            if any(record.get(field) != {"array_key": key} for field, key in array_keys.items()):
                raise ValueError(f"saved original prediction array index changed: {item.get('image_id')}")
            keypoints, scores, in_frame = (arrays[array_keys[field]]
                                             for field in ("keypoints", "scores", "in_frame"))
            if (keypoints.shape != (20, 2) or scores.shape != (20,) or in_frame.shape != (20,)
                    or not np.issubdtype(keypoints.dtype, np.floating)
                    or not np.issubdtype(scores.dtype, np.floating)
                    or in_frame.dtype != np.dtype(bool)
                    or not np.isfinite(keypoints).all() or not np.isfinite(scores).all()):
                raise ValueError(f"saved original prediction array is invalid: {item.get('image_id')}")
            original_predictions.append((keypoints, scores, in_frame))

        for index, (item, expected) in enumerate(zip(images, reference_images, strict=True)):
            image_id = item.get("image_id")
            source_key = source_path(expected.get("source_path"))
            row = rows[source_key]
            if (item.get("role") != "FIT" or expected.get("role") != "FIT"
                    or image_id != expected.get("image_id") or image_id != Path(source_key).stem
                    or source_key != source_by_path[source_key].get("source_path")):
                raise ValueError(f"approved source/plan image identity changed at index {index}")
            binding = item.get("source_binding")
            if not isinstance(binding, dict) or binding != expected.get("source_binding"):
                raise ValueError(f"approved crop/source binding changed: {image_id}")
            if (not isinstance(row.get("mask"), str)
                    or hashlib.sha256(row["mask"].encode("utf-8")).hexdigest()
                    != binding["source_mask_rle_sha256"]):
                raise ValueError(f"source mask binding changed: {image_id}")
            crop_width, crop_height = item["native_size"]
            left, top, right, bottom = binding["bbox_xyxy_exclusive"]
            if (right - left, bottom - top) != (crop_width, crop_height):
                raise ValueError(f"saved component crop dimensions differ from source bbox: {image_id}")
            crop_path = Path(item["original"]).resolve(strict=True)
            crop_binding = plan.get("input_manifest", {}).get(f"original:{index}")
            source_binding = plan.get("input_manifest", {}).get(f"source:{index}")
            if (not isinstance(crop_binding, dict) or crop_binding.get("path") != str(crop_path)
                    or not isinstance(source_binding, dict)
                    or source_binding.get("path") != str((image_root / source_key).resolve())
                    or source_binding.get("sha256") != binding["source_image_sha256"]):
                raise ValueError(f"saved plan crop/source artifact binding changed: {image_id}")

            pose_text = row["pose"]
            if not isinstance(pose_text, str):
                raise ValueError(f"source pose must be text: {image_id}")
            if not pose_text.strip():
                source_pose, pose_status = None, "MISSING"
            else:
                source_pose = json.loads(
                    pose_text, object_pairs_hook=_reject_duplicate_keys,
                    parse_constant=_reject_constant,
                )
                if not isinstance(source_pose, dict):
                    raise ValueError(f"source pose must be an object: {image_id}")
                pose_status = "EMPTY_OBJECT" if not source_pose else "ANNOTATED"
            expected_status = expected.get("pose_status")
            if pose_status != expected_status:
                raise ValueError(f"approved source pose availability changed: {image_id}")
            if source_pose is None or not source_pose:
                if expected.get("source_names") not in (None, []) or expected.get("source_point_count") not in (None, 0):
                    raise ValueError(f"approved missing-pose ledger changed: {image_id}")
                image_reports.append({
                    "image_id": image_id, "role": "FIT", "source_path": source_key,
                    "body_side": {"value": None, "status": "UNKNOWN_NOT_ANNOTATED_BY_SOURCE"},
                    "viewpoint": {"value": None, "status": "UNKNOWN_NOT_ANNOTATED_BY_SOURCE"},
                    "source_pose_status": pose_status,
                    "availability_status": "MISSING" if source_pose is None else "EMPTY_OBJECT",
                    "crop_size_xy": item["native_size"],
                    "candidate_count": 0, "eligible_residual_count": 0,
                    "point_candidates": [], "summary": None,
                })
                continue
            annotated_count += 1
            if (expected.get("source_names") != list(source_pose)
                    or expected.get("source_point_count") != len(source_pose)):
                raise ValueError(f"approved source annotation names/count changed: {image_id}")
            source_width, source_height = binding["native_size"]
            keypoints, scores, in_frame = original_predictions[index]
            record_index = 2 * index
            residuals_px, residuals_normalized, candidates = [], [], []
            for source_name, prediction_name in POSE_SOURCE_MIDLINE_ALIASES.items():
                if source_name not in source_pose:
                    continue
                source_xy = source_pose[source_name]
                if (not isinstance(source_xy, list) or len(source_xy) != 2
                        or any(isinstance(value, bool) or not isinstance(value, numbers.Real)
                               or not np.isfinite(value) for value in source_xy)):
                    raise ValueError(f"invalid source coordinate for {image_id}/{source_name}")
                source_xy_float = np.asarray(source_xy, dtype=np.float64)
                x, y = source_xy_float
                if not (0 <= x < source_width and 0 <= y < source_height):
                    raise ValueError(f"source coordinate lies outside its raster: {image_id}/{source_name}")
                crop_xy = source_xy_float - np.asarray([left, top], dtype=np.float64)
                in_crop = left <= x < right and top <= y < bottom
                point_index = keypoint_indices[prediction_name]
                prediction_xy = keypoints[point_index].astype(np.float64).tolist()
                candidate = {
                    "status": "AVAILABLE_FOR_PRIMARY_CROP_AGREEMENT" if in_crop else "UNAVAILABLE_OUTSIDE_DELIVERED_CROP",
                    "source_annotation": {"name": source_name, "xy": list(source_xy), "frame": "OFFICIAL_VIEWER_RAW_DECODED_RASTER_XY"},
                    "prediction_estimate": {
                        "name": prediction_name, "xy": prediction_xy, "frame": "DELIVERED_CROP_XY",
                        "score": float(scores[point_index]), "in_frame": bool(in_frame[point_index]),
                        "saved_record_index": record_index,
                    },
                    "derived_estimate": {"source_crop_xy": crop_xy.tolist()},
                }
                if in_crop:
                    error_xy = np.asarray(prediction_xy, dtype=np.float64) - crop_xy
                    error_norm = float(np.hypot(error_xy[0], error_xy[1]))
                    normalized_error = error_norm / float(np.hypot(crop_width, crop_height))
                    candidate["derived_estimate"].update({
                        "error_vector_xy": error_xy.tolist(), "error_norm_px": error_norm,
                        "normalized_error": normalized_error,
                    })
                    residuals_px.append(error_norm)
                    residuals_normalized.append(normalized_error)
                    eligible_count += 1
                else:
                    candidate["derived_estimate"].update({
                        "error_vector_xy": None, "error_norm_px": None, "normalized_error": None,
                    })
                candidates.append(candidate)
                candidate_count += 1
            expected_names = expected["unambiguous_in_crop_midline_names"]
            actual_names = [candidate["source_annotation"]["name"] for candidate in candidates
                            if candidate["status"] == "AVAILABLE_FOR_PRIMARY_CROP_AGREEMENT"]
            if not isinstance(expected_names, list) or set(actual_names) != set(expected_names):
                raise ValueError(f"approved in-crop midline candidate set changed: {image_id}")

            def summary(values):
                ordered = sorted(values)
                return {"count": len(ordered), "median": float(statistics.median(ordered)),
                        "p90_linear": float(statistics.quantiles(ordered, n=10, method="inclusive")[8]),
                        "max": float(ordered[-1])}

            image_reports.append({
                "image_id": image_id, "role": "FIT", "source_path": source_key,
                "body_side": {"value": None, "status": "UNKNOWN_NOT_ANNOTATED_BY_SOURCE"},
                "viewpoint": {"value": None, "status": "UNKNOWN_NOT_ANNOTATED_BY_SOURCE"},
                "source_pose_status": pose_status, "availability_status": "ANNOTATED",
                "crop_size_xy": item["native_size"], "candidate_count": len(candidates),
                "eligible_residual_count": len(residuals_px), "point_candidates": candidates,
                "summary": {"error_norm_px": summary(residuals_px),
                            "normalized_error": summary(residuals_normalized)},
            })

    expected_counts = reference.get("counts", {})
    if (candidate_count != 12 or eligible_count != 11 or annotated_count != 3
            or expected_counts.get("images_checked") != 6
            or expected_counts.get("images_with_pose") != annotated_count
            or expected_counts.get("in_crop_unambiguous_midline_reference_candidates") != eligible_count):
        raise ValueError("current source/reference availability differs from the fixed six-image contract")
    resource_config_sha256 = sha256_file(config_path)
    reference_hash = _profile_hash(reference)
    inputs = {
        "resources_config": {"path": str(config_path), "sha256": resource_config_sha256},
        "metadata_csv": bound_inputs["metadata_csv"],
        "provider_download_csv": bound_inputs["provider_download_csv"],
        "approved_reference_node": {
            "path": f"{reference_ledger_path}#ready_annotated_reference_lookup.component_pose_reference_check",
            "canonical_sha256": reference_hash,
        },
        "component_plan": {"path": str(plan_path), "sha256": plan_hash},
        "component_run": {"path": str(run_path), "sha256": run_hash},
        "component_plan_inputs": {
            "input_manifest_sha256": plan["input_manifest_sha256"],
            "files": plan["input_manifest"],
        },
        "saved_pose_records": {"path": str(raw_path), "sha256": raw_hash},
        "saved_pose_arrays": {"path": str(arrays_path), "sha256": arrays_hash},
        "historical_landmark_binding": bound_inputs["historical_landmark_binding"],
        "crop_implementation": bound_inputs["crop_implementation"],
        "model_keypoint_contract": bound_inputs["model_keypoint_contract"],
    }
    implementation_bindings = {
        name: sha256_file(root / name) for name in POSE_SOURCE_IMPLEMENTATION_FILES
    }
    config = {
        "scope": "SIX_ALREADY_EXPOSED_FIT_IMAGES; THREE_ANNOTATED_IMAGES; ELEVEN_IN_CROP_POINTS",
        "midline_name_mapping": POSE_SOURCE_MIDLINE_ALIASES,
        "original_prediction_record_index": "2 * plan image index",
        "error_vector": "prediction_crop_xy - (source_xy - [bbox_left, bbox_top])",
        "normalized_error": "error_norm_px / hypot(crop_width, crop_height)",
        "p90": "linear interpolation at 0.9 using inclusive sample quantiles",
        "model_loads": 0, "inference_calls": 0, "optimizer_steps": 0,
        "lp_calls": 0, "fits": 0, "new_annotations": 0,
        **POSE_SOURCE_LIMITS,
    }
    return {
        "schema_version": POSE_SOURCE_AGREEMENT_SCHEMA,
        "pipeline_version": POSE_SOURCE_AGREEMENT_SCHEMA,
        "status": "COMPLETED", "scientific_status": "DESCRIPTIVE_SAVED_OUTPUT_AGREEMENT_ONLY",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": _git_commit(root),
        "config": config, "config_sha256": _profile_hash(config),
        "input_manifest": inputs, "input_manifest_sha256": _profile_hash(inputs),
        "frozen_component_implementation_sha256": plan["implementation_sha256"],
        "calculation_implementation_sha256": implementation_bindings,
        "source_lineage": reference.get("source_lineage"),
        "counts": {
            "images_checked": len(image_reports), "annotated_images": annotated_count,
            "missing_images": len(image_reports) - annotated_count,
            "source_point_candidates": candidate_count, "eligible_crop_residuals": eligible_count,
            "support_units": annotated_count,
        },
        "limits": [
            "The three images are the support units; eleven points are not eleven independent animals.",
            "One out-of-crop source candidate has no primary crop residual; no point is clamped.",
            "Source initialization/correction history is not available pointwise; source annotations are not independent anatomical truth.",
            "No population interval, p-value, biological threshold, model pass/fail, full-20 accuracy or model selection is reported.",
        ],
        "execution": {"model_loads": 0, "inference_calls": 0, "optimizer_steps": 0,
                      "lp_calls": 0, "fits": 0, "new_annotations": 0},
        "images": image_reports,
    }


WITNESS_REVIEW_ANSWER_SCHEMA = "pferi.witness_review_answers.1"
WITNESS_REVIEW_COLLECTION_SCHEMA = "pferi.witness_review_collection.1"
WITNESS_REVIEW_REPORT_SCHEMA = "pferi.witness_review_report.1"
WITNESS_REVIEW_IMPLEMENTATION_FILES = (
    "src/pferi/data/review_answers.py",
    "src/pferi/data/review_materials.py",
    "src/pferi/data/review_page.py",
    "src/pferi/data/core.py",
    "src/pferi/risk_preparation.py",
    "src/pferi/io.py",
    "scripts/prepare_review.py",
)
_WITNESS_IMAGE_STATES = ("YES", "NO", "UNKNOWN")
_WITNESS_ADMISSIBILITY_STATES = ("ADMISSIBLE", "NOT_ADMISSIBLE", "UNRESOLVED")
_WITNESS_DETAIL_STATES = (*_WITNESS_IMAGE_STATES, "NOT_APPLICABLE")
_WITNESS_DELIVERY_STATES = ("PENDING", "DELIVERED", "FAILED")
_WITNESS_EXTENT_KINDS = ("CONDITIONAL", "STRUCTURAL_OPPOSITE_SIDE", "NOT_APPLICABLE")


def _witness_review_timestamp(value, where, *, optional=False):
    if optional and value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError(f"{where} must be an offset-aware ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{where} must be an offset-aware ISO timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{where} must be an offset-aware ISO timestamp")
    return parsed


def _witness_review_number(value, where, *, optional=False):
    if optional and value in (None, ""):
        return None
    number = _finite_number(value, where)
    if number < 0:
        raise ValueError(f"{where} must be nonnegative")
    return float(number)


def _witness_review_raw_state(record, fields, lock_field="locked_at_utc"):
    if record[lock_field] not in (None, ""):
        return "LOCKED"
    if any(record[field] not in ("", None) for field in fields):
        return "UNLOCKED_DRAFT"
    if record.get("delivery_failed") or record.get("delivery_state", "PENDING") != "PENDING":
        return "UNLOCKED_DRAFT"
    return "UNTOUCHED"


def _witness_review_image_issues(record, packet_image, lock_time, phase_time, started, ended):
    if lock_time is None:
        return []
    issues = []
    notes = (record["anatomical_support"], record["boundary_limits"], record["uncertainty"])
    if record["visibility"] == "NOT_ASSESSED":
        valid = (record["admissibility"] == "UNRESOLVED"
                 and record["detail"] == "NOT_APPLICABLE"
                 and all(note.strip() for note in notes)
                 and record["prior_exposure"] in ("NO_RECALL", "RECALL", "UNCERTAIN"))
    else:
        valid = (
            not record["delivery_failed"]
            and record["delivery_state"] == "DELIVERED"
            and record["prior_exposure"] in ("NO_RECALL", "RECALL", "UNCERTAIN")
            and record["admissibility"] in _WITNESS_ADMISSIBILITY_STATES
            and record["visibility"] in _WITNESS_IMAGE_STATES
            and (packet_image["region"] is not None or record["admissibility"] == "UNRESOLVED")
            and (record["detail"] in _WITNESS_IMAGE_STATES
                 if record["visibility"] == "YES" and record["admissibility"] == "ADMISSIBLE"
                 else record["detail"] == "NOT_APPLICABLE")
            and all(note.strip() for note in notes)
        )
    if not valid:
        issues.append("IMAGE_LOCK_RULES_NOT_MET")
    if phase_time is not None and lock_time > phase_time:
        issues.append("IMAGE_LOCK_NOT_BEFORE_PAIR_PHASE")
    if started is not None and lock_time < started:
        issues.append("IMAGE_LOCK_PRECEDES_SESSION")
    if ended is not None and lock_time > ended:
        issues.append("IMAGE_LOCK_FOLLOWS_SESSION")
    return issues


def _witness_review_pair_kind(record, packet_case, mapped_images):
    image_a, image_b = mapped_images[packet_case["image_a"]], mapped_images[packet_case["image_b"]]
    if record["delivery_failed"] or image_a["delivery_failed"] or image_b["delivery_failed"]:
        return "NOT_APPLICABLE"
    if record["same_side"] == "NO":
        return "STRUCTURAL_OPPOSITE_SIDE"
    if (record["same_side"] == "YES"
            and image_a["visibility"] == image_b["visibility"] == "YES"
            and image_a["admissibility"] == image_b["admissibility"] == "ADMISSIBLE"):
        return "CONDITIONAL"
    return "NOT_APPLICABLE"


def _witness_review_pair_issues(record, expected_kind, failed, phase_time, started, ended, lock_time):
    if lock_time is None:
        return []
    valid_side = record["same_side"] == "NOT_ASSESSED" if failed else record["same_side"] in (
        "YES", "NO", "UNKNOWN", "NOT_ASSESSED",
    )
    valid_extent = (
        record["common_extent"] == "NO" if expected_kind == "STRUCTURAL_OPPOSITE_SIDE"
        else record["common_extent"] in _WITNESS_IMAGE_STATES if expected_kind == "CONDITIONAL"
        else record["common_extent"] == "NOT_APPLICABLE"
    )
    issues = []
    if not (valid_side and valid_extent and all(
        record[field].strip() for field in ("side_basis", "anatomical_witness", "mapping_uncertainty")
    )):
        issues.append("PAIR_LOCK_RULES_NOT_MET")
    if record["extent_kind"] != expected_kind:
        issues.append("PAIR_EXTENT_KIND_MISMATCH")
    if phase_time is None or lock_time < phase_time:
        issues.append("PAIR_LOCK_PRECEDES_PAIR_PHASE")
    if started is not None and lock_time < started:
        issues.append("PAIR_LOCK_PRECEDES_SESSION")
    if ended is not None and lock_time > ended:
        issues.append("PAIR_LOCK_FOLLOWS_SESSION")
    return issues


def _verified_witness_review_source(preparation_folder):
    """Verify the completed review stage and inherited sealed collection bindings."""
    from pferi.data.review_materials import _resource_path
    from pferi.risk_preparation import _assert_manifest_current, _canonical_hash

    folder = Path(preparation_folder)
    if folder.is_symlink():
        raise ValueError("witness review preparation may not be a symbolic link")
    folder = folder.resolve(strict=True)
    if not folder.is_dir() or folder.name != "review":
        raise ValueError("witness review preparation must be the review stage folder")
    run_root, run_path = folder.parent, folder.parent / "run.json"
    run, run_sha256 = _read_json(run_path)
    if not isinstance(run, dict):
        raise ValueError("witness review run receipt must be an object")
    if (run.get("schema_version") != "pferi.reference_witness_run.1"
            or run.get("pipeline_version") != "pferi.reference_witness.1"
            or run.get("stage") != "review" or run.get("status") != "COMPLETED"
            or not isinstance(run.get("output_directory"), str)
            or Path(run["output_directory"]).resolve() != run_root
            or folder != run_root / "review"):
        raise ValueError("witness collection requires the completed reference-witness review run")

    input_manifest = run.get("input_manifest")
    implementation = run.get("implementation_bindings")
    if (not isinstance(input_manifest, dict)
            or set(input_manifest) != {"resources_config", "collection.json", "exports/assessor_a.json", "exports/assessor_b.json"}
            or run.get("input_manifest_sha256") != _canonical_hash(input_manifest)):
        raise ValueError("witness review input manifest is incomplete or its fingerprint does not match")
    if (not isinstance(implementation, dict) or not implementation
            or run.get("implementation_sha256") != _canonical_hash(implementation)):
        raise ValueError("witness review historical implementation fingerprint does not match")
    for name, digest in implementation.items():
        if (not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("witness review historical implementation bindings are invalid")
    _assert_manifest_current(input_manifest)
    config_binding = input_manifest["resources_config"]
    if run.get("config_sha256") != config_binding.get("sha256"):
        raise ValueError("witness review config fingerprint differs from its input manifest")

    artifacts = run.get("artifacts_sha256")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("witness review run is missing its published artifact hashes")
    actual_artifacts = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"witness review source contains a symbolic link: {path}")
        if path.is_file():
            actual_artifacts[path.relative_to(run_root).as_posix()] = sha256_file(path)
    if (any(not isinstance(name, str) or not name.startswith("review/") for name in artifacts)
            or actual_artifacts != artifacts):
        raise ValueError("witness review published artifacts are missing, changed, or outside review/**")
    if "review/private/preparation.json" not in artifacts:
        raise ValueError("witness review run does not bind its private preparation receipt")

    preparation_path = folder / "private" / "preparation.json"
    preparation, preparation_sha256 = _read_json(preparation_path)
    if not isinstance(preparation, dict):
        raise ValueError("witness review preparation receipt must be an object")
    _object(preparation, {
        "schema_version", "status", "phase", "collection", "pipeline_version", "git_commit",
        "generated_at_utc", "config_sha256", "input_manifest_sha256", "implementation_sha256",
        "packets", "image_count", "pair_count", "peer_answers_included", "model_calls",
        "training_targets_created", "anatomical_reference_status",
    }, "witness review preparation")
    if (preparation["schema_version"] != "pferi.witness_review_preparation.1"
            or preparation["status"] != "PREPARED"
            or preparation["phase"] != "INDEPENDENT_IMAGE_THEN_PAIR_REVIEW"
            or preparation["pipeline_version"] != run["pipeline_version"]
            or preparation["config_sha256"] != run["config_sha256"]
            or preparation["git_commit"] != run.get("git_commit")
            or preparation["input_manifest_sha256"] != run["input_manifest_sha256"]
            or preparation["implementation_sha256"] != run["implementation_sha256"]
            or preparation["peer_answers_included"] is not False
            or preparation["model_calls"] != 0
            or preparation["training_targets_created"] != 0
            or preparation["anatomical_reference_status"] != "AWAITING_INDEPENDENT_REVIEW"):
        raise ValueError("witness review preparation disagrees with its completed run")

    collection_binding = preparation["collection"]
    _object(collection_binding, {"path", "sha256"}, "witness review source collection")
    source_collection_path = Path(collection_binding["path"]).resolve(strict=True)
    source_collection_input = input_manifest["collection.json"]
    if (str(source_collection_path) != source_collection_input.get("path")
            or collection_binding["sha256"] != source_collection_input.get("sha256")
            or sha256_file(source_collection_path) != collection_binding["sha256"]):
        raise ValueError("witness review source collection differs from its formal input manifest")
    from pferi.data.review_answers import load_witness_region_collection

    source_collection = load_witness_region_collection(source_collection_path.parent)
    if (source_collection["config_sha256"] != run["config_sha256"]
            or preparation["image_count"] != len(source_collection["records"])
            or preparation["pair_count"] != len({record["pair_id"] for record in source_collection["records"]})):
        raise ValueError("witness review counts differ from the exact sealed source collection")
    for assessor in ("assessor_a", "assessor_b"):
        export_binding = input_manifest[f"exports/{assessor}.json"]
        source_assessor = source_collection["assessors"][assessor]
        if (export_binding.get("sha256") != source_assessor["export_sha256"]
                or Path(export_binding["path"]).resolve()
                != (source_collection_path.parent / source_assessor["export_path"]).resolve()):
            raise ValueError(f"witness review {assessor} source export differs from the sealed region collection")

    config_path = Path(config_binding["path"]).resolve(strict=True)
    config = load_config(config_path)
    repository_root = Path(__file__).resolve().parents[3]
    paths = config["paths"]
    image_root = _resource_path(repository_root, paths["image_root"], "image_root")
    model_cache = _resource_path(repository_root, paths["model_cache"], "model_cache") if paths.get("model_cache") else None
    return {
        "folder": folder, "root": run_root, "run_path": run_path, "run": run,
        "run_sha256": run_sha256, "artifacts": artifacts, "input_manifest": input_manifest,
        "preparation_path": preparation_path, "preparation": preparation,
        "preparation_sha256": preparation_sha256, "source_collection_path": source_collection_path,
        "source_collection": source_collection, "config_path": config_path,
        "image_root": image_root, "model_cache": model_cache, "repository_root": repository_root,
    }


def _witness_review_packets(source):
    from pferi.data.review_page import render_witness_review_page

    collection = source["source_collection"]
    records = {record["item_id"]: record for record in collection["records"]}
    if len(records) != len(collection["records"]):
        raise ValueError("sealed source collection has duplicate or missing image IDs")
    pair_roles = Counter((record["pair_id"], record["canonical_role"]) for record in collection["records"])
    if (len(records) != 2 * len({record["pair_id"] for record in collection["records"]})
            or any(pair_roles[(pair, role)] != 1 for pair in {record["pair_id"] for record in collection["records"]}
                   for role in ("a", "b"))):
        raise ValueError("sealed source collection must bind each pair's canonical a/b image exactly once")

    preparation = source["preparation"]
    receipt_packets = preparation["packets"]
    if not isinstance(receipt_packets, dict) or set(receipt_packets) != {"assessor_a", "assessor_b"}:
        raise ValueError("witness review preparation is missing its exact assessor packet mappings")
    seen_items, seen_cases, packets = set(), set(), {}
    for assessor in ("assessor_a", "assessor_b"):
        packet_path = source["folder"] / assessor / "packet.json"
        packet, packet_sha256 = _read_json(packet_path)
        render_witness_review_page(packet)
        binding = receipt_packets[assessor]
        _object(binding, {"packet_id", "image_map", "case_map", "previous_seconds", "time_limit_seconds"},
                f"{assessor} witness review packet binding")
        source_assessor = collection["assessors"][assessor]
        if (binding["packet_id"] != packet["packet_id"] or packet["assessor_id"] != assessor
                or packet["collection_sha256"] != source["run"]["input_manifest"]["collection.json"]["sha256"]
                or packet["previous_seconds"] != source_assessor["total_assessor_seconds"]
                or binding["previous_seconds"] != packet["previous_seconds"]
                or binding["time_limit_seconds"] != packet["time_limit_seconds"]
                or packet["previous_seconds"] + packet["time_limit_seconds"] != 2700):
            raise ValueError(f"{assessor} witness review packet differs from its sealed preparation")
        if (len(packet["images"]) != len(records) or len(packet["cases"]) != len(pair_roles) // 2
                or set(binding["image_map"]) != {image["item_id"] for image in packet["images"]}
                or set(binding["case_map"]) != {case["case_id"] for case in packet["cases"]}):
            raise ValueError(f"{assessor} witness packet IDs do not exactly match its private mapping")
        image_by_id = {image["item_id"]: image for image in packet["images"]}
        mapped_by_id = {}
        for item_id, image in image_by_id.items():
            if item_id in seen_items:
                raise ValueError("witness review image IDs must be unique across both packets")
            seen_items.add(item_id)
            image_binding = binding["image_map"][item_id]
            _object(image_binding, {
                "collection_item_id", "pair_id", "canonical_role", "source_asset", "proposal_available",
            }, f"{assessor} witness image mapping {item_id}")
            collection_record = records.get(image_binding["collection_item_id"])
            if collection_record is None or image_binding["collection_item_id"] in mapped_by_id:
                raise ValueError(f"{assessor} witness image mapping is missing or duplicated")
            region = collection_record["region"] if collection_record["usable_for_review"] else None
            if (image_binding["pair_id"] != collection_record["pair_id"]
                    or image_binding["canonical_role"] != collection_record["canonical_role"]
                    or image_binding["proposal_available"] is not collection_record["usable_for_review"]
                    or image_binding["source_asset"] != collection_record["source_asset"]
                    or image["region"] != region
                    or image["width"] != collection_record["source_asset"]["width"]
                    or image["height"] != collection_record["source_asset"]["height"]):
                raise ValueError(f"{assessor} witness packet changed a frozen region or source asset")
            mapped_by_id[image_binding["collection_item_id"]] = item_id
            asset_path = source_path(image["asset"])
            artifact_name = f"review/{assessor}/{asset_path}"
            if artifact_name not in source["artifacts"]:
                raise ValueError(f"{assessor} witness packet image is not bound by the completed run")
            if sha256_file(source["folder"] / assessor / asset_path) != collection_record["source_asset"]["sha256"]:
                raise ValueError(f"{assessor} witness packet pixels differ from the sealed source asset")
        case_by_id = {case["case_id"]: case for case in packet["cases"]}
        mapped_pairs = {}
        for case_index, case in enumerate(packet["cases"], 1):
            case_id = case["case_id"]
            if case_id in seen_cases:
                raise ValueError("witness review case IDs must be unique across both packets")
            seen_cases.add(case_id)
            case_binding = binding["case_map"][case_id]
            _object(case_binding, {"pair_id", "display_a", "display_b"}, f"{assessor} case mapping {case_id}")
            image_a, image_b = binding["image_map"][case["image_a"]], binding["image_map"][case["image_b"]]
            if (image_a["pair_id"] != case_binding["pair_id"]
                    or image_b["pair_id"] != case_binding["pair_id"]
                    or {image_a["canonical_role"], image_b["canonical_role"]} != {"a", "b"}
                    or case_binding["display_a"] != image_a["canonical_role"]
                    or case_binding["display_b"] != image_b["canonical_role"]
                    or case_binding["pair_id"] in mapped_pairs):
                raise ValueError(f"{assessor} witness case mapping changed its canonical pair order")
            mapped_pairs[case_binding["pair_id"]] = {
                "case_id": case_id, "display_index": case_index,
                "display_a": case_binding["display_a"], "display_b": case_binding["display_b"],
                "image_a_item_id": case["image_a"], "image_b_item_id": case["image_b"],
            }
        if (set(mapped_by_id) != set(records)
                or set(mapped_pairs) != {record["pair_id"] for record in collection["records"]}):
            raise ValueError(f"{assessor} witness packet does not cover every canonical image and pair exactly once")
        for name in (f"review/{assessor}/packet.json", f"review/{assessor}/index.html"):
            if name not in source["artifacts"]:
                raise ValueError(f"{assessor} witness public packet artifact is not bound: {name}")
        packets[assessor] = {
            "packet": packet, "packet_sha256": packet_sha256, "binding": binding,
            "images": image_by_id, "cases": case_by_id, "mapped_images": mapped_by_id,
            "mapped_pairs": mapped_pairs,
            "mapped_pairs_by_case": {
                row["case_id"]: row for row in mapped_pairs.values()
            },
        }
    return packets


def _validated_witness_review_export(record, packet_data):
    packet = packet_data["packet"]
    _object(record, {
        "schema_version", "packet_id", "assessor_id", "collection_sha256", "started_at_utc",
        "ended_at_utc", "previous_assessor_seconds", "additional_setup_seconds", "session_wall_seconds",
        "total_assessor_seconds", "pair_phase_started_at_utc", "images", "pairs", "delivery_events",
    }, "witness review answers")
    for field, expected in (
        ("schema_version", WITNESS_REVIEW_ANSWER_SCHEMA), ("packet_id", packet["packet_id"]),
        ("assessor_id", packet["assessor_id"]), ("collection_sha256", packet["collection_sha256"]),
    ):
        if record[field] != expected:
            raise ValueError(f"witness review answer {field} does not match its exact packet")

    previous = _witness_review_number(record["previous_assessor_seconds"], "previous_assessor_seconds")
    if abs(previous - packet["previous_seconds"]) > 0.001000001:
        raise ValueError("previous_assessor_seconds differs from the packet allowance carry-forward")
    times = {
        key: _witness_review_number(record[key], key, optional=True)
        for key in ("additional_setup_seconds", "session_wall_seconds", "total_assessor_seconds")
    }
    started = _witness_review_timestamp(record["started_at_utc"], "started_at_utc", optional=True)
    ended = _witness_review_timestamp(record["ended_at_utc"], "ended_at_utc", optional=True)
    phase = _witness_review_timestamp(record["pair_phase_started_at_utc"], "pair_phase_started_at_utc", optional=True)
    if started is not None and ended is not None and ended < started:
        raise ValueError("ended_at_utc precedes started_at_utc")
    if phase is not None and started is not None and phase < started:
        raise ValueError("pair_phase_started_at_utc precedes started_at_utc")
    if phase is not None and ended is not None and phase > ended:
        raise ValueError("pair_phase_started_at_utc follows ended_at_utc")
    if times["session_wall_seconds"] is not None and times["additional_setup_seconds"] is not None and times["total_assessor_seconds"] is not None:
        if abs(times["total_assessor_seconds"] - (previous + times["additional_setup_seconds"]
                                                   + times["session_wall_seconds"])) > 0.001000001:
            raise ValueError("total_assessor_seconds does not equal previous plus setup plus session time")
    if started is not None and ended is not None and times["session_wall_seconds"] is not None:
        elapsed = (ended - started).total_seconds()
        if abs(times["session_wall_seconds"] - elapsed) > 0.001000001:
            raise ValueError("session_wall_seconds does not match the timestamps to millisecond precision")
    timing_complete = all(value is not None for value in (
        started, ended, times["additional_setup_seconds"], times["session_wall_seconds"],
        times["total_assessor_seconds"],
    ))

    image_rows = {}
    for index, item in enumerate(_list(record["images"], "witness review images")):
        where = f"witness review images[{index}]"
        _object(item, {
            "item_id", "region", "prior_exposure", "admissibility", "visibility", "detail",
            "anatomical_support", "boundary_limits", "uncertainty", "delivery_failed", "delivery_state",
            "locked_at_utc",
        }, where)
        item_id = _identifier(item["item_id"], f"{where}.item_id")
        packet_image = packet_data["images"].get(item_id)
        if packet_image is None or item_id in image_rows:
            raise ValueError("witness review answer has an unknown or duplicate item_id")
        if json.dumps(item["region"], sort_keys=True, allow_nan=False) != json.dumps(
            packet_image["region"], sort_keys=True, allow_nan=False,
        ):
            raise ValueError(f"witness review image {item_id} changed its frozen region coordinates")
        for field, allowed in (
            ("prior_exposure", ("NO_RECALL", "RECALL", "UNCERTAIN")),
            ("admissibility", _WITNESS_ADMISSIBILITY_STATES),
            ("visibility", (*_WITNESS_IMAGE_STATES, "NOT_ASSESSED")),
            ("detail", _WITNESS_DETAIL_STATES),
        ):
            if not isinstance(item[field], str) or item[field] not in ("", *allowed):
                raise ValueError(f"{where}.{field} is invalid")
        for field in ("anatomical_support", "boundary_limits", "uncertainty"):
            if not isinstance(item[field], str):
                raise ValueError(f"{where}.{field} must be text")
        if type(item["delivery_failed"]) is not bool or item["delivery_state"] not in _WITNESS_DELIVERY_STATES:
            raise ValueError(f"{where} delivery state is invalid")
        lock_time = _witness_review_timestamp(item["locked_at_utc"], f"{where}.locked_at_utc", optional=True)
        mapped = copy.deepcopy(item)
        mapped["raw_state"] = _witness_review_raw_state(item, (
            "prior_exposure", "admissibility", "visibility", "detail", "anatomical_support",
            "boundary_limits", "uncertainty",
        ))
        mapped["mechanical_issues"] = _witness_review_image_issues(item, packet_image, lock_time, phase, started, ended)
        mapped["qualification_pending"] = True
        image_rows[item_id] = mapped
    if set(image_rows) != set(packet_data["images"]):
        raise ValueError("witness review image item_ids do not exactly match its packet")

    pair_rows = {}
    for index, item in enumerate(_list(record["pairs"], "witness review pairs")):
        where = f"witness review pairs[{index}]"
        _object(item, {
            "case_id", "same_side", "side_basis", "common_extent", "anatomical_witness",
            "mapping_uncertainty", "extent_kind", "delivery_failed", "locked_at_utc",
        }, where)
        case_id = _identifier(item["case_id"], f"{where}.case_id")
        packet_case = packet_data["cases"].get(case_id)
        if packet_case is None or case_id in pair_rows:
            raise ValueError("witness review answer has an unknown or duplicate case_id")
        for field, allowed in (
            ("same_side", ("YES", "NO", "UNKNOWN", "NOT_ASSESSED")),
            ("common_extent", (*_WITNESS_IMAGE_STATES, "NOT_APPLICABLE")),
        ):
            if not isinstance(item[field], str) or item[field] not in ("", *allowed):
                raise ValueError(f"{where}.{field} is invalid")
        for field in ("side_basis", "anatomical_witness", "mapping_uncertainty"):
            if not isinstance(item[field], str):
                raise ValueError(f"{where}.{field} must be text")
        if item["extent_kind"] is not None and item["extent_kind"] not in _WITNESS_EXTENT_KINDS:
            raise ValueError(f"{where}.extent_kind is invalid")
        if type(item["delivery_failed"]) is not bool:
            raise ValueError(f"{where}.delivery_failed must be a boolean")
        lock_time = _witness_review_timestamp(item["locked_at_utc"], f"{where}.locked_at_utc", optional=True)
        expected_kind = _witness_review_pair_kind(item, packet_case, image_rows)
        mapped = copy.deepcopy(item)
        mapped["raw_state"] = _witness_review_raw_state(item, (
            "same_side", "side_basis", "common_extent", "anatomical_witness", "mapping_uncertainty",
        ))
        failed = (item["delivery_failed"]
                  or image_rows[packet_case["image_a"]]["delivery_failed"]
                  or image_rows[packet_case["image_b"]]["delivery_failed"])
        mapped["mechanical_issues"] = _witness_review_pair_issues(
            item, expected_kind, failed, phase, started, ended, lock_time,
        )
        mapped["qualification_pending"] = True
        pair_rows[case_id] = mapped
    if set(pair_rows) != set(packet_data["cases"]):
        raise ValueError("witness review case_ids do not exactly match its packet")

    delivery_events = []
    for index, event in enumerate(_list(record["delivery_events"], "witness review delivery_events")):
        where = f"witness review delivery_events[{index}]"
        _object(event, {"item_id", "case_id", "observed_at_utc"}, where)
        item_id = _identifier(event["item_id"], f"{where}.item_id")
        if item_id not in packet_data["images"]:
            raise ValueError(f"{where}.item_id is not in the assigned packet")
        case_id = event["case_id"]
        if case_id is not None:
            if (not isinstance(case_id, str) or case_id not in packet_data["cases"]
                    or item_id not in {packet_data["cases"][case_id]["image_a"], packet_data["cases"][case_id]["image_b"]}):
                raise ValueError(f"{where}.case_id does not bind its displayed image")
        _witness_review_timestamp(event["observed_at_utc"], f"{where}.observed_at_utc")
        delivery_events.append(copy.deepcopy(event))

    budget_status = (
        "NOT_RECORDED" if times["total_assessor_seconds"] is None
        else "OVER_BUDGET" if times["total_assessor_seconds"] > 2700
        else "WITHIN_ORIGINAL_ALLOWANCE"
    )
    return {
        "record": record, "images": image_rows, "pairs": pair_rows, "delivery_events": delivery_events,
        "started": record["started_at_utc"], "ended": record["ended_at_utc"],
        "pair_phase_started": record["pair_phase_started_at_utc"],
        "previous_assessor_seconds": previous, **times,
        "timing_status": "RECORDED" if timing_complete else "PARTIAL_OR_UNTIMED",
        "budget_status": budget_status,
    }


def _witness_review_collection_record(source, parsed, implementation_bindings, git_commit, generated_at):
    from pferi.risk_preparation import _canonical_hash

    input_manifest = copy.deepcopy(source["input_manifest"])
    input_manifest["review_run"] = {"path": str(source["run_path"].resolve()), "sha256": source["run_sha256"]}
    input_manifest["review_preparation"] = {
        "path": str(source["preparation_path"].resolve()), "sha256": source["preparation_sha256"],
    }
    for name, binding in source["source_collection"]["input_manifest"].items():
        input_manifest[f"source_collection_input:{name}"] = binding
    collection_run_root = Path(source["source_collection"]["source_run"]["path"]).parent
    input_manifest["source_collection_run"] = source["source_collection"]["source_run"]
    input_manifest["source_collection_preparation"] = source["source_collection"]["source_preparation"]
    for name, digest in source["source_collection"]["source_artifacts_sha256"].items():
        input_manifest[f"source_collection_artifact:{name}"] = {
            "path": str(collection_run_root / name), "sha256": digest,
        }
    for name, digest in source["artifacts"].items():
        input_manifest[f"review_artifact:{name}"] = {
            "path": str(source["root"] / name), "sha256": digest,
        }
    for assessor in ("assessor_a", "assessor_b"):
        input_manifest[f"original_export_{assessor}"] = {
            "path": parsed[assessor]["source_path"], "sha256": parsed[assessor]["sha256"],
        }
    for record in source["source_collection"]["records"]:
        asset_path = Path(source["source_collection"]["preparation_folder"]) / source_path(
            record["source_asset"]["path"],
        )
        input_manifest[f"source_collection_asset:{record['item_id']}"] = {
            "path": str(asset_path), "sha256": record["source_asset"]["sha256"],
        }

    mapped_images, mapped_pairs, assessors, delivery_events = {}, {}, {}, []
    source_records = {record["item_id"]: record for record in source["source_collection"]["records"]}
    for assessor in ("assessor_a", "assessor_b"):
        packet_data, answers = source["packets"][assessor], parsed[assessor]
        mapped_images[assessor] = {}
        for item_id, observation in packet_data["images"].items():
            binding = packet_data["binding"]["image_map"][item_id]
            collection_item_id = binding["collection_item_id"]
            row = copy.deepcopy(answers["images"][item_id])
            row.update({
                "item_id": item_id, "collection_item_id": collection_item_id,
                "pair_id": binding["pair_id"], "canonical_role": binding["canonical_role"],
                "source_region": source_records[collection_item_id]["region"],
            })
            mapped_images[assessor][collection_item_id] = row
        mapped_pairs[assessor] = {}
        for case_id, packet_case in packet_data["cases"].items():
            maprow = packet_data["mapped_pairs_by_case"][case_id]
            case_answer = copy.deepcopy(answers["pairs"][case_id])
            pair_id = packet_data["binding"]["case_map"][case_id]["pair_id"]
            case_answer.update({
                "case_id": case_id, "pair_id": pair_id,
                "display_index": maprow["display_index"],
                "display_a": maprow["display_a"], "display_b": maprow["display_b"],
                "image_a_item_id": packet_case["image_a"], "image_b_item_id": packet_case["image_b"],
                "collection_item_a": packet_data["binding"]["image_map"][packet_case["image_a"]]["collection_item_id"],
                "collection_item_b": packet_data["binding"]["image_map"][packet_case["image_b"]]["collection_item_id"],
            })
            mapped_pairs[assessor][pair_id] = case_answer
        delivery_events.extend({
            "assessor_id": assessor, **copy.deepcopy(event),
            "collection_item_id": packet_data["binding"]["image_map"][event["item_id"]]["collection_item_id"],
            "pair_id": (packet_data["binding"]["case_map"][event["case_id"]]["pair_id"]
                        if event["case_id"] is not None else None),
        } for event in answers["delivery_events"])
        image_counts = Counter(row["raw_state"] for row in answers["images"].values())
        pair_counts = Counter(row["raw_state"] for row in answers["pairs"].values())
        assessors[assessor] = {
            "packet_id": packet_data["packet"]["packet_id"],
            "packet_path": f"{assessor}/packet.json",
            "packet_sha256": packet_data["packet_sha256"],
            "export_path": f"exports/{assessor}.json",
            "source_export_path": answers["source_path"], "export_sha256": answers["sha256"],
            "started_at_utc": answers["started"], "ended_at_utc": answers["ended"],
            "pair_phase_started_at_utc": answers["pair_phase_started"],
            "previous_assessor_seconds": answers["previous_assessor_seconds"],
            "additional_setup_seconds": answers["additional_setup_seconds"],
            "session_wall_seconds": answers["session_wall_seconds"],
            "total_assessor_seconds": answers["total_assessor_seconds"],
            "timing_status": answers["timing_status"], "budget_status": answers["budget_status"],
            "time_limit_seconds": packet_data["packet"]["time_limit_seconds"],
            "fresh_budget_seconds": None, "raw_image_state_counts": dict(image_counts),
            "raw_pair_state_counts": dict(pair_counts),
            "locked_image_count": image_counts["LOCKED"], "locked_pair_count": pair_counts["LOCKED"],
            "completed_image_count": sum(row["raw_state"] == "LOCKED" and not row["mechanical_issues"]
                                          for row in answers["images"].values()),
            "completed_pair_count": sum(row["raw_state"] == "LOCKED" and not row["mechanical_issues"]
                                         for row in answers["pairs"].values()),
        }
    return {
        "schema_version": WITNESS_REVIEW_COLLECTION_SCHEMA,
        "pipeline_version": "pferi.reference_witness_review_collection.1",
        "generated_at_utc": generated_at, "git_commit": git_commit,
        "config_sha256": source["run"]["config_sha256"],
        "implementation_bindings": implementation_bindings,
        "implementation_sha256": _canonical_hash(implementation_bindings),
        "source_run": {"path": str(source["run_path"].resolve()), "sha256": source["run_sha256"]},
        "source_preparation": {
            "path": str(source["preparation_path"].resolve()), "sha256": source["preparation_sha256"],
        },
        "source_collection": {
            "path": str(source["source_collection_path"].resolve()),
            "sha256": source["run"]["input_manifest"]["collection.json"]["sha256"],
            "preparation_folder": source["source_collection"]["preparation_folder"],
        },
        "source_run_implementation_bindings": source["run"]["implementation_bindings"],
        "source_run_implementation_sha256": source["run"]["implementation_sha256"],
        "source_run_input_manifest_sha256": source["run"]["input_manifest_sha256"],
        "source_artifacts_sha256": source["artifacts"],
        "input_manifest": input_manifest, "input_manifest_sha256": _canonical_hash(input_manifest),
        "assessors": assessors, "mapped_images": mapped_images, "mapped_pairs": mapped_pairs,
        "delivery_events": delivery_events, "automatic_adjudication": False,
        "qualified_targets_created": False, "qualification_status": "PENDING_HUMAN_JOINT_CHECK",
        "joint_resolution_status": "PENDING", "joint_time_ceiling_seconds": 900,
    }


def _summarize_witness_review_collection(collection, collection_sha256):
    def counts(rows, field):
        return dict(Counter(row[field] if row[field] not in ("", None) else "NOT_RECORDED" for row in rows.values()))

    assessors, image_agreement, pair_agreement = {}, {}, {}
    for assessor in ("assessor_a", "assessor_b"):
        images, pairs = collection["mapped_images"][assessor], collection["mapped_pairs"][assessor]
        assessors[assessor] = {
            **{key: value for key, value in collection["assessors"][assessor].items()
               if key not in {"raw_image_state_counts", "raw_pair_state_counts"}},
            "image_raw_state_counts": {
                "observation": counts(images, "raw_state"),
                "region_admissibility": counts(images, "admissibility"),
                "visibility": counts(images, "visibility"), "detail": counts(images, "detail"),
                "delivery_state": counts(images, "delivery_state"),
            },
            "pair_raw_state_counts": {
                "observation": counts(pairs, "raw_state"), "same_side": counts(pairs, "same_side"),
                "common_extent": counts(pairs, "common_extent"), "extent_kind": counts(pairs, "extent_kind"),
            },
            "conditional_no_count": sum(row["common_extent"] == "NO" and row["extent_kind"] == "CONDITIONAL"
                                         for row in pairs.values()),
            "structural_opposite_side_no_count": sum(
                row["common_extent"] == "NO" and row["extent_kind"] == "STRUCTURAL_OPPOSITE_SIDE"
                for row in pairs.values()),
        }

    def compare(left, right, ids, fields):
        output = {}
        for identifier in sorted(ids):
            by_field, differences = {}, 0
            for field in fields:
                a, b = left[identifier][field], right[identifier][field]
                if a in ("", None) or b in ("", None):
                    status = "NOT_COMPARABLE"
                elif a == b:
                    status = "AGREEMENT"
                else:
                    status, differences = "DISAGREEMENT", differences + 1
                by_field[field] = {"assessor_a": a, "assessor_b": b, "status": status}
            output[identifier] = {
                "fields": by_field,
                "status": ("DISAGREEMENT" if differences else
                           "AGREEMENT" if all(item["status"] == "AGREEMENT" for item in by_field.values())
                           else "PARTIAL"),
            }
        return output

    image_ids = set(collection["mapped_images"]["assessor_a"])
    pair_ids = set(collection["mapped_pairs"]["assessor_a"])
    image_agreement = compare(
        collection["mapped_images"]["assessor_a"], collection["mapped_images"]["assessor_b"],
        image_ids, ("admissibility", "visibility", "detail"),
    )
    pair_agreement = compare(
        collection["mapped_pairs"]["assessor_a"], collection["mapped_pairs"]["assessor_b"],
        pair_ids, ("same_side", "common_extent", "extent_kind"),
    )
    totals = [collection["assessors"][person]["total_assessor_seconds"]
              for person in ("assessor_a", "assessor_b")]
    known_totals = [value for value in totals if value is not None]
    return {
        "schema_version": WITNESS_REVIEW_REPORT_SCHEMA, "collection_sha256": collection_sha256,
        "status": "COLLECTED", "qualification_status": "PENDING_HUMAN_JOINT_CHECK",
        "joint_resolution_status": "PENDING", "automatic_adjudication": False,
        "qualified_targets_created": False,
        "counts": {"unique_fixed_images": len(image_ids), "nominated_pairs": len(pair_ids),
                   "assessors": 2, "delivery_events": len(collection["delivery_events"])},
        "assessors": assessors,
        "mapped_agreement": {"images": image_agreement, "pairs": pair_agreement},
        "cumulative_person_time_seconds": {
            "total_assessor_seconds": sum(totals) if all(value is not None for value in totals) else None,
            "known_total_assessor_seconds": sum(known_totals),
            "recorded_assessor_count": len(known_totals),
        },
        "joint_time": {"status": "PENDING", "actual_seconds": None, "ceiling_seconds": 900},
        "limitations": [
            "Mapped values and agreement are descriptive only; anatomical qualification remains pending a human joint check.",
            "Original text and labels are preserved; rationale-label consistency is not machine-classified.",
            "Structural opposite-side NO is separate from conditional extent NO.",
        ],
    }


def _witness_review_image_assets(source):
    import base64

    collection = source["source_collection"]
    assets = {}
    for record in collection["records"]:
        path = Path(collection["preparation_folder"]) / source_path(record["source_asset"]["path"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["source_asset"]["sha256"]:
            raise ValueError(f"witness frozen source asset changed: {path}")
        assets[record["item_id"]] = {
            "data_url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
            "region": copy.deepcopy(record["region"] if record["usable_for_review"] else None),
            "pair_id": record["pair_id"], "canonical_role": record["canonical_role"],
        }
    return assets


def collect_witness_review_answers(preparation_folder, answer_paths, output_folder):
    """Seal the two original independent-review exports and derive a descriptive report."""
    from pferi.data.review_materials import _check_output_path
    from pferi.risk_preparation import _assert_manifest_current, _canonical_hash, _git_commit

    source = _verified_witness_review_source(preparation_folder)
    target = _check_output_path(Path(output_folder), {
        "repository_root": source["repository_root"], "image_root": source["image_root"],
        "model_cache": source["model_cache"],
    })
    if target == source["root"] or source["root"] in target.parents:
        raise ValueError("witness review collection output may not be inside its source run")
    for protected in (
        source["source_collection_path"].parent,
        Path(source["source_collection"]["source_run"]["path"]).parent,
    ):
        protected = protected.resolve()
        if target == protected or protected in target.parents:
            raise ValueError(f"witness review collection output may not be inside protected source tree {protected}")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"witness review collection output already exists: {target}")
    source["packets"] = _witness_review_packets(source)

    answer_paths = list(answer_paths)
    if len(answer_paths) != 2:
        raise ValueError("witness review collection requires both assessor exports")
    parsed, seen = {}, set()
    for answer_path in answer_paths:
        original = Path(answer_path).resolve(strict=True)
        record, digest = _read_json(original)
        raw = original.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"witness review answer changed while reading: {original}")
        assessor = record.get("assessor_id") if isinstance(record, dict) else None
        if assessor not in source["packets"] or assessor in seen:
            raise ValueError("provide one original witness review export from each distinct assessor")
        validated = _validated_witness_review_export(record, source["packets"][assessor])
        seen.add(assessor)
        parsed[assessor] = {
            **validated, "sha256": digest, "bytes": raw, "source_path": str(original),
        }
    if seen != {"assessor_a", "assessor_b"}:
        raise ValueError("both witness review assessor exports are required")

    repository_root = source["repository_root"]
    implementation_bindings = {
        name: sha256_file(repository_root / name) for name in WITNESS_REVIEW_IMPLEMENTATION_FILES
    }
    generated_at = datetime.now(timezone.utc).isoformat()
    collection = _witness_review_collection_record(
        source, parsed, implementation_bindings, _git_commit(repository_root), generated_at,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        (staging / "exports").mkdir()
        for assessor in ("assessor_a", "assessor_b"):
            export_path = staging / "exports" / f"{assessor}.json"
            export_path.write_bytes(parsed[assessor]["bytes"])
            if sha256_file(export_path) != parsed[assessor]["sha256"]:
                raise ValueError("copied witness export differs from its original bytes")
        _atomic_write_json(collection, staging / "collection.json")
        stage_collection, collection_sha256 = _read_json(staging / "collection.json")
        report = _summarize_witness_review_collection(stage_collection, collection_sha256)
        _atomic_write_json(report, staging / "report.json")
        from pferi.data.review_page import render_witness_joint_summary

        (staging / "joint.html").write_text(
            render_witness_joint_summary(
                stage_collection, report, _witness_review_image_assets(source),
            ), encoding="utf-8",
        )
        for assessor in ("assessor_a", "assessor_b"):
            original = Path(parsed[assessor]["source_path"])
            if sha256_file(original) != parsed[assessor]["sha256"]:
                raise ValueError(f"witness review answer changed during collection: {original}")
        _assert_manifest_current(stage_collection["input_manifest"])
        for relative, digest in source["artifacts"].items():
            if sha256_file(source["root"] / relative) != digest:
                raise ValueError(f"witness review artifact changed during collection: {relative}")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"witness review collection output appeared during collection: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return collection
