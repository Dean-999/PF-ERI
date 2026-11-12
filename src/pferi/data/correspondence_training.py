"""Bound provider-point references for the cached-feature adapter comparison."""

import json
import os
import subprocess
import tempfile
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from .core import sha256_file
from .saved_fine_grid_comparison import _context
from .saved_point_comparison import DIRECTIONS, SOURCES, TARGETS, _bound, _native_points, digest
from ..saved_fine_grid_scoring import grid_cell
from ..saved_point_scoring import _affine_weights

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / "outputs/m2/correspondence_learning/plan.json"
PRESERVATION_PLAN = PLAN.parent / "preservation/plan.json"
BACKBONE_PLAN = PLAN.parent / "backbone/plan.json"
IMPLEMENTATION_ARCHIVE = PLAN.parent / "implementation.zip"
ORIGINAL_RUN_FOLDER = PLAN.parent / "run"
ORIGINAL_REPORT_PATH = ORIGINAL_RUN_FOLDER / "report.json"
ORIGINAL_PLAN_SHA256 = "bfb816d72147b5241e771ee351b6b9e9ef3c1a55f7def84e117aa820bb6d3df6"
ORIGINAL_RUN_SHA256 = "c1f6b2efd6ca2d153aba1598b70bb2670c506aea2bb1f6bdf336c94ee44078f4"
ORIGINAL_REPORT_SHA256 = "4611f34cd37177eef60e5a4b2c231271a50e9a081a804785b01073abb060d4bc"
IMPLEMENTATION_ARCHIVE_SHA256 = "20d4350e1440aa4e86d8ce3cedf2ac86712235914760bf683ff6066f25e7d94e"
LANDMARKS = ("nose", "throat", "withers", "tailbase")
CONFIG = {
    "feature_dim": 384, "bottleneck_dim": 96, "grid_shape": [32, 32],
    "reference_grid": [8, 8], "train_names": ["nose", "throat"],
    "check_names": ["withers", "tailbase"], "arms": ["linear", "bottleneck"],
    "seeds": [20261107, 20261108, 20261109], "epochs": 10,
    "optimizer": "AdamW", "learning_rate": 0.001, "weight_decay": 0.001,
    "temperature": 0.07, "device": "cpu", "dtype": "float64", "threads": 1,
    "fit_max_seconds": 600, "report_max_seconds": 120, "prepare_max_seconds": 120,
    "rss_limit_bytes": 4 * 1024**3, "output_limit_bytes": 1024**3,
    "parameter_counts": {"linear": 147840, "bottleneck": 74208},
    "target": "PROVIDER_NOMINAL_POINT_TRANSFER_GIVEN_SOURCE_QUERY",
    "admission": "ALL_SEEDS_ALL_SOURCES_DIRECTIONS_EXCEED_RAW_AND_LINEAR_NO_GROUP_REVERSAL_NO_ERROR_INCREASE",
}
FILES = (
    "src/pferi/correspondence_learning.py", "src/pferi/correspondence_objectives.py",
    "src/pferi/correspondence_training.py", "src/pferi/data/correspondence_training.py",
    "src/pferi/data/saved_fine_grid_comparison.py", "src/pferi/data/saved_point_comparison.py",
    "src/pferi/saved_fine_grid_scoring.py", "src/pferi/saved_point_scoring.py",
    "src/pferi/data/core.py", "src/pferi/risk_training.py", "scripts/train_correspondence.py",
)
PRESERVATION_FILES = (*FILES, "src/pferi/correspondence_distillation.py", "src/pferi/correspondence_archive.py")
PRESERVATION_CONFIG = {
    **deepcopy(CONFIG),
    "condition": "preservation",
    "admission": "ALL_SEEDS_ALL_SOURCES_DIRECTIONS_EXCEED_RAW_SELECTED_LINEAR_AND_BOTH_FROZEN_UNREGULARIZED_ARMS_NO_GROUP_REVERSAL_NO_ERROR_INCREASE",
    "coefficients": [0, 1, 10],
    "selection_seed": 20261107,
    "selection_folds": 3,
    "selection_fit_max_seconds": 240,
    "final_fit_max_seconds": 300,
    "comparison_arms": ["raw", "linear", "unregularized_linear", "unregularized_bottleneck"],
}
BACKBONE_FILES = (*PRESERVATION_FILES, "src/pferi/matcher.py", "src/pferi/mask_qa/qa.py",
                  "src/pferi/spatial_interface.py", "src/pferi/data/feature_cache.py")
BACKBONE_CONFIG = {
    **deepcopy(CONFIG), "condition": "backbone", "arms": ["bottleneck", "backbone"],
    "seeds": [20261107], "epochs": 5, "learning_rate": 0.0001, "weight_decay": 0.05,
    "dtype": "float32", "selection_folds": 3, "max_images_per_group": 4,
    "runtime_profile": "MACOS_ACCELERATE_CPU_SINGLE_THREAD",
    "cache_max_seconds": 600, "fit_max_seconds_by_arm": {"bottleneck": 300, "backbone": 900},
    "parameter_counts": {"bottleneck": 74208, "backbone": 3551232},
    "target": "PROVIDER_NOMINAL_OUT_OF_GROUP_FIT_POINT_TRANSFER",
    "reference_status": "PROVIDER_SUPPLIED_UNQUALIFIED",
    "admission": "SOURCE_PRIMARY_HIT_GAIN_RAW_AND_MATCHED_ADAPTER_WITH_FOLD_ERROR_HELDOUT_AND_GROUP_GUARDS",
}
BASELINES = {
    "FIT": ("outputs/m2/foreground_point_comparison/report.json",
            "7b2887593a15fa657c18b49db66dee0bf9a66b3ee58a8486ff21eadf3e92453f"),
    "TUNE": ("outputs/m2/saved_fine_grid_comparison/report.json",
             "cc84ae4bae9c00dc3d84421c620fd76fa2550e34bb7c1a45d7cde783f7635326"),
}


def write_json(path: Path, value: dict) -> None:
    """Write an immutable artifact without an overwrite race."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def code_bindings(condition: str = "original") -> dict:
    if condition == "original":
        files = FILES
    elif condition == "preservation":
        files = PRESERVATION_FILES
    elif condition == "backbone":
        files = BACKBONE_FILES
    else:
        raise ValueError(f"unsupported correspondence condition: {condition}")
    return {name: sha256_file(ROOT / name) for name in files}


def provenance(plan: dict) -> dict:
    fields = ("pipeline_version", "git_commit", "config", "config_sha256", "input_manifest",
              "input_manifest_sha256", "implementation_sha256", "producer_kind", "synthetic_fixture")
    return {**{k: plan[k] for k in fields}, "generated_at_utc": datetime.now(timezone.utc).isoformat()}


def references(context: dict, inputs: dict) -> list[dict]:
    images = context["plan"]["images"]
    points = {image: _native_points(row, context["crops"][image], context["cache_images"][image],
                                    context["provider"][row["source_path"]])
              for image, row in images.items()}
    prior = {}
    for role, (name, sha) in BASELINES.items():
        report = json.loads(_bound(Path(name), sha, inputs).read_bytes())
        prior[role] = {(r["pair_id"], r["direction"], r["landmark"]): r for r in report["rows"]}
    pairs = []
    used = {role: set() for role in BASELINES}
    for pair in context["targets"]:
        role = pair["role"]
        if role not in BASELINES:
            continue
        a, b = pair["image_a"], pair["image_b"]
        endpoints = [images[a], images[b]]
        if a == b or endpoints[0]["source"] != endpoints[1]["source"] or any(
            row["role"] != role or context["plan"]["group_roles"][row["group_id"]] != role
            for row in endpoints
        ):
            raise ValueError("pair endpoints disagree with the bound source or role")
        if any(set(points[i][0]) != set(LANDMARKS) for i in (a, b)):
            continue
        if any(_affine_weights(points[i][0][name], {k: v for k, v in points[i][0].items() if k != name})
               is None for i in (a, b) for name in TARGETS):
            continue
        tokens = {name: [grid_cell(points[i][0][name], points[i][1], (32, 32)) for i in (a, b)]
                  for name in LANDMARKS}
        cells = {name: [grid_cell(points[i][0][name], points[i][1], (8, 8)) for i in (a, b)]
                 for name in LANDMARKS}
        xy = {name: [[float(v / size) for v, size in zip(points[i][0][name], points[i][1])]
                     for i in (a, b)] for name in LANDMARKS}
        baseline = {}
        for direction, source, target in ((DIRECTIONS[0], a, b), (DIRECTIONS[1], b, a)):
            target_index = 1 if direction == DIRECTIONS[0] else 0
            baseline[direction] = {}
            for name in TARGETS:
                key = pair["pair_id"], direction, name
                row = prior[role][key]
                if (row["image_ids"] != [source, target]
                        or row["reference_cell"] != cells[name][target_index]
                        or row["source_token"] != tokens[name][1 - target_index]):
                    raise ValueError("provider points differ from the frozen fine baseline")
                baseline[direction][name] = row["fine_token" if role == "FIT" else "target_token"]
                used[role].add(key)
        pairs.append({"pair_id": pair["pair_id"], "role": role, "source": endpoints[0]["source"],
                      "image_ids": [a, b], "groups": [r["group_id"] for r in endpoints],
                      "tokens": tokens, "reference_cells": cells, "reference_xy": xy,
                      "native_sizes": [points[a][1], points[b][1]], "baseline_tokens": baseline})
    counts = Counter((p["role"], p["source"]) for p in pairs)
    if ([counts["FIT", source] for source in SOURCES] != [0, 170, 64]
            or [counts["TUNE", source] for source in SOURCES] != [0, 28, 18]
            or any(used[role] != prior[role].keys() for role in BASELINES)):
        raise ValueError("training references differ from the complete frozen point cohorts")
    groups = {role: {g for p in pairs if p["role"] == role for g in p["groups"]} for role in BASELINES}
    if groups["FIT"] & groups["TUNE"]:
        raise ValueError("FIT and TUNE endpoint groups overlap")
    return pairs


def _prepare_original_payload() -> dict:
    inputs = {}
    context = _context(inputs)
    pairs = references(context, inputs)
    caches = [path for path in inputs if Path(path).name == "patch_features.npz"]
    if len(caches) != 1:
        raise ValueError("expected exactly one bound raw token cache")
    groups = {role: sorted({g for p in pairs if p["role"] == role for g in p["groups"]})
              for role in BASELINES}
    conflicts = {role: sum(p["tokens"]["nose"][side] == p["tokens"]["throat"][side]
                          and p["tokens"]["nose"][1-side] != p["tokens"]["throat"][1-side]
                          for p in pairs if p["role"] == role for side in (0, 1)) for role in BASELINES}
    return {"schema_version": "pferi.correspondence_learning_plan.1", "pipeline_version": "correspondence_learning_1",
            "status": "PREPARED", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "config": CONFIG, "config_sha256": digest(CONFIG),
            "input_manifest": inputs, "input_manifest_sha256": digest(inputs),
            "implementation_sha256": code_bindings(), "pairs": pairs, "references_sha256": digest(pairs),
            "raw_cache": caches[0], "raw_image_ids": context["raw_ids"].tolist(),
            "endpoint_groups": groups, "conflicting_train_query_count": conflicts,
            "pair_counts": {role: sum(p["role"] == role for p in pairs) for role in BASELINES},
            "producer_kind": "PINNED_DINOV2_USER_LOCAL", "synthetic_fixture": False,
            "model_calls": 0, "feature_extraction_calls": 0, "fit_calls": 0, "assessor_calls": 0}


def build_selection_folds(pairs: list[dict]) -> list[dict]:
    """Split FIT pairs by source-local group index, retaining mixed pairs as excluded."""
    sources = ("foe_carpaths", "snpa")
    fit_pairs = []
    pair_ids = set()
    source_groups = {source: set() for source in sources}
    group_sources = {}
    image_groups = {}
    image_sources = {}
    for pair in pairs:
        if pair["role"] != "FIT":
            continue
        pair_id, source = pair["pair_id"], pair["source"]
        image_ids, groups = pair["image_ids"], pair["groups"]
        if (source not in source_groups or not isinstance(pair_id, str) or not pair_id
                or pair_id in pair_ids or not isinstance(image_ids, list) or len(image_ids) != 2
                or not isinstance(groups, list) or len(groups) != 2
                or any(not isinstance(value, str) or not value for value in (*image_ids, *groups))
                or image_ids[0] == image_ids[1]):
            raise ValueError("selection pair IDs, source, images or groups are invalid")
        pair_ids.add(pair_id)
        for image, group in zip(image_ids, groups, strict=True):
            if ((group in group_sources and group_sources[group] != source)
                    or (image in image_sources and image_sources[image] != source)
                    or (image in image_groups and image_groups[image] != group)):
                raise ValueError("selection sources, groups or images overlap inconsistently")
            group_sources[group] = source
            image_sources[image] = source
            image_groups[image] = group
            source_groups[source].add(group)
        fit_pairs.append(pair)
    if not fit_pairs or any(not source_groups[source] for source in sources):
        raise ValueError("FIT selection data must contain both supported sources")

    group_folds = {
        source: {group: index % 3 for index, group in enumerate(sorted(groups))}
        for source, groups in source_groups.items()
    }
    folds = []
    for fold_number in range(3):
        selected = {key: [] for key in ("train", "validation", "excluded")}
        source_counts = {source: {f"{key}_pairs": 0 for key in selected} for source in sources}
        for pair in fit_pairs:
            assignments = [group_folds[pair["source"]][group] for group in pair["groups"]]
            key = ("validation" if all(value == fold_number for value in assignments)
                   else "train" if all(value != fold_number for value in assignments) else "excluded")
            selected[key].append(pair)
            source_counts[pair["source"]][f"{key}_pairs"] += 1
        if any(not source_counts[source][f"{key}_pairs"]
               for source in sources for key in ("train", "validation")):
            raise ValueError("each source needs nonempty training and validation pairs in every fold")
        train_images = sorted({image for pair in selected["train"] for image in pair["image_ids"]})
        validation_images = sorted({image for pair in selected["validation"] for image in pair["image_ids"]})
        excluded_images = sorted({image for pair in selected["excluded"] for image in pair["image_ids"]})
        train_groups = sorted(group for source in sources for group in source_groups[source]
                              if group_folds[source][group] != fold_number)
        validation_groups = sorted(group for source in sources for group in source_groups[source]
                                   if group_folds[source][group] == fold_number)
        if set(train_groups) & set(validation_groups) or set(train_images) & set(validation_images):
            raise ValueError("selection train and validation groups or images overlap")
        folds.append({
            "fold": fold_number,
            "train_pair_ids": [pair["pair_id"] for pair in selected["train"]],
            "validation_pair_ids": [pair["pair_id"] for pair in selected["validation"]],
            "excluded_pair_ids": [pair["pair_id"] for pair in selected["excluded"]],
            "train_groups": train_groups,
            "validation_groups": validation_groups,
            "excluded_groups": sorted({group for pair in selected["excluded"] for group in pair["groups"]}),
            "groups_by_source": {
                source: {
                    "train": sorted(group for group in source_groups[source]
                                     if group_folds[source][group] != fold_number),
                    "validation": sorted(group for group in source_groups[source]
                                         if group_folds[source][group] == fold_number),
                    "excluded": sorted({group for pair in selected["excluded"] if pair["source"] == source
                                         for group in pair["groups"]}),
                }
                for source in sources
            },
            "train_image_ids": train_images,
            "validation_image_ids": validation_images,
            "excluded_image_ids": excluded_images,
            "counts": {
                "train_pairs": len(selected["train"]),
                "validation_pairs": len(selected["validation"]),
                "excluded_pairs": len(selected["excluded"]),
            },
            "pair_counts_by_source": source_counts,
        })
    if {pair_id for fold in folds for pair_id in fold["train_pair_ids"]} != pair_ids:
        raise ValueError("every FIT pair must train in at least one selection fold")
    return folds


def prepare_payload(condition: str = "original") -> dict:
    if condition == "original":
        return _prepare_original_payload()
    if condition == "preservation":
        return _prepare_preservation_payload()
    if condition == "backbone":
        return _prepare_backbone_payload()
    raise ValueError(f"unsupported correspondence condition: {condition}")


def _validate_original_plan(path: Path, plan: dict, *, reconstruct: bool = False) -> dict:
    if (plan["schema_version"] != "pferi.correspondence_learning_plan.1" or plan["status"] != "PREPARED"
            or plan["config"] != CONFIG or plan["config_sha256"] != digest(CONFIG)
            or plan["input_manifest_sha256"] != digest(plan["input_manifest"])
            or plan["references_sha256"] != digest(plan["pairs"])
            or plan["implementation_sha256"] != code_bindings()):
        raise ValueError("adapter plan configuration, references or code binding differs")
    for name, sha in plan["input_manifest"].items():
        if sha256_file(Path(name)) != sha:
            raise ValueError(f"adapter input changed: {name}")
    if reconstruct:
        actual = prepare_payload()
        for field in ("pairs", "raw_cache", "raw_image_ids", "input_manifest", "endpoint_groups",
                      "pair_counts", "conflicting_train_query_count", "git_commit", "pipeline_version",
                      "producer_kind", "synthetic_fixture", "model_calls", "feature_extraction_calls",
                      "fit_calls", "assessor_calls"):
            if plan[field] != actual[field]:
                raise ValueError(f"adapter plan differs from reconstructed {field}")
    return plan


def _preservation_sources() -> dict:
    original_plan_path = Path(PLAN)
    original_run_folder = Path(ORIGINAL_RUN_FOLDER)
    report_path = Path(ORIGINAL_REPORT_PATH)
    archive_path = Path(IMPLEMENTATION_ARCHIVE)
    plan_sha = sha256_file(original_plan_path)
    run_path = original_run_folder / "run.json"
    report_sha = sha256_file(report_path)
    run_sha = sha256_file(run_path)
    archive_sha = sha256_file(archive_path)
    if (plan_sha != ORIGINAL_PLAN_SHA256 or run_sha != ORIGINAL_RUN_SHA256
            or report_sha != ORIGINAL_REPORT_SHA256 or archive_sha != IMPLEMENTATION_ARCHIVE_SHA256):
        raise ValueError("frozen original correspondence artifacts changed")

    original = json.loads(original_plan_path.read_bytes())
    for name, sha in original["input_manifest"].items():
        if sha256_file(Path(name)) != sha:
            raise ValueError(f"frozen original input changed: {name}")

    run = json.loads(run_path.read_bytes())
    artifacts = run["artifacts_sha256"]
    for name, sha in artifacts.items():
        if sha256_file(original_run_folder / name) != sha:
            raise ValueError(f"frozen original run artifact changed: {name}")

    from pferi.correspondence_archive import verify_implementation_archive
    verify_implementation_archive(
        original_plan_path, archive_path, expected_sha256=IMPLEMENTATION_ARCHIVE_SHA256,
    )

    input_manifest = dict(original["input_manifest"])
    input_manifest[str(original_plan_path)] = plan_sha
    input_manifest[str(run_path)] = run_sha
    input_manifest[str(report_path)] = report_sha
    input_manifest.update({str(original_run_folder / name): sha for name, sha in artifacts.items()})
    input_manifest[str(archive_path)] = archive_sha
    return {
        "plan": original,
        "run": run,
        "input_manifest": input_manifest,
        "original_plan_path": str(original_plan_path),
        "original_plan_sha256": plan_sha,
        "original_run_folder": str(original_run_folder),
        "original_run_sha256": run_sha,
        "original_report_path": str(report_path),
        "original_report_sha256": report_sha,
        "original_run_artifacts_sha256": artifacts,
        "implementation_archive": str(archive_path),
        "implementation_archive_sha256": archive_sha,
    }


def _prepare_preservation_payload() -> dict:
    source = _preservation_sources()
    original = source["plan"]
    pairs = original["pairs"]
    folds = build_selection_folds(pairs)
    counts = [fold["counts"] for fold in folds]
    if counts != [
        {"train_pairs": 83, "validation_pairs": 34, "excluded_pairs": 117},
        {"train_pairs": 123, "validation_pairs": 14, "excluded_pairs": 97},
        {"train_pairs": 102, "validation_pairs": 26, "excluded_pairs": 106},
    ] or len({pair_id for fold in folds for pair_id in fold["validation_pair_ids"]}) != 74:
        raise ValueError("FIT-only selection folds differ from the frozen group split")
    inputs = source["input_manifest"]
    return {
        "schema_version": "pferi.correspondence_preservation_plan.1",
        "pipeline_version": "correspondence_preservation_1",
        "status": "PREPARED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config": PRESERVATION_CONFIG,
        "config_sha256": digest(PRESERVATION_CONFIG),
        "input_manifest": inputs,
        "input_manifest_sha256": digest(inputs),
        "implementation_sha256": code_bindings("preservation"),
        "pairs": pairs,
        "references_sha256": digest(pairs),
        "folds": folds,
        "selection_folds_sha256": digest(folds),
        "raw_cache": original["raw_cache"],
        "raw_image_ids": original["raw_image_ids"],
        "endpoint_groups": original["endpoint_groups"],
        "conflicting_train_query_count": original["conflicting_train_query_count"],
        "pair_counts": original["pair_counts"],
        "producer_kind": original["producer_kind"],
        "synthetic_fixture": original["synthetic_fixture"],
        "original_input_manifest_sha256": original["input_manifest_sha256"],
        **{key: source[key] for key in (
            "original_plan_path", "original_plan_sha256", "original_run_folder", "original_run_sha256",
            "original_report_path", "original_report_sha256", "original_run_artifacts_sha256",
            "implementation_archive", "implementation_archive_sha256",
        )},
        "model_calls": 0,
        "feature_extraction_calls": 0,
        "fit_calls": 0,
        "assessor_calls": 0,
    }


def _validate_preservation_plan(path: Path, plan: dict, *, reconstruct: bool = False) -> dict:
    if (plan.get("schema_version") != "pferi.correspondence_preservation_plan.1"
            or plan.get("pipeline_version") != "correspondence_preservation_1"
            or plan.get("status") != "PREPARED" or plan.get("config") != PRESERVATION_CONFIG
            or plan.get("config_sha256") != digest(PRESERVATION_CONFIG)
            or plan.get("input_manifest_sha256") != digest(plan.get("input_manifest"))
            or plan.get("references_sha256") != digest(plan.get("pairs"))
            or plan.get("selection_folds_sha256") != digest(plan.get("folds"))
            or plan.get("implementation_sha256") != code_bindings("preservation")):
        raise ValueError("preservation plan configuration, references, folds or code binding differs")
    source = _preservation_sources()
    for name, sha in plan["input_manifest"].items():
        if sha256_file(Path(name)) != sha:
            raise ValueError(f"preservation input changed: {name}")
    if plan["input_manifest"] != source["input_manifest"]:
        raise ValueError("preservation plan original input bindings differ")
    source_fields = (
        "original_plan_path", "original_plan_sha256", "original_run_folder", "original_run_sha256",
        "original_report_path", "original_report_sha256", "original_run_artifacts_sha256",
        "implementation_archive", "implementation_archive_sha256",
    )
    if any(plan[field] != source[field] for field in source_fields):
        raise ValueError("preservation plan frozen source bindings differ")
    expected_pairs = source["plan"]["pairs"]
    expected_folds = build_selection_folds(expected_pairs)
    if (plan["pairs"] != expected_pairs or plan["folds"] != expected_folds
            or plan["raw_cache"] != source["plan"]["raw_cache"]
            or plan["raw_image_ids"] != source["plan"]["raw_image_ids"]
            or plan["endpoint_groups"] != source["plan"]["endpoint_groups"]
            or plan["conflicting_train_query_count"] != source["plan"]["conflicting_train_query_count"]
            or plan["pair_counts"] != source["plan"]["pair_counts"]
            or plan["producer_kind"] != source["plan"]["producer_kind"]
            or plan["synthetic_fixture"] != source["plan"]["synthetic_fixture"]
            or plan["original_input_manifest_sha256"] != source["plan"]["input_manifest_sha256"]
            or any(plan.get(name) != 0 for name in
                   ("model_calls", "feature_extraction_calls", "fit_calls", "assessor_calls"))):
        raise ValueError("preservation plan pairs or FIT-only selection folds differ")
    if reconstruct:
        actual = prepare_payload("preservation")
        for field in (
            "pairs", "raw_cache", "raw_image_ids", "endpoint_groups", "conflicting_train_query_count",
            "pair_counts", "folds", "selection_folds_sha256", "input_manifest", "input_manifest_sha256",
            "implementation_sha256", "git_commit", "pipeline_version", "producer_kind", "synthetic_fixture",
            "original_input_manifest_sha256", "original_plan_path", "original_plan_sha256", "original_run_folder",
            "original_run_sha256", "original_report_path", "original_report_sha256",
            "original_run_artifacts_sha256", "implementation_archive", "implementation_archive_sha256",
            "model_calls", "feature_extraction_calls", "fit_calls", "assessor_calls",
        ):
            if plan[field] != actual[field]:
                raise ValueError(f"preservation plan differs from reconstructed {field}")
    return plan


def validate_plan(path: Path, *, reconstruct: bool = False) -> dict:
    plan = json.loads(Path(path).read_bytes())
    schema = plan.get("schema_version")
    if schema == "pferi.correspondence_learning_plan.1":
        return _validate_original_plan(Path(path), plan, reconstruct=reconstruct)
    if schema == "pferi.correspondence_preservation_plan.1":
        return _validate_preservation_plan(Path(path), plan, reconstruct=reconstruct)
    if schema == "pferi.correspondence_backbone_plan.1":
        return _validate_backbone_plan(Path(path), plan, reconstruct=reconstruct)
    raise ValueError(f"unsupported correspondence plan schema: {schema}")


def backbone_reference_inventory(images: list[dict], provider: dict, group_roles: dict) -> dict:
    """Count source-point availability within the already assigned native FIT frame."""
    import math
    import numpy as np
    from ..mask_qa import decode_mask

    rows = []
    by_source = {}
    seen = set()
    for image in images:
        key = image["source_path"]
        if (key in seen or image["status"] != "VALID"
                or group_roles.get(image["group_id"]) != "FIT"):
            raise ValueError("capacity frame is duplicated, invalid or outside assigned FIT groups")
        seen.add(key)
        record = provider[key]
        if (record["source"], record["unique_name"], record["encounter"]) != (
                image["source"], image["individual_id"], image["encounter_id"]):
            raise ValueError("capacity provider row differs from the census binding")
        counts = by_source.setdefault(image["source"], {
            "images": 0, "nonempty_pose_images": 0, "native_four_anchor_images": 0,
            "crop_four_anchor_images": 0, "crop_train_name_images": 0,
        })
        counts["images"] += 1
        pose = json.loads(record["pose"]) if record["pose"].strip() else {}
        if not isinstance(pose, dict):
            raise ValueError("provider pose must be a dictionary")
        if not pose:
            continue
        counts["nonempty_pose_images"] += 1
        width, height = image["native_size"]
        support = decode_mask(record["mask"])
        if support.shape != (height, width) or not support.any():
            raise ValueError("capacity mask differs from the valid native census frame")
        yy, xx = np.nonzero(support)
        box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
        native, crop = {}, {}
        for name in LANDMARKS:
            if name not in pose:
                continue
            xy = pose[name]
            if (not isinstance(xy, list) or len(xy) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in xy)):
                raise ValueError(f"invalid provider source point: {name}")
            x, y = xy
            if 0 <= x < width and 0 <= y < height:
                native[name] = xy
                if box[0] <= x < box[2] and box[1] <= y < box[3]:
                    crop[name] = [x - box[0], y - box[1]]
        native_four = set(native) == set(LANDMARKS)
        crop_four = set(crop) == set(LANDMARKS)
        train_names = all(name in crop for name in CONFIG["train_names"])
        counts["native_four_anchor_images"] += native_four
        counts["crop_four_anchor_images"] += crop_four
        counts["crop_train_name_images"] += train_names
        rows.append({**image, "source_points_native": native, "source_points_crop": crop,
                     "bbox_xyxy_exclusive": box, "native_four_anchors": native_four,
                     "crop_four_anchors": crop_four, "crop_train_names_available": train_names})
    eligible = [row for row in rows if row["crop_train_names_available"]]
    return {"frame_images": len(images), "frame_groups": len({r["group_id"] for r in images}),
            "by_source": by_source, "source_pose_images": len(rows),
            "crop_train_name_images": len(eligible),
            "crop_train_name_groups": len({r["group_id"] for r in eligible}), "images": rows}


def prepare_backbone_capacity() -> dict:
    """Inspect existing source metadata and masks; make no pairs or training targets."""
    from .core import image_id, read_source, source_path

    census_path = ROOT / "outputs/m2/mask_census/report.json"
    census = json.loads(census_path.read_bytes())
    if (census.get("status") not in ("NO_LEADS", "LEADS_FOUND")
            or census["failed_images"] or census["attempted_images"] != census["planned_images"]):
        raise ValueError("backbone capacity requires the completed, failure-free FIT census")
    inputs = {str(census_path): sha256_file(census_path), **census["inputs"]}
    for name, sha in inputs.items():
        if sha256_file(Path(name)) != sha:
            raise ValueError(f"capacity input differs from the frozen census binding: {name}")
    role_path = ROOT / "outputs/m2/risk_preparation/scores/plan.json"
    roles = json.loads(role_path.read_bytes())["group_roles"]
    if str(role_path) not in census["inputs"]:
        raise ValueError("capacity role map is not bound by the FIT census")
    metadata_paths = [name for name in census["inputs"] if Path(name).suffix == ".csv"]
    if len(metadata_paths) != 1:
        raise ValueError("capacity requires exactly one bound provider table")
    provider = {}
    for _, record in read_source(Path(metadata_paths[0])):
        key = source_path(record["path"])
        if key in provider:
            raise ValueError("provider table contains a duplicated image path")
        provider[key] = record
    if any(image_id(row["source_path"]) != row["image_id"] for row in census["images"]):
        raise ValueError("capacity census image IDs differ from source paths")
    result = backbone_reference_inventory(census["images"], provider, roles)
    if (result["frame_groups"] != census["fit_groups"]
            or result["frame_images"] != census["planned_images"]):
        raise ValueError("capacity does not retain the complete census FIT frame")
    for name, sha in inputs.items():
        if sha256_file(Path(name)) != sha:
            raise ValueError(f"capacity input changed during inspection: {name}")
    config = {"role": "EXISTING_FIT_ONLY", "train_names": CONFIG["train_names"],
              "held_out_names": CONFIG["check_names"], "crop": "NATIVE_MASK_BBOX_EXCLUSIVE",
              "reference_status": "PROVIDER_SUPPLIED_UNQUALIFIED", "wall_seconds": 120}
    return {"schema_version": "pferi.correspondence_backbone_capacity.1",
            "pipeline_version": "correspondence_backbone_capacity_1",
            "status": "METADATA_CAPACITY_ONLY_NOT_TRAINING_ADMISSION",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "config": config, "config_sha256": digest(config),
            "input_manifest": inputs, "input_manifest_sha256": digest(inputs),
            "implementation_sha256": {
                **code_bindings("preservation"),
                "src/pferi/mask_qa/qa.py": sha256_file(ROOT / "src/pferi/mask_qa/qa.py"),
            }, **result,
            "model_calls": 0, "fit_calls": 0, "feature_extraction_calls": 0,
            "assessor_calls": 0, "pair_allocations": 0,
            "limits": "Native/crop coordinate availability does not validate visibility, anatomy, "
                      "point convention, source-label quality, independent groups or training capacity."}


def select_backbone_images(rows: list[dict], maximum: int) -> dict:
    """Take one source photo per recorded encounter, capped within existing groups."""
    selected = {}
    encounters = {}
    for row in sorted(rows, key=lambda item: item["source_path"]):
        if not row["crop_four_anchors"]:
            continue
        group = row["group_id"]
        encounter = (row["source"], row["individual_id"], row["encounter_id"])
        group_encounters = encounters.setdefault(group, set())
        if encounter in group_encounters or len(group_encounters) >= maximum:
            continue
        if row["image_id"] in selected:
            raise ValueError("backbone image selection has duplicate image IDs")
        group_encounters.add(encounter)
        x0, y0, x1, y1 = row["bbox_xyxy_exclusive"]
        selected[row["image_id"]] = {**row, "crop_size": [x1 - x0, y1 - y0]}
    return selected


def backbone_pairs(images: dict, role: str, prefix: str) -> list[dict]:
    """Construct the frozen source-specific cycle without within-group edges."""
    from fractions import Fraction

    sources = sorted({row["source"] for row in images.values()})
    pairs = []
    seen = set()
    for source in sources:
        groups = {}
        for image, row in sorted(images.items()):
            if row["source"] == source:
                groups.setdefault(row["group_id"], []).append(image)
        ordered = sorted(groups)
        if len(ordered) < 2:
            raise ValueError(f"backbone pair pool has fewer than two groups: {source}")
        for index, group in enumerate(ordered):
            partners = groups[ordered[(index + 1) % len(ordered)]]
            for offset, image in enumerate(groups[group]):
                a, b = sorted((image, partners[offset % len(partners)]))
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                ends = [images[a], images[b]]
                points = [{name: [Fraction(str(value)) - origin for value, origin in
                                  zip(row["source_points_native"][name], row["bbox_xyxy_exclusive"][:2])]
                           for name in LANDMARKS} for row in ends]
                sizes = [row["crop_size"] for row in ends]
                pairs.append({
                    "pair_id": f"{prefix}_{a}__{b}", "role": role, "source": source,
                    "image_ids": [a, b], "groups": [row["group_id"] for row in ends],
                    "tokens": {name: [grid_cell(point[name], size, (32, 32))
                                       for point, size in zip(points, sizes)] for name in LANDMARKS},
                    "reference_cells": {name: [grid_cell(point[name], size, (8, 8))
                                                for point, size in zip(points, sizes)] for name in LANDMARKS},
                    "reference_xy": {name: [[float(value / extent) for value, extent in zip(point[name], size)]
                                             for point, size in zip(points, sizes)] for name in LANDMARKS},
                    "native_sizes": sizes, "baseline_tokens": {direction: {} for direction in DIRECTIONS},
                })
    return sorted(pairs, key=lambda pair: pair["pair_id"])


def backbone_folds(images: dict, count: int = 3) -> tuple[dict, list[dict]]:
    group_folds = {group: index % count for index, group in
                   enumerate(sorted({row["group_id"] for row in images.values()}))}
    sources = {row["source"] for row in images.values()}
    folds = []
    for number in range(count):
        train = {key: row for key, row in images.items() if group_folds[row["group_id"]] != number}
        validation = {key: row for key, row in images.items() if group_folds[row["group_id"]] == number}
        if (not train or not validation or {r["source"] for r in train.values()} != sources
                or {r["source"] for r in validation.values()} != sources):
            raise ValueError("backbone fold has missing training or validation source support")
        folds.append({"fold": number,
                      "train_groups": sorted({r["group_id"] for r in train.values()}),
                      "validation_groups": sorted({r["group_id"] for r in validation.values()}),
                      "train_pairs": backbone_pairs(train, "FIT", f"fold{number}_fit"),
                      "validation_pairs": backbone_pairs(validation, "FIT_VALIDATION", f"fold{number}_validation")})
    return group_folds, folds


def _prepare_backbone_payload() -> dict:
    from .core import source_path
    from ..spatial_interface import _local_model_spec

    capacity = prepare_backbone_capacity()
    images = select_backbone_images(capacity["images"], BACKBONE_CONFIG["max_images_per_group"])
    if set(row["source"] for row in images.values()) != {"foe_carpaths", "snpa"}:
        raise ValueError("backbone references do not support the two declared sources")
    inputs = dict(capacity["input_manifest"])
    source_plan_path = ROOT / "outputs/m2/risk_preparation/scores/plan.json"
    source_plan = json.loads(source_plan_path.read_bytes())
    image_root = Path(source_plan["image_root"]).resolve(strict=True)
    model_spec = _local_model_spec(source_plan["model_cache"])
    original_path = ROOT / "outputs/m2/correspondence_learning/plan.json"
    original = json.loads(_bound(original_path, ORIGINAL_PLAN_SHA256, inputs).read_bytes())
    cache_plan_path = ROOT / "outputs/m2/spatial_risk/cache/plan.json"
    cache_plan = json.loads(_bound(cache_plan_path, original["input_manifest"][str(cache_plan_path)], inputs).read_bytes())
    if model_spec != cache_plan["model_spec"]:
        raise ValueError("backbone base assets differ from the frozen original DINOv2 inputs")
    for binding in (model_spec["config"], model_spec["weights"]):
        inputs[binding["path"]] = binding["sha256"]
    for image in images.values():
        path = image_root / source_path(image["source_path"])
        image["source_image_sha256"] = sha256_file(path)
        inputs[str(path)] = image["source_image_sha256"]
    group_folds, folds = backbone_folds(images, BACKBONE_CONFIG["selection_folds"])
    return {"schema_version": "pferi.correspondence_backbone_plan.1",
            "pipeline_version": "correspondence_backbone_1", "status": "PREPARED",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "config": deepcopy(BACKBONE_CONFIG), "config_sha256": digest(BACKBONE_CONFIG),
            "input_manifest": inputs, "input_manifest_sha256": digest(inputs),
            "implementation_sha256": code_bindings("backbone"),
            "image_root": str(image_root), "model_spec": model_spec, "images": images,
            "sources": sorted({r["source"] for r in images.values()}),
            "unsupported_sources": ["foe_bohemia"], "group_folds": group_folds, "folds": folds,
            "references_sha256": digest({"images": images, "folds": folds}),
            "pair_counts": {"train_exposures": sum(len(f["train_pairs"]) for f in folds),
                            "validation_pairs": sum(len(f["validation_pairs"]) for f in folds)},
            "conflicting_train_query_count": {
                str(fold["fold"]): sum(
                    pair["tokens"]["nose"][side] == pair["tokens"]["throat"][side]
                    and pair["tokens"]["nose"][1 - side] != pair["tokens"]["throat"][1 - side]
                    for pair in fold["train_pairs"] for side in (0, 1)) for fold in folds},
            "capacity": {key: capacity[key] for key in ("frame_images", "frame_groups", "by_source",
                                                         "crop_train_name_images", "crop_train_name_groups")},
            "producer_kind": "PINNED_DINOV2_USER_LOCAL", "synthetic_fixture": False,
            "model_calls": 0, "feature_extraction_calls": 0, "fit_calls": 0, "assessor_calls": 0}


def _validate_backbone_plan(path: Path, plan: dict, *, reconstruct: bool = False) -> dict:
    if (plan.get("status") != "PREPARED" or plan.get("pipeline_version") != "correspondence_backbone_1"
            or plan.get("config") != BACKBONE_CONFIG or plan.get("config_sha256") != digest(BACKBONE_CONFIG)
            or plan.get("input_manifest_sha256") != digest(plan.get("input_manifest"))
            or plan.get("implementation_sha256") != code_bindings("backbone")
            or plan.get("references_sha256") != digest({"images": plan.get("images"), "folds": plan.get("folds")})):
        raise ValueError("backbone plan configuration, implementation or references differ")
    for name, sha in plan["input_manifest"].items():
        if sha256_file(Path(name)) != sha:
            raise ValueError(f"backbone input changed: {name}")
    expected_groups, expected_folds = backbone_folds(plan["images"], BACKBONE_CONFIG["selection_folds"])
    if plan["group_folds"] != expected_groups or plan["folds"] != expected_folds:
        raise ValueError("backbone plan group allocation or pair graph differs")
    if any(plan.get(key) != 0 for key in ("model_calls", "feature_extraction_calls", "fit_calls", "assessor_calls")):
        raise ValueError("backbone preparation counters differ")
    if reconstruct:
        fresh = _prepare_backbone_payload()
        for key in ("config", "config_sha256", "input_manifest", "input_manifest_sha256",
                    "implementation_sha256", "images", "model_spec", "image_root", "sources",
                    "unsupported_sources", "group_folds", "folds", "references_sha256", "pair_counts",
                    "capacity", "conflicting_train_query_count", "producer_kind", "synthetic_fixture"):
            if plan.get(key) != fresh[key]:
                raise ValueError(f"backbone plan differs from reconstructed {key}")
    return plan
