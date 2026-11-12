"""Read-only adapter for preserved PF-ERI numeric and categorical resources."""

from __future__ import annotations

import csv
import hashlib
import inspect
import io
import json
import math
import platform
import random
import re
import shutil
import stat
import subprocess
import time
import warnings
import zlib
import zipfile
from collections import Counter, defaultdict, deque
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Mapping

from pferi.data.core import sha256_file, source_path
from pferi.data.evidence import (
    COMPONENT_FIELDS as EVIDENCE_COMPONENT_FIELDS,
    COMPONENT_STATES as EVIDENCE_COMPONENT_STATES,
    IMAGE_FACTOR_CLASSES,
    INPUT_CONDITION as EVIDENCE_INPUT_CONDITION,
    RUBRIC_VERSION as EVIDENCE_RUBRIC_VERSION,
)
from pferi.data.inventory import _is_unknown


METHOD_VERSION = "pferi.legacy_resource_adapter.2"
INPUT_CONDITION = "LEGACY_ENHANCED_FULL_FRAME"
PACKET_INSTRUMENT_VERSION = "pferi_v2_structural_oracle_v1"
PACKET_FORM_SCHEMA_VERSION = "pferi_v2_structural_oracle_form_v1"
ALLOCATION_SEED = 20261019
ALLOCATION_K_CANDIDATES = (2, 3, 5)
VIEWPOINT_CATEGORIES = {"compatible", "partial", "incompatible", "unknown"}
NUMERIC_FIELDS = (
    "left_visible_pattern_area_fraction",
    "right_visible_pattern_area_fraction",
    "left_occlusion_fraction",
    "right_occlusion_fraction",
    "shared_body_region_fraction",
)
VIEW_FIELDS = (
    "pattern_visibility", "side_visibility", "side_evidence_quality",
    "body_fraction_visible", "blur_level", "occlusion_level",
)
IMAGE_FACTOR_SCHEMA_VERSION = "pferi.image_factor_supervision.1"
LEGACY_AUXILIARY_SOURCE_ID = "legacy_candidate_supervision_resources_2026-10-19"
COHORT_FILES = {
    "phase4_original_500": "data/labels/czechlynx/czechlynx_mechanism_visual_factors_full_annotated.csv",
    "phase6_unique_500": "data/labels/czechlynx/czechlynx_phase6_unique_500_v2_balanced_image_annotation_v1.csv",
}
FILES = {
    "packets": "work/pferi_v2/review/structural_oracle_annotation/annotation_packets.csv",
    "linkage": "work/pferi_v2/gpu/measurement_feasibility/restricted_structural_oracle_linkage.csv",
    "execution": "work/pferi_v2/gpu/measurement_feasibility/restricted_quality_execution_manifest.csv",
    "responses_a": "work/pferi_v2/gpu/measurement_feasibility/structural_oracle_responses/annotator_a/structural_oracle_responses.csv",
    "responses_b": "work/pferi_v2/gpu/measurement_feasibility/structural_oracle_responses/annotator_b/structural_oracle_responses.csv",
    "frozen_manifest": "data/frozen/pferi_v2/lynx-wild/manifest.csv",
    "interim_manifest": "data/interim/czechlynx/wild-urban-evidence-foundation/czechlynx_legacy-code14_3000_manifest.csv",
    **COHORT_FILES,
    "phase7a_index": "data/labels/czechlynx/czechlynx_phase7a_1000_image_annotations_v1.csv",
}
REQUIRED_FIELDS = {
    "packets": {
        "annotation_packet_id", "left_asset_token", "right_asset_token",
        "instrument_version", "annotation_form_schema_version",
    },
    "linkage": {
        "annotation_packet_id", "canonical_pair_id", "left_image_id",
        "right_image_id", "left_asset_token", "right_asset_token",
    },
    "execution": {"image_id", "image_path_relative", "content_sha256"},
    "responses_a": {
        "annotation_packet_id", "raw_annotation_response_id", *NUMERIC_FIELDS,
        "viewpoint_compatibility_class", "technical_problem_flag", "annotator_id",
        "submitted_at_utc",
    },
    "responses_b": {
        "annotation_packet_id", "raw_annotation_response_id", *NUMERIC_FIELDS,
        "viewpoint_compatibility_class", "technical_problem_flag", "annotator_id",
        "submitted_at_utc",
    },
    "frozen_manifest": {
        "source_candidate_id", "source_image_path", "source_identity_label",
        "sha256", "final_freeze_sha256",
    },
    "interim_manifest": {"expanded_image_id", "path", "identity_label"},
    "phase4_original_500": {
        "expanded_image_id", "review_image_path_local", *VIEW_FIELDS,
        "annotation_status", "review_readiness_context",
    },
    "phase6_unique_500": {
        "expanded_image_id", "review_image_path_local", *VIEW_FIELDS,
        "annotation_status",
    },
    "phase7a_index": {
        "phase7_image_id", "source_phase", "source_image_id", "expanded_image_id",
        "review_image_path_local",
    },
}
PHASE7_SOURCES = {
    "phase4_original_500": "phase4_original_500",
    "phase6_v2_balanced_500": "phase6_unique_500",
}


def _read_csv(root: Path, name: str) -> tuple[list[dict[str, str]], dict]:
    relative = FILES[name]
    path = root / relative
    if not path.is_file():
        raise ValueError(f"legacy resource {name!r} is missing: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"legacy resource {name!r} has duplicate CSV headers")
        missing = REQUIRED_FIELDS[name] - set(fields)
        if missing:
            raise ValueError(f"legacy resource {name!r} is missing headers: {sorted(missing)}")
        rows = list(reader)
    for number, row in enumerate(rows, 2):
        if None in row:
            raise ValueError(f"legacy resource {name!r} row {number} has extra CSV fields")
        if any(value is None for value in row.values()):
            raise ValueError(f"legacy resource {name!r} row {number} has missing CSV fields")
    return rows, {"path": relative, "sha256": sha256_file(path), "row_count": len(rows)}


def _unique(rows, field: str, context: str) -> dict[str, dict[str, str]]:
    result = {}
    for number, row in enumerate(rows, 2):
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{context} row {number} has a blank {field!r}")
        if value in result:
            raise ValueError(f"{context} contains duplicate {field} {value!r}")
        result[value] = row
    return result


def _text(row, field: str, context: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} has a blank {field!r}")
    return value


def _known_label(value: str) -> bool:
    return not _is_unknown(value)


def _provider_binding(row: dict | None, *, method: str | None = None, reason: str | None = None) -> dict:
    if row is None:
        return {"status": "UNBOUND", "reason": reason}
    return {
        "status": "BOUND",
        "method": method,
        "image_id": row["image_id"],
        "source_path": row["source_path"],
        "source": row["source"],
        "individual_id": row["individual_id"],
        "encounter_id": row["encounter_id"],
        "file_available": row["file_available"],
    }


def _interim_binding(expanded_id: str, interim_by_id: dict, provider_by_path: dict, context: str) -> dict:
    crosswalk = interim_by_id.get(expanded_id)
    if crosswalk is None:
        return {"status": "UNBOUND", "reason": "no_explicit_interim_crosswalk"}
    try:
        path = source_path(_text(crosswalk, "path", context))
    except ValueError as error:
        raise ValueError(f"{context} has an invalid interim source path: {error}") from error
    provider = provider_by_path.get(path)
    if provider is None:
        return {
            "status": "UNBOUND", "reason": "interim_source_path_not_in_provider_inventory",
            "source_path": path,
        }
    identity = crosswalk.get("identity_label")
    if _known_label(identity) and identity != provider["individual_id"]:
        raise ValueError(
            f"{context} interim identity label {identity!r} disagrees with provider identity "
            f"{provider['individual_id']!r} at {path!r}"
        )
    return {
        **_provider_binding(provider, method="interim_expanded_image_id"),
        "crosswalk_identity_label": identity,
    }


def _czechlynx_path(value: str) -> str | None:
    parts = PurePosixPath(value.replace("\\", "/")).parts
    locations = [index for index, part in enumerate(parts) if part == "CzechLynx"]
    if len(locations) != 1:
        return None
    return source_path(PurePosixPath(*parts[locations[0]:]).as_posix())


def _validate_fraction(value: str, *, context: str) -> None:
    if not value.strip():
        return
    try:
        fraction = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"{context} is not a finite fraction: {value!r}") from error
    if not fraction.is_finite() or not Decimal(0) <= fraction <= Decimal(1):
        raise ValueError(f"{context} must be finite and in [0, 1]: {value!r}")
    if fraction * 20 != (fraction * 20).to_integral_value():
        raise ValueError(f"{context} is not on the 0.05 grid: {value!r}")


def _validate_viewpoint(value: str, *, context: str) -> None:
    if not value.strip():
        return
    if value not in VIEWPOINT_CATEGORIES:
        raise ValueError(
            f"{context} must be one of {sorted(VIEWPOINT_CATEGORIES)} or blank: {value!r}"
        )


def _display_path(root: Path, raw_path: str, context: str) -> Path | None:
    if not raw_path.strip():
        return None
    try:
        relative = source_path(raw_path)
    except ValueError as error:
        raise ValueError(f"{context} has an unsafe display path: {error}") from error
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{context} display path escapes the legacy resource root")
    return path


def _cohort_records(rows, cohort: str, root: Path, interim_by_id: dict, provider_by_path: dict) -> list[dict]:
    result = []
    for row in rows:
        expanded_id = _text(row, "expanded_image_id", cohort)
        context = f"{cohort} image {expanded_id!r}"
        display = _display_path(root, row.get("review_image_path_local", ""), context)
        binding = _interim_binding(expanded_id, interim_by_id, provider_by_path, context)
        result.append({
            "expanded_image_id": expanded_id,
            "raw_annotations": row,
            "source_binding": binding,
            "display_file": None if display is None else {
                "path": str(display.relative_to(root)),
                "exists": display.is_file(),
                "sha256": sha256_file(display) if display.is_file() else None,
            },
        })
    return result


def load_legacy_resources(root: Path, inventory: Mapping) -> dict:
    """Load copied legacy annotations without deriving targets or roles."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"legacy resource root is not a directory: {root}")
    provider_by_path = {row["source_path"]: row for row in inventory["images"]}
    source_files, tables = {}, {}
    for name in FILES:
        tables[name], source_files[name] = _read_csv(root, name)

    packet_by_id = _unique(tables["packets"], "annotation_packet_id", "annotation packets")
    linkage_by_packet = _unique(tables["linkage"], "annotation_packet_id", "restricted linkage")
    _unique(tables["linkage"], "canonical_pair_id", "restricted linkage")
    execution_by_id = _unique(tables["execution"], "image_id", "execution manifest")
    _unique(tables["frozen_manifest"], "source_candidate_id", "frozen manifest")
    interim_by_id = _unique(tables["interim_manifest"], "expanded_image_id", "interim manifest")
    if packet_by_id.keys() != linkage_by_packet.keys():
        raise ValueError("annotation packets and restricted linkage have different packet IDs")

    for packet_id, packet in packet_by_id.items():
        link = linkage_by_packet[packet_id]
        context = f"annotation packet {packet_id!r}"
        instrument_version = _text(packet, "instrument_version", context)
        form_version = _text(packet, "annotation_form_schema_version", context)
        if instrument_version != PACKET_INSTRUMENT_VERSION:
            raise ValueError(f"{context} has unsupported instrument_version {instrument_version!r}")
        if form_version != PACKET_FORM_SCHEMA_VERSION:
            raise ValueError(f"{context} has unsupported annotation_form_schema_version {form_version!r}")
        for field in ("left_asset_token", "right_asset_token"):
            _text(packet, field, context)
        if any(packet[field] != link[field] for field in ("left_asset_token", "right_asset_token")):
            raise ValueError(f"packet {packet_id!r} asset tokens disagree with restricted linkage")
        for field in ("left_image_id", "right_image_id"):
            if link[field] not in execution_by_id:
                raise ValueError(f"packet {packet_id!r} references an image absent from execution manifest")
    linked_images = {
        image for row in tables["linkage"] for image in (row["left_image_id"], row["right_image_id"])
    }
    if linked_images != execution_by_id.keys():
        raise ValueError("restricted linkage image IDs do not exactly match execution manifest IDs")

    frozen_by_hash = defaultdict(dict)
    for index, row in enumerate(tables["frozen_manifest"]):
        for field in ("sha256", "final_freeze_sha256"):
            if row.get(field):
                frozen_by_hash[row[field]][index] = row

    execution_images = []
    verified_images = {}
    seen_display_names = set()
    for image_id, execution in execution_by_id.items():
        context = f"execution image {image_id!r}"
        image_hash = _text(execution, "content_sha256", context)
        if re.fullmatch(r"[0-9a-f]{64}", image_hash) is None:
            raise ValueError(f"{context} has an invalid content_sha256")
        relative_execution_path = source_path(_text(execution, "image_path_relative", context))
        display = root / "data/frozen/pferi_v2/lynx-wild/images" / PurePosixPath(relative_execution_path).name
        if not display.resolve().is_relative_to(root):
            raise ValueError(f"{context} display path escapes the legacy resource root")
        if display.name in seen_display_names:
            raise ValueError(f"{context} duplicates an execution display filename")
        seen_display_names.add(display.name)
        if not display.is_file():
            raise ValueError(f"{context} display file is missing: {display}")
        actual_hash = sha256_file(display)
        if actual_hash != image_hash:
            raise ValueError(
                f"{context} display hash mismatch at {display}: "
                f"manifest={image_hash}, actual={actual_hash}"
            )
        verified_images[image_id] = {"path": str(display.relative_to(root)), "sha256": actual_hash}

        frozen_candidates = list(frozen_by_hash.get(image_hash, {}).values())
        frozen = frozen_candidates[0] if len(frozen_candidates) == 1 else None
        binding = {"status": "UNBOUND", "reason": "no_frozen_manifest_hash_match"}
        if len(frozen_candidates) > 1:
            binding = {"status": "UNBOUND", "reason": "ambiguous_frozen_manifest_hash_match"}
        elif frozen is not None:
            context = f"execution image {image_id!r} frozen candidate {frozen['source_candidate_id']!r}"
            explicit_path = _czechlynx_path(frozen.get("source_image_path", ""))
            if explicit_path is not None:
                provider = provider_by_path.get(explicit_path)
                if provider is None:
                    binding = {
                        "status": "UNBOUND", "reason": "frozen_source_path_not_in_provider_inventory",
                        "source_path": explicit_path,
                    }
                else:
                    frozen_identity = frozen.get("source_identity_label", "")
                    if _known_label(frozen_identity) and frozen_identity != provider["individual_id"]:
                        raise ValueError(
                            f"{context} identity label {frozen_identity!r} disagrees with provider "
                            f"identity {provider['individual_id']!r} at {explicit_path!r}"
                        )
                    binding = {
                        **_provider_binding(provider, method="frozen_source_image_path"),
                        "frozen_identity_label_check": "AGREES" if _known_label(frozen_identity) else "UNKNOWN",
                    }
            else:
                binding = _interim_binding(
                    frozen["source_candidate_id"], interim_by_id, provider_by_path, context
                )
                if binding["status"] == "BOUND":
                    frozen_identity = frozen.get("source_identity_label", "")
                    if _known_label(frozen_identity) and frozen_identity != binding["individual_id"]:
                        raise ValueError(
                            f"{context} identity label {frozen_identity!r} disagrees with provider "
                            f"identity {binding['individual_id']!r}"
                        )
                    binding["frozen_identity_label_check"] = (
                        "AGREES" if _known_label(frozen_identity) else "UNKNOWN"
                    )
        execution_images.append({
            "image_id": image_id,
            "source_execution_manifest": execution,
            "display_file": verified_images[image_id],
            "frozen_identity_reference": None if frozen is None else {
                "source_candidate_id": frozen["source_candidate_id"],
                "source_identity_label": frozen.get("source_identity_label", ""),
            },
            "provider_binding": binding,
        })
    execution_image_by_id = {row["image_id"]: row for row in execution_images}

    responses = {}
    for name, annotator in (("responses_a", "annotator_a"), ("responses_b", "annotator_b")):
        by_packet = _unique(tables[name], "annotation_packet_id", name)
        _unique(tables[name], "raw_annotation_response_id", name)
        unknown_packets = by_packet.keys() - packet_by_id.keys()
        if unknown_packets:
            raise ValueError(f"{name} contains unknown packet IDs: {sorted(unknown_packets)}")
        for packet_id, response in by_packet.items():
            if response.get("annotator_id") != annotator:
                raise ValueError(f"{name} packet {packet_id!r} has the wrong annotator_id")
            flag = response.get("technical_problem_flag", "").strip().lower()
            if flag not in {"yes", "no"}:
                raise ValueError(f"{name} packet {packet_id!r} has an invalid technical_problem_flag")
            numeric_values = [response.get(field, "") for field in NUMERIC_FIELDS]
            if flag == "yes" and any(value.strip() for value in numeric_values):
                raise ValueError(f"{name} packet {packet_id!r} has numeric values despite a technical problem")
            viewpoint = response.get("viewpoint_compatibility_class", "")
            _validate_viewpoint(viewpoint, context=f"{name} packet {packet_id!r} viewpoint")
            if flag == "yes" and viewpoint.strip():
                raise ValueError(f"{name} packet {packet_id!r} has a viewpoint value despite a technical problem")
            for field, value in zip(NUMERIC_FIELDS, numeric_values):
                _validate_fraction(value, context=f"{name} packet {packet_id!r} field {field!r}")
        responses[annotator] = by_packet

    pairs = []
    for packet_id, packet in packet_by_id.items():
        link = linkage_by_packet[packet_id]
        raw_annotations = {
            annotator: responses[annotator].get(packet_id)
            for annotator in ("annotator_a", "annotator_b")
        }
        annotation_status = {}
        for annotator, response in raw_annotations.items():
            if response is None:
                annotation_status[annotator] = "MISSING"
            elif response["technical_problem_flag"].strip().lower() == "yes":
                annotation_status[annotator] = "TECHNICAL_PROBLEM"
            elif any(not response.get(field, "").strip() for field in (
                *NUMERIC_FIELDS, "viewpoint_compatibility_class"
            )):
                annotation_status[annotator] = "INCOMPLETE"
            else:
                annotation_status[annotator] = "COMPLETE"
        pairs.append({
            "annotation_packet_id": packet_id,
            "raw_packet": packet,
            "raw_linkage": link,
            "left": {
                "asset_token": packet["left_asset_token"],
                "image": execution_image_by_id[link["left_image_id"]],
            },
            "right": {
                "asset_token": packet["right_asset_token"],
                "image": execution_image_by_id[link["right_image_id"]],
            },
            "raw_annotations": raw_annotations,
            "annotation_status_by_annotator": {
                annotator: "PRESENT" if raw_annotations[annotator] is not None else "MISSING"
                for annotator in raw_annotations
            },
            "annotation_completeness_by_annotator": annotation_status,
        })

    cohorts = {}
    for name in COHORT_FILES:
        rows = tables[name]
        raw_by_id = _unique(rows, "expanded_image_id", name)
        records = _cohort_records(rows, name, root, interim_by_id, provider_by_path)
        cohorts[name] = {"records": records, "by_expanded_image_id": raw_by_id}

    phase7_rows = tables["phase7a_index"]
    phase7_by_id = _unique(phase7_rows, "phase7_image_id", "phase7a index")
    expected_phase7 = {
        (source_phase, image_id)
        for source_phase, cohort_name in PHASE7_SOURCES.items()
        for image_id in cohorts[cohort_name]["by_expanded_image_id"]
    }
    observed_phase7 = set()
    for row in phase7_rows:
        source_phase = row["source_phase"]
        if source_phase not in PHASE7_SOURCES:
            raise ValueError(f"phase7a index has an unknown source_phase {source_phase!r}")
        if row["expanded_image_id"] != row["source_image_id"]:
            raise ValueError(f"phase7a row {row['phase7_image_id']!r} changes its source image ID")
        observed_phase7.add((source_phase, row["source_image_id"]))
    if observed_phase7 != expected_phase7 or len(observed_phase7) != len(phase7_rows):
        raise ValueError("phase7a index does not map exactly to the two 500-image annotation cohorts")

    return {
        "method_version": METHOD_VERSION,
        "input_condition": INPUT_CONDITION,
        "source_root": str(root),
        "source_files": source_files,
        "verified_display_files": verified_images,
        "execution_images": execution_images,
        "pairs": pairs,
        "cohorts": cohorts,
        "phase7a_index": {"raw_rows": phase7_rows, "row_count": len(phase7_rows)},
    }


def _field_distribution(records, field: str) -> dict:
    values = [record["raw_annotations"].get(field, "") for record in records]
    counts = Counter(values)
    return {
        "raw_category_counts": dict(sorted(counts.items())),
        "missing_value_count": sum(not value.strip() for value in values),
        "explicit_unknown_count": sum(value.strip().upper() == "UNKNOWN" for value in values),
    }


def _pair_comparison(left: dict, right: dict) -> str:
    left_binding, right_binding = left["provider_binding"], right["provider_binding"]
    if left_binding["status"] != "BOUND" or right_binding["status"] != "BOUND":
        return "UNKNOWN"
    return "SAME" if left_binding["individual_id"] == right_binding["individual_id"] else "DIFF"


def _pair_identity_graph(pairs) -> tuple[list[str], list[set[str]]]:
    adjacency = defaultdict(set)
    nodes = set()
    comparison_by_pair = []
    for pair in pairs:
        left_binding = pair["left"]["image"]["provider_binding"]
        right_binding = pair["right"]["image"]["provider_binding"]
        comparison = _pair_comparison(pair["left"]["image"], pair["right"]["image"])
        comparison_by_pair.append(comparison)
        if comparison == "UNKNOWN":
            continue
        left, right = left_binding["individual_id"], right_binding["individual_id"]
        nodes.update((left, right))
        adjacency[left].add(right)
        adjacency[right].add(left)
    components = []
    visited = set()
    for start in sorted(nodes):
        if start in visited:
            continue
        queue, members = deque([start]), set()
        while queue:
            identity = queue.popleft()
            if identity in visited:
                continue
            visited.add(identity)
            members.add(identity)
            queue.extend(adjacency[identity] - visited)
        components.append(members)
    return comparison_by_pair, components


def _graph_summary(pairs) -> dict:
    comparison_by_pair, components = _pair_identity_graph(pairs)
    summarized = []
    for members in components:
        selected = []
        linked_images = set()
        for index, pair in enumerate(pairs):
            if comparison_by_pair[index] == "UNKNOWN":
                continue
            left = pair["left"]["image"]["provider_binding"]["individual_id"]
            right = pair["right"]["image"]["provider_binding"]["individual_id"]
            if left in members and right in members:
                selected.append(index)
                linked_images.update((
                    pair["left"]["image"]["image_id"],
                    pair["right"]["image"]["image_id"],
                ))
        counts = Counter(comparison_by_pair[index] for index in selected)
        summarized.append({
            "identity_count": len(members),
            "pair_image_count": len(linked_images),
            "pair_count": len(selected),
            "provider_pair_identity_comparison": {
                key: counts[key] for key in ("SAME", "DIFF")
            },
        })
    return {
        "identity_component_count": len(summarized),
        "unknown_pair_count": comparison_by_pair.count("UNKNOWN"),
        "components_by_identity_count_desc": sorted(
            summarized, key=lambda component: (-component["identity_count"], -component["pair_count"])
        ),
        "partition_note": (
            "If every pair is retained and each pair-connected component stays intact, these "
            "components constrain identity-disjoint partitions; no split or roles are selected."
        ),
    }


def _allocation_support(pairs) -> dict:
    comparisons = Counter(
        _pair_comparison(pair["left"]["image"], pair["right"]["image"])
        for pair in pairs
    )
    bound_images = {}
    for pair in pairs:
        for endpoint in (pair["left"]["image"], pair["right"]["image"]):
            binding = endpoint["provider_binding"]
            if binding["status"] == "BOUND":
                bound_images[binding["image_id"]] = binding

    images_by_source = defaultdict(set)
    for image_id, binding in bound_images.items():
        images_by_source[binding["source"]].add(image_id)
    encounter_groups = {
        (binding["source"], binding["encounter_id"])
        for binding in bound_images.values()
    }
    known_encounter_groups = {
        group for group in encounter_groups if not _is_unknown(group[1])
    }

    assessor_support = {}
    for annotator in ("annotator_a", "annotator_b"):
        numeric_values = {field: set() for field in NUMERIC_FIELDS}
        numeric_observed = Counter()
        viewpoints = Counter()
        statuses = Counter()
        response_status = Counter()
        for pair in pairs:
            response = pair["raw_annotations"][annotator]
            status = pair["annotation_completeness_by_annotator"][annotator]
            statuses[status] += 1
            if response is None:
                response_status["MISSING"] += 1
                continue
            response_status["PRESENT"] += 1
            viewpoints[response.get("viewpoint_compatibility_class", "")] += 1
            for field in NUMERIC_FIELDS:
                value = response.get(field, "")
                if value.strip():
                    numeric_observed[field] += 1
                    numeric_values[field].add(Decimal(value))
        assessor_support[annotator] = {
            "response_status_counts": dict(sorted(response_status.items())),
            "annotation_completeness_status_counts": dict(sorted(statuses.items())),
            "numeric_fields": {
                field: {
                    "observed_count": numeric_observed[field],
                    "distinct_value_count": len(numeric_values[field]),
                }
                for field in NUMERIC_FIELDS
            },
            "viewpoint_category_counts": dict(sorted(viewpoints.items())),
        }

    return {
        "pair_count": len(pairs),
        "pair_identity_reference_comparison_counts": {
            key: comparisons[key] for key in ("SAME", "DIFF", "UNKNOWN")
        },
        "provider_support": {
            "unique_image_count": len(bound_images),
            "unique_identity_count": len({
                binding["individual_id"] for binding in bound_images.values()
            }),
            "unique_source_count": len(images_by_source),
            "known_source_encounter_group_count": len(known_encounter_groups),
            "unknown_encounter_image_count": sum(
                _is_unknown(binding["encounter_id"]) for binding in bound_images.values()
            ),
            "unique_image_counts_by_source": {
                source: len(image_ids) for source, image_ids in sorted(images_by_source.items())
            },
        },
        "assessor_support": assessor_support,
    }


def _role_overlap(fitting_pairs, validation_pairs) -> dict:
    def metadata(pairs):
        encounters, hashes = set(), set()
        for pair in pairs:
            for endpoint in (pair["left"]["image"], pair["right"]["image"]):
                binding = endpoint["provider_binding"]
                if not _is_unknown(binding["encounter_id"]):
                    encounters.add((binding["source"], binding["encounter_id"]))
                digest = endpoint["display_file"].get("sha256")
                if digest:
                    hashes.add(digest)
        return encounters, hashes

    fitting_encounters, fitting_hashes = metadata(fitting_pairs)
    validation_encounters, validation_hashes = metadata(validation_pairs)
    return {
        "known_source_encounter_group_overlap_count": len(fitting_encounters & validation_encounters),
        "verified_display_hash_overlap_count": len(fitting_hashes & validation_hashes),
        "near_duplicates": "NOT_ASSESSED",
        "guarantee": "Overlap counts do not establish absence of leakage or near-duplicates.",
    }


def _allocation_candidate(pairs, fold_by_identity: Mapping, k: int, *, exclude_cross_role: bool) -> dict:
    ordered_pairs = sorted(pairs, key=lambda pair: pair["raw_linkage"]["canonical_pair_id"])
    fold_names = [f"fold_{index + 1}" for index in range(k)]
    folds = []
    validated = {}
    for fold in fold_names:
        pairs_by_role = {role: [] for role in ("fitting", "validation", "excluded_cross_role")}
        for pair in ordered_pairs:
            endpoint_folds = [
                fold_by_identity[endpoint["image"]["provider_binding"]["individual_id"]]
                for endpoint in (pair["left"], pair["right"])
            ]
            held_out_count = endpoint_folds.count(fold)
            if held_out_count == 2:
                role = "validation"
            elif held_out_count == 1 and exclude_cross_role:
                role = "excluded_cross_role"
            else:
                role = "fitting"
            pairs_by_role[role].append(pair)
        validated.update({
            pair["raw_linkage"]["canonical_pair_id"]: pair
            for pair in pairs_by_role["validation"]
        })
        fitting_pairs, validation_pairs = pairs_by_role["fitting"], pairs_by_role["validation"]
        folds.append({
            "fold": fold,
            "pair_ids_by_role": {
                role: [pair["raw_linkage"]["canonical_pair_id"] for pair in role_pairs]
                for role, role_pairs in pairs_by_role.items()
            },
            "support_by_role": {
                role: _allocation_support(role_pairs)
                for role, role_pairs in pairs_by_role.items()
            },
            "fitting_validation_overlap": _role_overlap(fitting_pairs, validation_pairs),
        })
    union_pairs = [validated[pair_id] for pair_id in sorted(validated)]
    return {
        "status": "SUPPORTED_CANDIDATE",
        "candidate_fold_by_identity": dict(sorted(fold_by_identity.items())),
        "folds": folds,
        "oof_validation_union": {
            "pair_ids": sorted(validated),
            "support": _allocation_support(union_pairs),
        },
        "never_validated_pair_ids": sorted(
            pair["raw_linkage"]["canonical_pair_id"]
            for pair in ordered_pairs
            if pair["raw_linkage"]["canonical_pair_id"] not in validated
        ),
    }


def _allocation_feasibility(images, pairs) -> dict:
    methods = {
        "identity_assignment": {
            "method": "Sorted provider identity IDs shuffled with local random.Random(seed), then assigned round-robin; pairs touching exactly one held-out endpoint are excluded.",
            "seed": ALLOCATION_SEED,
            "seed_used": True,
            "k_candidates": list(ALLOCATION_K_CANDIDATES),
            "by_k": {},
        },
        "intact_identity_components": {
            "method": "Connected identity components sorted by descending pair count then member IDs, greedily assigned to the least-pair-loaded fold; all component pairs stay intact.",
            "seed": ALLOCATION_SEED,
            "seed_used": False,
            "k_candidates": list(ALLOCATION_K_CANDIDATES),
            "by_k": {},
        },
    }
    unbound = [row for row in images if row["provider_binding"]["status"] != "BOUND"]
    if unbound:
        reasons = Counter(row["provider_binding"].get("reason", "unknown") for row in unbound)
        reason = {
            "code": "UNBOUND_PROVIDER_BINDINGS",
            "unbound_image_count": len(unbound),
            "unbound_reasons": dict(sorted(reasons.items())),
        }
        for method in methods.values():
            method["by_k"] = {
                str(k): {"status": "BLOCKED_UNBOUND_PROVIDER_BINDINGS", "reason": reason}
                for k in ALLOCATION_K_CANDIDATES
            }
        return {
            "status": "CANDIDATE_GENERATION_BLOCKED_UNBOUND_PROVIDER_BINDINGS",
            "allocation_semantics": "CANDIDATES_ONLY_NOT_LEARNING_ROLES",
            "seed": ALLOCATION_SEED,
            "k_candidates": list(ALLOCATION_K_CANDIDATES),
            "block_reason": reason,
            "methods": methods,
        }

    identities = sorted({row["provider_binding"]["individual_id"] for row in images})
    comparison_by_pair, components = _pair_identity_graph(pairs)
    ordered_pairs = sorted(pairs, key=lambda pair: pair["raw_linkage"]["canonical_pair_id"])
    component_pair_counts = {
        frozenset(members): sum(
            comparison != "UNKNOWN"
            and pair["left"]["image"]["provider_binding"]["individual_id"] in members
            and pair["right"]["image"]["provider_binding"]["individual_id"] in members
            for pair, comparison in zip(pairs, comparison_by_pair)
        )
        for members in components
    }

    for k in ALLOCATION_K_CANDIDATES:
        if len(identities) < k:
            methods["identity_assignment"]["by_k"][str(k)] = {
                "status": "UNSUPPORTED_K",
                "available_identity_count": len(identities),
                "required_identity_count": k,
                "reason": "Fewer provider identities than the requested fold count; K was not reduced.",
            }
        else:
            shuffled = identities.copy()
            random.Random(ALLOCATION_SEED).shuffle(shuffled)
            identity_folds = {
                identity: f"fold_{index % k + 1}"
                for index, identity in enumerate(shuffled)
            }
            methods["identity_assignment"]["by_k"][str(k)] = _allocation_candidate(
                ordered_pairs, identity_folds, k, exclude_cross_role=True
            )

        if len(components) < k:
            methods["intact_identity_components"]["by_k"][str(k)] = {
                "status": "UNSUPPORTED_K",
                "available_component_count": len(components),
                "required_component_count": k,
                "reason": "Fewer intact identity components than the requested fold count; K was not reduced.",
            }
        else:
            ordered_components = sorted(
                components,
                key=lambda members: (
                    -component_pair_counts[frozenset(members)], tuple(sorted(members))
                ),
            )
            pair_loads = [0] * k
            component_folds = {}
            for members in ordered_components:
                fold_index = min(range(k), key=lambda index: (pair_loads[index], index))
                for identity in members:
                    component_folds[identity] = f"fold_{fold_index + 1}"
                pair_loads[fold_index] += component_pair_counts[frozenset(members)]
            methods["intact_identity_components"]["by_k"][str(k)] = _allocation_candidate(
                ordered_pairs, component_folds, k, exclude_cross_role=False
            )

    supported = any(
        candidate["status"] == "SUPPORTED_CANDIDATE"
        for method in methods.values() for candidate in method["by_k"].values()
    )
    return {
        "status": "CANDIDATE_METADATA_AVAILABLE" if supported else "NO_SUPPORTED_K",
        "allocation_semantics": "CANDIDATES_ONLY_NOT_LEARNING_ROLES",
        "seed": ALLOCATION_SEED,
        "k_candidates": list(ALLOCATION_K_CANDIDATES),
        "methods": methods,
    }


def summarize_legacy_resources(
    resources: Mapping,
    inventory: Mapping,
    *,
    recorded_image_ids=frozenset(),
    recorded_identity_ids=frozenset(),
) -> dict:
    """Summarize source capacity and missingness without qualifying labels or assigning roles."""
    recorded_image_ids = set(recorded_image_ids)
    recorded_identity_ids = set(recorded_identity_ids)
    images = resources["execution_images"]
    pairs = resources["pairs"]
    bound_images = [row for row in images if row["provider_binding"]["status"] == "BOUND"]
    bound_ids = {row["provider_binding"]["image_id"] for row in bound_images}
    bound_identity_ids = {row["provider_binding"]["individual_id"] for row in bound_images}
    pair_comparisons = Counter(
        _pair_comparison(pair["left"]["image"], pair["right"]["image"])
        for pair in pairs
    )

    known_encounters = defaultdict(set)
    unknown_encounter_images = 0
    for row in bound_images:
        binding = row["provider_binding"]
        encounter = binding["encounter_id"]
        if _is_unknown(encounter):
            unknown_encounter_images += 1
        else:
            known_encounters[(binding["source"], encounter)].add(binding["individual_id"])
    multi_identity_encounters = sum(len(identities) > 1 for identities in known_encounters.values())

    rater_status = {}
    all_raw_responses = {
        annotator: [pair["raw_annotations"][annotator] for pair in pairs]
        for annotator in ("annotator_a", "annotator_b")
    }
    for annotator, responses in all_raw_responses.items():
        present = [row for row in responses if row is not None]
        numeric_missing = {
            field: sum(not row.get(field, "").strip() for row in present)
            for field in NUMERIC_FIELDS
        }
        view = [row.get("viewpoint_compatibility_class", "") for row in present]
        rater_status[annotator] = {
            "response_status_counts": {"PRESENT": len(present), "MISSING": len(responses) - len(present)},
            "source_annotation_completeness_counts": dict(sorted(Counter(
                pair["annotation_completeness_by_annotator"][annotator] for pair in pairs
            ).items())),
            "technical_problem_count": sum(row.get("technical_problem_flag", "").strip().lower() == "yes" for row in present),
            "numeric_missing_value_counts": numeric_missing,
            "viewpoint_raw_category_counts": dict(sorted(Counter(view).items())),
            "viewpoint_explicit_unknown_count": sum(value.strip().upper() == "UNKNOWN" for value in view),
        }

    agreement = {}
    for field in (*NUMERIC_FIELDS, "viewpoint_compatibility_class"):
        same = different = not_comparable = 0
        for pair in pairs:
            left = pair["raw_annotations"]["annotator_a"]
            right = pair["raw_annotations"]["annotator_b"]
            if left is None or right is None:
                not_comparable += 1
                continue
            value_a, value_b = left.get(field, ""), right.get(field, "")
            if not value_a.strip() or not value_b.strip():
                not_comparable += 1
            elif field in NUMERIC_FIELDS:
                same += Decimal(value_a) == Decimal(value_b)
                different += Decimal(value_a) != Decimal(value_b)
            else:
                same += value_a == value_b
                different += value_a != value_b
        agreement[field] = {
            "comparable_count": same + different,
            "same_count": same,
            "different_count": different,
            "not_comparable_count": not_comparable,
        }

    cohort_summaries = {}
    cohort_identities = {}
    cohort_image_ids = {}
    for name, cohort in resources["cohorts"].items():
        records = cohort["records"]
        bound = [record for record in records if record["source_binding"]["status"] == "BOUND"]
        image_ids = {record["source_binding"]["image_id"] for record in bound}
        identity_ids = {record["source_binding"]["individual_id"] for record in bound}
        cohort_image_ids[name], cohort_identities[name] = image_ids, identity_ids
        raw_rows = [record["raw_annotations"] for record in records]
        status = Counter(row.get("annotation_status", "") for row in raw_rows)
        cohort_summaries[name] = {
            "annotation_row_count": len(records),
            "provider_bound_image_count": len(bound),
            "unbound_record_count": len(records) - len(bound),
            "provider_identity_count": len(identity_ids),
            "source_image_file_available_count": sum(
                record["source_binding"].get("file_available", False) for record in bound
            ),
            "annotation_display_file_count": sum(
                record["display_file"] is not None and record["display_file"]["exists"]
                for record in records
            ),
            "annotation_status_counts": dict(sorted(status.items())),
            "source_field_distributions": {
                field: _field_distribution(records, field) for field in VIEW_FIELDS
            },
            "overlap_with_pair_images": len(image_ids & bound_ids),
            "overlap_with_pair_identities": len(identity_ids & bound_identity_ids),
            "overlap_with_recorded_exposure": {
                "image_count": len(image_ids & recorded_image_ids),
                "identity_count": len(identity_ids & recorded_identity_ids),
            },
            "input_condition": "AS_RECORDED_UNVERIFIED",
        }
    phase4, phase6 = "phase4_original_500", "phase6_unique_500"
    cohort_overlap = {
        "shared_provider_image_count": len(cohort_image_ids[phase4] & cohort_image_ids[phase6]),
        "shared_provider_identity_count": len(cohort_identities[phase4] & cohort_identities[phase6]),
    }
    legacy_image_ids = bound_ids | set().union(*cohort_image_ids.values())
    legacy_identity_ids = bound_identity_ids | set().union(*cohort_identities.values())
    inventory_by_image = {row["image_id"]: row for row in inventory["images"]}
    provider_source_image_counts = Counter(
        inventory_by_image[image_id]["source"] for image_id in legacy_image_ids
    )

    unbound = Counter(
        row["provider_binding"].get("reason", "unknown")
        for row in images if row["provider_binding"]["status"] != "BOUND"
    )
    unbound_identity_references = Counter(
        row["frozen_identity_reference"]["source_identity_label"]
        for row in images
        if row["provider_binding"]["status"] != "BOUND" and row["frozen_identity_reference"]
    )
    exposure_pair_count = sum(
        pair["left"]["image"]["provider_binding"]["status"] == "BOUND"
        and pair["left"]["image"]["provider_binding"]["image_id"] in recorded_image_ids
        or pair["right"]["image"]["provider_binding"]["status"] == "BOUND"
        and pair["right"]["image"]["provider_binding"]["image_id"] in recorded_image_ids
        for pair in pairs
    )

    return {
        "schema_version": "pferi.legacy_resource_capacity.1",
        "method_version": resources["method_version"],
        "status": "METADATA_ONLY_NOT_QUALIFIED",
        "input_condition": resources["input_condition"],
        "partition_selection": "NO_PARTITION_SELECTED",
        "roles_assigned": False,
        "image_capacity": {
            "execution_image_count": len(images),
            "provider_bound_image_count": len(bound_images),
            "unbound_image_count": len(images) - len(bound_images),
            "unbound_reasons": dict(sorted(unbound.items())),
            "unbound_frozen_identity_reference_counts": dict(sorted(unbound_identity_references.items())),
            "provider_identity_count": len(bound_identity_ids),
            "input_condition": INPUT_CONDITION,
        },
        "pair_capacity": {
            "pair_count": len(pairs),
            "unique_linked_image_count": len({
                image for pair in pairs for image in (
                    pair["left"]["image"]["image_id"], pair["right"]["image"]["image_id"]
                )
            }),
            "provider_identity_reference_comparison_counts": {
                key: pair_comparisons[key] for key in ("SAME", "DIFF", "UNKNOWN")
            },
            "pairs_with_any_recorded_exposure_image": exposure_pair_count,
        },
        "acquisition_capacity": {
            "known_source_encounter_group_count": len(known_encounters),
            "multi_identity_source_encounter_group_count": multi_identity_encounters,
            "unknown_encounter_image_count": unknown_encounter_images,
            "identity_count": len(bound_identity_ids),
        },
        "recorded_exposure": {
            "linked_image_count": len(bound_ids & recorded_image_ids),
            "linked_identity_count": len(bound_identity_ids & recorded_identity_ids),
            "exposure_image_count": len(recorded_image_ids),
            "exposure_identity_count": len(recorded_identity_ids),
            "historical_access": "AS_RECORDED_IN_ACTIVE_INSPECTOR_LEDGER",
        },
        "legacy_annotation_union": {
            "provider_bound_image_count": len(legacy_image_ids),
            "provider_identity_count": len(legacy_identity_ids),
            "provider_bound_image_counts_by_resource": {
                "structural_oracle_pairs": len(bound_ids),
                **{
                    name: len(image_ids)
                    for name, image_ids in cohort_image_ids.items()
                },
            },
            "provider_bound_image_counts_by_source": dict(sorted(provider_source_image_counts.items())),
            "recorded_exposure_overlap": {
                "image_count": len(legacy_image_ids & recorded_image_ids),
                "identity_count": len(legacy_identity_ids & recorded_identity_ids),
            },
            "outside_recorded_exposure": {
                "image_count": len(legacy_image_ids - recorded_image_ids),
                "identity_count": len(legacy_identity_ids - recorded_identity_ids),
            },
            "legacy_annotation_identities_outside_recorded_exposure_count": len(
                legacy_identity_ids - recorded_identity_ids
            ),
            "outside_recorded_exposure_interpretation": (
                "Legacy annotation presence for these identities does not certify them as a fresh evaluation reserve."
            ),
        },
        "paired_rater_descriptives_not_accuracy": {
            "response_status_by_annotator": rater_status,
            "exact_or_numeric_agreement_by_field": agreement,
        },
        "annotation_cohorts": cohort_summaries,
        "phase4_phase6_overlap": cohort_overlap,
        "phase7a_index": {
            "status": "DERIVATIVE_INDEX_NOT_ADDITIONAL_EXAMPLES",
            "row_count": resources["phase7a_index"]["row_count"],
            "source_phase_counts": dict(sorted(Counter(
                row["source_phase"] for row in resources["phase7a_index"]["raw_rows"]
            ).items())),
        },
        "pair_graph": _graph_summary(pairs),
        "allocation_feasibility": _allocation_feasibility(images, pairs),
        "interpretation": (
            "Provider identity references describe pair capacity only; raw legacy annotations "
            "remain separate from provider bindings. Agreement is descriptive, and no training "
            "target, split, or role was assigned."
        ),
    }


READINESS_REVIEWERS = tuple(f"reviewer_{code}" for code in "ABCD")
READINESS_DECISIONS = {"review_ready", "not_review_ready", "uncertain"}
READINESS_RESPONSE_FIELDS = {
    "review_packet_id", "raw_reviewer_response_id", "review_decision", "reason_codes",
    "confidence", "optional_note", "submitted_at_utc", "technical_problem_flag",
}
READINESS_HISTORICAL_SOURCE_ID = "historical_pair_readiness_resources"
READINESS_OWNER_SOURCE_ID = "owner_supplied_task15i_development_screen"
READINESS_OWNER_RESPONSES = "owner_supplied/task15i_development_screen/accepted_raw_responses.csv"
READINESS_IMAGE_ROOT = "data/frozen/pferi_v2/lynx-wild/images"
READINESS_COHORTS = {
    "formal": {
        "linkage": "artifacts/transfers/pferi_v2/review/formal_reviewer_packages/restricted/restricted_linkage.csv",
        "asset_map": "artifacts/transfers/pferi_v2/review/formal_reviewer_packages/restricted/restricted_asset_map.csv",
        "assignment": "artifacts/transfers/pferi_v2/review/formal_reviewer_packages/restricted/restricted_assignment.csv",
        "roster": "artifacts/transfers/pferi_v2/review/formal_reviewer_packages/restricted/restricted_four_reviewer_roster.csv",
        "response_root": "artifacts/transfers/pferi_v2/review/formal_reviewer_packages/candidate_reviewer_packages/final_submissions",
        "image_manifest": "data/frozen/pferi_v2/lynx-wild/manifest.csv",
    },
    "development": {
        "linkage": "artifacts/transfers/pferi_v2/review/task15i_reviewer_packages/restricted/restricted_linkage.csv",
        "asset_map": "artifacts/transfers/pferi_v2/review/task15i_reviewer_packages/restricted/restricted_asset_map.csv",
        "assignment": "artifacts/transfers/pferi_v2/review/task15i_reviewer_packages/restricted/restricted_assignment.csv",
        "roster": "artifacts/transfers/pferi_v2/review/task15i_reviewer_packages/restricted/restricted_four_reviewer_roster.csv",
        "response_root": "archive/pferi_v2/task_runs/model_development/review",
        "response_suffix": "_completed",
        "execution_manifest": "archive/pferi_v2/task_runs/model_development/2026-07-26_task15i_blinded_release_inputs_v1/restricted/selected_image_execution_manifest.csv",
    },
    "calibration": {
        "linkage": "archive/pferi_v2/task_runs/model_development/2026-07-27_task15l_calibration_collection_freeze_v1/reviewer_packages/restricted/restricted_linkage.csv",
        "asset_map": "archive/pferi_v2/task_runs/model_development/2026-07-27_task15l_calibration_collection_freeze_v1/reviewer_packages/restricted/restricted_asset_map.csv",
        "assignment": "archive/pferi_v2/task_runs/model_development/2026-07-27_task15l_calibration_collection_freeze_v1/reviewer_packages/restricted/restricted_assignment.csv",
        "roster": "archive/pferi_v2/task_runs/model_development/2026-07-27_task15l_calibration_collection_freeze_v1/reviewer_packages/restricted/restricted_four_reviewer_roster.csv",
        "response_root": "archive/pferi_v2/task_runs/model_development/2026-07-27_task15l_calibration_final_v1/Task15L_CALIBRATION_FINAL",
        "response_suffix": "_completed",
        "execution_manifest": "archive/pferi_v2/task_runs/model_development/2026-07-27_task15l_calibration_collection_freeze_v1/restricted/selected_image_execution_manifest.csv",
    },
}


def _read_readiness_csv(root: Path, relative: str, fields: set[str]) -> tuple[list[dict], dict]:
    path = root / relative
    if not path.is_file():
        raise ValueError(f"readiness resource is missing: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError(f"readiness resource has duplicate CSV headers: {path}")
        missing = fields - set(headers)
        if missing:
            raise ValueError(f"readiness resource {path} is missing headers: {sorted(missing)}")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"readiness resource has extra CSV fields: {path}")
    return rows, {"path": relative, "sha256": sha256_file(path), "row_count": len(rows)}


def _readiness_image_bindings(root: Path, cohort_name: str, cohort: dict, tables: dict) -> dict:
    asset_rows = tables["asset_map"]
    by_image = defaultdict(list)
    by_image_hashes = {}
    for number, row in enumerate(asset_rows, 2):
        image_id = _text(row, "image_id", f"{cohort_name} asset map row {number}")
        source_hash = _text(row, "source_content_sha256", f"{cohort_name} asset map row {number}")
        rendered_hash = _text(row, "rendered_content_sha256", f"{cohort_name} asset map row {number}")
        if re.fullmatch(r"[0-9a-f]{64}", source_hash) is None or re.fullmatch(r"[0-9a-f]{64}", rendered_hash) is None:
            raise ValueError(f"{cohort_name} asset map row {number} has an invalid content hash")
        hashes = (source_hash, rendered_hash)
        if image_id in by_image_hashes and by_image_hashes[image_id] != hashes:
            raise ValueError(f"{cohort_name} image {image_id!r} has inconsistent asset-map hashes")
        by_image_hashes[image_id] = hashes
        by_image[image_id].append(row)

    linked_ids = {
        image_id
        for row in tables["linkage"]
        for image_id in (row["left_image_id"], row["right_image_id"])
    }
    missing_assets = linked_ids - by_image.keys()
    if missing_assets:
        raise ValueError(f"{cohort_name} linkage has image IDs absent from the asset map: {sorted(missing_assets)}")

    image_rows = {}
    if "image_manifest" in cohort:
        manifest = {}
        for number, row in enumerate(tables["image_manifest"], 2):
            digest = row.get("final_freeze_sha256", "")
            image_path = row.get("final_freeze_image_path", "")
            if not digest or not image_path:
                continue
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"{cohort_name} frozen manifest row {number} has an invalid final_freeze_sha256")
            manifest.setdefault(digest, []).append(image_path)
        execution_rows = None
    else:
        execution_rows = _unique(tables["execution_manifest"], "image_id", f"{cohort_name} execution manifest")
        manifest = None

    for image_id in sorted(linked_ids):
        source_hash, rendered_hash = by_image_hashes[image_id]
        if manifest is None:
            execution = execution_rows.get(image_id)
            if execution is None:
                raise ValueError(f"{cohort_name} linkage image {image_id!r} is absent from its execution manifest")
            expected_hash = _text(execution, "content_sha256", f"{cohort_name} execution image {image_id!r}")
            if expected_hash != source_hash:
                raise ValueError(f"{cohort_name} image {image_id!r} source hash disagrees with its execution manifest")
            relative_path = _text(execution, "image_path_relative", f"{cohort_name} execution image {image_id!r}")
        else:
            paths = manifest.get(source_hash, [])
            if not paths:
                raise ValueError(f"{cohort_name} image {image_id!r} source hash is absent from the frozen manifest")
            if len(set(paths)) != 1:
                raise ValueError(f"{cohort_name} image {image_id!r} source hash has ambiguous frozen manifest paths")
            relative_path = paths[0]
            expected_hash = source_hash
        filename = PurePosixPath(relative_path.replace("\\", "/")).name
        if not filename or filename in {".", ".."}:
            raise ValueError(f"{cohort_name} image {image_id!r} has an invalid saved image path")
        if "image_manifest" in cohort:
            image_path = root / READINESS_IMAGE_ROOT / filename
        else:
            image_path = root.joinpath(*PurePosixPath(source_path(relative_path)).parts)
        if not image_path.resolve().is_relative_to(root):
            raise ValueError(f"{cohort_name} image {image_id!r} path escapes the readiness root: {image_path}")
        if not image_path.is_file():
            raise ValueError(f"{cohort_name} image {image_id!r} source file is missing: {image_path}")
        actual_hash = sha256_file(image_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"{cohort_name} image {image_id!r} source file hash mismatch at {image_path}: "
                f"manifest={expected_hash}, actual={actual_hash}"
            )
        image_rows[image_id] = {
            "image_id": image_id,
            "image_path": str(image_path.relative_to(root)),
            "source_content_sha256": source_hash,
            "rendered_content_sha256": rendered_hash,
            "source_input_status": "SOURCE_INPUT_VERIFIED",
            "reviewed_display_status": "NOT_RETAINED",
            "asset_map_rows": by_image[image_id],
        }
    return image_rows


def load_readiness_resources(
    root: Path, *, source_id: str = READINESS_HISTORICAL_SOURCE_ID,
) -> dict:
    """Load preserved raw pair-readiness responses and verify their saved source-image bindings."""
    if source_id not in {READINESS_HISTORICAL_SOURCE_ID, READINESS_OWNER_SOURCE_ID}:
        raise ValueError(f"unknown readiness source ID: {source_id!r}")
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"readiness resource root is not a directory: {root}")
    cohorts = {}
    source_files = {}
    seen_response_ids = set()
    cohort_specs = READINESS_COHORTS if source_id == READINESS_HISTORICAL_SOURCE_ID else {
        "development": READINESS_COHORTS["development"]
    }
    for cohort_name, spec in cohort_specs.items():
        cohort_files = {
            "linkage": spec["linkage"],
            "asset_map": spec["asset_map"],
            "assignment": spec["assignment"],
            "roster": spec["roster"],
            **({"image_manifest": spec["image_manifest"]} if "image_manifest" in spec else {
                "execution_manifest": spec["execution_manifest"]
            }),
        }
        tables = {}
        for name, relative in cohort_files.items():
            fields = {
                "linkage": {"review_packet_id", "canonical_pair_id", "left_image_id", "right_image_id", "reviewer_assignment_id"},
                "asset_map": {"reviewer_code", "asset_token", "image_id", "source_content_sha256", "rendered_content_sha256"},
                "assignment": {
                    "review_packet_id", "canonical_pair_id", "reviewer_assignment_id", "reviewer_code",
                    "left_image_id", "right_image_id", "left_asset_token", "right_asset_token",
                },
                "roster": {"reviewer_code", "restricted_person_name"},
                "image_manifest": {"final_freeze_sha256", "final_freeze_image_path"},
                "execution_manifest": {"image_id", "image_path_relative", "content_sha256"},
            }[name]
            tables[name], source_files[f"{cohort_name}.{name}"] = _read_readiness_csv(root, relative, fields)
        packet_by_id = _unique(tables["linkage"], "review_packet_id", f"{cohort_name} linkage")
        _unique(tables["linkage"], "reviewer_assignment_id", f"{cohort_name} linkage")
        assignment_by_packet = _unique(tables["assignment"], "review_packet_id", f"{cohort_name} assignment")
        roster_by_code = _unique(tables["roster"], "reviewer_code", f"{cohort_name} roster")
        allowed_reviewers = {reviewer.casefold() for reviewer in READINESS_REVIEWERS}
        reviewer_by_code = {}
        for code, row in roster_by_code.items():
            reviewer = _text(row, "restricted_person_name", f"{cohort_name} roster").casefold()
            if reviewer not in allowed_reviewers:
                raise ValueError(f"{cohort_name} roster has an unknown reviewer alias")
            if reviewer in reviewer_by_code.values():
                raise ValueError(f"{cohort_name} roster maps multiple reviewer codes to the same alias")
            reviewer_by_code[code] = reviewer
        if set(reviewer_by_code.values()) != allowed_reviewers:
            raise ValueError(f"{cohort_name} roster does not map exactly to the four reviewer files")
        asset_by_reviewer_token = {}
        for number, row in enumerate(tables["asset_map"], 2):
            reviewer_code = _text(row, "reviewer_code", f"{cohort_name} asset map row {number}")
            asset_token = _text(row, "asset_token", f"{cohort_name} asset map row {number}")
            key = (reviewer_code, asset_token)
            if key in asset_by_reviewer_token:
                raise ValueError(f"{cohort_name} asset map contains duplicate reviewer asset token {key!r}")
            asset_by_reviewer_token[key] = _text(row, "image_id", f"{cohort_name} asset map row {number}")
        expected_reviewer_by_packet = {}
        for packet_id, linkage in packet_by_id.items():
            assignment = assignment_by_packet.get(packet_id)
            if assignment is None:
                raise ValueError(f"{cohort_name} linkage packet {packet_id!r} is absent from its assignment")
            for field in (
                "canonical_pair_id", "reviewer_assignment_id", "left_image_id", "right_image_id",
            ):
                if assignment[field] != linkage[field]:
                    raise ValueError(f"{cohort_name} assignment packet {packet_id!r} disagrees on {field}")
            reviewer_code = _text(assignment, "reviewer_code", f"{cohort_name} assignment packet {packet_id!r}")
            if reviewer_code not in reviewer_by_code:
                raise ValueError(f"{cohort_name} assignment packet {packet_id!r} has an unknown reviewer code")
            for side in ("left", "right"):
                token = _text(assignment, f"{side}_asset_token", f"{cohort_name} assignment packet {packet_id!r}")
                mapped_image_id = asset_by_reviewer_token.get((reviewer_code, token))
                if mapped_image_id != linkage[f"{side}_image_id"]:
                    raise ValueError(f"{cohort_name} assignment packet {packet_id!r} has an invalid {side} asset binding")
            expected_reviewer_by_packet[packet_id] = reviewer_by_code[reviewer_code]
        unknown_assignments = assignment_by_packet.keys() - packet_by_id.keys()
        if unknown_assignments:
            raise ValueError(f"{cohort_name} assignment contains unknown review_packet_ids: {sorted(unknown_assignments)}")
        linkage_by_pair = defaultdict(list)
        for row in tables["linkage"]:
            linkage_by_pair[_text(row, "canonical_pair_id", f"{cohort_name} linkage")].append(row)
        image_rows = _readiness_image_bindings(root, cohort_name, spec, tables)
        responses_by_packet = {}
        if source_id == READINESS_OWNER_SOURCE_ID:
            rows, record = _read_readiness_csv(
                root, READINESS_OWNER_RESPONSES, READINESS_RESPONSE_FIELDS | {"reviewer_code"},
            )
            source_files[f"{cohort_name}.owner_responses"] = record
            rows_by_reviewer = {reviewer.casefold(): [] for reviewer in READINESS_REVIEWERS}
            for number, response in enumerate(rows, 2):
                packet_id = _text(response, "review_packet_id", f"{cohort_name} owner response row {number}")
                assignment = assignment_by_packet.get(packet_id)
                if assignment is None:
                    raise ValueError(f"{cohort_name} owner responses contain unknown review_packet_id {packet_id!r}")
                reviewer_code = _text(response, "reviewer_code", f"{cohort_name} owner response {packet_id!r}")
                reviewer = reviewer_by_code.get(reviewer_code)
                if reviewer is None:
                    raise ValueError(f"{cohort_name} owner response {packet_id!r} has an unknown reviewer code")
                if reviewer_code != assignment["reviewer_code"]:
                    raise ValueError(f"{cohort_name} owner response for packet {packet_id!r} is in the wrong reviewer assignment")
                linkage = packet_by_id[packet_id]
                for field in (
                    "reviewer_assignment_id", "canonical_pair_id", "left_image_id", "right_image_id",
                ):
                    if field in response and response[field] != linkage[field]:
                        raise ValueError(f"{cohort_name} owner response packet {packet_id!r} disagrees on {field}")
                rows_by_reviewer[reviewer].append(response)
        else:
            rows_by_reviewer = {}
            for reviewer in READINESS_REVIEWERS:
                reviewer_code = reviewer.removeprefix("reviewer_")
                response_path = f"{spec['response_root']}/reviewer_{reviewer_code}{spec.get('response_suffix', '')}/raw_responses.csv"
                rows_by_reviewer[reviewer.casefold()], record = _read_readiness_csv(
                    root, response_path, READINESS_RESPONSE_FIELDS,
                )
                source_files[f"{cohort_name}.{reviewer}"] = record

        for reviewer in READINESS_REVIEWERS:
            rows = rows_by_reviewer[reviewer.casefold()]
            by_packet = _unique(rows, "review_packet_id", f"{cohort_name} {reviewer} responses")
            unknown = by_packet.keys() - packet_by_id.keys()
            if unknown:
                raise ValueError(f"{cohort_name} {reviewer} responses contain unknown review_packet_ids: {sorted(unknown)}")
            for packet_id, response in by_packet.items():
                response_id = _text(response, "raw_reviewer_response_id", f"{cohort_name} {reviewer} response {packet_id!r}")
                if response_id in seen_response_ids:
                    raise ValueError(f"duplicate raw_reviewer_response_id across readiness resources: {response_id!r}")
                seen_response_ids.add(response_id)
                if expected_reviewer_by_packet[packet_id] != reviewer.casefold():
                    raise ValueError(f"{cohort_name} response for packet {packet_id!r} is in the wrong reviewer file")
                if packet_id in responses_by_packet:
                    raise ValueError(f"{cohort_name} contains duplicate responses for review_packet_id {packet_id!r}")
                decision = response.get("review_decision")
                if decision not in READINESS_DECISIONS:
                    raise ValueError(f"{cohort_name} {reviewer} response {packet_id!r} has invalid review_decision {decision!r}")
                if response.get("technical_problem_flag") not in {"yes", "no"}:
                    raise ValueError(f"{cohort_name} {reviewer} response {packet_id!r} has invalid technical_problem_flag")
                responses_by_packet[packet_id] = {"reviewer": reviewer, "raw": response}

        pairs = []
        for pair_id, raw_linkages in linkage_by_pair.items():
            assigned_reviewers = {
                expected_reviewer_by_packet[row["review_packet_id"]] for row in raw_linkages
            }
            if len(raw_linkages) != 2 or len(assigned_reviewers) != 2:
                raise ValueError(
                    f"{cohort_name} canonical_pair_id {pair_id!r} must have exactly 2 packets "
                    "assigned to 2 distinct reviewers"
                )
            endpoint_pairs = {(row["left_image_id"], row["right_image_id"]) for row in raw_linkages}
            if len(endpoint_pairs) != 1:
                raise ValueError(f"{cohort_name} canonical_pair_id {pair_id!r} has inconsistent image linkages")
            left_id, right_id = next(iter(endpoint_pairs))
            left, right = image_rows[left_id], image_rows[right_id]
            responses_by_reviewer_for_pair = {reviewer: [] for reviewer in READINESS_REVIEWERS}
            response_status_by_packet = {}
            for link in raw_linkages:
                packet_id = link["review_packet_id"]
                response = responses_by_packet.get(packet_id)
                response_status_by_packet[packet_id] = "PRESENT" if response is not None else "MISSING"
                if response is not None:
                    responses_by_reviewer_for_pair[response["reviewer"]].append(response["raw"])
            pairs.append({
                "cohort": cohort_name,
                "canonical_pair_id": pair_id,
                "raw_linkages": raw_linkages,
                "review_packet_ids": [row["review_packet_id"] for row in raw_linkages],
                "left": {"image": left},
                "right": {"image": right},
                "responses_by_reviewer": responses_by_reviewer_for_pair,
                "response_status_by_packet": response_status_by_packet,
                "current_roles": "UNASSIGNED",
                "current_e_targets_derived": False,
            })
        cohort_source_files = {
            name: source_files[f"{cohort_name}.{name}"] for name in cohort_files
        }
        if source_id == READINESS_HISTORICAL_SOURCE_ID:
            cohort_source_files.update({
                reviewer: source_files[f"{cohort_name}.{reviewer}"] for reviewer in READINESS_REVIEWERS
            })
        cohorts[cohort_name] = {
            "pairs": pairs,
            "images": image_rows,
            "source_files": cohort_source_files,
        }
    resources = {
        "root": str(root),
        "source_id": source_id,
        "cohorts": cohorts,
        "source_files": source_files,
        "current_roles": "UNASSIGNED",
        "current_e_targets_derived": False,
    }
    resources["summary"] = summarize_readiness_resources(resources)
    return resources


def summarize_readiness_resources(resources: Mapping) -> dict:
    """Count raw readiness responses and hash-bound pairs without interpreting their labels."""
    all_pair_hashes, all_image_hashes = set(), set()
    all_rendered_pair_hashes, all_rendered_image_hashes = set(), set()
    all_self_rendered_pairs = 0
    by_cohort = {}
    for cohort_name, cohort in resources["cohorts"].items():
        pair_hashes, image_hashes = set(), set()
        rendered_pair_hashes, rendered_image_hashes = set(), set()
        self_rendered_pairs = 0
        decisions = Counter()
        technical = Counter()
        missing_count = 0
        reviewer_counts = {}
        for reviewer in READINESS_REVIEWERS:
            reviewer_counts[reviewer] = {"decision_counts": Counter(), "technical_problem_count": 0}
        for pair in cohort["pairs"]:
            left_hash = pair["left"]["image"]["source_content_sha256"]
            right_hash = pair["right"]["image"]["source_content_sha256"]
            pair_hashes.add(tuple(sorted((left_hash, right_hash))))
            image_hashes.update((left_hash, right_hash))
            left_rendered_hash = pair["left"]["image"]["rendered_content_sha256"]
            right_rendered_hash = pair["right"]["image"]["rendered_content_sha256"]
            rendered_pair_hashes.add(tuple(sorted((left_rendered_hash, right_rendered_hash))))
            rendered_image_hashes.update((left_rendered_hash, right_rendered_hash))
            self_rendered_pairs += left_rendered_hash == right_rendered_hash
            missing_count += sum(status == "MISSING" for status in pair["response_status_by_packet"].values())
            for reviewer, responses in pair["responses_by_reviewer"].items():
                for response in responses:
                    decision = response["review_decision"]
                    decisions[decision] += 1
                    reviewer_counts[reviewer]["decision_counts"][decision] += 1
                    if (response.get("technical_problem_flag") or "").strip().lower() == "yes":
                        technical[reviewer] += 1
                        reviewer_counts[reviewer]["technical_problem_count"] += 1
        all_pair_hashes.update(pair_hashes)
        all_image_hashes.update(image_hashes)
        all_rendered_pair_hashes.update(rendered_pair_hashes)
        all_rendered_image_hashes.update(rendered_image_hashes)
        all_self_rendered_pairs += self_rendered_pairs
        by_cohort[cohort_name] = {
            "pair_count": len(cohort["pairs"]),
            "unique_unordered_image_hash_pair_count": len(pair_hashes),
            "unique_image_hash_count": len(image_hashes),
            "source_images_verified_count": len(image_hashes),
            "unique_rendered_image_hash_count": len(rendered_image_hashes),
            "unique_unordered_rendered_hash_pair_count": len(rendered_pair_hashes),
            "self_rendered_pair_count": self_rendered_pairs,
            "response_decision_counts": {key: decisions[key] for key in sorted(READINESS_DECISIONS)},
            "technical_problem_count": sum(technical.values()),
            "missing_response_count": missing_count,
            "by_reviewer": {
                reviewer: {
                    **counts,
                    "decision_counts": {key: counts["decision_counts"][key] for key in sorted(READINESS_DECISIONS)},
                }
                for reviewer, counts in reviewer_counts.items()
            },
        }
    return {
        "schema_version": "pferi.readiness_resources.1",
        "source_id": resources["source_id"],
        "cohort_count": len(by_cohort),
        "unique_unordered_image_hash_pair_count": len(all_pair_hashes),
        "unique_image_hash_count": len(all_image_hashes),
        "source_images_verified_count": len(all_image_hashes),
        "unique_rendered_image_hash_count": len(all_rendered_image_hashes),
        "unique_unordered_rendered_hash_pair_count": len(all_rendered_pair_hashes),
        "self_rendered_pair_count": all_self_rendered_pairs,
        "response_decision_counts": {
            decision: sum(counts["response_decision_counts"][decision] for counts in by_cohort.values())
            for decision in sorted(READINESS_DECISIONS)
        },
        "technical_problem_count": sum(counts["technical_problem_count"] for counts in by_cohort.values()),
        "missing_response_count": sum(counts["missing_response_count"] for counts in by_cohort.values()),
        "by_cohort": by_cohort,
        "current_roles": "UNASSIGNED",
        "current_e_targets_derived": False,
        "reviewed_display_bytes": "NOT_RETAINED",
        "overlap_interpretation": "Content-hash overlap across cohorts is counted once globally and does not assert cohort independence.",
    }


def render_readiness_image(source_path: Path, *, source_sha256: str, rendered_sha256: str) -> bytes:
    """Recreate one historical PNG in memory and verify both recorded content hashes."""
    from io import BytesIO

    from PIL import Image, ImageOps

    path = Path(source_path)
    try:
        source_bytes = path.read_bytes()
    except OSError as error:
        raise ValueError(
            f"readiness source read failed at {path}: expected_source_sha256={source_sha256}, "
            "actual_source_sha256=UNAVAILABLE, "
            f"expected_rendered_sha256={rendered_sha256}, actual_rendered_sha256=UNAVAILABLE; {error}"
        ) from error
    actual_source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    if actual_source_sha256 != source_sha256:
        raise ValueError(
            f"readiness source hash mismatch at {path}: "
            f"expected={source_sha256}, actual={actual_source_sha256}"
        )

    try:
        with Image.open(BytesIO(source_bytes)) as opened:
            converted = ImageOps.exif_transpose(opened).convert("RGB")
            try:
                rendered = Image.new("RGB", converted.size)
                try:
                    rendered.paste(converted)
                    output = BytesIO()
                    rendered.save(output, format="PNG", optimize=False)
                    png_bytes = output.getvalue()
                finally:
                    rendered.close()
            finally:
                converted.close()
    except Exception as error:
        raise ValueError(
            f"readiness render failed at {path}: expected_source_sha256={source_sha256}, "
            f"actual_source_sha256={actual_source_sha256}, expected_rendered_sha256={rendered_sha256}, "
            f"actual_rendered_sha256=UNAVAILABLE; {error}"
        ) from error

    actual_rendered_sha256 = hashlib.sha256(png_bytes).hexdigest()
    if actual_rendered_sha256 != rendered_sha256:
        raise ValueError(
            f"readiness rendered hash mismatch at {path}: "
            f"expected={rendered_sha256}, actual={actual_rendered_sha256}"
        )
    return png_bytes


def verify_readiness_displays(resources: Mapping) -> dict:
    """Replay each unique saved source image once and verify its retained display hash."""
    started = time.perf_counter()
    source_bindings = {}
    for cohort in resources["cohorts"].values():
        for image in cohort["images"].values():
            source_hash = image["source_content_sha256"]
            rendered_hash = image["rendered_content_sha256"]
            binding = source_bindings.setdefault(
                source_hash, {"rendered_sha256": rendered_hash, "paths": set()}
            )
            if binding["rendered_sha256"] != rendered_hash:
                raise ValueError(
                    f"source hash {source_hash} maps to conflicting rendered hashes: "
                    f"expected={binding['rendered_sha256']}, observed={rendered_hash}"
                )
            binding["paths"].add(image["image_path"])

    root = Path(resources["root"])
    rendered_hash_match_count = 0
    for source_hash, binding in sorted(source_bindings.items()):
        relative_path = sorted(binding["paths"])[0]
        render_readiness_image(
            root / relative_path,
            source_sha256=source_hash,
            rendered_sha256=binding["rendered_sha256"],
        )
        rendered_hash_match_count += 1

    summary = summarize_readiness_resources(resources)
    display_count_fields = (
        "unique_rendered_image_hash_count",
        "unique_unordered_rendered_hash_pair_count",
        "self_rendered_pair_count",
    )
    from PIL import __version__ as pillow_version

    return {
        "schema_version": "pferi.readiness_display_replay.1",
        "status": "RECONSTRUCTION_HASHES_VERIFIED",
        "root": resources["root"],
        "source_id": resources["source_id"],
        "unique_source_image_hash_count": len(source_bindings),
        "rendered_hash_match_count": rendered_hash_match_count,
        **{field: summary[field] for field in display_count_fields},
        "by_cohort": {
            name: {field: values[field] for field in display_count_fields}
            for name, values in summary["by_cohort"].items()
        },
        "source_files": resources["source_files"],
        "renderer_code_sha256": hashlib.sha256(
            inspect.getsource(render_readiness_image).encode("utf-8")
        ).hexdigest(),
        "runtime": {
            "python": platform.python_version(),
            "pillow": pillow_version,
            "zlib": zlib.ZLIB_RUNTIME_VERSION,
        },
        "elapsed_wall_seconds": round(time.perf_counter() - started, 6),
        "reviewed_display_bytes": "NOT_RETAINED",
    }


def _registered_entry(registry_path: Path, source_id: str) -> tuple[Path, Path, dict]:
    registry_path = Path(registry_path).resolve()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = registry.get("supplemental_sources") if isinstance(registry, dict) else None
    if not isinstance(entries, list):
        raise ValueError("migration registry must contain a supplemental_sources list")
    matches = [entry for entry in entries if isinstance(entry, dict) and entry.get("id") == source_id]
    if len(matches) != 1:
        raise ValueError(f"migration registry must contain exactly one supplemental source {source_id!r}")
    entry = matches[0]
    source_value, destination_value = entry.get("source_repository"), entry.get("destination")
    if not isinstance(source_value, str) or not Path(source_value).is_absolute():
        raise ValueError(f"supplemental source {source_id!r} must have an absolute source_repository")
    if not isinstance(destination_value, str) or not destination_value:
        raise ValueError(f"supplemental source {source_id!r} must have a project-relative destination")
    destination_relative = PurePosixPath(destination_value)
    if destination_relative.is_absolute() or ".." in destination_relative.parts or "\\" in destination_value:
        raise ValueError(f"supplemental source {source_id!r} has an unsafe destination")
    if not isinstance(entry.get("source_snapshot_sha256"), dict):
        raise ValueError(f"supplemental source {source_id!r} must have a source_snapshot_sha256 mapping")
    project_root = registry_path.parent.parent
    source_root = Path(source_value).resolve()
    if not source_root.is_dir():
        raise ValueError(f"supplemental source {source_id!r} repository is not a directory: {source_root}")
    return project_root, source_root, {
        **entry,
        "_registry_path": str(registry_path),
        "_registry_sha256": sha256_file(registry_path),
        "_destination_parts": destination_relative.parts,
    }


def _registry_relative_path(value, source_id: str, context: str) -> PurePosixPath:
    relative = PurePosixPath(value) if isinstance(value, str) else None
    if (
        relative is None or relative.is_absolute() or ".." in relative.parts
        or "\\" in value or not relative.parts
    ):
        raise ValueError(f"supplemental source {source_id!r} has an unsafe {context} {value!r}")
    return relative


def _registered_source_path(source_root: Path, relative: PurePosixPath, context: str) -> Path:
    source = source_root.joinpath(*relative.parts)
    try:
        mode = source.lstat().st_mode
    except FileNotFoundError as error:
        raise ValueError(f"registered source file is missing: {source}") from error
    if not stat.S_ISREG(mode) or not source.resolve().is_relative_to(source_root):
        raise ValueError(f"{context} is not a regular file beneath its source root: {source}")
    return source


def _verify_sha256(actual: str, expected: str, context: str, location: Path | str | None = None) -> str:
    if actual != expected:
        where = f" at {location}" if location is not None else ""
        raise ValueError(f"{context} hash mismatch{where}: expected={expected}, actual={actual}")
    return actual


def _csv_bytes(data: bytes, required_fields: set[str], context: str) -> tuple[list[dict[str, str]], list[str]]:
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    except UnicodeDecodeError as error:
        raise ValueError(f"{context} is not UTF-8 CSV") from error
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)):
        raise ValueError(f"{context} has duplicate CSV headers")
    missing = required_fields - set(fields)
    if missing:
        raise ValueError(f"{context} is missing headers: {sorted(missing)}")
    rows = list(reader)
    for number, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{context} row {number} has a mismatched CSV field count")
    return rows, fields


def _destination_file_state(
    project_root: Path, relative_parts: tuple[str, ...], expected_hash: str, context: str,
) -> tuple[Path, bool]:
    destination = project_root.joinpath(*relative_parts)
    current = project_root
    destination_mode = None
    for index, part in enumerate(relative_parts):
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise ValueError(f"registered destination contains a symlink: {current}")
        if index < len(relative_parts) - 1 and not stat.S_ISDIR(mode):
            raise ValueError(f"registered destination parent is not a directory: {current}")
        if index == len(relative_parts) - 1:
            destination_mode = mode
    if destination_mode is None:
        return destination, False
    if not stat.S_ISREG(destination_mode):
        raise ValueError(f"registered destination is not a regular file: {destination}")
    if destination.stat().st_nlink != 1:
        raise ValueError(f"registered destination is hard-linked: {destination}")
    if sha256_file(destination) != expected_hash:
        raise ValueError(f"{context} destination conflicts with source at {destination}")
    return destination, True


def _phase4_packet_images(
    source_root: Path, archive_specs, phase4_rows: list[dict], *, include_bytes: bool = False,
) -> dict[str, dict]:
    aggregate_by_id = _unique(phase4_rows, "expanded_image_id", "Phase4 aggregate")
    if not isinstance(archive_specs, list):
        raise ValueError("supplemental source phase4_packet_archives must be a list")
    images = {}
    for archive_index, spec in enumerate(archive_specs, 1):
        if not isinstance(spec, dict):
            raise ValueError(f"Phase4 packet archive {archive_index} must be an object")
        relative = _registry_relative_path(
            spec.get("source_relative_path"), "Phase4", "packet archive path",
        )
        expected_archive_hash = spec.get("sha256")
        if not isinstance(expected_archive_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_archive_hash) is None:
            raise ValueError(f"Phase4 packet archive {relative} has an invalid SHA-256")
        archive_path = _registered_source_path(source_root, relative, "Phase4 packet archive")
        _verify_sha256(
            sha256_file(archive_path), expected_archive_hash, "Phase4 packet archive", archive_path,
        )
        try:
            archive = zipfile.ZipFile(archive_path)
        except (OSError, zipfile.BadZipFile) as error:
            raise ValueError(f"Phase4 packet archive is not a readable ZIP: {archive_path}") from error
        with archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"Phase4 packet archive contains duplicate members: {archive_path}")
            if "batch_manifest.csv" not in names:
                raise ValueError(f"Phase4 packet archive is missing batch_manifest.csv: {archive_path}")
            infos = {info.filename: info for info in archive.infolist()}
            if infos["batch_manifest.csv"].is_dir() or stat.S_ISLNK(infos["batch_manifest.csv"].external_attr >> 16):
                raise ValueError(f"Phase4 packet manifest is not a regular file: {archive_path}")
            manifest_rows, _ = _csv_bytes(
                archive.read("batch_manifest.csv"), {"expanded_image_id", "image_filename"},
                f"Phase4 packet manifest {archive_path}",
            )
            expected_image_members = set()
            for row in manifest_rows:
                image_id = _text(row, "expanded_image_id", str(archive_path))
                filename = _text(row, "image_filename", f"Phase4 image {image_id!r}")
                if filename != f"{image_id}.jpg" or PurePosixPath(filename).name != filename:
                    raise ValueError(f"Phase4 packet manifest maps {image_id!r} to unsafe image filename {filename!r}")
                member = f"images/{filename}"
                if member not in infos:
                    raise ValueError(f"Phase4 packet archive is missing image member {member!r}: {archive_path}")
                if infos[member].is_dir() or stat.S_ISLNK(infos[member].external_attr >> 16):
                    raise ValueError(f"Phase4 packet image member is not a regular file: {member!r}")
                if image_id in images:
                    raise ValueError(f"Phase4 packet archives contain duplicate expanded_image_id {image_id!r}")
                if image_id not in aggregate_by_id:
                    raise ValueError(f"Phase4 packet archive contains unknown expanded_image_id {image_id!r}")
                data = archive.read(member)
                images[image_id] = {
                    **({"data": data} if include_bytes else {}),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                expected_image_members.add(member)
            actual_image_members = {
                name for name, info in infos.items()
                if name.startswith("images/") and not info.is_dir()
            }
            if actual_image_members != expected_image_members:
                raise ValueError(
                    f"Phase4 packet image members do not match its manifest: {archive_path}"
                )
    if images.keys() != aggregate_by_id.keys():
        missing = sorted(aggregate_by_id.keys() - images.keys())
        extra = sorted(images.keys() - aggregate_by_id.keys())
        raise ValueError(
            f"Phase4 packet archive IDs do not exactly match the aggregate (missing={missing}, extra={extra})"
        )
    return images


def _phase4_version_differences(source_root: Path, hashes: dict, phase4_rows: list[dict]) -> tuple[dict, dict]:
    aggregate_by_id = _unique(phase4_rows, "expanded_image_id", "Phase4 aggregate")
    manifest_paths = [
        path for path in hashes
        if isinstance(path, str) and "/annotation_batches_completed/" in f"/{path}"
        and path.endswith("_completed_manifest.csv")
    ]
    if not manifest_paths:
        raise ValueError("migration registry has no completed Phase4 batch manifests")
    completed_by_id, manifest_inputs, differing_fields = {}, [], defaultdict(set)
    shared_fields = None
    aggregate_fields = set().union(*(row.keys() for row in phase4_rows)) if phase4_rows else set()
    for relative_value in sorted(manifest_paths):
        relative = _registry_relative_path(relative_value, "Phase4", "completed manifest path")
        expected_hash = hashes[relative_value]
        if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
            raise ValueError(f"registered completed Phase4 manifest has an invalid SHA-256: {relative_value}")
        path = _registered_source_path(source_root, relative, "completed Phase4 manifest")
        actual_hash = _verify_sha256(
            sha256_file(path), expected_hash, "registered completed Phase4 manifest", path,
        )
        rows, fields = _csv_bytes(
            path.read_bytes(), {"expanded_image_id"}, f"completed Phase4 manifest {path}",
        )
        shared_fields = set(fields) & aggregate_fields if shared_fields is None else shared_fields & set(fields)
        by_id = _unique(rows, "expanded_image_id", f"completed Phase4 manifest {relative_value}")
        duplicates = completed_by_id.keys() & by_id.keys()
        if duplicates:
            raise ValueError(f"completed Phase4 manifests contain duplicate expanded_image_id {sorted(duplicates)}")
        for image_id, row in by_id.items():
            if image_id not in aggregate_by_id:
                raise ValueError(f"completed Phase4 manifests contain unknown expanded_image_id {image_id!r}")
            for field in aggregate_fields & set(fields):
                if row[field] != aggregate_by_id[image_id].get(field, ""):
                    differing_fields[image_id].add(field)
        completed_by_id.update(by_id)
        manifest_inputs.append({
            "path": relative_value, "sha256": actual_hash, "row_count": len(rows),
        })
    if completed_by_id.keys() != aggregate_by_id.keys():
        missing = sorted(aggregate_by_id.keys() - completed_by_id.keys())
        extra = sorted(completed_by_id.keys() - aggregate_by_id.keys())
        raise ValueError(
            f"completed Phase4 manifest IDs do not exactly match the aggregate (missing={missing}, extra={extra})"
        )
    version = {
        "completed_batch_manifests": manifest_inputs,
        "shared_csv_fields": sorted(shared_fields or ()),
        "changed_row_count": len(differing_fields),
        "changed_cell_count": sum(map(len, differing_fields.values())),
    }
    return differing_fields, version


def copy_registered_resources(registry_path: Path, source_id: str) -> dict:
    """Copy a registered immutable source snapshot after validating all hashes and conflicts."""
    project_root, source_root, entry = _registered_entry(registry_path, source_id)
    hashes = entry["source_snapshot_sha256"]
    destination_parts = entry["_destination_parts"]
    destination_root = project_root.joinpath(*destination_parts)
    files = []
    for relative_value, expected_hash in hashes.items():
        relative = _registry_relative_path(relative_value, source_id, "source path")
        if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
            raise ValueError(f"supplemental source {source_id!r} has an invalid hash for {relative_value!r}")
        source = _registered_source_path(source_root, relative, "registered source")
        _verify_sha256(
            sha256_file(source), expected_hash, "registered source", source,
        )
        target, exists = _destination_file_state(
            project_root, (*destination_parts, *relative.parts), expected_hash, "registered source",
        )
        files.append((source, target, expected_hash, exists))

    archives_registered = "phase4_packet_archives" in entry
    archive_specs = entry.get("phase4_packet_archives")
    packet_images = {}
    packet_destinations = set()
    if archives_registered:
        phase4_path = _registered_source_path(
            source_root, PurePosixPath(FILES["phase4_original_500"]), "Phase4 aggregate",
        )
        aggregate_hash = hashes.get(FILES["phase4_original_500"])
        if not isinstance(aggregate_hash, str):
            raise ValueError("Phase4 packet archives require the canonical aggregate in source_snapshot_sha256")
        _verify_sha256(
            sha256_file(phase4_path), aggregate_hash, "registered Phase4 aggregate", phase4_path,
        )
        phase4_rows, _ = _csv_bytes(
            phase4_path.read_bytes(), REQUIRED_FIELDS["phase4_original_500"],
            f"Phase4 aggregate {phase4_path}",
        )
        packet_images = _phase4_packet_images(
            source_root, archive_specs, phase4_rows, include_bytes=True,
        )
        rows_by_id = _unique(phase4_rows, "expanded_image_id", "Phase4 aggregate")
        for image_id, packet in packet_images.items():
            context = f"Phase4 image {image_id!r}"
            relative_value = _text(rows_by_id[image_id], "review_image_path_local", context)
            try:
                display_relative = PurePosixPath(source_path(relative_value))
            except ValueError as error:
                raise ValueError(f"{context} has an unsafe review_image_path_local: {error}") from error
            target, exists = _destination_file_state(
                project_root, (*destination_parts, *display_relative.parts), packet["sha256"], context,
            )
            if any(target == file[1] for file in files) or target in packet_destinations:
                raise ValueError(f"Phase4 packet image destination is duplicated: {target}")
            packet_destinations.add(target)
            packet["destination"] = target
            packet["destination_exists"] = exists

    copied = 0
    reused = 0
    for source, destination, expected_hash, exists in files:
        if exists:
            reused += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as source_handle, destination.open("xb") as destination_handle:
            shutil.copyfileobj(source_handle, destination_handle)
        _verify_sha256(sha256_file(destination), expected_hash, f"copied destination {destination}")
        copied += 1
    packet_copied = 0
    packet_reused = 0
    for packet in packet_images.values():
        destination = packet["destination"]
        if packet["destination_exists"]:
            packet_reused += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            handle.write(packet["data"])
        _verify_sha256(sha256_file(destination), packet["sha256"], f"copied Phase4 packet image {destination}")
        packet_copied += 1
    result = {
        "source_id": source_id,
        "destination": str(destination_root),
        "file_count": len(files),
        "copied_file_count": copied,
        "reused_file_count": reused,
    }
    if archives_registered:
        result.update({
            "phase4_packet_archive_count": len(archive_specs),
            "phase4_packet_image_count": len(packet_images),
            "phase4_packet_images_copied_count": packet_copied,
            "phase4_packet_images_reused_count": packet_reused,
        })
    return result


def prepare_image_factor_supervision(resources: Mapping, registry_path: Path, source_id: str) -> dict:
    """Expose original image-factor labels with byte, version, and source eligibility masks."""
    project_root, source_root, entry = _registered_entry(registry_path, source_id)
    legacy_root = Path(resources["source_root"]).resolve()
    registered_root = project_root.joinpath(*entry["_destination_parts"]).resolve()
    if legacy_root != registered_root:
        raise ValueError(
            f"legacy resources root {legacy_root} does not match registered destination {registered_root}"
        )
    registered_hashes = entry["source_snapshot_sha256"]
    for source in resources["source_files"].values():
        relative = source["path"]
        expected_hash = registered_hashes.get(relative)
        if expected_hash is None:
            raise ValueError(f"legacy source file is not registered in the migration snapshot: {relative}")
        _verify_sha256(
            source["sha256"], expected_hash, f"loaded legacy source file {relative}",
        )
    phase4_rows = [record["raw_annotations"] for record in resources["cohorts"]["phase4_original_500"]["records"]]
    archives_registered = "phase4_packet_archives" in entry
    archive_specs = entry.get("phase4_packet_archives")
    packet_images = _phase4_packet_images(source_root, archive_specs, phase4_rows) if archives_registered else {}
    differing_fields, version = _phase4_version_differences(
        source_root, entry["source_snapshot_sha256"], phase4_rows,
    )
    root = legacy_root
    records, by_cohort = [], {}
    for cohort in ("phase4_original_500", "phase6_unique_500"):
        cohort_records = []
        for source_record in resources["cohorts"][cohort]["records"]:
            row = source_record["raw_annotations"]
            image_id = source_record["expanded_image_id"]
            binding = source_record["source_binding"]
            display = source_record["display_file"]
            raw_path = row.get("review_image_path_local", "")
            reasons = []
            packet = packet_images.get(image_id) if cohort == "phase4_original_500" else None
            input_path = display["path"] if display is not None else (raw_path or None)
            input_hash = display["sha256"] if display is not None else None
            if display is None or not display.get("exists"):
                reasons.append("display_file_missing" if raw_path else "display_path_missing")
            if cohort == "phase4_original_500":
                input_condition = "ORIGINAL_PHASE4_PACKET_JPEG"
                if packet is None:
                    if not archives_registered:
                        reasons.append("phase4_packet_archive_not_registered")
                    else:
                        raise ValueError(f"Phase4 packet archive is missing {image_id!r}")
                elif display is not None and display.get("exists"):
                    image_path = root / display["path"]
                    try:
                        mode = image_path.lstat().st_mode
                    except FileNotFoundError:
                        mode = None
                    if mode is None or not stat.S_ISREG(mode):
                        raise ValueError(f"Phase4 reviewed display is not a regular file: {image_path}")
                    input_hash = _verify_sha256(
                        sha256_file(image_path), packet["sha256"], "Phase4 reviewed display", image_path,
                    )
                    if input_hash != display["sha256"]:
                        raise ValueError(f"Phase4 reviewed display hash changed after resource loading: {image_path}")
                    input_path = display["path"]
                    input_status = "VERIFIED_MATCH"
                else:
                    input_status = "MISSING"
                if packet is None:
                    input_status = "UNAVAILABLE"
                if image_id in differing_fields:
                    reasons.append("phase4_annotation_version_discrepancy")
                annotation_status = row.get("annotation_status", "")
                uncertainty = row.get("uncertainty_flag", "")
            else:
                input_condition = "UNVERIFIED_PHASE6_REVIEW_IMAGE"
                input_status = "UNVERIFIED" if display is not None and display.get("exists") else "MISSING"
                reasons.append("phase6_input_condition_unverified")
                annotation_status = row.get("annotation_status", "")
                uncertainty = row.get("uncertainty_flag", "")
            if annotation_status != "complete":
                reasons.append(
                    "annotation_status_missing" if not annotation_status.strip()
                    else "annotation_status_not_complete"
                )
            if uncertainty != "no":
                reasons.append(
                    "source_uncertainty_missing" if not uncertainty.strip()
                    else "source_uncertainty_not_no"
                )
            if binding.get("status") != "BOUND":
                reasons.append("provider_binding_unbound")
            source_ready = (
                cohort == "phase4_original_500"
                and input_status == "VERIFIED_MATCH"
                and annotation_status == "complete"
                and uncertainty == "no"
                and binding.get("status") == "BOUND"
                and image_id not in differing_fields
            )
            targets = {field: row.get(field, "") for field in VIEW_FIELDS}
            target_mask = {}
            for field, value in targets.items():
                if not value.strip():
                    reasons.append(f"blank_target:{field}")
                target_mask[field] = source_ready and bool(value.strip())
            record = {
                "cohort": cohort,
                "expanded_image_id": image_id,
                "source_binding": {
                    key: binding.get(key) for key in (
                        "status", "image_id", "source", "individual_id", "encounter_id", "file_available", "reason",
                    ) if key in binding
                },
                "source_annotation_status": annotation_status,
                "source_uncertainty_flag": uncertainty,
                "targets": targets,
                "target_mask": target_mask,
                "input": {
                    "path": input_path,
                    "sha256": input_hash,
                    "condition": input_condition,
                    "status": input_status,
                },
                "phase4_version_changed_fields": sorted(differing_fields.get(image_id, set())) if cohort == "phase4_original_500" else [],
                "blocked_reasons": sorted(set(reasons)),
            }
            records.append(record)
            cohort_records.append(record)
        target_counts = {
            field: sum(record["target_mask"][field] for record in cohort_records)
            for field in VIEW_FIELDS
        }
        reason_counts = Counter(
            reason for record in cohort_records for reason in record["blocked_reasons"]
        )
        ready_count = sum(any(record["target_mask"].values()) for record in cohort_records)
        by_cohort[cohort] = {
            "record_count": len(cohort_records),
            "ready_record_count": ready_count,
            "blocked_record_count": len(cohort_records) - ready_count,
            "target_count_by_field": target_counts,
            "blocked_reason_counts": dict(sorted(reason_counts.items())),
        }
    archive_inputs = [
        {
            "source_relative_path": item["source_relative_path"],
            "sha256": item["sha256"],
        }
        for item in (archive_specs or [])
    ]
    return {
        "schema_version": IMAGE_FACTOR_SCHEMA_VERSION,
        "purpose": "ORIGINAL_TASK_AUXILIARY",
        "source_id": source_id,
        "roles_assigned": False,
        "current_e_targets_derived": False,
        "inputs": {
            "registry": {"path": entry["_registry_path"], "sha256": entry["_registry_sha256"]},
            "source_repository": {"path": entry["source_repository"]},
            "legacy_root": str(root),
            "legacy_source_files": resources["source_files"],
            "phase4_packet_archives": archive_inputs,
            "phase4_version": version,
        },
        "counts_by_cohort": by_cohort,
        "records": records,
    }


_TRIAGE_LABEL_FIELDS = (
    "triage_label", "blur_level", "occlusion_level", "lighting_condition",
    "night_ir_artifact", "visible_side", "side_comparability", "visible_region",
    "pattern_visibility", "body_fraction_visible", "distance_to_camera",
    "camera_angle", "metadata_completeness", "reviewer_confidence",
    "uncertainty_flag", "exclusion_reason",
)
_MECHANISM_LABEL_FIELDS = (
    "blur_level", "occlusion_level", "side_visibility", "side_evidence_quality",
    "lighting_condition", "night_ir_artifact", "pattern_visibility",
    "body_fraction_visible", "partial_body", "frontal_or_rear_view",
    "silhouette_only", "review_readiness_context", "primary_limiting_factor",
    "uncertainty_flag", "annotation_status",
)
NATIVE_WORKBOOK_MAPPING = (
    {
        "source_id": "structural_oracle_responses",
        "numbers": "archive/pferi_v1/outputs/review-routing/evidence-routed-review-layer/wild_urban_transfer_stress/structural_oracle_responses.numbers",
        "csv_candidates": (
            "work/pferi_v2/gpu/measurement_feasibility/structural_oracle_responses/annotator_a/structural_oracle_responses.csv",
            "work/pferi_v2/gpu/measurement_feasibility/structural_oracle_responses/annotator_b/structural_oracle_responses.csv",
        ),
        "key": "annotation_packet_id",
        "label_fields": (
            *NUMERIC_FIELDS, "viewpoint_compatibility_class", "technical_problem_flag",
        ),
    },
    {
        "source_id": "czechlynx_expanded_manual_review",
        "numbers": "data/labels/czechlynx/_manual_review/czechlynx_expanded_125x4_triage_working.numbers",
        "csv_candidates": ("data/labels/czechlynx/czechlynx_expanded_125x4_triage_working.csv",),
        "key": "expanded_image_id",
        "label_fields": _TRIAGE_LABEL_FIELDS,
    },
    {
        "source_id": "czechlynx_pilot_triage",
        "numbers": "data/labels/czechlynx/_manual_review/czechlynx_pilot_triage_working.numbers",
        "csv_candidates": ("data/labels/czechlynx/_preserved_completed_phase/czechlynx_pilot_triage_working.csv",),
        "key": "pilot_image_id",
        "label_fields": _TRIAGE_LABEL_FIELDS,
    },
    {
        "source_id": "czechlynx_second_review_blinded",
        "numbers": "data/labels/czechlynx/_manual_review/czechlynx_second_review_blinded.numbers",
        "csv_candidates": ("data/labels/czechlynx/_preserved_completed_phase/czechlynx_second_review_blinded.csv",),
        "key": "second_review_id",
        "label_fields": _TRIAGE_LABEL_FIELDS,
    },
    {
        "source_id": "czechlynx_expanded_current",
        "numbers": "data/labels/czechlynx/czechlynx_expanded_125x4_triage_working.numbers",
        "csv_candidates": ("data/labels/czechlynx/czechlynx_expanded_125x4_triage_working.csv",),
        "key": "expanded_image_id",
        "label_fields": _TRIAGE_LABEL_FIELDS,
    },
    {
        "source_id": "czechlynx_mechanism_visual_factors_pilot",
        "numbers": "data/labels/czechlynx/czechlynx_mechanism_visual_factors_pilot.numbers",
        "csv_candidates": ("data/labels/czechlynx/czechlynx_mechanism_visual_factors_pilot.csv",),
        "key": "expanded_image_id",
        "label_fields": _MECHANISM_LABEL_FIELDS,
    },
    {
        "source_id": "czechlynx_mechanism_visual_factors_pilot_repeat",
        "numbers": "data/labels/czechlynx/czechlynx_mechanism_visual_factors_pilot_repeat.numbers",
        "csv_candidates": ("data/labels/czechlynx/czechlynx_mechanism_visual_factors_pilot_repeat.csv",),
        "key": "expanded_image_id",
        "label_fields": tuple(field for field in _MECHANISM_LABEL_FIELDS if field != "review_readiness_context"),
    },
)


def _audit_json_value(value) -> dict:
    if value is None:
        return {"type": "NoneType", "value": None}
    if type(value) is bool:
        return {"type": "bool", "value": value}
    if type(value) is int:
        return {"type": "int", "value": value}
    if type(value) is float:
        return {"type": "float", "value": value if math.isfinite(value) else repr(value)}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if hasattr(value, "isoformat"):
        return {"type": type(value).__name__, "value": value.isoformat()}
    return {"type": type(value).__name__, "value": str(value)}


def _audit_native_cell(cell) -> dict:
    return {
        "cell_type": type(cell).__name__,
        "value": _audit_json_value(cell.value),
        "formula": cell.formula,
    }


def _audit_csv_cell(value: str) -> dict:
    return {"cell_type": "CSV", "value": _audit_json_value(value)}


def _audit_headers(headers: list, context: str) -> list[str]:
    if any(not isinstance(value, str) or not value.strip() for value in headers):
        raise ValueError(f"{context} contains a blank or non-text header")
    if len(headers) != len(set(headers)):
        raise ValueError(f"{context} contains duplicate headers")
    return headers


def _read_audit_csv(root: Path, relative: str, key: str) -> tuple[list[str], dict[str, dict[str, str]], dict]:
    path = root / relative
    if not path.is_file():
        raise ValueError(f"native workbook audit CSV is missing: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle, strict=True)
        headers = _audit_headers(next(reader, []), f"CSV {path}")
        if key not in headers:
            raise ValueError(f"CSV {path} is missing record ID field {key!r}")
        records = {}
        for number, values in enumerate(reader, 2):
            if len(values) != len(headers):
                raise ValueError(f"CSV {path} row {number} has {len(values)} fields; expected {len(headers)}")
            row = dict(zip(headers, values))
            record_id = row[key]
            if not record_id.strip():
                raise ValueError(f"CSV {path} row {number} has a blank {key!r}")
            if record_id in records:
                raise ValueError(f"CSV {path} contains duplicate {key} {record_id!r}")
            records[record_id] = row
    return headers, records, {
        "relative_path": relative,
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
    }


def _read_audit_numbers(Document, root: Path, mapping: dict) -> tuple[dict, dict]:
    relative = mapping["numbers"]
    path = root / relative
    if not path.is_file():
        raise ValueError(f"native workbook audit Numbers file is missing: {path}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        document = Document(path)
        sheets = list(document.sheets)
        sheet_tables = [(sheet, list(sheet.tables)) for sheet in sheets]
        inventory = [
            {"name": sheet.name, "tables": [table.name for table in tables]}
            for sheet, tables in sheet_tables
        ]
        table_count = sum(len(tables) for _, tables in sheet_tables)
        if len(sheets) != 1 or table_count != 1:
            raise ValueError(
                f"Numbers file {path} must contain exactly one sheet and one table; "
                f"found {len(sheets)} sheets and {table_count} tables: {inventory}"
            )
        table = sheet_tables[0][1][0]
        rows = [list(row) for row in table.rows()]
    context = f"Numbers file {path}"
    if not rows:
        raise ValueError(f"{context} has no header row")
    headers = _audit_headers([cell.value for cell in rows[0]], context)
    key = mapping["key"]
    if key not in headers:
        raise ValueError(f"{context} is missing record ID field {key!r}")
    missing_labels = set(mapping["label_fields"]) - set(headers)
    if missing_labels:
        raise ValueError(f"{context} is missing source label fields: {sorted(missing_labels)}")
    records = {}
    for number, cells in enumerate(rows[1:], 2):
        if len(cells) != len(headers):
            raise ValueError(f"{context} row {number} has {len(cells)} cells; expected {len(headers)}")
        record_id = cells[headers.index(key)].value
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"{context} row {number} has a blank or non-text {key!r}")
        if record_id in records:
            raise ValueError(f"{context} contains duplicate {key} {record_id!r}")
        records[record_id] = dict(zip(headers, cells))

    cells = [cell for row in rows for cell in row]
    types = Counter(type(cell).__name__ for cell in cells)
    formulas = sum(cell.formula is not None for cell in cells)
    errors = sum(type(cell).__name__ == "ErrorCell" for cell in cells)
    distributions = {}
    for field in mapping["label_fields"]:
        counts = Counter()
        values = {}
        for row in rows[1:]:
            cell = row[headers.index(field)]
            value = {"cell_type": type(cell).__name__, "value": _audit_json_value(cell.value)}
            serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            counts[serialized] += 1
            values[serialized] = value
        distributions[field] = [
            {**values[value], "count": count}
            for value, count in sorted(counts.items())
        ]
    warning_records = [
        {"category": warning.category.__name__, "message": str(warning.message)}
        for warning in caught
    ]
    return {
        "source_id": mapping["source_id"],
        "source": {"relative_path": relative, "path": str(path.resolve()), "sha256": sha256_file(path)},
        "sheets": inventory,
        "sheet_count": len(sheets),
        "table_count": table_count,
        "table_name": table.name,
        "headers": headers,
        "column_count": len(headers),
        "row_count": len(records),
        "cell_type_counts": dict(sorted(types.items())),
        "formula_count": formulas,
        "error_cell_count": errors,
        "parser_warning_count": len(warning_records),
        "parser_warnings": warning_records,
        "source_label_distributions": distributions,
    }, {
        "source": {"relative_path": relative, "path": str(path.resolve()), "sha256": sha256_file(path)},
        "headers": headers, "records": records,
    }


def _audit_native_csv_equal(cell, csv_value: str) -> bool:
    value = cell.value
    if value is None:
        return csv_value == ""
    if type(value) in (int, float) and (type(value) is int or math.isfinite(value)):
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", csv_value):
            number = int(csv_value) if re.fullmatch(r"[+-]?\d+", csv_value) else float(csv_value)
            return (type(number) is int or math.isfinite(number)) and value == number
        return False
    return isinstance(value, str) and value == csv_value


def _audit_raw_native_equal(left, right) -> bool:
    return (
        type(left) is type(right)
        and type(left.value) is type(right.value)
        and left.value == right.value
        and left.formula == right.formula
    )


def _audit_native_difference(cell, csv_value: str) -> dict:
    return {"numbers": _audit_native_cell(cell), "csv": _audit_csv_cell(csv_value)}


def _compare_native_csv(native: dict, csv_headers: list[str], csv_records: dict, csv_source: dict) -> dict:
    headers = native["headers"]
    fields = [field for field in headers if field in csv_headers]
    key = native["key"]
    native_records = native["records"]
    shared_ids = sorted(native_records.keys() & csv_records.keys())
    differing_records = []
    differing_field_count = 0
    for record_id in shared_ids:
        differences = {}
        for field in fields:
            if field != key and not _audit_native_csv_equal(
                native_records[record_id][field], csv_records[record_id][field]
            ):
                differences[field] = _audit_native_difference(
                    native_records[record_id][field], csv_records[record_id][field]
                )
        if differences:
            differing_field_count += len(differences)
            differing_records.append({"record_id": record_id, "field_differences": differences})
    return {
        "csv_source": csv_source,
        "record_id_field": key,
        "native_record_count": len(native_records),
        "csv_record_count": len(csv_records),
        "column_overlap": fields,
        "native_only_columns": [field for field in headers if field not in csv_headers],
        "csv_only_columns": [field for field in csv_headers if field not in headers],
        "record_id_overlap_count": len(shared_ids),
        "record_id_overlap": shared_ids,
        "missing_ids_from_csv": sorted(native_records.keys() - csv_records.keys()),
        "extra_ids_in_csv": sorted(csv_records.keys() - native_records.keys()),
        "differing_record_count": len(differing_records),
        "differing_field_count": differing_field_count,
        "differing_records": differing_records,
    }


def _compare_native_workbooks(left: dict, right: dict) -> dict:
    fields = [field for field in left["headers"] if field in right["headers"]]
    key = left["key"]
    left_records, right_records = left["records"], right["records"]
    shared_ids = sorted(left_records.keys() & right_records.keys())
    differing_records = []
    for record_id in shared_ids:
        differences = {}
        for field in fields:
            if not _audit_raw_native_equal(left_records[record_id][field], right_records[record_id][field]):
                differences[field] = {
                    "left_numbers": _audit_native_cell(left_records[record_id][field]),
                    "right_numbers": _audit_native_cell(right_records[record_id][field]),
                }
        if differences:
            differing_records.append({"record_id": record_id, "field_differences": differences})
    return {
        "left_source": left["source"],
        "right_source": right["source"],
        "record_id_field": key,
        "column_overlap": fields,
        "left_only_columns": [field for field in left["headers"] if field not in right["headers"]],
        "right_only_columns": [field for field in right["headers"] if field not in left["headers"]],
        "left_record_count": len(left_records),
        "right_record_count": len(right_records),
        "record_id_overlap_count": len(shared_ids),
        "record_id_overlap": shared_ids,
        "left_only_ids": sorted(left_records.keys() - right_records.keys()),
        "right_only_ids": sorted(right_records.keys() - left_records.keys()),
        "identical_shared_row_count": len(shared_ids) - len(differing_records),
        "differing_shared_row_count": len(differing_records),
        "differing_records": differing_records,
    }


def _canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _transfer_json(path: Path, context: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {context} JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object: {path}")
    return value


def _transfer_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _transfer_check_hash(actual: str, expected, context: str) -> None:
    if (not isinstance(expected, str) or len(expected) != 64
            or any(character not in "0123456789abcdef" for character in expected)
            or actual != expected):
        raise ValueError(f"{context} SHA-256 mismatch")


def _transfer_legacy_support(dataset: dict) -> dict:
    cohorts = {name: [] for name in COHORT_FILES}
    for number, record in enumerate(dataset["records"], 1):
        if not isinstance(record, dict) or record.get("cohort") not in cohorts:
            raise ValueError(f"legacy auxiliary record {number} has an unsupported cohort")
        fields = set(VIEW_FIELDS)
        if (not isinstance(record.get("targets"), dict) or set(record["targets"]) != fields
                or not isinstance(record.get("target_mask"), dict)
                or set(record["target_mask"]) != fields
                or any(not isinstance(value, str) for value in record["targets"].values())
                or any(not isinstance(value, bool) for value in record["target_mask"].values())):
            raise ValueError(f"legacy auxiliary record {number} has malformed source values or masks")
        if not isinstance(record.get("input"), dict) or not isinstance(record.get("source_binding"), dict):
            raise ValueError(f"legacy auxiliary record {number} is missing input or source binding metadata")
        if (not isinstance(record.get("expanded_image_id"), str)
                or not isinstance(record.get("source_annotation_status"), str)
                or not isinstance(record.get("source_uncertainty_flag"), str)
                or not isinstance(record["input"].get("condition"), str)
                or not isinstance(record["input"].get("status"), str)
                or not isinstance(record.get("phase4_version_changed_fields"), list)
                or not isinstance(record.get("blocked_reasons"), list)
                or any(not isinstance(value, str) for value in record["phase4_version_changed_fields"])
                or any(not isinstance(value, str) for value in record["blocked_reasons"])):
            raise ValueError(f"legacy auxiliary record {number} has malformed source status metadata")
        cohorts[record["cohort"]].append(record)

    if set(dataset["counts_by_cohort"]) != set(cohorts):
        raise ValueError("legacy auxiliary cohort summaries do not match the source records")
    result = {}
    for name, records in cohorts.items():
        original = dataset["counts_by_cohort"][name]
        if not isinstance(original, dict):
            raise ValueError(f"legacy auxiliary {name} summary must be an object")
        raw_counts, missing_counts, unknown_counts, mask_counts = {}, {}, {}, {}
        for field in VIEW_FIELDS:
            values = [record["targets"][field] for record in records]
            masks = [record["target_mask"][field] for record in records]
            counts = Counter(values)
            raw_counts[field] = dict(sorted(counts.items()))
            missing_counts[field] = sum(value == "" for value in values)
            unknown_counts[field] = sum(value.strip().upper() == "UNKNOWN" for value in values)
            mask_counts[field] = {"available": sum(masks), "masked": len(masks) - sum(masks)}

        ready_count = sum(any(record["target_mask"].values()) for record in records)
        target_counts = {field: mask_counts[field]["available"] for field in VIEW_FIELDS}
        blocked_reasons = Counter(
            reason for record in records for reason in record.get("blocked_reasons", [])
        )
        if (original.get("record_count") != len(records)
                or original.get("ready_record_count") != ready_count
                or original.get("blocked_record_count") != len(records) - ready_count
                or original.get("target_count_by_field") != target_counts
                or original.get("blocked_reason_counts") != dict(sorted(blocked_reasons.items()))):
            raise ValueError(f"legacy auxiliary {name} summary does not reconcile with its records")

        result[name] = {
            "record_count": len(records),
            "ready_record_count": ready_count,
            "masked_record_count": sum(
                not all(record["target_mask"].values()) for record in records
            ),
            "fully_masked_record_count": len(records) - ready_count,
            "partially_masked_record_count": sum(
                any(record["target_mask"].values()) and not all(record["target_mask"].values())
                for record in records
            ),
            "target_mask_counts_by_field": mask_counts,
            "raw_source_state_counts_by_field": raw_counts,
            "missing_source_value_counts_by_field": missing_counts,
            "explicit_unknown_source_value_counts_by_field": unknown_counts,
            "source_annotation_status_counts": dict(sorted(Counter(
                record.get("source_annotation_status") for record in records
            ).items())),
            "source_uncertainty_flag_counts": dict(sorted(Counter(
                record.get("source_uncertainty_flag") for record in records
            ).items())),
            "input_condition_counts": dict(sorted(Counter(
                record["input"].get("condition") for record in records
            ).items())),
            "input_status_counts": dict(sorted(Counter(
                record["input"].get("status") for record in records
            ).items())),
            "phase4_version_changed_record_count": sum(
                bool(record.get("phase4_version_changed_fields")) for record in records
            ),
            "phase4_version_changed_field_counts": dict(sorted(Counter(
                field for record in records for field in record.get("phase4_version_changed_fields", [])
            ).items())),
            "blocked_reason_counts": dict(sorted(blocked_reasons.items())),
        }
    return result


def _transfer_known(value) -> bool:
    return isinstance(value, str) and not _is_unknown(value)


def _transfer_exposure(records: list[dict], *, evidence: bool) -> dict:
    images, identities, encounters = set(), set(), set()
    unknown_encounter_images = set()
    unknown_source_images = set()
    unbound_records = 0

    def is_bound(binding):
        return (
            binding.get("status") == "BOUND" if not evidence
            else binding.get("file_available") is True and binding.get("metadata_eligible") is True
        )

    for record in records:
        bindings = record["source_sample"]["input_bindings"] if evidence else {
            "source": record["source_binding"],
        }
        if any(not isinstance(binding, dict) for binding in bindings.values()):
            raise ValueError("source exposure binding must be a JSON object")
        if any(not is_bound(binding) for binding in bindings.values()):
            unbound_records += 1
        for binding in bindings.values():
            if not is_bound(binding):
                continue
            image_id = binding.get("image_id")
            individual_id = binding.get("individual_id")
            source = binding.get("source")
            encounter = binding.get("encounter_id")
            if _transfer_known(image_id):
                images.add(image_id)
            if _transfer_known(individual_id):
                identities.add(individual_id)
            if _transfer_known(source) and _transfer_known(encounter):
                encounters.add((source, encounter))
            if _transfer_known(image_id) and not _transfer_known(source):
                unknown_source_images.add(image_id)
            if _transfer_known(image_id) and not _transfer_known(encounter):
                unknown_encounter_images.add(image_id)
    return {
        "unique_bound_image_id_count": len(images),
        "unique_bound_image_ids": sorted(images),
        "unique_identity_id_count": len(identities),
        "unique_identity_ids": sorted(identities),
        "known_source_encounter_count": len(encounters),
        "known_source_encounters": [list(value) for value in sorted(encounters)],
        "unknown_source_image_count": len(unknown_source_images),
        "unknown_source_image_ids": sorted(unknown_source_images),
        "unknown_encounter_image_count": len(unknown_encounter_images),
        "unknown_encounter_image_ids": sorted(unknown_encounter_images),
        "unbound_record_count": unbound_records,
    }


def _transfer_overlap(left: dict, right: dict) -> dict:
    left_images, right_images = set(left["unique_bound_image_ids"]), set(right["unique_bound_image_ids"])
    left_identities, right_identities = set(left["unique_identity_ids"]), set(right["unique_identity_ids"])
    left_encounters, right_encounters = {
        tuple(value) for value in left["known_source_encounters"]
    }, {tuple(value) for value in right["known_source_encounters"]}
    image_overlap = sorted(left_images & right_images)
    identity_overlap = sorted(left_identities & right_identities)
    encounter_overlap = sorted(left_encounters & right_encounters)
    return {
        "provider_image_id_overlap_count": len(image_overlap),
        "provider_image_id_overlap": image_overlap,
        "identity_id_overlap_count": len(identity_overlap),
        "identity_id_overlap": identity_overlap,
        "known_source_encounter_overlap_count": len(encounter_overlap),
        "known_source_encounter_overlap": [list(value) for value in encounter_overlap],
        "pixel_equality": "NOT_ASSESSED",
        "interpretation": "Provider image ID overlap records source-key exposure; it does not establish pixel identity.",
    }


_TRANSFER_E_CONDITIONS = {
    "visibility_a": "Direct YES/NO/UNKNOWN judgment on the bound native RGB input for pair side a.",
    "detail_a": "Direct E judgment on the retained manual region for side a; the E schema requires UNKNOWN unless visibility_a is YES.",
    "visibility_b": "Direct YES/NO/UNKNOWN judgment on the bound native RGB input for pair side b.",
    "detail_b": "Direct E judgment on the retained manual region for side b; the E schema requires UNKNOWN unless visibility_b is YES.",
    "same_side": "Direct pair judgment using both bound native RGB inputs; no image-factor or viewpoint category substitutes for it.",
    "common_extent": "Direct pair judgment; the E schema permits YES only with both visibilities and same_side YES, and requires NO when same_side is NO.",
}


def _transfer_field_catalog() -> list[dict]:
    related = {
        "pattern_visibility": ["visibility_a", "visibility_b", "detail_a", "detail_b"],
        "side_visibility": ["same_side"],
        "side_evidence_quality": ["detail_a", "detail_b"],
        "body_fraction_visible": ["common_extent"],
        "blur_level": ["visibility_a", "visibility_b", "detail_a", "detail_b"],
        "occlusion_level": ["visibility_a", "visibility_b", "detail_a", "detail_b"],
        "left_visible_pattern_area_fraction": ["visibility_a"],
        "right_visible_pattern_area_fraction": ["visibility_b"],
        "left_occlusion_fraction": ["detail_a"],
        "right_occlusion_fraction": ["detail_b"],
        "shared_body_region_fraction": ["common_extent"],
        "viewpoint_compatibility_class": ["same_side", "common_extent"],
        "task15i_review_decision": list(EVIDENCE_COMPONENT_FIELDS),
    }
    reasons = {
        "pattern_visibility": "Image-level ordinal visibility is not a YES/NO/UNKNOWN judgment about an E crop or retained region.",
        "side_visibility": "The source left/right/both/frontal/rear viewpoint vocabulary does not identify anatomical sides in an E image pair.",
        "side_evidence_quality": "A source quality rating does not establish whether detail is readable inside the current E region.",
        "body_fraction_visible": "A per-image visible-body fraction has a different denominator from pairwise common extent.",
        "blur_level": "Image blur is an acquisition-quality description, not an E evidence-state target.",
        "occlusion_level": "The source occlusion category is not a direct E region-visibility or detail judgment.",
        "left_visible_pattern_area_fraction": "The original numeric rating is tied to its own legacy pair endpoint and denominator; it is not an E visibility state.",
        "right_visible_pattern_area_fraction": "The original numeric rating is tied to its own legacy pair endpoint and denominator; it is not an E visibility state.",
        "left_occlusion_fraction": "The original numeric occlusion fraction does not provide an E region-detail judgment.",
        "right_occlusion_fraction": "The original numeric occlusion fraction does not provide an E region-detail judgment.",
        "shared_body_region_fraction": "The original pair fraction is not the E common-extent rubric judgment and its source denominator is not interchangeable.",
        "viewpoint_compatibility_class": "Legacy viewpoint compatibility is not the E pair's direct same-side or common-extent judgment.",
        "task15i_review_decision": "Whole-pair reviewability is not any one of the six E component states.",
    }
    catalog = []
    for field in VIEW_FIELDS:
        catalog.append({
            "field": field,
            "original_task": "IMAGE_FACTOR",
            "source_vocabulary": list(IMAGE_FACTOR_CLASSES[field]),
            "source_input_condition": "ORIGINAL_PHASE4_PACKET_JPEG; UNVERIFIED_PHASE6_REVIEW_IMAGE",
            "current_e_related_concepts": related[field],
            "current_e_evidence_conditions": [_TRANSFER_E_CONDITIONS[name] for name in related[field]],
            "current_e_input_condition": EVIDENCE_INPUT_CONDITION,
            "current_e_rubric_version": EVIDENCE_RUBRIC_VERSION,
            "transfer_status": "AUXILIARY_ONLY",
            "why_not_a_direct_e_target": reasons[field],
        })
    for field in NUMERIC_FIELDS:
        catalog.append({
            "field": field,
            "original_task": "STRUCTURAL_NUMERIC_RATING",
            "source_vocabulary": "finite fraction in [0, 1]",
            "source_input_condition": INPUT_CONDITION,
            "current_e_related_concepts": related[field],
            "current_e_evidence_conditions": [_TRANSFER_E_CONDITIONS[name] for name in related[field]],
            "current_e_input_condition": EVIDENCE_INPUT_CONDITION,
            "current_e_rubric_version": EVIDENCE_RUBRIC_VERSION,
            "transfer_status": "AUXILIARY_ONLY",
            "why_not_a_direct_e_target": reasons[field],
        })
    catalog.extend((
        {
            "field": "viewpoint_compatibility_class",
            "original_task": "STRUCTURAL_VIEWPOINT_RATING",
            "source_vocabulary": sorted(VIEWPOINT_CATEGORIES),
            "source_input_condition": INPUT_CONDITION,
            "current_e_related_concepts": related["viewpoint_compatibility_class"],
            "current_e_evidence_conditions": [
                _TRANSFER_E_CONDITIONS[name] for name in related["viewpoint_compatibility_class"]
            ],
            "current_e_input_condition": EVIDENCE_INPUT_CONDITION,
            "current_e_rubric_version": EVIDENCE_RUBRIC_VERSION,
            "transfer_status": "AUXILIARY_ONLY",
            "why_not_a_direct_e_target": reasons["viewpoint_compatibility_class"],
        },
        {
            "field": "task15i_review_decision",
            "original_task": "WHOLE_PAIR_REVIEWABILITY",
            "source_vocabulary": sorted(READINESS_DECISIONS),
            "source_input_condition": "ORIGINAL_TASK15I_PAIR_REVIEW_PACKAGE",
            "current_e_related_concepts": related["task15i_review_decision"],
            "current_e_evidence_conditions": [
                _TRANSFER_E_CONDITIONS[name] for name in related["task15i_review_decision"]
            ],
            "current_e_input_condition": EVIDENCE_INPUT_CONDITION,
            "current_e_rubric_version": EVIDENCE_RUBRIC_VERSION,
            "transfer_status": "AUXILIARY_ONLY",
            "why_not_a_direct_e_target": reasons["task15i_review_decision"],
        },
    ))
    return catalog


def inspect_auxiliary_evidence_transfer(
    auxiliary_dataset_path: Path,
    auxiliary_run_dir: Path,
    evidence_run_dir: Path,
) -> dict:
    """Prepare a metadata-only contract and exposure report for existing source targets."""
    from datetime import datetime, timezone

    started = time.monotonic()
    auxiliary_dataset_path = Path(auxiliary_dataset_path).resolve()
    auxiliary_run_dir = Path(auxiliary_run_dir).resolve()
    evidence_run_dir = Path(evidence_run_dir).resolve()
    dataset = _transfer_json(auxiliary_dataset_path, "legacy auxiliary dataset")
    if (dataset.get("schema_version") != IMAGE_FACTOR_SCHEMA_VERSION
            or dataset.get("purpose") != "ORIGINAL_TASK_AUXILIARY"
            or dataset.get("roles_assigned") is not False
            or dataset.get("current_e_targets_derived") is not False
            or not isinstance(dataset.get("records"), list)
            or not isinstance(dataset.get("counts_by_cohort"), dict)):
        raise ValueError("legacy auxiliary dataset schema or purpose is unsupported")
    if len(dataset["records"]) != sum(
        value.get("record_count", -1) for value in dataset["counts_by_cohort"].values()
        if isinstance(value, dict)
    ):
        raise ValueError("legacy auxiliary dataset cohort counts do not match its records")
    dataset_sha = sha256_file(auxiliary_dataset_path)
    legacy_support = _transfer_legacy_support(dataset)

    aux_plan_path = auxiliary_run_dir / "plan.json"
    aux_run_path = auxiliary_run_dir / "run.json"
    aux_report_path = auxiliary_run_dir / "report.json"
    aux_checkpoint_meta_path = auxiliary_run_dir / "checkpoint" / "checkpoint.json"
    aux_tensor_path = auxiliary_run_dir / "checkpoint" / "checkpoint.safetensors"
    aux_plan = _transfer_json(aux_plan_path, "auxiliary plan")
    aux_run = _transfer_json(aux_run_path, "auxiliary run")
    aux_report = _transfer_json(aux_report_path, "auxiliary report")
    aux_checkpoint = _transfer_json(aux_checkpoint_meta_path, "auxiliary checkpoint metadata")
    aux_dataset_binding = aux_plan.get("dataset")
    aux_config = aux_plan.get("config")
    aux_fingerprints = aux_plan.get("fingerprints")
    if not all(isinstance(value, dict) for value in (aux_dataset_binding, aux_config, aux_fingerprints)):
        raise ValueError("auxiliary plan is missing dataset, config, or fingerprint metadata")
    aux_plan_sha = _canonical_sha256(aux_plan)
    _transfer_check_hash(aux_plan_sha, aux_run.get("plan_sha256"), "auxiliary run plan binding")
    _transfer_check_hash(aux_plan_sha, aux_report.get("plan_sha256"), "auxiliary report plan binding")
    _transfer_check_hash(dataset_sha, aux_dataset_binding.get("sha256"), "auxiliary plan dataset binding")
    if (aux_plan.get("schema_version") != "pferi.auxiliary_training_plan.1"
            or aux_plan.get("pipeline_version") != "pferi.auxiliary_training.1"
            or aux_run.get("schema_version") != "pferi.auxiliary_training_run.1"
            or aux_report.get("schema_version") != "pferi.auxiliary_training_report.1"
            or aux_run.get("pipeline_version") != aux_plan["pipeline_version"]
            or aux_report.get("status") != "COMPLETED"
            or aux_run.get("status") != "COMPLETED"
            or aux_run.get("stage") != "COMPLETED"
            or aux_run.get("process_exit_code") != 0
            or aux_run.get("failure") is not None):
        raise ValueError("auxiliary run is not the supported completed-run schema")
    if (aux_dataset_binding.get("schema_version") != IMAGE_FACTOR_SCHEMA_VERSION
            or aux_dataset_binding.get("record_count") != len(dataset["records"])
            or aux_dataset_binding.get("source_id") != dataset.get("source_id")
            or aux_plan.get("config_sha256") != aux_run.get("config_sha256")
            or aux_plan.get("config_sha256") != aux_fingerprints.get("config_sha256")
            or aux_dataset_binding.get("sha256") != aux_fingerprints.get("dataset_sha256")):
        raise ValueError("auxiliary plan, run, dataset, or config bindings differ")
    if aux_report.get("pipeline_version") not in (None, aux_plan["pipeline_version"]):
        raise ValueError("auxiliary report pipeline does not bind the completed run")

    aux_artifacts = aux_run.get("artifacts")
    if not isinstance(aux_artifacts, dict):
        raise ValueError("auxiliary run artifact manifest is missing")
    aux_artifact_paths = {
        "plan.json": aux_plan_path,
        "report.json": aux_report_path,
        "checkpoint/checkpoint.json": aux_checkpoint_meta_path,
        "checkpoint/checkpoint.safetensors": aux_tensor_path,
    }
    aux_artifact_hashes = {}
    for relative, path in aux_artifact_paths.items():
        digest = sha256_file(path)
        _transfer_check_hash(digest, aux_artifacts.get(relative), f"auxiliary artifact {relative}")
        aux_artifact_hashes[relative] = digest
    tensor_sha = aux_artifact_hashes["checkpoint/checkpoint.safetensors"]
    expected_classes = {field: list(classes) for field, classes in IMAGE_FACTOR_CLASSES.items()}
    model_spec = aux_config.get("model")
    if not isinstance(model_spec, dict):
        raise ValueError("auxiliary plan is missing its model specification")
    from pferi.matcher import DINOV2_MODEL_ID, DINOV2_MODEL_REVISION

    expected_model_spec = {
        "id": DINOV2_MODEL_ID, "revision": DINOV2_MODEL_REVISION,
        "hidden_size": 384, "input_size": 448, "num_hidden_layers": 12, "patch_size": 14,
    }
    if model_spec != expected_model_spec:
        raise ValueError("auxiliary plan model specification is not the pinned DINOv2-small 384/448 contract")
    trainable_names = aux_checkpoint.get("trainable_names")
    if (aux_checkpoint.get("schema_version") != "pferi.image_factor_auxiliary_encoder.checkpoint.1"
            or aux_checkpoint.get("model_version") != "pferi.image_factor_auxiliary_encoder.1"
            or aux_checkpoint.get("role") != "AUXILIARY_ENCODER_NOT_COMPLETE_E"
            or aux_checkpoint.get("model_spec") != model_spec
            or aux_checkpoint.get("classes") != expected_classes
            or aux_plan.get("classes") != expected_classes
            or not isinstance(trainable_names, list) or len(trainable_names) != 32
            or any(not isinstance(name, str) or not name for name in trainable_names)
            or len(trainable_names) != len(set(trainable_names))):
        raise ValueError("auxiliary checkpoint metadata does not match the original-task encoder contract")
    _transfer_check_hash(tensor_sha, aux_checkpoint.get("tensor_sha256"), "auxiliary checkpoint tensor file")

    if any(not isinstance(record.get("expanded_image_id"), str) for record in dataset["records"]):
        raise ValueError("legacy auxiliary record is missing its expanded image ID")
    dataset_by_id = {record["expanded_image_id"]: record for record in dataset["records"]}
    if len(dataset_by_id) != len(dataset["records"]):
        raise ValueError("legacy auxiliary dataset contains duplicate expanded image IDs")
    selected = aux_plan.get("selected_records")
    selection = aux_plan.get("source_selection")
    if not isinstance(selected, list) or not isinstance(selection, dict):
        raise ValueError("auxiliary plan is missing its selected-record split")
    selected_ids, split_counts = set(), Counter()
    for item in selected:
        if not isinstance(item, dict) or item.get("split") not in {"fit", "validation"}:
            raise ValueError("auxiliary selected record has an invalid split")
        record_id = item.get("record_id")
        source = dataset_by_id.get(record_id)
        if (not isinstance(record_id, str) or source is None or record_id in selected_ids
                or item.get("cohort") != source["cohort"]
                or item.get("targets") != source["targets"]
                or item.get("target_mask") != source["target_mask"]
                or not all(source["target_mask"].values())
                or item.get("source_binding") != source["source_binding"]
                or item.get("sha256") != source["input"].get("sha256")):
            raise ValueError("auxiliary selected record does not bind to its original source record")
        selected_ids.add(record_id)
        split_counts[item["split"]] += 1
    split_identities = {
        split: len({item["source_binding"].get("individual_id") for item in selected if item["split"] == split
                    and _transfer_known(item["source_binding"].get("individual_id"))})
        for split in ("fit", "validation")
    }
    if (selection.get("selected_count") != len(selected)
            or selection.get("fit_count") != split_counts["fit"]
            or selection.get("validation_count") != split_counts["validation"]
            or selection.get("fit_identity_count") != split_identities["fit"]
            or selection.get("validation_identity_count") != split_identities["validation"]
            or selection.get("selected_identity_count") != len({
                item["source_binding"].get("individual_id") for item in selected
                if _transfer_known(item["source_binding"].get("individual_id"))
            })
            or selection.get("future_locked_test") is not False
            or split_counts["fit"] + split_counts["validation"] != len(selected)):
        raise ValueError("auxiliary selected-record counts do not match their saved split")

    e_plan_path = evidence_run_dir.parent / "plan.json"
    e_run_path = evidence_run_dir / "run.json"
    e_report_path = evidence_run_dir / "report.json"
    e_plan = _transfer_json(e_plan_path, "partial E plan")
    e_run = _transfer_json(e_run_path, "partial E run")
    e_report = _transfer_json(e_report_path, "partial E report")
    if (not isinstance(e_plan.get("config"), dict) or not isinstance(e_plan.get("input_manifest"), dict)
            or not isinstance(e_plan.get("role_state_counts"), dict)
            or not isinstance(e_run.get("config"), dict) or not isinstance(e_run.get("input_manifest"), dict)
            or not isinstance(e_run.get("implementation_sha256"), dict)
            or not isinstance(e_run.get("model_spec"), dict)
            or not isinstance(e_report.get("implementation_sha256"), dict)):
        raise ValueError("partial E plan, run, or report is missing provenance objects")
    if any(not isinstance(e_plan["role_state_counts"].get(role), dict) for role in ("FIT", "CHECK")):
        raise ValueError("partial E plan is missing FIT or CHECK state counts")
    if (e_plan.get("schema_version") != "pferi.partial_evidence_plan.1"
            or e_plan.get("pipeline_version") != "pferi.evidence_training.1"
            or e_run.get("schema_version") != "pferi.evidence_training_run.2"
            or e_report.get("schema_version") != "pferi.evidence_training_report.2"
            or e_run.get("status") != "COMPLETED_SOURCE_FIT"
            or e_report.get("status") != e_run.get("status")
            or e_run.get("failure") is not None
            or e_report.get("pipeline_version") != e_plan.get("pipeline_version")):
        raise ValueError("partial E run is not the supported completed-run schema")
    e_config_hash = _transfer_hash(e_run.get("config"))
    e_input_hash = _transfer_hash(e_run.get("input_manifest"))
    check_manifest = e_run.get("check_input_manifest")
    if not isinstance(check_manifest, dict):
        raise ValueError("partial E run has no saved CHECK input manifest")
    check_input_hash = _transfer_hash(check_manifest)
    for actual, expected, context in (
        (e_config_hash, e_run.get("config_sha256"), "partial E config"),
        (e_input_hash, e_run.get("input_manifest_sha256"), "partial E input manifest"),
        (check_input_hash, e_run.get("check_input_manifest_sha256"), "partial E CHECK input manifest"),
        (_transfer_hash(e_plan.get("config")), e_plan.get("config_sha256"), "partial E plan config"),
        (_transfer_hash(e_plan.get("input_manifest")), e_plan.get("input_manifest_sha256"), "partial E plan input manifest"),
    ):
        _transfer_check_hash(actual, expected, context)
    if (e_plan.get("config") != e_run.get("config")
            or e_plan.get("config_sha256") != e_run.get("config_sha256")
            or e_plan.get("source_input_manifest_sha256") != e_run.get("input_manifest", {}).get("source_input_manifest_sha256")
            or e_plan.get("source_input_manifest_sha256") != check_manifest.get("source_input_manifest_sha256")
            or e_report.get("config_sha256") != e_run.get("config_sha256")
            or e_report.get("input_manifest_sha256") != e_run.get("input_manifest_sha256")
            or e_report.get("check_input_manifest_sha256") != e_run.get("check_input_manifest_sha256")
            or e_report.get("git_commit") != e_run.get("git_commit")
            or e_report.get("generated_at_utc") != e_run.get("generated_at_utc")):
        raise ValueError("partial E plan, run, report, or source manifest bindings differ")
    if e_plan.get("git_commit") != e_run.get("git_commit"):
        raise ValueError("partial E plan and run Git commits differ")
    e_run_file_sha = sha256_file(e_run_path)
    _transfer_check_hash(e_run_file_sha, e_report.get("run_record_sha256"), "partial E report run record")
    e_checkpoint = e_run.get("checkpoint")
    if not isinstance(e_checkpoint, dict) or not isinstance(e_checkpoint.get("path"), str):
        raise ValueError("completed partial E run has no saved checkpoint binding")
    checkpoint_relative = Path(e_checkpoint["path"])
    if checkpoint_relative.is_absolute() or ".." in checkpoint_relative.parts:
        raise ValueError("partial E checkpoint path must remain within its run directory")
    e_checkpoint_sha = sha256_file(evidence_run_dir / checkpoint_relative)
    _transfer_check_hash(e_checkpoint_sha, e_checkpoint.get("sha256"), "partial E checkpoint file")
    if e_report.get("checkpoint") != e_checkpoint:
        raise ValueError("partial E report checkpoint does not match its run")

    e_observations = e_plan.get("observations")
    if not isinstance(e_observations, list):
        raise ValueError("partial E plan has no source observations")
    observations_by_role = {"FIT": [], "CHECK": []}
    for observation in e_observations:
        role = observation.get("role") if isinstance(observation, dict) else None
        sample = observation.get("source_sample") if isinstance(observation, dict) else None
        if role not in observations_by_role or not isinstance(sample, dict):
            raise ValueError("partial E observation has an invalid saved role or source sample")
        if (not isinstance(sample.get("targets"), dict)
                or set(sample["targets"]) != set(EVIDENCE_COMPONENT_FIELDS)
                or any(value is not None and value not in EVIDENCE_COMPONENT_STATES
                       for value in sample["targets"].values())
                or not isinstance(sample.get("source"), dict)
                or not isinstance(sample["source"].get("resolution_status"), str)
                or not isinstance(sample.get("independent_reference"), bool)
                or not isinstance(sample.get("input_bindings"), dict)
                or set(sample["input_bindings"]) != {"a", "b"}):
            raise ValueError("partial E source observation is missing direct targets or binding status")
        for side in ("a", "b"):
            binding = sample["input_bindings"][side]
            if (not isinstance(binding, dict)
                    or not isinstance(binding.get("file_available"), bool)
                    or not isinstance(binding.get("metadata_eligible"), bool)):
                raise ValueError("partial E input binding lacks bound eligibility metadata")
        observations_by_role[role].append(observation)
    for role, expected in (("FIT", e_run["input_manifest"].get("samples")), ("CHECK", check_manifest.get("samples"))):
        if not isinstance(expected, list) or len(observations_by_role[role]) != len(expected):
            raise ValueError(f"partial E {role} observation count differs from its saved run manifest")
        manifest_by_key = {}
        for sample in expected:
            source = sample.get("source") if isinstance(sample, dict) else None
            if (not isinstance(source, dict) or not isinstance(source.get("case_id"), str)
                    or not isinstance(source.get("assessor_id"), str)):
                raise ValueError(f"partial E {role} manifest sample lacks its source key")
            key = (source["case_id"], source["assessor_id"])
            if key in manifest_by_key:
                raise ValueError(f"partial E {role} manifest has duplicate source keys")
            manifest_by_key[key] = sample
        if len(manifest_by_key) != len(observations_by_role[role]):
            raise ValueError(f"partial E {role} observations do not bind one-to-one to the run manifest")
        for observation in observations_by_role[role]:
            source_sample = observation["source_sample"]
            key = (source_sample["source"].get("case_id"), source_sample["source"].get("assessor_id"))
            manifest_sample = manifest_by_key.get(key)
            if manifest_sample is None or any(
                source_sample.get(field) != manifest_sample.get(field)
                for field in ("targets", "source", "input_bindings", "regions", "exclusions")
            ):
                raise ValueError(f"partial E {role} observation differs from its run input manifest")
        if e_plan["role_state_counts"].get(role, {}).get("observation_count") != len(expected):
            raise ValueError(f"partial E {role} observation count differs from its plan summary")

    exposure = {}
    auxiliary_roles = {}
    for split in ("fit", "validation"):
        auxiliary_roles[split.upper()] = [item for item in selected if item["split"] == split]
        exposure[f"AUXILIARY_{split.upper()}"] = _transfer_exposure(auxiliary_roles[split.upper()], evidence=False)
    for role in ("FIT", "CHECK"):
        exposure[f"E_{role}"] = _transfer_exposure(observations_by_role[role], evidence=True)
    exposure_matrix = {}
    for e_role in ("FIT", "CHECK"):
        for aux_role in ("FIT", "VALIDATION"):
            exposure_matrix[f"E_{e_role}_vs_AUXILIARY_{aux_role}"] = _transfer_overlap(
                exposure[f"E_{e_role}"], exposure[f"AUXILIARY_{aux_role}"],
            )

    direct_targets = []
    active_heads = set(e_run.get("active_heads", []))
    for field in EVIDENCE_COMPONENT_FIELDS:
        per_role = {}
        head = "same_side" if field == "same_side" else field.split("_", 1)[0]
        for role, observations in observations_by_role.items():
            target_values = [observation["source_sample"]["targets"][field] for observation in observations]
            statuses = Counter(
                observation["source_sample"]["source"]["resolution_status"]
                for observation in observations
            )
            independent = Counter(
                "TRUE" if observation["source_sample"]["independent_reference"] else "FALSE"
                for observation in observations
            )
            state_counts = Counter("NULL" if value is None else value for value in target_values)
            per_role[role] = {
                "observation_count": len(target_values),
                "direct_target_count": sum(value is not None for value in target_values),
                "raw_state_counts": dict(sorted(state_counts.items())),
                "resolution_status_counts": dict(sorted(statuses.items())),
                "independent_reference_counts": dict(sorted(independent.items())),
            }
        direct_targets.append({
            "field": field,
            "allowed_states": list(EVIDENCE_COMPONENT_STATES),
            "input_condition": EVIDENCE_INPUT_CONDITION,
            "rubric_version": EVIDENCE_RUBRIC_VERSION,
            "required_evidence_condition": _TRANSFER_E_CONDITIONS[field],
            "training_status": "NOT_TRAINED" if field == "common_extent" else (
                "ACTIVE_PARTIAL_HEAD" if head in active_heads else "NOT_ACTIVE"
            ),
            "direct_source_observations_by_role": per_role,
            "source_resolution_status_is_preserved": True,
        })

    historical_implementation = {
        "auxiliary_dataset": dataset.get("implementation_sha256", {}),
        "auxiliary_plan": aux_plan.get("fingerprints", {}).get("implementation_sha256", {}),
        "evidence_plan": e_plan.get("implementation_sha256", {}),
        "evidence_run": e_run.get("implementation_sha256", {}),
        "evidence_report": e_report.get("implementation_sha256", {}),
        "evidence_source_audit": e_run.get("input_manifest", {}).get("source_audit_provenance", {}).get("implementation_sha256", {}),
    }
    implementation_paths = {
        "scripts/inspect_resources.py", "src/pferi/data/legacy.py", "src/pferi/data/evidence.py",
        "src/pferi/data/core.py", "src/pferi/evidence.py", "src/pferi/evidence_training.py",
        "src/pferi/auxiliary_training.py", "src/pferi/matcher.py",
    }
    for mapping in historical_implementation.values():
        if not isinstance(mapping, dict):
            raise ValueError("saved implementation provenance must be a mapping")
        implementation_paths.update(mapping)
    repository_root = Path(__file__).resolve().parents[3]
    current_implementation = {}
    for relative in sorted(implementation_paths):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe implementation provenance path: {relative!r}")
        current_implementation[relative] = sha256_file(repository_root / path)

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    elapsed = time.monotonic() - started
    if elapsed > 60:
        raise TimeoutError("metadata-only evidence transfer inspection exceeded its 60-second ceiling")
    model_config = model_spec if isinstance(model_spec, dict) else {}
    evidence_model_spec = e_run.get("model_spec", {})
    return {
        "schema_version": "pferi.legacy_evidence_transfer.1",
        "pipeline_version": "pferi.legacy_evidence_transfer_inspector.1",
        "status": "CONTRACT_AND_SOFTWARE_PREPARATION_ONLY",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "training_run_admitted": False,
        "independent_transfer": False,
        "qualified_evidence_transfer": "NOT_ESTABLISHED",
        "source_dataset": {
            "path": str(auxiliary_dataset_path),
            "schema_version": dataset["schema_version"],
            "purpose": dataset["purpose"],
            "generated_at_utc": dataset.get("generated_at_utc"),
            "git_commit": dataset.get("git_commit"),
            "source_id": dataset.get("source_id"),
            "sha256": dataset_sha,
            "roles_assigned": dataset["roles_assigned"],
            "current_e_targets_derived": dataset["current_e_targets_derived"],
            "counts_by_cohort": legacy_support,
        },
        "auxiliary_run": {
            "directory": str(auxiliary_run_dir),
            "plan": {
                "schema_version": aux_plan["schema_version"],
                "pipeline_version": aux_plan["pipeline_version"],
                "canonical_sha256": aux_plan_sha,
                "file_sha256": aux_artifact_hashes["plan.json"],
                "git_base_commit": aux_plan.get("fingerprints", {}).get("git_base_commit"),
                "config": aux_plan.get("config"),
                "config_sha256": aux_plan.get("config_sha256"),
                "dataset": aux_plan.get("dataset"),
                "fingerprints": aux_plan.get("fingerprints"),
                "source_selection": {
                    key: value for key, value in selection.items() if key != "identity_rank"
                },
            },
            "run": {
                "schema_version": aux_run["schema_version"],
                "pipeline_version": aux_run["pipeline_version"],
                "status": aux_run["status"],
                "stage": aux_run["stage"],
                "started_at_utc": aux_run.get("started_at_utc"),
                "finished_at_utc": aux_run.get("finished_at_utc"),
                "git_commit": aux_run.get("git_commit"),
                "config_path": aux_run.get("config_path"),
                "config_sha256": aux_run.get("config_sha256"),
                "plan_sha256": aux_run.get("plan_sha256"),
            },
            "report": {
                "schema_version": aux_report["schema_version"],
                "pipeline_version": aux_report.get("pipeline_version"),
                "status": aux_report["status"],
                "decision": aux_report.get("decision"),
                "plan_sha256": aux_report.get("plan_sha256"),
                "file_sha256": aux_artifact_hashes["report.json"],
            },
            "checkpoint": {
                "schema_version": aux_checkpoint["schema_version"],
                "model_version": aux_checkpoint["model_version"],
                "role": aux_checkpoint["role"],
                "model_spec": aux_checkpoint["model_spec"],
                "classes": aux_checkpoint["classes"],
                "trainable_name_count": len(trainable_names),
                "trainable_names": trainable_names,
                "metadata_file_sha256": aux_artifact_hashes["checkpoint/checkpoint.json"],
                "tensor_file_sha256": tensor_sha,
            },
            "selected_records": {
                "count": len(selected),
                "fit_count": split_counts["fit"],
                "validation_count": split_counts["validation"],
            },
        },
        "evidence_run": {
            "directory": str(evidence_run_dir),
            "plan": {
                "schema_version": e_plan["schema_version"],
                "pipeline_version": e_plan["pipeline_version"],
                "generated_at_utc": e_plan.get("generated_at_utc"),
                "git_commit": e_plan.get("git_commit"),
                "config": e_plan.get("config"),
                "config_sha256": e_plan.get("config_sha256"),
                "input_manifest": e_plan.get("input_manifest"),
                "input_manifest_sha256": e_plan.get("input_manifest_sha256"),
                "source_input_manifest_sha256": e_plan.get("source_input_manifest_sha256"),
                "implementation_sha256": e_plan.get("implementation_sha256"),
            },
            "run": {
                "schema_version": e_run["schema_version"],
                "pipeline_version": e_run["pipeline_version"],
                "status": e_run["status"],
                "generated_at_utc": e_run.get("generated_at_utc"),
                "git_commit": e_run.get("git_commit"),
                "config": e_run.get("config"),
                "config_sha256": e_run.get("config_sha256"),
                "input_manifest": e_run.get("input_manifest"),
                "input_manifest_sha256": e_run.get("input_manifest_sha256"),
                "check_input_manifest": check_manifest,
                "check_input_manifest_sha256": e_run.get("check_input_manifest_sha256"),
                "source_input_manifest_sha256": e_plan.get("source_input_manifest_sha256"),
                "implementation_sha256": e_run.get("implementation_sha256"),
                "model_spec": evidence_model_spec,
                "checkpoint": e_checkpoint,
            },
            "report": {
                "schema_version": e_report["schema_version"],
                "pipeline_version": e_report["pipeline_version"],
                "status": e_report["status"],
                "generated_at_utc": e_report.get("generated_at_utc"),
                "git_commit": e_report.get("git_commit"),
                "run_record_sha256": e_report.get("run_record_sha256"),
                "input_manifest_sha256": e_report.get("input_manifest_sha256"),
                "check_input_manifest_sha256": e_report.get("check_input_manifest_sha256"),
                "config_sha256": e_report.get("config_sha256"),
                "implementation_sha256": e_report.get("implementation_sha256"),
            },
            "current_roles": {
                role: {"observation_count": len(observations_by_role[role]),
                       "state_counts": e_plan.get("role_state_counts", {}).get(role)}
                for role in ("FIT", "CHECK")
            },
            "condition": e_plan.get("condition"),
            "input_condition": EVIDENCE_INPUT_CONDITION,
            "extent_status": e_plan.get("extent_status"),
            "active_heads": e_run.get("active_heads"),
            "trainable_parameters": e_plan.get("trainable_parameters"),
            "checkpoint_file_sha256": e_checkpoint_sha,
        },
        "field_catalog": _transfer_field_catalog(),
        "direct_E_targets": direct_targets,
        "exposure": {
            "auxiliary_input_conditions_by_selected_role": {
                role: dict(sorted(Counter(
                    dataset_by_id[item["record_id"]]["input"].get("condition")
                    for item in auxiliary_roles[role]
                ).items()))
                for role in ("FIT", "VALIDATION")
            },
            "evidence_input_condition": EVIDENCE_INPUT_CONDITION,
            "hash_domains": {
                "auxiliary_selected_input_sha256": "Reviewed packet JPEG file bytes.",
                "evidence_native_input_source_image_sha256": "Raw provider image file bytes.",
                "evidence_images_rgb_sha256": "Decoded native crop RGB bytes.",
            },
            "sets_by_role": exposure,
            "overlap_matrix": exposure_matrix,
            "file_digest_comparison": "NOT_PERFORMED_DIFFERENT_INPUT_AND_PIXEL_HASH_DOMAINS",
            "source_id_match_does_not_establish_pixel_identity": True,
            "check_has_known_auxiliary_fit_exposure": bool(
                exposure_matrix["E_CHECK_vs_AUXILIARY_FIT"]["provider_image_id_overlap"]
                or exposure_matrix["E_CHECK_vs_AUXILIARY_FIT"]["identity_id_overlap"]
                or exposure_matrix["E_CHECK_vs_AUXILIARY_FIT"]["known_source_encounter_overlap"]
            ),
            "new_individual_transfer_certified": False,
            "future_evaluation_requirement": "Resolve source-composition exposure prospectively or evaluate on a prospectively supported new-individual condition.",
        },
        "software_compatibility": {
            "bridge": {
                "encoder": "FrozenDinoEvidenceEncoder",
                "feature": "DINO post-layernorm CLS token",
                "uses_existing_auxiliary_encoder": "ImageFactorAuxiliaryEncoder wrapping an already initialized DINO backbone",
                "model_or_checkpoint_loaded_by_inspector": False,
                "real_checkpoint_loadability": "NOT_ASSESSED_METADATA_ONLY",
            },
            "primary_future_transfer_contrast": {
                "base_condition": "BASE_DINO_CLS",
                "auxiliary_condition": "RETURNED_AUX_DINO_CLS",
                "model_id": model_config.get("id"),
                "revision": model_config.get("revision"),
                "feature_dimension": model_config.get("hidden_size"),
                "input_size": model_config.get("input_size"),
                "processor": {
                    "input_orientation": "AS_DELIVERED_RGB",
                    "resize": [448, 448],
                    "interpolation": "PIL.Image.Resampling.BILINEAR",
                    "normalization_mean": [0.485, 0.456, 0.406],
                    "normalization_std": [0.229, 0.224, 0.225],
                },
                "active_heads": ["visibility", "detail", "same_side"],
                "hidden_dimension": 16,
                "trainable_head_parameters_each": 25929,
                "matched_scope": "Same backbone family/revision, downstream 384-dimensional route, 448-square processor, three active heads, objective, and 16-wide heads.",
                "attribution_limit": "The contrast compares the returned checkpoint as a whole; it does not isolate label meaning, parameter updates, or photo exposure.",
                "comparison_status": "PREPARED_NOT_RUN",
            },
            "historical_MiewID_reference": {
                "feature_dimension": evidence_model_spec.get("embedding_dimension"),
                "hidden_dimension": e_run.get("config", {}).get("hidden_dimension"),
                "active_heads": e_run.get("active_heads"),
                "trainable_head_parameters": e_plan.get("trainable_parameters"),
                "status": "REFERENCE_ONLY_NOT_CAPACITY_MATCHED",
            },
        },
        "historical_implementation_sha256": historical_implementation,
        "current_implementation_sha256": current_implementation,
        "execution": {
            "elapsed_seconds": elapsed,
            "metadata_files_read_only": True,
            "checkpoint_files_hashed_only": True,
            "images_loaded": 0,
            "models_loaded": 0,
            "tensors_deserialized": 0,
            "optimizer_steps": 0,
            "linear_programs": 0,
            "roles_assigned": False,
            "source_annotations_edited": False,
        },
    }


def audit_native_workbooks(root: Path, *, repository_root: Path | None = None) -> dict:
    """Compare the registered native Numbers tables with their candidate CSVs without modifying inputs."""
    from importlib.metadata import version
    from numbers_parser import Document

    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"native workbook audit root is not a directory: {root}")
    repository_root = Path(repository_root or Path(__file__).resolve().parents[3]).resolve()
    input_sources = {}
    native_details = {}
    native_tables = {}
    comparisons = {}
    for mapping in NATIVE_WORKBOOK_MAPPING:
        native_summary, native_table = _read_audit_numbers(Document, root, mapping)
        native_table["key"] = mapping["key"]
        native_details[mapping["source_id"]] = native_summary
        native_tables[mapping["source_id"]] = native_table
        input_sources[("numbers", mapping["numbers"])] = {
            "kind": "numbers", "relative_path": mapping["numbers"],
            "path": native_summary["source"]["path"], "sha256": native_summary["source"]["sha256"],
        }
        for relative in mapping["csv_candidates"]:
            headers, records, source = _read_audit_csv(root, relative, mapping["key"])
            input_sources[("csv", relative)] = {"kind": "csv", **source}
            comparisons.setdefault(mapping["source_id"], {})[relative] = _compare_native_csv(
                {**native_table, "key": mapping["key"]}, headers, records, source,
            )
    input_manifest = sorted(input_sources.values(), key=lambda item: (item["kind"], item["relative_path"]))
    mapping_for_hash = [
        {**entry, "csv_candidates": list(entry["csv_candidates"]), "label_fields": list(entry["label_fields"])}
        for entry in NATIVE_WORKBOOK_MAPPING
    ]
    expanded_overlap = _compare_native_workbooks(
        native_tables["czechlynx_expanded_manual_review"],
        native_tables["czechlynx_expanded_current"],
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    implementation_files = ("src/pferi/data/legacy.py", "scripts/inspect_resources.py")
    return {
        "schema_version": "pferi.native_workbook_csv_audit.1",
        "method_version": "pferi.native_workbook_csv_audit.1",
        "status": "READ_ONLY_SOURCE_COMPARISON",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit,
        "implementation_sha256": {
            relative: sha256_file(repository_root / relative) for relative in implementation_files
        },
        "runtime": {"python": platform.python_version(), "numbers_parser": version("numbers-parser")},
        "configuration_sha256": _canonical_sha256(mapping_for_hash),
        "declared_mapping": mapping_for_hash,
        "input_manifest_sha256": _canonical_sha256(input_manifest),
        "inputs": {"root": str(root), "manifest": input_manifest},
        "admission": {
            "current_roles": "UNASSIGNED",
            "current_e_targets_derived": False,
            "training_admission": "NOT_PERFORMED",
        },
        "native_workbooks": native_details,
        "csv_comparisons": comparisons,
        "expanded_workbook_raw_overlap": {
            **expanded_overlap,
            "interpretation": "Shared source rows are not an independent-observation total.",
        },
    }
