"""Read-only adapter for preserved PF-ERI numeric and categorical resources."""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict, deque
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Mapping

from pferi.data.core import sha256_file, source_path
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
