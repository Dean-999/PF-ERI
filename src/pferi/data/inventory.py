"""Metadata-only inventory of raw CzechLynx identities and image rows."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from datetime import datetime

import pandas as pd

from pferi.data.core import image_id, source_path


REGION_VALIDATION_SOURCES = ("foe_bohemia", "foe_carpaths", "snpa")
SPLIT_FIELDS = (
    "split-geo_aware", "split-time_open", "split-time_closed", "split-pose",
)


def _is_unknown(value) -> bool:
    return pd.isna(value) or (isinstance(value, str) and value.strip().upper() in {"", "UNKNOWN"})


def summarize_learning_capacity(inventory: Mapping) -> dict:
    """Summarize raw metadata groups without applying eligibility or selecting roles."""
    encounter_groups = {}
    encounters_by_identity = {}
    unknown_encounter_image_count = 0
    for row in inventory["images"]:
        encounter = row["encounter_id"]
        if _is_unknown(encounter):
            unknown_encounter_image_count += 1
            continue
        key = (row["source"], encounter)
        group = encounter_groups.setdefault(key, {"image_count": 0, "individual_ids": set()})
        group["image_count"] += 1
        group["individual_ids"].add(row["individual_id"])
        encounters_by_identity.setdefault(row["individual_id"], set()).add(key)

    identities_by_exposure = {
        "recorded_exposure": {"identity_count": 0, "with_at_least_2_known_encounters": 0},
        "no_recorded_exposure": {"identity_count": 0, "with_at_least_2_known_encounters": 0},
    }
    for identity in inventory["identities"]:
        exposure = "recorded_exposure" if identity["recorded_development"] else "no_recorded_exposure"
        counts = identities_by_exposure[exposure]
        counts["identity_count"] += 1
        if len(encounters_by_identity.get(identity["individual_id"], ())) >= 2:
            counts["with_at_least_2_known_encounters"] += 1

    return {
        "known_source_encounter_group_count": len(encounter_groups),
        "multi_image_encounter_group_count": sum(
            group["image_count"] > 1 for group in encounter_groups.values()
        ),
        "multi_identity_encounter_group_count": sum(
            len(group["individual_ids"]) > 1 for group in encounter_groups.values()
        ),
        "unknown_encounter_image_count": unknown_encounter_image_count,
        "identity_encounter_capacity_by_exposure": identities_by_exposure,
    }


def summarize_supervision_capacity(provider_rows, *, recorded_identity_ids) -> dict:
    """Count raw pose, mask, and coat metadata without qualifying supervision."""
    required_fields = {
        "source", "unique_name", "path", "mask", "pose", "coat_pattern",
    }
    rows = list(provider_rows)
    if not isinstance(recorded_identity_ids, (set, frozenset)):
        raise ValueError("recorded_identity_ids must be a set of known IDs")
    if any(not isinstance(value, str) or _is_unknown(value) for value in recorded_identity_ids):
        raise ValueError("recorded_identity_ids must contain known, nonblank IDs")
    identities_by_source = {}
    identities_by_exposure = {
        "recorded_exposure": set(),
        "other_raw": set(),
    }
    counts_by_source = {}
    counts_by_exposure = {
        "recorded_exposure": Counter(),
        "other_raw": Counter(),
    }
    pose_identities_by_source = {}
    pose_identities_by_exposure = {
        "recorded_exposure": set(),
        "other_raw": set(),
    }
    state_counts = Counter()
    key_frequency = Counter()
    dictionary_key_counts = Counter()
    finite_point_count = 0
    finite_point_rows = set()
    outside_declared_canvas_point_count = 0
    outside_declared_canvas_rows = set()
    unknown_canvas_point_count = 0
    unknown_canvas_rows = set()
    nonblank_mask_count = 0
    declared_canvas_count = 0
    nonblank_undeclared_canvas_count = 0
    known_identities = set()
    coat_counts = Counter()
    missing_coat_count = 0

    for provider_row, row in enumerate(rows, 2):
        if not isinstance(row, Mapping):
            raise ValueError(f"provider row {provider_row} must be a mapping")
        missing = required_fields - set(row)
        if missing:
            raise ValueError(f"provider row {provider_row} is missing fields: {sorted(missing)}")
        identity, source = row["unique_name"], row["source"]
        if not isinstance(identity, str) or _is_unknown(identity):
            raise ValueError(f"provider row {provider_row} has an unknown identity")
        if not isinstance(source, str) or _is_unknown(source):
            raise ValueError(f"provider row {provider_row} has an unknown source")
        known_identities.add(identity)

        group = "recorded_exposure" if identity in recorded_identity_ids else "other_raw"
        identities_by_source.setdefault(source, set()).add(identity)
        identities_by_exposure[group].add(identity)
        counts_by_source.setdefault(source, Counter())["raw_image_count"] += 1
        counts_by_exposure[group]["raw_image_count"] += 1

        raw_mask = row["mask"]
        canvas = None
        has_mask_text = isinstance(raw_mask, str) and bool(raw_mask.strip())
        if has_mask_text:
            nonblank_mask_count += 1
            try:
                mask = json.loads(raw_mask)
            except json.JSONDecodeError:
                mask = None
            size = mask.get("size") if isinstance(mask, dict) else None
            if (
                isinstance(size, list) and len(size) == 2
                and all(type(value) is int and value > 0 for value in size)
            ):
                canvas = size
                declared_canvas_count += 1
            else:
                nonblank_undeclared_canvas_count += 1

        raw_pose = row["pose"]
        has_pose_text = isinstance(raw_pose, str) and bool(raw_pose.strip())
        if has_pose_text:
            counts_by_source[source]["nonblank_pose_image_count"] += 1
            counts_by_exposure[group]["nonblank_pose_image_count"] += 1
            pose_identities_by_source.setdefault(source, set()).add(identity)
            pose_identities_by_exposure[group].add(identity)
            try:
                pose = json.loads(raw_pose)
            except json.JSONDecodeError:
                state_counts["malformed_json"] += 1
            else:
                if isinstance(pose, dict):
                    dictionary_key_counts[len(pose)] += 1
                if pose == {}:
                    state_counts["empty_object"] += 1
                elif not isinstance(pose, dict):
                    state_counts["invalid_coordinate_structure"] += 1
                else:
                    valid_structure = True
                    points = []
                    for name, coordinates in pose.items():
                        key_frequency[name] += 1
                        if not isinstance(name, str) or not name.strip():
                            valid_structure = False
                        point_is_valid = (
                            isinstance(coordinates, list)
                            and len(coordinates) == 2
                            and all(
                                type(value) is int
                                or (type(value) is float and math.isfinite(value))
                                for value in coordinates
                            )
                        )
                        if point_is_valid:
                            points.append(coordinates)
                        else:
                            valid_structure = False
                    state_counts[
                        "nonempty_well_formed" if valid_structure
                        else "invalid_coordinate_structure"
                    ] += 1

                    for x, y in points:
                        finite_point_count += 1
                        finite_point_rows.add(provider_row)
                        if canvas is None:
                            unknown_canvas_point_count += 1
                            unknown_canvas_rows.add(provider_row)
                        elif not (0 <= x < canvas[1] and 0 <= y < canvas[0]):
                            outside_declared_canvas_point_count += 1
                            outside_declared_canvas_rows.add(provider_row)
        else:
            state_counts["missing"] += 1

        coat = row["coat_pattern"]
        if isinstance(coat, str) and coat.strip():
            coat_counts[coat] += 1
        else:
            missing_coat_count += 1

    unknown_recorded_ids = sorted(recorded_identity_ids - known_identities)
    if unknown_recorded_ids:
        raise ValueError(
            "recorded_identity_ids contains IDs absent from the provider rows: "
            f"{unknown_recorded_ids}"
        )

    by_source = {}
    for source in sorted(identities_by_source):
        counts = counts_by_source[source]
        by_source[source] = {
            "raw_image_count": counts["raw_image_count"],
            "raw_identity_count": len(identities_by_source[source]),
            "nonblank_pose_image_count": counts["nonblank_pose_image_count"],
            "nonblank_pose_identity_count": len(pose_identities_by_source.get(source, set())),
        }
    by_exposure = {}
    for group in ("recorded_exposure", "other_raw"):
        counts = counts_by_exposure[group]
        by_exposure[group] = {
            "raw_image_count": counts["raw_image_count"],
            "raw_identity_count": len(identities_by_exposure[group]),
            "nonblank_pose_image_count": counts["nonblank_pose_image_count"],
            "nonblank_pose_identity_count": len(pose_identities_by_exposure[group]),
        }

    return {
        "raw_image_count": len(rows),
        "raw_identity_count": len(known_identities),
        "by_source": by_source,
        "by_recorded_exposure": by_exposure,
        "mask": {
            "nonblank_image_count": nonblank_mask_count,
            "declared_canvas_image_count": declared_canvas_count,
            "nonblank_without_declared_canvas_image_count": nonblank_undeclared_canvas_count,
            "canvas_unavailable_image_count": len(rows) - declared_canvas_count,
        },
        "pose": {
            "image_count_by_state": {
                state: state_counts[state]
                for state in (
                    "missing", "empty_object", "malformed_json",
                    "invalid_coordinate_structure", "nonempty_well_formed",
                )
            },
            "raw_key_name_count": len(key_frequency),
            "raw_key_frequency_by_name": dict(sorted(key_frequency.items())),
            "dictionary_key_count_image_counts": {
                str(key_count): count
                for key_count, count in sorted(dictionary_key_counts.items())
            },
            "finite_2d_numeric_point_count": finite_point_count,
            "image_count_with_finite_points": len(finite_point_rows),
            "outside_declared_canvas_point_count": outside_declared_canvas_point_count,
            "outside_declared_canvas_image_count": len(outside_declared_canvas_rows),
            "unknown_canvas_point_count": unknown_canvas_point_count,
            "unknown_canvas_image_count": len(unknown_canvas_rows),
        },
        "coat_pattern": {
            "raw_category_image_counts": dict(sorted(coat_counts.items())),
            "missing_image_count": missing_coat_count,
        },
    }


def build_raw_identity_inventory(
    provider_rows,
    *,
    available_image_ids,
    development_image_ids,
    legacy_flagged_identity_ids,
    metadata_assigned_identity_ids,
) -> dict:
    """Inventory provider metadata without loading images or copying mask text."""
    required_fields = {
        "source", "date", "encounter", "unique_name", "path", "trap_id", "mask",
        *SPLIT_FIELDS,
    }
    rows = list(provider_rows)
    image_rows, seen_ids, seen_paths = [], set(), set()
    for provider_row, provider in enumerate(rows, 2):
        if not isinstance(provider, Mapping):
            raise ValueError(f"provider row {provider_row} must be a mapping")
        missing = required_fields - set(provider)
        if missing:
            raise ValueError(f"provider row {provider_row} is missing fields: {sorted(missing)}")
        individual_id, source, raw_path = (
            provider["unique_name"], provider["source"], provider["path"]
        )
        if not isinstance(individual_id, str) or _is_unknown(individual_id):
            raise ValueError(f"provider row {provider_row} has an unknown identity")
        if not isinstance(source, str) or _is_unknown(source) or source not in REGION_VALIDATION_SOURCES:
            raise ValueError(f"provider row {provider_row} has an unknown source")
        if not isinstance(raw_path, str):
            raise ValueError(f"provider row {provider_row} has an invalid path")
        relative_path = source_path(raw_path)
        identifier = image_id(relative_path)
        if relative_path in seen_paths or identifier in seen_ids:
            raise ValueError("provider rows contain duplicate source paths or ambiguous image IDs")
        seen_paths.add(relative_path)
        seen_ids.add(identifier)

        date_source = provider["date"]
        parsed_date = None
        if not _is_unknown(date_source):
            try:
                parsed_date = datetime.strptime(date_source, "%d-%m-%Y").date().isoformat()
            except (TypeError, ValueError):
                pass
        encounter_id = provider["encounter"]
        raw_mask = provider["mask"]
        mask_present = isinstance(raw_mask, str) and bool(raw_mask.strip())
        image_rows.append({
            "provider_row": provider_row,
            "image_id": identifier,
            "source": source,
            "source_path": relative_path,
            "individual_id": individual_id,
            "date_source": date_source,
            "parsed_date": parsed_date,
            "encounter_id": encounter_id,
            "trap_id_source": provider["trap_id"],
            **{field: provider[field] for field in SPLIT_FIELDS},
            "file_available": False,
            "mask_present": mask_present,
            "_date_invalid": not _is_unknown(date_source) and parsed_date is None,
        })

    known_image_ids = set(seen_ids)
    known_identity_ids = {row["individual_id"] for row in image_rows}

    def checked_ids(name, values, known):
        if not isinstance(values, (set, frozenset)):
            raise ValueError(f"{name} must be a set of known IDs")
        normalized = set()
        for value in values:
            if not isinstance(value, str) or _is_unknown(value):
                raise ValueError(f"{name} must contain known, nonblank IDs")
            normalized.add(value)
        unknown = sorted(normalized - known)
        if unknown:
            raise ValueError(f"{name} contains IDs absent from the provider rows: {unknown}")
        return normalized

    available = checked_ids("available_image_ids", available_image_ids, known_image_ids)
    development_images = checked_ids(
        "development_image_ids", development_image_ids, known_image_ids
    )
    legacy_ids = checked_ids(
        "legacy_flagged_identity_ids", legacy_flagged_identity_ids, known_identity_ids
    )
    assigned_ids = checked_ids(
        "metadata_assigned_identity_ids", metadata_assigned_identity_ids, known_identity_ids
    )

    dates_by_encounter = {}
    rows_by_encounter = {}
    for row in image_rows:
        source, encounter, date = row["source"], row["encounter_id"], row["parsed_date"]
        if _is_unknown(encounter):
            continue
        key = (source, encounter)
        rows_by_encounter.setdefault(key, []).append(row)
        if date is not None:
            dates_by_encounter.setdefault(key, set()).add(date)
    conflicting_encounters = {
        key for key, dates in dates_by_encounter.items() if len(dates) > 1
    }
    conflicts = [
        {
            "source": source,
            "encounter_id": encounter,
            "parsed_dates": sorted(dates_by_encounter[(source, encounter)]),
            "provider_rows": [row["provider_row"] for row in rows_by_encounter[(source, encounter)]],
            "image_ids": [row["image_id"] for row in rows_by_encounter[(source, encounter)]],
        }
        for source, encounter in sorted(conflicting_encounters)
    ]

    for row in image_rows:
        row["file_available"] = row["image_id"] in available
        reasons = []
        if not row["file_available"]:
            reasons.append("file_unavailable")
        if not row["mask_present"]:
            reasons.append("missing_mask")
        if row.pop("_date_invalid"):
            reasons.append("invalid_date")
        elif row["parsed_date"] is None:
            reasons.append("unknown_date")
        if _is_unknown(row["encounter_id"]):
            reasons.append("unknown_encounter")
        if _is_unknown(row["trap_id_source"]):
            reasons.append("unknown_trap")
        if (not _is_unknown(row["encounter_id"])
                and (row["source"], row["encounter_id"]) in conflicting_encounters):
            reasons.append("conflicting_encounter_dates")
        row["eligibility_reasons"] = reasons
        row["metadata_eligible"] = not reasons

    identities_by_id = {}
    for row in image_rows:
        individual = row["individual_id"]
        identities_by_id.setdefault(individual, []).append(row)

    identities = []
    for individual in sorted(identities_by_id):
        members = identities_by_id[individual]
        counts_by_source = Counter(row["source"] for row in members)
        counts_by_split = {
            field: dict(sorted(Counter(row[field] for row in members).items()))
            for field in SPLIT_FIELDS
        }
        date_counts = Counter(row["parsed_date"] for row in members if row["parsed_date"] is not None)
        identities.append({
            "individual_id": individual,
            "image_ids": [row["image_id"] for row in members],
            "sources": sorted(counts_by_source),
            "image_count": len(members),
            "metadata_eligible_image_count": sum(row["metadata_eligible"] for row in members),
            "counts_by_source": dict(sorted(counts_by_source.items())),
            "counts_by_split": counts_by_split,
            "dates": sorted(date_counts),
            "date_counts": dict(sorted(date_counts.items())),
            "recorded_development": any(row["image_id"] in development_images for row in members),
            "legacy_history_flag": individual in legacy_ids,
            "assigned_in_stopped_preparation": individual in assigned_ids,
        })

    by_source = {}
    for source in sorted({row["source"] for row in image_rows}):
        members = [row for row in image_rows if row["source"] == source]
        eligible_members = [row for row in members if row["metadata_eligible"]]
        by_source[source] = {
            "raw_image_count": len(members),
            "raw_identity_count": len({row["individual_id"] for row in members}),
            "metadata_eligible_image_count": len(eligible_members),
            "metadata_eligible_identity_count": len({row["individual_id"] for row in eligible_members}),
        }
    provider_split_counts = {
        field: dict(sorted(Counter(row[field] for row in image_rows).items()))
        for field in SPLIT_FIELDS
    }
    summary = {
        "raw_image_count": len(image_rows),
        "raw_identity_count": len(identities),
        "metadata_eligible_image_count": sum(row["metadata_eligible"] for row in image_rows),
        "metadata_eligible_identity_count": sum(
            identity["metadata_eligible_image_count"] > 0 for identity in identities
        ),
        "by_source": by_source,
        "provider_split_counts": provider_split_counts,
        "flags": {
            "recorded_development_image_count": len(development_images),
            "recorded_development_identity_count": sum(item["recorded_development"] for item in identities),
            "legacy_history_flagged_identity_count": sum(item["legacy_history_flag"] for item in identities),
            "assigned_in_stopped_preparation_identity_count": sum(
                item["assigned_in_stopped_preparation"] for item in identities
            ),
            "historical_access": "UNKNOWN",
        },
        "conflicts": conflicts,
    }
    return {
        "method_version": "m3.raw_identity.inventory.1",
        "images": image_rows,
        "identities": identities,
        "summary": summary,
    }
