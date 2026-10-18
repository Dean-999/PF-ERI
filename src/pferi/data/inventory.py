"""Metadata-only inventory of raw CzechLynx identities and image rows."""

from __future__ import annotations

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
