"""Print metadata-only CzechLynx resource and exposure capacity."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from pferi.data.core import image_id, load_config, source_path
from pferi.data.evidence import load_learning_bundle, summarize_learning_bundle
from pferi.data.inventory import (
    _is_unknown,
    build_raw_identity_inventory,
    summarize_learning_capacity,
)


EXPOSURE_SCHEMA = "pferi.recorded_exposure.1"


def _resource_path(repository_root: Path, value, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"resource path {name!r} must be a nonblank string")
    path = Path(value)
    return path if path.is_absolute() else repository_root / path


def _exposure_ids(path: Path) -> tuple[set[str], set[str], dict]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("schema_version") != EXPOSURE_SCHEMA:
        raise ValueError(f"exposure record must use schema {EXPOSURE_SCHEMA!r}")
    ids = {}
    for field in ("image_ids", "individual_ids"):
        values = record.get(field)
        if not isinstance(values, list) or any(
            not isinstance(value, str) or _is_unknown(value) for value in values
        ):
            raise ValueError(f"exposure {field} must be a list of known, nonblank IDs")
        if len(values) != len(set(values)):
            raise ValueError(f"exposure {field} contains duplicate IDs")
        ids[field] = set(values)
    for field in ("historical_access", "checkpoint_overlap"):
        if field not in record:
            raise ValueError(f"exposure record is missing {field!r}")
    return ids["image_ids"], ids["individual_ids"], record


def inspect_resources(config_path: Path, *, learning_bundle: Path | None = None) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(config_path)
    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("resource configuration must contain a paths mapping")
    metadata_path = _resource_path(repository_root, paths.get("metadata_csv"), "metadata_csv")
    image_root = _resource_path(repository_root, paths.get("image_root"), "image_root")
    exposure_path = _resource_path(repository_root, paths.get("exposure"), "exposure")

    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if "path" not in (reader.fieldnames or []):
            raise ValueError("provider metadata is missing the 'path' column")
        provider_rows = list(reader)

    available_image_ids = set()
    for provider_row, row in enumerate(provider_rows, 2):
        raw_path = row.get("path")
        if not isinstance(raw_path, str):
            raise ValueError(f"provider row {provider_row} has an invalid path")
        relative_path = source_path(raw_path)
        if (image_root / relative_path).is_file():
            available_image_ids.add(image_id(relative_path))

    exposure_image_ids, exposure_individual_ids, exposure_record = _exposure_ids(exposure_path)
    inventory = build_raw_identity_inventory(
        provider_rows,
        available_image_ids=available_image_ids,
        # This legacy inventory argument records historical exposure, not a future split.
        development_image_ids=exposure_image_ids,
        legacy_flagged_identity_ids=set(),
        metadata_assigned_identity_ids=set(),
    )
    identity_by_image = {
        row["image_id"]: row["individual_id"] for row in inventory["images"]
    }
    mapped_exposure_individual_ids = {
        identity_by_image[image] for image in exposure_image_ids
    }
    if mapped_exposure_individual_ids != exposure_individual_ids:
        missing = sorted(mapped_exposure_individual_ids - exposure_individual_ids)
        extra = sorted(exposure_individual_ids - mapped_exposure_individual_ids)
        raise ValueError(
            "exposure individual_ids do not agree with the image-to-identity mapping "
            f"(missing={missing}, extra={extra})"
        )

    summary = inventory["summary"]
    remaining_images = summary["raw_image_count"] - len(exposure_image_ids)
    remaining_identities = summary["raw_identity_count"] - len(exposure_individual_ids)
    unexposed_eligible_images = sum(
        row["metadata_eligible"] and row["individual_id"] not in exposure_individual_ids
        for row in inventory["images"]
    )
    unexposed_eligible_identities = sum(
        identity["metadata_eligible_image_count"] > 0
        and identity["individual_id"] not in exposure_individual_ids
        for identity in inventory["identities"]
    )

    print("CzechLynx raw identity inventory (metadata only)")
    print(
        f"Raw: images={summary['raw_image_count']}, identities={summary['raw_identity_count']}, "
        f"available_files={len(available_image_ids)}"
    )
    print(
        f"Recorded exposure: images={len(exposure_image_ids)}, "
        f"identities={len(exposure_individual_ids)}, "
        f"historical_access={exposure_record['historical_access']}, "
        f"checkpoint_overlap={exposure_record['checkpoint_overlap']}"
    )
    print(
        f"Outside recorded exposure: image_ids={remaining_images}, "
        f"identity_ids={remaining_identities}"
    )
    print(
        f"Metadata eligible: images={summary['metadata_eligible_image_count']}, "
        f"identities={summary['metadata_eligible_identity_count']}"
    )
    print(
        f"Metadata eligible outside recorded exposure: images={unexposed_eligible_images}, "
        f"identities={unexposed_eligible_identities}"
    )
    for source, counts in summary["by_source"].items():
        print(
            f"{source}: images={counts['raw_image_count']}, "
            f"identities={counts['raw_identity_count']}, "
            f"eligible_images={counts['metadata_eligible_image_count']}, "
            f"eligible_identities={counts['metadata_eligible_identity_count']}"
        )
    print("Partition selection: NO_PARTITION_SELECTED")
    print(
        f"Identity reference: {config['reference_basis']}; "
        f"independent field validation: {config['independent_field_validation']}"
    )
    print("Evidence annotations: NOT_READY")
    print(
        "Current inventory flags: legacy history and stopped-preparation assignments "
        "were not imported; archived history remains at local_data/history/source."
    )
    capacity = summarize_learning_capacity(inventory)
    identity_capacity = capacity["identity_encounter_capacity_by_exposure"]
    print("Learning capacity (raw metadata only; future roles unassigned)")
    print(
        f"Known (source, encounter) groups: {capacity['known_source_encounter_group_count']}; "
        f"multi-image: {capacity['multi_image_encounter_group_count']}; "
        "spanning multiple official identities: "
        f"{capacity['multi_identity_encounter_group_count']}"
    )
    print(f"Images with unknown encounters: {capacity['unknown_encounter_image_count']}")
    print(
        "Identities with >=2 distinct known encounters: "
        f"recorded_exposure={identity_capacity['recorded_exposure']['with_at_least_2_known_encounters']}/"
        f"{identity_capacity['recorded_exposure']['identity_count']}; "
        f"no_recorded_exposure={identity_capacity['no_recorded_exposure']['with_at_least_2_known_encounters']}/"
        f"{identity_capacity['no_recorded_exposure']['identity_count']}"
    )
    if learning_bundle is not None:
        bundle = load_learning_bundle(learning_bundle, inventory)
        print("Supplied learning bundle (structural checks only; references unqualified)")
        print(json.dumps(summarize_learning_bundle(bundle, inventory), indent=2))


def main(argv: list[str] | None = None) -> int:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=repository_root / "configs" / "resources.yaml",
        help="resource configuration (default: configs/resources.yaml)",
    )
    parser.add_argument(
        "--learning-bundle", type=Path,
        help="validate a supplied private learning JSON bundle without writing or selecting roles",
    )
    args = parser.parse_args(argv)
    inspect_resources(args.config, learning_bundle=args.learning_bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
