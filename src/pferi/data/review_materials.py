"""Prepare bounded, blinded qualification materials from recorded metadata."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import platform
import random
import secrets
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from pferi.data.core import image_id, load_config, sha256_file, source_path
from pferi.data.evidence import load_learning_bundle
from pferi.data.inventory import _is_unknown, build_raw_identity_inventory
from pferi.io import _atomic_write_json
from pferi.mask_qa.qa import decode_mask
from pferi.matcher import native_mask_rectangle_rgb


SEED = 20261018
MEASURABILITY_SEED = 20261020
PRODUCER_PROTOCOL = "producer_diagnostic"
PRODUCER_SEED = 20261021
PRODUCER_REFERENCE_PROTOCOL = "producer_reference_check"
PRODUCER_REFERENCE_SEED = 20261022
PRODUCER_METHOD_VERSION = "pferi.producer_preparation.1"
PRODUCER_REFERENCE_METHOD_VERSION = "pferi.producer_reference_preparation.1"
PRODUCER_PROTOCOLS = {
    PRODUCER_PROTOCOL: (PRODUCER_SEED, PRODUCER_METHOD_VERSION),
    PRODUCER_REFERENCE_PROTOCOL: (PRODUCER_REFERENCE_SEED, PRODUCER_REFERENCE_METHOD_VERSION),
}
SOURCES = ("foe_bohemia", "foe_carpaths", "snpa")
FAMILIARIZATION_PROTOCOL = "familiarization"
MEASURABILITY_PROTOCOL = "measurability"
RUBRIC_VERSION = "pferi.lateral_coat.1"
INPUT_CONDITION = "DATASET_MASK_BBOX_NATIVE_RGB"
PREPARATION_SCHEMA = "pferi.qualification_preparation.1"
METHOD_VERSION = "pferi.qualification_materials.1"
MEASURABILITY_METHOD_VERSION = "pferi.measurability_materials.1"
LEARNING_SCHEMA = "pferi.learning.1"
EXPOSURE_SCHEMA = "pferi.recorded_exposure.1"
REFERENCE_RECOVERY_SCHEMA = "pferi.reference_recovery_preparation.1"
REFERENCE_RECOVERY_METHOD_VERSION = "pferi.reference_recovery_materials.1"
REFERENCE_WITNESS_NOMINATION_SCHEMA = "pferi.reference_witness_nomination.1"
REFERENCE_WITNESS_NOMINATION_REPORT_SCHEMA = "pferi.reference_witness_nomination_report.1"
REFERENCE_WITNESS_NOMINATION_METHOD_VERSION = "pferi.reference_witness_candidates.1"
REFERENCE_WITNESS_NOMINATION_SEED = 20261030
REFERENCE_WITNESS_STRATA = (
    "complementary_horizontal_border_contacts",
    "other_border_contacts",
    "no_border_contacts",
)
REFERENCE_RECOVERY_IMPLEMENTATION_FILES = (
    "src/pferi/data/review_materials.py",
    "src/pferi/data/review_page.py",
    "src/pferi/data/review_answers.py",
    "src/pferi/data/evidence.py",
    "src/pferi/data/core.py",
    "scripts/prepare_review.py",
)
IMPLEMENTATION_FILES = (
    "src/pferi/data/review_materials.py",
    "src/pferi/data/review_page.py",
    "src/pferi/data/core.py",
    "src/pferi/data/evidence.py",
    "src/pferi/matcher.py",
    "src/pferi/mask_qa/qa.py",
    "scripts/prepare_review.py",
)


class _CropFailure(ValueError):
    def __init__(self, stage: str, message: str, source_image_sha256: str | None = None):
        super().__init__(message)
        self.stage = stage
        self.source_image_sha256 = source_image_sha256


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _parse_json(data: bytes, path: Path) -> dict:
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: JSON input is not valid UTF-8 at byte {error.start}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path}: JSON root must be an object")
    return value


def _read_json(path: Path) -> dict:
    return _parse_json(path.read_bytes(), path)


def _resource_path(repository_root: Path, value, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"resource path {name!r} must be a nonblank string")
    path = Path(value)
    return (path if path.is_absolute() else repository_root / path).resolve()


def _exposure_ids(path: Path, raw_bytes: bytes) -> tuple[set[str], set[str]]:
    record = _parse_json(raw_bytes, path)
    if record.get("schema_version") != EXPOSURE_SCHEMA:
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
    return ids["image_ids"], ids["individual_ids"]


def _load_context(
    config_path: Path,
    closed_input_path: Path | None = None,
    *,
    include_closed: bool = True,
) -> dict:
    repository_root = Path(__file__).resolve().parents[3]
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("resource configuration must contain a paths mapping")
    metadata_path = _resource_path(repository_root, paths.get("metadata_csv"), "metadata_csv")
    image_root = _resource_path(repository_root, paths.get("image_root"), "image_root")
    exposure_path = _resource_path(repository_root, paths.get("exposure"), "exposure")
    model_cache = (
        _resource_path(repository_root, paths["model_cache"], "model_cache")
        if "model_cache" in paths else None
    )
    closed_path = (
        Path(closed_input_path).resolve() if closed_input_path is not None else
        repository_root / "local_data/history/outputs/m3/identity_comparison_runs/run_raw_fixed/input.json"
    ) if include_closed else None

    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if "path" not in (reader.fieldnames or []):
            raise ValueError("provider metadata is missing the 'path' column")
        provider_rows = list(reader)

    available_image_ids = set()
    provider_by_image = {}
    for provider_row, row in enumerate(provider_rows, 2):
        raw_path = row.get("path")
        if not isinstance(raw_path, str):
            raise ValueError(f"provider row {provider_row} has an invalid path")
        relative_path = source_path(raw_path)
        identifier = image_id(relative_path)
        provider_by_image[identifier] = row
        if (image_root / relative_path).is_file():
            available_image_ids.add(identifier)

    exposure_bytes = exposure_path.read_bytes()
    exposure_image_ids, exposure_individual_ids = _exposure_ids(exposure_path, exposure_bytes)
    inventory = build_raw_identity_inventory(
        provider_rows,
        available_image_ids=available_image_ids,
        development_image_ids=exposure_image_ids,
        legacy_flagged_identity_ids=set(),
        metadata_assigned_identity_ids=set(),
    )
    identity_by_image = {row["image_id"]: row["individual_id"] for row in inventory["images"]}
    mapped_exposure_individual_ids = {identity_by_image[image] for image in exposure_image_ids}
    if mapped_exposure_individual_ids != exposure_individual_ids:
        missing = sorted(mapped_exposure_individual_ids - exposure_individual_ids)
        extra = sorted(exposure_individual_ids - mapped_exposure_individual_ids)
        raise ValueError(
            "exposure individual_ids do not agree with the image-to-identity mapping "
            f"(missing={missing}, extra={extra})"
        )

    closed_image_ids = set()
    if closed_path is not None:
        closed_record = _read_json(closed_path)
        snapshots = closed_record.get("truth_snapshot")
        if not isinstance(snapshots, list):
            raise ValueError(f"{closed_path}: truth_snapshot must be a list")
        for index, snapshot in enumerate(snapshots):
            image_ids = snapshot.get("image_ids") if isinstance(snapshot, dict) else None
            if not isinstance(image_ids, dict):
                raise ValueError(f"{closed_path}: truth_snapshot[{index}].image_ids must be an object")
            for value in image_ids.values():
                if not isinstance(value, str) or _is_unknown(value):
                    raise ValueError(f"{closed_path}: truth_snapshot[{index}].image_ids contains an invalid ID")
                closed_image_ids.add(value)

    inputs = {
        "metadata_csv": metadata_path,
        "exposure": exposure_path,
        "resources_config": config_path,
    }
    if closed_path is not None:
        inputs["closed_input"] = closed_path
    input_records = {
        name: {"path": str(path.resolve()), "sha256": (
            hashlib.sha256(exposure_bytes).hexdigest() if name == "exposure" else sha256_file(path)
        )}
        for name, path in inputs.items()
    }
    return {
        "repository_root": repository_root,
        "config": config,
        "config_path": config_path,
        "metadata_path": metadata_path,
        "image_root": image_root,
        "exposure_path": exposure_path,
        "model_cache": model_cache,
        "closed_path": closed_path,
        "provider_rows": provider_by_image,
        "inventory": inventory,
        "recorded_identity_ids": exposure_individual_ids,
        "recorded_image_ids": exposure_image_ids,
        "closed_image_ids": closed_image_ids,
        "inputs": input_records,
        "exposure_snapshot_bytes": exposure_bytes,
    }


def load_review_inventory(config_path: Path) -> dict:
    """Load and strictly bind provider metadata to files and recorded exposure."""
    return _load_context(Path(config_path), include_closed=False)["inventory"]


def _check_output_path(output_folder: Path, context: dict) -> Path:
    requested = Path(output_folder).absolute()
    if requested.is_symlink():
        raise FileExistsError(f"qualification output folder is a symbolic link: {requested}")
    target = requested.resolve()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"qualification output folder already exists: {target}")
    protected = [context["image_root"], context["repository_root"] / "local_data/history"]
    if context["model_cache"] is not None:
        protected.append(context["model_cache"])
    for root in protected:
        if target == root or root in target.parents:
            raise ValueError(f"qualification output folder may not be inside protected input tree {root}")
    return target


def _eligible_rows(context: dict) -> list[dict]:
    return [
        row for row in context["inventory"]["images"]
        if row["file_available"]
        and row["mask_present"]
        and not _is_unknown(row["encounter_id"])
        and row["individual_id"] in context["recorded_identity_ids"]
        and row["image_id"] not in context["closed_image_ids"]
    ]


def _pick_same(rows: list[dict], identity: str, used_groups: set, rng: random.Random):
    candidates = sorted(
        (row for row in rows if row["individual_id"] == identity),
        key=lambda row: row["image_id"],
    )
    rng.shuffle(candidates)
    for left, right in itertools.combinations(candidates, 2):
        left_group = (left["source"], left["encounter_id"])
        right_group = (right["source"], right["encounter_id"])
        if left_group != right_group and left_group not in used_groups and right_group not in used_groups:
            return left, right
    return None


def _select_cases(
    rows: list[dict],
    *,
    protocol: str = FAMILIARIZATION_PROTOCOL,
) -> tuple[list[dict], list[dict]]:
    producer = protocol in PRODUCER_PROTOCOLS
    measurability = protocol == MEASURABILITY_PROTOCOL or producer
    seed = PRODUCER_PROTOCOLS[protocol][0] if producer else MEASURABILITY_SEED if measurability else SEED
    rng = random.Random(seed)
    selected_cases, gaps = [], []
    used_identities, used_images, used_groups = set(), set(), set()
    for source in sorted(SOURCES):
        source_rows = [row for row in rows if row["source"] == source]
        repetitions = range(1, 5) if producer else (1, 2) if measurability else (1,)
        for repetition in repetitions:
            same_identities = sorted({row["individual_id"] for row in source_rows} - used_identities)
            rng.shuffle(same_identities)
            same = None
            for identity in same_identities:
                pair = _pick_same(source_rows, identity, used_groups, rng)
                if pair is not None:
                    same = (identity, pair)
                    break
            if same is None:
                if not measurability:
                    raise ValueError(f"cannot populate {source} SAME qualification case from eligible unused identities")
                available = [
                    row for row in source_rows
                    if row["individual_id"] not in used_identities
                    and row["image_id"] not in used_images
                    and (row["source"], row["encounter_id"]) not in used_groups
                ]
                gaps.append({
                    "source": source, "label": "SAME", "repetition": repetition,
                    "status": "CAPACITY_GAP",
                    "available_identity_count": len({row["individual_id"] for row in available}),
                    "available_image_count": len(available),
                    "available_acquisition_count": len({(row["source"], row["encounter_id"]) for row in available}),
                })
            else:
                identity, pair = same
                pair = list(pair)
                rng.shuffle(pair)
                selected_cases.append({
                    "source": source, "label": "SAME", "identities": [identity, identity], "images": pair,
                    **({"repetition": repetition} if producer else {}),
                })
                used_identities.add(identity)
                used_images.update(row["image_id"] for row in pair)
                used_groups.update((row["source"], row["encounter_id"]) for row in pair)

            different_identities = sorted({row["individual_id"] for row in source_rows} - used_identities)
            rng.shuffle(different_identities)
            image_orders = {}
            for identity in different_identities:
                candidates = sorted(
                    (row for row in source_rows if row["individual_id"] == identity),
                    key=lambda row: row["image_id"],
                )
                rng.shuffle(candidates)
                image_orders[identity] = candidates
            different = None
            for left_identity, right_identity in itertools.combinations(different_identities, 2):
                for left in image_orders[left_identity]:
                    left_group = (left["source"], left["encounter_id"])
                    if left_group in used_groups:
                        continue
                    for right in image_orders[right_identity]:
                        right_group = (right["source"], right["encounter_id"])
                        if right_group != left_group and right_group not in used_groups:
                            different = (left_identity, right_identity, left, right)
                            break
                    if different is not None:
                        break
                if different is not None:
                    break
            if different is None:
                if not measurability:
                    raise ValueError(f"cannot populate {source} DIFFERENT qualification case from eligible unused identities")
                available = [
                    row for row in source_rows
                    if row["individual_id"] not in used_identities
                    and row["image_id"] not in used_images
                    and (row["source"], row["encounter_id"]) not in used_groups
                ]
                gaps.append({
                    "source": source, "label": "DIFFERENT", "repetition": repetition,
                    "status": "CAPACITY_GAP",
                    "available_identity_count": len({row["individual_id"] for row in available}),
                    "available_image_count": len(available),
                    "available_acquisition_count": len({(row["source"], row["encounter_id"]) for row in available}),
                })
            else:
                left_identity, right_identity, left, right = different
                pair = [(left_identity, left), (right_identity, right)]
                rng.shuffle(pair)
                selected_cases.append({
                    "source": source, "label": "DIFFERENT",
                    "identities": [identity for identity, _ in pair],
                    **({"repetition": repetition} if producer else {}),
                    "images": [row for _, row in pair],
                })
                pair = [row for _, row in pair]
                used_identities.update((left_identity, right_identity))
                used_images.update(row["image_id"] for row in pair)
                used_groups.update((row["source"], row["encounter_id"]) for row in pair)

    if not measurability and (len(selected_cases) != 6 or len(used_images) != 12 or len(used_identities) != 9):
        raise AssertionError("qualification selection violated its fixed six-case design")
    for case in selected_cases:
        case["case_id"] = secrets.token_hex(16)
    return selected_cases, gaps


def _crop_image(image_path: Path, mask_text: str) -> tuple[dict, np.ndarray]:
    try:
        source_hash = sha256_file(image_path)
    except OSError as error:
        raise _CropFailure("source_read", str(error)) from error
    mask_hash = hashlib.sha256(mask_text.encode("utf-8")).hexdigest()
    failure = None
    try:
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image.load()
        except (OSError, ValueError) as error:
            raise _CropFailure("source_decode", str(error), source_hash) from error
        try:
            support = decode_mask(mask_text)
        except ValueError as error:
            raise _CropFailure("mask_decode", str(error), source_hash) from error
        if support.shape != (image.height, image.width):
            raise _CropFailure(
                "mask_validation",
                f"mask canvas {support.shape[::-1]} does not match image canvas {(image.width, image.height)}",
                source_hash,
            )
        if not np.any(support):
            raise _CropFailure("mask_validation", "mask support is empty", source_hash)
        bbox, crop = native_mask_rectangle_rgb(image, support)
        crop_rgb = np.array(crop, dtype=np.uint8, copy=True)
    except _CropFailure as error:
        failure = error
    except (IndexError, ValueError) as error:
        failure = _CropFailure("native_crop", str(error), source_hash)
    try:
        source_hash_after = sha256_file(image_path)
    except OSError as error:
        raise _CropFailure("source_integrity", str(error), source_hash) from error
    if source_hash != source_hash_after:
        raise _CropFailure("source_integrity", "source image changed while it was being decoded", source_hash)
    if failure is not None:
        raise failure
    binding = {
        "source_image_sha256": source_hash,
        "source_mask_rle_sha256": mask_hash,
        "native_size": [image.width, image.height],
        "bbox_xyxy_exclusive": bbox,
        "crop_rgb_sha256": hashlib.sha256(crop_rgb.tobytes()).hexdigest(),
    }
    return binding, crop_rgb


def _clean_png_bytes(crop_rgb: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(np.array(crop_rgb, dtype=np.uint8, copy=True), mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _check_duplicate_pixels(cases: list[dict]) -> None:
    by_source, by_crop = {}, {}
    for case in cases:
        for role, image in case["images"].items():
            image_id_value = image["image_id"]
            source_hash = case["source_hashes"].get(role)
            crop_hash = case["decoded"].get(role, {}).get("crop_rgb_sha256")
            if source_hash is not None:
                previous = by_source.setdefault(source_hash, image_id_value)
                if previous != image_id_value:
                    raise ValueError(f"selected source images are exact duplicates: {previous!r} and {image_id_value!r}")
            if crop_hash is not None:
                x0, y0, x1, y1 = case["decoded"][role]["bbox_xyxy_exclusive"]
                previous = by_crop.setdefault((x1 - x0, y1 - y0, crop_hash), image_id_value)
                if previous != image_id_value:
                    raise ValueError(f"selected native RGB crops are exact duplicates: {previous!r} and {image_id_value!r}")


def _acquisition_composition(cases: list[dict], inventory: dict) -> list[dict]:
    selected = defaultdict(lambda: {"selected_image_ids": [], "selected_case_ids": set()})
    for case in cases:
        for row in case["images"].values():
            group = selected[(row["source"], row["encounter_id"])]
            group["selected_image_ids"].append(row["image_id"])
            group["selected_case_ids"].add(case["case_id"])
    recorded = defaultdict(set)
    for row in inventory["images"]:
        if not _is_unknown(row["encounter_id"]):
            recorded[(row["source"], row["encounter_id"])].add(row["individual_id"])
    return [
        {
            "source": source,
            "encounter_id": encounter,
            "selected_image_ids": sorted(value["selected_image_ids"]),
            "selected_case_ids": sorted(value["selected_case_ids"]),
            "recorded_identity_ids": sorted(recorded[(source, encounter)]),
            "interpretation": "recorded metadata composition only; no independence claim",
        }
        for (source, encounter), value in sorted(selected.items())
    ]


def _packet_for_assessor(
    assessor_id: str,
    cases: list[dict],
    time_limit_minutes: int = 30,
) -> tuple[dict, dict, dict]:
    from pferi.data.review_page import render_review_page

    randomizer = random.SystemRandom()
    delivered = [case for case in cases if case["technical_failure"] is None]
    randomizer.shuffle(delivered)
    packet_cases, image_order, assets = [], {}, {}
    for case in delivered:
        display_roles = ["a", "b"]
        randomizer.shuffle(display_roles)
        public_images = {}
        image_order[case["case_id"]] = {}
        for display_role, canonical_role in zip(("a", "b"), display_roles):
            crop_rgb = case["decoded"][canonical_role]["pixels"]
            asset_name = f"{secrets.token_hex(16)}.png"
            public_images[display_role] = {
                "asset": f"images/{asset_name}",
                "width": int(crop_rgb.shape[1]),
                "height": int(crop_rgb.shape[0]),
            }
            image_order[case["case_id"]][display_role] = canonical_role
            assets[asset_name] = {
                "bytes": _clean_png_bytes(crop_rgb),
                "case_id": case["case_id"],
                "canonical_role": canonical_role,
            }
        packet_cases.append({"case_id": case["case_id"], "images": public_images})
    packet = {
        "schema_version": "pferi.review_packet.1",
        "packet_id": secrets.token_hex(16),
        "assessor_id": assessor_id,
        "rubric_version": RUBRIC_VERSION,
        "input_condition": INPUT_CONDITION,
        "time_limit_minutes": time_limit_minutes,
        "cases": packet_cases,
    }
    html = render_review_page(packet)
    return packet, image_order, {"assets": assets, "html": html}


def prepare_qualification(
    config_path: Path,
    output_folder: Path,
    *,
    closed_input_path: Path | None = None,
    protocol: str = FAMILIARIZATION_PROTOCOL,
) -> dict:
    """Prepare blinded development materials under a named review protocol."""
    if not isinstance(protocol, str) or protocol not in {FAMILIARIZATION_PROTOCOL, MEASURABILITY_PROTOCOL}:
        raise ValueError(f"unsupported review protocol {protocol!r}")
    context = _load_context(Path(config_path), closed_input_path)
    target = _check_output_path(Path(output_folder), context)
    selection_gaps = []
    if protocol == MEASURABILITY_PROTOCOL:
        eligible = [
            row for row in _eligible_rows(context)
            if row["image_id"] not in context["recorded_image_ids"]
        ]
        selected, selection_gaps = _select_cases(eligible, protocol=protocol)
        if not selected:
            raise ValueError("measurability selection produced zero feasible cases; no output was written")
        seed, method_version, time_limit_minutes, planned_cases = (
            MEASURABILITY_SEED, MEASURABILITY_METHOD_VERSION, 45, 12,
        )
    else:
        selected, _ = _select_cases(_eligible_rows(context))
        seed, method_version, time_limit_minutes, planned_cases = SEED, METHOD_VERSION, 30, 6
    for case in selected:
        case["images"] = {role: row for role, row in zip(("a", "b"), case["images"])}
        case["decoded"] = {}
        case["source_hashes"] = {}
        failures = []
        for role, row in case["images"].items():
            provider = context["provider_rows"][row["image_id"]]
            try:
                binding, pixels = _crop_image(
                    context["image_root"] / row["source_path"], provider["mask"]
                )
                case["source_hashes"][role] = binding["source_image_sha256"]
                case["decoded"][role] = {**binding, "pixels": pixels}
            except _CropFailure as error:
                if error.source_image_sha256 is not None:
                    case["source_hashes"][role] = error.source_image_sha256
                failures.append((role, error.stage, str(error)))
        if failures:
            stages = {failure[1] for failure in failures}
            case["technical_failure"] = {
                "stage": next(iter(stages)) if len(stages) == 1 else "source_crop",
                "reason": "; ".join(f"canonical {role}: {reason}" for role, _, reason in failures),
            }
        else:
            case["technical_failure"] = None
    _check_duplicate_pixels(selected)

    roles = sorted({identity for case in selected for identity in case["identities"]})
    learning_bundle = {
        "schema_version": LEARNING_SCHEMA,
        "rubric_version": RUBRIC_VERSION,
        "input_condition": INPUT_CONDITION,
        "roles": [{"individual_id": identity, "role": "DEVELOPMENT"} for identity in roles],
        "cases": [
            {
                "case_id": case["case_id"],
                "purpose": "QUALIFICATION",
                "images": {
                    role: {"image_id": row["image_id"], "source_path": row["source_path"]}
                    for role, row in case["images"].items()
                },
                "identity_reference": {
                    "status": "PROVIDER_LABEL",
                    "label": case["label"],
                    "reason": "Official provider identity reference; separate from evidence judgments.",
                },
                "judgments": [],
                "resolution": None,
                "technical_failure": case["technical_failure"],
            }
            for case in selected
        ],
    }

    packets, rendered, packet_bytes, page_bytes, asset_records = {}, {}, {}, {}, []
    for assessor_id in ("assessor_a", "assessor_b"):
        packet, image_order, render = _packet_for_assessor(assessor_id, selected, time_limit_minutes)
        packet_path = f"{assessor_id}/packet.json"
        page_path = f"{assessor_id}/index.html"
        packets[assessor_id] = {
            "path": packet_path,
            "sha256": None,
            "page_sha256": hashlib.sha256(render["html"].encode("utf-8")).hexdigest(),
            "packet_id": packet["packet_id"],
            "image_order": image_order,
        }
        packet_bytes[assessor_id] = packet
        page_bytes[assessor_id] = render["html"]
        rendered[assessor_id] = render["assets"]
        for asset_name, item in render["assets"].items():
            asset_records.append({
                "path": f"{assessor_id}/images/{asset_name}",
                "sha256": hashlib.sha256(item["bytes"]).hexdigest(),
                "case_id": item["case_id"],
                "canonical_role": item["canonical_role"],
            })

    git_commit = subprocess.run(
        ["git", "-C", str(context["repository_root"]), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    source_bindings = {
        case["case_id"]: {
            role: {key: value for key, value in decoded.items() if key != "pixels"}
            for role, decoded in case["decoded"].items()
        }
        for case in selected
    }
    inputs = dict(context["inputs"])
    protocol_bytes = None
    implementation_files = None
    if protocol == MEASURABILITY_PROTOCOL:
        protocol_bytes = (context["repository_root"] / "prd/pferi.md").read_bytes()
        inputs["protocol"] = {
            "path": str((target / "private/protocol.txt").resolve()),
            "sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        }
        implementation_files = [
            {"path": relative, "sha256": sha256_file(context["repository_root"] / relative)}
            for relative in IMPLEMENTATION_FILES
        ]
    planned_by_cell = {
        source: {label: 2 for label in ("SAME", "DIFFERENT")}
        for source in sorted(SOURCES)
    }
    selected_by_cell = {
        source: {
            label: sum(case["source"] == source and case["label"] == label for case in selected)
            for label in ("SAME", "DIFFERENT")
        }
        for source in sorted(SOURCES)
    }
    receipt = {
        "schema_version": PREPARATION_SCHEMA,
        "method_version": method_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "python_version": platform.python_version(),
        "seed": seed,
        "input_condition": INPUT_CONDITION,
        "rubric_version": RUBRIC_VERSION,
        "formal_evaluation": False,
        "time_limit_minutes": time_limit_minutes,
        "planned_cases": planned_cases,
        "inputs": inputs,
        "learning_bundle": {"path": "private/learning.json", "sha256": None},
        "source_bindings": source_bindings,
        "packets": packets,
        "assets": sorted(asset_records, key=lambda item: item["path"]),
        "acquisition_group_composition": _acquisition_composition(selected, context["inventory"]),
    }
    if protocol == MEASURABILITY_PROTOCOL:
        receipt.update({
            "protocol": protocol,
            "selected_cases": len(selected),
            "planned_cases_by_cell": planned_by_cell,
            "selected_cases_by_cell": selected_by_cell,
            "selection_gaps": selection_gaps,
            "implementation_files": implementation_files,
        })
    receipt["status"] = (
        "DELIVERY_FAILURES" if any(case["technical_failure"] for case in selected)
        else "PREPARED_WITH_CAPACITY_GAPS" if selection_gaps
        else "PREPARED"
    )

    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=parent))
    try:
        private_dir = staging / "private"
        private_dir.mkdir(parents=True)
        (private_dir / "exposure.json").write_bytes(context["exposure_snapshot_bytes"])
        if protocol_bytes is not None:
            (private_dir / "protocol.txt").write_bytes(protocol_bytes)
        receipt["inputs"]["exposure"] = {
            "path": str((target / "private/exposure.json").resolve()),
            "sha256": sha256_file(private_dir / "exposure.json"),
        }
        _atomic_write_json(learning_bundle, private_dir / "learning.json")
        receipt["learning_bundle"]["sha256"] = sha256_file(private_dir / "learning.json")
        for assessor_id in ("assessor_a", "assessor_b"):
            assessor_dir = staging / assessor_id
            image_dir = assessor_dir / "images"
            image_dir.mkdir(parents=True)
            _atomic_write_json(packet_bytes[assessor_id], assessor_dir / "packet.json")
            packets[assessor_id]["sha256"] = sha256_file(assessor_dir / "packet.json")
            (assessor_dir / "index.html").write_text(page_bytes[assessor_id], encoding="utf-8", newline="")
            for asset_name, item in rendered[assessor_id].items():
                (image_dir / asset_name).write_bytes(item["bytes"])
            archive_path = staging / f"{assessor_id}.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for file_path in sorted(path for path in assessor_dir.rglob("*") if path.is_file()):
                    relative = file_path.relative_to(assessor_dir).as_posix()
                    info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, file_path.read_bytes())
            packets[assessor_id]["archive_path"] = f"{assessor_id}.zip"
            packets[assessor_id]["archive_sha256"] = sha256_file(archive_path)
        _atomic_write_json(receipt, private_dir / "preparation.json")
        if target.exists():
            raise FileExistsError(f"qualification output folder appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


def register_qualification_exposure(preparation_folder: Path) -> dict:
    """Record a prepared qualification bundle's selected images in the active ledger."""
    preparation_root = Path(preparation_folder).resolve()
    receipt_path = preparation_root / "private/preparation.json"
    receipt = _read_json(receipt_path)
    if receipt.get("schema_version") != PREPARATION_SCHEMA:
        raise ValueError(f"preparation receipt must use schema {PREPARATION_SCHEMA!r}")
    if receipt.get("protocol") == MEASURABILITY_PROTOCOL:
        protocol_binding = receipt.get("inputs", {}).get("protocol")
        if not isinstance(protocol_binding, dict) or set(protocol_binding) != {"path", "sha256"}:
            raise ValueError("measurability preparation receipt is missing its protocol snapshot binding")
        if not isinstance(protocol_binding["path"], str) or not Path(protocol_binding["path"]).is_absolute():
            raise ValueError("measurability protocol snapshot path must be absolute")
        protocol_snapshot = Path(protocol_binding["path"]).resolve()
        if protocol_snapshot != (preparation_root / "private/protocol.txt").resolve():
            raise ValueError("measurability protocol snapshot path is unsupported")
        if sha256_file(protocol_snapshot) != protocol_binding["sha256"]:
            raise ValueError("measurability protocol snapshot changed")
    resource_binding = receipt.get("inputs", {}).get("resources_config")
    if not isinstance(resource_binding, dict) or set(resource_binding) != {"path", "sha256"}:
        raise ValueError("preparation receipt is missing its resources_config binding")
    if not isinstance(resource_binding["path"], str) or not Path(resource_binding["path"]).is_absolute():
        raise ValueError("preparation resources_config path must be absolute")
    config_path = Path(resource_binding["path"])
    if sha256_file(config_path) != resource_binding["sha256"]:
        raise ValueError("preparation resource configuration changed")

    closed_binding = receipt.get("inputs", {}).get("closed_input")
    if not isinstance(closed_binding, dict) or set(closed_binding) != {"path", "sha256"}:
        raise ValueError("preparation receipt is missing its closed_input binding")
    if not isinstance(closed_binding["path"], str) or not Path(closed_binding["path"]).is_absolute():
        raise ValueError("preparation closed_input path must be absolute")
    closed_path = Path(closed_binding["path"])
    if sha256_file(closed_path) != closed_binding["sha256"]:
        raise ValueError("preparation closed input changed")

    learning_binding = receipt.get("learning_bundle")
    if not isinstance(learning_binding, dict) or set(learning_binding) != {"path", "sha256"}:
        raise ValueError("preparation receipt is missing its learning bundle binding")
    learning_relative = source_path(learning_binding["path"])
    learning_path = (preparation_root / learning_relative).resolve()
    if learning_path != (preparation_root / "private/learning.json").resolve():
        raise ValueError("preparation learning bundle path is unsupported")
    if sha256_file(learning_path) != learning_binding["sha256"]:
        raise ValueError("qualification learning bundle changed after preparation")

    exposure_binding = receipt.get("inputs", {}).get("exposure")
    if not isinstance(exposure_binding, dict) or set(exposure_binding) != {"path", "sha256"}:
        raise ValueError("preparation receipt is missing its exposure snapshot binding")
    exposure_snapshot = Path(exposure_binding["path"]).resolve()
    if exposure_snapshot != (preparation_root / "private/exposure.json").resolve():
        raise ValueError("preparation exposure snapshot path is unsupported")
    if sha256_file(exposure_snapshot) != exposure_binding["sha256"]:
        raise ValueError("preparation exposure snapshot changed or escaped its folder")

    metadata_binding = receipt.get("inputs", {}).get("metadata_csv")
    if not isinstance(metadata_binding, dict) or set(metadata_binding) != {"path", "sha256"}:
        raise ValueError("preparation receipt is missing its metadata_csv binding")
    if not isinstance(metadata_binding["path"], str) or not Path(metadata_binding["path"]).is_absolute():
        raise ValueError("preparation metadata_csv path must be absolute")
    if sha256_file(Path(metadata_binding["path"])) != metadata_binding["sha256"]:
        raise ValueError("preparation provider metadata changed")

    context = _load_context(config_path, include_closed=False)
    inventory = context["inventory"]
    bundle = load_learning_bundle(learning_path, inventory)
    if any(
        case["purpose"] != "QUALIFICATION" or case["judgments"] or case["resolution"] is not None
        for case in bundle["cases"]
    ):
        raise ValueError("exposure registration requires the original empty qualification judgments")
    provider_by_image = {row["image_id"]: row for row in inventory["images"]}
    selected_image_ids = {
        image["image_id"]
        for case in bundle["cases"]
        for image in case["images"].values()
    }
    selected_identity_ids = {provider_by_image[image_id]["individual_id"] for image_id in selected_image_ids}

    exposure_path = context["exposure_path"]
    exposure_bytes = exposure_path.read_bytes()
    record = _parse_json(exposure_bytes, exposure_path)
    image_ids, individual_ids = _exposure_ids(exposure_path, exposure_bytes)
    record["image_ids"] = list(record["image_ids"]) + sorted(selected_image_ids - image_ids)
    record["individual_ids"] = list(record["individual_ids"]) + sorted(selected_identity_ids - individual_ids)
    if "counts" in record:
        if not isinstance(record["counts"], dict):
            raise ValueError("exposure counts must be an object when present")
        record["counts"]["recorded_images"] = len(record["image_ids"])
        record["counts"]["recorded_identities"] = len(record["individual_ids"])
    sources = record.get("sources", [])
    if not isinstance(sources, list) or any(not isinstance(value, str) or not value.strip() for value in sources):
        raise ValueError("exposure sources must be a list of nonblank paths")
    repository_root = context["repository_root"]
    try:
        bundle_source = learning_path.relative_to(repository_root).as_posix()
    except ValueError:
        bundle_source = str(learning_path)
    if bundle_source not in sources:
        record["sources"] = [*sources, bundle_source]
    _atomic_write_json(record, exposure_path)
    return record


def _recovery_source(source_folder: Path) -> dict:
    """Verify the closed measurability collection through its original exports."""
    from pferi.data.review_answers import _read_json, summarize_review_answers
    from pferi.data.review_page import _public_packet

    root = Path(source_folder).resolve()
    collection_root = root / "private/collected"
    if not (collection_root / "collection.json").is_file():
        raise FileNotFoundError(f"measurability collection is missing: {collection_root}")
    summary = summarize_review_answers(collection_root)
    collection, collection_hash = _read_json(collection_root / "collection.json")
    preparation_path = Path(collection["preparation_path"]).resolve()
    if preparation_path != (root / "private/preparation.json").resolve():
        raise ValueError("source collection must belong to the supplied measurability folder")
    preparation, preparation_hash = _read_json(preparation_path)
    if preparation.get("protocol") != MEASURABILITY_PROTOCOL:
        raise ValueError("reference recovery requires a collected measurability preparation")
    if preparation.get("method_version") != MEASURABILITY_METHOD_VERSION:
        raise ValueError("source preparation is not the recorded measurability method")
    if set(preparation.get("packets", {})) != {"assessor_a", "assessor_b"}:
        raise ValueError("source measurability preparation must contain both assessor packets")
    answers = collection.get("answers")
    answer_by_assessor = {
        answer.get("assessor_id"): answer for answer in answers if isinstance(answer, dict)
    } if isinstance(answers, list) else {}
    if set(answer_by_assessor) != {"assessor_a", "assessor_b"} or len(answer_by_assessor) != len(answers):
        raise ValueError("source collection must bind one original export from each assessor")

    bundle_binding = collection["learning_bundle"]
    bundle_path = collection_root / source_path(bundle_binding["path"])
    bundle, bundle_hash = _read_json(bundle_path)
    if bundle_hash != bundle_binding["sha256"]:
        raise ValueError("source collection learning bundle binding changed")
    if any(case["purpose"] != "QUALIFICATION" for case in bundle["cases"]):
        raise ValueError("reference recovery is limited to old development qualification cases")

    packets = {}
    for assessor, binding in preparation["packets"].items():
        packet_path = root / source_path(binding["path"])
        packet, packet_hash = _read_json(packet_path)
        packet = _public_packet(packet)
        if packet_hash != binding["sha256"] or packet["assessor_id"] != assessor:
            raise ValueError("source packet binding changed")
        packets[assessor] = {
            "packet": packet, "binding": binding, "path": packet_path,
            "cases": {case["case_id"]: case for case in packet["cases"]},
        }
    source_protocol = preparation["inputs"]["protocol"]
    source_bindings = {
        "folder": str(root),
        "collection": {"path": str((collection_root / "collection.json").resolve()), "sha256": collection_hash},
        "preparation": {"path": str(preparation_path), "sha256": preparation_hash},
        "learning_bundle": {"path": str(bundle_path.resolve()), "sha256": bundle_hash},
        "protocol_snapshot": {
            "path": str(Path(source_protocol["path"]).resolve()), "sha256": source_protocol["sha256"],
        },
        "original_exports": {
            assessor: {"path": answer["path"], "sha256": answer["sha256"]}
            for assessor, answer in sorted(answer_by_assessor.items())
        },
    }
    return {
        "root": root, "collection_root": collection_root, "collection": collection,
        "collection_hash": collection_hash, "preparation": preparation,
        "preparation_hash": preparation_hash, "bundle": bundle, "bundle_hash": bundle_hash,
        "summary": summary, "packets": packets, "source_bindings": source_bindings,
    }


def _recovery_eligible(case: dict) -> bool:
    if case["provider_reference_class"] not in {"SAME", "DIFFERENT"} or case["technical_failure"] is not None:
        return False
    assessors = case["assessors"]
    if set(assessors) != {"assessor_a", "assessor_b"}:
        return False
    for judgment in assessors.values():
        if judgment["status"] != "COMPLETE" or judgment["prior_exposure"] != "NO":
            return False
        components = judgment["components"]
        if (any(components[side]["visibility"] != "YES" for side in ("a", "b"))
                or components["same_side"] != "YES" or components["common_extent"] != "YES"):
            return False
    return True


def _select_recovery_cases(source: dict) -> list[dict]:
    cases = source["summary"]["cases"]
    eligible = [case for case in cases if _recovery_eligible(case)]
    selected = []
    for reference_class in ("SAME", "DIFFERENT"):
        matches = sorted(
            (case for case in eligible if case["provider_reference_class"] == reference_class),
            key=lambda case: case["case_id"],
        )
        if not matches:
            raise ValueError(f"source collection has no eligible {reference_class} development case")
        selected.append(matches[0])
    return sorted(selected, key=lambda case: case["case_id"])


def _recovery_historical(case: dict, assessor: str, image_order: dict) -> dict:
    judgment = case["assessors"][assessor]
    canonical = judgment["components"]
    return {
        "prior_exposure": judgment["prior_exposure"],
        "components": {
            **{display: canonical[canonical_role] for display, canonical_role in image_order.items()},
            "same_side": canonical["same_side"], "common_extent": canonical["common_extent"],
        },
        "reason": judgment["reason"],
    }


def _recovery_output_path(output_folder: Path, source_root: Path) -> Path:
    requested = Path(output_folder).absolute()
    if requested.is_symlink():
        raise FileExistsError(f"recovery output folder is a symbolic link: {requested}")
    target = requested.resolve()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"recovery output folder already exists: {target}")
    if target == source_root or source_root in target.parents:
        raise ValueError("recovery output folder must be outside the closed source folder")
    return target


def _write_recovery_archive(assessor_dir: Path, archive_path: Path) -> None:
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(path for path in assessor_dir.rglob("*") if path.is_file()):
            relative = file_path.relative_to(assessor_dir).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, file_path.read_bytes())


def prepare_reference_recovery(source_folder: Path, output_folder: Path) -> dict:
    """Prepare two private recovery packets from verified historical judgments."""
    source = _recovery_source(Path(source_folder))
    target = _recovery_output_path(Path(output_folder), source["root"])
    selected = _select_recovery_cases(source)
    source_case_ids = {case["case_id"] for case in selected}
    bundle_cases = {case["case_id"]: case for case in source["bundle"]["cases"]}
    if not source_case_ids.issubset(bundle_cases):
        raise ValueError("selected recovery case is absent from the source learning bundle")

    project_root = Path(__file__).resolve().parents[3]
    protocol_bytes = (project_root / "prd/pferi.md").read_bytes()
    git_commit = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    implementation_files = [
        {"path": relative, "sha256": sha256_file(project_root / relative)}
        for relative in REFERENCE_RECOVERY_IMPLEMENTATION_FILES
    ]
    recovery_case_ids = {case["case_id"]: secrets.token_hex(16) for case in selected}
    packets, case_links, asset_records = {}, [], []

    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=parent))
    try:
        private_dir = staging / "private"
        private_dir.mkdir(parents=True)
        protocol_path = private_dir / "protocol.txt"
        protocol_path.write_bytes(protocol_bytes)

        for case in selected:
            source_case_id = case["case_id"]
            private_case = {
                "source_case_id": source_case_id,
                "case_id": recovery_case_ids[source_case_id],
                "source": case["source"],
                "provider_reference_class": case["provider_reference_class"],
                "judgment_links": {}, "image_order": {}, "assets": {},
            }
            for assessor in ("assessor_a", "assessor_b"):
                source_packet = source["packets"][assessor]
                packet_case = source_packet["cases"].get(source_case_id)
                if packet_case is None:
                    raise ValueError(f"selected source case is absent from {assessor}'s packet")
                image_order = source_packet["binding"]["image_order"][source_case_id]
                private_case["image_order"][assessor] = image_order
                answer_source = source["source_bindings"]["original_exports"][assessor]
                private_case["judgment_links"][assessor] = {
                    "judgment_id": f"{assessor}:{source_case_id}",
                    "answer_path": answer_source["path"], "answer_sha256": answer_source["sha256"],
                    "displayed_case_number": case["assessors"][assessor]["displayed_case_number"],
                }
                private_case["assets"][assessor] = {}
                for side in ("a", "b"):
                    image = packet_case["images"][side]
                    relative_asset = source_path(image["asset"])
                    source_asset = (source_packet["path"].parent / relative_asset).resolve()
                    if not source_asset.is_relative_to(source["root"]):
                        raise ValueError("source recovery asset escaped the source folder")
                    asset_bytes = source_asset.read_bytes()
                    asset_hash = hashlib.sha256(asset_bytes).hexdigest()
                    private_case["assets"][assessor][side] = {
                        "source_path": str(source_asset), "sha256": asset_hash,
                        "display_side": side, "asset": image["asset"],
                    }
                    asset_records.append({
                        "path": f"{assessor}/{relative_asset}", "sha256": asset_hash,
                        "source_path": str(source_asset), "source_sha256": asset_hash,
                        "case_id": recovery_case_ids[source_case_id], "display_side": side,
                    })
            case_links.append(private_case)

        for assessor in ("assessor_a", "assessor_b"):
            assessor_dir = staging / assessor
            image_dir = assessor_dir / "images"
            image_dir.mkdir(parents=True)
            packet_cases = []
            source_packet = source["packets"][assessor]
            for case in selected:
                source_case_id = case["case_id"]
                source_case = source_packet["cases"][source_case_id]
                image_order = source_packet["binding"]["image_order"][source_case_id]
                packet_cases.append({
                    "case_id": recovery_case_ids[source_case_id],
                    "images": source_case["images"],
                    "historical": _recovery_historical(case, assessor, image_order),
                })
                private_case = next(item for item in case_links if item["source_case_id"] == source_case_id)
                for side in ("a", "b"):
                    binding = private_case["assets"][assessor][side]
                    asset_target = image_dir / source_path(binding["asset"]).split("/", 1)[1]
                    asset_target.write_bytes(Path(binding["source_path"]).read_bytes())
            packet = {
                "schema_version": "pferi.reference_recovery_packet.1",
                "packet_id": secrets.token_hex(16), "assessor_id": assessor,
                "rubric_version": RUBRIC_VERSION, "input_condition": INPUT_CONDITION,
                "time_limit_seconds": 600, "cases": packet_cases,
            }
            from pferi.data.review_page import render_reference_recovery_page

            page = render_reference_recovery_page(packet)
            packet_path = assessor_dir / "packet.json"
            page_path = assessor_dir / "index.html"
            _atomic_write_json(packet, packet_path)
            page_path.write_text(page, encoding="utf-8", newline="")
            archive_path = staging / f"{assessor}.zip"
            _write_recovery_archive(assessor_dir, archive_path)
            packets[assessor] = {
                "path": f"{assessor}/packet.json", "sha256": sha256_file(packet_path),
                "page_sha256": sha256_file(page_path), "packet_id": packet["packet_id"],
                "archive_path": f"{assessor}.zip", "archive_sha256": sha256_file(archive_path),
                "case_mapping": {public_id: source_id for source_id, public_id in recovery_case_ids.items()},
            }

        receipt = {
            "schema_version": REFERENCE_RECOVERY_SCHEMA,
            "method_version": REFERENCE_RECOVERY_METHOD_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit,
            "formal_evaluation": False, "purpose": "EXPOSED_DEVELOPMENT_REFERENCE_RECOVERY",
            "new_sampling": False, "case_limit": 2, "assessor_time_limit_seconds": 600,
            "time_basis": "SYSTEM_WALL_CLOCK",
            "joint_time_limit_seconds": 300,
            "inputs": {"protocol": {
                "path": str((target / "private/protocol.txt").resolve()),
                "sha256": hashlib.sha256(protocol_bytes).hexdigest(),
            }},
            "source_bindings": source["source_bindings"],
            "selected_cases": case_links,
            "implementation_files": implementation_files,
            "assets": sorted(asset_records, key=lambda item: item["path"]),
            "packets": packets,
        }
        _atomic_write_json(receipt, private_dir / "preparation.json")
        if target.exists():
            raise FileExistsError(f"recovery output folder appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


def _verified_reference_recovery(recovery_folder: Path) -> dict:
    from pferi.data.review_answers import _read_json
    from pferi.data.review_page import _reference_recovery_packet

    root = Path(recovery_folder).resolve()
    receipt_path = root / "private/preparation.json"
    receipt, receipt_hash = _read_json(receipt_path)
    if receipt.get("schema_version") != REFERENCE_RECOVERY_SCHEMA:
        raise ValueError(f"recovery preparation receipt must use schema {REFERENCE_RECOVERY_SCHEMA!r}")
    if receipt.get("method_version") != REFERENCE_RECOVERY_METHOD_VERSION:
        raise ValueError("unsupported reference recovery method version")
    if receipt.get("formal_evaluation") is not False or receipt.get("new_sampling") is not False:
        raise ValueError("reference recovery must remain non-evaluation and use existing cases only")
    if receipt.get("purpose") != "EXPOSED_DEVELOPMENT_REFERENCE_RECOVERY":
        raise ValueError("unsupported reference recovery purpose")
    if (receipt.get("case_limit"), receipt.get("assessor_time_limit_seconds"),
            receipt.get("joint_time_limit_seconds")) != (2, 600, 300):
        raise ValueError("reference recovery limits do not match the authorized protocol")
    protocol = receipt["inputs"]["protocol"]
    protocol_path = Path(protocol["path"]).resolve()
    if protocol_path != (root / "private/protocol.txt").resolve() or sha256_file(protocol_path) != protocol["sha256"]:
        raise ValueError("reference recovery protocol snapshot binding changed")

    source = _recovery_source(Path(receipt["source_bindings"]["folder"]))
    if source["source_bindings"] != receipt["source_bindings"]:
        raise ValueError("reference recovery source binding changed")
    selected = _select_recovery_cases(source)
    private_cases = receipt["selected_cases"]
    if len(private_cases) != 2 or [case["source_case_id"] for case in private_cases] != [case["case_id"] for case in selected]:
        raise ValueError("reference recovery selection does not match the deterministic source selection")
    case_by_source = {case["case_id"]: case for case in selected}
    expected_public_ids = [case["case_id"] for case in private_cases]
    packets = {}
    for assessor, binding in receipt["packets"].items():
        if assessor not in {"assessor_a", "assessor_b"} or set(binding) != {
            "path", "sha256", "page_sha256", "packet_id", "archive_path", "archive_sha256", "case_mapping",
        }:
            raise ValueError("invalid recovery packet binding")
        packet_path = root / source_path(binding["path"])
        if sha256_file(packet_path) != binding["sha256"]:
            raise ValueError(f"recovery packet binding changed: {packet_path}")
        page_path = packet_path.with_name("index.html")
        if sha256_file(page_path) != binding["page_sha256"]:
            raise ValueError(f"recovery page binding changed: {page_path}")
        archive_path = root / source_path(binding["archive_path"])
        if sha256_file(archive_path) != binding["archive_sha256"]:
            raise ValueError(f"recovery archive binding changed: {archive_path}")
        packet, _ = _read_json(packet_path)
        packet = _reference_recovery_packet(packet)
        if packet["assessor_id"] != assessor or packet["packet_id"] != binding["packet_id"]:
            raise ValueError("recovery packet identity disagrees with preparation")
        if [case["case_id"] for case in packet["cases"]] != expected_public_ids:
            raise ValueError("recovery packets must share the same neutral case order")
        expected_mapping = {
            private["case_id"]: private["source_case_id"] for private in private_cases
        }
        if binding["case_mapping"] != expected_mapping:
            raise ValueError("private recovery case mapping changed")
        for public_case, private in zip(packet["cases"], private_cases):
            source_case = case_by_source[private["source_case_id"]]
            image_order = source["packets"][assessor]["binding"]["image_order"][private["source_case_id"]]
            if public_case["historical"] != _recovery_historical(source_case, assessor, image_order):
                raise ValueError("recovery packet no longer contains only the assigned assessor's historical labels")
            source_images = source["packets"][assessor]["cases"][private["source_case_id"]]["images"]
            if public_case["images"] != source_images:
                raise ValueError("recovery packet changed the original image display order")
        packets[assessor] = (packet, binding)
    if set(packets) != {"assessor_a", "assessor_b"}:
        raise ValueError("recovery preparation must contain both assessor packets")

    for asset in receipt["assets"]:
        recovery_asset = root / source_path(asset["path"])
        source_asset = Path(asset["source_path"])
        if (sha256_file(recovery_asset) != asset["sha256"] or asset["sha256"] != asset["source_sha256"]
                or sha256_file(source_asset) != asset["source_sha256"]):
            raise ValueError(f"recovery image asset binding changed: {recovery_asset}")
        if recovery_asset.read_bytes() != source_asset.read_bytes():
            raise ValueError(f"recovery image bytes differ from the original assessor asset: {recovery_asset}")
    return {"root": root, "receipt": receipt, "receipt_hash": receipt_hash, "source": source, "packets": packets}


def _reference_witness_exclusions(repository_root: Path) -> tuple[set[str], list[dict]]:
    paths = [
        Path("local_data/learning/qualification/private/learning.json"),
        Path("local_data/learning/measurability/private/learning.json"),
        Path("local_data/learning/producer_reference_check/private/learning.json"),
        Path("local_data/learning/detail_trial/private/preparation.json"),
    ]
    excluded, sources = set(), []
    for relative in paths:
        path = repository_root / relative
        record_bytes = path.read_bytes()
        record = _parse_json(record_bytes, path)
        image_ids = set()
        if relative.name == "learning.json":
            if record.get("schema_version") != LEARNING_SCHEMA or not isinstance(record.get("cases"), list):
                raise ValueError(f"{path}: invalid prepared learning bundle")
            for case_index, case in enumerate(record["cases"]):
                images = case.get("images") if isinstance(case, dict) else None
                if not isinstance(images, dict) or set(images) != {"a", "b"}:
                    raise ValueError(f"{path}: cases[{case_index}].images must contain a and b")
                for side in ("a", "b"):
                    image = images[side]
                    image_id_value = image.get("image_id") if isinstance(image, dict) else None
                    if not isinstance(image_id_value, str) or _is_unknown(image_id_value):
                        raise ValueError(f"{path}: cases[{case_index}].images[{side}].image_id is invalid")
                    image_ids.add(image_id_value)
        else:
            if (record.get("schema_version") != "pferi.detail_trial_preparation.1"
                    or not isinstance(record.get("selected_cases"), list)):
                raise ValueError(f"{path}: invalid detail-trial preparation")
            for case_index, case in enumerate(record["selected_cases"]):
                image_id_value = case.get("image_id") if isinstance(case, dict) else None
                if not isinstance(image_id_value, str) or _is_unknown(image_id_value):
                    raise ValueError(f"{path}: selected_cases[{case_index}].image_id is invalid")
                image_ids.add(image_id_value)
        excluded.update(image_ids)
        sources.append({
            "path": str(path.resolve()), "sha256": hashlib.sha256(record_bytes).hexdigest(),
            "image_ids": sorted(image_ids),
        })
    return excluded, sources


def nominate_reference_witnesses(
    config_path: Path, plan_folder: Path, output_directory: Path,
) -> dict:
    """Nominate bounded FIT pairs by original-frame mask-border geometry only."""
    from pferi import risk_preparation as risk
    from pferi.data import risk as risk_data

    repository_root = Path(__file__).resolve().parents[3]
    config_path = Path(config_path).resolve()
    config_sha256 = sha256_file(config_path)
    config = load_config(config_path)
    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("resource configuration must contain a paths mapping")
    metadata_path = _resource_path(repository_root, paths.get("metadata_csv"), "metadata_csv")
    image_root = _resource_path(repository_root, paths.get("image_root"), "image_root")
    exposure_path = _resource_path(repository_root, paths.get("exposure"), "exposure")
    model_cache = (
        _resource_path(repository_root, paths["model_cache"], "model_cache")
        if "model_cache" in paths else None
    )
    context = {
        "repository_root": repository_root, "config_path": config_path,
        "metadata_path": metadata_path, "image_root": image_root,
        "exposure_path": exposure_path, "model_cache": model_cache,
        "inputs": {
            "metadata_csv": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
            "exposure": {"path": str(exposure_path), "sha256": sha256_file(exposure_path)},
            "resources_config": {"path": str(config_path), "sha256": config_sha256},
        },
    }
    if sha256_file(config_path) != config_sha256:
        raise ValueError("resource configuration changed while loading its paths")
    risk_data._check_active_inputs_outside_history(context)
    target = _check_output_path(Path(output_directory), context)
    plan_root = Path(plan_folder).resolve(strict=True)
    plan_run = risk._load_run(plan_root, "prepare", completed=True)
    plan_path = plan_root / "plan.json"
    plan = _read_json(plan_path)
    if plan.get("schema_version") != risk_data.PLAN_SCHEMA:
        raise ValueError(f"risk plan must use schema {risk_data.PLAN_SCHEMA!r}")
    manifest = plan.get("input_manifest")
    if not isinstance(manifest, dict) or manifest != plan_run.get("input_manifest"):
        raise ValueError("risk plan input manifest differs from its frozen run")
    frozen_config = manifest.get("resources_config")
    if (not isinstance(frozen_config, dict) or set(frozen_config) != {"path", "sha256"}
            or plan_run.get("config_sha256") != frozen_config["sha256"]):
        raise ValueError("frozen risk config fingerprint differs between plan and run")
    if plan.get("image_root") != str(context["image_root"]):
        raise ValueError("current resource image_root differs from the frozen risk plan")

    raw_bindings = {}
    for name in ("metadata_csv", "exposure", "selection"):
        binding = manifest.get(name)
        if (not isinstance(binding, dict) or set(binding) != {"path", "sha256"}
                or not isinstance(binding["path"], str) or not isinstance(binding["sha256"], str)):
            raise ValueError(f"frozen risk {name} binding is invalid")
        path = Path(binding["path"])
        if name in {"metadata_csv", "exposure"} and context["inputs"].get(name) != binding:
            raise ValueError(f"current {name} path or hash differs from the frozen risk plan")
        if sha256_file(path) != binding["sha256"]:
            raise ValueError(f"frozen risk input changed: {name}")
        raw_bindings[name] = binding

    plan_images = plan.get("images")
    pairs = plan.get("pairs")
    if not isinstance(plan_images, dict) or not isinstance(pairs, list):
        raise ValueError("frozen risk plan is missing images or pairs")
    excluded_ids, exclusion_sources = _reference_witness_exclusions(context["repository_root"])
    pair_ids, fit_pairs, excluded_pairs = set(), [], []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict) or pair.get("role") not in {"FIT", "TUNE"}:
            raise ValueError(f"frozen risk pairs[{index}] has an invalid role")
        pair_id = pair.get("pair_id")
        if not isinstance(pair_id, str) or _is_unknown(pair_id) or pair_id in pair_ids:
            raise ValueError(f"frozen risk pairs[{index}].pair_id is invalid or duplicated")
        pair_ids.add(pair_id)
        if pair["role"] != "FIT":
            continue
        endpoints = (pair.get("image_a"), pair.get("image_b"))
        if (any(not isinstance(value, str) or value not in plan_images for value in endpoints)
                or endpoints[0] == endpoints[1]):
            raise ValueError(f"FIT risk pair {pair_id!r} has invalid endpoints")
        for image_id_value in endpoints:
            image = plan_images[image_id_value]
            if (not isinstance(image, dict) or image.get("image_id") != image_id_value
                    or image.get("role") != "FIT" or image.get("metadata_eligible") is not True):
                raise ValueError(f"FIT risk pair {pair_id!r} has an invalid image binding")
        previously_used = sorted(set(endpoints) & excluded_ids)
        if previously_used:
            excluded_pairs.append({"pair_id": pair_id, "image_ids": previously_used})
        else:
            fit_pairs.append({"pair_id": pair_id, "image_a": endpoints[0], "image_b": endpoints[1]})

    geometry = {}
    for pair in sorted(fit_pairs, key=lambda row: row["pair_id"]):
        for image_id_value in (pair["image_a"], pair["image_b"]):
            if image_id_value in geometry:
                continue
            image = plan_images[image_id_value]
            mask_text = image.get("mask_text")
            mask_sha256 = image.get("mask_sha256")
            if (not isinstance(mask_text, str) or not isinstance(mask_sha256, str)
                    or hashlib.sha256(mask_text.encode("utf-8")).hexdigest() != mask_sha256):
                raise ValueError(f"frozen risk source mask changed: {image_id_value}")
            relative_path = source_path(image["source_path"])
            source_image = image_root / relative_path
            try:
                source_hash = sha256_file(source_image)
            except OSError as error:
                raise ValueError(f"frozen risk source image is unavailable: {image_id_value}: {error}") from error
            if source_hash != image.get("source_image_sha256"):
                raise ValueError(f"frozen risk source image changed: {image_id_value}")

            failures = []
            support = None
            try:
                support = decode_mask(mask_text)
            except ValueError as error:
                failures.append({"stage": "mask_decode", "reason": str(error)})
            if support is not None and not np.any(support):
                failures.append({"stage": "mask_validation", "reason": "mask support is empty"})

            native_size = None
            try:
                with Image.open(source_image) as source:
                    source.load()
                    native_size = [source.width, source.height]
            except (OSError, ValueError) as error:
                failures.append({"stage": "source_decode", "reason": str(error)})

            if support is not None and native_size is not None and support.shape != (native_size[1], native_size[0]):
                failures.append({
                    "stage": "mask_validation",
                    "reason": f"mask canvas {support.shape[::-1]} does not match source canvas {native_size}",
                })
            if support is not None and np.any(support) and native_size is not None and support.shape == (
                native_size[1], native_size[0],
            ):
                ys, xs = np.nonzero(support)
                bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                border_contacts = [
                    edge for edge, touches in (
                        ("top", bool(np.any(support[0, :]))),
                        ("bottom", bool(np.any(support[-1, :]))),
                        ("left", bool(np.any(support[:, 0]))),
                        ("right", bool(np.any(support[:, -1]))),
                    ) if touches
                ]
            else:
                bbox, border_contacts = None, []

            try:
                source_hash_after = sha256_file(source_image)
            except OSError as error:
                raise ValueError(f"risk source image disappeared during screening: {image_id_value}") from error
            if source_hash_after != source_hash:
                raise ValueError(f"risk source image changed during screening: {image_id_value}")

            geometry[image_id_value] = {
                "image_id": image_id_value,
                "source_path": relative_path,
                "group_id": image["group_id"],
                "source_image_sha256": source_hash,
                "mask_sha256": mask_sha256,
                "native_size": native_size,
                "bbox_xyxy_exclusive": bbox,
                "border_contacts": border_contacts,
                "horizontal_contacts": [edge for edge in ("left", "right") if edge in border_contacts],
                "technical_failure": failures or None,
            }

    candidates = []
    for pair in sorted(fit_pairs, key=lambda row: row["pair_id"]):
        failed_images = [
            image_id_value for image_id_value in (pair["image_a"], pair["image_b"])
            if geometry[image_id_value]["technical_failure"]
        ]
        if failed_images:
            candidates.append({
                "pair_id": pair["pair_id"],
                "image_ids": [pair["image_a"], pair["image_b"]],
                "status": "TECHNICAL_FAILURE",
                "technical_failure_image_ids": failed_images,
            })
            continue
        horizontal_a = set(geometry[pair["image_a"]]["horizontal_contacts"])
        horizontal_b = set(geometry[pair["image_b"]]["horizontal_contacts"])
        complementary = (
            horizontal_a == {"left"} and horizontal_b == {"right"}
        ) or (
            horizontal_a == {"right"} and horizontal_b == {"left"}
        )
        touches_border = bool(
            geometry[pair["image_a"]]["border_contacts"]
            or geometry[pair["image_b"]]["border_contacts"]
        )
        stratum = (
            REFERENCE_WITNESS_STRATA[0] if complementary else
            REFERENCE_WITNESS_STRATA[1] if touches_border else
            REFERENCE_WITNESS_STRATA[2]
        )
        candidates.append({
            "pair_id": pair["pair_id"],
            "image_ids": [pair["image_a"], pair["image_b"]],
            "stratum": stratum,
            "status": "ELIGIBLE",
        })

    selected_cases = []
    used_images, used_groups = set(), set()
    rng = random.Random(REFERENCE_WITNESS_NOMINATION_SEED)
    capacity_shortfalls = {}
    for stratum in REFERENCE_WITNESS_STRATA:
        ordered = sorted(
            (candidate for candidate in candidates
             if candidate.get("stratum") == stratum and candidate["status"] == "ELIGIBLE"),
            key=lambda candidate: candidate["pair_id"],
        )
        rng.shuffle(ordered)
        selected_count = 0
        for candidate in ordered:
            images = candidate["image_ids"]
            groups = {geometry[image_id_value]["group_id"] for image_id_value in images}
            reused_images = sorted(set(images) & used_images)
            reused_groups = sorted(groups & used_groups)
            if reused_images or reused_groups:
                candidate["status"] = "SKIPPED_DEPENDENCY_REUSE"
                candidate["reused_image_ids"] = reused_images
                candidate["reused_group_ids"] = reused_groups
                continue
            if selected_count >= 4:
                candidate["status"] = "SKIPPED_STRATUM_CAP"
                continue
            candidate["status"] = "SELECTED"
            selected_count += 1
            used_images.update(images)
            used_groups.update(groups)
            selected_cases.append({
                "pair_id": candidate["pair_id"], "stratum": stratum,
                "images": {
                    side: {key: geometry[image_id_value][key] for key in (
                        "image_id", "source_path", "group_id", "source_image_sha256", "mask_sha256",
                        "native_size", "bbox_xyxy_exclusive", "border_contacts", "horizontal_contacts",
                    )}
                    for side, image_id_value in zip(("a", "b"), images)
                },
            })
        capacity_shortfalls[stratum] = {"requested": 4, "selected": selected_count, "shortfall": 4 - selected_count}

    for image_id_value, image in geometry.items():
        if sha256_file(image_root / image["source_path"]) != image["source_image_sha256"]:
            raise ValueError(f"risk source image changed during nomination: {image_id_value}")
    for name, binding in raw_bindings.items():
        if sha256_file(Path(binding["path"])) != binding["sha256"]:
            raise ValueError(f"risk input changed during nomination: {name}")
    for source in exclusion_sources:
        if sha256_file(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"prepared reference input changed during nomination: {source['path']}")
    if sha256_file(config_path) != config_sha256:
        raise ValueError("resource configuration changed during nomination")

    selected_by_stratum = {
        stratum: sum(case["stratum"] == stratum for case in selected_cases)
        for stratum in REFERENCE_WITNESS_STRATA
    }
    selected_count = len(selected_cases)
    failure_pair_count = sum(candidate["status"] == "TECHNICAL_FAILURE" for candidate in candidates)
    failure_image_count = sum(bool(image["technical_failure"]) for image in geometry.values())
    status = "NOMINATED" if selected_count == 12 else (
        "NOMINATED_WITH_CAPACITY_SHORTFALLS" if selected_count else "NO_CANDIDATES"
    )
    generated = datetime.now(timezone.utc).isoformat()
    implementation = risk._implementation_bindings(context["repository_root"])
    current_config = context["inputs"]["resources_config"]
    provenance = {
        "pipeline_version": "pferi.reference_witness.1",
        "generated_at_utc": generated,
        "git_commit": risk._git_commit(context["repository_root"]),
        "current_config": current_config,
        "current_config_sha256": current_config["sha256"],
        "current_raw_input_bindings": raw_bindings,
        "frozen_plan": {
            "path": str(plan_path.resolve()), "sha256": sha256_file(plan_path),
            "run_path": str((plan_root / "run.json").resolve()),
            "run_sha256": sha256_file(plan_root / "run.json"),
            "git_commit": plan_run["git_commit"],
            "generated_at": plan_run["generated_at"],
            "input_manifest": manifest,
            "input_manifest_sha256": plan_run["input_manifest_sha256"],
        },
        "implementation_bindings": implementation,
        "implementation_sha256": risk._canonical_hash(implementation),
    }
    nomination = {
        "schema_version": REFERENCE_WITNESS_NOMINATION_SCHEMA,
        "method_version": REFERENCE_WITNESS_NOMINATION_METHOD_VERSION,
        "seed": REFERENCE_WITNESS_NOMINATION_SEED,
        "status": status,
        "scope": "DEVELOPMENT_FIT_GEOMETRIC_CANDIDATES_ONLY",
        "training_run_admitted": False,
        "model_calls": 0,
        "provenance": provenance,
        "exclusions": {
            "prepared_e_reference_image_ids": sorted(excluded_ids),
            "prepared_inputs": exclusion_sources,
            "excluded_fit_pair_count": len(excluded_pairs),
            "excluded_fit_pairs": excluded_pairs,
        },
        "candidates": candidates,
        "image_geometry": geometry,
        "selected_cases": selected_cases,
        "selected_by_stratum": selected_by_stratum,
        "capacity_shortfalls": capacity_shortfalls,
        "technical_failures": {
            "unique_image_count": failure_image_count,
            "affected_pair_count": failure_pair_count,
        },
    }
    report = {
        "schema_version": REFERENCE_WITNESS_NOMINATION_REPORT_SCHEMA,
        "status": status,
        "selected_case_count": selected_count,
        "selected_by_stratum": selected_by_stratum,
        "capacity_shortfalls": capacity_shortfalls,
        "candidate_count": len(candidates),
        "excluded_fit_pair_count": len(excluded_pairs),
        "technical_failures": nomination["technical_failures"],
        "training_run_admitted": False,
        "scientific_status": "NOT_EVALUATED",
        "provenance": provenance,
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        _atomic_write_json(nomination, staging / "nomination.json")
        report["nomination"] = {
            "path": str((target / "nomination.json").resolve()),
            "sha256": sha256_file(staging / "nomination.json"),
        }
        _atomic_write_json(report, staging / "report.json")
        if target.exists():
            raise FileExistsError(f"witness nomination output appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def inspect_reference_recovery(recovery_folder: Path) -> dict:
    """Verify the recovery packet, source collection, and original image bindings."""
    verified = _verified_reference_recovery(recovery_folder)
    return {
        "status": "ARTIFACT_BINDINGS_VERIFIED", "purpose": "EXPOSED_DEVELOPMENT_REFERENCE_RECOVERY",
        "formal_evaluation": False, "joint_review": "PENDING", "joint_time_limit_seconds": 300,
        "selected_case_count": 2,
        "delivered_cases": {assessor: len(packet[0]["cases"]) for assessor, packet in verified["packets"].items()},
    }


def prepare_producer_input(
    config_path: Path,
    output_folder: Path,
    *,
    closed_input_path: Path | None = None,
    protocol: str = PRODUCER_PROTOCOL,
) -> dict:
    """Prepare anonymous native crops; explicit exposure registration remains separate."""
    from pferi.annotation_producer import CANONICAL_PROMPT, load_producer_input

    if not isinstance(protocol, str) or protocol not in PRODUCER_PROTOCOLS:
        raise ValueError(f"unsupported producer protocol {protocol!r}")
    seed, method_version = PRODUCER_PROTOCOLS[protocol]
    context = _load_context(Path(config_path), closed_input_path)
    target = _check_output_path(Path(output_folder), context)
    selected, gaps = _select_cases([
        row for row in _eligible_rows(context) if row["image_id"] not in context["recorded_image_ids"]
    ], protocol=protocol)
    if protocol == PRODUCER_PROTOCOL:
        protocol_path = context["repository_root"] / "local_data/learning/producer_diagnostic/cloud/protocol.txt"
        protocol_bytes = protocol_path.read_bytes()
        protocol_text = protocol_bytes.decode("utf-8")
    else:
        protocol_path = context["repository_root"] / "prd/pferi.md"
        prd_text = protocol_path.read_text(encoding="utf-8")
        heading = "#### Proposed producer/reference diagnostic\n"
        end_marker = "**Authorized reference recovery"
        if heading not in prd_text or end_marker not in prd_text.split(heading, 1)[1]:
            raise ValueError("active PRD is missing the producer/reference diagnostic protocol boundary")
        protocol_text = heading + prd_text.split(heading, 1)[1].split(end_marker, 1)[0]
        protocol_bytes = protocol_text.encode("utf-8")
    candidate_pool = next(
        (line for line in protocol_text.splitlines() if line.startswith("| Candidate pool |")), None,
    )
    if candidate_pool is None or f"use seed `{seed}`" not in candidate_pool:
        raise ValueError(f"{protocol!r} Candidate pool row does not specify its recorded selection seed {seed}")
    prompt = protocol_text.split("```text\n", 1)[1].split("\n```", 1)[0] + "\n"
    if prompt != CANONICAL_PROMPT:
        raise ValueError("PRD prompt differs from the implemented producer contract")
    generated = datetime.now(timezone.utc).isoformat()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=context["repository_root"], text=True,
    ).strip()
    bundle = {
        "schema_version": LEARNING_SCHEMA, "rubric_version": RUBRIC_VERSION,
        "input_condition": INPUT_CONDITION,
        "roles": [{"individual_id": identity, "role": "DEVELOPMENT"} for identity in sorted({
            identity for case in selected for identity in case["identities"]
        })], "cases": [],
    }
    assets, private_cases = {}, []
    for case in selected:
        case["images"] = dict(zip(("a", "b"), case["images"]))
        case["decoded"], case["source_hashes"] = {}, {}
        failures = []
        for side, row in case["images"].items():
            try:
                binding, pixels = _crop_image(
                    context["image_root"] / row["source_path"], context["provider_rows"][row["image_id"]]["mask"],
                )
                case["decoded"][side] = binding
                case["source_hashes"][side] = binding["source_image_sha256"]
                relative = f"images/{case['case_id']}_{side}.png"
                assets[relative] = _clean_png_bytes(pixels)
            except _CropFailure as error:
                if error.source_image_sha256 is not None:
                    case["source_hashes"][side] = error.source_image_sha256
                failures.append({"stage": error.stage, "reason": f"{side}: {error}"})
        failure = {"stage": "source_crop", "reason": "; ".join(f["reason"] for f in failures)} if failures else None
        case["technical_failure"] = failure
        bundle["cases"].append({
            "case_id": case["case_id"], "purpose": "QUALIFICATION",
            "images": {side: {"image_id": row["image_id"], "source_path": row["source_path"]}
                       for side, row in case["images"].items()},
            "identity_reference": {"status": "PROVIDER_LABEL", "label": case["label"],
                                   "reason": "Provider identity is separate from evidence judgments."},
            "judgments": [], "resolution": None, "technical_failure": failure,
        })
        private_cases.append({key: value for key, value in case.items() if key != "images"})
    _check_duplicate_pixels(selected)
    slots = {(case["source"], case["repetition"], case["label"]): case for case in selected}
    manifest = {
        "schema_version": "pferi.producer_input.1", "input_condition": INPUT_CONDITION,
        "git_commit": commit, "generated_at_utc": generated,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "cases": [],
    }
    planned_slots = []
    for source in sorted(SOURCES):
        for repetition in range(1, 5):
            for label in ("SAME", "DIFFERENT"):
                case = slots.get((source, repetition, label))
                if case is None:
                    case_id = secrets.token_hex(16)
                    failure = {"stage": "capacity", "reason": "No eligible pair in the fixed source/class slot."}
                    images = None
                else:
                    case_id, failure = case["case_id"], case["technical_failure"]
                    images = {}
                    if failure is None:
                        for side in ("a", "b"):
                            relative = f"images/{case_id}_{side}.png"
                            with Image.open(BytesIO(assets[relative])) as image:
                                width, height = image.size
                            images[side] = {"path": relative, "sha256": hashlib.sha256(assets[relative]).hexdigest(),
                                            "width": width, "height": height}
                    else:
                        images = None
                        for side in ("a", "b"):
                            assets.pop(f"images/{case_id}_{side}.png", None)
                planned_slots.append({"case_id": case_id, "source": source, "label": label,
                                      "repetition": repetition, "selected": case is not None})
                manifest["cases"].append({"case_id": case_id, "stream": repetition == 1,
                                          "images": images, "technical_failure": failure})
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        private, cloud = staging / "private", staging / "cloud"
        private.mkdir()
        (cloud / "images").mkdir(parents=True)
        (private / "exposure.json").write_bytes(context["exposure_snapshot_bytes"])
        (cloud / "protocol.txt").write_bytes(protocol_bytes)
        (cloud / "prompt.txt").write_text(prompt, encoding="utf-8")
        for relative, data in assets.items():
            (cloud / relative).write_bytes(data)
        _atomic_write_json(bundle, private / "learning.json")
        _atomic_write_json(manifest, cloud / "input.json")
        load_producer_input(cloud)
        receipt = {
            "schema_version": PREPARATION_SCHEMA, "protocol": protocol,
            "method_version": method_version, "generated_at_utc": generated,
            "git_commit": commit, "seed": seed, "formal_evaluation": False,
            "status": ("DELIVERY_FAILURES" if any(case["technical_failure"] for case in selected)
                       else "PREPARED_WITH_CAPACITY_GAPS" if gaps else "PREPARED"),
            "planned_cases": 24, "selected_cases": len(selected), "planned_slots": planned_slots,
            "valid_cases": sum(case["images"] is not None for case in manifest["cases"]),
            "selection_gaps": gaps, "source_bindings": private_cases,
            "inputs": {**context["inputs"], "exposure": {
                "path": str(target / "private/exposure.json"), "sha256": sha256_file(private / "exposure.json"),
            }},
            "learning_bundle": {"path": "private/learning.json", "sha256": sha256_file(private / "learning.json")},
            "cloud_input_sha256": sha256_file(cloud / "input.json"),
            "implementation_files": {name: sha256_file(context["repository_root"] / name) for name in (
                "src/pferi/data/review_materials.py", "src/pferi/annotation_producer.py", "scripts/prepare_review.py",
            )},
        }
        _atomic_write_json(receipt, private / "preparation.json")
        if target.exists():
            raise FileExistsError(f"producer preparation appeared during generation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


def build_producer_bundle(
    output_path: Path,
    *,
    preparation_folder: Path | None = None,
    verification_folder: Path | None = None,
) -> dict:
    """Export allowlisted software and optional release verification materials."""
    from pferi.annotation_producer import load_producer_input
    from pferi.annotation_producer import _producer_input_commit

    root = Path(__file__).resolve().parents[3]
    output_path = Path(output_path).absolute()
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"producer bundle already exists: {output_path}")
    files = {path.relative_to(root).as_posix(): path.read_bytes() for path in (root / "src/pferi").rglob("*.py")}
    for name in ("pyproject.toml", "README.md", "scripts/run_annotation_producer.py"):
        files[name] = (root / name).read_bytes()
    if verification_folder is not None:
        verification = Path(verification_folder)
        for name in ("requirements-local.txt", "requirements-producer.txt"):
            path = verification / name
            if not path.is_file():
                raise FileNotFoundError(f"release verification dependency export is missing: {path}")
            files[name] = path.read_bytes()
        files["uv.lock"] = (root / "uv.lock").read_bytes()
        for name in (
            "tests/test_annotation_producer.py",
            "tests/test_producer_validation.py",
            "tests/test_producer_runtime.py",
            "tests/test_producer_history.py",
            "tests/test_producer_release.py",
            "scripts/build_producer_release.py",
        ):
            files[name] = (root / name).read_bytes()
        files["synthetic-smoke/run.sh"] = _synthetic_smoke_wrapper()
    if preparation_folder is not None:
        preparation = Path(preparation_folder).resolve()
        receipt = _read_json(preparation / "private/preparation.json")
        protocol = receipt.get("protocol")
        if not isinstance(protocol, str) or protocol not in PRODUCER_PROTOCOLS or (
            receipt.get("seed"), receipt.get("method_version")
        ) != PRODUCER_PROTOCOLS[protocol]:
            raise ValueError("bundle input is not a producer preparation")
        if sha256_file(preparation / "cloud/input.json") != receipt["cloud_input_sha256"]:
            raise ValueError("prepared cloud input changed")
        context = _load_context(Path(receipt["inputs"]["resources_config"]["path"]), include_closed=False)
        bundle_path = preparation / receipt["learning_bundle"]["path"]
        if sha256_file(bundle_path) != receipt["learning_bundle"]["sha256"]:
            raise ValueError("private preparation mapping changed")
        bundle = load_learning_bundle(bundle_path, context["inventory"])
        selected = {image["image_id"] for case in bundle["cases"] for image in case["images"].values()}
        if not selected.issubset(context["recorded_image_ids"]):
            raise ValueError("register the prepared exposure before cloud export")
        validated = load_producer_input(preparation / "cloud")
        for name in ("input.json", "protocol.txt", "prompt.txt"):
            files[f"producer_input/{name}"] = (preparation / "cloud" / name).read_bytes()
        for case in validated["cases"]:
            for record in (case["images"] or {}).values():
                files[f"producer_input/{record['path']}"] = record["resolved_path"].read_bytes()
    manifest = {
        "schema_version": "pferi.producer_software_bundle.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _producer_input_commit(),
        "status": "INPUT_INCLUDED" if preparation_folder is not None else "SOFTWARE_ONLY_NEEDS_INPUT",
        "training_status": "HOLD_NO_QUALIFIED_E_TARGETS",
        "members": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    }
    files["bundle.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as handle:
        with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(files.items()):
                archive.writestr(f"pferi-producer/{name}", data)
    return manifest


def _synthetic_smoke_wrapper() -> bytes:
    return b'''#!/bin/sh
set -u

run_dir=${1:-synthetic-smoke-run}
cache_dir=${2:-${PFERI_CACHE_DIR:-${HOME:-.}/.cache/pferi}}
attempt_dir="${run_dir}.attempt"
attempt_log="${run_dir}.attempt.log"
attempt_exit="${run_dir}.attempt.exitcode"

if [ -e "$run_dir" ] || [ -L "$run_dir" ] || [ -e "$attempt_dir" ] || [ -L "$attempt_dir" ] || [ -e "$attempt_log" ] || [ -L "$attempt_log" ] || [ -e "$attempt_exit" ] || [ -L "$attempt_exit" ]; then
    printf '%s\\n' "Refusing to reuse an existing smoke output or attempt log." >&2
    exit 1
fi

mkdir -p "$(dirname "$attempt_log")"
if ! mkdir "$attempt_dir"; then
    printf '%s\\n' "Refusing to reuse an existing smoke output or attempt log." >&2
    exit 1
fi

python scripts/run_annotation_producer.py smoke --output "$run_dir" --cache-dir "$cache_dir" >"$attempt_log" 2>&1
status=$?
printf '%s\\n' "$status" >"$attempt_exit"
cat "$attempt_log"
exit "$status"
'''


COMPONENT_REVIEW_PROTOCOL = "producer_reference_check"
COMPONENT_REVIEW_PREPARATION_SCHEMA = "pferi.component_review_preparation.1"
COMPONENT_REVIEW_PACKET_SCHEMA = "pferi.component_review_packet.1"


def _component_source_inputs(preparation_folder: Path, run_folder: Path) -> dict:
    """Verify one prospective preparation and its matching completed saved run."""
    from pferi.annotation_producer import (
        PRODUCER_VERSION_V2, RUN_SCHEMA_VERSION_V2, _build_versioned_report,
        _challenge_selection_v2, _load_versioned_saved_run, _reject_retired_input,
        _saved_artifact_version, load_producer_input,
    )

    preparation_root = Path(preparation_folder).resolve()
    receipt_path = preparation_root / "private/preparation.json"
    receipt = _read_json(receipt_path)
    if (receipt.get("schema_version") != PREPARATION_SCHEMA
            or receipt.get("protocol") != COMPONENT_REVIEW_PROTOCOL
            or receipt.get("method_version") != PRODUCER_REFERENCE_METHOD_VERSION
            or receipt.get("seed") != PRODUCER_REFERENCE_SEED):
        raise ValueError("component review requires the current producer_reference_check preparation")
    input_root = preparation_root / "cloud"
    input_path = input_root / "input.json"
    input_data = load_producer_input(input_root)
    _reject_retired_input(input_data)
    if sha256_file(input_path) != receipt.get("cloud_input_sha256"):
        raise ValueError("producer preparation cloud input binding changed")

    run_root, run, predictions, config = _load_versioned_saved_run(run_folder)
    if _saved_artifact_version(run, config, predictions) != 2:
        raise ValueError("component review requires a saved producer version-2 run")
    if run.get("status") != "COMPLETED" or run.get("failure") is not None:
        raise ValueError("component review requires a completed run without a resource/runtime failure")
    if (run.get("schema_version") != RUN_SCHEMA_VERSION_V2
            or run.get("producer_version") != PRODUCER_VERSION_V2):
        raise ValueError("saved producer run is not version 2")
    if (run.get("input_manifest_sha256") != input_data["input_sha256"]
            or run.get("input_snapshot_sha256") != input_data["input_sha256"]
            or run.get("protocol_sha256") != input_data["protocol_sha256"]
            or run.get("prompt_sha256") != input_data["prompt_sha256"]):
        raise ValueError("saved producer run does not match the prepared producer input")

    expected_ids = [case["case_id"] for case in input_data["cases"]]
    predicted_ids = [case.get("case_id") for case in predictions.get("cases", [])]
    if predicted_ids != expected_ids:
        raise ValueError("saved producer predictions do not match the prepared case list")
    expected_selection = _challenge_selection_v2(predictions, completed=True)
    if (predictions.get("challenge_selection") != expected_selection
            or expected_selection.get("status") != "FIXED"):
        raise ValueError("saved completed run does not have its fixed version-2 challenge selection")
    report = _build_versioned_report(run, predictions, config)
    selection = report["selection"]
    stream_ids = [case["case_id"] for case in input_data["cases"] if case["stream"]]
    challenge_ids = selection["challenge_case_ids"]
    if (selection["stream_case_ids"] != stream_ids or len(stream_ids) > 6
            or len(challenge_ids) > 6 or len(challenge_ids) != len(set(challenge_ids))
            or set(stream_ids) & set(challenge_ids)
            or not set(challenge_ids).issubset(expected_ids)):
        raise ValueError("saved producer selection is not a distinct stream plus fixed challenge")

    planned_slots = receipt.get("planned_slots")
    if not isinstance(planned_slots, list) or len(planned_slots) != len(expected_ids):
        raise ValueError("producer preparation does not bind every planned slot")
    slots = {item.get("case_id"): item for item in planned_slots if isinstance(item, dict)}
    if len(slots) != len(planned_slots) or set(slots) != set(expected_ids):
        raise ValueError("producer preparation slots do not match the input manifest")
    for case in input_data["cases"]:
        slot = slots[case["case_id"]]
        if case["stream"] != (slot.get("repetition") == 1):
            raise ValueError("producer stream membership disagrees with its prepared slot")

    artifact_names = ("run.json", "predictions.json", "input.json", "prompt.txt", "protocol.txt", "config.json")
    run_artifacts = {
        name: {"path": str((run_root / name).resolve()), "sha256": sha256_file(run_root / name)}
        for name in artifact_names
    }
    planned = [
        {
            "case_id": case["case_id"], "stream": case["stream"],
            "source": slots[case["case_id"]].get("source"),
            "provider_reference_class": slots[case["case_id"]].get("label"),
            "repetition": slots[case["case_id"]].get("repetition"),
            "selected": slots[case["case_id"]].get("selected"),
        }
        for case in input_data["cases"]
    ]
    report_bytes = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    source = {
        "schema_version": "pferi.component_review_source.1",
        "preparation": {
            "folder": str(preparation_root), "path": str(receipt_path.resolve()),
            "sha256": sha256_file(receipt_path), "protocol": receipt["protocol"],
            "method_version": receipt["method_version"], "seed": receipt["seed"],
        },
        "producer_input": {
            "folder": str(input_root.resolve()), "path": str(input_path.resolve()),
            "sha256": input_data["input_sha256"], "protocol_sha256": input_data["protocol_sha256"],
            "prompt_sha256": input_data["prompt_sha256"],
        },
        "run": {
            "folder": str(run_root), "status": run["status"],
            "producer_version": run["producer_version"],
            "execution_mode": run.get("execution_mode"), "run_kind": run.get("run_kind"),
            "artifacts": run_artifacts,
        },
        "selection": {
            "stream_case_ids": stream_ids, "challenge_case_ids": challenge_ids,
            "challenge_status": selection["challenge_status"], "cases": planned,
        },
        "quality_gate": report.get("quality_gate"),
        "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
    }
    return {"source": source, "receipt": receipt, "input": input_data,
            "run": run, "predictions": predictions, "report": report}


def _verified_component_source(folder: Path) -> dict:
    """Recheck the private source/run bindings before collection or audit."""
    root = Path(folder).resolve()
    source_path_value = root / "private/source.json"
    recorded = _read_json(source_path_value)
    if recorded.get("schema_version") != "pferi.component_review_source.1":
        raise ValueError("unsupported component review source record")
    current = _component_source_inputs(
        Path(recorded["preparation"]["folder"]), Path(recorded["run"]["folder"]),
    )
    if recorded != current["source"]:
        raise ValueError("component review source or producer run binding changed")
    return {**current, "root": root, "source_sha256": sha256_file(source_path_value)}


def _component_packet_files(root: Path, phase: str, assessor: str) -> tuple[Path, Path]:
    base = Path(root) / phase.lower() / assessor
    return base / "packet.json", base / "index.html"


def _verified_component_phase(folder: Path, phase: str) -> dict:
    """Verify one phase's private mapping, public pages and native assets."""
    from pferi.data.review_page import _component_review_packet

    root = Path(folder).resolve()
    if phase not in {"primary", "audit"}:
        raise ValueError("component phase must be primary or audit")
    source = _verified_component_source(root)
    prep_path = root / "private" / f"{phase}_preparation.json"
    preparation = _read_json(prep_path)
    if preparation.get("schema_version") != COMPONENT_REVIEW_PREPARATION_SCHEMA:
        raise ValueError(f"unsupported component {phase} preparation")
    if preparation.get("source_sha256") != source["source_sha256"]:
        raise ValueError(f"component {phase} source binding changed")
    expected_phase = "PRIMARY" if phase == "primary" else "AUDIT"
    if preparation.get("phase") != expected_phase:
        raise ValueError(f"component preparation phase does not match {phase}")
    cases = preparation.get("cases")
    if not isinstance(cases, list) or len(cases) > 12:
        raise ValueError(f"component {phase} case mapping is invalid")
    public_case_ids = [case.get("case_id") for case in cases if isinstance(case, dict)]
    if len(public_case_ids) != len(cases) or len(public_case_ids) != len(set(public_case_ids)):
        raise ValueError(f"component {phase} case IDs are invalid")
    packets = {}
    for assessor in ("assessor_a", "assessor_b"):
        binding = preparation.get("packets", {}).get(assessor)
        if not isinstance(binding, dict):
            raise ValueError(f"component {phase} packet binding is missing for {assessor}")
        packet_path, page_path = _component_packet_files(root, phase, assessor)
        if (binding.get("path") != str(packet_path.relative_to(root).as_posix())
                or binding.get("page_path") != str(page_path.relative_to(root).as_posix())
                or sha256_file(packet_path) != binding.get("sha256")
                or sha256_file(page_path) != binding.get("page_sha256")):
            raise ValueError(f"component {phase} packet or page binding changed for {assessor}")
        packet = _component_review_packet(_read_json(packet_path))
        if (packet["assessor_id"] != assessor or packet["phase"] != expected_phase
                or [case["case_id"] for case in packet["cases"]] != public_case_ids):
            raise ValueError(f"component {phase} public packet disagrees with its private mapping")
        packets[assessor] = packet
    asset_bindings = preparation.get("assets")
    if not isinstance(asset_bindings, list):
        raise ValueError(f"component {phase} asset bindings are invalid")
    for binding in asset_bindings:
        if not isinstance(binding, dict):
            raise ValueError(f"component {phase} asset binding is invalid")
        asset_path = root / source_path(binding["path"])
        try:
            asset_path.resolve().relative_to(root)
        except ValueError as error:
            raise ValueError("component public asset resolves outside its output") from error
        if sha256_file(asset_path) != binding.get("sha256"):
            raise ValueError(f"component {phase} public asset binding changed")
    return {"root": root, "source": source, "preparation": preparation,
            "preparation_sha256": sha256_file(prep_path), "packets": packets}


def _component_output_path(output_folder: Path, preparation_folder: Path, run_folder: Path) -> Path:
    requested = Path(output_folder).absolute()
    if requested.is_symlink():
        raise FileExistsError(f"component output is a symbolic link: {requested}")
    target = requested.resolve()
    if target.exists():
        raise FileExistsError(f"component output already exists: {target}")
    for source in (Path(preparation_folder).resolve(), Path(run_folder).resolve()):
        if source == target or source.is_relative_to(target) or target.is_relative_to(source):
            raise ValueError("component output must be separate from its preparation and saved run")
    return target


def _component_phase_packet(output: Path, phase: str, assessor: str, case_records: list[dict],
                            asset_data: dict[str, bytes], seal_sha256: str | None) -> dict:
    from pferi.data.review_page import _component_review_packet, render_component_review_page

    packet = _component_review_packet({
        "schema_version": COMPONENT_REVIEW_PACKET_SCHEMA,
        "packet_id": secrets.token_hex(16), "assessor_id": assessor,
        "phase": phase, "primary_seal_sha256": seal_sha256,
        "time_limit_seconds": 1200, "cases": case_records,
    })
    page_root = output / phase.lower() / assessor
    images_root = page_root / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    for relative, data in asset_data.items():
        (page_root / relative).write_bytes(data)
    packet_path, page_path = _component_packet_files(output, phase, assessor)
    _atomic_write_json(packet, packet_path)
    page_path.write_text(render_component_review_page(packet), encoding="utf-8")
    return packet


def prepare_component_review(preparation_folder: Path, run_folder: Path, output_folder: Path) -> dict:
    """Prepare two blind primary packets from one prospective preparation and saved run."""
    verified = _component_source_inputs(Path(preparation_folder), Path(run_folder))
    target = _component_output_path(Path(output_folder), Path(preparation_folder), Path(run_folder))
    input_data, source = verified["input"], verified["source"]
    selected_ids = [*source["selection"]["stream_case_ids"], *source["selection"]["challenge_case_ids"]]
    slot_by_id = {case["case_id"]: case for case in source["selection"]["cases"]}
    input_by_id = {case["case_id"]: case for case in input_data["cases"]}
    private_cases, public_cases, native_assets = [], [], {}
    case_ids, used_assets = {}, set()
    for source_case_id in selected_ids:
        source_case, slot = input_by_id[source_case_id], slot_by_id[source_case_id]
        case_id = secrets.token_hex(16)
        case_ids[source_case_id] = case_id
        images = None
        image_bindings = {}
        if source_case["images"] is not None:
            images = {}
            for side in ("a", "b"):
                record = source_case["images"][side]
                asset_id = secrets.token_hex(16)
                while asset_id in used_assets:
                    asset_id = secrets.token_hex(16)
                used_assets.add(asset_id)
                asset = f"images/{asset_id}.png"
                raw = record["resolved_path"].read_bytes()
                asset_sha256 = hashlib.sha256(raw).hexdigest()
                if asset_sha256 != record["sha256"]:
                    raise ValueError(f"producer native asset changed during component preparation: {source_case_id}/{side}")
                images[side] = {"asset": asset, "width": record["width"], "height": record["height"]}
                image_bindings[side] = {
                    "source_path": record["path"], "source_sha256": record["sha256"],
                    "width": record["width"], "height": record["height"],
                    "asset": asset, "asset_sha256": asset_sha256,
                }
                native_assets[asset] = raw
        failure = None if source_case["technical_failure"] is None else {
            "stage": "input_preparation", "reason": "One or both prepared image crops are unavailable.",
        }
        public_cases.append({
            "case_id": case_id, "images": images, "regions": None,
            "previous": None, "technical_failure": failure,
        })
        private_cases.append({
            "case_id": case_id, "source_case_id": source_case_id,
            "stratum": "STREAM" if source_case["stream"] else "CHALLENGE",
            "source": slot["source"], "provider_reference_class": slot["provider_reference_class"],
            "repetition": slot["repetition"], "selected": slot["selected"],
            "input_technical_failure": source_case["technical_failure"],
            "images": image_bindings,
        })

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        (staging / "private").mkdir()
        packet_bindings = {}
        for assessor in ("assessor_a", "assessor_b"):
            packet = _component_phase_packet(
                staging, "PRIMARY", assessor, json.loads(json.dumps(public_cases)), native_assets, None,
            )
            packet_path, page_path = _component_packet_files(staging, "PRIMARY", assessor)
            packet_bindings[assessor] = {
                "packet_id": packet["packet_id"],
                "path": packet_path.relative_to(staging).as_posix(), "sha256": sha256_file(packet_path),
                "page_path": page_path.relative_to(staging).as_posix(), "page_sha256": sha256_file(page_path),
            }
        _atomic_write_json(source, staging / "private/source.json")
        source_sha256 = sha256_file(staging / "private/source.json")
        preparation = {
            "schema_version": COMPONENT_REVIEW_PREPARATION_SCHEMA,
            "phase": "PRIMARY", "source_sha256": source_sha256,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cases": private_cases, "packets": packet_bindings,
            "assets": [
                {"path": f"primary/{assessor}/{asset}", "sha256": hashlib.sha256(data).hexdigest()}
                for assessor in ("assessor_a", "assessor_b")
                for asset, data in native_assets.items()
            ],
        }
        _atomic_write_json(preparation, staging / "private/primary_preparation.json")
        if target.exists():
            raise FileExistsError(f"component output appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"status": "PREPARED", "case_count": len(private_cases),
            "stream_case_count": len(source["selection"]["stream_case_ids"]),
            "challenge_case_count": len(source["selection"]["challenge_case_ids"])}


def reopen_component_review(folder: Path, answer_paths: list[Path]) -> dict:
    """Reopen each assessor's own primary answers as an untimed continuation."""
    from pferi.data.review_page import _component_resume_answers, render_component_review_page

    root = Path(folder).resolve()
    phase = _verified_component_phase(root, "primary")
    target = root / "continuation"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"component continuation already exists: {target}")
    paths = [Path(path).resolve() for path in answer_paths]
    if len(paths) != 2 or len(set(paths)) != 2:
        raise ValueError("component continuation requires two distinct original exports")
    sources = {}
    for path in paths:
        raw = path.read_bytes()
        record = json.loads(raw)
        assessor = record.get("assessor_id") if isinstance(record, dict) else None
        if assessor not in phase["packets"] or assessor in sources:
            raise ValueError("provide one assigned original export from each assessor")
        _component_resume_answers(record, phase["packets"][assessor])
        sources[assessor] = (path, raw, record)

    staging = Path(tempfile.mkdtemp(prefix=".continuation.", dir=root))
    try:
        (staging / "private").mkdir()
        deliveries = {}
        for assessor, (path, raw, record) in sources.items():
            original_name = f"answers_{assessor}.json"
            (staging / "private" / original_name).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            public = staging / assessor
            public.mkdir()
            shutil.copytree(root / "primary" / assessor / "images", public / "images")
            page = public / "index.html"
            page.write_text(render_component_review_page(
                phase["packets"][assessor], resume_answers=record, source_export_sha256=digest,
            ), encoding="utf-8")
            archive = staging / f"{assessor}.zip"
            _write_recovery_archive(public, archive)
            deliveries[assessor] = {
                "source_path": str(path), "source_export_path": f"private/{original_name}",
                "source_export_sha256": digest,
                "page_path": f"{assessor}/index.html", "page_sha256": sha256_file(page),
                "archive_path": archive.name, "archive_sha256": sha256_file(archive),
            }
        receipt = {
            "schema_version": "pferi.component_review_continuation_preparation.1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "primary_preparation_sha256": phase["preparation_sha256"],
            "timing_mode": "UNTIMED", "independent_first_pass": False,
            "annotation_cost_measured": False, "training_targets_created": False,
            "assessors": deliveries,
        }
        _atomic_write_json(receipt, staging / "private/preparation.json")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"component continuation appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"status": "PREPARED", "folder": str(target), "timing_mode": "UNTIMED"}


def prepare_component_audit(folder: Path) -> dict:
    """Prepare a separate exact-forward-region audit after a sealed primary pass."""
    from pferi.data.review_answers import (
        COMPONENT_FIELDS, _verified_component_collection, _verified_component_seal,
    )

    root = Path(folder).resolve()
    if (root / "audit").exists() or (root / "audit").is_symlink() or (root / "private/audit_preparation.json").exists():
        raise FileExistsError("component audit packets already exist")
    primary = _verified_component_phase(root, "primary")
    collection = _verified_component_collection(root, "primary")
    seal = _verified_component_seal(root, "primary")
    seal_sha256 = seal["seal_sha256"]
    if collection["collection"].get("budget_disposition") != "WITHIN_LIMIT":
        raise ValueError("primary independent-session budget was exceeded; audit is unavailable")
    if seal["seal"].get("budget_disposition") != "WITHIN_LIMIT":
        raise ValueError("primary joint-resolution budget was exceeded; audit is unavailable")
    remaining = {}
    for assessor in ("assessor_a", "assessor_b"):
        spent = collection["collection"]["assessors"][assessor]["session_wall_seconds"]
        if spent >= 1200:
            raise ValueError("no per-assessor time remains for component audit")
        remaining[assessor] = 1200 - spent

    source = primary["source"]
    prediction_by_id = {case["case_id"]: case for case in source["predictions"]["cases"]}
    observed = collection["answers"]
    audit_cases, asset_data = {}, {}
    for case in primary["preparation"]["cases"]:
        source_case_id, public_case_id = case["source_case_id"], case["case_id"]
        proposal = prediction_by_id[source_case_id]["forward"]
        mapped = proposal.get("mapped_prediction") if proposal.get("status") == "VALID" else None
        regions = {
            side: (mapped[side]["region_normalized"] if mapped is not None else None)
            for side in ("a", "b")
        }
        images = primary["packets"]["assessor_a"]["cases"]
        packet_case = next(item for item in images if item["case_id"] == public_case_id)
        if packet_case["images"] is not None:
            for side in ("a", "b"):
                asset = packet_case["images"][side]["asset"]
                asset_data[asset] = (root / "primary/assessor_a" / asset).read_bytes()
        audit_cases[public_case_id] = {
            "case_id": public_case_id, "images": packet_case["images"], "regions": regions,
            "previous": None, "technical_failure": packet_case["technical_failure"],
        }
        for assessor in ("assessor_a", "assessor_b"):
            judgment = observed[assessor].get(public_case_id)
            if judgment is not None:
                previous = {
                    "regions": judgment["regions"],
                    "components": {
                        field: judgment["components"][field]
                        for field in COMPONENT_FIELDS
                    },
                }
                audit_cases[public_case_id][assessor] = previous

    staging = Path(tempfile.mkdtemp(prefix=".component-audit.", dir=root))
    try:
        packet_bindings = {}
        for assessor in ("assessor_a", "assessor_b"):
            cases = []
            for case in primary["preparation"]["cases"]:
                item = audit_cases[case["case_id"]]
                cases.append({
                    "case_id": item["case_id"], "images": item["images"],
                    "regions": item["regions"], "previous": item.get(assessor),
                    "technical_failure": item["technical_failure"],
                })
            packet = _component_phase_packet(
                staging, "AUDIT", assessor, cases, asset_data, seal_sha256,
            )
            packet["time_limit_seconds"] = remaining[assessor]
            # Packet time is immutable and included in the page, so rerender after applying the balance.
            from pferi.data.review_page import _component_review_packet, render_component_review_page
            packet = _component_review_packet(packet)
            packet_path, page_path = _component_packet_files(staging, "AUDIT", assessor)
            _atomic_write_json(packet, packet_path)
            page_path.write_text(render_component_review_page(packet), encoding="utf-8")
            packet_bindings[assessor] = {
                "packet_id": packet["packet_id"],
                "path": packet_path.relative_to(staging).as_posix(), "sha256": sha256_file(packet_path),
                "page_path": page_path.relative_to(staging).as_posix(), "page_sha256": sha256_file(page_path),
                "time_limit_seconds": remaining[assessor],
            }
        preparation = {
            "schema_version": COMPONENT_REVIEW_PREPARATION_SCHEMA,
            "phase": "AUDIT", "source_sha256": source["source_sha256"],
            "primary_preparation_sha256": primary["preparation_sha256"],
            "primary_collection_sha256": collection["collection_sha256"],
            "primary_seal_sha256": seal_sha256,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cases": primary["preparation"]["cases"], "packets": packet_bindings,
            "assets": [
                {"path": f"audit/{assessor}/{asset}", "sha256": hashlib.sha256(data).hexdigest()}
                for assessor in ("assessor_a", "assessor_b")
                for asset, data in asset_data.items()
            ],
        }
        _atomic_write_json(preparation, staging / "audit_preparation.json")
        os.replace(staging / "audit", root / "audit")
        os.replace(staging / "audit_preparation.json", root / "private/audit_preparation.json")
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"status": "PREPARED", "case_count": len(audit_cases),
            "time_limit_seconds": remaining}


def run_reference_witness_step(stage, config_path, input_folder, output_directory):
    """Supervise one fresh preparation step; retain failures without resampling."""
    import sys
    import time
    from pferi.component_check_run import _bounded_process, _folder_bytes
    from pferi.risk_preparation import _canonical_hash, _git_commit

    if stage not in {"nomination", "regions", "review"}:
        raise ValueError("unsupported witness preparation stage")
    root = Path(__file__).resolve().parents[3]
    config_path, input_folder = Path(config_path).resolve(strict=True), Path(input_folder).resolve(strict=True)
    paths = load_config(config_path)["paths"]
    output = _check_output_path(Path(output_directory), {
        "repository_root": root,
        "image_root": _resource_path(root, paths["image_root"], "image_root"),
        "model_cache": _resource_path(root, paths["model_cache"], "model_cache") if paths.get("model_cache") else None,
    })
    inputs = {"resources_config": {"path": str(config_path), "sha256": sha256_file(config_path)}}
    names = {"nomination": ("plan.json", "run.json"), "regions": ("nomination.json", "report.json"),
             "review": ("collection.json", "exports/assessor_a.json", "exports/assessor_b.json")}[stage]
    for name in names:
        path = input_folder / name
        inputs[name] = {"path": str(path), "sha256": sha256_file(path)}
    if stage == "regions":
        path = input_folder.parent / "run.json"
        inputs["nomination_run"] = {"path": str(path), "sha256": sha256_file(path)}
    implementations = {name: sha256_file(root / name) for name in (
        *IMPLEMENTATION_FILES, "src/pferi/component_check_run.py", "src/pferi/risk_preparation.py",
        "src/pferi/data/risk.py", "src/pferi/data/review_answers.py", "src/pferi/io.py",
    )}
    limit = (10 if stage == "nomination" else 64) * 1024**2
    receipt = {
        "schema_version": "pferi.reference_witness_run.1", "pipeline_version": "pferi.reference_witness.1",
        "stage": stage, "status": "RUNNING", "supervisor_pid": os.getpid(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": _git_commit(root),
        "input_folder": str(input_folder), "output_directory": str(output),
        "input_manifest": inputs, "input_manifest_sha256": _canonical_hash(inputs),
        "config_sha256": inputs["resources_config"]["sha256"],
        "implementation_bindings": implementations, "implementation_sha256": _canonical_hash(implementations),
        "limits": {"elapsed_seconds": 120, "observed_rss_bytes": 1024**3, "output_bytes": limit},
        "model_calls": 0, "scientific_status": "NOT_EVALUATED", "training_run_admitted": False,
    }
    output.mkdir(parents=True)
    log_folder = output / "supervisor"
    log_folder.mkdir()
    _atomic_write_json(receipt, output / "run.json")
    command_name, input_argument = {"nomination": ("witness-nominate", "--plan"),
                                    "regions": ("witness-regions", "--nomination"),
                                    "review": ("witness-review", "--collection")}[stage]
    command = [sys.executable, str(root / "scripts/prepare_review.py"), command_name,
               "--config", str(config_path), input_argument,
               str(input_folder), "--output", str(output / stage), "--worker"]
    start = time.monotonic()
    try:
        receipt["resources"] = _bounded_process(command, log_folder, 120, rss_limit=1024**3, output_limit=limit)
        receipt["artifacts_sha256"] = {
            str(path.relative_to(output)): sha256_file(path)
            for path in sorted((output / stage).rglob("*")) if path.is_file()
        }
        receipt["status"] = "COMPLETED"
        _atomic_write_json(receipt, output / "run.json")
        if _folder_bytes(output) > limit:
            raise OSError("witness output including its completion receipt exceeded byte limit")
        if time.monotonic() - start > 120:
            raise TimeoutError("witness completion including artifact hashing exceeded 120 seconds")
    except BaseException as error:
        receipt.update(status="FAILED", first_failure={"type": type(error).__name__, "message": str(error)},
                       elapsed_seconds=time.monotonic() - start)
        _atomic_write_json(receipt, output / "run.json")
        raise
    return receipt


def reference_witness_worker(stage, config_path, input_folder, output_directory):
    """Require the active supervisor before the CLI performs bounded image work."""
    from pferi.risk_preparation import _assert_manifest_current

    output = Path(output_directory).resolve()
    run = _read_json(output.parent / "run.json")
    if (run.get("schema_version") != "pferi.reference_witness_run.1" or run.get("status") != "RUNNING"
            or run.get("stage") != stage or os.getppid() != run.get("supervisor_pid")
            or output != Path(run["output_directory"]) / stage
            or str(Path(input_folder).resolve()) != run["input_folder"]
            or str(Path(config_path).resolve()) != run["input_manifest"]["resources_config"]["path"]):
        raise ValueError("witness worker requires its active parent supervisor and bound inputs")
    _assert_manifest_current(run["input_manifest"])
    operation = {"nomination": nominate_reference_witnesses, "regions": prepare_reference_witness_regions,
                 "review": prepare_witness_review}[stage]
    report = operation(config_path, input_folder, output)
    _assert_manifest_current(run["input_manifest"])
    return report


def prepare_reference_witness_regions(config_path, nomination_folder, output_directory):
    """Give each proposer one endpoint per pair; no pair or reference labels."""
    from pferi.data.review_page import render_witness_region_page
    from pferi.risk_preparation import _assert_manifest_current, _canonical_hash

    folder = Path(nomination_folder).resolve(strict=True)
    run = _read_json(folder.parent / "run.json")
    if (run.get("schema_version") != "pferi.reference_witness_run.1"
            or run.get("stage") != "nomination" or run.get("status") != "COMPLETED"
            or folder != Path(run["output_directory"]) / "nomination"):
        raise ValueError("region preparation requires a completed bounded nomination")
    for name in ("nomination.json", "report.json"):
        if sha256_file(folder / name) != run["artifacts_sha256"].get(f"nomination/{name}"):
            raise ValueError(f"witness nomination artifact changed: {name}")
    nomination = _read_json(folder / "nomination.json")
    provenance = nomination["provenance"]
    if nomination.get("schema_version") != REFERENCE_WITNESS_NOMINATION_SCHEMA:
        raise ValueError("unsupported witness nomination schema")
    if provenance["current_config"] != {"path": str(Path(config_path).resolve()), "sha256": sha256_file(Path(config_path))}:
        raise ValueError("region preparation config differs from nomination")
    bindings = {**provenance["current_raw_input_bindings"], "config": provenance["current_config"],
                "plan": {key: provenance["frozen_plan"][key] for key in ("path", "sha256")},
                "plan_run": {"path": provenance["frozen_plan"]["run_path"], "sha256": provenance["frozen_plan"]["run_sha256"]}}
    bindings.update({f"review_{i}": {key: source[key] for key in ("path", "sha256")}
                     for i, source in enumerate(nomination["exclusions"]["prepared_inputs"])})
    bindings.update({name: {"path": str(path), "sha256": sha256_file(path)} for name, path in (
        ("nomination", folder / "nomination.json"), ("nomination_report", folder / "report.json"),
        ("nomination_run", folder.parent / "run.json"),
    )})
    _assert_manifest_current(bindings)
    plan = _read_json(Path(provenance["frozen_plan"]["path"]))
    root, image_root = Path(__file__).resolve().parents[3], Path(plan["image_root"])
    target = _check_output_path(Path(output_directory), {
        "repository_root": root, "image_root": image_root,
        "model_cache": Path(plan["model_cache"]) if plan.get("model_cache") else None,
    })
    if not nomination["selected_cases"]:
        raise ValueError("nomination has no images; no assessor packet can be prepared")
    randomizer = random.SystemRandom()
    assignments = {"assessor_a": [], "assessor_b": []}
    for case in nomination["selected_cases"]:
        roles = ["a", "b"]
        randomizer.shuffle(roles)
        for assessor_id, role in zip(assignments, roles):
            assignments[assessor_id].append((case["pair_id"], role, case["images"][role]))
    mappings, packet_ids = {}, {}
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        for assessor_id, images in assignments.items():
            randomizer.shuffle(images)
            packet = {"schema_version": "pferi.witness_region_packet.1", "packet_id": secrets.token_hex(16),
                      "assessor_id": assessor_id, "rubric_version": RUBRIC_VERSION,
                      "input_condition": INPUT_CONDITION, "time_limit_minutes": 45, "images": []}
            packet_ids[assessor_id] = packet["packet_id"]
            assessor = staging / assessor_id
            (assessor / "images").mkdir(parents=True)
            for pair_id, role, snapshot in images:
                identifier = snapshot["image_id"]
                source = plan["images"][identifier]
                binding, pixels = _crop_image(image_root / source_path(source["source_path"]), source["mask_text"])
                for actual, expected in (("source_image_sha256", "source_image_sha256"),
                                         ("source_mask_rle_sha256", "mask_sha256"),
                                         ("native_size", "native_size"),
                                         ("bbox_xyxy_exclusive", "bbox_xyxy_exclusive")):
                    if binding[actual] != snapshot[expected]:
                        raise ValueError(f"selected witness input changed: {identifier} {actual}")
                item_id, asset = secrets.token_hex(16), f"images/{secrets.token_hex(16)}.png"
                data = _clean_png_bytes(pixels)
                (assessor / asset).write_bytes(data)
                packet["images"].append({"item_id": item_id, "asset": asset,
                                         "width": int(pixels.shape[1]), "height": int(pixels.shape[0])})
                mappings[item_id] = {"assessor_id": assessor_id, "image_id": identifier,
                                     "pair_id": pair_id, "canonical_role": role,
                                     "binding": binding, "asset_sha256": hashlib.sha256(data).hexdigest()}
            _atomic_write_json(packet, assessor / "packet.json")
            (assessor / "index.html").write_text(render_witness_region_page(packet), encoding="utf-8")
        private = staging / "private"
        private.mkdir()
        parent_receipt = _read_json(Path(output_directory).parent / "run.json")
        receipt = {"schema_version": "pferi.witness_region_preparation.1", "status": "PREPARED",
                   "phase": "IMAGE_REGION_PROPOSAL", "scientific_status": "NOT_EVALUATED",
                   "training_targets_created": 0, "model_calls": 0,
                   "nomination": bindings["nomination"], "nomination_run": bindings["nomination_run"],
                   "image_count": len(mappings), "pair_count": len(nomination["selected_cases"]),
                   "packet_ids": packet_ids, "image_bindings": mappings,
                   "input_manifest_sha256": _canonical_hash(bindings), "input_manifest": bindings,
                   "pipeline_version": parent_receipt["pipeline_version"],
                   "generated_at_utc": parent_receipt["generated_at_utc"], "git_commit": parent_receipt["git_commit"],
                   "config_sha256": parent_receipt["config_sha256"],
                   "implementation_sha256": parent_receipt["implementation_sha256"]}
        _atomic_write_json(receipt, private / "preparation.json")
        _assert_manifest_current(bindings)
        if target.exists():
            raise FileExistsError(f"witness region output appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


def prepare_witness_review(config_path, collection_folder, output_directory):
    """Prepare blinded independent review of the exact sealed human regions."""
    from pferi.data.review_answers import load_witness_region_collection
    from pferi.data.review_page import render_witness_review_page

    collection_folder = Path(collection_folder).resolve(strict=True)
    collection = load_witness_region_collection(collection_folder)
    collection_path = collection_folder / "collection.json"
    collection_hash = sha256_file(collection_path)
    if not collection["eligible_for_further_review"]:
        raise ValueError("the original individual allowance is exhausted; no fresh budget is admitted")
    if sha256_file(Path(config_path)) != collection["config_sha256"]:
        raise ValueError("review resource configuration differs from the sealed source")
    root = Path(__file__).resolve().parents[3]
    paths = load_config(Path(config_path))["paths"]
    target = _check_output_path(Path(output_directory), {
        "repository_root": root, "image_root": _resource_path(root, paths["image_root"], "image_root"),
        "model_cache": _resource_path(root, paths["model_cache"], "model_cache") if paths.get("model_cache") else None,
    })
    records = collection["records"]
    by_pair = defaultdict(dict)
    for record in records:
        by_pair[record["pair_id"]][record["canonical_role"]] = record
    if any(set(pair) != {"a", "b"} for pair in by_pair.values()) or len(records) != 2 * len(by_pair):
        raise ValueError("sealed collection does not cover every nominated pair endpoint exactly once")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    randomizer, packets = random.SystemRandom(), {}
    try:
        for assessor_id, timing in collection["assessors"].items():
            packet = {"schema_version": "pferi.witness_review_packet.1", "packet_id": secrets.token_hex(16),
                      "assessor_id": assessor_id, "collection_sha256": collection_hash,
                      "previous_seconds": timing["total_assessor_seconds"],
                      "time_limit_seconds": timing["remaining_budget_seconds"], "images": [], "cases": []}
            directory = staging / assessor_id
            (directory / "images").mkdir(parents=True)
            display_images, image_map, case_map = {}, {}, {}
            ordered = list(records)
            randomizer.shuffle(ordered)
            for record in ordered:
                source_asset = Path(collection["preparation_folder"]) / record["source_asset"]["path"]
                data = source_asset.read_bytes()
                if hashlib.sha256(data).hexdigest() != record["source_asset"]["sha256"]:
                    raise ValueError("frozen source pixels changed during review preparation")
                item_id, asset = secrets.token_hex(16), f"images/{secrets.token_hex(16)}.png"
                (directory / asset).write_bytes(data)
                packet["images"].append({"item_id": item_id, "asset": asset,
                                         "width": record["source_asset"]["width"],
                                         "height": record["source_asset"]["height"],
                                         "region": record["region"] if record["usable_for_review"] else None})
                image_map[item_id] = {"collection_item_id": record["item_id"],
                                      "pair_id": record["pair_id"], "canonical_role": record["canonical_role"],
                                      "source_asset": record["source_asset"],
                                      "proposal_available": record["usable_for_review"]}
                display_images[record["item_id"]] = item_id
            ordered_pairs = sorted(by_pair)
            randomizer.shuffle(ordered_pairs)
            for pair_id in ordered_pairs:
                roles = ["a", "b"]
                randomizer.shuffle(roles)
                case_id = secrets.token_hex(16)
                packet["cases"].append({"case_id": case_id,
                                        "image_a": display_images[by_pair[pair_id][roles[0]]["item_id"]],
                                        "image_b": display_images[by_pair[pair_id][roles[1]]["item_id"]]})
                case_map[case_id] = {"pair_id": pair_id, "display_a": roles[0], "display_b": roles[1]}
            _atomic_write_json(packet, directory / "packet.json")
            (directory / "index.html").write_text(render_witness_review_page(packet), encoding="utf-8")
            packets[assessor_id] = {"packet_id": packet["packet_id"], "image_map": image_map,
                                    "case_map": case_map, "previous_seconds": packet["previous_seconds"],
                                    "time_limit_seconds": packet["time_limit_seconds"]}
        if load_witness_region_collection(collection_folder) != collection or sha256_file(collection_path) != collection_hash:
            raise ValueError("sealed collection changed during review preparation")
        parent = _read_json(Path(output_directory).parent / "run.json")
        receipt = {"schema_version": "pferi.witness_review_preparation.1", "status": "PREPARED",
                   "phase": "INDEPENDENT_IMAGE_THEN_PAIR_REVIEW", "collection": {"path": str(collection_path), "sha256": collection_hash},
                   "pipeline_version": parent["pipeline_version"], "git_commit": parent["git_commit"],
                   "generated_at_utc": parent["generated_at_utc"], "config_sha256": parent["config_sha256"],
                   "input_manifest_sha256": parent["input_manifest_sha256"],
                   "implementation_sha256": parent["implementation_sha256"],
                   "packets": packets, "image_count": len(records), "pair_count": len(by_pair),
                   "peer_answers_included": False, "model_calls": 0, "training_targets_created": 0,
                   "anatomical_reference_status": "AWAITING_INDEPENDENT_REVIEW"}
        (staging / "private").mkdir()
        _atomic_write_json(receipt, staging / "private/preparation.json")
        if target.exists():
            raise FileExistsError(f"review output appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt
