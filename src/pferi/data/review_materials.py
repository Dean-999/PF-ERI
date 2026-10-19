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
    measurability = protocol == MEASURABILITY_PROTOCOL
    rng = random.Random(MEASURABILITY_SEED if measurability else SEED)
    selected_cases, gaps = [], []
    used_identities, used_images, used_groups = set(), set(), set()
    for source in sorted(SOURCES):
        source_rows = [row for row in rows if row["source"] == source]
        repetitions = (1, 2) if measurability else (1,)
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
