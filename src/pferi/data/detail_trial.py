"""Prepare bounded, blinded relative-detail trial materials without a model."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import secrets
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, __version__ as PILLOW_VERSION

from pferi.data.core import sha256_file
from pferi.data.inventory import _is_unknown
from pferi.data.review_materials import (
    INPUT_CONDITION,
    SOURCES,
    _CropFailure,
    _check_output_path,
    _clean_png_bytes,
    _crop_image,
    _exposure_ids,
    _load_context,
    _parse_json,
)
from pferi.io import _atomic_write_json


SEED = 20261019
BLUR_RADIUS = 2.0
RUBRIC_VERSION = "pferi.relative_detail.1"
PREPARATION_SCHEMA = "pferi.detail_trial_preparation.1"
PACKET_SCHEMA = "pferi.detail_trial_packet.1"
LEARNING_SCHEMA = "pferi.learning.1"
IMPLEMENTATION_FILES = (
    "src/pferi/data/detail_trial.py",
    "src/pferi/data/review_materials.py",
    "src/pferi/data/core.py",
    "src/pferi/data/inventory.py",
    "src/pferi/mask_qa/qa.py",
    "src/pferi/matcher.py",
    "src/pferi/io.py",
    "src/pferi/data/review_page.py",
)


def _learning_binding(path: Path) -> tuple[dict, set[str]]:
    path = Path(path).resolve()
    if not path.exists():
        return {"path": str(path), "status": "ABSENT", "sha256": None}, set()
    data = path.read_bytes()
    record = _parse_json(data, path)
    if record.get("schema_version") != LEARNING_SCHEMA:
        raise ValueError(f"qualification learning record must use schema {LEARNING_SCHEMA!r}")
    cases = record.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"{path}: cases must be a list")
    image_ids = set()
    for index, case in enumerate(cases):
        images = case.get("images") if isinstance(case, dict) else None
        if not isinstance(images, dict) or not images:
            raise ValueError(f"{path}: cases[{index}].images must be a nonempty object")
        for role, image in images.items():
            image_id_value = image.get("image_id") if isinstance(image, dict) else None
            if not isinstance(role, str) or not isinstance(image_id_value, str) or _is_unknown(image_id_value):
                raise ValueError(f"{path}: cases[{index}].images contains an invalid image_id")
            image_ids.add(image_id_value)
    return {"path": str(path), "status": "PRESENT", "sha256": hashlib.sha256(data).hexdigest()}, image_ids


def _eligible_rows(
    context: dict, qualification_image_ids: set[str], exposure_image_ids: set[str],
) -> list[dict]:
    return [
        row for row in context["inventory"]["images"]
        if row["file_available"]
        and row["mask_present"]
        and not _is_unknown(row["encounter_id"])
        and row["individual_id"] in context["recorded_identity_ids"]
        and row["image_id"] not in exposure_image_ids
        and row["image_id"] not in context["closed_image_ids"]
        and row["image_id"] not in qualification_image_ids
    ]


def _select_images(rows: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    selected, identities, images, groups = [], set(), set(), set()
    for source in SOURCES:
        candidates = sorted((row for row in rows if row["source"] == source), key=lambda row: row["image_id"])
        rng.shuffle(candidates)
        for row in candidates:
            group = (row["source"], row["encounter_id"])
            if row["individual_id"] in identities or row["image_id"] in images or group in groups:
                continue
            selected.append({
                "selection_id": secrets.token_hex(16),
                "source": row["source"],
                "encounter_id": row["encounter_id"],
                "individual_id": row["individual_id"],
                "image_id": row["image_id"],
                "source_path": row["source_path"],
                "source_mask_rle_sha256": None,
                "source_image_sha256": None,
                "source_binding": None,
                "technical_failure": None,
            })
            identities.add(row["individual_id"])
            images.add(row["image_id"])
            groups.add(group)
            break
        else:
            raise ValueError(f"cannot select a fresh {source} detail-trial image with an unused identity and encounter")
    if len(selected) != len(SOURCES):
        raise AssertionError("detail-trial selection violated its fixed three-image design")
    return selected


def _check_detail_output(output: Path, context: dict) -> Path:
    target = _check_output_path(Path(output), context)
    protected = [context["image_root"], context["repository_root"] / "local_data/history"]
    if context["model_cache"] is not None:
        protected.append(context["model_cache"])
    for root in protected:
        if target in root.parents:
            raise ValueError(f"detail-trial output folder may not contain protected input tree {root}")
    return target


def _implementation_bindings(repository_root: Path) -> dict[str, str]:
    return {
        path: sha256_file(repository_root / path)
        for path in IMPLEMENTATION_FILES
    }


def _packet_for_assessor(assessor_id: str, selected: list[dict]) -> tuple[dict, dict]:
    assessor_number = 0 if assessor_id == "assessor_a" else 1
    rng = random.Random(SEED + assessor_number + 1)
    delivered = [item for item in selected if item["technical_failure"] is None]
    rng.shuffle(delivered)
    packet_cases, case_mapping, comparison_mapping, asset_mapping = [], {}, {}, {}
    assets = {}
    for item in delivered:
        case_id = secrets.token_hex(16)
        original_name, blur_name, sham_name = (f"{secrets.token_hex(16)}.png" for _ in range(3))
        original_bytes = item["original_png"]
        blur_bytes = item["blur_png"]
        assets[original_name] = original_bytes
        assets[blur_name] = blur_bytes
        assets[sham_name] = original_bytes
        width, height = item["crop_size"]
        original_info = {"asset": f"images/{original_name}", "width": width, "height": height}
        variants = {
            "GAUSSIAN_BLUR": {"asset": f"images/{blur_name}", "width": width, "height": height},
            "SHAM": {"asset": f"images/{sham_name}", "width": width, "height": height},
        }
        conditions = ["GAUSSIAN_BLUR", "SHAM"]
        rng.shuffle(conditions)
        comparisons, private_comparisons = [], {}
        for condition in conditions:
            comparison_id = secrets.token_hex(16)
            original_side = rng.choice(("a", "b"))
            modified_side = "b" if original_side == "a" else "a"
            comparisons.append({
                "comparison_id": comparison_id,
                "images": {
                    original_side: original_info,
                    modified_side: variants[condition],
                },
            })
            private_comparisons[comparison_id] = {
                "condition": condition,
                "original_side": original_side,
            }
        packet_cases.append({
            "case_id": case_id,
            "context": original_info,
            "comparisons": comparisons,
        })
        case_mapping[case_id] = item["selection_id"]
        comparison_mapping[case_id] = private_comparisons
        asset_mapping[case_id] = {
            "original": original_name,
            "gaussian_blur": blur_name,
            "sham": sham_name,
        }

    packet = {
        "schema_version": PACKET_SCHEMA,
        "packet_id": secrets.token_hex(16),
        "assessor_id": assessor_id,
        "rubric_version": RUBRIC_VERSION,
        "input_condition": INPUT_CONDITION,
        "time_limit_minutes": 10,
        "cases": packet_cases,
    }
    return packet, {
        "assets": assets,
        "case_mapping": case_mapping,
        "comparison_mapping": comparison_mapping,
        "asset_mapping": asset_mapping,
    }


def prepare_detail_trial(
    config_path: Path,
    output: Path,
    *,
    qualification_path: Path | None = None,
) -> dict:
    """Prepare three blinded, model-free relative-detail stimulus cases."""
    from pferi.data.review_page import render_detail_trial_page
    from pferi.data.review_materials import _read_json

    context = _load_context(Path(config_path))
    target = _check_detail_output(Path(output), context)
    qualification_file = (
        Path(qualification_path).resolve() if qualification_path is not None else
        context["repository_root"] / "local_data/learning/qualification/private/learning.json"
    )
    qualification_binding, qualification_image_ids = _learning_binding(qualification_file)
    # _load_context already validated these exact bytes and their identity mapping.
    exposure_image_ids = set(json.loads(context["exposure_snapshot_bytes"])["image_ids"])
    selected = _select_images(_eligible_rows(context, qualification_image_ids, exposure_image_ids))
    protocol_path = context["repository_root"] / "prd/pferi.md"
    protocol_bytes = protocol_path.read_bytes()
    protocol_binding = {
        "path": str(protocol_path.resolve()),
        "snapshot_path": "private/protocol.txt",
        "sha256": hashlib.sha256(protocol_bytes).hexdigest(),
    }

    provider_by_image = context["provider_rows"]
    for item in selected:
        mask_text = provider_by_image[item["image_id"]]["mask"]
        item["source_mask_rle_sha256"] = hashlib.sha256(mask_text.encode("utf-8")).hexdigest()
        try:
            binding, crop = _crop_image(context["image_root"] / item["source_path"], mask_text)
        except _CropFailure as error:
            item["source_image_sha256"] = error.source_image_sha256
            item["technical_failure"] = {
                "stage": error.stage,
                "reason": str(error),
                "source_image_sha256": error.source_image_sha256,
            }
            continue
        blur = np.asarray(
            Image.fromarray(crop, mode="RGB").filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS)),
            dtype=np.uint8,
        ).copy()
        item["source_image_sha256"] = binding["source_image_sha256"]
        item["source_binding"] = binding
        item["crop_size"] = (crop.shape[1], crop.shape[0])
        item["crop_rgb_sha256"] = binding["crop_rgb_sha256"]
        item["blur_rgb_sha256"] = hashlib.sha256(blur.tobytes()).hexdigest()
        item["original_png"] = _clean_png_bytes(crop)
        item["blur_png"] = _clean_png_bytes(blur)

    git_commit = subprocess.run(
        ["git", "-C", str(context["repository_root"]), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    manifest = {
        "schema_version": PREPARATION_SCHEMA,
        "method_version": "pferi.detail_trial_materials.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "implementation_files": _implementation_bindings(context["repository_root"]),
        "python_version": platform.python_version(),
        "image_library": "Pillow",
        "pillow_version": PILLOW_VERSION,
        "seed": SEED,
        "blur_radius_native_pixels": BLUR_RADIUS,
        "formal_evaluation": False,
        "use_status": "DEVELOPMENT_USE_ONLY",
        "input_condition": INPUT_CONDITION,
        "rubric_version": RUBRIC_VERSION,
        "time_limit_minutes": 10,
        "inputs": {
            **context["inputs"],
            "qualification_learning": qualification_binding,
            "protocol": protocol_binding,
        },
        "exposure_snapshot": {"path": "private/exposure.json", "sha256": None},
        "selected_cases": [
            {
                key: value for key, value in item.items()
                if key not in {"original_png", "blur_png"}
            }
            for item in selected
        ],
        "packets": {},
        "status": "PREPARED",
    }

    packet_data = {}
    for assessor_id in ("assessor_a", "assessor_b"):
        packet, private = _packet_for_assessor(assessor_id, selected)
        packet_data[assessor_id] = {"packet": packet, **private}

    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=parent))
    try:
        private_dir = staging / "private"
        private_dir.mkdir()
        (private_dir / "protocol.txt").write_bytes(protocol_bytes)
        exposure_snapshot = private_dir / "exposure.json"
        exposure_snapshot.write_bytes(context["exposure_snapshot_bytes"])
        manifest["exposure_snapshot"]["sha256"] = sha256_file(exposure_snapshot)
        for assessor_id, data in packet_data.items():
            assessor_dir = staging / assessor_id
            image_dir = assessor_dir / "images"
            image_dir.mkdir(parents=True)
            packet_path = assessor_dir / "packet.json"
            _atomic_write_json(data["packet"], packet_path)
            public_packet = _read_json(packet_path)
            html = render_detail_trial_page(public_packet)
            (assessor_dir / "index.html").write_text(html, encoding="utf-8", newline="")
            asset_records = []
            for name, payload in data["assets"].items():
                asset_path = image_dir / name
                asset_path.write_bytes(payload)
                asset_records.append({
                    "path": f"{assessor_id}/images/{name}",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                })
            archive_path = staging / f"{assessor_id}.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for file_path in sorted(path for path in assessor_dir.rglob("*") if path.is_file()):
                    relative = file_path.relative_to(assessor_dir).as_posix()
                    info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, file_path.read_bytes())
            manifest["packets"][assessor_id] = {
                "path": f"{assessor_id}/packet.json",
                "sha256": sha256_file(packet_path),
                "page_path": f"{assessor_id}/index.html",
                "page_sha256": sha256_file(assessor_dir / "index.html"),
                "archive_path": f"{assessor_id}.zip",
                "archive_sha256": sha256_file(archive_path),
                "assets": sorted(asset_records, key=lambda item: item["path"]),
                "case_mapping": data["case_mapping"],
                "comparison_mapping": data["comparison_mapping"],
                "asset_mapping": data["asset_mapping"],
            }
        _atomic_write_json(manifest, private_dir / "preparation.json")
        if target.exists():
            raise FileExistsError(f"detail-trial output folder appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return _read_json(target / "private/preparation.json")


def _manifest_context(folder: Path, manifest: dict) -> tuple[dict, set[str], set[str], set[str]]:
    if manifest.get("schema_version") != PREPARATION_SCHEMA:
        raise ValueError(f"preparation manifest must use schema {PREPARATION_SCHEMA!r}")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("preparation manifest is missing input bindings")
    config_binding = inputs.get("resources_config")
    if not isinstance(config_binding, dict) or set(config_binding) != {"path", "sha256"}:
        raise ValueError("preparation manifest is missing its resources_config binding")
    config_path = Path(config_binding["path"])
    if not config_path.is_absolute():
        raise ValueError("preparation resources_config path must be absolute")
    context = _load_context(config_path)
    if context["inputs"].get("resources_config") != config_binding:
        raise ValueError("preparation resource configuration changed")
    for name in ("metadata_csv", "closed_input"):
        expected = inputs.get(name)
        actual = context["inputs"].get(name)
        if not isinstance(expected, dict) or actual != expected:
            raise ValueError(f"preparation {name} binding changed")
    exposure_binding = inputs.get("exposure")
    if not isinstance(exposure_binding, dict) or set(exposure_binding) != {"path", "sha256"}:
        raise ValueError("preparation manifest is missing its exposure source binding")
    qualification = inputs.get("qualification_learning")
    if not isinstance(qualification, dict) or set(qualification) != {"path", "status", "sha256"}:
        raise ValueError("preparation manifest is missing its qualification learning binding")
    current_qualification, qualification_image_ids = _learning_binding(Path(qualification["path"]))
    if current_qualification != qualification:
        raise ValueError("qualification learning record changed after preparation")
    protocol = inputs.get("protocol")
    if not isinstance(protocol, dict) or set(protocol) != {"path", "snapshot_path", "sha256"}:
        raise ValueError("preparation manifest is missing its frozen protocol binding")
    expected_protocol_path = (context["repository_root"] / "prd/pferi.md").resolve()
    if protocol["path"] != str(expected_protocol_path) or protocol["snapshot_path"] != "private/protocol.txt":
        raise ValueError("preparation protocol binding is unsupported")
    protocol_snapshot = (folder / protocol["snapshot_path"]).read_bytes()
    if hashlib.sha256(protocol_snapshot).hexdigest() != protocol["sha256"]:
        raise ValueError("frozen protocol snapshot changed")
    snapshot = manifest.get("exposure_snapshot")
    if not isinstance(snapshot, dict) or set(snapshot) != {"path", "sha256"}:
        raise ValueError("preparation manifest is missing its exposure snapshot binding")
    if snapshot["path"] != "private/exposure.json":
        raise ValueError("preparation exposure snapshot path is unsupported")
    snapshot_path = folder / snapshot["path"]
    snapshot_bytes = snapshot_path.read_bytes()
    if hashlib.sha256(snapshot_bytes).hexdigest() != snapshot["sha256"]:
        raise ValueError("preparation exposure snapshot changed")
    exposure_image_ids, exposure_identity_ids = _exposure_ids(snapshot_path, snapshot_bytes)
    if exposure_binding["path"] != context["inputs"]["exposure"]["path"] or exposure_binding["sha256"] != snapshot["sha256"]:
        raise ValueError("preparation exposure snapshot binding changed")
    return context, qualification_image_ids, exposure_image_ids, exposure_identity_ids


def _asset_path(folder: Path, assessor_id: str, asset: str) -> Path:
    if not isinstance(asset, str) or not asset.startswith("images/"):
        raise ValueError("packet asset path is unsupported")
    relative = Path(asset)
    if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 2:
        raise ValueError("packet asset path is unsupported")
    path = (folder / assessor_id / relative).resolve()
    if path.parent != (folder / assessor_id / "images").resolve():
        raise ValueError("packet asset escaped its assessor folder")
    return path


def _load_rgb(path: Path, info: dict) -> np.ndarray:
    try:
        with Image.open(path) as image:
            if image.mode != "RGB" or image.info:
                raise ValueError(f"asset must be metadata-free RGB PNG: {path}")
            image_format = image.format
            image.load()
            pixels = np.asarray(image)
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot decode detail-trial asset {path}: {error}") from error
    if image_format != "PNG" or pixels.shape != (info["height"], info["width"], 3):
        raise ValueError(f"detail-trial asset dimensions or format changed: {path}")
    return np.array(pixels, dtype=np.uint8, copy=True)


def _inspect_detail_trial(folder: Path) -> tuple[dict, dict]:
    from pferi.data.review_materials import _read_json
    from pferi.data.review_page import render_detail_trial_page

    root = Path(folder).resolve()
    manifest = _read_json(root / "private/preparation.json")
    context, qualification_image_ids, exposure_image_ids, exposure_identity_ids = _manifest_context(root, manifest)
    if manifest.get("status") != "PREPARED" or manifest.get("use_status") != "DEVELOPMENT_USE_ONLY":
        raise ValueError("detail-trial preparation status is unsupported")
    expected_contract = {
        "method_version": "pferi.detail_trial_materials.1", "seed": SEED,
        "input_condition": INPUT_CONDITION, "rubric_version": RUBRIC_VERSION,
        "time_limit_minutes": 10, "blur_radius_native_pixels": BLUR_RADIUS,
        "formal_evaluation": False,
    }
    for field, expected in expected_contract.items():
        if manifest.get(field) != expected or type(manifest.get(field)) is not type(expected):
            raise ValueError(f"unsupported detail-trial contract field: {field}")
    if manifest.get("implementation_files") != _implementation_bindings(context["repository_root"]):
        raise ValueError("detail-trial implementation files changed after preparation")

    provider_by_image = context["provider_rows"]
    selected = manifest.get("selected_cases")
    if not isinstance(selected, list) or len(selected) != len(SOURCES):
        raise ValueError("detail-trial manifest must retain exactly three selected images")
    selection_by_id = {}
    inventory_by_image = {row["image_id"]: row for row in context["inventory"]["images"]}
    for item in selected:
        selection_id = item.get("selection_id") if isinstance(item, dict) else None
        if not isinstance(selection_id, str) or selection_id in selection_by_id:
            raise ValueError("detail-trial selection IDs are invalid or duplicated")
        row = inventory_by_image.get(item.get("image_id"))
        if row is None or any(item.get(key) != row[key] for key in ("source", "encounter_id", "individual_id", "source_path")):
            raise ValueError(f"selected metadata binding changed for {item.get('image_id')!r}")
        if row["individual_id"] not in context["recorded_identity_ids"]:
            raise ValueError(f"selected identity is no longer in recorded exposure: {item['individual_id']!r}")
        if row["individual_id"] not in exposure_identity_ids:
            raise ValueError(f"selected identity was not in the bound exposure snapshot: {item['individual_id']!r}")
        if item["image_id"] in exposure_image_ids:
            raise ValueError(f"selected image was already in the bound exposure snapshot: {item['image_id']!r}")
        provider = provider_by_image[item["image_id"]]
        mask_hash = hashlib.sha256(provider["mask"].encode("utf-8")).hexdigest()
        if item.get("source_mask_rle_sha256") != mask_hash:
            raise ValueError(f"selected source mask changed for {item['image_id']!r}")
        if item["image_id"] in context["closed_image_ids"]:
            raise ValueError(f"selected image is now in the closed comparison input: {item['image_id']!r}")
        if item["image_id"] in qualification_image_ids:
            raise ValueError(f"selected image is now in qualification learning: {item['image_id']!r}")
        selection_by_id[selection_id] = item

        image_path = context["image_root"] / item["source_path"]
        try:
            binding, _ = _crop_image(image_path, provider["mask"])
        except _CropFailure as error:
            failure = item.get("technical_failure")
            if not isinstance(failure, dict) or failure.get("stage") != error.stage:
                raise ValueError(f"selected technical failure does not replay for {item['image_id']!r}") from error
            if error.source_image_sha256 != item.get("source_image_sha256"):
                raise ValueError(f"selected failed source image changed for {item['image_id']!r}") from error
            if failure.get("source_image_sha256") != error.source_image_sha256:
                raise ValueError(f"selected failure source hash changed for {item['image_id']!r}") from error
            continue
        if item.get("technical_failure") is not None:
            raise ValueError(f"selected crop failure no longer reproduces for {item['image_id']!r}")
        if binding != item.get("source_binding"):
            raise ValueError(f"selected source or crop binding changed for {item['image_id']!r}")

    if (
        {item["source"] for item in selected} != set(SOURCES)
        or len({item["image_id"] for item in selected}) != len(selected)
        or len({item["individual_id"] for item in selected}) != len(selected)
        or len({(item["source"], item["encounter_id"]) for item in selected}) != len(selected)
    ):
        raise ValueError("detail-trial selections violate source, identity, or encounter uniqueness")

    packet_receipts = manifest.get("packets")
    if not isinstance(packet_receipts, dict) or set(packet_receipts) != {"assessor_a", "assessor_b"}:
        raise ValueError("detail-trial manifest must bind both assessor handouts")
    delivered = set()
    for assessor_id, receipt in packet_receipts.items():
        packet_path = root / receipt["path"]
        page_path = root / receipt["page_path"]
        archive_path = root / receipt["archive_path"]
        if sha256_file(packet_path) != receipt["sha256"]:
            raise ValueError(f"{assessor_id} packet changed")
        if sha256_file(page_path) != receipt["page_sha256"]:
            raise ValueError(f"{assessor_id} page changed")
        if sha256_file(archive_path) != receipt["archive_sha256"]:
            raise ValueError(f"{assessor_id} archive changed")
        packet = _read_json(packet_path)
        if packet.get("assessor_id") != assessor_id or packet.get("schema_version") != PACKET_SCHEMA:
            raise ValueError(f"{assessor_id} public packet header changed")
        if render_detail_trial_page(packet) != page_path.read_text(encoding="utf-8"):
            raise ValueError(f"{assessor_id} page no longer renders from its public packet")
        mapping = receipt.get("case_mapping")
        comparison_mapping = receipt.get("comparison_mapping")
        asset_mapping = receipt.get("asset_mapping")
        if not all(isinstance(value, dict) for value in (mapping, comparison_mapping, asset_mapping)):
            raise ValueError(f"{assessor_id} private stimulus mapping is invalid")
        case_ids = {case["case_id"] for case in packet["cases"]}
        if set(mapping) != case_ids or set(comparison_mapping) != case_ids or set(asset_mapping) != case_ids:
            raise ValueError(f"{assessor_id} private mapping does not match public cases")
        successful = {item["selection_id"] for item in selected if item["technical_failure"] is None}
        if set(mapping.values()) != successful or len(set(mapping.values())) != len(mapping):
            raise ValueError(f"{assessor_id} public cases do not map one-to-one to successful selections")
        expected_assets = {
            f"{assessor_id}/images/{name}"
            for case_assets in asset_mapping.values()
            for name in case_assets.values()
        }
        asset_records = receipt.get("assets")
        if not isinstance(asset_records, list):
            raise ValueError(f"{assessor_id} asset bindings are invalid")
        assets_by_path = {record.get("path"): record.get("sha256") for record in asset_records if isinstance(record, dict)}
        if set(assets_by_path) != expected_assets or len(assets_by_path) != len(asset_records):
            raise ValueError(f"{assessor_id} asset bindings do not match generated assets")
        for asset_record in asset_records:
            asset_relative = Path(asset_record["path"])
            if asset_relative.parts[:2] != (assessor_id, "images") or len(asset_relative.parts) != 3:
                raise ValueError(f"{assessor_id} asset binding path is unsupported")
            asset_path = _asset_path(root, assessor_id, f"images/{asset_relative.name}")
            if sha256_file(asset_path) != asset_record["sha256"]:
                raise ValueError(f"{assessor_id} asset hash changed: {asset_relative.name}")
        expected_archive_members = {"packet.json", "index.html"}
        for case in packet["cases"]:
            case_id = case["case_id"]
            selection_id = mapping[case_id]
            item = selection_by_id.get(selection_id)
            if item is None or item["technical_failure"] is not None:
                raise ValueError(f"{assessor_id} delivered case has no successful selected source")
            delivered.add(selection_id)
            private_assets = asset_mapping[case_id]
            if set(private_assets) != {"original", "gaussian_blur", "sham"}:
                raise ValueError(f"{assessor_id} case asset mapping is incomplete")
            context_info = case.get("context")
            if not isinstance(context_info, dict) or context_info.get("asset") != f"images/{private_assets['original']}":
                raise ValueError(f"{assessor_id} context does not use the original crop")
            original = _load_rgb(_asset_path(root, assessor_id, context_info["asset"]), context_info)
            if original.shape[1::-1] != tuple(item["source_binding"]["bbox_xyxy_exclusive"][2 + i] - item["source_binding"]["bbox_xyxy_exclusive"][i] for i in range(2)):
                raise ValueError(f"{assessor_id} original crop dimensions changed")
            original_hash = hashlib.sha256(original.tobytes()).hexdigest()
            if original_hash != item["source_binding"]["crop_rgb_sha256"]:
                raise ValueError(f"{assessor_id} original crop pixels do not match the source")
            expected_blur = np.asarray(
                Image.fromarray(original, mode="RGB").filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS)),
                dtype=np.uint8,
            )
            if hashlib.sha256(expected_blur.tobytes()).hexdigest() != item.get("blur_rgb_sha256"):
                raise ValueError(f"{assessor_id} recorded Gaussian blur does not replay")
            if _asset_path(root, assessor_id, f"images/{private_assets['sham']}").read_bytes() != _asset_path(root, assessor_id, context_info["asset"]).read_bytes():
                raise ValueError(f"{assessor_id} sham PNG is not byte-identical to the original")
            blur_info = {"asset": f"images/{private_assets['gaussian_blur']}", "width": original.shape[1], "height": original.shape[0]}
            blur_pixels = _load_rgb(_asset_path(root, assessor_id, blur_info["asset"]), blur_info)
            if not np.array_equal(blur_pixels, expected_blur):
                raise ValueError(f"{assessor_id} Gaussian-blur pixels do not replay")
            expected_comparisons = comparison_mapping[case_id]
            if set(expected_comparisons) != {comparison["comparison_id"] for comparison in case["comparisons"]}:
                raise ValueError(f"{assessor_id} comparison mapping does not match public comparisons")
            if {value.get("condition") for value in expected_comparisons.values()} != {"GAUSSIAN_BLUR", "SHAM"}:
                raise ValueError(f"{assessor_id} comparisons must contain blur and sham conditions")
            for comparison in case["comparisons"]:
                private = expected_comparisons[comparison["comparison_id"]]
                original_side = private.get("original_side")
                modified_side = "b" if original_side == "a" else "a"
                condition = private.get("condition")
                expected_modified = private_assets["gaussian_blur"] if condition == "GAUSSIAN_BLUR" else private_assets["sham"]
                if original_side not in {"a", "b"} or comparison["images"][original_side] != context_info:
                    raise ValueError(f"{assessor_id} original-side mapping changed")
                if comparison["images"][modified_side]["asset"] != f"images/{expected_modified}":
                    raise ValueError(f"{assessor_id} transformed-side mapping changed")
                for side in ("a", "b"):
                    info = comparison["images"][side]
                    expected_archive_members.add(info["asset"])
            expected_archive_members.add(context_info["asset"])
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != expected_archive_members:
                raise ValueError(f"{assessor_id} archive members do not match its handout")
            for name in names:
                if archive.read(name) != (root / assessor_id / name).read_bytes():
                    raise ValueError(f"{assessor_id} archive content changed for {name}")

    failed = {item["selection_id"] for item in selected if item["technical_failure"] is not None}
    expected_delivered = {item["selection_id"] for item in selected if item["technical_failure"] is None}
    if delivered != expected_delivered or delivered & failed:
        raise ValueError("public handouts do not match the fixed selected delivery outcomes")
    return {
        "schema_version": "pferi.detail_trial_inspection.1",
        "status": "VERIFIED",
        "selected_image_count": len(selected),
        "delivered_case_count": len(expected_delivered),
        "technical_failure_count": len(failed),
        "preparation": manifest,
    }, context


def inspect_detail_trial(folder: Path) -> dict:
    """Verify source bindings, native crops, transforms, packets, pages, and archives."""
    return _inspect_detail_trial(folder)[0]


def register_detail_trial_exposure(folder: Path) -> dict:
    """Explicitly add all selected detail-trial images to recorded exposure."""
    inspection, context = _inspect_detail_trial(folder)
    manifest = inspection["preparation"]
    selected = manifest["selected_cases"]
    selected_image_ids = {item["image_id"] for item in selected}
    selected_identity_ids = {item["individual_id"] for item in selected}

    exposure_path = context["exposure_path"]
    exposure_bytes = exposure_path.read_bytes()
    if hashlib.sha256(exposure_bytes).hexdigest() != context["inputs"]["exposure"]["sha256"]:
        raise ValueError("recorded exposure changed during detail-trial registration")
    record = _parse_json(exposure_bytes, exposure_path)
    # _load_context validated these exact bytes while inspect_detail_trial loaded
    # the current source context; the hash check above rejects a later mutation.
    image_ids = set(record["image_ids"])
    individual_ids = set(record["individual_ids"])
    new_image_ids = sorted(selected_image_ids - image_ids)
    new_identity_ids = sorted(selected_identity_ids - individual_ids)
    record["image_ids"] = list(record["image_ids"]) + new_image_ids
    record["individual_ids"] = list(record["individual_ids"]) + new_identity_ids
    changed = bool(new_image_ids or new_identity_ids)
    if "counts" in record:
        if not isinstance(record["counts"], dict):
            raise ValueError("exposure counts must be an object when present")
        counts = record["counts"]
        expected_counts = {
            "recorded_images": len(record["image_ids"]),
            "recorded_identities": len(record["individual_ids"]),
        }
        changed |= any(counts.get(key) != value for key, value in expected_counts.items())
        counts.update(expected_counts)
    sources = record.get("sources", [])
    if not isinstance(sources, list) or any(not isinstance(value, str) or not value.strip() for value in sources):
        raise ValueError("exposure sources must be a list of nonblank paths")
    preparation_path = (Path(folder).resolve() / "private/preparation.json").resolve()
    try:
        source = preparation_path.relative_to(context["repository_root"]).as_posix()
    except ValueError:
        source = str(preparation_path)
    if source not in sources:
        record["sources"] = [*sources, source]
        changed = True
    if changed:
        _atomic_write_json(record, exposure_path)
    return record
