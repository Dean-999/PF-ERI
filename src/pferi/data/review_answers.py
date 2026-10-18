"""Collect independent offline answers without changing their original files."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from pferi.data.core import sha256_file, source_path, load_config
from pferi.data.evidence import (
    _object, _list, _identifier, _finite_number, _reject_constant, _reject_duplicate_keys,
    load_learning_bundle, validate_learning_bundle, summarize_learning_bundle,
)
from pferi.data.review_materials import load_review_inventory, _crop_image
from pferi.data.review_page import _public_packet
from pferi.io import _atomic_write_json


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
