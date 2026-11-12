"""Full-library processing accounting and verified saved native features."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from pferi.data.core import sha256_file
from pferi.data.evidence import evidence_target, load_learning_bundle, summarize_learning_bundle
from pferi.data.feature_cache import load_saved_image_cache
from pferi.data.inventory import _is_unknown
from pferi.data.legacy import load_legacy_resources
from pferi.data.review_materials import _load_context, _check_output_path, _crop_image, _CropFailure
from pferi.io import _atomic_write_json


SCHEMA = "pferi.processing_ledger.1"
INPUT_CONDITION = "DATASET_MASK_BBOX_NATIVE_RGB"


def _path(root, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("processing resource paths must be nonblank strings")
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _binding(path):
    return {"path": str(path), "sha256": sha256_file(path)}


def _native_cache_check(context, row, record, cache_folder):
    """Check the actual retained input; a model/config match alone is insufficient."""
    if record["source_path"] != row["source_path"] or record["individual_id"] != row["individual_id"]:
        raise ValueError(f"cache/provider mapping disagrees for {row['image_id']}")
    if not row["file_available"]:
        return {"status": "INPUT_UNAVAILABLE", "reason": "Current source image is missing.", "mask_decode_status": "NOT_CHECKED"}
    try:
        binding, pixels = _crop_image(
            context["image_root"] / row["source_path"], context["provider_rows"][row["image_id"]]["mask"],
        )
    except _CropFailure as error:
        return {"status": "INPUT_FAILURE", "reason": str(error), "stage": error.stage,
                "mask_decode_status": "DECODE_INVALID" if error.stage in {"mask_decode", "mask_validation"} else "NOT_CHECKED"}
    if binding["source_image_sha256"] != record["source_image_sha256"]:
        return {"status": "INPUT_CHANGED", "reason": "Current raw image checksum differs from the saved source.", "mask_decode_status": "DECODE_VALID"}
    if binding["bbox_xyxy_exclusive"] != record["pixel_box"]:
        return {"status": "INPUT_CHANGED", "reason": "Current mask rectangle differs from the saved crop.", "mask_decode_status": "DECODE_VALID"}
    with Image.open(Path(cache_folder) / record["crop_path"]) as image:
        image.load()
        if image.mode != "RGB" or list(image.size) != record["crop_size"] or not np.array_equal(np.asarray(image), pixels):
            return {"status": "INPUT_CHANGED", "reason": "Saved crop pixels/dimensions differ from the current native crop.", "mask_decode_status": "DECODE_VALID"}
    return {"status": "REUSABLE", "reason": "Bound model contract and exact native input match.",
            "native_input": binding, "mask_decode_status": "DECODE_VALID"}


def _cache_resources(context, specs):
    caches, bindings = [], {}
    if not isinstance(specs, list):
        raise ValueError("processing.feature_caches must be a list")
    for spec in specs:
        if not isinstance(spec, dict) or set(spec) - {"path", "kind", "legacy_root"} or not {"path", "kind"} <= set(spec):
            raise ValueError("each saved cache requires kind/path and optional legacy_root")
        folder = _path(context["repository_root"], spec["path"])
        if any(cache["folder"] == str(folder) for cache in caches):
            raise ValueError("a saved feature cache is registered more than once")
        cache = load_saved_image_cache(folder, kind=spec["kind"])
        cache["provider_ids"] = {key: key for key in cache["image_records"]}
        extra_bindings = {}
        if "legacy_root" in spec:
            if spec["kind"] != "legacy_probe":
                raise ValueError("legacy_root is supported only for the legacy probe crosswalk")
            legacy_root = _path(context["repository_root"], spec["legacy_root"])
            legacy = load_legacy_resources(legacy_root, context["inventory"])
            cache["provider_ids"] = {}
            for item in legacy["execution_images"]:
                record = cache["image_records"].get(item["image_id"])
                if record is None or item["provider_binding"]["status"] != "BOUND":
                    continue
                if (record["source_path"] != item["display_file"]["path"]
                        or record["source_image_sha256"] != item["display_file"]["sha256"]):
                    raise ValueError("legacy cache input differs from the explicit provider crosswalk")
                cache["provider_ids"][item["image_id"]] = item["provider_binding"]["image_id"]
            for name, item in legacy["source_files"].items():
                extra_bindings[name] = {"path": str(legacy_root / item["path"]), "sha256": item["sha256"]}
        cache["folder"] = str(folder)
        cache["extra_bindings"] = extra_bindings
        caches.append(cache)
        bindings[str(folder)] = {"kind": spec["kind"], "artifacts": cache["artifact_bindings"],
                                 "crosswalk_sources": extra_bindings}
    return caches, bindings


def _learning_resources(context, paths):
    if not isinstance(paths, list):
        raise ValueError("processing.learning_bundles must be a list")
    bundles, roles, cases, inputs = [], {}, {}, []
    for value in paths:
        path = _path(context["repository_root"], value)
        if any(item["path"] == str(path) for item in inputs):
            raise ValueError("a learning bundle is registered more than once")
        bundle = load_learning_bundle(path, context["inventory"])
        inputs.append(_binding(path))
        for role in bundle["roles"]:
            individual, assigned = role["individual_id"], role["role"]
            if individual in roles and roles[individual] != assigned:
                raise ValueError(f"conflicting learning roles across bundles for {individual}")
            roles[individual] = assigned
        for case in bundle["cases"]:
            if case["case_id"] in cases:
                raise ValueError(f"case counted in more than one registered bundle: {case['case_id']}")
            cases[case["case_id"]] = case
        bundles.append({"input": inputs[-1], "summary": summarize_learning_bundle(bundle, context["inventory"])})
    merged = {"roles": [{"individual_id": key, "role": role} for key, role in roles.items()], "cases": list(cases.values())}
    summary = summarize_learning_bundle(merged, context["inventory"])
    training = [case for case in cases.values() if case["purpose"] == "TRAINING"]
    targets = [case for case in training if evidence_target(case) is not None]
    summary.update({"training_purpose_case_count": len(training), "resolved_training_case_count": len(targets),
                    "qualification_cases_are_training_targets": False,
                    "full_state_counts_include_structural_states": True,
                    "resolved_training_full_state_counts": {
                        key: dict(Counter(evidence_target(case)[key] for case in targets))
                        for key in ("visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent")
                    }})
    return bundles, roles, cases, inputs, summary


def build_processing_ledger(config_path: Path) -> dict:
    """Read resources and verify candidate caches without models or role assignment."""
    started = time.monotonic()
    context = _load_context(Path(config_path), include_closed=False)
    settings = context["config"].get("processing", {})
    if not isinstance(settings, dict) or set(settings) - {"feature_caches", "historical_measurements", "learning_bundles"}:
        raise ValueError("unsupported processing configuration")
    caches, cache_bindings = _cache_resources(context, settings.get("feature_caches", []))
    bundles, roles, cases, learning_inputs, learning_summary = _learning_resources(context, settings.get("learning_bundles", []))
    measurements, measurement_input = {}, None
    known_ids = {row["image_id"] for row in context["inventory"]["images"]}
    if "historical_measurements" in settings:
        path = _path(context["repository_root"], settings["historical_measurements"])
        measurement_input = _binding(path)
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"image_id", "measurement_status"} <= set(reader.fieldnames or []):
                raise ValueError("historical measurements require image_id and measurement_status")
            for row_index, record in enumerate(reader):
                identifier = record["image_id"]
                if identifier not in known_ids or identifier in measurements:
                    raise ValueError(f"duplicate or unknown historical measurement image: {identifier!r}")
                measurements[identifier] = {"status": "REPORTED_NOT_REVALIDATED", "row_index": row_index,
                                            "source_measurement_status": record["measurement_status"]}
    cache_by_image = {}
    cache_summaries = []
    inventory_by_id = {row["image_id"]: row for row in context["inventory"]["images"]}
    for cache in caches:
        counts = Counter()
        for cache_id, record in cache["image_records"].items():
            identifier = cache["provider_ids"].get(cache_id)
            if identifier not in inventory_by_id:
                counts["UNMAPPED"] += 1
                continue
            if cache["input_condition"] != INPUT_CONDITION:
                check = {"status": "INCOMPATIBLE_INPUT", "reason": cache["input_condition"]}
            else:
                check = _native_cache_check(context, inventory_by_id[identifier], record, cache["folder"])
            counts[check["status"]] += 1
            cache_by_image.setdefault(identifier, []).append({
                "cache_folder": cache["folder"], "cache_image_id": cache_id, "row_index": record["row_index"], **check,
            })
        cache_summaries.append({"folder": cache["folder"], "kind": cache["kind"],
                                "input_condition": cache["input_condition"], "model_id": cache["model_id"],
                                "revision": cache["revision"], "entry_count": len(cache["image_records"]),
                                "entry_status_counts": dict(counts)})
    case_ids_by_image = {}
    for case in cases.values():
        for image in case["images"].values():
            case_ids_by_image.setdefault(image["image_id"], []).append(case["case_id"])
    rows = []
    for row in context["inventory"]["images"]:
        identifier = row["image_id"]
        refs = cache_by_image.get(identifier, [])
        state = "REUSABLE" if any(ref["status"] == "REUSABLE" for ref in refs) else "NO_COMPATIBLE_REGISTERED_FEATURE"
        provider = context["provider_rows"][identifier]
        rows.append({
            "image_id": identifier, "source_path": row["source_path"], "source": row["source"],
            "individual_id": row["individual_id"], "encounter_id": row["encounter_id"],
            "file_available": row["file_available"], "metadata_eligible": row["metadata_eligible"],
            "eligibility_reasons": row["eligibility_reasons"], "source_mask_present": row["mask_present"],
            "source_pose_present": not _is_unknown(provider.get("pose")),
            "source_mask_decode_status": ("ABSENT" if not row["mask_present"] else next(
                (ref["mask_decode_status"] for ref in refs if ref.get("mask_decode_status") in {"DECODE_VALID", "DECODE_INVALID"}),
                "NOT_CHECKED")),
            "source_pose_validation_status": "ABSENT" if _is_unknown(provider.get("pose")) else "NOT_CHECKED",
            "recorded_image_exposure": identifier in context["recorded_image_ids"],
            "recorded_identity_exposure": row["individual_id"] in context["recorded_identity_ids"],
            "declared_bundle_role": roles.get(row["individual_id"], "UNASSIGNED"),
            "evidence_case_ids": case_ids_by_image.get(identifier, []),
            "historical_measurement": measurements.get(identifier, {"status": "NO_REGISTERED_MEASUREMENT"}),
            "miewid": {"status": state, "cache_entries": refs},
        })
    root = context["repository_root"]
    return {
        "schema_version": SCHEMA, "pipeline_version": "pferi.processing_coverage.1", "input_condition": INPUT_CONDITION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "implementation_sha256": {name: sha256_file(root / name) for name in (
            "src/pferi/data/processing.py", "src/pferi/data/feature_cache.py", "src/pferi/data/review_materials.py",
            "src/pferi/data/inventory.py", "src/pferi/data/evidence.py", "src/pferi/data/core.py",
            "src/pferi/data/legacy.py", "src/pferi/legacy_probe.py", "src/pferi/matcher.py", "scripts/inspect_resources.py",
        )},
        "inputs": {**context["inputs"], "saved_caches": cache_bindings, "learning_bundles": learning_inputs,
                   "historical_measurements": measurement_input},
        "images": rows, "caches": cache_summaries, "learning_bundles": bundles,
        "training_readiness": {"status": "HOLD", "structural_capacity": learning_summary,
            "scientific_admission": "NOT_ESTABLISHED", "unmet_requirements": [
                "Qualified region-bound component supervision and independent reference applicability.",
                "Accepted spatial/detail interfaces and region objective for the complete E.",
                "Purpose-specific identity/acquisition roles, error support and numerical budgets.",
            ]},
        "model_execution": {"new_calls": 0, "qwen": "NOT_INDEXED_BY_THIS_LEDGER", "complete_E": "NOT_INDEXED_BY_THIS_LEDGER",
                            "historical_unregistered_execution": "UNKNOWN"},
        "elapsed_seconds": time.monotonic() - started,
    }


def summarize_processing_ledger(ledger: dict) -> dict:
    """Summarize the saved rows without recomputation or model execution."""
    if ledger.get("schema_version") != SCHEMA:
        raise ValueError("unsupported processing ledger schema")
    rows = ledger["images"]
    return {
        "schema_version": "pferi.processing_report.1", "generated_at_utc": ledger["generated_at_utc"],
        "image_count": len(rows), "identity_count": len({row["individual_id"] for row in rows}),
        "available_image_count": sum(row["file_available"] for row in rows),
        "metadata_eligible_image_count": sum(row["metadata_eligible"] for row in rows),
        "miewid_status_counts": dict(Counter(row["miewid"]["status"] for row in rows)),
        "historical_measurement_status_counts": dict(Counter(row["historical_measurement"]["status"] for row in rows)),
        "historical_source_measurement_status_counts": dict(Counter(
            row["historical_measurement"]["source_measurement_status"] for row in rows
            if "source_measurement_status" in row["historical_measurement"])),
        "source_mask_decode_status_counts": {state: sum(row["source_mask_decode_status"] == state for row in rows)
                                             for state in ("ABSENT", "NOT_CHECKED", "DECODE_VALID", "DECODE_INVALID")},
        "source_pose_validation_status_counts": {state: sum(row["source_pose_validation_status"] == state for row in rows)
                                                 for state in ("ABSENT", "NOT_CHECKED")},
        "registered_cache_image_count": sum(bool(row["miewid"]["cache_entries"]) for row in rows),
        "bundle_role_image_counts": dict(Counter(row["declared_bundle_role"] for row in rows)),
        "caches": ledger["caches"], "training_readiness": ledger["training_readiness"],
        "model_execution": ledger["model_execution"], "elapsed_seconds": ledger["elapsed_seconds"],
        "interpretation": "Coverage of explicitly registered artifacts; no new inference or scientific acceptance.",
    }


def write_processing_ledger(config_path: Path, output_folder: Path) -> dict:
    context = _load_context(Path(config_path), include_closed=False)
    target = _check_output_path(Path(output_folder), context)
    ledger = build_processing_ledger(config_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        _atomic_write_json(ledger, staging / "ledger.json")
        run = {"schema_version": "pferi.processing_run.1", "ledger_sha256": sha256_file(staging / "ledger.json")}
        _atomic_write_json(run, staging / "run.json")
        report = {**summarize_processing_ledger(ledger), "ledger_sha256": run["ledger_sha256"]}
        _atomic_write_json(report, staging / "report.json")
        if target.exists():
            raise FileExistsError(f"processing output appeared during generation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def _read_saved_ledger(folder):
    folder = Path(folder).resolve()
    run = json.loads((folder / "run.json").read_text())
    if run.get("schema_version") != "pferi.processing_run.1" or sha256_file(folder / "ledger.json") != run.get("ledger_sha256"):
        raise ValueError("saved processing ledger changed or run schema is unsupported")
    ledger = json.loads((folder / "ledger.json").read_text())
    if ledger.get("schema_version") != SCHEMA:
        raise ValueError("unsupported saved processing ledger schema")
    return ledger, run


def regenerate_processing_report(folder: Path) -> dict:
    ledger, run = _read_saved_ledger(folder)
    return {**summarize_processing_ledger(ledger), "ledger_sha256": run["ledger_sha256"]}


def load_processing_features(folder: Path, image_ids: list[str]) -> np.ndarray:
    """Return requested normalized global vectors after rechecking current inputs."""
    if not image_ids or len(set(image_ids)) != len(image_ids):
        raise ValueError("request distinct nonempty image IDs")
    ledger, _ = _read_saved_ledger(folder)
    config = ledger["inputs"]["resources_config"]
    if sha256_file(Path(config["path"])) != config["sha256"]:
        raise ValueError("resource configuration changed since ledger generation")
    context = _load_context(Path(config["path"]), include_closed=False)
    metadata = ledger["inputs"]["metadata_csv"]
    if sha256_file(Path(metadata["path"])) != metadata["sha256"]:
        raise ValueError("provider metadata changed since ledger generation")
    rows = {row["image_id"]: row for row in ledger["images"]}
    inventory = {row["image_id"]: row for row in context["inventory"]["images"]}
    caches, result = {}, []
    for identifier in image_ids:
        if identifier not in rows:
            raise ValueError(f"image absent from processing ledger: {identifier}")
        refs = [ref for ref in rows[identifier]["miewid"]["cache_entries"] if ref["status"] == "REUSABLE"]
        if not refs:
            raise ValueError(f"no compatible registered feature for {identifier}")
        ref = refs[0]
        cache_folder = ref["cache_folder"]
        registered = ledger["inputs"]["saved_caches"][cache_folder]
        if cache_folder not in caches:
            cache = load_saved_image_cache(Path(cache_folder), kind=registered["kind"])
            if cache["artifact_bindings"] != registered["artifacts"]:
                raise ValueError("cache provenance changed since ledger generation")
            if cache["input_condition"] != INPUT_CONDITION:
                raise ValueError("saved cache is not native-input compatible")
            caches[cache_folder] = cache
        cache = caches[cache_folder]
        record = cache["image_records"][ref["cache_image_id"]]
        check = _native_cache_check(context, inventory[identifier], record, cache_folder)
        if check["status"] != "REUSABLE":
            raise ValueError(f"cached input is no longer reusable for {identifier}: {check['reason']}")
        vector = cache["features"][record["row_index"]].astype(np.float64)
        result.append(vector / np.linalg.norm(vector))
    return np.stack(result)
