"""Collect independent offline answers and summarize them without editing originals."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import statistics
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from pferi.data.core import sha256_file, source_path, load_config
from pferi.data.evidence import (
    _object, _list, _identifier, _finite_number, _reject_constant, _reject_duplicate_keys,
    _enum, _reason,
    load_learning_bundle, validate_learning_bundle, summarize_learning_bundle,
    derive_channel_state,
)
from pferi.data.review_materials import load_review_inventory, _crop_image
from pferi.data.review_page import _public_packet
from pferi.io import _atomic_write_json


SUMMARY_SCHEMA_VERSION = "pferi.review_summary.1"
SUMMARY_METHOD_VERSION = "pferi.review_answers_summary.1"
COMPONENT_FIELDS = (
    "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
)
COMPONENT_STATES = ("YES", "NO", "UNKNOWN")
CHANNEL_STATES = ("USABLE", "UNUSABLE", "UNKNOWN")
DETAIL_RANKS = ("A_CLEARER", "B_CLEARER", "INDISTINGUISHABLE", "UNASSESSABLE")


def _validated_detail_export(record, packet):
    """Validate a separate relative-signal export; never create evidence targets."""
    _object(record, {"schema_version", "packet_id", "assessor_id", "session_wall_seconds", "judgments"}, "detail answers")
    if record["schema_version"] != "pferi.detail_trial_answers.1":
        raise ValueError("unsupported detail answer schema")
    for key in ("packet_id", "assessor_id"):
        if record[key] != packet[key]:
            raise ValueError(f"detail answer {key} does not match packet")
    if _finite_number(record["session_wall_seconds"], "session_wall_seconds") < 0:
        raise ValueError("session_wall_seconds must be nonnegative")
    cases = {case["case_id"]: case for case in packet["cases"]}
    judgments = {}
    for item in _list(record["judgments"], "judgments"):
        _object(item, {"case_id", "prior_exposure", "status", "components", "reason", "technical_failure"}, "detail judgment")
        case_id = _identifier(item["case_id"], "case_id")
        if case_id not in cases or case_id in judgments:
            raise ValueError("unknown or duplicate detail case_id")
        _enum(item["prior_exposure"], COMPONENT_STATES, "prior_exposure")
        _reason(item["reason"], "reason")
        status = _enum(item["status"], ("COMPLETE", "INCOMPLETE", "TECHNICAL_FAILURE"), "status")
        if status == "TECHNICAL_FAILURE":
            failure = _object(item["technical_failure"], {"stage", "reason"}, "technical_failure")
            if failure["stage"] != "image_delivery" or item["components"] is not None:
                raise ValueError("invalid detail delivery failure")
            _reason(failure["reason"], "technical failure reason")
        elif item["technical_failure"] is not None:
            raise ValueError("a scientific judgment cannot contain a delivery failure")
        elif status == "INCOMPLETE":
            if item["components"] is not None:
                raise ValueError("incomplete detail judgments have null components")
        else:
            components = _object(item["components"], {"visibility", "native_detail", "comparisons"}, "detail components")
            for key in ("visibility", "native_detail"):
                _enum(components[key], COMPONENT_STATES, key)
            expected = {comparison["comparison_id"] for comparison in cases[case_id]["comparisons"]}
            comparisons = {}
            for comparison in _list(components["comparisons"], "comparisons"):
                _object(comparison, {"comparison_id", "relative_detail"}, "comparison answer")
                identifier = _identifier(comparison["comparison_id"], "comparison_id")
                if identifier not in expected or identifier in comparisons:
                    raise ValueError("unknown or duplicate detail comparison_id")
                comparisons[identifier] = _enum(comparison["relative_detail"], DETAIL_RANKS, "relative_detail")
            if set(comparisons) != expected:
                raise ValueError("complete detail judgment is missing comparisons")
            if components["visibility"] != "YES" and (
                components["native_detail"] != "UNKNOWN" or any(rank != "UNASSESSABLE" for rank in comparisons.values())
            ):
                raise ValueError("unlocated detail requires UNKNOWN and UNASSESSABLE")
        judgments[case_id] = item
    return judgments


def summarize_detail_answers(folder, answer_paths):
    """Read both original ordinal exports; retain all cases and require rationale review."""
    from pferi.data.detail_trial import inspect_detail_trial

    root = Path(folder).resolve()
    preparation = inspect_detail_trial(root)["preparation"]
    answers, bindings, timing = {}, {}, {}
    for path in answer_paths:
        record, digest = _read_json(path)
        assessor = record.get("assessor_id") if isinstance(record, dict) else None
        if assessor not in preparation["packets"] or assessor in answers:
            raise ValueError("provide one original detail export from each distinct assessor")
        packet, _ = _read_json(root / preparation["packets"][assessor]["path"])
        answers[assessor] = _validated_detail_export(record, packet)
        bindings[assessor] = {"path": str(Path(path).resolve()), "sha256": digest}
        timing[assessor] = record["session_wall_seconds"]
    if set(answers) != {"assessor_a", "assessor_b"}:
        raise ValueError("both detail assessor exports are required")
    over_budget = {assessor: seconds > 600 for assessor, seconds in timing.items()}
    cases = []
    for selected in preparation["selected_cases"]:
        row = {
            "selection_id": selected["selection_id"], "source": selected["source"],
            "source_technical_failure": selected["technical_failure"], "judgments": {},
        }
        for assessor, packet in preparation["packets"].items():
            public_id = next((key for key, value in packet["case_mapping"].items()
                              if value == selected["selection_id"]), None)
            judgment = answers[assessor].get(public_id)
            if judgment is None:
                row["judgments"][assessor] = {"status": "MISSING"}
                continue
            mapped = {**judgment, "comparisons": []}
            if judgment["status"] == "COMPLETE":
                for comparison in judgment["components"]["comparisons"]:
                    mapping = packet["comparison_mapping"][public_id][comparison["comparison_id"]]
                    rank = comparison["relative_detail"]
                    if rank in ("A_CLEARER", "B_CLEARER"):
                        clearer_side = rank[0].lower()
                        canonical = "ORIGINAL_CLEARER" if clearer_side == mapping["original_side"] else "TRANSFORMED_CLEARER"
                    else:
                        canonical = rank
                    mapped["comparisons"].append({**comparison, "condition": mapping["condition"], "canonical_rank": canonical})
            row["judgments"][assessor] = mapped
        informative = selected["technical_failure"] is None and all(
            judgment["status"] == "COMPLETE" and judgment["prior_exposure"] == "NO"
            and judgment["components"]["visibility"] == "YES"
            and judgment["components"]["native_detail"] == "YES"
            for judgment in row["judgments"].values()
        )
        comparisons = [comparison for judgment in row["judgments"].values()
                       for comparison in judgment.get("comparisons", [])]
        row["categorical_flags"] = {
            "informative_pending_anatomical_review": informative,
            "sham_difference_claim": any(item["condition"] == "SHAM" and item["relative_detail"] in ("A_CLEARER", "B_CLEARER") for item in comparisons),
            "blur_reversal_on_informative_case": informative and any(item["condition"] == "GAUSSIAN_BLUR" and item["canonical_rank"] == "TRANSFORMED_CLEARER" for item in comparisons),
            "all_expected_pending_anatomical_review": informative and all(
                item["canonical_rank"] == ("ORIGINAL_CLEARER" if item["condition"] == "GAUSSIAN_BLUR" else "INDISTINGUISHABLE")
                for item in comparisons
            ),
        }
        cases.append(row)
    return {
        "schema_version": "pferi.detail_trial_summary.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preparation_sha256": sha256_file(root / "private/preparation.json"),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "raw_answers": bindings, "session_wall_seconds": timing,
        "session_exceeds_ceiling": over_budget,
        "budget_compliance": "NOT_ESTABLISHED" if any(over_budget.values()) else "WITHIN_SESSION_CEILING",
        "scientific_disposition": "PENDING_ANATOMICAL_BASIS_REVIEW",
        "automatic_adjudication": False, "training_targets_created": False,
        "selected_case_count": len(cases), "cases": cases,
        "categorical_flags": {
            "sham_difference_claim": any(row["categorical_flags"]["sham_difference_claim"] for row in cases),
            "blur_reversal_on_informative_case": any(row["categorical_flags"]["blur_reversal_on_informative_case"] for row in cases),
            "all_expected_pending_anatomical_review": not any(over_budget.values()) and len(cases) == 3 and all(row["categorical_flags"]["all_expected_pending_anatomical_review"] for row in cases),
        },
        "interpretation": "Stimulus-relative judgments only; no absolute evidence labels, attention-time estimate or real-pair utility claim.",
    }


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


def _map_answer_files(answer_paths, bundle, inventory, packets):
    """Validate original exports and reconstruct their canonical mapped judgments."""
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
    return sources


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

    sources = _map_answer_files(answer_paths, bundle, inventory, packets)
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


def _flat_components(components):
    return {
        "visibility_a": components["a"]["visibility"],
        "detail_a": components["a"]["detail"],
        "visibility_b": components["b"]["visibility"],
        "detail_b": components["b"]["detail"],
        "same_side": components["same_side"],
        "common_extent": components["common_extent"],
    }


def _distribution(values, categories):
    counts = Counter(values)
    return {category: counts[category] for category in categories}


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _agreement_summary(cases, assessor_ids):
    left_id, right_id = assessor_ids
    component_matches = dict.fromkeys(COMPONENT_FIELDS, 0)
    state_matches = 0
    all_component_matches = 0
    located_detail_matches = 0
    located_detail_denominator = 0
    complete_pairs = 0
    for case in cases:
        left, right = (case["assessors"][assessor] for assessor in (left_id, right_id))
        if left["status"] != "COMPLETE" or right["status"] != "COMPLETE":
            continue
        complete_pairs += 1
        left_components = _flat_components(left["components"])
        right_components = _flat_components(right["components"])
        for field in COMPONENT_FIELDS:
            component_matches[field] += left_components[field] == right_components[field]
        all_component_matches += left_components == right_components
        for side in ("a", "b"):
            if left["components"][side]["visibility"] == right["components"][side]["visibility"] == "YES":
                located_detail_denominator += 1
                located_detail_matches += left["components"][side]["detail"] == right["components"][side]["detail"]
        state_matches += left["derived_channel_state"] == right["derived_channel_state"]

    denominator = complete_pairs
    component_counts = {
        field: {
            "exact_matches": count,
            "denominator": denominator,
            "agreement_fraction": _fraction(count, denominator),
        }
        for field, count in component_matches.items()
    }
    pooled_matches = sum(component_matches.values())
    return {
        "eligible_complete_pair_cases": complete_pairs,
        "all_six_components_agree_cases": all_component_matches,
        "components": component_counts,
        "image_components": {
            name: {
                "exact_matches": component_matches[f"{name}_a"] + component_matches[f"{name}_b"],
                "denominator": denominator * 2,
                "agreement_fraction": _fraction(
                    component_matches[f"{name}_a"] + component_matches[f"{name}_b"], denominator * 2,
                ),
            }
            for name in ("visibility", "detail")
        },
        "detail_when_both_regions_located": {
            "exact_matches": located_detail_matches,
            "denominator": located_detail_denominator,
            "agreement_fraction": _fraction(located_detail_matches, located_detail_denominator),
        },
        "pooled_components": {
            "exact_matches": pooled_matches,
            "denominator": denominator * len(COMPONENT_FIELDS),
            "agreement_fraction": _fraction(pooled_matches, denominator * len(COMPONENT_FIELDS)),
        },
        "derived_judgment_state_agreement": {
            "exact_matches": state_matches,
            "denominator": denominator,
            "agreement_fraction": _fraction(state_matches, denominator),
            "interpretation": "agreement between independently derived judgment states; not adjudicated truth",
        },
    }


def summarize_review_answers(collection_folder):
    """Verify a collected qualification bundle and describe raw assessor judgments."""
    collection_root = Path(collection_folder).resolve()
    receipt_path = collection_root / "collection.json"
    receipt, receipt_hash = _read_json(receipt_path)
    _object(receipt, {
        "schema_version", "generated_at", "git_commit", "preparation_path",
        "preparation_sha256", "answers", "learning_bundle", "automatic_resolution",
    }, "collection receipt")
    if receipt["schema_version"] != "pferi.review_collection.1":
        raise ValueError("unsupported review collection schema")
    if receipt["automatic_resolution"] is not False:
        raise ValueError("review collection must record automatic_resolution=false")
    _identifier(receipt["generated_at"], "collection.generated_at")
    _identifier(receipt["git_commit"], "collection.git_commit")
    preparation_path = Path(_identifier(receipt["preparation_path"], "collection.preparation_path"))
    if not preparation_path.is_absolute() or preparation_path.name != "preparation.json" or preparation_path.parent.name != "private":
        raise ValueError("collection preparation_path must name a private preparation.json")
    preparation_root = preparation_path.parent.parent
    private_root = preparation_root / "private"
    if not collection_root.is_relative_to(private_root.resolve()):
        raise ValueError("collection must remain inside the preparation's private directory")
    if str(preparation_path.resolve()) != receipt["preparation_path"]:
        raise ValueError("collection preparation_path must be canonical")

    preparation, preparation_hash, inventory, empty_bundle, packets = _verified_preparation(preparation_root)
    if preparation_hash != receipt["preparation_sha256"]:
        raise ValueError("collection preparation binding changed")

    _object(receipt["learning_bundle"], {"path", "sha256"}, "collection.learning_bundle")
    bundle_path = _bound_file(collection_root, receipt["learning_bundle"])
    bundle, bundle_hash = _read_json(bundle_path)
    validate_learning_bundle(bundle, inventory)
    if sha256_file(bundle_path) != bundle_hash:
        raise ValueError(f"learning bundle changed while reading: {bundle_path}")

    answer_records = _list(receipt["answers"], "collection.answers", nonempty=True)
    if len(answer_records) > 2:
        raise ValueError("collection may bind one or two original answer files")
    answer_paths = []
    for index, record in enumerate(answer_records):
        _object(record, {"path", "sha256", "assessor_id", "packet_id", "session_wall_seconds"}, f"collection.answers[{index}]")
        answer_path = Path(_identifier(record["path"], f"collection.answers[{index}].path"))
        if not answer_path.is_absolute():
            raise ValueError("collected original answer paths must be absolute")
        _identifier(record["assessor_id"], f"collection.answers[{index}].assessor_id")
        _identifier(record["packet_id"], f"collection.answers[{index}].packet_id")
        _finite_number(record["session_wall_seconds"], f"collection.answers[{index}].session_wall_seconds")
        if not isinstance(record["sha256"], str) or sha256_file(answer_path) != record["sha256"]:
            raise ValueError(f"original answer binding changed: {answer_path}")
        answer_paths.append(answer_path)

    expected_bundle = copy.deepcopy(empty_bundle)
    mapped_sources = _map_answer_files(answer_paths, expected_bundle, inventory, packets)
    if mapped_sources != answer_records:
        raise ValueError("collection receipt answer records disagree with the original answer files")
    if expected_bundle != bundle:
        raise ValueError("collected learning bundle disagrees with canonical mappings from original answers")

    assessor_ids = sorted(packets)
    display_numbers = {
        assessor: {
            case["case_id"]: index
            for index, case in enumerate(packet["cases"], 1)
        }
        for assessor, (packet, _) in packets.items()
    }
    answer_sources = {source["assessor_id"]: source for source in mapped_sources}
    image_by_id = {image["image_id"]: image for image in inventory["images"]}
    case_records = []
    for case in bundle["cases"]:
        source = image_by_id[case["images"]["a"]["image_id"]]["source"]
        reference = case["identity_reference"]
        provider_class = reference["label"] if reference["status"] == "PROVIDER_LABEL" else reference["status"]
        raw_by_assessor = {judgment["assessor_id"]: judgment for judgment in case["judgments"]}
        assessor_records = {}
        for assessor in assessor_ids:
            judgment = raw_by_assessor.get(assessor)
            if judgment is None:
                assessor_records[assessor] = {
                    "displayed_case_number": display_numbers[assessor].get(case["case_id"]),
                    "status": "MISSING", "prior_exposure": None, "elapsed_seconds": None,
                    "components": None, "reason": None, "derived_channel_state": None,
                }
                continue
            components = judgment["components"]
            assessor_records[assessor] = {
                "displayed_case_number": display_numbers[assessor].get(case["case_id"]),
                "status": judgment["status"], "prior_exposure": judgment["prior_exposure"],
                "elapsed_seconds": judgment["elapsed_seconds"], "components": components,
                "reason": judgment["reason"],
                "derived_channel_state": derive_channel_state(components) if components is not None else None,
            }
        if all(assessor_records[assessor]["status"] == "COMPLETE" for assessor in assessor_ids):
            flat = {assessor: _flat_components(assessor_records[assessor]["components"]) for assessor in assessor_ids}
            differences = [field for field in COMPONENT_FIELDS if flat[assessor_ids[0]][field] != flat[assessor_ids[1]][field]]
        else:
            differences = None
        case_records.append({
            "case_id": case["case_id"], "source": source,
            "technical_failure": case["technical_failure"],
            "provider_reference_status": reference["status"],
            "provider_reference_class": provider_class,
            "assessors": assessor_records,
            "component_differences": differences,
        })

    assessor_summaries = {}
    complete_judgment_count = 0
    image_visibility, image_detail = [], []
    pair_components = {field: [] for field in COMPONENT_FIELDS[4:]}
    unknown_detail_context = {"structural_unlocated": 0, "located_visibility_yes": 0}
    for assessor in assessor_ids:
        records = [case["assessors"][assessor] for case in case_records]
        judgments = [record for record in records if record["status"] != "MISSING"]
        complete = [record for record in records if record["status"] == "COMPLETE"]
        complete_judgment_count += len(complete)
        for record in complete:
            components = record["components"]
            for side in ("a", "b"):
                image_visibility.append(components[side]["visibility"])
                detail = components[side]["detail"]
                image_detail.append(detail)
                if detail == "UNKNOWN":
                    context = "located_visibility_yes" if components[side]["visibility"] == "YES" else "structural_unlocated"
                    unknown_detail_context[context] += 1
            for field in pair_components:
                pair_components[field].append(components[field])
        source = answer_sources.get(assessor)
        elapsed = [record["elapsed_seconds"] for record in judgments]
        assessor_summaries[assessor] = {
            "case_counts": {status: sum(record["status"] == status for record in records) for status in ("COMPLETE", "INCOMPLETE", "MISSING")},
            "prior_exposure_counts": _distribution((record["prior_exposure"] for record in judgments), COMPONENT_STATES),
            "component_label_counts": {
                field: _distribution(
                    (_flat_components(record["components"])[field] for record in complete),
                    COMPONENT_STATES,
                )
                for field in COMPONENT_FIELDS
            },
            "derived_channel_state_counts": _distribution(
                (record["derived_channel_state"] for record in complete), CHANNEL_STATES,
            ),
            "session_wall_seconds": source["session_wall_seconds"] if source else None,
            "per_case_elapsed_seconds": {
                "judgment_count": len(elapsed),
                "sum": sum(elapsed),
                "median": statistics.median(elapsed) if elapsed else None,
            },
        }

    strata = {}
    for case in case_records:
        key = (case["source"], case["provider_reference_class"])
        strata.setdefault(key, []).append(case)
    stratified = []
    for (source, provider_class), cases in sorted(strata.items()):
        stratified.append({
            "source": source,
            "provider_reference_class": provider_class,
            "case_count": len(cases),
            "assessor_case_counts": {
                assessor: {
                    status: sum(case["assessors"][assessor]["status"] == status for case in cases)
                    for status in ("COMPLETE", "INCOMPLETE", "MISSING")
                }
                for assessor in assessor_ids
            },
            "agreement": _agreement_summary(cases, assessor_ids),
        })

    agreement = _agreement_summary(case_records, assessor_ids)
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "method_version": SUMMARY_METHOD_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True,
        ).strip(),
        "collection_generated_at": receipt["generated_at"],
        "collection_git_commit": receipt["git_commit"],
        "raw_mapping_verified": True,
        "automatic_adjudication": False,
        "interpretation": {
            "agreement_eligibility": "only pairs with two COMPLETE raw judgments; missing and incomplete cases are excluded",
            "derived_channel_state": "computed separately from each COMPLETE raw judgment; not adjudicated truth",
            "provider_reference_class": "official identity-reference class; not an evidence judgment or training label",
            "strata": "descriptive counts only; one case per stratum does not establish precision",
            "formal_evaluation": False,
        },
        "input_hashes": {
            "collection_receipt": receipt_hash,
            "preparation": preparation_hash,
            "preparation_inputs": {name: binding["sha256"] for name, binding in preparation["inputs"].items()},
            "learning_bundle": bundle_hash,
            "original_answers": {
                source["assessor_id"]: source["sha256"] for source in mapped_sources
            },
        },
        "assessors": assessor_summaries,
        "learning": summarize_learning_bundle(bundle, inventory),
        "agreement": agreement,
        "aggregate_distributions": {
            "complete_raw_judgments": complete_judgment_count,
            "images": {
                "visibility": _distribution(image_visibility, COMPONENT_STATES),
                "detail": _distribution(image_detail, COMPONENT_STATES),
                "unknown_detail_by_context": unknown_detail_context,
            },
            "pair_components": {
                field: _distribution(values, COMPONENT_STATES)
                for field, values in pair_components.items()
            },
        },
        "source_provider_strata": stratified,
        "cases": case_records,
    }
