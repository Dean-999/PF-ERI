import csv
import hashlib
import importlib.metadata
import io
import json
import os
import runpy
import subprocess
import sys
import types
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml

from pferi.data.inventory import build_raw_identity_inventory
from pferi.data.evidence import COMPONENT_FIELDS, IMAGE_FACTOR_CLASSES
from pferi.data.legacy import (
    COHORT_FILES,
    FILES,
    NUMERIC_FIELDS,
    PACKET_FORM_SCHEMA_VERSION,
    PACKET_INSTRUMENT_VERSION,
    REQUIRED_FIELDS,
    inspect_auxiliary_evidence_transfer,
    load_legacy_resources,
    summarize_legacy_resources,
    audit_native_workbooks,
    copy_registered_resources,
    prepare_image_factor_supervision,
)
from pferi.matcher import DINOV2_MODEL_ID, DINOV2_MODEL_REVISION


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "inspect_resources.py"


def _write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _provider_row(image, identity, encounter):
    return {
        "source": "snpa",
        "date": "01-01-2026",
        "encounter": encounter,
        "unique_name": identity,
        "path": f"CzechLynx/snpa/{identity}/{image}.jpg",
        "trap_id": "trap-1",
        "mask": "",
        "pose": "",
        "coat_pattern": "UNKNOWN",
        "split-geo_aware": "UNKNOWN",
        "split-time_open": "UNKNOWN",
        "split-time_closed": "UNKNOWN",
        "split-pose": "UNKNOWN",
    }


def _fixture(tmp_path):
    root = tmp_path / "legacy"
    providers = [
        _provider_row("source_a1", "lynx_a", "enc_a"),
        _provider_row("source_a2", "lynx_a", "enc_a"),
        _provider_row("source_b1", "lynx_b", "enc_b"),
        _provider_row("source_c1", "lynx_c", "enc_c"),
        _provider_row("source_d1", "lynx_d", "enc_d"),
    ]
    image_ids = {Path(row["path"]).stem for row in providers}
    inventory = build_raw_identity_inventory(
        providers,
        available_image_ids=image_ids,
        development_image_ids=set(),
        legacy_flagged_identity_ids=set(),
        metadata_assigned_identity_ids=set(),
    )
    interim = [
        {"expanded_image_id": "cohort_p4", "path": providers[0]["path"], "identity_label": "lynx_a"},
        {"expanded_image_id": "cohort_p6", "path": providers[1]["path"], "identity_label": "lynx_a"},
        {"expanded_image_id": "candidate_c1", "path": providers[3]["path"], "identity_label": "lynx_c"},
    ]
    provider_by_image = {Path(row["path"]).stem: row for row in providers}
    source_rows = [
        ("image_a1", "source_a1", "lynx_a"),
        ("image_a2", "source_a2", "lynx_a"),
        ("image_b1", "source_b1", "lynx_b"),
        ("image_c1", "source_c1", "lynx_c"),
        ("image_d1", "source_d1", "lynx_d"),
    ]
    execution, frozen = [], []
    for image_id, source_stem, identity in source_rows:
        data = image_id.encode()
        digest = hashlib.sha256(data).hexdigest()
        filename = f"{image_id}.jpg"
        display = root / "data/frozen/pferi_v2/lynx-wild/images" / filename
        display.parent.mkdir(parents=True, exist_ok=True)
        display.write_bytes(data)
        execution.append({
            "image_id": image_id,
            "image_path_relative": f"outputs/final_freeze/lynx-wild/images/{filename}",
            "content_sha256": digest,
        })
        provider = provider_by_image[source_stem]
        source_path = provider["path"]
        candidate = f"candidate_{source_stem}"
        if image_id == "image_c1":
            candidate = "candidate_c1"
            source_path = "data/review_images/interim_only.jpg"
        frozen.append({
            "source_candidate_id": candidate,
            "source_image_path": f"/copied/source/data/raw/czechlynx/{source_path}",
            "source_identity_label": identity,
            "sha256": digest,
            "final_freeze_sha256": digest,
        })

    packets, linkage = [], []
    for index, (left, right) in enumerate((
        ("image_a1", "image_a2"),
        ("image_a2", "image_b1"),
        ("image_c1", "image_d1"),
    ), 1):
        packet_id = f"packet_{index}"
        left_token, right_token = f"asset_l_{index}", f"asset_r_{index}"
        packets.append({
            "annotation_packet_id": packet_id,
            "left_asset_token": left_token,
            "right_asset_token": right_token,
            "instrument_version": PACKET_INSTRUMENT_VERSION,
            "annotation_form_schema_version": PACKET_FORM_SCHEMA_VERSION,
        })
        linkage.append({
            "annotation_packet_id": packet_id,
            "canonical_pair_id": f"pair_{index}",
            "left_image_id": left,
            "right_image_id": right,
            "left_asset_token": left_token,
            "right_asset_token": right_token,
        })

    def response(packet, annotator, *, value="0.10", viewpoint="unknown", technical="no"):
        row = {
            "annotation_packet_id": packet,
            "raw_annotation_response_id": f"response_{annotator}_{packet}",
            **{field: value for field in NUMERIC_FIELDS},
            "viewpoint_compatibility_class": viewpoint,
            "technical_problem_flag": technical,
            "annotator_id": annotator,
            "submitted_at_utc": "2026-01-01T00:00:00Z",
        }
        if technical == "yes":
            row.update({field: "" for field in NUMERIC_FIELDS})
            row["viewpoint_compatibility_class"] = ""
        return row

    responses_a = [response("packet_1", "annotator_a"), response("packet_2", "annotator_a", technical="yes")]
    responses_b = [
        response("packet_1", "annotator_b", value="0.10"),
        response("packet_2", "annotator_b", technical="yes"),
        response("packet_3", "annotator_b", value="0.25", viewpoint="partial"),
    ]
    responses_b[2][NUMERIC_FIELDS[0]] = ""
    phase4 = {
        "expanded_image_id": "cohort_p4",
        "review_image_path_local": "data/interim/review/p4.jpg",
        "pattern_visibility": "UNKNOWN",
        "side_visibility": "",
        "side_evidence_quality": "high",
        "body_fraction_visible": "76_100",
        "blur_level": "none",
        "occlusion_level": "none",
        "uncertainty_flag": "no",
        "annotation_status": "complete",
        "review_readiness_context": "source-context-only",
    }
    phase6 = {
        "expanded_image_id": "cohort_p6",
        "review_image_path_local": "data/review/p6.jpg",
        "pattern_visibility": "medium",
        "side_visibility": "unknown",
        "side_evidence_quality": "",
        "body_fraction_visible": "26_50",
        "blur_level": "mild",
        "occlusion_level": "partial",
        "uncertainty_flag": "no",
        "annotation_status": "needs_review",
    }
    phase7 = [
        {
            "phase7_image_id": "p7_p4", "source_phase": "phase4_original_500",
            "source_image_id": "cohort_p4", "expanded_image_id": "cohort_p4",
            "review_image_path_local": "data/interim/review/p4.jpg",
        },
        {
            "phase7_image_id": "p7_p6", "source_phase": "phase6_v2_balanced_500",
            "source_image_id": "cohort_p6", "expanded_image_id": "cohort_p6",
            "review_image_path_local": "data/review/p6.jpg",
        },
    ]
    rows_by_name = {
        "packets": packets,
        "linkage": linkage,
        "execution": execution,
        "responses_a": responses_a,
        "responses_b": responses_b,
        "frozen_manifest": frozen,
        "interim_manifest": interim,
        "phase4_original_500": [phase4],
        "phase6_unique_500": [phase6],
        "phase7a_index": phase7,
    }
    original_responses = {"annotator_a": responses_a, "annotator_b": responses_b}
    for name, rows in rows_by_name.items():
        _write_csv(root / FILES[name], rows, list(REQUIRED_FIELDS[name]) if name not in COHORT_FILES else None)
    return root, inventory, original_responses


def _snapshot(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _rewrite_csv(path, rows):
    _write_csv(path, rows)


def _phase4_archive_fixture(
    tmp_path, *, two_images=False, changed=False, annotation_status="complete", uncertainty_flag="no",
):
    root, inventory, _ = _fixture(tmp_path)
    phase4_path = root / FILES["phase4_original_500"]
    phase4_rows = _read_csv(phase4_path)
    phase4_rows[0]["annotation_status"] = annotation_status
    phase4_rows[0]["uncertainty_flag"] = uncertainty_flag
    if two_images:
        second = {
            **phase4_rows[0],
            "expanded_image_id": "cohort_p4_b",
            "review_image_path_local": "data/interim/review/p4_b.jpg",
            "pattern_visibility": "medium",
        }
        phase4_rows.append(second)
        interim_path = root / FILES["interim_manifest"]
        interim_rows = _read_csv(interim_path)
        interim_rows.append({
            "expanded_image_id": "cohort_p4_b",
            "path": "CzechLynx/snpa/lynx_a/source_a2.jpg",
            "identity_label": "lynx_a",
        })
        _rewrite_csv(interim_path, interim_rows)
        phase7_path = root / FILES["phase7a_index"]
        phase7_rows = _read_csv(phase7_path)
        phase7_rows.append({
            "phase7_image_id": "p7_p4_b", "source_phase": "phase4_original_500",
            "source_image_id": "cohort_p4_b", "expanded_image_id": "cohort_p4_b",
            "review_image_path_local": "data/interim/review/p4_b.jpg",
        })
        _rewrite_csv(phase7_path, phase7_rows)
    _rewrite_csv(phase4_path, phase4_rows)

    image_data = {
        row["expanded_image_id"]: f"{row['expanded_image_id']}-raw-\x00-\xff".encode("latin-1")
        for row in phase4_rows
    }
    manifest_stream = io.StringIO(newline="")
    manifest_writer = csv.DictWriter(manifest_stream, fieldnames=["expanded_image_id", "image_filename"])
    manifest_writer.writeheader()
    manifest_writer.writerows({
        "expanded_image_id": image_id, "image_filename": f"{image_id}.jpg",
    } for image_id in image_data)
    archive_stream = io.BytesIO()
    with zipfile.ZipFile(archive_stream, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("batch_manifest.csv", manifest_stream.getvalue().encode())
        archive.writestr("images/", b"")
        for image_id, data in image_data.items():
            archive.writestr(f"images/{image_id}.jpg", data)
        archive.writestr("README_annotation_instructions.md", b"support file")
        archive.writestr("notes/", b"")
        archive.writestr("notes/ignored.txt", b"not extracted")
    archive_data = archive_stream.getvalue()

    source = tmp_path / "registered_source"
    source_hashes = {}
    for relative in set(FILES.values()):
        source_path = source / relative
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes((root / relative).read_bytes())
        source_hashes[relative] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest_relative = (
        "data/labels/czechlynx/annotation_batches_completed/batch_001/"
        "phase4a_czechlynx_batch_001_completed_manifest.csv"
    )
    completed_rows = [dict(row) for row in phase4_rows]
    if changed and len(completed_rows) > 1:
        completed_rows[1]["pattern_visibility"] = "low"
    completed_path = source / manifest_relative
    _write_csv(completed_path, completed_rows)
    archive_relative = "data/labels/czechlynx/annotation_batches/packet.zip"
    archive_path = source / archive_relative
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(archive_data)
    registry_path = tmp_path / "sources/migration.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "id": "fixture",
        "source_repository": str(source),
        "destination": "legacy",
        "source_snapshot_sha256": {
            **source_hashes,
            manifest_relative: hashlib.sha256(completed_path.read_bytes()).hexdigest(),
        },
        "phase4_packet_archives": [{
            "source_relative_path": archive_relative,
            "sha256": hashlib.sha256(archive_data).hexdigest(),
        }],
    }
    registry_path.write_text(json.dumps({"supplemental_sources": [entry]}), encoding="utf-8")
    return root, inventory, registry_path, image_data, phase4_rows


def test_legacy_adapter_preserves_raw_answers_bindings_missingness_and_capacity(tmp_path):
    root, inventory, source_responses = _fixture(tmp_path)
    before = _snapshot(root)

    resources = load_legacy_resources(root, inventory)
    summary = summarize_legacy_resources(
        resources,
        inventory,
        recorded_image_ids={"source_a1"},
        recorded_identity_ids={"lynx_a"},
    )

    assert _snapshot(root) == before
    assert resources["pairs"][0]["raw_annotations"]["annotator_a"] == source_responses["annotator_a"][0]
    assert resources["pairs"][2]["raw_annotations"]["annotator_a"] is None
    assert resources["pairs"][2]["annotation_status_by_annotator"]["annotator_a"] == "MISSING"
    assert resources["pairs"][0]["annotation_status_by_annotator"]["annotator_a"] == "PRESENT"
    assert resources["pairs"][1]["annotation_completeness_by_annotator"]["annotator_a"] == "TECHNICAL_PROBLEM"
    assert resources["pairs"][2]["annotation_completeness_by_annotator"]["annotator_b"] == "INCOMPLETE"
    assert resources["execution_images"][3]["provider_binding"]["method"] == "interim_expanded_image_id"
    assert resources["cohorts"]["phase4_original_500"]["records"][0]["raw_annotations"]["review_readiness_context"] == "source-context-only"
    assert "role" not in summary and summary["roles_assigned"] is False
    assert summary["image_capacity"]["execution_image_count"] == 5
    assert summary["pair_capacity"]["provider_identity_reference_comparison_counts"] == {
        "SAME": 1, "DIFF": 2, "UNKNOWN": 0,
    }
    assert summary["pair_graph"]["identity_component_count"] == 2
    assert summary["pair_graph"]["components_by_identity_count_desc"][0] == {
        "identity_count": 2,
        "pair_image_count": 3,
        "pair_count": 2,
        "provider_pair_identity_comparison": {"SAME": 1, "DIFF": 1},
    }
    assert summary["legacy_annotation_union"] == {
        "provider_bound_image_count": 5,
        "provider_identity_count": 4,
        "provider_bound_image_counts_by_resource": {
            "structural_oracle_pairs": 5,
            "phase4_original_500": 1,
            "phase6_unique_500": 1,
        },
        "provider_bound_image_counts_by_source": {"snpa": 5},
        "recorded_exposure_overlap": {"image_count": 1, "identity_count": 1},
        "outside_recorded_exposure": {"image_count": 4, "identity_count": 3},
        "legacy_annotation_identities_outside_recorded_exposure_count": 3,
        "outside_recorded_exposure_interpretation": (
            "Legacy annotation presence for these identities does not certify them as a fresh evaluation reserve."
        ),
    }
    assert summary["paired_rater_descriptives_not_accuracy"]["response_status_by_annotator"]["annotator_a"]["response_status_counts"] == {
        "PRESENT": 2, "MISSING": 1,
    }
    assert summary["paired_rater_descriptives_not_accuracy"]["response_status_by_annotator"]["annotator_a"]["source_annotation_completeness_counts"] == {
        "COMPLETE": 1, "MISSING": 1, "TECHNICAL_PROBLEM": 1,
    }
    assert summary["paired_rater_descriptives_not_accuracy"]["response_status_by_annotator"]["annotator_b"]["source_annotation_completeness_counts"] == {
        "COMPLETE": 1, "INCOMPLETE": 1, "TECHNICAL_PROBLEM": 1,
    }
    assert summary["paired_rater_descriptives_not_accuracy"]["response_status_by_annotator"]["annotator_a"]["viewpoint_explicit_unknown_count"] == 1
    assert summary["paired_rater_descriptives_not_accuracy"]["response_status_by_annotator"]["annotator_a"]["technical_problem_count"] == 1
    assert summary["paired_rater_descriptives_not_accuracy"]["exact_or_numeric_agreement_by_field"][NUMERIC_FIELDS[0]] == {
        "comparable_count": 1, "same_count": 1, "different_count": 0, "not_comparable_count": 2,
    }
    assert summary["annotation_cohorts"]["phase4_original_500"]["source_field_distributions"]["pattern_visibility"] == {
        "raw_category_counts": {"UNKNOWN": 1}, "missing_value_count": 0, "explicit_unknown_count": 1,
    }
    assert summary["annotation_cohorts"]["phase4_original_500"]["source_field_distributions"]["side_visibility"]["missing_value_count"] == 1
    assert summary["phase4_phase6_overlap"] == {
        "shared_provider_image_count": 0, "shared_provider_identity_count": 1,
    }
    assert summary["phase7a_index"]["status"] == "DERIVATIVE_INDEX_NOT_ADDITIONAL_EXAMPLES"
    assert summary["phase7a_index"]["row_count"] == 2
    assert summary["allocation_feasibility"]["allocation_semantics"] == "CANDIDATES_ONLY_NOT_LEARNING_ROLES"
    assert summary["roles_assigned"] is False


def test_phase4_packet_import_recovers_exact_bytes_and_reuses_them(tmp_path):
    root, _, registry, image_data, phase4_rows = _phase4_archive_fixture(tmp_path)
    source_archive = json.loads(registry.read_text(encoding="utf-8"))["supplemental_sources"][0]
    archive_path = Path(source_archive["source_repository"]) / source_archive["phase4_packet_archives"][0]["source_relative_path"]
    original_archive = archive_path.read_bytes()

    first = copy_registered_resources(registry, "fixture")
    second = copy_registered_resources(registry, "fixture")

    assert first["phase4_packet_archive_count"] == 1
    assert first["phase4_packet_image_count"] == len(image_data)
    assert first["phase4_packet_images_copied_count"] == len(image_data)
    assert first["phase4_packet_images_reused_count"] == 0
    assert second["phase4_packet_images_copied_count"] == 0
    assert second["phase4_packet_images_reused_count"] == len(image_data)
    assert archive_path.read_bytes() == original_archive
    for row in phase4_rows:
        assert (root / row["review_image_path_local"]).read_bytes() == image_data[row["expanded_image_id"]]


def test_phase4_packet_hash_failure_preflights_before_any_copy(tmp_path):
    root, _, registry, _, _ = _phase4_archive_fixture(tmp_path)
    record = json.loads(registry.read_text(encoding="utf-8"))
    record["supplemental_sources"][0]["phase4_packet_archives"][0]["sha256"] = "0" * 64
    registry.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="Phase4 packet archive hash mismatch"):
        copy_registered_resources(registry, "fixture")

    assert not (root / "data/interim/review/p4.jpg").exists()
    manifest_copy = root / "data/labels/czechlynx/annotation_batches_completed/batch_001/phase4a_czechlynx_batch_001_completed_manifest.csv"
    assert not manifest_copy.exists()


@pytest.mark.parametrize(
    ("destination_kind", "message"),
    [("conflict", "destination conflicts"), ("symlink", "contains a symlink")],
)
def test_phase4_packet_destination_conflicts_preflight_all_images(tmp_path, destination_kind, message):
    root, _, registry, _, phase4_rows = _phase4_archive_fixture(tmp_path, two_images=True)
    first_destination = root / phase4_rows[0]["review_image_path_local"]
    later_destination = root / phase4_rows[1]["review_image_path_local"]
    later_destination.parent.mkdir(parents=True, exist_ok=True)
    if destination_kind == "conflict":
        later_destination.write_bytes(b"different bytes")
    else:
        external = tmp_path / "external.jpg"
        external.write_bytes(b"external bytes")
        later_destination.symlink_to(external)

    with pytest.raises(ValueError, match=message):
        copy_registered_resources(registry, "fixture")

    assert not first_destination.exists()


def _rewrite_packet_manifest(registry_path, rows):
    record = json.loads(registry_path.read_text(encoding="utf-8"))
    entry = record["supplemental_sources"][0]
    source = Path(entry["source_repository"])
    archive_spec = entry["phase4_packet_archives"][0]
    archive_path = source / archive_spec["source_relative_path"]
    original = zipfile.ZipFile(archive_path)
    archive_stream = io.BytesIO()
    manifest_stream = io.StringIO(newline="")
    writer = csv.DictWriter(manifest_stream, fieldnames=["expanded_image_id", "image_filename"])
    writer.writeheader()
    writer.writerows(rows)
    with original, zipfile.ZipFile(archive_stream, "w", compression=zipfile.ZIP_STORED) as rewritten:
        rewritten.writestr("batch_manifest.csv", manifest_stream.getvalue().encode())
        for name in original.namelist():
            if name != "batch_manifest.csv":
                rewritten.writestr(name, original.read(name))
        for row in rows:
            member = f"images/{row['image_filename']}"
            if member not in original.namelist():
                rewritten.writestr(member, b"new member")
    data = archive_stream.getvalue()
    archive_path.write_bytes(data)
    archive_spec["sha256"] = hashlib.sha256(data).hexdigest()
    registry_path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [("duplicate", "duplicate expanded_image_id"), ("mismatch", "unknown expanded_image_id")],
)
def test_phase4_packet_manifest_ids_are_unique_and_match_aggregate(tmp_path, mutation, message):
    _, _, registry, _, phase4_rows = _phase4_archive_fixture(tmp_path)
    rows = [{
        "expanded_image_id": row["expanded_image_id"],
        "image_filename": f"{row['expanded_image_id']}.jpg",
    } for row in phase4_rows]
    if mutation == "duplicate":
        rows.append(dict(rows[0]))
    else:
        rows[0] = {"expanded_image_id": "unknown_image", "image_filename": "unknown_image.jpg"}
    _rewrite_packet_manifest(registry, rows)

    with pytest.raises(ValueError, match=message):
        copy_registered_resources(registry, "fixture")


def test_image_factor_supervision_preserves_source_masks_bindings_and_phase4_version(tmp_path):
    root, inventory, registry, _, phase4_rows = _phase4_archive_fixture(
        tmp_path, two_images=True, changed=True,
    )
    copy_registered_resources(registry, "fixture")
    resources = load_legacy_resources(root, inventory)
    next(
        record for record in resources["cohorts"]["phase4_original_500"]["records"]
        if record["expanded_image_id"] == "cohort_p4"
    )["source_binding"]["file_available"] = False

    dataset = prepare_image_factor_supervision(resources, registry, "fixture")
    records = {record["expanded_image_id"]: record for record in dataset["records"]}
    unchanged = records["cohort_p4"]
    changed = records["cohort_p4_b"]
    phase6 = records["cohort_p6"]

    assert dataset["schema_version"] == "pferi.image_factor_supervision.1"
    assert dataset["purpose"] == "ORIGINAL_TASK_AUXILIARY"
    assert dataset["roles_assigned"] is False
    assert dataset["current_e_targets_derived"] is False
    assert unchanged["targets"]["pattern_visibility"] == "UNKNOWN"
    assert unchanged["target_mask"]["pattern_visibility"] is True
    assert unchanged["targets"]["side_visibility"] == ""
    assert unchanged["target_mask"]["side_visibility"] is False
    assert unchanged["source_binding"]["image_id"] == "source_a1"
    assert unchanged["source_binding"]["source"] == "snpa"
    assert unchanged["source_binding"]["encounter_id"] == "enc_a"
    assert unchanged["source_binding"]["file_available"] is False
    assert changed["phase4_version_changed_fields"] == ["pattern_visibility"]
    assert not any(changed["target_mask"].values())
    assert phase6["input"]["condition"] == "UNVERIFIED_PHASE6_REVIEW_IMAGE"
    assert phase6["input"]["path"] == "data/review/p6.jpg"
    assert phase6["source_annotation_status"] == "needs_review"
    assert not any(phase6["target_mask"].values())
    assert "phase6_input_condition_unverified" in phase6["blocked_reasons"]
    assert "annotation_status_not_complete" in phase6["blocked_reasons"]
    assert dataset["inputs"]["phase4_version"]["changed_row_count"] == 1
    assert dataset["inputs"]["phase4_version"]["changed_cell_count"] == 1
    assert dataset["counts_by_cohort"]["phase6_unique_500"]["ready_record_count"] == 0


def test_image_factor_supervision_rejects_loaded_files_not_bound_by_registry(tmp_path):
    root, inventory, registry, _, _ = _phase4_archive_fixture(tmp_path)
    copy_registered_resources(registry, "fixture")
    resources = load_legacy_resources(root, inventory)
    record = json.loads(registry.read_text(encoding="utf-8"))
    record["supplemental_sources"][0]["source_snapshot_sha256"][FILES["phase4_original_500"]] = "0" * 64
    registry.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="loaded legacy source file .* hash mismatch"):
        prepare_image_factor_supervision(resources, registry, "fixture")


@pytest.mark.parametrize(
    ("status", "uncertainty", "reason"),
    [
        ("needs_review", "no", "annotation_status_not_complete"),
        ("complete", "yes", "source_uncertainty_not_no"),
        ("complete", "", "source_uncertainty_missing"),
    ],
)
def test_image_factor_supervision_masks_unresolved_source_flags(tmp_path, status, uncertainty, reason):
    root, inventory, registry, _, _ = _phase4_archive_fixture(
        tmp_path, annotation_status=status, uncertainty_flag=uncertainty,
    )
    copy_registered_resources(registry, "fixture")
    dataset = prepare_image_factor_supervision(load_legacy_resources(root, inventory), registry, "fixture")
    record = next(row for row in dataset["records"] if row["cohort"] == "phase4_original_500")
    assert record["input"]["status"] == "VERIFIED_MATCH"
    assert record["phase4_version_changed_fields"] == []
    assert reason in record["blocked_reasons"]
    assert not any(record["target_mask"].values())


def test_image_factor_supervision_rejects_changed_reviewed_bytes(tmp_path):
    root, inventory, registry, _, rows = _phase4_archive_fixture(tmp_path)
    copy_registered_resources(registry, "fixture")
    (root / rows[0]["review_image_path_local"]).write_bytes(b"changed reviewed image")
    with pytest.raises(ValueError, match="Phase4 reviewed display hash mismatch"):
        prepare_image_factor_supervision(load_legacy_resources(root, inventory), registry, "fixture")


def test_identity_allocation_conserves_pairs_and_excludes_cross_role_pairs(tmp_path):
    root, inventory, _ = _fixture(tmp_path)
    resources = load_legacy_resources(root, inventory)
    capacity = summarize_legacy_resources(resources, inventory)
    allocation = capacity["allocation_feasibility"]
    candidate = allocation["methods"]["identity_assignment"]["by_k"]["2"]

    assert allocation["seed"] == 20261019
    assert allocation["k_candidates"] == [2, 3, 5]
    assert allocation["methods"]["identity_assignment"]["seed_used"] is True
    fold_by_identity = candidate["candidate_fold_by_identity"]
    assert fold_by_identity["lynx_a"] != fold_by_identity["lynx_b"]
    assert fold_by_identity["lynx_c"] != fold_by_identity["lynx_d"]
    for fold in candidate["folds"]:
        pair_ids = fold["pair_ids_by_role"]
        all_roles = [*pair_ids["fitting"], *pair_ids["validation"], *pair_ids["excluded_cross_role"]]
        assert sorted(all_roles) == ["pair_1", "pair_2", "pair_3"]
        assert len(all_roles) == len(set(all_roles))
        held_out = {identity for identity, assigned_fold in fold_by_identity.items() if assigned_fold == fold["fold"]}
        for pair in resources["pairs"]:
            pair_id = pair["raw_linkage"]["canonical_pair_id"]
            endpoint_ids = {
                pair["left"]["image"]["provider_binding"]["individual_id"],
                pair["right"]["image"]["provider_binding"]["individual_id"],
            }
            if pair_id in pair_ids["validation"]:
                assert endpoint_ids <= held_out
            elif pair_id in pair_ids["excluded_cross_role"]:
                assert len(endpoint_ids & held_out) == 1
            else:
                assert not endpoint_ids & held_out
    assert candidate["oof_validation_union"]["pair_ids"] == ["pair_1"]
    assert candidate["never_validated_pair_ids"] == ["pair_2", "pair_3"]


def test_intact_component_allocation_is_deterministic_and_preserves_source_support(tmp_path):
    root, inventory, _ = _fixture(tmp_path)
    resources = load_legacy_resources(root, inventory)
    next(
        row for row in resources["execution_images"] if row["image_id"] == "image_d1"
    )["provider_binding"]["encounter_id"] = "UNKNOWN"
    summary = summarize_legacy_resources(resources, inventory)
    reversed_resources = {
        **resources,
        "execution_images": list(reversed(resources["execution_images"])),
        "pairs": list(reversed(resources["pairs"])),
    }
    reversed_summary = summarize_legacy_resources(reversed_resources, inventory)
    candidate = summary["allocation_feasibility"]["methods"]["intact_identity_components"]["by_k"]["2"]
    reversed_candidate = reversed_summary["allocation_feasibility"]["methods"]["intact_identity_components"]["by_k"]["2"]

    assert candidate == reversed_candidate
    assert (
        summary["allocation_feasibility"]["methods"]["identity_assignment"]["by_k"]["2"]
        == reversed_summary["allocation_feasibility"]["methods"]["identity_assignment"]["by_k"]["2"]
    )
    assert candidate["candidate_fold_by_identity"] == {
        "lynx_a": "fold_1", "lynx_b": "fold_1", "lynx_c": "fold_2", "lynx_d": "fold_2",
    }
    assert candidate["oof_validation_union"]["pair_ids"] == ["pair_1", "pair_2", "pair_3"]
    assert candidate["never_validated_pair_ids"] == []
    for fold in candidate["folds"]:
        pair_ids = fold["pair_ids_by_role"]
        assert pair_ids["excluded_cross_role"] == []
        assert sorted([*pair_ids["fitting"], *pair_ids["validation"]]) == [
            "pair_1", "pair_2", "pair_3",
        ]

    support = candidate["oof_validation_union"]["support"]
    assert support["pair_identity_reference_comparison_counts"] == {
        "SAME": 1, "DIFF": 2, "UNKNOWN": 0,
    }
    assert support["provider_support"]["unique_image_count"] == 5
    assert support["provider_support"]["unique_identity_count"] == 4
    assert support["provider_support"]["known_source_encounter_group_count"] == 3
    assert support["provider_support"]["unknown_encounter_image_count"] == 1
    assessor_a = support["assessor_support"]["annotator_a"]
    assessor_b = support["assessor_support"]["annotator_b"]
    assert assessor_a["annotation_completeness_status_counts"] == {
        "COMPLETE": 1, "MISSING": 1, "TECHNICAL_PROBLEM": 1,
    }
    assert assessor_b["annotation_completeness_status_counts"] == {
        "COMPLETE": 1, "INCOMPLETE": 1, "TECHNICAL_PROBLEM": 1,
    }
    assert assessor_b["numeric_fields"][NUMERIC_FIELDS[0]] == {
        "observed_count": 1, "distinct_value_count": 1,
    }
    assert assessor_b["viewpoint_category_counts"] == {
        "": 1, "partial": 1, "unknown": 1,
    }
    component_allocations = summary["allocation_feasibility"]["methods"]["intact_identity_components"]["by_k"]
    assert component_allocations["3"]["status"] == "UNSUPPORTED_K"
    assert component_allocations["5"]["status"] == "UNSUPPORTED_K"
    assert summary["allocation_feasibility"]["methods"]["identity_assignment"]["by_k"]["5"]["status"] == "UNSUPPORTED_K"


def test_allocation_reports_encounter_and_verified_hash_crossings(tmp_path):
    root, inventory, _ = _fixture(tmp_path)
    resources = load_legacy_resources(root, inventory)
    images = {row["image_id"]: row for row in resources["execution_images"]}
    images["image_c1"]["provider_binding"]["encounter_id"] = "enc_a"
    images["image_c1"]["display_file"]["sha256"] = images["image_a1"]["display_file"]["sha256"]
    capacity = summarize_legacy_resources(resources, inventory)
    candidate = capacity["allocation_feasibility"]["methods"]["intact_identity_components"]["by_k"]["2"]

    assert all(fold["fitting_validation_overlap"]["known_source_encounter_group_overlap_count"] == 1 for fold in candidate["folds"])
    assert all(fold["fitting_validation_overlap"]["verified_display_hash_overlap_count"] == 1 for fold in candidate["folds"])
    assert all(fold["fitting_validation_overlap"]["near_duplicates"] == "NOT_ASSESSED" for fold in candidate["folds"])


def test_allocation_generation_is_blocked_when_any_provider_binding_is_unbound(tmp_path):
    root, inventory, _ = _fixture(tmp_path)
    resources = load_legacy_resources(root, inventory)
    resources["execution_images"][0]["provider_binding"] = {
        "status": "UNBOUND", "reason": "fixture_unbound",
    }
    capacity = summarize_legacy_resources(resources, inventory)
    allocation = capacity["allocation_feasibility"]

    assert allocation["status"] == "CANDIDATE_GENERATION_BLOCKED_UNBOUND_PROVIDER_BINDINGS"
    assert allocation["block_reason"]["unbound_image_count"] == 1
    assert allocation["block_reason"]["unbound_reasons"] == {"fixture_unbound": 1}
    for method in allocation["methods"].values():
        assert all(
            result["status"] == "BLOCKED_UNBOUND_PROVIDER_BINDINGS"
            for result in method["by_k"].values()
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate_packet", "duplicate annotation_packet_id"),
        ("unknown_response", "unknown packet IDs"),
        ("out_of_range", "must be finite and in \\[0, 1\\]"),
        ("technical_value", "numeric values despite a technical problem"),
        ("technical_viewpoint", "viewpoint value despite a technical problem"),
        ("invalid_viewpoint", "must be one of"),
        ("unsupported_version", "unsupported instrument_version"),
        ("unsupported_form_version", "unsupported annotation_form_schema_version"),
        ("blank_asset_token", "blank 'left_asset_token'"),
        ("packet_token_mismatch", "asset tokens disagree"),
        ("missing_image", "display file is missing"),
        ("corrupt_image", "display hash mismatch"),
    ],
)
def test_legacy_adapter_rejects_inconsistent_ids_values_and_display_files(tmp_path, mutation, message):
    root, inventory, _ = _fixture(tmp_path)
    if mutation == "duplicate_packet":
        path = root / FILES["packets"]
        rows = _read_csv(path)
        _rewrite_csv(path, [*rows, rows[0]])
    elif mutation in {
        "unknown_response", "out_of_range", "technical_value", "technical_viewpoint", "invalid_viewpoint",
    }:
        path = root / FILES["responses_a"]
        rows = _read_csv(path)
        if mutation == "unknown_response":
            rows.append({**rows[0], "annotation_packet_id": "packet_unknown", "raw_annotation_response_id": "response_unknown"})
        elif mutation == "out_of_range":
            rows[0][NUMERIC_FIELDS[0]] = "1.05"
        elif mutation == "technical_value":
            rows[1][NUMERIC_FIELDS[0]] = "0.10"
        elif mutation == "technical_viewpoint":
            rows[1]["viewpoint_compatibility_class"] = "unknown"
        else:
            rows[0]["viewpoint_compatibility_class"] = "maybe"
        _rewrite_csv(path, rows)
    elif mutation in {"unsupported_version", "unsupported_form_version"}:
        path = root / FILES["packets"]
        rows = _read_csv(path)
        field = "instrument_version" if mutation == "unsupported_version" else "annotation_form_schema_version"
        rows[0][field] = "unsupported"
        _rewrite_csv(path, rows)
    elif mutation == "blank_asset_token":
        path = root / FILES["packets"]
        rows = _read_csv(path)
        rows[0]["left_asset_token"] = " "
        _rewrite_csv(path, rows)
    elif mutation == "packet_token_mismatch":
        path = root / FILES["linkage"]
        rows = _read_csv(path)
        rows[0]["left_asset_token"] = "different-token"
        _rewrite_csv(path, rows)
    elif mutation == "missing_image":
        (root / "data/frozen/pferi_v2/lynx-wild/images/image_a1.jpg").unlink()
    else:
        (root / "data/frozen/pferi_v2/lynx-wild/images/image_a1.jpg").write_bytes(b"corrupt")

    with pytest.raises(ValueError, match=message):
        load_legacy_resources(root, inventory)


def _cli_resources(tmp_path):
    root, _, _ = _fixture(tmp_path)
    providers = [
        _provider_row("source_a1", "lynx_a", "enc_a"),
        _provider_row("source_a2", "lynx_a", "enc_a"),
        _provider_row("source_b1", "lynx_b", "enc_b"),
        _provider_row("source_c1", "lynx_c", "enc_c"),
        _provider_row("source_d1", "lynx_d", "enc_d"),
    ]
    image_root = tmp_path / "local_data/czechlynx"
    for row in providers:
        image = image_root / row["path"]
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"provider image bytes")
    metadata = image_root / "czechlynx_real.csv"
    _write_csv(metadata, providers)
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": [], "individual_ids": [],
        "historical_access": "UNKNOWN", "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    config = tmp_path / "resources.yaml"
    config.write_text(yaml.safe_dump({
        "paths": {
            "metadata_csv": str(metadata), "image_root": str(image_root),
            "exposure": str(exposure),
        },
        "reference_basis": "PROVIDER_EXPERT_CURATED",
        "independent_field_validation": "NOT_ESTABLISHED",
    }), encoding="utf-8")
    return root, config


def test_legacy_cli_prints_json_readonly_and_enforces_mode_exclusivity(tmp_path):
    root, config = _cli_resources(tmp_path)
    before = _snapshot(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [
        sys.executable, str(SCRIPT), "--config", str(config),
        "--legacy-resources", str(root),
    ]
    completed = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    audit = json.loads(completed.stdout)
    assert audit["schema_version"] == "pferi.legacy_resource_capacity.1"
    assert audit["capacity"]["roles_assigned"] is False
    assert audit["capacity"]["pair_capacity"]["pair_count"] == 3
    assert audit["capacity"]["allocation_feasibility"]["status"] == "CANDIDATE_METADATA_AVAILABLE"
    assert audit["inputs"]["verified_legacy_display_images"]["count"] == 5
    assert _snapshot(tmp_path) == before

    exclusive = subprocess.run(
        [*command, "--supervision"], cwd=tmp_path, env=environment, capture_output=True, text=True
    )
    assert exclusive.returncode == 2

    config_values = yaml.safe_load(config.read_text(encoding="utf-8"))
    exposure_path = Path(config_values["paths"]["exposure"])
    original_exposure = exposure_path.read_text(encoding="utf-8")
    exposure = json.loads(original_exposure)
    exposure["image_ids"] = ["source_a1"]
    exposure["individual_ids"] = []
    exposure_path.write_text(json.dumps(exposure), encoding="utf-8")
    mismatched_exposure = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True
    )
    exposure_path.write_text(original_exposure, encoding="utf-8")
    assert mismatched_exposure.returncode != 0
    assert "exposure individual_ids do not agree" in mismatched_exposure.stderr
    assert "not allowed with argument" in exclusive.stderr
    assert _snapshot(tmp_path) == before


def test_legacy_auxiliary_cli_requires_legacy_resources_and_emits_dataset(tmp_path, capsys):
    cli = runpy.run_path(str(SCRIPT), run_name="legacy_auxiliary_cli")
    with pytest.raises(SystemExit) as error:
        cli["main"](["--legacy-auxiliary"])
    assert error.value.code == 2
    assert "--legacy-auxiliary requires --legacy-resources" in capsys.readouterr().err

    root, config = _cli_resources(tmp_path)
    calls = []

    def prepare(resources, registry_path, source_id):
        calls.append((resources["source_root"], registry_path, source_id))
        return {
            "schema_version": "pferi.image_factor_supervision.1",
            "purpose": "ORIGINAL_TASK_AUXILIARY",
            "inputs": {},
            "records": [],
        }

    cli["main"].__globals__["prepare_image_factor_supervision"] = prepare
    before = _snapshot(tmp_path)
    assert cli["main"]([
        "--config", str(config), "--legacy-resources", str(root), "--legacy-auxiliary",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["schema_version"] == "pferi.image_factor_supervision.1"
    assert output["purpose"] == "ORIGINAL_TASK_AUXILIARY"
    assert output["git_commit"]
    assert output["implementation_sha256"]["src/pferi/data/legacy.py"]
    assert output["inputs"]["resources_config"] == {
        "path": str(config.resolve()), "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }
    assert output["inputs"]["metadata_csv"]["path"]
    assert output["inputs"]["recorded_exposure"]["sha256"]
    assert calls == [(
        str(root.resolve()), ROOT / "sources/migration.json",
        "legacy_candidate_supervision_resources_2026-10-19",
    )]
    assert _snapshot(tmp_path) == before


class _AuditCell:
    def __init__(self, value, formula=None):
        self.value = value
        self.formula = formula


_AuditNumberCell = type("NumberCell", (_AuditCell,), {})
_AuditTextCell = type("TextCell", (_AuditCell,), {})
_AuditEmptyCell = type("EmptyCell", (_AuditCell,), {})
_AuditErrorCell = type("ErrorCell", (_AuditCell,), {})


class _AuditTable:
    name = "Data"

    def __init__(self, rows):
        self._rows = rows

    def rows(self):
        return self._rows


class _AuditSheet:
    name = "Sheet 1"

    def __init__(self, table):
        self.tables = [table]


class _AuditDocument:
    documents = {}

    def __init__(self, path):
        import warnings
        self.sheets = self.documents[Path(path).name]
        if Path(path).name == "manual.numbers":
            warnings.warn("Unsupported version '26.3.1'", RuntimeWarning)


def _audit_table_rows(rows):
    def cell(value, kind=_AuditTextCell, formula=None):
        return kind(value, formula)

    return [
        [cell("id"), cell("label"), cell("blank"), cell("zero"), cell("number"), cell("text"), cell("error")],
        [cell("b"), cell("UNKNOWN"), cell(None, _AuditEmptyCell), cell(0, _AuditNumberCell),
         cell(2.0, _AuditNumberCell, "=1+1"), cell("same"), cell(None, _AuditErrorCell)],
        [cell("a"), cell("UNKNOWN" if rows == "manual" else "changed"), cell(None, _AuditEmptyCell),
         cell(0, _AuditNumberCell), cell(2.0, _AuditNumberCell),
         cell("02"), cell(None, _AuditErrorCell)],
    ]


def _audit_fixture(root):
    mapping = (
        {
            "source_id": "czechlynx_expanded_manual_review",
            "numbers": "manual.numbers",
            "csv_candidates": ("shared.csv",),
            "key": "id",
            "label_fields": ("label", "blank", "zero", "number", "text", "error"),
        },
        {
            "source_id": "czechlynx_expanded_current",
            "numbers": "current.numbers",
            "csv_candidates": ("shared.csv",),
            "key": "id",
            "label_fields": ("label", "blank", "zero", "number", "text", "error"),
        },
    )
    _AuditDocument.documents = {}
    for name, row_kind in (("manual.numbers", "manual"), ("current.numbers", "current")):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        _AuditDocument.documents[name] = [_AuditSheet(_AuditTable(_audit_table_rows(row_kind)))]
    csv_path = root / "shared.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["id", "label", "blank", "zero", "number", "text", "error"]
    rows = [
        {"id": "a", "label": "UNKNOWN", "blank": "", "zero": "0.0", "number": "2", "text": "2", "error": ""},
        {"id": "b", "label": "UNKNOWN", "blank": "", "zero": "0", "number": "2.0", "text": "same", "error": ""},
    ]
    _write_csv(csv_path, rows, headers)
    return mapping


def test_native_workbook_audit_compares_typed_values_by_id_without_writing(tmp_path, monkeypatch):
    import pferi.data.legacy as legacy

    mapping = _audit_fixture(tmp_path)
    before = _snapshot(tmp_path)
    fake_parser = types.ModuleType("numbers_parser")
    fake_parser.Document = _AuditDocument
    monkeypatch.setitem(sys.modules, "numbers_parser", fake_parser)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "4.18.5")
    monkeypatch.setattr(legacy, "NATIVE_WORKBOOK_MAPPING", mapping)

    audit = audit_native_workbooks(tmp_path, repository_root=ROOT)

    assert audit["runtime"]["numbers_parser"] == "4.18.5"
    assert audit["admission"] == {
        "current_roles": "UNASSIGNED",
        "current_e_targets_derived": False,
        "training_admission": "NOT_PERFORMED",
    }
    manual = audit["native_workbooks"]["czechlynx_expanded_manual_review"]
    assert manual["parser_warning_count"] == 1
    assert manual["parser_warnings"] == [{
        "category": "RuntimeWarning", "message": "Unsupported version '26.3.1'",
    }]
    assert manual["formula_count"] == 1
    assert manual["error_cell_count"] == 2
    comparison = audit["csv_comparisons"]["czechlynx_expanded_manual_review"]["shared.csv"]
    assert comparison["record_id_overlap"] == ["a", "b"]
    assert comparison["differing_record_count"] == 1
    assert comparison["differing_records"][0]["record_id"] == "a"
    assert comparison["differing_records"][0]["field_differences"]["text"] == {
        "numbers": {"cell_type": "TextCell", "value": {"type": "str", "value": "02"}, "formula": None},
        "csv": {"cell_type": "CSV", "value": {"type": "str", "value": "2"}},
    }
    assert "blank" not in comparison["differing_records"][0]["field_differences"]
    assert "zero" not in comparison["differing_records"][0]["field_differences"]
    assert "number" not in comparison["differing_records"][0]["field_differences"]
    overlap = audit["expanded_workbook_raw_overlap"]
    assert overlap["record_id_overlap"] == ["a", "b"]
    assert overlap["differing_shared_row_count"] == 1
    assert "independent-observation total" in overlap["interpretation"]
    assert len(audit["inputs"]["manifest"]) == 3
    assert _snapshot(tmp_path) == before


def test_native_workbook_audit_rejects_duplicate_headers_and_record_ids(tmp_path):
    import pferi.data.legacy as legacy

    with pytest.raises(ValueError, match="duplicate headers"):
        legacy._audit_headers(["id", "id"], "fake source")
    with pytest.raises(ValueError, match="blank or non-text header"):
        legacy._audit_headers(["id", " "], "fake source")

    csv_path = tmp_path / "duplicate.csv"
    csv_path.write_text("id,label\na,x\na,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id 'a'"):
        legacy._read_audit_csv(tmp_path, "duplicate.csv", "id")

    native_path = tmp_path / "duplicate.numbers"
    native_path.write_bytes(b"fake")
    rows = [
        [_AuditTextCell("id"), _AuditTextCell("label")],
        [_AuditTextCell("a"), _AuditTextCell("x")],
        [_AuditTextCell("a"), _AuditTextCell("y")],
    ]
    _AuditDocument.documents = {"duplicate.numbers": [_AuditSheet(_AuditTable(rows))]}
    mapping = {
        "source_id": "duplicate",
        "numbers": "duplicate.numbers",
        "key": "id",
        "label_fields": ("label",),
    }
    with pytest.raises(ValueError, match="duplicate id 'a'"):
        legacy._read_audit_numbers(_AuditDocument, tmp_path, mapping)


def test_native_workbook_cli_is_exclusive_and_dispatches_without_writing(tmp_path, capsys):
    cli = runpy.run_path(str(SCRIPT), run_name="native_workbook_audit_cli")
    calls = []

    def audit(root, *, repository_root):
        calls.append((root, repository_root))
        return {"status": "READ_ONLY_SOURCE_COMPARISON"}

    cli["main"].__globals__["audit_native_workbooks"] = audit
    before = _snapshot(tmp_path)
    assert cli["main"](["--native-workbooks", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "READ_ONLY_SOURCE_COMPARISON"}
    assert calls == [(tmp_path, ROOT)]
    assert _snapshot(tmp_path) == before
    with pytest.raises(SystemExit) as error:
        cli["main"](["--native-workbooks", str(tmp_path), "--supervision"])
    assert error.value.code == 2


def _write_transfer_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _transfer_dataset_record(
    cohort, expanded_id, image_id, individual_id, encounter_id, *, masked=False,
    input_status="VERIFIED_MATCH", input_condition="ORIGINAL_PHASE4_PACKET_JPEG",
    blocked_reasons=None, changed_fields=None, targets=None,
):
    values = {field: IMAGE_FACTOR_CLASSES[field][0] for field in IMAGE_FACTOR_CLASSES}
    if targets:
        values.update(targets)
    return {
        "cohort": cohort,
        "expanded_image_id": expanded_id,
        "source_binding": {
            "status": "BOUND", "image_id": image_id, "individual_id": individual_id,
            "source": "snpa", "encounter_id": encounter_id,
        },
        "source_annotation_status": "complete",
        "source_uncertainty_flag": "no",
        "targets": values,
        "target_mask": {field: not masked for field in IMAGE_FACTOR_CLASSES},
        "input": {
            "path": f"{expanded_id}.jpg", "sha256": hashlib.sha256(expanded_id.encode()).hexdigest(),
            "condition": input_condition, "status": input_status,
        },
        "phase4_version_changed_fields": changed_fields or [],
        "blocked_reasons": blocked_reasons or [],
    }


def _transfer_summary(records):
    output = {}
    for cohort in sorted({record["cohort"] for record in records}):
        rows = [record for record in records if record["cohort"] == cohort]
        output[cohort] = {
            "record_count": len(rows),
            "ready_record_count": sum(any(record["target_mask"].values()) for record in rows),
            "blocked_record_count": sum(not any(record["target_mask"].values()) for record in rows),
            "target_count_by_field": {
                field: sum(record["target_mask"][field] for record in rows)
                for field in IMAGE_FACTOR_CLASSES
            },
            "blocked_reason_counts": dict(sorted(Counter(
                reason for record in rows for reason in record["blocked_reasons"]
            ).items())),
        }
    return output


def _transfer_binding(image_id, individual_id, encounter_id, source="snpa"):
    return {
        "status": "BOUND", "image_id": image_id, "individual_id": individual_id,
        "source": source, "encounter_id": encounter_id,
        "file_available": True, "metadata_eligible": True,
    }


def _transfer_observation(role, case_id, left, right):
    return {
        "group_id": f"group_{case_id}", "role": role,
        "source_sample": {
            "targets": {field: "YES" for field in COMPONENT_FIELDS},
            "source": {
                "case_id": case_id, "assessor_id": "assessor_a",
                "resolution_status": "UNADJUDICATED",
            },
            "independent_reference": False,
            "input_bindings": {"a": left, "b": right},
        },
    }


def _transfer_fixture(tmp_path, *, model_spec_override=None):
    dataset_path = tmp_path / "legacy_auxiliary.json"
    dataset_records = [
        _transfer_dataset_record(
            "phase4_original_500", "aux_fit", "img_aux_fit", "id_shared", "enc_shared",
            targets={"pattern_visibility": "none"},
        ),
        _transfer_dataset_record(
            "phase4_original_500", "aux_validation", "img_aux_validation", "id_validation", "enc_validation",
            targets={"side_visibility": "left"},
        ),
        _transfer_dataset_record(
            "phase4_original_500", "phase4_masked", "img_masked", "id_masked", "enc_masked",
            masked=True, blocked_reasons=["phase4_annotation_version_discrepancy"],
            changed_fields=["pattern_visibility"],
            targets={"pattern_visibility": "unknown", "side_visibility": ""},
        ),
        _transfer_dataset_record(
            "phase6_unique_500", "phase6_unverified", "img_phase6", "id_phase6", "enc_phase6",
            masked=True, input_status="UNVERIFIED", input_condition="UNVERIFIED_PHASE6_REVIEW_IMAGE",
            blocked_reasons=["phase6_input_condition_unverified"],
            targets={"occlusion_level": "partial"},
        ),
    ]
    dataset = {
        "schema_version": "pferi.image_factor_supervision.1",
        "purpose": "ORIGINAL_TASK_AUXILIARY",
        "source_id": "legacy_candidate_supervision_resources_2026-10-19",
        "generated_at_utc": "2026-01-01T00:00:00Z", "git_commit": "a" * 40,
        "implementation_sha256": {"src/pferi/data/legacy.py": "b" * 64},
        "roles_assigned": False, "current_e_targets_derived": False,
        "counts_by_cohort": _transfer_summary(dataset_records), "records": dataset_records,
    }
    _write_transfer_json(dataset_path, dataset)
    dataset_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    model_spec = model_spec_override if model_spec_override is not None else {
        "id": DINOV2_MODEL_ID, "revision": DINOV2_MODEL_REVISION, "hidden_size": 384,
        "input_size": 448, "num_hidden_layers": 12, "patch_size": 14,
    }
    classes = {field: list(values) for field, values in IMAGE_FACTOR_CLASSES.items()}
    config_sha = "c" * 64
    selected = []
    for record_id, split in (("aux_fit", "fit"), ("aux_validation", "validation")):
        record = next(row for row in dataset_records if row["expanded_image_id"] == record_id)
        selected.append({
            "record_id": record_id, "split": split, "cohort": record["cohort"],
            "project_relative_path": f"local_data/learning/legacy/{record['input']['path']}",
            "sha256": record["input"]["sha256"], "source_binding": record["source_binding"],
            "targets": record["targets"], "target_mask": record["target_mask"],
        })
    aux_root = tmp_path / "auxiliary_run"
    aux_plan = {
        "schema_version": "pferi.auxiliary_training_plan.1",
        "pipeline_version": "pferi.auxiliary_training.1",
        "dataset": {
            "project_relative_path": "local_data/learning/legacy_auxiliary.json",
            "record_count": len(dataset_records), "schema_version": dataset["schema_version"],
            "sha256": dataset_sha, "source_id": dataset["source_id"],
        },
        "config": {"dataset": "local_data/learning/legacy_auxiliary.json", "model": model_spec},
        "config_sha256": config_sha, "classes": classes, "selected_records": selected,
        "source_selection": {
            "selected_count": 2, "fit_count": 1, "validation_count": 1,
            "fit_identity_count": 1, "validation_identity_count": 1,
            "selected_identity_count": 2, "future_locked_test": False,
        },
        "fingerprints": {
            "config_sha256": config_sha, "dataset_sha256": dataset_sha,
            "git_base_commit": "a" * 40,
            "implementation_sha256": {"src/pferi/auxiliary_training.py": "d" * 64},
        },
    }
    _write_transfer_json(aux_root / "plan.json", aux_plan)
    aux_plan_sha = hashlib.sha256(
        json.dumps(aux_plan, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    tensor_path = aux_root / "checkpoint" / "checkpoint.safetensors"
    tensor_path.parent.mkdir(parents=True, exist_ok=True)
    tensor_path.write_bytes(b"binary dummy auxiliary checkpoint")
    tensor_sha = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
    checkpoint = {
        "schema_version": "pferi.image_factor_auxiliary_encoder.checkpoint.1",
        "model_version": "pferi.image_factor_auxiliary_encoder.1",
        "role": "AUXILIARY_ENCODER_NOT_COMPLETE_E", "model_spec": model_spec,
        "classes": classes, "trainable_names": [f"parameter_{index}" for index in range(32)],
        "tensor_sha256": tensor_sha,
    }
    _write_transfer_json(aux_root / "checkpoint" / "checkpoint.json", checkpoint)
    aux_report = {
        "schema_version": "pferi.auxiliary_training_report.1",
        "status": "COMPLETED", "decision": "NO_IMPROVEMENT_UNDER_FIXED_RUN",
        "plan_sha256": aux_plan_sha,
    }
    _write_transfer_json(aux_root / "report.json", aux_report)
    artifacts = {
        relative: hashlib.sha256((aux_root / relative).read_bytes()).hexdigest()
        for relative in (
            "plan.json", "report.json", "checkpoint/checkpoint.json", "checkpoint/checkpoint.safetensors",
        )
    }
    _write_transfer_json(aux_root / "run.json", {
        "schema_version": "pferi.auxiliary_training_run.1",
        "pipeline_version": aux_plan["pipeline_version"], "status": "COMPLETED", "stage": "COMPLETED",
        "process_exit_code": 0, "failure": None, "started_at_utc": "2026-01-01T00:00:00Z",
        "finished_at_utc": "2026-01-01T00:01:00Z", "git_commit": "a" * 40,
        "config_path": "configs/auxiliary_training.yaml", "config_sha256": config_sha,
        "plan_sha256": aux_plan_sha, "artifacts": artifacts,
    })

    fit_observation = _transfer_observation(
        "FIT", "fit", _transfer_binding("img_fit_new", "id_shared", "enc_shared"),
        _transfer_binding("img_fit_unknown", "id_fit_other", "UNKNOWN"),
    )
    check_observation = _transfer_observation(
        "CHECK", "check", _transfer_binding("img_aux_fit", "id_shared", "enc_shared"),
        _transfer_binding("img_check_other", "id_check_other", "UNKNOWN"),
    )
    e_run_dir = tmp_path / "evidence_run" / "run"
    e_run_dir.mkdir(parents=True)
    e_plan_manifest = {"metadata_csv": {"path": "metadata.csv", "sha256": "1" * 64}}
    e_config = {"active_heads": ["visibility", "detail", "same_side"], "hidden_dimension": 16}
    e_config_sha = hashlib.sha256(json.dumps(e_config, sort_keys=True).encode()).hexdigest()
    e_plan_manifest_sha = hashlib.sha256(json.dumps(e_plan_manifest, sort_keys=True).encode()).hexdigest()
    source_manifest_sha = "e" * 64
    e_plan = {
        "schema_version": "pferi.partial_evidence_plan.1", "pipeline_version": "pferi.evidence_training.1",
        "generated_at_utc": "2026-01-01T00:00:00Z", "git_commit": "f" * 40,
        "condition": "PARTIAL_SOURCE_AGREEMENT_VDS", "config": e_config,
        "config_sha256": e_config_sha, "input_manifest": e_plan_manifest,
        "input_manifest_sha256": e_plan_manifest_sha,
        "source_input_manifest_sha256": source_manifest_sha,
        "implementation_sha256": {"src/pferi/evidence.py": "2" * 64},
        "observations": [fit_observation, check_observation],
        "role_state_counts": {
            "FIT": {"observation_count": 1}, "CHECK": {"observation_count": 1},
        },
        "extent_status": "NOT_TRAINED", "trainable_parameters": 144385,
    }
    _write_transfer_json(e_run_dir.parent / "plan.json", e_plan)
    fit_manifest = {
        "source_input_manifest_sha256": source_manifest_sha,
        "samples": [{**fit_observation["source_sample"], "dependency_group_id": fit_observation["group_id"]}],
    }
    check_manifest = {
        "source_input_manifest_sha256": source_manifest_sha,
        "samples": [{**check_observation["source_sample"], "dependency_group_id": check_observation["group_id"]}],
    }
    fit_manifest_sha = hashlib.sha256(json.dumps(fit_manifest, sort_keys=True).encode()).hexdigest()
    check_manifest_sha = hashlib.sha256(json.dumps(check_manifest, sort_keys=True).encode()).hexdigest()
    e_checkpoint_path = e_run_dir / "checkpoint.bin"
    e_checkpoint_path.write_bytes(b"binary dummy evidence checkpoint")
    e_checkpoint = {
        "path": "checkpoint.bin", "sha256": hashlib.sha256(e_checkpoint_path.read_bytes()).hexdigest(),
    }
    e_timestamp = "2026-01-01T00:02:00Z"
    e_run = {
        "schema_version": "pferi.evidence_training_run.2", "pipeline_version": "pferi.evidence_training.1",
        "status": "COMPLETED_SOURCE_FIT", "generated_at_utc": e_timestamp, "git_commit": "f" * 40,
        "failure": None, "config": e_config, "config_sha256": e_config_sha,
        "input_manifest": fit_manifest, "input_manifest_sha256": fit_manifest_sha,
        "check_input_manifest": check_manifest, "check_input_manifest_sha256": check_manifest_sha,
        "active_heads": ["visibility", "detail", "same_side"],
        "model_spec": {"embedding_dimension": 2152}, "checkpoint": e_checkpoint,
        "implementation_sha256": {"src/pferi/evidence.py": "3" * 64},
    }
    _write_transfer_json(e_run_dir / "run.json", e_run)
    e_report = {
        "schema_version": "pferi.evidence_training_report.2", "pipeline_version": "pferi.evidence_training.1",
        "status": e_run["status"], "generated_at_utc": e_timestamp, "git_commit": "f" * 40,
        "run_record_sha256": hashlib.sha256((e_run_dir / "run.json").read_bytes()).hexdigest(),
        "config_sha256": e_config_sha, "input_manifest_sha256": fit_manifest_sha,
        "check_input_manifest_sha256": check_manifest_sha, "checkpoint": e_checkpoint,
        "implementation_sha256": e_run["implementation_sha256"],
    }
    _write_transfer_json(e_run_dir / "report.json", e_report)
    return dataset_path, aux_root, e_run_dir


def test_auxiliary_evidence_transfer_inspects_existing_contracts_and_exposure_without_writing(tmp_path):
    dataset_path, auxiliary_run, evidence_run = _transfer_fixture(tmp_path)
    before = _snapshot(tmp_path)
    report = inspect_auxiliary_evidence_transfer(dataset_path, auxiliary_run, evidence_run)
    assert report["status"] == "CONTRACT_AND_SOFTWARE_PREPARATION_ONLY"
    assert report["training_run_admitted"] is False
    assert report["independent_transfer"] is False
    assert report["auxiliary_run"]["selected_records"] == {
        "count": 2, "fit_count": 1, "validation_count": 1,
    }
    support = report["source_dataset"]["counts_by_cohort"]
    assert support["phase4_original_500"]["ready_record_count"] == 2
    assert support["phase4_original_500"]["masked_record_count"] == 1
    assert support["phase4_original_500"]["explicit_unknown_source_value_counts_by_field"]["pattern_visibility"] == 1
    assert support["phase4_original_500"]["missing_source_value_counts_by_field"]["side_visibility"] == 1
    assert support["phase6_unique_500"]["input_status_counts"] == {"UNVERIFIED": 1}
    assert support["phase6_unique_500"]["raw_source_state_counts_by_field"]["occlusion_level"] == {"partial": 1}
    assert report["auxiliary_run"]["checkpoint"]["trainable_name_count"] == 32
    assert report["auxiliary_run"]["checkpoint"]["tensor_file_sha256"]

    image_factor = next(row for row in report["field_catalog"] if row["field"] == "pattern_visibility")
    assert image_factor["transfer_status"] == "AUXILIARY_ONLY"
    assert "none" in image_factor["source_vocabulary"]
    assert "YES/NO/UNKNOWN" in image_factor["why_not_a_direct_e_target"]
    assert len(report["field_catalog"]) == 13
    assert len(report["direct_E_targets"]) == 6
    visibility_a = next(row for row in report["direct_E_targets"] if row["field"] == "visibility_a")
    assert visibility_a["direct_source_observations_by_role"]["FIT"]["raw_state_counts"] == {"YES": 1}
    assert visibility_a["direct_source_observations_by_role"]["FIT"]["resolution_status_counts"] == {
        "UNADJUDICATED": 1,
    }
    common_extent = next(row for row in report["direct_E_targets"] if row["field"] == "common_extent")
    assert common_extent["training_status"] == "NOT_TRAINED"

    matrix = report["exposure"]["overlap_matrix"]
    assert matrix["E_FIT_vs_AUXILIARY_FIT"]["provider_image_id_overlap"] == []
    assert matrix["E_FIT_vs_AUXILIARY_FIT"]["provider_image_id_overlap_count"] == 0
    assert matrix["E_FIT_vs_AUXILIARY_FIT"]["identity_id_overlap"] == ["id_shared"]
    assert matrix["E_FIT_vs_AUXILIARY_FIT"]["identity_id_overlap_count"] == 1
    assert matrix["E_FIT_vs_AUXILIARY_FIT"]["known_source_encounter_overlap"] == [["snpa", "enc_shared"]]
    assert matrix["E_FIT_vs_AUXILIARY_FIT"]["known_source_encounter_overlap_count"] == 1
    assert matrix["E_CHECK_vs_AUXILIARY_FIT"]["provider_image_id_overlap"] == ["img_aux_fit"]
    assert matrix["E_CHECK_vs_AUXILIARY_FIT"]["pixel_equality"] == "NOT_ASSESSED"
    assert report["exposure"]["sets_by_role"]["E_FIT"]["unknown_encounter_image_ids"] == ["img_fit_unknown"]
    assert report["exposure"]["file_digest_comparison"] == "NOT_PERFORMED_DIFFERENT_INPUT_AND_PIXEL_HASH_DOMAINS"
    assert report["software_compatibility"]["primary_future_transfer_contrast"]["trainable_head_parameters_each"] == 25929
    assert report["software_compatibility"]["bridge"]["real_checkpoint_loadability"] == "NOT_ASSESSED_METADATA_ONLY"
    assert report["software_compatibility"]["historical_MiewID_reference"]["trainable_head_parameters"] == 144385
    assert report["software_compatibility"]["historical_MiewID_reference"]["hidden_dimension"] == 16
    assert report["current_implementation_sha256"]["src/pferi/data/legacy.py"]
    assert report["current_implementation_sha256"]["src/pferi/evidence.py"]
    assert report["execution"]["tensors_deserialized"] == 0
    assert _snapshot(tmp_path) == before


def test_auxiliary_evidence_transfer_rejects_unsupported_model_spec(tmp_path):
    model_spec = {
        "id": DINOV2_MODEL_ID, "revision": DINOV2_MODEL_REVISION, "hidden_size": 256,
        "input_size": 448, "num_hidden_layers": 12, "patch_size": 14,
    }
    dataset_path, auxiliary_run, evidence_run = _transfer_fixture(
        tmp_path, model_spec_override=model_spec,
    )
    with pytest.raises(ValueError, match="not the pinned DINOv2-small 384/448 contract"):
        inspect_auxiliary_evidence_transfer(dataset_path, auxiliary_run, evidence_run)


@pytest.mark.parametrize("corruption, message", [
    ("dataset", "auxiliary plan dataset binding SHA-256 mismatch"),
    ("plan", "auxiliary run plan binding SHA-256 mismatch"),
    ("checkpoint", "auxiliary artifact checkpoint/checkpoint.safetensors SHA-256 mismatch"),
    ("evidence_manifest", "partial E CHECK input manifest SHA-256 mismatch"),
])
def test_auxiliary_evidence_transfer_rejects_invalid_saved_bindings(tmp_path, corruption, message):
    dataset_path, auxiliary_run, evidence_run = _transfer_fixture(tmp_path)
    if corruption == "dataset":
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        dataset["records"][0]["targets"]["pattern_visibility"] = "high"
        _write_transfer_json(dataset_path, dataset)
    elif corruption == "plan":
        plan_path = auxiliary_run / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plan["source_selection"]["fit_count"] = 0
        _write_transfer_json(plan_path, plan)
    elif corruption == "checkpoint":
        tensor_path = auxiliary_run / "checkpoint" / "checkpoint.safetensors"
        tensor_path.write_bytes(b"changed binary dummy checkpoint")
    else:
        run_path = evidence_run / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run["check_input_manifest_sha256"] = "0" * 64
        _write_transfer_json(run_path, run)
        report_path = evidence_run / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["run_record_sha256"] = hashlib.sha256(run_path.read_bytes()).hexdigest()
        _write_transfer_json(report_path, report)
    with pytest.raises(ValueError, match=message):
        inspect_auxiliary_evidence_transfer(dataset_path, auxiliary_run, evidence_run)


def test_auxiliary_evidence_transfer_cli_is_exclusive_and_readonly(tmp_path):
    dataset_path, auxiliary_run, evidence_run = _transfer_fixture(tmp_path)
    before = _snapshot(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [
        sys.executable, str(SCRIPT), "--evidence-transfer", str(auxiliary_run),
        "--evidence-run", str(evidence_run), "--auxiliary-dataset", str(dataset_path),
    ]
    completed = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "CONTRACT_AND_SOFTWARE_PREPARATION_ONLY"
    assert _snapshot(tmp_path) == before
    exclusive = subprocess.run(
        [*command, "--supervision"], cwd=tmp_path, env=environment, capture_output=True, text=True,
    )
    assert exclusive.returncode == 2
    missing_run = subprocess.run(
        [sys.executable, str(SCRIPT), "--evidence-transfer", str(auxiliary_run)],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
    )
    assert missing_run.returncode == 2
    cli = runpy.run_path(str(SCRIPT), run_name="evidence_transfer_default_cli")
    calls = []

    def inspect(dataset, auxiliary, evidence):
        calls.append((dataset, auxiliary, evidence))
        return {"status": "CONTRACT_AND_SOFTWARE_PREPARATION_ONLY"}

    cli["main"].__globals__["inspect_auxiliary_evidence_transfer"] = inspect
    assert cli["main"](["--evidence-transfer", str(auxiliary_run), "--evidence-run", str(evidence_run)]) == 0
    assert calls == [(
        ROOT / "local_data/learning/legacy_auxiliary.json", auxiliary_run, evidence_run,
    )]
