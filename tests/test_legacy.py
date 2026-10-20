import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pferi.data.inventory import build_raw_identity_inventory
from pferi.data.legacy import (
    COHORT_FILES,
    FILES,
    NUMERIC_FIELDS,
    PACKET_FORM_SCHEMA_VERSION,
    PACKET_INSTRUMENT_VERSION,
    REQUIRED_FIELDS,
    load_legacy_resources,
    summarize_legacy_resources,
)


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
