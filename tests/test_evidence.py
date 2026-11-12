import copy
import json

import pytest

from pferi.data.evidence import (
    derive_channel_state,
    evidence_target,
    load_learning_bundle,
    summarize_learning_bundle,
)
from pferi.data.inventory import build_raw_identity_inventory


def _provider_row(image_id, individual_id, encounter):
    source = "snpa"
    return {
        "source": source,
        "date": "01-01-2026",
        "encounter": encounter,
        "unique_name": individual_id,
        "path": f"CzechLynx/{source}/{individual_id}/{image_id}.jpg",
        "trap_id": "trap-1",
        "mask": "raw mask text",
        "split-geo_aware": "train",
        "split-time_open": "UNKNOWN",
        "split-time_closed": "train",
        "split-pose": "test",
    }


def _components(*, state="YES"):
    if state == "UNKNOWN":
        image = {"visibility": "UNKNOWN", "detail": "UNKNOWN", "region": None}
        return {"a": image.copy(), "b": image.copy(), "same_side": "UNKNOWN", "common_extent": "UNKNOWN"}
    a = {"visibility": "YES", "detail": state, "region": [0.1, 0.2, 0.8, 0.9]}
    b = {"visibility": "YES", "detail": "YES", "region": [0.2, 0.1, 0.9, 0.8]}
    return {"a": a, "b": b, "same_side": "YES", "common_extent": "YES"}


def _judgment(judgment_id, *, status="COMPLETE", components=None, assessor="assessor-a"):
    return {
        "judgment_id": judgment_id,
        "assessor_id": assessor,
        "prior_exposure": "UNKNOWN",
        "elapsed_seconds": 12.5,
        "status": status,
        "components": _components() if status == "COMPLETE" and components is None else components,
        "reason": f"review record {judgment_id}",
    }


def _fixture(tmp_path):
    rows, identity_roles, cases = [], {}, []
    specifications = [
        ("explicit_unknown", "QUALIFICATION", ("lynx_unknown_a", "lynx_unknown_b"), "RESOLVED", "UNKNOWN"),
        ("usable_same", "TRAINING", ("lynx_same", "lynx_same"), "RESOLVED", "YES"),
        ("unusable", "DIAGNOSTIC", ("lynx_unusable_a", "lynx_unusable_b"), "RESOLVED", "NO"),
        ("missing", "TRAINING", ("lynx_missing_a", "lynx_missing_b"), None, None),
        ("incomplete", "TRAINING", ("lynx_incomplete_a", "lynx_incomplete_b"), None, None),
        ("unadjudicated", "TRAINING", ("lynx_unadjudicated_a", "lynx_unadjudicated_b"), None, None),
        ("unresolved", "TRAINING", ("lynx_unresolved_a", "lynx_unresolved_b"), "UNRESOLVED", None),
        ("failed", "TRAINING", ("lynx_failed_a", "lynx_failed_b"), None, None),
        ("validation_missing", "VALIDATION", ("lynx_validation_a", "lynx_validation_b"), None, None),
        ("evaluation_missing", "EVALUATION", ("lynx_evaluation_a", "lynx_evaluation_b"), None, None),
    ]
    for case_index, (case_id, purpose, identities, resolution_status, component_state) in enumerate(specifications):
        role = {"VALIDATION": "VALIDATION", "EVALUATION": "EVALUATION"}.get(purpose, "DEVELOPMENT")
        endpoints = []
        for side, individual_id in zip(("a", "b"), identities):
            identity_roles[individual_id] = role
            image_id = f"image_{case_id}_{side}"
            encounter = "cross-role" if (case_id, side) in {
                ("explicit_unknown", "a"), ("validation_missing", "a")
            } else f"encounter_{case_id}_{side}"
            row = _provider_row(image_id, individual_id, encounter)
            rows.append(row)
            endpoints.append({"image_id": image_id, "source_path": row["path"]})

        same = identities[0] == identities[1]
        label = "SAME" if same else "DIFFERENT"
        identity_reference = {
            "status": "MISSING" if case_id == "failed" else "PROVIDER_LABEL",
            "label": None if case_id == "failed" else label,
            "reason": "provider identity reference unavailable" if case_id == "failed" else "official identity comparison",
        }
        if case_id in ("explicit_unknown", "usable_same", "unusable", "unresolved", "unadjudicated"):
            component_state_for_judgments = {
                "explicit_unknown": "UNKNOWN",
                "unusable": "NO",
            }.get(case_id, "YES")
            judgments = [
                _judgment(f"{case_id}_j1", components=_components(state=component_state_for_judgments)),
                _judgment(f"{case_id}_j2", components=_components(state=component_state_for_judgments), assessor="assessor-b"),
            ]
        elif case_id == "incomplete":
            judgments = [_judgment("incomplete_j1", status="INCOMPLETE", components=None)]
        else:
            judgments = []

        resolution = None
        if resolution_status == "RESOLVED":
            resolved_components = _components(state=component_state)
            if component_state == "UNKNOWN":
                resolved_components = _components(state="UNKNOWN")
            resolution = {
                "status": "RESOLVED",
                "judgment_ids": [f"{case_id}_j1", f"{case_id}_j2"],
                "components": resolved_components,
                "reason": "assessors reconciled the anatomical basis",
            }
        elif resolution_status == "UNRESOLVED":
            resolution = {
                "status": "UNRESOLVED",
                "judgment_ids": [f"{case_id}_j1", f"{case_id}_j2"],
                "components": None,
                "reason": "assessors could not reconcile the anatomical basis",
            }

        cases.append({
            "case_id": case_id,
            "purpose": purpose,
            "images": {"a": endpoints[0], "b": endpoints[1]},
            "identity_reference": identity_reference,
            "judgments": judgments,
            "resolution": resolution,
            "technical_failure": (
                {"stage": "source_delivery", "reason": "source crop was unavailable"}
                if case_id == "failed" else None
            ),
        })

    # Assigned identities and an unassigned identity both have an unknown encounter.
    rows.append(_provider_row("extra_assigned_unknown", "lynx_unknown_a", None))
    rows.append(_provider_row("extra_unassigned_unknown", "lynx_not_assigned", None))
    inventory = build_raw_identity_inventory(
        rows,
        available_image_ids=set(),
        development_image_ids=set(),
        legacy_flagged_identity_ids=set(),
        metadata_assigned_identity_ids=set(),
    )
    roles = [
        {"individual_id": individual_id, "role": role}
        for individual_id, role in sorted(identity_roles.items())
    ]
    bundle = {
        "schema_version": "pferi.learning.1",
        "rubric_version": "pferi.lateral_coat.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
        "roles": roles,
        "cases": cases,
    }
    path = tmp_path / "learning.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    return path, bundle, inventory


def test_valid_bundle_keeps_unknown_missing_and_unfinished_distinct_and_is_read_only(tmp_path):
    path, expected_bundle, inventory = _fixture(tmp_path)
    before_file = path.read_bytes()
    before_inventory = copy.deepcopy(inventory)
    bundle = load_learning_bundle(path, inventory)

    assert bundle == expected_bundle
    assert path.read_bytes() == before_file
    assert inventory == before_inventory
    states = summarize_learning_bundle(bundle, inventory)
    assert {key: value for key, value in states.items() if key != "raw_component_observations"} == {
        "case_count": 10,
        "cases_by_role": {"DEVELOPMENT": 8, "VALIDATION": 1, "EVALUATION": 1},
        "identities_by_role": {"DEVELOPMENT": 15, "VALIDATION": 2, "EVALUATION": 2},
        "evidence_reference_states": {
            "TECHNICAL_FAILURE": 1,
            "USABLE": 1,
            "UNUSABLE": 1,
            "UNKNOWN": 1,
            "UNRESOLVED": 1,
            "MISSING": 3,
            "INCOMPLETE": 1,
            "UNADJUDICATED": 1,
        },
        "cross_role_encounter_group_count": 1,
        "unknown_encounter_image_count": 1,
    }
    cases = {case["case_id"]: case for case in bundle["cases"]}
    assert derive_channel_state(cases["explicit_unknown"]["resolution"]["components"]) == "UNKNOWN"
    assert derive_channel_state(cases["usable_same"]["resolution"]["components"]) == "USABLE"
    assert derive_channel_state(cases["unusable"]["resolution"]["components"]) == "UNUSABLE"
    assert evidence_target(cases["explicit_unknown"]) == {
        "visibility_a": "UNKNOWN",
        "detail_a": "UNKNOWN",
        "visibility_b": "UNKNOWN",
        "detail_b": "UNKNOWN",
        "same_side": "UNKNOWN",
        "common_extent": "UNKNOWN",
    }
    assert cases["explicit_unknown"]["identity_reference"]["label"] == "DIFFERENT"
    assert cases["usable_same"]["identity_reference"]["label"] == "SAME"
    assert evidence_target(cases["usable_same"])["common_extent"] == "YES"
    assert evidence_target(cases["unresolved"]) is None
    assert evidence_target(cases["missing"]) is None
    assert evidence_target(cases["incomplete"]) is None
    assert evidence_target(cases["unadjudicated"]) is None
    assert evidence_target(cases["failed"]) is None
    assert bundle == expected_bundle
    assert inventory == before_inventory


def test_raw_component_observations_keep_partial_and_unresolved_judgments_descriptive(tmp_path):
    _, bundle, inventory = _fixture(tmp_path)
    region = _components()["a"]["region"]
    unadjudicated = next(case for case in bundle["cases"] if case["case_id"] == "unadjudicated")
    raw_unadjudicated = {
        "a": {"visibility": "YES", "detail": "NO", "region": region},
        "b": {"visibility": "NO", "detail": "UNKNOWN", "region": None},
        "same_side": "YES",
        "common_extent": "UNKNOWN",
    }
    for judgment in unadjudicated["judgments"]:
        judgment["components"] = copy.deepcopy(raw_unadjudicated)

    diagnostic = next(case for case in bundle["cases"] if case["case_id"] == "unusable")
    raw_opposite_sides = {
        "a": {"visibility": "UNKNOWN", "detail": "UNKNOWN", "region": None},
        "b": {"visibility": "YES", "detail": "YES", "region": region},
        "same_side": "NO",
        "common_extent": "NO",
    }
    for judgment in diagnostic["judgments"]:
        judgment["components"] = copy.deepcopy(raw_opposite_sides)

    summary = summarize_learning_bundle(bundle, inventory)
    raw = summary["raw_component_observations"]
    assert raw["metadata"]["interpretation"] == (
        "Raw counts preserve source judgments and do not themselves assign training roles "
        "or establish independent reference validity."
    )
    assert raw["complete_judgment_count"] == 10
    assert raw["incomplete_judgment_count"] == 1
    assert raw["purpose_counts"] == {
        "QUALIFICATION": {"complete_judgment_count": 2, "incomplete_judgment_count": 0},
        "DIAGNOSTIC": {"complete_judgment_count": 2, "incomplete_judgment_count": 0},
        "TRAINING": {"complete_judgment_count": 6, "incomplete_judgment_count": 1},
        "VALIDATION": {"complete_judgment_count": 0, "incomplete_judgment_count": 0},
        "EVALUATION": {"complete_judgment_count": 0, "incomplete_judgment_count": 0},
    }
    assert raw["full_state_counts"] == {
        "visibility_a": {"YES": 6, "NO": 0, "UNKNOWN": 4},
        "detail_a": {"YES": 4, "NO": 2, "UNKNOWN": 4},
        "visibility_b": {"YES": 6, "NO": 2, "UNKNOWN": 2},
        "detail_b": {"YES": 6, "NO": 0, "UNKNOWN": 4},
        "same_side": {"YES": 6, "NO": 2, "UNKNOWN": 2},
        "common_extent": {"YES": 4, "NO": 2, "UNKNOWN": 4},
    }
    assert raw["conditional_detail_counts"] == {
        "a": {"YES": 4, "NO": 2, "UNKNOWN": 0},
        "b": {"YES": 6, "NO": 0, "UNKNOWN": 0},
    }
    assert raw["conditional_common_extent_counts"] == {"YES": 4, "NO": 0, "UNKNOWN": 0}
    assert raw["located_region_observation_count"] == 12
    assert raw["distinct_image_ids_with_located_regions"] == 6
    assert raw["structural_common_extent_no_count"] == 2
    assert raw["review_flag_counts"] == {"SIDE_WITHOUT_TWO_LOCATED_REGIONS": 4}
    assert evidence_target(unadjudicated) is None
    assert summary["evidence_reference_states"]["TECHNICAL_FAILURE"] == 1


def _load_mutated(tmp_path, bundle, inventory):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(bundle, allow_nan=True), encoding="utf-8")
    return load_learning_bundle(path, inventory)


def test_evidence_usability_does_not_determine_provider_identity(tmp_path):
    _, bundle, inventory = _fixture(tmp_path)
    bundle["cases"][0]["resolution"]["components"] = _components()
    bundle["cases"][1]["resolution"]["components"] = _components()
    bundle["cases"][1]["resolution"]["components"].update(same_side="NO", common_extent="NO")
    loaded = _load_mutated(tmp_path, bundle, inventory)

    different, same = loaded["cases"][:2]
    assert different["identity_reference"]["label"] == "DIFFERENT"
    assert derive_channel_state(different["resolution"]["components"]) == "USABLE"
    assert same["identity_reference"]["label"] == "SAME"
    assert derive_channel_state(same["resolution"]["components"]) == "UNUSABLE"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b["cases"][0]["images"]["a"].update(source_path="wrong/path.jpg"), "source_path does not match"),
        (lambda b: b["cases"][0]["identity_reference"].update(teacher_score="SAME"), "unsupported fields"),
        (lambda b: b["cases"][0]["judgments"][0].update(model_identity_score="SAME"), "unsupported fields"),
        (lambda b: b["cases"][0]["images"]["a"].update(image_id="image_explicit_unknown_b"), "source_path does not match"),
        (lambda b: b["cases"][1]["resolution"]["components"]["a"].update(region=[True, 0.2, 0.8, 0.9]), "finite number"),
        (lambda b: b["cases"][1]["resolution"]["components"]["a"].update(region=[float("nan"), 0.2, 0.8, 0.9]), "invalid JSON numeric constant"),
        (lambda b: b["cases"][1]["resolution"]["components"].update(same_side="NO"), "common_extent cannot be YES"),
        (lambda b: b["cases"][1]["resolution"]["components"].update(same_side="UNKNOWN"), "common_extent cannot be YES"),
        (lambda b: b["cases"][1]["resolution"]["components"].update(same_side="NO", common_extent="UNKNOWN"), "must be NO for explicitly opposite sides"),
        (lambda b: b["cases"][1]["judgments"][0]["components"]["a"].update(visibility="UNKNOWN", detail="NO", region=None), "detail must be UNKNOWN"),
        (lambda b: b["cases"][0]["identity_reference"].update(label="SAME"), "conflicts with official provider IDs"),
        (lambda b: b["cases"][7].update(judgments=[_judgment("unexpected_failure_judgment")]), "cannot coexist with judgments or resolution"),
        (lambda b: b["cases"][0]["resolution"].update(judgment_ids=["explicit_unknown_j1", "explicit_unknown_j1"]), "two distinct judgments"),
        (lambda b: b["cases"][0]["judgments"][0].update(elapsed_seconds=True), "finite number"),
    ],
)
def test_invalid_bundle_boundaries_fail_with_context(tmp_path, mutate, message):
    _, original, inventory = _fixture(tmp_path)
    bundle = copy.deepcopy(original)
    mutate(bundle)
    with pytest.raises(ValueError, match=message):
        _load_mutated(tmp_path, bundle, inventory)


def test_rejects_duplicate_json_keys_and_global_judgment_pair_or_role_leaks(tmp_path):
    path, bundle, inventory = _fixture(tmp_path)
    path.write_text(
        '{"schema_version":"pferi.learning.1","schema_version":"pferi.learning.1"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        load_learning_bundle(path, inventory)

    path.write_text('{"schema_version":', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1, column"):
        load_learning_bundle(path, inventory)

    duplicate_judgment = copy.deepcopy(bundle)
    duplicate_judgment["cases"][1]["judgments"][0]["judgment_id"] = "explicit_unknown_j1"
    with pytest.raises(ValueError, match="duplicated globally"):
        _load_mutated(tmp_path, duplicate_judgment, inventory)

    duplicate_pair = copy.deepcopy(bundle)
    repeated_case = copy.deepcopy(duplicate_pair["cases"][1])
    repeated_case["case_id"] = "reversed_duplicate_pair"
    repeated_case["images"]["a"], repeated_case["images"]["b"] = (
        repeated_case["images"]["b"], repeated_case["images"]["a"]
    )
    duplicate_pair["cases"].append(repeated_case)
    with pytest.raises(ValueError, match="unordered pair is duplicated"):
        _load_mutated(tmp_path, duplicate_pair, inventory)

    role_leak = copy.deepcopy(bundle)
    assigned_identity = next(
        role for role in role_leak["roles"] if role["individual_id"] == "lynx_unknown_a"
    )
    assigned_identity["role"] = "VALIDATION"
    with pytest.raises(ValueError, match="not DEVELOPMENT"):
        _load_mutated(tmp_path, role_leak, inventory)


def test_assessor_uniqueness_resolution_provenance_and_qualification_diagnostic_disjointness(tmp_path):
    _, bundle, inventory = _fixture(tmp_path)
    same_assessor = copy.deepcopy(bundle)
    same_assessor["cases"][0]["judgments"][1]["assessor_id"] = "assessor-a"
    with pytest.raises(ValueError, match="duplicated within this case"):
        _load_mutated(tmp_path, same_assessor, inventory)

    repeated_without_resolution = copy.deepcopy(bundle)
    repeated_without_resolution["cases"][5]["judgments"][1] = _judgment(
        "unadjudicated_j2", assessor="assessor-a"
    )
    with pytest.raises(ValueError, match="duplicated within this case"):
        _load_mutated(tmp_path, repeated_without_resolution, inventory)

    unfinished = copy.deepcopy(bundle)
    unfinished["cases"][0]["judgments"][1]["status"] = "INCOMPLETE"
    unfinished["cases"][0]["judgments"][1]["components"] = None
    with pytest.raises(ValueError, match="unfinished judgment"):
        _load_mutated(tmp_path, unfinished, inventory)

    overlap = copy.deepcopy(bundle)
    overlap["cases"][2]["images"]["a"] = copy.deepcopy(overlap["cases"][0]["images"]["a"])
    with pytest.raises(ValueError, match="qualification and diagnostic cases reuse images"):
        _load_mutated(tmp_path, overlap, inventory)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b["roles"].__setitem__(0, "not an object"), r"roles\[0\] must be an object"),
        (lambda b: b["cases"][0].update(purpose=[]), "purpose must be one of"),
        (lambda b: b["cases"][0].update(images=[]), r"images must be an object"),
        (lambda b: b["roles"][0].update(individual_id="missing_identity"), "absent from the provider inventory"),
        (lambda b: b["roles"][1].update(individual_id=b["roles"][0]["individual_id"]), "duplicate role assignment"),
        (lambda b: b["cases"][0]["images"]["a"].update(image_id="missing_image"), "absent from the provider inventory"),
    ],
)
def test_malformed_values_and_unknown_or_duplicate_ids_are_value_errors(tmp_path, mutate, message):
    _, original, inventory = _fixture(tmp_path)
    bundle = copy.deepcopy(original)
    mutate(bundle)
    with pytest.raises(ValueError, match=message):
        _load_mutated(tmp_path, bundle, inventory)
