import csv
import hashlib
import json
import os
import runpy
import subprocess
import sys
from itertools import product
from pathlib import Path

import pandas as pd
import pytest
import yaml

from pferi.data.inventory import (
    _is_unknown,
    _two_role_state_feasibility,
    build_raw_identity_inventory,
    summarize_learning_capacity,
    summarize_evidence_group_capacity,
    select_partial_evidence_groups,
    summarize_supervision_capacity,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "inspect_resources.py"
SPLIT_FIELDS = (
    "split-geo_aware", "split-time_open", "split-time_closed", "split-pose",
)


def provider_row(image, identity, *, source="snpa", date="01-01-2026",
                 encounter="encounter-1", trap="trap-1", mask="raw mask text",
                 pose="source pose", coat_pattern="spotted", split_closed="train"):
    return {
        "source": source,
        "date": date,
        "encounter": encounter,
        "unique_name": identity,
        "path": f"CzechLynx/{source}/{identity}/{image}.jpg",
        "trap_id": trap,
        "mask": mask,
        "pose": pose,
        "coat_pattern": coat_pattern,
        "split-geo_aware": "train",
        "split-time_open": "UNKNOWN",
        "split-time_closed": split_closed,
        "split-pose": "test",
    }


def capacity_observation(case_id, assessor_id, image_a, image_b, *, states=None,
                         applicable=None, statuses=None, cohort="cohort", hashes=None):
    states = states or {}
    applicable = applicable or {}
    statuses = statuses or {}
    hashes = hashes or {}
    fields = (
        "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
    )
    components = {}
    for field in fields:
        state = states.get(field, "YES")
        status = statuses.get(field, "OBSERVED")
        components[field] = {
            "state": state,
            "source_applicable": applicable.get(field, True),
            "observation_status": status,
            "condition": "APPLICABLE",
            "training_mask": False,
        }

    def bound_image(row):
        image = Path(row["path"]).stem
        return {
            "image_id": image,
            "source_path": row["path"],
            "individual_id": row["unique_name"],
            "source": row["source"],
            "encounter_id": row["encounter"],
            "source_image_sha256": hashes.get(
                image, hashlib.sha256(image.encode("utf-8")).hexdigest()
            ),
        }

    return {
        "cohort": cohort,
        "case_id": case_id,
        "assessor_id": assessor_id,
        "images": {"a": bound_image(image_a), "b": bound_image(image_b)},
        "components": components,
    }


def inventory(rows, *, available=None, development=None, legacy=None, assigned=None):
    return build_raw_identity_inventory(
        rows,
        available_image_ids=set() if available is None else available,
        development_image_ids=set() if development is None else development,
        legacy_flagged_identity_ids=set() if legacy is None else legacy,
        metadata_assigned_identity_ids=set() if assigned is None else assigned,
    )


def test_raw_inventory_preserves_row_bindings_annotations_unknowns_and_flags():
    rows = [
        provider_row("image_b", "lynx_a", split_closed="train"),
        provider_row("image_a", "lynx_a", split_closed="test"),
        provider_row(
            "image_c", "lynx_b", date="UNKNOWN", encounter="UNKNOWN",
            trap="UNKNOWN", mask="", split_closed="UNKNOWN",
        ),
    ]
    result = inventory(
        rows,
        available={"image_b", "image_a"},
        development={"image_a"},
        legacy={"lynx_a"},
        assigned={"lynx_b"},
    )

    assert result["method_version"] == "m3.raw_identity.inventory.1"
    assert [row["provider_row"] for row in result["images"]] == [2, 3, 4]
    assert [row["image_id"] for row in result["images"]] == ["image_b", "image_a", "image_c"]
    assert [row["source"] for row in result["images"]] == ["snpa"] * 3
    by_image = {row["image_id"]: row for row in result["images"]}
    assert by_image["image_a"]["individual_id"] == "lynx_a"
    assert by_image["image_a"]["split-time_closed"] == "test"
    assert by_image["image_c"]["split-time_closed"] == "UNKNOWN"
    assert "mask" not in by_image["image_a"] and "pose" not in by_image["image_a"]
    assert by_image["image_c"]["metadata_eligible"] is False
    assert set(by_image["image_c"]["eligibility_reasons"]) == {
        "file_unavailable", "missing_mask", "unknown_date", "unknown_encounter", "unknown_trap",
    }

    by_identity = {row["individual_id"]: row for row in result["identities"]}
    assert by_identity["lynx_a"]["image_ids"] == ["image_b", "image_a"]
    assert by_identity["lynx_a"]["recorded_development"] is True
    assert by_identity["lynx_a"]["legacy_history_flag"] is True
    assert by_identity["lynx_a"]["assigned_in_stopped_preparation"] is False
    assert by_identity["lynx_b"]["recorded_development"] is False
    assert by_identity["lynx_b"]["legacy_history_flag"] is False
    assert by_identity["lynx_b"]["assigned_in_stopped_preparation"] is True
    assert result["summary"]["flags"]["recorded_development_image_count"] == 1
    assert result["summary"]["provider_split_counts"]["split-time_closed"] == {
        "UNKNOWN": 1, "test": 1, "train": 1,
    }
    assert not any("partition" in key for key in result)


def test_unknown_and_duplicate_source_data_fail_explicitly():
    row = provider_row("image", "known_id")
    inputs = {
        "available_image_ids": {"image"},
        "development_image_ids": set(),
        "legacy_flagged_identity_ids": set(),
        "metadata_assigned_identity_ids": set(),
    }
    with pytest.raises(ValueError, match="unknown identity"):
        build_raw_identity_inventory([{**row, "unique_name": "UNKNOWN"}], **inputs)
    with pytest.raises(ValueError, match="unknown source"):
        build_raw_identity_inventory([{**row, "source": "other"}], **inputs)
    with pytest.raises(ValueError, match="unsafe source image path"):
        build_raw_identity_inventory([{**row, "path": "../outside/image.jpg"}], **inputs)
    with pytest.raises(ValueError, match="duplicate source paths or ambiguous image IDs"):
        build_raw_identity_inventory([row, row], **{**inputs, "available_image_ids": {"image"}})
    duplicate_id = {**row, "path": "CzechLynx/foe_bohemia/other/image.jpg"}
    with pytest.raises(ValueError, match="duplicate source paths or ambiguous image IDs"):
        build_raw_identity_inventory([row, duplicate_id], **inputs)
    with pytest.raises(ValueError, match="absent from the provider rows"):
        build_raw_identity_inventory(
            [row], **{**inputs, "legacy_flagged_identity_ids": {"missing_id"}}
        )
    with pytest.raises(ValueError, match="absent from the provider rows"):
        build_raw_identity_inventory(
            [row], **{**inputs, "development_image_ids": {"missing_image"}}
        )


def test_unknown_helper_retains_missing_value_semantics():
    assert _is_unknown(None)
    assert _is_unknown(pd.NA)
    assert _is_unknown(float("nan"))
    assert _is_unknown(" unknown ")
    assert not _is_unknown("lynx_17")


def test_learning_capacity_groups_source_encounters_and_global_identities():
    rows = [
        provider_row("a_snpa", "lynx_a", source="snpa", encounter="shared"),
        provider_row("b_snpa", "lynx_b", source="snpa", encounter="shared"),
        provider_row("a_foe", "lynx_a", source="foe_bohemia", encounter="shared"),
        provider_row("a_unknown", "lynx_a", source="snpa", encounter=pd.NA),
    ]
    result = inventory(rows, development={"a_snpa"})
    before = json.dumps(result, default=str)

    capacity = summarize_learning_capacity(result)

    assert capacity == {
        "known_source_encounter_group_count": 2,
        "multi_image_encounter_group_count": 1,
        "multi_identity_encounter_group_count": 1,
        "unknown_encounter_image_count": 1,
        "identity_encounter_capacity_by_exposure": {
            "recorded_exposure": {
                "identity_count": 1,
                "with_at_least_2_known_encounters": 1,
            },
            "no_recorded_exposure": {
                "identity_count": 1,
                "with_at_least_2_known_encounters": 0,
            },
        },
    }
    assert json.dumps(result, default=str) == before


def test_evidence_group_capacity_closes_transitive_unsampled_metadata_and_pools_assessors():
    rows = [
        provider_row("case_a", "lynx_a", encounter="e1"),
        provider_row("bridge_a", "lynx_a", encounter="bridge"),
        provider_row("bridge_b", "lynx_b", encounter="bridge"),
        provider_row("bridge_c", "lynx_b", encounter="bridge-c"),
        provider_row("case_b", "lynx_c", encounter="bridge-c"),
        provider_row("outside", "lynx_outside", encounter="outside"),
    ]
    observations = [
        capacity_observation("case-1", "assessor-a", rows[0], rows[4]),
        capacity_observation("case-1", "assessor-b", rows[0], rows[4]),
    ]

    result = summarize_evidence_group_capacity(observations, rows)
    capacity = result["capacity"]

    assert len(capacity["groups"]) == 1
    group = capacity["groups"][0]
    assert group["casekeys"] == [{"cohort": "cohort", "case_id": "case-1"}]
    assert group["image_ids"] == ["bridge_a", "bridge_b", "bridge_c", "case_a", "case_b"]
    assert group["identity_ids"] == ["lynx_a", "lynx_b", "lynx_c"]
    assert "outside" not in group["image_ids"]
    pooled = capacity["head_support"]["visibility"]["states"]["YES"]
    assert pooled["observed_position_count"] == 4
    assert pooled["dependency_group_count"] == 1
    assert pooled["group_ids"] == [group["group_id"]]
    assert capacity["slot_support"]["visibility_a"]["YES"]["observed_position_count"] == 2
    assert result["decision"]["roles_assigned"] is False
    assert result["decision"]["training_run_admitted"] is False
    assert not any("FIT" in key or "CHECK" in key for key in json.dumps(result).split('"'))


def test_evidence_group_capacity_scopes_encounters_by_source_and_joins_known_audited_hashes():
    scoped_rows = [
        provider_row("snpa_a", "lynx_a", source="snpa", encounter="shared"),
        provider_row("snpa_b", "lynx_b", source="snpa", encounter="shared"),
        provider_row("other_source_a", "lynx_c", source="other_source", encounter="shared"),
        provider_row("other_source_b", "lynx_d", source="other_source", encounter="shared"),
    ]
    scoped = summarize_evidence_group_capacity([
        capacity_observation("snpa", "assessor", scoped_rows[0], scoped_rows[1]),
        capacity_observation("bohemia", "assessor", scoped_rows[2], scoped_rows[3]),
    ], scoped_rows)["capacity"]["groups"]
    assert len(scoped) == 2
    assert {tuple(group["identity_ids"]) for group in scoped} == {
        ("lynx_a", "lynx_b"), ("lynx_c", "lynx_d"),
    }

    hash_rows = [
        provider_row("hash_a", "lynx_a", encounter="a"),
        provider_row("hash_b", "lynx_b", encounter="b"),
        provider_row("hash_c", "lynx_c", encounter="c"),
        provider_row("hash_d", "lynx_d", encounter="d"),
    ]
    shared_digest = hashlib.sha256(b"same synthetic bytes").hexdigest()
    observations = [
        capacity_observation("pair-a", "assessor", hash_rows[0], hash_rows[2], hashes={"hash_a": shared_digest}),
        capacity_observation("pair-b", "assessor", hash_rows[1], hash_rows[3], hashes={"hash_b": shared_digest}),
    ]
    hashed = summarize_evidence_group_capacity(observations, hash_rows)["capacity"]["groups"]
    assert len(hashed) == 1
    assert hashed[0]["image_ids"] == ["hash_a", "hash_b", "hash_c", "hash_d"]
    assert hashed[0]["identity_ids"] == ["lynx_a", "lynx_b", "lynx_c", "lynx_d"]


def test_evidence_group_capacity_keeps_unknown_encounters_separate_and_marks_feasible_result_inconclusive():
    rows, observations = [], []
    for state_index, state in enumerate(("YES", "NO", "UNKNOWN")):
        for replicate in range(2):
            case = f"case-{state_index}-{replicate}"
            first = provider_row(f"{case}-a", f"{case}-identity-a", encounter=f"enc-{case}-a")
            second = provider_row(f"{case}-b", f"{case}-identity-b", encounter=f"enc-{case}-b")
            hidden_first = provider_row(
                f"{case}-a-hidden", f"{case}-identity-a", encounter="UNKNOWN"
            )
            hidden_second = provider_row(
                f"{case}-b-hidden", f"{case}-identity-b", encounter="UNKNOWN"
            )
            rows.extend((first, second, hidden_first, hidden_second))
            observations.append(capacity_observation(
                case, "assessor", first, second,
                states={field: state for field in (
                    "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
                )},
            ))

    result = summarize_evidence_group_capacity(observations, rows)
    capacity = result["capacity"]
    assert len(capacity["groups"]) == 6
    assert capacity["unknown_ledger"]["provider_unknown_encounter_image_count"] == 12
    assert capacity["unknown_ledger"]["sampled_dependency_closure_unknown_encounter_image_count"] == 12
    assert capacity["unknown_ledger"]["sampled_endpoint_unknown_encounter_image_count"] == 0
    assert result["decision"]["known_feasible"] is True
    assert result["decision"]["full_condition_status"] == "INCONCLUSIVE_UNKNOWN_DEPENDENCIES"
    assert capacity["head_subset_feasibility"]["visibility+detail+same_side"]["feasible"] is True
    assert set(capacity["head_subset_feasibility"]) == {
        "visibility", "detail", "same_side", "visibility+detail", "visibility+same_side",
        "detail+same_side", "visibility+detail+same_side",
    }
    assert capacity["full_six_slot_three_state_feasibility"]["feasible"] is True
    json.dumps(result, allow_nan=False)

    reversed_result = summarize_evidence_group_capacity(
        list(reversed(observations)), list(reversed(rows))
    )
    assert result == reversed_result

    unrelated_unknown_rows = [row for row in rows if row["encounter"] != "UNKNOWN"]
    unrelated_unknown_rows.append(provider_row("unrelated", "unrelated-identity", encounter="UNKNOWN"))
    unrelated = summarize_evidence_group_capacity(observations, unrelated_unknown_rows)
    assert unrelated["decision"]["full_condition_status"] == "FEASIBLE_KNOWN_METADATA"
    assert unrelated["decision"]["known_feasible"] is True
    assert unrelated["capacity"]["unknown_ledger"]["provider_unknown_encounter_image_count"] == 1
    assert unrelated["capacity"]["unknown_ledger"]["sampled_dependency_closure_unknown_encounter_image_count"] == 0


def test_evidence_group_capacity_respects_masks_explicit_unknown_and_duplicate_observers():
    rows = [provider_row("mask_a", "lynx_a"), provider_row("mask_b", "lynx_b")]
    observation = capacity_observation(
        "masked", "assessor-a", rows[0], rows[1],
        states={"visibility_a": "YES", "detail_a": None, "visibility_b": "UNKNOWN"},
        applicable={"visibility_a": False, "detail_a": False},
        statuses={"detail_a": "MISSING"},
    )
    repeated = capacity_observation(
        "masked", "assessor-b", rows[0], rows[1],
        states={"visibility_a": "YES", "detail_a": None, "visibility_b": "UNKNOWN"},
        applicable={"visibility_a": False, "detail_a": False},
        statuses={"detail_a": "MISSING"},
    )

    capacity = summarize_evidence_group_capacity([observation, repeated], rows)["capacity"]
    assert capacity["slot_support"]["visibility_a"]["YES"]["observed_position_count"] == 0
    assert capacity["slot_support"]["detail_a"]["YES"]["observed_position_count"] == 0
    assert capacity["slot_support"]["visibility_b"]["UNKNOWN"]["observed_position_count"] == 2
    assert capacity["slot_support"]["visibility_b"]["UNKNOWN"]["dependency_group_count"] == 1
    assert capacity["head_support"]["visibility"]["states"]["UNKNOWN"]["observed_position_count"] == 2

    with pytest.raises(ValueError, match="duplicate cohort/case/assessor"):
        summarize_evidence_group_capacity([observation, observation], rows)


def test_two_role_state_feasibility_distinguishes_missing_singleton_and_joint_conflict():
    missing = _two_role_state_feasibility({"missing": set()})
    singleton = _two_role_state_feasibility({"one": {"g1"}})
    assert missing["feasible"] is False
    assert missing["blocking_states"] == [{"state": "missing", "dependency_group_count": 0}]
    assert missing["reason"] == "INSUFFICIENT_STATE_GROUP_SUPPORT"
    assert missing["search_nodes"] == 0
    assert singleton["blocking_states"] == [{"state": "one", "dependency_group_count": 1}]
    assert singleton["search_nodes"] == 0

    triangle = _two_role_state_feasibility({
        "edge_01": {"g0", "g1"},
        "edge_12": {"g1", "g2"},
        "edge_20": {"g2", "g0"},
    })
    assert triangle["feasible"] is False
    assert triangle["blocking_states"] == []
    assert triangle["reason"] == "JOINT_NON_TWO_COLORABLE"
    assert triangle["search_nodes"] > 0


def test_two_role_state_feasibility_matches_exhaustive_three_group_constraints():
    group_ids = ("g0", "g1", "g2")
    supports = [
        {group for index, group in enumerate(group_ids) if mask & (1 << index)}
        for mask in range(1 << len(group_ids))
    ]
    assignments = tuple(product((0, 1), repeat=len(group_ids)))

    for edges in product(supports, repeat=3):
        expected = any(
            all(len({assignment[group_ids.index(group)] for group in edge}) == 2 for edge in edges)
            for assignment in assignments
        )
        actual = _two_role_state_feasibility({
            f"state_{index}": edge for index, edge in enumerate(edges)
        })["feasible"]
        assert actual is expected, edges


def partial_capacity(group_ids, support_overrides=None):
    heads = ("visibility", "detail", "same_side")
    states = ("YES", "NO", "UNKNOWN")
    support_overrides = support_overrides or {}
    return {
        "groups": [{"group_id": group_id} for group_id in group_ids],
        "head_support": {
            head: {
                "states": {
                    state: {"group_ids": list(support_overrides.get((head, state), group_ids))}
                    for state in states
                }
            }
            for head in heads
        },
    }


def test_partial_evidence_allocation_retains_groups_and_uses_first_lexicographic_supported_split():
    capacity = partial_capacity(
        ["d", "b", "a", "c"], {("visibility", "NO"): ["a", "b"]}
    )
    original = json.dumps(capacity, sort_keys=True)
    allocation = select_partial_evidence_groups(capacity)

    assert json.dumps(capacity, sort_keys=True) == original
    assert allocation["check_group_ids"] == ["a", "c"]
    assert allocation["fit_group_ids"] == ["b", "d"]
    assert len(allocation["check_group_ids"]) == len(capacity["groups"]) // 2
    assert set(allocation["fit_group_ids"]).isdisjoint(allocation["check_group_ids"])
    assert set(allocation["fit_group_ids"] + allocation["check_group_ids"]) == {
        group["group_id"] for group in capacity["groups"]
    }
    assert allocation["required_head_states"]["same_side"] == ["YES", "NO", "UNKNOWN"]
    assert allocation["supporting_group_counts"]["FIT"]["visibility"]["NO"] == 1
    assert allocation["supporting_group_counts"]["CHECK"]["visibility"]["NO"] == 1
    json.dumps(allocation, allow_nan=False)

    permuted_capacity = partial_capacity(
        ["c", "a", "d", "b"], {("visibility", "NO"): ["b", "a"]}
    )
    assert select_partial_evidence_groups(permuted_capacity) == allocation


def test_partial_evidence_allocation_rejects_joint_conflict_despite_two_groups_per_state():
    groups = ["g0", "g1", "g2"]
    capacity = partial_capacity(groups, {
        ("visibility", "YES"): ["g0", "g1"],
        ("detail", "NO"): ["g1", "g2"],
        ("same_side", "UNKNOWN"): ["g0", "g2"],
    })
    assert all(
        len(summary["group_ids"]) >= 2
        for head in capacity["head_support"].values()
        for summary in head["states"].values()
    )
    with pytest.raises(ValueError, match=r"no floor\(G/2\) CHECK allocation"):
        select_partial_evidence_groups(capacity)


def test_partial_evidence_allocation_validates_group_ids_and_state_references():
    with pytest.raises(ValueError, match="at least two dependency groups"):
        select_partial_evidence_groups(partial_capacity(["only-one"]))

    duplicate = partial_capacity(["g1", "g1"])
    with pytest.raises(ValueError, match="duplicate group ID"):
        select_partial_evidence_groups(duplicate)

    invalid_reference = partial_capacity(["g1", "g2"])
    invalid_reference["head_support"]["detail"]["states"]["UNKNOWN"]["group_ids"] = ["g3"]
    with pytest.raises(ValueError, match="references unknown groups"):
        select_partial_evidence_groups(invalid_reference)


def test_evidence_group_capacity_rejects_inconsistent_pair_binding_and_component_masks_and_accepts_empty_inputs():
    rows = [
        provider_row("valid_a", "lynx_a"), provider_row("valid_b", "lynx_b"),
        provider_row("valid_c", "lynx_c"),
    ]
    observation = capacity_observation("case", "assessor-a", rows[0], rows[1])
    mismatch = capacity_observation("case", "assessor-b", rows[0], rows[2])
    with pytest.raises(ValueError, match="pair endpoints differ across assessors"):
        summarize_evidence_group_capacity([observation, mismatch], rows)

    bad_metadata = capacity_observation("case", "assessor", rows[0], rows[1])
    bad_metadata["images"]["a"]["individual_id"] = "different"
    with pytest.raises(ValueError, match="metadata does not match"):
        summarize_evidence_group_capacity([bad_metadata], rows)

    bad_mask = capacity_observation("case", "assessor", rows[0], rows[1])
    bad_mask["components"]["visibility_a"].update({
        "state": None, "source_applicable": True, "observation_status": "MISSING",
    })
    with pytest.raises(ValueError, match="invalid applicable mask"):
        summarize_evidence_group_capacity([bad_mask], rows)

    empty = summarize_evidence_group_capacity([], [])
    assert empty["capacity"]["groups"] == []
    assert empty["decision"]["known_feasible"] is False
    assert empty["decision"]["full_condition_status"] == "INSUFFICIENT_STATE_GROUP_SUPPORT"
    json.dumps(empty, allow_nan=False)


def test_supervision_capacity_distinguishes_pose_states_and_preserves_rows():
    canvas = json.dumps({"size": [5, 6], "counts": "not decoded"})
    rows = [
        provider_row("missing", "lynx_missing", pose="", mask=canvas, coat_pattern=""),
        provider_row("empty", "lynx_empty", pose="{}", mask=canvas),
        provider_row("malformed", "lynx_malformed", pose="{", mask=canvas),
        provider_row("invalid", "lynx_invalid", pose='{"one": [1]}', mask=canvas),
        provider_row(
            "valid", "lynx_valid", pose='{"left": [1, 2], "right": [3.0, 4.0]}',
            mask=canvas, source="foe_bohemia", coat_pattern="marbled",
        ),
    ]
    before = [row.copy() for row in rows]

    result = summarize_supervision_capacity(rows, recorded_identity_ids=set())

    assert result["raw_image_count"] == 5
    assert result["raw_identity_count"] == 5
    assert result["mask"] == {
        "nonblank_image_count": 5,
        "declared_canvas_image_count": 5,
        "nonblank_without_declared_canvas_image_count": 0,
        "canvas_unavailable_image_count": 0,
    }
    assert result["pose"]["image_count_by_state"] == {
        "missing": 1,
        "empty_object": 1,
        "malformed_json": 1,
        "invalid_coordinate_structure": 1,
        "nonempty_well_formed": 1,
    }
    assert result["pose"]["raw_key_name_count"] == 3
    assert result["pose"]["raw_key_frequency_by_name"] == {
        "left": 1, "one": 1, "right": 1,
    }
    assert result["pose"]["dictionary_key_count_image_counts"] == {"0": 1, "1": 1, "2": 1}
    assert result["pose"]["finite_2d_numeric_point_count"] == 2
    assert result["coat_pattern"] == {
        "raw_category_image_counts": {"marbled": 1, "spotted": 3},
        "missing_image_count": 1,
    }
    assert rows == before


def test_supervision_capacity_counts_only_finite_non_boolean_points_and_declared_canvas():
    canvas = json.dumps({"size": [5, 5], "counts": "not decoded"})
    rows = [
        provider_row("inside", "lynx_inside", pose='{"a": [0, 0], "b": [4, 4]}', mask=canvas),
        provider_row("outside", "lynx_outside", pose='{"a": [5, 4], "b": [-1, 0]}', mask=canvas),
        provider_row("unknown_canvas", "lynx_unknown", pose='{"a": [10, 10]}', mask="not RLE JSON"),
        provider_row(
            "invalid", "lynx_invalid",
            pose='{"good": [1, 2], "bool": [true, 2], "nan": [NaN, 1], '
                 '"short": [2], "string": ["1", 1]}',
            mask=canvas,
        ),
    ]

    result = summarize_supervision_capacity(rows, recorded_identity_ids=set())

    assert result["mask"]["nonblank_image_count"] == 4
    assert result["mask"]["declared_canvas_image_count"] == 3
    assert result["mask"]["nonblank_without_declared_canvas_image_count"] == 1
    assert result["pose"]["image_count_by_state"]["invalid_coordinate_structure"] == 1
    assert result["pose"]["finite_2d_numeric_point_count"] == 6
    assert result["pose"]["image_count_with_finite_points"] == 4
    assert result["pose"]["outside_declared_canvas_point_count"] == 2
    assert result["pose"]["outside_declared_canvas_image_count"] == 1
    assert result["pose"]["unknown_canvas_point_count"] == 1
    assert result["pose"]["unknown_canvas_image_count"] == 1


def test_supervision_capacity_groups_raw_counts_by_recorded_identity():
    rows = [
        provider_row("exposed_a", "lynx_exposed_a", pose='{"nose": [1, 2]}'),
        provider_row("exposed_b", "lynx_exposed_a", pose=""),
        provider_row("exposed_c", "lynx_exposed_b", pose="{}"),
        provider_row("other_a", "lynx_other_a", pose=""),
        provider_row("other_b", "lynx_other_b", pose="{}"),
    ]

    result = summarize_supervision_capacity(
        rows, recorded_identity_ids={"lynx_exposed_a", "lynx_exposed_b"}
    )

    assert result["by_recorded_exposure"] == {
        "recorded_exposure": {
            "raw_image_count": 3,
            "raw_identity_count": 2,
            "nonblank_pose_image_count": 2,
            "nonblank_pose_identity_count": 2,
        },
        "other_raw": {
            "raw_image_count": 2,
            "raw_identity_count": 2,
            "nonblank_pose_image_count": 1,
            "nonblank_pose_identity_count": 1,
        },
    }
    assert result["by_source"]["snpa"] == {
        "raw_image_count": 5,
        "raw_identity_count": 4,
        "nonblank_pose_image_count": 3,
        "nonblank_pose_identity_count": 3,
    }


def _write_cli_fixture(tmp_path, *, exposure_individual_ids=None):
    image_root = tmp_path / "local_data" / "czechlynx"
    image_root.mkdir(parents=True)
    rows = [provider_row("cli_b", "lynx_b"), provider_row("cli_a", "lynx_a")]
    for row in rows:
        target = image_root / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"not decoded by the inspector")

    metadata = image_root / "czechlynx_real.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": ["cli_a"],
        "individual_ids": exposure_individual_ids or ["lynx_a"],
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    config = tmp_path / "resources.yaml"
    config.write_text(yaml.safe_dump({
        "paths": {
            "metadata_csv": str(metadata),
            "image_root": str(image_root),
            "exposure": str(exposure),
        },
        "reference_basis": "PROVIDER_EXPERT_CURATED",
        "independent_field_validation": "NOT_ESTABLISHED",
    }), encoding="utf-8")
    return config, exposure


def _snapshot_tree(root):
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _write_learning_fixture(tmp_path):
    path = tmp_path / "learning.json"
    path.write_text(json.dumps({
        "schema_version": "pferi.learning.1",
        "rubric_version": "pferi.lateral_coat.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
        "roles": [
            {"individual_id": "lynx_a", "role": "DEVELOPMENT"},
            {"individual_id": "lynx_b", "role": "DEVELOPMENT"},
        ],
        "cases": [{
            "case_id": "review_case", "purpose": "QUALIFICATION",
            "images": {
                role: {"image_id": f"cli_{role}", "source_path": provider_row(
                    f"cli_{role}", f"lynx_{role}",
                )["path"]}
                for role in ("a", "b")
            },
            "identity_reference": {
                "status": "PROVIDER_LABEL", "label": "DIFFERENT",
                "reason": "provider reference, independent of missing evidence",
            },
            "judgments": [], "resolution": None, "technical_failure": None,
        }],
    }), encoding="utf-8")
    return path


def test_supplied_learning_bundle_cli_is_read_only_on_success_and_binding_error(tmp_path):
    config, _ = _write_cli_fixture(tmp_path)
    learning = _write_learning_fixture(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [
        sys.executable, str(SCRIPT), "--config", str(config),
        "--learning-bundle", str(learning),
    ]
    before = _snapshot_tree(tmp_path)
    completed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "structural checks only; references unqualified" in completed.stdout
    assert '"MISSING": 1' in completed.stdout
    assert "Evidence annotations: NOT_READY" in completed.stdout
    assert _snapshot_tree(tmp_path) == before

    record = json.loads(learning.read_text())
    record["cases"][0]["images"]["a"]["source_path"] = "wrong/image.jpg"
    learning.write_text(json.dumps(record), encoding="utf-8")
    before_failure = _snapshot_tree(tmp_path)
    failed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert failed.returncode != 0
    assert "source" in failed.stderr
    assert _snapshot_tree(tmp_path) == before_failure


def test_readonly_cli_reports_capacity_and_rejects_exposure_binding_mismatch(tmp_path):
    config, exposure = _write_cli_fixture(tmp_path)
    before = _snapshot_tree(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(SCRIPT), "--config", str(config)]

    completed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert "Raw: images=2, identities=2, available_files=2" in completed.stdout
    assert "Outside recorded exposure: image_ids=1, identity_ids=1" in completed.stdout
    assert "Metadata eligible: images=2, identities=2" in completed.stdout
    assert "Metadata eligible outside recorded exposure: images=1, identities=1" in completed.stdout
    assert "NO_PARTITION_SELECTED" in completed.stdout
    assert "Identity reference: PROVIDER_EXPERT_CURATED; independent field validation: NOT_ESTABLISHED" in completed.stdout
    assert "Evidence annotations: NOT_READY" in completed.stdout
    assert "archived history remains at local_data/history/source" in completed.stdout
    assert "Learning capacity (raw metadata only; future roles unassigned)" in completed.stdout
    assert "Known (source, encounter) groups: 1; multi-image: 1; spanning multiple official identities: 1" in completed.stdout
    assert "Images with unknown encounters: 0" in completed.stdout
    assert "Identities with >=2 distinct known encounters: recorded_exposure=0/1; no_recorded_exposure=0/1" in completed.stdout
    assert completed.stdout.index("Current inventory flags:") < completed.stdout.index(
        "Learning capacity (raw metadata only; future roles unassigned)"
    )
    assert _snapshot_tree(tmp_path) == before

    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": ["cli_a"],
        "individual_ids": ["lynx_b"],
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    before_failure = _snapshot_tree(tmp_path)
    mismatched = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False
    )
    assert mismatched.returncode != 0
    assert "exposure individual_ids do not agree" in mismatched.stderr
    assert _snapshot_tree(tmp_path) == before_failure


def test_supervision_cli_prints_a_readonly_json_audit_and_rejects_learning_bundle(tmp_path):
    config, _ = _write_cli_fixture(tmp_path)
    learning = _write_learning_fixture(tmp_path)
    before = _snapshot_tree(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(SCRIPT), "--config", str(config), "--supervision"]

    completed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )

    assert completed.returncode == 0, completed.stderr
    audit = json.loads(completed.stdout)
    assert audit["schema_version"] == "pferi.supervision_capacity.1"
    assert audit["method_version"] == "pferi.raw_annotation_capacity.1"
    assert audit["status"] == "METADATA_ONLY_NOT_QUALIFIED"
    assert audit["git_commit"]
    from pferi.data.core import sha256_file

    assert audit["implementation_sha256"] == {
        relative: sha256_file(ROOT / relative)
        for relative in (
            "scripts/inspect_resources.py", "src/pferi/data/inventory.py",
            "src/pferi/data/core.py",
        )
    }
    assert audit["generated_at_utc"].endswith("Z")
    assert set(audit["inputs"]) == {"resources_config", "metadata_csv", "recorded_exposure"}
    assert all(len(item["sha256"]) == 64 for item in audit["inputs"].values())
    assert audit["capacity"]["raw_image_count"] == 2
    assert audit["capacity"]["raw_identity_count"] == 2
    assert audit["capacity"]["by_recorded_exposure"]["recorded_exposure"] == {
        "raw_image_count": 1,
        "raw_identity_count": 1,
        "nonblank_pose_image_count": 1,
        "nonblank_pose_identity_count": 1,
    }
    assert "CzechLynx raw identity inventory" not in completed.stdout
    assert "individual_id" not in completed.stdout
    assert _snapshot_tree(tmp_path) == before

    ambiguous = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--config", str(config),
            "--learning-bundle", str(learning), "--supervision",
        ],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert ambiguous.returncode == 2
    assert "not allowed with argument" in ambiguous.stderr
    assert _snapshot_tree(tmp_path) == before


def test_resource_inspection_does_not_run_models_or_persist_outputs(tmp_path, monkeypatch):
    from pferi import io, matcher
    from pferi.data import core

    config, exposure = _write_cli_fixture(tmp_path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("resource inspection invoked execution or persistence")

    for module, name in (
        (matcher, "load_miewid_model"),
        (matcher, "extract_miewid_features"),
        (matcher, "run_common_matcher_pair"),
        (io, "_atomic_write_json"),
        (core, "write_csv"),
    ):
        monkeypatch.setattr(module, name, forbidden)

    inspector = runpy.run_path(str(SCRIPT), run_name="inspect_resources")
    inspector["inspect_resources"](config)
    inspector["inspect_resources"](config, supervision=True)
    learning = _write_learning_fixture(tmp_path)
    before = _snapshot_tree(tmp_path)
    inspector["inspect_resources"](config, learning_bundle=learning)
    assert _snapshot_tree(tmp_path) == before
    record = json.loads(learning.read_text())
    record["cases"][0]["images"]["a"]["source_path"] = "wrong/image.jpg"
    learning.write_text(json.dumps(record), encoding="utf-8")
    before_failure = _snapshot_tree(tmp_path)
    with pytest.raises(ValueError, match="source"):
        inspector["inspect_resources"](config, learning_bundle=learning)
    assert _snapshot_tree(tmp_path) == before_failure

    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": ["cli_a"],
        "individual_ids": ["lynx_b"],
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="exposure individual_ids do not agree"):
        inspector["inspect_resources"](config)
