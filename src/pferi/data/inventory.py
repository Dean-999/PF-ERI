"""Metadata-only inventory of raw CzechLynx identities and image rows."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from itertools import combinations

import pandas as pd

from pferi.data.core import image_id, source_path


REGION_VALIDATION_SOURCES = ("foe_bohemia", "foe_carpaths", "snpa")
SPLIT_FIELDS = (
    "split-geo_aware", "split-time_open", "split-time_closed", "split-pose",
)


def _is_unknown(value) -> bool:
    return pd.isna(value) or (isinstance(value, str) and value.strip().upper() in {"", "UNKNOWN"})


def summarize_learning_capacity(inventory: Mapping) -> dict:
    """Summarize raw metadata groups without applying eligibility or selecting roles."""
    encounter_groups = {}
    encounters_by_identity = {}
    unknown_encounter_image_count = 0
    for row in inventory["images"]:
        encounter = row["encounter_id"]
        if _is_unknown(encounter):
            unknown_encounter_image_count += 1
            continue
        key = (row["source"], encounter)
        group = encounter_groups.setdefault(key, {"image_count": 0, "individual_ids": set()})
        group["image_count"] += 1
        group["individual_ids"].add(row["individual_id"])
        encounters_by_identity.setdefault(row["individual_id"], set()).add(key)

    identities_by_exposure = {
        "recorded_exposure": {"identity_count": 0, "with_at_least_2_known_encounters": 0},
        "no_recorded_exposure": {"identity_count": 0, "with_at_least_2_known_encounters": 0},
    }
    for identity in inventory["identities"]:
        exposure = "recorded_exposure" if identity["recorded_development"] else "no_recorded_exposure"
        counts = identities_by_exposure[exposure]
        counts["identity_count"] += 1
        if len(encounters_by_identity.get(identity["individual_id"], ())) >= 2:
            counts["with_at_least_2_known_encounters"] += 1

    return {
        "known_source_encounter_group_count": len(encounter_groups),
        "multi_image_encounter_group_count": sum(
            group["image_count"] > 1 for group in encounter_groups.values()
        ),
        "multi_identity_encounter_group_count": sum(
            len(group["individual_ids"]) > 1 for group in encounter_groups.values()
        ),
        "unknown_encounter_image_count": unknown_encounter_image_count,
        "identity_encounter_capacity_by_exposure": identities_by_exposure,
    }


def _two_role_state_feasibility(state_groups: Mapping) -> dict:
    """Check whether every state-support group set can span two colors."""
    constraints = []
    for state, groups in sorted(state_groups.items()):
        support = set(groups)
        constraints.append((state, support))
    blocking = [
        {"state": state, "dependency_group_count": len(support)}
        for state, support in constraints if len(support) < 2
    ]
    if blocking:
        return {
            "feasible": False,
            "blocking_states": blocking,
            "reason": "INSUFFICIENT_STATE_GROUP_SUPPORT",
            "search_nodes": 0,
        }

    variable_edges = {}
    for state, support in constraints:
        for group_id in support:
            variable_edges.setdefault(group_id, set()).add(state)

    search_nodes = 0

    def propagate(assignments):
        changed = True
        while changed:
            changed = False
            for _, support in constraints:
                colors = {assignments[group] for group in support if group in assignments}
                remaining = sorted(group for group in support if group not in assignments)
                if len(colors) == 2:
                    continue
                if not remaining:
                    return False
                if colors and len(remaining) == 1:
                    group = remaining[0]
                    required = 1 - next(iter(colors))
                    if group in assignments and assignments[group] != required:
                        return False
                    if group not in assignments:
                        assignments[group] = required
                        changed = True
        return True

    def search(assignments):
        nonlocal search_nodes
        search_nodes += 1
        assignments = assignments.copy()
        if not propagate(assignments):
            return False

        unresolved = []
        for state, support in constraints:
            colors = {assignments[group] for group in support if group in assignments}
            if len(colors) < 2:
                unresolved.append((state, support))
        if not unresolved:
            return True

        candidates = set().union(*(support for _, support in unresolved)) - assignments.keys()
        group_id = min(candidates, key=lambda item: (-len(variable_edges[item]), item))
        return any(search({**assignments, group_id: color}) for color in (0, 1))

    feasible = search({})
    return {
        "feasible": feasible,
        "blocking_states": [],
        "reason": "FEASIBLE" if feasible else "JOINT_NON_TWO_COLORABLE",
        "search_nodes": search_nodes,
    }


def summarize_evidence_group_capacity(observations, provider_rows) -> dict:
    """Measure known-metadata dependency groups and finite two-color state support."""
    from pferi.data.evidence import COMPONENT_FIELDS, COMPONENT_STATES

    observations, provider_rows = list(observations), list(provider_rows)
    required_provider_fields = {"path", "unique_name", "source", "encounter"}
    provider_by_id, provider_by_path = {}, {}
    provider_unknown_encounter_ids = set()
    identity_groups, encounter_groups = {}, {}

    for index, row in enumerate(provider_rows, 2):
        if not isinstance(row, Mapping):
            raise ValueError(f"provider row {index} must be a mapping")
        missing = required_provider_fields - set(row)
        if missing:
            raise ValueError(f"provider row {index} is missing fields: {sorted(missing)}")
        identity, source, raw_path, encounter = (
            row["unique_name"], row["source"], row["path"], row["encounter"]
        )
        if not isinstance(identity, str) or _is_unknown(identity):
            raise ValueError(f"provider row {index} has an unknown identity")
        if not isinstance(source, str) or _is_unknown(source):
            raise ValueError(f"provider row {index} has an unknown source")
        if not isinstance(raw_path, str):
            raise ValueError(f"provider row {index} has an invalid path")
        path = source_path(raw_path)
        identifier = image_id(path)
        if path in provider_by_path or identifier in provider_by_id:
            raise ValueError("provider rows contain duplicate source paths or ambiguous image IDs")
        if not isinstance(encounter, str):
            raise ValueError(f"provider row {index} has an invalid encounter ID")
        provider = {
            "image_id": identifier, "source_path": path, "individual_id": identity,
            "source": source, "encounter_id": encounter,
        }
        provider_by_id[identifier] = provider
        provider_by_path[path] = identifier
        identity_groups.setdefault(identity, []).append(identifier)
        if _is_unknown(encounter):
            provider_unknown_encounter_ids.add(identifier)
        else:
            encounter_groups.setdefault((source, encounter), []).append(identifier)

    parent = {identifier: identifier for identifier in provider_by_id}

    def find(identifier):
        while parent[identifier] != identifier:
            parent[identifier] = parent[parent[identifier]]
            identifier = parent[identifier]
        return identifier

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for members in identity_groups.values():
        for identifier in members[1:]:
            union(members[0], identifier)
    for members in encounter_groups.values():
        for identifier in members[1:]:
            union(members[0], identifier)

    observation_keys, pair_by_case = set(), {}
    hashes_by_image = {}
    endpoint_unknown_image_ids, endpoint_unknown_case_keys = set(), set()
    for index, observation in enumerate(observations, 1):
        if not isinstance(observation, Mapping):
            raise ValueError(f"observation {index} must be a mapping")
        for field in ("cohort", "case_id", "assessor_id", "images", "components"):
            if field not in observation:
                raise ValueError(f"observation {index} is missing field {field!r}")
        cohort, case_id, assessor_id = (
            observation["cohort"], observation["case_id"], observation["assessor_id"]
        )
        for field, value in (("cohort", cohort), ("case_id", case_id), ("assessor_id", assessor_id)):
            if not isinstance(value, str) or _is_unknown(value):
                raise ValueError(f"observation {index}.{field} must be a known ID")
        observation_key = (cohort, case_id, assessor_id)
        if observation_key in observation_keys:
            raise ValueError(f"observation {index} has a duplicate cohort/case/assessor key")
        observation_keys.add(observation_key)
        case_key = (cohort, case_id)

        images = observation["images"]
        if not isinstance(images, Mapping) or set(images) != {"a", "b"}:
            raise ValueError(f"observation {index}.images must contain exactly sides a and b")
        endpoints = []
        for side in ("a", "b"):
            where = f"observation {index}.images.{side}"
            image = images[side]
            required_image_fields = {
                "image_id", "source_path", "individual_id", "source", "encounter_id",
                "source_image_sha256",
            }
            if not isinstance(image, Mapping):
                raise ValueError(f"{where} must be a mapping")
            missing = required_image_fields - set(image)
            if missing:
                raise ValueError(f"{where} is missing fields: {sorted(missing)}")
            identifier, raw_path = image["image_id"], image["source_path"]
            if not isinstance(raw_path, str):
                raise ValueError(f"{where}.source_path must be text")
            path = source_path(raw_path)
            if not isinstance(identifier, str) or identifier != image_id(path):
                raise ValueError(f"{where}.image_id does not match its source path")
            provider_id = provider_by_path.get(path)
            if provider_id != identifier or identifier not in provider_by_id:
                raise ValueError(f"{where} is absent from the provider metadata")
            provider = provider_by_id[identifier]
            identity, source = image["individual_id"], image["source"]
            if not isinstance(identity, str) or _is_unknown(identity):
                raise ValueError(f"{where}.individual_id must be a known ID")
            if not isinstance(source, str) or _is_unknown(source):
                raise ValueError(f"{where}.source is invalid")
            if (image["source_path"] != provider["source_path"]
                    or identity != provider["individual_id"]
                    or source != provider["source"]):
                raise ValueError(f"{where} metadata does not match the provider row")
            observation_encounter = image["encounter_id"]
            provider_encounter = provider["encounter_id"]
            if not isinstance(observation_encounter, str):
                raise ValueError(f"{where}.encounter_id must be text")
            if observation_encounter != provider_encounter:
                raise ValueError(f"{where}.encounter_id does not match the provider row")
            digest = image["source_image_sha256"]
            if digest is not None and not isinstance(digest, str):
                raise ValueError(f"{where}.source_image_sha256 must be text or null")
            if not _is_unknown(digest):
                if (not isinstance(digest, str) or len(digest) != 64
                        or any(char not in "0123456789abcdef" for char in digest)):
                    raise ValueError(f"{where}.source_image_sha256 must be a lowercase SHA-256 digest or null")
                prior = hashes_by_image.setdefault(identifier, digest)
                if prior != digest:
                    raise ValueError(f"{where}.source_image_sha256 conflicts with another observation")
            endpoints.append(identifier)
            if identifier in provider_unknown_encounter_ids:
                endpoint_unknown_image_ids.add(identifier)

        if endpoints[0] == endpoints[1]:
            raise ValueError(f"observation {index} must bind two distinct images")
        prior_pair = pair_by_case.setdefault(case_key, tuple(endpoints))
        if prior_pair != tuple(endpoints):
            raise ValueError(f"observation {index} pair endpoints differ across assessors")
        union(*endpoints)
        if any(endpoint in provider_unknown_encounter_ids for endpoint in endpoints):
            endpoint_unknown_case_keys.add(case_key)

        components = observation["components"]
        if not isinstance(components, Mapping) or set(components) != set(COMPONENT_FIELDS):
            raise ValueError(f"observation {index}.components must contain the six component fields")
        for field in COMPONENT_FIELDS:
            component = components[field]
            if not isinstance(component, Mapping):
                raise ValueError(f"observation {index}.components.{field} must be a mapping")
            missing = {"state", "source_applicable", "observation_status"} - set(component)
            if missing:
                raise ValueError(
                    f"observation {index}.components.{field} is missing fields: {sorted(missing)}"
                )
            state, applicable, status = (
                component["state"], component["source_applicable"],
                component["observation_status"],
            )
            if state is not None and (not isinstance(state, str) or state not in COMPONENT_STATES):
                raise ValueError(f"observation {index}.components.{field}.state is invalid")
            if type(applicable) is not bool:
                raise ValueError(f"observation {index}.components.{field}.source_applicable must be boolean")
            if not isinstance(status, str) or status not in {
                "OBSERVED", "MISSING", "UNRESOLVED", "INCOMPLETE", "TECHNICAL_FAILURE",
            }:
                raise ValueError(f"observation {index}.components.{field}.observation_status is invalid")
            if applicable and (status != "OBSERVED" or state not in COMPONENT_STATES):
                raise ValueError(f"observation {index}.components.{field} has an invalid applicable mask")
            if status == "OBSERVED" and state not in COMPONENT_STATES:
                raise ValueError(f"observation {index}.components.{field} has no observed state")
            if status != "OBSERVED" and state is not None:
                raise ValueError(f"observation {index}.components.{field} has a state without an observation")

    hashes_to_images = {}
    for identifier, digest in hashes_by_image.items():
        hashes_to_images.setdefault(digest, []).append(identifier)
    for members in hashes_to_images.values():
        for identifier in members[1:]:
            union(members[0], identifier)

    metadata_components = {}
    for identifier, provider in provider_by_id.items():
        component = metadata_components.setdefault(find(identifier), {"image_ids": set(), "identity_ids": set()})
        component["image_ids"].add(identifier)
        component["identity_ids"].add(provider["individual_id"])

    cases_by_component = {}
    for case_key, endpoints in pair_by_case.items():
        root = find(endpoints[0])
        cases_by_component.setdefault(root, set()).add(case_key)

    groups, group_id_by_case = [], {}
    for root, case_keys in cases_by_component.items():
        component = metadata_components[root]
        casekeys = [
            {"cohort": cohort, "case_id": case_id}
            for cohort, case_id in sorted(case_keys)
        ]
        image_ids = sorted(component["image_ids"])
        identity_ids = sorted(component["identity_ids"])
        groups.append({"casekeys": casekeys, "image_ids": image_ids, "identity_ids": identity_ids})
    groups.sort(key=lambda group: (
        tuple((case["cohort"], case["case_id"]) for case in group["casekeys"]),
        tuple(group["image_ids"]), tuple(group["identity_ids"]),
    ))
    for index, group in enumerate(groups, 1):
        group_id = f"eg_{index:04d}"
        group["group_id"] = group_id
        for case in group["casekeys"]:
            group_id_by_case[(case["cohort"], case["case_id"])] = group_id

    sampled_unknown_image_ids, sampled_unknown_case_keys = set(), set()
    for case_key, endpoints in pair_by_case.items():
        closure_unknown = provider_unknown_encounter_ids & metadata_components[find(endpoints[0])]["image_ids"]
        sampled_unknown_image_ids.update(closure_unknown)
        if closure_unknown:
            sampled_unknown_case_keys.add(case_key)

    head_positions = {
        "visibility": ("visibility_a", "visibility_b"),
        "detail": ("detail_a", "detail_b"),
        "same_side": ("same_side",),
        "common_extent": ("common_extent",),
    }
    positions_by_head = {position: head for head, positions in head_positions.items() for position in positions}
    slot_support_groups = {
        field: {state: set() for state in COMPONENT_STATES} for field in COMPONENT_FIELDS
    }
    head_support_positions = {
        head: {state: 0 for state in COMPONENT_STATES} for head in head_positions
    }
    head_support_groups = {
        head: {state: set() for state in COMPONENT_STATES} for head in head_positions
    }
    slot_support_positions = {
        field: {state: 0 for state in COMPONENT_STATES} for field in COMPONENT_FIELDS
    }
    for observation in observations:
        group_id = group_id_by_case[(observation["cohort"], observation["case_id"])]
        for field in COMPONENT_FIELDS:
            component = observation["components"][field]
            if component["source_applicable"]:
                state = component["state"]
                slot_support_positions[field][state] += 1
                slot_support_groups[field][state].add(group_id)
                head = positions_by_head[field]
                head_support_positions[head][state] += 1
                head_support_groups[head][state].add(group_id)

    def support_table(position_counts, group_sets):
        return {
            name: {
                state: {
                    "observed_position_count": position_counts[name][state],
                    "dependency_group_count": len(group_sets[name][state]),
                    "group_ids": sorted(group_sets[name][state]),
                }
                for state in COMPONENT_STATES
            }
            for name in position_counts
        }

    slot_support = support_table(slot_support_positions, slot_support_groups)
    head_support = {
        head: {
            "positions": list(positions),
            "states": {
                state: {
                    "observed_position_count": head_support_positions[head][state],
                    "dependency_group_count": len(head_support_groups[head][state]),
                    "group_ids": sorted(head_support_groups[head][state]),
                }
                for state in COMPONENT_STATES
            },
        }
        for head, positions in head_positions.items()
    }

    def feasibility(state_groups, sampled_unknown):
        result = _two_role_state_feasibility(state_groups)
        if result["feasible"]:
            status = "INCONCLUSIVE_UNKNOWN_DEPENDENCIES" if sampled_unknown else "FEASIBLE_KNOWN_METADATA"
        elif result["reason"] == "INSUFFICIENT_STATE_GROUP_SUPPORT":
            status = "INSUFFICIENT_STATE_GROUP_SUPPORT"
        else:
            status = "JOINT_NON_TWO_COLORABLE"
        return {**result, "status": status}

    sampled_unknown = bool(sampled_unknown_image_ids)
    slot_feasibility = {
        field: feasibility(slot_support_groups[field], sampled_unknown)
        for field in COMPONENT_FIELDS
    }
    head_feasibility = {
        head: feasibility(head_support_groups[head], sampled_unknown)
        for head in head_positions
    }
    head_subset_feasibility = {}
    eligible_heads = ("visibility", "detail", "same_side")
    for size in range(1, len(eligible_heads) + 1):
        for subset in combinations(eligible_heads, size):
            name = "+".join(subset)
            if len(subset) == 1:
                head_subset_feasibility[name] = head_feasibility[subset[0]]
            else:
                state_groups = {
                    f"{head}:{state}": groups
                    for head in subset for state, groups in head_support_groups[head].items()
                }
                head_subset_feasibility[name] = feasibility(state_groups, sampled_unknown)

    full_state_groups = {
        f"{field}:{state}": groups
        for field in COMPONENT_FIELDS for state, groups in slot_support_groups[field].items()
    }
    full_feasibility = feasibility(full_state_groups, sampled_unknown)
    unknown_ledger = {
        "known_only_constraint": "Merge only known (source, encounter_id) values; never merge unknown encounters.",
        "provider_unknown_encounter_image_count": len(provider_unknown_encounter_ids),
        "sampled_dependency_closure_unknown_encounter_image_count": len(sampled_unknown_image_ids),
        "sampled_endpoint_unknown_encounter_image_count": len(endpoint_unknown_image_ids),
        "sampled_dependency_closure_unknown_case_count": len(sampled_unknown_case_keys),
        "sampled_endpoint_unknown_case_count": len(endpoint_unknown_case_keys),
    }
    full_condition_status = full_feasibility["status"]
    return {
        "schema_version": "pferi.evidence_group_capacity.1",
        "protocol": "pferi.evidence_group_capacity.1",
        "decision": {
            "full_condition_status": full_condition_status,
            "known_feasible": full_feasibility["feasible"],
            "roles_assigned": False,
            "training_run_admitted": False,
            "interpretation": (
                "Known-metadata grouping is a necessary support check, not an assignment or training admission."
                if full_condition_status != "INCONCLUSIVE_UNKNOWN_DEPENDENCIES" else
                "Known dependencies pass, but sampled unknown encounters leave independence inconclusive."
            ),
        },
        "capacity": {
            "method_version": "pferi.evidence_group_capacity.1",
            "groups": groups,
            "slot_support": slot_support,
            "head_support": head_support,
            "slot_feasibility": slot_feasibility,
            "head_feasibility": head_feasibility,
            "head_subset_feasibility": head_subset_feasibility,
            "full_six_slot_three_state_feasibility": full_feasibility,
            "unknown_ledger": unknown_ledger,
            "interpretation": (
                "Observed positions include pooled assessor observations; they are not independent new cases. "
                "Two dependency groups per required state are necessary but not sufficient for joint two-color feasibility."
            ),
        },
    }


def select_partial_evidence_groups(capacity: Mapping) -> dict:
    """Allocate every known group to FIT/CHECK under the approved partial-head rule."""
    from pferi.data.evidence import COMPONENT_STATES

    if not isinstance(capacity, Mapping):
        raise ValueError("capacity must be a mapping")
    groups = capacity.get("groups")
    if not isinstance(groups, list):
        raise ValueError("capacity.groups must be a list")

    group_ids = []
    for index, group in enumerate(groups, 1):
        if not isinstance(group, Mapping):
            raise ValueError(f"capacity.groups[{index - 1}] must be a mapping")
        group_id = group.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"capacity.groups[{index - 1}].group_id must be a known ID")
        if group_id in group_ids:
            raise ValueError(f"capacity.groups contains duplicate group ID {group_id!r}")
        group_ids.append(group_id)
    if len(group_ids) < 2:
        raise ValueError("partial evidence allocation requires at least two dependency groups")

    required_heads = ("visibility", "detail", "same_side")
    actual_group_ids = set(group_ids)
    head_support = capacity.get("head_support")
    if not isinstance(head_support, Mapping):
        raise ValueError("capacity.head_support must be a mapping")
    state_group_ids = {}
    for head in required_heads:
        head_data = head_support.get(head)
        if not isinstance(head_data, Mapping) or not isinstance(head_data.get("states"), Mapping):
            raise ValueError(f"capacity.head_support[{head!r}].states must be a mapping")
        for state in COMPONENT_STATES:
            state_data = head_data["states"].get(state)
            if not isinstance(state_data, Mapping) or not isinstance(state_data.get("group_ids"), list):
                raise ValueError(f"capacity.head_support[{head!r}].states[{state!r}].group_ids must be a list")
            support_ids = state_data["group_ids"]
            if any(not isinstance(group_id, str) for group_id in support_ids):
                raise ValueError(f"capacity.head_support[{head!r}].states[{state!r}] has an invalid group ID")
            if len(support_ids) != len(set(support_ids)):
                raise ValueError(f"capacity.head_support[{head!r}].states[{state!r}] has duplicate group IDs")
            unknown_ids = set(support_ids) - actual_group_ids
            if unknown_ids:
                raise ValueError(
                    f"capacity.head_support[{head!r}].states[{state!r}] references unknown groups: "
                    f"{sorted(unknown_ids)}"
                )
            state_group_ids[(head, state)] = set(support_ids)

    check_size = len(group_ids) // 2
    ordered_group_ids = sorted(group_ids)
    for check_groups in combinations(ordered_group_ids, check_size):
        check_set = set(check_groups)
        fit_groups = [group_id for group_id in ordered_group_ids if group_id not in check_set]
        fit_set = set(fit_groups)
        if all(
            support & check_set and support & fit_set
            for support in state_group_ids.values()
        ):
            return {
                "rule": {
                    "check_group_count": "floor(G/2)",
                    "selection": "lexicographically_first_CHECK_combination_supporting_every_required_head_state_in_both_roles",
                    "fit_group_selection": "complement_of_CHECK",
                },
                "fit_group_ids": fit_groups,
                "check_group_ids": list(check_groups),
                "required_head_states": {
                    head: list(COMPONENT_STATES) for head in required_heads
                },
                "supporting_group_counts": {
                    role: {
                        head: {
                            state: len(state_group_ids[(head, state)] & role_groups)
                            for state in COMPONENT_STATES
                        }
                        for head in required_heads
                    }
                    for role, role_groups in (("FIT", fit_set), ("CHECK", check_set))
                },
            }

    raise ValueError(
        "no floor(G/2) CHECK allocation supports every required head/state in both FIT and CHECK"
    )


def summarize_supervision_capacity(provider_rows, *, recorded_identity_ids) -> dict:
    """Count raw pose, mask, and coat metadata without qualifying supervision."""
    required_fields = {
        "source", "unique_name", "path", "mask", "pose", "coat_pattern",
    }
    rows = list(provider_rows)
    if not isinstance(recorded_identity_ids, (set, frozenset)):
        raise ValueError("recorded_identity_ids must be a set of known IDs")
    if any(not isinstance(value, str) or _is_unknown(value) for value in recorded_identity_ids):
        raise ValueError("recorded_identity_ids must contain known, nonblank IDs")
    identities_by_source = {}
    identities_by_exposure = {
        "recorded_exposure": set(),
        "other_raw": set(),
    }
    counts_by_source = {}
    counts_by_exposure = {
        "recorded_exposure": Counter(),
        "other_raw": Counter(),
    }
    pose_identities_by_source = {}
    pose_identities_by_exposure = {
        "recorded_exposure": set(),
        "other_raw": set(),
    }
    state_counts = Counter()
    key_frequency = Counter()
    dictionary_key_counts = Counter()
    finite_point_count = 0
    finite_point_rows = set()
    outside_declared_canvas_point_count = 0
    outside_declared_canvas_rows = set()
    unknown_canvas_point_count = 0
    unknown_canvas_rows = set()
    nonblank_mask_count = 0
    declared_canvas_count = 0
    nonblank_undeclared_canvas_count = 0
    known_identities = set()
    coat_counts = Counter()
    missing_coat_count = 0

    for provider_row, row in enumerate(rows, 2):
        if not isinstance(row, Mapping):
            raise ValueError(f"provider row {provider_row} must be a mapping")
        missing = required_fields - set(row)
        if missing:
            raise ValueError(f"provider row {provider_row} is missing fields: {sorted(missing)}")
        identity, source = row["unique_name"], row["source"]
        if not isinstance(identity, str) or _is_unknown(identity):
            raise ValueError(f"provider row {provider_row} has an unknown identity")
        if not isinstance(source, str) or _is_unknown(source):
            raise ValueError(f"provider row {provider_row} has an unknown source")
        known_identities.add(identity)

        group = "recorded_exposure" if identity in recorded_identity_ids else "other_raw"
        identities_by_source.setdefault(source, set()).add(identity)
        identities_by_exposure[group].add(identity)
        counts_by_source.setdefault(source, Counter())["raw_image_count"] += 1
        counts_by_exposure[group]["raw_image_count"] += 1

        raw_mask = row["mask"]
        canvas = None
        has_mask_text = isinstance(raw_mask, str) and bool(raw_mask.strip())
        if has_mask_text:
            nonblank_mask_count += 1
            try:
                mask = json.loads(raw_mask)
            except json.JSONDecodeError:
                mask = None
            size = mask.get("size") if isinstance(mask, dict) else None
            if (
                isinstance(size, list) and len(size) == 2
                and all(type(value) is int and value > 0 for value in size)
            ):
                canvas = size
                declared_canvas_count += 1
            else:
                nonblank_undeclared_canvas_count += 1

        raw_pose = row["pose"]
        has_pose_text = isinstance(raw_pose, str) and bool(raw_pose.strip())
        if has_pose_text:
            counts_by_source[source]["nonblank_pose_image_count"] += 1
            counts_by_exposure[group]["nonblank_pose_image_count"] += 1
            pose_identities_by_source.setdefault(source, set()).add(identity)
            pose_identities_by_exposure[group].add(identity)
            try:
                pose = json.loads(raw_pose)
            except json.JSONDecodeError:
                state_counts["malformed_json"] += 1
            else:
                if isinstance(pose, dict):
                    dictionary_key_counts[len(pose)] += 1
                if pose == {}:
                    state_counts["empty_object"] += 1
                elif not isinstance(pose, dict):
                    state_counts["invalid_coordinate_structure"] += 1
                else:
                    valid_structure = True
                    points = []
                    for name, coordinates in pose.items():
                        key_frequency[name] += 1
                        if not isinstance(name, str) or not name.strip():
                            valid_structure = False
                        point_is_valid = (
                            isinstance(coordinates, list)
                            and len(coordinates) == 2
                            and all(
                                type(value) is int
                                or (type(value) is float and math.isfinite(value))
                                for value in coordinates
                            )
                        )
                        if point_is_valid:
                            points.append(coordinates)
                        else:
                            valid_structure = False
                    state_counts[
                        "nonempty_well_formed" if valid_structure
                        else "invalid_coordinate_structure"
                    ] += 1

                    for x, y in points:
                        finite_point_count += 1
                        finite_point_rows.add(provider_row)
                        if canvas is None:
                            unknown_canvas_point_count += 1
                            unknown_canvas_rows.add(provider_row)
                        elif not (0 <= x < canvas[1] and 0 <= y < canvas[0]):
                            outside_declared_canvas_point_count += 1
                            outside_declared_canvas_rows.add(provider_row)
        else:
            state_counts["missing"] += 1

        coat = row["coat_pattern"]
        if isinstance(coat, str) and coat.strip():
            coat_counts[coat] += 1
        else:
            missing_coat_count += 1

    unknown_recorded_ids = sorted(recorded_identity_ids - known_identities)
    if unknown_recorded_ids:
        raise ValueError(
            "recorded_identity_ids contains IDs absent from the provider rows: "
            f"{unknown_recorded_ids}"
        )

    by_source = {}
    for source in sorted(identities_by_source):
        counts = counts_by_source[source]
        by_source[source] = {
            "raw_image_count": counts["raw_image_count"],
            "raw_identity_count": len(identities_by_source[source]),
            "nonblank_pose_image_count": counts["nonblank_pose_image_count"],
            "nonblank_pose_identity_count": len(pose_identities_by_source.get(source, set())),
        }
    by_exposure = {}
    for group in ("recorded_exposure", "other_raw"):
        counts = counts_by_exposure[group]
        by_exposure[group] = {
            "raw_image_count": counts["raw_image_count"],
            "raw_identity_count": len(identities_by_exposure[group]),
            "nonblank_pose_image_count": counts["nonblank_pose_image_count"],
            "nonblank_pose_identity_count": len(pose_identities_by_exposure[group]),
        }

    return {
        "raw_image_count": len(rows),
        "raw_identity_count": len(known_identities),
        "by_source": by_source,
        "by_recorded_exposure": by_exposure,
        "mask": {
            "nonblank_image_count": nonblank_mask_count,
            "declared_canvas_image_count": declared_canvas_count,
            "nonblank_without_declared_canvas_image_count": nonblank_undeclared_canvas_count,
            "canvas_unavailable_image_count": len(rows) - declared_canvas_count,
        },
        "pose": {
            "image_count_by_state": {
                state: state_counts[state]
                for state in (
                    "missing", "empty_object", "malformed_json",
                    "invalid_coordinate_structure", "nonempty_well_formed",
                )
            },
            "raw_key_name_count": len(key_frequency),
            "raw_key_frequency_by_name": dict(sorted(key_frequency.items())),
            "dictionary_key_count_image_counts": {
                str(key_count): count
                for key_count, count in sorted(dictionary_key_counts.items())
            },
            "finite_2d_numeric_point_count": finite_point_count,
            "image_count_with_finite_points": len(finite_point_rows),
            "outside_declared_canvas_point_count": outside_declared_canvas_point_count,
            "outside_declared_canvas_image_count": len(outside_declared_canvas_rows),
            "unknown_canvas_point_count": unknown_canvas_point_count,
            "unknown_canvas_image_count": len(unknown_canvas_rows),
        },
        "coat_pattern": {
            "raw_category_image_counts": dict(sorted(coat_counts.items())),
            "missing_image_count": missing_coat_count,
        },
    }


def build_raw_identity_inventory(
    provider_rows,
    *,
    available_image_ids,
    development_image_ids,
    legacy_flagged_identity_ids,
    metadata_assigned_identity_ids,
) -> dict:
    """Inventory provider metadata without loading images or copying mask text."""
    required_fields = {
        "source", "date", "encounter", "unique_name", "path", "trap_id", "mask",
        *SPLIT_FIELDS,
    }
    rows = list(provider_rows)
    image_rows, seen_ids, seen_paths = [], set(), set()
    for provider_row, provider in enumerate(rows, 2):
        if not isinstance(provider, Mapping):
            raise ValueError(f"provider row {provider_row} must be a mapping")
        missing = required_fields - set(provider)
        if missing:
            raise ValueError(f"provider row {provider_row} is missing fields: {sorted(missing)}")
        individual_id, source, raw_path = (
            provider["unique_name"], provider["source"], provider["path"]
        )
        if not isinstance(individual_id, str) or _is_unknown(individual_id):
            raise ValueError(f"provider row {provider_row} has an unknown identity")
        if not isinstance(source, str) or _is_unknown(source) or source not in REGION_VALIDATION_SOURCES:
            raise ValueError(f"provider row {provider_row} has an unknown source")
        if not isinstance(raw_path, str):
            raise ValueError(f"provider row {provider_row} has an invalid path")
        relative_path = source_path(raw_path)
        identifier = image_id(relative_path)
        if relative_path in seen_paths or identifier in seen_ids:
            raise ValueError("provider rows contain duplicate source paths or ambiguous image IDs")
        seen_paths.add(relative_path)
        seen_ids.add(identifier)

        date_source = provider["date"]
        parsed_date = None
        if not _is_unknown(date_source):
            try:
                parsed_date = datetime.strptime(date_source, "%d-%m-%Y").date().isoformat()
            except (TypeError, ValueError):
                pass
        encounter_id = provider["encounter"]
        raw_mask = provider["mask"]
        mask_present = isinstance(raw_mask, str) and bool(raw_mask.strip())
        image_rows.append({
            "provider_row": provider_row,
            "image_id": identifier,
            "source": source,
            "source_path": relative_path,
            "individual_id": individual_id,
            "date_source": date_source,
            "parsed_date": parsed_date,
            "encounter_id": encounter_id,
            "trap_id_source": provider["trap_id"],
            **{field: provider[field] for field in SPLIT_FIELDS},
            "file_available": False,
            "mask_present": mask_present,
            "_date_invalid": not _is_unknown(date_source) and parsed_date is None,
        })

    known_image_ids = set(seen_ids)
    known_identity_ids = {row["individual_id"] for row in image_rows}

    def checked_ids(name, values, known):
        if not isinstance(values, (set, frozenset)):
            raise ValueError(f"{name} must be a set of known IDs")
        normalized = set()
        for value in values:
            if not isinstance(value, str) or _is_unknown(value):
                raise ValueError(f"{name} must contain known, nonblank IDs")
            normalized.add(value)
        unknown = sorted(normalized - known)
        if unknown:
            raise ValueError(f"{name} contains IDs absent from the provider rows: {unknown}")
        return normalized

    available = checked_ids("available_image_ids", available_image_ids, known_image_ids)
    development_images = checked_ids(
        "development_image_ids", development_image_ids, known_image_ids
    )
    legacy_ids = checked_ids(
        "legacy_flagged_identity_ids", legacy_flagged_identity_ids, known_identity_ids
    )
    assigned_ids = checked_ids(
        "metadata_assigned_identity_ids", metadata_assigned_identity_ids, known_identity_ids
    )

    dates_by_encounter = {}
    rows_by_encounter = {}
    for row in image_rows:
        source, encounter, date = row["source"], row["encounter_id"], row["parsed_date"]
        if _is_unknown(encounter):
            continue
        key = (source, encounter)
        rows_by_encounter.setdefault(key, []).append(row)
        if date is not None:
            dates_by_encounter.setdefault(key, set()).add(date)
    conflicting_encounters = {
        key for key, dates in dates_by_encounter.items() if len(dates) > 1
    }
    conflicts = [
        {
            "source": source,
            "encounter_id": encounter,
            "parsed_dates": sorted(dates_by_encounter[(source, encounter)]),
            "provider_rows": [row["provider_row"] for row in rows_by_encounter[(source, encounter)]],
            "image_ids": [row["image_id"] for row in rows_by_encounter[(source, encounter)]],
        }
        for source, encounter in sorted(conflicting_encounters)
    ]

    for row in image_rows:
        row["file_available"] = row["image_id"] in available
        reasons = []
        if not row["file_available"]:
            reasons.append("file_unavailable")
        if not row["mask_present"]:
            reasons.append("missing_mask")
        if row.pop("_date_invalid"):
            reasons.append("invalid_date")
        elif row["parsed_date"] is None:
            reasons.append("unknown_date")
        if _is_unknown(row["encounter_id"]):
            reasons.append("unknown_encounter")
        if _is_unknown(row["trap_id_source"]):
            reasons.append("unknown_trap")
        if (not _is_unknown(row["encounter_id"])
                and (row["source"], row["encounter_id"]) in conflicting_encounters):
            reasons.append("conflicting_encounter_dates")
        row["eligibility_reasons"] = reasons
        row["metadata_eligible"] = not reasons

    identities_by_id = {}
    for row in image_rows:
        individual = row["individual_id"]
        identities_by_id.setdefault(individual, []).append(row)

    identities = []
    for individual in sorted(identities_by_id):
        members = identities_by_id[individual]
        counts_by_source = Counter(row["source"] for row in members)
        counts_by_split = {
            field: dict(sorted(Counter(row[field] for row in members).items()))
            for field in SPLIT_FIELDS
        }
        date_counts = Counter(row["parsed_date"] for row in members if row["parsed_date"] is not None)
        identities.append({
            "individual_id": individual,
            "image_ids": [row["image_id"] for row in members],
            "sources": sorted(counts_by_source),
            "image_count": len(members),
            "metadata_eligible_image_count": sum(row["metadata_eligible"] for row in members),
            "counts_by_source": dict(sorted(counts_by_source.items())),
            "counts_by_split": counts_by_split,
            "dates": sorted(date_counts),
            "date_counts": dict(sorted(date_counts.items())),
            "recorded_development": any(row["image_id"] in development_images for row in members),
            "legacy_history_flag": individual in legacy_ids,
            "assigned_in_stopped_preparation": individual in assigned_ids,
        })

    by_source = {}
    for source in sorted({row["source"] for row in image_rows}):
        members = [row for row in image_rows if row["source"] == source]
        eligible_members = [row for row in members if row["metadata_eligible"]]
        by_source[source] = {
            "raw_image_count": len(members),
            "raw_identity_count": len({row["individual_id"] for row in members}),
            "metadata_eligible_image_count": len(eligible_members),
            "metadata_eligible_identity_count": len({row["individual_id"] for row in eligible_members}),
        }
    provider_split_counts = {
        field: dict(sorted(Counter(row[field] for row in image_rows).items()))
        for field in SPLIT_FIELDS
    }
    summary = {
        "raw_image_count": len(image_rows),
        "raw_identity_count": len(identities),
        "metadata_eligible_image_count": sum(row["metadata_eligible"] for row in image_rows),
        "metadata_eligible_identity_count": sum(
            identity["metadata_eligible_image_count"] > 0 for identity in identities
        ),
        "by_source": by_source,
        "provider_split_counts": provider_split_counts,
        "flags": {
            "recorded_development_image_count": len(development_images),
            "recorded_development_identity_count": sum(item["recorded_development"] for item in identities),
            "legacy_history_flagged_identity_count": sum(item["legacy_history_flag"] for item in identities),
            "assigned_in_stopped_preparation_identity_count": sum(
                item["assigned_in_stopped_preparation"] for item in identities
            ),
            "historical_access": "UNKNOWN",
        },
        "conflicts": conflicts,
    }
    return {
        "method_version": "m3.raw_identity.inventory.1",
        "images": image_rows,
        "identities": identities,
        "summary": summary,
    }
