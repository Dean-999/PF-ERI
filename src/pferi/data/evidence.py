"""Read-only validation for private learning and evidence annotations."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pferi.data.inventory import _is_unknown


SCHEMA_VERSION = "pferi.learning.1"
RUBRIC_VERSION = "pferi.lateral_coat.1"
INPUT_CONDITION = "DATASET_MASK_BBOX_NATIVE_RGB"
ROLES = ("DEVELOPMENT", "VALIDATION", "EVALUATION")
PURPOSE_ROLES = {
    "QUALIFICATION": "DEVELOPMENT",
    "DIAGNOSTIC": "DEVELOPMENT",
    "TRAINING": "DEVELOPMENT",
    "VALIDATION": "VALIDATION",
    "EVALUATION": "EVALUATION",
}
COMPONENT_STATES = ("YES", "NO", "UNKNOWN")
COMPONENT_FIELDS = (
    "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
)
SOURCE_COMPONENT_PROTOCOL = "pferi.source_component_development.1"

# Original Phase 4 image-factor classes, separate from region-bound E component states.
IMAGE_FACTOR_CLASSES = {
    "pattern_visibility": ("high", "medium", "low", "none", "unknown"),
    "side_visibility": ("left", "right", "both", "frontal", "rear", "unknown"),
    "side_evidence_quality": ("high", "medium", "low", "none", "unknown"),
    "body_fraction_visible": ("0_25", "26_50", "51_75", "76_100", "unknown"),
    "blur_level": ("none", "mild", "moderate", "severe", "unknown"),
    "occlusion_level": ("none", "mild", "moderate", "severe", "unknown"),
}
REFERENCE_STATES = (
    "TECHNICAL_FAILURE", "USABLE", "UNUSABLE", "UNKNOWN", "UNRESOLVED",
    "MISSING", "INCOMPLETE", "UNADJUDICATED",
)


def _object(value, fields: set[str], where: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    missing, extra = fields - value.keys(), value.keys() - fields
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing fields {sorted(missing)}")
        if extra:
            details.append(f"unsupported fields {sorted(extra)}")
        raise ValueError(f"{where}: {'; '.join(details)}")
    return value


def _list(value, where: str, *, nonempty: bool = False) -> list:
    if not isinstance(value, list) or (nonempty and not value):
        qualifier = "a nonempty list" if nonempty else "a list"
        raise ValueError(f"{where} must be {qualifier}")
    return value


def _identifier(value, where: str) -> str:
    if not isinstance(value, str) or _is_unknown(value):
        raise ValueError(f"{where} must be a known, nonblank ID")
    return value


def _reason(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be nonblank text")
    return value


def _enum(value, choices: tuple[str, ...], where: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{where} must be one of {choices}; got {value!r}")
    return value


def _finite_number(value, where: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{where} must be a finite number")
    return value


def _region(value, where: str) -> None:
    coords = _list(value, where)
    if len(coords) != 4:
        raise ValueError(f"{where} must contain four normalized coordinates")
    x0, y0, x1, y1 = (_finite_number(coord, f"{where}[{i}]") for i, coord in enumerate(coords))
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"{where} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")


def _components(value, where: str) -> None:
    components = _object(value, {"a", "b", "same_side", "common_extent"}, where)
    visibility = {}
    for side in ("a", "b"):
        image = _object(components[side], {"visibility", "detail", "region"}, f"{where}.{side}")
        visible = _enum(image["visibility"], COMPONENT_STATES, f"{where}.{side}.visibility")
        detail = _enum(image["detail"], COMPONENT_STATES, f"{where}.{side}.detail")
        visibility[side] = visible
        if visible == "YES":
            _region(image["region"], f"{where}.{side}.region")
        elif image["region"] is not None:
            raise ValueError(f"{where}.{side}.region must be null unless visibility is YES")
        if visible != "YES" and detail != "UNKNOWN":
            raise ValueError(f"{where}.{side}.detail must be UNKNOWN unless visibility is YES")

    same_side = _enum(components["same_side"], COMPONENT_STATES, f"{where}.same_side")
    common_extent = _enum(
        components["common_extent"], COMPONENT_STATES, f"{where}.common_extent"
    )
    if common_extent == "YES" and (visibility["a"] != "YES" or visibility["b"] != "YES" or same_side != "YES"):
        raise ValueError(f"{where}.common_extent cannot be YES without both visible regions and same-side YES")
    if same_side == "NO" and common_extent != "NO":
        raise ValueError(f"{where}.common_extent must be NO for explicitly opposite sides")


def derive_channel_state(components: dict) -> str:
    """Derive evidence usability from already validated categorical components."""
    states = (
        components["a"]["visibility"], components["a"]["detail"],
        components["b"]["visibility"], components["b"]["detail"],
        components["same_side"], components["common_extent"],
    )
    if "NO" in states:
        return "UNUSABLE"
    return "USABLE" if all(state == "YES" for state in states) else "UNKNOWN"


def evidence_target(case: dict) -> dict | None:
    """Return categorical targets only for an adjudicated resolved case."""
    if case["technical_failure"] is not None or case["resolution"] is None:
        return None
    resolution = case["resolution"]
    if resolution["status"] != "RESOLVED":
        return None
    components = resolution["components"]
    return {
        "visibility_a": components["a"]["visibility"],
        "detail_a": components["a"]["detail"],
        "visibility_b": components["b"]["visibility"],
        "detail_b": components["b"]["detail"],
        "same_side": components["same_side"],
        "common_extent": components["common_extent"],
    }


def source_component_target(observation: dict) -> dict:
    """Admit a freshly bound source judgment for component development, not as truth."""
    if observation["purpose"] != "QUALIFICATION":
        raise ValueError("source component development requires original qualification observations")
    targets, exclusions = {}, {}
    for field in COMPONENT_FIELDS:
        component = observation["components"][field]
        targets[field] = component["state"] if component["source_applicable"] else None
        exclusions[field] = None if component["source_applicable"] else (
            component["observation_status"] if component["observation_status"] != "OBSERVED"
            else component["condition"]
        )
    return {
        "protocol": SOURCE_COMPONENT_PROTOCOL,
        "reference_type": "SOURCE_SINGLE_ASSESSOR",
        "independent_reference": False,
        "source": {key: observation[key] for key in (
            "cohort", "case_id", "source_case_id", "assessor_id", "source_export",
            "purpose", "resolution_status", "prior_exposure",
        )},
        "targets": targets, "exclusions": exclusions,
        "regions": {side: observation["regions"][side]["normalized_region"]
                    if observation["regions"][side] else None for side in ("a", "b")},
    }


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON numeric constant {value!r}")


def load_learning_bundle(path: str | Path, inventory: dict) -> dict:
    """Read and validate a learning bundle against the trusted image inventory."""
    try:
        with Path(path).open(encoding="utf-8") as handle:
            bundle = json.load(
                handle, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant
            )
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid learning bundle JSON at line {error.lineno}, column {error.colno}: {error.msg}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: learning bundle is not valid UTF-8 at byte {error.start}") from error
    except ValueError as error:
        raise ValueError(f"{path}: invalid learning bundle JSON: {error}") from error

    return validate_learning_bundle(bundle, inventory)


def validate_learning_bundle(bundle: dict, inventory: dict) -> dict:
    """Validate in-memory records using the same boundary as file imports."""
    bundle = _object(
        bundle, {"schema_version", "rubric_version", "input_condition", "roles", "cases"},
        "learning bundle",
    )
    if bundle["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"learning bundle.schema_version must be {SCHEMA_VERSION!r}")
    if bundle["rubric_version"] != RUBRIC_VERSION:
        raise ValueError(f"learning bundle.rubric_version must be {RUBRIC_VERSION!r}")
    if bundle["input_condition"] != INPUT_CONDITION:
        raise ValueError(f"learning bundle.input_condition must be {INPUT_CONDITION!r}")

    identity_ids = {record["individual_id"] for record in inventory["identities"]}
    image_by_id = {record["image_id"]: record for record in inventory["images"]}
    role_by_identity = {}
    for index, raw_role in enumerate(_list(bundle["roles"], "learning bundle.roles", nonempty=True)):
        where = f"learning bundle.roles[{index}]"
        role = _object(raw_role, {"individual_id", "role"}, where)
        individual_id = _identifier(role["individual_id"], f"{where}.individual_id")
        assigned_role = _enum(role["role"], ROLES, f"{where}.role")
        if individual_id not in identity_ids:
            raise ValueError(f"{where}.individual_id {individual_id!r} is absent from the provider inventory")
        if individual_id in role_by_identity:
            raise ValueError(f"{where}.individual_id {individual_id!r} has a duplicate role assignment")
        role_by_identity[individual_id] = assigned_role

    case_ids, image_pairs, judgment_ids = set(), set(), set()
    qualification_images, diagnostic_images = set(), set()
    for index, raw_case in enumerate(_list(bundle["cases"], "learning bundle.cases", nonempty=True)):
        where = f"learning bundle.cases[{index}]"
        case = _object(
            raw_case,
            {"case_id", "purpose", "images", "identity_reference", "judgments", "resolution", "technical_failure"},
            where,
        )
        case_id = _identifier(case["case_id"], f"{where}.case_id")
        if case_id in case_ids:
            raise ValueError(f"{where}.case_id {case_id!r} is duplicated")
        case_ids.add(case_id)

        purpose = _enum(case["purpose"], tuple(PURPOSE_ROLES), f"{where}.purpose")
        required_role = PURPOSE_ROLES[purpose]
        images = _object(case["images"], {"a", "b"}, f"{where}.images")
        endpoints = []
        for side in ("a", "b"):
            image_where = f"{where}.images.{side}"
            image = _object(images[side], {"image_id", "source_path"}, image_where)
            image_id = _identifier(image["image_id"], f"{image_where}.image_id")
            source_path = _identifier(image["source_path"], f"{image_where}.source_path")
            provider_image = image_by_id.get(image_id)
            if provider_image is None:
                raise ValueError(f"{image_where}.image_id {image_id!r} is absent from the provider inventory")
            if source_path != provider_image["source_path"]:
                raise ValueError(f"{image_where}.source_path does not match image {image_id!r} in the provider inventory")
            individual_id = provider_image["individual_id"]
            assigned_role = role_by_identity.get(individual_id)
            if assigned_role is None:
                raise ValueError(f"{image_where}.image_id {image_id!r} belongs to an identity without an assigned role")
            if assigned_role != required_role:
                raise ValueError(f"{image_where}.image_id {image_id!r} is assigned to {assigned_role}, not {required_role}")
            endpoints.append(provider_image)

        if endpoints[0]["image_id"] == endpoints[1]["image_id"]:
            raise ValueError(f"{where}.images endpoints must be distinct")
        if endpoints[0]["source"] != endpoints[1]["source"]:
            raise ValueError(f"{where}.images endpoints must have the same source")
        pair = frozenset((endpoints[0]["image_id"], endpoints[1]["image_id"]))
        if pair in image_pairs:
            raise ValueError(f"{where}.images unordered pair is duplicated")
        image_pairs.add(pair)

        identity_reference = _object(
            case["identity_reference"], {"status", "label", "reason"}, f"{where}.identity_reference"
        )
        identity_status = _enum(
            identity_reference["status"], ("PROVIDER_LABEL", "DISPUTED", "MISSING"),
            f"{where}.identity_reference.status",
        )
        label = identity_reference["label"]
        reason = identity_reference["reason"]
        if identity_status == "PROVIDER_LABEL":
            label = _enum(label, ("SAME", "DIFFERENT"), f"{where}.identity_reference.label")
            same_identity = endpoints[0]["individual_id"] == endpoints[1]["individual_id"]
            if (label == "SAME") != same_identity:
                raise ValueError(f"{where}.identity_reference.label conflicts with official provider IDs")
            _reason(reason, f"{where}.identity_reference.reason")
        else:
            if label is not None:
                raise ValueError(f"{where}.identity_reference.label must be null for {identity_status}")
            _reason(reason, f"{where}.identity_reference.reason")

        if purpose == "QUALIFICATION":
            qualification_images.update(image["image_id"] for image in endpoints)
        elif purpose == "DIAGNOSTIC":
            diagnostic_images.update(image["image_id"] for image in endpoints)

        judgments = _list(case["judgments"], f"{where}.judgments")
        case_judgments = {}
        assessors = set()
        for judgment_index, raw_judgment in enumerate(judgments):
            judgment_where = f"{where}.judgments[{judgment_index}]"
            judgment = _object(
                raw_judgment,
                {"judgment_id", "assessor_id", "prior_exposure", "elapsed_seconds", "status", "components", "reason"},
                judgment_where,
            )
            judgment_id = _identifier(judgment["judgment_id"], f"{judgment_where}.judgment_id")
            assessor_id = _identifier(judgment["assessor_id"], f"{judgment_where}.assessor_id")
            if judgment_id in judgment_ids:
                raise ValueError(f"{judgment_where}.judgment_id {judgment_id!r} is duplicated globally")
            judgment_ids.add(judgment_id)
            if assessor_id in assessors:
                raise ValueError(f"{judgment_where}.assessor_id {assessor_id!r} is duplicated within this case")
            assessors.add(assessor_id)
            _enum(judgment["prior_exposure"], COMPONENT_STATES, f"{judgment_where}.prior_exposure")
            elapsed = _finite_number(judgment["elapsed_seconds"], f"{judgment_where}.elapsed_seconds")
            if elapsed < 0:
                raise ValueError(f"{judgment_where}.elapsed_seconds must be nonnegative")
            status = _enum(judgment["status"], ("COMPLETE", "INCOMPLETE"), f"{judgment_where}.status")
            _reason(judgment["reason"], f"{judgment_where}.reason")
            if status == "COMPLETE":
                _components(judgment["components"], f"{judgment_where}.components")
            elif judgment["components"] is not None:
                raise ValueError(f"{judgment_where}.components must be null for an INCOMPLETE judgment")
            case_judgments[judgment_id] = judgment
        if len(assessors) > 2:
            raise ValueError(f"{where}.judgments contains more than two distinct assessors")

        failure = case["technical_failure"]
        if failure is not None:
            failure = _object(failure, {"stage", "reason"}, f"{where}.technical_failure")
            _reason(failure["stage"], f"{where}.technical_failure.stage")
            _reason(failure["reason"], f"{where}.technical_failure.reason")
            if judgments or case["resolution"] is not None:
                raise ValueError(f"{where}.technical_failure cannot coexist with judgments or resolution")

        resolution = case["resolution"]
        if resolution is not None:
            resolution = _object(
                resolution, {"status", "judgment_ids", "components", "reason"}, f"{where}.resolution"
            )
            resolution_status = _enum(
                resolution["status"], ("RESOLVED", "UNRESOLVED"), f"{where}.resolution.status"
            )
            supported_ids = _list(resolution["judgment_ids"], f"{where}.resolution.judgment_ids")
            if len(supported_ids) != 2:
                raise ValueError(f"{where}.resolution.judgment_ids must name exactly two judgments")
            supported = []
            for support_index, raw_id in enumerate(supported_ids):
                judgment_id = _identifier(raw_id, f"{where}.resolution.judgment_ids[{support_index}]")
                if judgment_id not in case_judgments:
                    raise ValueError(f"{where}.resolution references judgment {judgment_id!r} outside this case")
                supported.append(case_judgments[judgment_id])
            if supported[0]["judgment_id"] == supported[1]["judgment_id"]:
                raise ValueError(f"{where}.resolution must reference two distinct judgments")
            if any(judgment["status"] != "COMPLETE" for judgment in supported):
                raise ValueError(f"{where}.resolution references an unfinished judgment")
            if supported[0]["assessor_id"] == supported[1]["assessor_id"]:
                raise ValueError(f"{where}.resolution judgments must have distinct assessors")
            _reason(resolution["reason"], f"{where}.resolution.reason")
            if resolution_status == "RESOLVED":
                _components(resolution["components"], f"{where}.resolution.components")
            elif resolution["components"] is not None:
                raise ValueError(f"{where}.resolution.components must be null for UNRESOLVED")

    overlap = qualification_images & diagnostic_images
    if overlap:
        raise ValueError(f"qualification and diagnostic cases reuse images: {sorted(overlap)}")
    return bundle


def summarize_learning_bundle(bundle: dict, inventory: dict) -> dict:
    """Count validated case states, raw component observations, roles, and encounter crossings."""
    cases_by_role = dict.fromkeys(ROLES, 0)
    identities_by_role = dict.fromkeys(ROLES, 0)
    states = dict.fromkeys(REFERENCE_STATES, 0)
    component_fields = (
        "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent"
    )
    raw_components = {
        "metadata": {
            "interpretation": (
                "Raw counts preserve source judgments and do not themselves assign training roles "
                "or establish independent reference validity."
            )
        },
        "complete_judgment_count": 0,
        "incomplete_judgment_count": 0,
        "purpose_counts": {
            purpose: {"complete_judgment_count": 0, "incomplete_judgment_count": 0}
            for purpose in PURPOSE_ROLES
        },
        "full_state_counts": {
            field: dict.fromkeys(COMPONENT_STATES, 0) for field in component_fields
        },
        "conditional_detail_counts": {
            side: dict.fromkeys(COMPONENT_STATES, 0) for side in ("a", "b")
        },
        "conditional_common_extent_counts": dict.fromkeys(COMPONENT_STATES, 0),
        "located_region_observation_count": 0,
        "distinct_image_ids_with_located_regions": 0,
        "structural_common_extent_no_count": 0,
        "review_flag_counts": {"SIDE_WITHOUT_TWO_LOCATED_REGIONS": 0},
    }
    located_image_ids = set()
    for role in bundle["roles"]:
        identities_by_role[role["role"]] += 1
    for case in bundle["cases"]:
        cases_by_role[PURPOSE_ROLES[case["purpose"]]] += 1
        if case["technical_failure"] is not None:
            state = "TECHNICAL_FAILURE"
        elif case["resolution"] is not None and case["resolution"]["status"] == "RESOLVED":
            state = derive_channel_state(case["resolution"]["components"])
        elif case["resolution"] is not None:
            state = "UNRESOLVED"
        elif not case["judgments"]:
            state = "MISSING"
        elif any(judgment["status"] == "INCOMPLETE" for judgment in case["judgments"]):
            state = "INCOMPLETE"
        else:
            state = "UNADJUDICATED"
        states[state] += 1

        if case["technical_failure"] is not None:
            continue
        purpose_counts = raw_components["purpose_counts"][case["purpose"]]
        for judgment in case["judgments"]:
            if judgment["status"] == "INCOMPLETE":
                raw_components["incomplete_judgment_count"] += 1
                purpose_counts["incomplete_judgment_count"] += 1
                continue

            raw_components["complete_judgment_count"] += 1
            purpose_counts["complete_judgment_count"] += 1
            components = judgment["components"]
            field_states = {
                "visibility_a": components["a"]["visibility"],
                "detail_a": components["a"]["detail"],
                "visibility_b": components["b"]["visibility"],
                "detail_b": components["b"]["detail"],
                "same_side": components["same_side"],
                "common_extent": components["common_extent"],
            }
            for field, field_state in field_states.items():
                raw_components["full_state_counts"][field][field_state] += 1

            located = {}
            for side in ("a", "b"):
                image = components[side]
                located[side] = image["region"] is not None
                if located[side]:
                    raw_components["located_region_observation_count"] += 1
                    located_image_ids.add(case["images"][side]["image_id"])
                if image["visibility"] == "YES" and located[side]:
                    raw_components["conditional_detail_counts"][side][image["detail"]] += 1

            same_side = components["same_side"]
            common_extent = components["common_extent"]
            both_located = located["a"] and located["b"]
            both_visible = components["a"]["visibility"] == components["b"]["visibility"] == "YES"
            if both_located and both_visible and same_side == "YES":
                raw_components["conditional_common_extent_counts"][common_extent] += 1
            if same_side == "NO" and common_extent == "NO":
                raw_components["structural_common_extent_no_count"] += 1
            if same_side in ("YES", "NO") and not both_located:
                raw_components["review_flag_counts"]["SIDE_WITHOUT_TWO_LOCATED_REGIONS"] += 1

    raw_components["distinct_image_ids_with_located_regions"] = len(located_image_ids)

    roles_by_identity = {record["individual_id"]: record["role"] for record in bundle["roles"]}
    encounter_roles = {}
    unknown_encounter_image_count = 0
    for image in inventory["images"]:
        role = roles_by_identity.get(image["individual_id"])
        if role is None:
            continue
        encounter = image["encounter_id"]
        if _is_unknown(encounter):
            unknown_encounter_image_count += 1
        else:
            encounter_roles.setdefault((image["source"], encounter), set()).add(role)

    return {
        "case_count": len(bundle["cases"]),
        "cases_by_role": cases_by_role,
        "identities_by_role": identities_by_role,
        "evidence_reference_states": states,
        "raw_component_observations": raw_components,
        "cross_role_encounter_group_count": sum(len(roles) > 1 for roles in encounter_roles.values()),
        "unknown_encounter_image_count": unknown_encounter_image_count,
    }
