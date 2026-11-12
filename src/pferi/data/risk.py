"""Prepare metadata-bound pair data for development-only risk qualification."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from pferi.data.core import sha256_file
from pferi.data.inventory import _is_unknown
from pferi.data.review_materials import INPUT_CONDITION, _load_context, _parse_json


CATALOG_SCHEMA = "pferi.risk_source_catalog.1"
SELECTION_SCHEMA = "pferi.risk_pair_selection.1"
PLAN_SCHEMA = "pferi.risk_pair_plan.1"
TARGET_STATUS = "PENDING_NATIVE_SCORE_AND_TUNE_THRESHOLD"
GROUP_ROLES = {"FIT", "TUNE"}
NOMINATION_SCHEMA = "pferi.risk_nomination_config.1"
NOMINATION_METHOD = "pferi.source_stratified_crossed_pairs.1"


def _check_active_inputs_outside_history(context: dict) -> None:
    history = (Path(context["repository_root"]) / "local_data/history").resolve()
    for name in ("config_path", "metadata_path", "exposure_path", "image_root", "model_cache"):
        value = context[name]
        if value is None:
            continue
        path = Path(value).resolve()
        if path == history or history in path.parents:
            raise ValueError(
                f"risk preparation may not use {name} inside the preserved local_data/history archive"
            )


def _catalog(context: dict) -> dict:
    images = context["inventory"]["images"]
    parent = {row["image_id"]: row["image_id"] for row in images}

    def find(image_id: str) -> str:
        while parent[image_id] != image_id:
            parent[image_id] = parent[parent[image_id]]
            image_id = parent[image_id]
        return image_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    by_identity, by_acquisition = defaultdict(list), defaultdict(list)
    for row in images:
        image = row["image_id"]
        by_identity[row["individual_id"]].append(image)
        if not _is_unknown(row["encounter_id"]):
            by_acquisition[(row["source"], row["encounter_id"])].append(image)
    for members in (*by_identity.values(), *by_acquisition.values()):
        for image in members[1:]:
            union(members[0], image)

    components = defaultdict(list)
    for row in images:
        components[find(row["image_id"])].append(row)

    recorded_ids = context["recorded_identity_ids"]
    image_groups, groups = {}, []
    for members in components.values():
        image_ids = sorted(row["image_id"] for row in members)
        identity_ids = sorted({row["individual_id"] for row in members})
        group_id = f"rg_{identity_ids[0]}"
        recorded = any(identity in recorded_ids for identity in identity_ids)
        groups.append({
            "group_id": group_id,
            "identity_ids": identity_ids,
            "image_ids": image_ids,
            "eligible_image_ids": sorted(
                row["image_id"] for row in members if row["metadata_eligible"]
            ),
            "recorded_development": recorded,
        })
        image_groups.update({image: (group_id, recorded) for image in image_ids})

    groups.sort(key=lambda row: row["group_id"])
    catalog_images = []
    for row in sorted(images, key=lambda item: item["image_id"]):
        group_id, recorded = image_groups[row["image_id"]]
        catalog_images.append({**row, "group_id": group_id, "recorded_development": recorded})
    return {
        "schema_version": CATALOG_SCHEMA,
        "input_condition": INPUT_CONDITION,
        "input_manifest": context["inputs"],
        "groups": groups,
        "images": catalog_images,
        "image_root": str(context["image_root"]),
        "model_cache": str(context["model_cache"]) if context["model_cache"] is not None else None,
        "counts": {
            "image_count": len(catalog_images),
            "eligible_image_count": sum(row["metadata_eligible"] for row in catalog_images),
            "identity_count": len(context["inventory"]["identities"]),
            "group_count": len(groups),
        },
        "roles_assigned": False,
        "training_run_admitted": False,
        "checkpoint_overlap": "UNKNOWN",
    }


def build_risk_catalog(config_path: Path) -> dict:
    """Return all metadata dependency groups without hashing or decoding images."""
    context = _load_context(Path(config_path), include_closed=False)
    _check_active_inputs_outside_history(context)
    catalog = _catalog(context)
    _check_input_snapshot(context["inputs"])
    return catalog


def _check_input_snapshot(input_manifest: dict) -> None:
    changed = [
        name for name, binding in input_manifest.items()
        if sha256_file(Path(binding["path"])) != binding["sha256"]
    ]
    if changed:
        raise ValueError(f"risk preparation inputs changed during preparation: {sorted(changed)}")


def _validate_selection(selection: dict, catalog: dict, selection_path: Path) -> None:
    expected = {"schema_version", "group_roles", "pairs", "extraction_max_seconds"}
    if set(selection) != expected:
        raise ValueError(f"{selection_path}: selection keys must be exactly {sorted(expected)}")
    if selection["schema_version"] != SELECTION_SCHEMA:
        raise ValueError(f"{selection_path}: selection must use schema {SELECTION_SCHEMA!r}")
    max_seconds = selection["extraction_max_seconds"]
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, int) or not 1 <= max_seconds <= 600:
        raise ValueError("extraction_max_seconds must be a positive integer no greater than 600")

    group_ids = {row["group_id"] for row in catalog["groups"]}
    group_roles = selection["group_roles"]
    if not isinstance(group_roles, dict):
        raise ValueError("group_roles must be an object")
    unknown_groups = set(group_roles) - group_ids
    if unknown_groups:
        raise ValueError(f"group_roles contains unknown groups: {sorted(unknown_groups)}")
    for group_id, role in group_roles.items():
        if not isinstance(role, str) or role not in GROUP_ROLES:
            raise ValueError(f"group {group_id!r} role must be FIT or TUNE")

    if not isinstance(selection["pairs"], list):
        raise ValueError("pairs must be a list")
    if not selection["pairs"]:
        raise ValueError("pairs must contain at least one selected pair")
    image_by_id = {row["image_id"]: row for row in catalog["images"]}
    seen_pair_ids, seen_pairs = set(), set()
    for index, pair in enumerate(selection["pairs"], 1):
        expected_pair = {"pair_id", "image_a", "image_b", "weight"}
        if not isinstance(pair, dict) or set(pair) != expected_pair:
            raise ValueError(f"pairs[{index - 1}] keys must be exactly {sorted(expected_pair)}")
        pair_id = pair["pair_id"]
        if not isinstance(pair_id, str) or _is_unknown(pair_id):
            raise ValueError(f"pairs[{index - 1}].pair_id must be a known nonblank ID")
        if pair_id in seen_pair_ids:
            raise ValueError(f"duplicate pair_id {pair_id!r}")
        seen_pair_ids.add(pair_id)

        endpoints = (pair["image_a"], pair["image_b"])
        if any(not isinstance(image, str) or image not in image_by_id for image in endpoints):
            raise ValueError(f"pair {pair_id!r} references an unknown image")
        if endpoints[0] == endpoints[1]:
            raise ValueError(f"pair {pair_id!r} must use two distinct images")
        key = frozenset(endpoints)
        if key in seen_pairs:
            raise ValueError(f"duplicate unordered image pair {sorted(key)}")
        seen_pairs.add(key)

        weight = pair["weight"]
        try:
            valid_weight = (
                not isinstance(weight, bool)
                and isinstance(weight, (int, float))
                and math.isfinite(float(weight))
                and weight > 0
            )
        except OverflowError:
            valid_weight = False
        if not valid_weight:
            raise ValueError(f"pair {pair_id!r} weight must be positive and finite")

        images = [image_by_id[image] for image in endpoints]
        for image in images:
            if _is_unknown(image["encounter_id"]):
                raise ValueError(f"pair {pair_id!r} selects an image with unknown acquisition")
            if not image["metadata_eligible"]:
                raise ValueError(f"pair {pair_id!r} selects a metadata-ineligible image")
        roles = [group_roles.get(image["group_id"]) for image in images]
        if None in roles:
            raise ValueError(f"pair {pair_id!r} endpoints require explicitly assigned group roles")
        if roles[0] != roles[1]:
            raise ValueError(f"pair {pair_id!r} endpoints must have the same assigned role")


def prepare_risk_plan(config_path: Path, selection_path: Path) -> dict:
    """Bind an explicit FIT/TUNE pair selection to source bytes and annotations."""
    context = _load_context(Path(config_path), include_closed=False)
    _check_active_inputs_outside_history(context)
    catalog = _catalog(context)
    selection_path = Path(selection_path).resolve()
    selection_bytes = selection_path.read_bytes()
    selection = _parse_json(selection_bytes, selection_path)
    _validate_selection(selection, catalog, selection_path)

    input_manifest = {
        **context["inputs"],
        "selection": {
            "path": str(selection_path),
            "sha256": hashlib.sha256(selection_bytes).hexdigest(),
        },
    }
    image_by_id = {row["image_id"]: row for row in catalog["images"]}
    provider_by_id = context["provider_rows"]
    pair_rows, selected_ids = [], set()
    for pair in selection["pairs"]:
        image_a, image_b = pair["image_a"], pair["image_b"]
        selected_ids.update((image_a, image_b))
        role = selection["group_roles"][image_by_id[image_a]["group_id"]]
        pair_rows.append({
            "pair_id": pair["pair_id"],
            "image_a": image_a,
            "image_b": image_b,
            "weight": pair["weight"],
            "role": role,
            "identity_reference": int(
                image_by_id[image_a]["individual_id"] == image_by_id[image_b]["individual_id"]
            ),
            "score": None,
            "proposal": None,
            "error_target": None,
            "target_status": TARGET_STATUS,
        })

    selected_images, roles_by_hash = {}, defaultdict(set)
    for image_id in sorted(selected_ids):
        row = image_by_id[image_id]
        mask_text = provider_by_id[image_id]["mask"]
        image_path = Path(catalog["image_root"]) / row["source_path"]
        role = selection["group_roles"][row["group_id"]]
        source_image_sha256 = sha256_file(image_path)
        roles_by_hash[source_image_sha256].add(role)
        selected_images[image_id] = {
            "image_id": image_id,
            "source_path": row["source_path"],
            "individual_id": row["individual_id"],
            "source": row["source"],
            "encounter_id": row["encounter_id"],
            "group_id": row["group_id"],
            "role": role,
            "source_image_sha256": source_image_sha256,
            "metadata_eligible": True,
            "mask_sha256": hashlib.sha256(mask_text.encode("utf-8")).hexdigest(),
            "mask_text": mask_text,
        }

    if any(len(roles) > 1 for roles in roles_by_hash.values()):
        raise ValueError("identical selected source image bytes may not span FIT and TUNE roles")
    _check_input_snapshot(input_manifest)
    return {
        "schema_version": PLAN_SCHEMA,
        "input_condition": INPUT_CONDITION,
        "input_manifest": input_manifest,
        "image_root": catalog["image_root"],
        "model_cache": catalog["model_cache"],
        "images": selected_images,
        "pairs": pair_rows,
        "group_roles": selection["group_roles"],
        "extraction_max_seconds": selection["extraction_max_seconds"],
        "training_run_admitted": False,
        "source_scope": "EXPLICIT_DEVELOPMENT_SELECTION_NOT_INDEPENDENCE_CERTIFIED",
    }


def nominate_risk_selection(catalog: dict, design: dict) -> tuple[dict, dict]:
    """Nominate a bounded metadata-only crossed-pair development population."""
    expected = {
        "schema_version", "method_version", "resources_config", "source_catalog", "seed",
        "sources", "fit_groups_per_source", "tune_groups_per_source", "extraction_max_seconds",
    }
    if not isinstance(design, dict) or set(design) != expected:
        raise ValueError("risk nomination design has unsupported keys")
    if design["schema_version"] != NOMINATION_SCHEMA or design["method_version"] != NOMINATION_METHOD:
        raise ValueError("risk nomination schema or method is unsupported")
    if catalog.get("schema_version") != CATALOG_SCHEMA or catalog.get("roles_assigned") is not False:
        raise ValueError("risk nomination requires an unassigned source catalog")
    if isinstance(design["seed"], bool) or not isinstance(design["seed"], int):
        raise ValueError("risk nomination seed must be an integer")
    sources = design["sources"]
    known_sources = {row["source"] for row in catalog["images"]}
    if (not isinstance(sources, list) or not sources
            or any(not isinstance(source, str) or source not in known_sources for source in sources)
            or len(sources) != len(set(sources))):
        raise ValueError("risk nomination sources must be distinct known sources")
    quotas = {"FIT": design["fit_groups_per_source"], "TUNE": design["tune_groups_per_source"]}
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in quotas.values()):
        raise ValueError("each nomination role needs at least two components per source")

    def rank(domain, *parts):
        # Seeded ranking fixes selection before pixels or scores are observed.
        value = json.dumps([design["seed"], domain, *parts], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    encounters = defaultdict(lambda: defaultdict(list))
    for image in catalog["images"]:
        if image["metadata_eligible"] and image["source"] in sources:
            key = image["group_id"], image["individual_id"], image["source"]
            encounters[key][image["encounter_id"]].append(image["image_id"])
    by_component = defaultdict(list)
    for (group, individual, source), values in encounters.items():
        if len(values) >= 2:
            by_component[group].append((individual, source))
    representatives = defaultdict(list)
    for group, values in by_component.items():
        individual, source = min(values, key=lambda value: (rank("representative", group, *value), value))
        representatives[source].append((group, individual, source))

    group_roles, members, pairs = {}, [], []
    for source in sorted(sources):
        ordered = sorted(representatives[source], key=lambda value: (rank("role-order", *value), value))
        required = sum(quotas.values())
        if len(ordered) < required:
            raise ValueError(f"source {source!r} has {len(ordered)} representative components; needs {required}")
        start = 0
        for role, count in quotas.items():
            stratum = []
            for group, individual, _ in ordered[start:start + count]:
                values = encounters[(group, individual, source)]
                chosen_encounters = sorted(
                    values, key=lambda encounter: (rank("encounter", group, individual, source, encounter), encounter),
                )[:2]
                chosen_images = [min(values[encounter], key=lambda image: (
                    rank("image", group, individual, source, encounter, image), image,
                )) for encounter in chosen_encounters]
                member = {
                    "group_id": group, "individual_id": individual, "source": source, "role": role,
                    "image_a": chosen_images[0], "image_b": chosen_images[1],
                    "encounter_a": chosen_encounters[0], "encounter_b": chosen_encounters[1],
                }
                stratum.append(member)
                members.append(member)
                group_roles[group] = role
            start += count
            for i, left in enumerate(stratum):
                for j, right in enumerate(stratum):
                    pairs.append({
                        "pair_id": f"{role.lower()}_{source}_{i:04d}_{j:04d}",
                        "image_a": left["image_a"], "image_b": right["image_b"],
                        "weight": count - 1 if i == j else 1,
                    })

    selection = {
        "schema_version": SELECTION_SCHEMA, "group_roles": group_roles,
        "pairs": pairs, "extraction_max_seconds": design["extraction_max_seconds"],
    }
    _validate_selection(selection, catalog, Path("generated risk selection"))
    images = {row["image_id"]: row for row in catalog["images"]}
    groups = {row["group_id"]: row for row in catalog["groups"]}
    role_counts = {}
    for role in quotas:
        rows = [pair for pair in pairs if group_roles[images[pair["image_a"]]["group_id"]] == role]
        same = [pair for pair in rows if images[pair["image_a"]]["individual_id"]
                == images[pair["image_b"]]["individual_id"]]
        role_members = [member for member in members if member["role"] == role]
        same_weight = sum(pair["weight"] for pair in same)
        total_weight = sum(pair["weight"] for pair in rows)
        role_counts[role] = {
            "group_count": len(role_members), "represented_identity_count": len(role_members),
            "assigned_identity_count": sum(len(groups[m["group_id"]]["identity_ids"]) for m in role_members),
            "image_count": 2 * len(role_members), "pair_count": len(rows),
            "same_reference_pair_count": len(same), "different_reference_pair_count": len(rows) - len(same),
            "same_reference_weight": same_weight, "different_reference_weight": total_weight - same_weight,
        }
    nomination = {
        "schema_version": "pferi.risk_nomination.1", "method_version": NOMINATION_METHOD,
        "scope": "BOUNDED_DEVELOPMENT_SCORE_SUPPORT_ONLY", "design": design,
        "representatives": members, "counts_by_role": role_counts,
        "counts": {"group_count": len(members), "represented_identity_count": len(members),
                   "image_count": 2 * len(members), "pair_count": len(pairs)},
        "resolved_source_candidate_group_counts": {source: len(representatives[source]) for source in sorted(sources)},
        "unselected_group_count": len(groups) - len(members),
        "training_run_admitted": False, "real_scores": "NOT_EXTRACTED",
        "independent_test_certified": False,
    }
    return selection, nomination
