"""Print the candidate cross-task roles for the fixed, saved fusion audit inputs."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "catalog": "outputs/m2/risk_preparation/catalog/catalog.json",
    "score_plan": "outputs/m2/risk_preparation/scores/plan.json",
    "targets": "outputs/m2/risk_preparation/targets/targets.json",
    "evidence": "outputs/m2/evidence_partial/plan.json",
    "relation_plan": "outputs/m2/relation_screen/plan/plan.json",
}
CONFIG = {
    "vertices": "SAVED_CATALOG_GROUPS",
    "additional_links": ["SAVED_EVIDENCE_GROUP", "BOUND_SOURCE_SHA256"],
    "protected_roles": ["CHECK", "TUNE"],
    "protected_conflict": "EXCLUDED",
    "retain_only_existing_role": True,
    "extent_active": False,
}
HEADS = {
    "visibility": ("visibility_a", "visibility_b"),
    "detail": ("detail_a", "detail_b"),
    "same_side": ("same_side",),
}
STATES = ("YES", "NO", "UNKNOWN")


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_report():
    ledger = json.loads((ROOT / "sources/pferi_strategy_research.json").read_bytes())
    strategy = ledger["ready_annotated_reference_lookup"]["reference_creation_method_evidence"]
    expected = strategy["post_closeout_strategy"]["next_consumer_decision"]["fusion_strategy"][
        "data_role_audit"]["input_sha256"]
    if set(expected) != set(INPUTS.values()):
        raise ValueError("Role audit requires the five previously bound input paths")
    inputs = {}
    for name, path in INPUTS.items():
        payload = (ROOT / path).read_bytes()
        if sha256(payload).hexdigest() != expected[path]:
            raise ValueError(f"Saved input hash mismatch: {path}")
        if name != "relation_plan":
            inputs[name] = json.loads(payload)

    catalog = {row["image_id"]: row for row in inputs["catalog"]["images"]}
    groups = {row["group_id"]: row for row in inputs["catalog"]["groups"]}
    parent = dict(zip(groups, groups))
    claims, evidence_groups = defaultdict(set), defaultdict(set)
    digests, by_digest = {}, {}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    def join(left, right):
        left, right = sorted((find(left), find(right)))
        parent[right] = left

    def bind(image, role):
        identifier = image["image_id"]
        row = catalog[identifier]
        fields = ("source", "source_path", "individual_id", "encounter_id")
        if any(image[field] != row[field] for field in fields):
            raise ValueError(f"Endpoint binding differs from catalog: {identifier}")
        group = row["group_id"]
        claims[group].add(role)
        digest = image["source_image_sha256"]
        if digest:
            if digests.setdefault(identifier, digest) != digest:
                raise ValueError(f"Conflicting source SHA-256 for {identifier}")
            join(group, by_digest.setdefault(digest, group))
        return group

    scores = inputs["score_plan"]
    if inputs["targets"]["source_plan_sha256"] != expected[INPUTS["score_plan"]]:
        raise ValueError("Risk targets must bind the saved score plan")
    risk_images = {}
    for identifier, image in scores["images"].items():
        role = image["role"]
        if (identifier != image["image_id"] or role not in {"FIT", "TUNE"}
                or image["group_id"] != catalog[identifier]["group_id"]
                or scores["group_roles"][image["group_id"]] != role):
            raise ValueError(f"Inconsistent saved risk role: {identifier}")
        risk_images[identifier] = bind(image, role)

    evidence = inputs["evidence"]["observations"]
    selected_images = set(risk_images)
    for row in evidence:
        if row["role"] not in {"FIT", "CHECK"}:
            raise ValueError(f"Unexpected evidence role: {row['role']}")
        for image in row["source_sample"]["input_bindings"].values():
            evidence_groups[row["group_id"]].add(bind(image, row["role"]))
            selected_images.add(image["image_id"])
    for members in evidence_groups.values():
        first, *rest = sorted(members)
        for other in rest:
            join(first, other)

    components = {}
    for group in sorted(groups):
        entry = components.setdefault(find(group), {
            "catalog_groups": [], "evidence_groups": [], "selected_images": [],
            "claims": set(), "catalog_image_count": 0, "unknown_selected_encounters": 0,
        })
        entry["catalog_groups"].append(group)
        entry["catalog_image_count"] += len(groups[group]["image_ids"])
        entry["claims"].update(claims[group])
    for group, members in sorted(evidence_groups.items()):
        components[find(min(members))]["evidence_groups"].append(group)
    for identifier in sorted(selected_images):
        row = catalog[identifier]
        entry = components[find(row["group_id"])]
        entry["selected_images"].append(identifier)
        encounter = row["encounter_id"]
        entry["unknown_selected_encounters"] += encounter is None or encounter.strip().upper() in {"", "UNKNOWN"}
    for entry in components.values():
        roles = entry["claims"]
        entry["candidate_role"] = "EXCLUDED" if {"CHECK", "TUNE"} <= roles else next(
            (role for role in ("CHECK", "TUNE", "FIT") if role in roles), "UNCLAIMED",
        )
        entry["claims"] = sorted(roles)

    evidence_rows, risk_rows = [], []
    support = {role: {head: {state: set() for state in STATES} for head in HEADS}
               for role in ("FIT", "CHECK")}
    independent = defaultdict(set)
    for row in evidence:
        component = find(min(evidence_groups[row["group_id"]]))
        role = row["role"]
        candidate = components[component]["candidate_role"]
        sample = row["source_sample"]
        retained = role == candidate
        evidence_rows.append({
            "key": row["key"], "component": component, "role": role,
            "candidate_role": candidate, "retained": retained, "targets": sample["targets"],
            "independent_reference": sample["independent_reference"],
        })
        if retained:
            if sample["independent_reference"]:
                independent[role].add(component)
            for head, fields in HEADS.items():
                for field in fields:
                    state = sample["targets"][field]
                    if state is not None:
                        support[role][head][state].add(component)
    for pair in inputs["targets"]["pairs"]:
        endpoints = [pair["image_a"], pair["image_b"]]
        role = pair["role"]
        if any(scores["images"][image]["role"] != role for image in endpoints):
            raise ValueError(f"Inconsistent saved pair role: {pair['pair_id']}")
        keys = [find(risk_images[image]) for image in endpoints]
        candidate = [components[key]["candidate_role"] for key in keys]
        risk_rows.append({
            "pair_id": pair["pair_id"], "components": keys, "role": role,
            "candidate_roles": candidate, "retained": all(value == role for value in candidate),
            "identity_reference": pair["identity_reference"], "historical_error_target": pair["error_target"],
        })

    return {
        "schema_version": "pferi.fusion_role_feasibility.1",
        "pipeline_version": "pferi.fusion_role_feasibility.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": expected, "input_manifest_sha256": fingerprint(expected),
        "config": CONFIG, "config_sha256": fingerprint(CONFIG),
        "components": components, "evidence_rows": evidence_rows, "risk_rows": risk_rows,
        "component_roles": Counter(entry["candidate_role"] for entry in components.values()),
        "retained_evidence_rows": Counter(row["role"] for row in evidence_rows if row["retained"]),
        "retained_risk_rows": Counter(row["role"] for row in risk_rows if row["retained"]),
        "supporting_components": {role: {head: {state: len(keys) for state, keys in values.items()}
                                  for head, values in heads.items()} for role, heads in support.items()},
        "independent_reference_components": {role: len(independent[role]) for role in support},
        "status": "CANDIDATE_ONLY", "training_run_admitted": False,
        "model_calls": 0, "training_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps(build_report(), indent=2, sort_keys=True))
