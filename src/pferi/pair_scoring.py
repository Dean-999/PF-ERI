"""Pair population, resumable per-image feature shards, parity check and pair scoring.

Everything except the extraction callables is model-free. The callables are injected, so the
real MiewID and DINOv2 models are only loaded by the owner-local extract command.
"""

from __future__ import annotations

import bisect
import csv
import hashlib
import importlib.metadata
import io
import itertools
import json
import os
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from . import matcher
from .data.core import SOURCES, image_id, sha256_file, source_path
from .io import _atomic_write_json
from .mask_qa import decode_mask


PIPELINE_VERSION = "pferi.pair_scoring.1"
PLAN_SCHEMA = "pferi.pair_scoring_plan.1"
SHARD_SCHEMA = "pferi.pair_scoring_shard.1"
COUNTERFACTUAL_SHARD_SCHEMA = "pferi.pair_scoring_counterfactual_shard.1"
PARITY_SCHEMA = "pferi.pair_scoring_parity.1"
SCORES_SCHEMA = "pferi.pair_scores.1"
COUNTERFACTUAL_SCORES_SCHEMA = "pferi.pair_counterfactual_scores.1"
HOLDOUT_DIAGNOSTIC_SCHEMA = "pferi.holdout_diagnostic_scores.1"
RISK_PLAN_SCHEMA = "pferi.risk_pair_plan.1"
INPUT_CONDITION = "DATASET_MASK_BBOX_NATIVE_RGB"
SEED = 20261112
ROLES = ("FIT", "TUNE", "HOLDOUT")
DIAGNOSTIC_ROLES = ("FIT", "TUNE")
CROSS_SOURCE = "CROSS_SOURCE"
STRATA = (*SOURCES, CROSS_SOURCE)
SAME_PAIRS_PER_IDENTITY = 100
DIAGNOSTIC_PAIRS_PER_ROLE = 2000
SAME_TRAP_RULE = ("Different-identity representative pairs whose images share a trap_id; each role is sampled "
                  "uniformly over trap-identity pairs to at most DIAGNOSTIC_PAIRS_PER_ROLE pairs, with the plan seed.")
BATCH_SIZE = 8
DEFAULT_SHARD_SIZE = 500
DEFAULT_SHARD_DEADLINE_SECONDS = 3600
FEATURE_DIMENSION = 2152
DINO_DIMENSION = 384
# ImageNet mean used by the MiewID normalization, (0.485, 0.456, 0.406) x 255 rounded, so a fill pixel
# normalizes to approximately zero input.
FILL_RGB = (124, 116, 104)
FEATURE_TOLERANCE = 1e-5
SCORE_TOLERANCE = 1e-6
METADATA_COLUMNS = ("path", "source", "unique_name", "encounter", "trap_id", "mask")
PAIR_CLASS_CODES = {"SAME_IDENTITY": "SAME", "DIFFERENT_IDENTITY": "DIFF"}
IMPLEMENTATION_FILES = (
    "src/pferi/pair_scoring.py", "src/pferi/matcher.py", "src/pferi/mask_qa/qa.py",
    "src/pferi/data/core.py", "src/pferi/io.py", "scripts/score_pairs.py",
)
_RUNTIME_PACKAGES = ("numpy", "Pillow", "torch", "transformers", "timm", "safetensors")


class _CropFailure(ValueError):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


# Plain helpers.

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def plan_sha256(plan: dict) -> str:
    return _canonical_sha256(plan)


def _seeded_digest(seed: int, kind: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{kind}:{key}".encode("utf-8")).hexdigest()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return payload


def _binding(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def _verified_path(binding: dict, label: str) -> Path:
    path = Path(binding["path"])
    if sha256_file(path) != binding["sha256"]:
        raise ValueError(f"{label} changed since the plan was built: {path}")
    return path


def _pair_count(counts: list[int]) -> int:
    total = sum(counts)
    return (total * total - sum(count * count for count in counts)) // 2


def current_source_revision(root: Path) -> dict:
    """Read the Git commit and implementation hashes that a plan or run is bound to (read-only)."""
    root = Path(root)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True,
        ).stdout

    return {
        "git_commit": git("rev-parse", "HEAD").strip(),
        "git_clean": git("--no-optional-locks", "status", "--porcelain") == "",
        "implementation_sha256": {name: sha256_file(root / name) for name in IMPLEMENTATION_FILES},
    }


# Plan: model-free population.

def _read_metadata(path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in METADATA_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"metadata table is missing columns: {missing}")
        rows = list(reader)
    records = []
    for row in rows:
        relative = source_path(row["path"])
        if row["source"] not in SOURCES:
            raise ValueError(f"unknown source {row['source']!r} for {relative}")
        records.append({
            "image_id": image_id(relative), "path": relative, "identity": row["unique_name"],
            "source": row["source"], "encounter": row["encounter"], "trap_id": row["trap_id"],
            "mask_text": row["mask"],
        })
    identifiers = [record["image_id"] for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("metadata table contains duplicated image identifiers")
    return sorted(records, key=lambda record: record["image_id"])


def _string_set(value: object, label: str) -> set[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be a list of strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{label} contains duplicates")
    return set(value)


def _nominated_entries(images: dict, by_id: dict) -> dict:
    entries = {}
    for image, entry in sorted(images.items()):
        record = by_id.get(image)
        if record is None:
            raise ValueError(f"nominated image {image} is absent from the metadata table")
        if (entry["source_path"] != record["path"] or entry["individual_id"] != record["identity"]
                or entry["source"] != record["source"] or entry["encounter_id"] != record["encounter"]
                or entry["mask_sha256"] != _sha256_text(record["mask_text"])):
            raise ValueError(f"nominated image {image} differs from the metadata table")
        entries[image] = {"role": entry["role"], "source_image_sha256": entry["source_image_sha256"]}
    return entries


def _labelled_items(items: list, by_id: dict) -> dict:
    labelled = {}
    for item in items:
        image = item["image_id"]
        record = by_id.get(image)
        if record is None:
            raise ValueError(f"labelled image {image} is absent from the metadata table")
        if item["source"] != record["source"]:
            raise ValueError(f"labelled image {image} differs from the metadata table at source")
        declared = {"group_role": item["group_role"]}
        if labelled.setdefault(image, declared) != declared:
            raise ValueError(f"labelled image {image} has inconsistent group roles")
    return labelled


def _load_inputs(metadata_csv: Path, exposure_json: Path, risk_plan_json: Path,
                 preparation_json: Path) -> dict:
    records = _read_metadata(metadata_csv)
    by_id = {record["image_id"]: record for record in records}
    recorded = _string_set(_read_json(exposure_json).get("image_ids"), "recorded exposure image_ids")
    unknown = sorted(recorded - by_id.keys())
    if unknown:
        raise ValueError(f"recorded exposure lists images absent from the metadata table: {unknown[:20]}")
    risk = _read_json(risk_plan_json)
    if risk.get("schema_version") != RISK_PLAN_SCHEMA or risk.get("input_condition") != INPUT_CONDITION:
        raise ValueError("risk plan schema or input condition differs from the native mask-box contract")
    preparation = _read_json(preparation_json)
    features_path = risk_plan_json.parent / "features.npz"
    scores_path = risk_plan_json.parent / "scores.json"
    catalog_path = risk_plan_json.parent.parent / "catalog" / "catalog.json"
    catalog = _read_json(catalog_path)
    return {
        "records": records,
        "by_id": by_id,
        "recorded": recorded,
        "group_roles": risk["group_roles"],
        "groups": catalog["groups"],
        "nominated": _nominated_entries(risk["images"], by_id),
        "labelled": _labelled_items(preparation["items"], by_id),
        "bindings": {
            "metadata_csv": _binding(metadata_csv), "exposure": _binding(exposure_json),
            "risk_plan": _binding(risk_plan_json), "preparation": _binding(preparation_json),
            "frozen_features": _binding(features_path), "frozen_scores": _binding(scores_path),
            "catalog": _binding(catalog_path),
            "image_root": risk["image_root"], "model_cache": risk["model_cache"],
        },
    }


def _identity_roles(records: list[dict], group_roles: dict, groups: list[dict]) -> dict:
    """Role of each identity from the frozen catalog's identity groups.

    Catalog groups are connected components of identities that share an encounter, so co-photographed
    identities always share one role. Groups absent from group_roles are HOLDOUT.
    """
    identities = {record["identity"] for record in records}
    group_of = {}
    for group in groups:
        for identity in group["identity_ids"]:
            if identity in group_of:
                raise ValueError(f"identity {identity!r} belongs to more than one catalog group")
            group_of[identity] = group["group_id"]
    known_groups = {group["group_id"] for group in groups}
    for group, role in group_roles.items():
        if group not in known_groups:
            raise ValueError(f"group role {group!r} matches no catalog group")
        if role not in ("FIT", "TUNE"):
            raise ValueError(f"group role {group!r} has unknown role {role!r}")
    missing = sorted(identities - group_of.keys())
    if missing:
        raise ValueError(f"identities absent from the catalog groups: {missing[:20]}")
    return {identity: group_roles.get(group_of[identity], "HOLDOUT") for identity in sorted(identities)}


def _declared_role_conflicts(inputs: dict, roles: dict) -> dict:
    """Nominated and labelled images carry their own role; it must equal their identity's role."""
    conflicts = defaultdict(list)
    for image, entry in inputs["nominated"].items():
        identity = inputs["by_id"][image]["identity"]
        if entry["role"] != roles[identity]:
            conflicts[identity].append(f"{image} nominated as {entry['role']}")
    for image, item in inputs["labelled"].items():
        identity = inputs["by_id"][image]["identity"]
        if item["group_role"] != roles[identity]:
            conflicts[identity].append(f"{image} labelled as {item['group_role']}")
    return conflicts


def _conflict_message(conflicts: dict, roles: dict) -> str:
    details = " | ".join(
        f"{identity} (identity role {roles[identity]}): {'; '.join(items)}"
        for identity, items in sorted(conflicts.items())
    )
    return (f"{len(conflicts)} identities have declared image roles that differ from their identity role; "
            f"no plan written: {details}")


def _frame(records: list[dict], recorded: set[str], roles: dict) -> tuple[list[dict], Counter]:
    exclusions = Counter()
    frame = []
    for record in records:
        if record["image_id"] in recorded:
            exclusions["recorded_use"] += 1
        elif not record["mask_text"].strip():
            exclusions["mask_missing"] += 1
        else:
            frame.append({**record, "role": roles[record["identity"]]})
    return frame, exclusions


def _representatives(frame: list[dict], seed: int) -> list[dict]:
    """One image per (identity, encounter), chosen by the smallest seeded digest of its image ID."""
    groups = defaultdict(list)
    for row in frame:
        groups[(row["identity"], row["encounter"])].append(row)
    chosen = [
        min(members, key=lambda row: _seeded_digest(seed, "representative", row["image_id"]))
        for members in groups.values()
    ]
    return sorted(chosen, key=lambda row: row["image_id"])


def _stratum(first: dict, second: dict) -> str:
    return first["source"] if first["source"] == second["source"] else CROSS_SOURCE


def _same_identity_pairs(role_reps: list[dict], seed: int) -> list[tuple[dict, dict]]:
    by_identity = defaultdict(list)
    for rep in role_reps:
        by_identity[rep["identity"]].append(rep)
    pairs = []
    for identity in sorted(by_identity):
        members = by_identity[identity]
        count = len(members)
        if count * (count - 1) // 2 <= SAME_PAIRS_PER_IDENTITY:
            chosen = list(itertools.combinations(range(count), 2))
        else:
            rng = random.Random(f"{seed}:same:{identity}")
            picked = set()
            while len(picked) < SAME_PAIRS_PER_IDENTITY:
                first, second = rng.sample(range(count), 2)
                picked.add((min(first, second), max(first, second)))
            chosen = sorted(picked)
        pairs.extend((members[first], members[second]) for first, second in chosen)
    return pairs


def _different_identity_pairs(role: str, role_reps: list[dict], stratum: str, needed: int,
                              seed: int) -> list[tuple[dict, dict]]:
    """Seeded sample of distinct cross-identity pairs in one (role, stratum), drawn identity-first."""
    if needed == 0:
        return []
    by_identity = defaultdict(list)
    for rep in role_reps:
        by_identity[rep["identity"]].append(rep)
    if stratum == CROSS_SOURCE:
        pools = by_identity
        possible = _pair_count([len(members) for members in by_identity.values()]) - sum(
            _pair_count([
                sum(1 for rep in members if rep["source"] == source) for members in by_identity.values()
            ])
            for source in SOURCES
        )
    else:
        pools = {
            identity: [rep for rep in members if rep["source"] == stratum]
            for identity, members in by_identity.items()
        }
        pools = {identity: members for identity, members in pools.items() if members}
        possible = _pair_count([len(members) for members in pools.values()])
    if needed > possible:
        raise ValueError(
            f"role {role} stratum {stratum} needs {needed} different-identity pairs but only {possible} exist",
        )
    identities = sorted(pools)
    rng = random.Random(f"{seed}:different:{role}:{stratum}")
    limit = 1000 * needed + 100000
    chosen, seen = [], set()
    attempts = 0
    while len(chosen) < needed:
        attempts += 1
        if attempts > limit:
            raise ValueError(
                f"could not draw {needed} distinct different-identity pairs for {role}/{stratum} "
                f"within {limit} attempts",
            )
        first_identity, second_identity = rng.sample(identities, 2)
        first = rng.choice(pools[first_identity])
        second = rng.choice(pools[second_identity])
        if stratum == CROSS_SOURCE and first["source"] == second["source"]:
            continue
        key = tuple(sorted((first["image_id"], second["image_id"])))
        if key in seen:
            continue
        seen.add(key)
        chosen.append((first, second))
    return chosen


def _same_trap_pairs(role: str, role_reps: list[dict], seed: int) -> list[tuple[dict, dict]]:
    """Different-identity representative pairs that share a trap, uniformly sampled per role."""
    by_trap = defaultdict(lambda: defaultdict(list))
    for rep in role_reps:
        by_trap[rep["trap_id"]][rep["identity"]].append(rep)
    units = []
    for trap in sorted(by_trap):
        members = by_trap[trap]
        for first_identity, second_identity in itertools.combinations(sorted(members), 2):
            units.append((members[first_identity], members[second_identity]))
    cumulative = list(itertools.accumulate(len(first) * len(second) for first, second in units))
    total = cumulative[-1] if cumulative else 0
    if total <= DIAGNOSTIC_PAIRS_PER_ROLE:
        return [(first, second) for members_a, members_b in units
                for first in members_a for second in members_b]
    rng = random.Random(f"{seed}:same_trap:{role}")
    chosen, seen = [], set()
    while len(chosen) < DIAGNOSTIC_PAIRS_PER_ROLE:
        members_a, members_b = units[bisect.bisect_right(cumulative, rng.randrange(total))]
        first = rng.choice(members_a)
        second = rng.choice(members_b)
        key = tuple(sorted((first["image_id"], second["image_id"])))
        if key in seen:
            continue
        seen.add(key)
        chosen.append((first, second))
    return chosen


def _endpoints(first: dict, second: dict) -> dict:
    low, high = sorted((first, second), key=lambda rep: rep["image_id"])
    return {
        "image_a": low["image_id"], "image_b": high["image_id"],
        "identity_a": low["identity"], "identity_b": high["identity"],
    }


def _population(representatives: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    pairs, diagnostics = [], []
    for role in ROLES:
        role_reps = [rep for rep in representatives if rep["role"] == role]
        same = _same_identity_pairs(role_reps, seed)
        needed = Counter(_stratum(first, second) for first, second in same)
        for first, second in same:
            pairs.append({"role": role, "pair_class": "SAME_IDENTITY",
                          "stratum": _stratum(first, second), **_endpoints(first, second)})
        for stratum in STRATA:
            for first, second in _different_identity_pairs(role, role_reps, stratum, needed[stratum], seed):
                pairs.append({"role": role, "pair_class": "DIFFERENT_IDENTITY",
                              "stratum": stratum, **_endpoints(first, second)})
        if role in DIAGNOSTIC_ROLES:
            for first, second in _same_trap_pairs(role, role_reps, seed):
                diagnostics.append({"role": role, "pair_class": "DIFFERENT_IDENTITY_SAME_TRAP",
                                    "trap_id": first["trap_id"], **_endpoints(first, second)})
    return _assign_pair_ids(pairs, diagnostics)


def _assign_pair_ids(pairs: list[dict], diagnostics: list[dict]) -> tuple[list[dict], list[dict]]:
    counters = Counter()
    ordered = sorted(pairs, key=lambda pair: (pair["role"], pair["stratum"], pair["pair_class"],
                                              pair["image_a"], pair["image_b"]))
    for pair in ordered:
        key = (pair["role"], pair["stratum"], pair["pair_class"])
        counters[key] += 1
        pair["pair_id"] = (f"{pair['role']}_{pair['stratum']}_"
                           f"{PAIR_CLASS_CODES[pair['pair_class']]}_{counters[key]:05d}")
    ordered_diagnostics = sorted(diagnostics, key=lambda pair: (pair["role"], pair["image_a"], pair["image_b"]))
    for index, pair in enumerate(ordered_diagnostics, 1):
        pair["pair_id"] = f"{pair['role']}_SAME_TRAP_{index:05d}"
    return ordered, ordered_diagnostics


def _plan_representatives(plan: dict, role: str) -> list[dict]:
    """A role's representatives as the plan's image table records them, in the order _representatives uses."""
    return sorted(
        ({"image_id": image, "identity": entry["identity"], "role": entry["role"], "trap_id": entry["trap_id"]}
         for image, entry in plan["images"].items() if entry["representative"] and entry["role"] == role),
        key=lambda rep: rep["image_id"],
    )


def same_trap_diagnostic_pairs(plan: dict, role: str, seed: int = SEED) -> list[dict]:
    """Rebuild one role's same-trap diagnostic pairs from the plan's image table.

    FIT and TUNE are rebuilt together and numbered as plan["diagnostic_pairs"] is, whose IDs run over both
    roles. HOLDOUT is not in the plan; its set is drawn by the same rule and numbered on its own. An empty
    trap_id is not filtered out, exactly as in the plan path.
    """
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    roles = DIAGNOSTIC_ROLES if role in DIAGNOSTIC_ROLES else (role,)
    diagnostics = []
    for member in roles:
        for first, second in _same_trap_pairs(member, _plan_representatives(plan, member), seed):
            diagnostics.append({"role": member, "pair_class": "DIFFERENT_IDENTITY_SAME_TRAP",
                                "trap_id": first["trap_id"], **_endpoints(first, second)})
    _, ordered = _assign_pair_ids([], diagnostics)
    return [pair for pair in ordered if pair["role"] == role]


def _extraction_images(inputs: dict, roles: dict, representatives: list[dict]) -> dict:
    image_root = Path(inputs["bindings"]["image_root"])
    representative_ids = {rep["image_id"] for rep in representatives}
    nominated = inputs["nominated"]
    labelled = inputs["labelled"]
    images = {}
    for image in sorted(representative_ids | set(nominated) | set(labelled)):
        record = inputs["by_id"][image]
        source_sha256 = sha256_file(image_root / record["path"])
        if image in nominated and nominated[image]["source_image_sha256"] != source_sha256:
            raise ValueError(f"nominated image {image} differs from its frozen source binding")
        images[image] = {
            "role": roles[record["identity"]], "identity": record["identity"],
            "source": record["source"], "encounter": record["encounter"], "trap_id": record["trap_id"],
            "path": record["path"], "source_image_sha256": source_sha256,
            "mask_sha256": _sha256_text(record["mask_text"]),
            "recorded_use": image in inputs["recorded"],
            "representative": image in representative_ids,
            "labelled": image in labelled, "nominated": image in nominated,
        }
    return images


def _counts(frame: list[dict], exclusions: Counter, representatives: list[dict], pairs: list[dict],
            diagnostics: list[dict], images: dict, roles: dict) -> dict:
    frame_rows = {role: dict.fromkeys(SOURCES, 0) for role in ROLES}
    frame_identities = {role: set() for role in ROLES}
    for row in frame:
        frame_rows[row["role"]][row["source"]] += 1
        frame_identities[row["role"]].add(row["identity"])
    representative_counts = {role: dict.fromkeys(SOURCES, 0) for role in ROLES}
    for rep in representatives:
        representative_counts[rep["role"]][rep["source"]] += 1
    pair_counts = {role: {stratum: {"SAME_IDENTITY": 0, "DIFFERENT_IDENTITY": 0} for stratum in STRATA}
                   for role in ROLES}
    for pair in pairs:
        pair_counts[pair["role"]][pair["stratum"]][pair["pair_class"]] += 1
    diagnostic_counts = dict.fromkeys(ROLES, 0)
    for pair in diagnostics:
        diagnostic_counts[pair["role"]] += 1
    return {
        "frame_rows": frame_rows,
        "frame_identities": {role: len(frame_identities[role]) for role in ROLES},
        "identities_by_role": {role: sum(1 for value in roles.values() if value == role) for role in ROLES},
        "exclusions": {"recorded_use": exclusions["recorded_use"], "mask_missing": exclusions["mask_missing"]},
        "representatives": representative_counts,
        "pairs": pair_counts,
        "diagnostic_pairs": diagnostic_counts,
        "extraction_images": {
            "total": len(images),
            "representatives": sum(1 for image in images.values() if image["representative"]),
            "labelled": sum(1 for image in images.values() if image["labelled"]),
            "nominated": sum(1 for image in images.values() if image["nominated"]),
            "recorded_use": sum(1 for image in images.values() if image["recorded_use"]),
            "labelled_recorded_use": sum(
                1 for image in images.values() if image["labelled"] and image["recorded_use"]),
            "nominated_recorded_use": sum(
                1 for image in images.values() if image["nominated"] and image["recorded_use"]),
        },
    }


def build_plan(*, metadata_csv: Path, exposure_json: Path, risk_plan_json: Path, preparation_json: Path,
               source_revision: dict, seed: int = SEED) -> dict:
    """Freeze the PRD pair population and the per-image extraction list. Loads no model."""
    inputs = _load_inputs(Path(metadata_csv), Path(exposure_json), Path(risk_plan_json),
                          Path(preparation_json))
    roles = _identity_roles(inputs["records"], inputs["group_roles"], inputs["groups"])
    conflicts = _declared_role_conflicts(inputs, roles)
    if conflicts:
        raise ValueError(_conflict_message(conflicts, roles))
    frame, exclusions = _frame(inputs["records"], inputs["recorded"], roles)
    representatives = _representatives(frame, seed)
    pairs, diagnostics = _population(representatives, seed)
    images = _extraction_images(inputs, roles, representatives)
    nominated_ids = sorted(image for image in images if images[image]["nominated"])
    other_ids = sorted(image for image in images if not images[image]["nominated"])
    return {
        "schema_version": PLAN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": _timestamp(),
        "seed": seed,
        "parameters": {
            "same_pairs_per_identity": SAME_PAIRS_PER_IDENTITY,
            "diagnostic_pairs_per_role": DIAGNOSTIC_PAIRS_PER_ROLE,
            "batch_size": BATCH_SIZE,
        },
        "source_revision": source_revision,
        "input_condition": INPUT_CONDITION,
        "inputs": inputs["bindings"],
        "counts": _counts(frame, exclusions, representatives, pairs, diagnostics, images, roles),
        "identity_roles": roles,
        "extraction_order": nominated_ids + other_ids,
        "images": images,
        "pairs": pairs,
        "diagnostic_pairs": diagnostics,
    }


# Extraction: resumable shards with injected model callables.

def pinned_model_provenance(model_cache: Path) -> dict:
    return {
        "miewid": matcher.miewid_model_config(Path(model_cache)),
        "dinov2": {
            "model_id": matcher.DINOV2_MODEL_ID, "revision": matcher.DINOV2_MODEL_REVISION,
            "method_version": matcher.DINOV2_CORRESPONDENCE_METHOD_VERSION,
        },
    }


def dinov2_summary_features(backbone, crops: list) -> tuple[np.ndarray, np.ndarray]:
    """CLS token and mean of the 1024 patch tokens of DINOv2-S for delivered native RGB crops."""
    import torch

    if not isinstance(crops, list) or not crops:
        raise ValueError("DINOv2 summary features require a nonempty list of crops")
    batch = torch.stack([matcher.dinov2_correspondence_input(crop)["pixel_values"] for crop in crops])
    with torch.no_grad():
        output = backbone(pixel_values=batch)
    hidden = getattr(output, "last_hidden_state", None)
    if not isinstance(hidden, torch.Tensor) or hidden.shape != (len(crops), 1025, DINO_DIMENSION):
        raise ValueError(f"DINOv2 last_hidden_state must be a Bx1025x{DINO_DIMENSION} tensor")
    if hidden.dtype != torch.float32 or not torch.isfinite(hidden).all():
        raise ValueError("DINOv2 last_hidden_state must be finite float32")
    cls = hidden[:, 0, :].detach().cpu().numpy().astype(np.float32, copy=True)
    mean = hidden[:, 1:, :].mean(dim=1).detach().cpu().numpy().astype(np.float32, copy=True)
    return cls, mean


def _decode_crop(image_file: Path, planned_sha256: str, mask_text: str) -> tuple[Image.Image, dict, np.ndarray]:
    """Native mask-box RGB crop and the mask support over the same box, bound to the planned source bytes.

    Failures of the image itself are typed by stage. An unreadable source file is an environment fault, not a
    property of the image, so its OSError propagates and stops the shard before a completion record exists.
    """
    raw = image_file.read_bytes()
    source_sha256 = hashlib.sha256(raw).hexdigest()
    if source_sha256 != planned_sha256:
        raise _CropFailure("source_integrity", "source image differs from its planned sha256")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
    except (OSError, ValueError) as error:
        raise _CropFailure("source_decode", str(error)) from error
    try:
        support = decode_mask(mask_text)
    except ValueError as error:
        raise _CropFailure("mask_decode", str(error)) from error
    if support.shape != (image.height, image.width):
        raise _CropFailure(
            "mask_validation",
            f"mask canvas {support.shape[::-1]} differs from image canvas {image.size}",
        )
    if not support.any():
        raise _CropFailure("mask_validation", "mask support is empty")
    bbox, cropped = matcher.native_mask_rectangle_rgb(image, support)
    pixels = np.array(cropped, dtype=np.uint8, copy=True)
    crop = Image.fromarray(pixels)
    binding = {
        "source_image_sha256": source_sha256,
        "native_size": [image.width, image.height],
        "bbox_xyxy_exclusive": bbox,
        "crop_size": [crop.width, crop.height],
        "crop_rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "quality": matcher.measure_common_crop_quality(crop),
    }
    x0, y0, x1, y1 = bbox
    return crop, binding, support[y0:y1, x0:x1]


def _checked_feature_rows(value, count: int, width: int, label: str, *, nonzero_norm: bool = False) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (count, width) or array.dtype != np.dtype("float32"):
        raise ValueError(f"{label} batch must be exactly {count}x{width} float32")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} batch must be finite")
    if nonzero_norm and np.any(np.linalg.norm(array.astype(np.float64), axis=1) == 0):
        raise ValueError(f"{label} batch must have nonzero norms")
    return array


def _features_path(folder: Path, index: int) -> Path:
    return folder / f"features_{index}.npz"


def _record_path(folder: Path, index: int) -> Path:
    return folder / f"shard_{index}.json"


def _counterfactual_features_path(folder: Path, index: int) -> Path:
    return folder / f"counterfactual_{index}.npz"


def _counterfactual_record_path(folder: Path, index: int) -> Path:
    return folder / f"counterfactual_{index}.json"


def _atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _runtime_versions() -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in _RUNTIME_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return versions


def _peak_rss_bytes() -> int:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def shard_plan(plan: dict, shard_size: int) -> list[list[str]]:
    if isinstance(shard_size, bool) or not isinstance(shard_size, int) or shard_size <= 0:
        raise ValueError("shard size must be a positive integer")
    order = plan["extraction_order"]
    return [order[start:start + shard_size] for start in range(0, len(order), shard_size)]


def _verified_shard_record(plan_digest: str, plan: dict, index: int, shard_size: int, schema: str,
                           record_path: Path, features_path: Path) -> dict | None:
    """Return a shard's completion record only if it and its bound feature file all verify."""
    if not record_path.is_file():
        return None
    record = _read_json(record_path)
    expected = shard_plan(plan, shard_size)[index]
    if (record.get("schema_version") != schema or record.get("plan_sha256") != plan_digest
            or record.get("shard_index") != index or record.get("shard_size") != shard_size
            or record.get("expected_image_ids") != expected):
        return None
    if record.get("features_file") != features_path.name or not features_path.is_file():
        return None
    if sha256_file(features_path) != record.get("features_sha256"):
        return None
    return record


def _load_completed_shard(plan_digest: str, plan: dict, folder: Path, index: int,
                          shard_size: int) -> dict | None:
    """Return a shard's arrays only if its completion record and bound files all verify."""
    record_path, features_path = _record_path(folder, index), _features_path(folder, index)
    record = _verified_shard_record(plan_digest, plan, index, shard_size, SHARD_SCHEMA, record_path, features_path)
    if record is None:
        return None
    with np.load(features_path, allow_pickle=False) as archive:
        ids = [str(value) for value in archive["image_ids"]]
        miewid = np.asarray(archive["miewid"])
        dino_cls = np.asarray(archive["dino_cls"])
        dino_mean = np.asarray(archive["dino_mean"])
    if ids != record.get("feature_image_ids") or miewid.shape != (len(ids), FEATURE_DIMENSION) \
            or miewid.dtype != np.dtype("float32") \
            or any(array.shape != (len(ids), DINO_DIMENSION) or array.dtype != np.dtype("float32")
                   for array in (dino_cls, dino_mean)):
        return None
    return {"ids": ids, "miewid": miewid, "dino_cls": dino_cls, "dino_mean": dino_mean,
            "record_sha256": sha256_file(record_path), "features_sha256": record["features_sha256"],
            "shard_index": index}


def _mask_texts(plan: dict, image_ids: list[str]) -> dict:
    metadata = _verified_path(plan["inputs"]["metadata_csv"], "metadata table")
    wanted = set(image_ids)
    texts = {record["image_id"]: record["mask_text"] for record in _read_metadata(metadata)
             if record["image_id"] in wanted}
    missing = sorted(wanted - texts.keys())
    if missing:
        raise ValueError(f"planned images absent from the metadata table: {missing[:20]}")
    for image in image_ids:
        if _sha256_text(texts[image]) != plan["images"][image]["mask_sha256"]:
            raise ValueError(f"mask of planned image {image} differs from its binding")
    return texts


def extract_shard(plan: dict, shard_index: int, image_ids: list[str], output_folder: Path, *,
                  shard_size: int, mask_texts: dict, miewid_fn, dino_fn, model_provenance: dict,
                  deadline_seconds: float = DEFAULT_SHARD_DEADLINE_SECONDS,
                  clock=time.monotonic) -> dict:
    """Extract one shard. The completion record is written last, so a crash leaves none."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    _record_path(output_folder, shard_index).unlink(missing_ok=True)
    image_root = Path(plan["inputs"]["image_root"])
    started = clock()
    deadline = started + deadline_seconds
    timings = {"decode_seconds": 0.0, "miewid_seconds": 0.0, "dino_seconds": 0.0}
    kept_ids, miewid_rows, cls_rows, mean_rows = [], [], [], []
    bindings, failures = {}, {}
    for start in range(0, len(image_ids), BATCH_SIZE):
        if clock() > deadline:
            raise TimeoutError(
                f"shard {shard_index} exceeded {deadline_seconds} seconds after {start} images")
        batch = image_ids[start:start + BATCH_SIZE]
        crops, names = [], []
        for image in batch:
            entry = plan["images"][image]
            began = clock()
            try:
                crop, binding, _ = _decode_crop(image_root / entry["path"], entry["source_image_sha256"],
                                                mask_texts[image])
            except _CropFailure as error:
                failures[image] = {"stage": error.stage, "reason": str(error)}
            else:
                bindings[image] = binding
                crops.append(crop)
                names.append(image)
            timings["decode_seconds"] += clock() - began
        if not crops:
            continue
        began = clock()
        miewid = _checked_feature_rows(miewid_fn(crops), len(crops), FEATURE_DIMENSION, "MiewID",
                                       nonzero_norm=True)
        timings["miewid_seconds"] += clock() - began
        began = clock()
        cls, mean = dino_fn(crops)
        cls = _checked_feature_rows(cls, len(crops), DINO_DIMENSION, "DINOv2 CLS")
        mean = _checked_feature_rows(mean, len(crops), DINO_DIMENSION, "DINOv2 mean patch")
        timings["dino_seconds"] += clock() - began
        kept_ids.extend(names)
        miewid_rows.append(miewid)
        cls_rows.append(cls)
        mean_rows.append(mean)
        if clock() > deadline:
            raise TimeoutError(
                f"shard {shard_index} exceeded {deadline_seconds} seconds after {start + len(batch)} images")

    empty = np.empty((0, FEATURE_DIMENSION), dtype=np.float32)
    empty_dino = np.empty((0, DINO_DIMENSION), dtype=np.float32)
    features_path = _features_path(output_folder, shard_index)
    _atomic_write_npz(
        features_path,
        image_ids=np.asarray(kept_ids, dtype=np.str_),
        miewid=np.concatenate(miewid_rows) if miewid_rows else empty,
        dino_cls=np.concatenate(cls_rows) if cls_rows else empty_dino,
        dino_mean=np.concatenate(mean_rows) if mean_rows else empty_dino,
    )
    wall_seconds = clock() - started
    record = {
        "schema_version": SHARD_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "plan_sha256": plan_sha256(plan),
        "shard_index": shard_index,
        "shard_size": shard_size,
        "expected_image_ids": list(image_ids),
        "feature_image_ids": kept_ids,
        "failures": failures,
        "bindings": bindings,
        "features_file": features_path.name,
        "features_sha256": sha256_file(features_path),
        "model_provenance": model_provenance,
        "runtime": _runtime_versions(),
        "timings": {**timings, "wall_seconds": wall_seconds, "images": len(image_ids),
                    "images_per_second": len(image_ids) / wall_seconds if wall_seconds > 0 else None},
        "peak_rss_bytes": _peak_rss_bytes(),
        "completed_at": _timestamp(),
    }
    _atomic_write_json(record, _record_path(output_folder, shard_index))
    return record


def _run_shards(plan: dict, *, shard_size: int, shard_indices, is_complete, extract_one, log) -> list[dict]:
    """Extract each pending shard in index order; complete shards are skipped with a log line."""
    shards = shard_plan(plan, shard_size)
    indices = list(range(len(shards))) if shard_indices is None else sorted(set(shard_indices))
    if any(index < 0 or index >= len(shards) for index in indices):
        raise ValueError(f"shard indices must lie in 0..{len(shards) - 1}")
    pending = []
    for index in indices:
        if is_complete(index):
            if log is not None:
                log(f"shard {index}: already complete, skipped")
        else:
            pending.append(index)
    if not pending:
        return []
    mask_texts = _mask_texts(plan, [image for index in pending for image in shards[index]])
    total = sum(len(shards[index]) for index in pending)
    started = time.monotonic()
    processed, records = 0, []
    for index in pending:
        record = extract_one(index, shards[index], mask_texts)
        records.append(record)
        processed += len(shards[index])
        elapsed = time.monotonic() - started
        rate = processed / elapsed if elapsed > 0 else 0.0
        eta_hours = (total - processed) / rate / 3600 if rate > 0 else float("nan")
        if log is not None:
            log(f"shard {index}: {len(shards[index])} images, {len(record['failures'])} failures, "
                f"{record['timings']['wall_seconds']:.1f} s, {rate:.3f} images/s overall, "
                f"ETA {eta_hours:.2f} h")
    return records


def extract_shards(plan: dict, output_folder: Path, *, shard_size: int = DEFAULT_SHARD_SIZE,
                   shard_indices=None, miewid_fn, dino_fn, model_provenance: dict,
                   deadline_seconds: float = DEFAULT_SHARD_DEADLINE_SECONDS, log=None) -> list[dict]:
    """Run every pending shard, skipping shards whose completion record and bound files verify."""
    output_folder = Path(output_folder)
    digest = plan_sha256(plan)
    return _run_shards(
        plan, shard_size=shard_size, shard_indices=shard_indices, log=log,
        is_complete=lambda index: _load_completed_shard(digest, plan, output_folder, index,
                                                        shard_size) is not None,
        extract_one=lambda index, image_ids, mask_texts: extract_shard(
            plan, index, image_ids, output_folder, shard_size=shard_size, mask_texts=mask_texts,
            miewid_fn=miewid_fn, dino_fn=dino_fn, model_provenance=model_provenance,
            deadline_seconds=deadline_seconds),
    )


def _counterfactual_variants(crop: Image.Image, mask_crop: np.ndarray) -> dict[str, np.ndarray]:
    """Foreground keeps the mask pixels and fills the rest; background fills the mask and keeps the rest."""
    pixels = np.asarray(crop)
    fill = np.asarray(FILL_RGB, dtype=np.uint8)
    inside = mask_crop[:, :, np.newaxis]
    return {"foreground": np.where(inside, pixels, fill), "background": np.where(inside, fill, pixels)}


def extract_counterfactual_shard(plan: dict, shard_index: int, image_ids: list[str], output_folder: Path, *,
                                 shard_size: int, mask_texts: dict, miewid_fn, model_provenance: dict,
                                 deadline_seconds: float = DEFAULT_SHARD_DEADLINE_SECONDS,
                                 clock=time.monotonic) -> dict:
    """Extract both background counterfactual variants of one shard. The completion record is written last."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    _counterfactual_record_path(output_folder, shard_index).unlink(missing_ok=True)
    image_root = Path(plan["inputs"]["image_root"])
    started = clock()
    deadline = started + deadline_seconds
    timings = {"decode_seconds": 0.0, "miewid_seconds": 0.0}
    kept_ids, foreground_rows, background_rows = [], [], []
    bindings, failures = {}, {}
    for start in range(0, len(image_ids), BATCH_SIZE):
        if clock() > deadline:
            raise TimeoutError(
                f"shard {shard_index} exceeded {deadline_seconds} seconds after {start} images")
        batch = image_ids[start:start + BATCH_SIZE]
        crops = {"foreground": [], "background": []}
        names = []
        for image in batch:
            entry = plan["images"][image]
            began = clock()
            try:
                crop, binding, mask_crop = _decode_crop(image_root / entry["path"], entry["source_image_sha256"],
                                                        mask_texts[image])
            except _CropFailure as error:
                failures[image] = {"stage": error.stage, "reason": str(error)}
            else:
                variants = _counterfactual_variants(crop, mask_crop)
                bindings[image] = {
                    **binding,
                    "mask_pixel_fraction": float(np.count_nonzero(mask_crop)) / mask_crop.size,
                    "variant_rgb_sha256": {name: hashlib.sha256(pixels.tobytes()).hexdigest()
                                           for name, pixels in variants.items()},
                }
                for name, pixels in variants.items():
                    crops[name].append(Image.fromarray(pixels))
                names.append(image)
            timings["decode_seconds"] += clock() - began
        if not names:
            continue
        began = clock()
        foreground = _checked_feature_rows(miewid_fn(crops["foreground"]), len(names), FEATURE_DIMENSION,
                                           "MiewID foreground", nonzero_norm=True)
        background = _checked_feature_rows(miewid_fn(crops["background"]), len(names), FEATURE_DIMENSION,
                                           "MiewID background", nonzero_norm=True)
        timings["miewid_seconds"] += clock() - began
        kept_ids.extend(names)
        foreground_rows.append(foreground)
        background_rows.append(background)
        if clock() > deadline:
            raise TimeoutError(
                f"shard {shard_index} exceeded {deadline_seconds} seconds after {start + len(batch)} images")

    empty = np.empty((0, FEATURE_DIMENSION), dtype=np.float32)
    features_path = _counterfactual_features_path(output_folder, shard_index)
    _atomic_write_npz(
        features_path,
        image_ids=np.asarray(kept_ids, dtype=np.str_),
        miewid_foreground=np.concatenate(foreground_rows) if foreground_rows else empty,
        miewid_background=np.concatenate(background_rows) if background_rows else empty,
    )
    wall_seconds = clock() - started
    record = {
        "schema_version": COUNTERFACTUAL_SHARD_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "plan_sha256": plan_sha256(plan),
        "shard_index": shard_index,
        "shard_size": shard_size,
        "expected_image_ids": list(image_ids),
        "feature_image_ids": kept_ids,
        "failures": failures,
        "bindings": bindings,
        "features_file": features_path.name,
        "features_sha256": sha256_file(features_path),
        "model_provenance": model_provenance,
        "runtime": _runtime_versions(),
        "timings": {**timings, "wall_seconds": wall_seconds, "images": len(image_ids),
                    "images_per_second": len(image_ids) / wall_seconds if wall_seconds > 0 else None},
        "peak_rss_bytes": _peak_rss_bytes(),
        "completed_at": _timestamp(),
    }
    _atomic_write_json(record, _counterfactual_record_path(output_folder, shard_index))
    return record


def extract_counterfactual_shards(plan: dict, output_folder: Path, *, shard_size: int = DEFAULT_SHARD_SIZE,
                                  shard_indices=None, miewid_fn, model_provenance: dict,
                                  deadline_seconds: float = DEFAULT_SHARD_DEADLINE_SECONDS,
                                  log=None) -> list[dict]:
    """Run every pending counterfactual shard, skipping shards whose record and bound files verify."""
    output_folder = Path(output_folder)
    digest = plan_sha256(plan)
    return _run_shards(
        plan, shard_size=shard_size, shard_indices=shard_indices, log=log,
        is_complete=lambda index: _load_completed_counterfactual_shard(
            digest, plan, output_folder, index, shard_size) is not None,
        extract_one=lambda index, image_ids, mask_texts: extract_counterfactual_shard(
            plan, index, image_ids, output_folder, shard_size=shard_size, mask_texts=mask_texts,
            miewid_fn=miewid_fn, model_provenance=model_provenance, deadline_seconds=deadline_seconds),
    )


def load_native_sharpness(features: Path, digest: str) -> tuple[dict[str, float | None], dict[str, str]]:
    """Native Laplacian sharpness per planned image from the original shard records, and their hashes."""
    records = sorted(Path(features).glob("shard_*.json"))
    if not records:
        raise ValueError(f"no shard records in {features}")
    sharpness: dict[str, float | None] = {}
    hashes: dict[str, str] = {}
    for path in records:
        raw = path.read_bytes()
        record = json.loads(raw)
        if record.get("plan_sha256") != digest:
            raise ValueError(f"shard record {path.name} was not produced from this plan")
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        for image, binding in record["bindings"].items():
            if image in sharpness:
                raise ValueError(f"image {image} appears in more than one shard record")
            sharpness[image] = binding["quality"]["value"]
    return sharpness, hashes


def load_features(plan: dict, folder: Path) -> tuple[dict, list[dict], list[int]]:
    """Map image IDs to MiewID features over completed shards; also return provenance and gaps."""
    folder = Path(folder)
    sizes = {_read_json(path)["shard_size"] for path in folder.glob("shard_*.json")}
    if len(sizes) > 1:
        raise ValueError(f"features folder mixes shard sizes: {sorted(sizes)}")
    if not sizes:
        return {}, [], []
    shard_size = sizes.pop()
    digest = plan_sha256(plan)
    features, provenance, incomplete = {}, [], []
    for index in range(len(shard_plan(plan, shard_size))):
        loaded = _load_completed_shard(digest, plan, folder, index, shard_size)
        if loaded is None:
            incomplete.append(index)
            continue
        for row, image in enumerate(loaded["ids"]):
            if image in features:
                raise ValueError(f"image {image} has features in more than one shard")
            features[image] = loaded["miewid"][row]
        provenance.append({key: loaded[key] for key in ("shard_index", "record_sha256", "features_sha256")})
    return features, provenance, incomplete


def load_image_feature_sets(plan: dict, folder: Path) -> dict:
    """Map every planned image to its MiewID row and its DINOv2 row (CLS token, then mean patch token).

    Every shard must be complete and verified, and no image may appear in two shards; otherwise nothing
    is returned, so a partial feature set is never used silently.
    """
    folder = Path(folder)
    sizes = {_read_json(path)["shard_size"] for path in folder.glob("shard_*.json")}
    if len(sizes) != 1:
        raise ValueError(f"features folder must hold shard records of exactly one size: {sorted(sizes)}")
    shard_size = sizes.pop()
    digest = plan_sha256(plan)
    feature_sets = {"miewid": {}, "dino": {}}
    for index in range(len(shard_plan(plan, shard_size))):
        loaded = _load_completed_shard(digest, plan, folder, index, shard_size)
        if loaded is None:
            raise ValueError(f"shard {index} is incomplete or fails verification in {folder}")
        for row, image in enumerate(loaded["ids"]):
            if image in feature_sets["miewid"]:
                raise ValueError(f"image {image} has features in more than one shard")
            feature_sets["miewid"][image] = loaded["miewid"][row]
            feature_sets["dino"][image] = np.concatenate((loaded["dino_cls"][row], loaded["dino_mean"][row]))
    return feature_sets


def _load_completed_counterfactual_shard(plan_digest: str, plan: dict, folder: Path, index: int,
                                         shard_size: int) -> dict | None:
    """Return a counterfactual shard's arrays only if its completion record and bound files all verify."""
    record_path = _counterfactual_record_path(folder, index)
    features_path = _counterfactual_features_path(folder, index)
    record = _verified_shard_record(plan_digest, plan, index, shard_size, COUNTERFACTUAL_SHARD_SCHEMA,
                                    record_path, features_path)
    if record is None:
        return None
    with np.load(features_path, allow_pickle=False) as archive:
        ids = [str(value) for value in archive["image_ids"]]
        foreground = np.asarray(archive["miewid_foreground"])
        background = np.asarray(archive["miewid_background"])
    if ids != record.get("feature_image_ids") or any(
            array.shape != (len(ids), FEATURE_DIMENSION) or array.dtype != np.dtype("float32")
            for array in (foreground, background)):
        return None
    return {"ids": ids, "foreground": foreground, "background": background,
            "record_sha256": sha256_file(record_path), "features_sha256": record["features_sha256"],
            "shard_index": index}


def _load_counterfactual_shards(plan: dict, folder: Path) -> tuple[dict, list[dict]]:
    """Map every planned image to its foreground and background MiewID rows, with shard provenance.

    Every shard must be complete and verified, and no image may appear in two shards; otherwise nothing
    is returned, so a partial counterfactual feature set is never used silently.
    """
    folder = Path(folder)
    sizes = {_read_json(path)["shard_size"] for path in folder.glob("counterfactual_*.json")}
    if len(sizes) != 1:
        raise ValueError(f"counterfactual folder must hold shard records of exactly one size: {sorted(sizes)}")
    shard_size = sizes.pop()
    digest = plan_sha256(plan)
    rows = {"foreground": {}, "background": {}}
    provenance = []
    for index in range(len(shard_plan(plan, shard_size))):
        loaded = _load_completed_counterfactual_shard(digest, plan, folder, index, shard_size)
        if loaded is None:
            raise ValueError(f"counterfactual shard {index} is incomplete or fails verification in {folder}")
        for row, image in enumerate(loaded["ids"]):
            if image in rows["foreground"]:
                raise ValueError(f"image {image} has counterfactual features in more than one shard")
            rows["foreground"][image] = loaded["foreground"][row]
            rows["background"][image] = loaded["background"][row]
        provenance.append({key: loaded[key] for key in ("shard_index", "record_sha256", "features_sha256")})
    return rows, provenance


def load_counterfactual_features(plan: dict, folder: Path) -> dict:
    """Map each planned image to its MiewID rows: {"foreground": {image: row}, "background": {image: row}}."""
    rows, _ = _load_counterfactual_shards(plan, folder)
    return rows


def _pair_cosine(first: np.ndarray, second: np.ndarray) -> float:
    _, score = matcher.normalize_common_matcher_features(np.stack((first, second)))
    return score


def parity_check(plan: dict, folder: Path) -> dict:
    """Reproduce the frozen nominated features and the frozen 3,840 pair scores before scoring."""
    features_path = _verified_path(plan["inputs"]["frozen_features"], "frozen features")
    scores_path = _verified_path(plan["inputs"]["frozen_scores"], "frozen scores")
    with np.load(features_path, allow_pickle=False) as archive:
        frozen_ids = [str(value) for value in archive["image_ids"]]
        frozen = np.asarray(archive["features"])
    if frozen.dtype != np.dtype("float32") or frozen.shape != (len(frozen_ids), FEATURE_DIMENSION):
        raise ValueError("frozen features must be float32 with the MiewID width")
    nominated = sorted(image for image, entry in plan["images"].items() if entry["nominated"])
    if sorted(frozen_ids) != nominated:
        raise ValueError("frozen features do not cover the nominated images of the plan")
    features, provenance, incomplete = load_features(plan, folder)
    missing_images = sorted(image for image in frozen_ids if image not in features)
    feature_diffs = [
        float(np.max(np.abs(features[image].astype(np.float64) - frozen[row].astype(np.float64))))
        for row, image in enumerate(frozen_ids) if image in features
    ]
    max_feature_diff = max(feature_diffs, default=None)
    frozen_pairs = _read_json(scores_path)["pairs"]
    score_diffs, pairs_missing = [], []
    for pair in frozen_pairs:
        first, second = pair["image_a"], pair["image_b"]
        if first not in features or second not in features:
            pairs_missing.append(pair["pair_id"])
            continue
        score_diffs.append(abs(_pair_cosine(features[first], features[second]) - float(pair["score"])))
    max_score_diff = max(score_diffs, default=None)
    passed = (not missing_images and not pairs_missing and max_feature_diff is not None
              and max_feature_diff <= FEATURE_TOLERANCE and max_score_diff is not None
              and max_score_diff <= SCORE_TOLERANCE)
    return {
        "schema_version": PARITY_SCHEMA,
        "status": "PASS" if passed else "FAIL",
        "nominated_image_count": len(frozen_ids),
        "missing_nominated_features": missing_images,
        "max_abs_feature_diff": max_feature_diff,
        "feature_tolerance": FEATURE_TOLERANCE,
        "frozen_pair_count": len(frozen_pairs),
        "pairs_missing_features": pairs_missing,
        "max_abs_score_diff": max_score_diff,
        "score_tolerance": SCORE_TOLERANCE,
        "incomplete_shards": incomplete,
        "shards_loaded": provenance,
        "frozen_features_sha256": plan["inputs"]["frozen_features"]["sha256"],
        "frozen_scores_sha256": plan["inputs"]["frozen_scores"]["sha256"],
    }


def score_pairs(plan: dict, folder: Path) -> dict:
    """Score every planned pair by cosine of normalized MiewID features; refuse without parity."""
    parity = parity_check(plan, folder)
    if parity["status"] != "PASS":
        raise ValueError(f"parity check did not pass; scoring refused: {json.dumps(parity, sort_keys=True)}")
    features, provenance, incomplete = load_features(plan, folder)
    pairs = plan["pairs"] + plan["diagnostic_pairs"]
    needed = {image for pair in pairs for image in (pair["image_a"], pair["image_b"])}
    missing = sorted(needed - features.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} needed images lack features (incomplete shards {incomplete}): {missing}",
        )

    def scored(pair: dict) -> dict:
        return {**pair, "score": _pair_cosine(features[pair["image_a"]], features[pair["image_b"]])}

    return {
        "schema_version": SCORES_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": _timestamp(),
        "plan_sha256": plan_sha256(plan),
        "parity": parity,
        "shards": provenance,
        "pairs": [scored(pair) for pair in plan["pairs"]],
        "diagnostic_pairs": [scored(pair) for pair in plan["diagnostic_pairs"]],
    }


def score_counterfactual_pairs(plan: dict, original_folder: Path, counterfactual_folder: Path) -> dict:
    """Score every planned pair under the original and both background counterfactual features.

    Refuses without a passing parity check, and requires every planned image to have an original row and
    both counterfactual rows.
    """
    parity = parity_check(plan, original_folder)
    if parity["status"] != "PASS":
        raise ValueError(
            f"parity check did not pass; counterfactual scoring refused: {json.dumps(parity, sort_keys=True)}")
    original, original_provenance, incomplete = load_features(plan, original_folder)
    counterfactual, counterfactual_provenance = _load_counterfactual_shards(plan, counterfactual_folder)
    missing = sorted(
        image for image in plan["images"]
        if image not in original or image not in counterfactual["foreground"]
        or image not in counterfactual["background"]
    )
    if missing:
        raise ValueError(
            f"{len(missing)} planned images lack original or counterfactual features "
            f"(incomplete original shards {incomplete}): {missing}",
        )

    def scored(pair: dict) -> dict:
        first, second = pair["image_a"], pair["image_b"]
        return {
            "pair_id": pair["pair_id"], "role": pair["role"], "pair_class": pair["pair_class"],
            "score_original": _pair_cosine(original[first], original[second]),
            "score_foreground": _pair_cosine(counterfactual["foreground"][first],
                                             counterfactual["foreground"][second]),
            "score_background": _pair_cosine(counterfactual["background"][first],
                                             counterfactual["background"][second]),
        }

    return {
        "schema_version": COUNTERFACTUAL_SCORES_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": _timestamp(),
        "plan_sha256": plan_sha256(plan),
        "fill_rgb": list(FILL_RGB),
        "parity": parity,
        "original_shards": original_provenance,
        "counterfactual_shards": counterfactual_provenance,
        "pairs": [scored(pair) for pair in plan["pairs"]],
        "diagnostic_pairs": [scored(pair) for pair in plan["diagnostic_pairs"]],
    }


def score_holdout_diagnostic(plan: dict, original_folder: Path, counterfactual_folder: Path) -> dict:
    """Score the HOLDOUT same-trap diagnostic pairs under the original and background counterfactual features.

    Refuses without a passing parity check and requires every diagnostic image to have an original row and
    both counterfactual rows. Runs no model.
    """
    parity = parity_check(plan, original_folder)
    if parity["status"] != "PASS":
        raise ValueError(
            f"parity check did not pass; HOLDOUT diagnostic scoring refused: {json.dumps(parity, sort_keys=True)}")
    original, original_provenance, incomplete = load_features(plan, original_folder)
    counterfactual, counterfactual_provenance = _load_counterfactual_shards(plan, counterfactual_folder)
    pairs = same_trap_diagnostic_pairs(plan, "HOLDOUT")
    needed = {image for pair in pairs for image in (pair["image_a"], pair["image_b"])}
    missing = sorted(
        image for image in needed
        if image not in original or image not in counterfactual["foreground"]
        or image not in counterfactual["background"]
    )
    if missing:
        raise ValueError(
            f"{len(missing)} HOLDOUT diagnostic images lack original or counterfactual features "
            f"(incomplete original shards {incomplete}): {missing}",
        )

    def scored(pair: dict) -> dict:
        first, second = pair["image_a"], pair["image_b"]
        return {
            "pair_id": pair["pair_id"], "role": pair["role"], "pair_class": pair["pair_class"],
            "image_a": first, "image_b": second,
            "score_original": _pair_cosine(original[first], original[second]),
            "score_foreground": _pair_cosine(counterfactual["foreground"][first],
                                             counterfactual["foreground"][second]),
            "score_background": _pair_cosine(counterfactual["background"][first],
                                             counterfactual["background"][second]),
        }

    return {
        "schema_version": HOLDOUT_DIAGNOSTIC_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": _timestamp(),
        "plan_sha256": plan_sha256(plan),
        "seed": SEED,
        "rule": SAME_TRAP_RULE,
        "fill_rgb": list(FILL_RGB),
        "parity": parity,
        "original_shards": original_provenance,
        "counterfactual_shards": counterfactual_provenance,
        "pairs": [scored(pair) for pair in pairs],
    }
