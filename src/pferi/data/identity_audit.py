"""Blinded identity-reference audit of HOLDOUT matcher errors (PRD "Identity-label audit", Q1 protocol).

The owner judges whether the dataset identity reference is plausible for a seeded sample of HOLDOUT matcher errors
at the frozen threshold: 25 false merges (up to 15 whose estimated pair category is SAME_FLANK) and 25 false splits.
Outcomes are reported; identity references are never altered.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import shutil
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

from pferi.data.core import sha256_file
from pferi.data.image_attributes import JPEG_QUALITY, MAX_LONG_SIDE, _nonnegative_int
from pferi.data.review_page import render_identity_audit_page
from pferi.io import _atomic_write_json
from pferi.mask_qa import decode_mask
from pferi.pair_scoring import PLAN_SCHEMA, SCORES_SCHEMA, _mask_texts, plan_sha256
from pferi.q1_decomposition import CATEGORIES, THRESHOLD, _prediction_map, _probabilities


ROOT = Path(__file__).resolve().parents[3]
PLAN_PATH = ROOT / "outputs/m2/pair_scoring/plan.json"
SCORES_PATH = ROOT / "outputs/m2/pair_scoring/scores.json"
PREDICTIONS_PATH = ROOT / "outputs/m2/side_estimator/predictions.json"
PREPARATION_SCHEMA = "pferi.identity_audit_preparation.1"
PACKET_SCHEMA = "pferi.identity_audit_packet.1"
ANSWERS_SCHEMA = "pferi.identity_audit_answers.1"
COLLECTED_SCHEMA = "pferi.identity_audit_collected.1"
METHOD_VERSION = "pferi.identity_audit_method.1"
SESSION_ID = "audit"
HOLDOUT_ROLE = "HOLDOUT"
SAME_IDENTITY = "SAME_IDENTITY"
DIFFERENT_IDENTITY = "DIFFERENT_IDENTITY"
FALSE_SPLIT = "FALSE_SPLIT"
FALSE_MERGE = "FALSE_MERGE"
ERROR_TYPES = (FALSE_SPLIT, FALSE_MERGE)
SAME_FLANK = "SAME_FLANK"
OTHER_CATEGORY = "OTHER_CATEGORY"
ANSWER_VALUES = ("PLAUSIBLE", "IMPLAUSIBLE", "CANNOT_TELL")
UNANSWERED = "UNANSWERED"
REFERENCE_CODES = {SAME_IDENTITY: "SAME", DIFFERENT_IDENTITY: "DIFFERENT"}
ANSWERS_KEYS = {"schema_version", "packet_id", "exported_at_ms", "items", "unanswered_item_ids"}
ANSWER_ITEM_KEYS = {"item_id", "answer", "answered_at_ms"}
SAMPLING_RULE = {
    "population": "HOLDOUT main pairs of the pair plan; diagnostic pairs are excluded",
    "false_split": "SAME_IDENTITY pair with score below the threshold",
    "false_merge": "DIFFERENT_IDENTITY pair with score at or above the threshold",
    "category": "most probable S1 pair category: argmax over SAME_FLANK, OPPOSITE_FLANK, LIMITED; first category wins ties",
    "pool_order": "ascending sha256 hex of seed:identity_audit:pair_id",
    "false_merges": "first same_flank_merge_cap SAME_FLANK false merges, then the rest of the false-merge quota "
                     "from the other categories in pool order",
    "false_splits": "first false_split_quota false splits in pool order",
    "presentation_order": "ascending sha256 hex of seed:identity_audit_order:pair_id",
    "item_id": "first 16 hex characters of sha256 hex of seed:identity_audit_item:pair_id",
}


@dataclass(frozen=True)
class AuditDesign:
    """Sampling design. The preparation uses DESIGN; tests inject smaller values."""

    seed: int = 20261112
    threshold: float = THRESHOLD
    false_merge_quota: int = 25
    same_flank_merge_cap: int = 15
    false_split_quota: int = 25


DESIGN = AuditDesign()


def _digest(design: AuditDesign, kind: str, key: str) -> str:
    return hashlib.sha256(f"{design.seed}:{kind}:{key}".encode("utf-8")).hexdigest()


def audit_candidates(plan: dict, scores_doc: dict, predictions_doc: dict,
                     design: AuditDesign = DESIGN) -> list[dict]:
    """HOLDOUT main-pair errors at the threshold, each with its most probable estimated pair category."""
    scores = {pair["pair_id"]: pair["score"] for pair in scores_doc["pairs"]}
    main = [pair for pair in plan["pairs"] if pair["role"] == HOLDOUT_ROLE]
    predictions = _prediction_map(predictions_doc)
    probabilities = _probabilities(
        [pair["image_a"] for pair in main], [pair["image_b"] for pair in main], predictions,
    )
    candidates = []
    for pair, probability in zip(main, probabilities):
        if pair["pair_id"] not in scores:
            raise ValueError(f"HOLDOUT pair {pair['pair_id']} has no score")
        score = scores[pair["pair_id"]]
        if pair["pair_class"] == SAME_IDENTITY:
            error = FALSE_SPLIT if score < design.threshold else None
        elif pair["pair_class"] == DIFFERENT_IDENTITY:
            error = FALSE_MERGE if score >= design.threshold else None
        else:
            raise ValueError(f"pair {pair['pair_id']} has unknown pair_class {pair['pair_class']!r}")
        if error is not None:
            candidates.append({
                "pair_id": pair["pair_id"], "pair_class": pair["pair_class"], "error_type": error,
                "category": CATEGORIES[int(np.argmax(probability))],
                "image_a": pair["image_a"], "image_b": pair["image_b"],
            })
    return candidates


def _tally(rows: list[dict]) -> dict:
    tally = {error: {category: 0 for category in CATEGORIES} for error in ERROR_TYPES}
    for row in rows:
        tally[row["error_type"]][row["category"]] += 1
    return tally


def sample_identity_audit(candidates: list[dict], design: AuditDesign = DESIGN) -> tuple[list[dict], dict]:
    """Seeded selection in pool order: SAME_FLANK false merges up to the cap, the rest of the false-merge quota
    from the other categories, then the first false splits. Fails when a quota cannot be met."""
    ordered = sorted(candidates, key=lambda row: _digest(design, "identity_audit", row["pair_id"]))
    merges = [row for row in ordered if row["error_type"] == FALSE_MERGE]
    splits = [row for row in ordered if row["error_type"] == FALSE_SPLIT]
    same_flank = [row for row in merges if row["category"] == SAME_FLANK][: design.same_flank_merge_cap]
    other = [row for row in merges if row["category"] != SAME_FLANK]
    fill = design.false_merge_quota - len(same_flank)
    if len(other) < fill:
        raise ValueError(f"not enough false merges outside SAME_FLANK: {len(other)} of {fill} needed")
    if len(splits) < design.false_split_quota:
        raise ValueError(f"not enough false splits: {len(splits)} of {design.false_split_quota} needed")
    selected = [*same_flank, *other[:fill], *splits[: design.false_split_quota]]
    strata = {
        "candidates": _tally(candidates),
        "selected": _tally(selected),
        "same_flank_merge_cap": design.same_flank_merge_cap,
        "false_merge_quota": design.false_merge_quota,
        "false_split_quota": design.false_split_quota,
    }
    return selected, strata


def _presentation(selected: list[dict], design: AuditDesign) -> list[dict]:
    ordered = sorted(selected, key=lambda row: _digest(design, "identity_audit_order", row["pair_id"]))
    return [{**row, "item_id": _digest(design, "identity_audit_item", row["pair_id"])[:16]} for row in ordered]


def _image_name(design: AuditDesign, item_id: str, slot: str) -> str:
    return _digest(design, "identity_audit_image", f"{item_id}:{slot}")[:16]


def _served_image(image_root: Path, entry: dict, mask_text: str, image: str) -> dict:
    """Downscaled JPEG, mask box and source digest of one planned image; fails on any mismatch with the plan."""
    raw = (image_root / entry["path"]).read_bytes()
    source_sha256 = hashlib.sha256(raw).hexdigest()
    if source_sha256 != entry["source_image_sha256"]:
        raise ValueError(f"source image of audited image {image} differs from the plan")
    with Image.open(io.BytesIO(raw)) as source:
        width, height = source.size
        rgb = source.convert("RGB")
    mask = decode_mask(mask_text)
    if mask.shape != (height, width):
        raise ValueError(f"mask canvas of audited image {image} differs from the image canvas")
    yy, xx = np.nonzero(mask)
    if xx.size == 0:
        raise ValueError(f"mask of audited image {image} is empty")
    scale = min(1.0, MAX_LONG_SIDE / max(width, height))
    if scale < 1.0:
        rgb = rgb.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    jpeg = buffer.getvalue()
    return {
        "source_image_sha256": source_sha256,
        "jpeg": jpeg,
        "jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
        "width": rgb.width,
        "height": rgb.height,
        "bbox": {
            "x0": int(xx.min()) / width, "y0": int(yy.min()) / height,
            "x1": (int(xx.max()) + 1) / width, "y1": (int(yy.max()) + 1) / height,
        },
    }


def prepare_identity_audit(output: Path, *, plan_path: Path | None = None, scores_path: Path | None = None,
                           predictions_path: Path | None = None, design: AuditDesign = DESIGN) -> dict:
    """Write the blinded audit session and the private preparation record; refuses to overwrite.

    Input paths default to the module constants, resolved at call time.
    """
    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(f"identity audit preparation already exists: {target}")
    paths = {
        "plan": Path(PLAN_PATH if plan_path is None else plan_path),
        "scores": Path(SCORES_PATH if scores_path is None else scores_path),
        "predictions": Path(PREDICTIONS_PATH if predictions_path is None else predictions_path),
    }
    start = {name: sha256_file(path) for name, path in paths.items()}
    plan = json.loads(paths["plan"].read_bytes())
    scores_doc = json.loads(paths["scores"].read_bytes())
    predictions_doc = json.loads(paths["predictions"].read_bytes())
    if plan.get("schema_version") != PLAN_SCHEMA:
        raise ValueError(f"pair plan must use schema {PLAN_SCHEMA!r}")
    if scores_doc.get("schema_version") != SCORES_SCHEMA:
        raise ValueError(f"pair scores must use schema {SCORES_SCHEMA!r}")
    if scores_doc.get("plan_sha256") != plan_sha256(plan):
        raise ValueError("pair scores were not produced from this plan")

    candidates = audit_candidates(plan, scores_doc, predictions_doc, design)
    selected, strata = sample_identity_audit(candidates, design)
    items = _presentation(selected, design)
    image_root = Path(plan["inputs"]["image_root"])
    image_ids = [image for item in items for image in (item["image_a"], item["image_b"])]
    texts = _mask_texts(plan, image_ids)
    served = {
        image: _served_image(image_root, plan["images"][image], texts[image], image) for image in image_ids
    }
    packet_id = secrets.token_hex(8)
    git_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        session = staging / "sessions" / SESSION_ID
        (session / "images").mkdir(parents=True)
        packet_items, records = [], []
        for item in items:
            pictures, image_files, source_digests, jpeg_digests = [], [], [], []
            for image, slot in ((item["image_a"], "a"), (item["image_b"], "b")):
                name = _image_name(design, item["item_id"], slot)
                view = served[image]
                (session / "images" / f"{name}.jpg").write_bytes(view["jpeg"])
                pictures.append({"image": f"images/{name}.jpg", "width": view["width"],
                                 "height": view["height"], "bbox": view["bbox"]})
                image_files.append(f"images/{name}.jpg")
                source_digests.append(view["source_image_sha256"])
                jpeg_digests.append(view["jpeg_sha256"])
            packet_items.append({
                "item_id": item["item_id"], "reference": REFERENCE_CODES[item["pair_class"]], "images": pictures,
            })
            records.append({
                "item_id": item["item_id"], "pair_id": item["pair_id"], "error_type": item["error_type"],
                "pair_class": item["pair_class"], "estimated_category": item["category"],
                "image_ids": [item["image_a"], item["image_b"]], "image_files": image_files,
                "source_image_sha256": source_digests, "served_jpeg_sha256": jpeg_digests,
            })
        packet = {"schema_version": PACKET_SCHEMA, "packet_id": packet_id, "items": packet_items}
        (session / "index.html").write_text(render_identity_audit_page(packet), encoding="utf-8", newline="")

        preparation = {
            "schema_version": PREPARATION_SCHEMA,
            "method_version": METHOD_VERSION,
            "status": "PREPARED",
            "use_status": "AUDIT_PREPARATION_NOT_OUTCOMES",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "design": asdict(design),
            "config_sha256": hashlib.sha256(json.dumps(asdict(design), sort_keys=True).encode("utf-8")).hexdigest(),
            "sampling_rule": SAMPLING_RULE,
            "strata": {"holdout_main_pairs": sum(pair["role"] == HOLDOUT_ROLE for pair in plan["pairs"]), **strata},
            "implementation_sha256": {
                "src/pferi/data/identity_audit.py": sha256_file(Path(__file__).resolve()),
                "src/pferi/data/review_page.py": sha256_file(ROOT / "src/pferi/data/review_page.py"),
            },
            "pillow_version": PILLOW_VERSION,
            "image_policy": {
                "max_long_side_px": MAX_LONG_SIDE, "resample": "LANCZOS", "format": "JPEG", "quality": JPEG_QUALITY,
            },
            "inputs": {name: {"path": str(path.resolve()), "sha256": start[name]} for name, path in paths.items()},
            "packet": {
                "packet_id": packet_id, "session_id": SESSION_ID, "page": f"sessions/{SESSION_ID}/index.html",
                "page_sha256": sha256_file(session / "index.html"), "items": len(items),
            },
            "items": records,
        }
        if {name: sha256_file(path) for name, path in paths.items()} != start:
            raise ValueError("audit inputs changed during preparation")
        (staging / "private").mkdir()
        _atomic_write_json(preparation, staging / "private" / "preparation.json")
        if target.exists():
            raise FileExistsError(f"identity audit preparation appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return preparation


def _answer_records(payload: Any, packet_id: str, universe: set[str],
                    ) -> tuple[list[tuple[str, str, int]], list[str]]:
    if not isinstance(payload, dict) or set(payload) != ANSWERS_KEYS:
        raise ValueError("answers file keys are unsupported")
    if payload["schema_version"] != ANSWERS_SCHEMA:
        raise ValueError(f"answers must use schema {ANSWERS_SCHEMA!r}")
    if payload["packet_id"] != packet_id:
        raise ValueError("answers packet is not part of this preparation")
    _nonnegative_int(payload["exported_at_ms"], "exported_at_ms")
    if not isinstance(payload["items"], list) or not isinstance(payload["unanswered_item_ids"], list):
        raise ValueError("answers item lists are malformed")
    complete, seen = [], set()
    for entry in payload["items"]:
        if not isinstance(entry, dict) or set(entry) != ANSWER_ITEM_KEYS:
            raise ValueError("answer item keys are unsupported")
        item_id = entry["item_id"]
        if not isinstance(item_id, str) or item_id not in universe:
            raise ValueError("answers contain an item outside their packet")
        if item_id in seen:
            raise ValueError(f"answers duplicate item {item_id} within one export")
        seen.add(item_id)
        if entry["answer"] not in ANSWER_VALUES:
            raise ValueError("answer value is outside the protocol vocabulary")
        complete.append((item_id, entry["answer"], _nonnegative_int(entry["answered_at_ms"], "answered_at_ms")))
    unanswered = payload["unanswered_item_ids"]
    if any(not isinstance(item_id, str) for item_id in unanswered) or len(set(unanswered)) != len(unanswered):
        raise ValueError("unanswered item list is malformed")
    if seen | set(unanswered) != universe or seen & set(unanswered):
        raise ValueError("answers must list every packet item exactly once as answered or unanswered")
    return complete, unanswered


def collect_identity_audit(folder: Path, answers: list[Path], output: Path) -> dict:
    """Validate exported answers against the preparation and write one fresh audit record."""
    root = Path(folder).resolve()
    private = root / "private"
    preparation_bytes = (private / "preparation.json").read_bytes()
    preparation = json.loads(preparation_bytes)
    if preparation.get("schema_version") != PREPARATION_SCHEMA or preparation.get("status") != "PREPARED":
        raise ValueError("identity audit preparation schema or status is unsupported")
    target = Path(output).resolve()
    if private not in target.parents:
        raise ValueError("collection output must be a fresh directory inside folder/private")
    if target.exists():
        raise FileExistsError(f"collection output already exists: {target}")
    if not answers:
        raise ValueError("at least one answers file is required")

    packet_id = preparation["packet"]["packet_id"]
    universe = {item["item_id"] for item in preparation["items"]}
    records: dict[str, list[tuple[int, str]]] = defaultdict(list)
    receipts = []
    for path in answers:
        raw = Path(path).read_bytes()
        complete, unanswered = _answer_records(json.loads(raw), packet_id, universe)
        for item_id, answer, answered_at in complete:
            records[item_id].append((answered_at, answer))
        receipts.append({
            "file": Path(path).name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "complete_items": len(complete),
            "unanswered_items": len(unanswered),
        })

    chosen: dict[str, tuple[int, str]] = {}
    superseded = 0
    conflicting = 0
    for item_id, group in records.items():
        latest = max(answered_at for answered_at, _ in group)
        latest_answers = {answer for answered_at, answer in group if answered_at == latest}
        if len(latest_answers) > 1:
            raise ValueError(f"conflicting answers for item {item_id} share the latest timestamp")
        chosen[item_id] = (latest, latest_answers.pop())
        superseded += len(group) - 1
        conflicting += len({answer for _, answer in group}) > 1

    items = []
    for item in preparation["items"]:
        choice = chosen.get(item["item_id"])
        items.append({
            "item_id": item["item_id"],
            "pair_id": item["pair_id"],
            "error_type": item["error_type"],
            "pair_class": item["pair_class"],
            "estimated_category": item["estimated_category"],
            "answer": None if choice is None else choice[1],
            "answered_at_ms": None if choice is None else choice[0],
        })
    counts = {
        error: {group: dict.fromkeys((*ANSWER_VALUES, UNANSWERED), 0) for group in (SAME_FLANK, OTHER_CATEGORY)}
        for error in ERROR_TYPES
    }
    for item in items:
        group = SAME_FLANK if item["estimated_category"] == SAME_FLANK else OTHER_CATEGORY
        counts[item["error_type"]][group][UNANSWERED if item["answer"] is None else item["answer"]] += 1
    collected = {
        "schema_version": COLLECTED_SCHEMA,
        "preparation_sha256": hashlib.sha256(preparation_bytes).hexdigest(),
        "packet_id": packet_id,
        "reference_policy": "IDENTITY_REFERENCES_UNCHANGED",
        "answers": receipts,
        "items": items,
        "counts": counts,
        "unanswered_item_ids": [item["item_id"] for item in items if item["answer"] is None],
        "superseded_duplicate_records": superseded,
        "conflicting_items": conflicting,
    }
    target.mkdir()
    _atomic_write_json(collected, target / "audit.json")
    return collected
