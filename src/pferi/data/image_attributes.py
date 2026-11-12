"""Prepare and collect blinded human image-attribute labels for the pair-level evidence gate."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

from pferi.data.core import image_id, sha256_file, source_path
from pferi.data.review_materials import SOURCES
from pferi.data.review_page import render_image_attribute_page
from pferi.io import _atomic_write_json
from pferi.mask_qa import decode_mask


ROOT = Path(__file__).resolve().parents[3]
PLAN_PATH = ROOT / "outputs/m2/risk_preparation/scores/plan.json"
PROVIDER_PATH = ROOT / "local_data/czechlynx/czechlynx_real.csv"
PLAN_SCHEMA = "pferi.risk_pair_plan.1"
PREPARATION_SCHEMA = "pferi.image_attributes_preparation.1"
PACKET_SCHEMA = "pferi.image_attributes_packet.1"
ANSWERS_SCHEMA = "pferi.image_attributes_answers.1"
LABELS_SCHEMA = "pferi.image_attributes_labels.1"
METHOD_VERSION = "pferi.image_attributes_materials.1"
PROTOCOL_VERSION = "pferi.image_attribute_protocol.1"
FIELD_VALUES = {
    "side": ("LEFT", "RIGHT", "FRONT", "REAR", "OTHER", "UNKNOWN"),
    "visibility": ("MOST", "PARTIAL", "MINIMAL", "UNKNOWN"),
    "flank": ("YES", "NO", "UNKNOWN"),
}
ANSWER_ITEM_KEYS = {"item_id", "side", "visibility", "flank", "answered_at_ms"}
ANSWERS_KEYS = {"schema_version", "packet_id", "session_id", "exported_at_ms", "items", "unanswered_item_ids"}
PROVIDER_COLUMNS = {"source", "unique_name", "path", "encounter", "mask", "pose"}
TEST_ROLE, TRAIN_ROLE = "TEST", "TRAIN"
TEST_GROUP_ROLE, TRAIN_GROUP_ROLE = "TUNE", "FIT"
STOP_WINDOW = 200
STOP_THRESHOLD = 0.40
MAX_LONG_SIDE = 1024
JPEG_QUALITY = 85


@dataclass(frozen=True)
class Design:
    """Sampling design. The preparation uses DESIGN; tests inject smaller values."""

    seed: int = 20261111
    test_size: int = 400
    train_size: int = 600
    retest_size: int = 40
    session_count: int = 4
    test_group_cap: int = 12
    train_group_cap: int = 10


DESIGN = Design()


def _digest(design: Design, kind: str, image: str) -> str:
    return hashlib.sha256(f"{design.seed}:{kind}:{image}".encode("utf-8")).hexdigest()[:16]


def _input_hashes(plan_path: Path, provider_path: Path) -> dict[str, str]:
    return {"risk_plan": sha256_file(plan_path), "provider_table": sha256_file(provider_path)}


def _nonnegative_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _split_evenly(total: int, sources: tuple[str, ...]) -> dict[str, int]:
    base, extra = divmod(total, len(sources))
    return {source: base + (1 if index < extra else 0) for index, source in enumerate(sources)}


# Frame construction from the bound provider table and risk plan.

def _read_provider(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = PROVIDER_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"provider table is missing columns: {sorted(missing)}")
        rows = list(reader)
    paths = [source_path(row["path"]) for row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("provider table contains duplicated image paths")
    if len({image_id(path) for path in paths}) != len(paths):
        raise ValueError("provider table contains duplicated image identifiers")
    return rows


def _has_pose(text: str) -> bool:
    if not text.strip():
        return False
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("provider pose must be a JSON object")
    return bool(payload)


def _frame_row(record: dict[str, str], group_id: str, roles: dict[str, str],
               image_root: Path) -> tuple[dict | None, str | None]:
    """Return an admissible frame row, or the reason the provider row is excluded."""
    if group_id not in roles:
        return None, "outside_group_roles"
    path = source_path(record["path"])
    image_file = image_root / path
    if not image_file.is_file():
        return None, "image_missing"
    try:
        mask = decode_mask(record["mask"])
    except ValueError:
        return None, "mask_invalid"
    if not mask.any():
        return None, "mask_empty"
    with Image.open(image_file) as image:
        width, height = image.size
    if mask.shape != (height, width):
        return None, "mask_canvas_mismatch"
    yy, xx = np.nonzero(mask)
    return {
        "image_id": image_id(path),
        "source": record["source"],
        "source_path": path,
        "group_id": group_id,
        "group_role": roles[group_id],
        "encounter_id": record["encounter"],
        "individual_id": record["unique_name"],
        "has_pose": _has_pose(record["pose"]),
        "bbox_xyxy_exclusive": [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1],
        "native_size": [width, height],
        "mask_sha256": hashlib.sha256(record["mask"].encode("utf-8")).hexdigest(),
    }, None


def _check_nominated(entry: dict, row: dict) -> None:
    expected = {
        "source_path": row["source_path"], "source": row["source"], "encounter_id": row["encounter_id"],
        "individual_id": row["individual_id"], "role": row["group_role"],
    }
    for key, value in expected.items():
        if entry.get(key) != value:
            raise ValueError(f"nominated image {row['image_id']} differs from the provider table at {key}")


def _frame(plan: dict, provider_rows: list[dict[str, str]], image_root: Path) -> tuple[list[dict], dict]:
    """Admit provider rows to the frame. Nominated images keep the risk plan's group; others use rg_<unique_name>."""
    roles = plan["group_roles"]
    nominated = plan["images"]
    rows: list[dict] = []
    excluded: dict[str, Counter] = defaultdict(Counter)
    for record in provider_rows:
        image = image_id(source_path(record["path"]))
        entry = nominated.get(image)
        group_id = entry["group_id"] if entry is not None else f"rg_{record['unique_name']}"
        row, reason = _frame_row(record, group_id, roles, image_root)
        if row is None:
            if entry is not None:
                raise ValueError(f"nominated image {image} is not admissible: {reason}")
            excluded[record["source"]][reason] += 1
            continue
        if entry is not None:
            _check_nominated(entry, row)
            row = {**row, "nominated": True, "plan_source_image_sha256": entry["source_image_sha256"],
                   "group_source": "RISK_PLAN_NOMINATION"}
        else:
            row = {**row, "nominated": False, "plan_source_image_sha256": None, "group_source": "UNIQUE_NAME"}
        rows.append(row)
    if {row["image_id"] for row in rows if row["nominated"]} != set(nominated):
        raise ValueError("nominated images are missing from the provider frame")
    admissible: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        admissible[row["group_role"]][row["source"]] += 1
    summary = {
        "nominated_group_differs_from_unique_name": sum(
            row["group_id"] != f"rg_{row['individual_id']}" for row in rows if row["nominated"]
        ),
        "admissible": {role: dict(sorted(counts.items())) for role, counts in sorted(admissible.items())},
        "excluded_by_source": {source: dict(sorted(counts.items())) for source, counts in sorted(excluded.items())},
    }
    return rows, summary


# Pure selection and session assignment.

def _take_first(items: list[dict], quota: int, accept, commit) -> list[dict]:
    """Take admissible images in their seeded order until the quota is met."""
    picked: list[dict] = []
    for row in items:
        if len(picked) == quota:
            break
        if accept(row):
            commit(row)
            picked.append(row)
    return picked


def _select_role(rows: list[dict], *, role: str, group_role: str, size: int, group_cap: int,
                 design: Design) -> tuple[list[dict], dict]:
    rng = random.Random(f"{design.seed}:{role}")
    nominated = sorted((row for row in rows if row["nominated"] and row["group_role"] == group_role),
                       key=lambda row: row["image_id"])
    group_counts: Counter = Counter(row["group_id"] for row in nominated)
    if any(count > group_cap for count in group_counts.values()):
        raise ValueError(f"{role} nominated images exceed the per-group cap")
    fill_target = size - len(nominated)
    if fill_target < 0:
        raise ValueError(f"{role} nominated images exceed the {role} size")
    encounters: set[tuple[str, str]] = set()

    def accept(row: dict) -> bool:
        return group_counts[row["group_id"]] < group_cap and (row["group_id"], row["encounter_id"]) not in encounters

    def commit(row: dict) -> None:
        group_counts[row["group_id"]] += 1
        encounters.add((row["group_id"], row["encounter_id"]))

    pool = [row for row in rows if row["group_role"] == group_role and not row["nominated"]]
    quotas = _split_evenly(fill_target, SOURCES)
    selected = list(nominated)
    by_source: dict[str, dict[str, int]] = {}
    for source in SOURCES:
        candidates = sorted((row for row in pool if row["source"] == source), key=lambda row: row["image_id"])
        # TEST keeps the natural pose share of its source, so accuracy describes the frame; TRAIN fill
        # uses only images without pose, which have no weak side label.
        eligible = candidates if role == TEST_ROLE else [row for row in candidates if not row["has_pose"]]
        rng.shuffle(eligible)
        quota = quotas[source]
        chosen = _take_first(eligible, quota, accept, commit)
        if len(chosen) < quota:
            raise ValueError(f"{role} cannot meet the {source} quota: {len(chosen)} of {quota} admissible images")
        without_pose = sum(not row["has_pose"] for row in chosen)
        by_source[source] = {
            "quota": quota,
            "nominated": sum(row["source"] == source for row in nominated),
            "fill_without_pose": without_pose,
            "fill_with_pose": quota - without_pose,
        }
        selected.extend(chosen)
    fill_without_pose = sum(counts["fill_without_pose"] for counts in by_source.values())
    summary = {
        "size": size,
        "nominated": len(nominated),
        "fill": fill_target,
        "group_cap": group_cap,
        "fill_without_pose": fill_without_pose,
        "by_source": by_source,
        "pose_rule": "NATURAL_SOURCE_SHARE" if role == TEST_ROLE else "WITHOUT_POSE_ONLY",
    }
    return [{**row, "role": role} for row in selected], summary


def select_frame_items(rows: list[dict], design: Design = DESIGN) -> dict:
    """Select first-pass TEST images from TUNE groups and TRAIN images from FIT groups."""
    if any(row["nominated"] and row["group_role"] not in (TEST_GROUP_ROLE, TRAIN_GROUP_ROLE) for row in rows):
        raise ValueError("nominated images must belong to TUNE or FIT groups")
    test, test_summary = _select_role(
        rows, role=TEST_ROLE, group_role=TEST_GROUP_ROLE, size=design.test_size,
        group_cap=design.test_group_cap, design=design,
    )
    train, train_summary = _select_role(
        rows, role=TRAIN_ROLE, group_role=TRAIN_GROUP_ROLE, size=design.train_size,
        group_cap=design.train_group_cap, design=design,
    )
    if {row["individual_id"] for row in test} & {row["individual_id"] for row in train}:
        raise ValueError("an individual appears in both TEST and TRAIN")
    return {"test": test, "train": train, "summary": {TEST_ROLE: test_summary, TRAIN_ROLE: train_summary}}


def assign_sessions(test: list[dict], train: list[dict], design: Design = DESIGN) -> list[list[dict]]:
    """Interleave first-pass items into sessions; repeat earlier TEST items in the last session."""
    count = design.session_count
    if len(test) % count or len(train) % count:
        raise ValueError("TEST and TRAIN sizes must divide evenly across sessions")
    rng = random.Random(f"{design.seed}:sessions")
    test = sorted(test, key=lambda row: row["image_id"])
    rng.shuffle(test)
    train = sorted(train, key=lambda row: row["image_id"])
    rng.shuffle(train)
    per_test, per_train = len(test) // count, len(train) // count
    sessions = []
    for number in range(1, count + 1):
        block = [*test[(number - 1) * per_test:number * per_test], *train[(number - 1) * per_train:number * per_train]]
        rng.shuffle(block)
        sessions.append([
            {**row, "item_id": _digest(design, "item", row["image_id"]), "session": f"session_{number}",
             "retest": False, "first_session": None}
            for row in block
        ])
    pool = sorted(
        (row for block in sessions[:-1] for row in block if row["role"] == TEST_ROLE),
        key=lambda row: row["image_id"],
    )
    if len(pool) < design.retest_size:
        raise ValueError("not enough TEST items from earlier sessions for the retest sample")
    repeats = [
        {**row, "item_id": _digest(design, "retest", row["image_id"]), "session": f"session_{count}",
         "retest": True, "first_session": row["session"]}
        for row in rng.sample(pool, design.retest_size)
    ]
    final = sessions[-1]
    total = len(final) + design.retest_size
    retest_slots = set(rng.sample(range(total), design.retest_size))
    repeat_iter, first_iter = iter(repeats), iter(final)
    sessions[-1] = [next(repeat_iter) if index in retest_slots else next(first_iter) for index in range(total)]
    for block in sessions:
        for position, row in enumerate(block):
            row["position"] = position
    return sessions


# Image derivation and packet construction.

def _derive_image(row: dict, image_root: Path) -> dict:
    raw = (image_root / row["source_path"]).read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    if row["nominated"] and source_sha != row["plan_source_image_sha256"]:
        raise ValueError(f"nominated image changed since the risk plan: {row['image_id']}")
    with Image.open(io.BytesIO(raw)) as source:
        native_size = list(source.size)
        rgb = source.convert("RGB")
    if native_size != row["native_size"]:
        raise ValueError(f"image size changed since the frame was built: {row['image_id']}")
    width, height = rgb.size
    scale = min(1.0, MAX_LONG_SIDE / max(width, height))
    if scale < 1.0:
        rgb = rgb.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    jpeg = buffer.getvalue()
    return {
        "source_image_sha256": source_sha,
        "jpeg": jpeg,
        "jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
        "width": rgb.size[0],
        "height": rgb.size[1],
    }


def _packet(session_id: str, packet_id: str, entries: list[dict], derived: dict[str, dict]) -> dict:
    items = []
    for entry in entries:
        image = derived[entry["image_id"]]
        x0, y0, x1, y1 = entry["bbox_xyxy_exclusive"]
        width, height = entry["native_size"]
        items.append({
            "item_id": entry["item_id"],
            "image": f"images/{entry['item_id']}.jpg",
            "width": image["width"],
            "height": image["height"],
            "bbox": {"x0": x0 / width, "y0": y0 / height, "x1": x1 / width, "y1": y1 / height},
        })
    return {"schema_version": PACKET_SCHEMA, "packet_id": packet_id, "session_id": session_id, "items": items}


def prepare_image_attributes(output: Path, *, plan_path: Path = PLAN_PATH,
                             provider_path: Path = PROVIDER_PATH, design: Design = DESIGN) -> dict:
    """Write blinded labelling sessions and the private preparation record; refuses to overwrite."""
    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(f"image-attribute preparation already exists: {target}")
    start = _input_hashes(plan_path, provider_path)
    plan = json.loads(Path(plan_path).read_bytes())
    if plan.get("schema_version") != PLAN_SCHEMA:
        raise ValueError(f"risk plan must use schema {PLAN_SCHEMA!r}")
    if plan["input_manifest"]["metadata_csv"]["sha256"] != start["provider_table"]:
        raise ValueError("provider table differs from the sha256 bound by the risk plan")
    image_root = Path(plan["image_root"])
    frame, frame_summary = _frame(plan, _read_provider(Path(provider_path)), image_root)
    selection = select_frame_items(frame, design)
    sessions = assign_sessions(selection["test"], selection["train"], design)
    derived: dict[str, dict] = {}
    for block in sessions:
        for entry in block:
            if entry["image_id"] not in derived:
                derived[entry["image_id"]] = _derive_image(entry, image_root)

    git_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        session_records = []
        for number, block in enumerate(sessions, start=1):
            session_id = f"session_{number}"
            packet_id = secrets.token_hex(8)
            folder = staging / "sessions" / session_id
            (folder / "images").mkdir(parents=True)
            html = render_image_attribute_page(_packet(session_id, packet_id, block, derived))
            (folder / "index.html").write_text(html, encoding="utf-8", newline="")
            for entry in block:
                (folder / "images" / f"{entry['item_id']}.jpg").write_bytes(derived[entry["image_id"]]["jpeg"])
            session_records.append({
                "session_id": session_id,
                "packet_id": packet_id,
                "page": f"sessions/{session_id}/index.html",
                "page_sha256": sha256_file(folder / "index.html"),
                "items": len(block),
                "first_pass": {
                    role: sum(entry["role"] == role and not entry["retest"] for entry in block)
                    for role in (TEST_ROLE, TRAIN_ROLE)
                },
                "retest": sum(entry["retest"] for entry in block),
            })
        items = [
            {
                "item_id": entry["item_id"],
                "image_id": entry["image_id"],
                "role": entry["role"],
                "retest": entry["retest"],
                "group": entry["group_id"],
                "group_role": entry["group_role"],
                "group_source": entry["group_source"],
                "source": entry["source"],
                "has_pose": entry["has_pose"],
                "session": entry["session"],
                "position": entry["position"],
                "first_session": entry["first_session"],
                "bbox_xyxy_exclusive": entry["bbox_xyxy_exclusive"],
                "native_size": entry["native_size"],
                "mask_sha256": entry["mask_sha256"],
                "source_image_sha256": derived[entry["image_id"]]["source_image_sha256"],
                "jpeg_sha256": derived[entry["image_id"]]["jpeg_sha256"],
            }
            for block in sessions for entry in block
        ]
        preparation = {
            "schema_version": PREPARATION_SCHEMA,
            "method_version": METHOD_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "design": asdict(design),
            "protocol": {
                "version": PROTOCOL_VERSION,
                "fields": {field: list(values) for field, values in FIELD_VALUES.items()},
                "stop_rule": {"window": STOP_WINDOW, "threshold": STOP_THRESHOLD},
            },
            "implementation_sha256": {
                "src/pferi/data/image_attributes.py": sha256_file(Path(__file__).resolve()),
                "src/pferi/data/review_page.py": sha256_file(ROOT / "src/pferi/data/review_page.py"),
            },
            "pillow_version": PILLOW_VERSION,
            "image_policy": {
                "max_long_side_px": MAX_LONG_SIDE, "resample": "LANCZOS", "format": "JPEG", "quality": JPEG_QUALITY,
            },
            "inputs": {
                "risk_plan": {"path": str(Path(plan_path).resolve()), "sha256": start["risk_plan"]},
                "provider_table": {"path": str(Path(provider_path).resolve()), "sha256": start["provider_table"]},
            },
            "frame": frame_summary,
            "selection": selection["summary"],
            "sessions": session_records,
            "items": items,
            "status": "PREPARED",
            "use_status": "HUMAN_LABELING_PREPARATION_NOT_LABELS",
        }
        if _input_hashes(plan_path, provider_path) != start:
            raise ValueError("risk plan or provider table changed during preparation")
        (staging / "private").mkdir()
        _atomic_write_json(preparation, staging / "private" / "preparation.json")
        if target.exists():
            raise FileExistsError(f"image-attribute preparation appeared during preparation: {target}")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return preparation


# Collection of exported answers.

def _answer_records(payload: Any, packet_session: dict[str, str], session_items: dict[str, set[str]],
                    ) -> tuple[str, list[tuple[str, tuple[str, str, str], int]], list[str]]:
    if not isinstance(payload, dict) or set(payload) != ANSWERS_KEYS:
        raise ValueError("answers file keys are unsupported")
    if payload["schema_version"] != ANSWERS_SCHEMA:
        raise ValueError(f"answers must use schema {ANSWERS_SCHEMA!r}")
    packet_id = payload["packet_id"]
    if packet_id not in packet_session:
        raise ValueError("answers packet is not part of this preparation")
    session_id = packet_session[packet_id]
    if payload["session_id"] != session_id:
        raise ValueError("answers session does not match its packet")
    _nonnegative_int(payload["exported_at_ms"], "exported_at_ms")
    if not isinstance(payload["items"], list) or not isinstance(payload["unanswered_item_ids"], list):
        raise ValueError("answers item lists are malformed")
    universe = session_items[session_id]
    complete: list[tuple[str, tuple[str, str, str], int]] = []
    seen: set[str] = set()
    for entry in payload["items"]:
        if not isinstance(entry, dict) or set(entry) != ANSWER_ITEM_KEYS:
            raise ValueError("answer item keys are unsupported")
        item_id = entry["item_id"]
        if not isinstance(item_id, str) or item_id not in universe:
            raise ValueError("answers contain an item outside their packet")
        if item_id in seen:
            raise ValueError(f"answers duplicate item {item_id} within one export")
        seen.add(item_id)
        for field, allowed in FIELD_VALUES.items():
            if entry[field] not in allowed:
                raise ValueError(f"{field} value is outside the protocol vocabulary")
        complete.append((
            item_id,
            (entry["side"], entry["visibility"], entry["flank"]),
            _nonnegative_int(entry["answered_at_ms"], "answered_at_ms"),
        ))
    unanswered = payload["unanswered_item_ids"]
    if any(not isinstance(item_id, str) for item_id in unanswered) or len(set(unanswered)) != len(unanswered):
        raise ValueError("unanswered item list is malformed")
    if seen | set(unanswered) != universe or seen & set(unanswered):
        raise ValueError("answers must list every packet item exactly once as answered or unanswered")
    return packet_id, complete, unanswered


def _cohen_kappa(first: list[str], second: list[str], categories: tuple[str, ...]) -> float | None:
    count = len(first)
    if count == 0:
        return None
    observed = Fraction(sum(a == b for a, b in zip(first, second)), count)
    expected = sum(Fraction(first.count(c), count) * Fraction(second.count(c), count) for c in categories)
    if expected == 1:
        return None
    return float((observed - expected) / (1 - expected))


def _stop_rule(test_items: list[dict], labels: dict[str, dict]) -> dict:
    """Share of UNKNOWN side among answered items in the first TEST window, in presentation order."""
    window = test_items[:STOP_WINDOW]
    sides = [labels[item["image_id"]]["side"] for item in window if item["image_id"] in labels]
    unknown = sides.count("UNKNOWN")
    fraction = unknown / len(sides) if sides else None
    return {
        "window_items": len(window),
        "answered_in_window": len(sides),
        "unknown_side_in_window": unknown,
        "unknown_side_fraction": fraction,
        "threshold": STOP_THRESHOLD,
        "taxonomy_revision_required": None if fraction is None else fraction > STOP_THRESHOLD,
    }


def _coverage(items: list[dict], chosen: dict[str, Any]) -> dict:
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"items": 0, "answered": 0})
    for item in items:
        by_source[item["source"]]["items"] += 1
        by_source[item["source"]]["answered"] += item["item_id"] in chosen
    return {
        "items": len(items),
        "answered": sum(item["item_id"] in chosen for item in items),
        "by_source": {source: dict(by_source[source]) for source in sorted(by_source)},
    }


def collect_image_attributes(folder: Path, answers: list[Path], output: Path) -> dict:
    """Validate exported answers against the preparation and write one fresh labels record."""
    root = Path(folder).resolve()
    private = root / "private"
    preparation_bytes = (private / "preparation.json").read_bytes()
    preparation = json.loads(preparation_bytes)
    if preparation.get("schema_version") != PREPARATION_SCHEMA or preparation.get("status") != "PREPARED":
        raise ValueError("image-attribute preparation schema or status is unsupported")
    target = Path(output).resolve()
    if private not in target.parents:
        raise ValueError("collection output must be a fresh directory inside folder/private")
    if target.exists():
        raise FileExistsError(f"collection output already exists: {target}")
    if not answers:
        raise ValueError("at least one answers file is required")

    packet_session = {session["packet_id"]: session["session_id"] for session in preparation["sessions"]}
    session_items: dict[str, set[str]] = defaultdict(set)
    for item in preparation["items"]:
        session_items[item["session"]].add(item["item_id"])
    records: dict[str, list[tuple[int, tuple[str, str, str]]]] = defaultdict(list)
    receipts = []
    for path in answers:
        raw = Path(path).read_bytes()
        packet_id, complete, unanswered = _answer_records(json.loads(raw), packet_session, session_items)
        for item_id, values, answered_at in complete:
            records[item_id].append((answered_at, values))
        receipts.append({
            "file": Path(path).name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "packet_id": packet_id,
            "complete_items": len(complete),
            "unanswered_items": len(unanswered),
        })

    chosen: dict[str, tuple[int, tuple[str, str, str]]] = {}
    duplicate_records = 0
    conflicting_items = 0
    for item_id, group in records.items():
        latest = max(answered_at for answered_at, _ in group)
        latest_values = {values for answered_at, values in group if answered_at == latest}
        if len(latest_values) > 1:
            raise ValueError(f"conflicting answers for item {item_id} share the latest timestamp")
        chosen[item_id] = (latest, latest_values.pop())
        duplicate_records += len(group) - 1
        conflicting_items += len({values for _, values in group}) > 1

    ordered = sorted(
        preparation["items"],
        key=lambda item: (int(item["session"].rsplit("_", 1)[1]), item["position"]),
    )
    labels: dict[str, dict] = {}
    retest_labels: dict[str, dict] = {}
    unanswered_ids: list[str] = []
    for item in ordered:
        choice = chosen.get(item["item_id"])
        if choice is None:
            unanswered_ids.append(item["item_id"])
            continue
        answered_at, (side, visibility, flank) = choice
        record = {
            "side": side,
            "visibility": visibility,
            "flank": flank,
            "item_id": item["item_id"],
            "role": item["role"],
            "session": item["session"],
            "answered_at_ms": answered_at,
            "label_source": "HUMAN_REFERENCE",
            "protocol_version": PROTOCOL_VERSION,
        }
        (retest_labels if item["retest"] else labels)[item["image_id"]] = record

    first_pass = [item for item in ordered if not item["retest"]]
    coverage = {
        role: _coverage([item for item in first_pass if item["role"] == role], chosen)
        for role in (TEST_ROLE, TRAIN_ROLE)
    }
    coverage["RETEST"] = _coverage([item for item in ordered if item["retest"]], chosen)
    value_counts = {field: {value: 0 for value in values} for field, values in FIELD_VALUES.items()}
    for label in labels.values():
        for field in FIELD_VALUES:
            value_counts[field][label[field]] += 1
    pairs = [(labels[image], retest_labels[image]) for image in retest_labels if image in labels]
    first_sides = [pair[0]["side"] for pair in pairs]
    second_sides = [pair[1]["side"] for pair in pairs]
    intra_rater = {
        "pairs": len(pairs),
        "side_exact_agreement": (
            sum(a == b for a, b in zip(first_sides, second_sides)) / len(pairs) if pairs else None
        ),
        "side_cohens_kappa": _cohen_kappa(first_sides, second_sides, FIELD_VALUES["side"]),
    }
    labels_document = {
        "schema_version": LABELS_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "label_source": "HUMAN_REFERENCE",
        "preparation_sha256": hashlib.sha256(preparation_bytes).hexdigest(),
        "answers": receipts,
        "labels": labels,
        "retest_labels": retest_labels,
        "unanswered_item_ids": unanswered_ids,
        "coverage": coverage,
        "value_counts": value_counts,
        "unknown_counts": {field: value_counts[field]["UNKNOWN"] for field in FIELD_VALUES},
        "superseded_duplicate_records": duplicate_records,
        "conflicting_items": conflicting_items,
        "intra_rater_retest": intra_rater,
        "stop_rule": _stop_rule([item for item in first_pass if item["role"] == TEST_ROLE], labels),
    }
    target.mkdir()
    _atomic_write_json(labels_document, target / "labels.json")
    return labels_document
