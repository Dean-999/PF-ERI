from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pytest import approx

import pferi.data.identity_audit as identity_audit
from pferi.data.core import SOURCES, sha256_file
from pferi.data.identity_audit import (
    DESIGN, AuditDesign, audit_candidates, collect_identity_audit, prepare_identity_audit, sample_identity_audit,
)
from pferi.data.review_page import render_identity_audit_page
from pferi.pair_scoring import PLAN_SCHEMA, SCORES_SCHEMA, plan_sha256
from pferi.q1_decomposition import THRESHOLD
from pferi.side_estimator import PREDICTIONS_SCHEMA


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261112
SIDES = ("LEFT", "RIGHT", "FRONT", "REAR", "OTHER")
SAME = "SAME_IDENTITY"
DIFFERENT = "DIFFERENT_IDENTITY"
SAME_FLANK = "SAME_FLANK"
OPPOSITE = "OPPOSITE_FLANK"
LIMITED = "LIMITED"
MERGE_SCORE = 0.7654321
SPLIT_SCORE = 0.1234567
CORRECT_SAME_SCORE = 0.8123456
CORRECT_DIFFERENT_SCORE = 0.0345678


def _mask_json(mask: np.ndarray) -> str:
    """COCO uncompressed RLE in column-major order, as decode_mask expects."""
    flat = mask.flatten(order="F").astype(np.int8)
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    counts = np.diff(bounds)
    if flat[0]:
        counts = np.concatenate(([0], counts))
    return json.dumps({"size": list(mask.shape), "counts": [int(count) for count in counts]})


def _png(width: int, height: int, value: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (value % 256, 90, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


def _standard_pairs() -> list[tuple]:
    """(role, pair_class, side of image a, side of image b, score) at the frozen threshold.

    HOLDOUT: 20 SAME_FLANK false merges, 12 OPPOSITE and 2 LIMITED false merges (one scores exactly at the
    threshold), 30 false splits, one same-identity pair at the threshold (not a split), and correct pairs.
    TUNE and FIT errors must be excluded from the audit.
    """
    return [
        *[("HOLDOUT", DIFFERENT, "LEFT", "LEFT", MERGE_SCORE) for _ in range(20)],
        *[("HOLDOUT", DIFFERENT, "LEFT", "RIGHT", MERGE_SCORE) for _ in range(12)],
        ("HOLDOUT", DIFFERENT, "LEFT", "FRONT", MERGE_SCORE),
        ("HOLDOUT", DIFFERENT, "RIGHT", "FRONT", THRESHOLD),
        *[("HOLDOUT", SAME, "LEFT", "RIGHT", SPLIT_SCORE) for _ in range(30)],
        ("HOLDOUT", SAME, "LEFT", "RIGHT", THRESHOLD),
        *[("HOLDOUT", SAME, "LEFT", "LEFT", CORRECT_SAME_SCORE) for _ in range(5)],
        *[("HOLDOUT", DIFFERENT, "FRONT", "FRONT", CORRECT_DIFFERENT_SCORE) for _ in range(5)],
        *[("TUNE", DIFFERENT, "LEFT", "LEFT", MERGE_SCORE) for _ in range(10)],
        *[("FIT", SAME, "LEFT", "RIGHT", SPLIT_SCORE) for _ in range(10)],
    ]


def _make_world(root: Path, pair_specs: list[tuple]) -> dict:
    """Synthetic pair plan, scores, S1 predictions and images bound by sha256, as the real inputs are."""
    image_root = root / "images"
    rows, images, pairs, scores, predictions = [], {}, [], [], []
    for number, (role, pair_class, side_a, side_b, score) in enumerate(pair_specs):
        pair_id = f"{role}_{number:03d}"
        identity_a = f"animal_{number:03d}_a"
        identity_b = identity_a if pair_class == SAME else f"animal_{number:03d}_b"
        endpoints = []
        for slot, identity, side in (("a", identity_a, side_a), ("b", identity_b, side_b)):
            image_id = f"frame_{number:03d}_{slot}"
            width, height = (1600, 900) if number % 10 == 0 else (64, 48)
            relative = f"CzechLynx/{SOURCES[0]}/{identity}/{image_id}.png"
            raw = _png(width, height, number)
            (image_root / relative).parent.mkdir(parents=True, exist_ok=True)
            (image_root / relative).write_bytes(raw)
            mask = np.zeros((height, width), dtype=bool)
            mask[height // 5:height // 2, width // 4:width // 2] = True
            mask_text = _mask_json(mask)
            rows.append({"path": relative, "source": SOURCES[0], "unique_name": identity,
                         "encounter": f"e{number}", "trap_id": f"{SOURCES[0]}-{number}", "mask": mask_text})
            images[image_id] = {
                "identity": identity, "trap_id": f"{SOURCES[0]}-{number}", "path": relative, "source": SOURCES[0],
                "encounter": f"e{number}", "role": role, "source_image_sha256": hashlib.sha256(raw).hexdigest(),
                "mask_sha256": hashlib.sha256(mask_text.encode("utf-8")).hexdigest(),
                "representative": True, "nominated": False, "labelled": False, "recorded_use": False,
            }
            probabilities = {name: float(name == side) for name in SIDES}
            predictions.append({"image_id": image_id, "flank_yes_probability": float(side in ("LEFT", "RIGHT")),
                                "side_probabilities": probabilities})
            endpoints.append(image_id)
        pairs.append({"pair_id": pair_id, "role": role, "pair_class": pair_class, "stratum": SOURCES[0],
                      "identity_a": identity_a, "identity_b": identity_b,
                      "image_a": endpoints[0], "image_b": endpoints[1]})
        scores.append({"pair_id": pair_id, "score": score})

    metadata = root / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "source", "unique_name", "encounter", "trap_id", "mask"])
        writer.writeheader()
        writer.writerows(rows)
    plan = {
        "schema_version": PLAN_SCHEMA,
        "inputs": {"metadata_csv": {"path": str(metadata), "sha256": sha256_file(metadata)},
                   "image_root": str(image_root)},
        "images": images,
        "pairs": pairs,
        "diagnostic_pairs": [],
    }
    world = {"plan": root / "plan.json", "scores": root / "scores.json",
             "predictions": root / "predictions.json", "image_root": image_root}
    world["plan"].write_text(json.dumps(plan), encoding="utf-8")
    world["scores"].write_text(json.dumps({
        "schema_version": SCORES_SCHEMA, "plan_sha256": plan_sha256(plan), "pairs": scores, "diagnostic_pairs": [],
    }), encoding="utf-8")
    world["predictions"].write_text(json.dumps({
        "schema_version": PREDICTIONS_SCHEMA, "adoption_status": "ADOPTED", "predictions": predictions,
    }), encoding="utf-8")
    return world


def _load(world: dict) -> tuple[dict, dict, dict]:
    return tuple(json.loads(world[name].read_text(encoding="utf-8")) for name in ("plan", "scores", "predictions"))


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    return _make_world(tmp_path_factory.mktemp("identity_audit_world"), _standard_pairs())


@pytest.fixture(scope="module")
def prepared(tmp_path_factory, world) -> tuple[Path, dict]:
    folder = tmp_path_factory.mktemp("identity_audit_prepared") / "identity_audit"
    preparation = prepare_identity_audit(
        folder, plan_path=world["plan"], scores_path=world["scores"], predictions_path=world["predictions"],
    )
    return folder, preparation


def _export(path: Path, preparation: dict, answer_for) -> Path:
    """Write one export; answer_for(item) returns (answer, answered_at_ms) or None for an unanswered item."""
    items, unanswered = [], []
    for item in preparation["items"]:
        answer = answer_for(item)
        if answer is None:
            unanswered.append(item["item_id"])
            continue
        items.append({"item_id": item["item_id"], "answer": answer[0], "answered_at_ms": answer[1]})
    payload = {"schema_version": "pferi.identity_audit_answers.1", "packet_id": preparation["packet"]["packet_id"],
               "exported_at_ms": 9999, "items": items, "unanswered_item_ids": unanswered}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _all_plausible(item: dict):
    return ("PLAUSIBLE", 1000)


def _candidate(pair_id: str, error: str, category: str) -> dict:
    return {"pair_id": pair_id, "error_type": error, "category": category}


def _digest(kind: str, key: str) -> str:
    return hashlib.sha256(f"{SEED}:{kind}:{key}".encode("utf-8")).hexdigest()


def test_candidates_are_holdout_errors_at_the_frozen_threshold(world):
    plan, scores, predictions = _load(world)
    candidates = audit_candidates(plan, scores, predictions, DESIGN)
    holdout = {pair["pair_id"] for pair in plan["pairs"] if pair["role"] == "HOLDOUT"}
    assert {row["pair_id"] for row in candidates} <= holdout
    assert Counter(row["error_type"] for row in candidates) == {"FALSE_MERGE": 34, "FALSE_SPLIT": 30}
    merged = {row["pair_id"] for row in candidates if row["error_type"] == "FALSE_MERGE"}
    assert "HOLDOUT_033" in merged  # a different-identity pair at exactly the threshold is a false merge
    assert "HOLDOUT_064" not in {row["pair_id"] for row in candidates}  # a same-identity pair at the threshold is not a split


def test_sampling_caps_same_flank_merges_and_fills_the_rest_from_other_categories():
    design = AuditDesign(seed=7, threshold=0.5, false_merge_quota=6, same_flank_merge_cap=4, false_split_quota=3)
    candidates = (
        [_candidate(f"same_{index}", "FALSE_MERGE", SAME_FLANK) for index in range(9)]
        + [_candidate(f"opposite_{index}", "FALSE_MERGE", OPPOSITE) for index in range(5)]
        + [_candidate(f"split_{index}", "FALSE_SPLIT", OPPOSITE) for index in range(5)]
    )
    selected, strata = sample_identity_audit(candidates, design)
    merges = [row for row in selected if row["error_type"] == "FALSE_MERGE"]
    assert len(merges) == 6
    assert sum(row["category"] == SAME_FLANK for row in merges) == 4
    assert sum(row["error_type"] == "FALSE_SPLIT" for row in selected) == 3
    assert strata["candidates"]["FALSE_MERGE"][SAME_FLANK] == 9
    assert strata["selected"]["FALSE_MERGE"][SAME_FLANK] == 4
    assert strata["selected"]["FALSE_MERGE"][OPPOSITE] == 2


def test_sampling_takes_every_same_flank_merge_when_fewer_than_the_cap_exist():
    design = AuditDesign(seed=7, threshold=0.5, false_merge_quota=6, same_flank_merge_cap=4, false_split_quota=3)
    candidates = (
        [_candidate(f"same_{index}", "FALSE_MERGE", SAME_FLANK) for index in range(2)]
        + [_candidate(f"opposite_{index}", "FALSE_MERGE", OPPOSITE) for index in range(6)]
        + [_candidate(f"split_{index}", "FALSE_SPLIT", OPPOSITE) for index in range(3)]
    )
    selected, strata = sample_identity_audit(candidates, design)
    assert strata["selected"]["FALSE_MERGE"][SAME_FLANK] == 2
    assert sum(row["error_type"] == "FALSE_MERGE" for row in selected) == 6


def test_sampling_is_deterministic_and_independent_of_candidate_order():
    design = AuditDesign(seed=7, threshold=0.5, false_merge_quota=6, same_flank_merge_cap=4, false_split_quota=3)
    candidates = (
        [_candidate(f"same_{index}", "FALSE_MERGE", SAME_FLANK) for index in range(9)]
        + [_candidate(f"opposite_{index}", "FALSE_MERGE", OPPOSITE) for index in range(5)]
        + [_candidate(f"split_{index}", "FALSE_SPLIT", OPPOSITE) for index in range(5)]
    )
    first, _ = sample_identity_audit(candidates, design)
    second, _ = sample_identity_audit(list(reversed(candidates)), design)
    assert [row["pair_id"] for row in first] == [row["pair_id"] for row in second]


def test_sampling_fails_loudly_when_a_quota_cannot_be_filled():
    design = AuditDesign(seed=7, threshold=0.5, false_merge_quota=4, same_flank_merge_cap=2, false_split_quota=3)
    merges = [_candidate("same_0", "FALSE_MERGE", SAME_FLANK), _candidate("same_1", "FALSE_MERGE", SAME_FLANK),
              _candidate("opposite_0", "FALSE_MERGE", OPPOSITE)]
    splits = [_candidate(f"split_{index}", "FALSE_SPLIT", OPPOSITE) for index in range(3)]
    with pytest.raises(ValueError, match="outside SAME_FLANK"):
        sample_identity_audit(merges + splits, design)
    with pytest.raises(ValueError, match="not enough false splits"):
        sample_identity_audit(merges + splits[:2] + [_candidate("opposite_1", "FALSE_MERGE", OPPOSITE)], design)


def test_preparation_draws_the_fixed_strata_by_the_seeded_pool_order(prepared, world):
    folder, preparation = prepared
    plan, _, _ = _load(world)
    pair_classes = {pair["pair_id"]: pair["pair_class"] for pair in plan["pairs"]}
    assert len(preparation["items"]) == 50
    assert all(item["pair_class"] == pair_classes[item["pair_id"]] for item in preparation["items"])
    assert all(item["pair_id"].startswith("HOLDOUT_") for item in preparation["items"])
    assert preparation["strata"]["holdout_main_pairs"] == 75
    assert preparation["strata"]["candidates"]["FALSE_MERGE"][SAME_FLANK] == 20
    assert sum(preparation["strata"]["candidates"]["FALSE_MERGE"].values()) == 34
    selected = preparation["strata"]["selected"]
    assert selected["FALSE_MERGE"][SAME_FLANK] == 15
    assert selected["FALSE_MERGE"][OPPOSITE] + selected["FALSE_MERGE"][LIMITED] == 10
    assert sum(selected["FALSE_SPLIT"].values()) == 25

    same_flank_pool = [f"HOLDOUT_{index:03d}" for index in range(20)]
    other_pool = [f"HOLDOUT_{index:03d}" for index in range(20, 34)]
    split_pool = [f"HOLDOUT_{index:03d}" for index in range(34, 64)]
    def pool_front(pair_ids: list[str], count: int) -> set[str]:
        return set(sorted(pair_ids, key=lambda pid: _digest("identity_audit", pid))[:count])

    merged = {item["pair_id"] for item in preparation["items"] if item["error_type"] == "FALSE_MERGE"}
    assert merged & set(same_flank_pool) == pool_front(same_flank_pool, 15)
    assert merged & set(other_pool) == pool_front(other_pool, 10)
    splits = {item["pair_id"] for item in preparation["items"] if item["error_type"] == "FALSE_SPLIT"}
    assert splits == pool_front(split_pool, 25)

    pair_ids = [item["pair_id"] for item in preparation["items"]]
    assert pair_ids == sorted(pair_ids, key=lambda pid: _digest("identity_audit_order", pid))
    for item in preparation["items"]:
        assert item["item_id"] == _digest("identity_audit_item", item["pair_id"])[:16]


def test_blinded_session_holds_only_opaque_files_and_no_identity_information(prepared, world):
    folder, _ = prepared
    plan, scores, _ = _load(world)
    session = folder / "sessions" / "audit"
    files = sorted(path for path in (folder / "sessions").rglob("*") if path.is_file())
    assert len(files) == 1 + 2 * 50
    assert (session / "index.html").is_file()
    for path in files:
        if path.name != "index.html":
            assert re.fullmatch(r"[0-9a-f]{16}\.jpg", path.name)
            assert path.parent.name == "images"

    html = (session / "index.html").read_text(encoding="utf-8")
    forbidden = [
        *(pair["pair_id"] for pair in plan["pairs"]),
        *plan["images"],
        *{pair["identity_a"] for pair in plan["pairs"]},
        *{pair["identity_b"] for pair in plan["pairs"]},
        *(str(row["score"]) for row in scores["pairs"]),
    ]
    for token in forbidden:
        assert token not in html, token
        assert all(token not in path.name for path in files), token
    lowered = html.lower()
    for word in ("false", "merge", "split", "source", "path", "trap", "lynx", "http", "<script src", "<link"):
        assert word not in lowered, word
    assert "Is the dataset reference plausible for this pair?" in html


def _packet(html: str) -> dict:
    return json.loads(re.search(r"const PACKET = (.+?);\n", html).group(1))


def test_packet_references_boxes_and_served_files_match_the_preparation(prepared):
    folder, preparation = prepared
    session = folder / "sessions" / "audit"
    packet = _packet((session / "index.html").read_text(encoding="utf-8"))
    assert packet["packet_id"] == preparation["packet"]["packet_id"]
    records = {item["item_id"]: item for item in preparation["items"]}
    codes = {SAME: "SAME", DIFFERENT: "DIFFERENT"}
    assert [entry["item_id"] for entry in packet["items"]] == [item["item_id"] for item in preparation["items"]]
    sizes = set()
    for entry in packet["items"]:
        record = records[entry["item_id"]]
        assert entry["reference"] == codes[record["pair_class"]]
        assert [picture["image"] for picture in entry["images"]] == record["image_files"]
        for picture, digest in zip(entry["images"], record["served_jpeg_sha256"]):
            data = (session / picture["image"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest
            assert Image.open(io.BytesIO(data)).size == (picture["width"], picture["height"])
            sizes.add((picture["width"], picture["height"]))
            box = picture["bbox"]
            assert box["x0"] == approx(0.25) and box["x1"] == approx(0.5) and box["y1"] == approx(0.5)
            assert box["y0"] in (approx(0.1875), approx(0.2))
    assert sizes <= {(1024, 576), (64, 48)}
    assert (1024, 576) in sizes


def test_preparation_refuses_to_overwrite_an_existing_audit(prepared, world):
    folder, _ = prepared
    with pytest.raises(FileExistsError):
        prepare_identity_audit(
            folder, plan_path=world["plan"], scores_path=world["scores"], predictions_path=world["predictions"],
        )


def test_source_image_mismatch_fails_loudly_and_writes_nothing(tmp_path):
    world = _make_world(tmp_path / "world", _standard_pairs())
    for path in world["image_root"].rglob("*.png"):
        width, height = Image.open(path).size
        path.write_bytes(_png(width, height, 255))
    target = tmp_path / "out"
    with pytest.raises(ValueError, match="source image of audited image"):
        prepare_identity_audit(
            target, plan_path=world["plan"], scores_path=world["scores"], predictions_path=world["predictions"],
        )
    assert not target.exists()


def _picture(name: str) -> dict:
    return {"image": f"images/{name}.jpg", "width": 4, "height": 4,
            "bbox": {"x0": 0.0, "y0": 0.0, "x1": 0.5, "y1": 0.5}}


def _page_packet() -> dict:
    return {"schema_version": "pferi.identity_audit_packet.1", "packet_id": "a" * 16,
            "items": [{"item_id": "b" * 16, "reference": "DIFFERENT",
                       "images": [_picture("c" * 16), _picture("d" * 16)]}]}


def test_page_shows_the_dataset_reference_and_both_images_only():
    html = render_identity_audit_page(_page_packet())
    assert "Dataset reference: " in html
    assert "the same individual" in html and "different individuals" in html
    assert "Is the dataset reference plausible for this pair?" in html
    for answer in ("PLAUSIBLE", "IMPLAUSIBLE", "CANNOT_TELL"):
        assert answer in html
    lowered = html.lower()
    for word in ("false", "merge", "split", "source", "path", "trap", "score"):
        assert word not in lowered, word


def test_page_renderer_rejects_unsupported_fields_references_and_image_names():
    packet = _page_packet()
    with pytest.raises(ValueError):
        render_identity_audit_page({**packet, "role": "TEST"})
    bad_reference = _page_packet()
    bad_reference["items"][0]["reference"] = "FALSE_MERGE"
    with pytest.raises(ValueError, match="reference"):
        render_identity_audit_page(bad_reference)
    one_image = _page_packet()
    one_image["items"][0]["images"].pop()
    with pytest.raises(ValueError, match="exactly two images"):
        render_identity_audit_page(one_image)
    unsafe = _page_packet()
    unsafe["items"][0]["images"][0]["image"] = "images/../escape.jpg"
    with pytest.raises(ValueError, match="images/"):
        render_identity_audit_page(unsafe)
    outside = _page_packet()
    outside["items"][0]["images"][1]["bbox"]["x1"] = 1.5
    with pytest.raises(ValueError, match="normalized box"):
        render_identity_audit_page(outside)


def test_collection_counts_outcomes_by_error_type_and_estimated_category(prepared, tmp_path):
    folder, preparation = prepared
    export = _export(tmp_path / "all.json", preparation, lambda item: (
        "PLAUSIBLE" if item["error_type"] == "FALSE_MERGE" else "CANNOT_TELL", 1000,
    ))
    audit = collect_identity_audit(folder, [export], folder / "private" / "counts")
    assert audit["schema_version"] == "pferi.identity_audit_collected.1"
    assert audit["reference_policy"] == "IDENTITY_REFERENCES_UNCHANGED"
    assert audit["unanswered_item_ids"] == []
    assert audit["counts"]["FALSE_MERGE"]["SAME_FLANK"]["PLAUSIBLE"] == 15
    assert audit["counts"]["FALSE_MERGE"]["OTHER_CATEGORY"]["PLAUSIBLE"] == 10
    assert audit["counts"]["FALSE_SPLIT"]["OTHER_CATEGORY"]["CANNOT_TELL"] == 25
    assert audit["counts"]["FALSE_SPLIT"]["SAME_FLANK"]["CANNOT_TELL"] == 0
    assert [item["pair_class"] for item in audit["items"]] == [item["pair_class"] for item in preparation["items"]]
    assert audit["answers"][0]["sha256"] == sha256_file(export)
    assert (folder / "private" / "counts" / "audit.json").is_file()


def test_latest_answer_wins_and_conflicts_are_counted(prepared, tmp_path):
    folder, preparation = prepared
    target = preparation["items"][0]["item_id"]
    earlier = _export(tmp_path / "earlier.json", preparation,
                      lambda item: ("IMPLAUSIBLE", 1000) if item["item_id"] == target else None)
    later = _export(tmp_path / "later.json", preparation,
                    lambda item: ("PLAUSIBLE", 2000) if item["item_id"] == target else None)
    audit = collect_identity_audit(folder, [later, earlier], folder / "private" / "latest_wins")
    assert audit["items"][0]["answer"] == "PLAUSIBLE"
    assert audit["items"][0]["answered_at_ms"] == 2000
    assert audit["conflicting_items"] == 1
    assert audit["superseded_duplicate_records"] == 1
    assert len(audit["unanswered_item_ids"]) == 49


def test_partial_exports_report_unanswered_items_and_receipts_hash_each_file(prepared, tmp_path):
    folder, preparation = prepared
    answered = {item["item_id"] for item in preparation["items"][:20]}
    export = _export(tmp_path / "partial.json", preparation,
                     lambda item: ("CANNOT_TELL", 1000) if item["item_id"] in answered else None)
    audit = collect_identity_audit(folder, [export], folder / "private" / "partial")
    assert audit["unanswered_item_ids"] == [item["item_id"] for item in preparation["items"][20:]]
    assert audit["answers"] == [{"file": "partial.json", "sha256": sha256_file(export),
                                 "complete_items": 20, "unanswered_items": 30}]


@pytest.mark.parametrize(("label", "mutate", "message"), [
    ("schema", lambda payload: payload.update(schema_version="pferi.identity_audit_answers.0"), "must use schema"),
    ("packet", lambda payload: payload.update(packet_id="0" * 16), "not part of this preparation"),
    ("unknown_item", lambda payload: payload["items"].append(
        {"item_id": "f" * 16, "answer": "PLAUSIBLE", "answered_at_ms": 1}), "outside their packet"),
    ("vocabulary", lambda payload: payload["items"][0].update(answer="NO"), "protocol vocabulary"),
    ("missing_item", lambda payload: payload["items"].pop(), "exactly once"),
    ("extra_key", lambda payload: payload.update(role="TEST"), "keys are unsupported"),
])
def test_collection_rejects_schema_packet_item_and_vocabulary_violations(prepared, tmp_path, label, mutate,
                                                                          message):
    folder, preparation = prepared
    export = _export(tmp_path / f"{label}.json", preparation, _all_plausible)
    payload = json.loads(export.read_text(encoding="utf-8"))
    mutate(payload)
    export.write_text(json.dumps(payload), encoding="utf-8")
    output = folder / "private" / f"rejected_{label}"
    with pytest.raises(ValueError, match=message):
        collect_identity_audit(folder, [export], output)
    assert not output.exists()


def test_collection_output_must_be_a_fresh_directory_inside_private(prepared, tmp_path):
    folder, preparation = prepared
    export = _export(tmp_path / "scope.json", preparation, _all_plausible)
    with pytest.raises(ValueError, match="inside folder/private"):
        collect_identity_audit(folder, [export], tmp_path / "outside")
    existing = folder / "private" / "existing_audit"
    existing.mkdir(exist_ok=True)
    with pytest.raises(FileExistsError):
        collect_identity_audit(folder, [export], existing)


def _load_cli():
    spec = importlib.util.spec_from_file_location("prepare_review_script", ROOT / "scripts" / "prepare_review.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_round_trip_on_a_synthetic_world(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(identity_audit, "PLAN_PATH", world["plan"])
    monkeypatch.setattr(identity_audit, "SCORES_PATH", world["scores"])
    monkeypatch.setattr(identity_audit, "PREDICTIONS_PATH", world["predictions"])
    cli = _load_cli()
    folder = tmp_path / "identity_audit"

    assert cli.main(["identity-audit-prepare", "--output", str(folder)]) == 0
    prepared_result = json.loads(capsys.readouterr().out)
    assert prepared_result["status"] == "PREPARED"
    assert prepared_result["items"] == 50
    preparation = json.loads((folder / "private" / "preparation.json").read_text(encoding="utf-8"))

    export = _export(tmp_path / "answers.json", preparation, lambda item: ("PLAUSIBLE", 1000))
    assert cli.main(["identity-audit-collect", str(folder), "--answers", str(export)]) == 0
    collected_result = json.loads(capsys.readouterr().out)
    assert collected_result["unanswered_items"] == 0
    audit = json.loads((folder / "private" / "collected" / "audit.json").read_text(encoding="utf-8"))
    assert audit["schema_version"] == "pferi.identity_audit_collected.1"
    assert sum(audit["counts"]["FALSE_SPLIT"]["OTHER_CATEGORY"].values()) == 25
