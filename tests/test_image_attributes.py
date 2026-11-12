from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pytest import approx

from pferi.data.core import sha256_file
from pferi.data.image_attributes import (
    Design, _cohen_kappa, _frame, _frame_row, _packet, _stop_rule, assign_sessions, collect_image_attributes,
    prepare_image_attributes, select_frame_items,
)
from pferi.data.review_materials import SOURCES
from pferi.data.review_page import render_image_attribute_page


SMALL_DESIGN = Design(seed=20261111, test_size=12, train_size=12, retest_size=4, session_count=2,
                      test_group_cap=12, train_group_cap=10)
SELECTION_DESIGN = Design(seed=7, test_size=30, train_size=40, retest_size=4, session_count=2,
                          test_group_cap=3, train_group_cap=5)
ROLES = {"rg_lynx_t1": "TUNE", "rg_lynx_t2": "TUNE", "rg_lynx_f1": "FIT", "rg_lynx_f2": "FIT"}
SIDES = ("LEFT", "RIGHT", "FRONT", "REAR", "OTHER", "UNKNOWN")


def _row(image_id: str, source: str, group: str, group_role: str, encounter: str, *,
         has_pose: bool = False, nominated: bool = False) -> dict:
    return {"image_id": image_id, "source": source, "group_id": group, "group_role": group_role,
            "encounter_id": encounter, "individual_id": group, "has_pose": has_pose, "nominated": nominated}


def _synthetic_rows(groups: int = 4, encounters: int = 10) -> list[dict]:
    """Two images per (group, encounter); the first image of group 0 is nominated in each role."""
    rows = []
    for source in SOURCES:
        for group_index in range(groups):
            for group_role, prefix in (("TUNE", "t"), ("FIT", "f")):
                group = f"rg_{source}_{prefix}{group_index}"
                for encounter in range(encounters):
                    for variant in (0, 1):
                        rows.append(_row(
                            f"{source}_{prefix}{group_index}_e{encounter}_{variant}", source, group, group_role,
                            f"e{encounter}",
                            has_pose=variant == 1 and encounter % 2 == 0,
                            nominated=group_index == 0 and encounter == 0 and variant == 0,
                        ))
    return rows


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
    Image.new("RGB", (width, height), (value, 90, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> tuple[Path, Path]:
    """Provider table, risk plan and tiny images; large frames are 1600x900 and small frames 64x48."""
    root = tmp_path_factory.mktemp("image_attribute_dataset")
    image_root = root / "images"
    records, nominated = [], {}
    for source in SOURCES:
        for unique in ("lynx_t1", "lynx_t2", "lynx_f1", "lynx_f2"):
            group = f"rg_{unique}"
            for encounter in range(8):
                image_id = f"{source}_{unique}_{encounter:02d}"
                width, height = (1600, 900) if encounter % 2 == 0 else (64, 48)
                relative = f"CzechLynx/{source}/{unique}/{image_id}.png"
                data = _png(width, height, 40 + 10 * encounter)
                (image_root / relative).parent.mkdir(parents=True, exist_ok=True)
                (image_root / relative).write_bytes(data)
                mask = np.zeros((height, width), dtype=bool)
                mask[height // 5:height // 2, width // 4:width // 2] = True
                records.append({
                    "source": source, "encounter": f"e{encounter}", "unique_name": unique, "path": relative,
                    "mask": _mask_json(mask), "pose": json.dumps({"nose": [1, 2]}) if encounter % 3 == 0 else "",
                })
                if encounter == 0 and unique in ("lynx_t1", "lynx_f1"):
                    nominated[image_id] = {
                        "role": ROLES[group], "group_id": group, "source": source, "source_path": relative,
                        "encounter_id": "e0", "individual_id": unique,
                        "source_image_sha256": hashlib.sha256(data).hexdigest(),
                    }
    provider = root / "provider.csv"
    with provider.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "encounter", "unique_name", "path", "mask", "pose"])
        writer.writeheader()
        writer.writerows(records)
    plan = {
        "schema_version": "pferi.risk_pair_plan.1",
        "image_root": str(image_root),
        "group_roles": ROLES,
        "images": nominated,
        "input_manifest": {"metadata_csv": {"path": str(provider), "sha256": sha256_file(provider)}},
    }
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    return plan_path, provider


@pytest.fixture(scope="module")
def prepared(tmp_path_factory, dataset) -> tuple[Path, dict]:
    plan_path, provider = dataset
    folder = tmp_path_factory.mktemp("image_attribute_prepared") / "image_attributes"
    preparation = prepare_image_attributes(folder, plan_path=plan_path, provider_path=provider, design=SMALL_DESIGN)
    return folder, preparation


def _export(path: Path, preparation: dict, session_id: str, answer_for) -> Path:
    """Write one export; answer_for(item) returns (side, visibility, flank, answered_at_ms) or None."""
    items, unanswered = [], []
    for item in preparation["items"]:
        if item["session"] != session_id:
            continue
        answer = answer_for(item)
        if answer is None:
            unanswered.append(item["item_id"])
            continue
        side, visibility, flank, answered_at = answer
        items.append({"item_id": item["item_id"], "side": side, "visibility": visibility, "flank": flank,
                      "answered_at_ms": answered_at})
    packet_id = next(s["packet_id"] for s in preparation["sessions"] if s["session_id"] == session_id)
    payload = {"schema_version": "pferi.image_attributes_answers.1", "packet_id": packet_id,
               "session_id": session_id, "exported_at_ms": 9999, "items": items,
               "unanswered_item_ids": unanswered}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _uniform(item: dict):
    return ("LEFT", "MOST", "YES", 1000)


def test_selection_is_deterministic_and_independent_of_row_order():
    rows = _synthetic_rows()
    first = select_frame_items(rows, SELECTION_DESIGN)
    second = select_frame_items(rows, SELECTION_DESIGN)
    reordered = select_frame_items(list(reversed(rows)), SELECTION_DESIGN)

    def identities(selection, key):
        return [(row["image_id"], row["role"]) for row in selection[key]]

    assert identities(first, "test") == identities(second, "test") == identities(reordered, "test")
    assert identities(first, "train") == identities(second, "train") == identities(reordered, "train")
    assert len(first["test"]) == SELECTION_DESIGN.test_size
    assert len(first["train"]) == SELECTION_DESIGN.train_size


def test_test_draws_tune_groups_train_draws_fit_groups_and_nominated_images_are_included():
    rows = _synthetic_rows()
    selection = select_frame_items(rows, SELECTION_DESIGN)
    assert all(row["group_role"] == "TUNE" for row in selection["test"])
    assert all(row["group_role"] == "FIT" for row in selection["train"])
    assert {row["group_id"] for row in selection["test"]}.isdisjoint({row["group_id"] for row in selection["train"]})
    nominated_test = {row["image_id"] for row in rows if row["nominated"] and row["group_role"] == "TUNE"}
    nominated_train = {row["image_id"] for row in rows if row["nominated"] and row["group_role"] == "FIT"}
    assert nominated_test <= {row["image_id"] for row in selection["test"]}
    assert nominated_train <= {row["image_id"] for row in selection["train"]}


def test_group_caps_and_one_fill_image_per_group_encounter():
    selection = select_frame_items(_synthetic_rows(), SELECTION_DESIGN)
    for key, cap in (("test", SELECTION_DESIGN.test_group_cap), ("train", SELECTION_DESIGN.train_group_cap)):
        counts: dict[str, int] = {}
        for row in selection[key]:
            counts[row["group_id"]] = counts.get(row["group_id"], 0) + 1
        assert max(counts.values()) <= cap
        fill = [row for row in selection[key] if not row["nominated"]]
        keys = [(row["group_id"], row["encounter_id"]) for row in fill]
        assert len(keys) == len(set(keys))


def test_source_quota_shortfall_is_a_visible_error():
    rows = [row for row in _synthetic_rows() if not (row["source"] == "snpa" and row["group_role"] == "TUNE")]
    rows.append(_row("only_one", "snpa", "rg_snpa_t9", "TUNE", "e0"))
    with pytest.raises(ValueError, match="cannot meet the snpa quota"):
        select_frame_items(rows, SELECTION_DESIGN)


def test_train_fill_uses_only_images_without_pose_and_test_keeps_pose_images():
    rows = _synthetic_rows()
    selection = select_frame_items(rows, SELECTION_DESIGN)
    assert not any(row["has_pose"] for row in selection["train"] if not row["nominated"])
    assert any(row["has_pose"] for row in selection["test"] if not row["nominated"])
    all_pose = [{**row, "has_pose": True} if row["group_role"] == "FIT" else row for row in rows]
    with pytest.raises(ValueError, match="cannot meet the .* quota"):
        select_frame_items(all_pose, SELECTION_DESIGN)


def test_sessions_partition_first_pass_items_and_repeat_only_in_the_last_session():
    selection = select_frame_items(_synthetic_rows(), SELECTION_DESIGN)
    sessions = assign_sessions(selection["test"], selection["train"], SELECTION_DESIGN)
    first_pass = [row for block in sessions for row in block if not row["retest"]]
    assert sorted(row["image_id"] for row in first_pass) == sorted(
        row["image_id"] for row in selection["test"] + selection["train"]
    )
    retests = [row for block in sessions for row in block if row["retest"]]
    assert len(retests) == SELECTION_DESIGN.retest_size
    assert {row["image_id"] for row in retests} <= {row["image_id"] for row in selection["test"]}
    assert all(row["session"] == "session_2" for row in retests)
    assert all(row["first_session"] == "session_1" for row in retests)
    first_pass_item = {row["image_id"]: row["item_id"] for row in first_pass}
    assert all(row["item_id"] != first_pass_item[row["image_id"]] for row in retests)
    for block in sessions:
        assert [row["position"] for row in block] == list(range(len(block)))
    assert len(sessions[0]) == 15 + 20
    assert len(sessions[-1]) == len(sessions[0]) + SELECTION_DESIGN.retest_size


def test_preparation_refuses_existing_output(prepared, dataset):
    folder, _ = prepared
    plan_path, provider = dataset
    with pytest.raises(FileExistsError):
        prepare_image_attributes(folder, plan_path=plan_path, provider_path=provider, design=SMALL_DESIGN)


def test_preparation_refuses_when_the_provider_table_differs_from_the_plan_binding(tmp_path, dataset):
    plan_path, provider = dataset
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["input_manifest"]["metadata_csv"]["sha256"] = "0" * 64
    stale_plan = tmp_path / "plan.json"
    stale_plan.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the sha256 bound"):
        prepare_image_attributes(tmp_path / "out", plan_path=stale_plan, provider_path=provider, design=SMALL_DESIGN)
    assert not (tmp_path / "out").exists()


def test_preparation_binds_inputs_and_writes_sessions_with_expected_counts(prepared, dataset):
    folder, preparation = prepared
    plan_path, provider = dataset
    assert preparation["schema_version"] == "pferi.image_attributes_preparation.1"
    assert preparation["inputs"]["risk_plan"]["sha256"] == sha256_file(plan_path)
    assert preparation["inputs"]["provider_table"]["sha256"] == sha256_file(provider)
    assert preparation["selection"]["TEST"]["nominated"] == 3
    assert preparation["selection"]["TRAIN"]["nominated"] == 3
    assert [session["items"] for session in preparation["sessions"]] == [12, 16]
    assert [session["retest"] for session in preparation["sessions"]] == [0, 4]
    assert len(preparation["items"]) == 28
    persisted = json.loads((folder / "private/preparation.json").read_text(encoding="utf-8"))
    assert persisted["items"] == preparation["items"]
    for session in preparation["sessions"]:
        assert sha256_file(folder / session["page"]) == session["page_sha256"]


def test_images_are_downscaled_to_long_side_1024_and_small_images_keep_their_size(prepared):
    folder, preparation = prepared
    for item in preparation["items"]:
        image = Image.open(folder / "sessions" / item["session"] / "images" / f"{item['item_id']}.jpg")
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        native_width, native_height = item["native_size"]
        if max(native_width, native_height) > 1024:
            assert image.size == (1024, 576)
        else:
            assert image.size == (native_width, native_height)


def test_page_has_no_identity_source_path_or_role_strings_and_no_external_resources(prepared):
    folder, _ = prepared
    for session in ("session_1", "session_2"):
        html = (folder / "sessions" / session / "index.html").read_text(encoding="utf-8")
        for forbidden in ("TEST", "TRAIN", "RETEST", "FIT", "TUNE", "retest", "lynx", "CzechLynx",
                          "foe_", "snpa", "carpaths", "bohemia", "source", "path", "trap"):
            assert forbidden not in html, forbidden
        assert "<script src" not in html
        assert "<link" not in html
        assert "http" not in html


def test_bbox_is_normalized_from_a_known_mask(tmp_path):
    height, width = 100, 200
    Image.new("RGB", (width, height), (1, 2, 3)).save(tmp_path / "frame.png")
    mask = np.zeros((height, width), dtype=bool)
    mask[10:30, 20:60] = True
    record = {"source": "snpa", "encounter": "e0", "unique_name": "lynx_t1", "path": "frame.png",
              "mask": _mask_json(mask), "pose": ""}
    row, reason = _frame_row(record, "rg_lynx_t1", {"rg_lynx_t1": "TUNE"}, tmp_path)
    assert reason is None
    assert row["bbox_xyxy_exclusive"] == [20, 10, 60, 30]
    assert row["native_size"] == [width, height]
    packet = _packet("session_1", "b" * 16, [{**row, "item_id": "a" * 16}],
                     {row["image_id"]: {"width": 200, "height": 100}})
    bbox = packet["items"][0]["bbox"]
    assert bbox == {"x0": approx(0.1), "y0": approx(0.1), "x1": approx(0.3), "y1": approx(0.3)}


def test_nominated_image_keeps_its_risk_plan_group_while_other_rows_use_unique_name(tmp_path):
    for name in ("nominated.png", "other.png"):
        Image.new("RGB", (32, 24), (5, 6, 7)).save(tmp_path / name)
    mask = np.zeros((24, 32), dtype=bool)
    mask[4:12, 8:20] = True
    mask_text = _mask_json(mask)
    provider_rows = [
        {"source": "snpa", "encounter": "e1", "unique_name": "lynx_zz", "path": "nominated.png",
         "mask": mask_text, "pose": ""},
        {"source": "snpa", "encounter": "e2", "unique_name": "lynx_zz", "path": "other.png",
         "mask": mask_text, "pose": ""},
    ]
    plan = {
        "group_roles": {"rg_lynx_t1": "TUNE"},
        "images": {"nominated": {
            "role": "TUNE", "group_id": "rg_lynx_t1", "source": "snpa", "source_path": "nominated.png",
            "encounter_id": "e1", "individual_id": "lynx_zz",
            "source_image_sha256": hashlib.sha256((tmp_path / "nominated.png").read_bytes()).hexdigest(),
        }},
    }
    rows, summary = _frame(plan, provider_rows, tmp_path)
    assert [(row["image_id"], row["group_id"], row["group_source"]) for row in rows] == [
        ("nominated", "rg_lynx_t1", "RISK_PLAN_NOMINATION"),
    ]
    assert summary["nominated_group_differs_from_unique_name"] == 1
    assert summary["excluded_by_source"] == {"snpa": {"outside_group_roles": 1}}


def test_renderer_refuses_packets_that_carry_role_or_path_fields():
    packet = {"schema_version": "pferi.image_attributes_packet.1", "packet_id": "a" * 16,
              "session_id": "session_1", "role": "TEST",
              "items": [{"item_id": "b" * 16, "image": f"images/{'b' * 16}.jpg", "width": 4, "height": 4,
                         "bbox": {"x0": 0.0, "y0": 0.0, "x1": 0.5, "y1": 0.5}}]}
    with pytest.raises(ValueError):
        render_image_attribute_page(packet)


def test_valid_export_produces_labels_coverage_and_no_invented_unanswered_items(prepared, tmp_path):
    folder, preparation = prepared
    exports = [_export(tmp_path / f"{session}.json", preparation, session, _uniform)
               for session in ("session_1", "session_2")]
    labels = collect_image_attributes(folder, exports, folder / "private" / "valid_export")
    assert len(labels["labels"]) == 24
    assert len(labels["retest_labels"]) == 4
    assert labels["unanswered_item_ids"] == []
    assert labels["coverage"]["TEST"]["answered"] == 12
    assert labels["coverage"]["TRAIN"]["answered"] == 12
    assert labels["value_counts"]["side"]["LEFT"] == 24
    assert labels["unknown_counts"] == {"side": 0, "visibility": 0, "flank": 0}
    assert labels["stop_rule"]["taxonomy_revision_required"] is False
    record = next(iter(labels["labels"].values()))
    assert record["label_source"] == "HUMAN_REFERENCE"
    assert record["protocol_version"] == "pferi.image_attribute_protocol.1"
    assert (folder / "private" / "valid_export" / "labels.json").is_file()


def test_unknown_values_are_preserved_and_unanswered_items_are_not_labelled(prepared, tmp_path):
    folder, preparation = prepared
    session_one = [item for item in preparation["items"] if item["session"] == "session_1"]
    unknown_item, skipped_item = session_one[0], session_one[1]

    def answer(item):
        if item["item_id"] == unknown_item["item_id"]:
            return ("UNKNOWN", "UNKNOWN", "UNKNOWN", 1000)
        if item["item_id"] == skipped_item["item_id"]:
            return None
        return ("RIGHT", "PARTIAL", "NO", 1000)

    export = _export(tmp_path / "unknown.json", preparation, "session_1", answer)
    labels = collect_image_attributes(folder, [export], folder / "private" / "unknown_export")
    preserved = labels["labels"][unknown_item["image_id"]]
    assert (preserved["side"], preserved["visibility"], preserved["flank"]) == ("UNKNOWN", "UNKNOWN", "UNKNOWN")
    assert skipped_item["item_id"] in labels["unanswered_item_ids"]
    assert skipped_item["image_id"] not in labels["labels"]
    assert len(labels["labels"]) == 11
    assert labels["unknown_counts"]["side"] == 1
    assert labels["unknown_counts"]["flank"] == 1


def test_unknown_item_and_invalid_vocabulary_are_rejected(prepared, tmp_path):
    folder, preparation = prepared
    unknown_export = _export(tmp_path / "unknown_item.json", preparation, "session_1", _uniform)
    payload = json.loads(unknown_export.read_text(encoding="utf-8"))
    payload["items"].append({"item_id": "f" * 16, "side": "LEFT", "visibility": "MOST", "flank": "YES",
                             "answered_at_ms": 1})
    unknown_export.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="outside their packet"):
        collect_image_attributes(folder, [unknown_export], folder / "private" / "rejected_unknown")

    vocabulary_export = _export(tmp_path / "vocabulary.json", preparation, "session_1", _uniform)
    payload = json.loads(vocabulary_export.read_text(encoding="utf-8"))
    payload["items"][0]["side"] = "NO"
    vocabulary_export.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the protocol vocabulary"):
        collect_image_attributes(folder, [vocabulary_export], folder / "private" / "rejected_vocabulary")
    assert not (folder / "private" / "rejected_unknown").exists()


def test_latest_complete_answer_wins_and_conflicts_are_counted(prepared, tmp_path):
    folder, preparation = prepared
    target = next(item for item in preparation["items"] if item["session"] == "session_1" and item["position"] == 0)

    def only_target(value, at):
        return lambda item: (value, "MOST", "YES", at) if item["item_id"] == target["item_id"] else None

    earlier = _export(tmp_path / "earlier.json", preparation, "session_1", only_target("LEFT", 1000))
    later = _export(tmp_path / "later.json", preparation, "session_1", only_target("RIGHT", 2000))
    labels = collect_image_attributes(folder, [later, earlier], folder / "private" / "latest_wins")
    assert labels["labels"][target["image_id"]]["side"] == "RIGHT"
    assert labels["labels"][target["image_id"]]["answered_at_ms"] == 2000
    assert labels["conflicting_items"] == 1
    assert labels["superseded_duplicate_records"] == 1


def test_retest_side_agreement_matches_a_hand_computed_kappa(prepared, tmp_path):
    assert _cohen_kappa(
        ["LEFT", "LEFT", "RIGHT", "UNKNOWN", "FRONT", "LEFT", "RIGHT", "RIGHT"],
        ["LEFT", "RIGHT", "RIGHT", "UNKNOWN", "FRONT", "LEFT", "LEFT", "RIGHT"],
        SIDES,
    ) == approx(7 / 11)

    folder, preparation = prepared
    retest_items = [item for item in preparation["items"] if item["retest"]]
    first_pattern = ["LEFT", "LEFT", "RIGHT", "FRONT"]
    second_pattern = ["LEFT", "RIGHT", "RIGHT", "FRONT"]
    first_side = {item["image_id"]: first_pattern[index] for index, item in enumerate(retest_items)}
    second_side = {item["item_id"]: second_pattern[index] for index, item in enumerate(retest_items)}

    def answer(item):
        if item["item_id"] in second_side:
            return (second_side[item["item_id"]], "MOST", "YES", 1000)
        if not item["retest"] and item["image_id"] in first_side:
            return (first_side[item["image_id"]], "MOST", "YES", 1000)
        return ("OTHER", "MOST", "YES", 1000)

    exports = [_export(tmp_path / f"retest_{session}.json", preparation, session, answer)
               for session in ("session_1", "session_2")]
    labels = collect_image_attributes(folder, exports, folder / "private" / "retest_agreement")
    agreement = labels["intra_rater_retest"]
    assert agreement["pairs"] == 4
    assert agreement["side_exact_agreement"] == approx(0.75)
    assert agreement["side_cohens_kappa"] == approx(7 / 11)


@pytest.mark.parametrize(("unknown", "answered", "expected"), [
    (80, 200, False),
    (81, 200, True),
    (41, 100, True),
])
def test_stop_rule_flag_flips_above_forty_percent_unknown_side(unknown, answered, expected):
    items = [{"image_id": f"image_{index}"} for index in range(200)]
    labels = {f"image_{index}": {"side": "UNKNOWN" if index < unknown else "LEFT"} for index in range(answered)}
    rule = _stop_rule(items, labels)
    assert rule["answered_in_window"] == answered
    assert rule["unknown_side_in_window"] == unknown
    assert rule["taxonomy_revision_required"] is expected


def test_collection_output_must_be_a_fresh_directory_inside_private(prepared, tmp_path):
    folder, preparation = prepared
    export = _export(tmp_path / "scope.json", preparation, "session_1", _uniform)
    with pytest.raises(ValueError, match="inside folder/private"):
        collect_image_attributes(folder, [export], tmp_path / "outside")
    existing = folder / "private" / "existing_collection"
    existing.mkdir(exist_ok=True)
    with pytest.raises(FileExistsError):
        collect_image_attributes(folder, [export], existing)
