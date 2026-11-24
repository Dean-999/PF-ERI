import csv
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from pferi.data import event_sides


REPO = Path(__file__).resolve().parents[1]
COLUMNS = (
    "Camera_Trap_Location_ID", "Image_Location_Folder_Name", "First_Image_Per_Triggering_Event",
    "Last_Image_Per_Triggering_Event", "Triggering_Event_Number", "Date_And_Time_Image_Taken",
    "Lynx_ID", "Day period", "Triggering_Event Duration_Minutes",
)
PRIVATE_LOCATION = "trap-ž-123"
PRIVATE_DATE = "2016-03-09 17:45:22"
PRIVATE_IDENTITY = "lynx-Alpha"
PRIVATE_FOLDER = "cámara-private"


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (60, 40), "brown")
    exif = Image.Exif()
    exif[36867] = PRIVATE_DATE
    exif[270] = PRIVATE_LOCATION
    image.save(path, exif=exif, comment=PRIVATE_IDENTITY.encode())


def _row(trigger, folder=PRIVATE_FOLDER, first="IMG_0070.jpeg", last="img_0072", lynx=PRIVATE_IDENTITY):
    return (PRIVATE_LOCATION, folder, first, last, trigger, PRIVATE_DATE, lynx, "Night", "1")


def _catalogue(path, rows):
    with path.open("w", encoding="cp1252", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def _prepare(tmp_path, *rows):
    catalogue = tmp_path / "catalogue.csv"
    _catalogue(catalogue, rows)
    output = tmp_path / "preparation"
    prepared = event_sides.prepare_event_sides(output, catalogue=catalogue, image_root=tmp_path / "images")
    return output, prepared


def test_preparation_selects_ordered_images_records_failures_and_blinds_page(tmp_path):
    root = tmp_path / "images"
    names = ["IMG_0069.JPG", "img_0070.JpG", "IMG_0071.JPEG", "IMG_0072.PNG", "IMG_0073.JPG"]
    for name in reversed(names):
        _image(root / PRIVATE_FOLDER / name)
    (root / PRIVATE_FOLDER / "IMG_0071.TXT").write_text("ignore me")
    for name in ("IMG_0070.JPG", "IMG_0072.JPG"):
        _image(root / "gap" / name)
    _image(root / "corrupt" / "IMG_0070.JPG")
    (root / "corrupt" / "IMG_0071.JPG").write_bytes(b"invalid image")
    _image(root / "corrupt" / "IMG_0072.JPG")
    rows = [
        _row("1"), _row("2", folder="gap"), _row("3", folder="missing"),
        _row("4", last="IMG_0074"), _row("5", lynx=" N/A "), _row("6", first="n/a"),
        _row("7", first="IMG_0071", last="IMG_0071.JPG"), _row("8", last="n/a"), _row("9", folder="corrupt"),
    ]
    output, prepared = _prepare(tmp_path, *rows)

    expected_order = ["1", "2", "3", "4", "7", "8", "9"]
    random.Random(20261112).shuffle(expected_order)
    assert [event["triggering_event_number"] for event in prepared["events"]] == expected_order
    by_trigger = {event["triggering_event_number"]: event for event in prepared["events"]}
    complete = by_trigger["1"]
    assert complete["location_id"] == PRIVATE_LOCATION
    assert complete["day_period"] == "Night"
    assert [Path(frame["path"]).name for frame in complete["frames"]] == names[1:4]
    for frame in complete["frames"]:
        assert frame["image_sha256"] == hashlib.sha256((root / frame["path"]).read_bytes()).hexdigest()
    assert by_trigger["2"]["failures"] == [
        {"reason": "MISSING_FRAME_RANGE", "first_stem": "img_0071", "last_stem": "img_0071", "count": 1},
    ]
    assert by_trigger["3"]["failures"] == [{"reason": "MISSING_FOLDER", "folder": "missing"}]
    assert by_trigger["4"]["failures"] == [
        {"reason": "MISSING_ENDPOINT_IMAGE", "image": "IMG_0074"},
    ]
    assert by_trigger["8"]["failures"][0]["reason"] == "MISSING_LAST_IMAGE_NAME"
    assert by_trigger["9"]["failures"][0]["reason"] == "UNREADABLE_FRAME_IMAGE"

    page = output / prepared["packet"]["page"]
    html = page.read_text()
    for secret in (PRIVATE_IDENTITY, PRIVATE_LOCATION, PRIVATE_DATE, PRIVATE_FOLDER, *names, "Lynx_ID"):
        assert secret not in html
    packet = json.loads(re.search(r"const PACKET = (.+);", html)[1])
    assert [event["event_id"] for event in packet["events"]] == [
        event["event_id"] for event in prepared["events"] if event["triggering_event_number"] in {"1", "7"}
    ]
    for event in packet["events"]:
        for frame in event["frames"]:
            with Image.open(page.parent / frame["image"]) as preview:
                assert preview.size == (60, 40)
                assert not preview.getexif()
                assert "comment" not in preview.info
    assert len(list((page.parent / "images").iterdir())) == 4
    with pytest.raises(FileExistsError):
        event_sides.prepare_event_sides(output, catalogue=tmp_path / "catalogue.csv", image_root=root)


@pytest.fixture
def review(tmp_path):
    for name in ("IMG_0070.JPG", "IMG_0071.jpg", "IMG_0072.JPG"):
        _image(tmp_path / "images" / PRIVATE_FOLDER / name)
    output, prepared = _prepare(tmp_path, _row("1"), _row("2", folder="missing"))
    event = next(event for event in prepared["events"] if not event["failures"])
    left, right, missing = (frame["frame_id"] for frame in event["frames"])
    payload = {
        "schema_version": event_sides.ANSWERS_SCHEMA,
        "packet_id": prepared["packet"]["packet_id"],
        "exported_at_ms": 123,
        "events": {event["event_id"]: "YES"},
        "unanswered_event_ids": [],
        "frames": {left: {"side": "LEFT", "flank": "YES"}, right: {"side": "RIGHT", "flank": "UNKNOWN"}},
        "unanswered_frame_ids": [missing],
    }
    return output, tmp_path / "answers.json", payload


@pytest.mark.parametrize("failure, message", [
    ("foreign_packet", "not part of this preparation"),
    ("missing_frame", "every packet ID for frames"),
    ("foreign_frame", "every packet ID for frames"),
    ("incomplete_frame", "valid side and flank"),
    ("missing_event", "every packet ID for events"),
    ("duplicate_frame", "every packet ID for frames"),
])
def test_collection_rejects_invalid_exports(review, failure, message):
    output, answers, payload = review
    if failure == "foreign_packet":
        payload["packet_id"] = "foreign"
    elif failure == "missing_frame":
        payload["unanswered_frame_ids"].clear()
    elif failure == "foreign_frame":
        payload["unanswered_frame_ids"] = ["outside"]
    elif failure == "incomplete_frame":
        next(iter(payload["frames"].values())).pop("flank")
    elif failure == "missing_event":
        payload["events"].clear()
    else:
        payload["unanswered_frame_ids"].extend(payload["frames"])
    answers.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        event_sides.collect_event_sides(output, [answers])
    assert not (output / "collected").exists()


def test_collection_preserves_unknown_unanswered_and_source_failure(review):
    output, answers, payload = review
    answers.write_text(json.dumps(payload), encoding="utf-8")
    labels = event_sides.collect_event_sides(output, [answers])
    assert json.loads((output / "collected/labels.json").read_text()) == labels
    eligible, failed = sorted(labels["events"], key=lambda event: event["triggering_event_number"])
    assert eligible["single_lynx"] == "YES"
    assert [(frame["side"], frame["flank"]) for frame in eligible["frames"]] == [
        ("LEFT", "YES"), ("RIGHT", "UNKNOWN"), (None, None),
    ]
    assert failed["single_lynx"] is None
    assert failed["failures"][0]["reason"] == "MISSING_FOLDER"
    assert labels["unanswered_frame_ids"] == payload["unanswered_frame_ids"]
    with pytest.raises(FileExistsError):
        event_sides.collect_event_sides(output, [answers])


def test_newer_export_can_clear_a_previous_answer(review):
    output, answers, payload = review
    answers.write_text(json.dumps(payload), encoding="utf-8")
    cleared = next(iter(payload["frames"]))
    payload["frames"].pop(cleared)
    payload["unanswered_frame_ids"].append(cleared)
    payload["exported_at_ms"] += 1
    newer = answers.with_name("later.json")
    newer.write_text(json.dumps(payload), encoding="utf-8")
    labels = event_sides.collect_event_sides(output, [newer, answers])
    assert cleared in labels["unanswered_frame_ids"]


def test_review_cli_prepares_and_collects(tmp_path):
    image_root = tmp_path / "images"
    for filename in ("IMG_0070.JPG", "IMG_0071.JPG"):
        _image(image_root / PRIVATE_FOLDER / filename)
    csv_path = tmp_path / "catalogue.csv"
    _catalogue(csv_path, [_row("trigger", last="IMG_0071")])
    output = tmp_path / "review"
    command = [sys.executable, str(REPO / "scripts/prepare_review.py")]
    prepared = subprocess.run(
        [*command, "event-sides-prepare", "--catalogue", str(csv_path), "--image-root", str(image_root),
         "--output", str(output)], check=True, capture_output=True, text=True,
    )
    page = Path(json.loads(prepared.stdout)["page"])
    packet = json.loads(re.search(r"const PACKET = (.+);", page.read_text())[1])
    event = packet["events"][0]
    left, right = (frame["frame_id"] for frame in event["frames"])
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({
        "schema_version": packet["answers_schema"], "packet_id": packet["packet_id"], "exported_at_ms": 0,
        "events": {event["event_id"]: "YES"}, "unanswered_event_ids": [],
        "frames": {left: {"side": "LEFT", "flank": "YES"}, right: {"side": "RIGHT", "flank": "YES"}},
        "unanswered_frame_ids": [],
    }))
    collected = subprocess.run(
        [*command, "event-sides-collect", str(output), "--answers", str(answers)],
        check=True, capture_output=True, text=True,
    )
    summary = json.loads(collected.stdout)
    assert summary == {"labels": str(output / "collected/labels.json"), "unanswered_events": 0, "unanswered_frames": 0}

    report_dir = tmp_path / "turning"
    subprocess.run(
        [sys.executable, str(REPO / "scripts/estimate_turning.py"), "--labels", summary["labels"],
         "--output", str(report_dir)],
        check=True, capture_output=True, text=True,
    )
    report = json.loads((report_dir / "report.json").read_text())
    assert report["primary"]["share"] == 1.0
    assert report["events"][0]["first_two_flank_completion_index"] == 2
    assert report["decision"]["status"] == "GO"
