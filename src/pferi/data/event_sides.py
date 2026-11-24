"""Prepare and collect blinded frame labels for Chornobyl triggering events."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import secrets
import shutil
from pathlib import Path, PureWindowsPath

from PIL import Image, ImageOps

from pferi.data.core import source_path
from pferi.io import _atomic_write_json

ROOT = Path(__file__).resolve().parents[3]
IMAGE_ROOT = ROOT / "local_data/external/eidc_chornobyl"
CATALOGUE = IMAGE_ROOT / "lynx_2012-2018_image_catalogue.csv"
OUTPUT = ROOT / "local_data/annotations/event_sides"
SEED = 20261112
PREPARATION_SCHEMA = "pferi.event_sides_preparation.1"
ANSWERS_SCHEMA = "pferi.event_sides_answers.1"
COLLECTED_SCHEMA = "pferi.event_sides_collected.1"
SIDES = ("LEFT", "RIGHT", "FRONT", "REAR", "OTHER", "UNKNOWN")
CHOICES = ("YES", "NO", "UNKNOWN")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
LOCATION = "Camera_Trap_Location_ID"
FOLDER = "Image_Location_Folder_Name"
FIRST = "First_Image_Per_Triggering_Event"
LAST = "Last_Image_Per_Triggering_Event"
TRIGGER = "Triggering_Event_Number"
IDENTITY = "Lynx_ID"
PERIOD = "Day period"


def _missing(value: str) -> bool:
    return value.casefold() in {"", "n/a"}


def _stem(value: str) -> str:
    name = PureWindowsPath(value).name
    path = Path(name)
    return (path.stem if path.suffix.casefold() in IMAGE_EXTENSIONS else name).casefold()


def _numbered_gaps(first: str, last: str, present: set[str]) -> list[dict]:
    """Find missing interior names when the endpoints share a fixed-width counter."""
    start = re.fullmatch(r"(.*?)([0-9]+)", first)
    stop = re.fullmatch(r"(.*?)([0-9]+)", last)
    if not start or not stop or start[1] != stop[1] or len(start[2]) != len(stop[2]):
        return []
    prefix, width = start[1], len(start[2])
    low, high = int(start[2]), int(stop[2])
    counter = re.compile(re.escape(prefix) + rf"([0-9]{{{width}}})")
    interior = sorted(int(match[1]) for stem in present if (match := counter.fullmatch(stem))
                      and low < int(match[1]) < high)
    return [
        {"reason": "MISSING_FRAME_RANGE", "first_stem": f"{prefix}{a + 1:0{width}d}",
         "last_stem": f"{prefix}{b - 1:0{width}d}", "count": b - a - 1}
        for a, b in zip([low, *interior], [*interior, high]) if b > a + 1
    ]


def _frame_paths(root: Path, folder_name: str, first_name: str, last_name: str) -> tuple[list[Path], list[dict]]:
    if _missing(folder_name):
        return [], [{"reason": "MISSING_FOLDER", "folder": folder_name}]
    folder = (root / source_path(folder_name)).resolve()
    if not folder.is_relative_to(root):
        raise ValueError(f"source folder is outside the image root: {folder_name!r}")
    if not folder.is_dir():
        return [], [{"reason": "MISSING_FOLDER", "folder": folder_name}]
    if _missing(last_name):
        return [], [{"reason": "MISSING_LAST_IMAGE_NAME", "first_image": first_name}]
    first, last = _stem(first_name), _stem(last_name)
    if first > last:
        return [], [{"reason": "REVERSED_FRAME_RANGE", "first_image": first_name, "last_image": last_name}]
    images = sorted(
        (path for path in folder.iterdir() if path.suffix.casefold() in IMAGE_EXTENSIONS
         and first <= path.stem.casefold() <= last and path.is_file()),
        key=lambda path: (path.stem.casefold(), path.name),
    )
    stems = {path.stem.casefold() for path in images}
    failures = [
        {"reason": "MISSING_ENDPOINT_IMAGE", "image": name}
        for name in dict.fromkeys((first_name, last_name)) if _stem(name) not in stems
    ]
    if len(stems) != len(images):
        failures.append({"reason": "AMBIGUOUS_FRAME_NAMES"})
    return images, [*failures, *_numbered_gaps(first, last, stems)]


def _catalogue_events(raw: bytes) -> list[tuple[int, dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(raw.decode("cp1252"), newline=""))
    columns = {LOCATION, FOLDER, FIRST, LAST, TRIGGER, IDENTITY, PERIOD}
    if missing := columns - set(reader.fieldnames or ()):
        raise ValueError(f"catalogue is missing columns: {', '.join(sorted(missing))}")
    events = []
    for row_number, row in enumerate(reader, start=2):
        if any(row[key] is None for key in columns) or None in row:
            raise ValueError(f"malformed catalogue record {row_number}")
        row = {key: row[key].strip() for key in columns}
        if not _missing(row[IDENTITY]) and not _missing(row[FIRST]):
            events.append((row_number, row))
    random.Random(SEED).shuffle(events)
    return events


def prepare_event_sides(output: Path, *, catalogue: Path = CATALOGUE, image_root: Path = IMAGE_ROOT) -> dict:
    """Build one blinded session and a private record of selected events and source failures."""
    target = output.resolve()
    root = image_root.resolve()
    if target.exists() or output.is_symlink():
        raise FileExistsError(f"event-sides preparation already exists: {output}")
    catalogue_bytes = catalogue.read_bytes()
    selected = _catalogue_events(catalogue_bytes)
    packet_id = secrets.token_hex(16)
    events, public_events = [], []
    page = "sessions/session_1/index.html"
    session = target / Path(page).parent
    target.mkdir(parents=True)
    try:
        (session / "images").mkdir(parents=True)
        for position, (row_number, row) in enumerate(selected, start=1):
            event_id = f"e{position:04d}"
            paths, failures = _frame_paths(root, row[FOLDER], row[FIRST], row[LAST])
            if _missing(row[LOCATION]):
                failures.append({"reason": "MISSING_LOCATION"})
            frames, public_frames = [], []
            for index, path in enumerate(paths, start=1):
                frame_id = f"{event_id}f{index:04d}"
                frame = {"frame_id": frame_id, "path": path.relative_to(root).as_posix(), "image_sha256": None}
                frames.append(frame)
                if not path.resolve().is_relative_to(root):
                    failures.append({"reason": "FRAME_OUTSIDE_IMAGE_ROOT", "frame_id": frame_id})
                    continue
                try:
                    raw = path.read_bytes()
                except OSError as error:
                    failures.append({"reason": "UNREADABLE_FRAME_FILE", "frame_id": frame_id, "detail": str(error)})
                    continue
                frame["image_sha256"] = hashlib.sha256(raw).hexdigest()
                if failures:
                    continue
                try:
                    with Image.open(io.BytesIO(raw)) as source:
                        preview = ImageOps.exif_transpose(source).convert("RGB")
                except (OSError, Image.DecompressionBombError) as error:
                    failures.append({"reason": "UNREADABLE_FRAME_IMAGE", "frame_id": frame_id, "detail": str(error)})
                    continue
                image = f"images/{frame_id}.jpg"
                preview.info.clear()
                preview.save(session / image, format="JPEG", quality=95)
                public_frames.append({"frame_id": frame_id, "image": image})
            events.append({
                "event_id": event_id, "catalogue_row": row_number, "triggering_event_number": row[TRIGGER],
                "location_id": "UNKNOWN" if _missing(row[LOCATION]) else row[LOCATION],
                "day_period": "UNKNOWN" if _missing(row[PERIOD]) else row[PERIOD],
                "frames": frames, "failures": failures,
            })
            if failures:
                for frame in public_frames:
                    (session / frame["image"]).unlink()
            else:
                public_events.append({"event_id": event_id, "frames": public_frames})
        packet = {"packet_id": packet_id, "events": public_events}
        (target / page).write_text(_render_page(packet), encoding="utf-8")
        preparation = {
            "schema_version": PREPARATION_SCHEMA,
            "seed": SEED,
            "catalogue": {"path": str(catalogue.resolve()), "sha256": hashlib.sha256(catalogue_bytes).hexdigest()},
            "image_root": str(root),
            "packet": {"packet_id": packet_id, "page": page},
            "events": events,
        }
        _atomic_write_json(preparation, target / "private/preparation.json")
    except BaseException:
        shutil.rmtree(target)
        raise
    return preparation


def _answer_partition(payload: dict, field: str, unanswered: str, universe: set[str]) -> dict:
    records, omitted = payload.get(field), payload.get(unanswered)
    if (
        not isinstance(records, dict) or not isinstance(omitted, list)
        or not all(isinstance(key, str) for key in omitted)
    ):
        raise ValueError(f"{field} answers and unanswered IDs are malformed")
    answered_ids, unanswered_ids = set(records), set(omitted)
    if len(omitted) != len(unanswered_ids) or answered_ids & unanswered_ids or answered_ids | unanswered_ids != universe:
        raise ValueError(f"exports must list every packet ID for {field} exactly once as answered or unanswered")
    return records


def collect_event_sides(folder: Path, answers: list[Path]) -> dict:
    """Check each export against its packet and write a fresh collected/labels.json."""
    target = folder / "collected"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"event-sides collection already exists: {target}")
    raw = (folder / "private/preparation.json").read_bytes()
    preparation = json.loads(raw)
    if not isinstance(preparation, dict) or preparation.get("schema_version") != PREPARATION_SCHEMA:
        raise ValueError("unsupported event-sides preparation schema")
    ready = [event for event in preparation["events"] if not event["failures"]]
    event_ids = {event["event_id"] for event in ready}
    frame_ids = {frame["frame_id"] for event in ready for frame in event["frames"]}
    packet_id = preparation["packet"]["packet_id"]
    if not answers:
        raise ValueError("at least one answers file is required")
    exports, receipts = [], []
    for path in answers:
        answer_bytes = path.read_bytes()
        payload = json.loads(answer_bytes)
        if not isinstance(payload, dict) or payload.get("schema_version") != ANSWERS_SCHEMA:
            raise ValueError("unsupported event-sides answers schema")
        if payload.get("packet_id") != packet_id:
            raise ValueError("answers packet is not part of this preparation")
        stamp = payload.get("exported_at_ms")
        if type(stamp) is not int or stamp < 0:
            raise ValueError("exported_at_ms must be a nonnegative integer")
        events = _answer_partition(payload, "events", "unanswered_event_ids", event_ids)
        frames = _answer_partition(payload, "frames", "unanswered_frame_ids", frame_ids)
        if any(answer not in CHOICES for answer in events.values()):
            raise ValueError("single-lynx answer is outside the protocol vocabulary")
        if any(
            not isinstance(answer, dict) or set(answer) != {"side", "flank"}
            or answer["side"] not in SIDES or answer["flank"] not in CHOICES
            for answer in frames.values()
        ):
            raise ValueError("frame answers must contain a valid side and flank")
        exports.append((stamp, {**events, **frames}))
        receipts.append({"file": path.name, "sha256": hashlib.sha256(answer_bytes).hexdigest(), "exported_at_ms": stamp})

    latest, chosen = max(exports, key=lambda export: export[0])
    if any(stamp == latest and entries != chosen for stamp, entries in exports):
        raise ValueError("conflicting answers in the latest exports")
    labels = {
        "schema_version": COLLECTED_SCHEMA,
        "packet_id": packet_id,
        "preparation_sha256": hashlib.sha256(raw).hexdigest(),
        "answers": receipts,
        "unanswered_event_ids": sorted(event_ids - chosen.keys()),
        "unanswered_frame_ids": sorted(frame_ids - chosen.keys()),
        "events": [{
            **event,
            "single_lynx": chosen.get(event["event_id"]),
            "frames": [
                {**frame, **chosen.get(frame["frame_id"], {"side": None, "flank": None})}
                for frame in event["frames"]
            ],
        } for event in preparation["events"]],
    }
    target.mkdir()
    try:
        _atomic_write_json(labels, target / "labels.json")
    except BaseException:
        target.rmdir()
        raise
    return labels


def _render_page(packet: dict) -> str:
    encoded = json.dumps({**packet, "sides": SIDES, "choices": CHOICES, "answers_schema": ANSWERS_SCHEMA},
                         separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _PAGE.replace("__PACKET__", encoded)


_PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Event flank labels</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:1rem auto;max-width:90rem;padding:0 1rem;color:#172554;background:#f8fafc}
button,select{font:inherit;padding:.25rem .4rem}
nav{display:flex;gap:.5rem;flex-wrap:wrap}
#frames{display:flex;gap:.75rem;overflow-x:auto;padding:.5rem}
fieldset{flex:0 0 clamp(14rem,27vw,28rem);min-width:0;margin:0;border:1px solid #64748b}
fieldset img{display:block;width:100%;height:auto}
label{display:block;margin:.4rem 0}
:focus-visible{outline:3px solid #1d4ed8;outline-offset:2px}
#message{min-height:1.5rem;font-weight:600}
</style>
<h1>Event flank labels</h1>
<p>Choose the animal's own left or right flank when it is the main visible surface.
Choose FRONT, REAR or OTHER when no flank dominates, or UNKNOWN when you cannot judge.
A flank is readable when you can make out the torso spots over a meaningful area between shoulder and hip.
For continuity, choose UNKNOWN if you cannot tell whether the same single lynx is visible throughout.</p>
<p>Use Tab and the arrow keys inside each menu. Use Left and Right on the event heading to move between events.
Select the frame image to open it at full size. Export JSON when finished. Fields left blank are reported as unanswered.</p>
<nav aria-label="Event navigation">
<button type="button" id="previous">Previous event</button>
<button type="button" id="next">Next event</button>
<button type="button" id="export">Export JSON</button>
</nav>
<h2 id="progress" tabindex="-1"></h2>
<div id="continuity"></div>
<div id="frames" role="region" aria-label="Frames in trigger order" tabindex="0"></div>
<p id="message" role="status"></p>
<script>
"use strict";
const PACKET = __PACKET__;
const storageKey = "pferi-event-sides-" + PACKET.packet_id;
const byId = id => document.getElementById(id);
const message = text => { byId("message").textContent = text; };
let index = 0;
let eventAnswers = {};
let frameAnswers = {};
try {
  const saved = JSON.parse(localStorage.getItem(storageKey));
  if (saved) {
    if (Number.isInteger(saved.index) && saved.index >= 0 && saved.index < PACKET.events.length) index = saved.index;
    eventAnswers = saved.eventAnswers || {};
    frameAnswers = saved.frameAnswers || {};
  }
} catch (error) {
  message("Saved answers could not be read. Export JSON regularly.");
}

function save() {
  try {
    localStorage.setItem(storageKey, JSON.stringify({index, eventAnswers, frameAnswers}));
  } catch (error) {
    message("Autosave is unavailable in this browser. Export JSON before closing.");
  }
}

function select(labelText, values, current, onChange) {
  const label = document.createElement("label");
  label.textContent = labelText + " ";
  const menu = document.createElement("select");
  menu.append(new Option("Unanswered", ""));
  for (const value of values) menu.append(new Option(value, value));
  menu.value = current || "";
  menu.addEventListener("change", () => { onChange(menu.value); save(); });
  label.append(menu);
  return label;
}

function render() {
  const event = PACKET.events[index];
  byId("previous").disabled = index === 0;
  byId("next").disabled = index >= PACKET.events.length - 1;
  const frames = byId("frames");
  frames.replaceChildren();
  if (!event) {
    byId("progress").textContent = "No events available for review";
    return;
  }
  byId("progress").textContent = "Event " + (index + 1) + " of " + PACKET.events.length;
  byId("continuity").replaceChildren(select("Single lynx throughout", PACKET.choices, eventAnswers[event.event_id],
    value => { eventAnswers[event.event_id] = value; }));
  event.frames.forEach((frame, i) => {
    const panel = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = "Frame " + (i + 1);
    const link = document.createElement("a");
    link.href = frame.image;
    link.target = "_blank";
    link.rel = "noopener";
    const image = document.createElement("img");
    image.src = frame.image;
    image.alt = "View frame " + (i + 1) + " at full size";
    image.addEventListener("error", () => message("Frame " + (i + 1) + " could not be displayed."));
    link.append(image);
    const answer = frameAnswers[frame.frame_id] || {};
    frameAnswers[frame.frame_id] = answer;
    panel.append(legend, link,
      select("Visible side", PACKET.sides, answer.side, value => { answer.side = value; }),
      select("Flank readable", PACKET.choices, answer.flank, value => { answer.flank = value; }));
    frames.append(panel);
  });
  frames.scrollLeft = 0;
}

function move(step) {
  const next = index + step;
  if (next < 0 || next >= PACKET.events.length) return;
  index = next;
  save();
  render();
  byId("progress").focus();
}

byId("next").addEventListener("click", () => move(1));
byId("previous").addEventListener("click", () => move(-1));
document.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.target.closest("#frames,select,button,a")) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    move(event.key === "ArrowRight" ? 1 : -1);
  }
});
byId("export").addEventListener("click", () => {
  const payload = {schema_version: PACKET.answers_schema, packet_id: PACKET.packet_id, exported_at_ms: Date.now(),
    events: {}, frames: {}, unanswered_event_ids: [], unanswered_frame_ids: []};
  for (const event of PACKET.events) {
    const continuity = eventAnswers[event.event_id];
    if (continuity) payload.events[event.event_id] = continuity;
    else payload.unanswered_event_ids.push(event.event_id);
    for (const frame of event.frames) {
      const answer = frameAnswers[frame.frame_id];
      if (answer && answer.side && answer.flank) payload.frames[frame.frame_id] = answer;
      else payload.unanswered_frame_ids.push(frame.frame_id);
    }
  }
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "event-sides-" + payload.exported_at_ms + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  message("Exported answers with " + payload.unanswered_event_ids.length + " unanswered events and " +
    payload.unanswered_frame_ids.length + " unanswered frames.");
});
render();
</script>
</html>
'''
