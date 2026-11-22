"""Render the self-contained image-attribute labelling page and the identity-reference audit page."""
from __future__ import annotations

import json
import math
import re
from typing import Any


_OPAQUE_HEX = re.compile(r"[0-9a-fA-F]+\Z")


def _object(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{where} must contain exactly {', '.join(sorted(keys))}")
    return value


def _opaque_hex(value: Any, where: str) -> None:
    if not isinstance(value, str) or not _OPAQUE_HEX.fullmatch(value):
        raise ValueError(f"{where} must be an opaque hexadecimal identifier")


_IMAGE_ATTRIBUTE_PACKET_KEYS = {"schema_version", "packet_id", "session_id", "items"}
_IMAGE_ATTRIBUTE_ITEM_KEYS = {"item_id", "image", "width", "height", "bbox"}
_IMAGE_ATTRIBUTE_BOX_KEYS = {"x0", "y0", "x1", "y1"}
_SESSION_ID = re.compile(r"session_[1-9][0-9]*\Z")


def _image_attribute_packet(packet: dict[str, Any]) -> dict[str, Any]:
    packet = _object(packet, _IMAGE_ATTRIBUTE_PACKET_KEYS, "packet")
    if packet["schema_version"] != "pferi.image_attributes_packet.1":
        raise ValueError("packet.schema_version is unsupported")
    _opaque_hex(packet["packet_id"], "packet.packet_id")
    if not isinstance(packet["session_id"], str) or not _SESSION_ID.fullmatch(packet["session_id"]):
        raise ValueError("packet.session_id is unsupported")
    if not isinstance(packet["items"], list) or not packet["items"]:
        raise ValueError("image-attribute packet must contain items")
    item_ids = set()
    for item in packet["items"]:
        _object(item, _IMAGE_ATTRIBUTE_ITEM_KEYS, "item")
        _opaque_hex(item["item_id"], "item.item_id")
        if item["item_id"] in item_ids:
            raise ValueError("duplicate image-attribute item")
        item_ids.add(item["item_id"])
        if item["image"] != f"images/{item['item_id']}.jpg":
            raise ValueError("item.image must be images/<item_id>.jpg")
        if any(type(item[key]) is not int or item[key] <= 0 for key in ("width", "height")):
            raise ValueError("image dimensions must be positive integers")
        box = _object(item["bbox"], _IMAGE_ATTRIBUTE_BOX_KEYS, "item.bbox")
        if any(type(box[key]) not in (int, float) or not math.isfinite(box[key]) for key in box):
            raise ValueError("bbox values must be finite numbers")
        if not (0 <= box["x0"] < box["x1"] <= 1 and 0 <= box["y0"] < box["y1"] <= 1):
            raise ValueError("bbox must be a nonempty normalized box")
    return packet


_IMAGE_ATTRIBUTE_HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Image attribute labels</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:0 auto;padding:0 16px 2rem;max-width:1100px;color:#172554;background:#f8fafc}
h1{font-size:1.35rem;margin:.8rem 0 .3rem}h2{font-size:1rem;margin:.2rem 0}
#progress{font-weight:600;margin:.2rem 0}
.stage{display:flex;justify-content:center;background:#0f172a;padding:8px;border-radius:4px}
.frame{position:relative;display:inline-block;max-width:100%;line-height:0}
.frame img{display:block;max-width:100%;max-height:70vh;width:auto;height:auto}
.box{position:absolute;border:3px solid #f97316;box-sizing:border-box;pointer-events:none}
section{margin:.8rem 0}
.choices{display:flex;flex-wrap:wrap;gap:.4rem}
.choices button,.nav button,#export{font:inherit;padding:.4rem .7rem;border:1px solid #64748b;background:#fff;color:#172554;border-radius:4px;cursor:pointer}
.choices button[aria-pressed="true"]{background:#1d4ed8;border-color:#1d4ed8;color:#fff}
.key{font-size:.8rem;opacity:.75}
.nav{display:flex;gap:.5rem;flex-wrap:wrap;margin:.8rem 0}
.nav button:disabled{opacity:.5;cursor:default}
.help{font-size:.92rem;color:#334155;margin:.3rem 0}
#message{min-height:1.5rem;color:#a11;font-weight:600}
</style>
<h1>Image attribute labels</h1>
<p id="progress" role="status"></p>
<div class="stage"><div class="frame"><img id="image" alt="Image to label"><div id="box" class="box"></div></div></div>
<section><h2>Visible side</h2><div id="side-choices" class="choices"></div>
<p class="help">Label the animal inside the orange box. LEFT: the animal's own left flank faces the camera. In a side view, if the head points to the viewer's left, the visible flank is LEFT. RIGHT: the animal's own right flank faces the camera. In an oblique view, choose LEFT or RIGHT when that flank is clearly the main visible surface. FRONT: head and chest face the camera and neither flank is substantially visible. REAR: hindquarters face the camera and neither flank is substantially visible. OTHER: top-down or another view with no dominant flank. UNKNOWN: the view cannot be judged, for example too dark, too small or too blurred.</p></section>
<section><h2>Body visibility</h2><div id="visibility-choices" class="choices"></div>
<p class="help">MOST: about three quarters or more of the body is inside the frame and unoccluded. PARTIAL: roughly a quarter to three quarters. MINIMAL: less than about a quarter, for example only the head, legs or tail. UNKNOWN: cannot be judged.</p></section>
<section><h2>Flank pattern region visible</h2><div id="flank-choices" class="choices"></div>
<p class="help">YES: spots or marbling on the torso flank, between shoulder and hip, are discernible over a meaningful area at this resolution. NO: the torso flank is not visible, or its pattern cannot be discerned (too dark, blurred, washed out by infrared flash, or too small). UNKNOWN: cannot decide.</p></section>
<div class="nav"><button id="previous" type="button">Previous (ArrowLeft)</button><button id="next" type="button">Next (Enter or ArrowRight)</button></div>
<p id="message" role="alert"></p>
<p class="help">Keys: side A/D/W/S/O/U; body visibility 1/2/3/0; flank pattern Y/N/I. Each image needs all three fields before Next. Answers save in this browser after every change. Export JSON when finished; partial exports are valid and unanswered images stay unanswered.</p>
<button id="export" type="button">Export JSON</button>
<script>
"use strict";
const PACKET = __PACKET__;
const ANSWERS_SCHEMA = "pferi.image_attributes_answers.1";
const STORAGE_KEY = "pferi-image-attributes-" + PACKET.packet_id;
const CHOICES = [
  {field: "side", container: "side-choices", values: [["LEFT", "A"], ["RIGHT", "D"], ["FRONT", "W"], ["REAR", "S"], ["OTHER", "O"], ["UNKNOWN", "U"]]},
  {field: "visibility", container: "visibility-choices", values: [["MOST", "1"], ["PARTIAL", "2"], ["MINIMAL", "3"], ["UNKNOWN", "0"]]},
  {field: "flank", container: "flank-choices", values: [["YES", "Y"], ["NO", "N"], ["UNKNOWN", "I"]]}
];
const KEYS = new Map();
for (const group of CHOICES) for (const [value, key] of group.values) KEYS.set(key.toLowerCase(), {field: group.field, value: value});
const itemIds = new Set(PACKET.items.map(item => item.item_id));
let index = 0;
let answers = {};

function showMessage(text) { document.getElementById("message").textContent = text; }

function normalize(record) {
  return {side: record.side ?? null, visibility: record.visibility ?? null, flank: record.flank ?? null,
    answered_at_ms: record.answered_at_ms ?? null};
}
function validRecord(record) {
  for (const group of CHOICES) {
    const value = record[group.field];
    if (value !== null && !group.values.some(([name]) => name === value)) return false;
  }
  return record.answered_at_ms === null || (Number.isInteger(record.answered_at_ms) && record.answered_at_ms >= 0);
}
function complete(record) {
  return Boolean(record) && CHOICES.every(group => typeof record[group.field] === "string");
}
function currentItem() { return PACKET.items[index]; }
function currentRecord() { return answers[currentItem().item_id] || null; }

function loadState() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === null) return;
    const saved = JSON.parse(raw);
    if (Number.isInteger(saved.index) && saved.index >= 0 && saved.index < PACKET.items.length) index = saved.index;
    for (const [itemId, record] of Object.entries(saved.answers || {})) {
      if (itemIds.has(itemId) && validRecord(normalize(record))) answers[itemId] = normalize(record);
    }
  } catch (error) {
    showMessage("Saved answers could not be read in this browser (" + error.message + "). Export JSON regularly.");
  }
}
function save() {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({index: index, answers: answers}));
    return true;
  } catch (error) {
    return false;
  }
}
function autosaveMessage(saved) {
  return saved ? "" : "Autosave is unavailable in this browser; export JSON before closing.";
}

function setField(field, value) {
  const itemId = currentItem().item_id;
  const record = answers[itemId] || {side: null, visibility: null, flank: null, answered_at_ms: null};
  record[field] = value;
  record.answered_at_ms = Date.now();
  answers[itemId] = record;
  const saved = save();
  renderChoices();
  showMessage(autosaveMessage(saved));
}
function goTo(next) {
  index = next;
  const saved = save();
  render();
  showMessage(autosaveMessage(saved));
}
function goNext() {
  if (!complete(currentRecord())) {
    showMessage("Set visible side, body visibility and flank pattern region before moving on.");
    return;
  }
  if (index === PACKET.items.length - 1) {
    showMessage("Last image in this session. Export JSON when finished.");
    return;
  }
  goTo(index + 1);
}
function goPrevious() {
  if (index > 0) goTo(index - 1);
}

function renderImage() {
  const item = currentItem();
  const image = document.getElementById("image");
  if (image.dataset.itemId !== item.item_id) {
    image.dataset.itemId = item.item_id;
    image.width = item.width;
    image.height = item.height;
    image.src = item.image;
  }
  const box = document.getElementById("box");
  box.style.left = (item.bbox.x0 * 100) + "%";
  box.style.top = (item.bbox.y0 * 100) + "%";
  box.style.width = ((item.bbox.x1 - item.bbox.x0) * 100) + "%";
  box.style.height = ((item.bbox.y1 - item.bbox.y0) * 100) + "%";
}
function renderChoices() {
  const record = currentRecord();
  for (const button of document.querySelectorAll("button[data-field]")) {
    const pressed = Boolean(record) && record[button.dataset.field] === button.dataset.value;
    button.setAttribute("aria-pressed", String(pressed));
  }
  document.getElementById("previous").disabled = index === 0;
}
function render() {
  document.getElementById("progress").textContent = "Image " + (index + 1) + " of " + PACKET.items.length;
  renderImage();
  renderChoices();
}

function buildChoices() {
  for (const group of CHOICES) {
    const container = document.getElementById(group.container);
    for (const [value, key] of group.values) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.field = group.field;
      button.dataset.value = value;
      button.textContent = value + " ";
      const hint = document.createElement("span");
      hint.className = "key";
      hint.textContent = "[" + key + "]";
      button.appendChild(hint);
      button.addEventListener("click", () => setField(group.field, value));
      container.appendChild(button);
    }
  }
}

document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "Enter" || event.key === "ArrowRight") { event.preventDefault(); goNext(); return; }
  if (event.key === "ArrowLeft") { event.preventDefault(); goPrevious(); return; }
  const mapped = KEYS.get(event.key.toLowerCase());
  if (mapped) { event.preventDefault(); setField(mapped.field, mapped.value); }
});
document.getElementById("next").addEventListener("click", goNext);
document.getElementById("previous").addEventListener("click", goPrevious);
document.getElementById("image").addEventListener("error", () => {
  showMessage("This image could not be displayed. Export JSON and report the problem.");
});
document.getElementById("export").addEventListener("click", () => {
  try {
    const items = [], unanswered = [];
    for (const item of PACKET.items) {
      const record = answers[item.item_id];
      if (complete(record)) {
        items.push({item_id: item.item_id, side: record.side, visibility: record.visibility, flank: record.flank,
          answered_at_ms: record.answered_at_ms});
      } else {
        unanswered.push(item.item_id);
      }
    }
    const payload = {schema_version: ANSWERS_SCHEMA, packet_id: PACKET.packet_id, session_id: PACKET.session_id,
      exported_at_ms: Date.now(), items: items, unanswered_item_ids: unanswered};
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2) + "\n"], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "image-attributes-" + PACKET.packet_id + "-" + stamp + ".json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    showMessage("Exported " + items.length + " complete items; " + unanswered.length + " unanswered.");
  } catch (error) {
    showMessage("Export failed: " + error.message);
  }
});

loadState();
buildChoices();
render();
</script></html>'''


def render_image_attribute_page(packet: dict[str, Any]) -> str:
    """Render one labelling session without role, identity, source, path or trap information."""
    public = _image_attribute_packet(packet)
    encoded = json.dumps(public, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _IMAGE_ATTRIBUTE_HTML.replace("__PACKET__", encoded)


_IDENTITY_AUDIT_PACKET_KEYS = {"schema_version", "packet_id", "items"}
_IDENTITY_AUDIT_ITEM_KEYS = {"item_id", "reference", "images"}
_IDENTITY_AUDIT_IMAGE_KEYS = {"image", "width", "height", "bbox"}
_IDENTITY_AUDIT_REFERENCES = ("SAME", "DIFFERENT")
_IDENTITY_AUDIT_IMAGE = re.compile(r"images/[0-9a-f]+\.jpg\Z")


def _identity_audit_packet(packet: dict[str, Any]) -> dict[str, Any]:
    packet = _object(packet, _IDENTITY_AUDIT_PACKET_KEYS, "packet")
    if packet["schema_version"] != "pferi.identity_audit_packet.1":
        raise ValueError("packet.schema_version is unsupported")
    _opaque_hex(packet["packet_id"], "packet.packet_id")
    if not isinstance(packet["items"], list) or not packet["items"]:
        raise ValueError("identity audit packet must contain items")
    item_ids = set()
    for item in packet["items"]:
        _object(item, _IDENTITY_AUDIT_ITEM_KEYS, "item")
        _opaque_hex(item["item_id"], "item.item_id")
        if item["item_id"] in item_ids:
            raise ValueError("duplicate identity audit item")
        item_ids.add(item["item_id"])
        if item["reference"] not in _IDENTITY_AUDIT_REFERENCES:
            raise ValueError("item.reference is unsupported")
        if not isinstance(item["images"], list) or len(item["images"]) != 2:
            raise ValueError("each identity audit item must show exactly two images")
        for picture in item["images"]:
            _object(picture, _IDENTITY_AUDIT_IMAGE_KEYS, "item image")
            if not isinstance(picture["image"], str) or not _IDENTITY_AUDIT_IMAGE.fullmatch(picture["image"]):
                raise ValueError("item image must be images/<opaque hexadecimal name>.jpg")
            if any(type(picture[key]) is not int or picture[key] <= 0 for key in ("width", "height")):
                raise ValueError("image dimensions must be positive integers")
            box = _object(picture["bbox"], _IMAGE_ATTRIBUTE_BOX_KEYS, "item image bbox")
            if any(type(box[key]) not in (int, float) or not math.isfinite(box[key]) for key in box):
                raise ValueError("bbox values must be finite numbers")
            if not (0 <= box["x0"] < box["x1"] <= 1 and 0 <= box["y0"] < box["y1"] <= 1):
                raise ValueError("bbox must be a nonempty normalized box")
    return packet


_IDENTITY_AUDIT_HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Identity reference audit</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:0 auto;padding:0 16px 2rem;max-width:1100px;color:#172554;background:#f8fafc}
h1{font-size:1.35rem;margin:.8rem 0 .3rem}h2{font-size:1rem;margin:.2rem 0}
#progress{font-weight:600;margin:.2rem 0}
#reference{font-size:1.05rem;font-weight:600;margin:.4rem 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px;background:#0f172a;padding:8px;border-radius:4px}
.pair>*{min-width:0}
.frame{position:relative;display:inline-block;max-width:100%;line-height:0;justify-self:center}
.frame img{display:block;max-width:100%;max-height:62vh;width:auto;height:auto}
.box{position:absolute;border:3px solid #f97316;box-sizing:border-box;pointer-events:none}
@media (max-width:640px){.pair{grid-template-columns:1fr}}
section{margin:.8rem 0}
.choices{display:flex;flex-wrap:wrap;gap:.4rem}
.choices button,.nav button,#export{font:inherit;padding:.4rem .7rem;border:1px solid #64748b;background:#fff;color:#172554;border-radius:4px;cursor:pointer}
.choices button[aria-pressed="true"]{background:#1d4ed8;border-color:#1d4ed8;color:#fff}
.key{font-size:.8rem;opacity:.75}
.nav{display:flex;gap:.5rem;flex-wrap:wrap;margin:.8rem 0}
.nav button:disabled{opacity:.5;cursor:default}
.help{font-size:.92rem;color:#334155;margin:.3rem 0}
#message{min-height:1.5rem;color:#a11;font-weight:600}
</style>
<h1>Identity reference audit</h1>
<p id="progress" role="status"></p>
<p id="reference"></p>
<div class="pair">
<div class="frame"><img id="image-0" alt="First image of the pair"><div id="box-0" class="box"></div></div>
<div class="frame"><img id="image-1" alt="Second image of the pair"><div id="box-1" class="box"></div></div>
</div>
<section><h2>Is the dataset reference plausible for this pair?</h2>
<div id="answer-choices" class="choices"></div>
<p class="help">Judge only whether the coat pattern and visible marks support the stated dataset reference, using the boxed animal in each image. PLAUSIBLE: the visible marks are consistent with the reference. IMPLAUSIBLE: the visible marks contradict the reference. CANNOT_TELL: the visible evidence cannot decide, for example when the flank is hidden, too dark, too small or too blurred. Choose CANNOT_TELL whenever the visible evidence cannot decide.</p></section>
<div class="nav"><button id="previous" type="button">Previous (ArrowLeft)</button><button id="next" type="button">Next (Enter or ArrowRight)</button></div>
<p id="message" role="alert"></p>
<p class="help">Keys: 1 PLAUSIBLE, 2 IMPLAUSIBLE, 3 CANNOT_TELL. Each item needs an answer before Next. Answers save in this browser after every change. Export JSON when finished; partial exports are valid and unanswered items stay unanswered.</p>
<button id="export" type="button">Export JSON</button>
<script>
"use strict";
const PACKET = __PACKET__;
const ANSWERS_SCHEMA = "pferi.identity_audit_answers.1";
const STORAGE_KEY = "pferi-identity-audit-" + PACKET.packet_id;
const ANSWERS = [["PLAUSIBLE", "1"], ["IMPLAUSIBLE", "2"], ["CANNOT_TELL", "3"]];
const REFERENCE_TEXT = {SAME: "the same individual", DIFFERENT: "different individuals"};
const KEYS = new Map(ANSWERS.map(([value, key]) => [key, value]));
const itemIds = new Set(PACKET.items.map(item => item.item_id));
let index = 0;
let answers = {};

function showMessage(text) { document.getElementById("message").textContent = text; }
function normalize(record) {
  return {answer: record.answer ?? null, answered_at_ms: record.answered_at_ms ?? null};
}
function validRecord(record) {
  const answerOk = record.answer === null || ANSWERS.some(([value]) => value === record.answer);
  const timeOk = record.answered_at_ms === null || (Number.isInteger(record.answered_at_ms) && record.answered_at_ms >= 0);
  return answerOk && timeOk;
}
function loadState() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === null) return;
    const saved = JSON.parse(raw);
    if (Number.isInteger(saved.index) && saved.index >= 0 && saved.index < PACKET.items.length) index = saved.index;
    for (const [itemId, record] of Object.entries(saved.answers || {})) {
      if (itemIds.has(itemId) && validRecord(normalize(record))) answers[itemId] = normalize(record);
    }
  } catch (problem) {
    showMessage("Saved answers could not be read in this browser (" + problem.message + "). Export JSON regularly.");
  }
}
function save() {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({index: index, answers: answers}));
    return true;
  } catch (problem) {
    return null;
  }
}
function autosaveMessage(saved) {
  return saved ? "" : "Autosave is unavailable in this browser; export JSON before closing.";
}
function currentItem() { return PACKET.items[index]; }
function currentRecord() { return answers[currentItem().item_id] || null; }
function answered() { const record = currentRecord(); return record !== null && record.answer !== null; }

function setAnswer(value) {
  answers[currentItem().item_id] = {answer: value, answered_at_ms: Date.now()};
  const saved = save();
  renderChoices();
  showMessage(autosaveMessage(saved));
}
function goTo(next) {
  index = next;
  const saved = save();
  render();
  showMessage(autosaveMessage(saved));
}
function goNext() {
  if (!answered()) {
    showMessage("Choose PLAUSIBLE, IMPLAUSIBLE or CANNOT_TELL before moving on.");
    return;
  }
  if (index === PACKET.items.length - 1) {
    showMessage("Last item in this session. Export JSON when finished.");
    return;
  }
  goTo(index + 1);
}
function goPrevious() {
  if (index > 0) goTo(index - 1);
}

function renderItem() {
  const item = currentItem();
  document.getElementById("progress").textContent = "Item " + (index + 1) + " of " + PACKET.items.length;
  document.getElementById("reference").textContent = "Dataset reference: " + REFERENCE_TEXT[item.reference];
  item.images.forEach((picture, slot) => {
    const image = document.getElementById("image-" + slot);
    if (image.dataset.src !== picture.image) {
      image.dataset.src = picture.image;
      image.width = picture.width;
      image.height = picture.height;
      image.src = picture.image;
    }
    const box = document.getElementById("box-" + slot);
    box.style.left = (picture.bbox.x0 * 100) + "%";
    box.style.top = (picture.bbox.y0 * 100) + "%";
    box.style.width = ((picture.bbox.x1 - picture.bbox.x0) * 100) + "%";
    box.style.height = ((picture.bbox.y1 - picture.bbox.y0) * 100) + "%";
  });
}
function renderChoices() {
  const record = currentRecord();
  for (const button of document.querySelectorAll("button[data-value]")) {
    const pressed = Boolean(record) && record.answer === button.dataset.value;
    button.setAttribute("aria-pressed", String(pressed));
  }
  document.getElementById("previous").disabled = index === 0;
}
function render() {
  renderItem();
  renderChoices();
}

function buildChoices() {
  const container = document.getElementById("answer-choices");
  for (const [value, key] of ANSWERS) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.value = value;
    button.textContent = value + " ";
    const hint = document.createElement("span");
    hint.className = "key";
    hint.textContent = "[" + key + "]";
    button.appendChild(hint);
    button.addEventListener("click", () => setAnswer(value));
    container.appendChild(button);
  }
}

document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "Enter" || event.key === "ArrowRight") { event.preventDefault(); goNext(); return; }
  if (event.key === "ArrowLeft") { event.preventDefault(); goPrevious(); return; }
  const value = KEYS.get(event.key);
  if (value !== undefined) { event.preventDefault(); setAnswer(value); }
});
document.getElementById("next").addEventListener("click", goNext);
document.getElementById("previous").addEventListener("click", goPrevious);
for (const image of document.querySelectorAll(".frame img")) {
  image.addEventListener("error", () => {
    showMessage("An image could not be displayed. Export JSON and report the problem.");
  });
}
document.getElementById("export").addEventListener("click", () => {
  try {
    const items = [], unanswered = [];
    for (const item of PACKET.items) {
      const record = answers[item.item_id];
      if (record && record.answer !== null) {
        items.push({item_id: item.item_id, answer: record.answer, answered_at_ms: record.answered_at_ms});
      } else {
        unanswered.push(item.item_id);
      }
    }
    const payload = {schema_version: ANSWERS_SCHEMA, packet_id: PACKET.packet_id, exported_at_ms: Date.now(),
      items: items, unanswered_item_ids: unanswered};
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2) + "\n"], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "identity-audit-" + PACKET.packet_id + "-" + stamp + ".json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    showMessage("Exported " + items.length + " answered items; " + unanswered.length + " unanswered.");
  } catch (problem) {
    showMessage("Export failed: " + problem.message);
  }
});

loadState();
buildChoices();
render();
</script></html>'''


def render_identity_audit_page(packet: dict[str, Any]) -> str:
    """Render the blinded pair audit: two images per item and the dataset reference, with no other content."""
    public = _identity_audit_packet(packet)
    encoded = json.dumps(public, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _IDENTITY_AUDIT_HTML.replace("__PACKET__", encoded)

