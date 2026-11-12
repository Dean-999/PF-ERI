"""Render a self-contained, anonymous assessor familiarization page."""
from __future__ import annotations

import json
import math
import re
from typing import Any


_PACKET_KEYS = {
    "schema_version", "packet_id", "assessor_id", "rubric_version",
    "input_condition", "time_limit_minutes", "cases",
}
_OPAQUE_HEX = re.compile(r"[0-9a-fA-F]+\Z")
_ASSET = re.compile(r"images/([0-9a-fA-F]+)\.png\Z")


def _object(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{where} must contain exactly {', '.join(sorted(keys))}")
    return value


def _opaque_hex(value: Any, where: str) -> None:
    if not isinstance(value, str) or not _OPAQUE_HEX.fullmatch(value):
        raise ValueError(f"{where} must be an opaque hexadecimal identifier")


def _public_packet(packet: dict[str, Any]) -> dict[str, Any]:
    packet = _object(packet, _PACKET_KEYS, "packet")
    if packet["schema_version"] != "pferi.review_packet.1":
        raise ValueError("packet.schema_version is unsupported")
    _opaque_hex(packet["packet_id"], "packet.packet_id")
    if not isinstance(packet["assessor_id"], str) or packet["assessor_id"] not in {"assessor_a", "assessor_b"}:
        raise ValueError("packet.assessor_id must be assessor_a or assessor_b")
    if packet["rubric_version"] != "pferi.lateral_coat.1":
        raise ValueError("packet.rubric_version is unsupported")
    if packet["input_condition"] != "DATASET_MASK_BBOX_NATIVE_RGB":
        raise ValueError("packet.input_condition is unsupported")
    if type(packet["time_limit_minutes"]) is not int or packet["time_limit_minutes"] not in {30, 45}:
        raise ValueError("packet.time_limit_minutes must be 30 or 45")
    max_cases = 6 if packet["time_limit_minutes"] == 30 else 12
    cases = packet["cases"]
    if not isinstance(cases, list) or len(cases) > max_cases:
        raise ValueError(f"packet.cases must be a list of at most {max_cases} cases")

    public_cases = []
    case_ids = set()
    for index, case in enumerate(cases):
        case = _object(case, {"case_id", "images"}, f"packet.cases[{index}]")
        _opaque_hex(case["case_id"], f"packet.cases[{index}].case_id")
        if case["case_id"] in case_ids:
            raise ValueError("packet.case_id values must be unique")
        case_ids.add(case["case_id"])
        images = _object(case["images"], {"a", "b"}, f"packet.cases[{index}].images")
        public_images = {}
        for side in ("a", "b"):
            image = _object(
                images[side], {"asset", "width", "height"},
                f"packet.cases[{index}].images.{side}",
            )
            match = _ASSET.fullmatch(image["asset"]) if isinstance(image["asset"], str) else None
            if not match:
                raise ValueError(
                    f"packet.cases[{index}].images.{side}.asset must be images/<opaque-hex>.png"
                )
            if type(image["width"]) is not int or image["width"] <= 0:
                raise ValueError(f"packet.cases[{index}].images.{side}.width must be a positive integer")
            if type(image["height"]) is not int or image["height"] <= 0:
                raise ValueError(f"packet.cases[{index}].images.{side}.height must be a positive integer")
            public_images[side] = {
                "asset": image["asset"], "width": image["width"], "height": image["height"],
            }
        public_cases.append({"case_id": case["case_id"], "images": public_images})

    return {
        "schema_version": packet["schema_version"],
        "packet_id": packet["packet_id"],
        "assessor_id": packet["assessor_id"],
        "rubric_version": packet["rubric_version"],
        "input_condition": packet["input_condition"],
        "time_limit_minutes": packet["time_limit_minutes"],
        "cases": public_cases,
    }


_HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__PAGE_TITLE__</title>
  <style>
    :root { color-scheme: light; font: 16px/1.45 system-ui, sans-serif; color: #1e293b; background: #f5f7fa; }
    * { box-sizing: border-box; }
    body { margin: 0; }
    main { max-width: 1120px; margin: 0 auto; padding: 1.25rem; }
    h1, h2, h3, p { margin-top: 0; }
    h1 { margin-bottom: .35rem; font-size: 1.65rem; }
    h2 { font-size: 1.25rem; }
    h3 { margin: .15rem 0 .5rem; font-size: 1rem; }
    .card { background: white; border: 1px solid #cbd5e1; border-radius: .65rem; padding: 1rem; margin: 1rem 0; }
    .instructions { border-left: 4px solid #2563eb; }
    .instructions p:last-child { margin-bottom: 0; }
    .muted, .hint { color: #475569; }
    .status { font-weight: 650; }
    .status.error { color: #a11; }
    .status.good { color: #17623a; }
    nav { display: flex; flex-wrap: wrap; gap: .5rem; margin: 1rem 0; }
    button, select, textarea { font: inherit; }
    button, select { min-height: 2.5rem; }
    button { border: 1px solid #64748b; border-radius: .4rem; background: #fff; color: #172554; padding: .4rem .75rem; cursor: pointer; }
    button:hover:not(:disabled) { background: #eff6ff; }
    button:disabled { cursor: not-allowed; opacity: .55; }
    nav button[aria-current="page"] { border-color: #1d4ed8; box-shadow: inset 0 0 0 1px #1d4ed8; }
    label { display: block; font-weight: 600; margin: .45rem 0; }
    select { display: block; width: min(100%, 28rem); padding: .25rem .4rem; }
    textarea { display: block; width: 100%; min-height: 5rem; padding: .5rem; border: 1px solid #64748b; border-radius: .35rem; }
    .pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
    .image-card { min-width: 0; }
    .image-viewport { height: min(52vh, 520px); min-height: 230px; overflow: auto; border: 1px solid #94a3b8; background: #e2e8f0; position: relative; }
    .image-stage { position: relative; display: flex; width: 100%; height: 100%; align-items: center; justify-content: center; }
    .image-stage.native { width: max-content; height: max-content; min-width: 100%; min-height: 100%; align-items: flex-start; justify-content: flex-start; }
    .image-stage img { display: block; width: auto; height: auto; max-width: 100%; max-height: 100%; object-fit: contain; user-select: none; touch-action: none; }
    .image-stage.native img { max-width: none; max-height: none; }
    .region-box { display: none; position: absolute; border: 2px solid #facc15; background: rgb(250 204 21 / 12%); pointer-events: none; }
    .region-box.visible { display: block; }
    .image-stage.drawing img { cursor: crosshair; }
    .button-row { display: flex; flex-wrap: wrap; align-items: center; gap: .65rem; margin-top: .7rem; }
    .component { border-top: 1px solid #e2e8f0; margin-top: .75rem; padding-top: .45rem; }
    .error { color: #a11; }
    .structural { color: #475569; margin: .35rem 0; }
    @media (max-width: 760px) { .pair { grid-template-columns: 1fr; } main { padding: .75rem; } }
  </style>
</head>
<body>
<main>
  <header>
    <h1>__PAGE_TITLE__</h1>
    <p class="muted">__PAGE_PURPOSE__</p>
    <p id="review-status" class="status" role="status" aria-live="polite"></p>
  </header>
  <section class="card instructions" aria-label="Instructions">
    <p>Review up to __CASE_LIMIT__ pairs or __TIME_LIMIT_MINUTES__ minutes, whichever comes first. Stop and export unfinished work when either limit is reached.</p>
    <p>Make your judgments independently. Do not discuss cases until both assessors have saved their exports. Preserve your first export unchanged.</p>
    <p>No autosave. Download your answers before closing or reloading this page; unsaved work exists only in this open page.</p>
    <p>The first download ends this session. Keep the page open until downloaded; a re-download is identical.</p>
    <p>Do not decide whether the animals are the same or different. No model suggestions are provided.</p>
    <p>View the supplied native RGB crops without enhancement. Use fit-to-window or inspect at native 100%.</p>
    <p><strong>Candidate rubric:</strong> The target is the lateral torso from shoulder to haunch; exclude the head, tail, and limbs.</p>
    <p><strong>Flank visibility:</strong> YES means a lateral-torso patch can be located; even a small locatable patch counts. Judge marking detail and shared extent separately. NO means the admitted view clearly excludes or fully obscures the region; UNKNOWN means anatomy, occlusion, or truncation prevents deciding.</p>
    <p><strong>Marking detail:</strong> YES means marking boundaries and local layout, or a clear absence of markings, can be assessed. NO means the located patch is unreadable. UNKNOWN means the region or detail cannot be resolved. Assess overexposure within the indicated patch; a bright area alone does not establish unreadability.</p>
    <p><strong>Same side:</strong> Judge from visible anatomy, not facing direction alone or matching coat patterns. Use UNKNOWN when a frontal view leaves the side relation unresolved; NO requires visible support for opposite sides.</p>
    <p><strong>Common extent:</strong> YES requires overlapping anatomy on the same side and a written anatomical reason identifying the visible portion in each image and their overlap. Similar boxes or spots are insufficient. Opposite sides require NO. A note about blur or exposure alone supplies no overlap basis.</p>
  </section>
  <section class="card" aria-label="Review progress">
    <p id="case-progress"></p>
    <p id="time-remaining"></p>
    <nav id="case-navigation" aria-label="Cases"></nav>
  </section>
  <section id="case-panel" class="card" aria-live="polite"></section>
  <section class="card" aria-label="Export">
    <p>After you explicitly choose prior exposure for a case, export is available at any time. Unfinished started cases are exported as INCOMPLETE with null components; add a brief note before exporting. Cases not started are omitted. Session wall time runs from page load through download, including idle time; it does not measure attention.</p>
    <button id="export-answers" type="button">Download JSON answers</button>
    <p id="export-message" class="status" role="status" aria-live="polite"></p>
  </section>
</main>
<script>
"use strict";
const PACKET = __PACKET__;
const ANSWER_SCHEMA = "pferi.review_answers.1";
const STATES = ["YES", "NO", "UNKNOWN"];
const LIMIT_MS = __TIME_LIMIT_MINUTES__ * 60 * 1000;
const pageStartedAt = clockNow();
const drafts = PACKET.cases.map(() => ({
  started: false, activeSince: null, elapsed_ms: 0, prior_exposure: "", a: emptyImage(), b: emptyImage(),
  same_side: "", common_extent: "", reason: "", locked: null, fit: { a: true, b: true },
}));
let currentIndex = -1;
let finished = PACKET.cases.length === 0;
let exportCount = 0;
let firstExportPayload = null;
let activeDraw = null;
let refreshCurrentCase = () => {};
let regionBoxUpdates = [];
window.addEventListener("resize", () => regionBoxUpdates.forEach((update) => update()));

function emptyImage() { return { visibility: "", detail: "", region: null }; }
function clockNow() {
  const value = performance.now();
  if (!Number.isFinite(value)) throw new Error("The review clock returned a non-finite value.");
  return value;
}
function element(tag, text, className) {
  const value = document.createElement(tag);
  if (text !== undefined) value.textContent = text;
  if (className) value.className = className;
  return value;
}
function addOptions(select) {
  const blank = document.createElement("option");
  blank.value = "";
  blank.textContent = "Choose a response";
  select.append(blank);
  for (const state of STATES) {
    const option = document.createElement("option");
    option.value = state;
    option.textContent = state;
    select.append(option);
  }
}
function addSelect(parent, labelText, value, onChange) {
  const label = element("label", labelText);
  const select = document.createElement("select");
  addOptions(select);
  select.value = value;
  select.addEventListener("change", () => onChange(select.value));
  label.append(select);
  parent.append(label);
  return select;
}
function markStarted(state) {
  state.started = true;
}
function pauseCaseTimer(state, now) {
  if (state.activeSince === null) return;
  const interval = now - state.activeSince;
  const total = state.elapsed_ms + interval;
  if (!Number.isFinite(interval) || interval < 0 || !Number.isFinite(total)) {
    throw new Error("The case timer returned an invalid elapsed duration.");
  }
  state.elapsed_ms = total;
  state.activeSince = null;
}
function elapsedSeconds(state, now = clockNow()) {
  const active = state.activeSince === null ? 0 : now - state.activeSince;
  const milliseconds = state.elapsed_ms + active;
  const seconds = milliseconds / 1000;
  if (!Number.isFinite(active) || active < 0 || !Number.isFinite(milliseconds) || milliseconds < 0 ||
      !Number.isFinite(seconds) || seconds < 0) {
    throw new Error("The case timer returned an invalid elapsed duration.");
  }
  return seconds;
}
function sessionWallSeconds(now = clockNow()) {
  const seconds = (now - pageStartedAt) / 1000;
  if (!Number.isFinite(seconds) || seconds < 0) {
    throw new Error("The session clock returned an invalid elapsed duration.");
  }
  return seconds;
}
function lockedCount() { return drafts.filter((state) => state.locked).length; }
function allCasesLocked() { return drafts.length > 0 && lockedCount() === drafts.length; }
function reviewStopped() {
  if (!finished && (allCasesLocked() || clockNow() - pageStartedAt >= LIMIT_MS)) finished = true;
  return finished;
}
function canEdit(state) { return firstExportPayload === null && !state.locked && !reviewStopped(); }
function updateProgress() {
  const wasFinished = finished;
  const stopped = reviewStopped();
  const exported = firstExportPayload !== null;
  if (!wasFinished && stopped) refreshCurrentCase();
  const available = PACKET.cases.length;
  document.getElementById("case-progress").textContent = available
    ? `Case ${currentIndex + 1} of ${available} available`
    : "No cases are available in this packet.";
  const remainingMs = Math.max(0, LIMIT_MS - (clockNow() - pageStartedAt));
  const minutes = Math.floor(remainingMs / 60000);
  const seconds = Math.floor((remainingMs % 60000) / 1000);
  document.getElementById("time-remaining").textContent = !available
    ? "No review cases are available."
    : exported
      ? "The first download ended this session. Re-download uses the same saved answers."
    : stopped
      ? (allCasesLocked() ? "All supplied cases are locked. Export is available." : `The ${PACKET.time_limit_minutes}-minute limit has been reached. Add a brief note to any unfinished started case, then export.`)
    : `Time remaining: ${minutes}:${String(seconds).padStart(2, "0")}`;
  document.getElementById("review-status").textContent = exported
    ? "The first download ended this session. Judgments are frozen; navigation and image scaling remain available."
    : stopped
      ? (available ? "Review stopped. Component judgments are disabled; you may add a brief note to an unfinished started case and export." : "No review cases are available.")
    : "Choose prior exposure before entering judgments.";
  const status = document.getElementById("review-status");
  status.className = stopped || exported ? "status good" : "status";
  document.getElementById("export-answers").disabled = !drafts.some((state) => state.started);
  updateNavigation();
}
function updateNavigation() {
  const navigation = document.getElementById("case-navigation");
  if (navigation.children.length !== PACKET.cases.length) {
    navigation.replaceChildren();
    PACKET.cases.forEach((_, index) => {
      const button = element("button");
      button.type = "button";
      button.addEventListener("click", () => showCase(index));
      navigation.append(button);
    });
  }
  PACKET.cases.forEach((_, index) => {
    const state = drafts[index];
    const status = state.locked ? "COMPLETE" : state.started ? "IN PROGRESS" : "NOT STARTED";
    const button = navigation.children[index];
    const label = `Case ${index + 1}: ${status}`;
    if (button.textContent !== label) button.textContent = label;
    if (index === currentIndex) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
}
function setExportMessage(message, isError = false) {
  const target = document.getElementById("export-message");
  target.textContent = message;
  target.className = isError ? "status error" : "status";
}
function getExportPayload(answers) {
  return firstExportPayload === null ? JSON.stringify(answers, null, 2) : firstExportPayload;
}
function freezeExportPayload(payload) {
  if (firstExportPayload === null) firstExportPayload = payload;
}
function downloadPayload(payload) {
  const blob = new Blob([payload], { type: "application/json" });
  const href = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = href;
  exportCount += 1;
  link.download = `pferi-review-answers-${PACKET.packet_id}-${PACKET.assessor_id}-${Date.now()}-${exportCount}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}
function roundRegion(value) { return Math.min(1, Math.max(0, value)); }
function updateRegionBox(img, box, region) {
  if (!region || !img.complete || !img.naturalWidth) {
    box.classList.remove("visible");
    return;
  }
  const imageRect = img.getBoundingClientRect();
  const stageRect = box.parentElement.getBoundingClientRect();
  box.style.left = `${imageRect.left - stageRect.left + region[0] * imageRect.width}px`;
  box.style.top = `${imageRect.top - stageRect.top + region[1] * imageRect.height}px`;
  box.style.width = `${(region[2] - region[0]) * imageRect.width}px`;
  box.style.height = `${(region[3] - region[1]) * imageRect.height}px`;
  box.classList.add("visible");
}
function validComponents(state) {
  for (const side of ["a", "b"]) {
    const image = state[side];
    if (!STATES.includes(image.visibility)) return `${side.toUpperCase()}: choose visibility.`;
    if (image.visibility === "YES") {
      if (!STATES.includes(image.detail)) return `${side.toUpperCase()}: choose detail.`;
      if (!Array.isArray(image.region) || image.region.length !== 4 ||
          !image.region.every(Number.isFinite) || image.region[0] < 0 || image.region[1] < 0 ||
          image.region[2] > 1 || image.region[3] > 1 ||
          image.region[0] >= image.region[2] || image.region[1] >= image.region[3]) {
        return `${side.toUpperCase()}: draw a non-empty region box inside the image.`;
      }
    } else if (image.detail !== "UNKNOWN" || image.region !== null) {
      return `${side.toUpperCase()}: detail must be UNKNOWN and region must be empty when visibility is ${image.visibility}.`;
    }
  }
  if (!STATES.includes(state.same_side)) return "Choose same-side relation.";
  if (!STATES.includes(state.common_extent)) return "Choose common anatomical extent.";
  if (state.common_extent === "YES" &&
      (state.a.visibility !== "YES" || state.b.visibility !== "YES" || state.same_side !== "YES")) {
    return "Common extent can be YES only when both regions are visible and same side is YES.";
  }
  if (state.same_side === "NO" && state.common_extent !== "NO") {
    return "The sides are opposite. Choose NO for common anatomical extent; the page will not fill it in.";
  }
  return "";
}
function refreshValidation(state, validation) {
  let message = "";
  if (!state.prior_exposure) message = "Choose prior exposure before entering judgments.";
  else if (!state.reason.trim()) message = "Add one brief reason or note before locking or exporting this case.";
  else message = validComponents(state);
  validation.textContent = message;
  validation.className = message ? "status error" : "status good";
  return !message;
}
function makeImageCard(side, imageData, state, enabled) {
  const card = element("article", undefined, "image-card");
  card.append(element("h3", `Image ${side.toUpperCase()}`));
  const viewport = element("div", undefined, "image-viewport");
  const stage = element("div", undefined, "image-stage");
  const img = document.createElement("img");
  img.src = imageData.asset;
  img.alt = `Anonymous image ${side.toUpperCase()}`;
  img.draggable = false;
  const box = element("div", undefined, "region-box");
  box.setAttribute("aria-hidden", "true");
  stage.append(img, box);
  viewport.append(stage);
  card.append(viewport);
  const controls = element("div", undefined, "button-row");
  const mode = element("button", state.fit[side] ? "Native 100%" : "Fit to window");
  mode.type = "button";
  mode.setAttribute("aria-label", `Switch image ${side.toUpperCase()} viewing scale`);
  mode.addEventListener("click", () => {
    state.fit[side] = !state.fit[side];
    stage.classList.toggle("native", !state.fit[side]);
    mode.textContent = state.fit[side] ? "Native 100%" : "Fit to window";
    mode.setAttribute("aria-label", `Switch image ${side.toUpperCase()} viewing scale`);
    updateRegionBox(img, box, state[side].region);
  });
  controls.append(mode);
  const regionStatus = element("span", "No region drawn.", "hint");
  let imageFailed = false;
  const clearRegion = element("button", "Clear region");
  clearRegion.type = "button";
  clearRegion.addEventListener("click", () => {
    if (!enabled()) return;
    state[side].region = null;
    updateRegionBox(img, box, null);
    regionStatus.textContent = "No region drawn.";
    markStarted(state);
    validationUpdate();
  });
  controls.append(clearRegion, regionStatus);
  card.append(controls);
  let validationUpdate = () => {};
  img.addEventListener("load", () => updateRegionBox(img, box, state[side].region));
  img.addEventListener("error", () => {
    imageFailed = true;
    regionStatus.textContent = "Image could not be loaded. This case cannot be completed.";
    regionStatus.className = "error";
  });
  regionBoxUpdates.push(() => updateRegionBox(img, box, state[side].region));
  function setRegionFromPointer(pointer) {
    const rect = img.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return [
      roundRegion((pointer.clientX - rect.left) / rect.width),
      roundRegion((pointer.clientY - rect.top) / rect.height),
    ];
  }
  img.addEventListener("pointerdown", (event) => {
    if (!enabled() || state[side].visibility !== "YES" || !img.naturalWidth) return;
    const point = setRegionFromPointer(event);
    if (!point) return;
    event.preventDefault();
    activeDraw = { img, start: point, end: point };
    stage.classList.add("drawing");
    img.setPointerCapture(event.pointerId);
    updateRegionBox(img, box, [point[0], point[1], point[0], point[1]]);
  });
  img.addEventListener("pointermove", (event) => {
    if (!activeDraw || activeDraw.img !== img) return;
    activeDraw.end = setRegionFromPointer(event);
    const { start, end } = activeDraw;
    updateRegionBox(img, box, [Math.min(start[0], end[0]), Math.min(start[1], end[1]),
      Math.max(start[0], end[0]), Math.max(start[1], end[1])]);
  });
  img.addEventListener("pointerup", (event) => {
    if (!activeDraw || activeDraw.img !== img) return;
    const drawing = activeDraw;
    activeDraw = null;
    stage.classList.remove("drawing");
    const end = setRegionFromPointer(event) || drawing.end;
    const region = [Math.min(drawing.start[0], end[0]), Math.min(drawing.start[1], end[1]),
      Math.max(drawing.start[0], end[0]), Math.max(drawing.start[1], end[1])];
    if (region[0] < region[2] && region[1] < region[3]) {
      state[side].region = region;
      regionStatus.textContent = "Region box recorded.";
      regionStatus.className = "hint";
      markStarted(state);
    } else {
      updateRegionBox(img, box, state[side].region);
      regionStatus.textContent = "Drag a non-empty rectangle inside the image.";
      regionStatus.className = "error";
    }
    validationUpdate();
  });
  img.addEventListener("pointercancel", () => {
    if (!activeDraw || activeDraw.img !== img) return;
    activeDraw = null;
    stage.classList.remove("drawing");
    updateRegionBox(img, box, state[side].region);
    regionStatus.textContent = "Region drawing was canceled.";
    regionStatus.className = "error";
    validationUpdate();
  });
  stage.classList.toggle("native", !state.fit[side]);
  updateRegionBox(img, box, state[side].region);
  return {
    card,
    setValidationUpdate(callback) { validationUpdate = callback; },
    updateVisibility() {
      const canDraw = enabled() && state[side].visibility === "YES";
      stage.classList.toggle("drawing", false);
      clearRegion.disabled = !enabled() || state[side].visibility !== "YES";
      if (!imageFailed) regionStatus.textContent = state[side].region ? "Region box recorded." : "No region drawn.";
      updateRegionBox(img, box, state[side].region);
      img.style.cursor = canDraw ? "crosshair" : "default";
    },
  };
}
function showCase(index) {
  if (index < 0 || index >= PACKET.cases.length) return;
  const now = clockNow();
  if (currentIndex >= 0) pauseCaseTimer(drafts[currentIndex], now);
  currentIndex = index;
  refreshCurrentCase = () => {};
  regionBoxUpdates = [];
  const caseData = PACKET.cases[index];
  const state = drafts[index];
  if (!state.locked && firstExportPayload === null) state.activeSince = now;
  const panel = document.getElementById("case-panel");
  panel.replaceChildren();
  panel.append(element("h2", `Pair ${index + 1}`));
  if (state.locked) {
    panel.append(element("p", "This completed judgment is locked and cannot be changed.", "status good"));
    panel.append(element("p", `Reason: ${state.locked.reason}`));
    panel.append(element("p", "Export your saved judgment when ready."));
    updateProgress();
    return;
  }

  const priorCard = element("section", undefined, "component");
  const priorSelect = addSelect(priorCard, "Prior exposure or recognition of this pair?", state.prior_exposure, (value) => {
    if (!canEdit(state)) return;
    if (state.started && !value) {
      priorSelect.value = state.prior_exposure;
      return;
    }
    state.prior_exposure = value;
    if (value) markStarted(state);
    updateControls();
  });
  priorCard.append(element("p", "Choose YES, NO, or UNKNOWN before the judgment inputs are enabled."));
  panel.append(priorCard);

  const pair = element("div", undefined, "pair");
  const imageCards = {};
  for (const side of ["a", "b"]) {
    const result = makeImageCard(side, caseData.images[side], state, () => Boolean(state.prior_exposure) && canEdit(state));
    imageCards[side] = result;
    pair.append(result.card);
  }
  panel.append(pair);

  const imageInputs = {};
  for (const side of ["a", "b"]) {
    const section = element("section", undefined, "component");
    section.append(element("h3", `Image ${side.toUpperCase()} judgment`));
    const visibility = addSelect(section, "Flank visibility", state[side].visibility, (value) => {
      if (!state.prior_exposure || !canEdit(state)) return;
      const previous = state[side].visibility;
      state[side].visibility = value;
      if (value === "YES") {
        if (previous !== "YES") state[side].detail = "";
      } else if (value === "NO" || value === "UNKNOWN") {
        state[side].detail = "UNKNOWN";
        state[side].region = null;
      } else {
        state[side].detail = "";
        state[side].region = null;
      }
      markStarted(state);
      updateControls();
    });
    const detail = addSelect(section, "Marking detail", state[side].detail, (value) => {
      if (!state.prior_exposure || !canEdit(state)) return;
      state[side].detail = value;
      markStarted(state);
      updateControls();
    });
    const structural = element("p", "", "structural");
    section.append(structural);
    const regionHelp = element("p", "When visibility is YES, draw a rectangle around the visible flank patch on the image. The box records an inspection region only.", "hint");
    section.append(regionHelp);
    imageInputs[side] = { visibility, detail, structural };
    panel.append(section);
  }

  const pairInputs = element("section", undefined, "component");
  pairInputs.append(element("h3", "Pair judgment"));
  const sameSide = addSelect(pairInputs, "Same anatomical side", state.same_side, (value) => {
    if (!state.prior_exposure || !canEdit(state)) return;
    state.same_side = value;
    markStarted(state);
    updateControls();
  });
  const extent = addSelect(pairInputs, "Common anatomical extent", state.common_extent, (value) => {
    if (!state.prior_exposure || !canEdit(state)) return;
    state.common_extent = value;
    markStarted(state);
    updateControls();
  });
  const relationHelp = element("p", "", "hint");
  pairInputs.append(relationHelp);
  panel.append(pairInputs);

  const reasonLabel = element("label", "One reason or note for this case");
  const reason = document.createElement("textarea");
  reason.placeholder = "For common extent YES: Image A covers ...; Image B covers ...; their visible anatomical overlap is ... . Describe detail limitations separately.";
  reason.value = state.reason;
  reason.addEventListener("input", () => {
    if (!state.prior_exposure || state.locked || firstExportPayload !== null) return;
    state.reason = reason.value;
    markStarted(state);
    updateControls();
  });
  reasonLabel.append(reason);
  panel.append(reasonLabel);

  const validation = element("p", "", "status error");
  validation.setAttribute("role", "status");
  validation.setAttribute("aria-live", "polite");
  panel.append(validation);
  const lock = element("button", "Complete and lock this case");
  lock.type = "button";
  lock.addEventListener("click", () => {
    if (!canEdit(state)) return;
    if (!refreshValidation(state, validation) || !state.prior_exposure || !state.started) return;
    for (const side of ["a", "b"]) {
      const img = imageCards[side].card.querySelector("img");
      if (!img.complete || !img.naturalWidth) {
        validation.textContent = `Image ${side.toUpperCase()} is not available; this case cannot be completed.`;
        validation.className = "status error";
        return;
      }
    }
    let now;
    let elapsed_seconds;
    try {
      now = clockNow();
      pauseCaseTimer(state, now);
      elapsed_seconds = elapsedSeconds(state, now);
    } catch (error) {
      validation.textContent = error.message;
      validation.className = "status error";
      return;
    }
    state.locked = {
      prior_exposure: state.prior_exposure,
      elapsed_seconds,
      components: {
        a: { ...state.a, region: state.a.region ? [...state.a.region] : null },
        b: { ...state.b, region: state.b.region ? [...state.b.region] : null },
        same_side: state.same_side,
        common_extent: state.common_extent,
      },
      reason: state.reason.trim(),
    };
    showCase(index);
  });
  const navigation = element("div", undefined, "button-row");
  const previous = element("button", "Previous case");
  previous.type = "button";
  previous.disabled = index === 0;
  previous.addEventListener("click", () => showCase(index - 1));
  const next = element("button", "Next case");
  next.type = "button";
  next.disabled = index === PACKET.cases.length - 1;
  next.addEventListener("click", () => showCase(index + 1));
  navigation.append(previous, next, lock);
  panel.append(navigation);

  function updateControls(refreshStatus = true) {
    const editable = canEdit(state);
    const enabled = Boolean(state.prior_exposure) && editable;
    const canAddNote = firstExportPayload === null && !state.locked && Boolean(state.prior_exposure);
    priorSelect.disabled = !editable;
    for (const side of ["a", "b"]) {
      const image = state[side];
      const input = imageInputs[side];
      input.visibility.disabled = !enabled;
      input.detail.disabled = !enabled || image.visibility !== "YES";
      input.detail.value = image.detail;
      input.structural.textContent = image.visibility === "NO" || image.visibility === "UNKNOWN"
        ? `Detail is explicitly recorded as UNKNOWN because visibility is ${image.visibility}; this is structural N/A.`
        : image.visibility === "YES" ? "Choose detail after locating the visible patch." : "Choose visibility to enable detail judgment.";
      imageCards[side].updateVisibility();
    }
    sameSide.disabled = !enabled;
    extent.disabled = !enabled;
    reason.disabled = !canAddNote;
    lock.disabled = !enabled;
    relationHelp.textContent = state.same_side === "NO"
      ? "The sides are opposite. Explicitly choose NO for common extent; it will not be filled in automatically."
      : state.common_extent === "YES" &&
        (state.a.visibility !== "YES" || state.b.visibility !== "YES" || state.same_side !== "YES")
        ? "Common extent YES requires visibility YES for both images and same-side YES."
        : "A common extent YES requires both visible regions and the same-side judgment YES.";
    sameSide.value = state.same_side;
    extent.value = state.common_extent;
    const valid = refreshValidation(state, validation);
    if (reviewStopped()) {
      validation.textContent = "Review stopped. Export this unfinished case with a brief note, or export your completed judgments.";
      validation.className = "status";
    }
    if (refreshStatus) updateProgress();
    return valid;
  }
  imageCards.a.setValidationUpdate(updateControls);
  imageCards.b.setValidationUpdate(updateControls);
  refreshCurrentCase = () => updateControls(false);
  updateControls();
}

function exportAnswers() {
  if (firstExportPayload !== null) {
    try {
      downloadPayload(firstExportPayload);
    } catch (error) {
      setExportMessage(error.message, true);
      return;
    }
    setExportMessage("Re-downloaded the original answers. This session remains frozen.");
    return;
  }
  reviewStopped();
  if (!drafts.some((state) => state.started)) {
    setExportMessage("Choose prior exposure for a case before exporting answers.", true);
    return;
  }
  for (let index = 0; index < drafts.length; index += 1) {
    const state = drafts[index];
    if (!state.started) continue;
    if (!state.prior_exposure) {
      setExportMessage(`Case ${index + 1} has no explicit prior-exposure response and was not started.`, true);
      return;
    }
    if (!state.reason.trim()) {
      setExportMessage(`Add a brief note to case ${index + 1} before exporting unfinished work.`, true);
      if (!state.locked && index !== currentIndex) showCase(index);
      const reason = document.querySelector("#case-panel textarea");
      if (reason && !state.locked) reason.focus();
      return;
    }
  }
  let stoppedAt;
  try {
    stoppedAt = clockNow();
    if (currentIndex >= 0) pauseCaseTimer(drafts[currentIndex], stoppedAt);
  } catch (error) {
    setExportMessage(error.message, true);
    return;
  }
  const judgments = [];
  for (let index = 0; index < drafts.length; index += 1) {
    const state = drafts[index];
    if (!state.started) continue;
    const locked = state.locked;
    let elapsed_seconds;
    try {
      elapsed_seconds = locked ? locked.elapsed_seconds : elapsedSeconds(state, stoppedAt);
    } catch (error) {
      setExportMessage(error.message, true);
      return;
    }
    judgments.push({
      case_id: PACKET.cases[index].case_id,
      prior_exposure: locked ? locked.prior_exposure : state.prior_exposure,
      elapsed_seconds,
      status: locked ? "COMPLETE" : "INCOMPLETE",
      components: locked ? locked.components : null,
      reason: locked ? locked.reason : state.reason.trim(),
    });
  }
  let session_wall_seconds;
  try {
    session_wall_seconds = sessionWallSeconds(stoppedAt);
  } catch (error) {
    setExportMessage(error.message, true);
    return;
  }
  const answers = {
    schema_version: ANSWER_SCHEMA,
    packet_id: PACKET.packet_id,
    assessor_id: PACKET.assessor_id,
    session_wall_seconds,
    judgments,
  };
  const payload = getExportPayload(answers);
  try {
    downloadPayload(payload);
  } catch (error) {
    const active = currentIndex >= 0 ? drafts[currentIndex] : null;
    if (active && !active.locked && active.activeSince === null) active.activeSince = clockNow();
    setExportMessage(error.message, true);
    return;
  }
  freezeExportPayload(payload);
  activeDraw = null;
  refreshCurrentCase();
  setExportMessage(`Downloaded ${judgments.length} started judgment(s). This first download ends the session; keep the page open until downloaded. Re-downloads are identical. Do not discuss cases until both assessors have saved their files.`);
}

document.getElementById("export-answers").addEventListener("click", exportAnswers);
if (PACKET.cases.length) showCase(0);
else document.getElementById("case-panel").textContent = "No cases are available. Nothing has been started or recorded.";
updateProgress();
setInterval(updateProgress, 1000);
</script>
</body>
</html>
'''


def render_review_page(packet: dict[str, Any]) -> str:
    """Return an offline HTML page containing only the anonymous packet fields."""
    public_packet = _public_packet(packet)
    encoded = json.dumps(public_packet, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    case_limit = "six" if public_packet["time_limit_minutes"] == 30 else "twelve"
    page_title, page_purpose = (
        (
            "Anonymous pair familiarization",
            "Candidate-rubric familiarization only. This exercise does not establish rubric qualification, accuracy, or statistical validity.",
        )
        if public_packet["time_limit_minutes"] == 30 else
        (
            "Anonymous pair evidence review",
            "Full-component measurability and review-cost check only. This exercise does not establish rubric qualification, accuracy, or statistical validity.",
        )
    )
    return (
        _HTML.replace("__PACKET__", encoded)
        .replace("__PAGE_TITLE__", page_title)
        .replace("__PAGE_PURPOSE__", page_purpose)
        .replace("__CASE_LIMIT__", case_limit)
        .replace("__TIME_LIMIT_MINUTES__", str(public_packet["time_limit_minutes"]))
    )


def render_witness_region_page(packet: dict[str, Any]) -> str:
    """Show one endpoint per pair to one proposer, without pair relationships."""
    _object(packet, {"schema_version", "packet_id", "assessor_id", "rubric_version",
                     "input_condition", "time_limit_minutes", "images"}, "packet")
    if (packet["schema_version"] != "pferi.witness_region_packet.1"
            or packet["assessor_id"] not in {"assessor_a", "assessor_b"}
            or packet["rubric_version"] != "pferi.lateral_coat.1"
            or packet["input_condition"] != "DATASET_MASK_BBOX_NATIVE_RGB"
            or type(packet["time_limit_minutes"]) is not int or packet["time_limit_minutes"] != 45):
        raise ValueError("unsupported witness region packet condition")
    _opaque_hex(packet["packet_id"], "packet.packet_id")
    if not isinstance(packet["images"], list) or not 1 <= len(packet["images"]) <= 12:
        raise ValueError("witness packet requires one to twelve images")
    identifiers, assets = set(), set()
    for row in packet["images"]:
        _object(row, {"item_id", "asset", "width", "height"}, "image")
        _opaque_hex(row["item_id"], "image.item_id")
        if (not isinstance(row["asset"], str) or not _ASSET.fullmatch(row["asset"])
                or row["asset"] in assets or row["item_id"] in identifiers):
            raise ValueError("witness images need distinct opaque IDs and local PNG assets")
        if any(type(row[key]) is not int or row[key] <= 0 for key in ("width", "height")):
            raise ValueError("witness image dimensions must be positive integers")
        identifiers.add(row["item_id"])
        assets.add(row["asset"])
    encoded = json.dumps(packet, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return _WITNESS_REGION_HTML.replace("__PACKET__", encoded).replace("__ASSESSOR__", packet["assessor_id"][-1].upper())


_WITNESS_REGION_HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Independent image region proposals</title>
<style>
body{font:16px system-ui;max-width:1000px;margin:24px auto;padding:0 16px}button,input,select,textarea{font:inherit;margin:4px;padding:6px}section{border-top:1px solid #aaa;padding:16px 0}textarea{display:block;width:95%;min-height:60px}.frame{position:relative;width:max-content;max-width:100%}.frame img{display:block;max-width:100%;height:auto;touch-action:none}.box{position:absolute;border:3px solid #00a65a;box-sizing:border-box;pointer-events:none}input[type=number]{width:85px}#message{color:#a00}button{cursor:pointer}
</style>
<h1>Independent image region proposals</h1>
<p>Assessor __ASSESSOR__ only. Start the clock before reading the instructions. Do not inspect private files, identify animals, seek a partner image, discuss proposals, or view model outputs. Use one uninterrupted session; do not reload, reopen or adjust the system clock. No autosave. Preserve the first export unchanged.</p>
<label>Setup time already spent (seconds) <input id="setup" type="number" min="0" max="2700" step="any" required></label>
<button id="start">Start assessment clock</button><strong id="clock" role="status"></strong>
<div id="work" hidden>
<p>Propose one broad region containing the available lateral torso from shoulder to haunch, as supported by this image. Use visible anatomy. Do not restrict the region to hide potentially comparable anatomy. A box is an admissible inspection region, not a unique ground-truth box. Do not judge pair overlap here.</p>
<p>Drag a rectangle, or enter normalized native-crop coordinates (0 to 1). Record visible anatomical anchors, the portion included, crop/occlusion limits and uncertain alternatives. Do not invent hidden boundaries. If no defensible region can be proposed, choose unresolved or no admissible region; neither is a biological NO or UNKNOWN label.</p>
<p>The 45-minute allowance covers all of your phases, including setup and later pair review. This phase consumes that same allowance. Stop sooner to leave time for later phases. All attempts, including unfinished ones, remain in the export.</p>
<div id="items"></div></div>
<p id="message" role="alert"></p><button id="save" disabled>End phase and download original answers</button>
<script>
const PACKET=__PACKET__;
let started=null,ended=null,frozen=null,setupSeconds=null;
const records=PACKET.images.map(item=>({item_id:item.item_id,status:"UNASSESSED",region:null,prior_exposure:"",support:"",uncertainty:"",delivery_failed:false}));
function regionValid(region){return Array.isArray(region)&&region.length===4&&region.every(Number.isFinite)&&region.every(v=>v>=0&&v<=1)&&region[0]<region[2]&&region[1]<region[3];}
function phaseExport(now){return {schema_version:"pferi.witness_region_answers.1",packet_id:PACKET.packet_id,assessor_id:PACKET.assessor_id,rubric_version:PACKET.rubric_version,input_condition:PACKET.input_condition,phase:"IMAGE_REGION_PROPOSAL",started_at_utc:new Date(started).toISOString(),ended_at_utc:new Date(now).toISOString(),setup_seconds:setupSeconds,session_wall_seconds:(now-started)/1000,total_assessor_seconds:setupSeconds+(now-started)/1000,records:JSON.parse(JSON.stringify(records))};}
function editable(){return started!==null&&ended===null&&setupSeconds*1000+Date.now()-started<45*60*1000;}
function add(tag,parent,text){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;parent.appendChild(e);return e;}
function select(parent,label,choices,change){const l=add("label",parent,label),e=add("select",l);choices.forEach(([value,text])=>{const o=add("option",e,text);o.value=value;});e.onchange=()=>{if(editable())change(e.value);};return e;}
PACKET.images.forEach((item,index)=>{
 const r=records[index],s=add("section",document.getElementById("items"));add("h2",s,`Image ${index+1} of ${records.length}`);
 select(s,"Prior exposure ",[["","Choose"],["NO_RECALL","No recall"],["RECALL","Recall seeing this image"],["UNCERTAIN","Uncertain"]],v=>r.prior_exposure=v);
 const state=select(s,"Region status ",[["UNASSESSED","Unassessed"],["PROPOSED","Proposed region"],["UNRESOLVED","Unresolved"],["NO_ADMISSIBLE_REGION","No admissible region"]],v=>{r.status=v;if(v!=="PROPOSED"){r.region=null;fields.forEach(e=>e.value="");paint();}});
 const frame=add("div",s);frame.className="frame";const img=add("img",frame);img.src=item.asset;img.alt=`Anonymous image ${index+1}`;img.draggable=false;
 const box=add("div",frame);box.className="box";box.hidden=true;
 img.onerror=()=>{r.delivery_failed=true;document.getElementById("message").textContent="Image delivery failed. Preserve the failure; do not replace the image.";};
 const fields=["x0","y0","x1","y1"].map(name=>{const l=add("label",s,`${name} `),e=add("input",l);e.type="number";e.min=0;e.max=1;e.step="any";e.setAttribute("aria-label",`Image ${index+1} ${name}`);e.oninput=()=>{if(!editable())return;r.region=fields.map(f=>f.value===""?NaN:Number(f.value));r.status="PROPOSED";state.value=r.status;paint();};return e;});
 function paint(){box.hidden=!regionValid(r.region);if(!box.hidden){const [x0,y0,x1,y1]=r.region;Object.assign(box.style,{left:x0*100+"%",top:y0*100+"%",width:(x1-x0)*100+"%",height:(y1-y0)*100+"%"});}}
 let origin=null,previous=null;
 function point(e){const b=img.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-b.left)/b.width)),Math.max(0,Math.min(1,(e.clientY-b.top)/b.height))];}
 img.onpointerdown=e=>{if(!editable()||!img.naturalWidth)return;origin=point(e);previous=r.region;img.setPointerCapture(e.pointerId);e.preventDefault();};
 img.onpointermove=e=>{if(!origin||!editable())return;const p=point(e);r.region=[Math.min(origin[0],p[0]),Math.min(origin[1],p[1]),Math.max(origin[0],p[0]),Math.max(origin[1],p[1])];paint();};
 function finish(e){if(!origin)return;img.releasePointerCapture(e.pointerId);origin=null;if(!regionValid(r.region))r.region=previous;else{r.status="PROPOSED";state.value=r.status;}fields.forEach((f,i)=>f.value=r.region?r.region[i]:"");paint();}
 img.onpointerup=finish;img.onpointercancel=e=>{r.region=previous;finish(e);};
 ["support","uncertainty"].forEach(key=>{const l=add("label",s,key==="support"?"Visible anatomical support and boundaries":"Uncertainty / unresolved alternatives"),e=add("textarea",l);e.setAttribute("aria-label",`Image ${index+1} ${key}`);e.oninput=()=>{if(editable())r[key]=e.value;};});
});
document.getElementById("start").onclick=()=>{if(started!==null)return;const value=document.getElementById("setup").value;setupSeconds=Number(value);if(value===""||!Number.isFinite(setupSeconds)||setupSeconds<0||setupSeconds>=2700){document.getElementById("message").textContent="Enter setup seconds below 2700; do not restart an exhausted allowance.";return;}started=Date.now();document.getElementById("setup").disabled=true;document.getElementById("start").disabled=true;document.getElementById("work").hidden=false;document.getElementById("save").disabled=false;};
function stop(now){if(ended!==null)return;ended=now;frozen=JSON.stringify(phaseExport(now),null,2);document.querySelectorAll("#work input,#work select,#work textarea").forEach(e=>e.disabled=true);}
setInterval(()=>{if(started===null)return;const now=ended===null?Date.now():ended;const seconds=Math.max(0,Math.ceil((45*60*1000-setupSeconds*1000-(now-started))/1000));document.getElementById("clock").textContent=` ${Math.floor(seconds/60)}m ${seconds%60}s remaining across your phases`;if(!seconds&&ended===null)stop(now);},250);
document.getElementById("save").onclick=()=>{
 if(started===null)return;
 if(ended===null){for(const r of records){if(r.status!=="UNASSESSED"&&(!r.prior_exposure||!r.support.trim()||(r.status==="PROPOSED"&&!regionValid(r.region)))){document.getElementById("message").textContent="For each assessed image, record prior exposure, support and a valid proposed rectangle if applicable. Unfinished images may remain unassessed.";return;}}stop(Date.now());}
 const a=document.createElement("a"),url=URL.createObjectURL(new Blob([frozen],{type:"application/json"}));a.href=url;a.download=`witness-region-${PACKET.packet_id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);document.getElementById("save").textContent="Download identical original export again";
};
</script></html>'''


def render_witness_review_page(packet: dict[str, Any]) -> str:
    """Review frozen human proposals, locking image observations before pair judgments."""
    _object(packet, {"schema_version", "packet_id", "assessor_id", "collection_sha256",
                     "previous_seconds", "time_limit_seconds", "images", "cases"}, "witness review")
    if (packet["schema_version"] != "pferi.witness_review_packet.1"
            or packet["assessor_id"] not in {"assessor_a", "assessor_b"}):
        raise ValueError("unsupported witness review condition")
    _opaque_hex(packet["packet_id"], "packet_id")
    if not isinstance(packet["collection_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", packet["collection_sha256"]):
        raise ValueError("review requires its frozen collection hash")
    for key in ("previous_seconds", "time_limit_seconds"):
        value = packet[key]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 2700:
            raise ValueError(f"{key} must be finite and within the individual allowance")
    if abs(packet["previous_seconds"] + packet["time_limit_seconds"] - 2700) > 1e-6:
        raise ValueError("review must carry the original 45-minute total allowance")
    if not isinstance(packet["images"], list) or not 1 <= len(packet["images"]) <= 24:
        raise ValueError("review requires one to 24 images")
    identifiers, assets = set(), set()
    for image in packet["images"]:
        _object(image, {"item_id", "asset", "width", "height", "region"}, "review image")
        _opaque_hex(image["item_id"], "item_id")
        if image["item_id"] in identifiers or not isinstance(image["asset"], str) or not _ASSET.fullmatch(image["asset"]) or image["asset"] in assets:
            raise ValueError("review image IDs and assets must be unique and anonymous")
        if any(type(image[k]) is not int or image[k] <= 0 for k in ("width", "height")):
            raise ValueError("review image dimensions must be positive integers")
        _component_roi(image["region"], "frozen region")
        identifiers.add(image["item_id"])
        assets.add(image["asset"])
    if not isinstance(packet["cases"], list) or not 1 <= len(packet["cases"]) <= 12:
        raise ValueError("review requires one to twelve nominated cases")
    case_ids, endpoints = set(), set()
    for case in packet["cases"]:
        _object(case, {"case_id", "image_a", "image_b"}, "review case")
        _opaque_hex(case["case_id"], "case_id")
        pair = {case["image_a"], case["image_b"]}
        if case["case_id"] in case_ids or len(pair) != 2 or not pair <= identifiers or pair & endpoints:
            raise ValueError("review cases must use distinct frozen endpoints exactly once")
        case_ids.add(case["case_id"])
        endpoints.update(pair)
    if endpoints != identifiers:
        raise ValueError("all nominated images must remain in the review")
    encoded = json.dumps(packet, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return _WITNESS_REVIEW_HTML.replace("__PACKET__", encoded)


_WITNESS_REVIEW_HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Independent anatomical witness review</title>
<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 16px}button,select,input,textarea{font:inherit;margin:4px;padding:6px}section{border-top:1px solid #999;padding:18px 0}textarea{display:block;width:95%;min-height:50px}.viewport{overflow:auto;max-width:100%}.scene{position:relative;max-width:100%}.scene img{display:block;width:100%;height:auto}.box{position:absolute;border:3px solid #df8e00;box-sizing:border-box;pointer-events:none}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}#message{color:#a00}</style>
<h1>Independent anatomical witness review</h1>
<p id="identity"></p><p>Use only your assigned folder. Do not discuss answers, inspect private/source files, identify animals, or use model outputs. No autosave. Use one session without reloading or changing the system clock. Preserve the first export unchanged.</p>
<label>Additional setup seconds already spent <input id="setup" type="number" min="0" step="any" required></label><button id="start">Start review clock</button><strong id="clock" role="status"></strong>
<div id="work" hidden>
<p>The amber regions are the original human proposals, now frozen. Assess exactly those regions; do not redraw them. First lock each independent image observation. Then begin pair judgments. Original support text and peer judgments are hidden.</p>
<p><strong>Region admissibility:</strong> ADMISSIBLE means a broad inspection region supported by visible lateral-torso anatomy, from shoulder toward haunch, without discarding available comparable anatomy to manufacture NO. NOT_ADMISSIBLE rejects this proposal; UNRESOLVED means its anatomical meaning cannot be settled. Neither is an extent-NO label. A missing region must remain unresolved.</p>
<p><strong>Visibility:</strong> YES: a lateral-torso patch can be located, including a small one. NO: the supplied view clearly excludes or fully obscures it. UNKNOWN: anatomy, occlusion or truncation prevents deciding. <strong>Detail:</strong> assess marking boundaries and local layout, including a clear absence of markings, within the frozen region at native resolution. YES: assessable; NO: unreadable; UNKNOWN: unresolved. Choose NOT_APPLICABLE when visibility is not YES or the proposal is not admissible. This is an applicability record, not an UNKNOWN training label.</p>
<p><strong>Side and extent:</strong> Use visible anatomy, not facing direction alone or matching spots. Opposite sides require structural extent NO; it cannot supply conditional-NO supervision. Conditional extent requires both visibilities YES, both regions ADMISSIBLE and same-side YES. YES needs a comparable broad common anatomical patch. NO needs supported anatomical bounds excluding such a patch despite plausible mapping uncertainty. Disjoint boxes, different part names, isolated points, blur or a low match score are insufficient. UNKNOWN records genuine anatomical ambiguity; inapplicable or unfinished work is separate.</p>
<p>Use NOT_ASSESSED with an explicit reason for an unavailable observation, including insufficient expertise or an unfinished assessment. Record UNRESOLVED region admissibility and NOT_APPLICABLE detail in that case; do not choose biological UNKNOWN just to advance. Record visible anatomical anchors, the included torso portion, its boundaries and uncertainty. A nonblank explanation or agreement alone does not qualify a reference.</p>
<div id="images"></div><button id="pairs-start">Lock image phase and begin pair judgments</button><div id="pairs"></div>
</div><p id="message" role="alert"></p><button id="save" disabled>End review and download original answers</button>
<script>
const PACKET=__PACKET__;
let started=null,ended=null,setup=null,frozen=null,pairStarted=null;
const deliveryEvents=[];
const unary=PACKET.images.map(i=>({item_id:i.item_id,region:i.region,prior_exposure:"",admissibility:"",visibility:"",detail:"",anatomical_support:"",boundary_limits:"",uncertainty:"",delivery_failed:false,delivery_state:"PENDING",locked_at_utc:null}));
const relations=PACKET.cases.map(c=>({case_id:c.case_id,same_side:"",side_basis:"",common_extent:"",anatomical_witness:"",mapping_uncertainty:"",extent_kind:null,delivery_failed:false,locked_at_utc:null}));
const byId=Object.fromEntries(unary.map(r=>[r.item_id,r]));
function active(){return started!==null&&ended===null&&setup+(Date.now()-started)/1000<PACKET.time_limit_seconds;}
function imageValid(r){const image=PACKET.images.find(i=>i.item_id===r.item_id);if(r.visibility==="NOT_ASSESSED")return r.admissibility==="UNRESOLVED"&&r.detail==="NOT_APPLICABLE"&&[r.anatomical_support,r.boundary_limits,r.uncertainty].every(t=>t.trim())&&["NO_RECALL","RECALL","UNCERTAIN"].includes(r.prior_exposure);return !r.delivery_failed&&r.delivery_state==="DELIVERED"&&["NO_RECALL","RECALL","UNCERTAIN"].includes(r.prior_exposure)&&["ADMISSIBLE","NOT_ADMISSIBLE","UNRESOLVED"].includes(r.admissibility)&&["YES","NO","UNKNOWN"].includes(r.visibility)&&(!image.region?r.admissibility==="UNRESOLVED":true)&&((r.visibility==="YES"&&r.admissibility==="ADMISSIBLE")?["YES","NO","UNKNOWN"].includes(r.detail):r.detail==="NOT_APPLICABLE")&&[r.anatomical_support,r.boundary_limits,r.uncertainty].every(t=>t.trim());}
function extentKind(c){const p=PACKET.cases.find(p=>p.case_id===c.case_id),a=byId[p.image_a],b=byId[p.image_b];if(c.delivery_failed||a.delivery_failed||b.delivery_failed)return "NOT_APPLICABLE";if(c.same_side==="NO")return "STRUCTURAL_OPPOSITE_SIDE";if(c.same_side==="YES"&&[a,b].every(i=>i.visibility==="YES"&&i.admissibility==="ADMISSIBLE"&&!i.delivery_failed))return "CONDITIONAL";return "NOT_APPLICABLE";}
function pairValid(r){const kind=extentKind(r);const p=PACKET.cases.find(p=>p.case_id===r.case_id),failed=r.delivery_failed||byId[p.image_a].delivery_failed||byId[p.image_b].delivery_failed;return !!((failed?r.same_side==="NOT_ASSESSED":["YES","NO","UNKNOWN","NOT_ASSESSED"].includes(r.same_side))&&r.side_basis.trim()&&r.anatomical_witness.trim()&&r.mapping_uncertainty.trim()&&(kind==="STRUCTURAL_OPPOSITE_SIDE"?r.common_extent==="NO":kind==="CONDITIONAL"?["YES","NO","UNKNOWN"].includes(r.common_extent):r.common_extent==="NOT_APPLICABLE"));}
function add(tag,parent,text){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;parent.appendChild(e);return e;}
function choice(parent,label,key,r,values){const l=add("label",parent,label+" "),s=add("select",l);for(const v of ["",...values]){const o=add("option",s,v||"Choose explicitly");o.value=v;}s.onchange=()=>{if(active()&&!r.locked_at_utc)r[key]=s.value;};return s;}
function note(parent,label,key,r){const l=add("label",parent,label),t=add("textarea",l);t.oninput=()=>{if(active()&&!r.locked_at_utc)r[key]=t.value;};return t;}
function imageView(parent,item,record){const viewport=add("div",parent);viewport.className="viewport";const scene=add("div",viewport);scene.className="scene";scene.style.width=item.width+"px";const img=add("img",scene);img.alt="Anonymous source crop with frozen proposed region";img.onload=()=>{if(!record.locked_at_utc&&"delivery_state" in record)record.delivery_state="DELIVERED";};img.onerror=()=>{if(ended!==null)return;deliveryEvents.push({item_id:item.item_id,case_id:record.case_id||null,observed_at_utc:new Date().toISOString()});if(!record.locked_at_utc){record.delivery_failed=true;if("delivery_state" in record)record.delivery_state="FAILED";}document.getElementById("message").textContent="Image delivery failed. Record UNRESOLVED admissibility, NOT_ASSESSED visibility/side and NOT_APPLICABLE detail/extent, with a failure explanation; do not replace the image.";};img.src=item.asset;if(item.region){const [x0,y0,x1,y1]=item.region,box=add("div",scene);box.className="box";Object.assign(box.style,{left:x0*100+"%",top:y0*100+"%",width:(x1-x0)*100+"%",height:(y1-y0)*100+"%"});}const view=add("button",parent,"Native 100%");view.type="button";let native=false;view.onclick=()=>{native=!native;scene.style.maxWidth=native?"none":"100%";view.textContent=native?"Fit to window":"Native 100%";};}
function lockImage(r){if(!active()||r.locked_at_utc||pairStarted!==null||!imageValid(r))return false;r.locked_at_utc=new Date().toISOString();return true;}
function lockPair(r){if(!active()||pairStarted===null||r.locked_at_utc||!pairValid(r))return false;r.extent_kind=extentKind(r);r.locked_at_utc=new Date().toISOString();return true;}
function disableInputs(section){section.querySelectorAll("input,select,textarea").forEach(e=>e.disabled=true);}
PACKET.images.forEach((item,index)=>{const r=byId[item.item_id],s=add("section",document.getElementById("images"));add("h2",s,`Independent image ${index+1}`);imageView(s,item,r);choice(s,"Prior exposure (including the proposal phase)","prior_exposure",r,["NO_RECALL","RECALL","UNCERTAIN"]);choice(s,"Frozen region admissibility","admissibility",r,["ADMISSIBLE","NOT_ADMISSIBLE","UNRESOLVED"]);choice(s,"Lateral-torso visibility","visibility",r,["YES","NO","UNKNOWN","NOT_ASSESSED"]);choice(s,"Detail within this frozen region","detail",r,["YES","NO","UNKNOWN","NOT_APPLICABLE"]);note(s,"Visible torso portion and anatomical anchors, or why observation is unavailable","anatomical_support",r);note(s,"Visible region bounds and crop/occlusion limits","boundary_limits",r);note(s,"Uncertainty or explicit absence of observed uncertainty","uncertainty",r);const b=add("button",s,"Lock this image observation");b.onclick=()=>{if(lockImage(r)){disableInputs(s);b.disabled=true;b.textContent="Image observation locked";}else document.getElementById("message").textContent="Complete an explicit image judgment and anatomical explanations; check detail applicability. A missing region remains unresolved.";};});
function beginPairs(){if(!active()||pairStarted!==null||unary.some(r=>!r.locked_at_utc))return false;pairStarted=new Date().toISOString();PACKET.cases.forEach((c,index)=>{const r=relations[index],s=add("section",document.getElementById("pairs"));add("h2",s,`Pair ${index+1}`);const pane=add("div",s);pane.className="pair";for(const [side,id] of [["A",c.image_a],["B",c.image_b]]){const card=add("div",pane);add("h3",card,`Pair image ${side}`);imageView(card,PACKET.images.find(i=>i.item_id===id),r);}choice(s,"Same anatomical side","same_side",r,["YES","NO","UNKNOWN","NOT_ASSESSED"]);note(s,"Visible anatomical basis for the side relation","side_basis",r);choice(s,"Common extent in these exact frozen regions","common_extent",r,["YES","NO","UNKNOWN","NOT_APPLICABLE"]);note(s,"Common broad patch OR anatomical bounds excluding it; explain inapplicability when relevant","anatomical_witness",r);note(s,"Plausible mapping alternatives and why the witness does or does not survive them","mapping_uncertainty",r);const b=add("button",s,"Lock this pair judgment");b.onclick=()=>{if(lockPair(r)){disableInputs(s);b.disabled=true;b.textContent="Pair judgment locked";}else document.getElementById("message").textContent="Complete the side basis and anatomical witness. Opposite sides need structural NO; unresolved eligibility needs NOT_APPLICABLE. Conditional NO requires anatomical exclusion bounds.";};});document.getElementById("pairs-start").disabled=true;return true;}
document.getElementById("pairs-start").onclick=()=>{if(!beginPairs())document.getElementById("message").textContent="Lock every independent image observation before pair judgments. You may export incomplete work at any time.";};
document.getElementById("identity").textContent=`${PACKET.assessor_id}: ${PACKET.previous_seconds.toFixed(3)} seconds previously used; ${(PACKET.time_limit_seconds/60).toFixed(2)} minutes remain across individual work.`;
document.getElementById("start").onclick=()=>{if(started!==null)return;const value=document.getElementById("setup").value;setup=Number(value);if(value===""||!Number.isFinite(setup)||setup<0||setup>=PACKET.time_limit_seconds){document.getElementById("message").textContent="Enter additional setup time within the remaining original allowance.";return;}started=Date.now();document.getElementById("work").hidden=false;document.getElementById("setup").disabled=true;document.getElementById("start").disabled=true;document.getElementById("save").disabled=false;};
function stop(now){if(ended!==null)return;ended=now;frozen=JSON.stringify({schema_version:"pferi.witness_review_answers.1",packet_id:PACKET.packet_id,assessor_id:PACKET.assessor_id,collection_sha256:PACKET.collection_sha256,started_at_utc:new Date(started).toISOString(),ended_at_utc:new Date(now).toISOString(),previous_assessor_seconds:PACKET.previous_seconds,additional_setup_seconds:setup,session_wall_seconds:(now-started)/1000,total_assessor_seconds:PACKET.previous_seconds+setup+(now-started)/1000,pair_phase_started_at_utc:pairStarted,images:unary,pairs:relations,delivery_events:deliveryEvents},null,2);document.querySelectorAll("#work input,#work select,#work textarea,#work button").forEach(e=>e.disabled=true);}
setInterval(()=>{if(started===null)return;const now=ended===null?Date.now():ended,left=Math.max(0,Math.ceil(PACKET.time_limit_seconds-setup-(now-started)/1000));document.getElementById("clock").textContent=` ${Math.floor(left/60)}m ${left%60}s remaining`;if(!left&&ended===null)stop(now);},250);
document.getElementById("save").onclick=()=>{if(started===null)return;stop(Date.now());const a=document.createElement("a"),url=URL.createObjectURL(new Blob([frozen],{type:"application/json"}));a.href=url;a.download=`witness-review-${PACKET.packet_id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);document.getElementById("save").textContent="Download identical original export again";};
</script></html>'''


def render_witness_joint_summary(collection, report, image_assets):
    """Render sealed source observations for the final bounded joint discussion."""
    from html import escape

    def text(value):
        return escape(str(value), quote=True)

    source_pairs = collection["mapped_pairs"]
    ordered = sorted(source_pairs["assessor_a"], key=lambda key: source_pairs["assessor_a"][key]["display_index"])
    pieces = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Final joint witness check</title>',
        '<style>body{font:16px system-ui;max-width:1200px;margin:24px auto;padding:0 16px}section{border-top:1px solid #888;padding:18px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}.image{position:relative}.image img{display:block;width:100%;height:auto}.box{position:absolute;border:3px solid #df8e00;box-sizing:border-box;pointer-events:none}dt{font-weight:600;margin-top:10px}dd{margin-left:0;white-space:pre-wrap}details{margin:14px 0}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:8px}</style>',
        f'<h1>Final joint check (case count: {len(ordered)})</h1>',
        '<p>The independent review is complete. This is a read-only summary of the sealed exports. Both assessors may now discuss these same cases for at most 15 elapsed minutes total, including reading and recording the outcome. Use a timer and report the actual joint time; no time has been inferred here.</p>',
        '<p>Keep the original regions and exports unchanged. For each case, state the jointly supported conclusion and its visible anatomical basis, or retain unresolved components explicitly. If correcting a categorical response, name the component, corrected state and reason. Do not force agreement, UNKNOWN or NO to fill a missing state. Matching votes, spots, facing direction alone and disjoint boxes do not establish the required anatomical relation.</p>',
        '<p>Conditional extent NO needs supported bounds excluding a comparable broad patch despite plausible mapping uncertainty. Opposite-side NO is structural and cannot supply that reference. Check the source explanations even where the categorical responses agree.</p>',
        f'<p>Sealed collection SHA-256: {text(report["collection_sha256"])}. Joint resolution: PENDING. No qualified targets have been created.</p>',
        f'<details><summary>Recorded delivery events: {len(collection["delivery_events"])}</summary><pre>{text(json.dumps(collection["delivery_events"], ensure_ascii=False, indent=2))}</pre></details>',
    ]
    for index, pair_id in enumerate(ordered, 1):
        a, b = (source_pairs[person][pair_id] for person in ("assessor_a", "assessor_b"))
        pieces.append(f'<section><h2>Joint case {index}: assessor A pair {a["display_index"]} / assessor B pair {b["display_index"]}</h2><div class="pair">')
        members = sorted(((key, asset) for key, asset in image_assets.items() if asset["pair_id"] == pair_id),
                         key=lambda item: item[1]["canonical_role"])
        for item_id, asset in members:
            pieces.append(f'<div><h3>Canonical image {text(asset["canonical_role"])}</h3><div class="image"><img src="{text(asset["data_url"])}" alt="Source crop with the unchanged human region">')
            if asset["region"] is not None:
                x0, y0, x1, y1 = asset["region"]
                pieces.append(f'<div class="box" style="left:{100*x0}%;top:{100*y0}%;width:{100*(x1-x0)}%;height:{100*(y1-y0)}%"></div>')
            pieces.append('</div><table><tr><th>Assessor</th><th>Admissibility</th><th>Visibility</th><th>Detail</th></tr>')
            for person in ("assessor_a", "assessor_b"):
                row = collection["mapped_images"][person][item_id]
                pieces.append('<tr>' + ''.join(f'<td>{text(value)}</td>' for value in
                                              (person, row["admissibility"], row["visibility"], row["detail"])) + '</tr>')
            pieces.append('</table>')
            for person in ("assessor_a", "assessor_b"):
                row = collection["mapped_images"][person][item_id]
                pieces.append(f'<details><summary>{text(person)}: original image explanations</summary><dl>')
                for label, key in (("Anatomical support", "anatomical_support"), ("Boundary limits", "boundary_limits"), ("Uncertainty", "uncertainty"),
                                   ("Prior exposure", "prior_exposure"), ("Delivery state", "delivery_state"),
                                   ("Delivery failure", "delivery_failed"), ("Observation locked at", "locked_at_utc"),
                                   ("Mechanical issues", "mechanical_issues")):
                    pieces.append(f'<dt>{label}</dt><dd>{text(row[key])}</dd>')
                pieces.append('</dl></details>')
            pieces.append('</div>')
        pieces.append('</div>')
        for person, row in (("assessor_a", a), ("assessor_b", b)):
            pieces.append(f'<h3>{text(person)}: sealed pair {row["display_index"]}</h3><p>In this assessor\'s original page, image A = canonical {text(row["display_a"])}, image B = canonical {text(row["display_b"])}.</p><dl>')
            for label, key in (("Same side", "same_side"), ("Common extent", "common_extent"), ("Extent applicability", "extent_kind"),
                               ("Side basis", "side_basis"), ("Anatomical witness", "anatomical_witness"), ("Mapping uncertainty", "mapping_uncertainty"),
                               ("Delivery failure", "delivery_failed"), ("Judgment locked at", "locked_at_utc"),
                               ("Mechanical issues", "mechanical_issues")):
                pieces.append(f'<dt>{label}</dt><dd>{text(row[key])}</dd>')
            pieces.append('</dl>')
        pieces.append('</section>')
    pieces.append(f'<p>Return joint conclusions for cases 1–{len(ordered)}, with the anatomical reasons and any still-unresolved components, plus actual elapsed joint seconds. Unfinished cases remain unresolved. This summary does not adjudicate or generate training labels.</p></html>')
    return ''.join(pieces)


def _detail_packet(packet: dict[str, Any]) -> dict[str, Any]:
    packet = _object(packet, _PACKET_KEYS, "packet")
    expected = {
        "schema_version": "pferi.detail_trial_packet.1",
        "rubric_version": "pferi.relative_detail.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
        "time_limit_minutes": 10,
    }
    for field, value in expected.items():
        if packet[field] != value or type(packet[field]) is not type(value):
            raise ValueError(f"packet.{field} is unsupported")
    _opaque_hex(packet["packet_id"], "packet.packet_id")
    if packet["assessor_id"] not in ("assessor_a", "assessor_b"):
        raise ValueError("unsupported assessor_id")
    if not isinstance(packet["cases"], list) or len(packet["cases"]) > 3:
        raise ValueError("detail trial has at most three cases")
    case_ids, comparison_ids = set(), set()
    for case in packet["cases"]:
        _object(case, {"case_id", "context", "comparisons"}, "case")
        _opaque_hex(case["case_id"], "case.case_id")
        if case["case_id"] in case_ids:
            raise ValueError("duplicate detail case")
        case_ids.add(case["case_id"])
        if not isinstance(case["comparisons"], list) or len(case["comparisons"]) != 2:
            raise ValueError("each detail case needs two comparisons")
        images = [case["context"]]
        for comparison in case["comparisons"]:
            _object(comparison, {"comparison_id", "images"}, "comparison")
            _opaque_hex(comparison["comparison_id"], "comparison.comparison_id")
            if comparison["comparison_id"] in comparison_ids:
                raise ValueError("duplicate detail comparison")
            comparison_ids.add(comparison["comparison_id"])
            images.extend(_object(comparison["images"], {"a", "b"}, "comparison.images").values())
        for item in images:
            _object(item, {"asset", "width", "height"}, "image")
            if not isinstance(item["asset"], str) or not _ASSET.fullmatch(item["asset"]):
                raise ValueError("image.asset must be images/<opaque-hex>.png")
            if any(type(item[key]) is not int or item[key] <= 0 for key in ("width", "height")):
                raise ValueError("image dimensions must be positive integers")
            if (item["width"], item["height"]) != (case["context"]["width"], case["context"]["height"]):
                raise ValueError("detail versions must preserve dimensions")
    return packet


_DETAIL_HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Local marking detail trial</title>
<style>
body{font:16px/1.5 system-ui;margin:1rem auto;padding:0 1rem;max-width:1100px;color:#172554;background:#f8fafc}
section{border:1px solid #94a3b8;background:white;padding:1rem;margin:1rem 0}label{display:block;margin:.7rem 0}
select,textarea,button{font:inherit;padding:.4rem;max-width:100%}textarea{display:block;width:95%;min-height:4rem}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}.viewport{overflow:auto;max-height:520px}
img{display:block;max-width:100%;max-height:500px}img.native{max-width:none;max-height:none}
.error{color:#a11}button{margin:.3rem}button:disabled{opacity:.6}@media(max-width:700px){.pair{grid-template-columns:1fr}}
</style>
<h1>Local marking detail trial</h1>
<p>Up to three cases or 10 minutes; stop earlier if needed. Work independently. Do not discuss cases until both original exports are saved.</p>
<p>This tests a candidate relative signal, not animal identity or a trained model. Inspect the lateral torso from shoulder to haunch, excluding head, tail and limbs. Name the anatomical portion examined in your note.</p>
<p>A small locatable patch counts as visible. Readable detail means marking boundaries and local arrangement, or a clear absence of markings, can be assessed. Do not judge general attractiveness or brightness. Compare that same anatomical patch in A and B. Choose indistinguishable when appropriate; use unassessable if you cannot make the comparison.</p>
<p>Some versions may look identical. No default scientific answers are supplied. Native-image answers in this comparison session are not an independent real-image validation set.</p>
<p>No autosave. Download once before closing; the first download freezes all answers. Re-downloads are identical. Timing includes idle time, not measured attention.</p>
<button id="native" type="button">Native 100%</button><p id="clock" role="status"></p>
<main id="cases"></main><button id="download" type="button">Download JSON answers</button><p id="message" role="status"></p>
<script>
"use strict";
const PACKET = __PACKET__;
const startedAt = performance.now();
const LIMIT = 10 * 60 * 1000;
let firstPayload = null, nativeView = false;
const states = [];
function element(tag, text, parent) {
  const node = document.createElement(tag); if (text) node.textContent = text; parent.appendChild(node); return node;
}
function selector(label, choices, parent) {
  const wrapper = element("label", label, parent), control = element("select", "", wrapper);
  for (const [value,text] of [["","Choose explicitly"],...choices]) {
    const option = element("option", text, control); option.value = value;
  }
  return control;
}
function image(info, label, parent, state) {
  element("p",label,parent); const viewport = element("div","",parent); viewport.className = "viewport";
  const img = element("img","",viewport); img.alt = label; img.width = info.width; img.height = info.height;
  img.style.height = "auto"; img.style.width = "auto";
  img.addEventListener("error", () => {
    state.failure = {stage:"image_delivery",reason:`Could not display ${info.asset}`};
    element("p",state.failure.reason,parent).className = "error"; update();
  }); img.src = info.asset;
}
const categories = [["YES","YES"],["NO","NO"],["UNKNOWN","UNKNOWN"]];
const ranks = [["A_CLEARER","A preserves more marking detail"],["B_CLEARER","B preserves more marking detail"],
  ["INDISTINGUISHABLE","Indistinguishable marking detail"],["UNASSESSABLE","Cannot assess this patch"]];
for (const [index,item] of PACKET.cases.entries()) {
  const panel = element("section","",document.getElementById("cases")); element("h2",`Case ${index+1}`,panel);
  const state = {case_id:item.case_id,failure:null,fields:[],comparisons:[]}; states.push(state);
  state.exposure = selector("Prior recognition or exposure?",categories,panel);
  const content = element("div","",panel); image(item.context,"Native context",content,state);
  state.visibility = selector("Can you locate a lateral-torso patch?",categories,content);
  state.detail = selector("Can you assess marking boundaries and local arrangement in that native patch?",categories,content);
  state.fields.push(state.visibility,state.detail);
  for (const [position,comparison] of item.comparisons.entries()) {
    element("h3",`Comparison ${position+1}`,content); const pair = element("div","",content); pair.className = "pair";
    for (const side of ["a","b"]) image(comparison.images[side],side.toUpperCase(),element("div","",pair),state);
    const rank = selector("Compare marking detail in the same anatomical portion",ranks,content);
    state.comparisons.push({comparison_id:comparison.comparison_id,control:rank}); state.fields.push(rank);
  }
  const noteLabel = element("label","Anatomical portion and reason, or a brief unfinished-work note",content);
  state.reason = element("textarea","",noteLabel);
  state.exposure.addEventListener("change",update);
  state.visibility.addEventListener("change",() => {
    state.detail.value = state.visibility.value === "YES" ? "" : "UNKNOWN";
    for (const item of state.comparisons) item.control.value = state.visibility.value === "YES" ? "" : "UNASSESSABLE";
    update();
  });
}
function buildDetailJudgment(state) {
  if (state.technical_failure) return {case_id:state.case_id,prior_exposure:state.prior_exposure||"UNKNOWN",
    status:"TECHNICAL_FAILURE",components:null,reason:state.technical_failure.reason,technical_failure:state.technical_failure};
  if (!state.prior_exposure) return null;
  if (!state.reason.trim()) throw new Error("Add an anatomical reason or unfinished-work note to every started case.");
  const complete = state.visibility && state.native_detail && state.comparisons.every(item=>item.relative_detail);
  return {case_id:state.case_id,prior_exposure:state.prior_exposure,status:complete?"COMPLETE":"INCOMPLETE",
    components:complete?{visibility:state.visibility,native_detail:state.native_detail,comparisons:state.comparisons}:null,
    reason:state.reason.trim(),technical_failure:null};
}
function update() {
  const expired = performance.now()-startedAt >= LIMIT;
  document.getElementById("clock").textContent = firstPayload ? "Session frozen. Re-downloads are identical." :
    expired ? "Time limit reached. Add unfinished-work notes and download." :
    `Time remaining: ${Math.max(0,Math.ceil((LIMIT-(performance.now()-startedAt))/1000))} seconds`;
  for (const state of states) {
    state.exposure.disabled = Boolean(firstPayload)||expired||Boolean(state.failure);
    for (const field of state.fields) field.disabled = Boolean(firstPayload)||expired||!state.exposure.value||Boolean(state.failure)||
      (field!==state.visibility&&state.visibility.value!=="YES");
    state.reason.disabled = Boolean(firstPayload)||!state.exposure.value||Boolean(state.failure);
  }
}
document.getElementById("native").addEventListener("click",() => {
  nativeView = !nativeView; for (const img of document.querySelectorAll("img")) img.classList.toggle("native",nativeView);
  document.getElementById("native").textContent = nativeView ? "Fit to window" : "Native 100%";
});
document.getElementById("download").addEventListener("click",() => {
  try {
    let payload = firstPayload;
    if (!payload) {
      const judgments = states.map(state=>buildDetailJudgment({case_id:state.case_id,prior_exposure:state.exposure.value,
        visibility:state.visibility.value,native_detail:state.detail.value,reason:state.reason.value,technical_failure:state.failure,
        comparisons:state.comparisons.map(item=>({comparison_id:item.comparison_id,relative_detail:item.control.value}))})).filter(Boolean);
      if (!judgments.length) throw new Error("Start a case before downloading.");
      payload = JSON.stringify({schema_version:"pferi.detail_trial_answers.1",packet_id:PACKET.packet_id,assessor_id:PACKET.assessor_id,
        session_wall_seconds:(performance.now()-startedAt)/1000,judgments},null,2)+"\n";
    }
    const url = URL.createObjectURL(new Blob([payload],{type:"application/json"}));
    const link = element("a","",document.body); link.href = url;
    link.download = `pferi-detail-answers-${PACKET.packet_id}-${PACKET.assessor_id}.json`; link.click(); link.remove();
    URL.revokeObjectURL(url); firstPayload = payload; update();
    document.getElementById("message").textContent = "Keep the original downloaded JSON unchanged. Do not discuss cases until both exports are saved.";
  } catch(error) { document.getElementById("message").textContent = error.message; }
});
update(); setInterval(update,1000);
</script></html>'''


def render_detail_trial_page(packet: dict[str, Any]) -> str:
    """Render the bounded relative-detail task without exposing transformation labels."""
    public = _detail_packet(packet)
    encoded = json.dumps(public, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _DETAIL_HTML.replace("__PACKET__", encoded)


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


_RECOVERY_FIELD_KEYS = (
    "anatomy_a", "anatomy_b", "detail_a", "detail_b", "same_side", "common_extent",
)


def _reference_recovery_packet(packet: dict[str, Any]) -> dict[str, Any]:
    packet = _object(packet, {
        "schema_version", "packet_id", "assessor_id", "rubric_version",
        "input_condition", "time_limit_seconds", "cases",
    }, "recovery packet")
    if packet["schema_version"] != "pferi.reference_recovery_packet.1":
        raise ValueError("unsupported recovery packet schema")
    _opaque_hex(packet["packet_id"], "packet.packet_id")
    if packet["assessor_id"] not in ("assessor_a", "assessor_b"):
        raise ValueError("unsupported recovery assessor_id")
    if packet["rubric_version"] != "pferi.lateral_coat.1" or packet["input_condition"] != "DATASET_MASK_BBOX_NATIVE_RGB":
        raise ValueError("unsupported recovery rubric or input condition")
    if type(packet["time_limit_seconds"]) is not int or packet["time_limit_seconds"] != 600:
        raise ValueError("recovery packet time limit must be 600 seconds")
    cases = packet["cases"]
    if not isinstance(cases, list) or len(cases) != 2:
        raise ValueError("recovery packet must contain exactly two cases")
    case_ids = set()
    public_cases = []
    for index, case in enumerate(cases):
        case = _object(case, {"case_id", "images", "historical"}, f"recovery packet.cases[{index}]")
        _opaque_hex(case["case_id"], f"recovery packet.cases[{index}].case_id")
        if case["case_id"] in case_ids:
            raise ValueError("recovery packet case IDs must be unique")
        case_ids.add(case["case_id"])
        images = _object(case["images"], {"a", "b"}, "recovery case.images")
        public_images = {}
        for side in ("a", "b"):
            image = _object(images[side], {"asset", "width", "height"}, f"recovery case.images.{side}")
            if not isinstance(image["asset"], str) or not _ASSET.fullmatch(image["asset"]):
                raise ValueError("recovery image asset must be images/<opaque-hex>.png")
            if any(type(image[key]) is not int or image[key] <= 0 for key in ("width", "height")):
                raise ValueError("recovery image dimensions must be positive integers")
            public_images[side] = dict(image)

        historical = _object(
            case["historical"], {"prior_exposure", "components", "reason"}, "recovery historical judgment",
        )
        if historical["prior_exposure"] != "NO":
            raise ValueError("recovery cases must retain prior_exposure NO")
        components = _object(
            historical["components"], {"a", "b", "same_side", "common_extent"}, "recovery components",
        )
        public_components = {}
        for side in ("a", "b"):
            image = _object(components[side], {"visibility", "detail", "region"}, f"recovery components.{side}")
            if image["visibility"] != "YES" or image["detail"] not in ("YES", "NO", "UNKNOWN"):
                raise ValueError("recovery historical image categories are invalid")
            region = image["region"]
            if (not isinstance(region, list) or len(region) != 4
                    or any(type(value) not in (int, float) for value in region)
                    or not (0 <= region[0] < region[2] <= 1 and 0 <= region[1] < region[3] <= 1)):
                raise ValueError("recovery historical region must contain four normalized coordinates")
            public_components[side] = dict(image)
        if components["same_side"] != "YES" or components["common_extent"] != "YES":
            raise ValueError("recovery historical pair categories must be YES")
        if not isinstance(historical["reason"], str) or not historical["reason"].strip():
            raise ValueError("recovery historical reason must be nonblank text")
        public_cases.append({
            "case_id": case["case_id"], "images": public_images,
            "historical": {
                "prior_exposure": historical["prior_exposure"],
                "components": {**public_components, "same_side": components["same_side"],
                               "common_extent": components["common_extent"]},
                "reason": historical["reason"],
            },
        })
    return {
        "schema_version": packet["schema_version"], "packet_id": packet["packet_id"],
        "assessor_id": packet["assessor_id"], "rubric_version": packet["rubric_version"],
        "input_condition": packet["input_condition"], "time_limit_seconds": packet["time_limit_seconds"],
        "cases": public_cases,
    }


_RECOVERY_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Exposed development reference recovery</title>
<style>
:root{font:16px/1.45 system-ui,sans-serif;color:#1e293b;background:#f5f7fa}*{box-sizing:border-box}body{margin:0}
main{max-width:1120px;margin:0 auto;padding:1rem}h1{font-size:1.6rem}section{background:white;border:1px solid #cbd5e1;border-radius:.6rem;padding:1rem;margin:1rem 0}
.notice{border-left:4px solid #b45309}.muted,.hint{color:#475569}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}
.viewport{height:min(50vh,500px);min-height:220px;overflow:auto;border:1px solid #94a3b8;background:#e2e8f0;display:flex;align-items:center;justify-content:center}
.frame{position:relative;width:max-content;max-width:100%;max-height:100%;margin:auto}.frame img{display:block;width:auto;height:auto;max-width:100%;max-height:min(48vh,480px)}
.region{position:absolute;border:2px solid #facc15;background:rgb(250 204 21 / 12%);pointer-events:none}.viewport.native{display:block}.viewport.native .frame{max-width:none;max-height:none}
.viewport.native img{max-width:none;max-height:none}.fields{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}label{display:block;font-weight:600;margin:.4rem 0}
textarea,select,button{font:inherit}textarea{display:block;width:100%;min-height:4rem;padding:.45rem;border:1px solid #64748b;border-radius:.3rem}select,button{min-height:2.5rem;padding:.35rem .55rem}
button{border:1px solid #64748b;border-radius:.35rem;background:white;cursor:pointer}button:disabled,select:disabled,textarea:disabled{opacity:.55;cursor:not-allowed}
.status{font-weight:650}.error{color:#a11}.historical{border-top:1px solid #e2e8f0;padding-top:.7rem;margin-top:.7rem}
@media(max-width:760px){.pair,.fields{grid-template-columns:1fr}main{padding:.65rem}}
</style></head><body><main>
<h1>Exposed development reference recovery</h1>
<section class="notice"><p><strong>This is a recovery exercise using your own historical development judgments.</strong> It is not a fresh blind rating, an accuracy check, or training truth.</p>
<p>A and B retain the display sides from your original review. Historical categories and region boxes are read-only. You may fit images to the window or view them at native size. Inspect the lateral torso from shoulder to haunch, excluding the head, tail, and limbs.</p>
<p>For each image, identify the portion examined and add the marking-detail basis you can support. Identify the shared anatomical portion for the historical same-side and common-extent judgments. Facing direction, similar markings, or similar boxes do not establish side or extent; image quality alone is not an anatomical basis. “Supplemented” records that all six text fields are present and both images loaded; it does not establish scientific validity. “Unresolved” may be saved with empty fields.</p>
<p>Work independently and do not discuss cases until both first JSON exports are saved. Then use at most five wall-clock minutes for joint anatomical follow-up. Record the actual joint duration and reasons separately; this packet has no joint-review form.</p>
<p>There is no autosave or network access. The 10-minute timer includes these instructions and export. The timer uses your system clock; do not change it during this session. The timer disables edits at cutoff; export remains available. Download the first JSON and preserve it unchanged.</p></section>
<p id="clock" class="status" role="status" aria-live="polite"></p><button id="native" type="button">Native 100%</button>
<div id="cases"></div><button id="download" type="button">Download JSON export</button><p id="message" role="status" aria-live="polite"></p>
<script>window.__recoveryStartedAt=Date.now();</script>
<script>
"use strict";
const PACKET=__PACKET__, ANSWER_SCHEMA="pferi.reference_recovery_answers.1";
const FIELD_KEYS=["anatomy_a","anatomy_b","detail_a","detail_b","same_side","common_extent"];
const startedAt=window.__recoveryStartedAt, LIMIT=PACKET.time_limit_seconds*1000;
let firstPayload=null,nativeView=false;const states=[];
function withinLimit(){return Date.now()-startedAt<LIMIT;}
function mayEdit(){return !firstPayload&&withinLimit();}
function editedValue(value,accepted){return mayEdit()?value:accepted;}
function node(tag,text,parent,className){const value=document.createElement(tag);if(text!==undefined)value.textContent=text;if(className)value.className=className;parent.appendChild(value);return value;}
function addHistorical(state,item,parent){
  const pair=node("div",undefined,parent,"pair");
  for(const side of ["a","b"]){const column=node("div",undefined,pair);node("h3",`Image ${side.toUpperCase()}`,column);
    const viewport=node("div",undefined,column,"viewport"),frame=node("div",undefined,viewport,"frame"),img=node("img",undefined,frame);
    const info=item.images[side],mark=item.historical.components[side].region;img.alt=`Historical display ${side.toUpperCase()}`;img.width=info.width;img.height=info.height;
    const box=node("div",undefined,frame,"region");box.style.left=`${mark[0]*100}%`;box.style.top=`${mark[1]*100}%`;
    box.style.width=`${(mark[2]-mark[0])*100}%`;box.style.height=`${(mark[3]-mark[1])*100}%`;
    img.addEventListener("load",()=>{if(withinLimit())state.loaded[side==="a"?0:1]=true;update();});
    img.addEventListener("error",()=>{state.failure={stage:"image_delivery",reason:"A historical image could not be displayed."};update();});img.src=info.asset;
    state.viewports.push(viewport);
    const old=item.historical.components[side];node("p",`Historical categories: visibility ${old.visibility}; marking detail ${old.detail}.`,column);
  }
  const old=item.historical.components;node("p",`Historical pair categories: same side ${old.same_side}; common extent ${old.common_extent}; prior recognition ${item.historical.prior_exposure}.`,parent);
  node("p","Your original note:",parent,"hint");node("p",item.historical.reason,parent);
}
function addField(state,key,label,parent){const wrap=node("label",label,parent),input=node("textarea",undefined,wrap);input.dataset.field=key;state.fields[key]=input;
  let accepted=input.value;input.addEventListener("input",()=>{input.value=editedValue(input.value,accepted);accepted=input.value;update();});return input;}
for(const [index,item] of PACKET.cases.entries()){
  const panel=node("section",undefined,document.getElementById("cases")),state={case_id:item.case_id,fields:{},viewports:[],status:null,failure:null,loaded:[false,false]};states.push(state);
  node("h2",`Case ${index+1}`,panel);addHistorical(state,item,panel);
  const fields=node("div",undefined,panel,"fields");addField(state,"anatomy_a","Anatomical portion examined in image A",fields);addField(state,"anatomy_b","Anatomical portion examined in image B",fields);
  addField(state,"detail_a","Marking-detail basis for image A",fields);addField(state,"detail_b","Marking-detail basis for image B",fields);
  addField(state,"same_side","Anatomical basis for the same-side judgment",fields);addField(state,"common_extent","Anatomical basis for the common-extent judgment",fields);
  const label=node("label","Supplement status",panel),select=node("select",undefined,label);state.status=select;
  for(const [value,text] of [["","Choose explicitly"],["SUPPLEMENTED","Supplemented (all six fields complete)"],["UNRESOLVED","Unresolved"]]){const option=node("option",text,select);option.value=value;}
  let acceptedStatus=select.value;select.addEventListener("change",()=>{select.value=editedValue(select.value,acceptedStatus);acceptedStatus=select.value;update();});
  state.panel=panel;
}
function currentFields(state){return Object.fromEntries(FIELD_KEYS.map(key=>[key,state.fields[key].value]));}
function buildJudgment(state){const fields=currentFields(state),values=Object.values(fields),any=values.some(value=>value.trim());
  let status;if(state.failure)status="TECHNICAL_FAILURE";else if(!any&&!state.status.value)status="MISSING";
  else if(state.status.value==="UNRESOLVED")status="UNRESOLVED";
  else if(state.status.value==="SUPPLEMENTED"&&state.loaded.every(Boolean)&&values.every(value=>value.trim()))status="SUPPLEMENTED";else status="INCOMPLETE";
  return {case_id:state.case_id,status,fields,technical_failure:state.failure};
}
function update(){const expired=!withinLimit();
  document.getElementById("clock").textContent=firstPayload?"Export frozen. Re-downloads are identical.":expired?"Time limit reached. Editing is disabled; export remains available.":`Time remaining: ${Math.ceil(Math.max(0,LIMIT-(Date.now()-startedAt))/1000)} seconds`;
  for(const state of states){for(const field of Object.values(state.fields))field.disabled=Boolean(firstPayload)||expired||Boolean(state.failure);state.status.disabled=Boolean(firstPayload)||expired||Boolean(state.failure);}
}
function payloadForDownload(){if(firstPayload)return firstPayload;update();return JSON.stringify({schema_version:ANSWER_SCHEMA,packet_id:PACKET.packet_id,assessor_id:PACKET.assessor_id,session_wall_seconds:(Date.now()-startedAt)/1000,judgments:states.map(buildJudgment)},null,2)+"\n";}
document.getElementById("native").addEventListener("click",()=>{nativeView=!nativeView;for(const viewport of document.querySelectorAll(".viewport"))viewport.classList.toggle("native",nativeView);document.getElementById("native").textContent=nativeView?"Fit to window":"Native 100%";});
document.getElementById("download").addEventListener("click",()=>{try{const payload=payloadForDownload();
  const url=URL.createObjectURL(new Blob([payload],{type:"application/json"})),link=node("a","",document.body);link.href=url;link.download=`pferi-recovery-${PACKET.packet_id}-${PACKET.assessor_id}.json`;link.click();link.remove();URL.revokeObjectURL(url);
  firstPayload=payload;update();document.getElementById("message").textContent="Keep this first JSON export unchanged. Joint review is still pending.";
}catch(error){document.getElementById("message").textContent=error.message;}});
update();setInterval(update,1000);
</script></main></body></html>'''


def render_reference_recovery_page(packet: dict[str, Any]) -> str:
    """Render a private offline recovery page with one assessor's own prior labels."""
    public = _reference_recovery_packet(packet)
    encoded = json.dumps(public, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _RECOVERY_HTML.replace("__PACKET__", encoded)


_COMPONENT_KEYS = (
    "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
)


def _component_roi(value: Any, where: str) -> list[int | float] | None:
    if value is None:
        return None
    if (not isinstance(value, list) or len(value) != 4
            or any(type(item) not in (int, float) for item in value)
            or not (0 <= value[0] < value[2] <= 1 and 0 <= value[1] < value[3] <= 1)):
        raise ValueError(f"{where} must be a normalized non-empty [x1, y1, x2, y2] rectangle or null")
    return list(value)


def _component_regions(value: Any, where: str) -> dict[str, list[int | float] | None]:
    value = _object(value, {"a", "b"}, where)
    return {side: _component_roi(value[side], f"{where}.{side}") for side in ("a", "b")}


def _component_records(value: Any, where: str) -> dict[str, dict[str, Any] | None]:
    value = _object(value, set(_COMPONENT_KEYS), where)
    result = {}
    for key in _COMPONENT_KEYS:
        record = value[key]
        if record is None:
            result[key] = None
            continue
        record = _object(record, {"state", "basis", "reuse_confirmed"}, f"{where}.{key}")
        if record["state"] is not None and (
            not isinstance(record["state"], str)
            or record["state"] not in {"YES", "NO", "UNKNOWN"}
        ):
            raise ValueError(f"{where}.{key}.state must be null, YES, NO, or UNKNOWN")
        if not isinstance(record["basis"], str):
            raise ValueError(f"{where}.{key}.basis must be text")
        if type(record["reuse_confirmed"]) is not bool:
            raise ValueError(f"{where}.{key}.reuse_confirmed must be boolean")
        complete = record["state"] in {"YES", "NO", "UNKNOWN"} and bool(record["basis"].strip())
        if not complete and record["reuse_confirmed"]:
            raise ValueError(f"{where}.{key}.reuse_confirmed requires a complete earlier judgment")
        result[key] = {
            "state": record["state"], "basis": record["basis"],
            "reuse_confirmed": record["reuse_confirmed"],
        }
    return result


def _component_review_packet(packet: dict[str, Any]) -> dict[str, Any]:
    packet = _object(packet, {
        "schema_version", "packet_id", "assessor_id", "phase", "primary_seal_sha256",
        "time_limit_seconds", "cases",
    }, "component review packet")
    if packet["schema_version"] != "pferi.component_review_packet.1":
        raise ValueError("unsupported component review packet schema")
    _opaque_hex(packet["packet_id"], "packet.packet_id")
    if not isinstance(packet["assessor_id"], str) or packet["assessor_id"] not in {"assessor_a", "assessor_b"}:
        raise ValueError("packet.assessor_id must be assessor_a or assessor_b")
    phase = packet["phase"]
    if not isinstance(phase, str) or phase not in {"PRIMARY", "AUDIT"}:
        raise ValueError("packet.phase must be PRIMARY or AUDIT")
    seal = packet["primary_seal_sha256"]
    if phase == "PRIMARY":
        if seal is not None:
            raise ValueError("PRIMARY packet.primary_seal_sha256 must be null")
    elif not isinstance(seal, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", seal):
        raise ValueError("AUDIT packet.primary_seal_sha256 must be a SHA-256 hex digest")
    limit = packet["time_limit_seconds"]
    if (type(limit) not in (int, float) or not 0 <= limit <= 1200 or not math.isfinite(limit)):
        raise ValueError("packet.time_limit_seconds must be a finite number from 0 through 1200")
    cases = packet["cases"]
    if not isinstance(cases, list) or len(cases) > 12:
        raise ValueError("packet.cases must be a list of at most 12 cases")

    result_cases = []
    case_ids = set()
    for index, case in enumerate(cases):
        where = f"packet.cases[{index}]"
        case = _object(case, {"case_id", "images", "regions", "previous", "technical_failure"}, where)
        _opaque_hex(case["case_id"], f"{where}.case_id")
        if case["case_id"] in case_ids:
            raise ValueError("packet.case_id values must be unique")
        case_ids.add(case["case_id"])

        images = case["images"]
        if images is None:
            public_images = None
        else:
            images = _object(images, {"a", "b"}, f"{where}.images")
            public_images = {}
            for side in ("a", "b"):
                image = _object(images[side], {"asset", "width", "height"}, f"{where}.images.{side}")
                if not isinstance(image["asset"], str) or not _ASSET.fullmatch(image["asset"]):
                    raise ValueError(f"{where}.images.{side}.asset must be images/<opaque-hex>.png")
                if any(type(image[key]) is not int or image[key] <= 0 for key in ("width", "height")):
                    raise ValueError(f"{where}.images.{side} dimensions must be positive integers")
                public_images[side] = {
                    "asset": image["asset"], "width": image["width"], "height": image["height"],
                }

        regions = case["regions"]
        previous = case["previous"]
        if phase == "PRIMARY":
            if regions is not None or previous is not None:
                raise ValueError("PRIMARY packet cases must have null regions and previous")
            public_regions = public_previous = None
        else:
            public_regions = _component_regions(regions, f"{where}.regions")
            if previous is None:
                public_previous = None
            else:
                previous = _object(previous, set(previous) if isinstance(previous, dict) else set(), f"{where}.previous")
                if not previous or not set(previous) <= {"regions", "components"}:
                    raise ValueError(f"{where}.previous may contain only regions and components")
                public_previous = {}
                if "regions" in previous:
                    public_previous["regions"] = _component_regions(
                        previous["regions"], f"{where}.previous.regions",
                    )
                if "components" in previous:
                    public_previous["components"] = _component_records(
                        previous["components"], f"{where}.previous.components",
                    )

        failure = case["technical_failure"]
        if failure is None:
            public_failure = None
        else:
            failure = _object(failure, {"stage", "reason"}, f"{where}.technical_failure")
            if any(not isinstance(failure[key], str) or not failure[key].strip() for key in ("stage", "reason")):
                raise ValueError(f"{where}.technical_failure stage and reason must be nonblank text")
            public_failure = {"stage": failure["stage"], "reason": failure["reason"]}
        if images is None and public_failure is None:
            raise ValueError(f"{where}.technical_failure is required when images are null")
        result_cases.append({
            "case_id": case["case_id"], "images": public_images,
            "regions": public_regions, "previous": public_previous,
            "technical_failure": public_failure,
        })

    return {
        "schema_version": packet["schema_version"], "packet_id": packet["packet_id"],
        "assessor_id": packet["assessor_id"], "phase": phase,
        "primary_seal_sha256": seal, "time_limit_seconds": limit, "cases": result_cases,
    }


def _component_resume_field(value: Any, where: str) -> dict[str, Any] | None:
    if value is None:
        return None
    value = _object(value, {"state", "basis", "reuse_confirmed"}, where)
    if value["state"] is not None and (
        not isinstance(value["state"], str)
        or value["state"] not in {"YES", "NO", "UNKNOWN"}
    ):
        raise ValueError(f"{where}.state must be null, YES, NO, or UNKNOWN")
    if not isinstance(value["basis"], str):
        raise ValueError(f"{where}.basis must be text")
    if type(value["reuse_confirmed"]) is not bool:
        raise ValueError(f"{where}.reuse_confirmed must be boolean")
    return dict(value)


def _component_resume_answers(record: dict[str, Any], packet: dict[str, Any]) -> dict[str, Any]:
    """Validate and strip timing from one assessor's original component answers."""
    packet = _component_review_packet(packet)
    if not isinstance(record, dict):
        raise ValueError("component resume answers must be an object")
    if "session_wall_seconds" in record:
        record = _object(record, {
            "schema_version", "packet_id", "assessor_id", "phase",
            "session_wall_seconds", "judgments",
        }, "component resume answers")
        seconds = record["session_wall_seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("component resume session_wall_seconds must be a finite nonnegative number")
    else:
        record = _object(record, {
            "schema_version", "packet_id", "assessor_id", "phase", "judgments",
        }, "validated component resume answers")
    if record["schema_version"] != "pferi.component_review_answers.1":
        raise ValueError("unsupported component resume answer schema")
    for key in ("packet_id", "assessor_id", "phase"):
        if record[key] != packet[key]:
            raise ValueError(f"component resume answer {key} does not match its assigned packet")

    raw_judgments = record["judgments"]
    if isinstance(raw_judgments, dict):
        entries = list(raw_judgments.values())
        indexed = raw_judgments
    elif isinstance(raw_judgments, list):
        entries = raw_judgments
        indexed = None
    else:
        raise ValueError("component resume judgments must be a list or validated mapping")
    cases = {case["case_id"]: case for case in packet["cases"]}
    judgments = {}
    for index, value in enumerate(entries):
        where = f"component resume judgments[{index}]"
        value = _object(value, {
            "case_id", "prior_exposure", "recognition", "regions", "region_support",
            "components", "technical_failure",
        }, where)
        case_id = value["case_id"]
        _opaque_hex(case_id, f"{where}.case_id")
        if case_id not in cases or case_id in judgments:
            raise ValueError("component resume answers contain an unknown or duplicate case_id")
        if indexed is not None and (case_id not in indexed or indexed[case_id] is not value):
            raise ValueError("validated component resume judgment keys must match case_id values")
        if not isinstance(value["prior_exposure"], str) or value["prior_exposure"] not in {"YES", "NO", "UNKNOWN"}:
            raise ValueError(f"{where}.prior_exposure must be YES, NO, or UNKNOWN")
        if value["recognition"] is not None and (
            not isinstance(value["recognition"], str)
            or value["recognition"] not in {"YES", "NO", "UNKNOWN"}
        ):
            raise ValueError(f"{where}.recognition must be null, YES, NO, or UNKNOWN")
        regions = _component_regions(value["regions"], f"{where}.regions")
        if packet["phase"] == "AUDIT" and regions != cases[case_id]["regions"]:
            raise ValueError(f"{where}.regions must match the fixed audit regions")
        support = _object(value["region_support"], {"a", "b"}, f"{where}.region_support")
        region_support = {
            side: _component_resume_field(support[side], f"{where}.region_support.{side}")
            for side in ("a", "b")
        }
        components = _object(value["components"], set(_COMPONENT_KEYS), f"{where}.components")
        failure = value["technical_failure"]
        if failure is not None:
            failure = _object(failure, {"stage", "reason"}, f"{where}.technical_failure")
            if not all(isinstance(failure[key], str) for key in ("stage", "reason")):
                raise ValueError(f"{where}.technical_failure stage and reason must be text")
            failure = dict(failure)
        judgments[case_id] = {
            "case_id": case_id, "prior_exposure": value["prior_exposure"],
            "recognition": value["recognition"], "regions": regions,
            "region_support": region_support,
            "components": {
                key: _component_resume_field(components[key], f"{where}.components.{key}")
                for key in _COMPONENT_KEYS
            },
            "technical_failure": failure,
        }
    return {
        "schema_version": "pferi.component_review_answers.1",
        "packet_id": packet["packet_id"], "assessor_id": packet["assessor_id"],
        "phase": packet["phase"], "judgments": judgments,
    }


_COMPONENT_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anonymous component review</title>
<style>
body{font:16px/1.45 system-ui,sans-serif;margin:0 auto;padding:1rem;max-width:1180px;color:#172554;background:#f5f7fa}
main>section,.case{border:1px solid #cbd5e1;border-radius:.6rem;background:white;padding:1rem;margin:1rem 0}
.instructions{border-left:4px solid #2563eb}.muted,.hint{color:#475569}.status{font-weight:650}.error{color:#a11}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}.image-card{min-width:0}.viewport{height:min(52vh,520px);min-height:230px;overflow:auto;border:1px solid #94a3b8;background:#e2e8f0}
.frame{position:relative;display:inline-block;max-width:100%;max-height:100%}.frame img{display:block;width:auto;height:auto;max-width:100%;max-height:52vh;touch-action:none;user-select:none}.frame.native img{max-width:none;max-height:none}
.overlay{position:absolute;inset:0;pointer-events:none}.region-box{position:absolute;box-sizing:border-box}.proposal{border:2px solid #d97706;background:rgb(245 158 11 / 12%)}.prior{border:2px dashed #2563eb;background:rgb(37 99 235 / 10%)}.drawn{border:2px solid #15803d;background:rgb(21 128 61 / 12%)}
button,select,textarea{font:inherit}button,select{min-height:2.5rem}button{padding:.4rem .7rem;border:1px solid #64748b;border-radius:.35rem;background:#fff;cursor:pointer}button:disabled,select:disabled,textarea:disabled{opacity:.55;cursor:not-allowed}
label{display:block;font-weight:600;margin:.5rem 0}.controls{display:flex;flex-wrap:wrap;align-items:center;gap:.6rem;margin:.5rem 0}.component{border-top:1px solid #e2e8f0;margin-top:.75rem;padding-top:.5rem}select{display:block;min-width:14rem;padding:.3rem}.component textarea{display:block;width:min(100%,52rem);min-height:3.3rem;padding:.4rem}.failure{border-left:4px solid #b91c1c;padding:.5rem;color:#7f1d1d;background:#fef2f2}
@media(max-width:760px){.pair{grid-template-columns:1fr}body{padding:.7rem}}
</style>
</head>
<body><main>
<header><h1>Anonymous component review</h1><p id="phase"></p>__CLOCK_ELEMENT__</header>
<section class="instructions" aria-label="Instructions">
<p>Review component evidence only. Do not decide whether the animals are the same or different. No source, class, stratum, identity, or model category is provided.</p>
<p>Choose prior exposure explicitly for each case. YES means you previously saw this pair, NO means you did not, and UNKNOWN means you cannot determine prior exposure. This starts the case. Separately say whether you recognize the photograph or animal from prior work; neither response is inferred from the other, and an unanswered recognition response is exported as null.</p>
<p>Record each component separately. Leave unfinished states blank; UNKNOWN is an explicit judgment and is never filled in for you. Every completed state needs a short basis. Export remains available at any time and preserves an unfinished state or note as an incomplete record, never as UNKNOWN.</p>
<p><strong>Visibility:</strong> YES means a lateral torso patch can be located; NO means the admitted view clearly excludes or fully obscures it; UNKNOWN means visibility cannot be decided.</p>
<p><strong>Detail:</strong> Within the exact located region, YES means marking boundaries and local layout, or a clear absence of markings, can be assessed; NO means the located patch is unreadable; UNKNOWN means readability cannot be decided. If visibility is not YES, detail is UNKNOWN. An unfinished judgment stays blank.</p>
<p><strong>Same side:</strong> Use visible anatomy, not facing direction alone or matching coat patterns. UNKNOWN is appropriate when the side relation is unresolved.</p>
<p><strong>Common extent:</strong> When both visibilities and same side are YES, identify the shared visible anatomical portion for YES; NO requires positive visible support that comparable common extent is absent. Different portion names, unmatched spots or boxes chosen to hide available comparable anatomy do not establish NO. Unresolvable partial overlap is UNKNOWN; there is no added overlap percentage or any-overlap rule. If same side is NO, extent is structurally NO; otherwise unmet applicability conditions require UNKNOWN. An undefined rule or unfinished judgment stays blank.</p>
<p>View native RGB images without enhancement. Fit-to-window and native 100% change display size only.</p>
__SESSION_INSTRUCTIONS__
</section>
<div id="cases"></div>
<section aria-label="Export"><button id="download" type="button">Download partial JSON answers</button><p id="message" class="status" role="status" aria-live="polite"></p></section>
</main>
<script>
"use strict";
const PACKET=__PACKET__;
const ANSWER_SCHEMA=__ANSWER_SCHEMA__;
const COMPONENT_KEYS=["visibility_a","detail_a","visibility_b","detail_b","same_side","common_extent"];
const STATES=["YES","NO","UNKNOWN"];
const RESUME_ANSWERS=__RESUME_ANSWERS__;
const drafts=PACKET.cases.map((item)=>{const resumed=RESUME_ANSWERS&&RESUME_ANSWERS.judgments[item.case_id];return {case_id:item.case_id,prior_exposure:resumed?resumed.prior_exposure:"",recognition:resumed?(resumed.recognition||""):"",regions:resumed?{a:resumed.regions.a,b:resumed.regions.b}:PACKET.phase==="AUDIT"?{a:item.regions.a,b:item.regions.b}:{a:null,b:null},region_support:{a:resumed?fieldFromRecord(resumed.region_support.a):emptyField(),b:resumed?fieldFromRecord(resumed.region_support.b):emptyField()},components:Object.fromEntries(COMPONENT_KEYS.map((key)=>[key,resumed?fieldFromRecord(resumed.components[key]):emptyField()])),technical_failure:resumed?resumed.technical_failure:item.technical_failure,started:Boolean(resumed)};});
__EXPORT_STATE__
__TIMING_SETUP__
function emptyField(){return {state:"",basis:"",reuse_confirmed:false};}
function fieldFromRecord(record){return record?{state:record.state||"",basis:record.basis,reuse_confirmed:record.reuse_confirmed}:emptyField();}
function element(tag,text,parent,className){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;if(parent)parent.append(node);return node;}
__EDITABLE__
function recordForExport(field,label){if(!field.state&&!field.basis)return null;if(field.state&&!STATES.includes(field.state))throw new Error(`${label} has an invalid state.`);return {state:field.state||null,basis:field.basis,reuse_confirmed:field.reuse_confirmed};}
function reusableEarlier(previous){return Boolean(previous&&STATES.includes(previous.state)&&typeof previous.basis==="string"&&previous.basis.trim());}
function reuseEarlier(field,previous){if(!reusableEarlier(previous))return false;field.state=previous.state;field.basis=previous.basis;field.reuse_confirmed=true;return true;}
function editField(field,key,value){field[key]=value;field.reuse_confirmed=false;}
function buildJudgment(item,draft){if(!STATES.includes(draft.prior_exposure))throw new Error(`Case ${item.case_id} needs an explicit prior-exposure response.`);if(draft.recognition&&!STATES.includes(draft.recognition))throw new Error(`Case ${item.case_id} has an invalid recognition response.`);const components={};for(const key of COMPONENT_KEYS)components[key]=recordForExport(draft.components[key],key);const support={a:recordForExport(draft.region_support.a,"Region support A"),b:recordForExport(draft.region_support.b,"Region support B")};return {case_id:item.case_id,prior_exposure:draft.prior_exposure,recognition:draft.recognition||null,regions:__JUDGMENT_REGIONS__,region_support:PACKET.phase==="PRIMARY"?{a:null,b:null}:support,components,technical_failure:draft.technical_failure};}
__BUILD_ANSWERS__
function setBox(box,region){if(!region){box.hidden=true;return;}box.hidden=false;box.style.left=`${region[0]*100}%`;box.style.top=`${region[1]*100}%`;box.style.width=`${(region[2]-region[0])*100}%`;box.style.height=`${(region[3]-region[1])*100}%`;}
function stateSelect(labelText,value,onChange,parent){const label=element("label",labelText,parent);const select=element("select",undefined,label);select.setAttribute("aria-label",labelText);for(const [v,t] of [["","Choose explicitly"],["YES","YES"],["NO","NO"],["UNKNOWN","UNKNOWN"]]){const option=element("option",t,select);option.value=v;}select.value=value;select.addEventListener("change",()=>onChange(select));return select;}
function makeImageCard(item,draft,side,parent){const card=element("article",undefined,parent,"image-card");element("h3",`Image ${side.toUpperCase()}`,card);if(!item.images){element("p","No image was delivered for this case.",card,"failure");return;}const imageData=item.images[side],viewport=element("div",undefined,card,"viewport"),frame=element("div",undefined,viewport,"frame"),img=element("img",undefined,frame);img.src=imageData.asset;img.alt=`Anonymous supplied crop ${side.toUpperCase()}`;img.draggable=false;const overlay=element("div",undefined,frame,"overlay"),proposal=element("div",undefined,overlay,"region-box proposal"),prior=element("div",undefined,overlay,"region-box prior"),drawn=element("div",undefined,overlay,"region-box drawn");proposal.setAttribute("aria-hidden","true");prior.setAttribute("aria-hidden","true");drawn.setAttribute("aria-hidden","true");const proposed=PACKET.phase==="AUDIT"?item.regions[side]:null,previous=item.previous&&item.previous.regions?item.previous.regions[side]:null;setBox(proposal,proposed);setBox(prior,previous);setBox(drawn,PACKET.phase==="PRIMARY"?draft.regions[side]:null);const note=element("p",PACKET.phase==="PRIMARY"?(draft.regions[side]?"Green box: your current region.":"Drag on the image to mark a broad lateral-torso region."):proposed?"Amber box: fixed proposal.":"No proposal box supplied.",card,"hint");note.setAttribute("role","status");note.setAttribute("aria-live","polite");if(item.previous&&item.previous.regions)element("p",previous?"Blue dashed box: your earlier region.":"No earlier region was recorded.",card,"hint");const controls=element("div",undefined,card,"controls"),mode=element("button","Native 100%",controls);mode.type="button";mode.setAttribute("aria-label",`View image ${side.toUpperCase()} at native 100% or fit to window`);mode.dataset.viewControl="true";mode.addEventListener("click",()=>{const native=frame.classList.toggle("native");mode.textContent=native?"Fit to window":"Native 100%";});img.addEventListener("error",()=>imageDeliveryFailed(draft,side));if(PACKET.phase==="PRIMARY"){let drawStart=null,originalRegion=null;const clear=element("button","Clear region",controls);clear.type="button";clear.setAttribute("aria-label",`Clear region for image ${side.toUpperCase()}`);clear.addEventListener("click",()=>{if(!editable()||!draft.prior_exposure)return;draft.regions[side]=null;setBox(drawn,null);note.textContent="No region drawn.";});const pointAt=(event)=>{const rect=img.getBoundingClientRect();return rect.width&&rect.height?[Math.min(1,Math.max(0,(event.clientX-rect.left)/rect.width)),Math.min(1,Math.max(0,(event.clientY-rect.top)/rect.height))]:null;};img.addEventListener("pointerdown",(event)=>{if(!editable()||!draft.prior_exposure||!img.naturalWidth)return;drawStart=pointAt(event);if(!drawStart)return;originalRegion=draft.regions[side];img.setPointerCapture(event.pointerId);draft.regions[side]=[drawStart[0],drawStart[1],drawStart[0],drawStart[1]];setBox(drawn,draft.regions[side]);event.preventDefault();});img.addEventListener("pointermove",(event)=>{if(!drawStart||!img.hasPointerCapture(event.pointerId))return;const end=pointAt(event);if(!end)return;draft.regions[side]=[Math.min(drawStart[0],end[0]),Math.min(drawStart[1],end[1]),Math.max(drawStart[0],end[0]),Math.max(drawStart[1],end[1])];setBox(drawn,draft.regions[side]);});img.addEventListener("pointerup",(event)=>{if(!drawStart||!img.hasPointerCapture(event.pointerId))return;const end=pointAt(event)||drawStart;img.releasePointerCapture(event.pointerId);drawStart=null;draft.regions[side]=[Math.min(draft.regions[side][0],end[0]),Math.min(draft.regions[side][1],end[1]),Math.max(draft.regions[side][0],end[0]),Math.max(draft.regions[side][1],end[1])];const roi=draft.regions[side];if(roi[0]>=roi[2]||roi[1]>=roi[3]){draft.regions[side]=originalRegion;setBox(drawn,originalRegion);note.textContent="Drag a non-empty rectangle inside the image.";}else note.textContent="Green box: your region.";originalRegion=null;});img.addEventListener("pointercancel",()=>{drawStart=null;draft.regions[side]=originalRegion;setBox(drawn,originalRegion);originalRegion=null;note.textContent="Region drawing was canceled.";});}}
function imageDeliveryFailed(draft,side){const message=`Image ${side.toUpperCase()} failed to load.`;const visible=document.createElement("p");visible.className="failure";visible.textContent=message;const card=document.querySelector(`[data-case-id="${draft.case_id}"] .pair`);if(card)card.append(visible);if(!draft.technical_failure)draft.technical_failure={stage:"image_delivery",reason:message};}
function addRecordControl(parent,label,field,previous){const section=element("section",undefined,parent,"component"),select=stateSelect(label,field.state,(control)=>{if(!editable()){control.value=field.state;return;}editField(field,"state",control.value);reuseNote.textContent="";},section),basisLabel=element("label","Basis",section),basis=element("textarea",undefined,basisLabel);basis.setAttribute("aria-label",`${label} basis`);basis.value=field.basis;basis.addEventListener("input",()=>{if(!editable()){basis.value=field.basis;return;}editField(field,"basis",basis.value);reuseNote.textContent="";});let reuseNote=element("p","",section,"hint");if(previous){element("p",`Your earlier judgment: ${previous.state||"no state selected"}. Basis: ${previous.basis}`,section,"hint");if(reusableEarlier(previous)){const reuse=element("button","Reuse my earlier judgment for this component",section);reuse.type="button";reuse.addEventListener("click",()=>{if(!editable()||!reuseEarlier(field,previous))return;select.value=field.state;basis.value=field.basis;reuseNote.textContent="You confirmed that your earlier judgment still applies. This is an applicability confirmation, not a new independent vote.";});}}return {select,basis};}
function renderCase(item,index){const draft=drafts[index],card=element("section",undefined,document.getElementById("cases"),"case");card.dataset.caseId=item.case_id;element("h2",`Case ${index+1}`,card);if(draft.technical_failure)element("p",`${draft.technical_failure.stage}: ${draft.technical_failure.reason}`,card,"failure");const prior=stateSelect("Prior exposure",draft.prior_exposure,(control)=>{if(!editable()){control.value=draft.prior_exposure;return;}if(!STATES.includes(control.value)&&draft.started){control.value=draft.prior_exposure;return;}draft.prior_exposure=control.value;draft.started=STATES.includes(control.value);updateControls();},card);draft.priorControl=prior;const recognition=stateSelect("Do you recognize this photograph/animal from prior work?",draft.recognition,(control)=>{if(!editable()){control.value=draft.recognition;return;}draft.recognition=control.value;},card);draft.recognitionControl=recognition;const pair=element("div",undefined,card,"pair");makeImageCard(item,draft,"a",pair);makeImageCard(item,draft,"b",pair);if(PACKET.phase==="AUDIT"){const support=element("section",undefined,card,"component");element("h3","Human anatomical support for the proposed regions",support);addRecordControl(support,"Region support A",draft.region_support.a,null);addRecordControl(support,"Region support B",draft.region_support.b,null);}const fields=element("section",undefined,card,"component");element("h3","Component judgments",fields);const labels={visibility_a:"Visibility in image A",detail_a:"Marking detail in image A",visibility_b:"Visibility in image B",detail_b:"Marking detail in image B",same_side:"Same anatomical side",common_extent:"Common anatomical extent"};const previous=item.previous&&item.previous.components?item.previous.components:{};for(const key of COMPONENT_KEYS)addRecordControl(fields,labels[key],draft.components[key],previous[key]||null);}
function updateControls(){const open=editable();for(const draft of drafts){if(draft.priorControl)draft.priorControl.disabled=!open;for(const control of document.querySelectorAll(`[data-case-id] select, [data-case-id] textarea, [data-case-id] button`)){const owner=control.closest("[data-case-id]");if(owner&&owner.dataset.caseId===draft.case_id){if(control===draft.priorControl||control.dataset.viewControl)continue;control.disabled=!open||!draft.started;}}}}
__UPDATE_CLOCK__
function downloadPayload(payload){const url=URL.createObjectURL(new Blob([payload],{type:"application/json"})),link=document.createElement("a");link.href=url;link.download=`__DOWNLOAD_NAME__${PACKET.packet_id}-${PACKET.assessor_id}-${PACKET.phase}.json`;document.body.append(link);link.click();link.remove();__URL_CLEANUP__}
__EXPORT_ANSWERS__
document.getElementById("phase").textContent=`${PACKET.phase} review · ${PACKET.assessor_id}`;
for(let i=0;i<PACKET.cases.length;i++)renderCase(PACKET.cases[i],i);
if(!PACKET.cases.length)element("p","No cases were supplied.",document.getElementById("cases"));
document.getElementById("download").addEventListener("click",exportAnswers);
__CLOCK_INITIALIZATION__
</script></body></html>'''


def render_component_review_page(
    packet: dict[str, Any], *, resume_answers: dict[str, Any] | None = None,
    source_export_sha256: str | None = None,
) -> str:
    """Render an offline timed review or an untimed continuation for one assessor."""
    public = _component_review_packet(packet)
    continuation = resume_answers is not None
    if source_export_sha256 is not None and (
        not isinstance(source_export_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", source_export_sha256)
    ):
        raise ValueError("source_export_sha256 must be a lowercase SHA-256 digest")
    if continuation and source_export_sha256 is None:
        raise ValueError("source_export_sha256 is required when resuming component answers")
    if not continuation and source_export_sha256 is not None:
        raise ValueError("source_export_sha256 requires resume_answers")

    resume = _component_resume_answers(resume_answers, public) if continuation else None
    rendered_packet = dict(public)
    if continuation:
        del rendered_packet["time_limit_seconds"]
    def encode(value: Any) -> str:
        return json.dumps(
            value, ensure_ascii=True, allow_nan=False, separators=(",", ":"),
        ).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    replacements = {
        "__PACKET__": encode(rendered_packet),
        "__CLOCK_ELEMENT__": "" if continuation else '<p id="clock" class="status" role="status" aria-live="polite"></p>',
        "__SESSION_INSTRUCTIONS__": (
            "<p>This is an untimed continuation of your own earlier answers. You may download an export, "
            "continue editing, and download again; each export contains the current answers.</p>"
            if continuation else
            "<p>Session time includes instructions and idle time; it is not attention time. "
            "The first download freezes the answers.</p>"
        ),
        "__ANSWER_SCHEMA__": '"pferi.component_review_continuation_answers.1"' if continuation else '"pferi.component_review_answers.1"',
        "__RESUME_ANSWERS__": encode(resume) if continuation else "null",
        "__EXPORT_STATE__": "" if continuation else "let firstPayload=null;",
        "__TIMING_SETUP__": "" if continuation else f"const LIMIT_MS={public['time_limit_seconds']}*1000;\nconst pageStartedAt=clockNow();",
        "__EDITABLE__": (
            "function editable(){return true;}" if continuation else
            'const now=()=>clockNow();\nfunction clockNow(){const value=performance.now();if(!Number.isFinite(value))throw new Error("The review clock returned a non-finite value.");return value;}\nfunction editable(){return firstPayload===null&&now()-pageStartedAt<LIMIT_MS;}'
        ),
        "__JUDGMENT_REGIONS__": (
            "{a:draft.regions.a,b:draft.regions.b}" if continuation else
            'PACKET.phase==="PRIMARY"?{a:draft.regions.a,b:draft.regions.b}:{a:item.regions.a,b:item.regions.b}'
        ),
        "__BUILD_ANSWERS__": (
            'function buildAnswers(){const judgments=[];for(let i=0;i<drafts.length;i++){if(drafts[i].started)judgments.push(buildJudgment(PACKET.cases[i],drafts[i]));}return {schema_version:ANSWER_SCHEMA,packet_id:PACKET.packet_id,assessor_id:PACKET.assessor_id,phase:PACKET.phase,source_export_sha256:"'
            + source_export_sha256 + '",timing_mode:"UNTIMED",judgments};}'
            if continuation else
            'function buildAnswers(){const judgments=[];for(let i=0;i<drafts.length;i++){if(drafts[i].started)judgments.push(buildJudgment(PACKET.cases[i],drafts[i]));}const seconds=(now()-pageStartedAt)/1000;if(!Number.isFinite(seconds)||seconds<0)throw new Error("The session timer returned an invalid duration.");return {schema_version:ANSWER_SCHEMA,packet_id:PACKET.packet_id,assessor_id:PACKET.assessor_id,phase:PACKET.phase,session_wall_seconds:seconds,judgments};}'
        ),
        "__UPDATE_CLOCK__": "" if continuation else 'function updateClock(){const elapsed=now()-pageStartedAt,remaining=Math.max(0,Math.ceil((LIMIT_MS-elapsed)/1000));document.getElementById("clock").textContent=firstPayload?"Export frozen. Re-downloads are identical.":elapsed>=LIMIT_MS?"Time limit reached. Editing is disabled; partial export remains available.":`Time remaining: ${remaining} seconds. Editing includes idle and instruction time.`;updateControls();}',
        "__DOWNLOAD_NAME__": "pferi-component-review-continuation-" if continuation else "pferi-component-review-",
        "__URL_CLEANUP__": "queueMicrotask(()=>URL.revokeObjectURL(url));" if continuation else "setTimeout(()=>URL.revokeObjectURL(url),1000);",
        "__EXPORT_ANSWERS__": (
            'function exportAnswers(){const message=document.getElementById("message");try{const payload=JSON.stringify(buildAnswers(),null,2)+"\\n";downloadPayload(payload);message.className="status";message.textContent=`Downloaded ${JSON.parse(payload).judgments.length} started case(s). You can continue editing and export again.`;}catch(error){message.className="status error";message.textContent=error.message;}}'
            if continuation else
            'function exportAnswers(){const message=document.getElementById("message");try{const payload=firstPayload===null?JSON.stringify(buildAnswers(),null,2)+"\\n":firstPayload;downloadPayload(payload);if(firstPayload===null)firstPayload=payload;message.className="status";message.textContent=`Downloaded ${JSON.parse(payload).judgments.length} started case(s). The first download is frozen; later downloads are identical.`;updateClock();}catch(error){message.className="status error";message.textContent=error.message;}}'
        ),
        "__CLOCK_INITIALIZATION__": "updateControls();" if continuation else "updateClock();setInterval(updateClock,1000);",
    }
    html = re.sub(r"__[A-Z_]+__", lambda match: replacements[match.group()], _COMPONENT_HTML)
    if re.search(r"__[A-Z_]+__", html):
        raise AssertionError("component review template contains an unresolved placeholder")
    return html
