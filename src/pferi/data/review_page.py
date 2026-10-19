"""Render a self-contained, anonymous assessor familiarization page."""
from __future__ import annotations

import json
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
