from __future__ import annotations

import re
import shutil
import subprocess
from copy import deepcopy

import pytest

from pferi.data.review_page import render_review_page, render_detail_trial_page


def packet() -> dict:
    return {
        "schema_version": "pferi.review_packet.1",
        "packet_id": "a1b2c3",
        "assessor_id": "assessor_a",
        "rubric_version": "pferi.lateral_coat.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
        "time_limit_minutes": 30,
        "cases": [
            {
                "case_id": "ca5e01",
                "images": {
                    "a": {"asset": "images/11aa.png", "width": 640, "height": 480},
                    "b": {"asset": "images/22bb.png", "width": 800, "height": 600},
                },
            },
        ],
    }


def test_page_is_anonymous_offline_and_requires_explicit_review_actions() -> None:
    html = render_review_page(packet())

    assert "<title>Anonymous pair familiarization</title>" in html
    assert "<h1>Anonymous pair familiarization</h1>" in html
    assert "Candidate-rubric familiarization only" in html
    assert "up to six pairs or 30 minutes, whichever comes first" in html
    assert "Do not discuss cases until both assessors have saved their exports" in html
    assert "Preserve your first export unchanged" in html
    assert "No autosave." in html
    assert "The first download ends this session" in html
    assert "a re-download is identical" in html
    assert "Do not decide whether the animals are the same or different" in html
    assert "lateral torso from shoulder to haunch" in html
    assert "YES means a lateral-torso patch can be located" in html
    assert "NO means the admitted view clearly excludes or fully obscures the region" in html
    assert "UNKNOWN means anatomy, occlusion, or truncation prevents deciding" in html
    assert "boundaries and local layout" in html
    assert "Judge from visible anatomy" in html
    assert "overlapping anatomy on the same side" in html
    assert "Similar boxes or spots are insufficient" in html
    assert "Native 100%" in html and "Fit to window" in html
    assert "prior_exposure" in html and "Choose prior exposure" in html
    assert "common_extent" in html and "same_side" in html
    assert "pferi.review_answers.1" in html
    assert "session_wall_seconds" in html
    assert "including idle time" in html
    assert "images/11aa.png" in html and "images/22bb.png" in html
    assert "localStorage" not in html and "document.cookie" not in html
    assert "fetch(" not in html and "XMLHttpRequest" not in html
    assert "innerHTML" not in html
    assert "<script src=" not in html and "<link rel=" not in html
    assert "original_id" not in html and "source_path" not in html
    assert "same_identity" not in html and "model_suggestion" not in html
    assert "USABLE" not in html and "UNUSABLE" not in html


def test_packet_rejects_source_metadata_and_nonlocal_asset_paths() -> None:
    with_metadata = packet()
    with_metadata["cases"][0]["source_path"] = "/private/source.jpg"
    with pytest.raises(ValueError, match="exactly"):
        render_review_page(with_metadata)

    with_path = deepcopy(packet())
    with_path["cases"][0]["images"]["a"]["asset"] = "../source.jpg"
    with pytest.raises(ValueError, match="images/<opaque-hex>.png"):
        render_review_page(with_path)


def test_45_minute_packet_has_twelve_case_cap_and_stops_judgments_but_allows_export() -> None:
    packet_45 = deepcopy(packet())
    packet_45["time_limit_minutes"] = 45
    template = packet_45["cases"][0]
    packet_45["cases"] = []
    for index in range(12):
        case = deepcopy(template)
        case["case_id"] = f"{index + 1:02x}"
        for side in ("a", "b"):
            case["images"][side]["asset"] = f"images/{index + 1:02x}{side.encode().hex()}.png"
        packet_45["cases"].append(case)

    html = render_review_page(packet_45)
    assert "<title>Anonymous pair evidence review</title>" in html
    assert "<h1>Anonymous pair evidence review</h1>" in html
    assert "Full-component measurability and review-cost check only" in html
    assert "Anonymous pair familiarization" not in html
    assert "Candidate-rubric familiarization only" not in html
    assert "up to twelve pairs or 45 minutes" in html
    assert "const LIMIT_MS = 45 * 60 * 1000;" in html
    too_many = deepcopy(packet_45)
    too_many["cases"].append(deepcopy(too_many["cases"][0]))
    too_many["cases"][-1]["case_id"] = "ff"
    with pytest.raises(ValueError, match="at most 12 cases"):
        render_review_page(too_many)

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the 45-minute cutoff")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    functions = []
    for name in ("clockNow", "lockedCount", "allCasesLocked", "reviewStopped", "canEdit", "updateProgress"):
        match = re.search(rf"^function {name}\b[\s\S]*?^\}}", script, re.MULTILINE)
        assert match is not None
        functions.append(match.group(0))
    update_controls = re.search(r"^  function updateControls\b[\s\S]*?^  \}", script, re.MULTILINE)
    assert update_controls is not None
    packet_declaration = next(line for line in script.splitlines() if line.startswith("const PACKET = "))
    limit_declaration = next(line for line in script.splitlines() if line.startswith("const LIMIT_MS = "))
    harness = "\n".join([
        'const assert = require("node:assert/strict");',
        packet_declaration, limit_declaration,
        'let now=0,finished=false,firstExportPayload=null,currentIndex=0;',
        'const pageStartedAt=0,performance={now:()=>now};',
        'const state={started:true,locked:null,prior_exposure:"NO",a:{visibility:"",detail:""},b:{visibility:"",detail:""},same_side:"",common_extent:"",reason:""};',
        'const drafts=[state];let refreshCurrentCase=()=>{};',
        'const priorSelect={},sameSide={},extent={},reason={},lock={},relationHelp={},validation={};',
        'const imageInputs={a:{visibility:{},detail:{},structural:{}},b:{visibility:{},detail:{},structural:{}}};',
        'const imageCards={a:{updateVisibility(){}},b:{updateVisibility(){}}};',
        'const refreshValidation=()=>true,updateNavigation=()=>{};',
        'const ids={"case-progress":{},"time-remaining":{},"review-status":{},"export-answers":{}};',
        'const document={getElementById:(id)=>ids[id]};',
        *functions, update_controls.group(0),
        'assert.equal(LIMIT_MS,2700000);',
        'updateControls();assert.equal(imageInputs.a.visibility.disabled,false);',
        'now=LIMIT_MS;updateControls();',
        'assert.equal(reviewStopped(),true);assert.equal(priorSelect.disabled,true);',
        'assert.equal(imageInputs.a.visibility.disabled,true);assert.equal(sameSide.disabled,true);',
        'assert.equal(reason.disabled,false);assert.equal(lock.disabled,true);',
        'updateProgress();assert.equal(ids["export-answers"].disabled,false);',
    ])
    result = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_case_timer_pauses_between_cases_and_session_clock_includes_idle() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the inline timing helpers")

    script = render_review_page(packet()).split("<script>", 1)[1].split("</script>", 1)[0]
    helpers = []
    for name in (
        "clockNow", "pauseCaseTimer", "elapsedSeconds", "sessionWallSeconds",
        "getExportPayload", "freezeExportPayload",
    ):
        match = re.search(rf"^function {name}\b[\s\S]*?^\}}", script, re.MULTILINE)
        assert match is not None
        helpers.append(match.group(0))
    harness = "\n".join(
        [
            'const assert = require("node:assert/strict");',
            "let now = 1000;",
            "globalThis.performance = { now: () => now };",
            "const pageStartedAt = 1000;",
            "let firstExportPayload = null;",
            *helpers,
            "const state = { activeSince: 1000, elapsed_ms: 0 };",
            "now = 5000; pauseCaseTimer(state, now);",
            "now = 15000; assert.equal(elapsedSeconds(state), 4);",
            "state.activeSince = now; now = 18000; assert.equal(elapsedSeconds(state), 7);",
            "assert.equal(sessionWallSeconds(), 17);",
            'assert.throws(() => pauseCaseTimer({ activeSince: 20, elapsed_ms: 0 }, 19), /invalid elapsed duration/);',
            "now = Number.NaN;",
            'assert.throws(() => clockNow(), /non-finite value/);',
            'assert.throws(() => sessionWallSeconds(Number.NaN), /invalid elapsed duration/);',
            'const answer = { session_wall_seconds: 17, judgments: [{ reason: "first note" }] };',
            "const payload = getExportPayload(answer); freezeExportPayload(payload);",
            'answer.judgments[0].reason = "changed after download";',
            'assert.equal(getExportPayload({ session_wall_seconds: 99 }), payload);',
            'freezeExportPayload("replacement payload"); assert.equal(firstExportPayload, payload);',
        ]
    )
    result = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def detail_packet():
    image = {"asset": "images/11aa.png", "width": 32, "height": 24}
    return {
        "schema_version": "pferi.detail_trial_packet.1", "packet_id": "aabb",
        "assessor_id": "assessor_a", "rubric_version": "pferi.relative_detail.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB", "time_limit_minutes": 10,
        "cases": [{"case_id": "aa11", "context": image, "comparisons": [
            {"comparison_id": "a1", "images": {"a": dict(image), "b": dict(image)}},
            {"comparison_id": "a2", "images": {"a": dict(image), "b": dict(image)}},
        ]}],
    }


def test_detail_page_keeps_rankings_separate_from_evidence_labels():
    html = render_detail_trial_page(detail_packet())
    assert "three cases or 10 minutes" in html
    assert "INDISTINGUISHABLE" in html and "UNASSESSABLE" in html
    assert "Native 100%" in html
    assert "GAUSSIAN_BLUR" not in html and "SHAM" not in html
    assert "source_path" not in html and "USABLE" not in html
    assert "fetch(" not in html and "localStorage" not in html
    assert "firstPayload = payload" in html
    private = detail_packet()
    private["cases"][0]["condition"] = "SHAM"
    with pytest.raises(ValueError, match="exactly"):
        render_detail_trial_page(private)
    altered = detail_packet()
    altered["cases"][0]["comparisons"][0]["images"]["b"]["width"] = 31
    with pytest.raises(ValueError, match="preserve dimensions"):
        render_detail_trial_page(altered)


def test_detail_export_distinguishes_missing_incomplete_and_delivery_failure():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the detail export check")
    script = render_detail_trial_page(detail_packet()).split("<script>", 1)[1].split("</script>", 1)[0]
    subprocess.run([node, "-e", "new Function(" + repr(script) + ");"], check=True, capture_output=True)
    helper = re.search(r"^function buildDetailJudgment\b[\s\S]*?^\}", script, re.MULTILINE).group(0)
    update = re.search(r"^function update\b[\s\S]*?^\}", script, re.MULTILINE).group(0)
    harness = '\n'.join([
        'const assert = require("node:assert/strict");', helper,
        'let state={case_id:"a",prior_exposure:"",visibility:"",native_detail:"",comparisons:[],reason:"",technical_failure:null};',
        'assert.equal(buildDetailJudgment(state),null);',
        'state.prior_exposure="NO"; assert.throws(()=>buildDetailJudgment(state),/note/);',
        'state.reason="Unfinished"; assert.equal(buildDetailJudgment(state).status,"INCOMPLETE");',
        'state.visibility="NO";state.native_detail="UNKNOWN";state.comparisons=[{comparison_id:"x",relative_detail:"UNASSESSABLE"}];',
        'assert.equal(buildDetailJudgment(state).status,"COMPLETE");',
        'state.technical_failure={stage:"image_delivery",reason:"Missing fixture asset"};',
        'const failed=buildDetailJudgment(state); assert.equal(failed.status,"TECHNICAL_FAILURE");assert.equal(failed.components,null);',
        'let now=0,firstPayload=null;const startedAt=0,LIMIT=600000;const clock={};',
        'const performance={now:()=>now},document={getElementById:()=>clock};',
        'const exposure={value:"NO"},visibility={value:"YES"},detail={},reason={};',
        'const states=[{exposure,visibility,fields:[visibility,detail],reason,failure:null}];', update,
        'update();assert.equal(visibility.disabled,false);',
        'now=LIMIT;update();assert.equal(exposure.disabled,true);assert.equal(detail.disabled,true);assert.equal(reason.disabled,false);',
        'firstPayload="frozen";update();assert.equal(reason.disabled,true);',
    ])
    result = subprocess.run([node, "-e", harness], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
