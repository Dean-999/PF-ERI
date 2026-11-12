from __future__ import annotations

import re
import shutil
import subprocess
from copy import deepcopy

import pytest

from pferi.data.review_page import (
    _component_resume_answers, _component_review_packet, render_component_review_page, render_detail_trial_page,
    render_reference_recovery_page, render_review_page,
    render_witness_region_page,
    render_witness_review_page,
    render_witness_joint_summary,
)


def test_joint_summary_preserves_source_text_orientation_and_pixels_without_another_form():
    import base64
    from io import BytesIO
    from PIL import Image

    stream = BytesIO()
    Image.new("RGB", (2, 3), (15, 35, 55)).save(stream, format="PNG")
    png = stream.getvalue()
    assets = {key: {"pair_id": "private_pair", "canonical_role": role,
                    "data_url": "data:image/png;base64," + base64.b64encode(png).decode(),
                    "region": [0.1, 0.2, 0.8, 0.9]} for key, role in (("i1", "a"), ("i2", "b"))}
    image = {"admissibility": "ADMISSIBLE", "visibility": "YES", "detail": "YES",
             "anatomical_support": "Visible torso <script>not executable</script>",
             "boundary_limits": "Visible shoulder and haunch limits", "uncertainty": "Unresolved mapping",
             "prior_exposure": "RECALL", "delivery_state": "DELIVERED", "delivery_failed": False,
             "locked_at_utc": "2026-11-03T12:00:00Z", "mechanical_issues": []}
    pair = {"display_index": 1, "display_a": "a", "display_b": "b", "same_side": "YES",
            "common_extent": "YES", "extent_kind": "CONDITIONAL", "side_basis": "Original basis",
            "anatomical_witness": "Original shared-patch assertion", "mapping_uncertainty": "Mapping remains unsupported",
            "delivery_failed": False, "locked_at_utc": "2026-11-03T12:01:00Z", "mechanical_issues": []}
    collection = {"mapped_images": {p: {k: deepcopy(image) for k in assets} for p in ("assessor_a", "assessor_b")},
                  "mapped_pairs": {p: {"private_pair": deepcopy(pair)} for p in ("assessor_a", "assessor_b")},
                  "delivery_events": []}
    collection["mapped_pairs"]["assessor_b"]["private_pair"].update(display_a="b", display_b="a")
    original = deepcopy(collection)
    html = render_witness_joint_summary(collection, {"collection_sha256": "a" * 64}, assets)
    assert collection == original
    assert "Final joint check (case count: 1)" in html
    assert "image A = canonical b, image B = canonical a" in html
    assert "Mapping remains unsupported" in html and "CONDITIONAL" in html
    assert "Prior exposure" in html and "RECALL" in html and "DELIVERED" in html
    assert "Recorded delivery events: 0" in html
    assert "&lt;script&gt;not executable&lt;/script&gt;" in html and "<script>" not in html
    assert all(tag not in html for tag in ("<input", "<textarea", "<button", "<form"))
    urls = re.findall(r'<img src="([^"]+)"', html)
    assert len(urls) == 2
    assert all(base64.b64decode(url.split(",", 1)[1]) == png for url in urls)
    assert "at most 15 elapsed minutes total" in html and "Joint resolution: PENDING" in html


def test_witness_review_locks_images_before_pairs_and_carries_time_and_applicability():
    p = {
        "schema_version": "pferi.witness_review_packet.1", "packet_id": "ab12",
        "assessor_id": "assessor_a", "collection_sha256": "a" * 64,
        "previous_seconds": 629.531, "time_limit_seconds": 2070.469,
        "images": [{"item_id": key, "asset": f"images/{key}.png", "width": 600,
                    "height": 400, "region": [0.1, 0.2, 0.8, 0.9]} for key in ("11", "22")],
        "cases": [{"case_id": "33", "image_a": "11", "image_b": "22"}],
    }
    html = render_witness_review_page(p)
    leaked = deepcopy(p)
    leaked["images"][0]["previous_support"] = "peer answer"
    with pytest.raises(ValueError, match="exactly"):
        render_witness_review_page(leaked)
    reset = deepcopy(p)
    reset["time_limit_seconds"] = 2700
    with pytest.raises(ValueError, match="carry"):
        render_witness_review_page(reset)
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise witness review sequencing")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = r'''
const assert=require("node:assert/strict");let now=1000,timer;
Date.now=()=>now;global.setInterval=f=>timer=f;
const all=[],ids={};
function el(tag){const e={tag,children:[],style:{},value:"",appendChild(c){this.children.push(c);},
 querySelectorAll(){return this.children;},click(){}};all.push(e);return e;}
global.document={createElement:el,getElementById:id=>ids[id]||(ids[id]=el("div")),querySelectorAll:()=>all};
'''
    checks = r'''
assert.equal(active(),false);document.getElementById("setup").value="30";document.getElementById("start").onclick();
assert.equal(active(),true);assert.equal(beginPairs(),false);assert.equal(document.getElementById("pairs").children.length,0);
all.filter(e=>e.tag==="img").forEach(e=>e.onload());
for(const r of unary){Object.assign(r,{prior_exposure:"RECALL",admissibility:"ADMISSIBLE",visibility:"YES",detail:"YES",anatomical_support:"Visible lateral torso",boundary_limits:"Shoulder and haunch bounds",uncertainty:"No unresolved boundary observed"});}
unary[0].boundary_limits="";assert.equal(lockImage(unary[0]),false);unary[0].boundary_limits="Visible limits";
unary[0].visibility="UNKNOWN";assert.equal(imageValid(unary[0]),false);unary[0].detail="NOT_APPLICABLE";assert.equal(imageValid(unary[0]),true);
unary[0].visibility="NOT_ASSESSED";unary[0].admissibility="UNRESOLVED";assert.equal(imageValid(unary[0]),true);unary[0].admissibility="ADMISSIBLE";
unary[0].visibility="YES";unary[0].detail="YES";
assert.equal(lockImage(unary[0]),true);assert.equal(beginPairs(),false);assert.equal(lockImage(unary[1]),true);assert.equal(beginPairs(),true);
const relation=relations[0];Object.assign(relation,{same_side:"YES",common_extent:"NO",side_basis:"Visible same-side anatomy",anatomical_witness:"",mapping_uncertainty:"Bounds remain separated under stated alternatives"});
assert.equal(pairValid(relation),false);relation.anatomical_witness="Stated anatomical exclusion bounds";assert.equal(extentKind(relation),"CONDITIONAL");assert.equal(pairValid(relation),true);
relation.same_side="NO";assert.equal(extentKind(relation),"STRUCTURAL_OPPOSITE_SIDE");assert.equal(pairValid(relation),true);
relation.same_side="UNKNOWN";assert.equal(pairValid(relation),false);relation.common_extent="NOT_APPLICABLE";assert.equal(pairValid(relation),true);
relation.same_side="NOT_ASSESSED";assert.equal(pairValid(relation),true);assert.equal(extentKind(relation),"NOT_APPLICABLE");
relation.same_side="YES";relation.common_extent="NO";assert.equal(lockPair(relation),true);assert.equal(relation.extent_kind,"CONDITIONAL");
now=1000+(PACKET.time_limit_seconds-30)*1000;timer();assert.equal(active(),false);const original=JSON.parse(frozen);
assert.ok(Math.abs(original.total_assessor_seconds-2700)<1e-6);assert.equal(original.previous_assessor_seconds,629.531);
assert.deepEqual(original.images[0].region,PACKET.images[0].region);assert.equal(original.pairs[0].common_extent,"NO");
assert.equal(lockImage(unary[0]),false);const first=frozen;now+=1000;timer();assert.equal(frozen,first);
'''
    result = subprocess.run([node, "-e", harness + script + checks], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_witness_region_page_excludes_pair_metadata_and_preserves_incomplete_answers():
    witness = {
        "schema_version": "pferi.witness_region_packet.1", "packet_id": "aa11",
        "assessor_id": "assessor_a", "rubric_version": "pferi.lateral_coat.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB", "time_limit_minutes": 45,
        "images": [{"item_id": "bb22", "asset": "images/cc33.png", "width": 100, "height": 50}],
    }
    page = render_witness_region_page(witness)
    other_proposer = deepcopy(witness)
    other_proposer["assessor_id"] = "assessor_b"
    assert "Assessor B only" in render_witness_region_page(other_proposer)
    leaked = deepcopy(witness)
    leaked["images"][0]["pair_id"] = "secret"
    with pytest.raises(ValueError, match="exactly"):
        render_witness_region_page(leaked)
    duplicated = deepcopy(witness)
    duplicated["images"].append(deepcopy(duplicated["images"][0]))
    with pytest.raises(ValueError, match="distinct"):
        render_witness_region_page(duplicated)
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise region phase exports")
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = r'''
const assert=require("node:assert/strict");let now=1000,timer;
Date.now=()=>now;global.setInterval=f=>timer=f;
const all=[],ids={};
function el(tag){const e={tag,children:[],style:{},value:"",naturalWidth:100,
 appendChild(c){this.children.push(c);},setAttribute(k,v){this[k]=v;},
 getBoundingClientRect(){return {left:0,top:0,width:100,height:50};},
 setPointerCapture(){},releasePointerCapture(){},click(){}};all.push(e);return e;}
global.document={createElement:el,getElementById:id=>ids[id]||(ids[id]=el("div")),querySelectorAll:()=>all};
'''
    checks = r'''
assert.equal(editable(),false);document.getElementById("start").onclick();assert.equal(editable(),false);
document.getElementById("setup").value="60";document.getElementById("start").onclick();assert.equal(editable(),true);
const coords=all.filter(e=>e.type==="number");
[.1,.2,.9,.8].forEach((v,i)=>coords[i].value=String(v));coords[0].oninput();
assert.deepEqual(records[0].region,[.1,.2,.9,.8]);assert.equal(records[0].status,"PROPOSED");
coords[2].value="1.1";coords[2].oninput();assert.equal(regionValid(records[0].region),false);
document.getElementById("save").onclick();assert.equal(frozen,null);
records[0].status="UNASSESSED";records[0].region=null;
now=2641000;timer();assert.equal(editable(),false);
const original=JSON.parse(frozen);assert.equal(original.session_wall_seconds,2640);
assert.equal(original.total_assessor_seconds,2700);assert.equal(original.setup_seconds,60);
assert.equal(original.records[0].status,"UNASSESSED");assert.equal(original.records[0].region,null);
assert.equal(original.phase,"IMAGE_REGION_PROPOSAL");assert.equal(original.packet_id,"aa11");
coords[0].value="0.3";coords[0].oninput();assert.equal(records[0].region,null);
assert.equal(frozen,JSON.stringify(original,null,2));assert.equal(original.records[0].support,"");
'''
    result = subprocess.run([node, "-e", harness + script + checks], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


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


def recovery_packet():
    return {
        "schema_version": "pferi.reference_recovery_packet.1", "packet_id": "a1b2c3",
        "assessor_id": "assessor_a", "rubric_version": "pferi.lateral_coat.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB", "time_limit_seconds": 600,
        "cases": [{
            "case_id": case_id,
            "images": {
                "a": {"asset": f"images/{case_id}a.png", "width": 640, "height": 480},
                "b": {"asset": f"images/{case_id}b.png", "width": 640, "height": 480},
            },
            "historical": {
                "prior_exposure": "NO",
                "components": {
                    "a": {"visibility": "YES", "detail": "YES", "region": [0.1, 0.2, 0.7, 0.8]},
                    "b": {"visibility": "YES", "detail": "NO", "region": [0.2, 0.1, 0.8, 0.9]},
                    "same_side": "YES", "common_extent": "YES",
                },
                "reason": "Historical note with <unsafe-looking text>",
            },
        } for case_id in ("ca5e01", "ca5e02")],
    }


def test_reference_recovery_page_is_offline_readonly_and_distinguishes_statuses():
    html = render_reference_recovery_page(recovery_packet())
    assert "not a fresh blind rating" in html and "or training truth" in html
    assert "do not discuss cases until both first JSON exports are saved" in html
    assert "at most five wall-clock minutes" in html and "actual joint duration and reasons separately" in html
    assert "lateral torso from shoulder to haunch, excluding the head, tail, and limbs" in html
    assert "Facing direction, similar markings, or similar boxes do not establish side or extent" in html
    assert "image quality alone is not an anatomical basis" in html
    assert "all six text fields are present and both images loaded" in html
    assert '"schema_version":"pferi.reference_recovery_packet.1"' in html
    assert "pferi.reference_recovery_answers.1" in html
    assert '"SUPPLEMENTED"' in html and '"UNRESOLVED"' in html
    assert "TECHNICAL_FAILURE" in html and "INCOMPLETE" in html and "MISSING" in html
    assert "Historical categories" in html and 'input type="radio"' not in html
    assert "firstPayload=payload" in html
    assert "input" in html and "withinLimit()" in html and "editedValue(input.value,accepted)" in html
    assert "textContent" in html and "innerHTML" not in html
    assert "localStorage" not in html and "document.cookie" not in html
    assert "fetch(" not in html and "XMLHttpRequest" not in html
    assert "<script src=" not in html and "<link rel=" not in html
    assert "SAME" not in html and "DIFFERENT" not in html and "source_path" not in html
    assert "\\u003cunsafe-looking text\\u003e" in html


def test_reference_recovery_packet_trust_boundary_and_judgment_status_logic():
    from pferi.data.review_answers import _validated_reference_recovery_export

    packet = recovery_packet()
    html = render_reference_recovery_page(packet)
    script = html.split("<script>", 2)[2].split("</script>", 1)[0]
    node = shutil.which("node")
    if node is not None:
        subprocess.run([node, "-e", "new Function(" + repr(script) + ");"], check=True, capture_output=True)
        helper = re.search(r"^function buildJudgment\b[\s\S]*?^}", script, re.MULTILINE)
        assert helper is not None
        current_fields = re.search(r"^function currentFields[^\n]*$", script, re.MULTILINE)
        assert current_fields is not None
        clock_helpers = [
            re.search(rf"^function {name}[^\n]*$", script, re.MULTILINE).group(0)
            for name in ("withinLimit", "mayEdit", "editedValue")
        ]
        clock_helpers.extend([
            re.search(r"^function update\b[\s\S]*?^}", script, re.MULTILINE).group(0),
            re.search(r"^function payloadForDownload[^\n]*$", script, re.MULTILINE).group(0),
        ])
        assert 'input.value=editedValue(input.value,accepted)' in script
        assert 'select.value=editedValue(select.value,acceptedStatus)' in script
        harness = "\n".join([
            'const assert=require("node:assert/strict");',
            'const FIELD_KEYS=["anatomy_a","anatomy_b","detail_a","detail_b","same_side","common_extent"];',
            'let now=0,firstPayload=null;const startedAt=0,LIMIT=600000;',
            'const Date={now:()=>now},performance={now:()=>0},PACKET={time_limit_seconds:600,packet_id:"p",assessor_id:"assessor_a"},ANSWER_SCHEMA="pferi.reference_recovery_answers.1";',
            'const clock={},document={getElementById:()=>clock};',
            current_fields.group(0), helper.group(0), *clock_helpers[:3],
            'const filled=Object.fromEntries(FIELD_KEYS.map(key=>[key,{value:"basis"}]));',
            'const state={case_id:"ca5e01",fields:filled,status:{value:"SUPPLEMENTED",disabled:false},loaded:[true,false],failure:null};',
            'const states=[state];',
            'assert.equal(buildJudgment(state).status,"INCOMPLETE");',
            'state.loaded=[true,true];assert.equal(buildJudgment(state).status,"SUPPLEMENTED");',
            'state.status.value="UNRESOLVED";assert.equal(buildJudgment(state).status,"UNRESOLVED");',
            'state.status.value="";for(const field of Object.values(state.fields))field.value="";',
            'assert.equal(buildJudgment(state).status,"MISSING");',
            'state.failure={stage:"image_delivery",reason:"missing"};',
            'assert.equal(buildJudgment(state).status,"TECHNICAL_FAILURE");',
            'state.failure=null;assert.equal(withinLimit(),true);assert.equal(mayEdit(),true);',
            'assert.equal(editedValue("new","old"),"new");',
            'now=LIMIT-1;assert.equal(mayEdit(),true);',
            'now=LIMIT;assert.equal(withinLimit(),false);assert.equal(mayEdit(),false);',
            'assert.equal(editedValue("late","accepted"),"accepted");',
            helper.group(0),
            clock_helpers[3], clock_helpers[4],
            'now=0;update();assert.equal(clock.textContent,"Time remaining: 600 seconds");',
            'assert.equal(state.fields.anatomy_a.disabled,false);',
            'now=LIMIT;update();assert.equal(clock.textContent,"Time limit reached. Editing is disabled; export remains available.");',
            'assert.equal(state.fields.anatomy_a.disabled,true);',
            'now=1;let first=payloadForDownload();assert.equal(JSON.parse(first).judgments[0].status,"MISSING");',
            'firstPayload=first;state.fields.anatomy_a.value="edited after export";',
            'assert.equal(payloadForDownload(),first);assert.equal(JSON.parse(firstPayload).judgments[0].fields.anatomy_a,"");',
            'update();assert.equal(clock.textContent,"Export frozen. Re-downloads are identical.");',
        ])
        result = subprocess.run([node, "-e", harness], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    else:
        pytest.skip("Node.js is required for the recovery judgment check")

    complete = {
        "case_id": packet["cases"][0]["case_id"], "status": "SUPPLEMENTED",
        "fields": {key: "support" for key in (
            "anatomy_a", "anatomy_b", "detail_a", "detail_b", "same_side", "common_extent",
        )}, "technical_failure": None,
    }
    export = {
        "schema_version": "pferi.reference_recovery_answers.1", "packet_id": packet["packet_id"],
        "assessor_id": packet["assessor_id"], "session_wall_seconds": 599.99,
        "judgments": [complete, {
            "case_id": packet["cases"][1]["case_id"], "status": "UNRESOLVED",
            "fields": {key: "" for key in complete["fields"]}, "technical_failure": None,
        }],
    }
    assert set(_validated_reference_recovery_export(export, packet)) == {
        case["case_id"] for case in packet["cases"]
    }
    bad_packet = deepcopy(export)
    bad_packet["judgments"][0]["fields"]["detail_a"] = " "
    with pytest.raises(ValueError, match="all six"):
        _validated_reference_recovery_export(bad_packet, packet)
    bad_mapping = deepcopy(packet)
    bad_mapping["cases"][1]["images"]["a"]["asset"] = "../secret.png"
    with pytest.raises(ValueError, match="images/<opaque-hex>.png"):
        render_reference_recovery_page(bad_mapping)


def component_packet(phase="PRIMARY"):
    regions = None if phase == "PRIMARY" else {"a": [0.1, 0.2, 0.7, 0.8], "b": None}
    previous = None if phase == "PRIMARY" else {
        "regions": {"a": [0.15, 0.25, 0.65, 0.75], "b": None},
        "components": {
            "visibility_a": {"state": "YES", "basis": "Earlier visible flank", "reuse_confirmed": False},
            "detail_a": None, "visibility_b": None, "detail_b": None,
            "same_side": None, "common_extent": None,
        },
    }
    return {
        "schema_version": "pferi.component_review_packet.1", "packet_id": "a1b2c3",
        "assessor_id": "assessor_a", "phase": phase,
        "primary_seal_sha256": None if phase == "PRIMARY" else "c" * 64,
        "time_limit_seconds": 600.5,
        "cases": [{
            "case_id": "ca5e01",
            "images": {
                "a": {"asset": "images/11aa.png", "width": 640, "height": 480},
                "b": {"asset": "images/22bb.png", "width": 640, "height": 480},
            },
            "regions": regions, "previous": previous, "technical_failure": None,
        }],
    }


def test_component_review_packet_is_strict_and_rejects_forged_or_private_fields():
    packet = component_packet()
    public = _component_review_packet(packet)
    assert public == packet

    invalid = deepcopy(packet)
    invalid["source_path"] = "/private/source.jpg"
    with pytest.raises(ValueError, match="exactly"):
        _component_review_packet(invalid)

    invalid = deepcopy(packet)
    invalid["cases"][0]["images"]["a"]["asset"] = "../source.jpg"
    with pytest.raises(ValueError, match="images/<opaque-hex>.png"):
        _component_review_packet(invalid)

    invalid = deepcopy(packet)
    invalid["cases"][0]["regions"] = {"a": [0, 0, 1, 1], "b": None}
    with pytest.raises(ValueError, match="null regions and previous"):
        _component_review_packet(invalid)

    for bad_limit in (True, float("nan"), 1201):
        invalid = deepcopy(packet)
        invalid["time_limit_seconds"] = bad_limit
        with pytest.raises(ValueError, match="finite number"):
            _component_review_packet(invalid)

    invalid = deepcopy(packet)
    invalid["cases"] = [deepcopy(packet["cases"][0]) for _ in range(13)]
    for index, case in enumerate(invalid["cases"]):
        case["case_id"] = f"{index + 1:02x}"
    with pytest.raises(ValueError, match="at most 12"):
        _component_review_packet(invalid)

    for bad_seal in (None, "abc", "x" * 64):
        invalid = component_packet("AUDIT")
        invalid["primary_seal_sha256"] = bad_seal
        with pytest.raises(ValueError, match="SHA-256"):
            _component_review_packet(invalid)

    invalid = component_packet("AUDIT")
    invalid["phase"] = "UNKNOWN"
    with pytest.raises(ValueError, match="PRIMARY or AUDIT"):
        _component_review_packet(invalid)

    invalid = component_packet("AUDIT")
    invalid["cases"][0]["previous"]["producer_categories"] = {"visibility_a": "YES"}
    with pytest.raises(ValueError, match="regions and components"):
        _component_review_packet(invalid)

    invalid = component_packet("AUDIT")
    invalid["cases"][0]["previous"]["components"]["visibility_a"]["state"] = "YES_DIFFERENT"
    with pytest.raises(ValueError, match="state must be null, YES, NO, or UNKNOWN"):
        _component_review_packet(invalid)

    draft_packet = component_packet("AUDIT")
    draft_packet["cases"][0]["previous"]["components"]["visibility_a"] = {
        "state": None, "basis": "Unfinished prior note", "reuse_confirmed": False,
    }
    draft_packet["cases"][0]["previous"]["components"]["detail_a"] = {
        "state": "NO", "basis": "", "reuse_confirmed": False,
    }
    assert _component_review_packet(draft_packet) == draft_packet

    invalid = component_packet("AUDIT")
    invalid["cases"][0]["previous"]["components"]["visibility_a"] = {
        "state": None, "basis": "Unfinished prior note", "reuse_confirmed": True,
    }
    with pytest.raises(ValueError, match="requires a complete earlier judgment"):
        _component_review_packet(invalid)

    invalid = component_packet()
    invalid["cases"][0]["images"] = None
    with pytest.raises(ValueError, match="technical_failure is required"):
        _component_review_packet(invalid)


def test_component_review_pages_are_offline_private_and_keep_audit_regions_fixed():
    primary = render_component_review_page(component_packet())
    assert '"schema_version":"pferi.component_review_packet.1"' in primary
    assert "pferi.component_review_answers.1" in primary
    assert "Choose prior exposure explicitly" in primary
    assert "Do you recognize this photograph/animal from prior work?" in primary
    assert "neither response is inferred from the other" in primary
    assert "UNKNOWN is an explicit judgment and is never filled in for you" in primary
    assert "input type=\"radio\"" not in primary
    assert "fetch(" not in primary and "XMLHttpRequest" not in primary
    assert "localStorage" not in primary and "document.cookie" not in primary
    assert "innerHTML" not in primary
    assert "<script src=" not in primary and "<link rel=" not in primary
    assert "source_path" not in primary and "same_identity" not in primary

    audit = render_component_review_page(component_packet("AUDIT"))
    assert "Amber box: fixed proposal." in audit
    assert "Blue dashed box: your earlier region." in audit
    assert "reuseEarlier(field,previous)" in audit
    assert "Reuse my earlier judgment for this component" in audit
    assert "applicability confirmation, not a new independent vote" in audit
    assert "primary_seal_sha256" in audit
    assert 'setAttribute("aria-label",labelText)' in primary
    assert 'setAttribute("aria-label",`${label} basis`)' in primary
    assert 'setAttribute("aria-label",`Clear region for image ${side.toUpperCase()}`)' in primary
    assert "Drag on the image to mark a broad lateral-torso region." in primary
    unsafe = component_packet("AUDIT")
    unsafe["cases"][0]["previous"]["components"]["visibility_a"]["basis"] = "</script><script>alert(1)</script>"
    safe_html = render_component_review_page(unsafe)
    assert "\\u003c/script\\u003e\\u003cscript\\u003ealert(1)\\u003c/script\\u003e" in safe_html


def test_component_review_javascript_preserves_partial_records_reuse_timer_and_export_lock():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the component review behavior check")
    html = render_component_review_page(component_packet("AUDIT"))
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    subprocess.run([node, "-e", "new Function(" + repr(script) + ");"], check=True, capture_output=True)
    functions = []
    for name in ("clockNow", "recordForExport", "reusableEarlier", "reuseEarlier", "editField", "buildJudgment", "buildAnswers", "editable", "imageDeliveryFailed", "updateControls", "updateClock", "downloadPayload", "exportAnswers"):
        match = re.search(rf"^function {name}\b[^\n]*", script, re.MULTILINE)
        assert match is not None, name
        functions.append(match.group(0))
    harness = "\n".join([
        'const assert=require("node:assert/strict");',
        'const COMPONENT_KEYS=["visibility_a","detail_a","visibility_b","detail_b","same_side","common_extent"];',
        'const STATES=["YES","NO","UNKNOWN"];const ANSWER_SCHEMA="pferi.component_review_answers.1";',
        'let tick=0;const performance={now:()=>tick};const pageStartedAt=0,LIMIT_MS=5000;',
        'let firstPayload=null;const now=()=>clockNow();',
        'const PACKET={phase:"AUDIT",packet_id:"p",assessor_id:"assessor_a"};',
        'const control={disabled:false,closest:()=>({dataset:{caseId:"case"}}),dataset:{}};',
        'const priorControl={disabled:false,closest:()=>({dataset:{caseId:"case"}}),dataset:{}};',
        'const clock={textContent:""},message={className:"",textContent:""},notices=[],pair={append:(value)=>notices.push(value)};',
        'const document={getElementById:(id)=>id==="clock"?clock:message,querySelectorAll:()=>[priorControl,control],querySelector:()=>pair,createElement:()=>({append(){},click(){},remove(){}}),body:{append(){}}};',
        'const downloads=[];const Blob=class{constructor(parts){this.parts=parts;}};const URL={createObjectURL:(blob)=>{downloads.push(blob.parts[0]);return "blob:local";},revokeObjectURL(){}};const setTimeout=()=>{};',
        *functions,
        'const prior={state:"YES",basis:"Earlier basis exactly",reuse_confirmed:false};const field={state:"",basis:"",reuse_confirmed:false};',
        'assert.equal(reusableEarlier({state:null,basis:"unfinished note",reuse_confirmed:false}),false);assert.equal(reusableEarlier({state:"NO",basis:"  ",reuse_confirmed:false}),false);',
        'assert.equal(reuseEarlier(field,null),false);assert.equal(reuseEarlier(field,prior),true);assert.deepEqual(field,{state:"YES",basis:"Earlier basis exactly",reuse_confirmed:true});',
        'editField(field,"basis","Changed basis");assert.equal(field.reuse_confirmed,false);',
        'const item={case_id:"case",regions:{a:[0.1,0.2,0.7,0.8],b:null}};PACKET.cases=[item,{case_id:"unstarted",regions:{a:null,b:null}}];',
        'const draft={case_id:"case",prior_exposure:"NO",recognition:"",regions:{a:null,b:null},region_support:{a:{state:"YES",basis:"Support A",reuse_confirmed:false},b:{state:"",basis:"",reuse_confirmed:false}},components:Object.fromEntries(COMPONENT_KEYS.map(key=>[key,{state:"",basis:"",reuse_confirmed:false}])),technical_failure:null,started:true,priorControl};',
        'imageDeliveryFailed(draft,"a");assert.deepEqual(draft.technical_failure,{stage:"image_delivery",reason:"Image A failed to load."});assert.equal(notices[0].textContent,"Image A failed to load.");',
        'draft.components.visibility_a=field;draft.components.detail_a={state:"NO",basis:"",reuse_confirmed:false};draft.components.detail_b={state:"",basis:"Unfinished note",reuse_confirmed:false};',
        'const partial=buildJudgment(item,draft);assert.deepEqual(partial.regions,{a:[0.1,0.2,0.7,0.8],b:null});assert.equal(partial.prior_exposure,"NO");assert.equal(partial.recognition,null);assert.deepEqual(partial.components.detail_a,{state:"NO",basis:"",reuse_confirmed:false});assert.deepEqual(partial.components.detail_b,{state:null,basis:"Unfinished note",reuse_confirmed:false});assert.deepEqual(partial.region_support,{a:{state:"YES",basis:"Support A",reuse_confirmed:false},b:null});',
        'draft.recognition="UNKNOWN";const recognized=buildJudgment(item,draft);assert.equal(recognized.prior_exposure,"NO");assert.equal(recognized.recognition,"UNKNOWN");draft.recognition="";',
        'assert.equal(recordForExport({state:"",basis:"",reuse_confirmed:false},"visibility_a"),null);',
        'const drafts=[draft,{...draft,case_id:"unstarted",started:false,priorControl:null}];',
        'tick=6000;assert.equal(editable(),false);',
        'assert.equal(buildAnswers().judgments.length,1);assert.ok(buildAnswers().session_wall_seconds>=5);',
        'updateControls();assert.equal(priorControl.disabled,true);assert.equal(control.disabled,true);',
        'exportAnswers();const first=downloads[0];const saved=JSON.parse(first).judgments[0];assert.equal(JSON.parse(first).judgments.length,1);assert.deepEqual(saved.components.detail_a,{state:"NO",basis:"",reuse_confirmed:false});assert.deepEqual(saved.components.detail_b,{state:null,basis:"Unfinished note",reuse_confirmed:false});assert.equal(saved.recognition,null);assert.equal(editable(),false);',
        'draft.components.visibility_a.basis="changed after download";tick=7000;exportAnswers();assert.equal(downloads[1],first);assert.match(clock.textContent,/Export frozen/);',
    ])
    result = subprocess.run([node, "-e", harness], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_component_review_continuation_hydrates_own_answers_and_remains_untimed_editable():
    packet = component_packet()
    for index in (2, 3):
        case = deepcopy(packet["cases"][0])
        case["case_id"] = f"ca5e0{index}"
        for side in ("a", "b"):
            case["images"][side]["asset"] = f"images/{index:02x}{side.encode().hex()}.png"
        packet["cases"].append(case)

    empty = {key: None for key in (
        "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
    )}
    resume = {
        "schema_version": "pferi.component_review_answers.1",
        "packet_id": packet["packet_id"], "assessor_id": packet["assessor_id"],
        "phase": packet["phase"], "session_wall_seconds": 812.25,
        "judgments": [
            {
                "case_id": "ca5e01", "prior_exposure": "UNKNOWN", "recognition": "YES",
                "regions": {"a": [0.1, 0.2, 0.7, 0.8], "b": None},
                "region_support": {"a": None, "b": None},
                "components": {
                    **empty,
                    "visibility_a": {"state": "NO", "basis": "Earlier visibility basis", "reuse_confirmed": False},
                    "detail_a": {"state": "YES", "basis": "Earlier detail basis", "reuse_confirmed": False},
                    "same_side": {"state": "NO", "basis": "Earlier side basis", "reuse_confirmed": False},
                    "common_extent": {"state": "YES", "basis": "Earlier extent basis", "reuse_confirmed": False},
                },
                "technical_failure": None,
            },
            {
                "case_id": "ca5e02", "prior_exposure": "NO", "recognition": None,
                "regions": {"a": None, "b": [0.2, 0.1, 0.8, 0.9]},
                "region_support": {"a": None, "b": None},
                "components": {
                    **empty,
                    "detail_a": {"state": None, "basis": "Unfinished draft note", "reuse_confirmed": False},
                },
                "technical_failure": None,
            },
        ],
    }
    source_hash = "d" * 64
    validated = _component_resume_answers(resume, packet)
    assert "session_wall_seconds" not in validated
    assert set(validated["judgments"]) == {"ca5e01", "ca5e02"}

    html = render_component_review_page(packet, resume_answers=validated, source_export_sha256=source_hash)
    assert 'const ANSWER_SCHEMA="pferi.component_review_continuation_answers.1";' in html
    assert 'source_export_sha256:"' + source_hash + '"' in html
    assert 'timing_mode:"UNTIMED"' in html
    assert '"time_limit_seconds"' not in html
    assert "session_wall_seconds" not in html
    assert "performance.now" not in html and "clockNow" not in html and 'id="clock"' not in html
    assert "setInterval" not in html and "setTimeout" not in html and "LIMIT_MS" not in html
    assert "firstPayload" not in html and "Export frozen" not in html and "freezes the answers" not in html
    assert 'setBox(drawn,PACKET.phase==="PRIMARY"?draft.regions[side]:null)' in html

    for invalid, message in (
        ({**resume, "packet_id": "ffffff"}, "packet_id does not match"),
        ({**resume, "assessor_id": "assessor_b"}, "assessor_id does not match"),
    ):
        with pytest.raises(ValueError, match=message):
            _component_resume_answers(invalid, packet)
    invalid = deepcopy(resume)
    invalid["judgments"][0]["case_id"] = "ffffff"
    with pytest.raises(ValueError, match="unknown or duplicate case_id"):
        _component_resume_answers(invalid, packet)
    invalid = deepcopy(resume)
    invalid["judgments"][0]["regions"]["a"] = [0.1, 0.2, 1.2, 0.8]
    with pytest.raises(ValueError, match="normalized non-empty"):
        _component_resume_answers(invalid, packet)
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        render_component_review_page(packet, resume_answers=validated, source_export_sha256="not-a-hash")

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the continuation export")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    subprocess.run([node, "-e", "new Function(" + repr(script) + ");"], check=True, capture_output=True)
    declarations = [
        next(line for line in script.splitlines() if line.startswith(f"const {name}="))
        for name in ("PACKET", "ANSWER_SCHEMA", "COMPONENT_KEYS", "STATES", "RESUME_ANSWERS", "drafts")
    ]
    functions = []
    for name in (
        "emptyField", "fieldFromRecord", "editable", "recordForExport", "editField",
        "buildJudgment", "buildAnswers", "downloadPayload", "exportAnswers",
    ):
        match = re.search(rf"^function {name}\b[^\n]*", script, re.MULTILINE)
        assert match is not None, name
        functions.append(match.group(0))
    harness = "\n".join([
        'const assert=require("node:assert/strict");', *declarations,
        'const message={className:"",textContent:""},downloads=[];let currentBlob=null;',
        'const link={href:"",download:"",click(){},remove(){}};',
        'const document={getElementById:()=>message,createElement:()=>link,body:{append(){}}};',
        'const Blob=class{constructor(parts){this.parts=parts;currentBlob=parts[0];}};',
        'const URL={createObjectURL:()=>{downloads.push(currentBlob);return "blob:local";},revokeObjectURL(){}};',
        'const queueMicrotask=(callback)=>callback();', *functions,
        'assert.equal(drafts.length,3);assert.equal(drafts[0].started,true);assert.equal(drafts[0].prior_exposure,"UNKNOWN");',
        'assert.equal(drafts[0].recognition,"YES");assert.deepEqual(drafts[0].regions,{a:[0.1,0.2,0.7,0.8],b:null});',
        'assert.equal(drafts[0].components.visibility_a.state,"NO");assert.equal(drafts[0].components.detail_a.state,"YES");',
        'assert.equal(drafts[1].components.detail_a.state,"");assert.equal(drafts[1].components.detail_a.basis,"Unfinished draft note");',
        'assert.equal(drafts[1].recognition,"");assert.equal(drafts[2].started,false);assert.equal(editable(),true);',
        'assert.equal(buildAnswers().judgments.length,2);exportAnswers();const first=JSON.parse(downloads[0]);',
        'assert.equal(first.schema_version,"pferi.component_review_continuation_answers.1");assert.equal(first.timing_mode,"UNTIMED");',
        'assert.equal(first.source_export_sha256,"' + source_hash + '");assert.equal("session_wall_seconds" in first,false);',
        'assert.equal(first.judgments[0].components.detail_a.state,"YES");assert.equal(first.judgments[0].components.common_extent.state,"YES");',
        'assert.deepEqual(first.judgments[0].regions,{a:[0.1,0.2,0.7,0.8],b:null});',
        'assert.deepEqual(first.judgments[1].components.detail_a,{state:null,basis:"Unfinished draft note",reuse_confirmed:false});',
        'assert.equal(first.judgments.length,2);editField(drafts[0].components.detail_a,"state","NO");exportAnswers();',
        'const second=JSON.parse(downloads[1]);assert.equal(second.judgments[0].components.detail_a.state,"NO");',
        'editField(drafts[0].components.detail_a,"basis","Edited after the second export");exportAnswers();',
        'const third=JSON.parse(downloads[2]);assert.equal(third.judgments[0].components.detail_a.basis,"Edited after the second export");',
        'drafts[2].prior_exposure="UNKNOWN";drafts[2].started=true;exportAnswers();',
        'assert.equal(JSON.parse(downloads[3]).judgments.length,3);assert.equal(editable(),true);',
    ])
    result = subprocess.run([node, "-e", harness], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
