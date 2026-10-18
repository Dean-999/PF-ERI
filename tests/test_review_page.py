from __future__ import annotations

import re
import shutil
import subprocess
from copy import deepcopy

import pytest

from pferi.data.review_page import render_review_page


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
