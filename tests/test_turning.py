from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pferi import turning


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/estimate_turning.py"
SHA = "a" * 64


def _frame(frame_id, side, flank):
    return {"frame_id": frame_id, "side": side, "flank": flank, "source_metadata": "retained"}


def _event(event_id, *, location="site-a", period="DAY", single="YES", frames=None, failures=None):
    return {
        "event_id": event_id,
        "location_id": location,
        "day_period": period,
        "single_lynx": single,
        "failures": failures or [],
        "frames": frames if frames is not None else [_frame(f"{event_id}-1", "LEFT", "YES"),
                                                       _frame(f"{event_id}-2", "RIGHT", "YES")],
    }


def _labels(events):
    return {
        "schema_version": turning.LABELS_SCHEMA,
        "preparation_sha256": SHA,
        "answers": [{"file": "review.json", "sha256": "b" * 64}],
        "events": events,
    }


def test_hand_example_tracks_completion_unknown_unanswered_and_exclusions():
    events = [
        _event("complete", frames=[_frame("c1", "LEFT", "UNKNOWN"),
                                    _frame("c2", "RIGHT", "YES"),
                                    _frame("c3", "LEFT", "YES")]),
        _event("assessed-negative", frames=[_frame("n1", "LEFT", "UNKNOWN"),
                                             _frame("n2", "FRONT", "NO")]),
        _event("unresolved", period="NIGHT", frames=[_frame("u1", "RIGHT", "YES"),
                                                        _frame("u2", None, None)]),
        _event("source-failed", location="failed-site", single=None, frames=[],
               failures=[{"reason": "UNREADABLE_FRAME_FILE", "frame_id": "x"}]),
        _event("not-single", single="NO"),
        _event("unknown-single", single="UNKNOWN"),
        _event("unanswered-single", single=None),
        _event("short", frames=[_frame("s1", "LEFT", "YES")]),
    ]

    report = turning.estimate_turning(_labels(events), strata={"failed only": ["failed-site"]})

    records = {event["event_id"]: event for event in report["events"]}
    assert records["complete"]["eligible"] is True
    assert records["complete"]["outcome"] == turning.TWO_FLANKS
    assert records["complete"]["first_two_flank_completion_index"] == 3
    assert records["assessed-negative"]["outcome"] == turning.NO_TWO_FLANKS
    assert records["unresolved"]["outcome"] == turning.UNRESOLVED
    assert report["primary"]["eligible_events"] == 3
    assert report["primary"]["outcomes"] == {turning.TWO_FLANKS: 1, turning.NO_TWO_FLANKS: 1,
                                               turning.UNRESOLVED: 1}
    assert report["primary"]["share"] is None
    assert report["primary"]["interval_95"] is None
    assert report["by_day_period"]["NIGHT"]["share"] is None
    assert report["prespecified_strata"]["failed only"]["status"] == "NO_ELIGIBLE_EVENTS"
    assert report["exclusions"][0] == {
        "event_id": "source-failed",
        "reasons": ["SOURCE_FAILURES_PRESENT"],
        "source_failures": [{"reason": "UNREADABLE_FRAME_FILE", "frame_id": "x"}],
    }
    assert {entry["event_id"]: entry["reasons"] for entry in report["exclusions"]} == {
        "source-failed": ["SOURCE_FAILURES_PRESENT"],
        "not-single": ["NOT_SINGLE_LYNX"],
        "unknown-single": ["SINGLE_LYNX_UNKNOWN"],
        "unanswered-single": ["SINGLE_LYNX_UNANSWERED"],
        "short": ["FEWER_THAN_TWO_FRAMES"],
    }
    assert report["by_location"]["failed-site"]["status"] == "NO_ELIGIBLE_EVENTS"


def test_cluster_bootstrap_resamples_locations_and_keeps_cluster_multiplicity(monkeypatch):
    class FixedRng:
        def integers(self, low, high, size):
            assert (low, high, size) == (0, 2, (3, 2))
            return np.array([[0, 0], [1, 1], [0, 1]])

    monkeypatch.setattr(turning.np.random, "default_rng", lambda seed: FixedRng())
    events = ([{"location_id": "site-a", "outcome": turning.TWO_FLANKS}] * 4
              + [{"location_id": "site-b", "outcome": turning.NO_TWO_FLANKS}])

    interval = turning._cluster_bootstrap_interval(events, seed=5, replicates=3)

    assert interval == pytest.approx([0.04, 0.99])


def test_decision_rules_cover_go_stop_inconclusive_and_prespecified_stratum():
    stop = turning.estimate_turning(_labels([
        _event("negative-1", frames=[_frame("a", "UNKNOWN", "UNKNOWN"), _frame("b", "FRONT", "NO")]),
        _event("negative-2", frames=[_frame("c", "OTHER", "UNKNOWN"), _frame("d", "REAR", "NO")]),
    ]))
    assert stop["primary"]["interval_95"] == [0.0, 0.0]
    assert stop["decision"]["status"] == "STOP"

    go = turning.estimate_turning(_labels([_event("positive-1"), _event("positive-2")]))
    assert go["primary"]["interval_95"] == [1.0, 1.0]
    assert go["decision"]["status"] == "GO"

    events = [_event(f"a-{index}", location="site-a") for index in range(20)]
    events += [_event(f"b-{index}", location="site-b", frames=[_frame(f"b{index}-1", "FRONT", "NO"),
                                                                   _frame(f"b{index}-2", "REAR", "NO")])
               for index in range(20)]
    stratified = turning.estimate_turning(_labels(events), strata={"site-a stratum": ["site-a"]})
    assert stratified["primary"]["interval_95"][0] < turning.GO_LOWER_BOUND
    assert stratified["prespecified_strata"]["site-a stratum"]["interval_95"] == [1.0, 1.0]
    assert stratified["decision"] == {"status": "GO", "qualifying_strata": ["site-a stratum"]}

    incomplete = turning.estimate_turning(_labels([_event("missing", frames=[_frame("x", None, None),
                                                                               _frame("y", "LEFT", "YES")])]))
    assert incomplete["decision"]["status"] == "INCONCLUSIVE"


def test_decision_threshold_boundaries_and_stratum_minimum():
    lower_boundary_events = [_event("lower-positive")]
    lower_boundary_events += [
        _event(f"lower-negative-{index}", frames=[_frame(f"ln{index}a", "FRONT", "NO"),
                                                    _frame(f"ln{index}b", "REAR", "NO")])
        for index in range(4)
    ]
    lower_boundary = turning.estimate_turning(_labels(lower_boundary_events))
    assert lower_boundary["primary"]["interval_95"][0] == turning.GO_LOWER_BOUND
    assert lower_boundary["decision"]["status"] == "GO"

    upper_boundary_events = [_event("upper-positive")]
    upper_boundary_events += [
        _event(f"upper-negative-{index}", frames=[_frame(f"un{index}a", "FRONT", "NO"),
                                                    _frame(f"un{index}b", "REAR", "NO")])
        for index in range(9)
    ]
    upper_boundary = turning.estimate_turning(_labels(upper_boundary_events))
    assert upper_boundary["primary"]["interval_95"][1] == turning.STOP_UPPER_BOUND
    assert upper_boundary["decision"]["status"] == "INCONCLUSIVE"

    events = [_event(f"a-{index}", location="site-a") for index in range(19)]
    events += [_event(f"b-{index}", location="site-b", frames=[_frame(f"b{index}-1", "FRONT", "NO"),
                                                                   _frame(f"b{index}-2", "REAR", "NO")])
               for index in range(20)]
    below_minimum = turning.estimate_turning(_labels(events), strata={"site-a stratum": ["site-a"]})
    assert below_minimum["prespecified_strata"]["site-a stratum"]["eligible_events"] == 19
    assert below_minimum["decision"]["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("strata", [
    {"unknown": ["not-in-catalogue"]},
    {"duplicate": ["site-a", "site-a"]},
    {"bad-value": "site-a"},
])
def test_strata_are_validated_against_all_catalogue_locations(strata):
    doc = _labels([_event("excluded", location="site-a", single="NO")])
    with pytest.raises(ValueError):
        turning.estimate_turning(doc, strata=strata)


def test_cli_writes_provenance_report_and_refuses_overwrite(tmp_path):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(_labels([_event("e1"), _event("e2", location="site-b")])), encoding="utf-8")
    strata_path = tmp_path / "strata.json"
    strata_path.write_text(json.dumps({"both sites": ["site-a", "site-b"]}), encoding="utf-8")
    output = tmp_path / "turning"
    command = [sys.executable, str(SCRIPT), "--labels", str(labels_path), "--strata", str(strata_path),
               "--output", str(output)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    completed = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=env)

    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    report_path = output / "report.json"
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    assert summary["report"] == str(report_path.resolve())
    assert summary["decision"] == "GO"
    provenance = report["provenance"]
    assert provenance["pipeline_version"] == turning.METHOD_VERSION
    assert provenance["git_commit"]
    assert provenance["generated_at_utc"].endswith("+00:00")
    assert provenance["config_sha256"] == report["config_sha256"]
    assert provenance["input_manifest_sha256"]
    assert provenance["annotation_lineage"]["preparation_sha256"] == SHA
    assert provenance["annotation_lineage"]["review_answers"][0]["sha256"] == "b" * 64
    assert provenance["inputs"]["labels"]["sha256"] == hashlib.sha256(labels_path.read_bytes()).hexdigest()
    assert set(provenance["code_sha256"]) == {"src/pferi/turning.py", "scripts/estimate_turning.py"}

    again = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=env)
    assert again.returncode != 0
    assert "refusing to overwrite existing report" in again.stderr
    assert report_path.read_bytes() == report_bytes


def test_cli_rejects_null_strata_document(tmp_path):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(_labels([_event("e1")])), encoding="utf-8")
    strata_path = tmp_path / "strata.json"
    strata_path.write_text("null", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--labels", str(labels_path), "--strata", str(strata_path),
         "--output", str(tmp_path / "out")],
        capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert completed.returncode == 2
    assert "--strata JSON must be an object" in completed.stderr
    assert not (tmp_path / "out/report.json").exists()
