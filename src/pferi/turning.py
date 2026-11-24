"""Estimate readable two-flank completion in collected single-lynx event sequences."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np

from pferi.data.event_sides import CHOICES, COLLECTED_SCHEMA, SIDES

LABELS_SCHEMA = COLLECTED_SCHEMA
REPORT_SCHEMA = "pferi.turning_report.1"
METHOD_VERSION = "pferi.turning_method.1"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261112
INTERVAL_PERCENTILES = (2.5, 97.5)
GO_LOWER_BOUND = 0.20
STOP_UPPER_BOUND = 0.10
STRATUM_MIN_EVENTS = 20

FLANKS = CHOICES
LYNX_STATES = {*CHOICES, None}
TWO_FLANKS = "TWO_FLANKS"
NO_TWO_FLANKS = "NO_TWO_FLANKS"
UNRESOLVED = "UNRESOLVED"
EXCLUDED = "EXCLUDED"


def _valid_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value.lower()))


def _validate_labels(labels_doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(labels_doc, Mapping) or labels_doc.get("schema_version") != LABELS_SCHEMA:
        raise ValueError(f"labels must use schema {LABELS_SCHEMA!r}")
    if not _valid_sha256(labels_doc.get("preparation_sha256")):
        raise ValueError("labels preparation_sha256 must be a SHA-256 digest")
    answers = labels_doc.get("answers")
    if not isinstance(answers, list) or any(
            not isinstance(answer, dict) or not _valid_sha256(answer.get("sha256")) for answer in answers):
        raise ValueError("labels answers must contain review answer records with SHA-256 digests")
    events = labels_doc.get("events")
    if not isinstance(events, list):
        raise ValueError("labels events must be a list")

    seen_events = set()
    for event_index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"event {event_index} must be an object")
        for field in ("event_id", "location_id", "day_period", "failures", "single_lynx", "frames"):
            if field not in event:
                raise ValueError(f"event {event_index} is missing {field!r}")
        for field in ("event_id", "location_id", "day_period"):
            if not isinstance(event[field], str) or not event[field]:
                raise ValueError(f"event {event_index} {field} must be a non-empty string")
        if event["event_id"] in seen_events:
            raise ValueError(f"duplicate event_id: {event['event_id']!r}")
        seen_events.add(event["event_id"])
        if not isinstance(event["failures"], list) or any(not isinstance(item, dict) for item in event["failures"]):
            raise ValueError(f"event {event['event_id']!r} failures must be a list of objects")
        if event["single_lynx"] is not None and (
                not isinstance(event["single_lynx"], str) or event["single_lynx"] not in LYNX_STATES):
            raise ValueError(f"event {event['event_id']!r} single_lynx must be YES, NO, UNKNOWN, or null")
        frames = event["frames"]
        if not isinstance(frames, list):
            raise ValueError(f"event {event['event_id']!r} frames must be a list")
        frame_ids = set()
        for frame_index, frame in enumerate(frames):
            if not isinstance(frame, dict) or not all(key in frame for key in ("frame_id", "side", "flank")):
                raise ValueError(f"event {event['event_id']!r} frame {frame_index} is missing required fields")
            frame_id = frame["frame_id"]
            if not isinstance(frame_id, str) or not frame_id:
                raise ValueError(f"event {event['event_id']!r} frame {frame_index} frame_id must be a non-empty string")
            if frame_id in frame_ids:
                raise ValueError(f"event {event['event_id']!r} has duplicate frame_id {frame_id!r}")
            frame_ids.add(frame_id)
            side, flank = frame["side"], frame["flank"]
            if (side is None) != (flank is None):
                raise ValueError(f"event {event['event_id']!r} frame {frame_id!r} must answer side and flank together")
            if side is not None and (
                    not isinstance(side, str) or side not in SIDES
                    or not isinstance(flank, str) or flank not in FLANKS):
                raise ValueError(f"event {event['event_id']!r} frame {frame_id!r} has an unsupported side or flank")
    return events


def _validate_strata(strata: Mapping[str, Any] | None, known_locations: set[str]) -> dict[str, list[str]]:
    if strata is None:
        return {}
    if not isinstance(strata, Mapping):
        raise ValueError("strata must be a JSON object mapping names to location ID lists")
    checked = {}
    for name, locations in strata.items():
        if not isinstance(name, str) or not name:
            raise ValueError("stratum names must be non-empty strings")
        if (not isinstance(locations, list) or any(not isinstance(location, str) or not location
                                                   for location in locations)):
            raise ValueError(f"stratum {name!r} must contain a list of non-empty location IDs")
        if len(locations) != len(set(locations)):
            raise ValueError(f"stratum {name!r} contains duplicate location IDs")
        unknown = sorted(set(locations) - known_locations)
        if unknown:
            raise ValueError(f"stratum {name!r} contains unknown location IDs: {unknown}")
        checked[name] = list(locations)
    return checked


def _event_outcome(event: Mapping[str, Any]) -> tuple[str, int | None]:
    witnessed = set()
    unanswered = False
    for index, frame in enumerate(event["frames"], 1):
        if frame["side"] is None:
            unanswered = True
        elif frame["flank"] == "YES" and frame["side"] in ("LEFT", "RIGHT"):
            witnessed.add(frame["side"])
        if witnessed == {"LEFT", "RIGHT"}:
            return TWO_FLANKS, index
    return (UNRESOLVED if unanswered else NO_TWO_FLANKS), None


def _group_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = Counter(event["outcome"] for event in events)
    unresolved = outcomes[UNRESOLVED]
    share = outcomes[TWO_FLANKS] / len(events) if events and not unresolved else None
    if not events:
        status = "NO_ELIGIBLE_EVENTS"
    elif unresolved:
        status = "UNRESOLVED_OUTCOME"
    else:
        status = "DEFINED"
    return {
        "eligible_events": len(events),
        "location_clusters": len({event["location_id"] for event in events}),
        "outcomes": {key: outcomes[key] for key in (TWO_FLANKS, NO_TWO_FLANKS, UNRESOLVED)},
        "share": share,
        "interval_95": None,
        "status": status,
    }


def _cluster_bootstrap_interval(events: list[dict[str, Any]], *, seed: int, replicates: int) -> list[float] | None:
    if not events or any(event["outcome"] == UNRESOLVED for event in events):
        return None
    locations = sorted({event["location_id"] for event in events})
    event_counts = np.zeros(len(locations), dtype=np.int64)
    positive_counts = np.zeros(len(locations), dtype=np.int64)
    index = {location: position for position, location in enumerate(locations)}
    for event in events:
        position = index[event["location_id"]]
        event_counts[position] += 1
        positive_counts[position] += event["outcome"] == TWO_FLANKS
    draws = np.random.default_rng(seed).integers(0, len(locations), size=(replicates, len(locations)))
    samples = positive_counts[draws].sum(axis=1) / event_counts[draws].sum(axis=1)
    return [float(value) for value in np.percentile(samples, INTERVAL_PERCENTILES)]


def estimate_turning(labels_doc: Mapping[str, Any], *, strata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Estimate the share of eligible events that document both readable lateral flanks."""
    source_events = _validate_labels(labels_doc)
    known_locations = {event["location_id"] for event in source_events}
    checked_strata = _validate_strata(strata, known_locations)

    events = []
    exclusions = []
    for source in source_events:
        reasons = []
        if source["failures"]:
            reasons.append("SOURCE_FAILURES_PRESENT")
        else:
            if source["single_lynx"] == "NO":
                reasons.append("NOT_SINGLE_LYNX")
            elif source["single_lynx"] == "UNKNOWN":
                reasons.append("SINGLE_LYNX_UNKNOWN")
            elif source["single_lynx"] is None:
                reasons.append("SINGLE_LYNX_UNANSWERED")
            if len(source["frames"]) < 2:
                reasons.append("FEWER_THAN_TWO_FRAMES")
        eligible = not reasons
        outcome, completion_index = _event_outcome(source) if eligible else (EXCLUDED, None)
        record = {
            "event_id": source["event_id"],
            "location_id": source["location_id"],
            "day_period": source["day_period"],
            "eligible": eligible,
            "outcome": outcome,
            "first_two_flank_completion_index": completion_index,
            "exclusion_reasons": reasons,
        }
        events.append(record)
        if not eligible:
            exclusion = {"event_id": source["event_id"], "reasons": reasons}
            if source["failures"]:
                exclusion["source_failures"] = source["failures"]
            exclusions.append(exclusion)

    eligible_events = [event for event in events if event["eligible"]]
    primary = _group_summary(eligible_events)
    if primary["status"] == "DEFINED":
        primary["interval_95"] = _cluster_bootstrap_interval(
            eligible_events, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES,
        )
    by_day_period = {
        day_period: _group_summary([event for event in eligible_events if event["day_period"] == day_period])
        for day_period in sorted({event["day_period"] for event in events})
    }
    by_location = {
        location: _group_summary([event for event in eligible_events if event["location_id"] == location])
        for location in sorted({event["location_id"] for event in events})
    }
    prespecified_strata = {}
    for name, locations in checked_strata.items():
        location_set = set(locations)
        subgroup = [event for event in eligible_events if event["location_id"] in location_set]
        summary = _group_summary(subgroup)
        if summary["status"] == "DEFINED":
            summary["interval_95"] = _cluster_bootstrap_interval(
                subgroup, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES,
            )
        prespecified_strata[name] = summary

    qualifying_strata = [name for name, result in prespecified_strata.items()
                         if result["eligible_events"] >= STRATUM_MIN_EVENTS and result["interval_95"] is not None
                         and result["interval_95"][0] >= GO_LOWER_BOUND]
    overall_interval = primary["interval_95"]
    overall_go = overall_interval is not None and overall_interval[0] >= GO_LOWER_BOUND
    if overall_go or qualifying_strata:
        decision = {"status": "GO", "qualifying_strata": qualifying_strata}
    elif overall_interval is not None and overall_interval[1] < STOP_UPPER_BOUND:
        decision = {"status": "STOP", "qualifying_strata": []}
    else:
        decision = {"status": "INCONCLUSIVE", "qualifying_strata": []}

    return {
        "schema_version": REPORT_SCHEMA,
        "method_version": METHOD_VERSION,
        "labels_schema_version": LABELS_SCHEMA,
        "estimand": "Share of single-lynx events with at least two frames that document a readable LEFT and RIGHT flank.",
        "counts": {
            "events": len(events),
            "eligible_events": len(eligible_events),
            "excluded_events": len(exclusions),
            "eligible_outcomes": dict(primary["outcomes"]),
            "exclusion_reasons": dict(Counter(reason for event in exclusions for reason in event["reasons"])),
        },
        "primary": primary,
        "by_day_period": by_day_period,
        "by_location": by_location,
        "prespecified_strata": prespecified_strata,
        "decision": decision,
        "exclusions": exclusions,
        "events": events,
    }
