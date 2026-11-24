"""Estimate readable two-flank completion from collected Chornobyl event labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import turning  # noqa: E402


DEFAULT_LABELS = ROOT / "local_data/annotations/event_sides/collected/labels.json"
DEFAULT_OUTPUT = ROOT / "outputs/m2/turning"


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_once_json(value: dict, path: Path) -> None:
    """Publish a complete JSON report atomically without replacing an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS,
                        help="collected event-sides labels.json")
    parser.add_argument("--strata", type=Path, help="JSON mapping prespecified stratum names to location ID lists")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="directory for report.json")
    args = parser.parse_args(argv)

    report_path = args.output / "report.json"
    if os.path.lexists(report_path):
        parser.error(f"refusing to overwrite existing report: {report_path}")

    labels_bytes = args.labels.read_bytes()
    labels_doc = json.loads(labels_bytes)
    strata_bytes = args.strata.read_bytes() if args.strata else None
    strata_doc = json.loads(strata_bytes) if strata_bytes is not None else None
    if args.strata and not isinstance(strata_doc, dict):
        parser.error("--strata JSON must be an object mapping names to location ID lists")
    report = turning.estimate_turning(labels_doc, strata=strata_doc)

    inputs = {
        "labels": {"path": str(args.labels.resolve()), "sha256": hashlib.sha256(labels_bytes).hexdigest()},
    }
    if args.strata:
        inputs["strata"] = {"path": str(args.strata.resolve()), "sha256": hashlib.sha256(strata_bytes).hexdigest()}
    annotation_lineage = {
        "preparation_sha256": labels_doc["preparation_sha256"],
        "review_answers": labels_doc["answers"],
    }
    input_manifest = {"inputs": inputs, "annotation_lineage": annotation_lineage}
    config = {
        "eligible_event": "no source failures, single_lynx YES, and at least two frames",
        "positive_frame": "side LEFT or RIGHT and flank YES",
        "unanswered_frame": "side and flank are both null",
        "unresolved_event": "no two-flank completion and at least one unanswered frame",
        "bootstrap": "location-cluster percentile bootstrap",
        "replicates": turning.BOOTSTRAP_REPLICATES,
        "seed": turning.BOOTSTRAP_SEED,
        "interval_percentiles": list(turning.INTERVAL_PERCENTILES),
        "go_lower_bound": turning.GO_LOWER_BOUND,
        "stop_upper_bound": turning.STOP_UPPER_BOUND,
        "stratum_min_events": turning.STRATUM_MIN_EVENTS,
        "prespecified_strata": strata_doc or {},
    }
    code_hashes = {
        "src/pferi/turning.py": hashlib.sha256(Path(turning.__file__).read_bytes()).hexdigest(),
        "scripts/estimate_turning.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    input_manifest_sha256 = _digest(input_manifest)
    config_sha256 = _digest(config)
    report["provenance"] = {
        "pipeline": "pferi.turning",
        "pipeline_version": turning.METHOD_VERSION,
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_manifest_sha256": input_manifest_sha256,
        "config_sha256": config_sha256,
        "config": config,
        "inputs": inputs,
        "annotation_lineage": annotation_lineage,
        "code_sha256": code_hashes,
    }
    report["config_sha256"] = config_sha256
    try:
        _write_once_json(report, report_path)
    except FileExistsError:
        parser.error(f"refusing to overwrite existing report: {report_path}")

    print(json.dumps({
        "report": str(report_path.resolve()),
        "decision": report["decision"]["status"],
        "eligible_events": report["counts"]["eligible_events"],
        "share": report["primary"]["share"],
        "interval_95": report["primary"]["interval_95"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
