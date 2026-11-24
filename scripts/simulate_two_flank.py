"""Run the Stage B two-flank catalogue simulation on FIT and TUNE inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import two_flank_simulation  # noqa: E402


DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_PROVIDER = ROOT / "local_data/czechlynx/czechlynx_real.csv"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_SIDE_REPORT = ROOT / "outputs/m2/side_estimator/report.json"
DEFAULT_OUTPUT = ROOT / "outputs/m2/two_flank_simulation/report.json"
PIPELINE_VERSION = "pferi.two_flank_simulation_method.1"
REPORT_SCHEMA = "pferi.two_flank_simulation_report.1"


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _write_once_json(value: dict, path: Path) -> None:
    """Publish atomically without replacing a report from an earlier run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--provider", type=Path, default=DEFAULT_PROVIDER, help="dated CzechLynx metadata CSV")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS, help="adopted S1 predictions")
    parser.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD,
                        help="FIT out-of-fold S1 predictions")
    parser.add_argument("--side-report", type=Path, default=DEFAULT_SIDE_REPORT, help="S1 TUNE evaluation report")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if os.path.lexists(args.output):
        parser.error(f"refusing to overwrite existing report: {args.output}")

    paths = {
        "plan": args.plan,
        "provider": args.provider,
        "predictions": args.predictions,
        "out_of_fold": args.out_of_fold,
        "side_report": args.side_report,
    }
    raw_inputs = {name: path.read_bytes() for name, path in paths.items()}
    documents = {name: json.loads(raw_inputs[name]) for name in ("plan", "predictions", "out_of_fold", "side_report")}
    csv_rows = list(csv.DictReader(io.StringIO(raw_inputs["provider"].decode("utf-8-sig"), newline="")))

    report = two_flank_simulation.build_report(
        plan=documents["plan"], csv_rows=csv_rows, predictions=documents["predictions"],
        fit_out_of_fold=documents["out_of_fold"], side_report=documents["side_report"],
    )
    inputs = {
        name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw_inputs[name]).hexdigest()}
        for name, path in paths.items()
    }
    source_hashes = {
        "src/pferi/two_flank_simulation.py": hashlib.sha256(
            Path(two_flank_simulation.__file__).read_bytes()).hexdigest(),
        "scripts/simulate_two_flank.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dirty = bool(subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout)
    config = two_flank_simulation.CONFIG
    config_sha256 = _digest(config)
    report.update({"schema_version": REPORT_SCHEMA, "method_version": PIPELINE_VERSION,
                   "config_sha256": config_sha256})
    report["provenance"] = {
        "pipeline": "pferi.two_flank_simulation",
        "pipeline_version": PIPELINE_VERSION,
        "schema_version": REPORT_SCHEMA,
        "git_commit": _git_commit(),
        "git_dirty": dirty,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_manifest_sha256": _digest(inputs),
        "config_sha256": config_sha256,
        "config": config,
        "inputs": inputs,
        "source_sha256": source_hashes,
    }
    try:
        _write_once_json(report, args.output)
    except FileExistsError:
        parser.error(f"refusing to overwrite existing report: {args.output}")

    print(json.dumps({
        "report": str(args.output.resolve()),
        "identities": report["cohort"]["identities"],
        "dated_encounter_representatives": report["cohort"]["dated_encounter_representatives"],
        "turning_scenarios": len(report["scenarios"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
