"""Run the elected native mask census once and retain its exact measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from pferi.data import mask_census
from pferi.data.core import sha256_file
from pferi.mask_qa import qa


def _digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--risk", type=Path, default=Path("outputs/m2/risk_preparation"))
    parser.add_argument("--output", type=Path, default=Path("outputs/m2/mask_census/report.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    config = {"wall_seconds": mask_census.WALL_SECONDS, "processes": 1,
              "roles": ["FIT"], "lead_rule": "SAME_RECORDED_ENCOUNTER_OPPOSITE_HORIZONTAL_ONLY"}
    try:
        report = mask_census.census(args.risk.resolve(), started)
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = {
            "status": "INCONCLUSIVE",
            "binding_failure": {"type": type(error).__name__, "detail": str(error)},
            "elapsed_seconds": time.monotonic() - started,
            "planned_images": None, "attempted_images": None, "failed_images": None,
            "inputs": {}, "by_source": {}, "leads": [], "images": [],
        }
    report.update(
        schema_version="pferi.mask_census_report.1", pipeline_version="native_mask_census_1",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        implementation_sha256={str(p): sha256_file(p) for p in map(
            Path, (__file__, mask_census.__file__, qa.__file__))},
        config=config, config_sha256=_digest(config), input_manifest_sha256=_digest(report["inputs"]),
        model_calls=0, assessor_minutes=0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8") as f:
        temporary = Path(f.name)
        try:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
            f.close()
            os.link(temporary, args.output)
        finally:
            temporary.unlink()
    summary = {key: report[key] for key in (
        "status", "elapsed_seconds", "planned_images", "attempted_images", "failed_images", "by_source",
    )}
    if "binding_failure" in report:
        summary["binding_failure"] = report["binding_failure"]
    print(json.dumps(summary, indent=2))
    if report["status"] == "INCONCLUSIVE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
