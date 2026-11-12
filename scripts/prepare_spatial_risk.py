"""Prepare and inspect the full-cohort raw spatial-token cache; extraction is user-local."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _summary(report: dict, folder: Path) -> dict:
    report_path = Path(folder) / "report.json"
    return {
        **{key: report[key] for key in (
            "schema_version", "stage", "status", "producer_kind", "counts",
            "scientific_status", "selected_image_ids", "training_run_admitted",
        ) if key in report},
        "report_path": str(report_path) if report_path.is_file() else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="bind all frozen target endpoints without a model")
    prepare.add_argument("--scores", type=Path, required=True)
    prepare.add_argument("--targets", type=Path, required=True)
    extract = commands.add_parser(
        "extract", help="user-local only: extract raw DINO tokens within the fixed 600-second ceiling",
    )
    extract.add_argument("--plan", type=Path, required=True)
    report = commands.add_parser("report", help="verify the exact saved plan or cache without a model")
    report.add_argument("--run", type=Path, required=True)
    for command in (prepare, extract):
        command.add_argument("--output", type=Path, required=True)
    for command in (prepare, extract, report):
        command.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if not args.worker:
        if args.command != "report" and (args.output.exists() or args.output.is_symlink()):
            raise FileExistsError(f"spatial risk output already exists: {args.output}")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[name] = "1"
        seconds = 600 if args.command == "extract" else 60
        forwarded = list(sys.argv[1:] if argv is None else argv)
        command = [sys.executable, str(Path(__file__).resolve()), *forwarded, "--worker"]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=seconds)
        except subprocess.TimeoutExpired:
            if args.command == "report":
                print("Spatial risk report replay exceeded 60 seconds.", file=sys.stderr)
            else:
                from pferi.spatial_risk_preparation import record_spatial_risk_timeout

                report_data = record_spatial_risk_timeout(args.output, args.command, seconds)
                print(json.dumps(_summary(report_data, args.output), indent=2, sort_keys=True,
                                 allow_nan=False))
            return 124
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        return completed.returncode

    from pferi.spatial_risk_preparation import (
        extract_spatial_risk,
        prepare_spatial_risk,
        spatial_risk_preparation_report,
    )

    if args.command == "prepare":
        saved = prepare_spatial_risk(args.scores, args.targets, args.output)
    elif args.command == "extract":
        saved = extract_spatial_risk(args.plan, args.output)
    else:
        saved = spatial_risk_preparation_report(args.run)
    folder = args.run if args.command == "report" else args.output
    print(json.dumps(_summary(saved, folder), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
