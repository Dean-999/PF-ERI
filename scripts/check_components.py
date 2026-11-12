"""Prepare or run the admitted six-crop component compatibility check."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pferi.component_check_run import (
    component_preflight, component_worker, prepare_component_check,
    regenerate_component_report, run_component_check,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="bind six FIT crops without model calls")
    prepare.add_argument("--output", type=Path, required=True)
    preflight = commands.add_parser("preflight", help="check packages and explicit local assets without loading models")
    preflight.add_argument("--assets", type=Path)
    run = commands.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--assets", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--backend-worker", choices=("xfeat", "animalpose"), help=argparse.SUPPRESS)
    report = commands.add_parser("report", help="regenerate diagnostics from saved arrays without models")
    report.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        value = prepare_component_check(args.output)
        value = {k: value[k] for k in ("schema_version", "stage", "status", "scientific_benefit")}
    elif args.command == "preflight":
        value = component_preflight(args.assets)
    elif args.command == "run":
        if args.backend_worker:
            component_worker(args.plan, args.assets, args.backend_worker, args.output)
            return 0
        value = run_component_check(args.plan, args.assets, args.output)
    else:
        value = regenerate_component_report(args.run)
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    return 2 if value["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
