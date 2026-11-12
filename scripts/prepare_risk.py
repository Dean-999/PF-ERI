"""Prepare development pair data and user-local native MiewID scores."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi.risk_preparation import (
    extract_risk_scores,
    prepare_risk_targets,
    record_risk_timeout,
    regenerate_risk_report,
    write_risk_catalog,
    write_risk_nomination,
    write_risk_plan,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("catalog", help="list metadata dependency groups without assigning roles")
    prepare = commands.add_parser("prepare", help="bind an explicit FIT/TUNE pair selection without a model")
    nominate = commands.add_parser("nominate", help="freeze the bounded metadata-only development pair design")
    nominate.add_argument("--design", type=Path, default=ROOT / "configs/risk_nomination.json")
    for command in (catalog, prepare):
        command.add_argument("--config", type=Path, default=ROOT / "configs/resources.yaml")
    prepare.add_argument("--selection", type=Path, required=True)
    extract = commands.add_parser("extract", help="user-local only: extract frozen native-crop MiewID features")
    extract.add_argument("--plan", type=Path, required=True)
    targets = commands.add_parser("targets", help="freeze M's threshold on TUNE and derive development errors")
    targets.add_argument("--scores", type=Path, required=True)
    report = commands.add_parser("report", help="replay the exact saved stage without a model")
    report.add_argument("--run", type=Path, required=True)
    for command in (catalog, nominate, prepare, extract, targets):
        command.add_argument("--output", type=Path, required=True)
    for command in (catalog, nominate, prepare, extract, targets, report):
        command.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if not args.worker:
        if args.command != "report" and args.output.exists():
            raise FileExistsError(args.output)
        seconds = 60
        if args.command == "extract":
            plan = json.loads((args.plan / "plan.json").read_text(encoding="utf-8"))
            seconds = plan["extraction_max_seconds"]
            if isinstance(seconds, bool) or not isinstance(seconds, int) or not 1 <= seconds <= 600:
                raise ValueError("plan extraction_max_seconds must be an integer from 1 through 600")
        forwarded = list(sys.argv[1:] if argv is None else argv)
        command = [sys.executable, str(Path(__file__).resolve()), *forwarded, "--worker"]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=seconds)
        except subprocess.TimeoutExpired:
            if args.command != "report":
                result = record_risk_timeout(args.output, args.command, seconds)
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            else:
                print("Risk report replay exceeded 60 seconds.", file=sys.stderr)
            return 124
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        return completed.returncode

    if args.command == "catalog":
        result = write_risk_catalog(args.config, args.output)
    elif args.command == "nominate":
        result = write_risk_nomination(args.design, args.output)
    elif args.command == "prepare":
        result = write_risk_plan(args.config, args.selection, args.output)
    elif args.command == "extract":
        from pferi.matcher import extract_miewid_features, load_miewid_model, miewid_model_config

        plan = json.loads((args.plan / "plan.json").read_text(encoding="utf-8"))
        if not plan.get("model_cache"):
            raise ValueError("the prepared plan has no pinned local MiewID cache")
        model_spec = miewid_model_config(Path(plan["model_cache"]))
        models = None

        def extract_features(crops):
            nonlocal models
            if models is None:
                models = load_miewid_model(Path(plan["model_cache"]))
            return extract_miewid_features(models, crops)

        result = extract_risk_scores(
            args.plan, args.output, extract_features=extract_features,
            model_spec=model_spec, producer_kind="PINNED_MIEWID_USER_LOCAL",
        )
    elif args.command == "targets":
        result = prepare_risk_targets(args.scores, args.output)
    else:
        result = regenerate_risk_report(args.run)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
