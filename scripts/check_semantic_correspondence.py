"""Preflight, run, bind, and replay one raw-correlation SFNet condition."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pferi.semantic_correspondence_check import (
    bind_sfnet_assets,
    regenerate_semantic_report,
    run_semantic_correspondence,
    semantic_correspondence_worker,
    semantic_preflight,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    bind = commands.add_parser("bind-assets", help="bind the observed local SFNet checkpoint and terms declaration")
    bind.add_argument("--checkpoint", type=Path, required=True)
    bind.add_argument("--terms-record", type=Path)
    bind.add_argument("--output", type=Path, required=True)

    preflight = commands.add_parser("preflight", help="check frozen plan, local checkpoint, source terms, and runtime modules")
    preflight.add_argument("--plan", type=Path, required=True)
    preflight.add_argument("--assets", type=Path, required=True)

    run = commands.add_parser("run", help="run the one supervised six-pair CPU condition")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--assets", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)

    report = commands.add_parser("report", help="regenerate diagnostics from saved arrays without model loading")
    report.add_argument("--run", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "bind-assets":
        value = bind_sfnet_assets(args.checkpoint, args.output, args.terms_record)
    elif args.command == "preflight":
        value = semantic_preflight(args.plan, args.assets)
    elif args.command == "run":
        if args.worker:
            semantic_correspondence_worker(args.plan, args.assets, args.output)
            return 0
        value = run_semantic_correspondence(args.plan, args.assets, args.output)
    else:
        value = regenerate_semantic_report(args.run)
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    return 2 if value.get("status") == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
