"""Check, train, report, and package the bounded auxiliary encoder runtime."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if not (SOURCE_ROOT / "pferi/auxiliary_training.py").is_file():
    raise RuntimeError("train_auxiliary.py must run from a source package containing its sibling src/pferi")
sys.path.insert(0, str(SOURCE_ROOT))

from pferi.auxiliary_training import (
    ROOT,
    check_auxiliary,
    export_auxiliary_results,
    package_modelscope,
    regenerate_report,
    resume_auxiliary,
    run_auxiliary,
    status_auxiliary,
)

from pferi.auxiliary_coordination import recover_ownership
from pferi.auxiliary_validation import run_coordination_probe

if ROOT.resolve() != SOURCE_ROOT.parent.resolve():
    raise RuntimeError("train_auxiliary.py imported pferi from a different source checkout")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--config", type=Path, default=ROOT / "configs/auxiliary_training.yaml")
    check.add_argument("--persistent-root", type=Path)
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path, default=ROOT / "configs/auxiliary_training.yaml")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--persistent-root", type=Path, required=True)
    train.add_argument("--max-seconds", type=int, required=True)
    resume = commands.add_parser("resume")
    resume.add_argument("--config", type=Path, default=ROOT / "configs/auxiliary_training.yaml")
    resume.add_argument("--run", type=Path, required=True)
    resume.add_argument("--persistent-root", type=Path, required=True)
    resume.add_argument("--max-seconds", type=int, required=True)
    status = commands.add_parser("status")
    status.add_argument("--run", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--run", type=Path, required=True)
    export = commands.add_parser("export-results")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    package = commands.add_parser("package")
    package.add_argument("--config", type=Path, default=ROOT / "configs/auxiliary_training.yaml")
    package.add_argument("--output", type=Path, required=True)
    probe = commands.add_parser("coordination-probe", help="bounded model-free two-client NAS qualification")
    probe.add_argument("--persistent-root", type=Path, required=True)
    probe.add_argument("--probe-id", required=True)
    probe.add_argument("--participant", choices=("a", "b"), required=True)
    probe.add_argument("--max-seconds", type=int, default=120)
    recover = commands.add_parser("recover-ownership", help="archive a matching stale owner after external fencing")
    recover.add_argument("--run", type=Path, required=True)
    recover.add_argument("--evidence", type=Path, required=True)
    recover.add_argument("--expected-token", required=True)
    args = parser.parse_args(argv)
    if args.command == "coordination-probe":
        result = run_coordination_probe(
            args.persistent_root, args.probe_id, args.participant,
            max_seconds=args.max_seconds,
        )
    elif args.command == "recover-ownership":
        result = recover_ownership(args.run, args.evidence, args.expected_token)
    elif args.command == "check":
        result = check_auxiliary(args.config, persistent_root=args.persistent_root)
    elif args.command == "train":
        result = run_auxiliary(
            args.config, args.output, persistent_root=args.persistent_root,
            max_seconds=args.max_seconds,
        )
    elif args.command == "resume":
        result = resume_auxiliary(
            args.run, persistent_root=args.persistent_root,
            max_seconds=args.max_seconds, config_path=args.config,
        )
    elif args.command == "status":
        result = status_auxiliary(args.run)
    elif args.command == "report":
        result = regenerate_report(args.run)
    elif args.command == "export-results":
        result = export_auxiliary_results(args.run, args.output)
    else:
        result = package_modelscope(args.output, args.config)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
