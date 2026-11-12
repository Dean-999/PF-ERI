"""Inspect, qualify or run the user-local Qwen annotation producer."""

import argparse
import json
import sys
from pathlib import Path

# The bundled CLI must execute its shipped source tree, not an older installed
# package that may take precedence over the extracted bundle.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if not (SOURCE_ROOT / "pferi" / "annotation_producer.py").is_file():
    raise RuntimeError("annotation producer CLI requires the sibling src/pferi source package")
sys.path.insert(0, str(SOURCE_ROOT))

from pferi.annotation_producer import (  # noqa: E402
    preflight, producer_quality, regenerate_producer_report,
    run_producer, run_producer_smoke,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="inspect the pinned runtime and CUDA/BF16 support")
    run = commands.add_parser("run", help="run both orientations for each valid input slot")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, required=True)
    smoke = commands.add_parser("smoke", help="run both orientations on synthetic geometry images")
    smoke.add_argument("--output", type=Path, required=True)
    smoke.add_argument("--cache-dir", type=Path, required=True)
    report = commands.add_parser("report", help="regenerate a report from one saved run")
    report.add_argument("folder", type=Path)
    quality = commands.add_parser("quality", help="read the saved quality gate for one run")
    quality.add_argument("folder", type=Path)
    constraints = commands.add_parser("check-constraints", help="qualify the optional decoder on CPU without model calls")
    constraints.add_argument("--tokenizer-dir", type=Path, required=True)
    constraints.add_argument("--run-record", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "preflight":
        result = preflight()
    elif args.command == "run":
        result = run_producer(args.input, args.output, args.cache_dir, version=2)
    elif args.command == "smoke":
        result = run_producer_smoke(args.output, args.cache_dir)
    elif args.command == "quality":
        result = producer_quality(args.folder)
    elif args.command == "check-constraints":
        from pferi.producer_constraints import qualify_producer_constraints

        result = qualify_producer_constraints(args.tokenizer_dir, args.run_record)
    else:
        result = regenerate_producer_report(args.folder)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.command == "preflight":
        return 0 if result["ready"] else 1
    if args.command in {"run", "smoke"}:
        return 0 if result["quality_gate"]["status"] == "PASS" else 2
    if args.command == "check-constraints":
        return 0 if result["status"] == "PASS_WITH_LIMITS" else 2
    if args.command == "quality":
        if result["status"] == "LEGACY_NOT_REINTERPRETED":
            return 3
        return 0 if result["status"] == "PASS" else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
