"""Provision and software-qualify the isolated CPU component runtime."""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pferi.component_setup import prepare_header_repair, setup_components


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=shutil.which("python3.11"),
                        help="existing CPython 3.11 executable (default: python3.11 on PATH)")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--repair-constraint-path", action="store_true",
                           help="continue only the recorded pre-build UV space-path parser failure")
    operation.add_argument("--prepare-header-repair", action="store_true",
                           help="prepare the exact upstream header diff without applying or rebuilding")
    operation.add_argument("--apply-header-repair", action="store_true",
                           help="apply the prepared upstream header deletion and run one bounded rebuild")
    operation.add_argument("--complete-declared-dependency", action="store_true",
                           help="continue only the recorded MMDetection import failure within its original budget")
    args = parser.parse_args(argv)
    if args.prepare_header_repair:
        print(json.dumps(prepare_header_repair(), indent=2, sort_keys=True))
        return 0
    receipt = setup_components(args.python, repair_constraint_path=args.repair_constraint_path,
                               apply_header_repair=args.apply_header_repair,
                               complete_declared_dependency=args.complete_declared_dependency)
    print(json.dumps({key: receipt[key] for key in (
        "schema_version", "status", "runtime_directory", "asset_manifest",
        "resolved_dependencies", "scientific_benefit",
    )}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
