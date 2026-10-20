"""Check, train, predict or report the bounded user-local legacy-rating probe."""

import argparse
import json
from pathlib import Path

from pferi.legacy_probe import ROOT, check_probe, predict_saved_pair, regenerate_report, run_probe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=ROOT / "configs/legacy_probe.yaml")
        if name == "train":
            command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("report")
    command.add_argument("--run", type=Path, required=True)
    command = commands.add_parser("predict")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--fold", choices=("fold_1", "fold_2", "fold_3"), required=True)
    command.add_argument("--left", required=True)
    command.add_argument("--right", required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        _, _, prepared = check_probe(args.config)
        result = {"status": "METADATA_CHECKED_NOT_MODEL_VALIDATED",
                  "validation_pairs": prepared["allocation"]["oof_validation_union"]["support"]["pair_count"],
                  "near_duplicates": "NOT_ASSESSED", "learning_roles_registered": False}
    elif args.command == "train":
        result = run_probe(args.config, args.output)
    elif args.command == "report":
        result = regenerate_report(args.run)
    else:
        result = predict_saved_pair(args.run, args.fold, args.left, args.right)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
