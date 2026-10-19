"""Prepare anonymous review materials and inspect saved independent answers."""

import argparse
import json
from pathlib import Path

from pferi.data.review_answers import (
    collect_review_answers, inspect_review_preparation, summarize_review_answers,
)
from pferi.data.review_materials import prepare_qualification, register_qualification_exposure
from pferi.data.detail_trial import (
    prepare_detail_trial, inspect_detail_trial, register_detail_trial_exposure,
)


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="create one preparation; refuses to overwrite")
    prepare.add_argument("--config", type=Path, default=root / "configs/resources.yaml")
    prepare.add_argument("--protocol", choices=("familiarization", "measurability"), default="familiarization")
    prepare.add_argument("--output", type=Path)
    detail = commands.add_parser("detail-prepare", help="prepare the bounded relative-detail component trial")
    detail.add_argument("--config", type=Path, default=root / "configs/resources.yaml")
    detail.add_argument("--output", type=Path, default=root / "local_data/learning/detail_trial")
    for command in ("detail-inspect", "detail-record-exposure", "detail-summarize"):
        sub = commands.add_parser(command)
        sub.add_argument("folder", type=Path)
        if command == "detail-summarize":
            sub.add_argument("--answers", type=Path, nargs="+", required=True)
    for command in ("inspect", "record-exposure", "collect", "summarize"):
        sub = commands.add_parser(command)
        sub.add_argument("folder", type=Path)
        if command == "collect":
            sub.add_argument("--answers", type=Path, nargs="+", required=True)
            sub.add_argument("--output", type=Path, help="new directory inside folder/private")
    args = parser.parse_args(argv)
    if args.command == "detail-prepare":
        receipt = prepare_detail_trial(args.config, args.output)
        result = {"status": receipt["status"], "folder": str(args.output), "formal_evaluation": False}
    elif args.command == "detail-inspect":
        result = inspect_detail_trial(args.folder)
    elif args.command == "detail-record-exposure":
        record = register_detail_trial_exposure(args.folder)
        result = {"recorded_images": len(record["image_ids"]), "recorded_identities": len(record["individual_ids"])}
    elif args.command == "detail-summarize":
        from pferi.data.review_answers import summarize_detail_answers
        result = summarize_detail_answers(args.folder, args.answers)
    elif args.command == "prepare":
        default_folder = "measurability" if args.protocol == "measurability" else "qualification"
        output = args.output or root / "local_data/learning" / default_folder
        receipt = prepare_qualification(args.config, output, protocol=args.protocol)
        result = {"status": receipt["status"], "folder": str(output), "formal_evaluation": False}
    elif args.command == "inspect":
        result = inspect_review_preparation(args.folder)
    elif args.command == "record-exposure":
        record = register_qualification_exposure(args.folder)
        result = {
            "recorded_images": len(record["image_ids"]),
            "recorded_identities": len(record["individual_ids"]),
            "historical_access": record["historical_access"],
            "checkpoint_overlap": record["checkpoint_overlap"],
        }
    elif args.command == "summarize":
        result = summarize_review_answers(args.folder)
    else:
        output = args.output or args.folder / "private/collected"
        receipt = collect_review_answers(args.folder, args.answers, output)
        result = {"folder": str(output), "automatic_resolution": receipt["automatic_resolution"]}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
