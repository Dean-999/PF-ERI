"""Prepare blinded image-attribute labelling sessions and collect their exported answers."""

import argparse
import json
from pathlib import Path

from pferi.data.image_attributes import collect_image_attributes, prepare_image_attributes


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    image_prepare = commands.add_parser("image-attributes-prepare", help="prepare blinded image-attribute labelling sessions; refuses to overwrite")
    image_prepare.add_argument("--output", type=Path, default=root / "local_data/annotations/image_attributes")
    image_collect = commands.add_parser("image-attributes-collect", help="validate exported image-attribute answers into a fresh labels record")
    image_collect.add_argument("folder", type=Path)
    image_collect.add_argument("--answers", type=Path, nargs="+", required=True)
    image_collect.add_argument("--output", type=Path, help="fresh directory inside folder/private")
    args = parser.parse_args(argv)
    if args.command == "image-attributes-prepare":
        receipt = prepare_image_attributes(args.output)
        result = {
            "folder": str(args.output.resolve()), "status": receipt["status"],
            "sessions": [
                {"session_id": session["session_id"], "items": session["items"], "retest": session["retest"]}
                for session in receipt["sessions"]
            ],
        }
    else:
        output = args.output or args.folder / "private/collected"
        labels = collect_image_attributes(args.folder, args.answers, output)
        result = {
            "folder": str(output), "answers": labels["answers"], "unanswered_items": len(labels["unanswered_item_ids"]),
            "intra_rater_retest": labels["intra_rater_retest"], "stop_rule": labels["stop_rule"],
        }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
