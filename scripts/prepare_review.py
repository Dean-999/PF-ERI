"""Prepare blinded labelling and audit sessions and collect their exported answers."""

import argparse
import json
from pathlib import Path

from pferi.data import event_sides
from pferi.data.identity_audit import collect_identity_audit, prepare_identity_audit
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
    audit_prepare = commands.add_parser("identity-audit-prepare", help="prepare the blinded identity-reference audit session; refuses to overwrite")
    audit_prepare.add_argument("--output", type=Path, default=root / "local_data/annotations/identity_audit")
    audit_collect = commands.add_parser("identity-audit-collect", help="validate exported identity-audit answers into a fresh audit record")
    audit_collect.add_argument("folder", type=Path)
    audit_collect.add_argument("--answers", type=Path, nargs="+", required=True)
    audit_collect.add_argument("--output", type=Path, help="fresh directory inside folder/private")
    events_prepare = commands.add_parser("event-sides-prepare", help="prepare a blinded triggering-event review session")
    events_prepare.add_argument("--catalogue", type=Path, default=event_sides.CATALOGUE)
    events_prepare.add_argument("--image-root", type=Path, default=event_sides.IMAGE_ROOT)
    events_prepare.add_argument("--output", type=Path, default=event_sides.OUTPUT)
    events_collect = commands.add_parser("event-sides-collect", help="validate review answers and write collected/labels.json")
    events_collect.add_argument("folder", type=Path)
    events_collect.add_argument("--answers", type=Path, nargs="+", required=True, help="JSON exports; the newest is used")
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
    elif args.command == "image-attributes-collect":
        output = args.output or args.folder / "private/collected"
        labels = collect_image_attributes(args.folder, args.answers, output)
        result = {
            "folder": str(output), "answers": labels["answers"], "unanswered_items": len(labels["unanswered_item_ids"]),
            "intra_rater_retest": labels["intra_rater_retest"], "stop_rule": labels["stop_rule"],
        }
    elif args.command == "identity-audit-prepare":
        receipt = prepare_identity_audit(args.output)
        result = {
            "folder": str(args.output.resolve()), "status": receipt["status"], "items": len(receipt["items"]),
            "strata": receipt["strata"],
        }
    elif args.command == "identity-audit-collect":
        output = args.output or args.folder / "private/collected"
        audit = collect_identity_audit(args.folder, args.answers, output)
        result = {
            "folder": str(output), "answers": audit["answers"], "unanswered_items": len(audit["unanswered_item_ids"]),
            "counts": audit["counts"],
        }
    elif args.command == "event-sides-prepare":
        preparation = event_sides.prepare_event_sides(args.output, catalogue=args.catalogue, image_root=args.image_root)
        result = {
            "page": str(args.output / preparation["packet"]["page"]),
            "events": len(preparation["events"]),
            "events_with_failures": sum(bool(event["failures"]) for event in preparation["events"]),
        }
    else:
        labels = event_sides.collect_event_sides(args.folder, args.answers)
        result = {
            "labels": str(args.folder / "collected/labels.json"),
            "unanswered_events": len(labels["unanswered_event_ids"]),
            "unanswered_frames": len(labels["unanswered_frame_ids"]),
        }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
