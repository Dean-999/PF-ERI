"""Prepare anonymous review materials and inspect saved independent answers."""

import argparse
import json
from pathlib import Path

from pferi.data.review_answers import (
    collect_reference_recovery_answers, collect_review_answers,
    inspect_review_preparation, summarize_review_answers,
)
from pferi.data.review_materials import (
    inspect_reference_recovery, prepare_qualification, prepare_reference_recovery,
    register_qualification_exposure, prepare_producer_input, build_producer_bundle,
    PRODUCER_PROTOCOL, PRODUCER_REFERENCE_PROTOCOL,
)
from pferi.data.detail_trial import (
    prepare_detail_trial, inspect_detail_trial, register_detail_trial_exposure,
)
from pferi.data.image_attributes import collect_image_attributes, prepare_image_attributes


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, argument in (("witness-nominate", "--plan"), ("witness-regions", "--nomination"),
                           ("witness-review", "--collection")):
        witness = commands.add_parser(name, help="prepare the elected bounded anatomical-witness condition")
        witness.add_argument(argument, dest="input_folder", type=Path, required=True)
        witness.add_argument("--config", type=Path, default=root / "configs/resources.yaml")
        witness.add_argument("--output", type=Path, required=True)
        witness.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    for name, help_text in (("witness-collect", "seal both original region-proposal exports"),
                            ("witness-review-collect", "seal independent reviews and prepare the final joint summary")):
        witness_collect = commands.add_parser(name, help=help_text)
        witness_collect.add_argument("--preparation", type=Path, required=True)
        witness_collect.add_argument("--answers", type=Path, nargs=2, required=True)
        witness_collect.add_argument("--output", type=Path, required=True)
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
    recovery_prepare = commands.add_parser(
        "recovery-prepare", help="prepare two exposed-development recovery packets from a closed collection",
    )
    recovery_prepare.add_argument("source_folder", type=Path)
    recovery_prepare.add_argument("--output", type=Path, default=root / "local_data/learning/reference_recovery")
    recovery_inspect = commands.add_parser("recovery-inspect", help="verify a prepared reference recovery")
    recovery_inspect.add_argument("folder", type=Path)
    recovery_collect = commands.add_parser("recovery-collect", help="bind both original recovery exports")
    recovery_collect.add_argument("folder", type=Path)
    recovery_collect.add_argument("--answers", type=Path, nargs="+", required=True)
    recovery_collect.add_argument("--output", type=Path, help="fresh directory inside folder/private")
    producer = commands.add_parser("producer-input", help="prepare anonymous producer input and register development exposure")
    producer.add_argument("--config", type=Path, default=root / "configs/resources.yaml")
    producer.add_argument("--protocol", choices=(PRODUCER_PROTOCOL, PRODUCER_REFERENCE_PROTOCOL), default=PRODUCER_PROTOCOL)
    producer.add_argument("--output", type=Path)
    package = commands.add_parser("producer-package", help="export software and optionally registered anonymous inputs")
    package.add_argument("--input", type=Path)
    package.add_argument("--output", type=Path, required=True)
    component_prepare = commands.add_parser("component-prepare", help="prepare blind component review from an admitted saved producer run")
    component_prepare.add_argument("preparation_folder", type=Path)
    component_prepare.add_argument("run_folder", type=Path)
    component_prepare.add_argument("--output", type=Path, required=True)
    component_reopen = commands.add_parser("component-reopen", help="reopen original answers without timers")
    component_reopen.add_argument("folder", type=Path)
    component_reopen.add_argument("--answers", type=Path, nargs=2, required=True)
    for command in ("component-collect", "component-seal"):
        component = commands.add_parser(command)
        component.add_argument("folder", type=Path)
        component.add_argument("--phase", choices=("primary", "audit"), required=True)
        if command == "component-collect":
            component.add_argument("--answers", type=Path, nargs=2, required=True)
        else:
            component.add_argument("--resolution", type=Path, required=True)
    for command in ("component-audit-prepare", "component-summarize", "component-logic"):
        component = commands.add_parser(command)
        component.add_argument("folder", type=Path)
    image_prepare = commands.add_parser("image-attributes-prepare", help="prepare blinded image-attribute labelling sessions; refuses to overwrite")
    image_prepare.add_argument("--output", type=Path, default=root / "local_data/learning/image_attributes")
    image_collect = commands.add_parser("image-attributes-collect", help="validate exported image-attribute answers into a fresh labels record")
    image_collect.add_argument("folder", type=Path)
    image_collect.add_argument("--answers", type=Path, nargs="+", required=True)
    image_collect.add_argument("--output", type=Path, help="fresh directory inside folder/private")
    args = parser.parse_args(argv)
    if args.command == "witness-review-collect":
        from pferi.data.review_answers import collect_witness_review_answers
        receipt = collect_witness_review_answers(args.preparation, args.answers, args.output)
        result = {"folder": str(args.output), "joint_resolution_status": receipt["joint_resolution_status"],
                  "qualified_targets_created": receipt["qualified_targets_created"]}
    elif args.command == "witness-collect":
        from pferi.data.review_answers import collect_witness_region_answers
        receipt = collect_witness_region_answers(args.preparation, args.answers, args.output)
        result = {"folder": str(args.output), "records": len(receipt["records"]),
                  "budget_disposition": receipt["budget_disposition"], "training_targets_created": False}
    elif args.command in {"witness-nominate", "witness-regions", "witness-review"}:
        from pferi.data.review_materials import run_reference_witness_step, reference_witness_worker
        stage = {"witness-nominate": "nomination", "witness-regions": "regions", "witness-review": "review"}[args.command]
        operation = reference_witness_worker if args.worker else run_reference_witness_step
        receipt = operation(stage, args.config, args.input_folder, args.output)
        result = {"folder": str(args.output), "status": receipt["status"], "model_calls": 0}
    elif args.command == "component-prepare":
        from pferi.data.review_materials import prepare_component_review
        receipt = prepare_component_review(args.preparation_folder, args.run_folder, args.output)
        result = {"folder": str(args.output), "status": receipt["status"]}
    elif args.command == "component-reopen":
        from pferi.data.review_materials import reopen_component_review
        result = reopen_component_review(args.folder, args.answers)
    elif args.command == "component-collect":
        from pferi.data.review_answers import collect_component_answers
        receipt = collect_component_answers(args.folder, args.phase, args.answers)
        result = {"folder": str(args.folder), "phase": args.phase, "status": receipt["status"]}
    elif args.command == "component-seal":
        from pferi.data.review_answers import seal_component_references
        receipt = seal_component_references(args.folder, args.phase, args.resolution)
        result = {"folder": str(args.folder), "phase": args.phase, "status": receipt["status"]}
    elif args.command == "component-audit-prepare":
        from pferi.data.review_materials import prepare_component_audit
        receipt = prepare_component_audit(args.folder)
        result = {"folder": str(args.folder), "status": receipt["status"]}
    elif args.command == "component-summarize":
        from pferi.data.review_answers import summarize_component_review
        result = summarize_component_review(args.folder)
    elif args.command == "component-logic":
        from pferi.data.review_answers import review_component_logic
        result = review_component_logic(args.folder)
    elif args.command == "producer-input":
        output = args.output or root / "local_data/learning" / args.protocol
        result = prepare_producer_input(args.config, output, protocol=args.protocol)
        register_qualification_exposure(output)
        result = {"folder": str(output), "status": result["status"], "exposure_registered": True}
    elif args.command == "producer-package":
        result = build_producer_bundle(args.output, preparation_folder=args.input)
    elif args.command == "detail-prepare":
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
    elif args.command == "image-attributes-prepare":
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
    elif args.command == "recovery-prepare":
        prepare_reference_recovery(args.source_folder, args.output)
        result = {
            "status": "PREPARED", "folder": str(args.output), "selected_case_count": 2,
            "formal_evaluation": False,
        }
    elif args.command == "recovery-inspect":
        result = inspect_reference_recovery(args.folder)
    elif args.command == "recovery-collect":
        output = args.output or args.folder / "private/collected"
        receipt = collect_reference_recovery_answers(args.folder, args.answers, output)
        result = {
            "folder": str(output), "joint_review": receipt["joint_review"],
            "scientific_disposition": receipt["scientific_disposition"],
        }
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
