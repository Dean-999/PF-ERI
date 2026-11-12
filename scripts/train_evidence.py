"""Check, train, replay, or diagnose saved evidence-training artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if not (SOURCE_ROOT / "pferi/evidence_training.py").is_file():
    raise RuntimeError("train_evidence.py requires its sibling src/pferi source")
sys.path.insert(0, str(SOURCE_ROOT))

from pferi.data.review_answers import load_evidence_development
from pferi.evidence import EVIDENCE_COMPONENTS, EVIDENCE_STATES, make_evidence_targets
from pferi.evidence_training import (
    ROOT, regenerate_evidence_report, prepare_partial_evidence, check_partial_evidence,
    probe_partial_evidence, train_partial_evidence, record_partial_timeout, diagnose_evidence_training,
)

if ROOT.resolve() != SOURCE_ROOT.parent.resolve():
    raise RuntimeError("train_evidence.py imported a different source checkout")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="read existing bound sources without a model")
    check.add_argument("--config", type=Path, default=ROOT / "configs/resources.yaml")
    check.add_argument("--review-folder", type=Path, action="append", default=[])
    check.add_argument("--component-folder", type=Path)
    report = commands.add_parser("report", help="print metrics from the exact saved run")
    report.add_argument("--run", type=Path, required=True)
    diagnose = commands.add_parser("diagnose", help="describe a completed partial fit from its saved JSON artifacts")
    diagnose.add_argument("--run", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="freeze one metadata-only partial development plan")
    prepare.add_argument("--config", type=Path, default=ROOT / "configs/resources.yaml")
    prepare.add_argument("--audit", type=Path, required=True)
    prepare.add_argument("--development-check", type=Path, required=True)
    prepare.add_argument("--capacity", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    readiness = commands.add_parser("readiness", help="check plan and resource/runtime conditions without weights")
    readiness.add_argument("--plan", type=Path, required=True)
    probe = commands.add_parser("probe", help="resource-gated user-local interface probe")
    probe.add_argument("--plan", type=Path, required=True)
    train = commands.add_parser("train", help="resource/runtime-gated user-local partial source fit")
    train.add_argument("--plan", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    for subparser in (prepare, probe, train):
        subparser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command in ("prepare", "probe", "train") and not args.worker:
        if args.command in ("probe", "train"):
            if args.command == "probe" and ((args.plan / "runtime.json").exists() or (args.plan / "runtime_failure.json").exists()):
                raise FileExistsError("runtime probe already has an outcome")
            if args.command == "train" and args.output.exists():
                raise FileExistsError(args.output)
            current = check_partial_evidence(args.plan)
            if args.command == "probe":
                blocked = (current["resource_basis"]["status"] != "VERIFIED"
                           and not current.get("internal_execution_authorized", False))
            else:
                blocked = current["status"] == "HOLD"
            if blocked:
                print(json.dumps(current, indent=2, sort_keys=True, allow_nan=False))
                return 2
        caps = {"prepare": 60, "probe": 120, "train": 600}
        forwarded = list(argv if argv is not None else sys.argv[1:])
        command = [sys.executable, str(Path(__file__).resolve()), *forwarded, "--worker"]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=caps[args.command])
        except subprocess.TimeoutExpired:
            if args.command == "prepare":
                raise TimeoutError("partial metadata preparation exceeded 60 seconds")
            result = record_partial_timeout(args.command, args.plan, getattr(args, "output", None), caps[args.command])
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 124
        if completed.returncode:
            if args.command == "train" and (args.output / "run.json").exists():
                result = regenerate_evidence_report(args.output)
                if result["status"] == "INCOMPLETE":
                    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
                    return 124
            raise RuntimeError(f"partial {args.command} failed ({completed.returncode}): {completed.stderr}")
        print(completed.stdout, end="")
        return 0
    if args.command == "prepare":
        result = prepare_partial_evidence(args.config, args.audit, args.development_check, args.capacity, args.output)
    elif args.command == "readiness":
        result = check_partial_evidence(args.plan)
    elif args.command == "probe":
        result = probe_partial_evidence(args.plan)
    elif args.command == "train":
        result = train_partial_evidence(args.plan, args.output)
    elif args.command == "diagnose":
        result = diagnose_evidence_training(args.run)
    elif args.command == "check":
        if not args.review_folder and args.component_folder is None:
            parser.error("check requires existing review or component folders")
        data = load_evidence_development(args.config, args.review_folder, args.component_folder)
        targets = make_evidence_targets([sample["targets"] for sample in data["samples"]])
        result = {
            "status": "SOURCE_LOADED_NOT_SCIENTIFICALLY_QUALIFIED" if data["training_run_admitted"] else "HOLD",
            "training_run_admitted": data["training_run_admitted"], "protocol": data["protocol"],
            "sample_count": len(data["samples"]),
            "component_state_counts": {field: {state: int(((targets["values"][:, index] == value)
                                                          & targets["mask"][:, index]).sum())
                                               for value, state in enumerate(EVIDENCE_STATES)}
                                       for index, field in enumerate(EVIDENCE_COMPONENTS)},
            "interpretation": "Source counts only; no automatic role allocation, training or independent validation.",
        }
    else:
        result = regenerate_evidence_report(args.run)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
