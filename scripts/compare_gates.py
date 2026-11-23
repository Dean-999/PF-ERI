"""Compute the frozen Q2 gate comparison for one role (docs/prd.md, "Q2 protocol").

TUNE is the development role. HOLDOUT is the confirmatory role: it requires --confirm-one-time-holdout and is refused
before any input is read. The learned fits of scripts/fit_q2_learned.py (default outputs/m2/q2/learned.json) add
methods (e) and (f) and the P4 curve; --without-learned gives the stage-A comparison alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import q2_gate  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402
from pferi.pair_scoring import load_native_sharpness, plan_sha256  # noqa: E402


HOLDOUT = "HOLDOUT"
DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_FEATURES = ROOT / "outputs/m2/pair_scoring/features"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_LEARNED = ROOT / "outputs/m2/q2/learned.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/q2"


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _load_json(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    return json.loads(raw), raw


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=q2_gate.ROLES)
    parser.add_argument("--confirm-one-time-holdout", action="store_true",
                        help="required for --role HOLDOUT: the one confirmatory analysis of Q2")
    parser.add_argument("--output", type=Path, default=None, help="default: outputs/m2/q2/<role>.json")
    parser.add_argument("--replicates", type=int, default=q2_gate.DEFAULT_REPLICATES)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS, help="adopted S1 predictions")
    parser.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD,
                        help="out-of-fold S1 predictions for FIT images")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES, help="folder of shard_*.json records")
    parser.add_argument("--learned", type=Path, default=DEFAULT_LEARNED,
                        help="learned fits from scripts/fit_q2_learned.py: adds methods (e) and (f) and P4")
    parser.add_argument("--without-learned", action="store_true",
                        help="stage-A comparison only, without methods (e) and (f) and P4")
    args = parser.parse_args(argv)

    if args.role == HOLDOUT and args.without_learned:
        parser.error("--role HOLDOUT cannot use --without-learned because the advance rule requires comparator f")
    if args.role == HOLDOUT and not args.confirm_one_time_holdout:
        parser.error("--role HOLDOUT is the one-time confirmatory analysis; pass --confirm-one-time-holdout to run it")
    if not args.without_learned and not args.learned.exists():
        parser.error(f"learned fits not found: {args.learned}; run scripts/fit_q2_learned.py or pass "
                     "--without-learned")
    output = args.output or DEFAULT_OUTPUT_DIR / f"{args.role}.json"
    if output.exists():
        parser.error(f"refusing to overwrite existing report: {output}")

    plan, plan_bytes = _load_json(args.plan)
    scores, scores_bytes = _load_json(args.scores)
    predictions, predictions_bytes = _load_json(args.predictions)
    out_of_fold, out_of_fold_bytes = _load_json(args.out_of_fold)
    learned, learned_bytes = (None, None) if args.without_learned else _load_json(args.learned)
    sharpness, shard_hashes = load_native_sharpness(args.features, plan_sha256(plan))

    report = q2_gate.compare_gates(
        plan=plan, scores_doc=scores, predictions_doc=predictions, out_of_fold_doc=out_of_fold,
        sharpness=sharpness, role=args.role, seed=q2_gate.DEFAULT_SEED, replicates=args.replicates,
        learned_doc=learned,
    )
    inputs = {
        "plan": {"path": str(args.plan.resolve()), "sha256": hashlib.sha256(plan_bytes).hexdigest()},
        "scores": {"path": str(args.scores.resolve()), "sha256": hashlib.sha256(scores_bytes).hexdigest()},
        "predictions": {"path": str(args.predictions.resolve()),
                        "sha256": hashlib.sha256(predictions_bytes).hexdigest()},
        "out_of_fold": {"path": str(args.out_of_fold.resolve()),
                        "sha256": hashlib.sha256(out_of_fold_bytes).hexdigest()},
        "shard_records": {"folder": str(args.features.resolve()), "sha256": shard_hashes},
    }
    if learned is not None:
        inputs["learned"] = {"path": str(args.learned.resolve()), "sha256": hashlib.sha256(learned_bytes).hexdigest()}
    report["provenance"] = {
        "pipeline": q2_gate.METHOD_VERSION,
        "schema_version": q2_gate.REPORT_SCHEMA,
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_manifest_sha256": _digest(inputs),
        "config_sha256": report["config_sha256"],
        "seed": report["seed"],
        "replicates": report["replicates"],
        "inputs": inputs,
    }
    _atomic_write_json(report, output)

    summary = {
        "report": str(output.resolve()),
        "role": report["role"],
        "evaluated_pairs": report["population"]["evaluated"]["pairs"],
        "methods": {
            name: {
                "status": block["status"],
                "rule": block["rule"]["status"],
                "coverage": block["evaluation"]["coverage"],
                "false_merge_rate": block["evaluation"]["false_merge_rate"],
                "false_split_rate": block["evaluation"]["false_split_rate"],
            }
            for name, block in report["methods"].items()
        },
        "advance_status": report["advance"]["status"],
        "conclusion_reversal_frequency": report["bootstrap"]["conclusion"]["conclusion_reversal_frequency"],
        "replicates": report["replicates"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
