"""Assess one planned image pair with the M + E + policy system (docs/prd.md, deliverable (4) and R3).

Prints the pair record as JSON: the evidence result, the identity result (accept or review under the frozen Q2 primary
gate (d)), the benchmark reference and the explicit failures, as separate records. No model is loaded; the MiewID
features, adopted S1 predictions, out-of-fold S1 predictions and the TUNE report are read from outputs/m2, and the
HOLDOUT report is used only for the policy-status note. --list-examples N prints N seeded HOLDOUT main pair ids per
pair class, without outcomes.

Exit codes: 0 ASSESSED; 2 FAILED (the record is still printed) or a usage error; 1 the run was refused (inputs that
do not match each other or the frozen TUNE rule, or an existing --output).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import pair_demo  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402
from pferi.pair_scoring import load_features, load_native_sharpness, plan_sha256  # noqa: E402


DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_FEATURES = ROOT / "outputs/m2/pair_scoring/features"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_TUNE_REPORT = ROOT / "outputs/m2/q2/TUNE.json"
DEFAULT_HOLDOUT_REPORT = ROOT / "outputs/m2/q2/HOLDOUT.json"


def _load_json(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    return json.loads(raw), raw


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-a", help="first planned image id (with --image-b)")
    parser.add_argument("--image-b", help="second planned image id (with --image-a)")
    parser.add_argument("--pair-id", help="a scored main pair id, as in the scores file")
    parser.add_argument("--list-examples", type=int, metavar="N",
                        help="print N seeded (seed 20261112) HOLDOUT main pair ids per pair class and exit")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES, help="folder of shard_*.json records")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS, help="adopted S1 predictions")
    parser.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD,
                        help="out-of-fold S1 predictions for FIT images")
    parser.add_argument("--tune-report", type=Path, default=DEFAULT_TUNE_REPORT, help="frozen TUNE report")
    parser.add_argument("--holdout-report", type=Path, default=None,
                        help="HOLDOUT report for the policy-status note; default outputs/m2/q2/HOLDOUT.json if it "
                             "exists")
    parser.add_argument("--output", type=Path, default=None, help="also write the record here; never overwrites")
    args = parser.parse_args(argv)

    if args.list_examples is not None:
        if args.pair_id or args.image_a or args.image_b or args.output:
            parser.error("--list-examples takes no pair selection and no --output")
        if args.list_examples < 1:
            parser.error("--list-examples N needs N of at least 1")
        scores, _ = _load_json(args.scores)
        print(json.dumps(pair_demo.example_pairs(scores, args.list_examples), indent=2, sort_keys=True))
        return 0
    if args.pair_id is not None and (args.image_a or args.image_b):
        parser.error("give either --pair-id or --image-a with --image-b")
    if args.pair_id is None and (args.image_a is None or args.image_b is None):
        parser.error("give --pair-id, or both --image-a and --image-b")
    if args.output is not None and args.output.exists():
        print(f"refusing to overwrite existing record: {args.output}", file=sys.stderr)
        return 1
    if args.holdout_report is not None and not args.holdout_report.exists():
        parser.error(f"HOLDOUT report not found: {args.holdout_report}")
    holdout_path = args.holdout_report or (DEFAULT_HOLDOUT_REPORT if DEFAULT_HOLDOUT_REPORT.exists() else None)

    plan, plan_bytes = _load_json(args.plan)
    scores, scores_bytes = _load_json(args.scores)
    if args.pair_id is not None:
        matches = [pair for pair in scores["pairs"] if pair["pair_id"] == args.pair_id]
        if not matches:
            parser.error(f"pair id {args.pair_id!r} is not a scored main pair")
        image_a, image_b = matches[0]["image_a"], matches[0]["image_b"]
    else:
        image_a, image_b = args.image_a, args.image_b

    try:
        predictions, predictions_bytes = _load_json(args.predictions)
        out_of_fold, out_of_fold_bytes = _load_json(args.out_of_fold)
        tune_report, _ = _load_json(args.tune_report)
        holdout = _load_json(holdout_path)[0] if holdout_path is not None else None
        features, _, _ = load_features(plan, args.features)
        sharpness, _ = load_native_sharpness(args.features, plan_sha256(plan))
        context = pair_demo.build_context(
            plan=plan, scores_doc=scores, predictions_doc=predictions, out_of_fold_doc=out_of_fold,
            sharpness=sharpness, features=features, tune_report=tune_report, holdout_report=holdout,
            input_digests={"plan": _digest(plan_bytes), "scores": _digest(scores_bytes),
                           "predictions": _digest(predictions_bytes), "out_of_fold": _digest(out_of_fold_bytes)},
        )
        record = pair_demo.assess_pair(context, image_a, image_b)
    except ValueError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1

    print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False))
    if args.output is not None:
        _atomic_write_json(record, args.output)
    return 0 if record["status"] == pair_demo.ASSESSED else 2


if __name__ == "__main__":
    raise SystemExit(main())
