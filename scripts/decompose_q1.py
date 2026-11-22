"""Compute the frozen Q1 failure decomposition for one role (docs/prd.md, "Q1 protocol").

HOLDOUT is the confirmatory role. It requires --confirm-one-time-holdout and is refused before any input is read.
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

from pferi import q1_decomposition  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402
from pferi.pair_scoring import plan_sha256  # noqa: E402


HOLDOUT = "HOLDOUT"
DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_COUNTERFACTUAL = ROOT / "outputs/m2/pair_scoring/counterfactual_scores.json"
DEFAULT_HOLDOUT_DIAGNOSTIC = ROOT / "outputs/m2/pair_scoring/holdout_diagnostic_scores.json"
DEFAULT_FEATURES = ROOT / "outputs/m2/pair_scoring/features"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_LABELS = ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"
DEFAULT_TARGETS = ROOT / "outputs/m2/risk_preparation/targets/targets.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/q1"


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _load_json(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    return json.loads(raw), raw


def _sharpness(features: Path, digest: str) -> tuple[dict[str, float | None], dict[str, str]]:
    """Native Laplacian sharpness per planned image from the original shard records, and their hashes."""
    records = sorted(features.glob("shard_*.json"))
    if not records:
        raise ValueError(f"no shard records in {features}")
    sharpness: dict[str, float | None] = {}
    hashes: dict[str, str] = {}
    for path in records:
        record, raw = _load_json(path)
        if record.get("plan_sha256") != digest:
            raise ValueError(f"shard record {path.name} was not produced from this plan")
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        for image, binding in record["bindings"].items():
            if image in sharpness:
                raise ValueError(f"image {image} appears in more than one shard record")
            sharpness[image] = binding["quality"]["value"]
    return sharpness, hashes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=q1_decomposition.ROLES)
    parser.add_argument("--confirm-one-time-holdout", action="store_true",
                        help="required for --role HOLDOUT: the one confirmatory analysis of Q1")
    parser.add_argument("--output", type=Path, default=None, help="default: outputs/m2/q1/<role>.json")
    parser.add_argument("--replicates", type=int, default=q1_decomposition.DEFAULT_REPLICATES)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--counterfactual-scores", type=Path, default=DEFAULT_COUNTERFACTUAL)
    parser.add_argument("--holdout-diagnostic", type=Path, default=DEFAULT_HOLDOUT_DIAGNOSTIC,
                        help="HOLDOUT same-trap diagnostic scores; read only for --role HOLDOUT")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES, help="folder of shard_*.json records")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    args = parser.parse_args(argv)

    if args.role == HOLDOUT and not args.confirm_one_time_holdout:
        parser.error("--role HOLDOUT is the one-time confirmatory analysis; pass --confirm-one-time-holdout to run it")
    output = args.output or DEFAULT_OUTPUT_DIR / f"{args.role}.json"
    if output.exists():
        parser.error(f"refusing to overwrite existing report: {output}")

    plan, plan_bytes = _load_json(args.plan)
    scores, scores_bytes = _load_json(args.scores)
    counterfactual, counterfactual_bytes = _load_json(args.counterfactual_scores)
    predictions, predictions_bytes = _load_json(args.predictions)
    labels, labels_bytes = _load_json(args.labels)
    targets, targets_bytes = _load_json(args.targets)
    sharpness, shard_hashes = _sharpness(args.features, plan_sha256(plan))
    holdout_diagnostic, holdout_bytes = None, None
    if args.role == HOLDOUT:
        holdout_diagnostic, holdout_bytes = _load_json(args.holdout_diagnostic)

    report = q1_decomposition.decompose_q1(
        plan=plan, scores_doc=scores, counterfactual_doc=counterfactual,
        holdout_diagnostic_doc=holdout_diagnostic, predictions_doc=predictions,
        labels_doc=labels, targets_doc=targets, sharpness=sharpness, role=args.role,
        seed=q1_decomposition.DEFAULT_SEED, replicates=args.replicates,
    )
    inputs = {
        "plan": {"path": str(args.plan.resolve()), "sha256": hashlib.sha256(plan_bytes).hexdigest()},
        "scores": {"path": str(args.scores.resolve()), "sha256": hashlib.sha256(scores_bytes).hexdigest()},
        "counterfactual_scores": {"path": str(args.counterfactual_scores.resolve()),
                                  "sha256": hashlib.sha256(counterfactual_bytes).hexdigest()},
        "predictions": {"path": str(args.predictions.resolve()),
                        "sha256": hashlib.sha256(predictions_bytes).hexdigest()},
        "labels": {"path": str(args.labels.resolve()), "sha256": hashlib.sha256(labels_bytes).hexdigest()},
        "targets": {"path": str(args.targets.resolve()), "sha256": hashlib.sha256(targets_bytes).hexdigest()},
        "shard_records": {"folder": str(args.features.resolve()), "sha256": shard_hashes},
    }
    if holdout_bytes is not None:
        inputs["holdout_diagnostic"] = {"path": str(args.holdout_diagnostic.resolve()),
                                        "sha256": hashlib.sha256(holdout_bytes).hexdigest()}
    report["provenance"] = {
        "pipeline": q1_decomposition.METHOD_VERSION,
        "schema_version": q1_decomposition.REPORT_SCHEMA,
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
        "main_pairs": report["population"]["main_pairs"],
        "error_types": {
            name: {
                "errors": block["errors"],
                "pairs": block["pairs"],
                "attributable_fraction_crude_most_probable": block["estimates"]["attributable_fraction"]["crude"]["most_probable"],
                "attributable_fraction_standardized_most_probable": block["estimates"]["attributable_fraction"]["source_standardized"]["most_probable"],
                "decomposition_fractions": block["estimates"]["decomposition_fractions"],
                "misclassification_status": block["misclassification_correction"]["status"],
            }
            for name, block in report["error_types"].items()
        },
        "p2_pairs_at_or_above_threshold": report["p2_sharpness"]["pairs_at_or_above_threshold"],
        "shared_background_status": report["background"]["shared_background"]["status"],
        "replicates": report["replicates"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
