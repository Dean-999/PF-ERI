"""Estimate side, visibility and flank from frozen features (PRD "Side and visibility estimator", stage S1)."""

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

from pferi import pair_scoring, side_estimator  # noqa: E402
from pferi.data.core import image_id, sha256_file  # noqa: E402
from pferi.data.image_attributes import _read_provider  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402


DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_FEATURES = ROOT / "outputs/m2/pair_scoring/features"
DEFAULT_LABELS = ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"
DEFAULT_TARGETS = ROOT / "outputs/m2/risk_preparation/targets/targets.json"
DEFAULT_PROVIDER = ROOT / "local_data/czechlynx/czechlynx_real.csv"
DEFAULT_OUTPUT = ROOT / "outputs/m2/side_estimator"


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _summary(report: dict, report_path: Path, predictions_path: Path) -> dict:
    lateral = report["test"]["lateral"]
    pair = report["pair_check"]
    return {
        "report": str(report_path.resolve()),
        "predictions": str(predictions_path.resolve()),
        "adoption_status": report["adoption"]["status"],
        "lateral_accuracy": {"accuracy": lateral["accuracy"], "interval_95": lateral["interval_95"],
                             "total": lateral["total"]},
        "chosen_feature_set": report["selection"]["feature_set"],
        "chosen_lambda": {"side": report["selection"]["side_lambda"],
                          "visibility": report["selection"]["visibility_lambda"],
                          "flank": report["selection"]["flank_lambda"]},
        "cv_best_lateral_accuracy": {
            feature_set: max(entry["cv_lateral_accuracy"] for entry in report["cv"]["side"]
                             if entry["feature_set"] == feature_set)
            for feature_set in side_estimator.FEATURE_SETS
        },
        "non_converged_fits": len(report["non_converged_fits"]),
        "weak_labels": {key: report["weak_labels"][key] for key in ("candidates", "kept")},
        "pair_check": {"pairs": pair["pairs"], "agreement": pair["agreement"]["value"] if pair["agreement"] else None,
                       "brier_same_flank": pair["brier_same_flank"]["value"] if pair["brier_same_flank"] else None},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="labels.json from image-attributes-collect")
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--provider", type=Path, default=DEFAULT_PROVIDER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="folder for report.json and predictions.json")
    args = parser.parse_args(argv)
    report_path = args.output / "report.json"
    predictions_path = args.output / "predictions.json"
    for path in (report_path, predictions_path):
        if path.exists():
            parser.error(f"refusing to overwrite existing output: {path}")

    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    if plan.get("schema_version") != pair_scoring.PLAN_SCHEMA:
        raise ValueError(f"plan schema mismatch: {args.plan}")
    if sha256_file(args.provider) != plan["inputs"]["metadata_csv"]["sha256"]:
        raise ValueError("provider table differs from the metadata table bound by the plan")
    labels_bytes = args.labels.read_bytes()
    targets_bytes = args.targets.read_bytes()
    image_ids = sorted(plan["images"])
    feature_sets = pair_scoring.load_image_feature_sets(plan, args.features)
    mask_texts = pair_scoring._mask_texts(plan, image_ids)
    poses = {image_id(row["path"]): row["pose"] for row in _read_provider(args.provider)}

    report, predictions = side_estimator.estimate_sides(
        plan=plan, feature_sets=feature_sets, mask_texts=mask_texts, pose_texts=poses,
        labels_doc=json.loads(labels_bytes), targets_doc=json.loads(targets_bytes),
    )
    inputs = {
        "plan": {"path": str(args.plan.resolve()), "sha256": hashlib.sha256(plan_bytes).hexdigest()},
        "labels": {"path": str(args.labels.resolve()), "sha256": hashlib.sha256(labels_bytes).hexdigest()},
        "targets": {"path": str(args.targets.resolve()), "sha256": hashlib.sha256(targets_bytes).hexdigest()},
        "provider": {"path": str(args.provider.resolve()), "sha256": sha256_file(args.provider)},
        "features": {
            "folder": str(args.features.resolve()),
            "shard_records": {path.name: sha256_file(path) for path in sorted(args.features.glob("shard_*.json"))},
        },
    }
    report["provenance"] = {
        "pipeline": side_estimator.METHOD,
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_manifest_sha256": _digest(inputs),
        "config_sha256": report["config_sha256"],
        "inputs": inputs,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(predictions, predictions_path)
    _atomic_write_json(report, report_path)
    print(json.dumps(_summary(report, report_path, predictions_path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
