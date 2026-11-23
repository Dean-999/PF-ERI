"""Fit the Q2 learned pair gates (e), (f) and the P4 identity subsets (docs/prd.md, "Q2 protocol").

Owner-local and slow: every (f) fit runs its restarts. Score-row roles are checked against plan identity_roles;
HOLDOUT pair_class and identities are not passed into the fits. The output holds only posteriors of P(same identity)
for TUNE and HOLDOUT pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import pair_scoring, q1_decomposition, q2_gate, q2_learned, side_estimator  # noqa: E402
from pferi.data.core import image_id, sha256_file  # noqa: E402
from pferi.data.image_attributes import _read_provider  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402


DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_FEATURES = ROOT / "outputs/m2/pair_scoring/features"
DEFAULT_LABELS = ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"
DEFAULT_PROVIDER = ROOT / "local_data/czechlynx/czechlynx_real.csv"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_OUTPUT = ROOT / "outputs/m2/q2/learned.json"
DEFAULT_BALANCED_OUTPUT = ROOT / "outputs/m2/q2/learned_balanced.json"


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _progress() -> Callable[[str], None]:
    """Prints each fit's message to stderr with the seconds elapsed since the previous message."""
    last = [time.perf_counter()]

    def emit(message: str) -> None:
        now = time.perf_counter()
        print(f"{now - last[0]:9.1f} s  {message}", file=sys.stderr, flush=True)
        last[0] = now

    return emit


def _summary(document: dict, output: Path) -> dict:
    return {
        "output": str(output.resolve()),
        "chosen_lambda": document["chosen_lambda"],
        "fit_identities": document["fit_identities"],
        "fits": len(document["fits"]),
        "risk_optimization": {fit["label"]: fit["optimization"]["status"] for fit in document["fits"]
                              if fit["model"] == "f"},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="labels.json (FIT and TUNE labels)")
    parser.add_argument("--provider", type=Path, default=DEFAULT_PROVIDER)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS, help="adopted S1 predictions")
    parser.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD,
                        help="out-of-fold S1 predictions for FIT images")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--class-balanced", action="store_true",
                        help="give same-identity and different-identity FIT pairs equal total loss weight")
    parser.add_argument("--restarts", type=int, default=q2_learned.DEFAULT_RESTARTS,
                        help="L-BFGS restarts per (f) fit; the protocol uses 10")
    args = parser.parse_args(argv)
    args.output = args.output or (DEFAULT_BALANCED_OUTPUT if args.class_balanced else DEFAULT_OUTPUT)
    if args.output.exists():
        parser.error(f"refusing to overwrite existing output: {args.output}")

    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    if plan.get("schema_version") != pair_scoring.PLAN_SCHEMA:
        raise ValueError(f"plan schema mismatch: {args.plan}")
    if sha256_file(args.provider) != plan["inputs"]["metadata_csv"]["sha256"]:
        raise ValueError("provider table differs from the metadata table bound by the plan")
    scores_bytes = args.scores.read_bytes()
    scores = json.loads(scores_bytes)
    if scores.get("schema_version") != pair_scoring.SCORES_SCHEMA:
        raise ValueError(f"scores schema mismatch: {args.scores}")
    if scores.get("plan_sha256") != pair_scoring.plan_sha256(plan):
        raise ValueError("scores were not produced from this plan")
    records = [pair for pair in scores["pairs"] if pair["role"] in (q2_gate.FIT_ROLE, *q2_gate.ROLES)]
    q2_gate.validate_score_roles(records, plan.get("identity_roles", {}))
    predictions_bytes = args.predictions.read_bytes()
    predictions = json.loads(predictions_bytes)
    out_of_fold_bytes = args.out_of_fold.read_bytes()
    out_of_fold = json.loads(out_of_fold_bytes)
    labels_bytes = args.labels.read_bytes()

    image_ids = sorted(plan["images"])
    feature_sets = pair_scoring.load_image_feature_sets(plan, args.features)
    mask_texts = pair_scoring._mask_texts(plan, image_ids)
    poses = {image_id(row["path"]): row["pose"] for row in _read_provider(args.provider)}
    adopted = side_estimator.adopted_heads(
        plan=plan, feature_sets=feature_sets, mask_texts=mask_texts, pose_texts=poses,
        labels_doc=json.loads(labels_bytes), predictions_doc=predictions,
    )
    matrix = side_estimator.feature_matrix(adopted["feature_set"], image_ids, adopted["sources"])
    features = dict(zip(image_ids, matrix))

    document = q2_learned.fit_learned(
        fit_pairs=q2_learned.pair_rows([pair for pair in records if pair["role"] == "FIT"], labelled=True),
        tune_pairs=q2_learned.pair_rows([pair for pair in records if pair["role"] == "TUNE"], labelled=True),
        holdout_pairs=q2_learned.pair_rows([pair for pair in records if pair["role"] == "HOLDOUT"], labelled=False),
        fit_probability=q2_gate._out_of_fold_map(out_of_fold, predictions),
        adopted_probability=q1_decomposition._prediction_map(predictions),
        features=features, side_fit=adopted["side"], flank_fit=adopted["flank"], restarts=args.restarts,
        class_balanced=args.class_balanced, progress=_progress(),
    )
    document.update({
        "plan_sha256": pair_scoring.plan_sha256(plan),
        "scores_sha256": _digest(scores),
        "predictions_sha256": _digest(predictions),
        "out_of_fold_sha256": _digest(out_of_fold),
    })
    inputs = {
        "plan": {"path": str(args.plan.resolve()), "sha256": hashlib.sha256(plan_bytes).hexdigest()},
        "scores": {"path": str(args.scores.resolve()), "sha256": hashlib.sha256(scores_bytes).hexdigest()},
        "predictions": {"path": str(args.predictions.resolve()),
                        "sha256": hashlib.sha256(predictions_bytes).hexdigest()},
        "out_of_fold": {"path": str(args.out_of_fold.resolve()),
                        "sha256": hashlib.sha256(out_of_fold_bytes).hexdigest()},
        "labels": {"path": str(args.labels.resolve()), "sha256": hashlib.sha256(labels_bytes).hexdigest()},
        "provider": {"path": str(args.provider.resolve()), "sha256": sha256_file(args.provider)},
        "features": {
            "folder": str(args.features.resolve()),
            "shard_records": {path.name: sha256_file(path) for path in sorted(args.features.glob("shard_*.json"))},
        },
    }
    document["provenance"] = {
        "pipeline": q2_learned.LEARNED_METHOD,
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_manifest_sha256": _digest(inputs),
        "config_sha256": document["config_sha256"],
        "inputs": inputs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(document, args.output)
    print(json.dumps(_summary(document, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
