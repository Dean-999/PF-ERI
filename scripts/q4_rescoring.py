"""Train and evaluate the frozen-feature Q4 flank-aware rescoring heads."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import pair_scoring, q1_decomposition, q2_gate, q4_rescoring as q4  # noqa: E402
from pferi.data.core import sha256_file  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402


DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_FEATURES = ROOT / "outputs/m2/pair_scoring/features"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/q4"
METHOD = "pferi.q4_rescoring_cli.1"
TRAINING_SCHEMA = "pferi.q4_rescoring_training.1"
REPORT_SCHEMA = "pferi.q4_rescoring_report.1"
TRAINING_CONFIG = {
    "input_dimension": q4.FEATURE_DIM,
    "output_dimension": q4.OUTPUT_DIM,
    "fit_filter": {"side_probability_strictly_above": 0.8, "flank_yes_probability_above": 0.5},
    "batch_sampling": {"groups_per_batch": q4.GROUPS_PER_BATCH, "images_per_group": q4.IMAGES_PER_GROUP,
                        "unit": "identity-side groups with at least two images",
                        "includes_opposite_side_images": True},
    "loss": "batch-hard triplet",
    "margin": q4.MARGIN,
    "optimizer": "Adam",
    "learning_rate": q4.LEARNING_RATE,
    "weight_decay": q4.WEIGHT_DECAY,
    "epochs": q4.EPOCHS,
    "seed": q4.SEED,
    "selection": "highest TUNE same-flank recognition AUC",
}


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
                          .encode("utf-8")).hexdigest()


def _read_json(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return document, raw


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _implementation_hashes() -> dict[str, str]:
    return {
        "scripts/q4_rescoring.py": sha256_file(Path(__file__).resolve()),
        "src/pferi/q4_rescoring.py": sha256_file(Path(q4.__file__).resolve()),
    }


@contextmanager
def _locked_output_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _load_features(folder: Path, plan: dict, scores: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Load MiewID rows from standalone NPZs, checking score shard hashes when available."""
    paths = sorted(folder.glob("features_*.npz"), key=lambda path: path.name)
    if not paths:
        raise ValueError(f"no standalone features_*.npz files in {folder}")
    shard_records = scores.get("shards")
    by_index = {}
    if shard_records is not None:
        if not isinstance(shard_records, list):
            raise ValueError("scores shard provenance must be a list")
        for record in shard_records:
            if not isinstance(record, dict) or not isinstance(record.get("shard_index"), int):
                raise ValueError("scores shard provenance has an invalid record")
            if record["shard_index"] in by_index:
                raise ValueError("scores shard provenance contains duplicate indices")
            by_index[record["shard_index"]] = record

    features: dict[str, np.ndarray] = {}
    shard_hashes: dict[str, str] = {}
    seen_indices = set()
    planned_images = set(plan["images"])
    for path in paths:
        try:
            index = int(path.stem.removeprefix("features_"))
        except ValueError as error:
            raise ValueError(f"feature file has an invalid shard index: {path.name}") from error
        if path.name != f"features_{index}.npz" or index in seen_indices:
            raise ValueError(f"feature files have a non-canonical or duplicate shard index: {path.name}")
        seen_indices.add(index)
        raw = path.read_bytes()
        digest = _sha256(raw)
        record = by_index.get(index)
        if record is not None and digest != record.get("features_sha256"):
            raise ValueError(f"feature shard {path.name} differs from the scores provenance")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if not {"image_ids", "miewid"}.issubset(archive.files):
                raise ValueError(f"feature shard {path.name} lacks image_ids or miewid")
            ids_array = np.asarray(archive["image_ids"])
            vectors = np.asarray(archive["miewid"])
        if ids_array.ndim != 1 or not len(ids_array) or vectors.shape != (len(ids_array), q4.FEATURE_DIM):
            raise ValueError(f"feature shard {path.name} has invalid image_ids or MiewID dimensions")
        if vectors.dtype != np.dtype("float32") or not np.isfinite(vectors).all():
            raise ValueError(f"feature shard {path.name} must contain finite float32 MiewID vectors")
        ids = [str(value) for value in ids_array]
        if len(set(ids)) != len(ids):
            raise ValueError(f"feature shard {path.name} contains duplicate image IDs")
        for row, image in enumerate(ids):
            if image in features:
                raise ValueError(f"image {image!r} appears in more than one feature shard")
            features[image] = vectors[row]
        shard_hashes[path.name] = digest

    extra = sorted(features.keys() - planned_images)
    if extra:
        raise ValueError(f"feature files contain image IDs outside the plan: {extra[:10]}")
    return features, {"folder": str(folder.resolve()), "shards": shard_hashes}


def _prediction_records(document: dict) -> dict[str, dict]:
    records = {}
    for record in document["predictions"]:
        image = record["image_id"]
        if image in records:
            raise ValueError(f"duplicate prediction record for {image!r}")
        records[image] = {
            "side_probabilities": record["side_probabilities"],
            "flank_yes_probability": record["flank_yes_probability"],
        }
    return records


def _load_inputs(args: argparse.Namespace, *, allow_holdout: bool) -> dict:
    plan, plan_bytes = _read_json(args.plan)
    if plan.get("schema_version") != pair_scoring.PLAN_SCHEMA:
        raise ValueError(f"plan schema mismatch: {args.plan}")
    scores, scores_bytes = _read_json(args.scores)
    q2_gate._check_provenance(plan, scores)
    pairs = scores.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("scores document does not contain the main pairs list")
    if allow_holdout:
        q2_gate.validate_score_roles(pairs, plan["identity_roles"])
    else:
        q2_gate.validate_score_roles([pair for pair in pairs if pair["role"] == "TUNE"],
                                     plan["identity_roles"])

    predictions, predictions_bytes = _read_json(args.predictions)
    q1_decomposition._prediction_map(predictions)
    adopted = _prediction_records(predictions)
    fit_predictions, fit_predictions_bytes = _read_json(args.out_of_fold)
    q2_gate._out_of_fold_map(fit_predictions, predictions)
    fit = _prediction_records(fit_predictions)
    features, feature_inputs = _load_features(args.features, plan, scores)
    input_manifest = {
        "plan": {"path": str(args.plan.resolve()), "sha256": _sha256(plan_bytes)},
        "scores": {"path": str(args.scores.resolve()), "sha256": _sha256(scores_bytes)},
        "predictions": {"path": str(args.predictions.resolve()), "sha256": _sha256(predictions_bytes)},
        "out_of_fold": {"path": str(args.out_of_fold.resolve()), "sha256": _sha256(fit_predictions_bytes)},
        "features": feature_inputs,
    }
    return {
        "plan": plan,
        "scores": scores,
        "pairs": pairs,
        "features": features,
        "fit_predictions": fit,
        "predictions": adopted,
        "inputs": input_manifest,
        "input_manifest_sha256": _digest(input_manifest),
    }


def _training_document(heads: dict, inputs: dict, output_heads: Path) -> dict:
    return {
        "schema_version": TRAINING_SCHEMA,
        "method": q4.METHOD_VERSION,
        "cli_method": METHOD,
        "config": TRAINING_CONFIG,
        "config_sha256": _digest(TRAINING_CONFIG),
        "selected_epoch": {
            "ordinary": int(np.asarray(heads["ordinary_epoch"]).item()),
            "flank_aware": int(np.asarray(heads["flank_aware_epoch"]).item()),
        },
        "history": {
            "ordinary": np.asarray(heads["ordinary_history"]).tolist(),
            "flank_aware": np.asarray(heads["flank_aware_history"]).tolist(),
        },
        "loss_history": {
            "ordinary": np.asarray(heads["ordinary_loss_history"]).tolist(),
            "flank_aware": np.asarray(heads["flank_aware_loss_history"]).tolist(),
        },
        "fit_centering_images": int(np.asarray(heads["fit_centering_images"]).item()),
        "fit_training_images": int(np.asarray(heads["fit_training_images"]).item()),
        "fit_training_identities": int(np.asarray(heads["fit_training_identities"]).item()),
        "provenance": {
            "pipeline": q4.METHOD_VERSION,
            "cli_method": METHOD,
            "git_commit": _git_commit(),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "input_manifest_sha256": inputs["input_manifest_sha256"],
            "config_sha256": _digest(TRAINING_CONFIG),
            "implementation_sha256": _implementation_hashes(),
            "inputs": inputs["inputs"],
            "heads_sha256": sha256_file(output_heads),
        },
    }


def _train(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    with _locked_output_dir(args.output_dir):
        outputs = [args.output_dir / name for name in ("heads.npz", "training.json", "report.json")]
        existing = [path for path in outputs if os.path.lexists(path)]
        if existing:
            parser.error(f"refusing to overwrite existing Q4 output: {existing[0]}")
        started = time.monotonic()
        data = _load_inputs(args, allow_holdout=False)
        tune_pairs = [pair for pair in data["pairs"] if pair["role"] == "TUNE"]
        print(f"Training ordinary and flank-aware heads for {q4.EPOCHS} epochs each; epoch ETA is reported by Q4.",
              file=sys.stderr, flush=True)
        heads = q4.train(data["plan"], data["features"], tune_pairs, data["fit_predictions"], data["predictions"])

        staging = Path(tempfile.mkdtemp(prefix=".q4-", dir=args.output_dir))
        published = []
        try:
            heads_path = staging / "heads.npz"
            q4.save_heads(heads_path, heads)
            training = _training_document(heads, data, heads_path)
            _atomic_write_json(training, staging / "training.json")
            for name in ("heads.npz", "training.json"):
                target = args.output_dir / name
                os.link(staging / name, target)
                published.append(target)
        except Exception:
            for path in published:
                path.unlink(missing_ok=True)
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        print(json.dumps({
            "output_dir": str(args.output_dir.resolve()),
            "heads": str((args.output_dir / "heads.npz").resolve()),
            "training": str((args.output_dir / "training.json").resolve()),
            "selected_epoch": training["selected_epoch"],
            "elapsed_seconds": time.monotonic() - started,
        }, indent=2))
    return 0


def _verify_training(training: dict, heads_path: Path, inputs: dict, parser: argparse.ArgumentParser) -> None:
    provenance = training.get("provenance")
    if (training.get("schema_version") != TRAINING_SCHEMA or training.get("method") != q4.METHOD_VERSION
            or training.get("cli_method") != METHOD
            or not isinstance(provenance, dict)):
        parser.error("training.json is not a Q4 training artifact")
    if provenance.get("pipeline") != q4.METHOD_VERSION or provenance.get("cli_method") != METHOD:
        parser.error("training provenance method does not match its schema")
    if training.get("config") != TRAINING_CONFIG or training.get("config_sha256") != _digest(TRAINING_CONFIG):
        parser.error("training.json config does not match the frozen Q4 training protocol")
    if provenance.get("config_sha256") != _digest(TRAINING_CONFIG):
        parser.error("training provenance config hash is invalid")
    if (provenance.get("input_manifest_sha256") != inputs["input_manifest_sha256"]
            or provenance.get("inputs") != inputs["inputs"]):
        parser.error("Q4 training inputs differ from the current plan, scores, predictions, or features")
    if provenance.get("heads_sha256") != sha256_file(heads_path):
        parser.error("heads.npz differs from the artifact bound by training.json")


def _evaluate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.confirm_one_time_holdout:
        parser.error("evaluate exposes the one-time Q4 HOLDOUT analysis; pass --confirm-one-time-holdout")

    with _locked_output_dir(args.output_dir):
        output = args.output_dir / "report.json"
        training_path = args.output_dir / "training.json"
        heads_path = args.output_dir / "heads.npz"
        if os.path.lexists(output):
            parser.error(f"refusing to overwrite existing report: {output}")
        if not training_path.is_file() or not heads_path.is_file():
            parser.error(f"Q4 training artifacts not found in {args.output_dir}; run the train command first")

        training, training_bytes = _read_json(training_path)
        data = _load_inputs(args, allow_holdout=True)
        _verify_training(training, heads_path, data, parser)
        heads = q4.load_heads(heads_path)
        print(f"Evaluating the one-time HOLDOUT report over {len(data['pairs'])} main score pairs.",
              file=sys.stderr, flush=True)
        started = time.monotonic()
        report = q2_gate._clean(q4.evaluate(data["plan"], data["features"], data["pairs"],
                                            data["fit_predictions"], data["predictions"], heads))
        if not isinstance(report, dict):
            raise ValueError("Q4 evaluation must return a report object")
        report.update({
            "schema_version": REPORT_SCHEMA,
            "method": q4.METHOD_VERSION,
            "cli_method": METHOD,
            "provenance": {
                "pipeline": q4.METHOD_VERSION,
                "cli_method": METHOD,
                "git_commit": _git_commit(),
                "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "input_manifest_sha256": data["input_manifest_sha256"],
                "config_sha256": _digest({"seed": q2_gate.DEFAULT_SEED, "replicates": q2_gate.DEFAULT_REPLICATES,
                                           "raw_threshold": q2_gate.THRESHOLD}),
                "inputs": data["inputs"],
                "training": {"path": str(training_path.resolve()), "sha256": _sha256(training_bytes)},
                "heads": {"path": str(heads_path.resolve()), "sha256": sha256_file(heads_path)},
            },
        })
        _atomic_write_json(report, output)
        print(json.dumps({"report": str(output.resolve()), "outcome": report.get("outcome"),
                          "elapsed_seconds": time.monotonic() - started}, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
        command_parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
        command_parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
        command_parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS,
                                    help="adopted S1 predictions")
        command_parser.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD,
                                    help="out-of-fold S1 predictions for FIT images")
        command_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
        if command == "evaluate":
            command_parser.add_argument("--confirm-one-time-holdout", action="store_true",
                                        help="required for the one-time HOLDOUT evaluation")
    args = parser.parse_args(argv)
    if args.command == "train":
        return _train(args, subparsers.choices["train"])
    return _evaluate(args, subparsers.choices["evaluate"])


if __name__ == "__main__":
    raise SystemExit(main())
