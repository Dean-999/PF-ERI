"""Build the PRD pair population, extract per-image features in shards, check parity and score pairs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import matcher, pair_scoring  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402


DEFAULT_METADATA = ROOT / "local_data/czechlynx/czechlynx_real.csv"
DEFAULT_EXPOSURE = ROOT / "configs/recorded_exposure.json"
DEFAULT_RISK_PLAN = ROOT / "outputs/m2/risk_preparation/scores/plan.json"
DEFAULT_PREPARATION = ROOT / "local_data/annotations/image_attributes/private/preparation.json"


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _load_plan(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != pair_scoring.PLAN_SCHEMA:
        raise ValueError(f"plan schema mismatch: {path}")
    return payload


def _shard_indices(text: str | None):
    if text is None:
        return None
    return [int(part) for part in text.split(",") if part.strip()]


def _write_new_json(payload: dict, path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    _atomic_write_json(payload, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="freeze the pair population and extraction list (no model)")
    plan.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    plan.add_argument("--exposure", type=Path, default=DEFAULT_EXPOSURE)
    plan.add_argument("--risk-plan", type=Path, default=DEFAULT_RISK_PLAN)
    plan.add_argument("--preparation", type=Path, default=DEFAULT_PREPARATION)
    plan.add_argument("--output", type=Path, required=True)

    extract = commands.add_parser("extract", help="owner-local only: extract MiewID and DINOv2 features in shards")
    extract.add_argument("--plan", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--shards", help="comma-separated shard indices; default all")
    extract.add_argument("--shard-size", type=int, default=pair_scoring.DEFAULT_SHARD_SIZE)
    extract.add_argument("--shard-deadline-seconds", type=float,
                         default=pair_scoring.DEFAULT_SHARD_DEADLINE_SECONDS)

    counterfactual = commands.add_parser(
        "extract-counterfactual",
        help="owner-local only: extract MiewID features of the foreground and background counterfactuals in shards")
    counterfactual.add_argument("--plan", type=Path, required=True)
    counterfactual.add_argument("--output", type=Path, required=True)
    counterfactual.add_argument("--shards", help="comma-separated shard indices; default all")
    counterfactual.add_argument("--shard-size", type=int, default=pair_scoring.DEFAULT_SHARD_SIZE)
    counterfactual.add_argument("--shard-deadline-seconds", type=float,
                                default=pair_scoring.DEFAULT_SHARD_DEADLINE_SECONDS)

    parity = commands.add_parser("parity", help="compare new features with the frozen nominated features and scores")
    parity.add_argument("--plan", type=Path, required=True)
    parity.add_argument("--features", type=Path, required=True)

    score = commands.add_parser("score", help="score all planned pairs once parity passes (no model)")
    score.add_argument("--plan", type=Path, required=True)
    score.add_argument("--features", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)

    score_counterfactual = commands.add_parser(
        "score-counterfactual", help="score original and counterfactual features once parity passes (no model)")
    score_counterfactual.add_argument("--plan", type=Path, required=True)
    score_counterfactual.add_argument("--features", type=Path, required=True, help="original feature shards")
    score_counterfactual.add_argument("--counterfactual", type=Path, required=True,
                                      help="counterfactual feature shards")
    score_counterfactual.add_argument("--output", type=Path, required=True)

    holdout = commands.add_parser(
        "score-holdout-diagnostic",
        help="score the HOLDOUT same-trap diagnostic pairs under original and counterfactual features (no model)")
    holdout.add_argument("--plan", type=Path, required=True)
    holdout.add_argument("--features", type=Path, required=True, help="original feature shards")
    holdout.add_argument("--counterfactual", type=Path, required=True, help="counterfactual feature shards")
    holdout.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "plan":
        if args.output.exists():
            raise FileExistsError(args.output)
        result = pair_scoring.build_plan(
            metadata_csv=args.metadata, exposure_json=args.exposure, risk_plan_json=args.risk_plan,
            preparation_json=args.preparation, source_revision=pair_scoring.current_source_revision(ROOT),
        )
        _atomic_write_json(result, args.output)
        print(json.dumps({"output": str(args.output), "counts": result["counts"]}, indent=2, sort_keys=True))
        return 0

    if args.command == "extract":
        plan = _load_plan(args.plan)
        cache = Path(plan["inputs"]["model_cache"])
        loaded = {}

        def miewid_fn(crops):
            if "miewid" not in loaded:
                loaded["miewid"] = matcher.load_miewid_model(cache)
            return matcher.extract_miewid_features(loaded["miewid"], crops)

        def dino_fn(crops):
            if "dino" not in loaded:
                loaded["dino"] = matcher.load_dinov2_correspondence_backbone(cache)
            return pair_scoring.dinov2_summary_features(loaded["dino"], crops)

        records = pair_scoring.extract_shards(
            plan, args.output, shard_size=args.shard_size, shard_indices=_shard_indices(args.shards),
            miewid_fn=miewid_fn, dino_fn=dino_fn, model_provenance=pair_scoring.pinned_model_provenance(cache),
            deadline_seconds=args.shard_deadline_seconds, log=_log,
        )
        print(json.dumps({"extracted_shards": [record["shard_index"] for record in records]}, sort_keys=True))
        return 0

    if args.command == "extract-counterfactual":
        plan = _load_plan(args.plan)
        cache = Path(plan["inputs"]["model_cache"])
        loaded = {}

        def miewid_fn(crops):
            if "miewid" not in loaded:
                loaded["miewid"] = matcher.load_miewid_model(cache)
            return matcher.extract_miewid_features(loaded["miewid"], crops)

        records = pair_scoring.extract_counterfactual_shards(
            plan, args.output, shard_size=args.shard_size, shard_indices=_shard_indices(args.shards),
            miewid_fn=miewid_fn, model_provenance={"miewid": matcher.miewid_model_config(cache)},
            deadline_seconds=args.shard_deadline_seconds, log=_log,
        )
        print(json.dumps({"extracted_shards": [record["shard_index"] for record in records]}, sort_keys=True))
        return 0

    if args.command == "parity":
        plan = _load_plan(args.plan)
        report = pair_scoring.parity_check(plan, args.features)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return 0 if report["status"] == "PASS" else 1

    if args.command == "score-counterfactual":
        if args.output.exists():
            raise FileExistsError(args.output)
        plan = _load_plan(args.plan)
        result = pair_scoring.score_counterfactual_pairs(plan, args.features, args.counterfactual)
        _write_new_json(result, args.output)
        print(json.dumps({"output": str(args.output), "pairs": len(result["pairs"]),
                          "diagnostic_pairs": len(result["diagnostic_pairs"])}, indent=2, sort_keys=True))
        return 0

    if args.command == "score-holdout-diagnostic":
        if args.output.exists():
            raise FileExistsError(args.output)
        plan = _load_plan(args.plan)
        result = pair_scoring.score_holdout_diagnostic(plan, args.features, args.counterfactual)
        _write_new_json(result, args.output)
        print(json.dumps({"output": str(args.output), "pairs": len(result["pairs"])}, indent=2, sort_keys=True))
        return 0

    if args.output.exists():
        raise FileExistsError(args.output)
    plan = _load_plan(args.plan)
    result = pair_scoring.score_pairs(plan, args.features)
    _write_new_json(result, args.output)
    print(json.dumps({"output": str(args.output), "pairs": len(result["pairs"]),
                      "diagnostic_pairs": len(result["diagnostic_pairs"])}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
