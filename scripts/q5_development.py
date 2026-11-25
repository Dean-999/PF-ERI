"""Run the frozen Q5 identity-group development partitions on FIT and TUNE."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts import q3_gate as q3_cli
from pferi import q1_decomposition, q2_gate, q3_gate, q4_rescoring as q4, q5_development as q5

SEED = 20261125
FRACTIONS = (0.40, 0.30, 0.30)
FORMAL_PARTITIONS = 200
ROLES = {"FIT", "TUNE"}
SCHEMA = "pferi.q5_development_report.1"


def validate_development_pairs(pairs, plan, development):
    q2_gate.validate_score_roles(pairs, plan["identity_roles"])
    for pair in pairs:
        if pair["role"] not in ROLES:
            raise ValueError(f"Q5 refuses {pair['role']} pair {pair['pair_id']!r}")
        for end in ("a", "b"):
            image, identity = pair[f"image_{end}"], pair[f"identity_{end}"]
            entry = plan["images"].get(image)
            if (identity not in development or entry is None or entry["identity"] != identity
                    or entry["role"] != pair["role"]):
                raise ValueError(f"image {image!r} in pair {pair['pair_id']!r} is outside its development role")
        if not np.isfinite(pair["score"]):
            raise ValueError(f"nonfinite raw score for pair {pair['pair_id']!r}")


def partitions(groups, count):
    rng = np.random.default_rng(SEED)
    for _ in range(count):
        yield q3_gate.partition_groups(groups, rng, FRACTIONS)


def load_inputs(args):
    plan, plan_raw = q3_cli._plan_metadata(args.plan)
    roles, _ = q3_cli._role_universe(plan)
    development = roles["FIT"] | roles["TUNE"]
    pairs, scores_raw = q3_cli._score_pairs(args.scores, ROLES)
    validate_development_pairs(pairs, plan, development)
    images = {image: entry for image, entry in plan["images"].items() if entry["identity"] in development}
    features, feature_hashes = q3_cli._load_features(args.features, set(images))
    endpoints = {pair[key] for pair in pairs for key in ("image_a", "image_b")}
    missing = endpoints - features.keys()
    if missing:
        raise ValueError(f"missing development pair features for {sorted(missing)[:10]}")

    inputs = {
        "plan": {"path": str(args.plan.resolve()), "sha256": q3_cli._sha256_bytes(plan_raw)},
        "scores": {"path": str(args.scores.resolve()), "sha256": q3_cli._sha256_bytes(scores_raw),
                   "decoded_roles": sorted(ROLES)},
        "features": {"folder": str(args.features.resolve()), "sha256": feature_hashes},
    }

    def read_document(key):
        path = getattr(args, key)
        raw = path.read_bytes()
        inputs[key] = {"path": str(path.resolve()), "sha256": q3_cli._sha256_bytes(raw)}
        return json.loads(raw)

    groups = q3_cli._groups(read_document("catalog"), development, plan["identity_roles"])
    adopted, oof = read_document("predictions"), read_document("out_of_fold")
    records, evidence = {}, {}
    for role, doc in (("FIT", oof), ("TUNE", adopted)):
        selected = [row for row in doc["predictions"] if row["image_id"] in features
                    and images[row["image_id"]]["role"] == role]
        role_doc = {**doc, "predictions": selected}
        evidence.update(q2_gate._out_of_fold_map(role_doc, adopted) if role == "FIT"
                        else q1_decomposition._prediction_map(role_doc))
        records.update((row["image_id"], row) for row in selected)
    table = q2_gate.pair_table(pairs, evidence, dict.fromkeys(endpoints), source="Q5 FIT OOF and TUNE adopted")
    return ({"images": images}, features, records, pairs, table), groups, inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_subparsers(dest="command", required=True).add_parser("run")
    size = run.add_mutually_exclusive_group()
    size.add_argument("--partitions", type=int, default=FORMAL_PARTITIONS)
    size.add_argument("--debug-partitions", type=int)
    for option in ("plan", "scores", "features", "predictions", "out_of_fold", "catalog"):
        run.add_argument("--" + option.replace("_", "-"), type=Path,
                         default=getattr(q3_cli, "DEFAULT_" + option.upper()))
    run.add_argument("--output-dir", type=Path, default=ROOT / "outputs/m2/q5")
    args = parser.parse_args(argv)
    debug = args.debug_partitions is not None
    count = args.debug_partitions if debug else args.partitions
    if not debug and count != FORMAL_PARTITIONS:
        parser.error("formal Q5 requires 200 partitions; use --debug-partitions for a shorter run")
    if debug and not 1 <= count < FORMAL_PARTITIONS:
        parser.error("--debug-partitions must be between 1 and 199")
    output = args.output_dir / ("report_debug.json" if debug else "report.json")
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite {output}")

    started = time.perf_counter()
    data, groups, inputs = load_inputs(args)
    results = []
    evaluation_started = time.perf_counter()
    for index, (training, selection, evaluation) in enumerate(partitions(groups, count)):
        tick = time.perf_counter()
        seed = SEED + index
        candidates = q5.evaluate_partition(*data, training, selection, evaluation, seed=seed)
        elapsed = time.perf_counter() - tick
        results.append({"partition": index + 1, "seed": seed, "training_identities": training,
                        "selection_identities": selection, "evaluation_identities": evaluation,
                        "candidates": candidates, "elapsed_seconds": elapsed})
        print(f"Q5 partition {index + 1}/{count} took {elapsed:.2f}s", file=sys.stderr, flush=True)
    evaluation_seconds = time.perf_counter() - evaluation_started
    summary = q5.summarize([row["candidates"] for row in results])
    decision = None if debug else q5.freeze_decision(summary)
    config = {"seed": SEED, "partitions": count, "formal": not debug, "fractions": FRACTIONS,
              "epochs": q5.EPOCHS, "output_dimension": q4.OUTPUT_DIM, "optimizer": "Adam",
              "learning_rate": q4.LEARNING_RATE, "weight_decay": q4.WEIGHT_DECAY, "triplet_margin": q4.MARGIN,
              "groups_per_batch": q4.GROUPS_PER_BATCH, "images_per_group": q4.IMAGES_PER_GROUP,
              "replicates": q5.SELECTION_REPLICATES, "upper_percentile": q5.SELECTION_UPPER_PERCENTILE,
              "proposal_threshold": q2_gate.THRESHOLD,
              "false_merge_limit": q2_gate.FMR_LIMIT, "false_split_limit": q2_gate.FSR_LIMIT}
    provenance = q3_cli._provenance(inputs, config, SCHEMA, evaluation_seconds, started)
    provenance["pipeline"] = q5.METHOD_VERSION
    for path in (Path(__file__).resolve(), Path(q4.__file__), Path(q5.__file__),
                 Path(q4.__file__).with_name("side_estimator.py")):
        provenance["source_sha256"][str(path.relative_to(ROOT))] = q3_cli._sha256_file(path)
    report = {"schema_version": SCHEMA, "method_version": q5.METHOD_VERSION, "formal": not debug,
              "config": config, "results": results, "summary": summary, "freeze_decision": decision,
              "seconds_per_partition": evaluation_seconds / count, "provenance": provenance}
    if decision == "C2":
        report["head_not_needed"] = True
    q3_cli._write_new(output, q2_gate._clean(report))
    print(f"Wrote {output} in {time.perf_counter() - started:.2f}s total "
          f"({evaluation_seconds / count:.2f}s per partition)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
