"""Run the frozen Q6 re-scoring-head development rotations on FIT and TUNE."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts import q3_gate as q3_cli, q5_development as q5_cli  # noqa: E402
from pferi import pair_scoring, q1_decomposition, q2_gate, q4_rescoring as q4, q5_development as q5, q6_heads as q6  # noqa: E402

DEFAULT_COUNTERFACTUAL_SCORES = ROOT / "outputs/m2/pair_scoring/counterfactual_scores.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/q6"
ROTATIONS = 5
ROLES = q5_cli.ROLES
SCHEMA = "pferi.q6_heads_report.1"


def _foreground_scores(path: Path, pairs: list[dict]) -> tuple[dict[str, float], bytes]:
    """Read only FIT/TUNE counterfactual rows, checking pair metadata and raw-score parity."""
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    schema = re.search(r'(?m)^  "schema_version": "([^"]+)"[,]?$', text)
    section = re.search(r'(?m)^  "pairs": \[$', text)
    if not schema or schema.group(1) != pair_scoring.COUNTERFACTUAL_SCORES_SCHEMA or not section:
        raise ValueError(f"counterfactual score schema or pretty JSON pairs section mismatch: {path}")

    expected = {pair["pair_id"]: pair for pair in pairs}
    if len(expected) != len(pairs):
        raise ValueError("Q6 development pairs contain duplicate pair IDs")
    records, current, closed = {}, None, False
    role_line = re.compile(r'(?m)^      "role": "(FIT|TUNE|HOLDOUT)",?$')
    for line in text[section.end():].splitlines():
        if line in ("  ],", "  ]"):
            closed = True
            break
        if line == "    {":
            if current is not None:
                raise ValueError(f"nested counterfactual pair records in {path}")
            current = [line]
        elif current is not None:
            current.append(line)
            if line in ("    },", "    }"):
                record_text = "\n".join(current).rstrip(",")
                role = role_line.search(record_text)
                if not role:
                    raise ValueError(f"counterfactual pair role is missing at the expected indentation in {path}")
                if role.group(1) in ROLES:
                    record = json.loads(record_text)
                    pair_id = record.get("pair_id")
                    if not isinstance(pair_id, str) or pair_id not in expected:
                        raise ValueError(f"unexpected or missing development pair_id {pair_id!r} in {path}")
                    if pair_id in records:
                        raise ValueError(f"duplicate development counterfactual pair {pair_id!r}")
                    pair = expected[pair_id]
                    if record.get("role") != pair["role"] or record.get("pair_class") != pair["pair_class"]:
                        raise ValueError(f"counterfactual metadata differs for pair {pair_id!r}")
                    original = record.get("score_original")
                    if (isinstance(original, bool) or not isinstance(original, (int, float))
                            or not np.isfinite(original)
                            or abs(float(original) - float(pair["score"])) > q1_decomposition.ORIGINAL_TOLERANCE):
                        raise ValueError(f"counterfactual raw score differs for pair {pair_id!r}")
                    foreground = record.get("score_foreground")
                    if foreground is not None:
                        if (isinstance(foreground, bool) or not isinstance(foreground, (int, float))
                                or not np.isfinite(foreground)):
                            raise ValueError(f"invalid foreground score for pair {pair_id!r}")
                        records[pair_id] = float(foreground)
                    else:
                        records[pair_id] = None
                current = None
    if current is not None:
        raise ValueError(f"unterminated counterfactual pair record in {path}")
    if not closed:
        raise ValueError(f"unterminated counterfactual pairs list in {path}")
    return ({pair_id: score for pair_id, score in records.items() if score is not None}, raw)


def _dino_pair_scores(folder: Path, pairs: list[dict]) -> dict[str, float]:
    """Build available DINOv2-S CLS cosine scores from cached development rows only."""
    needed = {pair[key] for pair in pairs for key in ("image_a", "image_b")}
    features, seen = {}, set()
    for path in sorted(folder.glob("features_*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            if "image_ids" not in archive.files:
                raise ValueError(f"feature shard {path.name} lacks image_ids")
            id_rows = np.asarray(archive["image_ids"])
            if id_rows.ndim != 1:
                raise ValueError(f"invalid feature IDs in {path}")
            ids = [str(image) for image in id_rows]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate feature IDs within {path.name}")
            duplicates = seen.intersection(ids)
            if duplicates:
                raise ValueError(f"duplicate feature image IDs: {sorted(duplicates)[:20]}")
            seen.update(ids)
            selected = needed.intersection(ids)
            if not selected or "dino_cls" not in archive.files:
                continue
            vectors = np.asarray(archive["dino_cls"])
            if vectors.shape != (len(ids), pair_scoring.DINO_DIMENSION) \
                    or vectors.dtype != np.dtype("float32"):
                raise ValueError(f"invalid DINO CLS feature array in {path}")
            for index, image in enumerate(ids):
                if image in selected:
                    if not np.isfinite(vectors[index]).all():
                        raise ValueError(f"nonfinite DINO CLS feature for {image!r}")
                    features[image] = vectors[index]

    unit = {}
    for image, vector in features.items():
        values = np.asarray(vector, dtype=np.float64)
        norm = float(np.linalg.norm(values))
        if norm > 0.0:
            unit[image] = values / norm
    return {pair["pair_id"]: float(np.dot(unit[pair["image_a"]], unit[pair["image_b"]]))
            for pair in pairs if pair["image_a"] in unit and pair["image_b"] in unit}


def _config(rotations: int, formal: bool) -> dict:
    return {
        "seed": q6.SEED,
        "rotations": rotations,
        "formal": formal,
        "replicates": q6.REPLICATES,
        "candidates": list(q6.CHALLENGERS),
        "controls": list(q6.METHODS[len(q6.CHALLENGERS):]),
        "rank": q6.RANK,
        "training": {"epochs": q5.EPOCHS, "optimizer": "Adam",
                     "learning_rate": q4.LEARNING_RATE,
                     "weight_decay": q4.WEIGHT_DECAY, "margin": q4.MARGIN,
                     "groups_per_batch": q4.GROUPS_PER_BATCH, "images_per_group": q4.IMAGES_PER_GROUP,
                     "multi_similarity": {"alpha": 2.0, "beta": 50.0, "margin": 0.5, "epsilon": 0.1}},
        "score_blends": {"raw_q4": [0.5, 0.5], "q4_foreground": [0.75, 0.25],
                         "q4_dino": [0.9, 0.1]},
        "gate": {"family": q2_gate.POSTERIOR, "raw_threshold": q2_gate.THRESHOLD,
                 "false_merge_limit": q2_gate.FMR_LIMIT,
                 "false_split_limit": q2_gate.FSR_LIMIT,
                 "bootstrap_replicates": q5.SELECTION_REPLICATES,
                 "upper_percentile": q5.SELECTION_UPPER_PERCENTILE},
        "original_score_tolerance": q1_decomposition.ORIGINAL_TOLERANCE,
    }


def _decomposition(args, parser) -> int:
    """Refit the residual adapter and Q4 head per Q6 rotation; rank contrasts on evaluation-fold pairs (PRD)."""
    from pferi import flank_shortcut, q7_local as q7

    output = args.output_dir / "decomposition.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite {output}")
    started = time.perf_counter()
    data, groups, inputs = q5_cli.load_inputs(args)
    _, _, records, pairs, table = data
    folds = q6.make_folds(groups)
    rows, scores = [], {"raw": [], "q4": [], "residual": []}
    for j, evaluation in enumerate(folds):
        fitting = [fold for k, fold in enumerate(folds) if k not in (j, (j + 1) % 5)]
        train = sorted(i for fold in fitting for i in fold)
        index = np.flatnonzero(q6._within(table, evaluation))
        rotation_started = time.perf_counter()
        residual, incumbent = q7._baselines(data, train, [pairs[i] for i in index], table.score[index],
                                            q6.SEED + 4 * j + 3)
        rows.extend(pairs[i] for i in index)
        scores["raw"].extend(table.score[index])
        scores["q4"].extend(incumbent)
        scores["residual"].extend(residual)
        print(f"Q6 decomposition rotation {j + 1}/5: {len(index)} pairs, "
              f"{time.perf_counter() - rotation_started:.1f}s", file=sys.stderr, flush=True)
    categories = flank_shortcut.most_probable_categories(rows, records)
    result = flank_shortcut.paired_rank_contrasts(rows, categories, scores, "raw")
    config = {"seed_rule": "Q6 SEED + 4 j + 3", "bootstrap_seed": flank_shortcut.DEFAULT_SEED,
              "replicates": flank_shortcut.DEFAULT_REPLICATES, "descriptive": True}
    provenance = q3_cli._provenance(inputs, config, "pferi.q6_decomposition.1", time.perf_counter() - started, started)
    report = {**result, "schema_version": "pferi.q6_decomposition.1", "config": config, "provenance": provenance}
    q3_cli._write_new(output, q2_gate._clean(report))
    for method, contrasts in result["methods"].items():
        print(method, {name: round(entry["point"], 3) for name, entry in contrasts.items()})
    for method, contrasts in result["difference_from_reference"].items():
        print(f"{method} - raw", {name: [round(entry["point"], 3), [round(v, 3) for v in entry["interval_95"]]]
                                   for name, entry in contrasts.items()})
    print(f"Wrote {output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the five frozen identity-group rotations")
    run.add_argument("--debug-rotations", type=int)
    decompose = commands.add_parser(
        "decomposition", help="descriptive: does the residual adapter remove the flank bonus? (owner-local training)")
    for command in (run, decompose):
        for option in ("plan", "scores", "features", "predictions", "out_of_fold", "catalog"):
            command.add_argument("--" + option.replace("_", "-"), type=Path,
                                 default=getattr(q3_cli, "DEFAULT_" + option.upper()))
        command.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    run.add_argument("--counterfactual-scores", type=Path, default=DEFAULT_COUNTERFACTUAL_SCORES)
    args = parser.parse_args(argv)
    if args.command == "decomposition":
        return _decomposition(args, parser)

    debug = args.debug_rotations is not None
    count = args.debug_rotations if debug else ROTATIONS
    if debug and not 1 <= count < ROTATIONS:
        parser.error("--debug-rotations must be between 1 and 4")
    output = args.output_dir / ("report_debug.json" if debug else "report.json")
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite {output}")

    started = time.perf_counter()
    data, groups, inputs = q5_cli.load_inputs(args)
    pairs = data[3]
    foreground, counterfactual_raw = _foreground_scores(args.counterfactual_scores, pairs)
    dino = _dino_pair_scores(args.features, pairs)
    inputs["counterfactual_scores"] = {
        "path": str(args.counterfactual_scores.resolve()), "sha256": q3_cli._sha256_bytes(counterfactual_raw),
        "decoded_roles": sorted(ROLES),
    }
    config = _config(count, not debug)

    def progress(rotation_index_zero_based: int, elapsed_seconds: float) -> None:
        print(f"Q6 rotation {rotation_index_zero_based + 1}/{count} took {elapsed_seconds:.2f}s",
              file=sys.stderr, flush=True)

    evaluation_started = time.perf_counter()
    result = q6.run(data, groups, foreground, dino, rotations=count, progress=progress)
    evaluation_seconds = time.perf_counter() - evaluation_started
    provenance = q3_cli._provenance(inputs, config, SCHEMA, evaluation_seconds, started)
    provenance["pipeline"] = q6.METHOD_VERSION
    for path in (Path(__file__).resolve(), Path(q6.__file__).resolve(), Path(q5_cli.__file__).resolve(),
                 Path(q5.__file__).resolve(), Path(q4.__file__).resolve(),
                 Path(q5.__file__).resolve().with_name("flank_shortcut.py"),
                 Path(q5.__file__).resolve().with_name("side_estimator.py")):
        provenance["source_sha256"][str(path.relative_to(ROOT))] = q3_cli._sha256_file(path)
    report = {**result, "schema_version": SCHEMA, "method_version": q6.METHOD_VERSION,
              "formal": not debug, "config": config, "provenance": provenance}
    q3_cli._write_new(output, q2_gate._clean(report))
    print(f"Wrote {output} in {time.perf_counter() - started:.2f}s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
