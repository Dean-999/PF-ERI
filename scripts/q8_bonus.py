"""Run the frozen Q8 flank-bonus protocol on FIT and TUNE (owner-local training)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts import q3_gate as q3_cli, q5_development as q5_cli  # noqa: E402
from pferi import p1_check, q2_gate, q4_rescoring as q4, q5_development as q5, q6_heads as q6, q8_bonus as q8  # noqa: E402

SCHEMA = "pferi.q8_bonus_report.1"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/q8"


def _config():
    return {
        "methods": q8.METHODS,
        "rotations": 5,
        "fold_seed": q6.SEED,
        "training_seed_rule": "fold_seed + 4*j + 3",
        "expansion_seed": q8.EXPANSION_SEED,
        "bootstrap_seed": p1_check.DEFAULT_SEED,
        "replicates": p1_check.DEFAULT_REPLICATES,
        "interval_percentiles": p1_check.INTERVAL_PERCENTILES,
        "raw_calibration_threshold": q2_gate.THRESHOLD,
        "equivalence_band": q8.BAND,
        "identity_guard_margin": q8.MARGIN,
        "recall_guard_margin": q8.MARGIN,
        "lam": q8.LAM,
        "tau": q8.TAU,
        "training": {"rank": q6.RANK, "epochs": q5.EPOCHS, "optimizer": "Adam",
                     "learning_rate": q4.LEARNING_RATE, "weight_decay": q4.WEIGHT_DECAY, "margin": q4.MARGIN,
                     "groups_per_batch": q4.GROUPS_PER_BATCH, "images_per_group": q4.IMAGES_PER_GROUP},
    }


def _summary(report):
    def format_entry(entry):
        point, interval = entry["point"], entry["interval_95"]
        if point is None:
            return "undefined"
        bounds = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval is not None else "[undefined]"
        return f"{point:.3f} {bounds}"

    rank = report["bonus_endpoint"]
    decision = report["decision_endpoint"]["difference_from_raw"]
    outcomes = report["outcomes"]
    for method in q8.METHODS:
        values = rank["methods"][method]
        guards = rank["difference_from_reference"].get(method, values)
        guard_label = "guard differences" if method != "raw" else "guards"
        disposition = outcomes[method]["disposition"] if method in outcomes else "control"
        print(f"{method}  P(DS > DO) {format_entry(values[q8.BONUS])}  {guard_label} "
              f"SS > DS {format_entry(guards[q8.RECOGNITION])}, SO > DO {format_entry(guards[q8.CROSS_FLANK])}  "
              f"FMR difference {format_entry(decision[method]['overall']['fmr'])}, "
              f"recall difference {format_entry(decision[method]['overall']['recall'])}  {disposition}")
    comparison = report["decision_endpoint"]["c2_minus_c1_overall_fmr"]
    print(f"C2 minus C1 overall FMR {format_entry(comparison)}  "
          f"C2 method contribution {outcomes['c2_method_contribution']}")


def main(argv=None) -> int:
    """Parse the owner-local command, write one report and print its main results."""
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_subparsers(dest="command", required=True).add_parser("run")
    for option in ("plan", "scores", "features", "predictions", "out_of_fold", "catalog"):
        run.add_argument("--" + option.replace("_", "-"), type=Path,
                         default=getattr(q3_cli, "DEFAULT_" + option.upper()))
    run.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    output = args.output_dir / "report.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite {output}")
    started = time.perf_counter()
    data, groups, inputs = q5_cli.load_inputs(args)
    evaluation_started = time.perf_counter()
    result = q8.run(data, groups)
    config = _config()
    provenance = q3_cli._provenance(inputs, config, SCHEMA, time.perf_counter() - evaluation_started, started)
    provenance["pipeline"] = q8.METHOD_VERSION
    for filename in (
        "scripts/q8_bonus.py", "scripts/q5_development.py", "src/pferi/q8_bonus.py", "src/pferi/q7_local.py",
        "src/pferi/q6_heads.py", "src/pferi/q5_development.py", "src/pferi/q4_rescoring.py",
        "src/pferi/flank_shortcut.py", "src/pferi/side_estimator.py",
    ):
        provenance["source_sha256"][filename] = q3_cli._sha256_file(ROOT / filename)
    report = {**result, "schema_version": SCHEMA, "method_version": q8.METHOD_VERSION,
              "config": config, "provenance": provenance}
    q3_cli._write_new(output, q2_gate._clean(report))
    _summary(report)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
