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


def _erasure(args, parser) -> int:
    """Decision-level side-direction erasure (PRD, erasure as a training-free correction, part D)."""
    import json

    output = args.output_dir / "erasure.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite {output}")
    started = time.perf_counter()
    data, groups, inputs = q5_cli.load_inputs(args)
    raw_labels = args.labels.read_bytes()
    inputs["labels"] = {"path": str(args.labels.resolve()), "sha256": q3_cli._sha256_bytes(raw_labels)}
    sides = {image: label["side"] for image, label in json.loads(raw_labels)["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}
    evaluation_started = time.perf_counter()
    result = q8.run_erasure(data, groups, sides)
    config = {"methods": q8.ERASURE_METHODS, "rotations": 5, "fold_seed": q6.SEED,
              "expansion_seed": q8.EXPANSION_SEED, "bootstrap_seed": p1_check.DEFAULT_SEED,
              "replicates": p1_check.DEFAULT_REPLICATES, "recall_guard_margin": q8.MARGIN}
    provenance = q3_cli._provenance(inputs, config, SCHEMA + ".erasure", time.perf_counter() - evaluation_started,
                                    started)
    for filename in ("scripts/q8_bonus.py", "src/pferi/q8_bonus.py", "src/pferi/flank_shortcut.py"):
        provenance["source_sha256"][filename] = q3_cli._sha256_file(ROOT / filename)
    # Descriptive, unpaired: C2's recorded Q8 values on the same pairs and bootstrap draws (PRD).
    q8_report_path = args.output_dir / "report.json"
    q8_raw = q8_report_path.read_bytes()
    provenance["inputs"]["q8_report"] = {"path": str(q8_report_path.resolve()), "sha256": q3_cli._sha256_bytes(q8_raw)}
    recorded = json.loads(q8_raw)
    result["c2_recorded"] = {"bonus_endpoint": recorded["bonus_endpoint"]["methods"]["c2"],
                             "decision": recorded["decision_endpoint"]["methods"]["c2"],
                             "decision_difference_from_raw": recorded["decision_endpoint"]["difference_from_raw"]["c2"]}
    q3_cli._write_new(output, q2_gate._clean({**result, "config": config, "provenance": provenance}))
    rank, decision = result["bonus_endpoint"], result["decision_endpoint"]

    def short(entry):
        if entry is None or entry["point"] is None:
            return "undefined"
        interval = entry["interval_95"]
        return f"{entry['point']:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]" if interval else f"{entry['point']:.3f}"

    for method in q8.ERASURE_METHODS:
        print(method, "P(DS > DO)", short(rank["methods"][method][q8.BONUS]), "Phi",
              short(rank["methods"][method]["shortcut"]))
        for group in ("overall", *q8.CATEGORIES):
            values = decision["methods"][method][group]
            change = decision["difference_from_raw"][method][group]
            print("   ", group, "FMR", short(values["fmr"]), "change", short(change["fmr"]),
                  "| recall", short(values["recall"]), "change", short(change["recall"]))
    c2 = result["c2_recorded"]
    print("c2 (recorded Q8, unpaired)", "P(DS > DO)", short(c2["bonus_endpoint"][q8.BONUS]),
          "overall FMR change", short(c2["decision_difference_from_raw"]["overall"]["fmr"]),
          "SAME_FLANK FMR change", short(c2["decision_difference_from_raw"]["SAME_FLANK"]["fmr"]))
    print("outcome", result["outcome"])
    print(f"Wrote {output}")
    return 0


def _erasure_budget(args, parser) -> int:
    """Label budget and label-free direction for the erasure (PRD, held-out check, budget and label-free; B, L)."""
    import json

    from pferi import side_estimator
    from pferi.data.core import image_id
    from pferi.data.image_attributes import _read_provider

    output = args.output_dir / "erasure_budget.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite {output}")
    started = time.perf_counter()
    data, groups, inputs = q5_cli.load_inputs(args)
    raw_labels, raw_provider = args.labels.read_bytes(), args.provider.read_bytes()
    inputs["labels"] = {"path": str(args.labels.resolve()), "sha256": q3_cli._sha256_bytes(raw_labels)}
    inputs["provider"] = {"path": str(args.provider.resolve()), "sha256": q3_cli._sha256_bytes(raw_provider)}
    if inputs["provider"]["sha256"] != json.loads(args.plan.read_bytes())["inputs"]["metadata_csv"]["sha256"]:
        parser.error("provider table differs from the metadata table bound by the pair plan")
    sides = {image: label["side"] for image, label in json.loads(raw_labels)["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}
    skeleton = {}
    for row in _read_provider(args.provider):
        side = side_estimator.pose_side(side_estimator.parse_pose(row["pose"]))
        if side is not None:
            skeleton[image_id(row["path"])] = side
    evaluation_started = time.perf_counter()
    result = q8.erasure_budget(data, groups, sides, skeleton)
    config = {"budgets": q8.BUDGETS, "draws": q8.BUDGET_DRAWS, "budget_seed": q8.BUDGET_SEED,
              "draw_seed_rule": "budget_seed + 100*r + j", "fold_seed": q6.SEED,
              "expansion_seed": q8.EXPANSION_SEED, "bootstrap_seed": p1_check.DEFAULT_SEED,
              "label_free_replicates": p1_check.DEFAULT_REPLICATES}
    provenance = q3_cli._provenance(inputs, config, SCHEMA + ".erasure_budget",
                                    time.perf_counter() - evaluation_started, started)
    for filename in ("scripts/q8_bonus.py", "src/pferi/q8_bonus.py", "src/pferi/flank_shortcut.py",
                     "src/pferi/side_estimator.py"):
        provenance["source_sha256"][filename] = q3_cli._sha256_file(ROOT / filename)
    q3_cli._write_new(output, q2_gate._clean({**result, "config": config, "provenance": provenance}))
    for k, entry in result["budget"].items():
        s = entry["summary"]
        print(f"k={k}", {key: s[key] for key in ("flank", "fmr_change", "recall_change")},
              "gain-direction draws", s["draws_in_gain_direction"], "/", q8.BUDGET_DRAWS)
    free = result["label_free"]
    change = free["decision_endpoint"]["difference_from_raw"]["erasure"]
    print("label-free P(DS > DO)", free["bonus_endpoint"]["methods"]["erasure"][q8.BONUS],
          "overall FMR change", change["overall"]["fmr"], "recall change", change["overall"]["recall"],
          "SAME_FLANK FMR change", change["SAME_FLANK"]["fmr"], free["outcome"])
    print(f"Wrote {output}")
    return 0


def main(argv=None) -> int:
    """Parse the owner-local command, write one report and print its main results."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    erasure = commands.add_parser("erasure", help="side-direction erasure in Q8's design (no training)")
    budget = commands.add_parser("erasure-budget", help="erasure label budget and label-free direction (no training)")
    for command in (run, erasure, budget):
        for option in ("plan", "scores", "features", "predictions", "out_of_fold", "catalog"):
            command.add_argument("--" + option.replace("_", "-"), type=Path,
                                 default=getattr(q3_cli, "DEFAULT_" + option.upper()))
        command.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    for command in (erasure, budget):
        command.add_argument("--labels", type=Path, default=q3_cli.DEFAULT_LABELS)
    budget.add_argument("--provider", type=Path, default=ROOT / "local_data/czechlynx/czechlynx_real.csv")
    args = parser.parse_args(argv)
    if args.command == "erasure":
        return _erasure(args, parser)
    if args.command == "erasure-budget":
        return _erasure_budget(args, parser)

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
