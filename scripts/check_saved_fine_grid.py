"""Compare frozen saved-token grids and point windows on fixed development cohorts."""

import argparse
import json
import os
import signal
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from pferi import saved_fine_grid_scoring, saved_point_scoring
from pferi.data import core, saved_fine_grid_comparison as comparison, saved_point_comparison
from pferi.data.core import sha256_file
from pferi.data.saved_point_comparison import digest
from pferi.mask_qa import qa as mask_qa_qa

OUTPUT = Path("outputs/m2/saved_fine_grid_comparison/report.json")
FOREGROUND_REPORT = Path("outputs/m2/foreground_point_comparison/report.json")


def _deadline(_signum, _frame):
    raise TimeoutError("saved fine-grid comparison exceeded its 120-second budget")


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-foreground", action="store_true")
    mode.add_argument("--run-foreground", action="store_true")
    mode.add_argument("--prepare-window", action="store_true")
    mode.add_argument("--run-window", action="store_true")
    args = parser.parse_args()
    if args.prepare_foreground:
        output = comparison.FOREGROUND_PLAN
        action = comparison.prepare_foreground
        config = comparison.FOREGROUND_CONFIG
        schema_version = "pferi.foreground_point_plan.1"
        pipeline_version = "foreground_point_plan_1"
        nonzero_statuses = ("INCONCLUSIVE", "REPAIR_REQUIRED")
    elif args.run_foreground:
        output = FOREGROUND_REPORT
        action = comparison.compare_foreground
        config = comparison.FOREGROUND_CONFIG
        schema_version = "pferi.foreground_point_report.1"
        pipeline_version = "foreground_point_comparison_1"
        nonzero_statuses = ("INCONCLUSIVE", "REPAIR_REQUIRED")
    elif args.prepare_window:
        output = comparison.WINDOW_PLAN
        action = comparison.prepare_window
        config = comparison.WINDOW_CONFIG
        schema_version = "pferi.window_point_plan.1"
        pipeline_version = "window_point_plan_1"
        nonzero_statuses = ("INCONCLUSIVE", "REPAIR_REQUIRED")
    elif args.run_window:
        output = comparison.WINDOW_REPORT
        action = comparison.compare_window
        config = comparison.WINDOW_CONFIG
        schema_version = "pferi.window_point_report.1"
        pipeline_version = "window_point_comparison_1"
        nonzero_statuses = ("INCONCLUSIVE", "REPAIR_REQUIRED")
    else:
        output = OUTPUT
        action = comparison.compare
        config = comparison.CONFIG
        schema_version = "pferi.saved_fine_grid_comparison_report.1"
        pipeline_version = "saved_fine_grid_comparison_1"
        nonzero_statuses = ("INCONCLUSIVE",)
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")

    inputs = {}
    signal.signal(signal.SIGALRM, _deadline)
    signal.setitimer(signal.ITIMER_REAL, config["wall_seconds"])
    try:
        report = action(inputs)
    except (ArithmeticError, KeyError, OSError, ValueError) as error:
        report = {"status": "INCONCLUSIVE", "error": {"type": type(error).__name__, "detail": str(error)}}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    report.update(
        schema_version=schema_version, pipeline_version=pipeline_version,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic() - started,
        config=config, config_sha256=digest(config),
        input_manifest=inputs, input_manifest_sha256=digest(inputs),
        implementation_sha256={str(p): sha256_file(p) for p in map(
            Path, (__file__, comparison.__file__, saved_fine_grid_scoring.__file__,
                   saved_point_comparison.__file__, saved_point_scoring.__file__))},
        model_calls=0, feature_extraction_calls=0, lp_calls=0, fit_calls=0, assessor_calls=0,
    )
    if args.prepare_foreground or args.run_foreground or args.prepare_window or args.run_window:
        dependencies = [Path(core.__file__)]
        if args.prepare_foreground or args.run_foreground:
            dependencies.append(Path(mask_qa_qa.__file__))
        report["implementation_sha256"].update({
            str(p): sha256_file(p) for p in dependencies
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=output.parent, delete=False, encoding="utf-8") as f:
        temp = Path(f.name)
        try:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.close()
            os.link(temp, output)
        finally:
            temp.unlink()
    summary_keys = (
        ("status", "error", "elapsed_seconds", "query_count", "eligible_pair_count",
         "excluded_reference_count") if args.prepare_foreground else
        ("status", "error", "elapsed_seconds", "query_count", "accounting")
        if args.run_foreground else
        ("status", "error", "elapsed_seconds", "query_count", "eligible_pair_count")
        if args.prepare_window else
        ("status", "error", "elapsed_seconds", "query_count") if args.run_window else
        ("status", "error", "elapsed_seconds", "accounting")
    )
    summary = {k: v for k, v in report.items() if k in summary_keys}
    if args.prepare_foreground or args.run_foreground or args.prepare_window or args.run_window:
        summary["output"] = str(output)
    print(json.dumps(summary, indent=2))
    if report["status"] in nonzero_statuses:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
