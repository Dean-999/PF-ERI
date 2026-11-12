"""Prepare spatial features, run the fixed comparison, or replay its report."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_THREAD_LIMITS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _path(value: Path, *, must_exist: bool = False) -> Path:
    return value.resolve(strict=must_exist)


def _check_fresh_output(output: Path, protected: list[Path]) -> None:
    output = output.absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"spatial risk output already exists: {output}")
    output = output.resolve()
    for item in protected:
        item = item.resolve()
        if output == item or output in item.parents or item in output.parents:
            raise ValueError(f"spatial risk output overlaps protected input tree {item}")


def _set_thread_limits() -> None:
    for name in _THREAD_LIMITS:
        os.environ[name] = "1"


def _summary(value: dict, folder: Path | None = None) -> dict:
    fields = (
        "schema_version", "stage", "status", "comparative_disposition",
        "arm", "seed", "fit_order", "fit_results", "tune_pair_count",
        "producer_kind", "synthetic_fixture", "error",
    )
    result = {key: value[key] for key in fields if key in value}
    if folder is not None:
        report = folder / "report.json"
        result["report_path"] = str(report) if report.is_file() else None
    return result


def _command(script: Path, args: list[str], seconds: int, *, output: Path | None = None,
             stage: str | None = None) -> int:
    _set_thread_limits()
    try:
        completed = subprocess.run(
            [sys.executable, str(script), *args], capture_output=True, text=True,
            timeout=seconds, env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired:
        if stage == "features" and output is not None:
            from pferi.spatial_risk_features import record_spatial_risk_features_timeout

            saved = record_spatial_risk_features_timeout(output, seconds)
            print(json.dumps(_summary(saved, output), indent=2, sort_keys=True, allow_nan=False))
        else:
            print(json.dumps({
                "stage": stage, "status": "INCOMPLETE",
                "error": {"type": "TimeoutError", "message": f"worker exceeded {seconds} seconds"},
            }, indent=2, sort_keys=True), file=sys.stderr)
        return 124
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    return completed.returncode


def _run_all(args) -> int:
    cache = _path(args.cache, must_exist=True)
    features_output = args.features_output.absolute()
    comparison_output = args.output.absolute()
    history = ROOT / "local_data/history"
    _check_fresh_output(features_output, [cache, history])
    _check_fresh_output(comparison_output, [cache, history, features_output])
    commands = (
        ["features", "--cache", str(cache), "--output", str(features_output)],
        ["fit", "--features", str(features_output), "--output", str(comparison_output)],
        ["report", "--run", str(comparison_output)],
    )
    for command in commands:
        result = main(command)
        if result:
            return result
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    features = commands.add_parser("features", help="user-local only: create admitted spatial comparison features")
    features.add_argument("--cache", type=Path, required=True)
    features.add_argument("--output", type=Path, required=True)
    features.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)

    fit = commands.add_parser("fit", help="user-local only: run the fixed twelve sequential fits")
    fit.add_argument("--features", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--arm", choices=("direct16", "wider_direct32", "global_mass16", "crossing16"), help=argparse.SUPPRESS)
    fit.add_argument("--seed", type=int, choices=(20261030, 20261031, 20261101), help=argparse.SUPPRESS)
    fit.add_argument("--fit-worker", action="store_true", help=argparse.SUPPRESS)

    report = commands.add_parser("report", help="replay metrics from saved predictions without model loading")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--report-worker", action="store_true", help=argparse.SUPPRESS)

    run = commands.add_parser("run", help="user-local only: create features, fit once, and report sequentially")
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--features-output", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    _set_thread_limits()
    script = Path(__file__).resolve()

    if args.command == "run":
        return _run_all(args)

    if args.command == "features":
        cache = _path(args.cache, must_exist=True)
        output = args.output.absolute()
        if args.worker:
            from pferi.spatial_risk_features import write_spatial_risk_features

            saved = write_spatial_risk_features(cache, output)
            print(json.dumps(_summary(saved, output), indent=2, sort_keys=True, allow_nan=False))
            return 0
        _check_fresh_output(output, [cache, ROOT / "local_data/history"])
        return _command(
            script, ["features", "--cache", str(cache), "--output", str(output), "--worker"],
            7200, output=output, stage="features",
        )

    if args.command == "fit":
        features_folder = _path(args.features, must_exist=True)
        output = args.output.absolute()
        if args.fit_worker:
            from pferi.spatial_risk_training import fit_spatial_risk_child

            if args.arm is None or args.seed is None:
                raise ValueError("fit worker requires one arm and one seed")
            comparison_folder = output.parents[1]
            saved = fit_spatial_risk_child(
                features_folder, output, args.arm, args.seed, comparison_folder,
            )
            print(json.dumps(_summary(saved, output), indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.arm is not None or args.seed is not None:
            raise ValueError("arm and seed are reserved for hidden single-fit workers")
        _check_fresh_output(output, [features_folder, ROOT / "local_data/history"])
        from pferi.spatial_risk_training import run_spatial_risk_fits

        saved = run_spatial_risk_fits(features_folder, output, script)
        print(json.dumps(_summary(saved, output), indent=2, sort_keys=True, allow_nan=False))
        return 0 if saved["status"] == "COMPLETED" else 1

    if args.report_worker:
        from pferi.spatial_risk_training import spatial_risk_comparison_report

        saved = spatial_risk_comparison_report(args.run)
        print(json.dumps(_summary(saved, args.run), indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.run.is_symlink():
        raise ValueError("comparison report input may not be a symlink")
    run_folder = _path(args.run, must_exist=True)
    if not run_folder.is_dir():
        raise ValueError("comparison report input must be a regular run directory")
    return _command(script, ["report", "--run", str(run_folder), "--report-worker"],
                    60, stage="report")


if __name__ == "__main__":
    raise SystemExit(main())
