"""Prepare, run, or replay the bounded global-risk diagnostic."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"risk training metadata must be a JSON object: {path}")
    return value


def _input_path(value: str) -> Path:
    path = Path(value)
    return path.resolve(strict=True) if path.is_absolute() else (ROOT / path).resolve(strict=True)


def _protected_inputs(args) -> list[Path]:
    protected = [ROOT / "local_data/history"]
    if args.command == "prepare":
        config = _read_json(args.config.resolve(strict=True))
        protected.extend(_input_path(config[key]) for key in ("score_folder", "target_folder"))
    elif args.command == "run":
        plan_folder = args.plan.resolve(strict=True)
        plan = _read_json(plan_folder / "plan.json")
        protected.extend((plan_folder, Path(plan["score_folder"]), Path(plan["target_folder"])))
    return protected


def _check_fresh_output(output: Path, protected: list[Path]) -> None:
    output = output.absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"risk training output folder already exists: {output}")
    resolved = output.resolve()
    for item in protected:
        item = item.resolve()
        if resolved == item or item in resolved.parents:
            raise ValueError(f"risk training output may not be inside protected input tree {item}")


def _command_seconds(args) -> int:
    if args.command != "run":
        return 60
    plan = _read_json(args.plan.resolve(strict=True) / "plan.json")
    seconds = plan.get("config", {}).get("max_seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, int) or not 1 <= seconds <= 240:
        raise ValueError("prepared risk plan max_seconds must be an integer from 1 through 240")
    return seconds


def _summary(report: dict, report_path: Path) -> dict:
    summary = {
        "stage": report.get("stage"),
        "computational_status": report.get("computational_status"),
        "comparative_disposition": report.get("comparative_disposition", "NOT_EVALUATED"),
        "counts": report.get("counts"),
        "selected_global_model": report.get("selected_global_model"),
        "report_path": str(report_path),
    }
    if report.get("error") is not None:
        summary["error"] = report["error"]
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="bind validated score and target runs without fitting")
    prepare.add_argument("--config", type=Path, default=ROOT / "configs/risk_training.json")
    prepare.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="user-local only: fit the frozen diagnostic candidates")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report", help="verify and replay a saved plan or run without model loading")
    report.add_argument("--run", type=Path, required=True)
    for command in (prepare, run, report):
        command.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if not args.worker:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[name] = "1"
        if args.command != "report":
            _check_fresh_output(args.output, _protected_inputs(args))
        worker_args = list(sys.argv[1:] if argv is None else argv) + ["--worker"]
        command = [sys.executable, str(Path(__file__).resolve()), *worker_args]
        seconds = _command_seconds(args)
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=seconds,
                env=os.environ.copy(),
            )
        except subprocess.TimeoutExpired as error:
            if args.command != "report":
                sys.path.insert(0, str(ROOT / "src"))
                from pferi.risk_training import record_risk_training_timeout

                result = record_risk_training_timeout(args.output, args.command, seconds)
                print(json.dumps(_summary(result, args.output / "report.json"),
                                 indent=2, sort_keys=True, allow_nan=False))
            else:
                print(json.dumps({
                    "stage": "report", "computational_status": "INCOMPLETE",
                    "error": f"report replay exceeded 60 seconds: {error.timeout}s",
                }, indent=2, sort_keys=True), file=sys.stderr)
            return 124
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        return completed.returncode

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from pferi.risk_training import (
        prepare_risk_trial,
        regenerate_risk_trial_report,
        run_risk_trial,
    )

    if args.command == "prepare":
        result = prepare_risk_trial(args.config, args.output)
    elif args.command == "run":
        result = run_risk_trial(args.plan, args.output)
    else:
        result = regenerate_risk_trial_report(args.run)
    report_path = (args.run / "report.json" if args.command == "report"
                   else args.output / "report.json")
    print(json.dumps(_summary(result, report_path), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
