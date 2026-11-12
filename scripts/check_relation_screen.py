"""Prepare, run, or replay the fixed score-anchored relation screen."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
THREAD_LIMITS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _set_thread_limits() -> None:
    for name in THREAD_LIMITS:
        os.environ[name] = "1"


def _summary(value: dict, folder: Path | None = None) -> dict:
    fields = (
        "schema_version", "stage", "status", "assessment", "producer_kind",
        "synthetic_fixture", "fit_pair_count", "check_pair_count", "fold", "arm", "error",
    )
    result = {key: value[key] for key in fields if key in value}
    if isinstance(value.get("fit_results"), list):
        result["fit_completed_count"] = sum(item.get("status") == "COMPLETED"
                                             for item in value["fit_results"])
    if folder is not None:
        report = Path(folder) / "report.json"
        result["report_path"] = str(report) if report.is_file() else None
    return result


def _incomplete_receipt(output: Path, stage: str, error_type: str, message: str,
                        *, plan_folder: Path | None = None) -> None:
    """Record an interrupted worker without replacing any existing run."""
    output = Path(output).absolute()
    run_path = output / "run.json"
    if run_path.is_file():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run.update(
            status="INCOMPLETE",
            failure_stage=stage,
            error={"type": error_type, "message": message},
        )
        from pferi.relation_screen_run import _write_json

        _write_json(run_path, run, extra=output, replace=True, resource_gate=False)
        return
    if output.exists() or stage != "fit":
        return
    protected = [Path(plan_folder).resolve(strict=True)] if plan_folder is not None else []
    if plan_folder is not None:
        plan = json.loads((Path(plan_folder) / "plan.json").read_text(encoding="utf-8"))
        protected.extend(Path(value).resolve() for value in plan.get("protected_paths", []))
    target = output.resolve()
    if any(target == path or target in path.parents or path in target.parents for path in protected):
        return
    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema_version": "pferi.relation_screen_run.1",
        "pipeline_version": "pferi.relation_screen_run.1",
        "stage": "fit",
        "status": "INCOMPLETE",
        "failure_stage": stage,
        "error": {"type": error_type, "message": message},
        "fit_results": [],
    }
    run_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _command(script: Path, args: list[str], seconds: int, *, stage: str,
             output: Path | None = None, plan_folder: Path | None = None) -> int:
    _set_thread_limits()
    process = subprocess.Popen(
        [sys.executable, str(script), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=os.environ.copy(), start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=seconds)
    except subprocess.TimeoutExpired as error:
        _kill_process_group(process)
        stdout, stderr = process.communicate()
        stdout = stdout or error.output
        stderr = stderr or error.stderr
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        if stdout:
            print(stdout, end="")
        if stderr:
            print(stderr, end="", file=sys.stderr)
        if output is not None:
            _incomplete_receipt(
                output, stage, "TimeoutError", f"{stage} worker exceeded {seconds} seconds",
                plan_folder=plan_folder,
            )
        print(json.dumps({
            "stage": stage,
            "status": "INCOMPLETE",
            "error": {"type": "TimeoutError", "message": f"worker exceeded {seconds} seconds"},
        }, indent=2, sort_keys=True), file=sys.stderr)
        return 124
    except KeyboardInterrupt as error:
        _kill_process_group(process)
        stdout, stderr = process.communicate()
        if not stdout:
            stdout = getattr(error, "output", None)
        if not stderr:
            stderr = getattr(error, "stderr", None)
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        if stdout:
            print(stdout, end="")
        if stderr:
            print(stderr, end="", file=sys.stderr)
        message = f"{stage} worker interrupted by KeyboardInterrupt"
        if str(error):
            message += f": {error}"
        if output is not None:
            _incomplete_receipt(
                output, stage, "KeyboardInterrupt", message, plan_folder=plan_folder,
            )
        print(json.dumps({
            "stage": stage,
            "status": "INCOMPLETE",
            "error": {"type": "KeyboardInterrupt", "message": message},
        }, indent=2, sort_keys=True), file=sys.stderr)
        raise
    if stdout:
        print(stdout, end="")
    if stderr:
        print(stderr, end="", file=sys.stderr)
    return process.returncode


def _kill_process_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="make a source-bound FIT-only plan without fitting")
    prepare.add_argument("--features", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--plan-worker", action="store_true", help=argparse.SUPPRESS)

    run = commands.add_parser("run", help="run the fixed sixteen-fold/arm sequence once")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--fold", type=int, choices=range(4), help=argparse.SUPPRESS)
    run.add_argument("--arm", choices=("S", "C", "G", "R"), help=argparse.SUPPRESS)
    run.add_argument("--preflight-worker", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--fit-parent", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--fit-child", action="store_true", help=argparse.SUPPRESS)

    report = commands.add_parser("report", help="replay checked metrics from saved check logits")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--report-worker", action="store_true", help=argparse.SUPPRESS)
    report.add_argument("--finalize", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    _set_thread_limits()
    script = Path(__file__).resolve()

    if args.command == "prepare":
        if args.plan_worker:
            from pferi.relation_screen_run import prepare_relation_screen

            result = prepare_relation_screen(args.features, args.output)
            print(json.dumps(_summary(result, args.output), indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"relation screen plan output already exists: {args.output}")
        return _command(
            script, ["prepare", "--features", str(args.features.resolve(strict=True)),
                     "--output", str(args.output.absolute()), "--plan-worker"],
            60, stage="prepare", output=args.output,
        )

    if args.command == "run":
        if args.preflight_worker:
            if args.fold is not None or args.arm is not None or args.fit_parent or args.fit_child:
                raise ValueError("preflight mode accepts only a bound plan")
            from pferi.relation_screen_run import inspect_relation_screen_plan

            result = inspect_relation_screen_plan(args.plan)
            print(json.dumps(_summary(result), indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.fit_child:
            if args.fold is None or args.arm is None:
                raise ValueError("fit child requires --fold and --arm")
            from pferi.relation_screen_run import fit_relation_screen_child

            result = fit_relation_screen_child(args.plan, args.output, args.fold, args.arm)
            print(json.dumps(_summary(result), indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.fit_parent:
            if args.fold is not None or args.arm is not None:
                raise ValueError("fold and arm are reserved for single-fit children")
            from pferi.relation_screen_run import fit_relation_screen

            result = fit_relation_screen(args.plan, args.output)
            print(json.dumps(_summary(result, args.output), indent=2, sort_keys=True, allow_nan=False))
            return 0 if result["status"] == "COMPLETED" else 1
        if args.fold is not None or args.arm is not None:
            raise ValueError("fold and arm require the hidden fit-child mode")
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"relation screen run output already exists: {args.output}")
        plan_folder = args.plan.resolve(strict=True)
        return _command(
            script, ["run", "--plan", str(plan_folder), "--output", str(args.output.absolute()),
                     "--fit-parent"],
            900, stage="fit", output=args.output, plan_folder=plan_folder,
        )

    if args.report_worker:
        from pferi.relation_screen_run import relation_screen_report

        result = relation_screen_report(args.run, finalize=args.finalize)
        print(json.dumps(_summary(result, args.run), indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.run.is_symlink():
        raise ValueError("relation screen report input may not be a symlink")
    run_folder = args.run.resolve(strict=True)
    if not run_folder.is_dir():
        raise ValueError("relation screen report input must be a regular run directory")
    return _command(
        script, ["report", "--run", str(run_folder), "--report-worker"],
        60, stage="report",
    )


if __name__ == "__main__":
    raise SystemExit(main())
