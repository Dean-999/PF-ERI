#!/usr/bin/env python3
"""Run or replay the elected saved-array correspondence batch profile."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial-run", type=Path)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path, help="replay a saved run without solver or model")
    parser.add_argument("--declared-hostname")
    parser.add_argument("--declared-processor")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def _summary(report, folder):
    return {
        "status": report.get("status"), "disposition": report.get("disposition"),
        "pair_id": report.get("pair_id"), "counts": report.get("counts"),
        "report_path": str(Path(folder) / "report.json") if Path(folder, "report.json").is_file() else None,
    }


def _output_path(output, spatial_run, targets):
    from pferi import risk_preparation

    default = ROOT / "outputs/m2/correspondence_batch_profile"
    result = Path(output).expanduser() if output is not None else default
    result = result.absolute()
    m2 = (ROOT / "outputs/m2").resolve()
    if m2 in result.resolve(strict=False).parents and result != default:
        raise ValueError("only the elected correspondence_batch_profile folder is allowed under outputs/m2")
    protected = [Path(spatial_run).absolute(), Path(targets).absolute(),
                 ROOT / "local_data", ROOT / "outputs/m2/correspondence_profile"]
    return risk_preparation._check_output(result, protected)


def main(argv=None):
    parent_started = time.perf_counter()
    args = _parser().parse_args(argv)
    import_started = time.perf_counter()
    from pferi import correspondence_batch_profile as profile
    import_seconds = time.perf_counter() - import_started

    if args.report is not None:
        if any((args.spatial_run, args.targets, args.output, args.declared_hostname,
                args.declared_processor, args.worker)):
            _parser().error("--report accepts no profile inputs")
        report = profile.inspect_correspondence_batch_profile(args.report)
        print(json.dumps(_summary(report, args.report), indent=2, sort_keys=True))
        return 0

    if args.spatial_run is None or args.targets is None or not args.declared_hostname or not args.declared_processor:
        _parser().error("profiling requires --spatial-run, --targets, --declared-hostname and --declared-processor")
    output = _output_path(args.output, args.spatial_run, args.targets)
    protected = [args.spatial_run.absolute(), args.targets.absolute(), ROOT / "local_data",
                 ROOT / "outputs/m2/correspondence_profile"]
    if args.worker:
        try:
            report = profile.write_correspondence_batch_profile(
                args.spatial_run, args.targets, output,
                declared_hostname=args.declared_hostname,
                declared_processor=args.declared_processor,
                import_seconds=import_seconds,
            )
        except Exception as error:
            print(json.dumps({"type": type(error).__name__, "message": str(error)}), file=sys.stderr)
            return 1
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return 0

    child_env = os.environ.copy()
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--spatial-run", str(args.spatial_run), "--targets", str(args.targets),
        "--output", str(output), "--declared-hostname", args.declared_hostname,
        "--declared-processor", args.declared_processor, "--worker",
    ]
    child_started = time.monotonic()
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, env=child_env,
            timeout=profile.TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired:
        worker_wall = time.monotonic() - child_started
        report = profile.make_timeout_receipt(
            output, wall_seconds=worker_wall,
            declared_hostname=args.declared_hostname,
            declared_processor=args.declared_processor,
            import_seconds=import_seconds, parent_started=parent_started,
            protected_paths=protected,
        )
        print(json.dumps(_summary(report, output), indent=2, sort_keys=True))
        return 124

    worker_wall = time.monotonic() - child_started
    if completed.returncode != 0:
        try:
            failure = json.loads(completed.stderr.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            failure = {"type": "WorkerExitError", "message": completed.stderr[-2000:]}
        report = profile.record_worker_exit(
            output, wall_seconds=worker_wall, returncode=completed.returncode,
            error_type=failure.get("type", "WorkerExitError"),
            error_message=failure.get("message"),
            declared_hostname=args.declared_hostname,
            declared_processor=args.declared_processor,
            import_seconds=import_seconds, parent_started=parent_started,
            protected_paths=protected,
        )
        print(json.dumps(_summary(report, output), indent=2, sort_keys=True))
        return completed.returncode or 1

    try:
        worker_report = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as error:
        raise RuntimeError("successful worker did not return its report receipt") from error
    report = profile.complete_parent_receipt(
        output, wall_seconds=worker_wall,
        import_seconds=worker_report.get("timing", {}).get("import_seconds", 0.0),
        parent_started=parent_started,
    )
    print(json.dumps(_summary(report, output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
