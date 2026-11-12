"""Evaluate the elected confidence ranking without changing the saved predictions."""

import json
import os
import signal
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from pferi import saved_point_selection
from pferi.data import saved_point_selector as selector
from pferi.data.core import sha256_file
from pferi.data.saved_point_comparison import digest

OUTPUT = Path("outputs/m2/saved_point_selector/report.json")


def _deadline(_signum, _frame):
    raise TimeoutError("saved-point selector exceeded its 120-second budget")


def main():
    if OUTPUT.exists():
        raise SystemExit(f"refusing to overwrite {OUTPUT}")
    started = time.monotonic()
    inputs = {}
    signal.signal(signal.SIGALRM, _deadline)
    signal.setitimer(signal.ITIMER_REAL, selector.CONFIG["wall_seconds"])
    try:
        report = selector.compare(selector.POINT_REPORT, inputs)
    except (ArithmeticError, KeyError, OSError, ValueError) as error:
        report = {"status": "INCONCLUSIVE", "error": {"type": type(error).__name__, "detail": str(error)}}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    report.update(
        schema_version="pferi.saved_point_selector_report.1", pipeline_version="saved_point_selector_1",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic() - started,
        config=selector.CONFIG, config_sha256=digest(selector.CONFIG),
        input_manifest=inputs, input_manifest_sha256=digest(inputs),
        implementation_sha256={str(p): sha256_file(p) for p in map(
            Path, (__file__, selector.__file__, saved_point_selection.__file__))},
        model_calls=0, lp_calls=0, fit_calls=0, assessor_calls=0,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=OUTPUT.parent, delete=False, encoding="utf-8") as f:
        temp = Path(f.name)
        try:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.close()
            os.link(temp, OUTPUT)
        finally:
            temp.unlink()
    print(json.dumps({k: v for k, v in report.items() if k in (
        "status", "error", "elapsed_seconds", "gate")}, indent=2))
    if report["status"] == "INCONCLUSIVE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
