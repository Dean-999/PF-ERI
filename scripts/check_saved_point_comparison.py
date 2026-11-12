"""Compare frozen visual costs with two point-localization controls."""

import argparse
import json
import os
import signal
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from pferi import saved_point_scoring
from pferi.data import saved_point_comparison as comparison
from pferi.data.core import sha256_file


def _deadline(_signum, _frame):
    raise TimeoutError("saved-point comparison exceeded its 120-second budget")


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("outputs/m2/spatial_risk/features"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/m2/saved_point_comparison/report.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    signal.signal(signal.SIGALRM, _deadline)
    signal.setitimer(signal.ITIMER_REAL, comparison.CONFIG["wall_seconds"] - (time.monotonic() - started))
    try:
        result = comparison.compare(args.features.resolve())
    except (ValueError, OSError, KeyError) as error:
        result = {"status": "INCONCLUSIVE", "error": {"type": type(error).__name__, "detail": str(error)}}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    result.update(
        schema_version="pferi.saved_point_comparison_report.1", pipeline_version="saved_point_comparison_1",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        generated_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
        config=comparison.CONFIG, config_sha256=comparison.digest(comparison.CONFIG),
        implementation_sha256={str(p): sha256_file(p) for p in map(
            Path, (__file__, comparison.__file__, saved_point_scoring.__file__))},
        model_calls=0, lp_calls=0, assessor_calls=0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8") as f:
        temp = Path(f.name)
        try:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.close()
            os.link(temp, args.output)
        finally:
            temp.unlink()
    print(json.dumps({k: v for k, v in result.items() if k in (
        "status", "error", "elapsed_seconds", "accounting", "strata")}, indent=2))
    if result["status"] == "INCONCLUSIVE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
