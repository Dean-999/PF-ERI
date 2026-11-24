"""Compute the flank-shortcut statistic on the FIT and TUNE main pairs (docs/prd.md, "Flank shortcut").

FIT uses out-of-fold S1 predictions and TUNE the adopted S1 predictions, as in Q2. HOLDOUT is not analysed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import flank_shortcut  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402

DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_OUTPUT = ROOT / "outputs/m2/flank_shortcut/report.json"
REPORT_SCHEMA = "pferi.flank_shortcut_report.1"
METHOD_VERSION = "pferi.flank_shortcut_method.1"
ROLES = ("FIT", "TUNE")


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        parser.error(f"refusing to overwrite existing report: {args.output}")

    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    documents = {name: json.loads(content) for name, content in raw.items()}
    sources = {"FIT": documents["out_of_fold"], "TUNE": documents["predictions"]}

    roles = {}
    for role in ROLES:
        pairs = [pair for pair in documents["scores"]["pairs"] if pair["role"] == role]
        predictions = {record["image_id"]: record for record in sources[role]["predictions"]}
        roles[role] = flank_shortcut.flank_shortcut(pairs, predictions)

    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    report = {
        "schema_version": REPORT_SCHEMA,
        "method_version": METHOD_VERSION,
        "roles": roles,
        "provenance": {
            "git_commit": _git("rev-parse", "HEAD").strip(),
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "input_manifest_sha256": _digest(inputs),
            "inputs": inputs,
            "source_sha256": {
                "src/pferi/flank_shortcut.py": hashlib.sha256(Path(flank_shortcut.__file__).read_bytes()).hexdigest(),
                "scripts/flank_shortcut.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        },
    }
    _atomic_write_json(report, args.output)
    print(json.dumps({role: {"point": result["point"], "interval_95": result["interval_95"],
                             "identities": result["identities"]} for role, result in roles.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
