"""Run the P1 discriminability check on the frozen pair targets and first-pass human image-attribute labels."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from pferi.data.core import sha256_file
from pferi.data.image_attributes import _read_provider
from pferi.io import _atomic_write_json
from pferi.p1_check import provider_identity_map, run_p1_check, validate_targets


ROOT = Path(__file__).resolve().parents[1]
TARGETS_PATH = ROOT / "outputs/m2/risk_preparation/targets/targets.json"
PROVIDER_PATH = ROOT / "local_data/czechlynx/czechlynx_real.csv"
DEFAULT_OUTPUT = ROOT / "outputs/m2/p1_check/report.json"


def _git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
    parser.add_argument("--labels", type=Path, required=True, help="labels.json from image-attributes-collect")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite existing report: {args.output}")

    targets_bytes = args.targets.read_bytes()
    labels_bytes = args.labels.read_bytes()
    targets = json.loads(targets_bytes)
    labels = json.loads(labels_bytes)
    pairs = validate_targets(targets)
    image_ids = {pair["image_a"] for pair in pairs} | {pair["image_b"] for pair in pairs}
    identities = provider_identity_map(_read_provider(PROVIDER_PATH), image_ids)
    report = run_p1_check(targets, labels, identities.__getitem__)
    report["provenance"] = {
        "inputs": {
            "targets": {"path": str(args.targets.resolve()), "sha256": hashlib.sha256(targets_bytes).hexdigest()},
            "labels": {"path": str(args.labels.resolve()), "sha256": hashlib.sha256(labels_bytes).hexdigest()},
            "identity_source": {"path": str(PROVIDER_PATH), "sha256": sha256_file(PROVIDER_PATH)},
        },
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _atomic_write_json(report, args.output)

    decision = report["decision"]
    unweighted = report["d"]["unweighted"]
    weighted = report["d"]["design_weighted"]
    print(json.dumps({
        "report": str(args.output.resolve()),
        "decision": decision["status"],
        "pairs": report["pairs"],
        "categories": {name: {key: report["categories"][name][key] for key in ("pairs", "auc")}
                       for name in ("SAME_FLANK", "OPPOSITE_FLANK", "LIMITED")},
        "D_unweighted": {"observed": unweighted["observed"], "bootstrap": unweighted["bootstrap"]},
        "D_design_weighted": {"observed": weighted["observed"], "bootstrap": weighted["bootstrap"]},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
