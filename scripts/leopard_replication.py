"""Flank-shortcut replication on Leopard ID 2022 (docs/prd.md, "Flank shortcut").

plan     model-free: frozen pair design from the COCO annotations
extract  owner-local: pinned MiewID features of the planned annotation boxes
score    model-free: cosine scores and the flank-shortcut report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import leopard_replication, matcher  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402

OUTPUT_DIR = ROOT / "outputs/m2/leopard_replication"
DEFAULT_CACHE = ROOT / "local_data/huggingface/hub"
PLAN_SCHEMA = "pferi.leopard_replication_plan.1"
REPORT_SCHEMA = "pferi.leopard_replication_report.1"
BATCH = 16


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _provenance(inputs: dict[str, Path]) -> dict:
    return {
        "git_commit": _git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {name: {"path": str(path.resolve()), "sha256": _sha256(path)} for name, path in inputs.items()},
        "source_sha256": {name: _sha256(ROOT / name) for name in (
            "src/pferi/leopard_replication.py", "src/pferi/flank_shortcut.py", "scripts/leopard_replication.py")},
    }


def _refuse_existing(parser, path: Path) -> None:
    if os.path.lexists(path):
        parser.error(f"refusing to overwrite existing output: {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan")
    plan_parser.add_argument("--annotations", type=Path, required=True, help="Leopard ID 2022 COCO JSON")
    plan_parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "plan.json")
    extract_parser = commands.add_parser("extract")
    extract_parser.add_argument("--plan", type=Path, default=OUTPUT_DIR / "plan.json")
    extract_parser.add_argument("--images", type=Path, required=True, help="folder the COCO file_name values are relative to")
    extract_parser.add_argument("--model-cache", type=Path, default=DEFAULT_CACHE)
    extract_parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "features.npz")
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--plan", type=Path, default=OUTPUT_DIR / "plan.json")
    score_parser.add_argument("--features", type=Path, default=OUTPUT_DIR / "features.npz")
    score_parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "report.json")
    control_parser = commands.add_parser(
        "control", help="descriptive recognition control added after the result: same-flank pairs of one leopard")
    control_parser.add_argument("--plan", type=Path, default=OUTPUT_DIR / "plan.json")
    control_parser.add_argument("--features", type=Path, default=OUTPUT_DIR / "features.npz")
    control_parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "control_report.json")
    args = parser.parse_args(argv)
    _refuse_existing(parser, args.output)

    if args.command == "plan":
        records, counts = leopard_replication.lateral_annotations(json.loads(args.annotations.read_bytes()))
        pairs = leopard_replication.build_pairs(records)
        used = {pair[key] for pair in pairs for key in ("image_a", "image_b")}
        plan = {"schema_version": PLAN_SCHEMA, "seed": leopard_replication.SEED,
                "same_identity_cap": leopard_replication.SAME_IDENTITY_CAP, "counts": counts,
                "annotations": [record for record in records if record["annotation_id"] in used],
                "pairs": pairs, "provenance": _provenance({"annotations": args.annotations})}
        _atomic_write_json(plan, args.output)
        print(json.dumps({"counts": counts, "pairs": len(pairs), "annotations_to_extract": len(used)}, indent=2))
        return 0

    if args.command == "extract":
        from PIL import Image

        plan = json.loads(args.plan.read_bytes())
        records = plan["annotations"]
        models = matcher.load_miewid_model(args.model_cache)
        rows, started = [], time.monotonic()
        for start in range(0, len(records), BATCH):
            crops = []
            for record in records[start:start + BATCH]:
                with Image.open(args.images / record["file_name"]) as source:
                    crops.append(leopard_replication.crop_box(source.convert("RGB"), record["bbox"]))
            rows.append(np.asarray(matcher.extract_miewid_features(models, crops), dtype=np.float32))
            done = min(start + BATCH, len(records))
            print(f"{done}/{len(records)} annotations, {time.monotonic() - started:.0f} s", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, annotation_ids=np.array([record["annotation_id"] for record in records]),
                 miewid=np.concatenate(rows), model_revision=np.array(matcher.MIEWID_MODEL_REVISION))
        print(json.dumps({"features": str(args.output), "annotations": len(records)}, indent=2))
        return 0

    plan = json.loads(args.plan.read_bytes())
    with np.load(args.features, allow_pickle=False) as stored:
        features = dict(zip(stored["annotation_ids"].tolist(), stored["miewid"].astype(np.float64)))
        revision = str(stored["model_revision"])
    if revision != matcher.MIEWID_MODEL_REVISION:
        parser.error(f"features come from MiewID revision {revision}, not the pinned one")
    if args.command == "control":
        from pferi.melops_replication import control_pairs

        plan = dict(plan, pairs=plan["pairs"] + control_pairs(plan["annotations"], separate="image_id"))
    result = leopard_replication.score_and_summarise(plan, features)
    report = {"schema_version": REPORT_SCHEMA, "counts": plan["counts"], "result": result,
              "provenance": _provenance({"plan": args.plan, "features": args.features})}
    _atomic_write_json(report, args.output)
    print(json.dumps({"point": result["point"], "interval_95": result["interval_95"],
                      "identities": result["identities"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
