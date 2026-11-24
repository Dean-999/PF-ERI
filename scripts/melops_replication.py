"""Flank-shortcut replication on Melops corkwing wrasse (docs/prd.md, "Flank shortcut").

sheet    model-free: precondition sheet of 12 individuals, left and right head side by side
plan     model-free: frozen pair design from the metadata table
extract  owner-local: pinned MiewID features of the planned head crops
score    model-free: cosine scores and the flank-shortcut report
"""

from __future__ import annotations

import argparse
import csv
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

from pferi import leopard_replication, matcher, melops_replication  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402

DATA = ROOT / "local_data/external/melops"
OUTPUT_DIR = ROOT / "outputs/m2/melops_replication"
DEFAULT_CACHE = ROOT / "local_data/huggingface/hub"
PLAN_SCHEMA = "pferi.melops_replication_plan.1"
REPORT_SCHEMA = "pferi.melops_replication_report.1"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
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
            "src/pferi/melops_replication.py", "src/pferi/leopard_replication.py", "src/pferi/flank_shortcut.py",
            "scripts/melops_replication.py")},
    }


def _records(metadata: Path) -> list[dict]:
    with metadata.open(encoding="utf-8", newline="") as handle:
        return melops_replication.eligible_records(csv.DictReader(handle, delimiter="\t"))


def _image_index(images: Path) -> dict[str, Path]:
    """Image path by file stem; a stem found twice is an error."""
    index: dict[str, Path] = {}
    for path in images.rglob("*"):
        if path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith("."):
            if path.stem in index:
                raise ValueError(f"image stem {path.stem!r} occurs twice: {index[path.stem]} and {path}")
            index[path.stem] = path
    return index


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, default in (("sheet", "sheet.jpg"), ("plan", "plan.json"), ("extract", "features.npz"),
                          ("score", "report.json")):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, default=OUTPUT_DIR / default)
        if name in ("sheet", "plan"):
            sub.add_argument("--metadata", type=Path, default=DATA / "Melops_metadata.txt")
        if name in ("sheet", "extract"):
            sub.add_argument("--images", type=Path, default=DATA, help="folder holding the extracted head crops")
        if name in ("extract", "score"):
            sub.add_argument("--plan", type=Path, default=OUTPUT_DIR / "plan.json")
        if name == "extract":
            sub.add_argument("--model-cache", type=Path, default=DEFAULT_CACHE)
        if name == "score":
            sub.add_argument("--features", type=Path, default=OUTPUT_DIR / "features.npz")
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        parser.error(f"refusing to overwrite existing output: {args.output}")

    from PIL import Image

    if args.command == "sheet":
        index = _image_index(args.images)
        draw = melops_replication.sheet_draw(_records(args.metadata))
        tile = 320
        sheet = Image.new("RGB", (2 * tile + 10, len(draw) * (tile + 10)), "white")
        for row, pair in enumerate(draw):
            for column, image_id in enumerate(pair):
                with Image.open(index[image_id]) as source:
                    crop = source.convert("RGB")
                crop.thumbnail((tile, tile))
                sheet.paste(crop, (column * (tile + 10), row * (tile + 10)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.output, quality=90)
        print(json.dumps({"sheet": str(args.output), "rows_left_then_right": draw}, indent=2))
        return 0

    if args.command == "plan":
        records = _records(args.metadata)
        pairs = melops_replication.melops_pairs(records)
        used = {pair[key] for pair in pairs for key in ("image_a", "image_b")}
        plan = {"schema_version": PLAN_SCHEMA, "seed": leopard_replication.SEED,
                "same_identity_cap": leopard_replication.SAME_IDENTITY_CAP,
                "counts": {"eligible_images": len(records), "individuals": len({r["identity"] for r in records})},
                "annotations": [record for record in records if record["annotation_id"] in used],
                "pairs": pairs, "provenance": _provenance({"metadata": args.metadata})}
        _atomic_write_json(plan, args.output)
        print(json.dumps({"counts": plan["counts"], "pairs": len(pairs), "images_to_extract": len(used)}, indent=2))
        return 0

    plan = json.loads(args.plan.read_bytes())
    if args.command == "extract":
        index = _image_index(args.images)
        records = plan["annotations"]
        missing = [record["annotation_id"] for record in records if record["annotation_id"] not in index]
        if missing:
            parser.error(f"{len(missing)} planned images not found, for example {missing[:3]}")
        models = matcher.load_miewid_model(args.model_cache)
        rows, started = [], time.monotonic()
        for start in range(0, len(records), BATCH):
            crops = []
            for record in records[start:start + BATCH]:
                with Image.open(index[record["annotation_id"]]) as source:
                    crops.append(source.convert("RGB"))
            rows.append(np.asarray(matcher.extract_miewid_features(models, crops), dtype=np.float32))
            print(f"{min(start + BATCH, len(records))}/{len(records)} images, {time.monotonic() - started:.0f} s",
                  flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, annotation_ids=np.array([record["annotation_id"] for record in records]),
                 miewid=np.concatenate(rows), model_revision=np.array(matcher.MIEWID_MODEL_REVISION))
        print(json.dumps({"features": str(args.output), "images": len(records)}, indent=2))
        return 0

    with np.load(args.features, allow_pickle=False) as stored:
        features = dict(zip(stored["annotation_ids"].tolist(), stored["miewid"].astype(np.float64)))
        revision = str(stored["model_revision"])
    if revision != matcher.MIEWID_MODEL_REVISION:
        parser.error(f"features come from MiewID revision {revision}, not the pinned one")
    result = leopard_replication.score_and_summarise(plan, features)
    report = {"schema_version": REPORT_SCHEMA, "counts": plan["counts"], "result": result,
              "provenance": _provenance({"plan": args.plan, "features": args.features})}
    _atomic_write_json(report, args.output)
    print(json.dumps({"point": result["point"], "interval_95": result["interval_95"],
                      "identities": result["identities"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
