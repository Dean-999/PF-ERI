"""Time, extract, and evaluate the frozen MegaDescriptor replication."""

import argparse
import fcntl
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import pair_scoring, q2_gate, second_matcher, side_estimator  # noqa: E402
from pferi.data.core import image_id, sha256_file  # noqa: E402
from pferi.data.image_attributes import _read_provider  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402

DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/second_matcher"
PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
PROVIDER = ROOT / "local_data/czechlynx/czechlynx_real.csv"
S1_PATHS = {
    "FIT": ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json",
    "TUNE": ROOT / "outputs/m2/side_estimator/predictions.json",
}
EXPECTED_IMAGES = 5252
TIMING_IMAGES = 200
TIMING_SEED = 20261115
REPORT_SOURCES = (
    "scripts/second_matcher.py", "src/pferi/second_matcher.py", "src/pferi/pair_scoring.py",
    "src/pferi/flank_shortcut.py", "src/pferi/p1_check.py", "src/pferi/side_estimator.py",
)


def _population():
    plan = pair_scoring._read_json(PLAN)
    scores = pair_scoring._read_json(SCORES)
    q2_gate._check_provenance(plan, scores)
    pairs = [pair for pair in scores["pairs"] if pair["role"] in second_matcher.ROLES]
    planned = [pair for pair in plan["pairs"] if pair["role"] in second_matcher.ROLES]
    cached_rows = [{key: value for key, value in pair.items() if key != "score"} for pair in pairs]
    if cached_rows != planned:
        raise ValueError("cached MiewID development pairs differ from the bound pair plan")
    image_ids = sorted({pair[key] for pair in pairs for key in ("image_a", "image_b")})
    if len(image_ids) != EXPECTED_IMAGES or not set(image_ids) <= plan["images"].keys():
        raise ValueError(f"expected {EXPECTED_IMAGES} planned development endpoints, found {len(image_ids)}")
    inputs = {"plan": pair_scoring._binding(PLAN), "miewid_scores": pair_scoring._binding(SCORES)}
    digest = pair_scoring._canonical_sha256({name: binding["sha256"] for name, binding in inputs.items()})
    return plan, pairs, image_ids, inputs, digest


def _timing(plan, image_ids, folder, inputs_sha256):
    sample = random.Random(TIMING_SEED).sample(image_ids, TIMING_IMAGES)
    second_matcher.extract_images(plan, sample, folder, inputs_sha256)
    embeddings, failures, model, records = second_matcher.load_shards(folder, sample, inputs_sha256)
    seconds = sum(record["timings"]["wall_seconds"] for record in records)
    dimension = next(iter(embeddings.values())).size if embeddings else None
    report = {
        "schema_version": "pferi.second_matcher_timing.1",
        "pipeline_version": second_matcher.PIPELINE_VERSION,
        "generated_at_utc": pair_scoring._timestamp(),
        "inputs_sha256": inputs_sha256,
        "model_provenance": model,
        "seed": TIMING_SEED,
        "sample_image_ids": sample,
        "images_embedded": len(embeddings),
        "failed_images": failures,
        "extraction_seconds": seconds,
        "seconds_per_image": seconds / len(sample),
        "peak_rss_bytes": pair_scoring._peak_rss_bytes(),
        "embedding_dimension": dimension,
        "projected_hours": seconds / len(sample) * len(image_ids) / 3600,
    }
    _atomic_write_json(report, folder / "timing.json")
    print(f"{report['seconds_per_image']:.3f} s/image | peak RSS {report['peak_rss_bytes'] / 2**20:.1f} MiB | "
          f"dimension {dimension} | projected {report['projected_hours']:.2f} h for {len(image_ids):,} images | "
          f"{len(failures)} failures")


def _decompose(plan, pairs, image_ids, inputs, inputs_sha256, folder):
    features = folder / "features"
    embeddings, failures, model, records = second_matcher.load_shards(features, image_ids, inputs_sha256)
    inputs["provider"] = pair_scoring._binding(PROVIDER)
    if inputs["provider"]["sha256"] != plan["inputs"]["metadata_csv"]["sha256"]:
        raise ValueError("provider table differs from the metadata table bound by the pair plan")

    selected = set(image_ids)
    pose_sides = {}
    for row in _read_provider(PROVIDER):
        name = image_id(row["path"])
        if name in selected:
            side = side_estimator.pose_side(side_estimator.parse_pose(row["pose"]))
            if side is not None:
                pose_sides[name] = side

    predictions = {}
    for role, path in S1_PATHS.items():
        inputs[f"s1_{role}"] = pair_scoring._binding(path)
        predictions[role] = {row["image_id"]: row for row in pair_scoring._read_json(path)["predictions"]}
    inputs["feature_shards"] = [
        {"features": {"path": str(data), "sha256": record["features_sha256"]},
         "completion_record": pair_scoring._binding(completion)}
        for record in records
        for data, completion in [second_matcher.shard_paths(features, record["shard_index"])]
    ]

    analyses, counts = second_matcher.decompose(pairs, embeddings, failures, predictions, pose_sides)
    report = {
        "schema_version": "pferi.second_matcher_report.1",
        "pipeline_version": second_matcher.PIPELINE_VERSION,
        "images": {"planned": len(image_ids), "embedded": len(embeddings), "failed": len(failures),
                   "with_skeleton_side": len(pose_sides)},
        "failed_images": failures,
        "pair_counts": counts,
        "analyses": analyses,
        "provenance": {
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "generated_at_utc": pair_scoring._timestamp(),
            "input_manifest_sha256": pair_scoring._canonical_sha256(inputs),
            "inputs": inputs,
            "extraction_inputs_sha256": inputs_sha256,
            "config_sha256": model["snapshot_sha256"]["config.json"],
            "implementation_sha256": {path: sha256_file(ROOT / path) for path in REPORT_SOURCES},
            "model": model,
        },
    }
    _atomic_write_json(report, folder / "report.json")
    _print_summary(analyses, counts)


def _print_summary(analyses, counts):
    def statistic(entry):
        interval = entry["interval_95"]
        bounds = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval is not None else "[unavailable]"
        return f"{entry['point']:.3f} {bounds}"

    total = counts["FIT_and_TUNE"]
    print(f"Scored {total['scored']:,}/{total['planned']:,} pairs "
          f"({total['failed_endpoint']:,} excluded for a failed endpoint)")
    print(f"{'Population':<18} {'Matcher':<15} {'Pairs':>6}  {'P(DS > DO)':<24} {'P(SS > DS)':<24} Outcome")
    for population, matchers in analyses.items():
        for name, result in matchers.items():
            bonus = statistic(result["rank"]["flank_among_strangers"])
            control = statistic(result["rank"]["recognition_control"])
            print(f"{population:<18} {name:<15} {sum(result['pairs'].values()):>6,}  "
                  f"{bonus:<24} {control:<24} {result['outcome']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("timing", "extract", "decompose"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    directory = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        timing = folder / "timing"
        if args.command == "timing" and timing.exists() and any(timing.iterdir()):
            parser.error(f"refusing to overwrite a nonempty timing folder: {timing}")
        if args.command == "decompose" and os.path.lexists(folder / "report.json"):
            parser.error(f"refusing to overwrite existing report: {folder / 'report.json'}")
        plan, pairs, image_ids, inputs, digest = _population()
        if args.command == "timing":
            _timing(plan, image_ids, timing, digest)
        elif args.command == "extract":
            second_matcher.extract_images(plan, image_ids, folder / "features", digest)
        else:
            _decompose(plan, pairs, image_ids, inputs, digest, folder)
    finally:
        os.close(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
