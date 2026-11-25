"""Run Q7's owner-local timing, cache, development, gate, and one-time HOLDOUT steps."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import resource
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts import q3_gate as q3_cli, q5_development as q5_cli  # noqa: E402
from pferi import (  # noqa: E402
    pair_scoring, q1_decomposition, q2_gate, q3_gate, q4_rescoring as q4,
    q5_development as q5, q6_heads as q6, q7_local as q7,
)


DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/q7"
DEFAULT_TIMING = DEFAULT_OUTPUT_DIR / "timing.json"
DEFAULT_TIMING_CACHE = DEFAULT_OUTPUT_DIR / "timing_cache"
DEFAULT_LOCAL_FEATURES = DEFAULT_OUTPUT_DIR / "features/development"
DEFAULT_LOCAL_COUNTS = DEFAULT_OUTPUT_DIR / "pair_counts/development"
DEFAULT_HOLDOUT_FEATURES = DEFAULT_OUTPUT_DIR / "features/holdout"
DEFAULT_HOLDOUT_COUNTS = DEFAULT_OUTPUT_DIR / "pair_counts/holdout"
DEFAULT_REPORT = DEFAULT_OUTPUT_DIR / "report.json"
DEFAULT_GATE = DEFAULT_OUTPUT_DIR / "gate.json"
DEFAULT_HOLDOUT = DEFAULT_OUTPUT_DIR / "holdout.json"

TIMING_SCHEMA = "pferi.q7_local_timing_report.1"
EVALUATION_SCHEMA = "pferi.q7_local_report.1"
GATE_SCHEMA = "pferi.q7_local_gate_report.1"
HOLDOUT_SCHEMA = "pferi.q7_local_holdout_report.1"
DEVELOPMENT_ROLES = {"FIT", "TUNE"}
ALL_ROLES = {"FIT", "TUNE", "HOLDOUT"}
TIMING_SEED = q6.SEED
TIMING_IMAGES = 200
TIMING_PAIRS = 500
HOLDOUT_IDENTITIES = 165
FEATURE_SHARD_SIZE = q7.FEATURE_BATCH_SIZE
PAIR_SHARD_SIZE = q7.PAIR_BATCH_SIZE
CHANNELS = tuple(q7.FEATURE_CHANNELS)


def _read_plan(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    plan = json.loads(raw)
    if not isinstance(plan, dict) or plan.get("schema_version") != pair_scoring.PLAN_SCHEMA:
        raise ValueError(f"plan schema must be {pair_scoring.PLAN_SCHEMA!r}: {path}")
    for key in ("images", "identity_roles", "pairs", "extraction_order", "inputs"):
        if not isinstance(plan.get(key), (dict, list)):
            raise ValueError(f"pair plan lacks a valid {key!r}: {path}")
    return plan, raw


def _role_plan(plan: dict, roles: set[str], pair_ids: set[str] | None = None) -> dict:
    pairs = [pair for pair in plan["pairs"]
             if pair["role"] in roles and (pair_ids is None or pair["pair_id"] in pair_ids)]
    if pair_ids is not None and {pair["pair_id"] for pair in pairs} != pair_ids:
        raise ValueError("requested pair IDs are absent from the pair plan or outside the requested roles")
    for pair in pairs:
        if pair.get("role") not in roles:
            raise ValueError(f"pair {pair.get('pair_id')!r} has an invalid role")
        for end in ("a", "b"):
            image, identity = pair.get(f"image_{end}"), pair.get(f"identity_{end}")
            entry = plan["images"].get(image)
            if (entry is None or entry.get("role") != pair["role"] or entry.get("identity") != identity
                    or plan["identity_roles"].get(identity) != pair["role"]):
                raise ValueError(f"pair {pair.get('pair_id')!r} endpoint {image!r} is outside its plan role")
    image_ids = sorted({pair[key] for pair in pairs for key in ("image_a", "image_b")})
    missing = set(image_ids) - plan["images"].keys()
    if missing:
        raise ValueError(f"pair plan lacks endpoint image records: {sorted(missing)[:10]}")
    return {**plan, "images": {image: plan["images"][image] for image in image_ids},
            "extraction_order": image_ids, "pairs": pairs, "diagnostic_pairs": []}


def _development_plan(plan: dict, pair_ids: set[str] | None = None) -> dict:
    return _role_plan(plan, DEVELOPMENT_ROLES, pair_ids)


def _eligible_pair_ids(data) -> set[str]:
    table = data[-1]
    return set(table.pair_id[table.category == q6.SAME])


def _development_inputs(args, plan: dict | None = None, plan_raw: bytes | None = None):
    data, groups, inputs = q5_cli.load_inputs(args)
    if plan is None or plan_raw is None:
        plan, plan_raw = _read_plan(args.plan)
    if inputs["plan"]["sha256"] != q3_cli._sha256_bytes(plan_raw):
        raise ValueError("development loader read a different pair plan")
    planned = {pair["pair_id"]: pair for pair in plan["pairs"] if pair["role"] in DEVELOPMENT_ROLES}
    scored = {pair["pair_id"]: pair for pair in data[3]}
    if planned.keys() != scored.keys():
        raise ValueError("development scores do not cover the frozen FIT/TUNE main-pair population")
    for pair_id, pair in scored.items():
        row = planned[pair_id]
        fields = ("role", "pair_class", "stratum", "image_a", "image_b", "identity_a", "identity_b")
        if any(pair.get(field) != row.get(field) for field in fields):
            raise ValueError(f"development score metadata differs from pair plan for {pair_id!r}")
    eligible_ids = _eligible_pair_ids(data)
    if not eligible_ids:
        raise ValueError("Q7 has no eligible SAME_FLANK development main pairs")
    local_plan = _development_plan(plan, eligible_ids)
    return data, groups, inputs, plan, plan_raw, local_plan


def _timing_sample(plan: dict, eligible_pair_ids: set[str]) -> tuple[list[str], list[str], int]:
    development = _development_plan(plan, eligible_pair_ids)
    pairs = sorted(development["pairs"], key=lambda pair: pair["pair_id"])
    images = sorted(development["images"])
    if not pairs or not images:
        raise ValueError("Q7 timing needs eligible SAME_FLANK development images and pairs")

    rng = np.random.default_rng(TIMING_SEED)
    image_order = [images[index] for index in rng.permutation(len(images))]
    selected = {image_order[0]}
    adjacent = {image: {} for image in images}
    for pair in pairs:
        first, second = pair["image_a"], pair["image_b"]
        adjacent[first][second] = adjacent[first].get(second, 0) + 1
        adjacent[second][first] = adjacent[second].get(first, 0) + 1
    gains = {image: adjacent[image].get(image_order[0], 0) for image in images if image != image_order[0]}
    while len(selected) < min(TIMING_IMAGES, len(images)):
        best = max(gains.values(), default=0)
        tied = sorted(image for image, gain in gains.items() if gain == best)
        chosen_image = tied[int(rng.integers(len(tied)))]
        selected.add(chosen_image)
        gains.pop(chosen_image)
        for image, count in adjacent[chosen_image].items():
            if image in gains:
                gains[image] += count

    extraction_ids = sorted(selected)
    induced = [pair for pair in pairs if pair["image_a"] in selected and pair["image_b"] in selected]
    rng_pairs = np.random.default_rng(TIMING_SEED + 1)
    candidates = sorted(induced if len(induced) >= min(TIMING_PAIRS, len(pairs)) else pairs,
                        key=lambda pair: pair["pair_id"])
    pair_order = rng_pairs.permutation(len(candidates))
    sample_count = min(TIMING_PAIRS, len(candidates))
    chosen = sorted((candidates[index] for index in pair_order[:sample_count]),
                    key=lambda pair: pair["pair_id"])
    pair_ids = [pair["pair_id"] for pair in chosen]
    return extraction_ids, pair_ids, len(induced)


def _source_hashes() -> dict[str, str]:
    paths = (
        Path(__file__).resolve(), Path(q7.__file__).resolve(), Path(q3_cli.__file__).resolve(),
        Path(q5_cli.__file__).resolve(), Path(q6.__file__).resolve(),
        Path(q3_gate.__file__).resolve(), Path(q2_gate.__file__).resolve(),
        Path(q1_decomposition.__file__).resolve(), Path(q4.__file__).resolve(),
        Path(q5.__file__).resolve(), Path(pair_scoring.__file__).resolve(),
        Path(q7.__file__).resolve().with_name("flank_shortcut.py"),
        Path(q7.__file__).resolve().with_name("q2_learned.py"),
        Path(q7.__file__).resolve().with_name("p1_check.py"),
        Path(q7.__file__).resolve().parent / "data" / "image_attributes.py",
    )
    return {**q3_cli._source_hashes(), **{str(path.relative_to(ROOT)): q3_cli._sha256_file(path) for path in paths}}


def _provenance(inputs: dict, config: dict, schema: str, elapsed: float, started: float) -> dict:
    result = q3_cli._provenance(inputs, config, schema, elapsed, started)
    result["pipeline"] = q7.PIPELINE_VERSION
    result["source_sha256"].update(_source_hashes())
    return result


def _channels_from_timing(path: Path, plan_raw: bytes) -> tuple[dict, bytes, tuple[str, ...]]:
    raw = path.read_bytes()
    report = json.loads(raw)
    if report.get("schema_version") != TIMING_SCHEMA or report.get("formal") is not True:
        raise ValueError(f"timing report schema or status is invalid: {path}")
    if report.get("status") != "PASS":
        raise ValueError(f"Q7 timing checks did not pass; accuracy commands are blocked: {path}")
    config, provenance = report.get("config", {}), report.get("provenance", {})
    if (provenance.get("config_sha256") != q3_cli._digest(config)
            or provenance.get("input_manifest_sha256") != q3_cli._digest(provenance.get("inputs", {}))
            or provenance.get("source_sha256", {}) != _source_hashes()):
        raise ValueError("Q7 timing report provenance does not match the current implementation")
    plan_input = provenance.get("inputs", {}).get("plan", {})
    if plan_input.get("sha256") != q3_cli._sha256_bytes(plan_raw):
        raise ValueError("Q7 timing report was generated from a different pair plan")
    selected = tuple(report.get("selected_channels", ()))
    if selected not in (CHANNELS, ("aliked",)) or config.get("selected_channels") != list(selected):
        raise ValueError("Q7 timing report has an invalid selected channel set")
    if set(config.get("model_configs", {})) != set(CHANNELS):
        raise ValueError("Q7 timing report does not freeze both measured model configurations")
    if report.get("provenance", {}).get("schema_version") != TIMING_SCHEMA:
        raise ValueError("Q7 timing report provenance schema differs")
    projections = report.get("projections", {}).get("eligible_development", {}).get("designs", {})
    two_matcher = projections.get("aliked+disk", {}).get("total_seconds")
    budget = config.get("budget_hours")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float))
                              or not math.isfinite(budget) or budget <= 0):
        raise ValueError("Q7 timing report has an invalid owner time budget")
    expected = ("aliked",) if budget is not None and two_matcher / 3600 > budget else CHANNELS
    if selected != expected:
        raise ValueError("Q7 timing channel choice does not follow the recorded budget and projection")
    return report, raw, selected


def _load_local_rows(plan: dict, feature_dir: Path, count_dir: Path,
                     channels: tuple[str, ...], model_configs=None) -> tuple[dict, str, dict]:
    rows = q7.load_pair_counts(plan, feature_dir, count_dir, channels,
                               pair_shard_size=PAIR_SHARD_SIZE,
                               feature_shard_size=FEATURE_SHARD_SIZE, model_configs=model_configs)
    values, fingerprint_rows = {}, []
    for pair_id, row in sorted(rows.items()):
        counts, details = {}, {}
        for channel in channels:
            status = row[f"{channel}_status"]
            value = int(row[f"{channel}_count"])
            if status == "OK":
                if value < 0:
                    raise ValueError(f"successful local match has a negative count: {pair_id}/{channel}")
                count = value
            else:
                if status not in ("FEATURE_FAILURE", "MATCH_FAILURE") or value != -1:
                    raise ValueError(f"invalid local match failure state: {pair_id}/{channel}")
                count = None
            counts[channel] = count
            details[channel] = {
                "count": count, "status": status,
                "cache_key": row.get(f"{channel}_cache_key"),
            }
        values[pair_id] = counts
        fingerprint_rows.append({"pair_id": pair_id, "image_a": row["image_a"],
                                  "image_b": row["image_b"], "channels": details})
    return values, q3_cli._digest(fingerprint_rows), rows


def _development_context(args, timing_report: dict, timing_raw: bytes,
                         plan: dict, plan_raw: bytes, channels: tuple[str, ...]):
    data, groups, inputs, _, _, local_plan = _development_inputs(args, plan, plan_raw)
    if q3_cli._digest(timing_report.get("provenance", {}).get("inputs", {}).get("development_inputs", {})) \
            != q3_cli._digest(inputs):
        raise ValueError("Q7 timing report is bound to different FIT/TUNE inputs")
    counts, count_sha256, _ = _load_local_rows(
        local_plan, args.local_features, args.local_counts, channels, timing_report["config"]["model_configs"],
    )
    inputs["local_pair_counts"] = {
        "features_folder": str(args.local_features.resolve()),
        "counts_folder": str(args.local_counts.resolve()),
        "sha256": count_sha256, "pairs": len(counts), "channels": list(channels),
    }
    inputs["timing_report"] = {
        "path": str(args.timing_report.resolve()), "sha256": q3_cli._sha256_bytes(timing_raw),
    }
    return data, groups, counts, inputs


def _validate_report(path: Path, schema: str, expected_inputs: dict,
                     channels: tuple[str, ...]) -> dict:
    report = json.loads(path.read_bytes())
    provenance = report.get("provenance", {})
    config = report.get("config", {})
    if report.get("schema_version") != schema or report.get("formal") is not True:
        raise ValueError(f"frozen Q7 report is missing, nonformal, or has the wrong schema: {path}")
    if config.get("channels") != list(channels):
        raise ValueError(f"frozen Q7 report uses different local channels: {path}")
    if (provenance.get("config_sha256") != q3_cli._digest(config)
            or provenance.get("input_manifest_sha256") != q3_cli._digest(provenance.get("inputs", {}))
            or provenance.get("input_manifest_sha256") != q3_cli._digest(expected_inputs)
            or provenance.get("source_sha256", {}) != _source_hashes()
            or provenance.get("schema_version") != schema):
        raise ValueError(f"frozen Q7 report provenance does not match current development inputs/code: {path}")
    return report


def _add_development_inputs(command: argparse.ArgumentParser) -> None:
    for option in ("plan", "scores", "features", "predictions", "out_of_fold", "catalog"):
        command.add_argument("--" + option.replace("_", "-"), type=Path,
                             default=getattr(q3_cli, "DEFAULT_" + option.upper()))


def _add_q5_inputs(command: argparse.ArgumentParser) -> None:
    _add_development_inputs(command)
    command.add_argument("--local-features", type=Path, default=DEFAULT_LOCAL_FEATURES)
    command.add_argument("--local-counts", type=Path, default=DEFAULT_LOCAL_COUNTS)
    command.add_argument("--timing-report", type=Path, default=DEFAULT_TIMING)


def _reserve_report(parser: argparse.ArgumentParser, path: Path) -> None:
    if os.path.lexists(path):
        parser.error(f"refusing to overwrite {path}")


def _progress(label: str, total_override: int | None = None, index_offset: int = 0):
    completed, durations = set(), []

    def log(message: str) -> None:
        shard = re.search(r"shard (\d+)/(\d+)", message)
        duration = re.search(r"([0-9]+(?:\.[0-9]+)?) s(?:$|\s)", message)
        if shard:
            index, total = int(shard.group(1)) - index_offset, total_override or int(shard.group(2)) - index_offset
            if index not in completed:
                completed.add(index)
                if duration and "already complete, skipped" not in message:
                    durations.append(float(duration.group(1)))
            remaining = total - len(completed)
            eta = (f"ETA ~{sum(durations) / len(durations) * remaining:.0f}s"
                   if durations and remaining else "ETA ~0s" if not remaining else "ETA pending first timed shard")
            print(f"{label}: {message}; {len(completed)}/{total}; {eta}", file=sys.stderr, flush=True)
        else:
            print(f"{label}: {message}", file=sys.stderr, flush=True)

    return log


def _rss_mib() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / (1024 * 1024 if sys.platform == "darwin" else 1024))


def _runtime_projection(image_count: int, pair_count: int, sample_images: int, sample_pairs: int,
                        extraction_wall: float, matching_wall: float,
                        extraction_seconds: dict[str, float], matching_seconds: dict[str, float],
                        cache_read_seconds: float, cached_images: int) -> dict:
    n_images, n_pairs = max(sample_images, 1), max(sample_pairs, 1)
    extraction_overhead = max(0.0, extraction_wall - sum(extraction_seconds.values())) / n_images
    detector_per_image = {channel: seconds / n_images for channel, seconds in extraction_seconds.items()}
    matching_overhead = (matching_wall - cache_read_seconds - sum(matching_seconds.values())) / n_pairs
    cache_read_per_image = cache_read_seconds / cached_images
    matcher_per_pair = {channel: seconds / n_pairs for channel, seconds in matching_seconds.items()}
    designs = {}
    for name, channels in (("aliked_only", ("aliked",)), ("aliked+disk", CHANNELS)):
        extraction = image_count * (extraction_overhead + sum(detector_per_image[ch] for ch in channels))
        matching = image_count * cache_read_per_image + pair_count * (
            matching_overhead + sum(matcher_per_pair[ch] for ch in channels))
        designs[name] = {"extraction_seconds": float(extraction), "cached_matching_seconds": float(matching),
                         "total_seconds": float(extraction + matching),
                         "total_hours": float((extraction + matching) / 3600)}
    return {"images": image_count, "pairs": pair_count, "designs": designs,
            "unit_seconds": {"shared_extraction_overhead_per_image": float(extraction_overhead),
                             "extractor_per_image": detector_per_image,
                             "feature_cache_read_per_image": cache_read_per_image,
                             "shared_match_and_cache_overhead_per_pair": float(matching_overhead),
                             "cached_matcher_per_pair": matcher_per_pair}}


def _timing(args, parser) -> int:
    started = time.perf_counter()
    _reserve_report(parser, args.output)
    if args.budget_hours is not None and (not math.isfinite(args.budget_hours) or args.budget_hours <= 0):
        parser.error("--budget-hours must be a finite positive number")
    if args.cache_dir.exists() and any(path.is_file() for path in args.cache_dir.rglob("*")):
        parser.error(f"timing cache already contains files; choose a fresh --cache-dir: {args.cache_dir}")
    data, _, development_inputs, plan, plan_raw, eligible_plan = _development_inputs(args)
    image_ids, pair_ids, induced_pairs = _timing_sample(plan, _eligible_pair_ids(data))
    selected_pair_ids = set(pair_ids)
    pair_plan = _development_plan(plan, selected_pair_ids)
    pair_images = pair_plan["extraction_order"]
    extra_images = sorted(set(pair_images) - set(image_ids))
    combined_order = [*image_ids, *extra_images]
    sample_plan = {**pair_plan,
                   "images": {image: plan["images"][image] for image in combined_order},
                   "extraction_order": combined_order}
    extraction_plan = {**sample_plan,
                       "images": {image: plan["images"][image] for image in image_ids},
                       "extraction_order": image_ids, "pairs": [], "diagnostic_pairs": []}
    feature_dir, count_dir = args.cache_dir / "features", args.cache_dir / "pair_counts"
    models = q7.load_models(channels=CHANNELS, device="cpu")

    print(f"Q7 timing: extracting {len(image_ids)} seeded development images", file=sys.stderr, flush=True)
    feature_started = time.perf_counter()
    feature_records = q7.extract_features(
        sample_plan, feature_dir, models=models, channels=CHANNELS,
        shard_size=FEATURE_SHARD_SIZE,
        shard_indices=range(math.ceil(len(image_ids) / FEATURE_SHARD_SIZE)),
        log=_progress("Q7 timing extraction", math.ceil(len(image_ids) / FEATURE_SHARD_SIZE)),
    )
    extraction_wall = time.perf_counter() - feature_started
    if len(feature_records) != math.ceil(len(image_ids) / FEATURE_SHARD_SIZE):
        raise ValueError("timing feature cache was not freshly extracted for every sample shard")
    peak_after_extraction = _rss_mib()
    if extra_images:
        preparation_started = time.perf_counter()
        extra_shards = range(math.ceil(len(image_ids) / FEATURE_SHARD_SIZE),
                             math.ceil(len(combined_order) / FEATURE_SHARD_SIZE))
        q7.extract_features(sample_plan, feature_dir, models=models, channels=CHANNELS,
                            shard_size=FEATURE_SHARD_SIZE, shard_indices=extra_shards,
                            log=_progress("Q7 timing pair endpoint preparation"))
        endpoint_preparation_wall = time.perf_counter() - preparation_started
    else:
        endpoint_preparation_wall = 0.0
    feature_rows = q7.load_features(sample_plan, feature_dir, CHANNELS, shard_size=FEATURE_SHARD_SIZE)
    extraction_feature_rows = q7.load_features(extraction_plan, feature_dir, CHANNELS,
                                               shard_size=FEATURE_SHARD_SIZE)
    print(f"Q7 timing: matching {len(pair_ids)} seeded development pairs", file=sys.stderr, flush=True)
    match_started = time.perf_counter()
    pair_records = q7.match_pair_counts(
        sample_plan, feature_dir, count_dir, models=models, channels=CHANNELS,
        shard_size=PAIR_SHARD_SIZE, log=_progress("Q7 timing matching"),
    )
    matching_wall = time.perf_counter() - match_started
    if len(pair_records) != math.ceil(len(pair_ids) / PAIR_SHARD_SIZE):
        raise ValueError("timing pair cache was not freshly matched for every sample shard")
    first_counts, counts_fingerprint, count_rows = _load_local_rows(sample_plan, feature_dir, count_dir, CHANNELS)
    if set(first_counts) != set(pair_ids):
        raise ValueError("timing pair cache does not cover the seeded pair sample")

    zero_point = {}
    for channel in CHANNELS:
        empty = {f"{channel}_status": "OK",
                 f"{channel}_keypoints": np.empty((0, 2), dtype=np.float32),
                 f"{channel}_descriptors": np.empty((0, 0), dtype=np.float32)}
        result = q7.match_features(models, channel, empty, empty)
        zero_point[channel] = {"count": int(result["count"]), "status": result["status"]}
    zero_pass = all(row == {"count": 0, "status": "OK"} for row in zero_point.values())

    with tempfile.TemporaryDirectory(prefix="pferi-q7-roundtrip-") as temporary:
        roundtrip_started = time.perf_counter()
        q7.match_pair_counts(sample_plan, feature_dir, Path(temporary), models=models, channels=CHANNELS,
                             shard_size=PAIR_SHARD_SIZE, log=_progress("Q7 timing roundtrip"))
        reloaded_counts = q7.load_pair_counts(sample_plan, feature_dir, Path(temporary), CHANNELS,
                                              pair_shard_size=PAIR_SHARD_SIZE,
                                              feature_shard_size=FEATURE_SHARD_SIZE)
        roundtrip_wall = time.perf_counter() - roundtrip_started
    roundtrip_pass = all(
        (first_counts[pair_id][channel] == (int(row[f"{channel}_count"])
                                            if row[f"{channel}_status"] == "OK" else None)
         and count_rows[pair_id][f"{channel}_status"] == row[f"{channel}_status"])
        for pair_id, row in reloaded_counts.items() for channel in CHANNELS
    ) and set(reloaded_counts) == set(count_rows)

    extractor_seconds = {channel: sum(record["timings"][f"{channel}_seconds"]
                                      for record in feature_records) for channel in CHANNELS}
    matcher_seconds = {channel: sum(record["timings"][f"{channel}_seconds"]
                                    for record in pair_records) for channel in CHANNELS}
    retained = {
        channel: {"points_before_mask": sum(row[f"{channel}_points_before"]
                                            for row in extraction_feature_rows.values()),
                  "points_after_mask": sum(row[f"{channel}_points_after"]
                                           for row in extraction_feature_rows.values()),
                  "images": len(extraction_feature_rows)} for channel in CHANNELS
    }
    feature_success = {
        channel: sum(row[f"{channel}_status"] == "OK" for row in extraction_feature_rows.values())
        for channel in CHANNELS
    }
    endpoint_feature_success = {
        channel: sum(row[f"{channel}_status"] == "OK" for row in feature_rows.values())
        for channel in CHANNELS
    }
    matcher_called = {
        channel: sum(row[f"{channel}_points_a_after"] > 0 and row[f"{channel}_points_b_after"] > 0
                     for row in count_rows.values()) for channel in CHANNELS
    }
    matcher_success = {
        channel: sum(row[f"{channel}_status"] == "OK"
                     and row[f"{channel}_points_a_after"] > 0
                     and row[f"{channel}_points_b_after"] > 0
                     and row[f"{channel}_seconds"] > 0 for row in count_rows.values())
        for channel in CHANNELS
    }
    eligible_images, eligible_pairs = len(eligible_plan["images"]), len(eligible_plan["pairs"])
    sample_costs = (len(image_ids), len(pair_ids), extraction_wall, matching_wall, extractor_seconds, matcher_seconds,
                    sum(r["timings"]["feature_cache_read_seconds"] for r in pair_records), len(combined_order))
    projection = {"eligible_development": _runtime_projection(eligible_images, eligible_pairs, *sample_costs)}
    dev_pairs = [p for p in plan["pairs"] if p["role"] in DEVELOPMENT_ROLES]
    dev_images = {p[k] for p in dev_pairs for k in ("image_a", "image_b")}
    all_images = {p[k] for p in plan["pairs"] for k in ("image_a", "image_b")}
    projection["all_roles_estimate"] = _runtime_projection(
        round(eligible_images * len(all_images) / len(dev_images)),
        round(eligible_pairs * len(plan["pairs"]) / len(dev_pairs)), *sample_costs)
    projection["all_roles_estimate"]["assumption"] = (
        "Extrapolates development eligibility fractions to frozen main-pair and endpoint inventory sizes.")
    two_seconds = projection["eligible_development"]["designs"]["aliked+disk"]["total_seconds"]
    selected = ("aliked",) if args.budget_hours is not None and two_seconds / 3600 > args.budget_hours else CHANNELS
    reason = ("ALIKED_ONLY_BUDGET_FALLBACK" if selected == ("aliked",)
              else "TWO_MATCHERS_WITHIN_OWNER_BUDGET" if args.budget_hours is not None
              else "TWO_MATCHERS_NO_BUDGET_CAP")
    checks = {
        "zero_point": {"status": "PASS" if zero_pass else "FAIL", "channels": zero_point},
        "feature_reload_and_count_roundtrip": {"status": "PASS" if roundtrip_pass else "FAIL",
                                                "pairs": len(reloaded_counts),
                                                "matching_seconds": roundtrip_wall},
        "detectors": {channel: {"successful_timing_images": feature_success[channel],
                                 "successful_pair_endpoint_images": endpoint_feature_success[channel],
                                 "status": "PASS" if feature_success[channel] and endpoint_feature_success[channel]
                                 else "FAIL"}
                      for channel in CHANNELS},
        "matchers": {channel: {"calls_with_nonempty_endpoints": matcher_called[channel],
                               "successful_calls": matcher_success[channel],
                               "status": "PASS" if matcher_success[channel] else "FAIL"}
                     for channel in CHANNELS},
    }
    checks_pass = (zero_pass and roundtrip_pass
                   and all(feature_success[channel] for channel in CHANNELS)
                   and all(endpoint_feature_success[channel] for channel in CHANNELS)
                   and all(matcher_success[channel] for channel in CHANNELS))
    config = {"seed": TIMING_SEED, "target_images": TIMING_IMAGES, "target_pairs": TIMING_PAIRS,
              "actual_images": len(image_ids), "actual_pairs": len(pair_ids),
              "measured_channels": list(CHANNELS), "selected_channels": list(selected),
              "actual_pair_endpoint_images": len(pair_images),
              "induced_eligible_pairs_in_image_sample": induced_pairs,
              "budget_hours": args.budget_hours,
              "budget_projection_scope": "eligible FIT and TUNE SAME_FLANK main pairs",
              "model_configs": {channel: q7._model_config(models, channel) for channel in CHANNELS},
              "feature_shard_size": FEATURE_SHARD_SIZE, "pair_shard_size": PAIR_SHARD_SIZE}
    inputs = {"plan": {"path": str(args.plan.resolve()), "sha256": q3_cli._sha256_bytes(plan_raw)},
              "development_inputs": development_inputs,
              "eligible_pair_ids_sha256": q3_cli._digest(
                  sorted(pair["pair_id"] for pair in eligible_plan["pairs"])),
              "sample": {"extraction_image_ids": image_ids, "matched_pair_ids": pair_ids,
                         "matched_endpoint_image_ids": pair_images,
                         "sha256": q3_cli._digest({"images": image_ids, "pairs": pair_ids,
                                                   "pair_images": pair_images})},
              "sample_pair_counts": {"folder": str(count_dir.resolve()), "sha256": counts_fingerprint}}
    report = {
        "schema_version": TIMING_SCHEMA, "method_version": q7.PIPELINE_VERSION, "formal": True,
        "status": "PASS" if checks_pass else "FAILED", "config": config,
        "selected_channels": list(selected), "selection_reason": reason,
        "measured": {"feature_extraction_wall_seconds": extraction_wall,
                     "pair_endpoint_preparation_wall_seconds": endpoint_preparation_wall,
                     "cached_matching_wall_seconds": matching_wall,
                     "peak_rss_mib_after_extraction_sample": peak_after_extraction,
                     "peak_rss_mib": _rss_mib(), "retained_points": retained,
                     "timings": {"extractor_seconds": extractor_seconds, "matcher_seconds": matcher_seconds},
                     "technical_failures": {
                         "images": sum(row["image_status"] != "OK" for row in feature_rows.values()),
                         "timing_sample_features": {channel: len(extraction_feature_rows) - feature_success[channel]
                                                    for channel in CHANNELS},
                         "pair_endpoint_features": {channel: len(feature_rows) - endpoint_feature_success[channel]
                                                    for channel in CHANNELS},
                         "pairs": {channel: sum(row[f"{channel}_status"] != "OK"
                                                for row in count_rows.values()) for channel in CHANNELS}}},
        "checks": checks, "projections": projection,
    }
    report["provenance"] = _provenance(inputs, config, TIMING_SCHEMA,
                                       extraction_wall + endpoint_preparation_wall + matching_wall,
                                       started)
    q3_cli._write_new(args.output, q2_gate._clean(report))
    print(f"Wrote {args.output} (timing checks {report['status']}; selected {','.join(selected)})")
    return 0 if checks_pass else 1


def _extract(args, parser) -> int:
    plan, raw = _read_plan(args.plan)
    timing, _, channels = _channels_from_timing(args.timing_report, raw)
    _, _, _, _, _, local_plan = _development_inputs(args, plan, raw)
    models = _frozen_models(timing, channels)
    records = q7.extract_features(local_plan, args.feature_dir, models=models, channels=channels,
                                  shard_size=FEATURE_SHARD_SIZE,
                                  log=_progress("Q7 development extraction"))
    print(f"Q7 extraction complete: {len(local_plan['extraction_order'])} images; "
          f"wrote or reused {len(records)} feature shards in {args.feature_dir}")
    return 0


def _match(args, parser) -> int:
    plan, raw = _read_plan(args.plan)
    timing, _, channels = _channels_from_timing(args.timing_report, raw)
    _, _, _, _, _, local_plan = _development_inputs(args, plan, raw)
    models = _frozen_models(timing, channels)
    records = q7.match_pair_counts(local_plan, args.feature_dir, args.count_dir, models=models,
                                   channels=channels, shard_size=PAIR_SHARD_SIZE,
                                   log=_progress("Q7 development matching"))
    print(f"Q7 matching complete: {len(local_plan['pairs'])} main pairs; "
          f"wrote or reused {len(records)} count shards in {args.count_dir}")
    return 0


def _evaluate(args, parser) -> int:
    started = time.perf_counter()
    _reserve_report(parser, args.output)
    plan, plan_raw = _read_plan(args.plan)
    timing, timing_raw, channels = _channels_from_timing(args.timing_report, plan_raw)
    data, groups, counts, inputs = _development_context(args, timing, timing_raw, plan, plan_raw, channels)
    config = {"seed": q6.SEED, "rotations": 5, "bootstrap_replicates": q6.REPLICATES,
              "channels": list(channels), "population": "FIT and TUNE"}
    print("Q7 evaluation: starting five frozen rotations", file=sys.stderr, flush=True)
    began = time.perf_counter()
    result = q7.evaluate(data, groups, counts, channels)
    elapsed = time.perf_counter() - began
    report = {**result, "schema_version": EVALUATION_SCHEMA, "method_version": q7.PIPELINE_VERSION,
              "formal": True, "frozen": True, "config": config,
              "provenance": _provenance(inputs, config, EVALUATION_SCHEMA, elapsed, started)}
    q3_cli._write_new(args.output, q2_gate._clean(report))
    print(f"Wrote {args.output} in {time.perf_counter() - started:.2f}s")
    return 0


def _gate(args, parser) -> int:
    started = time.perf_counter()
    _reserve_report(parser, args.output)
    plan, plan_raw = _read_plan(args.plan)
    timing, timing_raw, channels = _channels_from_timing(args.timing_report, plan_raw)
    data, groups, counts, inputs = _development_context(args, timing, timing_raw, plan, plan_raw, channels)
    config = {"seed": q5_cli.SEED, "partitions": q5_cli.FORMAL_PARTITIONS,
              "channels": list(channels), "formal": True,
              "false_merge_limit": q2_gate.FMR_LIMIT, "false_split_limit": q2_gate.FSR_LIMIT,
              "minimum_median_coverage": q5.FREEZE_COVERAGE}
    print(f"Q7 gate: starting {q5_cli.FORMAL_PARTITIONS} frozen partitions", file=sys.stderr, flush=True)
    began = time.perf_counter()
    result = q7.gate(data, groups, counts, channels)
    elapsed = time.perf_counter() - began
    report = {**result, "schema_version": GATE_SCHEMA, "method_version": q7.PIPELINE_VERSION,
              "formal": True, "config": config,
              "provenance": _provenance(inputs, config, GATE_SCHEMA, elapsed, started)}
    q3_cli._write_new(args.output, q2_gate._clean(report))
    print(f"Wrote {args.output} in {time.perf_counter() - started:.2f}s")
    return 0


def _frozen_models(timing, channels):
    models = q7.load_models(channels=channels, device="cpu")
    for channel in channels:
        if q7._model_config(models, channel) != timing["config"]["model_configs"][channel]:
            raise ValueError(f"{channel} settings or loaded weights differ from the timing freeze")
    return models


def _add_holdout_data(args, plan, development):
    """Extend Q5's development inputs with only the frozen HOLDOUT endpoints."""
    dev_plan, dev_features, dev_records, dev_pairs, dev_table = development
    roles, _ = q3_cli._role_universe(plan)
    if len(roles["HOLDOUT"]) != HOLDOUT_IDENTITIES:
        raise ValueError(f"Q7 requires {HOLDOUT_IDENTITIES} representative HOLDOUT identities")
    pairs, _ = q3_cli._score_pairs(args.scores, {"HOLDOUT"})
    q2_gate.validate_score_roles(pairs, plan["identity_roles"])
    expected = {p["pair_id"]: p for p in plan["pairs"] if p["role"] == "HOLDOUT"}
    if {p["pair_id"] for p in pairs} != expected.keys():
        raise ValueError("HOLDOUT scores do not cover the planned main pairs")
    endpoints = set()
    for pair in pairs:
        planned = expected[pair["pair_id"]]
        if any(pair[k] != planned[k] for k in ("image_a", "image_b", "identity_a", "identity_b", "pair_class")):
            raise ValueError(f"HOLDOUT score endpoints differ from the plan for {pair['pair_id']}")
        for end in ("a", "b"):
            image, identity = pair["image_" + end], pair["identity_" + end]
            entry = plan["images"][image]
            if entry["identity"] != identity or entry["role"] != "HOLDOUT" or identity not in roles["HOLDOUT"]:
                raise ValueError("HOLDOUT pair endpoint disagrees with the frozen plan")
            endpoints.add(image)
    features, hashes = q3_cli._load_features(args.features, endpoints)
    if features.keys() != endpoints:
        raise ValueError("missing HOLDOUT MiewID features")
    adopted = json.loads(args.predictions.read_bytes())
    selected = [r for r in adopted["predictions"] if r["image_id"] in endpoints]
    records = {r["image_id"]: r for r in selected}
    evidence = q1_decomposition._prediction_map({**adopted, "predictions": selected})
    held = q2_gate.pair_table(pairs, evidence, dict.fromkeys(endpoints), source="Q7 adopted HOLDOUT S1")
    table = q2_gate.PairTable(**{k: np.concatenate((getattr(dev_table, k), getattr(held, k)))
                                 for k in q2_gate.PairTable.__dataclass_fields__})
    images = {**dev_plan["images"], **{i: v for i, v in plan["images"].items() if v["role"] == "HOLDOUT"}}
    data = ({"images": images}, {**dev_features, **features}, {**dev_records, **records}, dev_pairs + pairs, table)
    return data, held, hashes


@contextmanager
def _exclusive_holdout_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another Q7 HOLDOUT command is already running") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _holdout(args, parser) -> int:
    if not args.confirm_one_time_holdout:
        parser.error("holdout requires --confirm-one-time-holdout")
    if not args.evaluation_report.is_file():
        parser.error(f"holdout requires a frozen development report: {args.evaluation_report}")
    _reserve_report(parser, args.output)
    with _exclusive_holdout_lock(args.output.with_suffix(".lock")):
        _reserve_report(parser, args.output)
        started = time.perf_counter()
        plan, plan_raw = _read_plan(args.plan)
        timing, timing_raw, channels = _channels_from_timing(args.timing_report, plan_raw)
        dev, groups, dev_counts, inputs = _development_context(
            args, timing, timing_raw, plan, plan_raw, channels,
        )
        evaluation = _validate_report(args.evaluation_report, EVALUATION_SCHEMA, inputs, channels)
        if (evaluation.get("frozen") is not True
                or evaluation.get("decision") not in ("INCONCLUSIVE", "RANKING_ONLY", "OPERATING_IMPROVEMENT")
                or len(evaluation.get("rotations", [])) != 5 or evaluation.get("replicates") != q6.REPLICATES):
            raise ValueError("Q7 HOLDOUT requires a complete formal development evaluation")
        data, held, feature_hashes = _add_holdout_data(args, plan, dev)
        eligible = set(held.pair_id[held.category == q6.SAME])
        local_plan = _role_plan(plan, {"HOLDOUT"}, eligible)
        models = _frozen_models(timing, channels)
        q7.extract_features(local_plan, args.holdout_local_features, models=models, channels=channels,
                            shard_size=FEATURE_SHARD_SIZE, log=_progress("Q7 HOLDOUT extraction"))
        q7.match_pair_counts(local_plan, args.holdout_local_features, args.holdout_local_counts,
                             models=models, channels=channels, shard_size=PAIR_SHARD_SIZE,
                             log=_progress("Q7 HOLDOUT matching"))
        counts, count_hash, _ = _load_local_rows(local_plan, args.holdout_local_features,
                                                args.holdout_local_counts, channels, timing["config"]["model_configs"])
        inputs = {**inputs, "development_report": {"path": str(args.evaluation_report.resolve()),
                                                    "sha256": q3_cli._sha256_file(args.evaluation_report)},
                  "holdout_pair_counts": {"sha256": count_hash, "pairs": len(counts),
                                          "folder": str(args.holdout_local_counts.resolve())},
                  "holdout_features": {"sha256": feature_hashes, "folder": str(args.features.resolve())}}
        inputs["scores"] = {**inputs["scores"], "decoded_roles": sorted(ALL_ROLES)}
        config = {"seed": q6.SEED, "evaluation_role": "HOLDOUT", "holdout_identities": HOLDOUT_IDENTITIES,
                  "channels": list(channels), "one_time": True}
        began = time.perf_counter()
        result = q7.evaluate(data, groups, {**dev_counts, **counts}, channels, holdout=True)
        elapsed = time.perf_counter() - began
        report = {**result, "schema_version": HOLDOUT_SCHEMA, "method_version": q7.PIPELINE_VERSION,
                  "formal": True, "config": config,
                  "provenance": _provenance(inputs, config, HOLDOUT_SCHEMA, elapsed, started)}
        q3_cli._write_new(args.output, q2_gate._clean(report))
        print(f"Wrote {args.output} in {time.perf_counter() - started:.2f}s")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    timing = commands.add_parser("timing", help="run Q7's seeded owner-local runtime preflight")
    _add_development_inputs(timing)
    timing.add_argument("--output", type=Path, default=DEFAULT_TIMING)
    timing.add_argument("--cache-dir", type=Path, default=DEFAULT_TIMING_CACHE)
    timing.add_argument("--budget-hours", type=float,
                        help="eligible development extraction and matching budget; over-budget freezes ALIKED-only")

    extract = commands.add_parser("extract", help="extract SAME_FLANK FIT/TUNE features into resumable cache")
    _add_development_inputs(extract)
    extract.add_argument("--timing-report", type=Path, default=DEFAULT_TIMING)
    extract.add_argument("--feature-dir", type=Path, default=DEFAULT_LOCAL_FEATURES)

    match = commands.add_parser("match", help="cache local match counts for eligible SAME_FLANK pairs")
    _add_development_inputs(match)
    match.add_argument("--timing-report", type=Path, default=DEFAULT_TIMING)
    match.add_argument("--feature-dir", type=Path, default=DEFAULT_LOCAL_FEATURES)
    match.add_argument("--count-dir", type=Path, default=DEFAULT_LOCAL_COUNTS)

    evaluate = commands.add_parser("evaluate", help="run the five frozen Q7 development rotations")
    _add_q5_inputs(evaluate)
    evaluate.add_argument("--output", type=Path, default=DEFAULT_REPORT)

    gate = commands.add_parser("gate", help="repeat Q5's gate test with the Q7 fused evidence")
    _add_q5_inputs(gate)
    gate.add_argument("--output", type=Path, default=DEFAULT_GATE)

    holdout = commands.add_parser("holdout", help="run Q7's one-time frozen HOLDOUT evaluation")
    _add_q5_inputs(holdout)
    holdout.add_argument("--evaluation-report", type=Path, default=DEFAULT_REPORT)
    holdout.add_argument("--holdout-local-features", type=Path, default=DEFAULT_HOLDOUT_FEATURES)
    holdout.add_argument("--holdout-local-counts", type=Path, default=DEFAULT_HOLDOUT_COUNTS)
    holdout.set_defaults(output=DEFAULT_HOLDOUT)
    holdout.add_argument("--confirm-one-time-holdout", action="store_true",
                         help="required before any HOLDOUT images, scores, or labels are read")

    args = parser.parse_args(argv)
    if args.command == "timing":
        return _timing(args, parser)
    if args.command == "extract":
        return _extract(args, parser)
    if args.command == "match":
        return _match(args, parser)
    if args.command == "evaluate":
        return _evaluate(args, parser)
    if args.command == "gate":
        return _gate(args, parser)
    return _holdout(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
