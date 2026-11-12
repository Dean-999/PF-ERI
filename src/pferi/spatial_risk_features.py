"""Build and replay the frozen full-cohort spatial-risk feature table."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import resource
import sys
import tempfile
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

from pferi import correspondence, correspondence_batch, correspondence_batch_profile
from pferi import risk, risk_preparation, spatial_risk, spatial_risk_preparation
from pferi.data.core import sha256_file


PIPELINE_VERSION = "pferi.spatial_risk_features.1"
METHOD_VERSION = "pferi.fixed_spatial_crossing_features.1"
RUN_SCHEMA = "pferi.spatial_risk_features_run.1"
REPORT_SCHEMA = "pferi.spatial_risk_features_report.1"
CERTIFICATE_SCHEMA = "pferi.spatial_risk_features_certificate.1"
OUTPUT_RELATIVE = Path("outputs/m2/spatial_risk/features")
TIMEOUT_SECONDS = 7200
RSS_LIMIT_BYTES = 4 * 1024**3
OUTPUT_LIMIT_BYTES = 8 * 1024**3
MAX_NORMALIZED_WIDTH = Fraction(1, 10_000_000)
_ARRAY_KEYS = {
    "image_ids", "pair_ids", "pair_indices", "costs", "shared_scalars",
    "global_gaps", "regional_gaps",
}
_STANDARDIZER_NAMES = {
    "token": "token", "cost": "cost", "shared": "shared",
    "global_gaps": "global_gaps", "regional_gaps": "regional_gaps",
}
_IMPLEMENTATION_FILES = (
    "src/pferi/spatial_risk_features.py",
    "src/pferi/spatial_risk_preparation.py",
    "src/pferi/spatial_risk.py",
    "src/pferi/correspondence.py",
    "src/pferi/correspondence_batch.py",
    "src/pferi/correspondence_batch_profile.py",
    "src/pferi/risk.py",
    "src/pferi/risk_preparation.py",
    "src/pferi/spatial_interface.py",
    "src/pferi/data/core.py",
    "src/pferi/data/feature_cache.py",
    "src/pferi/data/risk.py",
    "src/pferi/data/inventory.py",
    "src/pferi/data/review_answers.py",
    "src/pferi/data/review_materials.py",
    "src/pferi/matcher.py",
    "src/pferi/io.py",
    "scripts/prepare_spatial_risk.py",
    "scripts/train_spatial_risk.py",
)


def _root() -> Path:
    return risk_preparation._root()


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _config() -> dict:
    return {
        "cohort": dict(spatial_risk_preparation._EXPECTED_COUNTS),
        "method_version": METHOD_VERSION,
        "token_shape": [1024, 384],
        "cost_shape": [64, 64],
        "cost_builder": correspondence.dinov2_block_query_inputs.__name__,
        "lp_bundle": "pferi.fixed_query_batch.1",
        "lp_calls_per_pair": 35,
        "reverse_lp_calls": 0,
        "feature_widths": {"shared_scalars": 46, "global_gaps": 2, "regional_gaps": 32},
        "maximum_normalized_gap_width": 1e-7,
        "max_seconds": TIMEOUT_SECONDS,
        "rss_limit_bytes": RSS_LIMIT_BYTES,
        "output_limit_bytes": OUTPUT_LIMIT_BYTES,
        "training_run_admitted": False,
    }


def _implementation_bindings() -> dict[str, str]:
    root = _root()
    missing = [name for name in _IMPLEMENTATION_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"spatial-risk feature implementation is missing: {missing}")
    return {relative: sha256_file(root / relative) for relative in _IMPLEMENTATION_FILES}


def _assert_implementation(bindings: object) -> None:
    if not isinstance(bindings, dict) or bindings != _implementation_bindings():
        raise ValueError("spatial-risk feature implementation changed since generation")


def _resource_root(output: Path, cache_folder: Path | None = None) -> Path:
    if cache_folder is not None:
        return Path(cache_folder).resolve(strict=True).parent
    for parent in (output, *output.parents):
        if parent.name == "spatial_risk":
            return parent
    return output.parent


def _output_bytes(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def _rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _check_resources(folder: Path, *, pending_bytes: int = 0) -> dict:
    rss = _rss_bytes()
    output_bytes = _output_bytes(folder)
    if rss > RSS_LIMIT_BYTES:
        raise MemoryError(f"cooperative RSS ceiling exceeded: {rss} > {RSS_LIMIT_BYTES} bytes")
    if output_bytes + pending_bytes > OUTPUT_LIMIT_BYTES:
        raise OSError(
            f"cooperative spatial-risk output ceiling exceeded: "
            f"{output_bytes + pending_bytes} > {OUTPUT_LIMIT_BYTES} bytes"
        )
    return {"peak_rss_bytes": rss, "output_bytes": output_bytes,
            "rss_limit_bytes": RSS_LIMIT_BYTES, "output_limit_bytes": OUTPUT_LIMIT_BYTES}


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _write_bytes(root: Path, path: Path, payload: bytes) -> None:
    _check_resources(root, pending_bytes=len(payload))
    _atomic_write_bytes(path, payload)


def _write_json(root: Path, path: Path, value: dict) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _write_bytes(root, path, payload)


def _write_failure_json(path: Path, value: dict) -> None:
    """Persist the small failure receipt even when a normal resource gate failed."""
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def _npz_payload(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _npz_read(path: Path, expected_keys: set[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected_keys:
            raise ValueError(f"spatial-risk artifact array schema mismatch: {path.name}")
        return {name: archive[name] for name in archive.files}


def _source_manifest(cache_folder: Path, plan: dict, run: dict | None = None) -> dict:
    manifest = dict(plan.get("input_manifest", {}))
    for name in ("plan.json", "run.json", "report.json", spatial_risk_preparation.CACHE_ARTIFACT):
        digest = (run or {}).get("artifacts_sha256", {}).get(name)
        if digest is None:
            digest = sha256_file(cache_folder / name)
        manifest[f"cache:{name}"] = {"path": str((cache_folder / name).resolve(strict=True)),
                                      "sha256": digest}
    return dict(sorted(manifest.items()))


def _load_bound_context(cache_folder, deadline: float, *, deep: bool) -> dict:
    """Load the accepted raw-token source and separately bound original targets."""
    cache_folder = Path(cache_folder)
    if cache_folder.is_symlink():
        raise ValueError("spatial-risk raw cache folder may not be a symbolic link")
    cache_folder = cache_folder.resolve(strict=True)
    run, plan = spatial_risk_preparation._load_run(cache_folder)
    if run.get("stage") != "extract" or run.get("status") != "COMPLETED":
        raise ValueError("spatial-risk features require a completed raw-token cache")
    if run.get("producer_kind") not in {"PINNED_DINOV2_USER_LOCAL", "SYNTHETIC_TEST"}:
        raise ValueError("spatial-risk raw-token cache producer is unsupported")
    spatial_risk_preparation._assert_run_plan(run, plan)
    if plan.get("prepared_plan_folder") != str(Path(plan["prepared_plan_folder"]).resolve(strict=True)):
        raise ValueError("spatial-risk raw cache prepared-plan binding is invalid")
    if deep:
        sources = spatial_risk_preparation._validate_plan(plan, deadline=deadline)
    else:
        risk_preparation._assert_manifest_current(plan["input_manifest"])
        sources = spatial_risk_preparation._load_population_sources(
            plan["source"]["score_folder"], plan["source"]["target_folder"],
        )
    ids, tokens = spatial_risk_preparation._load_cache(
        cache_folder / spatial_risk_preparation.CACHE_ARTIFACT, plan,
    )
    spatial_risk_preparation._check_saved_report(cache_folder, run, plan, tokens)
    if time.monotonic() >= deadline:
        raise TimeoutError("spatial-risk feature source validation exceeded its deadline")

    learning = risk.load_risk_learning_data(
        sources["score_folder"], sources["target_folder"], feature_kind="global",
    )
    pair_rows = sources["score_plan"]["pairs"]
    if (ids != sources["image_ids"]
            or [row["pair_id"] for row in pair_rows] != learning["pair_ids"]
            or len(pair_rows) != len(learning["targets"])):
        raise ValueError("raw cache image or original pair row order changed")
    metadata = spatial_risk_preparation._read_json(
        sources["score_folder"] / "image_metadata.json",
    )["images"]
    metadata_by_id = {row["image_id"]: row for row in metadata}
    image_index = {image_id: index for index, image_id in enumerate(ids)}
    pair_indices = np.empty((len(pair_rows), 2), dtype=np.int64)
    m_scores = np.empty(len(pair_rows), dtype=np.float64)
    qualities = np.empty((len(pair_rows), 2, 5), dtype=np.float64)
    source_labels = []
    images = sources["score_plan"]["images"]
    score_rows = risk_preparation._read_json(sources["score_folder"] / "scores.json")["pairs"]
    target_rows = sources["target"]["pairs"]
    for index, (pair, score, target) in enumerate(zip(pair_rows, score_rows, target_rows)):
        if (score["pair_id"] != pair["pair_id"] or score["image_a"] != pair["image_a"]
                or score["image_b"] != pair["image_b"]
                or target["pair_id"] != pair["pair_id"]
                or target["image_a"] != pair["image_a"]
                or target["image_b"] != pair["image_b"]):
            raise ValueError(f"original score row does not match its pair source: {pair['pair_id']}")
        a, b = pair["image_a"], pair["image_b"]
        pair_indices[index] = image_index[a], image_index[b]
        m_scores[index] = float(target["score"])
        if (m_scores[index] != float(score["score"])
                or m_scores[index] != float(learning["features"][index, 4304])):
            raise ValueError(f"original M score is not validated for {pair['pair_id']}")
        source_a, source_b = images[a].get("source"), images[b].get("source")
        if (not isinstance(source_a, str) or not source_a or source_a != source_b):
            raise ValueError(f"original pair endpoints do not share one source label: {pair['pair_id']}")
        source_labels.append(source_a)
        for endpoint_index, image_id in enumerate((a, b)):
            row = metadata_by_id[image_id]
            quality = row["quality"]
            qualities[index, endpoint_index] = [
                quality["value"], quality["contrast"], quality["exposure_clipping"],
                *row["crop_size"],
            ]

    data = {
        "targets": learning["targets"],
        "proposals": learning["proposals"],
        "weights": learning["weights"],
        "roles": learning["roles"],
        "pair_ids": list(learning["pair_ids"]),
        "endpoint_groups": list(learning["endpoint_groups"]),
        "source_labels": np.asarray(source_labels, dtype=np.str_),
    }
    del learning
    manifest = _source_manifest(cache_folder, plan, run)
    return {
        "cache_folder": cache_folder, "run": run, "plan": plan,
        "tokens": tokens, "image_ids": ids, "pair_indices": pair_indices,
        "pair_ids": data["pair_ids"], "m_scores": m_scores, "qualities": qualities,
        "data": data, "manifest": manifest,
    }


def _check_deadline(deadline: float, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"spatial-risk feature stage exceeded {stage} deadline")


def _feature_arrays(context: dict) -> dict[str, np.ndarray]:
    count = len(context["pair_ids"])
    return {
        "image_ids": np.asarray(context["image_ids"], dtype=np.str_),
        "pair_ids": np.asarray(context["pair_ids"], dtype=np.str_),
        "pair_indices": context["pair_indices"].copy(),
        "costs": np.empty((count, 64, 64), dtype=np.float64),
        "shared_scalars": np.empty((count, 46), dtype=np.float64),
        "global_gaps": np.empty((count, 2), dtype=np.float64),
        "regional_gaps": np.empty((count, 32), dtype=np.float64),
    }


def _read_certificate(path: Path) -> dict:
    try:
        value = json.loads(gzip.decompress(path.read_bytes()))
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid compressed spatial-risk certificate: {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"invalid spatial-risk certificate record: {path.name}")
    return value


def _validate_widths(bundle: dict) -> list[Fraction]:
    widths = []
    for query in bundle["queries"]:
        normalizer = Fraction(query["normalizer"])
        for direction in ("down", "up"):
            gap = query[direction]["gap"]
            width = (Fraction(gap["upper_exact"]) - Fraction(gap["lower_exact"])) / normalizer
            if width < 0 or width > MAX_NORMALIZED_WIDTH:
                raise ValueError("normalized gap interval exceeds 1e-7")
            widths.append(width)
    return widths


def _validate_certificate(value: dict, index: int, pair_id: str, endpoints: list[str],
                          costs: np.ndarray) -> list[Fraction]:
    if (set(value) != {"schema_version", "method_version", "pair_index", "pair_id",
                       "endpoints", "forward", "transpose"}
            or value.get("schema_version") != CERTIFICATE_SCHEMA
            or value.get("method_version") != METHOD_VERSION
            or type(value.get("pair_index")) is not int or value["pair_index"] != index
            or value.get("pair_id") != pair_id or value.get("endpoints") != endpoints):
        raise ValueError(f"spatial-risk certificate source binding mismatch: {pair_id}")
    forward, reverse = value["forward"], value["transpose"]
    correspondence_batch.verify_fixed_query_batch_gaps(reverse, costs.T)
    expected_reverse = correspondence_batch_profile.transpose_fixed_query_batch(forward)
    if expected_reverse != reverse:
        raise ValueError(f"spatial-risk transpose witness differs: {pair_id}")
    return _validate_widths(forward) + _validate_widths(reverse)


def _standardizer_arrays(states: dict) -> dict[str, np.ndarray]:
    arrays = {}
    for name in _STANDARDIZER_NAMES:
        arrays[f"{name}_mean"] = np.asarray(states[name]["mean"], dtype=np.float64)
        arrays[f"{name}_scale"] = np.asarray(states[name]["scale"], dtype=np.float64)
    return arrays


def _read_standardizers(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    arrays = _npz_read(folder / "standardizers.npz", {
        f"{name}_{field}" for name in _STANDARDIZER_NAMES for field in ("mean", "scale")
    })
    states = {}
    for name in _STANDARDIZER_NAMES:
        mean, scale = arrays[f"{name}_mean"], arrays[f"{name}_scale"]
        if (mean.ndim != 1 or mean.shape != scale.shape or not len(mean)
                or mean.dtype != np.dtype("float64") or scale.dtype != np.dtype("float64")
                or not np.isfinite(mean).all() or not np.isfinite(scale).all()
                or np.any(scale <= 0)):
            raise ValueError(f"invalid saved {name} standardizer")
        states[name] = {"mean": mean, "scale": scale}
    expected_shapes = {"token": (384,), "cost": (4096,), "shared": (46,),
                       "global_gaps": (2,), "regional_gaps": (32,)}
    if any(states[name]["mean"].shape != shape for name, shape in expected_shapes.items()):
        raise ValueError("saved spatial-risk standardizer dimensions differ from the model")
    return states


def _fit_standardizers(arrays: dict, tokens: np.ndarray, data: dict) -> dict:
    token = spatial_risk.fit_raw_token_standardizer(
        tokens, arrays["pair_indices"], data["weights"], data["roles"],
    )
    pairs = spatial_risk.fit_pair_standardizers(
        arrays["costs"], arrays["shared_scalars"], arrays["global_gaps"],
        arrays["regional_gaps"], data["weights"], data["roles"],
    )
    return {"token": token, **pairs}


def _artifact_bindings(folder: Path, pair_count: int) -> dict[str, str]:
    names = ["features.npz", "standardizers.npz"]
    names.extend(f"certificates/{index:04d}.json.gz" for index in range(pair_count))
    return {name: sha256_file(folder / name) for name in names}


def _numerical_summary(widths: list[Fraction]) -> dict:
    return {
        "maximum_normalized_width": max((float(width) for width in widths), default=None),
        "normalized_width_count": len(widths),
    }


def _summary(run: dict, arrays: dict, states: dict, widths: list[Fraction],
             artifact_bindings: dict) -> dict:
    counts = run["counts"]
    numerical = (run["numerical_summary"] if run["status"] == "COMPLETED"
                 else _numerical_summary(widths))
    return {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION,
        "stage": "features",
        "status": run["status"],
        "generated_at": run["generated_at"],
        "git_commit": run["git_commit"],
        "producer_kind": run.get("producer_kind"),
        "config_sha256": run["config_sha256"],
        "input_manifest_sha256": run["input_manifest_sha256"],
        "current_implementation_sha256": run["current_implementation_sha256"],
        "counts": {
            "image_count": int(len(arrays["image_ids"])) if arrays else run.get("image_count", 0),
            "pair_count": int(len(arrays["pair_ids"])) if arrays else counts.get("completed_pair_count", 0),
            "completed_pair_count": counts.get("completed_pair_count", 0),
            "fit_pair_count": counts.get("fit_pair_count", 0),
            "tune_pair_count": counts.get("tune_pair_count", 0),
            "solver_entry_count": counts.get("solver_entry_count", 0),
            "solver_completion_count": counts.get("solver_completion_count", 0),
            "reverse_optimization_count": counts.get("reverse_optimization_count", 0),
            "certificate_count": len([name for name in artifact_bindings if name.startswith("certificates/")]),
        },
        **numerical,
        "standardizers": {
            name: {"mean_shape": list(states[name]["mean"].shape),
                   "scale_shape": list(states[name]["scale"].shape),
                   "fit_only": True,
                   "fit_method": (
                       "fit_raw_token_standardizer" if name == "token"
                       else "fit_pair_standardizers"
                   )}
            for name in _STANDARDIZER_NAMES
        } if states else {},
        "artifacts_sha256": dict(sorted(artifact_bindings.items())),
        "identity_source_role_and_target_values_are_features": False,
        "anatomy_evaluated": False,
        "identity_accuracy_evaluated": False,
        "training_run_admitted": False,
    }


def _write_progress(folder: Path, resource_root: Path, run: dict) -> None:
    _write_json(resource_root, folder / "run.json", run)


def write_spatial_risk_features(cache_folder, output=None) -> dict:
    """Build all fixed spatial costs, exact bounds, certificates, and FIT moments."""
    started = time.monotonic()
    deadline = started + TIMEOUT_SECONDS
    context = _load_bound_context(cache_folder, deadline, deep=True)
    expected_pairs = int(spatial_risk_preparation._EXPECTED_COUNTS["pair_count"])
    if len(context["pair_ids"]) != expected_pairs:
        raise ValueError(f"spatial-risk feature pair count differs from the frozen cohort: {len(context['pair_ids'])}")

    root = _root()
    implementation = _implementation_bindings()
    config = _config()
    output_path = risk_preparation._check_output(
        Path(output) if output is not None else root / OUTPUT_RELATIVE,
        [
            context["cache_folder"], Path(context["plan"]["prepared_plan_folder"]),
            Path(context["plan"]["source"]["score_folder"]),
            Path(context["plan"]["source"]["target_folder"]),
            Path(context["plan"]["source"]["image_root"]),
            Path(context["plan"]["source"]["model_cache"]),
            root / "local_data/history",
        ],
    )
    resource_root = _resource_root(output_path, context["cache_folder"])
    _check_resources(resource_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(exist_ok=False)
    certificate_folder = output_path / "certificates"
    certificate_folder.mkdir()

    manifest = context["manifest"]
    run = {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION,
        "generated_at": _timestamp(),
        "git_commit": risk_preparation._git_commit(root),
        "stage": "features",
        "status": "RUNNING",
        "producer_kind": context["run"]["producer_kind"],
        "output_folder": str(output_path),
        "cache_folder": str(context["cache_folder"]),
        "selected_image_ids": list(context["image_ids"]),
        "config": config,
        "config_sha256": _canonical_hash(config),
        "input_manifest": manifest,
        "input_manifest_sha256": _canonical_hash(manifest),
        "implementation_bindings": implementation,
        "current_implementation_sha256": _canonical_hash(implementation),
        "counts": {
            "planned_pair_count": expected_pairs,
            "image_count": len(context["image_ids"]),
            "completed_pair_count": 0,
            "fit_pair_count": int(np.count_nonzero(context["data"]["roles"] == "FIT")),
            "tune_pair_count": int(np.count_nonzero(context["data"]["roles"] == "TUNE")),
            "solver_entry_count": 0,
            "solver_completion_count": 0,
            "solver_failure_count": 0,
            "reverse_optimization_count": 0,
            "expected_solver_call_count": expected_pairs * 35,
        },
        "solver_counter_status": "DURABLE_PAIR_LEVEL_LOWER_BOUNDS_DURING_EXECUTION",
        "solver_activity_observation": "NO_SOLVER_BOUNDARY_ENTERED",
        "active_pair_row_index": None,
        "artifacts_sha256": {},
        "resource_gate_passed": False,
        "resources": {"rss_limit_bytes": RSS_LIMIT_BYTES,
                      "output_limit_bytes": OUTPUT_LIMIT_BYTES},
        "training_run_admitted": False,
    }
    arrays = _feature_arrays(context)
    counters = run["counts"]
    solver_phase = "NO_SOLVER"
    real_solver = correspondence._solve

    def counted_solver(*args, **kwargs):
        counters["solver_entry_count"] += 1
        if solver_phase != "FORWARD_BATCH":
            counters["reverse_optimization_count"] += 1
        try:
            result = real_solver(*args, **kwargs)
        except Exception:
            counters["solver_failure_count"] += 1
            raise
        counters["solver_completion_count"] += 1
        return result

    maximum_widths: list[Fraction] = []
    current_pair_index = None
    try:
        _write_progress(output_path, resource_root, run)
        correspondence._solve = counted_solver
        for index, pair_id in enumerate(context["pair_ids"]):
            current_pair_index = index
            run["active_pair_row_index"] = index
            run["solver_activity_observation"] = "PARTIAL_PAIR_MAY_HAVE_ACTIVE_SOLVER_UNOBSERVED"
            run["timing"] = {"elapsed_seconds": time.monotonic() - started}
            _write_progress(output_path, resource_root, run)
            _check_deadline(deadline, f"pair {index} start")

            pair_indices = arrays["pair_indices"][index]
            raw_pair = context["tokens"][pair_indices]
            block = correspondence.dinov2_block_query_inputs(raw_pair)
            costs = block["costs"]
            solver_phase = "FORWARD_BATCH"
            counts_before = counters["solver_entry_count"]
            forward = correspondence_batch.fixed_query_batch_gaps(costs)
            solver_phase = "SOLVER_FREE_TRANSPOSE_AND_AUDIT"
            if counters["solver_entry_count"] - counts_before != 35:
                raise ValueError(f"pair {pair_id} did not enter exactly 35 LP solves")
            pair_features = spatial_risk.spatial_pair_features(
                costs, forward, context["m_scores"][index], context["qualities"][index],
            )
            witnesses = {
                "forward": forward,
                "transpose": correspondence_batch_profile.transpose_fixed_query_batch(forward),
            }
            correspondence_batch.verify_fixed_query_batch_gaps(witnesses["transpose"], costs.T)
            _validate_widths(witnesses["forward"])
            _validate_widths(witnesses["transpose"])
            a_index, b_index = (int(value) for value in pair_indices)
            endpoint_ids = [context["image_ids"][a_index], context["image_ids"][b_index]]
            certificate = {
                "schema_version": CERTIFICATE_SCHEMA,
                "method_version": METHOD_VERSION,
                "pair_index": index,
                "pair_id": pair_id,
                "endpoints": endpoint_ids,
                "forward": witnesses["forward"],
                "transpose": witnesses["transpose"],
            }
            certificate_path = certificate_folder / f"{index:04d}.json.gz"
            payload = gzip.compress(json.dumps(
                certificate, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8"), mtime=0)
            _write_bytes(resource_root, certificate_path, payload)

            readback = _read_certificate(certificate_path)
            if readback != certificate:
                raise ValueError(f"certificate lossless read-back mismatch: {pair_id}")
            readback_widths = _validate_certificate(
                readback, index, pair_id, endpoint_ids, costs,
            )
            readback_features = spatial_risk.spatial_pair_features(
                costs, readback["forward"], context["m_scores"][index], context["qualities"][index],
            )
            for name in ("shared_scalars", "global_gaps", "regional_gaps"):
                if not np.array_equal(pair_features[name], readback_features[name]):
                    raise ValueError(f"certificate read-back changed {name} for {pair_id}")
            arrays["costs"][index] = costs
            arrays["shared_scalars"][index] = readback_features["shared_scalars"]
            arrays["global_gaps"][index] = readback_features["global_gaps"]
            arrays["regional_gaps"][index] = readback_features["regional_gaps"]
            maximum_widths.extend(readback_widths)
            counters["completed_pair_count"] = index + 1
            run["active_pair_row_index"] = None
            run["solver_counter_status"] = "EXACT_THROUGH_COMPLETED_PAIR_BOUNDARY"
            run["solver_activity_observation"] = "NO_SOLVER_BOUNDARY_ACTIVE"
            run["timing"] = {"elapsed_seconds": time.monotonic() - started}
            _check_resources(resource_root)
            _write_progress(output_path, resource_root, run)
            _check_deadline(deadline, f"pair {index} completion")
        correspondence._solve = real_solver
        current_pair_index = None

        if (counters["completed_pair_count"] != expected_pairs
                or counters["solver_entry_count"] != expected_pairs * 35
                or counters["solver_completion_count"] != expected_pairs * 35
                or counters["solver_failure_count"] != 0
                or counters["reverse_optimization_count"] != 0):
            raise ValueError("spatial-risk full-cohort solver counters differ from the frozen contract")
        if time.monotonic() >= deadline:
            raise TimeoutError("spatial-risk feature stage exceeded its 7,200-second deadline")

        state = _fit_standardizers(arrays, context["tokens"], context["data"])
        feature_payload = _npz_payload(arrays)
        standardizer_payload = _npz_payload(_standardizer_arrays(state))
        _write_bytes(resource_root, output_path / "features.npz", feature_payload)
        _write_bytes(resource_root, output_path / "standardizers.npz", standardizer_payload)

        saved_arrays = _npz_read(output_path / "features.npz", _ARRAY_KEYS)
        saved_states = _read_standardizers(output_path)
        for name, expected in arrays.items():
            if not np.array_equal(saved_arrays[name], expected):
                raise ValueError(f"spatial-risk feature array read-back mismatch: {name}")
        for name in state:
            for field in ("mean", "scale"):
                if not np.array_equal(saved_states[name][field], state[name][field]):
                    raise ValueError(f"spatial-risk standardizer read-back mismatch: {name} {field}")

        artifacts = _artifact_bindings(output_path, expected_pairs)
        _check_resources(resource_root)
        run.update(
            status="COMPLETED",
            counts={**counters, "planned_pair_count": expected_pairs,
                    "expected_solver_call_count": expected_pairs * 35,
                    "certificate_count": expected_pairs,
                    "image_count": len(saved_arrays["image_ids"])},
            artifacts_sha256=artifacts,
            resource_gate_passed=True,
            resources=_check_resources(resource_root),
            solver_counter_status=f"EXACT_{expected_pairs * 35}_ENTRIES_AND_COMPLETIONS",
            solver_activity_observation="NO_SOLVER_BOUNDARY_ACTIVE",
            active_pair_row_index=None,
            elapsed_seconds=time.monotonic() - started,
            elapsed_scope="SOURCE_VALIDATION_THROUGH_ALL_35_LP_WITNESS_READBACKS_ARRAYS_AND_FIT_MOMENTS",
        )
        run.pop("timing", None)
        run["numerical_summary"] = _numerical_summary(maximum_widths)
        report = _summary(run, saved_arrays, saved_states, maximum_widths, artifacts)
        _write_json(resource_root, output_path / "report.json", report)
        _write_progress(output_path, resource_root, run)
        return report
    except Exception as error:
        correspondence._solve = real_solver
        status = "INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED"
        run.update(
            status=status,
            error={"type": type(error).__name__, "message": str(error)},
            failure_stage=(f"pair_{current_pair_index}" if current_pair_index is not None else "finalization"),
            solver_counter_status=(
                "EXACT_IN_PROCESS_EXCEPTION_COUNTS" if current_pair_index is not None
                else run.get("solver_counter_status")
            ),
            solver_activity_observation=(
                "PARTIAL_PAIR_FAILED_WITH_EXACT_EXCEPTION_COUNTS" if current_pair_index is not None
                else "NO_SOLVER_BOUNDARY_ACTIVE"
            ),
            active_pair_row_index=current_pair_index,
            elapsed_seconds=time.monotonic() - started,
            resource_gate_passed=False,
        )
        try:
            _write_failure_json(output_path / "run.json", run)
            report = _summary(run, None, {}, maximum_widths, {})
            _write_failure_json(output_path / "report.json", report)
        except Exception as record_error:
            raise error from record_error
        raise
    finally:
        correspondence._solve = real_solver


def _load_feature_run(folder: Path) -> dict:
    if folder.is_symlink():
        raise ValueError("spatial-risk feature folder may not be a symbolic link")
    folder = folder.resolve(strict=True)
    if not folder.is_dir() or (folder / "run.json").is_symlink():
        raise ValueError("spatial-risk feature output must be a regular directory")
    run = spatial_risk_preparation._read_json(folder / "run.json")
    if (not isinstance(run, dict) or run.get("schema_version") != RUN_SCHEMA
            or run.get("pipeline_version") != PIPELINE_VERSION
            or run.get("method_version") != METHOD_VERSION
            or run.get("stage") != "features"
            or run.get("status") not in {"RUNNING", "COMPLETED", "FAILED", "INCOMPLETE"}):
        raise ValueError("spatial-risk feature run schema, pipeline, stage, or status is invalid")
    if run.get("output_folder") != str(folder):
        raise ValueError("spatial-risk feature output path binding changed")
    if run.get("config_sha256") != _canonical_hash(run.get("config")) or run.get("config") != _config():
        raise ValueError("spatial-risk feature configuration changed")
    if run.get("input_manifest_sha256") != _canonical_hash(run.get("input_manifest")):
        raise ValueError("spatial-risk feature input manifest fingerprint mismatch")
    if run.get("current_implementation_sha256") != _canonical_hash(run.get("implementation_bindings")):
        raise ValueError("spatial-risk feature implementation fingerprint mismatch")
    _assert_implementation(run["implementation_bindings"])
    counts = run.get("counts")
    if not isinstance(counts, dict):
        raise ValueError("spatial-risk feature solver counters are invalid")
    for key in ("planned_pair_count", "completed_pair_count", "image_count", "fit_pair_count",
                "tune_pair_count", "solver_entry_count", "solver_completion_count",
                "solver_failure_count", "reverse_optimization_count"):
        if type(counts.get(key)) is not int or counts[key] < 0:
            raise ValueError(f"spatial-risk feature solver counter is invalid: {key}")
    if run["status"] == "COMPLETED":
        expected = counts["planned_pair_count"]
        numerical = run.get("numerical_summary")
        if (not isinstance(numerical, dict)
                or set(numerical) != {"maximum_normalized_width", "normalized_width_count"}
                or type(numerical.get("normalized_width_count")) is not int
                or numerical["normalized_width_count"] != expected * 68
                or type(numerical.get("maximum_normalized_width")) is not float
                or not np.isfinite(numerical["maximum_normalized_width"])
                or not 0 <= numerical["maximum_normalized_width"] <= float(MAX_NORMALIZED_WIDTH)):
            raise ValueError("completed spatial-risk feature numerical summary is invalid")
        if (counts["completed_pair_count"] != expected
                or counts["solver_entry_count"] != expected * 35
                or counts["solver_completion_count"] != expected * 35
                or counts["solver_failure_count"] != 0
                or counts["reverse_optimization_count"] != 0
                or counts.get("certificate_count") != expected
                or counts.get("image_count") != len(run.get("selected_image_ids", []))
                or run.get("solver_counter_status") != (
                    f"EXACT_{expected * 35}_ENTRIES_AND_COMPLETIONS"
                )
                or run.get("resource_gate_passed") is not True):
            raise ValueError("completed spatial-risk feature solver counters differ from the contract")
    return run


def _load_artifacts(folder: Path, run: dict) -> tuple[dict, dict]:
    expected = set(run["artifacts_sha256"])
    actual = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()
              and not path.name.endswith(".tmp")}
    if expected != actual - {"run.json", "report.json"}:
        raise ValueError("spatial-risk feature artifacts are incomplete or unexpected")
    for name, digest in run["artifacts_sha256"].items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"spatial-risk feature artifact changed: {name}")
    arrays = _npz_read(folder / "features.npz", _ARRAY_KEYS)
    standardizers = _read_standardizers(folder)
    return arrays, standardizers


def _validate_arrays(arrays: dict, context: dict, run: dict) -> None:
    count, image_count = len(context["pair_ids"]), len(context["image_ids"])
    expected_shapes = {
        "image_ids": (image_count,), "pair_ids": (count,), "pair_indices": (count, 2),
        "costs": (count, 64, 64), "shared_scalars": (count, 46),
        "global_gaps": (count, 2), "regional_gaps": (count, 32),
    }
    if any(arrays[name].shape != shape for name, shape in expected_shapes.items()):
        raise ValueError("spatial-risk feature array dimensions differ from the bound cohort")
    if (arrays["image_ids"].dtype.kind != "U" or arrays["pair_ids"].dtype.kind != "U"
            or arrays["pair_indices"].dtype != np.dtype("int64")
            or any(arrays[name].dtype != np.dtype("float64") for name in (
                "costs", "shared_scalars", "global_gaps", "regional_gaps"))):
        raise ValueError("spatial-risk feature array dtype differs from the fixed schema")
    if any(not np.isfinite(arrays[name]).all() for name in (
            "costs", "shared_scalars", "global_gaps", "regional_gaps")):
        raise ValueError("spatial-risk feature arrays must be finite")
    if (arrays["image_ids"].tolist() != context["image_ids"]
            or arrays["pair_ids"].tolist() != context["pair_ids"]
            or not np.array_equal(arrays["pair_indices"], context["pair_indices"])):
        raise ValueError("spatial-risk feature IDs or original endpoint mapping changed")
    if np.any(arrays["costs"] < 0):
        raise ValueError("spatial-risk cost matrices must be nonnegative")
    counts = run["counts"]
    if (counts["planned_pair_count"] != count or counts["image_count"] != image_count
            or counts["fit_pair_count"] != int(np.count_nonzero(context["data"]["roles"] == "FIT"))
            or counts["tune_pair_count"] != int(np.count_nonzero(context["data"]["roles"] == "TUNE"))):
        raise ValueError("spatial-risk feature counts differ from bound source rows")


def _validate_saved_report(folder: Path, run: dict, arrays: dict, states: dict) -> dict:
    report_path = folder / "report.json"
    if report_path.is_symlink() or not report_path.is_file():
        raise ValueError("completed spatial-risk feature report is missing or invalid")
    saved_report = spatial_risk_preparation._read_json(report_path)
    expected_report = _summary(run, arrays, states, [], run["artifacts_sha256"])
    if saved_report != expected_report:
        raise ValueError("spatial-risk feature report differs from its completed run and artifacts")
    return saved_report


def load_spatial_risk_features(folder) -> dict:
    """Load a completed table after source/hash/counter checks, without LP replay."""
    folder = Path(folder)
    run = _load_feature_run(folder)
    if run["status"] != "COMPLETED":
        raise ValueError("partial spatial-risk feature runs are not loadable")
    context = _load_bound_context(run["cache_folder"], time.monotonic() + TIMEOUT_SECONDS,
                                  deep=False)
    if context["manifest"] != run["input_manifest"]:
        raise ValueError("spatial-risk source/cache manifest changed")
    arrays, standardizers = _load_artifacts(folder.resolve(strict=True), run)
    _validate_arrays(arrays, context, run)
    _validate_saved_report(folder.resolve(strict=True), run, arrays, standardizers)
    return {
        "arrays": arrays, "standardizers": standardizers, "tokens": context["tokens"],
        "data": context["data"], "run": run, "plan": context["plan"],
    }


def inspect_spatial_risk_features(folder) -> dict:
    """Recompute every saved cost, feature and sparse proof without an LP solve."""
    started = time.monotonic()
    deadline = started + TIMEOUT_SECONDS
    folder = Path(folder)
    run = _load_feature_run(folder)
    if run["status"] != "COMPLETED":
        raise ValueError("full spatial-risk feature audit requires a completed run")
    context = _load_bound_context(run["cache_folder"], deadline, deep=True)
    if context["manifest"] != run["input_manifest"]:
        raise ValueError("spatial-risk source/cache manifest changed")
    output = folder.resolve(strict=True)
    arrays, states = _load_artifacts(output, run)
    _validate_arrays(arrays, context, run)
    computed = _feature_arrays(context)
    widths: list[Fraction] = []
    for index, pair_id in enumerate(context["pair_ids"]):
        _check_deadline(deadline, f"certificate audit pair {index}")
        pair_indices = context["pair_indices"][index]
        raw_pair = context["tokens"][pair_indices]
        block = correspondence.dinov2_block_query_inputs(raw_pair)
        costs = block["costs"]
        if not np.array_equal(costs, arrays["costs"][index]):
            raise ValueError(f"saved cost matrix differs from raw tokens: {pair_id}")
        path = output / "certificates" / f"{index:04d}.json.gz"
        certificate = _read_certificate(path)
        endpoints = [context["image_ids"][int(pair_indices[0])],
                     context["image_ids"][int(pair_indices[1])]]
        widths.extend(_validate_certificate(certificate, index, pair_id, endpoints, costs))
        features = spatial_risk.spatial_pair_features(
            costs, certificate["forward"], context["m_scores"][index], context["qualities"][index],
        )
        for name in ("shared_scalars", "global_gaps", "regional_gaps"):
            if not np.array_equal(features[name], arrays[name][index]):
                raise ValueError(f"saved {name} differs from its exact certificate: {pair_id}")
            computed[name][index] = features[name]
        computed["costs"][index] = costs

    if (not np.array_equal(computed["costs"], arrays["costs"])
            or not np.array_equal(computed["shared_scalars"], arrays["shared_scalars"])
            or not np.array_equal(computed["global_gaps"], arrays["global_gaps"])
            or not np.array_equal(computed["regional_gaps"], arrays["regional_gaps"])):
        raise ValueError("spatial-risk feature summary differs from full certificate audit")
    recomputed_states = _fit_standardizers(computed, context["tokens"], context["data"])
    for name in states:
        for field in ("mean", "scale"):
            if not np.array_equal(recomputed_states[name][field], states[name][field]):
                raise ValueError(f"saved FIT-only {name} standardizer differs from source rows")
    if _numerical_summary(widths) != run["numerical_summary"]:
        raise ValueError("saved numerical summary differs from the full certificate audit")
    artifacts = run["artifacts_sha256"]
    expected_report = _summary(run, arrays, states, widths, artifacts)
    report_path = output / "report.json"
    saved_report = spatial_risk_preparation._read_json(report_path)
    if saved_report != expected_report:
        raise ValueError("spatial-risk feature report differs from its saved arrays and witnesses")
    if time.monotonic() >= deadline:
        raise TimeoutError("spatial-risk feature audit exceeded its 7,200-second deadline")
    _check_resources(_resource_root(output, context["cache_folder"]))
    return expected_report


def record_spatial_risk_features_timeout(output, seconds=TIMEOUT_SECONDS) -> dict:
    """Record an interrupted child using only last durable pair-level counters."""
    if seconds != TIMEOUT_SECONDS:
        raise ValueError("spatial-risk feature timeout must use the frozen 7,200-second limit")
    folder = Path(output)
    error = {"type": "TimeoutError", "message": f"worker exceeded {seconds} seconds"}
    if not folder.exists() and not folder.is_symlink():
        return {"schema_version": REPORT_SCHEMA, "stage": "features", "status": "INCOMPLETE",
                "scientific_status": "INCOMPLETE", "report_path": None, "error": error}
    if folder.is_symlink() or not folder.is_dir() or not (folder / "run.json").is_file():
        return {"schema_version": REPORT_SCHEMA, "stage": "features", "status": "INCOMPLETE",
                "scientific_status": "INCOMPLETE", "report_path": None, "error": error}
    folder = folder.resolve(strict=True)
    run = spatial_risk_preparation._read_json(folder / "run.json")
    if (not isinstance(run, dict) or run.get("schema_version") != RUN_SCHEMA
            or run.get("pipeline_version") != PIPELINE_VERSION
            or run.get("output_folder") != str(folder)
            or run.get("status") not in {"RUNNING", "INCOMPLETE"}):
        raise ValueError("timeout target is not a running spatial-risk feature output")
    for path in folder.rglob("*.tmp"):
        path.unlink(missing_ok=True)
    (folder / "features.npz").unlink(missing_ok=True)
    (folder / "standardizers.npz").unlink(missing_ok=True)
    counts = run.get("counts", {})
    run.update(
        status="INCOMPLETE", error=error, failure_stage="parent_watchdog",
        solver_counter_status="DURABLE_LOWER_BOUNDS_PARTIAL_PAIR_UNOBSERVED",
        solver_activity_observation=(
            "PARTIAL_PAIR_MAY_HAVE_SOLVER_ENTRIES_AFTER_LAST_DURABLE_COUNTERS"
            if run.get("active_pair_row_index") is not None else "NO_ACTIVE_PAIR_AT_LAST_DURABLE_RECEIPT"
        ),
        resource_gate_passed=False,
        incomplete_feature_arrays_discarded=True,
    )
    run["artifacts_sha256"] = {}
    root = _resource_root(folder, Path(run["cache_folder"]) if run.get("cache_folder") else None)
    _write_progress(folder, root, run)
    report = {
        "schema_version": REPORT_SCHEMA, "pipeline_version": PIPELINE_VERSION,
        "method_version": METHOD_VERSION, "stage": "features", "status": "INCOMPLETE",
        "generated_at": run["generated_at"], "git_commit": run["git_commit"],
        "counts": dict(counts), "solver_counter_status": run["solver_counter_status"],
        "solver_activity_observation": run["solver_activity_observation"],
        "error": error, "training_run_admitted": False,
    }
    _write_json(root, folder / "report.json", report)
    return report
