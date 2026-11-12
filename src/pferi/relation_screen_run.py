"""Prepare, fit, and replay the fixed score-anchored relation screen."""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import gc
import io
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
import uuid
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import risk_preparation, risk_training
from . import spatial_risk_training
from .data.core import sha256_file


PIPELINE_VERSION = "pferi.relation_screen_run.1"
PLAN_SCHEMA = "pferi.relation_screen_plan.1"
PLAN_RUN_SCHEMA = "pferi.relation_screen_plan_run.1"
RUN_SCHEMA = "pferi.relation_screen_run.1"
FIT_SCHEMA = "pferi.relation_screen_fit.1"
REPORT_SCHEMA = "pferi.relation_screen_report.1"
PLAN_SECONDS = 60
PREFLIGHT_SECONDS = 60
FIT_CHILD_SECONDS = 30
REPORT_SECONDS = 60
TOTAL_SECONDS = 900
RSS_LIMIT_BYTES = 4 * 1024**3
OUTPUT_LIMIT_BYTES = 256 * 1024**2
_IMPLEMENTATION_FILES = (
    "src/pferi/relation_screen_run.py",
    "src/pferi/relation_screen.py",
    "src/pferi/spatial_risk_training.py",
    "src/pferi/spatial_risk_features.py",
    "src/pferi/spatial_risk_preparation.py",
    "src/pferi/spatial_risk.py",
    "src/pferi/risk_training.py",
    "src/pferi/risk_preparation.py",
    "src/pferi/risk.py",
    "src/pferi/io.py",
    "src/pferi/data/core.py",
    "src/pferi/data/feature_cache.py",
    "src/pferi/data/risk.py",
    "scripts/check_relation_screen.py",
)


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _relation_root() -> Path:
    return _root() / "outputs/m2/relation_screen"


def _core():
    from . import relation_screen

    return relation_screen


def _canonical_hash(value: object) -> str:
    return risk_preparation._canonical_hash(value)


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _config() -> dict:
    core = _core()
    return {
        "schema_version": "pferi.relation_screen_config.1",
        "arm_order": list(core.ARM_ORDER),
        "fold_count": 4,
        "fit_order": [
            {"fold": fold, "arm": arm}
            for fold in range(4) for arm in core.ARM_ORDER
        ],
        "l2_coefficient": core.L2,
        "coverage_points": [0.25, 0.50, 0.75],
        "max_fit_iterations": 200,
        "max_objective_evaluations": 1000,
        "fit_child_max_seconds": FIT_CHILD_SECONDS,
        "report_max_seconds": REPORT_SECONDS,
        "complete_job_max_seconds": TOTAL_SECONDS,
        "fit_objective": "normalized weighted BCE plus 0.5 * 0.001 * squared correction coefficients",
        "anchor": "proposal-routed weighted score-only affine logistic risk; correction has no intercept",
        "screen": "four grouped FIT folds; no TUNE use; fixed relation screen development gate",
        "scientific_scope": "INTERNAL_DEVELOPMENT_SCREEN_ONLY",
    }


def _code_bindings() -> dict[str, str]:
    root = _root()
    bindings = {}
    for relative in _IMPLEMENTATION_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"relation screen implementation file is missing: {relative}")
        bindings[relative] = sha256_file(path)
    return dict(sorted(bindings.items()))


def _runtime(producer_kind: str, *, configure: bool = False) -> dict:
    if producer_kind == "SYNTHETIC_TEST":
        import torch

        if configure:
            torch.set_num_threads(1)
        if torch.get_num_threads() != 1:
            raise RuntimeError("synthetic relation screen requires one Torch intra-op thread")
        return {"synthetic_fixture": True, "torch_intraop_threads": 1,
                "verification_scope": "SYNTHETIC_TEST_ONLY"}
    if producer_kind != "PINNED_DINOV2_USER_LOCAL":
        raise ValueError(f"unsupported relation screen feature producer: {producer_kind}")
    return risk_training._numerical_runtime(configure=configure)


def _runtime_versions() -> dict[str, str]:
    return risk_training._runtime_versions()


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _output_bytes(extra: Path | None = None) -> int:
    roots = [_relation_root()]
    if extra is not None:
        extra = Path(extra).resolve()
        if not any(extra == item.resolve() or item.resolve() in extra.parents for item in roots):
            roots.append(extra)
    seen: set[Path] = set()
    total = 0
    for folder in roots:
        if folder.exists():
            for item in folder.rglob("*"):
                if item.is_file() and item not in seen:
                    seen.add(item)
                    total += item.stat().st_size
    return total


def _check_resources(extra: Path | None = None, *, pending_bytes: int = 0) -> None:
    rss = _rss_bytes()
    if rss > RSS_LIMIT_BYTES:
        raise MemoryError(f"cooperative RSS ceiling exceeded: {rss} > {RSS_LIMIT_BYTES} bytes")
    size = _output_bytes(extra) + pending_bytes
    if size > OUTPUT_LIMIT_BYTES:
        raise OSError(f"cooperative output ceiling exceeded: {size} > {OUTPUT_LIMIT_BYTES} bytes")


def _check_deadline(deadline: float, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"relation screen exceeded its deadline during {stage}")


def _atomic_bytes(path: Path, payload: bytes, *, extra: Path, replace: bool = False,
                  resource_gate: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        if resource_gate:
            _check_resources(extra, pending_bytes=len(payload))
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if resource_gate:
            _check_resources(extra)
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _write_json(path: Path, value: dict, *, extra: Path, replace: bool = False,
                resource_gate: bool = True) -> None:
    _atomic_bytes(path, _json_bytes(value), extra=extra, replace=replace,
                  resource_gate=resource_gate)


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def _write_npz(path: Path, arrays: dict[str, np.ndarray], *, extra: Path) -> None:
    _atomic_bytes(path, _npz_bytes(arrays), extra=extra)


def _fresh_output(output: Path, protected: list[Path]) -> Path:
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"relation screen output already exists: {output}")
    target = output.resolve()
    for path in protected:
        path = Path(path).resolve()
        if target == path or target in path.parents or path in target.parents:
            raise ValueError(f"relation screen output overlaps protected input tree {path}")
    return target


def _feature_inputs(features_folder: Path) -> tuple[dict, dict[str, str], dict]:
    bundle, artifacts = spatial_risk_training._load_features(features_folder)
    binding = spatial_risk_training._feature_binding(features_folder, bundle, artifacts)
    return bundle, artifacts, binding


def _protected_paths(features_folder: Path, bundle: dict) -> list[Path]:
    source = bundle["plan"].get("source", {})
    values = [
        features_folder,
        Path(bundle["run"].get("cache_folder", ".")),
        Path(bundle["plan"].get("prepared_plan_folder", ".")),
        _root() / "local_data/history",
    ]
    values.extend(Path(source[key]) for key in (
        "score_folder", "target_folder", "image_root", "model_cache",
    ) if isinstance(source.get(key), str) and source[key])
    paths: list[Path] = []
    for value in values:
        try:
            resolved = value.resolve(strict=True)
        except (FileNotFoundError, OSError):
            resolved = value.resolve()
        if resolved not in paths:
            paths.append(resolved)
    return paths


def _symmetrized_arrays(bundle: dict, fit_source_rows: np.ndarray) -> tuple[dict, np.ndarray]:
    core = _core()
    arrays = bundle["arrays"]
    shared = np.asarray(arrays["shared_scalars"][fit_source_rows], dtype=np.float64)
    global_gaps = np.asarray(arrays["global_gaps"][fit_source_rows], dtype=np.float64)
    regional_gaps = np.asarray(arrays["regional_gaps"][fit_source_rows], dtype=np.float64)
    projected = core.project_features(shared, global_gaps, regional_gaps)
    return projected, projected["score"][:, 0].copy()


def _fold_json(fold: dict) -> dict:
    return {
        "fold": int(fold["fold"]),
        "train_rows": np.asarray(fold["train_rows"], dtype=np.int64).tolist(),
        "check_rows": np.asarray(fold["check_rows"], dtype=np.int64).tolist(),
        "train_weights": np.asarray(fold["train_weights"], dtype=np.float64).tolist(),
        "check_weights": np.asarray(fold["check_weights"], dtype=np.float64).tolist(),
        "held_out_groups": [[str(source), str(group)] for source, group in fold["held_out_groups"]],
        "counts": fold["counts"],
    }


def _fold_arrays(folds: list[dict]) -> list[dict]:
    return [{
        **fold,
        "train_rows": np.asarray(fold["train_rows"], dtype=np.int64),
        "check_rows": np.asarray(fold["check_rows"], dtype=np.int64),
        "train_weights": np.asarray(fold["train_weights"], dtype=np.float64),
        "check_weights": np.asarray(fold["check_weights"], dtype=np.float64),
    } for fold in folds]


def _source_plan(bundle: dict) -> tuple[dict, list[dict], dict, list[dict]]:
    core = _core()
    data = bundle["data"]
    arrays = bundle["arrays"]
    roles = np.asarray(data["roles"])
    fit_source_rows = np.flatnonzero(roles == "FIT").astype(np.int64)
    if not len(fit_source_rows) or np.any(roles[fit_source_rows] != "FIT"):
        raise ValueError("relation screen requires source-bound FIT feature rows")
    pair_ids = np.asarray(data["pair_ids"], dtype="U")
    if not np.array_equal(pair_ids, np.asarray(arrays["pair_ids"], dtype="U")):
        raise ValueError("feature pair IDs differ from the source-bound target row order")
    targets = np.asarray(data["targets"])
    proposals = np.asarray(data["proposals"])
    sources = np.asarray(data["source_labels"], dtype="U")
    endpoint_groups = data["endpoint_groups"]
    if any(len(value) != len(roles) for value in (pair_ids, targets, proposals, sources, endpoint_groups)):
        raise ValueError("source-bound relation-screen columns have different row counts")
    fit_ids = pair_ids[fit_source_rows]
    fit_targets = targets[fit_source_rows].astype(np.int64, copy=False)
    fit_proposals = proposals[fit_source_rows].astype(np.int64, copy=False)
    fit_sources = sources[fit_source_rows]
    fit_groups = [[str(part) for part in endpoint_groups[int(row)]] for row in fit_source_rows]
    if any(len(pair) != 2 for pair in fit_groups):
        raise ValueError("each source-bound relation row must have two endpoint groups")
    projected, scores = _symmetrized_arrays(bundle, fit_source_rows)
    reference_same = np.logical_xor(fit_proposals == 1, fit_targets == 1)
    producer = bundle["run"].get("producer_kind")
    if producer not in {"PINNED_DINOV2_USER_LOCAL", "SYNTHETIC_TEST"}:
        raise ValueError(f"unsupported relation screen producer: {producer}")
    folds = core.make_folds(
        fit_ids, fit_groups, fit_sources, reference_same,
        production=(producer == "PINNED_DINOV2_USER_LOCAL"),
    )
    for fold in folds:
        for key in ("train_rows", "check_rows"):
            selected = np.asarray(fold[key], dtype=np.int64)
            cells = {(int(fit_proposals[row]), int(fit_targets[row])) for row in selected}
            if cells != {(0, 0), (0, 1), (1, 0), (1, 1)}:
                raise ValueError(f"fold {fold['fold']} {key} does not support all proposal/error cells")
    if producer == "PINNED_DINOV2_USER_LOCAL":
        unique_groups = {(source, group) for source, pair in zip(fit_sources, fit_groups) for group in pair}
        if len(fit_source_rows) != 3072 or len(unique_groups) != 96 or len(set(fit_sources.tolist())) != 3:
            raise ValueError("production relation screen requires 3,072 FIT rows across 96 groups and three sources")
    row_data = {
        "source_row_indices": fit_source_rows.tolist(),
        "row_ids": fit_ids.tolist(),
        "endpoint_groups": fit_groups,
        "sources": fit_sources.tolist(),
        "targets": fit_targets.tolist(),
        "proposals": fit_proposals.tolist(),
        "reference_same": reference_same.astype(bool).tolist(),
        "scores": scores.astype(np.float64).tolist(),
    }
    return row_data, [_fold_json(fold) for fold in folds], projected, folds


def _binding_manifest(feature_binding: dict) -> dict:
    return {
        "feature_folder": feature_binding["folder"],
        "feature_artifacts_sha256": feature_binding["artifacts_sha256"],
        "feature_input_manifest_sha256": feature_binding["feature_input_manifest_sha256"],
    }


def _plan_counts(rows: dict, folds: list[dict]) -> dict:
    sources = np.asarray(rows["sources"], dtype="U")
    groups = rows["endpoint_groups"]
    return {
        "fit_pair_count": len(rows["row_ids"]),
        "fit_group_count": len({
            (source, group) for source, pair in zip(rows["sources"], groups) for group in pair
        }),
        "sources": {
            source: {
                "pair_count": int(np.count_nonzero(sources == source)),
                "group_count": len({
                    group for source_name, pair in zip(rows["sources"], groups)
                    if source_name == source for group in pair
                }),
            }
            for source in sorted(set(rows["sources"]))
        },
        "folds": [fold["counts"] for fold in folds],
    }


def _expected_fit_order() -> list[dict]:
    return _config()["fit_order"]


def _final_plan_run_record(run: dict) -> dict:
    final = dict(run)
    final["status"] = "COMPLETED"
    final.pop("final_status", None)
    return final


def _plan_report(plan: dict, run: dict, run_hash: str) -> dict:
    final = _final_plan_run_record(run)
    return {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "prepare",
        "status": final["status"],
        "generated_at": final["generated_at"],
        "git_commit": final["git_commit"],
        "plan_sha256": run.get("plan_sha256"),
        "plan_run_sha256": run_hash,
        "input_manifest": plan["input_manifest"],
        "input_manifest_sha256": plan["input_manifest_sha256"],
        "config": plan["config"],
        "config_sha256": plan["config_sha256"],
        "feature_binding": plan["feature_binding"],
        "implementation_bindings": plan["implementation_bindings"],
        "current_implementation_sha256": plan["current_implementation_sha256"],
        "runtime_versions": plan["runtime_versions"],
        "producer_kind": plan["producer_kind"],
        "synthetic_fixture": plan["synthetic_fixture"],
        "fit_pair_count": len(plan["rows"]["row_ids"]),
        "fit_group_count": len({
            (source, group)
            for source, pair in zip(plan["rows"]["sources"], plan["rows"]["endpoint_groups"])
            for group in pair
        }),
        "source_counts": plan["counts"]["sources"],
        "folds": plan["counts"]["folds"],
        "tune_rows_used": 0,
        "training_run_admitted": False,
    }


def _write_plan_failure(output: Path, error: Exception, *, started: float,
                        producer_kind: str | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    run = {
        "schema_version": PLAN_RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "prepare",
        "status": "INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
        "generated_at": risk_preparation._timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "producer_kind": producer_kind,
        "elapsed_seconds": time.monotonic() - started,
        "error": {"type": type(error).__name__, "message": str(error)},
        "artifacts_sha256": {},
    }
    _write_json(output / "run.json", run, extra=output, replace=True, resource_gate=False)
    return run


def prepare_relation_screen(features_folder, output) -> dict:
    """Persist a model-free plan bound to completed canonical feature artifacts."""
    started = time.monotonic()
    feature_folder = Path(features_folder).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"relation screen plan output already exists: {output}")
    bundle = None
    try:
        bundle, artifacts, feature_binding = _feature_inputs(feature_folder)
        protected = _protected_paths(feature_folder, bundle)
        output = _fresh_output(output, protected)
        producer = bundle["run"]["producer_kind"]
        runtime = _runtime(producer, configure=True)
        runtime_versions = _runtime_versions()
        code = _code_bindings()
        config = _config()
        rows, folds, projected, fold_values = _source_plan(bundle)
        counts = _plan_counts(rows, folds)
        manifest = {
            "feature_folder": feature_binding["folder"],
            "feature_artifacts_sha256": artifacts,
            "feature_input_manifest_sha256": feature_binding["feature_input_manifest_sha256"],
        }
        plan = {
            "schema_version": PLAN_SCHEMA,
            "pipeline_version": PIPELINE_VERSION,
            "generated_at": risk_preparation._timestamp(),
            "git_commit": risk_preparation._git_commit(_root()),
            "producer_kind": producer,
            "synthetic_fixture": producer == "SYNTHETIC_TEST",
            "features_folder": str(feature_folder),
            "feature_binding": feature_binding,
            "input_manifest": manifest,
            "input_manifest_sha256": _canonical_hash(manifest),
            "config": config,
            "config_sha256": _canonical_hash(config),
            "implementation_bindings": code,
            "current_implementation_sha256": _canonical_hash(code),
            "runtime_versions": runtime_versions,
            "numerical_runtime": runtime,
            "rows": rows,
            "folds": folds,
            "counts": counts,
            "protected_paths": [str(path) for path in protected],
            "fit_order": _expected_fit_order(),
        }
        del projected, fold_values, bundle
        bundle = None
        gc.collect()
        _check_resources(output)
        output.mkdir(parents=True, exist_ok=False)
        _write_json(output / "plan.json", plan, extra=output)
        run = {
            "schema_version": PLAN_RUN_SCHEMA,
            "pipeline_version": PIPELINE_VERSION,
            "stage": "prepare",
            "status": "REPORTING",
            "final_status": "COMPLETED",
            "generated_at": plan["generated_at"],
            "git_commit": plan["git_commit"],
            "run_id": uuid.uuid4().hex,
            "features_folder": str(feature_folder),
            "feature_binding": feature_binding,
            "input_manifest_sha256": plan["input_manifest_sha256"],
            "config_sha256": plan["config_sha256"],
            "implementation_bindings": code,
            "current_implementation_sha256": _canonical_hash(code),
            "runtime_versions": runtime_versions,
            "plan_sha256": sha256_file(output / "plan.json"),
            "artifacts_sha256": {"plan.json": sha256_file(output / "plan.json")},
            "preflight_seconds": time.monotonic() - started,
            "resources": {"peak_rss_bytes": _rss_bytes(),
                          "condition_output_bytes": _output_bytes(output),
                          "rss_limit_bytes": RSS_LIMIT_BYTES,
                          "output_limit_bytes": OUTPUT_LIMIT_BYTES},
        }
        _write_json(output / "run.json", run, extra=output)
        final_run = _final_plan_run_record(run)
        report = _plan_report(plan, run, hashlib.sha256(_json_bytes(final_run)).hexdigest())
        _write_json(output / "report.json", report, extra=output)
        if time.monotonic() - started > PLAN_SECONDS:
            raise TimeoutError(f"relation screen prepare exceeded {PLAN_SECONDS} seconds")
        _write_json(output / "run.json", final_run, extra=output, replace=True)
        return report
    except Exception as error:
        if output.exists():
            run_path = output / "run.json"
            if run_path.is_file():
                run = json.loads(run_path.read_text(encoding="utf-8"))
                run.update(
                    status="INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
                    elapsed_seconds=time.monotonic() - started,
                    error={"type": type(error).__name__, "message": str(error)},
                )
                _write_json(run_path, run, extra=output, replace=True, resource_gate=False)
            else:
                _write_plan_failure(output, error, started=started,
                                    producer_kind=(bundle or {}).get("run", {}).get("producer_kind"))
        raise


def _read_plan_files(plan_folder: Path) -> tuple[dict, dict, Path]:
    original = Path(plan_folder)
    if original.is_symlink():
        raise ValueError("relation screen plan may not be a symlink")
    folder = original.resolve(strict=True)
    if not folder.is_dir() or any(path.is_symlink() for path in folder.iterdir()):
        raise ValueError("relation screen plan must be a regular directory without symlinks")
    if {path.name for path in folder.iterdir()} != {"plan.json", "run.json", "report.json"}:
        raise ValueError("relation screen plan directory has missing or unexpected artifacts")
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if (plan.get("schema_version") != PLAN_SCHEMA
            or plan.get("pipeline_version") != PIPELINE_VERSION
            or run.get("schema_version") != PLAN_RUN_SCHEMA
            or run.get("pipeline_version") != PIPELINE_VERSION
            or run.get("stage") != "prepare" or run.get("status") != "COMPLETED"):
        raise ValueError("relation screen plan or preparation run is not completed")
    if (run.get("plan_sha256") != sha256_file(folder / "plan.json")
            or run.get("artifacts_sha256") != {"plan.json": sha256_file(folder / "plan.json")}):
        raise ValueError("relation screen plan artifact binding mismatch")
    config = _config()
    if plan.get("config") != config or plan.get("config_sha256") != _canonical_hash(config):
        raise ValueError("relation screen config changed since preparation")
    manifest = plan.get("input_manifest")
    if (manifest != _binding_manifest(plan.get("feature_binding", {}))
            or plan.get("input_manifest_sha256") != _canonical_hash(manifest)
            or run.get("input_manifest_sha256") != plan.get("input_manifest_sha256")
            or run.get("config_sha256") != plan.get("config_sha256")
            or run.get("feature_binding") != plan.get("feature_binding")
            or run.get("features_folder") != plan.get("features_folder")
            or run.get("generated_at") != plan.get("generated_at")
            or run.get("git_commit") != plan.get("git_commit")):
        raise ValueError("relation screen input manifest fingerprint mismatch")
    code = _code_bindings()
    if (plan.get("implementation_bindings") != code
            or plan.get("current_implementation_sha256") != _canonical_hash(code)
            or run.get("implementation_bindings") != code
            or run.get("current_implementation_sha256") != _canonical_hash(code)):
        raise ValueError("relation screen implementation changed since preparation")
    if run.get("runtime_versions") != plan.get("runtime_versions"):
        raise ValueError("relation screen plan runtime metadata differs from its run")
    if plan.get("counts") != _plan_counts(plan.get("rows", {}), plan.get("folds", [])):
        raise ValueError("relation screen plan counts differ from its bound rows and folds")
    if plan.get("fit_order") != _expected_fit_order():
        raise ValueError("relation screen fit order changed since preparation")
    expected_report = _plan_report(plan, run, sha256_file(folder / "run.json"))
    if ((folder / "report.json").is_symlink()
            or (folder / "report.json").read_bytes() != _json_bytes(expected_report)):
        raise ValueError("relation screen saved plan report differs from its completed plan")
    return plan, run, folder


def _load_plan(plan_folder: Path, *, validate_source: bool = True
               ) -> tuple[dict, dict, Path, dict | None, dict | None, list[dict] | None]:
    plan, run, folder = _read_plan_files(plan_folder)
    producer = plan["producer_kind"]
    if plan.get("synthetic_fixture") != (producer == "SYNTHETIC_TEST"):
        raise ValueError("relation screen producer identity and synthetic marker disagree")
    if plan.get("runtime_versions") != _runtime_versions():
        raise ValueError("relation screen runtime versions changed since preparation")
    _runtime(producer, configure=True)
    bundle = projected = fold_values = None
    if validate_source:
        bundle, artifacts, binding = _feature_inputs(Path(plan["features_folder"]))
        if binding != plan.get("feature_binding") or artifacts != binding.get("artifacts_sha256"):
            raise ValueError("canonical spatial feature inputs changed since plan preparation")
        if _binding_manifest(binding) != plan.get("input_manifest"):
            raise ValueError("relation screen source manifest changed since preparation")
        rows, folds, projected, fold_values = _source_plan(bundle)
        if rows != plan.get("rows") or folds != plan.get("folds"):
            raise ValueError("relation screen FIT rows or grouped fold allocation changed")
        protected = _protected_paths(Path(plan["features_folder"]), bundle)
        if [str(path) for path in protected] != plan.get("protected_paths"):
            raise ValueError("relation screen protected source paths changed")
        if any(folder == path or folder in path.parents or path in folder.parents for path in protected):
            raise ValueError("relation screen plan overlaps a protected source tree")
    return plan, run, folder, bundle, projected, fold_values


def inspect_relation_screen_plan(plan_folder) -> dict:
    """Verify a model-free plan against its current feature source and saved report."""
    started = time.monotonic()
    plan, run, folder, bundle, _, _ = _load_plan(Path(plan_folder))
    del bundle
    expected = _plan_report(plan, run, sha256_file(folder / "run.json"))
    saved = (folder / "report.json").read_bytes()
    if saved != _json_bytes(expected):
        raise ValueError("relation screen plan report differs from its source-bound plan")
    if time.monotonic() - started > REPORT_SECONDS:
        raise TimeoutError(f"relation screen plan inspection exceeded {REPORT_SECONDS} seconds")
    _check_resources(folder)
    return expected


def _fit_run_base(plan: dict, plan_folder: Path, output: Path, runtime: dict) -> dict:
    code = _code_bindings()
    manifest = {
        "plan_folder": str(plan_folder.resolve()),
        "plan_sha256": sha256_file(plan_folder / "plan.json"),
        "plan_run_sha256": sha256_file(plan_folder / "run.json"),
        "feature_binding": plan["feature_binding"],
    }
    return {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "fit",
        "status": "RUNNING",
        "generated_at": risk_preparation._timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "run_id": uuid.uuid4().hex,
        "run_folder": str(output.resolve()),
        "plan_folder": str(plan_folder.resolve()),
        "plan_sha256": manifest["plan_sha256"],
        "input_manifest": manifest,
        "input_manifest_sha256": _canonical_hash(manifest),
        "feature_binding": plan["feature_binding"],
        "config": plan["config"],
        "config_sha256": plan["config_sha256"],
        "implementation_bindings": code,
        "current_implementation_sha256": _canonical_hash(code),
        "runtime_versions": plan["runtime_versions"],
        "numerical_runtime": runtime,
        "fit_order": plan["fit_order"],
        "fit_results": [],
        "fit_child_max_seconds": FIT_CHILD_SECONDS,
        "report_max_seconds": REPORT_SECONDS,
        "preflight_max_seconds": PREFLIGHT_SECONDS,
        "complete_job_max_seconds": TOTAL_SECONDS,
        "resource_limits": {"rss_limit_bytes": RSS_LIMIT_BYTES,
                            "condition_output_limit_bytes": OUTPUT_LIMIT_BYTES},
        "preflight_scope": "SOURCE_PLAN_CODE_CONFIG_RUNTIME_AND_OUTPUT_PROTECTION",
        "elapsed_scope": "FIT_PARENT_AFTER_IMPORTS_INCLUDES_PREFLIGHT_ALL_SIXTEEN_IMPORT_INCLUSIVE_CHILDREN_AND_REPORT_WORKER",
        "synthetic_fixture": plan["synthetic_fixture"],
        "artifacts_sha256": {},
    }


def _child_result(folder: Path, identity: dict, *, status: str, error: dict | None,
                  process_wall_seconds: float) -> dict:
    result = {
        **identity,
        "folder": str(folder),
        "status": status,
        "process_wall_seconds": process_wall_seconds,
    }
    path = folder / "run.json"
    if path.is_file():
        child = json.loads(path.read_text(encoding="utf-8"))
        if status != "COMPLETED" and child.get("status") in {"FAILED", "INCOMPLETE"}:
            status = child["status"]
            error = child.get("error") or error
        child["parent_process_wall_seconds"] = process_wall_seconds
        if status != "COMPLETED":
            child.update(status=status, error=error or child.get("error"))
        _write_json(path, child, extra=folder, replace=True, resource_gate=False)
        result["status"] = child.get("status", status)
        if error is not None:
            result["error"] = error
        result["artifacts_sha256"] = {
            name: sha256_file(folder / name)
            for name in ("run.json", "checkpoint.npz", "predictions.npz")
            if (folder / name).is_file()
        }
    else:
        folder.mkdir(parents=True, exist_ok=True)
        child = {
            "schema_version": FIT_SCHEMA,
            "pipeline_version": PIPELINE_VERSION,
            "stage": "fit",
            "status": status,
            "fold": identity["fold"],
            "arm": identity["arm"],
            "parent_process_wall_seconds": process_wall_seconds,
            "error": error,
        }
        _write_json(path, child, extra=folder, replace=True, resource_gate=False)
        result["artifacts_sha256"] = {"run.json": sha256_file(path)}
        if error is not None:
            result["error"] = error
    return result


def fit_relation_screen(plan_folder, output) -> dict:
    """Fit the fixed sixteen-child sequence, then replay its saved check logits."""
    started = time.monotonic()
    total_deadline = started + TOTAL_SECONDS
    output = Path(output).absolute()
    plan, _, plan_folder = _read_plan_files(Path(plan_folder))
    output = _fresh_output(output, [Path(value) for value in plan["protected_paths"]] + [plan_folder])
    run = _fit_run_base(plan, plan_folder, output, {})
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "run.json", run, extra=output)
    try:
        script = _root() / "scripts/check_relation_screen.py"
        env = os.environ.copy()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[name] = "1"
        preflight_started = time.monotonic()
        preflight = subprocess.run(
            [sys.executable, str(script), "run", "--plan", str(plan_folder), "--output", str(output),
             "--preflight-worker"],
            capture_output=True, text=True, timeout=PREFLIGHT_SECONDS, env=env,
        )
        preflight_seconds = time.monotonic() - preflight_started
        if preflight.stdout:
            print(preflight.stdout, end="")
        if preflight.stderr:
            print(preflight.stderr, end="", file=sys.stderr)
        if preflight.returncode != 0:
            raise RuntimeError(f"relation screen preflight worker exited {preflight.returncode}")
        runtime = _runtime(plan["producer_kind"], configure=True)
        if _runtime_versions() != run["runtime_versions"]:
            raise ValueError("relation screen parent runtime differs from validated preflight")
        run["numerical_runtime"] = runtime
        run["preflight_seconds"] = preflight_seconds
        _write_json(output / "run.json", run, extra=output, replace=True)
        gc.collect()
        _check_resources(output)
        for identity in run["fit_order"]:
            _check_deadline(total_deadline, f"before fold {identity['fold']} arm {identity['arm']}")
            folder = output / f"fold-{identity['fold']}" / identity["arm"]
            command = [
                sys.executable, str(script), "run", "--plan", str(plan_folder), "--output", str(output),
                "--fold", str(identity["fold"]), "--arm", identity["arm"], "--fit-child",
            ]
            child_started = time.monotonic()
            try:
                child = subprocess.run(command, capture_output=True, text=True,
                                       timeout=FIT_CHILD_SECONDS, env=env)
                wall = time.monotonic() - child_started
                if child.stdout:
                    print(child.stdout, end="")
                if child.stderr:
                    print(child.stderr, end="", file=sys.stderr)
                if child.returncode == 0:
                    result = _child_result(folder, identity, status="COMPLETED", error=None,
                                           process_wall_seconds=wall)
                    if result["status"] != "COMPLETED":
                        result["status"] = "FAILED"
                        result["error"] = {"type": "ChildProcessError", "message": "child did not complete"}
                else:
                    child_run = {}
                    if (folder / "run.json").is_file():
                        child_run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                    failure = child_run.get("error") or {
                        "type": "ChildProcessError", "message": f"exit code {child.returncode}",
                    }
                    result = _child_result(folder, identity,
                                           status=child_run.get("status", "FAILED"), error=failure,
                                           process_wall_seconds=wall)
            except subprocess.TimeoutExpired:
                wall = float(FIT_CHILD_SECONDS)
                result = _child_result(
                    folder, identity, status="INCOMPLETE",
                    error={"type": "TimeoutError", "message": f"fit child exceeded {FIT_CHILD_SECONDS} seconds"},
                    process_wall_seconds=wall,
                )
            run["fit_results"].append(result)
            run["status"] = "RUNNING" if result["status"] == "COMPLETED" else result["status"]
            _check_resources(output)
            _write_json(output / "run.json", run, extra=output, replace=True, resource_gate=False)
            if result["status"] != "COMPLETED":
                run.update(
                    status=result["status"],
                    failure_stage=f"fit:{identity['fold']}:{identity['arm']}",
                    elapsed_seconds=time.monotonic() - started,
                    error=result.get("error"),
                )
                _write_json(output / "run.json", run, extra=output, replace=True, resource_gate=False)
                return run

        _check_deadline(total_deadline, "before report worker")
        run["resources"] = {"peak_rss_bytes": _rss_bytes(),
                            "condition_output_bytes": _output_bytes(output),
                            "rss_limit_bytes": RSS_LIMIT_BYTES,
                            "output_limit_bytes": OUTPUT_LIMIT_BYTES}
        run.update(status="REPORTING", elapsed_seconds=time.monotonic() - started,
                   final_status="COMPLETED")
        _write_json(output / "run.json", run, extra=output, replace=True)
        completed = subprocess.run(
            [sys.executable, str(script), "report", "--run", str(output), "--report-worker", "--finalize"],
            capture_output=True, text=True, timeout=REPORT_SECONDS, env=env,
        )
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        if completed.returncode != 0:
            raise RuntimeError(f"relation screen report worker exited {completed.returncode}")
        _check_deadline(total_deadline, "report replay")
        return json.loads((output / "run.json").read_text(encoding="utf-8"))
    except Exception as error:
        run.update(status="INCOMPLETE" if isinstance(error, (TimeoutError, subprocess.TimeoutExpired))
                   else "FAILED", failure_stage=run.get("failure_stage", "preflight_or_fit"),
                   elapsed_seconds=time.monotonic() - started,
                   error={"type": type(error).__name__, "message": str(error)})
        _write_json(output / "run.json", run, extra=output, replace=True, resource_gate=False)
        return run


def _find_fit_result(run: dict, fold: int, arm: str) -> dict | None:
    return next((item for item in run.get("fit_results", [])
                 if item.get("fold") == fold and item.get("arm") == arm), None)


def _state_arrays(state: dict, arm: str) -> dict[str, np.ndarray]:
    d = {"S": 0, "C": 45, "G": 47, "R": 77}[arm]
    anchor = {
        "anchor_coef": np.asarray(state["anchor"]["coef"], dtype=np.float64),
        "anchor_bias": np.asarray(state["anchor"]["bias"], dtype=np.float64),
        "anchor_mean": np.asarray(state["anchor"]["mean"], dtype=np.float64),
        "anchor_scale": np.asarray(state["anchor"]["scale"], dtype=np.float64),
    }
    correction = state.get("correction")
    if correction is None:
        correction = {"coef": np.empty((2, 0)), "mean": np.empty(0), "scale": np.empty(0)}
    anchor.update({
        "correction_coef": np.asarray(correction["coef"], dtype=np.float64),
        "correction_mean": np.asarray(correction["mean"], dtype=np.float64),
        "correction_scale": np.asarray(correction["scale"], dtype=np.float64),
    })
    expected = {
        "anchor_coef": (2, 1), "anchor_bias": (2,), "anchor_mean": (1,), "anchor_scale": (1,),
        "correction_coef": (2, d), "correction_mean": (d,), "correction_scale": (d,),
    }
    if any(anchor[name].dtype != np.float64 or anchor[name].shape != shape
           or not np.isfinite(anchor[name]).all() for name, shape in expected.items()):
        raise ValueError("relation screen checkpoint state has invalid shape, dtype, or values")
    if (anchor["anchor_scale"] <= 0).any() or (anchor["correction_scale"] <= 0).any():
        raise ValueError("relation screen checkpoint scale must be positive")
    return anchor


def _load_npz(path: Path, expected_keys: set[str]) -> dict[str, np.ndarray]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"relation screen artifact is missing or a symlink: {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected_keys:
            raise ValueError(f"relation screen artifact array schema mismatch: {path.name}")
        return {name: archive[name] for name in archive.files}


def _read_anchor_checkpoint(folder: Path, expected_hashes: dict | None = None) -> dict:
    run_path = folder / "run.json"
    if run_path.is_symlink() or not run_path.is_file():
        raise ValueError("completed score-anchor fit metadata is missing")
    child = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint_path = folder / "checkpoint.npz"
    if (child.get("schema_version") != FIT_SCHEMA or child.get("status") != "COMPLETED"
            or child.get("fold") != int(folder.parent.name.removeprefix("fold-"))
            or child.get("arm") != "S"):
        raise ValueError("fold score-anchor fit is not completed")
    hashes = child.get("artifacts_sha256")
    actual = {name: sha256_file(folder / name)
              for name in ("run.json", "checkpoint.npz", "predictions.npz")}
    if (hashes != {name: actual[name] for name in ("checkpoint.npz", "predictions.npz")}
            or (expected_hashes is not None and expected_hashes != actual)):
        raise ValueError("fold score-anchor artifact hash mismatch")
    saved = _load_npz(checkpoint_path, {
        "anchor_coef", "anchor_bias", "anchor_mean", "anchor_scale",
        "correction_coef", "correction_mean", "correction_scale",
    })
    _state_arrays({
        "anchor": {key: saved[f"anchor_{key}"] for key in ("coef", "bias", "mean", "scale")},
        "correction": None,
    }, "S")
    return saved


def _optimizer_adequate(optimizer: object) -> bool:
    if not isinstance(optimizer, dict):
        return False
    try:
        initial = float(optimizer["initial_objective"])
        final = float(optimizer["final_objective"])
        gradient = float(optimizer["gradient_inf_norm"])
        iterations = optimizer["iterations"]
        evaluations = optimizer["evaluations"]
        elapsed = float(optimizer["elapsed_seconds"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return (all(math.isfinite(value) for value in (initial, final, gradient))
            and math.isfinite(elapsed) and 0 <= elapsed <= FIT_CHILD_SECONDS
            and final <= initial and 0 <= gradient <= 1e-5
            and isinstance(iterations, int) and not isinstance(iterations, bool)
            and isinstance(evaluations, int) and not isinstance(evaluations, bool)
            and 0 <= iterations <= 200 and 0 < evaluations <= 1000)


def _resource_record_valid(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    expected = {
        "rss_limit_bytes": RSS_LIMIT_BYTES,
        "output_limit_bytes": OUTPUT_LIMIT_BYTES,
    }
    if any(value.get(key) != number for key, number in expected.items()):
        return False
    for key in ("peak_rss_bytes", "condition_output_bytes"):
        amount = value.get(key)
        if (isinstance(amount, bool) or not isinstance(amount, int)
                or amount < 0 or amount > expected["rss_limit_bytes" if key == "peak_rss_bytes"
                                                  else "output_limit_bytes"]):
            return False
    return True


def _validate_prediction_arrays(saved: dict, plan: dict, fold: int) -> None:
    fold_data = plan["folds"][fold]
    indices = np.asarray(fold_data["check_rows"], dtype=np.int64)
    ids = np.asarray(plan["rows"]["row_ids"], dtype="U")[indices]
    proposals = np.asarray(plan["rows"]["proposals"], dtype=np.int64)[indices]
    if (saved["row_ids"].dtype.kind != "U" or not np.array_equal(saved["row_ids"], ids)
            or saved["proposals"].dtype != np.dtype("int64")
            or not np.array_equal(saved["proposals"], proposals)
            or saved["fold"].dtype != np.dtype("int64")
            or saved["fold"].shape != (len(indices),)
            or not np.all(saved["fold"] == fold)
            or saved["logits"].dtype != np.dtype("float64")
            or saved["logits"].shape != (len(indices),)
            or not np.isfinite(saved["logits"]).all()):
        raise ValueError("saved check predictions do not match their source-bound fold rows")


def fit_relation_screen_child(plan_folder, run_folder, fold: int, arm: str) -> dict:
    """Fit one anchor or one fixed-anchor correction in its isolated child."""
    started = time.monotonic()
    deadline = started + FIT_CHILD_SECONDS
    core = _core()
    if isinstance(fold, bool) or not isinstance(fold, int) or not 0 <= fold < 4 or arm not in core.ARM_ORDER:
        raise ValueError("relation screen child fold or arm is outside the fixed condition")
    plan, _, plan_folder, bundle, projected, fold_values = _load_plan(Path(plan_folder))
    run_folder = Path(run_folder).resolve(strict=True)
    output = run_folder / f"fold-{fold}" / arm
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"relation screen fit child output already exists: {output}")
    run_path = run_folder / "run.json"
    if run_path.is_symlink() or not run_path.is_file():
        raise ValueError("relation screen fit parent metadata is missing or a symlink")
    root_run = json.loads(run_path.read_text(encoding="utf-8"))
    expected_manifest = {
        "plan_folder": str(plan_folder),
        "plan_sha256": sha256_file(plan_folder / "plan.json"),
        "plan_run_sha256": sha256_file(plan_folder / "run.json"),
        "feature_binding": plan["feature_binding"],
    }
    identity = {"fold": fold, "arm": arm}
    protected = [Path(value) for value in plan["protected_paths"]] + [plan_folder]
    if any(run_folder == path or run_folder in path.parents or path in run_folder.parents
           for path in protected):
        raise ValueError("relation screen fit run overlaps a protected source tree")
    if (root_run.get("schema_version") != RUN_SCHEMA or root_run.get("status") != "RUNNING"
            or root_run.get("run_folder") != str(run_folder)
            or root_run.get("plan_folder") != str(plan_folder)
            or root_run.get("plan_sha256") != sha256_file(plan_folder / "plan.json")
            or root_run.get("input_manifest") != expected_manifest
            or root_run.get("input_manifest_sha256") != _canonical_hash(expected_manifest)
            or root_run.get("feature_binding") != plan["feature_binding"]
            or root_run.get("config") != plan["config"]
            or root_run.get("config_sha256") != plan["config_sha256"]
            or root_run.get("fit_order") != plan["fit_order"]
            or root_run.get("synthetic_fixture") != plan["synthetic_fixture"]
            or root_run.get("implementation_bindings") != _code_bindings()
            or root_run.get("current_implementation_sha256") != _canonical_hash(_code_bindings())):
        raise ValueError("relation screen fit parent is not bound to the current plan and implementation")
    completed = root_run.get("fit_results")
    if (not isinstance(completed, list) or len(completed) >= len(plan["fit_order"])
            or plan["fit_order"][len(completed)] != identity):
        raise ValueError("relation screen child is not the next fixed fold/arm fit")
    runtime = _runtime(plan["producer_kind"], configure=True)
    if (root_run.get("runtime_versions") != _runtime_versions()
            or root_run.get("numerical_runtime") != runtime):
        raise ValueError("relation screen child runtime differs from parent preflight")
    del bundle
    gc.collect()
    _check_deadline(deadline, "imports, source validation, and projection")
    arrays = {name: np.asarray(value) for name, value in projected.items()}
    scores = arrays["score"].astype(np.float64, copy=False)
    fold_spec = fold_values[fold]
    train_rows = np.asarray(fold_spec["train_rows"], dtype=np.int64)
    check_rows = np.asarray(fold_spec["check_rows"], dtype=np.int64)
    targets = np.asarray(plan["rows"]["targets"], dtype=np.int64)
    proposals = np.asarray(plan["rows"]["proposals"], dtype=np.int64)
    train_weights = np.asarray(fold_spec["train_weights"], dtype=np.float64)
    if len(train_rows) != len(train_weights) or len(check_rows) != len(fold_spec["check_weights"]):
        raise ValueError("relation screen fold weights are not aligned to their source rows")
    check_ids = np.asarray(plan["rows"]["row_ids"], dtype="U")[check_rows]
    check_proposals = proposals[check_rows]
    fit_metadata = {
        "schema_version": FIT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "fit",
        "status": "RUNNING",
        "generated_at": risk_preparation._timestamp(),
        "git_commit": root_run["git_commit"],
        "parent_run_id": root_run["run_id"],
        "plan_sha256": root_run["plan_sha256"],
        "input_manifest_sha256": root_run["input_manifest_sha256"],
        "run_folder": str(run_folder),
        "fold": fold,
        "arm": arm,
        "config": plan["config"],
        "config_sha256": plan["config_sha256"],
        "feature_binding": plan["feature_binding"],
        "implementation_bindings": root_run["implementation_bindings"],
        "current_implementation_sha256": root_run["current_implementation_sha256"],
        "runtime_versions": root_run["runtime_versions"],
        "numerical_runtime": runtime,
        "synthetic_fixture": plan["synthetic_fixture"],
        "training_pair_count": len(train_rows),
        "check_pair_count": len(check_rows),
        "parameter_count": {"S": 4, "C": 94, "G": 98, "R": 158}[arm],
        "parameter_counts": {"S": 4, "C": 94, "G": 98, "R": 158},
        "optimizer": None,
        "zero_correction_initial_parity": None,
        "checkpoint_readback_parity": None,
        "process_wall_seconds": None,
        "elapsed_scope": "CHILD_AFTER_IMPORTS_INCLUDES_SOURCE_VALIDATION_PROJECTION_FIT_PREDICTION_CHECKPOINT_READBACK_AND_PERSISTENCE; PARENT_30S_WATCHDOG_INCLUDES_IMPORTS",
        "artifacts_sha256": {},
        "resource_limits": {"rss_limit_bytes": RSS_LIMIT_BYTES,
                            "condition_output_limit_bytes": OUTPUT_LIMIT_BYTES},
    }
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "run.json", fit_metadata, extra=run_folder)
    try:
        _check_resources(run_folder)
        if arm == "S":
            anchor = core.fit_anchor(
                scores[train_rows], targets[train_rows], proposals[train_rows], train_weights,
                max_seconds=max(0.0, deadline - time.monotonic()),
            )
            anchor_state = {key: anchor[key] for key in ("coef", "bias", "mean", "scale", "fit")}
            check_logits = np.asarray(core.predict_anchor(anchor_state, scores[check_rows], check_proposals),
                                      dtype=np.float64)
            state = {"anchor": anchor_state, "correction": None}
            optimizer = anchor["fit"]
        else:
            anchor_folder = run_folder / f"fold-{fold}" / "S"
            anchor_result = _find_fit_result(root_run, fold, "S")
            if anchor_result is None or anchor_result.get("status") != "COMPLETED":
                raise ValueError("relation correction requires its completed fold score anchor")
            saved_anchor = _read_anchor_checkpoint(anchor_folder, anchor_result["artifacts_sha256"])
            anchor_metadata = json.loads((anchor_folder / "run.json").read_text(encoding="utf-8"))
            if (anchor_metadata.get("parent_run_id") != root_run.get("run_id")
                    or anchor_metadata.get("plan_sha256") != root_run.get("plan_sha256")
                    or anchor_metadata.get("input_manifest_sha256") != root_run.get("input_manifest_sha256")
                    or anchor_metadata.get("config") != plan["config"]
                    or anchor_metadata.get("config_sha256") != plan["config_sha256"]
                    or anchor_metadata.get("feature_binding") != plan["feature_binding"]
                    or anchor_metadata.get("implementation_bindings") != root_run.get("implementation_bindings")
                    or anchor_metadata.get("runtime_versions") != root_run.get("runtime_versions")
                    or anchor_metadata.get("numerical_runtime") != runtime
                    or anchor_metadata.get("parameter_count") != 4
                    or anchor_metadata.get("parameter_counts") != {"S": 4, "C": 94, "G": 98, "R": 158}
                    or anchor_metadata.get("optimizer_adequate") is not True
                    or not _optimizer_adequate(anchor_metadata.get("optimizer"))):
                raise ValueError("fold score-anchor metadata is not bound to this completed fit")
            anchor_state = {
                **{key: saved_anchor[f"anchor_{key}"] for key in ("coef", "bias", "mean", "scale")},
                "fit": anchor_metadata["optimizer"],
            }
            offset_train = np.asarray(core.predict_anchor(
                anchor_state, scores[train_rows], proposals[train_rows],
            ), dtype=np.float64)
            offset_check = np.asarray(core.predict_anchor(
                anchor_state, scores[check_rows], check_proposals,
            ), dtype=np.float64)
            features = arrays[arm][train_rows]
            check_features = arrays[arm][check_rows]
            correction = core.fit_correction(
                features, offset_train, targets[train_rows], proposals[train_rows], train_weights,
                max_seconds=max(0.0, deadline - time.monotonic()),
            )
            correction_state = {key: correction[key] for key in ("coef", "mean", "scale", "fit")}
            zero_state = {
                "coef": np.zeros_like(correction_state["coef"]),
                "mean": correction_state["mean"],
                "scale": correction_state["scale"],
                "fit": {},
            }
            initial_logits = np.asarray(core.predict_correction(
                zero_state, check_features, offset_check, check_proposals,
            ), dtype=np.float64)
            anchor_logits = np.asarray(core.predict_anchor(
                anchor_state, scores[check_rows], check_proposals,
            ), dtype=np.float64)
            if not np.array_equal(initial_logits, anchor_logits):
                raise ValueError("zero correction does not exactly preserve the score-anchor logits")
            check_logits = np.asarray(core.predict_correction(
                correction_state, check_features, offset_check, check_proposals,
            ), dtype=np.float64)
            state = {"anchor": anchor_state, "correction": correction_state}
            optimizer = correction["fit"]
        if check_logits.shape != (len(check_rows),) or not np.isfinite(check_logits).all():
            raise FloatingPointError("relation screen check logits have invalid shape or values")
        _check_resources(run_folder)
        _check_deadline(deadline, "fit and check prediction")
        checkpoint = _state_arrays(state, arm)
        checkpoint_path = output / "checkpoint.npz"
        predictions_path = output / "predictions.npz"
        _write_npz(checkpoint_path, checkpoint, extra=run_folder)
        _write_npz(predictions_path, {
            "row_ids": check_ids.astype("U"),
            "proposals": check_proposals.astype(np.int64),
            "fold": np.full(len(check_rows), fold, dtype=np.int64),
            "logits": check_logits.astype(np.float64),
        }, extra=run_folder)
        checkpoint_readback = _load_npz(checkpoint_path, set(checkpoint))
        for name, value in checkpoint.items():
            if not np.array_equal(checkpoint_readback[name], value):
                raise ValueError(f"relation screen checkpoint read-back mismatch: {name}")
        restored_anchor = {
            **{key: checkpoint_readback[f"anchor_{key}"] for key in ("coef", "bias", "mean", "scale")},
            "fit": anchor_state["fit"],
        }
        if arm == "S":
            restored_logits = core.predict_anchor(restored_anchor, scores[check_rows], check_proposals)
        else:
            restored_offset = core.predict_anchor(restored_anchor, scores[check_rows], check_proposals)
            restored_correction = {
                **{key: checkpoint_readback[f"correction_{key}"] for key in ("coef", "mean", "scale")},
                "fit": correction_state["fit"],
            }
            restored_logits = core.predict_correction(
                restored_correction, arrays[arm][check_rows], restored_offset, check_proposals,
            )
        if not np.array_equal(check_logits, restored_logits):
            raise ValueError("checkpoint read-back changed check predictions")
        prediction_readback = _load_npz(predictions_path, {"row_ids", "proposals", "fold", "logits"})
        _validate_prediction_arrays(prediction_readback, plan, fold)
        if not np.array_equal(prediction_readback["logits"], check_logits):
            raise ValueError("relation screen prediction read-back changed check logits")
        elapsed = time.monotonic() - started
        _check_deadline(deadline, "checkpoint read-back and persistence")
        fit_metadata.update(
            status="COMPLETED",
            optimizer=optimizer,
            optimizer_adequate=_optimizer_adequate(optimizer),
            zero_correction_initial_parity=(True if arm != "S" else None),
            checkpoint_readback_parity=True,
            process_wall_seconds=elapsed,
            resources={"peak_rss_bytes": _rss_bytes(),
                       "condition_output_bytes": _output_bytes(run_folder),
                       "rss_limit_bytes": RSS_LIMIT_BYTES,
                       "output_limit_bytes": OUTPUT_LIMIT_BYTES},
            artifacts_sha256={name: sha256_file(output / name)
                              for name in ("checkpoint.npz", "predictions.npz")},
        )
        _write_json(output / "run.json", fit_metadata, extra=run_folder, replace=True)
        _check_deadline(deadline, "fit metadata persistence")
        return fit_metadata
    except Exception as error:
        fit_metadata.update(
            status="INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
            process_wall_seconds=time.monotonic() - started,
            error={"type": type(error).__name__, "message": str(error)},
            artifacts_sha256={name: sha256_file(output / name)
                              for name in ("checkpoint.npz", "predictions.npz")
                              if (output / name).is_file()},
        )
        _write_json(output / "run.json", fit_metadata, extra=run_folder,
                    replace=True, resource_gate=False)
        raise


def _validate_child_artifacts(run_folder: Path, plan: dict, run: dict) -> list[tuple[dict, dict, dict]]:
    expected_order = plan["fit_order"]
    results = run.get("fit_results")
    if not isinstance(results, list) or len(results) != len(expected_order):
        raise ValueError("relation screen run is missing one or more of sixteen fixed fits")
    if [{"fold": item.get("fold"), "arm": item.get("arm")} for item in results] != expected_order:
        raise ValueError("relation screen fit schedule changed")
    if any(item.get("status") != "COMPLETED" for item in results):
        raise ValueError("relation screen contains a failed or incomplete fit")
    expected_folders = {f"fold-{fold}" for fold in range(4)}
    if {path.name for path in run_folder.iterdir() if path.is_dir()} != expected_folders:
        raise ValueError("relation screen run has missing or unexpected fold directories")
    for fold in range(4):
        folder = run_folder / f"fold-{fold}"
        if (folder.is_symlink() or not folder.is_dir()
                or {path.name for path in folder.iterdir()} != {"S", "C", "G", "R"}
                or any(path.is_symlink() or not path.is_dir() for path in folder.iterdir())):
            raise ValueError("relation screen arm directories are missing or unexpected")
    if {path.name for path in run_folder.iterdir() if path.is_file()} not in (
            {"run.json"}, {"run.json", "report.json"}):
        raise ValueError("relation screen run has missing or unexpected root artifacts")
    loaded = []
    anchor_checkpoints: dict[int, dict[str, np.ndarray]] = {}
    for identity, result in zip(expected_order, results):
        fit_folder = run_folder / f"fold-{identity['fold']}" / identity["arm"]
        if (fit_folder.is_symlink() or not fit_folder.is_dir()
                or any(path.is_symlink() for path in fit_folder.iterdir())
                or {path.name for path in fit_folder.iterdir()} != {
                    "run.json", "checkpoint.npz", "predictions.npz",
                }):
            raise ValueError("relation screen fit folder has missing or unexpected artifacts")
        wall = result.get("process_wall_seconds")
        if (result.get("folder") != str(fit_folder)
                or isinstance(wall, bool) or not isinstance(wall, (int, float))
                or not math.isfinite(wall) or not 0 <= wall <= FIT_CHILD_SECONDS):
            raise ValueError("relation screen fit result path or child watchdog metadata differs")
        hashes = {name: sha256_file(fit_folder / name)
                  for name in ("run.json", "checkpoint.npz", "predictions.npz")}
        if hashes != result.get("artifacts_sha256"):
            raise ValueError("relation screen fit artifacts changed after fitting")
        child = json.loads((fit_folder / "run.json").read_text(encoding="utf-8"))
        if (child.get("schema_version") != FIT_SCHEMA
                or child.get("pipeline_version") != PIPELINE_VERSION
                or child.get("status") != "COMPLETED"
                or child.get("stage") != "fit"
                or child.get("parent_run_id") != run.get("run_id")
                or child.get("run_folder") != str(run_folder)
                or child.get("fold") != identity["fold"] or child.get("arm") != identity["arm"]
                or child.get("plan_sha256") != run.get("plan_sha256")
                or child.get("input_manifest_sha256") != run.get("input_manifest_sha256")
                or child.get("config") != plan["config"]
                or child.get("config_sha256") != run.get("config_sha256")
                or child.get("feature_binding") != run.get("feature_binding")
                or child.get("implementation_bindings") != run.get("implementation_bindings")
                or child.get("runtime_versions") != run.get("runtime_versions")
                or child.get("parameter_counts") != {"S": 4, "C": 94, "G": 98, "R": 158}
                or child.get("parameter_count") != {"S": 4, "C": 94, "G": 98, "R": 158}[identity["arm"]]
                or child.get("training_pair_count") != plan["folds"][identity["fold"]]["counts"]["train_rows"]
                or child.get("check_pair_count") != plan["folds"][identity["fold"]]["counts"]["check_rows"]
                or isinstance(child.get("process_wall_seconds"), bool)
                or not isinstance(child.get("process_wall_seconds"), (int, float))
                or not math.isfinite(child["process_wall_seconds"])
                or not 0 <= child["process_wall_seconds"] <= FIT_CHILD_SECONDS
                or child.get("resource_limits") != {
                    "rss_limit_bytes": RSS_LIMIT_BYTES,
                    "condition_output_limit_bytes": OUTPUT_LIMIT_BYTES,
                }
                or not _resource_record_valid(child.get("resources"))
                or child.get("checkpoint_readback_parity") is not True
                or (identity["arm"] != "S" and child.get("zero_correction_initial_parity") is not True)
                or child.get("artifacts_sha256") != {
                    "checkpoint.npz": hashes["checkpoint.npz"],
                    "predictions.npz": hashes["predictions.npz"],
                }):
            raise ValueError("relation screen fit metadata is incomplete or drifted")
        optimizer = child.get("optimizer")
        if child.get("optimizer_adequate") is not True or not _optimizer_adequate(optimizer):
            raise ValueError("relation screen optimizer was not adequately converged")
        checkpoint = _load_npz(fit_folder / "checkpoint.npz", {
            "anchor_coef", "anchor_bias", "anchor_mean", "anchor_scale",
            "correction_coef", "correction_mean", "correction_scale",
        })
        expected_state = _state_arrays({
            "anchor": {key: checkpoint[f"anchor_{key}"] for key in ("coef", "bias", "mean", "scale")},
            "correction": {key: checkpoint[f"correction_{key}"] for key in ("coef", "mean", "scale")},
        }, identity["arm"])
        anchor_state = {name: checkpoint[name] for name in (
            "anchor_coef", "anchor_bias", "anchor_mean", "anchor_scale",
        )}
        if identity["arm"] == "S":
            anchor_checkpoints[identity["fold"]] = anchor_state
        elif any(not np.array_equal(anchor_state[name], anchor_checkpoints[identity["fold"]][name])
                 for name in anchor_state):
            raise ValueError("correction checkpoint does not contain its fold's exact score anchor")
        del expected_state
        saved = _load_npz(fit_folder / "predictions.npz", {"row_ids", "proposals", "fold", "logits"})
        _validate_prediction_arrays(saved, plan, identity["fold"])
        loaded.append((identity, child, saved))
    return loaded


def _final_run_record(run: dict) -> dict:
    final = dict(run)
    final["status"] = "COMPLETED"
    final.pop("final_status", None)
    return final


def _completed_run(run_folder: Path, *, allow_reporting: bool = False
                   ) -> tuple[dict, dict, dict, list[tuple[dict, dict, dict]], Path]:
    original = Path(run_folder)
    if original.is_symlink():
        raise ValueError("relation screen run may not be a symlink")
    folder = original.resolve(strict=True)
    run_path = folder / "run.json"
    if run_path.is_symlink() or not run_path.is_file():
        raise ValueError("relation screen run metadata is missing")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    finalized = (allow_reporting and run.get("status") == "REPORTING"
                 and run.get("final_status") == "COMPLETED")
    if (run.get("schema_version") != RUN_SCHEMA or run.get("pipeline_version") != PIPELINE_VERSION
            or run.get("stage") != "fit" or (run.get("status") != "COMPLETED" and not finalized)):
        raise ValueError("relation screen run is not completed")
    if run.get("config") != _config() or run.get("config_sha256") != _canonical_hash(_config()):
        raise ValueError("relation screen run config changed")
    if (run.get("input_manifest_sha256") != _canonical_hash(run.get("input_manifest"))
            or run.get("plan_sha256") != run.get("input_manifest", {}).get("plan_sha256")):
        raise ValueError("relation screen run input binding fingerprint mismatch")
    code = _code_bindings()
    if (run.get("implementation_bindings") != code
            or run.get("current_implementation_sha256") != _canonical_hash(code)):
        raise ValueError("relation screen implementation changed since fitting")
    if run.get("runtime_versions") != _runtime_versions():
        raise ValueError("relation screen runtime versions changed since fitting")
    if (run.get("resource_limits") != {
            "rss_limit_bytes": RSS_LIMIT_BYTES,
            "condition_output_limit_bytes": OUTPUT_LIMIT_BYTES,
        } or not _resource_record_valid(run.get("resources"))):
        raise ValueError("relation screen parent resource metadata is invalid")
    plan, _, plan_folder, bundle, _, _ = _load_plan(Path(run["plan_folder"]))
    expected_manifest = {
        "plan_folder": str(plan_folder),
        "plan_sha256": sha256_file(plan_folder / "plan.json"),
        "plan_run_sha256": sha256_file(plan_folder / "run.json"),
        "feature_binding": plan["feature_binding"],
    }
    if (run.get("input_manifest") != expected_manifest
            or run.get("plan_sha256") != sha256_file(plan_folder / "plan.json")
            or run.get("feature_binding") != plan.get("feature_binding")
            or run.get("plan_folder") != str(plan_folder)
            or run.get("run_folder") != str(folder)
            or run.get("synthetic_fixture") != plan.get("synthetic_fixture")
            or run.get("fit_order") != plan.get("fit_order")
            or run.get("fit_child_max_seconds") != FIT_CHILD_SECONDS
            or run.get("report_max_seconds") != REPORT_SECONDS
            or run.get("preflight_max_seconds") != PREFLIGHT_SECONDS
            or run.get("complete_job_max_seconds") != TOTAL_SECONDS
            or run.get("resource_limits") != {
                "rss_limit_bytes": RSS_LIMIT_BYTES,
                "condition_output_limit_bytes": OUTPUT_LIMIT_BYTES,
            }):
        raise ValueError("relation screen run differs from its source-bound plan")
    runtime = _runtime(plan["producer_kind"], configure=True)
    if run.get("numerical_runtime") != runtime:
        raise ValueError("relation screen run numerical runtime differs from its source-bound plan")
    protected = [Path(value) for value in plan["protected_paths"]] + [plan_folder]
    if any(folder == path or folder in path.parents or path in folder.parents for path in protected):
        raise ValueError("relation screen run overlaps a protected source tree")
    del bundle
    loaded = _validate_child_artifacts(folder, plan, run)
    _check_resources(folder)
    return run, plan, plan_folder, loaded, folder


def _aggregate_one(core, plan: dict, logits: np.ndarray, keep: np.ndarray | None = None) -> dict:
    rows = plan["rows"]
    return core.aggregate_metrics(
        np.asarray(rows["targets"], dtype=np.int64),
        np.asarray(rows["proposals"], dtype=np.int64),
        _fold_arrays(plan["folds"]),
        logits,
        keep=keep,
    )


def _replay_report(run: dict, plan: dict, loaded: list[tuple[dict, dict, dict]],
                   run_folder: Path) -> dict:
    core = _core()
    rows = plan["rows"]
    row_count = len(rows["row_ids"])
    prediction_by_arm: dict[str, np.ndarray] = {}
    for arm in core.ARM_ORDER:
        logits = np.full(row_count, np.nan, dtype=np.float64)
        for identity, _, saved in loaded:
            if identity["arm"] != arm:
                continue
            indices = np.asarray(plan["folds"][identity["fold"]]["check_rows"], dtype=np.int64)
            logits[indices] = saved["logits"]
        prediction_by_arm[arm] = logits
    metrics_by_arm = {arm: _aggregate_one(core, plan, prediction_by_arm[arm])
                      for arm in core.ARM_ORDER}
    sources = np.asarray(rows["sources"], dtype="U")
    source_metrics = {
        source: {
            arm: _aggregate_one(core, plan, prediction_by_arm[arm], keep=(sources == source))
            for arm in core.ARM_ORDER
        }
        for source in sorted(set(sources.tolist()))
    }
    endpoint_groups = np.asarray(rows["endpoint_groups"], dtype="U")
    group_keys = sorted({
        (source, group)
        for source, endpoints in zip(rows["sources"], rows["endpoint_groups"])
        for group in endpoints
    })
    deletion_metrics = {}
    for source, group in group_keys:
        incident = (sources == source) & np.any(endpoint_groups == group, axis=1)
        deletion_metrics[json.dumps([source, group], separators=(",", ":"))] = {
            "source": source,
            "group": group,
            "removed_check_rows": int(sum(
                np.count_nonzero(incident[np.asarray(fold["check_rows"], dtype=np.int64)])
                for fold in plan["folds"]
            )),
            "metrics_by_arm": {
                arm: _aggregate_one(core, plan, prediction_by_arm[arm], keep=~incident)
                for arm in core.ARM_ORDER
            },
        }
    paired_differences = {}
    for comparator in ("S", "C", "G"):
        paired_differences[comparator] = {}
        for proposal in ("0", "1"):
            candidate = metrics_by_arm["R"][proposal]
            reference = metrics_by_arm[comparator][proposal]
            risk_differences = {}
            for coverage in ("0.25", "0.5", "0.75"):
                if candidate["risk_exact"][coverage] is None or reference["risk_exact"][coverage] is None:
                    risk_differences[coverage] = None
                else:
                    risk_differences[coverage] = str(
                        Fraction(candidate["risk_exact"][coverage])
                        - Fraction(reference["risk_exact"][coverage])
                    )
            paired_differences[comparator][proposal] = {
                "risk_exact_R_minus_comparator": risk_differences,
                "bce_R_minus_comparator": (None if candidate["bce"] is None or reference["bce"] is None
                                            else candidate["bce"] - reference["bce"]),
                "brier_R_minus_comparator": (None if candidate["brier"] is None or reference["brier"] is None
                                             else candidate["brier"] - reference["brier"]),
            }
    final_record = _final_run_record(run)
    final_hash = hashlib.sha256(_json_bytes(final_record)).hexdigest()
    return {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "report",
        "status": "COMPLETED",
        "generated_at": run["generated_at"],
        "git_commit": run["git_commit"],
        "fit_run_sha256": final_hash,
        "plan_sha256": run["plan_sha256"],
        "input_manifest": run["input_manifest"],
        "input_manifest_sha256": run["input_manifest_sha256"],
        "config": run["config"],
        "config_sha256": run["config_sha256"],
        "feature_binding": run["feature_binding"],
        "implementation_bindings": run["implementation_bindings"],
        "current_implementation_sha256": run["current_implementation_sha256"],
        "runtime_versions": run["runtime_versions"],
        "producer_kind": plan["producer_kind"],
        "synthetic_fixture": plan["synthetic_fixture"],
        "fit_pair_count": row_count,
        "check_pair_count": int(sum(len(fold["check_rows"]) for fold in plan["folds"])),
        "fit_group_count": len(group_keys),
        "aggregate_metrics_by_arm": metrics_by_arm,
        "paired_differences_R_minus_comparator": paired_differences,
        "source_metrics_by_arm": source_metrics,
        "fixed_prediction_leave_one_group_out": deletion_metrics,
        "assessment": core.assess_screen(metrics_by_arm),
        "fit_results": run["fit_results"],
        "tune_rows_used": 0,
        "model_loaded": False,
        "scientific_scope": "FIXED_M_ERROR_RISK_DEVELOPMENT_SCREEN_ONLY",
        "influence_scope": "FIXED_CHECK_PREDICTIONS_REMOVE_INCIDENT_CHECK_ROWS_WITH_ORIGINAL_FOLD_WEIGHTS; NO_REFIT",
        "tune_usage": "NONE",
        "not_evaluated": ["ANATOMICAL_EVIDENCE_VALIDITY", "PROSPECTIVE_GENERALIZATION", "M_IDENTITY_ACCURACY"],
        "additional_run_admitted": False,
    }


def relation_screen_report(run_folder, *, finalize: bool = False) -> dict:
    """Rebuild and persist the report from checked artifacts and saved logits only."""
    started = time.monotonic()
    if type(finalize) is not bool:
        raise TypeError("finalize must be a boolean")
    run, plan, _, loaded, folder = _completed_run(Path(run_folder), allow_reporting=finalize)
    expected = _replay_report(run, plan, loaded, folder)
    _check_deadline(started + REPORT_SECONDS, "saved-prediction replay")
    report_path = folder / "report.json"
    payload = _json_bytes(expected)
    if report_path.exists() or report_path.is_symlink():
        if report_path.is_symlink() or report_path.read_bytes() != payload:
            raise ValueError("saved relation screen report differs from checked run artifacts")
    else:
        _atomic_bytes(report_path, payload, extra=folder)
    if finalize:
        if run.get("status") != "REPORTING" or run.get("final_status") != "COMPLETED":
            raise ValueError("only a complete sixteen-fit reporting run can be finalized")
        _write_json(folder / "run.json", _final_run_record(run), extra=folder, replace=True)
    return expected

