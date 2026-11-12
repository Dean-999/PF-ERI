"""Prepare, run, restore, and replay the bounded global-risk diagnostic."""

from __future__ import annotations

import json
import ctypes
import math
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import safetensors
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import risk, risk_preparation as preparation
from .data import feature_cache
from .data.core import sha256_file
from .io import _atomic_write_json


PIPELINE_VERSION = "pferi.risk_training.1"
CONFIG_SCHEMA = "pferi.risk_training_config.1"
PLAN_SCHEMA = "pferi.risk_training_plan.1"
RUN_SCHEMA = "pferi.risk_training_run.1"
REPORT_SCHEMA = "pferi.risk_training_report.1"
MAX_SECONDS = 240
FIT_MAX_SECONDS = 60
MODEL_SPECS = {
    "score_logistic": ("score", None, "lbfgs", 1.0),
    "global_logistic": ("global", None, "lbfgs", 1.0),
    "global_shallow": ("global", 16, "adam", 0.01),
}
_MODEL_NAMES = tuple(MODEL_SPECS)
_EXTRA_IMPLEMENTATION_FILES = (
    "src/pferi/risk.py",
    "src/pferi/risk_training.py",
    "src/pferi/data/feature_cache.py",
    "scripts/train_risk.py",
)
_PLAN_ARTIFACTS = {"plan.json"}
_RUN_ARTIFACTS = {"config.json", "predictions.npz"} | {
    filename
    for model_name in _MODEL_NAMES
    for filename in (f"{model_name}.safetensors", f"{model_name}_standardizer.npz")
}


def _root() -> Path:
    return preparation._root()


def _implementation_bindings(root: Path) -> dict[str, str]:
    bindings = preparation._implementation_bindings(root)
    for relative in _EXTRA_IMPLEMENTATION_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"risk training implementation file is missing: {relative}")
        bindings[relative] = sha256_file(path)
    return dict(sorted(bindings.items()))


def _assert_implementation(run: dict, root: Path) -> None:
    expected = run.get("implementation_bindings")
    if not isinstance(expected, dict) or expected != _implementation_bindings(root):
        raise ValueError("risk training implementation changed since preparation")
    if run.get("current_implementation_sha256") != preparation._canonical_hash(expected):
        raise ValueError("risk training implementation fingerprint mismatch")


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "safetensors": safetensors.__version__,
        "numpy_blas_backend": np.__config__.show(mode="dicts")["Build Dependencies"]["blas"]["name"],
        "macos": platform.mac_ver()[0],
    }


def _assert_runtime_versions(expected: object) -> None:
    if expected != _runtime_versions():
        raise ValueError("risk training runtime versions changed since preparation")


def _numerical_runtime(*, configure: bool = False) -> dict:
    """Verify this local condition's calling-thread BLAS mode, not OS thread count."""
    backend = np.__config__.show(mode="dicts")["Build Dependencies"]["blas"]["name"]
    if platform.system() != "Darwin" or backend != "accelerate":
        raise RuntimeError("this frozen local trial requires the admitted macOS Accelerate backend")
    try:
        blas = ctypes.CDLL(
            "/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBLAS.dylib")
        blas.BLASSetThreading.argtypes = [ctypes.c_uint]
        blas.BLASSetThreading.restype = ctypes.c_int
        blas.BLASGetThreading.argtypes = []
        blas.BLASGetThreading.restype = ctypes.c_uint
    except (OSError, AttributeError) as error:
        raise RuntimeError("the admitted single-thread BLAS control requires macOS 15 or later") from error
    if configure:
        torch.set_num_threads(1)
        if blas.BLASSetThreading(1) != 0:
            raise RuntimeError("Accelerate rejected BLAS_THREADING_SINGLE_THREADED")
    mode = int(blas.BLASGetThreading())
    threads = torch.get_num_threads()
    if mode != 1 or threads != 1:
        raise RuntimeError("numerical runtime no longer satisfies the frozen single-thread mode")
    return {
        "numpy_blas_backend": backend,
        "accelerate_blas_threading_mode": "SINGLE_THREADED",
        "torch_intraop_threads": threads,
        "requested_environment_limits": {
            name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            )
        },
        "verification_scope": "API_READBACK_ON_CURRENT_CALLING_THREAD_NOT_OS_THREAD_COUNT",
    }


def _integer(value, name: str, lower: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer from {lower} through {upper}")
    return value


def _finite_number(value, name: str, *, lower: float, upper: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and at least {lower:g}")
    number = float(value)
    if not math.isfinite(number) or number < lower or (upper is not None and number > upper):
        limit = f" and at most {upper:g}" if upper is not None else ""
        raise ValueError(f"{name} must be finite, at least {lower:g}{limit}")
    return number


def _resolve_input_path(value: object, field: str, root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"configuration {field!r} must be a nonblank path")
    path = Path(value)
    if path.is_absolute():
        return path.resolve(strict=True)
    if ".." in path.parts:
        raise ValueError(f"configuration {field!r} may not contain parent traversal")
    return (root / path).resolve(strict=True)


def _read_config(path: Path, root: Path) -> tuple[dict, str, Path, Path]:
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(path)
    config = preparation._read_json(path)
    expected_keys = {
        "schema_version", "score_folder", "target_folder", "seed", "threads",
        "max_seconds", "fit_max_seconds", "l2", "logistic_gradient_tolerance",
        "coverages", "models",
    }
    if set(config) != expected_keys:
        raise ValueError(f"risk training config keys differ: {sorted(set(config) ^ expected_keys)}")
    if config["schema_version"] != CONFIG_SCHEMA:
        raise ValueError("risk training config schema mismatch")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int) or config["seed"] != 20261030:
        raise ValueError("risk training seed differs from the frozen protocol")
    if isinstance(config["threads"], bool) or not isinstance(config["threads"], int) or config["threads"] != 1:
        raise ValueError("risk training requires one CPU numerical thread")
    _integer(config["max_seconds"], "max_seconds", 1, MAX_SECONDS)
    _integer(config["fit_max_seconds"], "fit_max_seconds", 1, FIT_MAX_SECONDS)
    _finite_number(config["l2"], "l2", lower=0)
    _finite_number(config["logistic_gradient_tolerance"],
                   "logistic_gradient_tolerance", lower=0, upper=1e-5)
    if config["logistic_gradient_tolerance"] == 0:
        raise ValueError("logistic_gradient_tolerance must be positive")
    if config["coverages"] != [0.25, 0.5, 0.75]:
        raise ValueError("risk training coverages differ from the frozen protocol")
    models = config["models"]
    if not isinstance(models, dict) or set(models) != set(MODEL_SPECS):
        raise ValueError("risk training models differ from the frozen named candidates")
    for name, (feature_kind, hidden, optimizer, max_learning_rate) in MODEL_SPECS.items():
        item = models[name]
        if not isinstance(item, dict) or set(item) != {
                "feature_kind", "hidden_dimension", "optimizer", "learning_rate", "steps"}:
            raise ValueError(f"risk training model config fields differ for {name}")
        if (item["feature_kind"], item["hidden_dimension"], item["optimizer"]) != (
                feature_kind, hidden, optimizer):
            raise ValueError(f"risk training model identity differs for {name}")
        _integer(item["steps"], f"{name}.steps", 1, 200)
        _finite_number(item["learning_rate"], f"{name}.learning_rate",
                       lower=float(np.nextafter(0.0, 1.0)), upper=max_learning_rate)
    score_folder = _resolve_input_path(config["score_folder"], "score_folder", root)
    target_folder = _resolve_input_path(config["target_folder"], "target_folder", root)
    return config, sha256_file(path), score_folder, target_folder


def _manifest_binding(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"risk training input must be a file: {path}")
    return {"path": str(path), "sha256": sha256_file(path)}


def _source_manifest(config_path: Path, score_folder: Path, target_folder: Path,
                     score_run: dict, target_run: dict) -> dict:
    manifest = {"config": _manifest_binding(config_path)}
    for label, folder, run in (
        ("score", score_folder, score_run), ("target", target_folder, target_run),
    ):
        manifest[f"{label}:run.json"] = _manifest_binding(folder / "run.json")
        manifest[f"{label}:report.json"] = _manifest_binding(folder / "report.json")
        for name in sorted(run["artifacts_sha256"]):
            path = feature_cache._safe_cache_file(folder, name, "risk training source")
            manifest[f"{label}:artifact:{name}"] = _manifest_binding(path)
    return dict(sorted(manifest.items()))


def _role_proposal_cells(data: dict) -> dict:
    cells = {}
    for role in ("FIT", "TUNE"):
        cells[role] = {}
        for proposal in (0, 1):
            selected = (data["roles"] == role) & (data["proposals"] == proposal)
            errors = selected & (data["targets"] == 1)
            cells[role][str(proposal)] = {
                "pair_count": int(selected.sum()),
                "error_count": int(errors.sum()),
                "weight_sum": math.fsum(map(float, data["weights"][selected])),
                "error_weight": math.fsum(map(float, data["weights"][errors])),
            }
    return cells


def _parameter_counts(feature_dimensions: dict, config: dict) -> dict:
    score_dimension = feature_dimensions["score"]
    global_dimension = feature_dimensions["global"]
    hidden = config["models"]["global_shallow"]["hidden_dimension"]
    return {
        "score_logistic": 2 * (score_dimension + 1),
        "global_logistic": 2 * (global_dimension + 1),
        "global_shallow": (global_dimension + 1) * hidden + (hidden + 1) * 2,
    }


def _load_bound_sources(score_folder: Path, target_folder: Path,
                        root: Path) -> tuple[dict, dict, dict, dict]:
    score_run = preparation._load_run(score_folder, "extract", completed=True)
    target_run = preparation._load_run(target_folder, "targets", completed=True)
    current_preparation = preparation._implementation_bindings(root)
    for label, run in (("score", score_run), ("target", target_run)):
        if run.get("implementation_bindings") != current_preparation:
            raise ValueError(f"risk {label} source implementation differs from the current preparation runtime")
    if score_run.get("producer_kind") != target_run.get("producer_kind"):
        raise ValueError("risk score and target producers differ")
    global_data = risk.load_risk_learning_data(score_folder, target_folder, feature_kind="global")
    score = {
        **global_data,
        "feature_kind": "score",
        "feature_layout": "M_COSINE",
        "features": global_data["features"][:, 4304:4305],
    }
    return score_run, target_run, score, global_data


def _new_run(stage: str, status: str, *, root: Path, config_sha256: str | None,
             input_manifest: dict, implementation_bindings: dict, artifacts: dict | None = None,
             **extra) -> dict:
    run = {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": stage,
        "status": status,
        "generated_at": preparation._timestamp(),
        "git_commit": preparation._git_commit(root),
        "config_sha256": config_sha256,
        "input_manifest": input_manifest,
        "input_manifest_sha256": (preparation._canonical_hash(input_manifest)
                                  if input_manifest else None),
        "implementation_bindings": implementation_bindings,
        "current_implementation_sha256": preparation._canonical_hash(implementation_bindings),
        "runtime_versions": _runtime_versions(),
        "artifacts_sha256": artifacts or {},
        "training_run_admitted": False,
        **extra,
    }
    return run


def _artifact_hashes(folder: Path) -> dict[str, str]:
    output = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"risk training output may not contain a symbolic link: {path}")
        if path.is_file() and path.name not in {"run.json", "report.json"}:
            output[path.relative_to(folder).as_posix()] = sha256_file(path)
    return output


def _write_run(folder: Path, run: dict) -> dict:
    run["artifacts_sha256"] = _artifact_hashes(folder)
    _atomic_write_json(run, folder / "run.json")
    return run


def _write_report(folder: Path, run: dict) -> dict:
    report = _report(folder, run)
    _atomic_write_json(report, folder / "report.json")
    return report


def prepare_risk_trial(config_path, output) -> dict:
    """Write an immutable source-bound trial plan without fitting a model."""
    root = _root()
    numerical_runtime = _numerical_runtime(configure=True)
    config_path = Path(config_path).resolve(strict=True)
    config, config_sha256, score_folder, target_folder = _read_config(config_path, root)
    score_run, target_run, score, global_data = _load_bound_sources(score_folder, target_folder, root)
    source_plan = preparation._read_json(score_folder / "plan.json")
    feature_dimensions = {
        "score": int(score["features"].shape[1]),
        "global": int(global_data["features"].shape[1]),
    }
    manifest = _source_manifest(config_path, score_folder, target_folder, score_run, target_run)
    preparation._assert_manifest_current(manifest)
    implementation = _implementation_bindings(root)
    runtime_versions = _runtime_versions()
    folder = preparation._check_output(Path(output), [
        score_folder, target_folder, root / "local_data/history",
    ])
    folder.mkdir(parents=True, exist_ok=False)
    run = _new_run(
        "prepare", "RUNNING", root=root, config_sha256=config_sha256,
        input_manifest=manifest, implementation_bindings=implementation,
        runtime_versions=runtime_versions,
        numerical_runtime=numerical_runtime,
    )
    _write_run(folder, run)
    try:
        plan = {
            "schema_version": PLAN_SCHEMA,
            "pipeline_version": PIPELINE_VERSION,
            "generated_at": run["generated_at"],
            "git_commit": run["git_commit"],
            "config": config,
            "config_sha256": config_sha256,
            "input_manifest": manifest,
            "input_manifest_sha256": preparation._canonical_hash(manifest),
            "implementation_bindings": implementation,
            "current_implementation_sha256": preparation._canonical_hash(implementation),
            "runtime_versions": runtime_versions,
            "numerical_runtime": numerical_runtime,
            "score_folder": str(score_folder),
            "target_folder": str(target_folder),
            "source_score_run_sha256": sha256_file(score_folder / "run.json"),
            "source_target_run_sha256": sha256_file(target_folder / "run.json"),
            "producer_kind": score_run["producer_kind"],
            "synthetic_fixture": score_run["producer_kind"] == "SYNTHETIC_TEST",
            "scientific_scope": "GLOBAL_DIAGNOSTIC_ONLY_NOT_PRIMARY_SPATIAL_COMPARATOR",
            "input_features": {
                "score": score["feature_layout"],
                "global": global_data["feature_layout"],
            },
            "feature_dimensions": feature_dimensions,
            "parameter_counts": _parameter_counts(feature_dimensions, config),
            "counts": {
                "image_count": len(source_plan["images"]),
                "group_count": len({image["group_id"] for image in source_plan["images"].values()}),
                "pair_count": len(score["pair_ids"]),
                "fit_pair_count": int(np.sum(score["roles"] == "FIT")),
                "tune_pair_count": int(np.sum(score["roles"] == "TUNE")),
                "fit_proposal_counts": {
                    str(proposal): int(np.sum((score["roles"] == "FIT") &
                                              (score["proposals"] == proposal)))
                    for proposal in (0, 1)
                },
                "tune_proposal_counts": {
                    str(proposal): int(np.sum((score["roles"] == "TUNE") &
                                              (score["proposals"] == proposal)))
                    for proposal in (0, 1)
                },
                "role_proposal_error_cells": _role_proposal_cells(score),
            },
        }
        preparation._assert_manifest_current(manifest)
        _numerical_runtime()
        _atomic_write_json(plan, folder / "plan.json")
        run.update(status="COMPLETED", plan_sha256=sha256_file(folder / "plan.json"))
        _write_run(folder, run)
        return _write_report(folder, run)
    except Exception as error:
        run.update(status="FAILED", error={"type": type(error).__name__, "message": str(error)})
        _write_run(folder, run)
        _write_report(folder, run)
        raise


def _validate_manifest(run: dict) -> None:
    manifest = run.get("input_manifest")
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("risk training input manifest is missing")
    if run.get("input_manifest_sha256") != preparation._canonical_hash(manifest):
        raise ValueError("risk training input manifest fingerprint mismatch")
    preparation._assert_manifest_current(manifest)


def _load_trial_run(folder: Path, *, stage: str | None = None,
                    completed: bool = False) -> dict:
    folder = Path(folder).resolve(strict=True)
    run = preparation._read_json(folder / "run.json")
    if run.get("schema_version") != RUN_SCHEMA or run.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("risk training run schema or pipeline version mismatch")
    if stage is not None and run.get("stage") != stage:
        raise ValueError(f"risk training run must be stage {stage!r}")
    if run.get("status") not in {"RUNNING", "COMPLETED", "FAILED", "INCOMPLETE"}:
        raise ValueError("risk training run status is invalid")
    if completed and run["status"] != "COMPLETED":
        raise ValueError(f"risk training {run.get('stage')} run is not COMPLETED")
    _assert_runtime_versions(run.get("runtime_versions"))
    _validate_manifest(run) if run.get("input_manifest") else None
    _assert_implementation(run, _root())
    artifacts = run.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("risk training artifact hashes are missing")
    expected = _PLAN_ARTIFACTS if run.get("stage") == "prepare" else _RUN_ARTIFACTS
    if run.get("status") == "COMPLETED" and set(artifacts) != expected:
        raise ValueError("completed risk training artifacts are incomplete or unexpected")
    for name, expected_hash in artifacts.items():
        path = feature_cache._safe_cache_file(folder, name, "risk training artifact")
        if sha256_file(path) != expected_hash:
            raise ValueError(f"risk training artifact changed: {name}")
    if (folder / "report.json").is_file() and preparation._read_json(folder / "report.json") != _report(folder, run):
        raise ValueError("risk training report differs from its saved run and artifacts")
    if run["status"] in {"COMPLETED", "FAILED", "INCOMPLETE"} and not (folder / "report.json").is_file():
        raise ValueError("risk training report is missing")
    return run


def _load_plan(plan_folder: Path) -> tuple[dict, Path]:
    plan_folder = Path(plan_folder).resolve(strict=True)
    run = _load_trial_run(plan_folder, stage="prepare", completed=True)
    plan = preparation._read_json(plan_folder / "plan.json")
    if (plan.get("schema_version") != PLAN_SCHEMA
            or plan.get("pipeline_version") != PIPELINE_VERSION
            or run.get("plan_sha256") != sha256_file(plan_folder / "plan.json")):
        raise ValueError("risk training plan schema or run binding mismatch")
    if (plan.get("input_manifest_sha256") != run.get("input_manifest_sha256")
            or plan.get("implementation_bindings") != run.get("implementation_bindings")
            or plan.get("config_sha256") != run.get("config_sha256")
            or plan.get("runtime_versions") != run.get("runtime_versions")):
        raise ValueError("risk training plan differs from its run metadata")
    return plan, plan_folder


def _atomic_npz(path: Path, **arrays) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_safetensors(path: Path, tensors: dict, metadata: dict[str, str]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".safetensors", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.unlink()
        save_file(tensors, str(temporary), metadata=metadata)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _model_metadata(name: str, config: dict, plan: dict, run: dict) -> dict[str, str]:
    item = config["models"][name]
    return {
        "checkpoint_schema": "pferi.risk_training_checkpoint.1",
        "model_name": name,
        "feature_kind": item["feature_kind"],
        "feature_layout": plan["input_features"][item["feature_kind"]],
        "input_dimension": str(plan["feature_dimensions"][item["feature_kind"]]),
        "hidden_dimension": "null" if item["hidden_dimension"] is None else str(item["hidden_dimension"]),
        "source_plan_sha256": run["plan_sha256"],
        "source_score_run_sha256": plan["source_score_run_sha256"],
        "source_target_run_sha256": plan["source_target_run_sha256"],
        "config_sha256": run["config_sha256"],
        "implementation_sha256": run["current_implementation_sha256"],
        "runtime_versions": json.dumps(run["runtime_versions"], sort_keys=True, separators=(",", ":")),
    }


def _save_checkpoint(folder: Path, name: str, fitted: dict, config: dict,
                     plan: dict, run: dict) -> None:
    model = fitted["model"]
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    _atomic_safetensors(folder / f"{name}.safetensors", state,
                        _model_metadata(name, config, plan, run))
    standardizer = fitted["standardizer"]
    _atomic_npz(folder / f"{name}_standardizer.npz",
                mean=np.asarray(standardizer["mean"], dtype=np.float64),
                scale=np.asarray(standardizer["scale"], dtype=np.float64))


def _predict(model, standardizer: dict, features: np.ndarray, proposals: np.ndarray) -> np.ndarray:
    transformed = risk.transform_features(features, standardizer)
    with torch.no_grad():
        logits = model._predict_validated(
            torch.from_numpy(transformed), torch.from_numpy(proposals.astype(np.int64, copy=False)),
        ).cpu().numpy()
    if logits.dtype != np.float64 or not np.isfinite(logits).all():
        raise FloatingPointError("risk trial produced invalid prediction logits")
    return logits


def _constant_logits(priors: dict[str, float | None], proposals: np.ndarray) -> np.ndarray:
    values = np.empty(len(proposals), dtype=np.float64)
    for proposal in (0, 1):
        prior = priors[str(proposal)]
        if prior is None:
            raise ValueError(f"FIT constant prior is unsupported for proposal {proposal}")
        if prior == 0:
            logit = -math.inf
        elif prior == 1:
            logit = math.inf
        else:
            logit = math.log(prior) - math.log1p(-prior)
        values[proposals == proposal] = logit
    return values


def _check_deadline(deadline: float, *, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"risk training exceeded configured deadline during {stage}")


def run_risk_trial(plan_folder, output) -> dict:
    """Fit final candidate checkpoints on FIT, then save TUNE predictions."""
    started = time.monotonic()
    numerical_runtime = _numerical_runtime(configure=True)
    plan, plan_folder = _load_plan(Path(plan_folder))
    root = _root()
    config_path = Path(plan["input_manifest"]["config"]["path"])
    config, config_sha256, score_folder, target_folder = _read_config(config_path, root)
    if config != plan["config"] or config_sha256 != plan["config_sha256"]:
        raise ValueError("risk training config differs from the prepared plan")
    if str(score_folder) != plan["score_folder"] or str(target_folder) != plan["target_folder"]:
        raise ValueError("risk training source folders differ from the prepared plan")
    score_run, _, score, global_data = _load_bound_sources(score_folder, target_folder, root)
    manifest = dict(plan["input_manifest"])
    manifest["risk_training_plan"] = _manifest_binding(plan_folder / "plan.json")
    manifest["risk_training_plan_run"] = _manifest_binding(plan_folder / "run.json")
    manifest["risk_training_plan_report"] = _manifest_binding(plan_folder / "report.json")
    preparation._assert_manifest_current(manifest)
    implementation = _implementation_bindings(root)
    if implementation != plan["implementation_bindings"]:
        raise ValueError("risk training implementation changed after plan preparation")
    folder = preparation._check_output(Path(output), [
        plan_folder, score_folder, target_folder, root / "local_data/history",
    ])
    folder.mkdir(parents=True, exist_ok=False)
    deadline = started + config["max_seconds"]
    run = _new_run(
        "run", "RUNNING", root=root, config_sha256=config_sha256,
        input_manifest=manifest, implementation_bindings=implementation,
        plan_folder=str(plan_folder), plan_sha256=sha256_file(plan_folder / "plan.json"),
        source_score_run_sha256=sha256_file(score_folder / "run.json"),
        source_target_run_sha256=sha256_file(target_folder / "run.json"),
        producer_kind=score_run["producer_kind"],
        synthetic_fixture=score_run["producer_kind"] == "SYNTHETIC_TEST",
        scientific_scope="GLOBAL_DIAGNOSTIC_ONLY_NOT_PRIMARY_SPATIAL_COMPARATOR",
        fit_constant_risks=None,
        models={},
        numerical_runtime=numerical_runtime,
    )
    _write_run(folder, run)
    try:
        _atomic_write_json(config, folder / "config.json")
        _write_run(folder, run)
        _check_deadline(deadline, stage="source validation and config persistence")
        features_by_kind = {"score": score["features"], "global": global_data["features"]}
        logits = {}
        for name in _MODEL_NAMES:
            _check_deadline(deadline, stage=f"{name} setup")
            item = config["models"][name]
            remaining = deadline - time.monotonic()
            fit_seconds = min(config["fit_max_seconds"], remaining)
            if fit_seconds <= 0:
                raise TimeoutError(f"risk training exceeded configured deadline before {name}")
            fitted = risk.fit_risk_head(
                features_by_kind[item["feature_kind"]], score["targets"], score["proposals"],
                score["weights"], score["roles"], hidden_dimension=item["hidden_dimension"],
                steps=item["steps"], learning_rate=item["learning_rate"], l2=config["l2"],
                seed=config["seed"], max_seconds=fit_seconds, optimizer=item["optimizer"],
            )
            _check_deadline(deadline, stage=f"{name} fit")
            logits[name] = _predict(fitted["model"], fitted["standardizer"],
                                    features_by_kind[item["feature_kind"]], score["proposals"])
            _check_deadline(deadline, stage=f"{name} prediction")
            _save_checkpoint(folder, name, fitted, config, plan, run)
            _check_deadline(deadline, stage=f"{name} checkpoint persistence")
            gradient_norm = float(fitted["final_gradient_inf_norm"])
            run["models"][name] = {
                "feature_kind": item["feature_kind"],
                "feature_layout": plan["input_features"][item["feature_kind"]],
                "input_dimension": int(features_by_kind[item["feature_kind"]].shape[1]),
                "hidden_dimension": item["hidden_dimension"],
                "optimizer": item["optimizer"],
                "steps_configured": item["steps"],
                "learning_rate": item["learning_rate"],
                "initial_loss": float(fitted["initial_loss"]),
                "final_loss": float(fitted["final_loss"]),
                "optimizer_iterations": int(fitted["optimizer_iterations"]),
                "optimizer_evaluations": int(fitted["optimizer_evaluations"]),
                "objective_evaluations": int(fitted["objective_evaluations"]),
                "final_gradient_inf_norm": gradient_norm if math.isfinite(gradient_norm) else None,
                "final_gradient_status": "FINITE" if math.isfinite(gradient_norm) else "INFINITE",
            }
            _write_run(folder, run)
        _check_deadline(deadline, stage="FIT-only constant controls")
        priors = risk.fit_constant_risks(
            score["targets"], score["proposals"], score["weights"], score["roles"],
        )
        if any(priors[key] is None for key in ("0", "1")):
            raise ValueError("FIT rows must support both proposal-wise constant controls")
        logits["fit_constant"] = _constant_logits(priors, score["proposals"])
        predictions = {
            "pair_ids": np.asarray(score["pair_ids"], dtype="U"),
            "targets": score["targets"].astype(np.int64, copy=False),
            "proposals": score["proposals"].astype(np.int64, copy=False),
            "weights": score["weights"].astype(np.float64, copy=False),
            "roles": score["roles"].astype("U", copy=False),
            **{f"{name}_logits": values.astype(np.float64, copy=False)
               for name, values in logits.items()},
        }
        predictions.update({
            f"{name}_probabilities": risk._sigmoid(values).astype(np.float64, copy=False)
            for name, values in logits.items()
        })
        _check_deadline(deadline, stage="prediction persistence")
        run["fit_constant_risks"] = priors
        _atomic_npz(folder / "predictions.npz", **predictions)
        _check_deadline(deadline, stage="prediction persistence")
        run.update(
            status="COMPLETED",
            elapsed_seconds=time.monotonic() - started,
            max_seconds=config["max_seconds"],
            fit_max_seconds=config["fit_max_seconds"],
            model_seed=config["seed"],
            numerical_threads=torch.get_num_threads(),
            numerical_runtime=_numerical_runtime(),
        )
        _write_run(folder, run)
        report = _write_report(folder, run)
        run["elapsed_seconds"] = time.monotonic() - started
        _write_run(folder, run)
        _check_deadline(deadline, stage="report generation")
        return report
    except TimeoutError as error:
        run.update(status="INCOMPLETE", error={"type": type(error).__name__, "message": str(error)})
        _write_run(folder, run)
        _write_report(folder, run)
        raise
    except Exception as error:
        run.update(status="FAILED", error={"type": type(error).__name__, "message": str(error)})
        _write_run(folder, run)
        _write_report(folder, run)
        raise


def _read_npz(path: Path, expected: dict[str, tuple[tuple[int, ...] | None, np.dtype]]) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(expected):
            raise ValueError(f"risk training NPZ arrays differ: {path.name}")
        values = {name: archive[name] for name in expected}
    for name, (shape, dtype) in expected.items():
        value = values[name]
        dtype_matches = value.dtype.kind == "U" if dtype.kind == "U" else value.dtype == dtype
        if not dtype_matches or (shape is not None and value.shape != shape):
            raise ValueError(f"risk training array shape or dtype mismatch: {path.name}:{name}")
    return values


def _bound_data(plan: dict) -> dict:
    score = risk.load_risk_learning_data(
        plan["score_folder"], plan["target_folder"], feature_kind="score",
    )
    return score


def _load_predictions(folder: Path, run: dict, score: dict) -> dict:
    count = len(score["pair_ids"])
    expected = {
        "pair_ids": ((count,), np.dtype("U")),
        "targets": ((count,), np.dtype("int64")),
        "proposals": ((count,), np.dtype("int64")),
        "weights": ((count,), np.dtype("float64")),
        "roles": ((count,), np.dtype("U")),
    }
    for name in (*_MODEL_NAMES, "fit_constant"):
        expected[f"{name}_logits"] = ((count,), np.dtype("float64"))
        expected[f"{name}_probabilities"] = ((count,), np.dtype("float64"))
    saved = _read_npz(folder / "predictions.npz", expected)
    bound = {
        "pair_ids": np.asarray(score["pair_ids"], dtype="U"),
        "targets": score["targets"].astype(np.int64, copy=False),
        "proposals": score["proposals"].astype(np.int64, copy=False),
        "weights": score["weights"].astype(np.float64, copy=False),
        "roles": score["roles"].astype("U", copy=False),
    }
    for key, values in bound.items():
        if not np.array_equal(saved[key], values):
            raise ValueError(f"risk training saved predictions differ from bound targets at {key}")
    for name in (*_MODEL_NAMES, "fit_constant"):
        logits = saved[f"{name}_logits"]
        probabilities = saved[f"{name}_probabilities"]
        if np.isnan(logits).any() or not np.isfinite(probabilities).all():
            raise ValueError(f"risk training predictions contain invalid values: {name}")
        if name in _MODEL_NAMES and not np.isfinite(logits).all():
            raise ValueError(f"learned risk logits must be finite: {name}")
        if not np.array_equal(probabilities, risk._sigmoid(logits)):
            raise ValueError(f"risk training probabilities differ from saved logits: {name}")
    fit_priors = risk.fit_constant_risks(
        score["targets"], score["proposals"], score["weights"], score["roles"],
    )
    if run.get("fit_constant_risks") != fit_priors:
        raise ValueError("saved FIT constant priors differ from bound FIT rows")
    if not np.array_equal(saved["fit_constant_logits"], _constant_logits(
            fit_priors, score["proposals"])):
        raise ValueError("risk training constant predictions differ from their saved FIT priors")
    return saved


def _serializable_metrics(metrics: dict[str, dict]) -> dict[str, dict]:
    output = {}
    for proposal, values in metrics.items():
        row = dict(values)
        bce = row.get("bce")
        if values["status"] == "UNSUPPORTED":
            row["bce_status"] = "UNSUPPORTED"
        elif math.isinf(bce):
            row["bce"] = None
            row["bce_status"] = "INFINITE"
        else:
            row["bce_status"] = "FINITE"
        output[proposal] = row
    return output


def _expected_risks(metrics: dict[str, dict], coverages: list[float]) -> dict[str, float | None]:
    output = {}
    if metrics["status"] == "UNSUPPORTED":
        return {str(coverage): None for coverage in coverages}
    for coverage in coverages:
        output[str(coverage)] = risk.risk_at_coverage(metrics["curve"], coverage)
    return output


def _disposition(expected: dict, models: dict, tolerance: float) -> tuple[str, str | None, dict]:
    coverages = ("0.25", "0.5", "0.75")
    means = {}
    for name in ("global_logistic", "global_shallow"):
        values = [expected[name][proposal][coverage]
                  for proposal in ("0", "1") for coverage in coverages]
        means[name] = math.fsum(values) / 6 if all(value is not None for value in values) else None
    selected = None
    if means["global_logistic"] is not None and means["global_shallow"] is not None:
        selected = ("global_logistic" if means["global_logistic"] <= means["global_shallow"]
                    else "global_shallow")
    stationarity_ok = all(
        models[name]["final_gradient_status"] == "FINITE"
        and models[name]["final_gradient_inf_norm"] <= tolerance
        for name in ("score_logistic", "global_logistic")
    )
    if not stationarity_ok:
        disposition = "INCONCLUSIVE_OPTIMIZATION"
    elif selected is None:
        disposition = "MIXED_OR_INCONCLUSIVE_GLOBAL_CONDITION"
    else:
        controls = ("score_logistic", "fit_constant")
        cells = [(proposal, coverage) for proposal in ("0", "1") for coverage in coverages]
        values_known = all(
            expected[name][proposal][coverage] is not None
            for name in ("global_logistic", "global_shallow", *controls)
            for proposal, coverage in cells
        )
        if values_known:
            advantage = True
            for control in controls:
                for proposal in ("0", "1"):
                    comparisons = [
                        expected[selected][proposal][coverage] <= expected[control][proposal][coverage]
                        for coverage in coverages
                    ]
                    if not all(comparisons) or not any(
                            expected[selected][proposal][coverage] < expected[control][proposal][coverage]
                            for coverage in coverages):
                        advantage = False
            no_advantage = all(
                expected[global_name][proposal][coverage] >= expected[control][proposal][coverage]
                for global_name in ("global_logistic", "global_shallow")
                for control in controls
                for proposal, coverage in cells
            )
            if advantage:
                disposition = "DESCRIPTIVE_GLOBAL_ADVANTAGE"
            elif no_advantage:
                disposition = "NO_ADVANTAGE_UNDER_FIXED_GLOBAL_CONDITION"
            else:
                disposition = "MIXED_OR_INCONCLUSIVE_GLOBAL_CONDITION"
        else:
            disposition = "MIXED_OR_INCONCLUSIVE_GLOBAL_CONDITION"
    return disposition, selected, means


def _completed_report(folder: Path, run: dict) -> dict:
    if run["stage"] == "prepare":
        plan = preparation._read_json(folder / "plan.json")
        return {
            "schema_version": REPORT_SCHEMA,
            "pipeline_version": PIPELINE_VERSION,
            "stage": "prepare",
            "computational_status": run["status"],
            "generated_at": run["generated_at"],
            "git_commit": run["git_commit"],
            "config_sha256": run["config_sha256"],
            "input_manifest_sha256": run["input_manifest_sha256"],
            "current_implementation_sha256": run["current_implementation_sha256"],
            "runtime_versions": run["runtime_versions"],
            "numerical_runtime": run["numerical_runtime"],
            "producer_kind": plan["producer_kind"],
            "synthetic_fixture": plan["synthetic_fixture"],
            "counts": plan["counts"],
            "feature_dimensions": plan["feature_dimensions"],
            "parameter_counts": plan["parameter_counts"],
            "planned_models": plan["config"]["models"],
            "compute_budget": {
                "max_seconds": plan["config"]["max_seconds"],
                "fit_max_seconds": plan["config"]["fit_max_seconds"],
                "threads": plan["config"]["threads"],
            },
            "scientific_scope": plan["scientific_scope"],
            "training_run_admitted": False,
            "calibration_test_evaluation": "NOT_EVALUATED",
        }
    plan_folder = Path(run["plan_folder"]).resolve(strict=True)
    plan, _ = _load_plan(plan_folder)
    score = _bound_data(plan)
    saved = _load_predictions(folder, run, score)
    role_metrics = {}
    expected = {}
    for role in ("FIT", "TUNE"):
        selected_role = score["roles"] == role
        role_metrics[role] = {}
        for name in (*_MODEL_NAMES, "fit_constant"):
            metric = risk.risk_metrics(
                saved[f"{name}_logits"][selected_role], score["targets"][selected_role],
                score["proposals"][selected_role], score["weights"][selected_role],
            )
            role_metrics[role][name] = _serializable_metrics(metric)
            if role == "TUNE":
                expected[name] = {
                    proposal: _expected_risks(metric[proposal], plan["config"]["coverages"])
                    for proposal in ("0", "1")
                }
    disposition, selected, means = _disposition(expected, run["models"],
                                                plan["config"]["logistic_gradient_tolerance"])
    return {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "run",
        "computational_status": run["status"],
        "generated_at": run["generated_at"],
        "git_commit": run["git_commit"],
        "config_sha256": run["config_sha256"],
        "input_manifest_sha256": run["input_manifest_sha256"],
        "current_implementation_sha256": run["current_implementation_sha256"],
        "runtime_versions": run["runtime_versions"],
        "numerical_runtime": run["numerical_runtime"],
        "producer_kind": run["producer_kind"],
        "synthetic_fixture": run["synthetic_fixture"],
        "counts": plan["counts"],
        "feature_dimensions": plan["feature_dimensions"],
        "parameter_counts": plan["parameter_counts"],
        "models": run["models"],
        "fit_constant_risks": run["fit_constant_risks"],
        "fit_metrics": role_metrics["FIT"],
        "tune_metrics": role_metrics["TUNE"],
        "fit_metrics_scope": "TRAINING_DIAGNOSTICS_NOT_EVALUATION",
        "expected_risk_at_coverage": expected,
        "global_candidate_selection_mean": means,
        "selected_global_model": selected,
        "comparative_disposition": disposition,
        "selection_role": "TUNE",
        "scientific_scope": run["scientific_scope"],
        "tune_is_exposed_development": True,
        "calibration_test_evaluation": "NOT_EVALUATED",
        "training_run_admitted": False,
    }


def _report(folder: Path, run: dict) -> dict:
    if run["status"] == "COMPLETED":
        return _completed_report(folder, run)
    return {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": run.get("stage"),
        "computational_status": run.get("status"),
        "generated_at": run.get("generated_at"),
        "git_commit": run.get("git_commit"),
        "config_sha256": run.get("config_sha256"),
        "input_manifest_sha256": run.get("input_manifest_sha256"),
        "current_implementation_sha256": run.get("current_implementation_sha256"),
        "runtime_versions": run.get("runtime_versions"),
        "comparative_disposition": "NOT_EVALUATED",
        "training_run_admitted": False,
        "error": run.get("error"),
    }


def regenerate_risk_trial_report(folder) -> dict:
    """Verify run artifacts and replay metrics without loading a checkpoint."""
    folder = Path(folder).resolve(strict=True)
    run = _load_trial_run(folder)
    saved_report = folder / "report.json"
    return preparation._read_json(saved_report) if saved_report.is_file() else _report(folder, run)


def _checkpoint_paths(folder: Path, model_name: str) -> tuple[Path, Path]:
    if model_name not in MODEL_SPECS:
        raise ValueError(f"unknown risk training model: {model_name}")
    return folder / f"{model_name}.safetensors", folder / f"{model_name}_standardizer.npz"


def load_risk_trial_checkpoint(run_folder, model_name: str) -> dict:
    """Restore one strictly bound completed diagnostic checkpoint."""
    folder = Path(run_folder).resolve(strict=True)
    run = _load_trial_run(folder, stage="run", completed=True)
    plan, _ = _load_plan(Path(run["plan_folder"]))
    config = plan["config"]
    item = config["models"].get(model_name)
    checkpoint_path, standardizer_path = _checkpoint_paths(folder, model_name)
    model_meta = _model_metadata(model_name, config, plan, run)
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
        if metadata != model_meta:
            raise ValueError("risk checkpoint metadata differs from its bound trial")
    state = load_file(str(checkpoint_path), device="cpu")
    input_dimension = plan["feature_dimensions"][item["feature_kind"]]
    model = risk.ProposalRiskHead(input_dimension, item["hidden_dimension"])
    expected_state = model.state_dict()
    if set(state) != set(expected_state):
        raise ValueError("risk checkpoint tensor names differ from the model architecture")
    for name, expected in expected_state.items():
        value = state[name]
        if (value.shape != expected.shape or value.dtype != torch.float64
                or value.layout != torch.strided or value.device.type != "cpu"
                or not torch.isfinite(value).all()):
            raise ValueError(f"risk checkpoint tensor shape/dtype/layout mismatch: {name}")
    model.load_state_dict(state, strict=True)
    arrays = _read_npz(standardizer_path, {
        "mean": ((input_dimension,), np.dtype("float64")),
        "scale": ((input_dimension,), np.dtype("float64")),
    })
    if (not np.isfinite(arrays["mean"]).all() or not np.isfinite(arrays["scale"]).all()
            or np.any(arrays["scale"] <= 0)):
        raise ValueError("risk checkpoint standardizer values are invalid")
    return {
        "model": model,
        "standardizer": arrays,
        "metadata": {
            **model_meta,
            "training": run["models"][model_name],
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "standardizer_sha256": sha256_file(standardizer_path),
        },
    }


def record_risk_training_timeout(output, stage: str, seconds: int) -> dict:
    """Preserve partial files while invalidating a timed-out preparation or run."""
    if stage not in {"prepare", "run"}:
        raise ValueError(f"unknown risk training timeout stage: {stage}")
    seconds = _integer(seconds, "seconds", 1, MAX_SECONDS)
    folder = Path(output).absolute()
    if folder.is_symlink():
        raise ValueError(f"risk training timeout output may not be a symbolic link: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    run_path = folder / "run.json"
    if run_path.is_file():
        run = preparation._read_json(run_path)
        if run.get("schema_version") != RUN_SCHEMA or run.get("stage") != stage:
            raise ValueError("timed-out risk training output belongs to another stage")
    else:
        root = _root()
        implementation = _implementation_bindings(root)
        run = _new_run(stage, "INCOMPLETE", root=root, config_sha256=None,
                       input_manifest={}, implementation_bindings=implementation)
    run.update(
        status="INCOMPLETE",
        error={"type": "TimeoutError", "message": f"risk training {stage} exceeded {seconds} seconds"},
        timeout_seconds=seconds,
    )
    _write_run(folder, run)
    return _write_report(folder, run)
