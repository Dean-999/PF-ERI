"""Run and replay the fixed twelve-fit spatial-risk comparison."""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import gc
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import risk, risk_preparation, risk_training, spatial_risk
from .data.core import sha256_file


PIPELINE_VERSION = "pferi.spatial_risk_training.1"
RUN_SCHEMA = "pferi.spatial_risk_training_run.1"
FIT_SCHEMA = "pferi.spatial_risk_training_fit.1"
REPORT_SCHEMA = "pferi.spatial_risk_training_report.1"
ARM_ORDER = ("direct16", "wider_direct32", "global_mass16", "crossing16")
SEEDS = (20261030, 20261031, 20261101)
TRAIN_STEPS = 100
LEARNING_RATE = 0.001
L2 = 0.001
FIT_CHILD_SECONDS = 300
REPORT_SECONDS = 60
FEATURE_FILES = ("features.npz", "standardizers.npz", "run.json", "report.json")
TOKEN_PREPARATION_CHUNK = 8
RSS_LIMIT_BYTES = 4 * 1024**3
OUTPUT_LIMIT_BYTES = 8 * 1024**3
_IMPLEMENTATION_FILES = (
    "src/pferi/spatial_risk_training.py",
    "src/pferi/spatial_risk_features.py",
    "src/pferi/spatial_risk.py",
    "src/pferi/spatial_risk_preparation.py",
    "src/pferi/risk.py",
    "src/pferi/risk_training.py",
    "src/pferi/risk_preparation.py",
    "src/pferi/io.py",
    "src/pferi/data/core.py",
    "scripts/train_spatial_risk.py",
)
_EXPECTED_PARAMETER_COUNTS = {
    "direct16": 73538,
    "wider_direct32": 149122,
    "global_mass16": 73570,
    "crossing16": 74050,
}
_COVERAGES = (0.25, 0.50, 0.75)


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _spatial_root() -> Path:
    return _root() / "outputs/m2/spatial_risk"


def _canonical_hash(value: object) -> str:
    return risk_preparation._canonical_hash(value)


def _config() -> dict:
    return {
        "schema_version": "pferi.spatial_risk_training_config.1",
        "arm_order": list(ARM_ORDER),
        "seeds": list(SEEDS),
        "steps": TRAIN_STEPS,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "l2_coefficient": L2,
        "device": "cpu",
        "dtype": "float64",
        "coverage_points": list(_COVERAGES),
        "fit_child_max_seconds": FIT_CHILD_SECONDS,
        "report_max_seconds": REPORT_SECONDS,
        "fit_objective": "weighted proposal-routed BCE plus weight-only spatial-risk L2",
        "selection": "all seeds and all three comparators; exact no-worse screen plus strict risk improvement in each class",
        "scientific_scope": "DESCRIPTIVE_COMPUTATIONAL_REPRESENTATION_COMPARISON_ONLY",
    }


def _code_bindings(root: Path | None = None) -> dict[str, str]:
    root = root or _root()
    result = {}
    for relative in _IMPLEMENTATION_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"spatial comparison implementation file is missing: {relative}")
        result[relative] = sha256_file(path)
    return dict(sorted(result.items()))


def _assert_code(run: dict) -> None:
    expected = run.get("implementation_bindings")
    if expected != _code_bindings():
        raise ValueError("spatial comparison implementation changed since fitting")
    if run.get("current_implementation_sha256") != _canonical_hash(expected):
        raise ValueError("spatial comparison implementation fingerprint mismatch")


def _runtime_versions() -> dict[str, str]:
    return risk_training._runtime_versions()


def _runtime(configure: bool = False) -> dict:
    return risk_training._numerical_runtime(configure=configure)


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _output_bytes(extra: Path | None = None) -> int:
    roots = [_spatial_root()]
    if extra is not None:
        extra = Path(extra).resolve()
        if not any(extra == item.resolve() or item.resolve() in extra.parents for item in roots):
            roots.append(extra)
    total = 0
    seen = set()
    for folder in roots:
        if not folder.exists():
            continue
        for item in folder.rglob("*"):
            if item.is_file() and item not in seen:
                seen.add(item)
                total += item.stat().st_size
    return total


def _check_resources(extra: Path | None = None) -> None:
    rss = _rss_bytes()
    if rss > RSS_LIMIT_BYTES:
        raise MemoryError(f"cooperative RSS ceiling exceeded: {rss} > {RSS_LIMIT_BYTES} bytes")
    output = _output_bytes(extra)
    if output > OUTPUT_LIMIT_BYTES:
        raise OSError(f"cooperative output ceiling exceeded: {output} > {OUTPUT_LIMIT_BYTES} bytes")


def _check_deadline(deadline: float, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"spatial comparison exceeded its deadline during {stage}")


def _atomic_json(path: Path, value: dict, *, replace: bool = True) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _check_resources(path.parent)
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        _check_resources(path.parent)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_checkpoint(path: Path, state: dict, metadata: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".safetensors", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        temporary.unlink()
        save_file(state, str(temporary), metadata=metadata)
        _check_resources(path.parent)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _feature_artifacts(folder: Path) -> dict[str, str]:
    result = {}
    for name in FEATURE_FILES:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"completed spatial features artifact is missing: {name}")
        result[name] = sha256_file(path)
    return result


def _load_features(folder: Path) -> tuple[dict, dict[str, str]]:
    from .spatial_risk_features import load_spatial_risk_features

    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError("spatial feature input may not be a symlink")
    folder = folder.resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("spatial feature input must be a directory")
    bundle = load_spatial_risk_features(folder)
    feature_run = bundle["run"]
    if feature_run.get("status") != "COMPLETED":
        raise ValueError("spatial feature run is not completed")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("status") != "COMPLETED":
        raise ValueError("spatial feature report is not completed")
    if report.get("run_sha256") not in (None, sha256_file(folder / "run.json")):
        raise ValueError("spatial feature report is not bound to its run")
    bindings = _feature_artifacts(folder)
    return bundle, bindings


def _feature_binding(folder: Path, bundle: dict, artifacts: dict[str, str]) -> dict:
    feature_run = bundle["run"]
    manifest = feature_run.get("input_manifest", {})
    return {
        "folder": str(folder.resolve()),
        "artifacts_sha256": artifacts,
        "feature_run_sha256": artifacts["run.json"],
        "feature_report_sha256": artifacts["report.json"],
        "feature_input_manifest_sha256": _canonical_hash(manifest),
        "producer_kind": feature_run.get("producer_kind"),
        "synthetic_fixture": feature_run.get("producer_kind") == "SYNTHETIC_TEST",
    }


def _expected_fit_order() -> list[dict]:
    return [{"seed": seed, "arm": arm} for seed in SEEDS for arm in ARM_ORDER]


def _parameter_counts(arms: dict) -> dict[str, int]:
    result = {name: sum(parameter.numel() for parameter in model.parameters())
              for name, model in arms.items()}
    if result != _EXPECTED_PARAMETER_COUNTS:
        raise ValueError(f"spatial risk parameter counts changed: {result}")
    return result


def _initialization_audit(arms: dict) -> dict:
    direct = arms["direct16"]
    common = ("encoder.weight", "encoder.bias", "head.0.bias", "head.2.weight", "head.2.bias")
    direct_state = direct.state_dict()
    parity = True
    for name in ("global_mass16", "crossing16"):
        candidate = arms[name]
        state = candidate.state_dict()
        parity &= all(torch.equal(direct_state[key], state[key]) for key in common)
        width = direct.head[0].weight.shape[1]
        parity &= torch.equal(direct.head[0].weight, candidate.head[0].weight[:, :width])
        parity &= not bool(torch.count_nonzero(candidate.head[0].weight[:, width:]))
    if not parity:
        raise ValueError("declared shared-width arms do not have identical common initialization")
    digest = hashlib.sha256()
    for name, tensor in sorted(direct_state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return {
        "common_width16_arms": ["direct16", "global_mass16", "crossing16"],
        "common_initialization_parity": True,
        "direct16_initial_state_sha256": digest.hexdigest(),
    }


def _prepare_role_tokens(tokens: np.ndarray, image_indices: np.ndarray,
                         standardizer: dict) -> torch.Tensor:
    output = np.empty((len(image_indices), 1024, 386), dtype=np.float64)
    for start in range(0, len(image_indices), TOKEN_PREPARATION_CHUNK):
        stop = min(start + TOKEN_PREPARATION_CHUNK, len(image_indices))
        prepared = spatial_risk.prepare_spatial_token_inputs(tokens[image_indices[start:stop]], standardizer)
        output[start:stop] = prepared.numpy()
        del prepared
    return torch.from_numpy(output)


def _pair_inputs(bundle: dict, indices: np.ndarray, arm: str) -> dict:
    arrays, standardizers = bundle["arrays"], bundle["standardizers"]
    costs = np.asarray(arrays["costs"][indices], dtype=np.float64)
    count = len(indices)
    transformed_costs = risk.transform_features(
        costs.reshape(count, 4096), standardizers["cost"],
    ).reshape(count, 64, 64)
    shared = risk.transform_features(arrays["shared_scalars"][indices], standardizers["shared"])
    values = {
        "costs": torch.from_numpy(transformed_costs),
        "shared": torch.from_numpy(shared),
    }
    if arm == "global_mass16":
        gaps = risk.transform_features(arrays["global_gaps"][indices], standardizers["global_gaps"])
        values["global_gaps"] = torch.from_numpy(gaps)
    elif arm == "crossing16":
        gaps = risk.transform_features(arrays["regional_gaps"][indices], standardizers["regional_gaps"])
        values["regional_gaps"] = torch.from_numpy(gaps)
    _check_resources()
    return values


def _predict(model, tokens, pair_indices, inputs, proposals, arm: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(
            tokens, torch.from_numpy(pair_indices.astype(np.int64, copy=False)),
            inputs["costs"], inputs["shared"],
            torch.from_numpy(proposals.astype(np.int64, copy=False)),
            global_gaps=inputs.get("global_gaps"),
            regional_gaps=inputs.get("regional_gaps"),
        )
    if not torch.isfinite(logits).all():
        raise FloatingPointError("spatial risk prediction logits are nonfinite")
    return logits.detach().cpu().numpy().astype(np.float64, copy=False)


def _routed_logits(model, tokens, pair_indices, inputs, proposals, arm: str) -> torch.Tensor:
    return model(
        tokens, torch.from_numpy(pair_indices.astype(np.int64, copy=False)),
        inputs["costs"], inputs["shared"], torch.from_numpy(proposals.astype(np.int64, copy=False)),
        global_gaps=inputs.get("global_gaps"),
        regional_gaps=inputs.get("regional_gaps"),
    )


def _objective(model, tokens, pair_indices, inputs, proposals, targets, weights,
               arm: str) -> torch.Tensor:
    logits = _routed_logits(model, tokens, pair_indices, inputs, proposals, arm)
    return risk.risk_loss(logits, targets, weights) + spatial_risk.spatial_risk_l2_penalty(model, L2)


def _fit_model(model, tokens, pair_indices, inputs, proposals, targets, weights,
               arm: str, deadline: float) -> dict:
    with torch.no_grad():
        initial_objective = float(_objective(
            model, tokens, pair_indices, inputs, proposals, targets, weights, arm,
        ))
    if not math.isfinite(initial_objective):
        raise FloatingPointError("initial regularized FIT objective is nonfinite")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for step in range(TRAIN_STEPS):
        _check_deadline(deadline, f"{arm} update {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        objective = _objective(model, tokens, pair_indices, inputs, proposals, targets, weights, arm)
        if not torch.isfinite(objective):
            raise FloatingPointError(f"{arm} FIT objective became nonfinite at update {step + 1}")
        objective.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if any(not torch.isfinite(gradient).all() for gradient in gradients):
            raise FloatingPointError(f"{arm} FIT gradient became nonfinite at update {step + 1}")
        optimizer.step()
        _check_resources()
    optimizer.zero_grad(set_to_none=True)
    final_objective_tensor = _objective(model, tokens, pair_indices, inputs, proposals, targets, weights, arm)
    if not torch.isfinite(final_objective_tensor):
        raise FloatingPointError("final regularized FIT objective is nonfinite")
    final_objective_tensor.backward()
    gradient_inf = max(
        (float(parameter.grad.abs().max()) for parameter in model.parameters()
         if parameter.grad is not None and parameter.grad.numel()),
        default=0.0,
    )
    if not math.isfinite(gradient_inf):
        raise FloatingPointError("final FIT gradient infinity norm is nonfinite")
    final_objective = float(final_objective_tensor.detach())
    return {
        "initial_regularized_fit_objective": initial_objective,
        "final_regularized_fit_objective": final_objective,
        "fit_objective_reduced": final_objective < initial_objective,
        "final_gradient_inf_norm": gradient_inf,
        "optimizer_updates": TRAIN_STEPS,
    }


def _fit_metadata(arm: str, seed: int, config_sha256: str, feature_binding: dict,
                  run: dict, initialization: dict, parameter_counts: dict) -> dict[str, str]:
    return {
        "checkpoint_schema": "pferi.spatial_risk_training_checkpoint.1",
        "arm": arm,
        "seed": str(seed),
        "parent_run_id": run["run_id"],
        "config_sha256": config_sha256,
        "feature_run_sha256": feature_binding["feature_run_sha256"],
        "implementation_sha256": run["current_implementation_sha256"],
        "runtime_versions": json.dumps(run["runtime_versions"], sort_keys=True, separators=(",", ":")),
        "parameter_count": str(parameter_counts[arm]),
        "common_initialization_sha256": initialization["direct16_initial_state_sha256"],
    }


def fit_spatial_risk_child(features_folder, output, arm: str, seed: int, comparison_folder) -> dict:
    """Train one arm/seed in its fresh child process."""
    started = time.monotonic()
    if arm not in ARM_ORDER or seed not in SEEDS:
        raise ValueError("spatial comparison child arm or seed is outside the frozen condition")
    output = Path(output).absolute()
    comparison_folder = Path(comparison_folder).resolve(strict=True)
    expected_relative = Path(f"seed-{seed}") / arm
    if output.resolve() != (comparison_folder / expected_relative).resolve():
        raise ValueError("spatial fit child output does not match its fixed arm/seed path")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"spatial fit child output already exists: {output}")
    root_run = json.loads((comparison_folder / "run.json").read_text(encoding="utf-8"))
    if (root_run.get("schema_version") != RUN_SCHEMA
            or root_run.get("pipeline_version") != PIPELINE_VERSION
            or root_run.get("stage") != "fit"
            or root_run.get("status") != "RUNNING"):
        raise ValueError("spatial comparison parent run is not active")
    if (root_run.get("input_manifest_sha256") != _canonical_hash(root_run.get("input_manifest"))
            or root_run.get("current_implementation_sha256")
            != _canonical_hash(root_run.get("implementation_bindings"))
            or root_run.get("fit_order") != _expected_fit_order()
            or not isinstance(root_run.get("run_id"), str)):
        raise ValueError("spatial comparison parent run metadata fingerprint mismatch")
    if _runtime_versions() != root_run.get("runtime_versions"):
        raise ValueError("spatial comparison fit-child runtime differs from parent preflight")
    completed = root_run.get("fit_results")
    if not isinstance(completed, list) or len(completed) >= len(_expected_fit_order()):
        raise ValueError("spatial comparison parent fit schedule is invalid")
    next_fit = _expected_fit_order()[len(completed)]
    if (next_fit["seed"], next_fit["arm"]) != (seed, arm):
        raise ValueError("spatial comparison child is not the next fixed arm/seed fit")
    config, config_sha256 = _config(), _canonical_hash(_config())
    if config_sha256 != root_run.get("config_sha256"):
        raise ValueError("spatial comparison config changed after its parent started")
    implementation = _code_bindings()
    if implementation != root_run.get("implementation_bindings"):
        raise ValueError("spatial comparison implementation changed after its parent started")

    output.mkdir(parents=True, exist_ok=False)
    runtime_versions = _runtime_versions()
    numerical_runtime = _runtime(configure=True)
    deadline = started + FIT_CHILD_SECONDS
    run = {
        "schema_version": FIT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "fit",
        "status": "RUNNING",
        "generated_at": risk_preparation._timestamp(),
        "git_commit": root_run["git_commit"],
        "parent_run_id": root_run["run_id"],
        "arm": arm,
        "seed": seed,
        "config": config,
        "config_sha256": config_sha256,
        "feature_binding": root_run["feature_binding"],
        "input_manifest_sha256": root_run["input_manifest_sha256"],
        "implementation_bindings": implementation,
        "current_implementation_sha256": _canonical_hash(implementation),
        "runtime_versions": runtime_versions,
        "numerical_runtime": numerical_runtime,
        "synthetic_fixture": root_run["feature_binding"]["synthetic_fixture"],
        "initialization": None,
        "parameter_counts": None,
        "fit": None,
        "elapsed_seconds": None,
        "elapsed_scope": "CHILD_AFTER_IMPORTS_INCLUDES_FEATURE_LOAD_PREPROCESS_FIT_PREDICTION_CHECKPOINT_READBACK_AND_PERSISTENCE; PARENT_300S_WATCHDOG_INCLUDES_IMPORTS",
        "artifacts_sha256": {},
    }
    _atomic_json(output / "run.json", run)
    try:
        features, artifacts = _load_features(Path(features_folder))
        if _feature_binding(Path(features_folder), features, artifacts) != root_run["feature_binding"]:
            raise ValueError("spatial feature inputs changed since the comparison parent started")
        if _runtime_versions() != runtime_versions:
            raise ValueError("spatial comparison runtime versions changed during worker startup")
        _check_resources(output)
        arrays, standardizers, data = features["arrays"], features["standardizers"], features["data"]
        roles = np.asarray(data["roles"])
        fit_rows = np.flatnonzero(roles == "FIT")
        tune_rows = np.flatnonzero(roles == "TUNE")
        if not len(fit_rows) or not len(tune_rows):
            raise ValueError("spatial comparison requires FIT and TUNE rows")
        fit_images = np.unique(arrays["pair_indices"][fit_rows])
        image_to_fit = np.full(len(arrays["image_ids"]), -1, dtype=np.int64)
        image_to_fit[fit_images] = np.arange(len(fit_images), dtype=np.int64)
        fit_pair_indices = image_to_fit[arrays["pair_indices"][fit_rows]]
        if np.any(fit_pair_indices < 0):
            raise ValueError("FIT rows reference an image outside their FIT role")

        torch.manual_seed(seed)
        arms = spatial_risk.make_spatial_risk_arms()
        parameter_counts = _parameter_counts(arms)
        initialization = _initialization_audit(arms)
        model = arms[arm]
        del arms
        _check_resources(output)

        fit_tokens = _prepare_role_tokens(features["tokens"], fit_images, standardizers["token"])
        fit_inputs = _pair_inputs(features, fit_rows, arm)
        proposals = np.asarray(data["proposals"][fit_rows], dtype=np.int64)
        targets = torch.from_numpy(np.asarray(data["targets"][fit_rows], dtype=np.float64))
        weights = torch.from_numpy(np.asarray(data["weights"][fit_rows], dtype=np.float64))
        optimization = _fit_model(
            model, fit_tokens, fit_pair_indices, fit_inputs,
            proposals, targets, weights, arm, deadline,
        )
        in_memory_fit_logits = _predict(
            model, fit_tokens, fit_pair_indices, fit_inputs, proposals, arm,
        )
        run["initialization"] = initialization
        run["parameter_counts"] = parameter_counts
        run["fit"] = optimization
        _atomic_json(output / "run.json", run)

        fitted_state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
        metadata = _fit_metadata(arm, seed, config_sha256, root_run["feature_binding"],
                                 root_run, initialization, parameter_counts)
        checkpoint_path = output / "checkpoint.safetensors"
        _atomic_checkpoint(checkpoint_path, fitted_state, metadata)
        restored = spatial_risk.SpatialRiskModel(arm)
        restored.load_state_dict(load_file(str(checkpoint_path), device="cpu"), strict=True)
        with safe_open(str(checkpoint_path), framework="pt", device="cpu") as checkpoint:
            if checkpoint.metadata() != metadata:
                raise ValueError("saved spatial checkpoint metadata failed read-back")
        round_trip_fit_logits = _predict(
            restored, fit_tokens, fit_pair_indices, fit_inputs, proposals, arm,
        )
        if not np.array_equal(in_memory_fit_logits, round_trip_fit_logits):
            raise ValueError("spatial checkpoint round-trip changed FIT predictions")

        del fit_tokens, fit_inputs, targets, weights, model, in_memory_fit_logits
        gc.collect()
        _check_resources(output)

        tune_images = np.unique(arrays["pair_indices"][tune_rows])
        image_to_tune = np.full(len(arrays["image_ids"]), -1, dtype=np.int64)
        image_to_tune[tune_images] = np.arange(len(tune_images), dtype=np.int64)
        tune_pair_indices = image_to_tune[arrays["pair_indices"][tune_rows]]
        if np.any(tune_pair_indices < 0):
            raise ValueError("TUNE rows reference an image outside their TUNE role")
        tune_tokens = _prepare_role_tokens(features["tokens"], tune_images, standardizers["token"])
        tune_inputs = _pair_inputs(features, tune_rows, arm)
        tune_proposals = np.asarray(data["proposals"][tune_rows], dtype=np.int64)
        tune_logits = _predict(
            restored, tune_tokens, tune_pair_indices, tune_inputs, tune_proposals, arm,
        )
        del tune_tokens, tune_inputs, restored
        gc.collect()
        all_logits = np.empty(len(data["roles"]), dtype=np.float64)
        all_logits[fit_rows] = round_trip_fit_logits
        all_logits[tune_rows] = tune_logits
        _atomic_npz(
            output / "predictions.npz",
            pair_ids=np.asarray(data["pair_ids"], dtype="U"),
            proposals=np.asarray(data["proposals"], dtype=np.int64),
            roles=np.asarray(data["roles"], dtype="U"),
            logits=all_logits,
        )
        run.update(
            status="COMPLETED",
            elapsed_seconds=time.monotonic() - started,
            parameter_count=parameter_counts[arm],
            checkpoint_round_trip_prediction_parity=True,
            artifacts_sha256={name: sha256_file(output / name) for name in (
                "checkpoint.safetensors", "predictions.npz",
            )},
            numerical_runtime=_runtime(),
        )
        _atomic_json(output / "run.json", run)
        _check_deadline(deadline, "checkpoint and prediction persistence")
        return run
    except Exception as error:
        run.update(
            status="INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
            elapsed_seconds=time.monotonic() - started,
            error={"type": type(error).__name__, "message": str(error)},
            artifacts_sha256={name: sha256_file(output / name)
                              for name in ("checkpoint.safetensors", "predictions.npz")
                              if (output / name).is_file()},
        )
        _atomic_json(output / "run.json", run)
        raise


def _new_parent_run(feature_folder: Path, features: dict, feature_artifacts: dict) -> dict:
    implementation = _code_bindings()
    feature_binding = _feature_binding(feature_folder, features, feature_artifacts)
    prior_reference = _prior_global_reference(features)
    input_manifest = {
        "feature_folder": feature_binding["folder"],
        "feature_artifacts_sha256": feature_artifacts,
        "feature_input_manifest_sha256": feature_binding["feature_input_manifest_sha256"],
    }
    config = _config()
    return {
        "schema_version": RUN_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "fit",
        "status": "RUNNING",
        "generated_at": risk_preparation._timestamp(),
        "git_commit": risk_preparation._git_commit(_root()),
        "run_id": uuid.uuid4().hex,
        "features_folder": str(feature_folder.resolve()),
        "feature_binding": feature_binding,
        "prior_global_diagnostic_reference": prior_reference,
        "input_manifest": input_manifest,
        "input_manifest_sha256": _canonical_hash(input_manifest),
        "config": config,
        "config_sha256": _canonical_hash(config),
        "implementation_bindings": implementation,
        "current_implementation_sha256": _canonical_hash(implementation),
        "runtime_versions": _runtime_versions(),
        "fit_order": _expected_fit_order(),
        "fit_results": [],
        "fit_child_max_seconds": FIT_CHILD_SECONDS,
        "report_max_seconds": REPORT_SECONDS,
        "preflight_scope": "PARENT_AFTER_IMPORTS_FEATURE_HASH_AND_SOURCE_VALIDATION_NUMERICAL_RUNTIME_AND_OUTPUT_PROTECTION; OUTSIDE_EACH_300S_FIT_CHILD",
        "elapsed_scope": "PARENT_AFTER_IMPORTS_INCLUDES_PREFLIGHT_AND_ALL_TWELVE_SEQUENTIAL_CHILD_WALL_TIMES; EACH_300S_CHILD_WATCHDOG_INCLUDES_IMPORTS; REPORT_HAS_SEPARATE_60S_CHILD",
    }


def _child_result(folder: Path, arm: str, seed: int, *, status: str,
                  error: dict | None = None, process_wall_seconds: float | None = None) -> dict:
    result = {
        "arm": arm, "seed": seed, "folder": str(folder), "status": status,
        "process_wall_seconds": process_wall_seconds,
    }
    if error is not None:
        result["error"] = error
    run_path = folder / "run.json"
    if run_path.is_file():
        child_run = json.loads(run_path.read_text(encoding="utf-8"))
        if status == "FAILED" and child_run.get("status") in {"FAILED", "INCOMPLETE"}:
            status = child_run["status"]
            error = child_run.get("error") or error
            result["status"] = status
            if error is not None:
                result["error"] = error
        child_run["parent_process_wall_seconds"] = process_wall_seconds
        if status in {"FAILED", "INCOMPLETE"}:
            child_run.update(status=status, error=error or child_run.get("error"))
        _atomic_json(run_path, child_run)
        result["status"] = child_run.get("status", status)
        result["artifacts_sha256"] = {
            name: sha256_file(folder / name)
            for name in ("run.json", "checkpoint.safetensors", "predictions.npz")
            if (folder / name).is_file()
        }
    else:
        folder.mkdir(parents=True, exist_ok=True)
        child_run = {
            "schema_version": FIT_SCHEMA, "pipeline_version": PIPELINE_VERSION,
            "stage": "fit", "status": status, "arm": arm, "seed": seed,
            "parent_process_wall_seconds": process_wall_seconds, "error": error,
        }
        _atomic_json(run_path, child_run)
        result["artifacts_sha256"] = {"run.json": sha256_file(run_path)}
    return result


def run_spatial_risk_fits(features_folder, output, script_path) -> dict:
    """Run all twelve arm/seed children sequentially and stop on the first failure."""
    parent_started = time.monotonic()
    feature_folder = Path(features_folder).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"spatial comparison output already exists: {output}")
    features, feature_artifacts = _load_features(feature_folder)
    source = features["plan"]["source"]
    protected = [
        feature_folder, Path(features["run"]["cache_folder"]),
        Path(features["plan"]["prepared_plan_folder"]),
        Path(source["score_folder"]), Path(source["target_folder"]),
        Path(source["image_root"]), Path(source["model_cache"]),
        _root() / "local_data/history",
    ]
    output = risk_preparation._check_output(output, protected)
    _runtime(configure=True)
    run = _new_parent_run(feature_folder, features, feature_artifacts)
    run["preflight_seconds"] = time.monotonic() - parent_started
    output.mkdir(parents=True, exist_ok=False)
    _atomic_json(output / "run.json", run)
    _check_resources(output)
    del features, feature_artifacts
    gc.collect()
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = "1"
    for item in run["fit_order"]:
        seed, arm = item["seed"], item["arm"]
        folder = output / f"seed-{seed}" / arm
        folder.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(Path(script_path).resolve()), "fit",
            "--features", str(feature_folder), "--output", str(folder),
            "--arm", arm, "--seed", str(seed), "--fit-worker",
        ]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True,
                timeout=FIT_CHILD_SECONDS, env=env,
            )
            process_wall = time.monotonic() - started
            if completed.stdout:
                print(completed.stdout, end="")
            if completed.stderr:
                print(completed.stderr, end="", file=sys.stderr)
            if completed.returncode == 0:
                result = _child_result(folder, arm, seed, status="COMPLETED",
                                       process_wall_seconds=process_wall)
                if result["status"] != "COMPLETED":
                    raise RuntimeError(f"spatial fit child reported {result['status']}")
            else:
                result = _child_result(
                    folder, arm, seed, status="FAILED",
                    error={"type": "ChildProcessError", "message": f"exit code {completed.returncode}"},
                    process_wall_seconds=process_wall,
                )
        except subprocess.TimeoutExpired as error:
            process_wall = float(FIT_CHILD_SECONDS)
            result = _child_result(
                folder, arm, seed, status="INCOMPLETE",
                error={"type": "TimeoutError", "message": f"fit child exceeded {FIT_CHILD_SECONDS} seconds"},
                process_wall_seconds=process_wall,
            )
        run["fit_results"].append(result)
        run["status"] = "RUNNING" if result["status"] == "COMPLETED" else result["status"]
        run["last_completed_fit"] = item if result["status"] == "COMPLETED" else run.get("last_completed_fit")
        _atomic_json(output / "run.json", run)
        _check_resources(output)
        if result["status"] != "COMPLETED":
            run["failure_stage"] = f"fit:{seed}:{arm}"
            run["elapsed_seconds"] = time.monotonic() - parent_started
            _atomic_json(output / "run.json", run)
            return run
    run.update(status="COMPLETED", elapsed_seconds=time.monotonic() - parent_started)
    _atomic_json(output / "run.json", run)
    return run


def _read_prediction(path: Path, feature_data: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"pair_ids", "proposals", "roles", "logits"}:
            raise ValueError(f"spatial prediction arrays differ: {path}")
        saved = {name: archive[name] for name in archive.files}
    expected_ids = np.asarray(feature_data["pair_ids"], dtype="U")
    expected_proposals = np.asarray(feature_data["proposals"], dtype=np.int64)
    expected_roles = np.asarray(feature_data["roles"], dtype="U")
    if (saved["pair_ids"].dtype.kind != "U" or saved["pair_ids"].shape != expected_ids.shape
            or not np.array_equal(saved["pair_ids"], expected_ids)):
        raise ValueError("saved spatial prediction pair ordering differs from bound rows")
    if (saved["proposals"].dtype != np.dtype("int64")
            or not np.array_equal(saved["proposals"], expected_proposals)):
        raise ValueError("saved spatial prediction proposals differ from bound rows")
    if (saved["roles"].dtype.kind != "U" or not np.array_equal(saved["roles"], expected_roles)):
        raise ValueError("saved spatial prediction roles differ from bound rows")
    logits = saved["logits"]
    if logits.dtype != np.dtype("float64") or logits.shape != expected_ids.shape or not np.isfinite(logits).all():
        raise ValueError("saved spatial prediction logits have invalid shape, dtype, or values")
    return saved


def _compact_metric(logits, targets, proposals, weights) -> dict:
    metrics = risk.risk_metrics(logits, targets, proposals, weights)
    result = {}
    for proposal in ("0", "1"):
        item = metrics[proposal]
        if item["status"] == "UNSUPPORTED":
            result[proposal] = {
                "status": "UNSUPPORTED", "pair_count": 0, "weight_sum": 0.0,
                "error_count": 0, "error_weight": 0.0, "bce": None, "brier": None,
                "risk_at_coverage": {str(value): None for value in _COVERAGES},
            }
            continue
        bce = float(item["bce"])
        result[proposal] = {
            "status": "SUPPORTED", "pair_count": item["pair_count"],
            "weight_sum": item["weight_sum"], "error_count": item["error_count"],
            "error_weight": item["error_weight"],
            "bce": bce if math.isfinite(bce) else None,
            "bce_status": "FINITE" if math.isfinite(bce) else "INFINITE",
            "brier": item["brier"],
            "risk_at_coverage": {
                str(value): risk.risk_at_coverage(item["curve"], value)
                for value in _COVERAGES
            },
        }
    return result


def _paired_differences(tune_metrics: dict) -> dict:
    output = {}
    for seed in SEEDS:
        seed_key = str(seed)
        output[seed_key] = {}
        candidate = tune_metrics[seed_key]["crossing16"]
        for comparator in ("direct16", "wider_direct32", "global_mass16"):
            comparisons = {}
            for proposal in ("0", "1"):
                left, right = candidate[proposal], tune_metrics[seed_key][comparator][proposal]
                comparisons[proposal] = {
                    "risk_at_coverage": {
                        str(coverage): (None if left["risk_at_coverage"][str(coverage)] is None
                                        or right["risk_at_coverage"][str(coverage)] is None else
                                        left["risk_at_coverage"][str(coverage)]
                                        - right["risk_at_coverage"][str(coverage)])
                        for coverage in _COVERAGES
                    },
                    "bce": None if left["bce"] is None or right["bce"] is None else left["bce"] - right["bce"],
                    "brier": None if left["brier"] is None or right["brier"] is None else left["brier"] - right["brier"],
                }
            output[seed_key][comparator] = comparisons
    return output


def _descriptive_lead(tune_metrics: dict, fit_results: list[dict]) -> str:
    if any(not result.get("fit_objective_reduced", False) for result in fit_results):
        return "OPTIMIZATION_INCONCLUSIVE"
    for seed in SEEDS:
        seed_key = str(seed)
        candidate = tune_metrics[seed_key]["crossing16"]
        for comparator in ("direct16", "wider_direct32", "global_mass16"):
            reference = tune_metrics[seed_key][comparator]
            for proposal in ("0", "1"):
                candidate_metrics = candidate[proposal]
                reference_metrics = reference[proposal]
                if (candidate_metrics["status"] != "SUPPORTED"
                        or reference_metrics["status"] != "SUPPORTED"
                        or candidate_metrics["bce"] is None or reference_metrics["bce"] is None
                        or candidate_metrics["brier"] is None or reference_metrics["brier"] is None
                        or candidate_metrics["bce"] > reference_metrics["bce"]
                        or candidate_metrics["brier"] > reference_metrics["brier"]):
                    return "MIXED_OR_NO_DESCRIPTIVE_LEAD"
                candidate_risks = [candidate_metrics["risk_at_coverage"][str(value)] for value in _COVERAGES]
                reference_risks = [reference_metrics["risk_at_coverage"][str(value)] for value in _COVERAGES]
                if (any(value is None for value in (*candidate_risks, *reference_risks))
                        or any(left > right for left, right in zip(candidate_risks, reference_risks))
                        or not any(left < right for left, right in zip(candidate_risks, reference_risks))):
                    return "MIXED_OR_NO_DESCRIPTIVE_LEAD"
    return "DESCRIPTIVE_SPATIAL_ADVANTAGE"


def _group_pairs(endpoint_groups, selected_rows: np.ndarray):
    pairs = []
    for row in selected_rows:
        endpoints = endpoint_groups[row]
        if len(endpoints) != 2:
            raise ValueError("bound endpoint group metadata must contain two endpoints per pair")
        pairs.append(tuple(str(value) for value in endpoints))
    return pairs


def _source_rows(source_labels, selected_rows) -> dict[str, np.ndarray]:
    groups = {}
    for row in selected_rows:
        label = source_labels[row]
        if isinstance(label, np.ndarray):
            label = label.tolist()
        if isinstance(label, (tuple, list)):
            label = ",".join(str(item) for item in label)
        name = str(label)
        groups.setdefault(name, []).append(int(row))
    return {name: np.asarray(groups[name], dtype=np.int64) for name in sorted(groups)}


def _source_support(source_labels, targets, proposals, weights, selected_rows) -> dict:
    groups = _source_rows(source_labels, selected_rows)
    result = {}
    for name, indices in groups.items():
        result[name] = {}
        for proposal in (0, 1):
            chosen = indices[proposals[indices] == proposal]
            error_rows = chosen[targets[chosen] == 1]
            result[name][str(proposal)] = {
                "status": "SUPPORTED" if len(chosen) else "UNSUPPORTED",
                "pair_count": int(len(chosen)),
                "weight_sum": math.fsum(map(float, weights[chosen])),
                "error_count": int(len(error_rows)),
                "error_weight": math.fsum(map(float, weights[error_rows])),
            }
    return result


def _prior_global_reference(features: dict, expected: dict | None = None) -> dict:
    if features["run"].get("producer_kind") == "SYNTHETIC_TEST":
        result = {"status": "NOT_APPLICABLE_SYNTHETIC_FIXTURE"}
        if expected is not None and expected != result:
            raise ValueError("synthetic comparison prior-reference binding changed")
        return result
    report_path = _root() / "outputs/m2/risk_training/run/report.json"
    run_path = report_path.with_name("run.json")
    if not report_path.is_file() or not run_path.is_file():
        raise FileNotFoundError(f"prior global-risk reference is missing: {report_path}")
    prior_run = json.loads(run_path.read_text(encoding="utf-8"))
    prior_report = json.loads(report_path.read_text(encoding="utf-8"))
    if (prior_run.get("schema_version") != "pferi.risk_training_run.1"
            or prior_run.get("stage") != "run" or prior_run.get("status") != "COMPLETED"
            or prior_report.get("schema_version") != "pferi.risk_training_report.1"):
        raise ValueError("prior global-risk reference run or report is not completed")
    source = features["plan"].get("source")
    cohort = features["plan"].get("cohort")
    source = source if isinstance(source, dict) else {}
    cohort = cohort if isinstance(cohort, dict) else {}
    score_hash, target_hash = source.get("score_run_sha256"), source.get("target_run_sha256")
    counts = cohort.get("counts")
    count_keys = ("image_count", "pair_count", "fit_pair_count", "tune_pair_count", "group_count")
    counts_match = isinstance(counts, dict) and all(
        prior_report.get("counts", {}).get(key) == counts.get(key) for key in count_keys
    )
    if (not isinstance(score_hash, str) or not isinstance(target_hash, str)
            or prior_run.get("source_score_run_sha256") != score_hash
            or prior_run.get("source_target_run_sha256") != target_hash
            or not counts_match):
        raise ValueError("prior global-risk reference does not match the spatial feature sources and cohort")
    result = {
        "status": "MATCHED",
        "report_path": str(report_path.relative_to(_root())),
        "report_sha256": sha256_file(report_path),
        "run_path": str(run_path.relative_to(_root())),
        "run_sha256": sha256_file(run_path),
        "source_score_run_sha256": score_hash,
        "source_target_run_sha256": target_hash,
        "target_cohort_counts": {key: counts[key] for key in count_keys},
        "comparative_disposition": prior_report.get("comparative_disposition"),
        "reference_models": ["score_logistic", "fit_constant", "global_logistic", "global_shallow"],
    }
    if expected is not None and result != expected:
        raise ValueError("prior global-risk reference hashes changed since the comparison started")
    return result


def _load_completed_run(folder: Path) -> tuple[dict, dict, list[dict]]:
    original_folder = Path(folder)
    if original_folder.is_symlink():
        raise ValueError("spatial comparison run may not be a symlink")
    folder = original_folder.resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("spatial comparison run must be a regular directory")
    run_path = folder / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("schema_version") != RUN_SCHEMA or run.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("spatial comparison run schema or pipeline version mismatch")
    if run.get("stage") != "fit" or run.get("status") != "COMPLETED":
        raise ValueError("spatial comparison fits are not all completed")
    if run.get("config") != _config() or run.get("config_sha256") != _canonical_hash(_config()):
        raise ValueError("spatial comparison config changed after fitting")
    if run.get("input_manifest_sha256") != _canonical_hash(run.get("input_manifest")):
        raise ValueError("spatial comparison input manifest fingerprint mismatch")
    feature_binding = run.get("feature_binding")
    expected_manifest = {
        "feature_folder": feature_binding.get("folder") if isinstance(feature_binding, dict) else None,
        "feature_artifacts_sha256": feature_binding.get("artifacts_sha256") if isinstance(feature_binding, dict) else None,
        "feature_input_manifest_sha256": feature_binding.get("feature_input_manifest_sha256") if isinstance(feature_binding, dict) else None,
    }
    if (run.get("input_manifest") != expected_manifest
            or run.get("features_folder") != expected_manifest["feature_folder"]
            or run.get("fit_child_max_seconds") != FIT_CHILD_SECONDS
            or run.get("report_max_seconds") != REPORT_SECONDS):
        raise ValueError("spatial comparison source binding or watchdog metadata changed")
    _assert_code(run)
    if run.get("runtime_versions") != _runtime_versions():
        raise ValueError("spatial comparison runtime versions changed since fitting")
    if run.get("fit_order") != _expected_fit_order():
        raise ValueError("spatial comparison expected fit order changed")
    results = run.get("fit_results")
    if not isinstance(results, list) or len(results) != len(_expected_fit_order()):
        raise ValueError("spatial comparison is missing one or more arm/seed fits")
    if [(item.get("seed"), item.get("arm")) for item in results] != [
            (item["seed"], item["arm"]) for item in _expected_fit_order()]:
        raise ValueError("spatial comparison fit order or arm/seed identity changed")
    if any(item.get("status") != "COMPLETED" for item in results):
        raise ValueError("spatial comparison contains a failed or incomplete fit")
    if any(
        isinstance(item.get("process_wall_seconds"), bool)
        or not isinstance(item.get("process_wall_seconds"), (int, float))
        or not math.isfinite(item["process_wall_seconds"])
        or not 0 <= item["process_wall_seconds"] <= FIT_CHILD_SECONDS
        for item in results
    ):
        raise ValueError("spatial comparison fit child wall-time metadata is invalid")
    feature_folder = Path(run["features_folder"]).resolve(strict=True)
    features, feature_artifacts = _load_features(feature_folder)
    if _feature_binding(feature_folder, features, feature_artifacts) != run.get("feature_binding"):
        raise ValueError("spatial feature producer or inputs changed since fitting")
    if feature_artifacts != run["feature_binding"].get("artifacts_sha256"):
        raise ValueError("spatial feature artifact hashes changed since fitting")
    if any(item.is_symlink() for item in folder.iterdir()):
        raise ValueError("spatial comparison root may not contain symlinks")
    expected_directories = {f"seed-{seed}" for seed in SEEDS}
    actual_directories = {item.name for item in folder.iterdir() if item.is_dir()}
    if actual_directories != expected_directories:
        raise ValueError("spatial comparison seed directories are missing or unexpected")
    root_files = {item.name for item in folder.iterdir() if item.is_file()}
    if root_files not in ({"run.json"}, {"run.json", "report.json"}):
        raise ValueError("spatial comparison root contains unexpected files")
    for seed in SEEDS:
        seed_folder = folder / f"seed-{seed}"
        if (seed_folder.is_symlink() or not seed_folder.is_dir()
                or any(item.is_symlink() for item in seed_folder.iterdir())
                or {item.name for item in seed_folder.iterdir()} != set(ARM_ORDER)):
            raise ValueError("spatial comparison arm directories are missing or unexpected")
    loaded = []
    for result, identity in zip(results, _expected_fit_order()):
        fit_folder = folder / f"seed-{identity['seed']}" / identity["arm"]
        if fit_folder.is_symlink() or not fit_folder.is_dir():
            raise ValueError("spatial comparison fit folder is missing")
        if Path(result.get("folder", "")).resolve() != fit_folder.resolve():
            raise ValueError("spatial comparison fit result path differs from its fixed arm/seed folder")
        if any(item.is_symlink() for item in fit_folder.iterdir()):
            raise ValueError("spatial comparison fit folder may not contain symlinks")
        names = {item.name for item in fit_folder.iterdir() if item.is_file()}
        if names != {"run.json", "checkpoint.safetensors", "predictions.npz"}:
            raise ValueError("spatial comparison fit artifacts are missing or unexpected")
        if {item.name for item in fit_folder.iterdir() if item.is_dir()}:
            raise ValueError("spatial comparison fit folder contains unexpected subdirectories")
        hashes = {name: sha256_file(fit_folder / name) for name in sorted(names)}
        if hashes != result.get("artifacts_sha256"):
            raise ValueError("spatial comparison checkpoint, prediction, or run hash changed")
        child = json.loads((fit_folder / "run.json").read_text(encoding="utf-8"))
        fit = child.get("fit")
        if (child.get("schema_version") != FIT_SCHEMA or child.get("pipeline_version") != PIPELINE_VERSION
                or child.get("status") != "COMPLETED" or child.get("stage") != "fit"
                or child.get("parent_run_id") != run["run_id"]
                or child.get("git_commit") != run["git_commit"]
                or child.get("arm") != identity["arm"] or child.get("seed") != identity["seed"]
                or child.get("config_sha256") != run["config_sha256"]
                or child.get("config") != run["config"]
                or child.get("feature_binding") != run["feature_binding"]
                or child.get("implementation_bindings") != run["implementation_bindings"]
                or child.get("fit") is None
                or child.get("parameter_counts") != _EXPECTED_PARAMETER_COUNTS
                or child.get("parameter_count") != _EXPECTED_PARAMETER_COUNTS[identity["arm"]]
                or child.get("initialization", {}).get("common_initialization_parity") is not True
                or child.get("checkpoint_round_trip_prediction_parity") is not True
                or fit.get("optimizer_updates") != TRAIN_STEPS
                or not all(math.isfinite(fit.get(key, math.nan)) for key in (
                    "initial_regularized_fit_objective", "final_regularized_fit_objective",
                    "final_gradient_inf_norm",
                ))
                or not isinstance(fit.get("fit_objective_reduced"), bool)):
            raise ValueError("spatial comparison fit metadata is incomplete or drifted")
        if child.get("runtime_versions") != run["runtime_versions"]:
            raise ValueError("spatial comparison fit runtime differs from parent")
        expected_child_artifacts = {
            name: hashes[name] for name in ("checkpoint.safetensors", "predictions.npz")
        }
        if child.get("artifacts_sha256") != expected_child_artifacts:
            raise ValueError("spatial fit artifact hashes differ from the saved child run")
        loaded.append((identity, fit_folder, child))
    return run, features, loaded


def spatial_risk_comparison_report(run_folder) -> dict:
    """Rebuild the comparison report from bound labels and saved predictions only."""
    started = time.monotonic()
    deadline = started + REPORT_SECONDS
    folder = Path(run_folder).resolve(strict=True)
    run, features, loaded = _load_completed_run(folder)
    _check_resources(folder)
    data = features["data"]
    tune_rows = np.flatnonzero(np.asarray(data["roles"]) == "TUNE")
    targets = np.asarray(data["targets"], dtype=np.int64)
    proposals = np.asarray(data["proposals"], dtype=np.int64)
    weights = np.asarray(data["weights"], dtype=np.float64)
    roles = np.asarray(data["roles"], dtype="U")
    tune_metrics = {str(seed): {} for seed in SEEDS}
    objective_records = []
    saved_predictions = {}
    for identity, fit_folder, child in loaded:
        _check_deadline(deadline, f"{identity['arm']} saved prediction replay")
        saved = _read_prediction(fit_folder / "predictions.npz", data)
        saved_predictions[(identity["seed"], identity["arm"])] = saved["logits"]
        selected = tune_rows
        tune_metrics[str(identity["seed"])][identity["arm"]] = _compact_metric(
            saved["logits"][selected], targets[selected], proposals[selected], weights[selected],
        )
        objective_records.append({
            "seed": identity["seed"], "arm": identity["arm"],
            "initial_regularized_fit_objective": child["fit"]["initial_regularized_fit_objective"],
            "final_regularized_fit_objective": child["fit"]["final_regularized_fit_objective"],
            "fit_objective_reduced": child["fit"]["fit_objective_reduced"],
            "final_gradient_inf_norm": child["fit"]["final_gradient_inf_norm"],
            "optimizer_updates": child["fit"]["optimizer_updates"],
        })

    paired = _paired_differences(tune_metrics)
    disposition = _descriptive_lead(tune_metrics, objective_records)
    source_labels = np.asarray(data["source_labels"])
    source_support = _source_support(source_labels, targets, proposals, weights, tune_rows)
    source_metrics = {}
    for source, rows in _source_rows(source_labels, tune_rows).items():
        source_metrics[source] = {str(seed): {} for seed in SEEDS}
        for identity, _, _ in loaded:
            source_metrics[source][str(identity["seed"])][identity["arm"]] = _compact_metric(
                saved_predictions[(identity["seed"], identity["arm"])][rows],
                targets[rows], proposals[rows], weights[rows],
            )
    endpoint_groups = data["endpoint_groups"]
    tune_group_pairs = _group_pairs(endpoint_groups, tune_rows)
    tune_groups = sorted({group for pair in tune_group_pairs for group in pair})
    if not run["feature_binding"]["synthetic_fixture"] and len(tune_groups) != 48:
        raise ValueError("the admitted TUNE source must retain all 48 declared groups")
    group_sensitivity = {}
    tune_group_array = np.asarray(tune_group_pairs, dtype="U")
    for group in tune_groups:
        _check_deadline(deadline, f"leave-one-group-out sensitivity for {group}")
        remaining = np.flatnonzero(np.all(tune_group_array != group, axis=1))
        rows = tune_rows[remaining]
        group_summary = {
            "removed_group": group,
            "removed_pair_count": int(len(tune_rows) - len(rows)),
            "remaining_pair_count": int(len(rows)),
            "models": {},
        }
        for identity, fit_folder, child in loaded:
            compact = _compact_metric(
                saved_predictions[(identity["seed"], identity["arm"])][rows],
                targets[rows], proposals[rows], weights[rows],
            )
            group_summary["models"].setdefault(str(identity["seed"]), {})[identity["arm"]] = compact
        group_sensitivity[group] = group_summary

    report = {
        "schema_version": REPORT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "stage": "report",
        "status": "COMPLETED",
        "generated_at": run["generated_at"],
        "git_commit": run["git_commit"],
        "comparison_run_sha256": sha256_file(folder / "run.json"),
        "config_sha256": run["config_sha256"],
        "input_manifest_sha256": run["input_manifest_sha256"],
        "current_implementation_sha256": run["current_implementation_sha256"],
        "runtime_versions": run["runtime_versions"],
        "producer_kind": run["feature_binding"]["producer_kind"],
        "synthetic_fixture": run["feature_binding"]["synthetic_fixture"],
        "tune_pair_count": int(len(tune_rows)),
        "tune_metrics_by_seed_and_arm": tune_metrics,
        "paired_differences_crossing16_minus_comparator": paired,
        "fit_objectives_and_updates": objective_records,
        "source_specific_support": source_support,
        "source_specific_metrics_by_seed_and_arm": source_metrics,
        "prior_global_diagnostic_reference": _prior_global_reference(
            features, run.get("prior_global_diagnostic_reference"),
        ),
        "leave_one_tune_group_out": group_sensitivity,
        "influence_scope": "OVERLAPPING_DELETIONS_WITH_FIXED_SAVED_PREDICTIONS_THRESHOLDS_AND_ORIGINAL_REMAINING_WEIGHTS_NOT_INDEPENDENT_REPLICATES_OR_UNCERTAINTY_BOUNDS",
        "comparative_disposition": disposition,
        "selection_role": "TUNE",
        "scientific_scope": "DESCRIPTIVE_COMPUTATIONAL_REPRESENTATION_COMPARISON_ONLY",
        "not_evaluated": ["ANATOMY", "CALIBRATION", "DEPLOYMENT", "INDEPENDENT_GENERALIZATION", "NOVELTY"],
    }
    report_path = folder / "report.json"
    _check_deadline(deadline, "report publication")
    _check_resources(folder)
    if report_path.exists():
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if saved != report:
            raise ValueError("saved spatial comparison report differs from replayed predictions")
        return saved
    try:
        _atomic_json(report_path, report, replace=False)
    except FileExistsError:
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if saved != report:
            raise ValueError("saved spatial comparison report differs from replayed predictions")
        return saved
    return report

