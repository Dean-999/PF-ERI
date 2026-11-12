"""Supervise one bounded raw-correlation SFNet condition on the frozen component plan."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from pferi import component_check_run as _component
from pferi.data.core import sha256_file
from pferi.io import _atomic_write_json
from pferi.risk_preparation import _canonical_hash, _git_commit, _root, _timestamp


VERSION = "pferi.semantic_correspondence_check.1"
ASSET_SCHEMA = "pferi.sfnet_assets.1"
MODEL_VARIANT = "PWarpCSFNet_SS"
PRETRAINED_TYPE = "spair"
SOURCE_CHECKPOINT = {
    "filename": "PWarpCSFNet_SS_spair.pth.tar",
    "source_url": "https://drive.google.com/file/d/1zLi1PztBu_QvHrHbObo3evSMTZnqctnw/view",
    "revision": "DenseMatching model-zoo PWarpCSFNet_SS/spair at b054fe9f7988c70db1e0e7347d0b1bafe135cc27",
    "size_bytes": 682502432,
    "sha256": "b7632ac0a81476e3db767fc5df6542e007cd74a9f8675fafe8e290984aebbed5",
    "binding_basis": "OBSERVED_AUTHOR_LINKED_FILE_NOT_PUBLISHER_CHECKSUM",
}
SOURCE_MODEL_SPEC = {
    "repository": "https://github.com/PruneTruong/DenseMatching",
    "commit": "b054fe9f7988c70db1e0e7347d0b1bafe135cc27",
    "source": "models/semantic_matching_models/SFNet.py",
    "source_sha256": "b58eae3398f60575eebbd4477787f2084aa1b23319958d361f9209f321e84c10",
    "variant": MODEL_VARIANT,
    "pretrained_type": PRETRAINED_TYPE,
    "checkpoint": SOURCE_CHECKPOINT,
    "declared_repository_license": "LGPL-2.1",
    "original_sfnet": {
        "repository": "https://github.com/cvlab-yonsei/SFNet",
        "commit": "281ac04f3e5796b51955258d1edfd853f126e92f",
        "license": "GPL-3.0",
        "license_url": "https://raw.githubusercontent.com/cvlab-yonsei/SFNet/281ac04f3e5796b51955258d1edfd853f126e92f/LICENSE",
        "license_sha256": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    },
}
CONFIG = {
    "condition": f"{MODEL_VARIANT}/{PRETRAINED_TYPE}",
    "pair_count": 6,
    "device": "cpu",
    "torch_threads": 1,
    "network_size": [320, 320],
    "feature_grid_hw": [20, 20],
    "correlation_shape": [1, 400, 20, 20],
    "target_feature_shape": [1, 2048, 20, 20],
    "total_seconds": 600,
    "rss_limit_bytes": 4 * 1024**3,
    "output_limit_bytes": 512 * 1024**2,
    "resource_monitoring": "SAMPLED_PROCESS_GROUP_AND_SUPERVISOR_RSS; NOT_A_HARD_OS_LIMIT_OR_CONTINUOUS_PARENT_COVERAGE",
    "model_loads": 1,
    "pair_forward_calls": 6,
    "training": False,
    "automatic_downloads": False,
    "semantic_evaluation": False,
    "runtime_packages": {"torch": "2.8.0", "torchvision": "0.23.0"},
    "source_model_spec": SOURCE_MODEL_SPEC,
}
PACKAGES = ("torch", "torchvision", "numpy", "PIL")
_DISTRIBUTIONS = {"PIL": "Pillow"}
_TENSORS = (
    "correlation_from_s_to_t", "correlation_from_t_to_s", "target_feat",
)
_LAYOUT = {
    "correlation_from_s_to_t": "B,TARGET_FLAT_YX,SOURCE_Y,SOURCE_X",
    "correlation_from_t_to_s": "B,SOURCE_FLAT_YX,TARGET_Y,TARGET_X",
    "target_feat": "B,C,Y,X",
}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _binding(path):
    return _component._binding(path)


def _implementations():
    root = _root()
    paths = [root / name for name in (
        "src/pferi/semantic_correspondence_check.py",
        "scripts/check_semantic_correspondence.py",
        "src/pferi/semantic_correspondence.py",
        "src/pferi/component_check_run.py",
        "src/pferi/risk_preparation.py",
        "src/pferi/io.py",
        "src/pferi/data/core.py",
        "src/pferi/data/feature_cache.py",
    )]
    vendor = root / "src/pferi/_vendor/sfnet_raw"
    paths.extend(path for path in vendor.rglob("*") if path.is_file() and (
        path.suffix in (".py", ".json") or path.name in ("LICENSE", "DENSEMATCHING_LICENSE")
    ))
    return {str(path.relative_to(root)): sha256_file(path) for path in sorted(paths)}


def _metadata(stage, manifest):
    return {
        "schema_version": VERSION,
        "pipeline_version": VERSION,
        "stage": stage,
        "generated_at": _timestamp(),
        "git_commit": _git_commit(_root()),
        "config": CONFIG,
        "config_sha256": _canonical_hash(CONFIG),
        "source_model_spec_sha256": _canonical_hash(SOURCE_MODEL_SPEC),
        "input_manifest": manifest,
        "input_manifest_sha256": _canonical_hash(manifest),
        "implementation_sha256": _implementations(),
        "scientific_benefit": "NOT_EVALUATED",
    }


def _validate_plan(plan_folder):
    folder = Path(plan_folder).resolve()
    expected = (_root() / "outputs/m2/component_check/plan").resolve()
    if folder != expected:
        raise ValueError(f"semantic correspondence must reuse the frozen component plan at {expected}")
    plan = _component._load_plan(folder)
    if len(plan["images"]) != CONFIG["pair_count"]:
        raise ValueError("semantic correspondence requires the frozen six-image component plan")
    groups = set()
    for index, item in enumerate(plan["images"]):
        if item.get("role") != "FIT" or item.get("group_id") in groups:
            raise ValueError("frozen component plan must retain six distinct FIT groups")
        groups.add(item["group_id"])
        for field in ("original", "translated", "valid_mask"):
            binding_name = f"{field}:{index}"
            if binding_name not in plan["input_manifest"]:
                raise ValueError(f"frozen component plan lacks its {binding_name} binding")
            if _binding(item[field]) != plan["input_manifest"][binding_name]:
                raise ValueError(f"frozen component image binding changed: {binding_name}")
        if not isinstance(item.get("source_binding"), dict):
            raise ValueError(f"frozen component plan lacks native source binding: {item['image_id']}")
    return plan


def _read_asset_declaration(assets_path):
    if assets_path is None:
        return None, None, ["missing asset manifest: local SFNet checkpoint and source terms required"], {}
    path = Path(assets_path)
    if not path.is_file():
        return None, None, [f"missing asset manifest: {path}"], {}
    path = path.resolve(strict=True)
    declaration = _read(path)
    required = {"schema_version", "model_variant", "pretrained_type", "checkpoint", "source_terms"}
    if not isinstance(declaration, dict) or not required.issubset(declaration):
        raise ValueError(f"SFNet asset manifest requires {sorted(required)}")
    if declaration["schema_version"] != ASSET_SCHEMA:
        raise ValueError(f"unsupported SFNet asset schema: {declaration['schema_version']!r}")
    if declaration["model_variant"] != MODEL_VARIANT or declaration["pretrained_type"] != PRETRAINED_TYPE:
        raise ValueError(f"SFNet asset manifest must nominate {MODEL_VARIANT}/{PRETRAINED_TYPE}")

    problems = []
    checkpoint = declaration["checkpoint"]
    if not isinstance(checkpoint, dict):
        raise ValueError("SFNet checkpoint declaration must be an object")
    for key in ("path", "sha256", "source_url", "revision", "license"):
        if not isinstance(checkpoint.get(key), str) or not checkpoint[key].strip():
            problems.append(f"checkpoint declaration lacks {key}")
    if isinstance(checkpoint.get("size_bytes"), bool) or not isinstance(checkpoint.get("size_bytes"), int):
        problems.append("checkpoint declaration lacks integer size_bytes")
    terms = declaration["source_terms"]
    if not isinstance(terms, dict) or terms.get("status") not in ("SOURCE_REPORTED", "UNKNOWN"):
        raise ValueError("SFNet source_terms.status must be SOURCE_REPORTED or UNKNOWN")
    if any(not isinstance(terms.get(key), str) or not terms[key].strip()
           for key in ("reference", "statement")):
        raise ValueError("SFNet source_terms require a nonempty reference and statement")
    if terms["status"] == "UNKNOWN":
        problems.append("checkpoint source terms are UNKNOWN")
    elif (isinstance(checkpoint.get("license"), str)
          and checkpoint["license"].strip().upper() in ("UNKNOWN", "UNRESOLVED")):
        problems.append("checkpoint license remains unresolved")

    manifest_binding = _binding(path)
    manifest = {"asset_manifest": manifest_binding}
    checkpoint_path = None
    if (all(isinstance(checkpoint.get(key), str) and checkpoint[key].strip()
            for key in ("path", "sha256", "source_url", "revision", "license"))
            and isinstance(checkpoint.get("size_bytes"), int)
            and not isinstance(checkpoint.get("size_bytes"), bool)):
        checkpoint_path = (path.parent / checkpoint["path"]).resolve()
        if not checkpoint_path.is_file():
            problems.append(f"missing local checkpoint: {checkpoint_path}")
        else:
            actual = _binding(checkpoint_path)
            manifest["checkpoint"] = actual
            expected_sha = checkpoint["sha256"]
            if (len(expected_sha) != 64
                    or any(char not in "0123456789abcdef" for char in expected_sha)):
                problems.append("checkpoint SHA-256 must be 64 lowercase hexadecimal characters")
            elif actual["sha256"] != expected_sha:
                raise ValueError("local SFNet checkpoint hash differs from its declaration")
            if (expected_sha != SOURCE_CHECKPOINT["sha256"]
                    or checkpoint_path.stat().st_size != SOURCE_CHECKPOINT["size_bytes"]
                    or checkpoint["size_bytes"] != SOURCE_CHECKPOINT["size_bytes"]
                    or checkpoint.get("source_url") != SOURCE_CHECKPOINT["source_url"]
                    or checkpoint.get("revision") != SOURCE_CHECKPOINT["revision"]):
                raise ValueError("SFNet checkpoint is not the pinned author-linked PWarpCSFNet_SS/spair file")
    return declaration, checkpoint_path, problems, manifest


def bind_sfnet_assets(checkpoint, output, terms_record=None):
    """Write a populated, non-overwriting manifest for the one observed author-linked checkpoint."""
    checkpoint_path = Path(checkpoint).resolve(strict=True)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SFNet checkpoint is not a local file: {checkpoint_path}")
    actual = _binding(checkpoint_path)
    if (checkpoint_path.stat().st_size != SOURCE_CHECKPOINT["size_bytes"]
            or actual["sha256"] != SOURCE_CHECKPOINT["sha256"]):
        raise ValueError("checkpoint does not match the pinned author-linked PWarpCSFNet_SS/spair file")
    if terms_record is None:
        terms = {
            "status": "UNKNOWN",
            "reference": "https://github.com/PruneTruong/DenseMatching/blob/b054fe9f7988c70db1e0e7347d0b1bafe135cc27/MODEL_ZOO.md",
            "statement": "No separate checkpoint license grant was located in the inspected model-zoo/source records.",
        }
    else:
        terms = _read(terms_record)
        if not isinstance(terms, dict) or set(terms) != {"status", "reference", "statement"}:
            raise ValueError("terms record must contain only status, reference, and statement")
        if terms["status"] not in ("SOURCE_REPORTED", "UNKNOWN"):
            raise ValueError("terms record status must be SOURCE_REPORTED or UNKNOWN")
        if any(not isinstance(terms[key], str) or not terms[key].strip()
               for key in ("reference", "statement")):
            raise ValueError("terms record reference and statement must be nonempty")
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"SFNet asset manifest already exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"asset manifest parent directory does not exist: {output.parent}")
    manifest = {
        "schema_version": ASSET_SCHEMA,
        "model_variant": MODEL_VARIANT,
        "pretrained_type": PRETRAINED_TYPE,
        "checkpoint": {
            "path": os.path.relpath(checkpoint_path, output.parent.resolve()),
            "sha256": actual["sha256"],
            "source_url": SOURCE_CHECKPOINT["source_url"],
            "revision": SOURCE_CHECKPOINT["revision"],
            "license": terms["statement"],
            "size_bytes": SOURCE_CHECKPOINT["size_bytes"],
        },
        "source_terms": terms,
    }
    handle = output.open("x", encoding="utf-8", newline="\n")
    try:
        with handle:
            handle.write(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return manifest


def _package_status():
    packages, problems = {}, []
    for name in PACKAGES:
        present = importlib.util.find_spec(name) is not None
        distribution = _DISTRIBUTIONS.get(name, name)
        version = None
        if present:
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                problems.append(f"missing Python distribution: {distribution}")
        else:
            problems.append(f"missing Python module: {name}")
        expected = CONFIG["runtime_packages"].get(name)
        if version is not None and expected is not None and version != expected:
            problems.append(f"{distribution} version {version} does not match required {expected}")
        packages[name] = {"present": present, "distribution": distribution, "version": version}
    return packages, problems


def _preflight_context(plan_folder, assets_path):
    plan = _validate_plan(plan_folder)
    declaration, checkpoint_path, problems, manifest = _read_asset_declaration(assets_path)
    packages, package_problems = _package_status()
    problems.extend(package_problems)
    plan_path = Path(plan_folder) / "plan.json"
    manifest = {
        "frozen_component_plan": _binding(plan_path),
        **{f"frozen_plan:{key}": value for key, value in plan["input_manifest"].items()},
        **manifest,
    }
    receipt = {
        **_metadata("preflight", manifest),
        "status": "BLOCKED" if problems else "STATIC_READY_RUNTIME_UNVERIFIED",
        "frozen_component_contract": {
            "schema_version": plan["schema_version"],
            "pipeline_version": plan["pipeline_version"],
            "config": plan["config"],
            "config_sha256": plan["config_sha256"],
            "implementation_sha256": plan["implementation_sha256"],
            "input_manifest_sha256": plan["input_manifest_sha256"],
            "plan_binding": manifest["frozen_component_plan"],
        },
        "packages": packages,
        "problems": problems,
        "asset_declaration": declaration,
        "source_terms_assessment": (
            "SOURCE_REPORTED_NOT_LEGAL_VERIFIED" if declaration and
            declaration["source_terms"]["status"] == "SOURCE_REPORTED" else "UNKNOWN"
        ),
        "runtime_compatibility": "NOT_EXECUTED",
        "device": "CPU_REQUIRED_NOT_RUNTIME_CHECKED",
        "model_calls": 0,
        "training_calls": 0,
    }
    return plan, checkpoint_path, receipt


def semantic_preflight(plan_folder, assets=None):
    """Check the exact frozen plan and local declarations without importing model code."""
    return _preflight_context(plan_folder, assets)[2]


def _elapsed(started):
    return time.monotonic() - started


def _observe_limits(started, *, folder=None, phase):
    elapsed = _elapsed(started)
    if elapsed > CONFIG["total_seconds"]:
        raise TimeoutError(f"semantic correspondence exceeded 600 seconds during {phase}")
    rss = _component._group_rss_bytes(os.getpid())
    if rss > CONFIG["rss_limit_bytes"]:
        raise MemoryError(f"semantic correspondence observed RSS above 4 GiB during {phase}")
    size = _component._folder_bytes(folder) if folder is not None else 0
    if folder is not None and size > CONFIG["output_limit_bytes"]:
        raise OSError(f"semantic correspondence output exceeded 512 MiB during {phase}")
    return {
        "phase": phase,
        "elapsed_seconds": elapsed,
        "observed_process_group_plus_supervisor_rss_bytes": rss,
        "output_bytes": size,
    }


def _blocked(preflight, error):
    result = dict(preflight)
    result["status"] = "BLOCKED"
    result["problems"] = [*result["problems"], f"{type(error).__name__}: {error}"]
    result["model_calls"] = 0
    return result


def _fresh_output(output):
    expected = (_root() / "outputs/m2/component_check/semantic_run").absolute()
    if Path(output).absolute() != expected:
        raise ValueError(f"semantic correspondence output must be {expected}")
    return _component._fresh_output(output)


def _tensor_summary(array):
    import numpy as np

    if array.dtype != np.dtype("float32") or array.size == 0:
        raise ValueError("saved SFNet output tensor must be a nonempty float32 array")
    finite = np.isfinite(array)
    if not finite.all():
        raise ValueError(f"saved SFNet output contains {array.size - int(finite.sum())} non-finite values")
    values = array.astype(np.float64, copy=False)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "finite": True,
        "finite_values": int(finite.sum()),
        "total_values": int(array.size),
        "value_range": [float(values.min()), float(values.max())],
        "l2_norm": float(np.linalg.norm(values.ravel())),
    }


def _summarize_raw(folder):
    import numpy as np

    folder = Path(folder)
    raw = _read(folder / "worker/raw.json")
    if (raw.get("schema_version") != VERSION or raw.get("condition") != CONFIG["condition"]
            or raw.get("model_loads") != 1 or raw.get("pair_forward_calls") != CONFIG["pair_count"]
            or len(raw.get("pairs", [])) != CONFIG["pair_count"]):
        raise ValueError("saved SFNet raw output does not match the six-pair condition")
    expected_shape = {
        "correlation_from_s_to_t": tuple(CONFIG["correlation_shape"]),
        "correlation_from_t_to_s": tuple(CONFIG["correlation_shape"]),
        "target_feat": tuple(CONFIG["target_feature_shape"]),
    }
    with np.load(folder / "worker/arrays.npz", allow_pickle=False) as arrays:
        expected_keys = set()
        pair_reports = []
        for index, pair in enumerate(raw["pairs"]):
            if pair.get("index") != index or set(pair.get("tensors", {})) != set(_TENSORS):
                raise ValueError(f"saved SFNet pair {index} has incomplete tensor metadata")
            if (pair.get("network_size") != CONFIG["network_size"]
                    or pair.get("feature_grid_hw") != CONFIG["feature_grid_hw"]
                    or pair.get("tensor_layout") != _LAYOUT
                    or pair.get("source_native_size") != pair.get("target_native_size")
                    or not isinstance(pair.get("inference_seconds"), (int, float))
                    or pair["inference_seconds"] < 0
                    or set(pair.get("inputs", {})) != {
                        "original", "translated", "valid_mask", "native_source_binding",
                    }):
                raise ValueError(f"saved SFNet pair {index} has changed input or layout metadata")
            summaries = {}
            for name in _TENSORS:
                entry = pair["tensors"][name]
                key = entry.get("array_key")
                if (key != f"pair_{index:02d}_{name}"
                        or key in expected_keys or key not in arrays.files):
                    raise ValueError(f"saved SFNet pair {index} has invalid array binding: {name}")
                expected_keys.add(key)
                array = arrays[key]
                if tuple(array.shape) != expected_shape[name]:
                    raise ValueError(f"saved SFNet {name} shape changed for pair {index}")
                if array.dtype != np.dtype("float32"):
                    raise ValueError(f"saved SFNet {name} dtype changed for pair {index}")
                if entry.get("shape") != list(array.shape) or entry.get("dtype") != str(array.dtype):
                    raise ValueError(f"saved SFNet {name} metadata changed for pair {index}")
                summaries[name] = _tensor_summary(array)
            pair_reports.append({
                "index": index,
                "image_id": pair["image_id"],
                "group_id": pair["group_id"],
                "inputs": pair["inputs"],
                "source_native_size": pair["source_native_size"],
                "target_native_size": pair["target_native_size"],
                "network_size": pair["network_size"],
                "feature_grid_hw": pair["feature_grid_hw"],
                "tensor_layout": pair["tensor_layout"],
                "inference_seconds": pair["inference_seconds"],
                "tensors": summaries,
            })
        if set(arrays.files) != expected_keys:
            raise ValueError("saved SFNet tensor archive contains missing or unbound arrays")
    return pair_reports


def regenerate_semantic_report(folder):
    """Rebuild the model-free report only from the run's hash-bound output arrays."""
    folder = Path(folder)
    run = _read(folder / "run.json")
    if (run.get("schema_version") != VERSION
            or run.get("config") != CONFIG
            or run.get("config_sha256") != _canonical_hash(CONFIG)
            or run.get("input_manifest_sha256") != _canonical_hash(run.get("input_manifest"))
            or run.get("implementation_sha256") != _implementations()):
        raise ValueError("semantic correspondence report implementation changed")
    for name, expected in run["artifacts_sha256"].items():
        path = folder / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"saved semantic correspondence output changed: {name}")
    report = {
        key: value for key, value in run.items()
        if key not in ("input_manifest", "implementation_sha256", "supervisor_pid", "active_worker")
    }
    if run["status"] == "COMPLETED":
        report["pairs"] = _summarize_raw(folder)
        report["assessment"] = "EXECUTION_COMPLETED_SEMANTICS_NOT_EVALUATED"
    else:
        report["pairs"] = []
        report["assessment"] = "EXECUTION_NOT_COMPLETED"
    report["anatomy_utility"] = "NOT_EVALUATED"
    report["interpretation"] = "RAW_SEMANTIC_CORRELATIONS_RETAINED_WITHOUT_ANATOMICAL_ASSESSMENT"
    _atomic_write_json(report, folder / "report.json")
    return report


def _worker_receipt(plan_folder, assets_path, output):
    output = Path(output).resolve()
    run_path = output.parent / "run.json"
    receipt = _read(run_path)
    if (receipt.get("status") != "RUNNING"
            or receipt.get("active_worker") != "semantic_correspondence"
            or os.getppid() != receipt.get("supervisor_pid")):
        raise ValueError("semantic worker requires its active parent supervisor")
    if (output != Path(receipt.get("output_directory", "")) / "worker"
            or any((output / name).exists() for name in ("arrays.npz", "raw.json"))):
        raise ValueError("semantic worker requires its fresh supervised output directory")
    plan = _validate_plan(plan_folder)
    plan_path = Path(plan_folder) / "plan.json"
    if _binding(plan_path) != receipt["input_manifest"]["frozen_component_plan"]:
        raise ValueError("frozen component plan changed before SFNet loading")
    for name, binding in plan["input_manifest"].items():
        if _binding(binding["path"]) != binding or receipt["input_manifest"].get(f"frozen_plan:{name}") != binding:
            raise ValueError(f"frozen component input changed before SFNet loading: {name}")
    declaration, checkpoint_path, problems, manifest = _read_asset_declaration(assets_path)
    if problems or declaration is None or declaration["source_terms"]["status"] != "SOURCE_REPORTED":
        raise ValueError(f"SFNet asset gate changed before loading: {problems}")
    if (_binding(assets_path) != receipt["input_manifest"].get("asset_manifest")
            or manifest.get("checkpoint") != receipt["input_manifest"].get("checkpoint")):
        raise ValueError("SFNet asset binding changed before loading")
    return receipt, plan, checkpoint_path


def semantic_correspondence_worker(plan_folder, assets_path, output):
    """Load once and preserve the three full raw tensors for each frozen image pair."""
    receipt, plan, checkpoint_path = _worker_receipt(plan_folder, assets_path, output)
    import numpy as np
    import torch
    from PIL import Image
    from pferi.semantic_correspondence import extract_sfnet_raw, load_sfnet_raw

    torch.set_num_threads(CONFIG["torch_threads"])
    arrays, raw_pairs = {}, []
    start = time.monotonic()
    with torch.inference_mode():
        load_started = time.monotonic()
        model = load_sfnet_raw(checkpoint_path)
        load_elapsed = time.monotonic() - load_started
        for index, item in enumerate(plan["images"]):
            opened = {}
            for field in ("original", "translated", "valid_mask"):
                with Image.open(item[field]) as image:
                    image.load()
                    opened[field] = image.copy()
            source, target, mask = opened["original"], opened["translated"], opened["valid_mask"]
            if source.mode != "RGB" or target.mode != "RGB":
                raise ValueError("bound original and translated inputs must be RGB")
            if (list(source.size) != item["native_size"] or list(target.size) != item["native_size"]
                    or list(mask.size) != item["native_size"]):
                raise ValueError(f"native dimensions changed for frozen image {item['image_id']}")
            if mask.mode != "L":
                raise ValueError(f"bound valid mask must be grayscale for {item['image_id']}")
            inference_started = time.monotonic()
            output_record = extract_sfnet_raw(model, source, target)
            inference_elapsed = time.monotonic() - inference_started
            tensor_records = {}
            for name in _TENSORS:
                tensor = output_record[name]
                key = f"pair_{index:02d}_{name}"
                array = tensor.detach().cpu().numpy()
                arrays[key] = array
                tensor_records[name] = {
                    "array_key": key,
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                }
            raw_pairs.append({
                "index": index,
                "image_id": item["image_id"],
                "group_id": item["group_id"],
                "inputs": {
                    "original": _binding(item["original"]),
                    "translated": _binding(item["translated"]),
                    "valid_mask": _binding(item["valid_mask"]),
                    "native_source_binding": item["source_binding"],
                },
                "source_native_size": output_record["source_native_size"],
                "target_native_size": output_record["target_native_size"],
                "network_size": output_record["network_size"],
                "feature_grid_hw": output_record["feature_grid_hw"],
                "tensor_layout": output_record["tensor_layout"],
                "inference_seconds": inference_elapsed,
                "tensors": tensor_records,
            })
    output = Path(output)
    np.savez(output / "arrays.npz", **arrays)
    raw = {
        "schema_version": VERSION,
        "condition": CONFIG["condition"],
        "checkpoint": receipt["input_manifest"]["checkpoint"],
        "model_loads": 1,
        "pair_forward_calls": len(raw_pairs),
        "checkpoint_load_seconds": load_elapsed,
        "model_elapsed_seconds": time.monotonic() - start,
        "pairs": raw_pairs,
        "runtime": {name: importlib.metadata.version(_DISTRIBUTIONS.get(name, name))
                    for name in PACKAGES},
    }
    _atomic_write_json(raw, output / "raw.json")


def run_semantic_correspondence(plan_folder, assets, output):
    """Run one supervised local condition; a blocked preflight creates no run folder."""
    started = time.monotonic()
    plan, _, preflight = _preflight_context(plan_folder, assets)
    try:
        preflight["preflight_resource_observations"] = [
            _observe_limits(started, phase="after_preflight_hashing")
        ]
    except (TimeoutError, MemoryError) as error:
        return _blocked(preflight, error)
    if preflight["status"] == "BLOCKED":
        return preflight

    folder = _fresh_output(output)
    run = {
        **_metadata("run", preflight["input_manifest"]),
        "status": "RUNNING",
        "preflight": preflight,
        "frozen_component_contract": preflight["frozen_component_contract"],
        "asset_declaration": preflight["asset_declaration"],
        "source_terms_assessment": preflight["source_terms_assessment"],
        "resource_monitoring": CONFIG["resource_monitoring"],
        "supervisor_pid": os.getpid(),
        "output_directory": str(folder),
        "image_ids": [item["image_id"] for item in plan["images"]],
        "group_ids": [item["group_id"] for item in plan["images"]],
        "active_worker": None,
        "model_calls": 0,
        "model_call_count_status": "NOT_STARTED",
        "model_loads": 0,
        "pair_forward_calls": 0,
        "resource_observations": list(preflight["preflight_resource_observations"]),
        "artifacts_sha256": {},
    }
    _atomic_write_json(run, folder / "run.json")
    original_error = None
    try:
        worker = folder / "worker"
        worker.mkdir()
        run.update(active_worker="semantic_correspondence",
                   model_calls=None, model_call_count_status="UNKNOWN_AFTER_WORKER_START",
                   model_loads=None, pair_forward_calls=None)
        _atomic_write_json(run, folder / "run.json")
        run["resource_observations"].append(
            _observe_limits(started, folder=folder, phase="before_worker")
        )
        command = [
            sys.executable,
            str(_root() / "scripts/check_semantic_correspondence.py"),
            "run", "--plan", str(Path(plan_folder).resolve()),
            "--assets", str(Path(assets).resolve()),
            "--output", str(worker), "--worker",
        ]
        remaining = CONFIG["total_seconds"] - _elapsed(started)
        if remaining <= 0:
            raise TimeoutError("semantic correspondence exceeded 600 seconds before worker start")
        run["resource_observations"].append(_component._bounded_process(
            command, worker, remaining,
            rss_limit=CONFIG["rss_limit_bytes"], output_limit=CONFIG["output_limit_bytes"],
        ))
        run["active_worker"] = None
        run["resource_observations"].append(
            _observe_limits(started, folder=folder, phase="after_worker")
        )
        _summarize_raw(folder)
        run.update(status="COMPLETED", model_calls=CONFIG["pair_count"],
                   model_call_count_status="RECORDED", model_loads=1,
                   pair_forward_calls=CONFIG["pair_count"])
    except BaseException as error:
        original_error = error
        run["active_worker"] = None
        run["status"] = "INCOMPLETE" if isinstance(error, (TimeoutError, KeyboardInterrupt)) else "FAILED"
        run["error"] = {"type": type(error).__name__, "message": str(error)}

    try:
        run["artifacts_sha256"] = {
            str(path.relative_to(folder)): sha256_file(path)
            for path in folder.rglob("*")
            if path.is_file() and path.name not in ("run.json", "report.json")
        }
        run["resource_observations"].append(
            _observe_limits(started, folder=folder, phase="after_artifact_hashing")
        )
        run["elapsed_seconds"] = _elapsed(started)
        _atomic_write_json(run, folder / "run.json")
        _observe_limits(started, folder=folder, phase="after_final_run_persistence")
        regenerate_semantic_report(folder)
        _observe_limits(started, folder=folder, phase="after_final_report_persistence")
    except BaseException as finalization_error:
        if original_error is None:
            original_error = finalization_error
            run["status"] = "INCOMPLETE" if isinstance(finalization_error, TimeoutError) else "FAILED"
            run["error"] = {"type": type(finalization_error).__name__, "message": str(finalization_error)}
        else:
            run.setdefault("finalization_errors", []).append({
                "type": type(finalization_error).__name__, "message": str(finalization_error),
            })
        run["active_worker"] = None
        run["elapsed_seconds"] = _elapsed(started)
        _atomic_write_json(run, folder / "run.json")
        try:
            regenerate_semantic_report(folder)
        except BaseException as report_error:
            run.setdefault("finalization_errors", []).append({
                "type": type(report_error).__name__, "message": str(report_error),
            })
            run["elapsed_seconds"] = _elapsed(started)
            _atomic_write_json(run, folder / "run.json")
    if original_error is not None:
        raise original_error
    return _read(folder / "report.json")

