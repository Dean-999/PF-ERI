"""Atomic full-state checkpoints for resumable auxiliary training."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .io import _atomic_write_json


STATE_SCHEMA_VERSION = "pferi.auxiliary_training_state.1"
STATE_ROLE = "AUXILIARY_TRAINING_STATE_NOT_COMPLETE_E"
_STATE_FILE = "state.pt"
_MANIFEST_FILE = "manifest.json"
_MAX_EPOCH = 20
_EPOCH_DIRECTORY = re.compile(r"epoch_(\d{4})\Z")


def _torch():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on optional extra
        raise RuntimeError("auxiliary training checkpoints require PyTorch") from error
    return torch


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ensure_ascii=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("checkpoint metadata must contain only finite JSON values") from error


def _json_object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    try:
        normalized = json.loads(_canonical_json(value))
    except ValueError as error:
        raise ValueError(f"{label} must be a JSON object") from error
    if not isinstance(normalized, dict) or any(not isinstance(key, str) for key in normalized):
        raise ValueError(f"{label} must have string keys")
    return normalized


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _trainable_parameters(model: object) -> tuple[dict[str, Any], list[dict[str, object]]]:
    torch = _torch()
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch module")
    parameters: dict[str, Any] = {}
    metadata = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.layout != torch.strided:
            raise ValueError(f"trainable parameter {name!r} must be a dense tensor")
        cpu_parameter = parameter.detach().to(device="cpu").contiguous().clone()
        if (cpu_parameter.is_floating_point() or cpu_parameter.is_complex()) and not torch.isfinite(cpu_parameter).all().item():
            raise FloatingPointError(f"trainable parameter {name!r} is not finite")
        parameters[name] = cpu_parameter
        metadata.append({
            "name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
        })
    if not parameters:
        raise ValueError("checkpoint requires trainable model parameters")
    return parameters, metadata


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"optimizer {label} must be a finite number")
    return float(value)


def _optimizer_metadata(model: object, optimizer: object) -> dict[str, object]:
    torch = _torch()
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch module")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    trainable = {
        id(parameter): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    seen: set[int] = set()
    groups = []
    for group in optimizer.param_groups:
        names = []
        for parameter in group["params"]:
            parameter_id = id(parameter)
            if parameter_id not in trainable:
                raise ValueError("optimizer parameters must belong to the model's trainable parameters")
            if parameter_id in seen:
                raise ValueError("optimizer parameter groups must not repeat parameters")
            seen.add(parameter_id)
            names.append(trainable[parameter_id])
        groups.append({
            "parameter_names": names,
            "lr": _number(group.get("lr"), "learning rate"),
            "weight_decay": _number(group.get("weight_decay"), "weight decay"),
        })
    if seen != set(trainable):
        raise ValueError("optimizer must contain every trainable model parameter exactly once")
    return {
        "class": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        "groups": groups,
    }


def _safe_tree(value: object, torch: object, label: str) -> None:
    if torch.is_tensor(value) or value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise ValueError(f"{label} has an unsupported mapping key")
            _safe_tree(item, torch, label)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _safe_tree(item, torch, label)
        return
    raise ValueError(f"{label} contains an unsupported checkpoint value")


def _numpy_state() -> tuple[str, list[int], int, int, float]:
    import numpy as np

    algorithm, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    return (
        str(algorithm), [int(value) for value in keys.tolist()], int(position),
        int(has_gaussian), float(cached_gaussian),
    )


def _history(values: object, epoch: int) -> list[float]:
    if not isinstance(values, list) or len(values) != epoch:
        raise ValueError("loss history length must equal the completed epoch")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("loss history must contain finite numbers")
        result.append(float(value))
    return result


def _epoch(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_EPOCH:
        raise ValueError(f"completed_epoch must be an integer from 0 through {_MAX_EPOCH}")
    return value


def _manifest_metadata(path: Path, manifest_bytes: bytes, manifest: dict[str, object]) -> dict[str, object]:
    epoch = _epoch(manifest.get("completed_epoch"))
    history = _history(manifest.get("history"), epoch)
    if manifest.get("history_sha256") != _canonical_sha256(history):
        raise ValueError(f"checkpoint {path} loss history hash does not match")
    bindings = manifest.get("bindings")
    if not isinstance(bindings, dict) or manifest.get("bindings_sha256") != _canonical_sha256(bindings):
        raise ValueError(f"checkpoint {path} bindings hash does not match")
    order_length = manifest.get("order_history_length")
    order_hash = manifest.get("order_history_sha256")
    if order_length is None:
        if order_hash is not None:
            raise ValueError(f"checkpoint {path} order history metadata is inconsistent")
    elif (isinstance(order_length, bool) or not isinstance(order_length, int)
          or order_length != epoch or not _digest(order_hash)):
        raise ValueError(f"checkpoint {path} order history metadata is invalid")
    trainable = manifest.get("trainable_parameters")
    if (not isinstance(trainable, list) or not trainable
            or any(not isinstance(item, dict) or set(item) != {"name", "shape", "dtype"}
                   or not isinstance(item["name"], str)
                   or not isinstance(item["shape"], list)
                   or any(isinstance(size, bool) or not isinstance(size, int) or size < 0
                          for size in item["shape"])
                   or not isinstance(item["dtype"], str)
                   for item in trainable)
            or len({item["name"] for item in trainable}) != len(trainable)):
        raise ValueError(f"checkpoint {path} trainable parameter metadata is invalid")
    optimizer = manifest.get("optimizer")
    if (not isinstance(optimizer, dict) or set(optimizer) != {"class", "groups"}
            or not isinstance(optimizer["class"], str) or not optimizer["class"]
            or not isinstance(optimizer["groups"], list) or not optimizer["groups"]):
        raise ValueError(f"checkpoint {path} optimizer metadata is invalid")
    optimizer_names = []
    for group in optimizer["groups"]:
        if (not isinstance(group, dict)
                or set(group) != {"parameter_names", "lr", "weight_decay"}
                or not isinstance(group["parameter_names"], list)
                or any(not isinstance(name, str) for name in group["parameter_names"])):
            raise ValueError(f"checkpoint {path} optimizer parameter groups are invalid")
        _number(group["lr"], "learning rate")
        _number(group["weight_decay"], "weight decay")
        optimizer_names.extend(group["parameter_names"])
    if len(optimizer_names) != len(trainable) or set(optimizer_names) != {item["name"] for item in trainable}:
        raise ValueError(f"checkpoint {path} optimizer parameter mapping is incomplete")
    if manifest.get("payload_file") != _STATE_FILE or not _digest(manifest.get("payload_sha256")):
        raise ValueError(f"checkpoint {path} payload metadata is invalid")
    if path.name != f"epoch_{epoch:04d}":
        raise ValueError(f"checkpoint {path} directory does not match its completed epoch")
    if _file_sha256(path / _STATE_FILE) != manifest["payload_sha256"]:
        raise ValueError(f"checkpoint {path} payload SHA-256 does not match")
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "role": STATE_ROLE,
        "completed_epoch": epoch,
        "checkpoint_path": str(path),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "payload_sha256": manifest["payload_sha256"],
        "bindings": bindings,
        "bindings_sha256": manifest["bindings_sha256"],
        "history": history,
        "history_sha256": manifest["history_sha256"],
        "order_history_sha256": order_hash,
        "order_history_length": order_length,
        "trainable_parameters": trainable,
        "optimizer": optimizer,
    }


def model_fingerprint(model: object) -> str:
    """Hash a module's state names, dtypes, shapes, and canonical tensor bytes."""
    torch = _torch()
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch module")
    state = model.state_dict()
    digest = hashlib.sha256(b"pferi.model_state.1\0")
    for name, tensor in sorted(state.items()):
        if not isinstance(name, str) or not torch.is_tensor(tensor) or tensor.layout != torch.strided:
            raise ValueError("model state must contain named dense tensors")
        descriptor = _canonical_json({
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
        })
        digest.update(len(descriptor).to_bytes(8, "big"))
        digest.update(descriptor)
        raw = tensor.detach().to(device="cpu").reshape(-1).contiguous().view(torch.uint8).numpy()
        digest.update(memoryview(raw).cast("B"))
    return digest.hexdigest()


def fsync_directory(path: Path) -> None:
    """Flush directory entries after publishing a checkpoint directory."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _mkdir_durable(path: Path) -> Path:
    directory = Path(os.path.abspath(path))
    missing = []
    current = directory
    while not current.exists():
        missing.append(current)
        current = current.parent
    if not current.is_dir():
        raise ValueError(f"checkpoint root parent {current} is not a directory")
    for created in reversed(missing):
        created.mkdir()
        fsync_directory(created.parent)
    return directory


def inspect_training_checkpoint(
    checkpoint_dir: Path, *, expected_bindings: dict | None = None,
) -> dict[str, object]:
    """Validate a published checkpoint using only standard-library metadata reads."""
    path = Path(checkpoint_dir)
    if not path.is_dir():
        raise ValueError(f"checkpoint directory {path} is missing")
    manifest_path = path / _MANIFEST_FILE
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"checkpoint {path} manifest cannot be read: {error}") from error
    required = {
        "schema_version", "role", "completed_epoch", "payload_file", "payload_sha256",
        "bindings", "bindings_sha256", "history", "history_sha256",
        "order_history_length", "order_history_sha256", "trainable_parameters", "optimizer",
    }
    if (not isinstance(manifest, dict) or set(manifest) != required
            or manifest["schema_version"] != STATE_SCHEMA_VERSION
            or manifest["role"] != STATE_ROLE):
        raise ValueError(f"checkpoint {path} has an unsupported schema or role")
    try:
        metadata = _manifest_metadata(path, manifest_bytes, manifest)
    except OSError as error:
        raise ValueError(f"checkpoint {path} payload cannot be read: {error}") from error
    if expected_bindings is not None:
        expected = _json_object(expected_bindings, "expected_bindings")
        if _canonical_sha256(expected) != metadata["bindings_sha256"] or expected != metadata["bindings"]:
            raise ValueError(f"checkpoint {path} bindings do not match the current run")
    return metadata


def find_training_checkpoint(
    checkpoint_root: Path, *, expected_bindings: dict | None = None,
) -> dict[str, object] | None:
    """Return the latest valid contiguous epoch checkpoint, ignoring pending writes."""
    root = Path(checkpoint_root)
    if not root.exists():
        return None
    if not root.is_dir():
        raise ValueError(f"checkpoint root {root} is not a directory")
    published = []
    for child in root.iterdir():
        if child.name.startswith("epoch_"):
            match = _EPOCH_DIRECTORY.fullmatch(child.name)
            if match is None or not child.is_dir():
                raise ValueError(f"published checkpoint path {child} is malformed")
            published.append((int(match.group(1)), child))
    if not published:
        return None
    published.sort()
    epochs = [epoch for epoch, _ in published]
    if epochs[0] not in (0, 1) or epochs != list(range(epochs[0], epochs[-1] + 1)):
        raise ValueError(f"checkpoint root {root} has a gap in its published epoch history")
    checkpoints = [
        inspect_training_checkpoint(path, expected_bindings=expected_bindings)
        for _, path in published
    ]
    return checkpoints[-1]


def save_training_checkpoint(
    checkpoint_root: Path,
    model: object,
    optimizer: object,
    shuffle_generator: object,
    *,
    completed_epoch: int,
    history: list[float],
    bindings: dict,
    order_history: list[str] | None = None,
) -> dict[str, object]:
    """Durably publish one immutable completed-epoch full training state."""
    torch = _torch()
    epoch = _epoch(completed_epoch)
    losses = _history(history, epoch)
    if order_history is not None and (
        not isinstance(order_history, list) or len(order_history) != epoch
        or any(not isinstance(order, str) for order in order_history)
    ):
        raise ValueError("order history length must equal the completed epoch and contain strings")
    normalized_bindings = _json_object(bindings, "bindings")
    binding_hash = _canonical_sha256(normalized_bindings)
    parameter_state, parameter_metadata = _trainable_parameters(model)
    optimizer_metadata = _optimizer_metadata(model, optimizer)
    optimizer_state = optimizer.state_dict()
    _safe_tree(optimizer_state, torch, "optimizer state")
    if not isinstance(shuffle_generator, torch.Generator):
        raise TypeError("shuffle_generator must be a torch Generator")

    cuda_count = torch.cuda.device_count()
    cuda_states = torch.cuda.get_rng_state_all() if cuda_count else []
    if len(cuda_states) != cuda_count:
        raise RuntimeError("PyTorch returned an incomplete CUDA RNG state list")
    numpy_state = _numpy_state()
    generator_state = shuffle_generator.get_state().detach().cpu().clone()
    random_states = {
        "python": random.getstate(),
        "numpy": numpy_state,
        "torch_cpu": torch.get_rng_state().clone(),
        "cuda_device_count": cuda_count,
        "cuda": [state.detach().cpu().clone() for state in cuda_states],
        "shuffle_device": str(shuffle_generator.device),
        "shuffle": generator_state,
    }
    payload = {
        "schema_version": STATE_SCHEMA_VERSION,
        "role": STATE_ROLE,
        "completed_epoch": epoch,
        "bindings": normalized_bindings,
        "bindings_sha256": binding_hash,
        "trainable_parameters": parameter_state,
        "optimizer": optimizer_state,
        "optimizer_metadata": optimizer_metadata,
        "scheduler_state": None,
        "random_states": random_states,
        "history": losses,
        "order_history": order_history,
    }
    _safe_tree(payload, torch, "training state")

    order_hash = None if order_history is None else _canonical_sha256(order_history)
    root = _mkdir_durable(Path(checkpoint_root))
    target = root / f"epoch_{epoch:04d}"
    if target.exists():
        raise FileExistsError(f"checkpoint epoch {epoch} already exists at {target}")
    staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    state_path = staging / _STATE_FILE
    with state_path.open("xb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    manifest = {
        "schema_version": STATE_SCHEMA_VERSION,
        "role": STATE_ROLE,
        "completed_epoch": epoch,
        "payload_file": _STATE_FILE,
        "payload_sha256": _file_sha256(state_path),
        "bindings": normalized_bindings,
        "bindings_sha256": binding_hash,
        "history": losses,
        "history_sha256": _canonical_sha256(losses),
        "order_history_length": None if order_history is None else len(order_history),
        "order_history_sha256": order_hash,
        "trainable_parameters": parameter_metadata,
        "optimizer": optimizer_metadata,
    }
    _atomic_write_json(manifest, staging / _MANIFEST_FILE)
    fsync_directory(staging)
    if target.exists():
        raise FileExistsError(f"checkpoint epoch {epoch} already exists at {target}")
    os.rename(staging, target)
    fsync_directory(root)
    return inspect_training_checkpoint(target, expected_bindings=normalized_bindings)


def _validate_numpy_state(value: object):
    import numpy as np

    if not isinstance(value, (tuple, list)) or len(value) != 5:
        raise ValueError("checkpoint NumPy RNG state is invalid")
    algorithm, keys, position, has_gaussian, cached_gaussian = value
    if (not isinstance(algorithm, str) or not isinstance(keys, list)
            or any(isinstance(item, bool) or not isinstance(item, int) for item in keys)
            or isinstance(position, bool) or not isinstance(position, int)
            or isinstance(has_gaussian, bool) or not isinstance(has_gaussian, int)
            or isinstance(cached_gaussian, bool) or not isinstance(cached_gaussian, (int, float))):
        raise ValueError("checkpoint NumPy RNG state is invalid")
    state = (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, float(cached_gaussian))
    np.random.RandomState().set_state(state)
    return state


def _validate_optimizer_state(state: object, metadata: dict[str, object]) -> None:
    if not isinstance(state, dict) or set(state) != {"state", "param_groups"}:
        raise ValueError("checkpoint optimizer state has an unsupported structure")
    groups = state["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(metadata["groups"]):
        raise ValueError("checkpoint optimizer parameter groups do not match")
    parameter_ids = []
    for saved_group, expected_group in zip(groups, metadata["groups"]):
        if not isinstance(saved_group, dict) or not isinstance(saved_group.get("params"), list):
            raise ValueError("checkpoint optimizer parameter group is invalid")
        identifiers = saved_group["params"]
        if len(identifiers) != len(expected_group["parameter_names"]):
            raise ValueError("checkpoint optimizer parameter mapping does not match")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in identifiers):
            raise ValueError("checkpoint optimizer parameter identifiers are invalid")
        parameter_ids.extend(identifiers)
        if (_number(saved_group.get("lr"), "learning rate") != expected_group["lr"]
                or _number(saved_group.get("weight_decay"), "weight decay") != expected_group["weight_decay"]):
            raise ValueError("checkpoint optimizer settings do not match its metadata")
    if len(set(parameter_ids)) != len(parameter_ids):
        raise ValueError("checkpoint optimizer parameter identifiers are duplicated")
    optimizer_slots = state["state"]
    if not isinstance(optimizer_slots, dict) or not set(optimizer_slots).issubset(parameter_ids):
        raise ValueError("checkpoint optimizer slots do not match its parameter groups")


def restore_training_checkpoint(
    checkpoint_dir: Path,
    model: object,
    optimizer: object,
    shuffle_generator: object,
    *,
    expected_bindings: dict,
) -> dict[str, object]:
    """Restore validated deltas, optimizer state, and all training RNG streams."""
    torch = _torch()
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch module")
    if not isinstance(shuffle_generator, torch.Generator):
        raise TypeError("shuffle_generator must be a torch Generator")
    metadata = inspect_training_checkpoint(checkpoint_dir, expected_bindings=expected_bindings)
    path = Path(checkpoint_dir)
    try:
        payload = torch.load(path / _STATE_FILE, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"checkpoint {path} state cannot be safely loaded: {error}") from error
    required = {
        "schema_version", "role", "completed_epoch", "bindings", "bindings_sha256",
        "trainable_parameters", "optimizer", "optimizer_metadata", "scheduler_state", "random_states",
        "history", "order_history",
    }
    if (not isinstance(payload, dict) or set(payload) != required
            or payload["schema_version"] != STATE_SCHEMA_VERSION
            or payload["role"] != STATE_ROLE
            or payload["completed_epoch"] != metadata["completed_epoch"]
            or payload["bindings"] != metadata["bindings"]
            or payload["bindings_sha256"] != metadata["bindings_sha256"]
            or payload["history"] != metadata["history"]
            or payload["scheduler_state"] is not None):
        raise ValueError(f"checkpoint {path} state does not match its manifest")
    if payload["optimizer_metadata"] != metadata["optimizer"]:
        raise ValueError(f"checkpoint {path} optimizer metadata does not match its manifest")
    orders = payload["order_history"]
    if metadata["order_history_length"] is None:
        if orders is not None:
            raise ValueError(f"checkpoint {path} order history does not match its manifest")
    elif (not isinstance(orders, list) or len(orders) != metadata["completed_epoch"]
          or any(not isinstance(order, str) for order in orders)
          or _canonical_sha256(orders) != metadata["order_history_sha256"]):
        raise ValueError(f"checkpoint {path} order history does not match its manifest")

    parameter_state = payload["trainable_parameters"]
    if not isinstance(parameter_state, dict):
        raise ValueError(f"checkpoint {path} trainable parameter state is invalid")
    current_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    expected_parameter_metadata = [
        {"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype)}
        for name, parameter in current_parameters.items()
    ]
    if expected_parameter_metadata != metadata["trainable_parameters"] or set(parameter_state) != set(current_parameters):
        raise ValueError(f"checkpoint {path} trainable parameters do not match the model")
    for name, parameter in current_parameters.items():
        saved = parameter_state[name]
        if (not torch.is_tensor(saved) or list(saved.shape) != list(parameter.shape)
                or saved.dtype != parameter.dtype or saved.device.type != "cpu"):
            raise ValueError(f"checkpoint {path} parameter {name!r} has an incompatible shape or dtype")
        if (saved.is_floating_point() or saved.is_complex()) and not torch.isfinite(saved).all().item():
            raise FloatingPointError(f"checkpoint {path} parameter {name!r} is not finite")

    current_optimizer = _optimizer_metadata(model, optimizer)
    if current_optimizer != metadata["optimizer"]:
        raise ValueError(f"checkpoint {path} optimizer class, parameters, learning rate, or weight decay do not match")
    optimizer_state = payload["optimizer"]
    _safe_tree(optimizer_state, torch, "optimizer state")
    _validate_optimizer_state(optimizer_state, current_optimizer)

    rng = payload["random_states"]
    if not isinstance(rng, dict) or set(rng) != {
        "python", "numpy", "torch_cpu", "cuda_device_count", "cuda", "shuffle_device", "shuffle",
    }:
        raise ValueError(f"checkpoint {path} random state is invalid")
    if str(shuffle_generator.device) != rng["shuffle_device"]:
        raise ValueError(f"checkpoint {path} shuffle generator device does not match")
    random.Random().setstate(rng["python"])
    numpy_state = _validate_numpy_state(rng["numpy"])
    if (not torch.is_tensor(rng["torch_cpu"]) or rng["torch_cpu"].device.type != "cpu"
            or rng["torch_cpu"].dtype != torch.uint8):
        raise ValueError(f"checkpoint {path} CPU RNG state is invalid")
    torch.Generator(device="cpu").set_state(rng["torch_cpu"])
    cuda_count = rng["cuda_device_count"]
    cuda_states = rng["cuda"]
    if (isinstance(cuda_count, bool) or not isinstance(cuda_count, int)
            or cuda_count != torch.cuda.device_count() or not isinstance(cuda_states, list)
            or len(cuda_states) != cuda_count
            or any(not torch.is_tensor(state) or state.device.type != "cpu" or state.dtype != torch.uint8
                   for state in cuda_states)):
        raise ValueError(f"checkpoint {path} CUDA device count or RNG state does not match")
    if (not torch.is_tensor(rng["shuffle"]) or rng["shuffle"].device.type != "cpu"
            or rng["shuffle"].dtype != torch.uint8):
        raise ValueError(f"checkpoint {path} shuffle RNG state is invalid")
    torch.Generator(device=str(shuffle_generator.device)).set_state(rng["shuffle"])

    optimizer.load_state_dict(optimizer_state)
    with torch.no_grad():
        for name, parameter in current_parameters.items():
            parameter.copy_(parameter_state[name].to(device=parameter.device))

    random.setstate(rng["python"])
    import numpy as np

    np.random.set_state(numpy_state)
    torch.set_rng_state(rng["torch_cpu"])
    if cuda_count:
        torch.cuda.set_rng_state_all(cuda_states)
    shuffle_generator.set_state(rng["shuffle"])
    return {
        "completed_epoch": metadata["completed_epoch"],
        "history": list(metadata["history"]),
        "order_history": None if orders is None else list(orders),
        "metadata": metadata,
    }
