"""Strict local-checkpoint adapter for DenseMatching SFNet raw correlations."""

# Modified 2026-11-03: SFNet input preprocessing is adapted from DenseMatching.
# Retain the GPL-3.0 source terms and notices in _vendor/sfnet_raw/provenance.json.

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from ._vendor.sfnet_raw.model import SFNetRaw, raw_correlations


NETWORK_SIZE = (320, 320)
FEATURE_GRID_HW = (20, 20)
FEATURE_METHOD_VERSION = "pferi.sfnet_per_image_features.1"
_RAW_OUTPUT_KEYS = {
    "correlation_from_s_to_t", "correlation_from_t_to_s", "target_feat",
}
_FEATURE_RECORD_KEYS = {
    "method_version", "native_size", "network_size", "feature_grid_hw", "feature3", "feature4",
}


class _LegacyTrainingRecord:
    pass


def _new_model():
    return SFNetRaw()


def _state_mapping(payload):
    if not isinstance(payload, Mapping):
        raise ValueError("SFNet checkpoint must be a state mapping")
    if "state_dict" in payload:
        state = payload["state_dict"]
    else:
        state = payload
    if not isinstance(state, Mapping):
        raise ValueError("SFNet checkpoint state_dict must be a mapping")
    if any(not isinstance(name, str) for name in state):
        raise ValueError("SFNet checkpoint state keys must be strings")
    return state


def _validate_state_dict(state, expected):
    expected_keys = set(expected)
    actual_keys = set(state)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(f"SFNet checkpoint key mismatch: missing={missing}, unexpected={unexpected}")
    for name, expected_tensor in expected.items():
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"SFNet checkpoint value {name} must be a tensor")
        if tensor.shape != expected_tensor.shape:
            raise ValueError(
                f"SFNet checkpoint tensor {name} has shape {tuple(tensor.shape)}, "
                f"expected {tuple(expected_tensor.shape)}"
            )
        if tensor.dtype != expected_tensor.dtype:
            raise ValueError(
                f"SFNet checkpoint tensor {name} has dtype {tensor.dtype}, "
                f"expected {expected_tensor.dtype}"
            )
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"SFNet checkpoint tensor {name} must be finite")


def load_sfnet_raw(checkpoint: Path) -> nn.Module:
    """Load a complete local SFNet checkpoint without network access or key repair."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SFNet checkpoint is not a local file: {checkpoint}")
    try:
        # These two upstream globals are inert legacy training logs, never model code.
        with torch.serialization.safe_globals([
            (_LegacyTrainingRecord, "admin.stats.AverageMeter"),
            (_LegacyTrainingRecord, "admin.stats.StatValue"),
        ]):
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"SFNet checkpoint {checkpoint} cannot be safely loaded: {error}") from error
    state = _state_mapping(payload)
    del payload
    model = _new_model().to(device="cpu", dtype=torch.float32)
    _validate_state_dict(state, model.state_dict())
    model.load_state_dict(state, strict=True)
    return model.eval()


def _preprocess(image: Image.Image) -> torch.Tensor:
    if not isinstance(image, Image.Image):
        raise TypeError("SFNet inputs must be PIL images")
    if image.mode != "RGB":
        raise ValueError("SFNet inputs must be RGB images")
    pixels = np.asarray(image, dtype=np.uint8)
    tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).float()
    tensor = F.interpolate(tensor, size=NETWORK_SIZE, mode="area").div_(255.0)
    mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = tensor.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (tensor - mean) / std


def _require_eval_model(model: nn.Module) -> None:
    if not isinstance(model, nn.Module):
        raise TypeError("SFNet model must be a torch module")
    if any(module.training for module in model.modules()):
        raise ValueError("SFNet feature reuse requires an eval-mode model and childmodules")


def _validate_feature_tensor(name: str, tensor: torch.Tensor, shape: tuple[int, ...]) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
        raise TypeError(f"SFNet {name} must be a float32 tensor")
    if tensor.device.type != "cpu":
        raise ValueError(f"SFNet {name} must be on CPU")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"SFNet {name} must have shape {shape}")
    if torch.is_inference(tensor) or tensor.requires_grad or tensor.grad_fn is not None:
        raise ValueError(f"SFNet {name} must be a normal detached tensor")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"SFNet {name} must be finite")


def extract_sfnet_features(model: nn.Module, image: Image.Image) -> dict:
    """Return one eval-only, detached per-image SFNet feature record."""
    _require_eval_model(model)
    with torch.inference_mode(False), torch.no_grad():
        image_tensor = _preprocess(image)
        feature3, feature4 = model.extract_features(image_tensor)
        if not isinstance(feature3, torch.Tensor) or not isinstance(feature4, torch.Tensor):
            raise TypeError("SFNet extract_features must return two tensors")
        feature3 = feature3.detach()
        feature4 = feature4.detach()
        _validate_feature_tensor("feature3", feature3, (1, 1024, *FEATURE_GRID_HW))
        _validate_feature_tensor("feature4", feature4, (1, 2048, *FEATURE_GRID_HW))

    return {
        "method_version": FEATURE_METHOD_VERSION,
        "native_size": [image.width, image.height],
        "network_size": list(NETWORK_SIZE),
        "feature_grid_hw": list(FEATURE_GRID_HW),
        "feature3": feature3,
        "feature4": feature4,
    }


def _validate_feature_record(record: Mapping, name: str) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    if not isinstance(record, Mapping):
        raise TypeError(f"SFNet {name} feature record must be a mapping")
    if set(record) != _FEATURE_RECORD_KEYS:
        raise ValueError(f"SFNet {name} feature record has an invalid schema")
    if record["method_version"] != FEATURE_METHOD_VERSION:
        raise ValueError(f"SFNet {name} feature record has an unsupported method_version")
    if type(record["network_size"]) is not list or record["network_size"] != list(NETWORK_SIZE):
        raise ValueError(f"SFNet {name} feature record has an invalid network_size")
    if type(record["feature_grid_hw"]) is not list or record["feature_grid_hw"] != list(FEATURE_GRID_HW):
        raise ValueError(f"SFNet {name} feature record has an invalid feature_grid_hw")
    native_size = record["native_size"]
    if (
        type(native_size) is not list
        or len(native_size) != 2
        or any(type(size) is not int or size <= 0 for size in native_size)
    ):
        raise ValueError(f"SFNet {name} native_size must contain positive integer width and height")
    feature3 = record["feature3"]
    feature4 = record["feature4"]
    _validate_feature_tensor(f"{name} feature3", feature3, (1, 1024, *FEATURE_GRID_HW))
    _validate_feature_tensor(f"{name} feature4", feature4, (1, 2048, *FEATURE_GRID_HW))
    return native_size, feature3, feature4


def correlate_sfnet_features(model: nn.Module, source_record: Mapping, target_record: Mapping) -> dict:
    """Correlate two validated per-image SFNet feature records without extraction."""
    _require_eval_model(model)
    source_size, source_feat3, source_feat4 = _validate_feature_record(source_record, "source")
    target_size, target_feat3, target_feat4 = _validate_feature_record(target_record, "target")
    with torch.inference_mode(False), torch.no_grad():
        corr_s2t, corr_t2s = raw_correlations(
            model.matching_layer, source_feat3, target_feat3, source_feat4, target_feat4,
        )
    return {
        "source_native_size": source_size,
        "target_native_size": target_size,
        "network_size": list(NETWORK_SIZE),
        "feature_grid_hw": list(FEATURE_GRID_HW),
        "tensor_layout": {
            "correlation_from_s_to_t": "B,TARGET_FLAT_YX,SOURCE_Y,SOURCE_X",
            "correlation_from_t_to_s": "B,SOURCE_FLAT_YX,TARGET_Y,TARGET_X",
            "target_feat": "B,C,Y,X",
        },
        "correlation_from_s_to_t": corr_s2t,
        "correlation_from_t_to_s": corr_t2s,
        "target_feat": target_feat4,
    }


def extract_sfnet_raw(model: nn.Module, source: Image.Image, target: Image.Image) -> dict:
    """Return both complete SFNet raw correlations for one delivered RGB pair.

    Correlation values are upstream similarity scores, not probabilities or
    calibrated anatomical confidence. Native sizes are reported as width, height.
    """
    source_tensor = _preprocess(source)
    target_tensor = _preprocess(target)
    output = model(source_tensor, target_tensor)
    if not isinstance(output, dict) or set(output) != _RAW_OUTPUT_KEYS:
        raise ValueError("SFNet raw forward must return both correlations and target_feat")
    source_corr = output["correlation_from_s_to_t"]
    target_corr = output["correlation_from_t_to_s"]
    target_feat = output["target_feat"]
    for name, tensor in (
        ("correlation_from_s_to_t", source_corr),
        ("correlation_from_t_to_s", target_corr),
        ("target_feat", target_feat),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise TypeError(f"SFNet {name} must be a float32 tensor")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"SFNet {name} must be finite")
    expected_correlation_shape = (1, FEATURE_GRID_HW[0] * FEATURE_GRID_HW[1], *FEATURE_GRID_HW)
    if tuple(source_corr.shape) != expected_correlation_shape or tuple(target_corr.shape) != expected_correlation_shape:
        raise ValueError(f"SFNet correlations must have shape {expected_correlation_shape}")
    if tuple(target_feat.shape) != (1, 2048, *FEATURE_GRID_HW):
        raise ValueError("SFNet target_feat must have shape (1, 2048, 20, 20)")

    return {
        "source_native_size": [source.width, source.height],
        "target_native_size": [target.width, target.height],
        "network_size": list(NETWORK_SIZE),
        "feature_grid_hw": list(FEATURE_GRID_HW),
        "tensor_layout": {
            "correlation_from_s_to_t": "B,TARGET_FLAT_YX,SOURCE_Y,SOURCE_X",
            "correlation_from_t_to_s": "B,SOURCE_FLAT_YX,TARGET_Y,TARGET_X",
            "target_feat": "B,C,Y,X",
        },
        "correlation_from_s_to_t": source_corr,
        "correlation_from_t_to_s": target_corr,
        "target_feat": target_feat,
    }
