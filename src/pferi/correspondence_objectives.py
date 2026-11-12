"""Differentiable objectives for sparse correspondence supervision.

The symmetric cross-entropy objective follows Diffusion Hyperfeatures,
NeurIPS 2023, Section 3.2 and its Apache-2.0 ``compute_clip_loss`` reference
implementation; this implementation is independent.
"""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch import Tensor
from torch.nn import functional as F


def _stable_nonnegative_mean(values: Tensor) -> Tensor:
    if not torch.isfinite(values).all().item():
        raise ValueError("cross-entropy terms must be finite")
    # A constant rescaling preserves mean gradients and bounds the intermediate sum.
    maximum = values.detach().amax()
    if maximum.item() == 0:
        return values.mean()
    return (values / maximum).mean() * maximum


def _temperature_scale(temperature: Real, dtype: torch.dtype, device: torch.device) -> None:
    if (
        not isinstance(temperature, Real)
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be a finite positive real number")
    scale = torch.as_tensor(temperature, dtype=dtype, device=device).reciprocal()
    if not torch.isfinite(scale).item() or scale.item() <= 0:
        raise ValueError("temperature scale is not representable in the similarity dtype")


def _validate_indices(
    source_indices: Tensor,
    target_indices: Tensor,
    *,
    device: torch.device,
    source_count: int,
    target_count: int,
    device_name: str,
    grid_name: str,
) -> None:
    for name, indices in (("source_indices", source_indices), ("target_indices", target_indices)):
        if not isinstance(indices, Tensor) or indices.dtype != torch.int64:
            raise TypeError(f"{name} must be an int64 tensor")
        if indices.ndim != 1 or indices.numel() == 0:
            raise ValueError(f"{name} must be a nonempty one-dimensional tensor")
        if indices.device != device:
            raise ValueError(f"{name} must be on the same device as {device_name}")
    if source_indices.shape != target_indices.shape:
        raise ValueError("source_indices and target_indices must have equal lengths")
    if (
        (source_indices < 0).any().item()
        or (source_indices >= source_count).any().item()
        or (target_indices < 0).any().item()
        or (target_indices >= target_count).any().item()
    ):
        raise ValueError(f"correspondence indices are outside the {grid_name}")


def _scaled_logits(similarity: Tensor, temperature: Real) -> Tensor:
    working = similarity.float() if similarity.dtype in (torch.float16, torch.bfloat16) else similarity
    logits = working / temperature
    if not torch.isfinite(logits).all().item():
        raise ValueError("temperature-scaled similarity must contain only finite values")
    return logits


def _symmetric_cross_entropy(
    forward_logits: Tensor,
    reverse_logits: Tensor,
    source_indices: Tensor,
    target_indices: Tensor,
    output_dtype: torch.dtype,
) -> Tensor:
    forward = _stable_nonnegative_mean(
        F.cross_entropy(forward_logits, target_indices, reduction="none")
    )
    reverse = _stable_nonnegative_mean(
        F.cross_entropy(reverse_logits, source_indices, reduction="none")
    )
    loss = (0.5 * forward + 0.5 * reverse).to(output_dtype)
    if not torch.isfinite(loss).item():
        raise ValueError("correspondence loss is not finite")
    return loss


def symmetric_correspondence_loss(
    similarity: Tensor,
    source_indices: Tensor,
    target_indices: Tensor,
    *,
    temperature: Real,
) -> Tensor:
    """Return symmetric cross-entropy over complete source and target grids."""
    if not isinstance(similarity, Tensor) or not similarity.is_floating_point():
        raise TypeError("similarity must be a floating-point tensor")
    if similarity.ndim != 2 or not all(similarity.shape):
        raise ValueError("similarity must be a nonempty two-dimensional tensor")
    if not torch.isfinite(similarity).all().item():
        raise ValueError("similarity must contain only finite values")
    _temperature_scale(temperature, similarity.dtype, similarity.device)
    _validate_indices(
        source_indices,
        target_indices,
        device=similarity.device,
        source_count=similarity.shape[0],
        target_count=similarity.shape[1],
        device_name="similarity",
        grid_name="similarity grid",
    )
    logits = _scaled_logits(similarity, temperature)
    return _symmetric_cross_entropy(
        logits[source_indices],
        logits.T[target_indices],
        source_indices,
        target_indices,
        similarity.dtype,
    )


def sparse_correspondence_loss(
    source_descriptors: Tensor,
    target_descriptors: Tensor,
    source_indices: Tensor,
    target_indices: Tensor,
    *,
    temperature: Real,
) -> Tensor:
    """Compute symmetric full-grid cross-entropy for sparse token queries.

    Descriptor rows must already be L2-normalized. Only the requested query
    rows are materialized, while each query still competes against the full
    opposite descriptor grid.
    """
    for name, descriptors in (
        ("source_descriptors", source_descriptors),
        ("target_descriptors", target_descriptors),
    ):
        if not isinstance(descriptors, Tensor) or not descriptors.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
        if descriptors.ndim != 2 or not all(descriptors.shape):
            raise ValueError(f"{name} must be a nonempty two-dimensional tensor")
        if not torch.isfinite(descriptors).all().item():
            raise ValueError(f"{name} must contain only finite values")
    if source_descriptors.shape[1] != target_descriptors.shape[1]:
        raise ValueError("source and target descriptor dimensions must match")
    if source_descriptors.dtype != target_descriptors.dtype:
        raise ValueError("source and target descriptors must have the same dtype")
    if source_descriptors.device != target_descriptors.device:
        raise ValueError("source and target descriptors must be on the same device")

    _temperature_scale(temperature, source_descriptors.dtype, source_descriptors.device)
    _validate_indices(
        source_indices,
        target_indices,
        device=source_descriptors.device,
        source_count=source_descriptors.shape[0],
        target_count=target_descriptors.shape[0],
        device_name="descriptors",
        grid_name="descriptor grid",
    )
    forward = source_descriptors[source_indices] @ target_descriptors.T
    reverse = target_descriptors[target_indices] @ source_descriptors.T
    return _symmetric_cross_entropy(
        _scaled_logits(forward, temperature),
        _scaled_logits(reverse, temperature),
        source_indices,
        target_indices,
        source_descriptors.dtype,
    )
