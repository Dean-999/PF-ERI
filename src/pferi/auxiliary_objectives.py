"""Reusable, same-resolution tensor objectives for auxiliary training."""

# Geometry adapters below are modified from DenseMatching under LGPL-2.1 on 2026-11-03;
# see pferi/_vendor/warp_consistency/provenance.json for immutable source details.
# The ranking adapter uses the MIT-licensed RankIQA core adapted on 2026-11-03;
# see pferi/_vendor/rank_iqa/provenance.json for its pinned source and license.

from __future__ import annotations

import math
from collections.abc import Callable
from numbers import Real

import torch
from torch import Tensor

from pferi._vendor.rank_iqa.core import pairwise_hinge_loss
from pferi._vendor.warp_consistency.core import in_view_mask, warp


def _require_finite_float_tensor(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must contain only finite values")


def _require_flow(flow: Tensor, name: str, reference: Tensor | None = None) -> None:
    _require_finite_float_tensor(flow, name)
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"{name} must have shape Bx2xHxW")
    if reference is not None and (
        flow.shape != reference.shape or flow.dtype != reference.dtype or flow.device != reference.device
    ):
        raise ValueError(f"{name} must match the reference flow's shape, dtype, and device")


def _require_scalar_loss(loss: object, name: str) -> Tensor:
    if not isinstance(loss, Tensor) or not loss.is_floating_point() or loss.ndim != 0:
        raise TypeError(f"objective must return a floating-point scalar Tensor for {name}")
    if not torch.isfinite(loss).item():
        raise ValueError(f"objective returned a non-finite scalar for {name}")
    return loss


def make_warp_triplet(source_image: Tensor, target_image: Tensor, known_flow: Tensor):
    """Warp target into target-prime using backward pixel flow in (x, y) order.

    Returns ``(source, target, target_prime, detached_known_flow, in_view_mask)``.
    Images are BCHW; flow is Bx2xHxW and maps target-prime pixels into target.
    """
    _require_finite_float_tensor(source_image, "source_image")
    _require_finite_float_tensor(target_image, "target_image")
    if source_image.ndim != 4 or source_image.shape[1] < 1:
        raise ValueError("source_image must have shape BxCxHxW with C >= 1")
    if target_image.shape != source_image.shape:
        raise ValueError("target_image must match source_image shape")
    if target_image.dtype != source_image.dtype or target_image.device != source_image.device:
        raise ValueError("source_image and target_image must match in dtype and device")
    batch, _, height, width = source_image.shape
    if height < 2 or width < 2:
        raise ValueError("images must have height and width of at least 2")
    _require_flow(known_flow, "known_flow")
    if known_flow.shape != (batch, 2, height, width):
        raise ValueError("known_flow must match the images' batch and spatial dimensions")
    if known_flow.dtype != source_image.dtype or known_flow.device != source_image.device:
        raise ValueError("known_flow must match the images' dtype and device")

    known_flow = known_flow.detach()
    target_prime = warp(target_image, known_flow, padding_mode="border")
    return source_image, target_image, target_prime, known_flow, in_view_mask(known_flow)


def warp_consistency_terms(
    direct_flow: Tensor,
    target_prime_to_source_flow: Tensor,
    source_to_target_flow: Tensor,
    known_flow: Tensor,
    valid_mask: Tensor,
    *,
    objective: Callable[[Tensor, Tensor, Tensor], Tensor],
) -> dict[str, Tensor]:
    """Compute direct warp supervision and composed W-bipath supervision.

    Every flow is in pixel units with channels ordered (x, y), at the same
    resolution. The bipath composition is ``f + warp(g, f.detach())``.
    ``direct_mask`` is the validated supplied mask; ``bipath_mask`` also
    requires the target-prime-to-source destination to be in view.
    """
    _require_flow(direct_flow, "direct_flow")
    _require_flow(target_prime_to_source_flow, "target_prime_to_source_flow", direct_flow)
    _require_flow(source_to_target_flow, "source_to_target_flow", direct_flow)
    _require_flow(known_flow, "known_flow", direct_flow)
    if direct_flow.shape[-2] < 2 or direct_flow.shape[-1] < 2:
        raise ValueError("flows must have height and width of at least 2")
    if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be a boolean BxHxW tensor")
    if valid_mask.shape != (direct_flow.shape[0], *direct_flow.shape[-2:]):
        raise ValueError("valid_mask must match the flows' batch and spatial dimensions")
    if valid_mask.device != direct_flow.device:
        raise ValueError("valid_mask must be on the flows' device")
    if not callable(objective):
        raise TypeError("objective must be callable")

    known_flow = known_flow.detach()
    if (valid_mask & ~in_view_mask(known_flow)).any().item():
        raise ValueError("valid_mask marks pixels outside the known_flow in-view domain")
    direct_mask = valid_mask
    if not direct_mask.any().item():
        raise ValueError("valid_mask contains no known-flow supervision")

    bipath_mask = direct_mask & in_view_mask(target_prime_to_source_flow.detach())
    if not bipath_mask.any().item():
        raise ValueError("no valid supervision remains inside the bipath in-view domain")

    composed_flow = target_prime_to_source_flow + warp(
        source_to_target_flow,
        target_prime_to_source_flow.detach(),
        padding_mode="zeros",
    )
    direct_loss = _require_scalar_loss(
        objective(direct_flow, known_flow, direct_mask), "direct warp supervision"
    )
    w_bipath_loss = _require_scalar_loss(
        objective(composed_flow, known_flow, bipath_mask), "W-bipath supervision"
    )
    return {
        "direct_loss": direct_loss,
        "w_bipath_loss": w_bipath_loss,
        "composed_flow": composed_flow,
        "direct_mask": direct_mask,
        "bipath_mask": bipath_mask,
    }


def rank_iqa_loss(scores: Tensor, *, margin: float) -> Tensor:
    """Apply all ordered, within-row hinge pairs; higher scores rank better."""
    _require_finite_float_tensor(scores, "scores")
    if scores.ndim != 2 or scores.shape[0] < 1 or scores.shape[1] < 2:
        raise ValueError("scores must have shape GxL with G >= 1 and L >= 2")
    if isinstance(margin, bool) or not isinstance(margin, Real):
        raise TypeError("margin must be a finite nonnegative real number")
    margin = float(margin)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be a finite nonnegative real number")

    loss = pairwise_hinge_loss(scores, margin)
    if not torch.isfinite(loss).item():
        raise ValueError("ranking loss is non-finite")
    return loss
