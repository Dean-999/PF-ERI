"""Dense frozen-teacher response preservation for cross-image matching.

This independently implements the soft-response objective described in
DistillDIFT (arXiv:2412.03512, Section 3.2). It returns cross-entropy, so the
value at student/teacher equality is teacher entropy and its student gradient
is zero; teacher responses are detached. No temperature-squared multiplier or
penalty weight is applied.
"""

from __future__ import annotations

from numbers import Real

import torch
from torch import Tensor
from torch.nn import functional as F

from pferi.correspondence_objectives import (
    _scaled_logits,
    _stable_nonnegative_mean,
    _temperature_scale,
)


def symmetric_distillation_loss(
    student_similarity: Tensor,
    teacher_similarity: Tensor,
    *,
    temperature: Real,
) -> Tensor:
    """Return symmetric dense cross-entropy against detached teacher responses."""
    for name, similarity in (
        ("student_similarity", student_similarity),
        ("teacher_similarity", teacher_similarity),
    ):
        if not isinstance(similarity, Tensor) or not similarity.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
        if similarity.ndim != 2 or not all(similarity.shape):
            raise ValueError(f"{name} must be a nonempty two-dimensional tensor")
    if student_similarity.shape != teacher_similarity.shape:
        raise ValueError("student and teacher similarities must have the same shape")
    if student_similarity.dtype != teacher_similarity.dtype:
        raise ValueError("student and teacher similarities must have the same dtype")
    if student_similarity.device != teacher_similarity.device:
        raise ValueError("student and teacher similarities must be on the same device")
    if not torch.isfinite(student_similarity).all().item():
        raise ValueError("student_similarity must contain only finite values")
    if not torch.isfinite(teacher_similarity).all().item():
        raise ValueError("teacher_similarity must contain only finite values")

    _temperature_scale(temperature, student_similarity.dtype, student_similarity.device)
    student_logits = _scaled_logits(student_similarity, temperature)
    teacher_logits = _scaled_logits(teacher_similarity.detach(), temperature)
    student_log_probabilities = F.log_softmax(student_logits, dim=-1)
    teacher_probabilities = F.softmax(teacher_logits, dim=-1).detach()
    student_column_log_probabilities = F.log_softmax(student_logits.T, dim=-1)
    teacher_column_probabilities = F.softmax(teacher_logits.T, dim=-1).detach()
    if not torch.isfinite(student_log_probabilities).all().item():
        raise ValueError("student log probabilities must be finite")
    if not torch.isfinite(teacher_probabilities).all().item():
        raise ValueError("teacher probabilities must be finite")
    if not torch.isfinite(student_column_log_probabilities).all().item():
        raise ValueError("student column log probabilities must be finite")
    if not torch.isfinite(teacher_column_probabilities).all().item():
        raise ValueError("teacher column probabilities must be finite")

    row = _stable_nonnegative_mean(
        -(teacher_probabilities * student_log_probabilities).sum(dim=-1)
    )
    column = _stable_nonnegative_mean(
        -(teacher_column_probabilities * student_column_log_probabilities).sum(dim=-1)
    )
    loss = (0.5 * row + 0.5 * column).to(student_similarity.dtype)
    if not torch.isfinite(loss).item():
        raise ValueError("distillation loss is not finite")
    return loss
