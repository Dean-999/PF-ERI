import math

import pytest
import torch

from pferi.correspondence_learning import normalize_descriptors
from pferi.correspondence_objectives import (
    sparse_correspondence_loss,
    symmetric_correspondence_loss,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_uniform_rectangular_grid_has_analytic_loss_and_preserves_precision(dtype):
    similarity = torch.zeros((2, 3), dtype=dtype, requires_grad=True)
    loss = symmetric_correspondence_loss(
        similarity, torch.tensor([0, 1]), torch.tensor([1, 2]), temperature=1
    )
    gradient, = torch.autograd.grad(loss, similarity)

    assert loss.item() == pytest.approx(0.5 * (math.log(2) + math.log(3)))
    assert loss.dtype == gradient.dtype == similarity.dtype
    assert loss.device == gradient.device == similarity.device
    assert torch.isfinite(gradient).all()


def test_transposing_grid_and_swapping_images_preserves_loss():
    similarity = torch.tensor([[0.1, 1.2, -0.4], [0.7, -0.2, 0.5]])
    source, target = torch.tensor([0, 1]), torch.tensor([2, 0])

    forward = symmetric_correspondence_loss(similarity, source, target, temperature=0.7)
    swapped = symmetric_correspondence_loss(similarity.T, target, source, temperature=0.7)

    assert swapped.item() == pytest.approx(forward.item())


def test_unannotated_candidate_remains_in_the_softmax_denominator():
    source, target = torch.tensor([0]), torch.tensor([0])
    two_candidates = symmetric_correspondence_loss(
        torch.zeros((1, 2)), source, target, temperature=1
    )
    three_candidates = symmetric_correspondence_loss(
        torch.zeros((1, 3)), source, target, temperature=1
    )

    assert three_candidates.item() > two_candidates.item()
    assert three_candidates.item() - two_candidates.item() == pytest.approx(0.5 * math.log(3 / 2))


def test_outside_competitor_gets_correct_gradient_and_step_reduces_loss():
    similarity = torch.tensor([[2.0, 0.0, 1.0], [0.0, 0.0, 0.0]], requires_grad=True)
    source, target = torch.tensor([0]), torch.tensor([0])
    loss = symmetric_correspondence_loss(similarity, source, target, temperature=1)
    gradient, = torch.autograd.grad(loss, similarity)

    assert torch.isfinite(gradient).all()
    assert gradient[0, 2] > 0
    assert gradient[0, 0] < 0
    assert gradient[1, 0] > 0
    stepped = (similarity - 0.1 * gradient).detach()
    assert symmetric_correspondence_loss(stepped, source, target, temperature=1) < loss


def test_conflicting_references_keep_their_declared_frequency_and_entropy_floor():
    equal_conflicts = symmetric_correspondence_loss(
        torch.tensor([[0.0, -100.0, 0.0]]), torch.tensor([0, 0]), torch.tensor([0, 2]),
        temperature=1,
    )
    weighted_conflicts = symmetric_correspondence_loss(
        torch.tensor([[math.log(2 / 3), -100.0, math.log(1 / 3)]]),
        torch.tensor([0, 0, 0]), torch.tensor([0, 0, 2]), temperature=1,
    )

    assert equal_conflicts.item() == pytest.approx(0.5 * math.log(2))
    assert weighted_conflicts.item() == pytest.approx(
        0.5 * (-(2 / 3) * math.log(2 / 3) - (1 / 3) * math.log(1 / 3))
    )


def test_rejects_malformed_or_nonfinite_inputs():
    source, target = torch.tensor([0]), torch.tensor([0])
    with pytest.raises(ValueError, match="nonempty two-dimensional"):
        symmetric_correspondence_loss(torch.empty((0, 2)), source, target, temperature=1)
    with pytest.raises(ValueError, match="nonempty one-dimensional"):
        symmetric_correspondence_loss(
            torch.zeros((1, 2)), torch.tensor([], dtype=torch.int64), target, temperature=1
        )
    with pytest.raises(ValueError, match="equal lengths"):
        symmetric_correspondence_loss(torch.zeros((1, 2)), source, torch.tensor([0, 1]), temperature=1)
    with pytest.raises(TypeError, match="int64"):
        symmetric_correspondence_loss(torch.zeros((1, 2)), source.to(torch.int32), target, temperature=1)
    with pytest.raises(TypeError, match="floating-point"):
        symmetric_correspondence_loss(torch.ones((1, 2), dtype=torch.int64), source, target, temperature=1)
    with pytest.raises(ValueError, match="outside"):
        symmetric_correspondence_loss(torch.zeros((1, 2)), source, torch.tensor([2]), temperature=1)
    with pytest.raises(ValueError, match="finite values"):
        symmetric_correspondence_loss(torch.tensor([[float("nan")]]), source, target, temperature=1)


@pytest.mark.parametrize("temperature", [0, -1, True, float("nan"), float("inf")])
def test_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        symmetric_correspondence_loss(
            torch.zeros((1, 1)), torch.tensor([0]), torch.tensor([0]), temperature=temperature
        )


def test_rejects_unrepresentable_scale_and_loss():
    with pytest.raises(ValueError, match="scale is not representable"):
        symmetric_correspondence_loss(
            torch.zeros((1, 2), dtype=torch.float32), torch.tensor([0]), torch.tensor([0]),
            temperature=1e-40,
        )
    largest = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="scaled similarity"):
        symmetric_correspondence_loss(
            torch.tensor([[largest, 0.0]]), torch.tensor([0]), torch.tensor([0]), temperature=1e-6
        )
    with pytest.raises(ValueError, match="cross-entropy terms must be finite"):
        symmetric_correspondence_loss(
            torch.tensor([[-largest, largest]]), torch.tensor([0]), torch.tensor([0]), temperature=1
        )


@pytest.mark.parametrize("dtype, magnitude", [
    (torch.float16, 40000.0), (torch.float32, 2e38), (torch.float64, 1e308),
])
def test_representable_mean_does_not_overflow_its_intermediate_sum(dtype, magnitude):
    similarity = torch.tensor([[-magnitude, 0.0], [0.0, -magnitude]], dtype=dtype, requires_grad=True)
    indices = torch.tensor([0, 1])

    loss = symmetric_correspondence_loss(similarity, indices, indices, temperature=1)
    gradient, = torch.autograd.grad(loss, similarity)

    assert loss.dtype == gradient.dtype == dtype
    assert loss.item() == pytest.approx(magnitude)
    torch.testing.assert_close(gradient, torch.tensor([[-0.5, 0.5], [0.5, -0.5]], dtype=dtype))


def test_small_half_precision_loss_and_repeated_gradients_do_not_vanish():
    similarity = torch.tensor([[0.0, -12.0]], dtype=torch.float16, requires_grad=True)
    repeated = torch.zeros(4, dtype=torch.long)

    loss = symmetric_correspondence_loss(similarity, repeated, repeated, temperature=1)
    gradient, = torch.autograd.grad(loss, similarity)

    expected = torch.tensor(0.5 * math.log1p(math.exp(-12)), dtype=torch.float16)
    assert loss.item() == expected.item()
    assert torch.isfinite(gradient).all()
    assert gradient[0, 0] < 0 < gradient[0, 1]


def test_zero_loss_keeps_its_gradient_connection():
    similarity = torch.zeros((1, 1), requires_grad=True)
    indices = torch.tensor([0])

    loss = symmetric_correspondence_loss(similarity, indices, indices, temperature=1)
    gradient, = torch.autograd.grad(loss, similarity)

    assert loss.item() == 0
    torch.testing.assert_close(gradient, torch.zeros_like(similarity))


def test_rescaled_mean_gradients_match_finite_differences():
    similarity = torch.tensor([[0.1, 1.2, -0.4], [0.7, -0.2, 0.5]],
                              dtype=torch.float64, requires_grad=True)
    source, target = torch.tensor([0, 1]), torch.tensor([2, 0])

    assert torch.autograd.gradcheck(
        lambda values: symmetric_correspondence_loss(values, source, target, temperature=0.7),
        (similarity,),
    )


def test_sparse_loss_and_descriptor_gradients_match_dense_rectangular_grid_with_duplicates():
    torch.manual_seed(20261107)
    source_values = normalize_descriptors(torch.randn((4, 5), dtype=torch.float64))
    target_values = normalize_descriptors(torch.randn((6, 5), dtype=torch.float64))
    source_indices = torch.tensor([0, 0, 3, 1])
    target_indices = torch.tensor([5, 2, 2, 1])

    dense_source = source_values.detach().clone().requires_grad_()
    dense_target = target_values.detach().clone().requires_grad_()
    dense = symmetric_correspondence_loss(
        dense_source @ dense_target.T,
        source_indices,
        target_indices,
        temperature=0.23,
    )
    dense_gradients = torch.autograd.grad(dense, (dense_source, dense_target))

    sparse_source = source_values.detach().clone().requires_grad_()
    sparse_target = target_values.detach().clone().requires_grad_()
    sparse = sparse_correspondence_loss(
        sparse_source,
        sparse_target,
        source_indices,
        target_indices,
        temperature=0.23,
    )
    sparse_gradients = torch.autograd.grad(sparse, (sparse_source, sparse_target))

    torch.testing.assert_close(sparse, dense, rtol=1e-12, atol=1e-12)
    for sparse_gradient, dense_gradient in zip(sparse_gradients, dense_gradients):
        torch.testing.assert_close(sparse_gradient, dense_gradient, rtol=1e-12, atol=1e-12)


def test_sparse_loss_rejects_malformed_descriptors_and_indices():
    source = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    source_indices = torch.tensor([0])
    target_indices = torch.tensor([0])
    loss = lambda left, right, rows=source_indices, columns=target_indices: sparse_correspondence_loss(
        left, right, rows, columns, temperature=1
    )

    with pytest.raises(ValueError, match="nonempty two-dimensional"):
        loss(torch.empty((0, 2)), target)
    with pytest.raises(ValueError, match="dimensions must match"):
        loss(source, torch.ones((2, 3)))
    with pytest.raises(ValueError, match="same dtype"):
        loss(source, target.double())
    with pytest.raises(TypeError, match="floating-point"):
        loss(source.to(torch.int64), target)
    with pytest.raises(ValueError, match="finite values"):
        loss(torch.tensor([[float("inf"), 0.0]]), target)
    with pytest.raises(TypeError, match="int64"):
        loss(source, target, source_indices.to(torch.int32), target_indices)
    with pytest.raises(ValueError, match="equal lengths"):
        loss(source, target, torch.tensor([0, 1]), target_indices)
    with pytest.raises(ValueError, match="outside"):
        loss(source, target, source_indices, torch.tensor([2]))
    with pytest.raises(ValueError, match="temperature"):
        sparse_correspondence_loss(source, target, source_indices, target_indices, temperature=0)


def test_sparse_loss_checks_device_compatibility_and_keeps_competing_candidates():
    source = normalize_descriptors(torch.tensor([[1.0, 0.0]], dtype=torch.float64))
    target = normalize_descriptors(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64))
    indices = torch.tensor([0])
    loss = sparse_correspondence_loss(source, target, indices, indices, temperature=1)

    assert loss.item() > 0
    with pytest.raises(ValueError, match="same device"):
        sparse_correspondence_loss(source, target, indices.to("meta"), indices, temperature=1)
