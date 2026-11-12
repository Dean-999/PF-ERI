import pytest
import torch

from pferi.auxiliary_objectives import make_warp_triplet, rank_iqa_loss, warp_consistency_terms


def _ramp(height=3, width=5):
    y = torch.arange(height, dtype=torch.float32).view(1, 1, height, 1)
    x = torch.arange(width, dtype=torch.float32).view(1, 1, 1, width)
    return 10 * y + x


def _masked_l1(prediction, target, mask):
    return ((prediction - target).abs() * mask.unsqueeze(1)).sum() / mask.sum()


def test_make_warp_triplet_uses_pixel_xy_translation_and_border_padding():
    image = _ramp()
    known_flow = torch.zeros((1, 2, 3, 5), dtype=torch.float32)
    known_flow[:, 0] = 1
    known_flow.requires_grad_()

    source, target, target_prime, returned_flow, in_view = make_warp_triplet(image, image, known_flow)

    assert source is image
    assert target is image
    assert target_prime[0, 0, 1, 2].item() == 13
    assert target_prime[0, 0, 1, 4].item() == 14
    assert returned_flow.requires_grad is False
    assert torch.equal(returned_flow[:, 0], torch.ones((1, 3, 5)))
    assert torch.equal(in_view[0], torch.tensor([[True, True, True, True, False]] * 3))


def test_make_warp_triplet_bilinearly_samples_fractional_xy_flow():
    image = _ramp()
    flow = torch.empty((1, 2, 3, 5), dtype=torch.float32)
    flow[:, 0] = 0.5
    flow[:, 1] = 0.25

    *_, target_prime, _, in_view = make_warp_triplet(image, image, flow)

    assert target_prime[0, 0, 1, 2].item() == pytest.approx(15.0)
    assert in_view[0, 1, 3].item() is True
    assert in_view[0, 1, 4].item() is False
    assert in_view[0, 2, 0].item() is False


def test_make_warp_triplet_rejects_nonfinite_and_mismatched_boundaries():
    image = _ramp()
    flow = torch.zeros((1, 2, 3, 5))
    invalid_flow = flow.clone()
    invalid_flow[0, 0, 0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        make_warp_triplet(image, image, invalid_flow)
    with pytest.raises(ValueError, match="batch and spatial"):
        make_warp_triplet(image, image, flow[:, :, :, :-1])
    with pytest.raises(ValueError, match="height and width"):
        make_warp_triplet(image[:, :, :1], image[:, :, :1], flow[:, :, :1])
    with pytest.raises(ValueError, match="match source_image shape"):
        make_warp_triplet(image, image[:, :, :, :-1], flow)


def test_warp_consistency_composes_spatially_varying_flow_and_separates_masks():
    height, width = 3, 5
    y = torch.arange(height, dtype=torch.float32).view(1, 1, height, 1)
    x = torch.arange(width, dtype=torch.float32).view(1, 1, 1, width)
    direct = torch.zeros((1, 2, height, width))
    f = torch.empty_like(direct)
    f[:, 0] = 0.5
    f[:, 1] = 0.25
    g = torch.cat((10 * y + x, 100 * y + 2 * x), dim=1)
    known = torch.zeros_like(direct)
    valid = torch.ones((1, height, width), dtype=torch.bool)

    terms = warp_consistency_terms(direct, f, g, known, valid, objective=_masked_l1)

    rows = torch.arange(2, dtype=torch.float32).view(1, 2, 1)
    cols = torch.arange(4, dtype=torch.float32).view(1, 1, 4)
    expected_x = 10 * rows + cols + 3.5
    expected_y = 100 * rows + 2 * cols + 26.25
    assert torch.equal(terms["composed_flow"][:, 0, :2, :4], expected_x)
    assert torch.equal(terms["composed_flow"][:, 1, :2, :4], expected_y)
    assert torch.equal(terms["direct_mask"], valid)
    assert torch.equal(terms["bipath_mask"][0], torch.tensor([
        [True, True, True, True, False],
        [True, True, True, True, False],
        [False, False, False, False, False],
    ]))
    assert terms["direct_loss"].item() == 0
    assert terms["w_bipath_loss"].item() > 0


def test_warp_consistency_detaches_sampling_grid_but_keeps_flow_gradients():
    known = torch.zeros((1, 2, 2, 3))
    direct = torch.zeros_like(known)
    f = torch.zeros_like(known, requires_grad=True)
    g = torch.arange(12, dtype=torch.float32).view(1, 2, 2, 3).requires_grad_()
    valid = torch.ones((1, 2, 3), dtype=torch.bool)

    terms = warp_consistency_terms(
        direct, f, g, known, valid,
        objective=lambda prediction, target, mask: prediction[mask.unsqueeze(1).expand_as(prediction)].sum(),
    )
    terms["w_bipath_loss"].backward()

    assert torch.equal(f.grad, torch.ones_like(f))
    assert torch.equal(g.grad, torch.ones_like(g))


def test_warp_consistency_rejects_empty_or_contradictory_supervision():
    flow = torch.zeros((1, 2, 2, 3))
    valid = torch.ones((1, 2, 3), dtype=torch.bool)

    with pytest.raises(ValueError, match="no known-flow supervision"):
        warp_consistency_terms(flow, flow, flow, flow, torch.zeros_like(valid), objective=_masked_l1)

    out_of_view = flow.clone()
    out_of_view[:, 0] = 10
    with pytest.raises(ValueError, match="bipath in-view domain"):
        warp_consistency_terms(flow, out_of_view, flow, flow, valid, objective=_masked_l1)

    known_out_of_view = flow.clone()
    known_out_of_view[:, 0, :, -1] = 1
    with pytest.raises(ValueError, match="known_flow in-view domain"):
        warp_consistency_terms(flow, flow, flow, known_out_of_view, valid, objective=_masked_l1)

    with pytest.raises(ValueError, match="shape, dtype, and device"):
        warp_consistency_terms(flow, flow, flow.double(), flow, valid, objective=_masked_l1)
    with pytest.raises(ValueError, match="batch and spatial dimensions"):
        warp_consistency_terms(flow, flow, flow, flow, valid[:, :, :-1], objective=_masked_l1)


@pytest.mark.parametrize(
    "objective, error, message",
    [
        (lambda prediction, target, mask: 0.0, TypeError, "scalar Tensor"),
        (lambda prediction, target, mask: prediction.new_zeros(1), TypeError, "scalar Tensor"),
        (lambda prediction, target, mask: prediction.sum() * float("nan"), ValueError, "non-finite"),
    ],
)
def test_warp_consistency_requires_finite_scalar_objective(objective, error, message):
    flow = torch.zeros((1, 2, 2, 3))
    valid = torch.ones((1, 2, 3), dtype=torch.bool)

    with pytest.raises(error, match=message):
        warp_consistency_terms(flow, flow, flow, flow, valid, objective=objective)


def test_rank_iqa_loss_sums_within_group_hinges_and_uses_score_count_normalization():
    scores = torch.tensor([[1.0, 0.0, -2.0], [2.0, 1.5, 1.0]])

    loss = rank_iqa_loss(scores, margin=1)

    assert loss.item() == pytest.approx(1 / 6)


def test_rank_iqa_loss_updates_each_group_toward_best_to_worst_order():
    scores = torch.zeros((2, 3), requires_grad=True)
    loss = rank_iqa_loss(scores, margin=1)
    loss.backward()

    updated = scores.detach() - 0.1 * scores.grad
    assert torch.all(updated[:, 0] > updated[:, 1])
    assert torch.all(updated[:, 1] > updated[:, 2])


@pytest.mark.parametrize(
    "scores, margin, error",
    [
        (torch.zeros((3,)), 1, ValueError),
        (torch.zeros((1, 1)), 1, ValueError),
        (torch.zeros((1, 2), dtype=torch.int64), 1, TypeError),
        (torch.tensor([[0.0, float("nan")]]), 1, ValueError),
        (torch.zeros((1, 2)), -1, ValueError),
        (torch.zeros((1, 2)), float("inf"), ValueError),
        (torch.zeros((1, 2)), float("nan"), ValueError),
    ],
)
def test_rank_iqa_loss_rejects_invalid_inputs(scores, margin, error):
    with pytest.raises(error):
        rank_iqa_loss(scores, margin=margin)
