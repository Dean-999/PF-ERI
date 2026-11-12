import copy
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from pferi import correspondence_batch, risk, spatial_risk


@pytest.fixture(scope="module")
def _uniform_batch():
    costs = np.ones((64, 64), dtype=np.float64)
    return costs, correspondence_batch.fixed_query_batch_gaps(costs)


def _quality():
    return np.array([[1.0, 2.0, 0.1, 32.0, 24.0],
                     [3.0, 6.0, 0.3, 48.0, 40.0]])


def _model_inputs(seed=17, count=3, batch=2):
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randn((count, 1024, 386), generator=generator, dtype=torch.float64)
    pairs = torch.tensor([[0, 1], [0, 2]][:batch], dtype=torch.int64)
    costs = torch.rand((batch, 64, 64), generator=generator, dtype=torch.float64)
    scalars = torch.randn((batch, 46), generator=generator, dtype=torch.float64)
    global_gaps = torch.randn((batch, 2), generator=generator, dtype=torch.float64)
    regional_gaps = torch.randn((batch, 32), generator=generator, dtype=torch.float64)
    return tokens, pairs, costs, scalars, global_gaps, regional_gaps


def test_sparse_batch_features_keep_declared_order_and_full_intervals(monkeypatch, _uniform_batch):
    costs, batch = _uniform_batch
    monkeypatch.setattr(
        correspondence_batch.c, "_solve",
        lambda *args, **kwargs: pytest.fail("feature verification must not solve"),
    )
    result = spatial_risk.spatial_pair_features(costs, batch, 0.7, _quality())
    shared = result["shared_scalars"]

    assert shared.shape == (46,)
    assert result["global_gaps"].shape == (2,)
    assert result["regional_gaps"].shape == (32,)
    np.testing.assert_allclose(shared[:11], [0.7, 2, 4, 0.2, 40, 32, 2, 4, 0.2, 16, 16])
    assert shared[11] == batch["base"]["minimum_cost"]["lower"]
    assert shared[12] == pytest.approx(1.0)
    assert shared[13] == pytest.approx(math.log(64.0))
    assert shared[14:30].sum() == pytest.approx(shared[12])
    assert np.all(shared[30:] == 0.0)
    np.testing.assert_allclose(result["global_gaps"], [0.5, 0.0])
    np.testing.assert_array_equal(result["regional_gaps"], 0.0)
    assert result["audit"]["minimum_cost_interval"] == {
        key: batch["base"]["minimum_cost"][key]
        for key in ("lower_exact", "upper_exact", "lower", "upper")
    }
    assert len(result["audit"]["regional_gap_intervals"]) == 16
    assert len(result["audit"]["global_gap_intervals"]) == 2
    assert result["audit"]["global_gap_intervals"][0]["lower_exact"] == "1/2"


def test_gap_features_stop_when_normalized_certificate_width_is_too_wide(
    monkeypatch, _uniform_batch,
):
    costs, original = _uniform_batch
    batch = copy.deepcopy(original)
    batch["queries"][0]["down"]["gap"].update(
        lower_exact="0/1", upper_exact="1/1000", lower=0.0, upper=0.001,
    )
    monkeypatch.setattr(correspondence_batch, "verify_fixed_query_batch_gaps", lambda *_: True)
    with pytest.raises(ValueError, match="normalized gap interval exceeds 1e-7"):
        spatial_risk.spatial_pair_features(costs, batch, 0.5, _quality())


def test_regional_lower_bounds_are_normalized_by_rho_over_four(monkeypatch):
    costs = np.full((64, 64), 4.0, dtype=np.float64)
    batch = correspondence_batch.fixed_query_batch_gaps(costs)
    monkeypatch.setattr(
        correspondence_batch.c, "_solve",
        lambda *args, **kwargs: pytest.fail("verified feature extraction must not solve"),
    )
    result = spatial_risk.spatial_pair_features(costs, batch, 0.5, _quality())
    np.testing.assert_array_equal(result["regional_gaps"][::2], 0.0)
    np.testing.assert_array_equal(result["regional_gaps"][1::2], 1.0)
    np.testing.assert_array_equal(result["global_gaps"], [0.0, 1.0])
    assert result["audit"]["regional_gap_intervals"][0][1]["lower_exact"] == "1/4"


def test_local_margins_use_the_nearest_two_of_all_64_cells_and_keep_ties(
    monkeypatch, _uniform_batch,
):
    _, batch = _uniform_batch
    monkeypatch.setattr(correspondence_batch, "verify_fixed_query_batch_gaps", lambda *_: True)
    index = np.arange(64)
    quadrant = ((index // 8 >= 4) * 2 + (index % 8 >= 4))
    costs = np.fromfunction(lambda row, column: 100 * row + column, (64, 64))
    source_q0 = np.flatnonzero(quadrant == 0)
    target_q0 = np.flatnonzero(quadrant == 0)
    costs[source_q0, 1] = costs[source_q0, 0]
    costs[1, target_q0] = costs[0, target_q0]

    shared = spatial_risk.spatial_pair_features(costs, batch, 0.5, _quality())["shared_scalars"]
    margins = shared[30:]
    assert margins[0:2] == pytest.approx([0.0, 0.0])
    assert margins[2:4] == pytest.approx([1.0, 1.0])
    assert margins[8:10] == pytest.approx([0.0, 0.0])
    assert margins[10:12] == pytest.approx([100.0, 100.0])


def test_endpoint_reversal_permutations_are_involutions_and_reorder_asymmetric_fields():
    scalars = np.arange(92, dtype=np.float64).reshape(2, 46)
    gaps = np.arange(64, dtype=np.float64).reshape(2, 32)
    reversed_scalars = spatial_risk.reverse_spatial_scalars(scalars)
    reversed_gaps = spatial_risk.reverse_regional_gaps(gaps)
    np.testing.assert_array_equal(
        spatial_risk.reverse_spatial_scalars(reversed_scalars), scalars,
    )
    np.testing.assert_array_equal(spatial_risk.reverse_regional_gaps(reversed_gaps), gaps)
    np.testing.assert_array_equal(reversed_scalars[:, 14:30], scalars[:, 14:30].reshape(2, 4, 4).transpose(0, 2, 1).reshape(2, 16))
    np.testing.assert_array_equal(reversed_scalars[:, 30:38], scalars[:, 38:46])
    np.testing.assert_array_equal(reversed_scalars[:, 38:46], scalars[:, 30:38])
    np.testing.assert_array_equal(reversed_gaps[:, :2], gaps[:, :2])
    np.testing.assert_array_equal(reversed_gaps[:, 2:4], gaps[:, 8:10])


def test_raw_token_fit_moments_use_incidence_weights_and_ignore_tune_changes():
    tokens = np.zeros((5, 1024, 384), dtype=np.float32)
    tokens[1, :, 0] = 2.0
    tokens[2, :, 0] = 8.0
    tokens[3:, :, 0] = 100.0
    endpoints = np.array([[0, 1], [0, 2], [3, 4]], dtype=np.int64)
    weights = np.array([1.0, 3.0, 7.0])
    roles = ["FIT", "FIT", "TUNE"]

    state = spatial_risk.fit_raw_token_standardizer(tokens, endpoints, weights, roles)
    assert state["mean"][0] == pytest.approx(3.25)
    assert state["mean"].shape == (384,)

    changed = tokens.copy()
    changed[3:] = -1e20
    changed_weights = weights.copy()
    changed_weights[2] = 1e100
    changed_state = spatial_risk.fit_raw_token_standardizer(
        changed, endpoints, changed_weights, roles,
    )
    np.testing.assert_array_equal(changed_state["mean"], state["mean"])
    np.testing.assert_array_equal(changed_state["scale"], state["scale"])

    prepared = spatial_risk.prepare_spatial_token_inputs(tokens[:1], state)
    standardized = risk.transform_features(tokens[0].astype(np.float64), state)
    expected = np.concatenate((standardized, spatial_risk._token_coordinates()), axis=1)
    assert prepared.dtype == torch.float64 and prepared.device.type == "cpu"
    torch.testing.assert_close(prepared[0], torch.from_numpy(expected), rtol=0, atol=0)
    np.testing.assert_array_equal(prepared[0, :, 384:].numpy(), spatial_risk._token_coordinates())
    np.testing.assert_allclose(spatial_risk._token_coordinates()[[0, 31, 992, 1023]],
                               [[-0.96875, -0.96875], [0.96875, -0.96875],
                                [-0.96875, 0.96875], [0.96875, 0.96875]])


def test_pair_standardizers_use_half_weight_per_orientation_and_ignore_tune():
    generator = np.random.default_rng(13)
    costs = generator.random((3, 64, 64))
    shared = generator.normal(size=(3, 46))
    global_gaps = generator.random((3, 2))
    regional_gaps = generator.random((3, 32))
    weights = np.array([1.0, 3.0, 9.0])
    roles = ["FIT", "FIT", "TUNE"]
    states = spatial_risk.fit_pair_standardizers(
        costs, shared, global_gaps, regional_gaps, weights, roles,
    )

    values = [costs[0, 0, 1], costs[1, 0, 1], costs[0, 1, 0], costs[1, 1, 0]]
    expected_mean = np.average(values, weights=[0.5, 1.5, 0.5, 1.5])
    assert states["cost"]["mean"][1] == pytest.approx(expected_mean)
    assert states["global_gaps"]["mean"][0] == pytest.approx(
        np.average(global_gaps[:2, 0], weights=weights[:2]),
    )

    costs[2] = 1e100
    shared[2] = -1e100
    global_gaps[2] = 1e100
    regional_gaps[2] = -1e100
    weights[2] = 1e100
    changed = spatial_risk.fit_pair_standardizers(
        costs, shared, global_gaps, regional_gaps, weights, roles,
    )
    for name in states:
        np.testing.assert_array_equal(changed[name]["mean"], states[name]["mean"])
        np.testing.assert_array_equal(changed[name]["scale"], states[name]["scale"])

    standardized_cost = risk.transform_features(costs[:1].reshape(1, 4096), states["cost"])
    reversed_cost = risk.transform_features(
        costs[:1].transpose(0, 2, 1).reshape(1, 4096), states["cost"],
    )
    np.testing.assert_array_equal(
        reversed_cost.reshape(64, 64), standardized_cost.reshape(64, 64).T,
    )
    standardized_shared = risk.transform_features(shared[:1], states["shared"])
    reversed_shared = risk.transform_features(
        spatial_risk.reverse_spatial_scalars(shared[:1]), states["shared"],
    )
    np.testing.assert_array_equal(
        reversed_shared, spatial_risk.reverse_spatial_scalars(standardized_shared),
    )
    standardized_gaps = risk.transform_features(regional_gaps[:1], states["regional_gaps"])
    reversed_gaps = risk.transform_features(
        spatial_risk.reverse_regional_gaps(regional_gaps[:1]), states["regional_gaps"],
    )
    np.testing.assert_array_equal(
        reversed_gaps, spatial_risk.reverse_regional_gaps(standardized_gaps),
    )
    model = spatial_risk.SpatialRiskModel("crossing16")
    tokens = torch.randn((2, 1024, 386), dtype=torch.float64)
    pair = torch.tensor([[0, 1]], dtype=torch.int64)
    forward = model.logits(
        tokens, pair, torch.from_numpy(standardized_cost.reshape(1, 64, 64)),
        torch.from_numpy(standardized_shared),
        regional_gaps=torch.from_numpy(standardized_gaps),
    )
    reverse = model.logits(
        tokens, pair.flip(1), torch.from_numpy(reversed_cost.reshape(1, 64, 64)),
        torch.from_numpy(reversed_shared), regional_gaps=torch.from_numpy(reversed_gaps),
    )
    assert torch.equal(forward, reverse)


def test_four_arms_have_declared_counts_and_common_width16_initial_logits():
    torch.manual_seed(29)
    arms = spatial_risk.make_spatial_risk_arms()
    expected = {
        "direct16": 73538,
        "wider_direct32": 149122,
        "global_mass16": 73570,
        "crossing16": 74050,
    }
    assert {name: sum(parameter.numel() for parameter in model.parameters())
            for name, model in arms.items()} == expected
    assert {name: model.input_dimension for name, model in arms.items()} == {
        "direct16": 4206, "wider_direct32": 4270,
        "global_mass16": 4208, "crossing16": 4238,
    }
    direct = arms["direct16"]
    for name in ("global_mass16", "crossing16"):
        model = arms[name]
        torch.testing.assert_close(model.encoder.weight, direct.encoder.weight, rtol=0, atol=0)
        torch.testing.assert_close(model.encoder.bias, direct.encoder.bias, rtol=0, atol=0)
        torch.testing.assert_close(model.head[0].weight[:, :4206], direct.head[0].weight, rtol=0, atol=0)
        torch.testing.assert_close(model.head[0].weight[:, 4206:], torch.zeros_like(model.head[0].weight[:, 4206:]), rtol=0, atol=0)
        torch.testing.assert_close(model.head[0].bias, direct.head[0].bias, rtol=0, atol=0)
        torch.testing.assert_close(model.head[2].weight, direct.head[2].weight, rtol=0, atol=0)
        torch.testing.assert_close(model.head[2].bias, direct.head[2].bias, rtol=0, atol=0)

    tokens, pairs, costs, scalars, global_gaps, regional_gaps = _model_inputs()
    expected_logits = direct.logits(tokens, pairs, costs, scalars)
    torch.testing.assert_close(
        arms["global_mass16"].logits(tokens, pairs, costs, scalars, global_gaps=global_gaps),
        expected_logits, rtol=0, atol=0,
    )
    torch.testing.assert_close(
        arms["crossing16"].logits(tokens, pairs, costs, scalars, regional_gaps=regional_gaps),
        expected_logits, rtol=0, atol=0,
    )

    restored = spatial_risk.SpatialRiskModel("crossing16")
    restored.load_state_dict(copy.deepcopy(arms["crossing16"].state_dict()))
    torch.testing.assert_close(
        restored.logits(tokens, pairs, costs, scalars, regional_gaps=regional_gaps),
        expected_logits, rtol=0, atol=0,
    )


@pytest.mark.parametrize("arm", ["direct16", "wider_direct32", "global_mass16", "crossing16"])
def test_model_predictions_are_endpoint_swap_invariant_with_asymmetric_inputs(arm):
    torch.manual_seed(31)
    model = spatial_risk.SpatialRiskModel(arm)
    tokens, pairs, costs, scalars, global_gaps, regional_gaps = _model_inputs(batch=1)
    kwargs = {}
    reverse_kwargs = {}
    if arm == "global_mass16":
        kwargs["global_gaps"] = global_gaps[:1]
        reverse_kwargs["global_gaps"] = global_gaps[:1]
    elif arm == "crossing16":
        kwargs["regional_gaps"] = regional_gaps[:1]
        reverse_kwargs["regional_gaps"] = spatial_risk.reverse_regional_gaps(regional_gaps[:1])
    forward = model.logits(tokens, pairs, costs[:1], scalars[:1], **kwargs)
    reverse = model.logits(
        tokens, pairs.flip(1), costs[:1].transpose(1, 2),
        spatial_risk.reverse_spatial_scalars(scalars[:1]), **reverse_kwargs,
    )
    assert torch.equal(forward, reverse)


def test_unique_image_encoding_accumulates_endpoint_gradients_like_repeated_encoding():
    torch.manual_seed(41)
    tokens, pairs, costs, scalars, _, regional_gaps = _model_inputs(seed=42, count=3, batch=2)
    pairs = torch.tensor([[0, 1], [0, 2], [1, 0]], dtype=torch.int64)
    costs = torch.cat((costs, costs[:1]), dim=0)
    scalars = torch.cat((scalars, scalars[:1]), dim=0)
    regional_gaps = torch.cat((regional_gaps, regional_gaps[:1]), dim=0)
    unique_tokens = tokens.detach().clone().requires_grad_(True)
    shared_model = spatial_risk.SpatialRiskModel("crossing16")
    encoder_batches = []
    hook = shared_model.encoder.register_forward_pre_hook(
        lambda _module, arguments: encoder_batches.append(len(arguments[0])),
    )
    shared_logits = shared_model.logits(
        unique_tokens, pairs, costs, scalars, regional_gaps=regional_gaps,
    )
    hook.remove()
    shared_logits.square().sum().backward()

    repeated_tokens = tokens.detach()[pairs.reshape(-1)].clone().requires_grad_(True)
    repeated_pairs = torch.arange(len(repeated_tokens), dtype=torch.int64).reshape(-1, 2)
    repeated_model = spatial_risk.SpatialRiskModel("crossing16")
    repeated_model.load_state_dict(shared_model.state_dict())
    repeated_logits = repeated_model.logits(
        repeated_tokens, repeated_pairs, costs, scalars, regional_gaps=regional_gaps,
    )
    repeated_logits.square().sum().backward()

    assert encoder_batches == [3]
    torch.testing.assert_close(shared_logits, repeated_logits, rtol=0, atol=0)
    accumulated = torch.zeros_like(unique_tokens).index_add(
        0, pairs.reshape(-1), repeated_tokens.grad.reshape(6, 1024, 386),
    )
    torch.testing.assert_close(unique_tokens.grad, accumulated, rtol=1e-12, atol=1e-12)
    for shared, repeated in zip(shared_model.parameters(), repeated_model.parameters()):
        torch.testing.assert_close(shared.grad, repeated.grad, rtol=1e-12, atol=1e-12)


def test_proposal_routing_reuses_weighted_risk_loss_and_weight_only_l2():
    model = spatial_risk.SpatialRiskModel("direct16")
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
        model.head[2].bias.copy_(torch.tensor([2.0, -3.0], dtype=torch.float64))
    tokens, pairs, costs, scalars, _, _ = _model_inputs(batch=2)
    proposals = torch.tensor([0, 1], dtype=torch.int64)
    targets = torch.tensor([1.0, 0.0], dtype=torch.float64)
    weights = torch.tensor([1.0, 3.0], dtype=torch.float64)

    logits = model(tokens, pairs, costs, scalars, proposals)
    torch.testing.assert_close(logits, torch.tensor([2.0, -3.0], dtype=torch.float64))
    loss = risk.risk_loss(logits, targets, weights)
    expected = (torch.nn.functional.softplus(torch.tensor(-2.0, dtype=torch.float64))
                + 3 * torch.nn.functional.softplus(torch.tensor(-3.0, dtype=torch.float64))) / 4
    torch.testing.assert_close(loss, expected)

    penalty = spatial_risk.spatial_risk_l2_penalty(model, 0.2)
    torch.testing.assert_close(penalty, torch.tensor(0.0, dtype=torch.float64))
    with pytest.raises(TypeError, match="SpatialRiskModel"):
        spatial_risk.spatial_risk_l2_penalty(risk.ProposalRiskHead(1), 0.2)

