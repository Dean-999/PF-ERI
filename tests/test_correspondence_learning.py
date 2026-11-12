import copy

import pytest
import torch
from torch import nn

from pferi.correspondence_learning import (
    build_adapter,
    build_patch_backbone_candidate,
    normalize_descriptors,
)
from pferi.correspondence_objectives import (
    sparse_correspondence_loss,
    symmetric_correspondence_loss,
)


def _tiny_dinov2():
    transformers = pytest.importorskip("transformers")
    config = transformers.Dinov2Config(
        image_size=16,
        patch_size=8,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=32,
        hidden_dropout_prob=0,
        attention_probs_dropout_prob=0,
        drop_path_rate=0,
    )
    return transformers.Dinov2Model(config)


@pytest.mark.parametrize("arm", ["linear", "bottleneck"])
def test_adapters_start_as_identity_for_positive_and_negative_features(arm):
    adapter = build_adapter(arm, feature_dim=4, bottleneck_dim=2).double()
    features = torch.tensor(
        [[-2.0, 0.0, 1.0, -0.5], [0.25, -3.0, 0.0, 2.0]], dtype=torch.float64
    )

    assert isinstance(adapter, nn.Module)
    torch.testing.assert_close(adapter(features), features, rtol=0, atol=0)


def test_production_adapter_parameter_counts_match_the_frozen_design():
    linear = build_adapter("linear")
    bottleneck = build_adapter("bottleneck")

    assert sum(parameter.numel() for parameter in linear.parameters()) == 147_840
    assert sum(parameter.numel() for parameter in bottleneck.parameters()) == 74_208


@pytest.mark.parametrize("arm", ["linear", "bottleneck"])
def test_both_adapter_layers_update_within_two_synthetic_steps(arm):
    torch.manual_seed(20261107)
    adapter = build_adapter(arm, feature_dim=4, bottleneck_dim=2).double()
    source = torch.randn((4, 4), dtype=torch.float64)
    target = torch.randn((4, 4), dtype=torch.float64)
    source_indices = torch.arange(4)
    target_indices = torch.tensor([1, 2, 3, 0])
    before = {name: value.detach().clone() for name, value in adapter.named_parameters()}
    optimizer = torch.optim.Adam(adapter.parameters(), lr=0.05)

    for _ in range(2):
        optimizer.zero_grad()
        loss = sparse_correspondence_loss(
            normalize_descriptors(adapter(source)),
            normalize_descriptors(adapter(target)),
            source_indices,
            target_indices,
            temperature=0.7,
        )
        loss.backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in adapter.parameters())
        optimizer.step()

    if arm == "linear":
        assert not torch.equal(adapter.projection.weight, before["projection.weight"])
    else:
        assert not torch.equal(adapter.down.weight, before["down.weight"])
        assert not torch.equal(adapter.up.weight, before["up.weight"])


@pytest.mark.parametrize("arm", ["linear", "bottleneck"])
def test_state_dict_reload_preserves_adapter_predictions(arm):
    adapter = build_adapter(arm, feature_dim=4, bottleneck_dim=2).double()
    features = torch.randn((3, 2, 4), dtype=torch.float64)
    expected = adapter(features)
    state = copy.deepcopy(adapter.state_dict())
    restored = build_adapter(arm, feature_dim=4, bottleneck_dim=2).double()
    restored.load_state_dict(state)

    torch.testing.assert_close(restored(features), expected, rtol=0, atol=0)


def test_normalize_descriptors_preserves_shape_dtype_and_rejects_invalid_rows():
    descriptors = torch.tensor([[3.0, 4.0], [-5.0, 12.0]], dtype=torch.float64)
    normalized = normalize_descriptors(descriptors)

    assert normalized.shape == descriptors.shape
    assert normalized.dtype == descriptors.dtype
    torch.testing.assert_close(torch.linalg.vector_norm(normalized, dim=-1), torch.ones(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="nonzero norms"):
        normalize_descriptors(torch.tensor([[0.0, 0.0]]))
    with pytest.raises(ValueError, match="finite values"):
        normalize_descriptors(torch.tensor([[float("nan"), 1.0]]))
    with pytest.raises(ValueError, match="nonempty two-dimensional"):
        normalize_descriptors(torch.empty((0, 2)))
    with pytest.raises(TypeError, match="floating-point"):
        normalize_descriptors(torch.ones((1, 2), dtype=torch.int64))


@pytest.mark.parametrize("kwargs", [
    {"arm": "unknown"},
    {"arm": "linear", "feature_dim": 0},
    {"arm": "bottleneck", "feature_dim": 2, "bottleneck_dim": -1},
])
def test_build_adapter_rejects_unknown_arm_or_invalid_dimensions(kwargs):
    with pytest.raises(ValueError):
        build_adapter(**kwargs)


def test_patch_backbone_composes_the_native_embedding_prefix_and_full_tail():
    torch.manual_seed(20261108)
    backbone = _tiny_dinov2()
    reference = copy.deepcopy(backbone).eval()
    candidate = build_patch_backbone_candidate(backbone)
    candidate.eval()
    pixel_values = torch.randn((2, 3, 24, 32), requires_grad=True)

    prefix = candidate.frozen_prefix(pixel_values)
    with torch.no_grad():
        expected_prefix = reference.embeddings(pixel_values)
        for layer in reference.encoder.layer[:-2]:
            expected_prefix = layer(expected_prefix)
        complete = reference(pixel_values).last_hidden_state

    assert prefix.shape == (2, 13, candidate.hidden_size)
    assert not prefix.requires_grad
    assert prefix.grad_fn is None
    assert pixel_values.grad is None
    torch.testing.assert_close(prefix, expected_prefix, rtol=0, atol=0)
    torch.testing.assert_close(candidate(pixel_values), complete[:, 1:, :], rtol=0, atol=0)


def test_patch_backbone_freezes_prefix_and_keeps_exactly_two_blocks_and_norm_trainable():
    candidate = build_patch_backbone_candidate(_tiny_dinov2())
    backbone = candidate.backbone
    layers = backbone.encoder.layer
    expected_trainable = {
        id(parameter)
        for module in (*layers[-2:], backbone.layernorm)
        for parameter in module.parameters()
    }

    actual_trainable = {
        id(parameter) for parameter in candidate.parameters() if parameter.requires_grad
    }
    assert actual_trainable == expected_trainable
    assert all(
        not parameter.requires_grad
        for module in (backbone.embeddings, *layers[:-2])
        for parameter in module.parameters()
    )

    candidate.train()
    assert not backbone.embeddings.training
    assert all(not layer.training for layer in layers[:-2])
    assert all(layer.training for layer in layers[-2:])
    assert backbone.layernorm.training

    candidate.eval()
    assert not backbone.embeddings.training
    assert all(not layer.training for layer in layers)
    assert not backbone.layernorm.training


def test_patch_backbone_tail_gradients_and_optimizer_step_touch_only_trainable_layers():
    torch.manual_seed(20261108)
    candidate = build_patch_backbone_candidate(_tiny_dinov2()).train()
    backbone = candidate.backbone
    layers = backbone.encoder.layer
    pixels = torch.randn((2, 3, 24, 24))
    left = normalize_descriptors(candidate(pixels[:1])[0])
    right = normalize_descriptors(candidate(pixels[1:])[0])
    indices = torch.arange(left.shape[0])
    loss = symmetric_correspondence_loss(left @ right.T, indices, indices, temperature=0.2)
    before = {name: parameter.detach().clone() for name, parameter in candidate.named_parameters()}
    prefix_before = candidate.frozen_prefix(pixels[:1])

    loss.backward()
    for module in (*layers[-2:], backbone.layernorm):
        gradients = [parameter.grad for parameter in module.parameters()]
        assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
        assert sum(gradient.abs().sum().item() for gradient in gradients) > 0
    assert all(
        parameter.grad is None
        for module in (backbone.embeddings, *layers[:-2])
        for parameter in module.parameters()
    )

    optimizer = torch.optim.Adam(
        (parameter for parameter in candidate.parameters() if parameter.requires_grad),
        lr=1e-3,
    )
    optimizer.step()
    for module in (*layers[-2:], backbone.layernorm):
        assert any(
            not torch.equal(parameter, before[name])
            for name, parameter in candidate.named_parameters()
            if any(parameter is selected for selected in module.parameters())
        )
    assert all(
        torch.equal(parameter, before[name])
        for name, parameter in candidate.named_parameters()
        if not parameter.requires_grad
    )
    torch.testing.assert_close(candidate.frozen_prefix(pixels[:1]), prefix_before, rtol=0, atol=0)


def test_patch_backbone_late_blocks_use_surrounding_patch_context():
    torch.manual_seed(20261108)
    candidate = build_patch_backbone_candidate(_tiny_dinov2()).eval()
    prefix = candidate.frozen_prefix(torch.randn((1, 3, 24, 24)))
    changed_prefix = prefix.clone()
    changed_prefix[:, 2, :] += torch.linspace(-3, 3, candidate.hidden_size)

    before = candidate.forward_tail(prefix)
    after = candidate.forward_tail(changed_prefix)

    assert not torch.allclose(before[:, 0, :], after[:, 0, :], rtol=0, atol=1e-7)


def test_patch_backbone_state_dict_and_safetensors_reload_preserve_predictions():
    torch.manual_seed(20261108)
    candidate = build_patch_backbone_candidate(_tiny_dinov2()).eval()
    pixels = torch.randn((2, 3, 24, 24))
    expected = candidate(pixels)
    state = copy.deepcopy(candidate.state_dict())

    restored = build_patch_backbone_candidate(_tiny_dinov2()).eval()
    restored.load_state_dict(state)
    torch.testing.assert_close(restored(pixels), expected, rtol=0, atol=0)

    safetensors = pytest.importorskip("safetensors.torch")
    payload = safetensors.save({
        name: value.detach().cpu().contiguous()
        for name, value in candidate.state_dict().items()
    })
    safetensors_restored = build_patch_backbone_candidate(_tiny_dinov2()).eval()
    safetensors_restored.load_state_dict(safetensors.load(payload))
    torch.testing.assert_close(safetensors_restored(pixels), expected, rtol=0, atol=0)


def test_patch_backbone_rejects_unregistered_layer_lists():
    backbone = _tiny_dinov2()
    layers = list(backbone.encoder.layer)
    del backbone.encoder.layer
    backbone.encoder.layer = layers

    with pytest.raises(ValueError, match="register"):
        build_patch_backbone_candidate(backbone)


def test_patch_backbone_rejects_register_token_backbones():
    configured = _tiny_dinov2()
    configured.config.num_register_tokens = 1
    with pytest.raises(ValueError, match="register tokens"):
        build_patch_backbone_candidate(configured)

    embedded = _tiny_dinov2()
    embedded.embeddings.register_tokens = nn.Parameter(torch.zeros((1, 1, 16)))
    with pytest.raises(ValueError, match="register tokens"):
        build_patch_backbone_candidate(embedded)


def test_patch_backbone_rejects_invalid_injected_interfaces_and_tensor_boundaries():
    with pytest.raises(ValueError, match="hidden_size"):
        build_patch_backbone_candidate(nn.Linear(4, 4))

    candidate = build_patch_backbone_candidate(_tiny_dinov2())
    with pytest.raises(TypeError, match="floating-point"):
        candidate(torch.ones((1, 3, 24, 24), dtype=torch.int64))
    with pytest.raises(ValueError, match="BxCxHxW"):
        candidate(torch.ones((3, 24, 24)))
    with pytest.raises(ValueError, match="channel count"):
        candidate(torch.ones((1, 1, 24, 24)))
    with pytest.raises(ValueError, match="finite values"):
        candidate(torch.full((1, 3, 24, 24), float("nan")))
    with pytest.raises(ValueError, match="including CLS"):
        candidate.forward_tail(torch.ones((1, 1, candidate.hidden_size)))
    with pytest.raises(ValueError, match="hidden size"):
        candidate.forward_tail(torch.ones((1, 2, candidate.hidden_size + 1)))
    with pytest.raises(ValueError, match="finite values"):
        candidate.forward_tail(torch.full((1, 2, candidate.hidden_size), float("inf")))
