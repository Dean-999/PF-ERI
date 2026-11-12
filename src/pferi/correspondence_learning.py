"""Models and adapters used by correspondence learning."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _positive_dimension(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class _LinearAdapter(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.projection = nn.Linear(feature_dim, feature_dim)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, features: Tensor) -> Tensor:
        return features + self.projection(features)


class _BottleneckAdapter(nn.Module):
    def __init__(self, feature_dim: int, bottleneck_dim: int):
        super().__init__()
        self.down = nn.Linear(feature_dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, feature_dim)
        nn.init.kaiming_uniform_(self.down.weight, nonlinearity="relu")
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features: Tensor) -> Tensor:
        return features + self.up(torch.relu(self.down(features)))


def build_adapter(
    arm: str, feature_dim: int = 384, bottleneck_dim: int = 96
) -> nn.Module:
    """Build the identity-initialized shared linear or bottleneck token adapter."""
    feature_dim = _positive_dimension(feature_dim, "feature_dim")
    bottleneck_dim = _positive_dimension(bottleneck_dim, "bottleneck_dim")
    if arm == "linear":
        return _LinearAdapter(feature_dim)
    if arm == "bottleneck":
        return _BottleneckAdapter(feature_dim, bottleneck_dim)
    raise ValueError("arm must be 'linear' or 'bottleneck'")


class _PatchBackboneCandidate(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        if not isinstance(backbone, nn.Module):
            raise TypeError("backbone must be a torch module")
        config = getattr(backbone, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        self.hidden_size = _positive_dimension(
            hidden_size, "backbone.config.hidden_size"
        )
        embeddings = getattr(backbone, "embeddings", None)
        encoder = getattr(backbone, "encoder", None)
        layers = getattr(encoder, "layer", None)
        layernorm = getattr(backbone, "layernorm", None)
        if not isinstance(embeddings, nn.Module) or not isinstance(encoder, nn.Module):
            raise TypeError("backbone must expose embeddings and encoder modules")
        if not isinstance(layers, (nn.ModuleList, nn.Sequential)) or len(layers) < 2:
            raise ValueError("backbone.encoder.layer must register at least two transformer blocks")
        if any(not isinstance(layer, nn.Module) for layer in layers):
            raise TypeError("backbone.encoder.layer must contain only torch modules")
        if not isinstance(layernorm, nn.Module):
            raise TypeError("backbone must expose a final layernorm module")
        if (getattr(config, "num_register_tokens", 0) != 0
                or getattr(embeddings, "register_tokens", None) is not None):
            raise ValueError("backbone must not use register tokens")

        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for module in (*layers[-2:], layernorm):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        self.train()

    def _keep_frozen_prefix_eval(self) -> None:
        self.backbone.embeddings.eval()
        for layer in self.backbone.encoder.layer[:-2]:
            layer.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._keep_frozen_prefix_eval()
        return self

    def _validate_pixel_values(self, pixel_values: Tensor) -> None:
        if not isinstance(pixel_values, Tensor) or not pixel_values.is_floating_point():
            raise TypeError("pixel_values must be a floating-point tensor")
        if pixel_values.ndim != 4 or not all(pixel_values.shape):
            raise ValueError("pixel_values must be a nonempty BxCxHxW tensor")
        expected_channels = getattr(self.backbone.config, "num_channels", None)
        if expected_channels is not None and pixel_values.shape[1] != expected_channels:
            raise ValueError("pixel_values channel count does not match the backbone config")
        if not torch.isfinite(pixel_values).all().item():
            raise ValueError("pixel_values must contain only finite values")

    def _validate_prefix_tokens(self, prefix_tokens: Tensor) -> None:
        if not isinstance(prefix_tokens, Tensor) or not prefix_tokens.is_floating_point():
            raise TypeError("prefix_tokens must be a floating-point tensor")
        if (prefix_tokens.ndim != 3 or not all(prefix_tokens.shape)
                or prefix_tokens.shape[1] < 2):
            raise ValueError(
                "prefix_tokens must be a nonempty Bx(1+N)xD tensor including CLS and patches"
            )
        if prefix_tokens.shape[2] != self.hidden_size:
            raise ValueError("prefix_tokens hidden size does not match the backbone config")
        if not torch.isfinite(prefix_tokens).all().item():
            raise ValueError("prefix_tokens must contain only finite values")

    def frozen_prefix(self, pixel_values: Tensor) -> Tensor:
        """Run embeddings and frozen earlier blocks, returning detached tokens including CLS."""
        self._validate_pixel_values(pixel_values)
        self._keep_frozen_prefix_eval()
        with torch.no_grad():
            tokens = self.backbone.embeddings(pixel_values)
            if not isinstance(tokens, Tensor):
                raise ValueError("backbone embeddings must return BxSxD hidden tokens")
            self._validate_prefix_tokens(tokens)
            if tokens.shape[0] != pixel_values.shape[0]:
                raise ValueError("backbone embeddings must preserve the input batch size")
            prefix_shape = tokens.shape
            for layer in self.backbone.encoder.layer[:-2]:
                tokens = layer(tokens)
                if not isinstance(tokens, Tensor) or tokens.shape != prefix_shape:
                    raise ValueError(
                        "backbone transformer blocks must preserve the BxSxD token shape"
                    )
            self._validate_prefix_tokens(tokens)
        return tokens.detach()

    def forward_tail(self, prefix_tokens: Tensor) -> Tensor:
        """Run the final two blocks and final norm, returning patch tokens without CLS."""
        self._validate_prefix_tokens(prefix_tokens)
        tokens = prefix_tokens
        for layer in self.backbone.encoder.layer[-2:]:
            tokens = layer(tokens)
            if not isinstance(tokens, Tensor) or tokens.shape != prefix_tokens.shape:
                raise ValueError(
                    "backbone transformer blocks must preserve the BxSxD token shape"
                )
        tokens = self.backbone.layernorm(tokens)
        if not isinstance(tokens, Tensor) or tokens.shape != prefix_tokens.shape:
            raise ValueError(
                "backbone final layernorm must preserve the BxSxD token shape"
            )
        return tokens[:, 1:, :]

    def forward(self, pixel_values: Tensor) -> Tensor:
        return self.forward_tail(self.frozen_prefix(pixel_values))


def build_patch_backbone_candidate(backbone: nn.Module) -> _PatchBackboneCandidate:
    """Wrap an injected DINOv2-style backbone with only its last two blocks trainable."""
    return _PatchBackboneCandidate(backbone)


def normalize_descriptors(descriptors: Tensor) -> Tensor:
    """L2-normalize nonempty NxD descriptors, rejecting invalid or zero rows."""
    if not isinstance(descriptors, Tensor) or not descriptors.is_floating_point():
        raise TypeError("descriptors must be a floating-point tensor")
    if descriptors.ndim != 2 or not all(descriptors.shape):
        raise ValueError("descriptors must be a nonempty two-dimensional tensor")
    if not torch.isfinite(descriptors).all().item():
        raise ValueError("descriptors must contain only finite values")
    norms = torch.linalg.vector_norm(descriptors, ord=2, dim=-1, keepdim=True)
    if not torch.isfinite(norms).all().item() or (norms == 0).any().item():
        raise ValueError("descriptor rows must have finite nonzero norms")
    return descriptors / norms
