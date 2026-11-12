"""Matched local-risk model and feature core for the frozen spatial ablation."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import risk


_TOKEN_SHAPE = (1024, 384)
_SCALAR_COUNT = 46
_REGIONAL_GAP_COUNT = 32
_GLOBAL_GAP_COUNT = 2
_ARMS = {
    "direct16": (16, 0),
    "wider_direct32": (32, 0),
    "global_mass16": (16, _GLOBAL_GAP_COUNT),
    "crossing16": (16, _REGIONAL_GAP_COUNT),
}
_INTEGER_TENSOR_DTYPES = {
    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
}


def _numeric_array(value, name: str, dimensions: int) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if value.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if value.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric values")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value


def _token_coordinates() -> np.ndarray:
    rows, columns = np.indices((32, 32), dtype=np.float64)
    return np.stack((2 * (columns + 0.5) / 32 - 1,
                     2 * (rows + 0.5) / 32 - 1), axis=-1).reshape(1024, 2)


def fit_raw_token_standardizer(image_tokens, pair_indices, weights, roles) -> dict:
    """Fit FIT-only moments with each pair's weight split across its endpoints."""
    tokens = _numeric_array(image_tokens, "image_tokens", 3)
    if tokens.shape[0] < 1 or tokens.shape[1:] != _TOKEN_SHAPE:
        raise ValueError("image_tokens must have shape (images, 1024, 384)")
    endpoints = np.asarray(pair_indices)
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2
            or endpoints.dtype.kind not in "iu" or endpoints.dtype.kind == "b"):
        raise ValueError("pair_indices must be an integer Nx2 array")
    row_weights = risk._weights_vector(weights, len(endpoints))
    fit = risk._role_mask(roles, len(endpoints))
    if np.any(endpoints < 0) or np.any(endpoints >= len(tokens)):
        raise ValueError("pair_indices reference an image outside image_tokens")
    if not fit.any():
        raise ValueError("at least one FIT pair is required for token moments")

    fit_weights = row_weights[fit]
    scaled = fit_weights / fit_weights.max()
    fit_endpoints = endpoints[fit]
    incidence = np.bincount(
        fit_endpoints.reshape(-1), weights=np.repeat(scaled, 2), minlength=len(tokens),
    )
    total_weight = math.fsum(map(float, scaled))
    image_weights = incidence / (2 * total_weight * _TOKEN_SHAPE[0])
    selected = np.flatnonzero(incidence > 0)

    raw = tokens[selected].astype(np.float64, copy=False).reshape(-1, 384)
    token_weights = np.repeat(image_weights[selected], 1024)
    return risk.fit_standardizer(
        raw, token_weights, ["FIT"] * len(token_weights),
    )


def prepare_spatial_token_inputs(image_tokens, state: dict) -> torch.Tensor:
    """Append fixed token centers, apply FIT moments, and return CPU float64 input."""
    tokens = _numeric_array(image_tokens, "image_tokens", 3)
    if tokens.shape[0] < 1 or tokens.shape[1:] != _TOKEN_SHAPE:
        raise ValueError("image_tokens must have shape (images, 1024, 384)")
    raw = tokens.astype(np.float64, copy=False)
    standardized = risk.transform_features(raw.reshape(-1, 384), state)
    normalized_tokens = standardized.reshape(len(raw), 1024, 384)
    coordinates = np.broadcast_to(_token_coordinates(), (len(raw), 1024, 2))
    return torch.from_numpy(np.concatenate((normalized_tokens, coordinates), axis=2))


def reverse_spatial_scalars(values):
    """Apply the endpoint-swap permutation to 46 shared scalar coordinates."""
    if isinstance(values, torch.Tensor):
        if values.ndim < 1 or values.shape[-1] != _SCALAR_COUNT:
            raise ValueError("shared scalars must end in 46 coordinates")
        supports = values[..., 14:30].reshape(*values.shape[:-1], 4, 4)
        margins = torch.cat((values[..., 38:46], values[..., 30:38]), dim=-1)
        return torch.cat((values[..., :14], supports.transpose(-1, -2).reshape(
            *values.shape[:-1], 16), margins), dim=-1)
    array = np.asarray(values)
    if array.ndim < 1 or array.shape[-1] != _SCALAR_COUNT:
        raise ValueError("shared scalars must end in 46 coordinates")
    supports = array[..., 14:30].reshape(*array.shape[:-1], 4, 4)
    margins = np.concatenate((array[..., 38:46], array[..., 30:38]), axis=-1)
    return np.concatenate((array[..., :14], supports.swapaxes(-1, -2).reshape(
        *array.shape[:-1], 16), margins), axis=-1)


def reverse_regional_gaps(values):
    """Transpose source/target quadrant queries while retaining down/up order."""
    if isinstance(values, torch.Tensor):
        if values.ndim < 1 or values.shape[-1] != _REGIONAL_GAP_COUNT:
            raise ValueError("regional gaps must end in 32 coordinates")
        shaped = values.reshape(*values.shape[:-1], 4, 4, 2)
        return shaped.transpose(-3, -2).reshape(*values.shape[:-1], 32)
    array = np.asarray(values)
    if array.ndim < 1 or array.shape[-1] != _REGIONAL_GAP_COUNT:
        raise ValueError("regional gaps must end in 32 coordinates")
    shaped = array.reshape(*array.shape[:-1], 4, 4, 2)
    return shaped.swapaxes(-3, -2).reshape(*array.shape[:-1], 32)


def _copy_interval(interval: dict) -> dict:
    return {key: interval[key] for key in (
        "lower_exact", "upper_exact", "lower", "upper",
    )}


def _gap_lower(gap: dict, normalizer: Fraction, label: str) -> float:
    lower = Fraction(gap["lower_exact"])
    upper = Fraction(gap["upper_exact"])
    if lower < 0 or upper < lower:
        raise ValueError(f"{label} has an invalid gap interval")
    if (upper - lower) / normalizer > Fraction(1, 10_000_000):
        raise ValueError(f"{label} normalized gap interval exceeds 1e-7")
    value = float(gap["lower"]) / float(normalizer)
    if not math.isfinite(value) or value < 0:
        raise FloatingPointError(f"{label} normalized lower bound is not finite and nonnegative")
    return value


def _local_margins(costs: np.ndarray) -> list[float]:
    row_two = np.partition(costs, 1, axis=1)[:, :2]
    column_two = np.partition(costs.T, 1, axis=1)[:, :2]
    row_margins = row_two[:, 1] - row_two[:, 0]
    column_margins = column_two[:, 1] - column_two[:, 0]
    quadrants = np.fromfunction(
        lambda index: ((index // 8 >= 4) * 2 + (index % 8 >= 4)),
        (64,), dtype=int,
    ).astype(np.int8)
    features = []
    for margins in (row_margins, column_margins):
        for quadrant in range(4):
            selected = margins[quadrants == quadrant]
            features.extend((float(np.min(selected)),
                             math.fsum(map(float, selected)) / len(selected)))
    if not np.isfinite(features).all():
        raise FloatingPointError("local cost margins are not finite")
    return features


def spatial_pair_features(costs, batch, m_score, quality) -> dict:
    """Verify one sparse batch and derive its 46 shared and 34 gap features."""
    from . import correspondence_batch

    costs = _numeric_array(costs, "costs", 2).astype(np.float64, copy=False)
    if costs.shape != (64, 64) or np.any(costs < 0):
        raise ValueError("costs must be a nonnegative 64x64 matrix")
    if isinstance(m_score, (bool, np.bool_)) or not isinstance(
            m_score, (int, float, np.integer, np.floating)):
        raise TypeError("m_score must be a finite real number")
    m_score = float(m_score)
    if not math.isfinite(m_score):
        raise ValueError("m_score must be finite")
    quality = np.asarray(quality)
    if quality.shape != (2, 5) or quality.dtype.kind not in "biuf":
        raise ValueError("quality must be a numeric 2x5 array")
    quality = quality.astype(np.float64, copy=False)
    if (not np.isfinite(quality).all() or np.any(quality[:, :2] < 0)
            or np.any((quality[:, 2] < 0) | (quality[:, 2] > 1))
            or np.any(quality[:, 3:] <= 0)):
        raise ValueError("quality measurements are outside their defined ranges")

    correspondence_batch.verify_fixed_query_batch_gaps(batch, costs)
    base = batch["base"]
    base_plan = base["certificate"]["primal"]
    mass_exact = sum((Fraction(encoded_mass) for _, encoded_mass in base_plan), Fraction(0))
    mass = float(mass_exact)
    if not math.isfinite(mass) or (mass_exact > 0 and mass == 0):
        raise FloatingPointError("base-plan mass is outside float64 range")
    masses = [float(Fraction(encoded_mass)) for _, encoded_mass in base_plan]
    if any(not math.isfinite(value) or value <= 0 for value in masses):
        raise FloatingPointError("a positive base-plan mass is outside float64 range")
    entropy = math.fsum(-value * math.log(value) for value in masses)

    supports = [Fraction(0) for _ in range(16)]
    for edge, encoded_mass in base_plan:
        source, target = divmod(edge, 64)
        source_quadrant = (source // 8 >= 4) * 2 + (source % 8 >= 4)
        target_quadrant = (target // 8 >= 4) * 2 + (target % 8 >= 4)
        supports[source_quadrant * 4 + target_quadrant] += Fraction(encoded_mass)
    support_values = [float(value) for value in supports]
    if not np.isfinite(support_values).all():
        raise FloatingPointError("base-plan quadrant supports are not finite")

    minimum_cost = base["minimum_cost"]
    shared = np.asarray([
        m_score,
        *quality.mean(axis=0),
        *np.abs(quality[0] - quality[1]),
        minimum_cost["lower"], mass, entropy,
        *support_values,
        *_local_margins(costs),
    ], dtype=np.float64)
    if shared.shape != (_SCALAR_COUNT,) or not np.isfinite(shared).all():
        raise FloatingPointError("shared spatial features are not 46 finite values")

    regional_gaps, regional_intervals = [], []
    for index, query in enumerate(batch["queries"][:16]):
        intervals = []
        for direction in ("down", "up"):
            gap = query[direction]["gap"]
            regional_gaps.append(_gap_lower(gap, Fraction(1, 4),
                                             f"regional query {index} {direction}"))
            intervals.append(_copy_interval(gap))
        regional_intervals.append(intervals)
    global_query = batch["queries"][16]
    global_gaps, global_intervals = [], []
    for direction in ("down", "up"):
        gap = global_query[direction]["gap"]
        global_gaps.append(_gap_lower(gap, Fraction(1), f"global mass {direction}"))
        global_intervals.append(_copy_interval(gap))

    return {
        "shared_scalars": shared,
        "global_gaps": np.asarray(global_gaps, dtype=np.float64),
        "regional_gaps": np.asarray(regional_gaps, dtype=np.float64),
        "audit": {
            "minimum_cost_interval": _copy_interval(minimum_cost),
            "regional_gap_intervals": regional_intervals,
            "global_gap_intervals": global_intervals,
        },
    }


def fit_pair_standardizers(costs, shared_scalars, global_gaps, regional_gaps,
                           weights, roles) -> dict:
    """Fit all changing pair coordinates on FIT rows with half weight per view."""
    costs = _numeric_array(costs, "costs", 3).astype(np.float64, copy=False)
    shared = _numeric_array(shared_scalars, "shared_scalars", 2)
    global_values = _numeric_array(global_gaps, "global_gaps", 2)
    regional_values = _numeric_array(regional_gaps, "regional_gaps", 2)
    count = len(costs)
    if (count < 1 or costs.shape[1:] != (64, 64)
            or shared.shape != (count, _SCALAR_COUNT)
            or global_values.shape != (count, _GLOBAL_GAP_COUNT)
            or regional_values.shape != (count, _REGIONAL_GAP_COUNT)):
        raise ValueError("pair coordinates must have matching fixed spatial dimensions")
    row_weights = risk._weights_vector(weights, count)
    risk._role_mask(roles, count)
    reversed_values = (
        costs.swapaxes(1, 2).reshape(count, 4096),
        reverse_spatial_scalars(shared),
        global_values,
        reverse_regional_gaps(regional_values),
    )
    forward_values = (
        costs.reshape(count, 4096), shared, global_values, regional_values,
    )
    oriented_roles = list(roles) + list(roles)
    oriented_weights = np.concatenate((row_weights / 2, row_weights / 2))
    if np.any(oriented_weights <= 0):
        raise FloatingPointError("half row weights are outside float64 range")
    names = ("cost", "shared", "global_gaps", "regional_gaps")
    states = {}
    for name, forward, reverse in zip(names, forward_values, reversed_values):
        rows = np.concatenate((forward, reverse), axis=0)
        states[name] = risk.fit_standardizer(rows, oriented_weights, oriented_roles)
    return states


def _validate_cpu_float_tensor(value, name: str, shape: tuple[int, ...]) -> None:
    if (not isinstance(value, torch.Tensor) or value.shape != shape
            or value.dtype != torch.float64 or value.device.type != "cpu"):
        raise ValueError(f"{name} must be a CPU float64 tensor with shape {shape}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")


class SpatialRiskModel(nn.Module):
    """One exact-capacity arm of the symmetric raw-token pair-risk ablation."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in _ARMS:
            raise ValueError(f"arm must be one of {tuple(_ARMS)}")
        hidden_dimension, gap_dimension = _ARMS[arm]
        self.arm = arm
        self.hidden_dimension = hidden_dimension
        self.gap_dimension = gap_dimension
        self.input_dimension = 4 * hidden_dimension + 4096 + _SCALAR_COUNT + gap_dimension
        self.encoder = nn.Linear(386, hidden_dimension, device="cpu", dtype=torch.float64)
        self.head = nn.Sequential(
            nn.Linear(self.input_dimension, hidden_dimension, device="cpu", dtype=torch.float64),
            nn.ReLU(),
            nn.Linear(hidden_dimension, 2, device="cpu", dtype=torch.float64),
        )

    def logits(self, token_inputs, pair_indices, costs, shared_scalars,
               *, global_gaps=None, regional_gaps=None) -> torch.Tensor:
        if (not isinstance(token_inputs, torch.Tensor) or token_inputs.ndim != 3
                or token_inputs.shape[1:] != (1024, 386)
                or token_inputs.dtype != torch.float64 or token_inputs.device.type != "cpu"
                or token_inputs.shape[0] < 1 or not torch.isfinite(token_inputs).all()):
            raise ValueError("token_inputs must be finite CPU float64 unique-image Nx1024x386")
        if (not isinstance(pair_indices, torch.Tensor) or pair_indices.ndim != 2
                or pair_indices.shape[1] != 2 or len(pair_indices) < 1
                or pair_indices.dtype not in _INTEGER_TENSOR_DTYPES
                or pair_indices.device.type != "cpu"):
            raise ValueError("pair_indices must be a nonempty CPU integer Nx2 tensor")
        if torch.any(pair_indices < 0) or torch.any(pair_indices >= len(token_inputs)):
            raise ValueError("pair_indices reference an image outside token_inputs")
        batch = len(pair_indices)
        _validate_cpu_float_tensor(costs, "costs", (batch, 64, 64))
        _validate_cpu_float_tensor(shared_scalars, "shared_scalars", (batch, _SCALAR_COUNT))
        if self.arm in ("global_mass16", "crossing16"):
            expected = ((_GLOBAL_GAP_COUNT,) if self.arm == "global_mass16"
                        else (_REGIONAL_GAP_COUNT,))
            gap_values = global_gaps if self.arm == "global_mass16" else regional_gaps
            other = regional_gaps if self.arm == "global_mass16" else global_gaps
            if gap_values is None or other is not None:
                raise ValueError(f"{self.arm} requires only its declared gap coordinates")
            _validate_cpu_float_tensor(gap_values, "gap_features", (batch, expected[0]))
        elif global_gaps is not None or regional_gaps is not None:
            raise ValueError(f"{self.arm} does not accept crossing-gap coordinates")

        # One encoder call per unique image preserves shared endpoint gradients.
        encoded = F.relu(self.encoder(token_inputs))
        image_summaries = torch.cat((encoded.mean(dim=1), encoded.amax(dim=1)), dim=1)
        endpoints = image_summaries[pair_indices.to(torch.int64)]
        source, target = endpoints[:, 0], endpoints[:, 1]
        reversed_shared = reverse_spatial_scalars(shared_scalars)
        common_forward = (source, target, costs.reshape(batch, 4096), shared_scalars)
        common_reverse = (
            target, source, costs.transpose(1, 2).reshape(batch, 4096), reversed_shared,
        )
        forward_parts, reverse_parts = list(common_forward), list(common_reverse)
        if self.arm == "global_mass16":
            forward_parts.append(global_gaps)
            reverse_parts.append(global_gaps)
        elif self.arm == "crossing16":
            forward_parts.append(regional_gaps)
            reverse_parts.append(reverse_regional_gaps(regional_gaps))
        forward_logits = self._head_logits(torch.cat(forward_parts, dim=1))
        reverse_logits = self._head_logits(torch.cat(reverse_parts, dim=1))
        return (forward_logits + reverse_logits) * 0.5

    def _head_logits(self, features: torch.Tensor) -> torch.Tensor:
        if not self.gap_dimension:
            return self.head(features)
        common = self.input_dimension - self.gap_dimension
        hidden = F.linear(features[:, :common], self.head[0].weight[:, :common],
                          self.head[0].bias)
        hidden = hidden + F.linear(features[:, common:], self.head[0].weight[:, common:])
        return self.head[2](F.relu(hidden))

    def forward(self, token_inputs, pair_indices, costs, shared_scalars, proposals,
                *, global_gaps=None, regional_gaps=None) -> torch.Tensor:
        logits = self.logits(
            token_inputs, pair_indices, costs, shared_scalars,
            global_gaps=global_gaps, regional_gaps=regional_gaps,
        )
        if (not isinstance(proposals, torch.Tensor) or proposals.ndim != 1
                or len(proposals) != len(logits)
                or proposals.dtype not in _INTEGER_TENSOR_DTYPES | {torch.bool}
                or proposals.device.type != "cpu"
                or not torch.all((proposals == 0) | (proposals == 1))):
            raise ValueError("proposals must be an N-element CPU binary integer tensor")
        return logits.gather(1, proposals.to(torch.int64).unsqueeze(1)).squeeze(1)


def make_spatial_risk_arms() -> dict[str, SpatialRiskModel]:
    """Create the four declared initial heads with shared width-16 initialization."""
    arms = {name: SpatialRiskModel(name) for name in _ARMS}
    direct = arms["direct16"]
    with torch.no_grad():
        for name in ("global_mass16", "crossing16"):
            model = arms[name]
            model.encoder.load_state_dict(direct.encoder.state_dict())
            model.head[0].weight[:, :direct.input_dimension].copy_(direct.head[0].weight)
            model.head[0].weight[:, direct.input_dimension:].zero_()
            model.head[0].bias.copy_(direct.head[0].bias)
            model.head[2].weight.copy_(direct.head[2].weight)
            model.head[2].bias.copy_(direct.head[2].bias)
    return arms


def spatial_risk_l2_penalty(model: SpatialRiskModel, coefficient: float) -> torch.Tensor:
    """Use the shared weight-only L2 formula for this model type."""
    if not isinstance(model, SpatialRiskModel):
        raise TypeError("model must be a SpatialRiskModel")
    return risk._risk_l2_penalty(model, risk._finite_nonnegative(coefficient, "coefficient"))

