"""Trainable source-rating models and their safe checkpoint formats."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data.evidence import (
    COMPONENT_FIELDS as EVIDENCE_COMPONENTS,
    COMPONENT_STATES as EVIDENCE_STATES,
    IMAGE_FACTOR_CLASSES as AUXILIARY_CLASSES,
)
from .data.legacy import NUMERIC_FIELDS


VIEW_CLASSES = ("incompatible", "partial", "compatible")
CHECKPOINT_SCHEMA_VERSION = "pferi.legacy_structure_head.checkpoint.1"
MODEL_VERSION = "pferi.legacy_structure_head.1"
_ASSESSORS = ("annotator_a", "annotator_b")
AUXILIARY_MODEL_VERSION = "pferi.image_factor_auxiliary_encoder.1"
AUXILIARY_CHECKPOINT_SCHEMA_VERSION = "pferi.image_factor_auxiliary_encoder.checkpoint.1"
AUXILIARY_MODEL_ROLE = "AUXILIARY_ENCODER_NOT_COMPLETE_E"
REGION_EVIDENCE_MODEL_VERSION = "pferi.region_factorized_evidence.1"
REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION = "pferi.region_evidence_head.checkpoint.1"
PARTIAL_REGION_EVIDENCE_MODEL_VERSION = "pferi.region_factorized_evidence.partial_source_agreement.1"
PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION = "pferi.region_evidence_head.checkpoint.2"
DINO_PARTIAL_REGION_EVIDENCE_MODEL_VERSION = "pferi.region_factorized_evidence.partial_dinov2_cls.1"
DINO_PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION = "pferi.region_evidence_head.checkpoint.3"
DINO_EVIDENCE_FEATURE_FAMILY = "dinov2_post_layernorm_cls"
MIEWID_EVIDENCE_FEATURE_FAMILY = "miewid_2152"
PARTIAL_EVIDENCE_HEADS = ("visibility", "detail", "same_side")
_REGION_EVIDENCE_HEADS = (*PARTIAL_EVIDENCE_HEADS, "common_extent")
_FULL_EVIDENCE_OBJECTIVE = "full_six_slot_equal_component_mean"
_PARTIAL_EVIDENCE_OBJECTIVE = "partial_three_head_equal_task_mean"


class FrozenDinoEvidenceEncoder(nn.Module):
    """Expose frozen DINO post-layernorm CLS features for evidence heads."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        if not isinstance(backbone, nn.Module):
            raise TypeError("backbone must be a torch module")
        hidden_size = getattr(getattr(backbone, "config", None), "hidden_size", None)
        if (isinstance(hidden_size, bool) or not isinstance(hidden_size, int)
                or hidden_size < 1):
            raise ValueError("backbone.config.hidden_size must be a positive integer")
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.backbone.requires_grad_(False)
        self.train(False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(pixel_values=pixel_values).last_hidden_state
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3
                or hidden.shape[1] < 1 or hidden.shape[2] != self.hidden_size):
            raise ValueError("backbone.last_hidden_state must have shape BxSxhidden_size")
        return hidden[:, 0]

    def train(self, mode: bool = True):
        super().train(False)
        return self


def dinov2_evidence_processor(image):
    """Reuse the matcher's delivered-RGB DINO input contract."""
    from .matcher import dinov2_correspondence_input

    return dinov2_correspondence_input(image)["pixel_values"]


class QueryFeatureFusion(nn.Module):
    """Train a residual readout while retaining both frozen query summaries.

    Query masses refer to each stream's own spatial grid. This module returns
    features, not evidence labels, probabilities, or a correspondence cost.
    """

    def __init__(self, hidden_dimension: int = 32):
        super().__init__()
        if (isinstance(hidden_dimension, bool) or not isinstance(hidden_dimension, int)
                or hidden_dimension < 1):
            raise ValueError("hidden_dimension must be a positive integer")
        self.hidden_dimension = hidden_dimension
        self.input_dimension = 384 + 2048
        self.output_dimension = self.input_dimension + hidden_dimension
        self.projection = nn.Linear(
            self.input_dimension, hidden_dimension, device="cpu", dtype=torch.float32,
        )
        self.residual = nn.Linear(
            hidden_dimension, hidden_dimension, device="cpu", dtype=torch.float32,
        )

    @staticmethod
    def _query_summary(features, mass, token_count, channels):
        if (not isinstance(features, torch.Tensor) or features.ndim != 3
                or features.shape[0] < 1 or features.shape[1:] != (token_count, channels)
                or features.dtype != torch.float32 or features.device.type != "cpu"):
            raise ValueError(f"features must be CPU float32 Bx{token_count}x{channels}")
        if (not isinstance(mass, torch.Tensor) or mass.shape != features.shape[:2]
                or mass.dtype != torch.float32 or mass.device.type != "cpu"):
            raise ValueError("query mass must be CPU float32 with the feature batch/grid shape")
        if (features.requires_grad or mass.requires_grad
                or torch.is_inference(features) or torch.is_inference(mass)):
            raise ValueError("features and query masses must be normal detached tensors")
        if not torch.isfinite(features).all() or not torch.isfinite(mass).all():
            raise ValueError("features and query masses must be finite")
        if torch.any(mass < 0):
            raise ValueError("query masses must be nonnegative")
        weights = mass.to(torch.float64)
        total = weights.sum(dim=1, keepdim=True)
        if torch.any(total <= 0):
            raise ValueError("each query must have positive mass")
        pooled = torch.einsum("bn,bnd->bd", weights / total, features.to(torch.float64))
        norm = torch.linalg.vector_norm(pooled, dim=1, keepdim=True)
        if torch.any(norm == 0):
            raise ValueError("a zero pooled feature has no L2-normalized representation")
        return (pooled / norm).to(torch.float32)

    def forward(self, dino_tokens, sfnet_tokens, dino_query_mass, sfnet_query_mass):
        dino = self._query_summary(dino_tokens, dino_query_mass, 1024, 384)
        sfnet = self._query_summary(sfnet_tokens, sfnet_query_mass, 400, 2048)
        if len(dino) != len(sfnet):
            raise ValueError("DINO and SFNet query batches must have equal size")
        raw = torch.cat((dino, sfnet), dim=1)
        hidden = F.relu(self.projection(raw))
        return torch.cat((raw, hidden + self.residual(hidden)), dim=1)


class RegionFactorizedEvidence(nn.Module):
    """Frozen visual features and trainable evidence heads on supplied regions.

    This is an assisted-region condition, not an automatic localizer. Unavailable
    detail/extent logits are NaN, with an explicit computation-availability mask.
    """

    def __init__(self, models: tuple, hidden_dimension: int, *, active_heads: tuple | None = None):
        super().__init__()
        if (not isinstance(models, tuple) or len(models) != 2
                or not callable(models[0]) or not isinstance(models[1], nn.Module)):
            raise ValueError("models must contain a processor and a supported evidence torch module")
        if (isinstance(hidden_dimension, bool) or not isinstance(hidden_dimension, int)
                or hidden_dimension < 1):
            raise ValueError("hidden_dimension must be a positive integer")
        if active_heads is not None and (
                not isinstance(active_heads, tuple) or active_heads != PARTIAL_EVIDENCE_HEADS):
            raise ValueError(f"active_heads must be None or {PARTIAL_EVIDENCE_HEADS}")
        encoder = models[1]
        is_dino = isinstance(encoder, FrozenDinoEvidenceEncoder)
        if is_dino and active_heads is None:
            raise ValueError("DINO evidence supports only the partial three-head objective")
        encoder_parameter = next(encoder.parameters(), None)
        if encoder_parameter is None:
            raise ValueError("encoder must contain at least one parameter")
        if any(parameter.dtype != torch.float32 for parameter in encoder.parameters()):
            raise ValueError("encoder parameters must use float32")
        self.processor, self.encoder = models
        self.encoder.requires_grad_(False)
        self.hidden_dimension = hidden_dimension
        self.feature_dimension = encoder.hidden_size if is_dino else 2152
        self.feature_family = DINO_EVIDENCE_FEATURE_FAMILY if is_dino else MIEWID_EVIDENCE_FEATURE_FAMILY
        self.active_heads = _REGION_EVIDENCE_HEADS if active_heads is None else active_heads
        self.objective_mode = (
            _FULL_EVIDENCE_OBJECTIVE if active_heads is None else _PARTIAL_EVIDENCE_OBJECTIVE
        )
        dimension = self.feature_dimension
        self.visibility = nn.Linear(dimension, len(EVIDENCE_STATES), device="cpu", dtype=torch.float32)
        self.detail = nn.Sequential(
            nn.Linear(2 * dimension + 4, hidden_dimension, device="cpu", dtype=torch.float32),
            nn.ReLU(), nn.Linear(hidden_dimension, len(EVIDENCE_STATES), device="cpu", dtype=torch.float32),
        )
        self.same_side = nn.Sequential(
            nn.Linear(2 * dimension, hidden_dimension, device="cpu", dtype=torch.float32),
            nn.ReLU(), nn.Linear(hidden_dimension, len(EVIDENCE_STATES), device="cpu", dtype=torch.float32),
        )
        if active_heads is None:
            self.common_extent = nn.Sequential(
                nn.Linear(4 * dimension + 8, hidden_dimension, device="cpu", dtype=torch.float32),
                nn.ReLU(), nn.Linear(hidden_dimension, len(EVIDENCE_STATES), device="cpu", dtype=torch.float32),
            )
        for name in self.active_heads:
            getattr(self, name).to(device=encoder_parameter.device)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode_samples(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        """Encode whole images and supplied native regions as detached features."""
        from PIL import Image

        from .matcher import extract_miewid_feature_tensors, native_region_rgb

        if not isinstance(samples, list) or not samples:
            raise ValueError("samples must be a nonempty list of image/region records")
        images, patches, patch_indices, coordinates = [], [], [], []
        for index, sample in enumerate(samples):
            if (not isinstance(sample, dict)
                    or not isinstance(sample.get("images"), dict)
                    or set(sample["images"]) != {"a", "b"}
                    or not isinstance(sample.get("regions"), dict)
                    or set(sample["regions"]) != {"a", "b"}):
                raise ValueError("each sample must bind images and regions for a and b")
            for side_index, side in enumerate(("a", "b")):
                image, region = sample["images"][side], sample["regions"][side]
                if (not isinstance(image, Image.Image) or image.mode != "RGB"
                        or not image.width or not image.height):
                    raise ValueError("evidence images must be nonempty PIL RGB images")
                images.append(image)
                if region is not None:
                    patches.append(native_region_rgb(image, region)[1])
                    patch_indices.append((index, side_index))
                    coordinates.append(region)

        def extract_features(inputs):
            if not isinstance(self.encoder, FrozenDinoEvidenceEncoder):
                return extract_miewid_feature_tensors((self.processor, self.encoder), inputs)
            parameter = next(self.encoder.parameters())
            with torch.inference_mode(False), torch.no_grad():
                pixels = torch.stack([self.processor(image) for image in inputs]).to(
                    device=parameter.device, dtype=torch.float32,
                )
                features = self.encoder(pixels)
            if (not isinstance(features, torch.Tensor)
                    or features.shape != (len(inputs), self.feature_dimension)
                    or features.dtype != torch.float32 or features.device != parameter.device
                    or features.requires_grad or torch.is_inference(features)):
                raise ValueError("DINO evidence features must be normal detached NxD float32 tensors")
            if not torch.isfinite(features).all():
                raise FloatingPointError("DINO evidence features must be finite")
            return features.detach()

        features = extract_features(images)
        context = features.reshape(len(samples), 2, -1)
        local = features.new_zeros((len(samples), 2, features.shape[1] + 4))
        region_available = torch.zeros((len(samples), 2), dtype=torch.bool, device=features.device)
        if patches:
            patch_features = extract_features(patches)
            indices = torch.tensor(patch_indices, dtype=torch.int64, device=features.device)
            rows, sides = indices.unbind(dim=1)
            local[rows, sides] = torch.cat((patch_features, features.new_tensor(coordinates)), dim=1)
            region_available[rows, sides] = True
        return {
            "context": context.detach(),
            "local": local.detach(),
            "region_available": region_available,
        }

    def predict_encoded(self, encoded: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply active heads to image and native-region feature tensors."""
        context, local, region_available = (
            encoded["context"], encoded["local"], encoded["region_available"]
        )
        logits = context.new_full((len(context), len(EVIDENCE_COMPONENTS), len(EVIDENCE_STATES)), float("nan"))
        available = torch.zeros(logits.shape[:2], dtype=torch.bool, device=context.device)
        logits[:, 0] = self.visibility(context[:, 0])
        logits[:, 2] = self.visibility(context[:, 1])
        logits[:, 4] = self.same_side(self._symmetric(context[:, 0], context[:, 1]))
        available[:, (0, 2, 4)] = True
        if region_available.any():
            rows, sides = region_available.nonzero(as_tuple=True)
            logits[rows, 1 + 2 * sides] = self.detail(torch.cat((context[rows, sides], local[rows, sides]), dim=1))
            available[rows, 1 + 2 * sides] = True
            both = available[:, 1] & available[:, 3]
            if both.any() and "common_extent" in self.active_heads:
                left = torch.cat((context[both, 0], local[both, 0]), dim=1)
                right = torch.cat((context[both, 1], local[both, 1]), dim=1)
                logits[both, 5] = self.common_extent(self._symmetric(left, right))
                available[both, 5] = True
        return {"logits": logits, "available": available}

    def forward(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        return self.predict_encoded(self.encode_samples(samples))

    @staticmethod
    def _symmetric(left, right):
        return torch.cat(((left + right) / 2, (left - right).abs()), dim=1)


def encode_evidence_samples(
    model: RegionFactorizedEvidence,
    samples: list[dict],
    *,
    chunk_size: int,
    deadline: float | None = None,
) -> dict[str, torch.Tensor]:
    """Encode a role in bounded, source-ordered sample chunks."""
    if not isinstance(model, RegionFactorizedEvidence):
        raise TypeError("model must be a RegionFactorizedEvidence")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if (deadline is not None and (isinstance(deadline, bool)
            or not isinstance(deadline, (int, float)) or not math.isfinite(deadline))):
        raise ValueError("deadline must be a finite monotonic-clock value")
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples must be a nonempty list")

    chunks = []
    for start in range(0, len(samples), chunk_size):
        number = start // chunk_size + 1
        _check_deadline(deadline, f"before evidence feature chunk {number}")
        chunks.append(model.encode_samples(samples[start:start + chunk_size]))
        _check_deadline(deadline, f"after evidence feature chunk {number}")
    return {
        name: torch.cat([chunk[name] for chunk in chunks], dim=0).detach()
        for name in chunks[0]
    }


class ImageFactorAuxiliaryEncoder(nn.Module):
    """DINO-style CLS classifier for the source image-factor fields."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        if not isinstance(backbone, nn.Module):
            raise TypeError("backbone must be a torch module")
        hidden_size = getattr(getattr(backbone, "config", None), "hidden_size", None)
        layers = getattr(getattr(backbone, "encoder", None), "layer", None)
        layernorm = getattr(backbone, "layernorm", None)
        if (isinstance(hidden_size, bool) or not isinstance(hidden_size, int)
                or hidden_size < 1):
            raise ValueError("backbone.config.hidden_size must be a positive integer")
        if (not isinstance(layers, (nn.ModuleList, nn.Sequential)) or len(layers) == 0
                or not isinstance(layers[-1], nn.Module)):
            raise ValueError("backbone.encoder.layer must be a nonempty DINO module sequence")
        if not isinstance(layernorm, nn.Module):
            raise ValueError("backbone.layernorm must be a DINO layer-normalization module")

        self.backbone = backbone
        self.hidden_size = hidden_size
        self.heads = nn.ModuleDict({
            field: nn.Linear(hidden_size, len(classes))
            for field, classes in AUXILIARY_CLASSES.items()
        })
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for module in (layers[-1], layernorm):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        self.train(self.training)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.backbone(pixel_values=pixel_values).last_hidden_state
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3
                or hidden.shape[1] < 1 or hidden.shape[2] != self.hidden_size):
            raise ValueError("backbone.last_hidden_state must have shape BxSxhidden_size")
        cls = hidden[:, 0]
        return {field: head(cls) for field, head in self.heads.items()}

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self.backbone.encoder.layer[-1].train(mode)
        self.backbone.layernorm.train(mode)
        return self


class LegacyStructureHead(nn.Module):
    """Shared image-fraction head and symmetric pair-rating head."""

    def __init__(self, feature_dimension: int):
        super().__init__()
        if isinstance(feature_dimension, bool) or not isinstance(feature_dimension, int) or feature_dimension < 1:
            raise ValueError("feature_dimension must be a positive integer")
        self.feature_dimension = feature_dimension
        self.image_head = nn.Linear(feature_dimension, 2)
        self.pair_head = nn.Linear(2 * feature_dimension, 4)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if (not isinstance(features, torch.Tensor) or features.ndim != 3
                or features.shape[1:] != (2, self.feature_dimension)):
            raise ValueError(
                f"features must have shape Nx2x{self.feature_dimension}"
            )
        if features.device.type != "cpu" or features.dtype != torch.float32:
            raise ValueError("features must be CPU float32 tensors")
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")

        image_fractions = torch.sigmoid(self.image_head(features))
        pair_features = torch.cat((features.mean(dim=1), (features[:, 0] - features[:, 1]).abs()), dim=1)
        pair_output = self.pair_head(pair_features)
        fractions = torch.stack((
            image_fractions[:, 0, 0], image_fractions[:, 1, 0],
            image_fractions[:, 0, 1], image_fractions[:, 1, 1],
            torch.sigmoid(pair_output[:, 0]),
        ), dim=1)
        return {"fractions": fractions, "viewpoint_logits": pair_output[:, 1:]}


def make_targets(pairs: list[dict]) -> dict[str, torch.Tensor]:
    """Convert validated legacy pair responses to separate assessor targets and masks."""
    count = len(pairs)
    numeric_values = torch.zeros((count, 2, len(NUMERIC_FIELDS)), dtype=torch.float32)
    numeric_mask = torch.zeros_like(numeric_values, dtype=torch.bool)
    viewpoint_values = torch.zeros((count, 2), dtype=torch.int64)
    viewpoint_mask = torch.zeros((count, 2), dtype=torch.bool)
    class_index = {name: index for index, name in enumerate(VIEW_CLASSES)}

    for pair_index, pair in enumerate(pairs):
        annotations = pair["raw_annotations"]
        for assessor_index, assessor in enumerate(_ASSESSORS):
            response = annotations[assessor]
            if response is None or response["technical_problem_flag"].strip().lower() == "yes":
                continue
            for field_index, field in enumerate(NUMERIC_FIELDS):
                raw_value = response.get(field, "")
                if not raw_value.strip():
                    continue
                value = float(raw_value)
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(
                        f"pair {pair_index} assessor {assessor} field {field!r} is not a finite fraction"
                    )
                numeric_values[pair_index, assessor_index, field_index] = value
                numeric_mask[pair_index, assessor_index, field_index] = True

            viewpoint = response.get("viewpoint_compatibility_class", "").strip()
            if viewpoint in class_index:
                viewpoint_values[pair_index, assessor_index] = class_index[viewpoint]
                viewpoint_mask[pair_index, assessor_index] = True
            elif viewpoint not in ("", "unknown"):
                raise ValueError(
                    f"pair {pair_index} assessor {assessor} has unsupported viewpoint {viewpoint!r}"
                )

    return {
        "numeric_values": numeric_values,
        "numeric_mask": numeric_mask,
        "viewpoint_values": viewpoint_values,
        "viewpoint_mask": viewpoint_mask,
    }


def _validate_loss_inputs(outputs: dict, targets: dict) -> tuple[torch.Tensor, ...]:
    if not isinstance(outputs, dict) or set(outputs) != {"fractions", "viewpoint_logits"}:
        raise ValueError("outputs must contain fractions and viewpoint_logits")
    if not isinstance(targets, dict) or set(targets) != {
        "numeric_values", "numeric_mask", "viewpoint_values", "viewpoint_mask",
    }:
        raise ValueError("targets must contain numeric and viewpoint values and masks")
    fractions, logits = outputs["fractions"], outputs["viewpoint_logits"]
    numeric_values, numeric_mask = targets["numeric_values"], targets["numeric_mask"]
    viewpoint_values, viewpoint_mask = targets["viewpoint_values"], targets["viewpoint_mask"]
    count = fractions.shape[0] if isinstance(fractions, torch.Tensor) and fractions.ndim == 2 else -1
    if (not isinstance(fractions, torch.Tensor) or fractions.shape != (count, 5)
            or not isinstance(logits, torch.Tensor) or logits.shape != (count, len(VIEW_CLASSES))):
        raise ValueError("outputs have invalid fraction or viewpoint-logit shapes")
    if fractions.device.type != "cpu" or logits.device.type != "cpu" or fractions.dtype != torch.float32 or logits.dtype != torch.float32:
        raise ValueError("outputs must be CPU float32 tensors")
    if not torch.isfinite(fractions).all() or not torch.isfinite(logits).all():
        raise FloatingPointError("loss predictions must be finite")
    if (not isinstance(numeric_values, torch.Tensor) or numeric_values.shape != (count, 2, 5)
            or numeric_values.dtype != torch.float32 or numeric_values.device.type != "cpu"):
        raise ValueError("numeric_values must be CPU float32 with shape Nx2x5")
    if (not isinstance(numeric_mask, torch.Tensor) or numeric_mask.shape != (count, 2, 5)
            or numeric_mask.dtype != torch.bool or numeric_mask.device.type != "cpu"):
        raise ValueError("numeric_mask must be a CPU boolean tensor with shape Nx2x5")
    if (not isinstance(viewpoint_values, torch.Tensor) or viewpoint_values.shape != (count, 2)
            or viewpoint_values.dtype != torch.int64 or viewpoint_values.device.type != "cpu"):
        raise ValueError("viewpoint_values must be CPU int64 with shape Nx2")
    if (not isinstance(viewpoint_mask, torch.Tensor) or viewpoint_mask.shape != (count, 2)
            or viewpoint_mask.dtype != torch.bool or viewpoint_mask.device.type != "cpu"):
        raise ValueError("viewpoint_mask must be a CPU boolean tensor with shape Nx2")
    if not torch.isfinite(numeric_values[numeric_mask]).all():
        raise FloatingPointError("observed numeric targets must be finite")
    if torch.any((numeric_values[numeric_mask] < 0) | (numeric_values[numeric_mask] > 1)):
        raise ValueError("observed numeric targets must be in [0, 1]")
    if torch.any((viewpoint_values[viewpoint_mask] < 0)
                 | (viewpoint_values[viewpoint_mask] >= len(VIEW_CLASSES))):
        raise ValueError("observed viewpoint targets are outside VIEW_CLASSES")
    return fractions, logits, numeric_values, numeric_mask, viewpoint_values, viewpoint_mask


def loss_terms(outputs: dict, targets: dict) -> dict[str, torch.Tensor]:
    """Return equal-weight task losses, macro-averaged over supported pairs."""
    fractions, logits, numeric_values, numeric_mask, viewpoint_values, viewpoint_mask = (
        _validate_loss_inputs(outputs, targets)
    )
    safe_numeric_values = torch.where(numeric_mask, numeric_values, torch.zeros_like(numeric_values))
    numeric_errors = torch.where(
        numeric_mask, (fractions[:, None, :] - safe_numeric_values).abs(),
        torch.zeros_like(safe_numeric_values),
    )
    numeric_counts = numeric_mask.sum(dim=(1, 2))
    numeric_supported = numeric_counts > 0
    if numeric_supported.any():
        pair_numeric = numeric_errors.sum(dim=(1, 2)) / numeric_counts.clamp_min(1)
        continuous = pair_numeric[numeric_supported].mean()
    else:
        continuous = fractions.sum() * 0

    safe_viewpoint_values = torch.where(
        viewpoint_mask, viewpoint_values, torch.zeros_like(viewpoint_values),
    )
    categorical_errors = F.cross_entropy(
        logits[:, None, :].expand(-1, 2, -1).reshape(-1, len(VIEW_CLASSES)),
        safe_viewpoint_values.reshape(-1), reduction="none",
    ).reshape(-1, 2)
    viewpoint_counts = viewpoint_mask.sum(dim=1)
    viewpoint_supported = viewpoint_counts > 0
    if viewpoint_supported.any():
        pair_categorical = torch.where(
            viewpoint_mask, categorical_errors, torch.zeros_like(categorical_errors),
        ).sum(dim=1) / viewpoint_counts.clamp_min(1)
        categorical = pair_categorical[viewpoint_supported].mean()
    else:
        categorical = logits.sum() * 0

    return {"continuous": continuous, "categorical": categorical, "total": continuous + categorical}


def _validate_training_inputs(features: torch.Tensor, targets: dict) -> tuple[torch.Tensor, ...]:
    if not isinstance(features, torch.Tensor) or features.ndim != 3 or features.shape[1] != 2:
        raise ValueError("features must have shape Nx2xD")
    if features.device.type != "cpu" or features.dtype != torch.float32:
        raise ValueError("features must be CPU float32 tensors")
    if not len(features):
        raise ValueError("features must contain at least one pair")
    if not torch.isfinite(features).all():
        raise FloatingPointError("training features must be finite")
    # A finite dummy output supplies the target-shape and value checks before fitting.
    checked = _validate_loss_inputs({
        "fractions": torch.zeros((len(features), 5), dtype=torch.float32),
        "viewpoint_logits": torch.zeros((len(features), len(VIEW_CLASSES)), dtype=torch.float32),
    }, targets)
    return checked[2:]


def _check_deadline(deadline: float | None, context: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError(f"head fitting exceeded its wall-time budget {context}")


def fit_head(
    features: torch.Tensor,
    targets: dict,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    deadline: float | None = None,
) -> tuple[LegacyStructureHead, list[float]]:
    """Fit the fixed linear head with CPU AdamW and deterministic local randomness."""
    numeric_values, numeric_mask, viewpoint_values, viewpoint_mask = _validate_training_inputs(features, targets)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")
    if (isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float))
            or not math.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("weight_decay must be finite and nonnegative")
    if (deadline is not None and (isinstance(deadline, bool)
            or not isinstance(deadline, (int, float)) or not math.isfinite(deadline))):
        raise ValueError("deadline must be a finite monotonic-clock value")
    if not numeric_mask.any() and not viewpoint_mask.any():
        raise ValueError("head fitting requires at least one observed target")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = LegacyStructureHead(features.shape[2])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay,
    )
    history = []

    for epoch in range(epochs):
        _check_deadline(deadline, f"before epoch {epoch + 1}")
        order = torch.randperm(len(features), generator=generator)
        continuous_sum = categorical_sum = 0.0
        continuous_pairs = categorical_pairs = 0
        for start in range(0, len(features), batch_size):
            batch_number = start // batch_size + 1
            _check_deadline(deadline, f"before epoch {epoch + 1} batch {batch_number}")
            indices = order[start:start + batch_size]
            batch_targets = {
                "numeric_values": numeric_values.index_select(0, indices),
                "numeric_mask": numeric_mask.index_select(0, indices),
                "viewpoint_values": viewpoint_values.index_select(0, indices),
                "viewpoint_mask": viewpoint_mask.index_select(0, indices),
            }
            optimizer.zero_grad(set_to_none=True)
            outputs = model(features.index_select(0, indices))
            if not torch.isfinite(outputs["fractions"]).all() or not torch.isfinite(outputs["viewpoint_logits"]).all():
                raise FloatingPointError(
                    f"nonfinite predictions at epoch {epoch + 1} batch {batch_number}"
                )
            terms = loss_terms(outputs, batch_targets)
            if any(not torch.isfinite(value) for value in terms.values()):
                raise FloatingPointError(f"nonfinite loss at epoch {epoch + 1} batch {batch_number}")

            n_continuous = int(batch_targets["numeric_mask"].any(dim=(1, 2)).sum())
            n_categorical = int(batch_targets["viewpoint_mask"].any(dim=1).sum())
            if n_continuous or n_categorical:
                terms["total"].backward()
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError(
                            f"nonfinite gradient for {name} at epoch {epoch + 1} batch {batch_number}"
                        )
                optimizer.step()
                for name, parameter in model.named_parameters():
                    if not torch.isfinite(parameter).all():
                        raise FloatingPointError(
                            f"nonfinite weight {name} at epoch {epoch + 1} batch {batch_number}"
                        )
            continuous_sum += terms["continuous"].item() * n_continuous
            categorical_sum += terms["categorical"].item() * n_categorical
            continuous_pairs += n_continuous
            categorical_pairs += n_categorical
            _check_deadline(deadline, f"after epoch {epoch + 1} batch {batch_number}")

        history.append(
            (continuous_sum / continuous_pairs if continuous_pairs else 0.0)
            + (categorical_sum / categorical_pairs if categorical_pairs else 0.0)
        )
    return model, history


def fit_region_evidence(
    models: tuple,
    samples: list[dict],
    *,
    hidden_dimension: int,
    seed: int,
    steps: int,
    chunk_size: int,
    learning_rate: float,
    weight_decay: float,
    deadline: float | None = None,
    active_heads: tuple | None = None,
) -> tuple[RegionFactorizedEvidence, list[dict]]:
    """Fit evidence heads with one AdamW update per full logical sample batch."""
    if (isinstance(hidden_dimension, bool) or not isinstance(hidden_dimension, int)
            or hidden_dimension < 1):
        raise ValueError("hidden_dimension must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")
    if (isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float))
            or not math.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("weight_decay must be finite and nonnegative")
    if (deadline is not None and (isinstance(deadline, bool)
            or not isinstance(deadline, (int, float)) or not math.isfinite(deadline))):
        raise ValueError("deadline must be a finite monotonic-clock value")
    if active_heads is not None and (
            not isinstance(active_heads, tuple) or active_heads != PARTIAL_EVIDENCE_HEADS):
        raise ValueError(f"active_heads must be None or {PARTIAL_EVIDENCE_HEADS}")
    if (active_heads is None and isinstance(models, tuple) and len(models) == 2
            and isinstance(models[1], FrozenDinoEvidenceEncoder)):
        raise ValueError("DINO evidence supports only the partial three-head objective")
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples must be a nonempty list")
    if any(not isinstance(sample, dict) or "targets" not in sample for sample in samples):
        raise ValueError("each sample must contain evidence targets")

    targets = make_evidence_targets([sample["targets"] for sample in samples])
    counts_cpu = targets["mask"].sum(dim=0)
    if active_heads is None:
        unsupported = [field for index, field in enumerate(EVIDENCE_COMPONENTS)
                       if counts_cpu[index] == 0]
        if unsupported:
            raise ValueError(
                "evidence fitting requires observations for all components; unsupported components: "
                + ", ".join(unsupported)
            )
        normalization_counts_cpu = counts_cpu
        component_counts = {field: int(counts_cpu[index])
                            for index, field in enumerate(EVIDENCE_COMPONENTS)}
    else:
        normalization_counts_cpu = torch.stack((
            counts_cpu[0] + counts_cpu[2], counts_cpu[1] + counts_cpu[3], counts_cpu[4],
        ))
        unsupported = [head for index, head in enumerate(PARTIAL_EVIDENCE_HEADS)
                       if normalization_counts_cpu[index] == 0]
        if unsupported:
            raise ValueError(
                "evidence fitting requires observations for all active heads; unsupported heads: "
                + ", ".join(unsupported)
            )
        component_counts = {head: int(normalization_counts_cpu[index])
                            for index, head in enumerate(PARTIAL_EVIDENCE_HEADS)}

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = RegionFactorizedEvidence(models, hidden_dimension, active_heads=active_heads)
    model.train()
    device = next(model.encoder.parameters()).device
    values = targets["values"].to(device=device)
    mask = targets["mask"].to(device=device)
    normalization_counts = normalization_counts_cpu.to(device=device)
    parameters = [parameter for name in model.active_heads
                  for parameter in getattr(model, name).parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    cached_features = None
    if active_heads is not None:
        cached_features = encode_evidence_samples(
            model, samples, chunk_size=chunk_size, deadline=deadline,
        )
        model._fit_encoded = cached_features
    history = []

    for step in range(1, steps + 1):
        _check_deadline(deadline, f"before region evidence step {step}")
        optimizer.zero_grad(set_to_none=True)
        component_losses = dict.fromkeys(
            EVIDENCE_COMPONENTS if active_heads is None else PARTIAL_EVIDENCE_HEADS, 0.0,
        )
        total_loss = 0.0
        for start in range(0, len(samples), chunk_size):
            chunk_number = start // chunk_size + 1
            _check_deadline(deadline, f"before region evidence step {step} chunk {chunk_number}")
            stop = min(start + chunk_size, len(samples))
            if cached_features is None:
                prediction = model(samples[start:stop])
            else:
                prediction = model.predict_encoded({
                    name: feature[start:stop] for name, feature in cached_features.items()
                })
            chunk_targets = {"values": values[start:stop], "mask": mask[start:stop]}
            loss_function = evidence_component_loss if active_heads is None else partial_evidence_loss
            terms = loss_function(prediction, chunk_targets, normalization_counts=normalization_counts)
            if (not torch.isfinite(terms["total"]).all()
                    or any(not torch.isfinite(value).all() for value in terms["components"].values())):
                raise FloatingPointError(
                    f"nonfinite loss at region evidence step {step} chunk {chunk_number}"
                )
            terms["total"].backward()
            for name, parameter in model.named_parameters():
                if (parameter.requires_grad and parameter.grad is not None
                        and not torch.isfinite(parameter.grad).all()):
                    raise FloatingPointError(
                        f"nonfinite gradient for {name} at region evidence step {step} chunk {chunk_number}"
                    )
            total_loss += float(terms["total"].detach().cpu())
            for field, value in terms["components"].items():
                component_losses[field] += float(value.detach().cpu())
            _check_deadline(deadline, f"after region evidence step {step} chunk {chunk_number}")

        _check_deadline(deadline, f"before region evidence optimizer step {step}")
        optimizer.step()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and not torch.isfinite(parameter).all():
                raise FloatingPointError(f"nonfinite weight {name} after region evidence step {step}")
        _check_deadline(deadline, f"after region evidence optimizer step {step}")
        history.append({
            "step": step,
            "total_loss": total_loss,
            "component_losses": component_losses,
            "component_counts": component_counts,
        })
    return model, history


def _safe_metadata(value, where: str = "metadata") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} must contain only finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _safe_metadata(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where} keys must be strings")
            _safe_metadata(item, f"{where}.{key}")
        return
    raise ValueError(f"{where} must use plain JSON-like values")


def save_checkpoint(path: Path, model: LegacyStructureHead, metadata: dict) -> None:
    """Save a self-contained head checkpoint without replacing an existing file."""
    path = Path(path)
    if not isinstance(model, LegacyStructureHead):
        raise TypeError("model must be a LegacyStructureHead")
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a mapping")
    _safe_metadata(metadata)
    state_dict = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    for name, tensor in state_dict.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"cannot save nonfinite checkpoint weight {name}")
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "feature_dimension": model.feature_dimension,
        "state_dict": state_dict,
        "metadata": metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        try:
            torch.save(payload, handle)
        except Exception:
            path.unlink(missing_ok=True)
            raise


def load_checkpoint(path: Path) -> tuple[LegacyStructureHead, dict]:
    """Load only the supported architecture and tensor-safe checkpoint schema."""
    path = Path(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"checkpoint {path} cannot be safely loaded: {error}") from error
    expected_fields = {
        "schema_version", "model_version", "feature_dimension", "state_dict", "metadata",
    }
    if not isinstance(payload, dict) or set(payload) != expected_fields:
        raise ValueError(f"checkpoint {path} has an unsupported structure")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION or payload["model_version"] != MODEL_VERSION:
        raise ValueError(f"checkpoint {path} has an unsupported schema or model version")
    dimension = payload["feature_dimension"]
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError(f"checkpoint {path} has an invalid feature dimension")
    if not isinstance(payload["metadata"], dict):
        raise ValueError(f"checkpoint {path} metadata must be a mapping")
    _safe_metadata(payload["metadata"])
    with torch.random.fork_rng(devices=[]):
        model = LegacyStructureHead(dimension)
    state_dict = payload["state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError(f"checkpoint {path} state_dict must be a mapping")
    for name, tensor in state_dict.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError(f"checkpoint {path} contains an invalid state tensor")
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(f"checkpoint {path} contains a nonfinite or unsupported tensor {name!r}")
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(f"checkpoint {path} does not match the supported model architecture: {error}") from error
    return model, payload["metadata"]


def _region_evidence_head_state(model: RegionFactorizedEvidence) -> dict[str, torch.Tensor]:
    return {
        f"{head_name}.{name}": tensor
        for head_name in model.active_heads
        for name, tensor in getattr(model, head_name).state_dict().items()
    }


def save_region_evidence_checkpoint(path: Path, model: RegionFactorizedEvidence, model_spec: dict) -> dict:
    """Save active region evidence heads and their upstream model binding."""
    if not isinstance(model, RegionFactorizedEvidence):
        raise TypeError("model must be a RegionFactorizedEvidence")
    if not isinstance(model_spec, dict) or not model_spec:
        raise ValueError("model_spec must be a nonempty mapping")
    _safe_metadata(model_spec, "model_spec")
    if (isinstance(model.hidden_dimension, bool) or not isinstance(model.hidden_dimension, int)
            or model.hidden_dimension < 1):
        raise ValueError("model.hidden_dimension must be a positive integer")

    tensors = _region_evidence_head_state(model)
    state_dict = {}
    encoder_device = next(model.encoder.parameters()).device
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or tensor.device != encoder_device or tensor.dtype != torch.float32:
            raise ValueError(f"region evidence head tensor {name!r} has an unsupported device or dtype")
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"cannot save nonfinite region evidence head weight {name!r}")
        state_dict[name] = tensor.detach().cpu().clone()

    if model.objective_mode == _FULL_EVIDENCE_OBJECTIVE:
        metadata = {
            "schema_version": REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION,
            "model_version": REGION_EVIDENCE_MODEL_VERSION,
            "hidden_dimension": model.hidden_dimension,
            "components": list(EVIDENCE_COMPONENTS),
            "states": list(EVIDENCE_STATES),
            "model_spec": model_spec,
        }
    elif model.feature_family == DINO_EVIDENCE_FEATURE_FAMILY:
        metadata = {
            "schema_version": DINO_PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION,
            "model_version": DINO_PARTIAL_REGION_EVIDENCE_MODEL_VERSION,
            "hidden_dimension": model.hidden_dimension,
            "components": list(EVIDENCE_COMPONENTS),
            "states": list(EVIDENCE_STATES),
            "model_spec": model_spec,
            "active_heads": list(model.active_heads),
            "objective_mode": model.objective_mode,
            "feature_family": model.feature_family,
            "feature_dimension": model.feature_dimension,
        }
    else:
        metadata = {
            "schema_version": PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION,
            "model_version": PARTIAL_REGION_EVIDENCE_MODEL_VERSION,
            "hidden_dimension": model.hidden_dimension,
            "components": list(EVIDENCE_COMPONENTS),
            "states": list(EVIDENCE_STATES),
            "model_spec": model_spec,
            "active_heads": list(model.active_heads),
            "objective_mode": model.objective_mode,
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        try:
            torch.save({**metadata, "state_dict": state_dict}, handle)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return metadata


def load_region_evidence_checkpoint(
    path: Path,
    model: RegionFactorizedEvidence,
    expected_model_spec: dict,
) -> dict:
    """Validate a complete heads-only checkpoint before copying any parameter."""
    if not isinstance(model, RegionFactorizedEvidence):
        raise TypeError("model must be a RegionFactorizedEvidence")
    if not isinstance(expected_model_spec, dict) or not expected_model_spec:
        raise ValueError("expected_model_spec must be a nonempty mapping")
    _safe_metadata(expected_model_spec, "expected_model_spec")
    path = Path(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"region evidence checkpoint {path} cannot be safely loaded: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("region evidence checkpoint has an unsupported structure")
    schema_version = payload.get("schema_version")
    if schema_version == REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION:
        metadata_fields = (
            "schema_version", "model_version", "hidden_dimension", "components", "states", "model_spec",
        )
        expected_version = REGION_EVIDENCE_MODEL_VERSION
        if model.active_heads != _REGION_EVIDENCE_HEADS:
            raise ValueError("full region evidence checkpoint does not match the constructed model")
    elif schema_version == PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION:
        metadata_fields = (
            "schema_version", "model_version", "hidden_dimension", "components", "states", "model_spec",
            "active_heads", "objective_mode",
        )
        expected_version = PARTIAL_REGION_EVIDENCE_MODEL_VERSION
        if (model.active_heads != PARTIAL_EVIDENCE_HEADS
                or model.objective_mode != _PARTIAL_EVIDENCE_OBJECTIVE):
            raise ValueError("partial region evidence checkpoint does not match the constructed model")
        if model.feature_family != MIEWID_EVIDENCE_FEATURE_FAMILY:
            raise ValueError("partial region evidence checkpoint feature family does not match")
    elif schema_version == DINO_PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION:
        metadata_fields = (
            "schema_version", "model_version", "hidden_dimension", "components", "states", "model_spec",
            "active_heads", "objective_mode", "feature_family", "feature_dimension",
        )
        expected_version = DINO_PARTIAL_REGION_EVIDENCE_MODEL_VERSION
        if (model.active_heads != PARTIAL_EVIDENCE_HEADS
                or model.objective_mode != _PARTIAL_EVIDENCE_OBJECTIVE
                or model.feature_family != DINO_EVIDENCE_FEATURE_FAMILY):
            raise ValueError("DINO partial region evidence checkpoint feature family does not match")
    else:
        raise ValueError("region evidence checkpoint has an unsupported schema or model version")
    if set(payload) != set(metadata_fields) | {"state_dict"}:
        raise ValueError("region evidence checkpoint has an unsupported structure")
    metadata = {key: payload[key] for key in metadata_fields}
    _safe_metadata(metadata)
    if metadata["model_version"] != expected_version:
        raise ValueError("region evidence checkpoint has an unsupported schema or model version")
    if schema_version == PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION and (
            metadata["active_heads"] != list(model.active_heads)
            or metadata["objective_mode"] != model.objective_mode):
        raise ValueError("partial region evidence checkpoint active heads or objective do not match")
    if schema_version == DINO_PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION and (
            metadata["active_heads"] != list(model.active_heads)
            or metadata["objective_mode"] != model.objective_mode):
        raise ValueError("DINO partial region evidence checkpoint active heads or objective do not match")
    if (isinstance(metadata["hidden_dimension"], bool)
            or not isinstance(metadata["hidden_dimension"], int) or metadata["hidden_dimension"] < 1
            or metadata["hidden_dimension"] != model.hidden_dimension):
        raise ValueError("region evidence checkpoint hidden dimension does not match the model")
    if (metadata["components"] != list(EVIDENCE_COMPONENTS)
            or metadata["states"] != list(EVIDENCE_STATES)):
        raise ValueError("region evidence checkpoint components or states do not match")
    if schema_version == DINO_PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION and (
            metadata["feature_family"] != model.feature_family
            or isinstance(metadata["feature_dimension"], bool)
            or not isinstance(metadata["feature_dimension"], int)
            or metadata["feature_dimension"] != model.feature_dimension):
        raise ValueError("DINO partial region evidence checkpoint feature family or dimension does not match")
    if not isinstance(metadata["model_spec"], dict) or not metadata["model_spec"]:
        raise ValueError("region evidence checkpoint model_spec must be a nonempty mapping")
    if metadata["model_spec"] != expected_model_spec:
        raise ValueError("region evidence checkpoint upstream model specification does not match")

    target_tensors = _region_evidence_head_state(model)
    state_dict = payload["state_dict"]
    if not isinstance(state_dict, dict) or set(state_dict) != set(target_tensors):
        raise ValueError("region evidence checkpoint head tensor keys do not match")
    prepared = {}
    for name, tensor in state_dict.items():
        target = target_tensors[name]
        if (not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
                or tensor.device.type != "cpu" or tensor.dtype != torch.float32
                or tensor.shape != target.shape or target.dtype != torch.float32):
            raise ValueError(f"region evidence checkpoint tensor {name!r} has an incompatible shape or dtype")
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"region evidence checkpoint tensor {name!r} is not finite")
        prepared[name] = tensor.to(device=target.device)

    with torch.no_grad():
        for name, target in target_tensors.items():
            target.copy_(prepared[name])
    return metadata


def predict_head(model: LegacyStructureHead, features: torch.Tensor) -> dict[str, object]:
    """Return finite numeric estimates and viewpoint probabilities for feature pairs."""
    if not isinstance(model, LegacyStructureHead):
        raise TypeError("model must be a LegacyStructureHead")
    model.eval()
    with torch.inference_mode():
        outputs = model(features)
        probabilities = torch.softmax(outputs["viewpoint_logits"], dim=1)
    if (outputs["fractions"].shape != (len(features), 5)
            or probabilities.shape != (len(features), len(VIEW_CLASSES))):
        raise ValueError("prediction outputs have invalid shapes")
    if not torch.isfinite(outputs["fractions"]).all() or not torch.isfinite(probabilities).all():
        raise FloatingPointError("prediction outputs must be finite")
    return {
        "fractions": outputs["fractions"].cpu().numpy(),
        "viewpoint_probabilities": probabilities.cpu().numpy(),
    }


def auxiliary_factor_loss(
    logits: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor | None]:
    """Return per-field cross-entropy and the mean over fields with observations."""
    fields = set(AUXILIARY_CLASSES)
    if not isinstance(logits, dict) or set(logits) != fields:
        raise ValueError("logits must contain exactly the auxiliary fields")
    if not isinstance(labels, dict) or set(labels) != fields:
        raise ValueError("labels must contain exactly the auxiliary fields")
    if not isinstance(masks, dict) or set(masks) != fields:
        raise ValueError("masks must contain exactly the auxiliary fields")

    losses: dict[str, torch.Tensor | None] = {}
    supported_losses = []
    count = None
    for field, classes in AUXILIARY_CLASSES.items():
        scores, target, mask = logits[field], labels[field], masks[field]
        if (not isinstance(scores, torch.Tensor) or scores.ndim != 2
                or scores.shape[1] != len(classes) or not torch.is_floating_point(scores)):
            raise ValueError(f"logits[{field!r}] must be a floating Bx{len(classes)} tensor")
        if not torch.isfinite(scores).all():
            raise FloatingPointError(f"logits[{field!r}] must be finite")
        if count is None:
            count = scores.shape[0]
        if scores.shape[0] != count:
            raise ValueError("all auxiliary logits must have the same batch size")
        if (not isinstance(target, torch.Tensor) or target.dtype != torch.int64
                or target.shape != (count,)):
            raise ValueError(f"labels[{field!r}] must be an int64 vector of length {count}")
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.shape != (count,)):
            raise ValueError(f"masks[{field!r}] must be a boolean vector of length {count}")
        if target.device != scores.device or mask.device != scores.device:
            raise ValueError(f"logits, labels, and masks for {field!r} must share a device")

        supported = target[mask]
        if torch.any((supported < 0) | (supported >= len(classes))):
            raise ValueError(f"supported labels[{field!r}] are outside the source vocabulary")
        if len(supported):
            field_loss = F.cross_entropy(scores[mask], supported)
            losses[field] = field_loss
            supported_losses.append(field_loss)
        else:
            losses[field] = None

    if not supported_losses:
        raise ValueError("auxiliary factor loss requires at least one supported label")
    losses["total"] = torch.stack(supported_losses).mean()
    return losses


def make_evidence_targets(records: list[dict]) -> dict[str, torch.Tensor]:
    """Convert component annotations to categorical values and observation masks."""
    if not isinstance(records, list):
        raise ValueError("records must be a list")

    state_index = {state: index for index, state in enumerate(EVIDENCE_STATES)}
    values = torch.full((len(records), len(EVIDENCE_COMPONENTS)), -100, dtype=torch.int64)
    mask = torch.zeros((len(records), len(EVIDENCE_COMPONENTS)), dtype=torch.bool)
    expected_fields = set(EVIDENCE_COMPONENTS)
    for record_index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != expected_fields:
            raise ValueError(
                f"records[{record_index}] must contain exactly {EVIDENCE_COMPONENTS}"
            )
        for component_index, field in enumerate(EVIDENCE_COMPONENTS):
            state = record[field]
            if state is None:
                continue
            if not isinstance(state, str) or state not in state_index:
                raise ValueError(
                    f"records[{record_index}].{field} must be one of {EVIDENCE_STATES} or None"
                )
            values[record_index, component_index] = state_index[state]
            mask[record_index, component_index] = True

    return {"values": values, "mask": mask}


def evidence_component_loss(
    logits: torch.Tensor | dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    *, normalization_counts: torch.Tensor | None = None,
) -> dict[str, dict[str, torch.Tensor] | dict[str, int] | torch.Tensor]:
    """Return macro CE, or an additive chunk contribution using full-batch counts.

    A structured forward result also checks computation availability. Counts must
    cover the complete logical batch; sum chunk totals before one optimizer step.
    """
    structured = isinstance(logits, dict)
    available = None
    if structured:
        if set(logits) != {"logits", "available"}:
            raise ValueError("prediction must contain exactly logits and available")
        logits, available = logits["logits"], logits["available"]
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 3
            or logits.shape[1:] != (len(EVIDENCE_COMPONENTS), len(EVIDENCE_STATES))):
        raise ValueError(
            f"logits must have shape Nx{len(EVIDENCE_COMPONENTS)}x{len(EVIDENCE_STATES)}"
        )
    if not torch.is_floating_point(logits):
        raise ValueError("logits must be floating point")
    if structured and (
            not isinstance(available, torch.Tensor) or available.dtype != torch.bool
            or available.shape != logits.shape[:2] or available.device != logits.device):
        raise ValueError("prediction.available must be a boolean Nx6 tensor on the logits device")
    if not torch.isfinite(logits if available is None else logits[available]).all():
        raise FloatingPointError("logits must be finite")
    if not isinstance(targets, dict) or set(targets) != {"values", "mask"}:
        raise ValueError("targets must contain exactly values and mask")

    values, mask = targets["values"], targets["mask"]
    expected_shape = (logits.shape[0], len(EVIDENCE_COMPONENTS))
    if not isinstance(values, torch.Tensor) or values.shape != expected_shape or values.dtype != torch.int64:
        raise ValueError(f"targets.values must be int64 with shape {expected_shape}")
    if not isinstance(mask, torch.Tensor) or mask.shape != expected_shape or mask.dtype != torch.bool:
        raise ValueError(f"targets.mask must be boolean with shape {expected_shape}")
    if values.device != logits.device or mask.device != logits.device:
        raise ValueError("logits, target values, and target mask must share a device")
    if available is not None and torch.any(mask & ~available):
        raise ValueError("observed targets require computed logits; an assessed region is missing")

    counts_tensor = mask.sum(dim=0)
    denominators = counts_tensor if normalization_counts is None else normalization_counts
    if (not isinstance(denominators, torch.Tensor) or denominators.dtype != torch.int64
            or denominators.shape != (len(EVIDENCE_COMPONENTS),)
            or denominators.device != logits.device):
        raise ValueError("normalization_counts must be an int64 length-six tensor on the logits device")
    if torch.any(denominators < counts_tensor):
        raise ValueError("normalization_counts cannot be smaller than chunk observation counts")
    unsupported = [
        field for index, field in enumerate(EVIDENCE_COMPONENTS)
        if denominators[index].item() == 0
    ]
    if unsupported:
        raise ValueError(
            "evidence loss requires observations for all components; unsupported components: "
            + ", ".join(unsupported)
        )

    components = {}
    counts = {}
    for index, field in enumerate(EVIDENCE_COMPONENTS):
        selected_values = values[mask[:, index], index]
        if torch.any((selected_values < 0) | (selected_values >= len(EVIDENCE_STATES))):
            raise ValueError(f"selected targets for {field!r} are outside EVIDENCE_STATES")
        selected_logits = logits[mask[:, index], index, :]
        components[field] = F.cross_entropy(selected_logits, selected_values, reduction="sum") / denominators[index]
        counts[field] = int(counts_tensor[index].item())

    return {
        "components": components,
        "counts": counts,
        "total": torch.stack(tuple(components.values())).mean(),
    }


def partial_evidence_loss(
    prediction: torch.Tensor | dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    *, normalization_counts: torch.Tensor | None = None,
) -> dict[str, dict[str, torch.Tensor] | dict[str, int] | torch.Tensor]:
    """Return equal means for pooled visibility, detail, and same-side heads."""
    structured = isinstance(prediction, dict)
    available = None
    if structured:
        if set(prediction) != {"logits", "available"}:
            raise ValueError("prediction must contain exactly logits and available")
        available = prediction["available"]
        logits = prediction["logits"]
    else:
        logits = prediction
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 3
            or logits.shape[1:] != (len(EVIDENCE_COMPONENTS), len(EVIDENCE_STATES))):
        raise ValueError(
            f"logits must have shape Nx{len(EVIDENCE_COMPONENTS)}x{len(EVIDENCE_STATES)}"
        )
    if not torch.is_floating_point(logits):
        raise ValueError("logits must be floating point")
    if structured and (
            not isinstance(available, torch.Tensor) or available.dtype != torch.bool
            or available.shape != logits.shape[:2] or available.device != logits.device):
        raise ValueError("prediction.available must be a boolean Nx6 tensor on the logits device")
    checked_logits = logits[:, :5] if available is None else logits[:, :5][available[:, :5]]
    if not torch.isfinite(checked_logits).all():
        raise FloatingPointError("active evidence logits must be finite")
    if not isinstance(targets, dict) or set(targets) != {"values", "mask"}:
        raise ValueError("targets must contain exactly values and mask")

    values, mask = targets["values"], targets["mask"]
    expected_shape = (logits.shape[0], len(EVIDENCE_COMPONENTS))
    if not isinstance(values, torch.Tensor) or values.shape != expected_shape or values.dtype != torch.int64:
        raise ValueError(f"targets.values must be int64 with shape {expected_shape}")
    if not isinstance(mask, torch.Tensor) or mask.shape != expected_shape or mask.dtype != torch.bool:
        raise ValueError(f"targets.mask must be boolean with shape {expected_shape}")
    if values.device != logits.device or mask.device != logits.device:
        raise ValueError("logits, target values, and target mask must share a device")
    if available is not None and torch.any(mask[:, :5] & ~available[:, :5]):
        raise ValueError("observed active targets require computed logits; an assessed region is missing")

    task_counts = torch.stack((
        mask[:, 0].sum() + mask[:, 2].sum(),
        mask[:, 1].sum() + mask[:, 3].sum(),
        mask[:, 4].sum(),
    ))
    denominators = task_counts if normalization_counts is None else normalization_counts
    if (not isinstance(denominators, torch.Tensor) or denominators.dtype != torch.int64
            or denominators.shape != (len(PARTIAL_EVIDENCE_HEADS),)
            or denominators.device != logits.device):
        raise ValueError("normalization_counts must be an int64 length-three tensor on the logits device")
    if torch.any(denominators < task_counts):
        raise ValueError("normalization_counts cannot be smaller than chunk observation counts")
    unsupported = [head for index, head in enumerate(PARTIAL_EVIDENCE_HEADS)
                   if denominators[index].item() == 0]
    if unsupported:
        raise ValueError(
            "partial evidence loss requires observations for all active heads; unsupported heads: "
            + ", ".join(unsupported)
        )

    components = {}
    counts = {}
    for index, (head, slots) in enumerate(zip(PARTIAL_EVIDENCE_HEADS, ((0, 2), (1, 3), (4,)))):
        selected_mask = mask[:, slots]
        selected_values = values[:, slots][selected_mask]
        if torch.any((selected_values < 0) | (selected_values >= len(EVIDENCE_STATES))):
            raise ValueError(f"selected targets for {head!r} are outside EVIDENCE_STATES")
        selected_logits = logits[:, slots, :][selected_mask]
        components[head] = (
            F.cross_entropy(selected_logits, selected_values, reduction="sum") / denominators[index]
        )
        counts[head] = int(task_counts[index].item())

    return {
        "components": components,
        "counts": counts,
        "total": torch.stack(tuple(components.values())).mean(),
    }


def check_evidence_development(data: dict) -> dict:
    """Exercise real source targets with synthetic logits, without an encoder or fit."""
    from .data.evidence import SOURCE_COMPONENT_PROTOCOL

    if data["protocol"] != SOURCE_COMPONENT_PROTOCOL:
        raise ValueError("unsupported source component development protocol")
    samples, audit = data["samples"], data["audit"]
    pixel_counts = {"native_image_occurrences": 0, "native_region_occurrences": 0}
    for sample in samples:
        for side, binding in sample["input_bindings"].items():
            for key, expected, counter in (
                ("images", binding["native_input"], "native_image_occurrences"),
                ("region_images", binding["region_input"], "native_region_occurrences"),
            ):
                image = sample[key][side]
                digest_key = "crop_rgb_sha256" if key == "images" else "native_patch_rgb_sha256"
                if expected is None:
                    if image is not None:
                        raise ValueError("unbound pixels in source development sample")
                else:
                    if key == "images":
                        x0, y0, x1, y1 = expected["bbox_xyxy_exclusive"]
                        size = [x1 - x0, y1 - y0]
                    else:
                        size = expected["native_patch_size"]
                    if (image is None or image.mode != "RGB" or list(image.size) != size
                            or hashlib.sha256(image.tobytes()).hexdigest() != expected[digest_key]):
                        raise ValueError("development input pixels differ from the source-bound region")
                    pixel_counts[counter] += 1
    targets = make_evidence_targets([sample["targets"] for sample in samples])
    logits = torch.zeros((len(samples), len(EVIDENCE_COMPONENTS), len(EVIDENCE_STATES)), requires_grad=True)
    terms = evidence_component_loss(logits, targets)
    terms["total"].backward()
    gradient_size = logits.grad.abs().sum(dim=-1)
    mask, values = targets["mask"], targets["values"]
    if torch.any(gradient_size[~mask] != 0) or torch.any(gradient_size[mask] == 0):
        raise RuntimeError("source component mask and loss gradients disagree")
    unknown = mask & (values == EVIDENCE_STATES.index("UNKNOWN"))
    implementation = {**audit["implementation_sha256"],
                      "src/pferi/evidence.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return {
        "schema_version": "pferi.evidence_development_check.1", "protocol": data["protocol"],
        "pipeline_version": data["protocol"],
        "status": "DATA_TARGET_LOSS_CHAIN_PASSED", "generated_at_utc": audit["generated_at_utc"],
        "git_commit": audit["git_commit"], "inputs": audit["inputs"],
        "input_manifest_sha256": audit["input_manifest_sha256"], "config_sha256": audit["config_sha256"],
        "implementation_sha256": implementation,
        "sample_count": len(samples),
        "pixel_checks": pixel_counts,
        "component_counts": terms["counts"],
        "component_state_counts": {field: {
            state: int((mask[:, index] & (values[:, index] == state_index)).sum())
            for state_index, state in enumerate(EVIDENCE_STATES)}
            for index, field in enumerate(EVIDENCE_COMPONENTS)},
        "synthetic_logit_loss": {"total": float(terms["total"].detach()),
                                 "components": {field: float(value.detach()) for field, value in terms["components"].items()}},
        "gradient_checks": {"observed_positions": int(mask.sum()), "excluded_positions": int((~mask).sum()),
                            "observed_unknown_positions": int(unknown.sum()),
                            "observed_unknown_nonzero_gradients": int((gradient_size[unknown] > 0).sum()),
                            "excluded_nonzero_gradients": int((gradient_size[~mask] != 0).sum())},
        "samples": [{key: value for key, value in sample.items() if key not in {"images", "region_images"}}
                    for sample in samples],
        "historical_config_drift": [item for cohort in audit["cohorts"] for item in cohort.get("historical_config_drift", [])],
        "post_export_supplements": audit["post_export_supplements"],
        "execution": {"encoder_loads": 0, "optimizer_steps": 0, "tensor_source": "SYNTHETIC_ZERO_LOGITS"},
        "training_run_admitted": False, "independent_references_created": False,
        "remaining_full_E_requirements": ["Localization objective and validity on predicted regions.",
            "Final encoder/detail input contract and user-local runtime verification.",
            "Independent role/state support, matched M-risk controls and E experiment budget."],
        "interpretation": "Executable source development supervision and categorical loss; synthetic logits do not measure learned E performance.",
    }


def _auxiliary_trainable_parameters(model: ImageFactorAuxiliaryEncoder) -> dict[str, nn.Parameter]:
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}


def save_auxiliary_checkpoint(
    model: ImageFactorAuxiliaryEncoder,
    folder: Path,
    model_spec: dict,
) -> dict:
    """Save only trainable auxiliary weights and metadata without replacing files."""
    if not isinstance(model, ImageFactorAuxiliaryEncoder):
        raise TypeError("model must be an ImageFactorAuxiliaryEncoder")
    if not isinstance(model_spec, dict):
        raise ValueError("model_spec must be a mapping")
    _safe_metadata(model_spec, "model_spec")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensor_path = folder / "checkpoint.safetensors"
    metadata_path = folder / "checkpoint.json"
    if any(path.exists() or path.is_symlink() for path in (tensor_path, metadata_path)):
        raise FileExistsError(f"auxiliary checkpoint already exists in {folder}")

    tensors = {}
    for name, parameter in _auxiliary_trainable_parameters(model).items():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(f"cannot save nonfinite trainable parameter {name!r}")
        tensors[name] = parameter.detach().cpu().contiguous()
    if not tensors:
        raise ValueError("auxiliary checkpoint requires trainable parameters")

    try:
        from safetensors.torch import save
    except ImportError as error:
        raise RuntimeError("saving an auxiliary checkpoint requires safetensors") from error

    from .io import _atomic_write_json

    trainable_names = list(tensors)
    metadata = {
        "schema_version": AUXILIARY_CHECKPOINT_SCHEMA_VERSION,
        "model_version": AUXILIARY_MODEL_VERSION,
        "role": AUXILIARY_MODEL_ROLE,
        "classes": {field: list(classes) for field, classes in AUXILIARY_CLASSES.items()},
        "model_spec": model_spec,
        "trainable_names": trainable_names,
    }
    tensor_bytes = save(tensors)
    metadata["tensor_sha256"] = hashlib.sha256(tensor_bytes).hexdigest()
    with tensor_path.open("xb") as handle:
        handle.write(tensor_bytes)
    _atomic_write_json(metadata, metadata_path)
    return metadata


def load_auxiliary_checkpoint(
    model: ImageFactorAuxiliaryEncoder,
    folder: Path,
    expected_model_spec: dict,
) -> dict:
    """Overlay a verified auxiliary checkpoint onto an initialized model."""
    if not isinstance(model, ImageFactorAuxiliaryEncoder):
        raise TypeError("model must be an ImageFactorAuxiliaryEncoder")
    if not isinstance(expected_model_spec, dict):
        raise ValueError("expected_model_spec must be a mapping")
    _safe_metadata(expected_model_spec, "expected_model_spec")

    folder = Path(folder)
    tensor_path = folder / "checkpoint.safetensors"
    metadata_path = folder / "checkpoint.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"auxiliary checkpoint metadata cannot be read: {error}") from error
    required_metadata = {
        "schema_version", "model_version", "role", "classes", "model_spec",
        "trainable_names", "tensor_sha256",
    }
    if not isinstance(metadata, dict) or set(metadata) != required_metadata:
        raise ValueError("auxiliary checkpoint metadata has an unsupported structure")
    _safe_metadata(metadata)
    if (metadata["schema_version"] != AUXILIARY_CHECKPOINT_SCHEMA_VERSION
            or metadata["model_version"] != AUXILIARY_MODEL_VERSION
            or metadata["role"] != AUXILIARY_MODEL_ROLE):
        raise ValueError("auxiliary checkpoint has an unsupported schema, model version, or role")
    if metadata["classes"] != {field: list(classes) for field, classes in AUXILIARY_CLASSES.items()}:
        raise ValueError("auxiliary checkpoint source classes do not match")
    if metadata["model_spec"] != expected_model_spec:
        raise ValueError("auxiliary checkpoint backbone specification does not match")

    parameters = _auxiliary_trainable_parameters(model)
    names = metadata["trainable_names"]
    if (not isinstance(names, list) or not all(isinstance(name, str) for name in names)
            or names != list(parameters)):
        raise ValueError("auxiliary checkpoint trainable parameter names do not match")
    try:
        tensor_bytes = tensor_path.read_bytes()
    except OSError as error:
        raise ValueError(f"auxiliary checkpoint tensors cannot be read: {error}") from error
    if metadata["tensor_sha256"] != hashlib.sha256(tensor_bytes).hexdigest():
        raise ValueError("auxiliary checkpoint tensor hash does not match")
    try:
        from safetensors.torch import load_file
        tensors = load_file(str(tensor_path), device="cpu")
    except ImportError as error:
        raise RuntimeError("loading an auxiliary checkpoint requires safetensors") from error
    except Exception as error:
        raise ValueError(f"auxiliary checkpoint tensors cannot be safely loaded: {error}") from error
    if set(tensors) != set(parameters):
        raise ValueError("auxiliary checkpoint tensor names do not match trainable parameters")
    for name, parameter in parameters.items():
        tensor = tensors[name]
        if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
            raise ValueError(f"auxiliary checkpoint tensor {name!r} has an incompatible shape or dtype")
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"auxiliary checkpoint tensor {name!r} is not finite")

    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(tensors[name].to(device=parameter.device))
    return metadata
