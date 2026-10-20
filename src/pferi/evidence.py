"""Trainable legacy structural-rating head and its safe checkpoint format."""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data.legacy import NUMERIC_FIELDS


VIEW_CLASSES = ("incompatible", "partial", "compatible")
CHECKPOINT_SCHEMA_VERSION = "pferi.legacy_structure_head.checkpoint.1"
MODEL_VERSION = "pferi.legacy_structure_head.1"
_ASSESSORS = ("annotator_a", "annotator_b")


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
