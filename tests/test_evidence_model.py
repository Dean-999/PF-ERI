import math
import time

import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")

from pferi.data.legacy import NUMERIC_FIELDS
from pferi.evidence import (
    CHECKPOINT_SCHEMA_VERSION,
    VIEW_CLASSES,
    LegacyStructureHead,
    fit_head,
    load_checkpoint,
    loss_terms,
    make_targets,
    predict_head,
    save_checkpoint,
)


def _response(values, viewpoint, *, technical="no"):
    if not isinstance(values, list):
        values = [values] * len(NUMERIC_FIELDS)
    values = ["" if value is None else str(value) for value in values]
    return {
        **dict(zip(NUMERIC_FIELDS, values)),
        "viewpoint_compatibility_class": viewpoint,
        "technical_problem_flag": technical,
    }


def _pair(annotator_a, annotator_b, index=0):
    return {
        "annotation_packet_id": f"packet_{index}",
        "raw_annotations": {"annotator_a": annotator_a, "annotator_b": annotator_b},
    }


def test_make_targets_keeps_assessors_zero_missing_technical_and_unknown_separate():
    targets = make_targets([
        _pair(
            _response(0.0, "compatible"),
            _response(["0.1", "", "0.3", "0.4", "0.5"], "unknown"),
        ),
        _pair(
            None,
            _response(["NaN"] * len(NUMERIC_FIELDS), "partial", technical="yes"),
            1,
        ),
        _pair(
            _response(["0.2", "", "0.4", "0.6", "0.8"], "partial"),
            _response("0.7", ""),
            2,
        ),
    ])

    assert targets["numeric_values"].shape == (3, 2, 5)
    assert targets["numeric_mask"].dtype == torch.bool
    assert targets["numeric_values"][0, 0, 0].item() == 0.0
    assert targets["numeric_mask"][0, 0].all()
    assert targets["viewpoint_values"][0, 0].item() == VIEW_CLASSES.index("compatible")
    assert targets["viewpoint_mask"][0, 0]
    assert not targets["viewpoint_mask"][0, 1]  # explicit unknown
    assert not targets["numeric_mask"][0, 1, 1]  # an individual blank field
    assert targets["numeric_mask"][0, 1, [0, 2, 3, 4]].all()
    assert not targets["numeric_mask"][1].any()  # missing and technical response
    assert not targets["viewpoint_mask"][1].any()
    assert not targets["numeric_mask"][2, 0, 1]
    assert targets["numeric_mask"][2, 0, [0, 2, 3, 4]].all()
    assert targets["viewpoint_mask"][2, 0]
    assert not targets["viewpoint_mask"][2, 1]


def test_loss_averages_within_pair_then_across_supported_pairs():
    fractions = torch.zeros((2, 5), dtype=torch.float32, requires_grad=True)
    logits = torch.tensor([
        [math.log(3), 0.0, 0.0],
        [0.0, math.log(3), 0.0],
    ], dtype=torch.float32, requires_grad=True)
    numeric_values = torch.zeros((2, 2, 5), dtype=torch.float32)
    numeric_mask = torch.zeros((2, 2, 5), dtype=torch.bool)
    numeric_values[0, 0, 0] = 0.4
    numeric_mask[0, 0, 0] = True
    numeric_values[1, 1, :3] = 0.6
    numeric_mask[1, 1, :3] = True
    viewpoint_values = torch.tensor([[0, 99], [1, 1]], dtype=torch.int64)
    viewpoint_mask = torch.tensor([[True, False], [True, True]])

    terms = loss_terms(
        {"fractions": fractions, "viewpoint_logits": logits},
        {
            "numeric_values": numeric_values,
            "numeric_mask": numeric_mask,
            "viewpoint_values": viewpoint_values,
            "viewpoint_mask": viewpoint_mask,
        },
    )

    assert terms["continuous"].item() == pytest.approx(0.5)
    assert terms["categorical"].item() == pytest.approx(math.log(5 / 3))
    assert terms["total"].item() == pytest.approx(0.5 + math.log(5 / 3))


def test_fully_masked_invalid_placeholders_make_a_finite_differentiable_zero():
    fractions = torch.full((1, 5), 0.5, requires_grad=True)
    logits = torch.zeros((1, 3), requires_grad=True)
    terms = loss_terms(
        {"fractions": fractions, "viewpoint_logits": logits},
        {
            "numeric_values": torch.full((1, 2, 5), float("nan")),
            "numeric_mask": torch.zeros((1, 2, 5), dtype=torch.bool),
            "viewpoint_values": torch.full((1, 2), 999, dtype=torch.int64),
            "viewpoint_mask": torch.zeros((1, 2), dtype=torch.bool),
        },
    )

    assert all(torch.isfinite(term) and term.item() == 0 for term in terms.values())
    terms["total"].backward()
    assert torch.isfinite(fractions.grad).all() and torch.count_nonzero(fractions.grad) == 0
    assert torch.isfinite(logits.grad).all() and torch.count_nonzero(logits.grad) == 0


def test_head_is_swap_equivariant_and_has_frozen_parameter_count():
    model = LegacyStructureHead(2152)
    features = torch.randn((3, 2, 2152), generator=torch.Generator().manual_seed(23))
    normal = model(features)
    swapped = model(features.flip(1))

    assert sum(parameter.numel() for parameter in model.parameters()) == 21526
    torch.testing.assert_close(normal["fractions"][:, [1, 0, 3, 2, 4]], swapped["fractions"])
    torch.testing.assert_close(normal["viewpoint_logits"], swapped["viewpoint_logits"])


def _training_data():
    features = torch.randn((8, 2, 4), generator=torch.Generator().manual_seed(41))
    numeric_values = torch.full((8, 2, 5), 0.85, dtype=torch.float32)
    numeric_mask = torch.ones((8, 2, 5), dtype=torch.bool)
    viewpoint_values = torch.full((8, 2), 2, dtype=torch.int64)
    viewpoint_mask = torch.ones((8, 2), dtype=torch.bool)
    return features, {
        "numeric_values": numeric_values,
        "numeric_mask": numeric_mask,
        "viewpoint_values": viewpoint_values,
        "viewpoint_mask": viewpoint_mask,
    }


def test_fit_is_deterministic_changes_weights_and_preserves_outer_rng():
    features, targets = _training_data()
    seed = 1701
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        initial = LegacyStructureHead(4).state_dict()
    initial = {name: tensor.clone() for name, tensor in initial.items()}
    torch.random.default_generator.manual_seed(883)
    outer_rng = torch.random.get_rng_state().clone()

    first, first_history = fit_head(
        features, targets, seed=seed, epochs=2, batch_size=4,
        learning_rate=0.01, weight_decay=0.0,
    )
    assert torch.equal(torch.random.get_rng_state(), outer_rng)
    second, second_history = fit_head(
        features, targets, seed=seed, epochs=2, batch_size=4,
        learning_rate=0.01, weight_decay=0.0,
    )

    assert first_history == second_history and len(first_history) == 2
    assert all(torch.equal(first.state_dict()[name], second.state_dict()[name]) for name in initial)
    assert any(not torch.equal(first.state_dict()[name], initial[name]) for name in initial)
    assert torch.equal(torch.random.get_rng_state(), outer_rng)


def test_fit_rejects_targetless_data_and_expired_budget():
    features, targets = _training_data()
    targets["numeric_mask"].zero_()
    targets["viewpoint_mask"].zero_()
    with pytest.raises(ValueError, match="at least one observed target"):
        fit_head(
            features, targets, seed=1, epochs=1, batch_size=4,
            learning_rate=0.001, weight_decay=0.01,
        )

    targets["numeric_mask"].fill_(True)
    with pytest.raises(TimeoutError, match="wall-time budget"):
        fit_head(
            features, targets, seed=1, epochs=1, batch_size=4,
            learning_rate=0.001, weight_decay=0.01, deadline=time.monotonic() - 1,
        )


def test_checkpoint_roundtrip_is_safe_non_overwriting_and_predicts(tmp_path):
    model = LegacyStructureHead(4)
    features = torch.randn((2, 2, 4), generator=torch.Generator().manual_seed(53))
    expected = predict_head(model, features)
    path = tmp_path / "head.pt"
    metadata = {"condition": "LEGACY_ENHANCED_FULL_FRAME", "features": ["miewid", 4]}
    save_checkpoint(path, model, metadata)
    loaded, loaded_metadata = load_checkpoint(path)
    actual = predict_head(loaded, features)

    assert loaded_metadata == metadata
    np.testing.assert_array_equal(actual["fractions"], expected["fractions"])
    np.testing.assert_array_equal(actual["viewpoint_probabilities"], expected["viewpoint_probabilities"])
    assert actual["fractions"].shape == (2, 5)
    assert actual["viewpoint_probabilities"].shape == (2, 3)
    np.testing.assert_allclose(actual["viewpoint_probabilities"].sum(axis=1), 1.0)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, metadata)


def test_checkpoint_rejects_corruption_and_wrong_version(tmp_path):
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="cannot be safely loaded"):
        load_checkpoint(corrupt)

    wrong_version = tmp_path / "wrong-version.pt"
    torch.save({
        "schema_version": f"{CHECKPOINT_SCHEMA_VERSION}.unsupported",
        "model_version": "pferi.legacy_structure_head.1",
        "feature_dimension": 4,
        "state_dict": {},
        "metadata": {},
    }, wrong_version)
    with pytest.raises(ValueError, match="unsupported schema or model version"):
        load_checkpoint(wrong_version)
