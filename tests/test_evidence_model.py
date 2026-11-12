import hashlib
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="optional matcher runtime required for synthetic tensor checks")
import pferi.evidence as evidence_module

from pferi.data.legacy import NUMERIC_FIELDS, VIEW_FIELDS
from pferi.evidence import (
    AUXILIARY_CLASSES,
    AUXILIARY_MODEL_ROLE,
    CHECKPOINT_SCHEMA_VERSION,
    DINO_EVIDENCE_FEATURE_FAMILY,
    DINO_PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION,
    DINO_PARTIAL_REGION_EVIDENCE_MODEL_VERSION,
    EVIDENCE_COMPONENTS,
    EVIDENCE_STATES,
    PARTIAL_EVIDENCE_HEADS,
    VIEW_CLASSES,
    ImageFactorAuxiliaryEncoder,
    FrozenDinoEvidenceEncoder,
    LegacyStructureHead,
    QueryFeatureFusion,
    RegionFactorizedEvidence,
    auxiliary_factor_loss,
    encode_evidence_samples,
    evidence_component_loss,
    fit_head,
    fit_region_evidence,
    load_auxiliary_checkpoint,
    load_checkpoint,
    load_region_evidence_checkpoint,
    loss_terms,
    dinov2_evidence_processor,
    make_evidence_targets,
    make_targets,
    partial_evidence_loss,
    predict_head,
    save_auxiliary_checkpoint,
    save_checkpoint,
    save_region_evidence_checkpoint,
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


def test_make_evidence_targets_preserves_unknown_and_excluded_values():
    records = [
        dict(zip(EVIDENCE_COMPONENTS, ("YES", "UNKNOWN", None, "NO", "YES", "UNKNOWN"))),
        dict.fromkeys(EVIDENCE_COMPONENTS),
    ]

    targets = make_evidence_targets(records)

    assert EVIDENCE_COMPONENTS == (
        "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
    )
    assert EVIDENCE_STATES == ("YES", "NO", "UNKNOWN")
    assert targets["values"].dtype == torch.int64
    assert targets["mask"].dtype == torch.bool
    assert targets["values"].device.type == targets["mask"].device.type == "cpu"
    assert targets["values"].tolist() == [[0, 2, -100, 1, 0, 2], [-100] * 6]
    assert targets["mask"].tolist() == [
        [True, True, False, True, True, True], [False] * 6,
    ]


def test_evidence_component_loss_macro_averages_fields_and_masks_gradients():
    records = [
        dict(zip(EVIDENCE_COMPONENTS, ("YES", "UNKNOWN", "YES", None, "NO", "UNKNOWN"))),
        dict(zip(EVIDENCE_COMPONENTS, ("YES", None, "UNKNOWN", "NO", None, None))),
        dict(zip(EVIDENCE_COMPONENTS, (None, "NO", None, "YES", "UNKNOWN", None))),
        dict(zip(EVIDENCE_COMPONENTS, (None, None, "YES", None, None, None))),
    ]
    targets = make_evidence_targets(records)
    logits = torch.randn((4, 6, 3), generator=torch.Generator().manual_seed(73), requires_grad=True)

    terms = evidence_component_loss(logits, targets)
    expected_components = {
        field: torch.nn.functional.cross_entropy(
            logits[targets["mask"][:, index], index, :],
            targets["values"][targets["mask"][:, index], index],
        )
        for index, field in enumerate(EVIDENCE_COMPONENTS)
    }

    assert terms["counts"] == dict(zip(EVIDENCE_COMPONENTS, (2, 2, 3, 2, 2, 1)))
    for field in EVIDENCE_COMPONENTS:
        torch.testing.assert_close(terms["components"][field], expected_components[field])
    torch.testing.assert_close(terms["total"], torch.stack(tuple(expected_components.values())).mean())
    assert terms["total"].item() != pytest.approx(
        torch.nn.functional.cross_entropy(
            logits[targets["mask"]], targets["values"][targets["mask"]],
        ).item()
    )

    terms["total"].backward()
    assert logits.grad[0, 1].abs().sum().item() > 0  # UNKNOWN is an observed class.
    assert torch.count_nonzero(logits.grad[~targets["mask"]]) == 0


def test_evidence_component_loss_is_invariant_to_swapping_image_sides():
    records = [
        dict(zip(EVIDENCE_COMPONENTS, ("YES", "NO", "UNKNOWN", "YES", "NO", "UNKNOWN"))),
        dict(zip(EVIDENCE_COMPONENTS, ("UNKNOWN", "YES", "YES", "NO", "YES", "NO"))),
    ]
    targets = make_evidence_targets(records)
    logits = torch.randn((2, 6, 3), generator=torch.Generator().manual_seed(79))
    permutation = torch.tensor((2, 3, 0, 1, 4, 5))

    actual = evidence_component_loss(logits, targets)["total"]
    swapped = evidence_component_loss(
        logits[:, permutation],
        {"values": targets["values"][:, permutation], "mask": targets["mask"][:, permutation]},
    )["total"]

    torch.testing.assert_close(actual, swapped)


def test_evidence_targets_and_loss_reject_invalid_boundary_values():
    record = dict.fromkeys(EVIDENCE_COMPONENTS, "YES")
    with pytest.raises(ValueError, match="records must be a list"):
        make_evidence_targets((record,))
    with pytest.raises(ValueError, match="exactly"):
        make_evidence_targets([{**record, "extra": "NO"}])
    with pytest.raises(ValueError, match="UNKNOWN"):
        make_evidence_targets([{**record, "same_side": "unknown"}])

    logits = torch.zeros((1, 6, 3))
    targets = make_evidence_targets([record])
    with pytest.raises(ValueError, match="exactly values and mask"):
        evidence_component_loss(logits, {**targets, "extra": torch.zeros(1)})
    with pytest.raises(ValueError, match="logits must have shape"):
        evidence_component_loss(torch.zeros((1, 6, 2)), targets)
    with pytest.raises(ValueError, match="floating point"):
        evidence_component_loss(torch.zeros((1, 6, 3), dtype=torch.int64), targets)
    with pytest.raises(FloatingPointError, match="logits must be finite"):
        evidence_component_loss(torch.full((1, 6, 3), float("nan")), targets)
    with pytest.raises(ValueError, match="targets.values must be int64"):
        evidence_component_loss(logits, {**targets, "values": targets["values"].float()})
    with pytest.raises(ValueError, match="targets.mask must be boolean"):
        evidence_component_loss(logits, {**targets, "mask": targets["mask"].to(torch.int64)})
    with pytest.raises(ValueError, match="share a device"):
        evidence_component_loss(logits, {
            "values": torch.empty((1, 6), dtype=torch.int64, device="meta"),
            "mask": torch.empty((1, 6), dtype=torch.bool, device="meta"),
        })

    bad_values = targets["values"].clone()
    bad_values[0, 0] = len(EVIDENCE_STATES)
    with pytest.raises(ValueError, match="visibility_a.*outside"):
        evidence_component_loss(logits, {**targets, "values": bad_values})


def test_evidence_component_loss_names_each_unsupported_component():
    targets = make_evidence_targets([dict.fromkeys(EVIDENCE_COMPONENTS)])

    with pytest.raises(ValueError, match="unsupported components: visibility_a, detail_a"):
        evidence_component_loss(torch.zeros((1, 6, 3)), targets)

    targets = make_evidence_targets([dict.fromkeys(EVIDENCE_COMPONENTS, "YES")])
    targets["mask"][:, EVIDENCE_COMPONENTS.index("common_extent")] = False
    with pytest.raises(ValueError, match="unsupported components: common_extent"):
        evidence_component_loss(torch.zeros((1, 6, 3)), targets)


def _region_model(seed=101):
    from PIL import Image

    class SyntheticEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.project = torch.nn.Linear(3, 2152)
            self.bn = torch.nn.BatchNorm1d(2152)
            self.dropout = torch.nn.Dropout(0.5)

        def forward(self, pixels):
            return self.dropout(self.bn(self.project(pixels.mean(dim=(2, 3)))))

    delivered = []

    def processor(image):
        delivered.append(np.asarray(image).copy())
        return torch.tensor(np.asarray(image.resize((5, 4), Image.Resampling.BILINEAR)).copy(),
                            dtype=torch.float32).permute(2, 0, 1) / 255

    torch.manual_seed(seed)
    model = RegionFactorizedEvidence((processor, SyntheticEncoder()), hidden_dimension=7)
    return model, delivered


def _region_sample(offset=0, regions=([0.19, 0.21, 0.72, 0.89], [0.0, 0.1, 1.0, 0.8])):
    from PIL import Image

    pixels = np.arange(9 * 13 * 3).reshape(9, 13, 3)
    return {
        "images": {"a": Image.fromarray(((pixels + offset) % 256).astype(np.uint8)),
                   "b": Image.fromarray(((pixels[:, ::-1] + 43 + offset) % 256).astype(np.uint8))},
        "regions": dict(zip(("a", "b"), regions)),
    }


def _region_training_samples():
    records = [
        dict.fromkeys(EVIDENCE_COMPONENTS, "UNKNOWN"),
        dict(zip(EVIDENCE_COMPONENTS, ("UNKNOWN", None, "UNKNOWN", None, "UNKNOWN", None))),
    ]
    samples = [_region_sample(), _region_sample(21, (None, None))]
    return [{**sample, "targets": target} for sample, target in zip(samples, records)]


def test_region_forward_delivers_exact_native_pixels_and_keeps_encoder_frozen():
    sample = _region_sample()
    model, delivered = _region_model()
    model.train()
    assert model.training and not model.encoder.training
    encoder_before = {key: value.clone() for key, value in model.encoder.state_dict().items()}
    prediction = model([sample])
    assert prediction["logits"].shape == (1, 6, 3)
    assert prediction["available"].all()
    for index, side in enumerate(("a", "b")):
        image = sample["images"][side]
        x0, y0, x1, y1 = sample["regions"][side]
        expected = np.asarray(image)[math.floor(y0 * image.height):math.ceil(y1 * image.height),
                                     math.floor(x0 * image.width):math.ceil(x1 * image.width)]
        np.testing.assert_array_equal(delivered[index], np.asarray(image))
        np.testing.assert_array_equal(delivered[index + 2], expected)
    targets = make_evidence_targets([dict.fromkeys(EVIDENCE_COMPONENTS, "UNKNOWN")])
    evidence_component_loss(prediction, targets)["total"].backward()
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.encoder.parameters())
    for name, head in (("visibility", model.visibility), ("detail", model.detail),
                       ("same_side", model.same_side), ("common_extent", model.common_extent)):
        assert sum(parameter.grad.abs().sum().item() for parameter in head.parameters()) > 0, name
        assert all(torch.isfinite(parameter.grad).all() for parameter in head.parameters())
    for key, value in model.encoder.state_dict().items():
        torch.testing.assert_close(value, encoder_before[key], rtol=0, atol=0)


def test_region_model_rejects_non_float32_encoder_before_freezing_or_head_init():
    model, _ = _region_model()
    model.encoder.requires_grad_(True)
    model.encoder.to(dtype=torch.float64)
    requires_grad_before = [parameter.requires_grad for parameter in model.encoder.parameters()]
    rng_before = torch.random.get_rng_state().clone()

    with pytest.raises(ValueError, match="encoder parameters must use float32"):
        RegionFactorizedEvidence((model.processor, model.encoder), hidden_dimension=7)

    assert [parameter.requires_grad for parameter in model.encoder.parameters()] == requires_grad_before
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_region_forward_enforces_local_dependency_and_exchange_symmetry():
    model, _ = _region_model()
    model.train()
    sample = _region_sample()
    base = model([sample])
    partner = _region_sample(81)
    changed = {"images": {"a": sample["images"]["a"], "b": partner["images"]["b"]},
               "regions": {"a": sample["regions"]["a"], "b": None},
               "targets": dict.fromkeys(EVIDENCE_COMPONENTS, "NO"), "identity": "ignored"}
    changed_output = model([changed])
    torch.testing.assert_close(base["logits"][:, :2], changed_output["logits"][:, :2])
    changed_region = {**sample, "regions": {"a": None, "b": sample["regions"]["b"]}}
    torch.testing.assert_close(base["logits"][:, 0], model([changed_region])["logits"][:, 0])
    batch = model([partner, sample, _region_sample(119)])
    torch.testing.assert_close(base["logits"][0], batch["logits"][1])
    reordered = model([sample, _region_sample(119), partner])
    torch.testing.assert_close(batch["logits"][[1, 2, 0]], reordered["logits"])
    swapped = {key: {"a": sample[key]["b"], "b": sample[key]["a"]}
               for key in ("images", "regions")}
    permutation = [2, 3, 0, 1, 4, 5]
    reverse = model([swapped])
    torch.testing.assert_close(reverse["logits"], base["logits"][:, permutation])
    torch.testing.assert_close(reverse["available"], base["available"][:, permutation])


def test_region_forward_missing_regions_preserves_side_and_rejects_uncomputed_targets():
    model, _ = _region_model()
    prediction = model([_region_sample(regions=(None, None))])
    assert prediction["available"].tolist() == [[True, False, True, False, True, False]]
    assert torch.isnan(prediction["logits"][~prediction["available"]]).all()
    record = dict(zip(EVIDENCE_COMPONENTS, ("NO", None, "UNKNOWN", None, "NO", None)))
    targets = make_evidence_targets([record])
    # This chunk has no extent labels; a supported logical batch owns its denominator.
    loss = evidence_component_loss(prediction, targets, normalization_counts=torch.ones(6, dtype=torch.int64))
    assert loss["counts"] == dict(zip(EVIDENCE_COMPONENTS, (1, 0, 1, 0, 1, 0)))
    assert torch.isfinite(loss["total"])
    with pytest.raises(ValueError, match="observed targets require computed logits"):
        evidence_component_loss(prediction, make_evidence_targets([dict.fromkeys(EVIDENCE_COMPONENTS, "YES")]))


def test_partial_evidence_loss_pools_tasks_and_ignores_untrained_extent():
    records = [
        dict(zip(EVIDENCE_COMPONENTS, ("YES", "NO", "NO", None, "UNKNOWN", "YES"))),
        dict(zip(EVIDENCE_COMPONENTS, ("NO", None, None, "UNKNOWN", None, "UNKNOWN"))),
    ]
    targets = make_evidence_targets(records)
    values_before = targets["values"].clone()
    mask_before = targets["mask"].clone()
    logits = torch.zeros((2, 6, 3))
    logits[0, 0, 0] = math.log(3)
    logits[:, 5] = float("nan")
    logits.requires_grad_()
    available = torch.tensor([[True, True, True, True, True, False],
                              [True, True, True, True, True, False]])

    terms = partial_evidence_loss({"logits": logits, "available": available}, targets)
    expected_visibility = (math.log(5 / 3) + 2 * math.log(3)) / 3
    expected_detail = math.log(3)
    expected_side = math.log(3)
    assert terms["counts"] == {"visibility": 3, "detail": 2, "same_side": 1}
    assert terms["components"]["visibility"].item() == pytest.approx(expected_visibility)
    assert terms["components"]["detail"].item() == pytest.approx(expected_detail)
    assert terms["components"]["same_side"].item() == pytest.approx(expected_side)
    assert terms["total"].item() == pytest.approx(
        (expected_visibility + expected_detail + expected_side) / 3,
    )
    terms["total"].backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[:, 5]) == 0
    torch.testing.assert_close(targets["values"], values_before)
    torch.testing.assert_close(targets["mask"], mask_before)

    unavailable_active = available.clone()
    unavailable_active[0, 0] = False
    with pytest.raises(ValueError, match="observed active targets require computed logits"):
        partial_evidence_loss({"logits": logits, "available": unavailable_active}, targets)


def test_partial_region_model_omits_extent_and_preserves_source_order(monkeypatch):
    full, _ = _region_model(seed=311)
    model = RegionFactorizedEvidence(
        (full.processor, full.encoder), hidden_dimension=16,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    assert model.active_heads == PARTIAL_EVIDENCE_HEADS
    assert model.objective_mode == "partial_three_head_equal_task_mean"
    assert not hasattr(model, "common_extent")
    assert sum(parameter.numel() for name in PARTIAL_EVIDENCE_HEADS
               for parameter in getattr(model, name).parameters()) == 144385
    assert not any(name.startswith("common_extent.") for name in model.state_dict())

    samples = [_region_sample(0), _region_sample(31)]
    batch_sizes = []
    hook = model.encoder.register_forward_hook(
        lambda _module, inputs, _output: batch_sizes.append(len(inputs[0])),
    )
    encoded = encode_evidence_samples(model, samples, chunk_size=1)
    hook.remove()
    assert batch_sizes == [2, 2, 2, 2]
    assert all(not value.requires_grad for value in encoded.values())
    normal = model.predict_encoded(encoded)
    reverse = model.predict_encoded({name: value.flip(0) for name, value in encoded.items()})
    torch.testing.assert_close(reverse["logits"], normal["logits"].flip(0), equal_nan=True)
    torch.testing.assert_close(reverse["available"], normal["available"].flip(0))
    assert normal["available"][:, 5].tolist() == [False, False]
    assert torch.isnan(normal["logits"][:, 5]).all()

    stopped_after_one = []
    hook = model.encoder.register_forward_hook(
        lambda _module, inputs, _output: stopped_after_one.append(len(inputs[0])),
    )
    original_check = evidence_module._check_deadline

    def expire_after_first(deadline, context):
        if context == "after evidence feature chunk 1":
            raise TimeoutError("test deadline after evidence feature chunk")
        original_check(deadline, context)

    with monkeypatch.context() as patch:
        patch.setattr(evidence_module, "_check_deadline", expire_after_first)
        with pytest.raises(TimeoutError, match="after evidence feature chunk"):
            encode_evidence_samples(model, samples, chunk_size=1)
    hook.remove()
    assert stopped_after_one == [2, 2]


def test_partial_fit_caches_role_features_and_matches_chunked_updates():
    samples = _region_training_samples()
    seed = 887
    models, _ = _region_model(seed=901)
    encoder_before = {name: value.detach().clone() for name, value in models.encoder.state_dict().items()}
    whole_calls = []
    whole_hook = models.encoder.register_forward_hook(
        lambda _module, inputs, _output: whole_calls.append(len(inputs[0])),
    )
    whole, whole_history = fit_region_evidence(
        (models.processor, models.encoder), samples, hidden_dimension=7, seed=seed,
        steps=2, chunk_size=len(samples), learning_rate=0.01, weight_decay=0.0,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    whole_hook.remove()
    assert whole_calls == [4, 2]
    assert whole_history[0]["component_counts"] == {
        "visibility": 4, "detail": 2, "same_side": 2,
    }
    assert set(whole_history[0]["component_losses"]) == set(PARTIAL_EVIDENCE_HEADS)
    fit_encoded = whole._fit_encoded
    assert all(not value.requires_grad for value in fit_encoded.values())
    fit_prediction = whole.predict_encoded(fit_encoded)
    assert fit_prediction["logits"].shape == (len(samples), 6, 3)

    one_step_models, _ = _region_model(seed=901)
    one_step_calls = []
    one_step_hook = one_step_models.encoder.register_forward_hook(
        lambda _module, inputs, _output: one_step_calls.append(len(inputs[0])),
    )
    fit_region_evidence(
        (one_step_models.processor, one_step_models.encoder), samples, hidden_dimension=7, seed=seed,
        steps=1, chunk_size=len(samples), learning_rate=0.01, weight_decay=0.0,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    one_step_hook.remove()
    assert one_step_calls == whole_calls

    chunk_models, _ = _region_model(seed=901)
    chunk_calls = []
    chunk_hook = chunk_models.encoder.register_forward_hook(
        lambda _module, inputs, _output: chunk_calls.append(len(inputs[0])),
    )
    chunked, chunk_history = fit_region_evidence(
        (chunk_models.processor, chunk_models.encoder), samples, hidden_dimension=7, seed=seed,
        steps=2, chunk_size=1, learning_rate=0.01, weight_decay=0.0,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    chunk_hook.remove()
    assert chunk_calls == [2, 2, 2]
    for whole_item, chunk_item in zip(whole_history, chunk_history):
        assert whole_item["total_loss"] == pytest.approx(chunk_item["total_loss"], rel=2e-6, abs=2e-7)
        for head in PARTIAL_EVIDENCE_HEADS:
            assert whole_item["component_losses"][head] == pytest.approx(
                chunk_item["component_losses"][head], rel=2e-6, abs=2e-7,
            )
    chunked_state = chunked.state_dict()
    for name, tensor in whole.state_dict().items():
        torch.testing.assert_close(tensor, chunked_state[name], rtol=3e-4, atol=5e-6)
    assert all(parameter.grad is None for parameter in whole.encoder.parameters())
    assert all(not parameter.requires_grad for parameter in whole.encoder.parameters())
    for name, value in whole.encoder.state_dict().items():
        torch.testing.assert_close(value, encoder_before[name], rtol=0, atol=0)
    assert not hasattr(whole, "common_extent")


def test_region_forward_retains_region_geometry_when_patch_pixels_are_identical():
    from PIL import Image

    model, _ = _region_model()
    with torch.no_grad():
        for head, coordinate_index in ((model.detail, 2 * 2152), (model.common_extent, 2 * 2152)):
            for parameter in head.parameters():
                parameter.zero_()
            head[0].bias.fill_(1)
            head[0].weight[0, coordinate_index] = 1
            head[2].weight[0, 0] = 1
    sample = {"images": {"a": Image.new("RGB", (20, 10), (100, 80, 40)),
                         "b": Image.new("RGB", (20, 10), (100, 80, 40))},
              "regions": {"a": [0.1, 0.1, 0.5, 0.9], "b": [0.1, 0.1, 0.5, 0.9]}}
    moved = {**sample, "regions": {**sample["regions"], "a": [0.4, 0.1, 0.8, 0.9]}}
    first, second = model([sample])["logits"], model([moved])["logits"]
    torch.testing.assert_close(second[:, 1, 0] - first[:, 1, 0], torch.tensor([0.3]))
    torch.testing.assert_close(second[:, 5, 0] - first[:, 5, 0], torch.tensor([0.15]))
    torch.testing.assert_close(second[:, [0, 2, 3, 4]], first[:, [0, 2, 3, 4]])


def test_region_forward_chunked_loss_matches_whole_loss_and_head_gradients():
    samples = [_region_sample(), _region_sample(30, (None, [0.2, 0.1, 0.7, 0.9])),
               _region_sample(60, ([0.1, 0.2, 0.8, 0.9], None)), _region_sample(90, (None, None))]
    records = [dict(zip(EVIDENCE_COMPONENTS, states)) for states in (
        ("YES", "UNKNOWN", "YES", "NO", "YES", "UNKNOWN"),
        ("NO", None, "YES", "YES", "NO", None),
        ("YES", "NO", "UNKNOWN", None, "UNKNOWN", None),
        ("NO", None, "NO", None, "NO", None),
    )]
    targets = make_evidence_targets(records)
    model, _ = _region_model()
    whole = evidence_component_loss(model(samples), targets)["total"]
    whole.backward()
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    model.zero_grad(set_to_none=True)
    total = 0
    for start, stop in ((0, 1), (1, 3), (3, 4)):
        part = evidence_component_loss(model(samples[start:stop]),
                                      {key: value[start:stop] for key, value in targets.items()},
                                      normalization_counts=targets["mask"].sum(dim=0))["total"]
        part.backward()
        total += part.detach()
    torch.testing.assert_close(total, whole.detach())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=2e-5, atol=2e-7)
        else:
            assert parameter.grad is None


def test_region_forward_and_chunk_loss_validate_their_input_contracts():
    model, _ = _region_model()
    for samples in ([], (), [{}], [{"images": {"a": None, "b": None}, "regions": {"a": None, "b": None}}]):
        with pytest.raises(ValueError):
            model(samples)
    with pytest.raises(ValueError, match="positive integer"):
        RegionFactorizedEvidence((model.processor, model.encoder), hidden_dimension=True)
    logits = torch.zeros(1, 6, 3)
    targets = make_evidence_targets([dict.fromkeys(EVIDENCE_COMPONENTS, "YES")])
    for counts in (torch.ones(6), torch.ones(5, dtype=torch.int64), -torch.ones(6, dtype=torch.int64)):
        with pytest.raises(ValueError, match="normalization_counts"):
            evidence_component_loss(logits, targets, normalization_counts=counts)
    for available in (None, torch.ones(1, 6), torch.ones(2, 6, dtype=torch.bool)):
        with pytest.raises(ValueError, match="prediction.available"):
            evidence_component_loss({"logits": logits, "available": available}, targets)


def test_fit_region_evidence_updates_heads_deterministically_and_matches_chunk_updates():
    samples = _region_training_samples()
    seed = 229
    models, _ = _region_model(seed=401)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        initial_model = RegionFactorizedEvidence((models.processor, models.encoder), hidden_dimension=7)
    initial_heads = {
        name: tensor.detach().clone()
        for name, tensor in initial_model.state_dict().items()
        if not name.startswith("encoder.")
    }
    encoder_before = {name: tensor.detach().clone() for name, tensor in models.encoder.state_dict().items()}
    torch.manual_seed(812)
    caller_rng = torch.random.get_rng_state().clone()

    whole, whole_history = fit_region_evidence(
        (models.processor, models.encoder), samples, hidden_dimension=7, seed=seed,
        steps=2, chunk_size=len(samples), learning_rate=0.01, weight_decay=0.0,
    )
    assert torch.equal(torch.random.get_rng_state(), caller_rng)
    chunk_models, _ = _region_model(seed=401)
    chunk_caller_rng = torch.random.get_rng_state().clone()
    chunked, chunk_history = fit_region_evidence(
        (chunk_models.processor, chunk_models.encoder), samples, hidden_dimension=7, seed=seed,
        steps=2, chunk_size=1, learning_rate=0.01, weight_decay=0.0,
    )
    assert torch.equal(torch.random.get_rng_state(), chunk_caller_rng)

    assert len(whole_history) == len(chunk_history) == 2
    for item, chunked_item in zip(whole_history, chunk_history):
        assert set(item) == {"step", "total_loss", "component_losses", "component_counts"}
        assert item["step"] in (1, 2)
        assert item["component_counts"] == chunked_item["component_counts"] == {
            "visibility_a": 2, "detail_a": 1, "visibility_b": 2,
            "detail_b": 1, "same_side": 2, "common_extent": 1,
        }
        assert math.isfinite(item["total_loss"])
        assert item["total_loss"] == pytest.approx(chunked_item["total_loss"], rel=2e-6, abs=2e-7)
        for field in EVIDENCE_COMPONENTS:
            assert item["component_losses"][field] == pytest.approx(
                chunked_item["component_losses"][field], rel=2e-6, abs=2e-7,
            )
    whole_parameters = dict(whole.named_parameters())
    chunked_state = chunked.state_dict()
    for name, tensor in whole.state_dict().items():
        if name.startswith("encoder."):
            torch.testing.assert_close(tensor, encoder_before[name.removeprefix("encoder.")], rtol=0, atol=0)
            if name in whole_parameters:
                assert not whole_parameters[name].requires_grad
        else:
            assert tensor.dtype == torch.float32
            assert tensor.device == next(whole.encoder.parameters()).device
            torch.testing.assert_close(tensor, chunked_state[name], rtol=3e-4, atol=5e-6)
            assert not torch.equal(tensor, initial_heads[name]), name
    assert whole.training and not whole.encoder.training
    assert all(parameter.grad is None for parameter in whole.encoder.parameters())


def test_fit_region_evidence_validates_targets_and_deadlines_before_optimizer_step(monkeypatch):
    models, delivered = _region_model(seed=503)
    empty_targets = {**_region_sample(), "targets": dict.fromkeys(EVIDENCE_COMPONENTS)}
    with pytest.raises(ValueError, match="unsupported components: visibility_a"):
        fit_region_evidence(
            (models.processor, models.encoder), [empty_targets], hidden_dimension=7, seed=0,
            steps=1, chunk_size=1, learning_rate=0.001, weight_decay=0.0,
        )
    assert delivered == []

    step_calls = []
    original_step = torch.optim.AdamW.step

    def recorded_step(optimizer, *args, **kwargs):
        step_calls.append(True)
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", recorded_step)
    with pytest.raises(TimeoutError, match="wall-time budget"):
        fit_region_evidence(
            (models.processor, models.encoder), _region_training_samples(), hidden_dimension=7, seed=0,
            steps=1, chunk_size=1, learning_rate=0.001, weight_decay=0.0,
            deadline=time.monotonic() - 1,
        )
    assert step_calls == []
    assert delivered == []

    original_check = evidence_module._check_deadline

    def expire_before_update(deadline, context):
        if "before region evidence optimizer step" in context:
            raise TimeoutError("test deadline before optimizer step")
        return original_check(deadline, context)

    monkeypatch.setattr(evidence_module, "_check_deadline", expire_before_update)
    with pytest.raises(TimeoutError, match="before optimizer step"):
        fit_region_evidence(
            (models.processor, models.encoder), _region_training_samples(), hidden_dimension=7, seed=0,
            steps=1, chunk_size=1, learning_rate=0.001, weight_decay=0.0,
        )
    assert step_calls == []


def test_fit_region_evidence_rejects_nonfinite_losses_gradients_and_weights(monkeypatch):
    samples = _region_training_samples()
    models, _ = _region_model(seed=601)
    original_loss = evidence_module.evidence_component_loss

    def nonfinite_loss(*args, **kwargs):
        terms = original_loss(*args, **kwargs)
        terms["total"] = terms["total"] * float("nan")
        return terms

    with monkeypatch.context() as patch:
        patch.setattr(evidence_module, "evidence_component_loss", nonfinite_loss)
        with pytest.raises(FloatingPointError, match="nonfinite loss"):
            fit_region_evidence(
                (models.processor, models.encoder), samples, hidden_dimension=7, seed=0,
                steps=1, chunk_size=2, learning_rate=0.001, weight_decay=0.0,
            )

    original_model = evidence_module.RegionFactorizedEvidence

    def model_with_nonfinite_gradient(*args, **kwargs):
        model = original_model(*args, **kwargs)
        model.visibility.weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        return model

    with monkeypatch.context() as patch:
        patch.setattr(evidence_module, "RegionFactorizedEvidence", model_with_nonfinite_gradient)
        with pytest.raises(FloatingPointError, match="nonfinite gradient"):
            fit_region_evidence(
                (models.processor, models.encoder), samples, hidden_dimension=7, seed=0,
                steps=1, chunk_size=2, learning_rate=0.001, weight_decay=0.0,
            )

    original_step = torch.optim.AdamW.step

    def nonfinite_weight_step(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        optimizer.param_groups[0]["params"][0].data.fill_(float("inf"))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, "step", nonfinite_weight_step)
        with pytest.raises(FloatingPointError, match="nonfinite weight"):
            fit_region_evidence(
                (models.processor, models.encoder), samples, hidden_dimension=7, seed=0,
                steps=1, chunk_size=2, learning_rate=0.001, weight_decay=0.0,
            )


def test_region_evidence_checkpoint_roundtrip_and_atomic_validation(tmp_path):
    model, _ = _region_model(seed=701)
    sample = _region_sample()
    expected = model([sample])
    model_spec = {"id": "miewid-test", "revision": "pinned-test", "architecture": "MiewID"}
    empty_spec_checkpoint = tmp_path / "empty-spec.pt"
    with pytest.raises(ValueError, match="model_spec must be a nonempty mapping"):
        save_region_evidence_checkpoint(empty_spec_checkpoint, model, {})
    assert not empty_spec_checkpoint.exists()

    checkpoint = tmp_path / "region-head.pt"
    metadata = save_region_evidence_checkpoint(checkpoint, model, model_spec)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert metadata == {key: payload[key] for key in metadata}
    assert metadata["schema_version"] == "pferi.region_evidence_head.checkpoint.1"
    assert metadata["model_version"] == "pferi.region_factorized_evidence.1"
    assert metadata["hidden_dimension"] == 7
    assert metadata["model_spec"] == model_spec
    assert {name.split(".", 1)[0] for name in payload["state_dict"]} == {
        "visibility", "detail", "same_side", "common_extent",
    }

    loaded = RegionFactorizedEvidence((model.processor, model.encoder), hidden_dimension=7)
    loaded_metadata = load_region_evidence_checkpoint(checkpoint, loaded, model_spec)
    actual = loaded([sample])
    assert loaded_metadata == metadata
    torch.testing.assert_close(actual["available"], expected["available"])
    torch.testing.assert_close(actual["logits"], expected["logits"])
    with pytest.raises(FileExistsError):
        save_region_evidence_checkpoint(checkpoint, model, model_spec)

    untouched = {name: tensor.detach().clone() for name, tensor in loaded.state_dict().items()}
    with pytest.raises(ValueError, match="expected_model_spec must be a nonempty mapping"):
        load_region_evidence_checkpoint(checkpoint, loaded, {})
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, untouched[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="specification does not match"):
        load_region_evidence_checkpoint(checkpoint, loaded, {**model_spec, "revision": "other"})
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, untouched[name], rtol=0, atol=0)

    malformed = dict(payload)
    malformed["state_dict"] = dict(payload["state_dict"])
    last_key = list(malformed["state_dict"])[-1]
    malformed["state_dict"][last_key] = malformed["state_dict"][last_key][:-1]
    bad_checkpoint = tmp_path / "malformed-region-head.pt"
    torch.save(malformed, bad_checkpoint)
    with pytest.raises(ValueError, match="incompatible shape or dtype"):
        load_region_evidence_checkpoint(bad_checkpoint, loaded, model_spec)
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, untouched[name], rtol=0, atol=0)

    malformed["state_dict"] = dict(payload["state_dict"])
    malformed["states"] = ["YES", "NO"]
    classes_checkpoint = tmp_path / "wrong-region-states.pt"
    torch.save(malformed, classes_checkpoint)
    with pytest.raises(ValueError, match="components or states"):
        load_region_evidence_checkpoint(classes_checkpoint, loaded, model_spec)
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, untouched[name], rtol=0, atol=0)

    malformed["states"] = list(payload["states"])
    malformed["model_spec"] = {}
    empty_payload_checkpoint = tmp_path / "empty-checkpoint-spec.pt"
    torch.save(malformed, empty_payload_checkpoint)
    with pytest.raises(ValueError, match="checkpoint model_spec must be a nonempty mapping"):
        load_region_evidence_checkpoint(empty_payload_checkpoint, loaded, model_spec)
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, untouched[name], rtol=0, atol=0)


def test_partial_region_checkpoint_roundtrip_and_full_mode_mismatch_is_atomic(tmp_path):
    full, _ = _region_model(seed=733)
    partial = RegionFactorizedEvidence(
        (full.processor, full.encoder), hidden_dimension=7,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    model_spec = {"id": "miewid-test", "revision": "pinned-test", "architecture": "MiewID"}
    checkpoint = tmp_path / "partial-region-head.pt"
    metadata = save_region_evidence_checkpoint(checkpoint, partial, model_spec)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert metadata["schema_version"] == "pferi.region_evidence_head.checkpoint.2"
    assert metadata["model_version"] == "pferi.region_factorized_evidence.partial_source_agreement.1"
    assert metadata["active_heads"] == list(PARTIAL_EVIDENCE_HEADS)
    assert metadata["objective_mode"] == partial.objective_mode
    assert set(payload["state_dict"]) == {
        name for head in PARTIAL_EVIDENCE_HEADS
        for name in (f"{head}.{key}" for key in getattr(partial, head).state_dict())
    }

    loaded = RegionFactorizedEvidence(
        (full.processor, full.encoder), hidden_dimension=7,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    assert load_region_evidence_checkpoint(checkpoint, loaded, model_spec) == metadata
    for name, tensor in partial.state_dict().items():
        torch.testing.assert_close(tensor, loaded.state_dict()[name], rtol=0, atol=0)

    for field, invalid_value in (("active_heads", ["visibility"]),
                                 ("objective_mode", "full_six_slot_equal_component_mean")):
        malformed = dict(payload)
        malformed[field] = invalid_value
        malformed_path = tmp_path / f"wrong-{field}.pt"
        torch.save(malformed, malformed_path)
        untouched = {name: tensor.detach().clone() for name, tensor in loaded.state_dict().items()}
        with pytest.raises(ValueError, match="active heads or objective"):
            load_region_evidence_checkpoint(malformed_path, loaded, model_spec)
        for name, tensor in loaded.state_dict().items():
            torch.testing.assert_close(tensor, untouched[name], rtol=0, atol=0)

    full_checkpoint = tmp_path / "full-region-head.pt"
    save_region_evidence_checkpoint(full_checkpoint, full, model_spec)
    untouched_full = {name: tensor.detach().clone() for name, tensor in full.state_dict().items()}
    with pytest.raises(ValueError, match="partial region evidence checkpoint"):
        load_region_evidence_checkpoint(checkpoint, full, model_spec)
    for name, tensor in full.state_dict().items():
        torch.testing.assert_close(tensor, untouched_full[name], rtol=0, atol=0)

    untouched_partial = {name: tensor.detach().clone() for name, tensor in loaded.state_dict().items()}
    with pytest.raises(ValueError, match="full region evidence checkpoint"):
        load_region_evidence_checkpoint(full_checkpoint, loaded, model_spec)
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, untouched_partial[name], rtol=0, atol=0)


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


class _FakeDinoBlock(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.projection = torch.nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden):
        return hidden + self.projection(hidden)


class _FakeDino(torch.nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.patch_projection = torch.nn.Linear(3, hidden_size)
        self.encoder = torch.nn.Module()
        self.encoder.layer = torch.nn.ModuleList([
            _FakeDinoBlock(hidden_size), _FakeDinoBlock(hidden_size),
        ])
        self.layernorm = torch.nn.LayerNorm(hidden_size)

    def forward(self, *, pixel_values):
        cls = self.patch_projection(pixel_values.mean(dim=(2, 3)))
        hidden = torch.stack((cls, cls + 0.1), dim=1)
        for layer in self.encoder.layer:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=self.layernorm(hidden))


def _auxiliary_model(seed=37):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ImageFactorAuxiliaryEncoder(_FakeDino())


def _dino_region_model(seed=37, *, hidden_size=4, hidden_dimension=16):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder = FrozenDinoEvidenceEncoder(_FakeDino(hidden_size))
    return RegionFactorizedEvidence(
        (dinov2_evidence_processor, encoder), hidden_dimension=hidden_dimension,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )


def test_frozen_dino_evidence_encoder_uses_native_cls_width_and_only_partial_heads():
    model = _dino_region_model(hidden_size=384)
    assert model.feature_dimension == 384
    assert model.feature_family == DINO_EVIDENCE_FEATURE_FAMILY
    assert not model.encoder.training
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert sum(parameter.numel() for head in PARTIAL_EVIDENCE_HEADS
               for parameter in getattr(model, head).parameters()) == 25929
    assert not hasattr(model, "common_extent")

    model.train()
    assert model.training and not model.encoder.training and not model.encoder.backbone.training
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    with pytest.raises(ValueError, match="only the partial three-head objective"):
        RegionFactorizedEvidence(
            (dinov2_evidence_processor, FrozenDinoEvidenceEncoder(_FakeDino())),
            hidden_dimension=16,
        )
    incomplete_call = _dino_region_model()
    with pytest.raises(ValueError, match="only the partial three-head objective"):
        fit_region_evidence(
            (dinov2_evidence_processor, incomplete_call.encoder), [_region_training_samples()[0]],
            hidden_dimension=16, seed=1, steps=1, chunk_size=1,
            learning_rate=0.01, weight_decay=0.0,
        )

    invalid_backbone = _FakeDino()
    invalid_backbone.config.hidden_size = 0
    with pytest.raises(ValueError, match="hidden_size must be a positive integer"):
        FrozenDinoEvidenceEncoder(invalid_backbone)


def test_dino_region_encoder_reuses_matcher_frame_for_whole_images_and_native_rois():
    from pferi.matcher import dinov2_correspondence_input, native_region_rgb

    sample = _region_sample(regions=([0.19, 0.21, 0.72, 0.89], None))
    model = _dino_region_model()
    batches = []
    hook = model.encoder.register_forward_pre_hook(
        lambda _module, inputs: batches.append(inputs[0].detach().clone()),
    )
    encoded = model.encode_samples([sample])
    hook.remove()

    assert [tuple(batch.shape) for batch in batches] == [(2, 3, 448, 448), (1, 3, 448, 448)]
    torch.testing.assert_close(
        batches[0][0], dinov2_correspondence_input(sample["images"]["a"])["pixel_values"],
    )
    native_roi = native_region_rgb(sample["images"]["a"], sample["regions"]["a"])[1]
    torch.testing.assert_close(batches[1][0], dinov2_correspondence_input(native_roi)["pixel_values"])
    expected_cls = model.encoder.backbone(pixel_values=batches[0]).last_hidden_state[:, 0]
    torch.testing.assert_close(model.encoder(batches[0]), expected_cls)
    assert encoded["context"].shape == (1, 2, 4)
    assert encoded["local"].shape == (1, 2, 8)
    assert encoded["region_available"].tolist() == [[True, False]]
    assert all(not value.requires_grad and not torch.is_inference(value) for value in encoded.values())
    assert model.encoder.training is False


def test_fake_auxiliary_overlay_changes_frozen_evidence_features(tmp_path):
    base_auxiliary = _auxiliary_model(seed=191)
    source = _auxiliary_model(seed=191)
    target = _auxiliary_model(seed=191)
    target_heads_before = {name: value.detach().clone() for name, value in target.heads.state_dict().items()}
    with torch.no_grad():
        for parameter in source.backbone.parameters():
            if parameter.requires_grad:
                parameter.add_(0.1)

    model_spec = {"architecture": "synthetic-dinov2", "revision": "test-only"}
    save_auxiliary_checkpoint(source, tmp_path / "fake-aux", model_spec)
    load_auxiliary_checkpoint(target, tmp_path / "fake-aux", model_spec)
    for name, value in target.heads.state_dict().items():
        torch.testing.assert_close(value, target_heads_before[name], rtol=0, atol=0)

    base = FrozenDinoEvidenceEncoder(base_auxiliary.backbone)
    adapted = FrozenDinoEvidenceEncoder(target.backbone)
    pixels = torch.stack([dinov2_evidence_processor(_region_sample()["images"]["a"])])
    base_features, adapted_features = base(pixels), adapted(pixels)
    assert base_features.shape == adapted_features.shape == (1, 4)
    assert not torch.equal(base_features, adapted_features)
    for encoder in (base, adapted):
        encoder.train()
        assert not encoder.training and not encoder.backbone.training
        assert all(not parameter.requires_grad for parameter in encoder.parameters())


def test_dino_partial_fit_caches_in_order_updates_only_heads_and_masks_missing_unknown_targets():
    samples = _region_training_samples()
    seed = 887
    whole_model = _dino_region_model(seed=901)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial = RegionFactorizedEvidence(
            (dinov2_evidence_processor, whole_model.encoder), hidden_dimension=16,
            active_heads=PARTIAL_EVIDENCE_HEADS,
        )
    initial_heads = {name: value.detach().clone() for name, value in initial.state_dict().items()
                     if not name.startswith("encoder.")}
    encoder_before = {name: value.detach().clone()
                      for name, value in whole_model.encoder.state_dict().items()}
    whole_calls = []
    hook = whole_model.encoder.register_forward_hook(
        lambda _module, inputs, _output: whole_calls.append(len(inputs[0])),
    )
    whole, whole_history = fit_region_evidence(
        (dinov2_evidence_processor, whole_model.encoder), samples, hidden_dimension=16, seed=seed,
        steps=2, chunk_size=len(samples), learning_rate=0.01, weight_decay=0.0,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    hook.remove()

    chunk_model = _dino_region_model(seed=901)
    chunk_calls = []
    hook = chunk_model.encoder.register_forward_hook(
        lambda _module, inputs, _output: chunk_calls.append(len(inputs[0])),
    )
    chunked, chunk_history = fit_region_evidence(
        (dinov2_evidence_processor, chunk_model.encoder), samples, hidden_dimension=16, seed=seed,
        steps=2, chunk_size=1, learning_rate=0.01, weight_decay=0.0,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    hook.remove()

    assert whole_calls == [4, 2]
    assert chunk_calls == [2, 2, 2]
    assert len(whole_history) == len(chunk_history) == 2
    for whole_item, chunk_item in zip(whole_history, chunk_history):
        assert whole_item["component_counts"] == chunk_item["component_counts"] == {
            "visibility": 4, "detail": 2, "same_side": 2,
        }
        assert whole_item["total_loss"] == pytest.approx(chunk_item["total_loss"], rel=2e-6, abs=2e-7)
    for name, tensor in whole._fit_encoded.items():
        torch.testing.assert_close(tensor, chunked._fit_encoded[name], rtol=0, atol=0)
        assert not tensor.requires_grad and not torch.is_inference(tensor)
    for name, tensor in whole.state_dict().items():
        if name.startswith("encoder."):
            torch.testing.assert_close(tensor, encoder_before[name.removeprefix("encoder.")], rtol=0, atol=0)
            assert all(not parameter.requires_grad for parameter in whole.encoder.parameters())
            assert all(parameter.grad is None for parameter in whole.encoder.parameters())
        else:
            torch.testing.assert_close(tensor, chunked.state_dict()[name], rtol=3e-4, atol=5e-6)
            assert not torch.equal(tensor, initial_heads[name])

    whole.zero_grad(set_to_none=True)
    prediction = whole.predict_encoded(whole._fit_encoded)
    logits = prediction["logits"]
    logits.retain_grad()
    targets = make_evidence_targets([sample["targets"] for sample in samples])
    terms = partial_evidence_loss(prediction, targets)
    terms["total"].backward()
    assert prediction["available"][:, 5].tolist() == [False, False]
    assert torch.isnan(logits[:, 5]).all()
    assert torch.count_nonzero(logits.grad[:, :5][~targets["mask"][:, :5]]) == 0
    unknown = targets["mask"][:, :5] & (targets["values"][:, :5] == EVIDENCE_STATES.index("UNKNOWN"))
    assert torch.count_nonzero(logits.grad[:, :5][unknown]) > 0
    for name in PARTIAL_EVIDENCE_HEADS:
        assert sum(parameter.grad.abs().sum().item()
                   for parameter in getattr(whole, name).parameters()) > 0
    assert all(parameter.grad is None for parameter in whole.encoder.parameters())


def test_dino_partial_checkpoint_roundtrip_and_cross_family_mismatch_are_atomic(tmp_path):
    model = _dino_region_model(seed=733, hidden_size=384)
    model_spec = {"architecture": "synthetic-dinov2", "revision": "test-only"}
    checkpoint = tmp_path / "dino-region-head.pt"
    metadata = save_region_evidence_checkpoint(checkpoint, model, model_spec)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert metadata["schema_version"] == DINO_PARTIAL_REGION_EVIDENCE_CHECKPOINT_SCHEMA_VERSION
    assert metadata["model_version"] == DINO_PARTIAL_REGION_EVIDENCE_MODEL_VERSION
    assert metadata["feature_family"] == DINO_EVIDENCE_FEATURE_FAMILY
    assert metadata["feature_dimension"] == 384
    assert metadata["active_heads"] == list(PARTIAL_EVIDENCE_HEADS)
    assert metadata["objective_mode"] == model.objective_mode
    assert metadata["model_spec"] == model_spec
    assert set(payload["state_dict"]) == {
        name for head in PARTIAL_EVIDENCE_HEADS
        for name in (f"{head}.{key}" for key in getattr(model, head).state_dict())
    }

    loaded = _dino_region_model(seed=911, hidden_size=384)
    assert load_region_evidence_checkpoint(checkpoint, loaded, model_spec) == metadata
    for name in PARTIAL_EVIDENCE_HEADS:
        for key, tensor in getattr(model, name).state_dict().items():
            torch.testing.assert_close(tensor, getattr(loaded, name).state_dict()[key], rtol=0, atol=0)

    def assert_atomic_rejection(target, path, expected_spec, message):
        untouched = {name: tensor.detach().clone() for name, tensor in target.state_dict().items()}
        with pytest.raises(ValueError, match=message):
            load_region_evidence_checkpoint(path, target, expected_spec)
        for name, tensor in target.state_dict().items():
            torch.testing.assert_close(tensor, untouched[name], rtol=0, atol=0)

    wrong_dimension = dict(payload)
    wrong_dimension["feature_dimension"] = 4
    wrong_dimension_path = tmp_path / "wrong-dino-dimension.pt"
    torch.save(wrong_dimension, wrong_dimension_path)
    assert_atomic_rejection(loaded, wrong_dimension_path, model_spec, "feature family or dimension")
    assert_atomic_rejection(loaded, checkpoint, {**model_spec, "revision": "other"}, "specification does not match")

    wrong_family = dict(payload)
    wrong_family["feature_family"] = "miewid_2152"
    wrong_family_path = tmp_path / "wrong-dino-family.pt"
    torch.save(wrong_family, wrong_family_path)
    assert_atomic_rejection(loaded, wrong_family_path, model_spec, "feature family or dimension")

    miewid, _ = _region_model(seed=701)
    miewid_partial = RegionFactorizedEvidence(
        (miewid.processor, miewid.encoder), hidden_dimension=7,
        active_heads=PARTIAL_EVIDENCE_HEADS,
    )
    miewid_checkpoint = tmp_path / "miewid-region-head.pt"
    legacy_metadata = save_region_evidence_checkpoint(miewid_checkpoint, miewid_partial, model_spec)
    assert legacy_metadata["schema_version"] == "pferi.region_evidence_head.checkpoint.2"
    assert set(legacy_metadata) == {
        "schema_version", "model_version", "hidden_dimension", "components", "states",
        "model_spec", "active_heads", "objective_mode",
    }
    assert_atomic_rejection(loaded, miewid_checkpoint, model_spec, "feature family does not match")

    miewid_target, _ = _region_model(seed=777)
    assert_atomic_rejection(miewid_target, checkpoint, model_spec, "feature family does not match")


def test_auxiliary_encoder_freezes_prefix_and_updates_only_selected_weights():
    assert tuple(AUXILIARY_CLASSES) == VIEW_FIELDS
    model = _auxiliary_model()
    frozen = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    initial = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    model.train()
    assert not model.backbone.encoder.layer[0].training
    assert model.backbone.encoder.layer[1].training
    assert model.backbone.layernorm.training
    assert all(head.training for head in model.heads.values())
    pixel_values = torch.randn((5, 3, 8, 8), generator=torch.Generator().manual_seed(67))
    logits = model(pixel_values)
    assert set(logits) == set(AUXILIARY_CLASSES)
    assert all(value.shape == (5, len(AUXILIARY_CLASSES[field])) for field, value in logits.items())
    labels = {
        field: torch.arange(5, dtype=torch.int64) % len(classes)
        for field, classes in AUXILIARY_CLASSES.items()
    }
    masks = {field: torch.ones(5, dtype=torch.bool) for field in AUXILIARY_CLASSES}
    masks["side_visibility"][1] = False

    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.03,
    )
    optimizer.zero_grad(set_to_none=True)
    terms = auxiliary_factor_loss(logits, labels, masks)
    terms["total"].backward()
    optimizer.step()

    changed = {
        name for name, parameter in model.named_parameters()
        if name in initial and not torch.equal(parameter.detach(), initial[name])
    }
    assert any(name.startswith("backbone.encoder.layer.1.") for name in changed)
    assert any(name.startswith("backbone.layernorm.") for name in changed)
    assert any(name.startswith("heads.") for name in changed)
    for name, parameter in model.named_parameters():
        if name in frozen:
            assert parameter.grad is None
            torch.testing.assert_close(parameter, frozen[name])

    model.eval()
    assert not model.backbone.encoder.layer[1].training
    assert not model.backbone.layernorm.training
    assert all(not head.training for head in model.heads.values())


def test_auxiliary_loss_masks_missing_labels_and_trains_source_unknown():
    logits = {
        field: torch.randn((3, len(classes)), generator=torch.Generator().manual_seed(index), requires_grad=True)
        for index, (field, classes) in enumerate(AUXILIARY_CLASSES.items())
    }
    labels = {field: torch.full((3,), 999, dtype=torch.int64) for field in AUXILIARY_CLASSES}
    masks = {field: torch.zeros(3, dtype=torch.bool) for field in AUXILIARY_CLASSES}
    labels["pattern_visibility"] = torch.tensor([
        AUXILIARY_CLASSES["pattern_visibility"].index("unknown"), 0, 2,
    ])
    masks["pattern_visibility"] = torch.tensor([True, False, True])
    labels["side_visibility"][1] = AUXILIARY_CLASSES["side_visibility"].index("frontal")
    masks["side_visibility"][1] = True

    terms = auxiliary_factor_loss(logits, labels, masks)
    pattern_loss = torch.nn.functional.cross_entropy(
        logits["pattern_visibility"][[0, 2]], labels["pattern_visibility"][[0, 2]],
    )
    side_loss = torch.nn.functional.cross_entropy(
        logits["side_visibility"][[1]], labels["side_visibility"][[1]],
    )
    torch.testing.assert_close(terms["pattern_visibility"], pattern_loss)
    torch.testing.assert_close(terms["side_visibility"], side_loss)
    assert terms["total"].item() == pytest.approx((pattern_loss + side_loss).item() / 2)
    assert terms["blur_level"] is None
    terms["total"].backward()
    assert torch.isfinite(logits["pattern_visibility"].grad).all()


def test_auxiliary_loss_rejects_unsupported_targets_and_empty_support():
    logits = {
        field: torch.zeros((1, len(classes)))
        for field, classes in AUXILIARY_CLASSES.items()
    }
    labels = {field: torch.zeros(1, dtype=torch.int64) for field in AUXILIARY_CLASSES}
    masks = {field: torch.zeros(1, dtype=torch.bool) for field in AUXILIARY_CLASSES}
    with pytest.raises(ValueError, match="at least one supported label"):
        auxiliary_factor_loss(logits, labels, masks)

    labels["pattern_visibility"][0] = len(AUXILIARY_CLASSES["pattern_visibility"])
    masks["pattern_visibility"][0] = True
    with pytest.raises(ValueError, match="outside the source vocabulary"):
        auxiliary_factor_loss(logits, labels, masks)

    logits["pattern_visibility"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="must be finite"):
        auxiliary_factor_loss(logits, labels, masks)


def test_auxiliary_checkpoint_roundtrip_hash_and_spec_checks(tmp_path):
    pytest.importorskip("safetensors.torch")
    from safetensors.torch import load_file

    model = _auxiliary_model(seed=43)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(0.25)
    model_spec = {
        "id": "facebook/dinov2-small",
        "revision": "pinned-test-revision",
        "architecture": "Dinov2Model",
    }
    folder = tmp_path / "run"
    metadata = save_auxiliary_checkpoint(model, folder, model_spec)
    assert metadata["role"] == AUXILIARY_MODEL_ROLE
    assert metadata["model_spec"] == model_spec
    assert metadata["tensor_sha256"] == hashlib.sha256(
        (folder / "checkpoint.safetensors").read_bytes(),
    ).hexdigest()
    assert json.loads((folder / "checkpoint.json").read_text()) == metadata
    saved_tensors = load_file(str(folder / "checkpoint.safetensors"), device="cpu")
    assert set(saved_tensors) == set(metadata["trainable_names"])

    loaded_model = _auxiliary_model(seed=71)
    untouched = {
        name: parameter.detach().clone()
        for name, parameter in loaded_model.named_parameters()
        if not parameter.requires_grad
    }
    loaded_metadata = load_auxiliary_checkpoint(loaded_model, folder, model_spec)
    assert loaded_metadata == metadata
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter, dict(loaded_model.named_parameters())[name])
        else:
            torch.testing.assert_close(dict(loaded_model.named_parameters())[name], untouched[name])
    with pytest.raises(FileExistsError):
        save_auxiliary_checkpoint(model, folder, model_spec)
    with pytest.raises(ValueError, match="specification does not match"):
        load_auxiliary_checkpoint(loaded_model, folder, {**model_spec, "revision": "other"})

    (folder / "checkpoint.safetensors").write_bytes(
        (folder / "checkpoint.safetensors").read_bytes() + b"corrupt",
    )
    with pytest.raises(ValueError, match="tensor hash does not match"):
        load_auxiliary_checkpoint(loaded_model, folder, model_spec)


def _query_fusion_inputs():
    dino = torch.zeros(1, 1024, 384)
    sfnet = torch.zeros(1, 400, 2048)
    dino[0, 0, 0], dino[0, 1, 1] = 2, 4
    sfnet[0, 0, 0], sfnet[0, 1, 1] = -3, 4
    dino_mass, sfnet_mass = torch.zeros(1, 1024), torch.zeros(1, 400)
    dino_mass[0, :2] = torch.tensor([1, 1])
    sfnet_mass[0, :2] = torch.tensor([2, 1])
    return dino, sfnet, dino_mass, sfnet_mass


def test_query_fusion_preserves_hand_calculated_stream_summaries():
    model = QueryFeatureFusion()
    output = model(*_query_fusion_inputs())

    expected = torch.zeros(1, 2432)
    expected[0, :2] = torch.tensor([1, 2]) / math.sqrt(5)
    expected[0, 384:386] = torch.tensor([-6, 4]) / math.sqrt(52)
    assert output.shape == (1, 2464)
    torch.testing.assert_close(output[:, :2432], expected)

    dino, sfnet, dino_mass, sfnet_mass = _query_fusion_inputs()
    scaled = model(dino * 1e20, sfnet * 1e20, dino_mass * 1e30, sfnet_mass * 1e30)
    torch.testing.assert_close(scaled, output)


def test_query_fusion_updates_parameters_without_changing_raw_prefix_or_sources():
    torch.manual_seed(91)
    model = QueryFeatureFusion(hidden_dimension=4)
    inputs = _query_fusion_inputs()
    before = model(*inputs)
    parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    optimizer.zero_grad()
    before[:, 2432:].square().sum().backward()
    assert model.projection.weight.grad.abs().sum() > 0
    assert model.residual.weight.grad.abs().sum() > 0
    assert all(value.grad is None for value in inputs)
    optimizer.step()

    after = model(*inputs)
    assert any(not torch.equal(value, parameters[name]) for name, value in model.named_parameters())
    assert torch.equal(before[:, :2432], after[:, :2432])
    assert not torch.equal(before[:, 2432:], after[:, 2432:])


def test_query_fusion_backpropagates_from_reused_sfnet_features():
    from PIL import Image
    from pferi.semantic_correspondence import extract_sfnet_features

    class SyntheticFeatureProducer(torch.nn.Module):
        def extract_features(self, pixels):
            value = pixels.mean().reshape(1, 1, 1, 1)
            return value.expand(1, 1024, 20, 20).clone(), value.expand(1, 2048, 20, 20).clone()

    with torch.inference_mode():
        record = extract_sfnet_features(
            SyntheticFeatureProducer().eval(), Image.new("RGB", (64, 96), "white"),
        )
    dino, _, dino_mass, sfnet_mass = _query_fusion_inputs()
    sfnet = record["feature4"].flatten(2).transpose(1, 2)
    model = QueryFeatureFusion()
    output = model(dino, sfnet, dino_mass, sfnet_mass)
    output[:, 2432:].sum().backward()
    assert model.residual.bias.grad.abs().sum() > 0
    assert record["feature4"].grad is None


def test_query_fusion_is_image_local_and_follows_query_and_batch_permutations():
    model = QueryFeatureFusion(hidden_dimension=4)
    dino, sfnet, dino_mass, sfnet_mass = _query_fusion_inputs()
    inputs = [value.repeat(2, *([1] * (value.ndim - 1))) for value in
              (dino, sfnet, dino_mass, sfnet_mass)]
    inputs[2][1, :2] = torch.tensor([1, 0])
    inputs[3][1, :2] = torch.tensor([0, 1])
    output = model(*inputs)
    assert output[1, 0] == 1 and output[1, 385] == 1
    swapped = model(*(value.flip(0) for value in inputs))
    torch.testing.assert_close(swapped, output.flip(0))
    inputs[0][1] *= -1
    changed_partner = model(*inputs)
    assert torch.equal(changed_partner[0], output[0])
    assert not torch.equal(changed_partner[1], output[1])


@pytest.mark.parametrize("problem", [
    "empty_query", "negative_mass", "nonfinite_feature", "zero_pooled_vector",
    "upstream_gradient", "query_gradient", "inference_tensor", "wrong_grid",
    "wrong_dtype", "wrong_mass_shape", "different_batch",
])
def test_query_fusion_rejects_unusable_or_unbound_tensor_inputs(problem):
    inputs = list(_query_fusion_inputs())
    if problem == "empty_query":
        inputs[2].zero_()
    elif problem == "negative_mass":
        inputs[3][0, 0] = -1
    elif problem == "nonfinite_feature":
        inputs[0][0, 0, 0] = float("nan")
    elif problem == "zero_pooled_vector":
        inputs[0].zero_()
    elif problem == "upstream_gradient":
        inputs[0].requires_grad_()
    elif problem == "query_gradient":
        inputs[3].requires_grad_()
    elif problem == "inference_tensor":
        with torch.inference_mode():
            inputs[1] = inputs[1].clone()
    elif problem == "wrong_grid":
        inputs[1] = inputs[1][:, :-1]
    elif problem == "wrong_dtype":
        inputs[0] = inputs[0].double()
    elif problem == "wrong_mass_shape":
        inputs[2] = inputs[2][:, :-1]
    else:
        inputs[1] = inputs[1].repeat(2, 1, 1)
        inputs[3] = inputs[3].repeat(2, 1)
    with pytest.raises(ValueError):
        QueryFeatureFusion()(*inputs)
