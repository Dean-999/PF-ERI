import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from pferi import semantic_correspondence as semantic
from pferi._vendor.sfnet_raw.model import matching_layer, raw_correlations


class CapturingModel(nn.Module):
    def __init__(self, outputs=None):
        super().__init__()
        self.outputs = outputs
        self.inputs = []

    def forward(self, source, target):
        self.inputs.append((source.detach().clone(), target.detach().clone()))
        if self.outputs is not None:
            return self.outputs
        correlation = torch.arange(400 * 400, dtype=torch.float32).reshape(1, 400, 20, 20)
        return {
            "correlation_from_s_to_t": correlation,
            "correlation_from_t_to_s": correlation.flip(1),
            "target_feat": torch.zeros(1, 2048, 20, 20),
        }


class TinyCheckpointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extraction = nn.Module()
        self.feature_extraction.layer1 = nn.BatchNorm1d(2)
        self.adap_layer_feat3 = nn.Linear(2, 1)


class CountingFeatureExtraction(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.grad_enabled = []

    def forward(self, image_batch):
        self.calls += 1
        self.grad_enabled.append(torch.is_grad_enabled())
        feature3 = torch.nn.functional.adaptive_avg_pool2d(image_batch[:, :1], (20, 20)).expand(-1, 1024, -1, -1)
        feature4 = torch.nn.functional.adaptive_avg_pool2d(image_batch[:, :1], (10, 10)).expand(-1, 2048, -1, -1)
        return None, None, feature3, feature4


class SyntheticMatching(nn.Module):
    @staticmethod
    def L2normalize(tensor, d=1):
        return matching_layer.L2normalize(tensor, d)

    def forward(self, feature1, feature2):
        source = self.L2normalize(feature1)[:, 0].flatten(1)
        target = self.L2normalize(feature2)[:, 0].flatten(1)
        corr = torch.bmm(target.unsqueeze(2), source.unsqueeze(1)) * feature1.shape[1]
        return torch.relu(corr.view(feature1.shape[0], feature2.shape[2] * feature2.shape[3], *feature1.shape[-2:]))


def _synthetic_sfnet():
    from pferi._vendor.sfnet_raw.model import SFNetRaw

    model = SFNetRaw.__new__(SFNetRaw)
    nn.Module.__init__(model)
    model.feature_extraction = CountingFeatureExtraction()
    model.adap_layer_feat3 = nn.Identity()
    model.adap_layer_feat4 = nn.Identity()
    model.matching_layer = SyntheticMatching()
    return model.eval()


def _synthetic_image(width, height, offset):
    y, x = np.mgrid[:height, :width]
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[:, :, 0] = (x * 7 + y * 3 + offset) % 256
    pixels[:, :, 1] = (x * 2 + y * 11 + offset * 2) % 256
    return Image.fromarray(pixels)


def _state():
    return {name: value.detach().clone() for name, value in TinyCheckpointModel().state_dict().items()}


def test_raw_correlations_keep_directional_layout_normalization_and_gradients():
    source = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]], requires_grad=True)
    target = torch.tensor([[[[1.0, 1.0]], [[0.0, 1.0]]]], requires_grad=True)
    matching = matching_layer()

    source_to_target, target_to_source = raw_correlations(
        matching, source, target, source, target,
    )

    expected_s2t = torch.tensor([[[[0.894427, 0.0]], [[0.447213, 1.0]]]])
    expected_t2s = torch.tensor([[[[1.0, 0.707107]], [[0.0, 0.707107]]]])
    assert source_to_target.shape == (1, 2, 1, 2)
    assert torch.allclose(source_to_target, expected_s2t, atol=2e-5)
    assert torch.allclose(target_to_source, expected_t2s, atol=2e-5)
    assert not torch.allclose(source_to_target.flatten(2).transpose(1, 2), target_to_source.flatten(2))

    reversed_s2t, reversed_t2s = raw_correlations(
        matching, target, source, target, source,
    )
    assert torch.allclose(reversed_s2t, target_to_source)
    assert torch.allclose(reversed_t2s, source_to_target)
    (source_to_target.sum() + target_to_source.sum()).backward()
    assert source.grad is not None and torch.isfinite(source.grad).all()
    assert target.grad is not None and torch.isfinite(target.grad).all()
    assert source.grad.abs().sum() > 0 and target.grad.abs().sum() > 0


def test_per_image_features_match_pair_forward_and_reuse_each_unique_image_once():
    model = _synthetic_sfnet()
    images = [
        _synthetic_image(48, 32, 1),
        _synthetic_image(40, 56, 19),
        _synthetic_image(64, 40, 73),
    ]
    paired_ab = model(semantic._preprocess(images[0]), semantic._preprocess(images[1]))
    paired_bc = model(semantic._preprocess(images[1]), semantic._preprocess(images[2]))
    assert model.feature_extraction.calls == 4
    model.feature_extraction.calls = 0
    model.feature_extraction.grad_enabled.clear()

    with torch.inference_mode():
        records = [semantic.extract_sfnet_features(model, image) for image in images]
        reused_ab = semantic.correlate_sfnet_features(model, records[0], records[1])
        reused_bc = semantic.correlate_sfnet_features(model, records[1], records[2])
        reused_ca = semantic.correlate_sfnet_features(model, records[2], records[0])
        reversed_ab = semantic.correlate_sfnet_features(model, records[1], records[0])
    assert model.feature_extraction.calls == len(images)
    assert model.feature_extraction.grad_enabled == [False] * len(images)
    assert all(record["method_version"] == semantic.FEATURE_METHOD_VERSION for record in records)
    assert records[0]["native_size"] == [48, 32]
    assert records[0]["network_size"] == [320, 320]
    assert records[0]["feature_grid_hw"] == [20, 20]
    assert records[0]["feature3"].shape == (1, 1024, 20, 20)
    assert records[0]["feature4"].shape == (1, 2048, 20, 20)
    assert not torch.equal(records[0]["feature3"], records[1]["feature3"])
    assert all(
        not torch.is_inference(record[key]) and not record[key].requires_grad
        for record in records for key in ("feature3", "feature4")
    )

    assert model.feature_extraction.calls == len(images)
    for paired, reused in ((paired_ab, reused_ab), (paired_bc, reused_bc)):
        assert torch.equal(paired["correlation_from_s_to_t"], reused["correlation_from_s_to_t"])
        assert torch.equal(paired["correlation_from_t_to_s"], reused["correlation_from_t_to_s"])
        assert torch.equal(paired["target_feat"], reused["target_feat"])

    assert torch.allclose(reversed_ab["correlation_from_s_to_t"], reused_ab["correlation_from_t_to_s"])
    assert torch.allclose(reversed_ab["correlation_from_t_to_s"], reused_ab["correlation_from_s_to_t"])
    assert not torch.allclose(
        reused_ab["correlation_from_s_to_t"].flatten(2).transpose(1, 2),
        reused_ab["correlation_from_t_to_s"].flatten(2),
    )
    assert all(
        not torch.is_inference(reused_ca[key]) and not reused_ca[key].requires_grad
        for key in ("correlation_from_s_to_t", "correlation_from_t_to_s", "target_feat")
    )


@pytest.mark.parametrize(
    ("field", "value", "exception"),
    [
        ("method_version", "other", ValueError),
        ("network_size", [319, 320], ValueError),
        ("feature_grid_hw", [19, 20], ValueError),
        ("native_size", [0, 20], ValueError),
        ("native_size", [20, -1], ValueError),
        ("feature3", torch.zeros(1, 1024, 19, 20), ValueError),
        ("feature4", torch.zeros(1, 2048, 20, 19), ValueError),
        ("feature3", torch.zeros(1, 1024, 20, 20, dtype=torch.float64), TypeError),
        ("feature4", torch.full((1, 2048, 20, 20), float("inf")), ValueError),
        ("feature3", torch.empty(1, 1024, 20, 20, device="meta"), ValueError),
    ],
)
def test_correlate_rejects_invalid_external_feature_records(field, value, exception):
    model = _synthetic_sfnet()
    record = semantic.extract_sfnet_features(model, _synthetic_image(32, 40, 9))
    malformed = dict(record)
    malformed[field] = value

    with pytest.raises(exception):
        semantic.correlate_sfnet_features(model, malformed, record)


def test_feature_reuse_rejects_training_children_and_malformed_extractor_outputs():
    model = _synthetic_sfnet()
    image = _synthetic_image(36, 44, 13)
    model.feature_extraction.train()
    with pytest.raises(ValueError, match="eval-mode"):
        semantic.extract_sfnet_features(model, image)
    record = semantic.extract_sfnet_features(model.eval(), image)
    model.feature_extraction.train()
    with pytest.raises(ValueError, match="eval-mode"):
        semantic.correlate_sfnet_features(model, record, record)

    model.eval()
    feature3 = torch.zeros(1, 1024, 20, 20)
    feature4 = torch.zeros(1, 2048, 20, 20)
    malformed_outputs = [
        (torch.zeros(1, 1024, 19, 20), feature4, ValueError),
        (feature3.double(), feature4, TypeError),
        (torch.full_like(feature3, float("nan")), feature4, ValueError),
        (torch.empty(1, 1024, 20, 20, device="meta"), feature4, ValueError),
    ]
    for bad_feature3, bad_feature4, exception in malformed_outputs:
        model.extract_features = lambda _image, a=bad_feature3, b=bad_feature4: (a, b)
        with pytest.raises(exception):
            semantic.extract_sfnet_features(model, image)


def test_preprocessing_uses_area_rgb_normalization_and_retains_all_matrix_entries():
    source_pixels = np.zeros((320, 640, 3), dtype=np.uint8)
    source_pixels[:, ::2, 0] = 255
    target_pixels = np.zeros((640, 320, 3), dtype=np.uint8)
    target_pixels[::2, :, 2] = 255
    model = CapturingModel()

    result = semantic.extract_sfnet_raw(
        model, Image.fromarray(source_pixels), Image.fromarray(target_pixels),
    )

    assert len(model.inputs) == 1
    source_tensor, target_tensor = model.inputs[0]
    assert source_tensor.shape == target_tensor.shape == (1, 3, 320, 320)
    assert torch.isclose(source_tensor[0, 0, 10, 100], torch.tensor((0.5 - 0.485) / 0.229))
    assert torch.isclose(target_tensor[0, 2, 100, 10], torch.tensor((0.5 - 0.406) / 0.225))
    assert result["source_native_size"] == [640, 320]
    assert result["target_native_size"] == [320, 640]
    assert result["network_size"] == [320, 320]
    assert result["feature_grid_hw"] == [20, 20]
    assert result["tensor_layout"]["correlation_from_s_to_t"] == "B,TARGET_FLAT_YX,SOURCE_Y,SOURCE_X"
    assert result["tensor_layout"]["correlation_from_t_to_s"] == "B,SOURCE_FLAT_YX,TARGET_Y,TARGET_X"
    assert result["correlation_from_s_to_t"].numel() == 400 * 400
    assert result["correlation_from_t_to_s"].numel() == 400 * 400
    full_matrix = torch.arange(400 * 400, dtype=torch.float32).reshape(1, 400, 20, 20)
    assert torch.equal(result["correlation_from_s_to_t"], full_matrix)
    assert torch.equal(result["correlation_from_t_to_s"], full_matrix.flip(1))


@pytest.mark.parametrize(
    ("field", "value", "exception", "message"),
    [
        ("correlation_from_s_to_t", torch.zeros(1, 399, 20, 20), ValueError, "correlations must have shape"),
        ("correlation_from_t_to_s", torch.full((1, 400, 20, 20), float("nan")), ValueError, "must be finite"),
        ("target_feat", torch.zeros(1, 2048, 19, 20), ValueError, "target_feat must have shape"),
        ("target_feat", torch.zeros(1, 2048, 20, 20, dtype=torch.float64), TypeError, "must be a float32 tensor"),
    ],
)
def test_extraction_rejects_nonfinite_and_malformed_outputs(field, value, exception, message):
    output = {
        "correlation_from_s_to_t": torch.zeros(1, 400, 20, 20),
        "correlation_from_t_to_s": torch.zeros(1, 400, 20, 20),
        "target_feat": torch.zeros(1, 2048, 20, 20),
    }
    output[field] = value
    with pytest.raises(exception, match=message):
        semantic.extract_sfnet_raw(CapturingModel(output), Image.new("RGB", (32, 48)), Image.new("RGB", (48, 32)))


def test_extraction_requires_rgb_pil_images():
    with pytest.raises(ValueError, match="must be RGB"):
        semantic.extract_sfnet_raw(CapturingModel(), Image.new("L", (32, 32)), Image.new("RGB", (32, 32)))


@pytest.mark.parametrize("malformation", ["missing_batch_norm_buffer", "unexpected_key", "shape", "dtype", "nonfinite"])
def test_checkpoint_state_is_validated_before_strict_loading(tmp_path, monkeypatch, malformation):
    state = _state()
    if malformation == "missing_batch_norm_buffer":
        state.pop("feature_extraction.layer1.num_batches_tracked")
    elif malformation == "unexpected_key":
        state["unexpected.weight"] = torch.ones(1)
    elif malformation == "shape":
        state["adap_layer_feat3.weight"] = torch.ones(2, 2)
    elif malformation == "dtype":
        state["adap_layer_feat3.weight"] = state["adap_layer_feat3.weight"].double()
    else:
        state["adap_layer_feat3.weight"].fill_(float("nan"))
    checkpoint = tmp_path / "malformed.pth"
    torch.save({"state_dict": state}, checkpoint)

    model = TinyCheckpointModel()
    calls = []
    model.load_state_dict = lambda *args, **kwargs: calls.append((args, kwargs))
    monkeypatch.setattr(semantic, "_new_model", lambda: model)
    with pytest.raises(ValueError):
        semantic.load_sfnet_raw(checkpoint)
    assert calls == []


def _register_legacy_record_modules(monkeypatch, names):
    admin = types.ModuleType("admin")
    stats = types.ModuleType("admin.stats")
    admin.stats = stats
    monkeypatch.setitem(sys.modules, "admin", admin)
    monkeypatch.setitem(sys.modules, "admin.stats", stats)
    for name in names:
        record = type(name, (), {"__module__": "admin.stats"})
        setattr(stats, name, record)
    return stats


def test_weights_only_loader_allows_only_observed_inert_training_records(tmp_path, monkeypatch):
    stats = _register_legacy_record_modules(monkeypatch, ("AverageMeter", "StatValue"))
    expected_state = _state()
    checkpoint = tmp_path / "wrapped.pth"
    torch.save({
        "epoch": 3,
        "actor_type": "SemanticMatchActor",
        "net_type": "SFNet",
        "state_dict": expected_state,
        "training_logs": [stats.AverageMeter(), stats.StatValue()],
    }, checkpoint)
    monkeypatch.setattr(semantic, "_new_model", TinyCheckpointModel)

    loaded = semantic.load_sfnet_raw(checkpoint)

    assert not loaded.training
    assert all(parameter.device.type == "cpu" and parameter.dtype == torch.float32 for parameter in loaded.parameters())
    assert all(parameter.requires_grad for parameter in loaded.adap_layer_feat3.parameters())
    assert all(torch.equal(value, expected_state[name]) for name, value in loaded.state_dict().items())
    assert not hasattr(loaded, "training_logs")


def test_weights_only_loader_rejects_unobserved_custom_record_globals(tmp_path, monkeypatch):
    stats = _register_legacy_record_modules(monkeypatch, ("AverageMeter", "UnknownRecord"))
    checkpoint = tmp_path / "unknown-record.pth"
    torch.save({
        "state_dict": _state(),
        "training_logs": [stats.AverageMeter(), stats.UnknownRecord()],
    }, checkpoint)
    monkeypatch.setattr(semantic, "_new_model", TinyCheckpointModel)

    with pytest.raises(ValueError, match="cannot be safely loaded"):
        semantic.load_sfnet_raw(checkpoint)


def test_weights_only_loader_accepts_bare_state_mapping(tmp_path, monkeypatch):
    expected_state = _state()
    checkpoint = tmp_path / "bare.pth"
    torch.save(expected_state, checkpoint)
    monkeypatch.setattr(semantic, "_new_model", TinyCheckpointModel)

    loaded = semantic.load_sfnet_raw(checkpoint)

    assert all(torch.equal(value, expected_state[name]) for name, value in loaded.state_dict().items())
