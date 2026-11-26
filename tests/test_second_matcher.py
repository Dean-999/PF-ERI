import json
import sys
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from pferi import second_matcher


def test_preprocess_returns_finite_float_torch_chw_rgb():
    torch = pytest.importorskip("torch")
    pixels = np.empty((5, 7, 3), dtype=np.uint8)
    pixels[...] = (32, 96, 224)

    result = second_matcher.preprocess(Image.fromarray(pixels, mode="RGB"))

    assert isinstance(result, torch.Tensor)
    assert result.shape == (3, 384, 384)
    assert result.dtype == torch.float32
    assert torch.isfinite(result).all()
    assert torch.all(result.std(dim=(1, 2)) == 0)
    expected = torch.tensor([32, 96, 224], dtype=torch.float32).div(255).sub(0.5).div(0.5)
    torch.testing.assert_close(result.mean(dim=(1, 2)), expected, rtol=0, atol=1e-7)


def _install_tiny_local_model(monkeypatch, tmp_path, *, omit_key=None, training_checkpoint=False):
    torch = pytest.importorskip("torch")
    snapshot = tmp_path / "local-model"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps({"num_classes": 0}), encoding="utf-8")
    expected = torch.nn.Linear(2, 2)
    state = expected.state_dict()
    if omit_key is not None:
        state = {key: value for key, value in state.items() if key != omit_key}
    if training_checkpoint:  # the published file wraps the weights with optimizer and scheduler state
        state = {"model": state, "objective": {}, "optimizer": {}, "epoch": 3, "scheduler": {}, "rng_states": []}
    torch.save(state, snapshot / "pytorch_model.bin")

    hub = ModuleType("huggingface_hub")
    download_calls = []

    def snapshot_download(*args, **kwargs):
        download_calls.append((args, kwargs))
        return str(snapshot)

    hub.snapshot_download = snapshot_download
    timm = ModuleType("timm")
    timm.__version__ = "synthetic"
    timm.create_model = lambda *_args, **_kwargs: torch.nn.Linear(2, 2)
    models = ModuleType("timm.models")
    swin = ModuleType("timm.models.swin_transformer")
    swin.checkpoint_filter_fn = lambda checkpoint, _model: checkpoint.get("model", checkpoint)
    models.swin_transformer = swin
    timm.models = models
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "timm", timm)
    monkeypatch.setitem(sys.modules, "timm.models", models)
    monkeypatch.setitem(sys.modules, "timm.models.swin_transformer", swin)
    return expected, download_calls


def test_load_model_uses_local_checkpoint_and_returns_provenance(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    expected, download_calls = _install_tiny_local_model(monkeypatch, tmp_path)

    model, provenance = second_matcher.load_model()

    assert isinstance(model, torch.nn.Module)
    assert not model.training
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert all(torch.equal(model.state_dict()[key], value) for key, value in expected.state_dict().items())
    assert isinstance(provenance, dict) and provenance
    assert download_calls == [((second_matcher.REPO_ID,), {"revision": second_matcher.REVISION})]
    assert provenance["repo_id"] == second_matcher.REPO_ID
    assert provenance["revision"] == second_matcher.REVISION
    assert set(provenance["snapshot_sha256"]) == {"config.json", "pytorch_model.bin"}
    assert provenance["timm_version"] == "synthetic"


def test_load_model_reads_weights_from_a_training_checkpoint(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    expected, _ = _install_tiny_local_model(monkeypatch, tmp_path, training_checkpoint=True)

    model, _ = second_matcher.load_model()

    assert all(torch.equal(model.state_dict()[key], value) for key, value in expected.state_dict().items())


def test_load_model_rejects_a_training_checkpoint_with_mismatched_weights(monkeypatch, tmp_path):
    _install_tiny_local_model(monkeypatch, tmp_path, omit_key="bias", training_checkpoint=True)

    with pytest.raises(RuntimeError, match="Missing key|missing key"):
        second_matcher.load_model()


def test_load_model_rejects_strict_checkpoint_mismatch(monkeypatch, tmp_path):
    _install_tiny_local_model(monkeypatch, tmp_path, omit_key="bias")

    with pytest.raises(RuntimeError, match="Missing key|missing key"):
        second_matcher.load_model()


def test_extract_and_load_shard_preserve_successes_failures_and_resume(monkeypatch, tmp_path):
    ids = ["img-a", "img-b", "img-c"]
    model_provenance = {"model": "synthetic"}
    inputs_sha256 = "a" * 64
    calls = []

    def embed(image_id):
        calls.append(image_id)
        if image_id == "img-b":
            raise OSError("synthetic image read failure")
        return np.array([[1.0, 0.0]], dtype=np.float32)

    folder = tmp_path / "features"
    write_record = second_matcher._atomic_write_json
    write_order = []

    def record_after_features(record, path):
        assert (folder / "shard_00000.npz").is_file()
        assert not path.exists()
        write_order.append(path.name)
        if len(write_order) == 1:
            raise RuntimeError("synthetic completion record write failure")
        write_record(record, path)

    monkeypatch.setattr(second_matcher, "_atomic_write_json", record_after_features)
    with pytest.raises(RuntimeError, match="completion record write failure"):
        second_matcher.extract_shard(
            folder, 0, ids, embed, model_provenance, inputs_sha256,
        )
    npz_path = folder / "shard_00000.npz"
    record_path = folder / "shard_00000.json"
    assert npz_path.is_file() and not record_path.exists()

    completion = second_matcher.extract_shard(
        folder, 0, ids, embed, model_provenance, inputs_sha256,
    )
    assert npz_path.is_file() and record_path.is_file()
    assert calls == ids * 2
    assert write_order == ["shard_00000.json", "shard_00000.json"]

    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["expected_image_ids"] == ids
    assert record["feature_image_ids"] == ["img-a", "img-c"]
    assert set(record["failures"]) == {"img-b"}
    assert record["inputs_sha256"] == inputs_sha256
    assert len(record["features_sha256"]) == 64
    assert record["timings"]
    assert isinstance(completion, dict)

    embeddings, failures, loaded_provenance, records = second_matcher.load_shards(
        folder, ids, inputs_sha256,
    )
    assert set(embeddings) == {"img-a", "img-c"}
    np.testing.assert_array_equal(embeddings["img-a"], np.array([1.0, 0.0], dtype=np.float32))
    assert failures["img-b"]["status"] == "FAILED"
    assert loaded_provenance == model_provenance
    assert records == [record]

    def must_not_recompute(_image_id):
        pytest.fail("a valid saved shard should resume without embedding again")

    second = second_matcher.extract_shard(
        folder, 0, ids, must_not_recompute, model_provenance, inputs_sha256,
    )
    assert isinstance(second, dict)
    assert calls == ids * 2


def test_load_shards_rejects_feature_file_hash_tampering(tmp_path):
    ids = ["img-a"]
    second_matcher.extract_shard(
        tmp_path, 0, ids, lambda _image_id: np.array([[1.0, 0.0]], dtype=np.float32),
        {"model": "synthetic"}, "b" * 64,
    )
    path = tmp_path / "shard_00000.npz"
    with path.open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises((ValueError, OSError), match="sha256|hash|changed|corrupt|tamper"):
        second_matcher.load_shards(tmp_path, ids, "b" * 64)


def test_score_pairs_uses_image_a_image_b_and_counts_failed_endpoints():
    embeddings = {
        "img-a": np.array([3.0, 4.0]),
        "img-c": np.array([6.0, 8.0]),
    }
    failures = {"img-b": {"status": "FAILED", "stage": "embed", "reason": "unreadable"}}
    pairs = [
        {"pair_id": "valid", "image_a": "img-a", "image_b": "img-c"},
        {"pair_id": "failed", "image_a": "img-a", "image_b": "img-b"},
    ]

    scored, counts = second_matcher.score_pairs(pairs, embeddings, failures)

    assert len(scored) == 1
    assert scored[0]["pair_id"] == "valid"
    assert scored[0]["score"] == pytest.approx(1.0)
    assert counts["planned"] == 2
    assert counts["scored"] == 1
    assert counts["failed_endpoint"] == 1


def test_decompose_compares_both_matchers_on_the_same_four_cells(monkeypatch):
    categories = {
        "SS": "SAME_FLANK", "SO": "OPPOSITE_FLANK",
        "DS": "SAME_FLANK", "DO": "OPPOSITE_FLANK",
    }
    pairs, embeddings, pose_sides = [], {}, {}
    predictions_by_role = {"FIT": {}, "TUNE": {}}
    for role in ("FIT", "TUNE"):
        for cell, category in categories.items():
            image_a, image_b = f"{role}_{cell}_a", f"{role}_{cell}_b"
            same_identity = cell[0] == "S"
            pair_id = f"{role}_{cell}"
            pairs.append({
                "pair_id": pair_id, "role": role, "image_a": image_a, "image_b": image_b,
                "identity_a": f"animal-{role}-a",
                "identity_b": f"animal-{role}-a" if same_identity else f"animal-{role}-b",
                "pair_class": "SAME_IDENTITY" if same_identity else "DIFFERENT_IDENTITY",
                "score": 0.9 if role == "TUNE" and cell == "DS" else 0.1 * (len(pairs) + 1),
            })
            first, second = {
                "SS": ([1.0, 0.0], [1.0, 0.0]),
                "SO": ([1.0, 0.0], [0.0, 1.0]),
                "DS": ([1.0, 0.0], [1.0, 0.0]),
                "DO": ([1.0, 0.0], [0.0, -1.0]),
            }[cell]
            embeddings[image_a], embeddings[image_b] = np.array(first), np.array(second)
            pose_sides[image_a] = "LEFT"
            pose_sides[image_b] = "LEFT" if category == "SAME_FLANK" else "RIGHT"
            for image_id, side in ((image_a, "LEFT"),
                                   (image_b, "LEFT" if category == "SAME_FLANK" else "RIGHT")):
                predictions_by_role[role][image_id] = {
                    "side_probabilities": {
                        name: float(name == side) for name in ("LEFT", "RIGHT", "FRONT", "REAR", "OTHER")
                    },
                    "flank_yes_probability": 1.0,
                }

    real_decomposition = second_matcher.flank_shortcut.decomposition
    calls = []

    def observe_decomposition(selected, assigned, *, threshold):
        assert threshold is None
        calls.append(([pair["pair_id"] for pair in selected], list(assigned)))
        return real_decomposition(selected, assigned, threshold=threshold)

    monkeypatch.setattr(second_matcher.flank_shortcut, "decomposition", observe_decomposition)
    analyses, counts = second_matcher.decompose(
        pairs, embeddings, {}, predictions_by_role, pose_sides,
    )

    assert len(calls) == 10
    assert list(analyses) == [
        "s1_FIT", "s1_TUNE", "pose_FIT_and_TUNE", "pose_FIT", "pose_TUNE",
    ]
    for mega, miewid in zip(calls[::2], calls[1::2]):
        assert mega == miewid
        assert len(set(mega[1])) == 2
    assert counts["FIT"] == {"planned": 4, "scored": 4, "failed_endpoint": 0}
    assert counts["TUNE"] == {"planned": 4, "scored": 4, "failed_endpoint": 0}
    expected_cells = {"SS": 1, "SO": 1, "DS": 1, "DO": 1}
    fit_mega = analyses["s1_FIT"]["MegaDescriptor"]
    fit_miewid = analyses["s1_FIT"]["MiewID"]
    assert fit_mega["pairs"] == fit_miewid["pairs"] == expected_cells
    assert fit_mega["threshold"] is fit_miewid["threshold"] is None
    assert fit_mega["rank"]["flank_among_strangers"]["point"] == 1.0
    assert fit_miewid["rank"]["flank_among_strangers"]["point"] == 0.0
    assert fit_mega["outcome"] == "FLANK_BONUS_PRESENT"
    assert fit_miewid["outcome"] == "NOT_PRESENT"
    pooled_miewid = analyses["pose_FIT_and_TUNE"]["MiewID"]
    lower, upper = pooled_miewid["rank"]["flank_among_strangers"]["interval_95"]
    assert lower < 0.5 < upper
    assert pooled_miewid["outcome"] == "INCONCLUSIVE"


def test_load_model_converts_an_old_layout_swin_training_checkpoint_with_real_timm(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    import re

    from timm.models.swin_transformer import SwinTransformer

    def tiny():
        torch.manual_seed(0)
        return SwinTransformer(img_size=32, patch_size=4, window_size=4, embed_dim=8, depths=(2, 2),
                               num_heads=(1, 1), num_classes=0)

    expected = tiny()
    old_layout = {}
    for key, value in expected.state_dict().items():
        # Older timm stored each downsample at the end of the previous stage and saved index buffers.
        key = re.sub(r"layers\.(\d+)\.downsample", lambda m: f"layers.{int(m.group(1)) - 1}.downsample", key)
        old_layout[key] = value
    old_layout["layers.0.blocks.0.attn.relative_position_index"] = torch.zeros(16, 16, dtype=torch.long)
    snapshot = tmp_path / "local-model"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps({"num_classes": 0}), encoding="utf-8")
    torch.save({"model": old_layout, "objective": {}, "optimizer": {}, "epoch": 1, "scheduler": {},
                "rng_states": []}, snapshot / "pytorch_model.bin")
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *_args, **_kwargs: str(snapshot)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(timm, "create_model", lambda *_args, **_kwargs: tiny().apply(
        lambda module: [torch.nn.init.zeros_(p) for p in module.parameters(recurse=False)]))

    model, _ = second_matcher.load_model()

    assert all(torch.equal(model.state_dict()[key], value) for key, value in expected.state_dict().items())
