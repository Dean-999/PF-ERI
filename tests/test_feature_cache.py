import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pferi import legacy_probe, matcher
from pferi.data.feature_cache import load_saved_image_cache


_PROCESSOR_CONFIG = {
    "resize": [440, 440], "interpolation": "bilinear", "antialias": True,
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(folder):
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in folder.rglob("*") if path.is_file()}


def _retrieval_cache(folder, *, image_ids=("img_a", "img_b"), features=None,
                     revision=None, crop_paths=None):
    folder.mkdir(parents=True)
    rows = []
    for index, image_id in enumerate(image_ids):
        crop_path = crop_paths[index] if crop_paths is not None else f"crops/{image_id}.png"
        if not crop_path.startswith("../"):
            target = folder / crop_path
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), (index + 10, 30, 50)).save(target)
            crop_hash = _sha256(target)
        else:
            crop_hash = "a" * 64
        rows.append({
            "image_id": image_id, "status": "READY", "source_path": f"source/{image_id}.jpg",
            "original_path": f"/old/archive/{image_id}.jpg", "original_sha256": "b" * 64,
            "individual_id": f"individual_{index}", "crop_path": crop_path,
            "crop_sha256": crop_hash, "pixel_box": [1, 2, 5, 5], "crop_size": [4, 3],
        })

    manifest = {
        "schema_version": "m4.retrieval.manifest.1",
        "config": {"crop_method": "source_mask_native_bounding_rectangle"},
        "images": rows,
    }
    manifest_path = folder / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if features is None:
        features = np.arange(len(image_ids) * 2152, dtype=np.float32).reshape(len(image_ids), 2152) + 1
    np.savez_compressed(folder / "miewid_embeddings.npz",
                        image_ids=np.asarray(image_ids), features=features)
    results = {
        "schema_version": "m4.retrieval.results.1",
        "manifest_sha256": _sha256(manifest_path),
        "models": {"miewid": {
            "status": "COMPLETED",
            "embeddings": {"path": "miewid_embeddings.npz", "sha256": _sha256(folder / "miewid_embeddings.npz")},
            "model_config": {
                "model_id": matcher.MIEWID_MODEL_ID,
                "revision": revision or matcher.MIEWID_MODEL_REVISION,
                "embedding_dimension": 2152,
                "feature": "official_extract_feat_backbone_GeM_batchnorm",
                "device": "cpu", "dtype": "float32", "processor_config": _PROCESSOR_CONFIG,
            },
        }},
    }
    (folder / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return manifest, results


def _legacy_probe_cache(folder):
    folder.mkdir(parents=True)
    display_images = {
        "legacy-review-image-1": {"path": "reviewed/old-lynx.png", "sha256": "c" * 64},
        "legacy-review-image-2": {"path": "reviewed/old-lynx-2.png", "sha256": "d" * 64},
    }
    plan = {
        "schema_version": "pferi.legacy_probe_plan.1",
        "config": {"input_condition": "LEGACY_ENHANCED_FULL_FRAME"},
        "bindings": {"display_images": display_images},
    }
    plan_path = folder / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    features_path = folder / "features.npz"
    np.savez_compressed(
        features_path,
        image_ids=np.asarray(list(display_images)),
        features=np.ones((2, 2152), dtype=np.float32),
    )
    run = {
        "schema_version": "pferi.legacy_probe_run.1",
        "pipeline_version": legacy_probe.PROBE_VERSION,
        "status": "COMPLETED", "plan_sha256": _sha256(plan_path),
        "artifacts": {"features.npz": _sha256(features_path)},
        "encoder": {
            "model_id": matcher.MIEWID_MODEL_ID,
            "revision": matcher.MIEWID_MODEL_REVISION,
            "feature": "official_extract_feat_backbone_GeM_batchnorm",
            "embedding_dimension": 2152,
            "device": "cpu", "dtype": "float32", "processor_config": _PROCESSOR_CONFIG,
        },
    }
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")


def test_retrieval_cache_returns_joined_rows_and_reads_without_changes(tmp_path):
    folder = tmp_path / "retrieval"
    _retrieval_cache(folder)
    before = _snapshot(folder)

    cache = load_saved_image_cache(folder, kind="retrieval")

    assert cache["input_condition"] == "DATASET_MASK_BBOX_NATIVE_RGB"
    assert cache["image_records"]["img_b"] == {
        "row_index": 1, "source_path": "source/img_b.jpg", "individual_id": "individual_1",
        "source_image_sha256": "b" * 64, "crop_path": "crops/img_b.png",
        "crop_sha256": _sha256(folder / "crops/img_b.png"),
        "pixel_box": [1, 2, 5, 5], "crop_size": [4, 3],
    }
    with np.load(folder / "miewid_embeddings.npz", allow_pickle=False) as saved:
        assert np.array_equal(cache["features"][cache["image_records"]["img_b"]["row_index"]],
                              saved["features"][1])
    assert set(cache) == {
        "kind", "folder", "input_condition", "model_id", "revision", "processor_config",
        "feature_name", "embedding_dimension", "image_records", "features", "artifact_bindings",
    }
    assert before == _snapshot(folder)


def test_legacy_cache_preserves_enhanced_condition_and_unmapped_identity(tmp_path):
    folder = tmp_path / "probe"
    _legacy_probe_cache(folder)
    before = _snapshot(folder)

    cache = load_saved_image_cache(folder, kind="legacy_probe")

    assert cache["input_condition"] == "LEGACY_ENHANCED_FULL_FRAME"
    assert "legacy-review-image-1" in cache["image_records"]
    assert cache["image_records"]["legacy-review-image-1"] == {
        "row_index": 0, "source_path": "reviewed/old-lynx.png", "individual_id": None,
        "source_image_sha256": "c" * 64, "crop_path": None, "crop_sha256": None,
        "pixel_box": None, "crop_size": None,
    }
    assert before == _snapshot(folder)


def test_legacy_cache_rejects_native_condition_relabeling(tmp_path):
    folder = tmp_path / "probe"
    _legacy_probe_cache(folder)
    plan_path = folder / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["config"]["input_condition"] = "DATASET_MASK_BBOX_NATIVE_RGB"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    run_path = folder / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["plan_sha256"] = _sha256(plan_path)
    run_path.write_text(json.dumps(run), encoding="utf-8")

    with pytest.raises(ValueError, match="input condition is incompatible"):
        load_saved_image_cache(folder, kind="legacy_probe")


def test_legacy_revision_must_match_pinned_miewid(tmp_path):
    folder = tmp_path / "probe"
    _legacy_probe_cache(folder)
    run_path = folder / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["encoder"]["revision"] = "some-other-revision"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    with pytest.raises(ValueError, match="revision"):
        load_saved_image_cache(folder, kind="legacy_probe")


def test_duplicate_retrieval_feature_ids_are_rejected(tmp_path):
    folder = tmp_path / "retrieval"
    _retrieval_cache(folder, image_ids=("img_a", "img_a"))

    with pytest.raises(ValueError, match="duplicate image IDs"):
        load_saved_image_cache(folder, kind="retrieval")


def test_changed_retrieval_feature_archive_is_rejected(tmp_path):
    folder = tmp_path / "retrieval"
    _retrieval_cache(folder)
    with (folder / "miewid_embeddings.npz").open("ab") as handle:
        handle.write(b"changed")

    with pytest.raises(ValueError, match="MiewID embeddings artifact changed"):
        load_saved_image_cache(folder, kind="retrieval")


def test_changed_retrieval_manifest_is_rejected(tmp_path):
    folder = tmp_path / "retrieval"
    _retrieval_cache(folder)
    with (folder / "manifest.json").open("a", encoding="utf-8") as handle:
        handle.write(" ")

    with pytest.raises(ValueError, match="manifest artifact changed"):
        load_saved_image_cache(folder, kind="retrieval")


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (np.full((2, 2152), np.nan, dtype=np.float32), "finite"),
        (np.ones((2, 2152), dtype=np.float64), "float32"),
        (np.ones((2, 2151), dtype=np.float32), "Nx2152"),
        (np.vstack((np.ones(2152), np.zeros(2152))).astype(np.float32), "nonzero norms"),
    ],
)
def test_invalid_retrieval_feature_arrays_are_rejected(tmp_path, features, message):
    _retrieval_cache(tmp_path / "retrieval", features=features)
    with pytest.raises(ValueError, match=message):
        load_saved_image_cache(tmp_path / "retrieval", kind="retrieval")


def test_retrieval_revision_must_match_pinned_miewid(tmp_path):
    folder = tmp_path / "retrieval"
    _retrieval_cache(folder, revision="some-other-revision")

    with pytest.raises(ValueError, match="revision"):
        load_saved_image_cache(folder, kind="retrieval")


def test_retrieval_crop_paths_cannot_escape_cache_folder(tmp_path):
    folder = tmp_path / "retrieval"
    _retrieval_cache(folder, image_ids=("img_a",), crop_paths=("../outside.png",))

    with pytest.raises(ValueError, match="escapes its cache folder"):
        load_saved_image_cache(folder, kind="retrieval")


def test_retrieval_manifest_hash_must_bind_results(tmp_path):
    folder = tmp_path / "retrieval"
    _retrieval_cache(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["selection_note"] = "changed"
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest artifact changed"):
        load_saved_image_cache(folder, kind="retrieval")
