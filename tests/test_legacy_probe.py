import builtins
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pferi import legacy_probe as probe
from pferi.data.core import sha256_file
from pferi.data.legacy import NUMERIC_FIELDS


def _synthetic_inputs(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    pairs, images = [], {}
    for index in range(6):
        endpoints = {}
        for side_index, side in enumerate(("left", "right")):
            image_id = f"image_{index}_{side}"
            path = root / f"{image_id}.png"
            pixels = np.random.default_rng(index * 2 + side_index).integers(20, 230, (12, 13, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            images[image_id] = {"path": path.name, "sha256": sha256_file(path)}
            endpoints[side] = {"image": {
                "image_id": image_id,
                "provider_binding": {
                    "individual_id": f"identity_{index}" if index % 2 == 0 else image_id,
                    "source": ("foe_bohemia", "foe_carpaths", "snpa")[index % 3],
                },
            }}
        response = {
            **{field: str(round(0.1 + index * 0.05, 2)) for field in NUMERIC_FIELDS},
            "viewpoint_compatibility_class": probe.VIEW_CLASSES[index % 3],
            "technical_problem_flag": "no",
        }
        pairs.append({
            "raw_linkage": {"canonical_pair_id": f"pair_{index}"},
            "annotation_packet_id": f"packet_{index}", **endpoints,
            "raw_annotations": {"annotator_a": response, "annotator_b": copy.deepcopy(response)},
        })
    folds = []
    for fold in range(3):
        folds.append({"fold": f"fold_{fold + 1}", "pair_ids_by_role": {
            "validation": [f"pair_{i}" for i in range(6) if i // 2 == fold],
            "fitting": [f"pair_{i}" for i in range(6) if i // 2 != fold],
            "excluded_cross_role": [],
        }})
    legacy = {"pairs": pairs, "source_root": str(root), "verified_display_files": images}
    config = {
        "input_condition": probe.INPUT_CONDITION, "seed": 20261019,
        "training": probe.TRAINING, "budget": probe.BUDGET,
        "legacy_root": str(root), "resources_config": str(tmp_path / "resources.yaml"),
    }
    (tmp_path / "resources.yaml").write_text(json.dumps({"paths": {"image_root": str(root)}}))
    prepared = {"allocation": {"folds": folds, "never_validated_pair_ids": []},
                "bindings": {"model_cache": "synthetic-unused", "source_root": str(root)}}
    monkeypatch.setattr(probe, "check_probe", lambda path: (config, legacy, prepared))
    monkeypatch.setattr(probe.matcher, "miewid_model_config", lambda path: {
        "model_id": "SYNTHETIC_TEST_DOUBLE", "revision": "synthetic", "embedding_dimension": 2152,
    })
    monkeypatch.setattr(probe.matcher, "load_miewid_model", lambda path: object())
    calls = []

    def extract(models, batch):
        calls.append(hashlib.sha256(np.asarray(batch[0]).tobytes()).hexdigest())
        rng = np.random.default_rng(int(np.asarray(batch[0]).sum()))
        return rng.normal(size=(1, 2152)).astype(np.float32)

    monkeypatch.setattr(probe.matcher, "extract_miewid_features", extract)
    return legacy, calls


def _snapshot(path):
    return {str(item.relative_to(path)): item.read_bytes() for item in path.rglob("*") if item.is_file()}


def test_synthetic_probe_persists_models_scaling_predictions_and_rebuilds_report(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    legacy, calls = _synthetic_inputs(tmp_path, monkeypatch)
    before = _snapshot(Path(legacy["source_root"]))
    folder = tmp_path / "run"
    report = probe.run_probe(tmp_path / "unused.yaml", folder)
    run = json.loads((folder / "run.json").read_text())
    assert run["status"] == "COMPLETED"
    assert len(run["fits"]) == 6 and all(item["epochs"] == 100 for item in run["fits"])
    assert len(calls) == len(set(calls)) == 12
    assert report["population"]["validation_pair_count"] == 6
    assert report == probe.regenerate_report(folder)
    assert before == _snapshot(Path(legacy["source_root"]))
    from pferi.evidence import load_checkpoint
    _, metadata = load_checkpoint(folder / "fold_1_quality.pt")
    with np.load(folder / "features.npz", allow_pickle=False) as cache:
        fitting_ids = {pair[side]["image"]["image_id"] for pair in legacy["pairs"][2:] for side in ("left", "right")}
        indices = [i for i, name in enumerate(cache["image_ids"]) if name in fitting_ids]
        expected_mean = cache["quality"][indices].mean(axis=0, dtype=np.float64)
        assert metadata["scaling"]["mean"] == expected_mean.tolist()
    result = probe.predict_saved_pair(folder, "fold_1", "image_0_left", "image_0_right")
    swapped = probe.predict_saved_pair(folder, "fold_1", "image_0_right", "image_0_left")
    values = [result["fractions"][field] for field in NUMERIC_FIELDS]
    assert list(swapped["fractions"].values()) == pytest.approx([values[1], values[0], values[3], values[2], values[4]])
    assert result["viewpoint_probabilities"] == swapped["viewpoint_probabilities"]

    original_import = builtins.__import__
    def guard(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch.") or name == "pferi.evidence":
            raise AssertionError("saved report imported a tensor/model module")
        return original_import(name, *args, **kwargs)
    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", guard)
        assert probe.regenerate_report(folder) == report
    with pytest.raises(FileExistsError):
        probe.run_probe(tmp_path / "unused.yaml", folder)
    with (folder / "predictions.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="artifact changed"):
        probe.regenerate_report(folder)


@pytest.mark.parametrize("failure", ("encoder", "budget", "interrupt"))
def test_interrupted_probe_preserves_failure_and_partial_accounting(tmp_path, monkeypatch, failure):
    pytest.importorskip("torch")
    legacy, _ = _synthetic_inputs(tmp_path, monkeypatch)
    before = _snapshot(Path(legacy["source_root"]))
    if failure in ("encoder", "interrupt"):
        error = RuntimeError if failure == "encoder" else KeyboardInterrupt
        def fail(_):
            raise error("synthetic encoder interruption")
        monkeypatch.setattr(probe.matcher, "load_miewid_model", fail)
    else:
        ticks = iter((0, 8000, 8001))
        monkeypatch.setattr(probe.time, "monotonic", lambda: next(ticks))
        error = TimeoutError
    folder = tmp_path / "run"
    with pytest.raises(error):
        probe.run_probe(tmp_path / "unused.yaml", folder)
    run = json.loads((folder / "run.json").read_text())
    assert run["status"] == ("FAILED" if failure == "encoder" else "INCOMPLETE")
    assert run["failure"]["type"] == error.__name__
    report = probe.regenerate_report(folder)
    assert report["decision"]["status"] == "INCOMPLETE"
    assert before == _snapshot(Path(legacy["source_root"]))


def test_probe_help_and_changed_protocol_need_no_optional_runtime(tmp_path):
    completed = subprocess.run([sys.executable, str(probe.ROOT / "scripts/legacy_probe.py"), "--help"],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "train" in completed.stdout and "report" in completed.stdout
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({"schema_version": "pferi.legacy_probe_config.1", "seed": 1}))
    with pytest.raises(ValueError, match="frozen protocol"):
        probe.check_probe(config)
