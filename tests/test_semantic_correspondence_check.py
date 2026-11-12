import hashlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from contextlib import nullcontext

import numpy as np
import pytest
from PIL import Image

from pferi import component_check_run as component
from pferi import semantic_correspondence_check as semantic
from pferi.data.core import sha256_file


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setattr(component, "_root", lambda: tmp_path)
    monkeypatch.setattr(component, "_git_commit", lambda root: "fixture-commit")
    monkeypatch.setattr(component, "_implementations", lambda: {"frozen": "hash"})
    monkeypatch.setattr(semantic, "_root", lambda: tmp_path)
    monkeypatch.setattr(semantic, "_git_commit", lambda root: "fixture-commit")
    monkeypatch.setattr(semantic, "_timestamp", lambda: "fixture-time")
    monkeypatch.setattr(semantic, "_implementations", lambda: {"semantic": "hash"})
    find_spec = semantic.importlib.util.find_spec
    monkeypatch.setattr(semantic.importlib.util, "find_spec", lambda name: (
        SimpleNamespace() if name in semantic.PACKAGES else find_spec(name)
    ))
    monkeypatch.setattr(semantic.importlib.metadata, "version", lambda name: {
        "torch": "2.8.0", "torchvision": "0.23.0", "numpy": "fixture-version",
        "Pillow": "fixture-version",
    }[name])

    scores, native = tmp_path / "scores", tmp_path / "native"
    scores.mkdir()
    native.mkdir()
    images, records, roles, pairs, artifacts = {}, [], {}, [], {}
    for index in range(7):
        image_id, group = f"image_{index}", f"group_{index}"
        role = "TUNE" if index == 0 else "FIT"
        pixels = np.full((40, 48, 3), index * 20, dtype=np.uint8)
        crop, raw = scores / f"{image_id}.png", native / f"{image_id}.png"
        Image.fromarray(pixels).save(crop)
        raw.write_bytes(crop.read_bytes())
        mask_text = "source mask retained in the frozen plan"
        mask_hash = hashlib.sha256(mask_text.encode()).hexdigest()
        binding = {
            "source_image_sha256": sha256_file(raw),
            "source_mask_rle_sha256": mask_hash,
            "native_size": [48, 40],
            "bbox_xyxy_exclusive": [0, 0, 48, 40],
            "crop_rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        }
        roles[group] = role
        images[image_id] = {
            "image_id": image_id, "group_id": group, "role": role,
            "source_path": raw.name, "source_image_sha256": sha256_file(raw),
            "mask_text": mask_text, "mask_sha256": mask_hash,
        }
        records.append({
            "image_id": image_id, "crop_artifact": crop.name,
            "crop_artifact_sha256": sha256_file(crop), "crop_size": [48, 40],
            "source_binding": binding,
        })
        artifacts[crop.name] = sha256_file(crop)
        pairs.append({"pair_id": f"pair_{index}", "image_a": image_id, "image_b": image_id, "weight": 1})
    nomination = tmp_path / "selection.json"
    _write(nomination, {"group_roles": roles, "pairs": pairs})
    _write(scores / "plan.json", {
        "images": images, "group_roles": roles, "pairs": pairs, "image_root": str(native),
    })
    _write(scores / "image_metadata.json", {"images": records})
    artifacts.update({name: sha256_file(scores / name) for name in ("plan.json", "image_metadata.json")})
    _write(scores / "run.json", {
        "stage": "extract", "status": "COMPLETED", "artifacts_sha256": artifacts,
    })
    folder = tmp_path / "outputs/m2/component_check/plan"
    component.prepare_component_check(folder, nomination=nomination, scores=scores)
    return SimpleNamespace(root=tmp_path, folder=folder, outputs=folder.parent)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pth.tar"
    path.write_bytes(b"tiny synthetic checkpoint binding")
    monkeypatch.setattr(semantic, "SOURCE_CHECKPOINT", {
        "source_url": semantic.SOURCE_CHECKPOINT["source_url"],
        "revision": semantic.SOURCE_CHECKPOINT["revision"],
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "binding_basis": "SYNTHETIC_TEST_FIXTURE",
    })
    return path


def _assets(folder, checkpoint, *, terms_status="SOURCE_REPORTED"):
    manifest = folder / "sfnet-assets.json"
    declaration = {
        "schema_version": semantic.ASSET_SCHEMA,
        "model_variant": semantic.MODEL_VARIANT,
        "pretrained_type": semantic.PRETRAINED_TYPE,
        "checkpoint": {
            "path": os.path.relpath(checkpoint, folder),
            "sha256": sha256_file(checkpoint),
            "source_url": semantic.SOURCE_CHECKPOINT["source_url"],
            "revision": semantic.SOURCE_CHECKPOINT["revision"],
            "license": "fixture declaration; not a legal verification",
            "size_bytes": checkpoint.stat().st_size,
        },
        "source_terms": {
            "status": terms_status,
            "reference": "https://example.invalid/source-terms",
            "statement": "Synthetic test declaration; not a legal verification.",
        },
    }
    _write(manifest, declaration)
    return manifest


def _fake_api(monkeypatch):
    calls = {"load": [], "extract": []}
    api = ModuleType("pferi.semantic_correspondence")
    torch = ModuleType("torch")

    class FakeTensor:
        def __init__(self, value):
            self.value = np.asarray(value, dtype=np.float32)
            self.shape = self.value.shape
            self.dtype = torch.float32

        def is_floating_point(self):
            return True

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    torch.Tensor = FakeTensor
    torch.float32 = "float32"
    torch.set_num_threads = lambda count: None
    torch.inference_mode = nullcontext
    torch.isfinite = lambda tensor: np.isfinite(tensor.value)

    def load(path):
        calls["load"].append(Path(path))
        return object()

    def extract(model, source, target):
        calls["extract"].append((source.size, target.size))
        return {
            "source_native_size": list(source.size),
            "target_native_size": list(target.size),
            "network_size": [320, 320],
            "feature_grid_hw": [20, 20],
            "tensor_layout": semantic._LAYOUT,
            "correlation_from_s_to_t": FakeTensor(np.full((1, 400, 20, 20), 3.25)),
            "correlation_from_t_to_s": FakeTensor(np.full((1, 400, 20, 20), 1.5)),
            "target_feat": FakeTensor(np.full((1, 2048, 20, 20), 0.5)),
        }

    api.load_sfnet_raw, api.extract_sfnet_raw = load, extract
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "pferi.semantic_correspondence", api)
    return calls


def _supervise(monkeypatch, plan, assets):
    def run(command, worker, seconds, **limits):
        worker = Path(worker)
        (worker / "stdout.log").touch()
        (worker / "stderr.log").touch()
        monkeypatch.setattr(semantic.os, "getppid", lambda: semantic.os.getpid())
        semantic.semantic_correspondence_worker(plan.folder, assets, worker)
        return {
            "elapsed_seconds": 0.01,
            "observed_group_plus_supervisor_peak_rss_bytes": 0,
            "monitor_interval_seconds": 0.1,
        }

    monkeypatch.setattr(component, "_group_rss_bytes", lambda pid: 0)
    monkeypatch.setattr(semantic, "_implementations", lambda: {"semantic": "hash"})
    monkeypatch.setattr(semantic._component, "_bounded_process", run)


def test_frozen_plan_and_asset_bindings_are_reused_without_preparing_again(plan, checkpoint):
    assets = _assets(plan.root, checkpoint)
    receipt = semantic.semantic_preflight(plan.folder, assets)
    frozen = component._read(plan.folder / "plan.json")

    assert receipt["status"] == "STATIC_READY_RUNTIME_UNVERIFIED"
    assert receipt["model_calls"] == 0
    assert [item["image_id"] for item in frozen["images"]] == [f"image_{index}" for index in range(1, 7)]
    assert receipt["input_manifest"]["frozen_component_plan"] == component._binding(plan.folder / "plan.json")
    assert receipt["frozen_component_contract"]["config"] == frozen["config"]
    assert receipt["frozen_component_contract"]["config_sha256"] == frozen["config_sha256"]
    assert receipt["frozen_component_contract"]["implementation_sha256"] == frozen["implementation_sha256"]
    for name, binding in frozen["input_manifest"].items():
        assert receipt["input_manifest"][f"frozen_plan:{name}"] == binding
    assert receipt["input_manifest"]["asset_manifest"] == component._binding(assets)
    assert receipt["input_manifest"]["checkpoint"] == component._binding(checkpoint)
    assert receipt["source_terms_assessment"] == "SOURCE_REPORTED_NOT_LEGAL_VERIFIED"


def test_missing_assets_and_unknown_terms_block_before_worker_or_output(plan, checkpoint, monkeypatch):
    missing = semantic.run_semantic_correspondence(
        plan.folder, plan.root / "absent-assets.json", plan.outputs / "semantic_run",
    )
    assert missing["status"] == "BLOCKED"
    assert missing["model_calls"] == 0
    assert not (plan.outputs / "semantic_run").exists()

    assets = _assets(plan.root, checkpoint, terms_status="UNKNOWN")
    monkeypatch.setattr(semantic._component, "_bounded_process", lambda *a, **k: pytest.fail("blocked worker"))
    unknown = semantic.run_semantic_correspondence(plan.folder, assets, plan.outputs / "semantic_run")
    assert unknown["status"] == "BLOCKED"
    assert unknown["model_calls"] == 0
    assert not (plan.outputs / "semantic_run").exists()


def test_missing_static_runtime_blocks_before_worker_or_output(plan, checkpoint, monkeypatch):
    assets = _assets(plan.root, checkpoint)
    find_spec = semantic.importlib.util.find_spec
    monkeypatch.setattr(semantic.importlib.util, "find_spec", lambda name: (
        None if name == "torch" else SimpleNamespace() if name in semantic.PACKAGES else find_spec(name)
    ))
    monkeypatch.setattr(semantic._component, "_bounded_process", lambda *a, **k: pytest.fail("blocked worker"))

    receipt = semantic.run_semantic_correspondence(plan.folder, assets, plan.outputs / "semantic_run")

    assert receipt["status"] == "BLOCKED"
    assert receipt["model_calls"] == 0
    assert any("missing Python module: torch" in problem for problem in receipt["problems"])
    assert not (plan.outputs / "semantic_run").exists()


def test_changed_native_source_pixels_fail_frozen_plan_validation(plan, checkpoint):
    assets = _assets(plan.root, checkpoint)
    saved = component._read(plan.folder / "plan.json")
    Path(saved["images"][0]["original"]).write_bytes(b"changed source pixels")

    with pytest.raises(ValueError, match="input changed"):
        semantic.semantic_preflight(plan.folder, assets)


def test_asset_binding_pins_observed_file_and_never_overwrites(tmp_path, checkpoint):
    output = tmp_path / "assets.json"
    bound = semantic.bind_sfnet_assets(checkpoint, output)

    assert bound["checkpoint"]["sha256"] == sha256_file(checkpoint)
    assert bound["checkpoint"]["size_bytes"] == checkpoint.stat().st_size
    assert bound["source_terms"]["status"] == "UNKNOWN"
    assert bound["source_terms"]["reference"].endswith("MODEL_ZOO.md")
    with pytest.raises(FileExistsError):
        semantic.bind_sfnet_assets(checkpoint, output)


def test_asset_manifest_rejects_variant_and_unknown_checkpoint_hash(plan, checkpoint):
    assets = _assets(plan.root, checkpoint)
    declaration = component._read(assets)
    declaration["model_variant"] = "different-variant"
    _write(assets, declaration)
    with pytest.raises(ValueError, match="must nominate"):
        semantic.semantic_preflight(plan.folder, assets)

    declaration["model_variant"] = semantic.MODEL_VARIANT
    declaration["checkpoint"]["sha256"] = "0" * 64
    _write(assets, declaration)
    with pytest.raises(ValueError, match="hash differs"):
        semantic.semantic_preflight(plan.folder, assets)


def test_direct_worker_rejects_a_missing_parent_receipt_before_loading(tmp_path):
    worker = tmp_path / "worker"
    worker.mkdir()
    _write(tmp_path / "run.json", {
        "status": "RUNNING", "active_worker": "semantic_correspondence",
        "supervisor_pid": -1, "output_directory": str(tmp_path),
    })

    with pytest.raises(ValueError, match="active parent supervisor"):
        semantic.semantic_correspondence_worker(tmp_path / "plan", tmp_path / "assets.json", worker)
    assert list(worker.iterdir()) == []


def test_asset_bind_collision_preserves_the_other_writer_manifest(tmp_path, checkpoint, monkeypatch):
    output = tmp_path / "assets.json"
    competing_bytes = b"another writer's manifest\n"
    original_open = Path.open

    def collide(path, mode="r", *args, **kwargs):
        if path == output and mode == "x":
            with original_open(path, "wb") as handle:
                handle.write(competing_bytes)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", collide)
    with pytest.raises(FileExistsError):
        semantic.bind_sfnet_assets(checkpoint, output)
    assert output.read_bytes() == competing_bytes


def test_supervised_worker_retains_both_full_correlations_and_model_free_replay(
    plan, checkpoint, monkeypatch,
):
    assets = _assets(plan.root, checkpoint)
    calls = _fake_api(monkeypatch)
    _supervise(monkeypatch, plan, assets)
    output = plan.outputs / "semantic_run"

    report = semantic.run_semantic_correspondence(plan.folder, assets, output)

    assert report["status"] == "COMPLETED"
    assert report["assessment"] == "EXECUTION_COMPLETED_SEMANTICS_NOT_EVALUATED"
    assert report["anatomy_utility"] == "NOT_EVALUATED"
    assert len(calls["load"]) == 1
    assert calls["load"] == [checkpoint.resolve()]
    assert len(calls["extract"]) == 6
    assert report["model_calls"] == 6
    assert len(report["pairs"]) == 6
    assert report["pairs"][0]["tensors"]["correlation_from_s_to_t"]["total_values"] == 160000
    assert report["pairs"][0]["tensors"]["correlation_from_s_to_t"]["value_range"] == [3.25, 3.25]
    with np.load(output / "worker/arrays.npz", allow_pickle=False) as saved:
        assert len(saved.files) == 18
        assert saved["pair_00_correlation_from_s_to_t"].shape == (1, 400, 20, 20)
        assert np.all(saved["pair_00_correlation_from_s_to_t"] == 3.25)
    with pytest.raises(FileExistsError):
        semantic.run_semantic_correspondence(plan.folder, assets, output)

    monkeypatch.setattr(semantic, "_implementations", lambda: {"semantic": "hash"})
    monkeypatch.setattr(semantic, "_metadata", lambda *a, **k: pytest.fail("replay rebuilt metadata"))
    assert semantic.regenerate_semantic_report(output) == report
    with (output / "worker/arrays.npz").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="output changed"):
        semantic.regenerate_semantic_report(output)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (TimeoutError("worker timeout"), "INCOMPLETE"),
        (MemoryError("observed RSS cap"), "FAILED"),
        (OSError("output cap"), "FAILED"),
    ],
)
def test_resource_failures_save_cause_and_never_complete(plan, checkpoint, monkeypatch, error, status):
    assets = _assets(plan.root, checkpoint)

    def fail(command, worker, seconds, **limits):
        (Path(worker) / "stdout.log").write_text("worker started")
        (Path(worker) / "stderr.log").write_text("bounded failure")
        raise error

    monkeypatch.setattr(semantic._component, "_bounded_process", fail)
    monkeypatch.setattr(component, "_group_rss_bytes", lambda pid: 0)
    output = plan.outputs / "semantic_run"
    with pytest.raises(type(error)):
        semantic.run_semantic_correspondence(plan.folder, assets, output)
    receipt = component._read(output / "run.json")
    report = component._read(output / "report.json")
    assert receipt["status"] == status
    assert receipt["error"]["message"] == str(error)
    assert receipt["elapsed_seconds"] >= 0
    assert report["assessment"] == "EXECUTION_NOT_COMPLETED"
    assert receipt["model_calls"] is None
    assert receipt["model_loads"] is None
    assert receipt["pair_forward_calls"] is None
    assert (output / "worker/stderr.log").read_text() == "bounded failure"


def test_finalization_deadline_failure_rewrites_terminal_state(plan, checkpoint, monkeypatch):
    assets = _assets(plan.root, checkpoint)
    _fake_api(monkeypatch)
    _supervise(monkeypatch, plan, assets)
    observe = semantic._observe_limits

    def fail_after_report(started, *, folder=None, phase):
        if phase == "after_final_report_persistence":
            raise TimeoutError("final report exceeded deadline")
        return observe(started, folder=folder, phase=phase)

    monkeypatch.setattr(semantic, "_observe_limits", fail_after_report)
    output = plan.outputs / "semantic_run"
    with pytest.raises(TimeoutError, match="final report exceeded deadline"):
        semantic.run_semantic_correspondence(plan.folder, assets, output)
    receipt = component._read(output / "run.json")
    report = component._read(output / "report.json")
    assert receipt["status"] == "INCOMPLETE"
    assert receipt["error"]["message"] == "final report exceeded deadline"
    assert report["assessment"] == "EXECUTION_NOT_COMPLETED"

