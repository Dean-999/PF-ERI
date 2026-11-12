import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pferi import component_check_run as check
from pferi.data.core import sha256_file
from pferi.pose import ANIMALPOSE_KEYPOINT_NAMES


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "_root", lambda: tmp_path)
    monkeypatch.setattr(check, "_git_commit", lambda root: "fixture-commit")
    monkeypatch.setattr(check, "_implementations", lambda: {"fixture": "bound"})
    scores, native = tmp_path / "scores", tmp_path / "native"
    scores.mkdir()
    native.mkdir()
    images, records, roles, pairs, artifacts = {}, [], {}, [], {}
    for index in range(7):
        image_id, group = f"image_{index}", f"group_{index}"
        role = "TUNE" if index == 0 else "FIT"
        pixels = np.full((40, 48, 3), index * 20, dtype=np.uint8)
        crop = scores / f"{image_id}.png"
        raw = native / crop.name
        Image.fromarray(pixels).save(crop)
        raw.write_bytes(crop.read_bytes())
        mask_text = "source mask retained in the frozen plan"
        mask_hash = hashlib.sha256(mask_text.encode()).hexdigest()
        binding = {"source_image_sha256": sha256_file(raw), "source_mask_rle_sha256": mask_hash,
                   "native_size": [48, 40], "bbox_xyxy_exclusive": [0, 0, 48, 40],
                   "crop_rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
        roles[group] = role
        images[image_id] = {"image_id": image_id, "group_id": group, "role": role,
                            "source_path": raw.name, "source_image_sha256": sha256_file(raw),
                            "mask_text": mask_text, "mask_sha256": mask_hash}
        records.append({"image_id": image_id, "crop_artifact": crop.name,
                        "crop_artifact_sha256": sha256_file(crop), "crop_size": [48, 40],
                        "source_binding": binding})
        artifacts[crop.name] = sha256_file(crop)
        pairs.append({"pair_id": f"pair_{index}", "image_a": image_id,
                      "image_b": image_id, "weight": 1})
    nomination = tmp_path / "selection.json"
    _write(nomination, {"group_roles": roles, "pairs": pairs})
    _write(scores / "plan.json", {"images": images, "group_roles": roles,
                                  "pairs": pairs, "image_root": str(native)})
    _write(scores / "image_metadata.json", {"images": records})
    artifacts.update({name: sha256_file(scores / name) for name in ("plan.json", "image_metadata.json")})
    _write(scores / "run.json", {"stage": "extract", "status": "COMPLETED", "artifacts_sha256": artifacts})
    folder = tmp_path / "outputs/m2/component_check/plan"
    return SimpleNamespace(root=tmp_path, nomination=nomination, scores=scores, folder=folder)


def _prepare(inputs):
    return check.prepare_component_check(inputs.folder, nomination=inputs.nomination, scores=inputs.scores)


def test_prepare_binds_only_six_fit_groups_and_does_not_overwrite(inputs):
    plan = _prepare(inputs)
    assert [item["image_id"] for item in plan["images"]] == [f"image_{i}" for i in range(1, 7)]
    assert {item["role"] for item in plan["images"]} == {"FIT"}
    assert len({item["group_id"] for item in plan["images"]}) == 6
    item = plan["images"][0]
    original = np.asarray(Image.open(item["original"]))
    translated = np.asarray(Image.open(item["translated"]))
    assert np.array_equal(translated[8:, 8:], original[:-8, :-8])
    assert not translated[:8].any()
    assert np.count_nonzero(np.asarray(Image.open(item["valid_mask"]))) == 32 * 40
    with pytest.raises(FileExistsError):
        _prepare(inputs)
    Path(item["translated"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="input changed"):
        check._load_plan(inputs.folder)


def test_changed_native_input_is_not_silently_replaced(inputs):
    (inputs.scores / "image_1.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="native crop changed"):
        _prepare(inputs)
    assert not inputs.folder.exists()


def test_fit_capacity_shortfall_does_not_consume_tune(inputs):
    (inputs.root / "native/image_6.png").unlink()
    with pytest.raises(ValueError, match="FIT capacity shortfall: 5"):
        _prepare(inputs)
    assert not inputs.folder.exists()


def test_preflight_reports_missing_runtime_without_importing_models(monkeypatch):
    monkeypatch.setattr(check.importlib.util, "find_spec", lambda name: None)
    receipt = check.component_preflight()
    assert receipt["status"] == "BLOCKED"
    assert receipt["model_calls"] == 0
    assert all(not item["present"] for item in receipt["packages"].values())
    assert receipt["runtime_compatibility"] == "NOT_EXECUTED"


def test_preflight_rejects_cuda_automatic_device_before_a_run(inputs, monkeypatch):
    import torch
    monkeypatch.setattr(check.importlib.util, "find_spec", lambda name: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    receipt = check.component_preflight(_assets(inputs))
    assert receipt["status"] == "BLOCKED"
    assert receipt["xfeat_automatic_device"] == "CUDA"
    assert receipt["model_calls"] == 0


def test_direct_worker_cannot_run_outside_its_parent_supervisor(tmp_path):
    output = tmp_path / "xfeat"
    output.mkdir()
    _write(tmp_path / "run.json", {"status": "RUNNING", "active_backend": "xfeat",
                                    "supervisor_pid": -1})
    with pytest.raises(ValueError, match="active parent supervisor"):
        check.component_worker(tmp_path, tmp_path / "absent-assets.json", "xfeat", output)
    assert list(output.iterdir()) == []


def test_blocked_preflight_never_starts_a_worker_or_creates_run(inputs, monkeypatch):
    _prepare(inputs)
    monkeypatch.setattr(check, "_bounded_process", lambda *a, **k: pytest.fail("blocked run started worker"))
    monkeypatch.setattr(check.importlib.util, "find_spec", lambda name: None)
    output = inputs.folder.parent / "run"
    with pytest.raises(ValueError, match="preflight blocked"):
        check.run_component_check(inputs.folder, _assets(inputs), output)
    assert not output.exists()


def test_failed_first_attempt_preserves_logs_and_cannot_be_retried(inputs, monkeypatch):
    _prepare(inputs)
    monkeypatch.setattr(check.importlib.util, "find_spec", lambda name: SimpleNamespace())

    def fail(command, folder, seconds):
        (folder / "stderr.log").write_text("original backend failure")
        raise RuntimeError("original backend failure")

    monkeypatch.setattr(check, "_bounded_process", fail)
    output = inputs.folder.parent / "run"
    assets = _assets(inputs)
    with pytest.raises(RuntimeError, match="original backend failure"):
        check.run_component_check(inputs.folder, assets, output)
    receipt = check._read(output / "run.json")
    assert receipt["status"] == "FAILED"
    assert receipt["completed_backends"] == []
    assert receipt["error"]["message"] == "original backend failure"
    assert (output / "xfeat/stderr.log").read_text() == "original backend failure"
    assert check._read(output / "report.json")["assessment"] == "EXECUTION_NOT_COMPLETED"
    with pytest.raises(FileExistsError):
        check.run_component_check(inputs.folder, assets, output)


def test_supervisor_interrupts_a_hung_child_and_preserves_its_output(tmp_path):
    worker = tmp_path / "worker"
    worker.mkdir()
    command = [sys.executable, "-u", "-c", "import time; print('started', flush=True); time.sleep(10)"]
    with pytest.raises(TimeoutError):
        check._bounded_process(command, worker, 0.4)
    assert "started" in (worker / "stdout.log").read_text()


def test_successful_exit_observed_after_deadline_is_not_accepted(tmp_path, monkeypatch):
    import time
    worker = tmp_path / "worker"
    worker.mkdir()
    sleep = time.sleep
    monkeypatch.setattr(check.time, "sleep", lambda seconds: sleep(0.4))
    monkeypatch.setattr(check, "_group_rss_bytes", lambda pid: 0)
    command = [sys.executable, "-u", "-c", "import time; time.sleep(0.25); print('finished', flush=True)"]
    with pytest.raises(TimeoutError, match="completion observed after"):
        check._bounded_process(command, worker, 0.2)
    assert "finished" in (worker / "stdout.log").read_text()


def test_supervisor_enforces_observed_memory_and_output_limits(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    worker.mkdir()
    monkeypatch.setattr(check, "_group_rss_bytes", lambda pid: 1024)
    with pytest.raises(MemoryError):
        check._bounded_process([sys.executable, "-c", "import time; time.sleep(10)"], worker, 5,
                               rss_limit=512)
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(OSError, match="byte limit"):
        check._bounded_process([sys.executable, "-c", "print('x'*2048)"], other, 5,
                               output_limit=100)


def _assets(inputs):
    declarations = {}
    for name in check.ASSET_NAMES:
        path = inputs.root / name
        path.write_bytes(b"test double, never a model")
        declarations[name] = {"path": str(path), "sha256": sha256_file(path),
                              "source_url": "https://example.invalid/fixture", "revision": "fixture",
                              "license": "test fixture"}
    path = inputs.root / "assets.json"
    _write(path, declarations)
    return path


def test_supervised_run_and_model_free_replay_from_fake_backends(inputs, monkeypatch):
    import torch
    from pferi import local_matching, pose

    _prepare(inputs)
    assets = _assets(inputs)
    monkeypatch.setattr(check.importlib.util, "find_spec", lambda name: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(local_matching, "load_xfeat", lambda *a, **k: object())
    monkeypatch.setattr(pose, "load_animalpose", lambda *a, **k: SimpleNamespace(cfg=SimpleNamespace(pretty_text="fixture")))

    def features(model, crops):
        records = []
        for index, crop in enumerate(crops):
            points = np.array([[2, 3], [5, 6]], dtype=np.float32) + (8 if index % 2 else 0)
            records.append({"coordinate_frame": "DELIVERED_CROP_XY", "native_size": list(crop.size),
                            "keypoints": points, "scores": np.ones(2, dtype=np.float32),
                            "descriptors": np.eye(2, 64, dtype=np.float32)})
        return records

    def matches(left, right):
        return {"coordinate_frame": "DELIVERED_CROP_XY", "left_native_size": left["native_size"],
                "right_native_size": right["native_size"], "pair_indices": np.array([[0, 0], [1, 1]]),
                "left_keypoints": left["keypoints"], "right_keypoints": right["keypoints"],
                "status": "MATCHED"}

    def keypoints(model, crops):
        return [{"coordinate_frame": "DELIVERED_CROP_XY", "native_size": list(crop.size),
                 "keypoint_names": list(ANIMALPOSE_KEYPOINT_NAMES),
                 "keypoints": np.tile([2, 3], (20, 1)).astype(np.float32) + (8 if i % 2 else 0)}
                for i, crop in enumerate(crops)]

    monkeypatch.setattr(local_matching, "extract_xfeat_features", features)
    monkeypatch.setattr(local_matching, "match_xfeat_features", lambda model, l, r, **k: matches(l, r))
    monkeypatch.setattr(local_matching, "match_smnn_xfeat_features", lambda l, r, **k: matches(l, r))
    monkeypatch.setattr(pose, "extract_animalpose_keypoints", keypoints)

    def supervised(command, folder, seconds):
        backend = command[command.index("--backend-worker") + 1]
        monkeypatch.setattr(check.os, "getppid", lambda: check.os.getpid())
        check.component_worker(inputs.folder, assets, backend, folder)
        return {"elapsed_seconds": 0.01}

    monkeypatch.setattr(check, "_bounded_process", supervised)
    output = inputs.folder.parent / "run"
    report = check.run_component_check(inputs.folder, assets, output)
    assert report["status"] == "COMPLETED"
    assert report["scientific_benefit"] == "NOT_EVALUATED"
    assert report["useful_feature_status"] == "NOT_ESTABLISHED"
    assert report["backends"]["xfeat"]["diagnostics"][0]["mnn"]["median_residual_px"] == 0
    monkeypatch.setattr(local_matching, "load_xfeat", lambda *a, **k: pytest.fail("replay loaded a model"))
    monkeypatch.setattr(pose, "load_animalpose", lambda *a, **k: pytest.fail("replay loaded a model"))
    assert check.regenerate_component_report(output) == report
    with (output / "xfeat/arrays.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="saved component output changed"):
        check.regenerate_component_report(output)
