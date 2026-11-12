from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from pferi import matcher, risk_preparation, spatial_interface
from pferi.data.core import sha256_file
from pferi.data.inventory import REGION_VALIDATION_SOURCES
from pferi.data.review_materials import _crop_image


_SIZES = {
    "foe_bohemia": [
        ("z_min", 3, 6), ("a_min", 2, 4), ("mid", 2, 3),
        ("z_max", 8, 4), ("a_max", 6, 3),
    ],
    "foe_carpaths": [("b_min", 2, 5), ("b_max", 9, 4)],
    "snpa": [("c_min", 2, 7), ("c_max", 9, 4)],
}


def _mask_text(width: int, height: int, bbox: list[int]) -> str:
    mask = np.zeros((height, width), dtype=bool)
    x1, y1, x2, y2 = bbox
    mask[y1:y2, x1:x2] = True
    flat = mask.ravel(order="F")
    counts, value, length = [], False, 0
    for bit in flat:
        if bool(bit) == value:
            length += 1
        else:
            counts.append(length)
            value, length = bool(bit), 1
    counts.append(length)
    return json.dumps({"size": [height, width], "counts": counts})


def _write_score_fixture(folder: Path, *, sources=REGION_VALIDATION_SOURCES, single_source=None) -> Path:
    image_root = folder / "native"
    model_cache = folder / "hf-cache"
    model_dir = (
        model_cache / "models--facebook--dinov2-small" / "snapshots"
        / matcher.DINOV2_MODEL_REVISION
    )
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "dinov2", "hidden_size": 384, "patch_size": 14,
        "num_hidden_layers": 12,
    }), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"synthetic fixture weights")

    images, metadata = {}, []
    image_index = 0
    for source in sources:
        rows = _SIZES[source][:1] if source == single_source else _SIZES[source]
        for image_id, crop_width, crop_height in rows:
            source_path = f"{source}/{image_id}.png"
            bbox = [2, 3, 2 + crop_width, 3 + crop_height]
            native_width, native_height = crop_width + 8, crop_height + 9
            image_array = np.fromfunction(
                lambda y, x, c: (image_index * 17 + y * 7 + x * 11 + c * 31) % 256,
                (native_height, native_width, 3), dtype=int,
            ).astype(np.uint8)
            source_file = image_root / source_path
            source_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image_array, mode="RGB").save(source_file, format="PNG")
            mask_text = _mask_text(native_width, native_height, bbox)
            source_hash = sha256_file(source_file)
            mask_hash = hashlib.sha256(mask_text.encode("utf-8")).hexdigest()
            images[image_id] = {
                "image_id": image_id,
                "metadata_eligible": True,
                "source": source,
                "role": "TUNE" if image_index % 2 else "FIT",
                "source_path": source_path,
                "source_image_sha256": source_hash,
                "mask_text": mask_text,
                "mask_sha256": mask_hash,
            }
            binding, crop_rgb = _crop_image(source_file, mask_text)
            crop_name = risk_preparation._crop_artifact(image_id)
            crop_file = folder / "scores" / crop_name
            crop_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop_rgb, mode="RGB").save(crop_file, format="PNG")
            metadata.append({
                "image_id": image_id,
                "source_binding": binding,
                "crop_artifact": crop_name,
                "crop_artifact_sha256": sha256_file(crop_file),
                "crop_size": [crop_width, crop_height],
                "quality": {"status": "NOT_USED"},
            })
            image_index += 1

    score_folder = folder / "scores"
    score_folder.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema_version": risk_preparation.risk.PLAN_SCHEMA,
        "input_condition": "SYNTHETIC_FIXTURE",
        "image_root": str(image_root.resolve()),
        "model_cache": str(model_cache.resolve()),
        "input_manifest": {},
        "images": images,
        "pairs": [],
        "source_scope": {"kind": "SYNTHETIC_TEST"},
        "training_run_admitted": False,
    }
    (score_folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (score_folder / "plan_run.json").write_text(json.dumps({"fixture": "prepare"}), encoding="utf-8")
    (score_folder / "image_metadata.json").write_text(json.dumps({
        "schema_version": "pferi.risk_image_metadata.1", "images": metadata,
    }), encoding="utf-8")
    (score_folder / "scores.json").write_text(json.dumps({
        "schema_version": "pferi.risk_pair_scores.1", "pairs": [],
    }), encoding="utf-8")
    with (score_folder / "features.npz").open("wb") as handle:
        np.savez(handle, image_ids=np.asarray(sorted(images), dtype=np.str_),
                 features=np.ones((len(images), 2152), dtype=np.float32))
    run = risk_preparation._write_run(
        score_folder, "extract", "COMPLETED",
        risk_preparation._extract_artifact_names(score_folder), input_manifest={},
        extra={"producer_kind": "SYNTHETIC_TEST", "model_spec": {"fixture": True}},
    )
    risk_preparation._save_report(score_folder, run)
    return score_folder


class _SyntheticBackbone(torch.nn.Module):
    def __init__(self, on_forward=None):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="dinov2", hidden_size=384, patch_size=14, num_hidden_layers=12,
        )
        self.batch_sizes = []
        self.on_forward = on_forward

    def forward(self, pixel_values):
        count = pixel_values.shape[0]
        self.batch_sizes.append(count)
        tokens = torch.arange(1025, dtype=torch.float32).view(1, 1025, 1) * 1000
        channels = torch.arange(384, dtype=torch.float32).view(1, 1, 384)
        samples = pixel_values[:, 0, 0, 0].view(count, 1, 1) * 10_000
        if self.on_forward is not None:
            self.on_forward()
        return SimpleNamespace(last_hidden_state=samples + tokens + channels)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("spatial-interface")
    scores = _write_score_fixture(root / "fixture")
    plan_folder = root / "plan"
    report = spatial_interface.prepare_spatial_interface(scores, plan_folder)
    return {"root": root, "scores": scores, "plan": plan_folder, "report": report}


@pytest.fixture(scope="module")
def synthetic_run(prepared):
    output = prepared["root"] / "synthetic-run"
    backbone = _SyntheticBackbone()
    report = spatial_interface.extract_spatial_interface(
        prepared["plan"], output, backbone=backbone,
    )
    return {"output": output, "backbone": backbone, "report": report}


def test_exact_extrema_ties_dedup_and_native_coordinate_binding(prepared):
    report = prepared["report"]
    plan = json.loads((prepared["plan"] / "plan.json").read_text(encoding="utf-8"))
    assert report["scientific_status"] == "MODEL_FREE_PLAN_READY"
    assert report["selected_image_ids"] == ["a_max", "a_min", "b_max", "b_min", "c_max", "c_min"]
    assert [row["minimum_image_id"] for row in plan["source_selections"]] == ["a_min", "b_min", "c_min"]
    assert [row["maximum_image_id"] for row in plan["source_selections"]] == ["a_max", "b_max", "c_max"]
    assert plan["images"][0]["source_role"] == "FIT"
    assert len(plan["images"]) == 6
    for row in plan["images"]:
        width, height = row["crop_size"]
        bbox = row["source_bbox_xyxy_exclusive"]
        native_width, native_height = row["source_native_size"]
        crop_bounds = row["input_binding"]["token_bounds_xyxy_exclusive"]
        source_bounds = row["token_bounds_source_xyxy_exclusive"]
        assert crop_bounds[0] == [0.0, 0.0, width / 32, height / 32]
        assert source_bounds[0] == [bbox[0], bbox[1], bbox[0] + width / 32, bbox[1] + height / 32]
        assert source_bounds[-1][2:] == [bbox[2], bbox[3]]
        assert bbox[2] <= native_width and bbox[3] <= native_height

    dedup_scores = _write_score_fixture(
        prepared["root"] / "one-extremum", single_source="snpa",
    )
    dedup_plan_folder = prepared["root"] / "one-extremum-plan"
    dedup_report = spatial_interface.prepare_spatial_interface(dedup_scores, dedup_plan_folder)
    dedup_plan = json.loads((dedup_plan_folder / "plan.json").read_text(encoding="utf-8"))
    snpa = dedup_plan["source_selections"][-1]
    assert snpa["minimum_image_id"] == snpa["maximum_image_id"] == "c_min"
    assert snpa["selected_image_ids"] == ["c_min"]
    assert len(dedup_report["selected_image_ids"]) == 5


def test_required_source_and_malformed_eligible_metadata_refuse_before_output(prepared, tmp_path):
    score_folder = prepared["scores"]
    plan_path = score_folder / "plan.json"
    original = plan_path.read_bytes()
    metadata_path = score_folder / "image_metadata.json"
    original_metadata = metadata_path.read_bytes()
    run_path, report_path = score_folder / "run.json", score_folder / "report.json"
    original_run, original_report = run_path.read_bytes(), report_path.read_bytes()
    try:
        source_plan = json.loads(original)
        source_plan["images"] = {
            image_id: row for image_id, row in source_plan["images"].items()
            if row["source"] != "snpa"
        }
        plan_path.write_text(json.dumps(source_plan), encoding="utf-8")
        run = risk_preparation._write_run(
            score_folder, "extract", "COMPLETED",
            risk_preparation._extract_artifact_names(score_folder), input_manifest={},
        )
        risk_preparation._save_report(score_folder, run)
        output = tmp_path / "missing-source"
        with pytest.raises(ValueError, match="required region validation sources"):
            spatial_interface.prepare_spatial_interface(score_folder, output)
        assert not output.exists()

        bad_metadata = json.loads(original_metadata)
        next(row for row in bad_metadata["images"] if row["image_id"] == "a_min")["crop_size"] = [0, 4]
        metadata_path.write_text(json.dumps(bad_metadata), encoding="utf-8")
        run = risk_preparation._write_run(
            score_folder, "extract", "COMPLETED",
            risk_preparation._extract_artifact_names(score_folder), input_manifest={},
        )
        risk_preparation._save_report(score_folder, run)
        output = tmp_path / "malformed-source"
        with pytest.raises(ValueError, match="invalid crop geometry"):
            spatial_interface.prepare_spatial_interface(score_folder, output)
        assert not output.exists()
    finally:
        plan_path.write_bytes(original)
        metadata_path.write_bytes(original_metadata)
        run_path.write_bytes(original_run)
        report_path.write_bytes(original_report)


def test_synthetic_raw_roundtrip_uses_two_image_batches_and_no_real_loader(prepared, synthetic_run, monkeypatch):
    monkeypatch.setattr(matcher, "load_dinov2_correspondence_backbone", lambda *_: pytest.fail("real loader called"))
    output = prepared["root"] / "guarded-synthetic-run"
    backbone = _SyntheticBackbone()
    report = spatial_interface.extract_spatial_interface(
        prepared["plan"], output, backbone=backbone,
    )
    expected_ids = prepared["report"]["selected_image_ids"]
    with np.load(output / spatial_interface.TOKEN_ARTIFACT, allow_pickle=False) as cache:
        image_ids, features = cache["image_ids"].tolist(), cache["patch_features"]
    assert image_ids == expected_ids
    assert features.shape == (6, 1024, 384) and features.dtype == np.float32
    markers = []
    plan = json.loads((prepared["plan"] / "plan.json").read_text(encoding="utf-8"))
    for index, row in enumerate(plan["images"]):
        with Image.open(prepared["scores"] / row["crop_artifact"]) as crop:
            marker = matcher.dinov2_correspondence_input(crop)["pixel_values"][0, 0, 0].item()
        markers.append(marker)
        assert features[index, 0, 0] == pytest.approx(marker * 10_000 + 1_000)
        assert features[index, 1, 3] == pytest.approx(marker * 10_000 + 2_003)
    assert len(set(markers)) == 6
    assert backbone.batch_sizes == [2, 2, 2]
    assert report["producer_kind"] == "SYNTHETIC_TEST"
    assert report["scientific_status"] == "SYNTHETIC_TEST_ONLY"
    assert report["counts"]["model_load_count"] == 0
    assert report["counts"]["model_load_attempt_count"] == 0
    assert report["counts"]["batch_sizes"] == [2, 2, 2]
    assert report["counts"]["raw_feature_bytes"] == 6 * 1024 * 384 * 4
    assert report["anatomy_evaluated"] is False and report["detail_evaluated"] is False
    assert report["utility_evaluated"] is False and report["training_run_admitted"] is False
    assert set(report["runtime_versions"]) == {
        "numpy", "Pillow", "torch", "transformers", "safetensors", "huggingface-hub",
    }
    assert spatial_interface.spatial_interface_report(output) == report


def test_report_rejects_scalar_tampering_and_changed_inputs(prepared, synthetic_run, tmp_path):
    report_path = synthetic_run["output"] / "report.json"
    original_report = report_path.read_bytes()
    report = json.loads(original_report)
    report["counts"]["image_count"] = 100
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="report differs"):
        spatial_interface.spatial_interface_report(synthetic_run["output"])
    report_path.write_bytes(original_report)

    plan = json.loads((prepared["plan"] / "plan.json").read_text(encoding="utf-8"))
    row = plan["images"][0]
    paths = [
        Path(row["source_image_path"]),
        prepared["scores"] / row["crop_artifact"],
        Path(plan["model_spec"]["weights"]["path"]),
        prepared["plan"] / "plan.json",
    ]
    originals = [path.read_bytes() for path in paths]
    try:
        paths[0].write_bytes(originals[0] + b"changed")
        with pytest.raises(ValueError, match="changed|hash mismatch"):
            spatial_interface.spatial_interface_report(prepared["plan"])
        paths[0].write_bytes(originals[0])

        paths[1].write_bytes(originals[1] + b"changed")
        with pytest.raises(ValueError, match="changed"):
            spatial_interface.spatial_interface_report(prepared["plan"])
        paths[1].write_bytes(originals[1])

        paths[2].write_bytes(originals[2] + b"changed")
        with pytest.raises(ValueError, match="changed"):
            spatial_interface.spatial_interface_report(prepared["plan"])
        paths[2].write_bytes(originals[2])

        paths[3].write_bytes(originals[3] + b" ")
        with pytest.raises(ValueError, match="artifact changed"):
            spatial_interface.spatial_interface_report(prepared["plan"])
    finally:
        for path, data in zip(paths, originals):
            path.write_bytes(data)

    weights = Path(plan["model_spec"]["weights"]["path"])
    weights_bytes = weights.read_bytes()
    weights.unlink()
    output = tmp_path / "missing-pinned-weights"
    try:
        with pytest.raises(ValueError, match="file is missing"):
            spatial_interface.prepare_spatial_interface(prepared["scores"], output)
        assert not output.exists()
    finally:
        weights.write_bytes(weights_bytes)


@pytest.mark.parametrize("mutation, message", [
    ("shape", "Nx1024x384"), ("dtype", "Nx1024x384"), ("finite", "finite"),
])
def test_cache_shape_dtype_and_finiteness_are_replayed(prepared, synthetic_run, mutation, message):
    output = synthetic_run["output"]
    cache_path, run_path = output / spatial_interface.TOKEN_ARTIFACT, output / "run.json"
    cache_bytes, run_bytes = cache_path.read_bytes(), run_path.read_bytes()
    with np.load(cache_path, allow_pickle=False) as cache:
        ids, features = cache["image_ids"], cache["patch_features"]
    if mutation == "shape":
        features = features[:, :1023, :]
    elif mutation == "dtype":
        features = features.astype(np.float64)
    else:
        features[0, 0, 0] = np.nan
    with cache_path.open("wb") as handle:
        np.savez(handle, image_ids=ids, patch_features=features)
    run = json.loads(run_bytes)
    run["artifacts_sha256"][spatial_interface.TOKEN_ARTIFACT] = sha256_file(cache_path)
    run_path.write_text(json.dumps(run), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match=message):
            spatial_interface.spatial_interface_report(output)
    finally:
        cache_path.write_bytes(cache_bytes)
        run_path.write_bytes(run_bytes)


def test_binding_tamper_and_output_freshness_are_rejected(prepared, synthetic_run, tmp_path):
    output_plan = synthetic_run["output"] / "plan.json"
    original_plan = output_plan.read_bytes()
    run_path = synthetic_run["output"] / "run.json"
    original_run = run_path.read_bytes()
    plan = json.loads(original_plan)
    plan["images"][0]["input_binding"]["native_size"] = [1, 1]
    output_plan.write_text(json.dumps(plan), encoding="utf-8")
    run = json.loads(original_run)
    run["plan_sha256"] = sha256_file(output_plan)
    run["artifacts_sha256"]["plan.json"] = sha256_file(output_plan)
    run_path.write_text(json.dumps(run), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="spatial crop or coordinate binding changed"):
            spatial_interface.spatial_interface_report(synthetic_run["output"])
    finally:
        output_plan.write_bytes(original_plan)
        run_path.write_bytes(original_run)

    with pytest.raises(ValueError, match="protected input tree"):
        spatial_interface.prepare_spatial_interface(prepared["scores"], prepared["scores"] / "nested-output")
    with pytest.raises(ValueError, match="protected input tree"):
        spatial_interface.extract_spatial_interface(prepared["plan"], prepared["plan"] / "nested-output",
                                                    backbone=_SyntheticBackbone())
    prepared_plan = json.loads((prepared["plan"] / "plan.json").read_text())
    native_output = Path(prepared_plan["source"]["image_root"]) / "nested-output"
    with pytest.raises(ValueError, match="protected input tree"):
        spatial_interface.extract_spatial_interface(prepared["plan"], native_output,
                                                    backbone=_SyntheticBackbone())
    assert not native_output.exists()


def test_visible_loader_and_forward_failures_leave_no_token_cache(prepared, monkeypatch, tmp_path):
    def failed_loader(*_):
        raise RuntimeError("synthetic loader failure")

    monkeypatch.setattr(matcher, "load_dinov2_correspondence_backbone", failed_loader)
    load_output = tmp_path / "load-failure"
    with pytest.raises(RuntimeError, match="synthetic loader failure"):
        spatial_interface.extract_spatial_interface(prepared["plan"], load_output)
    load_report = spatial_interface.spatial_interface_report(load_output)
    assert load_report["status"] == "FAILED"
    assert load_report["producer_kind"] == "PINNED_DINOV2_USER_LOCAL"
    assert load_report["counts"]["model_load_attempt_count"] == 1
    assert not (load_output / spatial_interface.TOKEN_ARTIFACT).exists()

    class FailedBackbone(_SyntheticBackbone):
        def forward(self, pixel_values):
            raise RuntimeError("synthetic forward failure")

    forward_output = tmp_path / "forward-failure"
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        spatial_interface.extract_spatial_interface(prepared["plan"], forward_output,
                                                   backbone=FailedBackbone())
    assert spatial_interface.spatial_interface_report(forward_output)["status"] == "FAILED"
    assert not (forward_output / spatial_interface.TOKEN_ARTIFACT).exists()


def test_timeout_incomplete_and_never_touches_unowned_path(prepared, synthetic_run, tmp_path):
    absent = tmp_path / "not-created"
    sibling = tmp_path / "sibling.txt"
    sibling.write_text("keep", encoding="utf-8")
    transient = spatial_interface.record_spatial_interface_timeout(absent, "extract", 120)
    assert transient["status"] == "INCOMPLETE"
    assert not absent.exists() and sibling.read_text(encoding="utf-8") == "keep"

    output = synthetic_run["output"]
    incomplete = spatial_interface.record_spatial_interface_timeout(output, "extract", 120)
    assert incomplete["status"] == "INCOMPLETE"
    assert not (output / spatial_interface.TOKEN_ARTIFACT).exists()
    assert spatial_interface.spatial_interface_report(output) == incomplete

    unknown = tmp_path / "unowned"
    unknown.mkdir()
    sentinel = unknown / "keep.bin"
    sentinel.write_bytes(b"untouched")
    with pytest.raises(ValueError, match="unknown files"):
        spatial_interface.record_spatial_interface_timeout(unknown, "prepare", 60)
    assert sentinel.read_bytes() == b"untouched"


def test_cooperative_120_second_deadline_removes_unpromotable_tokens(prepared, monkeypatch, tmp_path):
    clock = [0.0]
    monkeypatch.setattr(spatial_interface.time, "monotonic", lambda: clock[0])
    backbone = _SyntheticBackbone(on_forward=lambda: clock.__setitem__(0, 121.0))
    output = tmp_path / "deadline"
    with pytest.raises(TimeoutError, match="cooperative"):
        spatial_interface.extract_spatial_interface(prepared["plan"], output, backbone=backbone)
    report = spatial_interface.spatial_interface_report(output)
    assert report["status"] == "INCOMPLETE"
    assert report["failure_stage"] == "patch_extraction"
    assert not (output / spatial_interface.TOKEN_ARTIFACT).exists()


def test_cli_prepare_and_report_smoke(prepared, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/check_spatial_input.py"
    output = tmp_path / "cli-plan"
    prepared_result = subprocess.run(
        [sys.executable, str(script), "prepare", "--scores", str(prepared["scores"]), "--output", str(output)],
        capture_output=True, text=True, check=True,
    )
    summary = json.loads(prepared_result.stdout)
    assert summary["status"] == "COMPLETED"
    assert summary["selected_image_ids"] == prepared["report"]["selected_image_ids"]
    report_result = subprocess.run(
        [sys.executable, str(script), "report", "--run", str(output)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(report_result.stdout)["scientific_status"] == "MODEL_FREE_PLAN_READY"


@pytest.mark.parametrize(("command", "seconds"), [("prepare", 60), ("extract", 120), ("report", 60)])
def test_cli_parent_caps_threads_and_enforces_worker_timeout(command, seconds, monkeypatch, tmp_path, capsys):
    import importlib.util
    import os

    script = Path(__file__).resolve().parents[1] / "scripts/check_spatial_input.py"
    spec = importlib.util.spec_from_file_location("spatial_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(risk_preparation, "_git_commit", lambda root: "synthetic-commit")
    output = tmp_path / "not-created"
    args = {
        "prepare": ["prepare", "--scores", "scores", "--output", str(output)],
        "extract": ["extract", "--plan", "plan", "--output", str(output)],
        "report": ["report", "--run", "run"],
    }[command]

    def timeout_worker(forwarded, **kwargs):
        assert forwarded[-1] == "--worker"
        assert kwargs["timeout"] == seconds
        assert kwargs["capture_output"] and kwargs["text"]
        assert all(os.environ[name] == "1" for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        ))
        raise subprocess.TimeoutExpired(forwarded, seconds)

    monkeypatch.setattr(cli.subprocess, "run", timeout_worker)
    assert cli.main(args) == 124
    assert not output.exists()
    captured = capsys.readouterr()
    if command == "report":
        assert "exceeded 60 seconds" in captured.err
    else:
        result = json.loads(captured.out)
        assert result["status"] == "INCOMPLETE" and result["report_path"] is None


def test_cli_parent_refuses_existing_output_before_launch(monkeypatch, tmp_path):
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/check_spatial_input.py"
    spec = importlib.util.spec_from_file_location("spatial_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: pytest.fail("worker launched"))
    with pytest.raises(FileExistsError):
        cli.main(["prepare", "--scores", "scores", "--output", str(tmp_path)])
