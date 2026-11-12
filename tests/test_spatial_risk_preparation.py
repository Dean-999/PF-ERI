from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from pferi import matcher, risk_preparation
from pferi.data.core import sha256_file
from pferi.data.review_materials import _crop_image
from pferi import spatial_risk_preparation as population


_ROWS = [
    ("fit_b2", "fit_b", "fit_b2_group", "fit_b_enc", "FIT"),
    ("fit_a1", "fit_a", "fit_a1_group", "fit_a_enc", "FIT"),
    ("tune_b1", "tune_b", "tune_b1_group", "tune_b_enc", "TUNE"),
    ("fit_b1", "fit_b", "fit_b1_group", "fit_b_enc", "FIT"),
    ("tune_a2", "tune_a", "tune_a2_group", "tune_a_enc", "TUNE"),
    ("fit_a2", "fit_a", "fit_a2_group", "fit_a_enc", "FIT"),
    ("tune_b2", "tune_b", "tune_b2_group", "tune_b_enc", "TUNE"),
    ("tune_a1", "tune_a", "tune_a1_group", "tune_a_enc", "TUNE"),
]
_PAIR_ROWS = [
    ("fit_a", "fit_a1", "fit_a2", "FIT", 1),
    ("fit_b", "fit_b1", "fit_b2", "FIT", 1),
    ("tune_a", "tune_a1", "tune_a2", "TUNE", 1),
    ("tune_b", "tune_b1", "tune_b2", "TUNE", 0),
    ("tune_cross", "tune_a1", "tune_b2", "TUNE", 0),
]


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


def _small_counts():
    return {
        "image_count": 8, "fit_image_count": 4, "tune_image_count": 4,
        "group_count": 8, "fit_group_count": 4, "tune_group_count": 4,
        "pair_count": 5, "fit_pair_count": 2, "tune_pair_count": 3,
        "pair_weight_total": 5, "fit_image_incidence_weight": 1,
    }


def _write_fixture(root: Path, monkeypatch, *, cross_role=False):
    monkeypatch.setattr(population, "_EXPECTED_COUNTS", _small_counts())
    image_root, model_cache = root / "native", root / "hf-cache"
    model_dir = (model_cache / f"models--{matcher.DINOV2_MODEL_ID.replace('/', '--')}" / "snapshots"
                 / matcher.DINOV2_MODEL_REVISION)
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "dinov2", "hidden_size": 384, "patch_size": 14,
        "num_hidden_layers": 12,
    }), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"synthetic fixture weights")
    score_folder = root / "scores"
    score_folder.mkdir()
    images, metadata, pair_rows, target_rows = {}, [], [], []
    for index, (image_id, individual_id, group_id, encounter_id, role) in enumerate(_ROWS):
        source_path = f"snpa/{image_id}.png"
        bbox, width, height = [1, 1, 5, 4], 6, 5
        pixels = np.fromfunction(
            lambda y, x, c: (index * 23 + y * 7 + x * 11 + c * 31) % 256,
            (height, width, 3), dtype=int,
        ).astype(np.uint8)
        source_file = image_root / source_path
        source_file.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels, mode="RGB").save(source_file, format="PNG")
        mask_text = _mask_text(width, height, bbox)
        source_hash = sha256_file(source_file)
        mask_hash = hashlib.sha256(mask_text.encode("utf-8")).hexdigest()
        images[image_id] = {
            "image_id": image_id, "metadata_eligible": True, "source": "snpa",
            "role": role, "source_path": source_path, "source_image_sha256": source_hash,
            "mask_text": mask_text, "mask_sha256": mask_hash,
            "individual_id": individual_id,
            "group_id": "fit_a1_group" if cross_role and image_id == "tune_a1" else group_id,
            "encounter_id": encounter_id,
        }
        binding, crop = _crop_image(source_file, mask_text)
        crop_name = risk_preparation._crop_artifact(image_id)
        crop_file = score_folder / crop_name
        crop_file.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop, mode="RGB").save(crop_file, format="PNG")
        metadata.append({
            "image_id": image_id, "source_binding": binding,
            "crop_artifact": crop_name, "crop_artifact_sha256": sha256_file(crop_file),
            "crop_size": [4, 3], "quality": {"status": "NOT_USED"},
        })

    for pair_id, image_a, image_b, role, identity_reference in _PAIR_ROWS:
        row = {
            "pair_id": pair_id, "image_a": image_a, "image_b": image_b,
            "role": role, "weight": 1.0, "identity_reference": identity_reference,
        }
        pair_rows.append({**row, "score": 0.25 if role == "TUNE" else 0.5})
        target_rows.append({
            **pair_rows[-1], "proposal": int(pair_rows[-1]["score"] >= population.THRESHOLD),
            "error_target": int(int(pair_rows[-1]["score"] >= population.THRESHOLD) != identity_reference),
            "target_status": "SYNTHETIC_TEST_TARGETS",
        })

    source_plan = {
        "schema_version": risk_preparation.risk.PLAN_SCHEMA,
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
        "image_root": str(image_root.resolve()), "model_cache": str(model_cache.resolve()),
        "input_manifest": {}, "images": images,
        "pairs": [{key: value for key, value in pair.items() if key != "score"}
                  for pair in pair_rows],
        "source_scope": {"kind": "SYNTHETIC_TEST"}, "training_run_admitted": False,
    }
    (score_folder / "plan.json").write_text(json.dumps(source_plan), encoding="utf-8")
    (score_folder / "plan_run.json").write_text(json.dumps({"fixture": "prepare"}), encoding="utf-8")
    (score_folder / "image_metadata.json").write_text(json.dumps({
        "schema_version": "pferi.risk_image_metadata.1", "images": metadata,
    }), encoding="utf-8")
    (score_folder / "scores.json").write_text(json.dumps({
        "schema_version": "pferi.risk_pair_scores.1", "pairs": pair_rows,
    }), encoding="utf-8")
    with (score_folder / "features.npz").open("wb") as handle:
        np.savez(handle, image_ids=np.asarray(sorted(images), dtype=np.str_),
                 features=np.ones((len(images), 2152), dtype=np.float32))
    score_run = risk_preparation._write_run(
        score_folder, "extract", "COMPLETED",
        risk_preparation._extract_artifact_names(score_folder), input_manifest={},
        extra={"producer_kind": "SYNTHETIC_TEST", "model_spec": {"fixture": True}},
    )
    risk_preparation._save_report(score_folder, score_run)

    target_folder = root / "targets"
    target_folder.mkdir()
    target = {
        "schema_version": "pferi.risk_targets.1",
        "threshold": population.THRESHOLD,
        "threshold_method": "MINIMUM_WEIGHTED_TUNE_IDENTITY_CLASSIFICATION_ERROR",
        "tune_pair_ids": ["tune_a", "tune_b", "tune_cross"], "tune_weighted_error": 0.5,
        "source_score_run_sha256": sha256_file(score_folder / "run.json"),
        "source_plan_sha256": sha256_file(score_folder / "plan.json"),
        "target_status": "SYNTHETIC_TEST_TARGETS", "source_scope": source_plan["source_scope"],
        "pairs": target_rows, "counts": risk_preparation._weighted_counts(pair_rows, population.THRESHOLD),
        "training_run_admitted": False, "cal_test_evaluation": "NOT_EVALUATED",
    }
    (target_folder / "targets.json").write_text(json.dumps(target), encoding="utf-8")
    target_run = risk_preparation._write_run(
        target_folder, "targets", "COMPLETED", {"targets.json"}, input_manifest={},
        extra={"producer_kind": "SYNTHETIC_TEST",
               "source_score_run_sha256": target["source_score_run_sha256"]},
    )
    risk_preparation._save_report(target_folder, target_run)

    def fake_learning_data(_scores, _targets, *, feature_kind):
        return {
            "feature_kind": feature_kind,
            "targets": np.asarray([0, 0, 0, 1, 1], dtype=np.int64),
            "proposals": np.asarray([0, 1, 0, 1, 1], dtype=np.int64),
            "weights": np.ones(5, dtype=np.float64),
            "roles": np.asarray(["FIT", "FIT", "TUNE", "TUNE", "TUNE"]),
            "pair_ids": [row["pair_id"] for row in pair_rows],
            "threshold": population.THRESHOLD,
            "producer_kind": "SYNTHETIC_TEST",
            "source_score_run_sha256": sha256_file(score_folder / "run.json"),
            "source_target_run_sha256": sha256_file(target_folder / "run.json"),
        }

    monkeypatch.setattr(population.risk, "load_risk_learning_data", fake_learning_data)
    return {"root": root, "scores": score_folder, "targets": target_folder,
            "image_root": image_root, "model_cache": model_cache, "images": images}


class _SyntheticBackbone(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="dinov2", hidden_size=384, patch_size=14, num_hidden_layers=12,
        )
        self.batch_sizes = []
        self.fail = fail

    def forward(self, pixel_values):
        if self.fail:
            raise RuntimeError("synthetic forward failure")
        count = pixel_values.shape[0]
        self.batch_sizes.append(count)
        return SimpleNamespace(last_hidden_state=torch.zeros((count, 1025, 384), dtype=torch.float32))


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    sources = _write_fixture(tmp_path / "fixture", monkeypatch)
    output = tmp_path / "plan"
    report = population.prepare_spatial_risk(sources["scores"], sources["targets"], output)
    return {**sources, "plan": output, "report": report}


def test_default_population_contract_rejects_small_fixture(tmp_path, monkeypatch):
    sources = _write_fixture(tmp_path / "fixture", monkeypatch)
    monkeypatch.setattr(population, "_EXPECTED_COUNTS", {
        "image_count": 288, "fit_image_count": 192, "tune_image_count": 96,
        "group_count": 144, "fit_group_count": 96, "tune_group_count": 48,
        "pair_count": 3840, "fit_pair_count": 3072, "tune_pair_count": 768,
        "pair_weight_total": 5952, "fit_image_incidence_weight": 62,
    })
    assert population._config()["max_batches"] == 144
    assert population._config()["raw_feature_bytes"] == 452_984_832
    output = tmp_path / "wrong-cohort"
    with pytest.raises(ValueError, match="full-cohort counts or threshold"):
        population.prepare_spatial_risk(sources["scores"], sources["targets"], output)
    assert not output.exists()


def test_plan_output_budget_rejects_before_creating_directory(tmp_path, monkeypatch):
    sources = _write_fixture(tmp_path / "fixture", monkeypatch)
    monkeypatch.setattr(population, "_OUTPUT_LIMIT_BYTES", 100)
    output = tmp_path / "over-budget-plan"
    with pytest.raises(OSError, match="plan exceeds"):
        population.prepare_spatial_risk(sources["scores"], sources["targets"], output)
    assert not output.exists()


def test_prepare_binds_every_sorted_endpoint_and_native_processor_footprint(prepared):
    plan = json.loads((prepared["plan"] / "plan.json").read_text(encoding="utf-8"))
    assert prepared["report"]["scientific_status"] == "MODEL_FREE_PLAN_READY"
    assert [row["image_id"] for row in plan["images"]] == sorted(prepared["images"])
    assert len(plan["images"]) == 8
    assert plan["cohort"]["counts"] == _small_counts()
    for row in plan["images"]:
        width, height = row["crop_size"]
        x0, y0, x1, y1 = row["source_bbox_xyxy_exclusive"]
        bounds = row["input_binding"]["token_bounds_xyxy_exclusive"]
        source_bounds = row["token_bounds_source_xyxy_exclusive"]
        assert row["population_selection"] == "ALL_FROZEN_TARGET_ENDPOINTS"
        assert "source_extrema" not in row
        assert bounds[0] == [0.0, 0.0, width / 32, height / 32]
        assert source_bounds[0] == [x0, y0, x0 + width / 32, y0 + height / 32]
        assert source_bounds[-1][2:] == [x1, y1]
    assert population.spatial_risk_preparation_report(prepared["plan"]) == prepared["report"]


def test_dependency_roles_and_frozen_source_bindings_are_enforced(tmp_path, monkeypatch):
    sources = _write_fixture(tmp_path / "fixture", monkeypatch, cross_role=True)
    output = tmp_path / "cross-role-plan"
    with pytest.raises(ValueError, match="dependency crosses FIT/TUNE"):
        population.prepare_spatial_risk(sources["scores"], sources["targets"], output)
    assert not output.exists()


def test_synthetic_extraction_roundtrip_uses_two_image_batches(prepared, monkeypatch):
    monkeypatch.setattr(
        matcher, "load_dinov2_correspondence_backbone",
        lambda *_: pytest.fail("real DINO loader called"),
    )
    backbone = _SyntheticBackbone()
    output = prepared["root"] / "cache"
    report = population.extract_spatial_risk(prepared["plan"], output, backbone=backbone)
    with np.load(output / population.CACHE_ARTIFACT, allow_pickle=False) as cache:
        ids, features = cache["image_ids"].tolist(), cache["patch_features"]
    assert ids == prepared["report"]["selected_image_ids"]
    assert features.shape == (8, 1024, 384) and features.dtype == np.float32
    assert backbone.batch_sizes == [2, 2, 2, 2]
    assert report["producer_kind"] == "SYNTHETIC_TEST"
    assert report["scientific_status"] == "SYNTHETIC_TEST_ONLY"
    assert report["counts"]["batch_sizes"] == [2, 2, 2, 2]
    assert report["counts"]["model_load_count"] == 0
    assert report["counts"]["raw_feature_bytes"] == 8 * 1024 * 384 * 4
    assert report["identity_group_and_target_values_are_features"] is False
    assert population.spatial_risk_preparation_report(output) == report


@pytest.mark.parametrize("malformation", ["shape", "dtype", "finite", "binding"])
def test_malformed_raw_tokens_or_bindings_fail_without_cache(prepared, monkeypatch, malformation):
    original = matcher.extract_dinov2_patch_features

    def malformed(backbone, crops):
        result = original(backbone, crops)
        if malformation == "shape":
            result["patch_features"] = result["patch_features"][:, :-1]
        elif malformation == "dtype":
            result["patch_features"] = result["patch_features"].astype(np.float64)
        elif malformation == "finite":
            result["patch_features"][0, 0, 0] = np.nan
        else:
            result["input_bindings"][0]["token_bounds_xyxy_exclusive"][0][0] += 1
        return result

    monkeypatch.setattr(matcher, "extract_dinov2_patch_features", malformed)
    output = prepared["root"] / f"malformed-{malformation}"
    with pytest.raises(ValueError):
        population.extract_spatial_risk(prepared["plan"], output, backbone=_SyntheticBackbone())
    assert not (output / population.CACHE_ARTIFACT).exists()
    report = population.spatial_risk_preparation_report(output)
    assert report["status"] == "FAILED"


def test_model_load_forward_failure_and_timeout_leave_no_promotable_cache(prepared, monkeypatch, tmp_path):
    def failed_loader(*_):
        raise RuntimeError("synthetic model loader failure")

    monkeypatch.setattr(matcher, "load_dinov2_correspondence_backbone", failed_loader)
    load_output = prepared["root"] / "load-failure"
    with pytest.raises(RuntimeError, match="synthetic model loader failure"):
        population.extract_spatial_risk(prepared["plan"], load_output)
    load_report = population.spatial_risk_preparation_report(load_output)
    assert load_report["status"] == "FAILED"
    assert load_report["counts"]["model_load_attempt_count"] == 1
    assert not (load_output / population.CACHE_ARTIFACT).exists()

    forward_output = prepared["root"] / "forward-failure"
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        population.extract_spatial_risk(
            prepared["plan"], forward_output, backbone=_SyntheticBackbone(fail=True),
        )
    assert population.spatial_risk_preparation_report(forward_output)["status"] == "FAILED"
    assert not (forward_output / population.CACHE_ARTIFACT).exists()

    completed = prepared["root"] / "timeout-after-run"
    population.extract_spatial_risk(prepared["plan"], completed, backbone=_SyntheticBackbone())
    timed_out = population.record_spatial_risk_timeout(completed, "extract", 600)
    assert timed_out["status"] == "INCOMPLETE"
    assert not (completed / population.CACHE_ARTIFACT).exists()
    assert population.spatial_risk_preparation_report(completed)["status"] == "INCOMPLETE"

    absent = tmp_path / "absent-timeout"
    timeout = population.record_spatial_risk_timeout(absent, "extract", 600)
    assert timeout["status"] == "INCOMPLETE" and timeout["report_path"] is None
    assert not absent.exists()


def test_report_detects_target_crop_model_and_synthetic_label_drift(prepared, tmp_path):
    target = prepared["targets"] / "targets.json"
    target_original = target.read_bytes()
    try:
        target.write_bytes(target_original + b" ")
        with pytest.raises(ValueError, match="changed|artifact changed"):
            population.spatial_risk_preparation_report(prepared["plan"])
    finally:
        target.write_bytes(target_original)

    plan = json.loads((prepared["plan"] / "plan.json").read_text(encoding="utf-8"))
    crop = prepared["scores"] / plan["images"][0]["crop_artifact"]
    source_image = Path(plan["images"][0]["source_image_path"])
    weight = Path(plan["model_spec"]["weights"]["path"])
    originals = [source_image.read_bytes(), crop.read_bytes(), weight.read_bytes()]
    try:
        source_image.write_bytes(originals[0] + b"changed")
        with pytest.raises(ValueError, match="changed"):
            population.spatial_risk_preparation_report(prepared["plan"])
        source_image.write_bytes(originals[0])
        crop.write_bytes(originals[1] + b"changed")
        with pytest.raises(ValueError, match="changed"):
            population.spatial_risk_preparation_report(prepared["plan"])
        crop.write_bytes(originals[1])
        weight.write_bytes(originals[2] + b"changed")
        with pytest.raises(ValueError, match="changed"):
            population.spatial_risk_preparation_report(prepared["plan"])
    finally:
        source_image.write_bytes(originals[0])
        crop.write_bytes(originals[1])
        weight.write_bytes(originals[2])

    output = prepared["root"] / "tamper-label"
    population.extract_spatial_risk(prepared["plan"], output, backbone=_SyntheticBackbone())
    run_path, report_path = output / "run.json", output / "report.json"
    run_bytes, report_bytes = run_path.read_bytes(), report_path.read_bytes()
    run = json.loads(run_bytes)
    run["producer_kind"] = "PINNED_DINOV2_USER_LOCAL"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="run metadata|report differs"):
            population.spatial_risk_preparation_report(output)
    finally:
        run_path.write_bytes(run_bytes)
        report_path.write_bytes(report_bytes)

    plan_path = prepared["plan"] / "plan.json"
    run_path = prepared["plan"] / "run.json"
    plan_bytes, run_bytes = plan_path.read_bytes(), run_path.read_bytes()
    plan_data, run = json.loads(plan_bytes), json.loads(run_bytes)
    plan_data["implementation_bindings"]["src/pferi/spatial_risk_preparation.py"] = "0" * 64
    plan_data["current_implementation_sha256"] = population._canonical_hash(
        plan_data["implementation_bindings"],
    )
    plan_path.write_text(json.dumps(plan_data), encoding="utf-8")
    run["implementation_bindings"] = plan_data["implementation_bindings"]
    run["current_implementation_sha256"] = plan_data["current_implementation_sha256"]
    run["plan_sha256"] = sha256_file(plan_path)
    run["artifacts_sha256"]["plan.json"] = sha256_file(plan_path)
    run_path.write_text(json.dumps(run), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="implementation changed"):
            population.spatial_risk_preparation_report(prepared["plan"])
    finally:
        plan_path.write_bytes(plan_bytes)
        run_path.write_bytes(run_bytes)


@pytest.mark.parametrize("mutation", ["finite", "shape", "order", "schema"])
def test_cache_replay_rejects_changed_arrays(prepared, mutation):
    output = prepared["root"] / "cache-tamper"
    population.extract_spatial_risk(prepared["plan"], output, backbone=_SyntheticBackbone())
    cache_path, run_path = output / population.CACHE_ARTIFACT, output / "run.json"
    cache_bytes, run_bytes = cache_path.read_bytes(), run_path.read_bytes()
    with np.load(cache_path, allow_pickle=False) as cache:
        image_ids, features = cache["image_ids"], cache["patch_features"]
    if mutation == "finite":
        features[0, 0, 0] = np.nan
    elif mutation == "shape":
        features = features[:, :-1, :]
    elif mutation == "order":
        image_ids = image_ids[::-1]
    with cache_path.open("wb") as handle:
        if mutation == "schema":
            np.savez(handle, image_ids=image_ids, patch_features=features, extra=np.asarray([1]))
        else:
            np.savez(handle, image_ids=image_ids, patch_features=features)
    run = json.loads(run_bytes)
    run["artifacts_sha256"][population.CACHE_ARTIFACT] = sha256_file(cache_path)
    run_path.write_text(json.dumps(run), encoding="utf-8")
    try:
        expected = {"finite": "finite", "shape": "1024x384", "order": "IDs", "schema": "only"}[mutation]
        with pytest.raises(ValueError, match=expected):
            population.spatial_risk_preparation_report(output)
    finally:
        cache_path.write_bytes(cache_bytes)
        run_path.write_bytes(run_bytes)


def test_cache_output_limit_uses_exact_npz_size(prepared, monkeypatch, tmp_path):
    image_ids = prepared["report"]["selected_image_ids"]
    features = np.zeros((len(image_ids), 1024, 384), dtype=np.float32)
    expected = io.BytesIO()
    np.savez(expected, image_ids=np.asarray(image_ids, dtype=np.str_), patch_features=features)
    payload_size = expected.getbuffer().nbytes
    folder = tmp_path / "cache-budget"
    folder.mkdir()
    (folder / "retained.txt").write_text("keep", encoding="utf-8")
    existing_size = (folder / "retained.txt").stat().st_size

    monkeypatch.setattr(population, "_OUTPUT_LIMIT_BYTES", existing_size + payload_size - 1)
    with pytest.raises(OSError, match="output ceiling"):
        population._write_cache(folder, image_ids, features)
    assert sorted(path.name for path in folder.iterdir()) == ["retained.txt"]

    monkeypatch.setattr(population, "_OUTPUT_LIMIT_BYTES", existing_size + payload_size)
    population._write_cache(folder, image_ids, features)
    assert (folder / population.CACHE_ARTIFACT).stat().st_size == payload_size
    assert population._output_bytes(folder) == existing_size + payload_size


def test_fresh_output_and_protected_source_trees_are_enforced(prepared):
    with pytest.raises(FileExistsError):
        population.prepare_spatial_risk(prepared["scores"], prepared["targets"], prepared["plan"])
    protected = [prepared["scores"], prepared["targets"], prepared["image_root"],
                 prepared["model_cache"], prepared["plan"]]
    for index, root in enumerate(protected):
        output = root / f"nested-{index}"
        with pytest.raises(ValueError, match="protected input tree"):
            population.extract_spatial_risk(prepared["plan"], output, backbone=_SyntheticBackbone())
        assert not output.exists()


def test_cli_prepare_and_model_free_report(prepared, tmp_path, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_spatial_risk.py"
    spec = importlib.util.spec_from_file_location("spatial_risk_cli_smoke", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    output = tmp_path / "cli-plan"
    assert cli.main([
        "prepare", "--scores", str(prepared["scores"]), "--targets", str(prepared["targets"]),
        "--output", str(output), "--worker",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "COMPLETED"
    assert cli.main(["report", "--run", str(output), "--worker"]) == 0
    assert json.loads(capsys.readouterr().out)["scientific_status"] == "MODEL_FREE_PLAN_READY"


@pytest.mark.parametrize(("command", "seconds"), [("prepare", 60), ("extract", 600), ("report", 60)])
def test_cli_parent_enforces_worker_timeout_and_thread_caps(command, seconds, monkeypatch, tmp_path, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_spatial_risk.py"
    spec = importlib.util.spec_from_file_location("spatial_risk_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(risk_preparation, "_git_commit", lambda root: "synthetic-commit")
    output = tmp_path / "not-created"
    args = {
        "prepare": ["prepare", "--scores", "scores", "--targets", "targets", "--output", str(output)],
        "extract": ["extract", "--plan", "plan", "--output", str(output)],
        "report": ["report", "--run", "run"],
    }[command]

    def timeout_worker(forwarded, **kwargs):
        assert forwarded[-1] == "--worker"
        assert kwargs["timeout"] == seconds and kwargs["capture_output"] and kwargs["text"]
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
        assert json.loads(captured.out)["status"] == "INCOMPLETE"
