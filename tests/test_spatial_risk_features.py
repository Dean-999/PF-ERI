from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from pferi import correspondence, spatial_risk, spatial_risk_features as features
from pferi.data.core import sha256_file


def _binding(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(features.spatial_risk_preparation, "_EXPECTED_COUNTS", {"pair_count": 1})
    root = tmp_path / "spatial_risk"
    cache = root / "cache"
    plan_folder = root / "plan"
    score_folder = root / "scores"
    target_folder = root / "targets"
    image_root = root / "images"
    model_cache = root / "model"
    for path in (cache, plan_folder, score_folder, target_folder, image_root, model_cache):
        path.mkdir(parents=True, exist_ok=True)

    input_path = root / "source.json"
    input_path.write_text('{"source":"bound"}\n', encoding="utf-8")
    plan = {
        "prepared_plan_folder": str(plan_folder.resolve()),
        "input_manifest": {"source:original.json": _binding(input_path)},
        "source": {
            "score_folder": str(score_folder.resolve()),
            "target_folder": str(target_folder.resolve()),
            "image_root": str(image_root.resolve()),
            "model_cache": str(model_cache.resolve()),
        },
    }
    for name, payload in {
        "plan.json": b"plan\n", "run.json": b"run\n", "report.json": b"report\n",
        "patch_features.npz": b"synthetic raw cache binding\n",
    }.items():
        (cache / name).write_bytes(payload)

    image_ids = [f"image_{index}" for index in range(4)]
    rng = np.random.default_rng(20261031)
    tokens = rng.standard_normal((4, 1024, 384)).astype(np.float32)
    context = {
        "cache_folder": cache,
        "run": {"producer_kind": "SYNTHETIC_TEST", "input_manifest": {}},
        "plan": plan,
        "tokens": tokens,
        "image_ids": image_ids,
        "pair_indices": np.asarray([[0, 1]], dtype=np.int64),
        "pair_ids": ["pair_0000"],
        "m_scores": np.asarray([0.73], dtype=np.float64),
        "qualities": np.asarray([[[0.8, 0.4, 0.1, 32, 32],
                                  [0.6, 0.7, 0.2, 40, 32]]], dtype=np.float64),
        "data": {
            "targets": np.asarray([1], dtype=np.int64),
            "proposals": np.asarray([0], dtype=np.int64),
            "weights": np.asarray([2.0], dtype=np.float64),
            "roles": np.asarray(["FIT"]),
            "pair_ids": ["pair_0000"],
            "endpoint_groups": [("group_a", "group_b")],
            "source_labels": np.asarray(["snpa"]),
        },
    }
    context["manifest"] = features._source_manifest(cache, plan)
    implementation = {"src/pferi/spatial_risk_features.py": "a" * 64,
                      "scripts/train_spatial_risk.py": "b" * 64}

    def load_context(*_args, **_kwargs):
        features.risk_preparation._assert_manifest_current(context["manifest"])
        return context

    monkeypatch.setattr(features, "_implementation_bindings", lambda: implementation)
    monkeypatch.setattr(features, "_load_bound_context", load_context)
    return {"root": root, "cache": cache, "context": context, "implementation": implementation}


def _rewrite_run(folder: Path, run: dict) -> None:
    (folder / "run.json").write_text(
        json.dumps(run, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def test_one_pair_uses_one_35_lp_bundle_and_persists_verified_features(source, monkeypatch):
    solver_calls = []
    real_solver = correspondence._solve

    def counted_solver(*args, **kwargs):
        solver_calls.append(args[0])
        return real_solver(*args, **kwargs)

    monkeypatch.setattr(correspondence, "_solve", counted_solver)
    output = source["root"] / "features"
    report = features.write_spatial_risk_features(source["cache"], output)
    assert len(solver_calls) == 35
    assert report["status"] == "COMPLETED"
    assert report["counts"]["solver_entry_count"] == 35
    assert report["counts"]["solver_completion_count"] == 35
    assert report["counts"]["reverse_optimization_count"] == 0
    assert report["counts"]["certificate_count"] == 1
    assert report["normalized_width_count"] == 68
    assert report["maximum_normalized_width"] <= 1e-7
    with pytest.raises(FileExistsError):
        features.write_spatial_risk_features(source["cache"], output)

    saved = np.load(output / "features.npz", allow_pickle=False)
    assert set(saved.files) == features._ARRAY_KEYS
    arrays = {name: saved[name] for name in saved.files}
    assert arrays["pair_ids"].tolist() == ["pair_0000"]
    assert arrays["pair_indices"].dtype == np.dtype("int64")
    assert arrays["costs"].dtype == np.dtype("float64")
    block = correspondence.dinov2_block_query_inputs(source["context"]["tokens"][[0, 1]])
    np.testing.assert_array_equal(arrays["costs"][0], block["costs"])

    certificate = features._read_certificate(output / "certificates" / "0000.json.gz")
    assert certificate["pair_index"] == 0
    assert certificate["pair_id"] == "pair_0000"
    assert certificate["endpoints"] == ["image_0", "image_1"]
    expected = spatial_risk.spatial_pair_features(
        block["costs"], certificate["forward"], 0.73,
        source["context"]["qualities"][0],
    )
    np.testing.assert_array_equal(arrays["shared_scalars"][0], expected["shared_scalars"])
    np.testing.assert_array_equal(arrays["global_gaps"][0], expected["global_gaps"])
    np.testing.assert_array_equal(arrays["regional_gaps"][0], expected["regional_gaps"])

    def no_solver(*_args, **_kwargs):
        pytest.fail("saved feature replay entered an LP solver")

    monkeypatch.setattr(correspondence, "_solve", no_solver)
    assert features.inspect_spatial_risk_features(output) == report
    loaded = features.load_spatial_risk_features(output)
    assert set(loaded["arrays"]) == features._ARRAY_KEYS
    assert set(loaded["standardizers"]) == {"token", "cost", "shared", "global_gaps", "regional_gaps"}
    assert loaded["data"]["source_labels"].tolist() == ["snpa"]
    assert loaded["data"]["endpoint_groups"] == [("group_a", "group_b")]
    assert loaded["tokens"].dtype == np.dtype("float32")
    assert (output / "certificates" / "0000.json.gz").is_file()


def test_fit_moments_ignore_tune_tokens_and_pair_features(source):
    context = source["context"]
    tokens = context["tokens"].copy()
    tokens[2:] = 1e5
    pair_indices = np.asarray([[0, 1], [2, 3]], dtype=np.int64)
    roles = np.asarray(["FIT", "TUNE"])
    data = {"weights": np.asarray([2.0, 100.0]), "roles": roles}
    arrays = {
        "pair_indices": pair_indices,
        "costs": np.stack((np.zeros((64, 64)), np.full((64, 64), 9.0))),
        "shared_scalars": np.stack((np.zeros(46), np.full(46, 7.0))),
        "global_gaps": np.stack((np.zeros(2), np.ones(2))),
        "regional_gaps": np.stack((np.zeros(32), np.ones(32))),
    }
    fitted = features._fit_standardizers(arrays, tokens, data)
    tokens[2:] = -1e20
    arrays["costs"][1] = -3.0
    arrays["shared_scalars"][1] = -4.0
    arrays["global_gaps"][1] = 5e100
    arrays["regional_gaps"][1] = -5e100
    changed = features._fit_standardizers(arrays, tokens, data)
    for name in fitted:
        for field in ("mean", "scale"):
            np.testing.assert_array_equal(changed[name][field], fitted[name][field])


def test_context_load_keeps_validated_original_source_names_and_rejects_mixed_source(
    tmp_path, monkeypatch,
):
    root = tmp_path / "spatial_risk"
    cache, plan_folder, score_folder, target_folder = (
        root / "cache", root / "plan", root / "scores", root / "targets",
    )
    for folder in (cache, plan_folder, score_folder, target_folder, root / "images", root / "model"):
        folder.mkdir(parents=True, exist_ok=True)
    (score_folder / "scores.json").write_text(json.dumps({"pairs": [{
        "pair_id": "pair_0", "image_a": "image_0", "image_b": "image_1", "score": 0.73,
    }]}), encoding="utf-8")
    plan = {
        "prepared_plan_folder": str(plan_folder.resolve()),
        "input_manifest": {},
        "images": [
            {"image_id": f"image_{index}"} for index in range(4)
        ],
        "source": {"score_folder": str(score_folder), "target_folder": str(target_folder)},
    }
    run = {"stage": "extract", "status": "COMPLETED", "producer_kind": "SYNTHETIC_TEST"}
    ids = [f"image_{index}" for index in range(4)]
    tokens = np.ones((4, 1024, 384), dtype=np.float32)
    pair = {"pair_id": "pair_0", "image_a": "image_0", "image_b": "image_1"}
    target = {**pair, "score": 0.73}
    score_plan = {"pairs": [pair], "images": {
        "image_0": {"source": "snpa"}, "image_1": {"source": "snpa"},
        "image_2": {"source": "snpb"}, "image_3": {"source": "snpb"},
    }}
    sources = {
        "score_folder": score_folder, "target_folder": target_folder,
        "score_plan": score_plan, "target": {"pairs": [target]}, "image_ids": ids,
    }
    metadata = {"images": [{
        "image_id": image_id, "quality": {
            "value": 1.0, "contrast": 0.5, "exposure_clipping": 0.1,
        }, "crop_size": [32, 32],
    } for image_id in ids]}
    learning_features = np.zeros((1, 4315), dtype=np.float64)
    learning_features[0, 4304] = 0.73
    learning = {
        "pair_ids": ["pair_0"], "features": learning_features,
        "targets": np.asarray([1]), "proposals": np.asarray([0]),
        "weights": np.asarray([2.0]), "roles": np.asarray(["FIT"]),
        "endpoint_groups": [("group_0", "group_1")],
    }
    monkeypatch.setattr(features.spatial_risk_preparation, "_load_run", lambda _path: (run, plan))
    monkeypatch.setattr(features.spatial_risk_preparation, "_assert_run_plan", lambda *_args: None)
    monkeypatch.setattr(features.spatial_risk_preparation, "_load_population_sources", lambda *_args: sources)
    monkeypatch.setattr(features.spatial_risk_preparation, "_load_cache", lambda *_args: (ids, tokens))
    monkeypatch.setattr(features.spatial_risk_preparation, "_check_saved_report", lambda *_args: None)
    monkeypatch.setattr(features.risk_preparation, "_assert_manifest_current", lambda *_args: None)
    monkeypatch.setattr(features.risk, "load_risk_learning_data", lambda *_args, **_kwargs: learning)
    real_read_json = features.spatial_risk_preparation._read_json

    def read_json(path):
        return metadata if Path(path).name == "image_metadata.json" else real_read_json(path)

    monkeypatch.setattr(features.spatial_risk_preparation, "_read_json", read_json)
    for name in ("plan.json", "run.json", "report.json", "patch_features.npz"):
        (cache / name).write_bytes(name.encode())

    context = features._load_bound_context(cache, features.time.monotonic() + 60, deep=False)
    assert context["m_scores"].tolist() == [0.73]
    assert context["data"]["source_labels"].tolist() == ["snpa"]
    assert context["data"]["endpoint_groups"] == [("group_0", "group_1")]

    score_plan["images"]["image_1"]["source"] = "snpb"
    with pytest.raises(ValueError, match="do not share one source label"):
        features._load_bound_context(cache, features.time.monotonic() + 60, deep=False)


def test_artifact_source_code_schema_and_witness_tampering_are_rejected(source):
    output = source["root"] / "features"
    features.write_spatial_risk_features(source["cache"], output)
    run_path = output / "run.json"
    run_original = run_path.read_bytes()

    source_path = Path(source["context"]["plan"]["input_manifest"]["source:original.json"]["path"])
    source_original = source_path.read_bytes()
    source_path.write_bytes(source_original + b"tampered")
    try:
        with pytest.raises(ValueError, match="inputs changed"):
            features.load_spatial_risk_features(output)
    finally:
        source_path.write_bytes(source_original)

    run = json.loads(run_original)
    run["implementation_bindings"]["src/pferi/spatial_risk_features.py"] = "0" * 64
    run["current_implementation_sha256"] = features._canonical_hash(run["implementation_bindings"])
    _rewrite_run(output, run)
    with pytest.raises(ValueError, match="implementation changed"):
        features.load_spatial_risk_features(output)
    run_path.write_bytes(run_original)

    run = json.loads(run_original)
    run["pipeline_version"] = "wrong"
    _rewrite_run(output, run)
    with pytest.raises(ValueError, match="schema, pipeline"):
        features.load_spatial_risk_features(output)
    run_path.write_bytes(run_original)

    run = json.loads(run_original)
    run["counts"]["solver_entry_count"] = 34
    _rewrite_run(output, run)
    with pytest.raises(ValueError, match="solver counters"):
        features.load_spatial_risk_features(output)
    run_path.write_bytes(run_original)

    features_path = output / "features.npz"
    features_original = features_path.read_bytes()
    loaded = features._npz_read(features_path, features._ARRAY_KEYS)
    loaded["costs"][0, 0, 0] += 0.25
    features_path.write_bytes(features._npz_payload(loaded))
    run = json.loads(run_original)
    run["artifacts_sha256"]["features.npz"] = sha256_file(features_path)
    _rewrite_run(output, run)
    with pytest.raises(ValueError, match="cost matrix differs"):
        features.inspect_spatial_risk_features(output)
    features_path.write_bytes(features_original)
    run_path.write_bytes(run_original)

    certificate_path = output / "certificates" / "0000.json.gz"
    certificate_original = certificate_path.read_bytes()
    certificate = json.loads(gzip.decompress(certificate_original))
    certificate["endpoints"] = ["changed", "pair"]
    certificate_path.write_bytes(gzip.compress(json.dumps(certificate).encode(), mtime=0))
    run = json.loads(run_original)
    run["artifacts_sha256"]["certificates/0000.json.gz"] = sha256_file(certificate_path)
    _rewrite_run(output, run)
    with pytest.raises(ValueError, match="certificate source binding"):
        features.inspect_spatial_risk_features(output)
    certificate_path.write_bytes(certificate_original)
    run_path.write_bytes(run_original)

    cache_artifact = source["cache"] / "patch_features.npz"
    cache_original = cache_artifact.read_bytes()
    cache_artifact.write_bytes(cache_original + b"tampered")
    try:
        with pytest.raises(ValueError, match="inputs changed"):
            features.load_spatial_risk_features(output)
    finally:
        cache_artifact.write_bytes(cache_original)


def test_completed_loader_requires_report_bound_to_run_and_artifacts(source):
    output = source["root"] / "features-report-binding"
    features.write_spatial_risk_features(source["cache"], output)
    report_path = output / "report.json"
    original = report_path.read_bytes()
    report = json.loads(original)
    report["input_manifest_sha256"] = "0" * 64
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="report differs"):
        features.load_spatial_risk_features(output)

    report_path.write_bytes(original)
    report_path.unlink()
    with pytest.raises(ValueError, match="report is missing"):
        features.load_spatial_risk_features(output)


def test_report_resource_failure_leaves_nonloadable_failure_receipt(source, monkeypatch):
    output = source["root"] / "report-publication-failure"
    real_write_json = features._write_json
    original_output_limit = features.OUTPUT_LIMIT_BYTES

    def fail_completed_report(root, path, value):
        if Path(path).name == "report.json" and value.get("status") == "COMPLETED":
            monkeypatch.setattr(features, "OUTPUT_LIMIT_BYTES", features._output_bytes(root))
        return real_write_json(root, path, value)

    monkeypatch.setattr(features, "_write_json", fail_completed_report)
    with pytest.raises(OSError, match="output ceiling"):
        features.write_spatial_risk_features(source["cache"], output)

    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert run["status"] == "FAILED"
    assert run["error"]["type"] == "OSError"
    assert "output ceiling" in run["error"]["message"]
    assert report["status"] == "FAILED"
    monkeypatch.setattr(features, "OUTPUT_LIMIT_BYTES", original_output_limit)
    with pytest.raises(ValueError, match="partial spatial-risk feature runs"):
        features.load_spatial_risk_features(output)


def test_invalid_width_and_lp_failure_remain_visible(source, monkeypatch):
    gap = {"lower_exact": "0/1", "upper_exact": "1/1000"}
    bundle = {"queries": [{"normalizer": 0.25,
                           "down": {"gap": gap}, "up": {"gap": gap}}]}
    with pytest.raises(ValueError, match="normalized gap interval exceeds 1e-7"):
        features._validate_widths(bundle)

    def failed_solver(*_args, **_kwargs):
        raise RuntimeError("synthetic LP failure")

    monkeypatch.setattr(correspondence, "_solve", failed_solver)
    output = source["root"] / "lp-failure"
    with pytest.raises(RuntimeError, match="synthetic LP failure"):
        features.write_spatial_risk_features(source["cache"], output)
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "FAILED"
    assert run["counts"]["solver_entry_count"] == 1
    assert run["counts"]["solver_completion_count"] == 0
    assert run["counts"]["solver_failure_count"] == 1
    assert run["error"]["message"] == "synthetic LP failure"
    assert not (output / "features.npz").exists()
    with pytest.raises(ValueError, match="partial spatial-risk feature runs"):
        features.load_spatial_risk_features(output)


def test_resource_write_and_protected_output_failures_are_recorded(source, monkeypatch):
    output = source["root"] / "resource-failure"
    real_write = features._write_bytes

    with monkeypatch.context() as patch:
        def limited_write(root, path, payload):
            if path.name == "0000.json.gz":
                patch.setattr(features, "OUTPUT_LIMIT_BYTES", features._output_bytes(root) + len(payload) - 1)
            return real_write(root, path, payload)

        patch.setattr(features, "_write_bytes", limited_write)
        with pytest.raises(OSError, match="output ceiling"):
            features.write_spatial_risk_features(source["cache"], output)
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "FAILED"
    assert run["error"]["type"] == "OSError"

    protected_output = source["cache"] / "nested-output"
    with pytest.raises(ValueError, match="protected input tree"):
        features.write_spatial_risk_features(source["cache"], protected_output)
    receipt_path = source["root"] / "absent-timeout"
    receipt = features.record_spatial_risk_features_timeout(receipt_path)
    assert receipt["status"] == "INCOMPLETE" and receipt["report_path"] is None
    assert not receipt_path.exists()


def test_timeout_receipt_keeps_only_durable_pair_lower_bounds(source, monkeypatch):
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt("simulated hard stop during a pair")

    monkeypatch.setattr(features.correspondence_batch, "fixed_query_batch_gaps", interrupted)
    output = source["root"] / "timed-out"
    with pytest.raises(KeyboardInterrupt):
        features.write_spatial_risk_features(source["cache"], output)
    before = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert before["status"] == "RUNNING"
    assert before["active_pair_row_index"] == 0
    assert before["counts"]["completed_pair_count"] == 0

    receipt = features.record_spatial_risk_features_timeout(output)
    assert receipt["status"] == "INCOMPLETE"
    assert receipt["counts"]["solver_entry_count"] == 0
    assert receipt["solver_counter_status"] == "DURABLE_LOWER_BOUNDS_PARTIAL_PAIR_UNOBSERVED"
    assert "PARTIAL_PAIR_MAY_HAVE_SOLVER_ENTRIES" in receipt["solver_activity_observation"]
    assert not (output / "features.npz").exists()
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["solver_counter_status"] == "DURABLE_LOWER_BOUNDS_PARTIAL_PAIR_UNOBSERVED"
    with pytest.raises(ValueError, match="partial spatial-risk feature runs"):
        features.load_spatial_risk_features(output)
