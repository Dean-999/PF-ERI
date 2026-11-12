import csv
import json
from fractions import Fraction

import numpy as np
import pytest
import yaml
from PIL import Image

from pferi import matcher
from pferi.data.core import sha256_file
from pferi import risk_preparation as preparation


def _rle(height=5, width=6):
    mask = np.zeros((height, width), dtype=bool)
    mask[1:4, 1:5] = True
    flat = mask.reshape(-1, order="F")
    counts, previous, run = [], False, 0
    for value in flat:
        if bool(value) == previous:
            run += 1
        else:
            counts.append(run)
            run, previous = 1, bool(value)
    counts.append(run)
    return json.dumps({"size": [height, width], "counts": counts})


def _resources(tmp_path, *, include_tune_negative=True, duplicate_cross_crop=False):
    image_root = tmp_path / "images"
    definitions = [
        ("fit_a1", "lynx_fit_a", "fit_a"), ("fit_a2", "lynx_fit_a", "fit_a"),
        ("fit_b1", "lynx_fit_b", "fit_b"), ("fit_b2", "lynx_fit_b", "fit_b"),
        ("fit_c1", "lynx_fit_c", "fit_c"), ("fit_c2", "lynx_fit_c", "fit_c"),
        ("tune_a1", "lynx_tune_a", "tune_a"), ("tune_a2", "lynx_tune_a", "tune_a"),
        ("tune_b1", "lynx_tune_b", "tune_b"), ("tune_b2", "lynx_tune_b", "tune_b"),
        ("tune_c1", "lynx_tune_c", "tune_c"), ("tune_c2", "lynx_tune_c", "tune_c"),
    ]
    marker_by_id, pixels_by_id, rows = {}, {}, []
    for index, (image_id, identity, group) in enumerate(definitions, 1):
        relative = f"CzechLynx/snpa/{identity}/{image_id}.png"
        path = image_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        yy, xx = np.indices((5, 6))
        pixels = np.empty((5, 6, 3), dtype=np.uint8)
        pixels[:, :, 0] = index
        pixels[:, :, 1] = 25 + yy * 9 + xx * 3
        pixels[:, :, 2] = 90 + yy * 5 + xx * 7
        Image.fromarray(pixels, mode="RGB").save(path)
        marker_by_id[index] = image_id
        pixels_by_id[image_id] = pixels[1:4, 1:5].copy()
        rows.append({
            "source": "snpa", "date": "01-01-2026", "encounter": f"enc_{image_id}",
            "unique_name": identity, "path": relative, "trap_id": "trap-1",
            "mask": _rle(), "pose": "UNKNOWN", "split-geo_aware": "train",
            "split-time_open": "UNKNOWN", "split-time_closed": "train", "split-pose": "test",
        })

    if duplicate_cross_crop:
        fit = image_root / "CzechLynx/snpa/lynx_fit_a/fit_a1.png"
        tune = image_root / "CzechLynx/snpa/lynx_tune_a/tune_a1.png"
        with Image.open(fit) as image:
            fit_pixels = np.asarray(image).copy()
        with Image.open(tune) as image:
            tune_pixels = np.asarray(image).copy()
        tune_pixels[1:4, 1:5] = fit_pixels[1:4, 1:5]
        Image.fromarray(tune_pixels, mode="RGB").save(tune)
        pixels_by_id["tune_a1"] = pixels_by_id["fit_a1"].copy()

    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1", "image_ids": ["fit_a1"],
        "individual_ids": ["lynx_fit_a"], "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    config = tmp_path / "resources.yaml"
    config.write_text(yaml.safe_dump({"paths": {
        "metadata_csv": str(metadata), "image_root": str(image_root),
        "exposure": str(exposure), "model_cache": str(tmp_path / "model-cache"),
    }}), encoding="utf-8")

    roles = {
        "rg_lynx_fit_a": "FIT", "rg_lynx_fit_b": "FIT", "rg_lynx_fit_c": "FIT",
        "rg_lynx_tune_a": "TUNE", "rg_lynx_tune_b": "TUNE", "rg_lynx_tune_c": "TUNE",
    }
    pairs = [
        {"pair_id": "fit_a", "image_a": "fit_a1", "image_b": "fit_a2", "weight": 1},
        {"pair_id": "fit_b", "image_a": "fit_b1", "image_b": "fit_b2", "weight": 1},
        {"pair_id": "fit_c", "image_a": "fit_c1", "image_b": "fit_c2", "weight": 1},
        {"pair_id": "tune_same", "image_a": "tune_a1", "image_b": "tune_a2", "weight": 2},
    ]
    if include_tune_negative:
        pairs.extend([
            {"pair_id": "tune_orthogonal", "image_a": "tune_a1", "image_b": "tune_b1", "weight": 1},
            {"pair_id": "tune_opposite", "image_a": "tune_a1", "image_b": "tune_c1", "weight": 3},
        ])
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "schema_version": "pferi.risk_pair_selection.1", "group_roles": roles,
        "pairs": pairs, "extraction_max_seconds": 120,
    }), encoding="utf-8")
    return config, selection, metadata, image_root, marker_by_id, pixels_by_id


def _feature_map():
    values = {}
    for image_id, dimension in (
        ("fit_a1", 0), ("fit_a2", 0), ("tune_a1", 0), ("tune_a2", 0),
        ("fit_b1", 1), ("fit_b2", 1), ("tune_b1", 1),
        ("fit_c1", 2), ("fit_c2", 2),
    ):
        row = np.zeros(2152, dtype=np.float32)
        row[dimension] = 1
        values[image_id] = row
    row = np.zeros(2152, dtype=np.float32)
    row[0] = -1
    values["tune_c1"] = row
    return values


def _plan(tmp_path, monkeypatch=None, *, include_tune_negative=True, duplicate_cross_crop=False):
    config, selection, metadata, image_root, markers, pixels = _resources(
        tmp_path, include_tune_negative=include_tune_negative,
        duplicate_cross_crop=duplicate_cross_crop,
    )
    if monkeypatch is not None:
        monkeypatch.setattr(matcher, "load_miewid_model", lambda *_: pytest.fail("model loaded"))
        monkeypatch.setattr(matcher, "extract_miewid_features", lambda *_: pytest.fail("real extractor called"))
    catalog_report = preparation.write_risk_catalog(config, tmp_path / "catalog")
    plan_report = preparation.write_risk_plan(config, selection, tmp_path / "plan")
    return config, selection, metadata, image_root, markers, pixels, catalog_report, plan_report


def _extract(tmp_path, marker_by_id, *, callback=None, plan_folder=None):
    feature_map = _feature_map()
    observed = []
    if callback is None:
        def callback(crops):
            ids = [marker_by_id[int(np.asarray(crop)[0, 0, 0])] for crop in crops]
            observed.extend(ids)
            return np.stack([feature_map[image_id] for image_id in ids])
    output = tmp_path / "scores"
    report = preparation.extract_risk_scores(
        plan_folder or tmp_path / "plan", output, extract_features=callback,
        model_spec={"producer": "synthetic fixture", "purpose": "unit test"},
        producer_kind="SYNTHETIC_TEST",
    )
    return output, report, observed, feature_map


def _oracle(pairs):
    candidates = sorted({float(pair["score"]) for pair in pairs})
    candidates.append(float(np.nextafter(candidates[-1], np.inf)))
    return min(
        (sum((Fraction(pair["weight"]) for pair in pairs
              if int(pair["score"] >= threshold) != pair["identity_reference"]), Fraction(0)), threshold)
        for threshold in candidates
    )


def _snapshot(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for path in folder.rglob("*") if path.is_file()}


def test_synthetic_score_and_target_flow_deduplicates_batches_and_replays_readonly(tmp_path, monkeypatch):
    crop_decoder = preparation._crop_image
    monkeypatch.setattr(preparation, "_crop_image", lambda *_: pytest.fail("metadata stage decoded an image"))
    _, _, _, _, markers, pixels, catalog_report, plan_report = _plan(tmp_path, monkeypatch)
    monkeypatch.setattr(preparation, "_crop_image", crop_decoder)
    assert catalog_report["counts"]["image_count"] == 12
    assert "images" not in catalog_report
    assert plan_report["counts"]["pair_count"] == 6

    callback_sizes, crops_seen = [], []
    observed = []
    feature_map = _feature_map()

    def extract(crops):
        callback_sizes.append(len(crops))
        images = [np.asarray(crop).copy() for crop in crops]
        crops_seen.extend(images)
        ids = [markers[int(image[0, 0, 0])] for image in images]
        observed.extend(ids)
        for image_id, pixels_seen in zip(ids, images):
            assert np.array_equal(pixels_seen, pixels[image_id])
        return np.stack([feature_map[image_id] for image_id in ids])

    score_folder, score_report, _, _ = _extract(tmp_path, markers, callback=extract)
    plan = json.loads((tmp_path / "plan" / "plan.json").read_text())
    expected_ids = sorted(plan["images"])
    assert observed == expected_ids
    assert len(set(observed)) == len(expected_ids)
    assert callback_sizes == [8, 2]
    assert len(crops_seen) == len(expected_ids) == 10
    metadata = json.loads((score_folder / "image_metadata.json").read_text())
    assert [row["image_id"] for row in metadata["images"]] == expected_ids
    assert all((score_folder / row["crop_artifact"]).is_file() for row in metadata["images"])
    assert all(row["source_binding"]["bbox_xyxy_exclusive"] == [1, 1, 5, 4]
               for row in metadata["images"])

    scores = json.loads((score_folder / "scores.json").read_text())["pairs"]
    score_by_id = {row["pair_id"]: row["score"] for row in scores}
    assert score_by_id == {
        "fit_a": 1.0, "fit_b": 1.0, "fit_c": 1.0,
        "tune_same": 1.0, "tune_orthogonal": 0.0, "tune_opposite": -1.0,
    }
    assert score_report["counts"]["scored_image_count"] == 10
    assert score_report["producer_kind"] == "SYNTHETIC_TEST"
    targets_report = preparation.prepare_risk_targets(score_folder, tmp_path / "targets")
    targets = json.loads((tmp_path / "targets" / "targets.json").read_text())
    assert targets["threshold"] == 1.0
    assert targets["target_status"] == "SYNTHETIC_TEST_TARGETS"
    assert targets["training_run_admitted"] is False
    assert targets["cal_test_evaluation"] == "NOT_EVALUATED"
    assert targets["tune_weighted_error"] == 0.0
    assert all(row["proposal"] == int(row["score"] >= 1.0) for row in targets["pairs"])
    assert all(row["error_target"] == int(row["proposal"] != row["identity_reference"])
               for row in targets["pairs"])
    assert targets["counts"]["FIT"]["proposal"] == {"0": 0, "1": 3}
    assert targets["counts"]["FIT"]["error"] == {"0": 3, "1": 0}
    assert targets["counts"]["FIT"]["conditional_error"]["0"] == {"correct": 0, "error": 0}
    assert targets["counts"]["FIT"]["conditional_error"]["1"] == {"correct": 3, "error": 0}
    assert targets["counts"]["TUNE"]["proposal"] == {"0": 2, "1": 1}
    assert targets["counts"]["TUNE"]["error"] == {"0": 3, "1": 0}
    assert targets_report["cal_test_evaluation"] == "NOT_EVALUATED"

    monkeypatch.setattr(preparation, "_crop_image", lambda *_: pytest.fail("report decoded a raw image"))
    monkeypatch.setattr(matcher, "load_miewid_model", lambda *_: pytest.fail("report loaded a model"))
    monkeypatch.setattr(matcher, "extract_miewid_features", lambda *_: pytest.fail("report extracted features"))
    for folder, expected_report in (
        (tmp_path / "catalog", catalog_report), (tmp_path / "plan", plan_report),
        (score_folder, score_report), (tmp_path / "targets", targets_report),
    ):
        before = _snapshot(folder)
        assert preparation.regenerate_risk_report(folder) == expected_report
        assert _snapshot(folder) == before


@pytest.mark.parametrize("bad_features, message", [
    (lambda count: np.ones((count, 2), dtype=np.float32), "exactly"),
    (lambda count: np.full((count, 2152), np.nan, dtype=np.float32), "finite"),
    (lambda count: np.zeros((count, 2152), dtype=np.float32), "nonzero norms"),
])
def test_bad_feature_batches_fail_visibly_without_promotable_scores(tmp_path, bad_features, message):
    _, _, _, _, markers, _, _, _ = _plan(tmp_path)
    folder, output = tmp_path / "plan", tmp_path / "scores"

    with pytest.raises(ValueError, match=message):
        _extract(tmp_path, markers, plan_folder=folder,
                 callback=lambda crops: bad_features(len(crops)))
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "FAILED"
    assert run["error"]["type"] == "ValueError"
    assert not (output / "features.npz").exists()
    assert not (output / "scores.json").exists()
    assert preparation.regenerate_risk_report(output)["status"] == "FAILED"
    with pytest.raises(ValueError, match="not COMPLETED"):
        preparation.prepare_risk_targets(output, tmp_path / "targets")


def test_callback_exception_keeps_failure_context_and_no_score_artifact(tmp_path):
    _, _, _, _, markers, _, _, _ = _plan(tmp_path)

    def fail(_crops):
        raise RuntimeError("synthetic callback failure")

    with pytest.raises(RuntimeError, match="synthetic callback failure"):
        _extract(tmp_path, markers, callback=fail)
    result = json.loads((tmp_path / "scores" / "run.json").read_text())
    assert result["status"] == "FAILED"
    assert result["failure_stage"] == "feature_extraction"
    assert result["error"] == {"type": "RuntimeError", "message": "synthetic callback failure"}
    assert "score" not in json.loads((tmp_path / "scores" / "report.json").read_text())


def test_input_and_implementation_drift_fail_before_callback(tmp_path, monkeypatch):
    config, selection, metadata, _, markers, _, _, _ = _plan(tmp_path)
    metadata.write_bytes(metadata.read_bytes() + b"\n")
    called = []
    with pytest.raises(ValueError, match="inputs changed"):
        _extract(tmp_path, markers, callback=lambda crops: called.append(crops))
    assert called == []
    assert not (tmp_path / "scores").exists()

    monkeypatch.undo()
    marker = tmp_path / "implementation_marker.py"
    marker.write_text("initial", encoding="utf-8")
    monkeypatch.setattr(preparation, "IMPLEMENTATION_FILES", (str(marker),))
    config, selection, _, _, markers, _ = _resources(tmp_path / "implementation", include_tune_negative=True)
    preparation.write_risk_plan(config, selection, tmp_path / "implementation-plan")
    marker.write_text("changed", encoding="utf-8")
    called.clear()
    with pytest.raises(ValueError, match="implementation changed"):
        _extract(tmp_path, markers, plan_folder=tmp_path / "implementation-plan",
                 callback=lambda crops: called.append(crops))
    assert called == []
    assert not (tmp_path / "scores").exists()


def test_tune_threshold_matches_independent_weighted_oracle_and_tie_rule():
    pairs = [
        {"pair_id": "negative_low", "role": "TUNE", "score": 0.1, "identity_reference": 0, "weight": 10},
        {"pair_id": "positive_low", "role": "TUNE", "score": 0.1, "identity_reference": 1, "weight": 1},
        {"pair_id": "negative_high", "role": "TUNE", "score": 0.9, "identity_reference": 0, "weight": 1},
        {"pair_id": "positive_high", "role": "TUNE", "score": 0.9, "identity_reference": 1, "weight": 10},
    ]
    threshold, error_weight, total_weight, _ = preparation._weighted_tune_threshold(pairs)
    assert (error_weight, threshold) == _oracle(pairs)
    assert threshold == 0.9
    assert total_weight == 22

    tied = [
        {"pair_id": "different", "role": "TUNE", "score": 0.5, "identity_reference": 0, "weight": 1},
        {"pair_id": "same", "role": "TUNE", "score": 0.5, "identity_reference": 1, "weight": 1},
    ]
    threshold, error_weight, _, _ = preparation._weighted_tune_threshold(tied)
    assert (error_weight, threshold) == _oracle(tied)
    assert threshold == 0.5
    assert error_weight == 1


def test_tune_threshold_matches_exhaustive_oracle_for_tied_weighted_scores():
    for seed in range(20):
        pairs = []
        for index in range(12):
            pairs.append({
                "pair_id": f"p{index}", "role": "TUNE",
                "score": (-0.5, 0.0, 0.0, 0.25, 0.75)[(index + seed) % 5],
                "identity_reference": index % 2,
                "weight": (1, 0.5, 2, 1.5)[(index + 2 * seed) % 4],
            })
        threshold, error_weight, _, _ = preparation._weighted_tune_threshold(pairs)
        assert (error_weight, threshold) == _oracle(pairs)


def test_fit_outcomes_and_weights_cannot_select_m_threshold():
    tune = [
        {"pair_id": "different", "role": "TUNE", "score": 0.1, "identity_reference": 0, "weight": 1},
        {"pair_id": "same", "role": "TUNE", "score": 0.9, "identity_reference": 1, "weight": 1},
    ]
    expected = preparation._weighted_tune_threshold(tune)
    for reference in (0, 1):
        fit = {"pair_id": "fit", "role": "FIT", "score": -1.0,
               "identity_reference": reference, "weight": 1_000_000}
        assert preparation._weighted_tune_threshold([fit, *tune]) == expected


def test_pinned_model_artifact_drift_refuses_scores_without_loading_a_model(tmp_path, monkeypatch):
    _plan(tmp_path)
    artifact = tmp_path / "synthetic-model-artifact.bin"
    artifact.write_bytes(b"synthetic test bytes; not model weights")
    spec = {
        "model_id": matcher.MIEWID_MODEL_ID,
        "revision": matcher.MIEWID_MODEL_REVISION,
        "embedding_dimension": 2152,
        "feature": preparation.feature_cache._MIEWID_FEATURE,
        "device": "cpu", "dtype": "float32",
        "processor_config": preparation.feature_cache._MIEWID_PROCESSOR_CONFIG,
        "model_artifacts": {"test": {"path": str(artifact), "sha256": sha256_file(artifact)}},
    }
    monkeypatch.setattr(matcher, "miewid_model_config", lambda _: spec)
    monkeypatch.setattr(matcher, "load_miewid_model", lambda *_: pytest.fail("must not load a model"))

    def mutate_model_artifact(crops):
        artifact.write_bytes(b"changed synthetic bytes")
        return np.ones((len(crops), 2152), dtype=np.float32)

    with pytest.raises(ValueError, match="model artifact changed"):
        preparation.extract_risk_scores(
            tmp_path / "plan", tmp_path / "scores", extract_features=mutate_model_artifact,
            model_spec=spec, producer_kind="PINNED_MIEWID_USER_LOCAL",
        )
    assert preparation.regenerate_risk_report(tmp_path / "scores")["status"] == "FAILED"
    assert not (tmp_path / "scores" / "features.npz").exists()
    assert not (tmp_path / "scores" / "scores.json").exists()
    with pytest.raises(ValueError, match="model artifact changed"):
        preparation.extract_risk_scores(
            tmp_path / "plan", tmp_path / "before-callback",
            extract_features=lambda _: pytest.fail("changed weights must refuse before callback"),
            model_spec=spec, producer_kind="PINNED_MIEWID_USER_LOCAL",
        )
    assert not (tmp_path / "before-callback").exists()


def test_target_preparation_rejects_tune_missing_identity_class(tmp_path):
    _, _, _, _, markers, _, _, _ = _plan(tmp_path, include_tune_negative=False)
    score_folder, _, _, _ = _extract(tmp_path, markers)
    with pytest.raises(ValueError, match="both identity_reference classes"):
        preparation.prepare_risk_targets(score_folder, tmp_path / "targets")
    assert not (tmp_path / "targets").exists()


def test_cross_role_identical_native_pixels_fail_even_with_different_raw_files(tmp_path):
    _, _, _, image_root, markers, _, _, _ = _plan(tmp_path, duplicate_cross_crop=True)
    fit = image_root / "CzechLynx/snpa/lynx_fit_a/fit_a1.png"
    tune = image_root / "CzechLynx/snpa/lynx_tune_a/tune_a1.png"
    assert sha256_file(fit) != sha256_file(tune)
    called = []
    with pytest.raises(ValueError, match="identical native crops cross FIT/TUNE"):
        _extract(tmp_path, markers, callback=lambda crops: called.append(crops))
    assert called == []
    assert json.loads((tmp_path / "scores" / "run.json").read_text())["status"] == "FAILED"


def test_crop_artifact_tampering_breaks_readonly_report_replay(tmp_path):
    _, _, _, _, markers, _, _, _ = _plan(tmp_path)
    score_folder, _, _, _ = _extract(tmp_path, markers)
    metadata = json.loads((score_folder / "image_metadata.json").read_text())
    crop_path = score_folder / metadata["images"][0]["crop_artifact"]
    crop_path.write_bytes(crop_path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="artifact changed"):
        preparation.regenerate_risk_report(score_folder)


def test_run_fingerprint_mutation_is_rejected(tmp_path):
    _, _, _, _, markers, _, _, _ = _plan(tmp_path)
    score_folder, _, _, _ = _extract(tmp_path, markers)
    run_path = score_folder / "run.json"
    run = json.loads(run_path.read_text())
    run["input_manifest"]["tampered"] = {"path": "unused", "sha256": "0" * 64}
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="input manifest fingerprint"):
        preparation.regenerate_risk_report(score_folder)


def test_cooperative_deadline_and_external_timeout_never_promote_scores(tmp_path, monkeypatch):
    _, _, _, _, markers, _, _, _ = _plan(tmp_path)
    calls = []
    ticks = iter((0.0, 121.0))
    monkeypatch.setattr(preparation.time, "monotonic", lambda: next(ticks, 121.0))
    with pytest.raises(TimeoutError, match="extraction_max_seconds"):
        _extract(tmp_path, markers, callback=lambda crops: calls.append(crops))
    assert calls == []
    report = preparation.regenerate_risk_report(tmp_path / "scores")
    assert report["status"] == "INCOMPLETE"
    assert report["counts"]["scored_pair_count"] is None
    assert not (tmp_path / "scores" / "features.npz").exists()

    monkeypatch.undo()
    _, _, _, _, markers, _, _, _ = _plan(tmp_path / "external")
    score_folder, _, _, _ = _extract(tmp_path / "external", markers)
    late_report = preparation.record_risk_timeout(score_folder, "extract", 1)
    assert late_report["status"] == "INCOMPLETE"
    assert late_report["counts"]["scored_pair_count"] is None
    assert not (score_folder / "features.npz").exists()
    assert not (score_folder / "scores.json").exists()
    with pytest.raises(ValueError, match="not COMPLETED"):
        preparation.prepare_risk_targets(score_folder, tmp_path / "late-targets")


def test_timeout_with_existing_partial_output_folder_creates_unknown_incomplete_record(tmp_path):
    folder = tmp_path / "partial"
    folder.mkdir()
    (folder / "plan.json").write_text("partial", encoding="utf-8")
    report = preparation.record_risk_timeout(folder, "extract", 1)
    assert report["status"] == "INCOMPLETE"
    assert report["counts"]["planned_pair_count"] is None
    assert report["counts"]["scored_pair_count"] is None
    assert not (folder / "plan.json").exists()
    assert preparation.regenerate_risk_report(folder) == report


def test_timeout_invalidates_late_metadata_and_target_outputs(tmp_path):
    config, selection, *_ = _resources(tmp_path)
    catalog = tmp_path / "catalog"
    plan = tmp_path / "plan"
    preparation.write_risk_catalog(config, catalog)
    preparation.write_risk_plan(config, selection, plan)
    _, _, _, _, markers, _, _, _ = _plan(tmp_path / "flow")
    scores, _, _, _ = _extract(tmp_path / "flow", markers)
    targets = tmp_path / "targets"
    preparation.prepare_risk_targets(scores, targets)
    for stage, folder, artifact in (
        ("catalog", catalog, "catalog.json"), ("prepare", plan, "plan.json"),
        ("targets", targets, "targets.json"),
    ):
        report = preparation.record_risk_timeout(folder, stage, 60)
        assert report["status"] == "INCOMPLETE"
        assert not (folder / artifact).exists()
        assert preparation.regenerate_risk_report(folder) == report


def test_output_folders_are_exclusive_and_existing_data_is_preserved(tmp_path):
    config, selection, *_ = _resources(tmp_path)
    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        preparation.write_risk_plan(config, selection, existing)
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def _nomination_design(tmp_path, config, catalog):
    design = {
        "schema_version": preparation.risk.NOMINATION_SCHEMA,
        "method_version": preparation.risk.NOMINATION_METHOD,
        "resources_config": str(config), "source_catalog": str(catalog), "seed": 20261030,
        "sources": ["snpa"], "fit_groups_per_source": 3, "tune_groups_per_source": 3,
        "extraction_max_seconds": 600,
    }
    path = tmp_path / "nomination-design.json"
    path.write_text(json.dumps(design))
    return path


def test_nomination_binds_design_preserves_catalog_and_prepares_real_source_bytes(tmp_path, monkeypatch):
    config, *_ = _resources(tmp_path)
    catalog = tmp_path / "catalog"
    preparation.write_risk_catalog(config, catalog)
    before = _snapshot(catalog)
    design = _nomination_design(tmp_path, config, catalog)
    marker = tmp_path / "added-code-binding.txt"
    marker.write_text("new preparation code; source data unchanged")
    monkeypatch.setattr(preparation, "IMPLEMENTATION_FILES", (*preparation.IMPLEMENTATION_FILES, str(marker)))
    monkeypatch.setattr(preparation, "_crop_image", lambda *_: pytest.fail("nomination must not decode"))
    monkeypatch.setattr(matcher, "load_miewid_model", lambda *_: pytest.fail("nomination must not load a model"))
    nominated = tmp_path / "nomination"
    report = preparation.write_risk_nomination(design, nominated)
    assert _snapshot(catalog) == before
    assert report["counts"] == {
        "group_count": 6, "represented_identity_count": 6, "image_count": 12, "pair_count": 18,
    }
    assert report["config_sha256"] == sha256_file(design)
    assert report["real_scores"] == "NOT_EXTRACTED"
    run = json.loads((nominated / "run.json").read_text())
    assert run["input_manifest"]["source_catalog_run"]["sha256"] == sha256_file(catalog / "run.json")
    assert run["input_manifest"]["nomination_design"]["sha256"] == sha256_file(design)
    assert str(marker) in run["implementation_bindings"]
    assert preparation.regenerate_risk_report(nominated) == report
    plan_report = preparation.write_risk_plan(config, nominated / "selection.json", tmp_path / "nominated-plan")
    assert plan_report["counts"]["image_count"] == 12
    assert plan_report["counts"]["pair_count"] == 18
    plan = json.loads((tmp_path / "nominated-plan" / "plan.json").read_text())
    assert all(row["error_target"] is None for row in plan["pairs"])
    assert plan["extraction_max_seconds"] == 600


def test_nomination_refuses_changed_catalog_inputs_and_design_drift(tmp_path, monkeypatch):
    config, _, metadata, *_ = _resources(tmp_path)
    catalog = tmp_path / "catalog"
    preparation.write_risk_catalog(config, catalog)
    design = _nomination_design(tmp_path, config, catalog)
    original_metadata = metadata.read_bytes()
    metadata.write_bytes(original_metadata + b"\n")
    with pytest.raises(ValueError, match="inputs changed"):
        preparation.write_risk_nomination(design, tmp_path / "changed-source")
    assert not (tmp_path / "changed-source").exists()
    metadata.write_bytes(original_metadata)
    nominate = preparation.risk.nominate_risk_selection

    def drift(*args):
        result = nominate(*args)
        design.write_text(design.read_text() + "\n")
        return result

    monkeypatch.setattr(preparation.risk, "nominate_risk_selection", drift)
    with pytest.raises(ValueError, match="nomination_design"):
        preparation.write_risk_nomination(design, tmp_path / "changed-design")
    assert not (tmp_path / "changed-design").exists()
