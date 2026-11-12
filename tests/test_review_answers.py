import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from pferi.data.core import load_config
from pferi.data.evidence import load_learning_bundle, evidence_target, summarize_learning_bundle
from pferi.data.review_answers import (
    collect_reference_recovery_answers, collect_review_answers,
    inspect_review_preparation, summarize_review_answers,
)
from pferi.data.review_materials import (
    load_review_inventory, prepare_qualification, prepare_reference_recovery,
    register_qualification_exposure,
)
from test_review_materials import _component_review_source, _fixture, _synthetic_recovery_source


def _review(tmp_path, *, spatial=False):
    config, closed, rows, image_root, metadata, _ = _fixture(tmp_path / "source")
    if spatial:
        import csv

        for row in rows:
            path = image_root / row["path"]
            with Image.open(path) as image:
                image.resize((12, 10), Image.Resampling.NEAREST).save(path)
            row["mask"] = json.dumps({"size": [10, 12], "counts": [0, 120]})
        with metadata.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    root = tmp_path / "qualification"
    preparation = prepare_qualification(config, root, closed_input_path=closed)
    bundle = json.loads((root / "private/learning.json").read_text())
    case_id = bundle["cases"][0]["case_id"]
    canonical = {
        "a": {"visibility": "YES", "detail": "YES", "region": [0.1, 0.2, 0.6, 0.8]},
        "b": {"visibility": "YES", "detail": "NO", "region": [0.2, 0.1, 0.9, 0.7]},
        "same_side": "YES", "common_extent": "YES",
    }
    paths = []
    for assessor, binding in preparation["packets"].items():
        order = binding["image_order"][case_id]
        components = {
            "a": canonical[order["a"]], "b": canonical[order["b"]],
            "same_side": "YES", "common_extent": "YES",
        }
        answers = {
            "schema_version": "pferi.review_answers.1", "packet_id": binding["packet_id"],
            "assessor_id": assessor, "session_wall_seconds": 123.0,
            "judgments": [{
                "case_id": case_id, "prior_exposure": "NO", "elapsed_seconds": 90.0,
                "status": "COMPLETE", "components": components, "reason": "synthetic anatomy note",
            }],
        }
        if assessor == "assessor_a":
            answers["judgments"].append({
                "case_id": bundle["cases"][1]["case_id"], "prior_exposure": "UNKNOWN",
                "elapsed_seconds": 10, "status": "INCOMPLETE", "components": None,
                "reason": "stopped before completing the case",
            })
        path = tmp_path / f"{assessor}.json"
        path.write_text(json.dumps(answers), encoding="utf-8")
        paths.append(path)
    return config, root, paths, canonical


def test_binding_audit_retains_native_regions_and_separates_config_drift(tmp_path):
    from pferi.data.review_answers import audit_evidence_binding
    from pferi.data.core import sha256_file

    config, root, paths, canonical = _review(tmp_path)
    first_export = json.loads(paths[0].read_text())
    preparation = json.loads((root / "private/preparation.json").read_text())
    order = preparation["packets"][first_export["assessor_id"]]["image_order"][first_export["judgments"][0]["case_id"]]
    display_side = next(display for display, canonical_side in order.items() if canonical_side == "a")
    first_export["judgments"][0]["components"][display_side]["detail"] = "UNKNOWN"
    paths[0].write_text(json.dumps(first_export))
    collect_review_answers(root, paths, root / "private/collected")
    originals = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    config.write_text(config.read_text() + "\n# Later resource registration.\n")
    with pytest.raises(ValueError, match="resources_config"):
        inspect_review_preparation(root)
    report = audit_evidence_binding(config, [root])
    assert report["cohorts"][0]["historical_config_drift"][0]["input"] == "resources_config"
    assert report["cohorts"][0]["original_export_mapping"] == "VERIFIED"
    complete = [row for row in report["observations"] if row["regions"]["a"]]
    assert len(complete) == 2
    assert all(row["regions"]["a"]["normalized_region"] == canonical["a"]["region"] for row in complete)
    assert all(row["components"]["detail_b"]["state"] == "NO" for row in complete)
    assert report["component_support"]["detail_b"]["source_applicable_by_state"]["NO"]["observation_count"] == 2
    assert sum(report["component_support"][field]["source_applicable_by_state"]["UNKNOWN"]["observation_count"]
               for field in ("detail_a", "detail_b")) == 1
    assert report["component_support"]["visibility_a"]["raw_status_counts"]["INCOMPLETE"] == 1
    assert report["component_support"]["visibility_a"]["raw_status_counts"]["MISSING"] == 9
    assert report["training_readiness"] == "HOLD" and report["model_calls"] == 0
    assert not any(value["training_mask"] for row in report["observations"] for value in row["components"].values())
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert sha256_file(config) == report["config_sha256"]

    metadata = Path(load_config(config)["paths"]["metadata_csv"])
    metadata.write_text(metadata.read_text() + "\n")
    with pytest.raises(ValueError, match="historical evidence input changed: metadata_csv"):
        audit_evidence_binding(config, [root])


def test_binding_audit_rejects_changed_delivered_pixels(tmp_path):
    from pferi.data.review_answers import audit_evidence_binding

    config, root, paths, _ = _review(tmp_path)
    collect_review_answers(root, paths, root / "private/collected")
    asset = next((root / "assessor_a/images").glob("*.png"))
    with Image.open(asset) as image:
        changed = image.copy()
    changed.putpixel((0, 0), (1, 2, 3))
    changed.save(asset)
    with pytest.raises(ValueError, match="artifact binding changed"):
        audit_evidence_binding(config, [root])


def test_source_development_connects_exact_original_regions_to_partial_loss(tmp_path, monkeypatch):
    from pferi import matcher
    from pferi.data.review_answers import load_evidence_development
    from pferi.data.evidence import COMPONENT_FIELDS, source_component_target
    torch = pytest.importorskip("torch")
    from pferi.evidence import check_evidence_development, make_evidence_targets

    def forbidden(*_args, **_kwargs):
        raise AssertionError("source development check attempted model execution")

    monkeypatch.setattr(matcher, "load_miewid_model", forbidden)
    monkeypatch.setattr(matcher, "extract_miewid_features", forbidden)
    config, root, paths, canonical = _review(tmp_path)
    collect_review_answers(root, paths, root / "private/collected")
    originals = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    data = load_evidence_development(config, [root])
    sample = next(item for item in data["samples"] if item["regions"]["a"])
    assert sample["targets"]["detail_b"] == "NO"
    assert sample["source"]["resolution_status"] == "UNADJUDICATED"
    assert sample["source"]["purpose"] == "QUALIFICATION"
    assert sample["reference_type"] == "SOURCE_SINGLE_ASSESSOR"
    assert sample["independent_reference"] is False
    assert sample["regions"]["a"] == canonical["a"]["region"]
    binding = sample["input_bindings"]["a"]
    image_root = Path(load_config(config)["paths"]["image_root"])
    with Image.open(image_root / binding["source_path"]) as image:
        expected = image.convert("RGB").crop(tuple(binding["region_input"]["source_pixel_box_xyxy_exclusive"]))
    assert sample["region_images"]["a"].size == expected.size
    assert sample["region_images"]["a"].tobytes() == expected.tobytes()
    incomplete = next(item for item in data["samples"] if item["exclusions"]["visibility_a"] == "INCOMPLETE")
    assert all(value is None for value in incomplete["targets"].values())

    report = check_evidence_development(data)
    assert report["status"] == "DATA_TARGET_LOSS_CHAIN_PASSED"
    assert report["execution"] == {"encoder_loads": 0, "optimizer_steps": 0, "tensor_source": "SYNTHETIC_ZERO_LOGITS"}
    assert report["component_counts"] == dict.fromkeys(COMPONENT_FIELDS, 2)
    assert report["gradient_checks"]["excluded_nonzero_gradients"] == 0
    assert all(path.read_bytes() == value for path, value in originals.items())
    encoded = make_evidence_targets([item["targets"] for item in data["samples"]])
    assert int(encoded["mask"].sum()) == 12
    assert encoded["values"].dtype == torch.int64
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/inspect_resources.py"),
               "--config", str(config), "--evidence-development", str(root)]
    cli = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(cli.stdout)["component_counts"] == report["component_counts"]

    protected = copy.deepcopy(data["audit"]["observations"][0])
    protected["purpose"] = "EVALUATION"
    with pytest.raises(ValueError, match="original qualification"):
        source_component_target(protected)
    sample["region_images"]["a"] = Image.new("RGB", expected.size)
    with pytest.raises(ValueError, match="pixels differ"):
        check_evidence_development(data)


def test_source_regions_connect_to_query_and_solver_free_certificate(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import numpy as np

    from pferi import correspondence, matcher
    from pferi.data.review_answers import load_evidence_development

    def forbidden(*_args, **_kwargs):
        raise AssertionError("native query/certificate check attempted model or solver execution")

    for name in ("load_miewid_model", "extract_miewid_features", "extract_miewid_feature_tensors"):
        monkeypatch.setattr(matcher, name, forbidden)
    config, root, paths, _ = _review(tmp_path)
    collect_review_answers(root, paths, root / "private/collected")
    originals = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    data = load_evidence_development(config, [root])
    labels = copy.deepcopy([sample["targets"] for sample in data["samples"]])
    checked = 0
    for sample in data["samples"]:
        if any(sample["regions"][side] is None for side in ("a", "b")):
            continue
        grids = {side: matcher.native_region_grid(
            sample["images"][side], sample["regions"][side], (2, 2),
        ) for side in ("a", "b")}
        for side, grid in grids.items():
            expected = sample["input_bindings"][side]["region_input"]["crop_pixel_box_xyxy_exclusive"]
            assert grid["region_bbox_xyxy_exclusive"] == expected
            assert int(grid["region_pixel_counts"].sum()) == (expected[2] - expected[0]) * (expected[3] - expected[1])
        # Synthetic costs exercise connectivity; they do not estimate anatomy.
        costs = np.full((4, 4), 4.0)
        np.fill_diagonal(costs, 0.0)
        problem = {
            "costs": costs,
            "support": np.outer(grids["a"]["region_fraction"], grids["b"]["region_fraction"]),
            "row_capacity": grids["a"]["capacity"], "col_capacity": grids["b"]["capacity"],
            "rejection_cost": 1.0, "ambiguity_budget": 0.2, "screening_error_budget": 0.1,
        }
        result = correspondence.screened_partial_transport_evidence(**problem)
        allocation_problem = {key: value for key, value in problem.items() if key != "support"}
        allocation_problem.update(
            row_region_fraction=grids["a"]["region_fraction"],
            col_region_fraction=grids["b"]["region_fraction"],
        )
        allocation_result = correspondence.screened_region_allocation_evidence(
            **allocation_problem
        )
        with monkeypatch.context() as no_solver:
            no_solver.setattr(correspondence, "linprog", forbidden)
            no_solver.setattr(correspondence, "_solve", forbidden)
            assert correspondence.verify_screened_partial_transport_evidence(result, **problem)
            assert correspondence.verify_screened_region_allocation_evidence(
                allocation_result, **allocation_problem
            )
        checked += 1
    assert checked == 2
    assert [sample["targets"] for sample in data["samples"]] == labels
    assert data["independent_references_created"] is False
    assert data["training_run_admitted"] is False
    assert all(path.read_bytes() == content for path, content in originals.items())


def _correspondence_inspector():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/inspect_resources.py"
    spec = importlib.util.spec_from_file_location("correspondence_inspector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DEFAULT_LANDMARK_REGION = object()


def _landmark_source(tmp_path, *, pose_a=None, pose_b=None,
                     region_a=_DEFAULT_LANDMARK_REGION, region_b=_DEFAULT_LANDMARK_REGION):
    import csv
    import hashlib
    import numpy as np

    from pferi import matcher
    from pferi.data.core import sha256_file
    from pferi.data.review_materials import _crop_image

    config, _, _, _ = _review(tmp_path, spatial=True)
    metadata = Path(load_config(config)["paths"]["metadata_csv"])
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)

    mask = np.zeros((10, 12), dtype=bool)
    mask[2:8, 3:10] = True
    flat = mask.reshape(-1, order="F")
    counts, previous, run = [], False, 0
    for value in flat:
        if bool(value) == previous:
            run += 1
        else:
            counts.append(run)
            run, previous = 1, bool(value)
    counts.append(run)
    mask_text = json.dumps({"size": [10, 12], "counts": counts})
    region = [1 / 7, 1 / 6, 5 / 7, 5 / 6]
    default_pose = {
        "roi_left": [4, 3], "roi_right": [8, 3], "crop_left": [3, 2],
        "crop_right": [10, 2],
    }
    pose_a = default_pose if pose_a is None else pose_a
    pose_b = default_pose if pose_b is None else pose_b
    for row in rows[:2]:
        row["mask"] = mask_text
    rows[0]["pose"] = pose_a if isinstance(pose_a, str) else json.dumps(pose_a)
    rows[1]["pose"] = pose_b if isinstance(pose_b, str) else json.dumps(pose_b)
    with metadata.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    config_data = load_config(config)
    image_root = Path(config_data["paths"]["image_root"])
    regions = {
        "a": region if region_a is _DEFAULT_LANDMARK_REGION else region_a,
        "b": region if region_b is _DEFAULT_LANDMARK_REGION else region_b,
    }
    bindings, full_grids, query_grids = {}, [], []
    for side, row, selected_region in zip(("a", "b"), rows[:2], (regions["a"], regions["b"])):
        path = row["path"]
        native, pixels = _crop_image(image_root / path, row["mask"])
        crop = Image.fromarray(pixels)
        full_grids.append(matcher.native_region_grid(crop, [0, 0, 1, 1], (4, 4)))
        query_grid = None if selected_region is None else matcher.native_region_grid(crop, selected_region, (4, 4))
        bindings[side] = {
            "source_path": path, "source_image_sha256": native["source_image_sha256"],
            "native_input": native, "source": row["source"], "individual_id": row["unique_name"],
            "image_id": Path(path).stem, "split-pose": row["split-pose"],
            "region_input": None if query_grid is None else {
                "normalized_region": selected_region,
                "crop_size": query_grid["native_size"],
                "crop_pixel_box_xyxy_exclusive": query_grid["region_bbox_xyxy_exclusive"],
            },
        }
        query_grids.append(query_grid)

    feature_config = {"grid_shape": [4, 4]}
    manifest = {"source": {"case_id": "synthetic-landmarks"},
                "input_bindings": bindings, "regions": regions}
    report = {
        "schema_version": "pferi.correspondence_input_check.1",
        "status": "MODEL_FREE_INPUT_PREFLIGHT", "git_commit": "historical-test-commit",
        "resources_config_sha256": sha256_file(config),
        "input_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "config_sha256": hashlib.sha256(json.dumps(feature_config, sort_keys=True).encode()).hexdigest(),
        "feature_config": feature_config, "input_manifest": manifest,
        "implementation_sha256": {"src/pferi/data/review_answers.py": "0" * 64},
        "native_grids": full_grids, "query_grids": query_grids,
    }
    report_path = tmp_path / "correspondence-report.json"
    report_path.write_text(json.dumps(report, default=lambda value: value.tolist()), encoding="utf-8")
    return config, report_path, metadata, image_root, rows


def _write_landmark_metadata(metadata, rows):
    import csv

    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        fieldnames = csv.DictReader(handle).fieldnames
    with metadata.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_landmark_binding_uses_offset_non_square_grid_and_half_open_membership(tmp_path, monkeypatch):
    import pferi
    from pferi import matcher
    from pferi.data.review_answers import inspect_correspondence_landmarks

    config, report_path, _, _, _ = _landmark_source(tmp_path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("landmark binding attempted model or solver execution")

    monkeypatch.setattr(matcher, "load_dinov2_correspondence_backbone", forbidden)
    monkeypatch.setattr(matcher, "extract_dinov2_patch_features", forbidden)
    monkeypatch.delattr(pferi, "correspondence", raising=False)
    monkeypatch.setitem(sys.modules, "pferi.correspondence", None)
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    report = inspect_correspondence_landmarks(config, report_path)
    assert report["schema_version"] == "pferi.correspondence_landmark_binding.1"
    assert report["pipeline_version"] == "pferi.correspondence_landmark_binding.1"
    assert report["status"] == "SOURCE_FRAME_CHECK_ONLY"
    assert report["sides"]["a"]["native_size"] == [12, 10]
    assert report["sides"]["a"]["crop_size"] == [7, 6]
    assert report["sides"]["a"]["bbox_xyxy_exclusive"] == [3, 2, 10, 8]
    assert report["sides"]["a"]["raw_pose"]["roi_left"] == [4, 3]
    points = {point["name"]: point for point in report["sides"]["a"]["points"]}
    assert points["crop_left"]["native_xy"] == [0, 0]
    assert points["roi_left"]["source_xy"] == [4, 3]
    assert points["crop_left"]["cell_index"] == 0
    assert points["roi_left"]["cell_index"] == 5
    assert points["roi_left"]["in_region"] is True
    assert points["roi_right"]["in_region"] is False
    assert points["crop_right"]["in_native_crop"] is False
    assert points["crop_right"]["cell_index"] is None
    assert points["crop_right"]["in_region"] is False
    assert report["common_named_points"]["common_named_point_count"] == 4
    assert report["common_named_points"]["inside_both_crops_count"] == 3
    assert report["common_named_points"]["inside_both_rois_count"] == 1
    assert report["sides"]["a"]["pose_split"] == "test"
    assert report["sides"]["a"]["annotation_frame_status"] == "NOT_ESTABLISHED"
    assert report["execution"] == {"model_loads": 0, "encoder_batches": 0, "optimizer_steps": 0, "lp_calls": 0}
    assert report["training_run_admitted"] is False


def test_landmark_input_manifest_hash_binds_current_pose_metadata(tmp_path):
    from pferi.data.review_answers import inspect_correspondence_landmarks

    config, report_path, metadata, _, rows = _landmark_source(tmp_path)
    first = inspect_correspondence_landmarks(config, report_path)
    changed_rows = list(rows)
    changed_rows[0]["pose"] = json.dumps({"new_source_point": [3, 3]})
    _write_landmark_metadata(metadata, changed_rows)
    second = inspect_correspondence_landmarks(config, report_path)
    assert first["provenance"]["saved_input_manifest_sha256"] == second["provenance"]["saved_input_manifest_sha256"]
    assert first["input_manifest_sha256"] != second["input_manifest_sha256"]


def test_landmark_binding_preserves_missing_pose_and_absent_roi_states(tmp_path):
    from pferi.data.review_answers import inspect_correspondence_landmarks

    config, report_path, _, _, _ = _landmark_source(
        tmp_path, pose_a="", region_a=None,
    )
    report = inspect_correspondence_landmarks(config, report_path)
    assert report["sides"]["a"]["pose_status"] == "MISSING"
    assert report["sides"]["a"]["raw_pose"] is None
    assert report["sides"]["a"]["counts"]["annotated_point_count"] is None
    assert report["sides"]["b"]["points"][0]["in_region"] is True
    assert report["common_named_points"]["status"] == "UNKNOWN_POSE_SUPPORT"
    assert report["common_named_points"]["common_named_point_count"] is None

    config, report_path, _, _, _ = _landmark_source(
        tmp_path / "absent-roi", region_a=None,
    )
    report = inspect_correspondence_landmarks(config, report_path)
    assert all(point["in_region"] is None for point in report["sides"]["a"]["points"])
    assert report["common_named_points"]["inside_both_rois_count"] is None

    config, report_path, _, _, _ = _landmark_source(
        tmp_path / "empty-pose", pose_a={},
    )
    report = inspect_correspondence_landmarks(config, report_path)
    assert report["sides"]["a"]["pose_status"] == "EMPTY_OBJECT"
    assert report["sides"]["a"]["counts"]["annotated_point_count"] == 0


@pytest.mark.parametrize(("pose", "error"), [
    ("{", "malformed pose JSON"),
    ("UNKNOWN", "malformed pose JSON"),
    ('{"nan": [NaN, 0]}', "malformed pose JSON"),
    ('{"bool": [true, 0]}', "finite real coordinates"),
    ('{"outside": [12, 0]}', "outside its source image"),
])
def test_landmark_binding_rejects_malformed_nonfinite_and_out_of_source_pose(tmp_path, pose, error):
    from pferi.data.review_answers import inspect_correspondence_landmarks

    config, report_path, _, _, _ = _landmark_source(tmp_path, pose_a=pose)
    with pytest.raises(ValueError, match=error):
        inspect_correspondence_landmarks(config, report_path)


@pytest.mark.parametrize("drift", ["source", "mask", "manifest", "grid"])
def test_landmark_binding_rejects_source_mask_and_saved_report_drift(tmp_path, drift):
    from pferi.data.review_answers import inspect_correspondence_landmarks

    config, report_path, metadata, image_root, rows = _landmark_source(tmp_path)
    if drift == "source":
        image_path = image_root / rows[0]["path"]
        with Image.open(image_path) as image:
            changed = image.copy()
        changed.putpixel((0, 0), (255, 0, 0))
        changed.save(image_path)
    elif drift == "mask":
        changed_rows = list(rows)
        changed_rows[0]["mask"] = json.dumps({"size": [10, 12], "counts": [0, 120]})
        _write_landmark_metadata(metadata, changed_rows)
    elif drift == "manifest":
        report = json.loads(report_path.read_text())
        report["input_manifest"]["regions"]["a"] = [0, 0, 1, 1]
        report_path.write_text(json.dumps(report), encoding="utf-8")
    else:
        report = json.loads(report_path.read_text())
        report["native_grids"][0]["cell_bounds_xyxy_exclusive"][0][0] = 1
        report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="native source/mask/crop binding changed|input manifest hash|full native grid changed"):
        inspect_correspondence_landmarks(config, report_path)


def test_landmark_binding_cli_prints_json_and_rejects_ignored_legacy_options(tmp_path, capsys):
    config, report_path, _, _, _ = _landmark_source(tmp_path)
    inspector = _correspondence_inspector()
    assert inspector.main(["--config", str(config), "--correspondence-landmarks", str(report_path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "SOURCE_FRAME_CHECK_ONLY"
    with pytest.raises(SystemExit):
        inspector.main([
            "--config", str(config), "--correspondence-landmarks", str(report_path),
            "--correspondence-case", "case",
        ])
    with pytest.raises(SystemExit):
        inspector.main([
            "--config", str(config), "--correspondence-landmarks", str(report_path),
            "--component-folder", str(tmp_path),
        ])


def test_bound_source_pixels_connect_to_patch_costs_and_certificate(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import numpy as np
    import torch
    from types import SimpleNamespace
    from pferi import correspondence, matcher

    inspector = _correspondence_inspector()
    config, root, paths, _ = _review(tmp_path, spatial=True)
    collect_review_answers(root, paths, root / "private/collected")
    original = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    case = json.loads(paths[0].read_text())["judgments"][0]["case_id"]

    def forbidden(*_args, **_kwargs):
        raise AssertionError("test attempted real model loading")

    monkeypatch.setattr(matcher, "load_miewid_model", forbidden)
    monkeypatch.setattr(matcher, "load_dinov2_correspondence_backbone", forbidden)
    preflight = inspector.inspect_correspondence_source(config, root, case, "assessor_a")
    assert preflight["status"] == "MODEL_FREE_INPUT_PREFLIGHT"
    assert preflight["costs"] is None and preflight["execution"]["encoder_batches"] == 0
    for side, grid in zip(("a", "b"), preflight["query_grids"]):
        assert grid["region_bbox_xyxy_exclusive"] == preflight["input_manifest"]["input_bindings"][side]["region_input"]["crop_pixel_box_xyxy_exclusive"]

    class SpatialEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.tensor(1.0))
            self.config = SimpleNamespace(model_type="dinov2", hidden_size=384,
                                          patch_size=14, num_hidden_layers=12)

        def forward(self, pixel_values):
            pooled = torch.nn.functional.avg_pool2d(pixel_values, 14, 14)
            tokens = torch.zeros((len(pixel_values), 1025, 384))
            tokens[:, 1:, :3] = pooled.flatten(2).transpose(1, 2)
            tokens[:, 1:, 3] = self.anchor
            return SimpleNamespace(last_hidden_state=tokens)

    report = inspector.inspect_correspondence_source(
        config, root, case, "assessor_a", extract=True, backbone=SpatialEncoder(),
    )
    assert report["status"] == "FEATURE_COST_INTERFACE_ONLY"
    assert report["execution"]["feature_source"] == "INJECTED_TEST_BACKBONE"
    assert report["execution"]["model_loads"] == 0
    assert report["input_manifest"] == preflight["input_manifest"]
    assert np.shape(report["costs"]) == (16, 16)
    np.testing.assert_allclose(report["pooling_weight_sums"], 1)
    np.testing.assert_allclose(report["descriptor_norms"], 1)
    assert not report["training_run_admitted"] and not report["independent_references_created"]
    assert report["anatomical_validity"] == report["identity_utility"] == "NOT_EVALUATED"
    assert all(len(report[key]) == 64 for key in ("input_manifest_sha256", "config_sha256"))
    problem = {key: report[key] for key in ("costs", "support", "row_capacity", "col_capacity")}
    problem.update(rejection_cost=1.0, ambiguity_budget=0.2, screening_error_budget=0.1)
    result = correspondence.screened_partial_transport_evidence(**problem)
    assert correspondence.verify_screened_partial_transport_evidence(result, **problem)
    missing_case = json.loads(paths[0].read_text())["judgments"][1]["case_id"]
    missing = inspector.inspect_correspondence_source(
        config, root, missing_case, "assessor_a", extract=True, backbone=SpatialEncoder(),
    )
    assert missing["costs"] is not None and missing["support"] is None
    assert missing["query_status"] == "MISSING_REGION"
    assert all(value is None for value in missing["input_manifest"]["targets"].values())
    assert all(path.read_bytes() == content for path, content in original.items())

    command = [sys.executable, str(Path(inspector.__file__)), "--config", str(config),
               "--correspondence-source", str(root), "--correspondence-case", case,
               "--correspondence-assessor", "assessor_a"]
    cli = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(cli.stdout)["input_manifest_sha256"] == preflight["input_manifest_sha256"]


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
def test_correspondence_cli_bounds_worker_and_preserves_fresh_outputs(tmp_path, monkeypatch, outcome):
    inspector = _correspondence_inspector()
    monkeypatch.setattr(inspector, "inspect_correspondence_source", lambda *_args, **_kwargs: {})
    output = tmp_path / "extraction"
    args = ["--correspondence-source", str(tmp_path), "--correspondence-case", "case",
            "--correspondence-assessor", "assessor_a", "--extract-correspondence",
            "--correspondence-output", str(output)]
    calls = []

    def worker(command, **kwargs):
        calls.append(command)
        assert command[1] == "-c" and "extract=True" in command[2] and kwargs["timeout"] == 120
        compile(command[2], "correspondence-worker", "exec")
        assert command[4:8] == [str(Path(inspector.__file__).resolve().parents[1] / "configs/resources.yaml"),
                                str(tmp_path), "case", "assessor_a"]
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(command, 120, stderr=b"timeout detail")
        return subprocess.CompletedProcess(command, 0 if outcome == "success" else 2,
                                           stdout='{"status":"FEATURE_COST_INTERFACE_ONLY"}',
                                           stderr="worker detail")

    monkeypatch.setattr(inspector.subprocess, "run", worker)
    if outcome == "success":
        assert inspector.main(args) == 0
        assert json.loads((output / "report.json").read_text())["status"] == "FEATURE_COST_INTERFACE_ONLY"
    else:
        with pytest.raises(RuntimeError, match="exceeded" if outcome == "timeout" else "failed"):
            inspector.main(args)
        assert not (output / "report.json").exists()
    assert "detail" in (output / "worker.stderr.txt").read_text()
    with pytest.raises(FileExistsError):
        inspector.main(args)
    assert len(calls) == 1


@pytest.mark.parametrize("args", [
    ["--extract-correspondence"],
    ["--correspondence-source", "."],
    ["--correspondence-source", ".", "--correspondence-case", "case",
     "--correspondence-assessor", "assessor_a", "--extract-correspondence"],
    ["--correspondence-source", ".", "--correspondence-case", "case",
     "--correspondence-assessor", "assessor_a", "--extract-correspondence",
     "--correspondence-output", "unused", "--correspondence-worker"],
])
def test_correspondence_cli_rejects_incomplete_selection_or_execution_options(args):
    with pytest.raises(SystemExit):
        _correspondence_inspector().main(args)


def test_collector_preserves_originals_maps_display_sides_and_does_not_adjudicate(tmp_path):
    config, root, paths, canonical = _review(tmp_path)
    originals = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    originals.update({path: path.read_bytes() for path in paths})
    inspection = inspect_review_preparation(root)
    assert inspection["status"] == "ARTIFACT_BINDINGS_VERIFIED"
    assert inspection["learning"]["evidence_reference_states"]["MISSING"] == 6
    output = root / "private/collected"
    receipt = collect_review_answers(root, paths, output)
    inventory = load_review_inventory(config)
    bundle = load_learning_bundle(output / "learning.json", inventory)
    assert receipt["automatic_resolution"] is False
    assert len(bundle["cases"][0]["judgments"]) == 2
    for judgment in bundle["cases"][0]["judgments"]:
        assert judgment["components"] == canonical
    assert all(case["resolution"] is None and evidence_target(case) is None for case in bundle["cases"])
    summary = summarize_learning_bundle(bundle, inventory)
    assert summary["evidence_reference_states"]["UNADJUDICATED"] == 1
    assert summary["evidence_reference_states"]["INCOMPLETE"] == 1
    assert summary["evidence_reference_states"]["MISSING"] == 4
    assert all(path.read_bytes() == value for path, value in originals.items())
    with pytest.raises(FileExistsError):
        collect_review_answers(root, paths, output)
    with pytest.raises(ValueError, match="private directory"):
        collect_review_answers(root, paths, root / "assessor_a/collected")


def _witness_region_source(tmp_path, monkeypatch, *, pair_count=4):
    from pferi import risk_preparation
    from pferi.data import review_materials
    from pferi.data.core import sha256_file
    from test_review_materials import _write_witness_plan

    config, *_ = _fixture(tmp_path / "resources")
    pairs = [
        ("pair_boh_same", "foe_bohemia_same_1", "foe_bohemia_same_2"),
        ("pair_boh_diff", "foe_bohemia_different_1", "foe_bohemia_different_2"),
        ("pair_car_same", "foe_carpaths_same_1", "foe_carpaths_same_2"),
        ("pair_snpa_same", "snpa_same_1", "snpa_same_2"),
    ]
    plan, _ = _write_witness_plan(tmp_path, config, pairs[:pair_count])
    monkeypatch.setattr(review_materials, "_reference_witness_exclusions", lambda _: (set(), []))
    nomination_root = tmp_path / "nomination_run"
    nomination_root.mkdir()
    nomination = nomination_root / "nomination"
    review_materials.nominate_reference_witnesses(config, plan, nomination)
    nomination_run = {
        "schema_version": "pferi.reference_witness_run.1", "stage": "nomination",
        "status": "COMPLETED", "output_directory": str(nomination_root.resolve()),
        "artifacts_sha256": {
            f"nomination/{name}": sha256_file(nomination / name)
            for name in ("nomination.json", "report.json")
        },
    }
    (nomination_root / "run.json").write_text(json.dumps(nomination_run), encoding="utf-8")

    source_root = tmp_path / "reference_witness_regions"
    source_root.mkdir()
    (source_root / "supervisor").mkdir()
    (source_root / "supervisor/stdout.log").write_text("synthetic worker output\n", encoding="utf-8")
    (source_root / "supervisor/stderr.log").write_text("", encoding="utf-8")
    (source_root / ".DS_Store").write_bytes(b"Finder metadata outside the published region tree")
    config_sha256 = sha256_file(config)
    stub = {
        "pipeline_version": "pferi.reference_witness.1",
        "generated_at_utc": "2026-11-03T10:00:00+00:00", "git_commit": "synthetic",
        "config_sha256": config_sha256, "implementation_sha256": "historical-only",
    }
    (source_root / "run.json").write_text(json.dumps(stub), encoding="utf-8")
    regions = source_root / "regions"
    review_materials.prepare_reference_witness_regions(config, nomination, regions)
    input_manifest = {
        "resources_config": {"path": str(config.resolve()), "sha256": config_sha256},
        "nomination.json": {"path": str((nomination / "nomination.json").resolve()),
                             "sha256": sha256_file(nomination / "nomination.json")},
        "report.json": {"path": str((nomination / "report.json").resolve()),
                        "sha256": sha256_file(nomination / "report.json")},
        "nomination_run": {"path": str((nomination_root / "run.json").resolve()),
                           "sha256": sha256_file(nomination_root / "run.json")},
    }
    historical_implementation = {"src/pferi/data/review_materials.py": "old-source-digest"}
    run = {
        "schema_version": "pferi.reference_witness_run.1",
        "pipeline_version": "pferi.reference_witness.1", "stage": "regions",
        "status": "COMPLETED", "output_directory": str(source_root.resolve()),
        "config_sha256": config_sha256, "input_manifest": input_manifest,
        "input_manifest_sha256": risk_preparation._canonical_hash(input_manifest),
        "implementation_bindings": historical_implementation,
        "implementation_sha256": risk_preparation._canonical_hash(historical_implementation),
        "artifacts_sha256": {
            path.relative_to(source_root).as_posix(): sha256_file(path)
            for path in sorted(regions.rglob("*")) if path.is_file()
        },
    }
    (source_root / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return config, source_root, regions


def _witness_region_exports(tmp_path, regions, *, statuses=None, durations=None):
    from datetime import datetime, timedelta, timezone

    paths = {}
    durations = durations or {"assessor_a": 20.0, "assessor_b": 30.0}
    statuses = statuses or {}
    start = datetime(2026, 11, 3, 10, 0, 0, tzinfo=timezone(timedelta(hours=-5)))
    for assessor in ("assessor_a", "assessor_b"):
        packet = json.loads((regions / assessor / "packet.json").read_text(encoding="utf-8"))
        session = durations[assessor]
        end = start + timedelta(milliseconds=round(session * 1000))
        records = []
        for index, image in enumerate(packet["images"]):
            status = statuses.get((assessor, index), "PROPOSED")
            if status == "PROPOSED":
                region = [0.1 + index * 0.01, 0.2, 0.8, 0.9]
            else:
                region = None
            incomplete = status == "UNASSESSED"
            records.append({
                "item_id": image["item_id"], "status": status, "region": region,
                "prior_exposure": "" if incomplete else "NO_RECALL",
                "support": "" if incomplete else "Visible torso boundary in the crop.",
                "uncertainty": "" if incomplete else "",
                "delivery_failed": False,
            })
        answer = {
            "schema_version": "pferi.witness_region_answers.1", "packet_id": packet["packet_id"],
            "assessor_id": assessor, "rubric_version": packet["rubric_version"],
            "input_condition": packet["input_condition"], "phase": "IMAGE_REGION_PROPOSAL",
            "started_at_utc": start.isoformat(timespec="milliseconds"),
            "ended_at_utc": end.isoformat(timespec="milliseconds"),
            "setup_seconds": 0.0, "session_wall_seconds": session,
            "total_assessor_seconds": session, "records": records,
        }
        path = tmp_path / f"{assessor}-witness.json"
        path.write_text(json.dumps(answer, ensure_ascii=False, indent=2), encoding="utf-8")
        paths[assessor] = path
    return paths


def test_witness_region_collection_preserves_exports_and_source_pixel_coordinates(tmp_path, monkeypatch):
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import (
        collect_witness_region_answers, load_witness_region_collection,
    )

    _, _, regions = _witness_region_source(tmp_path, monkeypatch)
    paths = _witness_region_exports(
        tmp_path, regions,
        statuses={
            ("assessor_a", 0): "UNASSESSED", ("assessor_b", 1): "UNRESOLVED",
            ("assessor_a", 2): "NO_ADMISSIBLE_REGION",
        },
        durations={"assessor_a": 629.531, "assessor_b": 175.714},
    )
    originals = {assessor: path.read_bytes() for assessor, path in paths.items()}
    output = tmp_path / "reference_witness_collection"
    collection = collect_witness_region_answers(
        regions, [paths["assessor_b"], paths["assessor_a"]], output,
    )
    assert collection == load_witness_region_collection(output)
    assert collection["schema_version"] == "pferi.witness_region_collection.1"
    assert collection["budget_disposition"] == "WITHIN_BUDGET"
    assert collection["assessors"]["assessor_a"]["remaining_budget_seconds"] == 2070.469
    assert collection["assessors"]["assessor_b"]["remaining_budget_seconds"] == 2524.286
    assert collection["anatomical_admissibility"] == "UNREVIEWED"
    assert collection["training_targets_created"] is False
    assert len(collection["records"]) == 8
    assert set(collection["assessors"]) == {"assessor_a", "assessor_b"}
    assert collection["assessors"]["assessor_a"]["export_sha256"] == sha256_file(paths["assessor_a"])
    for assessor, source_path in paths.items():
        assert source_path.read_bytes() == originals[assessor]
        assert (output / collection["assessors"][assessor]["export_path"]).read_bytes() == originals[assessor]
    unassessed = next(row for row in collection["records"] if row["status"] == "UNASSESSED")
    unresolved = next(row for row in collection["records"] if row["status"] == "UNRESOLVED")
    no_region = next(row for row in collection["records"] if row["status"] == "NO_ADMISSIBLE_REGION")
    assert unassessed["issues"] and unassessed["usable_for_review"] is False
    assert unresolved["status"] == "UNRESOLVED" and unresolved["usable_for_review"] is True
    assert no_region["status"] == "NO_ADMISSIBLE_REGION"
    assert all(row["status"] not in {"NO", "UNKNOWN"} for row in collection["records"])
    assert all("target" not in row for row in collection["records"])
    prep = json.loads((regions / "private/preparation.json").read_text(encoding="utf-8"))
    for row in collection["records"]:
        native = prep["image_bindings"][row["item_id"]]["binding"]
        assert row["source_image"]["path"]
        assert row["source_asset"]["width"] > 0 and row["source_asset"]["height"] > 0
        if row["status"] == "PROPOSED":
            left, top, right, bottom = native["bbox_xyxy_exclusive"]
            x0, y0, x1, y1 = row["region"]
            assert row["source_region_xyxy"] == [
                float(left) + float(x0) * (right - left),
                float(top) + float(y0) * (bottom - top),
                float(left) + float(x1) * (right - left),
                float(top) + float(y1) * (bottom - top),
            ]
    with pytest.raises(FileExistsError):
        collect_witness_region_answers(regions, list(paths.values()), output)


@pytest.mark.parametrize("defect", [
    "wrong_packet", "duplicate_item", "missing_item", "nonfinite_time", "naive_timestamp",
    "bad_time_arithmetic", "bad_region_type", "bad_region_length", "nonfinite_region",
    "duplicate_assessor", "duplicate_json_key",
])
def test_witness_region_collection_rejects_invalid_exports_before_output(tmp_path, monkeypatch, defect):
    from pferi.data.review_answers import collect_witness_region_answers

    _, _, regions = _witness_region_source(tmp_path, monkeypatch)
    paths = _witness_region_exports(tmp_path, regions)
    values = {assessor: json.loads(path.read_text(encoding="utf-8")) for assessor, path in paths.items()}
    record = values["assessor_a"]
    if defect == "wrong_packet":
        record["packet_id"] = "0" * 32
    elif defect == "duplicate_item":
        record["records"][1]["item_id"] = record["records"][0]["item_id"]
    elif defect == "missing_item":
        record["records"].pop()
    elif defect == "nonfinite_time":
        record["session_wall_seconds"] = float("nan")
    elif defect == "naive_timestamp":
        record["started_at_utc"] = "2026-11-03T10:00:00.000"
    elif defect == "bad_time_arithmetic":
        record["total_assessor_seconds"] += 1
    elif defect == "bad_region_type":
        record["records"][0]["region"] = {"x0": 0.1}
    elif defect == "bad_region_length":
        record["records"][0]["region"] = [0.1, 0.2, 0.8]
    elif defect == "nonfinite_region":
        record["records"][0]["region"] = [float("nan"), 0.2, 0.8, 0.9]
    elif defect == "duplicate_assessor":
        values["assessor_b"] = dict(record)
    for assessor, value in values.items():
        paths[assessor].write_text(json.dumps(value, allow_nan=True), encoding="utf-8")
    if defect == "duplicate_json_key":
        answer = paths["assessor_a"].read_text(encoding="utf-8")
        paths["assessor_a"].write_text(answer.replace(
            '"packet_id": ', '"packet_id": "duplicate", "packet_id": ', 1,
        ), encoding="utf-8")
    originals = {assessor: path.read_bytes() for assessor, path in paths.items()}
    output = tmp_path / "rejected_collection"
    with pytest.raises(ValueError):
        collect_witness_region_answers(regions, [paths["assessor_b"], paths["assessor_a"]], output)
    assert not output.exists()
    assert {assessor: path.read_bytes() for assessor, path in paths.items()} == originals


@pytest.mark.parametrize("defect", ["changed_listed", "unlisted_inside_regions"])
def test_witness_region_collection_rejects_tampered_source_artifact(tmp_path, monkeypatch, defect):
    from pferi.data.review_answers import collect_witness_region_answers

    _, _, regions = _witness_region_source(tmp_path, monkeypatch)
    paths = _witness_region_exports(tmp_path, regions)
    if defect == "changed_listed":
        page = regions / "assessor_a/index.html"
        page.write_bytes(page.read_bytes() + b"\n")
    else:
        (regions / "private/unlisted.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "tampered_collection"
    with pytest.raises(ValueError, match="artifacts"):
        collect_witness_region_answers(regions, list(paths.values()), output)
    assert not output.exists()


def test_witness_region_collection_retains_forced_cutoff_geometry_and_other_items(tmp_path, monkeypatch):
    from pferi.data.review_answers import collect_witness_region_answers

    _, _, regions = _witness_region_source(tmp_path, monkeypatch)
    paths = _witness_region_exports(tmp_path, regions)
    answer = json.loads(paths["assessor_a"].read_text(encoding="utf-8"))
    answer["records"][0]["region"] = None
    paths["assessor_a"].write_text(json.dumps(answer), encoding="utf-8")
    collection = collect_witness_region_answers(
        regions, list(paths.values()), tmp_path / "cutoff_collection",
    )
    incomplete = next(row for row in collection["records"]
                      if row["assessor_id"] == "assessor_a" and row["item_id"] == answer["records"][0]["item_id"])
    valid = [row for row in collection["records"] if row["item_id"] != incomplete["item_id"]]
    assert incomplete["status"] == "PROPOSED"
    assert incomplete["region"] is None and incomplete["source_region_xyxy"] is None
    assert incomplete["issues"] == ["INCOMPLETE_REGION"]
    assert incomplete["usable_for_review"] is False
    assert len(valid) == 7 and all(row["status"] == "PROPOSED" for row in valid)
    assert all(row["source_region_xyxy"] is not None for row in valid)


def test_witness_region_collection_marks_partial_and_out_of_bounds_proposals_unusable(tmp_path, monkeypatch):
    from pferi.data.review_answers import collect_witness_region_answers

    _, _, regions = _witness_region_source(tmp_path, monkeypatch)
    paths = _witness_region_exports(tmp_path, regions)
    answer = json.loads(paths["assessor_a"].read_text(encoding="utf-8"))
    answer["records"][0]["region"] = [0.1, None, 0.8, 0.9]
    answer["records"][1]["region"] = [0.8, 0.2, 0.2, 0.9]
    paths["assessor_a"].write_text(json.dumps(answer), encoding="utf-8")
    collection = collect_witness_region_answers(
        regions, list(paths.values()), tmp_path / "partial_geometry_collection",
    )
    partial, invalid = collection["records"][:2]
    assert partial["region"] == [0.1, None, 0.8, 0.9]
    assert partial["issues"] == ["INCOMPLETE_REGION"]
    assert invalid["region"] == [0.8, 0.2, 0.2, 0.9]
    assert invalid["issues"] == ["INVALID_PROPOSAL_GEOMETRY"]
    assert all(row["source_region_xyxy"] is None and row["usable_for_review"] is False
               for row in (partial, invalid))
    assert all(row["source_region_xyxy"] is not None and row["usable_for_review"] is True
               for row in collection["records"][2:])


def test_witness_region_collection_preserves_overbudget_attempts_but_blocks_further_review(tmp_path, monkeypatch):
    from pferi.data.review_answers import collect_witness_region_answers

    _, _, regions = _witness_region_source(tmp_path, monkeypatch)
    paths = _witness_region_exports(
        tmp_path, regions, durations={"assessor_a": 2701.0, "assessor_b": 175.714},
    )
    collection = collect_witness_region_answers(
        regions, list(paths.values()), tmp_path / "overbudget_collection",
    )
    assert collection["budget_disposition"] == "BUDGET_EXHAUSTED"
    assert collection["eligible_for_further_review"] is False
    assert collection["assessors"]["assessor_a"]["remaining_budget_seconds"] == 0
    assert collection["assessors"]["assessor_a"]["eligible_for_further_review"] is False
    assert len(collection["records"]) == 8


def _witness_review_preparation(tmp_path, monkeypatch, *, pair_count=4):
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import collect_witness_region_answers
    from pferi.data.review_materials import prepare_witness_review
    from pferi.risk_preparation import _canonical_hash

    config, _, regions = _witness_region_source(tmp_path, monkeypatch, pair_count=pair_count)
    region_exports = _witness_region_exports(
        tmp_path, regions, durations={"assessor_a": 629.531, "assessor_b": 175.714},
    )
    source_collection_folder = tmp_path / "sealed_regions"
    source_collection = collect_witness_region_answers(
        regions, [region_exports["assessor_b"], region_exports["assessor_a"]], source_collection_folder,
    )

    root = tmp_path / "reference_witness_review"
    root.mkdir()
    (root / "supervisor").mkdir()
    (root / "supervisor/stdout.log").write_text("outside the published stage\n", encoding="utf-8")
    (root / "supervisor/stderr.log").write_text("", encoding="utf-8")
    (root / ".DS_Store").write_bytes(b"outside the published stage")
    input_manifest = {
        "resources_config": {"path": str(config.resolve()), "sha256": sha256_file(config)},
        "collection.json": {"path": str((source_collection_folder / "collection.json").resolve()),
                            "sha256": sha256_file(source_collection_folder / "collection.json")},
    }
    for assessor in ("assessor_a", "assessor_b"):
        export_path = source_collection_folder / source_collection["assessors"][assessor]["export_path"]
        input_manifest[f"exports/{assessor}.json"] = {
            "path": str(export_path.resolve()), "sha256": sha256_file(export_path),
        }
    historical = {"src/pferi/data/review_answers.py": "a" * 64}
    run = {
        "schema_version": "pferi.reference_witness_run.1",
        "pipeline_version": "pferi.reference_witness.1", "stage": "review", "status": "COMPLETED",
        "output_directory": str(root.resolve()), "generated_at_utc": "2026-11-03T10:00:00+00:00",
        "git_commit": "synthetic", "config_sha256": input_manifest["resources_config"]["sha256"],
        "input_manifest": input_manifest, "input_manifest_sha256": _canonical_hash(input_manifest),
        "implementation_bindings": historical, "implementation_sha256": _canonical_hash(historical),
        "artifacts_sha256": {},
    }
    (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
    prepare_witness_review(config, source_collection_folder, root / "review")
    run["artifacts_sha256"] = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted((root / "review").rglob("*")) if path.is_file()
    }
    (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return config, root / "review", source_collection


def _witness_review_exports(tmp_path, review, *, untimed=(), overbudget=()):
    from datetime import datetime, timedelta, timezone

    paths = {}
    start = datetime(2026, 11, 3, 10, 0, 0, tzinfo=timezone(timedelta(hours=-5)))
    for assessor in ("assessor_a", "assessor_b"):
        packet = json.loads((review / assessor / "packet.json").read_text(encoding="utf-8"))
        previous = packet["previous_seconds"]
        session = {"assessor_a": 1191.763, "assessor_b": 563.297}[assessor]
        setup = {"assessor_a": 600.0, "assessor_b": 300.0}[assessor]
        if assessor in overbudget:
            session = 2324.286
        timed = assessor not in untimed
        end = start + timedelta(milliseconds=round(session * 1000))
        pair_phase = start + timedelta(milliseconds=round(session * 500)) if timed else None
        images = []
        for index, image in enumerate(reversed(packet["images"])):
            lock_at = start + timedelta(milliseconds=round(session * (0.05 + index * 0.03) * 1000)) if timed else None
            images.append({
                "item_id": image["item_id"], "region": image["region"],
                "prior_exposure": "NO_RECALL", "admissibility": "ADMISSIBLE",
                "visibility": "YES", "detail": "YES",
                "anatomical_support": "Visible lateral torso anchors.",
                "boundary_limits": "The image boundary is clear.",
                "uncertainty": "No unresolved mapping uncertainty was observed.",
                "delivery_failed": False, "delivery_state": "DELIVERED",
                "locked_at_utc": lock_at.isoformat(timespec="milliseconds") if lock_at else None,
            })
        pairs = []
        for case in reversed(packet["cases"]):
            packet_index = packet["cases"].index(case)
            if assessor == "assessor_a" and packet_index == 0:
                side, extent = "NO", "NO"
            elif assessor == "assessor_a" and packet_index == 1:
                side, extent = "YES", "NO"
            elif assessor == "assessor_b" and packet_index == 0:
                side, extent = "NOT_ASSESSED", "NOT_APPLICABLE"
            else:
                side, extent = "YES", "YES"
            lock_at = start + timedelta(milliseconds=round(session * (0.55 + packet_index * 0.05) * 1000)) if timed else None
            pairs.append({
                "case_id": case["case_id"], "same_side": side,
                "side_basis": "Visible anatomy supports this recorded side response.",
                "common_extent": extent,
                "anatomical_witness": "The exact region boundaries support this recorded extent response.",
                "mapping_uncertainty": "Plausible mapping alternatives were considered.",
                "extent_kind": ("STRUCTURAL_OPPOSITE_SIDE" if side == "NO"
                                else "CONDITIONAL" if side == "YES" else "NOT_APPLICABLE"),
                "delivery_failed": False,
                "locked_at_utc": lock_at.isoformat(timespec="milliseconds") if lock_at else None,
            })
        answer = {
            "schema_version": "pferi.witness_review_answers.1", "packet_id": packet["packet_id"],
            "assessor_id": assessor, "collection_sha256": packet["collection_sha256"],
            "started_at_utc": start.isoformat(timespec="milliseconds") if timed else None,
            "ended_at_utc": end.isoformat(timespec="milliseconds") if timed else None,
            "previous_assessor_seconds": previous,
            "additional_setup_seconds": setup if timed else None,
            "session_wall_seconds": session if timed else None,
            "total_assessor_seconds": previous + setup + session if timed else None,
            "pair_phase_started_at_utc": pair_phase.isoformat(timespec="milliseconds") if pair_phase else None,
            "images": images, "pairs": pairs,
            "delivery_events": [{
                "item_id": packet["images"][0]["item_id"], "case_id": None,
                "observed_at_utc": (start - timedelta(seconds=1)).isoformat(timespec="milliseconds"),
            }],
        }
        path = tmp_path / f"{assessor}-review-export.json"
        path.write_text(json.dumps(answer, ensure_ascii=False, indent=2), encoding="utf-8")
        paths[assessor] = path
    return paths


def test_witness_review_collection_binds_packets_and_generates_mapped_joint_summary(tmp_path, monkeypatch):
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import collect_witness_review_answers

    _, review, source_collection = _witness_review_preparation(tmp_path, monkeypatch)
    paths = _witness_review_exports(tmp_path, review)
    packet = json.loads((review / "assessor_a/packet.json").read_text(encoding="utf-8"))
    preparation = json.loads((review / "private/preparation.json").read_text(encoding="utf-8"))
    assessor_a = json.loads(paths["assessor_a"].read_text(encoding="utf-8"))
    contradictory = next(row for row in assessor_a["pairs"]
                         if row["case_id"] == packet["cases"][0]["case_id"])
    contradictory["side_basis"] = "The anatomy clearly shows the same side."
    contradictory["anatomical_witness"] = "A broad shared patch is clearly visible."
    paths["assessor_a"].write_text(json.dumps(assessor_a, ensure_ascii=False, indent=2), encoding="utf-8")
    original_bytes = {assessor: path.read_bytes() for assessor, path in paths.items()}
    output = tmp_path / "reference_witness_review_collection"
    collection = collect_witness_review_answers(
        review, [paths["assessor_b"], paths["assessor_a"]], output,
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    prep = json.loads((review / "private/preparation.json").read_text(encoding="utf-8"))
    assert collection["schema_version"] == "pferi.witness_review_collection.1"
    assert collection["automatic_adjudication"] is False
    assert collection["qualified_targets_created"] is False
    assert collection["qualification_status"] == "PENDING_HUMAN_JOINT_CHECK"
    assert report["counts"] == {
        "unique_fixed_images": 8, "nominated_pairs": 4, "assessors": 2, "delivery_events": 2,
    }
    assert report["joint_time"] == {"status": "PENDING", "actual_seconds": None, "ceiling_seconds": 900}
    assert report["cumulative_person_time_seconds"]["total_assessor_seconds"] == 3460.305
    assert report["assessors"]["assessor_a"]["total_assessor_seconds"] == 2421.294
    assert report["assessors"]["assessor_b"]["total_assessor_seconds"] == 1039.011
    assert report["assessors"]["assessor_a"]["completed_image_count"] == 8
    assert report["assessors"]["assessor_b"]["completed_pair_count"] == 4
    assert report["assessors"]["assessor_a"]["structural_opposite_side_no_count"] == 1
    assert report["assessors"]["assessor_a"]["conditional_no_count"] == 1
    assert report["assessors"]["assessor_b"]["pair_raw_state_counts"]["same_side"]["NOT_ASSESSED"] == 1
    assert report["assessors"]["assessor_b"]["pair_raw_state_counts"]["common_extent"]["NOT_APPLICABLE"] == 1
    assert set(collection["mapped_images"]["assessor_a"]) == {row["item_id"] for row in source_collection["records"]}
    pair_id = preparation["packets"]["assessor_a"]["case_map"][contradictory["case_id"]]["pair_id"]
    assert collection["mapped_pairs"]["assessor_a"][pair_id]["same_side"] == "NO"
    assert collection["mapped_pairs"]["assessor_a"][pair_id]["side_basis"] == contradictory["side_basis"]
    assert collection["mapped_pairs"]["assessor_a"][pair_id]["anatomical_witness"] == contradictory["anatomical_witness"]
    for assessor in ("assessor_a", "assessor_b"):
        packet = json.loads((review / assessor / "packet.json").read_text(encoding="utf-8"))
        binding = prep["packets"][assessor]
        mapped_pairs = collection["mapped_pairs"][assessor]
        assert len(mapped_pairs) == 4
        for display_index, case in enumerate(packet["cases"], 1):
            pair_id = binding["case_map"][case["case_id"]]["pair_id"]
            row = mapped_pairs[pair_id]
            assert row["display_index"] == display_index
            assert row["display_a"] == binding["image_map"][case["image_a"]]["canonical_role"]
            assert row["display_b"] == binding["image_map"][case["image_b"]]["canonical_role"]
        for image in packet["images"]:
            item_id = binding["image_map"][image["item_id"]]["collection_item_id"]
            assert collection["mapped_images"][assessor][item_id]["region"] == image["region"]
        copied = output / f"exports/{assessor}.json"
        assert copied.read_bytes() == original_bytes[assessor]
        assert paths[assessor].read_bytes() == original_bytes[assessor]
        assert collection["assessors"][assessor]["export_sha256"] == sha256_file(copied)
    joint = (output / "joint.html").read_text(encoding="utf-8")
    assert "Final joint check" in joint and "data:image/png;base64," in joint
    assert (review.parent / ".DS_Store").exists()
    assert (review.parent / "supervisor/stdout.log").exists()


def test_witness_review_collection_uses_sealed_shortfall_counts(tmp_path, monkeypatch):
    from pferi.data.review_answers import collect_witness_review_answers

    _, review, _ = _witness_review_preparation(tmp_path, monkeypatch, pair_count=2)
    answers = _witness_review_exports(tmp_path, review)
    output = tmp_path / "collected_shortfall"
    collection = collect_witness_review_answers(review, list(answers.values()), output)
    report = json.loads((output / "report.json").read_text())
    assert report["counts"]["unique_fixed_images"] == 4
    assert report["counts"]["nominated_pairs"] == 2
    assert all(len(rows) == 2 for rows in collection["mapped_pairs"].values())


def test_witness_review_collection_retains_untimed_drafts_and_overbudget_exports(tmp_path, monkeypatch):
    from pferi.data.review_answers import collect_witness_review_answers

    _, review, _ = _witness_review_preparation(tmp_path, monkeypatch)
    paths = _witness_review_exports(tmp_path, review, untimed={"assessor_a"}, overbudget={"assessor_b"})
    untimed_answer = json.loads(paths["assessor_a"].read_text(encoding="utf-8"))
    untimed_answer["images"][0]["locked_at_utc"] = "2026-11-03T10:05:00.000-05:00"
    untouched = untimed_answer["images"][1]
    for field in ("prior_exposure", "admissibility", "visibility", "detail",
                  "anatomical_support", "boundary_limits", "uncertainty"):
        untouched[field] = ""
    untouched["delivery_state"] = "PENDING"
    untouched["locked_at_utc"] = ""
    paths["assessor_a"].write_text(json.dumps(untimed_answer), encoding="utf-8")
    collection = collect_witness_review_answers(
        review, [paths["assessor_a"], paths["assessor_b"]], tmp_path / "draft_collection",
    )
    report = json.loads((tmp_path / "draft_collection/report.json").read_text(encoding="utf-8"))
    assert collection["assessors"]["assessor_a"]["timing_status"] == "PARTIAL_OR_UNTIMED"
    assert collection["assessors"]["assessor_a"]["total_assessor_seconds"] is None
    assert collection["mapped_images"]["assessor_a"]
    assert sum(row["raw_state"] == "LOCKED" for row in collection["mapped_images"]["assessor_a"].values()) == 1
    assert sum(row["raw_state"] == "UNLOCKED_DRAFT" for row in collection["mapped_images"]["assessor_a"].values()) == 6
    assert sum(row["raw_state"] == "UNTOUCHED" for row in collection["mapped_images"]["assessor_a"].values()) == 1
    assert all(not row["mechanical_issues"] for row in collection["mapped_images"]["assessor_a"].values())
    assert collection["assessors"]["assessor_b"]["budget_status"] == "OVER_BUDGET"
    assert collection["assessors"]["assessor_b"]["fresh_budget_seconds"] is None
    assert report["cumulative_person_time_seconds"]["total_assessor_seconds"] is None
    assert report["cumulative_person_time_seconds"]["recorded_assessor_count"] == 1
    assert report["joint_time"]["actual_seconds"] is None


def test_witness_review_collection_flags_locked_rule_mismatch_without_rewriting_it(tmp_path, monkeypatch):
    from pferi.data.review_answers import collect_witness_review_answers

    _, review, _ = _witness_review_preparation(tmp_path, monkeypatch)
    paths = _witness_review_exports(tmp_path, review)
    packet = json.loads((review / "assessor_a/packet.json").read_text(encoding="utf-8"))
    preparation = json.loads((review / "private/preparation.json").read_text(encoding="utf-8"))
    answers = json.loads(paths["assessor_a"].read_text(encoding="utf-8"))
    item = next(row for row in answers["images"] if row["item_id"] == packet["images"][0]["item_id"])
    item["detail"] = "NOT_APPLICABLE"
    paths["assessor_a"].write_text(json.dumps(answers), encoding="utf-8")
    original = paths["assessor_a"].read_bytes()
    output = tmp_path / "mechanical_issue_collection"
    collection = collect_witness_review_answers(review, [paths["assessor_a"], paths["assessor_b"]], output)
    collection_item_id = preparation["packets"]["assessor_a"]["image_map"][item["item_id"]]["collection_item_id"]
    mapped = collection["mapped_images"]["assessor_a"][collection_item_id]
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert mapped["detail"] == "NOT_APPLICABLE"
    assert mapped["mechanical_issues"] == ["IMAGE_LOCK_RULES_NOT_MET"]
    assert collection["assessors"]["assessor_a"]["completed_image_count"] == 7
    assert paths["assessor_a"].read_bytes() == original
    assert (output / "exports/assessor_a.json").read_bytes() == original
    assert report["qualification_status"] == "PENDING_HUMAN_JOINT_CHECK"


@pytest.mark.parametrize("defect", ["wrong_packet", "changed_roi", "duplicate_image", "duplicate_case"])
def test_witness_review_collection_rejects_packet_or_id_contract_changes(tmp_path, monkeypatch, defect):
    from pferi.data.review_answers import collect_witness_review_answers

    _, review, _ = _witness_review_preparation(tmp_path, monkeypatch)
    paths = _witness_review_exports(tmp_path, review)
    answer = json.loads(paths["assessor_a"].read_text(encoding="utf-8"))
    if defect == "wrong_packet":
        answer["packet_id"] = "0" * 32
    elif defect == "changed_roi":
        answer["images"][0]["region"] = [0.1, 0.1, 0.9, 0.9]
    elif defect == "duplicate_image":
        answer["images"][1]["item_id"] = answer["images"][0]["item_id"]
    else:
        answer["pairs"][1]["case_id"] = answer["pairs"][0]["case_id"]
    paths["assessor_a"].write_text(json.dumps(answer), encoding="utf-8")
    originals = {assessor: path.read_bytes() for assessor, path in paths.items()}
    output = tmp_path / "rejected_review_collection"
    with pytest.raises(ValueError):
        collect_witness_review_answers(review, list(paths.values()), output)
    assert not output.exists()
    assert {assessor: path.read_bytes() for assessor, path in paths.items()} == originals


@pytest.mark.parametrize("defect", ["packet", "packet_asset", "source_manifest", "run_manifest_fingerprint"])
def test_witness_review_collection_rejects_changed_source_artifacts_and_inputs(tmp_path, monkeypatch, defect):
    from pferi.data.review_answers import collect_witness_review_answers

    _, review, _ = _witness_review_preparation(tmp_path, monkeypatch)
    paths = _witness_review_exports(tmp_path, review)
    if defect == "packet":
        packet_path = review / "assessor_a/packet.json"
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        packet["packet_id"] = "0" * 32
        packet_path.write_text(json.dumps(packet), encoding="utf-8")
    elif defect == "packet_asset":
        asset = next((review / "assessor_a/images").glob("*.png"))
        asset.write_bytes(asset.read_bytes() + b"tamper")
    elif defect == "source_manifest":
        preparation = json.loads((review / "private/preparation.json").read_text(encoding="utf-8"))
        raw_export = Path(preparation["collection"]["path"]).parent / "exports/assessor_a.json"
        raw_export.write_bytes(raw_export.read_bytes() + b"\n")
    else:
        run_path = review.parent / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run["input_manifest_sha256"] = "0" * 64
        run_path.write_text(json.dumps(run), encoding="utf-8")
    output = tmp_path / f"rejected_{defect}"
    with pytest.raises(ValueError):
        collect_witness_review_answers(review, list(paths.values()), output)
    assert not output.exists()


def test_measurability_packet_inspection_and_collection_verify_protocol_snapshot(tmp_path):
    config, closed, *_ = _fixture(tmp_path / "source", measurability=True)
    root = tmp_path / "measurability"
    preparation = prepare_qualification(config, root, closed_input_path=closed, protocol="measurability")
    receipt_path = root / "private/preparation.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["implementation_files"][0]["sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    inspection = inspect_review_preparation(root)
    assert inspection["status"] == "ARTIFACT_BINDINGS_VERIFIED"
    assert inspection["delivered_cases"] == {"assessor_a": 12, "assessor_b": 12}

    paths = []
    for assessor, binding in preparation["packets"].items():
        answer_path = tmp_path / f"{assessor}-measurability.json"
        answer_path.write_text(json.dumps({
            "schema_version": "pferi.review_answers.1", "packet_id": binding["packet_id"],
            "assessor_id": assessor, "session_wall_seconds": 0, "judgments": [],
        }), encoding="utf-8")
        paths.append(answer_path)
    collected = collect_review_answers(root, paths, root / "private/collected")
    assert collected["automatic_resolution"] is False
    collected_bundle = load_learning_bundle(
        root / "private/collected/learning.json", load_review_inventory(config),
    )
    assert len(collected_bundle["cases"]) == 12

    snapshot = root / "private/protocol.txt"
    exposure = load_config(config)["paths"]["exposure"]
    exposure_before = Path(exposure).read_bytes()
    snapshot.write_bytes(snapshot.read_bytes() + b" ")
    with pytest.raises(ValueError, match="preparation input changed: protocol"):
        inspect_review_preparation(root)
    with pytest.raises(ValueError, match="protocol snapshot changed"):
        register_qualification_exposure(root)
    assert Path(exposure).read_bytes() == exposure_before


@pytest.mark.parametrize("defect", ["wrong_packet", "duplicate_case", "invalid_component", "duplicate_assessor"])
def test_collector_rejects_mismatched_or_invalid_answers_before_writing(tmp_path, defect):
    _, root, paths, _ = _review(tmp_path)
    answers = json.loads(paths[0].read_text())
    if defect == "wrong_packet":
        answers["packet_id"] = "wrong"
    elif defect == "duplicate_case":
        answers["judgments"].append(copy.deepcopy(answers["judgments"][0]))
    elif defect == "invalid_component":
        answers["judgments"][0]["components"].update(same_side="NO", common_extent="YES")
    else:
        paths = [paths[0], paths[0]]
    paths[0].write_text(json.dumps(answers), encoding="utf-8")
    output = root / "private/collected"
    with pytest.raises(ValueError):
        collect_review_answers(root, paths, output)
    assert not output.exists()


def test_inspection_rejects_changed_delivery_artifacts(tmp_path):
    _, root, _, _ = _review(tmp_path)
    page = root / "assessor_a/index.html"
    page.write_text("changed page", encoding="utf-8")
    with pytest.raises(ValueError, match="page binding changed"):
        inspect_review_preparation(root)


def test_inspection_rejects_native_source_changes(tmp_path):
    config, root, _, _ = _review(tmp_path)
    image_root = load_config(config)["paths"]["image_root"]
    bundle = json.loads((root / "private/learning.json").read_text())
    source = Path(image_root) / bundle["cases"][0]["images"]["a"]["source_path"]
    with Image.open(source) as opened:
        pixels = opened.convert("RGB")
    pixels.putpixel((0, 0), (255, 0, 0))
    pixels.save(source)
    with pytest.raises(ValueError, match="native source/crop binding changed"):
        inspect_review_preparation(root)


def _collect(tmp_path):
    _, root, answer_paths, _ = _review(tmp_path)
    output = root / "private/collected"
    collect_review_answers(root, answer_paths, output)
    return root, output, answer_paths


def _write_canonical_answer(path, order, components):
    answers = json.loads(path.read_text(encoding="utf-8"))
    answers["judgments"][0]["components"] = {
        "a": components[order["a"]], "b": components[order["b"]],
        "same_side": components["same_side"],
        "common_extent": components["common_extent"],
    }
    path.write_text(json.dumps(answers), encoding="utf-8")


def test_summary_verifies_mapping_and_reports_only_complete_pair_agreement(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pferi.data.review_materials.random.SystemRandom.shuffle",
        lambda self, items: items.reverse(),
    )
    _, root, paths, _ = _review(tmp_path)
    preparation = json.loads((root / "private/preparation.json").read_text(encoding="utf-8"))
    bundle = json.loads((root / "private/learning.json").read_text(encoding="utf-8"))
    case_id = bundle["cases"][0]["case_id"]
    components_a = {
        "a": {"visibility": "YES", "detail": "YES", "region": [0.1, 0.2, 0.6, 0.8]},
        "b": {"visibility": "YES", "detail": "YES", "region": [0.2, 0.1, 0.9, 0.7]},
        "same_side": "YES", "common_extent": "YES",
    }
    components_b = {
        "a": {"visibility": "YES", "detail": "UNKNOWN", "region": [0.1, 0.2, 0.6, 0.8]},
        "b": {"visibility": "NO", "detail": "UNKNOWN", "region": None},
        "same_side": "YES", "common_extent": "NO",
    }
    for assessor, components in (("assessor_a", components_a), ("assessor_b", components_b)):
        order = preparation["packets"][assessor]["image_order"][case_id]
        _write_canonical_answer(paths[0] if assessor == "assessor_a" else paths[1], order, components)

    output = root / "private/collected"
    collect_review_answers(root, paths, output)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    summary = summarize_review_answers(output)
    packet = json.loads((root / "assessor_a/packet.json").read_text(encoding="utf-8"))

    assert summary["raw_mapping_verified"] is True
    assert summary["automatic_adjudication"] is False
    assert summary["interpretation"]["formal_evaluation"] is False
    assert summary["assessors"]["assessor_a"]["case_counts"] == {
        "COMPLETE": 1, "INCOMPLETE": 1, "MISSING": 4,
    }
    assert summary["assessors"]["assessor_b"]["case_counts"] == {
        "COMPLETE": 1, "INCOMPLETE": 0, "MISSING": 5,
    }
    assert summary["assessors"]["assessor_a"]["prior_exposure_counts"] == {
        "YES": 0, "NO": 1, "UNKNOWN": 1,
    }
    assert summary["assessors"]["assessor_a"]["per_case_elapsed_seconds"] == {
        "judgment_count": 2, "sum": 100, "median": 50.0,
    }
    assert summary["assessors"]["assessor_a"]["session_wall_seconds"] == 123.0

    case = next(case for case in summary["cases"] if case["case_id"] == case_id)
    assert case["assessors"]["assessor_a"]["components"] == components_a
    assert case["assessors"]["assessor_b"]["components"] == components_b
    assert case["assessors"]["assessor_a"]["displayed_case_number"] == next(
        index for index, packet_case in enumerate(packet["cases"], 1)
        if packet_case["case_id"] == case_id
    )
    assert case["assessors"]["assessor_a"]["reason"] == "synthetic anatomy note"
    assert case["component_differences"] == ["detail_a", "visibility_b", "detail_b", "common_extent"]

    agreement = summary["agreement"]
    assert agreement["eligible_complete_pair_cases"] == 1
    assert agreement["all_six_components_agree_cases"] == 0
    assert agreement["image_components"]["visibility"] == {
        "exact_matches": 1, "denominator": 2, "agreement_fraction": 0.5,
    }
    assert agreement["image_components"]["detail"]["exact_matches"] == 0
    assert agreement["detail_when_both_regions_located"] == {
        "exact_matches": 0, "denominator": 1, "agreement_fraction": 0.0,
    }
    assert agreement["components"]["visibility_a"]["exact_matches"] == 1
    assert agreement["components"]["detail_a"]["exact_matches"] == 0
    assert agreement["pooled_components"] == {
        "exact_matches": 2, "denominator": 6, "agreement_fraction": 2 / 6,
    }
    assert agreement["derived_judgment_state_agreement"]["denominator"] == 1
    assert agreement["derived_judgment_state_agreement"]["exact_matches"] == 0
    assert "not adjudicated truth" in agreement["derived_judgment_state_agreement"]["interpretation"]

    aggregate = summary["aggregate_distributions"]
    assert aggregate["complete_raw_judgments"] == 2
    assert aggregate["images"]["detail"] == {"YES": 2, "NO": 0, "UNKNOWN": 2}
    assert aggregate["images"]["unknown_detail_by_context"] == {
        "structural_unlocated": 1, "located_visibility_yes": 1,
    }
    assert summary["source_provider_strata"]
    assert summary["learning"]["evidence_reference_states"]["UNADJUDICATED"] == 1
    assert "one case per stratum does not establish precision" in summary["interpretation"]["strata"]
    assert all(path.read_bytes() == content for path, content in before.items())


def test_summary_zero_support_has_null_agreement_and_cli_prints_json(tmp_path):
    _, root, paths, _ = _review(tmp_path)
    output = root / "private/collected"
    collect_review_answers(root, paths[:1], output)
    summary = summarize_review_answers(output)
    assert summary["agreement"]["eligible_complete_pair_cases"] == 0
    assert summary["agreement"]["components"]["visibility_a"]["denominator"] == 0
    assert summary["agreement"]["components"]["visibility_a"]["agreement_fraction"] is None
    assert summary["agreement"]["pooled_components"]["agreement_fraction"] is None
    assert summary["agreement"]["detail_when_both_regions_located"]["agreement_fraction"] is None
    assert summary["agreement"]["derived_judgment_state_agreement"]["agreement_fraction"] is None

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_review.py"
    cli = subprocess.run(
        [sys.executable, str(script), "summarize", str(output)],
        check=True, capture_output=True, text=True,
    )
    cli_result = json.loads(cli.stdout)
    assert cli_result["schema_version"] == "pferi.review_summary.1"


def _component_answers(packet, *, session_seconds, assessor, unknown_case=None,
                       omitted_case=None, reused_case=None, reused_field=None, primary_answers=None):
    from pferi.data.review_answers import COMPONENT_FIELDS

    judgments = []
    for case in packet["cases"]:
        case_id = case["case_id"]
        if case_id == omitted_case:
            continue
        if case_id == reused_case:
            components = {field: None for field in COMPONENT_FIELDS}
            components[reused_field] = {
                **primary_answers[case_id]["components"][reused_field], "reuse_confirmed": True,
            }
        elif packet["phase"] == "PRIMARY":
            components = {
                field: {
                    "state": "UNKNOWN" if case_id == unknown_case and field == "detail_a" else "YES",
                    "basis": f"synthetic basis for {field}", "reuse_confirmed": False,
                }
                for field in COMPONENT_FIELDS
            }
        else:
            components = {field: None for field in COMPONENT_FIELDS}
        judgments.append({
            "case_id": case_id, "prior_exposure": "NO", "recognition": "UNKNOWN",
            "regions": case["regions"] if packet["phase"] == "AUDIT" else {
                "a": [0.1, 0.1, 0.8, 0.8], "b": [0.1, 0.1, 0.8, 0.8],
            },
            "region_support": {"a": None, "b": None}, "components": components,
            "technical_failure": None,
        })
    return {
        "schema_version": "pferi.component_review_answers.1", "packet_id": packet["packet_id"],
        "assessor_id": assessor, "phase": packet["phase"],
        "session_wall_seconds": session_seconds, "judgments": judgments,
    }


def _write_component_resolution(review_root, phase, answer_records, path):
    from pferi.data.review_answers import COMPONENT_FIELDS

    phase_data = json.loads((review_root / "private" / f"{phase}_preparation.json").read_text(encoding="utf-8"))
    template = json.loads((review_root / "private" / phase / "resolution_template.json").read_text(encoding="utf-8"))
    records_by_assessor = {
        assessor: {judgment["case_id"]: judgment for judgment in record["judgments"]}
        for assessor, record in answer_records.items()
    }
    packet_cases = {
        case["case_id"]: case
        for case in json.loads((review_root / phase / "assessor_a" / "packet.json").read_text(encoding="utf-8"))["cases"]
    }
    resolutions = []
    for case in phase_data["cases"]:
        case_id = case["case_id"]
        observations = [records_by_assessor[assessor].get(case_id) for assessor in ("assessor_a", "assessor_b")]
        components = {field: None for field in COMPONENT_FIELDS}
        if all(observations):
            for field in COMPONENT_FIELDS:
                observed = observations[0]["components"][field]
                other = observations[1]["components"][field]
                if observed is not None and other is not None:
                    components[field] = {
                        "state": observed["state"], "basis": f"jointly reviewed {field}",
                        "confirmed_by": ["assessor_a", "assessor_b"],
                    }
        regions = (
            packet_cases[case_id]["regions"] if phase == "audit"
            else {"a": [0.1, 0.1, 0.8, 0.8], "b": [0.1, 0.1, 0.8, 0.8]}
        )
        resolutions.append({
            "case_id": case_id, "regions": regions,
            "region_support": {"a": None, "b": None}, "components": components,
        })
    record = {
        "schema_version": "pferi.component_resolution.1", "phase": phase.upper(),
        "collection_sha256": template["collection_sha256"], "joint_wall_seconds": 30,
        "resolutions": resolutions,
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


@pytest.mark.parametrize(("states", "message"), [
    ({"visibility_a": "UNKNOWN", "detail_a": "YES"}, "non-UNKNOWN detail"),
    ({"visibility_a": "UNKNOWN", "detail_a": "NO"}, "non-UNKNOWN detail"),
    ({"visibility_a": "NO", "detail_a": "YES"}, "non-UNKNOWN detail"),
    ({"visibility_a": "NO", "detail_a": "NO"}, "non-UNKNOWN detail"),
    ({"same_side": "UNKNOWN", "common_extent": "YES"}, "non-UNKNOWN extent"),
    ({"same_side": "UNKNOWN", "common_extent": "NO"}, "non-UNKNOWN extent"),
    ({"same_side": "YES", "visibility_a": "NO", "common_extent": "YES"}, "non-UNKNOWN extent"),
    ({"same_side": "YES", "visibility_a": "UNKNOWN", "common_extent": "YES"}, "non-UNKNOWN extent"),
    ({"same_side": "YES", "visibility_b": "NO", "common_extent": "NO"}, "non-UNKNOWN extent"),
    ({"same_side": "YES", "visibility_b": "UNKNOWN", "common_extent": "NO"}, "non-UNKNOWN extent"),
])
def test_component_contradictions_reject_completed_out_of_population_states(states, message):
    from pferi.data.review_answers import COMPONENT_FIELDS, _component_contradictions

    components = {field: None for field in COMPONENT_FIELDS}
    components.update({
        field: {"state": state, "basis": "synthetic observation", "reuse_confirmed": False}
        for field, state in states.items()
    })
    with pytest.raises(ValueError, match=message):
        _component_contradictions(components, "synthetic judgment")


def test_component_contradictions_keep_unknown_and_incomplete_drafts_distinct():
    from pferi.data.review_answers import COMPONENT_FIELDS, _component_complete, _component_contradictions

    components = {field: None for field in COMPONENT_FIELDS}
    components.update({
        "visibility_a": {"state": "UNKNOWN", "basis": " ", "reuse_confirmed": False},
        "detail_a": {"state": "YES", "basis": "synthetic detail", "reuse_confirmed": False},
        "common_extent": {"state": "YES", "basis": "synthetic extent", "reuse_confirmed": False},
    })
    assert not _component_complete(components["visibility_a"])
    assert not _component_complete(components["same_side"])
    _component_contradictions(components, "unfinished draft")

    components.update({
        "visibility_a": {"state": "UNKNOWN", "basis": "explicitly unresolved", "reuse_confirmed": False},
        "detail_a": {"state": "UNKNOWN", "basis": "explicitly unresolved", "reuse_confirmed": False},
        "same_side": {"state": "UNKNOWN", "basis": "explicitly unresolved", "reuse_confirmed": False},
        "common_extent": {"state": "UNKNOWN", "basis": "explicitly unresolved", "reuse_confirmed": False},
    })
    _component_contradictions(components, "explicit unknown")


def test_audit_summary_keeps_unlocated_and_unsupported_regions_ineligible():
    from pferi.data.review_answers import COMPONENT_FIELDS, _component_phase_summary

    unlocated, unsupported = "case-unlocated", "case-unsupported"
    box = [0.1, 0.1, 0.8, 0.8]
    support_states = {
        unlocated: {"a": "YES", "b": "YES"},
        unsupported: {"a": "UNKNOWN", "b": "YES"},
    }

    def raw_components(case_id):
        return {
            field: {
                "state": "UNKNOWN" if case_id == unlocated and field == "detail_a" else "YES",
                "basis": "synthetic assessor observation", "reuse_confirmed": False,
            }
            for field in COMPONENT_FIELDS
        }

    def joint_components(case_id):
        return {
            field: {
                "state": "UNKNOWN" if case_id == unlocated and field == "detail_a" else "YES",
                "basis": "synthetic joint resolution", "confirmed_by": ["assessor_a", "assessor_b"],
            }
            for field in COMPONENT_FIELDS
        }

    cases = [
        {"case_id": case_id, "stratum": "STREAM", "source_case_id": f"source-{case_id}",
         "source": "snpa", "provider_reference_class": "SAME", "input_technical_failure": None}
        for case_id in (unlocated, unsupported)
    ]
    answers, resolutions = {}, {}
    for case_id in (unlocated, unsupported):
        regions = {"a": None if case_id == unlocated else box, "b": box}
        support = {
            side: {"state": state, "basis": "synthetic support review", "reuse_confirmed": False}
            for side, state in support_states[case_id].items()
        }
        answers[case_id] = {
            "prior_exposure": "NO", "recognition": None, "technical_failure": None,
            "regions": regions, "region_support": support, "components": raw_components(case_id),
        }
        resolutions[case_id] = {
            "case_id": case_id, "regions": regions,
            "region_support": {
                side: {"state": state, "basis": "synthetic joint support", "confirmed_by": ["assessor_a", "assessor_b"]}
                for side, state in support_states[case_id].items()
            },
            "components": joint_components(case_id),
        }
    phase_data = {
        "preparation": {"cases": cases},
        "packets": {assessor: {"time_limit_seconds": 1200} for assessor in ("assessor_a", "assessor_b")},
    }
    collection_data = {
        "collection": {
            "assessors": {assessor: {"session_wall_seconds": 10} for assessor in ("assessor_a", "assessor_b")},
            "budget_disposition": "WITHIN_LIMIT", "reuse_provenance": [],
        },
        "answers": {assessor: answers.copy() for assessor in ("assessor_a", "assessor_b")},
    }
    seal_data = {
        "seal": {"joint_wall_seconds": 10, "budget_disposition": "WITHIN_LIMIT"},
        "resolution": {"resolutions": resolutions},
    }

    summary = _component_phase_summary("audit", phase_data, collection_data, seal_data)
    conditional = summary["conditional_eligibility_counts"]
    assert conditional["detail_a"] == {"REGION_UNLOCATED": 1, "REGION_SUPPORT_UNAVAILABLE": 1}
    assert conditional["common_extent"] == {"REGION_UNLOCATED": 1, "REGION_SUPPORT_UNAVAILABLE": 1}


@pytest.mark.parametrize("failure_source", ["packet", "assessor"])
def test_component_resolution_rejects_references_after_technical_failure(failure_source):
    from pferi.data.review_answers import COMPONENT_FIELDS, _validate_component_resolution

    case_id = "case-technical-failure"
    components = {field: None for field in COMPONENT_FIELDS}
    components["visibility_a"] = {
        "state": "YES", "basis": "synthetic observation", "reuse_confirmed": False,
    }
    answer = {
        "technical_failure": {"stage": "image_delivery", "reason": "synthetic failure"}
        if failure_source == "assessor" else None,
        "components": components,
    }
    packet_case = {
        "case_id": case_id,
        "technical_failure": {"stage": "input_preparation", "reason": "synthetic failure"}
        if failure_source == "packet" else None,
    }
    joint_components = {field: None for field in COMPONENT_FIELDS}
    joint_components["visibility_a"] = {
        "state": "YES", "basis": "synthetic joint resolution",
        "confirmed_by": ["assessor_a", "assessor_b"],
    }
    record = {
        "schema_version": "pferi.component_resolution.1", "phase": "PRIMARY",
        "collection_sha256": "a" * 64, "joint_wall_seconds": 10,
        "resolutions": [{
            "case_id": case_id, "regions": {"a": None, "b": None},
            "region_support": {"a": None, "b": None}, "components": joint_components,
        }],
    }
    collection_data = {
        "collection": {},
        "phase_data": {
            "preparation": {"cases": [{"case_id": case_id}]},
            "packets": {"assessor_a": {"cases": [packet_case]}},
        },
        "answers": {
            "assessor_a": {case_id: answer},
            "assessor_b": {case_id: {"technical_failure": None, "components": components}},
        },
        "collection_sha256": "a" * 64,
    }
    with pytest.raises(ValueError, match="technical-failure cases cannot supply resolved component references"):
        _validate_component_resolution(record, "primary", collection_data)


def test_component_review_primary_audit_seal_and_summary_preserve_unknown_missing_and_reuse(tmp_path):
    from pferi.data.review_answers import (
        collect_component_answers, seal_component_references, summarize_component_review,
    )
    from pferi.data.review_materials import prepare_component_audit, prepare_component_review

    preparation, run = _component_review_source(tmp_path)
    review_root = tmp_path / "component-review"
    prepare_component_review(preparation, run, review_root)
    primary_packets = {
        assessor: json.loads((review_root / "primary" / assessor / "packet.json").read_text(encoding="utf-8"))
        for assessor in ("assessor_a", "assessor_b")
    }
    unknown_case = primary_packets["assessor_a"]["cases"][0]["case_id"]
    missing_case = primary_packets["assessor_a"]["cases"][1]["case_id"]
    primary_records = {
        assessor: _component_answers(
            packet, assessor=assessor, session_seconds=12 if assessor == "assessor_a" else 30,
            unknown_case=unknown_case, omitted_case=missing_case if assessor == "assessor_b" else None,
        )
        for assessor, packet in primary_packets.items()
    }
    primary_paths = []
    for assessor, record in primary_records.items():
        path = tmp_path / f"{assessor}-primary.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        primary_paths.append(path)
    original_exports = {path: path.read_bytes() for path in primary_paths}

    collected = collect_component_answers(review_root, "primary", primary_paths)
    assert collected["status"] == "COLLECTED"
    assert collected["missing_by_assessor"]["assessor_b"] == 1
    with pytest.raises(FileExistsError):
        collect_component_answers(review_root, "primary", primary_paths)
    with pytest.raises(FileNotFoundError):
        prepare_component_audit(review_root)
    assert not (review_root / "audit").exists()

    primary_resolution_path = tmp_path / "primary-resolution.json"
    _write_component_resolution(review_root, "primary", primary_records, primary_resolution_path)
    primary_seal = seal_component_references(review_root, "primary", primary_resolution_path)
    assert primary_seal["status"] == "SEALED"
    with pytest.raises(FileExistsError):
        seal_component_references(review_root, "primary", primary_resolution_path)
    assert all(path.read_bytes() == content for path, content in original_exports.items())

    audit_result = prepare_component_audit(review_root)
    assert audit_result["status"] == "PREPARED"
    assert audit_result["time_limit_seconds"] == {"assessor_a": 1188, "assessor_b": 1170}
    audit_packets = {
        assessor: json.loads((review_root / "audit" / assessor / "packet.json").read_text(encoding="utf-8"))
        for assessor in ("assessor_a", "assessor_b")
    }
    for packet in audit_packets.values():
        assert packet["primary_seal_sha256"] == primary_seal["seal_sha256"]
        assert packet["time_limit_seconds"] <= 1200
    primary_answer_by_assessor = {
        assessor: {item["case_id"]: item for item in record["judgments"]}
        for assessor, record in primary_records.items()
    }
    audit_records = {
        assessor: _component_answers(
            packet, assessor=assessor, session_seconds=5,
            reused_case=unknown_case, reused_field="visibility_a",
            primary_answers=primary_answer_by_assessor[assessor],
        )
        for assessor, packet in audit_packets.items()
    }
    audit_paths = []
    for assessor, record in audit_records.items():
        path = tmp_path / f"{assessor}-audit.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        audit_paths.append(path)
    collect_component_answers(review_root, "audit", audit_paths)
    audit_resolution_path = tmp_path / "audit-resolution.json"
    _write_component_resolution(review_root, "audit", audit_records, audit_resolution_path)
    seal_component_references(review_root, "audit", audit_resolution_path)

    summary = summarize_component_review(review_root)
    primary_summary = summary["phases"]["primary"]
    audit_summary = summary["phases"]["audit"]
    assert primary_summary["joint_resolution_counts"]["detail_a"]["UNKNOWN"] == 1
    assert primary_summary["joint_resolution_counts"]["detail_a"]["MISSING"] == 1
    assert primary_summary["assessor_component_observation_counts"]["assessor_a"]["detail_a"]["UNKNOWN"] == 1
    assert primary_summary["assessor_component_observation_counts"]["assessor_b"]["visibility_a"]["MISSING"] == 1
    assert audit_summary["reuse_count_by_component"]["visibility_a"] == 2
    assert len(audit_summary["reuse_provenance"]) == 2
    assert audit_summary["reuse_adds_independent_observations"] is False
    assert summary["automatic_agreement_resolution"] is False
    assert summary["training_targets_created"] is False

    (run / "predictions.json").write_bytes((run / "predictions.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="saved predictions artifact changed"):
        summarize_component_review(review_root)


def test_component_audit_has_no_time_after_primary_session_reaches_ceiling(tmp_path):
    from pferi.data.review_answers import collect_component_answers, seal_component_references
    from pferi.data.review_materials import prepare_component_audit, prepare_component_review

    preparation, run = _component_review_source(tmp_path)
    review_root = tmp_path / "component-review"
    prepare_component_review(preparation, run, review_root)
    records, paths = {}, []
    for assessor in ("assessor_a", "assessor_b"):
        packet = json.loads((review_root / "primary" / assessor / "packet.json").read_text(encoding="utf-8"))
        record = _component_answers(
            packet, assessor=assessor,
            session_seconds=1200 if assessor == "assessor_a" else 0,
        )
        record["judgments"] = []
        records[assessor] = record
        path = tmp_path / f"{assessor}-primary.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        paths.append(path)

    collected = collect_component_answers(review_root, "primary", paths)
    assert collected["budget_disposition"] == "WITHIN_LIMIT"
    resolution_path = tmp_path / "primary-resolution.json"
    _write_component_resolution(review_root, "primary", records, resolution_path)
    assert seal_component_references(review_root, "primary", resolution_path)["status"] == "SEALED"
    with pytest.raises(ValueError, match="no per-assessor time remains"):
        prepare_component_audit(review_root)
    assert not (review_root / "audit").exists()


@pytest.mark.parametrize("artifact", ["answer", "learning"])
def test_summary_rejects_changed_raw_answer_or_learning_bundle(tmp_path, artifact):
    root, output, paths = _collect(tmp_path)
    target = paths[0] if artifact == "answer" else output / "learning.json"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="binding changed"):
        summarize_review_answers(output)


def _detail_export_fixture():
    packet = {"packet_id": "aa", "assessor_id": "assessor_a", "cases": [
        {"case_id": "bb", "comparisons": [{"comparison_id": "cc"}, {"comparison_id": "dd"}]}]}
    export = {"schema_version": "pferi.detail_trial_answers.1", "packet_id": "aa",
              "assessor_id": "assessor_a", "session_wall_seconds": 9, "judgments": [{
                  "case_id": "bb", "prior_exposure": "NO", "status": "COMPLETE",
                  "components": {"visibility": "YES", "native_detail": "YES", "comparisons": [
                      {"comparison_id": "cc", "relative_detail": "A_CLEARER"},
                      {"comparison_id": "dd", "relative_detail": "INDISTINGUISHABLE"}]},
                  "reason": "A located shoulder-to-mid-torso patch.", "technical_failure": None}]}
    return packet, export


def test_relative_answers_are_not_pair_evidence_targets():
    from pferi.data.review_answers import _validated_detail_export
    packet, export = _detail_export_fixture()
    assert _validated_detail_export(export, packet)["bb"]["components"]["native_detail"] == "YES"
    export["judgments"] = []
    assert _validated_detail_export(export, packet) == {}


@pytest.mark.parametrize("mutation", ["wrong_packet", "duplicate", "comparison", "structural", "incomplete", "identity", "time"])
def test_relative_answer_trust_boundary_rejects_invalid_exports(mutation):
    from pferi.data.review_answers import _validated_detail_export
    packet, export = _detail_export_fixture()
    item = export["judgments"][0]
    if mutation == "wrong_packet":
        export["packet_id"] = "other"
    elif mutation == "duplicate":
        export["judgments"].append(copy.deepcopy(item))
    elif mutation == "comparison":
        item["components"]["comparisons"][1]["comparison_id"] = "unknown"
    elif mutation == "structural":
        item["components"]["visibility"] = "UNKNOWN"
    elif mutation == "incomplete":
        item["status"] = "INCOMPLETE"
    elif mutation == "identity":
        item["identity"] = "SAME"
    else:
        export["session_wall_seconds"] = True
    with pytest.raises(ValueError):
        _validated_detail_export(export, packet)


def test_detail_summary_maps_private_sides_and_never_adjudicates(tmp_path):
    from pferi.data.detail_trial import prepare_detail_trial
    from pferi.data.review_answers import summarize_detail_answers
    from test_detail_trial import _fixture as detail_fixture

    config, *_ = detail_fixture(tmp_path)
    folder = tmp_path / "detail"
    preparation = prepare_detail_trial(config, folder)
    paths = []
    for assessor, binding in preparation["packets"].items():
        packet = json.loads((folder / binding["path"]).read_text())
        judgments = []
        for case in packet["cases"]:
            comparisons = []
            for item in case["comparisons"]:
                mapping = binding["comparison_mapping"][case["case_id"]][item["comparison_id"]]
                rank = mapping["original_side"].upper() + "_CLEARER" if mapping["condition"] == "GAUSSIAN_BLUR" else "INDISTINGUISHABLE"
                comparisons.append({"comparison_id": item["comparison_id"], "relative_detail": rank})
            judgments.append({"case_id": case["case_id"], "prior_exposure": "NO", "status": "COMPLETE",
                              "components": {"visibility": "YES", "native_detail": "YES", "comparisons": comparisons},
                              "reason": "Fixture anatomy basis pending human review.", "technical_failure": None})
        export = {"schema_version": "pferi.detail_trial_answers.1", "packet_id": packet["packet_id"],
                  "assessor_id": assessor, "session_wall_seconds": 12, "judgments": judgments}
        path = tmp_path / f"{assessor}.json"
        path.write_text(json.dumps(export))
        paths.append(path)
    before = {path: path.read_bytes() for path in paths}
    summary = summarize_detail_answers(folder, paths)
    assert summary["categorical_flags"]["all_expected_pending_anatomical_review"]
    assert summary["scientific_disposition"] == "PENDING_ANATOMICAL_BASIS_REVIEW"
    assert not summary["automatic_adjudication"] and not summary["training_targets_created"]
    assert all(path.read_bytes() == original for path, original in before.items())
    record = json.loads(paths[0].read_text())
    judgment = record["judgments"][0]
    mapping = preparation["packets"]["assessor_a"]["comparison_mapping"][judgment["case_id"]]
    for comparison in judgment["components"]["comparisons"]:
        private = mapping[comparison["comparison_id"]]
        if private["condition"] == "GAUSSIAN_BLUR":
            comparison["relative_detail"] = "B_CLEARER" if private["original_side"] == "a" else "A_CLEARER"
        else:
            comparison["relative_detail"] = "A_CLEARER"
    paths[0].write_text(json.dumps(record))
    contradicted = summarize_detail_answers(folder, paths)
    assert contradicted["categorical_flags"]["sham_difference_claim"]
    assert contradicted["categorical_flags"]["blur_reversal_on_informative_case"]
    assert not contradicted["categorical_flags"]["all_expected_pending_anatomical_review"]
    paths[0].write_bytes(before[paths[0]])
    late = json.loads(paths[0].read_text())
    late["session_wall_seconds"] = 601
    paths[0].write_text(json.dumps(late))
    overdue = summarize_detail_answers(folder, paths)
    assert overdue["session_exceeds_ceiling"]["assessor_a"]
    assert overdue["budget_compliance"] == "NOT_ESTABLISHED"
    assert not overdue["categorical_flags"]["all_expected_pending_anatomical_review"]
    paths[0].write_bytes(before[paths[0]])
    # A missing case is retained and cannot satisfy the all-source condition.
    record = json.loads(paths[0].read_text())
    record["judgments"].pop()
    paths[0].write_text(json.dumps(record))
    missing = summarize_detail_answers(folder, paths)
    assert not missing["categorical_flags"]["all_expected_pending_anatomical_review"]
    assert any(judgment["status"] == "MISSING" for row in missing["cases"] for judgment in row["judgments"].values())
    with pytest.raises(ValueError, match="both"):
        summarize_detail_answers(folder, paths[:1])


def _recovery_exports(tmp_path, *, assessor_seconds=(601, 20)):
    source, _, _, _ = _synthetic_recovery_source(tmp_path / "source")
    target = tmp_path / "recovery"
    preparation = prepare_reference_recovery(source, target)
    paths = {}
    support = {
        "anatomy_a": "shoulder → haunch", "anatomy_b": "shoulder to haunch",
        "detail_a": "visible coat patch", "detail_b": "local marking boundary",
        "same_side": "matching lateral torso anatomy", "common_extent": "same torso segment",
    }
    for assessor, binding in preparation["packets"].items():
        packet = json.loads((target / binding["path"]).read_text(encoding="utf-8"))
        judgments = []
        for index, case in enumerate(packet["cases"]):
            if assessor == "assessor_a" and index == 0:
                status, fields, failure = "SUPPLEMENTED", support, None
            elif assessor == "assessor_a":
                status, fields, failure = "INCOMPLETE", {key: "" for key in support}, None
            elif index == 0:
                status, fields, failure = "UNRESOLVED", {key: "" for key in support}, None
            else:
                status, fields, failure = "TECHNICAL_FAILURE", {key: "" for key in support}, {
                    "stage": "image_delivery", "reason": "Synthetic missing image",
                }
            judgments.append({
                "case_id": case["case_id"], "status": status,
                "fields": dict(fields), "technical_failure": failure,
            })
        record = {
            "schema_version": "pferi.reference_recovery_answers.1",
            "packet_id": packet["packet_id"], "assessor_id": assessor,
            "session_wall_seconds": assessor_seconds[0 if assessor == "assessor_a" else 1],
            "judgments": judgments,
        }
        path = tmp_path / f"{assessor}-recovery.json"
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        paths[assessor] = path
    return target, paths


def test_reference_recovery_collection_preserves_exports_and_never_resolves(tmp_path):
    target, paths = _recovery_exports(tmp_path)
    before = {path: path.read_bytes() for path in paths.values()}
    output = target / "private/collected"
    receipt = collect_reference_recovery_answers(target, list(paths.values()))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert receipt["joint_review"] == summary["joint_review"] == "PENDING"
    assert receipt["scientific_disposition"] == "PENDING_JOINT_ANATOMICAL_REVIEW"
    assert summary["joint_wall_seconds"] is None
    assert summary["joint_time_limit_seconds"] == 300
    assert summary["assessor_budget_compliance"] == "NOT_ESTABLISHED"
    assert summary["session_exceeds_ceiling"] == {"assessor_a": True, "assessor_b": False}
    assert [case["assessors"] for case in summary["cases"]] == [
        {"assessor_a": "SUPPLEMENTED", "assessor_b": "UNRESOLVED"},
        {"assessor_a": "INCOMPLETE", "assessor_b": "TECHNICAL_FAILURE"},
    ]
    for assessor, source_path in paths.items():
        collected = output / f"answers_{assessor}.json"
        assert collected.read_bytes() == before[source_path]
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert not (output / "learning.json").exists()
    assert not (output / "targets.json").exists()
    assert "SAME" not in json.dumps(summary) and "DIFFERENT" not in json.dumps(summary)
    with pytest.raises(FileExistsError):
        collect_reference_recovery_answers(target, list(paths.values()))


@pytest.mark.parametrize("defect", [
    "wrong_packet", "duplicate_case", "unknown_case", "nonfinite_time", "negative_time",
    "missing_support", "bad_failure_stage", "duplicate_assessor",
])
def test_reference_recovery_collection_rejects_invalid_exports_before_writing(tmp_path, defect):
    target, paths = _recovery_exports(tmp_path, assessor_seconds=(10, 20))
    originals = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    record = originals["assessor_a"]
    if defect == "wrong_packet":
        record["packet_id"] = "0" * 32
    elif defect == "duplicate_case":
        record["judgments"][1]["case_id"] = record["judgments"][0]["case_id"]
    elif defect == "unknown_case":
        record["judgments"][1]["case_id"] = "f" * 32
    elif defect == "nonfinite_time":
        record["session_wall_seconds"] = float("nan")
    elif defect == "negative_time":
        record["session_wall_seconds"] = -0.1
    elif defect == "missing_support":
        record["judgments"][0]["fields"]["detail_a"] = "  "
    elif defect == "bad_failure_stage":
        originals["assessor_b"]["judgments"][1]["technical_failure"]["stage"] = "science"
    elif defect == "duplicate_assessor":
        originals["assessor_b"] = dict(record)
    if defect != "duplicate_assessor":
        originals["assessor_a"] = record
    for assessor, value in originals.items():
        paths[assessor].write_text(json.dumps(value, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError):
        collect_reference_recovery_answers(target, list(paths.values()))
    assert not (target / "private/collected").exists()


def _component_logic_folder(tmp_path):
    from pferi.data.review_materials import prepare_component_review, reopen_component_review

    preparation, run = _component_review_source(tmp_path)
    root = tmp_path / "component-review"
    prepare_component_review(preparation, run, root)
    packets = {
        assessor: json.loads((root / "primary" / assessor / "packet.json").read_text(encoding="utf-8"))
        for assessor in ("assessor_a", "assessor_b")
    }
    assert all(len(packet["cases"]) >= 6 for packet in packets.values())
    records, paths = {}, []
    for assessor, packet in packets.items():
        judgments = []
        for index, case in enumerate(packet["cases"]):
            if assessor == "assessor_b" and index == 5:
                continue
            components = {
                field: {"state": "YES", "basis": f"synthetic {field} case {index}", "reuse_confirmed": False}
                for field in (
                    "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
                )
            }
            if assessor == "assessor_a":
                if index == 0:
                    components["visibility_a"]["state"] = "NO"
                    components["detail_a"]["state"] = "YES"
                    components["common_extent"]["state"] = "UNKNOWN"
                elif index == 1:
                    components["visibility_b"]["state"] = "UNKNOWN"
                    components["detail_b"]["state"] = "UNKNOWN"
                    components["same_side"]["state"] = "NO"
                    components["common_extent"]["state"] = "YES"
                elif index == 2:
                    components["same_side"]["state"] = "NO"
                    components["common_extent"]["state"] = "NO"
                elif index == 3:
                    components["same_side"]["state"] = "UNKNOWN"
                    components["common_extent"]["state"] = "NO"
                elif index == 4:
                    components["visibility_a"]["state"] = "UNKNOWN"
                    components["detail_a"]["state"] = "NO"
                    components["common_extent"]["state"] = "UNKNOWN"
                elif index == 5:
                    components["detail_a"] = None
                    components["detail_b"] = {"state": None, "basis": "draft note", "reuse_confirmed": False}
            judgments.append({
                "case_id": case["case_id"], "prior_exposure": "NO", "recognition": None,
                "regions": {
                    "a": None if assessor == "assessor_a" and index == 0 else [0.1, 0.2, 0.5, 0.6],
                    "b": None if assessor == "assessor_a" and index == 1 else [0.2, 0.1, 0.9, 0.7],
                },
                "region_support": {"a": None, "b": None}, "components": components,
                "technical_failure": None,
            })
        records[assessor] = {
            "schema_version": "pferi.component_review_answers.1",
            "packet_id": packet["packet_id"], "assessor_id": assessor, "phase": "PRIMARY",
            "session_wall_seconds": 1211, "judgments": judgments,
        }
        path = tmp_path / f"{assessor}-first.json"
        path.write_text(json.dumps(records[assessor]), encoding="utf-8")
        paths.append(path)
    reopen_component_review(root, paths)
    return root


def _write_component_logic_supplement(root):
    packet = json.loads((root / "primary/assessor_b/packet.json").read_text(encoding="utf-8"))
    receipt = json.loads((root / "continuation/private/preparation.json").read_text(encoding="utf-8"))
    case_id = packet["cases"][0]["case_id"]
    (root / "private/supplement.json").write_text(json.dumps({
        "schema_version": "pferi.component_review_owner_supplement.1",
        "source_type": "OWNER_RELAYED_POST_EXPORT",
        "source_description": "Synthetic separate owner-relayed completions.",
        "assessor_id": "assessor_b", "packet_id": packet["packet_id"],
        "source_export_sha256": receipt["assessors"]["assessor_b"]["source_export_sha256"],
        "case_id": case_id,
        "components": {
            "same_side": {"state": "NO", "basis": "Synthetic relayed statement."},
            "common_extent": {"state": "YES", "basis": "Synthetic relayed statement."},
        },
        "independent_first_pass": False, "joint_resolution": False,
        "anatomically_verified": False,
    }), encoding="utf-8")


def test_binding_audit_keeps_partial_components_and_reference_conditions(tmp_path):
    from pferi.data.review_answers import audit_evidence_binding
    from pferi.data.core import sha256_file

    root = _component_logic_folder(tmp_path)
    _write_component_logic_supplement(root)
    source = json.loads((root / "private/source.json").read_text())
    prep = json.loads(Path(source["preparation"]["path"]).read_text())
    config = Path(prep["inputs"]["resources_config"]["path"])
    original = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    report = audit_evidence_binding(config, component_folder=root)
    rows = [row for row in report["observations"] if row["assessor_id"] == "assessor_a"]
    first = next(row for row in rows if row["components"]["visibility_a"]["state"] == "NO")
    assert first["components"]["same_side"]["source_applicable"]
    assert not first["components"]["detail_a"]["source_applicable"]
    opposite = next(row for row in rows if row["components"]["same_side"]["state"] == "NO")
    assert opposite["components"]["common_extent"]["condition"] == "STRUCTURAL_OPPOSITE_SIDE"
    assert not opposite["components"]["common_extent"]["source_applicable"]
    partial = next(row for row in rows if row["components"]["detail_a"]["observation_status"] == "MISSING")
    assert partial["components"]["detail_b"]["observation_status"] == "UNRESOLVED"
    assert partial["components"]["visibility_a"]["source_applicable"]
    assert first["components"]["common_extent"]["state"] == "UNKNOWN"
    uncertain = next(row for row in rows if row["components"]["same_side"]["state"] == "UNKNOWN")
    assert uncertain["components"]["common_extent"]["condition"] == "REFERENCE_COMPONENT_UNKNOWN"
    missing = next(row for row in report["observations"]
                   if row["components"]["visibility_a"]["observation_status"] == "MISSING")
    assert missing["components"]["detail_a"]["condition"] == "REFERENCE_VISIBILITY_MISSING"
    assert missing["components"]["common_extent"]["condition"] == "REFERENCE_COMPONENT_MISSING"
    assert report["post_export_supplements"][0]["included_in_first_export_counts"] is False
    assert report["training_targets_created"] is False
    assert all(path.read_bytes() == content for path, content in original.items())

    receipt_path = root / "continuation/private/preparation.json"
    receipt = json.loads(receipt_path.read_text())
    export_path = root / "continuation" / receipt["assessors"]["assessor_a"]["source_export_path"]
    export = json.loads(export_path.read_text())
    export["judgments"][-1]["components"]["same_side"]["state"] = None
    export_path.write_text(json.dumps(export))
    receipt["assessors"]["assessor_a"]["source_export_sha256"] = sha256_file(export_path)
    receipt_path.write_text(json.dumps(receipt))
    updated = audit_evidence_binding(config, component_folder=root)
    draft = next(row for row in updated["observations"]
                 if row["components"]["same_side"]["observation_status"] == "UNRESOLVED")
    assert draft["components"]["common_extent"]["condition"] == "REFERENCE_COMPONENT_UNRESOLVED"


def test_source_development_preserves_partial_component_judgments(tmp_path):
    from pferi.data.review_answers import load_evidence_development

    root = _component_logic_folder(tmp_path)
    source = json.loads((root / "private/source.json").read_text())
    prep = json.loads(Path(source["preparation"]["path"]).read_text())
    data = load_evidence_development(Path(prep["inputs"]["resources_config"]["path"]), component_folder=root)
    partial = next(sample for sample in data["samples"]
                   if sample["exclusions"]["detail_a"] == "MISSING"
                   and sample["exclusions"]["detail_b"] == "UNRESOLVED")
    assert partial["targets"]["visibility_a"] == "YES"
    assert partial["targets"]["same_side"] == "YES"
    assert partial["targets"]["detail_a"] is None and partial["targets"]["detail_b"] is None
    opposite = next(sample for sample in data["samples"] if sample["targets"]["same_side"] == "NO")
    assert opposite["targets"]["common_extent"] is None
    assert opposite["exclusions"]["common_extent"] == "STRUCTURAL_OPPOSITE_SIDE"
    assert any(sample["targets"]["same_side"] == "UNKNOWN" for sample in data["samples"])


def test_review_component_logic_applies_only_mechanical_rules_and_preserves_inputs(tmp_path):
    from pferi.data.review_answers import review_component_logic

    root = _component_logic_folder(tmp_path)
    assert review_component_logic(root)["owner_relayed_supplement"] is None
    _write_component_logic_supplement(root)
    input_paths = [
        root / "private/primary_preparation.json",
        root / "continuation/private/preparation.json",
        root / "continuation/private/answers_assessor_a.json",
        root / "continuation/private/answers_assessor_b.json",
        root / "private/supplement.json",
    ]
    originals = {path: path.read_bytes() for path in input_paths}

    result = review_component_logic(root)

    assert result["schema_version"] == "pferi.component_logic_review.1"
    assert result["counts"]["changed_field_count"] == 4
    assert len(result["changed_fields"]) == 4
    cases = {case["case_id"]: case for case in result["cases"]}
    case_ids = [case["case_id"] for case in json.loads(
        (root / "primary/assessor_a/packet.json").read_text(encoding="utf-8"),
    )["cases"]]
    def a(index, field):
        return cases[case_ids[index]]["assessors"]["assessor_a"]["components"][field]

    assert a(0, "detail_a")["raw_observation"]["state"] == "YES"
    assert a(0, "detail_a")["raw_observation"]["basis"] == "synthetic detail_a case 0"
    assert (a(0, "detail_a")["effective_state"], a(0, "detail_a")["status"]) == (
        "UNKNOWN", "STRUCTURAL_NOT_APPLICABLE",
    )
    assert a(0, "common_extent")["status"] == "STRUCTURAL_NOT_APPLICABLE"
    assert a(1, "detail_b")["status"] == "STRUCTURAL_NOT_APPLICABLE"
    assert (a(1, "common_extent")["raw_observation"]["state"], a(1, "common_extent")["effective_state"],
            a(1, "common_extent")["status"]) == ("YES", "NO", "STRUCTURAL_OPPOSITE_SIDE")
    assert a(2, "common_extent")["status"] == "STRUCTURAL_OPPOSITE_SIDE"
    assert (a(3, "common_extent")["raw_observation"]["state"], a(3, "common_extent")["effective_state"]) == (
        "NO", "UNKNOWN",
    )
    assert a(4, "common_extent")["status"] == "STRUCTURAL_NOT_APPLICABLE"
    assert a(5, "detail_a")["status"] == "MISSING"
    assert a(5, "detail_b")["status"] == "INCOMPLETE_DRAFT"
    assert cases[case_ids[0]]["assessors"]["assessor_a"]["missing_region_flags"] == {"a": True, "b": False}
    assert cases[case_ids[5]]["assessors"]["assessor_b"]["judgment_status"] == "MISSING"
    assert cases[case_ids[5]]["assessors"]["assessor_b"]["missing_region_flags"] == {"a": True, "b": True}

    supplement = result["owner_relayed_supplement"]
    assert supplement["record"]["components"]["same_side"]["state"] == "NO"
    assert supplement["included_in_primary_logic"] is False
    assert supplement["included_in_conditional_support"] is False
    assert cases[case_ids[0]]["assessors"]["assessor_b"]["components"]["same_side"]["effective_state"] == "YES"
    assert result["structural_results_conditioned_on_original_source_state"] is True
    assert result["anatomical_certification"] is False
    assert result["joint_resolution_created"] is False
    assert json.loads((root / "private/logic.json").read_text(encoding="utf-8")) == result
    assert all(path.read_bytes() == content for path, content in originals.items())


@pytest.mark.parametrize("tamper", ["primary_preparation", "source_export"])
def test_review_component_logic_rejects_provenance_tampering(tmp_path, tamper):
    from pferi.data.review_answers import review_component_logic

    root = _component_logic_folder(tmp_path)
    if tamper == "primary_preparation":
        path = root / "continuation/private/preparation.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        receipt["primary_preparation_sha256"] = "0" * 64
        path.write_text(json.dumps(receipt), encoding="utf-8")
        message = "does not bind the current primary preparation"
    else:
        path = root / "continuation/private/answers_assessor_b.json"
        path.write_bytes(path.read_bytes() + b" ")
        message = "source export binding changed"
    with pytest.raises(ValueError, match=message):
        review_component_logic(root)
    assert not (root / "private/logic.json").exists()


def _saved_cost_diagnostic_source(tmp_path, *, pose_a=None, pose_b=None,
                                  region_b=_DEFAULT_LANDMARK_REGION, off_diagonal_cost=4.0):
    pytest.importorskip("scipy")
    from pferi.data.review_answers import inspect_correspondence_landmarks

    config, feature_path, metadata, image_root, rows = _landmark_source(
        tmp_path, pose_a=pose_a, pose_b=pose_b, region_b=region_b,
    )
    saved = json.loads(feature_path.read_text())
    saved["status"] = "FEATURE_COST_INTERFACE_ONLY"
    saved["costs"] = [[0.0 if i == j else off_diagonal_cost for j in range(16)] for i in range(16)]
    feature_path.write_text(json.dumps(saved))
    binding_path = tmp_path / "landmark-binding.json"
    binding_path.write_text(json.dumps(inspect_correspondence_landmarks(config, feature_path)))
    return config, feature_path, binding_path, metadata, image_root, rows


def test_saved_cost_diagnostic_preserves_inputs_and_never_runs_models_or_lps(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import hashlib
    from pferi import correspondence, matcher
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import inspect_correspondence_diagnostic

    config, feature, binding, metadata, image_root, rows = _saved_cost_diagnostic_source(tmp_path)
    protected = [config, feature, binding, metadata, *(image_root / row["path"] for row in rows[:2])]
    before = {path: sha256_file(path) for path in protected}

    def forbidden(*_args, **_kwargs):
        raise AssertionError("saved-cost diagnostic attempted a model or LP")

    for name in ("load_miewid_model", "load_dinov2_correspondence_backbone", "extract_dinov2_patch_features"):
        monkeypatch.setattr(matcher, name, forbidden)
    monkeypatch.setattr(correspondence, "linprog", forbidden)
    monkeypatch.setattr(correspondence, "_solve", forbidden)
    report = inspect_correspondence_diagnostic(config, feature, binding)
    assert report["decision"] == "NO_ADVANTAGE_ON_THIS_PAIR"
    assert report["input_support"]["eligible_named_point_count"] == 3
    assert report["input_support"]["unavailable_queries"] == [
        {"name": "crop_right", "reasons": ["OUTSIDE_NATIVE_CROP_A", "OUTSIDE_NATIVE_CROP_B"]}
    ]
    for direction in report["directions"].values():
        assert direction["visual"]["strict_cell_pair_hits"] == 3
        assert direction["position"]["strict_cell_pair_hits"] == 3
    assert all(report["execution"][key] == 0 for key in (
        "model_loads", "encoder_batches", "optimizer_steps", "lp_calls",
    ))
    assert report["input_manifest_sha256"] == hashlib.sha256(
        json.dumps(report["input_manifest"], sort_keys=True).encode(),
    ).hexdigest()
    assert report["config_sha256"] == hashlib.sha256(
        json.dumps(report["config"], sort_keys=True).encode(),
    ).hexdigest()
    assert not report["independent_evaluation"] and not report["training_run_admitted"]
    assert all(sha256_file(path) == digest for path, digest in before.items())


@pytest.mark.parametrize("tamper", ["feature", "binding", "pose"])
def test_saved_cost_diagnostic_rejects_drift_in_costs_binding_or_pose(tmp_path, tamper):
    from pferi.data.review_answers import inspect_correspondence_diagnostic

    config, feature, binding, metadata, _, rows = _saved_cost_diagnostic_source(tmp_path)
    if tamper == "feature":
        saved = json.loads(feature.read_text())
        saved["costs"][0][0] = 0.5
        feature.write_text(json.dumps(saved))
        message = "different feature report"
    elif tamper == "binding":
        saved = json.loads(binding.read_text())
        saved["sides"]["a"]["points"][0]["cell_index"] = 15
        binding.write_text(json.dumps(saved))
        message = "differs from current source/frame"
    else:
        rows[0]["pose"] = json.dumps({"changed_point": [4, 3]})
        _write_landmark_metadata(metadata, rows)
        message = "differs from current source/frame"
    with pytest.raises(ValueError, match=message):
        inspect_correspondence_diagnostic(config, feature, binding)


def test_saved_cost_diagnostic_preserves_missing_pose_support(tmp_path):
    from pferi.data.review_answers import inspect_correspondence_diagnostic

    config, feature, binding, *_ = _saved_cost_diagnostic_source(tmp_path, pose_a="")
    report = inspect_correspondence_diagnostic(config, feature, binding)
    assert report["decision"] == "INCONCLUSIVE_NO_SUPPORTED_QUERIES"
    assert report["input_support"]["common_named_point_count"] is None
    assert report["input_support"]["eligible_named_point_count"] == 0
    assert all("UNANNOTATED_A" in row["reasons"] for row in report["input_support"]["unavailable_queries"])


def test_saved_cost_diagnostic_cli_prints_json_and_requires_bound_inputs(tmp_path, capsys):
    config, feature, binding, *_ = _saved_cost_diagnostic_source(tmp_path)
    inspector = _correspondence_inspector()
    assert inspector.main([
        "--config", str(config), "--correspondence-diagnostic", str(feature),
        "--landmark-binding", str(binding),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "NO_ADVANTAGE_ON_THIS_PAIR"
    for extra in (
        ["--correspondence-diagnostic", str(feature)],
        ["--landmark-binding", str(binding)],
        ["--correspondence-landmarks", str(feature), "--landmark-binding", str(binding)],
        ["--correspondence-diagnostic", str(feature), "--landmark-binding", str(binding),
         "--extract-correspondence"],
    ):
        with pytest.raises(SystemExit):
            inspector.main(["--config", str(config), *extra])


def test_saved_selection_screen_is_model_free_counts_lps_and_preserves_sources(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    from pferi import correspondence, matcher
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import inspect_correspondence_selection

    config, feature, binding, metadata, image_root, rows = _saved_cost_diagnostic_source(
        tmp_path, off_diagonal_cost=3.0,
    )
    protected = [config, feature, binding, metadata, *(image_root / row["path"] for row in rows[:2])]
    before = {path: sha256_file(path) for path in protected}
    original_solve, calls = correspondence._solve, []

    def counted(*args, **kwargs):
        calls.append(args[0])
        return original_solve(*args, **kwargs)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("selection screen attempted model execution")

    monkeypatch.setattr(correspondence, "_solve", counted)
    for name in ("load_dinov2_correspondence_backbone", "extract_dinov2_patch_features", "load_miewid_model"):
        monkeypatch.setattr(matcher, name, forbidden)
    report = inspect_correspondence_selection(config, feature, binding)
    assert report["schema_version"] == "pferi.correspondence_selection_diagnostic.1"
    assert report["decision"] == "INCONCLUSIVE_COVERAGE_SUPPORT"
    assert len(calls) == report["execution"]["lp_calls"] == 7
    assert all(report["execution"][key] == 0 for key in ("model_loads", "encoder_batches", "optimizer_steps"))
    assert report["config"]["selection"]["rejection_cost_exact"] == "2/1"
    assert not report["training_run_admitted"]
    assert all(sha256_file(path) == digest for path, digest in before.items())


def test_selection_screen_rejects_unadmitted_cost_regime_without_tuning_price(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    from pferi import correspondence
    from pferi.data.review_answers import inspect_correspondence_selection

    config, feature, binding, *_ = _saved_cost_diagnostic_source(tmp_path)
    monkeypatch.setattr(correspondence, "_solve", lambda *_a, **_k: pytest.fail("unadmitted LP"))
    with pytest.raises(ValueError, match="rho=2"):
        inspect_correspondence_selection(config, feature, binding)


def test_selection_screen_cli_requires_binding_and_keeps_old_modes_separate(tmp_path, capsys):
    config, feature, binding, *_ = _saved_cost_diagnostic_source(tmp_path, off_diagonal_cost=3.0)
    inspector = _correspondence_inspector()
    assert inspector.main([
        "--config", str(config), "--correspondence-selection", str(feature),
        "--landmark-binding", str(binding),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "SINGLE_PAIR_PROVIDER_LABEL_SELECTION_SCREEN"
    for extra in (
        ["--correspondence-selection", str(feature)],
        ["--correspondence-selection", str(feature), "--landmark-binding", str(binding),
         "--extract-correspondence"],
        ["--correspondence-selection", str(feature), "--correspondence-diagnostic", str(feature),
         "--landmark-binding", str(binding)],
    ):
        with pytest.raises(SystemExit):
            inspector.main(["--config", str(config), *extra])


def _anchor_geometry_source(tmp_path, *, region_b=_DEFAULT_LANDMARK_REGION):
    pose = {"withers": [4, 3], "tailbase": [8, 3], "throat": [4, 6],
            "held_out": [6, 4]}
    return _saved_cost_diagnostic_source(tmp_path, pose_a=pose, pose_b=pose, region_b=region_b)


def test_saved_anchor_geometry_is_model_free_and_preserves_bound_sources(tmp_path, monkeypatch):
    import hashlib
    from pferi import correspondence, matcher
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import inspect_anchor_geometry

    config, feature, binding, metadata, image_root, rows = _anchor_geometry_source(tmp_path)
    protected = [config, feature, binding, metadata, *(image_root / row["path"] for row in rows[:2])]
    before = {path: sha256_file(path) for path in protected}

    def forbidden(*args, **kwargs):
        raise AssertionError("anchor geometry attempted a model or LP")

    for name in ("load_miewid_model", "load_dinov2_correspondence_backbone", "extract_dinov2_patch_features"):
        monkeypatch.setattr(matcher, name, forbidden)
    monkeypatch.setattr(correspondence, "linprog", forbidden)
    monkeypatch.setattr(correspondence, "_solve", forbidden)
    report = inspect_anchor_geometry(config, feature, binding)
    assert report["schema_version"] == "pferi.anchor_geometry_diagnostic.1"
    assert report["status"] == "SINGLE_PAIR_PROVIDER_POSE_GEOMETRY_SCREEN"
    assert report["held_out_names"] == ["held_out"]
    assert report["decision"] == "NO_GEOMETRY_ADVANTAGE_ON_THIS_PAIR"
    for direction in report["directions"].values():
        for method in direction["methods"].values():
            assert method["mean_error"] == method["median_error"] == 0
    assert report["region_geometry"]["a"]["native_bbox_xyxy_exclusive"] == [1, 1, 5, 5]
    assert report["region_geometry"]["a"]["geometry"]["error_bound_status"] == (
        "NOT_SUPPLIED_NOMINAL_UNCALIBRATED"
    )
    assert report["config"]["condition"] == "PROVIDER_POSE_ASSISTED_NOMINAL_UNCALIBRATED"
    assert all(report["execution"][key] == 0 for key in (
        "model_loads", "encoder_batches", "optimizer_steps", "lp_calls",
    ))
    for key in ("config", "input_manifest"):
        assert report[key + "_sha256"] == hashlib.sha256(
            json.dumps(report[key], sort_keys=True).encode(),
        ).hexdigest()
    assert not report["independent_evaluation"] and not report["training_run_admitted"]
    assert report["roi_internal_correspondence"] == "NOT_EVALUATED"
    assert all(sha256_file(path) == digest for path, digest in before.items())


def test_anchor_geometry_rejects_binding_drift_before_scoring(tmp_path):
    from pferi.data.review_answers import inspect_anchor_geometry

    config, feature, binding, *_ = _anchor_geometry_source(tmp_path)
    saved = json.loads(binding.read_text())
    saved["sides"]["a"]["points"][0]["native_xy"][0] += 1
    binding.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="differs from current source/frame"):
        inspect_anchor_geometry(config, feature, binding)


def test_anchor_geometry_preserves_an_absent_assessed_region(tmp_path):
    from pferi.data.review_answers import inspect_anchor_geometry

    config, feature, binding, *_ = _anchor_geometry_source(tmp_path, region_b=None)
    report = inspect_anchor_geometry(config, feature, binding)
    assert report["region_geometry"]["a"] is not None
    assert report["region_geometry"]["b"] is None
    assert report["held_out_names"] == ["held_out"]
    assert report["roi_internal_correspondence"] == "NOT_EVALUATED"


def test_anchor_geometry_cli_requires_binding_and_preserves_mode_boundaries(tmp_path, capsys):
    config, feature, binding, *_ = _anchor_geometry_source(tmp_path)
    inspector = _correspondence_inspector()
    assert inspector.main([
        "--config", str(config), "--anchor-geometry", str(feature),
        "--landmark-binding", str(binding),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["held_out_names"] == ["held_out"]
    for extra in (
        ["--anchor-geometry", str(feature)],
        ["--anchor-geometry", str(feature), "--landmark-binding", str(binding), "--extract-correspondence"],
        ["--anchor-geometry", str(feature), "--correspondence-selection", str(feature),
         "--landmark-binding", str(binding)],
    ):
        with pytest.raises(SystemExit):
            inspector.main(["--config", str(config), *extra])


def test_region_affine_saved_chain_and_overlays_preserve_sources(tmp_path, monkeypatch):
    import hashlib
    from pferi import correspondence, matcher
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import inspect_region_affine, write_region_affine

    config, feature, binding, metadata, image_root, rows = _anchor_geometry_source(tmp_path)
    protected = [config, feature, binding, metadata, *(image_root / row["path"] for row in rows[:2])]
    before = {path: sha256_file(path) for path in protected}

    def forbidden(*args, **kwargs):
        raise AssertionError("region affine attempted a model or LP")

    for name in ("load_miewid_model", "load_dinov2_correspondence_backbone", "extract_dinov2_patch_features"):
        monkeypatch.setattr(matcher, name, forbidden)
    monkeypatch.setattr(correspondence, "linprog", forbidden)
    monkeypatch.setattr(correspondence, "_solve", forbidden)
    report = inspect_region_affine(config, feature, binding)
    assert report["decision"] == "REGION_GEOMETRY_CHAIN_CHECKED"
    assert report["exact_reciprocal_coverage_consistent"]
    assert report["source_judgments"] == json.loads(feature.read_text())["input_manifest"].get("targets")
    assert report["anatomical_validity"] == report["roi_internal_correspondence"] == "NOT_EVALUATED"
    assert not report["training_run_admitted"]
    for key in ("model_loads", "encoder_batches", "optimizer_steps", "lp_calls"):
        assert report["execution"][key] == 0
    output = tmp_path / "region_geometry"
    saved = write_region_affine(report, output)
    assert "overlays" not in report
    assert saved == json.loads((output / "report.json").read_text())
    for direction, overlay in saved["overlays"].items():
        image_path = output / overlay["path"]
        assert sha256_file(image_path) == overlay["sha256"]
        assert overlay["native_scale"] == 1
        with Image.open(image_path) as image:
            assert list(image.size) == overlay["canvas_size"]
            x, y = overlay["native_origin_canvas_xy"]
            # Identity transfer draws the complete mapped source boundary in orange.
            assert image.getpixel((x + 5, y + 5)) == (255, 156, 51)
        assert saved["directions"][direction]["coverage_of_mapped"] == 1
    for key in ("config", "input_manifest"):
        assert saved[key + "_sha256"] == hashlib.sha256(
            json.dumps(saved[key], sort_keys=True).encode(),
        ).hexdigest()
    assert all(sha256_file(path) == digest for path, digest in before.items())
    with pytest.raises(FileExistsError):
        write_region_affine(report, output)


def test_region_affine_missing_region_and_source_drift_stay_explicit(tmp_path):
    from pferi.data.review_answers import inspect_region_affine, write_region_affine

    config, feature, binding, *_ = _anchor_geometry_source(tmp_path, region_b=None)
    report = inspect_region_affine(config, feature, binding)
    assert report["decision"] == "INCONCLUSIVE_MISSING_REGION"
    assert report["regions"]["b"] is None
    assert report["exact_reciprocal_coverage_consistent"] is None
    write_region_affine(report, tmp_path / "missing_region")
    changed = json.loads(binding.read_text())
    changed["sides"]["a"]["points"][0]["native_xy"][0] += 1
    binding.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="differs from current source/frame"):
        inspect_region_affine(config, feature, binding)


def test_region_affine_renderer_rejects_changed_native_pixels(tmp_path):
    from pferi.data.review_answers import inspect_region_affine, write_region_affine

    config, feature, binding, *_ = _anchor_geometry_source(tmp_path)
    report = inspect_region_affine(config, feature, binding)
    source = Path(report["input_manifest"]["native_images"]["b"]["path"])
    Image.new("RGB", (12, 10), "red").save(source)
    with pytest.raises(ValueError, match="source image changed"):
        write_region_affine(report, tmp_path / "changed_pixels")


def test_region_affine_cli_requires_fresh_output_and_bound_mode(tmp_path, capsys):
    config, feature, binding, *_ = _anchor_geometry_source(tmp_path)
    inspector = _correspondence_inspector()
    output = tmp_path / "region_geometry"
    args = ["--config", str(config), "--region-affine", str(feature),
            "--landmark-binding", str(binding), "--region-affine-output", str(output)]
    assert inspector.main(args) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "REGION_GEOMETRY_CHAIN_CHECKED"
    for extra in (
        args,
        ["--region-affine", str(feature)],
        ["--region-affine-output", str(tmp_path / "unused")],
        ["--region-affine", str(feature), "--landmark-binding", str(binding)],
        ["--region-affine", str(feature), "--landmark-binding", str(binding),
         "--region-affine-output", str(tmp_path / "unused"), "--extract-correspondence"],
        ["--region-affine", str(feature), "--anchor-geometry", str(feature),
         "--landmark-binding", str(binding), "--region-affine-output", str(tmp_path / "unused")],
    ):
        with pytest.raises(SystemExit):
            inspector.main(extra)


def _group_capacity_source(tmp_path):
    import hashlib
    from pferi.data.evidence import COMPONENT_FIELDS, COMPONENT_STATES, source_component_target
    from pferi.data.core import sha256_file

    metadata = tmp_path / "metadata.csv"
    metadata.write_text(
        "path,source,unique_name,encounter,mask,pose\n"
        "left.jpg,snpa,identity-left,enc-left,synthetic,\n"
        "right.jpg,snpa,identity-right,enc-right,synthetic,\n"
    )
    config = tmp_path / "resources.yaml"
    config.write_text(f"paths:\n  metadata_csv: {metadata}\n")
    inputs = {"metadata_csv": {"path": str(metadata), "sha256": sha256_file(metadata)},
              "resources_config": {"path": str(config), "sha256": sha256_file(config)}}
    observation = {
        "cohort": "synthetic", "case_id": "case", "source_case_id": "source-case",
        "assessor_id": "assessor", "purpose": "QUALIFICATION", "resolution_status": "UNADJUDICATED",
        "source_export": {"path": "synthetic-answer.json"}, "prior_exposure": "NO",
        "images": {
            side: {"image_id": side, "source_path": side + ".jpg", "individual_id": "identity-" + side,
                   "source": "snpa", "encounter_id": "enc-" + side,
                   "source_image_sha256": hashlib.sha256(side.encode()).hexdigest()}
            for side in ("left", "right")
        },
        "regions": {side: {"normalized_region": [0, 0, 1, 1]} for side in ("a", "b")},
        "components": {field: {"state": "YES", "source_applicable": True,
                                "observation_status": "OBSERVED", "condition": "APPLICABLE"}
                       for field in COMPONENT_FIELDS},
    }
    observation["images"] = {"a": observation["images"]["left"], "b": observation["images"]["right"]}
    sample = source_component_target(observation)
    sample["input_bindings"] = copy.deepcopy(observation["images"])
    counts = {field: {state: int(state == "YES") for state in COMPONENT_STATES} for field in COMPONENT_FIELDS}
    provenance = {
        "inputs": inputs, "input_manifest_sha256": hashlib.sha256(
            json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config_sha256": sha256_file(config), "generated_at_utc": "synthetic",
        "git_commit": "synthetic", "implementation_sha256": {},
    }
    audit = {**provenance, "schema_version": "pferi.evidence_binding_audit.1",
             "pipeline_version": "pferi.evidence_binding.1", "observations": [observation],
             "component_support": {field: {"source_applicable": {"observation_count": 1},
                 "source_applicable_by_state": {state: {"observation_count": count}
                                                for state, count in states.items()}}
                                   for field, states in counts.items()}}
    check = {**provenance, "schema_version": "pferi.evidence_development_check.1",
             "pipeline_version": "pferi.source_component_development.1",
             "status": "DATA_TARGET_LOSS_CHAIN_PASSED", "samples": [sample],
             "component_counts": dict.fromkeys(COMPONENT_FIELDS, 1), "component_state_counts": counts}
    audit_path, check_path = tmp_path / "audit.json", tmp_path / "check.json"
    audit_path.write_text(json.dumps(audit))
    check_path.write_text(json.dumps(check))
    return config, audit_path, check_path, metadata


def test_saved_group_capacity_is_metadata_only_and_preserves_bound_inputs(tmp_path, monkeypatch):
    import hashlib
    from pferi import matcher
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import inspect_evidence_group_capacity

    config, audit, check, metadata = _group_capacity_source(tmp_path)
    before = {path: path.read_bytes() for path in (config, audit, check, metadata)}

    def forbidden(*args, **kwargs):
        raise AssertionError("group capacity attempted an image or model operation")

    monkeypatch.setattr(Image, "open", forbidden)
    for name in ("load_miewid_model", "load_dinov2_correspondence_backbone", "extract_dinov2_patch_features"):
        monkeypatch.setattr(matcher, name, forbidden)
    report = inspect_evidence_group_capacity(config, audit, check)
    assert report["schema_version"] == "pferi.evidence_group_capacity_report.1"
    assert not report["roles_assigned"] and not report["training_run_admitted"]
    assert report["independent_evidence_validity"] == report["fixed_M_utility"] == "NOT_EVALUATED"
    assert report["execution"]["model_loads"] == report["execution"]["image_decodes"] == 0
    for name in ("input_manifest", "config"):
        assert report[name + "_sha256"] == hashlib.sha256(json.dumps(report[name], sort_keys=True).encode()).hexdigest()
    assert report["input_manifest"]["metadata_csv"]["sha256"] == sha256_file(metadata)
    assert all(path.read_bytes() == value for path, value in before.items())


@pytest.mark.parametrize("mutation,message", [
    ("target", "source targets or regions"), ("image", "image bindings"),
    ("counts", "component counts"), ("metadata", "metadata differs"),
    ("config", "configuration changed"), ("duplicate", "duplicate development"),
    ("manifest", "manifest hash"),
])
def test_saved_group_capacity_rejects_source_or_metadata_drift(tmp_path, mutation, message):
    from pferi.data.review_answers import inspect_evidence_group_capacity

    config, audit, check, metadata = _group_capacity_source(tmp_path)
    saved = json.loads(check.read_text())
    if mutation == "target":
        saved["samples"][0]["targets"]["common_extent"] = "NO"
    elif mutation == "image":
        saved["samples"][0]["input_bindings"]["a"]["individual_id"] = "different"
    elif mutation == "counts":
        saved["component_state_counts"]["detail_a"]["YES"] = 2
    elif mutation == "metadata":
        metadata.write_text(metadata.read_text().replace("identity-left", "different"))
    elif mutation == "config":
        config.write_text(config.read_text() + "extra: changed\n")
    elif mutation == "duplicate":
        saved["samples"].append(copy.deepcopy(saved["samples"][0]))
    else:
        original = json.loads(audit.read_text())
        original["input_manifest_sha256"] = "invalid"
        saved["input_manifest_sha256"] = "invalid"
        audit.write_text(json.dumps(original))
    check.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match=message):
        inspect_evidence_group_capacity(config, audit, check)


def test_group_capacity_cli_requires_the_matching_saved_check_and_isolates_modes(tmp_path, capsys):
    config, audit, check, _ = _group_capacity_source(tmp_path)
    inspector = _correspondence_inspector()
    args = ["--config", str(config), "--evidence-group-capacity", str(audit),
            "--evidence-development-check", str(check)]
    assert inspector.main(args) == 0
    assert json.loads(capsys.readouterr().out)["roles_assigned"] is False
    for extra in (
        ["--evidence-group-capacity", str(audit)],
        ["--evidence-development-check", str(check)],
        [*args, "--extract-correspondence"],
        [*args, "--component-folder", "synthetic"],
        [*args, "--supervision"],
        [*args, "--landmark-binding", str(check)],
    ):
        with pytest.raises(SystemExit):
            inspector.main(extra)


@pytest.fixture(scope="module")
def _profile_analytic_results():
    """Exact zero-cost optima and quadrant witnesses, with no LP calls."""
    from fractions import Fraction as F
    import numpy as np
    from pferi import correspondence as c

    labels = ((np.indices((8, 8))[0] >= 4) * 2 + (np.indices((8, 8))[1] >= 4)).ravel()
    groups = [np.flatnonzero(labels == quadrant).tolist() for quadrant in range(4)]
    identity = [F(1, 64) if i == j else F(0) for i in range(64) for j in range(64)]
    results = {}
    for query in c._block_transport_queries():
        problem = c._query_gap_problem(np.zeros((64, 64)), query["support"],
                                       np.full(64, 1 / 64), np.full(64, 1 / 64), 1.0)
        ones, zeros = [F(1)] * 64, [F(0)] * 64
        base = c._query_gap_certificate(problem, problem["exact_reduced_cost"], identity, ones, ones)
        if query["kind"] == "GLOBAL_MASS":
            maximum_plan, maximum_rows = identity, ones
            down_plan, down_rows, down_cols, multiplier = [p / 2 for p in identity], zeros, zeros, F(2)
            up_plan = identity
        else:
            source, target = query["source_quadrant"], query["target_quadrant"]
            maximum_plan = [F(0)] * 4096
            for i, j in zip(groups[source], groups[target]):
                maximum_plan[i * 64 + j] = F(1, 64)
            maximum_rows = [F(int(label == source)) for label in labels]

            def permutation(shift):
                plan = [F(0)] * 4096
                for quadrant in range(4):
                    for i, j in zip(groups[quadrant], groups[(quadrant + shift) % 4]):
                        plan[i * 64 + j] = F(1, 64)
                return plan

            down_plan = permutation((target - source + 1) % 4)
            up_plan = permutation((target - source) % 4)
            down_rows, down_cols, multiplier = ones, ones, F(0)
        maximum = c._query_gap_certificate(problem, [-x for x in problem["exact_support"]],
                                           maximum_plan, maximum_rows, zeros)
        threshold = F(query["threshold"])
        down = c._query_gap_certificate(problem, problem["exact_reduced_cost"], down_plan,
                                        down_rows, down_cols, query=problem["exact_support"],
                                        limit=threshold, query_multiplier=multiplier)
        up = c._query_gap_certificate(problem, problem["exact_reduced_cost"], up_plan, ones, ones,
                                      query=[-x for x in problem["exact_support"]], limit=-threshold,
                                      query_multiplier=F(0))
        results[query["name"]] = c._query_gap_result(problem, threshold, base, maximum, down, up)
    return results


@pytest.fixture
def _profile_fixture(tmp_path, monkeypatch, _profile_analytic_results):
    import numpy as np
    from pferi import correspondence as c
    from pferi.data import review_answers as a
    from pferi.data.core import sha256_file

    source = tmp_path / "source"
    source.mkdir()
    endpoints = ["synthetic_a", "synthetic_b"]
    images = {}
    for image_id, (w, h) in zip(endpoints, [(7, 11), (13, 9)]):
        bounds = np.array([[x*w/32, y*h/32, (x+1)*w/32, (y+1)*h/32]
                           for y in range(32) for x in range(32)])
        images[image_id] = {
            "crop_size": [w, h], "source_bbox_xyxy_exclusive": [2, 3, 2+w, 3+h],
            "input_binding": {"token_bounds_xyxy_exclusive": bounds.tolist()},
            "token_bounds_source_xyxy_exclusive": (bounds + [2, 3, 2, 3]).tolist(),
        }
    manifest = {}
    for label in ["spatial_run", "targets_run"]:
        file = source / label / "run.json"
        file.parent.mkdir()
        file.write_text("{}")
        manifest[label] = {"path": str(file), "sha256": sha256_file(file)}
    context = {
        "endpoints": endpoints, "spatial_images": images,
        "raw_pair": np.ones((2, 1024, 384), dtype=np.float32),
        "input_manifest": manifest, "protected_paths": [source],
        "config": {**a._PROFILE_CONFIG, "spatial_config_sha256": "a"*64,
                   "target_config_sha256": "b"*64, "source_score_producer_kind": "SYNTHETIC_TEST",
                   "spatial_feature_producer_kind": "SYNTHETIC_TEST"},
        "spatial_run": {"producer_kind": "SYNTHETIC_TEST"},
        "score_run": {"producer_kind": "SYNTHETIC_TEST"},
    }
    monkeypatch.setattr(a, "_profile_source_context", lambda *args: context)
    calls = []
    query_by_mask = {q["support"].tobytes(): q["name"] for q in c._block_transport_queries()}

    def analytical_kernel(costs, support, rows, columns, **controls):
        assert np.array_equal(costs, np.zeros((64, 64)))
        assert controls["rejection_cost"] == 1.0
        name = query_by_mask[np.asarray(support).tobytes()]
        calls.append(name)
        return copy.deepcopy(_profile_analytic_results[name])

    monkeypatch.setattr(c, "partial_transport_query_gaps", analytical_kernel)
    return a, c, context, tmp_path / "profile", calls


def test_profile_full_exact_roundtrip_and_no_reverse_solves(_profile_fixture, monkeypatch):
    a, c, context, output, calls = _profile_fixture
    report = a.write_correspondence_profile("spatial", "targets", output)
    assert len(calls) == 17
    assert report["counts"]["completed_lp_count"] == 68
    assert report["counts"]["finite_query_count"] == 17
    assert report["counts"]["feature_count"] == 34
    assert report["maximum_normalized_width"] == 0
    assert report["feature_producer"] == "SYNTHETIC_TEST"
    assert report["disposition"] in {"COMPUTATION_REPAIR_REQUIRED", "PROFILE_FITS_PLANNING_SCREEN"}
    assert report["parent_watchdog_observed"] is False
    assert report["training_run_admitted"] is False
    report = a.record_correspondence_profile_worker_exit(output, 30.0, 0)
    assert report["worker"]["wall_seconds"] == 30.0
    monkeypatch.setattr(c, "_solve", lambda *args: pytest.fail("replay invoked a solver"))
    monkeypatch.setattr(c, "partial_transport_query_gaps", lambda *args, **kwargs: pytest.fail("replay solved"))
    assert a.inspect_correspondence_profile(output) == report
    original = (output / "certificates.json.gz").read_bytes()
    (output / "certificates.json.gz").write_bytes(original + b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        a.inspect_correspondence_profile(output)
    (output / "certificates.json.gz").write_bytes(original)
    source = Path(context["input_manifest"]["spatial_run"]["path"])
    source.write_text("changed")
    with pytest.raises(ValueError, match="inputs changed"):
        a.inspect_correspondence_profile(output)


def test_profile_fixed_query_and_reverse_contract_refuse_drift(_profile_fixture, monkeypatch):
    a, c, _, output, _ = _profile_fixture
    # The kernel fixture returns valid certificates; these tests isolate the fixed-query boundary.
    real_inputs = c.dinov2_block_query_inputs

    def altered_inputs(raw):
        block = real_inputs(raw)
        block["queries"][0]["normalizer"] = 1.0
        return block

    monkeypatch.setattr(c, "dinov2_block_query_inputs", altered_inputs)
    with pytest.raises(ValueError, match="fixed protocol"):
        a.write_correspondence_profile("spatial", "targets", output)
    assert a.inspect_correspondence_profile(output)["status"] == "FAILED"
    assert not (output / "certificates.json.gz").exists()


def test_profile_visible_failure_progress_timeout_and_protected_outputs(_profile_fixture, monkeypatch):
    a, c, context, output, calls = _profile_fixture
    with pytest.raises(ValueError, match="protected input tree"):
        a.write_correspondence_profile("spatial", "targets", context["protected_paths"][0] / "nested")
    kernel = c.partial_transport_query_gaps

    def fail_second(*args, **kwargs):
        if calls:
            raise RuntimeError("synthetic kernel failure")
        return kernel(*args, **kwargs)

    monkeypatch.setattr(c, "partial_transport_query_gaps", fail_second)
    with pytest.raises(RuntimeError, match="synthetic kernel failure"):
        a.write_correspondence_profile("spatial", "targets", output)
    report = a.inspect_correspondence_profile(output)
    assert report["status"] == "FAILED"
    assert report["counts"]["query_call_count"] == 1
    assert report["counts"]["completed_lp_count"] == 4
    assert report["lp_count_status"] == "PARTIAL_ATTEMPT_NOT_OBSERVED"
    assert not (output / "certificates.json.gz").exists()
    transient_path = output.parent / "absent"
    assert a.record_correspondence_profile_timeout(transient_path, wall_seconds=60.1)["status"] == "INCOMPLETE"
    assert not transient_path.exists()
    partial_cert = output / ".certificates.json.gz.interrupted.tmp"
    partial_inputs = output / ".inputs.npz.interrupted.tmp"
    partial_cert.write_bytes(b"partial gzip")
    partial_inputs.write_bytes(b"partial npz")
    timeout = a.record_correspondence_profile_timeout(output, wall_seconds=60.1)
    assert timeout["status"] == "INCOMPLETE"
    assert not partial_cert.exists() and not partial_inputs.exists()
    assert a.inspect_correspondence_profile(output) == timeout
    unknown = output.parent / "unknown"
    unknown.mkdir()
    sentinel = unknown / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="recognized run"):
        a.record_correspondence_profile_timeout(unknown)
    assert sentinel.read_text() == "keep"


def test_profile_cli_parent_enforces_watchdog_and_no_phantom_report(tmp_path, monkeypatch, capsys):
    import os
    from pferi import risk_preparation
    from pferi.data import review_answers as a
    inspector = _correspondence_inspector()
    output = tmp_path / "absent"
    monkeypatch.setattr(risk_preparation, "_git_commit", lambda root: "synthetic-commit")

    def timeout(command, **kwargs):
        assert command[-1] == "--profile-worker"
        assert kwargs["timeout"] == 60
        assert all(os.environ[name] == "1" for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        ))
        raise subprocess.TimeoutExpired(command, 60)

    monkeypatch.setattr(inspector.subprocess, "run", timeout)
    args = ["--correspondence-profile", "raw", "--profile-targets", "targets", "--profile-output", str(output)]
    assert inspector.main(args) == 124
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "INCOMPLETE" and summary["report_path"] is None
    assert not output.exists()
    with pytest.raises(SystemExit):
        inspector.main(["--profile-output", str(output)])


@pytest.mark.parametrize(("seconds", "expected"), [
    (0.1, "PROFILE_FITS_PLANNING_SCREEN"),
    (0.46875, "PROFILE_FITS_PLANNING_SCREEN"),
    (0.468750000001, "COMPUTATION_REPAIR_REQUIRED"),
])
def test_profile_planning_screen_has_fixed_inclusive_boundary(seconds, expected):
    from pferi.data import review_answers as a
    validation = {"counts": {}, "widths": [0.0], "width_failures": [], "numerical_gate_passed": True}
    run = {"status": "COMPLETED", "resource_gate_passed": True, "timing": {"pair_body_seconds": seconds}}
    assert a._profile_report(Path('.'), run, validation)["disposition"] == expected


def test_profile_valid_loose_certificate_stops_numerical_feature_condition(_profile_fixture, monkeypatch):
    from fractions import Fraction as F
    a, c, _, output, _ = _profile_fixture
    original_kernel = c.partial_transport_query_gaps

    def loose_kernel(costs, support, rows, columns, **controls):
        result = original_kernel(costs, support, rows, columns, **controls)
        problem = c._query_gap_problem(costs, support, rows, columns, 1.0)
        certs = result["certificates"]
        plan = [F(value) for value in certs["base"]["primal_plan"]]
        loose = c._query_gap_certificate(problem, problem["exact_reduced_cost"], plan, [F(2)]*64, [F(2)]*64)
        return c._query_gap_result(problem, F(controls["threshold"]), loose,
                                   certs["maximum_query"], certs["down"], certs["up"])

    monkeypatch.setattr(c, "partial_transport_query_gaps", loose_kernel)
    report = a.write_correspondence_profile("spatial", "targets", output)
    assert report["status"] == "COMPLETED" and report["disposition"] == "NUMERICAL_REPAIR_REQUIRED"
    assert report["counts"]["completed_lp_count"] == 68
    assert report["maximum_normalized_width"] == 8.0
    assert report["counts"]["normalized_width_failure_count"] == 34
    assert report["training_run_admitted"] is False


def test_profile_memory_failure_still_persists_incomplete_metadata(_profile_fixture, monkeypatch):
    a, _, _, output, calls = _profile_fixture

    def resource_limit(folder, additional_bytes=0, *, enforce=True):
        if enforce:
            raise MemoryError("synthetic RSS ceiling")
        return {"peak_rss_bytes": a._PROFILE_RSS_LIMIT_BYTES+1, "output_bytes": 0}

    monkeypatch.setattr(a, "_profile_resource_state", resource_limit)
    with pytest.raises(MemoryError, match="synthetic RSS ceiling"):
        a.write_correspondence_profile("spatial", "targets", output)
    report = a.inspect_correspondence_profile(output)
    assert report["status"] == "INCOMPLETE"
    assert report["resources"]["peak_rss_bytes"] > a._PROFILE_RSS_LIMIT_BYTES
    assert not calls and not (output / "certificates.json.gz").exists()


def test_profile_parent_rejects_success_without_receipt_artifacts(tmp_path, monkeypatch):
    inspector = _correspondence_inspector()
    monkeypatch.setattr(inspector.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0, '{}', ''))
    with pytest.raises(RuntimeError, match="without an owned run"):
        inspector.main(["--correspondence-profile", "raw", "--profile-targets", "targets",
                        "--profile-output", str(tmp_path / "missing")])


def _pose_source_agreement_fixture(tmp_path):
    import csv
    import hashlib

    import numpy as np
    import yaml

    from pferi import component_check_run, pose
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import POSE_SOURCE_MIDLINE_ALIASES
    from pferi.risk_preparation import _canonical_hash

    root = Path(__file__).resolve().parents[1]
    image_root = tmp_path / "images"
    crop_root = tmp_path / "crops"
    plan_folder = tmp_path / "plan"
    run_folder = tmp_path / "run"
    for folder in (image_root, crop_root, plan_folder, run_folder / "animalpose"):
        folder.mkdir(parents=True, exist_ok=True)
    (image_root / "lynx").mkdir()

    mask = np.zeros((20, 20), dtype=bool)
    mask[3:11, 2:8] = True
    flat = mask.ravel(order="F").astype(np.uint8)
    counts, value, run_length = [], 0, 0
    for pixel in flat:
        if int(pixel) == value:
            run_length += 1
        else:
            counts.append(run_length)
            value, run_length = int(pixel), 1
    counts.append(run_length)
    mask_text = json.dumps({"size": [20, 20], "counts": counts}, separators=(",", ":"))
    metadata_fields = [
        "source", "date", "encounter", "unique_name", "path", "relative_age", "coat_pattern",
        "location", "cell_code", "latitude", "longitude", "trap_id", "split-geo_aware",
        "split-time_open", "split-time_closed", "split-pose", "mask", "pose",
    ]
    rows, plan_images = [], []
    image_nodes, input_manifest = [], {}
    for index in range(6):
        image_id = f"image_{index}"
        relative_path = f"lynx/{image_id}.png"
        source_path = image_root / relative_path
        pixels = np.full((20, 20, 3), 20 + index, dtype=np.uint8)
        source_image = Image.fromarray(pixels, mode="RGB")
        source_image.save(source_path)
        crop = source_image.crop((2, 3, 8, 11))
        crop_path = crop_root / f"{image_id}.png"
        crop.save(crop_path)
        crop_pixels = np.asarray(crop)
        source_hash = sha256_file(source_path)
        crop_hash = hashlib.sha256(crop_pixels.tobytes()).hexdigest()
        source_binding = {
            "source_image_sha256": source_hash,
            "source_mask_rle_sha256": hashlib.sha256(mask_text.encode()).hexdigest(),
            "native_size": [20, 20], "bbox_xyxy_exclusive": [2, 3, 8, 11],
            "crop_rgb_sha256": crop_hash,
        }
        original_binding = {"path": str(crop_path.resolve()), "sha256": sha256_file(crop_path)}
        source_file_binding = {"path": str(source_path.resolve()), "sha256": source_hash}
        input_manifest.update({f"original:{index}": original_binding,
                               f"source:{index}": source_file_binding})
        plan_images.append({
            "image_id": image_id, "role": "FIT", "original": str(crop_path.resolve()),
            "native_size": [6, 8], "source_binding": source_binding,
        })

        if index in (0, 3, 4):
            source_pose = {
                "withers": [5, 5], "throat": [4, 6], "nose": [4, 7], "tailbase": [5, 6],
            }
            if index == 4:
                source_pose["tailbase"] = [9, 4]
            pose_text = json.dumps(source_pose)
            crop_names = [name for name in POSE_SOURCE_MIDLINE_ALIASES
                          if name in source_pose and (
                              2 <= source_pose[name][0] < 8 and 3 <= source_pose[name][1] < 11
                          )]
            pose_status, source_names, point_count = "ANNOTATED", list(source_pose), len(source_pose)
        else:
            source_pose, pose_text = None, ""
            crop_names, pose_status, source_names, point_count = [], "MISSING", None, None
        rows.append({
            "source": "SYNTHETIC", "date": "2026-01-01", "encounter": f"e{index}",
            "unique_name": f"lynx_{index}", "path": relative_path, "relative_age": "",
            "coat_pattern": "", "location": "", "cell_code": "", "latitude": "",
            "longitude": "", "trap_id": "", "split-geo_aware": "", "split-time_open": "",
            "split-time_closed": "", "split-pose": "test" if source_pose else "",
            "mask": mask_text, "pose": pose_text,
        })
        image_nodes.append({
            "image_id": image_id, "source_path": relative_path, "role": "FIT",
            "pose_status": pose_status, "source_names": source_names,
            "source_point_count": point_count, "source_binding": source_binding,
            "unambiguous_in_crop_midline_names": crop_names,
        })

    metadata_path = tmp_path / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata_fields)
        writer.writeheader()
        writer.writerows(rows)
    provider_copy = tmp_path / "provider.csv"
    provider_copy.write_bytes(metadata_path.read_bytes())
    config_path = tmp_path / "resources.yaml"
    config_path.write_text(yaml.safe_dump({"paths": {
        "metadata_csv": str(metadata_path), "image_root": str(image_root),
    }}), encoding="utf-8")

    plan = {
        "schema_version": component_check_run.VERSION,
        "pipeline_version": component_check_run.VERSION,
        "status": "PREPARED", "config": component_check_run.CONFIG,
        "config_sha256": _canonical_hash(component_check_run.CONFIG),
        "implementation_sha256": component_check_run._implementations(),
        "input_manifest": input_manifest,
        "input_manifest_sha256": _canonical_hash(input_manifest),
        "images": plan_images,
    }
    plan_path = plan_folder / "plan.json"
    plan_path.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")

    keypoint_indices = {name: index for index, name in enumerate(pose.ANIMALPOSE_KEYPOINT_NAMES)}
    array_values, raw_images = {}, []
    for image_index in range(6):
        for copy_index in range(2):
            record_index = 2 * image_index + copy_index
            keypoints = np.tile(np.asarray([[1.0, 1.0]], dtype=np.float32), (20, 1))
            scores = np.full(20, 0.5, dtype=np.float32)
            if copy_index == 0:
                keypoints[keypoint_indices["Nose"]] = [5.0, 8.0]
                if image_index == 0:
                    keypoints[keypoint_indices["Throat"]] = [-2.0, 99.0]
                    scores[keypoint_indices["Throat"]] = 0.001
            else:
                keypoints[:] = [1000.0, 1000.0]
                scores[:] = 0.0
            in_frame = ((keypoints[:, 0] >= 0) & (keypoints[:, 0] < 6)
                        & (keypoints[:, 1] >= 0) & (keypoints[:, 1] < 8))
            for field, value in (("keypoints", keypoints), ("scores", scores), ("in_frame", in_frame)):
                key = f"image_{record_index}_{field}"
                array_values[key] = value
            raw_images.append({
                "coordinate_frame": "DELIVERED_CROP_XY", "method_version": pose.POSE_METHOD_VERSION,
                "native_size": [6, 8], "keypoint_names": list(pose.ANIMALPOSE_KEYPOINT_NAMES),
                "keypoints": {"array_key": f"image_{record_index}_keypoints"},
                "scores": {"array_key": f"image_{record_index}_scores"},
                "in_frame": {"array_key": f"image_{record_index}_in_frame"},
            })
    raw_path = run_folder / "animalpose" / "raw.json"
    raw_path.write_text(json.dumps({
        "schema_version": component_check_run.VERSION, "backend": "animalpose", "images": raw_images,
    }, sort_keys=True), encoding="utf-8")
    arrays_path = run_folder / "animalpose" / "arrays.npz"
    np.savez(arrays_path, **array_values)
    run_inputs = {"plan": {"path": str(plan_path.resolve()), "sha256": sha256_file(plan_path)}}
    run = {
        "schema_version": component_check_run.VERSION,
        "pipeline_version": component_check_run.VERSION, "status": "COMPLETED",
        "active_backend": "animalpose", "completed_backends": ["xfeat", "animalpose"],
        "image_ids": [item["image_id"] for item in plan_images],
        "config": component_check_run.CONFIG,
        "config_sha256": _canonical_hash(component_check_run.CONFIG),
        "implementation_sha256": plan["implementation_sha256"],
        "input_manifest": run_inputs,
        "input_manifest_sha256": _canonical_hash(run_inputs),
        "artifacts_sha256": {
            "animalpose/raw.json": sha256_file(raw_path),
            "animalpose/arrays.npz": sha256_file(arrays_path),
        },
    }
    run_path = run_folder / "run.json"
    run_path.write_text(json.dumps(run, sort_keys=True), encoding="utf-8")

    lineage = {
        "initializer": "PRETRAINED_ANIMALPOSE", "manual_correction": "CVAT_IF_NEEDED",
        "validation": "SECOND_TEAM_KEYPOINT_REVIEW_REPORTED",
        "pointwise_correction_history": "UNAVAILABLE",
    }
    reference_inputs = {
        "metadata_csv": {"path": str(metadata_path.resolve()), "sha256": sha256_file(metadata_path)},
        "provider_download_csv": {"path": str(provider_copy.resolve()), "sha256": sha256_file(provider_copy)},
        "component_plan": {"path": str(plan_path.resolve()), "sha256": sha256_file(plan_path)},
        "component_run": {"path": str(run_path.resolve()), "sha256": sha256_file(run_path)},
        "saved_pose_records": {"path": str(raw_path.resolve()), "sha256": sha256_file(raw_path)},
        "historical_landmark_binding": {"path": str((tmp_path / "historical.json").resolve()), "sha256": ""},
        "crop_implementation": {"path": str((root / "src/pferi/data/review_materials.py").resolve()),
                                "sha256": sha256_file(root / "src/pferi/data/review_materials.py")},
        "model_keypoint_contract": {"path": str((root / "src/pferi/pose.py").resolve()),
                                   "sha256": sha256_file(root / "src/pferi/pose.py")},
    }
    historical = tmp_path / "historical.json"
    historical.write_text("{}", encoding="utf-8")
    reference_inputs["historical_landmark_binding"]["sha256"] = sha256_file(historical)
    reference = {
        "schema_version": "pferi.pose_reference_applicability.1",
        "status": "OPERATIONAL_FRAME_SUPPORTED_SEMANTIC_CROSSWALK_PARTIAL",
        "config": {
            "scope": "SIX_EXPOSED_FIT_SOURCE_REFERENCE_APPLICABILITY_ONLY",
            "coordinate_basis": "OFFICIAL_VIEWER_RAW_DECODED_RASTER_XY_BEFORE_CROP",
            "crop_transform": "crop_xy = source_xy - [bbox_left, bbox_top]",
            "unambiguous_midline_aliases": POSE_SOURCE_MIDLINE_ALIASES,
            "prediction_errors_computed": False, "new_model_execution_admitted": False,
            "new_annotation_admitted": False,
        },
        "semantic_crosswalk": {"unambiguous_midline_aliases": POSE_SOURCE_MIDLINE_ALIASES},
        "input_manifest": reference_inputs,
        "source_lineage": lineage, "images": image_nodes,
        "counts": {
            "images_checked": 6, "images_with_pose": 3,
            "in_crop_unambiguous_midline_reference_candidates": 11,
        },
    }
    reference["config_sha256"] = _canonical_hash(reference["config"])
    reference["input_manifest_sha256"] = _canonical_hash(reference_inputs)
    ledger_path = tmp_path / "sources.json"
    ledger_path.write_text(json.dumps({"ready_annotated_reference_lookup": {
        "component_pose_reference_check": reference,
    }}), encoding="utf-8")
    return {
        "config": config_path, "plan": plan_folder, "run": run_folder,
        "ledger": ledger_path, "arrays": arrays_path,
    }


def test_pose_source_agreement_uses_exact_names_original_records_and_keeps_unavailable(tmp_path, monkeypatch):
    from pferi import component_check_run, pose
    from pferi.data.review_answers import inspect_pose_source_agreement

    inputs = _pose_source_agreement_fixture(tmp_path)
    monkeypatch.setattr(pose, "load_animalpose", lambda *args, **kwargs: pytest.fail("model load"))
    monkeypatch.setattr(component_check_run, "component_worker", lambda *args, **kwargs: pytest.fail("inference"))
    report = inspect_pose_source_agreement(
        inputs["config"], inputs["plan"], inputs["run"], reference_ledger_path=inputs["ledger"],
    )
    assert report["counts"] == {
        "images_checked": 6, "annotated_images": 3, "missing_images": 3,
        "source_point_candidates": 12, "eligible_crop_residuals": 11, "support_units": 3,
    }
    first = report["images"][0]
    nose = next(point for point in first["point_candidates"]
                if point["source_annotation"]["name"] == "nose")
    assert nose["prediction_estimate"]["name"] == "Nose"
    assert nose["source_annotation"]["xy"] == [4, 7]
    assert nose["prediction_estimate"]["xy"] == [5.0, 8.0]
    assert nose["prediction_estimate"]["saved_record_index"] == 0
    assert nose["derived_estimate"]["error_vector_xy"] == [3.0, 4.0]
    assert nose["derived_estimate"]["error_norm_px"] == 5.0
    assert nose["derived_estimate"]["normalized_error"] == 0.5
    throat = next(point for point in first["point_candidates"]
                  if point["source_annotation"]["name"] == "throat")
    assert throat["prediction_estimate"]["score"] == pytest.approx(0.001)
    assert throat["prediction_estimate"]["in_frame"] is False
    assert throat["derived_estimate"]["error_norm_px"] is not None
    outcrop = next(point for point in report["images"][4]["point_candidates"]
                   if point["source_annotation"]["name"] == "tailbase")
    assert outcrop["status"] == "UNAVAILABLE_OUTSIDE_DELIVERED_CROP"
    assert outcrop["prediction_estimate"]["name"] == "TailBase"
    assert outcrop["derived_estimate"]["error_norm_px"] is None
    assert report["images"][1]["availability_status"] == "MISSING"
    assert report["images"][1]["point_candidates"] == []
    assert first["body_side"]["status"] == "UNKNOWN_NOT_ANNOTATED_BY_SOURCE"
    assert first["viewpoint"]["status"] == "UNKNOWN_NOT_ANNOTATED_BY_SOURCE"
    assert report["execution"] == {
        "model_loads": 0, "inference_calls": 0, "optimizer_steps": 0,
        "lp_calls": 0, "fits": 0, "new_annotations": 0,
    }


def test_pose_source_agreement_refuses_saved_array_drift(tmp_path):
    from pferi.data.review_answers import inspect_pose_source_agreement

    inputs = _pose_source_agreement_fixture(tmp_path)
    with inputs["arrays"].open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="raw/array artifacts changed"):
        inspect_pose_source_agreement(
            inputs["config"], inputs["plan"], inputs["run"], reference_ledger_path=inputs["ledger"],
        )


def test_pose_source_agreement_cli_bounds_worker_and_keeps_failure_receipt(tmp_path, monkeypatch, capsys):
    from pferi import component_check_run, risk_preparation
    from pferi.data.review_answers import POSE_SOURCE_AGREEMENT_SCHEMA

    inspector = _correspondence_inspector()
    monkeypatch.setattr(risk_preparation, "_git_commit", lambda root: "synthetic-commit")

    def fresh_output(path):
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise FileExistsError("output already exists")
        path.mkdir()
        (path / "worker").mkdir()
        return path

    monkeypatch.setattr(inspector, "_pose_source_fresh_output", fresh_output)
    output = tmp_path / "success"
    commands = []

    def success(command, folder, seconds, *, rss_limit, output_limit):
        commands.append(command)
        assert command[-1] == "--pose-source-agreement-worker"
        assert seconds == 60
        assert rss_limit == 512 * 1024**2
        assert output_limit == 1024**2
        assert Path(folder) == output / "worker"
        assert json.loads((output / "run.json").read_text())["status"] == "RUNNING"
        (Path(folder) / "stdout.log").write_text("worker started\n")
        (Path(folder) / "stderr.log").write_text("")
        (output / "report.json").write_text(json.dumps({
            "schema_version": POSE_SOURCE_AGREEMENT_SCHEMA, "status": "COMPLETED",
            "counts": {"images_checked": 6, "source_point_candidates": 12,
                       "eligible_crop_residuals": 11},
            "execution": {"model_loads": 0, "inference_calls": 0},
            "input_manifest": {"synthetic": {"sha256": "bound"}},
            "input_manifest_sha256": "bound",
        }))
        return {"elapsed_seconds": 0.1,
                "observed_group_plus_supervisor_peak_rss_bytes": 12345,
                "monitor_interval_seconds": 0.1}

    monkeypatch.setattr(component_check_run, "_bounded_process", success)
    args = ["--pose-source-agreement", "saved-run", "--pose-source-plan", "saved-plan",
            "--pose-source-output", str(output)]
    assert inspector.main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts"]["eligible_crop_residuals"] == 11
    assert "report_path" in summary and "images" not in summary
    assert Path(summary["report_path"]).is_file()
    assert json.loads((output / "run.json").read_text())["status"] == "COMPLETED"
    assert len(commands) == 1
    with pytest.raises(FileExistsError, match="output already exists"):
        inspector.main(args)

    timeout_output = tmp_path / "timeout"
    calls = []

    def timeout(command, folder, seconds, *, rss_limit, output_limit):
        calls.append(command)
        (Path(folder) / "stdout.log").write_text("worker began\n")
        (Path(folder) / "stderr.log").write_text("stopped\n")
        raise TimeoutError("synthetic 60 second stop")

    monkeypatch.setattr(component_check_run, "_bounded_process", timeout)
    timeout_args = ["--pose-source-agreement", "saved-run", "--pose-source-plan", "saved-plan",
                    "--pose-source-output", str(timeout_output)]
    assert inspector.main(timeout_args) == 124
    failure = json.loads((timeout_output / "run.json").read_text())
    assert failure["status"] == "INCOMPLETE"
    assert failure["error"]["type"] == "TimeoutError"
    assert (timeout_output / "worker" / "stdout.log").read_text() == "worker began\n"
    assert (timeout_output / "worker" / "stderr.log").read_text() == "stopped\n"
    assert len(calls) == 1

    interrupt_output = tmp_path / "interrupt"

    def interrupted(command, folder, seconds, *, rss_limit, output_limit):
        (Path(folder) / "stdout.log").write_text("worker interrupted\n")
        (Path(folder) / "stderr.log").write_text("")
        raise KeyboardInterrupt

    monkeypatch.setattr(component_check_run, "_bounded_process", interrupted)
    interrupt_args = ["--pose-source-agreement", "saved-run", "--pose-source-plan", "saved-plan",
                      "--pose-source-output", str(interrupt_output)]
    assert inspector.main(interrupt_args) == 130
    interrupted_run = json.loads((interrupt_output / "run.json").read_text())
    assert interrupted_run["status"] == "INCOMPLETE"
    assert interrupted_run["failure_stage"] == "supervised_worker_interrupted"
    assert (interrupt_output / "worker" / "stdout.log").read_text() == "worker interrupted\n"


def test_pose_source_agreement_cli_completes_only_the_recorded_contract_failure(
        tmp_path, monkeypatch, capsys):
    import hashlib

    from pferi import component_check_run, risk_preparation
    from pferi.data.core import sha256_file
    from pferi.data.review_answers import (
        POSE_SOURCE_AGREEMENT_SCHEMA, POSE_SOURCE_IMPLEMENTATION_FILES, POSE_SOURCE_LIMITS,
    )

    inspector = _correspondence_inspector()
    inputs = _pose_source_agreement_fixture(tmp_path)
    monkeypatch.setattr(risk_preparation, "_git_commit", lambda root: "completion-commit")
    monkeypatch.setattr(inspector, "_pose_source_output_path", lambda path: Path(path).absolute())
    implementation = {
        name: sha256_file(Path(inspector.__file__).resolve().parents[1] / name)
        for name in POSE_SOURCE_IMPLEMENTATION_FILES
    }
    known_failure = "ValueError: approved in-crop midline candidate set changed: 00092_lynx_176"

    def failed_output(folder, *, candidate_failure=known_failure, request_inputs=None):
        folder.mkdir()
        (folder / "worker").mkdir()
        request_inputs = request_inputs or {
            "run": str(inputs["run"].resolve()),
            "plan": str(inputs["plan"].resolve()),
            "config": str(inputs["config"].resolve()),
        }
        (folder / "worker" / "stdout.log").write_bytes(b"old worker stdout\n")
        (folder / "worker" / "stderr.log").write_bytes(
            ("Traceback (most recent call last):\n" + candidate_failure + "\n").encode()
        )
        receipt = {
            "schema_version": POSE_SOURCE_AGREEMENT_SCHEMA,
            "pipeline_version": POSE_SOURCE_AGREEMENT_SCHEMA,
            "status": "FAILED", "stage": "saved_pose_source_agreement",
            "failure_stage": "supervised_worker",
            "output_directory": str(folder.resolve()), "supervisor_pid": 7001,
            "requested_inputs": request_inputs,
            "resource_limits": POSE_SOURCE_LIMITS,
            "child_wall_seconds": 12.75,
            "error": {
                "type": "RuntimeError",
                "message": f"component worker exited 1; see {folder / 'worker' / 'stderr.log'}",
            },
        }
        (folder / "run.json").write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        return receipt

    output = tmp_path / "failed"
    original_receipt = failed_output(output)
    original_bytes = {
        relative: (output / relative).read_bytes()
        for relative in ("run.json", "worker/stdout.log", "worker/stderr.log")
    }
    original_hashes = {name: hashlib.sha256(value).hexdigest() for name, value in original_bytes.items()}
    args = [
        "--config", str(inputs["config"]), "--pose-source-agreement", str(inputs["run"]),
        "--pose-source-plan", str(inputs["plan"]), "--pose-source-output", str(output),
        "--complete-pose-source-agreement",
    ]
    calls = []

    def complete(command, folder, seconds, *, rss_limit, output_limit):
        calls.append(command)
        assert "--complete-pose-source-agreement" in command
        assert command[-1] == "--pose-source-agreement-worker"
        assert seconds == pytest.approx(47.25)
        assert rss_limit == 512 * 1024**2
        assert output_limit == 1024**2
        assert Path(folder) == output / "worker_contract"
        receipt = json.loads((output / "run.json").read_text())
        assert receipt["status"] == "RUNNING"
        assert receipt["supervisor_pid"] != original_receipt["supervisor_pid"]
        assert receipt["initial_attempt"]["receipt"] == original_receipt
        assert receipt["initial_attempt"]["receipt_sha256"] == original_hashes["run.json"]
        assert receipt["initial_attempt"]["worker_logs"]["stdout"]["sha256"] == original_hashes[
            "worker/stdout.log"
        ]
        assert receipt["completion"]["implementation_sha256"] == implementation
        assert "ORIGINAL_WALL_CLOCK_WINDOW_DID_NOT_CONTINUE" in receipt["completion"]["budget_scope"]
        assert receipt["completion"]["repair"].startswith("USE_APPROVED_REFERENCE_FIELD_")
        Path(folder, "stdout.log").write_text("completion worker stdout\n")
        Path(folder, "stderr.log").write_text("")
        (output / "report.json").write_text(json.dumps({
            "schema_version": POSE_SOURCE_AGREEMENT_SCHEMA, "status": "COMPLETED",
            "scientific_status": "DESCRIPTIVE_SAVED_OUTPUT_AGREEMENT_ONLY",
            "counts": {"images_checked": 6, "source_point_candidates": 12,
                       "eligible_crop_residuals": 11},
            "execution": {"model_loads": 0, "inference_calls": 0, "optimizer_steps": 0,
                          "lp_calls": 0, "fits": 0, "new_annotations": 0},
            "input_manifest": {"synthetic": {"sha256": "bound"}},
            "input_manifest_sha256": "bound",
            "calculation_implementation_sha256": implementation,
        }))
        return {"elapsed_seconds": 7.25,
                "observed_group_plus_supervisor_peak_rss_bytes": 12345,
                "monitor_interval_seconds": 0.1}

    monkeypatch.setattr(component_check_run, "_bounded_process", complete)
    assert inspector.main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    receipt = json.loads((output / "run.json").read_text())
    assert summary["counts"]["eligible_crop_residuals"] == 11
    assert summary["initial_failure"]["error"] == original_receipt["error"]
    assert summary["completion"]["cumulative_child_wall_seconds"] == pytest.approx(20.0)
    assert receipt["status"] == "COMPLETED"
    assert receipt["completion"]["child_wall_seconds_granted"] == pytest.approx(47.25)
    assert receipt["completion"]["cumulative_child_wall_seconds"] == pytest.approx(20.0)
    assert receipt["child_wall_seconds"] == pytest.approx(20.0)
    assert receipt["calculation_summary"]["counts"]["eligible_crop_residuals"] == 11
    assert "error" not in receipt
    assert len(calls) == 1
    for relative, content in original_bytes.items():
        if relative == "run.json":
            continue
        assert (output / relative).read_bytes() == content
    with pytest.raises(ValueError, match="original failed output"):
        inspector.main(args)
    assert len(calls) == 1

    mismatch_output = tmp_path / "request_mismatch"
    failed_output(mismatch_output)
    mismatch_args = args.copy()
    mismatch_args[mismatch_args.index(str(output))] = str(mismatch_output)
    mismatch_args[mismatch_args.index(str(inputs["run"]))] = str(inputs["run"] / "different-run")
    with pytest.raises(ValueError, match="original supervised failure request"):
        inspector.main(mismatch_args)
    assert len(calls) == 1

    failure_output = tmp_path / "different_failure"
    failed_output(failure_output, candidate_failure="ValueError: some other source failure")
    failure_args = args.copy()
    failure_args[failure_args.index(str(output))] = str(failure_output)
    with pytest.raises(ValueError, match="source-schema contract failure"):
        inspector.main(failure_args)
    assert len(calls) == 1

    failed_completion_output = tmp_path / "failed_completion"
    failed_initial = failed_output(failed_completion_output)
    from types import SimpleNamespace

    worker_clock = iter((100.0, 150.0))
    monkeypatch.setattr(inspector, "time", SimpleNamespace(monotonic=lambda: next(worker_clock)))

    def failed_completion(command, folder, seconds, *, rss_limit, output_limit):
        Path(folder, "stdout.log").write_text("completion began\n")
        Path(folder, "stderr.log").write_text("completion failed\n")
        raise TimeoutError("synthetic late worker observation")

    monkeypatch.setattr(component_check_run, "_bounded_process", failed_completion)
    failed_completion_args = args.copy()
    failed_completion_args[failed_completion_args.index(str(output))] = str(failed_completion_output)
    assert inspector.main(failed_completion_args) == 124
    failed_completion_receipt = json.loads((failed_completion_output / "run.json").read_text())
    assert failed_completion_receipt["status"] == "INCOMPLETE"
    assert failed_completion_receipt["initial_attempt"]["receipt"] == failed_initial
    assert failed_completion_receipt["completion"]["status"] == "INCOMPLETE"
    assert failed_completion_receipt["completion"]["child_wall_seconds"] == 50.0
    assert failed_completion_receipt["completion"]["cumulative_child_wall_seconds"] == 62.75
    assert failed_completion_receipt["child_wall_seconds"] == 62.75
    assert (failed_completion_output / "worker" / "stderr.log").read_text() == (
        "Traceback (most recent call last):\n" + known_failure + "\n"
    )
    assert (failed_completion_output / "worker_contract" / "stderr.log").read_text() == (
        "completion failed\n"
    )
    with pytest.raises(ValueError, match="original failed output"):
        inspector.main(failed_completion_args)
