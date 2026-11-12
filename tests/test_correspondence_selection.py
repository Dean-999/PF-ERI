import copy
import json

import pytest

from pferi.data import correspondence_training as preparation
from pferi.data.core import sha256_file
from pferi.data.saved_point_comparison import digest


class NoTargetAccess(dict):
    def __getitem__(self, key):
        pytest.fail(f"selection accessed target data: {key}")


class RoleOnly(dict):
    def __getitem__(self, key):
        if key != "role":
            pytest.fail(f"selection accessed non-role TUNE data: {key}")
        return super().__getitem__(key)


def _native_capacity_fixture():
    images, provider = [], {}
    # A half-open foreground box [2, 1, 8, 7] in an 8-by-10 native frame.
    mask = json.dumps({"size": [8, 10], "counts": [17, 6, 2, 6, 2, 6, 2, 6, 2, 6, 2, 6, 17]})
    for index in range(2):
        key = f"source/image_{index}.jpg"
        images.append({"source_path": key, "image_id": f"image_{index}", "status": "VALID",
                       "group_id": f"g{index}", "source": "source", "individual_id": str(index),
                       "encounter_id": str(index), "native_size": [10, 8]})
        pose = {"nose": [2, 1] if index == 0 else [0, 1], "throat": [4, 2],
                "withers": [4, 3], "tailbase": [7, 6]}
        provider[key] = {"source": "source", "unique_name": str(index), "encounter": str(index),
                         "pose": json.dumps(pose), "mask": mask}
    return images, provider, {"g0": "FIT", "g1": "FIT"}


def test_backbone_capacity_separates_native_points_from_crop_support():
    images, provider, roles = _native_capacity_fixture()
    before = copy.deepcopy(provider)

    result = preparation.backbone_reference_inventory(images, provider, roles)

    assert result["frame_images"] == result["frame_groups"] == 2
    assert result["by_source"]["source"]["native_four_anchor_images"] == 2
    assert result["by_source"]["source"]["crop_four_anchor_images"] == 1
    assert result["crop_train_name_images"] == result["crop_train_name_groups"] == 1
    assert result["images"][0]["bbox_xyxy_exclusive"] == [2, 1, 8, 7]
    assert result["images"][0]["source_points_crop"]["nose"] == [0, 0]
    assert "nose" not in result["images"][1]["source_points_crop"]
    assert provider == before


def test_backbone_capacity_excludes_points_on_the_exclusive_box_and_frame_edges():
    images, provider, roles = _native_capacity_fixture()
    pose = {"nose": [8, 1], "throat": [4, 7], "withers": [10, 3], "tailbase": [7, 6]}
    provider[images[0]["source_path"]]["pose"] = json.dumps(pose)

    row = preparation.backbone_reference_inventory(images, provider, roles)["images"][0]

    assert set(row["source_points_native"]) == {"nose", "throat", "tailbase"}
    assert set(row["source_points_crop"]) == {"tailbase"}
    assert not row["crop_train_names_available"]


def test_backbone_capacity_keeps_missing_source_points_unavailable():
    images, provider, roles = _native_capacity_fixture()
    provider[images[0]["source_path"]]["pose"] = "{}"

    result = preparation.backbone_reference_inventory(images, provider, roles)

    assert result["source_pose_images"] == 1
    assert result["crop_train_name_images"] == 0
    assert result["by_source"]["source"]["images"] == 2


@pytest.mark.parametrize("defect", ["tune", "duplicate", "nonfinite", "mask_size"])
def test_backbone_capacity_rejects_role_or_source_binding_defects(defect):
    images, provider, roles = _native_capacity_fixture()
    if defect == "tune":
        roles["g0"] = "TUNE"
    elif defect == "duplicate":
        images.append(images[0])
    elif defect == "nonfinite":
        provider[images[0]["source_path"]]["pose"] = json.dumps({"nose": [float("nan"), 1]})
    else:
        provider[images[0]["source_path"]]["mask"] = json.dumps({"size": [1, 1], "counts": [0, 1]})

    with pytest.raises(ValueError):
        preparation.backbone_reference_inventory(images, provider, roles)


def test_backbone_capacity_preparation_binds_inputs_and_rejects_changed_source(tmp_path, monkeypatch):
    import csv

    images, provider, roles = _native_capacity_fixture()
    census_path = tmp_path / "outputs/m2/mask_census/report.json"
    role_path = tmp_path / "outputs/m2/risk_preparation/scores/plan.json"
    source_path = tmp_path / "provider.csv"
    role_path.parent.mkdir(parents=True)
    role_path.write_text(json.dumps({"group_roles": roles}))
    with source_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "source", "unique_name", "encounter", "pose", "mask"])
        writer.writeheader()
        writer.writerows({"path": key, **row} for key, row in provider.items())
    inputs = {str(source_path): sha256_file(source_path), str(role_path): sha256_file(role_path)}
    census_path.parent.mkdir(parents=True)
    census_path.write_text(json.dumps({"status": "NO_LEADS", "failed_images": 0,
                                      "attempted_images": 2, "planned_images": 2,
                                      "fit_groups": 2, "inputs": inputs, "images": images}))
    decoder = tmp_path / "src/pferi/mask_qa/qa.py"
    decoder.parent.mkdir(parents=True)
    decoder.write_text("# Synthetic implementation binding.\n")
    monkeypatch.setattr(preparation, "ROOT", tmp_path)
    monkeypatch.setattr(preparation, "code_bindings", lambda _condition: {})

    result = preparation.prepare_backbone_capacity()

    assert result["crop_train_name_images"] == 1
    assert result["input_manifest"][str(source_path)] == inputs[str(source_path)]
    assert result["pair_allocations"] == result["model_calls"] == result["fit_calls"] == 0
    with source_path.open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="binding"):
        preparation.prepare_backbone_capacity()


def _backbone_frame_fixture():
    base = preparation.backbone_reference_inventory(*_native_capacity_fixture())["images"][0]
    rows = []
    for source in ("foe_carpaths", "snpa"):
        for group in range(6):
            for encounter in range(2):
                name = f"{source}_{group}_{encounter}"
                rows.append({**copy.deepcopy(base), "image_id": name,
                             "source_path": f"{source}/{name}.jpg", "source": source,
                             "individual_id": f"{group}", "group_id": f"{source}_g{group}",
                             "encounter_id": f"{encounter}"})
    return rows


def test_backbone_selection_caps_encounters_without_replacing_missing_points():
    rows = _backbone_frame_fixture()
    duplicate = {**copy.deepcopy(rows[0]), "image_id": "second_frame",
                 "source_path": "zz/second_frame.jpg"}
    missing = {**copy.deepcopy(rows[0]), "image_id": "missing", "source_path": "aa/missing.jpg",
               "encounter_id": "extra", "crop_four_anchors": False}

    selected = preparation.select_backbone_images([*rows, duplicate, missing], 1)

    assert len(selected) == 12
    assert {r["group_id"] for r in selected.values()} == {r["group_id"] for r in rows}
    assert "second_frame" not in selected and "missing" not in selected
    assert all(r["encounter_id"] == "0" for r in selected.values())


def test_backbone_selection_keeps_one_photo_per_encounter_below_the_group_cap():
    rows = _backbone_frame_fixture()
    repeats = [{**copy.deepcopy(row), "image_id": f"{row['image_id']}_repeat",
                "source_path": f"{row['source_path'][:-4]}_repeat.jpg"} for row in rows]

    selected = preparation.select_backbone_images([*rows, *repeats], 4)

    assert set(selected) == {row["image_id"] for row in rows}
    encounters = [(r["group_id"], r["encounter_id"]) for r in selected.values()]
    assert len(encounters) == len(set(encounters)) == 24


def test_backbone_pair_graph_and_folds_preserve_source_group_and_coordinate_contracts():
    images = preparation.select_backbone_images(_backbone_frame_fixture(), 4)

    assignment, folds = preparation.backbone_folds(images)

    assert len(assignment) == 12 and len(folds) == 3
    all_validation_images = []
    for fold in folds:
        assert not set(fold["train_groups"]) & set(fold["validation_groups"])
        train_images = {i for p in fold["train_pairs"] for i in p["image_ids"]}
        val_images = {i for p in fold["validation_pairs"] for i in p["image_ids"]}
        assert not train_images & val_images
        all_validation_images.extend(val_images)
        for key, role in (("train_pairs", "FIT"), ("validation_pairs", "FIT_VALIDATION")):
            pairs = fold[key]
            assert len({tuple(p["image_ids"]) for p in pairs}) == len(pairs)
            for pair in pairs:
                assert pair["role"] == role and pair["groups"][0] != pair["groups"][1]
                assert all(images[i]["source"] == pair["source"] for i in pair["image_ids"])
                assert pair["tokens"]["nose"] == [0, 0]
                assert pair["reference_xy"]["nose"] == [[0.0, 0.0], [0.0, 0.0]]
    assert len(all_validation_images) == len(set(all_validation_images)) == len(images)


def _topology_rows(groups):
    rows = {}
    for group, images in groups.items():
        for image in images:
            rows[image] = {"source": "source", "group_id": group, "bbox_xyxy_exclusive": [0, 0, 32, 32],
                           "crop_size": [32, 32],
                           "source_points_native": {name: [1, 1] for name in preparation.LANDMARKS}}
    return rows


def test_backbone_pair_cycle_links_next_group_cycles_partners_and_deduplicates():
    two = preparation.backbone_pairs(_topology_rows({"g0": ["a", "b"], "g1": ["c"]}), "FIT", "t")
    assert [pair["image_ids"] for pair in two] == [["a", "c"], ["b", "c"]]

    three = preparation.backbone_pairs(
        _topology_rows({"g1": ["c", "d"], "g0": ["a", "b"], "g2": ["e"]}), "FIT", "t")
    assert sorted(pair["image_ids"] for pair in three) == [
        ["a", "c"], ["a", "e"], ["b", "d"], ["c", "e"], ["d", "e"]]
    assert all(pair["groups"][0] != pair["groups"][1] for pair in three)


def test_backbone_folds_assign_sorted_groups_modulo_three():
    rows = _topology_rows({f"g{index}": [f"i{index}"] for index in (5, 0, 3, 1, 4, 2)})
    assignment, folds = preparation.backbone_folds(rows)
    assert assignment == {"g0": 0, "g1": 1, "g2": 2, "g3": 0, "g4": 1, "g5": 2}
    assert [fold["validation_groups"] for fold in folds] == [["g0", "g3"], ["g1", "g4"], ["g2", "g5"]]


def test_backbone_folds_stop_when_a_source_has_too_few_groups():
    rows = [r for r in _backbone_frame_fixture() if r["group_id"].endswith("g0")]

    with pytest.raises(ValueError):
        preparation.backbone_folds(preparation.select_backbone_images(rows, 4))


def test_backbone_plan_prepare_reconstruct_and_target_tamper(tmp_path, monkeypatch):
    from pferi import spatial_interface

    rows = _backbone_frame_fixture()
    capacity = {"images": rows, "frame_images": len(rows), "frame_groups": 12,
                "by_source": {}, "crop_train_name_images": len(rows), "crop_train_name_groups": 12}
    source_plan_path = tmp_path / "outputs/m2/risk_preparation/scores/plan.json"
    source_plan_path.parent.mkdir(parents=True)
    image_root = tmp_path / "images"
    for row in rows:
        p = image_root / row["source_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"source-file-binding-only-no-photograph")
    source_plan_path.write_text(json.dumps({"image_root": str(image_root), "model_cache": "fixture"}))
    capacity["input_manifest"] = {str(source_plan_path): sha256_file(source_plan_path)}
    config_path, weights_path = tmp_path / "config.json", tmp_path / "weights.safetensors"
    config_path.write_text("{}")
    weights_path.write_bytes(b"weight-file-binding-only-no-model")
    spec = {"cache_dir": "fixture", "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
            "weights": {"path": str(weights_path), "sha256": sha256_file(weights_path)}}
    cache_plan = tmp_path / "outputs/m2/spatial_risk/cache/plan.json"
    cache_plan.parent.mkdir(parents=True)
    cache_plan.write_text(json.dumps({"model_spec": spec}))
    original_plan = tmp_path / "outputs/m2/correspondence_learning/plan.json"
    original_plan.parent.mkdir(parents=True)
    original_plan.write_text(json.dumps({"input_manifest": {str(cache_plan): sha256_file(cache_plan)}}))
    monkeypatch.setattr(preparation, "ROOT", tmp_path)
    monkeypatch.setattr(preparation, "ORIGINAL_PLAN_SHA256", sha256_file(original_plan))
    monkeypatch.setattr(preparation, "prepare_backbone_capacity", lambda: copy.deepcopy(capacity))
    monkeypatch.setattr(preparation, "code_bindings", lambda _condition: {})
    monkeypatch.setattr(spatial_interface, "_local_model_spec", lambda _cache: spec)

    plan = preparation.prepare_payload("backbone")
    path = tmp_path / "plan.json"
    preparation.write_json(path, plan)
    assert preparation.validate_plan(path, reconstruct=True) == plan
    assert len(plan["images"]) == 24 and len(plan["input_manifest"]) == 29
    assert all(plan[k] == 0 for k in ("model_calls", "fit_calls", "feature_extraction_calls", "assessor_calls"))
    changed = copy.deepcopy(plan)
    changed["images"][next(iter(changed["images"]))]["source_points_native"]["nose"][0] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="references"):
        preparation.validate_plan(path)
    spec["weights"]["sha256"] = "different-pretrained-base"
    with pytest.raises(ValueError, match="base assets"):
        preparation.prepare_payload("backbone")


def small_pairs(*, guarded=False):
    pairs = []
    for source in ("foe_carpaths", "snpa"):
        for index in range(3):
            group = f"{source}_group_{index}"
            pairs.append({
                "pair_id": f"{source}_{index}",
                "role": "FIT",
                "source": source,
                "image_ids": [f"{source}_image_{index}_a", f"{source}_image_{index}_b"],
                "groups": [group, group],
                "tokens": NoTargetAccess() if guarded else {},
            })
    pairs.append(RoleOnly(role="TUNE") if guarded else {"pair_id": "tune", "role": "TUNE"})
    return pairs


def test_selection_folds_use_only_fit_groups_and_keep_partitions_disjoint():
    pairs = small_pairs(guarded=True)

    folds = preparation.build_selection_folds(pairs)

    fit_ids = {pair["pair_id"] for pair in pairs if pair["role"] == "FIT"}
    assert len(folds) == 3
    for number, fold in enumerate(folds):
        assert fold["fold"] == number
        assert set(fold["train_pair_ids"] + fold["validation_pair_ids"] + fold["excluded_pair_ids"]) == fit_ids
        assert len(fold["train_pair_ids"]) == 4
        assert len(fold["validation_pair_ids"]) == 2
        assert fold["excluded_pair_ids"] == []
        assert fold["counts"] == {"train_pairs": 4, "validation_pairs": 2, "excluded_pairs": 0}
        assert set(fold["train_groups"]).isdisjoint(fold["validation_groups"])
        assert set(fold["train_image_ids"]).isdisjoint(fold["validation_image_ids"])
        assert all(values["train_pairs"] > 0 and values["validation_pairs"] > 0
                   for values in fold["pair_counts_by_source"].values())
    assert {pair_id for fold in folds for pair_id in fold["validation_pair_ids"]} == fit_ids
    assert all("tune" not in pair_id.lower() for fold in folds
               for name in ("train_pair_ids", "validation_pair_ids", "excluded_pair_ids")
               for pair_id in fold[name])


def test_selection_rejects_missing_source_and_inconsistent_image_groups():
    with pytest.raises(ValueError, match="both supported sources"):
        preparation.build_selection_folds(small_pairs()[:-4])

    pairs = small_pairs()
    pairs[1]["image_ids"][0] = pairs[0]["image_ids"][0]
    pairs[1]["groups"][0] = "different_group"
    with pytest.raises(ValueError, match="overlap inconsistently"):
        preparation.build_selection_folds(pairs)


def test_selection_rejects_a_source_without_each_fold_support():
    pairs = small_pairs()
    pairs = [pairs[0], *pairs[3:]]

    with pytest.raises(ValueError, match="nonempty training and validation pairs in every fold"):
        preparation.build_selection_folds(pairs)


def test_preservation_config_keeps_original_defaults_independent(monkeypatch):
    old_config = copy.deepcopy(preparation.CONFIG)
    expected = {"prepared": "original"}
    monkeypatch.setattr(preparation, "_prepare_original_payload", lambda: expected)

    assert preparation.prepare_payload() is expected
    assert preparation.prepare_payload("original") is expected
    assert preparation.CONFIG == old_config
    assert preparation.FILES == preparation.PRESERVATION_FILES[:len(preparation.FILES)]
    assert preparation.code_bindings() == preparation.code_bindings("original")
    assert preparation.PRESERVATION_CONFIG["condition"] == "preservation"
    assert preparation.PRESERVATION_CONFIG["coefficients"] == [0, 1, 10]
    assert preparation.PRESERVATION_CONFIG["selection_seed"] == 20261107
    assert preparation.PRESERVATION_CONFIG["selection_folds"] == 3
    assert preparation.PRESERVATION_CONFIG["selection_fit_max_seconds"] == 240
    assert preparation.PRESERVATION_CONFIG["final_fit_max_seconds"] == 300
    assert preparation.PRESERVATION_CONFIG["epochs"] == 10
    assert preparation.PRESERVATION_CONFIG["temperature"] == 0.07
    assert preparation.PRESERVATION_CONFIG["device"] == "cpu"
    assert preparation.PRESERVATION_CONFIG["dtype"] == "float64"
    assert preparation.PRESERVATION_CONFIG["threads"] == 1
    assert preparation.PRESERVATION_CONFIG["comparison_arms"] == [
        "raw", "linear", "unregularized_linear", "unregularized_bottleneck",
    ]
    assert preparation.PRESERVATION_CONFIG["seeds"] is not preparation.CONFIG["seeds"]


def _preservation_fixture(tmp_path, monkeypatch):
    source_path = tmp_path / "source.json"
    source_path.write_text('{"source": true}\n')
    original_plan_path = tmp_path / "original_plan.json"
    original_plan_path.write_text('{"original": true}\n')
    run_folder = tmp_path / "original_run"
    run_folder.mkdir()
    run_path = run_folder / "run.json"
    run_path.write_text('{"run": true}\n')
    report_path = run_folder / "report.json"
    report_path.write_text('{"report": true}\n')
    artifact_path = run_folder / "baseline.json"
    artifact_path.write_text('{"artifact": true}\n')
    archive_path = tmp_path / "implementation.zip"
    archive_path.write_bytes(b"fixture archive")
    inputs = {
        str(source_path): sha256_file(source_path),
        str(original_plan_path): sha256_file(original_plan_path),
        str(run_path): sha256_file(run_path),
        str(report_path): sha256_file(report_path),
        str(artifact_path): sha256_file(artifact_path),
        str(archive_path): sha256_file(archive_path),
    }
    pairs = small_pairs()
    fit_groups = sorted({group for pair in pairs if pair["role"] == "FIT" for group in pair["groups"]})
    plan = {
        "schema_version": "pferi.correspondence_learning_plan.1",
        "status": "PREPARED",
        "config": preparation.CONFIG,
        "config_sha256": digest(preparation.CONFIG),
        "input_manifest": {str(source_path): inputs[str(source_path)]},
        "input_manifest_sha256": digest({str(source_path): inputs[str(source_path)]}),
        "references_sha256": digest(pairs),
        "pairs": pairs,
        "pair_counts": {"FIT": 6, "TUNE": 1},
        "raw_cache": str(tmp_path / "cache.npz"),
        "raw_image_ids": ["a", "b"],
        "endpoint_groups": {"FIT": fit_groups, "TUNE": ["tune_group"]},
        "conflicting_train_query_count": {"FIT": 0, "TUNE": 0},
        "producer_kind": "SYNTHETIC_FIXTURE",
        "synthetic_fixture": True,
    }
    plan["input_manifest_sha256"] = digest(plan["input_manifest"])
    source = {
        "plan": plan,
        "input_manifest": inputs,
        "original_plan_path": str(original_plan_path),
        "original_plan_sha256": sha256_file(original_plan_path),
        "original_run_folder": str(run_folder),
        "original_run_sha256": sha256_file(run_path),
        "original_report_path": str(report_path),
        "original_report_sha256": sha256_file(report_path),
        "original_run_artifacts_sha256": {"baseline.json": sha256_file(artifact_path)},
        "implementation_archive": str(archive_path),
        "implementation_archive_sha256": sha256_file(archive_path),
    }
    monkeypatch.setattr(preparation, "_preservation_sources", lambda: source)
    folds = preparation.build_selection_folds(pairs)
    preservation_plan = {
        "schema_version": "pferi.correspondence_preservation_plan.1",
        "pipeline_version": "correspondence_preservation_1",
        "status": "PREPARED",
        "git_commit": "fixture",
        "config": preparation.PRESERVATION_CONFIG,
        "config_sha256": digest(preparation.PRESERVATION_CONFIG),
        "input_manifest": inputs,
        "input_manifest_sha256": digest(inputs),
        "implementation_sha256": preparation.code_bindings("preservation"),
        "pairs": pairs,
        "references_sha256": digest(pairs),
        "folds": folds,
        "selection_folds_sha256": digest(folds),
        "raw_cache": plan["raw_cache"],
        "raw_image_ids": plan["raw_image_ids"],
        "endpoint_groups": plan["endpoint_groups"],
        "conflicting_train_query_count": plan["conflicting_train_query_count"],
        "pair_counts": plan["pair_counts"],
        "producer_kind": plan["producer_kind"],
        "synthetic_fixture": plan["synthetic_fixture"],
        "original_input_manifest_sha256": plan["input_manifest_sha256"],
        **{key: source[key] for key in (
            "original_plan_path", "original_plan_sha256", "original_run_folder", "original_run_sha256",
            "original_report_path", "original_report_sha256", "original_run_artifacts_sha256",
            "implementation_archive", "implementation_archive_sha256",
        )},
        "model_calls": 0,
        "feature_extraction_calls": 0,
        "fit_calls": 0,
        "assessor_calls": 0,
    }
    output = tmp_path / "preservation" / "plan.json"
    preparation.write_json(output, preservation_plan)
    return output, preservation_plan, source_path, artifact_path


def test_preservation_plan_validation_uses_temporary_bound_sources(tmp_path, monkeypatch):
    path, plan, _, _ = _preservation_fixture(tmp_path, monkeypatch)

    validated = preparation.validate_plan(path)

    assert validated == plan
    assert validated["model_calls"] == validated["feature_extraction_calls"] == 0
    assert validated["fit_calls"] == validated["assessor_calls"] == 0
    assert preparation.provenance(validated)["config"] == preparation.PRESERVATION_CONFIG


@pytest.mark.parametrize("tamper", ["source", "artifact", "config", "fold", "original_binding"])
def test_preservation_validation_rejects_tampering(tmp_path, monkeypatch, tamper):
    path, plan, source_path, artifact_path = _preservation_fixture(tmp_path, monkeypatch)
    if tamper == "source":
        source_path.write_text('{"source": false}\n')
        message = "preservation input changed"
    elif tamper == "artifact":
        artifact_path.write_text('{"artifact": false}\n')
        message = "preservation input changed"
    elif tamper == "config":
        plan["config"] = {**plan["config"], "selection_seed": 7}
        plan["config_sha256"] = digest(plan["config"])
        message = "preservation plan configuration"
    elif tamper == "fold":
        plan["folds"][0]["excluded_pair_ids"].append("invented")
        plan["selection_folds_sha256"] = digest(plan["folds"])
        message = "pairs or FIT-only selection folds"
    else:
        plan["original_plan_sha256"] = "0" * 64
        message = "frozen source bindings"
    path.write_text(json.dumps(plan))

    with pytest.raises(ValueError, match=message):
        preparation.validate_plan(path)


def test_immutable_writer_does_not_replace_preservation_plan(tmp_path):
    path = tmp_path / "preservation" / "plan.json"
    preparation.write_json(path, {"status": "PREPARED"})
    before = path.read_bytes()

    with pytest.raises(FileExistsError):
        preparation.write_json(path, {"status": "REPLACED"})

    assert path.read_bytes() == before
