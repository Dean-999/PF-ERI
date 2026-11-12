import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from pferi.data.processing import (
    build_processing_ledger, load_processing_features, regenerate_processing_report, write_processing_ledger,
)
from pferi.data.review_materials import _crop_image
from test_feature_cache import _retrieval_cache, _legacy_probe_cache
from test_review_materials import _fixture


def _resources(tmp_path):
    config, _, rows, image_root, metadata, exposure = _fixture(tmp_path / "resources")
    cache_folder = tmp_path / "cache"
    ids = [Path(row["path"]).stem for row in rows[:2]]
    manifest, results = _retrieval_cache(cache_folder, image_ids=ids)
    for record, row in zip(manifest["images"], rows[:2]):
        binding, pixels = _crop_image(image_root / row["path"], row["mask"])
        target = cache_folder / record["crop_path"]
        Image.fromarray(pixels).save(target)
        record.update({
            "source_path": row["path"], "individual_id": row["unique_name"],
            "original_sha256": binding["source_image_sha256"], "pixel_box": binding["bbox_xyxy_exclusive"],
            "crop_size": [pixels.shape[1], pixels.shape[0]], "crop_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        })
    (cache_folder / "manifest.json").write_text(json.dumps(manifest))
    results["manifest_sha256"] = hashlib.sha256((cache_folder / "manifest.json").read_bytes()).hexdigest()
    (cache_folder / "results.json").write_text(json.dumps(results))
    table = tmp_path / "measurements.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "measurement_status"])
        writer.writeheader()
        writer.writerow({"image_id": ids[0], "measurement_status": "ok"})
    settings = yaml.safe_load(config.read_text())
    settings["processing"] = {"feature_caches": [{"kind": "retrieval", "path": str(cache_folder)}],
                              "historical_measurements": str(table)}
    config.write_text(yaml.safe_dump(settings))
    return config, rows, ids, image_root, metadata, exposure, cache_folder


def test_full_ledger_keeps_every_image_and_reuses_only_exact_native_inputs(tmp_path):
    config, rows, ids, image_root, metadata, exposure, cache = _resources(tmp_path)
    exposure_before = exposure.read_bytes()
    ledger = build_processing_ledger(config)
    assert len(ledger["images"]) == len(rows)
    indexed = {row["image_id"]: row for row in ledger["images"]}
    assert all(indexed[identifier]["miewid"]["status"] == "REUSABLE" for identifier in ids)
    assert indexed[ids[0]]["historical_measurement"]["status"] == "REPORTED_NOT_REVALIDATED"
    assert indexed[ids[1]]["historical_measurement"]["status"] == "NO_REGISTERED_MEASUREMENT"
    assert all(row["declared_bundle_role"] == "UNASSIGNED" for row in ledger["images"])
    assert ledger["model_execution"]["new_calls"] == 0
    assert ledger["training_readiness"]["status"] == "HOLD"
    assert ledger["training_readiness"]["structural_capacity"]["resolved_training_case_count"] == 0
    assert exposure.read_bytes() == exposure_before
    output = tmp_path / "coverage"
    report = write_processing_ledger(config, output)
    saved = {path.name: path.read_bytes() for path in output.iterdir()}
    assert regenerate_processing_report(output) == report
    assert {path.name: path.read_bytes() for path in output.iterdir()} == saved
    vectors = load_processing_features(output, list(reversed(ids)))
    with np.load(cache / "miewid_embeddings.npz") as features:
        expected = features["features"][::-1].astype(np.float64)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert np.array_equal(vectors, expected)
    with pytest.raises(FileExistsError):
        write_processing_ledger(config, output)
    with pytest.raises(ValueError, match="no compatible"):
        load_processing_features(output, [Path(rows[-1]["path"]).stem])
    (image_root / rows[0]["path"]).write_bytes(b"changed source")
    with pytest.raises(ValueError, match="no longer reusable"):
        load_processing_features(output, [ids[0]])


def test_missing_and_changed_inputs_stay_in_full_library_accounting(tmp_path):
    config, rows, ids, image_root, *_ = _resources(tmp_path)
    (image_root / rows[0]["path"]).unlink()
    Image.new("RGB", (6, 5), (123, 123, 123)).save(image_root / rows[1]["path"])
    ledger = build_processing_ledger(config)
    assert len(ledger["images"]) == len(rows)
    counts = ledger["caches"][0]["entry_status_counts"]
    assert counts == {"INPUT_UNAVAILABLE": 1, "INPUT_CHANGED": 1}
    assert ledger["images"][0]["file_available"] is False
    assert ledger["images"][1]["miewid"]["status"] == "NO_COMPATIBLE_REGISTERED_FEATURE"


def test_unmapped_legacy_features_do_not_become_native_provider_features(tmp_path):
    config, *_ = _resources(tmp_path)
    legacy = tmp_path / "probe"
    _legacy_probe_cache(legacy)
    data = yaml.safe_load(config.read_text())
    data["processing"]["feature_caches"].append({"kind": "legacy_probe", "path": str(legacy)})
    config.write_text(yaml.safe_dump(data))
    ledger = build_processing_ledger(config)
    assert ledger["caches"][1]["entry_status_counts"] == {"UNMAPPED": 2}
    assert ledger["caches"][1]["input_condition"] == "LEGACY_ENHANCED_FULL_FRAME"
    assert sum(row["miewid"]["status"] == "REUSABLE" for row in ledger["images"]) == 2


def test_saved_ledger_and_metadata_changes_fail_visibly(tmp_path):
    config, _, ids, _, metadata, *_ = _resources(tmp_path)
    output = tmp_path / "coverage"
    write_processing_ledger(config, output)
    metadata.write_text(metadata.read_text() + "\n")
    with pytest.raises(ValueError, match="metadata changed"):
        load_processing_features(output, ids)
    (output / "ledger.json").write_text((output / "ledger.json").read_text() + "\n")
    with pytest.raises(ValueError, match="ledger changed"):
        regenerate_processing_report(output)


def test_historical_measurements_reject_unknown_or_duplicate_ids(tmp_path):
    config, *_ = _resources(tmp_path)
    path = Path(yaml.safe_load(config.read_text())["processing"]["historical_measurements"])
    with path.open("a") as handle:
        handle.write("not-a-provider-image,ok\n")
    with pytest.raises(ValueError, match="unknown historical measurement"):
        build_processing_ledger(config)


def test_processing_cli_writes_only_an_explicit_output_and_reports_saved_rows(tmp_path, capsys):
    config, *_ = _resources(tmp_path)
    path = Path(__file__).resolve().parents[1] / "scripts/inspect_resources.py"
    spec = importlib.util.spec_from_file_location("processing_cli_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "coverage"
    assert module.main(["--config", str(config), "--processing-output", str(output)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert module.main(["--processing-report", str(output)]) == 0
    assert json.loads(capsys.readouterr().out) == first


def test_qualification_and_explicit_unknown_are_not_missing_training_labels(tmp_path):
    from test_evidence import _components, _judgment

    config, rows, ids, *_ = _resources(tmp_path)
    components = _components(state="UNKNOWN")
    judgments = [_judgment("a", assessor="a", components=components),
                 _judgment("b", assessor="b", components=components)]
    bundle = {"schema_version": "pferi.learning.1", "rubric_version": "pferi.lateral_coat.1",
              "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
              "roles": [{"individual_id": rows[0]["unique_name"], "role": "DEVELOPMENT"}],
              "cases": [{"case_id": "case", "purpose": "QUALIFICATION",
                         "images": {side: {"image_id": identifier, "source_path": row["path"]}
                                    for side, identifier, row in zip(("a", "b"), ids, rows[:2])},
                         "identity_reference": {"status": "PROVIDER_LABEL", "label": "SAME", "reason": "Provider labels."},
                         "judgments": judgments, "resolution": {"status": "RESOLVED", "judgment_ids": ["a", "b"],
                                                                "components": components, "reason": "Explicit ambiguity."},
                         "technical_failure": None}]}
    path = tmp_path / "learning.json"
    path.write_text(json.dumps(bundle))
    settings = yaml.safe_load(config.read_text())
    settings["processing"]["learning_bundles"] = [str(path)]
    config.write_text(yaml.safe_dump(settings))
    capacity = build_processing_ledger(config)["training_readiness"]["structural_capacity"]
    assert capacity["evidence_reference_states"]["UNKNOWN"] == 1
    assert capacity["evidence_reference_states"]["MISSING"] == 0
    assert capacity["resolved_training_case_count"] == 0
    bundle["cases"][0]["purpose"] = "TRAINING"
    path.write_text(json.dumps(bundle))
    result = build_processing_ledger(config)["training_readiness"]
    assert result["status"] == "HOLD"
    assert result["structural_capacity"]["resolved_training_case_count"] == 1
    assert result["structural_capacity"]["resolved_training_full_state_counts"]["detail_a"] == {"UNKNOWN": 1}
    other = tmp_path / "other.json"
    bundle["roles"][0]["role"] = "VALIDATION"
    bundle["cases"][0]["purpose"] = "VALIDATION"
    bundle["cases"][0]["case_id"] = "other-case"
    other.write_text(json.dumps(bundle))
    settings["processing"]["learning_bundles"].append(str(other))
    config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="conflicting learning roles across bundles"):
        build_processing_ledger(config)


def test_invalid_native_mask_is_visible_and_uncached_sources_stay_unchecked(tmp_path):
    config, rows, ids, _, metadata, *_ = _resources(tmp_path)
    with metadata.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    records[0]["mask"] = "invalid-mask"
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    ledger = build_processing_ledger(config)
    by_id = {row["image_id"]: row for row in ledger["images"]}
    assert by_id[ids[0]]["source_mask_decode_status"] == "DECODE_INVALID"
    assert by_id[ids[1]]["source_mask_decode_status"] == "DECODE_VALID"
    assert by_id[Path(rows[-1]["path"]).stem]["source_mask_decode_status"] == "NOT_CHECKED"
    output = tmp_path / "coverage"
    report = write_processing_ledger(config, output)
    assert report["source_mask_decode_status_counts"]["DECODE_INVALID"] == 1
    assert report["historical_source_measurement_status_counts"] == {"ok": 1}


def test_changed_mask_rectangle_cannot_reuse_an_old_native_vector(tmp_path):
    config, _, ids, _, metadata, *_ = _resources(tmp_path)
    with metadata.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    records[0]["mask"] = json.dumps({"size": [5, 6], "counts": [0, 30]})
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    ledger = build_processing_ledger(config)
    row = next(row for row in ledger["images"] if row["image_id"] == ids[0])
    assert row["miewid"]["cache_entries"][0]["status"] == "INPUT_CHANGED"
    assert "mask rectangle" in row["miewid"]["cache_entries"][0]["reason"]
    assert row["source_mask_decode_status"] == "DECODE_VALID"


def test_changed_saved_crop_is_rejected_before_feature_reuse(tmp_path):
    config, _, ids, *_, cache = _resources(tmp_path)
    output = tmp_path / "coverage"
    write_processing_ledger(config, output)
    Image.new("RGB", (4, 3), (1, 2, 3)).save(cache / "crops" / f"{ids[0]}.png")
    with pytest.raises(ValueError, match="crop changed"):
        load_processing_features(output, [ids[0]])
