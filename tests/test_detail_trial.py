import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter, __version__ as PILLOW_VERSION

from pferi.data.core import sha256_file
from pferi.data.detail_trial import (
    SOURCES,
    inspect_detail_trial,
    prepare_detail_trial,
    register_detail_trial_exposure,
)


def _mask_rle(height=16, width=16):
    mask = np.zeros((height, width), dtype=bool)
    mask[3:13, 3:13] = True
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


def _fixture(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    rows, exposure_image_ids, identities, paths = [], [], set(), []
    image_number = 0
    for source in SOURCES:
        for candidate in range(2):
            identity = f"identity_{source}_{candidate}"
            for role in ("candidate", "anchor"):
                image_name = (
                    f"image_{source}_{candidate}"
                    if role == "candidate" else f"anchor_{source}_{candidate}"
                )
                relative = f"CzechLynx/{source}/{identity}/{image_name}.png"
                path = image_root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                yy, xx = np.indices((16, 16))
                pixels = np.stack((
                    (yy * 17 + xx * 3 + image_number * 19) % 256,
                    (yy * 5 + xx * 21 + image_number * 7) % 256,
                    ((yy + xx) * 14 + image_number * 29) % 256,
                ), axis=-1).astype(np.uint8)
                Image.fromarray(pixels, mode="RGB").save(path)
                rows.append({
                    "source": source,
                    "date": "01-01-2020",
                    "encounter": f"encounter_{source}_{candidate}_{role}",
                    "unique_name": identity,
                    "path": relative,
                    "trap_id": "UNKNOWN",
                    "mask": _mask_rle(),
                    "pose": "UNKNOWN",
                    "split-geo_aware": "train",
                    "split-time_open": "UNKNOWN",
                    "split-time_closed": "train",
                    "split-pose": "test",
                })
                paths.append(path)
                if role == "anchor":
                    exposure_image_ids.append(image_name)
                image_number += 1
            identities.add(identity)

    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": exposure_image_ids,
        "individual_ids": sorted(identities),
        "counts": {"recorded_images": len(exposure_image_ids), "recorded_identities": len(identities)},
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
        "sources": ["existing/source.json"],
    }), encoding="utf-8")
    config = tmp_path / "resources.yaml"
    config.write_text(
        "paths:\n"
        f"  metadata_csv: {metadata}\n"
        f"  image_root: {image_root}\n"
        f"  exposure: {exposure}\n"
        f"  model_cache: {tmp_path / 'model-cache'}\n",
        encoding="utf-8",
    )
    return config, image_root, metadata, exposure, rows, paths


def _private(folder):
    return json.loads((folder / "private/preparation.json").read_text(encoding="utf-8"))


def test_inspection_rejects_transform_metadata_that_disagrees_with_pixels(tmp_path):
    config, *_ = _fixture(tmp_path)
    folder = tmp_path / "detail"
    prepare_detail_trial(config, folder)
    manifest = _private(folder)
    manifest["blur_radius_native_pixels"] = 99.0
    (folder / "private/preparation.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="blur_radius_native_pixels"):
        inspect_detail_trial(folder)


def test_detail_trial_is_blinded_bound_and_pixel_replayable(tmp_path):
    config, image_root, metadata, exposure, rows, source_paths = _fixture(tmp_path)
    inputs_before = {path: sha256_file(path) for path in [config, metadata, exposure, *source_paths]}
    first_root, second_root = tmp_path / "first", tmp_path / "second"
    first = prepare_detail_trial(config, first_root)
    second = prepare_detail_trial(config, second_root)

    assert first["status"] == second["status"] == "PREPARED"
    assert first["seed"] == 20261019
    assert first["use_status"] == "DEVELOPMENT_USE_ONLY"
    assert first["rubric_version"] == "pferi.relative_detail.1"
    assert first["time_limit_minutes"] == 10
    assert first["pillow_version"] == PILLOW_VERSION
    protocol_binding = first["inputs"]["protocol"]
    assert protocol_binding["path"].endswith("/prd/pferi.md")
    protocol_snapshot = first_root / protocol_binding["snapshot_path"]
    assert sha256_file(protocol_snapshot) == protocol_binding["sha256"]
    selected = first["selected_cases"]
    assert len(selected) == 3
    assert {item["source"] for item in selected} == set(SOURCES)
    assert len({item["image_id"] for item in selected}) == 3
    assert len({item["individual_id"] for item in selected}) == 3
    assert len({(item["source"], item["encounter_id"]) for item in selected}) == 3
    bound_exposure = json.loads((first_root / "private/exposure.json").read_text(encoding="utf-8"))
    assert {item["image_id"] for item in selected}.isdisjoint(bound_exposure["image_ids"])
    assert {item["individual_id"] for item in selected} <= set(bound_exposure["individual_ids"])
    assert [item["image_id"] for item in selected] == [item["image_id"] for item in second["selected_cases"]]

    ids = {row["path"].rsplit("/", 1)[-1].removesuffix(".png"): row for row in rows}
    arrangements = {}
    for assessor_id in ("assessor_a", "assessor_b"):
        packet_path = first_root / assessor_id / "packet.json"
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        assert packet["schema_version"] == "pferi.detail_trial_packet.1"
        assert packet["rubric_version"] == "pferi.relative_detail.1"
        assert packet["time_limit_minutes"] == 10
        assert len(packet["cases"]) == 3
        receipt = first["packets"][assessor_id]
        assert receipt["sha256"] == sha256_file(packet_path)
        assert receipt["page_sha256"] == sha256_file(first_root / receipt["page_path"])
        assert receipt["archive_sha256"] == sha256_file(first_root / receipt["archive_path"])
        public_text = packet_path.read_text(encoding="utf-8") + (first_root / receipt["page_path"]).read_text(encoding="utf-8")
        for private_value in [
            *(row["unique_name"] for row in rows),
            *(row["path"] for row in rows),
            *(Path(row["path"]).stem for row in rows),
            *SOURCES,
            "GAUSSIAN_BLUR",
            "SHAM",
        ]:
            assert private_value not in public_text
        assert '"condition"' not in public_text

        case_mapping = receipt["case_mapping"]
        comparison_mapping = receipt["comparison_mapping"]
        asset_mapping = receipt["asset_mapping"]
        cases = {item["selection_id"]: item for item in selected}
        arrangements[assessor_id] = {"order": [], "comparisons": {}}
        for case in packet["cases"]:
            selection_id = case_mapping[case["case_id"]]
            selection = cases[selection_id]
            arrangements[assessor_id]["order"].append(selection_id)
            assert len(case["comparisons"]) == 2
            conditions = comparison_mapping[case["case_id"]]
            assert {value["condition"] for value in conditions.values()} == {"GAUSSIAN_BLUR", "SHAM"}
            arrangements[assessor_id]["comparisons"][selection_id] = [
                (conditions[comparison["comparison_id"]]["condition"], conditions[comparison["comparison_id"]]["original_side"])
                for comparison in case["comparisons"]
            ]
            image_paths = asset_mapping[case["case_id"]]
            original_file = first_root / assessor_id / "images" / image_paths["original"]
            blur_file = first_root / assessor_id / "images" / image_paths["gaussian_blur"]
            sham_file = first_root / assessor_id / "images" / image_paths["sham"]
            assert original_file.read_bytes() == sham_file.read_bytes()
            source_row = ids[selection["image_id"]]
            bbox = selection["source_binding"]["bbox_xyxy_exclusive"]
            with Image.open(image_root / source_row["path"]) as source:
                expected = np.asarray(source.convert("RGB").crop(tuple(bbox)))
            with Image.open(original_file) as original_image:
                original = np.asarray(original_image)
                assert original_image.mode == "RGB"
                assert original_image.info == {}
                assert np.array_equal(original, expected)
            with Image.open(blur_file) as blur_image:
                actual_blur = np.asarray(blur_image)
            expected_blur = np.asarray(Image.fromarray(expected, mode="RGB").filter(ImageFilter.GaussianBlur(radius=2.0)))
            assert np.array_equal(actual_blur, expected_blur)
            with Image.open(sham_file) as sham_image:
                assert np.array_equal(np.asarray(sham_image), original)

    assert arrangements["assessor_a"]["order"] != arrangements["assessor_b"]["order"]
    assert any(
        arrangements["assessor_a"]["comparisons"][selection_id]
        != arrangements["assessor_b"]["comparisons"][selection_id]
        for selection_id in arrangements["assessor_a"]["comparisons"]
    )
    assert {path: sha256_file(path) for path in inputs_before} == inputs_before
    assert inspect_detail_trial(first_root)["status"] == "VERIFIED"
    assert json.loads((first_root / "private/preparation.json").read_text()) == first
    protocol_snapshot.write_bytes(protocol_snapshot.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="frozen protocol snapshot changed"):
        inspect_detail_trial(first_root)


def test_qualification_images_are_excluded_and_existing_output_is_preserved(tmp_path):
    config, _, _, _, _, _ = _fixture(tmp_path)
    initial_root = tmp_path / "initial"
    initial = prepare_detail_trial(config, initial_root)
    excluded_id = initial["selected_cases"][0]["image_id"]
    qualification = tmp_path / "qualification-learning.json"
    qualification.write_text(json.dumps({
        "schema_version": "pferi.learning.1",
        "cases": [{"images": {"a": {"image_id": excluded_id}}}],
    }), encoding="utf-8")
    next_root = tmp_path / "after-exclusion"
    prepared = prepare_detail_trial(config, next_root, qualification_path=qualification)
    assert excluded_id not in {item["image_id"] for item in prepared["selected_cases"]}
    assert prepared["inputs"]["qualification_learning"]["status"] == "PRESENT"

    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep"
    marker.write_text("unchanged", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_detail_trial(config, existing)
    assert marker.read_text(encoding="utf-8") == "unchanged"


def test_selected_crop_failure_is_recorded_without_replacement_and_exposure_is_idempotent(tmp_path):
    config, image_root, metadata, exposure, rows, source_paths = _fixture(tmp_path)
    initial = prepare_detail_trial(config, tmp_path / "selection")
    failed = initial["selected_cases"][0]
    selected_path = image_root / failed["source_path"]
    selected_path.write_bytes(b"selected image cannot decode")
    inputs_before = {path: sha256_file(path) for path in [config, metadata, exposure, *source_paths]}

    output = tmp_path / "delivery-failure"
    prepared = prepare_detail_trial(config, output)
    failures = [item for item in prepared["selected_cases"] if item["technical_failure"] is not None]
    assert len(prepared["selected_cases"]) == 3
    assert len(failures) == 1
    failure = failures[0]
    assert failure["image_id"] == failed["image_id"]
    assert failure["technical_failure"]["stage"] == "source_decode"
    assert failure["source_image_sha256"] == sha256_file(selected_path)
    assert all(failure["selection_id"] not in receipt["case_mapping"].values() for receipt in prepared["packets"].values())
    assert all(len(json.loads((output / assessor / "packet.json").read_text())["cases"]) == 2 for assessor in ("assessor_a", "assessor_b"))
    assert inspect_detail_trial(output)["technical_failure_count"] == 1
    assert {path: sha256_file(path) for path in inputs_before} == inputs_before

    exposure_snapshot = output / "private/exposure.json"
    snapshot_before = exposure_snapshot.read_bytes()
    active_before = json.loads(exposure.read_text(encoding="utf-8"))
    selected_image_ids = {item["image_id"] for item in prepared["selected_cases"]}
    registered = register_detail_trial_exposure(output)
    active_after = json.loads(exposure.read_text(encoding="utf-8"))
    assert set(active_after["image_ids"]) == set(active_before["image_ids"]) | selected_image_ids
    assert set(active_after["individual_ids"]) == set(active_before["individual_ids"])
    assert len(set(active_after["image_ids"]) - set(active_before["image_ids"])) == 3
    assert active_after["historical_access"] == active_before["historical_access"]
    assert active_after["checkpoint_overlap"] == active_before["checkpoint_overlap"]
    assert active_after["counts"] == {
        "recorded_images": len(active_after["image_ids"]),
        "recorded_identities": len(active_after["individual_ids"]),
    }
    assert registered == active_after
    assert exposure_snapshot.read_bytes() == snapshot_before
    active_bytes = exposure.read_bytes()
    assert register_detail_trial_exposure(output) == active_after
    assert exposure.read_bytes() == active_bytes
