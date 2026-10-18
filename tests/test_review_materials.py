import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pferi.data.evidence import load_learning_bundle
from pferi.data.review_materials import prepare_qualification
from pferi.data.core import sha256_file
from pferi.data.review_materials import (
    _check_duplicate_pixels,
    load_review_inventory,
    register_qualification_exposure,
)


SOURCES = ("foe_bohemia", "foe_carpaths", "snpa")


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


def _fixture(tmp_path, *, invalid_source=None, no_same_source=None, duplicate_pixels=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    image_root = tmp_path / "images"
    image_root.mkdir()
    rows, exposed_ids, exposed_images = [], set(), []
    image_index = 0

    def add_image(source, identity, image_name, encounter, *, exposed=True, old=False):
        nonlocal image_index
        path = f"CzechLynx/{source}/{identity}/{image_name}.png"
        target = image_root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if duplicate_pixels:
            pixels = np.full((5, 6, 3), 80, dtype=np.uint8)
        else:
            pixels = np.full((5, 6, 3), image_index + 1, dtype=np.uint8)
        image_index += 1
        Image.fromarray(pixels, mode="RGB").save(target)
        mask = "not valid rle" if source == invalid_source else _rle()
        rows.append({
            "source": source,
            "date": "UNKNOWN",
            "encounter": encounter,
            "unique_name": identity,
            "path": path,
            "trap_id": "UNKNOWN",
            "mask": mask,
            "pose": "UNKNOWN",
            "split-geo_aware": "train",
            "split-time_open": "UNKNOWN",
            "split-time_closed": "train",
            "split-pose": "test",
        })
        if exposed:
            if identity not in exposed_ids:
                exposed_images.append(image_name)
            exposed_ids.add(identity)
        return image_name

    for source in SOURCES:
        same = f"same_{source}"
        add_image(source, same, f"{source}_same_1", f"{source}_enc_same_1")
        add_image(source, same, f"{source}_same_2", f"{source}_enc_same_2")
        if source == "foe_bohemia":
            add_image(source, same, "old_excluded", "foe_bohemia_enc_old")
        add_image(source, f"different_1_{source}", f"{source}_different_1", f"{source}_enc_d1")
        add_image(source, f"different_2_{source}", f"{source}_different_2", f"{source}_enc_d2")
        reserve = f"unexposed_{source}"
        add_image(source, reserve, f"{source}_reserve_1", f"{source}_enc_r1", exposed=False)
        add_image(source, reserve, f"{source}_reserve_2", f"{source}_enc_r2", exposed=False)

    if no_same_source is not None:
        for row in rows:
            if row["source"] == no_same_source and row["unique_name"] == f"same_{no_same_source}":
                row["encounter"] = f"{no_same_source}_one_shared_encounter"

    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": exposed_images,
        "individual_ids": sorted(exposed_ids),
        "counts": {"recorded_images": len(exposed_images), "recorded_identities": len(exposed_ids)},
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
        "reference_basis": "fixture reference",
        "sources": ["existing/source.json"],
    }), encoding="utf-8")
    closed_input = tmp_path / "closed.json"
    closed_input.write_text(json.dumps({
        "truth_snapshot": [{"image_ids": {"a": "old_excluded", "b": "old_other"}}],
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
    return config, closed_input, rows, image_root, metadata, exposure


def _read_bundle(root):
    return json.loads((root / "private/learning.json").read_text(encoding="utf-8"))


def _selection_signature(bundle):
    return sorted(
        (
            case["identity_reference"]["label"],
            tuple(sorted(image["source_path"].split("/")[1] for image in case["images"].values())),
            tuple(sorted(image["image_id"] for image in case["images"].values())),
        )
        for case in bundle["cases"]
    )


def test_preparation_is_blinded_bound_and_reproducibly_selected(tmp_path, monkeypatch):
    from pferi import matcher

    def forbidden(*_args, **_kwargs):
        raise AssertionError("qualification preparation attempted model execution")

    for name in ("load_miewid_model", "extract_miewid_features", "run_common_matcher_pair"):
        monkeypatch.setattr(matcher, name, forbidden)
    config, closed, rows, image_root, metadata, exposure = _fixture(tmp_path)
    before = {path: sha256_file(path) for path in (metadata, exposure, closed)}
    source_image_hashes = {
        path: sha256_file(path) for path in image_root.rglob("*") if path.is_file()
    }
    exposure_bytes = exposure.read_bytes()
    first_root, second_root = tmp_path / "first", tmp_path / "second"
    first = prepare_qualification(config, first_root, closed_input_path=closed)
    second = prepare_qualification(config, second_root, closed_input_path=closed)
    bundle = _read_bundle(first_root)
    assert first["status"] == second["status"] == "PREPARED"
    assert first["seed"] == 20261018 and first["planned_cases"] == 6
    assert first["inputs"]["exposure"] == {
        "path": str((first_root / "private/exposure.json").resolve()),
        "sha256": hashlib.sha256(exposure_bytes).hexdigest(),
    }
    assert (first_root / "private/exposure.json").read_bytes() == exposure_bytes
    assert len(bundle["cases"]) == 6
    assert len(bundle["roles"]) == 9
    assert _selection_signature(bundle) == _selection_signature(_read_bundle(second_root))
    assert "old_excluded" not in json.dumps(bundle)
    assert all("unexposed_" not in role["individual_id"] for role in bundle["roles"])
    assert {case["identity_reference"]["label"] for case in bundle["cases"]} == {"SAME", "DIFFERENT"}
    assert len({image["image_id"] for case in bundle["cases"] for image in case["images"].values()}) == 12
    for source in SOURCES:
        cases = [
            case for case in bundle["cases"]
            if next(iter(case["images"].values()))["source_path"].split("/")[1] == source
        ]
        assert Counter(case["identity_reference"]["label"] for case in cases) == {
            "SAME": 1, "DIFFERENT": 1,
        }
    selected_groups = {
        (row["source"], row["encounter"])
        for row in rows if Path(row["path"]).stem in {
            image["image_id"] for case in bundle["cases"] for image in case["images"].values()
        }
    }
    assert len(selected_groups) == 12

    inventory = load_review_inventory(config)
    assert load_learning_bundle(first_root / "private/learning.json", inventory) == bundle
    assert {path: sha256_file(path) for path in before} == before
    assert {path: sha256_file(path) for path in source_image_hashes} == source_image_hashes
    assert all("independence claim" in group["interpretation"] for group in first["acquisition_group_composition"])

    for assessor in ("assessor_a", "assessor_b"):
        assessor_root = first_root / assessor
        assert {path.name for path in assessor_root.iterdir()} == {"packet.json", "index.html", "images"}
        packet = json.loads((assessor_root / "packet.json").read_text(encoding="utf-8"))
        assert len(packet["cases"]) == 6
        packet_receipt = first["packets"][assessor]
        assert packet_receipt["sha256"] == sha256_file(assessor_root / "packet.json")
        assert packet_receipt["page_sha256"] == sha256_file(assessor_root / "index.html")
        archive = first_root / packet_receipt["archive_path"]
        assert packet_receipt["archive_sha256"] == sha256_file(archive)
        with zipfile.ZipFile(archive) as packaged:
            assert packaged.namelist() == sorted(
                ["index.html", "packet.json"]
                + [f"images/{path.name}" for path in (assessor_root / "images").iterdir()]
            )
        public_text = (assessor_root / "packet.json").read_text() + (assessor_root / "index.html").read_text()
        for row in rows:
            assert row["unique_name"] not in public_text
            assert Path(row["path"]).stem not in public_text
            assert row["path"] not in public_text
        for source in SOURCES:
            assert source not in public_text

    cases_by_id = {case["case_id"]: case for case in bundle["cases"]}
    assets_by_path = {asset["path"]: asset for asset in first["assets"]}
    assert len(assets_by_path) == 24
    for asset_path, asset in assets_by_path.items():
        case = cases_by_id[asset["case_id"]]
        source_path = case["images"][asset["canonical_role"]]["source_path"]
        binding = first["source_bindings"][asset["case_id"]][asset["canonical_role"]]
        with Image.open(image_root / source_path) as source:
            expected = np.asarray(source.convert("RGB").crop(tuple(binding["bbox_xyxy_exclusive"])))
        with Image.open(first_root / asset_path) as crop:
            assert crop.mode == "RGB"
            assert crop.info == {}
            assert np.array_equal(np.asarray(crop), expected)
        assert sha256_file(first_root / asset_path) == asset["sha256"]
    receipt = json.loads((first_root / "private/preparation.json").read_text(encoding="utf-8"))
    assert receipt == first


def test_infeasible_stratum_and_existing_output_fail_without_replacement(tmp_path):
    config, closed, *_ = _fixture(tmp_path / "fixture", no_same_source="snpa")
    output = tmp_path / "infeasible"
    with pytest.raises(ValueError, match="snpa SAME"):
        prepare_qualification(config, output, closed_input_path=closed)
    assert not output.exists()

    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep"
    marker.write_text("unchanged", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_qualification(config, existing, closed_input_path=closed)
    assert marker.read_text(encoding="utf-8") == "unchanged"


def test_native_crop_failure_is_private_and_does_not_resample(tmp_path):
    config, closed, *_ = _fixture(tmp_path, invalid_source="foe_bohemia")
    output = tmp_path / "delivery-failure"
    receipt = prepare_qualification(config, output, closed_input_path=closed)
    bundle = _read_bundle(output)
    failed = [case for case in bundle["cases"] if case["technical_failure"]]
    assert receipt["status"] == "DELIVERY_FAILURES"
    assert len(bundle["cases"]) == 6
    assert len(failed) == 2
    assert all(case["technical_failure"]["stage"] == "mask_decode" for case in failed)
    assert all(case["case_id"] not in receipt["packets"]["assessor_a"]["image_order"] for case in failed)
    assert len(json.loads((output / "assessor_a/packet.json").read_text())["cases"]) == 4
    assert len(json.loads((output / "assessor_b/packet.json").read_text())["cases"]) == 4


def test_exact_duplicate_selected_pixels_fail_without_replacement(tmp_path):
    config, closed, *_ = _fixture(tmp_path, duplicate_pixels=True)
    output = tmp_path / "duplicates"
    with pytest.raises(ValueError, match="exact duplicate"):
        prepare_qualification(config, output, closed_input_path=closed)
    assert not output.exists()


def test_duplicate_crop_comparison_includes_dimensions():
    cases = [{
        "images": {"a": {"image_id": "first"}, "b": {"image_id": "second"}},
        "source_hashes": {},
        "decoded": {
            "a": {"crop_rgb_sha256": "same-flattened-bytes", "bbox_xyxy_exclusive": [0, 0, 2, 6]},
            "b": {"crop_rgb_sha256": "same-flattened-bytes", "bbox_xyxy_exclusive": [0, 0, 3, 4]},
        },
    }]
    _check_duplicate_pixels(cases)
    cases[0]["decoded"]["b"]["bbox_xyxy_exclusive"] = [1, 1, 3, 7]
    with pytest.raises(ValueError, match="exact duplicate"):
        _check_duplicate_pixels(cases)


def test_exposure_registration_is_explicit_idempotent_and_keeps_snapshot(tmp_path):
    config, closed, rows, image_root, metadata, exposure = _fixture(tmp_path)
    output = tmp_path / "prepared"
    receipt = prepare_qualification(config, output, closed_input_path=closed)
    snapshot = output / "private/exposure.json"
    snapshot_before = snapshot.read_bytes()
    active_before = json.loads(exposure.read_text(encoding="utf-8"))
    bundle = _read_bundle(output)
    selected_images = {image["image_id"] for case in bundle["cases"] for image in case["images"].values()}
    selected_identities = {role["individual_id"] for role in bundle["roles"]}

    registered = register_qualification_exposure(output)
    active_after = json.loads(exposure.read_text(encoding="utf-8"))
    assert set(active_after["image_ids"]) == set(active_before["image_ids"]) | selected_images
    assert set(active_after["individual_ids"]) == set(active_before["individual_ids"]) | selected_identities
    assert active_after["counts"] == {
        "recorded_images": len(active_after["image_ids"]),
        "recorded_identities": len(active_after["individual_ids"]),
    }
    assert active_after["historical_access"] == active_before["historical_access"] == "UNKNOWN"
    assert active_after["reference_basis"] == active_before["reference_basis"]
    assert active_after["sources"] == active_before["sources"] + [
        str((output / "private/learning.json").resolve())
    ]
    assert registered == active_after
    assert snapshot.read_bytes() == snapshot_before
    after_first_write = exposure.read_bytes()

    assert register_qualification_exposure(output) == active_after
    assert exposure.read_bytes() == after_first_write
