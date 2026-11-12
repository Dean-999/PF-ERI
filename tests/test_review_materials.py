import csv
import hashlib
import importlib.util
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pferi.data.evidence import load_learning_bundle
from pferi.data.review_answers import collect_review_answers
from pferi.data.review_materials import prepare_qualification
from pferi.data.core import sha256_file
from pferi.data.review_materials import (
    _check_duplicate_pixels,
    inspect_reference_recovery,
    load_review_inventory,
    prepare_reference_recovery,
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


def _fixture(
    tmp_path,
    *,
    invalid_source=None,
    no_same_source=None,
    duplicate_pixels=False,
    measurability=False,
    limited_source=None,
):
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

    if measurability:
        for source in SOURCES:
            same_count = 1 if source == limited_source else 4
            different_count = 4
            for index in range(1, same_count + 1):
                identity = f"meas_same_{index}_{source}"
                add_image(source, identity, f"{identity}_anchor", f"{identity}_anchor", exposed=True)
                for encounter in (1, 2):
                    add_image(
                        source, identity, f"{identity}_fresh_{encounter}",
                        f"{identity}_fresh_encounter_{encounter}", exposed=False,
                    )
            for index in range(1, different_count + 1):
                identity = f"meas_different_{index}_{source}"
                add_image(source, identity, f"{identity}_anchor", f"{identity}_anchor", exposed=True)
                add_image(
                    source, identity, f"{identity}_fresh", f"{identity}_fresh_encounter", exposed=False,
                )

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


def _synthetic_recovery_source(tmp_path, *, exclude_first_same=True):
    config, closed, *_ = _fixture(tmp_path / "inputs", measurability=True)
    source = tmp_path / "measurability"
    preparation = prepare_qualification(config, source, closed_input_path=closed, protocol="measurability")
    bundle = _read_bundle(source)
    classes = {case["case_id"]: case["identity_reference"]["label"] for case in bundle["cases"]}
    excluded = set()
    if exclude_first_same:
        excluded.add(min(case_id for case_id, label in classes.items() if label == "SAME"))
    answer_paths = []
    canonical = {
        "a": {"visibility": "YES", "detail": "YES", "region": [0.1, 0.2, 0.6, 0.8]},
        "b": {"visibility": "YES", "detail": "NO", "region": [0.2, 0.1, 0.9, 0.7]},
        "same_side": "YES", "common_extent": "YES",
    }
    for assessor, binding in preparation["packets"].items():
        packet = json.loads((source / binding["path"]).read_text(encoding="utf-8"))
        judgments = []
        for item in packet["cases"]:
            case_id = item["case_id"]
            order = binding["image_order"][case_id]
            components = {
                "a": canonical[order["a"]], "b": canonical[order["b"]],
                "same_side": "YES", "common_extent": "YES",
            }
            judgments.append({
                "case_id": case_id, "prior_exposure": "YES" if case_id in excluded else "NO",
                "elapsed_seconds": 15, "status": "COMPLETE", "components": components,
                "reason": f"Historical rationale from {assessor}",
            })
        answer_path = tmp_path / f"{assessor}.json"
        answer_path.write_text(json.dumps({
            "schema_version": "pferi.review_answers.1", "packet_id": binding["packet_id"],
            "assessor_id": assessor, "session_wall_seconds": 110, "judgments": judgments,
        }), encoding="utf-8")
        answer_paths.append(answer_path)
    collect_review_answers(source, answer_paths, source / "private/collected")
    return source, answer_paths, classes, excluded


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


def test_measurability_protocol_selects_only_fresh_balanced_cases_and_binds_inputs(tmp_path):
    config, closed, rows, _, _, exposure = _fixture(tmp_path, measurability=True)
    exposure_before = exposure.read_bytes()
    first_root, second_root = tmp_path / "measurability", tmp_path / "measurability-repeat"
    first = prepare_qualification(config, first_root, closed_input_path=closed, protocol="measurability")
    second = prepare_qualification(config, second_root, closed_input_path=closed, protocol="measurability")
    bundle = _read_bundle(first_root)
    inventory = load_review_inventory(config)
    inventory_by_image = {row["image_id"]: row for row in inventory["images"]}
    recorded = json.loads(exposure_before)
    closed_ids = {
        image_id
        for snapshot in json.loads(closed.read_text(encoding="utf-8"))["truth_snapshot"]
        for image_id in snapshot["image_ids"].values()
    }

    assert first["status"] == "PREPARED"
    assert first["protocol"] == "measurability"
    assert first["method_version"] == "pferi.measurability_materials.1"
    assert first["seed"] == 20261020
    assert first["time_limit_minutes"] == 45 and first["planned_cases"] == 12
    assert first["selected_cases"] == 12 and first["selection_gaps"] == []
    assert first["planned_cases_by_cell"] == first["selected_cases_by_cell"] == {
        source: {"SAME": 2, "DIFFERENT": 2} for source in SOURCES
    }
    assert len(bundle["cases"]) == 12
    assert _selection_signature(bundle) == _selection_signature(_read_bundle(second_root))
    assert set(role["individual_id"] for role in bundle["roles"]) <= set(recorded["individual_ids"])

    selected_images, selected_groups, identity_cases = set(), set(), {}
    observed_cells = Counter()
    for case in bundle["cases"]:
        observed_cells[(case["images"]["a"]["source_path"].split("/")[1], case["identity_reference"]["label"])] += 1
        images = [image["image_id"] for image in case["images"].values()]
        identities = [inventory_by_image[image]["individual_id"] for image in images]
        assert case["identity_reference"]["label"] == ("SAME" if identities[0] == identities[1] else "DIFFERENT")
        for identity in identities:
            identity_cases.setdefault(identity, set()).add(case["case_id"])
        for image in images:
            row = inventory_by_image[image]
            assert image not in recorded["image_ids"] and image not in closed_ids
            assert row["file_available"] and row["mask_present"]
            assert row["encounter_id"] != "UNKNOWN"
            assert row["individual_id"] in recorded["individual_ids"]
            selected_images.add(image)
            selected_groups.add((row["source"], row["encounter_id"]))
    assert len(selected_images) == len(selected_groups) == 24
    assert all(len(case_ids) == 1 for case_ids in identity_cases.values())
    assert all(observed_cells[(source, label)] == 2 for source in SOURCES for label in ("SAME", "DIFFERENT"))
    assert all(not identity.startswith("unexposed_") for identity in identity_cases)

    protocol_snapshot = first_root / "private/protocol.txt"
    assert protocol_snapshot.read_bytes() == (Path(__file__).resolve().parents[1] / "prd/pferi.md").read_bytes()
    assert first["inputs"]["protocol"] == {
        "path": str(protocol_snapshot.resolve()), "sha256": sha256_file(protocol_snapshot),
    }
    assert [item["path"] for item in first["implementation_files"]] == [
        "src/pferi/data/review_materials.py", "src/pferi/data/review_page.py",
        "src/pferi/data/core.py", "src/pferi/data/evidence.py", "src/pferi/matcher.py",
        "src/pferi/mask_qa/qa.py", "scripts/prepare_review.py",
    ]
    repository_root = Path(__file__).resolve().parents[1]
    assert all(item["sha256"] == sha256_file(repository_root / item["path"]) for item in first["implementation_files"])
    assert (first_root / "private/preparation.json").is_file()
    assert exposure.read_bytes() == exposure_before
    for assessor in ("assessor_a", "assessor_b"):
        packet = json.loads((first_root / assessor / "packet.json").read_text(encoding="utf-8"))
        page = (first_root / assessor / "index.html").read_text(encoding="utf-8")
        assert len(packet["cases"]) == 12 and packet["time_limit_minutes"] == 45
        assert "up to twelve pairs or 45 minutes" in page
        assert all(value not in page for value in (*SOURCES, "SAME", "DIFFERENT", *identity_cases, *selected_images))
    with pytest.raises(FileExistsError):
        prepare_qualification(config, first_root, closed_input_path=closed, protocol="measurability")


def test_measurability_protocol_records_capacity_gaps_without_substitution(tmp_path):
    from pferi.data.review_answers import inspect_review_preparation

    config, closed, _, _, _, _ = _fixture(tmp_path, measurability=True, limited_source="snpa")
    output = tmp_path / "limited-measurability"
    receipt = prepare_qualification(config, output, closed_input_path=closed, protocol="measurability")
    bundle = _read_bundle(output)

    assert receipt["status"] == "PREPARED_WITH_CAPACITY_GAPS"
    assert inspect_review_preparation(output)["preparation_status"] == "PREPARED_WITH_CAPACITY_GAPS"
    assert receipt["selected_cases"] == 11
    assert receipt["selected_cases_by_cell"]["snpa"] == {"SAME": 1, "DIFFERENT": 2}
    assert [
        {key: gap[key] for key in ("source", "label", "repetition", "status")}
        for gap in receipt["selection_gaps"]
    ] == [{
        "source": "snpa", "label": "SAME", "repetition": 2, "status": "CAPACITY_GAP",
    }]
    assert len(bundle["cases"]) == 11
    assert all(not role["individual_id"].startswith("unexposed_") for role in bundle["roles"])
    assert not any(case["images"]["a"]["source_path"].endswith("reserve_1.png") for case in bundle["cases"])


def test_measurability_protocol_rejects_invalid_and_zero_case_selection_before_output(tmp_path, monkeypatch):
    config, closed, rows, *_ = _fixture(tmp_path / "empty", measurability=True)
    invalid_output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="unsupported review protocol"):
        prepare_qualification(config, invalid_output, closed_input_path=closed, protocol=[])
    assert not invalid_output.exists()

    exposure = tmp_path / "empty/exposure.json"
    record = json.loads(exposure.read_text(encoding="utf-8"))
    record["image_ids"] = sorted({
        Path(row["path"]).stem for row in rows if row["unique_name"] in record["individual_ids"]
    })
    record["counts"]["recorded_images"] = len(record["image_ids"])
    exposure.write_text(json.dumps(record), encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("zero-case selection reached image decoding")

    monkeypatch.setattr("pferi.data.review_materials._crop_image", forbidden)
    output = tmp_path / "zero"
    with pytest.raises(ValueError, match="zero feasible cases; no output was written"):
        prepare_qualification(config, output, closed_input_path=closed, protocol="measurability")
    assert not output.exists()


def test_prepare_cli_uses_named_protocol_default_folders(monkeypatch, capsys):
    script_path = Path(__file__).resolve().parents[1] / "scripts/prepare_review.py"
    spec = importlib.util.spec_from_file_location("prepare_review_cli_test", script_path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    calls = []
    monkeypatch.setattr(
        cli, "prepare_qualification",
        lambda config, output, *, protocol: calls.append((config, output, protocol)) or {"status": "PREPARED"},
    )
    root = script_path.parents[1]

    assert cli.main(["prepare"]) == 0
    default_result = json.loads(capsys.readouterr().out)
    assert calls[-1][1] == root / "local_data/learning/qualification"
    assert calls[-1][2] == "familiarization"
    assert default_result["folder"] == str(calls[-1][1])

    assert cli.main(["prepare", "--protocol", "measurability"]) == 0
    measurability_result = json.loads(capsys.readouterr().out)
    assert calls[-1][1] == root / "local_data/learning/measurability"
    assert calls[-1][2] == "measurability"
    assert measurability_result["folder"] == str(calls[-1][1])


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


def test_measurability_crop_failure_keeps_selection_without_replacement(tmp_path):
    config, closed, *_ = _fixture(tmp_path, measurability=True, invalid_source="foe_bohemia")
    output = tmp_path / "measurability-delivery-failure"
    receipt = prepare_qualification(
        config, output, closed_input_path=closed, protocol="measurability",
    )
    bundle = _read_bundle(output)
    failed = [case for case in bundle["cases"] if case["technical_failure"]]

    assert receipt["status"] == "DELIVERY_FAILURES"
    assert receipt["selected_cases"] == 12 and receipt["selection_gaps"] == []
    assert len(bundle["cases"]) == 12
    assert len(failed) == 4
    assert all(case["technical_failure"]["stage"] == "mask_decode" for case in failed)
    assert all(case["images"]["a"]["source_path"].split("/")[1] == "foe_bohemia" for case in failed)
    failed_ids = {case["case_id"] for case in failed}
    assert all(
        not failed_ids.intersection(packet["image_order"])
        for packet in receipt["packets"].values()
    )
    assert len(receipt["assets"]) == 32
    for assessor in ("assessor_a", "assessor_b"):
        packet = json.loads((output / assessor / "packet.json").read_text(encoding="utf-8"))
        assert len(packet["cases"]) == 8
        assert failed_ids.isdisjoint({case["case_id"] for case in packet["cases"]})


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


def test_reference_recovery_selects_old_cases_privately_and_reuses_each_assessors_material(tmp_path):
    source, answer_paths, classes, excluded = _synthetic_recovery_source(tmp_path)
    source_before = {path: sha256_file(path) for path in source.rglob("*") if path.is_file()}
    answers_before = {path: sha256_file(path) for path in answer_paths}
    original_preparation = json.loads((source / "private/preparation.json").read_text(encoding="utf-8"))
    original_bundle = json.loads((source / "private/collected/learning.json").read_text(encoding="utf-8"))
    output = tmp_path / "reference_recovery"

    receipt = prepare_reference_recovery(source, output)
    selected = receipt["selected_cases"]
    selected_ids = [case["source_case_id"] for case in selected]
    expected_same = sorted(case_id for case_id, label in classes.items() if label == "SAME" and case_id not in excluded)[0]
    expected_different = sorted(case_id for case_id, label in classes.items() if label == "DIFFERENT")[0]
    assert selected_ids == sorted([expected_same, expected_different])
    assert {case["provider_reference_class"] for case in selected} == {"SAME", "DIFFERENT"}
    inspection = inspect_reference_recovery(output)
    assert inspection["delivered_cases"] == {"assessor_a": 2, "assessor_b": 2}
    assert inspection["joint_review"] == "PENDING"

    packets = {}
    for assessor in ("assessor_a", "assessor_b"):
        packet_path = output / assessor / "packet.json"
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        page = (output / assessor / "index.html").read_text(encoding="utf-8")
        packets[assessor] = packet
        assert packet["schema_version"] == "pferi.reference_recovery_packet.1"
        assert len(packet["cases"]) == 2
        assert "provider_reference_class" not in packet
        assert "SAME" not in packet_path.read_text(encoding="utf-8")
        assert "DIFFERENT" not in packet_path.read_text(encoding="utf-8")
        assert "source_path" not in page and "individual_id" not in page
        for private, recovery_case in zip(selected, packet["cases"]):
            assert private["source_case_id"] not in packet_path.read_text(encoding="utf-8")
            source_packet_binding = original_preparation["packets"][assessor]
            source_packet = json.loads((source / source_packet_binding["path"]).read_text(encoding="utf-8"))
            source_case = next(item for item in source_packet["cases"] if item["case_id"] == private["source_case_id"])
            assert recovery_case["images"] == source_case["images"]
            old_case = next(case for case in original_bundle["cases"] if case["case_id"] == private["source_case_id"])
            old_judgment = next(item for item in old_case["judgments"] if item["assessor_id"] == assessor)
            order = source_packet_binding["image_order"][private["source_case_id"]]
            for side, canonical_role in order.items():
                assert recovery_case["historical"]["components"][side] == old_judgment["components"][canonical_role]
                original_asset = source / assessor / source_case["images"][side]["asset"]
                recovery_asset = output / assessor / source_case["images"][side]["asset"]
                assert recovery_asset.read_bytes() == original_asset.read_bytes()
            assert recovery_case["historical"]["reason"] == old_judgment["reason"]
            assert f"Historical rationale from {assessor}" in page
            other = "assessor_b" if assessor == "assessor_a" else "assessor_a"
            assert f"Historical rationale from {other}" not in page
    assert [case["case_id"] for case in packets["assessor_a"]["cases"]] == [
        case["case_id"] for case in packets["assessor_b"]["cases"]
    ]
    assert source_before == {path: sha256_file(path) for path in source.rglob("*") if path.is_file()}
    assert answers_before == {path: sha256_file(path) for path in answer_paths}
    with pytest.raises(FileExistsError):
        prepare_reference_recovery(source, output)
    with pytest.raises(ValueError, match="outside the closed source"):
        prepare_reference_recovery(source, source / "private/recovery")


def test_reference_recovery_cli_defaults_and_commands(monkeypatch, capsys):
    script_path = Path(__file__).resolve().parents[1] / "scripts/prepare_review.py"
    spec = importlib.util.spec_from_file_location("prepare_review_recovery_cli_test", script_path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    calls = []
    monkeypatch.setattr(
        cli, "prepare_reference_recovery",
        lambda source, output: calls.append(("prepare", source, output)),
    )
    monkeypatch.setattr(
        cli, "inspect_reference_recovery", lambda folder: {"status": "ARTIFACT_BINDINGS_VERIFIED"},
    )
    monkeypatch.setattr(
        cli, "collect_reference_recovery_answers",
        lambda folder, answers, output: calls.append(("collect", folder, answers, output))
        or {"joint_review": "PENDING", "scientific_disposition": "PENDING_JOINT_ANATOMICAL_REVIEW"},
    )
    root = script_path.parents[1]
    assert cli.main(["recovery-prepare", "source-folder"]) == 0
    assert calls[-1] == ("prepare", Path("source-folder"), root / "local_data/learning/reference_recovery")
    json.loads(capsys.readouterr().out)
    assert cli.main(["recovery-inspect", "target-folder"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ARTIFACT_BINDINGS_VERIFIED"
    assert cli.main(["recovery-collect", "target-folder", "--answers", "a.json", "b.json"]) == 0
    assert calls[-1] == (
        "collect", Path("target-folder"), [Path("a.json"), Path("b.json")],
        Path("target-folder/private/collected"),
    )


@pytest.mark.parametrize(("protocol", "seed", "method_version"), [
    ("producer_diagnostic", 20261021, "pferi.producer_preparation.1"),
    ("producer_reference_check", 20261022, "pferi.producer_reference_preparation.1"),
])
def test_producer_preparation_preserves_gaps_and_exports_only_anonymous_inputs(
    tmp_path, protocol, seed, method_version,
):
    from pferi.annotation_producer import load_producer_input
    from pferi.data.review_materials import prepare_producer_input, build_producer_bundle

    config, closed, rows, image_root, metadata, exposure = _fixture(tmp_path / "resources", measurability=True)
    before = exposure.read_bytes()
    protected_inputs = [config, closed, metadata, exposure, *image_root.rglob("*.png")]
    protected_hashes = {path: sha256_file(path) for path in protected_inputs}
    target = tmp_path / protocol
    receipt = prepare_producer_input(config, target, closed_input_path=closed, protocol=protocol)
    assert exposure.read_bytes() == before
    assert receipt["protocol"] == protocol
    assert receipt["method_version"] == method_version
    assert receipt["seed"] == seed
    validated = load_producer_input(target / "cloud")
    source_record = json.loads((Path(__file__).resolve().parents[1] / "sources/pferi_strategy_research.json").read_text())
    assert validated["prompt_sha256"] == source_record["literature_package"]["retrieval"]["producer_reference_diagnostic_proposal"]["prompt_sha256"]
    assert len(validated["cases"]) == 24
    assert sum(case["stream"] for case in validated["cases"]) == 6
    assert receipt["planned_cases"] == len(receipt["planned_slots"]) == 24
    assert receipt["selection_gaps"]
    snapshot = (target / "cloud/protocol.txt").read_bytes()
    root = Path(__file__).resolve().parents[1]
    if protocol == "producer_diagnostic":
        frozen = (root / "local_data/learning/producer_diagnostic/cloud/protocol.txt").read_bytes()
        prd = (root / "prd/pferi.md").read_text(encoding="utf-8")
        heading = "#### Proposed producer/reference diagnostic\n"
        active = (heading + prd.split(heading, 1)[1].split("**Authorized reference recovery", 1)[0]).encode()
        assert frozen != active
        assert snapshot == frozen
    else:
        prd = (root / "prd/pferi.md").read_text(encoding="utf-8")
        heading = "#### Proposed producer/reference diagnostic\n"
        assert snapshot == (heading + prd.split(heading, 1)[1].split("**Authorized reference recovery", 1)[0]).encode()
    assert f"seed `{seed}`".encode() in snapshot
    assert {path: sha256_file(path) for path in protected_inputs} == protected_hashes
    learning = _read_bundle(target)
    assert receipt["selected_cases"] == len(learning["cases"])
    assert all(case["judgments"] == [] and case["resolution"] is None for case in learning["cases"])
    selected_ids = {image["image_id"] for case in learning["cases"] for image in case["images"].values()}
    assert not selected_ids.intersection(json.loads(before)["image_ids"])
    closed_ids = {value for pair in json.loads(closed.read_text())["truth_snapshot"] for value in pair["image_ids"].values()}
    assert not selected_ids.intersection(closed_ids)
    rows_by_image = {Path(row["path"]).stem: row for row in rows}
    selected_rows = [rows_by_image[image_id] for image_id in selected_ids]
    assert all(row["unique_name"] in json.loads(before)["individual_ids"] for row in selected_rows)
    groups = [(row["source"], row["encounter"]) for row in selected_rows]
    assert len(groups) == len(set(groups))
    selected_image_ids = [image["image_id"] for case in learning["cases"] for image in case["images"].values()]
    assert len(selected_image_ids) == len(set(selected_image_ids))
    identity_cases = {}
    for case in learning["cases"]:
        pair_rows = [rows_by_image[image["image_id"]] for image in case["images"].values()]
        assert pair_rows[0]["source"] == pair_rows[1]["source"]
        for row in pair_rows:
            identity_cases.setdefault(row["unique_name"], set()).add(case["case_id"])
        if case["identity_reference"]["label"] == "SAME":
            assert pair_rows[0]["unique_name"] == pair_rows[1]["unique_name"]
            assert pair_rows[0]["encounter"] != pair_rows[1]["encounter"]
        else:
            assert pair_rows[0]["unique_name"] != pair_rows[1]["unique_name"]
    assert all(len(case_ids) == 1 for case_ids in identity_cases.values())
    second = tmp_path / f"{protocol}_again"
    prepare_producer_input(config, second, closed_input_path=closed, protocol=protocol)
    assert _selection_signature(_read_bundle(second)) == _selection_signature(learning)
    assert exposure.read_bytes() == before
    assert {path: sha256_file(path) for path in protected_inputs} == protected_hashes
    archive_path = tmp_path / "producer.zip"
    with pytest.raises(ValueError, match="register.*exposure"):
        build_producer_bundle(archive_path, preparation_folder=target)
    assert not archive_path.exists()
    register_qualification_exposure(target)
    manifest = build_producer_bundle(archive_path, preparation_folder=target)
    assert manifest["status"] == "INPUT_INCLUDED"
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        assert "pferi-producer/producer_input/input.json" in names
        assert not any("private/" in name or "history/" in name or "__pycache__" in name for name in names)
        for name, digest in manifest["members"].items():
            assert hashlib.sha256(archive.read(f"pferi-producer/{name}")).hexdigest() == digest
        public = archive.read("pferi-producer/producer_input/input.json").decode()
        assert "individual_id" not in public and "identity_reference" not in public
    with pytest.raises(FileExistsError):
        prepare_producer_input(config, target, closed_input_path=closed, protocol=protocol)
    with pytest.raises(FileExistsError):
        build_producer_bundle(archive_path)


def test_producer_preparation_rejects_unknown_protocol_before_output(tmp_path):
    from pferi.data.review_materials import prepare_producer_input

    target = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="unsupported producer protocol"):
        prepare_producer_input(tmp_path / "missing.yaml", target, protocol="retired_protocol")
    assert not target.exists()


def test_fresh_producer_rejects_wrong_candidate_seed_even_when_seed_appears_elsewhere(monkeypatch, tmp_path):
    from pferi.data import review_materials

    config, closed, _, image_root, metadata, exposure = _fixture(
        tmp_path / "resources", measurability=True,
    )
    protected_inputs = [config, closed, metadata, exposure, *image_root.rglob("*.png")]
    protected_hashes = {path: sha256_file(path) for path in protected_inputs}
    project_root = Path(review_materials.__file__).resolve().parents[3]
    prd_path = project_root / "prd/pferi.md"
    original_read_text = Path.read_text
    prd_text = original_read_text(prd_path, encoding="utf-8")
    heading = "#### Proposed producer/reference diagnostic\n"
    active_section = heading + prd_text.split(heading, 1)[1].split("**Authorized reference recovery", 1)[0]
    wrong_section = active_section.replace("use seed `20261022`", "use seed `20261021`", 1)
    assert wrong_section != active_section
    assert "seed `20261022`" in wrong_section
    wrong_prd = prd_text.replace(active_section, wrong_section, 1)

    def read_text(path, *args, **kwargs):
        if Path(path).resolve() == prd_path.resolve():
            return wrong_prd
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    target = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="Candidate pool row.*20261022"):
        review_materials.prepare_producer_input(
            config, target, closed_input_path=closed, protocol="producer_reference_check",
        )
    assert not target.exists()
    assert {path: sha256_file(path) for path in protected_inputs} == protected_hashes


def test_producer_software_bundle_contains_no_photos(tmp_path):
    from pferi.data.review_materials import build_producer_bundle

    archive_path = tmp_path / "software.zip"
    manifest = build_producer_bundle(archive_path)
    assert manifest["status"] == "SOFTWARE_ONLY_NEEDS_INPUT"
    assert manifest["training_status"].startswith("HOLD")
    assert not any(name.startswith("producer_input/") or name.endswith(".png") for name in manifest["members"])


def test_producer_crop_failures_keep_slots_without_partial_image_export(tmp_path):
    from pferi.annotation_producer import load_producer_input
    from pferi.data.review_materials import prepare_producer_input

    config, closed, *_ = _fixture(tmp_path / "resources", measurability=True, invalid_source="snpa")
    target = tmp_path / "producer"
    receipt = prepare_producer_input(config, target, closed_input_path=closed)
    assert receipt["status"] == "DELIVERY_FAILURES"
    data = load_producer_input(target / "cloud")
    assert len(data["cases"]) == 24
    failed_ids = {case["case_id"] for case in data["cases"] if case["technical_failure"]}
    assert not any(path.stem.rsplit("_", 1)[0] in failed_ids for path in (target / "cloud/images").iterdir())
    assert any(case["technical_failure"] for case in _read_bundle(target)["cases"])


def test_producer_cli_defaults_protocol_and_forwards_output_before_registration(monkeypatch, tmp_path, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_review.py"
    spec = importlib.util.spec_from_file_location("producer_preparation_cli_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    operations = []
    monkeypatch.setattr(
        module, "prepare_producer_input",
        lambda config, output, *, protocol: operations.append(("prepare", config, output, protocol))
        or {"status": "PREPARED"},
    )
    monkeypatch.setattr(module, "register_qualification_exposure", lambda folder: operations.append(("exposure", folder)))
    root = script.parents[1]
    legacy = root / "local_data/learning/producer_diagnostic"
    assert module.main(["producer-input"]) == 0
    assert operations == [
        ("prepare", root / "configs/resources.yaml", legacy, "producer_diagnostic"),
        ("exposure", legacy),
    ]
    assert json.loads(capsys.readouterr().out)["exposure_registered"] is True
    operations.clear()

    fresh = root / "local_data/learning/producer_reference_check"
    assert module.main(["producer-input", "--protocol", "producer_reference_check"]) == 0
    assert operations == [
        ("prepare", root / "configs/resources.yaml", fresh, "producer_reference_check"),
        ("exposure", fresh),
    ]
    json.loads(capsys.readouterr().out)
    operations.clear()

    explicit = tmp_path / "prepared"
    assert module.main([
        "producer-input", "--protocol", "producer_reference_check", "--output", str(explicit),
    ]) == 0
    assert operations == [
        ("prepare", root / "configs/resources.yaml", explicit, "producer_reference_check"),
        ("exposure", explicit),
    ]
    json.loads(capsys.readouterr().out)


def _component_review_source(tmp_path):
    from pferi.annotation_producer import run_producer
    from pferi.data.review_materials import prepare_producer_input

    config, closed, *_ = _fixture(tmp_path / "resources", measurability=True)
    preparation = tmp_path / "producer-preparation"
    prepare_producer_input(
        config, preparation, closed_input_path=closed, protocol="producer_reference_check",
    )

    def generate(image_a, image_b, _prompt):
        def image_result(image):
            width, height = image.size
            return {
                "visibility": "YES", "detail": "YES",
                "region_pixels": [width * 0.1, height * 0.1, width * 0.9, height * 0.9],
                "torso_portion": "synthetic geometric patch",
                "detail_basis": "synthetic geometric marks are separated",
            }

        return json.dumps({
            "a": image_result(image_a), "b": image_result(image_b),
            "same_side": "YES", "side_basis": "synthetic geometry",
            "common_extent": "UNKNOWN", "extent_basis": "synthetic geometry has no anatomy",
        })

    run = tmp_path / "saved-run"
    run_producer(
        preparation / "cloud", run, tmp_path / "model-cache",
        generate=generate, version=2,
    )
    return preparation, run


def test_component_review_prepares_blind_packets_from_current_saved_run(tmp_path):
    from pferi.data.review_materials import prepare_component_review

    preparation, run = _component_review_source(tmp_path)
    output = tmp_path / "component-review"
    result = prepare_component_review(preparation, run, output)

    assert result["status"] == "PREPARED"
    assert result["stream_case_count"] == 6
    assert result["challenge_case_count"] <= 6
    assert result["case_count"] == result["stream_case_count"] + result["challenge_case_count"]
    source = json.loads((output / "private/source.json").read_text(encoding="utf-8"))
    assert source["preparation"]["protocol"] == "producer_reference_check"
    assert source["run"]["status"] == "COMPLETED"
    assert source["run"]["execution_mode"] == "SOFTWARE_TEST_ONLY"
    assert source["selection"]["stream_case_ids"]
    assert len(source["selection"]["challenge_case_ids"]) == result["challenge_case_count"]
    for assessor in ("assessor_a", "assessor_b"):
        packet = json.loads((output / "primary" / assessor / "packet.json").read_text(encoding="utf-8"))
        assert packet["phase"] == "PRIMARY"
        assert packet["primary_seal_sha256"] is None
        assert len(packet["cases"]) == result["case_count"]
        assert all(case["regions"] is None and case["previous"] is None for case in packet["cases"])
        assert "provider_reference_class" not in json.dumps(packet)

    with pytest.raises(FileExistsError):
        prepare_component_review(preparation, run, output)


def test_component_review_reopens_only_own_original_answers_without_overwriting(tmp_path):
    from pferi.data.review_materials import prepare_component_review, reopen_component_review

    preparation, run = _component_review_source(tmp_path)
    output = tmp_path / "component-review"
    prepare_component_review(preparation, run, output)
    paths, original_pages = [], {}
    for assessor in ("assessor_a", "assessor_b"):
        public = output / "primary" / assessor
        packet = json.loads((public / "packet.json").read_text())
        original_pages[assessor] = (public / "index.html").read_bytes()
        components = {key: None for key in (
            "visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent",
        )}
        components["visibility_a"] = {"state": "NO", "basis": f"Own note {assessor}", "reuse_confirmed": False}
        components["detail_a"] = {"state": "NO", "basis": "Preserved contradiction", "reuse_confirmed": False}
        answer = {
            "schema_version": "pferi.component_review_answers.1",
            "packet_id": packet["packet_id"], "assessor_id": assessor, "phase": "PRIMARY",
            "session_wall_seconds": 1211,
            "judgments": [{
                "case_id": packet["cases"][0]["case_id"], "prior_exposure": "NO", "recognition": None,
                "regions": {"a": [0.1, 0.2, 0.5, 0.6], "b": None},
                "region_support": {"a": None, "b": None},
                "components": components, "technical_failure": None,
            }],
        }
        path = tmp_path / f"{assessor}.json"
        path.write_text(json.dumps(answer))
        paths.append(path)
    result = reopen_component_review(output, paths)
    assert result["timing_mode"] == "UNTIMED"
    continuation = output / "continuation"
    receipt = json.loads((continuation / "private/preparation.json").read_text())
    assert receipt["independent_first_pass"] is False
    assert receipt["annotation_cost_measured"] is False
    for assessor, original in zip(("assessor_a", "assessor_b"), paths):
        assert (output / "primary" / assessor / "index.html").read_bytes() == original_pages[assessor]
        assert (continuation / "private" / f"answers_{assessor}.json").read_bytes() == original.read_bytes()
        page = (continuation / assessor / "index.html").read_text()
        other = "assessor_b" if assessor == "assessor_a" else "assessor_a"
        assert f"Own note {assessor}" in page and f"Own note {other}" not in page
        assert "Preserved contradiction" in page
        assert "session_wall_seconds" not in page and "time_limit_seconds" not in page
        binding = receipt["assessors"][assessor]
        assert sha256_file(continuation / binding["archive_path"]) == binding["archive_sha256"]
        with zipfile.ZipFile(continuation / binding["archive_path"]) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == {"index.html", *(
                f"images/{path.name}" for path in (continuation / assessor / "images").iterdir()
            )}
    with pytest.raises(FileExistsError):
        reopen_component_review(output, paths)


def _witness_mask_rle(*edges, interior=False, size=(5, 6)):
    height, width = size
    mask = np.zeros((height, width), dtype=bool)
    for edge in edges:
        if edge == "top":
            mask[0, width // 2] = True
        elif edge == "bottom":
            mask[-1, width // 2] = True
        elif edge == "left":
            mask[height // 2, 0] = True
        elif edge == "right":
            mask[height // 2, -1] = True
        else:
            raise ValueError(f"unknown synthetic border {edge!r}")
    if interior:
        mask[height // 2, width // 2] = True
    previous, run, counts = False, 0, []
    for value in mask.reshape(-1, order="F"):
        if bool(value) == previous:
            run += 1
        else:
            counts.append(run)
            run, previous = 1, bool(value)
    counts.append(run)
    return json.dumps({"size": [height, width], "counts": counts})


def _write_witness_plan(tmp_path, config, pairs, *, mask_hash_overrides=None):
    from pferi import risk_preparation as risk
    from pferi.data import risk as risk_data
    from pferi.data import review_materials

    context = review_materials._load_context(config, include_closed=False)
    inventory = {row["image_id"]: row for row in context["inventory"]["images"]}
    selected_ids = {image_id for _, left, right in pairs for image_id in (left, right)}
    plan_images = {}
    group_roles = {}
    for image_id in selected_ids:
        row = inventory[image_id]
        provider = context["provider_rows"][image_id]
        mask_text = provider["mask"]
        group_id = f"rg_{row['individual_id']}"
        group_roles[group_id] = "FIT"
        plan_images[image_id] = {
            "image_id": image_id, "source_path": row["source_path"],
            "individual_id": row["individual_id"], "source": row["source"],
            "encounter_id": row["encounter_id"], "group_id": group_id,
            "role": "FIT", "metadata_eligible": True,
            "source_image_sha256": sha256_file(context["image_root"] / row["source_path"]),
            "mask_sha256": (mask_hash_overrides or {}).get(
                image_id, hashlib.sha256(mask_text.encode("utf-8")).hexdigest(),
            ),
            "mask_text": mask_text,
        }
    plan_pairs = [{
        "pair_id": pair_id, "image_a": left, "image_b": right, "role": "FIT",
        "identity_reference": index % 2, "score": 0.25 + index, "proposal": index % 2,
        "error_target": index % 2, "target_status": "SYNTHETIC_TEST_ONLY", "weight": 1,
    } for index, (pair_id, left, right) in enumerate(pairs)]
    selection_path = tmp_path / "witness-selection.json"
    selection_path.write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    manifest = {
        **context["inputs"],
        "selection": {"path": str(selection_path.resolve()), "sha256": sha256_file(selection_path)},
    }
    plan = {
        "schema_version": risk_data.PLAN_SCHEMA,
        "input_condition": "SYNTHETIC_TEST_ONLY",
        "input_manifest": manifest,
        "image_root": str(context["image_root"]),
        "model_cache": str(context["model_cache"]),
        "images": plan_images, "pairs": plan_pairs, "group_roles": group_roles,
        "extraction_max_seconds": 600, "training_run_admitted": False,
        "source_scope": "SYNTHETIC_TEST_ONLY",
    }
    folder = tmp_path / "risk-plan"
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    run = risk._write_run(
        folder, "prepare", "COMPLETED", {"plan.json"}, input_manifest=manifest,
        implementation_bindings=risk._implementation_bindings(risk._root()),
    )
    risk._save_report(folder, run)
    return folder, inventory


def _set_witness_masks(metadata, rows, masks):
    for row in rows:
        image_name = Path(row["path"]).stem
        if image_name in masks:
            row["mask"] = masks[image_name]
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_reference_witness_exclusions_read_prepared_bundles_and_detail_trials(tmp_path):
    from pferi.data.review_materials import _reference_witness_exclusions

    root = tmp_path / "repository"
    for protocol, image_id in (
        ("qualification", "qualification-image"),
        ("measurability", "measurability-image"),
        ("producer_reference_check", "producer-image"),
    ):
        path = root / "local_data/learning" / protocol / "private/learning.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "schema_version": "pferi.learning.1",
            "cases": [{"images": {"a": {"image_id": image_id}, "b": {"image_id": "shared-image"}}}],
        }), encoding="utf-8")
    detail = root / "local_data/learning/detail_trial/private/preparation.json"
    detail.parent.mkdir(parents=True, exist_ok=True)
    detail.write_text(json.dumps({
        "schema_version": "pferi.detail_trial_preparation.1",
        "selected_cases": [{"image_id": "detail-image"}, {"image_id": "shared-image"}],
    }), encoding="utf-8")

    excluded, sources = _reference_witness_exclusions(root)
    assert excluded == {
        "qualification-image", "measurability-image", "producer-image", "detail-image", "shared-image",
    }
    assert len(sources) == 4
    assert all(source["sha256"] == sha256_file(Path(source["path"])) for source in sources)


def test_reference_witness_nomination_uses_original_frame_strata_and_exclusions(monkeypatch, tmp_path):
    from pferi.data import review_materials
    from pferi.data.review_materials import nominate_reference_witnesses

    config, _, rows, _, metadata, _ = _fixture(tmp_path / "resources")
    names = {
        "same_a": "foe_bohemia_same_1", "same_b": "foe_bohemia_same_2",
        "reuse": "foe_bohemia_different_1", "other_a": "foe_carpaths_different_1",
        "other_b": "foe_carpaths_different_2", "interior_a": "snpa_same_1",
        "interior_b": "snpa_different_1", "excluded_a": "snpa_reserve_1",
        "excluded_b": "snpa_reserve_2",
    }
    image_ids = {key: names[key] for key in names}
    _set_witness_masks(metadata, rows, {
        names["same_a"]: _witness_mask_rle("left", "top"),
        names["same_b"]: _witness_mask_rle("right", "bottom"),
        names["reuse"]: _witness_mask_rle(interior=True),
        names["other_a"]: _witness_mask_rle("top", interior=True),
        names["other_b"]: _witness_mask_rle(interior=True),
        names["interior_a"]: _witness_mask_rle(interior=True),
        names["interior_b"]: _witness_mask_rle(interior=True),
        names["excluded_a"]: _witness_mask_rle(interior=True),
        names["excluded_b"]: _witness_mask_rle(interior=True),
    })
    pairs = [
        ("fit_comp_same_group", image_ids["same_a"], image_ids["same_b"]),
        ("fit_other_reused_group", image_ids["same_a"], image_ids["reuse"]),
        ("fit_other", image_ids["other_a"], image_ids["other_b"]),
        ("fit_none", image_ids["interior_a"], image_ids["interior_b"]),
        ("fit_prior_exposure", image_ids["excluded_a"], image_ids["excluded_b"]),
    ]
    plan_folder, _ = _write_witness_plan(tmp_path, config, pairs)
    exclusion_source = tmp_path / "synthetic-exclusion.json"
    exclusion_source.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        review_materials, "_reference_witness_exclusions",
        lambda _root: ({image_ids["excluded_a"]}, [{
            "path": str(exclusion_source), "sha256": sha256_file(exclusion_source),
            "image_ids": [image_ids["excluded_a"]],
        }]),
    )

    output = tmp_path / "witness-nomination"
    report = nominate_reference_witnesses(config, plan_folder, output)
    nomination = json.loads((output / "nomination.json").read_text(encoding="utf-8"))
    selected = {case["pair_id"]: case for case in nomination["selected_cases"]}
    candidates = {candidate["pair_id"]: candidate for candidate in nomination["candidates"]}

    assert set(selected) == {"fit_comp_same_group", "fit_other", "fit_none"}
    assert candidates["fit_other_reused_group"]["status"] == "SKIPPED_DEPENDENCY_REUSE"
    assert nomination["exclusions"]["excluded_fit_pair_count"] == 1
    assert nomination["exclusions"]["excluded_fit_pairs"] == [{
        "pair_id": "fit_prior_exposure", "image_ids": [image_ids["excluded_a"]],
    }]
    assert selected["fit_comp_same_group"]["stratum"] == "complementary_horizontal_border_contacts"
    assert selected["fit_comp_same_group"]["images"]["a"]["group_id"] == selected[
        "fit_comp_same_group"]["images"]["b"]["group_id"]
    assert selected["fit_comp_same_group"]["images"]["a"]["border_contacts"] == ["top", "left"]
    assert selected["fit_comp_same_group"]["images"]["b"]["border_contacts"] == ["bottom", "right"]
    interior_id = image_ids["interior_a"]
    assert nomination["image_geometry"][interior_id]["border_contacts"] == []
    assert nomination["image_geometry"][interior_id]["bbox_xyxy_exclusive"] == [3, 2, 4, 3]
    used_image_ids, used_group_ids = set(), set()
    for case in nomination["selected_cases"]:
        case_images = {image["image_id"] for image in case["images"].values()}
        case_groups = {image["group_id"] for image in case["images"].values()}
        assert not case_images & used_image_ids
        assert not case_groups & used_group_ids
        used_image_ids.update(case_images)
        used_group_ids.update(case_groups)
    assert "mask_text" not in json.dumps(nomination)
    assert not list(output.rglob("*.png"))
    assert report["selected_case_count"] == 3
    assert report["nomination"]["sha256"] == sha256_file(output / "nomination.json")
    assert {path.name for path in output.iterdir()} == {"nomination.json", "report.json"}


def test_reference_witness_nomination_is_seeded_capped_and_reports_observed_shortfalls(monkeypatch, tmp_path):
    from pferi.data import review_materials
    from pferi.data.review_materials import nominate_reference_witnesses

    config, _, rows, _, _, _ = _fixture(tmp_path / "resources")
    pairs = []
    for source in SOURCES:
        pairs.extend([
            (f"fit_{source}_a", f"{source}_same_1", f"{source}_different_1"),
            (f"fit_{source}_b", f"{source}_different_2", f"{source}_reserve_1"),
        ])
    plan_folder, _ = _write_witness_plan(tmp_path, config, pairs)
    monkeypatch.setattr(review_materials, "_reference_witness_exclusions", lambda _root: (set(), []))

    first, second = tmp_path / "witness-first", tmp_path / "witness-second"
    first_report = nominate_reference_witnesses(config, plan_folder, first)
    nominate_reference_witnesses(config, plan_folder, second)
    first_data = json.loads((first / "nomination.json").read_text(encoding="utf-8"))
    second_data = json.loads((second / "nomination.json").read_text(encoding="utf-8"))

    first_ids = [case["pair_id"] for case in first_data["selected_cases"]]
    second_ids = [case["pair_id"] for case in second_data["selected_cases"]]
    assert first_ids == second_ids
    assert len(first_ids) == 4
    assert first_data["selected_by_stratum"] == {
        "complementary_horizontal_border_contacts": 0,
        "other_border_contacts": 0,
        "no_border_contacts": 4,
    }
    assert first_data["capacity_shortfalls"]["no_border_contacts"] == {
        "requested": 4, "selected": 4, "shortfall": 0,
    }
    assert first_data["capacity_shortfalls"]["other_border_contacts"]["shortfall"] == 4
    assert first_report["status"] == "NOMINATED_WITH_CAPACITY_SHORTFALLS"
    assert sum(row["status"] == "SKIPPED_STRATUM_CAP" for row in first_data["candidates"]) == 2
    assert len({image["image_id"] for case in first_data["selected_cases"] for image in case["images"].values()}) == 8
    assert len({image["group_id"] for case in first_data["selected_cases"] for image in case["images"].values()}) == 8


def test_reference_witness_nomination_records_canvas_failure_and_stops_on_hash_drift(monkeypatch, tmp_path):
    from pferi.data import review_materials
    from pferi.data.review_materials import nominate_reference_witnesses

    config, _, rows, image_root, metadata, _ = _fixture(tmp_path / "resources")
    bad_id, good_id = "foe_bohemia_same_1", "foe_bohemia_same_2"
    _set_witness_masks(metadata, rows, {bad_id: _witness_mask_rle("left", size=(4, 6))})
    pair = [("fit_bad_canvas", bad_id, good_id)]
    plan_folder, inventory = _write_witness_plan(tmp_path, config, pair)
    monkeypatch.setattr(review_materials, "_reference_witness_exclusions", lambda _root: (set(), []))

    output = tmp_path / "bad-canvas"
    report = nominate_reference_witnesses(config, plan_folder, output)
    nomination = json.loads((output / "nomination.json").read_text(encoding="utf-8"))
    assert report["status"] == "NO_CANDIDATES"
    assert nomination["candidates"][0]["status"] == "TECHNICAL_FAILURE"
    assert nomination["image_geometry"][bad_id]["technical_failure"][0]["stage"] == "mask_validation"
    assert nomination["image_geometry"][bad_id]["bbox_xyxy_exclusive"] is None

    changed = image_root / inventory[good_id]["source_path"]
    Image.fromarray(np.zeros((5, 6, 3), dtype=np.uint8), mode="RGB").save(changed)
    with pytest.raises(ValueError, match="source image changed"):
        nominate_reference_witnesses(config, plan_folder, tmp_path / "changed-source")
    assert not (tmp_path / "changed-source").exists()


def test_reference_witness_nomination_rejects_plan_mask_hash_drift(monkeypatch, tmp_path):
    from pferi.data import review_materials
    from pferi.data.review_materials import nominate_reference_witnesses

    config, _, _, _, _, _ = _fixture(tmp_path / "resources")
    plan_folder, _ = _write_witness_plan(
        tmp_path, config, [("fit_bad_mask_hash", "foe_bohemia_same_1", "foe_bohemia_same_2")],
        mask_hash_overrides={"foe_bohemia_same_1": "0" * 64},
    )
    monkeypatch.setattr(review_materials, "_reference_witness_exclusions", lambda _root: (set(), []))

    with pytest.raises(ValueError, match="source mask changed"):
        nominate_reference_witnesses(config, plan_folder, tmp_path / "changed-mask-hash")
    assert not (tmp_path / "changed-mask-hash").exists()


def test_witness_supervisor_retains_failure_and_refuses_repeat(monkeypatch, tmp_path):
    from pferi import component_check_run
    from pferi.data.review_materials import run_reference_witness_step, reference_witness_worker

    config, *_ = _fixture(tmp_path / "resources")
    parent = tmp_path / "plan"
    parent.mkdir()
    for name in ("plan.json", "run.json"):
        (parent / name).write_text("{}")
    def fail(*args, **kwargs):
        raise TimeoutError("observed test deadline")
    monkeypatch.setattr(component_check_run, "_bounded_process", fail)
    output = tmp_path / "witness"
    with pytest.raises(TimeoutError, match="observed test deadline"):
        run_reference_witness_step("nomination", config, parent, output)
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "FAILED"
    assert run["first_failure"] == {"type": "TimeoutError", "message": "observed test deadline"}
    assert (parent / "plan.json").read_text() == "{}"
    with pytest.raises(FileExistsError):
        run_reference_witness_step("nomination", config, parent, output)
    with pytest.raises(ValueError, match="active parent supervisor"):
        reference_witness_worker("nomination", config, parent, output / "nomination")


def test_witness_preserves_historical_config_and_rejects_current_source_path_drift(monkeypatch, tmp_path):
    from pferi.data import review_materials

    config, _, _, _, metadata, _ = _fixture(tmp_path / "resources")
    plan, _ = _write_witness_plan(tmp_path, config, [
        ("fit", "foe_bohemia_same_1", "foe_bohemia_same_2"),
    ])
    frozen_config_hash = sha256_file(config)
    frozen_plan_hash = sha256_file(plan / "plan.json")
    config.write_text(config.read_text() + "\n# Current unrelated configuration change\n")
    monkeypatch.setattr(review_materials, "_reference_witness_exclusions", lambda _: (set(), []))
    report = review_materials.nominate_reference_witnesses(config, plan, tmp_path / "allowed")
    provenance = report["provenance"]
    assert provenance["current_config_sha256"] == sha256_file(config) != frozen_config_hash
    assert provenance["frozen_plan"]["input_manifest"]["resources_config"]["sha256"] == frozen_config_hash
    assert sha256_file(plan / "plan.json") == frozen_plan_hash
    relocated = tmp_path / "relocated.csv"
    relocated.write_bytes(metadata.read_bytes())
    config.write_text(config.read_text().replace(str(metadata), str(relocated)))
    with pytest.raises(ValueError, match="current metadata_csv path or hash differs"):
        review_materials.nominate_reference_witnesses(config, plan, tmp_path / "rejected")


def test_witness_completion_receipt_cannot_turn_oversize_output_into_success(monkeypatch, tmp_path):
    from pferi import component_check_run
    from pferi.data.review_materials import run_reference_witness_step

    config, *_ = _fixture(tmp_path / "resources")
    parent = tmp_path / "plan"
    parent.mkdir()
    for name in ("plan.json", "run.json"):
        (parent / name).write_text("{}")
    def complete(command, log_folder, seconds, **limits):
        stage = log_folder.parent / "nomination"
        stage.mkdir()
        (stage / "payload").write_bytes(b"0" * limits["output_limit"])
        return {"elapsed_seconds": 0.1}
    monkeypatch.setattr(component_check_run, "_bounded_process", complete)
    output = tmp_path / "witness"
    with pytest.raises(OSError, match="completion receipt exceeded byte limit"):
        run_reference_witness_step("nomination", config, parent, output)
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "FAILED" and run["first_failure"]["type"] == "OSError"
    assert (output / "nomination/payload").stat().st_size == 10 * 1024**2


def test_witness_region_packet_binds_pixels_without_disclosing_pairs(monkeypatch, tmp_path):
    from pferi.data import review_materials

    config, *_ = _fixture(tmp_path / "resources")
    plan, _ = _write_witness_plan(tmp_path, config, [
        ("private_pair", "foe_bohemia_same_1", "foe_bohemia_same_2"),
        ("other_private_pair", "foe_carpaths_same_1", "foe_carpaths_same_2"),
    ])
    monkeypatch.setattr(review_materials, "_reference_witness_exclusions", lambda _: (set(), []))
    nom_root = tmp_path / "nomination_run"
    nomination = nom_root / "nomination"
    review_materials.nominate_reference_witnesses(config, plan, nomination)
    (nom_root / "run.json").write_text(json.dumps({
        "schema_version": "pferi.reference_witness_run.1", "stage": "nomination",
        "status": "COMPLETED", "output_directory": str(nom_root),
        "artifacts_sha256": {f"nomination/{name}": sha256_file(nomination / name)
                             for name in ("nomination.json", "report.json")},
    }))
    package = tmp_path / "package"
    package.mkdir()
    (package / "run.json").write_text(json.dumps({
        "pipeline_version": "SYNTHETIC_TEST", "generated_at_utc": "TEST", "git_commit": "TEST",
        "config_sha256": sha256_file(config), "implementation_sha256": "TEST",
    }))
    output = package / "regions"
    receipt = review_materials.prepare_reference_witness_regions(config, nomination, output)
    assert receipt["image_count"] == 4 and receipt["training_targets_created"] == 0
    assert receipt["nomination_run"]["sha256"] == sha256_file(nom_root / "run.json")
    delivered = {}
    for assessor_id in ("assessor_a", "assessor_b"):
        packet = json.loads((output / assessor_id / "packet.json").read_text())
        assert len(packet["images"]) == 2
        assert set(packet["images"][0]) == {"item_id", "asset", "width", "height"}
        assert "private_pair" not in (output / assessor_id / "index.html").read_text()
        assert "foe_bohemia_same" not in json.dumps(packet)
        delivered[assessor_id] = set()
        pair_ids = []
        for item in packet["images"]:
            binding = receipt["image_bindings"][item["item_id"]]
            assert binding["assessor_id"] == assessor_id
            pair_ids.append(binding["pair_id"])
            delivered[assessor_id].add(binding["image_id"])
            asset = output / assessor_id / item["asset"]
            assert sha256_file(asset) == binding["asset_sha256"]
            with Image.open(asset) as image:
                assert image.size == (4, 3)
                assert image.info == {}
        assert sorted(pair_ids) == ["other_private_pair", "private_pair"]
    assert not delivered["assessor_a"] & delivered["assessor_b"]
    assert delivered["assessor_a"] | delivered["assessor_b"] == {
        "foe_bohemia_same_1", "foe_bohemia_same_2", "foe_carpaths_same_1", "foe_carpaths_same_2",
    }
    with (nomination / "nomination.json").open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="nomination artifact changed"):
        review_materials.prepare_reference_witness_regions(config, nomination, package / "refused")


def test_witness_review_uses_frozen_regions_and_remaining_budgets_without_peer_answers(monkeypatch, tmp_path):
    from pferi.data import review_answers, review_materials

    config, *_ = _fixture(tmp_path / "resources")
    source = tmp_path / "source"
    source.mkdir()
    records = []
    for index in range(4):
        asset = source / f"{index}.png"
        Image.new("RGB", (6, 5), (40 + index, 20, 10)).save(asset)
        records.append({"item_id": f"private_image_{index}", "pair_id": f"private_pair_{index // 2}",
                        "canonical_role": ("a", "b")[index % 2], "region": [0.1, 0.2, 0.8, 0.9],
                        "support": "SECRET_PEER_ANSWER", "usable_for_review": True,
                        "source_asset": {"path": asset.name, "sha256": sha256_file(asset), "width": 6, "height": 5}})
    collection = {"eligible_for_further_review": True, "preparation_folder": str(source),
                  "config_sha256": sha256_file(config), "records": records,
                  "assessors": {"assessor_a": {"total_assessor_seconds": 629.531, "remaining_budget_seconds": 2070.469},
                                "assessor_b": {"total_assessor_seconds": 175.714, "remaining_budget_seconds": 2524.286}}}
    sealed = tmp_path / "collection"
    sealed.mkdir()
    (sealed / "collection.json").write_text(json.dumps(collection))
    monkeypatch.setattr(review_answers, "load_witness_region_collection", lambda _: collection)
    output = tmp_path / "review_run"
    output.mkdir()
    (output / "run.json").write_text(json.dumps({
        "pipeline_version": "SYNTHETIC_TEST", "git_commit": "TEST", "generated_at_utc": "TEST",
        "config_sha256": sha256_file(config), "input_manifest_sha256": "TEST", "implementation_sha256": "TEST",
    }))
    receipt = review_materials.prepare_witness_review(config, sealed, output / "review")
    assert receipt["image_count"] == 4 and receipt["pair_count"] == 2
    assert receipt["training_targets_created"] == 0 and receipt["peer_answers_included"] is False
    for person, timing in collection["assessors"].items():
        folder = output / "review" / person
        packet = json.loads((folder / "packet.json").read_text())
        assert packet["time_limit_seconds"] == timing["remaining_budget_seconds"]
        assert packet["previous_seconds"] + packet["time_limit_seconds"] == 2700
        assert "SECRET_PEER_ANSWER" not in (folder / "index.html").read_text()
        assert "private_image" not in json.dumps(packet) and "private_pair" not in json.dumps(packet)
        image_map = receipt["packets"][person]["image_map"]
        for image in packet["images"]:
            original = next(r for r in records if r["item_id"] == image_map[image["item_id"]]["collection_item_id"])
            assert image["region"] == original["region"]
            assert sha256_file(folder / image["asset"]) == original["source_asset"]["sha256"]
        for case in packet["cases"]:
            assert image_map[case["image_a"]]["pair_id"] == image_map[case["image_b"]]["pair_id"]
            assert {image_map[case[key]]["canonical_role"] for key in ("image_a", "image_b")} == {"a", "b"}
    collection["eligible_for_further_review"] = False
    with pytest.raises(ValueError, match="exhausted"):
        review_materials.prepare_witness_review(config, sealed, output / "refused")
