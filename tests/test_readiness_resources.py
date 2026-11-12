import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest

from pferi.data.legacy import (
    READINESS_COHORTS,
    READINESS_OWNER_RESPONSES,
    READINESS_OWNER_SOURCE_ID,
    READINESS_RESPONSE_FIELDS,
    copy_registered_resources,
    load_readiness_resources,
    render_readiness_image,
    verify_readiness_displays,
)


ROOT = Path(__file__).resolve().parents[1]
INSPECT_SCRIPT = ROOT / "scripts" / "inspect_resources.py"
IMPORT_SCRIPT = ROOT / "scripts" / "import_resources.py"


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _source_png_bytes(values):
    from PIL import Image, PngImagePlugin

    image = Image.new("L", (2, 3))
    image.putdata(values)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("SourceDescription", "preserved source metadata")
    output = BytesIO()
    image.save(output, format="PNG", pnginfo=metadata)
    image.close()
    return output.getvalue()


def _render_png_bytes(source_bytes):
    from PIL import Image, ImageOps

    with Image.open(BytesIO(source_bytes)) as opened:
        converted = ImageOps.exif_transpose(opened).convert("RGB")
        try:
            rendered = Image.new("RGB", converted.size)
            try:
                rendered.paste(converted)
                output = BytesIO()
                rendered.save(output, format="PNG", optimize=False)
                return output.getvalue()
            finally:
                rendered.close()
        finally:
            converted.close()


def _read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _readiness_fixture(tmp_path):
    root = tmp_path / "readiness"
    image_a = _source_png_bytes((0, 30, 60, 90, 120, 150))
    image_bytes = {
        "image_a": image_a,
        "image_a_duplicate": image_a,
        "image_b": _source_png_bytes((10, 45, 85, 125, 175, 225)),
    }
    image_names = {image_id: f"{image_id}.jpg" for image_id in image_bytes}
    frozen_image_root = root / "data/frozen/pferi_v2/lynx-wild/images"
    candidate_image_root = root / "data/candidate-reservoirs/task15i_independent_lynx_v1/images"
    for image_id in ("image_a", "image_b"):
        (frozen_image_root / image_names[image_id]).parent.mkdir(parents=True, exist_ok=True)
        (frozen_image_root / image_names[image_id]).write_bytes(image_bytes[image_id])
        (candidate_image_root / image_names[image_id]).parent.mkdir(parents=True, exist_ok=True)
        (candidate_image_root / image_names[image_id]).write_bytes(image_bytes[image_id])
    (candidate_image_root / image_names["image_a_duplicate"]).write_bytes(image_bytes["image_a_duplicate"])

    for cohort_name, spec in READINESS_COHORTS.items():
        linkage_rows = [
            {
                "review_packet_id": f"{cohort_name}_packet_1",
                "canonical_pair_id": f"{cohort_name}_pair_1",
                "left_image_id": "image_a",
                "right_image_id": "image_b",
                "reviewer_assignment_id": f"{cohort_name}_assignment_1",
            },
            {
                "review_packet_id": f"{cohort_name}_packet_2",
                "canonical_pair_id": f"{cohort_name}_pair_1",
                "left_image_id": "image_a",
                "right_image_id": "image_b",
                "reviewer_assignment_id": f"{cohort_name}_assignment_2",
            },
            {
                "review_packet_id": f"{cohort_name}_packet_3",
                "canonical_pair_id": f"{cohort_name}_pair_2",
                "left_image_id": "image_a_duplicate",
                "right_image_id": "image_b",
                "reviewer_assignment_id": f"{cohort_name}_assignment_3",
            },
            {
                "review_packet_id": f"{cohort_name}_packet_4",
                "canonical_pair_id": f"{cohort_name}_pair_2",
                "left_image_id": "image_a_duplicate",
                "right_image_id": "image_b",
                "reviewer_assignment_id": f"{cohort_name}_assignment_4",
            },
        ]
        _write_csv(
            root / spec["linkage"], linkage_rows,
            ["review_packet_id", "canonical_pair_id", "left_image_id", "right_image_id", "reviewer_assignment_id"],
        )

        asset_rows = []
        reviewer_codes = {reviewer: f"opaque_code_{cohort_name}_{reviewer}" for reviewer in "ABCD"}
        for reviewer in "ABCD":
            for image_id, data in image_bytes.items():
                asset_rows.append({
                    "reviewer_code": reviewer_codes[reviewer],
                    "asset_token": f"{cohort_name}_{reviewer}_{image_id}",
                    "image_id": image_id,
                    "source_content_sha256": _sha(data),
                    "rendered_content_sha256": _sha(_render_png_bytes(data)),
                })
        _write_csv(
            root / spec["asset_map"], asset_rows,
            ["reviewer_code", "asset_token", "image_id", "source_content_sha256", "rendered_content_sha256"],
        )

        assigned_reviewer = {1: "A", 2: "B", 3: "A", 4: "B"}
        assignment_rows = []
        for index, linkage in enumerate(linkage_rows, 1):
            reviewer = assigned_reviewer[index]
            assignment_rows.append({
                "review_packet_id": linkage["review_packet_id"],
                "canonical_pair_id": linkage["canonical_pair_id"],
                "reviewer_assignment_id": linkage["reviewer_assignment_id"],
                "reviewer_code": reviewer_codes[reviewer],
                "left_image_id": linkage["left_image_id"],
                "right_image_id": linkage["right_image_id"],
                "left_asset_token": f"{cohort_name}_{reviewer}_{linkage['left_image_id']}",
                "right_asset_token": f"{cohort_name}_{reviewer}_{linkage['right_image_id']}",
            })
        _write_csv(
            root / spec["assignment"], assignment_rows,
            ["review_packet_id", "canonical_pair_id", "reviewer_assignment_id", "reviewer_code",
             "left_image_id", "right_image_id", "left_asset_token", "right_asset_token"],
        )
        _write_csv(
            root / spec["roster"],
            [{"reviewer_code": reviewer_codes[reviewer], "restricted_person_name": f"reviewer_{reviewer}"}
             for reviewer in "ABCD"],
            ["reviewer_code", "restricted_person_name"],
        )

        if "image_manifest" in spec:
            manifest_rows = [
                {
                    "final_freeze_sha256": _sha(data),
                    "final_freeze_image_path": f"outputs/final_freeze/lynx-wild/images/{image_names['image_a' if image_id == 'image_a_duplicate' else image_id]}",
                }
                for image_id, data in image_bytes.items()
            ]
            _write_csv(
                root / spec["image_manifest"], manifest_rows,
                ["final_freeze_sha256", "final_freeze_image_path"],
            )
        else:
            execution_rows = [
                {
                    "image_id": image_id,
                    "image_path_relative": f"data/candidate-reservoirs/task15i_independent_lynx_v1/images/{image_names[image_id]}",
                    "content_sha256": _sha(data),
                }
                for image_id, data in image_bytes.items()
            ]
            _write_csv(
                root / spec["execution_manifest"], execution_rows,
                ["image_id", "image_path_relative", "content_sha256"],
            )

        for reviewer in "ABCD":
            response_dir = f"reviewer_{reviewer}{spec.get('response_suffix', '')}"
            response_path = root / spec["response_root"] / response_dir / "raw_responses.csv"
            rows = []
            reviewer_packets = {
                "A": [(1, "uncertain", "no"), (3, "review_ready", "no")],
                "B": [(2, "not_review_ready", "yes")],
            }
            for index, decision, technical in reviewer_packets.get(reviewer, []):
                rows.append({
                    "review_packet_id": f"{cohort_name}_packet_{index}",
                    "raw_reviewer_response_id": f"{cohort_name}_{reviewer}_response_{index}",
                    "review_decision": decision,
                    "reason_codes": f"source_reason_code_{index}",
                    "confidence": "medium",
                    "optional_note": "" if index == 1 else "second raw note",
                    "submitted_at_utc": f"2026-07-{25 + index:02d}T12:34:56Z",
                    "technical_problem_flag": technical,
                })
            _write_csv(response_path, rows, sorted(READINESS_RESPONSE_FIELDS))
    return root


def _owner_readiness_fixture(tmp_path):
    root = _readiness_fixture(tmp_path)
    spec = READINESS_COHORTS["development"]
    assignments = _read_csv(root / spec["assignment"])
    assignment_by_packet = {row["review_packet_id"]: row for row in assignments}
    roster = _read_csv(root / spec["roster"])
    reviewer_by_code = {row["reviewer_code"]: row["restricted_person_name"] for row in roster}
    rows = []
    for reviewer in "ABCD":
        response_path = root / spec["response_root"] / f"reviewer_{reviewer}_completed/raw_responses.csv"
        for response in _read_csv(response_path):
            assignment = assignment_by_packet[response["review_packet_id"]]
            rows.append({
                **assignment,
                **response,
                "reviewer_alias": reviewer_by_code[assignment["reviewer_code"]],
            })
    fields = list(assignments[0]) + [
        *sorted(READINESS_RESPONSE_FIELDS - set(assignments[0])), "reviewer_alias",
    ]
    _write_csv(root / READINESS_OWNER_RESPONSES, rows, fields)
    return root


def _remove_historical_readiness_inputs(root):
    for reviewer in "ABCD":
        spec = READINESS_COHORTS["development"]
        response_path = root / spec["response_root"] / f"reviewer_{reviewer}_completed/raw_responses.csv"
        response_path.unlink()

    formal = READINESS_COHORTS["formal"]
    (root / formal["image_manifest"]).unlink()
    shutil.rmtree(root / "artifacts/transfers/pferi_v2/review/formal_reviewer_packages")

    calibration = READINESS_COHORTS["calibration"]
    for name in ("linkage", "asset_map", "assignment", "roster", "execution_manifest"):
        (root / calibration[name]).unlink()
    shutil.rmtree(root / calibration["response_root"])
    shutil.rmtree(root / "archive/pferi_v2/task_runs/model_development/2026-07-27_task15l_calibration_collection_freeze_v1")


def _snapshot(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_readiness_loader_preserves_raw_rows_uncertain_missing_and_image_bindings(tmp_path):
    root = _readiness_fixture(tmp_path)
    before = _snapshot(root)

    resources = load_readiness_resources(root)
    summary = resources["summary"]
    formal = resources["cohorts"]["formal"]
    pair = formal["pairs"][0]
    image = pair["left"]["image"]

    assert _snapshot(root) == before
    assert pair["responses_by_reviewer"]["reviewer_A"][0]["review_decision"] == "uncertain"
    assert pair["responses_by_reviewer"]["reviewer_A"][0]["optional_note"] == ""
    assert pair["responses_by_reviewer"]["reviewer_A"][0]["submitted_at_utc"] == "2026-07-26T12:34:56Z"
    assert pair["response_status_by_packet"]["formal_packet_1"] == "PRESENT"
    assert pair["responses_by_reviewer"]["reviewer_C"] == []
    assert pair["responses_by_reviewer"]["reviewer_B"][0]["review_decision"] == "not_review_ready"
    assert pair["responses_by_reviewer"]["reviewer_B"][0]["technical_problem_flag"] == "yes"
    assert len(formal["pairs"]) == 2
    assert len(pair["raw_linkages"]) == 2
    assert formal["pairs"][1]["responses_by_reviewer"]["reviewer_A"][0]["review_decision"] == "review_ready"
    assert formal["pairs"][1]["response_status_by_packet"]["formal_packet_4"] == "MISSING"
    assert image["source_input_status"] == "SOURCE_INPUT_VERIFIED"
    assert image["reviewed_display_status"] == "NOT_RETAINED"
    assert image["source_content_sha256"] == image["asset_map_rows"][0]["source_content_sha256"]
    assert image["rendered_content_sha256"] != image["source_content_sha256"]
    assert image["asset_map_rows"][0]["asset_token"]
    assert image["image_path"] == "data/frozen/pferi_v2/lynx-wild/images/image_a.jpg"
    assert resources["cohorts"]["development"]["pairs"][0]["left"]["image"]["image_path"].startswith(
        "data/candidate-reservoirs/task15i_independent_lynx_v1/images/"
    )
    assert resources["current_roles"] == "UNASSIGNED"
    assert resources["current_e_targets_derived"] is False
    assert summary["unique_unordered_image_hash_pair_count"] == 1
    assert summary["unique_image_hash_count"] == 2
    assert summary["source_images_verified_count"] == 2
    assert summary["unique_rendered_image_hash_count"] == 2
    assert summary["unique_unordered_rendered_hash_pair_count"] == 1
    assert summary["self_rendered_pair_count"] == 0
    assert summary["response_decision_counts"] == {
        "not_review_ready": 3, "review_ready": 3, "uncertain": 3,
    }
    assert summary["technical_problem_count"] == 3
    assert summary["missing_response_count"] == 3
    assert summary["by_cohort"]["formal"]["unique_unordered_image_hash_pair_count"] == 1
    assert summary["by_cohort"]["formal"]["missing_response_count"] == 1


def test_owner_readiness_source_uses_one_accepted_file_and_only_development_inputs(tmp_path):
    root = _owner_readiness_fixture(tmp_path)
    _remove_historical_readiness_inputs(root)
    before = _snapshot(root)

    resources = load_readiness_resources(root, source_id=READINESS_OWNER_SOURCE_ID)

    assert resources["source_id"] == READINESS_OWNER_SOURCE_ID
    assert list(resources["cohorts"]) == ["development"]
    assert resources["source_files"]["development.owner_responses"]["row_count"] == 3
    assert sum(
        source["path"] == READINESS_OWNER_RESPONSES
        for source in resources["source_files"].values()
    ) == 1
    cohort = resources["cohorts"]["development"]
    assert all(
        source["path"] != READINESS_OWNER_RESPONSES
        for source in cohort["source_files"].values()
    )
    assert not any(name in cohort["source_files"] for name in ("reviewer_A", "reviewer_B", "reviewer_C", "reviewer_D"))
    response = cohort["pairs"][0]["responses_by_reviewer"]["reviewer_A"][0]
    assert response["reviewer_alias"] == "reviewer_A"
    assert response["reviewer_code"]
    assert response["canonical_pair_id"] == cohort["pairs"][0]["canonical_pair_id"]
    assert resources["summary"]["source_id"] == READINESS_OWNER_SOURCE_ID
    assert resources["summary"]["response_decision_counts"] == {
        "not_review_ready": 1, "review_ready": 1, "uncertain": 1,
    }
    assert _snapshot(root) == before


def test_owner_readiness_source_requires_its_file_and_known_source_id(tmp_path):
    root = _owner_readiness_fixture(tmp_path)
    (root / READINESS_OWNER_RESPONSES).unlink()
    with pytest.raises(ValueError, match="accepted_raw_responses.csv"):
        load_readiness_resources(root, source_id=READINESS_OWNER_SOURCE_ID)
    with pytest.raises(ValueError, match="unknown readiness source ID"):
        load_readiness_resources(root, source_id="unregistered_source")


def test_owner_readiness_source_rejects_unknown_reviewer_code(tmp_path):
    root = _owner_readiness_fixture(tmp_path)
    path = root / READINESS_OWNER_RESPONSES
    rows = _read_csv(path)
    rows[0]["reviewer_code"] = "unknown_code"
    _write_csv(path, rows, list(rows[0]))

    with pytest.raises(ValueError, match="unknown reviewer code"):
        load_readiness_resources(root, source_id=READINESS_OWNER_SOURCE_ID)


@pytest.mark.parametrize("field", [
    "reviewer_assignment_id", "canonical_pair_id", "left_image_id", "right_image_id",
])
def test_owner_readiness_source_rejects_changed_assignment_metadata(tmp_path, field):
    root = _owner_readiness_fixture(tmp_path)
    path = root / READINESS_OWNER_RESPONSES
    rows = _read_csv(path)
    rows[0][field] = f"changed_{rows[0][field]}"
    _write_csv(path, rows, list(rows[0]))

    with pytest.raises(ValueError, match=field):
        load_readiness_resources(root, source_id=READINESS_OWNER_SOURCE_ID)


def test_render_readiness_image_replays_exif_orientation_and_clears_source_metadata(tmp_path):
    from PIL import Image

    source = Image.new("RGB", (2, 3))
    source.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)])
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "source-only description"
    source_output = BytesIO()
    source.save(source_output, format="JPEG", quality=100, exif=exif)
    source.close()
    source_bytes = source_output.getvalue()
    path = tmp_path / "oriented.jpg"
    path.write_bytes(source_bytes)
    expected = _render_png_bytes(source_bytes)

    rendered = render_readiness_image(
        path, source_sha256=_sha(source_bytes), rendered_sha256=_sha(expected)
    )

    assert rendered == expected
    with Image.open(BytesIO(rendered)) as opened:
        assert opened.mode == "RGB"
        assert opened.size == (3, 2)
        assert not opened.info
        assert not opened.getexif()


@pytest.mark.parametrize("bad_hash", ["source", "rendered"])
def test_render_readiness_image_rejects_source_or_output_hash_mismatch(tmp_path, bad_hash):
    source_bytes = _source_png_bytes((1, 2, 3, 4, 5, 6))
    expected_bytes = _render_png_bytes(source_bytes)
    path = tmp_path / "source.png"
    path.write_bytes(source_bytes)
    source_hash, rendered_hash = _sha(source_bytes), _sha(expected_bytes)
    expected = "0" * 64
    if bad_hash == "source":
        source_hash = expected
        message = f"expected={expected}, actual={_sha(source_bytes)}"
    else:
        rendered_hash = expected
        message = f"expected={expected}, actual={_sha(expected_bytes)}"

    with pytest.raises(ValueError, match="hash mismatch") as error:
        render_readiness_image(path, source_sha256=source_hash, rendered_sha256=rendered_hash)
    assert str(path) in str(error.value)
    assert message in str(error.value)


def test_readiness_display_replay_deduplicates_sources_and_reports_runtime_bindings(tmp_path):
    root = _readiness_fixture(tmp_path)
    before = _snapshot(root)
    resources = load_readiness_resources(root)

    replay = verify_readiness_displays(resources)

    assert replay["status"] == "RECONSTRUCTION_HASHES_VERIFIED"
    assert replay["unique_source_image_hash_count"] == 2
    assert replay["rendered_hash_match_count"] == 2
    assert replay["unique_rendered_image_hash_count"] == 2
    assert replay["unique_unordered_rendered_hash_pair_count"] == 1
    assert replay["self_rendered_pair_count"] == 0
    assert replay["by_cohort"]["formal"]["unique_rendered_image_hash_count"] == 2
    assert replay["renderer_code_sha256"]
    assert replay["runtime"]["python"]
    assert replay["runtime"]["pillow"]
    assert replay["runtime"]["zlib"]
    assert replay["source_files"]["formal.asset_map"]["sha256"]
    assert replay["source_files"]["formal.image_manifest"]["row_count"] == 3
    assert replay["reviewed_display_bytes"] == "NOT_RETAINED"
    assert all(
        image["reviewed_display_status"] == "NOT_RETAINED"
        for cohort in resources["cohorts"].values()
        for image in cohort["images"].values()
    )
    assert _snapshot(root) == before

    resources["cohorts"]["development"]["images"]["image_a"]["rendered_content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="conflicting rendered hashes"):
        verify_readiness_displays(resources)


def test_readiness_summary_counts_self_display_pairs_without_collapsing_raw_pairs(tmp_path):
    resources = load_readiness_resources(_readiness_fixture(tmp_path))
    for cohort in resources["cohorts"].values():
        rendered_hash = cohort["images"]["image_a"]["rendered_content_sha256"]
        cohort["images"]["image_b"]["rendered_content_sha256"] = rendered_hash

    from pferi.data.legacy import summarize_readiness_resources

    summary = summarize_readiness_resources(resources)
    assert summary["unique_rendered_image_hash_count"] == 1
    assert summary["unique_unordered_rendered_hash_pair_count"] == 1
    assert summary["self_rendered_pair_count"] == 6
    assert len(resources["cohorts"]["formal"]["pairs"]) == 2
    assert summary["by_cohort"]["formal"]["self_rendered_pair_count"] == 2
    assert summary["response_decision_counts"] == {
        "not_review_ready": 3, "review_ready": 3, "uncertain": 3,
    }


@pytest.mark.parametrize("mutation", ["duplicate_response_id", "unknown_packet_id"])
def test_readiness_loader_rejects_duplicate_and_unknown_response_ids(tmp_path, mutation):
    root = _readiness_fixture(tmp_path)
    response_path = root / READINESS_COHORTS["formal"]["response_root"] / "reviewer_A" / "raw_responses.csv"
    rows = _read_csv(response_path)
    if mutation == "duplicate_response_id":
        rows[1]["raw_reviewer_response_id"] = rows[0]["raw_reviewer_response_id"]
        message = "duplicate raw_reviewer_response_id"
    else:
        rows[0]["review_packet_id"] = "unknown_packet"
        message = "unknown review_packet_ids"
    _write_csv(response_path, rows, sorted(READINESS_RESPONSE_FIELDS))

    with pytest.raises(ValueError, match=message):
        load_readiness_resources(root)


def test_readiness_loader_rejects_wrong_reviewer_file_and_cross_cohort_duplicate_response_id(tmp_path):
    root = _readiness_fixture(tmp_path)
    development = READINESS_COHORTS["development"]
    response_path = root / development["response_root"] / "reviewer_B_completed/raw_responses.csv"
    rows = _read_csv(response_path)
    rows[0]["review_packet_id"] = "development_packet_1"
    _write_csv(response_path, rows, sorted(READINESS_RESPONSE_FIELDS))
    with pytest.raises(ValueError, match="wrong reviewer file"):
        load_readiness_resources(root)

    root = _readiness_fixture(tmp_path / "cross_cohort")
    formal = READINESS_COHORTS["formal"]
    development = READINESS_COHORTS["development"]
    formal_path = root / formal["response_root"] / "reviewer_A/raw_responses.csv"
    development_path = root / development["response_root"] / "reviewer_A_completed/raw_responses.csv"
    formal_rows = _read_csv(formal_path)
    development_rows = _read_csv(development_path)
    development_rows[0]["raw_reviewer_response_id"] = formal_rows[0]["raw_reviewer_response_id"]
    _write_csv(development_path, development_rows, sorted(READINESS_RESPONSE_FIELDS))
    with pytest.raises(ValueError, match="duplicate raw_reviewer_response_id across readiness resources"):
        load_readiness_resources(root)


def test_readiness_loader_rejects_unknown_technical_problem_flag(tmp_path):
    root = _readiness_fixture(tmp_path)
    response_path = root / READINESS_COHORTS["formal"]["response_root"] / "reviewer_A/raw_responses.csv"
    rows = _read_csv(response_path)
    rows[0]["technical_problem_flag"] = "unknown"
    _write_csv(response_path, rows, sorted(READINESS_RESPONSE_FIELDS))

    with pytest.raises(ValueError, match="invalid technical_problem_flag"):
        load_readiness_resources(root)


@pytest.mark.parametrize("mutation", ["missing_pair_packet", "duplicate_reviewer_slot"])
def test_readiness_loader_requires_two_distinct_reviewer_assignments_per_pair(tmp_path, mutation):
    root = _readiness_fixture(tmp_path)
    spec = READINESS_COHORTS["formal"]
    linkage_path = root / spec["linkage"]
    assignment_path = root / spec["assignment"]
    linkage_rows = _read_csv(linkage_path)
    assignment_rows = _read_csv(assignment_path)
    packet_2 = "formal_packet_2"

    if mutation == "missing_pair_packet":
        linkage_rows = [row for row in linkage_rows if row["review_packet_id"] != packet_2]
        assignment_rows = [row for row in assignment_rows if row["review_packet_id"] != packet_2]
        response_path = root / spec["response_root"] / "reviewer_B/raw_responses.csv"
        response_rows = [row for row in _read_csv(response_path) if row["review_packet_id"] != packet_2]
        _write_csv(response_path, response_rows, sorted(READINESS_RESPONSE_FIELDS))
    else:
        assignment_1 = next(row for row in assignment_rows if row["review_packet_id"] == "formal_packet_1")
        assignment_2 = next(row for row in assignment_rows if row["review_packet_id"] == packet_2)
        assignment_2["reviewer_code"] = assignment_1["reviewer_code"]
        assignment_2["left_asset_token"] = assignment_1["left_asset_token"]
        assignment_2["right_asset_token"] = assignment_1["right_asset_token"]
        response_a_path = root / spec["response_root"] / "reviewer_A/raw_responses.csv"
        response_b_path = root / spec["response_root"] / "reviewer_B/raw_responses.csv"
        response_a_rows = _read_csv(response_a_path)
        response_b_rows = _read_csv(response_b_path)
        moved = next(row for row in response_b_rows if row["review_packet_id"] == packet_2)
        response_b_rows = [row for row in response_b_rows if row["review_packet_id"] != packet_2]
        response_a_rows.append(moved)
        _write_csv(response_a_path, response_a_rows, sorted(READINESS_RESPONSE_FIELDS))
        _write_csv(response_b_path, response_b_rows, sorted(READINESS_RESPONSE_FIELDS))

    _write_csv(linkage_path, linkage_rows, list(linkage_rows[0]))
    _write_csv(assignment_path, assignment_rows, list(assignment_rows[0]))
    with pytest.raises(ValueError, match="exactly 2 packets assigned to 2 distinct reviewers"):
        load_readiness_resources(root)


def test_readiness_loader_rejects_per_image_hash_disagreement_and_corrupt_files(tmp_path):
    root = _readiness_fixture(tmp_path)
    asset_path = root / READINESS_COHORTS["development"]["asset_map"]
    rows = _read_csv(asset_path)
    rows[3]["source_content_sha256"] = "0" * 64
    _write_csv(asset_path, rows, list(rows[0]))
    with pytest.raises(ValueError, match="inconsistent asset-map hashes"):
        load_readiness_resources(root)

    root = _readiness_fixture(tmp_path / "corrupt")
    image_path = root / "data/frozen/pferi_v2/lynx-wild/images/image_b.jpg"
    image_path.write_bytes(b"corrupt source bytes")
    with pytest.raises(ValueError, match="source file hash mismatch"):
        load_readiness_resources(root)


def test_registered_copy_verifies_all_sources_reuses_equal_files_and_never_overwrites(tmp_path):
    project = tmp_path / "project"
    source = tmp_path / "source"
    (project / "sources").mkdir(parents=True)
    source.mkdir()
    contents = {"a.csv": b"first", "nested/b.csv": b"second"}
    for relative, data in contents.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    registry_path = project / "sources/migration.json"
    entry = {
        "id": "fixture",
        "source_repository": str(source),
        "destination": "local_data/supplemental",
        "source_snapshot_sha256": {relative: _sha(data) for relative, data in contents.items()},
    }
    registry_path.write_text(json.dumps({"supplemental_sources": [entry]}), encoding="utf-8")
    original_source = _snapshot(source)

    first = copy_registered_resources(registry_path, "fixture")
    second = copy_registered_resources(registry_path, "fixture")
    assert first["copied_file_count"] == 2
    assert first["reused_file_count"] == 0
    assert second["copied_file_count"] == 0
    assert second["reused_file_count"] == 2
    assert _snapshot(source) == original_source
    for relative, data in contents.items():
        target = project / "local_data/supplemental" / relative
        assert target.read_bytes() == data
        assert target.stat().st_ino != (source / relative).stat().st_ino

    (project / "local_data/supplemental/a.csv").write_bytes(b"different destination")
    with pytest.raises(ValueError, match="destination conflicts"):
        copy_registered_resources(registry_path, "fixture")
    assert _snapshot(source) == original_source


def test_registered_copy_prevalidates_sources_before_creating_any_destination(tmp_path):
    project = tmp_path / "project"
    source = tmp_path / "source"
    (project / "sources").mkdir(parents=True)
    source.mkdir()
    (source / "a.csv").write_bytes(b"valid")
    (source / "z.csv").write_bytes(b"wrong")
    registry = project / "sources/migration.json"
    registry.write_text(json.dumps({"supplemental_sources": [{
        "id": "fixture", "source_repository": str(source), "destination": "local_data/supplemental",
        "source_snapshot_sha256": {"a.csv": _sha(b"valid"), "z.csv": _sha(b"expected")},
    }]}), encoding="utf-8")

    with pytest.raises(ValueError, match="source hash mismatch"):
        copy_registered_resources(registry, "fixture")
    assert not (project / "local_data/supplemental/a.csv").exists()


def test_inspector_readiness_mode_is_readonly_and_exclusive(tmp_path):
    root = _owner_readiness_fixture(tmp_path)
    _remove_historical_readiness_inputs(root)
    before = _snapshot(root)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(INSPECT_SCRIPT), "--readiness-resources", str(root)]
    completed = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    assert output["summary"]["current_e_targets_derived"] is False
    assert output["root"] == str(root.resolve())
    assert output["source_id"] == READINESS_OWNER_SOURCE_ID
    assert list(output["summary"]["by_cohort"]) == ["development"]
    assert output["source_files"]["development.owner_responses"]["row_count"] == 3
    assert _snapshot(root) == before
    replay = subprocess.run(
        [sys.executable, str(INSPECT_SCRIPT), "--readiness-display-replay", str(root)],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
    )
    assert replay.returncode == 0, replay.stderr
    replay_output = json.loads(replay.stdout)
    assert replay_output["rendered_hash_match_count"] == 2
    assert replay_output["root"] == str(root.resolve())
    assert replay_output["source_id"] == READINESS_OWNER_SOURCE_ID
    assert replay_output["source_files"]["development.owner_responses"]["row_count"] == 3
    assert _snapshot(root) == before
    exclusive = subprocess.run(
        [*command, "--supervision"], cwd=tmp_path, env=environment, capture_output=True, text=True,
    )
    assert exclusive.returncode == 2
    assert "not allowed with argument" in exclusive.stderr
    replay_exclusive = subprocess.run(
        [
            sys.executable, str(INSPECT_SCRIPT), "--readiness-display-replay", str(root),
            "--readiness-resources", str(root),
        ],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
    )
    assert replay_exclusive.returncode == 2
    assert "not allowed with argument" in replay_exclusive.stderr


def test_import_resources_cli_prints_copy_counts(tmp_path):
    project = tmp_path / "project"
    source = tmp_path / "source"
    (project / "sources").mkdir(parents=True)
    source.mkdir()
    (source / "one.csv").write_bytes(b"one")
    registry = project / "sources/migration.json"
    registry.write_text(json.dumps({"supplemental_sources": [{
        "id": "fixture", "source_repository": str(source), "destination": "local_data/supplemental",
        "source_snapshot_sha256": {"one.csv": _sha(b"one")},
    }]}), encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    completed = subprocess.run(
        [sys.executable, str(IMPORT_SCRIPT), "--registry", str(registry), "--source-id", "fixture"],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["copied_file_count"] == 1
