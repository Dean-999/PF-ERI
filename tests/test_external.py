import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urljoin
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
import yaml
from PIL import Image

from pferi.data import external


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "import_resources.py"
CATALOGUE_FIELDS = [
    "Project_ID", "Setup", "Camera_Trap_Location_ID", "Image_Location_Folder_Name",
    "First_Image_Per_Triggering_Event", "Last_Image_Per_Triggering_Event",
    "Triggering_Event_Number", "Date_And_Time_Image_Taken", "Lynx_ID",
]


def _jpeg(color):
    buffer = io.BytesIO()
    Image.new("RGB", (7, 5), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _catalogue_bytes():
    rows = [
        ["P", "S", "C1", "Setup_A", "frame1.jpg", "frame2.jpg", "1", "2020-01-01", "n/a"],
        ["P", "S", "C1", "Setup_A", "shared", "", "2", "2020-01-02", "n/id"],
        ["P", "S", "C1", "Setup_A", "shared", "frame2.jpg", "2", "2020-01-02", "LNX-01"],
        ["P", "S", "C2", "", "ambig", "not-present", "3", "2020-01-03", "LNX-02"],
    ]
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(CATALOGUE_FIELDS)
    writer.writerows(rows)
    return output.getvalue().encode("cp1252")


def _zagreb_workbook_bytes():
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ElementTree.register_namespace("", namespace)
    tag = lambda name: f"{{{namespace}}}{name}"
    strings = []

    def string_index(value):
        if value not in strings:
            strings.append(value)
        return strings.index(value)

    shared_strings = ElementTree.Element(tag("sst"))
    workbook = ElementTree.Element(tag("workbook"))
    sheets = ElementTree.SubElement(workbook, tag("sheets"))
    ElementTree.SubElement(sheets, tag("sheet"), {"name": "objedinjeno", "sheetId": "1"})
    sheet = ElementTree.Element(tag("worksheet"))
    sheet_data = ElementTree.SubElement(sheet, tag("sheetData"))

    def add_row(row_number, cells):
        row = ElementTree.SubElement(sheet_data, tag("row"), {"r": str(row_number)})
        for reference, value in cells.items():
            attributes = {"r": reference}
            if value is None:
                attributes["s"] = "1"
            elif isinstance(value, str):
                attributes["t"] = "s"
            cell = ElementTree.SubElement(row, tag("c"), attributes)
            if value is not None:
                value_element = ElementTree.SubElement(cell, tag("v"))
                value_element.text = str(string_index(value) if isinstance(value, str) else value)

    add_row(1, {
        "A1": "Spreadsheet name", "L1": "Row No.", "N1": "MarkedIndividual.individualID",
        "O1": "MarkedIndividual.individualID (AI)", "Q1": "Row No.", "S1": None,
    })
    add_row(2, {
        "A2": "none", "N2": None, "O2": "AI-only value", "S2": "unheaded source value",
        "X2": "X source value", "Y2": "Y source value", "Z2": "Z source value",
    })
    add_row(3, {"A3": None})
    add_row(7, {"N7": "both", "O7": "none", "Q7": 4})
    for value in strings:
        item = ElementTree.SubElement(shared_strings, tag("si"))
        ElementTree.SubElement(item, tag("t")).text = value

    with io.BytesIO() as buffer:
        with ZipFile(buffer, "w") as archive:
            archive.writestr("xl/workbook.xml", ElementTree.tostring(workbook, encoding="utf-8"))
            archive.writestr("xl/sharedStrings.xml", ElementTree.tostring(shared_strings, encoding="utf-8"))
            archive.writestr("xl/worksheets/sheet1.xml", ElementTree.tostring(sheet, encoding="utf-8"))
        return buffer.getvalue()


def _listing(entries):
    lines = ["<html><body><pre><a href=\"../\">../</a> -"]
    for name, content in entries:
        if content is None:
            lines.append(f'<a href="{name}/">{name}/</a> -')
        else:
            lines.append(f'<a href="{name}">{name}</a> {len(content)}')
    lines.append('<a href="?C=N;O=D">Name</a></pre></body></html>')
    return "\n".join(lines).encode("utf-8")


class _Response(io.BytesIO):
    def __init__(self, payload):
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}


def _eidc_fixture(monkeypatch, *, fail_url=None):
    catalogue = _catalogue_bytes()
    assets = {
        "frame1.jpg": _jpeg("red"),
        "frame2.jpg": _jpeg("blue"),
        "shared.jpg": _jpeg("green"),
        "ambig.jpg": _jpeg("black"),
        "notes.bin": b"unclassified source bytes",
    }
    root_entries = [
        ("Setup_A", None), ("Setup_B", None),
        (external.EIDC_CATALOGUE, catalogue),
        (external.EIDC_CAMERA_DETAILS, catalogue),
    ]
    root_url = external.EIDC_BASE
    payloads = {
        root_url: _listing(root_entries),
        urljoin(root_url, "Setup_A/"): _listing(list(assets.items())),
        urljoin(root_url, "Setup_B/"): _listing([("ambig.jpg", assets["ambig.jpg"])]),
        urljoin(root_url, external.EIDC_CATALOGUE): catalogue,
        urljoin(root_url, external.EIDC_CAMERA_DETAILS): catalogue,
    }
    payloads.update({urljoin(root_url, f"Setup_A/{name}"): value for name, value in assets.items()})
    payloads[urljoin(root_url, "Setup_B/ambig.jpg")] = assets["ambig.jpg"]
    calls = []
    barrier = threading.Barrier(2)

    def fake_urlopen(url, timeout):
        calls.append((url, timeout))
        if url == fail_url:
            if fail_url.endswith(("good.jpg", "bad.jpg")):
                barrier.wait(timeout=3)
            raise OSError("fixture network down")
        if fail_url and url.endswith(("good.jpg", "bad.jpg")):
            barrier.wait(timeout=3)
        try:
            return _Response(payloads[url])
        except KeyError as error:
            raise AssertionError(f"unexpected URL: {url}") from error

    monkeypatch.setattr(external, "urlopen", fake_urlopen)
    monkeypatch.setattr(external, "EIDC_CATALOGUE_SHA256", hashlib.sha256(catalogue).hexdigest())
    return catalogue, assets, calls, payloads


def test_eidc_acquisition_resume_conflict_and_metadata_inventory(tmp_path, monkeypatch):
    catalogue, assets, calls, _ = _eidc_fixture(monkeypatch)
    destination = tmp_path / "eidc"
    receipt = external.fetch_eidc(destination)

    assert receipt["status"] == "COMPLETED"
    assert receipt["failure"] is None
    assert receipt["advertised_file_bytes"] == sum(
        len(value) for value in [catalogue, catalogue, *assets.values(), assets["ambig.jpg"]]
    )
    fetched = {item["path"]: item for item in receipt["files"]}
    assert fetched[external.EIDC_CATALOGUE]["sha256"] == external.EIDC_CATALOGUE_SHA256
    assert fetched["Setup_A/frame1.jpg"]["size_bytes"] == len(assets["frame1.jpg"])
    assert fetched["Setup_A/frame1.jpg"]["url"].endswith("Setup_A/frame1.jpg")
    assert (destination / "_catalogue/index.html").is_file()
    assert (destination / "_catalogue/Setup_A/index.html").is_file()
    assert (destination / "Setup_A/notes.bin").read_bytes() == assets["notes.bin"]

    initial_call_count = len(calls)
    assert external.fetch_eidc(destination)["status"] == "COMPLETED"
    assert len(calls) == initial_call_count

    original_urlopen = external.urlopen
    (destination / "_catalogue/Setup_A/index.html").unlink()

    def fail_during_resume(url, timeout):
        if url.endswith("/Setup_A/"):
            raise OSError("listing temporarily unavailable")
        return original_urlopen(url, timeout)

    monkeypatch.setattr(external, "urlopen", fail_during_resume)
    with pytest.raises(RuntimeError, match="listing temporarily unavailable"):
        external.fetch_eidc(destination)
    failed_resume = json.loads((destination / "acquisition.json").read_text())
    assert failed_resume["status"] == "FAILED"
    assert any(item["path"] == "Setup_A/frame1.jpg" for item in failed_resume["files"])

    monkeypatch.setattr(external, "urlopen", original_urlopen)
    resumed = external.fetch_eidc(destination)
    assert resumed["status"] == "COMPLETED"
    assert resumed["failure_history"][0]["failure"]["message"] == "listing temporarily unavailable"

    report = external.inspect_external_source("eidc_chornobyl", destination)
    catalogue_report = report["catalogue"]
    assert report["camera_details_table_status"] == "DUPLICATE_IMAGE_CATALOGUE_BYTES"
    assert catalogue_report["encoding"] == "cp1252"
    assert catalogue_report["row_count"] == 4
    assert [row["line_number"] for row in catalogue_report["rows"]] == [2, 3, 4, 5]
    assert catalogue_report["source_identity_state_counts"] == {
        "NO_LYNX_RECORDED": 1, "SOURCE_SPECIFIC_ID_CODE": 2, "UNIDENTIFIABLE": 1,
    }
    assert report["source_statuses"] == "ACCEPTED_AS_PROVIDER_REPORTED"
    assert report["source_annotations"]["admission"] == "ACCEPTED_AS_PROVIDER_REPORTED"
    assert report["source_annotations"]["reference_basis"] == "PROVIDER_REPORTED"
    assert report["source_annotations"]["record_collection"] == "catalogue.rows"
    assert report["source_annotations"]["record_count"] == 4
    assert report["source_annotations"]["source_field_names"] == CATALOGUE_FIELDS
    assert report["source_annotations"]["source_identity_state_counts"] == catalogue_report["source_identity_state_counts"]
    assert catalogue_report["specific_source_id_codes"] == ["LNX-01", "LNX-02"]
    assert [row["fields"]["Lynx_ID"] for row in catalogue_report["rows"]] == [
        "n/a", "n/id", "LNX-01", "LNX-02",
    ]
    assert catalogue_report["rows"][2]["source_identity_code"] == "eidc_chornobyl:LNX-01"
    assert catalogue_report["rows"][0]["endpoint_matches"]["first"]["status"] == "MATCHED_EXACT_FILENAME"
    assert catalogue_report["rows"][1]["endpoint_matches"]["first"]["status"] == "MATCHED_UNAMBIGUOUS_STEM"
    assert catalogue_report["rows"][3]["endpoint_matches"]["first"]["status"] == "AMBIGUOUS_MATCH"
    assert catalogue_report["rows"][1]["endpoint_matches"]["last"]["status"] == "MISSING_ENDPOINT"
    assert catalogue_report["event_candidate_grouping"]["group_count"] == 3
    repeated = [
        group for group in catalogue_report["event_candidate_grouping"]["groups"]
        if group["row_count"] == 2
    ]
    assert len(repeated) == 1
    assert catalogue_report["endpoint_linkage"]["identity_propagation"] == "NONE"
    assert report["scientific_admission"] == "HOLD"
    assert report["native_input_status"] == "UNAVAILABLE_NO_PROVIDER_MASKS"
    assert report["training_role"] == "UNASSIGNED"
    assert any(item["path"] == "Setup_A/notes.bin" and
               item["file_classification"] == "UNCLASSIFIED_FILE_TYPE" for item in report["files"])
    assert not any("source_identity_code" in item for item in report["files"])

    conflict_path = destination / "Setup_A/frame1.jpg"
    conflict_path.write_bytes(b"changed source bytes")
    with pytest.raises(RuntimeError, match="destination conflicts with verified receipt bytes"):
        external.fetch_eidc(destination)
    failed = json.loads((destination / "acquisition.json").read_text())
    assert failed["status"] == "FAILED"
    assert failed["failure"]["path"] == "Setup_A/frame1.jpg"
    assert conflict_path.read_bytes() == b"changed source bytes"


def test_eidc_partial_failure_records_completed_files_before_reraising(tmp_path, monkeypatch):
    catalogue = b"tiny test catalogue"
    assets = {"good.jpg": _jpeg("yellow"), "bad.jpg": _jpeg("pink")}
    root_url = external.EIDC_BASE
    payloads = {
        root_url: _listing([
            ("Setup_A", None), (external.EIDC_CATALOGUE, catalogue),
            (external.EIDC_CAMERA_DETAILS, catalogue),
        ]),
        urljoin(root_url, "Setup_A/"): _listing(list(assets.items())),
        urljoin(root_url, external.EIDC_CATALOGUE): catalogue,
        urljoin(root_url, external.EIDC_CAMERA_DETAILS): catalogue,
        urljoin(root_url, "Setup_A/good.jpg"): assets["good.jpg"],
    }
    barrier = threading.Barrier(2)

    def fake_urlopen(url, timeout):
        if url.endswith(("good.jpg", "bad.jpg")):
            barrier.wait(timeout=3)
        if url.endswith("bad.jpg"):
            raise OSError("fixture network down")
        return _Response(payloads[url])

    monkeypatch.setattr(external, "urlopen", fake_urlopen)
    monkeypatch.setattr(external, "EIDC_CATALOGUE_SHA256", hashlib.sha256(catalogue).hexdigest())
    destination = tmp_path / "partial"
    with pytest.raises(RuntimeError, match="fixture network down"):
        external.fetch_eidc(destination)

    receipt = json.loads((destination / "acquisition.json").read_text())
    assert receipt["status"] == "FAILED"
    assert receipt["failure"] == {
        "type": "OSError", "message": "fixture network down",
        "url": urljoin(root_url, "Setup_A/bad.jpg"), "path": "Setup_A/bad.jpg",
    }
    assert any(item["path"] == "Setup_A/good.jpg" for item in receipt["files"])
    assert (destination / "Setup_A/good.jpg").read_bytes() == assets["good.jpg"]


def test_external_listing_and_source_paths_reject_traversal_and_symlinks(tmp_path):
    unsafe = b'<html><a href="../escape.jpg">../escape.jpg</a> 12</html>'
    with pytest.raises(ValueError, match="unsafe external source path"):
        external._listing_entries(unsafe, "Setup_1", external.EIDC_BASE)

    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(_jpeg("white"))
    (source / "escape.jpg").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink in external source package"):
        external.inspect_external_source("bavarian_flank", source)


def test_author_source_inventory_distinguishes_missing_and_supplied_files(tmp_path):
    missing = tmp_path / "not-delivered"
    report = external.inspect_external_source("crolynx_zagreb", missing)
    assert report["status"] == "AWAITING_AUTHOR_FILES"
    assert report["files"] == []
    assert not missing.exists()

    supplied = tmp_path / "supplied"
    supplied.mkdir()
    image_path = supplied / "animal.jpg"
    image_path.write_bytes(_jpeg("orange"))
    report = external.inspect_external_source("crolynx_zagreb", supplied)
    assert report["status"] == "RAW_FILES_PRESENT_SCHEMA_UNQUALIFIED"
    assert report["files"] == [{
        "path": "animal.jpg", "size_bytes": image_path.stat().st_size,
        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "image_dimensions": [7, 5], "image_dimensions_status": "READABLE",
    }]
    assert report["scientific_admission"] == "HOLD"
    assert report["training_role"] == "UNASSIGNED"
    assert report["pair_evidence_labels_status"] == "NOT_ASSESSED_SCHEMA_UNQUALIFIED"
    assert report["native_input_status"] == "NOT_ASSESSED_SCHEMA_UNQUALIFIED"
    (supplied / "truncated.jpg").write_bytes(image_path.read_bytes()[:-10])
    damaged = external.inspect_external_source("crolynx_zagreb", supplied)
    damaged_file = next(item for item in damaged["files"] if item["path"] == "truncated.jpg")
    assert damaged_file["image_dimensions_status"] == "UNREADABLE"
    assert damaged_file["image_dimensions_error"]


def test_zagreb_original_workbook_preserves_provider_review_rows_and_cell_positions(tmp_path, monkeypatch):
    contents = _zagreb_workbook_bytes()
    monkeypatch.setattr(external, "ZAGREB_WORKBOOK_SHA256", hashlib.sha256(contents).hexdigest())
    root = tmp_path / "crolynx_zagreb"
    root.mkdir()
    workbook_path = root / external.ZAGREB_WORKBOOK
    workbook_path.write_bytes(contents)

    report = external.inspect_external_source("crolynx_zagreb", root)
    annotations = report["source_annotations"]
    assert report["status"] == "SOURCE_REVIEW_RECORDS_AVAILABLE"
    assert report["source_statuses"] == "ACCEPTED_AS_PROVIDER_REPORTED"
    assert report["scientific_admission"] == "HOLD"
    assert report["native_input_status"] == "UNAVAILABLE_NO_SOURCE_PHOTOS"
    assert report["pair_evidence_labels_status"] == "UNAVAILABLE_NO_IMAGE_INSTANCE_LINKAGE"
    assert annotations["admission"] == "ACCEPTED_AS_PROVIDER_REPORTED"
    assert annotations["reference_basis"] == "PROVIDER_REPORTED"
    assert annotations["record_collection"] == "objedinjeno.rows"
    assert annotations["unit"] == "AUTHOR_ANALYSIS_REVIEW_ROW"
    assert annotations["record_count"] == 2
    assert annotations["source_reference_identity_value_count"] == 1
    assert annotations["source_algorithm_identity_value_count"] == 2
    assert annotations["provenance"] == {
        "source_url": external.ZAGREB_WORKBOOK_URL,
        "path": external.ZAGREB_WORKBOOK,
        "sha256": hashlib.sha256(contents).hexdigest(),
        "worksheet": "objedinjeno",
    }
    assert annotations["original_header_map"]["L"] == "Row No."
    assert annotations["original_header_map"]["Q"] == "Row No."
    assert annotations["original_header_map"]["S"] is None
    assert [annotations["original_header_map"][column] for column in "XYZ"] == [None, None, None]
    assert annotations["source_field_names"].count("Row No.") == 2
    first, second = annotations["records"]
    assert [record["source_row_number"] for record in annotations["records"]] == [2, 7]
    assert first["source_record_id"] == "crolynx_zagreb:objedinjeno:row:2"
    assert first["source_cells"]["N2"] is None
    assert first["source_cells"]["O2"] == "AI-only value"
    assert first["source_reference_identity_value"] is None
    assert first["source_algorithm_identity_value"] == "AI-only value"
    assert first["source_cells"]["S2"] == "unheaded source value"
    assert [first["source_cells"][f"{column}2"] for column in "XYZ"] == [
        "X source value", "Y source value", "Z source value",
    ]
    assert second["source_cells"]["N7"] == "both"
    assert second["source_cells"]["O7"] == "none"
    assert second["source_reference_identity_value"] == "both"
    assert second["source_algorithm_identity_value"] == "none"
    assert not any(key in first for key in ("image_instance_id", "body_side", "extent"))


def test_zagreb_registered_workbook_hash_mismatch_fails_visibly(tmp_path, monkeypatch):
    contents = _zagreb_workbook_bytes()
    monkeypatch.setattr(external, "ZAGREB_WORKBOOK_SHA256", hashlib.sha256(contents).hexdigest())
    root = tmp_path / "crolynx_zagreb"
    root.mkdir()
    (root / external.ZAGREB_WORKBOOK).write_bytes(contents + b"changed")

    with pytest.raises(ValueError, match="SHA-256 did not match the registered source digest"):
        external.inspect_external_source("crolynx_zagreb", root)


def test_inventory_rejects_wrong_source_receipt_and_exposes_partial_acquisition(tmp_path, monkeypatch):
    _eidc_fixture(monkeypatch)
    receipt = external.fetch_eidc(tmp_path)
    receipt["status"] = "FAILED"
    receipt["failure"] = {"type": "OSError", "message": "fixture interrupted"}
    receipt_path = tmp_path / "acquisition.json"
    receipt_path.write_text(json.dumps(receipt))
    report = external.inspect_external_source("eidc_chornobyl", tmp_path)
    assert report["catalogue"]["row_count"] == 4
    assert report["status"] == "PARTIAL_ACQUISITION"
    assert report["acquisition_status"] == "FAILED"
    assert report["acquisition_receipt"]["sha256"] == hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    receipt["source_url"] = "https://example.org/another-source/"
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="unrecognized EIDC acquisition receipt"):
        external.inspect_external_source("eidc_chornobyl", tmp_path)


def test_catalogue_not_applicable_events_and_malformed_short_row(tmp_path):
    path = tmp_path / "catalogue.csv"
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(CATALOGUE_FIELDS)
    writer.writerow(["n/a"] * len(CATALOGUE_FIELDS))
    path.write_text(output.getvalue(), encoding="cp1252")
    report = external._eidc_catalogue(path, [])
    assert report["row_count"] == 1
    assert report["rows"][0]["fields"]["Lynx_ID"] == "n/a"
    assert report["rows"][0]["event_candidate_key"] is None
    assert report["event_candidate_grouping"]["group_count"] == 0
    assert report["endpoint_linkage"]["missing_endpoint_count"] == 0
    writer.writerow(["missing last field"] * (len(CATALOGUE_FIELDS) - 1))
    path.write_text(output.getvalue(), encoding="cp1252")
    with pytest.raises(ValueError, match="fewer fields"):
        external._eidc_catalogue(path, [])


def test_eidc_media_reference_index_is_reversible_and_only_uses_matched_endpoints(tmp_path):
    rows = [
        ["P", "S", "C1", "Setup_A", "shared.jpg", "shared.jpg", "1", "2020-01-01", "LNX-01"],
        ["P", "S", "C1", "Setup_A", "shared.jpg", "", "2", "2020-01-02", "LNX-02"],
        ["P", "S", "C1", "Setup_A", "first.jpg", "last.jpg", "3", "2020-01-03", "n/a"],
        ["P", "S", "C1", "Setup_A", "ambig.jpg", "missing.jpg", "4", "2020-01-04", "LNX-03"],
    ]
    path = tmp_path / "catalogue.csv"
    with path.open("w", newline="", encoding="cp1252") as handle:
        writer = csv.writer(handle)
        writer.writerow(CATALOGUE_FIELDS)
        writer.writerows(rows)
    media_paths = [
        "Setup_A/shared.jpg", "Setup_A/first.jpg", "Setup_A/middle.jpg", "Setup_A/last.jpg",
        "Setup_A/cam1/ambig.jpg", "Setup_A/cam2/ambig.jpg",
    ]

    report = external._eidc_catalogue(path, media_paths)
    index = report["media_reference_index"]
    media = {item["path"]: item for item in index["media"]}
    assert set(media) == set(media_paths)
    assert index["media_file_count"] == 6
    assert index["linked_media_file_count"] == 3
    assert index["unlinked_media_file_count"] == 3
    assert index["matched_endpoint_reference_count"] == 5
    assert index["source_row_media_link_count"] == 4
    assert index["media_with_multiple_referenced_specific_codes"] == 1
    assert index["source_references_not_identity_targets"] is True

    shared_references = media["Setup_A/shared.jpg"]["source_references"]
    assert [(ref["line_number"], ref["endpoints"]) for ref in shared_references] == [
        (2, ["first", "last"]), (3, ["first"]),
    ]
    assert [ref["source_identity_code"] for ref in shared_references] == [
        "eidc_chornobyl:LNX-01", "eidc_chornobyl:LNX-02",
    ]
    assert media["Setup_A/middle.jpg"]["association_status"] == "NO_ENDPOINT_REFERENCE"
    assert media["Setup_A/middle.jpg"]["source_references"] == []
    assert all(media[item]["association_status"] == "NO_ENDPOINT_REFERENCE" for item in (
        "Setup_A/cam1/ambig.jpg", "Setup_A/cam2/ambig.jpg",
    ))
    assert report["rows"][3]["endpoint_matches"]["first"]["status"] == "AMBIGUOUS_MATCH"
    assert report["rows"][3]["endpoint_matches"]["last"]["status"] == "FOLDER_MISMATCH"
    for item in media.values():
        assert item["image_instance_identity_target_status"] == "UNAVAILABLE_NO_IMAGE_INSTANCE_EXPORT"
        assert not any(field in item for field in (
            "source_identity_status", "source_identity_code", "individual_id",
        ))

    expected_edges = {
        (result["matched_path"], row["line_number"], endpoint)
        for row in report["rows"] for endpoint, result in row["endpoint_matches"].items()
        if result["status"] in {"MATCHED_EXACT_FILENAME", "MATCHED_UNAMBIGUOUS_STEM"}
    }
    indexed_edges = {
        (item["path"], reference["line_number"], endpoint)
        for item in index["media"] for reference in item["source_references"]
        for endpoint in reference["endpoints"]
    }
    assert indexed_edges == expected_edges
    assert all(line_number != 5 for _, line_number, _ in indexed_edges)
    assert external._eidc_catalogue(path, list(reversed(media_paths)))["media_reference_index"] == index


def test_publisher_html_snapshot_records_size_difference_but_raw_media_rejects_it(tmp_path, monkeypatch):
    body = b"<html>publisher page with injected server script</html>"
    monkeypatch.setattr(external, "urlopen", lambda url, timeout: _Response(body))
    advertised = {
        "advertised_size_exact": True, "advertised_size_bytes": len(body) + 100,
        "advertised_size": str(len(body) + 100),
    }
    record, _ = external._write_download(
        tmp_path, "__README.html", external.EIDC_BASE + "__README.html",
        "publisher_document", {}, advertised=advertised,
    )
    assert (tmp_path / "__README.html").read_bytes() == body
    assert record["size_bytes"] == len(body)
    assert record["advertised_size_matches_received"] is False
    assert record["representation"] == "HTTP_RESPONSE_SNAPSHOT_NOT_AT_REST_FILE"
    with pytest.raises(RuntimeError, match="advertised size"):
        external._write_download(
            tmp_path, "image.jpg", external.EIDC_BASE + "image.jpg",
            "raw_media", {}, advertised=advertised,
        )
    assert not (tmp_path / "image.jpg").exists()


def test_advertised_byte_cap_stops_before_data_download(tmp_path, monkeypatch):
    _, _, calls, _ = _eidc_fixture(monkeypatch)
    monkeypatch.setattr(external, "MAX_ADVERTISED_BYTES", 1)
    with pytest.raises(ValueError, match="intake cap"):
        external.fetch_eidc(tmp_path)
    assert all(url.endswith("/") for url, _ in calls)
    receipt = json.loads((tmp_path / "acquisition.json").read_text())
    assert receipt["status"] == "FAILED"
    assert not (tmp_path / external.EIDC_CATALOGUE).exists()


def test_external_cli_fixture_and_output_source_overlap(tmp_path):
    project = tmp_path / "project"
    config_path = project / "configs" / "resources.yaml"
    author_root = project / "local_data" / "external" / "bavarian_flank"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump({
        "external_sources": {
            "bavarian_flank": {
                "root": "local_data/external/bavarian_flank",
                "provider_url": "https://example.test/source",
                "intended_use": "side-label candidate",
                "rights_status": "OWNER_HANDLES_PERMISSION",
                "author_delivery": ["original images and labels"],
            },
        },
    }), encoding="utf-8")
    output = tmp_path / "report.json"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--external", "--source-id", "bavarian_flank",
         "--config", str(config_path), "--output", str(output)],
        cwd=ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "pferi.external_intake.1"
    assert saved["sources"]["bavarian_flank"]["inventory"]["status"] == "AWAITING_AUTHOR_FILES"
    assert not author_root.exists()

    with pytest.raises(ValueError, match="cannot overwrite the config or be inside an input source"):
        external.run_external_intake(config_path, author_root / "report.json", source_id="bavarian_flank")
    assert not author_root.exists()
    with pytest.raises(ValueError, match="requires eidc_chornobyl"):
        external.run_external_intake(
            config_path, output, fetch=True, source_id="bavarian_flank",
        )
