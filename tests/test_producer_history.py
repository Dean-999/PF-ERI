"""Regression checks for frozen v1 interpretation and untouched return archives."""

import ast
import hashlib
import json
import os
import tarfile
import zipfile
from pathlib import Path

import pytest

from pferi import annotation_producer as producer


FROZEN_FUNCTION_HASHES = {
    "_map_region": "f9def81071f43a8f53917c35593f2e74ae757d3e0f7bc73fd2d3ffbe593bb2e9",
    "_validate_prediction": "7545d222e4bcbe8a18f31fd712088c3a4d10cde73207843d7e9aebe0a8c35f1a",
    "_mapped_prediction": "b614ef1b10b3f8385583cb2662b2846de8fc370b32f757b5ca44ca92492c9c6d",
    "_generation_config": "2fc4513e4f17755595ffefc7ad6598b4146eb4f953f3b3f2f9e9c411e1a3c2ad",
    "_initial_predictions": "3a59f1c37231e402913f48c40ea0c167119ace4f12fa8d06bac40694a739b96b",
    "_challenge_ids": "49dfc4a1e290b22182d4aedb7d2aa04450662144c15428336c5ef5340394b8ea",
    "_case_categorical": "3dfe1269485ef7e3e69a4d7ba11343d54fc564d83f25e26313df6d3f5849c091",
    "_build_report": "e4113c5ebe3da8d2b5117f632b7038952b8f3575a62fd9cf35ea6d8040251839",
    "_load_saved_run": "af1d57c59e545ba0ae8c77ff1cee04c871cc2899421930253a5e91a1e4f21769"
}


def test_frozen_interpretation_helpers_remain_exactly_the_executed_source():
    source = Path(producer.__file__).read_text()
    lines = source.splitlines(keepends=True)
    actual = {
        node.name: hashlib.sha256("".join(lines[node.lineno - 1:node.end_lineno]).encode()).hexdigest()
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in FROZEN_FUNCTION_HASHES
    }
    assert actual == FROZEN_FUNCTION_HASHES
    assert producer.PRODUCER_VERSION == "pferi.annotation_producer.1"
    assert producer.REPORT_SCHEMA_VERSION == "pferi.annotation_producer_report.1"


def test_returned_archive_regenerates_identically_without_reinterpreting_answers(tmp_path):
    supplied = os.environ.get("PFERI_ORIGINAL_RUN_ZIP")
    if not supplied:
        pytest.skip("set PFERI_ORIGINAL_RUN_ZIP for the private original-artifact check")
    archive_path = Path(supplied)
    before = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    prefix = "outputs/m2/producer_diagnostic/"
    names = ("run.json", "config.json", "input.json", "predictions.json",
             "prompt.txt", "protocol.txt", "report.json")
    folder = tmp_path / "historical"
    folder.mkdir()
    with zipfile.ZipFile(archive_path) as archive:
        for name in names:
            (folder / name).write_bytes(archive.read(prefix + name))
    snapshots = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    report = producer.regenerate_producer_report(folder)
    serialized = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    assert hashlib.sha256(serialized).hexdigest() == snapshots["report.json"]
    assert report["producer_version"] == "pferi.annotation_producer.1"
    assert report["counts"]["calls_by_status"]["VALID"] == 0
    assert report["counts"]["calls_by_status"]["INVALID_OUTPUT"] == 48
    assert snapshots == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == before


def test_returned_source_archive_matches_recorded_executed_hashes():
    supplied = os.environ.get("PFERI_ORIGINAL_RUN_ZIP")
    source = os.environ.get("PFERI_ORIGINAL_SOURCE_TAR")
    if not supplied or not source:
        pytest.skip("set both original-artifact paths for private source binding checks")
    with zipfile.ZipFile(supplied) as archive:
        run = json.loads(archive.read("outputs/m2/producer_diagnostic/run.json"))
    with tarfile.open(source) as archive:
        for path in ("src/pferi/annotation_producer.py", "scripts/run_annotation_producer.py"):
            data = archive.extractfile(path).read()
            assert hashlib.sha256(data).hexdigest() == run["source_sha256"][path]
