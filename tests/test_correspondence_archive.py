import hashlib
import json
import subprocess
import warnings
import zipfile
from pathlib import Path

import pytest

from pferi import correspondence_archive as archive
from pferi.data import correspondence_training as preparation


_REPORT_SCRIPT = '''\
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pferi.marker import VALUE

parser = argparse.ArgumentParser()
parser.add_argument("stage")
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
plan = json.loads(args.plan.read_bytes())
time.sleep(plan.get("sleep_seconds", 0))
report = {"frozen_code": VALUE}
if json.loads((args.output / "report.json").read_bytes()) != report:
    raise ValueError("saved report differs")
print(json.dumps(report))
'''


def frozen_fixture(tmp_path, monkeypatch, *, sleep_seconds=0, condition="original"):
    root = tmp_path / "fixture"
    (root / "src/pferi").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "local_data").mkdir()
    (root / "outputs/run").mkdir(parents=True)
    monkeypatch.setattr(archive, "ROOT", root)
    monkeypatch.setattr(preparation, "ROOT", root)
    files = archive.FILES if condition == "original" else archive.PRESERVATION_FILES
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# frozen fixture: {name}\n", encoding="utf-8")
    (root / "src/pferi/__init__.py").write_text("", encoding="utf-8")
    (root / "src/pferi/marker.py").write_text('VALUE = "old"\n', encoding="utf-8")
    (root / "src/pferi/nested").mkdir()
    (root / "src/pferi/nested/extra.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "scripts/train_correspondence.py").write_text(_REPORT_SCRIPT, encoding="utf-8")
    plan = {
        "schema_version": ("pferi.correspondence_learning_plan.1" if condition == "original"
                           else "pferi.correspondence_preservation_plan.1"),
        "implementation_sha256": preparation.code_bindings(condition),
        "sleep_seconds": sleep_seconds,
    }
    plan_path = root / "outputs/plan.json"
    plan_path.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")
    report_path = root / "outputs/run/report.json"
    report_path.write_text(json.dumps({"frozen_code": "old"}), encoding="utf-8")
    return root, plan_path, root / "outputs/run", root / "outputs/implementation.zip"


def archive_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_capture_binds_plan_all_python_sources_and_refuses_overwrite(tmp_path, monkeypatch):
    root, plan_path, _, archive_path = frozen_fixture(tmp_path, monkeypatch)
    plan = json.loads(plan_path.read_bytes())
    plan["implementation_sha256"][archive.FILES[0]] = "0" * 64
    plan_path.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the current implementation"):
        archive.capture_implementation(plan_path, archive_path)

    plan["implementation_sha256"] = preparation.code_bindings()
    plan_path.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")
    manifest = archive.capture_implementation(plan_path, archive_path)

    with zipfile.ZipFile(archive_path) as saved:
        assert set(saved.namelist()) == set(manifest["files_sha256"]) | {"manifest.json"}
        assert all(info.date_time == (1980, 1, 1, 0, 0, 0) for info in saved.infolist())
        assert "src/pferi/nested/extra.py" in manifest["files_sha256"]
        assert manifest["plan_sha256"] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError, match="overwrite"):
        archive.capture_implementation(plan_path, archive_path)
    assert (root / "src/pferi/marker.py").read_text(encoding="utf-8") == 'VALUE = "old"\n'


def test_replay_executes_archived_code_and_preserves_saved_report(tmp_path, monkeypatch):
    root, plan_path, run_folder, archive_path = frozen_fixture(tmp_path, monkeypatch)
    archive.capture_implementation(plan_path, archive_path)
    saved_report = run_folder / "report.json"
    before = hashlib.sha256(saved_report.read_bytes()).hexdigest()
    (root / "src/pferi/marker.py").write_text('VALUE = "current"\n', encoding="utf-8")
    (root / "src/pferi/correspondence_training.py").write_text("raise RuntimeError('current code ran')\n", encoding="utf-8")

    completed = archive.replay_report(
        plan_path, run_folder, archive_path, expected_sha256=archive_sha256(archive_path),
    )

    assert json.loads(completed.stdout) == {"frozen_code": "old"}
    assert hashlib.sha256(saved_report.read_bytes()).hexdigest() == before


def test_preservation_schema_capture_verify_and_replay(tmp_path, monkeypatch):
    root, plan_path, run_folder, archive_path = frozen_fixture(
        tmp_path, monkeypatch, condition="preservation",
    )
    manifest = archive.capture_implementation(plan_path, archive_path)
    assert set(manifest["implementation_sha256"]) == set(archive.PRESERVATION_FILES)
    assert archive.verify_implementation_archive(
        plan_path, archive_path, expected_sha256=archive_sha256(archive_path),
    ) == manifest
    (root / "src/pferi/marker.py").write_text('VALUE = "current"\n', encoding="utf-8")

    completed = archive.replay_report(
        plan_path, run_folder, archive_path, expected_sha256=archive_sha256(archive_path),
    )

    assert json.loads(completed.stdout) == {"frozen_code": "old"}
    assert json.loads((run_folder / "report.json").read_bytes()) == {"frozen_code": "old"}


def test_archive_capture_rejects_schema_with_the_other_condition_binding(tmp_path, monkeypatch):
    _, plan_path, _, archive_path = frozen_fixture(
        tmp_path, monkeypatch, condition="preservation",
    )
    plan = json.loads(plan_path.read_bytes())
    plan["schema_version"] = "pferi.correspondence_learning_plan.1"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    with pytest.raises(ValueError, match="differs from the current implementation"):
        archive.capture_implementation(plan_path, archive_path)


def test_archive_verification_rejects_corruption_and_traversal(tmp_path, monkeypatch):
    _, plan_path, _, archive_path = frozen_fixture(tmp_path, monkeypatch)
    archive.capture_implementation(plan_path, archive_path)
    with zipfile.ZipFile(archive_path) as source:
        entries = {info.filename: source.read(info) for info in source.infolist()}
    source_name = next(name for name in entries if name.startswith("src/"))

    corrupt_path = archive_path.with_name("corrupt.zip")
    corrupted = {**entries, source_name: entries[source_name] + b"tamper"}
    with zipfile.ZipFile(corrupt_path, "w") as target:
        for name, content in corrupted.items():
            target.writestr(name, content)
    with pytest.raises(ValueError, match="hash differs"):
        archive.verify_implementation_archive(
            plan_path, corrupt_path, expected_sha256=archive_sha256(corrupt_path),
        )

    duplicate_path = archive_path.with_name("duplicate.zip")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(duplicate_path, "w") as target:
            for name, content in entries.items():
                target.writestr(name, content)
            target.writestr(source_name, entries[source_name])
    with pytest.raises(ValueError, match="duplicate implementation archive entries"):
        archive.verify_implementation_archive(
            plan_path, duplicate_path, expected_sha256=archive_sha256(duplicate_path),
        )

    traversal_path = archive_path.with_name("traversal.zip")
    traversed = {("../outside.py" if name == source_name else name): content
                 for name, content in entries.items()}
    with zipfile.ZipFile(traversal_path, "w") as target:
        for name, content in traversed.items():
            target.writestr(name, content)
    with pytest.raises(ValueError, match="unsafe implementation archive member"):
        archive.verify_implementation_archive(
            plan_path, traversal_path, expected_sha256=archive_sha256(traversal_path),
        )


def test_replay_refuses_missing_report_and_exposes_timeout(tmp_path, monkeypatch):
    root, plan_path, run_folder, archive_path = frozen_fixture(tmp_path, monkeypatch, sleep_seconds=1)
    archive.capture_implementation(plan_path, archive_path)
    expected_sha256 = archive_sha256(archive_path)
    (run_folder / "report.json").unlink()
    with pytest.raises(FileNotFoundError, match="report is missing"):
        archive.replay_report(plan_path, run_folder, archive_path, expected_sha256=expected_sha256)

    (run_folder / "report.json").write_text(json.dumps({"frozen_code": "old"}), encoding="utf-8")
    with pytest.raises(subprocess.TimeoutExpired):
        archive.replay_report(
            plan_path, run_folder, archive_path, timeout=0.05, expected_sha256=expected_sha256,
        )


def test_replay_failure_includes_child_diagnostics(tmp_path, monkeypatch):
    root, plan_path, run_folder, archive_path = frozen_fixture(tmp_path, monkeypatch)
    (root / "scripts/train_correspondence.py").write_text(
        "import sys\nprint('fixture stdout')\nprint('fixture stderr', file=sys.stderr)\nraise SystemExit(3)\n",
        encoding="utf-8",
    )
    plan = json.loads(plan_path.read_bytes())
    plan["implementation_sha256"] = preparation.code_bindings()
    plan_path.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")
    archive.capture_implementation(plan_path, archive_path)

    with pytest.raises(RuntimeError, match="fixture stderr") as error:
        archive.replay_report(
            plan_path, run_folder, archive_path, expected_sha256=archive_sha256(archive_path),
        )
    assert "fixture stdout" in str(error.value)


def test_trusted_archive_hash_rejects_self_consistent_repack_of_unbound_file(tmp_path, monkeypatch):
    _, plan_path, _, archive_path = frozen_fixture(tmp_path, monkeypatch)
    archive.capture_implementation(plan_path, archive_path)
    trusted_sha256 = archive_sha256(archive_path)
    with zipfile.ZipFile(archive_path) as source:
        entries = {info.filename: source.read(info) for info in source.infolist()}
    manifest = json.loads(entries["manifest.json"])
    unbound_name = "src/pferi/__init__.py"
    changed_source = b"VALUE = 'repacked'\n"
    manifest["files_sha256"][unbound_name] = hashlib.sha256(changed_source).hexdigest()
    entries[unbound_name] = changed_source
    entries["manifest.json"] = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with zipfile.ZipFile(archive_path, "w") as repacked:
        for name, content in entries.items():
            repacked.writestr(name, content)

    with pytest.raises(ValueError, match="whole-file SHA-256"):
        archive.verify_implementation_archive(plan_path, archive_path, expected_sha256=trusted_sha256)

