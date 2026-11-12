from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import subprocess
import threading
import zipfile
from pathlib import Path

import pytest

from pferi import producer_release
from pferi.producer_release import build_producer_release, _engineering_status
from pferi.producer_release import _current_public_files, _source_patch
from pferi.data.review_materials import _synthetic_smoke_wrapper


REQUIRED_CHECKS = {
    "full_suite",
    "parser_schema",
    "quality_cli",
    "legacy_compatibility",
    "protected_integrity",
    "clean_install",
    "python311",
    "static_analysis",
    "package_integrity",
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def test_source_inventory_excludes_generated_installation_metadata(tmp_path):
    source = tmp_path / "src/pferi"
    source.mkdir(parents=True)
    (source / "example.py").write_text("value = 1\n")
    metadata = tmp_path / "src/pferi.egg-info"
    metadata.mkdir()
    (metadata / "SOURCES.txt").write_text("generated build inventory without newline")
    assert _current_public_files(tmp_path) == {"src/pferi/example.py": b"value = 1\n"}


def test_source_patch_preserves_missing_eof_newlines_and_applies_exactly(tmp_path):
    prior = "old text without newline"
    current = b"updated text without newline"
    baseline = {"files": {"README.md": {"text": prior, "sha256": _digest(prior.encode())}}}
    patch, _ = _source_patch(baseline, {"README.md": current})
    (tmp_path / "README.md").write_bytes(current)
    (tmp_path / "changes.patch").write_text(patch)
    result = subprocess.run(
        ["git", "apply", "--reverse", "--check", "changes.patch"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert patch.count("\\ No newline at end of file") == 2


def _inputs(tmp_path, *, counts=(3, 0, 0), checks=None):
    secret_marker = "sealed-" + tmp_path.name
    protected = tmp_path / "preserved-private-input.json"
    protected.write_text(json.dumps({"individual_id": secret_marker}), encoding="utf-8")
    local = tmp_path / "requirements-local.txt"
    local.write_text("numpy==2.3.4\npytest==8.4.2\n", encoding="utf-8")
    producer = tmp_path / "requirements-producer.txt"
    producer.write_text("torch==2.8.0\ntransformers==4.57.1\n", encoding="utf-8")
    baseline = {
        "files": {
            "README.md": {"text": "baseline readme\n", "sha256": _digest(b"baseline readme\n")},
            "configs/resources.yaml": {"text": secret_marker, "sha256": _digest(secret_marker.encode())},
        },
        "protected": {str(protected): _digest(protected.read_bytes())},
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    evidence = {
        "schema_version": "pferi.producer_release_evidence.1",
        "checks": checks or {name: {"status": "PASSED"} for name in REQUIRED_CHECKS},
        "tests": dict(zip(("passed", "failed", "skipped"), counts)),
        "clean_install": {"status": "PASSED"},
        "python311": {"status": "PASSED"},
        "findings": [{
            "severity": "P2", "status": "FIXED", "title": "Fixture finding",
            "root_cause": "The fixture omitted the verification field.",
            "reproduction": "Run the focused fixture check.",
            "fix": "Add the field to the fixture.",
            "regression_check": "Assert the field is retained.",
            "risk": "No known residual risk.",
        }],
        "gpu": {"status": "NOT_EXECUTED", "real_model_execution": False},
        "versions": {"python": "3.11.9", "uv": "0.9.0"},
        "dependencies": {"pinned": {"torch": "2.8.0"}, "installed": {"pytest": "8.4.2"}},
        "config_sha256": "a" * 64,
        "dependency_exports": {"local": str(local), "producer": str(producer)},
        "commands": [{"command": "python -m pytest tests/test_producer_release.py", "return_code": 0, "result": "passed"}],
        "test_history": [{"command": "python -m pytest tests/test_producer_release.py", "return_code": 0, "result": "passed"}],
        "environment": {"python": "3.11.9", "platform": "test"},
        "coverage": {"synthetic_cases": 3},
    }
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    junit = tmp_path / "tests.xml"
    testcase_xml = "".join(f'<testcase classname="release" name="case-{index}" />' for index in range(counts[0]))
    if counts[2]:
        testcase_xml += ''.join('<testcase classname="release" name="skipped"><skipped /></testcase>' for _ in range(counts[2]))
    if counts[1]:
        testcase_xml += ''.join('<testcase classname="release" name="failed"><failure /></testcase>' for _ in range(counts[1]))
    junit.write_text(f"<testsuite>{testcase_xml}</testsuite>", encoding="utf-8")
    return baseline_path, evidence_path, junit, protected, str(tmp_path), secret_marker


def test_release_binds_junit_protected_inputs_and_portable_bundle(tmp_path, monkeypatch):
    baseline, evidence, junit, protected, private_path, secret_marker = _inputs(tmp_path)
    output = tmp_path / "release"
    expected_exports = {
        "local": (tmp_path / "requirements-local.txt").read_bytes(),
        "producer": (tmp_path / "requirements-producer.txt").read_bytes(),
    }
    monkeypatch.setattr(producer_release, "_canonical_dependency_exports", lambda root: (expected_exports, "uv test-version"))

    manifest = build_producer_release(
        output, baseline_path=baseline, evidence_path=evidence, junit_path=junit,
    )

    assert manifest["status"] == "ENGINEERING_ACCEPTED"
    assert manifest["tests"] == {"passed": 3, "failed": 0, "skipped": 0}
    assert manifest["protected_baseline"] == {"file_count": 1, "unchanged": True}
    assert manifest["gpu"]["status"] == "NOT_EXECUTED"
    assert manifest["research_status"] == "HOLD"
    assert manifest["e_target_status"] == "HOLD_NO_QUALIFIED_E_TARGETS"
    assert manifest["protocol_review_flags"] == [{
        "flag": "SIDE_WITHOUT_TWO_LOCATED_REGIONS",
        "status": "ResearchDecisionRequired",
        "validation_effect": "UNCHANGED",
    }]
    assert (output / "tests.xml").read_bytes() == junit.read_bytes()
    assert "ENGINEERING_ACCEPTED" in (output / "README.md").read_text(encoding="utf-8")
    assert "SIDE_WITHOUT_TWO_LOCATED_REGIONS" in (output / "remaining-risks.md").read_text(encoding="utf-8")
    readme = (output / "README.md").read_text(encoding="utf-8")
    assert "unzip pferi-producer-final.zip" in readme
    assert "python -m pip install --require-hashes --requirement requirements-producer.txt" in readme
    assert "python -m pip install --no-deps ." in readme
    assert "bash synthetic-smoke/run.sh" in readme
    assert "atomically creates a persistent `<output>.attempt/` claim" in readme
    smoke_status = json.loads((output / "synthetic-smoke/status.json").read_text(encoding="utf-8"))
    assert smoke_status["status"] == "NOT_EXECUTED"
    assert (output / "synthetic-smoke/run.sh").read_bytes() == _synthetic_smoke_wrapper()
    smoke_readme = (output / "synthetic-smoke/README.md").read_text(encoding="utf-8")
    assert "NOT_EXECUTED" in smoke_readme and "bash synthetic-smoke/run.sh" in smoke_readme
    audit = (output / "engineering-audit.md").read_text(encoding="utf-8")
    assert "Root cause" in audit and "Environment" in audit and "Test history" in audit
    runtime_record = (output / "modelscope-run.md").read_text(encoding="utf-8")
    assert "NOT_EXECUTED" in runtime_record and "Software versions" in runtime_record
    assert manifest["evidence"]["junit_sha256"] == _digest(junit.read_bytes())
    dependency_proof = manifest["dependency_verification"]
    assert dependency_proof["uv_version"] == "uv test-version"
    assert dependency_proof["lockfile"]["sha256"] == _digest((Path(__file__).resolve().parents[1] / "uv.lock").read_bytes())
    assert dependency_proof["exports"]["local"]["sha256"] == _digest(expected_exports["local"])
    assert dependency_proof["exports"]["producer"]["sha256"] == _digest(expected_exports["producer"])
    assert dependency_proof["commands"]["producer"][-2:] == ["--extra", "producer"]
    assert dependency_proof["commands"]["producer"][-4:-2] == ["--extra", "test"]
    sanitized = (output / "evidence.json").read_text(encoding="utf-8")
    assert str(protected) not in sanitized
    assert str(Path(private_path) / "requirements-local.txt") not in sanitized
    assert '"local": "requirements-local.txt"' in sanitized
    assert secret_marker not in (output / "changes.patch").read_text(encoding="utf-8")
    patch = (output / "changes.patch").read_text(encoding="utf-8")
    excluded_header = "configs/" + "resources.yaml"
    assert all(
        not line.endswith(excluded_header)
        for line in patch.splitlines() if line.startswith(("--- ", "+++ "))
    )
    assert "release-manifest.json" not in manifest["files_sha256"]
    for name, digest in manifest["files_sha256"].items():
        assert _digest((output / name).read_bytes()) == digest

    with zipfile.ZipFile(output / "pferi-producer-final.zip") as archive:
        names = set(archive.namelist())
        assert "pferi-producer/uv.lock" in names
        assert "pferi-producer/tests/test_producer_release.py" in names
        assert "pferi-producer/scripts/build_producer_release.py" in names
        assert "pferi-producer/requirements-local.txt" in names
        assert "pferi-producer/requirements-producer.txt" in names
        assert "pferi-producer/synthetic-smoke/run.sh" in names
        assert not any(name.startswith(("pferi-producer/configs/", "pferi-producer/local_data/", "pferi-producer/outputs/")) for name in names)
        wrapper = archive.read("pferi-producer/synthetic-smoke/run.sh").decode("utf-8")
        assert "attempt.exitcode" in wrapper and "Refusing to reuse" in wrapper
        assert private_path.encode() not in b"".join(archive.read(name) for name in names)

    assert all(
        secret_marker not in path.read_text(encoding="utf-8", errors="ignore")
        for path in output.rglob("*") if path.is_file()
    )

    with pytest.raises(FileExistsError):
        build_producer_release(
            output, baseline_path=baseline, evidence_path=evidence, junit_path=junit,
        )


def test_release_is_not_accepted_for_unknown_checks_or_skipped_tests():
    protected = {"file_count": 0, "unchanged": True}
    evidence = {
        "checks": {**{name: "PASSED" for name in REQUIRED_CHECKS}, "unreported_check": "UNKNOWN"},
        "findings": [],
        "clean_install": {"status": "PASSED"},
        "python311": {"status": "PASSED"},
    }
    status, audit = _engineering_status(
        evidence, {"passed": 3, "failed": 0, "skipped": 1}, protected,
    )
    assert status == "NOT_ACCEPTED"
    assert audit["criteria"]["checks_passed"] is False
    assert audit["criteria"]["tests_clean"] is False


def test_release_requires_every_named_check_and_at_least_one_passed_test():
    protected = {"file_count": 0, "unchanged": True}
    evidence = {"checks": {name: "PASSED" for name in REQUIRED_CHECKS - {"package_integrity"}}, "findings": []}
    status, audit = _engineering_status(evidence, {"passed": 0, "failed": 0, "skipped": 0}, protected)
    assert status == "NOT_ACCEPTED"
    assert audit["criteria"]["required_checks_present"] is False
    assert audit["criteria"]["tests_passed_positive"] is False


def test_release_refuses_junit_count_mismatch_before_creating_output(tmp_path):
    baseline, evidence, junit, _, _, _ = _inputs(tmp_path, counts=(2, 0, 0))
    junit.write_text('<testsuite><testcase classname="release" name="one" /></testsuite>', encoding="utf-8")
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="test counts differ from JUnit XML"):
        build_producer_release(
            output, baseline_path=baseline, evidence_path=evidence, junit_path=junit,
        )
    assert not output.exists()


def test_release_rejects_dependency_export_that_differs_from_locked_export(tmp_path, monkeypatch):
    baseline, evidence, junit, *_ = _inputs(tmp_path)
    monkeypatch.setattr(
        producer_release,
        "_canonical_dependency_exports",
        lambda root: ({"local": b"numpy==0\n", "producer": (tmp_path / "requirements-producer.txt").read_bytes()}, "uv test-version"),
    )
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="does not match the frozen offline uv export"):
        build_producer_release(output, baseline_path=baseline, evidence_path=evidence, junit_path=junit)
    assert not output.exists()


def test_release_rejects_missing_dependency_export_file(tmp_path, monkeypatch):
    baseline, evidence_path, junit, *_ = _inputs(tmp_path)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["dependency_exports"]["local"] = str(tmp_path / "missing-requirements-local.txt")
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    expected = {
        "local": b"numpy==2.3.4\npytest==8.4.2\n",
        "producer": (tmp_path / "requirements-producer.txt").read_bytes(),
    }
    monkeypatch.setattr(producer_release, "_canonical_dependency_exports", lambda root: (expected, "uv test-version"))
    output = tmp_path / "release"
    with pytest.raises(FileNotFoundError, match="dependency export 'local' is not a file"):
        build_producer_release(output, baseline_path=baseline, evidence_path=evidence_path, junit_path=junit)
    assert not output.exists()


def test_canonical_dependency_exports_requires_uv(monkeypatch):
    monkeypatch.setattr(producer_release.shutil, "which", lambda command: None)
    with pytest.raises(FileNotFoundError, match="uv is required"):
        producer_release._canonical_dependency_exports(Path.cwd())


def test_release_cli_prefers_bundled_sources_over_an_installed_package(tmp_path):
    stale_package = tmp_path / "stale" / "pferi"
    stale_package.mkdir(parents=True)
    (stale_package / "__init__.py").write_text("", encoding="utf-8")
    (stale_package / "producer_release.py").write_text("raise RuntimeError('stale installed package imported')\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts/build_producer_release.py"
    environment = dict(os.environ, PYTHONPATH=str(stale_package.parent))
    result = subprocess.run(
        [os.sys.executable, str(script), "--help"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--evidence EVIDENCE" in result.stdout


def test_synthetic_smoke_wrapper_records_one_failed_attempt_and_refuses_retry(tmp_path):
    wrapper = tmp_path / "run.sh"
    wrapper.write_bytes(_synthetic_smoke_wrapper())
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python"
    fake_python.write_text("#!/bin/sh\nprintf 'synthetic attempt\\n'\nexit 7\n", encoding="utf-8")
    fake_python.chmod(0o755)
    output = tmp_path / "nested" / "smoke-run"
    environment = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    first = subprocess.run(
        ["sh", str(wrapper), str(output), str(tmp_path / "cache")],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    log = Path(f"{output}.attempt.log")
    exitcode = Path(f"{output}.attempt.exitcode")
    assert first.returncode == 7
    assert Path(f"{output}.attempt").is_dir()
    assert log.read_text(encoding="utf-8") == "synthetic attempt\n"
    assert exitcode.read_text(encoding="utf-8") == "7\n"

    second = subprocess.run(
        ["sh", str(wrapper), str(output), str(tmp_path / "cache")],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert second.returncode == 1
    assert "Refusing to reuse" in second.stderr
    assert log.read_text(encoding="utf-8") == "synthetic attempt\n"
    assert exitcode.read_text(encoding="utf-8") == "7\n"


def test_synthetic_smoke_wrapper_claims_concurrent_first_attempt_atomically(tmp_path):
    wrapper = tmp_path / "run.sh"
    wrapper.write_bytes(_synthetic_smoke_wrapper())
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    barrier_dir = tmp_path / "mkdir-barrier"
    barrier_dir.mkdir()
    call_dir = tmp_path / "python-calls"
    call_dir.mkdir()
    real_mkdir = shutil.which("mkdir")
    assert real_mkdir is not None
    fake_mkdir = fake_bin / "mkdir"
    fake_mkdir.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        f"barrier = Path({str(barrier_dir)!r})\n"
        "if len(sys.argv) > 1 and sys.argv[1] == '-p':\n"
        "    (barrier / str(os.getpid())).touch()\n"
        "    deadline = time.monotonic() + 5\n"
        "    while len(list(barrier.iterdir())) < 2 and time.monotonic() < deadline:\n"
        "        time.sleep(0.01)\n"
        "    if len(list(barrier.iterdir())) < 2:\n"
        "        raise SystemExit(77)\n"
        f"os.execv({real_mkdir!r}, [{real_mkdir!r}, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    fake_mkdir.chmod(0o755)
    fake_python = fake_bin / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        ": > \"$FAKE_PYTHON_CALLS/$$\"\n"
        "printf 'synthetic concurrent attempt\\n'\n"
        "sleep 0.2\n"
        "exit 7\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    environment = dict(
        os.environ,
        PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        FAKE_PYTHON_CALLS=str(call_dir),
    )
    output = tmp_path / "nested" / "smoke-run"
    start = threading.Barrier(2)

    def invoke():
        start.wait(timeout=5)
        return subprocess.run(
            ["sh", str(wrapper), str(output), str(tmp_path / "cache")],
            cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: invoke(), range(2)))

    assert sorted(result.returncode for result in results) == [1, 7], [
        {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        for result in results
    ]
    loser = next(result for result in results if result.returncode == 1)
    assert "Refusing to reuse" in loser.stderr
    assert len(list(call_dir.iterdir())) == 1
    assert (tmp_path / "nested" / "smoke-run.attempt").is_dir()
    assert Path(f"{output}.attempt.log").read_text(encoding="utf-8") == "synthetic concurrent attempt\n"
    assert Path(f"{output}.attempt.exitcode").read_text(encoding="utf-8") == "7\n"
