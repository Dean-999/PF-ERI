"""Build a provenance-bound engineering release for the producer software."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from pferi.data.review_materials import build_producer_bundle, _synthetic_smoke_wrapper
from pferi.annotation_producer import PRODUCER_VERSION_V2, _producer_input_commit


RELEASE_SCHEMA = "pferi.producer_release.1"
EVIDENCE_SCHEMA = "pferi.producer_release_evidence.1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PUBLIC_ROOT_FILES = {"README.md", "AGENTS.md", "pyproject.toml", "uv.lock"}
_PUBLIC_DIRS = {"docs", "prd", "results", "scripts", "src", "tests"}
_PATCH_SUFFIXES = {".json", ".lock", ".md", ".py", ".rst", ".sh", ".toml", ".txt", ".yaml", ".yml"}
_REQUIRED_CHECKS = {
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
_PACKAGE_INSTALL_COMMANDS = (
    "unzip pferi-producer-final.zip",
    "cd pferi-producer",
    "python -m pip install --require-hashes --requirement requirements-producer.txt",
    "python -m pip install --no-deps .",
    "bash synthetic-smoke/run.sh",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: JSON root must be an object")
    return value


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _valid_digest(value: object, where: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{where} must be a lowercase SHA-256 digest")
    return value


def _status(value: object) -> str:
    if isinstance(value, dict):
        value = value.get("status")
    return value.upper() if isinstance(value, str) else "UNKNOWN"


def _counts_from_junit(path: Path) -> dict:
    try:
        root = ET.fromstring(path.read_bytes())
    except (ET.ParseError, OSError) as error:
        raise ValueError(f"invalid JUnit XML: {error}") from error
    cases = list(root.iter("testcase"))
    failures = sum(any(child.tag in {"failure", "error"} for child in case) for case in cases)
    skipped = sum(any(child.tag == "skipped" for child in case) for case in cases)
    return {"passed": len(cases) - failures - skipped, "failed": failures, "skipped": skipped}


def _validated_tests(evidence: dict, junit_path: Path) -> dict:
    value = evidence.get("tests")
    if not isinstance(value, dict):
        raise ValueError("evidence.tests must contain passed, failed and skipped counts")
    counts = {}
    for name in ("passed", "failed", "skipped"):
        count = value.get(name)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"evidence.tests.{name} must be a nonnegative integer")
        counts[name] = count
    junit_counts = _counts_from_junit(junit_path)
    if counts != junit_counts:
        raise ValueError(f"test counts differ from JUnit XML: evidence={counts}, junit={junit_counts}")
    return counts


def _load_baseline(path: Path) -> dict:
    baseline = _json(path)
    files, protected = baseline.get("files"), baseline.get("protected")
    if not isinstance(files, dict) or not isinstance(protected, dict):
        raise ValueError("baseline must contain files and protected mappings")
    for name, record in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or "\\" in name or any(part in {"", ".", ".."} for part in relative.parts):
            raise ValueError(f"baseline file key is not a safe relative path: {name!r}")
        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
            raise ValueError(f"baseline file {name!r} must include its source text")
        expected = _valid_digest(record.get("sha256"), f"baseline.files[{name!r}].sha256")
        if _sha256(record["text"].encode("utf-8")) != expected:
            raise ValueError(f"baseline source text hash does not match for {name!r}")
    for name, digest in protected.items():
        if not Path(name).is_absolute():
            raise ValueError(f"protected baseline path must be absolute: {name!r}")
        _valid_digest(digest, f"baseline.protected[{name!r}]")
    return baseline


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_public(relative: str) -> bool:
    path = PurePosixPath(relative)
    return relative in _PUBLIC_ROOT_FILES or bool(path.parts and path.parts[0] in _PUBLIC_DIRS)


def _current_public_files(root: Path) -> dict[str, bytes]:
    files = {name: (root / name).read_bytes() for name in _PUBLIC_ROOT_FILES if (root / name).is_file()}
    for directory in _PUBLIC_DIRS:
        folder = root / directory
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in _PATCH_SUFFIXES and not any(
                part == "__pycache__" or part.endswith(".egg-info") for part in path.parts
            ):
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def _source_patch(baseline: dict, current: dict[str, bytes]) -> tuple[str, dict[str, str | None]]:
    old_files = {name: record["text"] for name, record in baseline["files"].items() if _is_public(name)}
    all_names = sorted(set(old_files) | set(current))
    patch = []
    changed_hashes = {}
    for name in all_names:
        old_text = old_files.get(name)
        new_bytes = current.get(name)
        new_text = new_bytes.decode("utf-8") if new_bytes is not None else None
        if old_text == new_text:
            continue
        changed_hashes[name] = _sha256(new_bytes) if new_bytes is not None else None
        for line in difflib.unified_diff(
            old_text.splitlines(keepends=True) if old_text is not None else [],
            new_text.splitlines(keepends=True) if new_text is not None else [],
            fromfile=f"a/{name}" if old_text is not None else "/dev/null",
            tofile=f"b/{name}" if new_text is not None else "/dev/null",
        ):
            patch.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(patch), changed_hashes


def _protected_status(protected: dict) -> dict:
    unchanged = True
    for name, expected in protected.items():
        path = Path(name)
        actual = _sha256(path.read_bytes()) if path.is_file() else None
        unchanged = unchanged and actual == expected
    return {"file_count": len(protected), "unchanged": unchanged}


def _unresolved_high_findings(evidence: dict) -> list[dict]:
    findings = evidence.get("findings")
    if not isinstance(findings, list):
        raise ValueError("evidence.findings must be a list")
    unresolved = []
    resolved = {"CLOSED", "FIXED", "RESOLVED", "DISMISSED"}
    for finding in findings:
        if not isinstance(finding, dict):
            raise ValueError("each evidence finding must be an object")
        severity = str(finding.get("severity", "UNKNOWN")).upper()
        state = str(finding.get("status", "UNRESOLVED")).upper()
        if severity in {"P0", "P1"} and state not in resolved and finding.get("resolved") is not True:
            unresolved.append(finding)
    return unresolved


def _engineering_status(evidence: dict, tests: dict, protected: dict) -> tuple[str, dict]:
    checks = evidence.get("checks")
    if not isinstance(checks, dict):
        checks = {}
    check_statuses = {str(name): _status(value) for name, value in checks.items()}
    unresolved = _unresolved_high_findings(evidence)
    required_checks_present = _REQUIRED_CHECKS.issubset(check_statuses)
    exact_check_set = set(check_statuses) == _REQUIRED_CHECKS
    criteria = {
        "required_checks_present": required_checks_present,
        "exact_check_set": exact_check_set,
        "checks_passed": exact_check_set and all(check_statuses.get(name) == "PASSED" for name in _REQUIRED_CHECKS),
        "tests_passed_positive": tests["passed"] > 0,
        "tests_clean": tests["failed"] == 0 and tests["skipped"] == 0,
        "clean_install_passed": _status(evidence.get("clean_install")) == "PASSED",
        "python311_passed": _status(evidence.get("python311")) == "PASSED",
        "no_unresolved_p0_p1": not unresolved,
        "protected_files_unchanged": protected["unchanged"],
    }
    status = "ENGINEERING_ACCEPTED" if all(criteria.values()) else "NOT_ACCEPTED"
    return status, {"criteria": criteria, "checks": check_statuses, "unresolved_p0_p1": len(unresolved)}


def _gpu_summary(evidence: dict) -> dict:
    gpu = evidence.get("gpu")
    if not isinstance(gpu, dict):
        return {"status": "NOT_EXECUTED", "real_model_execution": False}
    proof = gpu.get("evidence")
    real = gpu.get("real_model_execution") is True and bool(proof)
    status = _status(gpu) if real and _status(gpu) in {"PASSED", "FAILED"} else "NOT_EXECUTED"
    return {"status": status, "real_model_execution": real, **({"evidence": proof} if real else {})}


_UV_EXPORT_OPTIONS = (
    "export", "--frozen", "--offline", "--no-dev", "--no-editable",
    "--no-emit-project", "--no-header", "--no-annotate",
)


def _canonical_dependency_exports(root: Path) -> tuple[dict[str, bytes], str]:
    uv = shutil.which("uv")
    if uv is None:
        raise FileNotFoundError("uv is required to verify dependency exports against uv.lock")
    version_result = subprocess.run(
        [uv, "--version"], cwd=root, capture_output=True, check=False, timeout=30,
    )
    if version_result.returncode != 0:
        raise RuntimeError(f"uv --version failed with exit code {version_result.returncode}")
    uv_version = version_result.stdout.decode("utf-8").strip()
    if not uv_version:
        raise RuntimeError("uv --version returned no version")

    expected = {}
    extras = {"local": ("test",), "producer": ("test", "producer")}
    for name, selected_extras in extras.items():
        command = [uv, *_UV_EXPORT_OPTIONS]
        for extra in selected_extras:
            command.extend(("--extra", extra))
        result = subprocess.run(
            command, cwd=root, capture_output=True, check=False, timeout=120,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"uv export for {name!r} failed with exit code {result.returncode}: {stderr}")
        if not result.stdout or b"\x00" in result.stdout:
            raise ValueError(f"uv export for {name!r} returned empty or non-text output")
        expected[name] = result.stdout
    return expected, uv_version


def _dependency_exports(evidence: dict, staging: Path, expected: dict[str, bytes]) -> dict[str, dict[str, str]]:
    exports = evidence.get("dependency_exports")
    if not isinstance(exports, dict) or set(exports) != {"local", "producer"}:
        raise ValueError("evidence.dependency_exports must map local and producer to export paths")
    records = {}
    for key, name in (("local", "requirements-local.txt"), ("producer", "requirements-producer.txt")):
        source = exports[key]
        if not isinstance(source, str) or not Path(source).is_file():
            raise FileNotFoundError(f"dependency export {key!r} is not a file")
        data = Path(source).read_bytes()
        if not data or b"\x00" in data:
            raise ValueError(f"dependency export {key!r} is empty or not plain text")
        if data != expected[key]:
            raise ValueError(f"dependency export {key!r} does not match the frozen offline uv export")
        (staging / name).write_bytes(data)
        records[key] = {"path": name, "sha256": _sha256(data)}
    return records


def _version_details(root: Path, evidence: dict) -> dict:
    project_text = (root / "pyproject.toml").read_text(encoding="utf-8")
    project_match = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', project_text)
    producer_text = (root / "src/pferi/annotation_producer.py").read_text(encoding="utf-8")
    producer_match = re.search(r'^PRODUCER_VERSION_V2\s*=\s*"([^"]+)"', producer_text, re.M)
    validator_text = (root / "src/pferi/producer_validation.py").read_text(encoding="utf-8")
    validator_match = re.search(r'^VALIDATOR_VERSION\s*=\s*"([^"]+)"', validator_text, re.M)
    if not project_match or not producer_match or not validator_match:
        raise ValueError("could not read project, producer and validator versions from source")
    versions = {
        "project": project_match.group(1),
        "producer": producer_match.group(1),
        "validator": validator_match.group(1),
        "release_schema": RELEASE_SCHEMA,
        "evidence_schema": EVIDENCE_SCHEMA,
    }
    supplied = evidence.get("versions")
    if isinstance(supplied, dict):
        versions["evidence"] = supplied
    return versions


def _gpu_report(gpu: dict) -> str:
    return f"Status: **{gpu['status']}**. Real model execution evidence: **{gpu['real_model_execution']}**."


def _records_text(value: object, *, empty: str) -> str:
    if value in (None, [], {}):
        return empty
    if isinstance(value, str):
        return value
    return "```json\n" + json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n```"


def _finding_lines(findings: list[dict]) -> str:
    if not findings:
        return "No findings were supplied."
    sections = []
    for index, finding in enumerate(findings, 1):
        title = finding.get("title", finding.get("summary", f"Finding {index}"))
        fields = (
            ("Severity", finding.get("severity")),
            ("Status", finding.get("status")),
            ("Root cause", finding.get("root_cause")),
            ("Reproduction", finding.get("reproduction", finding.get("repro"))),
            ("Fix", finding.get("fix")),
            ("Regression check", finding.get("regression", finding.get("regression_check"))),
            ("Risk", finding.get("risk", finding.get("residual_risk"))),
        )
        details = "\n".join(f"- **{label}:** {value}" for label, value in fields if value is not None)
        sections.append(f"### {title}\n\n{details or _records_text(finding, empty='No details supplied.')}")
    return "\n\n".join(sections)


def _report_files(evidence: dict, tests: dict, engineering: dict, protected: dict, gpu: dict) -> dict[str, str]:
    checks = engineering["checks"]
    check_lines = "\n".join(f"- `{name}`: {status}" for name, status in sorted(checks.items())) or "- No named engineering checks were supplied."
    commands = evidence.get("commands", [])
    coverage = evidence.get("coverage", {})
    command_text = _records_text(commands, empty="No commands were recorded.")
    coverage_text = _records_text(coverage, empty="No coverage summary was supplied.")
    risks = evidence.get("risks", evidence.get("remaining_risks", []))
    risk_lines = "\n".join(f"- {item}" if isinstance(item, str) else f"- {json.dumps(item, sort_keys=True)}" for item in risks) if isinstance(risks, list) else ""
    if not risk_lines:
        risk_lines = "- Engineering checks do not establish scientific utility or qualified E targets."
    accepted = engineering["status"]
    protected_text = "unchanged" if protected["unchanged"] else "changed or unavailable"
    test_history_text = _records_text(evidence.get("test_history"), empty="No earlier test history was supplied.")
    environment_text = _records_text(evidence.get("environment"), empty="No environment details were supplied.")
    findings_text = _finding_lines(evidence.get("findings", []))
    supplied_versions = _records_text(evidence.get("versions", {}), empty="No software versions were supplied.")
    gpu_record = evidence.get("gpu", {})
    gpu_reason = gpu_record.get("no_access_reason", gpu_record.get("reason", "No GPU execution/access evidence was supplied.")) if isinstance(gpu_record, dict) else "No GPU execution/access evidence was supplied."
    gpu_return = gpu_record.get("return_code", "NOT_EXECUTED") if isinstance(gpu_record, dict) else "NOT_EXECUTED"
    package_commands = "\n".join(f"{index}. `{command}`" for index, command in enumerate(_PACKAGE_INSTALL_COMMANDS, 1))
    reports = {
        "README.md": f"""# PF-ERI Producer Release

Engineering release status: **{accepted}**.

This package contains the PF-ERI producer software and verification materials. Engineering acceptance does not establish identity accuracy, research acceptance, or E supervision. Research and E remain **HOLD**. GPU execution is independent: {_gpu_report(gpu)}

The release ZIP is the software checkout. Extract it, install the locked producer dependencies, install the package without resolving dependencies again, and run the synthetic geometry smoke from the extracted project root:

```sh
{chr(10).join(_PACKAGE_INSTALL_COMMANDS)}
```

The smoke wrapper atomically creates a persistent `<output>.attempt/` claim before invoking the CLI, so concurrent starts and retries are refused. It saves console output as `<output>.attempt.log` and its exit code as `<output>.attempt.exitcode`. It creates synthetic geometry only; it does not use animal photographs or labels. It loads the pinned Qwen runtime and may download model files to the configured cache. For this release, GPU smoke execution is **{gpu['status']}**; no result should be inferred from mocked tests.

For source-only checks, use `requirements-local.txt` and run `python -m pytest tests/`. `uv.lock` records the locked environment. Use Python 3.11 for the verified clean-install path.
""",
        "test-summary.md": f"""# Test Summary

JUnit XML and the supplied evidence agree on **{tests['passed']} passed, {tests['failed']} failed, and {tests['skipped']} skipped** tests.

Environment:

{environment_text}

Recorded commands:

{command_text}

Earlier test history, including failures and their recorded outcomes:

{test_history_text}

Coverage summary:

{coverage_text}
""",
        "engineering-audit.md": f"""# Engineering Audit

Status: **{accepted}**.

Engineering checks:

{check_lines}

Clean install: **{_status(evidence.get('clean_install'))}**. Python 3.11: **{_status(evidence.get('python311'))}**. Protected baseline files: **{protected['file_count']} checked, {protected_text}**. Unresolved P0/P1 findings: **{engineering['unresolved_p0_p1']}**.

Findings, root causes, fixes, regression checks, and remaining risks:

{findings_text}

Environment:

{environment_text}

Recorded commands:

{command_text}

Test history:

{test_history_text}

An unknown or missing check remains unaccepted. This audit records software and packaging evidence only.
""",
        "modelscope-run.md": f"""# Model Runtime Record

GPU status: {_gpu_report(gpu)}. Return code/result: **{gpu_return}**. Access/execution reason: {gpu_reason}

Software versions recorded for this release:

{supplied_versions}

Package install and future synthetic smoke commands, to run from the extracted project directory:

{package_commands}

Recorded audit commands and their supplied return/result details:

{command_text}

GPU evidence is reported only when the evidence record explicitly identifies real model execution and supplies proof. Unit tests, mocked calls, and JUnit results do not establish GPU execution. The synthetic smoke wrapper is user-runnable and does not count as a model run performed for this release.

Use an existing authorized GPU session and Python 3.11. Do not purchase resources. Keep the model revision, prompt, precision and generation settings unchanged. The commands above make one forward/reverse attempt; a failed or invalid output is retained, not retried automatically. The runtime records GPU name/memory, package/model versions, stage, token/termination diagnostics and failures in `synthetic-smoke-run/`; the wrapper records the console log, exit code and persistent attempt claim beside it. Keep the model cache outside that output.

After the first attempt, archive all existing run/attempt files from the extracted project directory, including failures:

```sh
python -m tarfile -c pferi-synthetic-smoke-results.tar synthetic-smoke-run*
```

Return that archive together with this release's `release-manifest.json` and source ZIP. Do not return cached weights, private mappings or research photographs. If the process was externally killed, preserve an incomplete attempt claim/log and explicitly report the missing exit record. Do not delete the claim to retry.

Record installation time separately. Automatic runtime timers start at the producer entry point; a blocking vendor call can overrun before returning. Neither a hard process deadline nor end-to-end installation/GPU timing has been verified here. Stop if the declared resource allowance has been consumed rather than extending it silently.

Research status: **HOLD**. E status: **HOLD**. GPU execution is **{gpu['status']}**.
""",
        "remaining-risks.md": f"""# Remaining Risks

Research and E remain **HOLD**. No release engineering result establishes scientific benefit or qualified E targets.

Protocol review flag: `SIDE_WITHOUT_TWO_LOCATED_REGIONS` remains **ResearchDecisionRequired**; validation behavior is unchanged.

{risk_lines}

GPU status: **{gpu['status']}**. {"Real model execution evidence was recorded." if gpu['real_model_execution'] else "Real model execution was not demonstrated."}
""",
    }
    stamp = f"Producer: `{PRODUCER_VERSION_V2}`. Release schema: `{RELEASE_SCHEMA}`. Engineering: **{accepted}**. GPU: **{gpu['status']}**. Research/E: **HOLD**."
    return {name: content.replace("\n\n", f"\n\n{stamp}\n\n", 1) for name, content in reports.items()}


def build_producer_release(
    output: Path,
    *,
    baseline_path: Path,
    evidence_path: Path,
    junit_path: Path,
) -> dict:
    """Generate the release directory and software ZIP from supplied audit evidence."""
    root = _repo_root()
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"producer release output already exists: {output}")
    repair = (root / "outputs/m2/producer_repair").resolve()
    target = output.resolve()
    if target == repair or repair in target.parents or target in repair.parents:
        raise ValueError("producer release output may not overlap the preserved producer_repair artifacts")
    history = (root / "local_data/history").resolve()
    if target == history or history in target.parents:
        raise ValueError("producer release output may not be inside frozen local_data/history")

    baseline = _load_baseline(Path(baseline_path))
    evidence_raw = Path(evidence_path).read_bytes()
    evidence = json.loads(evidence_raw.decode("utf-8"))
    if not isinstance(evidence, dict) or evidence.get("schema_version") != EVIDENCE_SCHEMA:
        raise ValueError(f"evidence must use schema {EVIDENCE_SCHEMA!r}")
    tests = _validated_tests(evidence, Path(junit_path))
    protected = _protected_status(baseline["protected"])
    status, engineering = _engineering_status(evidence, tests, protected)
    sanitized = dict(evidence)
    sanitized["dependency_exports"] = {
        "local": "requirements-local.txt",
        "producer": "requirements-producer.txt",
    }
    gpu = _gpu_summary(sanitized)
    config_sha256 = _valid_digest(evidence.get("config_sha256"), "evidence.config_sha256")
    dependencies = evidence.get("dependencies")
    if not isinstance(dependencies, dict) or not isinstance(dependencies.get("pinned"), dict) or not isinstance(dependencies.get("installed"), dict):
        raise ValueError("evidence.dependencies must include pinned and installed mappings")
    if not isinstance(evidence.get("versions"), dict):
        raise ValueError("evidence.versions must be an object")
    dependencies = dict(dependencies)
    lock_bytes = (root / "uv.lock").read_bytes()
    expected_exports, uv_version = _canonical_dependency_exports(root)
    if (root / "uv.lock").read_bytes() != lock_bytes:
        raise RuntimeError("uv.lock changed while dependency exports were being verified")
    lock_sha256 = _sha256(lock_bytes)
    current = _current_public_files(root)
    changes_patch, dirty_hashes = _source_patch(baseline, current)
    commit = _producer_input_commit()
    versions = _version_details(root, sanitized)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        export_records = _dependency_exports(evidence, staging, expected_exports)
        bundle_path = staging / "pferi-producer-final.zip"
        bundle_manifest = build_producer_bundle(bundle_path, verification_folder=staging)
        with zipfile.ZipFile(bundle_path) as archive:
            members = set(archive.namelist())
        required_members = {
            "pferi-producer/uv.lock",
            "pferi-producer/tests/test_annotation_producer.py",
            "pferi-producer/tests/test_producer_validation.py",
            "pferi-producer/tests/test_producer_runtime.py",
            "pferi-producer/tests/test_producer_history.py",
            "pferi-producer/tests/test_producer_release.py",
            "pferi-producer/scripts/build_producer_release.py",
            "pferi-producer/requirements-local.txt",
            "pferi-producer/requirements-producer.txt",
            "pferi-producer/synthetic-smoke/run.sh",
        }
        if not required_members.issubset(members):
            raise ValueError(f"producer bundle is missing verification members: {sorted(required_members - members)}")
        with zipfile.ZipFile(bundle_path) as archive:
            bundled_lock = archive.read("pferi-producer/uv.lock")
            bundled_exports = {
                record["path"]: archive.read(f"pferi-producer/{record['path']}")
                for record in export_records.values()
            }
        if _sha256(bundled_lock) != lock_sha256:
            raise ValueError("producer bundle uv.lock differs from the verified lockfile")
        for record in export_records.values():
            if _sha256(bundled_exports[record["path"]]) != record["sha256"]:
                raise ValueError(f"producer bundle dependency export differs: {record['path']}")
        for excluded in ("configs/", "local_data/", "outputs/", "sources/"):
            if any(name.startswith(f"pferi-producer/{excluded}") for name in members):
                raise ValueError(f"producer bundle includes excluded material under {excluded}")

        _write_json(staging / "evidence.json", sanitized)
        (staging / "tests.xml").write_bytes(Path(junit_path).read_bytes())
        (staging / "changes.patch").write_text(changes_patch, encoding="utf-8")
        for name, content in _report_files(sanitized, tests, {**engineering, "status": status}, protected, gpu).items():
            (staging / name).write_text(content, encoding="utf-8")
        smoke_folder = staging / "synthetic-smoke"
        smoke_folder.mkdir()
        (smoke_folder / "run.sh").write_bytes(_synthetic_smoke_wrapper())
        (smoke_folder / "status.json").write_text(json.dumps({
            "schema_version": "pferi.synthetic_smoke_status.1",
            "producer_version": versions["producer"],
            "release_schema": RELEASE_SCHEMA,
            "status": "NOT_EXECUTED",
            "reason": "Release generation does not run model inference; the wrapper is provided for a user-run synthetic geometry smoke.",
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (smoke_folder / "README.md").write_text(f"""# Synthetic Geometry Smoke

Producer: `{versions['producer']}`. Release schema: `{RELEASE_SCHEMA}`. Research/E: **HOLD**.

Status: **NOT_EXECUTED** by the release generator. This wrapper calls the existing producer CLI, which creates deterministic synthetic geometry. It does not use animal photographs or labels.

From the release output directory, run these commands to extract the software, install its locked dependencies, and run the synthetic smoke:

```sh
{chr(10).join(_PACKAGE_INSTALL_COMMANDS)}
```

The wrapper atomically creates a persistent `<output>.attempt/` claim, performs one attempt, and records the console log and exit code beside the selected output path. It refuses concurrent starts, retries, and reused outputs.
""", encoding="utf-8")

        release_files = {
            path.relative_to(staging).as_posix(): _sha256(path.read_bytes())
            for path in sorted(staging.rglob("*")) if path.is_file()
        }
        manifest = {
            "schema_version": RELEASE_SCHEMA,
            "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "status": status,
            "versions": versions,
            "git_commit": commit,
            "baseline_sha256": _sha256(Path(baseline_path).read_bytes()),
            "dirty_source_hashes": dirty_hashes,
            "dependencies": dependencies,
            "dependency_verification": {
                "uv_version": uv_version,
                "commands": {
                    "local": ["uv", *_UV_EXPORT_OPTIONS, "--extra", "test"],
                    "producer": ["uv", *_UV_EXPORT_OPTIONS, "--extra", "test", "--extra", "producer"],
                },
                "lockfile": {
                    "archive_member": "pferi-producer/uv.lock",
                    "sha256": lock_sha256,
                },
                "exports": export_records,
            },
            "config_sha256": config_sha256,
            "evidence": {
                "path": "evidence.json", "sha256": release_files["evidence.json"],
                "source_sha256": _sha256(evidence_raw),
                "junit_sha256": _sha256(Path(junit_path).read_bytes()),
            },
            "tests": tests,
            "checks": engineering["checks"],
            "engineering_criteria": engineering["criteria"],
            "gpu": gpu,
            "synthetic_gpu_verification": "SYNTHETIC_GPU_VERIFIED" if gpu["status"] == "PASSED" else "NOT_VERIFIED",
            "research_status": "HOLD",
            "e_training_status": "HOLD",
            "e_target_status": "HOLD_NO_QUALIFIED_E_TARGETS",
            "protocol_review_flags": [{
                "flag": "SIDE_WITHOUT_TWO_LOCATED_REGIONS",
                "status": "ResearchDecisionRequired",
                "validation_effect": "UNCHANGED",
            }],
            "protected_baseline": protected,
            "software_bundle": {
                "path": "pferi-producer-final.zip",
                "schema_version": bundle_manifest["schema_version"],
                "members": len(bundle_manifest["members"]),
            },
            "files_sha256": release_files,
        }
        _write_json(staging / "release-manifest.json", manifest)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"producer release output appeared during generation: {output}")
        os.replace(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest
