"""Capture and replay the frozen correspondence implementation."""

import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

from .data.core import sha256_file
from .data.correspondence_training import FILES, PRESERVATION_FILES, code_bindings


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_SCHEMA = "pferi.correspondence_implementation_archive.1"
PRESERVATION_ARCHIVE = ROOT / "outputs/m2/correspondence_learning/preservation/implementation.zip"
PRESERVATION_ARCHIVE_SHA256 = "9d35247817d42736595db037d37ebdcff9c775f706991c9e9f1e13be2a0f7e98"
PRESERVATION_PLAN_SHA256 = "0d02b5c8b07791e5e7d5ff74e25aebf070e831c12b21fade26b14acdda24d557"
_MANIFEST = "manifest.json"
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_PLAN_BINDINGS = {
    "pferi.correspondence_learning_plan.1": ("original", FILES),
    "pferi.correspondence_preservation_plan.1": ("preservation", PRESERVATION_FILES),
}


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key in archive manifest: {key}")
        result[key] = value
    return result


def _read_plan(path: Path) -> dict:
    plan = json.loads(path.read_bytes())
    if not isinstance(plan, dict) or not isinstance(plan.get("implementation_sha256"), dict):
        raise ValueError("correspondence plan has no implementation hash mapping")
    return plan


def _safe_member(name: str) -> None:
    path = PurePosixPath(name)
    if (not name or "\\" in name or name.startswith("/") or ":" in name.split("/", 1)[0]
            or PureWindowsPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))
            or path.as_posix() != name):
        raise ValueError(f"unsafe implementation archive member: {name!r}")


def _plan_binding(plan: dict) -> tuple[str, tuple[str, ...]]:
    try:
        return _PLAN_BINDINGS[plan["schema_version"]]
    except (KeyError, TypeError):
        raise ValueError("unsupported correspondence plan schema for implementation archive") from None


def _check_implementation(plan: dict) -> tuple[str, ...]:
    condition, files = _plan_binding(plan)
    bindings = plan["implementation_sha256"]
    if set(bindings) != set(files) or bindings != code_bindings(condition):
        raise ValueError("correspondence plan implementation differs from the current implementation")
    return files


def capture_implementation(plan_path: Path, archive_path: Path) -> dict:
    """Capture current source bytes only when they still match the frozen plan."""
    plan_path, archive_path = Path(plan_path), Path(archive_path)
    if archive_path.exists() or archive_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {archive_path}")
    plan = _read_plan(plan_path)
    files = _check_implementation(plan)

    paths = sorted((ROOT / "src/pferi").rglob("*.py"))
    paths.append(ROOT / "scripts/train_correspondence.py")
    payloads = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"implementation source is not a regular file: {path}")
        name = path.relative_to(ROOT).as_posix()
        payload = path.read_bytes()
        if sha256_file(path) != hashlib.sha256(payload).hexdigest():
            raise ValueError(f"implementation source changed during capture: {name}")
        payloads[name] = payload

    required = {name: hashlib.sha256(payloads[name]).hexdigest() for name in files}
    if required != plan["implementation_sha256"]:
        raise ValueError("captured implementation bytes differ from the correspondence plan")
    if "scripts/train_correspondence.py" not in payloads:
        raise FileNotFoundError(ROOT / "scripts/train_correspondence.py")

    manifest = {
        "schema_version": ARCHIVE_SCHEMA,
        "plan_sha256": sha256_file(plan_path),
        "files_sha256": {name: hashlib.sha256(payloads[name]).hexdigest() for name in sorted(payloads)},
        "implementation_sha256": required,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{archive_path.name}.", suffix=".tmp", dir=archive_path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w+b") as handle:
            with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
                entries = {_MANIFEST: manifest_bytes, **payloads}
                for name in sorted(entries):
                    info = zipfile.ZipInfo(name, _ZIP_TIME)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    info.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(info, entries[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, archive_path)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def verify_implementation_archive(
    plan_path: Path, archive_path: Path, *, expected_sha256: str,
) -> dict:
    """Verify archive paths, source hashes, and the frozen plan binding."""
    plan_path, archive_path = Path(plan_path), Path(archive_path)
    if sha256_file(archive_path) != expected_sha256:
        raise ValueError("implementation archive whole-file SHA-256 differs from its trusted binding")
    plan = _read_plan(plan_path)
    _, files = _plan_binding(plan)
    if set(plan["implementation_sha256"]) != set(files):
        raise ValueError("correspondence plan implementation binding is incomplete")

    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("duplicate implementation archive entries")
        for info in infos:
            _safe_member(info.filename)
            mode = (info.external_attr >> 16) & 0o170000
            if info.is_dir() or mode not in (0, stat.S_IFREG):
                raise ValueError(f"implementation archive member is not a regular file: {info.filename}")
        if names.count(_MANIFEST) != 1:
            raise ValueError("implementation archive must contain one manifest")
        manifest = json.loads(archive.read(_MANIFEST), object_pairs_hook=_json_object)
        if not isinstance(manifest, dict) or manifest.get("schema_version") != ARCHIVE_SCHEMA:
            raise ValueError("unsupported correspondence implementation archive schema")
        file_hashes = manifest.get("files_sha256")
        implementation = manifest.get("implementation_sha256")
        if (not isinstance(file_hashes, dict) or not isinstance(implementation, dict)
                or set(implementation) != set(files)
                or implementation != plan["implementation_sha256"]
                or any(not isinstance(name, str) or not isinstance(digest, str) for name, digest in file_hashes.items())
                or set(names) != set(file_hashes) | {_MANIFEST}
                or not set(files).issubset(file_hashes)):
            raise ValueError("implementation archive contents or plan binding differ")
        if manifest.get("plan_sha256") != sha256_file(plan_path):
            raise ValueError("implementation archive is bound to a different plan")
        if any(file_hashes[name] != implementation[name] for name in files):
            raise ValueError("archived implementation binding differs from the plan")
        for name, expected in file_hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"implementation archive file hash differs: {name}")
    return manifest


def replay_report(
    plan_path: Path, run_folder: Path, archive_path: Path, timeout: float = 120,
    *, expected_sha256: str,
) -> subprocess.CompletedProcess[str]:
    """Replay the existing report with archived code; return its checked subprocess result."""
    plan_path = Path(plan_path).resolve(strict=True)
    run_folder = Path(run_folder).resolve(strict=True)
    archive_path = Path(archive_path).resolve(strict=True)
    plan = _read_plan(plan_path)
    manifest = verify_implementation_archive(plan_path, archive_path, expected_sha256=expected_sha256)
    saved_report = run_folder / "report.json"
    if not saved_report.is_file():
        raise FileNotFoundError(f"saved correspondence report is missing: {saved_report}")
    saved_report_sha = sha256_file(saved_report)

    with tempfile.TemporaryDirectory(prefix="pferi-correspondence-archive-") as temporary_name:
        extracted = Path(temporary_name)
        with zipfile.ZipFile(archive_path) as archive:
            for name in manifest["files_sha256"]:
                destination = extracted / PurePosixPath(name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(name))
        for name in ("local_data", "outputs"):
            source = ROOT / name
            if not source.exists():
                raise FileNotFoundError(f"required original input directory is missing: {source}")
            (extracted / name).symlink_to(source.resolve(), target_is_directory=True)

        script = extracted / "scripts/train_correspondence.py"
        if plan["schema_version"] == "pferi.correspondence_preservation_plan.1":
            bootstrap = '''\
import runpy
import sys
from pathlib import Path

tree, script, plan, output, project = map(Path, sys.argv[1:])
sys.path.insert(0, str(tree / "src"))
from pferi.data import correspondence_training as preparation
source = project / "outputs/m2/correspondence_learning"
preparation.PLAN = source / "plan.json"
preparation.PRESERVATION_PLAN = source / "preservation/plan.json"
preparation.IMPLEMENTATION_ARCHIVE = source / "implementation.zip"
preparation.ORIGINAL_RUN_FOLDER = source / "run"
preparation.ORIGINAL_REPORT_PATH = source / "run/report.json"
sys.argv = [str(script), "report", "--plan", str(plan), "--output", str(output)]
runpy.run_path(str(script), run_name="__main__")
'''
            command = [sys.executable, "-c", bootstrap, str(extracted), str(script),
                       str(plan_path), str(run_folder), str(ROOT)]
        else:
            command = [sys.executable, str(script), "report", "--plan", str(plan_path),
                       "--output", str(run_folder)]
        try:
            completed = subprocess.run(
                command, check=True, timeout=timeout, capture_output=True, text=True, cwd=extracted,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"frozen correspondence report replay failed (exit {error.returncode}); "
                f"stdout: {error.stdout!r}; stderr: {error.stderr!r}"
            ) from error

    if sha256_file(saved_report) != saved_report_sha:
        raise ValueError("frozen correspondence report changed during replay")
    return completed
