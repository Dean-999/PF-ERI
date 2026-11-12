"""Persistent NAS checks, cumulative session accounting, and per-job locking."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path


from pferi.auxiliary_coordination import coordinated_job as job_execution_lock


EXECUTION_SCHEMA = "pferi.auxiliary_execution.1"
APPROVAL_SCHEMA = "pferi.auxiliary_budget_approval.1"
GRANT_SCHEMA = "pferi.auxiliary_session_grant.1"
GRANT_HASH_SCHEMA = "pferi.auxiliary_session_grant_hash.1"
RESULT_SCHEMA = "pferi.auxiliary_session_result.1"
_NFS_TYPES = {"nfs", "nfs4"}
_ATTEMPT_NAME = re.compile(r"attempt_(\d{4})\Z")


class BudgetExhausted(RuntimeError):
    """The approved cumulative compute ceiling cannot cover another grant."""


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path: Path, value: object, *, exclusive: bool = False) -> str:
    """Durably write JSON; exclusive records are immutable and never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(value)
    if exclusive:
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)
        return hashlib.sha256(payload).hexdigest()

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path, context: str) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{context} cannot be read: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _unescape_mount_field(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value)


def _mount_entries() -> list[dict[str, str]]:
    if platform.system() != "Linux":
        raise RuntimeError("persistent auxiliary runs require Linux mount information")
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise RuntimeError(f"cannot verify the active NAS mount: {error}") from error
    entries = []
    for line in lines:
        fields = line.split()
        try:
            separator = fields.index("-")
            mountpoint = _unescape_mount_field(fields[4])
            mount_options = fields[5]
            filesystem_type = fields[separator + 1]
            source = _unescape_mount_field(fields[separator + 2])
            super_options = fields[separator + 3]
        except (IndexError, ValueError) as error:
            raise ValueError("Linux mountinfo contains a malformed entry") from error
        entries.append({
            "mountpoint": mountpoint,
            "filesystem_type": filesystem_type,
            "source": source,
            "mount_options": mount_options,
            "super_options": super_options,
        })
    return entries


def _storage_probe(directory: Path) -> None:
    token = secrets.token_hex(12)
    pending = directory / f".pferi-write-probe-{token}.pending"
    published = directory / f".pferi-write-probe-{token}.json"
    payload = (EXECUTION_SCHEMA + "\n").encode("ascii")
    try:
        with pending.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, published)
        fsync_directory(directory)
        if published.read_bytes() != payload:
            raise OSError("persistent storage probe readback differed after atomic rename")
    finally:
        pending.unlink(missing_ok=True)
        published.unlink(missing_ok=True)
        fsync_directory(directory)


def persistent_mount_profile(path: Path) -> dict[str, object]:
    """Describe NAS storage separately from cross-client coordination qualification."""
    if platform.system() != "Linux":
        raise RuntimeError("persistent auxiliary runs require a Linux NAS mount; local storage is not accepted")
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"persistent root is not a directory: {root}")
    entries = _mount_entries()
    applicable = []
    for entry in entries:
        mountpoint = Path(entry["mountpoint"]).resolve()
        if root.is_relative_to(mountpoint):
            applicable.append((len(mountpoint.parts), entry, mountpoint))
    if not applicable:
        raise RuntimeError(f"no active mount contains the persistent root: {root}")
    _, mount, mountpoint = max(applicable, key=lambda item: item[0])
    if mount["filesystem_type"] not in _NFS_TYPES:
        raise RuntimeError(
            f"persistent root resolves to {mount['filesystem_type']!r}, not a verified NAS NFS/NFS4 mount"
        )
    options = set((mount["mount_options"] + "," + mount["super_options"]).split(","))
    return {
        "status": "NAS_MOUNT_VERIFIED_FOR_THIS_SESSION",
        "path": str(root),
        "mountpoint": str(mountpoint),
        "filesystem_type": mount["filesystem_type"],
        "mount_source_sha256": hashlib.sha256(mount["source"].encode("utf-8")).hexdigest(),
        "effective_options": sorted(options),
        "coordination_protocol": "PERSISTENT_NAMESPACE_OWNERSHIP_WITH_LOCAL_CHILD_GUARD",
        "cross_client_qualification": "NOT_VERIFIED_BY_MOUNT_OPTIONS",
    }


def verify_persistent_root(path: Path) -> dict[str, object]:
    """Check NAS write primitives; this alone does not qualify cross-client exclusion."""
    profile = persistent_mount_profile(path)
    _storage_probe(Path(profile["path"]))
    return {
        **profile,
        "atomic_write_fsync_rename_readback": "PASSED",
        "restart_durability": "NOT_VERIFIED",
    }



def _attempts(job_root: Path) -> list[tuple[int, Path, dict, str]]:
    attempts = []
    attempts_root = Path(job_root) / "attempts"
    if not attempts_root.exists():
        return attempts
    if not attempts_root.is_dir():
        raise ValueError("persistent auxiliary attempts path is not a directory")
    for child in attempts_root.iterdir():
        if not child.name.startswith("attempt_"):
            continue
        match = _ATTEMPT_NAME.fullmatch(child.name)
        if match is None or not child.is_dir():
            raise ValueError(f"persistent auxiliary job contains a malformed attempt path: {child.name}")
        grant_path = child / "grant.json"
        if not grant_path.is_file():
            raise ValueError(f"persistent auxiliary attempt has no immutable budget grant: {child.name}")
        grant = _read_json(grant_path, f"budget grant {child.name}")
        hash_record = _read_json(child / "grant_hash.json", f"grant hash {child.name}")
        grant_sha = _sha256_file(grant_path)
        if (hash_record.get("schema_version") != GRANT_HASH_SCHEMA
                or hash_record.get("sha256") != grant_sha):
            raise ValueError(f"immutable budget grant hash changed for {child.name}")
        if (grant.get("schema_version") != GRANT_SCHEMA
                or grant.get("attempt_id") != child.name
                or isinstance(grant.get("reserved_seconds"), bool)
                or not isinstance(grant.get("reserved_seconds"), int)
                or grant["reserved_seconds"] < 1):
            raise ValueError(f"persistent auxiliary attempt grant is invalid: {child.name}")
        attempts.append((int(match.group(1)), child, grant, grant_sha))
    return sorted(attempts)


def budget_usage(
    job_root: Path,
    cumulative_cap_seconds: int,
    *,
    run_override: dict | None = None,
) -> dict[str, object]:
    """Count confirmed elapsed charges and conservatively charge unknown sessions in full."""
    job_root = Path(job_root)
    run_path = job_root / "run.json"
    run = run_override if run_override is not None else (
        _read_json(run_path, "auxiliary job summary") if run_path.is_file() else {}
    )
    entries = run.get("attempts", [])
    if not isinstance(entries, list):
        raise ValueError("auxiliary job summary has an invalid attempt list")
    references = {}
    for item in entries:
        if (not isinstance(item, dict)
                or not isinstance(item.get("attempt_id"), str)
                or _ATTEMPT_NAME.fullmatch(item["attempt_id"]) is None
                or not isinstance(item.get("grant_sha256"), str)
                or len(item["grant_sha256"]) != 64
                or any(character not in "0123456789abcdef" for character in item["grant_sha256"])
                or item["attempt_id"] in references):
            raise ValueError("auxiliary job summary contains an invalid or duplicate session grant reference")
        observed_elapsed = item.get("observed_elapsed_seconds")
        if observed_elapsed is not None and (
            isinstance(observed_elapsed, bool)
            or not isinstance(observed_elapsed, (int, float))
            or not math.isfinite(observed_elapsed)
            or observed_elapsed < 0
        ):
            raise ValueError("auxiliary job summary contains an invalid observed session duration")
        references[item["attempt_id"]] = item
    attempts = _attempts(job_root)
    attempt_ids = {attempt_path.name for _, attempt_path, _, _ in attempts}
    if set(references) - attempt_ids:
        raise ValueError("auxiliary job summary refers to a missing immutable session grant")
    total = 0
    detail = []
    for _, attempt_path, grant, grant_sha in attempts:
        reserved = grant["reserved_seconds"]
        entry = references.get(attempt_path.name)
        if entry is not None and entry["grant_sha256"] != grant_sha:
            raise ValueError(f"recorded immutable grant hash changed for {attempt_path.name}")
        result_path = attempt_path / "result.json"
        expected_result_sha = entry.get("result_sha256") if entry is not None else None
        charge = reserved
        status = "UNKNOWN_SESSION_FULL_GRANT_CHARGED"
        if isinstance(expected_result_sha, str) and result_path.is_file():
            actual_result_sha = _sha256_file(result_path)
            if actual_result_sha == expected_result_sha:
                result = _read_json(result_path, f"session result {attempt_path.name}")
                actual = result.get("actual_elapsed_seconds")
                charged = result.get("charged_seconds")
                valid_actual = (
                    not isinstance(actual, bool) and isinstance(actual, (int, float))
                    and math.isfinite(actual) and actual >= 0
                )
                valid_charge = (
                    isinstance(charged, int) and not isinstance(charged, bool)
                    and charged == max(1, math.ceil(actual)) if valid_actual else False
                )
                if (result.get("schema_version") == RESULT_SCHEMA
                        and result.get("attempt_id") == attempt_path.name
                        and result.get("grant_sha256") == grant_sha
                        and valid_actual and valid_charge
                        and isinstance(result.get("terminal_status"), str)):
                    observed_elapsed = entry.get("observed_elapsed_seconds")
                    charge = max(charged, math.ceil(observed_elapsed)) if observed_elapsed is not None else charged
                    status = result["terminal_status"]
        total += charge
        detail.append({
            "attempt_id": attempt_path.name,
            "reserved_seconds": reserved,
            "charged_seconds": charge,
            "status": status,
            "budget_violation": bool(entry and entry.get("budget_violation")),
        })
    remaining = cumulative_cap_seconds - total
    return {
        "cumulative_cap_seconds": cumulative_cap_seconds,
        "charged_seconds": total,
        "remaining_seconds": remaining,
        "exhausted": remaining <= 0,
        "attempts": detail,
    }


def create_approval(job_root: Path, cumulative_cap_seconds: int, recorded_at_utc: str) -> str:
    approval = {
        "schema_version": APPROVAL_SCHEMA,
        "cumulative_max_seconds": cumulative_cap_seconds,
        "approval_statement": f"User approved a cumulative maximum of {cumulative_cap_seconds:,} seconds.",
        "recorded_at_utc": recorded_at_utc,
    }
    return write_json(Path(job_root) / "approval.json", approval, exclusive=True)


def verify_approval(job_root: Path, expected_cap_seconds: int) -> tuple[dict, str]:
    path = Path(job_root) / "approval.json"
    approval = _read_json(path, "auxiliary budget approval")
    if (approval.get("schema_version") != APPROVAL_SCHEMA
            or approval.get("cumulative_max_seconds") != expected_cap_seconds
            or approval.get("approval_statement")
            != f"User approved a cumulative maximum of {expected_cap_seconds:,} seconds."):
        raise ValueError("persistent auxiliary budget approval does not match the configured cumulative ceiling")
    return approval, _sha256_file(path)


def reserve_attempt(
    job_root: Path,
    requested_seconds: int,
    *,
    cumulative_cap_seconds: int,
    maximum_session_seconds: int,
    started_at_utc: str,
) -> tuple[Path, dict, str, dict]:
    if isinstance(requested_seconds, bool) or not isinstance(requested_seconds, int) or requested_seconds < 1:
        raise ValueError("session max-seconds must be a positive integer")
    if requested_seconds > maximum_session_seconds:
        raise ValueError(f"session max-seconds cannot exceed {maximum_session_seconds}")
    approval, _ = verify_approval(job_root, cumulative_cap_seconds)
    _ = approval
    run_path = Path(job_root) / "run.json"
    run = _read_json(run_path, "auxiliary job summary") if run_path.is_file() else {}
    if run.get("budget_violation"):
        raise BudgetExhausted("the auxiliary job recorded a session-budget violation and cannot accept another grant")
    usage = budget_usage(job_root, cumulative_cap_seconds)
    if usage["remaining_seconds"] <= 0:
        raise BudgetExhausted("the approved cumulative auxiliary training budget is exhausted")
    if requested_seconds > usage["remaining_seconds"]:
        raise BudgetExhausted(
            f"requested session grant {requested_seconds}s exceeds the {usage['remaining_seconds']}s budget remaining; choose a smaller explicit --max-seconds"
        )
    previous = _attempts(job_root)
    index = previous[-1][0] + 1 if previous else 1
    attempt_id = f"attempt_{index:04d}"
    attempts_root = Path(job_root) / "attempts"
    attempts_root.mkdir(exist_ok=True)
    fsync_directory(Path(job_root))
    attempt_path = attempts_root / attempt_id
    staging = Path(tempfile.mkdtemp(prefix=".pending-attempt-", dir=attempts_root))
    grant = {
        "schema_version": GRANT_SCHEMA,
        "attempt_id": attempt_id,
        "reserved_seconds": requested_seconds,
        "cumulative_cap_seconds": cumulative_cap_seconds,
        "started_at_utc": started_at_utc,
    }
    grant_sha = write_json(staging / "grant.json", grant, exclusive=True)
    write_json(staging / "grant_hash.json", {
        "schema_version": GRANT_HASH_SCHEMA,
        "sha256": grant_sha,
    }, exclusive=True)
    write_json(staging / "progress.json", {
        "schema_version": EXECUTION_SCHEMA,
        "attempt_id": attempt_id,
        "status": "RUNNING",
        "stage": "SESSION_RESERVED",
        "updated_at_utc": started_at_utc,
        "completed_epoch": 0,
    })
    fsync_directory(staging)
    if attempt_path.exists():
        raise FileExistsError(f"persistent auxiliary attempt already exists: {attempt_id}")
    os.rename(staging, attempt_path)
    fsync_directory(attempts_root)
    return attempt_path, grant, grant_sha, budget_usage(job_root, cumulative_cap_seconds)


def finalize_attempt(
    attempt_path: Path,
    *,
    grant_sha256: str,
    actual_elapsed_seconds: float,
    terminal_status: str,
    finished_at_utc: str,
    process_exit_code: int | None,
    failure: dict | None,
) -> tuple[dict, str]:
    actual = float(actual_elapsed_seconds)
    if not math.isfinite(actual) or actual < 0:
        raise ValueError("actual session elapsed time must be finite and nonnegative")
    grant = _read_json(Path(attempt_path) / "grant.json", "session grant")
    result = {
        "schema_version": RESULT_SCHEMA,
        "attempt_id": grant["attempt_id"],
        "grant_sha256": grant_sha256,
        "actual_elapsed_seconds": actual,
        "charged_seconds": max(1, math.ceil(actual)),
        "terminal_status": terminal_status,
        "finished_at_utc": finished_at_utc,
        "process_exit_code": process_exit_code,
        "failure": failure,
    }
    digest = write_json(Path(attempt_path) / "result.json", result, exclusive=True)
    return result, digest
