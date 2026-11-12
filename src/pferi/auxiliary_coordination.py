"""Persistent per-job ownership claims for auxiliary work."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import secrets
import socket
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


OWNERSHIP_SCHEMA = "pferi.auxiliary_ownership.1"
RECOVERY_SCHEMA = "pferi.auxiliary_ownership_recovery.1"
LOGICAL_JOB_SCHEMA = "pferi.auxiliary_logical_job.1"
ARCHIVE_RESERVATION_SCHEMA = "pferi.auxiliary_ownership_archive_reservation.1"
LOGICAL_JOB_BUDGET_SECONDS = 7200
OWNERSHIP_TOKEN_ENV = "PFERI_AUXILIARY_OWNER_TOKEN"
_TOKEN_LENGTH = 64


class OwnershipBusyError(RuntimeError):
    """An existing local lock or persistent ownership claim prevents admission."""


class OwnershipRecoveryRequired(RuntimeError):
    """Ownership is uncertain; the persistent claim was retained for operator recovery."""

    def __init__(self, message: str, *, token: str | None = None):
        super().__init__(message)
        self.token = token


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _machine_id() -> str:
    for candidate in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
        try:
            value = candidate.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise RuntimeError(f"cannot read Linux machine identity: {error}") from error
        if value:
            return value
    raise RuntimeError("cannot read Linux machine identity from /etc/machine-id")


def client_identity() -> dict[str, str]:
    """Return a non-secret Linux host, boot, and PID-namespace identity."""
    if platform.system() != "Linux":
        raise RuntimeError("persistent auxiliary ownership requires Linux client identity")
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        pid_namespace = os.readlink("/proc/self/ns/pid")
    except OSError as error:
        raise RuntimeError(f"cannot read Linux boot or PID-namespace identity: {error}") from error
    if not boot_id or not pid_namespace:
        raise RuntimeError("Linux boot or PID-namespace identity is empty")
    identity = {
        "boot_id_sha256": _sha256(boot_id),
        "hostname_sha256": _sha256(socket.gethostname()),
        "pid_namespace_sha256": _sha256(pid_namespace),
    }
    identity["client_id"] = hashlib.sha256(
        _machine_id().encode("ascii")
        + b"\0"
        + json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return identity


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive_json(path: Path, value: object) -> None:
    """Create an immutable JSON record and persist both it and its directory entry."""
    payload = _json_bytes(value)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _read_json(path: Path, context: str) -> dict:
    try:
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        with os.fdopen(descriptor, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OwnershipRecoveryRequired(f"{context} cannot be read: {error}") from error
    if not isinstance(value, dict):
        raise OwnershipRecoveryRequired(f"{context} must be a JSON object")
    return value


def _job_path(path: Path, *, must_exist: bool) -> Path:
    try:
        resolved = Path(path).expanduser().resolve(strict=must_exist)
    except OSError as error:
        raise ValueError(f"cannot resolve auxiliary job path: {error}") from error
    if must_exist and not resolved.is_dir():
        raise ValueError(f"auxiliary job path is not a directory: {resolved}")
    return resolved


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _valid_token(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _TOKEN_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _owner_record(active: Path) -> dict:
    try:
        info = active.lstat()
    except OSError as error:
        raise OwnershipRecoveryRequired(f"persistent ownership claim cannot be inspected: {error}") from error
    if not stat.S_ISDIR(info.st_mode):
        raise OwnershipRecoveryRequired("persistent ownership claim is not a regular directory")
    record = _read_json(active / "owner.json", "persistent ownership record")
    identity = record.get("client_identity")
    if (
        record.get("schema_version") != OWNERSHIP_SCHEMA
        or not _valid_token(record.get("token"))
        or not isinstance(identity, dict)
        or not all(_valid_sha256(identity.get(key)) for key in (
            "client_id", "boot_id_sha256", "hostname_sha256", "pid_namespace_sha256",
        ))
        or record.get("boot_id_sha256") != identity.get("boot_id_sha256")
        or record.get("hostname_sha256") != identity.get("hostname_sha256")
        or record.get("pid_namespace_sha256") != identity.get("pid_namespace_sha256")
        or isinstance(record.get("pid"), bool)
        or not isinstance(record.get("pid"), int)
        or record["pid"] < 1
        or not isinstance(record.get("job_root"), str)
        or not isinstance(record.get("operation"), str)
        or not record["operation"].strip()
        or not isinstance(record.get("created_at_utc"), str)
        or not record["created_at_utc"]
    ):
        raise OwnershipRecoveryRequired("persistent ownership record is malformed")
    return record


def verify_ownership(job_root: Path, token: str) -> dict:
    """Verify the current active claim before a worker writes protected job data."""
    if not _valid_token(token):
        raise OwnershipRecoveryRequired("worker ownership token is missing or malformed")
    root = _job_path(Path(job_root), must_exist=True)
    record = _owner_record(root / "coordination" / "active")
    if record["token"] != token or record["job_root"] != str(root):
        raise OwnershipRecoveryRequired("worker token does not match this job's active ownership claim", token=token)
    return record


def ownership_status(job_root: Path) -> dict[str, object]:
    """Read the claim state without inferring liveness or changing persistent files."""
    try:
        root = _job_path(Path(job_root), must_exist=True)
    except (OSError, ValueError) as error:
        return {"status": "UNREADABLE", "job_root": str(job_root), "error": str(error)}
    active = root / "coordination" / "active"
    try:
        active.lstat()
    except FileNotFoundError:
        return {"status": "EMPTY", "job_root": str(root)}
    except OSError as error:
        return {"status": "UNREADABLE", "job_root": str(root), "error": str(error)}
    try:
        record = _owner_record(active)
    except OwnershipRecoveryRequired as error:
        return {"status": "UNREADABLE", "job_root": str(root), "error": str(error)}
    return {"status": "ACTIVE", "job_root": str(root), "owner_record": record}


def _open_local_lock(job_root: Path) -> int:
    if platform.system() != "Linux":
        raise RuntimeError("persistent auxiliary job locking requires Linux flock")
    path = job_root / "execution.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as error:
        raise RuntimeError(f"cannot open persistent auxiliary job lock: {error}") from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RuntimeError("persistent auxiliary job lock is not a regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise OwnershipBusyError("another local auxiliary process still holds execution.lock") from error
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _fsync_claim_tree(active: Path) -> None:
    for current, directories, files in os.walk(active, topdown=False, followlinks=False):
        directory = Path(current)
        for name in files:
            path = directory / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise OwnershipRecoveryRequired(f"ownership claim contains a non-regular file: {path}")
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        for name in directories:
            if (directory / name).is_symlink():
                raise OwnershipRecoveryRequired(f"ownership claim contains a symbolic link: {directory / name}")
        _fsync_directory(directory)


def _ensure_directory(path: Path) -> None:
    if not _lexists(path):
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            _fsync_directory(path.parent)
    try:
        info = path.lstat()
    except OSError as error:
        raise OwnershipRecoveryRequired(f"cannot inspect ownership directory {path}: {error}") from error
    if not stat.S_ISDIR(info.st_mode):
        raise OwnershipRecoveryRequired(f"ownership path is not a directory: {path}")


def _archive_claim(job_root: Path, token: str) -> Path:
    coordination = job_root / "coordination"
    active = coordination / "active"
    owner = _owner_record(active)
    if owner["token"] != token:
        raise OwnershipRecoveryRequired("active ownership claim changed before archival", token=token)
    history = coordination / "history"
    target = history / token
    reservation_path = history / f".{token}.reservation.json"
    reservation = {
        "schema_version": ARCHIVE_RESERVATION_SCHEMA,
        "token": token,
        "owner_record": owner,
    }
    try:
        _ensure_directory(history)
        if _lexists(target):
            if not _lexists(reservation_path) or _read_json(reservation_path, "history reservation") != reservation:
                raise OwnershipRecoveryRequired(f"ownership history target already exists: {target}", token=token)
            target_info = target.lstat()
            if not stat.S_ISDIR(target_info.st_mode) or any(target.iterdir()):
                raise OwnershipRecoveryRequired(f"ownership history target is not an empty owned reservation: {target}", token=token)
        else:
            if _lexists(reservation_path):
                if _read_json(reservation_path, "history reservation") != reservation:
                    raise OwnershipRecoveryRequired(f"ownership history reservation differs: {reservation_path}", token=token)
            else:
                try:
                    _write_exclusive_json(reservation_path, reservation)
                except FileExistsError:
                    if _read_json(reservation_path, "history reservation") != reservation:
                        raise OwnershipRecoveryRequired(f"ownership history reservation differs: {reservation_path}", token=token)
            try:
                target.mkdir(mode=0o700)
                _fsync_directory(history)
            except FileExistsError:
                try:
                    target_info = target.lstat()
                except FileNotFoundError as error:
                    raise OwnershipRecoveryRequired(f"ownership history target disappeared: {target}", token=token) from error
                if not stat.S_ISDIR(target_info.st_mode) or any(target.iterdir()):
                    raise OwnershipRecoveryRequired(f"ownership history target already exists: {target}", token=token)
        _fsync_claim_tree(active)
        _fsync_directory(coordination)
        _fsync_directory(history)
    except OwnershipRecoveryRequired:
        raise
    except OSError as error:
        raise OwnershipRecoveryRequired(f"cannot prepare ownership archive: {error}", token=token) from error
    try:
        os.rename(active, target)
    except OSError as error:
        if not _lexists(active) and _lexists(target):
            try:
                archived = _owner_record(target)
                if archived["token"] != token:
                    raise OwnershipRecoveryRequired("archive target contains a different owner", token=token)
                _fsync_directory(history)
                _fsync_directory(coordination)
            except (OSError, OwnershipRecoveryRequired) as postcondition_error:
                raise OwnershipRecoveryRequired(
                    f"archive rename returned an error and its postcondition is not durable: {postcondition_error}",
                    token=token,
                ) from error
            raise OwnershipRecoveryRequired(
                f"archive rename returned an error after moving the claim; durable archive retained at {target}",
                token=token,
            ) from error
        raise OwnershipRecoveryRequired(f"cannot archive persistent ownership claim: {error}", token=token) from error
    # These directory syncs persist only the claim move, after all worker-owned files were synced before release.
    try:
        _fsync_directory(history)
        _fsync_directory(coordination)
    except OSError as error:
        raise OwnershipRecoveryRequired(
            f"ownership claim moved to {target}, but archive directory durability is uncertain: {error}",
            token=token,
        ) from error
    # The active path is the server-side admission point; no protected files are written after this rename.
    return target


@dataclass
class Ownership:
    job_root: Path
    lock_fd: int
    token: str
    record: dict
    _worker_pid: int | None = None
    _worker_exit: dict | None = None

    def verify(self) -> dict:
        current = verify_ownership(self.job_root, self.token)
        if current != self.record:
            raise OwnershipRecoveryRequired("active ownership record changed while held", token=self.token)
        return current

    def mark_worker_started(self, pid: int) -> None:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
            raise ValueError("worker PID must be a positive integer")
        if self._worker_pid is not None or self._worker_exit is not None:
            raise OwnershipRecoveryRequired("ownership already records a worker lifecycle", token=self.token)
        self.verify()
        try:
            _write_exclusive_json(self.job_root / "coordination" / "active" / "worker_started.json", {
                "schema_version": OWNERSHIP_SCHEMA,
                "token": self.token,
                "pid": pid,
                "started_at_utc": _utc_now(),
            })
        except OSError as error:
            raise OwnershipRecoveryRequired(f"cannot durably record worker start: {error}", token=self.token) from error
        self._worker_pid = pid

    def mark_worker_exited(self, exitcode: int | None, clean: bool = True) -> None:
        if self._worker_pid is None or self._worker_exit is not None:
            raise OwnershipRecoveryRequired("worker exit has no unique recorded worker start", token=self.token)
        if isinstance(exitcode, bool) or (exitcode is not None and not isinstance(exitcode, int)):
            raise ValueError("worker exit code must be an integer or None")
        if not isinstance(clean, bool):
            raise ValueError("worker clean-exit status must be boolean")
        if clean and exitcode != 0:
            raise ValueError("a clean worker exit requires exit code zero")
        self.verify()
        event = {
            "schema_version": OWNERSHIP_SCHEMA,
            "token": self.token,
            "pid": self._worker_pid,
            "exitcode": exitcode,
            "clean": clean,
            "exited_at_utc": _utc_now(),
        }
        try:
            _write_exclusive_json(self.job_root / "coordination" / "active" / "worker_exited.json", event)
        except OSError as error:
            raise OwnershipRecoveryRequired(f"cannot durably record worker exit: {error}", token=self.token) from error
        self._worker_exit = event

    def _release(self) -> None:
        if self._worker_pid is not None and (
            self._worker_exit is None
            or self._worker_exit.get("clean") is not True
            or self._worker_exit.get("exitcode") != 0
        ):
            raise OwnershipRecoveryRequired("worker did not have a known clean exit; ownership claim retained", token=self.token)
        self.verify()
        if self.lock_fd < 0:
            raise OwnershipRecoveryRequired("local execution lock is unavailable; ownership claim retained", token=self.token)
        try:
            os.close(self.lock_fd)
        except OSError as error:
            raise OwnershipRecoveryRequired(f"cannot close parent execution lock: {error}", token=self.token) from error
        self.lock_fd = -1
        probe = -1
        try:
            probe = _open_local_lock(self.job_root)
            self.verify()
            _archive_claim(self.job_root, self.token)
        except OwnershipBusyError as error:
            raise OwnershipRecoveryRequired(
                "an inherited worker still holds execution.lock; ownership claim retained", token=self.token
            ) from error
        finally:
            if probe >= 0:
                os.close(probe)


@contextmanager
def coordinated_job(job_root: Path, operation: str = "auxiliary") -> Iterator[Ownership]:
    """Own a job through a persistent server-side mkdir claim and local inherited flock."""
    root = _job_path(Path(job_root), must_exist=True)
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("ownership operation must be a non-empty string")
    lock_fd = _open_local_lock(root)
    token = secrets.token_hex(32)
    active = root / "coordination" / "active"
    coordination = active.parent
    try:
        try:
            _ensure_directory(coordination)
            active.mkdir(mode=0o700)
            _fsync_directory(coordination)
        except FileExistsError as error:
            try:
                _owner_record(active)
            except OwnershipRecoveryRequired as claim_error:
                raise OwnershipRecoveryRequired(
                    f"existing ownership claim is partial or unreadable: {claim_error}", token=token
                ) from claim_error
            raise OwnershipBusyError("persistent auxiliary job already has an active owner") from error
        except OSError as error:
            raise OwnershipRecoveryRequired(
                f"persistent ownership claim creation is ambiguous: {error}", token=token
            ) from error
        try:
            identity = client_identity()
        except Exception as error:
            raise OwnershipRecoveryRequired(
                f"cannot establish client identity after ownership claim creation: {error}", token=token
            ) from error
        record = {
            "schema_version": OWNERSHIP_SCHEMA,
            "token": token,
            "client_identity": identity,
            "boot_id_sha256": identity["boot_id_sha256"],
            "hostname_sha256": identity["hostname_sha256"],
            "pid_namespace_sha256": identity["pid_namespace_sha256"],
            "pid": os.getpid(),
            "created_at_utc": _utc_now(),
            "job_root": str(root),
            "operation": operation.strip(),
        }
        try:
            _write_exclusive_json(active / "owner.json", record)
        except OSError as error:
            raise OwnershipRecoveryRequired(
                f"ownership record persistence is uncertain: {error}", token=token
            ) from error
        owner = Ownership(root, lock_fd, token, record)
        lock_fd = -1
        try:
            yield owner
        except BaseException:
            raise
        else:
            owner._release()
    finally:
        if lock_fd >= 0:
            os.close(lock_fd)
        elif "owner" in locals() and owner.lock_fd >= 0:
            os.close(owner.lock_fd)
            owner.lock_fd = -1


def _required_text(record: dict, name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"recovery evidence requires non-blank {name}")
    return value.strip()


def recover_ownership(job_root: Path, evidence_path: Path, expected_token: str) -> dict[str, object]:
    """Archive a matching known claim after explicit operator fencing attestations."""
    root = _job_path(Path(job_root), must_exist=True)
    if not _valid_token(expected_token):
        raise ValueError("expected ownership token is malformed")
    active = root / "coordination" / "active"
    owner = _owner_record(active)
    if owner["token"] != expected_token or owner["job_root"] != str(root):
        raise OwnershipRecoveryRequired("expected token or job path does not match the known active claim")
    evidence_file = Path(evidence_path).expanduser().resolve(strict=True)
    if evidence_file == active or evidence_file.is_relative_to(active):
        raise ValueError("operator recovery evidence must be stored outside the active claim")
    evidence = _read_json(evidence_file, "operator recovery evidence")
    if evidence.get("expected_owner_token") != expected_token:
        raise ValueError("operator recovery evidence token does not match expected_token")
    if evidence.get("job_root") != str(root):
        raise ValueError("operator recovery evidence job_root does not match the active job")
    if evidence.get("client_identity") != owner["client_identity"]:
        raise ValueError("operator recovery evidence client_identity does not match the active owner")
    if evidence.get("all_prior_writers_fenced") is not True:
        raise ValueError("operator recovery evidence must attest all_prior_writers_fenced=true")
    if evidence.get("pending_io_quiescent") is not True:
        raise ValueError("operator recovery evidence must attest pending_io_quiescent=true")
    operator = _required_text(evidence, "operator")
    fencing_ref = _required_text(evidence, "platform_fencing_reference")
    io_ref = _required_text(evidence, "io_quiescence_reference")
    lock_fd = _open_local_lock(root)
    try:
        confirmed_owner = _owner_record(active)
        if confirmed_owner != owner:
            raise OwnershipRecoveryRequired("active ownership claim changed during recovery", token=expected_token)
        attestation = {
            "schema_version": RECOVERY_SCHEMA,
            "attestation_status": "OPERATOR_ATTESTATION_NOT_PLATFORM_VERIFIED",
            "expected_owner_token": expected_token,
            "job_root": str(root),
            "client_identity": owner["client_identity"],
            "all_prior_writers_fenced": True,
            "pending_io_quiescent": True,
            "operator": operator,
            "platform_fencing_reference": fencing_ref,
            "io_quiescence_reference": io_ref,
        }
        evidence_record = active / "recovery_evidence.json"
        def check_existing_attestation() -> None:
            recorded = _read_json(evidence_record, "recorded operator recovery evidence")
            timestamp = recorded.get("recorded_at_utc")
            if not isinstance(timestamp, str) or not timestamp or recorded != {**attestation, "recorded_at_utc": timestamp}:
                raise OwnershipRecoveryRequired("existing recovery evidence differs; it will not be replaced", token=expected_token)

        if _lexists(evidence_record):
            check_existing_attestation()
        else:
            try:
                _write_exclusive_json(evidence_record, {**attestation, "recorded_at_utc": _utc_now()})
            except FileExistsError:
                check_existing_attestation()
            except OSError as error:
                raise OwnershipRecoveryRequired(f"cannot durably record operator recovery evidence: {error}", token=expected_token) from error
        archive = _archive_claim(root, expected_token)
        return {
            "status": "RECOVERED_BY_OPERATOR_ATTESTATION_NOT_PLATFORM_VERIFIED",
            "archive_path": str(archive),
            "token": expected_token,
        }
    finally:
        os.close(lock_fd)


def bind_logical_job(persistent_root: Path, job_root: Path, create: bool) -> dict[str, object]:
    """Create or verify the singleton 7200-second authorization for one logical job path."""
    if not isinstance(create, bool):
        raise ValueError("logical job create flag must be boolean")
    root = Path(persistent_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"persistent root is not a directory: {root}")
    job = _job_path(Path(job_root), must_exist=not create)
    if job == root or not job.is_relative_to(root):
        raise ValueError("logical job path must be inside the persistent root")
    namespace = root / ".pferi-auxiliary-authorization"
    binding_path = namespace / "binding.json"
    if create:
        binding = {
            "schema_version": LOGICAL_JOB_SCHEMA,
            "job_id": secrets.token_hex(32),
            "job_root": str(job),
            "cumulative_max_seconds": LOGICAL_JOB_BUDGET_SECONDS,
            "created_at_utc": _utc_now(),
        }
        try:
            namespace.mkdir(mode=0o700)
            _fsync_directory(root)
        except FileExistsError as error:
            try:
                existing = _read_json(binding_path, "logical job authorization")
                existing_job = _job_path(Path(existing.get("job_root", "")), must_exist=False)
                _validate_logical_job_binding(existing, existing_job)
                if not existing_job.is_relative_to(root):
                    raise OwnershipRecoveryRequired("saved logical job path is outside the persistent root")
            except (OSError, OwnershipRecoveryRequired, TypeError, ValueError) as claim_error:
                raise OwnershipRecoveryRequired(
                    f"existing logical job namespace is partial or unreadable: {claim_error}"
                ) from error
            raise OwnershipBusyError("persistent root already has a logical job authorization") from error
        except OSError as error:
            raise OwnershipRecoveryRequired(f"logical job namespace creation is ambiguous: {error}") from error
        try:
            _write_exclusive_json(binding_path, binding)
        except OSError as error:
            raise OwnershipRecoveryRequired(f"logical job binding persistence is uncertain: {error}") from error
        return binding
    try:
        info = namespace.lstat()
    except OSError as error:
        raise OwnershipRecoveryRequired(f"logical job namespace cannot be inspected: {error}") from error
    if not stat.S_ISDIR(info.st_mode):
        raise OwnershipRecoveryRequired("logical job namespace is not a directory")
    binding = _read_json(binding_path, "logical job authorization")
    _validate_logical_job_binding(binding, job)
    return binding


def _validate_logical_job_binding(binding: dict, job: Path) -> None:
    if (
        binding.get("schema_version") != LOGICAL_JOB_SCHEMA
        or not _valid_token(binding.get("job_id"))
        or binding.get("job_root") != str(job)
        or binding.get("cumulative_max_seconds") != LOGICAL_JOB_BUDGET_SECONDS
        or not isinstance(binding.get("created_at_utc"), str)
        or not binding["created_at_utc"]
    ):
        raise OwnershipRecoveryRequired("logical job authorization does not match this path and fixed budget")
