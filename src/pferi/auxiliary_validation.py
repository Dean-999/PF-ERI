"""Model-free, two-client qualification of persistent auxiliary coordination."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import shlex
import stat
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


PROBE_SCHEMA = "pferi.auxiliary_coordination_probe.1"
RECEIPT_SCHEMA = "pferi.auxiliary_coordination_qualification.1"
REQUIRED_ROUNDS = 5
_SAFE_PROBE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_PARTICIPANTS = ("a", "b")


class CoordinationProbeTimeout(TimeoutError):
    """A probe phase did not finish before its shared deadline."""


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _canonical_digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    if Path(path).is_symlink() or not Path(path).is_file():
        raise ValueError(f"expected a regular non-symlink evidence file: {path}")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_immutable(path: Path, value: object) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from pferi.auxiliary_execution import write_json

    digest = write_json(path, value, exclusive=True)
    _completion_path(path).mkdir()
    _execution().fsync_directory(path.parent)
    return digest


def _read_json(path: Path, context: str) -> dict:
    if Path(path).is_symlink() or not Path(path).is_file():
        raise ValueError(f"{context} is not a regular non-symlink file: {path}")
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{context} cannot be read: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _completion_path(path: Path) -> Path:
    path = Path(path)
    return path.with_name(f"{path.name}.complete")


def _read_record(path: Path, context: str) -> dict:
    marker = _completion_path(path)
    if marker.is_symlink() or not marker.is_dir():
        raise ValueError(f"{context} is missing its immutable completion marker: {path}")
    if any(marker.iterdir()):
        raise ValueError(f"{context} completion marker is not empty: {marker}")
    return _read_json(path, context)


def _source_hashes() -> dict[str, str | None]:
    source_dir = Path(__file__).resolve().parent
    result: dict[str, str | None] = {}
    for name in ("auxiliary_coordination.py", "auxiliary_validation.py", "auxiliary_execution.py"):
        path = source_dir / name
        if path.is_file():
            result[name] = _sha256_file(path)
        elif name == "auxiliary_execution.py":
            result[name] = None
        else:
            raise RuntimeError(f"required coordination source is unavailable: {path}")
    return result


def _source_digest(hashes: dict[str, str | None]) -> str:
    return _canonical_digest(hashes)


def _execution():
    from pferi import auxiliary_execution

    return auxiliary_execution


def _coordination():
    from pferi import auxiliary_coordination

    return auxiliary_coordination


def _identity_record(identity: object) -> dict[str, str]:
    required = {"client_id", "boot_id_sha256", "hostname_sha256", "pid_namespace_sha256"}
    if not isinstance(identity, dict) or set(identity) != required:
        raise ValueError("coordination client_identity() must provide the four hashed Linux identity fields")
    if any(not isinstance(identity[key], str) or _DIGEST.fullmatch(identity[key]) is None for key in required):
        raise ValueError("coordination client_identity() fields must be SHA-256 hex digests")
    return dict(identity)


def _stable_mount_profile(profile: dict) -> dict[str, object]:
    source_hash = profile.get("mount_source_sha256")
    filesystem_type = profile.get("filesystem_type")
    options = profile.get("effective_options")
    if not isinstance(source_hash, str) or _DIGEST.fullmatch(source_hash) is None:
        raise ValueError("mount profile must include a SHA-256 NAS source identity")
    if filesystem_type not in {"nfs", "nfs4"}:
        raise ValueError("mount profile must describe an NFS/NFS4 filesystem")
    if not isinstance(options, list) or any(not isinstance(item, str) for item in options):
        raise ValueError("mount profile must include effective_options as a string list")

    # Ignore per-client addresses and cache/buffer tuning; retain options that change lock or I/O semantics.
    semantic_options = sorted({
        option for option in options
        if option in {"rw", "ro", "lock", "nolock", "hard", "soft", "softerr"}
        or option.startswith(("local_lock=", "vers=", "nfsvers=", "proto="))
    })
    if not semantic_options:
        raise ValueError("mount profile has no recognized effective NFS options")
    return {
        "mount_source_sha256": source_hash,
        "filesystem_type": filesystem_type,
        "effective_options": semantic_options,
    }


def _probe_root(persistent_root: Path, probe_id: str) -> Path:
    if not isinstance(probe_id, str) or _SAFE_PROBE_ID.fullmatch(probe_id) is None:
        raise ValueError("probe_id must be a safe 1-64 character slug or UUID")
    return Path(persistent_root) / ".pferi-auxiliary" / "qualification" / "probes" / probe_id


def _ensure_directory_tree(root: Path, target: Path) -> None:
    root = Path(root)
    target = Path(target)
    if not target.is_relative_to(root):
        raise ValueError(f"qualification path escapes the persistent root: {target}")
    current = root
    for part in target.relative_to(root).parts:
        current = current / part
        try:
            current.mkdir()
        except FileExistsError:
            pass
        try:
            info = current.lstat()
        except OSError as error:
            raise ValueError(f"cannot inspect qualification directory {current}: {error}") from error
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"qualification path is not a directory: {current}")


def _assert_no_symlink_path(root: Path, target: Path) -> None:
    root = Path(root)
    target = Path(target)
    if not target.is_relative_to(root):
        raise ValueError(f"qualification path escapes the persistent root: {target}")
    current = root
    for part in target.relative_to(root).parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"qualification artifact path contains a symbolic link: {current}")


def _deadline(max_seconds: int | float) -> float:
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)):
        raise ValueError("max_seconds must be a finite positive number")
    if not math.isfinite(max_seconds) or max_seconds <= 0 or max_seconds > 120:
        raise ValueError("max_seconds must be positive and no greater than 120")
    return time.monotonic() + float(max_seconds)


@contextmanager
def _sigalrm(deadline: float) -> Iterator[None]:
    """Add a process alarm where available; hard NFS syscalls can still exceed the deadline."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        yield
        return
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer[0] > 0:
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)

    def expire(_signum, _frame):
        raise CoordinationProbeTimeout("coordination probe exceeded its wall-clock deadline")

    signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _wait_for(path: Path, *, deadline: float, description: str) -> dict:
    while True:
        marker = _completion_path(path)
        if os.path.lexists(marker):
            return _read_record(path, description)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CoordinationProbeTimeout(f"timed out waiting for {description}: {path}")
        time.sleep(min(0.05, remaining))


def _event_path(round_root: Path, participant: str, event: str) -> Path:
    return round_root / f"{participant}.{event}.json"


def _write_event(
    round_root: Path,
    probe_id: str,
    round_number: int,
    participant: str,
    client_id: str,
    event: str,
    **fields,
) -> tuple[Path, str]:
    path = _event_path(round_root, participant, event)
    record = {
        "schema_version": PROBE_SCHEMA,
        "probe_id": probe_id,
        "round": round_number,
        "participant": participant,
        "client_id": client_id,
        "event": event,
        **fields,
    }
    return path, _write_immutable(path, record)


def _contention_error(coordination, error: Exception) -> bool:
    conflict_type = getattr(coordination, "OwnershipBusyError", None)
    return isinstance(conflict_type, type) and isinstance(error, conflict_type)


def _owner_token_hash(owner) -> str:
    token = getattr(owner, "token", None)
    if not isinstance(token, str) or not token:
        raise RuntimeError("coordination ownership has no verifiable token")
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _round_probe(
    round_root: Path,
    probe_id: str,
    round_number: int,
    participant: str,
    client_id: str,
    deadline: float,
) -> dict:
    coordination = _coordination()
    other = "b" if participant == "a" else "a"
    job_root = round_root / "job"
    _ensure_directory_tree(round_root.parents[3], round_root)
    _ensure_directory_tree(round_root.parents[3], job_root)
    _, ready_sha = _write_event(round_root, probe_id, round_number, participant, client_id, "ready")
    _wait_for(_event_path(round_root, other, "ready"), deadline=deadline, description=f"round {round_number} participant {other} barrier")

    owner = None
    race_role = ""
    race_conflict: Exception | None = None
    try:
        with coordination.coordinated_job(job_root, operation=f"qualification-race-{round_number}") as ownership:
            owner = ownership
            race_role = "winner"
            ownership.verify()
            token_hash = _owner_token_hash(ownership)
            _write_event(round_root, probe_id, round_number, participant, client_id, "race_acquired", token_sha256=token_hash, ownership_verified=True)
            if os.path.lexists(_event_path(round_root, other, "race_acquired")):
                raise RuntimeError(f"both clients acquired the round {round_number} race claim")
            _wait_for(_event_path(round_root, other, "race_denied"), deadline=deadline, description=f"round {round_number} losing-client denial")
            ownership.verify()
            _write_event(round_root, probe_id, round_number, participant, client_id, "race_held", token_sha256=token_hash, ownership_verified=True)
    except Exception as error:
        if not _contention_error(coordination, error):
            raise
        race_role = "loser"
        race_conflict = error
        active_owner = _wait_for(
            _event_path(round_root, other, "race_acquired"), deadline=deadline,
            description=f"round {round_number} active race owner evidence",
        )
        _write_event(
            round_root, probe_id, round_number, participant, client_id, "race_denied",
            error_type=type(error).__name__, blocked_token_sha256=active_owner.get("token_sha256"),
        )

    if race_role == "winner":
        _write_event(round_root, probe_id, round_number, participant, client_id, "race_released", token_sha256=_owner_token_hash(owner), normal_release=True)
    else:
        release = _wait_for(
            _event_path(round_root, other, "race_released"), deadline=deadline,
            description=f"round {round_number} normal race-claim release",
        )
        if release.get("event") != "race_released" or release.get("participant") != other:
            raise ValueError(f"round {round_number} race release evidence is invalid")

    if race_role == "loser":
        handover_owner = None
        with coordination.coordinated_job(job_root, operation=f"qualification-handover-{round_number}") as ownership:
            handover_owner = ownership
            ownership.verify()
            token_hash = _owner_token_hash(ownership)
            _write_event(round_root, probe_id, round_number, participant, client_id, "handover_acquired", token_sha256=token_hash, ownership_verified=True)
            if os.path.lexists(_event_path(round_root, other, "handover_denied")):
                raise RuntimeError(f"round {round_number} handover denial predates handover ownership")
            _wait_for(_event_path(round_root, other, "handover_denied"), deadline=deadline, description=f"round {round_number} winner denial during handover")
            ownership.verify()
            _write_event(round_root, probe_id, round_number, participant, client_id, "handover_verified", token_sha256=token_hash, ownership_verified=True)
        _write_event(round_root, probe_id, round_number, participant, client_id, "handover_released", token_sha256=_owner_token_hash(handover_owner), normal_release=True)
    else:
        handover_owner_record = _wait_for(
            _event_path(round_root, other, "handover_acquired"), deadline=deadline,
            description=f"round {round_number} loser handover acquisition",
        )
        try:
            with coordination.coordinated_job(job_root, operation=f"qualification-observe-handover-{round_number}"):
                raise RuntimeError(f"round {round_number} winner reacquired while the loser held handover")
        except Exception as error:
            if not _contention_error(coordination, error):
                raise
            _write_event(
                round_root, probe_id, round_number, participant, client_id, "handover_denied",
                error_type=type(error).__name__, blocked_token_sha256=handover_owner_record.get("token_sha256"),
            )
        _wait_for(
            _event_path(round_root, other, "handover_released"), deadline=deadline,
            description=f"round {round_number} normal handover release",
        )

    summary = {
        "schema_version": PROBE_SCHEMA,
        "probe_id": probe_id,
        "round": round_number,
        "participant": participant,
        "client_id": client_id,
        "race_role": race_role,
        "race_conflict_observed": race_conflict is not None,
        "ready_sha256": ready_sha,
        "events": {},
    }
    event_names = ("ready", "race_acquired", "race_denied", "race_held", "race_released", "handover_acquired", "handover_denied", "handover_verified", "handover_released")
    for event_name in event_names:
        event_path = _event_path(round_root, participant, event_name)
        if event_path.is_file():
            summary["events"][event_name] = _sha256_file(event_path)
    path = round_root / f"{participant}.round.json"
    summary["record_sha256"] = _write_immutable(path, summary)
    return summary


def run_coordination_probe(
    persistent_root: Path,
    probe_id: str,
    participant: str,
    *,
    max_seconds: int | float = 120,
    rounds: int = REQUIRED_ROUNDS,
) -> dict[str, object]:
    """Run one side of a bounded two-client race and ownership-handover probe."""
    if participant not in _PARTICIPANTS:
        raise ValueError("participant must be 'a' or 'b'")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    deadline = _deadline(max_seconds)
    try:
        with _sigalrm(deadline):
            root = Path(persistent_root).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise ValueError(f"persistent root is not a directory: {root}")
            probe_root = _probe_root(root, probe_id)
    except CoordinationProbeTimeout as error:
        raise CoordinationProbeTimeout(
            f"probe {probe_id!r} timed out while resolving the persistent root; no probe records were written: {error}"
        ) from error
    try:
        with _sigalrm(deadline):
            source_hashes = _source_hashes()
            source_digest = _source_digest(source_hashes)
            storage_profile = _execution().verify_persistent_root(root)
            mount_profile = _stable_mount_profile(storage_profile)
            coord = _coordination()
            identity = _identity_record(coord.client_identity())
            client_id = identity["client_id"]

            _ensure_directory_tree(root, probe_root)
            registration = {
                "schema_version": PROBE_SCHEMA,
                "probe_id": probe_id,
                "participant": participant,
                "client_identity": identity,
                "client_id": client_id,
                "source_hashes": source_hashes,
                "source_digest": source_digest,
                "mount_profile": mount_profile,
                "rounds": rounds,
            }
            registration_path = probe_root / f"{participant}.registration.json"
            registration_sha = _write_immutable(registration_path, registration)
            _ensure_directory_tree(root, probe_root / "rounds")
            _wait_for(probe_root / f"{('b' if participant == 'a' else 'a')}.registration.json", deadline=deadline, description="other-client immutable registration")
            registrations = {
                name: _read_record(probe_root / f"{name}.registration.json", f"participant {name} registration")
                for name in _PARTICIPANTS
            }
            if any(item.get("schema_version") != PROBE_SCHEMA
                   or item.get("probe_id") != probe_id
                   or item.get("participant") != name
                   or item.get("rounds") != rounds for name, item in registrations.items()):
                raise ValueError("participants registered different probe IDs, roles, or round counts")
            if any(item.get("source_digest") != source_digest or item.get("source_hashes") != source_hashes for item in registrations.values()):
                raise ValueError("participants are running different coordination/validation/execution sources")
            if any(item.get("mount_profile") != mount_profile for item in registrations.values()):
                raise ValueError("participants do not observe the same effective NAS mount profile")
            client_ids = [registrations[name].get("client_id") for name in _PARTICIPANTS]
            identities = [_identity_record(registrations[name].get("client_identity")) for name in _PARTICIPANTS]
            if (any(identities[index]["client_id"] != client_ids[index] for index in range(len(_PARTICIPANTS)))
                    or identities[0]["client_id"] == identities[1]["client_id"]
                    or identities[0]["boot_id_sha256"] == identities[1]["boot_id_sha256"]):
                raise ValueError("two distinct Linux client identities and kernel boot IDs are required")
            summaries = []
            for round_number in range(1, rounds + 1):
                round_root = probe_root / "rounds" / f"round_{round_number:02d}"
                summaries.append(_round_probe(round_root, probe_id, round_number, participant, client_id, deadline))
            final = {
                "schema_version": PROBE_SCHEMA,
                "probe_id": probe_id,
                "participant": participant,
                "client_identity": identity,
                "client_id": client_id,
                "registration_sha256": registration_sha,
                "source_hashes": source_hashes,
                "source_digest": source_digest,
                "mount_profile": mount_profile,
                "rounds": summaries,
                "completed_rounds": rounds,
                "status": "PASSED" if rounds == REQUIRED_ROUNDS else "COMPLETED_NONQUALIFYING_ROUNDS",
            }
            final_path = probe_root / f"{participant}.final.json"
            final_sha = _write_immutable(final_path, final)
            if rounds != REQUIRED_ROUNDS:
                return {
                    "status": "NOT_QUALIFIED",
                    "probe_id": probe_id,
                    "participant": participant,
                    "completed_rounds": rounds,
                    "required_rounds": REQUIRED_ROUNDS,
                    "record_path": str(final_path),
                    "record_sha256": final_sha,
                }
            _wait_for(probe_root / f"{('b' if participant == 'a' else 'a')}.final.json", deadline=deadline, description="other-client final probe record")
            receipt_path = root / ".pferi-auxiliary" / "qualification" / source_digest / "receipt.json"
            _ensure_directory_tree(root, receipt_path.parent)
            receipt = _make_receipt(root, source_hashes, source_digest, mount_profile, probe_id, probe_root)
            receipt_author = min(_PARTICIPANTS, key=lambda name: registrations[name]["client_id"])
            if participant == receipt_author:
                try:
                    receipt_sha = _write_immutable(receipt_path, receipt)
                except FileExistsError:
                    if _read_record(receipt_path, "existing qualification receipt") != receipt:
                        raise ValueError(f"an unrelated immutable qualification receipt already exists: {receipt_path}")
                    receipt_sha = _sha256_file(receipt_path)
            else:
                _wait_for(receipt_path, deadline=deadline, description="designated participant's immutable qualification receipt")
                if _read_record(receipt_path, "qualification receipt") != receipt:
                    raise ValueError(f"an unrelated immutable qualification receipt already exists: {receipt_path}")
                receipt_sha = _sha256_file(receipt_path)
            return {
                "status": "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL",
                "probe_id": probe_id,
                "source_digest": source_digest,
                "receipt_path": str(receipt_path),
                "receipt_sha256": receipt_sha,
                "participants": receipt["participants"],
                "mount_profile": mount_profile,
                "rounds": REQUIRED_ROUNDS,
            }
    except CoordinationProbeTimeout as error:
        raise CoordinationProbeTimeout(
            f"probe {probe_id!r} participant {participant!r} timed out; immutable partial evidence and any active claims were retained at {probe_root}. "
            f"Do not reuse this probe ID; start both clients concurrently with the same fresh --probe-id: {error}"
        ) from error


def _make_receipt(
    root: Path,
    source_hashes: dict[str, str | None],
    source_digest: str,
    mount_profile: dict[str, object],
    probe_id: str,
    probe_root: Path,
) -> dict:
    _assert_no_symlink_path(root, probe_root)
    participants = {}
    final_records = {}
    for name in _PARTICIPANTS:
        registration_path = probe_root / f"{name}.registration.json"
        final_path = probe_root / f"{name}.final.json"
        registration = _read_record(registration_path, f"participant {name} registration")
        final = _read_record(final_path, f"participant {name} final record")
        if (registration.get("schema_version") != PROBE_SCHEMA
                or registration.get("probe_id") != probe_id
                or registration.get("participant") != name
                or registration.get("source_hashes") != source_hashes
                or registration.get("source_digest") != source_digest
                or registration.get("mount_profile") != mount_profile
                or registration.get("rounds") != REQUIRED_ROUNDS
                or _sha256_file(registration_path) != final.get("registration_sha256")
                or final.get("schema_version") != PROBE_SCHEMA
                or final.get("participant") != name
                or final.get("probe_id") != probe_id
                or final.get("source_hashes") != source_hashes
                or final.get("source_digest") != source_digest
                or final.get("mount_profile") != mount_profile
                or final.get("completed_rounds") != REQUIRED_ROUNDS
                or final.get("status") != "PASSED"):
            raise ValueError(f"participant {name} final probe record is stale or inconsistent")
        identity = _identity_record(registration.get("client_identity"))
        client_id = registration.get("client_id")
        if (identity.get("client_id") != client_id
                or final.get("client_identity") != identity or final.get("client_id") != client_id):
            raise ValueError(f"participant {name} identity changed during the probe")
        final_records[name] = final
        participants[name] = {
            "client_id": client_id,
            "registration_sha256": _sha256_file(registration_path),
            "record_sha256": _sha256_file(final_path),
        }
    if (participants["a"]["client_id"] == participants["b"]["client_id"]
            or final_records["a"]["client_identity"]["boot_id_sha256"] == final_records["b"]["client_identity"]["boot_id_sha256"]):
        raise ValueError("probe final records do not identify two distinct Linux clients and kernel boot IDs")
    _validate_round_artifacts(probe_root, final_records)
    return {
        "schema_version": RECEIPT_SCHEMA,
        "status": "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL",
        "source_hashes": source_hashes,
        "source_digest": source_digest,
        "mount_profile": mount_profile,
        "probe_id": probe_id,
        "probe_path": str(probe_root.relative_to(root)),
        "participants": participants,
        "rounds": REQUIRED_ROUNDS,
    }


def _validate_round_artifacts(probe_root: Path, final_records: dict[str, dict]) -> None:
    expected_roles: dict[int, dict[str, str]] = {}
    allowed_events = {
        "ready", "race_acquired", "race_denied", "race_held", "race_released",
        "handover_acquired", "handover_denied", "handover_verified", "handover_released",
    }
    for name in _PARTICIPANTS:
        final = final_records[name]
        rounds = final.get("rounds")
        if not isinstance(rounds, list) or len(rounds) != REQUIRED_ROUNDS:
            raise ValueError(f"participant {name} must have exactly {REQUIRED_ROUNDS} completed rounds")
        for index, summary in enumerate(rounds, 1):
            if not isinstance(summary, dict) or (summary.get("schema_version") != PROBE_SCHEMA
                    or summary.get("probe_id") != final.get("probe_id")
                    or summary.get("participant") != name
                    or summary.get("round") != index
                    or summary.get("client_id") != final.get("client_id")):
                raise ValueError(f"participant {name} has an invalid round {index} summary")
            round_root = probe_root / "rounds" / f"round_{index:02d}"
            _assert_no_symlink_path(probe_root, round_root)
            summary_path = round_root / f"{name}.round.json"
            if summary.get("record_sha256") != _sha256_file(summary_path):
                raise ValueError(f"participant {name} round {index} summary hash changed")
            events = summary.get("events")
            if not isinstance(events, dict):
                raise ValueError(f"participant {name} round {index} has no event hashes")
            if any(event_name not in allowed_events or not isinstance(expected_hash, str)
                    or _DIGEST.fullmatch(expected_hash) is None for event_name, expected_hash in events.items()):
                raise ValueError(f"participant {name} round {index} contains an invalid event reference")
            if summary.get("ready_sha256") != events.get("ready"):
                raise ValueError(f"participant {name} round {index} barrier hash is inconsistent")
            for event_name, expected_hash in events.items():
                event_path = _event_path(round_root, name, event_name)
                if not event_path.is_file() or _sha256_file(event_path) != expected_hash:
                    raise ValueError(f"participant {name} round {index} {event_name} evidence changed")
                event = _read_record(event_path, f"participant {name} round {index} {event_name}")
                if (event.get("schema_version") != PROBE_SCHEMA
                        or event.get("probe_id") != final.get("probe_id")
                        or event.get("participant") != name
                        or event.get("client_id") != final.get("client_id")
                        or event.get("round") != index
                        or event.get("event") != event_name):
                    raise ValueError(f"participant {name} round {index} {event_name} record is invalid")
            if "ready" not in events:
                raise ValueError(f"participant {name} round {index} is missing its barrier record")
            roles = expected_roles.setdefault(index, {})
            roles[name] = summary.get("race_role")
    for index, roles in expected_roles.items():
        if set(roles.values()) != {"winner", "loser"}:
            raise ValueError(f"round {index} does not show exactly one race winner and one loser")
        round_root = probe_root / "rounds" / f"round_{index:02d}"
        winner = next(name for name, role in roles.items() if role == "winner")
        loser = next(name for name, role in roles.items() if role == "loser")
        winner_events = final_records[winner]["rounds"][index - 1]["events"]
        loser_events = final_records[loser]["rounds"][index - 1]["events"]
        winner_expected = {"ready", "race_acquired", "race_held", "race_released", "handover_denied"}
        loser_expected = {"ready", "race_denied", "handover_acquired", "handover_verified", "handover_released"}
        if set(winner_events) != winner_expected or set(loser_events) != loser_expected:
            raise ValueError(f"round {index} event set does not match the race/handover protocol")
        required = (
            (winner_events, "race_acquired"), (winner_events, "race_held"),
            (winner_events, "race_released"), (loser_events, "race_denied"),
            (loser_events, "handover_acquired"), (loser_events, "handover_verified"),
            (loser_events, "handover_released"), (winner_events, "handover_denied"),
        )
        if any(event not in collection for collection, event in required):
            raise ValueError(f"round {index} lacks a required race or handover event")
        event_records = {
            (name, event): _read_record(_event_path(round_root, name, event), f"round {index} {name} {event}")
            for name, event in ((winner, "race_acquired"), (winner, "race_held"), (winner, "race_released"),
                                (winner, "handover_denied"), (loser, "race_denied"),
                                (loser, "handover_acquired"), (loser, "handover_verified"),
                                (loser, "handover_released"))
        }
        winner_tokens = {
            event_records[(winner, event)].get("token_sha256")
            for event in ("race_acquired", "race_held", "race_released")
        }
        loser_tokens = {
            event_records[(loser, event)].get("token_sha256")
            for event in ("handover_acquired", "handover_verified", "handover_released")
        }
        if (len(winner_tokens) != 1 or not all(isinstance(item, str) and _DIGEST.fullmatch(item) for item in winner_tokens)
                or len(loser_tokens) != 1 or not all(isinstance(item, str) and _DIGEST.fullmatch(item) for item in loser_tokens)):
            raise ValueError(f"round {index} ownership token verification evidence is inconsistent")
        if (event_records[(loser, "race_denied")].get("error_type") != "OwnershipBusyError"
                or event_records[(winner, "handover_denied")].get("error_type") != "OwnershipBusyError"):
            raise ValueError(f"round {index} does not record normal busy-claim denials")
        winner_token = next(iter(winner_tokens))
        loser_token = next(iter(loser_tokens))
        if (event_records[(winner, "race_acquired")].get("ownership_verified") is not True
                or event_records[(winner, "race_held")].get("ownership_verified") is not True
                or event_records[(loser, "handover_acquired")].get("ownership_verified") is not True
                or event_records[(loser, "handover_verified")].get("ownership_verified") is not True
                or event_records[(winner, "race_released")].get("normal_release") is not True
                or event_records[(loser, "handover_released")].get("normal_release") is not True
                or event_records[(loser, "race_denied")].get("blocked_token_sha256") != winner_token
                or event_records[(winner, "handover_denied")].get("blocked_token_sha256") != loser_token):
            raise ValueError(f"round {index} does not bind verified ownership and normal handover events")
        if (final_records[winner]["rounds"][index - 1].get("race_conflict_observed") is not False
                or final_records[loser]["rounds"][index - 1].get("race_conflict_observed") is not True):
            raise ValueError(f"round {index} race outcome summaries are inconsistent")
        history = round_root / "job" / "coordination" / "history"
        _assert_no_symlink_path(probe_root, history)
        if not history.is_dir() or len(list(history.iterdir())) != 2:
            raise ValueError(f"round {index} must retain exactly two coordination owner histories")
        expected_history = {
            f"qualification-race-{index}": (winner, next(iter(winner_tokens))),
            f"qualification-handover-{index}": (loser, next(iter(loser_tokens))),
        }
        observed_history = set()
        for claim_path in history.iterdir():
            if not claim_path.is_dir() or claim_path.is_symlink():
                raise ValueError(f"round {index} owner history contains a non-directory claim")
            claim = _read_json(claim_path / "owner.json", f"round {index} owner history")
            operation = claim.get("operation")
            expected = expected_history.get(operation)
            if expected is None:
                raise ValueError(f"round {index} owner history contains an unexpected operation")
            claim_identity = _identity_record(claim.get("client_identity"))
            claim_token = claim.get("token")
            if (expected is None or claim.get("schema_version") != "pferi.auxiliary_ownership.1"
                    or claim_token != claim_path.name
                    or claim.get("job_root") != str((round_root / "job").resolve())
                    or claim_identity != final_records[expected[0]].get("client_identity")
                    or not isinstance(claim_token, str)
                    or hashlib.sha256(claim_token.encode("utf-8")).hexdigest() != expected[1]):
                raise ValueError(f"round {index} retained owner history does not match the handover events")
            observed_history.add(operation)
        if observed_history != set(expected_history):
            raise ValueError(f"round {index} owner history is missing a race or handover claim")
        active = round_root / "job" / "coordination" / "active"
        _assert_no_symlink_path(probe_root, active)
        if os.path.lexists(active):
            raise ValueError(f"round {index} still has an active coordination claim")


def inspect_coordination_qualification(persistent_root: Path, profile: dict) -> dict[str, object]:
    """Report whether an immutable two-client receipt matches current code and mount evidence."""
    try:
        root = Path(persistent_root).expanduser().resolve(strict=True)
        if not root.is_dir():
            return {"status": "BLOCKED", "reason": f"persistent root is not a directory: {root}"}
        source_hashes = _source_hashes()
        source_digest = _source_digest(source_hashes)
        current_profile = _stable_mount_profile(_execution().persistent_mount_profile(root))
        supplied_profile = _stable_mount_profile(profile)
        if current_profile != supplied_profile:
            return {"status": "BLOCKED", "reason": "supplied mount profile does not match the current effective NAS mount"}
        receipt_path = root / ".pferi-auxiliary" / "qualification" / source_digest / "receipt.json"
        _assert_no_symlink_path(root, receipt_path)
        receipt_marker = _completion_path(receipt_path)
        if os.path.lexists(receipt_path) and not os.path.lexists(receipt_marker):
            return {"status": "BLOCKED", "reason": "qualification receipt has an incomplete immutable publication", "receipt_path": str(receipt_path)}
        if not os.path.lexists(receipt_path):
            if os.path.lexists(receipt_marker):
                return {"status": "BLOCKED", "reason": "qualification receipt completion marker has no receipt", "receipt_path": str(receipt_path)}
            return {"status": "NOT_QUALIFIED", "reason": "no source-bound two-client qualification receipt exists", "source_digest": source_digest}
        receipt = _read_record(receipt_path, "qualification receipt")
        probe_id = receipt.get("probe_id")
        if (receipt.get("schema_version") != RECEIPT_SCHEMA
                or receipt.get("status") != "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL"
                or not isinstance(probe_id, str)
                or _SAFE_PROBE_ID.fullmatch(probe_id) is None):
            return {"status": "BLOCKED", "reason": "qualification receipt does not match its immutable probe evidence", "receipt_path": str(receipt_path)}
        probe_root = _probe_root(root, probe_id)
        expected = _make_receipt(root, source_hashes, source_digest, current_profile, probe_id, probe_root)
        if receipt != expected:
            return {"status": "BLOCKED", "reason": "qualification receipt does not match its immutable probe evidence", "receipt_path": str(receipt_path)}
        return {
            "status": "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL",
            "source_digest": source_digest,
            "receipt_path": str(receipt_path),
            "receipt_sha256": _sha256_file(receipt_path),
            "participants": receipt["participants"],
            "mount_profile": current_profile,
            "rounds": REQUIRED_ROUNDS,
        }
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        return {"status": "BLOCKED", "reason": str(error)}


def require_coordination_qualification(persistent_root: Path, profile: dict) -> dict[str, object]:
    result = inspect_coordination_qualification(persistent_root, profile)
    if result.get("status") != "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL":
        probe_id = "shared-probe-id"
        root = Path(persistent_root).expanduser()
        root_arg = shlex.quote(str(root))
        command_a = f"python scripts/train_auxiliary.py coordination-probe --persistent-root {root_arg} --probe-id {probe_id} --participant a --max-seconds 120"
        command_b = f"python scripts/train_auxiliary.py coordination-probe --persistent-root {root_arg} --probe-id {probe_id} --participant b --max-seconds 120"
        raise RuntimeError(
            "persistent auxiliary coordination is not qualified: "
            f"{result.get('reason', result.get('status'))}. Start these concurrently on two independent NAS clients with the same source and mount, replacing `shared-probe-id` with one shared unused safe ID: "
            f"{command_a}; {command_b}. "
            "Container or PID-namespace differences on one Linux kernel do not establish client independence."
        )
    return result
