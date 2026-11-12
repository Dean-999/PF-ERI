import json
import hashlib
import threading
import uuid
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from pferi import auxiliary_execution as execution
from pferi import auxiliary_validation as validation


PROFILE = {
    "status": "NAS_MOUNT_VERIFIED_FOR_THIS_SESSION",
    "path": "/nas/pferi",
    "mountpoint": "/nas",
    "filesystem_type": "nfs4",
    "mount_source_sha256": "a" * 64,
    "effective_options": ["hard", "proto=tcp", "rw", "vers=4.1"],
}


class FakeCoordination:
    class OwnershipBusyError(RuntimeError):
        pass

    class OwnershipRecoveryRequired(RuntimeError):
        pass

    def __init__(self, identities=None):
        self.identities = identities or {}
        self.locks = {}
        self.guard = threading.Lock()

    def client_identity(self):
        name = threading.current_thread().name
        identity = self.identities.get(name, name)
        client_label, boot_label = identity if isinstance(identity, tuple) else (identity, identity)
        return {
            "client_id": hashlib.sha256(f"{client_label}:client".encode()).hexdigest(),
            "boot_id_sha256": hashlib.sha256(f"{boot_label}:boot".encode()).hexdigest(),
            "hostname_sha256": hashlib.sha256(f"{client_label}:host".encode()).hexdigest(),
            "pid_namespace_sha256": hashlib.sha256(f"{client_label}:pidns".encode()).hexdigest(),
        }

    @contextmanager
    def coordinated_job(self, job_root, operation=""):
        job_root = Path(job_root)
        with self.guard:
            lock = self.locks.setdefault(str(job_root), threading.Lock())
        if not lock.acquire(blocking=False):
            raise self.OwnershipBusyError(f"busy: {operation}")
        coordination_root = job_root / "coordination"
        active = coordination_root / "active"
        coordination_root.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        try:
            active.mkdir()
        except FileExistsError as error:
            lock.release()
            raise self.OwnershipRecoveryRequired("stale active claim") from error
        owner_record = {
            "schema_version": "pferi.auxiliary_ownership.1",
            "token": token,
            "client_identity": self.client_identity(),
            "job_root": str(job_root.resolve()),
            "operation": operation,
            "created_at_utc": "test-time",
        }
        (active / "owner.json").write_text(json.dumps(owner_record), encoding="utf-8")

        class Ownership:
            def __init__(self):
                self.token = token
                self.lock_fd = -1

            def verify(self):
                record = json.loads((active / "owner.json").read_text(encoding="utf-8"))
                if record.get("token") != self.token:
                    raise self_module.OwnershipRecoveryRequired("token mismatch")

            def mark_worker_started(self, pid):
                raise AssertionError("model-free qualification must not start workers")

            def mark_worker_exited(self, exitcode, clean=True):
                raise AssertionError("model-free qualification must not start workers")

        self_module = self
        owner = Ownership()
        try:
            yield owner
        except BaseException:
            lock.release()
            raise
        else:
            history = coordination_root / "history" / token
            history.parent.mkdir(parents=True, exist_ok=True)
            active.rename(history)
            lock.release()


@pytest.fixture
def fake_environment(tmp_path, monkeypatch):
    persistent_root = tmp_path / "nas"
    persistent_root.mkdir()
    coordination = FakeCoordination({"client-a": "client-A", "client-b": "client-B"})
    monkeypatch.setattr(validation, "_coordination", lambda: coordination)
    monkeypatch.setattr(execution, "verify_persistent_root", lambda root: dict(PROFILE, path=str(root)))
    monkeypatch.setattr(execution, "persistent_mount_profile", lambda root: dict(PROFILE, path=str(root)))
    return persistent_root, coordination


def _run_pair(root, *, probe_id="probe-test", rounds=5):
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="client") as pool:
        # Use explicit names so the fake client identity differs by participant.
        first = pool.submit(_run_named, "client-a", root, probe_id, "a", rounds)
        second = pool.submit(_run_named, "client-b", root, probe_id, "b", rounds)
        return first.result(timeout=10), second.result(timeout=10)


def _run_named(thread_name, root, probe_id, participant, rounds=5):
    threading.current_thread().name = thread_name
    return validation.run_coordination_probe(root, probe_id, participant, max_seconds=8, rounds=rounds)


def test_two_fake_clients_qualify_after_five_race_and_handover_rounds(fake_environment):
    root, _ = fake_environment
    result_a, result_b = _run_pair(root)

    assert result_a["status"] == "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL"
    assert result_b["status"] == "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL"
    assert result_a["receipt_sha256"] == result_b["receipt_sha256"]
    assert result_a["participants"]["a"]["client_id"] == hashlib.sha256(b"client-A:client").hexdigest()
    assert result_a["participants"]["b"]["client_id"] == hashlib.sha256(b"client-B:client").hexdigest()
    assert validation.inspect_coordination_qualification(root, PROFILE)["status"] == "QUALIFIED_TWO_CLIENT_NAMESPACE_PROTOCOL"


def test_one_client_timeout_retains_registration_and_reports_probe_id(fake_environment):
    root, _ = fake_environment
    threading.current_thread().name = "client-a"
    with pytest.raises(validation.CoordinationProbeTimeout, match="probe 'probe-timeout'.*retained"):
        validation.run_coordination_probe(root, "probe-timeout", "a", max_seconds=0.08)

    registration = root / ".pferi-auxiliary/qualification/probes/probe-timeout/a.registration.json"
    assert registration.is_file()
    assert json.loads(registration.read_text(encoding="utf-8"))["probe_id"] == "probe-timeout"
    assert not (root / ".pferi-auxiliary/qualification/" / validation._source_digest(validation._source_hashes()) / "receipt.json").exists()


def test_timeout_while_holding_claim_retains_active_owner_evidence(fake_environment):
    root, _ = fake_environment
    round_root = root / ".pferi-auxiliary/qualification/probes/probe-held-timeout/rounds/round_01"
    validation._ensure_directory_tree(root, round_root)
    validation._write_event(round_root, "probe-held-timeout", 1, "b", "b" * 64, "ready")

    with pytest.raises(validation.CoordinationProbeTimeout):
        validation._round_probe(
            round_root, "probe-held-timeout", 1, "a", "a" * 64,
            validation.time.monotonic() + 0.08,
        )

    active = round_root / "job/coordination/active"
    assert (active / "owner.json").is_file()


def test_reusing_partial_probe_id_fails_without_overwriting_registration(fake_environment):
    root, _ = fake_environment
    registration = root / ".pferi-auxiliary/qualification/probes/probe-stale/a.registration.json"
    registration.parent.mkdir(parents=True)
    registration.write_text("preserve me", encoding="utf-8")
    threading.current_thread().name = "client-a"

    with pytest.raises(FileExistsError):
        validation.run_coordination_probe(root, "probe-stale", "a", max_seconds=1)
    assert registration.read_text(encoding="utf-8") == "preserve me"


def test_same_client_identity_never_qualifies(fake_environment, monkeypatch):
    root, coordination = fake_environment
    coordination.identities = {"client-a": "same-client", "client-b": "same-client"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_run_named, "client-a", root, "probe-same", "a")
        second = pool.submit(_run_named, "client-b", root, "probe-same", "b")
        for future in (first, second):
            with pytest.raises(ValueError, match="two distinct Linux client identities"):
                future.result(timeout=5)
    assert not list((root / ".pferi-auxiliary/qualification").glob("*/receipt.json"))


def test_distinct_namespace_ids_on_one_kernel_do_not_qualify(fake_environment):
    root, coordination = fake_environment
    coordination.identities = {
        "client-a": ("client-A", "shared-boot"),
        "client-b": ("client-B", "shared-boot"),
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_run_named, "client-a", root, "probe-same-boot", "a")
        second = pool.submit(_run_named, "client-b", root, "probe-same-boot", "b")
        for future in (first, second):
            with pytest.raises(ValueError, match="kernel boot IDs"):
                future.result(timeout=5)
    assert not list((root / ".pferi-auxiliary/qualification").glob("*/receipt.json"))


def test_mismatched_source_implementations_never_qualify(fake_environment, monkeypatch):
    root, _ = fake_environment
    monkeypatch.setattr(validation, "_source_hashes", lambda: {
        "auxiliary_coordination.py": "1" * 64,
        "auxiliary_validation.py": "2" * 64 if threading.current_thread().name == "client-a" else "4" * 64,
        "auxiliary_execution.py": "3" * 64,
    })
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_run_named, "client-a", root, "probe-source", "a")
        second = pool.submit(_run_named, "client-b", root, "probe-source", "b")
        for future in (first, second):
            with pytest.raises(ValueError, match="different coordination/validation/execution sources"):
                future.result(timeout=5)


def test_mismatched_effective_mount_profiles_never_qualify(fake_environment, monkeypatch):
    root, _ = fake_environment

    def profile_for(root):
        options = PROFILE["effective_options"]
        if threading.current_thread().name == "client-b":
            options = [*options, "nolock"]
        return dict(PROFILE, path=str(root), effective_options=options)

    monkeypatch.setattr(execution, "verify_persistent_root", profile_for)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_run_named, "client-a", root, "probe-mount", "a")
        second = pool.submit(_run_named, "client-b", root, "probe-mount", "b")
        for future in (first, second):
            with pytest.raises(ValueError, match="same effective NAS mount profile"):
                future.result(timeout=5)


def test_absent_or_stale_source_receipt_is_not_qualified(fake_environment, monkeypatch):
    root, _ = fake_environment
    assert validation.inspect_coordination_qualification(root, PROFILE)["status"] == "NOT_QUALIFIED"
    with pytest.raises(RuntimeError, match="coordination-probe.*shared-probe-id.*participant a.*participant b"):
        validation.require_coordination_qualification(root, PROFILE)
    monkeypatch.setattr(validation, "_source_hashes", lambda: {
        "auxiliary_coordination.py": "1" * 64,
        "auxiliary_validation.py": "2" * 64,
        "auxiliary_execution.py": "3" * 64,
    })
    assert validation.inspect_coordination_qualification(root, PROFILE)["status"] == "NOT_QUALIFIED"


def test_changed_mount_source_blocks_a_valid_receipt(fake_environment):
    root, _ = fake_environment
    _run_pair(root)
    changed = dict(PROFILE, mount_source_sha256="b" * 64, path=str(root))

    result = validation.inspect_coordination_qualification(root, changed)
    assert result["status"] == "BLOCKED"
    assert "does not match" in result["reason"]


def test_altered_receipt_is_blocked(fake_environment):
    root, _ = fake_environment
    _run_pair(root)
    receipt_path = next((root / ".pferi-auxiliary/qualification").glob("*/receipt.json"))
    receipt_path.write_text("{}", encoding="utf-8")

    result = validation.inspect_coordination_qualification(root, PROFILE)
    assert result["status"] == "BLOCKED"
    assert "does not match" in result["reason"]


def test_partial_participant_record_is_blocked(fake_environment):
    root, _ = fake_environment
    _run_pair(root)
    probe_root = root / ".pferi-auxiliary/qualification/probes/probe-test"
    (probe_root / "a.final.json.complete").rmdir()

    result = validation.inspect_coordination_qualification(root, PROFILE)
    assert result["status"] == "BLOCKED"
    assert "completion marker" in result["reason"]


def test_inspector_blocks_active_or_missing_owner_history(fake_environment):
    root, _ = fake_environment
    _run_pair(root)
    probe_root = root / ".pferi-auxiliary/qualification/probes/probe-test"
    job_root = probe_root / "rounds/round_01/job"
    (job_root / "coordination/active").mkdir()

    result = validation.inspect_coordination_qualification(root, PROFILE)
    assert result["status"] == "BLOCKED"
    assert "active coordination claim" in result["reason"]
