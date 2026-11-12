import hashlib
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pferi import auxiliary_coordination as coordination


@pytest.fixture(autouse=True)
def _linux_identity(monkeypatch):
    def digest(value):
        return hashlib.sha256(value.encode("ascii")).hexdigest()

    identity = {
        "client_id": digest("client"),
        "boot_id_sha256": digest("boot"),
        "hostname_sha256": digest("host"),
        "pid_namespace_sha256": digest("pid-namespace"),
    }
    monkeypatch.setattr(coordination.platform, "system", lambda: "Linux")
    monkeypatch.setattr(coordination, "client_identity", lambda: dict(identity))


def _competing_acquire(job_root, start, results):
    start.wait()
    try:
        with coordination.coordinated_job(Path(job_root), operation="race") as owner:
            results.put(("owned", owner.token))
            time.sleep(0.2)
    except coordination.OwnershipBusyError as error:
        results.put(("busy", str(error)))


def _abandon_parent_with_child(job_root, write_fd):
    manager = coordination.coordinated_job(Path(job_root), operation="parent-death")
    owner = manager.__enter__()
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        pass_fds=(owner.lock_fd,),
    )
    owner.mark_worker_started(child.pid)
    os.write(write_fd, f"{child.pid}:{owner.token}".encode("ascii"))
    os._exit(0)


def _recovery_evidence(job_root, token, identity, **overrides):
    evidence = {
        "expected_owner_token": token,
        "job_root": str(job_root.resolve()),
        "client_identity": identity,
        "all_prior_writers_fenced": True,
        "pending_io_quiescent": True,
        "operator": "operator@example.test",
        "platform_fencing_reference": "fence-record-17",
        "io_quiescence_reference": "storage-drain-22",
    }
    evidence.update(overrides)
    return evidence


def _save_evidence(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_two_forked_processes_cannot_own_one_job_at_once(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    context = multiprocessing.get_context("fork")
    start = context.Event()
    results = context.Queue()
    processes = [
        context.Process(target=_competing_acquire, args=(str(job_root), start, results))
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    start.set()
    outcomes = [results.get(timeout=5)[0] for _ in processes]
    for process in processes:
        process.join(timeout=5)
        assert process.exitcode == 0
    assert sorted(outcomes) == ["busy", "owned"]
    history = job_root / "coordination" / "history"
    assert len([path for path in history.iterdir() if path.is_dir()]) == 1


def test_normal_exit_archives_owner_and_worker_lifecycle(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    with coordination.coordinated_job(job_root, operation="unit-test") as owner:
        token = owner.token
        assert owner.lock_fd >= 0
        assert owner.verify()["operation"] == "unit-test"
        assert coordination.verify_ownership(job_root, token)["token"] == token
        assert coordination.ownership_status(job_root)["status"] == "ACTIVE"
        owner.mark_worker_started(12345)
        owner.mark_worker_exited(0, clean=True)

    assert coordination.ownership_status(job_root)["status"] == "EMPTY"
    archived = job_root / "coordination" / "history" / token
    assert json.loads((archived / "owner.json").read_text())["token"] == token
    assert json.loads((archived / "worker_exited.json").read_text())["clean"] is True
    assert not (job_root / "coordination" / "active").exists()


def test_context_exception_retains_claim_and_valid_existing_claim_blocks_next_owner(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    with pytest.raises(ValueError, match="leave claim"):
        with coordination.coordinated_job(job_root) as owner:
            token = owner.token
            raise ValueError("leave claim")

    assert coordination.ownership_status(job_root)["owner_record"]["token"] == token
    with pytest.raises(coordination.OwnershipBusyError, match="active owner"):
        with coordination.coordinated_job(job_root):
            pytest.fail("an existing claim was taken over")


def test_partial_claim_is_never_stolen_or_deleted(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    active = job_root / "coordination" / "active"
    active.mkdir(parents=True)
    (active / "owner.json").write_text("{partial", encoding="utf-8")

    with pytest.raises(coordination.OwnershipRecoveryRequired, match="partial or unreadable"):
        with coordination.coordinated_job(job_root):
            pytest.fail("a partial claim was taken over")
    assert (active / "owner.json").read_text(encoding="utf-8") == "{partial"
    assert coordination.ownership_status(job_root)["status"] == "UNREADABLE"


def test_ownership_status_reports_missing_job_path_as_unreadable(tmp_path):
    assert coordination.ownership_status(tmp_path / "renamed-job")["status"] == "UNREADABLE"


def test_parent_death_keeps_inherited_worker_lock_until_worker_exits(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    read_fd, write_fd = os.pipe()
    context = multiprocessing.get_context("fork")
    parent = context.Process(target=_abandon_parent_with_child, args=(str(job_root), write_fd))
    child_pid = None
    try:
        parent.start()
        os.close(write_fd)
        write_fd = -1
        payload = os.read(read_fd, 128).decode("ascii")
        parent.join(timeout=5)
        assert parent.exitcode == 0
        child_pid_text, token = payload.split(":")
        child_pid = int(child_pid_text)

        with pytest.raises(coordination.OwnershipBusyError, match="local auxiliary process"):
            with coordination.coordinated_job(job_root):
                pytest.fail("a parent-death orphan worker lock was ignored")
        assert coordination.ownership_status(job_root)["owner_record"]["token"] == token

        os.kill(child_pid, signal.SIGKILL)
        deadline = time.monotonic() + 5
        while True:
            try:
                with coordination.coordinated_job(job_root):
                    pytest.fail("the stale server claim was automatically taken over")
            except coordination.OwnershipBusyError as error:
                if "persistent auxiliary job already" in str(error):
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError("the worker's inherited flock did not release after worker death")
                time.sleep(0.05)
        assert coordination.ownership_status(job_root)["status"] == "ACTIVE"
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize(("exitcode", "clean"), [(7, False), (None, None)])
def test_nonzero_or_unknown_worker_exit_retains_claim(tmp_path, exitcode, clean):
    job_root = tmp_path / "job"
    job_root.mkdir()
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="known clean exit"):
        with coordination.coordinated_job(job_root) as owner:
            owner.mark_worker_started(12345)
            if clean is not None:
                owner.mark_worker_exited(exitcode, clean=clean)
    assert coordination.ownership_status(job_root)["status"] == "ACTIVE"


def test_recovery_refuses_wrong_token_and_incomplete_operator_evidence(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    with pytest.raises(RuntimeError):
        with coordination.coordinated_job(job_root) as owner:
            token = owner.token
            identity = owner.record["client_identity"]
            raise RuntimeError("retain for recovery")
    evidence_path = tmp_path / "evidence.json"
    _save_evidence(evidence_path, _recovery_evidence(job_root, token, identity, pending_io_quiescent=False))

    with pytest.raises(coordination.OwnershipRecoveryRequired, match="does not match"):
        coordination.recover_ownership(job_root, evidence_path, "0" * 64)
    with pytest.raises(ValueError, match="pending_io_quiescent=true"):
        coordination.recover_ownership(job_root, evidence_path, token)
    assert coordination.ownership_status(job_root)["status"] == "ACTIVE"


def test_manual_recovery_requires_external_attestation_and_no_local_worker(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    evidence_path = tmp_path / "evidence.json"
    with pytest.raises(RuntimeError):
        with coordination.coordinated_job(job_root) as owner:
            token = owner.token
            identity = owner.record["client_identity"]
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                pass_fds=(owner.lock_fd,),
            )
            owner.mark_worker_started(child.pid)
            raise RuntimeError("retain for operator recovery")
    try:
        _save_evidence(evidence_path, _recovery_evidence(job_root, token, identity))
        with pytest.raises(coordination.OwnershipBusyError, match="execution.lock"):
            coordination.recover_ownership(job_root, evidence_path, token)
        assert coordination.ownership_status(job_root)["status"] == "ACTIVE"
        child.kill()
        child.wait(timeout=5)

        result = coordination.recover_ownership(job_root, evidence_path, token)
        assert result["status"] == "RECOVERED_BY_OPERATOR_ATTESTATION_NOT_PLATFORM_VERIFIED"
        archived_evidence = json.loads(
            (job_root / "coordination" / "history" / token / "recovery_evidence.json").read_text()
        )
        assert archived_evidence["attestation_status"] == "OPERATOR_ATTESTATION_NOT_PLATFORM_VERIFIED"
        assert coordination.ownership_status(job_root)["status"] == "EMPTY"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def test_ambiguous_mkdir_retains_partial_claim(tmp_path, monkeypatch):
    job_root = tmp_path / "job"
    job_root.mkdir()
    active = job_root / "coordination" / "active"
    original_mkdir = Path.mkdir

    def mkdir_then_timeout(path, *args, **kwargs):
        result = original_mkdir(path, *args, **kwargs)
        if path == active:
            raise OSError("simulated lost mkdir reply")
        return result

    monkeypatch.setattr(Path, "mkdir", mkdir_then_timeout)
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="creation is ambiguous") as raised:
        with coordination.coordinated_job(job_root):
            pytest.fail("an ambiguous claim creation reached the worker")
    assert raised.value.token
    assert active.is_dir()
    assert list(active.iterdir()) == []


def test_archive_rename_failure_retains_active_claim_and_does_not_replace_target(tmp_path, monkeypatch):
    job_root = tmp_path / "job"
    job_root.mkdir()
    token = None
    original_rename = coordination.os.rename

    def fail_rename(source, target):
        raise OSError("simulated archive rename failure")

    monkeypatch.setattr(coordination.os, "rename", fail_rename)
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="cannot archive"):
        with coordination.coordinated_job(job_root) as owner:
            token = owner.token
    assert token is not None
    active = job_root / "coordination" / "active"
    target = job_root / "coordination" / "history" / token
    assert (active / "owner.json").is_file()
    assert target.is_dir()
    assert list(target.iterdir()) == []
    assert coordination.ownership_status(job_root)["status"] == "ACTIVE"
    owner = coordination.ownership_status(job_root)["owner_record"]
    evidence = tmp_path / "evidence.json"
    _save_evidence(evidence, _recovery_evidence(job_root, token, owner["client_identity"]))
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="cannot archive"):
        coordination.recover_ownership(job_root, evidence, token)
    monkeypatch.setattr(coordination.os, "rename", original_rename)
    coordination.recover_ownership(job_root, evidence, token)
    assert coordination.ownership_status(job_root)["status"] == "EMPTY"


def test_rename_timeout_after_server_move_is_reconciled_from_archive(tmp_path, monkeypatch):
    job_root = tmp_path / "job"
    job_root.mkdir()
    original_rename = coordination.os.rename

    def rename_then_timeout(source, target):
        original_rename(source, target)
        raise OSError("simulated lost rename reply")

    monkeypatch.setattr(coordination.os, "rename", rename_then_timeout)
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="after moving the claim"):
        with coordination.coordinated_job(job_root) as owner:
            token = owner.token
    assert not (job_root / "coordination" / "active").exists()
    assert (job_root / "coordination" / "history" / token / "owner.json").is_file()
    assert coordination.ownership_status(job_root)["status"] == "EMPTY"


def test_postrename_directory_sync_error_keeps_archive_and_reports_recovery(tmp_path, monkeypatch):
    job_root = tmp_path / "job"
    job_root.mkdir()
    history = job_root / "coordination" / "history"
    original_fsync = coordination._fsync_directory
    token = None

    def fail_after_archive(path):
        if path == history and token is not None and not (job_root / "coordination" / "active").exists():
            raise OSError("simulated history directory fsync failure")
        original_fsync(path)

    monkeypatch.setattr(coordination, "_fsync_directory", fail_after_archive)
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="archive directory durability is uncertain"):
        with coordination.coordinated_job(job_root) as owner:
            token = owner.token
    assert (history / token / "owner.json").is_file()
    assert coordination.ownership_status(job_root)["status"] == "EMPTY"


def test_existing_history_target_is_never_replaced(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    token = None
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="target already exists"):
        with coordination.coordinated_job(job_root) as owner:
            token = owner.token
            history = job_root / "coordination" / "history"
            history.mkdir()
            existing = history / token
            existing.mkdir()
            (existing / "foreign.txt").write_text("preserve", encoding="utf-8")
    existing = job_root / "coordination" / "history" / token
    assert (existing / "foreign.txt").read_text(encoding="utf-8") == "preserve"
    assert coordination.ownership_status(job_root)["status"] == "ACTIVE"


def test_logical_job_binding_is_singleton_and_path_budget_bound(tmp_path):
    persistent_root = tmp_path / "persistent"
    persistent_root.mkdir()
    job_root = persistent_root / "training" / "job"
    binding = coordination.bind_logical_job(persistent_root, job_root, create=True)
    assert binding["cumulative_max_seconds"] == 7200
    assert not job_root.exists()
    with pytest.raises(coordination.OwnershipBusyError, match="already has"):
        coordination.bind_logical_job(persistent_root, persistent_root / "replacement", create=True)
    job_root.mkdir(parents=True)
    assert coordination.bind_logical_job(persistent_root, job_root, create=False)["job_id"] == binding["job_id"]

    copied_job = persistent_root / "copy"
    copied_job.mkdir()
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="does not match"):
        coordination.bind_logical_job(persistent_root, copied_job, create=False)
    job_root.rmdir()
    with pytest.raises(ValueError, match="cannot resolve"):
        coordination.bind_logical_job(persistent_root, job_root, create=False)
    job_root.mkdir(parents=True)

    namespace = persistent_root / ".pferi-auxiliary-authorization" / "binding.json"
    changed = json.loads(namespace.read_text())
    changed["cumulative_max_seconds"] = 7201
    namespace.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="fixed budget"):
        coordination.bind_logical_job(persistent_root, job_root, create=False)

    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="inside the persistent root"):
        coordination.bind_logical_job(persistent_root, outside, create=False)


def test_partial_logical_job_namespace_is_retained_without_reset(tmp_path):
    persistent_root = tmp_path / "persistent"
    persistent_root.mkdir()
    job_root = persistent_root / "job"
    namespace = persistent_root / ".pferi-auxiliary-authorization"
    namespace.mkdir()

    with pytest.raises(coordination.OwnershipRecoveryRequired, match="partial or unreadable"):
        coordination.bind_logical_job(persistent_root, job_root, create=True)
    assert list(namespace.iterdir()) == []
