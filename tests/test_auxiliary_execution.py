import json
import subprocess
import sys
import time

import pytest

from pferi import auxiliary_execution as execution


def _mount(root, *, filesystem_type="nfs4", options="rw"):
    return {
        "mountpoint": str(root),
        "filesystem_type": filesystem_type,
        "source": "nas.example:/export/pferi",
        "mount_options": options,
        "super_options": "rw,vers=4.1",
    }


def test_persistent_root_requires_live_nfs_and_runs_atomic_probe(tmp_path, monkeypatch):
    root = tmp_path / "mounted-nas"
    root.mkdir()
    monkeypatch.setattr(execution.platform, "system", lambda: "Linux")
    monkeypatch.setattr(execution, "_mount_entries", lambda: [_mount(root)])

    verified = execution.verify_persistent_root(root)
    assert verified["status"] == "NAS_MOUNT_VERIFIED_FOR_THIS_SESSION"
    assert verified["filesystem_type"] == "nfs4"
    assert verified["mountpoint"] == str(root)
    assert verified["atomic_write_fsync_rename_readback"] == "PASSED"
    assert verified["restart_durability"] == "NOT_VERIFIED"
    assert not list(root.glob(".pferi-write-probe-*"))


@pytest.mark.parametrize(
    ("filesystem_type", "options", "message"),
    [
        ("ext4", "rw", "not a verified NAS"),
    ],
)
def test_persistent_root_rejects_unqualified_mount(tmp_path, monkeypatch, filesystem_type, options, message):
    root = tmp_path / "mounted-nas"
    root.mkdir()
    monkeypatch.setattr(execution.platform, "system", lambda: "Linux")
    monkeypatch.setattr(execution, "_mount_entries", lambda: [_mount(root, filesystem_type=filesystem_type, options=options)])
    monkeypatch.setattr(execution, "_storage_probe", lambda _: pytest.fail("probe must follow mount qualification"))
    with pytest.raises(RuntimeError, match=message):
        execution.verify_persistent_root(root)


def test_modelscope_nfs3_nolock_is_storage_not_remote_lock_qualification(tmp_path, monkeypatch):
    root = tmp_path / "nas"
    root.mkdir()
    monkeypatch.setattr(execution.platform, "system", lambda: "Linux")
    mount = _mount(root, filesystem_type="nfs", options="rw,nolock,local_lock=all,hard,proto=tcp")
    mount["super_options"] = "rw,vers=3,proto=tcp"
    monkeypatch.setattr(execution, "_mount_entries", lambda: [mount])
    result = execution.verify_persistent_root(root)
    assert result["filesystem_type"] == "nfs"
    assert {"nolock", "local_lock=all", "hard", "vers=3"} <= set(result["effective_options"])
    assert result["atomic_write_fsync_rename_readback"] == "PASSED"
    assert result["cross_client_qualification"] == "NOT_VERIFIED_BY_MOUNT_OPTIONS"


def test_budget_unknown_grants_are_charged_in_full_until_result_is_referenced(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    approval_sha = execution.create_approval(job_root, 60, "2026-10-27T00:00:00Z")
    assert len(approval_sha) == 64
    attempt, _, grant_sha, usage = execution.reserve_attempt(
        job_root, 50, cumulative_cap_seconds=60, maximum_session_seconds=900,
        started_at_utc="2026-10-27T00:00:01Z",
    )
    assert usage["charged_seconds"] == 50
    assert usage["remaining_seconds"] == 10

    result, result_sha = execution.finalize_attempt(
        attempt, grant_sha256=grant_sha, actual_elapsed_seconds=8.2,
        terminal_status="PAUSED", finished_at_utc="2026-10-27T00:00:10Z",
        process_exit_code=-15, failure=None,
    )
    assert result["charged_seconds"] == 9
    assert execution.budget_usage(job_root, 60)["charged_seconds"] == 50
    execution.write_json(job_root / "run.json", {
        "schema_version": "test.run.1",
        "attempts": [{
            "attempt_id": attempt.name,
            "grant_sha256": grant_sha,
            "result_sha256": result_sha,
        }],
    })
    usage = execution.budget_usage(job_root, 60)
    assert usage["charged_seconds"] == 9
    assert usage["remaining_seconds"] == 51


@pytest.mark.parametrize("result_mutation", ["missing", "tampered"])
def test_result_absence_or_tampering_keeps_full_reserved_charge(tmp_path, result_mutation):
    job_root = tmp_path / "job"
    job_root.mkdir()
    execution.create_approval(job_root, 60, "2026-10-27T00:00:00Z")
    attempt, _, grant_sha, _ = execution.reserve_attempt(
        job_root, 50, cumulative_cap_seconds=60, maximum_session_seconds=900,
        started_at_utc="2026-10-27T00:00:01Z",
    )
    _, result_sha = execution.finalize_attempt(
        attempt, grant_sha256=grant_sha, actual_elapsed_seconds=8.2,
        terminal_status="PAUSED", finished_at_utc="2026-10-27T00:00:10Z",
        process_exit_code=-15, failure=None,
    )
    execution.write_json(job_root / "run.json", {
        "attempts": [{
            "attempt_id": attempt.name,
            "grant_sha256": grant_sha,
            "result_sha256": result_sha,
        }],
    })
    if result_mutation == "missing":
        (attempt / "result.json").unlink()
    else:
        (attempt / "result.json").write_text("{}", encoding="utf-8")
    usage = execution.budget_usage(job_root, 60)
    assert usage["charged_seconds"] == 50
    assert usage["remaining_seconds"] == 10


def test_recorded_grant_hash_mismatch_fails_closed(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    execution.create_approval(job_root, 60, "2026-10-27T00:00:00Z")
    attempt, _, grant_sha, _ = execution.reserve_attempt(
        job_root, 50, cumulative_cap_seconds=60, maximum_session_seconds=900,
        started_at_utc="2026-10-27T00:00:01Z",
    )
    execution.write_json(job_root / "run.json", {
        "attempts": [{"attempt_id": attempt.name, "grant_sha256": grant_sha}],
    })
    grant_path = attempt / "grant.json"
    grant = json.loads(grant_path.read_text(encoding="utf-8"))
    grant["reserved_seconds"] = 1
    grant_path.write_text(json.dumps(grant), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable budget grant hash changed"):
        execution.budget_usage(job_root, 60)


def test_crash_between_grant_publication_and_run_update_charges_full_grant(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    execution.create_approval(job_root, 60, "2026-10-27T00:00:00Z")
    execution.write_json(job_root / "run.json", {"attempts": []})
    execution.reserve_attempt(
        job_root, 50, cumulative_cap_seconds=60, maximum_session_seconds=900,
        started_at_utc="2026-10-27T00:00:01Z",
    )
    usage = execution.budget_usage(job_root, 60)
    assert usage["charged_seconds"] == 50
    assert usage["attempts"][0]["status"] == "UNKNOWN_SESSION_FULL_GRANT_CHARGED"


def test_orphan_grant_sidecar_detects_tampering_before_run_summary_update(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    execution.create_approval(job_root, 60, "2026-10-27T00:00:00Z")
    attempt, _, _, _ = execution.reserve_attempt(
        job_root, 50, cumulative_cap_seconds=60, maximum_session_seconds=900,
        started_at_utc="2026-10-27T00:00:01Z",
    )
    grant_path = attempt / "grant.json"
    grant = json.loads(grant_path.read_text(encoding="utf-8"))
    grant["reserved_seconds"] = 1
    grant_path.write_text(json.dumps(grant), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable budget grant hash changed"):
        execution.budget_usage(job_root, 60)


def test_run_summary_cannot_reference_a_missing_grant(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    execution.write_json(job_root / "run.json", {
        "attempts": [{"attempt_id": "attempt_0001", "grant_sha256": "a" * 64}],
    })
    with pytest.raises(ValueError, match="refers to a missing immutable session grant"):
        execution.budget_usage(job_root, 60)


def test_budget_refuses_a_grant_larger_than_the_remaining_cap(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    execution.create_approval(job_root, 60, "2026-10-27T00:00:00Z")
    execution.reserve_attempt(
        job_root, 50, cumulative_cap_seconds=60, maximum_session_seconds=900,
        started_at_utc="2026-10-27T00:00:01Z",
    )
    with pytest.raises(execution.BudgetExhausted, match="choose a smaller explicit"):
        execution.reserve_attempt(
            job_root, 11, cumulative_cap_seconds=60, maximum_session_seconds=900,
            started_at_utc="2026-10-27T00:01:00Z",
        )
    assert len(list((job_root / "attempts").glob("attempt_*"))) == 1


def test_job_lock_retains_claim_when_child_keeps_inherited_descriptor(tmp_path, monkeypatch):
    from pferi import auxiliary_coordination as coordination

    job_root = tmp_path / "job"
    job_root.mkdir()
    monkeypatch.setattr(execution.platform, "system", lambda: "Linux")
    monkeypatch.setattr(coordination, "client_identity", lambda: {
        "client_id": "a" * 64, "boot_id_sha256": "b" * 64,
        "hostname_sha256": "c" * 64, "pid_namespace_sha256": "d" * 64,
    })
    with pytest.raises(coordination.OwnershipRecoveryRequired):
        with execution.job_execution_lock(job_root) as ownership:
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(0.5)"],
                pass_fds=(ownership.lock_fd,),
            )
    assert (job_root / "coordination/active/owner.json").is_file()
    assert child.wait(timeout=5) == 0
    with pytest.raises(coordination.OwnershipBusyError):
        with execution.job_execution_lock(job_root):
            pytest.fail("child exit alone must not silently reclaim the durable owner")


def test_approval_and_grant_records_are_immutable(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    execution.create_approval(job_root, 100, "2026-10-27T00:00:00Z")
    with pytest.raises(FileExistsError):
        execution.create_approval(job_root, 100, "2026-10-27T00:01:00Z")
    execution.reserve_attempt(
        job_root, 40, cumulative_cap_seconds=100, maximum_session_seconds=900,
        started_at_utc="2026-10-27T00:00:01Z",
    )
    grant_path = job_root / "attempts/attempt_0001/grant.json"
    original = grant_path.read_bytes()
    with pytest.raises(FileExistsError):
        execution.write_json(grant_path, json.loads(original), exclusive=True)
    assert grant_path.read_bytes() == original
