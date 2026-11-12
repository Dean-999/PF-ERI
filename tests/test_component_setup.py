import hashlib
import io
import json
import sys
import os
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

from pferi import component_setup as setup


@pytest.fixture
def setup_context(tmp_path, monkeypatch):
    root = tmp_path / "project with space"
    (root / "configs").mkdir(parents=True)
    (root / "configs/component_runtime.in").write_text(
        "".join(f"{name}=={version}\n" for name, version in setup.CONSTRAINTS.items()),
        encoding="utf-8",
    )
    (root / ".venv").mkdir()
    (root / ".venv/pyvenv.cfg").write_text("home = /existing/python\n", encoding="utf-8")
    (root / "uv.lock").write_text("existing lock\n", encoding="utf-8")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name in ("python3.11", "uv", "curl"):
        (binaries / name).write_text("fake executable", encoding="utf-8")

    monkeypatch.setattr(setup, "_root", lambda: root)
    monkeypatch.setattr(setup, "_git_commit", lambda _: "fixture-commit")
    monkeypatch.setattr(setup, "IMPLEMENTATION_FILES", ())
    monkeypatch.setattr(setup.shutil, "which", lambda name: str(binaries / Path(name).name)
                        if (binaries / Path(name).name).is_file() else None)
    runtime = root / "local_data/engineering/component_runtime"
    package = runtime / "environment/lib/python3.11/site-packages/mmpose"
    config = package / ".mim" / setup.ANIMALPOSE_CONFIG_RELATIVE
    default_runtime = package / ".mim/configs/_base_/default_runtime.py"
    dataset = package / ".mim/configs/_base_/datasets/animalpose.py"
    files = {
        config: b"animalpose config fixture",
        default_runtime: b"default runtime fixture",
        dataset: b"dataset metainfo fixture",
    }
    source_archive = io.BytesIO()
    source_root = f"mmpose-{setup.MMPose_REVISION}"
    source_files = {
        f"{source_root}/{setup.ANIMALPOSE_CONFIG_RELATIVE.as_posix()}": files[config],
        f"{source_root}/configs/_base_/default_runtime.py": files[default_runtime],
        f"{source_root}/configs/_base_/datasets/animalpose.py": files[dataset],
    }
    with tarfile.open(fileobj=source_archive, mode="w:gz") as archive:
        for name, content in source_files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    payloads = {
        setup.ASSET_SPECS["mmpose_source"]["source_url"]: source_archive.getvalue(),
        setup.ASSET_SPECS["xfeat_checkpoint"]["source_url"]: b"xfeat fixture",
        setup.ASSET_SPECS["animalpose_checkpoint"]["source_url"]: b"animal checkpoint fixture",
    }
    monkeypatch.setitem(setup.ASSET_SPECS["xfeat_checkpoint"], "size_bytes", len(payloads[setup.ASSET_SPECS["xfeat_checkpoint"]["source_url"]]))
    monkeypatch.setitem(setup.ASSET_SPECS["xfeat_checkpoint"], "git_blob_sha1",
                        hashlib.sha1(b"blob 13\0xfeat fixture").hexdigest())
    monkeypatch.setitem(setup.ASSET_SPECS["animalpose_checkpoint"], "size_bytes",
                        len(payloads[setup.ASSET_SPECS["animalpose_checkpoint"]["source_url"]]))
    monkeypatch.setitem(setup.ASSET_SPECS["animalpose_config"], "git_blob_sha1",
                        hashlib.sha1(b"blob 25\0animalpose config fixture").hexdigest())

    class FakeRunner:
        def __init__(self, fail_command=None, failure_message="original compile failure",
                     failure_output="first native build failure\n",
                     restore_header_on_mmpose_install=False):
            self.commands = []
            self.environments = []
            self.limits = []
            self.constraint_uris = []
            self.fail_command = fail_command
            self.failure_message = failure_message
            self.failure_output = failure_output
            self.restore_header_on_mmpose_install = restore_header_on_mmpose_install

        def __call__(self, command, folder, seconds, *, rss_limit, output_limit):
            self.commands.append(command)
            self.environments.append({key: os.environ.get(key) for key in setup.BUILD_ENV})
            self.limits.append((seconds, rss_limit, output_limit))
            if command[1:3] == ["pip", "install"]:
                uri = command[command.index("--constraints") + 1]
                parsed = urlparse(uri)
                assert parsed.scheme == "file"
                constraint_path = Path(unquote(parsed.path))
                assert constraint_path.read_text(encoding="utf-8").splitlines()
                self.constraint_uris.append(uri)
            folder = Path(folder)
            stdout, stderr = folder / "stdout.log", folder / "stderr.log"
            output, error_output = "", ""
            if command[0].endswith("python3.11"):
                output = "Python 3.11.9\n"
            elif command[1:2] == ["--version"]:
                output = "uv 0.12.fixture\n"
            elif command[1:2] == ["-c"] and command[2] == setup._metadata_preflight_program():
                packages = {name: version for name, version in setup.CONSTRAINTS.items()
                            if name in {"torch", "torchvision", "numpy"}}
                packages.update({name: version for name, version in setup.SETUP_CONFIG["build_tools"].items()
                                 if version not in {"<2", "unconstrained"}})
                packages.update(ninja="1.11.1", psutil="6.1.0")
                output = json.dumps({"python_version": "3.11.9", "packages": packages})
            elif command[1:2] == ["venv"]:
                env_python = Path(command[-1]) / "bin/python"
                env_python.parent.mkdir(parents=True, exist_ok=True)
                env_python.write_text("fake isolated interpreter", encoding="utf-8")
            elif command[1:3] == ["pip", "install"] and any(arg.endswith(".tar.gz") for arg in command):
                for path, content in files.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                archive = folder.parent / "header_repair/strong_type.h"
                if self.restore_header_on_mmpose_install and archive.is_file():
                    header = (folder.parent / "environment/lib/python3.11/site-packages/torch/include"
                              / "c10/util/strong_type.h")
                    header.write_bytes(archive.read_bytes())
                    output = "~ torch==2.1.2\n"
            elif command[1:3] == ["pip", "install"] and "mmcv==2.1.0" in command:
                runtime = folder.parent
                build = runtime / "cache/sdists-v9/pypi/mmcv/2.1.0/fixture/src/build/lib.fixture/mmcv/_ext.fixture.so"
                installed = runtime / "environment/lib/python3.11/site-packages/mmcv/_ext.fixture.so"
                build.parent.mkdir(parents=True, exist_ok=True)
                installed.parent.mkdir(parents=True, exist_ok=True)
                build.write_bytes(b"compiled mmcv extension fixture")
                installed.write_bytes(build.read_bytes())
            elif command[0].endswith("curl"):
                target = Path(command[command.index("--output") + 1])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payloads[command[-1]])
            elif command[1:3] == ["pip", "freeze"]:
                output = "mmcv==2.1.0\ntorch==2.1.2\nmmdet==3.2.0\n"
            elif command[1:2] == ["-c"]:
                qualification_path = Path(command[-1])
                config_binding = setup._source_binding(config)
                qualification = {
                    "status": "QUALIFIED_SOFTWARE_ONLY",
                    "model_calls": 0, "models_constructed": 0, "checkpoints_loaded": 0,
                    "inference_calls": 0, "training_calls": 0,
                    "mmpose_package_dir": str(package),
                    "config": {**config_binding, "backbone_type": "HRNet",
                               "head_type": "HeatmapHead", "head_out_channels": 20,
                               "bgr_to_rgb": True},
                    "inherited_source_bindings": {
                        "default_runtime": setup._source_binding(default_runtime),
                        "animalpose_dataset_metainfo": setup._source_binding(dataset),
                    },
                    "cpu_operator": {"status": "PASS", "keep_indices": [0]},
                    "runtime": {"packages": {**setup.CONSTRAINTS, **setup.FRAMEWORK_DEPENDENCIES}},
                }
                qualification_path.write_text(json.dumps(qualification), encoding="utf-8")
            if self.fail_command and self.fail_command(command):
                error_output = self.failure_output
                if command[1:2] == ["-c"] and command[2] == setup._qualification_program():
                    Path(command[-1]).unlink(missing_ok=True)
                stdout.write_text(output, encoding="utf-8")
                stderr.write_text(error_output, encoding="utf-8")
                raise RuntimeError(self.failure_message)
            stdout.write_text(output, encoding="utf-8")
            stderr.write_text(error_output, encoding="utf-8")
            return {"elapsed_seconds": 0.01,
                    "observed_group_plus_supervisor_peak_rss_bytes": 1024,
                    "monitor_interval_seconds": 0.1}

    return root, runtime, FakeRunner


def _record_first_space_path_failure(setup_context, *, age_seconds=15, failure_stage="core_packages",
                                     error_message=None):
    root, runtime, _ = setup_context
    bins = root.parent / "bin"
    python, uv = bins / "python3.11", bins / "uv"
    constraints = root / "configs/component_runtime.in"
    runtime_python = runtime / "environment/bin/python"
    runtime_python.parent.mkdir(parents=True)
    runtime_python.write_text("fake seeded runtime", encoding="utf-8")
    (runtime / "cache").mkdir()
    (runtime / "matplotlib").mkdir()
    (runtime / "tmp").mkdir()
    steps = []
    for index, stage in enumerate(("python_preflight", "uv_version", "venv"), 1):
        folder = runtime / f"step_{index:02d}_{stage}"
        folder.mkdir()
        command = {"python_preflight": [str(python), "--version"],
                   "uv_version": [str(uv), "--version"],
                   "venv": [str(uv), "venv", "--python", str(python), str(runtime / "environment")]}[stage]
        steps.append({"stage": stage, "status": "COMPLETED", "command": command,
                      "stdout_log": str(folder / "stdout.log"),
                      "stderr_log": str(folder / "stderr.log")})
    failed_folder = runtime / "step_04_core_packages"
    failed_folder.mkdir()
    expected_error = error_message or f"error: File not found: `{str(constraints).split()[0]}`"
    stderr = failed_folder / "stderr.log"
    stderr.write_text(expected_error + "\n", encoding="utf-8")
    failed_stage = failure_stage
    failed_command = [str(uv), "pip", "install", "--index-url", "https://pypi.org/simple",
                      "--python", str(runtime_python), "--constraints", str(constraints),
                      "pip==25.3", "setuptools==69.5.1", "wheel==0.45.1", "ninja<2",
                      "Cython==0.29.37", "psutil", "torch==2.1.2", "torchvision==0.16.2",
                      "numpy==1.26.4"]
    steps.append({"stage": failed_stage, "status": "FAILED", "command": failed_command,
                  "stdout_log": str(failed_folder / "stdout.log"),
                  "stderr_log": str(stderr), "error": {"type": "RuntimeError", "message": expected_error}})
    protected = {
        "uv_lock": setup._binding(root / "uv.lock"),
        "original_venv_config": setup._binding(root / ".venv/pyvenv.cfg"),
    }
    generated = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
    generated_at = generated.isoformat()
    constraints_binding = setup._binding(constraints)
    inputs = {
        "python_executable": setup._binding(python.resolve()),
        "constraints": constraints_binding,
        "mmpose_source_declaration": setup.ASSET_SPECS["mmpose_source"],
        "protected_project_files": protected,
    }
    failure = expected_error if failure_stage == "core_packages" else "different setup failure"
    prior = {
        "schema_version": setup.PIPELINE_VERSION, "pipeline_version": setup.PIPELINE_VERSION,
        "generated_at": generated_at, "completed_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": "fixture-commit", "config": setup.SETUP_CONFIG,
        "config_sha256": setup._canonical_hash(setup.SETUP_CONFIG),
        "implementation_sha256": {"src/pferi/component_setup.py": "original-implementation-hash"},
        "input_manifest": inputs, "input_manifest_sha256": setup._canonical_hash(inputs),
        "runtime_directory": str(runtime), "status": "FAILED",
        "failure_stage": failure_stage, "error": {"type": "RuntimeError", "message": failure},
        "uv_version": "uv fixture", "steps": steps,
    }
    receipt_path = root / "outputs/m2/component_check/setup.json"
    receipt_path.parent.mkdir(parents=True)
    receipt_path.write_text(json.dumps(prior), encoding="utf-8")
    return prior, receipt_path, stderr


def _record_header_repair_failure(setup_context):
    root, runtime, _ = setup_context
    bins = root.parent / "bin"
    python, uv = bins / "python3.11", bins / "uv"
    runtime_python = runtime / "environment/bin/python"
    runtime_python.parent.mkdir(parents=True)
    runtime_python.write_text("existing isolated interpreter", encoding="utf-8")
    (runtime / "cache").mkdir()
    (runtime / "matplotlib").mkdir()
    (runtime / "tmp").mkdir()

    header = runtime / "environment/lib/python3.11/site-packages/torch/include/c10/util/strong_type.h"
    header.parent.mkdir(parents=True)
    original = (b"header prefix\n" + setup.INVALID_SPECIALIZATION.encode("utf-8")
                + b"header suffix\n")
    header.write_bytes(original)
    header.chmod(0o640)
    alias = runtime / "cache/torch-wheel-strong_type.h"
    os.link(header, alias)

    steps = []
    for index, stage in enumerate(("python_preflight", "uv_version", "venv", "core_packages"), 1):
        folder = runtime / f"step_{index:02d}_{stage}"
        folder.mkdir()
        command = {
            "python_preflight": [str(python), "--version"],
            "uv_version": [str(uv), "--version"],
            "venv": [str(uv), "venv", "--python", str(python), str(runtime / "environment")],
            "core_packages": [str(uv), "pip", "install", "--python", str(runtime_python),
                             "--constraints", (root / "configs/component_runtime.in").resolve().as_uri(),
                             "torch==2.1.2", "torchvision==0.16.2", "numpy==1.26.4"],
        }[stage]
        (folder / "stdout.log").write_text("Python 3.11.9\n" if stage == "python_preflight"
                                          else "uv 0.12.fixture\n" if stage == "uv_version" else "",
                                          encoding="utf-8")
        (folder / "stderr.log").write_text("", encoding="utf-8")
        steps.append({"stage": stage, "status": "COMPLETED", "command": command,
                      "stdout_log": str(folder / "stdout.log"),
                      "stderr_log": str(folder / "stderr.log")})

    failed_folder = runtime / "step_05_mmcv_build"
    failed_folder.mkdir()
    stderr = failed_folder / "stderr.log"
    stderr.write_text("error: 'is_arithmetic' cannot be specialized: unsupported specialization\n",
                      encoding="utf-8")
    (failed_folder / "stdout.log").write_text("", encoding="utf-8")
    steps.append({"stage": "mmcv_build", "status": "FAILED",
                  "command": [str(uv), "pip", "install", "--python", str(runtime_python),
                              "--no-build-isolation", "mmcv==2.1.0", "mmengine==0.10.7"],
                  "stdout_log": str(failed_folder / "stdout.log"),
                  "stderr_log": str(stderr),
                  "error": {"type": "RuntimeError", "message": "native compile failed"}})
    protected = {
        "uv_lock": setup._binding(root / "uv.lock"),
        "original_venv_config": setup._binding(root / ".venv/pyvenv.cfg"),
    }
    inputs = {
        "python_executable": setup._binding(python),
        "constraints": setup._binding(root / "configs/component_runtime.in"),
        "mmpose_source_declaration": setup.ASSET_SPECS["mmpose_source"],
        "protected_project_files": protected,
    }
    prior = {
        "schema_version": setup.PIPELINE_VERSION, "pipeline_version": setup.PIPELINE_VERSION,
        "generated_at": (datetime.now(timezone.utc) - timedelta(seconds=2400)).isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(), "git_commit": "fixture-commit",
        "config": setup.SETUP_CONFIG, "config_sha256": setup._canonical_hash(setup.SETUP_CONFIG),
        "implementation_sha256": {name: "baseline" for name in setup.IMPLEMENTATION_FILES},
        "input_manifest": inputs, "input_manifest_sha256": setup._canonical_hash(inputs),
        "runtime_directory": str(runtime), "status": "FAILED", "failure_stage": "mmcv_build",
        "error": {"type": "RuntimeError", "message": "native compile failed"},
        "uv_version": "uv 0.12.fixture", "steps": steps,
    }
    setup_path = root / "outputs/m2/component_check/setup.json"
    setup_path.parent.mkdir(parents=True)
    setup_path.write_text(json.dumps(prior), encoding="utf-8")
    proposal = setup.prepare_header_repair()
    proposal_path = setup_path.parent / "header_repair.json"
    patch_path = setup_path.parent / "header_repair.patch"
    return {
        "root": root, "runtime": runtime, "header": header, "original": original,
        "alias": alias, "setup_path": setup_path, "proposal_path": proposal_path,
        "patch_path": patch_path, "proposal": proposal,
        "setup_bytes": setup_path.read_bytes(), "proposal_bytes": proposal_path.read_bytes(),
        "patch_bytes": patch_path.read_bytes(),
    }


def _record_missing_mmdet_qualification(setup_context, *, age_seconds=600):
    fixture = _record_header_repair_failure(setup_context)
    root, runtime, runner_type = setup_context
    missing_mmdet = "ModuleNotFoundError: No module named 'mmdet'"
    runner = runner_type(
        lambda command: command[1:2] == ["-c"] and command[2] == setup._qualification_program(),
        failure_message=missing_mmdet,
        failure_output=f"Traceback (most recent call last):\n{missing_mmdet}\n",
        restore_header_on_mmpose_install=True,
    )
    with pytest.raises(RuntimeError, match="No module named 'mmdet'"):
        setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                               apply_header_repair=True)
    receipt_path = root / "outputs/m2/component_check/header_repair/run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED"
    assert receipt["failure_stage"] == "software_qualification"
    assert [step["status"] for step in receipt["steps"]] == ["COMPLETED"] * 7 + ["FAILED"]
    assert receipt["header_repair"]["status"] == "APPLIED_THEN_CHANGED"
    assert "~ torch==2.1.2" in Path(receipt["steps"][4]["stdout_log"]).read_text(encoding="utf-8")
    assert not (runtime / "qualification.json").exists()
    assert not (runtime / "asset_manifest.json").exists()
    assert not (runtime / "dependencies.freeze").exists()
    # The actual preceding run predates native-artifact receipt capture; completion must
    # identify its retained matching build output without claiming an earlier capture.
    receipt.pop("mmcv_native_build", None)
    receipt["generated_at"] = (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()
    setup._atomic_write_json(receipt, receipt_path)
    fixture.update({"run_path": receipt_path, "run": receipt, "runner": runner})
    return fixture


def test_git_blob_sha1_uses_git_object_header(tmp_path):
    path = tmp_path / "blob"
    path.write_bytes(b"abc")
    assert setup._git_blob_sha1(path) == "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f"


def test_upstream_header_candidate_removes_only_the_exact_six_lines():
    original = "unrelated prefix\n" + setup.INVALID_SPECIALIZATION + "unrelated suffix\n"
    assert setup.header_repair_candidate(original) == "unrelated prefix\nunrelated suffix\n"
    with pytest.raises(ValueError, match="exactly one"):
        setup.header_repair_candidate("different source")
    with pytest.raises(ValueError, match="exactly one"):
        setup.header_repair_candidate(original + setup.INVALID_SPECIALIZATION)


def test_header_proposal_preserves_installed_input_and_failed_setup(setup_context):
    root, runtime, _ = setup_context
    header = runtime / "environment/lib/python3.11/site-packages/torch/include/c10/util/strong_type.h"
    header.parent.mkdir(parents=True)
    original = ("prefix\n" + setup.INVALID_SPECIALIZATION + "suffix\n").encode()
    header.write_bytes(original)
    log = runtime / "compiler.log"
    log.write_text("error: 'is_arithmetic' cannot be specialized")
    folder = root / "outputs/m2/component_check"
    folder.mkdir(parents=True)
    receipt = {"status": "FAILED", "failure_stage": "mmcv_build", "runtime_directory": str(runtime),
               "steps": [{"stderr_log": str(log)}]}
    receipt_path = folder / "setup.json"
    receipt_path.write_text(json.dumps(receipt))
    original_receipt = receipt_path.read_bytes()
    proposal = setup.prepare_header_repair()
    assert proposal["status"] == "PROPOSED_NOT_APPLIED"
    assert proposal["config"]["full_rebuild_admitted"] is False
    assert header.read_bytes() == original
    assert receipt_path.read_bytes() == original_receipt
    patch = Path(proposal["patch"]["path"]).read_text().splitlines()
    assert sum(line.startswith("-") and not line.startswith("---") for line in patch) == 6
    assert sum(line.startswith("+") and not line.startswith("+++") for line in patch) == 0
    assert proposal["candidate_header_sha256"] == hashlib.sha256(b"prefix\nsuffix\n").hexdigest()


def test_header_rebuild_applies_only_prepared_deletion_and_reuses_existing_runtime(setup_context):
    fixture = _record_header_repair_failure(setup_context)
    root, runtime, runner_type = setup_context
    runner = runner_type()

    receipt = setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                                     apply_header_repair=True)

    candidate = setup.header_repair_candidate(fixture["original"].decode("utf-8")).encode("utf-8")
    backup = runtime / "header_repair/strong_type.h"
    run_path = root / "outputs/m2/component_check/header_repair/run.json"
    assert fixture["setup_path"].read_bytes() == fixture["setup_bytes"]
    assert fixture["proposal_path"].read_bytes() == fixture["proposal_bytes"]
    assert fixture["patch_path"].read_bytes() == fixture["patch_bytes"]
    assert backup.read_bytes() == fixture["original"]
    assert fixture["header"].read_bytes() == candidate
    assert fixture["alias"].read_bytes() == fixture["original"]
    assert fixture["header"].stat().st_ino != fixture["alias"].stat().st_ino
    assert fixture["header"].stat().st_mode & 0o777 == 0o640
    assert receipt["schema_version"] == "pferi.component_header_rebuild.1"
    assert receipt["condition"] == "UPSTREAM_HEADER_REPAIR"
    assert receipt["config"]["upstream_header_repair"] == {
        "commit": setup.HEADER_FIX_COMMIT,
        "header_sha256_before": hashlib.sha256(fixture["original"]).hexdigest(),
        "header_sha256_after": hashlib.sha256(candidate).hexdigest(),
    }
    assert receipt["header_repair"]["status"] == "APPLIED"
    assert receipt["header_repair"]["archived_original_header"] == setup._binding(backup)
    assert receipt["header_repair"]["installed_header_after"] == setup._binding(fixture["header"])
    assert receipt["input_manifest"]["installed_header_before"]["path"] == str(backup)
    assert receipt["input_manifest"]["installed_header_before"]["sha256"] == setup._binding(backup)["sha256"]
    assert receipt["input_manifest_sha256"] == setup._canonical_hash(receipt["input_manifest"])
    for name in ("failed_setup", "header_repair_proposal", "header_repair_patch", "failed_compiler_log",
                 "installed_header_before", "constraints", "python_executable", "runtime_python",
                 "uv_executable"):
        binding = receipt["input_manifest"][name]
        assert binding == setup._binding(Path(binding["path"]))
    stages = [step["stage"] for step in receipt["steps"]]
    assert stages[:3] == ["existing_runtime_metadata_preflight", "uv_version", "mmcv_build"]
    assert "core_packages" not in stages and "venv" not in stages
    assert len(runner.commands) == len(stages)
    assert runner.commands[0][0] == str(runtime / "environment/bin/python")
    assert "import torch" not in runner.commands[0][2]
    assert all(Path(step["stderr_log"]).parent.parent == runtime for step in receipt["steps"])
    assert all(Path(step["stderr_log"]).parent.name.startswith("header_step_")
               for step in receipt["steps"])
    assert 1790 < runner.limits[0][0] <= 1800
    assert all(0 < seconds <= 1800 and rss == 4 * 1024**3 and output == 8 * 1024**3
               for seconds, rss, output in runner.limits)
    assert all(environment["MAX_JOBS"] == "2" for environment in runner.environments)
    assert receipt["model_calls"] == receipt["models_constructed"] == 0
    assert run_path.exists()
    assert json.loads(run_path.read_text(encoding="utf-8")) == receipt


@pytest.mark.parametrize("tamper", ["original_header", "proposal_patch", "target_runtime", "already_applied"])
def test_header_rebuild_refuses_changed_proposal_inputs_before_mutation(setup_context, tamper):
    fixture = _record_header_repair_failure(setup_context)
    root, runtime, runner_type = setup_context
    if tamper == "original_header":
        fixture["header"].write_bytes(fixture["original"] + b"changed\n")
    elif tamper == "proposal_patch":
        fixture["patch_path"].write_bytes(fixture["patch_bytes"] + b"unexpected\n")
    elif tamper == "target_runtime":
        setup_receipt = json.loads(fixture["setup_path"].read_text(encoding="utf-8"))
        setup_receipt["runtime_directory"] = str(runtime.parent / "other_runtime")
        fixture["setup_path"].write_text(json.dumps(setup_receipt), encoding="utf-8")
    else:
        candidate = setup.header_repair_candidate(fixture["original"].decode("utf-8")).encode("utf-8")
        setup._atomic_replace_bytes(fixture["header"], candidate, 0o640)
    runner = runner_type()

    with pytest.raises(ValueError):
        setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                               apply_header_repair=True)

    assert runner.commands == []
    candidate = setup.header_repair_candidate(fixture["original"].decode("utf-8")).encode("utf-8")
    if tamper == "already_applied":
        assert fixture["header"].read_bytes() == candidate
    else:
        assert fixture["header"].read_bytes() != candidate
    assert not (runtime / "header_repair").exists()
    assert not (root / "outputs/m2/component_check/header_repair/run.json").exists()


def test_header_rebuild_native_failure_preserves_applied_header_and_original_error(setup_context):
    fixture = _record_header_repair_failure(setup_context)
    root, runtime, runner_type = setup_context
    runner = runner_type(lambda command: command[1:3] == ["pip", "install"]
                         and "mmcv==2.1.0" in command)

    with pytest.raises(RuntimeError, match="original compile failure"):
        setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                               apply_header_repair=True)

    receipt_path = root / "outputs/m2/component_check/header_repair/run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED"
    assert receipt["failure_stage"] == "mmcv_build"
    assert receipt["error"]["message"] == "original compile failure"
    assert receipt["steps"][-1]["status"] == "FAILED"
    assert len(receipt["steps"]) == len(runner.commands) == 3
    assert receipt["header_repair"]["status"] == "APPLIED"
    assert (runtime / "header_repair/strong_type.h").read_bytes() == fixture["original"]
    assert fixture["header"].read_bytes() == setup.header_repair_candidate(
        fixture["original"].decode("utf-8")).encode("utf-8")
    assert fixture["setup_path"].read_bytes() == fixture["setup_bytes"]
    assert fixture["proposal_path"].read_bytes() == fixture["proposal_bytes"]
    assert fixture["patch_path"].read_bytes() == fixture["patch_bytes"]
    with pytest.raises(FileExistsError, match="cannot be repeated"):
        setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner_type(),
                               apply_header_repair=True)


def test_header_rebuild_refuses_an_existing_attempt_directory(setup_context):
    fixture = _record_header_repair_failure(setup_context)
    root, _, runner_type = setup_context
    output = root / "outputs/m2/component_check/header_repair"
    output.mkdir()
    marker = output / "interrupted.log"
    marker.write_text("preserve interrupted attempt")
    runner = runner_type()
    with pytest.raises(FileExistsError, match="cannot be repeated"):
        setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                               apply_header_repair=True)
    assert runner.commands == []
    assert fixture["header"].read_bytes() == fixture["original"]
    assert marker.read_text() == "preserve interrupted attempt"


def test_declared_dependency_completion_installs_only_mmdet_and_keeps_original_deadline(setup_context):
    fixture = _record_missing_mmdet_qualification(setup_context)
    root, runtime, runner_type = setup_context
    old_run = json.loads(json.dumps(fixture["run"]))
    old_logs = {Path(step[key]): Path(step[key]).read_bytes()
                for step in old_run["steps"] for key in ("stdout_log", "stderr_log")}
    lock_bytes = (root / "uv.lock").read_bytes()
    venv_config_bytes = (root / ".venv/pyvenv.cfg").read_bytes()
    runner = runner_type()

    receipt = setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                                     complete_declared_dependency=True)

    completion = receipt["declared_dependency_completion"]
    assert receipt["status"] == "QUALIFIED_SOFTWARE_ONLY"
    assert completion["status"] == "COMPLETED"
    assert completion["dependency"] == {"mmdet": "3.2.0"}
    assert completion["original_status"] == "FAILED"
    assert completion["original_failure_stage"] == "software_qualification"
    assert completion["original_error"] == old_run["error"]
    assert completion["original_implementation_sha256"] == old_run["implementation_sha256"]
    assert completion["original_config_sha256"] == old_run["config_sha256"]
    assert completion["original_completed_at"] == old_run["completed_at"]
    assert completion["original_header_repair"]["status"] == "APPLIED_THEN_CHANGED"
    assert completion["runtime_header_state_at_start"] == "ORIGINAL_HEADER_RESTORED_BY_TORCH_REINSTALL"
    assert receipt["generated_at"] == old_run["generated_at"]
    assert receipt["steps"][:8] == old_run["steps"]
    assert [step["stage"] for step in receipt["steps"][8:]] == [
        "declared_dependency_install", "software_qualification", "dependency_freeze"]
    assert len(runner.commands) == 3
    assert runner.commands[0][1:3] == ["pip", "install"]
    assert runner.commands[0][-1] == "mmdet==3.2.0"
    assert all(not any(arg.endswith(".tar.gz") for arg in command) for command in runner.commands)
    assert runner.commands[1][2] == setup._qualification_program()
    assert runner.commands[2][1:3] == ["pip", "freeze"]
    assert 1190 < runner.limits[0][0] < 1200
    assert all(Path(step["stderr_log"]).parent.parent == runtime
               and Path(step["stderr_log"]).parent.name.startswith("header_step_")
               for step in receipt["steps"][8:])
    assert receipt["config"]["declared_framework_dependencies"] == setup.FRAMEWORK_DEPENDENCIES
    assert receipt["config"]["upstream_header_repair"]["commit"] == setup.HEADER_FIX_COMMIT
    assert receipt["mmcv_native_build"]["status"] == "RECOVERED_FROM_RETAINED_BUILDOUTPUT"
    assert receipt["mmcv_native_build"]["build_time_header_sha256"] == (
        receipt["config"]["upstream_header_repair"]["header_sha256_after"])
    assert receipt["header_repair"]["status"] == "APPLIED_FOR_BUILD_RESTORED_BY_DEPENDENCY_INSTALL"
    assert receipt["header_repair"]["runtime_header_state"] == (
        "ORIGINAL_HEADER_RESTORED_BY_TORCH_REINSTALL")
    assert receipt["header_repair"]["installed_header_after"] == setup._binding(fixture["header"])
    assert (receipt["mmcv_native_build"]["build_artifact"]["sha256"]
            == receipt["mmcv_native_build"]["installed_extension"]["sha256"])
    assert setup._mmcv_native_artifacts(runtime) == {
        key: receipt["mmcv_native_build"][key] for key in ("build_artifact", "installed_extension")}
    assert fixture["header"].read_bytes() == fixture["original"]
    assert (runtime / "header_repair/strong_type.h").read_bytes() == fixture["original"]
    assert fixture["alias"].read_bytes() == fixture["original"]
    assert fixture["setup_path"].read_bytes() == fixture["setup_bytes"]
    assert fixture["proposal_path"].read_bytes() == fixture["proposal_bytes"]
    assert fixture["patch_path"].read_bytes() == fixture["patch_bytes"]
    assert (root / "uv.lock").read_bytes() == lock_bytes
    assert (root / ".venv/pyvenv.cfg").read_bytes() == venv_config_bytes
    assert all(path.read_bytes() == contents for path, contents in old_logs.items())
    assert receipt["input_manifest_sha256"] == setup._canonical_hash(receipt["input_manifest"])
    assert receipt["runtime_packages"]["mmdet"] == "3.2.0"
    assert receipt["model_calls"] == receipt["models_constructed"] == 0


@pytest.mark.parametrize("tamper", ["qualification_error", "already_attempted", "expired_budget"])
def test_declared_dependency_completion_refuses_nonmatching_or_repeated_runs(setup_context, tamper):
    fixture = _record_missing_mmdet_qualification(
        setup_context, age_seconds=1801 if tamper == "expired_budget" else 600)
    root, _, runner_type = setup_context
    receipt = json.loads(fixture["run_path"].read_text(encoding="utf-8"))
    if tamper == "qualification_error":
        Path(receipt["steps"][-1]["stderr_log"]).write_text(
            "ModuleNotFoundError: No module named 'other_package'\n", encoding="utf-8")
    elif tamper == "already_attempted":
        receipt["declared_dependency_completion"] = {"status": "FAILED"}
    setup._atomic_write_json(receipt, fixture["run_path"])
    before = fixture["run_path"].read_bytes()
    runner = runner_type()

    error = TimeoutError if tamper == "expired_budget" else (
        FileExistsError if tamper == "already_attempted" else ValueError)
    with pytest.raises(error):
        setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                               complete_declared_dependency=True)

    assert runner.commands == []
    assert fixture["run_path"].read_bytes() == before
    assert fixture["header"].read_bytes() == fixture["original"]
    assert fixture["setup_path"].read_bytes() == fixture["setup_bytes"]
    assert fixture["proposal_path"].read_bytes() == fixture["proposal_bytes"]
    assert fixture["patch_path"].read_bytes() == fixture["patch_bytes"]


def test_qualification_rejects_installed_mmpose_sources_that_differ_from_pinned_archive(setup_context):
    fixture = _record_missing_mmdet_qualification(setup_context)
    root, runtime, runner_type = setup_context
    changed_source = (runtime / "environment/lib/python3.11/site-packages/mmpose/.mim/configs/_base_/"
                      "datasets/animalpose.py")
    changed_source.write_bytes(b"changed after the recorded source install")
    runner = runner_type()

    with pytest.raises(ValueError, match="differ from the pinned archive"):
        setup.setup_components(str(root.parent / "bin/python3.11"), command_runner=runner,
                               complete_declared_dependency=True)

    receipt = json.loads(fixture["run_path"].read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED"
    assert receipt["failure_stage"] == "software_qualification"
    assert receipt["declared_dependency_completion"]["status"] == "FAILED"
    assert [step["stage"] for step in receipt["steps"][-2:]] == [
        "declared_dependency_install", "software_qualification"]
    assert len(runner.commands) == 2
    assert not (runtime / "asset_manifest.json").exists()
    assert not (runtime / "dependencies.freeze").exists()
    assert "animalpose_config" not in receipt["input_manifest"]
    assert "mmpose_inherited_source_bindings" not in receipt["input_manifest"]


def test_supervisor_counts_build_cache_outside_step_logs(tmp_path):
    step = tmp_path / "step"
    step.mkdir()
    cache_file = tmp_path / "build-cache.bin"
    program = "from pathlib import Path; import sys,time; Path(sys.argv[1]).write_bytes(b'x'*1024); time.sleep(10)"
    with pytest.raises(OSError, match="byte limit"):
        setup._bounded_process([sys.executable, "-c", program, str(cache_file)], step, 5,
                               output_limit=512)
    assert cache_file.stat().st_size == 1024
    assert (step / "stdout.log").stat().st_size == 0
    assert (step / "stderr.log").stat().st_size == 0


def test_qualification_program_parses_as_python():
    compile(setup._qualification_program(), "component-qualification", "exec")


def test_setup_sequence_writes_provenance_and_qualified_software_receipt(setup_context):
    root, runtime, runner_type = setup_context
    runner = runner_type()
    receipt = setup.setup_components(str(Path("/unused") / "python3.11"), command_runner=runner)

    stages = [item["stage"] for item in receipt["steps"]]
    assert stages == [
        "python_preflight", "uv_version", "venv", "core_packages", "mmcv_build",
        "mmpose_source_download", "mmpose_install", "xfeat_checkpoint_download",
        "animalpose_checkpoint_download", "software_qualification", "dependency_freeze",
    ]
    commands = receipt["steps"]
    for index in (3, 4, 6, 10):
        command = commands[index]["command"]
        assert command[1:2] == ["pip"]
        if command[2:3] in (["install"], ["freeze"]):
            assert command[command.index("--python") + 1] == str(runtime / "environment/bin/python")
    assert "--no-build-isolation" in commands[4]["command"]
    assert "--no-build-isolation" in commands[6]["command"]
    assert "mmdet==3.2.0" in commands[6]["command"]
    mmpose_archive_uri = next(arg for arg in commands[6]["command"] if arg.endswith(".tar.gz"))
    assert urlparse(mmpose_archive_uri).scheme == "file"
    assert "%20" in mmpose_archive_uri
    assert Path(unquote(urlparse(mmpose_archive_uri).path)) == (
        runtime / "sources/mmpose-759b39c13fea6ba094afc1fa932f51dc1b11cbf9.tar.gz")
    assert "--default-index" in commands[2]["command"]
    for item in (commands[3], commands[4], commands[6]):
        assert item["command"][item["command"].index("--index-url") + 1] == "https://pypi.org/simple"
    assert commands[3]["command"][commands[3]["command"].index("--python") + 1] == str(
        runtime / "environment/bin/python")
    assert receipt["status"] == "QUALIFIED_SOFTWARE_ONLY"
    assert receipt["scientific_benefit"] == "NOT_EVALUATED"
    assert receipt["config"]["declared_framework_dependencies"] == setup.FRAMEWORK_DEPENDENCIES
    assert receipt["runtime_packages"]["mmdet"] == "3.2.0"
    assert receipt["input_manifest_sha256"] == setup._canonical_hash(receipt["input_manifest"])
    assert receipt["protected_project_files"]["uv_lock"]["unchanged"] is True
    assert receipt["protected_project_files"]["original_venv_config"]["unchanged"] is True
    declarations = json.loads((runtime / "asset_manifest.json").read_text(encoding="utf-8"))
    assert set(declarations) == {"xfeat_checkpoint", "animalpose_config", "animalpose_checkpoint"}
    assert declarations["animalpose_checkpoint"]["license"].startswith("UNKNOWN")
    for asset in declarations.values():
        assert {"path", "sha256", "source_url", "revision", "license"} <= set(asset)
    assert declarations["animalpose_checkpoint"]["sha256"] == setup.sha256_file(
        runtime / "assets/animalpose_checkpoint.pth")
    assert receipt["inherited_source_bindings"]["default_runtime"]["sha256"]
    assert receipt["inherited_source_bindings"]["animalpose_dataset_metainfo"]["sha256"]
    assert (runtime / "dependencies.freeze").read_text(encoding="utf-8") == (
        "mmcv==2.1.0\ntorch==2.1.2\nmmdet==3.2.0\n")
    assert (root / "uv.lock").read_text(encoding="utf-8") == "existing lock\n"
    assert (root / ".venv/pyvenv.cfg").read_text(encoding="utf-8") == "home = /existing/python\n"
    assert all(env["UV_HTTP_RETRIES"] == "0" and env["UV_CONCURRENT_BUILDS"] == "1"
               for env in runner.environments)
    assert all(rss == 4 * 1024**3 and output == 8 * 1024**3
               for _, rss, output in runner.limits)
    assert all(seconds <= 1800 for seconds, _, _ in runner.limits)
    with pytest.raises(FileExistsError):
        setup.setup_components(str(Path("/unused") / "python3.11"), command_runner=runner)


def test_bad_constraints_stop_before_runtime_mutation(setup_context):
    root, runtime, runner_type = setup_context
    constraints = root / "configs/component_runtime.in"
    constraints.write_text("torch==2.0.0\n", encoding="utf-8")
    runner = runner_type()
    with pytest.raises(ValueError, match="constraints do not match"):
        setup.setup_components(str(Path("/unused") / "python3.11"), command_runner=runner)
    assert not runtime.exists()
    assert not (root / "outputs/m2/component_check/setup.json").exists()
    assert runner.commands == []


def test_first_command_failure_keeps_logs_and_prevents_retry(setup_context):
    root, runtime, runner_type = setup_context
    runner = runner_type(lambda command: "mmcv==2.1.0" in command)
    with pytest.raises(RuntimeError, match="original compile failure"):
        setup.setup_components(str(Path("/unused") / "python3.11"), command_runner=runner)
    receipt_path = root / "outputs/m2/component_check/setup.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED"
    assert receipt["failure_stage"] == "mmcv_build"
    assert receipt["error"]["message"] == "original compile failure"
    failed_step = receipt["steps"][-1]
    assert failed_step["status"] == "FAILED"
    assert Path(failed_step["stderr_log"]).read_text(encoding="utf-8") == "first native build failure\n"
    previous_calls = len(runner.commands)
    with pytest.raises(FileExistsError):
        setup.setup_components(str(Path("/unused") / "python3.11"), command_runner=runner)
    assert len(runner.commands) == previous_calls


def test_one_exact_constraint_path_repair_preserves_failure_and_spends_original_budget(setup_context):
    root, runtime, runner_type = setup_context
    prior, receipt_path, old_stderr = _record_first_space_path_failure(setup_context)
    old_failed_step = prior["steps"][-1].copy()
    runner = runner_type()

    repaired = setup.setup_components(str(root.parent / "bin/python3.11"),
                                      command_runner=runner, repair_constraint_path=True)

    repair = repaired["command_repair"]
    assert repaired["status"] == "QUALIFIED_SOFTWARE_ONLY"
    assert repair["original_status"] == "FAILED"
    assert repair["original_failure_stage"] == "core_packages"
    assert repair["original_error"]["message"] == prior["error"]["message"]
    assert repair["original_implementation_sha256"] == prior["implementation_sha256"]
    assert repair["repeated_venv_creation"] is False
    assert repair["candidate_versions_changed"] is False
    assert repaired["steps"][3] == old_failed_step
    assert Path(repaired["steps"][3]["stderr_log"]).read_text(encoding="utf-8").strip() == old_stderr.read_text(encoding="utf-8").strip()
    assert [step["stage"] for step in repaired["steps"]].count("venv") == 1
    assert repaired["steps"][4]["stage"] == "core_packages"
    first_remaining = runner.limits[0][0]
    assert 0 < first_remaining < 1790
    assert runner.commands[0][0].endswith("uv")
    assert runner.commands[0][1:3] == ["pip", "install"]
    assert len(runner.constraint_uris) == 3
    for constraint_uri in runner.constraint_uris:
        assert "%20" in constraint_uri
        constraint_path = Path(unquote(urlparse(constraint_uri).path))
        assert constraint_path == (root / "configs/component_runtime.in").resolve()
        assert constraint_path.read_text(encoding="utf-8").splitlines() == [
            f"{name}=={version}" for name, version in setup.CONSTRAINTS.items()
        ]
    assert json.loads(receipt_path.read_text(encoding="utf-8"))["command_repair"] == repair

    no_second_runner = runner_type()
    with pytest.raises(ValueError, match="exact first parser failure"):
        setup.setup_components(str(root.parent / "bin/python3.11"),
                               command_runner=no_second_runner, repair_constraint_path=True)
    assert no_second_runner.commands == []


@pytest.mark.parametrize("failure_stage,error_message", [
    ("mmcv_build", None),
    ("core_packages", "different parser failure"),
])
def test_repair_rejects_other_failed_steps_and_messages(setup_context, failure_stage, error_message):
    root, _, runner_type = setup_context
    _record_first_space_path_failure(setup_context, failure_stage=failure_stage,
                                     error_message=error_message)
    runner = runner_type()
    with pytest.raises(ValueError, match="exact first parser failure"):
        setup.setup_components(str(root.parent / "bin/python3.11"),
                               command_runner=runner, repair_constraint_path=True)
    assert runner.commands == []


def test_repair_is_blocked_when_original_setup_budget_is_exhausted(setup_context):
    root, _, runner_type = setup_context
    _record_first_space_path_failure(setup_context, age_seconds=1801)
    runner = runner_type()
    with pytest.raises(TimeoutError, match="original setup budget exhausted"):
        setup.setup_components(str(root.parent / "bin/python3.11"),
                               command_runner=runner, repair_constraint_path=True)
    assert runner.commands == []
