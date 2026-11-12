import builtins
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from pferi import auxiliary_execution as execution
from pferi import auxiliary_coordination as coordination
from pferi import auxiliary_training as auxiliary
from pferi.data.evidence import IMAGE_FACTOR_CLASSES


def _fake_nas(tmp_path, monkeypatch):
    monkeypatch.setattr(execution.platform, "system", lambda: "Linux")
    monkeypatch.setattr(auxiliary, "require_coordination_qualification", lambda *args: {"status": "TEST_SIMULATION_ONLY"})
    monkeypatch.setattr(coordination, "client_identity", lambda: {
        "client_id": hashlib.sha256(str(tmp_path).encode()).hexdigest(),
        "boot_id_sha256": "a" * 64, "hostname_sha256": "b" * 64,
        "pid_namespace_sha256": "c" * 64,
    })
    path = tmp_path / "nas"
    path.mkdir(parents=True, exist_ok=True)
    profile = {
        "status": "NAS_MOUNT_VERIFIED_FOR_THIS_SESSION",
        "path": str(path.resolve()),
        "mountpoint": str(path.resolve()),
        "filesystem_type": "nfs4",
        "mount_source_sha256": "a" * 64,
        "atomic_write_fsync_rename_readback": "PASSED",
        "restart_durability": "NOT_VERIFIED",
    }

    def verify(requested):
        resolved = Path(requested).resolve()
        assert resolved.is_relative_to(path.resolve())
        return profile

    monkeypatch.setattr(auxiliary, "verify_persistent_root", verify)
    monkeypatch.setattr(auxiliary, "persistent_mount_profile", lambda requested: {
        "status": profile["status"],
        "path": str(Path(requested).resolve()),
        "mountpoint": profile["mountpoint"],
        "filesystem_type": profile["filesystem_type"],
        "mount_source_sha256": profile["mount_source_sha256"],
    })
    return path


def _persistent_job(tmp_path, monkeypatch, root, config_path, *, name="job", status="PAUSED"):
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    storage = auxiliary.verify_persistent_root(persistent_root)
    plan = auxiliary.prepare_auxiliary(config_path, root=root)
    job_root = persistent_root / name
    logical_job = coordination.bind_logical_job(persistent_root, job_root, create=True)
    job_root.mkdir()
    (job_root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    approval_sha = auxiliary.create_approval(job_root, 7200, "2026-10-27T00:00:00Z")
    run = {
        "schema_version": auxiliary.RUN_SCHEMA,
        "pipeline_version": auxiliary.PIPELINE_VERSION,
        "logical_job": logical_job,
        "status": status,
        "stage": "PAUSED_AT_EPOCH_BOUNDARY",
        "created_at_utc": "2026-10-27T00:00:00Z",
        "config_sha256": plan["config_sha256"],
        "plan_sha256": auxiliary._plan_sha256(plan),
        "approval_sha256": approval_sha,
        "persistent_storage": storage,
        "current_attempt_id": None,
        "attempts": [],
        "completed_epoch": 0,
        "budget": None,
        "failure": None,
    }
    auxiliary._durable_write_json(job_root / "run.json", run)
    return persistent_root, job_root, plan, run


def _write_fixture(tmp_path, monkeypatch, *, all_first=False, unsafe_path=False, partial_mask=False):
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    legacy_root = root / "local_data/learning/legacy"
    legacy_root.mkdir(parents=True)
    image_root = legacy_root / "data/interim/czechlynx/expanded_125x4_review_images"
    image_root.mkdir(parents=True)
    unique_jpegs = []
    for index in range(6):
        path = tmp_path / f"image_{index}.jpg"
        Image.new("RGB", (8, 8), (index * 31 + 2, index * 23 + 3, index * 17 + 4)).save(path, format="JPEG")
        unique_jpegs.append(path.read_bytes())
    common = unique_jpegs[-1]
    records = []
    for index in range(500):
        record_id = f"p4_{index:03d}"
        relative = f"data/interim/czechlynx/expanded_125x4_review_images/{record_id}.jpg"
        image_bytes = unique_jpegs[index] if index < 6 else common
        image_path = legacy_root / relative
        image_path.write_bytes(image_bytes)
        targets = {
            field: classes[0] if all_first or index % 2 == 0 else classes[-1]
            for field, classes in IMAGE_FACTOR_CLASSES.items()
        }
        selected = index < 6
        changed = [] if selected else (["occlusion_level"] if index == 6 else [])
        target_mask = {field: selected for field in IMAGE_FACTOR_CLASSES}
        blocked_reasons = [] if selected else (["phase4_annotation_version_discrepancy"] if changed else [])
        if partial_mask and index == 0:
            targets["body_fraction_visible"] = ""
            target_mask["body_fraction_visible"] = False
            blocked_reasons.append("blank_target:body_fraction_visible")
        records.append({
            "expanded_image_id": record_id,
            "cohort": "phase4_original_500",
            "source_binding": {
                "status": "BOUND", "image_id": f"raw_{index}", "source": "snpa",
                "individual_id": f"identity_{index}" if selected else f"blocked_identity_{index}",
                "encounter_id": f"encounter_{index}", "file_available": True,
            },
            "source_annotation_status": "complete",
            "source_uncertainty_flag": "no",
            "targets": targets,
            "target_mask": target_mask,
            "input": {
                "path": "../../escape.jpg" if unsafe_path and index == 0 else relative,
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
                "condition": "ORIGINAL_PHASE4_PACKET_JPEG", "status": "VERIFIED_MATCH",
            },
            "phase4_version_changed_fields": changed,
            "blocked_reasons": blocked_reasons,
        })
    for index in range(500):
        targets = {
            field: ("partial" if field == "occlusion_level" and index % 2 else
                    "major" if field == "occlusion_level" else classes[0])
            for field, classes in IMAGE_FACTOR_CLASSES.items()
        }
        records.append({
            "expanded_image_id": f"p6_{index:03d}",
            "cohort": "phase6_unique_500",
            "source_binding": {
                "status": "BOUND", "image_id": f"raw_p6_{index}", "source": "snpa",
                "individual_id": f"identity_p6_{index}", "encounter_id": f"encounter_p6_{index}",
                "file_available": True,
            },
            "source_annotation_status": "complete", "source_uncertainty_flag": "no",
            "targets": targets, "target_mask": {field: False for field in IMAGE_FACTOR_CLASSES},
            "input": {"path": f"data/p6_{index}.jpg", "sha256": None,
                      "condition": "UNVERIFIED_PHASE6_REVIEW_IMAGE", "status": "MISSING"},
            "phase4_version_changed_fields": [], "blocked_reasons": ["phase6_input_condition_unverified"],
        })
    dataset_path = root / "local_data/learning/legacy_auxiliary.json"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = {
        "schema_version": "pferi.image_factor_supervision.1",
        "purpose": "ORIGINAL_TASK_AUXILIARY",
        "source_id": "legacy_candidate_supervision_resources_2026-10-19",
        "roles_assigned": False,
        "current_e_targets_derived": False,
        "records": records,
    }
    dataset_path.write_text(json.dumps(dataset, sort_keys=True), encoding="utf-8")
    dataset_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    monkeypatch.setattr(auxiliary, "DATASET_SHA256", dataset_sha)
    config = {
        "schema_version": "pferi.auxiliary_training_config.2",
        "dataset": "local_data/learning/legacy_auxiliary.json",
        "legacy_root": "local_data/learning/legacy",
        "expected_dataset_sha256": dataset_sha,
        "seed": 20261026,
        "validation_fraction": 0.2,
        "model": {
            "id": "facebook/dinov2-small", "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
            "input_size": 448, "hidden_size": 384, "num_hidden_layers": 12, "patch_size": 14,
        },
        "training": {"epochs": 20, "batch_size": 4, "learning_rate": 0.0001, "weight_decay": 0.01},
        "budget": {
            "max_seconds": 900, "cumulative_max_seconds": 7200,
            "checkpoint_guard_seconds": 60, "shutdown_guard_seconds": 10,
        },
        "expected_gpu_name": "NVIDIA A10",
    }
    import yaml

    config_path = root / "configs/auxiliary_training.yaml"
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    for relative in set(auxiliary.PACKAGE_FILES) | {"scripts/train_auxiliary.py"}:
        source = auxiliary.ROOT / relative
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    implementation_files = {relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
                            for relative in auxiliary.IMPLEMENTATION_FILES}
    (root / "manifest.json").write_text(json.dumps({
        "schema_version": auxiliary.PACKAGE_SCHEMA,
        "git_base_commit": "a" * 40,
        "files": implementation_files,
    }), encoding="utf-8")
    return root, config_path, dataset_path, legacy_root


def _predictions(plan, *, confident):
    predictions = []
    for record in plan["selected_records"]:
        if record["split"] != "validation":
            continue
        row = {
            "record_id": record["record_id"], "sha256": record["sha256"],
            "labels": {}, "masks": {}, "probabilities": {}, "log_probabilities": {},
        }
        for field, classes in plan["classes"].items():
            truth = record["targets"][field]
            probabilities = [1 / len(classes)] * len(classes)
            if confident:
                probabilities = [0.001 / (len(classes) - 1)] * len(classes)
                probabilities[classes.index(truth)] = 0.999
            row["labels"][field] = truth
            row["masks"][field] = True
            row["probabilities"][field] = probabilities
            row["log_probabilities"][field] = [__import__("math").log(value) for value in probabilities]
        predictions.append(row)
    return {"schema_version": "pferi.auxiliary_validation_predictions.1", "records": predictions}


def test_check_is_torch_free_and_identity_split_keeps_support_gaps(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    original_import = builtins.__import__

    def reject_models(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch.") or name == "transformers" or name.startswith("transformers."):
            raise AssertionError(f"metadata check imported {name}")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", reject_models)
        plan = auxiliary.prepare_auxiliary(config_path, root=root)
        summary = auxiliary.check_auxiliary(config_path, root=root)
    assert len(plan["selected_records"]) == 6
    assert plan["source_selection"]["validation_identity_count"] == 2
    assert summary["phase4_verified_image_count"] == 500
    assert summary["current_e_targets_derived"] is False
    assert summary["persistent_storage"]["status"] == "UNVERIFIED_NOT_REQUESTED"
    fit = {item["source_binding"]["individual_id"] for item in plan["selected_records"] if item["split"] == "fit"}
    validation = {item["source_binding"]["individual_id"] for item in plan["selected_records"] if item["split"] == "validation"}
    assert fit.isdisjoint(validation)
    fitting = [item for item in plan["selected_records"] if item["split"] == "fit"]
    held_out = [item for item in plan["selected_records"] if item["split"] == "validation"]
    assert {item["sha256"] for item in fitting}.isdisjoint(item["sha256"] for item in held_out)
    assert {(item["source_binding"]["source"], item["source_binding"]["encounter_id"]) for item in fitting}.isdisjoint(
        (item["source_binding"]["source"], item["source_binding"]["encounter_id"]) for item in held_out
    )
    assert plan == auxiliary.prepare_auxiliary(config_path, root=root)
    assert plan["class_support"]["pattern_visibility"]["medium"]["source_status"] == "SOURCE_UNSUPPORTED"
    assert any(support["validation_status"] == "ABSENT" for support in plan["class_support"]["occlusion_level"].values())


def test_partial_mask_preserves_raw_target_and_counts_only_observed_labels(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch, partial_mask=True)
    plan = auxiliary.prepare_auxiliary(config_path, root=root)
    field = "body_fraction_visible"
    selected = plan["selected_records"]
    assert len(selected) == 6
    masked = next(record for record in selected if record["record_id"] == "p4_000")
    assert masked["targets"][field] == ""
    assert masked["target_mask"][field] is False
    provenance = next(record for record in plan["all_record_provenance"] if record["record_id"] == "p4_000")
    assert provenance["targets"][field] == ""
    assert provenance["target_mask"][field] is False
    assert sum(plan["class_support"][field][label]["source_count"] for label in IMAGE_FACTOR_CLASSES[field]) == 5
    assert plan["class_support"][field][IMAGE_FACTOR_CLASSES[field][0]]["source_count"] == 2


def test_runtime_metadata_records_critical_package_versions(monkeypatch):
    versions = {
        "transformers": "4.57.1",
        "numpy": "2.1.3",
        "Pillow": "11.0.0",
        "PyYAML": "6.0.2",
        "safetensors": "0.4.5",
        "huggingface-hub": "0.27.0",
    }
    monkeypatch.setattr(auxiliary.platform, "python_version_tuple", lambda: ("3", "11", "11"))
    monkeypatch.setattr(auxiliary.platform, "python_version", lambda: "3.11.11")
    monkeypatch.setattr(auxiliary.importlib.metadata, "version", lambda name: versions[name])
    fake_torch = SimpleNamespace(
        __version__="2.8.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_properties=lambda index: SimpleNamespace(total_memory=24_000_000_000),
            get_device_name=lambda index: "NVIDIA A10",
            get_device_capability=lambda index: (8, 6),
            is_bf16_supported=lambda: True,
        ),
    )
    monkeypatch.setattr(
        auxiliary.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="550.90.07\n"),
    )
    metadata = auxiliary._device_metadata(fake_torch, "NVIDIA A10")
    assert metadata["package_versions"] == {name: versions[name] for name in versions if name != "transformers"}
    assert metadata["cuda_driver_versions"] == ["550.90.07"]


def test_job_directory_cannot_resolve_to_a_nested_non_nas_mount(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    project_root.mkdir()
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    nested_mount = persistent_root / "system-disk"
    nested_mount.mkdir()
    job_path = nested_mount / "job"
    monkeypatch.setattr(auxiliary, "persistent_mount_profile", lambda requested: {
        "path": str(Path(requested).resolve()),
        "mountpoint": str(nested_mount.resolve()),
        "filesystem_type": "ext4",
        "mount_source_sha256": "b" * 64,
    })
    with pytest.raises(RuntimeError, match="different mount"):
        auxiliary._validate_job_location(
            job_path, auxiliary.verify_persistent_root(persistent_root), project_root,
        )


def test_check_rejects_dataset_tampering_and_unsafe_input_path(tmp_path, monkeypatch):
    root, config_path, dataset_path, _ = _write_fixture(tmp_path, monkeypatch)
    with dataset_path.open("a", encoding="utf-8") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="SHA-256"):
        auxiliary.prepare_auxiliary(config_path, root=root)

    root, config_path, _, _ = _write_fixture(tmp_path / "unsafe", monkeypatch, unsafe_path=True)
    with pytest.raises(ValueError, match="unsafe source image path"):
        auxiliary.prepare_auxiliary(config_path, root=root)


def test_saved_report_compares_model_with_smoothed_fitted_prior_and_keeps_undefined_recall(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch, all_first=True)
    plan = auxiliary.prepare_auxiliary(config_path, root=root)
    better = auxiliary._report_from_predictions(plan, _predictions(plan, confident=True), "COMPLETED")
    worse = auxiliary._report_from_predictions(plan, _predictions(plan, confident=False), "COMPLETED")
    assert better["decision"] == "DESCRIPTIVE_IMPROVEMENT_ONLY"
    assert worse["decision"] == "NO_IMPROVEMENT_UNDER_FIXED_RUN"
    assert better["fields"]["pattern_visibility"]["classes"]["medium"]["validation_recall"] is None
    assert better["scope"].startswith("DEVELOPMENT_VALIDATION_ONLY")
    reordered_plan = {**plan, "classes": dict(reversed(list(plan["classes"].items())))}
    assert auxiliary._report_from_predictions(
        reordered_plan, _predictions(plan, confident=True), "COMPLETED",
    ) == better


def test_fixed_training_loop_updates_a_cpu_fake_and_calls_checkpoint_api(tmp_path):
    torch = pytest.importorskip("torch")
    from pferi.evidence import ImageFactorAuxiliaryEncoder, auxiliary_factor_loss, save_auxiliary_checkpoint
    from torch import nn

    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.ModuleList([nn.Linear(2, 2)])

    class FakeBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=2)
            self.encoder = FakeEncoder()
            self.layernorm = nn.LayerNorm(2)

        def forward(self, pixel_values):
            hidden = self.layernorm(self.encoder.layer[0](pixel_values))
            return SimpleNamespace(last_hidden_state=hidden[:, None, :])

    torch.manual_seed(8)
    model = ImageFactorAuxiliaryEncoder(FakeBackbone())
    before = model.heads["pattern_visibility"].weight.detach().clone()
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.01)
    images = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    labels = {field: torch.zeros(4, dtype=torch.int64) for field in IMAGE_FACTOR_CLASSES}
    masks = {field: torch.ones(4, dtype=torch.bool) for field in IMAGE_FACTOR_CLASSES}
    partially_masked_field = next(iter(IMAGE_FACTOR_CLASSES))
    labels[partially_masked_field][0] = -1
    masks[partially_masked_field][0] = False
    history = auxiliary._fit_fixed_epochs(
        model, optimizer, [0, 1, 2, 3], labels, masks,
        lambda indices: images[indices], auxiliary_factor_loss,
        epochs=2, batch_size=2, seed=3,
    )
    assert len(history) == 2 and history[-1] > 0
    assert not torch.equal(before, model.heads["pattern_visibility"].weight.detach())
    checkpoint = tmp_path / "checkpoint"
    metadata = save_auxiliary_checkpoint(model, checkpoint, {"id": "synthetic", "revision": "synthetic"})
    assert metadata["role"] == "AUXILIARY_ENCODER_NOT_COMPLETE_E"
    assert (checkpoint / "checkpoint.safetensors").is_file()
    assert (checkpoint / "checkpoint.json").is_file()


def test_resume_loop_continues_epoch_order_optimizer_and_loss_history(tmp_path):
    torch = pytest.importorskip("torch")
    from pferi.auxiliary_state import (
        find_training_checkpoint,
        restore_training_checkpoint,
        save_training_checkpoint,
    )
    from pferi.evidence import auxiliary_factor_loss
    from torch import nn

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = nn.ModuleDict({
                field: nn.Linear(2, len(classes))
                for field, classes in IMAGE_FACTOR_CLASSES.items()
            })

        def forward(self, pixel_values):
            return {field: head(pixel_values) for field, head in self.heads.items()}

    images = torch.tensor([[0.1, 0.2], [0.3, 0.7], [0.9, 0.4], [0.6, 0.8]])
    labels = {
        field: torch.tensor([0, 1 % len(classes), 0, 1 % len(classes)], dtype=torch.int64)
        for field, classes in IMAGE_FACTOR_CLASSES.items()
    }
    masks = {field: torch.ones(4, dtype=torch.bool) for field in IMAGE_FACTOR_CLASSES}
    bindings = {"schema_version": "tiny.resume.test.1", "protocol": "fixed"}
    seed = 39

    def build_model():
        torch.manual_seed(127)
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return model, optimizer, generator

    def initialize(checkpoint_root):
        model, optimizer, generator = build_model()
        save_training_checkpoint(
            checkpoint_root, model, optimizer, generator,
            completed_epoch=0, history=[], bindings=bindings, order_history=[],
        )
        return model, optimizer, generator

    def fit(model, optimizer, generator, checkpoint_root, *, start_epoch, history, orders, stop_after=None):
        def save_epoch(epoch, losses, order_history, _seconds):
            save_training_checkpoint(
                checkpoint_root, model, optimizer, generator,
                completed_epoch=epoch, history=losses, bindings=bindings,
                order_history=order_history,
            )

        return auxiliary._fit_fixed_epochs(
            model, optimizer, [0, 1, 2, 3], labels, masks,
            lambda indexes: images[indexes], auxiliary_factor_loss,
            epochs=20, batch_size=2, seed=seed, start_epoch=start_epoch,
            history=history, order_history=orders, shuffle_generator=generator,
            checkpoint_callback=save_epoch,
            can_start_epoch=(lambda epoch: epoch <= stop_after) if stop_after is not None else None,
        )

    uninterrupted_root = tmp_path / "uninterrupted"
    uninterrupted_root.mkdir()
    whole_model, whole_optimizer, whole_generator = initialize(uninterrupted_root)
    whole_history = fit(
        whole_model, whole_optimizer, whole_generator, uninterrupted_root,
        start_epoch=0, history=[], orders=[],
    )
    whole_checkpoint = find_training_checkpoint(uninterrupted_root, expected_bindings=bindings)
    whole_state = restore_training_checkpoint(
        whole_checkpoint["checkpoint_path"], whole_model, whole_optimizer, whole_generator,
        expected_bindings=bindings,
    )

    resumed_root = tmp_path / "resumed"
    resumed_root.mkdir()
    first_model, first_optimizer, first_generator = initialize(resumed_root)
    first_history = fit(
        first_model, first_optimizer, first_generator, resumed_root,
        start_epoch=0, history=[], orders=[], stop_after=7,
    )
    assert len(first_history) == 7

    resumed_model, resumed_optimizer, resumed_generator = build_model()
    checkpoint = find_training_checkpoint(resumed_root, expected_bindings=bindings)
    restored = restore_training_checkpoint(
        checkpoint["checkpoint_path"], resumed_model, resumed_optimizer, resumed_generator,
        expected_bindings=bindings,
    )
    resumed_history = fit(
        resumed_model, resumed_optimizer, resumed_generator, resumed_root,
        start_epoch=restored["completed_epoch"], history=restored["history"],
        orders=restored["order_history"],
    )
    resumed_checkpoint = find_training_checkpoint(resumed_root, expected_bindings=bindings)
    resumed_state = restore_training_checkpoint(
        resumed_checkpoint["checkpoint_path"], resumed_model, resumed_optimizer, resumed_generator,
        expected_bindings=bindings,
    )

    assert len(resumed_history) == 20
    assert resumed_history == whole_history == resumed_state["history"] == whole_state["history"]
    assert resumed_state["order_history"] == whole_state["order_history"]
    assert resumed_generator.get_state().equal(whole_generator.get_state())
    assert all(torch.equal(left, right) for left, right in zip(resumed_model.parameters(), whole_model.parameters()))
    resumed_optimizer_state = resumed_optimizer.state_dict()
    whole_optimizer_state = whole_optimizer.state_dict()
    for parameter_id, slots in whole_optimizer_state["state"].items():
        assert all(torch.equal(value, resumed_optimizer_state["state"][parameter_id][key])
                   for key, value in slots.items())


@pytest.mark.parametrize("report_failure", [False, True])
def test_cpu_fake_worker_completes_twenty_epochs_and_parent_validates_saved_state(tmp_path, monkeypatch, report_failure):
    torch = pytest.importorskip("torch")
    from torch import nn

    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch, all_first=True)
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    original_device = torch.device
    monkeypatch.setattr(
        torch, "device",
        lambda *args, **kwargs: original_device("cpu") if args and args[0] == "cuda"
        else original_device(*args, **kwargs),
    )
    for name, function in {
        "manual_seed_all": lambda *args, **kwargs: None,
        "reset_peak_memory_stats": lambda *args, **kwargs: None,
        "synchronize": lambda *args, **kwargs: None,
        "max_memory_allocated": lambda *args, **kwargs: 0,
        "max_memory_reserved": lambda *args, **kwargs: 0,
    }.items():
        monkeypatch.setattr(torch.cuda, name, function)

    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.ModuleList([nn.Identity() for _ in range(11)] + [nn.Linear(384, 384)])

    class FakeBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=384, num_hidden_layers=12, patch_size=14)
            self.projection = nn.Linear(3, 384)
            self.encoder = FakeEncoder()
            self.layernorm = nn.LayerNorm(384)

        def forward(self, pixel_values):
            features = self.projection(pixel_values.mean(dim=(2, 3)))
            for layer in self.encoder.layer:
                features = layer(features)
            return SimpleNamespace(last_hidden_state=self.layernorm(features).unsqueeze(1))

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            assert args == ("facebook/dinov2-small",)
            assert kwargs == {
                "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
                "use_safetensors": True,
                "trust_remote_code": False,
                "attn_implementation": "eager",
            }
            return FakeBackbone()

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModel = FakeAutoModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    device_metadata = {
        "python_version": "3.11.11", "torch_version": "2.8.0",
        "transformers_version": "4.57.1", "package_versions": {},
        "cuda_runtime_version": "synthetic", "cuda_driver_versions": ["synthetic"],
        "gpu_name": "NVIDIA A10", "gpu_device_index": 0,
        "gpu_total_memory_bytes": 24_000_000_000,
        "gpu_compute_capability": [8, 6], "bf16_supported": True,
    }
    monkeypatch.setattr(auxiliary, "_device_metadata", lambda *args: device_metadata)

    def run_worker(command, attempt_path, timeout, *, root, ownership):
        assert timeout > 0 and isinstance(ownership.lock_fd, int)
        with monkeypatch.context() as worker_context:
            worker_context.setenv("PFERI_AUXILIARY_OWNER_TOKEN", command[-1])
            auxiliary._worker_entry(
                Path(command[3]), attempt_path, Path(command[6]), time.monotonic() + 10_000,
            )
        return {"exit_code": 0, "timed_out": False}

    monkeypatch.setattr(auxiliary, "_run_worker_process", run_worker)
    output = persistent_root / "synthetic-complete"
    if report_failure:
        with monkeypatch.context() as report_context:
            def fail_report(*args, **kwargs):
                raise RuntimeError("injected final report generation failure")

            report_context.setattr(auxiliary, "_report_from_predictions", fail_report)
            with pytest.raises(RuntimeError, match="final report generation failure"):
                auxiliary.run_auxiliary(
                    config_path, output, persistent_root=persistent_root, max_seconds=80, root=root,
                )
        failed = json.loads((output / "run.json").read_text())
        assert failed["status"] == "FAILED" and failed["completed_epoch"] == 20
        assert failed["report_path"] is None
        state_path = output / "checkpoints/epoch_0020/state.pt"
        committed_sha = hashlib.sha256(state_path.read_bytes()).hexdigest()
        owner = coordination.ownership_status(output)["owner_record"]
        evidence = tmp_path / "simulated-external-fencing.json"
        evidence.write_text(json.dumps({
            "expected_owner_token": owner["token"], "job_root": str(output.resolve()),
            "client_identity": owner["client_identity"], "operator": "synthetic-test-only",
            "platform_fencing_reference": "simulated-not-real-platform-proof",
            "io_quiescence_reference": "synchronous-test-worker-has-returned",
            "all_prior_writers_fenced": True, "pending_io_quiescent": True,
        }))
        recovered = coordination.recover_ownership(output, evidence, owner["token"])
        assert recovered["status"] == "RECOVERED_BY_OPERATOR_ATTESTATION_NOT_PLATFORM_VERIFIED"
        attestation = json.loads((Path(recovered["archive_path"]) / "recovery_evidence.json").read_text())
        assert attestation["attestation_status"] == "OPERATOR_ATTESTATION_NOT_PLATFORM_VERIFIED"
        fit = auxiliary._fit_fixed_epochs

        def finalization_only(*args, **kwargs):
            assert kwargs["start_epoch"] == kwargs["epochs"] == 20
            return fit(*args, **kwargs)

        monkeypatch.setattr(auxiliary, "_fit_fixed_epochs", finalization_only)
        report = auxiliary.resume_auxiliary(
            output, persistent_root=persistent_root, max_seconds=80, config_path=config_path, root=root,
        )
        assert hashlib.sha256(state_path.read_bytes()).hexdigest() == committed_sha
        assert not (output / "attempts/attempt_0001/report.json").exists()
    else:
        report = auxiliary.run_auxiliary(
            config_path, output, persistent_root=persistent_root, max_seconds=80, root=root,
        )
    attempt = output / ("attempts/attempt_0002" if report_failure else "attempts/attempt_0001")
    curves = json.loads((attempt / "training_curves.json").read_text(encoding="utf-8"))
    from pferi.auxiliary_state import inspect_training_checkpoint

    state = inspect_training_checkpoint(output / "checkpoints/epoch_0020")
    assert curves["epochs"] == list(range(1, 21))
    assert len(curves["training_loss"]) == len(curves["epoch_order_sha256"]) == 20
    assert auxiliary._canonical_sha256(curves["epoch_order_sha256"]) == state["order_history_sha256"]
    assert report["status"] == "COMPLETED"
    assert auxiliary.regenerate_report(output) == report
    offline = tmp_path / "offline-result"
    shutil.copytree(output, offline)
    assert auxiliary.regenerate_report(offline) == report
    with pytest.raises(ValueError, match="child"):
        auxiliary.resume_auxiliary(offline, persistent_root=persistent_root, max_seconds=80, config_path=config_path, root=root)

    run_path = output / "run.json"
    original_run = run_path.read_bytes()
    run = json.loads(original_run)
    run["budget_violation"] = {"observed_overrun_seconds": 1}
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="approved budget"):
        auxiliary.regenerate_report(output)
    run = json.loads(original_run)
    run["attempts"][0]["observed_elapsed_seconds"] = 7201
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="approved budget"):
        auxiliary.regenerate_report(output)
    run_path.write_bytes(original_run)

    delta = attempt / "checkpoint/checkpoint.safetensors"
    original_delta = delta.read_bytes()
    delta.unlink()
    with pytest.raises(ValueError, match="artifact changed or is missing"):
        auxiliary.regenerate_report(output)
    delta.write_bytes(original_delta)
    payload = output / "checkpoints/epoch_0020/state.pt"
    original_payload = payload.read_bytes()
    payload.write_bytes(b"interrupted final checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        auxiliary.regenerate_report(output)
    payload.write_bytes(original_payload)
    assert auxiliary.regenerate_report(output) == report


def test_parent_preserves_worker_failure_and_timeout_logs(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    failure = persistent_root / "jobs/failed-run"
    monkeypatch.setattr(auxiliary, "_worker_command", lambda job, attempt, deadline, root, **kwargs: [
        sys.executable, "-c", "import sys; print('worker stdout'); print('worker stderr', file=sys.stderr); sys.exit(7)",
    ])
    with pytest.raises(RuntimeError, match="exited with status 7"):
        auxiliary.run_auxiliary(
            config_path, failure, persistent_root=persistent_root, max_seconds=80, root=root,
        )
    failed_run = json.loads((failure / "run.json").read_text())
    assert failed_run["status"] == "FAILED" and failed_run["process_exit_code"] == 7
    attempt = failure / "attempts/attempt_0001"
    assert "worker stdout" in (attempt / "stdout.log").read_text()
    assert "worker stderr" in (attempt / "stderr.log").read_text()
    assert failed_run["attempts"][0]["artifacts"]["stdout.log"] == hashlib.sha256((attempt / "stdout.log").read_bytes()).hexdigest()

    persistent_root = _fake_nas(tmp_path / "separate-job", monkeypatch)
    timeout = persistent_root / "jobs/timed-out-run"

    def fake_timeout(command, attempt_path, wait_seconds, *, root, ownership):
        (attempt_path / "stdout.log").write_text("started", encoding="utf-8")
        (attempt_path / "stderr.log").write_text("", encoding="utf-8")
        return {"exit_code": -15, "timed_out": True}

    monkeypatch.setattr(auxiliary, "_run_worker_process", fake_timeout)
    timeout_run_result = auxiliary.run_auxiliary(
        config_path, timeout, persistent_root=persistent_root, max_seconds=80, root=root,
    )
    timeout_run = json.loads((timeout / "run.json").read_text())
    assert timeout_run["status"] == "PAUSED"
    assert timeout_run["failure"]["type"] == "SessionDeadlineExpired"
    assert timeout_run["process_exit_code"] == -15
    assert timeout_run_result["status"] == "PAUSED"
    assert "started" in ((timeout / "attempts/attempt_0001/stdout.log").read_text())


@pytest.mark.parametrize("overrun_stage", ["termination", "finalization"])
def test_session_overrun_is_recorded_and_blocks_future_grants(tmp_path, monkeypatch, overrun_stage):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    output = persistent_root / f"overrun-{overrun_stage}"
    now = [1000.0]
    monkeypatch.setattr(auxiliary.time, "monotonic", lambda: now[0])

    def fake_worker(command, attempt_path, timeout, *, root, ownership):
        (attempt_path / "stdout.log").write_text("worker started", encoding="utf-8")
        (attempt_path / "stderr.log").write_text("", encoding="utf-8")
        if overrun_stage == "termination":
            now[0] = 1081.0
            return {"exit_code": -9, "timed_out": True}
        progress = json.loads((attempt_path / "progress.json").read_text(encoding="utf-8"))
        progress.update(status="PAUSED", stage="PAUSED_AT_EPOCH_BOUNDARY", completed_epoch=0)
        (attempt_path / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
        return {"exit_code": 0, "timed_out": False}

    monkeypatch.setattr(auxiliary, "_worker_command", lambda *args, **kwargs: ["synthetic-worker"])
    monkeypatch.setattr(auxiliary, "_run_worker_process", fake_worker)
    if overrun_stage == "finalization":
        def delayed_hashes(*args, **kwargs):
            now[0] = 1081.0
            return {}

        monkeypatch.setattr(auxiliary, "_artifacts", delayed_hashes)

    with pytest.raises(RuntimeError, match="exceeded --max-seconds"):
        auxiliary.run_auxiliary(
            config_path, output, persistent_root=persistent_root, max_seconds=80, root=root,
        )
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "BUDGET_VIOLATION"
    assert run["budget_violation"]["observed_overrun_seconds"] == pytest.approx(1.0)
    assert run["budget_violation"]["limit"].startswith("PROGRAM_CONTROLLED_WALL_TIME")
    assert run["budget"]["charged_seconds"] >= 81
    assert run["attempts"][0]["artifacts"] == {}
    with pytest.raises(RuntimeError, match="exceeded its accepted session budget"):
        auxiliary.resume_auxiliary(
            output, persistent_root=persistent_root, max_seconds=80,
            config_path=config_path, root=root,
        )


def test_parent_interrupt_stops_worker_and_records_partial_run(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root = _fake_nas(tmp_path, monkeypatch)

    class InterruptedProcess:
        pid = 12345

        def __init__(self):
            self.wait_calls = 0
            self.exit_code = None
            self.terminated = False

        def poll(self):
            return self.exit_code

        @property
        def returncode(self):
            return self.exit_code

        def terminate(self):
            self.terminated = True
            self.exit_code = -15

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise KeyboardInterrupt
            return self.exit_code

        def kill(self):
            self.exit_code = -9

    process = InterruptedProcess()
    monkeypatch.setattr(auxiliary, "_git_base_commit", lambda root, hashes: "a" * 40)
    monkeypatch.setattr(auxiliary, "_worker_command", lambda job, attempt, deadline, root, **kwargs: ["synthetic-worker"])
    monkeypatch.setattr(auxiliary.subprocess, "Popen", lambda *args, **kwargs: process)
    output = persistent_root / "interrupted-run"
    with pytest.raises(KeyboardInterrupt):
        auxiliary.run_auxiliary(
            config_path, output, persistent_root=persistent_root, max_seconds=80, root=root,
        )
    run = json.loads((output / "run.json").read_text())
    assert process.terminated
    assert run["status"] == "PAUSED"
    assert run["process_exit_code"] == -15
    assert run["failure"]["type"] == "KeyboardInterrupt"
    assert (output / "attempts/attempt_0001/stdout.log").is_file()
    assert (output / "attempts/attempt_0001/stderr.log").is_file()


def test_manual_resume_creates_a_new_attempt_without_rewriting_the_old_one(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    job_root = persistent_root / "resume-job"

    def pause_command(job, attempt, deadline, source_root, **kwargs):
        code = (
            "import json,sys; path=sys.argv[1]; "
            "data=json.load(open(path,encoding='utf-8')); "
            "data.update(status='PAUSED',stage='PAUSED_AT_EPOCH_BOUNDARY',completed_epoch=0); "
            "open(path,'w',encoding='utf-8').write(json.dumps(data))"
        )
        return [sys.executable, "-c", code, str(attempt / "progress.json")]

    monkeypatch.setattr(auxiliary, "_worker_command", pause_command)
    first = auxiliary.run_auxiliary(
        config_path, job_root, persistent_root=persistent_root, max_seconds=80, root=root,
    )
    first_stdout = (job_root / "attempts/attempt_0001/stdout.log").read_bytes()
    first_result = (job_root / "attempts/attempt_0001/result.json").read_bytes()
    assert first["status"] == "PAUSED"

    second = auxiliary.resume_auxiliary(
        job_root, persistent_root=persistent_root, max_seconds=80,
        config_path=config_path, root=root,
    )
    run = json.loads((job_root / "run.json").read_text())
    assert second["status"] == "PAUSED"
    assert [item["attempt_id"] for item in run["attempts"]] == ["attempt_0001", "attempt_0002"]
    assert (job_root / "attempts/attempt_0001/stdout.log").read_bytes() == first_stdout
    assert (job_root / "attempts/attempt_0001/result.json").read_bytes() == first_result
    assert auxiliary.status_auxiliary(job_root)["current_attempt_id"] == "attempt_0002"
    assert auxiliary.regenerate_report(job_root)["decision"] == "INCOMPLETE_RUN"


def test_resume_rejects_completed_legacy_and_changed_plan_before_worker(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root, completed, _, completed_run = _persistent_job(
        tmp_path, monkeypatch, root, config_path, name="completed", status="COMPLETED",
    )
    auxiliary._durable_write_json(completed / "run.json", completed_run)
    monkeypatch.setattr(auxiliary, "_worker_command", lambda *args: pytest.fail("completed run spawned a worker"))
    with pytest.raises(RuntimeError, match="completed all 20 epochs"):
        auxiliary.resume_auxiliary(
            completed, persistent_root=persistent_root, max_seconds=80, config_path=config_path, root=root,
        )

    legacy = persistent_root / "legacy"
    legacy.mkdir()
    (legacy / "run.json").write_text(json.dumps({
        "schema_version": auxiliary.LEGACY_RUN_SCHEMA, "status": "INCOMPLETE",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="no optimizer or RNG checkpoint state"):
        auxiliary.resume_auxiliary(
            legacy, persistent_root=persistent_root, max_seconds=80, config_path=config_path, root=root,
        )

    _, changed, plan, run = _persistent_job(
        tmp_path / "changed", monkeypatch, root, config_path, name="job", status="PAUSED",
    )
    plan["source_selection"]["fit_count"] += 1
    (changed / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="persistent auxiliary plan changed"):
        auxiliary.resume_auxiliary(
            changed, persistent_root=changed.parent, max_seconds=80, config_path=config_path, root=root,
        )


def test_resume_checkpoint_must_preserve_run_and_durable_progress_epochs(tmp_path):
    job_root = tmp_path / "job"
    job_root.mkdir()
    run = {"completed_epoch": 2, "latest_checkpoint": {
        "completed_epoch": 2, "manifest_sha256": "a" * 64,
    }}
    with pytest.raises(ValueError, match="checkpoint tree is missing"):
        auxiliary._validate_resume_checkpoint_state(job_root, run, None, None)

    run = {"completed_epoch": 0}
    attempt = job_root / "attempts/attempt_0001"
    attempt.mkdir(parents=True)
    checkpoint_path = job_root / "checkpoints/epoch_0005"
    (attempt / "progress.json").write_text(json.dumps({
        "schema_version": execution.EXECUTION_SCHEMA,
        "attempt_id": "attempt_0001",
        "completed_epoch": 5,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_manifest_sha256": "b" * 64,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="regressed to epoch 3; durable records require epoch 5"):
        auxiliary._validate_resume_checkpoint_state(
            job_root, run, {"completed_epoch": 3, "manifest_sha256": "c" * 64}, None,
        )

    ahead = {"completed_epoch": 1, "manifest_sha256": "d" * 64}
    ahead_root = tmp_path / "ahead"
    ahead_root.mkdir()
    assert auxiliary._validate_resume_checkpoint_state(
        ahead_root, {"completed_epoch": 0}, ahead, None,
    ) == ahead

    progress_path = attempt / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress.pop("checkpoint_path")
    progress.pop("checkpoint_manifest_sha256")
    progress_path.write_text(json.dumps(progress), encoding="utf-8")
    with pytest.raises(ValueError, match="without its checkpoint reference"):
        auxiliary._validate_resume_checkpoint_state(
            job_root, {"completed_epoch": 0},
            {"completed_epoch": 5, "manifest_sha256": "c" * 64}, None,
        )


@pytest.mark.parametrize("completed_epoch", [0, 20])
def test_restored_checkpoint_progress_keeps_valid_reference_for_resume(
    tmp_path, monkeypatch, completed_epoch,
):
    job_root = tmp_path / "job"
    attempt = job_root / "attempts/attempt_0001"
    attempt.mkdir(parents=True)
    checkpoint_path = job_root / "checkpoints" / f"epoch_{completed_epoch:04d}"
    checkpoint_sha = "a" * 64
    auxiliary._durable_write_json(attempt / "progress.json", {
        "schema_version": execution.EXECUTION_SCHEMA,
        "attempt_id": "attempt_0001",
        "status": "PAUSED",
        "stage": "CHECKPOINT_RESTORED",
        "completed_epoch": completed_epoch,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_manifest_sha256": checkpoint_sha,
    })
    monkeypatch.setattr(
        "pferi.auxiliary_state.inspect_training_checkpoint",
        lambda path, expected_bindings=None: {
            "completed_epoch": completed_epoch,
            "manifest_sha256": checkpoint_sha,
        },
    )
    checkpoint = {
        "completed_epoch": completed_epoch,
        "checkpoint_path": str(checkpoint_path),
        "manifest_sha256": checkpoint_sha,
    }
    assert auxiliary._validate_resume_checkpoint_state(
        job_root, {"completed_epoch": 0}, checkpoint, None,
    ) == checkpoint


def test_resume_rejects_corrupt_published_checkpoint_without_worker(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from torch import nn

    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root, job_root, plan, run = _persistent_job(
        tmp_path, monkeypatch, root, config_path, name="corrupt-checkpoint",
    )
    bindings = auxiliary._training_bindings(plan, {"profile": "synthetic"}, "b" * 64)
    auxiliary._durable_write_json(job_root / "bindings.json", bindings, exclusive=True)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2))

    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    generator = torch.Generator(device="cpu").manual_seed(3)
    from pferi.auxiliary_state import save_training_checkpoint

    saved = save_training_checkpoint(
        job_root / "checkpoints", model, optimizer, generator,
        completed_epoch=0, history=[], bindings=bindings, order_history=[],
    )
    Path(saved["checkpoint_path"], "state.pt").write_bytes(b"corrupt")
    monkeypatch.setattr(auxiliary, "_worker_command", lambda *args: pytest.fail("corrupt checkpoint spawned a worker"))
    with pytest.raises(ValueError, match="payload SHA-256 does not match"):
        auxiliary.resume_auxiliary(
            job_root, persistent_root=persistent_root, max_seconds=80, config_path=config_path, root=root,
        )


def test_cumulative_budget_exhaustion_prevents_resume_worker_start(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root, job_root, _, _ = _persistent_job(
        tmp_path, monkeypatch, root, config_path, name="budget-exhausted",
    )
    for index in range(8):
        execution.reserve_attempt(
            job_root, 900, cumulative_cap_seconds=7200, maximum_session_seconds=900,
            started_at_utc=f"2026-10-27T00:{index:02d}:00Z",
        )
    monkeypatch.setattr(auxiliary, "_worker_command", lambda *args: pytest.fail("exhausted budget spawned a worker"))
    with pytest.raises(execution.BudgetExhausted, match="cumulative auxiliary training budget is exhausted"):
        auxiliary.resume_auxiliary(
            job_root, persistent_root=persistent_root, max_seconds=80, config_path=config_path, root=root,
        )
    assert len(list((job_root / "attempts").glob("attempt_[0-9][0-9][0-9][0-9]"))) == 8
    assert auxiliary.status_auxiliary(job_root)["budget"]["remaining_seconds"] == 0


def test_hard_deadline_is_armed_before_worker_runtime_import(tmp_path):
    worker_root = tmp_path / "worker"
    package = worker_root / "src/pferi"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    marker = tmp_path / "worker-entered"
    (package / "auxiliary_training.py").write_text(
        "import time\ntime.sleep(1)\n"
        f"def _worker_entry(*args): open({str(marker)!r}, 'w').write('entered')\n",
        encoding="utf-8",
    )
    command = auxiliary._worker_command(
        tmp_path / "missing-job", tmp_path / "missing-attempt",
        time.monotonic() + 0.05, worker_root,
    )
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "session hard deadline reached" in result.stderr
    assert not marker.exists()


def test_worker_import_path_and_project_data_root_are_distinct(tmp_path):
    worker_root = tmp_path / "worker-project"
    package = worker_root / "src/pferi"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    capture = tmp_path / "worker-arguments.json"
    (package / "auxiliary_training.py").write_text(
        "import json,sys\n"
        "def _worker_entry(job, attempt, project_root, deadline):\n"
        f" open({str(capture)!r}, 'w', encoding='utf-8').write(json.dumps({{'job':job,'attempt':attempt,'project_root':project_root,'deadline':deadline}}))\n",
        encoding="utf-8",
    )
    command = auxiliary._worker_command(
        tmp_path / "job", tmp_path / "attempt", time.monotonic() + 30, worker_root,
    )
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    arguments = json.loads(capture.read_text(encoding="utf-8"))
    assert arguments["project_root"] == str(worker_root.resolve())
    assert arguments["job"] == str((tmp_path / "job").resolve())


def test_worker_runtime_error_keeps_the_checking_runtime_stage(tmp_path, monkeypatch):
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    auxiliary._durable_write_json(attempt / "progress.json", {
        "schema_version": "pferi.auxiliary_execution.1",
        "attempt_id": "attempt_0001",
        "status": "RUNNING",
        "stage": "CHECKING_RUNTIME",
        "completed_epoch": 0,
    })
    monkeypatch.setattr(auxiliary, "verify_ownership", lambda *args: None)

    def fail_worker(*args):
        raise RuntimeError("unsupported runtime profile")

    monkeypatch.setattr(auxiliary, "_worker", fail_worker)
    with pytest.raises(RuntimeError, match="unsupported runtime profile"):
        auxiliary._worker_entry(tmp_path / "job", attempt, tmp_path / "project", time.monotonic() + 1)
    progress = json.loads((attempt / "progress.json").read_text())
    assert progress["status"] == "FAILED"
    assert progress["stage"] == "CHECKING_RUNTIME"
    assert progress["failure"]["type"] == "RuntimeError"


def test_export_includes_every_attempt_checkpoint_and_hashes_files(tmp_path, monkeypatch):
    nas = _fake_nas(tmp_path, monkeypatch)
    job_root = nas / "job"
    logical_job = coordination.bind_logical_job(nas, job_root, create=True)
    job_root.mkdir()
    (job_root / "run.json").write_text(json.dumps({
        "schema_version": auxiliary.RUN_SCHEMA, "status": "PAUSED", "attempts": [],
        "persistent_storage": auxiliary.verify_persistent_root(nas), "logical_job": logical_job,
    }), encoding="utf-8")
    (job_root / "execution.lock").write_text("lock file is excluded", encoding="utf-8")
    (job_root / "attempts/attempt_0001").mkdir(parents=True)
    (job_root / "attempts/attempt_0001/grant.json").write_text("{}", encoding="utf-8")
    (job_root / "attempts/attempt_0001/stdout.log").write_text("first session", encoding="utf-8")
    state = job_root / "checkpoints/epoch_0007/state.pt"
    state.parent.mkdir(parents=True)
    state.write_bytes(b"synthetic full state")
    output = tmp_path / "results.zip"
    result = auxiliary.export_auxiliary_results(job_root, output)
    assert result["checkpoint_state_count"] == 1
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert "execution.lock" not in names
        assert "attempts/attempt_0001/grant.json" in names
        assert "attempts/attempt_0001/stdout.log" in names
        assert "checkpoints/epoch_0007/state.pt" in names
        manifest = json.loads(archive.read("export_manifest.json"))
        assert set(manifest["files"]) == names - {"export_manifest.json"}
        assert all(hashlib.sha256(archive.read(name)).hexdigest() == digest
                   for name, digest in manifest["files"].items())
    with pytest.raises(FileExistsError):
        auxiliary.export_auxiliary_results(job_root, output)


def test_export_refuses_a_job_with_an_active_writer(tmp_path, monkeypatch):
    nas = _fake_nas(tmp_path, monkeypatch)
    job_root = nas / "job"
    logical_job = coordination.bind_logical_job(nas, job_root, create=True)
    job_root.mkdir()
    (job_root / "run.json").write_text(json.dumps({
        "schema_version": auxiliary.RUN_SCHEMA, "status": "PAUSED", "attempts": [],
        "persistent_storage": auxiliary.verify_persistent_root(nas), "logical_job": logical_job,
    }))
    with coordination.coordinated_job(job_root):
        with pytest.raises(RuntimeError):
            auxiliary.export_auxiliary_results(job_root, tmp_path / "snapshot.zip")
    assert not (tmp_path / "snapshot.zip").exists()


def test_existing_output_is_never_claimed(tmp_path, monkeypatch):
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    output = persistent_root / "existing"
    output.mkdir()
    (output / "keep.txt").write_text("preserve")
    monkeypatch.setattr(auxiliary, "_prepare_auxiliary", lambda *args, **kwargs: pytest.fail("prepared before claim check"))
    with pytest.raises(FileExistsError):
        auxiliary.run_auxiliary(
            Path("missing"), output, persistent_root=persistent_root, max_seconds=80,
        )
    assert (output / "keep.txt").read_text() == "preserve"


def test_preflight_failure_is_preserved_as_a_failed_first_run(tmp_path, monkeypatch):
    root, config_path, dataset_path, _ = _write_fixture(tmp_path, monkeypatch)
    persistent_root = _fake_nas(tmp_path, monkeypatch)
    synced_directories = []
    fsync_directory = auxiliary.fsync_directory

    def record_directory_sync(path):
        synced_directories.append(Path(path))
        fsync_directory(Path(path))

    monkeypatch.setattr(auxiliary, "fsync_directory", record_directory_sync)
    with dataset_path.open("a", encoding="utf-8") as handle:
        handle.write(" ")
    output = persistent_root / "failed-preflight"
    with pytest.raises(ValueError, match="SHA-256"):
        auxiliary.run_auxiliary(
            config_path, output, persistent_root=persistent_root, max_seconds=80, root=root,
        )
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "FAILED"
    assert run["stage"] == "PREPARING"
    assert run["failure"]["type"] == "ValueError"
    assert run["finished_at_utc"]
    assert persistent_root in synced_directories
    assert output.parent in synced_directories
    assert not (output / "plan.json").exists()
    report = auxiliary.regenerate_report(output)
    assert report["decision"] == "INCOMPLETE_RUN" and report["metrics"] is None


def test_package_git_commit_wins_over_an_unrelated_enclosing_repository(tmp_path):
    outer = tmp_path / "outer"
    outer.mkdir()
    subprocess.run(["git", "init", "-q", str(outer)], check=True)
    subprocess.run(["git", "-C", str(outer), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(outer), "config", "user.email", "test@example.invalid"], check=True)
    (outer / "source.txt").write_text("outer repository")
    subprocess.run(["git", "-C", str(outer), "add", "source.txt"], check=True)
    subprocess.run(["git", "-C", str(outer), "commit", "-q", "-m", "outer"], check=True)

    bundle = outer / "bundle"
    bundle.mkdir()
    for relative in auxiliary.IMPLEMENTATION_FILES:
        path = bundle / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    hashes = {relative: hashlib.sha256((bundle / relative).read_bytes()).hexdigest()
              for relative in auxiliary.IMPLEMENTATION_FILES}
    package_commit = "b" * 40
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": auxiliary.PACKAGE_SCHEMA,
        "git_base_commit": package_commit,
        "files": hashes,
    }), encoding="utf-8")
    assert auxiliary._git_base_commit(bundle, hashes) == package_commit
    with pytest.raises(ValueError, match="could not bind"):
        auxiliary._git_base_commit(bundle / "src", hashes)


def test_modelscope_package_contains_only_bound_sources_and_hashes_every_file(tmp_path, monkeypatch):
    root, config_path, dataset_path, _ = _write_fixture(tmp_path, monkeypatch)
    output = tmp_path / "package.zip"
    original_import = builtins.__import__

    def reject_models(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch.") or name == "transformers" or name.startswith("transformers."):
            raise AssertionError(f"package creation imported {name}")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", reject_models)
        result = auxiliary.package_modelscope(output, config_path, root=root)
    assert result["phase4_image_count"] == 500
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        assert names == set(manifest["files"]) | {"manifest.json"}
        for path, digest in manifest["files"].items():
            assert hashlib.sha256(archive.read(path)).hexdigest() == digest
        assert hashlib.sha256(archive.read("local_data/learning/legacy_auxiliary.json")).hexdigest() == hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        images = [name for name in names if name.startswith("local_data/learning/legacy/data/interim/")]
        assert len(images) == 500
        assert not any(name.endswith((".safetensors", ".pt", ".pth")) for name in names)
        assert "scripts/inspect_resources.py" in names
    with pytest.raises(FileExistsError):
        auxiliary.package_modelscope(output, config_path, root=root)


def test_package_publish_failure_removes_only_its_partial_zip(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    output = tmp_path / "upload.zip"

    def fail_fsync(_):
        raise OSError("simulated publish fsync failure")

    with monkeypatch.context() as context:
        context.setattr(auxiliary.os, "fsync", fail_fsync)
        with pytest.raises(OSError, match="simulated publish fsync failure"):
            auxiliary.package_modelscope(output, config_path, root=root)
    assert not output.exists()

    auxiliary.package_modelscope(output, config_path, root=root)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        auxiliary.package_modelscope(output, config_path, root=root)
    assert output.read_bytes() == original


def test_cli_help_and_saved_report_do_not_import_models(tmp_path, monkeypatch):
    result = subprocess.run([sys.executable, str(auxiliary.ROOT / "scripts/train_auxiliary.py"), "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert all(command in result.stdout for command in (
        "check", "train", "resume", "status", "report", "export-results", "package",
    ))

    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch, all_first=True)
    plan = auxiliary.prepare_auxiliary(config_path, root=root)
    run = root / "saved-run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    predictions = _predictions(plan, confident=True)
    (run / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    (run / "run.json").write_text(json.dumps({
        "schema_version": auxiliary.LEGACY_RUN_SCHEMA, "status": "COMPLETED",
        "plan_sha256": auxiliary._plan_sha256(plan),
        "artifacts": {
            "plan.json": hashlib.sha256((run / "plan.json").read_bytes()).hexdigest(),
            "predictions.json": hashlib.sha256((run / "predictions.json").read_bytes()).hexdigest(),
        },
    }), encoding="utf-8")
    original_import = builtins.__import__

    def reject_models(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch.") or name == "transformers" or name.startswith("transformers."):
            raise AssertionError(f"saved report imported {name}")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", reject_models)
        report = auxiliary.regenerate_report(run)
    assert report["decision"] == "DESCRIPTIVE_IMPROVEMENT_ONLY"
    (run / "predictions.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact changed or is missing: predictions.json"):
        auxiliary.regenerate_report(run)


def test_unqualified_nas_blocks_before_job_binding_budget_or_worker(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    nas = _fake_nas(tmp_path, monkeypatch)

    def unqualified(*args):
        raise RuntimeError("two independent NAS clients have not qualified coordination")

    monkeypatch.setattr(auxiliary, "require_coordination_qualification", unqualified)
    monkeypatch.setattr(auxiliary, "_worker_command", lambda *args, **kwargs: pytest.fail("unqualified NAS spawned a worker"))
    with pytest.raises(RuntimeError, match="two independent NAS clients"):
        auxiliary.run_auxiliary(config_path, nas / "job", persistent_root=nas, max_seconds=80, root=root)
    assert not (nas / "job").exists()
    assert not (nas / ".pferi-auxiliary-authorization").exists()


def test_logical_job_cannot_be_renewed_by_another_output_path(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    nas = _fake_nas(tmp_path, monkeypatch)
    output = nas / "job"

    def safe_pause(command, attempt_path, timeout, *, root, ownership):
        (attempt_path / "stdout.log").write_text("")
        (attempt_path / "stderr.log").write_text("")
        auxiliary._write_progress(attempt_path, "PAUSED_AT_EPOCH_BOUNDARY", completed_epoch=0)
        return {"exit_code": 0, "timed_out": False}

    monkeypatch.setattr(auxiliary, "_run_worker_process", safe_pause)
    auxiliary.run_auxiliary(config_path, output, persistent_root=nas, max_seconds=80, root=root)
    original = (output / "run.json").read_bytes()
    with pytest.raises(coordination.OwnershipBusyError, match="logical job"):
        auxiliary.run_auxiliary(config_path, nas / "another-job", persistent_root=nas, max_seconds=80, root=root)
    assert not (nas / "another-job").exists()
    assert (output / "run.json").read_bytes() == original
    nested = nas / "different-persistent-root"
    nested.mkdir()
    with pytest.raises(coordination.OwnershipBusyError, match="logical job"):
        auxiliary.run_auxiliary(config_path, nested / "job", persistent_root=nested, max_seconds=80, root=root)
    assert not (nested / ".pferi-auxiliary-authorization").exists()
    moved = nas / "renamed-job"
    output.rename(moved)
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="path"):
        auxiliary.resume_auxiliary(moved, persistent_root=nas, max_seconds=80, config_path=config_path, root=root)
    with pytest.raises(coordination.OwnershipBusyError, match="logical job"):
        auxiliary.run_auxiliary(config_path, output, persistent_root=nas, max_seconds=80, root=root)
    assert (moved / "run.json").read_bytes() == original


def test_missing_worker_ownership_stops_before_any_progress_mutation(tmp_path, monkeypatch):
    job = tmp_path / "job"
    job.mkdir()
    attempt = job / "attempts/attempt_0001"
    attempt.mkdir(parents=True)
    progress = attempt / "progress.json"
    progress.write_text('{"stage":"NOT_STARTED"}')
    original = progress.read_bytes()
    monkeypatch.delenv("PFERI_AUXILIARY_OWNER_TOKEN", raising=False)
    with pytest.raises(coordination.OwnershipRecoveryRequired, match="token"):
        auxiliary._worker_entry(job, attempt, tmp_path, time.monotonic() + 10)
    assert progress.read_bytes() == original


def test_audit_report_refuses_source_changes_before_claiming_a_pass(tmp_path):
    import runpy

    audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/audit_auxiliary.py"))
    source = tmp_path / "source.py"
    source.write_text("changed")
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({
        "schema_version": "pferi.auxiliary_release_evidence.1",
        "source_root": str(tmp_path), "implementation_sha256": {"source.py": "0" * 64},
    }))
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="implementation changed"):
        audit["generate"](evidence, output)
    assert not output.exists()


def test_unreaped_worker_retains_full_grant_without_parent_finalization(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    nas = _fake_nas(tmp_path, monkeypatch)
    job = nas / "job"

    class UnreapedProcess:
        pid = 12345

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("blocked-NFS-worker", timeout)

        def terminate(self):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(auxiliary, "_worker_command", lambda *args, **kwargs: ["blocked-NFS-worker"])
    monkeypatch.setattr(auxiliary.subprocess, "Popen", lambda *args, **kwargs: UnreapedProcess())
    with pytest.raises(auxiliary.WorkerTerminationUnconfirmed, match="unconfirmed"):
        auxiliary.run_auxiliary(config_path, job, persistent_root=nas, max_seconds=80, root=root)
    run = json.loads((job / "run.json").read_text())
    attempt = job / "attempts/attempt_0001"
    assert run["status"] == "RUNNING"
    assert run["attempts"][0]["result_sha256"] is None
    assert not (attempt / "result.json").exists()
    assert not (job / "coordination/active/worker_exited.json").exists()
    assert (job / "coordination/active/worker_started.json").is_file()
    assert (job / "coordination/active/owner.json").is_file()
    progress = json.loads((attempt / "progress.json").read_text())
    assert progress["stage"] == "CHECKING_RUNTIME"
    usage = execution.budget_usage(job, 7200)
    assert usage["charged_seconds"] == 80
    assert usage["attempts"][0]["status"] == "UNKNOWN_SESSION_FULL_GRANT_CHARGED"


def test_bad_output_ancestor_does_not_consume_logical_authorization(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    nas = _fake_nas(tmp_path, monkeypatch)
    blocker = nas / "not-a-directory"
    blocker.write_text("preserve")
    with pytest.raises(ValueError, match="ancestor is not a directory"):
        auxiliary.run_auxiliary(config_path, blocker / "job", persistent_root=nas, max_seconds=80, root=root)
    assert blocker.read_text() == "preserve"
    assert not (nas / ".pferi-auxiliary-authorization").exists()


def test_oversized_remaining_budget_refuses_without_claim_or_new_grant(tmp_path, monkeypatch):
    root, config_path, _, _ = _write_fixture(tmp_path, monkeypatch)
    nas, job, _, _ = _persistent_job(tmp_path, monkeypatch, root, config_path)
    for index in range(8):
        execution.reserve_attempt(
            job, 900 if index < 7 else 300,
            cumulative_cap_seconds=7200, maximum_session_seconds=900,
            started_at_utc="2026-10-27T00:00:00Z",
        )
    assert execution.budget_usage(job, 7200)["remaining_seconds"] == 600
    original = (job / "run.json").read_bytes()
    with pytest.raises(execution.BudgetExhausted, match="600s budget remaining"):
        auxiliary.resume_auxiliary(job, persistent_root=nas, max_seconds=900, config_path=config_path, root=root)
    assert coordination.ownership_status(job)["status"] == "EMPTY"
    assert (job / "run.json").read_bytes() == original
    assert len(list((job / "attempts").glob("attempt_*"))) == 8
