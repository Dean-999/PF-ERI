import builtins
import json
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import pferi.auxiliary_state as auxiliary_state
from pferi.auxiliary_state import (
    find_training_checkpoint,
    inspect_training_checkpoint,
    model_fingerprint,
    restore_training_checkpoint,
    save_training_checkpoint,
)


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.base.weight.copy_(torch.tensor([[0.5, -0.25], [0.75, 0.125]]))
        self.head = nn.Linear(2, 1)

    def forward(self, values):
        return self.head(self.base(values))


def _initialize(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = _TinyModel()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.025,
        weight_decay=0.01,
    )
    shuffle_generator = torch.Generator().manual_seed(73)
    bindings = {
        "base_sha256": model_fingerprint(model.base),
        "config_sha256": "c" * 64,
        "data_sha256": "d" * 64,
        "source_sha256": "e" * 64,
    }
    return model, optimizer, shuffle_generator, bindings


def _train_epoch(model, optimizer, shuffle_generator):
    order = torch.randperm(6, generator=shuffle_generator).tolist()
    losses = []
    for index in order:
        values = torch.tensor([[index / 5, (index % 3) / 2]], dtype=torch.float32)
        target = torch.tensor([[index / 6]], dtype=torch.float32)
        noise = 0.05 * (random.random() + np.random.random() + torch.rand(()).item())
        optimizer.zero_grad(set_to_none=True)
        loss = (model(values) + noise - target).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return sum(losses) / len(losses), json.dumps(order, separators=(",", ":"))


def _run_epochs(model, optimizer, shuffle_generator, first_epoch, last_epoch, history, order_history):
    for _ in range(first_epoch, last_epoch + 1):
        loss, order = _train_epoch(model, optimizer, shuffle_generator)
        history.append(loss)
        order_history.append(order)


def _assert_equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_equal_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_equal_tree(first, second)
    else:
        assert left == right


def test_cpu_resume_matches_uninterrupted_stochastic_trajectory_and_inspection_is_torch_free(tmp_path, monkeypatch):
    full_model, full_optimizer, full_generator, _ = _initialize(991)
    full_history, full_orders = [], []
    _run_epochs(full_model, full_optimizer, full_generator, 1, 20, full_history, full_orders)
    full_python_state = random.getstate()
    full_numpy_state = np.random.get_state()
    full_torch_state = torch.get_rng_state().clone()
    full_shuffle_state = full_generator.get_state().clone()

    model, optimizer, generator, bindings = _initialize(991)
    history, orders = [], []
    checkpoint_root = tmp_path / "checkpoints"
    checkpoints = {0: save_training_checkpoint(
        checkpoint_root, model, optimizer, generator, completed_epoch=0,
        history=history, order_history=orders, bindings=bindings,
    )}
    for epoch in range(1, 21):
        loss, order = _train_epoch(model, optimizer, generator)
        history.append(loss)
        orders.append(order)
        checkpoints[epoch] = save_training_checkpoint(
            checkpoint_root, model, optimizer, generator,
            completed_epoch=epoch, history=history, order_history=orders, bindings=bindings,
        )

    for completed_epoch in (1, 7, 19):
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        restored_model = _TinyModel()
        restored_optimizer = torch.optim.AdamW(
            (parameter for parameter in restored_model.parameters() if parameter.requires_grad),
            lr=0.025,
            weight_decay=0.01,
        )
        restored_generator = torch.Generator().manual_seed(991)
        checkpoint = checkpoints[completed_epoch]
        restored = restore_training_checkpoint(
            checkpoint["checkpoint_path"], restored_model, restored_optimizer,
            restored_generator, expected_bindings=bindings,
        )
        assert restored["completed_epoch"] == completed_epoch
        assert restored["history"] == history[:completed_epoch]
        assert restored["order_history"] == orders[:completed_epoch]
        _run_epochs(
            restored_model, restored_optimizer, restored_generator,
            completed_epoch + 1, 20, restored["history"], restored["order_history"],
        )

        assert restored["history"] == full_history
        assert restored["order_history"] == full_orders
        _assert_equal_tree(restored_model.state_dict(), full_model.state_dict())
        _assert_equal_tree(restored_optimizer.state_dict(), full_optimizer.state_dict())
        assert random.getstate() == full_python_state
        restored_numpy_state = np.random.get_state()
        assert restored_numpy_state[0] == full_numpy_state[0]
        np.testing.assert_array_equal(restored_numpy_state[1], full_numpy_state[1])
        assert restored_numpy_state[2:] == full_numpy_state[2:]
        assert torch.equal(torch.get_rng_state(), full_torch_state)
        assert torch.equal(restored_generator.get_state(), full_shuffle_state)

    original_import = builtins.__import__

    def reject_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError(f"checkpoint inspection imported {name}")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", reject_torch)
        checkpoint = checkpoints[20]
        inspected = inspect_training_checkpoint(checkpoint["checkpoint_path"], expected_bindings=bindings)
        latest = find_training_checkpoint(checkpoint_root, expected_bindings=bindings)
    assert inspected["manifest_sha256"] == checkpoint["manifest_sha256"]
    assert latest["completed_epoch"] == 20


def test_fingerprint_handles_scalar_buffers_without_advancing_rng():
    class ScalarState(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.25))
            self.register_buffer("counter", torch.tensor(3, dtype=torch.int64))

    model = ScalarState()
    before = torch.get_rng_state().clone()
    first = model_fingerprint(model)
    assert model_fingerprint(model) == first
    assert torch.equal(torch.get_rng_state(), before)
    model.counter.add_(1)
    assert model_fingerprint(model) != first


def test_checkpoint_root_creation_flushes_each_parent_before_staging_and_publish(tmp_path, monkeypatch):
    model, optimizer, generator, bindings = _initialize(42)
    events = []
    monkeypatch.setattr(
        auxiliary_state, "fsync_directory",
        lambda path: events.append(("fsync", path)),
    )
    original_rename = auxiliary_state.os.rename

    def record_rename(source, destination):
        events.append(("rename", destination))
        original_rename(source, destination)

    monkeypatch.setattr(auxiliary_state.os, "rename", record_rename)
    root = tmp_path / "job" / "outputs" / "checkpoints"
    save_training_checkpoint(
        root, model, optimizer, generator, completed_epoch=0,
        history=[], bindings=bindings,
    )

    assert [event[1] for event in events[:3]] == [
        tmp_path, tmp_path / "job", tmp_path / "job" / "outputs",
    ]
    assert [event[0] for event in events] == ["fsync", "fsync", "fsync", "fsync", "rename", "fsync"]
    assert events[3][1].parent == root and events[3][1].name.startswith(".pending-")
    assert events[4][1] == root / "epoch_0000"
    assert events[5][1] == root


def test_abrupt_child_exit_leaves_pending_fragment_and_published_epoch_restores(tmp_path):
    model, optimizer, generator, bindings = _initialize(15)
    root = tmp_path / "checkpoints"
    save_training_checkpoint(
        root, model, optimizer, generator, completed_epoch=0,
        history=[], order_history=[], bindings=bindings,
    )
    history, orders = [], []
    _run_epochs(model, optimizer, generator, 1, 1, history, orders)
    save_training_checkpoint(
        root, model, optimizer, generator, completed_epoch=1,
        history=history, order_history=orders, bindings=bindings,
    )
    expected_model = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    expected_optimizer = optimizer.state_dict()
    expected_shuffle_state = generator.get_state().clone()

    child = textwrap.dedent(
        """
        import json
        import os
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path.cwd() / "src"))
        import torch
        from pferi.auxiliary_state import save_training_checkpoint

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    self.base.weight.copy_(torch.tensor([[0.5, -0.25], [0.75, 0.125]]))
                self.head = torch.nn.Linear(2, 1)

        def abort_during_state_write(payload, handle):
            handle.write(b"partial epoch state")
            handle.flush()
            os.fsync(handle.fileno())
            os._exit(73)

        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.01)
        generator = torch.Generator().manual_seed(73)
        torch.save = abort_during_state_write
        save_training_checkpoint(
            Path(sys.argv[1]), model, optimizer, generator,
            completed_epoch=2, history=[0.0, 0.5],
            bindings=json.loads(sys.argv[2]),
        )
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", child, str(root), json.dumps(bindings)],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 73, completed.stderr
    fragments = list(root.glob(".pending-*"))
    assert len(fragments) == 1
    assert (fragments[0] / "state.pt").read_bytes() == b"partial epoch state"
    latest = find_training_checkpoint(root, expected_bindings=bindings)
    assert latest["completed_epoch"] == 1

    restored_model = _TinyModel()
    restored_optimizer = torch.optim.AdamW(
        restored_model.parameters(), lr=0.025, weight_decay=0.01,
    )
    restored_generator = torch.Generator().manual_seed(0)
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state().clone()
    try:
        restored = restore_training_checkpoint(
            latest["checkpoint_path"], restored_model, restored_optimizer,
            restored_generator, expected_bindings=bindings,
        )
        assert restored["completed_epoch"] == 1
        assert restored["history"] == history
        assert restored["order_history"] == orders
        _assert_equal_tree(restored_model.state_dict(), expected_model)
        _assert_equal_tree(restored_optimizer.state_dict(), expected_optimizer)
        assert torch.equal(restored_generator.get_state(), expected_shuffle_state)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)


def test_pending_writes_are_ignored_and_failed_publish_preserves_prior_epoch(tmp_path, monkeypatch):
    model, optimizer, generator, bindings = _initialize(2)
    history, orders = [], []
    _run_epochs(model, optimizer, generator, 1, 1, history, orders)
    root = tmp_path / "checkpoints"
    save_training_checkpoint(
        root, model, optimizer, generator,
        completed_epoch=1, history=history, order_history=orders, bindings=bindings,
    )
    (root / ".pending-interrupted").mkdir()
    (root / ".pending-interrupted" / "state.pt").write_bytes(b"partial")
    assert find_training_checkpoint(root, expected_bindings=bindings)["completed_epoch"] == 1
    (root / "epoch_0003").mkdir()
    with pytest.raises(ValueError, match="gap in its published epoch history"):
        find_training_checkpoint(root, expected_bindings=bindings)
    (root / "epoch_0003").rmdir()

    with pytest.raises(FileExistsError, match="already exists"):
        save_training_checkpoint(
            root, model, optimizer, generator,
            completed_epoch=1, history=history, order_history=orders, bindings=bindings,
        )

    def fail_after_partial_write(payload, handle):
        handle.write(b"partial")
        handle.flush()
        raise OSError("injected interrupted state write")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="injected interrupted"):
        save_training_checkpoint(
            root, model, optimizer, generator,
            completed_epoch=2, history=history + [0.5], order_history=orders + ["[]"],
            bindings=bindings,
        )
    assert len(list(root.glob(".pending-*"))) == 2
    assert find_training_checkpoint(root, expected_bindings=bindings)["completed_epoch"] == 1


@pytest.mark.parametrize("failure_phase", ["manifest_commit", "rename"])
def test_pre_publish_failure_preserves_latest_checkpoint_and_leaves_pending_state(
    tmp_path, monkeypatch, failure_phase,
):
    model, optimizer, generator, bindings = _initialize(31)
    root = tmp_path / "checkpoints"
    save_training_checkpoint(
        root, model, optimizer, generator, completed_epoch=0,
        history=[], order_history=[], bindings=bindings,
    )
    original_write_json = auxiliary_state._atomic_write_json
    original_rename = auxiliary_state.os.rename

    with monkeypatch.context() as patch:
        if failure_phase == "manifest_commit":
            def fail_after_manifest_commit(value, path):
                original_write_json(value, path)
                raise OSError("injected manifest commit failure")

            patch.setattr(auxiliary_state, "_atomic_write_json", fail_after_manifest_commit)
            error = "injected manifest commit failure"
        else:
            def fail_rename(source, destination):
                if Path(destination).name == "epoch_0001":
                    raise OSError("injected checkpoint rename failure")
                original_rename(source, destination)

            patch.setattr(auxiliary_state.os, "rename", fail_rename)
            error = "injected checkpoint rename failure"

        with pytest.raises(OSError, match=error):
            save_training_checkpoint(
                root, model, optimizer, generator, completed_epoch=1,
                history=[0.25], order_history=["[]"], bindings=bindings,
            )

    pending = list(root.glob(".pending-*"))
    assert len(pending) == 1
    assert (pending[0] / "state.pt").is_file()
    assert (pending[0] / "manifest.json").is_file()
    latest = find_training_checkpoint(root, expected_bindings=bindings)
    assert latest["completed_epoch"] == 0


@pytest.mark.parametrize("failure_phase", ["directory_fsync", "readback"])
def test_post_rename_failure_keeps_checkpoint_visible_and_retry_fails_closed(
    tmp_path, monkeypatch, failure_phase,
):
    model, optimizer, generator, bindings = _initialize(23)
    root = tmp_path / "checkpoints"
    target = root / "epoch_0000"
    original_fsync = auxiliary_state.fsync_directory

    with monkeypatch.context() as patch:
        if failure_phase == "directory_fsync":
            def fail_after_publish(path):
                if Path(path) == root:
                    raise OSError("injected checkpoint directory fsync failure")
                original_fsync(path)

            patch.setattr(auxiliary_state, "fsync_directory", fail_after_publish)
            error = "injected checkpoint directory fsync failure"
        else:
            def fail_readback(*args, **kwargs):
                raise OSError("injected checkpoint readback failure")

            patch.setattr(auxiliary_state, "inspect_training_checkpoint", fail_readback)
            error = "injected checkpoint readback failure"

        with pytest.raises(OSError, match=error):
            save_training_checkpoint(
                root, model, optimizer, generator, completed_epoch=0,
                history=[], order_history=[], bindings=bindings,
            )

    assert target.is_dir()
    assert (target / "state.pt").is_file()
    assert (target / "manifest.json").is_file()
    assert not list(root.glob(".pending-*"))
    committed = find_training_checkpoint(root, expected_bindings=bindings)
    assert committed["completed_epoch"] == 0

    with pytest.raises(FileExistsError, match="already exists"):
        save_training_checkpoint(
            root, model, optimizer, generator, completed_epoch=0,
            history=[], order_history=[], bindings=bindings,
        )
    assert find_training_checkpoint(root, expected_bindings=bindings) == committed


def test_corruption_binding_and_optimizer_configuration_mismatches_are_rejected(tmp_path):
    model, optimizer, generator, bindings = _initialize(5)
    history, orders = [], []
    _run_epochs(model, optimizer, generator, 1, 1, history, orders)
    root = tmp_path / "checkpoints"
    checkpoint = save_training_checkpoint(
        root, model, optimizer, generator,
        completed_epoch=1, history=history, order_history=orders, bindings=bindings,
    )
    loss, order = _train_epoch(model, optimizer, generator)
    history.append(loss)
    orders.append(order)
    checkpoint = save_training_checkpoint(
        root, model, optimizer, generator,
        completed_epoch=2, history=history, order_history=orders, bindings=bindings,
    )
    for key in ("base_sha256", "config_sha256", "data_sha256", "source_sha256"):
        mismatch = dict(bindings)
        mismatch[key] = "f" * 64
        with pytest.raises(ValueError, match="bindings do not match"):
            find_training_checkpoint(root, expected_bindings=mismatch)

    restored_model = _TinyModel()
    wrong_optimizer = torch.optim.AdamW(
        (parameter for parameter in restored_model.parameters() if parameter.requires_grad),
        lr=0.03,
        weight_decay=0.01,
    )
    restored_generator = torch.Generator().manual_seed(4)
    before = {name: tensor.clone() for name, tensor in restored_model.state_dict().items()}
    with pytest.raises(ValueError, match="learning rate"):
        restore_training_checkpoint(
            checkpoint["checkpoint_path"], restored_model, wrong_optimizer,
            restored_generator, expected_bindings=bindings,
        )
    _assert_equal_tree(restored_model.state_dict(), before)

    with (root / "epoch_0001" / "state.pt").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="payload SHA-256"):
        find_training_checkpoint(root, expected_bindings=bindings)


def test_mock_cuda_rng_bookkeeping_is_not_cuda_numeric_qualification(tmp_path, monkeypatch):
    model, optimizer, generator, bindings = _initialize(8)
    history, orders = [], []
    _run_epochs(model, optimizer, generator, 1, 1, history, orders)
    fake_cuda_state = torch.tensor([3, 1, 4], dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [fake_cuda_state.clone()])
    checkpoint = save_training_checkpoint(
        tmp_path / "checkpoints", model, optimizer, generator,
        completed_epoch=1, history=history, bindings=bindings,
    )

    applied = []
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: applied.extend(states))
    restored_model = _TinyModel()
    restored_optimizer = torch.optim.AdamW(
        (parameter for parameter in restored_model.parameters() if parameter.requires_grad),
        lr=0.025,
        weight_decay=0.01,
    )
    restore_training_checkpoint(
        checkpoint["checkpoint_path"], restored_model, restored_optimizer,
        torch.Generator().manual_seed(9), expected_bindings=bindings,
    )
    assert len(applied) == 1 and torch.equal(applied[0], fake_cuda_state)
