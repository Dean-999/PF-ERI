import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pferi import annotation_producer as producer


def _make_input(folder, *, case_count=1, failing=()):
    folder.mkdir()
    protocol = b"synthetic runtime fixture protocol\n"
    prompt = producer.CANONICAL_PROMPT.encode("utf-8")
    (folder / "protocol.txt").write_bytes(protocol)
    (folder / "prompt.txt").write_bytes(prompt)
    cases = []
    for case_index in range(case_count):
        if case_index in failing:
            cases.append({
                "case_id": f"case-{case_index}", "stream": False, "images": None,
                "technical_failure": {"stage": "crop", "reason": "synthetic missing crop"},
            })
            continue
        images = {}
        for side_index, side in enumerate(("a", "b")):
            name = f"{case_index}-{side}.png"
            image = Image.new("RGB", (224, 168), (30 + case_index, 80 + side_index, 140))
            image.save(folder / name, format="PNG")
            path = folder / name
            images[side] = {
                "path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "width": 224, "height": 168,
            }
        cases.append({
            "case_id": f"case-{case_index}", "stream": False,
            "images": images, "technical_failure": None,
        })
    manifest = {
        "schema_version": producer.INPUT_SCHEMA_VERSION,
        "input_condition": producer.INPUT_CONDITION,
        "git_commit": "a" * 40,
        "generated_at_utc": "2026-01-01T00:00:00Z",
        "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
        "cases": cases,
    }
    (folder / "input.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _valid_raw(*, width=224, height=168):
    image = {
        "visibility": "YES", "detail": "YES", "region_pixels": [10.5, 12.5, 80.5, 100.5],
        "torso_portion": "synthetic geometric patch",
        "detail_basis": "separated geometric marks are visible",
    }
    return json.dumps({
        "a": image, "b": image, "same_side": "YES",
        "side_basis": "synthetic geometry has no anatomical side",
        "common_extent": "YES",
        "extent_basis": "both geometric regions cover the same synthetic interval",
    })


def _cli_module():
    script = producer.ROOT / "scripts/run_annotation_producer.py"
    spec = importlib.util.spec_from_file_location("producer_cli_runtime_test", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_constraint_check_cli_is_separate_from_model_execution(tmp_path, monkeypatch, capsys):
    cli = _cli_module()
    calls = []
    result = {"status": "PASS_WITH_LIMITS", "runtime_admitted": False}
    monkeypatch.setitem(sys.modules, "pferi.producer_constraints", SimpleNamespace(
        qualify_producer_constraints=lambda tokenizer, record: calls.append((tokenizer, record)) or result,
    ))
    monkeypatch.setattr(cli, "run_producer", lambda *_a, **_k: pytest.fail("model run is unavailable in qualification"))
    argv = ["check-constraints", "--tokenizer-dir", str(tmp_path / "tokenizer"),
            "--run-record", str(tmp_path / "run.json")]
    assert cli.main(argv) == 0
    assert calls == [(tmp_path / "tokenizer", tmp_path / "run.json")]
    assert json.loads(capsys.readouterr().out) == result
    result["status"] = "FAIL"
    assert cli.main(argv) == 2
    assert json.loads(capsys.readouterr().out)["runtime_admitted"] is False


def test_v2_run_keeps_raw_transport_and_passes_only_the_software_contract(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    raw = " \r\n```json\r\n" + _valid_raw() + "\r\n```\t"
    report = producer.run_producer(
        input_folder, tmp_path / "run", tmp_path / "cache",
        generate=lambda *_: raw, version=2,
    )

    run = json.loads((tmp_path / "run/run.json").read_text())
    predictions = json.loads((tmp_path / "run/predictions.json").read_text())
    call = predictions["cases"][0]["forward"]
    assert run["schema_version"] == producer.RUN_SCHEMA_VERSION_V2
    assert run["execution_mode"] == "SOFTWARE_TEST_ONLY"
    assert run["source_sha256"]["src/pferi/producer_validation.py"]
    assert call["raw_text"] == raw
    assert call["transport"] == "JSON_FENCE"
    assert call["status"] == "VALID"
    assert report["schema_version"] == producer.REPORT_SCHEMA_VERSION_V2
    assert report["quality_gate"]["status"] == "PASS"
    assert report["quality_gate"]["scientific_validity"] == "NOT_ASSESSED"
    assert report["selection"]["reason"] == "NO_QUALIFYING_CANDIDATE"
    assert producer.regenerate_producer_report(tmp_path / "run") == report


def test_all_invalid_completed_run_fails_gate_and_cli_returns_two(tmp_path, monkeypatch, capsys):
    input_folder = tmp_path / "input"
    _make_input(input_folder, case_count=24)
    output = tmp_path / "invalid-run"
    report = producer.run_producer(
        input_folder, output, tmp_path / "cache", generate=lambda *_: "prose {not json}", version=2,
    )
    run = json.loads((output / "run.json").read_text())
    predictions = json.loads((output / "predictions.json").read_text())
    assert run["status"] == "COMPLETED"
    assert report["counts"]["planned_calls"] == 48
    assert report["counts"]["calls_by_status"]["INVALID_OUTPUT"] == 48
    assert all(case[key]["status"] == "INVALID_OUTPUT"
               for case in predictions["cases"] for key in ("forward", "reverse"))
    assert report["quality_gate"]["status"] == "FAIL"
    assert "INVALID_OR_MISSING_CALLS" in report["quality_gate"]["failure_reasons"]
    assert "NO_VALID_BOTH_ORDERS" in report["selection"]["reason"]

    cli = _cli_module()
    monkeypatch.setattr(
        cli, "run_producer",
        lambda folder, out, cache, **kwargs: producer.run_producer(
            folder, out, cache, generate=lambda *_: "prose", version=kwargs["version"],
        ),
    )
    assert cli.main([
        "run", "--input", str(input_folder), "--output", str(tmp_path / "cli-invalid"),
        "--cache-dir", str(tmp_path / "cli-cache"),
    ]) == 2
    assert json.loads(capsys.readouterr().out)["quality_gate"]["status"] == "FAIL"
    monkeypatch.setattr(cli, "run_producer_smoke", lambda *_args: report)
    assert cli.main([
        "smoke", "--output", str(tmp_path / "cli-smoke"),
        "--cache-dir", str(tmp_path / "cli-smoke-cache"),
    ]) == 2
    capsys.readouterr()
    assert cli.main(["report", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["quality_gate"]["status"] == "FAIL"


def test_v2_schema_and_coordinate_errors_survive_runtime_validation(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    value = json.loads(_valid_raw())
    value["extra"] = "not allowed"
    value["a"]["region_pixels"] = [10, 10, 500, 100]
    raw = json.dumps(value)
    report = producer.run_producer(
        input_folder, tmp_path / "run", tmp_path / "cache",
        generate=lambda *_: raw, version=2,
    )
    predictions = json.loads((tmp_path / "run/predictions.json").read_text())
    call = predictions["cases"][0]["forward"]
    assert call["raw_text"] == raw
    assert call["status"] == "INVALID_OUTPUT"
    assert {error["category"] for error in call["validation_errors"]} == {"FIELDS", "COORDINATES"}
    assert report["validation_quality"]["errors_by_category"] == {"COORDINATES": 2, "FIELDS": 2}
    assert report["quality_gate"]["status"] == "FAIL"


def test_partial_and_all_input_failures_are_completed_but_fail_quality(tmp_path):
    partial = tmp_path / "partial-input"
    _make_input(partial, case_count=2, failing=(1,))
    calls = []
    report = producer.run_producer(
        partial, tmp_path / "partial-run", tmp_path / "cache",
        generate=lambda *args: calls.append(args) or _valid_raw(), version=2,
    )
    assert len(calls) == 2
    assert report["run_status"] == "COMPLETED"
    assert report["quality_gate"]["status"] == "FAIL"
    assert "INPUT_FAILURES_PRESENT" in report["quality_gate"]["failure_reasons"]

    all_fail = tmp_path / "all-fail-input"
    _make_input(all_fail, case_count=1, failing=(0,))
    no_calls = producer.run_producer(
        all_fail, tmp_path / "all-fail-run", tmp_path / "cache",
        generate=lambda *_: pytest.fail("input failures must skip generation"), version=2,
    )
    assert no_calls["quality_gate"]["status"] == "FAIL"
    assert "EMPTY_PLAN" in no_calls["quality_gate"]["failure_reasons"]
    assert "NO_VALID_BOTH_ORDERS" in no_calls["quality_gate"]["failure_reasons"]


def test_model_cache_cannot_be_created_inside_saved_run_output(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    output = tmp_path / "run"

    with pytest.raises(ValueError, match="model cache must be outside the producer output"):
        producer.run_producer(
            input_folder, output, output / "cache", generate=lambda *_: _valid_raw(), version=2,
        )
    assert not output.exists()


def test_runtime_exception_saves_unrun_calls_and_not_completed_selection(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder, case_count=2)
    calls = 0

    def generate(*_):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic runtime stop")
        return _valid_raw()

    output = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="synthetic runtime stop"):
        producer.run_producer(input_folder, output, tmp_path / "cache", generate=generate, version=2)
    run = json.loads((output / "run.json").read_text())
    predictions = json.loads((output / "predictions.json").read_text())
    report = json.loads((output / "report.json").read_text())
    assert run["status"] == "FAILED"
    assert predictions["cases"][0]["forward"]["status"] == "VALID"
    assert predictions["cases"][0]["reverse"]["status"] == "FAILED"
    assert predictions["cases"][1]["forward"]["status"] == "NOT_RUN"
    assert predictions["challenge_selection"]["reason"] == "NOT_COMPLETED"
    assert report["quality_gate"]["status"] == "FAIL"


def test_mock_cuda_out_of_memory_remains_a_runtime_failure(tmp_path):
    class MockCuda:
        class OutOfMemoryError(RuntimeError):
            pass

    input_folder = tmp_path / "input"
    _make_input(input_folder)
    output = tmp_path / "oom-run"

    def generate(*_args):
        raise MockCuda.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(MockCuda.OutOfMemoryError, match="CUDA out of memory"):
        producer.run_producer(input_folder, output, tmp_path / "cache", generate=generate, version=2)

    run = json.loads((output / "run.json").read_text())
    predictions = json.loads((output / "predictions.json").read_text())
    assert run["status"] == "FAILED"
    assert run["failure"]["type"] == "OutOfMemoryError"
    assert run["failure"]["stage"] == "generation"
    assert run["current_execution_stage"] == "generation"
    assert predictions["cases"][0]["forward"]["status"] == "FAILED"
    assert predictions["cases"][0]["reverse"]["status"] == "NOT_RUN"


@pytest.mark.parametrize(
    "failure_stage",
    ("runtime_imports", "model_download", "processor_load", "model_load", "cuda_transfer"),
)
def test_mock_runtime_failures_persist_the_current_setup_stage(
    tmp_path, monkeypatch, failure_stage,
):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    output = tmp_path / "failed-run"
    monkeypatch.setattr(producer, "preflight", lambda: {"ready": True})

    def fail_if(stage):
        if failure_stage == stage:
            raise RuntimeError(f"synthetic {stage} failure")

    if failure_stage == "runtime_imports":
        monkeypatch.setitem(sys.modules, "torch", None)
    else:
        torch = types.ModuleType("torch")
        torch.bfloat16 = object()
        hub = types.ModuleType("huggingface_hub")

        def snapshot_download(**_kwargs):
            fail_if("model_download")
            return str(tmp_path / "snapshot")

        hub.snapshot_download = snapshot_download

        class FakeProcessor:
            image_processor = SimpleNamespace(do_resize=True)

            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                fail_if("processor_load")
                return cls()

        class FakeModel:
            def to(self, _device):
                fail_if("cuda_transfer")
                return self

            def eval(self):
                return self

        class FakeModelFactory:
            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                fail_if("model_load")
                return FakeModel()

        transformers = types.ModuleType("transformers")
        transformers.AutoProcessor = FakeProcessor
        transformers.Qwen2_5_VLForConditionalGeneration = FakeModelFactory
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises((RuntimeError, ModuleNotFoundError)) as raised:
        producer.run_producer(input_folder, output, tmp_path / "cache", version=2)

    run = json.loads((output / "run.json").read_text())
    expected_message = (
        "import of torch halted; None in sys.modules"
        if failure_stage == "runtime_imports"
        else f"synthetic {failure_stage} failure"
    )
    assert isinstance(raised.value, ModuleNotFoundError if failure_stage == "runtime_imports" else RuntimeError)
    assert str(raised.value) == expected_message
    assert run["status"] == "FAILED"
    assert run["current_execution_stage"] == failure_stage
    assert run["failure"] == {
        "type": type(raised.value).__name__,
        "message": expected_message,
        "stage": failure_stage,
    }


def test_mock_runtime_return_marks_model_loaded_before_snapshot_hashing(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    model = SimpleNamespace(generation_config=SimpleNamespace(to_dict=lambda: {}))
    monkeypatch.setattr(producer, "preflight", lambda: {"ready": True})
    monkeypatch.setattr(
        producer, "_runtime", lambda *_args, **_kwargs: (model, object(), object(), tmp_path / "snapshot"),
    )
    monkeypatch.setattr(
        producer, "_snapshot_file_hashes_v2",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("synthetic snapshot hash failure")),
    )
    output = tmp_path / "run"

    with pytest.raises(RuntimeError, match="synthetic snapshot hash failure"):
        producer.run_producer(input_folder, output, tmp_path / "cache", version=2)

    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "FAILED"
    assert run["model_loaded"] is True
    assert run["failure"]["message"] == "synthetic snapshot hash failure"
    assert run["failure"]["stage"] == "snapshot_provenance"
    assert run["current_execution_stage"] == "snapshot_provenance"


def test_setup_overrun_after_model_load_is_saved_with_loaded_state(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    clock = [0.0]
    model = SimpleNamespace(generation_config=SimpleNamespace(to_dict=lambda: {}))
    monkeypatch.setattr(producer.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(producer, "preflight", lambda: {"ready": True})

    def load_model(*_args, progress_callback=None, **_kwargs):
        clock[0] = producer.TIME_BUDGETS_SECONDS["setup"] + 1
        if progress_callback is not None:
            progress_callback("cuda_transfer")
        return model, object(), object(), tmp_path / "snapshot"

    monkeypatch.setattr(producer, "_runtime", load_model)
    monkeypatch.setattr(
        producer, "_snapshot_file_hashes_v2",
        lambda *_args: pytest.fail("overrun must stop before snapshot hashing"),
    )
    output = tmp_path / "run"

    with pytest.raises(TimeoutError, match="after model load"):
        producer.run_producer(input_folder, output, tmp_path / "cache", version=2)

    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "INCOMPLETE"
    assert run["model_loaded"] is True
    assert run["failure"]["type"] == "TimeoutError"
    assert run["failure"]["stage"] == "cuda_transfer"
    assert run["current_execution_stage"] == "cuda_transfer"


def test_unexpected_output_parser_exception_records_validation_stage(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    _make_input(input_folder)

    def fail_validation(*_args):
        raise RuntimeError("synthetic parser failure")

    monkeypatch.setattr(producer, "validate_producer_output", fail_validation)
    output = tmp_path / "parser-failure"
    with pytest.raises(RuntimeError, match="synthetic parser failure"):
        producer.run_producer(
            input_folder, output, tmp_path / "cache",
            generate=lambda *_: _valid_raw(), version=2,
        )

    run = json.loads((output / "run.json").read_text())
    predictions = json.loads((output / "predictions.json").read_text())
    assert run["status"] == "FAILED"
    assert run["failure"]["type"] == "RuntimeError"
    assert run["failure"]["message"] == "synthetic parser failure"
    assert run["failure"]["stage"] == "output_validation"
    assert run["current_execution_stage"] == "output_validation"
    assert predictions["cases"][0]["forward"]["status"] == "FAILED"
    assert predictions["cases"][0]["reverse"]["status"] == "NOT_RUN"


def test_valid_output_with_observed_token_cap_fails_the_quality_gate(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    generated = {
        "raw_text": _valid_raw(),
        "generation": {
            "termination_observed": True, "finish_reason": "TOKEN_LIMIT",
            "token_limit_observed": True, "time_limit_observed": False,
        },
    }
    report = producer.run_producer(
        input_folder, tmp_path / "run", tmp_path / "cache",
        generate=lambda *_: generated, version=2,
    )
    assert report["counts"]["calls_by_status"]["VALID"] == 2
    assert report["quality_gate"]["status"] == "FAIL"
    assert "TOKEN_LIMIT_OBSERVED" in report["quality_gate"]["failure_reasons"]


def test_categorical_disagreement_between_orders_fails_quality_gate(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    calls = 0

    def generate(*_):
        nonlocal calls
        reverse = calls % 2 == 1
        calls += 1
        value = json.loads(_valid_raw())
        if reverse:
            value["a"]["detail"] = "NO"
        return json.dumps(value)

    report = producer.run_producer(
        input_folder, tmp_path / "run", tmp_path / "cache", generate=generate, version=2,
    )
    assert report["reverse_order_consistency"]["categorically_inconsistent_case_count"] == 1
    assert report["quality_gate"]["status"] == "FAIL"
    assert "ORDER_INCONSISTENCY" in report["quality_gate"]["failure_reasons"]


def test_real_mode_gate_rejects_unobserved_or_time_limited_termination(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    producer.run_producer(
        input_folder, tmp_path / "run", tmp_path / "cache",
        generate=lambda *_: _valid_raw(), version=2,
    )
    _, run, predictions, _ = producer._load_versioned_saved_run(tmp_path / "run")
    run["execution_mode"] = "USER_LOCAL_REAL_MODEL"
    for case in predictions["cases"]:
        for key in ("forward", "reverse"):
            case[key]["generation"] = {
                "termination_observed": True, "finish_reason": "EOS", "eos_observed": True,
                "token_limit_observed": False, "time_limit_observed": False,
            }
    report = producer._build_report_v2(run, predictions)
    assert report["quality_gate"]["status"] == "PASS"

    predictions["cases"][0]["forward"]["generation"] = None
    report = producer._build_report_v2(run, predictions)
    assert "TERMINATION_UNOBSERVED" in report["quality_gate"]["failure_reasons"]

    predictions["cases"][0]["forward"]["generation"] = {
        "termination_observed": False, "finish_reason": "UNKNOWN", "eos_observed": False,
        "token_limit_observed": False, "time_limit_observed": False,
    }
    report = producer._build_report_v2(run, predictions)
    assert "TERMINATION_UNOBSERVED" in report["quality_gate"]["failure_reasons"]

    predictions["cases"][0]["forward"]["generation"] = {
        "termination_observed": True, "finish_reason": "TIME_LIMIT", "eos_observed": False,
        "token_limit_observed": False, "time_limit_observed": True,
    }
    report = producer._build_report_v2(run, predictions)
    assert "TIME_LIMIT_OBSERVED" in report["quality_gate"]["failure_reasons"]


def test_generation_records_real_model_eos_and_effective_call_settings():
    calls = {}

    class FakeInputs(dict):
        def to(self, device):
            assert device == "cuda"
            return self

    class FakeSequences:
        def __init__(self):
            self.indexes = []

        def __getitem__(self, key):
            self.indexes.append(key)
            return self

        def tolist(self):
            return [11, 12, 88]

    class FakeProcessor:
        tokenizer = SimpleNamespace(eos_token_id=77)

        def apply_chat_template(self, messages, **_kwargs):
            calls["messages"] = messages
            return "rendered prompt"

        def __call__(self, **kwargs):
            calls["processor_kwargs"] = kwargs
            return FakeInputs(input_ids=SimpleNamespace(shape=(1, 2)))

        def batch_decode(self, sequences, **_kwargs):
            calls["decoded_sequences"] = sequences
            return ["raw model text"]

    class FakeModel:
        generation_config = SimpleNamespace(
            eos_token_id=[88, 99], to_dict=lambda: {"eos_token_id": [88, 99]},
        )

        def generate(self, **kwargs):
            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["max_new_tokens"] == producer.GENERATION["max_new_tokens"]
            assert kwargs["max_time"] == 12.5
            calls["model_inputs"] = kwargs
            calls["sequences"] = FakeSequences()
            return SimpleNamespace(sequences=calls["sequences"])

    class FakeTorch:
        class inference_mode:
            def __enter__(self):
                return None

            def __exit__(self, *_args):
                return False

    frame_a, frame_b = Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))
    prompt = producer._instantiate_prompt(producer.CANONICAL_PROMPT, frame_a, frame_b)
    generated = producer._real_generate(
        FakeModel(), FakeProcessor(), FakeTorch(), lambda: 12.5,
    )(frame_a, frame_b, prompt)
    diagnostics = generated["generation"]
    message_content = calls["messages"][0]["content"]
    assert message_content[0]["image"] is frame_a
    assert message_content[1]["image"] is frame_b
    assert message_content[2]["text"] == prompt
    assert "Image A is 28 by 28 pixels" in prompt
    assert "image B is 56 by 28 pixels" in prompt
    assert calls["processor_kwargs"]["images"] == [frame_a, frame_b]
    assert calls["processor_kwargs"]["text"] == ["rendered prompt"]
    assert calls["decoded_sequences"] is calls["sequences"]
    assert calls["sequences"].indexes[0] == 0
    assert calls["sequences"].indexes[1] == (slice(None), slice(2, None))
    assert calls["model_inputs"]["input_ids"].shape == (1, 2)
    assert generated["raw_text"] == "raw model text"
    assert diagnostics["input_token_count"] == 2
    assert diagnostics["output_token_count"] == 1
    assert diagnostics["eos_observed"] is True
    assert diagnostics["finish_reason"] == "EOS"
    assert diagnostics["effective_model_config"] == {"eos_token_id": [88, 99]}
    assert diagnostics["requested_overrides"]["max_time"] == 12.5


@pytest.mark.parametrize(
    "ticks,setup_deadline,overall_deadline",
    [([20.0], 1.0, 30.0), ([20.0], 30.0, 1.0), ([0.0, 0.0, 20.0], 1.0, 30.0)],
)
def test_expired_runtime_budget_never_starts_download(monkeypatch, tmp_path, ticks, setup_deadline, overall_deadline):
    clock = iter(ticks)
    monkeypatch.setattr(producer.time, "monotonic", lambda: next(clock, 20.0))
    torch = types.ModuleType("torch")
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda **_kwargs: pytest.fail("expired setup must not start a download")
    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = object()
    transformers.Qwen2_5_VLForConditionalGeneration = object()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(TimeoutError, match="before"):
        producer._runtime(tmp_path / "cache", setup_deadline, overall_deadline, {"ready": True})


def test_expired_setup_budget_never_starts_cuda_transfer(monkeypatch, tmp_path):
    clock = iter([0.0] * 8 + [20.0])
    monkeypatch.setattr(producer, "time", SimpleNamespace(monotonic=lambda: next(clock, 20.0)))
    torch = types.ModuleType("torch")
    torch.bfloat16 = object()
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda **_kwargs: str(tmp_path / "snapshot")

    class FakeProcessor:
        image_processor = SimpleNamespace(do_resize=True)

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

    class FakeModel:
        def to(self, _device):
            pytest.fail("expired setup must not start CUDA transfer")

    class FakeModelFactory:
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return FakeModel()

    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = FakeProcessor
    transformers.Qwen2_5_VLForConditionalGeneration = FakeModelFactory
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(TimeoutError, match="before CUDA transfer"):
        producer._runtime(tmp_path / "cache", 1.0, 30.0, {"ready": True})


def test_runtime_uses_pinned_dtype_keyword(monkeypatch, tmp_path):
    calls = {}
    marker = object()

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    class FakeProcessor:
        image_processor = SimpleNamespace(do_resize=True)

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

    class FakeModelFactory:
        @classmethod
        def from_pretrained(cls, *_args, **kwargs):
            calls.update(kwargs)
            return FakeModel()

    torch = types.ModuleType("torch")
    torch.bfloat16 = marker
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda **_kwargs: str(tmp_path / "snapshot")
    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = FakeProcessor
    transformers.Qwen2_5_VLForConditionalGeneration = FakeModelFactory
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    model, processor, _, _ = producer._runtime(
        tmp_path / "cache", float("inf"), float("inf"), {"ready": True},
    )
    assert calls["dtype"] is marker
    assert "torch_dtype" not in calls
    assert processor.image_processor.do_resize is False


def test_preflight_reports_environment_only_scope_without_model_setup(monkeypatch):
    versions = {**producer.PINNED_PACKAGES, "huggingface-hub": "0.35.0"}
    monkeypatch.setattr(
        producer.importlib.metadata, "version", lambda name: versions[name],
    )
    torch = types.ModuleType("torch")
    torch.version = SimpleNamespace(cuda=None)
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)

    result = producer.preflight()
    assert result["scope"] == "ENVIRONMENT_ONLY"
    assert result["model_loaded"] is False
    assert result["model_fit_guaranteed"] is False
    assert result["ready"] is False


def test_smart_resize_keeps_the_frozen_aspect_ratio_boundary():
    assert producer.smart_resize(28, 28 * producer.MAX_ASPECT_RATIO) == (
        28, 28 * producer.MAX_ASPECT_RATIO,
    )
    with pytest.raises(ValueError, match="aspect ratio"):
        producer.smart_resize(28, 28 * producer.MAX_ASPECT_RATIO + 1)


def test_weight_hashes_follow_huggingface_blob_symlinks_and_reject_bad_index_refs(tmp_path):
    repo = tmp_path / "models--example--model"
    snapshot = repo / "snapshots" / "revision"
    blobs = repo / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "processor_config.json").write_text("{}", encoding="utf-8")
    shard_bytes = b"synthetic safetensors shard"
    blob = blobs / "shard-hash"
    blob.write_bytes(shard_bytes)
    (snapshot / "model-00001-of-00001.safetensors").symlink_to(blob)
    index_path = snapshot / "model.safetensors.index.json"
    index_path.write_text(json.dumps({
        "weight_map": {"tensor": "model-00001-of-00001.safetensors"},
    }), encoding="utf-8")

    hashes = producer._snapshot_file_hashes_v2(snapshot)
    assert hashes["safetensors_shards"]["model-00001-of-00001.safetensors"] == hashlib.sha256(shard_bytes).hexdigest()
    index_path.write_text(json.dumps({"weight_map": {"tensor": "../outside.safetensors"}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="escapes"):
        producer._snapshot_file_hashes_v2(snapshot)
    index_path.write_text(json.dumps({"weight_map": {"tensor": ""}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid shard reference"):
        producer._snapshot_file_hashes_v2(snapshot)


def test_retired_crop_guard_runs_before_output_or_model_setup(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    data = producer.load_producer_input(input_folder)
    retired_manifest = dict(data, input_sha256=producer.RETIRED_PRODUCER_INPUT_SHA256)
    with pytest.raises(ValueError, match="retired producer diagnostic input"):
        producer._reject_retired_input(retired_manifest)
    data["cases"][0]["images"]["a"]["sha256"] = next(iter(producer.RETIRED_PRODUCER_CROP_SHA256))
    monkeypatch.setattr(producer, "load_producer_input", lambda _folder: data)
    monkeypatch.setattr(producer, "_runtime", lambda *_args: pytest.fail("model setup must not run"))
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="retired producer diagnostic crops"):
        producer.run_producer(input_folder, output, tmp_path / "cache", version=2)
    assert not output.exists()


def test_smoke_uses_v2_engine_and_persists_reproducible_synthetic_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(producer, "_runtime", lambda *_args: pytest.fail("injected smoke must not load a model"))
    output = tmp_path / "smoke"
    report = producer.run_producer_smoke(
        output, tmp_path / "cache", generate=lambda *_: _valid_raw(),
    )
    run = json.loads((output / "run.json").read_text())
    manifest = json.loads((output / "input.json").read_text())
    assert run["run_kind"] == "SYNTHETIC_GEOMETRY_SMOKE"
    assert run["schema_version"] == producer.RUN_SCHEMA_VERSION_V2
    assert report["quality_gate"]["status"] == "PASS"
    for image in manifest["cases"][0]["images"].values():
        path = output / image["path"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == image["sha256"]


def test_installed_python_api_requires_source_context_before_creating_outputs(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    installed_root = tmp_path / "venv/lib/python3.11"
    installed_root.mkdir(parents=True)
    monkeypatch.setattr(producer, "ROOT", installed_root)
    monkeypatch.setattr(
        producer, "_git_commit",
        lambda: pytest.fail("source-less API must not bind an enclosing Git checkout"),
    )

    output = tmp_path / "api-run"
    with pytest.raises(RuntimeError, match="source context is unavailable"):
        producer.run_producer(
            input_folder, output, tmp_path / "cache",
            generate=lambda *_: pytest.fail("source-less API run must stop before generation"),
            version=2,
        )
    assert not output.exists()

    smoke_output = tmp_path / "api-smoke"
    with pytest.raises(RuntimeError, match="source context is unavailable"):
        producer.run_producer_smoke(
            smoke_output, tmp_path / "smoke-cache",
            generate=lambda *_: pytest.fail("source-less API smoke must stop before generation"),
        )
    assert not smoke_output.exists()


def test_source_commit_lookup_does_not_use_an_unrelated_enclosing_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(producer, "ROOT", tmp_path)
    monkeypatch.setattr(
        producer.subprocess, "run",
        lambda *_args, **_kwargs: pytest.fail("a source bundle without its own Git marker must not inherit a parent revision"),
    )
    assert producer._git_commit() is None


def test_portable_smoke_uses_source_commit_from_bundle_when_git_is_unavailable(tmp_path, monkeypatch):
    portable_root = tmp_path / "portable"
    portable_root.mkdir()
    portable_module = portable_root / "src/pferi/annotation_producer.py"
    portable_module.parent.mkdir(parents=True)
    portable_module.write_bytes(Path(producer.__file__).read_bytes())
    monkeypatch.setattr(producer, "__file__", str(portable_module))
    source_commit = "b" * 40
    (portable_root / "bundle.json").write_text(json.dumps({
        "schema_version": "pferi.producer_software_bundle.1",
        "git_commit": source_commit, "members": {},
    }), encoding="utf-8")
    monkeypatch.setattr(producer, "ROOT", portable_root)
    monkeypatch.setattr(producer, "_git_commit", lambda: None)
    monkeypatch.setattr(producer, "_source_hashes_v2", lambda: {"synthetic": "sha256"})
    report = producer.run_producer_smoke(
        tmp_path / "bundle-smoke", tmp_path / "cache", generate=lambda *_: _valid_raw(),
    )
    run = json.loads((tmp_path / "bundle-smoke/run.json").read_text())
    manifest = json.loads((tmp_path / "bundle-smoke/input.json").read_text())
    assert manifest["git_commit"] == source_commit
    assert run["runtime_git_commit"] is None
    assert report["quality_gate"]["status"] == "PASS"
    empty_root = tmp_path / "no-source"
    empty_root.mkdir()
    monkeypatch.setattr(producer, "ROOT", empty_root)
    with pytest.raises(RuntimeError, match="cannot determine the source commit"):
        producer._producer_input_commit()


def test_v1_report_path_remains_legacy_and_unknown_saved_version_is_rejected(tmp_path, capsys):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    output = tmp_path / "v1-run"
    report = producer.run_producer(
        input_folder, output, tmp_path / "cache", generate=lambda *_: _valid_raw(),
    )
    assert report["schema_version"] == producer.REPORT_SCHEMA_VERSION
    assert producer.PRODUCER_VERSION == "pferi.annotation_producer.1"
    assert producer.producer_quality(output)["status"] == "LEGACY_NOT_REINTERPRETED"
    cli = _cli_module()
    assert cli.main(["quality", str(output)]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "LEGACY_NOT_REINTERPRETED"
    run = json.loads((output / "run.json").read_text())
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    config["schema_version"] = "pferi.annotation_producer_config.99"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    run["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="versions do not match"):
        producer.regenerate_producer_report(output)
    run["producer_version"] = "pferi.annotation_producer.99"
    (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported saved producer version"):
        producer.regenerate_producer_report(output)


def test_saved_run_sidecars_cannot_resolve_outside_run_folder(tmp_path):
    input_folder = tmp_path / "input"
    _make_input(input_folder)
    output = tmp_path / "run"
    producer.run_producer(
        input_folder, output, tmp_path / "cache", generate=lambda *_: _valid_raw(), version=2,
    )
    sidecar = output / "protocol.txt"
    outside = tmp_path / "outside-protocol.txt"
    outside.write_bytes(sidecar.read_bytes())
    sidecar.unlink()
    sidecar.symlink_to(outside)

    with pytest.raises(ValueError, match="protocol.txt resolves outside the run directory"):
        producer.regenerate_producer_report(output)
