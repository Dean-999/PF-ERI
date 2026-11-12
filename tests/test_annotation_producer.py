import builtins
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from pferi import annotation_producer as producer


def _image_record(path, width, height, seed):
    image = Image.new("RGB", (width, height), (seed, seed + 1, seed + 2))
    image.save(path, format="PNG")
    return {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "width": width,
        "height": height,
    }


def _input_fixture(folder):
    folder.mkdir()
    protocol = b"frozen diagnostic protocol fixture\n"
    (folder / "protocol.txt").write_bytes(protocol)
    prompt = producer.CANONICAL_PROMPT.encode("utf-8")
    (folder / "prompt.txt").write_bytes(prompt)
    ids = [
        ("stream-0", True, "NO"),
        ("u-b", False, "UNKNOWN"),
        ("n-e", False, "NO"),
        ("order-bad", False, "NO"),
        ("n-c", False, "NO"),
        ("yes", False, "YES"),
        ("u-a", False, "UNKNOWN"),
        ("n-a", False, "NO"),
        ("invalid", False, "NO"),
        ("n-d", False, "NO"),
        ("n-b", False, "NO"),
    ]
    cases = []
    for index, (case_id, stream, _) in enumerate(ids):
        images = {}
        for side_index, side in enumerate(("a", "b")):
            filename = f"{index}_{side}.png"
            images[side] = _image_record(
                folder / filename, 30 + side_index * 4, 20 + side_index * 3,
                20 + index * 3 + side_index,
            )
        cases.append({
            "case_id": case_id, "stream": stream, "images": images,
            "technical_failure": None,
        })
    cases.append({
        "case_id": "input-failure", "stream": False, "images": None,
        "technical_failure": {"stage": "crop", "reason": "source crop missing"},
    })
    value = {
        "schema_version": producer.INPUT_SCHEMA_VERSION,
        "input_condition": producer.INPUT_CONDITION,
        "git_commit": "a" * 40,
        "generated_at_utc": "2026-10-20T12:00:00Z",
        "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
        "cases": cases,
    }
    (folder / "input.json").write_text(json.dumps(value), encoding="utf-8")
    return value


def _raw_prediction(extent, *, reverse, frame_width, frame_height, detail="YES"):
    def image_prediction(canonical_side):
        x0 = 4 if canonical_side == "a" else 9
        y0 = 3 if canonical_side == "a" else 6
        return {
            "visibility": "YES",
            "detail": detail,
            "region_pixels": [x0, y0, min(x0 + 24, frame_width), min(y0 + 20, frame_height)],
            "torso_portion": "lateral torso",
            "detail_basis": "spots are separated",
        }

    a_side, b_side = (("b", "a") if reverse else ("a", "b"))
    return json.dumps({
        "a": image_prediction(a_side),
        "b": image_prediction(b_side),
        "same_side": "YES",
        "side_basis": "same flank orientation",
        "common_extent": extent,
        "extent_basis": "shared torso segment" if extent == "YES" else "visible portions differ or remain uncertain",
    })


def _scripted_generator():
    call_count = 0
    extent_by_case = {
        0: "NO", 1: "UNKNOWN", 2: "NO", 3: "NO", 4: "NO",
        5: "YES", 6: "NO", 7: "NO", 8: "NO", 9: "NO", 10: "NO",
    }

    def generate(first, second, prompt):
        nonlocal call_count
        case_index, reverse = call_count // 2, call_count % 2 == 1
        call_count += 1
        assert "Image A is" in prompt and "WIDTH_A" not in prompt
        if case_index == 8 and not reverse:
            return "markdown wrapper: {}"
        extent = extent_by_case[case_index]
        if case_index == 3 and reverse:
            extent = "UNKNOWN"
        frame_width, frame_height = first.width, first.height
        return _raw_prediction(
            extent, reverse=reverse, frame_width=frame_width,
            frame_height=frame_height,
            detail="NO" if case_index == 3 and reverse else "YES",
        )
    return generate


def _snapshot(folder):
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in folder.rglob("*") if path.is_file()
    }


def test_synthetic_run_maps_regions_selects_challenges_and_rebuilds_read_only_report(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    _input_fixture(input_folder)
    before_input = _snapshot(input_folder)
    output = tmp_path / "run"
    report = producer.run_producer(input_folder, output, tmp_path / "cache", generate=_scripted_generator())

    run = json.loads((output / "run.json").read_text())
    predictions = json.loads((output / "predictions.json").read_text())
    assert run["status"] == "COMPLETED"
    assert run["execution_mode"] == "SOFTWARE_TEST_ONLY"
    assert report["counts"]["planned_calls"] == 24
    assert report["counts"]["calls_by_status"] == {
        "VALID": 21, "INVALID_OUTPUT": 1, "FAILED": 0,
        "NOT_RUN": 0, "INPUT_FAILURE": 2,
    }
    assert report["counts"]["input_failure_case_count"] == 1
    assert report["selection"]["stream_case_ids"] == ["stream-0"]
    assert report["selection"]["challenge_case_ids"] == [
        "n-a", "n-b", "n-c", "n-d", "n-e", "u-a",
    ]
    assert "stream-0" not in report["selection"]["challenge_case_ids"]
    assert report["selection"]["challenge_not_pooled_with_stream"] is True
    assert report["reverse_order_consistency"]["categorically_inconsistent_case_count"] == 1
    bad_order = next(
        case for case in report["reverse_order_consistency"]["cases"]
        if case["case_id"] == "order-bad"
    )
    assert bad_order["categorical_mismatches"] == ["detail_a", "detail_b", "common_extent"]
    assert predictions["cases"][0]["forward"]["prediction"]["a"]["region_normalized"] == pytest.approx(
        [4 / 84, 3 / 56, 28 / 84, 23 / 56],
    )
    assert predictions["cases"][8]["forward"]["frame_transforms"]["images"]
    assert predictions["cases"][8]["forward"]["status"] == "INVALID_OUTPUT"
    assert predictions["cases"][0]["reverse"]["mapped_prediction"]["a"]["region_normalized"] == pytest.approx(
        [4 / 84, 3 / 56, 28 / 84, 23 / 56],
    )
    assert (output / "protocol.txt").read_bytes() == (input_folder / "protocol.txt").read_bytes()
    assert _snapshot(input_folder) == before_input

    before_report = _snapshot(output)
    original_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch.") or name == "transformers" or name.startswith("transformers."):
            raise AssertionError("saved report imported model runtime code")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", guard)
        assert producer.regenerate_producer_report(output) == report
    assert _snapshot(output) == before_report
    with pytest.raises(FileExistsError):
        producer.run_producer(input_folder, output, tmp_path / "cache", generate=_scripted_generator())


@pytest.mark.parametrize(
    "region,match",
    [
        ([0, 0, 85, 10], "outside"),
        ([5, 5, 5, 8], "outside"),
        ([0, 0, True, 8], "finite numeric"),
    ],
)
def test_strict_region_bounds_reject_invalid_model_output(region, match):
    scales = [
        {"frame_width": 84, "frame_height": 56, "native_width": 30, "native_height": 20,
         "scale_x_native_per_frame_pixel": 30 / 84, "scale_y_native_per_frame_pixel": 20 / 56},
        {"frame_width": 84, "frame_height": 56, "native_width": 34, "native_height": 23,
         "scale_x_native_per_frame_pixel": 34 / 84, "scale_y_native_per_frame_pixel": 23 / 56},
    ]
    value = json.loads(_raw_prediction("YES", reverse=False, frame_width=84, frame_height=56))
    value["a"]["region_pixels"] = region
    with pytest.raises(ValueError, match=match):
        producer._validate_prediction(json.dumps(value), scales)


def test_duplicate_json_keys_and_structural_extent_constraints_are_rejected():
    scales = [
        {"frame_width": 84, "frame_height": 56, "native_width": 30, "native_height": 20,
         "scale_x_native_per_frame_pixel": 30 / 84, "scale_y_native_per_frame_pixel": 20 / 56},
        {"frame_width": 84, "frame_height": 56, "native_width": 34, "native_height": 23,
         "scale_x_native_per_frame_pixel": 34 / 84, "scale_y_native_per_frame_pixel": 23 / 56},
    ]
    with pytest.raises(ValueError, match="duplicate JSON key"):
        producer._validate_prediction('{"a": {}, "a": {}}', scales)
    value = json.loads(_raw_prediction("YES", reverse=False, frame_width=84, frame_height=56))
    value["same_side"] = "NO"
    with pytest.raises(ValueError, match="structurally NO"):
        producer._validate_prediction(json.dumps(value), scales)


def test_runtime_failure_is_saved_and_reraised_with_remaining_calls_not_run(tmp_path):
    input_folder = tmp_path / "input"
    _input_fixture(input_folder)
    output = tmp_path / "failed-run"
    calls = 0

    def fail_on_second_call(first, second, prompt):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic generation failure")
        return _raw_prediction("NO", reverse=False, frame_width=first.width, frame_height=first.height)

    with pytest.raises(RuntimeError, match="synthetic generation failure"):
        producer.run_producer(input_folder, output, tmp_path / "cache", generate=fail_on_second_call)
    run = json.loads((output / "run.json").read_text())
    predictions = json.loads((output / "predictions.json").read_text())
    assert run["status"] == "FAILED"
    assert run["failure"]["type"] == "RuntimeError"
    assert predictions["cases"][0]["forward"]["status"] == "VALID"
    assert predictions["cases"][0]["reverse"]["status"] == "FAILED"
    assert predictions["cases"][1]["forward"]["status"] == "NOT_RUN"
    assert (output / "report.json").is_file()
    report = producer.regenerate_producer_report(output)
    assert report["counts"]["calls_by_status"]["FAILED"] == 1
    assert report["counts"]["not_run_count"] == 20
    assert report["selection"]["challenge_status"] == "NOT_FIXED"


def test_input_rejects_traversal_and_protocol_hash_mismatch(tmp_path):
    input_folder = tmp_path / "input"
    manifest = _input_fixture(input_folder)
    manifest["cases"][0]["images"]["a"]["path"] = "../outside.png"
    (input_folder / "input.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="stay inside"):
        producer.load_producer_input(input_folder)

    other = tmp_path / "other-input"
    _input_fixture(other)
    (other / "protocol.txt").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="protocol.txt"):
        producer.load_producer_input(other)


@pytest.mark.parametrize("name", ["input.json", "prompt.txt", "protocol.txt"])
def test_input_sidecar_symlink_cannot_read_outside_input_root(tmp_path, name):
    input_folder = tmp_path / "input"
    _input_fixture(input_folder)
    sidecar = input_folder / name
    outside = tmp_path / "outside" / name
    outside.parent.mkdir()
    outside.write_bytes(sidecar.read_bytes())
    sidecar.unlink()
    sidecar.symlink_to(outside)

    with pytest.raises(ValueError, match=f"{name} resolves outside"):
        producer.load_producer_input(input_folder)


@pytest.mark.parametrize("alias_kind", ["symlink", "hardlink"])
def test_input_rejects_file_aliases_for_pair_endpoints(tmp_path, alias_kind):
    input_folder = tmp_path / "input"
    manifest = _input_fixture(input_folder)
    images = manifest["cases"][0]["images"]
    source = images["a"]
    alias = input_folder / "alias.png"
    if alias_kind == "symlink":
        alias.symlink_to(input_folder / source["path"])
    else:
        os.link(input_folder / source["path"], alias)
    images["b"].update(
        path=alias.name, sha256=source["sha256"], width=source["width"], height=source["height"],
    )
    (input_folder / "input.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="endpoints must be distinct"):
        producer.load_producer_input(input_folder)


def test_all_input_failures_do_not_run_preflight_or_load_a_model(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    manifest = _input_fixture(input_folder)
    failure_case = manifest["cases"][-1]
    manifest["cases"] = [failure_case]
    (input_folder / "input.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        producer, "preflight",
        lambda: pytest.fail("all-input-failure run must not inspect or load the model"),
    )
    output = tmp_path / "failed-input-run"
    report = producer.run_producer(input_folder, output, tmp_path / "cache")
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "COMPLETED"
    assert run["model_loaded"] is False
    assert run["preflight"] is None
    assert report["counts"]["input_failure_call_count"] == 2
    assert report["selection"]["challenge_status"] == "FIXED"
    assert report["selection"]["challenge_case_ids"] == []


def test_module_import_does_not_import_model_runtime(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(producer.ROOT / "src")
    check = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.') or name == 'transformers' or name.startswith('transformers.'):
        raise AssertionError('model runtime imported during module import')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import pferi.annotation_producer
"""
    result = subprocess.run(
        [sys.executable, "-c", check], cwd=producer.ROOT, env=env,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_bundled_cli_uses_sibling_source_and_rejects_missing_source(tmp_path):
    stale_site = tmp_path / "installed-site-packages"
    stale_package = stale_site / "pferi"
    stale_package.mkdir(parents=True)
    (stale_package / "__init__.py").write_text("", encoding="utf-8")
    (stale_package / "annotation_producer.py").write_text(
        "raise RuntimeError('stale installed producer imported')\n", encoding="utf-8",
    )
    script = producer.ROOT / "scripts/run_annotation_producer.py"
    check = """
import runpy
import sys
from pathlib import Path
runpy.run_path(sys.argv[1], run_name='producer_cli_bootstrap_test')
import pferi.annotation_producer as producer
print(Path(producer.__file__).resolve())
print(producer.ROOT)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(stale_site)
    result = subprocess.run(
        [sys.executable, "-c", check, str(script)], cwd=tmp_path,
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert str((producer.ROOT / "src/pferi/annotation_producer.py").resolve()) in result.stdout
    assert str(producer.ROOT.resolve()) in result.stdout
    assert "stale installed producer imported" not in result.stderr

    orphan_script = tmp_path / "orphan/scripts/run_annotation_producer.py"
    orphan_script.parent.mkdir(parents=True)
    orphan_script.write_bytes(script.read_bytes())
    missing_source = subprocess.run(
        [sys.executable, str(orphan_script), "--help"], cwd=tmp_path,
        env=env, capture_output=True, text=True,
    )
    assert missing_source.returncode != 0
    assert "requires the sibling src/pferi source package" in missing_source.stderr
    assert "stale installed producer imported" not in missing_source.stderr


def test_cli_preflight_uses_structured_runtime_report_without_loading_a_model(monkeypatch, capsys):
    script_path = Path(producer.ROOT) / "scripts/run_annotation_producer.py"
    spec = importlib.util.spec_from_file_location("run_annotation_producer_for_test", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "preflight", lambda: {"ready": True, "model_loaded": False})
    assert module.main(["preflight"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ready": True, "model_loaded": False}
    monkeypatch.setattr(module, "preflight", lambda: {"ready": False, "model_loaded": False})
    assert module.main(["preflight"]) == 1


def test_fractional_pixel_bounds_preserve_the_requested_coordinate_frame():
    scale = {"frame_width": 84, "frame_height": 56, "native_width": 30, "native_height": 20,
             "scale_x_native_per_frame_pixel": 30 / 84, "scale_y_native_per_frame_pixel": 20 / 56}
    value = json.loads(_raw_prediction("YES", reverse=False, frame_width=84, frame_height=56))
    value["a"]["region_pixels"] = [0.5, 1.5, 12.5, 20.5]
    result = producer._validate_prediction(json.dumps(value), [scale, scale])
    assert result["a"]["region_pixels"] == [0.5, 1.5, 12.5, 20.5]
    assert result["a"]["region_normalized"] == pytest.approx([0.5 / 84, 1.5 / 56, 12.5 / 84, 20.5 / 56])
    value["a"]["region_pixels"][0] = float("inf")
    with pytest.raises(ValueError):
        producer._validate_prediction(json.dumps(value), [scale, scale])
