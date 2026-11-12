import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_risk.py"


def _cli():
    spec = importlib.util.spec_from_file_location("risk_preparation_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stage", ["catalog", "nominate"])
def test_public_metadata_command_uses_an_external_60_second_worker(tmp_path, monkeypatch, capsys, stage):
    cli = _cli()
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return subprocess.CompletedProcess(command, 0, '{"status":"checked"}\n', "")

    monkeypatch.setattr(cli.subprocess, "run", run)
    assert cli.main([stage, "--output", str(tmp_path / stage)]) == 0
    assert calls[0][0][-1] == "--worker"
    assert calls[0][1]["timeout"] == 60
    assert json.loads(capsys.readouterr().out) == {"status": "checked"}


def test_extract_timeout_is_recorded_even_if_child_wrote_output(tmp_path, monkeypatch):
    cli = _cli()
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "plan.json").write_text(json.dumps({"extraction_max_seconds": 17}))
    output = tmp_path / "scores"
    calls = []

    def run(command, **options):
        assert options["timeout"] == 17
        output.mkdir()
        (output / "run.json").write_text('{"status":"COMPLETED"}')
        raise subprocess.TimeoutExpired(command, 17)

    def record(folder, stage, seconds):
        calls.append((folder, stage, seconds))
        return {"status": "INCOMPLETE"}

    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli, "record_risk_timeout", record)
    assert cli.main(["extract", "--plan", str(plan), "--output", str(output)]) == 124
    assert calls == [(output, "extract", 17)]


@pytest.mark.parametrize("seconds", [True, 0, 601])
def test_extract_rejects_an_unbounded_or_invalid_budget_before_start(tmp_path, monkeypatch, seconds):
    cli = _cli()
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "plan.json").write_text(json.dumps({"extraction_max_seconds": seconds}))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("child must not start"))
    with pytest.raises(ValueError, match="extraction_max_seconds"):
        cli.main(["extract", "--plan", str(plan), "--output", str(tmp_path / "scores")])


def test_public_command_refuses_an_existing_output_before_start(tmp_path, monkeypatch):
    cli = _cli()
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("child must not start"))
    with pytest.raises(FileExistsError):
        cli.main(["catalog", "--output", str(output)])


def test_child_failure_keeps_exit_code_and_error_context(tmp_path, monkeypatch, capsys):
    cli = _cli()
    monkeypatch.setattr(
        cli.subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 3, "", "invalid source binding\n"),
    )
    assert cli.main(["catalog", "--output", str(tmp_path / "catalog")]) == 3
    assert "invalid source binding" in capsys.readouterr().err
