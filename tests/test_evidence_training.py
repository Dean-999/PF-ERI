import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from pferi import evidence_training
from pferi.data.evidence import SOURCE_COMPONENT_PROTOCOL
from pferi.evidence import (
    EVIDENCE_COMPONENTS, RegionFactorizedEvidence, load_region_evidence_checkpoint,
)
from test_evidence_model import _region_model, _region_sample


def _source():
    samples = [_region_sample(offset=value) for value in (0, 11, 37)]
    samples[1] = _region_sample(offset=11, regions=(None, None))
    for index, sample in enumerate(samples):
        sample["source"] = {"case_id": f"synthetic-{index}", "assessor_id": "synthetic"}
        sample["targets"] = dict.fromkeys(EVIDENCE_COMPONENTS, "YES")
    samples[0]["targets"]["detail_a"] = "UNKNOWN"
    samples[1]["targets"].update({"visibility_a": "NO", "visibility_b": "UNKNOWN",
                                    "same_side": "NO", "detail_a": None,
                                    "detail_b": None, "common_extent": None})
    samples[2]["targets"]["common_extent"] = "UNKNOWN"
    samples[2]["targets"]["visibility_a"] = None
    return {
        "protocol": SOURCE_COMPONENT_PROTOCOL, "samples": samples,
        "training_run_admitted": True, "independent_references_created": False,
        "audit": {"inputs": {}, "input_manifest_sha256": hashlib.sha256(b"synthetic").hexdigest(),
                  "config_sha256": hashlib.sha256(b"synthetic-config").hexdigest(),
                  "implementation_sha256": {"synthetic": hashlib.sha256(b"fixture").hexdigest()}},
    }


def _config():
    return {"hidden_dimension": 7, "seed": 43, "steps": 2, "chunk_size": 1,
            "learning_rate": 0.001, "weight_decay": 0.01, "max_seconds": 30}


MODEL_SPEC = {"condition": "INJECTED_SYNTHETIC_TEST_ONLY", "dimension": 2152}


def _run(tmp_path):
    original, _ = _region_model()
    before = {name: value.clone() for name, value in original.encoder.state_dict().items()}
    data = _source()
    output = tmp_path / "fit"
    report = evidence_training.run_evidence_training(
        (original.processor, original.encoder), data, output,
        model_spec=MODEL_SPEC, config=_config(),
    )
    assert all(torch.equal(value, before[name]) for name, value in original.encoder.state_dict().items())
    return original, data, output, report


def test_injected_training_checkpoint_predictions_and_report_replay(tmp_path, monkeypatch):
    original, data, output, report = _run(tmp_path)
    assert report == json.loads((output / "report.json").read_text())
    assert report["status"] == "COMPLETED_SOURCE_FIT"
    assert report["execution"]["completed_steps"] == 2
    assert report["components"]["common_extent"]["state_support"] == {"YES": 1, "NO": 0, "UNKNOWN": 1}
    assert report["components"]["common_extent"]["unsupported_states"] == ["NO"]
    assert report["components"]["common_extent"]["excluded_target_count"] == 1
    assert report["components"]["common_extent"]["unavailable_count"] == 1
    assert report["components"]["detail_a"]["state_support"]["UNKNOWN"] == 1
    assert not report["independent_evaluation"]
    assert report["semantic_validity"] == report["fixed_M_utility"] == "NOT_EVALUATED"
    assert report["first_condition_screen"] == "NOT_EVALUATED_NO_CHECK_ROLE"
    run = json.loads((output / "run.json").read_text())
    assert len(run["history"]) == 2
    assert run["input_manifest"]["source_audit_provenance"]["config_sha256"] == data["audit"]["config_sha256"]
    assert run["input_manifest"]["source_audit_provenance"]["implementation_sha256"] == data["audit"]["implementation_sha256"]
    assert run["predictions"]["logits"][1][1] is None
    assert run["predictions"]["logits"][1][5] is None
    for field in ("config", "input_manifest"):
        assert run[field + "_sha256"] == hashlib.sha256(json.dumps(run[field], sort_keys=True).encode()).hexdigest()
    for name, digest in run["implementation_sha256"].items():
        assert hashlib.sha256((evidence_training.ROOT / name).read_bytes()).hexdigest() == digest
    restored = RegionFactorizedEvidence((original.processor, original.encoder), hidden_dimension=7)
    load_region_evidence_checkpoint(output / "checkpoint.pt", restored, MODEL_SPEC)
    restored.eval()
    prediction = restored(data["samples"])
    for row, saved in enumerate(run["predictions"]["logits"]):
        for column, scores in enumerate(saved):
            if scores is not None:
                torch.testing.assert_close(prediction["logits"][row, column], torch.tensor(scores), rtol=1e-5, atol=1e-6)

    def forbidden(*args, **kwargs):
        raise AssertionError("saved report attempted encoder execution")

    monkeypatch.setattr(original.encoder, "forward", forbidden)
    assert evidence_training.regenerate_evidence_report(output) == report
    before = {path: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(FileExistsError):
        evidence_training.run_evidence_training(
            (original.processor, original.encoder), data, output, model_spec=MODEL_SPEC, config=_config(),
        )
    assert all(path.read_bytes() == content for path, content in before.items())


def test_unadmitted_source_fails_before_output_or_injected_model_work(tmp_path, monkeypatch):
    data = _source()
    data["training_run_admitted"] = False

    def forbidden(*args, **kwargs):
        raise AssertionError("unadmitted input reached fitting")

    monkeypatch.setattr(evidence_training, "fit_region_evidence", forbidden)
    output = tmp_path / "blocked"
    with pytest.raises(ValueError, match="HOLD"):
        evidence_training.run_evidence_training(None, data, output, model_spec=MODEL_SPEC, config=_config())
    assert not output.exists() and data["training_run_admitted"] is False


@pytest.mark.parametrize("error,status", [(TimeoutError("synthetic deadline"), "INCOMPLETE"),
                                        (FloatingPointError("synthetic nonfinite loss"), "FAILED")])
def test_failure_is_recorded_and_reraised_without_successful_checkpoint(tmp_path, monkeypatch, error, status):
    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(evidence_training, "fit_region_evidence", failing)
    output = tmp_path / "failure"
    with pytest.raises(type(error), match=str(error)):
        evidence_training.run_evidence_training(None, _source(), output, model_spec=MODEL_SPEC, config=_config())
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == status
    assert run["failure"] == {"stage": "fit", "type": type(error).__name__, "message": str(error)}
    assert run["execution"]["completed_steps"] is None
    assert not (output / "checkpoint.pt").exists()
    report = evidence_training.regenerate_evidence_report(output)
    assert report["status"] == status
    assert report["components"] is report["macro_fitting_ce"] is report["checkpoint"] is None


@pytest.mark.parametrize("mutation,message", [
    ("availability", "boolean Nx6"), ("unavailable_logits", "must remain null"),
    ("observed_unavailable", "region availability contract"),
    ("missing_region_available", "region availability contract"),
    ("always_computed_unavailable", "region availability contract"),
    ("config", "config hash differs"), ("checkpoint", "checkpoint differs"),
])
def test_saved_report_rejects_inconsistent_artifacts(tmp_path, mutation, message):
    _, _, output, _ = _run(tmp_path)
    path = output / "run.json"
    run = json.loads(path.read_text())
    if mutation == "availability":
        run["predictions"]["available"][0][0] = 1
    elif mutation == "unavailable_logits":
        run["predictions"]["logits"][1][1] = [0, 0, 0]
    elif mutation == "observed_unavailable":
        run["predictions"]["available"][0][0] = False
        run["predictions"]["logits"][0][0] = None
    elif mutation == "missing_region_available":
        run["predictions"]["available"][1][1] = True
        run["predictions"]["logits"][1][1] = [0, 0, 0]
    elif mutation == "always_computed_unavailable":
        run["predictions"]["available"][2][0] = False
        run["predictions"]["logits"][2][0] = None
    elif mutation == "config":
        run["config"]["seed"] += 1
    else:
        (output / "checkpoint.pt").write_bytes(b"changed")
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match=message):
        evidence_training.regenerate_evidence_report(output)


def _inspector():
    path = Path(__file__).resolve().parents[1] / "scripts/train_evidence.py"
    spec = importlib.util.spec_from_file_location("evidence_training_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_check_and_report_load_no_checkpoint_and_admit_no_training(tmp_path, monkeypatch, capsys):
    inspector = _inspector()
    data = _source()
    data["training_run_admitted"] = False
    monkeypatch.setattr(inspector, "load_evidence_development", lambda *args: data)
    assert inspector.main(["check", "--review-folder", "synthetic"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["status"] == "HOLD" and checked["training_run_admitted"] is False
    assert checked["component_state_counts"]["common_extent"]["NO"] == 0
    _, _, output, report = _run(tmp_path)
    assert inspector.main(["report", "--run", str(output)]) == 0
    assert json.loads(capsys.readouterr().out) == report
    for args in (["train"], ["check"], ["report"]):
        with pytest.raises(SystemExit):
            inspector.main(args)


def test_invalid_run_configuration_is_visible_before_output(tmp_path):
    config = _config()
    config.pop("steps")
    with pytest.raises(ValueError, match="exactly"):
        evidence_training.run_evidence_training(None, _source(), tmp_path / "invalid",
                                                model_spec=MODEL_SPEC, config=config)
    config = _config()
    config["max_seconds"] = False
    with pytest.raises(ValueError, match="max_seconds"):
        evidence_training.run_evidence_training(None, _source(), tmp_path / "invalid",
                                                model_spec=MODEL_SPEC, config=config)
    assert not (tmp_path / "invalid").exists()


def _partial_files(tmp_path):
    import copy
    from pferi.data.evidence import COMPONENT_FIELDS, COMPONENT_STATES, source_component_target
    from pferi.data.review_answers import inspect_evidence_group_capacity
    from pferi.data.core import sha256_file
    from test_review_answers import _group_capacity_source

    config, audit_path, check_path, metadata = _group_capacity_source(tmp_path)
    audit = json.loads(audit_path.read_text())
    template = audit["observations"][0]
    observations, metadata_lines = [], ["path,source,unique_name,encounter,mask,pose"]
    for index in range(6):
        observation = copy.deepcopy(template)
        observation["case_id"] = observation["source_case_id"] = f"case-{index}"
        for side in ("a", "b"):
            identifier = f"case-{index}-{side}"
            image = observation["images"][side]
            image.update({"image_id": identifier, "source_path": identifier + ".jpg",
                          "individual_id": "identity-" + identifier, "encounter_id": "enc-" + identifier,
                          "source_image_sha256": hashlib.sha256(identifier.encode()).hexdigest()})
            metadata_lines.append(f"{identifier}.jpg,snpa,identity-{identifier},enc-{identifier},synthetic,")
        for field in COMPONENT_FIELDS:
            observation["components"][field]["state"] = COMPONENT_STATES[index % 3]
        observations.append(observation)
    metadata.write_text("\n".join(metadata_lines) + "\n")
    config.write_text(config.read_text() + f"  model_cache: {tmp_path / 'cache'}\n")
    audit["inputs"]["metadata_csv"]["sha256"] = sha256_file(metadata)
    audit["inputs"]["resources_config"]["sha256"] = sha256_file(config)
    audit["input_manifest_sha256"] = hashlib.sha256(
        json.dumps(audit["inputs"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    audit["config_sha256"] = sha256_file(config)
    audit["observations"] = observations
    states = {field: {state: sum(row["components"][field]["state"] == state for row in observations)
                      for state in COMPONENT_STATES} for field in COMPONENT_FIELDS}
    audit["component_support"] = {field: {"source_applicable": {"observation_count": 6},
        "source_applicable_by_state": {state: {"observation_count": count} for state, count in values.items()}}
        for field, values in states.items()}
    samples = []
    for observation in observations:
        sample = source_component_target(observation)
        sample["input_bindings"] = copy.deepcopy(observation["images"])
        samples.append(sample)
    check = {key: audit[key] for key in ("inputs", "input_manifest_sha256", "config_sha256",
                                       "generated_at_utc", "git_commit", "implementation_sha256")}
    check.update({"schema_version": "pferi.evidence_development_check.1", "status": "DATA_TARGET_LOSS_CHAIN_PASSED",
                  "pipeline_version": SOURCE_COMPONENT_PROTOCOL, "samples": samples,
                  "component_counts": dict.fromkeys(COMPONENT_FIELDS, 6), "component_state_counts": states})
    audit_path.write_text(json.dumps(audit))
    check_path.write_text(json.dumps(check))
    capacity_path = tmp_path / "capacity.json"
    capacity_path.write_text(json.dumps(inspect_evidence_group_capacity(config, audit_path, check_path)))
    return config, audit_path, check_path, capacity_path


def _prepared(tmp_path):
    paths = _partial_files(tmp_path)
    folder = tmp_path / "partial"
    plan = evidence_training.prepare_partial_evidence(*paths, folder)
    return folder, plan


def _grant(tmp_path, monkeypatch):
    document = tmp_path / "synthetic-permission.txt"
    document.write_text("Synthetic unit-test input, never a real checkpoint permission.")
    from pferi.matcher import MIEWID_MODEL_ID, MIEWID_MODEL_REVISION
    path = tmp_path / "resource.json"
    basis = {"status": "VERIFIED", "model_id": MIEWID_MODEL_ID, "revision": MIEWID_MODEL_REVISION,
             "verified_uses": list(evidence_training.REQUIRED_USES),
             "evidence": [{"path": str(document), "sha256": hashlib.sha256(document.read_bytes()).hexdigest()}]}
    path.write_text(json.dumps({"literature_package": {"resource_terms": {"execution_permission": basis}}}))
    monkeypatch.setattr(evidence_training, "RESOURCE_RECORD_PATH", path)
    return path


def _owner_authorization(folder, plan, tmp_path, monkeypatch):
    from pferi.matcher import MIEWID_MODEL_ID, MIEWID_MODEL_REVISION
    plan_digest = evidence_training.sha256_file(folder / "plan.json")
    path = tmp_path / "owner-execution.json"
    implementation = {name: evidence_training.sha256_file(evidence_training.ROOT / name)
                      for name in evidence_training.PARTIAL_IMPLEMENTATION_FILES}
    authorization = {
        "status": "AUTHORIZED_INTERNAL_RESEARCH_PENDING_TERMS",
        "plan_sha256": plan_digest,
        "config_sha256": plan["config_sha256"],
        "model_id": MIEWID_MODEL_ID,
        "revision": MIEWID_MODEL_REVISION,
        "scope": ["probe", "train"],
        "max_seconds": {"probe": 120, "train": 600},
        "steps": 100,
        "training_output_path": str((folder.resolve() / "run").resolve()),
        "amended_files": list(evidence_training.AUTHORIZED_AMENDED_FILES),
        "implementation_sha256": implementation,
        "human_instruction": "Owner authorized one bounded internal research probe and fit while terms remain pending.",
        "authorized_at_utc": "2026-10-29T00:00:00+00:00",
    }
    path.write_text(json.dumps({"literature_package": {"resource_terms": {
        "owner_execution_authorization": authorization,
    }}}))
    monkeypatch.setattr(evidence_training, "RESOURCE_RECORD_PATH", path)
    return authorization


def _inject_role_loader(plan, monkeypatch):
    import copy
    from pferi.data import review_answers
    samples = []
    for index, row in enumerate(plan["observations"]):
        sample = copy.deepcopy(row["source_sample"])
        sample["images"] = _region_sample(offset=index * 17)["images"]
        samples.append(sample)
    check = json.loads(Path(plan["input_manifest"]["development_check"]["path"]).read_text())
    data = {"protocol": SOURCE_COMPONENT_PROTOCOL, "samples": samples, "training_run_admitted": False,
            "audit": {"input_manifest_sha256": plan["source_input_manifest_sha256"], "inputs": check["inputs"]}}
    monkeypatch.setattr(review_answers, "load_evidence_development", lambda *args: data)
    return data


def _saved_partial_run(tmp_path, monkeypatch, *, contradictory_input=False):
    folder, plan = _prepared(tmp_path)
    _inject_role_loader(plan, monkeypatch)
    _, digest = evidence_training._load_partial_plan(folder)
    roles = evidence_training._partial_role_data(plan, digest)
    if contradictory_input:
        sample = roles["FIT"]["samples"][0]
        sample["images"]["b"] = sample["images"]["a"]
        sample["regions"]["b"] = [0.0, 0.0, 0.5, 1.0]
        sample["targets"]["visibility_a"] = "YES"
        sample["targets"]["visibility_b"] = "NO"
        no_region = roles["FIT"]["samples"][-1]
        no_region["regions"]["a"] = None
        no_region["targets"]["detail_a"] = None
        no_region["targets"]["visibility_a"] = "YES"
    model, _ = _region_model()
    output = tmp_path / "saved-fit"
    report = evidence_training.run_evidence_training(
        (model.processor, model.encoder), roles["FIT"], output, model_spec=MODEL_SPEC,
        config=plan["config"], check_data=roles["CHECK"],
    )
    return output, report


def test_partial_preparation_freezes_balanced_roles_and_stops_before_unlicensed_model(tmp_path, monkeypatch):
    folder, plan = _prepared(tmp_path)
    assert len(plan["allocation"]["fit_group_ids"]) == len(plan["allocation"]["check_group_ids"]) == 3
    assert plan["trainable_parameters"] == 144385 and plan["extent_status"] == "NOT_TRAINED"
    assert len(plan["observations"]) == 6
    assert {row["source_sample"]["targets"]["common_extent"] for row in plan["observations"]} == {"YES", "NO", "UNKNOWN"}
    from pferi import matcher
    calls = []
    monkeypatch.setattr(matcher, "load_miewid_model", lambda *args: calls.append(True))
    readiness = evidence_training.check_partial_evidence(folder)
    assert readiness["status"] == "HOLD" and "CHECKPOINT_USE_BASIS_UNRESOLVED" in readiness["blockers"]
    with pytest.raises(ValueError, match="HOLD"):
        evidence_training.probe_partial_evidence(folder)
    with pytest.raises(ValueError, match="HOLD"):
        evidence_training.train_partial_evidence(folder, tmp_path / "fit")
    assert calls == [] and not (tmp_path / "fit").exists()
    with pytest.raises(FileExistsError):
        evidence_training.prepare_partial_evidence(*_partial_files(tmp_path), folder)


def test_partial_plan_tampering_and_acknowledgment_cannot_admit_run(tmp_path, monkeypatch):
    folder, plan = _prepared(tmp_path)
    changed = json.loads((folder / "plan.json").read_text())
    changed["observations"][0]["role"] = "FIT" if changed["observations"][0]["role"] == "CHECK" else "CHECK"
    (folder / "plan.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        evidence_training.check_partial_evidence(folder)
    (folder / "plan.json").write_text(json.dumps(plan))
    path = _grant(tmp_path, monkeypatch)
    record = json.loads(path.read_text())
    record["literature_package"]["resource_terms"]["execution_permission"]["evidence"] = []
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="lacks required"):
        evidence_training.check_partial_evidence(folder)


def test_partial_injected_fit_check_reporting_and_legacy_scope_refusal(tmp_path, monkeypatch):
    import copy
    folder, plan = _prepared(tmp_path)
    original_data = _inject_role_loader(plan, monkeypatch)
    _, digest = evidence_training._load_partial_plan(folder)
    roles = evidence_training._partial_role_data(plan, digest)
    assert original_data["training_run_admitted"] is False
    config = {**plan["config"], "steps": 2}
    for data in roles.values():
        data["partial_scope"]["config_sha256"] = evidence_training._json_hash(config)
    repeated = copy.deepcopy(roles["CHECK"]["samples"][0])
    repeated["source"]["assessor_id"] = "second-synthetic-assessor"
    roles["CHECK"]["samples"].append(repeated)
    model, _ = _region_model()
    output = tmp_path / "partial-fit"
    report = evidence_training.run_evidence_training(
        (model.processor, model.encoder), roles["FIT"], output, model_spec=MODEL_SPEC,
        config=config, check_data=roles["CHECK"],
    )
    assert report["schema_version"] == "pferi.evidence_training_report.2"
    assert report["components"]["common_extent"]["status"] == "NOT_TRAINED"
    assert report["check_components"]["common_extent"]["scored_target_count"] == 0
    assert report["components"]["common_extent"]["source_target_count"] == 3
    assert report["first_condition_screen"] == "NOT_EVALUATED_FIXED_PROFILE"
    for head in evidence_training.PARTIAL_EVIDENCE_HEADS:
        assert report["fit_prior_comparison"][head]["fit_only_prior"] == {"YES": 1 / 3, "NO": 1 / 3, "UNKNOWN": 1 / 3}
        assert report["fit_prior_comparison"][head]["check_prior_ce"] == pytest.approx(__import__('math').log(3))
    assert report["check_components"]["same_side"]["state_support"]["YES"] == 2
    assert report == evidence_training.regenerate_evidence_report(output)
    run = json.loads((output / "run.json").read_text())
    assert all(row[5] is None for row in run["predictions"]["logits"] + run["check_predictions"]["logits"])
    payload = torch.load(output / "checkpoint.pt", weights_only=True)
    assert payload["schema_version"] == "pferi.region_evidence_head.checkpoint.2"
    assert not any(name.startswith("common_extent") for name in payload["state_dict"])
    with pytest.raises(ValueError, match="full-mode"):
        evidence_training.run_evidence_training(None, roles["FIT"], tmp_path / "wrong", model_spec=MODEL_SPEC,
                                                config=_config())
    roles["CHECK"]["samples"][0]["partial_group_id"] = roles["FIT"]["samples"][0]["partial_group_id"]
    with pytest.raises(ValueError, match="share a known dependency"):
        evidence_training.run_evidence_training(None, roles["FIT"], tmp_path / "overlap", model_spec=MODEL_SPEC,
                                                config=config, check_data=roles["CHECK"])


def test_user_local_probe_and_fixed_fit_with_synthetic_injection(tmp_path, monkeypatch):
    import numpy as np
    from pferi import matcher
    folder, plan = _prepared(tmp_path)
    _inject_role_loader(plan, monkeypatch)
    _grant(tmp_path, monkeypatch)
    base, _ = _region_model()
    def processor(image):
        return torch.from_numpy(np.asarray(image.resize((440, 440))).copy()).permute(2, 0, 1).float() / 255
    monkeypatch.setattr(matcher, "load_miewid_model", lambda *args: (processor, base.encoder))
    monkeypatch.setattr(matcher, "miewid_model_config", lambda *args: MODEL_SPEC)
    receipt = evidence_training.probe_partial_evidence(folder)
    assert receipt["status"] == "INTERFACE_PARITY_PASSED" and receipt["optimizer_steps"] == 0
    assert receipt["implementation_sha256"] == plan["implementation_sha256"]
    assert receipt["effective_implementation_sha256"] == {
        name: evidence_training.sha256_file(evidence_training.ROOT / name)
        for name in evidence_training.PARTIAL_IMPLEMENTATION_FILES}
    assert receipt["owner_execution_authorization"] is None
    assert receipt["marking_readability"] == "NOT_EVALUATED"
    assert evidence_training.check_partial_evidence(folder)["status"] == "READY_FOR_USER_LOCAL_SOURCE_AGREEMENT_FIT"
    report = evidence_training.train_partial_evidence(folder, tmp_path / "fixed-fit")
    assert report["execution"]["completed_steps"] == 100
    assert report["first_condition_screen"] in ("SOURCE_AGREEMENT_SCREEN_PASSED", "NO_ADVANTAGE_UNDER_FIXED_PARTIAL_CONDITION")
    assert not report["independent_evaluation"]
    with pytest.raises(FileExistsError):
        evidence_training.probe_partial_evidence(folder)


def test_owner_authorization_admits_one_internal_probe_and_canonical_fit_with_unresolved_terms(tmp_path, monkeypatch):
    import numpy as np
    from pferi import matcher
    folder, plan = _prepared(tmp_path)
    for name in evidence_training.AUTHORIZED_AMENDED_FILES:
        plan["implementation_sha256"][name] = "0" * 64
    (folder / "plan.json").write_text(json.dumps(plan))
    _inject_role_loader(plan, monkeypatch)
    authorization = _owner_authorization(folder, plan, tmp_path, monkeypatch)
    base, _ = _region_model()

    def processor(image):
        return torch.from_numpy(np.asarray(image.resize((440, 440))).copy()).permute(2, 0, 1).float() / 255

    monkeypatch.setattr(matcher, "load_miewid_model", lambda *args: (processor, base.encoder))
    monkeypatch.setattr(matcher, "miewid_model_config", lambda *args: MODEL_SPEC)
    readiness = evidence_training.check_partial_evidence(folder)
    assert readiness["status"] == "HOLD" and readiness["internal_execution_authorized"]
    assert readiness["resource_basis"]["status"] == "UNRESOLVED"
    assert readiness["resource_basis"]["evidence"] == []
    assert readiness["owner_execution_authorization"] == authorization

    receipt = evidence_training.probe_partial_evidence(folder)
    assert receipt["owner_execution_authorization"] == authorization
    assert receipt["effective_implementation_sha256"] == authorization["implementation_sha256"]
    readiness = evidence_training.check_partial_evidence(folder)
    assert readiness["status"] == "READY_FOR_INTERNAL_RESEARCH_PENDING_TERMS"
    assert readiness["resource_basis"]["status"] == "UNRESOLVED"

    report = evidence_training.train_partial_evidence(folder, folder / "run")
    assert report["execution"]["completed_steps"] == 100
    run = json.loads((folder / "run/run.json").read_text())
    scope = run["input_manifest"]["partial_scope"]
    assert scope["resource_basis"]["status"] == "UNRESOLVED"
    assert scope["owner_execution_authorization"] == authorization
    assert scope["effective_implementation_sha256"] == authorization["implementation_sha256"]


@pytest.mark.parametrize("binding", ["plan_sha256", "config_sha256", "scope"])
def test_owner_authorization_binding_mismatch_never_loads_model(tmp_path, monkeypatch, binding):
    from pferi import matcher
    folder, plan = _prepared(tmp_path)
    _inject_role_loader(plan, monkeypatch)
    _owner_authorization(folder, plan, tmp_path, monkeypatch)
    record = json.loads(evidence_training.RESOURCE_RECORD_PATH.read_text())
    changed = record["literature_package"]["resource_terms"]["owner_execution_authorization"]
    if binding == "scope":
        changed["scope"] = ["probe"]
    else:
        changed[binding] = "0" * 64
    evidence_training.RESOURCE_RECORD_PATH.write_text(json.dumps(record))
    calls = []
    monkeypatch.setattr(matcher, "load_miewid_model", lambda *args: calls.append(True))
    with pytest.raises(ValueError):
        evidence_training.probe_partial_evidence(folder)
    assert calls == []


def test_owner_authorization_rejects_noncanonical_fit_output_before_model_load(tmp_path, monkeypatch):
    from pferi import matcher
    folder, plan = _prepared(tmp_path)
    _inject_role_loader(plan, monkeypatch)
    _owner_authorization(folder, plan, tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(matcher, "load_miewid_model", lambda *args: calls.append(True))
    with pytest.raises(ValueError, match="canonical output path"):
        evidence_training.train_partial_evidence(folder, tmp_path / "other-output")
    assert calls == []


def test_owner_authorization_rejects_drift_outside_amended_runtime_files(tmp_path, monkeypatch):
    folder, plan = _prepared(tmp_path)
    _owner_authorization(folder, plan, tmp_path, monkeypatch)
    original_hash = evidence_training.sha256_file
    with monkeypatch.context() as changed:
        changed.setattr(evidence_training, "sha256_file", lambda path:
                        "0" * 64 if Path(path) == evidence_training.ROOT / "src/pferi/matcher.py"
                        else original_hash(path))
        with pytest.raises(ValueError, match="implementation changed outside"):
            evidence_training.check_partial_evidence(folder)


def test_partial_cli_gate_and_process_timeout_records_are_visible(tmp_path, monkeypatch, capsys):
    folder, _ = _prepared(tmp_path)
    inspector = _inspector()
    def forbidden(*args, **kwargs):
        raise AssertionError("blocked CLI spawned a model process")
    monkeypatch.setattr(inspector.subprocess, "run", forbidden)
    assert inspector.main(["probe", "--plan", str(folder)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "HOLD"
    assert inspector.main(["train", "--plan", str(folder), "--output", str(tmp_path / "fit")]) == 2
    capsys.readouterr()
    failed = evidence_training.record_partial_timeout("probe", folder, None, 120)
    assert failed["status"] == "INCOMPLETE"
    assert "RUNTIME_PROBE_INCOMPLETE" in evidence_training.check_partial_evidence(folder)["blockers"]


def test_cli_internal_authorization_allows_probe_but_not_unqualified_training(tmp_path, monkeypatch, capsys):
    import subprocess
    inspector = _inspector()
    folder = tmp_path / "plan"
    folder.mkdir()
    current = {"status": "HOLD", "resource_basis": {"status": "UNRESOLVED"},
               "internal_execution_authorized": True, "blockers": ["REAL_RUNTIME_NOT_QUALIFIED"]}
    monkeypatch.setattr(inspector, "check_partial_evidence", lambda *args: current)
    calls = []

    def completed(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, '{"status": "probe"}\n', "")

    monkeypatch.setattr(inspector.subprocess, "run", completed)
    assert inspector.main(["probe", "--plan", str(folder)]) == 0
    capsys.readouterr()
    assert calls[0][1]["timeout"] == 120
    assert inspector.main(["train", "--plan", str(folder), "--output", str(tmp_path / "run")]) == 2
    assert len(calls) == 1
    assert json.loads(capsys.readouterr().out)["blockers"] == ["REAL_RUNTIME_NOT_QUALIFIED"]


def test_check_targets_do_not_change_fitted_heads(tmp_path, monkeypatch):
    import copy
    folder, plan = _prepared(tmp_path)
    _inject_role_loader(plan, monkeypatch)
    _, digest = evidence_training._load_partial_plan(folder)
    roles = evidence_training._partial_role_data(plan, digest)
    config = {**plan["config"], "steps": 2}
    for role in roles.values():
        role["partial_scope"]["config_sha256"] = evidence_training._json_hash(config)
    changed_check = copy.deepcopy(roles["CHECK"])
    target_rows = [copy.deepcopy(sample["targets"]) for sample in changed_check["samples"]]
    for index, sample in enumerate(changed_check["samples"]):
        sample["targets"] = target_rows[(index + 1) % len(target_rows)]
    model, _ = _region_model()
    for name, check in (("original-check", roles["CHECK"]), ("changed-check", changed_check)):
        evidence_training.run_evidence_training(
            (model.processor, model.encoder), roles["FIT"], tmp_path / name,
            model_spec=MODEL_SPEC, config=config, check_data=check,
        )
    original = torch.load(tmp_path / "original-check/checkpoint.pt", weights_only=True)["state_dict"]
    changed = torch.load(tmp_path / "changed-check/checkpoint.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(value, changed[name]) for name, value in original.items())


def test_cli_dispatch_enforces_process_caps_without_loading_models(tmp_path, monkeypatch, capsys):
    import subprocess
    inspector = _inspector()
    calls = []
    def completed(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, '{"synthetic": true}\n', '')
    monkeypatch.setattr(inspector.subprocess, "run", completed)
    assert inspector.main(["prepare", "--audit", "synthetic", "--development-check", "synthetic",
                           "--capacity", "synthetic", "--output", str(tmp_path / "prepare")]) == 0
    capsys.readouterr()
    assert calls[0][0][-1] == "--worker" and calls[0][1]["timeout"] == 60
    folder = tmp_path / "probe"
    folder.mkdir()
    monkeypatch.setattr(inspector, "check_partial_evidence", lambda *args: {
        "status": "READY_FOR_USER_LOCAL_SOURCE_AGREEMENT_FIT", "resource_basis": {"status": "VERIFIED"}})
    def expired(command, **kwargs):
        assert kwargs["timeout"] == 120
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])
    monkeypatch.setattr(inspector.subprocess, "run", expired)
    assert inspector.main(["probe", "--plan", str(folder)]) == 124
    assert json.loads(capsys.readouterr().out)["status"] == "INCOMPLETE"
    assert (folder / "runtime_failure.json").exists()


def test_partial_plan_rejects_changed_runtime_code_and_environment(tmp_path, monkeypatch):
    folder, plan = _prepared(tmp_path)
    assert "src/pferi/matcher.py" in plan["implementation_sha256"]
    original_hash = evidence_training.sha256_file
    with monkeypatch.context() as changed:
        changed.setattr(evidence_training, "sha256_file", lambda path:
                        "0" * 64 if Path(path) == evidence_training.ROOT / "src/pferi/matcher.py"
                        else original_hash(path))
        with pytest.raises(ValueError, match="implementation changed"):
            evidence_training.check_partial_evidence(folder)
    with monkeypatch.context() as changed:
        changed.setattr(evidence_training, "_runtime_versions", lambda: {"torch": "changed"})
        with pytest.raises(ValueError, match="runtime environment changed"):
            evidence_training.check_partial_evidence(folder)
    plan["resources_config_path"] = str(tmp_path / "other-config")
    (folder / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="source/config path binding"):
        evidence_training.check_partial_evidence(folder)


@pytest.mark.parametrize("partial", [False, True])
def test_timeout_after_checkpoint_is_incomplete_with_replayable_report(tmp_path, monkeypatch, partial):
    original, _ = _region_model()
    config = _config()
    if partial:
        config["active_heads"] = list(evidence_training.PARTIAL_EVIDENCE_HEADS)
    check_deadline = evidence_training._check_deadline
    def late_timeout(deadline, context):
        if context == "after evidence checkpoint":
            raise TimeoutError("synthetic late checkpoint timeout")
        check_deadline(deadline, context)
    monkeypatch.setattr(evidence_training, "_check_deadline", late_timeout)
    output = tmp_path / "late-timeout"
    with pytest.raises(TimeoutError, match="late checkpoint"):
        evidence_training.run_evidence_training((original.processor, original.encoder), _source(), output,
                                                model_spec=MODEL_SPEC, config=config)
    run = json.loads((output / "run.json").read_text())
    report = json.loads((output / "report.json").read_text())
    assert run["status"] == report["status"] == "INCOMPLETE"
    assert run["checkpoint"] is report["checkpoint"] is None
    assert run["unaccepted_checkpoint"]["status"] == "NOT_ELIGIBLE_INCOMPLETE_RUN"
    assert (output / run["unaccepted_checkpoint"]["path"]).exists()
    assert evidence_training.regenerate_evidence_report(output) == report


def test_process_timeout_invalidates_saved_checkpoint_and_cli_cooperative_timeout(tmp_path, monkeypatch, capsys):
    import subprocess
    _, _, output, _ = _run(tmp_path)
    failure = evidence_training.record_partial_timeout("train", tmp_path, output, 600)
    run = json.loads((output / "run.json").read_text())
    report = json.loads((output / "report.json").read_text())
    assert run["failure"] == failure and report["status"] == "INCOMPLETE"
    assert run["checkpoint"] is report["checkpoint"] is None
    assert run["unaccepted_checkpoint"]["status"] == "NOT_ELIGIBLE_INCOMPLETE_RUN"
    inspector = _inspector()
    monkeypatch.setattr(inspector, "check_partial_evidence", lambda *args: {
        "status": "READY_FOR_USER_LOCAL_SOURCE_AGREEMENT_FIT", "resource_basis": {"status": "VERIFIED"}})
    destination = tmp_path / "child"
    def child_timeout(command, **kwargs):
        destination.mkdir()
        for name in ("run.json", "report.json"):
            (destination / name).write_bytes((output / name).read_bytes())
        return subprocess.CompletedProcess(command, 1, "", "synthetic TimeoutError")
    monkeypatch.setattr(inspector.subprocess, "run", child_timeout)
    assert inspector.main(["train", "--plan", str(tmp_path), "--output", str(destination)]) == 124
    assert json.loads(capsys.readouterr().out)["status"] == "INCOMPLETE"


def test_probe_model_failure_records_terminal_outcome(tmp_path, monkeypatch):
    from pferi import matcher
    folder, plan = _prepared(tmp_path)
    _inject_role_loader(plan, monkeypatch)
    _grant(tmp_path, monkeypatch)
    monkeypatch.setattr(matcher, "miewid_model_config", lambda *args: MODEL_SPEC)
    def failure(*args):
        raise RuntimeError("synthetic loading failure")
    monkeypatch.setattr(matcher, "load_miewid_model", failure)
    with pytest.raises(RuntimeError, match="synthetic loading failure"):
        evidence_training.probe_partial_evidence(folder)
    assert json.loads((folder / "runtime_failure.json").read_text())["status"] == "FAILED"
    assert "RUNTIME_PROBE_INCOMPLETE" in evidence_training.check_partial_evidence(folder)["blockers"]


def test_saved_partial_diagnosis_reports_input_bounds_masks_and_group_losses(tmp_path, monkeypatch):
    import copy
    import math
    output, report = _saved_partial_run(tmp_path, monkeypatch, contradictory_input=True)
    diagnosis = evidence_training.diagnose_evidence_training(output)
    run = json.loads((output / "run.json").read_text())
    fit = diagnosis["roles"]["FIT"]
    visibility = fit["heads"]["visibility"]
    analysis = visibility["identical_input_analysis"]
    assert analysis["conflicting_input_count"] == 1
    assert analysis["conflicts"][0]["target_counts"] == {"YES": 1, "NO": 1, "UNKNOWN": 0}
    assert analysis["unavoidable_empirical_error_count"] == 1
    assert analysis["conditional_entropy_floor_nats"] == pytest.approx(
        2 * math.log(2) / visibility["target_count"])
    assert visibility["true_state_counts"]["UNKNOWN"] > 0
    assert visibility["class_prior_probabilities"]["UNKNOWN"] > 0
    assert fit["visibility_by_region_presence"]["region_absent"]["YES"] == 1
    assert sum(sum(counts.values()) for counts in fit["visibility_by_region_presence"].values()) == visibility["target_count"]
    for role_name, role in diagnosis["roles"].items():
        sample_count = len(run["input_manifest"]["samples"] if role_name == "FIT"
                           else run["check_input_manifest"]["samples"])
        assert sum(role["cohort_observation_counts"].values()) == sample_count
        assert sum(role["assessor_observation_counts"].values()) == sample_count

    fit_manifest = run["input_manifest"]
    saved_sample = fit_manifest["samples"][0]
    side_swapped = {**saved_sample, "images": {"a": saved_sample["images"]["b"],
                                                "b": saved_sample["images"]["a"]}}
    assert evidence_training._diagnostic_input_key(saved_sample, "same_side", None)[0] == \
        evidence_training._diagnostic_input_key(side_swapped, "same_side", None)[0]
    assert evidence_training._diagnostic_input_key(saved_sample, "detail", "a")[0] != \
        evidence_training._diagnostic_input_key(saved_sample, "detail", "b")[0]

    for head in evidence_training.PARTIAL_EVIDENCE_HEADS:
        decomposition = diagnosis["check_group_loss_decomposition"][head]
        reconciliation = decomposition["reconciliation_to_saved_report"]
        assert reconciliation["model_ce_delta"] == pytest.approx(0, abs=1e-12)
        assert reconciliation["fit_prior_ce_delta"] == pytest.approx(0, abs=1e-12)
        assert reconciliation["model_minus_prior_ce_delta"] == pytest.approx(0, abs=1e-12)
        assert len(decomposition["groups"]) == len(diagnosis["roles"]["CHECK"]["heads"][head]["group_state_support"])
        assert sum(row["target_count"] for row in decomposition["groups"]) == decomposition["target_count"]
    assert diagnosis["source"]["config_sha256"] == report["config_sha256"]

    perfect = copy.deepcopy(run["predictions"])
    for position, row in enumerate(run["input_manifest"]["samples"]):
        for slot, field in enumerate(evidence_training.EVIDENCE_COMPONENTS):
            if perfect["available"][position][slot]:
                scores = [0.0, 0.0, 0.0]
                target = row["targets"][field]
                if target is not None:
                    scores[evidence_training.EVIDENCE_STATES.index(target)] = 10.0
                perfect["logits"][position][slot] = scores
    perfect_metrics, _ = evidence_training._diagnostic_role(run["input_manifest"], perfect, "FIT")
    assert all(perfect_metrics["heads"][head]["error_count"] == 0
               and perfect_metrics["heads"][head]["mean_max_confidence_on_errors"] is None
               and perfect_metrics["heads"][head]["mean_true_class_probability_on_errors"] is None
               for head in evidence_training.PARTIAL_EVIDENCE_HEADS)


def test_saved_partial_diagnosis_rejects_report_drift(tmp_path, monkeypatch):
    output, _ = _saved_partial_run(tmp_path, monkeypatch)
    path = output / "report.json"
    report = json.loads(path.read_text())
    report["first_condition_screen"] = "TAMPERED"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="exact replay"):
        evidence_training.diagnose_evidence_training(output)


def test_one_vs_rest_auc_uses_pairwise_rankings_and_half_credit_for_ties():
    observations = [
        {"target": "YES", "log_probabilities": [0.0, -1.0, -2.0]},
        {"target": "YES", "log_probabilities": [0.0, -1.0, -2.0]},
        {"target": "NO", "log_probabilities": [0.0, -1.0, -2.0]},
        {"target": "UNKNOWN", "log_probabilities": [-1.0, 0.0, -2.0]},
    ]
    assert evidence_training._diagnostic_one_vs_rest_auc(observations) == {
        "YES": pytest.approx(0.75), "NO": pytest.approx(1 / 3), "UNKNOWN": pytest.approx(0.5),
    }
    assert evidence_training._diagnostic_one_vs_rest_auc(observations[:2]) == {
        "YES": None, "NO": None, "UNKNOWN": None,
    }


def test_diagnose_cli_emits_json_without_changing_saved_run_artifacts(tmp_path, monkeypatch, capsys):
    output, _ = _saved_partial_run(tmp_path, monkeypatch)
    inspector = _inspector()
    before = {path: path.read_bytes() for path in output.iterdir()}
    assert inspector.main(["diagnose", "--run", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["schema_version"] == evidence_training.DIAGNOSIS_SCHEMA
    assert result["source"]["run_sha256"] == evidence_training.sha256_file(output / "run.json")
    assert result["source"]["report_sha256"] == evidence_training.sha256_file(output / "report.json")
    assert result["diagnostic_implementation_sha256"] == {
        name: evidence_training.sha256_file(evidence_training.ROOT / name)
        for name in evidence_training.DIAGNOSIS_IMPLEMENTATION_FILES}
    assert all(path.read_bytes() == content for path, content in before.items())
