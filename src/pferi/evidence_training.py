"""Injected evidence-head fitting and reproducible source-agreement artifacts."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image

from .data.core import sha256_file
from .data.evidence import SOURCE_COMPONENT_PROTOCOL
from .evidence import (
    EVIDENCE_COMPONENTS, EVIDENCE_STATES, _check_deadline, _safe_metadata,
    evidence_component_loss, fit_region_evidence, make_evidence_targets,
    save_region_evidence_checkpoint, PARTIAL_EVIDENCE_HEADS, partial_evidence_loss,
    encode_evidence_samples,
    _PARTIAL_EVIDENCE_OBJECTIVE,
)
from .io import _atomic_write_json


ROOT = Path(__file__).resolve().parents[2]
RUN_SCHEMA = "pferi.evidence_training_run.1"
REPORT_SCHEMA = "pferi.evidence_training_report.1"
METHOD_VERSION = "pferi.evidence_training.1"
CONFIG_FIELDS = {
    "hidden_dimension", "seed", "steps", "chunk_size", "learning_rate",
    "weight_decay", "max_seconds",
}


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _input_manifest(data):
    records = []
    for sample in data["samples"]:
        images = {}
        for side in ("a", "b"):
            image = sample["images"][side]
            if not isinstance(image, Image.Image) or image.mode != "RGB":
                raise ValueError("training inputs must be native PIL RGB images")
            images[side] = {"size": list(image.size), "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
        records.append({
            "source": sample.get("source"), "images": images,
            "input_bindings": sample.get("input_bindings"), "regions": sample["regions"],
            "targets": sample["targets"], "exclusions": sample.get("exclusions"),
            "dependency_group_id": sample.get("partial_group_id"),
        })
    manifest = {"protocol": data["protocol"], "samples": records,
                "source_inputs": data["audit"]["inputs"],
                "source_input_manifest_sha256": data["audit"]["input_manifest_sha256"],
                "partial_scope": data.get("partial_scope"),
                "source_audit_provenance": {key: data["audit"][key] for key in (
                    "schema_version", "pipeline_version", "generated_at_utc", "git_commit",
                    "config_sha256", "implementation_sha256",
                ) if key in data["audit"]}}
    _safe_metadata(manifest, "input manifest")
    return copy.deepcopy(manifest)


def _saved_predictions(model, samples, chunk_size, deadline, *, encoded=None):
    logits, available = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), chunk_size):
            _check_deadline(deadline, "before fitting-report prediction chunk")
            prediction = (model(samples[start:start + chunk_size]) if encoded is None else
                          model.predict_encoded({key: value[start:start + chunk_size]
                                                 for key, value in encoded.items()}))
            values = prediction["logits"].detach().cpu()
            mask = prediction["available"].detach().cpu()
            if not torch.isfinite(values[mask]).all():
                raise FloatingPointError("nonfinite computed evidence prediction")
            for row, flags in zip(values, mask):
                logits.append([scores.tolist() if flag else None for scores, flag in zip(row, flags)])
                available.append(flags.tolist())
            _check_deadline(deadline, "after fitting-report prediction chunk")
    return {"logits": logits, "available": available}


def run_evidence_training(models, data, output_dir, *, model_spec, config, check_data=None):
    """Fit injected heads on explicitly admitted inputs; create no scientific acceptance.

    The active real-data loader supplies admission=False. This API neither changes
    that flag nor loads an encoder. Its cooperative deadline excludes caller loading.
    """
    if not isinstance(data, dict) or data.get("training_run_admitted") is not True:
        raise ValueError("evidence training is on HOLD: input training_run_admitted must be true")
    if data.get("protocol") != SOURCE_COMPONENT_PROTOCOL:
        raise ValueError("unsupported evidence source protocol")
    partial = isinstance(config, dict) and "active_heads" in config
    expected_fields = CONFIG_FIELDS | {"active_heads"} if partial else CONFIG_FIELDS
    if not isinstance(config, dict) or set(config) != expected_fields:
        raise ValueError("training config must contain exactly the declared fitting fields")
    if partial and config["active_heads"] != list(PARTIAL_EVIDENCE_HEADS):
        raise ValueError("partial config must enable the three declared shared heads")
    if data.get("partial_scope") is not None and not partial:
        raise ValueError("partial source admission does not admit a full-mode fit")
    if check_data is not None and not partial:
        raise ValueError("CHECK evaluation requires the explicit partial source condition")
    _safe_metadata(config, "training config")
    _safe_metadata(model_spec, "upstream model specification")
    if not isinstance(model_spec, dict) or not model_spec:
        raise ValueError("upstream model specification must be a nonempty mapping")
    max_seconds = config["max_seconds"]
    if (isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    started = time.monotonic()
    deadline = started + max_seconds
    manifest = _input_manifest(data)
    check_manifest = None
    if check_data is not None:
        if check_data.get("training_run_admitted") is not True or check_data.get("protocol") != SOURCE_COMPONENT_PROTOCOL:
            raise ValueError("CHECK input lacks the scoped source admission")
        check_manifest = _input_manifest(check_data)
        _validate_partial_roles(manifest, check_manifest)
        if any(role["partial_scope"].get("config_sha256") != _json_hash(config)
               for role in (manifest, check_manifest)):
            raise ValueError("partial role admission does not match the training configuration")
    config = copy.deepcopy(config)
    model_spec = copy.deepcopy(model_spec)
    root = ROOT
    run = {
        "schema_version": PARTIAL_RUN_SCHEMA if partial else RUN_SCHEMA, "pipeline_version": METHOD_VERSION,
        "status": "RUNNING", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                     capture_output=True, text=True).stdout.strip(),
        "implementation_sha256": {name: sha256_file(root / name) for name in (
            "src/pferi/evidence.py", "src/pferi/evidence_training.py", "src/pferi/matcher.py",
            "src/pferi/data/evidence.py", "src/pferi/data/review_answers.py",
            "src/pferi/io.py", "scripts/train_evidence.py",
        )},
        "input_manifest": manifest, "input_manifest_sha256": _json_hash(manifest),
        "config": config, "config_sha256": _json_hash(config), "model_spec": model_spec,
        "admission": {"training_run_admitted": True,
                      "basis": "CALLER_SUPPLIED_UPSTREAM_CONTRACT_NOT_INDEPENDENT_VALIDATION"},
        "history": [], "predictions": None, "checkpoint": None, "failure": None,
        "execution": {"completed_steps": None, "elapsed_seconds": None,
                      "encoder": "EXPLICIT_CALLER_INJECTION", "encoder_loading_measured": False,
                      "deadline": "COOPERATIVE_CHUNK_BOUNDARIES_NOT_HARD_PROCESS_CAP"},
    }
    if partial:
        run.update({"active_heads": list(PARTIAL_EVIDENCE_HEADS), "extent_status": "NOT_TRAINED",
                    "objective_mode": _PARTIAL_EVIDENCE_OBJECTIVE,
                    "check_input_manifest": check_manifest,
                    "check_input_manifest_sha256": _json_hash(check_manifest), "check_predictions": None})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(run, output_dir / "run.json")
    stage = "fit"
    try:
        model, history = fit_region_evidence(
            models, data["samples"], deadline=deadline,
            **{key: tuple(value) if key == "active_heads" else value
               for key, value in config.items() if key != "max_seconds"},
        )
        run["history"] = history
        run["execution"]["completed_steps"] = len(history)
        stage = "predict"
        run["predictions"] = _saved_predictions(model, data["samples"], config["chunk_size"], deadline,
                                                 encoded=getattr(model, "_fit_encoded", None))
        if check_data is not None:
            _check_deadline(deadline, "before CHECK encoding")
            encoded_check = encode_evidence_samples(model, check_data["samples"],
                                                    chunk_size=config["chunk_size"], deadline=deadline)
            _check_deadline(deadline, "after CHECK encoding")
            run["check_predictions"] = _saved_predictions(
                model, check_data["samples"], config["chunk_size"], deadline, encoded=encoded_check,
            )
        stage = "checkpoint"
        _check_deadline(deadline, "before evidence checkpoint")
        checkpoint = output_dir / "checkpoint.pt"
        save_region_evidence_checkpoint(checkpoint, model, model_spec)
        run["checkpoint"] = {"path": checkpoint.name, "sha256": sha256_file(checkpoint)}
        _check_deadline(deadline, "after evidence checkpoint")
        stage = "report"
        run["status"] = "COMPLETED_SOURCE_FIT"
        run["execution"]["elapsed_seconds"] = time.monotonic() - started
        _atomic_write_json(run, output_dir / "run.json")
        report = regenerate_evidence_report(output_dir)
        _check_deadline(deadline, "before fitting report persistence")
        _atomic_write_json(report, output_dir / "report.json")
        return report
    except Exception as error:
        run["status"] = "INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED"
        run["failure"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
        run["execution"]["elapsed_seconds"] = time.monotonic() - started
        _invalidate_checkpoint(run)
        _atomic_write_json(run, output_dir / "run.json")
        _atomic_write_json(regenerate_evidence_report(output_dir), output_dir / "report.json")
        raise


def regenerate_evidence_report(folder):
    """Rebuild fitting metrics from the saved run, without loading or running a model."""
    folder = Path(folder)
    run_path = folder / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    _safe_metadata(run, "saved evidence run")
    if run.get("schema_version") not in (RUN_SCHEMA, PARTIAL_RUN_SCHEMA) or run.get("pipeline_version") != METHOD_VERSION:
        raise ValueError("unsupported evidence training run")
    for field in ("config", "input_manifest"):
        if run[field + "_sha256"] != _json_hash(run[field]):
            raise ValueError(f"saved evidence {field} hash differs")
    status = run["status"]
    if status not in ("COMPLETED_SOURCE_FIT", "RUNNING", "FAILED", "INCOMPLETE"):
        raise ValueError("unsupported evidence run status")
    if run["schema_version"] == PARTIAL_RUN_SCHEMA:
        return _partial_report(folder, run, sha256_file(run_path))
    components = None
    total_loss = None
    if status == "COMPLETED_SOURCE_FIT":
        if run["execution"]["completed_steps"] != run["config"]["steps"] or run["failure"] is not None:
            raise ValueError("completed evidence run has inconsistent execution state")
        checkpoint = run["checkpoint"]
        if checkpoint["path"] != "checkpoint.pt" or sha256_file(folder / checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("saved evidence checkpoint differs from the run")
        records = run["input_manifest"]["samples"]
        targets = make_evidence_targets([sample["targets"] for sample in records])
        logits, available, targets = _restore_predictions(records, run["predictions"])
        loss = evidence_component_loss({"logits": logits, "available": available}, targets)
        components = {}
        for index, name in enumerate(EVIDENCE_COMPONENTS):
            mask = targets["mask"][:, index]
            observed = targets["values"][mask, index]
            predicted = logits[mask, index].argmax(dim=1)
            support = {state: int((observed == value).sum()) for value, state in enumerate(EVIDENCE_STATES)}
            confusion = torch.bincount(observed * len(EVIDENCE_STATES) + predicted,
                                       minlength=len(EVIDENCE_STATES) ** 2).reshape(3, 3)
            components[name] = {
                "target_count": loss["counts"][name], "state_support": support,
                "unsupported_states": [state for state, count in support.items() if count == 0],
                "available_count": int(available[:, index].sum()),
                "unavailable_count": int((~available[:, index]).sum()),
                "excluded_target_count": int((~mask).sum()),
                "fitting_ce": float(loss["components"][name]),
                "fitting_accuracy": float((observed == predicted).float().mean()),
                "confusion_observed_rows_predicted_columns": confusion.tolist(),
            }
        total_loss = float(loss["total"])
    return {
        "schema_version": REPORT_SCHEMA, "pipeline_version": METHOD_VERSION, "status": status,
        "generated_at_utc": run["generated_at_utc"], "git_commit": run["git_commit"],
        "run_record_sha256": sha256_file(run_path),
        "input_manifest_sha256": run["input_manifest_sha256"], "config_sha256": run["config_sha256"],
        "implementation_sha256": run["implementation_sha256"],
        "sample_count": len(run["input_manifest"]["samples"]),
        "components": components, "macro_fitting_ce": total_loss,
        "states": list(EVIDENCE_STATES), "execution": run["execution"], "failure": run["failure"],
        "checkpoint": run["checkpoint"] if status == "COMPLETED_SOURCE_FIT" else None,
        "independent_evaluation": False, "semantic_validity": "NOT_EVALUATED",
        "fixed_M_utility": "NOT_EVALUATED", "first_condition_screen": "NOT_EVALUATED_NO_CHECK_ROLE",
        "interpretation": "Fitting agreement only; missing state support is not a learned capability or zero measured error.",
    }


PARTIAL_PLAN_SCHEMA = "pferi.partial_evidence_plan.1"
PARTIAL_RUN_SCHEMA = "pferi.evidence_training_run.2"
PARTIAL_REPORT_SCHEMA = "pferi.evidence_training_report.2"
DIAGNOSIS_SCHEMA = "pferi.evidence_training_diagnosis.1"
DIAGNOSIS_PIPELINE_VERSION = "pferi.evidence_training_diagnosis.1"
DIAGNOSIS_IMPLEMENTATION_FILES = ("src/pferi/evidence_training.py", "scripts/train_evidence.py")
RESOURCE_RECORD_PATH = ROOT / "sources/pferi_strategy_research.json"
PARTIAL_IMPLEMENTATION_FILES = (
    "src/pferi/evidence.py", "src/pferi/evidence_training.py", "src/pferi/matcher.py",
    "src/pferi/data/inventory.py", "src/pferi/data/review_answers.py", "src/pferi/data/core.py",
    "src/pferi/data/evidence.py", "src/pferi/data/review_materials.py", "src/pferi/data/review_page.py",
    "src/pferi/mask_qa/qa.py", "src/pferi/annotation_producer.py", "src/pferi/io.py",
    "scripts/train_evidence.py", "scripts/inspect_resources.py",
)
REQUIRED_USES = (
    "local_noncommercial_inference", "frozen_features_for_evidence_training",
    "professor_demo", "distribution_of_own_heads_and_results_without_upstream_weights",
)
AUTHORIZED_AMENDED_FILES = ("src/pferi/evidence_training.py", "scripts/train_evidence.py")


def _read_record(path):
    from .data.review_answers import _read_json
    value, digest = _read_json(Path(path))
    _safe_metadata(value, str(path))
    return value, digest


def _observation_key(sample):
    return tuple(sample["source"][key] for key in ("cohort", "case_id", "assessor_id"))


def _partial_config():
    from .evidence import PARTIAL_EVIDENCE_HEADS
    return {"active_heads": list(PARTIAL_EVIDENCE_HEADS), "hidden_dimension": 16,
            "seed": 0, "steps": 100, "chunk_size": 8, "learning_rate": 0.001,
            "weight_decay": 0.01, "max_seconds": 600}


def _runtime_versions():
    import importlib.metadata
    import platform
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "machine": platform.machine()}
    for name in ("torch", "torchvision", "timm", "transformers", "safetensors", "Pillow", "numpy"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def prepare_partial_evidence(config_path, audit_path, development_check_path, capacity_path, output_dir):
    """Freeze one metadata-only development allocation; admit no real model use."""
    from .data.inventory import select_partial_evidence_groups
    from .data.review_answers import inspect_evidence_group_capacity

    frozen, capacity_hash = _read_record(capacity_path)
    if frozen.get("schema_version") != "pferi.evidence_group_capacity_report.1":
        raise ValueError("partial preparation requires the saved grouping-capacity report")
    current = inspect_evidence_group_capacity(config_path, audit_path, development_check_path)
    if (frozen["capacity"] != current["capacity"]
            or frozen["input_manifest"] != current["input_manifest"]):
        raise ValueError("saved capacity differs from the current bound source condition")
    allocation = select_partial_evidence_groups(frozen["capacity"])
    check, _ = _read_record(development_check_path)
    case_groups = {(case["cohort"], case["case_id"]): group["group_id"]
                   for group in frozen["capacity"]["groups"] for case in group["casekeys"]}
    check_groups = set(allocation["check_group_ids"])
    observations = []
    for sample in sorted(check["samples"], key=_observation_key):
        key = _observation_key(sample)
        group = case_groups[key[:2]]
        observations.append({"key": list(key), "group_id": group,
                             "role": "CHECK" if group in check_groups else "FIT",
                             "source_sample": sample})
    manifest = {**current["input_manifest"],
                "capacity_report": {"path": str(Path(capacity_path).resolve()), "sha256": capacity_hash}}
    config = _partial_config()
    plan = {
        "schema_version": PARTIAL_PLAN_SCHEMA, "condition": "PARTIAL_SOURCE_AGREEMENT_VDS",
        "pipeline_version": METHOD_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": current["git_commit"],
        "input_manifest": manifest, "input_manifest_sha256": _json_hash(manifest),
        "config": config, "config_sha256": _json_hash(config),
        "objective_mode": _PARTIAL_EVIDENCE_OBJECTIVE, "trainable_parameters": 144385,
        "allocation": allocation, "observations": observations,
        "implementation_sha256": {name: sha256_file(ROOT / name) for name in PARTIAL_IMPLEMENTATION_FILES},
        "runtime_versions": _runtime_versions(),
        "resources_config_path": str(Path(config_path).resolve()),
        "review_folders": sorted({sample["source"]["cohort"] for sample in check["samples"]
                                  if "producer_reference_check/components" not in sample["source"]["cohort"]}),
        "component_folder": next((sample["source"]["cohort"] for sample in check["samples"]
                                  if "producer_reference_check/components" in sample["source"]["cohort"]), None),
        "source_input_manifest_sha256": check["input_manifest_sha256"],
        "scope": "EXPOSED_UNADJUDICATED_SOURCE_AGREEMENT_NOT_INDEPENDENT_VALIDITY",
        "extent_status": "NOT_TRAINED", "full_E_admitted": False,
    }
    plan["role_state_counts"] = _role_state_counts(observations)
    probe = next((row["key"] for row in observations if row["role"] == "FIT"
                  and any(region is not None for region in row["source_sample"]["regions"].values())), None)
    if probe is None:
        raise ValueError("partial FIT role has no original region for the runtime interface probe")
    plan["probe_observation_key"] = probe
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(plan, output_dir / "plan.json")
    readiness = check_partial_evidence(output_dir)
    _atomic_write_json(readiness, output_dir / "readiness.json")
    return plan


def _role_state_counts(observations):
    from .evidence import PARTIAL_EVIDENCE_HEADS
    slots = {"visibility": ("visibility_a", "visibility_b"),
             "detail": ("detail_a", "detail_b"), "same_side": ("same_side",)}
    result = {}
    for role in ("FIT", "CHECK"):
        rows = [row for row in observations if row["role"] == role]
        result[role] = {"observation_count": len(rows),
                       "case_count": len({tuple(row["key"][:2]) for row in rows}),
                       "group_count": len({row["group_id"] for row in rows}),
                       "head_states": {head: {state: sum(row["source_sample"]["targets"][slot] == state
                                                          for row in rows for slot in slots[head])
                                               for state in EVIDENCE_STATES} for head in PARTIAL_EVIDENCE_HEADS}}
        if any(count == 0 for states in result[role]["head_states"].values() for count in states.values()):
            raise ValueError("allocated partial role lacks a required observed state")
    return result


def _load_partial_plan(folder):
    folder = Path(folder)
    plan, digest = _read_record(folder / "plan.json")
    if (plan.get("schema_version") != PARTIAL_PLAN_SCHEMA or plan.get("pipeline_version") != METHOD_VERSION
            or plan.get("config") != _partial_config()
            or plan.get("condition") != "PARTIAL_SOURCE_AGREEMENT_VDS"
            or plan.get("objective_mode") != _PARTIAL_EVIDENCE_OBJECTIVE
            or plan.get("trainable_parameters") != 144385 or plan.get("extent_status") != "NOT_TRAINED"
            or plan.get("full_E_admitted") is not False):
        raise ValueError("unsupported partial evidence plan/configuration")
    for field in ("input_manifest", "config"):
        if plan[field + "_sha256"] != _json_hash(plan[field]):
            raise ValueError(f"partial plan {field} differs")
    for record in plan["input_manifest"].values():
        if sha256_file(Path(record["path"])) != record["sha256"]:
            raise ValueError("partial plan input binding changed")
    if set(plan["implementation_sha256"]) != set(PARTIAL_IMPLEMENTATION_FILES):
        raise ValueError("partial plan omits a runtime implementation binding")
    owner_authorization = _owner_execution_authorization(folder, plan, digest)
    current_implementation = {name: sha256_file(ROOT / name) for name in PARTIAL_IMPLEMENTATION_FILES}
    if owner_authorization is None:
        if current_implementation != plan["implementation_sha256"]:
            raise ValueError("partial plan implementation changed")
    else:
        if (owner_authorization["amended_files"] != list(AUTHORIZED_AMENDED_FILES)
                or any(current_implementation[name] != plan["implementation_sha256"][name]
                       for name in PARTIAL_IMPLEMENTATION_FILES if name not in AUTHORIZED_AMENDED_FILES)
                or current_implementation != owner_authorization["implementation_sha256"]):
            raise ValueError("partial plan implementation changed outside the owner authorization")
    if plan["runtime_versions"] != _runtime_versions():
        raise ValueError("partial plan runtime environment changed")
    if plan["role_state_counts"] != _role_state_counts(plan["observations"]):
        raise ValueError("partial plan role counts differ")
    from .data.inventory import select_partial_evidence_groups
    capacity, _ = _read_record(plan["input_manifest"]["capacity_report"]["path"])
    allocation = select_partial_evidence_groups(capacity["capacity"])
    if plan["allocation"] != allocation:
        raise ValueError("partial plan differs from the fixed allocation rule")
    check, _ = _read_record(plan["input_manifest"]["development_check"]["path"])
    if (plan["resources_config_path"] != plan["input_manifest"]["resources_config"]["path"]
            or plan["source_input_manifest_sha256"] != check["input_manifest_sha256"]):
        raise ValueError("partial plan source/config path binding differs")
    source_samples = {_observation_key(row): row for row in check["samples"]}
    case_groups = {(case["cohort"], case["case_id"]): group["group_id"]
                   for group in capacity["capacity"]["groups"] for case in group["casekeys"]}
    expected = [{"key": list(key), "group_id": case_groups[key[:2]],
                 "role": "CHECK" if case_groups[key[:2]] in allocation["check_group_ids"] else "FIT",
                 "source_sample": source_samples[key]} for key in sorted(source_samples)]
    if plan["observations"] != expected:
        raise ValueError("partial plan observations/roles differ from the bound source allocation")
    folders = sorted({sample["source"]["cohort"] for sample in check["samples"]
                      if "producer_reference_check/components" not in sample["source"]["cohort"]})
    component = next((sample["source"]["cohort"] for sample in check["samples"]
                      if "producer_reference_check/components" in sample["source"]["cohort"]), None)
    if plan["review_folders"] != folders or plan["component_folder"] != component:
        raise ValueError("partial plan source folders differ")
    probe = next((row["key"] for row in expected if row["role"] == "FIT"
                  and any(region is not None for region in row["source_sample"]["regions"].values())), None)
    if plan["probe_observation_key"] != probe:
        raise ValueError("partial plan probe selection differs")
    return plan, digest


def _owner_execution_authorization(folder, plan, plan_digest):
    record, _ = _read_record(RESOURCE_RECORD_PATH)
    terms = record.get("literature_package", {}).get("resource_terms", {})
    if "owner_execution_authorization" not in terms:
        return None
    authorization = terms["owner_execution_authorization"]
    _safe_metadata(authorization, "owner execution authorization")
    from .matcher import MIEWID_MODEL_ID, MIEWID_MODEL_REVISION
    if (not isinstance(authorization, dict)
            or authorization.get("status") != "AUTHORIZED_INTERNAL_RESEARCH_PENDING_TERMS"
            or authorization.get("model_id") != MIEWID_MODEL_ID
            or authorization.get("revision") != MIEWID_MODEL_REVISION
            or authorization.get("scope") != ["probe", "train"]
            or authorization.get("max_seconds") != {"probe": 120, "train": 600}
            or authorization.get("steps") != 100
            or authorization.get("amended_files") != list(AUTHORIZED_AMENDED_FILES)
            or not isinstance(authorization.get("human_instruction"), str)
            or not authorization["human_instruction"].strip()
            or not isinstance(authorization.get("authorized_at_utc"), str)):
        raise ValueError("owner execution authorization is malformed or exceeds its fixed scope")
    try:
        authorized_at = datetime.fromisoformat(authorization["authorized_at_utc"].replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("owner execution authorization time is invalid") from error
    if (authorized_at.tzinfo is None
            or authorized_at.utcoffset() != timezone.utc.utcoffset(authorized_at)):
        raise ValueError("owner execution authorization time must be UTC")
    if (authorization.get("plan_sha256") != plan_digest
            or authorization.get("config_sha256") != plan["config_sha256"]
            or authorization.get("training_output_path") != str((Path(folder).resolve() / "run").resolve())):
        return None
    implementation = authorization.get("implementation_sha256")
    if (not isinstance(implementation, dict)
            or set(implementation) != set(PARTIAL_IMPLEMENTATION_FILES)
            or any(not isinstance(value, str) or len(value) != 64 for value in implementation.values())):
        raise ValueError("owner execution authorization implementation binding is malformed")
    return authorization


def _resource_basis():
    from .matcher import MIEWID_MODEL_ID, MIEWID_MODEL_REVISION
    record, digest = _read_record(RESOURCE_RECORD_PATH)
    terms = record["literature_package"]["resource_terms"]
    basis = terms.get("execution_permission", {})
    result = {"record_path": str(RESOURCE_RECORD_PATH), "record_sha256": digest,
              "status": basis.get("status", "UNRESOLVED"), "evidence": []}
    if result["status"] != "VERIFIED":
        return result
    if (basis.get("model_id") != MIEWID_MODEL_ID or basis.get("revision") != MIEWID_MODEL_REVISION
            or not set(REQUIRED_USES) <= set(basis.get("verified_uses", []))
            or not basis.get("evidence")):
        raise ValueError("verified checkpoint basis lacks required model/use/evidence bindings")
    for evidence in basis["evidence"]:
        path = Path(evidence["path"])
        if sha256_file(path) != evidence["sha256"]:
            raise ValueError("checkpoint-use evidence binding changed")
        result["evidence"].append(evidence)
    return result


def check_partial_evidence(folder):
    plan, digest = _load_partial_plan(folder)
    basis = _resource_basis()
    owner_authorization = _owner_execution_authorization(folder, plan, digest)
    internal_authorized = basis["status"] == "UNRESOLVED" and owner_authorization is not None
    effective_implementation = {name: sha256_file(ROOT / name) for name in PARTIAL_IMPLEMENTATION_FILES}
    blockers = []
    if basis["status"] != "VERIFIED" and not internal_authorized:
        blockers.append("CHECKPOINT_USE_BASIS_UNRESOLVED")
    if any(version is None for version in plan["runtime_versions"].values()):
        blockers.append("RUNTIME_DEPENDENCIES_MISSING")
    runtime_path = Path(folder) / "runtime.json"
    runtime = None
    if runtime_path.exists():
        runtime, _ = _read_record(runtime_path)
        if (runtime.get("schema_version") != "pferi.partial_evidence_runtime.1"
                or runtime.get("status") != "INTERFACE_PARITY_PASSED"
                or runtime.get("plan_sha256") != digest
                or runtime.get("probe_observation_key") != plan["probe_observation_key"]
                or runtime.get("implementation_sha256") != plan["implementation_sha256"]
                or runtime.get("effective_implementation_sha256") != effective_implementation
                or runtime.get("owner_execution_authorization") != owner_authorization
                or runtime.get("runtime_versions") != plan["runtime_versions"]
                or runtime.get("resource_record_sha256") != basis["record_sha256"]):
            blockers.append("RUNTIME_RECEIPT_NOT_APPLICABLE")
    else:
        blockers.append("REAL_RUNTIME_NOT_QUALIFIED")
    if (Path(folder) / "runtime_failure.json").exists():
        blockers.append("RUNTIME_PROBE_INCOMPLETE")
    ready_status = ("READY_FOR_INTERNAL_RESEARCH_PENDING_TERMS"
                    if internal_authorized
                    else "READY_FOR_USER_LOCAL_SOURCE_AGREEMENT_FIT")
    return {"schema_version": "pferi.partial_evidence_readiness.1",
            "status": "HOLD" if blockers else ready_status,
            "plan_sha256": digest, "condition": plan["condition"], "blockers": blockers,
            "resource_basis": basis, "runtime": runtime,
            "internal_execution_authorized": internal_authorized,
            "owner_execution_authorization": owner_authorization,
            "effective_implementation_sha256": effective_implementation,
            "role_state_counts": plan["role_state_counts"], "runtime_path": str(runtime_path),
            "independent_semantic_validity": "NOT_EVALUATED", "fixed_M_utility": "NOT_EVALUATED"}


def _partial_role_data(plan, plan_digest):
    from .data.review_answers import load_evidence_development
    data = load_evidence_development(plan["resources_config_path"], plan["review_folders"], plan["component_folder"])
    if data["audit"]["input_manifest_sha256"] != plan["source_input_manifest_sha256"]:
        raise ValueError("current source records differ from the locked partial plan")
    samples = {_observation_key(sample): sample for sample in data["samples"]}
    if len(samples) != len(data["samples"]) or samples.keys() != {tuple(row["key"]) for row in plan["observations"]}:
        raise ValueError("current observations differ from partial plan")
    roles = {}
    for role in ("FIT", "CHECK"):
        selected = []
        for row in plan["observations"]:
            if row["role"] != role:
                continue
            sample = samples[tuple(row["key"])]
            if any(key not in sample or sample[key] != value for key, value in row["source_sample"].items()):
                raise ValueError("partial source judgment/region binding changed")
            selected.append({**sample, "partial_group_id": row["group_id"]})
        roles[role] = {**data, "samples": selected, "training_run_admitted": True,
                       "partial_scope": {"condition": plan["condition"], "role": role,
                                         "active_heads": plan["config"]["active_heads"],
                                         "plan_sha256": plan_digest, "config_sha256": plan["config_sha256"]}}
    return roles


def probe_partial_evidence(folder):
    """User-local, resource-gated real interface probe; never invoked on real weights by agents."""
    from . import matcher
    from .data.core import load_config
    import numpy as np

    plan, digest = _load_partial_plan(folder)
    basis = _resource_basis()
    owner_authorization = _owner_execution_authorization(folder, plan, digest)
    internal_authorized = basis["status"] == "UNRESOLVED" and owner_authorization is not None
    effective_implementation = {name: sha256_file(ROOT / name) for name in PARTIAL_IMPLEMENTATION_FILES}
    if basis["status"] != "VERIFIED" and not internal_authorized:
        raise ValueError("HOLD: checkpoint use basis is unresolved; no encoder loaded")
    if any(version is None for version in plan["runtime_versions"].values()):
        raise ValueError("HOLD: runtime dependencies are missing; no encoder loaded")
    path = Path(folder) / "runtime.json"
    if path.exists() or (Path(folder) / "runtime_failure.json").exists():
        raise FileExistsError(path)
    try:
        started = time.monotonic()
        roles = _partial_role_data(plan, digest)
        sample = next(row for row in roles["FIT"]["samples"] if list(_observation_key(row)) == plan["probe_observation_key"])
        config = load_config(Path(plan["resources_config_path"]))
        cache = Path(config["paths"]["model_cache"])
        if not cache.is_absolute():
            cache = ROOT / cache
        model_spec = matcher.miewid_model_config(cache)
        models = matcher.load_miewid_model(cache)
        models[1].requires_grad_(False)
        models[1].eval()
        if any(parameter.dtype != torch.float32 or parameter.device.type != "cpu" for parameter in models[1].parameters()):
            raise ValueError("runtime requires the declared float32 CPU encoder")
        images = [sample["images"][side] for side in ("a", "b")]
        images += [matcher.native_region_rgb(sample["images"][side], sample["regions"][side])[1]
                   for side in ("a", "b") if sample["regions"][side] is not None]
        for image in images:
            tensor = models[0](image)
            if tensor.shape != (3, 440, 440) or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError("runtime processor contract failed")
        legacy = matcher.extract_miewid_features(models, images)
        features = matcher.extract_miewid_feature_tensors(models, images)
        if legacy.shape != (len(images), 2152) or not np.isfinite(legacy).all():
            raise ValueError("runtime legacy embedding contract failed")
        torch.testing.assert_close(features.cpu(), torch.from_numpy(legacy), rtol=1e-6, atol=1e-7)
        receipt = {"schema_version": "pferi.partial_evidence_runtime.1", "status": "INTERFACE_PARITY_PASSED",
                   "plan_sha256": digest, "resource_record_sha256": basis["record_sha256"],
                   "model_spec": model_spec, "probe_observation_key": plan["probe_observation_key"],
                   "implementation_sha256": plan["implementation_sha256"],
                   "effective_implementation_sha256": effective_implementation,
                   "owner_execution_authorization": owner_authorization,
                   "runtime_versions": plan["runtime_versions"],
                   "image_tensor_count": len(images), "elapsed_seconds": time.monotonic() - started,
                   "embedding_max_abs_difference": float((features.cpu() - torch.from_numpy(legacy)).abs().max()),
                   "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                   "marking_readability": "NOT_EVALUATED", "optimizer_steps": 0}
        with path.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True, allow_nan=False)
        return receipt
    except Exception as error:
        failure = {"status": "INCOMPLETE" if isinstance(error, TimeoutError) else "FAILED",
                   "type": type(error).__name__, "message": str(error),
                   "generated_at_utc": datetime.now(timezone.utc).isoformat()}
        with (Path(folder) / "runtime_failure.json").open("x", encoding="utf-8") as handle:
            json.dump(failure, handle, indent=2, sort_keys=True, allow_nan=False)
        raise


def train_partial_evidence(folder, output_dir):
    """User-local partial fit after a matching source plan, resource basis and runtime probe."""
    from . import matcher
    from .data.core import load_config

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    plan, digest = _load_partial_plan(folder)
    owner_authorization = _owner_execution_authorization(folder, plan, digest)
    if (owner_authorization is not None
            and output_dir.resolve() != Path(owner_authorization["training_output_path"])):
        raise ValueError("owner-authorized training must use its canonical output path")
    readiness = check_partial_evidence(folder)
    if readiness["status"] == "HOLD":
        raise ValueError("HOLD: " + ", ".join(readiness["blockers"]))
    roles = _partial_role_data(plan, digest)
    for data in roles.values():
        data["partial_scope"]["resource_basis"] = readiness["resource_basis"]
        data["partial_scope"]["runtime_receipt_sha256"] = sha256_file(Path(folder) / "runtime.json")
        data["partial_scope"]["owner_execution_authorization"] = readiness["owner_execution_authorization"]
        data["partial_scope"]["effective_implementation_sha256"] = readiness["effective_implementation_sha256"]
    resources = load_config(Path(plan["resources_config_path"]))
    cache = Path(resources["paths"]["model_cache"])
    if not cache.is_absolute():
        cache = ROOT / cache
    spec = matcher.miewid_model_config(cache)
    if spec != readiness["runtime"]["model_spec"]:
        raise ValueError("runtime checkpoint binding changed")
    models = matcher.load_miewid_model(cache)
    return run_evidence_training(models, roles["FIT"], output_dir, model_spec=spec,
                                 config=plan["config"], check_data=roles["CHECK"])


def record_partial_timeout(command, folder, output_dir, seconds):
    """Record a terminated user-local process without advertising its checkpoint."""
    failure = {"status": "INCOMPLETE", "stage": command, "reason": "WHOLE_PROCESS_TIMEOUT",
               "max_seconds": seconds, "generated_at_utc": datetime.now(timezone.utc).isoformat()}
    if command == "probe":
        path = Path(folder) / "runtime_failure.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(failure, handle, indent=2, sort_keys=True)
    elif command == "train":
        path = Path(output_dir) / "run.json"
        if path.exists():
            run, _ = _read_record(path)
            run["status"] = "INCOMPLETE"
            run["failure"] = failure
            _invalidate_checkpoint(run)
            _atomic_write_json(run, path)
            _atomic_write_json(regenerate_evidence_report(output_dir), Path(output_dir) / "report.json")
        else:
            Path(output_dir).mkdir(parents=True, exist_ok=False)
            _atomic_write_json(failure, Path(output_dir) / "failure.json")
    return failure


def _invalidate_checkpoint(run):
    if run.get("checkpoint") is not None:
        run["unaccepted_checkpoint"] = {**run["checkpoint"], "status": "NOT_ELIGIBLE_INCOMPLETE_RUN"}
        run["checkpoint"] = None


def _restore_predictions(records, prediction, *, partial=False):
    targets = make_evidence_targets([sample["targets"] for sample in records])
    available = torch.tensor(prediction["available"])
    if available.dtype != torch.bool or available.shape != (len(records), len(EVIDENCE_COMPONENTS)):
        raise ValueError("saved prediction availability must be boolean Nx6")
    expected = torch.tensor([
        [True, row["regions"]["a"] is not None, True, row["regions"]["b"] is not None,
         True, not partial and row["regions"]["a"] is not None and row["regions"]["b"] is not None]
        for row in records
    ], dtype=torch.bool)
    if not torch.equal(available, expected):
        raise ValueError("saved prediction availability differs from the region availability contract")
    if len(prediction["logits"]) != len(records):
        raise ValueError("saved prediction count differs from input samples")
    logits = torch.full((len(records), 6, 3), float("nan"), dtype=torch.float32)
    for index, row in enumerate(prediction["logits"]):
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("saved prediction rows must have six components")
        for component, scores in enumerate(row):
            if not available[index, component]:
                if scores is not None:
                    raise ValueError("unavailable logits must remain null")
            else:
                if (not isinstance(scores, list) or len(scores) != 3
                        or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in scores)):
                    raise ValueError("available logits must contain three finite numbers")
                logits[index, component] = torch.tensor(scores, dtype=torch.float32)
    return logits, available, targets


def _head_state_counts(manifest):
    targets = make_evidence_targets([row["targets"] for row in manifest["samples"]])
    return {head: {state: int(((targets["values"][:, slots] == value)
                              & targets["mask"][:, slots]).sum())
                   for value, state in enumerate(EVIDENCE_STATES)}
            for head, slots in zip(PARTIAL_EVIDENCE_HEADS, ((0, 2), (1, 3), (4,)))}


def _validate_partial_roles(fitting, checking):
    scopes = [fitting.get("partial_scope"), checking.get("partial_scope")]
    for role, scope in zip(("FIT", "CHECK"), scopes):
        if (not isinstance(scope, dict) or scope.get("role") != role
                or scope.get("condition") != "PARTIAL_SOURCE_AGREEMENT_VDS"
                or scope.get("active_heads") != list(PARTIAL_EVIDENCE_HEADS)
                or not isinstance(scope.get("plan_sha256"), str) or not scope["plan_sha256"]):
            raise ValueError("partial FIT/CHECK data require the explicit plan/task/role scope")
    if scopes[0]["plan_sha256"] != scopes[1]["plan_sha256"]:
        raise ValueError("partial FIT/CHECK roles come from different plans")
    tokens = []
    for manifest in (fitting, checking):
        present = set()
        for row in manifest["samples"]:
            group = row["dependency_group_id"]
            if not isinstance(group, str) or not group:
                raise ValueError("partial observations lack their dependency group")
            present.add(("group", group))
            present.add(("case", row["source"]["cohort"], row["source"]["case_id"]))
            for binding in row["input_bindings"].values():
                present.add(("image", binding["image_id"]))
                present.add(("identity", binding["individual_id"]))
                encounter = binding["encounter_id"]
                if encounter is not None and str(encounter).strip().upper() not in ("", "UNKNOWN"):
                    present.add(("encounter", binding["source"], encounter))
                digest = binding["source_image_sha256"]
                if digest:
                    present.add(("source_bytes", digest))
        tokens.append(present)
        if any(count == 0 for states in _head_state_counts(manifest).values() for count in states.values()):
            raise ValueError("partial FIT/CHECK lacks a required observed state")
    if tokens[0] & tokens[1]:
        raise ValueError("partial FIT/CHECK share a known dependency")


def _partial_metrics(manifest, prediction):
    logits, available, targets = _restore_predictions(manifest["samples"], prediction, partial=True)
    logits = logits.double()
    loss = partial_evidence_loss({"logits": logits, "available": available}, targets)
    components = {}
    for head, slots in zip(PARTIAL_EVIDENCE_HEADS, ((0, 2), (1, 3), (4,))):
        mask = targets["mask"][:, slots]
        observed = targets["values"][:, slots][mask]
        predicted = logits[:, slots, :][mask].argmax(dim=1)
        support = {state: int((observed == value).sum()) for value, state in enumerate(EVIDENCE_STATES)}
        confusion = torch.bincount(observed * 3 + predicted, minlength=9).reshape(3, 3)
        components[head] = {"target_count": loss["counts"][head], "state_support": support,
                            "ce": float(loss["components"][head]),
                            "accuracy": float((observed == predicted).double().mean()),
                            "unsupported_states": [state for state, count in support.items() if not count],
                            "confusion_observed_rows_predicted_columns": confusion.tolist()}
    components["common_extent"] = {
        "status": "NOT_TRAINED", "source_target_count": int(targets["mask"][:, 5].sum()),
        "scored_target_count": 0, "ce": None,
    }
    return components, float(loss["total"])


def _partial_report(folder, run, digest):
    if (run["config"].get("active_heads") != list(PARTIAL_EVIDENCE_HEADS) or run.get("extent_status") != "NOT_TRAINED"
            or run.get("objective_mode") != _PARTIAL_EVIDENCE_OBJECTIVE):
        raise ValueError("partial run task scope differs")
    check_manifest = run["check_input_manifest"]
    if run["check_input_manifest_sha256"] != _json_hash(check_manifest):
        raise ValueError("partial CHECK manifest differs")
    fitting = checking = None
    macro_fit = macro_check = None
    comparison = None
    screen = "NOT_EVALUATED"
    if run["status"] == "COMPLETED_SOURCE_FIT":
        if run["execution"]["completed_steps"] != run["config"]["steps"] or run["failure"] is not None:
            raise ValueError("completed partial run has inconsistent execution state")
        if len(run["history"]) != run["config"]["steps"] or [row["step"] for row in run["history"]] != list(range(1, run["config"]["steps"] + 1)):
            raise ValueError("partial update history differs from the completed step count")
        checkpoint = run["checkpoint"]
        if checkpoint["path"] != "checkpoint.pt" or sha256_file(folder / checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("saved evidence checkpoint differs from the run")
        fitting, macro_fit = _partial_metrics(run["input_manifest"], run["predictions"])
        if check_manifest is not None:
            _validate_partial_roles(run["input_manifest"], check_manifest)
            if any(role["partial_scope"].get("config_sha256") != run["config_sha256"]
                   for role in (run["input_manifest"], check_manifest)):
                raise ValueError("saved partial role configuration differs")
            checking, macro_check = _partial_metrics(check_manifest, run["check_predictions"])
            comparison = {}
            for head in PARTIAL_EVIDENCE_HEADS:
                fit_counts = fitting[head]["state_support"]
                check_counts = checking[head]["state_support"]
                total_fit, total_check = sum(fit_counts.values()), sum(check_counts.values())
                prior = {state: count / total_fit for state, count in fit_counts.items()}
                prior_ce = math.fsum(-check_counts[state] * math.log(prior[state])
                                     for state in EVIDENCE_STATES) / total_check
                comparison[head] = {"fit_only_prior": prior, "check_prior_ce": prior_ce,
                                    "check_model_ce": checking[head]["ce"],
                                    "ce_reduction": prior_ce - checking[head]["ce"],
                                    "strictly_better": checking[head]["ce"] < prior_ce}
            screen = ("SOURCE_AGREEMENT_SCREEN_PASSED" if all(item["strictly_better"] for item in comparison.values())
                      else "NO_ADVANTAGE_UNDER_FIXED_PARTIAL_CONDITION")
            if run["config"] != _partial_config():
                screen = "NOT_EVALUATED_FIXED_PROFILE"
        else:
            screen = "NOT_EVALUATED_NO_CHECK_ROLE"
    return {
        "schema_version": PARTIAL_REPORT_SCHEMA, "pipeline_version": METHOD_VERSION,
        "status": run["status"], "generated_at_utc": run["generated_at_utc"], "git_commit": run["git_commit"],
        "run_record_sha256": digest, "input_manifest_sha256": run["input_manifest_sha256"],
        "check_input_manifest_sha256": run["check_input_manifest_sha256"],
        "config_sha256": run["config_sha256"], "implementation_sha256": run["implementation_sha256"],
        "active_heads": list(PARTIAL_EVIDENCE_HEADS), "extent_status": "NOT_TRAINED",
        "objective_mode": _PARTIAL_EVIDENCE_OBJECTIVE,
        "components": fitting, "check_components": checking,
        "macro_fitting_ce": macro_fit, "macro_check_ce": macro_check,
        "fit_prior_comparison": comparison, "first_condition_screen": screen,
        "metric_dtype": "float64_from_saved_float32_logits",
        "execution": run["execution"], "failure": run["failure"],
        "checkpoint": run["checkpoint"] if run["status"] == "COMPLETED_SOURCE_FIT" else None,
        "independent_evaluation": False, "semantic_validity": "NOT_EVALUATED", "fixed_M_utility": "NOT_EVALUATED",
        "interpretation": "Partial exposed-source agreement only; no complete-E, independent anatomy or identity-utility acceptance.",
    }


def _diagnostic_image_key(sample, side):
    image = sample["images"][side]
    if not isinstance(image, dict):
        raise ValueError("saved native image key is malformed")
    size = image.get("size")
    digest = image.get("rgb_sha256")
    if (not isinstance(size, list) or len(size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in size)
            or not isinstance(digest, str) or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)):
        raise ValueError("saved native image key is malformed")
    return (digest, tuple(size)), {"rgb_sha256": digest, "size": size}


def _diagnostic_input_key(sample, head, side):
    image_key, image_record = _diagnostic_image_key(sample, side) if side else (None, None)
    if head == "visibility":
        return (image_key,), {"image": image_record}
    if head == "detail":
        region = sample["regions"][side]
        if (not isinstance(region, list) or len(region) != 4
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in region)):
            raise ValueError("saved detail input lacks exact finite ROI coordinates")
        return (image_key, tuple(region)), {"image": image_record, "source_roi_coordinates": region}
    image_keys = [_diagnostic_image_key(sample, name) for name in ("a", "b")]
    image_keys.sort(key=lambda item: item[0])
    return tuple(item[0] for item in image_keys), {"unordered_image_pair": [item[1] for item in image_keys]}


def _diagnostic_one_vs_rest_auc(observations):
    result = {}
    for index, state in enumerate(EVIDENCE_STATES):
        positive = [item["log_probabilities"][index] for item in observations if item["target"] == state]
        negative = [item["log_probabilities"][index] for item in observations if item["target"] != state]
        result[state] = (math.fsum(1.0 if value > other else 0.5 if value == other else 0.0
                                  for value in positive for other in negative) / (len(positive) * len(negative))
                        if positive and negative else None)
    return result


def _diagnostic_role(manifest, prediction, role, fit_counts=None):
    samples = manifest["samples"]
    logits, _, targets = _restore_predictions(samples, prediction, partial=True)
    logits = logits.double()
    cohort_counts, assessor_counts = {}, {}
    for row in samples:
        source = row["source"]
        cohort, assessor = source["cohort"], source["assessor_id"]
        cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1
        assessor_counts[assessor] = assessor_counts.get(assessor, 0) + 1
    visibility_region_counts = {presence: dict.fromkeys(EVIDENCE_STATES, 0)
                                for presence in ("region_present", "region_absent")}
    for row in samples:
        for side, field in (("a", "visibility_a"), ("b", "visibility_b")):
            state = row["targets"][field]
            if state is not None:
                presence = "region_present" if row["regions"][side] is not None else "region_absent"
                visibility_region_counts[presence][state] += 1
    role_result = {"role": role, "cohort_observation_counts": dict(sorted(cohort_counts.items())),
                   "assessor_observation_counts": dict(sorted(assessor_counts.items())), "heads": {}}
    role_result["visibility_by_region_presence"] = visibility_region_counts
    role_observations = {}
    for head, slots in zip(PARTIAL_EVIDENCE_HEADS, ((0, 2), (1, 3), (4,))):
        observations, state_counts, predicted_counts = [], dict.fromkeys(EVIDENCE_STATES, 0), dict.fromkeys(EVIDENCE_STATES, 0)
        confusion = [[0 for _ in EVIDENCE_STATES] for _ in EVIDENCE_STATES]
        groups = {row["dependency_group_id"]: dict.fromkeys(EVIDENCE_STATES, 0) for row in samples}
        input_groups = {}
        for position, row in enumerate(samples):
            for slot in slots:
                if not targets["mask"][position, slot]:
                    continue
                state_index = int(targets["values"][position, slot])
                state = EVIDENCE_STATES[state_index]
                field = EVIDENCE_COMPONENTS[slot]
                side = field.rsplit("_", 1)[1] if head != "same_side" else None
                key, rendered_key = _diagnostic_input_key(row, head, side)
                scores = logits[position, slot]
                log_probabilities = torch.log_softmax(scores, dim=0)
                probabilities = torch.softmax(scores, dim=0)
                predicted_index = int(torch.argmax(scores))
                predicted = EVIDENCE_STATES[predicted_index]
                nll = float(-log_probabilities[state_index])
                observation = {"position": position, "component": field, "dependency_group_id": row["dependency_group_id"],
                               "target": state, "predicted": predicted, "nll": nll,
                               "log_probabilities": [float(value) for value in log_probabilities],
                               "fit_prior_nll": None, "max_confidence": float(probabilities.max()),
                               "true_class_probability": float(probabilities[state_index]),
                               "source": row["source"], "side": side or "unordered_pair",
                               "regions": ({side: row["regions"][side]} if side else row["regions"])}
                observations.append(observation)
                state_counts[state] += 1
                predicted_counts[predicted] += 1
                confusion[state_index][predicted_index] += 1
                groups[row["dependency_group_id"]][state] += 1
                if key not in input_groups:
                    input_groups[key] = {"key": rendered_key, "observations": []}
                input_groups[key]["observations"].append(observation)
        count = len(observations)
        role_total = sum(state_counts.values())
        prior_counts = fit_counts[head] if fit_counts is not None else state_counts
        prior_total = sum(prior_counts.values())
        for item in observations:
            item["fit_prior_nll"] = -math.log(prior_counts[item["target"]] / prior_total)
        class_priors = ({state: state_counts[state] / role_total for state in EVIDENCE_STATES}
                        if role_total else {state: None for state in EVIDENCE_STATES})
        nlls = [item["nll"] for item in observations]
        errors = [item for item in observations if item["target"] != item["predicted"]]
        supported = [state for state in EVIDENCE_STATES if state_counts[state]]
        accuracy = (sum(confusion[index][index] for index in range(len(EVIDENCE_STATES))) / count
                    if count else None)
        recalls = {state: (confusion[index][index] / state_counts[state] if state_counts[state] else None)
                   for index, state in enumerate(EVIDENCE_STATES)}
        state_ce = {state: (math.fsum(item["nll"] for item in observations if item["target"] == state)
                            / state_counts[state] if state_counts[state] else None)
                    for state in EVIDENCE_STATES}
        input_conflicts, minimum_errors, entropy_terms = [], 0, []
        for group in sorted(input_groups, key=repr):
            values = input_groups[group]["observations"]
            label_counts = {state: sum(item["target"] == state for item in values) for state in EVIDENCE_STATES}
            size = len(values)
            minimum_errors += size - max(label_counts.values())
            entropy_terms.append(size * math.fsum(
                -(number / size) * math.log(number / size) for number in label_counts.values() if number
            ))
            if sum(number > 0 for number in label_counts.values()) > 1:
                input_conflicts.append({"input_key": input_groups[group]["key"], "target_counts": label_counts,
                                        "positions": [{"sample_index": item["position"], "component": item["component"]}
                                                      for item in values],
                                        "observations": [{key: item[key] for key in (
                                            "position", "component", "source", "side", "regions", "target")}
                                            for item in values]})
        entropy_total = math.fsum(entropy_terms)
        result = {
            "target_count": count, "true_state_counts": state_counts, "predicted_state_counts": predicted_counts,
            "class_prior_probabilities": class_priors, "confusion_true_rows_predicted_columns": confusion,
            "cross_entropy_nats": math.fsum(nlls) / count if count else None,
            "per_state_cross_entropy_nats": state_ce, "per_state_recall": recalls,
            "per_state_one_vs_rest_auc": _diagnostic_one_vs_rest_auc(observations),
            "balanced_recall": math.fsum(recalls[state] for state in supported) / len(supported) if supported else None,
            "balanced_recall_supported_states": supported,
            "accuracy": accuracy,
            "error_count": len(errors),
            "mean_max_confidence_on_errors": (math.fsum(item["max_confidence"] for item in errors) / len(errors)
                                                if errors else None),
            "mean_true_class_probability_on_errors": (math.fsum(item["true_class_probability"] for item in errors) / len(errors)
                                                       if errors else None),
            "group_state_support": [{"dependency_group_id": group, "target_count": sum(counts.values()),
                                     "state_counts": counts} for group, counts in sorted(groups.items())],
            "identical_input_analysis": {
                "unique_input_count": len(input_groups), "conflicting_input_count": len(input_conflicts),
                "unavoidable_empirical_error_count": minimum_errors if count else None,
                "empirical_accuracy_ceiling": 1 - minimum_errors / count if count else None,
                "conditional_entropy_floor_nats": entropy_total / count if count else None,
                "observed_cross_entropy_minus_entropy_floor_nats": (
                    math.fsum(nlls) / count - entropy_total / count if count else None),
                "observed_accuracy_gap_to_ceiling": (
                    1 - minimum_errors / count - accuracy if count else None),
                "conflicts": input_conflicts,
            },
        }
        role_result["heads"][head] = result
        role_observations[head] = observations
    return role_result, role_observations


def _diagnostic_check_group_losses(head, observations, saved_report, all_groups):
    groups = {group: [] for group in all_groups}
    for item in observations:
        groups.setdefault(item["dependency_group_id"], []).append(item)
    group_rows, positive_group_losses = [], []
    for group in sorted(groups):
        rows = groups.get(group, [])
        by_state = {}
        for state in EVIDENCE_STATES:
            selected = [item for item in rows if item["target"] == state]
            model_sum = math.fsum(item["nll"] for item in selected)
            prior_sum = math.fsum(item["fit_prior_nll"] for item in selected)
            by_state[state] = {"target_count": len(selected), "model_ce_sum": model_sum,
                               "fit_prior_ce_sum": prior_sum,
                               "excess_loss_sum": math.fsum(item["nll"] - item["fit_prior_nll"] for item in selected)}
        model_sum = math.fsum(value["model_ce_sum"] for value in by_state.values())
        prior_sum = math.fsum(value["fit_prior_ce_sum"] for value in by_state.values())
        excess_sum = math.fsum(value["excess_loss_sum"] for value in by_state.values())
        positive = excess_sum if excess_sum > 0 else 0.0
        if excess_sum > 0:
            positive_group_losses.append((group, positive))
        group_rows.append({"dependency_group_id": group, "target_count": len(rows),
                           "state_losses": by_state, "model_ce_sum": model_sum,
                           "fit_prior_ce_sum": prior_sum, "excess_loss_sum": excess_sum,
                           "positive_excess_loss_sum": positive})
    count = len(observations)
    model_sum = math.fsum(row["model_ce_sum"] for row in group_rows)
    prior_sum = math.fsum(row["fit_prior_ce_sum"] for row in group_rows)
    excess_sum = math.fsum(row["excess_loss_sum"] for row in group_rows)
    positive_sum = math.fsum(value for _, value in positive_group_losses)
    largest = max((value for _, value in positive_group_losses), default=None)
    largest_groups = [group for group, value in positive_group_losses if value == largest] if largest is not None else []
    saved_model = saved_report["check_components"][head]["ce"]
    saved_prior = saved_report["fit_prior_comparison"][head]["check_prior_ce"]
    return {
        "target_count": count, "model_ce_sum": model_sum, "fit_prior_ce_sum": prior_sum,
        "model_minus_prior_loss_sum": excess_sum,
        "model_ce": model_sum / count if count else None,
        "fit_prior_ce": prior_sum / count if count else None,
        "model_minus_prior_ce": excess_sum / count if count else None,
        "groups_with_positive_excess_count": len(positive_group_losses),
        "positive_group_excess_sum": positive_sum,
        "largest_positive_group_share": largest / positive_sum if positive_sum else None,
        "largest_positive_group_ids": largest_groups,
        "groups": group_rows,
        "reconciliation_to_saved_report": {
            "saved_model_ce": saved_model, "group_sum_model_ce": model_sum / count if count else None,
            "model_ce_delta": model_sum / count - saved_model if count else None,
            "saved_fit_prior_ce": saved_prior, "group_sum_fit_prior_ce": prior_sum / count if count else None,
            "fit_prior_ce_delta": prior_sum / count - saved_prior if count else None,
            "saved_model_minus_prior_ce": saved_model - saved_prior,
            "group_sum_model_minus_prior_ce": excess_sum / count if count else None,
            "model_minus_prior_ce_delta": excess_sum / count - (saved_model - saved_prior) if count else None,
        },
    }


def diagnose_evidence_training(folder):
    """Describe one completed partial fit from its saved JSON artifacts, without model calls."""
    folder = Path(folder).resolve()
    run_path, report_path = folder / "run.json", folder / "report.json"
    run, run_digest = _read_record(run_path)
    saved_report, report_digest = _read_record(report_path)
    if (run.get("schema_version") != PARTIAL_RUN_SCHEMA or run.get("pipeline_version") != METHOD_VERSION
            or run.get("status") != "COMPLETED_SOURCE_FIT" or run.get("config") != _partial_config()
            or run.get("extent_status") != "NOT_TRAINED" or run.get("objective_mode") != _PARTIAL_EVIDENCE_OBJECTIVE
            or run.get("check_input_manifest") is None):
        raise ValueError("diagnosis requires the completed fixed partial FIT/CHECK run")
    replay = regenerate_evidence_report(folder)
    if saved_report != replay:
        raise ValueError("saved report differs from the exact replay of its run")
    fit, fit_observations = _diagnostic_role(run["input_manifest"], run["predictions"], "FIT")
    fit_counts = {head: fit["heads"][head]["true_state_counts"] for head in PARTIAL_EVIDENCE_HEADS}
    check, check_observations = _diagnostic_role(run["check_input_manifest"], run["check_predictions"], "CHECK",
                                                  fit_counts=fit_counts)
    for role, role_observations in ((fit, fit_observations), (check, check_observations)):
        for head in PARTIAL_EVIDENCE_HEADS:
            result = role["heads"][head]
            majority = max(fit_counts[head].values())
            majority_states = [state for state in EVIDENCE_STATES if fit_counts[head][state] == majority]
            accuracy_by_state = {state: sum(item["target"] == state for item in role_observations[head])
                                 / len(role_observations[head]) if role_observations[head] else None
                                 for state in majority_states}
            if role["role"] == "FIT":
                fit_total = sum(fit_counts[head].values())
                majority_accuracy = majority / fit_total if fit_total else None
            else:
                majority_accuracy = accuracy_by_state[majority_states[0]] if len(majority_states) == 1 else None
            result["fit_only_majority_states"] = majority_states
            result["fit_only_majority_baseline_accuracy"] = majority_accuracy
            result["fit_only_majority_accuracy_by_state"] = accuracy_by_state
            prior_losses = [item["fit_prior_nll"] for item in role_observations[head]]
            result["fit_only_frequency_prior_ce_nats"] = (
                math.fsum(prior_losses) / len(prior_losses) if prior_losses else None)
    all_check_groups = {row["dependency_group_id"] for row in run["check_input_manifest"]["samples"]}
    group_losses = {head: _diagnostic_check_group_losses(head, check_observations[head], saved_report,
                                                         all_check_groups)
                    for head in PARTIAL_EVIDENCE_HEADS}
    diagnostic_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                       capture_output=True, text=True).stdout.strip()
    result = {
        "schema_version": DIAGNOSIS_SCHEMA, "pipeline_version": DIAGNOSIS_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": diagnostic_commit,
        "diagnostic_implementation_sha256": {name: sha256_file(ROOT / name)
                                             for name in DIAGNOSIS_IMPLEMENTATION_FILES},
        "source": {"run_path": str(run_path), "run_sha256": run_digest,
                   "report_path": str(report_path), "report_sha256": report_digest,
                   "run_schema_version": run["schema_version"], "report_schema_version": saved_report["schema_version"],
                   "pipeline_version": run["pipeline_version"], "git_commit": run["git_commit"],
                   "generated_at_utc": run["generated_at_utc"], "config": run["config"],
                   "config_sha256": run["config_sha256"],
                   "input_manifest_sha256": run["input_manifest_sha256"],
                   "check_input_manifest_sha256": run["check_input_manifest_sha256"],
                   "first_condition_screen": saved_report["first_condition_screen"]},
        "active_heads": list(PARTIAL_EVIDENCE_HEADS), "extent_status": "NOT_TRAINED",
        "roles": {"FIT": fit, "CHECK": check}, "check_group_loss_decomposition": group_losses,
        "interpretation": "Post hoc source agreement diagnosis only. Visibility labels concern image-level visibility of the specified lateral-torso anatomy; ROI presence is descriptive metadata, not label meaning. Fixed-score AUROC is descriptive, not independent validation. No causal ranking, population generalization, visual retention or feature separability is identified.",
        "input_bound_interpretation": "Equal saved native input keys are sufficient for input equality under the declared deterministic route; distinct keys may still alias after preprocessing or feature extraction. These role-local empirical bounds are explanatory only, not fitted CHECK baselines, actual feature-equality claims or population Bayes error.",
        "limitations": ["Saved artifacts do not identify actual feature separability or visual marking retention.",
                        "They do not identify new-region semantics, performance on new regions or population generalization.",
                        "They do not establish causes of the CHECK gap or independent observations."],
    }
    _safe_metadata(result, "saved evidence diagnosis")
    return result
