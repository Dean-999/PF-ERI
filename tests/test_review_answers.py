import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from pferi.data.core import load_config
from pferi.data.evidence import load_learning_bundle, evidence_target, summarize_learning_bundle
from pferi.data.review_answers import (
    collect_review_answers, inspect_review_preparation, summarize_review_answers,
)
from pferi.data.review_materials import (
    load_review_inventory, prepare_qualification, register_qualification_exposure,
)
from test_review_materials import _fixture


def _review(tmp_path):
    config, closed, *_ = _fixture(tmp_path / "source")
    root = tmp_path / "qualification"
    preparation = prepare_qualification(config, root, closed_input_path=closed)
    bundle = json.loads((root / "private/learning.json").read_text())
    case_id = bundle["cases"][0]["case_id"]
    canonical = {
        "a": {"visibility": "YES", "detail": "YES", "region": [0.1, 0.2, 0.6, 0.8]},
        "b": {"visibility": "YES", "detail": "NO", "region": [0.2, 0.1, 0.9, 0.7]},
        "same_side": "YES", "common_extent": "YES",
    }
    paths = []
    for assessor, binding in preparation["packets"].items():
        order = binding["image_order"][case_id]
        components = {
            "a": canonical[order["a"]], "b": canonical[order["b"]],
            "same_side": "YES", "common_extent": "YES",
        }
        answers = {
            "schema_version": "pferi.review_answers.1", "packet_id": binding["packet_id"],
            "assessor_id": assessor, "session_wall_seconds": 123.0,
            "judgments": [{
                "case_id": case_id, "prior_exposure": "NO", "elapsed_seconds": 90.0,
                "status": "COMPLETE", "components": components, "reason": "synthetic anatomy note",
            }],
        }
        if assessor == "assessor_a":
            answers["judgments"].append({
                "case_id": bundle["cases"][1]["case_id"], "prior_exposure": "UNKNOWN",
                "elapsed_seconds": 10, "status": "INCOMPLETE", "components": None,
                "reason": "stopped before completing the case",
            })
        path = tmp_path / f"{assessor}.json"
        path.write_text(json.dumps(answers), encoding="utf-8")
        paths.append(path)
    return config, root, paths, canonical


def test_collector_preserves_originals_maps_display_sides_and_does_not_adjudicate(tmp_path):
    config, root, paths, canonical = _review(tmp_path)
    originals = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    originals.update({path: path.read_bytes() for path in paths})
    inspection = inspect_review_preparation(root)
    assert inspection["status"] == "ARTIFACT_BINDINGS_VERIFIED"
    assert inspection["learning"]["evidence_reference_states"]["MISSING"] == 6
    output = root / "private/collected"
    receipt = collect_review_answers(root, paths, output)
    inventory = load_review_inventory(config)
    bundle = load_learning_bundle(output / "learning.json", inventory)
    assert receipt["automatic_resolution"] is False
    assert len(bundle["cases"][0]["judgments"]) == 2
    for judgment in bundle["cases"][0]["judgments"]:
        assert judgment["components"] == canonical
    assert all(case["resolution"] is None and evidence_target(case) is None for case in bundle["cases"])
    summary = summarize_learning_bundle(bundle, inventory)
    assert summary["evidence_reference_states"]["UNADJUDICATED"] == 1
    assert summary["evidence_reference_states"]["INCOMPLETE"] == 1
    assert summary["evidence_reference_states"]["MISSING"] == 4
    assert all(path.read_bytes() == value for path, value in originals.items())
    with pytest.raises(FileExistsError):
        collect_review_answers(root, paths, output)
    with pytest.raises(ValueError, match="private directory"):
        collect_review_answers(root, paths, root / "assessor_a/collected")


def test_measurability_packet_inspection_and_collection_verify_protocol_snapshot(tmp_path):
    config, closed, *_ = _fixture(tmp_path / "source", measurability=True)
    root = tmp_path / "measurability"
    preparation = prepare_qualification(config, root, closed_input_path=closed, protocol="measurability")
    receipt_path = root / "private/preparation.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["implementation_files"][0]["sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    inspection = inspect_review_preparation(root)
    assert inspection["status"] == "ARTIFACT_BINDINGS_VERIFIED"
    assert inspection["delivered_cases"] == {"assessor_a": 12, "assessor_b": 12}

    paths = []
    for assessor, binding in preparation["packets"].items():
        answer_path = tmp_path / f"{assessor}-measurability.json"
        answer_path.write_text(json.dumps({
            "schema_version": "pferi.review_answers.1", "packet_id": binding["packet_id"],
            "assessor_id": assessor, "session_wall_seconds": 0, "judgments": [],
        }), encoding="utf-8")
        paths.append(answer_path)
    collected = collect_review_answers(root, paths, root / "private/collected")
    assert collected["automatic_resolution"] is False
    collected_bundle = load_learning_bundle(
        root / "private/collected/learning.json", load_review_inventory(config),
    )
    assert len(collected_bundle["cases"]) == 12

    snapshot = root / "private/protocol.txt"
    exposure = load_config(config)["paths"]["exposure"]
    exposure_before = Path(exposure).read_bytes()
    snapshot.write_bytes(snapshot.read_bytes() + b" ")
    with pytest.raises(ValueError, match="preparation input changed: protocol"):
        inspect_review_preparation(root)
    with pytest.raises(ValueError, match="protocol snapshot changed"):
        register_qualification_exposure(root)
    assert Path(exposure).read_bytes() == exposure_before


@pytest.mark.parametrize("defect", ["wrong_packet", "duplicate_case", "invalid_component", "duplicate_assessor"])
def test_collector_rejects_mismatched_or_invalid_answers_before_writing(tmp_path, defect):
    _, root, paths, _ = _review(tmp_path)
    answers = json.loads(paths[0].read_text())
    if defect == "wrong_packet":
        answers["packet_id"] = "wrong"
    elif defect == "duplicate_case":
        answers["judgments"].append(copy.deepcopy(answers["judgments"][0]))
    elif defect == "invalid_component":
        answers["judgments"][0]["components"].update(same_side="NO", common_extent="YES")
    else:
        paths = [paths[0], paths[0]]
    paths[0].write_text(json.dumps(answers), encoding="utf-8")
    output = root / "private/collected"
    with pytest.raises(ValueError):
        collect_review_answers(root, paths, output)
    assert not output.exists()


def test_inspection_rejects_changed_delivery_artifacts(tmp_path):
    _, root, _, _ = _review(tmp_path)
    page = root / "assessor_a/index.html"
    page.write_text("changed page", encoding="utf-8")
    with pytest.raises(ValueError, match="page binding changed"):
        inspect_review_preparation(root)


def test_inspection_rejects_native_source_changes(tmp_path):
    config, root, _, _ = _review(tmp_path)
    image_root = load_config(config)["paths"]["image_root"]
    bundle = json.loads((root / "private/learning.json").read_text())
    source = Path(image_root) / bundle["cases"][0]["images"]["a"]["source_path"]
    with Image.open(source) as opened:
        pixels = opened.convert("RGB")
    pixels.putpixel((0, 0), (255, 0, 0))
    pixels.save(source)
    with pytest.raises(ValueError, match="native source/crop binding changed"):
        inspect_review_preparation(root)


def _collect(tmp_path):
    _, root, answer_paths, _ = _review(tmp_path)
    output = root / "private/collected"
    collect_review_answers(root, answer_paths, output)
    return root, output, answer_paths


def _write_canonical_answer(path, order, components):
    answers = json.loads(path.read_text(encoding="utf-8"))
    answers["judgments"][0]["components"] = {
        "a": components[order["a"]], "b": components[order["b"]],
        "same_side": components["same_side"],
        "common_extent": components["common_extent"],
    }
    path.write_text(json.dumps(answers), encoding="utf-8")


def test_summary_verifies_mapping_and_reports_only_complete_pair_agreement(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pferi.data.review_materials.random.SystemRandom.shuffle",
        lambda self, items: items.reverse(),
    )
    _, root, paths, _ = _review(tmp_path)
    preparation = json.loads((root / "private/preparation.json").read_text(encoding="utf-8"))
    bundle = json.loads((root / "private/learning.json").read_text(encoding="utf-8"))
    case_id = bundle["cases"][0]["case_id"]
    components_a = {
        "a": {"visibility": "YES", "detail": "YES", "region": [0.1, 0.2, 0.6, 0.8]},
        "b": {"visibility": "YES", "detail": "YES", "region": [0.2, 0.1, 0.9, 0.7]},
        "same_side": "YES", "common_extent": "YES",
    }
    components_b = {
        "a": {"visibility": "YES", "detail": "UNKNOWN", "region": [0.1, 0.2, 0.6, 0.8]},
        "b": {"visibility": "NO", "detail": "UNKNOWN", "region": None},
        "same_side": "YES", "common_extent": "NO",
    }
    for assessor, components in (("assessor_a", components_a), ("assessor_b", components_b)):
        order = preparation["packets"][assessor]["image_order"][case_id]
        _write_canonical_answer(paths[0] if assessor == "assessor_a" else paths[1], order, components)

    output = root / "private/collected"
    collect_review_answers(root, paths, output)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    summary = summarize_review_answers(output)
    packet = json.loads((root / "assessor_a/packet.json").read_text(encoding="utf-8"))

    assert summary["raw_mapping_verified"] is True
    assert summary["automatic_adjudication"] is False
    assert summary["interpretation"]["formal_evaluation"] is False
    assert summary["assessors"]["assessor_a"]["case_counts"] == {
        "COMPLETE": 1, "INCOMPLETE": 1, "MISSING": 4,
    }
    assert summary["assessors"]["assessor_b"]["case_counts"] == {
        "COMPLETE": 1, "INCOMPLETE": 0, "MISSING": 5,
    }
    assert summary["assessors"]["assessor_a"]["prior_exposure_counts"] == {
        "YES": 0, "NO": 1, "UNKNOWN": 1,
    }
    assert summary["assessors"]["assessor_a"]["per_case_elapsed_seconds"] == {
        "judgment_count": 2, "sum": 100, "median": 50.0,
    }
    assert summary["assessors"]["assessor_a"]["session_wall_seconds"] == 123.0

    case = next(case for case in summary["cases"] if case["case_id"] == case_id)
    assert case["assessors"]["assessor_a"]["components"] == components_a
    assert case["assessors"]["assessor_b"]["components"] == components_b
    assert case["assessors"]["assessor_a"]["displayed_case_number"] == next(
        index for index, packet_case in enumerate(packet["cases"], 1)
        if packet_case["case_id"] == case_id
    )
    assert case["assessors"]["assessor_a"]["reason"] == "synthetic anatomy note"
    assert case["component_differences"] == ["detail_a", "visibility_b", "detail_b", "common_extent"]

    agreement = summary["agreement"]
    assert agreement["eligible_complete_pair_cases"] == 1
    assert agreement["all_six_components_agree_cases"] == 0
    assert agreement["image_components"]["visibility"] == {
        "exact_matches": 1, "denominator": 2, "agreement_fraction": 0.5,
    }
    assert agreement["image_components"]["detail"]["exact_matches"] == 0
    assert agreement["detail_when_both_regions_located"] == {
        "exact_matches": 0, "denominator": 1, "agreement_fraction": 0.0,
    }
    assert agreement["components"]["visibility_a"]["exact_matches"] == 1
    assert agreement["components"]["detail_a"]["exact_matches"] == 0
    assert agreement["pooled_components"] == {
        "exact_matches": 2, "denominator": 6, "agreement_fraction": 2 / 6,
    }
    assert agreement["derived_judgment_state_agreement"]["denominator"] == 1
    assert agreement["derived_judgment_state_agreement"]["exact_matches"] == 0
    assert "not adjudicated truth" in agreement["derived_judgment_state_agreement"]["interpretation"]

    aggregate = summary["aggregate_distributions"]
    assert aggregate["complete_raw_judgments"] == 2
    assert aggregate["images"]["detail"] == {"YES": 2, "NO": 0, "UNKNOWN": 2}
    assert aggregate["images"]["unknown_detail_by_context"] == {
        "structural_unlocated": 1, "located_visibility_yes": 1,
    }
    assert summary["source_provider_strata"]
    assert summary["learning"]["evidence_reference_states"]["UNADJUDICATED"] == 1
    assert "one case per stratum does not establish precision" in summary["interpretation"]["strata"]
    assert all(path.read_bytes() == content for path, content in before.items())


def test_summary_zero_support_has_null_agreement_and_cli_prints_json(tmp_path):
    _, root, paths, _ = _review(tmp_path)
    output = root / "private/collected"
    collect_review_answers(root, paths[:1], output)
    summary = summarize_review_answers(output)
    assert summary["agreement"]["eligible_complete_pair_cases"] == 0
    assert summary["agreement"]["components"]["visibility_a"]["denominator"] == 0
    assert summary["agreement"]["components"]["visibility_a"]["agreement_fraction"] is None
    assert summary["agreement"]["pooled_components"]["agreement_fraction"] is None
    assert summary["agreement"]["detail_when_both_regions_located"]["agreement_fraction"] is None
    assert summary["agreement"]["derived_judgment_state_agreement"]["agreement_fraction"] is None

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_review.py"
    cli = subprocess.run(
        [sys.executable, str(script), "summarize", str(output)],
        check=True, capture_output=True, text=True,
    )
    cli_result = json.loads(cli.stdout)
    assert cli_result["schema_version"] == "pferi.review_summary.1"


@pytest.mark.parametrize("artifact", ["answer", "learning"])
def test_summary_rejects_changed_raw_answer_or_learning_bundle(tmp_path, artifact):
    root, output, paths = _collect(tmp_path)
    target = paths[0] if artifact == "answer" else output / "learning.json"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="binding changed"):
        summarize_review_answers(output)


def _detail_export_fixture():
    packet = {"packet_id": "aa", "assessor_id": "assessor_a", "cases": [
        {"case_id": "bb", "comparisons": [{"comparison_id": "cc"}, {"comparison_id": "dd"}]}]}
    export = {"schema_version": "pferi.detail_trial_answers.1", "packet_id": "aa",
              "assessor_id": "assessor_a", "session_wall_seconds": 9, "judgments": [{
                  "case_id": "bb", "prior_exposure": "NO", "status": "COMPLETE",
                  "components": {"visibility": "YES", "native_detail": "YES", "comparisons": [
                      {"comparison_id": "cc", "relative_detail": "A_CLEARER"},
                      {"comparison_id": "dd", "relative_detail": "INDISTINGUISHABLE"}]},
                  "reason": "A located shoulder-to-mid-torso patch.", "technical_failure": None}]}
    return packet, export


def test_relative_answers_are_not_pair_evidence_targets():
    from pferi.data.review_answers import _validated_detail_export
    packet, export = _detail_export_fixture()
    assert _validated_detail_export(export, packet)["bb"]["components"]["native_detail"] == "YES"
    export["judgments"] = []
    assert _validated_detail_export(export, packet) == {}


@pytest.mark.parametrize("mutation", ["wrong_packet", "duplicate", "comparison", "structural", "incomplete", "identity", "time"])
def test_relative_answer_trust_boundary_rejects_invalid_exports(mutation):
    from pferi.data.review_answers import _validated_detail_export
    packet, export = _detail_export_fixture()
    item = export["judgments"][0]
    if mutation == "wrong_packet":
        export["packet_id"] = "other"
    elif mutation == "duplicate":
        export["judgments"].append(copy.deepcopy(item))
    elif mutation == "comparison":
        item["components"]["comparisons"][1]["comparison_id"] = "unknown"
    elif mutation == "structural":
        item["components"]["visibility"] = "UNKNOWN"
    elif mutation == "incomplete":
        item["status"] = "INCOMPLETE"
    elif mutation == "identity":
        item["identity"] = "SAME"
    else:
        export["session_wall_seconds"] = True
    with pytest.raises(ValueError):
        _validated_detail_export(export, packet)


def test_detail_summary_maps_private_sides_and_never_adjudicates(tmp_path):
    from pferi.data.detail_trial import prepare_detail_trial
    from pferi.data.review_answers import summarize_detail_answers
    from test_detail_trial import _fixture as detail_fixture

    config, *_ = detail_fixture(tmp_path)
    folder = tmp_path / "detail"
    preparation = prepare_detail_trial(config, folder)
    paths = []
    for assessor, binding in preparation["packets"].items():
        packet = json.loads((folder / binding["path"]).read_text())
        judgments = []
        for case in packet["cases"]:
            comparisons = []
            for item in case["comparisons"]:
                mapping = binding["comparison_mapping"][case["case_id"]][item["comparison_id"]]
                rank = mapping["original_side"].upper() + "_CLEARER" if mapping["condition"] == "GAUSSIAN_BLUR" else "INDISTINGUISHABLE"
                comparisons.append({"comparison_id": item["comparison_id"], "relative_detail": rank})
            judgments.append({"case_id": case["case_id"], "prior_exposure": "NO", "status": "COMPLETE",
                              "components": {"visibility": "YES", "native_detail": "YES", "comparisons": comparisons},
                              "reason": "Fixture anatomy basis pending human review.", "technical_failure": None})
        export = {"schema_version": "pferi.detail_trial_answers.1", "packet_id": packet["packet_id"],
                  "assessor_id": assessor, "session_wall_seconds": 12, "judgments": judgments}
        path = tmp_path / f"{assessor}.json"
        path.write_text(json.dumps(export))
        paths.append(path)
    before = {path: path.read_bytes() for path in paths}
    summary = summarize_detail_answers(folder, paths)
    assert summary["categorical_flags"]["all_expected_pending_anatomical_review"]
    assert summary["scientific_disposition"] == "PENDING_ANATOMICAL_BASIS_REVIEW"
    assert not summary["automatic_adjudication"] and not summary["training_targets_created"]
    assert all(path.read_bytes() == original for path, original in before.items())
    record = json.loads(paths[0].read_text())
    judgment = record["judgments"][0]
    mapping = preparation["packets"]["assessor_a"]["comparison_mapping"][judgment["case_id"]]
    for comparison in judgment["components"]["comparisons"]:
        private = mapping[comparison["comparison_id"]]
        if private["condition"] == "GAUSSIAN_BLUR":
            comparison["relative_detail"] = "B_CLEARER" if private["original_side"] == "a" else "A_CLEARER"
        else:
            comparison["relative_detail"] = "A_CLEARER"
    paths[0].write_text(json.dumps(record))
    contradicted = summarize_detail_answers(folder, paths)
    assert contradicted["categorical_flags"]["sham_difference_claim"]
    assert contradicted["categorical_flags"]["blur_reversal_on_informative_case"]
    assert not contradicted["categorical_flags"]["all_expected_pending_anatomical_review"]
    paths[0].write_bytes(before[paths[0]])
    late = json.loads(paths[0].read_text())
    late["session_wall_seconds"] = 601
    paths[0].write_text(json.dumps(late))
    overdue = summarize_detail_answers(folder, paths)
    assert overdue["session_exceeds_ceiling"]["assessor_a"]
    assert overdue["budget_compliance"] == "NOT_ESTABLISHED"
    assert not overdue["categorical_flags"]["all_expected_pending_anatomical_review"]
    paths[0].write_bytes(before[paths[0]])
    # A missing case is retained and cannot satisfy the all-source condition.
    record = json.loads(paths[0].read_text())
    record["judgments"].pop()
    paths[0].write_text(json.dumps(record))
    missing = summarize_detail_answers(folder, paths)
    assert not missing["categorical_flags"]["all_expected_pending_anatomical_review"]
    assert any(judgment["status"] == "MISSING" for row in missing["cases"] for judgment in row["judgments"].values())
    with pytest.raises(ValueError, match="both"):
        summarize_detail_answers(folder, paths[:1])
