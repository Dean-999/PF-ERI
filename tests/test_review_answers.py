import copy
import json
from pathlib import Path

import pytest
from PIL import Image

from pferi.data.core import load_config
from pferi.data.evidence import load_learning_bundle, evidence_target, summarize_learning_bundle
from pferi.data.review_answers import collect_review_answers, inspect_review_preparation
from pferi.data.review_materials import prepare_qualification, load_review_inventory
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
