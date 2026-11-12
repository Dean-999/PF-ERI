import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

from pferi.data import risk


def _nomination_fixture():
    sources = ["snpa", "foe_bohemia", "foe_carpaths"]
    images, groups = [], []
    for source in sources:
        for number in range(6):
            identity = f"{source}_{number}"
            group = f"rg_{identity}"
            ids = []
            for encounter in range(3):
                for photo in range(2):
                    image_id = f"{identity}_{encounter}_{photo}"
                    ids.append(image_id)
                    images.append({
                        "image_id": image_id, "group_id": group, "individual_id": identity,
                        "source": source, "encounter_id": f"{identity}_e{encounter}",
                        "metadata_eligible": True,
                    })
            groups.append({"group_id": group, "identity_ids": [identity], "image_ids": ids})
    shared_ids = []
    for source in sources:
        for encounter in range(2):
            image_id = f"shared_{source}_{encounter}"
            shared_ids.append(image_id)
            images.append({"image_id": image_id, "group_id": "rg_shared", "individual_id": "shared",
                           "source": source, "encounter_id": f"{source}_e{encounter}",
                           "metadata_eligible": True})
    groups.append({"group_id": "rg_shared", "identity_ids": ["shared"], "image_ids": shared_ids})
    catalog = {"schema_version": risk.CATALOG_SCHEMA, "roles_assigned": False,
               "images": images, "groups": groups}
    design = {
        "schema_version": risk.NOMINATION_SCHEMA, "method_version": risk.NOMINATION_METHOD,
        "resources_config": "resources.yaml", "source_catalog": "catalog", "seed": 20261030,
        "sources": sources, "fit_groups_per_source": 3, "tune_groups_per_source": 2,
        "extraction_max_seconds": 600,
    }
    return catalog, design


def test_nomination_is_deterministic_and_balances_actual_image_marginals():
    catalog, design = _nomination_fixture()
    selection, nomination = risk.nominate_risk_selection(catalog, design)
    shuffled = {**catalog, "images": list(reversed(catalog["images"])),
                "groups": list(reversed(catalog["groups"]))}
    assert risk.nominate_risk_selection(shuffled, design) == (selection, nomination)
    assert nomination["counts"] == {
        "group_count": 15, "represented_identity_count": 15, "image_count": 30, "pair_count": 39,
    }
    assert nomination["training_run_admitted"] is False
    assert nomination["real_scores"] == "NOT_EXTRACTED"
    assert nomination["independent_test_certified"] is False
    members = nomination["representatives"]
    assert len({member["group_id"] for member in members}) == len(members)
    assert all(member["encounter_a"] != member["encounter_b"] for member in members)
    by_id = {image["image_id"]: image for image in catalog["images"]}
    weighted_occurrences = defaultdict(lambda: {0: 0, 1: 0})
    stratum_weights = defaultdict(lambda: {0: 0, 1: 0})
    seen = set()
    for pair in selection["pairs"]:
        a, b = by_id[pair["image_a"]], by_id[pair["image_b"]]
        role = selection["group_roles"][a["group_id"]]
        assert role == selection["group_roles"][b["group_id"]]
        assert a["source"] == b["source"]
        assert a["encounter_id"] != b["encounter_id"]
        key = frozenset((a["image_id"], b["image_id"]))
        assert len(key) == 2 and key not in seen
        seen.add(key)
        same = int(a["individual_id"] == b["individual_id"])
        for image in (a, b):
            weighted_occurrences[image["image_id"]][same] += pair["weight"]
        stratum_weights[(role, a["source"])][same] += pair["weight"]
    assert all(counts[0] == counts[1] > 0 for counts in weighted_occurrences.values())
    assert all(counts[0] == counts[1] > 0 for counts in stratum_weights.values())
    assert nomination["counts_by_role"]["FIT"]["pair_count"] == 27
    assert nomination["counts_by_role"]["TUNE"]["pair_count"] == 12


def test_nomination_stops_on_source_shortage_without_relaxing_design():
    catalog, design = _nomination_fixture()
    design["fit_groups_per_source"] = 100
    with pytest.raises(ValueError, match="representative components; needs"):
        risk.nominate_risk_selection(catalog, design)


@pytest.mark.parametrize("change", [
    {"seed": True}, {"sources": ["snpa", "snpa"]}, {"sources": ["unknown"]},
    {"fit_groups_per_source": 1}, {"tune_groups_per_source": False},
    {"extraction_max_seconds": 601}, {"method_version": "unsupported"},
])
def test_nomination_rejects_an_unsupported_design(change):
    catalog, design = _nomination_fixture()
    design.update(change)
    with pytest.raises(ValueError):
        risk.nominate_risk_selection(catalog, design)


def _resources(tmp_path):
    image_root = tmp_path / "images"
    image_rows = [
        ("img_a", "lynx_a", "snpa", "enc_a", "01-01-2026", "native mask a"),
        ("bridge", "lynx_a", "snpa", "enc_shared", "01-01-2026", "bridge mask"),
        ("img_b", "lynx_b", "snpa", "enc_shared", "01-01-2026", "native mask b"),
        ("img_c1", "lynx_c", "foe_bohemia", "enc_c1", "01-02-2026", "native mask c1"),
        ("img_c2", "lynx_c", "foe_bohemia", "enc_c2", "01-03-2026", "native mask c2"),
        ("img_unknown", "lynx_unknown", "snpa", "UNKNOWN", "01-04-2026", "unknown mask"),
        ("img_no_mask", "lynx_no_mask", "snpa", "enc_no_mask", "01-05-2026", ""),
    ]
    rows = []
    for image_id, identity, source, encounter, date, mask in image_rows:
        relative_path = f"CzechLynx/{source}/{identity}/{image_id}.jpg"
        path = image_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"dummy image bytes for {image_id}".encode("utf-8"))
        rows.append({
            "source": source,
            "date": date,
            "encounter": encounter,
            "unique_name": identity,
            "path": relative_path,
            "trap_id": "UNKNOWN" if image_id == "bridge" else "trap-1",
            "mask": mask,
            "pose": "UNKNOWN",
            "split-geo_aware": "train",
            "split-time_open": "UNKNOWN",
            "split-time_closed": "train",
            "split-pose": "test",
        })

    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": ["img_a"],
        "individual_ids": ["lynx_a"],
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    config = tmp_path / "resources.yaml"
    config.write_text(yaml.safe_dump({"paths": {
        "metadata_csv": str(metadata),
        "image_root": str(image_root),
        "exposure": str(exposure),
        "model_cache": str(tmp_path / "model-cache"),
    }}), encoding="utf-8")
    return config, image_root, metadata, exposure


def _selection(path, *, roles=None, pairs=None, extraction_max_seconds=120):
    selection = {
        "schema_version": "pferi.risk_pair_selection.1",
        "group_roles": roles if roles is not None else {"rg_lynx_a": "FIT"},
        "pairs": pairs if pairs is not None else [{
            "pair_id": "pair_a_b", "image_a": "img_a", "image_b": "img_b", "weight": 1.5,
        }],
        "extraction_max_seconds": extraction_max_seconds,
    }
    path.write_text(json.dumps(selection), encoding="utf-8")
    return selection


def test_catalog_closes_over_ineligible_unselected_bridge_rows(tmp_path):
    config, _, _, _ = _resources(tmp_path)
    catalog = risk.build_risk_catalog(config)

    assert catalog["schema_version"] == "pferi.risk_source_catalog.1"
    assert catalog["input_condition"] == "DATASET_MASK_BBOX_NATIVE_RGB"
    assert catalog["roles_assigned"] is False
    assert catalog["training_run_admitted"] is False
    assert catalog["checkpoint_overlap"] == "UNKNOWN"
    assert catalog["counts"] == {
        "image_count": 7, "eligible_image_count": 4, "identity_count": 5, "group_count": 4,
    }
    group = next(row for row in catalog["groups"] if row["group_id"] == "rg_lynx_a")
    assert group == {
        "group_id": "rg_lynx_a",
        "identity_ids": ["lynx_a", "lynx_b"],
        "image_ids": ["bridge", "img_a", "img_b"],
        "eligible_image_ids": ["img_a", "img_b"],
        "recorded_development": True,
    }
    images = {row["image_id"]: row for row in catalog["images"]}
    assert images["bridge"]["group_id"] == images["img_a"]["group_id"] == images["img_b"]["group_id"]
    assert images["img_a"]["recorded_development"] is True
    assert images["img_unknown"]["metadata_eligible"] is False
    assert "source_image_sha256" not in images["img_a"]
    assert "mask_text" not in images["img_a"]


def test_plan_binds_selected_raw_bytes_and_leaves_targets_pending(tmp_path):
    config, image_root, _, _ = _resources(tmp_path)
    image_a = image_root / "CzechLynx/snpa/lynx_a/img_a.jpg"
    image_b = image_root / "CzechLynx/snpa/lynx_b/img_b.jpg"
    image_b.write_bytes(image_a.read_bytes())
    selection_path = tmp_path / "selection.json"
    selection = _selection(
        selection_path,
        roles={"rg_lynx_a": "FIT", "rg_lynx_c": "TUNE"},
        pairs=[
            {"pair_id": "fit_pair", "image_a": "img_a", "image_b": "img_b", "weight": 2},
            {"pair_id": "tune_pair", "image_a": "img_c1", "image_b": "img_c2", "weight": 0.5},
        ],
    )
    selection_bytes = selection_path.read_bytes()

    plan = risk.prepare_risk_plan(config, selection_path)

    assert plan["schema_version"] == "pferi.risk_pair_plan.1"
    assert plan["input_condition"] == "DATASET_MASK_BBOX_NATIVE_RGB"
    assert plan["training_run_admitted"] is False
    assert plan["source_scope"] == "EXPLICIT_DEVELOPMENT_SELECTION_NOT_INDEPENDENCE_CERTIFIED"
    assert plan["extraction_max_seconds"] == 120
    assert plan["input_manifest"]["selection"] == {
        "path": str(selection_path.resolve()),
        "sha256": hashlib.sha256(selection_bytes).hexdigest(),
    }
    assert plan["group_roles"] == selection["group_roles"]
    assert plan["pairs"] == [
        {
            "pair_id": "fit_pair", "image_a": "img_a", "image_b": "img_b", "weight": 2,
            "role": "FIT", "identity_reference": 0, "score": None, "proposal": None,
            "error_target": None, "target_status": "PENDING_NATIVE_SCORE_AND_TUNE_THRESHOLD",
        },
        {
            "pair_id": "tune_pair", "image_a": "img_c1", "image_b": "img_c2", "weight": 0.5,
            "role": "TUNE", "identity_reference": 1, "score": None, "proposal": None,
            "error_target": None, "target_status": "PENDING_NATIVE_SCORE_AND_TUNE_THRESHOLD",
        },
    ]
    assert set(plan["images"]) == {"img_a", "img_b", "img_c1", "img_c2"}
    image = plan["images"]["img_a"]
    raw_path = image_root / image["source_path"]
    assert image["source_image_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert plan["images"]["img_a"]["source_image_sha256"] == plan["images"]["img_b"]["source_image_sha256"]
    assert image["metadata_eligible"] is True
    assert image["mask_text"] == "native mask a"
    assert image["mask_sha256"] == hashlib.sha256(b"native mask a").hexdigest()


@pytest.mark.parametrize(("change", "message"), [
    (lambda value: value["group_roles"].update({"rg_missing": "FIT"}), "unknown groups"),
    (lambda value: value["group_roles"].clear(), "explicitly assigned group roles"),
    (lambda value: value["group_roles"].update({"rg_lynx_a": "LOCKED_TEST"}), "FIT or TUNE"),
    (lambda value: value["pairs"][0].update({"image_b": "missing_image"}), "unknown image"),
    (lambda value: value["pairs"][0].update({"image_b": "img_unknown"}), "unknown acquisition"),
    (lambda value: value["pairs"][0].update({"image_b": "bridge"}), "metadata-ineligible"),
    (lambda value: value["pairs"][0].update({"image_b": "img_a"}), "distinct images"),
    (lambda value: value.update({"pairs": []}), "at least one selected pair"),
    (lambda value: value.update({"input_condition": "LEGACY_ENHANCED_FULL_FRAME"}), "exactly"),
    (lambda value: value.update({"extraction_max_seconds": 0}), "positive integer"),
    (lambda value: value.update({"extraction_max_seconds": 601}), "positive integer"),
    (lambda value: value.update({"extraction_max_seconds": True}), "positive integer"),
])
def test_plan_rejects_invalid_selection_contract(tmp_path, change, message):
    config, _, _, _ = _resources(tmp_path)
    selection_path = tmp_path / "selection.json"
    selection = _selection(selection_path)
    change(selection)
    selection_path.write_text(json.dumps(selection), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        risk.prepare_risk_plan(config, selection_path)


def test_plan_rejects_reverse_duplicate_pairs_and_nonpositive_weights(tmp_path):
    config, _, _, _ = _resources(tmp_path)
    selection_path = tmp_path / "selection.json"
    _selection(selection_path, pairs=[
        {"pair_id": "first", "image_a": "img_a", "image_b": "img_b", "weight": 1},
        {"pair_id": "reverse", "image_a": "img_b", "image_b": "img_a", "weight": 1},
    ])
    with pytest.raises(ValueError, match="duplicate unordered image pair"):
        risk.prepare_risk_plan(config, selection_path)

    _selection(selection_path, roles={"rg_lynx_a": "FIT", "rg_lynx_c": "TUNE"}, pairs=[
        {"pair_id": "repeated", "image_a": "img_a", "image_b": "img_b", "weight": 1},
        {"pair_id": "repeated", "image_a": "img_c1", "image_b": "img_c2", "weight": 1},
    ])
    with pytest.raises(ValueError, match="duplicate pair_id"):
        risk.prepare_risk_plan(config, selection_path)

    for weight in (0, -1, True, float("inf"), float("nan"), "1"):
        _selection(selection_path, pairs=[{
            "pair_id": "bad_weight", "image_a": "img_a", "image_b": "img_b", "weight": weight,
        }])
        with pytest.raises(ValueError, match="positive and finite"):
            risk.prepare_risk_plan(config, selection_path)


def test_plan_requires_same_role_for_both_pair_endpoints(tmp_path):
    config, _, _, _ = _resources(tmp_path)
    selection_path = tmp_path / "selection.json"
    _selection(selection_path, roles={"rg_lynx_a": "FIT", "rg_lynx_c": "TUNE"}, pairs=[{
        "pair_id": "cross_role", "image_a": "img_a", "image_b": "img_c1", "weight": 1,
    }])

    with pytest.raises(ValueError, match="same assigned role"):
        risk.prepare_risk_plan(config, selection_path)


def test_plan_rejects_selected_byte_duplicates_across_fit_and_tune(tmp_path):
    config, image_root, _, _ = _resources(tmp_path)
    image_a = image_root / "CzechLynx/snpa/lynx_a/img_a.jpg"
    image_c1 = image_root / "CzechLynx/foe_bohemia/lynx_c/img_c1.jpg"
    image_c1.write_bytes(image_a.read_bytes())
    selection_path = tmp_path / "selection.json"
    _selection(
        selection_path,
        roles={"rg_lynx_a": "FIT", "rg_lynx_c": "TUNE"},
        pairs=[
            {"pair_id": "fit_pair", "image_a": "img_a", "image_b": "img_b", "weight": 1},
            {"pair_id": "tune_pair", "image_a": "img_c1", "image_b": "img_c2", "weight": 1},
        ],
    )

    with pytest.raises(ValueError, match="identical selected source image bytes"):
        risk.prepare_risk_plan(config, selection_path)


def test_plan_rechecks_catalog_inputs_before_return(tmp_path, monkeypatch):
    config, _, metadata, _ = _resources(tmp_path)
    selection_path = tmp_path / "selection.json"
    _selection(selection_path)
    load_context = risk._load_context

    def drift_after_catalog(*args, **kwargs):
        context = load_context(*args, **kwargs)
        metadata.write_bytes(metadata.read_bytes() + b"\n")
        return context

    monkeypatch.setattr(risk, "_load_context", drift_after_catalog)
    with pytest.raises(ValueError, match="metadata_csv"):
        risk.prepare_risk_plan(config, selection_path)


def test_catalog_rechecks_metadata_inputs_before_return(tmp_path, monkeypatch):
    config, _, _, exposure = _resources(tmp_path)
    load_context = risk._load_context

    def drift_after_catalog(*args, **kwargs):
        context = load_context(*args, **kwargs)
        exposure.write_bytes(exposure.read_bytes() + b" ")
        return context

    monkeypatch.setattr(risk, "_load_context", drift_after_catalog)
    with pytest.raises(ValueError, match="exposure"):
        risk.build_risk_catalog(config)


@pytest.mark.parametrize("operation", ["catalog", "plan"])
def test_promotion_rejects_active_inputs_inside_preserved_history(tmp_path, monkeypatch, operation):
    config, _, _, _ = _resources(tmp_path)
    selection_path = tmp_path / "selection.json"
    _selection(selection_path)
    load_context = risk._load_context
    archive = tmp_path / "repository/local_data/history/images"
    archive.mkdir(parents=True)

    def context_with_archived_image_root(*args, **kwargs):
        context = load_context(*args, **kwargs)
        context["repository_root"] = tmp_path / "repository"
        context["image_root"] = archive
        return context

    monkeypatch.setattr(risk, "_load_context", context_with_archived_image_root)
    with pytest.raises(ValueError, match="image_root.*preserved local_data/history"):
        if operation == "catalog":
            risk.build_risk_catalog(config)
        else:
            risk.prepare_risk_plan(config, selection_path)


def test_catalog_ignores_processing_cache_reference_to_preserved_history(tmp_path):
    config, _, _, _ = _resources(tmp_path)
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings["processing"] = {
        "feature_caches": str(Path(risk.__file__).resolve().parents[3] / "local_data/history/cache")
    }
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")

    catalog = risk.build_risk_catalog(config)

    assert catalog["schema_version"] == "pferi.risk_source_catalog.1"
