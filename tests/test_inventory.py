import csv
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from pferi.data.inventory import (
    _is_unknown,
    build_raw_identity_inventory,
    summarize_learning_capacity,
    summarize_supervision_capacity,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "inspect_resources.py"
SPLIT_FIELDS = (
    "split-geo_aware", "split-time_open", "split-time_closed", "split-pose",
)


def provider_row(image, identity, *, source="snpa", date="01-01-2026",
                 encounter="encounter-1", trap="trap-1", mask="raw mask text",
                 pose="source pose", coat_pattern="spotted", split_closed="train"):
    return {
        "source": source,
        "date": date,
        "encounter": encounter,
        "unique_name": identity,
        "path": f"CzechLynx/{source}/{identity}/{image}.jpg",
        "trap_id": trap,
        "mask": mask,
        "pose": pose,
        "coat_pattern": coat_pattern,
        "split-geo_aware": "train",
        "split-time_open": "UNKNOWN",
        "split-time_closed": split_closed,
        "split-pose": "test",
    }


def inventory(rows, *, available=None, development=None, legacy=None, assigned=None):
    return build_raw_identity_inventory(
        rows,
        available_image_ids=set() if available is None else available,
        development_image_ids=set() if development is None else development,
        legacy_flagged_identity_ids=set() if legacy is None else legacy,
        metadata_assigned_identity_ids=set() if assigned is None else assigned,
    )


def test_raw_inventory_preserves_row_bindings_annotations_unknowns_and_flags():
    rows = [
        provider_row("image_b", "lynx_a", split_closed="train"),
        provider_row("image_a", "lynx_a", split_closed="test"),
        provider_row(
            "image_c", "lynx_b", date="UNKNOWN", encounter="UNKNOWN",
            trap="UNKNOWN", mask="", split_closed="UNKNOWN",
        ),
    ]
    result = inventory(
        rows,
        available={"image_b", "image_a"},
        development={"image_a"},
        legacy={"lynx_a"},
        assigned={"lynx_b"},
    )

    assert result["method_version"] == "m3.raw_identity.inventory.1"
    assert [row["provider_row"] for row in result["images"]] == [2, 3, 4]
    assert [row["image_id"] for row in result["images"]] == ["image_b", "image_a", "image_c"]
    assert [row["source"] for row in result["images"]] == ["snpa"] * 3
    by_image = {row["image_id"]: row for row in result["images"]}
    assert by_image["image_a"]["individual_id"] == "lynx_a"
    assert by_image["image_a"]["split-time_closed"] == "test"
    assert by_image["image_c"]["split-time_closed"] == "UNKNOWN"
    assert "mask" not in by_image["image_a"] and "pose" not in by_image["image_a"]
    assert by_image["image_c"]["metadata_eligible"] is False
    assert set(by_image["image_c"]["eligibility_reasons"]) == {
        "file_unavailable", "missing_mask", "unknown_date", "unknown_encounter", "unknown_trap",
    }

    by_identity = {row["individual_id"]: row for row in result["identities"]}
    assert by_identity["lynx_a"]["image_ids"] == ["image_b", "image_a"]
    assert by_identity["lynx_a"]["recorded_development"] is True
    assert by_identity["lynx_a"]["legacy_history_flag"] is True
    assert by_identity["lynx_a"]["assigned_in_stopped_preparation"] is False
    assert by_identity["lynx_b"]["recorded_development"] is False
    assert by_identity["lynx_b"]["legacy_history_flag"] is False
    assert by_identity["lynx_b"]["assigned_in_stopped_preparation"] is True
    assert result["summary"]["flags"]["recorded_development_image_count"] == 1
    assert result["summary"]["provider_split_counts"]["split-time_closed"] == {
        "UNKNOWN": 1, "test": 1, "train": 1,
    }
    assert not any("partition" in key for key in result)


def test_unknown_and_duplicate_source_data_fail_explicitly():
    row = provider_row("image", "known_id")
    inputs = {
        "available_image_ids": {"image"},
        "development_image_ids": set(),
        "legacy_flagged_identity_ids": set(),
        "metadata_assigned_identity_ids": set(),
    }
    with pytest.raises(ValueError, match="unknown identity"):
        build_raw_identity_inventory([{**row, "unique_name": "UNKNOWN"}], **inputs)
    with pytest.raises(ValueError, match="unknown source"):
        build_raw_identity_inventory([{**row, "source": "other"}], **inputs)
    with pytest.raises(ValueError, match="unsafe source image path"):
        build_raw_identity_inventory([{**row, "path": "../outside/image.jpg"}], **inputs)
    with pytest.raises(ValueError, match="duplicate source paths or ambiguous image IDs"):
        build_raw_identity_inventory([row, row], **{**inputs, "available_image_ids": {"image"}})
    duplicate_id = {**row, "path": "CzechLynx/foe_bohemia/other/image.jpg"}
    with pytest.raises(ValueError, match="duplicate source paths or ambiguous image IDs"):
        build_raw_identity_inventory([row, duplicate_id], **inputs)
    with pytest.raises(ValueError, match="absent from the provider rows"):
        build_raw_identity_inventory(
            [row], **{**inputs, "legacy_flagged_identity_ids": {"missing_id"}}
        )
    with pytest.raises(ValueError, match="absent from the provider rows"):
        build_raw_identity_inventory(
            [row], **{**inputs, "development_image_ids": {"missing_image"}}
        )


def test_unknown_helper_retains_missing_value_semantics():
    assert _is_unknown(None)
    assert _is_unknown(pd.NA)
    assert _is_unknown(float("nan"))
    assert _is_unknown(" unknown ")
    assert not _is_unknown("lynx_17")


def test_learning_capacity_groups_source_encounters_and_global_identities():
    rows = [
        provider_row("a_snpa", "lynx_a", source="snpa", encounter="shared"),
        provider_row("b_snpa", "lynx_b", source="snpa", encounter="shared"),
        provider_row("a_foe", "lynx_a", source="foe_bohemia", encounter="shared"),
        provider_row("a_unknown", "lynx_a", source="snpa", encounter=pd.NA),
    ]
    result = inventory(rows, development={"a_snpa"})
    before = json.dumps(result, default=str)

    capacity = summarize_learning_capacity(result)

    assert capacity == {
        "known_source_encounter_group_count": 2,
        "multi_image_encounter_group_count": 1,
        "multi_identity_encounter_group_count": 1,
        "unknown_encounter_image_count": 1,
        "identity_encounter_capacity_by_exposure": {
            "recorded_exposure": {
                "identity_count": 1,
                "with_at_least_2_known_encounters": 1,
            },
            "no_recorded_exposure": {
                "identity_count": 1,
                "with_at_least_2_known_encounters": 0,
            },
        },
    }
    assert json.dumps(result, default=str) == before


def test_supervision_capacity_distinguishes_pose_states_and_preserves_rows():
    canvas = json.dumps({"size": [5, 6], "counts": "not decoded"})
    rows = [
        provider_row("missing", "lynx_missing", pose="", mask=canvas, coat_pattern=""),
        provider_row("empty", "lynx_empty", pose="{}", mask=canvas),
        provider_row("malformed", "lynx_malformed", pose="{", mask=canvas),
        provider_row("invalid", "lynx_invalid", pose='{"one": [1]}', mask=canvas),
        provider_row(
            "valid", "lynx_valid", pose='{"left": [1, 2], "right": [3.0, 4.0]}',
            mask=canvas, source="foe_bohemia", coat_pattern="marbled",
        ),
    ]
    before = [row.copy() for row in rows]

    result = summarize_supervision_capacity(rows, recorded_identity_ids=set())

    assert result["raw_image_count"] == 5
    assert result["raw_identity_count"] == 5
    assert result["mask"] == {
        "nonblank_image_count": 5,
        "declared_canvas_image_count": 5,
        "nonblank_without_declared_canvas_image_count": 0,
        "canvas_unavailable_image_count": 0,
    }
    assert result["pose"]["image_count_by_state"] == {
        "missing": 1,
        "empty_object": 1,
        "malformed_json": 1,
        "invalid_coordinate_structure": 1,
        "nonempty_well_formed": 1,
    }
    assert result["pose"]["raw_key_name_count"] == 3
    assert result["pose"]["raw_key_frequency_by_name"] == {
        "left": 1, "one": 1, "right": 1,
    }
    assert result["pose"]["dictionary_key_count_image_counts"] == {"0": 1, "1": 1, "2": 1}
    assert result["pose"]["finite_2d_numeric_point_count"] == 2
    assert result["coat_pattern"] == {
        "raw_category_image_counts": {"marbled": 1, "spotted": 3},
        "missing_image_count": 1,
    }
    assert rows == before


def test_supervision_capacity_counts_only_finite_non_boolean_points_and_declared_canvas():
    canvas = json.dumps({"size": [5, 5], "counts": "not decoded"})
    rows = [
        provider_row("inside", "lynx_inside", pose='{"a": [0, 0], "b": [4, 4]}', mask=canvas),
        provider_row("outside", "lynx_outside", pose='{"a": [5, 4], "b": [-1, 0]}', mask=canvas),
        provider_row("unknown_canvas", "lynx_unknown", pose='{"a": [10, 10]}', mask="not RLE JSON"),
        provider_row(
            "invalid", "lynx_invalid",
            pose='{"good": [1, 2], "bool": [true, 2], "nan": [NaN, 1], '
                 '"short": [2], "string": ["1", 1]}',
            mask=canvas,
        ),
    ]

    result = summarize_supervision_capacity(rows, recorded_identity_ids=set())

    assert result["mask"]["nonblank_image_count"] == 4
    assert result["mask"]["declared_canvas_image_count"] == 3
    assert result["mask"]["nonblank_without_declared_canvas_image_count"] == 1
    assert result["pose"]["image_count_by_state"]["invalid_coordinate_structure"] == 1
    assert result["pose"]["finite_2d_numeric_point_count"] == 6
    assert result["pose"]["image_count_with_finite_points"] == 4
    assert result["pose"]["outside_declared_canvas_point_count"] == 2
    assert result["pose"]["outside_declared_canvas_image_count"] == 1
    assert result["pose"]["unknown_canvas_point_count"] == 1
    assert result["pose"]["unknown_canvas_image_count"] == 1


def test_supervision_capacity_groups_raw_counts_by_recorded_identity():
    rows = [
        provider_row("exposed_a", "lynx_exposed_a", pose='{"nose": [1, 2]}'),
        provider_row("exposed_b", "lynx_exposed_a", pose=""),
        provider_row("exposed_c", "lynx_exposed_b", pose="{}"),
        provider_row("other_a", "lynx_other_a", pose=""),
        provider_row("other_b", "lynx_other_b", pose="{}"),
    ]

    result = summarize_supervision_capacity(
        rows, recorded_identity_ids={"lynx_exposed_a", "lynx_exposed_b"}
    )

    assert result["by_recorded_exposure"] == {
        "recorded_exposure": {
            "raw_image_count": 3,
            "raw_identity_count": 2,
            "nonblank_pose_image_count": 2,
            "nonblank_pose_identity_count": 2,
        },
        "other_raw": {
            "raw_image_count": 2,
            "raw_identity_count": 2,
            "nonblank_pose_image_count": 1,
            "nonblank_pose_identity_count": 1,
        },
    }
    assert result["by_source"]["snpa"] == {
        "raw_image_count": 5,
        "raw_identity_count": 4,
        "nonblank_pose_image_count": 3,
        "nonblank_pose_identity_count": 3,
    }


def _write_cli_fixture(tmp_path, *, exposure_individual_ids=None):
    image_root = tmp_path / "local_data" / "czechlynx"
    image_root.mkdir(parents=True)
    rows = [provider_row("cli_b", "lynx_b"), provider_row("cli_a", "lynx_a")]
    for row in rows:
        target = image_root / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"not decoded by the inspector")

    metadata = image_root / "czechlynx_real.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": ["cli_a"],
        "individual_ids": exposure_individual_ids or ["lynx_a"],
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    config = tmp_path / "resources.yaml"
    config.write_text(yaml.safe_dump({
        "paths": {
            "metadata_csv": str(metadata),
            "image_root": str(image_root),
            "exposure": str(exposure),
        },
        "reference_basis": "PROVIDER_EXPERT_CURATED",
        "independent_field_validation": "NOT_ESTABLISHED",
    }), encoding="utf-8")
    return config, exposure


def _snapshot_tree(root):
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _write_learning_fixture(tmp_path):
    path = tmp_path / "learning.json"
    path.write_text(json.dumps({
        "schema_version": "pferi.learning.1",
        "rubric_version": "pferi.lateral_coat.1",
        "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
        "roles": [
            {"individual_id": "lynx_a", "role": "DEVELOPMENT"},
            {"individual_id": "lynx_b", "role": "DEVELOPMENT"},
        ],
        "cases": [{
            "case_id": "review_case", "purpose": "QUALIFICATION",
            "images": {
                role: {"image_id": f"cli_{role}", "source_path": provider_row(
                    f"cli_{role}", f"lynx_{role}",
                )["path"]}
                for role in ("a", "b")
            },
            "identity_reference": {
                "status": "PROVIDER_LABEL", "label": "DIFFERENT",
                "reason": "provider reference, independent of missing evidence",
            },
            "judgments": [], "resolution": None, "technical_failure": None,
        }],
    }), encoding="utf-8")
    return path


def test_supplied_learning_bundle_cli_is_read_only_on_success_and_binding_error(tmp_path):
    config, _ = _write_cli_fixture(tmp_path)
    learning = _write_learning_fixture(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [
        sys.executable, str(SCRIPT), "--config", str(config),
        "--learning-bundle", str(learning),
    ]
    before = _snapshot_tree(tmp_path)
    completed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "structural checks only; references unqualified" in completed.stdout
    assert '"MISSING": 1' in completed.stdout
    assert "Evidence annotations: NOT_READY" in completed.stdout
    assert _snapshot_tree(tmp_path) == before

    record = json.loads(learning.read_text())
    record["cases"][0]["images"]["a"]["source_path"] = "wrong/image.jpg"
    learning.write_text(json.dumps(record), encoding="utf-8")
    before_failure = _snapshot_tree(tmp_path)
    failed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert failed.returncode != 0
    assert "source" in failed.stderr
    assert _snapshot_tree(tmp_path) == before_failure


def test_readonly_cli_reports_capacity_and_rejects_exposure_binding_mismatch(tmp_path):
    config, exposure = _write_cli_fixture(tmp_path)
    before = _snapshot_tree(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(SCRIPT), "--config", str(config)]

    completed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert "Raw: images=2, identities=2, available_files=2" in completed.stdout
    assert "Outside recorded exposure: image_ids=1, identity_ids=1" in completed.stdout
    assert "Metadata eligible: images=2, identities=2" in completed.stdout
    assert "Metadata eligible outside recorded exposure: images=1, identities=1" in completed.stdout
    assert "NO_PARTITION_SELECTED" in completed.stdout
    assert "Identity reference: PROVIDER_EXPERT_CURATED; independent field validation: NOT_ESTABLISHED" in completed.stdout
    assert "Evidence annotations: NOT_READY" in completed.stdout
    assert "archived history remains at local_data/history/source" in completed.stdout
    assert "Learning capacity (raw metadata only; future roles unassigned)" in completed.stdout
    assert "Known (source, encounter) groups: 1; multi-image: 1; spanning multiple official identities: 1" in completed.stdout
    assert "Images with unknown encounters: 0" in completed.stdout
    assert "Identities with >=2 distinct known encounters: recorded_exposure=0/1; no_recorded_exposure=0/1" in completed.stdout
    assert completed.stdout.index("Current inventory flags:") < completed.stdout.index(
        "Learning capacity (raw metadata only; future roles unassigned)"
    )
    assert _snapshot_tree(tmp_path) == before

    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": ["cli_a"],
        "individual_ids": ["lynx_b"],
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    before_failure = _snapshot_tree(tmp_path)
    mismatched = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False
    )
    assert mismatched.returncode != 0
    assert "exposure individual_ids do not agree" in mismatched.stderr
    assert _snapshot_tree(tmp_path) == before_failure


def test_supervision_cli_prints_a_readonly_json_audit_and_rejects_learning_bundle(tmp_path):
    config, _ = _write_cli_fixture(tmp_path)
    learning = _write_learning_fixture(tmp_path)
    before = _snapshot_tree(tmp_path)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(SCRIPT), "--config", str(config), "--supervision"]

    completed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )

    assert completed.returncode == 0, completed.stderr
    audit = json.loads(completed.stdout)
    assert audit["schema_version"] == "pferi.supervision_capacity.1"
    assert audit["method_version"] == "pferi.raw_annotation_capacity.1"
    assert audit["status"] == "METADATA_ONLY_NOT_QUALIFIED"
    assert audit["git_commit"]
    from pferi.data.core import sha256_file

    assert audit["implementation_sha256"] == {
        relative: sha256_file(ROOT / relative)
        for relative in (
            "scripts/inspect_resources.py", "src/pferi/data/inventory.py",
            "src/pferi/data/core.py",
        )
    }
    assert audit["generated_at_utc"].endswith("Z")
    assert set(audit["inputs"]) == {"resources_config", "metadata_csv", "recorded_exposure"}
    assert all(len(item["sha256"]) == 64 for item in audit["inputs"].values())
    assert audit["capacity"]["raw_image_count"] == 2
    assert audit["capacity"]["raw_identity_count"] == 2
    assert audit["capacity"]["by_recorded_exposure"]["recorded_exposure"] == {
        "raw_image_count": 1,
        "raw_identity_count": 1,
        "nonblank_pose_image_count": 1,
        "nonblank_pose_identity_count": 1,
    }
    assert "CzechLynx raw identity inventory" not in completed.stdout
    assert "individual_id" not in completed.stdout
    assert _snapshot_tree(tmp_path) == before

    ambiguous = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--config", str(config),
            "--learning-bundle", str(learning), "--supervision",
        ],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert ambiguous.returncode == 2
    assert "not allowed with argument" in ambiguous.stderr
    assert _snapshot_tree(tmp_path) == before


def test_resource_inspection_does_not_run_models_or_persist_outputs(tmp_path, monkeypatch):
    from pferi import io, matcher
    from pferi.data import core

    config, exposure = _write_cli_fixture(tmp_path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("resource inspection invoked execution or persistence")

    for module, name in (
        (matcher, "load_miewid_model"),
        (matcher, "extract_miewid_features"),
        (matcher, "run_common_matcher_pair"),
        (io, "_atomic_write_json"),
        (core, "write_csv"),
    ):
        monkeypatch.setattr(module, name, forbidden)

    inspector = runpy.run_path(str(SCRIPT), run_name="inspect_resources")
    inspector["inspect_resources"](config)
    inspector["inspect_resources"](config, supervision=True)
    learning = _write_learning_fixture(tmp_path)
    before = _snapshot_tree(tmp_path)
    inspector["inspect_resources"](config, learning_bundle=learning)
    assert _snapshot_tree(tmp_path) == before
    record = json.loads(learning.read_text())
    record["cases"][0]["images"]["a"]["source_path"] = "wrong/image.jpg"
    learning.write_text(json.dumps(record), encoding="utf-8")
    before_failure = _snapshot_tree(tmp_path)
    with pytest.raises(ValueError, match="source"):
        inspector["inspect_resources"](config, learning_bundle=learning)
    assert _snapshot_tree(tmp_path) == before_failure

    exposure.write_text(json.dumps({
        "schema_version": "pferi.recorded_exposure.1",
        "image_ids": ["cli_a"],
        "individual_ids": ["lynx_b"],
        "historical_access": "UNKNOWN",
        "checkpoint_overlap": "UNKNOWN",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="exposure individual_ids do not agree"):
        inspector["inspect_resources"](config)
