from __future__ import annotations

import json

import numpy as np
import pytest

from pferi import q2_gate
from pferi import q7_local as q7


def _table(categories, scores):
    count = len(scores)
    return q2_gate.PairTable(
        pair_id=np.asarray([f"p{i}" for i in range(count)]),
        same=np.asarray([True, False] * (count // 2) + ([True] if count % 2 else [])),
        score=np.asarray(scores, dtype=float),
        stratum=np.repeat("synthetic", count),
        identity_a=np.asarray([f"a{i}" for i in range(count)]),
        identity_b=np.asarray([f"b{i}" for i in range(count)]),
        category=np.asarray(categories, dtype=int),
        weaker_flank=np.ones(count),
        weaker_sharpness=np.full(count, np.nan),
    )


def test_fit_map_balances_identity_classes_and_clips_pchip_tails():
    values = np.arange(6, dtype=float)
    labels = np.asarray([False, True, False, False, False, False])

    calibrated = q7.fit_map(values, labels)(np.asarray([-10.0, 1.0, 10.0]))

    # Equal class weight gives the pooled upper block probability 5/9, rather than 1/5.
    np.testing.assert_allclose(calibrated, [0.0, 5 / 9, 5 / 9])


def test_fit_map_requires_both_identity_classes():
    with pytest.raises(ValueError, match="both identity classes"):
        q7.fit_map(np.asarray([0.1, 0.2]), np.asarray([True, True]))


def test_fit_map_constant_channel_returns_one_half_across_the_range():
    calibrated = q7.fit_map(np.full(4, 7.0), np.asarray([True, False, False, False]))

    np.testing.assert_allclose(calibrated(np.asarray([-100.0, 7.0, 100.0])), 0.5)


def test_routed_scores_fuse_only_same_flank_and_use_global_on_local_failure():
    same_flank = q2_gate.CATEGORIES.index(q2_gate.SAME_FLANK)
    table = _table([same_flank, 1, same_flank, same_flank], [0.1, 0.9, 0.8, 0.1])
    global_values = np.asarray([0.2, 0.3, 0.4, 0.5])
    calibrated_locals = [np.asarray([0.8, 0.99, 0.2, 0.0]),
                         np.asarray([0.6, 0.99, np.nan, 0.0])]

    scores = q7.routed_scores(table, global_values, calibrated_locals)

    np.testing.assert_allclose(scores, [0.8 / 1.5, 0.9, 0.4, 1 / 6])


def test_match_features_keeps_empty_matches_valid_and_excludes_confidence_equal_to_cutoff():
    torch = pytest.importorskip("torch")

    class Matcher:
        calls = 0

        def __call__(self, _data):
            self.calls += 1
            return {"matches": [torch.tensor([[0, 0], [1, 1]])],
                    "scores": [torch.tensor([0.5, 0.5001])]}

    matcher = Matcher()
    models = {"aliked": {"matcher": matcher}}
    feature = {"aliked_status": "OK", "aliked_error": "",
               "aliked_keypoints": np.asarray([[10, 20], [30, 40]], dtype=np.float32),
               "aliked_descriptors": np.asarray([[1, 0], [0, 1]], dtype=np.float32)}
    empty = {**feature, "aliked_keypoints": np.empty((0, 2), dtype=np.float32),
             "aliked_descriptors": np.empty((0, 2), dtype=np.float32)}

    boundary = q7.match_features(models, "aliked", feature, feature)
    empty_result = q7.match_features(models, "aliked", empty, feature)

    assert boundary["count"] == 1
    assert boundary["status"] == "OK"
    assert empty_result["count"] == 0
    assert empty_result["status"] == "OK"
    assert matcher.calls == 1


def _decision_inputs(raw_fmr=(-0.12, -0.01), raw_auc=(0.02, 0.1),
                     residual_fmr=(-0.05, -0.001), residual_auc=(0.001, 0.04)):
    intervals = {
        "raw": {"equal_recall_fmr": raw_fmr, "auc": raw_auc},
        "residual": {"equal_recall_fmr": residual_fmr, "auc": residual_auc},
    }
    operating = {
        "fusion": {"operating_recall": 0.75, "operating_fmr": 0.03},
        "raw": {"operating_recall": 0.75, "operating_fmr": 0.05},
        "residual": {"operating_recall": 0.70, "operating_fmr": 0.04},
    }
    return intervals, operating


def test_decision_requires_both_strict_paired_intervals_and_operating_gain():
    intervals, operating = _decision_inputs()

    result = q7.decision(intervals, operating)

    assert result == {"ranking": "RANKING_IMPROVEMENT", "decision": "OPERATING_IMPROVEMENT"}


@pytest.mark.parametrize(
    ("field", "value"),
    [("raw_fmr", ( -0.12, 0.0)), ("residual_auc", (0.0, 0.04)), ("raw_auc", None)],
)
def test_decision_rejects_zero_touching_or_undefined_ranking_intervals(field, value):
    kwargs = {field: value}
    intervals, operating = _decision_inputs(**kwargs)

    result = q7.decision(intervals, operating)

    assert result == {"ranking": "INCONCLUSIVE", "decision": "INCONCLUSIVE"}


def test_decision_reports_ranking_only_when_operating_conditions_fail():
    intervals, operating = _decision_inputs()
    operating["fusion"]["operating_fmr"] = operating["residual"]["operating_fmr"]

    result = q7.decision(intervals, operating)

    assert result == {"ranking": "RANKING_IMPROVEMENT", "decision": "RANKING_ONLY"}


def _synthetic_development(identity_count=50):
    images, records, pairs, same, scores, identities_a, identities_b = {}, {}, [], [], [], [], []
    for index in range(identity_count):
        identity = f"id{index:03d}"
        for view in ("a", "b"):
            image = f"{identity}-{view}"
            images[image] = {"identity": identity, "role": "FIT", "representative": True,
                             "trap_id": f"trap{index % 2}"}
            records[image] = {}
        pairs.append({"pair_id": f"p{len(pairs)}", "role": "FIT", "identity_a": identity,
                      "identity_b": identity, "image_a": f"{identity}-a", "image_b": f"{identity}-b",
                      "score": 0.95})
        same.append(True)
        scores.append(0.95)
        identities_a.append(identity)
        identities_b.append(identity)
    for first in range(identity_count):
        for second in range(first + 1, identity_count):
            identity_a, identity_b = f"id{first:03d}", f"id{second:03d}"
            pairs.append({"pair_id": f"p{len(pairs)}", "role": "FIT", "identity_a": identity_a,
                          "identity_b": identity_b, "image_a": f"{identity_a}-a", "image_b": f"{identity_b}-a",
                          "score": 0.05})
            same.append(False)
            scores.append(0.05)
            identities_a.append(identity_a)
            identities_b.append(identity_b)
    table = q2_gate.PairTable(
        pair_id=np.asarray([pair["pair_id"] for pair in pairs]),
        same=np.asarray(same),
        score=np.asarray(scores),
        stratum=np.repeat("synthetic", len(pairs)),
        identity_a=np.asarray(identities_a),
        identity_b=np.asarray(identities_b),
        category=np.zeros(len(pairs), dtype=int),
        weaker_flank=np.ones(len(pairs)),
        weaker_sharpness=np.full(len(pairs), np.nan),
    )
    counts = {pair["pair_id"]: {"aliked": 8.0 if table.same[index] else 1.0,
                                "disk": 6.0 if table.same[index] else 0.0}
              for index, pair in enumerate(pairs)}
    return (({"images": images}, {}, records, pairs, table), [(f"id{i:03d}",) for i in range(identity_count)],
            counts, ("aliked", "disk"))


def test_synthetic_evaluation_runs_bootstrap_rotations_and_gate_reviews(monkeypatch):
    from scripts import q5_development as q5_cli

    data, groups, counts, channels = _synthetic_development()
    monkeypatch.setattr(q7.flank_shortcut, "most_probable_categories",
                        lambda pairs, records: np.repeat(q2_gate.SAME_FLANK, len(pairs)))
    monkeypatch.setattr(q7, "_baselines", lambda data, fit_ids, pairs, raw, seed:
                        (np.asarray(raw, dtype=float).copy(), np.asarray(raw, dtype=float).copy()))
    monkeypatch.setattr(q7.q6, "REPLICATES", 16)

    evaluated = q7.evaluate(data, groups, counts, channels)

    assert evaluated["population"] == "FIT and TUNE"
    assert evaluated["replicates"] == 16
    assert len(evaluated["rotations"]) == 5
    assert all(row["ridge_status"] == "FITTED" for row in evaluated["rotations"])
    assert all("fusion" in row["metrics"] for row in evaluated["rotations"])

    monkeypatch.setattr(q5_cli, "FORMAL_PARTITIONS", 1)
    monkeypatch.setattr(q7.q5, "SELECTION_REPLICATES", 5)
    _, _, evaluation_ids = next(q5_cli.partitions(groups, 1))
    review_pair = next(pair for pair in data[3] if pair["identity_a"] != pair["identity_b"]
                       and pair["identity_a"] in evaluation_ids and pair["identity_b"] in evaluation_ids)
    failed_counts = {pair_id: row.copy() for pair_id, row in counts.items()}
    failed_counts[review_pair["pair_id"]]["disk"] = np.nan

    ordinary_gate = q7.gate(data, groups, counts, channels)["partitions"][0]["evaluation"]
    failed_gate = q7.gate(data, groups, failed_counts, channels)["partitions"][0]["evaluation"]

    assert ordinary_gate["coverage"] == 1.0
    assert failed_gate["technical_reviews"] == 1
    assert failed_gate["coverage"] == pytest.approx(ordinary_gate["coverage"] - 1 / 120)


def _mask_text(mask):
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    changes = np.flatnonzero(np.diff(flat)) + 1
    runs = np.diff(np.r_[0, changes, flat.size]).tolist()
    if flat[0]:
        runs.insert(0, 0)
    return json.dumps({"size": list(mask.shape), "counts": runs})


def test_feature_and_match_caches_keep_masked_scores_bbox_and_single_match(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image

    image_root = tmp_path / "images"
    image_root.mkdir()
    image_paths = {}
    for image_id, color in (("i1", (20, 40, 60)), ("i2", (80, 100, 120)), ("i3", (140, 160, 180))):
        image_paths[image_id] = image_root / f"{image_id}.png"
        Image.new("RGB", (16, 16), color).save(image_paths[image_id])
    mask = np.zeros((16, 16), dtype=bool)
    mask[3:13, 2:7] = True
    mask[3:13, 10:15] = True
    mask_text = _mask_text(mask)
    text_hash = q7.pair_scoring._sha256_text
    image_hash = q7.pair_scoring.sha256_file
    mask_texts = {image_id: mask_text for image_id in image_paths}
    plan = {
        "inputs": {"image_root": str(image_root)},
        "extraction_order": ["i1", "i2", "i3"],
        "images": {
            image_id: {"path": path.name,
                       "source_image_sha256": image_hash(path) if image_id != "i3" else "0" * 64,
                       "mask_sha256": text_hash(mask_text)}
            for image_id, path in image_paths.items()
        },
        "pairs": [
            {"pair_id": "p-good", "image_a": "i1", "image_b": "i2"},
            {"pair_id": "p-failed", "image_a": "i1", "image_b": "i3"},
        ],
    }

    class Extractor:
        calls = 0

        def __call__(self, batch):
            self.calls += 1
            assert tuple(batch.shape) == (1, 3, 512, 512)
            return [{
                "keypoints": torch.tensor([[80, 200], [256, 200], [420, 200]], dtype=torch.float32),
                "descriptors": torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.float32),
                "keypoint_scores": torch.tensor([0.91, 0.95, 0.71], dtype=torch.float32),
            }]

    class Matcher:
        calls = 0

        def __call__(self, data):
            self.calls += 1
            assert tuple(data["image0"]["keypoints"].shape) == (1, 2, 2)
            return {"matches": [torch.tensor([[0, 1]])], "scores": [torch.tensor([0.92])]}

    extractor, matcher = Extractor(), Matcher()
    models = {"aliked": {"extractor": extractor, "matcher": matcher,
                         "config": {"synthetic_model": "one-match"}}}
    feature_folder, pair_folder = tmp_path / "features", tmp_path / "pair-counts"

    q7.extract_features(plan, feature_folder, models=models, channels=("aliked",), mask_texts=mask_texts)
    cached = q7.load_features(plan, feature_folder, channels=("aliked",))

    assert extractor.calls == 2
    assert cached["i1"]["image_status"] == "OK"
    assert cached["i2"]["aliked_status"] == "OK"
    assert cached["i3"]["image_status"] != "OK"
    assert cached["i1"]["aliked_points_before"] == 3
    assert cached["i1"]["aliked_points_after"] == 2
    np.testing.assert_allclose(cached["i1"]["aliked_scores"], [0.91, 0.71])
    assert cached["i1"]["binding"]["bbox_xyxy_exclusive"] == [2, 3, 15, 13]

    q7.extract_features(plan, feature_folder, models=models, channels=("aliked",), mask_texts=mask_texts)
    assert extractor.calls == 2
    q7.match_pair_counts(plan, feature_folder, pair_folder, models=models, channels=("aliked",), shard_size=1)
    counts = q7.load_pair_counts(plan, feature_folder, pair_folder, channels=("aliked",), pair_shard_size=1)
    assert counts["p-good"]["aliked_count"] == 1
    assert counts["p-good"]["aliked_status"] == "OK"
    assert counts["p-failed"]["aliked_count"] == -1
    assert counts["p-failed"]["aliked_status"] == "FEATURE_FAILURE"
    assert matcher.calls == 1

    q7.match_pair_counts(plan, feature_folder, pair_folder, models=models, channels=("aliked",), shard_size=1)
    assert matcher.calls == 1
    mask_texts["i1"] = mask_text.replace('"size"', '  "size"')
    plan["images"]["i1"]["mask_sha256"] = text_hash(mask_texts["i1"])
    q7.extract_features(plan, feature_folder, models=models, channels=("aliked",), mask_texts=mask_texts)
    assert extractor.calls == 4
    q7.match_pair_counts(plan, feature_folder, pair_folder, models=models, channels=("aliked",), shard_size=1)
    assert matcher.calls == 2
    models["aliked"]["config"]["synthetic_model"] = "updated-settings"
    q7.extract_features(plan, feature_folder, models=models, channels=("aliked",), mask_texts=mask_texts)
    assert extractor.calls == 6
    q7.match_pair_counts(plan, feature_folder, pair_folder, models=models, channels=("aliked",), shard_size=1)
    assert matcher.calls == 3
    shard = feature_folder / "features_0.json"
    meta = json.loads(shard.read_text())
    meta["implementation_sha256"]["src/pferi/q7_local.py"] = "different-implementation"
    shard.write_text(json.dumps(meta))
    q7.extract_features(plan, feature_folder, models=models, channels=("aliked",), mask_texts=mask_texts)
    assert extractor.calls == 8


def test_holdout_cli_requires_one_time_confirmation_before_loading(monkeypatch, capsys):
    from scripts import q7_local as cli

    def plan_read_must_not_start(*args, **kwargs):
        pytest.fail("Q7 read HOLDOUT inputs before requiring one-time confirmation")

    monkeypatch.setattr(cli, "_read_plan", plan_read_must_not_start)
    with pytest.raises(SystemExit) as error:
        cli.main(["holdout"])

    assert error.value.code == 2
    assert "--confirm-one-time-holdout" in capsys.readouterr().err


def test_holdout_cli_rejects_missing_frozen_report_before_plan_or_model_read(monkeypatch, capsys, tmp_path):
    from scripts import q7_local as cli

    def input_read_must_not_start(*args, **kwargs):
        pytest.fail("Q7 read inputs or loaded a model before checking frozen reports")

    monkeypatch.setattr(cli, "DEFAULT_OUTPUT_DIR", tmp_path / "q7-output")
    monkeypatch.setattr(cli, "DEFAULT_REPORT", tmp_path / "missing-evaluation.json")
    monkeypatch.setattr(cli, "DEFAULT_HOLDOUT", tmp_path / "holdout.json")
    monkeypatch.setattr(cli, "_read_plan", input_read_must_not_start)
    monkeypatch.setattr(cli.q7, "load_models", input_read_must_not_start)
    with pytest.raises(SystemExit) as error:
        cli.main(["holdout", "--confirm-one-time-holdout", "--plan", str(tmp_path / "missing-plan.json")])

    assert error.value.code == 2
    assert "evaluation" in capsys.readouterr().err.lower()


def _cli_plan(images, pairs):
    from scripts import q7_local as cli

    return {"schema_version": cli.pair_scoring.PLAN_SCHEMA, "inputs": {},
            "identity_roles": {image["identity"]: image["role"] for image in images.values()},
            "images": images, "pairs": pairs, "extraction_order": sorted(images)}


def test_development_extract_rejects_holdout_endpoint_before_model_loading(monkeypatch, tmp_path):
    from scripts import q7_local as cli

    images = {
        "fit-image": {"identity": "fit-id", "role": "FIT"},
        "holdout-image": {"identity": "holdout-id", "role": "HOLDOUT"},
    }
    pair = {"pair_id": "mixed-role", "role": "FIT", "identity_a": "fit-id",
            "identity_b": "holdout-id", "pair_class": "DIFFERENT_IDENTITY", "score": 0.1,
            "image_a": "fit-image", "image_b": "holdout-image"}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_cli_plan(images, [pair])), encoding="utf-8")
    monkeypatch.setattr(cli, "_channels_from_timing", lambda *_: ({}, b"timing", ("aliked",)))
    table = q2_gate.PairTable(
        pair_id=np.asarray([pair["pair_id"]]), same=np.asarray([False]), score=np.asarray([0.1]),
        stratum=np.asarray(["synthetic"]), identity_a=np.asarray(["fit-id"]),
        identity_b=np.asarray(["holdout-id"]), category=np.asarray([q2_gate.CATEGORIES.index(q2_gate.SAME_FLANK)]),
        weaker_flank=np.ones(1), weaker_sharpness=np.full(1, np.nan),
    )
    pair_data = (None, None, None, [pair], table)
    plan_hash = cli.q3_cli._sha256_bytes(plan_path.read_bytes())
    monkeypatch.setattr(cli.q5_cli, "load_inputs",
                        lambda _args: (pair_data, [], {"plan": {"sha256": plan_hash}}))
    monkeypatch.setattr(cli, "_load_local_rows",
                        lambda *args, **kwargs: pytest.fail("loaded local counts for an invalid development pair"))
    monkeypatch.setattr(cli.q7, "load_models",
                        lambda *args, **kwargs: pytest.fail("loaded local models for an invalid development pair"))

    with pytest.raises((SystemExit, ValueError), match="HOLDOUT|role"):
        cli.main(["extract", "--plan", str(plan_path), "--timing-report", str(tmp_path / "timing.json"),
                  "--feature-dir", str(tmp_path / "features")])


def test_timing_sample_is_seeded_and_uses_development_pairs_only():
    from itertools import combinations
    from scripts import q7_local as cli

    images, pairs = {}, []
    for role, prefix in (("FIT", "f"), ("TUNE", "t"), ("HOLDOUT", "h")):
        ids = [f"{prefix}{index}" for index in range(4)]
        for image in ids:
            images[image] = {"identity": image, "role": role}
        for first, second in combinations(ids, 2):
            pairs.append({"pair_id": f"{first}-{second}", "role": role,
                          "identity_a": first, "identity_b": second,
                          "pair_class": "DIFFERENT_IDENTITY", "score": 0.1,
                          "image_a": first, "image_b": second})
    plan = _cli_plan(images, pairs)
    eligible_pair_ids = {"f0-f1", "t0-t1"}

    image_ids, pair_ids, induced_count = cli._timing_sample(plan, eligible_pair_ids)
    repeated_images, repeated_pairs, repeated_induced = cli._timing_sample(plan, eligible_pair_ids)

    assert image_ids == repeated_images
    assert pair_ids == repeated_pairs
    assert induced_count == repeated_induced == 2
    assert set(pair_ids) == eligible_pair_ids
    assert not any(image.startswith("h") for image in image_ids)
    assert set(image_ids) == {"f0", "f1", "t0", "t1"}
