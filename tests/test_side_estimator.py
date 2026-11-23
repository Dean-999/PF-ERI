from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import test_pair_scoring as tps
from pferi import pair_scoring as ps
from pferi import side_estimator as se
from pferi.data.image_attributes import LABELS_SCHEMA
from pferi.mask_qa import decode_mask
from pferi.p1_check import TARGETS_SCHEMA, pair_category


ROOT = Path(__file__).resolve().parents[1]
CANVAS = 30
LEFT, RIGHT = "LEFT", "RIGHT"


def _label(side, role, *, visibility="MOST", flank="YES"):
    return {"side": side, "visibility": visibility, "flank": flank, "role": role,
            "label_source": "HUMAN_REFERENCE"}


def _pair(pair_id, image_a, image_b, same):
    score = 0.9 if same else 0.1
    proposal = int(score >= 0.5)
    return {"pair_id": pair_id, "image_a": image_a, "image_b": image_b, "role": "TUNE",
            "identity_reference": int(same), "proposal": proposal,
            "error_target": int(proposal != int(same)), "score": score, "weight": 1}


def _toy_world(*, flip_test_labels=False, strength=20.0, seed=0):
    """MiewID rows carry a LEFT/RIGHT signal along one fixed direction spread over all 2,152 dimensions.

    The signal is spread out because a single shifted coordinate would be swamped by the 2,152 noise
    coordinates at this sample size. Silhouettes and DINOv2 rows are pure noise. TEST labels can be flipped
    without touching any feature, so a changed test label must not change the selection.
    """
    rng = np.random.default_rng(seed)
    direction = np.random.default_rng(seed + 1).standard_normal(2152)
    direction *= strength / np.linalg.norm(direction)
    images, labels, masks, miewid, dino = {}, {}, {}, {}, {}
    for role, identities in (("FIT", [f"fit_{k}" for k in range(8)]), ("TUNE", [f"tune_{k}" for k in range(3)])):
        for position, identity in enumerate(identities):
            side = LEFT if position % 2 == 0 else RIGHT
            for copy in range(3):
                image = f"{identity}_{copy}"
                images[image] = {"role": role, "identity": identity}
                height, width = int(rng.integers(10, 20)), int(rng.integers(6, 12))
                top, left = int(rng.integers(0, CANVAS - height)), int(rng.integers(0, CANVAS - width))
                support = np.zeros((CANVAS, CANVAS), dtype=bool)
                support[top:top + height, left:left + width] = True
                masks[image] = tps._rle(support)
                signed = direction if side == LEFT else -direction
                miewid[image] = (rng.standard_normal(2152) + signed).astype(np.float32)
                dino[image] = rng.standard_normal(768).astype(np.float32)
                if role == "FIT":
                    labels[image] = _label(side, "TRAIN")
                else:
                    test_side = side
                    if flip_test_labels:
                        test_side = RIGHT if side == LEFT else LEFT
                    labels[image] = _label(test_side, "TEST")
    tune_images = sorted(image for image in images if images[image]["role"] == "TUNE")
    pairs = []
    for index, (first, second) in enumerate(
            (a, b) for a in tune_images for b in tune_images if a < b):
        same = images[first]["identity"] == images[second]["identity"]
        pairs.append(_pair(f"tune_pair_{index}", first, second, same))
    labels_doc = {"schema_version": LABELS_SCHEMA, "labels": labels, "retest_labels": {}}
    targets_doc = {"schema_version": TARGETS_SCHEMA, "threshold": 0.5, "pairs": pairs}
    return {
        "plan": {"images": images}, "labels_doc": labels_doc, "targets_doc": targets_doc,
        "feature_sets": {"miewid": miewid, "dino": dino}, "mask_texts": masks,
        "pose_texts": {image: "" for image in images},
    }


def _estimate(world, **overrides):
    arguments = {key: world[key] for key in ("plan", "feature_sets", "mask_texts", "pose_texts",
                                             "labels_doc", "targets_doc")}
    arguments.update({"replicates": 50, **overrides})
    return se.estimate_sides(**arguments)


# Multinomial logistic regression.

def test_analytic_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    features = rng.standard_normal((12, 3))
    labels = np.arange(12) % 3
    targets = np.eye(3)[labels]
    row_weight = np.linspace(0.5, 1.5, 12) / 12
    theta = rng.standard_normal(3 * 3 + 3)
    _, analytic = se._objective(theta, features, targets, row_weight, 0.3)
    step = 1e-6
    numeric = np.array([
        (se._objective(theta + step * direction, features, targets, row_weight, 0.3)[0]
         - se._objective(theta - step * direction, features, targets, row_weight, 0.3)[0]) / (2 * step)
        for direction in np.eye(theta.size)
    ])
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-7)


def test_larger_penalty_gives_smaller_weights():
    rng = np.random.default_rng(1)
    labels = np.repeat(np.arange(2), 30)
    features = rng.standard_normal((60, 5)) + labels[:, None] * 0.8
    weights = np.ones(60)
    small = se.fit_multinomial(features, labels, weights, n_classes=2, lam=1e-3)
    large = se.fit_multinomial(features, labels, weights, n_classes=2, lam=10.0)
    assert np.linalg.norm(large.weights) < np.linalg.norm(small.weights)


def test_separable_classes_are_classified_correctly():
    rng = np.random.default_rng(2)
    labels = np.repeat(np.arange(3), 20)
    centers = np.array([[4.0, 0.0], [0.0, 4.0], [-4.0, -4.0]])
    features = centers[labels] + rng.standard_normal((60, 2)) * 0.3
    fit = se.fit_multinomial(features, labels, np.ones(60), n_classes=3, lam=0.01)
    assert fit.converged
    held_out = centers[labels] + rng.standard_normal((60, 2)) * 0.3
    np.testing.assert_array_equal(np.argmax(se.predict_proba(fit, features), axis=1), labels)
    np.testing.assert_array_equal(np.argmax(se.predict_proba(fit, held_out), axis=1), labels)


def test_absent_class_gets_probability_zero_and_rows_sum_to_one():
    rng = np.random.default_rng(3)
    labels = np.array([0] * 10 + [2] * 10)
    features = rng.standard_normal((20, 4)) + labels[:, None]
    fit = se.fit_multinomial(features, labels, np.ones(20), n_classes=3, lam=0.1)
    probability = se.predict_proba(fit, features)
    assert np.all(probability[:, 1] == 0.0)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)


def test_training_weights_give_weak_rows_the_human_total():
    is_weak = np.array([False, False, False, True, True, True, True])
    weights = se.training_weights(is_weak)
    assert weights[is_weak].sum() == pytest.approx(3.0)
    assert weights[~is_weak].sum() == pytest.approx(3.0)


# Silhouette.

def test_silhouette_is_256_values_in_unit_interval_with_half_open_box():
    support = np.zeros((CANVAS, CANVAS), dtype=bool)
    support[4:13, 7:19] = True
    support[9, 3] = True
    values, bbox = se.silhouette_feature(support)
    assert values.shape == (256,) and values.dtype == np.float32
    assert values.min() >= 0.0 and values.max() <= 1.0
    assert bbox == (3, 4, 19, 13)


def test_full_and_half_plane_masks_are_exact_area_fractions():
    full = np.ones((32, 32), dtype=bool)
    values, _ = se.silhouette_feature(full)
    assert np.all(values == 1.0)
    left_half = np.zeros((32, 32), dtype=bool)
    left_half[:, :16] = True
    values, _ = se.silhouette_feature(left_half)
    # The 32 x 16 crop is centred in a 32 x 32 square at columns 8..23, i.e. output cells 4..11 are full.
    expected = np.zeros((16, 16))
    expected[:, 4:12] = 1.0
    np.testing.assert_array_equal(values.reshape(16, 16), expected)


def test_silhouette_mirrors_exactly_when_padding_difference_is_even():
    support = np.zeros((CANVAS, CANVAS), dtype=bool)
    support[4:14, 3:7] = True
    support[6:12, 2:8] = True  # height 10, width 6: padding difference 4 is even
    values, bbox = se.silhouette_feature(support)
    flipped_values, flipped_bbox = se.silhouette_feature(support[:, ::-1])
    np.testing.assert_array_equal(flipped_values.reshape(16, 16), values.reshape(16, 16)[:, ::-1])
    assert flipped_bbox == (CANVAS - bbox[2], bbox[1], CANVAS - bbox[0], bbox[3])


def test_empty_support_fails_loudly():
    with pytest.raises(ValueError, match="empty"):
        se.silhouette_feature(np.zeros((5, 5), dtype=bool))


# Pose rule and weak side labels.

BOX = (0, 0, 10, 10)


def test_weak_rule_gives_left_when_nose_is_left_of_tailbase_and_right_otherwise():
    assert se.weak_side_decision({"nose": (2.0, 5.0), "tailbase": (6.0, 5.0)}, BOX) == (LEFT, None)
    assert se.weak_side_decision({"nose": (6.0, 5.0), "tailbase": (2.0, 5.0)}, BOX) == (RIGHT, None)


def test_weak_rule_removes_non_horizontal_axes_and_coincident_points():
    assert se.weak_side_decision({"nose": (2.0, 0.5), "tailbase": (3.0, 9.0)}, BOX) == (
        None, "axis_not_horizontal")
    assert se.weak_side_decision({"nose": (4.0, 4.0), "tailbase": (4.0, 4.0)}, BOX) == (
        None, "axis_not_horizontal")
    assert se.weak_side_decision({"nose": (2.0, 5.0), "tailbase": (2.5, 9.0)}, BOX) == (
        None, "axis_not_horizontal")


def test_weak_rule_box_is_half_open_so_a_point_at_x1_is_excluded():
    assert se.weak_side_decision({"nose": (10.0, 5.0), "tailbase": (2.0, 5.0)}, BOX) == (
        None, "outside_box")
    assert se.weak_side_decision({"nose": (9.999, 5.0), "tailbase": (2.0, 5.0)}, BOX) == (RIGHT, None)
    assert se.weak_side_decision({"nose": (0.0, 5.0), "tailbase": (2.0, 5.0)}, BOX) == (LEFT, None)


def test_weak_rule_reports_missing_keypoints_and_empty_pose():
    assert se.weak_side_decision({}, BOX) == (None, "no_pose")
    assert se.weak_side_decision({"nose": (2.0, 5.0)}, BOX) == (None, "missing_point")


def test_weak_labels_exclude_human_labelled_images_and_count_every_removal():
    points = {
        "kept": {"nose": (2.0, 5.0), "tailbase": (6.0, 5.0)},
        "labelled": {"nose": (2.0, 5.0), "tailbase": (6.0, 5.0)},
        "empty": {},
        "vertical": {"nose": (2.0, 0.0), "tailbase": (2.5, 9.0)},
    }
    bboxes = {image: BOX for image in points}
    kept, stats = se.weak_side_labels(["kept", "labelled", "empty", "vertical"], ["labelled"], points, bboxes)
    assert kept == {"kept": LEFT}
    assert stats["candidates"] == 3
    assert stats["kept"] == 1
    assert stats["removed"] == {"no_pose": 1, "missing_point": 0, "outside_box": 0, "axis_not_horizontal": 1}
    assert stats["kept_by_side"] == {LEFT: 1, RIGHT: 0}


def test_parse_pose_accepts_empty_text_and_rejects_malformed_points():
    assert se.parse_pose("") == {}
    assert se.parse_pose('{"nose": [1.5, 2], "tailbase": [3, 4]}') == {
        "nose": (1.5, 2.0), "tailbase": (3.0, 4.0)}
    with pytest.raises(ValueError, match="finite"):
        se.parse_pose('{"nose": [1.0]}')


# Folds and selection.

def test_identity_folds_are_deterministic_identity_disjoint_and_balanced():
    identities = [f"id_{k}" for k in range(13)] * 3
    folds = se.identity_folds(identities, seed=7)
    assert folds == se.identity_folds(identities, seed=7)
    assert set(folds) == {f"id_{k}" for k in range(13)}
    counts = np.bincount(list(folds.values()), minlength=se.N_FOLDS)
    assert counts.sum() == 13 and counts.max() - counts.min() <= 1
    assert se.identity_folds(identities, seed=8) != folds


def test_side_selection_prefers_fewer_dimensions_on_ties_then_larger_lambda():
    entries = [
        {"feature_set": "all", "dimensions": 3176, "lambda": 1.0, "cv_lateral_correct": 10},
        {"feature_set": "dino", "dimensions": 768, "lambda": 0.1, "cv_lateral_correct": 10},
        {"feature_set": "dino", "dimensions": 768, "lambda": 10.0, "cv_lateral_correct": 10},
        {"feature_set": "miewid", "dimensions": 2152, "lambda": 100.0, "cv_lateral_correct": 9},
    ]
    chosen = se.choose_side_configuration(entries)
    assert (chosen["feature_set"], chosen["lambda"]) == ("dino", 10.0)
    more_correct = entries + [{"feature_set": "all", "dimensions": 3176, "lambda": 0.001,
                               "cv_lateral_correct": 11}]
    assert se.choose_side_configuration(more_correct)["feature_set"] == "all"


def test_lambda_choice_minimizes_log_loss_and_breaks_ties_upward():
    entries = [{"lambda": 0.1, "cv_mean_log_loss": 0.5}, {"lambda": 1.0, "cv_mean_log_loss": 0.4},
               {"lambda": 10.0, "cv_mean_log_loss": 0.4}, {"lambda": 100.0, "cv_mean_log_loss": float("inf")}]
    assert se.choose_lambda(entries)["lambda"] == 10.0


def test_selection_picks_the_informative_feature_set_on_synthetic_world():
    report, _ = _estimate(_toy_world())
    assert report["selection"]["feature_set"] == "miewid"
    assert report["cv"]["side"]
    assert all(entry["lambda"] in se.LAMBDA_GRID for entry in report["cv"]["side"])


def test_changing_test_labels_does_not_change_selected_feature_set_or_lambda():
    original, _ = _estimate(_toy_world())
    flipped, _ = _estimate(_toy_world(flip_test_labels=True))
    assert flipped["selection"] == original["selection"]
    assert flipped["cv"] == original["cv"]
    assert flipped["test"]["lateral"]["correct"] != original["test"]["lateral"]["correct"]


def test_labels_on_the_wrong_role_fail_loudly():
    world = _toy_world()
    world["labels_doc"]["labels"]["tune_0_0"]["role"] = "TRAIN"
    with pytest.raises(ValueError, match="sits on a TUNE plan image"):
        _estimate(world)


def test_missing_features_fail_loudly():
    world = _toy_world()
    del world["feature_sets"]["dino"]["fit_3_1"]
    with pytest.raises(ValueError, match="lack DINOv2 features"):
        _estimate(world)


def test_predictions_are_distributions_without_copied_labels():
    world = _toy_world()
    _, predictions = _estimate(world)
    records = predictions["predictions"]
    assert len(records) == len(world["plan"]["images"])
    for record in records:
        assert set(record) == {"image_id", "role", "side_probabilities", "visibility_probabilities",
                               "flank_yes_probability", "in_training"}
        assert sum(record["side_probabilities"].values()) == pytest.approx(1.0)
        assert sum(record["visibility_probabilities"].values()) == pytest.approx(1.0)
        assert 0.0 <= record["flank_yes_probability"] <= 1.0
    assert predictions["status"] == se.STATUS
    assert predictions["adoption_status"] in (se.ADOPTED, se.NOT_ADOPTED)


# Pair evidence.

LABEL_BY_SIDE = {side: index for index, side in enumerate(se.SIDE_CLASSES)}


@pytest.mark.parametrize("side_a", se.SIDE_CLASSES)
@pytest.mark.parametrize("side_b", se.SIDE_CLASSES)
@pytest.mark.parametrize("flank_a", ["YES", "NO"])
@pytest.mark.parametrize("flank_b", ["YES", "NO"])
def test_pair_probabilities_reproduce_pair_category_for_one_hot_inputs(side_a, side_b, flank_a, flank_b):
    def one_hot(side):
        vector = np.zeros(len(se.SIDE_CLASSES))
        vector[LABEL_BY_SIDE[side]] = 1.0
        return vector

    probability = se.pair_probabilities(one_hot(side_a), np.float64(flank_a == "YES"),
                                        one_hot(side_b), np.float64(flank_b == "YES"))
    assert probability.sum() == pytest.approx(1.0)
    predicted = se.PAIR_CATEGORIES[int(np.argmax(probability))]
    expected = pair_category(
        {"side": side_a, "flank": flank_a, "visibility": "MOST"},
        {"side": side_b, "flank": flank_b, "visibility": "MOST"},
    )
    assert predicted == expected


def test_pair_probabilities_form_a_distribution_for_soft_inputs():
    rng = np.random.default_rng(4)
    side_a = rng.dirichlet(np.ones(5), size=200)
    side_b = rng.dirichlet(np.ones(5), size=200)
    flank_a, flank_b = rng.random(200), rng.random(200)
    probability = se.pair_probabilities(side_a, flank_a, side_b, flank_b)
    assert np.all(probability >= -1e-12)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)


def test_pair_check_matches_hand_computed_agreement_confusion_and_brier():
    labels = {
        "a1": {"side": LEFT, "flank": "YES", "visibility": "MOST"},
        "a2": {"side": LEFT, "flank": "YES", "visibility": "MOST"},
        "b1": {"side": LEFT, "flank": "YES", "visibility": "MOST"},
        "b2": {"side": RIGHT, "flank": "YES", "visibility": "MOST"},
        "c1": {"side": LEFT, "flank": "NO", "visibility": "MOST"},
        "c2": {"side": RIGHT, "flank": "YES", "visibility": "MOST"},
    }

    def one_hot(side):
        vector = np.zeros(5)
        vector[se.SIDE_CLASSES.index(side)] = 1.0
        return vector

    unsure_left = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    predictions = {
        "a1": {"side": one_hot(LEFT), "flank_yes": 1.0},
        "a2": {"side": one_hot(LEFT), "flank_yes": 1.0},
        "b1": {"side": unsure_left, "flank_yes": 1.0},
        "b2": {"side": one_hot(RIGHT), "flank_yes": 1.0},
        "c1": {"side": one_hot(LEFT), "flank_yes": 0.0},
        "c2": {"side": one_hot(RIGHT), "flank_yes": 1.0},
        "d1": {"side": one_hot(LEFT), "flank_yes": 1.0},
        "d2": {"side": one_hot(LEFT), "flank_yes": 1.0},
    }
    identities = {"a1": "x", "a2": "x", "b1": "y", "b2": "z", "c1": "w", "c2": "v", "d1": "u", "d2": "t"}
    pairs = [_pair("p_a", "a1", "a2", True), _pair("p_b", "b1", "b2", False),
             _pair("p_c", "c1", "c2", False), _pair("p_d", "d1", "d2", False)]
    report = se.pair_check(pairs, labels, predictions, identities, replicates=20)
    assert report["pairs"] == 3 and report["excluded_unknown_pairs"] == 1
    assert report["agreement"]["value"] == pytest.approx(2 / 3)
    assert report["brier_same_flank"]["value"] == pytest.approx(0.25 / 3)
    assert report["confusion"]["counts"] == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]


def test_adoption_boundary_is_inclusive_at_exactly_0_80():
    assert se.adoption_status(0.80) == se.ADOPTED
    assert se.adoption_status(np.nextafter(0.80, 0.0)) == se.NOT_ADOPTED
    assert se.adoption_status(0.95) == se.ADOPTED


def test_identity_interval_is_a_row_weighted_ratio_over_identities():
    report = se.identity_interval([1, 1, 0, 1], ["a", "a", "a", "b"], replicates=200)
    assert report["accuracy"] == pytest.approx(0.75)
    lower, upper = report["interval_95"]
    assert 0.0 <= lower <= 0.75 <= upper <= 1.0


# Feature loader.

def test_loader_returns_miewid_and_dino_rows_for_every_planned_image(tmp_path):
    world = tps._make_world(tmp_path / "world")
    plan = tps._build(world)
    folder = tmp_path / "features"
    tps._extract(plan, folder, shard_size=10)
    feature_sets = ps.load_image_feature_sets(plan, folder)
    assert set(feature_sets["miewid"]) == set(feature_sets["dino"]) == set(plan["images"])
    with np.load(folder / "features_1.npz") as archive:
        sample = str(archive["image_ids"][0])
        row = 0
        cls, mean = archive["dino_cls"][row], archive["dino_mean"][row]
        miewid = archive["miewid"][row]
    assert feature_sets["miewid"][sample].shape == (2152,)
    np.testing.assert_array_equal(feature_sets["miewid"][sample], miewid)
    assert feature_sets["dino"][sample].shape == (768,) and feature_sets["dino"][sample].dtype == np.float32
    np.testing.assert_array_equal(feature_sets["dino"][sample], np.concatenate([cls, mean]))


def test_loader_refuses_an_incomplete_shard(tmp_path):
    world = tps._make_world(tmp_path / "world")
    plan = tps._build(world)
    folder = tmp_path / "features"
    tps._extract(plan, folder, shard_size=10)
    (folder / "shard_1.json").unlink()
    with pytest.raises(ValueError, match="shard 1 is incomplete"):
        ps.load_image_feature_sets(plan, folder)


def test_loader_refuses_an_image_that_appears_in_two_shards(tmp_path):
    world = tps._make_world(tmp_path / "world")
    plan = tps._build(world)
    duplicated = {**plan, "extraction_order": plan["extraction_order"] + [plan["extraction_order"][0]]}
    folder = tmp_path / "features"
    tps._extract(duplicated, folder, shard_size=10)
    with pytest.raises(ValueError, match="more than one shard"):
        ps.load_image_feature_sets(duplicated, folder)


# End to end.

def _load_estimate_script():
    spec = importlib.util.spec_from_file_location("estimate_sides_script", ROOT / "scripts" / "estimate_sides.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _posed_rows(rows):
    """Provider rows with nose and tailbase on the mask's horizontal midline, alternating direction."""
    posed = []
    for index, row in enumerate(rows):
        pose = ""
        if row["mask"]:
            yy, xx = np.nonzero(decode_mask(row["mask"]))
            x0, x1 = int(xx.min()), int(xx.max()) + 1
            y = (int(yy.min()) + int(yy.max())) / 2
            left_point, right_point = [x0 + 0.5, y], [x1 - 1.0, y]
            nose, tailbase = (left_point, right_point) if index % 2 else (right_point, left_point)
            pose = json.dumps({"nose": nose, "tailbase": tailbase})
        posed.append({**row, "pose": pose})
    return posed


def test_cli_writes_both_outputs_and_refuses_to_overwrite(tmp_path, capsys, monkeypatch):
    world = tps._make_world(tmp_path / "world")
    posed = tmp_path / "posed.csv"
    tps._write_metadata(posed, _posed_rows(world["rows"]))
    plan = tps._build(world, metadata=posed)
    folder = tmp_path / "features"
    tps._extract(plan, folder)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    tune = sorted(image for image, record in plan["images"].items() if record["role"] == "TUNE")
    fit = sorted(image for image, record in plan["images"].items() if record["role"] == "FIT")
    labels = {}
    for image in fit:
        identity = plan["images"][image]["identity"]
        if identity != "lynx_f1":  # lynx_f1 stays unlabelled, so its pose gives weak labels
            labels[image] = _label(LEFT if identity in ("lynx_f2", "lynx_f4") else RIGHT, "TRAIN")
    for index, image in enumerate(tune):
        labels[image] = _label(LEFT if index % 2 == 0 else RIGHT, "TEST")
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"schema_version": LABELS_SCHEMA, "labels": labels,
                                       "retest_labels": {}}), encoding="utf-8")
    pairs = [_pair(f"tune_{i}", a, b, plan["images"][a]["identity"] == plan["images"][b]["identity"])
             for i, (a, b) in enumerate((x, y) for x in tune for y in tune if x < y)]
    targets_path = tmp_path / "targets.json"
    targets_path.write_text(json.dumps({"schema_version": TARGETS_SCHEMA, "threshold": 0.5, "pairs": pairs}),
                            encoding="utf-8")

    script = _load_estimate_script()
    output = tmp_path / "side_estimator"
    arguments = ["--plan", str(plan_path), "--features", str(folder), "--labels", str(labels_path),
                 "--targets", str(targets_path), "--provider", str(posed), "--output", str(output)]
    monkeypatch.setattr(se, "adoption_status", lambda _lower_bound: se.ADOPTED)
    assert script.main(arguments) == 0
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    predictions_path = output / "predictions.json"
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    report_bytes = (output / "report.json").read_bytes()
    predictions_bytes = predictions_path.read_bytes()
    assert report["schema_version"] == se.REPORT_SCHEMA
    assert report["status"] == se.STATUS
    assert report["weak_labels"]["candidates"] == len([i for i in fit if i not in labels])
    assert report["weak_labels"]["kept"] > 0
    assert report["provenance"]["git_commit"]
    assert len(predictions["predictions"]) == len(plan["images"])
    assert predictions["chosen_feature_set"] == report["selection"]["feature_set"]
    assert "adoption_status" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        script.main(arguments)
    capsys.readouterr()

    checkpoint = output / "checkpoint.npz"
    assert script.main([*arguments, "--save-checkpoint"]) == 0
    saved = checkpoint.read_bytes()
    assert saved
    with pytest.raises(SystemExit) as refused:
        script.main([*arguments, "--save-checkpoint"])
    assert refused.value.code != 0
    assert "refusing to overwrite existing output" in capsys.readouterr().err
    assert checkpoint.read_bytes() == saved

    verify_arguments = ["--plan", str(plan_path), "--features", str(folder), "--provider", str(posed),
                        "--output", str(output), "--verify-checkpoint"]
    assert script.main(verify_arguments) == 0
    verification = json.loads(capsys.readouterr().out)
    assert set(verification) == {"images", "max_absolute_difference", "predictions_sha256_matches"}
    assert verification["images"] == len(plan["images"])
    assert max(verification["max_absolute_difference"].values()) <= se.ADOPTED_HEAD_TOLERANCE
    assert verification["predictions_sha256_matches"] is True
    assert (output / "report.json").read_bytes() == report_bytes
    assert predictions_path.read_bytes() == predictions_bytes

    alternate_checkpoint = tmp_path / "checkpoint_override.npz"
    assert script.main([*arguments, "--save-checkpoint", "--checkpoint", str(alternate_checkpoint)]) == 0
    assert json.loads(capsys.readouterr().out)["checkpoint"] == str(alternate_checkpoint.resolve())
    verify_override = [*verify_arguments, "--checkpoint", str(alternate_checkpoint)]
    assert script.main(verify_override) == 0
    assert json.loads(capsys.readouterr().out)["predictions_sha256_matches"] is True
    with np.load(alternate_checkpoint, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    arrays["side_weights"][:, 0] += 0.5
    np.savez_compressed(alternate_checkpoint, **arrays)
    assert script.main(verify_override) == 1
    probability_mismatch = json.loads(capsys.readouterr().out)
    assert probability_mismatch["predictions_sha256_matches"] is True
    assert max(probability_mismatch["max_absolute_difference"].values()) > se.ADOPTED_HEAD_TOLERANCE

    (output / "predictions.json").write_text(json.dumps({**predictions, "status": "CHANGED"}), encoding="utf-8")
    assert script.main(verify_arguments) == 1
    hash_mismatch = json.loads(capsys.readouterr().out)
    assert hash_mismatch["predictions_sha256_matches"] is False
    assert max(hash_mismatch["max_absolute_difference"].values()) == 0.0

    changed_predictions = copy.deepcopy(predictions)
    visibility = changed_predictions["predictions"][0]["visibility_probabilities"]
    most_likely = max(visibility, key=visibility.get)
    visibility[most_likely] -= 1e-3
    predictions_path.write_text(json.dumps(changed_predictions), encoding="utf-8")
    assert script.main(verify_arguments) == 1
    prediction_mismatch = json.loads(capsys.readouterr().out)
    assert prediction_mismatch["predictions_sha256_matches"] is False
    assert prediction_mismatch["max_absolute_difference"]["visibility"] == pytest.approx(1e-3)


def _cross_fit(world, labels_doc=None):
    predictions_doc = {"schema_version": se.PREDICTIONS_SCHEMA, "adoption_status": se.ADOPTED,
                       "chosen_feature_set": "miewid",
                       "chosen_lambda": {"side": 1.0, "visibility": 1.0, "flank": 1.0}}
    return se.cross_fit_predictions(
        plan=world["plan"], feature_sets=world["feature_sets"], mask_texts=world["mask_texts"],
        pose_texts=world["pose_texts"], labels_doc=labels_doc or world["labels_doc"],
        predictions_doc=predictions_doc)


def test_cross_fit_predicts_each_fit_image_with_the_model_that_excludes_its_identity():
    world = _toy_world()
    base = {record["image_id"]: record for record in _cross_fit(world)["predictions"]}
    images = world["plan"]["images"]
    fit_ids = sorted(image for image in images if images[image]["role"] == "FIT")
    assert sorted(base) == fit_ids
    folds = se.identity_folds(images[image]["identity"] for image in fit_ids)
    assert all(base[image]["fold"] == folds[images[image]["identity"]] for image in fit_ids)
    for record in base.values():
        assert abs(sum(record["side_probabilities"].values()) - 1.0) < 1e-9

    # Flipping the side labels of one identity cannot change its own images' predictions, only other folds'.
    target = images[fit_ids[0]]["identity"]
    labels = {image: dict(label) for image, label in world["labels_doc"]["labels"].items()}
    for image in fit_ids:
        if images[image]["identity"] == target:
            labels[image]["side"] = RIGHT if labels[image]["side"] == LEFT else LEFT
    flipped = {record["image_id"]: record
               for record in _cross_fit(world, {**world["labels_doc"], "labels": labels})["predictions"]}
    own_fold = folds[target]
    for image in fit_ids:
        same_fold = folds[images[image]["identity"]] == own_fold
        moved = max(abs(base[image]["side_probabilities"][side] - flipped[image]["side_probabilities"][side])
                    for side in se.SIDE_CLASSES)
        if same_fold:
            assert moved == 0.0
    assert any(folds[images[image]["identity"]] != own_fold
               and base[image]["side_probabilities"] != flipped[image]["side_probabilities"] for image in fit_ids)


def test_cross_fit_refuses_predictions_that_were_not_adopted():
    world = _toy_world()
    with pytest.raises(ValueError, match="not adopted"):
        se.cross_fit_predictions(
            plan=world["plan"], feature_sets=world["feature_sets"], mask_texts=world["mask_texts"],
            pose_texts=world["pose_texts"], labels_doc=world["labels_doc"],
            predictions_doc={"schema_version": se.PREDICTIONS_SCHEMA, "adoption_status": se.NOT_ADOPTED})


@pytest.fixture(scope="module")
def adopted_synthetic():
    world = _toy_world()
    for index, label in enumerate(world["labels_doc"]["labels"].values()):
        label["visibility"] = se.VISIBILITY_CLASSES[index % 3]
        label["flank"] = se.FLANK_CLASSES[index % 2]
    fit_ids = sorted(image for image, record in world["plan"]["images"].items() if record["role"] == "FIT")
    world["labels_doc"]["labels"][fit_ids[-1]]["visibility"] = "UNKNOWN"
    report, predictions = _estimate(world)
    assert report["training_rows"]["visibility"]["human"] == len(fit_ids) - 1
    heads = se.adopted_heads(
        plan=world["plan"], feature_sets=world["feature_sets"], mask_texts=world["mask_texts"],
        pose_texts=world["pose_texts"], labels_doc=world["labels_doc"], predictions_doc=predictions,
    )
    return world, predictions, heads


def test_adopted_heads_predict_side_visibility_and_flank_from_the_adopted_estimate(adopted_synthetic):
    world, predictions, heads = adopted_synthetic
    assert predictions["adoption_status"] == se.ADOPTED
    assert set(heads) == {"feature_set", "side", "visibility", "flank", "sources"}

    image_ids = sorted(world["plan"]["images"])
    fits = {head: heads[head] for head in ("side", "visibility", "flank")}
    features = se.feature_matrix(heads["feature_set"], image_ids, heads["sources"])
    side = se.predict_proba(fits["side"], features)
    visibility = se.predict_proba(fits["visibility"], features)
    flank = se.predict_proba(fits["flank"], features)
    records = se.predict_with_checkpoint(fits, heads["feature_set"], image_ids, heads["sources"])
    assert len(records) == len(predictions["predictions"])
    for row, (actual, expected) in enumerate(zip(records, predictions["predictions"], strict=True)):
        assert actual["image_id"] == expected["image_id"]
        assert actual["status"] == se.STATUS == predictions["status"]
        assert set(actual) == {"image_id", "side_probabilities", "visibility_probabilities",
                               "flank_yes_probability", "status"}
        assert actual["side_probabilities"] == dict(zip(se.SIDE_CLASSES, side[row], strict=True))
        assert actual["visibility_probabilities"] == dict(zip(se.VISIBILITY_CLASSES, visibility[row], strict=True))
        assert actual["flank_yes_probability"] == flank[row, se.FLANK_CLASSES.index("YES")]
        assert actual["side_probabilities"] == pytest.approx(expected["side_probabilities"], abs=1e-6)
        assert actual["visibility_probabilities"] == pytest.approx(expected["visibility_probabilities"], abs=1e-6)
        assert actual["flank_yes_probability"] == pytest.approx(expected["flank_yes_probability"], abs=1e-6)


def test_adopted_heads_reject_one_changed_visibility_probability(adopted_synthetic):
    world, predictions, _ = adopted_synthetic
    perturbed = copy.deepcopy(predictions)
    visibility = perturbed["predictions"][0]["visibility_probabilities"]
    visibility[max(visibility, key=visibility.get)] -= 1e-3
    with pytest.raises(ValueError, match="do not reproduce"):
        se.adopted_heads(
            plan=world["plan"], feature_sets=world["feature_sets"], mask_texts=world["mask_texts"],
            pose_texts=world["pose_texts"], labels_doc=world["labels_doc"], predictions_doc=perturbed,
        )


def test_checkpoint_round_trip_preserves_exact_predictions_and_validates_npz_schema(tmp_path, adopted_synthetic):
    world, predictions, heads = adopted_synthetic
    image_ids = sorted(world["plan"]["images"])
    features = se.feature_matrix(heads["feature_set"], image_ids, heads["sources"])
    predictions_sha256 = hashlib.sha256(
        json.dumps(predictions, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    caller_metadata = {"pipeline": "synthetic-test", "inputs": {"fixture": "toy-world"}}
    checkpoint = tmp_path / "checkpoint.npz"
    se.save_checkpoint(checkpoint, heads, predictions_sha256=predictions_sha256, metadata=caller_metadata)

    with np.load(checkpoint, allow_pickle=False) as archive:
        metadata_doc = json.loads(str(archive["metadata"].item()))
        assert archive["metadata"].shape == ()
        assert metadata_doc["schema_version"] == se.CHECKPOINT_SCHEMA
        assert metadata_doc["predictions_sha256"] == predictions_sha256
        assert metadata_doc["metadata"] == caller_metadata

    loaded_fits, metadata = se.load_checkpoint(checkpoint)
    assert metadata["metadata"] == caller_metadata
    for head in ("side", "visibility", "flank"):
        np.testing.assert_array_equal(se.predict_proba(loaded_fits[head], features),
                                      se.predict_proba(heads[head], features))

    with np.load(checkpoint, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    invalid_schema = tmp_path / "wrong_schema.npz"
    wrong_metadata = {**metadata_doc, "schema_version": "invalid"}
    np.savez_compressed(invalid_schema, **{**arrays, "metadata": np.asarray(json.dumps(wrong_metadata))})
    with pytest.raises(ValueError, match="checkpoint schema must be"):
        se.load_checkpoint(invalid_schema)

    missing_array = tmp_path / "missing_array.npz"
    incomplete = {key: value for key, value in arrays.items() if key != "side_weights"}
    np.savez_compressed(missing_array, **incomplete)
    with pytest.raises(ValueError, match="checkpoint is missing side_weights"):
        se.load_checkpoint(missing_array)
