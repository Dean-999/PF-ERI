from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

import test_q2_gate as tq
import test_side_estimator as tse
from pferi import q2_gate as q2
from pferi import q2_learned as ql
from pferi import side_estimator as se
from pferi.pair_scoring import PLAN_SCHEMA, SCORES_SCHEMA, plan_sha256


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_FIT = ROOT / "scripts/fit_q2_learned.py"
SCRIPT_COMPARE = ROOT / "scripts/compare_gates.py"
DIMENSION = 6
SIGNAL = 2.0
LAM_GRID = (0.1, 1.0)
SIDE_LEFT, SIDE_RIGHT = 0, 1
COUNTS = {"FIT": 12, "TUNE": 6, "HOLDOUT": 6}
COPIES = 3


def _random_risk_problem(seed=0, images=7, dimension=3, pairs=12):
    rng = np.random.default_rng(seed)
    standardized = rng.standard_normal((images, dimension))
    index_a = rng.integers(0, images, size=pairs)
    index_b = (index_a + 1 + rng.integers(0, images - 1, size=pairs)) % images
    score = rng.uniform(-0.5, 1.0, size=pairs)
    target = (rng.random(pairs) < 0.5).astype(float)
    theta = rng.normal(0.0, 0.5, size=7 * dimension + 13)
    return theta, standardized, index_a, index_b, score, target


@pytest.mark.parametrize("class_balanced", [False, True])
def test_risk_gradient_matches_central_differences(class_balanced):
    theta, standardized, index_a, index_b, score, target = _random_risk_problem()
    assert 0 < target.sum() < target.size and target.sum() != target.size / 2
    lam = 0.3

    def objective(parameters):
        return ql.risk_objective(parameters, standardized, index_a, index_b, score, target, lam,
                                 class_balanced=class_balanced)

    value, gradient = objective(theta)
    model = ql._unpack(theta, standardized.shape[1])
    eta = ql.risk_eta(model, standardized, index_a, index_b, score)
    losses = np.logaddexp(0.0, eta) - target * eta
    data_loss = (losses[target == 0].mean() + losses[target == 1].mean()) / 2 if class_balanced else losses.mean()
    penalty = 0.5 * lam * sum(np.sum(weights ** 2)
                              for weights in (model.side_weights, model.flank_weights, model.head_weights))
    assert value == pytest.approx(data_loss + penalty)
    step = 1e-6
    numeric = np.empty_like(theta)
    for position in range(theta.size):
        up, down = theta.copy(), theta.copy()
        up[position] += step
        down[position] -= step
        up_value = objective(up)[0]
        down_value = objective(down)[0]
        numeric[position] = (up_value - down_value) / (2 * step)
    assert np.max(np.abs(gradient - numeric)) < 1e-6 * max(1.0, np.max(np.abs(numeric)))


def test_pair_head_recovers_a_known_logistic_relation():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((20000, 5))
    weights = np.array([1.0, -0.5, 0.8, 0.3, -0.2])
    bias = 0.4
    same = rng.random(20000) < expit(z @ weights + bias)
    head = ql.fit_pair_head(z, same, lam=1e-3)
    assert head.converged
    np.testing.assert_allclose(head.weights, weights, atol=0.05)
    assert abs(head.bias - bias) < 0.05


def test_balancing_imbalanced_pairs_changes_the_head_and_lowers_balanced_loss():
    z = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0], [3.0]])
    same = np.array([False, False, True, True, True, True])
    lam = 0.1
    default = ql.fit_pair_head(z, same, lam)
    balanced = ql.fit_pair_head(z, same, lam, class_balanced=True)

    def balanced_loss(head):
        eta = z @ head.weights + head.bias
        losses = np.logaddexp(0.0, eta) - same * eta
        return (losses[same].mean() + losses[~same].mean()) / 2

    assert balanced.converged
    assert not np.allclose(balanced.weights, default.weights)
    assert balanced_loss(balanced) < balanced_loss(default)
    assert balanced.objective == pytest.approx(balanced_loss(balanced) + 0.5 * lam * (balanced.weights @ balanced.weights))


def test_standardization_conversion_gives_identical_side_and_flank_probabilities():
    rng = np.random.default_rng(3)
    raw = rng.normal(2.0, 3.0, size=(200, 4))
    side_labels = np.where(raw[:, 0] + 0.5 * rng.standard_normal(200) > 2.0, SIDE_LEFT, SIDE_RIGHT)
    flank_labels = np.where(rng.random(200) < 0.7, 0, 1)
    side_fit = se.fit_multinomial(raw, side_labels, np.ones(200), n_classes=5, lam=0.5)
    flank_fit = se.fit_multinomial(raw, flank_labels, np.ones(200), n_classes=2, lam=0.5)
    mean = rng.normal(0.0, 1.0, size=4)
    scale = rng.uniform(0.5, 2.0, size=4)
    head = ql.PairHead(weights=np.zeros(5), bias=0.0, objective=0.0, converged=True, iterations=0)
    model = ql.equivalent_model(side_fit=side_fit, flank_fit=flank_fit, mean=mean, scale=scale, head=head)
    standardized = (raw - mean) / scale

    def softmax(logits):
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)

    np.testing.assert_allclose(softmax(standardized @ model.side_weights + model.side_bias),
                               se.predict_proba(side_fit, raw), atol=1e-12)
    np.testing.assert_allclose(softmax(standardized @ model.flank_weights + model.flank_bias),
                               se.predict_proba(flank_fit, raw), atol=1e-12)


def _world(seed: int = 0) -> dict:
    """Identities whose LEFT or RIGHT side the first feature carries; FIT, TUNE and HOLDOUT roles. The S1 side head
    fitted here sees only LEFT and RIGHT, so FRONT, REAR and OTHER are absent and their logits are the absent ones."""
    rng = np.random.default_rng(seed)
    images, features, side_label, flank_label = {}, {}, {}, {}
    for role, identity_count in COUNTS.items():
        for identity_index in range(identity_count):
            side = SIDE_LEFT if identity_index % 2 == 0 else SIDE_RIGHT
            for copy in range(COPIES):
                image = f"{role.lower()}_{identity_index:02d}_{copy}"
                vector = rng.standard_normal(DIMENSION)
                vector[0] += SIGNAL if side == SIDE_LEFT else -SIGNAL
                images[image] = {"role": role, "identity": f"{role.lower()}_{identity_index:02d}",
                                 "trap_id": f"trap_{image}"}
                features[image] = vector
                side_label[image] = side
                flank_label[image] = 0 if (identity_index + copy) % 4 != 3 else 1
    fit_images = sorted(image for image in images if images[image]["role"] == "FIT")
    stacked = np.stack([features[image] for image in fit_images])
    side_fit = se.fit_multinomial(stacked, np.array([side_label[image] for image in fit_images]),
                                  np.ones(len(fit_images)), n_classes=5, lam=1.0)
    flank_fit = se.fit_multinomial(stacked, np.array([flank_label[image] for image in fit_images]),
                                   np.ones(len(fit_images)), n_classes=2, lam=1.0)

    side_vectors = {image: ([0.8, 0.1, 0.05, 0.03, 0.02] if side_label[image] == SIDE_LEFT
                            else [0.1, 0.8, 0.05, 0.03, 0.02]) for image in images}
    flank_yes = {image: float(rng.uniform(0.6, 0.95) if flank_label[image] == 0 else rng.uniform(0.05, 0.4))
                 for image in sorted(images)}
    predictions = [{"image_id": image, "side_probabilities": dict(zip(se.SIDE_CLASSES, side_vectors[image])),
                    "flank_yes_probability": flank_yes[image]} for image in sorted(images)]
    lambdas = {"side": 1.0, "visibility": 1.0, "flank": 1.0}
    predictions_doc = {"schema_version": se.PREDICTIONS_SCHEMA, "adoption_status": se.ADOPTED,
                       "chosen_feature_set": "all", "chosen_lambda": lambdas, "predictions": predictions}
    out_of_fold_doc = {"schema_version": se.OUT_OF_FOLD_SCHEMA, "chosen_feature_set": "all",
                       "chosen_lambda": lambdas,
                       "predictions": [record for record in predictions if images[record["image_id"]]["role"] == "FIT"]}
    plan = {"schema_version": PLAN_SCHEMA, "images": images, "pairs": [],
            "identity_roles": {record["identity"]: record["role"] for record in images.values()}}

    pairs = []
    for role in COUNTS:
        names = sorted(image for image in images if images[image]["role"] == role)
        for first, second in itertools.combinations(names, 2):
            same = images[first]["identity"] == images[second]["identity"]
            score = float(np.clip(rng.normal(0.6 if same else 0.2, 0.1), -1.0, 1.0))
            pairs.append({
                "pair_id": f"{role}_{len(pairs):04d}", "role": role,
                "pair_class": "SAME_IDENTITY" if same else "DIFFERENT_IDENTITY",
                "identity_a": images[first]["identity"], "identity_b": images[second]["identity"],
                "image_a": first, "image_b": second, "stratum": "snpa", "score": score,
            })
    scores_doc = {"schema_version": SCORES_SCHEMA, "plan_sha256": plan_sha256(plan), "pairs": pairs}

    def role_rows(role: str, labelled: bool) -> ql.PairRows:
        return ql.pair_rows([pair for pair in pairs if pair["role"] == role], labelled=labelled)

    def probability_map(records) -> dict:
        return {record["image_id"]: (np.array([record["side_probabilities"][side] for side in se.SIDE_CLASSES]),
                                     record["flank_yes_probability"]) for record in records}

    return {
        "plan": plan, "scores_doc": scores_doc, "predictions_doc": predictions_doc,
        "out_of_fold_doc": out_of_fold_doc, "sharpness": {image: 1.0 for image in images},
        "features": features, "side_fit": side_fit, "flank_fit": flank_fit,
        "fit": role_rows("FIT", True), "tune": role_rows("TUNE", True), "holdout": role_rows("HOLDOUT", False),
        "fit_probability": probability_map(out_of_fold_doc["predictions"]),
        "adopted_probability": probability_map(predictions),
    }


@pytest.fixture(scope="module")
def learnable():
    return _world()


@pytest.fixture(scope="module")
def learned_world():
    world = _world()
    learned = ql.fit_learned(
        fit_pairs=world["fit"], tune_pairs=world["tune"], holdout_pairs=world["holdout"],
        fit_probability=world["fit_probability"], adopted_probability=world["adopted_probability"],
        features=world["features"], side_fit=world["side_fit"], flank_fit=world["flank_fit"],
        restarts=2, maxiter=300, lam_grid=LAM_GRID,
    )
    learned.update({
        "plan_sha256": plan_sha256(world["plan"]), "scores_sha256": q2._digest(world["scores_doc"]),
        "predictions_sha256": q2._digest(world["predictions_doc"]),
        "out_of_fold_sha256": q2._digest(world["out_of_fold_doc"]),
    })
    report = q2.compare_gates(
        plan=world["plan"], scores_doc=world["scores_doc"], predictions_doc=world["predictions_doc"],
        out_of_fold_doc=world["out_of_fold_doc"], sharpness=world["sharpness"], role="HOLDOUT", replicates=10,
        learned_doc=learned,
    )
    return {"world": world, "learned": learned, "report": report}


def _learnable_block(world):
    return ql.pair_block(world["fit"], world["fit_probability"], world["features"])


def test_balancing_equal_class_counts_preserves_both_fits_exactly(learnable):
    rows = learnable["fit"]
    keep = rows.same.copy()
    keep[np.flatnonzero(~rows.same)[:np.count_nonzero(keep)]] = True
    block = ql.pair_block(rows.select(keep), learnable["fit_probability"], learnable["features"])
    assert block.same.sum() * 2 == len(block)
    lam = 0.1
    head = ql.fit_pair_head(block.z, block.same, lam)
    balanced_head = ql.fit_pair_head(block.z, block.same, lam, class_balanced=True)
    assert ql._head_json(balanced_head) == ql._head_json(head)

    fit = ql.fit_risk_model(block, lam=lam, restarts=2, label="equal-counts")
    balanced_fit = ql.fit_risk_model(block, lam=lam, restarts=2, label="equal-counts", class_balanced=True)
    assert ql._pack(balanced_fit.model).tobytes() == ql._pack(fit.model).tobytes()
    assert balanced_fit.objective == fit.objective
    assert balanced_fit.restarts == fit.restarts


def _equivalent(world, block, fit, lam, *, class_balanced=False):
    head = ql.fit_pair_head(block.z, block.same, lam, class_balanced=class_balanced)
    return ql.equivalent_objective(block, side_fit=world["side_fit"], flank_fit=world["flank_fit"],
                                   mean=fit.mean, scale=fit.scale, head=head, lam=lam, class_balanced=class_balanced)


@pytest.mark.parametrize("class_balanced", [False, True])
def test_risk_fit_is_no_worse_than_the_equivalent_point_when_the_side_is_learnable(learnable, class_balanced):
    block = _learnable_block(learnable)
    lam = 0.1
    fit = ql.fit_risk_model(block, lam=lam, restarts=4, label="learnable", class_balanced=class_balanced)
    check = ql.optimization_check(fit, _equivalent(learnable, block, fit, lam, class_balanced=class_balanced))
    assert check["status"] == q2.OPTIMIZED, check
    assert check["fitted_objective"] <= check["equivalent_objective"] + ql.OBJECTIVE_TOLERANCE
    assert len(check["restarts"]) == 4


def test_a_truncated_risk_fit_is_flagged_as_optimization_failure(learnable):
    block = _learnable_block(learnable)
    lam = 0.1
    truncated = ql.fit_risk_model(block, lam=lam, restarts=4, label="learnable", maxiter=1)
    check = ql.optimization_check(truncated, _equivalent(learnable, block, truncated, lam))
    assert check["status"] == q2.OPTIMIZATION_FAILURE, check


@pytest.mark.parametrize("invalid, serialized", [
    (float("nan"), "nan"), (float("inf"), "inf"), (float("-inf"), "-inf"),
])
def test_risk_fit_records_but_does_not_choose_a_nonfinite_restart(learnable, monkeypatch, invalid, serialized):
    block = _learnable_block(learnable)
    values = iter((invalid, 1.25))

    def fake_minimize(_objective, start, **_kwargs):
        value = next(values)
        return SimpleNamespace(fun=value, success=bool(np.isfinite(value)), nit=1, x=start.copy())

    monkeypatch.setattr(ql, "minimize", fake_minimize)
    fit = ql.fit_risk_model(block, lam=0.1, restarts=2, label="nonfinite")
    assert fit.objective == 1.25
    assert fit.restarts[0]["objective"] == invalid or np.isnan(fit.restarts[0]["objective"])
    assert fit.restarts[0]["objective_finite"] is False
    assert fit.restarts[1]["objective"] == 1.25
    assert fit.restarts[1]["objective_finite"] is True
    check = ql.optimization_check(fit, equivalent=1.25)
    assert check["restarts"][0]["objective"] == serialized
    json.dumps(check, allow_nan=False)


def test_risk_fit_errors_when_every_restart_objective_is_nonfinite(learnable, monkeypatch):
    block = _learnable_block(learnable)
    values = iter((float("nan"), float("inf"), float("-inf")))
    monkeypatch.setattr(ql, "minimize", lambda _objective, start, **_kwargs:
                        SimpleNamespace(fun=next(values), success=False, nit=1, x=start.copy()))
    with pytest.raises(ValueError, match="all 3 restart objectives are non-finite"):
        ql.fit_risk_model(block, lam=0.1, restarts=3, label="nonfinite")


def test_lambda_selection_skips_nonfinite_tune_loss_and_errors_if_none_is_finite():
    records = [
        {"lam": 0.1, "tune_mean_log_loss": float("nan")},
        {"lam": 1.0, "tune_mean_log_loss": 0.4},
        {"lam": 2.0, "tune_mean_log_loss": 0.5},
    ]
    assert ql._select_lambda(records) == 1.0
    with pytest.raises(ValueError, match="no lambda has finite TUNE mean log-loss"):
        ql._select_lambda([{**record, "tune_mean_log_loss": float("nan")} for record in records])


def test_fit_learned_skips_nan_first_candidate_and_returns_json_safe_diagnostics(learnable, monkeypatch):
    head_eta = ql._head_eta
    calls = 0

    def first_candidate_is_nan(head, block):
        nonlocal calls
        calls += 1
        return np.full(len(block), float("nan")) if calls == 1 else head_eta(head, block)

    monkeypatch.setattr(ql, "_head_eta", first_candidate_is_nan)
    with np.errstate(invalid="ignore"):
        learned = ql.fit_learned(
            fit_pairs=learnable["fit"], tune_pairs=learnable["tune"], holdout_pairs=learnable["holdout"],
            fit_probability=learnable["fit_probability"], adopted_probability=learnable["adopted_probability"],
            features=learnable["features"], side_fit=learnable["side_fit"], flank_fit=learnable["flank_fit"],
            restarts=1, maxiter=30, lam_grid=LAM_GRID,
        )
    e_grid = [fit for fit in learned["fits"] if fit["model"] == "e" and fit["fraction"] == ql.FULL_FRACTION]
    assert e_grid[0]["tune_mean_log_loss"] is None
    assert set(e_grid[0]["posterior"]["TUNE"].values()) == {"nan"}
    assert learned["chosen_lambda"]["e"] == LAM_GRID[1]
    json.dumps(learned, allow_nan=False)


def test_subsets_are_nested_and_pairs_with_an_identity_outside_are_excluded():
    identities = [f"id{index:02d}" for index in range(20)]
    orders = ql.draw_orders(identities, seed=7)
    assert orders == ql.draw_orders(identities, seed=7)
    assert len(orders) == 5 and all(sorted(order) == identities for order in orders)
    for order in orders:
        quarter, half = ql.subset_identities(order, 0.25), ql.subset_identities(order, 0.5)
        assert len(quarter) == 5 and len(half) == 10
        assert quarter <= half
    rows = ql.PairRows(
        pair_id=np.array(["p0", "p1", "p2", "p3"]), image_a=np.array(["a", "b", "c", "d"]),
        image_b=np.array(["e", "f", "g", "h"]), score=np.zeros(4),
        same=np.array([True, False, False, True]),
        identity_a=np.array(["id00", "id00", "id01", "id02"]),
        identity_b=np.array(["id00", "id02", "id09", "id02"]),
    )
    kept = ql.subset_pairs(rows, frozenset({"id00", "id02"}))
    assert kept.pair_id.tolist() == ["p0", "p1", "p3"]
    assert kept.same.tolist() == [True, False, True]


@pytest.mark.parametrize("interval, failed, status", [
    ([0.01, 0.2], [], q2.SUPPORTED),
    ([-0.2, -0.01], [], q2.NOT_SUPPORTED),
    ([-0.1, 0.1], [], q2.INCONCLUSIVE),
    ([0.01, 0.2], ["f|0.25|0"], q2.INCONCLUSIVE),
    ([-0.2, -0.01], ["f|0.5|3"], q2.INCONCLUSIVE),
])
def test_p4_status_branches(interval, failed, status):
    assert q2.curve_status(interval, failed)[0] == status


def test_p4_reason_names_the_failed_fits():
    status, reason = q2.curve_status([0.01, 0.2], ["f|0.25|0", "f|1.0|all"])
    assert status == q2.INCONCLUSIVE
    assert "f|0.25|0" in reason and "f|1.0|all" in reason


def test_fit_learned_refuses_labelled_holdout_pairs(learnable):
    labelled_holdout = ql.pair_rows(
        [pair for pair in learnable["scores_doc"]["pairs"] if pair["role"] == "HOLDOUT"], labelled=True)
    with pytest.raises(ValueError, match="unlabelled"):
        ql.fit_learned(
            fit_pairs=learnable["fit"], tune_pairs=learnable["tune"], holdout_pairs=labelled_holdout,
            fit_probability=learnable["fit_probability"], adopted_probability=learnable["adopted_probability"],
            features=learnable["features"], side_fit=learnable["side_fit"], flank_fit=learnable["flank_fit"],
            restarts=1, maxiter=5, lam_grid=(1.0,),
        )


def test_unlabelled_role_reads_no_pair_labels(learnable):
    stripped = [{key: value for key, value in pair.items() if key not in ("pair_class", "identity_a", "identity_b")}
                for pair in learnable["scores_doc"]["pairs"] if pair["role"] == "HOLDOUT"]
    rows = ql.pair_rows(stripped, labelled=False)
    assert rows.same is None and len(rows) == len(stripped)


def test_fit_learned_fits_every_configuration_and_compare_reports_e_f_and_the_curve(learned_world):
    learned, report = learned_world["learned"], learned_world["report"]
    assert len(learned["fits"]) == 2 * len(LAM_GRID) + 2 * 5 * 2
    assert {fit["model"] for fit in learned["fits"]} == {"e", "f"}
    assert learned["chosen_lambda"]["e"] in LAM_GRID and learned["chosen_lambda"]["f"] in LAM_GRID
    assert learned["config"]["class_balanced"] is False
    assert all(set(fit["posterior"]) == {"TUNE", "HOLDOUT"} for fit in learned["fits"])
    assert report["methods"]["e"]["status"] == q2.REPORTED_ONLY
    assert report["methods"]["f"]["status"] == q2.DECISION_COMPARATOR
    assert report["learned"]["chosen_lambda"] == learned["chosen_lambda"]
    curve = report["learning_curve"]
    assert curve["status"] in (q2.SUPPORTED, q2.NOT_SUPPORTED, q2.INCONCLUSIVE)
    assert len(curve["fits"]) == 2 + 2 * 5 * 2
    failed = report["methods"]["f"]["details"]["optimization"]["status"] == q2.OPTIMIZATION_FAILURE
    assert ("f" in report["advance"]["failed_comparators"]) == failed
    if failed:
        assert report["advance"]["status"] == q2.INCONCLUSIVE
        assert report["advance"]["reason"]


def test_balanced_learned_document_records_counts_and_selects_lambdas_by_unweighted_tune_loss(learned_world):
    world = learned_world["world"]
    default = learned_world["learned"]
    learned = ql.fit_learned(
        fit_pairs=world["fit"], tune_pairs=world["tune"], holdout_pairs=world["holdout"],
        fit_probability=world["fit_probability"], adopted_probability=world["adopted_probability"],
        features=world["features"], side_fit=world["side_fit"], flank_fit=world["flank_fit"],
        restarts=2, maxiter=300, lam_grid=LAM_GRID, class_balanced=True,
    )
    assert learned["config"] == {**default["config"], "class_balanced": True}
    assert learned["config_sha256"] == q2._digest(learned["config"]) != default["config_sha256"]
    for fit, default_fit in zip(learned["fits"], default["fits"], strict=True):
        rows = world["fit"]
        if fit["fraction"] != ql.FULL_FRACTION:
            members = ql.subset_identities(learned["draw_orders"][fit["draw"]], fit["fraction"])
            rows = ql.subset_pairs(rows, members)
            assert fit["lam"] == learned["chosen_lambda"][fit["model"]]
        same_count = int(rows.same.sum())
        counts = {q2.SAME_IDENTITY: same_count, q2.DIFFERENT_IDENTITY: len(rows) - same_count}
        assert fit["training_class_counts"] == default_fit["training_class_counts"] == counts
        assert fit["head"] != default_fit["head"]

        tune = world["tune"]
        posterior = np.array([fit["posterior"]["TUNE"][pair_id] for pair_id in tune.pair_id])
        unweighted_loss = -np.log(np.where(tune.same, posterior, 1 - posterior)).mean()
        assert fit["tune_mean_log_loss"] == pytest.approx(unweighted_loss)

    for model in ("e", "f"):
        grid = [fit for fit in learned["fits"] if fit["model"] == model and fit["fraction"] == ql.FULL_FRACTION]
        best = min(grid, key=lambda fit: (fit["tune_mean_log_loss"], -fit["lam"]))
        assert learned["chosen_lambda"][model] == best["lam"]


@pytest.mark.parametrize("field, message", [
    ("plan_sha256", "not fitted on this plan"),
    ("scores_sha256", "these scores"),
    ("predictions_sha256", "adopted S1 predictions"),
    ("out_of_fold_sha256", "out-of-fold"),
])
def test_compare_refuses_learned_fits_from_another_plan_scores_or_predictions(learned_world, field, message):
    world = learned_world["world"]
    learned = {**learned_world["learned"], field: "0" * 64}
    with pytest.raises(ValueError, match=message):
        q2.compare_gates(plan=world["plan"], scores_doc=world["scores_doc"],
                         predictions_doc=world["predictions_doc"], out_of_fold_doc=world["out_of_fold_doc"],
                         sharpness=world["sharpness"], role="TUNE", replicates=5, learned_doc=learned)


def test_adopted_heads_reproduce_the_adopted_predictions_and_refuse_a_perturbed_one():
    world = tse._toy_world()
    _, predictions = tse._estimate(world)
    assert predictions["adoption_status"] == se.ADOPTED
    heads = se.adopted_heads(
        plan=world["plan"], feature_sets=world["feature_sets"], mask_texts=world["mask_texts"],
        pose_texts=world["pose_texts"], labels_doc=world["labels_doc"], predictions_doc=predictions,
    )
    assert heads["feature_set"] == predictions["chosen_feature_set"]
    assert set(heads) == {"feature_set", "side", "visibility", "flank", "sources"}
    perturbed = copy.deepcopy(predictions)
    perturbed["predictions"][0]["flank_yes_probability"] += 1e-3
    with pytest.raises(ValueError, match="do not reproduce"):
        se.adopted_heads(
            plan=world["plan"], feature_sets=world["feature_sets"], mask_texts=world["mask_texts"],
            pose_texts=world["pose_texts"], labels_doc=world["labels_doc"], predictions_doc=perturbed,
        )


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fit_cli_refuses_to_overwrite_before_reading_inputs(tmp_path, capsys):
    script = _load_script("fit_q2_learned_script", SCRIPT_FIT)
    existing = tmp_path / "learned.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        script.main(["--output", str(existing), "--plan", str(tmp_path / "missing_plan.json")])
    assert "refusing to overwrite" in capsys.readouterr().err


@pytest.mark.parametrize("flags, output_name", [([], "learned.json"), (["--class-balanced"], "learned_balanced.json")])
def test_fit_cli_checks_the_mode_specific_default_output_before_reading_inputs(monkeypatch, capsys, flags, output_name):
    script = _load_script("fit_q2_learned_output_defaults", SCRIPT_FIT)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", lambda path: path == ROOT / "outputs/m2/q2" / output_name)
        with pytest.raises(SystemExit) as exc:
            script.main(flags)
    assert exc.value.code == 2
    assert f"refusing to overwrite existing output: {ROOT / 'outputs/m2/q2' / output_name}" in capsys.readouterr().err


def test_fit_cli_names_first_score_pair_with_roles_that_disagree_with_plan(tmp_path):
    script = _load_script("fit_q2_learned_role_guard", SCRIPT_FIT)
    provider = tmp_path / "provider.csv"
    provider.write_bytes(b"provider")
    plan = {
        "schema_version": PLAN_SCHEMA,
        "inputs": {"metadata_csv": {"sha256": hashlib.sha256(provider.read_bytes()).hexdigest()}},
        "identity_roles": {"fit_id": "FIT", "tune_id": "TUNE", "holdout_id": "HOLDOUT"},
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    scores = {
        "schema_version": SCORES_SCHEMA,
        "plan_sha256": plan_sha256(plan),
        "pairs": [
            {"pair_id": "pair_first", "role": "TUNE", "identity_a": "tune_id", "identity_b": "fit_id"},
            {"pair_id": "pair_later", "role": "FIT", "identity_a": "tune_id", "identity_b": "fit_id"},
        ],
    }
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(scores), encoding="utf-8")

    with pytest.raises(ValueError, match="pair_first"):
        script.main(["--plan", str(plan_path), "--scores", str(scores_path), "--provider", str(provider),
                     "--output", str(tmp_path / "learned.json")])


def test_compare_cli_refuses_learned_fits_from_another_plan(tmp_path, learned_world):
    world = learned_world["world"]
    paths = tq._write_inputs(tmp_path / "world", world)
    learned_path = tmp_path / "learned.json"
    learned_path.write_text(json.dumps({**learned_world["learned"], "plan_sha256": "0" * 64}), encoding="utf-8")
    output = tmp_path / "report.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT_COMPARE), "--role", "TUNE", "--replicates", "5", "--output", str(output),
         "--plan", str(paths["plan"]), "--scores", str(paths["scores"]),
         "--predictions", str(paths["predictions"]), "--out-of-fold", str(paths["out_of_fold"]),
         "--features", str(paths["features"]), "--learned", str(learned_path)],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, cwd=ROOT,
    )
    assert completed.returncode != 0
    assert "not fitted on this plan" in completed.stderr
    assert not output.exists()


def test_compare_cli_requires_learned_fits_or_an_explicit_opt_out(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(SCRIPT_COMPARE), "--role", "TUNE", "--output", str(tmp_path / "report.json"),
         "--learned", str(tmp_path / "missing_learned.json")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert completed.returncode != 0
    assert "learned fits not found" in completed.stderr
    assert not (tmp_path / "report.json").exists()
