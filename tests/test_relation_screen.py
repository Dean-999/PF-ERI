from fractions import Fraction

import numpy as np
import pytest
import torch

from pferi import relation_screen as screen, risk, spatial_risk


torch.set_num_threads(1)


def _complete_graph(groups_per_source=8, source_specific=True):
    ids, endpoints, sources, same = [], [], [], []
    for source_index in range(3):
        source = f"source-{source_index}"
        groups = [f"{source}-group-{index}" if source_specific else f"group-{index}"
                  for index in range(groups_per_source)]
        for left in groups:
            for right in groups:
                ids.append(f"{source}:{left}:{right}")
                endpoints.append((left, right))
                sources.append(source)
                same.append(int(left == right))
    return (np.asarray(ids), np.asarray(endpoints), np.asarray(sources),
            np.asarray(same, dtype=np.int8))


def _fit_rows():
    rng = np.random.default_rng(31)
    features = rng.normal(size=(24, 4))
    proposals = np.arange(24, dtype=np.int8) % 2
    targets = (np.arange(24) // 2 % 2).astype(np.int8)
    weights = np.arange(1, 25, dtype=np.float64)
    scores = (features[:, :1] + np.linspace(-0.8, 0.8, 24)[:, None]).astype(np.float64)
    return features, scores, targets, proposals, weights


def test_project_features_averages_endpoint_views_before_arm_projection():
    rng = np.random.default_rng(4)
    shared = rng.normal(size=(5, 46))
    global_gaps = rng.normal(size=(5, 2))
    regional = rng.normal(size=(5, 32))
    forward = screen.project_features(shared, global_gaps, regional)
    reverse = screen.project_features(
        spatial_risk.reverse_spatial_scalars(shared), global_gaps,
        spatial_risk.reverse_regional_gaps(regional),
    )
    assert {key: value.shape for key, value in forward.items()} == {
        "score": (5, 1), "C": (5, 45), "G": (5, 47), "R": (5, 77),
    }
    for arm in forward:
        np.testing.assert_array_equal(forward[arm], reverse[arm])
    np.testing.assert_array_equal(forward["score"], shared[:, :1])
    symmetric_shared = (
        shared * 0.5 + spatial_risk.reverse_spatial_scalars(shared) * 0.5
    )
    symmetric_regional = (
        regional * 0.5 + spatial_risk.reverse_regional_gaps(regional) * 0.5
    )
    np.testing.assert_array_equal(forward["C"], symmetric_shared[:, 1:])
    np.testing.assert_array_equal(forward["G"], np.concatenate((forward["C"], global_gaps), axis=1))
    np.testing.assert_array_equal(
        forward["R"], np.concatenate((forward["C"], symmetric_regional), axis=1),
    )
    with pytest.raises(ValueError, match="row counts"):
        screen.project_features(shared, global_gaps[:1], regional)


def test_folds_keep_both_endpoints_together_and_balance_each_role():
    ids, endpoints, sources, same = _complete_graph()
    folds = screen.make_folds(ids, endpoints, sources, same, production=False)
    assert len(folds) == 4
    assert [fold["held_out_groups"] for fold in folds] == [
        [["source-0", "source-0-group-4"], ["source-0", "source-0-group-5"],
         ["source-1", "source-1-group-4"], ["source-1", "source-1-group-6"],
         ["source-2", "source-2-group-1"], ["source-2", "source-2-group-2"]],
        [["source-0", "source-0-group-2"], ["source-0", "source-0-group-7"],
         ["source-1", "source-1-group-0"], ["source-1", "source-1-group-5"],
         ["source-2", "source-2-group-5"], ["source-2", "source-2-group-6"]],
        [["source-0", "source-0-group-0"], ["source-0", "source-0-group-3"],
         ["source-1", "source-1-group-2"], ["source-1", "source-1-group-3"],
         ["source-2", "source-2-group-0"], ["source-2", "source-2-group-7"]],
        [["source-0", "source-0-group-1"], ["source-0", "source-0-group-6"],
         ["source-1", "source-1-group-1"], ["source-1", "source-1-group-7"],
         ["source-2", "source-2-group-3"], ["source-2", "source-2-group-4"]],
    ]
    check_union = np.concatenate([fold["check_rows"] for fold in folds])
    assert len(np.unique(check_union)) == len(check_union) == 48
    for fold in folds:
        held = {(source, group) for source, group in fold["held_out_groups"]}
        train_rows, check_rows = set(fold["train_rows"]), set(fold["check_rows"])
        all_rows = set(range(len(ids)))
        excluded = all_rows - train_rows - check_rows
        assert not train_rows & check_rows
        for row in train_rows:
            source = sources[row]
            assert all((source, group) not in held for group in endpoints[row])
        for row in check_rows:
            source = sources[row]
            assert all((source, group) in held for group in endpoints[row])
        for row in excluded:
            source = sources[row]
            assert ((source, endpoints[row, 0]) in held) != ((source, endpoints[row, 1]) in held)
        counts = fold["counts"]
        assert counts["train_rows"] == 108
        assert counts["check_rows"] == 12
        assert counts["excluded_rows"] == 72
        assert counts["train_same_weight"] == counts["train_different_weight"] == 90
        assert counts["check_same_weight"] == counts["check_different_weight"] == 6
        for rows_key, weights_key, role_n in (
                ("train_rows", "train_weights", 6), ("check_rows", "check_weights", 2)):
            rows, weights = fold[rows_key], fold[weights_key]
            np.testing.assert_array_equal(weights[same[rows] == 1], role_n - 1)
            np.testing.assert_array_equal(weights[same[rows] == 0], 1.0)


def test_production_folds_match_frozen_counts_and_reject_incomplete_graphs():
    ids, endpoints, sources, same = _complete_graph(32)
    folds = screen.make_folds(ids, endpoints, sources, same)
    assert [(fold["counts"]["train_rows"], fold["counts"]["check_rows"],
             fold["counts"]["excluded_rows"]) for fold in folds] == [(1728, 192, 1152)] * 4
    assert all(fold["counts"]["train_groups"] == 72
               and fold["counts"]["check_groups"] == 24 for fold in folds)
    assert all(fold["counts"]["train_same_weight"] == 1656
               and fold["counts"]["train_different_weight"] == 1656
               and fold["counts"]["check_same_weight"] == 168
               and fold["counts"]["check_different_weight"] == 168 for fold in folds)
    with pytest.raises(ValueError, match="complete 32-group"):
        screen.make_folds(*_complete_graph(8))
    with pytest.raises(ValueError, match="complete directed"):
        screen.make_folds(ids[:-1], endpoints[:-1], sources[:-1], same[:-1])
    with pytest.raises(ValueError, match="multiple sources"):
        screen.make_folds(*_complete_graph(8, source_specific=False), production=False)


def test_correction_objective_gradient_matches_formula_and_finite_difference():
    features = torch.tensor([[1.0, -2.0], [0.5, 1.0], [-1.5, 0.25], [2.0, 1.0]],
                            dtype=torch.float64)
    offsets = torch.tensor([0.4, -0.2, 0.1, 0.7], dtype=torch.float64)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    proposals = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    weights = torch.tensor([1.0, 3.0, 2.0, 4.0], dtype=torch.float64)
    coef = torch.tensor([[0.2, -0.3], [0.4, 0.1]], dtype=torch.float64, requires_grad=True)
    objective = screen._correction_objective(coef, features, offsets, targets, proposals, weights)
    objective.backward()

    logits = offsets + (features * coef.detach()[proposals]).sum(dim=1)
    normalized = weights / weights.sum()
    residual = (torch.sigmoid(logits) - targets) * normalized
    expected = 0.001 * coef.detach().clone()
    for row, proposal in enumerate(proposals):
        expected[proposal] += residual[row] * features[row]
    torch.testing.assert_close(coef.grad, expected, rtol=1e-13, atol=1e-13)

    epsilon = 1e-6
    finite_difference = torch.empty_like(coef)
    for index in np.ndindex(coef.shape):
        plus, minus = coef.detach().clone(), coef.detach().clone()
        plus[index] += epsilon
        minus[index] -= epsilon
        f_plus = screen._correction_objective(plus, features, offsets, targets, proposals, weights)
        f_minus = screen._correction_objective(minus, features, offsets, targets, proposals, weights)
        finite_difference[index] = (f_plus - f_minus) / (2 * epsilon)
    torch.testing.assert_close(coef.grad, finite_difference, rtol=2e-8, atol=2e-9)

    zero = torch.zeros_like(coef, requires_grad=True)
    offset_loss = screen._correction_objective(
        zero, features, offsets, targets, proposals, weights,
    )
    expected_offset_loss = risk._loss_from_validated(offsets, targets, weights)
    torch.testing.assert_close(offset_loss, expected_offset_loss, rtol=0, atol=0)
    direction = torch.tensor([[0.5, -1.0], [1.5, 0.25]], dtype=torch.float64)
    step = 1e-3
    upper = screen._correction_objective(
        step * direction, features, offsets, targets, proposals, weights,
    )
    lower = screen._correction_objective(
        -step * direction, features, offsets, targets, proposals, weights,
    )
    assert upper + lower - 2 * offset_loss > 0


def test_anchor_and_correction_fit_keep_weighted_moments_and_zero_offset_parity():
    features, scores, targets, proposals, weights = _fit_rows()
    anchor = screen.fit_anchor(scores, targets, proposals, weights, max_seconds=20)
    anchor_logits = screen.predict_anchor(anchor, scores, proposals)
    assert anchor_logits.shape == (len(scores),)
    assert anchor["coef"].shape == (2, 1)
    assert anchor["fit"]["gradient_inf_norm"] <= 1e-5
    assert anchor["fit"]["final_objective"] <= anchor["fit"]["initial_objective"]

    correction = screen.fit_correction(
        features, anchor_logits, targets, proposals, weights, max_seconds=20,
    )
    expected_mean = np.average(features, axis=0, weights=weights)
    expected_scale = np.sqrt(np.average((features - expected_mean) ** 2,
                                        axis=0, weights=weights))
    np.testing.assert_allclose(correction["mean"], expected_mean, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(correction["scale"], expected_scale, rtol=1e-14, atol=1e-14)
    assert correction["coef"].shape == (2, features.shape[1])
    assert correction["fit"]["gradient_inf_norm"] <= 1e-5
    np.testing.assert_array_equal(
        screen.predict_correction(
            {**correction, "coef": np.zeros_like(correction["coef"])},
            features, anchor_logits, proposals,
        ),
        anchor_logits,
    )


def test_fold_risks_use_exact_tie_mass_and_do_not_pool_fold_logits():
    ids, endpoints, sources, same = _complete_graph()
    folds = screen.make_folds(ids, endpoints, sources, same, production=False)
    targets = same.copy()
    proposals = np.zeros(len(ids), dtype=np.int8)
    logits = np.full(len(ids), np.nan, dtype=np.float64)
    for fold in folds:
        fold_index = fold["fold"]
        held_by_source = {}
        for source, group in fold["held_out_groups"]:
            held_by_source.setdefault(source, []).append(group)
        for source, held in held_by_source.items():
            order = {group: index for index, group in enumerate(sorted(held))}
            for row in fold["check_rows"][sources[fold["check_rows"]] == source]:
                proposals[row] = order[endpoints[row, 0]]
                is_error = targets[row] == 1
                value = (10 if is_error else -10) if fold_index == 0 else (-10 if is_error else 10)
                logits[row] = 100 * fold_index + value
    metrics = screen.aggregate_metrics(targets, proposals, folds, logits)
    for proposal in ("0", "1"):
        assert metrics[proposal]["status"] == "SUPPORTED"
        assert metrics[proposal]["risk_exact"]["0.25"] == "3/4"
        assert metrics[proposal]["risk_mass_exact"]["0.25"]["accepted"] == "6/1"
        pooled_rows = np.flatnonzero(np.isfinite(logits) & (proposals == int(proposal)))
        pooled_weights = np.concatenate([
            fold["check_weights"][np.isin(fold["check_rows"], pooled_rows)] for fold in folds
        ])
        pooled = screen._exact_risk(
            logits[pooled_rows], targets[pooled_rows], pooled_weights, Fraction(1, 4),
        )[0]
        assert pooled == Fraction(1, 2)
        assert pooled != Fraction(metrics[proposal]["risk_exact"]["0.25"])

    keep = np.ones(len(ids), dtype=bool)
    keep[folds[0]["check_rows"][proposals[folds[0]["check_rows"]] == 0]] = False
    deleted = screen.aggregate_metrics(targets, proposals, folds, logits, keep=keep)
    assert deleted["0"]["pair_count"] < metrics["0"]["pair_count"]
    assert deleted["0"]["status"] == "SUPPORTED"
    assert deleted["0"]["folds"]["0"]["status"] == "UNSUPPORTED"
    only_one_class = screen.aggregate_metrics(
        targets, proposals, folds, logits, keep=proposals == 1,
    )
    assert only_one_class["0"]["status"] == "UNSUPPORTED"
    assert only_one_class["1"]["status"] == "SUPPORTED"
    duplicated = [dict(fold) for fold in folds]
    duplicated[0]["check_rows"] = np.r_[folds[0]["check_rows"], folds[0]["check_rows"][0]]
    duplicated[0]["check_weights"] = np.r_[
        folds[0]["check_weights"], folds[0]["check_weights"][0],
    ]
    with pytest.raises(ValueError, match="valid and disjoint"):
        screen.aggregate_metrics(targets, proposals, duplicated, logits)


def test_weighted_mixed_tie_risk_uses_exact_fractional_boundary_mass():
    logits = np.asarray([0.0, 1.0, 1.0, 2.0])
    targets = np.asarray([0, 1, 0, 1], dtype=np.int8)
    proposals = np.zeros(4, dtype=np.int8)
    weights = np.asarray([3.0, 2.0, 4.0, 1.0])
    empty_rows = np.asarray([], dtype=np.int64)
    empty_weights = np.asarray([], dtype=np.float64)
    folds = [{
        "fold": fold,
        "train_rows": empty_rows,
        "check_rows": np.arange(4, dtype=np.int64) if fold == 0 else empty_rows,
        "train_weights": empty_weights,
        "check_weights": weights if fold == 0 else empty_weights,
        "held_out_groups": [],
        "counts": {},
    } for fold in range(4)]

    metrics = screen.aggregate_metrics(targets, proposals, folds, logits)
    assert metrics["0"]["risk_exact"] == {
        "0.25": "0/1", "0.5": "2/15", "0.75": "1/5",
    }
    assert metrics["0"]["folds"]["1"]["status"] == "UNSUPPORTED"
    assert metrics["1"]["status"] == "UNSUPPORTED"


def _gate_metrics(risks, *, bce=0.4, brier=0.2, status="SUPPORTED"):
    return {
        proposal: {
            "status": status, "bce": bce, "brier": brier,
            "risk_exact": {key: value for key, value in zip(("0.25", "0.5", "0.75"), risks)},
        }
        for proposal in ("0", "1")
    }


def test_gate_requires_r_nondegradation_and_a_strict_risk_point_per_class():
    base = {
        "S": _gate_metrics(("3/4", "3/4", "3/4"), bce=0.5, brier=0.3),
        "C": _gate_metrics(("2/3", "2/3", "2/3"), bce=0.45, brier=0.25),
        "G": _gate_metrics(("1/2", "1/2", "1/2"), bce=0.42, brier=0.22),
        "R": _gate_metrics(("1/2", "1/2", "1/2"), bce=0.4, brier=0.2),
    }
    # R is tied with G at every risk point, so it lacks a strict improvement.
    assert screen.assess_screen(base) == "NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN"
    base["R"] = _gate_metrics(("1/3", "1/2", "1/2"), bce=0.4, brier=0.2)
    assert screen.assess_screen(base) == "INTERNAL_DEVELOPMENT_SCREEN_PASSED"
    base["R"]["1"]["risk_exact"]["0.75"] = "2/3"
    assert screen.assess_screen(base) == "NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN"
    base["R"]["1"]["risk_exact"]["0.75"] = "1/2"
    base["C"]["0"]["status"] = "UNSUPPORTED"
    assert screen.assess_screen(base) == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("defect", "comparator", "proposal"),
    [("risk", arm, proposal) for arm in ("S", "C") for proposal in ("0", "1")]
    + [(metric, "G", proposal) for metric in ("bce", "brier") for proposal in ("0", "1")],
)
def test_gate_rejects_one_class_single_comparator_or_probability_score_regression(
        defect, comparator, proposal):
    metrics = {
        "S": _gate_metrics(("3/4", "3/4", "3/4"), bce=0.5, brier=0.3),
        "C": _gate_metrics(("2/3", "2/3", "2/3"), bce=0.45, brier=0.25),
        "G": _gate_metrics(("1/2", "1/2", "1/2"), bce=0.42, brier=0.22),
        "R": _gate_metrics(("1/3", "1/3", "1/3"), bce=0.4, brier=0.2),
    }
    if defect == "risk":
        metrics[comparator][proposal]["risk_exact"]["0.25"] = "1/4"
    elif defect == "bce":
        metrics["R"][proposal]["bce"] = 0.6
    else:
        metrics["R"][proposal]["brier"] = 0.4
    assert screen.assess_screen(metrics) == "NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN"


def test_fit_refuses_unsupported_cells_and_deadlines_as_inconclusive():
    features, scores, targets, proposals, weights = _fit_rows()
    with pytest.raises(ValueError, match="both error outcomes"):
        screen.fit_anchor(scores, np.zeros_like(targets), proposals, weights)
    with pytest.raises(screen.OptimizationInconclusive, match="max_seconds"):
        screen.fit_anchor(scores, targets, proposals, weights, max_seconds=1e-12)
    with pytest.raises(screen.OptimizationInconclusive, match="max_seconds"):
        screen.fit_correction(features, np.zeros(len(features)), targets, proposals,
                              weights, max_seconds=1e-12)
