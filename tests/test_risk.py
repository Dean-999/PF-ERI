import math
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pferi.risk import (
    ProposalRiskHead,
    fit_constant_risks,
    fit_risk_head,
    fit_standardizer,
    global_risk_pair_features,
    load_risk_learning_data,
    risk_l2_penalty,
    risk_loss,
    risk_metrics,
    risk_at_coverage,
    transform_features,
)


def test_standardizer_uses_weighted_fit_population_only_and_keeps_constants():
    features = np.array([[0.0, 4.0], [2.0, 4.0], [100.0, 4.0]])
    weights = np.array([1.0, 3.0, 9.0])
    roles = ["FIT", "FIT", "TUNE"]

    state = fit_standardizer(features, weights, roles)
    np.testing.assert_allclose(state["mean"], [1.5, 4.0])
    np.testing.assert_allclose(state["scale"], [math.sqrt(0.75), 1.0])
    transformed = transform_features(features, state)
    assert transformed.dtype == np.float64
    np.testing.assert_allclose(transformed[:2, 0], [-1.5 / math.sqrt(0.75), 0.5 / math.sqrt(0.75)])
    np.testing.assert_array_equal(transformed[:, 1], 0.0)

    changed_tune = features.copy()
    changed_tune[2] = [-1e100, 8.0]
    same = fit_standardizer(changed_tune, weights, roles)
    np.testing.assert_array_equal(same["mean"], state["mean"])
    np.testing.assert_array_equal(same["scale"], state["scale"])


def test_constant_risks_are_weighted_fit_priors_and_unsupported_is_none():
    risks = fit_constant_risks(
        np.array([0, 1, 1]), np.array([0, 0, 1]), np.array([1.0, 3.0, 9.0]),
        ["FIT", "FIT", "TUNE"],
    )
    assert risks == {"0": 0.75, "1": None}
    endpoints = fit_constant_risks(
        np.array([0, 1]), np.array([0, 1]), np.ones(2), ["FIT", "FIT"],
    )
    assert endpoints == {"0": 0.0, "1": 1.0}


def test_head_routes_only_the_proposed_logit_and_l2_excludes_biases():
    head = ProposalRiskHead(1)
    layer = head.network
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0], [-1.0]], dtype=torch.float64))
        layer.bias.copy_(torch.tensor([0.0, 1.0], dtype=torch.float64))
    features = torch.tensor([[2.0], [2.0]], dtype=torch.float64)
    proposals = torch.tensor([0, 1], dtype=torch.int64)
    torch.testing.assert_close(head(features, proposals), torch.tensor([2.0, -1.0], dtype=torch.float64))

    penalty = risk_l2_penalty(head, 0.2)
    torch.testing.assert_close(penalty, torch.tensor(0.2, dtype=torch.float64))
    penalty.backward()
    torch.testing.assert_close(layer.weight.grad, 0.2 * layer.weight)
    assert layer.bias.grad is None

    shallow = ProposalRiskHead(3, 2)
    assert isinstance(shallow.network, torch.nn.Sequential)
    assert [type(layer) for layer in shallow.network] == [torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear]
    assert all(parameter.dtype == torch.float64 and parameter.device.type == "cpu"
               for parameter in shallow.parameters())


def test_weighted_bce_value_and_gradient_match_analytic_case():
    logits = torch.tensor([0.0, math.log(3.0)], dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([1.0, 0.0], dtype=torch.float64)
    weights = torch.tensor([1.0, 3.0], dtype=torch.float64)

    loss = risk_loss(logits, targets, weights)
    torch.testing.assert_close(loss, torch.tensor((math.log(2) + 3 * math.log(4)) / 4,
                                                   dtype=torch.float64))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([-0.125, 0.5625], dtype=torch.float64))


def test_weighted_bce_is_stable_at_extreme_finite_logits():
    loss = risk_loss(
        torch.tensor([-1000.0, 1000.0], dtype=torch.float64),
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    assert loss.item() == 1000.0


@pytest.mark.parametrize("magnitude", [1e308, np.finfo(np.float64).max])
def test_weighted_bce_normalizes_before_a_representable_large_mean(magnitude):
    logits = torch.tensor([-magnitude, -magnitude], dtype=torch.float64, requires_grad=True)
    targets = torch.ones(2, dtype=torch.float64)
    weights = torch.full((2,), 1e308, dtype=torch.float64)
    loss = risk_loss(logits, targets, weights)
    assert loss.item() == magnitude
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.full((2,), -0.5, dtype=torch.float64))


def test_metrics_accept_endpoint_constant_logits_and_show_contradictions():
    endpoint = risk_metrics(
        np.array([-np.inf, np.inf]), np.array([0, 1]), np.array([0, 1]), np.ones(2),
    )
    assert endpoint["0"]["bce"] == endpoint["1"]["bce"] == 0.0
    assert endpoint["0"]["brier"] == endpoint["1"]["brier"] == 0.0

    contradicted = risk_metrics(
        np.array([np.inf, -np.inf]), np.array([0, 1]), np.array([0, 1]), np.ones(2),
    )
    assert math.isinf(contradicted["0"]["bce"])
    assert math.isinf(contradicted["1"]["bce"])
    assert contradicted["0"]["brier"] == contradicted["1"]["brier"] == 1.0


def test_metrics_group_exact_tied_logits_and_are_order_and_weight_scale_invariant():
    logits = np.array([50.0, 50.0, 100.0, 101.0])
    targets = np.array([1, 0, 0, 1])
    proposals = np.zeros(4, dtype=np.int8)
    weights = np.array([1.0, 3.0, 2.0, 4.0])
    metrics = risk_metrics(logits, targets, proposals, weights)
    curve = metrics["0"]["curve"]
    assert len(curve) == 4
    assert curve[0] == {"coverage": 0.0, "risk": None,
                        "accepted_pair_count": 0, "accepted_weight": 0.0}
    assert curve[1]["accepted_pair_count"] == 2
    assert curve[1]["accepted_weight"] == 4.0
    assert curve[1]["risk"] == 0.25
    assert curve[2]["accepted_pair_count"] == 3
    assert curve[3]["accepted_pair_count"] == 4
    assert metrics["1"]["status"] == "UNSUPPORTED"
    assert metrics["1"]["bce"] is metrics["1"]["brier"] is None
    assert len(metrics["1"]["curve"]) == 1

    order = np.array([3, 1, 0, 2])
    permuted = risk_metrics(logits[order], targets[order], proposals[order], weights[order])
    scaled = risk_metrics(logits, targets, proposals, weights * 17)
    assert permuted == metrics
    assert scaled["0"]["bce"] == pytest.approx(metrics["0"]["bce"])
    assert scaled["0"]["brier"] == pytest.approx(metrics["0"]["brier"])
    for old, new in zip(curve, scaled["0"]["curve"]):
        assert new["coverage"] == pytest.approx(old["coverage"])
        assert new["risk"] == old["risk"]
        assert new["accepted_weight"] == pytest.approx(old["accepted_weight"] * 17)


def test_metrics_report_both_proposal_classes_unsupported_for_empty_input():
    metrics = risk_metrics(np.array([]), np.array([], dtype=int), np.array([], dtype=int), np.array([]))
    assert metrics["0"]["status"] == metrics["1"]["status"] == "UNSUPPORTED"
    assert metrics["0"]["curve"] == metrics["1"]["curve"]

    one_error_state = risk_metrics(
        np.array([-1.0, 1.0]), np.array([0, 0]), np.array([1, 1]), np.array([1.0, 2.0]),
    )["1"]
    assert one_error_state["status"] == "SUPPORTED"
    assert one_error_state["pair_count"] == 2 and one_error_state["weight_sum"] == 3.0
    assert one_error_state["error_count"] == 0 and one_error_state["error_weight"] == 0.0


@pytest.mark.parametrize("optimizer,hidden_dimension", [("adam", None), ("adam", 16), ("lbfgs", None)])
def test_fit_is_deterministic_fit_only_improves_synthetic_loss_and_restores_rng(optimizer, hidden_dimension):
    rng = np.random.default_rng(11)
    fit_features = rng.normal(size=(80, 3))
    fit_targets = (fit_features[:, 0] > 0).astype(np.int8)
    fit_proposals = np.arange(len(fit_features), dtype=np.int8) % 2
    features = np.vstack((fit_features, [[-2.0, 1.0, 0.0], [3.0, -1.0, 2.0]]))
    targets = np.r_[fit_targets, [0, 1]]
    proposals = np.r_[fit_proposals, [1, 0]]
    weights = np.ones(len(features), dtype=np.float64)
    roles = ["FIT"] * len(fit_features) + ["TUNE", "TUNE"]
    options = dict(hidden_dimension=hidden_dimension, steps=120,
                   learning_rate=1.0 if optimizer == "lbfgs" else 0.03,
                   l2=0.0001, seed=19, max_seconds=20, optimizer=optimizer)

    rng_before = torch.get_rng_state().clone()
    first = fit_risk_head(features, targets, proposals, weights, roles, **options)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert first["final_loss"] < first["initial_loss"]
    assert first["optimizer_iterations"] <= options["steps"]
    assert first["objective_evaluations"] == first["optimizer_evaluations"] + 2
    if optimizer == "lbfgs":
        assert first["optimizer_evaluations"] <= 5 * options["steps"]
        assert first["final_gradient_inf_norm"] < 1e-5

    features[-2:] = [[1e120, -1e120, 4.0], [-1e120, 1e120, -4.0]]
    targets[-2:] = [1, 0]
    proposals[-2:] = [0, 1]
    weights[-2:] = [1e100, 1e-100]
    second = fit_risk_head(features, targets, proposals, weights, roles, **options)
    np.testing.assert_array_equal(first["standardizer"]["mean"], second["standardizer"]["mean"])
    np.testing.assert_array_equal(first["standardizer"]["scale"], second["standardizer"]["scale"])
    for name, parameter in first["model"].state_dict().items():
        torch.testing.assert_close(parameter, second["model"].state_dict()[name], rtol=0, atol=0)


def test_fit_rejects_missing_proposal_support_and_invalid_external_tensors():
    features = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="both proposal"):
        fit_risk_head(features, np.array([0, 1]), np.array([1, 1]), np.ones(2), ["FIT", "FIT"],
                      hidden_dimension=None, steps=1, learning_rate=0.1,
                      l2=0.0, seed=1, max_seconds=1.0)
    with pytest.raises(ValueError, match="integer or boolean"):
        ProposalRiskHead(1)(torch.zeros((2, 1), dtype=torch.float64), torch.tensor([0.0, 1.0]))


def test_fit_deadline_failure_is_visible():
    with pytest.raises(TimeoutError, match="max_seconds"):
        fit_risk_head(
            np.array([[0.0], [1.0]]), np.array([0, 1]), np.array([0, 1]), np.ones(2),
            ["FIT", "FIT"], hidden_dimension=None, steps=1, learning_rate=0.1,
            l2=0.0, seed=1, max_seconds=1e-300,
        )


def test_decimal_constant_coordinate_keeps_unit_scale_with_unequal_weights():
    features = np.full((5, 1), 0.1)
    weights = np.array([1.0, 1e-16, 1e-16, 1e-16, 1e-16])
    state = fit_standardizer(features, weights, ["FIT"] * 5)
    np.testing.assert_array_equal(state["mean"], [0.1])
    np.testing.assert_array_equal(state["scale"], [1.0])
    np.testing.assert_array_equal(transform_features(features, state), np.zeros((5, 1)))


def test_standardizer_preserves_tiny_weights_with_representable_moments():
    maximum = np.finfo(np.float64).max
    smallest = np.nextafter(0.0, 1.0)
    state = fit_standardizer(np.array([[0.0], [maximum]]),
                             np.array([maximum, smallest]), ["FIT", "FIT"])
    assert state["mean"][0] == smallest
    expected_scale = math.sqrt(maximum) * math.sqrt(smallest)
    assert state["scale"][0] == pytest.approx(expected_scale, rel=1e-14)


def test_standardizer_scales_centered_differences_before_they_overflow():
    maximum = np.finfo(np.float64).max
    state = fit_standardizer(np.array([[maximum], [-maximum]]),
                             np.array([3.0, 1.0]), ["FIT", "FIT"])
    assert state["mean"][0] == pytest.approx(maximum / 2, rel=1e-14)
    assert state["scale"][0] == pytest.approx(maximum * (math.sqrt(3) / 2), rel=1e-14)


def test_global_pair_features_are_swap_invariant_and_keep_exact_cosine():
    from pferi.matcher import normalize_common_matcher_features

    raw = np.zeros((2, 2152), dtype=np.float32)
    raw[0, :2], raw[1, :2] = [2.0, 1.0], [-1.0, 3.0]
    quality = np.array([[5.0, 2.0, 0.1, 10.0, 20.0], [7.0, 4.0, 0.2, 30.0, 15.0]])
    features = global_risk_pair_features(raw, quality)
    assert features.shape == (4315,)
    np.testing.assert_array_equal(features, global_risk_pair_features(raw[::-1], quality[::-1]))
    unit, score = normalize_common_matcher_features(raw)
    np.testing.assert_array_equal(features[:2152], unit.mean(axis=0))
    np.testing.assert_array_equal(features[2152:4304], np.abs(unit[0] - unit[1]))
    assert features[4304] == score
    np.testing.assert_array_equal(features[4305:4310], quality.mean(axis=0))
    np.testing.assert_array_equal(features[4310:], np.abs(quality[0] - quality[1]))
    quality[0, 2] = np.nan
    with pytest.raises(ValueError, match="quality"):
        global_risk_pair_features(raw, quality)


def _saved_learning_data(tmp_path, monkeypatch):
    from pferi import risk_preparation as preparation
    from test_risk_preparation import _extract, _plan

    _, _, _, _, markers, _, _, _ = _plan(tmp_path, monkeypatch)
    scores, _, _, _ = _extract(tmp_path, markers)
    preparation.prepare_risk_targets(scores, tmp_path / "targets")
    monkeypatch.setattr(preparation, "_crop_image", lambda *_: pytest.fail("learning decoded an image"))
    return scores, tmp_path / "targets"


def test_saved_data_loader_binds_features_targets_and_uses_no_model_or_decode(tmp_path, monkeypatch):
    scores, targets = _saved_learning_data(tmp_path, monkeypatch)
    data = load_risk_learning_data(scores, targets, feature_kind="global")
    score_data = load_risk_learning_data(scores, targets, feature_kind="score")
    assert data["features"].shape == (6, 4315)
    assert score_data["features"].shape == (6, 1)
    np.testing.assert_array_equal(data["features"][:, 4304], score_data["features"][:, 0])
    assert data["training_run_admitted"] is False
    assert data["producer_kind"] == "SYNTHETIC_TEST"
    assert data["scientific_scope"] == "GLOBAL_DIAGNOSTIC_ONLY_NOT_PRIMARY_SPATIAL_COMPARATOR"
    np.testing.assert_array_equal(data["targets"], [0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(data["roles"], ["FIT"] * 3 + ["TUNE"] * 3)
    assert len(data["endpoint_groups"]) == 6
    assert data["pair_ids"][0] == "fit_a"


def test_learning_loader_refuses_changed_target_artifact(tmp_path, monkeypatch):
    scores, targets = _saved_learning_data(tmp_path, monkeypatch)
    path = targets / "targets.json"
    target = json.loads(path.read_text())
    target["pairs"][0]["error_target"] = 1
    path.write_text(json.dumps(target))
    with pytest.raises(ValueError, match="artifact changed"):
        load_risk_learning_data(scores, targets, feature_kind="global")


def test_learning_loader_requires_the_recorded_threshold_even_with_rehashed_output(tmp_path, monkeypatch):
    from pferi import risk_preparation as preparation
    from pferi.data.core import sha256_file

    scores, targets = _saved_learning_data(tmp_path, monkeypatch)
    path = targets / "targets.json"
    target = json.loads(path.read_text())
    target["threshold"] = 0.5
    path.write_text(json.dumps(target))
    run = json.loads((targets / "run.json").read_text())
    run["artifacts_sha256"]["targets.json"] = sha256_file(path)
    (targets / "run.json").write_text(json.dumps(run))
    preparation._save_report(targets, run)
    with pytest.raises(ValueError, match="threshold"):
        load_risk_learning_data(scores, targets, feature_kind="global")


@pytest.mark.parametrize("function", [fit_standardizer, fit_risk_head])
def test_learning_rejects_non_development_roles(function):
    args = (np.array([[1.0], [2.0]]), np.ones(2), ["FIT", "CAL"])
    kwargs = {}
    if function is fit_risk_head:
        args = (args[0], np.array([0, 1]), np.array([0, 1]), args[1], args[2])
        kwargs = dict(hidden_dimension=None, steps=1, learning_rate=0.1,
                      l2=0.0, seed=1, max_seconds=1.0)
    with pytest.raises(ValueError, match="FIT or TUNE"):
        function(*args, **kwargs)


def test_lower_bce_can_still_lose_every_positive_low_risk_curve_point():
    # Two equally likely inputs have true error probabilities 0.4 and 0.6.
    targets = np.array([0, 1, 0, 1])
    weights = np.array([0.3, 0.2, 0.2, 0.3])
    proposals = np.zeros(4, dtype=int)
    good_probabilities = np.array([0.1, 0.1, 0.9, 0.9])
    bad_probabilities = np.array([0.59, 0.59, 0.41, 0.41])
    good = risk_metrics(np.log(good_probabilities / (1 - good_probabilities)),
                        targets, proposals, weights)["0"]
    bad = risk_metrics(np.log(bad_probabilities / (1 - bad_probabilities)),
                       targets, proposals, weights)["0"]
    assert bad["bce"] < good["bce"]
    assert any(point["risk"] <= 0.45 for point in good["curve"][1:])
    assert all(point["risk"] > 0.45 for point in bad["curve"][1:])


@pytest.mark.parametrize("problem", ["quality", "quality_method", "dependency"])
def test_learning_loader_stops_unsupported_quality_or_cross_role_dependency(tmp_path, monkeypatch, problem):
    from pferi import risk_preparation as preparation

    scores, targets = _saved_learning_data(tmp_path, monkeypatch)
    read_json = preparation._read_json

    def read_boundary(path):
        value = read_json(path)
        if problem == "quality" and path == scores / "image_metadata.json":
            value["images"][0]["quality"]["status"] = "UNMEASURABLE"
        elif problem == "quality_method" and path == scores / "image_metadata.json":
            value["images"][0]["quality"]["method_version"] = "different_quality_method"
        elif problem == "dependency" and path == scores / "plan.json":
            value["images"]["tune_a1"]["group_id"] = value["images"]["fit_a1"]["group_id"]
        return value

    monkeypatch.setattr(preparation, "_read_json", read_boundary)
    with pytest.raises(ValueError, match="measured native quality|dependencies cross"):
        load_risk_learning_data(scores, targets, feature_kind="global")


def test_common_coverage_interpolates_error_mass_with_independent_boundary_acceptance():
    curve = risk_metrics(np.array([0.0, 1.0]), np.array([0, 1]),
                         np.zeros(2, dtype=int), np.ones(2))["0"]["curve"]
    assert risk_at_coverage(curve, 0.25) == 0.0
    assert risk_at_coverage(curve, 0.75) == pytest.approx(1 / 3)
    assert risk_at_coverage(curve, 1.0) == 0.5
    tied = risk_metrics(np.zeros(2), np.array([0, 1]),
                        np.zeros(2, dtype=int), np.ones(2))["0"]["curve"]
    assert [risk_at_coverage(tied, value) for value in (0.25, 0.5, 0.75)] == [0.5] * 3


def test_common_coverage_refuses_undefined_or_unsupported_requests():
    unsupported = [{"coverage": 0.0, "risk": None}]
    with pytest.raises(ValueError, match="curve"):
        risk_at_coverage(unsupported, 0.5)
    with pytest.raises(ValueError, match="coverage"):
        risk_at_coverage([*unsupported, {"coverage": 1.0, "risk": 0.5}], 0.0)
