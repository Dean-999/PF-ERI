from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from pferi import q6_heads as q6
from pferi import q2_gate


def test_make_folds_is_seeded_balanced_and_keeps_identity_groups_intact():
    groups = [[f"I{i:03d}", f"I{i + 1:03d}"] for i in range(0, 146, 2)]

    folds = q6.make_folds(groups, seed=19)
    repeated = q6.make_folds(groups, seed=19)

    assert folds == repeated
    assert len(folds) == 5
    assert sorted(map(len, folds)) == [28, 28, 30, 30, 30]
    assert set().union(*(set(fold) for fold in folds)) == {identity for group in groups for identity in group}
    owner = {identity: index for index, fold in enumerate(folds) for identity in fold}
    assert all(len({owner[identity] for identity in group}) == 1 for group in groups)


def test_equal_recall_fmr_accepts_a_fraction_of_a_tied_boundary_with_weights():
    scores = np.array([0.9, 0.8, 0.8, 0.2])
    positive = np.array([True, True, False, False])
    weights = np.array([2.0, 2.0, 3.0, 1.0])

    fmr = q6.equal_recall_fmr(scores, positive, weights, target=0.75)

    assert fmr == pytest.approx(0.375)


@pytest.mark.parametrize(
    ("fmr_ci", "auc_ci", "recall_delta", "expected"),
    [
        ([-0.12, -0.01], [0.01, 0.10], 0.02, "ADOPTED"),
        ([-0.12, -0.01], [0.01, 0.10], -0.01, "RANKING_ONLY"),
        ([-0.12, -0.01], [0.01, 0.10], 0.0, "ADOPTED"),
        ([-0.12, 0.0], [0.01, 0.10], 0.02, "INCONCLUSIVE"),
        ([-0.12, -0.01], [0.0, 0.10], 0.02, "INCONCLUSIVE"),
        (None, [0.01, 0.10], 0.02, "INCONCLUSIVE"),
    ],
)
def test_primary_decision_uses_strict_paired_interval_and_recall_rules(fmr_ci, auc_ci, recall_delta, expected):
    assert q6.primary_decision(fmr_ci, auc_ci, recall_delta) == expected


def test_choose_secondary_requires_auc_and_more_than_one_se_gain_then_respects_priority():
    methods = q6.CHALLENGERS
    mean_fmr = {method: 0.19 for method in methods}
    mean_fmr.update({"q4": 0.20, "residual": 0.15, "foreground": 0.10})
    mean_auc = {method: 0.71 for method in methods}
    mean_auc.update({"q4": 0.70, "blend": 0.69})
    paired_se = {(method, "q4"): 0.02 for method in methods}
    paired_se.update({("residual", "foreground"): 0.06, ("foreground", "residual"): 0.06})

    selected = q6.choose_secondary(mean_fmr, mean_auc, paired_se, set(methods))

    # Blend fails AUC and all other challengers fail the strict one-SE false-merge rule.
    # Residual and foreground pass; foreground's 0.05 gain over residual is within one paired SE.
    assert selected == "residual"


def test_choose_secondary_returns_q4_when_no_challenger_passes():
    methods = q6.CHALLENGERS
    mean_fmr = {"q4": 0.25, **{method: 0.125 for method in methods}}
    mean_auc = {"q4": 0.70, **{method: 0.70 for method in methods}}
    paired_se = {(method, "q4"): 0.125 for method in methods}

    assert q6.choose_secondary(mean_fmr, mean_auc, paired_se, set(methods)) == "q4"


def test_nested_auc_equality_priority_boundary_and_channel_coverage():
    fmr = {"q4": 0.5, "residual": 0.25, "dino": 0.125}
    auc = dict.fromkeys(fmr, 0.75)
    se = {("residual", "q4"): 0.125, ("dino", "q4"): 0.125, ("residual", "dino"): 0.125}
    assert q6.choose_secondary(fmr, auc, se, {"residual", "dino"}) == "residual"
    assert q6.choose_secondary(fmr, auc, se, {"dino"}) == "dino"


def _same_flank_table():
    same = np.array([True, True, True, True, False, False, False, False])
    identity_a = np.array(["a", "b", "c", "d", "a", "a", "b", "c"])
    identity_b = np.array(["a", "b", "c", "d", "b", "c", "d", "d"])
    return q2_gate.PairTable(
        pair_id=np.array([f"p{i}" for i in range(len(same))]),
        same=same,
        score=np.array([0.9, 0.8, 0.7, 0.1, 0.3, 0.2, 0.1, 0.4]),
        stratum=np.repeat("SAME_FLANK", len(same)),
        identity_a=identity_a,
        identity_b=identity_b,
        category=np.zeros(len(same), dtype=int),
        weaker_flank=np.ones(len(same)),
        weaker_sharpness=np.full(len(same), np.nan),
    )


def test_fold_estimates_share_identity_bootstrap_draws_for_aliases():
    table = _same_flank_table()
    raw = np.array([0.9, 0.8, 0.7, 0.1, 0.3, 0.2, 0.1, 0.4])
    scores = {
        "raw": raw,
        "q4": np.array([0.9, 0.6, 0.8, 0.2, 0.7, 0.1, 0.4, 0.3]),
        "alias": raw.copy(),
    }

    estimates, rules = q6.fold_estimates(table, scores, ["a", "b", "c", "d"], seed=5, replicates=80)

    assert estimates["alias", "q4"].shape == (81, 4)
    alias_vs_raw = estimates["alias", "raw"]
    assert np.isfinite(alias_vs_raw).any()
    np.testing.assert_allclose(alias_vs_raw[np.isfinite(alias_vs_raw)], 0.0)
    np.testing.assert_allclose(estimates["alias", "q4"], estimates["raw", "q4"], equal_nan=True)
    assert np.isnan(estimates["raw", "raw"][:, 2:]).all()
    assert np.isnan(rules["raw"]["threshold"])


def test_fold_estimates_compares_channels_on_the_candidate_common_pair_support():
    table = _same_flank_table()
    raw = np.array([0.9, 0.8, 0.7, 0.1, 0.3, 0.2, 0.1, 0.4])
    candidate = raw.copy()
    candidate[[1, 5]] = np.nan
    scores = {
        "candidate": candidate,
        "q4": np.array([0.9, 0.6, 0.8, 0.2, 0.7, 0.1, 0.4, 0.3]),
        "raw": raw,
    }

    estimates, _ = q6.fold_estimates(table, scores, ["a", "b", "c", "d"], seed=11, replicates=80)

    delta = estimates["candidate", "raw"]
    assert np.isfinite(delta).any()
    np.testing.assert_allclose(delta[np.isfinite(delta)], 0.0)


@pytest.mark.parametrize("holdout_location", ["image", "pair"])
def test_run_rejects_holdout_inputs_before_scoring(monkeypatch, holdout_location):
    if holdout_location == "image":
        images = {"held-image": {"identity": "held-id", "role": "HOLDOUT"}}
        pairs = []
    else:
        images = {
            "a": {"identity": "fit-a", "role": "FIT"},
            "b": {"identity": "fit-b", "role": "FIT"},
        }
        pairs = [{"pair_id": "held-pair", "role": "HOLDOUT"}]

    def scoring_must_not_start(*args, **kwargs):
        pytest.fail("Q6 started scoring before refusing HOLDOUT input")

    monkeypatch.setattr(q6, "score_methods", scoring_must_not_start)
    data = ({"images": images}, {}, {}, pairs, None)

    with pytest.raises(ValueError, match="HOLDOUT"):
        q6.run(data, [], {}, {}, rotations=1)


def test_residual_adapter_starts_as_identity_and_fit_standardization_ignores_test_pairs():
    raw = np.array([[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]], dtype=np.float32)
    a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    b = np.zeros((3, 2), dtype=np.float32)

    embedded = q6._residual_embedding(raw, a, b)
    standardized = q6._standardize(np.array([1.0, 3.0, 11.0]), np.array([True, True, False]))

    np.testing.assert_allclose(embedded, raw, atol=1e-6)
    np.testing.assert_allclose(standardized, [-1.0, 1.0, 9.0])


def test_score_standardization_preserves_unknown_when_fit_support_is_absent_or_constant():
    values = np.array([0.2, 0.2, 0.6])

    no_fit = q6._standardize(values, np.array([False, False, False]))
    constant_fit = q6._standardize(values, np.array([True, True, False]))

    assert np.isnan(no_fit).all()
    assert np.isnan(constant_fit).all()


def test_multi_similarity_loss_uses_same_side_mined_pairs_and_expected_softplus_formula():
    torch = pytest.importorskip("torch")
    embeddings = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.6, 0.8],
        [0.8, 0.6],
        [1.0, 0.0],
    ])

    loss = q6._multi_similarity_loss(embeddings, ["A", "A", "B", "B", "B"],
                                     ["LEFT", "LEFT", "LEFT", "LEFT", "RIGHT"])
    one_anchor = np.logaddexp(0.0, 1.0) / 2.0 + np.logaddexp.reduce([0.0, 5.0, 15.0]) / 50.0
    expected = 2.0 * one_anchor / 5.0

    assert float(loss) == pytest.approx(expected, rel=1e-6)


def _side_record(side):
    return {"side_probabilities": {name: float(name == side) for name in q6.q4.SIDE_CLASSES}}


def _s_norm_table(category):
    return q2_gate.PairTable(
        pair_id=np.array(["p0"]), same=np.array([False]), score=np.array([0.4]),
        stratum=np.array(["synthetic"]), identity_a=np.array(["a"]), identity_b=np.array(["b"]),
        category=np.array([category]), weaker_flank=np.ones(1), weaker_sharpness=np.full(1, np.nan),
    )


def test_s_norm_uses_partner_side_cohort_and_leaves_non_same_flank_scores_unchanged():
    q4_scores = np.array([0.0, 0.4])
    endpoints = np.array([0]), np.array([1])
    records = {"a": _side_record("LEFT"), "b": _side_record("LEFT")}
    pairs = [{"pair_id": "p0", "image_a": "a", "image_b": "b"}]
    cohort = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0],
                       [0.0, 1.0], [0.0, -1.0], [1.0, 0.0]])
    args = (q4_scores[:1], np.array([[1.0, 0.0], [0.0, 1.0]]), *endpoints,
            pairs, _s_norm_table(0), records,
            np.array(["i1", "i2", "i3", "i4", "i5", "i6"]),
            np.array(["LEFT", "LEFT", "LEFT", "RIGHT", "RIGHT", "RIGHT"]), cohort)

    same_flank = q6._s_norm(*args, seed=7, ordinary_scores=[0.4])
    outside_same_flank = q6._s_norm(*args[:5], _s_norm_table(1), *args[6:], seed=7, ordinary_scores=[0.4])

    assert same_flank[0] == pytest.approx(-1.0 / (2.0 * np.sqrt(2.0)))
    np.testing.assert_array_equal(outside_same_flank, [0.4])


def test_s_norm_rejects_zero_variance_cohort_and_missing_channels_stay_unknown():
    channel = q6._pair_values({"p0": 0.2}, [{"pair_id": "p0"}, {"pair_id": "p1"}], "foreground")
    assert channel[0] == pytest.approx(0.2)
    assert np.isnan(channel[1])

    pairs = [{"pair_id": "p0", "image_a": "a", "image_b": "b"}]
    records = {"a": _side_record("LEFT"), "b": _side_record("LEFT")}
    with pytest.raises(ValueError, match="S-norm cohort variance is zero"):
        q6._s_norm(np.array([0.5]), np.array([[1.0, 0.0], [0.0, 1.0]]),
                   np.array([0]), np.array([1]), pairs, _s_norm_table(0), records,
                   np.array(["i1", "i2"]),
                   np.array(["LEFT", "LEFT"]), np.array([[1.0, 0.0], [1.0, 0.0]]), seed=1, ordinary_scores=[0.5])


def test_production_step_zero_parity_and_fit_only_cohort(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(q6.q4, "FEATURE_DIM", 8)
    monkeypatch.setattr(q6.q4, "OUTPUT_DIM", 3)
    monkeypatch.setattr(q6.q5, "EPOCHS", 1)
    rng = np.random.default_rng(29)
    training = ["a", "b", "c", "d"]
    images, features, records = {}, {}, {}
    for identity in [*training, "e", "f"]:
        for frame in range(3):
            image = identity + str(frame)
            images[image] = {"identity": identity, "role": "FIT" if identity in training else "TUNE"}
            vector = rng.standard_normal(8).astype(np.float32)
            features[image] = vector / np.linalg.norm(vector)
            records[image] = {**_side_record("LEFT"), "flank_yes_probability": 1.}

    def score(include_extra, corrupt=False):
        members = [i for i in images if include_extra or images[i]["identity"] != "f"]
        pairs = []
        for left, right in combinations(members, 2):
            first, second = images[left], images[right]
            if first["role"] != second["role"]:
                continue
            pairs.append({"pair_id": left + right, "image_a": left, "image_b": right, "role": first["role"],
                          "identity_a": first["identity"], "identity_b": second["identity"], "stratum": "test",
                          "pair_class": "SAME_IDENTITY" if first["identity"] == second["identity"] else "DIFFERENT_IDENTITY",
                          "score": float(features[left] @ features[right])})
        evidence = {i: (np.asarray([records[i]["side_probabilities"][s] for s in q6.q4.SIDE_CLASSES]), 1.)
                    for i in members}
        table = q2_gate.pair_table(pairs, evidence, dict.fromkeys(members), source="synthetic")
        if corrupt:
            table.score[0] += 0.1
        channel = dict(zip(table.pair_id, table.score))
        scores = q6.score_methods({"images": {i: images[i] for i in members}}, features, records, training,
                                  pairs, table, channel, channel, seed=7)
        return scores["s_norm"][table.pair_id == "e0e1"].item()

    with pytest.raises(ValueError, match="differs from cached raw"):
        score(include_extra=False, corrupt=True)
    # Adding an evaluation identity and its pairs must not change the cohort for e0-e1.
    assert score(include_extra=True) == pytest.approx(score(include_extra=False), abs=1e-6)
