from __future__ import annotations

from collections import Counter
from math import exp, sqrt

import numpy as np
import pytest

from pferi import p1_check, q2_gate, q3_gate, q6_heads as q6, q8_bonus as q8, side_estimator


def _record(side, flank=1.0):
    probabilities = dict.fromkeys(side_estimator.SIDE_CLASSES, 0.0)
    probabilities[side] = 1.0
    return {"side_probabilities": probabilities, "flank_yes_probability": flank}


def _table(same, categories, scores):
    size = len(same)
    return q2_gate.PairTable(
        pair_id=np.array([f"p{i}" for i in range(size)]),
        same=np.asarray(same, dtype=bool),
        score=np.asarray(scores, dtype=float),
        stratum=np.repeat("main", size),
        identity_a=np.array([f"a{i}" for i in range(size)]),
        identity_b=np.array([f"b{i}" for i in range(size)]),
        category=np.asarray(categories, dtype=int),
        weaker_flank=np.ones(size),
        weaker_sharpness=np.full(size, np.nan),
    )


def test_expansion_draws_one_pair_per_stranger_dyad_cell_and_skips_main_duplicate_without_redraw():
    plan_images, records, features = {}, {}, {}
    for identity in ("A", "B", "C", "outside"):
        for side in ("LEFT", "RIGHT"):
            image = f"{identity}_{side[0]}"
            plan_images[image] = {"identity": identity, "role": "FIT"}
            records[image] = _record(side)
            features[image] = np.array([1.0, 0.0], dtype=np.float32)
    plan = {"images": plan_images}
    evaluation_ids = {"A", "B", "C"}

    draws = q8.expand_population(plan, features, records, evaluation_ids, [], np.random.default_rng(31))
    duplicate = draws[0]
    main_pairs = [{"image_a": duplicate["image_b"], "image_b": duplicate["image_a"]}]
    expanded = q8.expand_population(plan, features, records, evaluation_ids, main_pairs, np.random.default_rng(31))
    repeated = q8.expand_population(plan, features, records, evaluation_ids, main_pairs, np.random.default_rng(31))

    assert expanded == repeated
    assert len(draws) == 6
    assert expanded == draws[1:]  # The duplicate is dropped, with no replacement draw.
    assert all(row["category"] in (q8.SAME_FLANK, q8.OPPOSITE_FLANK) for row in expanded)
    assert all("outside" not in (row["identity_a"], row["identity_b"]) for row in expanded)
    assert all(frozenset((row["image_a"], row["image_b"])) !=
               frozenset((duplicate["image_a"], duplicate["image_b"])) for row in expanded)
    counts = Counter((frozenset((row["identity_a"], row["identity_b"])), row["category"]) for row in expanded)
    assert set(counts.values()) == {1}
    assert all((row["category"] == q8.SAME_FLANK) ==
               (records[row["image_a"]]["side_probabilities"]["LEFT"] ==
                records[row["image_b"]]["side_probabilities"]["LEFT"])
               for row in expanded)


def test_c1_offsets_use_fit_strangers_and_equalize_same_and_opposite_stranger_means():
    table = _table(
        [False, False, False, False, False, True, False],
        [0, 0, 1, 1, 2, 0, 0],
        [0.8, 0.6, 0.4, 0.2, 0.5, 0.99, 100.0],
    )
    fit = np.array([True, True, True, True, True, True, False])

    offsets = q8.category_offsets(table, fit)
    corrected = q8.apply_offsets(table.score, table.category, offsets)

    assert offsets == pytest.approx({q8.SAME_FLANK: 0.4, q8.OPPOSITE_FLANK: 0.0, q8.LIMITED: 0.2})
    assert corrected[[0, 1, 2, 3, 4]] == pytest.approx([0.4, 0.2, 0.4, 0.2, 0.3])
    assert corrected[5] == pytest.approx(0.59)
    assert corrected[6] == pytest.approx(100.0 - 0.4)
    assert corrected[:2].mean() == pytest.approx(corrected[2:4].mean())
    named = q8.apply_offsets(table.score, np.asarray(q8.CATEGORIES)[table.category], offsets)
    np.testing.assert_array_equal(named, corrected)


def _triangle(against):
    height = sqrt(1.0 - against * against)
    return np.array([[against, height], [against, -height], [1.0, 0.0]], dtype=np.float32)


def test_parity_term_matches_hand_computation_and_is_symmetric_when_bonus_reverses():
    torch = pytest.importorskip("torch")
    identities, sides = ["A", "B", "C"], ["LEFT", "LEFT", "RIGHT"]
    tau = 0.5

    bonus = -0.75
    bonus_term = float(q8.parity_term(torch.tensor(_triangle(bonus)), identities, sides, tau))
    expected = 1.0 / (1.0 + exp(-0.875 / tau)) - 0.5
    assert bonus_term == pytest.approx(expected)

    reversed_bonus = (1.0 + sqrt(2.0)) / 4.0
    reverse_term = float(q8.parity_term(torch.tensor(_triangle(reversed_bonus)), identities, sides, tau))
    assert reverse_term == pytest.approx(bonus_term)


def test_parity_term_is_undefined_without_both_stranger_cells():
    torch = pytest.importorskip("torch")
    embedded = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    assert q8.parity_term(embedded, ["A", "A", "A"], ["LEFT", "LEFT", "RIGHT"], 0.05) is None
    assert q8.parity_term(embedded[:2], ["A", "B"], ["LEFT", "LEFT"], 0.05) is None


def _synthetic_fit():
    rng = np.random.default_rng(97)
    identities = np.repeat(np.arange(8).astype(str), 6)
    sides = np.tile(np.repeat(["LEFT", "RIGHT"], 3), 8)
    features = rng.normal(size=(8, 12)).repeat(6, axis=0) + 0.4 * rng.normal(size=(48, 12))
    features[:, 0] += np.where(sides == "LEFT", 0.6, -0.6)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    return features.astype(np.float32), identities, sides


def _stranger_rank_gap(embedded, identities, sides):
    a, b = np.triu_indices(len(identities), k=1)
    different = identities[a] != identities[b]
    same_flank = sides[a] == sides[b]
    vectors = embedded / np.linalg.norm(embedded, axis=1, keepdims=True)
    scores = np.sum(vectors[a] * vectors[b], axis=1)
    return p1_check.weighted_auc(scores[different], same_flank[different], np.ones(different.sum()))


def test_positive_parity_penalty_reduces_in_sample_ds_do_rank_gap():
    pytest.importorskip("torch")
    raw, identities, sides = _synthetic_fit()
    before_auc = _stranger_rank_gap(raw, identities, sides)

    a, b, diagnostics = q8.fit_parity_adapter(raw, identities, sides, seed=29, lam=1.0, tau=q8.TAU)
    after_embedding = q6._residual_embedding(raw, a, b)
    after_auc = _stranger_rank_gap(after_embedding, identities, sides)

    assert diagnostics["parity_update_share"] == 1.0
    assert before_auc > 0.5
    assert abs(after_auc - 0.5) < abs(before_auc - 0.5)


def test_zero_parity_weight_reproduces_q6_residual_matrices(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(q8.q4, "OUTPUT_DIM", 3)
    raw, identities, sides = _synthetic_fit()
    a, b, diagnostics = q8.fit_parity_adapter(raw, identities, sides, seed=23, lam=0.0)
    endpoint_a, endpoint_b = np.array([0, 0]), np.array([1, 2])
    cached = q3_gate._cosines(raw, endpoint_a, endpoint_b)
    heads = q6._fit_heads(raw, raw, identities, sides, raw, endpoint_a, endpoint_b, cached, seed=23)

    np.testing.assert_array_equal(a, heads["residual"][0])
    np.testing.assert_array_equal(b, heads["residual"][1])
    assert diagnostics["parity_update_share"] == 0.0


def test_matched_threshold_is_largest_cut_that_meets_fractional_recall_and_includes_ties():
    scores = np.array([0.9, 0.8, 0.8, 0.4, 0.99])
    same = np.array([True, True, True, True, False])

    threshold = q8.matched_threshold(scores, same, 0.5)
    accepted = scores[same] >= threshold

    assert threshold == 0.8
    assert accepted.mean() >= 0.5
    assert accepted.sum() == 3  # Both calibration positives tied at the boundary are included.
    assert np.mean(scores[same] >= np.nextafter(threshold, np.inf)) < 0.5
    fractional = q8.matched_threshold(np.array([0.9, 0.7, 0.6, 0.1]), np.ones(4, dtype=bool), 0.6)
    assert fractional == 0.6
    assert np.mean(np.array([0.9, 0.7, 0.6, 0.1]) >= fractional) >= 0.6
    assert q8.matched_threshold(scores, same, 0.0) == float("inf")


def test_outcome_applies_equivalence_guards_and_decision_gain_precedence():
    good_guard = (-0.01, 0.01)

    assert q8.outcome((0.48, 0.52), None, good_guard, good_guard, None, None) == "BONUS_REMOVED"
    assert q8.outcome((0.35, 0.60), (-0.15, -0.04), good_guard, good_guard, None, None) \
        == "REDUCED_NOT_EQUIVALENT"
    assert q8.outcome((0.35, 0.60), (-0.15, 0.04), good_guard, good_guard, None, None) == "NOT_REMOVED"
    assert q8.outcome((0.48, 0.52), None, (-0.03, 0.01), good_guard, (-0.2, -0.1), (-0.01, 0.01)) \
        == "NOT_REMOVED"
    assert q8.outcome((0.48, 0.52), None, good_guard, good_guard, (-0.2, -0.1), (-0.03, 0.01)) \
        == "BONUS_REMOVED"
    assert q8.outcome((0.48, 0.52), None, good_guard, good_guard, (-0.2, 0.0), good_guard) == "BONUS_REMOVED"
    assert q8.outcome((0.48, 0.52), None, good_guard, good_guard, (-0.2, -0.1), good_guard) \
        == "DECISION_GAIN"


def test_decision_endpoint_reports_paired_overall_and_category_rates():
    same = np.array([True, True])
    calibration = {"raw": [0.9, 0.7], "c1": [0.8, 0.7], "c2": [0.7, 0.5]}
    pairs = [
        {"pair_class": q2_gate.SAME_IDENTITY, "identity_a": "A", "identity_b": "A"},
        {"pair_class": q2_gate.SAME_IDENTITY, "identity_a": "B", "identity_b": "B"},
        {"pair_class": q2_gate.DIFFERENT_IDENTITY, "identity_a": "C", "identity_b": "D"},
        {"pair_class": q2_gate.DIFFERENT_IDENTITY, "identity_a": "C", "identity_b": "E"},
    ]
    scores = {"raw": [0.9, 0.7, 0.8, 0.5], "c1": [0.8, 0.7, 0.6, 0.2], "c2": [0.7, 0.5, 0.6, 0.3]}
    categories = [q8.SAME_FLANK, q8.OPPOSITE_FLANK, q8.SAME_FLANK, q8.OPPOSITE_FLANK]
    rotations = [(same, calibration, pairs, categories, scores)]

    report = q8.decision_endpoint(rotations, seed=19, replicates=40)

    assert report["methods"]["raw"]["overall"]["fmr"]["point"] == pytest.approx(0.5)
    assert report["methods"]["c1"]["overall"]["fmr"]["point"] == pytest.approx(0.0)
    assert report["difference_from_raw"]["c1"]["overall"]["fmr"]["point"] == pytest.approx(-0.5)
    assert report["methods"]["c1"][q8.SAME_FLANK]["recall"]["point"] == pytest.approx(1.0)
    assert report["methods"]["c1"][q8.OPPOSITE_FLANK]["fmr"]["interval_95"] is not None
    c1_difference = report["difference_from_raw"]["c1"]["overall"]["fmr"]
    paired = report["c2_minus_c1_overall_fmr"]
    assert paired["point"] == pytest.approx(0.5)
    assert paired["interval_95"] == pytest.approx([-v for v in reversed(c1_difference["interval_95"])])
