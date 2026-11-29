import numpy as np
import pytest

from pferi.flank_shortcut import (decomposition, decomposition_outcome, flank_shortcut, human_side_records,
                                  most_probable_categories, outcome, paired_rank_contrasts)
from pferi.leopard_replication import different_opposite_pairs
from pferi.side_estimator import pose_side


def record(side, flank=0.9):
    probabilities = {"LEFT": 0.0, "RIGHT": 0.0, "FRONT": 0.0, "REAR": 0.0, "OTHER": 0.0}
    probabilities[side] = 1.0
    return {"side_probabilities": probabilities, "flank_yes_probability": flank}


PREDICTIONS = {"aL": record("LEFT"), "aR": record("RIGHT"), "bL": record("LEFT"), "cL": record("LEFT"),
               "aF": record("FRONT"), "dR": record("RIGHT"), "aL2": record("LEFT")}


def pair(image_a, image_b, score):
    identity_a, identity_b = image_a[0], image_b[0]
    return {"image_a": image_a, "image_b": image_b, "identity_a": identity_a, "identity_b": identity_b,
            "score": score, "pair_class": "SAME_IDENTITY" if identity_a == identity_b else "DIFFERENT_IDENTITY"}


def test_categories_follow_s1_sides():
    pairs = [pair("aL", "bL", 0.1), pair("aL", "aR", 0.1), pair("aL", "aF", 0.1)]
    assert most_probable_categories(pairs, PREDICTIONS) == ["SAME_FLANK", "OPPOSITE_FLANK", "LIMITED"]


def test_statistic_compares_opposite_flank_same_animal_with_same_flank_stranger():
    pairs = [
        pair("aL", "aR", 0.30),   # same animal, opposite flank
        pair("aL2", "dR", 0.10),  # stranger, opposite flank: not in the statistic
        pair("aL", "bL", 0.20),   # stranger, same flank
        pair("aL", "cL", 0.40),   # stranger, same flank
        pair("aL", "aL2", 0.90),  # same animal, same flank: not in the statistic
    ]
    result = flank_shortcut(pairs, PREDICTIONS, replicates=50)
    assert result["point"] == pytest.approx(0.5)  # 0.30 beats 0.20, loses to 0.40
    assert result["cells"]["SAME_IDENTITY/SAME_FLANK"] == {"pairs": 1, "median_score": 0.90}


def test_recognition_control_compares_same_flank_same_animal_with_same_flank_stranger():
    pairs = [pair("aL", "aR", 0.30), pair("aL", "aL2", 0.90), pair("aL", "bL", 0.20), pair("aL", "cL", 0.40)]
    result = flank_shortcut(pairs, PREDICTIONS, replicates=50)
    assert result["point"] == pytest.approx(0.5)
    assert result["control"]["point"] == 1.0  # 0.90 beats both strangers
    without_control = flank_shortcut(pairs[:1] + pairs[2:], PREDICTIONS, replicates=50)
    assert without_control["control"] is None


def test_outcome_rule_requires_chance_shortcut_and_a_higher_control():
    def result(shortcut, control):
        return {"interval_95": shortcut, "control": {"interval_95": control} if control else None}

    assert outcome(result([0.45, 0.55], [0.85, 0.95])) == "SHORTCUT_PRESENT"
    assert outcome(result([0.45, 0.55], [0.50, 0.60])) == "INCONCLUSIVE"
    assert outcome(result([0.52, 0.58], [0.85, 0.95])) == "NOT_PRESENT"
    assert outcome(result([0.45, 0.55], None)) == "INCONCLUSIVE"


def test_human_records_make_unknown_sides_limited():
    records = human_side_records({"x": {"side": "LEFT", "flank": "YES"}, "y": {"side": "UNKNOWN", "flank": "YES"},
                                  "z": {"side": "LEFT", "flank": "NO"}})
    assert most_probable_categories(
        [{"image_a": "x", "image_b": "x"}, {"image_a": "x", "image_b": "y"}, {"image_a": "x", "image_b": "z"}],
        records) == ["SAME_FLANK", "LIMITED", "LIMITED"]


def test_shortcut_absent_gives_auc_near_one():
    pairs = [pair("aL", "aR", 0.8), pair("aL", "bL", 0.1), pair("aL", "cL", 0.2)]
    result = flank_shortcut(pairs, PREDICTIONS, replicates=200)
    assert result["point"] == 1.0
    assert result["interval_95"] == [1.0, 1.0]



def cell_pair(identity_a, identity_b, score, category):
    return ({"image_a": f"{identity_a}1", "image_b": f"{identity_b}2", "identity_a": identity_a,
             "identity_b": identity_b, "score": score,
             "pair_class": "SAME_IDENTITY" if identity_a == identity_b else "DIFFERENT_IDENTITY"}, category)


def build(rows):
    pairs, categories = zip(*(cell_pair(*row) for row in rows))
    return list(pairs), list(categories)


def test_decomposition_separates_the_flank_bonus_from_identity():
    rows = [("a", "a", 0.9, "SAME_FLANK"), ("b", "b", 0.7, "SAME_FLANK"),
            ("a", "a", 0.3, "OPPOSITE_FLANK"), ("b", "b", 0.1, "OPPOSITE_FLANK"),
            ("a", "b", 0.3, "SAME_FLANK"), ("c", "d", 0.25, "SAME_FLANK"),
            ("a", "c", 0.05, "OPPOSITE_FLANK"), ("b", "d", 0.15, "OPPOSITE_FLANK"),
            ("a", "d", 0.99, "LIMITED")]
    pairs, categories = build(rows)
    result = decomposition(pairs, categories, threshold=0.2, replicates=20)
    assert result["pairs"] == {"SS": 2, "SO": 2, "DS": 2, "DO": 2}  # LIMITED dropped
    assert result["decision_cells"]["DS"]["point"] == 1.0 and result["decision_cells"]["DO"]["point"] == 0.0
    assert result["decision"]["flank_among_strangers"]["point"] == 1.0
    assert result["decision"]["cross_flank_identity"]["point"] == pytest.approx(0.5)
    assert result["rank"]["flank_among_strangers"]["point"] == 1.0
    assert result["rank"]["cross_flank_identity"]["point"] == pytest.approx(0.75)
    score = result["score"]
    assert score["shortcut_gap"]["point"] == pytest.approx(
        score["cross_flank_identity"]["point"] - score["flank_among_strangers"]["point"])
    assert score["interaction"]["point"] == pytest.approx(
        score["flank_among_genuine"]["point"] - score["flank_among_strangers"]["point"])


def test_decomposition_outcome_follows_the_stranger_flank_effect():
    rng = np.random.default_rng(0)
    animals = [f"x{i}" for i in range(30)]
    rows = []
    for i, a in enumerate(animals):
        b = animals[(i + 1) % 30]
        rows += [(a, a, 0.8, "SAME_FLANK"), (a, a, 0.3, "OPPOSITE_FLANK")]
        rows += [(a, b, 0.3 + rng.normal(0, 0.02), "SAME_FLANK"), (a, b, 0.1 + rng.normal(0, 0.02), "OPPOSITE_FLANK")]
    pairs, categories = build(rows)
    assert decomposition(pairs, categories, threshold=0.2, replicates=200)["outcome"] == "FLANK_BONUS_PRESENT"

    rows = [(a, b, 0.1 + rng.normal(0, 0.05), c) if a != b else (a, b, s, c) for a, b, s, c in rows]
    pairs, categories = build(rows)
    assert decomposition(pairs, categories, threshold=0.2, replicates=200)["outcome"] == "NOT_PRESENT"
    assert decomposition_outcome({"rank": {"flank_among_strangers": {"interval_95": [0.6, 0.7]}}}) == "INCONCLUSIVE"


def test_decomposition_rejects_mislabelled_pairs():
    pairs, categories = build([("a", "a", 0.9, "SAME_FLANK"), ("a", "b", 0.1, "OPPOSITE_FLANK")])
    pairs[0]["pair_class"] = "DIFFERENT_IDENTITY"
    with pytest.raises(ValueError):
        decomposition(pairs, categories, threshold=0.2, replicates=5)


def test_leopard_opposite_flank_strangers_are_distinct_individuals_on_opposite_sides():
    records = [{"annotation_id": f"{identity}{side}{k}", "identity": identity, "side": side}
               for identity in "abc" for side in ("LEFT", "RIGHT") for k in range(2)]
    pairs = different_opposite_pairs(records, 20)
    side = {r["annotation_id"]: r["side"] for r in records}
    owner = {r["annotation_id"]: r["identity"] for r in records}
    assert len(pairs) == 20 and len({frozenset((p["image_a"], p["image_b"])) for p in pairs}) == 20
    for p in pairs:
        assert side[p["image_a"]] != side[p["image_b"]]
        assert owner[p["image_a"]] == p["identity_a"] != p["identity_b"] == owner[p["image_b"]]


def test_paired_contrasts_detect_a_score_that_removes_the_flank_bonus():
    rng = np.random.default_rng(1)
    animals = [f"x{i}" for i in range(40)]
    rows = []
    for i, a in enumerate(animals):
        b = animals[(i + 1) % 40]
        rows += [(a, a, 0.8, "SAME_FLANK"), (a, a, 0.3, "OPPOSITE_FLANK"),
                 (a, b, 0.3 + rng.normal(0, 0.05), "SAME_FLANK"), (a, b, 0.1 + rng.normal(0, 0.05), "OPPOSITE_FLANK")]
    pairs, categories = build(rows)
    raw = np.array([p["score"] for p in pairs])
    corrected = raw - np.array([0.2 if c == "SAME_FLANK" and p["identity_a"] != p["identity_b"] else 0.0
                                for p, c in zip(pairs, categories)])
    result = paired_rank_contrasts(pairs, categories, {"raw": raw, "same": raw.copy(), "corrected": corrected},
                                   "raw", replicates=200)
    assert result["difference_from_reference"]["same"]["flank_among_strangers"]["interval_95"] == [0.0, 0.0]
    bonus = result["difference_from_reference"]["corrected"]["flank_among_strangers"]
    assert bonus["point"] < -0.3 and bonus["interval_95"][1] < 0
    assert result["methods"]["corrected"]["flank_among_strangers"]["point"] == pytest.approx(0.5, abs=0.1)
    assert result["difference_from_reference"]["corrected"]["cross_flank_identity"]["point"] == 0.0


def test_kept_draws_reproduce_the_reported_intervals_and_leave_the_result_unchanged():
    rng = np.random.default_rng(2)
    animals = [f"x{i}" for i in range(30)]
    rows = []
    for i, a in enumerate(animals):
        b = animals[(i + 1) % 30]
        rows += [(a, a, 0.7 + rng.normal(0, 0.1), "SAME_FLANK"), (a, a, 0.3 + rng.normal(0, 0.1), "OPPOSITE_FLANK"),
                 (a, b, 0.3 + rng.normal(0, 0.1), "SAME_FLANK"), (a, b, 0.1 + rng.normal(0, 0.1), "OPPOSITE_FLANK")]
    pairs, categories = build(rows)
    raw = np.array([p["score"] for p in pairs])
    scores = {"raw": raw, "shifted": raw - 0.1 * np.array([c == "SAME_FLANK" for c in categories])}
    plain = paired_rank_contrasts(pairs, categories, scores, "raw", replicates=100)
    kept = paired_rank_contrasts(pairs, categories, scores, "raw", replicates=100, keep_draws=True)
    assert "draws" not in plain
    assert {key: value for key, value in kept.items() if key != "draws"} == plain
    for method, entries in kept["methods"].items():
        for contrast, entry in entries.items():
            draws = kept["draws"][method][contrast]
            assert len(draws) == kept["defined_replicates"]
            assert list(np.percentile(draws, (2.5, 97.5))) == pytest.approx(entry["interval_95"], abs=1e-12)
    difference = kept["draws"]["shifted"]["flank_among_strangers"] - kept["draws"]["raw"]["flank_among_strangers"]
    assert list(np.percentile(difference, (2.5, 97.5))) == pytest.approx(
        kept["difference_from_reference"]["shifted"]["flank_among_strangers"]["interval_95"], abs=1e-12)


def test_pose_side_reads_facing_direction_and_rejects_vertical_or_missing_axes():
    assert pose_side({"nose": (10.0, 50.0), "tailbase": (90.0, 55.0)}) == "LEFT"
    assert pose_side({"nose": (90.0, 50.0), "tailbase": (10.0, 40.0)}) == "RIGHT"
    assert pose_side({"nose": (50.0, 10.0), "tailbase": (55.0, 90.0)}) is None  # more vertical than horizontal
    assert pose_side({"nose": (50.0, 50.0), "tailbase": (50.0, 50.0)}) is None
    assert pose_side({"nose": (10.0, 50.0)}) is None


def planted_side_population(seed=0, identities=20, dimension=40, bonus=1.5):
    """Images with an identity code, a planted side component along axis 0 and noise; returns vectors and pairs."""
    rng = np.random.default_rng(seed)
    vectors, sides, owners = {}, {}, {}
    for identity in range(identities):
        code = rng.standard_normal(dimension)
        code[0] = 0.0
        for side, sign in (("LEFT", 1.0), ("RIGHT", -1.0)):
            for copy in range(3):
                name = f"{identity}_{side}_{copy}"
                vector = code + 0.8 * rng.standard_normal(dimension)
                vector[0] = sign * bonus + 0.3 * rng.standard_normal()
                vectors[name], sides[name], owners[name] = vector / np.linalg.norm(vector), side, f"id{identity}"
    names = sorted(vectors)
    pairs, categories = [], []
    for first in range(len(names)):
        for second in range(first + 1, len(names)):
            a, b = names[first], names[second]
            pairs.append({"image_a": a, "image_b": b, "identity_a": owners[a], "identity_b": owners[b],
                          "pair_class": "SAME_IDENTITY" if owners[a] == owners[b] else "DIFFERENT_IDENTITY"})
            categories.append("SAME_FLANK" if sides[a] == sides[b] else "OPPOSITE_FLANK")
    return vectors, sides, owners, pairs, categories


def scores_of(vectors, pairs):
    return [float(vectors[p["image_a"]] @ vectors[p["image_b"]]
                  / np.linalg.norm(vectors[p["image_a"]]) / np.linalg.norm(vectors[p["image_b"]])) for p in pairs]


def test_erasing_the_planted_side_direction_removes_the_bonus_but_a_control_direction_does_not():
    from pferi.flank_shortcut import control_directions, flank_point, project, side_direction, side_means

    vectors, sides, owners, pairs, categories = planted_side_population()
    names = sorted(vectors)
    matrix = np.stack([vectors[name] for name in names])
    means = side_means(matrix, [sides[n] for n in names], [owners[n] for n in names])
    u = side_direction(means)
    erased = dict(zip(names, project(matrix, u)))
    raw_point = flank_point(pairs, categories, scores_of(vectors, pairs))
    erased_point = flank_point(pairs, categories, scores_of(erased, pairs))
    assert raw_point > 0.6
    assert abs(erased_point - 0.5) < 0.1
    control = control_directions(matrix, 20, seed=3)
    control_deltas = [raw_point - flank_point(pairs, categories, scores_of(dict(zip(names, project(matrix, d))), pairs))
                      for d in control]
    assert raw_point - erased_point > 3 * max(control_deltas)


def test_residual_share_is_the_ratio_of_bonuses_and_is_withheld_without_a_raw_bonus():
    from pferi.flank_shortcut import project, side_direction, side_means

    vectors, sides, owners, pairs, categories = planted_side_population(identities=12)
    names = sorted(vectors)
    matrix = np.stack([vectors[name] for name in names])
    u = side_direction(side_means(matrix, [sides[n] for n in names], [owners[n] for n in names]))
    erased = dict(zip(names, project(matrix, u, strength=0.5)))
    result = paired_rank_contrasts(pairs, categories, {"raw": scores_of(vectors, pairs),
                                                       "half": scores_of(erased, pairs)}, "raw", replicates=50)
    raw = result["methods"]["raw"]["flank_among_strangers"]["point"]
    half = result["methods"]["half"]["flank_among_strangers"]["point"]
    assert result["residual_flank_share"]["half"]["point"] == pytest.approx((half - 0.5) / (raw - 0.5))
    assert 0 < result["residual_flank_share"]["half"]["point"] < 1

    no_bonus = planted_side_population(identities=12, bonus=0.0)
    flat = paired_rank_contrasts(no_bonus[3], no_bonus[4], {"raw": scores_of(no_bonus[0], no_bonus[3]),
                                                            "same": scores_of(no_bonus[0], no_bonus[3])},
                                 "raw", replicates=50)
    assert flat["residual_flank_share"]["same"] is None


def test_flank_point_matches_the_paired_contrast_point():
    from pferi.flank_shortcut import flank_point

    vectors, _, _, pairs, categories = planted_side_population(identities=8)
    scores = scores_of(vectors, pairs)
    result = paired_rank_contrasts(pairs, categories, {"raw": scores}, "raw", replicates=10)
    assert flank_point(pairs, categories, scores) == pytest.approx(
        result["methods"]["raw"]["flank_among_strangers"]["point"])


def test_side_means_weight_identities_equally_and_projection_equalises_them():
    from pferi.flank_shortcut import nearest_mean_balanced_accuracy, project, side_direction, side_means

    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    sides = ["LEFT", "LEFT", "LEFT", "LEFT", "LEFT", "RIGHT"]
    identities = ["a", "a", "a", "a", "b", "c"]
    means = side_means(vectors, sides, identities)
    assert means["LEFT"] == pytest.approx([0.5, 0.5])
    u = side_direction(means)
    projected = project(vectors, u)
    assert projected @ u == pytest.approx(np.zeros(len(vectors)))
    projected_means = side_means(projected, sides, identities)
    assert projected_means["LEFT"] == pytest.approx(projected_means["RIGHT"])
    assert nearest_mean_balanced_accuracy(vectors, sides, means) > 0.5


def test_control_directions_are_seeded_unit_vectors():
    from pferi.flank_shortcut import control_directions

    matrix = np.random.default_rng(1).standard_normal((30, 6))
    first, again = control_directions(matrix, 5, seed=9), control_directions(matrix, 5, seed=9)
    assert np.array_equal(first, again)
    assert np.linalg.norm(first, axis=1) == pytest.approx(np.ones(5))
    assert not np.allclose(first, control_directions(matrix, 5, seed=10))


def test_erasure_outcome_requires_a_small_residual_and_a_beaten_control():
    from pferi.flank_shortcut import erasure_outcome

    small = {"point": 0.1, "interval_95": [0.0, 0.2]}
    large = {"point": 0.5, "interval_95": [0.3, 0.7]}
    assert erasure_outcome([0.1, 0.2], 0.15, small, control_99=0.01) == "BONUS_ON_ONE_DIRECTION"
    assert erasure_outcome([0.1, 0.2], 0.15, small, control_99=0.2) == "NOT_LOCALISED"
    assert erasure_outcome([0.05, 0.1], 0.08, large, control_99=0.01) == "PARTIAL"
    assert erasure_outcome([-0.01, 0.1], 0.04, None, control_99=0.01) == "NOT_LOCALISED"


def test_cancellation_law_is_exact_for_equal_variance_gaussian_cells():
    from pferi.flank_shortcut import cancellation_law
    from pferi.p1_check import weighted_auc

    rng = np.random.default_rng(4)
    cells = {"SO": rng.normal(0.30, 0.1, 20000), "DS": rng.normal(0.25, 0.1, 20000), "DO": rng.normal(0.18, 0.1, 20000)}

    def auc(high, low):
        values = np.concatenate([cells[high], cells[low]])
        positive = np.r_[np.ones(len(cells[high]), bool), np.zeros(len(cells[low]), bool)]
        return weighted_auc(values, positive, np.ones(len(values)))

    assert cancellation_law(auc("SO", "DO"), auc("DS", "DO")) == pytest.approx(auc("SO", "DS"), abs=0.01)
    assert cancellation_law(0.7, 0.7) == pytest.approx(0.5)


def test_law_outcome_thresholds():
    from pferi.flank_shortcut import law_outcome

    assert law_outcome([0.01] * 9 + [0.04]) == "LAW_SUPPORTED"
    assert law_outcome([0.01] * 5 + [0.03] * 5) == "LAW_APPROXIMATE"
    assert law_outcome([0.01] * 9 + [0.06]) == "NOT_SUPPORTED"


def test_oracle_thresholds_match_an_exhaustive_search():
    from itertools import product

    from pferi.flank_shortcut import oracle_category_thresholds

    rng = np.random.default_rng(5)
    n = 60
    categories = rng.choice(["SAME_FLANK", "OPPOSITE_FLANK", "LIMITED"], n)
    genuine = rng.random(n) < 0.5
    scores = np.round(rng.normal(0.2 + 0.2 * genuine + 0.1 * (categories == "SAME_FLANK"), 0.1), 2)
    weights = rng.integers(1, 3, n).astype(float)
    target = 0.6
    result = oracle_category_thresholds(scores, genuine, categories, weights, target)

    grid = np.r_[np.unique(scores), np.inf]
    best = np.inf
    for t in product(grid, repeat=3):
        threshold = np.select([categories == "SAME_FLANK", categories == "OPPOSITE_FLANK"], [t[0], t[1]], t[2])
        accepted = scores >= threshold
        if weights[accepted & genuine].sum() >= target * weights[genuine].sum() - 1e-9:
            best = min(best, weights[accepted & ~genuine].sum() / weights[~genuine].sum())
    assert result["false_merge_rate"] == pytest.approx(best)
    assert result["recall"] >= target - 1e-9


def test_pair_category_matrix_agrees_with_pairwise_categories():
    from pferi.flank_shortcut import CATEGORIES, pair_category_matrix
    from pferi.side_estimator import SIDE_CLASSES

    names = list(PREDICTIONS)
    sides = np.array([[PREDICTIONS[n]["side_probabilities"][c] for c in SIDE_CLASSES] for n in names])
    flank = np.array([PREDICTIONS[n]["flank_yes_probability"] for n in names])
    matrix = pair_category_matrix(sides, flank)
    pairs = [pair(a, b, 0.0) for i, a in enumerate(names) for b in names[i + 1:]]
    expected = most_probable_categories(pairs, PREDICTIONS)
    observed = [CATEGORIES[matrix[names.index(p["image_a"]), names.index(p["image_b"])]] for p in pairs]
    assert observed == expected


def test_catalogue_replay_counts_a_same_flank_false_merge():
    from pferi.flank_shortcut import CATEGORIES, catalogue_replay

    a = np.array([1.0, 0.0, 0.0])
    vectors = np.array([a, a + [0, 0.05, 0], [0.0, 1.0, 0.0], [0, 1.0, 0.05], a + [0, 0, 0.1]])
    identities = ["x", "x", "y", "y", "z"]
    same, opposite = CATEGORIES.index("SAME_FLANK"), CATEGORIES.index("OPPOSITE_FLANK")
    categories = np.full((5, 5), opposite, dtype=np.int8)
    categories[0, 4] = categories[4, 0] = categories[1, 4] = categories[4, 1] = same
    result = catalogue_replay(vectors, identities, categories, cut=0.5)
    assert (result["clusters"], result["identities"], result["mixed_clusters"]) == (2, 3, 1)
    assert result["recall"] == 1.0
    assert result["stranger_merge_rate"] == pytest.approx(2 / 8)
    assert result["same_flank_share_of_false_merges"] == 1.0
    weighted = catalogue_replay(vectors, identities, categories, cut=0.5, multiplicity={"x": 2, "y": 1, "z": 1})
    assert weighted["stranger_merge_rate"] == pytest.approx(4 / 14)


def test_review_regressions_ties_missing_residual_and_unused_categories():
    from pferi.flank_shortcut import (binned_likelihood_ratio, erasure_outcome, nearest_mean_balanced_accuracy,
                                      oracle_category_thresholds)

    tied = {"LEFT": np.array([0.3, 0.4]), "RIGHT": np.array([0.3, 0.4]) + 1e-17}
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    assert nearest_mean_balanced_accuracy(vectors, ["LEFT", "RIGHT", "LEFT"], tied) == pytest.approx(0.5)
    assert erasure_outcome([0.05, 0.1], 0.08, None, control_99=0.01) == "NOT_LOCALISED"

    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.5])
    genuine = np.array([True, True, False, False, False])
    categories = np.array(["SAME_FLANK", "OPPOSITE_FLANK", "SAME_FLANK", "OPPOSITE_FLANK", "LIMITED"])
    result = oracle_category_thresholds(scores, genuine, categories, np.ones(5), 1.0)
    assert result["false_merge_rate"] == 0.0
    assert result["thresholds"]["LIMITED"] is None

    rising = binned_likelihood_ratio(np.linspace(0, 1, 100), np.linspace(0, 1, 100) > 0.5, bins=4)
    assert rising["non_decreasing"]
    falling = binned_likelihood_ratio(np.linspace(0, 1, 100), np.linspace(0, 1, 100) < 0.5, bins=4)
    assert not falling["non_decreasing"]


def test_axis_term_and_closed_form_prediction_match_a_planted_side_axis():
    from pferi.flank_shortcut import axis_bonus_terms, project, side_direction, side_means

    vectors, sides, owners, pairs, categories = planted_side_population(identities=30, dimension=60, bonus=1.0)
    names = sorted(vectors)
    matrix = np.stack([vectors[n] for n in names])
    means = side_means(matrix, [sides[n] for n in names], [owners[n] for n in names])
    u = side_direction(means)
    coordinate = dict(zip(names, matrix @ u))
    scores = scores_of(vectors, pairs)
    products = [coordinate[p["image_a"]] * coordinate[p["image_b"]] for p in pairs]
    predicted = float(np.linalg.norm(means["LEFT"] - means["RIGHT"]) ** 2 / 2)
    result = axis_bonus_terms(pairs, categories, scores, products, predicted, replicates=50)
    erased = dict(zip(names, project(matrix, u)))
    remainder = [float(erased[p["image_a"]] @ erased[p["image_b"]]) for p in pairs]
    assert np.allclose(np.asarray(scores), np.asarray(remainder) + np.asarray(products))
    assert result["axis_share"]["point"] > 0.8
    assert result["predicted_over_bonus"]["point"] == pytest.approx(1.0, abs=0.2)


def test_part_a_and_b_rules():
    from pferi.flank_shortcut import axis_outcome, geometry_outcome

    assert geometry_outcome([0.85, 1.2]) == "CLOSE"
    assert geometry_outcome([0.6, 1.2]) == "SAME_ORDER"
    assert geometry_outcome([0.3, 1.2]) == "NOT_PREDICTED"
    small = {"interval_95": [0.1, 0.4]}
    assert axis_outcome(0.6, 0.1, [0.05, 0.1], 0.08, 0.01, small) == "SHARED_AXIS"
    assert axis_outcome(-0.6, 0.1, [0.05, 0.1], 0.08, 0.01, {"interval_95": [0.3, 0.7]}) == "PARTLY_SHARED"
    assert axis_outcome(0.05, 0.1, [0.05, 0.1], 0.08, 0.01, small) == "SPECIES_SPECIFIC"


def test_side_axis_review_regressions():
    from pferi.flank_shortcut import axis_bonus_terms, axis_outcome

    assert axis_outcome(0.6, 0.1, [0.05, 0.1], 0.08, 0.01, None) == "SPECIES_SPECIFIC"
    pairs = [{"identity_a": "a", "identity_b": "b", "pair_class": "DIFFERENT_IDENTITY"},
             {"identity_a": "a", "identity_b": "c", "pair_class": "DIFFERENT_IDENTITY"}]
    flat = axis_bonus_terms(pairs, ["SAME_FLANK", "OPPOSITE_FLANK"], [0.3, 0.3], [0.0, 0.0], 0.01, replicates=5)
    assert flat["bonus"]["point"] == 0 and flat["predicted_over_bonus"] is None and flat["axis_share"] is None
    with pytest.raises(ValueError):
        axis_bonus_terms(pairs, ["SAME_FLANK", "SAME_FLANK"], [0.3, 0.3], [0.0, 0.0], 0.01, replicates=5)


def test_retrieval_excludes_the_query_encounter_and_counts_same_flank_intrusions():
    from pferi.flank_shortcut import CATEGORIES, retrieval_outcome, retrieval_outcomes, retrieval_summary

    vectors = np.array([[1.0, 0.0], [1.0, -0.01], [1.0, 0.02], [0.0, 1.0], [1.0, -0.005]])
    identities = ["x", "x", "x", "y", "z"]
    encounters = ["e1", "e1", "e2", "e3", "e4"]
    same, opposite = CATEGORIES.index("SAME_FLANK"), CATEGORIES.index("OPPOSITE_FLANK")
    categories = np.full((5, 5), opposite, dtype=np.int8)
    categories[0, 4] = categories[4, 0] = same
    result = retrieval_outcomes(vectors, identities, encounters, categories)
    assert result["query"].tolist() == [0, 1, 2]  # y and z have no other encounter of their identity
    assert result["top1"].tolist() == [False, False, True]  # the same-encounter twin is never a candidate
    assert result["top1_same_flank_stranger"].tolist() == [True, False, False]
    assert result["top5"].all()
    summary = retrieval_summary({"raw": result, "copy": result}, ["x", "x", "x"], "raw", seed=1, replicates=20)
    assert summary["methods"]["raw"]["top1"]["point"] == pytest.approx(1 / 3)
    assert summary["difference_from_reference"]["copy"]["top1"]["point"] == 0
    assert retrieval_outcome([[0.01, 0.03], [0.02, 0.05]]) == "RETRIEVAL_GAIN"
    assert retrieval_outcome([[-0.01, 0.03], [0.02, 0.05]]) == "NO_RETRIEVAL_CHANGE"
    assert retrieval_outcome([[-0.03, -0.01], [0.02, 0.05]]) == "RETRIEVAL_LOSS"


def test_retrieval_rejects_zero_embeddings():
    from pferi.flank_shortcut import retrieval_outcomes

    with pytest.raises(ValueError):
        retrieval_outcomes(np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.1]]), ["x", "x", "y"], ["e1", "e2", "e3"],
                           np.zeros((3, 3), dtype=np.int8))


def test_side_probe_reads_a_planted_side_and_not_noise():
    from pferi.flank_shortcut import balanced_accuracy_interval, choose_probe_penalty, fit_side_probe, probe_outcome

    vectors, sides, owners, _, _ = planted_side_population(identities=20, dimension=30, bonus=0.6)
    names = sorted(vectors)
    matrix = np.stack([vectors[n] for n in names])
    side_list, identity_list = [sides[n] for n in names], [owners[n] for n in names]
    chosen = choose_probe_penalty(matrix, side_list, identity_list, seed=1)
    w, b = fit_side_probe(matrix, side_list, identity_list, chosen["penalty"])
    test_vectors, test_sides, test_owners, _, _ = planted_side_population(seed=7, identities=10, dimension=30, bonus=0.6)
    test_names = sorted(test_vectors)
    predicted = np.where(np.stack([test_vectors[n] for n in test_names]) @ w + b > 0, "LEFT", "RIGHT")
    correct = predicted == np.array([test_sides[n] for n in test_names])
    accuracy = balanced_accuracy_interval(correct, [test_sides[n] for n in test_names],
                                          [test_owners[n] for n in test_names], seed=2, replicates=50)
    assert accuracy["point"] > 0.9
    noise = planted_side_population(seed=3, identities=20, dimension=30, bonus=0.0)
    noise_names = sorted(noise[0])
    noise_matrix = np.stack([noise[0][n] for n in noise_names])
    w0, b0 = fit_side_probe(noise_matrix, [noise[1][n] for n in noise_names], [noise[2][n] for n in noise_names],
                            100.0)
    assert np.linalg.norm(w0) < 0.05
    assert probe_outcome([[0.85, 0.95], [0.82, 0.9]], [[0.45, 0.55], [0.4, 0.58]]) == "CONTRAST_HOLDS"
    assert probe_outcome([[0.85, 0.95], [0.82, 0.9]], [[0.65, 0.75], [0.62, 0.7]]) == "SIDE_READABLE_IN_BOTH"
    assert probe_outcome([[0.85, 0.95], [0.82, 0.9]], [[0.55, 0.65], [0.4, 0.58]]) == "INCONCLUSIVE"


def test_cross_flank_retrieval_searches_only_the_opposite_side_of_other_encounters():
    from pferi.flank_shortcut import cross_flank_outcome, cross_flank_outcomes, weighted_metric_summary

    vectors = np.array([[1.0, 0.0], [1.0, 0.05], [0.9, 0.4], [0.0, 1.0], [1.0, 0.02], [0.5, 0.5]])
    identities = ["x", "x", "x", "y", "z", "x"]
    encounters = ["e1", "e2", "e3", "e4", "e5", "e1"]
    sides = ["LEFT", "LEFT", "RIGHT", "RIGHT", "RIGHT", None]
    result = cross_flank_outcomes(vectors, identities, encounters, sides)
    # Query 0 (x, LEFT) searches RIGHT images of other encounters: 2 (x), 3 (y), 4 (z); z is closest.
    assert result["query"].tolist() == [0, 1, 2]
    assert result["top1"].tolist() == [False, False, True]
    assert result["top5"].tolist() == [True, True, True]
    assert result["chance"].tolist() == pytest.approx([1 / 3, 1 / 3, 1.0])
    summary = weighted_metric_summary({"raw": result, "same": result}, ("top1",), ["x", "x", "x"], "raw",
                                      seed=1, replicates=10)
    assert summary["methods"]["raw"]["top1"]["point"] == pytest.approx(1 / 3)
    assert cross_flank_outcome([[0.01, 0.05], [0.02, 0.06]]) == "CROSS_FLANK_GAIN"
    assert cross_flank_outcome([[-0.01, 0.05], [0.02, 0.06]]) == "NO_CROSS_FLANK_CHANGE"
    assert cross_flank_outcome([[-0.05, -0.01], [0.02, 0.06]]) == "CROSS_FLANK_LOSS"
