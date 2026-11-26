import numpy as np
import pytest

from pferi.flank_shortcut import (decomposition, decomposition_outcome, flank_shortcut, human_side_records,
                                  most_probable_categories, outcome, paired_rank_contrasts)
from pferi.leopard_replication import different_opposite_pairs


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
