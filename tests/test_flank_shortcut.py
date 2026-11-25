import pytest

from pferi.flank_shortcut import flank_shortcut, human_side_records, most_probable_categories, outcome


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
