from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pferi import q1_decomposition as q1
from pferi.data.core import sha256_file
from pferi.data.image_attributes import LABELS_SCHEMA
from pferi.p1_check import TARGETS_SCHEMA
from pferi.pair_scoring import (
    COUNTERFACTUAL_SCORES_SCHEMA, HOLDOUT_DIAGNOSTIC_SCHEMA, PLAN_SCHEMA, SCORES_SCHEMA, plan_sha256,
)
from pferi.side_estimator import ADOPTED, PREDICTIONS_SCHEMA, SIDE_CLASSES


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/decompose_q1.py"
THRESHOLD = q1.THRESHOLD
BELOW = 0.1
ABOVE = 0.5
PROFILE_INDEX = {"L": 0, "R": 1, "F": 2}
PROFILE_LABEL = {"L": ("LEFT", "YES"), "R": ("RIGHT", "YES"), "F": ("FRONT", "NO")}

# Calibration images make the misclassification matrix the identity: one TUNE target pair per category, each with
# labels that agree with the one-hot S1 predictions. FIT images fix the sharpness threshold.
DEFAULT_IMAGES = {
    "fit_l": ("FIT", "fit_A", "snpa", "trap_fit_1", "L"),
    "fit_r": ("FIT", "fit_B", "snpa", "trap_fit_2", "R"),
    "cal_l1": ("TUNE", "cal_A", "snpa", "trap_cal_1", "L"),
    "cal_l2": ("TUNE", "cal_A", "snpa", "trap_cal_2", "L"),
    "cal_r": ("TUNE", "cal_B", "snpa", "trap_cal_3", "R"),
    "cal_f": ("TUNE", "cal_C", "snpa", "trap_cal_4", "F"),
}
DEFAULT_TARGETS = (("cal_l1", "cal_l2", 1, 0.3), ("cal_l1", "cal_r", 0, 0.1), ("cal_l1", "cal_f", 0, 0.1))


def _pair(role, pair_class, image_a, image_b, *, score, foreground=None, background=0.5, stratum="snpa"):
    return {"role": role, "pair_class": pair_class, "stratum": stratum, "image_a": image_a, "image_b": image_b,
            "score": score, "score_foreground": score if foreground is None else foreground,
            "score_background": background}


def _target(index, image_a, image_b, identity_reference, score):
    proposal = int(score >= THRESHOLD)
    return {"pair_id": f"tune_{index}", "role": "TUNE", "image_a": image_a, "image_b": image_b,
            "identity_reference": identity_reference, "proposal": proposal,
            "error_target": int(proposal != identity_reference), "score": score, "weight": 1}


def _world(images, pairs, *, targets=DEFAULT_TARGETS, sharpness=None, adopted=True, foreground_shift=0.0,
           diagnostics=()):
    """Synthetic inputs in the real document formats. images: name -> (role, identity, source, trap, profile).

    Two TUNE reference rows in the counterfactual scores fix T_fg = THRESHOLD + foreground_shift. diagnostics:
    (role, image_a, image_b, score_original, score_foreground) for same-trap diagnostic pairs of FIT or TUNE.
    """
    all_images = {**DEFAULT_IMAGES, **images}
    plan_images = {name: {"role": role, "identity": identity, "source": source, "trap_id": trap, "path": f"{name}.jpg"}
                   for name, (role, identity, source, trap, _) in all_images.items()}
    plan_pairs = [{"pair_id": f"{pair['role']}_{index:05d}", "role": pair["role"],
                   "pair_class": pair["pair_class"], "stratum": pair["stratum"], "image_a": pair["image_a"],
                   "image_b": pair["image_b"]} for index, pair in enumerate(pairs)]
    plan_diagnostics = [{"pair_id": f"{role}_SAME_TRAP_{index:05d}", "role": role,
                         "pair_class": "DIFFERENT_IDENTITY_SAME_TRAP", "trap_id": plan_images[image_a]["trap_id"],
                         "image_a": image_a, "image_b": image_b}
                        for index, (role, image_a, image_b, _, _) in enumerate(diagnostics, 1)]
    plan = {"schema_version": PLAN_SCHEMA, "images": plan_images, "pairs": plan_pairs,
            "diagnostic_pairs": plan_diagnostics}
    digest = plan_sha256(plan)
    scores_doc = {"schema_version": SCORES_SCHEMA, "plan_sha256": digest,
                  "pairs": [{**entry, "score": pair["score"]} for entry, pair in zip(plan_pairs, pairs)]}
    counterfactual_doc = {
        "schema_version": COUNTERFACTUAL_SCORES_SCHEMA, "plan_sha256": digest,
        "pairs": [{"pair_id": entry["pair_id"], "role": entry["role"], "pair_class": entry["pair_class"],
                   "score_original": pair["score"], "score_foreground": pair["score_foreground"],
                   "score_background": pair["score_background"]} for entry, pair in zip(plan_pairs, pairs)],
        "diagnostic_pairs": [{"pair_id": entry["pair_id"], "role": entry["role"],
                              "pair_class": entry["pair_class"], "score_original": original,
                              "score_foreground": foreground, "score_background": 0.5}
                             for entry, (_, _, _, original, foreground) in zip(plan_diagnostics, diagnostics)],
    }
    if not any(pair["role"] == "TUNE" for pair in pairs):
        counterfactual_doc["pairs"] += [
            {"pair_id": f"tune_reference_{index}", "role": "TUNE", "pair_class": "DIFFERENT_IDENTITY",
             "score_original": original, "score_foreground": THRESHOLD + foreground_shift, "score_background": 0.5}
            for index, original in enumerate((BELOW, ABOVE))
        ]
    predictions_doc = {
        "schema_version": PREDICTIONS_SCHEMA, "adoption_status": ADOPTED if adopted else "NOT_ADOPTED",
        "predictions": [{"image_id": name, "side_probabilities": dict(zip(SIDE_CLASSES,
                                                                         np.eye(5)[PROFILE_INDEX[profile]].tolist())),
                         "flank_yes_probability": 0.0 if profile == "F" else 1.0}
                        for name, (_, _, _, _, profile) in all_images.items()],
    }
    labels_doc = {
        "schema_version": LABELS_SCHEMA, "retest_labels": {},
        "labels": {name: {"side": PROFILE_LABEL[profile][0], "visibility": "MOST", "flank": PROFILE_LABEL[profile][1],
                          "label_source": "HUMAN_REFERENCE"}
                   for name, (_, _, _, _, profile) in all_images.items()},
    }
    targets_doc = {"schema_version": TARGETS_SCHEMA, "threshold": THRESHOLD,
                   "pairs": [_target(index, *entry) for index, entry in enumerate(targets or ())]}
    return {
        "plan": plan, "scores_doc": scores_doc, "counterfactual_doc": counterfactual_doc,
        "predictions_doc": predictions_doc, "labels_doc": labels_doc, "targets_doc": targets_doc,
        "sharpness": {name: 1.0 for name in all_images} | (sharpness or {}),
    }


def _holdout_document(world, pairs=()):
    return {"schema_version": HOLDOUT_DIAGNOSTIC_SCHEMA, "plan_sha256": plan_sha256(world["plan"]),
            "pairs": list(pairs)}


def _holdout_pair(index, image_a, image_b, score_original, score_foreground):
    return {"pair_id": f"HOLDOUT_SAME_TRAP_{index:05d}", "role": "HOLDOUT",
            "pair_class": "DIFFERENT_IDENTITY_SAME_TRAP", "image_a": image_a, "image_b": image_b,
            "score_original": score_original, "score_foreground": score_foreground, "score_background": 0.5}


def _decompose(world, *, role="HOLDOUT", replicates=10, seed=q1.DEFAULT_SEED, holdout=None):
    if role == "HOLDOUT" and holdout is None:
        holdout = _holdout_document(world)
    return q1.decompose_q1(**world, holdout_diagnostic_doc=holdout, role=role, seed=seed, replicates=replicates)


def _hand_attributable_world():
    """SAME identity pairs: 10 (LEFT, LEFT) with 2 false splits, 10 (LEFT, RIGHT) with 4 false splits."""
    images, pairs = {}, []
    for index in range(10):
        images[f"h{index}_a"] = ("HOLDOUT", f"h{index}", "snpa", f"trap_h{index}", "L")
        images[f"h{index}_b"] = ("HOLDOUT", f"h{index}", "snpa", f"trap_h{index}", "L")
        pairs.append(_pair("HOLDOUT", "SAME_IDENTITY", f"h{index}_a", f"h{index}_b",
                           score=BELOW if index < 2 else ABOVE))
    for index in range(10):
        images[f"g{index}_a"] = ("HOLDOUT", f"g{index}", "snpa", f"trap_g{index}", "L")
        images[f"g{index}_b"] = ("HOLDOUT", f"g{index}", "snpa", f"trap_g{index}", "R")
        pairs.append(_pair("HOLDOUT", "SAME_IDENTITY", f"g{index}_a", f"g{index}_b",
                           score=BELOW if index < 4 else ABOVE))
    return _world(images, pairs)


# Attributable fraction and its definitions.

def test_attributable_fraction_matches_hand_computation():
    # E0 = 20 pairs * (2 / 10) = 4 expected errors; E = 2 + 4 = 6; AF = (6 - 4) / 6.
    value, reason = q1.attributable_fraction([10, 10, 0], [2, 4, 0])
    assert value == pytest.approx(1 / 3)
    assert reason is None


def test_rate_ratio_is_unchanged_by_category_mix_while_attributable_fraction_moves():
    # OPPOSITE rate 0.4 against SAME rate 0.2 gives ratio 2 at any mix; AF moves with the OPPOSITE share.
    errors_a, pairs_a = np.array([2.0, 4.0, 0.0]), np.array([10.0, 10.0, 0.0])
    errors_b, pairs_b = np.array([2.0, 40.0, 0.0]), np.array([10.0, 100.0, 0.0])
    assert q1._rate_ratio(errors_a, pairs_a, 1) == pytest.approx(2.0)
    assert q1._rate_ratio(errors_b, pairs_b, 1) == pytest.approx(2.0)
    assert q1.attributable_fraction(pairs_a, errors_a)[0] != pytest.approx(q1.attributable_fraction(pairs_b, errors_b)[0])
    assert q1._rate_ratio(np.array([0.0, 4.0, 0.0]), pairs_a, 1) is None


def test_attributable_fraction_is_negative_when_non_same_rates_are_lower():
    # SAME rate 0.4 is above the overall rate 0.25, so the observed count is below E0 = 8.
    value, _ = q1.attributable_fraction([10, 10, 0], [4, 1, 0])
    assert value == pytest.approx(-0.6)


def test_excess_is_unchanged_by_duplicating_a_same_rate_category_and_fraction_by_whole_population():
    # Duplicating a category whose rate equals the SAME_FLANK rate leaves the excess E - E0 unchanged; E is the
    # denominator, so the fraction itself changes. Duplicating the whole population leaves the fraction unchanged.
    base_n, base_e = [10, 10, 0], [2, 4, 0]
    duplicated_n, duplicated_e = [10, 10, 10], [2, 4, 2]
    base_excess = np.sum(base_e) - q1.expected_errors(base_n, base_e)[0]
    duplicated_excess = np.sum(duplicated_e) - q1.expected_errors(duplicated_n, duplicated_e)[0]
    assert duplicated_excess == pytest.approx(base_excess)
    doubled, _ = q1.attributable_fraction([20, 20, 0], [4, 8, 0])
    assert doubled == pytest.approx(1 / 3)


def test_standardized_expected_errors_null_when_a_stratum_lacks_same_flank():
    value, reason = q1.standardized_expected_errors([[5, 0, 0], [0, 0, 5]], [[1, 0, 0], [0, 0, 1]], ["a", "b"])
    assert value is None
    assert reason == "STRATUM_WITHOUT_SAME_FLANK: b"


def test_standardized_expected_errors_sums_each_stratum_with_its_own_rate():
    # Stratum a: 5 pairs at rate 0.2 -> 1; stratum b: 5 pairs at rate 0.4 -> 2; E0 = 3.
    value, reason = q1.standardized_expected_errors([[5, 0, 0], [5, 0, 0]], [[1, 0, 0], [2, 0, 0]], ["a", "b"])
    assert value == pytest.approx(3.0)
    assert reason is None


def test_hand_world_attributable_fraction_and_one_hot_forms_agree():
    report = _decompose(_hand_attributable_world())
    block = report["error_types"]["FALSE_SPLIT"]
    estimates = block["estimates"]
    assert estimates["rates"]["most_probable"]["SAME_FLANK"] == pytest.approx(0.2)
    assert estimates["rates"]["most_probable"]["OPPOSITE_FLANK"] == pytest.approx(0.4)
    assert estimates["rates"]["most_probable"]["LIMITED"] is None
    assert estimates["attributable_fraction"]["crude"]["most_probable"] == pytest.approx(1 / 3)
    assert estimates["attributable_fraction"]["source_standardized"]["most_probable"] == pytest.approx(1 / 3)
    for category in q1.CATEGORIES:
        expected = estimates["rates"]["expected"][category]
        assert expected == estimates["rates"]["most_probable"][category]
    assert block["misclassification_correction"]["status"] == "OK"
    assert block["estimates"]["misclassification_corrected"]["attributable_fraction"] == pytest.approx(1 / 3)


# Misclassification correction.

def test_correction_recovers_true_counts_exactly():
    matrix = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
    true_counts = np.array([12.0, 5.0, 9.0])
    observed = matrix.T @ true_counts
    np.testing.assert_allclose(q1.corrected_counts(matrix, observed), true_counts)


def test_singular_misclassification_matrix_is_rejected():
    with pytest.raises(ValueError, match="singular"):
        q1._checked_matrix(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))


def test_correction_is_unstable_with_null_values_when_a_count_is_negative():
    # M^T t = o with o = (1, 0, 0) gives t = (2, -1, 0): a negative category count.
    matrix = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    pairs = SimpleNamespace(category=np.array([0]))
    cls = np.array([True])
    err = np.array([True])
    result = q1._correction(pairs, cls, err, np.ones(1), matrix)
    assert result["status"] == "UNSTABLE"
    assert result["corrected_counts"] is None
    assert result["attributable_fraction"] is None
    assert all(rate is None for rate in result["corrected_rates"].values())
    assert result["min_corrected_count"] == pytest.approx(-1.0)


def test_correction_is_ok_for_identity_matrix():
    pairs = SimpleNamespace(category=np.array([0, 0, 1, 2]))
    cls = np.ones(4, dtype=bool)
    err = np.array([True, False, True, False])
    result = q1._correction(pairs, cls, err, np.ones(4), np.eye(3))
    assert result["status"] == "OK"
    assert result["corrected_counts"]["errors"] == pytest.approx([1.0, 1.0, 0.0])
    assert result["corrected_counts"]["all"] == pytest.approx([2.0, 1.0, 1.0])


# Margin-matched reversal control.

def _symmetric_arrays(n, seed, pulled=0.0):
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.0, 0.2, size=n)
    error = rng.random(n) < 0.5
    score = np.where(error, THRESHOLD - distance, THRESHOLD + distance)
    foreground = score + rng.normal(0.0, 0.1, size=n)
    if pulled:
        pulled_errors = error & (rng.random(n) < pulled)
        foreground = np.where(pulled_errors, THRESHOLD + 0.01, foreground)
    return np.abs(score - THRESHOLD), error, foreground


def _net_reversal(distance, error, foreground):
    reversed_ = error & (foreground >= THRESHOLD)
    broken = ~error & (foreground < THRESHOLD)
    bins, _ = q1.margin_bins(distance, error, np.ones(distance.size, dtype=bool))
    summary = q1.reversal_summary(bins, error, reversed_, broken, np.ones(distance.size))
    return (summary["reversed_covered"] - summary["expected_broken"]) / summary["errors_covered"]


def test_margin_matched_net_reversal_is_near_zero_under_symmetric_noise():
    net = _net_reversal(*_symmetric_arrays(40000, seed=3))
    assert abs(net) < 0.02


def test_margin_matched_net_reversal_is_positive_when_errors_are_pulled_to_the_correct_side():
    net = _net_reversal(*_symmetric_arrays(40000, seed=3, pulled=0.3))
    assert net > 0.1


def _noise_world(n, *, same, shift, seed, same_trap_drop=0.0):
    """HOLDOUT pairs scored around the threshold; fg = score + shift + noise, plus a drop for same-trap pairs."""
    rng = np.random.default_rng(seed)
    images, pairs = {}, []
    for index in range(n):
        same_trap = not same and index % 2 == 0
        trap_a, trap_b = (f"t{index}", f"t{index}") if same_trap else (f"t{index}a", f"t{index}b")
        identity_b = f"id{index}" if same else f"other{index}"
        images[f"p{index}_a"] = ("HOLDOUT", f"id{index}", "snpa", trap_a, "L")
        images[f"p{index}_b"] = ("HOLDOUT", identity_b, "snpa", trap_b, "L")
        score = THRESHOLD + rng.uniform(-0.2, 0.2)
        foreground = score + shift + rng.normal(0.0, 0.05) - (same_trap_drop if same_trap else 0.0)
        pairs.append(_pair("HOLDOUT", "SAME_IDENTITY" if same else "DIFFERENT_IDENTITY",
                           f"p{index}_a", f"p{index}_b", score=score, foreground=foreground))
    return _world(images, pairs, foreground_shift=shift)


def test_matched_threshold_follows_the_tune_reference_rows():
    world = _noise_world(10, same=True, shift=0.2, seed=1)
    threshold, fraction = q1.matched_threshold(world["counterfactual_doc"])
    assert fraction == pytest.approx(0.5)
    assert threshold == pytest.approx(THRESHOLD + 0.2)


def test_uniform_fill_shift_creates_no_net_reversal_at_t_fg_but_does_at_the_original_threshold():
    report = _decompose(_noise_world(3000, same=True, shift=0.2, seed=5), replicates=2)
    estimates = report["error_types"]["FALSE_SPLIT"]["estimates"]
    assert abs(estimates["reversal"]["POOLED"]["net"]) < 0.05
    assert estimates["reversal_at_original_threshold"]["net"] > 0.3
    assert report["error_types"]["FALSE_SPLIT"]["reversal_status"]["status"] == "DESCRIPTIVE_ONLY"


def _contrast_world(*, same_count, diff_count, background=0.0, seed=11):
    """HOLDOUT world with diff_count different-trap main pairs and same_count same-trap diagnostic pairs.

    s_orig = truth + noise and s_fg = truth + 0.045 + noise, with independent normal noise. Same-trap pairs have a
    higher truth mean, which cancels in the contrast; background is added to their s_orig only.
    """
    rng = np.random.default_rng(seed)
    images, pairs, diagnostics = {}, [], []
    for index in range(diff_count):
        images[f"m{index}_a"] = ("HOLDOUT", f"mA{index}", "snpa", f"tm{index}a", "L")
        images[f"m{index}_b"] = ("HOLDOUT", f"mB{index}", "snpa", f"tm{index}b", "L")
        truth = 0.15 + rng.normal(0.0, 0.05)
        pairs.append(_pair("HOLDOUT", "DIFFERENT_IDENTITY", f"m{index}_a", f"m{index}_b",
                           score=truth + rng.normal(0.0, 0.05), foreground=truth + 0.045 + rng.normal(0.0, 0.05)))
    for index in range(same_count):
        images[f"s{index}_a"] = ("HOLDOUT", f"sA{index}", "snpa", f"ts{index}", "L")
        images[f"s{index}_b"] = ("HOLDOUT", f"sB{index}", "snpa", f"ts{index}", "L")
        truth = 0.30 + rng.normal(0.0, 0.05)
        original = truth + rng.normal(0.0, 0.05) + background
        foreground = truth + 0.045 + rng.normal(0.0, 0.05)
        diagnostics.append(_holdout_pair(index + 1, f"s{index}_a", f"s{index}_b", original, foreground))
    world = _world(images, pairs)
    return world, _holdout_document(world, diagnostics)


def test_contrast_is_null_when_the_fill_shift_is_common_to_both_groups():
    world, holdout = _contrast_world(same_count=5000, diff_count=5000)
    shared = _decompose(world, replicates=3, holdout=holdout)["background"]["shared_background"]
    assert shared["pairs"]["same_trap"] == {"main": 0, "diagnostic": 5000}
    assert abs(shared["estimates"]["D_bg"]) < 0.005


def test_injected_background_on_same_trap_original_scores_appears_as_minus_b():
    background = 0.03
    world, holdout = _contrast_world(same_count=5000, diff_count=5000, background=background)
    shared = _decompose(world, replicates=3, holdout=holdout)["background"]["shared_background"]
    assert shared["estimates"]["D_bg"] == pytest.approx(-background, abs=0.005)


def test_corroborating_contrasts_use_main_pairs_by_identity_class_and_source():
    images, pairs = {}, []
    for index, (same, same_trap, stratum, shift) in enumerate([
            (True, True, "snpa", 0.01), (True, False, "snpa", 0.05),
            (False, False, "snpa", 0.04), (False, False, "CROSS_SOURCE", 0.07)]):
        trap_b = f"t{index}" if same_trap else f"t{index}b"
        images[f"c{index}_a"] = ("HOLDOUT", f"cA{index}", "snpa", f"t{index}", "L")
        images[f"c{index}_b"] = ("HOLDOUT", f"cA{index}" if same else f"cB{index}", "snpa", trap_b, "L")
        pairs.append(_pair("HOLDOUT", "SAME_IDENTITY" if same else "DIFFERENT_IDENTITY", f"c{index}_a", f"c{index}_b",
                           score=0.3, foreground=0.3 + shift, stratum=stratum))
    world = _world(images, pairs)
    holdout = _holdout_document(world, [_holdout_pair(1, "c0_a", "c0_b", 0.3, 0.3)])
    estimates = _decompose(world, replicates=2, holdout=holdout)["background"]["shared_background"]["estimates"]
    assert estimates["same_identity_contrast"] == pytest.approx(0.01 - 0.05)
    assert estimates["placebo_source_contrast"] == pytest.approx(0.04 - 0.07)


@pytest.mark.parametrize(("d_bg", "interval", "status"), [
    (-0.02, [-0.03, -0.001], "ESTABLISHED"),
    (-0.02, [-0.03, 0.0], "NOT_ESTABLISHED"),
    (0.01, [0.001, 0.02], "NOT_ESTABLISHED"),
    (-0.02, None, "NOT_ESTABLISHED"),
    (None, None, "UNDEFINED"),
])
def test_shared_background_status_follows_the_d_bg_interval_only(d_bg, interval, status):
    assert q1._shared_background_status(d_bg, interval) == status


def test_merge_rate_contrast_can_be_nonzero_without_background_so_it_does_not_set_the_status():
    world, holdout = _contrast_world(same_count=5000, diff_count=5000, background=0.0)
    shared = _decompose(world, replicates=50, holdout=holdout)["background"]["shared_background"]
    assert abs(shared["estimates"]["D_bg"]) < 0.005
    assert shared["status"] != "ESTABLISHED"


def test_shared_background_is_undefined_when_a_group_has_no_pairs():
    report = _decompose(_hand_attributable_world())
    shared = report["background"]["shared_background"]
    assert shared["status"] == "UNDEFINED"
    assert shared["estimates"]["D_bg"] is None
    assert shared["estimates"]["merge_rate_contrast"] is None


def test_reversed_different_trap_false_merge_is_residual_and_same_trap_false_merge_is_background():
    images = {
        "xa": ("HOLDOUT", "xA", "snpa", "t_x_a", "L"), "xb": ("HOLDOUT", "xB", "snpa", "t_x_b", "L"),
        "ya": ("HOLDOUT", "yA", "snpa", "t_y", "L"), "yb": ("HOLDOUT", "yB", "snpa", "t_y", "L"),
    }
    pairs = [
        _pair("HOLDOUT", "DIFFERENT_IDENTITY", "xa", "xb", score=ABOVE, foreground=BELOW),   # reversed, residual
        _pair("HOLDOUT", "DIFFERENT_IDENTITY", "ya", "yb", score=ABOVE, foreground=ABOVE),   # same trap
    ]
    merge = _decompose(_world(images, pairs))["error_types"]["FALSE_MERGE"]
    assert merge["decomposition_counts"] == {"evidence_limited": 0, "background_associated": 1, "residual": 1}
    assert merge["cross_table"]["not_evidence_limited_and_background"] == 1
    assert merge["cross_table"]["not_evidence_limited_not_background"] == 1


def test_holdout_requires_its_diagnostic_document_and_other_roles_reject_it():
    world = _hand_attributable_world()
    with pytest.raises(ValueError, match="requires holdout_diagnostic_doc"):
        q1.decompose_q1(**world, holdout_diagnostic_doc=None, role="HOLDOUT", seed=q1.DEFAULT_SEED, replicates=2)
    with pytest.raises(ValueError, match="accepted only for role HOLDOUT"):
        _decompose(world, role="TUNE", holdout=_holdout_document(world))


def test_holdout_diagnostic_scores_from_another_plan_are_refused():
    world = _hand_attributable_world()
    stale = {**_holdout_document(world), "plan_sha256": "0" * 64}
    with pytest.raises(ValueError, match="not produced from this plan"):
        _decompose(world, holdout=stale)


def test_contrast_pairs_with_identities_absent_from_main_pairs_still_receive_bootstrap_weight():
    images = {
        "xa": ("HOLDOUT", "xA", "snpa", "t_x_a", "L"), "xb": ("HOLDOUT", "xB", "snpa", "t_x_b", "L"),
        "sa": ("HOLDOUT", "sA", "snpa", "t_s", "L"), "sb": ("HOLDOUT", "sB", "snpa", "t_s", "L"),
    }
    pairs = [_pair("HOLDOUT", "DIFFERENT_IDENTITY", "xa", "xb", score=0.2, foreground=0.2)]
    world = _world(images, pairs)
    holdout = _holdout_document(world, [_holdout_pair(1, "sa", "sb", 0.2, 0.3)])
    report = _decompose(world, replicates=200, holdout=holdout)
    assert report["background"]["shared_background"]["estimates"]["D_bg"] == pytest.approx(0.1)
    d_bg = report["uncertainty"]["statistics"]["SHARED_BACKGROUND/D_bg"]
    assert d_bg["defined_replicates"] > 0
    assert d_bg["defined_replicates"] + d_bg["undefined_replicates"] == 200


def test_fit_diagnostics_come_from_the_counterfactual_scores_matched_by_plan_pair_id():
    images = {"fd1": ("FIT", "fD1", "snpa", "t_fd", "L"), "fd2": ("FIT", "fD2", "snpa", "t_fd", "L"),
              "fd3": ("FIT", "fD3", "snpa", "t_fd", "L"), "fe": ("FIT", "fE", "snpa", "t_fe", "L")}
    pairs = [_pair("FIT", "DIFFERENT_IDENTITY", "fit_l", "fit_r", score=0.2, foreground=0.2)]
    diagnostics = [("FIT", "fd1", "fd2", 0.2, 0.3), ("FIT", "fd1", "fd3", 0.4, 0.5)]
    world = _world(images, pairs, diagnostics=diagnostics)
    shared = _decompose(world, role="FIT", replicates=2)["background"]["shared_background"]
    assert shared["pairs"]["same_trap"] == {"main": 0, "diagnostic": 2}
    assert shared["estimates"]["groups"]["same_trap"]["mean_score_original"] == pytest.approx(0.3)
    assert shared["estimates"]["groups"]["same_trap"]["mean_score_foreground"] == pytest.approx(0.4)
    assert shared["estimates"]["D_bg"] == pytest.approx(0.1)
    world["counterfactual_doc"]["diagnostic_pairs"].pop()
    with pytest.raises(ValueError, match="lacks counterfactual scores"):
        _decompose(world, role="FIT", replicates=2)


def test_margin_bins_are_left_closed_with_the_last_bin_open_above():
    errors = np.arange(10, dtype=float)
    edges_expected = np.quantile(errors, q1.DECILE_LEVELS)
    # A non-error member sitting exactly on the first decile edge falls into the bin that starts at that edge.
    distance = np.append(errors, edges_expected[0])
    error = np.append(np.ones(10, dtype=bool), False)
    bins, edges = q1.margin_bins(distance, error, np.ones(11, dtype=bool))
    assert edges == pytest.approx(list(edges_expected))
    assert bins[-1] == 1
    assert bins[0] == 0
    assert bins[9] == 9


# Background, precedence and cross table on a hand-built case.

def test_precedence_and_cross_table_on_hand_built_case():
    images = {
        "sr_a": ("HOLDOUT", "sR", "snpa", "t_sr_a", "L"), "sr_b": ("HOLDOUT", "sR", "snpa", "t_sr_b", "L"),
        "sv_a": ("HOLDOUT", "sV", "snpa", "t_sv_a", "L"), "sv_b": ("HOLDOUT", "sV", "snpa", "t_sv_b", "L"),
        "sw_a": ("HOLDOUT", "sW", "snpa", "t_sw_a", "L"), "sw_b": ("HOLDOUT", "sW", "snpa", "t_sw_b", "R"),
        "sx_a": ("HOLDOUT", "sX", "snpa", "t_sx_a", "L"), "sx_b": ("HOLDOUT", "sX", "snpa", "t_sx_b", "F"),
        "da": ("HOLDOUT", "dA", "snpa", "t_shared", "L"), "db": ("HOLDOUT", "dB", "snpa", "t_shared", "L"),
        "dc": ("HOLDOUT", "dC", "snpa", "t_dc", "L"), "dd": ("HOLDOUT", "dD", "snpa", "t_dd", "L"),
        "de": ("HOLDOUT", "dE", "snpa", "t_de", "L"), "df": ("HOLDOUT", "dF", "snpa", "t_df", "R"),
    }
    pairs = [
        _pair("HOLDOUT", "SAME_IDENTITY", "sr_a", "sr_b", score=BELOW, foreground=BELOW),      # residual
        _pair("HOLDOUT", "SAME_IDENTITY", "sv_a", "sv_b", score=BELOW, foreground=ABOVE),      # reversed, residual
        _pair("HOLDOUT", "SAME_IDENTITY", "sw_a", "sw_b", score=BELOW, foreground=ABOVE),      # OPP, reversed
        _pair("HOLDOUT", "SAME_IDENTITY", "sx_a", "sx_b", score=BELOW, foreground=BELOW),      # LIMITED
        _pair("HOLDOUT", "DIFFERENT_IDENTITY", "da", "db", score=ABOVE, foreground=ABOVE),     # same trap
        _pair("HOLDOUT", "DIFFERENT_IDENTITY", "dc", "dd", score=ABOVE, foreground=ABOVE),     # residual
        _pair("HOLDOUT", "DIFFERENT_IDENTITY", "de", "df", score=ABOVE, foreground=ABOVE),     # OPP
    ]
    report = _decompose(_world(images, pairs))
    split, merge = report["error_types"]["FALSE_SPLIT"], report["error_types"]["FALSE_MERGE"]
    # Reversal does not set the background flag, and false splits cannot be same-trap false merges: sv is residual.
    assert split["decomposition_counts"] == {"evidence_limited": 2, "background_associated": 0, "residual": 2}
    assert split["cross_table"] == {"evidence_limited_and_background": 0, "evidence_limited_not_background": 2,
                                    "not_evidence_limited_and_background": 0,
                                    "not_evidence_limited_not_background": 2}
    assert merge["decomposition_counts"] == {"evidence_limited": 1, "background_associated": 1, "residual": 1}
    assert merge["cross_table"] == {"evidence_limited_and_background": 0, "evidence_limited_not_background": 1,
                                    "not_evidence_limited_and_background": 1,
                                    "not_evidence_limited_not_background": 1}
    assert report["background"]["trap_criterion"]["same_trap_false_merges"] == 1
    assert split["estimates"]["decomposition_fractions"]["evidence_limited"] == pytest.approx(0.5)


# Sharpness check, validation and determinism.

def test_sharpness_threshold_uses_fit_images_only():
    world = _hand_attributable_world()
    sharpness = {"fit_l": 1.0, "fit_r": 3.0}
    world["sharpness"] = {**world["sharpness"], **sharpness}
    for name in world["sharpness"]:
        if name.startswith(("h", "g")):
            world["sharpness"][name] = 100.0
    report = _decompose(world)
    assert report["p2_sharpness"]["threshold"] == pytest.approx(np.quantile([1.0, 3.0], 2 / 3))
    assert report["p2_sharpness"]["fit_images_with_value"] == 2


def test_score_original_mismatch_raises():
    world = _hand_attributable_world()
    world["counterfactual_doc"]["pairs"][0]["score_original"] += 1e-6
    with pytest.raises(ValueError, match="score_original"):
        _decompose(world)


def test_unadopted_predictions_raise():
    with pytest.raises(ValueError, match="not adopted"):
        _decompose(_world(DEFAULT_IMAGES, [], adopted=False))


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    first = _decompose(_hand_attributable_world(), replicates=25)
    second = _decompose(_hand_attributable_world(), replicates=25)
    assert first["uncertainty"] == second["uncertainty"]
    interval = first["uncertainty"]["statistics"]["FALSE_SPLIT/attributable_fraction/crude/most_probable"]
    assert interval["defined_replicates"] + interval["undefined_replicates"] == 25
    assert interval["point"] == pytest.approx(1 / 3)


# Command line.

def _environment():
    return {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}


def _write_inputs(folder: Path, world: dict) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "plan": folder / "plan.json", "scores": folder / "scores.json",
        "counterfactual_scores": folder / "counterfactual_scores.json", "predictions": folder / "predictions.json",
        "labels": folder / "labels.json", "targets": folder / "targets.json",
        "holdout_diagnostic": folder / "holdout_diagnostic_scores.json",
    }
    documents = {
        "plan": world["plan"], "scores": world["scores_doc"], "counterfactual_scores": world["counterfactual_doc"],
        "predictions": world["predictions_doc"], "labels": world["labels_doc"], "targets": world["targets_doc"],
        "holdout_diagnostic": _holdout_document(world),
    }
    for key, path in paths.items():
        path.write_text(json.dumps(documents[key]), encoding="utf-8")
    features = folder / "features"
    features.mkdir()
    digest = plan_sha256(world["plan"])
    bindings = {name: {"quality": {"value": value}} for name, value in world["sharpness"].items()}
    (features / "shard_0.json").write_text(json.dumps({"plan_sha256": digest, "bindings": bindings}), encoding="utf-8")
    paths["features"] = features
    return paths


def _cli_arguments(paths: dict[str, Path], output: Path, role: str = "HOLDOUT") -> list[str]:
    return [sys.executable, str(SCRIPT), "--role", role, "--replicates", "10", "--output", str(output),
            "--plan", str(paths["plan"]), "--scores", str(paths["scores"]),
            "--counterfactual-scores", str(paths["counterfactual_scores"]), "--features", str(paths["features"]),
            "--predictions", str(paths["predictions"]), "--labels", str(paths["labels"]),
            "--targets", str(paths["targets"]),
            *(["--holdout-diagnostic", str(paths["holdout_diagnostic"]), "--confirm-one-time-holdout"]
              if role == "HOLDOUT" else [])]


def test_holdout_cli_refuses_without_confirmation_before_reading_scores(tmp_path):
    missing = tmp_path / "missing_scores.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--role", "HOLDOUT", "--scores", str(missing),
         "--output", str(tmp_path / "out.json")],
        capture_output=True, text=True, env=_environment(), cwd=ROOT,
    )
    assert completed.returncode != 0
    assert "--confirm-one-time-holdout" in completed.stderr
    assert "FileNotFoundError" not in completed.stderr
    assert not (tmp_path / "out.json").exists()


def test_cli_writes_report_with_provenance_and_refuses_to_overwrite(tmp_path):
    paths = _write_inputs(tmp_path / "world", _hand_attributable_world())
    output = tmp_path / "out" / "HOLDOUT.json"
    completed = subprocess.run(_cli_arguments(paths, output), capture_output=True, text=True,
                               env=_environment(), cwd=ROOT)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == q1.REPORT_SCHEMA
    assert report["role"] == "HOLDOUT"
    provenance = report["provenance"]
    assert provenance["seed"] == q1.DEFAULT_SEED
    assert provenance["replicates"] == 10
    assert set(provenance["inputs"]) >= {"plan", "scores", "counterfactual_scores", "predictions", "labels",
                                         "targets", "shard_records", "holdout_diagnostic"}
    assert provenance["inputs"]["shard_records"]["sha256"].keys() == {"shard_0.json"}
    assert provenance["inputs"]["holdout_diagnostic"]["sha256"] == sha256_file(paths["holdout_diagnostic"])
    assert report["background"]["shared_background"]["status"] == "UNDEFINED"
    assert report["error_types"]["FALSE_SPLIT"]["estimates"]["attributable_fraction"]["crude"]["most_probable"] \
        == pytest.approx(1 / 3)
    again = subprocess.run(_cli_arguments(paths, output), capture_output=True, text=True,
                           env=_environment(), cwd=ROOT)
    assert again.returncode != 0
    assert "refusing to overwrite" in again.stderr
