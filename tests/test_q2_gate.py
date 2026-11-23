from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pferi import q2_gate as q2
from pferi.pair_scoring import PLAN_SCHEMA, SCORES_SCHEMA, plan_sha256
from pferi.side_estimator import ADOPTED, OUT_OF_FOLD_SCHEMA, PREDICTIONS_SCHEMA, SIDE_CLASSES


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/compare_gates.py"
THRESHOLD = q2.THRESHOLD
ABOVE = THRESHOLD + 0.1
BELOW = 0.0
PROFILE_INDEX = {"L": 0, "R": 1, "F": 2}
LAMBDA = {"side": 1.0, "visibility": 1.0, "flank": 1.0}


def _table(same, score, *, category=None, flank=None, sharpness=None, stratum=None):
    same = np.asarray(same, dtype=bool)
    count = same.size
    identity_b = [f"I{index}" if same[index] else f"J{index}" for index in range(count)]
    return q2.PairTable(
        pair_id=np.array([f"p{index:04d}" for index in range(count)]),
        same=same,
        score=np.asarray(score, dtype=float),
        stratum=np.array(stratum if stratum is not None else ["snpa"] * count),
        identity_a=np.array([f"I{index}" for index in range(count)]),
        identity_b=np.array(identity_b),
        category=np.zeros(count, dtype=int) if category is None else np.asarray(category, dtype=int),
        weaker_flank=np.ones(count) if flank is None else np.asarray(flank, dtype=float),
        weaker_sharpness=np.full(count, np.nan) if sharpness is None else np.asarray(sharpness, dtype=float),
    )


def _random_posterior_world(rng, count):
    same = rng.random(count) < 0.5
    proposal = same | (rng.random(count) < 0.25)
    score = np.where(proposal, ABOVE, BELOW)
    probability = np.clip(0.15 + 0.7 * same + 0.15 * rng.standard_normal(count), 0.0, 1.0)
    probability = np.round(probability, 1)
    values = np.where(proposal, probability, 1.0 - probability)
    return _table(same, score), values


def _metrics(accept, table):
    """Accepted pair count if the accepted set meets both limits and has both identity classes, else None."""
    same, proposal = table.same, table.proposal_same
    accepted_same = int((accept & same).sum())
    accepted_diff = int((accept & ~same).sum())
    if accepted_same < 1 or accepted_diff < 1:
        return None
    false_merge = int((accept & ~same & proposal).sum()) / accepted_diff
    false_split = int((accept & same & ~proposal).sum()) / accepted_same
    if false_merge > q2.FMR_LIMIT or false_split > q2.FSR_LIMIT:
        return None
    return int(accept.sum())


def _brute_two_thresholds(values, table):
    proposal = table.proposal_same
    best = None
    for t_same in sorted(set(values[proposal].tolist())) + [math.inf]:
        for t_diff in sorted(set(values[~proposal].tolist())) + [math.inf]:
            accept = np.where(proposal, values >= t_same, values >= t_diff)
            count = _metrics(accept, table)
            if count is None:
                continue
            key = (count, t_same, t_diff)
            if best is None or key > best[0]:
                best = (key, t_same, t_diff)
    return best


def _brute_one_threshold(values, table):
    best = None
    for threshold in sorted(set(values[~np.isnan(values)].tolist())) + [math.inf]:
        count = _metrics(values >= threshold, table)
        if count is None:
            continue
        key = (count, threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    return best


# Isotonic calibration and step prediction.

def test_isotonic_merges_tied_scores_pools_violators_and_steps_outside_the_range():
    scores = np.array([0.2, 0.2, 0.5, 0.5, 0.5, 0.9])
    targets = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    fit = q2.isotonic_fit(scores, targets)
    # Tied scores form blocks (0.2: 1 of 2 same; 0.5: 1 of 3 same). The 0.2 block exceeds the 0.5 block, so they pool
    # to 2 of 5. The 0.9 block stays at 1. Scores below the first block use its value.
    predicted = q2.isotonic_predict(fit, np.array([-1.0, 0.2, 0.4, 0.5, 0.9, 5.0]))
    assert predicted.tolist() == pytest.approx([0.4, 0.4, 0.4, 0.4, 1.0, 1.0])
    grid = q2.isotonic_predict(fit, np.linspace(0.0, 1.0, 101))
    assert np.all(np.diff(grid) >= 0)


def test_isotonic_matches_hand_pav_on_distinct_scores():
    fit = q2.isotonic_fit(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.0, 1.0, 0.0]))
    # Scores 1 and 2 pool to 0.5. Scores 3 and 4 also pool to 0.5, which does not exceed the block before, so the
    # blocks stay separate and start at 1 and 3.
    assert fit[0].tolist() == [1.0, 3.0]
    assert fit[1].tolist() == pytest.approx([0.5, 0.5])


# Two-threshold and single-threshold selection.

@pytest.mark.parametrize("seed", range(12))
def test_two_threshold_selection_matches_brute_force_including_tie_break(seed):
    table, values = _random_posterior_world(np.random.default_rng(seed), 60)
    rule = q2.select_rule(q2.POSTERIOR, values, table)
    expected = _brute_two_thresholds(values, table)
    if expected is None:
        assert rule["status"] == q2.INFEASIBLE
        return
    count, t_same, t_diff = expected[0]
    assert rule["status"] == q2.SELECTED
    assert (rule["t_same"], rule["t_diff"]) == (t_same, t_diff)
    assert int(q2.accepted(q2.POSTERIOR, rule, values, table).sum()) == count


def test_random_worlds_contain_feasible_cases_so_the_brute_force_check_is_not_vacuous():
    statuses = []
    for seed in range(12):
        table, values = _random_posterior_world(np.random.default_rng(seed), 60)
        statuses.append(q2.select_rule(q2.POSTERIOR, values, table)["status"])
    assert statuses.count(q2.SELECTED) >= 6


@pytest.mark.parametrize("seed", range(6))
def test_single_threshold_selection_matches_brute_force_with_unknown_values(seed):
    rng = np.random.default_rng(100 + seed)
    table, _ = _random_posterior_world(rng, 60)
    values = np.round(rng.random(60) * 0.5 + 0.5 * table.same, 1)
    values[rng.random(60) < 0.2] = np.nan
    rule = q2.select_rule(q2.VALUE, values, table)
    expected = _brute_one_threshold(values, table)
    if expected is None:
        assert rule["status"] == q2.INFEASIBLE
        return
    assert rule["status"] == q2.SELECTED
    assert rule["threshold"] == expected[1]
    assert int(q2.accepted(q2.VALUE, rule, values, table).sum()) == expected[0][0]


def test_no_rule_meeting_both_limits_is_infeasible_and_accepts_nothing():
    table = _table([True, False], [BELOW, ABOVE])
    values = np.array([0.5, 0.5])
    rule = q2.select_rule(q2.POSTERIOR, values, table)
    assert rule["status"] == q2.INFEASIBLE
    assert not q2.accepted(q2.POSTERIOR, rule, values, table).any()


# Frozen rules and grouped calibration.

def test_rule_chosen_on_tune_is_unchanged_when_evaluated_labels_change():
    table, values = _random_posterior_world(np.random.default_rng(3), 60)
    flipped = _table(~table.same, table.score)
    methods = {
        "d": q2.Method(label="d", kind=q2.POSTERIOR, status=q2.PRIMARY, tune=values, evaluated=values),
        "a": q2.Method(label="a", kind=q2.POSTERIOR, status=q2.DECISION_COMPARATOR, tune=values, evaluated=values),
    }
    original = q2.evaluate_gates(tune=table, evaluated=table, methods=methods, role="HOLDOUT", replicates=5)
    changed = q2.evaluate_gates(tune=table, evaluated=flipped, methods=methods, role="HOLDOUT", replicates=5)
    assert changed["methods"]["d"]["rule"] == original["methods"]["d"]["rule"]
    assert changed["methods"]["d"]["tune_in_sample"] == original["methods"]["d"]["tune_in_sample"]
    assert changed["methods"]["d"]["evaluation"]["false_merges"] \
        != original["methods"]["d"]["evaluation"]["false_merges"]


def test_extra_method_arrays_join_the_comparison_without_changing_the_primary():
    table, values = _random_posterior_world(np.random.default_rng(5), 60)
    base = {"d": q2.Method(label="d", kind=q2.POSTERIOR, status=q2.PRIMARY, tune=values, evaluated=values)}
    extra = {**base, "e": q2.Method(label="e", kind=q2.POSTERIOR, status=q2.DECISION_COMPARATOR,
                                    tune=values, evaluated=values)}
    report = q2.evaluate_gates(tune=table, evaluated=table, methods=extra, role="TUNE", replicates=5)
    assert report["decision_comparators"] == ["e"]
    assert "e" in report["bootstrap"]["pooled_coverage_difference"]
    assert report["methods"]["d"]["rule"] == q2.evaluate_gates(
        tune=table, evaluated=table, methods=base, role="TUNE", replicates=5)["methods"]["d"]["rule"]


def test_grouped_calibration_beats_pooled_calibration_when_one_group_scores_different_pairs_high():
    # Pooled posteriors at score 0.9 mix 40 same-identity pairs with 20 different-identity pairs (LIMITED), so no
    # threshold meets the false-merge limit. Calibrating per category keeps the same-identity groups and rejects
    # the LIMITED pairs.
    same = [True] * 20 + [False] * 20 + [True] * 20 + [False] * 20 + [False] * 20 + [False] * 20
    score = [ABOVE] * 20 + [BELOW] * 20 + [ABOVE] * 20 + [BELOW] * 20 + [ABOVE] * 20 + [BELOW] * 20
    category = [0] * 40 + [1] * 40 + [2] * 40
    flank = [0.1] * 40 + [0.5] * 40 + [0.9] * 40
    table = _table(same, score, category=category, flank=flank)
    methods = q2.build_methods(table, table, table)
    report = q2.evaluate_gates(tune=table, evaluated=table, methods=methods, role="TUNE", replicates=5)
    assert methods["d"].details["fit_pairs_per_group"] == [40, 40, 40]
    assert report["methods"]["a"]["rule"]["status"] == q2.INFEASIBLE
    assert report["methods"]["d"]["rule"]["status"] == q2.SELECTED
    assert report["methods"]["d"]["evaluation"]["coverage"] > report["methods"]["a"]["evaluation"]["coverage"]
    assert report["methods"]["d"]["evaluation"]["false_merge_rate"] <= q2.FMR_LIMIT


def test_identifiability_groups_use_fit_tertile_cut_points_not_tune_quantiles():
    fit_flank = np.linspace(0.05, 0.95, 9)
    fit = _table(np.arange(9) % 2 == 0, np.where(np.arange(9) % 2 == 0, ABOVE, BELOW),
                 category=np.arange(9) % 3, flank=fit_flank)
    tune = _table([True, False, True], [ABOVE, BELOW, ABOVE], flank=[0.5, 0.9, 0.99])
    methods = q2.build_methods(fit, tune, tune)
    cuts = np.quantile(fit_flank, q2.FLANK_QUANTILES)
    assert methods["c_prime"].details["flank_cut_points"] == pytest.approx(cuts.tolist())
    assert sum(methods["c_prime"].details["fit_pairs_per_group"]) == 9


# Risk-coverage summaries.

def test_risk_coverage_ranks_by_value_and_keeps_ceiling_of_retained_fraction():
    table = _table([True, False, True], [ABOVE, ABOVE, BELOW])
    curves = q2.risk_coverage(table, np.array([0.2, 0.5, 0.5]))
    kept = {round(point["discard_fraction"], 2): point["kept_pairs"] for point in curves["points"]}
    assert (kept[0.0], kept[0.34], kept[0.67]) == (3, 2, 1)
    first, second = curves["points"][0], curves["points"][34]
    # Rank order: p0001 (diff, proposed SAME), p0002 (same, proposed DIFF), p0000 (same, proposed SAME).
    assert first["false_merge_rate"] == pytest.approx(1.0)
    assert first["false_split_rate"] == pytest.approx(0.5)
    assert second["false_split_rate"] == pytest.approx(1.0)
    assert curves["partial_area_false_split"] is None


# Bootstrap weights.

def test_bootstrap_weight_of_a_same_identity_pair_is_the_squared_multiplicity():
    index_a = np.array([0, 0, 1])
    index_b = np.array([0, 1, 1])
    sums = q2.weighted_sums(np.array([3, 2]), index_a, index_b, np.eye(3))
    assert sums.tolist() == pytest.approx([9.0, 6.0, 4.0])
    point = q2.weighted_sums(np.ones(2, dtype=int), index_a, index_b, np.eye(3))
    assert point.tolist() == pytest.approx(np.eye(3).sum(axis=0).tolist())


# Advance status.

@pytest.mark.parametrize(("kwargs", "expected"), [
    (dict(false_merge_interval=[0.06, 0.08], false_split_interval=[0.01, 0.02],
          difference_intervals={"a": [0.01, 0.02]}, source_differences={"a": {"s": 0.1}}), q2.LIMIT_VIOLATED),
    (dict(false_merge_interval=[0.01, 0.02], false_split_interval=[0.11, 0.12],
          difference_intervals={"a": [0.01, 0.02]}, source_differences={"a": {"s": 0.1}}), q2.LIMIT_VIOLATED),
    (dict(false_merge_interval=[0.01, 0.03], false_split_interval=[0.02, 0.05],
          difference_intervals={"a": [0.01, 0.05], "c_prime": [0.02, 0.06]},
          source_differences={"a": {"x": 0.01, "y": 0.02}, "c_prime": {"x": 0.03, "y": 0.01}}), q2.ADVANCE),
    (dict(false_merge_interval=[0.01, 0.03], false_split_interval=[0.02, 0.05],
          difference_intervals={"a": [0.01, 0.05], "c_prime": [0.02, 0.06]},
          source_differences={"a": {"x": 0.01, "y": -0.02}, "c_prime": {"x": 0.03, "y": 0.01}}), q2.INCONCLUSIVE),
    (dict(false_merge_interval=[0.01, 0.03], false_split_interval=[0.02, 0.05],
          difference_intervals={"a": [-0.01, 0.06]}, source_differences={"a": {"x": 0.01}}), q2.INCONCLUSIVE),
    (dict(false_merge_interval=[0.01, 0.03], false_split_interval=[0.02, 0.05],
          difference_intervals={"a": [-0.04, 0.03]}, source_differences={"a": {"x": 0.01}}), q2.NO_ADVANTAGE),
    (dict(false_merge_interval=None, false_split_interval=[0.02, 0.05],
          difference_intervals={"a": [0.01, 0.02]}, source_differences={"a": {"x": 0.01}}), q2.UNDEFINED),
])
def test_advance_status_branches(kwargs, expected):
    assert q2.advance_status(**kwargs) == expected


def test_failing_per_source_condition_blocks_advance_even_with_positive_pooled_intervals():
    status = q2.advance_status(
        false_merge_interval=[0.01, 0.03], false_split_interval=[0.02, 0.05],
        difference_intervals={"a": [0.01, 0.05]}, source_differences={"a": {"x": 0.01, "y": -0.001}},
    )
    assert status == q2.INCONCLUSIVE


def test_failed_learned_comparator_makes_advance_inconclusive_unless_a_limit_is_violated():
    passing = dict(false_merge_interval=[0.01, 0.03], false_split_interval=[0.02, 0.05],
                   difference_intervals={"a": [0.01, 0.05], "f": [0.02, 0.06]},
                   source_differences={"a": {"x": 0.01, "y": 0.02}, "f": {"x": 0.03, "y": 0.01}})
    assert q2.advance_status(**passing) == q2.ADVANCE
    assert q2.advance_status(**passing, failed_comparators=["f"]) == q2.INCONCLUSIVE
    violated = dict(passing, false_merge_interval=[0.06, 0.07])
    assert q2.advance_status(**violated, failed_comparators=["f"]) == q2.LIMIT_VIOLATED


def test_inconclusive_needs_a_comparison_whose_interval_includes_zero_with_practical_upper_bound():
    status = q2.advance_status(
        false_merge_interval=[0.01, 0.03], false_split_interval=[0.02, 0.05],
        difference_intervals={"a": [0.02, 0.06], "c_prime": [-0.02, 0.05]},
        source_differences={"a": {"x": 0.01}, "c_prime": {"x": -0.01}},
    )
    assert status == q2.INCONCLUSIVE


# Document-level comparison.

def _spec(role, same, score, a, b):
    return {"role": role, "same": same, "score": score, "a": a, "b": b}


def _record(image, profile, flank):
    side = np.eye(len(SIDE_CLASSES))[PROFILE_INDEX[profile]]
    return {"image_id": image, "side_probabilities": dict(zip(SIDE_CLASSES, side.tolist())),
            "flank_yes_probability": flank}


def _documents(specs):
    images = {}
    pairs = []
    for index, spec in enumerate(specs):
        pair_id = f"{spec['role']}_{index:04d}"
        image_a, image_b = f"{pair_id}_a", f"{pair_id}_b"
        images[image_a] = (spec["role"], *spec["a"])
        images[image_b] = (spec["role"], *spec["b"])
        pairs.append({
            "pair_id": pair_id, "role": spec["role"],
            "pair_class": "SAME_IDENTITY" if spec["same"] else "DIFFERENT_IDENTITY",
            "identity_a": f"P{index}", "identity_b": f"P{index}" if spec["same"] else f"Q{index}",
            "image_a": image_a, "image_b": image_b, "stratum": "snpa", "score": spec["score"],
        })
    # Pairs with an even index share trap "t0"; the others sit at two different traps.
    plan_images = {}
    for index, pair in enumerate(pairs):
        plan_images[pair["image_a"]] = {"role": pair["role"], "trap_id": "t0"}
        plan_images[pair["image_b"]] = {"role": pair["role"], "trap_id": "t0" if index % 2 == 0 else "t1"}
    plan = {"schema_version": PLAN_SCHEMA, "images": plan_images, "pairs": []}
    return {
        "plan": plan,
        "scores_doc": {"schema_version": SCORES_SCHEMA, "plan_sha256": plan_sha256(plan), "pairs": pairs},
        "predictions_doc": {
            "schema_version": PREDICTIONS_SCHEMA, "adoption_status": ADOPTED,
            "chosen_feature_set": "all", "chosen_lambda": dict(LAMBDA),
            "predictions": [_record(image, profile, flank) for image, (_, profile, flank) in images.items()],
        },
        "out_of_fold_doc": {
            "schema_version": OUT_OF_FOLD_SCHEMA, "chosen_feature_set": "all", "chosen_lambda": dict(LAMBDA),
            "predictions": [_record(image, profile, flank) for image, (role, profile, flank) in images.items()
                            if role == "FIT"],
        },
        "sharpness": {image: 1.0 for image in images},
        "images": images,
    }


def _fit_specs():
    """Nine FIT pairs covering SAME_FLANK, OPPOSITE_FLANK and LIMITED, so every per-category calibration group
    is populated. Lateral flank probabilities are high (the category argmax then follows the profiles) and vary."""
    specs = []
    for index in range(9):
        flank = 0.8 + 0.02 * index
        other = [("L", flank), ("R", flank), ("F", 0.0)][index % 3]
        specs.append(_spec("FIT", index % 2 == 0, ABOVE if index % 2 == 0 else BELOW, ("L", flank), other))
    return specs


def _tune_specs():
    return [_spec("TUNE", index % 2 == 0, ABOVE if index % 2 == 0 else BELOW, ("L", 0.5), ("R", 0.9))
            for index in range(8)]


def _compare(documents, **overrides):
    arguments = {key: value for key, value in documents.items() if key != "images"}
    return q2.compare_gates(**arguments, role="TUNE", replicates=10, **overrides)


def test_fit_pairs_use_out_of_fold_predictions_and_ignore_adopted_predictions_of_fit_images():
    documents = _documents(_fit_specs() + _tune_specs())
    baseline = _compare(documents)
    for record in documents["predictions_doc"]["predictions"]:
        if record["image_id"] == "FIT_0000_a":
            record.update(side_probabilities=dict(zip(SIDE_CLASSES, [0.0, 1.0, 0.0, 0.0, 0.0])),
                          flank_yes_probability=0.0)
    assert _compare(documents) == baseline


def test_changing_the_out_of_fold_flank_of_a_fit_pair_moves_the_identifiability_cut_points():
    documents = _documents(_fit_specs() + _tune_specs())
    baseline = _compare(documents)
    for record in documents["out_of_fold_doc"]["predictions"]:
        if record["image_id"] in ("FIT_0000_a", "FIT_0000_b"):
            record["flank_yes_probability"] = 0.99
    changed = _compare(documents)
    assert changed["methods"]["c_prime"]["details"]["flank_cut_points"] \
        != baseline["methods"]["c_prime"]["details"]["flank_cut_points"]


def test_missing_out_of_fold_prediction_for_a_fit_image_raises():
    documents = _documents(_fit_specs() + _tune_specs())
    documents["out_of_fold_doc"]["predictions"] = [
        record for record in documents["out_of_fold_doc"]["predictions"] if record["image_id"] != "FIT_0000_a"
    ]
    with pytest.raises(ValueError, match="out-of-fold S1 prediction"):
        _compare(documents)


def test_scores_from_another_plan_are_refused():
    documents = _documents(_fit_specs() + _tune_specs())
    documents["scores_doc"]["plan_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not produced from this plan"):
        _compare(documents)


def test_holdout_rules_are_frozen_on_tune_and_oracle_is_reported_separately():
    specs = _fit_specs() + _tune_specs() + [
        _spec("HOLDOUT", index % 3 == 0, ABOVE if index % 3 == 0 else BELOW, ("R", 0.4), ("L", 0.6))
        for index in range(12)
    ]
    documents = _documents(specs)
    report = q2.compare_gates(**{key: value for key, value in documents.items() if key != "images"},
                              role="HOLDOUT", replicates=10)
    assert report["role"] == "HOLDOUT"
    assert report["methods"]["d"]["oracle"]["rule"]["status"] in (q2.SELECTED, q2.INFEASIBLE)
    assert report["methods"]["d"]["rule"] != {} and "tune_in_sample" in report["methods"]["d"]
    assert report["advance"]["status"] in (q2.LIMIT_VIOLATED, q2.ADVANCE, q2.INCONCLUSIVE, q2.NO_ADVANTAGE,
                                           q2.UNDEFINED)


# Command-line interface.

def _environment():
    return {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}


def _write_inputs(folder: Path, documents: dict) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "plan": folder / "plan.json", "scores": folder / "scores.json", "predictions": folder / "predictions.json",
        "out_of_fold": folder / "fit_out_of_fold.json",
    }
    documents_by_key = {
        "plan": documents["plan"], "scores": documents["scores_doc"], "predictions": documents["predictions_doc"],
        "out_of_fold": documents["out_of_fold_doc"],
    }
    for key, path in paths.items():
        path.write_text(json.dumps(documents_by_key[key]), encoding="utf-8")
    features = folder / "features"
    features.mkdir()
    digest = plan_sha256(documents["plan"])
    bindings = {image: {"quality": {"value": value}} for image, value in documents["sharpness"].items()}
    (features / "shard_0.json").write_text(json.dumps({"plan_sha256": digest, "bindings": bindings}),
                                           encoding="utf-8")
    paths["features"] = features
    return paths


def _cli_arguments(paths: dict[str, Path], output: Path, role: str = "TUNE") -> list[str]:
    return [sys.executable, str(SCRIPT), "--role", role, "--replicates", "5", "--output", str(output),
            "--plan", str(paths["plan"]), "--scores", str(paths["scores"]),
            "--predictions", str(paths["predictions"]), "--out-of-fold", str(paths["out_of_fold"]),
            "--features", str(paths["features"]), "--without-learned",
            *(["--confirm-one-time-holdout"] if role == "HOLDOUT" else [])]


def test_holdout_cli_refuses_without_confirmation_before_reading_inputs(tmp_path):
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
    documents = _documents(_fit_specs() + _tune_specs())
    paths = _write_inputs(tmp_path / "world", documents)
    output = tmp_path / "out" / "TUNE.json"
    completed = subprocess.run(_cli_arguments(paths, output), capture_output=True, text=True,
                               env=_environment(), cwd=ROOT)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == q2.REPORT_SCHEMA
    assert report["role"] == "TUNE"
    provenance = report["provenance"]
    assert provenance["replicates"] == 5
    assert provenance["config_sha256"] == report["config_sha256"]
    assert set(provenance["inputs"]) >= {"plan", "scores", "predictions", "out_of_fold", "shard_records"}
    assert set(json.loads(completed.stdout)) >= {"report", "role", "methods", "advance_status"}
    again = subprocess.run(_cli_arguments(paths, output), capture_output=True, text=True,
                           env=_environment(), cwd=ROOT)
    assert again.returncode != 0
    assert "refusing to overwrite" in again.stderr


def test_trap_strata_split_each_frozen_rule_into_same_and_different_trap_pairs():
    rng = np.random.default_rng(3)
    table, values = _random_posterior_world(rng, 200)
    method = q2.Method(label="m", kind=q2.POSTERIOR, status=q2.PRIMARY, tune=values, evaluated=values)
    rule = q2.select_rule(q2.POSTERIOR, values, table)
    assert rule["status"] == q2.SELECTED
    same_trap = rng.random(200) < 0.3
    strata = q2.trap_strata({"m": method}, {"m": rule}, table, same_trap)
    overall = q2.accepted(q2.POSTERIOR, rule, values, table)
    same_part, other_part = strata["SAME_TRAP"]["m"], strata["DIFFERENT_TRAP"]["m"]
    assert same_part["pairs"] == int(same_trap.sum()) and other_part["pairs"] == int((~same_trap).sum())
    assert same_part["accepted_pairs"] == int((overall & same_trap).sum())
    assert other_part["accepted_pairs"] == int((overall & ~same_trap).sum())
    assert same_part["false_merges"] + other_part["false_merges"] == int(
        (overall & ~table.same & table.proposal_same).sum())


def test_same_trap_mask_needs_a_shared_nonempty_trap():
    images = {"a": {"trap_id": "t1"}, "b": {"trap_id": "t1"}, "c": {"trap_id": "t2"}, "d": {"trap_id": ""},
              "e": {"trap_id": ""}}
    pairs = [{"image_a": "a", "image_b": "b"}, {"image_a": "a", "image_b": "c"}, {"image_a": "d", "image_b": "e"}]
    assert q2.same_trap_mask(pairs, images).tolist() == [True, False, False]


def test_bootstrap_coverage_is_centred_when_class_coverages_differ():
    # Same-identity pairs weigh m[a]^2 (mean about 2) and different-identity pairs m[a] * m[b] (mean 1), so a pooled
    # accepted/total coverage drifts toward the same-identity coverage; the class mean does not.
    count = 400
    same = np.arange(count) % 2 == 0
    table = q2.PairTable(
        pair_id=np.array([f"p{index:04d}" for index in range(count)]), same=same,
        score=np.where(same, ABOVE, BELOW), stratum=np.array(["snpa"] * count),
        identity_a=np.array([f"I{index}" for index in range(count)]),
        identity_b=np.array([f"I{index}" if same[index] else f"J{index}" for index in range(count)]),
        category=np.zeros(count, dtype=int), weaker_flank=np.ones(count), weaker_sharpness=np.ones(count))
    accept = same & (np.arange(count) % 4 == 0)  # same-identity coverage 0.5, different-identity coverage 0
    index_a, index_b, identities = q2._identity_codes(table)
    sums = q2.bootstrap_sums(q2._matrix({"m": accept}, table, ["m"]), index_a, index_b, identities,
                             replicates=2000, seed=1)
    coverage = q2._rates(sums, 1, balanced=True)["coverage"][:, 0]
    pooled = q2._rates(sums, 1)["coverage"][:, 0]
    assert float(np.mean(pooled)) > 0.3  # the pooled ratio drifts, which is why replicates use the class mean
    point = q2._rates(q2._matrix({"m": accept}, table, ["m"]).sum(axis=0), 1)["coverage"][0]
    assert point == pytest.approx(0.25)
    assert abs(float(np.mean(coverage)) - 0.25) < 0.01
