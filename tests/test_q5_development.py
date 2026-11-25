from __future__ import annotations

import json
import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pferi import q2_gate as q2
from pferi import q5_development as q5
from pferi.side_estimator import ADOPTED, OUT_OF_FOLD_SCHEMA, PREDICTIONS_SCHEMA, SIDE_CLASSES


ROOT = Path(__file__).resolve().parents[1]
CLI = runpy.run_path(str(ROOT / "scripts/q5_development.py"))


def test_partition_generator_keeps_identity_groups_intact_and_is_seeded():
    groups = [(f"I{2 * i}", f"I{2 * i + 1}") for i in range(10)]

    result = list(CLI["partitions"](groups, 4))
    repeated = list(CLI["partitions"](groups, 4))

    assert result == repeated
    assert len(result) == 4
    for training, selection, evaluation in result:
        assert [len(training), len(selection), len(evaluation)] == [8, 6, 6]
        assert set(training) | set(selection) | set(evaluation) == {identity for group in groups
                                                                     for identity in group}
        assert not (set(training) & set(selection) or set(training) & set(evaluation)
                    or set(selection) & set(evaluation))
        owner = {identity: part for part, identities in enumerate((training, selection, evaluation))
                 for identity in identities}
        assert all(len({owner[identity] for identity in group}) == 1 for group in groups)


def _development_plan():
    identities = {"fit-a": "FIT", "fit-b": "FIT", "tune-a": "TUNE", "held-a": "HOLDOUT"}
    images = {
        "fit-a-1": {"identity": "fit-a", "role": "FIT"},
        "fit-b-1": {"identity": "fit-b", "role": "FIT"},
        "tune-a-1": {"identity": "tune-a", "role": "TUNE"},
        "held-a-1": {"identity": "held-a", "role": "HOLDOUT"},
    }
    return {"identity_roles": identities, "images": images}


def _pair(role, identity_a, identity_b, image_a, image_b):
    return {"pair_id": "p0", "role": role, "identity_a": identity_a, "identity_b": identity_b,
            "image_a": image_a, "image_b": image_b, "score": 0.9}


def _pair_table(same, proposal_same, category=None):
    same = np.asarray(same, dtype=bool)
    proposal_same = np.asarray(proposal_same, dtype=bool)
    count = len(same)
    identity_a = np.asarray([f"S{i}" if positive else f"A{i}" for i, positive in enumerate(same)])
    identity_b = np.asarray([first if positive else f"B{i}" for i, (first, positive)
                             in enumerate(zip(identity_a, same))])
    return q2.PairTable(
        pair_id=np.asarray([f"p{i}" for i in range(count)]),
        same=same,
        score=np.where(proposal_same, q2.THRESHOLD + 0.1, q2.THRESHOLD - 0.1),
        stratum=np.asarray(["synthetic"] * count),
        identity_a=identity_a,
        identity_b=identity_b,
        category=np.zeros(count, dtype=int) if category is None else np.asarray(category, dtype=int),
        weaker_flank=np.ones(count),
        weaker_sharpness=np.full(count, np.nan),
    )


def test_head_score_is_cosine_after_normalizing_centering_and_projection():
    features = {"a": np.asarray([3.0, 0.0, 0.0]), "b": np.asarray([1.0, 2.0, 0.0])}
    head = {"mean": np.asarray([0.2, 0.0, 0.0]),
            "flank_aware": np.asarray([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])}
    pairs = [{"image_a": "a", "image_b": "b", "score": 0.99}]

    scores = q5.score_head(features, head, pairs)

    expected_a = (np.asarray([1.0, 0.0, 0.0]) - head["mean"]) @ head["flank_aware"]
    expected_b = (np.asarray([1.0, 2.0, 0.0]) / np.sqrt(5.0) - head["mean"]) @ head["flank_aware"]
    expected = np.dot(expected_a / np.linalg.norm(expected_a), expected_b / np.linalg.norm(expected_b))
    assert scores == pytest.approx([expected])
    assert scores[0] != pytest.approx(pairs[0]["score"])


def test_calibrated_posterior_keeps_the_raw_matcher_proposal():
    train_table = _pair_table([False, False, True, True] * 3, [True, True, False, False] * 3,
                              np.repeat(np.arange(3), 4))
    target_table = _pair_table([True, False, True, False], [False, False, True, True],
                                [0, 1, 2, 0])
    fit_score = np.tile([0.1, 0.2, 0.3, 0.4], 3)
    target_score = np.asarray([0.35, 0.15, 0.35, 0.15])
    original_proposal = target_table.proposal_same.copy()

    posterior = q5.posterior_scores(train_table, target_table, fit_score, target_score)

    np.testing.assert_array_equal(posterior, [0.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(target_table.proposal_same, original_proposal)


def _brute_robust_rule(values, table, multiplicity, identities):
    proposal = table.proposal_same
    index = {identity: position for position, identity in enumerate(identities)}
    rates = []
    for draw in multiplicity:
        pair_weights = np.asarray([
            draw[index[a]] if a == b else draw[index[a]] * draw[index[b]]
            for a, b in zip(table.identity_a, table.identity_b)
        ])
        rates.append(pair_weights)
    same_thresholds = [*np.unique(values[proposal]), np.inf]
    different_thresholds = [*np.unique(values[~proposal]), np.inf]
    passing = []
    for t_same in same_thresholds:
        for t_diff in different_thresholds:
            accept = np.where(proposal, values >= t_same, values >= t_diff)
            false_merge_rates, false_split_rates = [], []
            for pair_weights in rates:
                accepted_different = accept & ~table.same
                accepted_same = accept & table.same
                merge_denominator = pair_weights[accepted_different].sum()
                split_denominator = pair_weights[accepted_same].sum()
                false_merge_rates.append(
                    pair_weights[accepted_different & proposal].sum() / merge_denominator
                    if merge_denominator else 1.0
                )
                false_split_rates.append(
                    pair_weights[accepted_same & ~proposal].sum() / split_denominator
                    if split_denominator else 1.0
                )
            merge_upper = float(np.percentile(false_merge_rates, 90))
            split_upper = float(np.percentile(false_split_rates, 90))
            if merge_upper <= q2.FMR_LIMIT and split_upper <= q2.FSR_LIMIT:
                passing.append((int(accept.sum()), t_same, t_diff, merge_upper, split_upper))
    return max(passing, default=None, key=lambda row: row[:3])


def test_robust_rule_matches_brute_force_identity_bootstrap_over_weighted_dyads():
    same = np.asarray([True] * 40 + [False] * 2 + [False] * 40 + [True] * 2)
    proposal = np.asarray([True] * 42 + [False] * 42)
    values = np.asarray([0.9] * 40 + [0.8] * 2 + [0.9] * 40 + [0.8] * 2)
    table = _pair_table(same, proposal)
    identity_a = np.asarray([f"positive-{i}" for i in range(40)] + ["merge-a"] * 2
                            + [f"negative-a-{i}" for i in range(40)] + ["split"] * 2)
    identity_b = np.asarray([f"positive-{i}" for i in range(40)] + ["merge-b"] * 2
                            + [f"negative-b-{i}" for i in range(40)] + ["split"] * 2)
    table = replace(table, identity_a=identity_a, identity_b=identity_b)
    identities = sorted(set(identity_a) | set(identity_b))
    identity_index = {identity: index for index, identity in enumerate(identities)}
    multiplicity = np.ones((500, len(identities)), dtype=int)
    high_weight = np.ones(len(identities), dtype=int)
    high_weight[identity_index["merge-a"]] = 4
    high_weight[identity_index["merge-b"]] = 5
    high_weight[identity_index["split"]] = 20
    for identity in [*(f"negative-a-{i}" for i in range(13)),
                     *(f"negative-b-{i}" for i in range(13))]:
        high_weight[identity_index[identity]] = 0
    assert high_weight.sum() == len(identities)
    multiplicity[:450] = high_weight

    expected = _brute_robust_rule(values, table, multiplicity, identities)
    rule = q5.robust_select_rule(values, table, multiplicity, identities)
    point_rule = q2.select_rule(q2.POSTERIOR, values, table)

    assert expected[:3] == (80, 0.9, 0.9)
    assert rule["status"] == q2.SELECTED
    assert (rule["t_same"], rule["t_diff"]) == expected[1:3]
    assert rule["bootstrap"]["false_merge_upper_90"] == pytest.approx(expected[3])
    assert rule["bootstrap"]["false_split_upper_90"] == pytest.approx(expected[4])
    assert rule["bootstrap"]["undefined_false_merge_replicates"] == 0
    assert rule["bootstrap"]["undefined_false_split_replicates"] == 0
    assert q2.accepted(q2.POSTERIOR, point_rule, values, table).sum() == 84


@pytest.mark.parametrize(("same", "proposal", "multiplicities"), [
    ([True, False], [True, True], {"S0": 3, "A1": 0, "B1": 0}),
    ([True, False], [True, False], {"S0": 0, "A1": 1, "B1": 2}),
])
def test_robust_selector_treats_an_empty_bootstrap_class_as_rate_one(same, proposal, multiplicities):
    table = _pair_table(same, proposal)
    identities = sorted(set(table.identity_a) | set(table.identity_b))
    draw = np.asarray([multiplicities[identity] for identity in identities])
    draws = np.tile(draw, (500, 1))

    rule = q5.robust_select_rule(np.asarray([0.9, 0.9]), table, draws, identities)

    assert rule["status"] == q2.INFEASIBLE
    assert rule["t_same"] is None and rule["t_diff"] is None
    assert rule["bootstrap"] is None


def test_summary_uses_all_partitions_as_denominator_when_a_rate_is_undefined():
    partitions = []
    defined_coverages = [0.04, 0.045, 0.05, 0.05, 0.05, 0.055, 0.06, 0.07, 0.08]
    for index in range(10):
        candidates = {}
        for candidate in q5.CANDIDATES:
            candidates[candidate] = {
                "rule": {"status": q2.INFEASIBLE if index == 9 else q2.SELECTED},
                "evaluation": {
                    "false_merge_rate": None if index == 9 else 0.06 if index == 0 else 0.05,
                    "false_split_rate": None if index == 9 else 0.10,
                    "coverage": 0.0 if index == 9 else defined_coverages[index],
                },
            }
        partitions.append(candidates)

    summary = q5.summarize(partitions)
    false_merge = summary["candidates"]["C3"]["false_merge_rate"]

    assert false_merge == {
        "exceeded": 1,
        "defined": 9,
        "undefined": 1,
        "fraction_of_partitions_above": 0.1,
        "fraction_of_defined_above": pytest.approx(1 / 9),
    }
    assert summary["candidates"]["C3"]["no_rule_partitions"] == 1
    assert summary["candidates"]["C3"]["coverage"] == {
        "q1": pytest.approx(0.04625), "median": 0.05, "q3": pytest.approx(0.05875),
    }
    assert q5.freeze_decision(summary) == "C3"


@pytest.mark.parametrize(("c3", "c2", "expected"), [
    ((0.10, 0.10, 0.05), (0.10, 0.10, 0.05), "C3"),
    ((0.1001, 0.10, 0.05), (0.10, 0.10, 0.05), "C2"),
    ((0.10, 0.1001, 0.05), (0.10, 0.10, 0.05), "C2"),
    ((0.10, 0.10, 0.0499), (0.10, 0.10, 0.0499), "BELOW_LIMIT_NOT_REACHED_IN_DEVELOPMENT"),
])
def test_freeze_decision_obeys_inclusive_limit_and_coverage_boundaries(c3, c2, expected):
    def block(values):
        merge, split, coverage = values
        return {"coverage": {"median": coverage},
                "false_merge_rate": {"fraction_of_partitions_above": merge},
                "false_split_rate": {"fraction_of_partitions_above": split}}

    summary = {"candidates": {"C3": block(c3), "C2": block(c2)}}

    assert q5.freeze_decision(summary) == expected


def test_pair_validation_refuses_holdout_rows_and_disguised_holdout_endpoints():
    plan = _development_plan()
    development = {identity for identity, role in plan["identity_roles"].items() if role in {"FIT", "TUNE"}}
    holdout_pair = _pair("HOLDOUT", "held-a", "held-a", "held-a-1", "held-a-1")
    disguised_endpoint = _pair("FIT", "fit-a", "fit-b", "held-a-1", "fit-b-1")

    with pytest.raises(ValueError, match="Q5 refuses HOLDOUT pair"):
        CLI["validate_development_pairs"]([holdout_pair], plan, development)
    with pytest.raises(ValueError, match="outside its development role"):
        CLI["validate_development_pairs"]([disguised_endpoint], plan, development)


def test_load_inputs_uses_oof_predictions_for_fit_and_adopted_for_tune(monkeypatch, tmp_path):
    from scripts import q3_gate as q3_cli

    plan = {
        "identity_roles": {"fit-id": "FIT", "tune-id": "TUNE"},
        "images": {
            "fit-left": {"identity": "fit-id", "role": "FIT"},
            "fit-right": {"identity": "fit-id", "role": "FIT"},
            "tune-left": {"identity": "tune-id", "role": "TUNE"},
            "tune-right": {"identity": "tune-id", "role": "TUNE"},
        },
    }
    pairs = [
        {**_pair("FIT", "fit-id", "fit-id", "fit-left", "fit-right"),
         "pair_id": "fit-pair", "pair_class": q2.SAME_IDENTITY, "stratum": "synthetic"},
        {**_pair("TUNE", "tune-id", "tune-id", "tune-left", "tune-right"),
         "pair_id": "tune-pair", "pair_class": q2.SAME_IDENTITY, "stratum": "synthetic"},
    ]
    role_universe = {"FIT": {"fit-id"}, "TUNE": {"tune-id"}, "HOLDOUT": set()}
    image_identities = {image: entry["identity"] for image, entry in plan["images"].items()}
    monkeypatch.setattr(q3_cli, "_plan_metadata", lambda _: (plan, b"plan"))
    monkeypatch.setattr(q3_cli, "_role_universe", lambda _: (role_universe, image_identities))
    monkeypatch.setattr(q3_cli, "_score_pairs", lambda _, roles: (pairs, b"scores"))
    monkeypatch.setattr(q3_cli, "_load_features", lambda _, needed: (
        {image: np.asarray([1.0, 0.0], dtype=np.float32) for image in needed}, {"shard": "hash"}))
    monkeypatch.setattr(q3_cli, "_groups", lambda *_: [("fit-id",), ("tune-id",)])

    def record(image, side):
        probabilities = dict.fromkeys(SIDE_CLASSES, 0.025)
        probabilities[side] = 0.9
        return {"image_id": image, "side_probabilities": probabilities, "flank_yes_probability": 1.0}

    lambdas = {"side": 1.0, "visibility": 1.0, "flank": 1.0}
    predictions_doc = {
        "schema_version": PREDICTIONS_SCHEMA, "adoption_status": ADOPTED,
        "chosen_feature_set": "synthetic", "chosen_lambda": lambdas,
        "predictions": [record("fit-left", "FRONT"), record("fit-right", "FRONT"),
                        record("tune-left", "LEFT"), record("tune-right", "LEFT")],
    }
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(predictions_doc))
    out_of_fold = tmp_path / "out_of_fold.json"
    out_of_fold.write_text(json.dumps({
        "schema_version": OUT_OF_FOLD_SCHEMA, "chosen_feature_set": "synthetic", "chosen_lambda": lambdas,
        "predictions": [record("fit-left", "LEFT"), record("fit-right", "RIGHT")],
    }))
    catalog = tmp_path / "catalog.json"
    catalog.write_text("{}")
    args = SimpleNamespace(plan=tmp_path / "plan.json", scores=tmp_path / "scores.json",
                           features=tmp_path / "features", catalog=catalog,
                           predictions=predictions, out_of_fold=out_of_fold)

    data, groups, _ = CLI["load_inputs"](args)

    assert data[-1].category.tolist() == [q2.CATEGORIES.index(q2.OPPOSITE_FLANK),
                                           q2.CATEGORIES.index(q2.SAME_FLANK)]
    records = data[2]
    assert records["fit-left"]["side_probabilities"]["LEFT"] == 0.9
    assert records["fit-right"]["side_probabilities"]["RIGHT"] == 0.9
    assert records["tune-left"]["side_probabilities"]["LEFT"] == 0.9
    assert groups == [("fit-id",), ("tune-id",)]
