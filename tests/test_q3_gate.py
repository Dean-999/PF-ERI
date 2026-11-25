from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from pferi import q2_gate as q2
from pferi import q3_gate as q3


def test_fit_direction_and_projection_remove_only_the_lateral_axis():
    centred = np.array([
        [2.0, 0.0], [2.0, 1.0], [2.0, -1.0],
        [-2.0, 0.0], [-2.0, 1.0], [-2.0, -1.0],
        [100.0, 100.0],
    ])
    sides = np.array(["LEFT"] * 3 + ["RIGHT"] * 3 + ["FRONT"])

    direction = q3.fit_direction(centred, sides)
    projected = q3.project(centred[:2], direction)

    assert direction == pytest.approx([1.0, 0.0])
    np.testing.assert_allclose(projected, [[0.0, 0.0], [0.0, 1.0]])


def test_partition_groups_keeps_groups_intact_and_is_seeded():
    groups = [(f"I{2 * i}", f"I{2 * i + 1}") for i in range(10)]

    partitions = q3.partition_groups(groups, np.random.default_rng(17))
    repeated = q3.partition_groups(groups, np.random.default_rng(17))

    assert partitions == repeated
    assert [len(partition) for partition in partitions] == [6, 8, 6]
    assert set().union(*map(set, partitions)) == {identity for group in groups for identity in group}
    assert not (set(partitions[0]) & set(partitions[1]) or set(partitions[0]) & set(partitions[2])
                or set(partitions[1]) & set(partitions[2]))
    owner = {identity: part for part, identities in enumerate(partitions) for identity in identities}
    assert all(len({owner[identity] for identity in group}) == 1 for group in groups)


def test_metrics_match_hand_calculated_acceptance_rates():
    same = np.array([True, True, False, False, False, True])
    proposal_same = np.array([True, False, True, False, False, True])
    accept = np.array([True, True, True, False, True, False])

    result = q3.metrics(same, proposal_same, accept)

    assert result == {
        "false_merge_rate": 0.5,
        "false_split_rate": 0.5,
        "coverage": 4 / 6,
        "same_coverage": 2 / 3,
        "different_coverage": 2 / 3,
        "pairs": 6,
        "accepted": 4,
        "accepted_same": 2,
        "accepted_different": 2,
    }


def _pair_table(same, proposal_same):
    same = np.asarray(same, dtype=bool)
    proposal_same = np.asarray(proposal_same, dtype=bool)
    identity_a = [f"S{i}" if positive else f"A{i}" for i, positive in enumerate(same)]
    identity_b = [first if positive else f"B{i}" for i, (first, positive) in
                  enumerate(zip(identity_a, same))]
    count = len(same)
    return q2.PairTable(
        pair_id=np.array([f"p{i}" for i in range(count)]),
        same=same,
        score=np.where(proposal_same, q2.THRESHOLD + 0.1, q2.THRESHOLD - 0.1),
        stratum=np.array(["synthetic"] * count),
        identity_a=np.array(identity_a),
        identity_b=np.array(identity_b),
        category=np.arange(count) % len(q2.CATEGORIES),
        weaker_flank=np.ones(count),
        weaker_sharpness=np.ones(count),
    )


def test_pi0_selects_the_smallest_threshold_meeting_both_point_limits():
    same = np.array([True] * 20 + [False] * 20)
    proposal_same = same.copy()
    proposal_same[[17, 18, 19, 20, 21]] = ~proposal_same[[17, 18, 19, 20, 21]]
    posterior = np.full(40, 0.90)
    posterior[[17, 18, 19, 20, 21]] = 0.55

    rule = q3.select_rules({"pi0": posterior}, _pair_table(same, proposal_same),
                           procedures={"pi0": "Pi0"})["pi0"]

    assert rule["status"] == q2.SELECTED
    assert rule["threshold"] == pytest.approx(0.56)
    assert rule["selection"]["false_merge_rate"] == 0.0
    assert rule["selection"]["false_split_rate"] == 0.0


def test_pi1_stops_after_bootstrap_failure_and_keeps_last_passing_rule():
    same = np.array([True] * 200 + [False] * 2500)
    proposal_same = np.array([True] * 200 + [False] * 200 + [True] * 50
                             + [False] * 2000 + [True] * 250)
    posterior = np.array([1.0] * 400 + [0.99] * 50 + [0.98] * 2000 + [0.97] * 250)
    table = _pair_table(same, proposal_same)

    rule = q3.select_rules({"pi1": posterior}, table, procedures={"pi1": "Pi1"},
                           identities=np.unique(np.concatenate([table.identity_a, table.identity_b])),
                           replicates=200, seed=17)["pi1"]

    tested = rule["tested_thresholds"]
    assert rule["status"] == q2.SELECTED
    assert rule["threshold"] == 1.0
    assert [candidate["threshold"] for candidate in tested[:2]] == [1.0, 0.99]
    assert tested[0]["passed"] is True
    assert tested[1]["passed"] is False
    assert tested[1]["upper_bounds"]["false_merge_rate"] > q2.FMR_LIMIT

    # Moving the .99 errors to .98 makes the selector reach the exact same .98 accepted set it skipped above.
    later = posterior.copy()
    later[400:450] = 0.98
    shadow = q3.select_rules({"pi1": later}, table, procedures={"pi1": "Pi1"},
                             identities=np.unique(np.concatenate([table.identity_a, table.identity_b])),
                             replicates=200, seed=17)["pi1"]
    candidate_098 = next(candidate for candidate in shadow["tested_thresholds"]
                         if candidate["threshold"] == 0.98)
    assert candidate_098["passed"] is True
    assert candidate_098["upper_bounds"]["false_merge_rate"] <= q2.FMR_LIMIT


def test_pi1_starts_at_the_strictest_rule_accepting_both_classes():
    # At t = 1.00 only same-identity pairs are accepted, so no false-merge rate exists there; the sequence must
    # start at 0.99, where both classes are accepted and both bounds are within the limits.
    same = np.array([True] * 200 + [False] * 2000)
    proposal_same = np.array([True] * 200 + [False] * 2000)
    posterior = np.array([1.0] * 200 + [0.99] * 2000)
    table = _pair_table(same, proposal_same)

    rule = q3.select_rules({"pi1": posterior}, table, procedures={"pi1": "Pi1"},
                           identities=np.unique(np.concatenate([table.identity_a, table.identity_b])),
                           replicates=200, seed=17)["pi1"]

    assert rule["tested_thresholds"][0]["threshold"] == 0.99
    assert rule["status"] == q2.SELECTED and rule["threshold"] == pytest.approx(0.00)


def test_bootstrap_replicates_without_accepted_pairs_count_as_exceeding():
    upper, undefined = q3._upper_rate(np.array([0.0, 0.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0, 0.0]))
    assert undefined == 3
    assert upper == 1.0


def test_pi1_with_no_passing_rule_accepts_nothing_and_preserves_proposals():
    same = np.array([True] * 200 + [False] * 250)
    proposal_same = np.array([True] * 200 + [False] * 200 + [True] * 50)
    table = _pair_table(same, proposal_same)
    original_proposals = table.proposal_same.copy()

    rule = q3.select_rules({"pi1": np.ones(450)}, table, procedures={"pi1": "Pi1"},
                           identities=np.unique(np.concatenate([table.identity_a, table.identity_b])),
                           replicates=50, seed=23)["pi1"]

    assert rule["status"] == q2.INFEASIBLE
    assert rule["threshold"] is None
    assert rule["selection"]["accepted"] == 0
    np.testing.assert_array_equal(table.proposal_same, original_proposals)


def _synthetic_gate_data():
    rng = np.random.default_rng(2026)
    roles = {role: [f"{role}{i}" for i in range(4)] for role in ("cal", "sel", "eval")}
    image_identity, sides, features, image_a, image_b = [], [], [], [], []
    rows = []
    for role in roles:
        by_identity = {}
        for identity in roles[role]:
            center = rng.normal(size=32)
            by_identity[identity] = []
            for side in ("LEFT", "LEFT", "RIGHT", "RIGHT"):
                feature = np.r_[1.5 if side == "LEFT" else -1.5, center + rng.normal(0, 0.01, 32)]
                image = len(features)
                features.append(feature)
                image_identity.append(identity)
                sides.append(side)
                by_identity[identity].append(image)
            for i, first in enumerate(by_identity[identity]):
                for second in by_identity[identity][i + 1:]:
                    rows.append((first, second, True))
        for i, first_identity in enumerate(roles[role]):
            for second_identity in roles[role][i + 1:]:
                rows.append((by_identity[first_identity][0], by_identity[second_identity][0], False))

    pair_count = len(rows)
    identity_a = np.array([image_identity[a] for a, _, _ in rows])
    identity_b = np.array([image_identity[b] for _, b, _ in rows])
    same = np.array([positive for _, _, positive in rows])
    table = q2.PairTable(
        pair_id=np.array([f"p{i}" for i in range(pair_count)]),
        same=same,
        score=np.where(same, q2.THRESHOLD + 0.1, q2.THRESHOLD - 0.1),
        stratum=np.array(["synthetic"] * pair_count),
        identity_a=identity_a,
        identity_b=identity_b,
        category=np.arange(pair_count) % len(q2.CATEGORIES),
        weaker_flank=np.ones(pair_count),
        weaker_sharpness=np.ones(pair_count),
    )
    return q3.GateData(table, np.asarray(features), np.asarray(image_identity), np.asarray(sides),
                       np.array([a for a, _, _ in rows]), np.array([b for _, b, _ in rows])), roles


def test_evaluation_side_labels_do_not_change_calibration_selection_or_metrics():
    data, roles = _synthetic_gate_data()
    baseline = q3.evaluate_partition(data, roles["cal"], roles["sel"], roles["eval"], seed=31)
    changed_sides = data.side.copy()
    evaluation_images = np.isin(data.image_identity, roles["eval"])
    changed_sides[evaluation_images] = "FRONT"
    changed = q3.GateData(data.table, data.features, data.image_identity, changed_sides,
                          data.image_a, data.image_b)

    perturbed = q3.evaluate_partition(changed, roles["cal"], roles["sel"], roles["eval"], seed=31)

    assert baseline[q3.PRIMARY]["rule"]["threshold"] is not None
    assert perturbed == baseline


def test_pre_run_simulation_separates_low_risk_from_high_risk_no_rule():
    report = q3.simulate(datasets=12, identities=44, replicates=50, seed=20261124)
    low_risk = report["scenarios"]["constant_0.03"]
    high_risk = report["scenarios"]["constant_0.08"]

    assert low_risk["true_risk_by_threshold"]["0.50"] == pytest.approx(0.03)
    assert low_risk["true_risk_by_threshold"]["1.00"] == pytest.approx(0.03)
    assert low_risk["no_rule"] < report["datasets_per_scenario"]
    assert low_risk["over_limit_fraction"] == 0.0
    assert high_risk["no_rule"] + high_risk["over_limit_count"] == report["datasets_per_scenario"]
    assert high_risk["over_limit_fraction"] <= 0.15


def test_summary_counts_undefined_rates_in_partition_denominator():
    def row(coverage, false_merge, false_split, *, infeasible=False):
        return {
            "coverage": coverage,
            "false_merge_rate": false_merge,
            "false_split_rate": false_split,
            "rule": {"status": q2.INFEASIBLE if infeasible else q2.SELECTED},
        }

    partitions = [
        {q3.PRIMARY: row(0.20, 0.06, 0.11), q3.RAW: row(0.10, 0.05, 0.10),
         q3.POINT: row(0.20, 0.05, 0.10)},
        {q3.PRIMARY: row(0.00, None, None, infeasible=True), q3.RAW: row(0.10, 0.05, 0.10),
         q3.POINT: row(0.00, None, None, infeasible=True)},
        {q3.PRIMARY: row(0.30, 0.04, 0.09), q3.RAW: row(0.20, 0.05, 0.10),
         q3.POINT: row(0.30, 0.05, 0.10)},
        {q3.PRIMARY: row(0.40, 0.01, 0.08), q3.RAW: row(0.25, 0.05, 0.10),
         q3.POINT: row(0.40, 0.05, 0.10)},
    ]

    summary = q3.summarize(partitions)
    primary = summary["methods"][q3.PRIMARY]

    assert primary["false_merge_rate"] == {
        "exceeded": 1,
        "defined": 3,
        "undefined": 1,
        "fraction_of_partitions_above": 0.25,
        "fraction_of_defined_above": pytest.approx(1 / 3),
    }
    assert primary["no_passing_rule"] == 1
    assert summary["outcome"] == "NOT_CONTROLLED"


@pytest.mark.parametrize(("gains", "violations", "expected"), [
    (15, 2, "SUCCESS"), (14, 2, "CONTROLLED_NO_GAIN"), (15, 3, "NOT_CONTROLLED"),
])
def test_frozen_outcome_at_control_and_gain_boundaries(gains, violations, expected):
    partitions = []
    for i in range(20):
        row = {"coverage": 0.02, "false_merge_rate": 0.05, "false_split_rate": 0.10,
               "rule": {"status": q2.SELECTED}}
        partitions.append({q3.PRIMARY: {**row, "coverage": 0.04 if i < gains else 0.02,
                                        "false_merge_rate": 0.06 if i < violations else 0.05},
                           q3.RAW: row, q3.POINT: row})
    assert q3.summarize(partitions)["outcome"] == expected


def test_partitions_refuse_failed_simulation_before_opening_pair_inputs(tmp_path):
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/q3_gate.py"))
    failed = tmp_path / "simulation.json"
    failed.write_text(json.dumps({"schema_version": q3.SIMULATION_SCHEMA, "identities": 44,
                                 "datasets_per_scenario": 300, "bootstrap_replicates": 1000,
                                 "seed": 20261124, "procedure": "Pi1", "status": "SELECTION_NOT_VALID"}))
    output = tmp_path / "report.json"
    with pytest.raises(ValueError, match="passing pre-run simulation"):
        cli["main"](["partitions", "--debug-partitions", "1", "--simulation-report", str(failed),
                     "--plan", str(tmp_path / "absent.json"), "--output", str(output)])
    assert not output.exists()


def test_branch_ranks_rank_same_and_different_proposals_separately():
    selection_posterior = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    selection_proposal = np.array([True, True, False, False, False])
    evaluation_posterior = np.array([0.85, 0.7, 0.55])
    evaluation_proposal = np.array([True, False, False])

    selection_rank, evaluation_rank = q3.branch_ranks(selection_posterior, evaluation_posterior,
                                                      selection_proposal, evaluation_proposal)

    # The most confident pair of each branch reaches rank 1, although the DIFFERENT posteriors are all lower.
    np.testing.assert_allclose(selection_rank, [1.0, 0.5, 1.0, 2 / 3, 1 / 3])
    np.testing.assert_allclose(evaluation_rank, [0.5, 1.0, 1 / 3])
