from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pferi.data.image_attributes import LABELS_SCHEMA
from pferi.p1_check import (
    INSUFFICIENT_SUPPORT, INCONCLUSIVE, LIMITED, NOT_SUPPORTED, OPPOSITE_FLANK, SAME_FLANK, SUPPORTED,
    TARGETS_SCHEMA, UNKNOWN, _Analysed, bootstrap_d, decide_p1, pair_category,
    pigeonhole_weights, provider_identity_map, run_p1_check, validate_targets, weighted_auc,
)


ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.5


def _label(side="LEFT", visibility="MOST", flank="YES"):
    return {"side": side, "visibility": visibility, "flank": flank, "label_source": "HUMAN_REFERENCE"}


def _labels_doc(labels):
    return {"schema_version": LABELS_SCHEMA, "labels": labels, "retest_labels": {}}


def _pair(pair_id, image_a, image_b, identity_reference, score, weight=1, role="FIT"):
    proposal = int(score >= THRESHOLD)
    return {"pair_id": pair_id, "image_a": image_a, "image_b": image_b, "role": role,
            "identity_reference": identity_reference, "proposal": proposal,
            "error_target": int(proposal != identity_reference), "score": score, "weight": weight}


def _targets_doc(pairs):
    return {"schema_version": TARGETS_SCHEMA, "threshold": THRESHOLD, "pairs": pairs}


def _synthetic(*, same_separated, other_separated, pair_count=400, identities=10, seed=1):
    """LEFT images (flank YES) form SAME_FLANK pairs; FRONT images (flank NO) form LIMITED pairs.

    With separated=True, same-identity scores lie in [0.6, 0.9] and different-identity scores in [0.1, 0.4]
    (perfect separation). With separated=False, scores are uniform on [0, 1] for both identity classes.
    """
    rng = np.random.default_rng(seed)
    identity_of, labels = {}, {}
    left, front = [], []
    for identity in range(identities):
        name = f"lynx_{identity:03d}"
        for copy in range(2):
            image = f"{len(identity_of):05d}_{name}"
            identity_of[image] = name
            labels[image] = _label("LEFT")
            left.append(image)
            image = f"{len(identity_of):05d}_{name}"
            identity_of[image] = name
            labels[image] = _label("FRONT", flank="NO")
            front.append(image)

    def score(positive, separated):
        if not separated:
            return float(rng.uniform(0.0, 1.0))
        return float(rng.uniform(0.6, 0.9)) if positive else float(rng.uniform(0.1, 0.4))

    pairs = []
    for index in range(pair_count):
        if index % 2 == 0:
            image_a, image_b = (str(item) for item in rng.choice(left, 2, replace=False))
            separated = same_separated
        else:
            image_a, image_b = str(rng.choice(left)), str(rng.choice(front))
            separated = other_separated
        positive = identity_of[image_a] == identity_of[image_b]
        pairs.append(_pair(f"p{index:04d}", image_a, image_b, int(positive), score(positive, separated)))
    return _targets_doc(pairs), _labels_doc(labels), identity_of.__getitem__


# Category rule ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("label_a, label_b, expected", [
    (_label("LEFT"), _label("LEFT"), SAME_FLANK),
    (_label("RIGHT"), _label("RIGHT", "PARTIAL"), SAME_FLANK),
    (_label("LEFT", "PARTIAL"), _label("RIGHT"), OPPOSITE_FLANK),
    (_label("RIGHT"), _label("LEFT"), OPPOSITE_FLANK),
    (_label("LEFT", "MINIMAL"), _label("LEFT"), SAME_FLANK),  # SAME_FLANK takes precedence over visibility
    (_label("FRONT", flank="NO"), _label("LEFT"), LIMITED),
    (_label("REAR"), _label("RIGHT"), LIMITED),
    (_label("OTHER"), _label("LEFT"), LIMITED),
    (_label("LEFT", flank="NO"), _label("LEFT"), LIMITED),
    (_label("FRONT"), _label(side="UNKNOWN", visibility="UNKNOWN", flank="UNKNOWN"), LIMITED),
    (_label(side="UNKNOWN", flank="NO"), _label("LEFT", flank="UNKNOWN"), LIMITED),
    (_label(side="UNKNOWN"), _label("LEFT"), UNKNOWN),  # SAME_FLANK could still hold
    (_label("LEFT", flank="UNKNOWN"), _label("RIGHT"), UNKNOWN),  # OPPOSITE_FLANK could still hold
    (_label("LEFT", flank="UNKNOWN", visibility="MINIMAL"), _label("LEFT"), UNKNOWN),  # only a soft limit
    (_label(side="UNKNOWN", flank="UNKNOWN"), _label(side="UNKNOWN", flank="UNKNOWN"), UNKNOWN),
    (None, _label("FRONT", flank="NO"), UNKNOWN),  # an unlabelled image never yields LIMITED
    (_label("LEFT"), None, UNKNOWN),
])
def test_pair_category_branches(label_a, label_b, expected):
    assert pair_category(label_a, label_b) == expected


def test_pair_category_is_symmetric_and_minimal_alone_never_limits():
    values = {
        "side": ("LEFT", "RIGHT", "FRONT", "REAR", "OTHER", "UNKNOWN"),
        "visibility": ("MOST", "PARTIAL", "MINIMAL", "UNKNOWN"),
        "flank": ("YES", "NO", "UNKNOWN"),
    }
    labels = [dict(zip(values, combination), label_source="HUMAN_REFERENCE")
              for combination in itertools.product(*values.values())]
    for label_a, label_b in itertools.product(labels, repeat=2):
        category = pair_category(label_a, label_b)
        assert category == pair_category(label_b, label_a)
        if category == LIMITED:
            assert any(label["side"] in ("FRONT", "REAR", "OTHER") or label["flank"] == "NO"
                       for label in (label_a, label_b))


# Statistics ---------------------------------------------------------------------------------------------

def test_weighted_auc_hand_computed_with_ties_and_weights():
    scores = [0.9, 0.5, 0.5, 0.1]
    positive = [True, True, False, False]
    assert weighted_auc(scores, positive, [1, 1, 1, 1]) == pytest.approx(0.875)
    # Positive 0.9 (w 2) beats negatives 0.5 (w 1) and 0.1 (w 3): 2 + 6. Positive 0.5 (w 1) ties 0.5 (w 1)
    # and beats 0.1 (w 3): 0.5 + 3. Divided by (2 + 1) * (1 + 3) = 12.
    assert weighted_auc(scores, positive, [2, 1, 1, 3]) == pytest.approx(11.5 / 12)


def test_weighted_auc_matches_pairwise_definition():
    rng = np.random.default_rng(3)
    for _ in range(50):
        size = int(rng.integers(2, 25))
        scores = rng.integers(0, 5, size) / 4.0
        positive = rng.random(size) < 0.4
        weights = rng.integers(0, 4, size).astype(float)
        if weights[positive].sum() == 0 or weights[~positive].sum() == 0:
            assert weighted_auc(scores, positive, weights) is None
            continue
        favourable = total = 0.0
        for p, n in itertools.product(np.flatnonzero(positive), np.flatnonzero(~positive)):
            pair_weight = weights[p] * weights[n]
            total += pair_weight
            favourable += pair_weight * ((scores[p] > scores[n]) + 0.5 * (scores[p] == scores[n]))
        assert weighted_auc(scores, positive, weights) == pytest.approx(favourable / total)


def test_weighted_auc_is_none_without_both_classes():
    assert weighted_auc([0.1, 0.2], [True, True], [1, 1]) is None
    assert weighted_auc([0.1, 0.2], [True, False], [1, 0]) is None


def test_pigeonhole_weights_are_products_including_same_identity():
    multiplicity = [2, 0, 1]  # identity 0 drawn twice, identity 1 not drawn, identity 2 drawn once
    weights = pigeonhole_weights(multiplicity, index_a=[0, 0, 1, 2], index_b=[0, 2, 2, 2])
    # Same-identity pairs (0, 0) and (2, 2) get m ** 2; different-identity pairs get m_a * m_b.
    assert weights.tolist() == [4.0, 2.0, 0.0, 1.0]


@pytest.mark.parametrize("lower, upper, expected", [
    (0.10, 0.40, SUPPORTED),
    (-0.10, 0.40, INCONCLUSIVE),
    (-0.30, 0.01, NOT_SUPPORTED),
    (0.00, 0.03, NOT_SUPPORTED),  # lower bound must exceed 0 for SUPPORTED
    (0.00, 0.05, INCONCLUSIVE),  # upper bound must be below 0.05 for NOT_SUPPORTED
    (0.01, 0.03, NOT_SUPPORTED),  # confidently below 0.05 takes precedence over a positive lower bound
])
def test_decide_p1_boundaries(lower, upper, expected):
    assert decide_p1(lower, upper) == expected


# Full report ---------------------------------------------------------------------------------------------

def test_perfect_same_flank_separation_is_supported():
    targets, labels, identity_of = _synthetic(same_separated=True, other_separated=False)
    report = run_p1_check(targets, labels, identity_of, replicates=200)
    assert report["d"]["unweighted"]["observed"] > 0.3
    assert report["decision"]["status"] == SUPPORTED
    assert report["decision"]["interval_95"][0] > 0.0


def test_identical_separation_in_both_groups_is_not_supported():
    targets, labels, identity_of = _synthetic(same_separated=True, other_separated=True)
    report = run_p1_check(targets, labels, identity_of, replicates=200)
    # Both AUCs are exactly 1 in every defined replicate, so D is exactly 0 throughout.
    assert report["d"]["unweighted"]["observed"] == 0.0
    assert report["d"]["unweighted"]["bootstrap"]["interval_95"] == [0.0, 0.0]
    assert report["decision"]["status"] == NOT_SUPPORTED


def test_group_without_positive_pairs_gives_insufficient_support():
    identity_of = {"00000_lynx_001": "lynx_001", "00001_lynx_001": "lynx_001",
                   "00002_lynx_002": "lynx_002", "00003_lynx_003": "lynx_003"}
    labels = {image: _label("LEFT") for image in ("00000_lynx_001", "00001_lynx_001")}
    labels.update({"00002_lynx_002": _label("LEFT"), "00003_lynx_003": _label("FRONT", flank="NO")})
    pairs = [
        _pair("p0", "00000_lynx_001", "00001_lynx_001", 1, 0.9),
        _pair("p1", "00000_lynx_001", "00002_lynx_002", 0, 0.1),
        _pair("p2", "00002_lynx_002", "00003_lynx_003", 0, 0.2),
    ]
    report = run_p1_check(_targets_doc(pairs), _labels_doc(labels), identity_of.__getitem__, replicates=10)
    assert report["decision"]["status"] == INSUFFICIENT_SUPPORT
    assert report["d"]["unweighted"]["observed"] is None
    assert report["d"]["unweighted"]["bootstrap"] is None


def test_unlabelled_pairs_are_unknown_and_excluded_from_d():
    targets, labels, identity_of = _synthetic(same_separated=True, other_separated=False, pair_count=120)
    left_images = sorted(image for image, label in labels["labels"].items() if label["side"] == "LEFT")
    unlabelled = set(left_images[:3])
    in_pairs = {image for pair in targets["pairs"] for image in (pair["image_a"], pair["image_b"])}
    labelled = {image: label for image, label in labels["labels"].items() if image not in unlabelled}
    with_gaps = run_p1_check(targets, _labels_doc(labelled), identity_of, replicates=20)
    touching = [pair for pair in targets["pairs"] if {pair["image_a"], pair["image_b"]} & unlabelled]
    kept = [pair for pair in targets["pairs"] if pair not in touching]
    without = run_p1_check(_targets_doc(kept), _labels_doc(labelled), identity_of, replicates=20)

    assert with_gaps["pairs"]["unknown"] == len(touching) > 0
    assert with_gaps["categories"][UNKNOWN]["unlabelled_image_pairs"] == len(touching)
    assert with_gaps["label_coverage"]["unlabelled_pair_images"] == len(unlabelled & in_pairs)
    assert with_gaps["d"]["unweighted"]["observed"] == pytest.approx(without["d"]["unweighted"]["observed"])
    total = sum(with_gaps["categories"][name]["pairs"] for name in (SAME_FLANK, OPPOSITE_FLANK, LIMITED, UNKNOWN))
    assert total == len(targets["pairs"])


def test_retest_labels_are_not_used():
    targets, labels, identity_of = _synthetic(same_separated=True, other_separated=False, pair_count=60)
    image = next(iter(labels["labels"]))
    contradicting = _labels_doc(labels["labels"])
    contradicting["retest_labels"] = {image: _label("FRONT", flank="NO")}
    assert run_p1_check(targets, contradicting, identity_of, replicates=10) == \
        run_p1_check(targets, labels, identity_of, replicates=10)


def test_bootstrap_is_reproducible_with_seed():
    targets, labels, identity_of = _synthetic(same_separated=False, other_separated=False, pair_count=120)
    assert run_p1_check(targets, labels, identity_of, replicates=50) == \
        run_p1_check(targets, labels, identity_of, replicates=50)


def test_bootstrap_helper_reports_undefined_replicates():
    analysed = _Analysed(
        scores=np.asarray([0.9, 0.1, 0.8, 0.2]),
        positive=np.asarray([True, False, True, False]),
        in_same=np.asarray([True, True, False, False]),
        in_negative=np.asarray([False, False, True, True]),
        design_weight=np.ones(4),
        index_a=np.asarray([0, 0, 1, 1]),
        index_b=np.asarray([0, 1, 1, 0]),
        identity_count=2,
    )
    result = bootstrap_d(analysed, seed=7, replicates=300)
    # D is defined only when both identities are drawn; each group then separates perfectly, so D is 0.
    rng = np.random.default_rng(7)
    expected_undefined = sum(len(set(rng.integers(0, 2, size=2).tolist())) < 2 for _ in range(300))
    unweighted = result["unweighted"]
    assert unweighted["undefined_replicates"] == expected_undefined > 0
    assert unweighted["values"] == [0.0] * (300 - expected_undefined)


# Validation boundaries ----------------------------------------------------------------------------------

def test_targets_with_inconsistent_fields_fail():
    targets, _, _ = _synthetic(same_separated=True, other_separated=False, pair_count=4)
    flipped_error = json.loads(json.dumps(targets))
    flipped_error["pairs"][0]["error_target"] = 1 - flipped_error["pairs"][0]["error_target"]
    with pytest.raises(ValueError, match="error_target"):
        validate_targets(flipped_error)
    flipped_proposal = json.loads(json.dumps(targets))
    flipped_proposal["pairs"][0]["proposal"] = 1 - flipped_proposal["pairs"][0]["proposal"]
    with pytest.raises(ValueError, match="proposal"):
        validate_targets(flipped_proposal)


def test_identity_disagreement_with_targets_fails():
    targets, labels, _ = _synthetic(same_separated=True, other_separated=False, pair_count=20)
    with pytest.raises(ValueError, match="identity_reference"):
        run_p1_check(targets, labels, lambda image: "one_identity", replicates=5)


@pytest.mark.parametrize("mutate, match", [
    (lambda doc: doc.update(schema_version="other"), "labels schema"),
    (lambda doc: doc["labels"].update({"00000_lynx_000": {**_label(), "side": "NORTH"}}), "invalid side"),
    (lambda doc: doc["labels"].update({"00000_lynx_000": {**_label(), "label_source": "ESTIMATE"}}),
     "HUMAN_REFERENCE"),
])
def test_invalid_labels_fail(mutate, match):
    targets, labels, identity_of = _synthetic(same_separated=True, other_separated=False, pair_count=20)
    mutate(labels)
    with pytest.raises(ValueError, match=match):
        run_p1_check(targets, labels, identity_of, replicates=5)


def test_provider_identity_is_the_image_id_suffix():
    rows = [{"path": "CzechLynx/foe_carpaths/lynx_006/20684_lynx_006.jpg", "unique_name": "lynx_006"}]
    assert provider_identity_map(rows, ["20684_lynx_006"]) == {"20684_lynx_006": "lynx_006"}
    with pytest.raises(ValueError, match="not its id suffix"):
        provider_identity_map([{**rows[0], "unique_name": "lynx_007"}], ["20684_lynx_006"])
    with pytest.raises(ValueError, match="absent"):
        provider_identity_map(rows, ["20685_lynx_006"])


def test_cli_refuses_to_overwrite_existing_report(tmp_path):
    existing = tmp_path / "report.json"
    existing.write_text("{}\n", encoding="utf-8")
    labels = tmp_path / "labels.json"
    labels.write_text("{}", encoding="utf-8")
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_p1.py"), "--labels", str(labels), "--output", str(existing)],
        capture_output=True, text=True, env=environment, cwd=ROOT,
    )
    assert completed.returncode != 0
    assert "refusing to overwrite" in completed.stderr
    assert existing.read_text(encoding="utf-8") == "{}\n"
