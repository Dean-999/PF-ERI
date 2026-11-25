from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pferi import q2_gate
from pferi import q4_rescoring as q4

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/q4_rescoring.py"


def test_negative_masks_select_only_different_identity_pairs_and_respect_flank_mode():
    identities = np.array(["a", "a", "b", "b", "c"])
    sides = np.array(["LEFT", "RIGHT", "LEFT", "RIGHT", "LEFT"])
    ordinary = q4.negative_mask(identities, sides, flank_aware=False)
    flank_aware = q4.negative_mask(identities, sides, flank_aware=True)

    different_identity = identities[:, None] != identities[None, :]
    np.testing.assert_array_equal(ordinary, different_identity)
    np.testing.assert_array_equal(flank_aware, different_identity & (sides[:, None] == sides[None, :]))
    assert not np.diag(ordinary).any()


def test_train_centers_on_all_fit_features_but_uses_only_confident_lateral_rows(monkeypatch):
    def vector(index, value=1.0):
        result = np.zeros(q4.FEATURE_DIM, dtype=np.float32)
        result[index] = value
        return result

    features = {"fit_low_side": vector(0), "fit_low_flank": vector(1), "fit_eligible": vector(2),
                "fit_front": vector(3), "tune_a": vector(4), "tune_b": vector(5)}
    plan = {"images": {
        "fit_low_side": {"role": "FIT", "identity": "A"},
        "fit_low_flank": {"role": "FIT", "identity": "B"},
        "fit_eligible": {"role": "FIT", "identity": "C"},
        "fit_front": {"role": "FIT", "identity": "D"},
        "tune_a": {"role": "TUNE", "identity": "E"},
        "tune_b": {"role": "TUNE", "identity": "F"},
    }}

    def prediction(side, confidence, flank):
        probabilities = dict.fromkeys(q4.SIDE_CLASSES, 0.0)
        probabilities[side] = confidence
        probabilities["OTHER"] += 1.0 - confidence
        return {"side_probabilities": probabilities, "flank_yes_probability": flank}

    fit_predictions = {
        "fit_low_side": prediction("LEFT", 0.8, 0.9),
        "fit_low_flank": prediction("RIGHT", 0.9, 0.5),
        "fit_eligible": prediction("LEFT", 0.81, 0.6),
        "fit_front": prediction("FRONT", 0.9, 0.9),
    }
    captured = {}

    def fake_fit_heads(fit_centered, identities, sides, tune_features, tune_pairs, predictions, mean, **kwargs):
        captured.update(fit_centered=fit_centered.copy(), identities=identities.copy(), sides=sides.copy(),
                        mean=mean.copy(), tune_features=tune_features, tune_pairs=tune_pairs)
        return {}

    monkeypatch.setattr(q4, "fit_heads", fake_fit_heads)
    tune_pairs = [{"role": "TUNE", "pair_class": "SAME_IDENTITY", "identity_a": "E", "identity_b": "E",
                   "image_a": "tune_a", "image_b": "tune_b", "score": 0.9, "stratum": "snpa"}]

    q4.train(plan, features, tune_pairs, fit_predictions, {})

    normalized_fit = np.stack([value / np.linalg.norm(value) for name, value in features.items()
                               if name.startswith("fit_")]).astype(np.float32)
    expected_mean = normalized_fit.mean(axis=0, dtype=np.float32)
    eligible = features["fit_eligible"] / np.linalg.norm(features["fit_eligible"])
    np.testing.assert_allclose(captured["mean"], expected_mean)
    np.testing.assert_allclose(captured["fit_centered"], (eligible - expected_mean)[None, :])
    assert captured["identities"].tolist() == ["C"]
    assert captured["sides"].tolist() == ["LEFT"]


def test_pca_projection_retains_the_highest_variance_directions():
    centered = np.array([[2, 0, 0], [-2, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0]], dtype=np.float32)

    projection = q4.pca_projection(centered, output_dim=2)

    assert projection.shape == (3, 2)
    assert projection.dtype == np.float32
    np.testing.assert_allclose(projection.T @ projection, np.eye(2), atol=1e-6)
    assert np.sum((centered @ projection) ** 2) == pytest.approx(8.0 + 2.0, abs=1e-5)


def test_batch_hard_positive_excludes_the_same_identitys_other_flank():
    torch = pytest.importorskip("torch")
    embeddings = torch.tensor([[1, 0], [1, 0], [-1, 0], [-1, 0],
                               [0, 1], [0, 1], [0, -1], [0, -1]], dtype=torch.float32)
    identities = ["a", "a", "a", "a", "b", "b", "b", "b"]
    sides = ["LEFT", "LEFT", "RIGHT", "RIGHT", "LEFT", "LEFT", "RIGHT", "RIGHT"]

    loss = q4.batch_hard_triplet_loss(embeddings, identities, sides, flank_aware=True, margin=0.2)

    assert float(loss) == pytest.approx(0.0)


def test_matched_recall_threshold_preserves_positive_pair_count():
    raw = np.array([q2_gate.THRESHOLD + 0.1, q2_gate.THRESHOLD + 0.2,
                    q2_gate.THRESHOLD - 0.1, q2_gate.THRESHOLD - 0.2])
    learned = np.array([0.3, 0.1, 0.4, 0.2])

    threshold = q4.matched_recall_threshold(raw, learned)

    assert np.count_nonzero(learned >= threshold) == np.count_nonzero(raw >= q2_gate.THRESHOLD)


@pytest.mark.parametrize("raw, expected_count", [
    ([q2_gate.THRESHOLD + 0.1, q2_gate.THRESHOLD - 0.1], 1),
    ([q2_gate.THRESHOLD - 0.1, q2_gate.THRESHOLD - 0.2], 0),
    ([q2_gate.THRESHOLD + 0.1, q2_gate.THRESHOLD + 0.2], 2),
])
def test_matched_recall_threshold_handles_zero_partial_and_full_recall(raw, expected_count):
    learned = np.array([0.3, 0.1])

    threshold = q4.matched_recall_threshold(np.asarray(raw), learned)

    assert np.count_nonzero(learned >= threshold) == expected_count


def test_matched_recall_threshold_rejects_unachievable_recall_from_tied_scores():
    raw = np.array([q2_gate.THRESHOLD + 0.1, q2_gate.THRESHOLD + 0.1,
                    q2_gate.THRESHOLD - 0.1, q2_gate.THRESHOLD - 0.1])
    learned = np.array([0.1, 0.2, 0.2, 0.3])

    with pytest.raises(ValueError, match="tied TUNE scores"):
        q4.matched_recall_threshold(raw, learned)


@pytest.mark.parametrize(("intervals", "expected"), [
    ({"H1": [0.01, 0.2], "H2": [-0.3, -0.01], "H3": [-0.2, -0.01]}, "SUPPORTED"),
    ({"H1": [0.01, 0.2], "H2": [-0.3, -0.01], "H3": [-0.2, 0.01]}, "PARTIAL"),
    ({"H1": [0.0, 0.2], "H2": [-0.3, -0.01], "H3": [-0.2, -0.01]}, "NOT_SUPPORTED"),
    ({"H1": [0.01, 0.2], "H2": [-0.3, 0.0], "H3": [-0.2, -0.01]}, "NOT_SUPPORTED"),
])
def test_frozen_outcome_requires_strict_h1_h2_and_h3_intervals(intervals, expected):
    assert q4.outcome(intervals) == expected


def test_head_npz_round_trip_uses_only_non_pickle_arrays(tmp_path):
    heads = {
        "schema_version": np.asarray(q4.HEADS_SCHEMA),
        "mean": np.array([0.1, -0.2], dtype=np.float32),
        "ordinary": np.eye(2, dtype=np.float32),
        "flank_aware": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    }
    path = tmp_path / "heads.npz"

    q4.save_heads(path, heads)

    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == set(heads)
        assert all(not saved[key].dtype.hasobject for key in saved.files)
    loaded = q4.load_heads(path)
    for key in heads:
        np.testing.assert_array_equal(loaded[key], heads[key])


def test_evaluate_cli_requires_confirmation_before_reading_inputs(tmp_path):
    missing_plan = tmp_path / "missing-plan.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "evaluate", "--plan", str(missing_plan),
         "--output-dir", str(tmp_path / "output")],
        capture_output=True, text=True, cwd=ROOT,
    )

    assert completed.returncode == 2
    assert "--confirm-one-time-holdout" in completed.stderr
    assert str(missing_plan) not in completed.stderr


def _identical_head_world():
    animals = ("A", "B", "C", "D", "E")
    plan = {"identity_roles": {f"{role}_{animal}": role for role in ("FIT", "TUNE", "HOLDOUT")
                               for animal in animals}}
    features, fit_predictions, predictions, pairs = {}, {}, {}, []
    directions = np.eye(len(animals), dtype=np.float32)

    def record(side):
        probabilities = dict.fromkeys(q4.SIDE_CLASSES, 0.0)
        probabilities[side] = 1.0
        return {"side_probabilities": probabilities, "flank_yes_probability": 0.9}

    for role in ("FIT", "TUNE", "HOLDOUT"):
        role_predictions = fit_predictions if role == "FIT" else predictions
        for index, animal in enumerate(animals):
            identity = f"{role}_{animal}"
            for suffix, side in (("L1", "LEFT"), ("L2", "LEFT"), ("R", "RIGHT"), ("F", "FRONT")):
                image = f"{identity}_{suffix}"
                features[image] = directions[index]
                role_predictions[image] = record(side)

        def add(image_a, image_b, animal_a, animal_b):
            pairs.append({
                "pair_id": f"{role}_{len(pairs):03d}", "role": role,
                "pair_class": "SAME_IDENTITY" if animal_a == animal_b else "DIFFERENT_IDENTITY",
                "identity_a": f"{role}_{animal_a}", "identity_b": f"{role}_{animal_b}",
                "image_a": image_a, "image_b": image_b, "stratum": "snpa", "score": 1.0,
            })

        for index, animal in enumerate(animals):
            stranger = animals[(index + 1) % len(animals)]
            identity = f"{role}_{animal}"
            other = f"{role}_{stranger}"
            add(f"{identity}_L1", f"{identity}_L2", animal, animal)
            add(f"{identity}_L1", f"{identity}_R", animal, animal)
            add(f"{identity}_L1", f"{identity}_F", animal, animal)
            add(f"{identity}_L1", f"{other}_L1", animal, stranger)
            add(f"{identity}_L1", f"{other}_R", animal, stranger)
            add(f"{identity}_L1", f"{other}_F", animal, stranger)

    heads = {"schema_version": np.asarray(q4.HEADS_SCHEMA), "mean": np.zeros(len(animals), dtype=np.float32),
             "ordinary": np.eye(len(animals), dtype=np.float32),
             "flank_aware": np.eye(len(animals), dtype=np.float32)}
    return plan, features, pairs, fit_predictions, predictions, heads


def test_evaluate_identical_learned_heads_have_zero_h3_and_q2_keeps_raw_proposals():
    report = q4.evaluate(*_identical_head_world(), replicates=50, seed=4)

    assert report["hypotheses"]["H1"]["point"] == pytest.approx(0.5)
    assert report["hypotheses"]["H2"]["point"] == pytest.approx(-1.0)
    assert report["hypotheses"]["H3"]["point"] == pytest.approx(0.0)
    assert report["hypotheses"]["H1"]["interval_95"] == [0.5, 0.5]
    assert report["hypotheses"]["H2"]["interval_95"] == [-1.0, -1.0]
    assert report["hypotheses"]["H3"]["interval_95"] == [0.0, 0.0]
    assert report["outcome"] == "PARTIAL"

    rerun = report["q2_gate"]
    assert rerun["raw_proposal_threshold"] == q2_gate.THRESHOLD
    assert rerun["rule"]["status"] == q2_gate.INFEASIBLE
    assert rerun["evaluation"]["accepted_pairs"] == 0
    assert rerun["evaluation"]["accepted_different_identity"] == 0
    assert rerun["evaluation"]["false_merge_rate"] is None


def test_fit_heads_returns_every_history_the_training_document_reads():
    rng = np.random.default_rng(0)
    identities, sides, rows = [], [], []
    for animal in range(4):
        for side in ("LEFT", "RIGHT"):
            for _ in range(3):
                identities.append(f"lynx_{animal}")
                sides.append(side)
                rows.append(rng.normal(size=8))
    fit = np.asarray(rows, dtype=np.float32)
    mean = fit.mean(axis=0)
    side_record = lambda side: {"side_probabilities": {"LEFT": 1.0 if side == "LEFT" else 0.0,
                                                       "RIGHT": 1.0 if side == "RIGHT" else 0.0,
                                                       "FRONT": 0.0, "REAR": 0.0, "OTHER": 0.0},
                                "flank_yes_probability": 1.0}
    tune_features = {f"t{i}": rng.normal(size=8) for i in range(4)}
    predictions = {image: side_record("LEFT") for image in tune_features}
    tune_pairs = [
        {"image_a": "t0", "image_b": "t1", "identity_a": "a", "identity_b": "a", "pair_class": "SAME_IDENTITY"},
        {"image_a": "t2", "image_b": "t3", "identity_a": "b", "identity_b": "c", "pair_class": "DIFFERENT_IDENTITY"},
    ]

    heads = q4.fit_heads(fit - mean, identities, sides, tune_features, tune_pairs, predictions, mean,
                         output_dim=4, epochs=2)

    for name in ("ordinary", "flank_aware"):
        assert heads[f"{name}_history"].shape == (2,)
        assert heads[f"{name}_loss_history"].shape == (2,)
        assert np.isfinite(heads[f"{name}_loss_history"]).all()
