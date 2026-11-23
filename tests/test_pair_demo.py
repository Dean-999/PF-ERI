from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pferi import pair_demo
from pferi import q2_gate as q2
from pferi.pair_scoring import (
    DINO_DIMENSION, FEATURE_DIMENSION, PLAN_SCHEMA, SCORES_SCHEMA, SCORE_TOLERANCE, SHARD_SCHEMA, _pair_cosine,
    load_features,
    load_native_sharpness, plan_sha256,
)
from pferi.q1_decomposition import _prediction_map
from pferi.side_estimator import (
    ADOPTED, METHOD, OUT_OF_FOLD_SCHEMA, PREDICTIONS_SCHEMA, SIDE_CLASSES, VISIBILITY_CLASSES,
)


ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = ROOT / "scripts/demo_pair.py"
COMPARE_SCRIPT = ROOT / "scripts/compare_gates.py"
LAMBDA = {"side": 1.0, "visibility": 1.0, "flank": 1.0}
SIDE_INDEX = {"L": 0, "R": 1, "F": 2}
CATEGORY_SIDES = {
    q2.CATEGORIES[0]: ("L", "L"),
    q2.CATEGORIES[1]: ("L", "R"),
    q2.CATEGORIES[2]: ("F", "L"),
}
# Lateral flank probabilities stay between 0.8 and 0.95, so the lateral flank product exceeds 0.5 and SAME_FLANK and
# OPPOSITE_FLANK pairs keep their categories. Frontal images get low flanks, so LIMITED pairs populate the lowest
# identifiability tertile of (c') and every calibration group is non-empty.
FLANKS = (0.8, 0.85, 0.9, 0.95)
FRONTAL_FLANKS = (0.1, 0.2, 0.3, 0.4)
OUT_OF_FOLD_SHIFT = 0.05
SAME_SCORE = 0.6
DIFFERENT_SCORE = 0.05
MIDDLE_SCORE = 0.3
# Per category: ten clean same-identity pairs, and at score 0.05 one same-identity pair among eight different-identity
# pairs. The DIFFERENT-proposal branch then has posterior 8/9, so the two thresholds of (d) differ (1 and 8/9), and
# both accept and review outcomes occur on HOLDOUT.
ROWS = []
for _category in CATEGORY_SIDES:
    ROWS += [(_category, True, SAME_SCORE)] * 10
    ROWS += [(_category, True, DIFFERENT_SCORE)]
    ROWS += [(_category, False, DIFFERENT_SCORE)] * 8
    ROWS += [(_category, True, MIDDLE_SCORE), (_category, False, MIDDLE_SCORE)]


def _flank(side: str, index: int, offset: int) -> float:
    position = (index + offset) % len(FLANKS)
    return FRONTAL_FLANKS[position] if side == "F" else FLANKS[position]


def _world(*, plan_identity_overrides=None, score_overrides=None):
    """A synthetic world with FIT, TUNE and HOLDOUT pairs in the same six-row pattern. Each pair has its own
    unit-basis features, so the MiewID cosine of the pair equals its stored score. (d) has a SELECTED TUNE rule: clean
    pairs are accepted, and the middle-score pairs are ambiguous and go to review."""
    plan_identity_overrides = plan_identity_overrides or {}
    score_overrides = score_overrides or {}
    images, pairs, features = {}, [], {}
    adopted_records, out_of_fold_records = [], []
    specs = [(role, category, same, score) for role in ("FIT", "TUNE", "HOLDOUT") for category, same, score in ROWS]
    for index, (role, category, same, score) in enumerate(specs):
        pair_id = f"{role}_{index:04d}"
        image_a, image_b = f"{pair_id}_a", f"{pair_id}_b"
        identity_a = f"I{index}"
        identity_b = identity_a if same else f"J{index}"
        basis_a = np.zeros(FEATURE_DIMENSION, dtype=np.float32)
        basis_b = np.zeros(FEATURE_DIMENSION, dtype=np.float32)
        basis_a[2 * index] = 1.0
        basis_b[2 * index] = score
        basis_b[2 * index + 1] = np.sqrt(1.0 - score * score)
        features[image_a], features[image_b] = basis_a, basis_b
        stored = score_overrides.get(pair_id, float(_pair_cosine(basis_a, basis_b)))
        pairs.append({"pair_id": pair_id, "role": role,
                      "pair_class": "SAME_IDENTITY" if same else "DIFFERENT_IDENTITY",
                      "identity_a": identity_a, "identity_b": identity_b, "image_a": image_a, "image_b": image_b,
                      "stratum": "snpa", "score": stored})
        sides = CATEGORY_SIDES[category]
        for position, (image, identity) in enumerate(((image_a, identity_a), (image_b, identity_b))):
            side = sides[position]
            flank = _flank(side, index, position)
            images[image] = {"role": role, "identity": plan_identity_overrides.get(image, identity),
                             "trap_id": "t0" if index % 2 == 0 else f"t{index}", "representative": True}
            side_probabilities = dict(zip(SIDE_CLASSES, np.eye(len(SIDE_CLASSES))[SIDE_INDEX[side]].tolist()))
            adopted_records.append({
                "image_id": image, "role": role, "in_training": role == "FIT",
                "side_probabilities": side_probabilities,
                "visibility_probabilities": dict(zip(VISIBILITY_CLASSES, [1.0, 0.0, 0.0])),
                "flank_yes_probability": flank})
            if role == "FIT":
                out_of_fold_records.append({
                    "image_id": image, "side_probabilities": side_probabilities,
                    "flank_yes_probability": min(0.99, flank + OUT_OF_FOLD_SHIFT)})
    plan = {"schema_version": PLAN_SCHEMA, "images": images, "extraction_order": sorted(images),
            "pairs": [], "diagnostic_pairs": [],
            "identity_roles": {pair[key]: pair["role"] for pair in pairs for key in ("identity_a", "identity_b")}}
    predictions = {"schema_version": PREDICTIONS_SCHEMA, "method": METHOD, "status": "DERIVED_ESTIMATE",
                   "adoption_status": ADOPTED, "chosen_feature_set": "all", "chosen_lambda": dict(LAMBDA),
                   "predictions": adopted_records}
    out_of_fold = {"schema_version": OUT_OF_FOLD_SCHEMA, "chosen_feature_set": "all",
                   "chosen_lambda": dict(LAMBDA), "predictions": out_of_fold_records}
    scores_doc = {"schema_version": SCORES_SCHEMA, "plan_sha256": plan_sha256(plan), "pairs": pairs}
    return {"plan": plan, "scores_doc": scores_doc, "predictions_doc": predictions,
            "out_of_fold_doc": out_of_fold, "features": features,
            "sharpness": {image: 1.0 for image in images}}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_files(folder: Path, world: dict) -> dict[str, Path]:
    """Write the world as the files the CLI reads: plan, scores, predictions, out-of-fold and one shard record."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"plan": folder / "plan.json", "scores": folder / "scores.json",
             "predictions": folder / "predictions.json", "out_of_fold": folder / "fit_out_of_fold.json"}
    documents = {"plan": world["plan"], "scores": world["scores_doc"], "predictions": world["predictions_doc"],
                 "out_of_fold": world["out_of_fold_doc"]}
    for name, path in paths.items():
        path.write_text(json.dumps(documents[name], sort_keys=True), encoding="utf-8")
    features = folder / "features"
    features.mkdir(exist_ok=True)
    ids = world["plan"]["extraction_order"]
    miewid = np.stack([world["features"][image] for image in ids]).astype(np.float32)
    np.savez(features / "features_0.npz", image_ids=np.array(ids), miewid=miewid,
             dino_cls=np.zeros((len(ids), DINO_DIMENSION), dtype=np.float32),
             dino_mean=np.zeros((len(ids), DINO_DIMENSION), dtype=np.float32))
    record = {"schema_version": SHARD_SCHEMA, "plan_sha256": plan_sha256(world["plan"]), "shard_index": 0,
              "shard_size": 1000, "expected_image_ids": ids, "feature_image_ids": ids,
              "features_file": "features_0.npz", "features_sha256": _sha256(features / "features_0.npz"),
              "bindings": {image: {"quality": {"value": 1.0}} for image in ids}}
    (features / "shard_0.json").write_text(json.dumps(record), encoding="utf-8")
    paths["features"] = features
    return paths


def _bundle(folder: Path, world: dict) -> dict:
    """Files, the documents loaded from them, their digests, the features and sharpness, and the TUNE and HOLDOUT
    reports computed from those files with the provenance the CLI writes."""
    paths = _write_files(folder, world)
    docs = {"plan": json.loads(paths["plan"].read_bytes()), "scores": json.loads(paths["scores"].read_bytes()),
            "predictions": json.loads(paths["predictions"].read_bytes()),
            "out_of_fold": json.loads(paths["out_of_fold"].read_bytes())}
    digests = {name: _sha256(paths[name]) for name in docs}
    features, _, _ = load_features(docs["plan"], paths["features"])
    sharpness, _ = load_native_sharpness(paths["features"], plan_sha256(docs["plan"]))
    bundle = {"paths": paths, "docs": docs, "digests": digests, "features": features, "sharpness": sharpness}
    for role in ("TUNE", "HOLDOUT"):
        body = q2.compare_gates(plan=docs["plan"], scores_doc=docs["scores"], predictions_doc=docs["predictions"],
                                out_of_fold_doc=docs["out_of_fold"], sharpness=sharpness, role=role, replicates=5)
        body["provenance"] = {"schema_version": q2.REPORT_SCHEMA,
                              "inputs": {name: {"sha256": digest} for name, digest in digests.items()}}
        bundle[role.lower()] = body
    return bundle


def _context(bundle: dict, *, tune=None, holdout="default", features=None, digests=None, docs=None):
    documents = {**bundle["docs"], **(docs or {})}
    return pair_demo.build_context(
        plan=documents["plan"], scores_doc=documents["scores"], predictions_doc=documents["predictions"],
        out_of_fold_doc=documents["out_of_fold"], sharpness=bundle["sharpness"],
        features=bundle["features"] if features is None else features,
        tune_report=bundle["tune"] if tune is None else tune,
        input_digests=bundle["digests"] if digests is None else digests,
        holdout_report=bundle["holdout"] if holdout == "default" else holdout,
    )


def _pair(bundle: dict, role: str, same: bool) -> dict:
    return next(pair for pair in bundle["docs"]["scores"]["pairs"]
                if pair["role"] == role and (pair["pair_class"] == "SAME_IDENTITY") == same)


def _evaluate_decisions(bundle: dict, role: str = "HOLDOUT") -> tuple[dict[str, bool], dict]:
    """The Q2 evaluate pipeline for method (d): accept mask on the evaluated role, with the rule chosen on TUNE."""
    docs = bundle["docs"]
    pairs = sorted(docs["scores"]["pairs"], key=lambda pair: pair["pair_id"])
    adopted = _prediction_map(docs["predictions"])
    out_of_fold = q2._out_of_fold_map(docs["out_of_fold"], docs["predictions"])

    def table(name: str, predictions, source: str):
        return q2.pair_table([pair for pair in pairs if pair["role"] == name], predictions, bundle["sharpness"],
                             source=source)

    fit = table("FIT", out_of_fold, "out-of-fold S1 prediction")
    tune = table("TUNE", adopted, "S1 prediction")
    evaluated = table(role, adopted, "S1 prediction")
    methods = q2.build_methods(fit, tune, evaluated)
    rule = q2.select_rule(q2.POSTERIOR, methods["d"].tune, tune)
    accept = q2.accepted(q2.POSTERIOR, rule, methods["d"].evaluated, evaluated)
    return {pair_id: bool(value) for pair_id, value in zip(evaluated.pair_id.tolist(), accept)}, rule


@pytest.fixture
def bundle(tmp_path):
    return _bundle(tmp_path / "world", _world())


def test_decision_equals_the_accept_mask_of_the_q2_evaluate_run(bundle):
    decisions, evaluate_rule = _evaluate_decisions(bundle)
    assert evaluate_rule["status"] == q2.SELECTED
    assert evaluate_rule["t_same"] != evaluate_rule["t_diff"]  # both branches of the rule are exercised
    context = _context(bundle)
    observed = set()
    for pair in bundle["docs"]["scores"]["pairs"]:
        if pair["role"] != "HOLDOUT":
            continue
        identity = pair_demo.assess_pair(context, pair["image_a"], pair["image_b"])["identity"]
        assert identity["rule"]["status"] == q2.SELECTED
        assert identity["rule"]["t_same"] == evaluate_rule["t_same"]
        assert identity["rule"]["t_diff"] == evaluate_rule["t_diff"]
        expected = pair_demo.ACCEPT if decisions[pair["pair_id"]] else pair_demo.REVIEW
        assert identity["decision"] == expected, pair["pair_id"]
        observed.add(identity["decision"])
    assert observed == {pair_demo.ACCEPT, pair_demo.REVIEW}


def test_changing_provider_identities_changes_only_the_reference(tmp_path):
    pair = next(pair for pair in _world()["scores_doc"]["pairs"]
                if pair["role"] == "HOLDOUT" and pair["pair_class"] == "SAME_IDENTITY")
    baseline = _bundle(tmp_path / "plain", _world())
    relabelled = _bundle(tmp_path / "relabelled", _world(plan_identity_overrides={pair["image_b"]: "ZZZ"}))
    before = pair_demo.assess_pair(_context(baseline), pair["image_a"], pair["image_b"])
    after = pair_demo.assess_pair(_context(relabelled), pair["image_a"], pair["image_b"])
    assert before["reference"]["same_identity"] is True and after["reference"]["same_identity"] is False
    assert before["reference"] != after["reference"]
    for key in ("status", "failures", "evidence", "identity", "policy", "policy_status", "policy_rates", "pair"):
        assert before[key] == after[key], key


@pytest.mark.parametrize("code", [
    pair_demo.SAME_IMAGE, pair_demo.IMAGE_NOT_IN_PLAN, pair_demo.MIEWID_FEATURES_MISSING,
    pair_demo.S1_PREDICTION_MISSING,
])
def test_each_failure_code_is_recorded_alone_and_nulls_evidence_and_identity(bundle, code):
    pair = _pair(bundle, "HOLDOUT", same=True)
    image_a, image_b = pair["image_a"], pair["image_b"]
    context = _context(bundle)
    if code == pair_demo.SAME_IMAGE:
        image_b = image_a
    elif code == pair_demo.IMAGE_NOT_IN_PLAN:
        image_b = "not_a_planned_image"
    elif code == pair_demo.MIEWID_FEATURES_MISSING:
        features = {image: row for image, row in bundle["features"].items() if image != image_b}
        context = _context(bundle, features=features)
    else:
        predictions = copy.deepcopy(bundle["docs"]["predictions"])
        predictions["predictions"] = [item for item in predictions["predictions"] if item["image_id"] != image_b]
        context = _context(bundle, docs={"predictions": predictions})
    record = pair_demo.assess_pair(context, image_a, image_b)
    assert record["status"] == pair_demo.FAILED
    assert [failure["code"] for failure in record["failures"]] == [code]
    assert record["failures"][0]["detail"]
    assert record["evidence"] is None and record["identity"] is None


def test_images_outside_the_plan_are_sent_to_owner_local_extraction(bundle):
    record = pair_demo.assess_pair(_context(bundle), _pair(bundle, "HOLDOUT", same=True)["image_a"], "unplanned")
    detail = record["failures"][0]["detail"]
    assert record["failures"][0]["code"] == pair_demo.IMAGE_NOT_IN_PLAN
    assert "owner-local feature extraction" in detail
    assert record["reference"] is None


def test_tune_rule_is_compared_to_the_report_within_1e_minus_12(bundle):
    within = copy.deepcopy(bundle["tune"])
    within["methods"]["d"]["rule"]["t_diff"] = float(within["methods"]["d"]["rule"]["t_diff"]) + 1e-13
    assert isinstance(_context(bundle, tune=within), pair_demo.Context)
    beyond = copy.deepcopy(bundle["tune"])
    beyond["methods"]["d"]["rule"]["t_diff"] = float(beyond["methods"]["d"]["rule"]["t_diff"]) + 1e-9
    with pytest.raises(ValueError, match="differs from the TUNE report"):
        _context(bundle, tune=beyond)


def test_holdout_report_with_a_different_rule_is_refused(bundle):
    tampered = copy.deepcopy(bundle["holdout"])
    tampered["methods"]["d"]["rule"]["t_same"] = 0.5
    with pytest.raises(ValueError, match="differs from the HOLDOUT report"):
        _context(bundle, holdout=tampered)


def test_report_computed_from_other_inputs_is_refused(bundle):
    with pytest.raises(ValueError, match="was not computed from these plan inputs"):
        _context(bundle, digests={**bundle["digests"], "plan": "0" * 64})


def test_report_of_another_role_is_refused(bundle):
    wrong_role = copy.deepcopy(bundle["tune"])
    wrong_role["role"] = "HOLDOUT"
    with pytest.raises(ValueError, match="expected the TUNE report"):
        _context(bundle, tune=wrong_role)


def test_perturbed_stored_score_is_flagged_and_an_unperturbed_pair_passes(tmp_path):
    world = _world()
    pair = next(pair for pair in world["scores_doc"]["pairs"] if pair["role"] == "HOLDOUT")
    perturbed_score = float(pair["score"]) + 1e-3
    perturbed = _bundle(tmp_path / "perturbed", _world(score_overrides={pair["pair_id"]: perturbed_score}))
    record = pair_demo.assess_pair(_context(perturbed), pair["image_a"], pair["image_b"])
    assert record["status"] == pair_demo.FAILED
    assert [failure["code"] for failure in record["failures"]] == [pair_demo.SCORE_MISMATCH]
    assert record["evidence"] is None and record["identity"] is None
    check = record["reference"]["scored_main_pair"]
    assert check["score_check"] == pair_demo.SCORE_CHECK_FAIL
    assert check["stored_score"] == pytest.approx(perturbed_score)
    other = next(item for item in world["scores_doc"]["pairs"]
                 if item["role"] == "HOLDOUT" and item["pair_id"] != pair["pair_id"])
    passing = pair_demo.assess_pair(_context(perturbed), other["image_a"], other["image_b"])
    assert passing["reference"]["scored_main_pair"]["score_check"] == pair_demo.SCORE_CHECK_PASS


def test_evidence_uses_adopted_predictions_not_out_of_fold_ones(bundle):
    pair = _pair(bundle, "FIT", same=True)
    record = pair_demo.assess_pair(_context(bundle), pair["image_a"], pair["image_b"])
    assert record["status"] == pair_demo.ASSESSED
    adopted = _prediction_map(bundle["docs"]["predictions"])
    out_of_fold = {item["image_id"]: item["flank_yes_probability"]
                   for item in bundle["docs"]["out_of_fold"]["predictions"]}
    for image in (pair["image_a"], pair["image_b"]):
        block = record["evidence"]["images"][image]
        assert out_of_fold[image] != adopted[image][1]
        assert block["flank_yes_probability"] == pytest.approx(adopted[image][1])
        assert block["in_training"] is True
    probabilities = [record["evidence"]["pair_category_probabilities"][name] for name in q2.CATEGORIES]
    assert sum(probabilities) == pytest.approx(1.0)
    assert record["evidence"]["most_probable_category"] == q2.CATEGORIES[int(np.argmax(probabilities))]
    assert record["evidence"]["method"] == METHOD and record["evidence"]["version"] == PREDICTIONS_SCHEMA


def test_identity_block_reports_score_proposal_calibration_and_decision(bundle):
    pair = _pair(bundle, "HOLDOUT", same=True)
    identity = pair_demo.assess_pair(_context(bundle), pair["image_a"], pair["image_b"])["identity"]
    assert identity["matcher"] == "MiewID-msv3"
    assert identity["threshold"] == q2.THRESHOLD
    assert identity["proposal"] == (pair_demo.SAME if identity["score"] >= q2.THRESHOLD else pair_demo.DIFFERENT)
    expected = (identity["same_identity_probability"] if identity["proposal"] == pair_demo.SAME
                else 1.0 - identity["same_identity_probability"])
    assert identity["posterior_of_proposal"] == pytest.approx(expected)
    assert identity["decision"] in (pair_demo.ACCEPT, pair_demo.REVIEW)


def test_scored_main_pair_uses_the_evaluated_score_across_the_matcher_threshold(tmp_path):
    world = _world()
    pair = next(pair for pair in world["scores_doc"]["pairs"]
                if pair["role"] == "HOLDOUT" and pair["score"] == pytest.approx(DIFFERENT_SCORE)
                and pair["pair_class"] == "DIFFERENT_IDENTITY")
    pair["score"] = q2.THRESHOLD - SCORE_TOLERANCE / 4
    near_threshold = q2.THRESHOLD + SCORE_TOLERANCE / 4
    image_a, image_b = pair["image_a"], pair["image_b"]
    basis_a, basis_b = world["features"][image_a], world["features"][image_b]
    basis_b[np.argmax(basis_a)] = near_threshold
    basis_b[np.argmax(basis_b)] = np.sqrt(1.0 - near_threshold**2)
    bundled = _bundle(tmp_path / "world", world)
    decisions, _ = _evaluate_decisions(bundled)
    record = pair_demo.assess_pair(_context(bundled), image_a, image_b)
    check = record["reference"]["scored_main_pair"]
    assert check["score_check"] == pair_demo.SCORE_CHECK_PASS
    assert check["stored_score"] == pair["score"] < q2.THRESHOLD < check["recomputed_score"]
    identity = record["identity"]
    assert identity["score"] == pair["score"]
    assert identity["score_source"] == "STORED"
    assert identity["proposal"] == pair_demo.DIFFERENT
    assert decisions[pair["pair_id"]] is True
    assert (identity["decision"] == pair_demo.ACCEPT) == decisions[pair["pair_id"]]


def test_unscored_pair_uses_and_labels_recomputed_cosine(bundle):
    image_a = _pair(bundle, "HOLDOUT", same=True)["image_a"]
    image_b = _pair(bundle, "HOLDOUT", same=False)["image_b"]
    record = pair_demo.assess_pair(_context(bundle), image_a, image_b)
    assert record["reference"]["scored_main_pair"] is None
    assert record["identity"]["score"] == _pair_cosine(bundle["features"][image_a], bundle["features"][image_b])
    assert record["identity"]["score_source"] == "RECOMPUTED"


def test_policy_status_names_holdout_and_reports_observed_rates(bundle):
    pair = _pair(bundle, "HOLDOUT", same=True)
    record = pair_demo.assess_pair(_context(bundle), pair["image_a"], pair["image_b"])
    holdout = bundle["holdout"]
    assert record["policy"] == pair_demo.POLICY
    assert record["policy_status"] == f"{holdout['advance']['status']} on HOLDOUT"
    rates = record["policy_rates"]
    assert rates["false_merge_rate"]["point"] == holdout["methods"]["d"]["evaluation"]["false_merge_rate"]
    assert rates["false_split_rate"]["interval_95"] == \
        holdout["bootstrap"]["methods"]["d"]["false_split_rate"]["interval_95"]
    without = pair_demo.assess_pair(_context(bundle, holdout=None), pair["image_a"], pair["image_b"])
    assert without["policy_status"] == pair_demo.UNKNOWN_POLICY_STATUS and without["policy_rates"] is None


def test_example_pairs_are_seeded_holdout_ids_without_outcomes(bundle):
    first = pair_demo.example_pairs(bundle["docs"]["scores"], 3)
    assert first == pair_demo.example_pairs(bundle["docs"]["scores"], 3)
    assert first["seed"] == 20261112
    holdout_ids = {pair["pair_id"] for pair in bundle["docs"]["scores"]["pairs"] if pair["role"] == "HOLDOUT"}
    for ids in first["pair_ids"].values():
        assert len(ids) == 3 and set(ids) <= holdout_ids
    assert "score" not in json.dumps(first) and "decision" not in json.dumps(first)


def _run(arguments):
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, *map(str, arguments)], capture_output=True, text=True, env=environment,
                          cwd=ROOT)


def _cli_inputs(tmp_path):
    """Synthetic inputs and reports written to disk for the demo CLI."""
    bundled = _bundle(tmp_path / "world", _world())
    tune, holdout = tmp_path / "TUNE.json", tmp_path / "HOLDOUT.json"
    holdout.write_text(json.dumps(bundled["holdout"]), encoding="utf-8")
    paths = bundled["paths"]
    completed = _run([COMPARE_SCRIPT, "--role", "TUNE", "--replicates", "5", "--output", tune,
                      "--plan", paths["plan"], "--scores", paths["scores"],
                      "--predictions", paths["predictions"], "--out-of-fold", paths["out_of_fold"],
                      "--features", paths["features"], "--without-learned"])
    assert completed.returncode == 0, completed.stderr
    return paths, tune, holdout


def _demo_arguments(paths, tune, holdout, *extra):
    return [DEMO_SCRIPT, "--plan", paths["plan"], "--scores", paths["scores"], "--features", paths["features"],
            "--predictions", paths["predictions"], "--out-of-fold", paths["out_of_fold"],
            "--tune-report", tune, "--holdout-report", holdout, *extra]


def test_cli_exit_codes_overwrite_refusal_and_examples(tmp_path):
    paths, tune, holdout = _cli_inputs(tmp_path)
    scores = json.loads(paths["scores"].read_text(encoding="utf-8"))
    pair = next(item for item in scores["pairs"] if item["role"] == "HOLDOUT"
                and item["pair_class"] == "SAME_IDENTITY")
    output = tmp_path / "record.json"
    assessed = _run(_demo_arguments(paths, tune, holdout, "--pair-id", pair["pair_id"], "--output", output))
    assert assessed.returncode == 0, assessed.stderr
    record = json.loads(assessed.stdout)
    assert record["status"] == pair_demo.ASSESSED
    assert record["identity"]["decision"] in (pair_demo.ACCEPT, pair_demo.REVIEW)
    assert json.loads(output.read_text(encoding="utf-8")) == record
    again = _run(_demo_arguments(paths, tune, holdout, "--pair-id", pair["pair_id"], "--output", output))
    assert again.returncode == 1 and "refusing to overwrite" in again.stderr

    failed = _run(_demo_arguments(paths, tune, holdout, "--image-a", pair["image_a"], "--image-b", "not_planned"))
    assert failed.returncode == 2, failed.stderr
    failed_record = json.loads(failed.stdout)
    assert failed_record["status"] == pair_demo.FAILED and failed_record["identity"] is None
    assert [failure["code"] for failure in failed_record["failures"]] == [pair_demo.IMAGE_NOT_IN_PLAN]

    examples = _run([DEMO_SCRIPT, "--list-examples", "2", "--scores", paths["scores"]])
    assert examples.returncode == 0, examples.stderr
    listed = json.loads(examples.stdout)
    assert set(listed["pair_ids"]) == {"SAME_IDENTITY", "DIFFERENT_IDENTITY"}
    assert "decision" not in examples.stdout and "score" not in examples.stdout


def test_cli_refuses_a_tune_report_whose_rule_differs(tmp_path):
    paths, tune, holdout = _cli_inputs(tmp_path)
    report = json.loads(tune.read_text(encoding="utf-8"))
    report["methods"]["d"]["rule"]["t_same"] = float(report["methods"]["d"]["rule"]["t_same"]) + 0.01
    tampered = tmp_path / "tampered_TUNE.json"
    tampered.write_text(json.dumps(report), encoding="utf-8")
    completed = _run(_demo_arguments(paths, tampered, holdout, "--image-a", "x", "--image-b", "y"))
    assert completed.returncode == 1
    assert "refused" in completed.stderr
