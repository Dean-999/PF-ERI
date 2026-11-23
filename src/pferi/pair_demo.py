"""Pair demonstration of the M + E + policy system (docs/prd.md, deliverable (4) and R3).

For one pair of planned images, assess_pair returns separate records: the evidence result (S1 pair evidence), the
identity result (MiewID-msv3 score, proposal and the accept-or-review decision of the frozen Q2 primary gate (d)), the
benchmark reference (provider identities, which the decision never reads) and explicit failures. No model is loaded.
The inputs are the extracted MiewID features, the adopted S1 predictions, the FIT and TUNE records that calibrate and
select (d), and the frozen TUNE rule, which build_context recomputes and checks against the TUNE report.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pferi import q2_gate
from pferi.pair_scoring import SCORE_TOLERANCE, SEED, _pair_cosine
from pferi.q1_decomposition import _prediction_map
from pferi.side_estimator import SIDE_CLASSES, VISIBILITY_CLASSES, pair_probabilities


RECORD_SCHEMA = "pferi.pair_demo_record.1"
MATCHER = "MiewID-msv3"
POLICY = "Q2 primary gate (d), category-conditional calibration"
UNKNOWN_POLICY_STATUS = "UNKNOWN (no HOLDOUT report given)"
ASSESSED = "ASSESSED"
FAILED = "FAILED"
ACCEPT = "ACCEPT"
REVIEW = "REVIEW"
SAME = "SAME"
DIFFERENT = "DIFFERENT"
EVIDENCE_STATUS = "DERIVED_ESTIMATE"
REFERENCE_STATUS = "BENCHMARK_REFERENCE_NOT_USED_BY_DECISION"
SCORE_CHECK_PASS = "PASS"
SCORE_CHECK_FAIL = "FAIL"
SCORE_NOT_CHECKED = "NOT_CHECKED"
RULE_TOLERANCE = 1e-12
HOLDOUT = "HOLDOUT"
SAME_IMAGE = "SAME_IMAGE"
IMAGE_NOT_IN_PLAN = "IMAGE_NOT_IN_PLAN"
MIEWID_FEATURES_MISSING = "MIEWID_FEATURES_MISSING"
S1_PREDICTION_MISSING = "S1_PREDICTION_MISSING"
SCORE_MISMATCH = "SCORE_MISMATCH"


@dataclass(frozen=True)
class _Adopted:
    """Adopted S1 estimates of one image: side and visibility distributions, P(flank YES), and whether S1 was trained
    on the image (its estimate is then in-sample)."""

    side: np.ndarray
    visibility: np.ndarray
    flank: float
    in_training: bool


@dataclass(frozen=True)
class _ProposalOnly:
    """The one field of a pair table that q2_gate.accepted reads for a POSTERIOR rule."""

    proposal_same: np.ndarray


@dataclass(frozen=True, eq=False)
class Context:
    """Everything assess_pair reads, built once by build_context from loaded documents."""

    plan_images: Mapping[str, Mapping[str, Any]]
    main_pairs: Mapping[frozenset, Mapping[str, Any]]
    adopted: Mapping[str, _Adopted]
    features: Mapping[str, np.ndarray]
    category_fits: list[tuple[np.ndarray, np.ndarray]]
    rule: Mapping[str, Any]
    s1_method: str
    s1_version: str
    policy_status: str
    policy_rates: Mapping[str, Any] | None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _failure(code: str, detail: str) -> dict[str, str]:
    return {"code": code, "detail": detail}


def _visibility_vector(record: Mapping[str, Any], image: str) -> np.ndarray:
    probabilities = record["visibility_probabilities"]
    _require(set(probabilities) == set(VISIBILITY_CLASSES), f"{image!r} visibility probabilities must name "
             f"{VISIBILITY_CLASSES}")
    vector = np.array([float(probabilities[name]) for name in VISIBILITY_CLASSES], dtype=float)
    _require(bool(np.all(vector >= 0) and abs(vector.sum() - 1.0) <= q2_gate.PREDICTION_SUM_TOLERANCE),
             f"{image!r} visibility probabilities are not a distribution")
    return vector


def _adopted_map(predictions_doc: Mapping[str, Any],
                 side_and_flank: Mapping[str, tuple[np.ndarray, float]]) -> dict[str, _Adopted]:
    """Adopted S1 estimates per image, with the side and flank values of the Q1 reader that q2_gate uses."""
    records = {record["image_id"]: record for record in predictions_doc["predictions"]}
    return {
        image: _Adopted(side=side, visibility=_visibility_vector(records[image], image), flank=flank,
                        in_training=bool(records[image]["in_training"]))
        for image, (side, flank) in side_and_flank.items()
    }


def _check_report(report: Mapping[str, Any], *, role: str, digests: Mapping[str, str]) -> None:
    """Refuse a report that is not this schema and role, or was not computed from these input files."""
    _require(report.get("schema_version") == q2_gate.REPORT_SCHEMA,
             f"{role} report schema must be {q2_gate.REPORT_SCHEMA!r}")
    _require(report.get("role") == role, f"expected the {role} report, got role {report.get('role')!r}")
    provenance = report.get("provenance", {})
    _require(provenance.get("schema_version") == q2_gate.REPORT_SCHEMA,
             f"{role} report provenance schema must be {q2_gate.REPORT_SCHEMA!r}")
    inputs = provenance.get("inputs", {})
    for name, digest in digests.items():
        _require(inputs.get(name, {}).get("sha256") == digest,
                 f"{role} report was not computed from these {name} inputs")


def _same_rule(rule: Mapping[str, Any], reported: Mapping[str, Any], role: str) -> None:
    """Refuse a recomputed (d) rule that differs from the rule in the report beyond RULE_TOLERANCE."""
    mismatch = f"the recomputed (d) rule differs from the {role} report's rule"
    _require(rule["status"] == reported.get("status"), mismatch)
    for key in ("t_same", "t_diff"):
        first, second = rule[key], reported.get(key)
        if first is None or second is None:
            _require(first is None and second is None, mismatch)
        else:
            _require(math.isclose(float(first), float(second), rel_tol=0.0, abs_tol=RULE_TOLERANCE), mismatch)


def _policy(holdout_report: Mapping[str, Any] | None) -> tuple[str, dict[str, Any] | None]:
    """Policy status and the observed HOLDOUT rates of (d), as reported; both are descriptive for this demonstration."""
    if holdout_report is None:
        return UNKNOWN_POLICY_STATUS, None
    observed = holdout_report["methods"]["d"]["evaluation"]
    intervals = holdout_report["bootstrap"]["methods"]["d"]
    return f"{holdout_report['advance']['status']} on HOLDOUT", {
        "pairs": holdout_report["population"]["evaluated"]["pairs"],
        "coverage": {"point": observed["coverage"], "interval_95": intervals["coverage"]["interval_95"]},
        "false_merge_rate": {"point": observed["false_merge_rate"],
                             "interval_95": intervals["false_merge_rate"]["interval_95"]},
        "false_split_rate": {"point": observed["false_split_rate"],
                             "interval_95": intervals["false_split_rate"]["interval_95"]},
        "limits": {"false_merge_rate": q2_gate.FMR_LIMIT, "false_split_rate": q2_gate.FSR_LIMIT},
    }


def build_context(*, plan: Mapping[str, Any], scores_doc: Mapping[str, Any], predictions_doc: Mapping[str, Any],
                  out_of_fold_doc: Mapping[str, Any], sharpness: Mapping[str, float | None],
                  features: Mapping[str, np.ndarray], tune_report: Mapping[str, Any],
                  input_digests: Mapping[str, str], holdout_report: Mapping[str, Any] | None = None) -> Context:
    """Fit the (d) calibrations on FIT pairs and check the frozen TUNE rule. Refuses (ValueError) on any mismatch.

    input_digests maps plan, scores, predictions and out_of_fold to the SHA-256 of each file's bytes as loaded. The
    TUNE and HOLDOUT reports must name the same digests in their provenance, so every number traces to these files.
    FIT pairs use out-of-fold S1 predictions and TUNE uses the adopted ones, as in q2_gate.compare_gates.
    """
    q2_gate._check_provenance(plan, scores_doc)
    side_and_flank = _prediction_map(predictions_doc)
    adopted = _adopted_map(predictions_doc, side_and_flank)
    out_of_fold = q2_gate._out_of_fold_map(out_of_fold_doc, predictions_doc)
    pairs = sorted(scores_doc["pairs"], key=lambda pair: pair["pair_id"])

    def role_pairs(role: str) -> list[dict[str, Any]]:
        selected = [pair for pair in pairs if pair["role"] == role]
        _require(bool(selected), f"the scores hold no {role} pairs")
        return selected

    fit = q2_gate.pair_table(role_pairs(q2_gate.FIT_ROLE), out_of_fold, sharpness,
                             source="out-of-fold S1 prediction")
    tune = q2_gate.pair_table(role_pairs("TUNE"), side_and_flank, sharpness, source="S1 prediction")
    rule = q2_gate.select_rule(q2_gate.POSTERIOR, q2_gate.build_methods(fit, tune, tune)["d"].tune, tune)

    _check_report(tune_report, role="TUNE", digests=input_digests)
    _same_rule(rule, tune_report["methods"]["d"]["rule"], "TUNE")
    if holdout_report is not None:
        _check_report(holdout_report, role=HOLDOUT, digests=input_digests)
        _same_rule(rule, holdout_report["methods"]["d"]["rule"], HOLDOUT)

    main_pairs: dict[frozenset, dict[str, Any]] = {}
    for pair in pairs:
        key = frozenset((pair["image_a"], pair["image_b"]))
        _require(key not in main_pairs, f"two scored main pairs share the images {sorted(key)}")
        main_pairs[key] = pair
    policy_status, policy_rates = _policy(holdout_report)
    return Context(
        plan_images=plan["images"], main_pairs=main_pairs, adopted=adopted, features=features,
        category_fits=q2_gate.category_calibration(fit), rule=dict(rule),
        s1_method=predictions_doc["method"], s1_version=predictions_doc["schema_version"],
        policy_status=policy_status, policy_rates=policy_rates,
    )


def _input_failures(context: Context, image: str) -> list[dict[str, str]]:
    if image not in context.plan_images:
        return [_failure(IMAGE_NOT_IN_PLAN, f"image {image!r} is not in the plan; images outside the plan need "
                                            "owner-local feature extraction, which this demo does not run")]
    found = []
    if image not in context.features:
        found.append(_failure(MIEWID_FEATURES_MISSING, f"no MiewID features for planned image {image!r}; its shard "
                                                       "is incomplete or was not extracted"))
    if image not in context.adopted:
        found.append(_failure(S1_PREDICTION_MISSING, f"no adopted S1 prediction for planned image {image!r}"))
    return found


def _evidence(context: Context, image_a: str, image_b: str, probability: np.ndarray) -> dict[str, Any]:
    def image_block(image: str) -> dict[str, Any]:
        estimate = context.adopted[image]
        return {
            "side_probabilities": dict(zip(SIDE_CLASSES, estimate.side.tolist())),
            "visibility_probabilities": dict(zip(VISIBILITY_CLASSES, estimate.visibility.tolist())),
            "flank_yes_probability": estimate.flank,
            "in_training": estimate.in_training,
        }

    return {
        "status": EVIDENCE_STATUS,
        "method": context.s1_method,
        "version": context.s1_version,
        "images": {image_a: image_block(image_a), image_b: image_block(image_b)},
        "pair_category_probabilities": dict(zip(q2_gate.CATEGORIES, probability.tolist())),
        "most_probable_category": q2_gate.CATEGORIES[int(np.argmax(probability))],
    }


def _identity(context: Context, score: float, probability: np.ndarray, *, score_source: str) -> dict[str, Any]:
    category = int(np.argmax(probability))
    proposal_same = score >= q2_gate.THRESHOLD
    same_probability = float(q2_gate.isotonic_predict(context.category_fits[category], np.array([score]))[0])
    posterior = same_probability if proposal_same else 1.0 - same_probability
    accepted = q2_gate.accepted(q2_gate.POSTERIOR, context.rule, np.array([posterior]),
                                _ProposalOnly(np.array([proposal_same])))
    return {
        "matcher": MATCHER,
        "score": score,
        "score_source": score_source,
        "threshold": q2_gate.THRESHOLD,
        "proposal": SAME if proposal_same else DIFFERENT,
        "pair_category": q2_gate.CATEGORIES[category],
        "same_identity_probability": same_probability,
        "posterior_of_proposal": posterior,
        "rule": dict(context.rule),
        "decision": ACCEPT if bool(accepted[0]) else REVIEW,
    }


def _reference(context: Context, image_a: str, image_b: str, main: Mapping[str, Any] | None,
               score: float | None, score_check: str | None, identity: Mapping[str, Any] | None) -> dict[str, Any]:
    """Report provider identities and roles, plus the score check for a scored main pair."""
    entries = {image: context.plan_images[image] for image in (image_a, image_b)}
    same = entries[image_a]["identity"] == entries[image_b]["identity"]
    main_block = None
    if main is not None:
        main_block = {"pair_id": main["pair_id"], "pair_class": main["pair_class"],
                      "stored_score": float(main["score"]), "recomputed_score": score, "score_check": score_check}
    return {
        "status": REFERENCE_STATUS,
        "images": {image: {"role": entry["role"], "provider_identity": entry["identity"]}
                   for image, entry in entries.items()},
        "same_identity": same,
        "proposal_agrees": None if identity is None else (identity["proposal"] == SAME) == same,
        "scored_main_pair": main_block,
    }


def assess_pair(context: Context, image_a: str, image_b: str) -> dict[str, Any]:
    """Assess two images using adopted S1 estimates and the stored main-pair score or recomputed cosine.

    Any failure makes the status FAILED with evidence and identity null; the reference is still reported when both
    images are planned, and a score mismatch is itself a failure.
    """
    if image_a == image_b:
        return _record(context, image_a, image_b, [_failure(
            SAME_IMAGE, f"both images are {image_a!r}; a pair needs two distinct images")],
            evidence=None, identity=None, reference=None)
    failures = [*_input_failures(context, image_a), *_input_failures(context, image_b)]
    recomputed = None
    if image_a in context.features and image_b in context.features:
        recomputed = _pair_cosine(context.features[image_a], context.features[image_b])
    main = context.main_pairs.get(frozenset((image_a, image_b)))
    stored = float(main["score"]) if main is not None else None
    score_check = None
    if stored is not None:
        score_check = SCORE_NOT_CHECKED
        if recomputed is not None:
            score_check = SCORE_CHECK_PASS if abs(recomputed - stored) <= SCORE_TOLERANCE else SCORE_CHECK_FAIL
            if score_check == SCORE_CHECK_FAIL:
                failures.append(_failure(
                    SCORE_MISMATCH,
                    f"recomputed cosine {recomputed!r} differs from the stored score {stored!r} "
                    f"by more than {SCORE_TOLERANCE}",
                ))
    identity = None
    evidence = None
    if not failures:
        probability = pair_probabilities(context.adopted[image_a].side, context.adopted[image_a].flank,
                                         context.adopted[image_b].side, context.adopted[image_b].flank)
        evidence = _evidence(context, image_a, image_b, probability)
        score = recomputed if stored is None else stored
        identity = _identity(context, score, probability, score_source="RECOMPUTED" if stored is None else "STORED")
    in_plan = image_a in context.plan_images and image_b in context.plan_images
    reference = _reference(context, image_a, image_b, main, recomputed, score_check, identity) if in_plan else None
    return _record(context, image_a, image_b, failures, evidence=evidence, identity=identity, reference=reference)


def _record(context: Context, image_a: str, image_b: str, failures: list[dict[str, str]], *,
            evidence: Mapping[str, Any] | None, identity: Mapping[str, Any] | None,
            reference: Mapping[str, Any] | None) -> dict[str, Any]:
    return q2_gate._clean({
        "schema_version": RECORD_SCHEMA,
        "status": FAILED if failures else ASSESSED,
        "pair": {"image_a": image_a, "image_b": image_b},
        "failures": failures,
        "evidence": evidence,
        "identity": identity,
        "policy": POLICY,
        "policy_status": context.policy_status,
        "policy_rates": context.policy_rates,
        "reference": reference,
    })


def example_pairs(scores_doc: Mapping[str, Any], count: int, *, seed: int = SEED) -> dict[str, Any]:
    """Seeded HOLDOUT main pair ids per pair class, to help choose demonstration pairs. Only ids are returned: no
    score, proposal, decision or label."""
    _require(count >= 1, "count must be at least 1")
    rng = np.random.default_rng(seed)
    pair_ids = {}
    for pair_class in (q2_gate.SAME_IDENTITY, q2_gate.DIFFERENT_IDENTITY):
        ids = sorted(pair["pair_id"] for pair in scores_doc["pairs"]
                     if pair["role"] == HOLDOUT and pair["pair_class"] == pair_class)
        pair_ids[pair_class] = sorted(ids[index] for index in rng.permutation(len(ids))[:count])
    return {"seed": seed, "role": HOLDOUT, "per_class": count, "pair_ids": pair_ids}
