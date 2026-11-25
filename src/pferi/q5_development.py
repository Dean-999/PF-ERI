"""Q5 identity-disjoint development of the below-5% gate (docs/prd.md)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import replace
from typing import Any

import numpy as np

from pferi import q2_gate, q3_gate, q4_rescoring as q4
from pferi.p1_check import pigeonhole_weights


METHOD_VERSION = "pferi.q5_development_method.1"
EPOCHS = 5
SELECTION_REPLICATES = 500
SELECTION_UPPER_PERCENTILE = 90
FREEZE_COVERAGE = 0.05
FREEZE_EXCEEDANCE_FRACTION = 0.10
CANDIDATES = ("C0", "C1", "C2", "C3")


def train_head(plan: Mapping[str, Any], features: Mapping[str, Any],
               predictions: Mapping[str, Mapping[str, Any]], training: Set[str] | Sequence[str], *,
               seed: int) -> dict[str, np.ndarray]:
    """Train Q4's flank-aware head for five fixed epochs on the partition's training identities."""
    identities_in_training = set(training)
    training_images = {
        image: entry for image, entry in plan["images"].items()
        if entry["identity"] in identities_in_training and image in features
    }
    if not training_images:
        raise ValueError("Q5 training identities have no MiewID features")

    image_ids = sorted(training_images)
    normalized = np.stack([q4._unit(features[image], image=image) for image in image_ids])
    if normalized.shape[1] != q4.FEATURE_DIM:
        raise ValueError(f"Q5 training expects {q4.FEATURE_DIM}-dimension MiewID features")
    mean = np.mean(normalized, axis=0, dtype=np.float32)

    fit_plan = {"images": {image: {**entry, "role": "FIT"} for image, entry in training_images.items()}}
    _, eligible, animal, side = q4.eligible_fit_rows(fit_plan, features, predictions)
    fit = eligible - mean

    torch = q4._torch()
    torch.manual_seed(seed)
    projection = q4.pca_projection(fit, q4.OUTPUT_DIM)
    x = torch.as_tensor(fit, dtype=torch.float32, device="cpu")
    parameter = torch.nn.Parameter(torch.as_tensor(projection.T.copy(), dtype=torch.float32, device="cpu"))
    optimizer = torch.optim.Adam([parameter], lr=q4.LEARNING_RATE, weight_decay=q4.WEIGHT_DECAY)
    for epoch in range(1, EPOCHS + 1):
        batches = q4.sample_identity_side_batches(animal, side, seed=seed + epoch)
        updates = 0
        for indexes in batches:
            optimizer.zero_grad(set_to_none=True)
            embedded = x[indexes] @ parameter.T
            loss = q4.batch_hard_triplet_loss(embedded, animal[indexes], side[indexes], flank_aware=True)
            if loss is None:
                continue
            loss.backward()
            optimizer.step()
            updates += 1
        if updates == 0:
            raise ValueError(f"no valid Q5 flank-aware training updates in epoch {epoch}")
    return {"mean": mean, "flank_aware": parameter.detach().cpu().numpy().T.astype(np.float32, copy=True)}


def score_head(features: Mapping[str, Any], head: Mapping[str, Any],
               pairs: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Score pairs by cosine after Q4 normalization, centering, projection and projected L2 normalization."""
    mean = np.asarray(head["mean"], dtype=np.float32)
    projection = np.asarray(head["flank_aware"], dtype=np.float32)
    if mean.ndim != 1 or projection.ndim != 2 or projection.shape[0] != mean.size:
        raise ValueError("Q5 head has incompatible mean and projection dimensions")
    _, normalized, endpoint_a, endpoint_b = q4._pair_feature_matrix(features, pairs)
    return q4._projected_pair_scores(normalized - mean, projection, endpoint_a, endpoint_b)


def posterior_scores(fit_table: q2_gate.PairTable, target_table: q2_gate.PairTable,
                     fit_score: np.ndarray, target_score: np.ndarray) -> np.ndarray:
    """Fit Q2 category isotonic maps and return P(the raw matcher proposal is correct)."""
    fit_score = np.asarray(fit_score, dtype=float)
    target_score = np.asarray(target_score, dtype=float)
    if fit_score.shape != fit_table.score.shape or target_score.shape != target_table.score.shape \
            or not np.isfinite(fit_score).all() or not np.isfinite(target_score).all():
        raise ValueError("calibration scores must be finite and aligned to their pair tables")
    fits = q2_gate.category_calibration(replace(fit_table, score=fit_score))
    same_probability = q2_gate._same_probability(fits, target_table.category, target_score)
    return np.where(target_table.proposal_same, same_probability, 1.0 - same_probability)


def _dyad_codes(table: q2_gate.PairTable, identities: Sequence[str]) \
        -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    identity_values = list(identities)
    if len(identity_values) != len(set(identity_values)) or not identity_values:
        raise ValueError("selection identities must be a nonempty unique list")
    pair_identities = np.concatenate((table.identity_a, table.identity_b))
    if not set(pair_identities.tolist()).issubset(identity_values):
        raise ValueError("every selection-pair identity must be in the selection partition")
    identity_index = {identity: index for index, identity in enumerate(identity_values)}
    index_a = np.fromiter((identity_index[value] for value in table.identity_a), dtype=int, count=len(table))
    index_b = np.fromiter((identity_index[value] for value in table.identity_b), dtype=int, count=len(table))
    dyad_key = np.minimum(index_a, index_b) * len(identity_values) + np.maximum(index_a, index_b)
    unique_dyads, pair_dyad = np.unique(dyad_key, return_inverse=True)
    return (unique_dyads // len(identity_values), unique_dyads % len(identity_values), pair_dyad,
            int(unique_dyads.size))


def _dyad_threshold_counts(values: np.ndarray, table: q2_gate.PairTable, pair_dyad: np.ndarray,
                           dyad_count: int, thresholds: np.ndarray, *, proposal_same: bool) -> np.ndarray:
    """Count accepted true SAME and DIFFERENT pairs per dyad on one proposal branch."""
    score_bin = np.searchsorted(thresholds, values, side="right") - 1
    branch = (table.proposal_same == proposal_same) & (score_bin >= 0)
    counts = np.empty((dyad_count, 2, len(thresholds)), dtype=float)
    for metric, truth in enumerate((table.same, ~table.same)):
        selected = branch & truth
        histogram = np.bincount(pair_dyad[selected] * len(thresholds) + score_bin[selected],
                                minlength=dyad_count * len(thresholds))
        histogram = histogram.reshape(dyad_count, len(thresholds))
        counts[:, metric] = np.cumsum(histogram[:, ::-1], axis=1)[:, ::-1]
    return counts


def robust_select_rule(values: np.ndarray, table: q2_gate.PairTable, multiplicity: np.ndarray,
                       identities: Sequence[str]) -> dict[str, Any]:
    """Select the largest rule passing both shared identity-bootstrap upper limits."""
    values = np.asarray(values, dtype=float)
    multiplicity = np.asarray(multiplicity, dtype=int)
    if values.shape != (len(table),) or not np.isfinite(values).all():
        raise ValueError("posterior values must be finite and aligned to the selection pairs")
    identity_count = len(identities)
    if multiplicity.ndim != 2 or multiplicity.shape[1] != identity_count or multiplicity.shape[0] < 1 \
            or np.any(multiplicity < 0) or not np.all(multiplicity.sum(axis=1) == identity_count):
        raise ValueError("bootstrap multiplicities must be replicate-by-identity draws summing to identity count")

    proposal = table.proposal_same
    same_thresholds = np.append(np.unique(values[proposal]), np.inf)
    different_thresholds = np.append(np.unique(values[~proposal]), np.inf)
    dyad_a, dyad_b, pair_dyad, dyad_count = _dyad_codes(table, identities)
    same_branch = _dyad_threshold_counts(values, table, pair_dyad, dyad_count, same_thresholds,
                                         proposal_same=True)
    different_branch = _dyad_threshold_counts(values, table, pair_dyad, dyad_count, different_thresholds,
                                              proposal_same=False)
    dyad_weights = np.stack([pigeonhole_weights(draw, dyad_a, dyad_b) for draw in multiplicity])

    def weighted_counts(counts):
        weighted = dyad_weights @ counts.reshape(dyad_count, -1)
        return weighted.reshape(len(multiplicity), 2, counts.shape[-1]).transpose(1, 0, 2)

    true_positive, false_merge = weighted_counts(same_branch)
    false_split, true_negative = weighted_counts(different_branch)
    same_branch_accepted = same_branch.sum(axis=(0, 1))
    different_branch_accepted = different_branch.sum(axis=(0, 1))
    best = None
    for same_index in range(same_thresholds.size):
        merges = false_merge[:, same_index, None]
        accepted_different = merges + true_negative
        accepted_same = true_positive[:, same_index, None] + false_split
        fm = np.divide(merges, accepted_different, out=np.ones_like(accepted_different), where=accepted_different > 0)
        fs = np.divide(false_split, accepted_same, out=np.ones_like(accepted_same), where=accepted_same > 0)
        fm_upper = np.percentile(fm, SELECTION_UPPER_PERCENTILE, axis=0)
        fs_upper = np.percentile(fs, SELECTION_UPPER_PERCENTILE, axis=0)
        feasible = (fm_upper <= q2_gate.FMR_LIMIT) & (fs_upper <= q2_gate.FSR_LIMIT)
        if not feasible.any():
            continue
        counts = same_branch_accepted[same_index] + different_branch_accepted
        counts = np.where(feasible, counts, -1)
        top = int(counts.max())
        different_index = int(np.flatnonzero(counts == top)[-1])
        if best is None or top >= best[0]:
            diagnostics = {
                "false_merge_upper_90": float(fm_upper[different_index]),
                "false_split_upper_90": float(fs_upper[different_index]),
                "undefined_false_merge_replicates": int(np.count_nonzero(accepted_different[:, different_index] == 0)),
                "undefined_false_split_replicates": int(np.count_nonzero(accepted_same[:, different_index] == 0)),
                "replicates": int(multiplicity.shape[0]),
            }
            best = (top, same_index, different_index, diagnostics)
    grid = {"method": "unique", "t_same_candidates": int(same_thresholds.size),
            "t_diff_candidates": int(different_thresholds.size)}
    if best is None:
        return {"status": q2_gate.INFEASIBLE, "t_same": None, "t_diff": None,
                "bootstrap": None, "threshold_grid": grid}
    _, same_index, different_index, diagnostics = best
    return {"status": q2_gate.SELECTED, "t_same": float(same_thresholds[same_index]),
            "t_diff": float(different_thresholds[different_index]), "bootstrap": diagnostics,
            "threshold_grid": grid}


def _bootstrap_multiplicity(identities: Sequence[str], *, seed: int, replicates: int) -> np.ndarray:
    identity_values = list(identities)
    if len(identity_values) != len(set(identity_values)) or not identity_values:
        raise ValueError("selection identities must be a nonempty unique list")
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(identity_values), np.full(len(identity_values), 1 / len(identity_values)),
                           size=replicates)


def evaluate_partition(plan: Mapping[str, Any], features: Mapping[str, Any],
                       predictions: Mapping[str, Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]],
                       table: q2_gate.PairTable, training: Set[str] | Sequence[str],
                       selection: Set[str] | Sequence[str], evaluation: Set[str] | Sequence[str], *,
                       seed: int, replicates: int = SELECTION_REPLICATES) -> dict[str, Any]:
    """Train one fixed-epoch head, select four rules, and evaluate on disjoint identities."""
    if not np.array_equal(table.pair_id, [pair["pair_id"] for pair in pairs]):
        raise ValueError("Q5 pairs and pair table must have the same order")
    if replicates < 1:
        raise ValueError("Q5 selection needs at least one identity bootstrap replicate")
    training, selection, evaluation = set(training), set(selection), set(evaluation)
    if training & selection or training & evaluation or selection & evaluation:
        raise ValueError("Q5 partition identity sets must be disjoint")

    def within(identities):
        identities = sorted(identities)
        return np.isin(table.identity_a, identities) & np.isin(table.identity_b, identities)

    train, select, evaluate = map(within, (training, selection, evaluation))
    if not train.any() or not select.any() or not evaluate.any():
        raise ValueError("each Q5 partition requires training, selection, and evaluation pairs")
    # Keep pair records, raw scores and all masks in the same input order.
    used = train | select | evaluate
    pairs = [pairs[i] for i in np.flatnonzero(used)]
    table = q2_gate._subset(table, used)
    train, select, evaluate = train[used], select[used], evaluate[used]
    training_table, selection_table, evaluation_table = (q2_gate._subset(table, mask)
                                                         for mask in (train, select, evaluate))
    head = train_head(plan, features, predictions, training, seed=seed)
    score = score_head(features, head, pairs)
    identities = sorted(selection)
    draws = _bootstrap_multiplicity(identities, seed=seed, replicates=replicates)
    result = {}
    for scores, point, robust in ((table.score, "C0", "C2"), (score, "C1", "C3")):
        posterior = posterior_scores(training_table, table, scores[train], scores)
        rules = {
            point: q2_gate.select_rule(q2_gate.POSTERIOR, posterior[select], selection_table),
            robust: robust_select_rule(posterior[select], selection_table, draws, identities),
        }
        for candidate, rule in rules.items():
            result[candidate] = {"rule": rule}
            for name, mask, subset in (("selection", select, selection_table),
                                       ("evaluation", evaluate, evaluation_table)):
                accept = q2_gate.accepted(q2_gate.POSTERIOR, rule, posterior[mask], subset)
                result[candidate][name] = q3_gate.metrics(subset.same, subset.proposal_same, accept)
    return result


def summarize(partitions: Sequence[Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """Summarize partition evaluation rates and coverage, retaining undefined-rate counts."""
    if not partitions:
        raise ValueError("Q5 summary needs at least one partition")
    summaries = {}
    count = len(partitions)
    for candidate in CANDIDATES:
        rows = [partition[candidate] for partition in partitions]
        coverage = np.array([row["evaluation"]["coverage"] for row in rows], dtype=float)
        q1, median, q3 = np.percentile(coverage, [25, 50, 75]).tolist()
        block = {
            "coverage": {"q1": float(q1), "median": float(median), "q3": float(q3)},
            "no_rule_partitions": sum(row["rule"]["status"] == q2_gate.INFEASIBLE for row in rows),
        }
        for key, limit in (("false_merge_rate", q2_gate.FMR_LIMIT), ("false_split_rate", q2_gate.FSR_LIMIT)):
            rates = [row["evaluation"][key] for row in rows]
            defined = [rate for rate in rates if rate is not None]
            exceeded = sum(rate > limit for rate in defined)
            block[key] = {
                "exceeded": int(exceeded), "defined": int(len(defined)), "undefined": int(count - len(defined)),
                "fraction_of_partitions_above": float(exceeded / count),
                "fraction_of_defined_above": float(exceeded / len(defined)) if defined else None,
            }
        summaries[candidate] = block
    return {"partitions": count, "candidates": summaries}


def freeze_decision(summary: Mapping[str, Any]) -> str:
    """Apply the frozen C3-first, then C2 fallback rule."""
    def passes(candidate: str) -> bool:
        block = summary["candidates"][candidate]
        return (block["false_merge_rate"]["fraction_of_partitions_above"] <= FREEZE_EXCEEDANCE_FRACTION
                and block["false_split_rate"]["fraction_of_partitions_above"] <= FREEZE_EXCEEDANCE_FRACTION
                and block["coverage"]["median"] >= FREEZE_COVERAGE)

    if passes("C3"):
        return "C3"
    if passes("C2"):
        return "C2"
    return "BELOW_LIMIT_NOT_REACHED_IN_DEVELOPMENT"
