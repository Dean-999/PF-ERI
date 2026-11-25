"""Q6 fixed-epoch re-scoring heads and pair scoring (docs/prd.md)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Any

import numpy as np

from pferi import flank_shortcut, q2_gate, q3_gate, q4_rescoring as q4, q5_development as q5
from pferi.p1_check import pigeonhole_weights, weighted_auc


METHOD_VERSION = "pferi.q6_heads_method.1"
SEED = 20261126
REPLICATES = 2000
ENDPOINTS = ("equal_recall_fmr", "auc", "operating_recall", "operating_fmr")
SAME = q2_gate.CATEGORIES.index(q2_gate.SAME_FLANK)
RANK = 8
CHALLENGERS = ("residual", "blend", "foreground", "multi_similarity", "s_norm", "dino")
METHODS = CHALLENGERS + ("q4", "ordinary", "pca", "raw")


def _residual_embedding(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Apply x + B A x; cosine scoring supplies the final unit normalization."""
    x = np.asarray(values, dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if x.ndim not in (1, 2) or a.ndim != 2 or b.ndim != 2 \
            or a.shape[1] != x.shape[-1] or b.shape != (x.shape[-1], a.shape[0]):
        raise ValueError("residual adapter dimensions do not align")
    if not np.isfinite(x).all() or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("residual adapter inputs must be finite")
    return x + (x @ a.T) @ b.T


def _standardize(values: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if values.ndim != 1 or fit_mask.shape != values.shape or np.isinf(values).any():
        raise ValueError("standardization values and fit mask must be aligned finite or missing values")
    fit_mask = fit_mask & np.isfinite(values)
    if not fit_mask.any():
        return np.full_like(values, np.nan)
    mean = float(values[fit_mask].mean())
    scale = float(values[fit_mask].std())
    if not np.isfinite(scale) or scale == 0.0:
        return np.full_like(values, np.nan)
    return (values - mean) / scale


def _multi_similarity_loss(embeddings, identities: Sequence[str], sides: Sequence[str], *,
                           alpha: float = 2.0, beta: float = 50.0,
                           margin: float = 0.5, epsilon: float = 0.1):
    """Multi-similarity loss with mining restricted to same-side pairs."""
    torch = q4._torch()
    vectors = torch.nn.functional.normalize(embeddings, dim=1)
    identity = np.asarray(identities, dtype=str)
    side = np.asarray(sides, dtype=str)
    if vectors.ndim != 2 or vectors.shape[0] != len(identity) or side.shape != identity.shape:
        raise ValueError("embeddings, identities and sides must have aligned rows")
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("multi-similarity alpha and beta must be positive")

    same_side = torch.as_tensor(side[:, None] == side[None, :], device=vectors.device)
    same_identity = torch.as_tensor(identity[:, None] == identity[None, :], device=vectors.device)
    positive = same_side & same_identity
    positive.fill_diagonal_(False)
    negative = same_side & ~same_identity
    similarity = vectors @ vectors.T

    hardest_negative = similarity.masked_fill(~negative, float("-inf")).max(dim=1).values
    hardest_positive = similarity.masked_fill(~positive, float("inf")).min(dim=1).values
    mined_positive = positive & (similarity < hardest_negative[:, None] + epsilon)
    mined_negative = negative & (similarity > hardest_positive[:, None] - epsilon)
    positive_logits = (-alpha * (similarity - margin)).masked_fill(~mined_positive, float("-inf"))
    negative_logits = (beta * (similarity - margin)).masked_fill(~mined_negative, float("-inf"))
    zero = torch.zeros((len(identity), 1), dtype=similarity.dtype, device=similarity.device)
    positive_loss = torch.logsumexp(torch.cat((zero, positive_logits), dim=1), dim=1) / alpha
    negative_loss = torch.logsumexp(torch.cat((zero, negative_logits), dim=1), dim=1) / beta
    return (positive_loss + negative_loss).mean()


def _fit_rows(plan: Mapping[str, Any], features: Mapping[str, Any],
              records: Mapping[str, Mapping[str, Any]], fit_ids: Sequence[str]):
    identities_in_fit = set(fit_ids)
    fit_images = {image: entry for image, entry in plan["images"].items()
                  if entry["identity"] in identities_in_fit and image in features}
    if not fit_images:
        raise ValueError("Q6 fitting identities have no MiewID features")
    fit_plan = {"images": {image: {**entry, "role": "FIT"} for image, entry in fit_images.items()}}
    return q4.eligible_fit_rows(fit_plan, features, records)[1:]


def _orthonormal_rows(dimension: int, rank: int, seed: int) -> np.ndarray:
    if rank > dimension:
        raise ValueError(f"residual rank {rank} exceeds feature dimension {dimension}")
    random = np.random.default_rng(seed).standard_normal((dimension, rank))
    orthogonal, _ = np.linalg.qr(random, mode="reduced")
    return orthogonal.T.astype(np.float32, copy=False)


def _pair_residual_scores(features: np.ndarray, endpoint_a: np.ndarray, endpoint_b: np.ndarray,
                          a: np.ndarray, b: np.ndarray) -> np.ndarray:
    embeddings = _residual_embedding(features, a, b)
    return q3_gate._cosines(embeddings, endpoint_a, endpoint_b)


def _fit_heads(centered: np.ndarray, raw_fit: np.ndarray, identities: np.ndarray, sides: np.ndarray,
               pair_features: np.ndarray, endpoint_a: np.ndarray, endpoint_b: np.ndarray,
               cached_scores: np.ndarray, *, seed: int) -> dict[str, Any]:
    torch = q4._torch()
    output_dim = q4.OUTPUT_DIM
    if centered.ndim != 2 or raw_fit.shape != centered.shape:
        raise ValueError("centered and raw fitting features must be aligned matrices")
    projection = q4.pca_projection(centered, output_dim=output_dim)

    torch.manual_seed(seed)
    centered_tensor = torch.as_tensor(centered, dtype=torch.float32, device="cpu")
    raw_tensor = torch.as_tensor(raw_fit, dtype=torch.float32, device="cpu")
    ordinary = torch.nn.Parameter(torch.from_numpy(projection.T.copy()))
    dimension = raw_fit.shape[1]
    a_init = _orthonormal_rows(dimension, RANK, seed)
    residual_parameters = {
        "residual": (torch.nn.Parameter(torch.as_tensor(a_init.copy(), dtype=torch.float32)),
                     torch.nn.Parameter(torch.zeros((dimension, RANK), dtype=torch.float32))),
        "multi_similarity": (torch.nn.Parameter(torch.as_tensor(a_init.copy(), dtype=torch.float32)),
                             torch.nn.Parameter(torch.zeros((dimension, RANK), dtype=torch.float32))),
    }
    initial_scores = _pair_residual_scores(pair_features, endpoint_a, endpoint_b,
                                           residual_parameters["residual"][0].detach().numpy(),
                                           residual_parameters["residual"][1].detach().numpy())
    if not np.allclose(initial_scores, cached_scores, rtol=1e-5, atol=1e-6):
        difference = float(np.max(np.abs(initial_scores - cached_scores)))
        raise ValueError(f"rank-{RANK} residual initialization differs from cached raw MiewID scores "
                         f"(maximum absolute difference {difference:.6g})")
    parameters = {"ordinary": [ordinary], **residual_parameters}
    optimizers = {name: torch.optim.Adam(params, lr=q4.LEARNING_RATE, weight_decay=q4.WEIGHT_DECAY)
                  for name, params in parameters.items()}
    for epoch in range(1, q5.EPOCHS + 1):
        updates = dict.fromkeys(parameters, 0)
        for indexes in q4.sample_identity_side_batches(identities, sides, seed=seed + epoch):
            batch_ids, batch_sides = identities[indexes], sides[indexes]
            raw = raw_tensor[indexes]
            for name, optimizer in optimizers.items():
                optimizer.zero_grad(set_to_none=True)
                if name == "ordinary":
                    embedded = centered_tensor[indexes] @ ordinary.T
                else:
                    a, b = residual_parameters[name]
                    embedded = raw + (raw @ a.T) @ b.T
                if name == "multi_similarity":
                    loss = _multi_similarity_loss(embedded, batch_ids, batch_sides)
                else:
                    loss = q4.batch_hard_triplet_loss(embedded, batch_ids, batch_sides, flank_aware=name == "residual")
                if loss is not None:
                    loss.backward()
                    optimizer.step()
                    updates[name] += 1
        for name, count in updates.items():
            if not count:
                raise ValueError(f"no valid Q6 {name} training updates in epoch {epoch}")
    return {"pca": projection, "ordinary": ordinary.detach().numpy().T,
            **{name: (a.detach().numpy(), b.detach().numpy()) for name, (a, b) in residual_parameters.items()}}


def _pair_values(values, pairs, name):
    scores = np.array([values.get(pair["pair_id"], np.nan) for pair in pairs], dtype=float)
    if scores.shape != (len(pairs),) or np.isinf(scores).any():
        raise ValueError(f"invalid {name} pair scores")
    return scores


def _s_norm(q4_scores: np.ndarray, q4_embeddings: np.ndarray, endpoint_a: np.ndarray,
            endpoint_b: np.ndarray, pairs: Sequence[Mapping[str, Any]], table: q2_gate.PairTable,
            records: Mapping[str, Mapping[str, Any]],
            eligible_identities: np.ndarray, eligible_sides: np.ndarray,
            eligible_embeddings: np.ndarray, *, seed: int, ordinary_scores) -> np.ndarray:
    groups = defaultdict(list)
    for i, key in enumerate(zip(eligible_sides, eligible_identities)):
        groups[key].append(i)
    rng = np.random.default_rng(seed)
    cohort = defaultdict(list)
    for (side, _identity), indexes in sorted(groups.items()):
        cohort[side].append(eligible_embeddings[rng.choice(indexes)])

    # The more probable lateral side: a SAME_FLANK pair can have an endpoint whose overall argmax is non-lateral.
    sides = {image: max(("LEFT", "RIGHT"), key=records[image]["side_probabilities"].__getitem__)
             for pair in pairs for image in (pair["image_a"], pair["image_b"])}
    result = np.array(ordinary_scores, dtype=float)
    same = table.category == SAME
    total = np.zeros(np.sum(same))
    for endpoint, partner in ((endpoint_a, "image_b"), (endpoint_b, "image_a")):
        partner_sides = np.array([sides[pairs[i][partner]] for i in np.flatnonzero(same)])
        for side in np.unique(partner_sides):
            selected = partner_sides == side
            if not cohort[side]:
                raise ValueError(f"S-norm has no fitting cohort for {side!r}")
            index, inverse = np.unique(endpoint[same][selected], return_inverse=True)
            cosines = q4_embeddings[index] @ np.asarray(cohort[side]).T
            sd = cosines.std(axis=1)
            if np.any(sd == 0):
                raise ValueError(f"S-norm cohort variance is zero for side {side}")
            total[selected] += (q4_scores[same][selected] - cosines.mean(axis=1)[inverse]) / sd[inverse]
    result[same] = total / 2
    return result


def _require_development(entries, pairs):
    roles = {"FIT", "TUNE"}
    if any(entry["role"] not in roles for entry in entries.values()) or any(p["role"] not in roles for p in pairs):
        raise ValueError("Q6 refuses HOLDOUT images or pairs")
    for pair in pairs:
        for end in ("a", "b"):
            entry = entries[pair["image_" + end]]
            if entry["identity"] != pair["identity_" + end] or entry["role"] != pair["role"]:
                raise ValueError("Q6 pair endpoint outside its development role")


def score_methods(plan: Mapping[str, Any], features: Mapping[str, Any],
                  records: Mapping[str, Mapping[str, Any]], fit_ids: Sequence[str],
                  pairs: Sequence[Mapping[str, Any]], table: q2_gate.PairTable,
                  foreground: Mapping[str, Any], dino: Mapping[str, Any], *, seed: int) -> dict[str, np.ndarray]:
    """Fit Q6 heads on fit_ids and return scores aligned to pairs and table."""
    _require_development(plan["images"], pairs)
    if not pairs or not np.array_equal(table.pair_id, [pair["pair_id"] for pair in pairs]):
        raise ValueError("Q6 pairs and pair table must have the same nonempty order")
    fit_ids = tuple(fit_ids)
    if not fit_ids or len(fit_ids) != len(set(fit_ids)):
        raise ValueError("Q6 fitting identities must be a nonempty unique collection")

    eligible, identities, sides = _fit_rows(plan, features, records, fit_ids)
    incumbent = q5.train_head(plan, features, records, fit_ids, seed=seed)
    mean = incumbent["mean"]
    _, normalized, a, b = q4._pair_feature_matrix(features, pairs)
    heads = _fit_heads(eligible - mean, eligible, identities, sides, normalized, a, b, table.score, seed=seed)
    centered = normalized - mean
    scores = {name: q4._projected_pair_scores(centered, heads[name], a, b) for name in ("ordinary", "pca")}
    embeddings = q3_gate._normalize(centered @ incumbent["flank_aware"])
    scores["q4"] = np.sum(embeddings[a] * embeddings[b], axis=1, dtype=np.float32)
    scores["raw"] = table.score
    for name in ("residual", "multi_similarity"):
        scores[name] = _pair_residual_scores(normalized, a, b, *heads[name])
    fit_strangers = _within(table, fit_ids) & ~table.same & (table.category == SAME)
    z_q4 = _standardize(scores["q4"], fit_strangers)
    scores["blend"] = 0.5 * (z_q4 + _standardize(scores["raw"], fit_strangers))
    for name, channel, weight in (("foreground", foreground, 0.25), ("dino", dino, 0.10)):
        z_channel = _standardize(_pair_values(channel, pairs, name), fit_strangers)
        scores[name] = (1 - weight) * z_q4 + weight * z_channel
    cohort_embeddings = q3_gate._normalize((eligible - mean) @ incumbent["flank_aware"])
    scores["s_norm"] = _s_norm(scores["q4"], embeddings, a, b, pairs, table, records,
                               identities, sides, cohort_embeddings, seed=seed, ordinary_scores=scores["q4"])
    return scores


def make_folds(groups, seed=SEED):
    return q3_gate.partition_groups(groups, np.random.default_rng(seed), (0.2,) * 5)


def _roc_rows(pos, neg, target_mass):
    """Descending distinct scores. Take the minimum FPR attaining the target,
    accepting a common fraction of the boundary tie. Zero recall starts at (0,0).
    """
    cp, cn = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
    rows = np.arange(len(pos))
    ix = np.argmax(cp >= target_mass[:, None], axis=1)
    p, n = pos[rows, ix], neg[rows, ix]
    before = cp[rows, ix] - p
    fraction = np.divide(target_mass - before, p, out=np.zeros_like(p), where=p > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        fmr = (cn[rows, ix] - n + fraction * n) / cn[:, -1]
        auc = (pos * (cn[:, -1:] - cn + 0.5 * neg)).sum(axis=1) / (cp[:, -1] * cn[:, -1])
    fmr[target_mass == 0] = 0
    fmr[(cp[:, -1] == 0) | (cn[:, -1] == 0)] = np.nan
    return fmr, auc


def equal_recall_fmr(scores, positive, weights, target):
    scores, positive, weights = np.asarray(scores), np.asarray(positive, bool), np.asarray(weights, float)
    if not 0 <= target <= 1:
        raise ValueError("target recall outside [0, 1]")
    if not scores.size:
        return np.nan
    _, code = np.unique(-scores, return_inverse=True)
    pos = np.bincount(code, weights * positive)
    neg = np.bincount(code, weights * ~positive)
    return float(_roc_rows(pos[None], neg[None], np.array([pos.sum() * target]))[0][0])


def _metrics_rows(values, positive, raw, weights, threshold, tie_fraction):
    """Compute identical weighted ROC statistics for point and bootstrap draws in blocks."""
    # Preserve the float64 calibration cut even when it lies between two float32 scores.
    values = np.asarray(values, dtype=float)
    result = np.full((len(weights), 4), np.nan)
    if not len(values):
        return result
    order = np.argsort(-values, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(values[order]))]
    hits = positive & (raw >= q2_gate.THRESHOLD)
    proposal = (values > threshold).astype(float) + tie_fraction * (values == threshold)
    for start in range(0, len(weights), 64):
        block = slice(start, start + 64)
        w = weights[block]
        ordered = w[:, order]
        pos = np.add.reduceat(ordered * positive[order], starts, axis=1)
        neg = np.add.reduceat(ordered * ~positive[order], starts, axis=1)
        result[block, 0], result[block, 1] = _roc_rows(pos, neg, w[:, hits].sum(axis=1))
        if not np.isnan(threshold):
            with np.errstate(invalid="ignore", divide="ignore"):
                result[block, 2] = (w[:, positive] * proposal[positive]).sum(axis=1) / pos.sum(axis=1)
                result[block, 3] = (w[:, ~positive] * proposal[~positive]).sum(axis=1) / neg.sum(axis=1)
    result[0, 1] = weighted_auc(values, positive, weights[0])
    return result


def _operating_rule(name, calibration, support):
    if calibration is None:
        return np.nan, 0.
    if name == "raw":
        return q2_gate.THRESHOLD, 1.
    table, scores = calibration
    use = support & table.same & (table.category == SAME)
    raw, values = table.score[use], scores[name][use]
    if not len(raw):
        return np.nan, 0.
    count = np.count_nonzero(raw >= q2_gate.THRESHOLD)
    if count:
        boundary = np.partition(values, -count)[-count]
        above, tied = np.sum(values > boundary), np.sum(values == boundary)
        if above + tied > count:
            return float(boundary), (count - above) / tied
    return q4.matched_recall_threshold(raw, values), 1.


def fold_estimates(table, scores, identities, *, seed, replicates, calibration=None):
    """Row zero is observed. Later rows use paired draws of all evaluation identities.
    Each reference uses its challenger's calibration and evaluation channel support.
    """
    identities = sorted(identities)
    same = table.category == SAME
    codes = {identity: i for i, identity in enumerate(identities)}
    a, b = ([codes[x] for x in col[same]] for col in (table.identity_a, table.identity_b))
    draws = q5._bootstrap_multiplicity(identities, seed=seed, replicates=replicates)
    weights = np.vstack([np.ones(len(a)), *[pigeonhole_weights(draw, a, b) for draw in draws]])
    estimates, rules, cache = {}, {}, {}
    for method, candidate in scores.items():
        use = np.isfinite(candidate[same])
        cal_use = np.isfinite(calibration[1][method]) if calibration else None
        support_key = (use.tobytes(), cal_use.tobytes() if calibration else None)
        for name in dict.fromkeys((method, "q4", "raw")):
            key = (name, support_key)
            if key not in cache:
                rule = _operating_rule(name, calibration, cal_use)
                values = scores[name][same][use]
                cache[key] = (_metrics_rows(values, table.same[same][use], table.score[same][use],
                                             weights[:, use], *rule), rule)
            metrics, rule = cache[key]
            if name == method:
                estimates[method, method] = metrics
                rules[method] = {"threshold": rule[0], "boundary_accept_fraction": rule[1]}
            else:
                estimates[method, name] = estimates[method, method] - metrics
                if calibration and not np.all(cal_use):
                    rules[method][name + "_on_common_support"] = {"threshold": rule[0],
                                                                  "boundary_accept_fraction": rule[1]}
        genuine = use & table.same[same]
        rules[method]["evaluation_raw_target_recall"] = (float(np.mean(table.proposal_same[same][genuine]))
                                                       if genuine.any() else None)
    return estimates, rules


def primary_decision(fmr_ci, auc_ci, recall_delta):
    if (fmr_ci is None or auc_ci is None or not np.isfinite(recall_delta)
            or not (fmr_ci[1] < 0 and auc_ci[0] > 0)):
        return "INCONCLUSIVE"
    return "RANKING_ONLY" if recall_delta < 0 else "ADOPTED"


def choose_secondary(mean_fmr, mean_auc, paired_se, eligible):
    passing = [m for m in CHALLENGERS if m in eligible and mean_auc[m] >= mean_auc["q4"]
               and mean_fmr["q4"] - mean_fmr[m] > paired_se[m, "q4"]]
    if not passing:
        return "q4"
    best = min(passing, key=mean_fmr.get)
    return next(m for m in passing if m == best or
                mean_fmr[m] - mean_fmr[best] <= paired_se[m, best])


def _within(table, ids):
    return np.isin(table.identity_a, ids) & np.isin(table.identity_b, ids)


def _fit_and_score(data, roles, foreground, dino, seed):
    plan, features, records, pairs, table = data
    masks = [_within(table, role) for role in roles]
    used = np.logical_or.reduce(masks)
    subset = q2_gate._subset(table, used)
    scores = score_methods(plan, features, records, roles[0], [pairs[i] for i in np.flatnonzero(used)],
                           subset, foreground, dino, seed=seed)
    return [(q2_gate._subset(table, mask), {m: v[mask[used]] for m, v in scores.items()}) for mask in masks]


def _inner_choice(data, fitting, foreground, dino, seed, eligible):
    rows = []
    splits = []
    for j, held in enumerate(fitting):
        train = sorted(i for k, fold in enumerate(fitting) if j != k for i in fold)
        _, (table, scores) = _fit_and_score(data, [train, held], foreground, dino, seed + j)
        estimates, _ = fold_estimates(table, scores, held, seed=seed+j, replicates=REPLICATES)
        rows.append(estimates)
        splits.append({"fit": train, "score": held})
    averages = {m: np.mean([r[m, m] for r in rows], axis=0) for m in (*CHALLENGERS, "q4")}
    fmr = {m: a[0, 0] for m, a in averages.items()}
    auc = {m: a[0, 1] for m, a in averages.items()}
    se = {}
    contenders = [m for m in CHALLENGERS if m in eligible]
    for m in contenders:
        for other in (*contenders, "q4"):
            # All contenders share the full pair population.
            diff = averages[m][1:, 0] - averages[other][1:, 0]
            defined = diff[np.isfinite(diff)]
            se[m, other] = np.std(defined, ddof=1) if len(defined) > 1 else np.nan
    winner = choose_secondary(fmr, auc, se, eligible)
    return winner, {"rotations": splits, "mean_equal_recall_fmr": fmr, "mean_auc": auc,
                    "paired_se": {m: {n: se[m, n] for n in (*contenders, "q4")} for m in contenders},
                    "full_coverage_candidates": sorted(eligible)}


def _gates(parts, calibration_ids, seed):
    (train, ts), (cal, cs), (ev, es) = parts
    draws = q5._bootstrap_multiplicity(calibration_ids, seed=seed, replicates=q5.SELECTION_REPLICATES)
    gates = {}
    for m in ("raw", "q4", "residual"):
        cp = q5.posterior_scores(train, cal, ts[m], cs[m])
        ep = q5.posterior_scores(train, ev, ts[m], es[m])
        rule = q5.robust_select_rule(cp, cal, draws, calibration_ids)
        accept = q2_gate.accepted(q2_gate.POSTERIOR, rule, ep, ev)
        metrics = q3_gate.metrics(ev.same, ev.proposal_same, accept)
        metrics.update(false_merges=int(np.sum(accept & ev.proposal_same & ~ev.same)),
                       false_splits=int(np.sum(accept & ~ev.proposal_same & ev.same)))
        gates[m] = {"rule": rule, "evaluation": metrics}
    return gates


def _report_metrics(values, bootstrap=False):
    result = dict(zip(ENDPOINTS, values[0]))
    if bootstrap:
        for k, name in enumerate(ENDPOINTS):
            result[name] = {"difference": values[0, k], **q2_gate._interval_block(values[1:, k])}
    return result


def run(data, groups, foreground, dino, *, rotations=5, progress=None):
    plan, features, records, pairs, table = data
    if not 1 <= rotations <= 5:
        raise ValueError("Q6 requires one to five rotations")
    entries = plan["images"]
    _require_development(entries, pairs)
    if (set(features) - entries.keys() or set(records) - entries.keys()
            or {i for group in groups for i in group} != {v["identity"] for v in entries.values()}):
        raise ValueError("Q6 development images, features and identity groups disagree")
    if not np.array_equal(table.pair_id, [p["pair_id"] for p in pairs]):
        raise ValueError("Q6 pair order differs from pair table")
    categories = flank_shortcut.most_probable_categories(pairs, records)
    if not np.array_equal(np.asarray(q2_gate.CATEGORIES)[table.category], categories):
        raise ValueError("Q6 pair categories disagree with S1 predictions")
    folds = make_folds(groups)
    # The coverage restriction is a property of the cached input, independent of labels or scores.
    eligible = set(CHALLENGERS)
    coverage = {}
    for method, channel in (("foreground", foreground), ("dino", dino)):
        coverage[method] = sum(np.isfinite(channel.get(p["pair_id"], np.nan)) for p in pairs)
        if coverage[method] < len(pairs):
            eligible.remove(method)
    development_plan = {"images": {i: {**v, "role": "FIT"} for i, v in entries.items()}}
    counts = Counter(q4.eligible_fit_rows(development_plan, features, records)[2])
    results, samples, frequencies = [], [], Counter()
    for j in range(rotations):
        start = perf_counter()
        ev, cal = folds[j], folds[(j+1) % 5]
        fitting = [fold for k, fold in enumerate(folds) if k not in (j, (j+1) % 5)]
        train = sorted(i for fold in fitting for i in fold)
        seed = SEED + 4*j
        chosen, inner = _inner_choice(data, fitting, foreground, dino, seed, eligible)
        frequencies[chosen] += 1
        parts = _fit_and_score(data, [train, cal, ev], foreground, dino, seed + 3)
        gates = _gates(parts, cal, seed + 3)
        cal_table, cal_scores = parts[1]
        ev_table, ev_scores = parts[2]
        estimates, rules = fold_estimates(ev_table, ev_scores, ev, seed=seed+3, replicates=REPLICATES,
                                         calibration=(cal_table, cal_scores))
        for ref in ("selected", "q4", "raw"):
            if ref == "selected":
                estimates["selected", ref] = estimates[chosen, chosen]
            elif ref == chosen:
                estimates["selected", ref] = estimates[chosen, chosen] - estimates[chosen, chosen]
            else:
                estimates["selected", ref] = estimates[chosen, ref]
        samples.append(estimates)
        role_counts = {}
        for role, ids, (sub, _) in zip(("fit", "calibration", "evaluation"), (train, cal, ev), parts):
            same = sub.category == SAME
            role_counts[role] = {"identities": ids, "identity_count": len(ids),
                                 "eligible_lateral_images": sum(counts[i] for i in ids),
                                 "pairs": len(sub), "same_flank_genuine": int(np.sum(same & sub.same)),
                                 "same_flank_strangers": int(np.sum(same & ~sub.same))}
            for m, channel in (("foreground", foreground), ("dino", dino)):
                covered = np.array([np.isfinite(channel.get(i, np.nan)) for i in sub.pair_id])
                role_counts[role][m] = {"pairs_covered": int(covered.sum()),
                                        "same_flank_genuine": int(np.sum(same & sub.same & covered)),
                                        "same_flank_strangers": int(np.sum(same & ~sub.same & covered))}
        elapsed = perf_counter() - start
        results.append({"rotation": j, "seed": seed, "counts": role_counts, "gate": gates,
                        "selected": chosen, "inner_selection": inner, "thresholds": rules,
                        "metrics": {m: _report_metrics(estimates[m, m]) for m in (*METHODS, "selected")},
                        "elapsed_seconds": elapsed})
        if progress:
            progress(j, elapsed)
    summary = {}
    for method in (*METHODS, "selected"):
        metrics = np.mean([s[method, method] for s in samples], axis=0)
        summary[method] = _report_metrics(metrics)
        for ref in ("q4", "raw"):
            delta = (metrics - metrics if method == ref else np.mean([s[method, ref] for s in samples], axis=0))
            summary[method]["versus_" + ref] = _report_metrics(delta, bootstrap=True)
    primary = summary["residual"]["versus_q4"]
    decision = primary_decision(primary["equal_recall_fmr"]["interval_95"], primary["auc"]["interval_95"],
                                primary["operating_recall"]["difference"]) if rotations == 5 else None
    return {"results": results, "summary": summary, "choice_frequencies": {m: frequencies[m] for m in (*CHALLENGERS, "q4")},
            "no_rule_folds": {m: sum(r["gate"][m]["rule"]["status"] == q2_gate.INFEASIBLE for r in results)
                              for m in gates}, "freeze_decision": decision,
            "development_pairs": len(pairs), "channel_covered_pairs": coverage,
            "full_population_eligible_challengers": sorted(eligible),
            "notes": ["Conditional on existing S1 predictions, FIT group-cross-fitted and TUNE from the FIT fit.",
                      "Keeping only within-role pairs changes the pair mix and therefore descriptive gate coverage.",
                      "At exact raw recall use the minimum FMR, accepting a fraction of the boundary tie. AUC gives ties half credit.",
                      "Operating rules transfer Q4 matched thresholds, with fractional acceptance for an indivisible calibration tie. Raw retains its frozen threshold.",
                      "Nested ties use the paired standard error of the difference with the lowest-FMR eligible method.",
                      "Intervals resample evaluation identities with the fitted heads, selected method, and calibration rules fixed.",
                      "Fold means have equal weight. Differences use common channel support and shared identity draws. Undefined replicates are counted separately."]}
