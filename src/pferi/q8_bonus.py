"""Q8 flank-bonus removal on the frozen development population."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import ceil

import numpy as np

from pferi import flank_shortcut, p1_check, q2_gate, q3_gate, q4_rescoring as q4
from pferi import q5_development as q5, q6_heads as q6, q7_local, side_estimator


METHOD_VERSION = "pferi.q8_bonus_method.1"
METHODS = ("raw", "residual", "c1", "c2")
EXPANSION_SEED = 20261114
LAM = 1.0
TAU = 0.05
BAND = (0.45, 0.55)
MARGIN = 0.02
CATEGORIES = q2_gate.CATEGORIES
SAME_FLANK, OPPOSITE_FLANK, LIMITED = CATEGORIES
BONUS = "flank_among_strangers"
RECOGNITION = "recognition_control"
CROSS_FLANK = "cross_flank_identity"


def expand_population(plan, features, records, evaluation_ids, main_pairs, rng):
    """Draw at most one extra pair per stranger dyad and S1 flank relation.

    Feature values are unused. A draw that duplicates a main image pair is
    discarded without replacement by another draw.
    """
    ids = sorted(set(evaluation_ids))
    images = {identity: [] for identity in ids}
    for image, entry in sorted(plan["images"].items()):
        identity = entry["identity"]
        if identity in images and image in features:
            images[identity].append(image)

    sides, flanks = {}, {}
    for identity, names in images.items():
        if names:
            side, flank = zip(*(q4._prediction(records[image], image) for image in names))
            sides[identity], flanks[identity] = np.stack(side), np.array(flank)

    main = {frozenset((pair["image_a"], pair["image_b"])) for pair in main_pairs}
    result = []
    for a, b in combinations(sides, 2):
        category = side_estimator.pair_probabilities(
            sides[a][:, None], flanks[a][:, None], sides[b][None, :], flanks[b][None, :]
        ).argmax(axis=-1)
        for index, relation in enumerate((SAME_FLANK, OPPOSITE_FLANK)):
            candidates = np.flatnonzero(category == index)
            if not candidates.size:
                continue
            i, j = divmod(int(rng.choice(candidates)), len(images[b]))
            image_a, image_b = images[a][i], images[b][j]
            if frozenset((image_a, image_b)) in main:
                continue
            result.append({"image_a": image_a, "image_b": image_b, "identity_a": a, "identity_b": b,
                           "pair_class": q2_gate.DIFFERENT_IDENTITY, "pair_id": f"q8:{image_a}:{image_b}",
                           "category": relation})
    return result


def category_offsets(table: q2_gate.PairTable, fit_mask: np.ndarray) -> dict[str, float]:
    """Fit C1 offsets on the fitting folds' different-identity main pairs."""
    strangers = fit_mask & ~table.same
    means = {}
    for index, category in enumerate(CATEGORIES):
        selected = strangers & (table.category == index)
        if selected.any():
            means[category] = float(table.score[selected].mean())
    if OPPOSITE_FLANK not in means:
        raise ValueError("Q8 C1 fitting pairs have no opposite-flank strangers")
    return {category: mean - means[OPPOSITE_FLANK] for category, mean in means.items()}


def apply_offsets(scores, categories, offsets) -> np.ndarray:
    """Subtract fitted C1 offsets using S1 category names or PairTable indices."""
    categories = np.asarray(categories)
    if np.issubdtype(categories.dtype, np.integer):
        categories = np.asarray(CATEGORIES)[categories]
    return np.asarray(scores, dtype=float) - np.array([offsets[category] for category in categories])


def parity_term(embedded, identities, sides, tau):
    """Return the absolute soft rank gap from parity, or None without both cells."""
    torch = q4._torch()
    identity, side = np.asarray(identities), np.asarray(sides)
    a, b = np.triu_indices(len(identity), k=1)
    different = identity[a] != identity[b]
    same_side = side[a] == side[b]
    ds, do = different & same_side, different & ~same_side
    if not (ds.any() and do.any()):
        return None
    vectors = torch.nn.functional.normalize(embedded, dim=1)
    cosine = (vectors @ vectors.T)[a, b]
    difference = cosine[ds][:, None] - cosine[do][None, :]
    return (torch.sigmoid(difference / tau).mean() - 0.5).abs()


def fit_parity_adapter(raw_fit, identities, sides, *, seed, lam=LAM, tau=TAU):
    """Fit Q6's residual branch with C2's added rank-parity term.

    Return the residual matrices A, B and diagnostics over optimizer updates.
    """
    torch = q4._torch()
    torch.manual_seed(seed)
    raw_fit = torch.as_tensor(raw_fit, dtype=torch.float32, device="cpu")
    dimension = raw_fit.shape[1]
    identities, sides = np.asarray(identities), np.asarray(sides)
    a_init = q6._orthonormal_rows(dimension, q6.RANK, seed)
    a = torch.nn.Parameter(torch.as_tensor(a_init.copy(), dtype=torch.float32))
    b = torch.nn.Parameter(torch.zeros((dimension, q6.RANK), dtype=torch.float32))
    parameters = (a, b)
    optimizer = torch.optim.Adam(parameters, lr=q4.LEARNING_RATE, weight_decay=q4.WEIGHT_DECAY)
    updates = parity_updates = 0
    ratios = []
    for epoch in range(1, q5.EPOCHS + 1):
        epoch_updates = 0
        for indexes in q4.sample_identity_side_batches(identities, sides, seed=seed + epoch):
            ids, flank = identities[indexes], sides[indexes]
            raw = raw_fit[indexes]
            optimizer.zero_grad(set_to_none=True)
            embedded = raw + (raw @ a.T) @ b.T
            loss = q4.batch_hard_triplet_loss(embedded, ids, flank, flank_aware=True)
            if loss is None:
                continue
            parity = parity_term(embedded, ids, flank, tau) if lam else None
            if parity is not None:
                penalty = lam * parity
                parity_updates += 1
                norms = []
                for term in (penalty, loss):
                    gradients = torch.autograd.grad(term, parameters, retain_graph=True)
                    norms.append(torch.linalg.vector_norm(torch.cat([g.flatten() for g in gradients])).item())
                parity_norm, triplet_norm = norms
                if triplet_norm:
                    ratios.append(parity_norm / triplet_norm)
                elif parity_norm:
                    ratios.append(float("inf"))
                loss = loss + penalty
            loss.backward()
            optimizer.step()
            epoch_updates += 1
        if not epoch_updates:
            raise ValueError(f"no valid Q8 C2 training updates in epoch {epoch}")
        updates += epoch_updates
    diagnostics = {"updates": updates, "parity_update_share": parity_updates / updates,
                   "mean_gradient_norm_ratio": float(np.mean(ratios)) if ratios else None,
                   "undefined_gradient_norm_ratios": parity_updates - len(ratios)}
    return a.detach().numpy(), b.detach().numpy(), diagnostics


def matched_threshold(scores, same, target_recall) -> float:
    """Return the highest threshold attaining at least the target recall.

    A tie at the threshold is accepted in full. A zero target uses +infinity.
    """
    positive = np.asarray(scores)[np.asarray(same, dtype=bool)]
    if not 0 <= target_recall <= 1 or not positive.size:
        raise ValueError("Q8 matching requires a target in [0, 1] and calibration positives")
    if target_recall == 0:
        return float("inf")
    n = positive.size
    k = ceil(target_recall * n)
    # Check the achieved recall at the boundary because multiplication can round.
    if k > 1 and (k - 1) / n >= target_recall:
        k -= 1
    elif k / n < target_recall:
        k += 1
    return float(np.partition(positive, n - k)[n - k])


def decision_endpoint(rotations, *, seed=p1_check.DEFAULT_SEED, replicates=p1_check.DEFAULT_REPLICATES,
                      fixed_thresholds=None):
    """Pool fixed evaluation decisions and bootstrap paired identity differences.

    Each rotation supplies calibration labels and scores, then evaluation pairs,
    categories and scores. Score mappings have one aligned array per method.
    """
    methods = tuple(rotations[0][1])
    raw = methods.index("raw")
    pairs, categories, proposals, operating_points = [], [], [], []
    for same, calibration, evaluation, relation, scores in rotations:
        same = np.asarray(same, dtype=bool)
        if not same.any():
            raise ValueError("Q8 calibration fold has no same-identity main pairs")
        target = float((np.asarray(calibration["raw"])[same] >= q2_gate.THRESHOLD).mean())
        thresholds = {method: matched_threshold(calibration[method], same, target) for method in methods}
        thresholds.update(fixed_thresholds or {})  # e.g. the frozen raw threshold, not re-matched
        pairs.extend(evaluation)
        categories.extend(relation)
        proposals.append(np.stack([np.asarray(scores[m]) >= thresholds[m] for m in methods]))
        operating_points.append({
            "target_recall": target, "thresholds": thresholds,
            "calibration_recall": {m: float((np.asarray(calibration[m])[same] >= thresholds[m]).mean())
                                   for m in methods},
        })
    proposed = np.concatenate(proposals, axis=1)
    same = np.array([pair["pair_class"] == q2_gate.SAME_IDENTITY for pair in pairs], dtype=bool)
    cells = 2 * np.array([CATEGORIES.index(category) for category in categories], dtype=int) + same
    cell_count = 2 * len(CATEGORIES)
    identities = sorted({pair[key] for pair in pairs for key in ("identity_a", "identity_b")})
    index = {identity: i for i, identity in enumerate(identities)}
    a, b = (np.array([index[pair[key]] for pair in pairs]) for key in ("identity_a", "identity_b"))

    def rates(weights):
        totals = np.bincount(cells, weights=weights, minlength=cell_count).reshape(-1, 2)
        accepted = np.stack([np.bincount(cells, weights=weights * column, minlength=cell_count)
                             for column in proposed]).reshape(len(methods), -1, 2)
        totals = np.concatenate((totals.sum(axis=0, keepdims=True), totals))
        accepted = np.concatenate((accepted.sum(axis=1, keepdims=True), accepted), axis=1)
        return np.divide(accepted, totals, out=np.full(accepted.shape, np.nan), where=totals > 0)

    point = rates(np.ones(len(pairs)))
    rng = np.random.default_rng(seed)
    n = len(identities)
    draws = np.empty((replicates, *point.shape))
    for j in range(replicates):
        multiplicity = np.bincount(rng.integers(0, n, size=n), minlength=n)
        draws[j] = rates(p1_check.pigeonhole_weights(multiplicity, a, b))

    def summary(value, samples):
        defined = samples[np.isfinite(samples)]
        return {"point": float(value) if np.isfinite(value) else None,
                "interval_95": np.percentile(defined, p1_check.INTERVAL_PERCENTILES).tolist() if defined.size else None,
                "defined_replicates": int(defined.size)}

    def report(value, samples):
        return {group: {metric: summary(value[i, j], samples[:, i, j])
                        for j, metric in enumerate(("fmr", "recall"))}
                for i, group in enumerate(("overall", *CATEGORIES))}

    result = {
        "rotations": operating_points, "pairs": len(pairs), "identities": n, "seed": seed, "replicates": replicates,
        "methods": {method: report(point[i], draws[:, i]) for i, method in enumerate(methods)},
        "difference_from_raw": {method: report(point[i] - point[raw], draws[:, i] - draws[:, raw])
                                for i, method in enumerate(methods)},
    }
    if "c1" in methods and "c2" in methods:
        c1, c2 = methods.index("c1"), methods.index("c2")
        result["c2_minus_c1_overall_fmr"] = summary(point[c2, 0, 0] - point[c1, 0, 0],
                                                   draws[:, c2, 0, 0] - draws[:, c1, 0, 0])
    return result


def outcome(bonus_interval, bonus_difference, recognition_difference, cross_flank_difference,
            fmr_difference, recall_difference) -> str:
    """Apply the frozen Q8 equivalence, reduction and decision-gain rules."""
    guards = all(interval is not None and interval[0] >= -MARGIN
                 for interval in (recognition_difference, cross_flank_difference))
    equivalent = bonus_interval is not None and BAND[0] <= bonus_interval[0] <= bonus_interval[1] <= BAND[1]
    reduced = bonus_difference is not None and bonus_difference[1] < 0
    if not guards or not (equivalent or reduced):
        return "NOT_REMOVED"
    if (fmr_difference is not None and fmr_difference[1] < 0
            and recall_difference is not None and recall_difference[0] >= -MARGIN):
        return "DECISION_GAIN"
    return "BONUS_REMOVED" if equivalent else "REDUCED_NOT_EQUIVALENT"


def _outcomes(bonus, decision):
    result = {}
    for method in ("c1", "c2"):
        rank = bonus["methods"][method][BONUS]["interval_95"]
        changes = bonus["difference_from_reference"][method]
        primary, recognition, cross_flank = (changes[key]["interval_95"] for key in (BONUS, RECOGNITION, CROSS_FLANK))
        overall = decision["difference_from_raw"][method]["overall"]
        fmr, recall = (overall[name]["interval_95"] for name in ("fmr", "recall"))
        disposition = outcome(rank, primary, recognition, cross_flank, fmr, recall)
        result[method] = {
            "disposition": disposition,
            "bonus_disposition": outcome(rank, primary, recognition, cross_flank, None, None),
            "adverse_results": [
                label for label, interval, sign, limit in (
                    ("flank_bonus_increased", primary, 1, 0),
                    ("flank_bonus_reversed_beyond_band", rank, -1, BAND[0]),
                    ("recognition_control_loss", recognition, -1, -MARGIN),
                    ("cross_flank_identity_loss", cross_flank, -1, -MARGIN),
                    ("overall_false_merges_increased", fmr, 1, 0),
                    ("overall_recall_loss", recall, -1, -MARGIN),
                ) if interval is not None and (interval[0] > limit if sign > 0 else interval[1] < limit)
            ],
        }

    c1_gain = result["c1"]["disposition"] == "DECISION_GAIN"
    c2_gain = result["c2"]["disposition"] == "DECISION_GAIN"
    comparison = decision["c2_minus_c1_overall_fmr"]["point"]
    result["c2_method_contribution"] = c2_gain and comparison is not None and comparison < 0
    result["c2_negative_result"] = c1_gain and not c2_gain
    result["recommended_correction"] = "c1" if c1_gain and not c2_gain else None
    return result


def run(data, groups):
    """Run all five frozen development rotations and assemble the Q8 report."""
    plan, features, records, pairs, table = data
    q6._require_development(plan["images"], pairs)
    if not np.array_equal(table.pair_id, [pair["pair_id"] for pair in pairs]):
        raise ValueError("Q8 pair IDs differ from table order")
    folds = q6.make_folds(groups)
    rng = np.random.default_rng(EXPANSION_SEED)
    main_categories = np.asarray(flank_shortcut.most_probable_categories(pairs, records))
    if not np.array_equal(main_categories, np.asarray(CATEGORIES)[table.category]):
        raise ValueError("Q8 main pair categories disagree with S1 predictions")
    populations = []
    for evaluation in folds:
        indexes = np.flatnonzero(q6._within(table, evaluation))
        main = [pairs[i] for i in indexes]
        populations.append((indexes, main, expand_population(plan, features, records, evaluation, main, rng)))

    population, categories, main_flags, rotations, diagnostics = [], [], [], [], []
    pooled_scores = {m: [] for m in METHODS}
    for j, (ev, main, expansion) in enumerate(populations):
        calibration = (j + 1) % 5
        train = sorted(identity for k, fold in enumerate(folds) if k not in (j, calibration) for identity in fold)
        seed = q6.SEED + 4 * j + 3
        cal = np.flatnonzero(q6._within(table, folds[calibration]))
        evaluated = main + expansion
        evaluated_categories = [*main_categories[ev], *(pair["category"] for pair in expansion)]
        scored = evaluated + [pairs[i] for i in cal]
        _, vectors, a, b = q4._pair_feature_matrix(features, scored)
        extra = slice(len(main), len(evaluated))
        expansion_scores = q3_gate._cosines(vectors, a[extra], b[extra])
        raw = np.concatenate((table.score[ev], expansion_scores, table.score[cal]))

        residual, _ = q7_local._baselines(data, train, scored, raw, seed)
        offsets = category_offsets(table, q6._within(table, train))
        c1 = apply_offsets(raw, [*evaluated_categories, *main_categories[cal]], offsets)
        raw_fit, identity, side = q6._fit_rows(plan, features, records, train)
        adapter_a, adapter_b, training = fit_parity_adapter(raw_fit, identity, side, seed=seed)
        c2 = q6._pair_residual_scores(vectors, a, b, adapter_a, adapter_b)
        scores = dict(zip(METHODS, (raw, residual, c1, c2)))
        split = len(evaluated)
        evaluation_scores = {m: s[:split] for m, s in scores.items()}
        calibration_scores = {m: s[split:] for m, s in scores.items()}
        rotations.append((table.same[cal], calibration_scores, main, main_categories[ev],
                          {m: s[:len(main)] for m, s in evaluation_scores.items()}))
        population.extend(evaluated)
        categories.extend(evaluated_categories)
        main_flags.extend([True] * len(main) + [False] * len(expansion))
        for method, values in evaluation_scores.items():
            pooled_scores[method].append(values)
        extra_counts = Counter(pair["category"] for pair in expansion)
        diagnostics.append({
            "rotation": j, "training_seed": seed, "evaluation_identities": len(folds[j]),
            "main_pairs": len(main), "calibration_main_pairs": len(cal),
            "expansion_pairs": {"DS": extra_counts[SAME_FLANK], "DO": extra_counts[OPPOSITE_FLANK]},
            "c1_offsets": offsets, "c2_training": training,
            "evaluation_score_std": {m: float(s.std()) for m, s in evaluation_scores.items()},
        })

    scores = {method: np.concatenate(columns) for method, columns in pooled_scores.items()}
    main_mask = np.array(main_flags)
    # C1 preserves rankings within a rotation and category; offsets can change ranks across rotations.
    bonus = flank_shortcut.paired_rank_contrasts(population, categories, scores, "raw")
    sensitivity = flank_shortcut.paired_rank_contrasts(
        [pair for pair, is_main in zip(population, main_flags) if is_main],
        np.asarray(categories)[main_mask], {m: s[main_mask] for m, s in scores.items()}, "raw",
    )
    decision = decision_endpoint(rotations)
    return {"bonus_endpoint": bonus, "main_pair_sensitivity": sensitivity, "decision_endpoint": decision,
            "rotations": diagnostics, "evaluation_score_std": {m: float(s.std()) for m, s in scores.items()},
            "outcomes": _outcomes(bonus, decision)}


ERASURE_METHODS = ("raw", "c1", "erasure")


def erasure_outcome(decision) -> str:
    """The frozen rule of the decision-level erasure (PRD): Q8's decision-gain test for erasure."""
    overall = decision["difference_from_raw"]["erasure"]["overall"]
    fmr, recall = overall["fmr"]["interval_95"], overall["recall"]["interval_95"]
    if fmr is not None and fmr[1] < 0 and recall is not None and recall[0] >= -MARGIN:
        return "ERASURE_DECISION_GAIN"
    return "NO_DECISION_GAIN"


def run_erasure(data, groups, sides, *, choose=None, replicates=p1_check.DEFAULT_REPLICATES):
    """Q8's rotations, population and decision endpoint for raw, C1 and side-direction erasure (no training).

    sides maps labelled images to LEFT or RIGHT; each rotation's direction uses fitting-fold identities only.
    choose(j, candidates) may return the subset of candidate fitting identities whose labels are used (label budget).
    """
    plan, features, records, pairs, table = data
    q6._require_development(plan["images"], pairs)
    if not np.array_equal(table.pair_id, [pair["pair_id"] for pair in pairs]):
        raise ValueError("Q8 pair IDs differ from table order")
    folds = q6.make_folds(groups)
    rng = np.random.default_rng(EXPANSION_SEED)
    main_categories = np.asarray(flank_shortcut.most_probable_categories(pairs, records))
    populations = []
    for evaluation in folds:
        indexes = np.flatnonzero(q6._within(table, evaluation))
        main = [pairs[i] for i in indexes]
        populations.append((indexes, main, expand_population(plan, features, records, evaluation, main, rng)))

    population, categories, rotations, diagnostics = [], [], [], []
    pooled = {m: [] for m in ERASURE_METHODS}
    for j, (ev, main, expansion) in enumerate(populations):
        calibration = (j + 1) % 5
        train = {identity for k, fold in enumerate(folds) if k not in (j, calibration) for identity in fold}
        cal = np.flatnonzero(q6._within(table, folds[calibration]))
        evaluated = main + expansion
        evaluated_categories = [*main_categories[ev], *(pair["category"] for pair in expansion)]
        scored = evaluated + [pairs[i] for i in cal]
        _, vectors, a, b = q4._pair_feature_matrix(features, scored)
        extra = slice(len(main), len(evaluated))
        # Main and calibration pairs keep their frozen scores, as in Q8; expansion pairs are scored from features.
        raw = np.concatenate((table.score[ev], q3_gate._cosines(vectors, a[extra], b[extra]), table.score[cal]))
        offsets = category_offsets(table, q6._within(table, sorted(train)))
        c1 = apply_offsets(raw, [*evaluated_categories, *main_categories[cal]], offsets)

        labelled = sorted(image for image in sides if image in features
                          and plan["images"][image]["identity"] in train)
        if choose is not None:
            chosen = set(choose(j, sorted({plan["images"][i]["identity"] for i in labelled})))
            labelled = [image for image in labelled if plan["images"][image]["identity"] in chosen]
        matrix = np.stack([q4._unit(features[image], image=image) for image in labelled])
        means = flank_shortcut.side_means(matrix, [sides[i] for i in labelled],
                                          [plan["images"][i]["identity"] for i in labelled])
        u = flank_shortcut.side_direction(means)
        erasure = q3_gate._cosines(flank_shortcut.project(vectors, u), a, b)

        scores = dict(zip(ERASURE_METHODS, (raw, c1, erasure)))
        split = len(evaluated)
        evaluation_scores = {m: s[:split] for m, s in scores.items()}
        rotations.append((table.same[cal], {m: s[split:] for m, s in scores.items()}, main, main_categories[ev],
                          {m: s[:len(main)] for m, s in evaluation_scores.items()}))
        population.extend(evaluated)
        categories.extend(evaluated_categories)
        for method, values in evaluation_scores.items():
            pooled[method].append(values)
        diagnostics.append({"rotation": j, "direction_images": len(labelled),
                            "direction_identities": len({plan["images"][i]["identity"] for i in labelled}),
                            "evaluation_identities": len(folds[j]), "main_pairs": len(main),
                            "expansion_pairs": len(expansion), "c1_offsets": offsets})

    scores = {method: np.concatenate(columns) for method, columns in pooled.items()}
    bonus = flank_shortcut.paired_rank_contrasts(population, categories, scores, "raw", replicates=replicates)
    decision = decision_endpoint(rotations, replicates=replicates)
    return {"bonus_endpoint": bonus, "decision_endpoint": decision, "rotations": diagnostics,
            "outcome": erasure_outcome(decision)}


BUDGETS = (5, 10, 25, 50)
BUDGET_DRAWS = 20
BUDGET_SEED = 20261132


def erasure_budget(data, groups, sides, skeleton_sides):
    """Label budget (descriptive point estimates over seeded draws) and the label-free direction (PRD, B and L)."""
    budget = {}
    for k in BUDGETS:
        draws = []
        for r in range(BUDGET_DRAWS):
            def choose(j, candidates, r=r, k=k):
                if len(candidates) < k:
                    raise ValueError(f"rotation {j} has {len(candidates)} labelled fitting identities, fewer than {k}")
                rng = np.random.default_rng(BUDGET_SEED + 100 * r + j)
                return rng.choice(candidates, size=k, replace=False).tolist()

            result = run_erasure(data, groups, sides, choose=choose, replicates=1)
            change = result["decision_endpoint"]["difference_from_raw"]["erasure"]["overall"]
            draws.append({"flank": result["bonus_endpoint"]["methods"]["erasure"][BONUS]["point"],
                          "fmr_change": change["fmr"]["point"], "recall_change": change["recall"]["point"],
                          "direction_identities": [d["direction_identities"] for d in result["rotations"]]})
        summary = {}
        for key in ("flank", "fmr_change", "recall_change"):
            values = np.array([d[key] for d in draws])
            summary[key] = {"median": float(np.median(values)),
                            "p10_p90": [float(v) for v in np.percentile(values, [10, 90])]}
        summary["draws_in_gain_direction"] = int(sum(d["fmr_change"] < 0 and d["recall_change"] >= -MARGIN
                                                     for d in draws))
        budget[k] = {"draws": draws, "summary": summary}
    label_free = run_erasure(data, groups, skeleton_sides)
    label_free["outcome"] = ("LABEL_FREE_GAIN" if label_free["outcome"] == "ERASURE_DECISION_GAIN"
                             else "NO_LABEL_FREE_GAIN")
    return {"budget": budget, "label_free": label_free}
