"""Q3 flank-adjusted gate and identity-disjoint evaluation (docs/prd.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pferi import q2_gate as q2
from pferi.p1_check import pigeonhole_weights


METHOD_VERSION = "pferi.q3_gate_method.1"
REPORT_SCHEMA = "pferi.q3_gate_report.1"


FRACTIONS = (0.30, 0.40, 0.30)  # Q3b: calibration, selection, evaluation


def partition_groups(groups, rng, fractions=FRACTIONS):
    """Shuffle intact groups and cut nearest to the target cumulative identity counts."""
    ordered = sorted(tuple(sorted(group)) for group in groups)
    sizes = [len(group) for group in ordered]
    identities = {identity for group in ordered for identity in group}
    if not all(sizes) or len(identities) != sum(sizes):
        raise ValueError("expected nonempty disjoint identity groups")
    if len(groups) < len(fractions) or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
        raise ValueError("need positive fractions summing to one and a group per set")
    order = rng.permutation(len(ordered))
    ends = np.cumsum(np.array(sizes)[order])
    cuts = [0]
    for index, target in enumerate(np.cumsum(fractions)[:-1], 1):
        candidates = np.arange(cuts[-1] + 1, len(order) - len(fractions) + index + 1)
        cuts.append(int(candidates[np.argmin(abs(ends[candidates - 1] - target * ends[-1]))]))
    cuts.append(len(order))
    return [sorted(identity for i in order[start:end] for identity in ordered[i])
            for start, end in zip(cuts, cuts[1:])]


def _normalize(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("cosine requires finite, nonzero features")
    return rows / norms


def fit_direction(centred, sides):
    """Pooled within-side sample covariance, solved in the smaller labelled-image space."""
    sides = np.asarray(sides)
    left, right = (np.asarray(centred[sides == side], dtype=float) for side in ("LEFT", "RIGHT"))
    if not len(left) or not len(right) or len(left) + len(right) <= 2:
        raise ValueError("ridge-LDA needs both lateral sides and within-class degrees of freedom")
    delta = left.mean(axis=0) - right.mean(axis=0)
    residuals = np.concatenate((left - left.mean(axis=0), right - right.mean(axis=0)))
    # Woodbury gives the ridge inverse times delta up to scale, which drops out on normalization.
    gram = residuals @ residuals.T
    gram.flat[::len(gram) + 1] += 0.01 * (len(gram) - 2)
    direction = delta - residuals.T @ np.linalg.solve(gram, residuals @ delta)
    return _normalize(direction[None])[0]


def project(centred, direction):
    return centred - np.outer(centred @ direction, direction)


@dataclass
class GateData:
    table: q2.PairTable
    features: np.ndarray
    image_identity: np.ndarray
    side: np.ndarray
    image_a: np.ndarray
    image_b: np.ndarray


def prepare_data(pairs, features, labels, predictions, *, image_identities=None):
    """Index unique pair images once. Only readable human lateral labels can enter LDA."""
    image_identity = dict(image_identities or {})
    for pair in pairs:
        for end in ("a", "b"):
            image, identity = pair["image_" + end], pair["identity_" + end]
            if image_identity.setdefault(image, identity) != identity:
                raise ValueError(f"inconsistent identity for {image}")
    images = sorted(image_identity)
    index = {image: i for i, image in enumerate(images)}
    table = q2.pair_table(pairs, predictions, dict.fromkeys(images), source="Q3 S1")
    if not np.isfinite(table.score).all():
        raise ValueError("nonfinite raw matcher score")
    sides = [labels[i]["side"] if i in labels and labels[i]["flank"] == "YES" else "" for i in images]
    return GateData(table, _normalize(np.array([features[i] for i in images], dtype=float)),
                    np.array([image_identity[i] for i in images]), np.array(sides),
                    np.array([index[p["image_a"]] for p in pairs]), np.array([index[p["image_b"]] for p in pairs]))


def metrics(same, proposal_same, accept):
    same, proposal_same, accept = (np.asarray(a, dtype=bool) for a in (same, proposal_same, accept))
    different_kept, same_kept = ~same & accept, same & accept

    def rate(mask, denominator):
        return float(mask[denominator].mean()) if denominator.any() else None

    return {"false_merge_rate": rate(proposal_same, different_kept),
            "false_split_rate": rate(~proposal_same, same_kept),
            "coverage": float(accept.mean()) if accept.size else None,
            "same_coverage": rate(accept, same), "different_coverage": rate(accept, ~same),
            "pairs": len(same), "accepted": int(accept.sum()),
            "accepted_same": int(same_kept.sum()), "accepted_different": int(different_kept.sum())}


def _cosines(rows, a, b):
    rows = _normalize(rows)
    # Limit temporary feature copies when the exposed evaluation contains many pairs.
    scores = np.empty(len(a))
    for start in range(0, len(a), 512):
        s = slice(start, start + 512)
        scores[s] = np.einsum("ij,ij->i", rows[a[s]], rows[b[s]])
    return scores


PRIMARY = "a_adjusted_pi1"
RAW = "a_raw_pi1"
POINT = "a_adjusted_pi0"
Q2_ARCHITECTURE = "d_raw_pi0_two_threshold"


def _posteriors(data, calibration, masks):
    table = data.table
    cal, sel, eva = masks
    rows = np.concatenate([np.flatnonzero(mask) for mask in masks])
    a, b = data.image_a[rows], data.image_b[rows]
    # The mean is an image statistic: include each calibration identity's pair images once.
    calibration_images = np.isin(data.image_identity, calibration)
    pair_images = np.union1d(data.image_a, data.image_b)
    mean = data.features[pair_images[calibration_images[pair_images]]].mean(axis=0)
    lateral = calibration_images & np.isin(data.side, ["LEFT", "RIGHT"])
    direction = fit_direction(data.features[lateral] - mean, data.side[lateral])
    used, inverse = np.unique(np.concatenate([a, b]), return_inverse=True)
    a, b = np.split(inverse, 2)
    centred = data.features[used] - mean
    transformed = {"raw": table.score[rows], "centred": _cosines(centred, a, b),
                   "adjusted": _cosines(project(centred, direction), a, b)}
    n_cal, n_sel = int(cal.sum()), int(sel.sum())
    proposal = table.proposal_same[rows[n_cal:]]
    posterior = {}
    for name, scores in transformed.items():
        fit = q2.isotonic_fit(scores[:n_cal], table.same[cal])
        prob = q2.isotonic_predict(fit, scores[n_cal:])
        posterior[name] = np.split(np.where(proposal, prob, 1 - prob), [n_sel])

    fit, selection, evaluation = (q2._subset(table, m) for m in (cal, sel, eva))
    comparator = q2._calibrated(label=q2.METHOD_LABELS["d"], status=q2.REPORTED_ONLY,
                                fit=fit, tune=selection, evaluated=evaluation,
                                group_of=lambda t: t.category, n_groups=len(q2.CATEGORIES))
    posterior["d_raw"] = (comparator.tune, comparator.evaluated)
    ranked = {name + "_rank": branch_ranks(values[0], values[1], selection.proposal_same, evaluation.proposal_same)
              for name, values in posterior.items()}
    return selection, evaluation, {**posterior, **ranked}


def branch_ranks(selection_posterior, evaluation_posterior, selection_proposal, evaluation_proposal):
    """Q3b rule value: the within-branch selection ECDF of the posterior of the proposal.

    SAME and DIFFERENT proposals are ranked separately, so a threshold on the rank opens both branches together and
    the strictest rules already accept a confident pair of each kind.
    """
    ranks = []
    for posterior, proposal in ((selection_posterior, selection_proposal), (evaluation_posterior, evaluation_proposal)):
        values = np.zeros(len(posterior))
        for branch in (True, False):
            reference = np.sort(selection_posterior[selection_proposal == branch])
            mask = proposal == branch
            if reference.size:
                values[mask] = np.searchsorted(reference, posterior[mask], side="right") / reference.size
        ranks.append(values)
    return ranks[0], ranks[1]


def summarize(partitions):
    """Count observed exceedances over all partitions and also expose the defined-rate denominators."""
    methods = {}
    for name in partitions[0]:
        rows = [p[name] for p in partitions]
        coverage = [r["coverage"] for r in rows]
        q1, median, q3 = np.percentile(coverage, [25, 50, 75]).tolist()
        block = {"coverage": {"q1": q1, "median": median, "q3": q3},
                 "no_passing_rule": sum(r["rule"]["status"] == q2.INFEASIBLE for r in rows)}
        for key, limit in (("false_merge_rate", q2.FMR_LIMIT), ("false_split_rate", q2.FSR_LIMIT)):
            defined = [r[key] for r in rows if r[key] is not None]
            count = sum(rate > limit for rate in defined)
            block[key] = {"exceeded": count, "defined": len(defined), "undefined": len(rows) - len(defined),
                          "fraction_of_partitions_above": count / len(rows),
                          "fraction_of_defined_above": count / len(defined) if defined else None}
        methods[name] = block
    paired = {}
    for comparator in (RAW, POINT):
        diff = np.array([p[PRIMARY]["coverage"] - p[comparator]["coverage"] for p in partitions])
        paired[comparator] = {"median": float(np.median(diff)), "fraction_positive": float(np.mean(diff > 0))}
    controlled = all(methods[PRIMARY][key]["fraction_of_partitions_above"] <= 0.10
                     for key in ("false_merge_rate", "false_split_rate"))
    gained = paired[RAW]["median"] >= .02 and paired[RAW]["fraction_positive"] >= .75
    outcome = ("SUCCESS" if gained else "CONTROLLED_NO_GAIN") if controlled else "NOT_CONTROLLED"
    return {"partitions": len(partitions), "methods": methods, "paired_coverage_primary_minus": paired,
            "outcome": outcome}


THRESHOLDS = np.round(np.arange(0.00, 1.001, 0.01), 2)  # Q3b: thresholds on the within-branch rank
BOOTSTRAP_LEVEL = 0.90
SIMULATION_DATASETS = 300
SIMULATION_IDENTITIES = 44
SIMULATION_REPLICATES = 1000
SIMULATION_OVERRUN_LIMIT = 0.15
SIMULATION_SCHEMA = "pferi.q3_selection_simulation.1"


def _selection_counts(posterior, table, pair_dyad, dyad_count):
    posterior = np.asarray(posterior, dtype=float)
    if posterior.shape != table.same.shape or not np.isfinite(posterior).all() \
            or np.any((posterior < 0) | (posterior > 1)):
        raise ValueError("posterior values must be finite probabilities aligned to the selection pairs")
    score_bin = np.searchsorted(THRESHOLDS, posterior, side="right") - 1
    valid = score_bin >= 0
    same, proposal_same = table.same, table.proposal_same
    masks = (~same & proposal_same, ~same, same & ~proposal_same, same)
    counts = np.zeros((dyad_count, 4, len(THRESHOLDS)), dtype=float)
    for metric, mask in enumerate(masks):
        selected = valid & mask
        histogram = np.bincount(pair_dyad[selected] * len(THRESHOLDS) + score_bin[selected],
                                minlength=dyad_count * len(THRESHOLDS))
        histogram = histogram.reshape(dyad_count, len(THRESHOLDS))
        counts[:, metric] = np.cumsum(histogram[:, ::-1], axis=1)[:, ::-1]
    return counts


def _upper_rate(numerator, denominator):
    """Percentile upper bound; a replicate with no accepted pair of the class cannot certify and counts as rate 1."""
    defined = denominator > 0
    values = np.ones(denominator.shape)
    values[defined] = numerator[defined] / denominator[defined]
    return float(np.percentile(values, 100 * BOOTSTRAP_LEVEL)), int((~defined).sum())


def select_rules(posteriors, table, *, procedures, identities=None, replicates=SIMULATION_REPLICATES,
                 seed=20261124, bootstrap_multiplicity=None):
    """Select fixed-grid posterior thresholds, sharing dyadic bootstrap draws across Pi1 methods."""
    if not posteriors or set(posteriors) != set(procedures):
        raise ValueError("posteriors and procedures must contain the same nonempty method names")
    if any(procedure not in ("Pi0", "Pi1") for procedure in procedures.values()):
        raise ValueError("procedure must be Pi0 or Pi1")
    n_pairs = len(table)
    pair_identities = np.concatenate((table.identity_a, table.identity_b))
    if identities is None:
        identity_values = sorted(set(pair_identities.tolist()), key=str)
    else:
        identity_values = list(identities)
        if len(set(identity_values)) != len(identity_values):
            raise ValueError("identities must be unique")
    if n_pairs and (not identity_values or not set(pair_identities.tolist()).issubset(identity_values)):
        raise ValueError("every pair identity must be present in identities")
    identity_index = {identity: index for index, identity in enumerate(identity_values)}
    pair_a = np.fromiter((identity_index[identity] for identity in table.identity_a), dtype=int, count=n_pairs)
    pair_b = np.fromiter((identity_index[identity] for identity in table.identity_b), dtype=int, count=n_pairs)
    dyad_key = np.minimum(pair_a, pair_b) * max(len(identity_values), 1) + np.maximum(pair_a, pair_b)
    unique_dyads, pair_dyad = np.unique(dyad_key, return_inverse=True)
    dyad_a = unique_dyads // max(len(identity_values), 1)
    dyad_b = unique_dyads % max(len(identity_values), 1)
    dyad_count = len(unique_dyads)

    needs_bootstrap = any(procedure == "Pi1" for procedure in procedures.values())
    dyad_weights = None
    if needs_bootstrap:
        if replicates < 1 or not identity_values:
            raise ValueError("Pi1 requires identities and at least one bootstrap replicate")
        if bootstrap_multiplicity is None:
            rng = np.random.default_rng(seed)
            multiplicity = rng.multinomial(len(identity_values),
                                           np.full(len(identity_values), 1 / len(identity_values)),
                                           size=replicates)
        else:
            multiplicity = np.asarray(bootstrap_multiplicity, dtype=int)
            if multiplicity.shape != (replicates, len(identity_values)) or np.any(multiplicity < 0) \
                    or not np.all(multiplicity.sum(axis=1) == len(identity_values)):
                raise ValueError("bootstrap multiplicities must be replicate-by-identity draws summing to identity count")
        dyad_weights = np.stack([pigeonhole_weights(draw, dyad_a, dyad_b) for draw in multiplicity])

    results = {}
    count_cache = {}
    for name, posterior in posteriors.items():
        cache_key = id(posterior)
        if cache_key not in count_cache:
            count_cache[cache_key] = _selection_counts(posterior, table, pair_dyad, dyad_count)
        counts = count_cache[cache_key]
        point = counts.sum(axis=0)
        point_fmr = np.divide(point[0], point[1], out=np.full(len(THRESHOLDS), np.nan), where=point[1] > 0)
        point_fsr = np.divide(point[2], point[3], out=np.full(len(THRESHOLDS), np.nan), where=point[3] > 0)
        procedure = procedures[name]
        tested = []
        selected_index = None
        selected_bounds = selected_undefined = None

        if procedure == "Pi0":
            feasible = ((point[1] > 0) & (point[3] > 0)
                        & (point_fmr <= q2.FMR_LIMIT) & (point_fsr <= q2.FSR_LIMIT))
            choices = np.flatnonzero(feasible)
            if choices.size:
                selected_index = int(choices[0])
        else:
            bootstrap = dyad_weights @ counts.reshape(dyad_count, -1)
            bootstrap = bootstrap.reshape(replicates, 4, len(THRESHOLDS))
            # Start at the most conservative rule that accepts a pair of each class (the Q2 eligibility condition);
            # stricter rules accept no pair of some class and cannot be tested.
            testable = np.flatnonzero((point[1] > 0) & (point[3] > 0))
            start = int(testable[-1]) if testable.size else -1
            for index in range(start, -1, -1):
                fmr_upper, fmr_undefined = _upper_rate(bootstrap[:, 0, index], bootstrap[:, 1, index])
                fsr_upper, fsr_undefined = _upper_rate(bootstrap[:, 2, index], bootstrap[:, 3, index])
                bounds = {"false_merge_rate": fmr_upper, "false_split_rate": fsr_upper}
                undefined = {"false_merge_rate": fmr_undefined, "false_split_rate": fsr_undefined}
                passed = (fmr_upper is not None and fsr_upper is not None
                          and fmr_upper <= q2.FMR_LIMIT and fsr_upper <= q2.FSR_LIMIT)
                tested.append({"threshold": float(THRESHOLDS[index]), "upper_bounds": bounds,
                               "undefined_replicates": undefined, "passed": bool(passed)})
                if not passed:
                    break
                selected_index = index
                selected_bounds, selected_undefined = bounds, undefined

        threshold = None if selected_index is None else float(THRESHOLDS[selected_index])
        accepted = np.zeros(n_pairs, dtype=bool) if threshold is None else np.asarray(posterior) >= threshold
        results[name] = {
            "procedure": procedure,
            "status": q2.SELECTED if threshold is not None else q2.INFEASIBLE,
            "threshold": threshold,
            "selection": metrics(table.same, table.proposal_same, accepted),
            "upper_bounds": selected_bounds,
            "undefined_replicates": selected_undefined,
            "tested_thresholds": tested if procedure == "Pi1" else [],
        }
    return results


def _simulation_score_counts(size):
    if size < len(THRESHOLDS) - 1:
        raise ValueError("simulation needs enough pairs to populate every threshold bin")
    counts = np.zeros(len(THRESHOLDS), dtype=int)
    counts[-1] = max(1, round(size * 0.10))
    remaining = size - counts[-1]
    counts[:-1] = remaining // (len(THRESHOLDS) - 1)
    counts[:remaining % (len(THRESHOLDS) - 1)] += 1
    return counts


def _simulation_risk_curve(score_counts, risk, *, decreasing=False):
    if not decreasing:
        return np.full(len(THRESHOLDS), float(risk)), np.full(len(THRESHOLDS), float(risk))
    # Falls from 0.08 at the most permissive grid value to 0.01 at the strictest, crossing 0.05 at the midpoint.
    low, high = float(THRESHOLDS[0]), float(THRESHOLDS[-1])
    middle = (low + high) / 2
    true_risk = np.where(THRESHOLDS <= middle, 0.05 + 0.03 * (middle - THRESHOLDS) / (middle - low),
                         0.05 - 0.04 * (THRESHOLDS - middle) / (high - middle))
    tail_count = np.cumsum(score_counts[::-1])[::-1]
    by_score = np.empty(len(THRESHOLDS), dtype=float)
    by_score[-1] = true_risk[-1]
    for index in range(len(THRESHOLDS) - 2, -1, -1):
        by_score[index] = (true_risk[index] * tail_count[index]
                           - true_risk[index + 1] * tail_count[index + 1]) / score_counts[index]
    if np.any((by_score < 0) | (by_score > 1)):
        raise ValueError("simulation risk curve produces invalid score-specific risks")
    return by_score, true_risk


def _simulation_dataset(rng, identities, risk, *, decreasing):
    identity = np.array([f"identity_{index:02d}" for index in range(identities)])
    dyad_a, dyad_b = np.triu_indices(identities, k=1)
    dyad_count = len(dyad_a)
    selected_dyads = rng.choice(dyad_count, size=min(473, dyad_count), replace=False)
    different_a = np.repeat(dyad_a[selected_dyads], 2)
    different_b = np.repeat(dyad_b[selected_dyads], 2)
    encounters = rng.integers(2, 16, size=identities)
    within_opportunities = encounters * (encounters - 1) / 2
    same_counts = rng.multinomial(3000, within_opportunities / within_opportunities.sum())
    same_a = np.repeat(np.arange(identities), same_counts)
    same_b = same_a.copy()
    different_count, same_count = len(different_a), len(same_a)
    different_score_counts = _simulation_score_counts(different_count)
    same_score_counts = _simulation_score_counts(same_count)
    different_score = np.repeat(THRESHOLDS, different_score_counts)
    same_score = np.repeat(THRESHOLDS, same_score_counts)
    rng.shuffle(different_score)
    rng.shuffle(same_score)
    score_risk, true_curve = _simulation_risk_curve(different_score_counts, risk, decreasing=decreasing)

    identity_multiplier = rng.choice((0.5, 1.5), size=identities)
    dyad_multiplier = rng.choice((0.5, 1.5), size=len(selected_dyads))
    different_dyad = np.repeat(np.arange(len(selected_dyads)), 2)
    score_index = np.searchsorted(THRESHOLDS, different_score)
    different_probability = (score_risk[score_index] * identity_multiplier[different_a]
                             * identity_multiplier[different_b] * dyad_multiplier[different_dyad])
    if np.any(different_probability > 1):
        raise ValueError("simulation score risk and cluster multipliers produce invalid probabilities")
    false_merge = rng.random(different_count) < different_probability

    false_split_probability = 0.03 * identity_multiplier[same_a]
    false_split = rng.random(same_count) < false_split_probability

    table = q2.PairTable(
        pair_id=np.array([f"p{index:05d}" for index in range(different_count + same_count)]),
        same=np.concatenate((np.zeros(different_count, dtype=bool), np.ones(same_count, dtype=bool))),
        score=np.concatenate((
            np.where(false_merge, q2.THRESHOLD + 0.1, q2.THRESHOLD - 0.1),
            np.where(~false_split, q2.THRESHOLD + 0.1, q2.THRESHOLD - 0.1),
        )),
        stratum=np.full(different_count + same_count, "simulation"),
        identity_a=np.concatenate((identity[different_a], identity[same_a])),
        identity_b=np.concatenate((identity[different_b], identity[same_b])),
        category=np.zeros(different_count + same_count, dtype=int),
        weaker_flank=np.ones(different_count + same_count),
        weaker_sharpness=np.ones(different_count + same_count),
    )
    posterior = np.concatenate((different_score, same_score))
    return table, posterior, identity, true_curve


def _threshold_label(threshold):
    return f"{threshold:.2f}"


def simulate(datasets=SIMULATION_DATASETS, identities=SIMULATION_IDENTITIES, replicates=SIMULATION_REPLICATES,
             risks=(0.03, 0.05, 0.08), seed=20261124):
    """Check Pi1's selected true risk under identity and dyad effects without reading project pair data."""
    if datasets < 1 or identities < 8 or replicates < 1 or not risks \
            or any(not 0 < float(risk) < 1 for risk in risks) \
            or len({f"{float(risk):.2f}" for risk in risks}) != len(risks):
        raise ValueError("simulation needs positive counts and risks strictly between zero and one")
    rng = np.random.default_rng(seed)
    cases = [(f"constant_{float(risk):.2f}", float(risk), False) for risk in risks]
    cases.append(("decreasing_crossing", 0.08, True))
    scenarios = {}
    for name, risk, decreasing in cases:
        different_count = 2 * min(473, identities * (identities - 1) // 2)
        counts = _simulation_score_counts(different_count)
        _, true_curve = _simulation_risk_curve(counts, risk, decreasing=decreasing)
        summary = {
            "simulations": int(datasets),
            "true_risk_by_threshold": {
                _threshold_label(threshold): float(value)
                for threshold, value in zip(THRESHOLDS, true_curve)
            },
            "selected_threshold_counts": {_threshold_label(t): 0 for t in THRESHOLDS} | {"NO_RULE": 0},
            "no_rule": 0,
            "over_limit_count": 0,
            "selected_risk_defined": 0,
            "selected_true_risks": [],
        }
        for _ in range(datasets):
            table, posterior, identity_values, _ = _simulation_dataset(
                rng, identities, risk, decreasing=decreasing)
            rules = select_rules(
                {"simulation": posterior}, table, procedures={"simulation": "Pi1"},
                identities=identity_values, replicates=replicates,
                bootstrap_multiplicity=rng.multinomial(identities, np.full(identities, 1 / identities),
                                                       size=replicates),
            )
            rule = rules["simulation"]
            threshold = rule["threshold"]
            if threshold is None:
                summary["no_rule"] += 1
                summary["selected_threshold_counts"]["NO_RULE"] += 1
                continue
            summary["selected_threshold_counts"][_threshold_label(threshold)] += 1
            selected_index = int(np.flatnonzero(THRESHOLDS == threshold)[0])
            selected_risk = float(true_curve[selected_index])
            summary["selected_risk_defined"] += 1
            summary["selected_true_risks"].append(selected_risk)
            summary["over_limit_count"] += int(selected_risk > q2.FMR_LIMIT)
        summary["over_limit_fraction"] = summary["over_limit_count"] / datasets
        summary["median_selected_true_risk"] = (
            float(np.median(summary["selected_true_risks"])) if summary["selected_true_risks"] else None
        )
        del summary["selected_true_risks"]
        scenarios[name] = summary
    worst = max(scenario["over_limit_fraction"] for scenario in scenarios.values())
    return {
        "schema_version": SIMULATION_SCHEMA,
        "seed": int(seed),
        "identities": int(identities),
        "datasets_per_scenario": int(datasets),
        "bootstrap_replicates": int(replicates),
        "procedure": "Pi1",
        "limits": {"false_merge_rate": q2.FMR_LIMIT, "false_split_rate": q2.FSR_LIMIT,
                   "bootstrap_level": BOOTSTRAP_LEVEL, "over_limit_fraction": SIMULATION_OVERRUN_LIMIT},
        "assumptions": (
            f"Each dataset has {identities} identities, 3,000 same-identity pairs allocated by 2 to 15 encounter "
            f"opportunities, and {different_count} different-identity pairs from unique dyads with two rows each. "
            "About 10% of posterior values are exactly 1.00 and the remainder spans 0.50 to 0.99. Independent "
            "mean-one identity and dyad multipliers cluster rare errors; declared score-bin risks define the exact "
            "population risk curve, while finite-sample risk varies across identity draws."
        ),
        "scenarios": scenarios,
        "decision": {
            "criterion": "Pi1 controls selection risk when no more than 15% of datasets select a rule with true false-merge risk above 0.05; no-rule datasets accept nothing.",
            "worst_scenario_over_limit_fraction": float(worst),
            "limit": SIMULATION_OVERRUN_LIMIT,
            "passes": bool(worst <= SIMULATION_OVERRUN_LIMIT),
            "status": "PASS" if worst <= SIMULATION_OVERRUN_LIMIT else "SELECTION_NOT_VALID",
        },
        "status": "PASS" if worst <= SIMULATION_OVERRUN_LIMIT else "SELECTION_NOT_VALID",
    }


def evaluate_partition(data, calibration, selection, evaluation, *, seed):
    roles = [sorted(ids) for ids in (calibration, selection, evaluation)]
    if len(set().union(*roles)) != sum(map(len, roles)):
        raise ValueError("identities must be disjoint within a partition")
    masks = [np.isin(data.table.identity_a, ids) & np.isin(data.table.identity_b, ids) for ids in roles]
    if not all(m.any() for m in masks):
        raise ValueError("a partition role contains no pairs")
    sel, eva, post = _posteriors(data, roles[0], masks)
    methods = {PRIMARY: "adjusted_rank", RAW: "raw_rank", "a_centred_pi1": "centred_rank", POINT: "adjusted_rank",
               "d_raw_pi1": "d_raw_rank"}
    rules = select_rules({name: post[score][0] for name, score in methods.items()}, sel,
                         procedures={name: "Pi0" if name == POINT else "Pi1" for name in methods},
                         seed=seed, identities=roles[1])
    methods[Q2_ARCHITECTURE] = "d_raw"
    rules[Q2_ARCHITECTURE] = q2.select_rule(q2.POSTERIOR, post["d_raw"][0], sel)
    results = {}
    for name, score in methods.items():
        eval_post = post[score][1]
        rule = rules[name]
        if name == Q2_ARCHITECTURE:
            keep = q2.accepted(q2.POSTERIOR, rule, eval_post, eva)
        else:
            keep = np.zeros(len(eva), dtype=bool) if rule["threshold"] is None else eval_post >= rule["threshold"]
        values = metrics(eva.same, eva.proposal_same, keep)
        status = rule["status"]
        if status == q2.SELECTED and None in (values["false_merge_rate"], values["false_split_rate"]):
            status = q2.UNDEFINED
        results[name] = {**values, "status": status, "rule": q2._clean(rule)}
    return results
