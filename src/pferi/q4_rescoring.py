"""Q4 linear re-scoring heads trained on frozen MiewID features."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
import time
from typing import Any

import numpy as np

from pferi import q2_gate
from pferi.flank_shortcut import flank_shortcut as shortcut_statistic, most_probable_categories
from pferi.p1_check import SAME_FLANK, weighted_auc
from pferi.side_estimator import LATERAL_SIDES, SIDE_CLASSES


METHOD = "pferi.q4_rescoring"
METHOD_VERSION = "pferi.q4_rescoring_method.1"
HEADS_SCHEMA = "pferi.q4_rescoring_heads.1"
FEATURE_DIM = 2152
OUTPUT_DIM = 256
EPOCHS = 60
SEED = 20261124
MARGIN = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GROUPS_PER_BATCH = 16
IMAGES_PER_GROUP = 4


def _torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Q4 training requires the optional PyTorch dependency") from error
    return torch


def _unit(vector: Any, *, image: str) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"MiewID features for {image!r} must be a finite vector")
    norm = float(np.linalg.norm(values))
    if norm == 0.0:
        raise ValueError(f"MiewID features for {image!r} have zero norm")
    return values / norm


def _prediction(record: Mapping[str, Any], image: str) -> tuple[np.ndarray, float]:
    side = record["side_probabilities"]
    if set(side) != set(SIDE_CLASSES):
        raise ValueError(f"S1 prediction for {image!r} must name {SIDE_CLASSES}")
    probabilities = np.asarray([side[name] for name in SIDE_CLASSES], dtype=np.float64)
    flank = float(record["flank_yes_probability"])
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0.0)
            or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-6)
            or not np.isfinite(flank) or not 0.0 <= flank <= 1.0):
        raise ValueError(f"S1 prediction for {image!r} is not a valid probability record")
    return probabilities, flank


def eligible_fit_rows(plan: Mapping[str, Any], features: Mapping[str, Any],
                      fit_predictions: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], np.ndarray,
                                                                                 np.ndarray, np.ndarray]:
    """Return normalized FIT rows with confident out-of-fold LEFT/RIGHT predictions."""
    rows = []
    for image, entry in sorted(plan["images"].items()):
        if entry["role"] != "FIT" or image not in features or image not in fit_predictions:
            continue
        probabilities, flank = _prediction(fit_predictions[image], image)
        side_index = int(np.argmax(probabilities))
        side = SIDE_CLASSES[side_index]
        if side not in LATERAL_SIDES or probabilities[side_index] <= 0.8 or flank <= 0.5:
            continue
        rows.append((image, _unit(features[image], image=image), str(entry["identity"]), side))
    if not rows:
        raise ValueError("no FIT images have features and confident lateral out-of-fold predictions")
    dimensions = {row[1].size for row in rows}
    if len(dimensions) != 1:
        raise ValueError("MiewID feature dimensions differ across eligible FIT images")
    return ([row[0] for row in rows], np.stack([row[1] for row in rows]).astype(np.float32, copy=False),
            np.asarray([row[2] for row in rows], dtype=str), np.asarray([row[3] for row in rows], dtype=str))


def negative_mask(identities: Sequence[str], sides: Sequence[str], *, flank_aware: bool) -> np.ndarray:
    """Mask valid different-identity negatives, optionally restricted to the anchor's predicted side."""
    identity = np.asarray(identities, dtype=str)
    side = np.asarray(sides, dtype=str)
    if identity.ndim != 1 or side.shape != identity.shape:
        raise ValueError("identities and sides must be one-dimensional arrays of equal length")
    mask = identity[:, None] != identity[None, :]
    if flank_aware:
        mask &= side[:, None] == side[None, :]
    return mask


def pca_projection(centered_features: np.ndarray, output_dim: int = OUTPUT_DIM) -> np.ndarray:
    """Return the top right singular vectors as a float32 input-by-output projection."""
    values = np.asarray(centered_features, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("PCA input must be a nonempty finite matrix")
    if output_dim < 1 or output_dim > min(values.shape):
        raise ValueError("PCA output_dim must not exceed either input dimension or row count")
    _, _, right = np.linalg.svd(values, full_matrices=False)
    return np.asarray(right[:output_dim].T, dtype=np.float32)


def sample_identity_side_batches(identities: Sequence[str], sides: Sequence[str], *, seed: int = SEED,
                                 groups_per_batch: int = GROUPS_PER_BATCH,
                                 images_per_group: int = IMAGES_PER_GROUP) -> list[np.ndarray]:
    """Sample batches of identity-side groups, adding up to four opposite-side images per identity."""
    identity = np.asarray(identities, dtype=str)
    side = np.asarray(sides, dtype=str)
    if identity.ndim != 1 or side.shape != identity.shape:
        raise ValueError("identities and sides must be one-dimensional arrays of equal length")
    if groups_per_batch < 1 or images_per_group < 1:
        raise ValueError("batch group and image limits must be positive")
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, (animal, flank) in enumerate(zip(identity, side)):
        if flank in LATERAL_SIDES:
            groups[(str(animal), str(flank))].append(index)
    eligible = [key for key, indexes in groups.items() if len(indexes) >= 2]
    if not eligible:
        raise ValueError("training requires an identity-side group with at least two images")

    rng = np.random.default_rng(seed)
    rng.shuffle(eligible)
    batches = []
    for start in range(0, len(eligible), groups_per_batch):
        chosen = eligible[start:start + groups_per_batch]
        indexes = []
        sampled_groups = set(chosen)
        for animal, flank in chosen:
            opposite = "RIGHT" if flank == "LEFT" else "LEFT"
            if groups.get((animal, opposite)):
                sampled_groups.add((animal, opposite))
        for group in sorted(sampled_groups):
            members = groups[group]
            indexes.extend(rng.choice(members, size=min(images_per_group, len(members)), replace=False).tolist())
        batches.append(np.asarray(sorted(set(indexes)), dtype=np.int64))
    return batches


def batch_hard_triplet_loss(embeddings, identities: Sequence[str], sides: Sequence[str], *,
                            flank_aware: bool, margin: float = MARGIN):
    """Batch-hard cosine triplet loss with same-side negatives for the flank-aware head."""
    torch = _torch()
    vectors = torch.nn.functional.normalize(embeddings, dim=1)
    identity = np.asarray(identities, dtype=str)
    side = np.asarray(sides, dtype=str)
    if vectors.ndim != 2 or vectors.shape[0] != len(identity) or side.shape != identity.shape:
        raise ValueError("embeddings, identities and sides must have aligned rows")
    identity_match = torch.as_tensor(identity[:, None] == identity[None, :], device=vectors.device)
    positive = identity_match.clone()
    positive.fill_diagonal_(False)
    side_match = torch.as_tensor(side[:, None] == side[None, :], device=vectors.device)
    positive &= side_match
    negative = torch.as_tensor(negative_mask(identity, side, flank_aware=flank_aware), device=vectors.device)
    distance = 1.0 - vectors @ vectors.T
    positive_distance = distance.masked_fill(~positive, float("-inf")).max(dim=1).values
    negative_distance = distance.masked_fill(~negative, float("inf")).min(dim=1).values
    valid = positive.any(dim=1) & negative.any(dim=1)
    return torch.relu(positive_distance[valid] - negative_distance[valid] + margin).mean() if valid.any() else None


def _pair_feature_matrix(features: Mapping[str, Any], pairs: Sequence[Mapping[str, Any]]) \
        -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    if not pairs:
        raise ValueError("pair scoring requires at least one pair")
    image_ids = sorted({pair[key] for pair in pairs for key in ("image_a", "image_b")})
    index = {image: position for position, image in enumerate(image_ids)}
    normalized = np.stack([_unit(features[image], image=image) for image in image_ids])
    endpoint_a = np.asarray([index[pair["image_a"]] for pair in pairs], dtype=np.int64)
    endpoint_b = np.asarray([index[pair["image_b"]] for pair in pairs], dtype=np.int64)
    return image_ids, normalized, endpoint_a, endpoint_b


def _projected_pair_scores(centered: np.ndarray, matrix: np.ndarray,
                           endpoint_a: np.ndarray, endpoint_b: np.ndarray) -> np.ndarray:
    projected = np.asarray(centered @ matrix, dtype=np.float32)
    norms = np.linalg.norm(projected, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise ValueError("projected MiewID features have invalid norms")
    projected /= norms[:, None]
    return np.sum(projected[endpoint_a] * projected[endpoint_b], axis=1, dtype=np.float32)


def fit_heads(fit_centered: np.ndarray, identities: Sequence[str], sides: Sequence[str],
              tune_features: Mapping[str, Any], tune_pairs: Sequence[Mapping[str, Any]],
              predictions: Mapping[str, Mapping[str, Any]], mean: np.ndarray, *,
              output_dim: int = OUTPUT_DIM, epochs: int = EPOCHS, seed: int = SEED) -> dict[str, np.ndarray]:
    """Train both heads on identical batches and select each head's epoch by TUNE same-flank AUC.

    fit_centered must contain normalized FIT features minus the mean over all FIT features. tune_features contains
    raw MiewID arrays keyed by image ID. This lower-level entry point exposes output_dim and epochs for synthetic tests.
    """
    torch = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    fit = np.asarray(fit_centered, dtype=np.float32)
    identity = np.asarray(identities, dtype=str)
    side = np.asarray(sides, dtype=str)
    mean = np.asarray(mean, dtype=np.float32)
    if fit.ndim != 2 or fit.shape[0] != len(identity) or side.shape != identity.shape:
        raise ValueError("centered FIT features, identities and sides must have aligned rows")
    if not np.isfinite(fit).all() or not np.isfinite(mean).all() or mean.shape != (fit.shape[1],):
        raise ValueError("centered FIT features and mean must be finite and dimensionally aligned")
    if not tune_pairs or epochs < 1:
        raise ValueError("training requires TUNE pairs and at least one epoch")
    categories = most_probable_categories(tune_pairs, predictions)
    selection_pairs = [pair for pair, category in zip(tune_pairs, categories) if category == SAME_FLANK]
    tune_positive = np.asarray([pair["pair_class"] == "SAME_IDENTITY" for pair in selection_pairs], dtype=bool)
    if not tune_positive.any() or tune_positive.all():
        raise ValueError("TUNE same-flank recognition AUC needs both identity classes")
    tune_weights = np.ones(len(selection_pairs), dtype=np.float64)
    projection = pca_projection(fit, output_dim)
    x = torch.as_tensor(fit, dtype=torch.float32, device="cpu")
    _, tune_normalized, endpoint_a, endpoint_b = _pair_feature_matrix(tune_features, selection_pairs)
    tune_centered = tune_normalized - mean
    results: dict[str, np.ndarray] = {}
    histories: dict[str, list[float]] = {"ordinary": [], "flank_aware": []}
    loss_histories: dict[str, list[float]] = {"ordinary": [], "flank_aware": []}
    best_scores = {"ordinary": -np.inf, "flank_aware": -np.inf}
    best_epoch: dict[str, int] = {}
    best_matrix: dict[str, np.ndarray] = {}
    parameters = {
        name: torch.nn.Parameter(torch.as_tensor(projection.T.copy(), dtype=torch.float32, device="cpu"))
        for name in ("ordinary", "flank_aware")
    }
    optimizers = {
        name: torch.optim.Adam([parameter], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        for name, parameter in parameters.items()
    }
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        epoch_started = time.monotonic()
        batches = sample_identity_side_batches(identity, side, seed=seed + epoch)
        for name, flank_aware in (("ordinary", False), ("flank_aware", True)):
            updates = 0
            loss_total = 0.0
            for indexes in batches:
                ids = identity[indexes]
                flanks = side[indexes]
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                embedded = x[indexes] @ parameters[name].T
                loss = batch_hard_triplet_loss(embedded, ids, flanks, flank_aware=flank_aware)
                if loss is None:
                    continue
                loss.backward()
                optimizer.step()
                updates += 1
                loss_total += float(loss.detach())
            if updates == 0:
                raise ValueError(f"no valid {name} training updates in epoch {epoch}")
            loss_histories[name].append(loss_total / updates)
            current = parameters[name].detach().cpu().numpy().T.astype(np.float32, copy=True)
            scores = _projected_pair_scores(tune_centered, current, endpoint_a, endpoint_b)
            auc = weighted_auc(scores, tune_positive, tune_weights)
            histories[name].append(float(auc))
            if auc > best_scores[name]:
                best_scores[name] = auc
                best_epoch[name] = epoch
                best_matrix[name] = current
        elapsed = time.monotonic() - started
        eta = elapsed / epoch * (epochs - epoch)
        print(f"Q4 epoch {epoch}/{epochs}: {time.monotonic() - epoch_started:.1f}s, ETA {eta:.1f}s")
    missing = sorted(set(parameters) - best_epoch.keys())
    if missing:
        raise ValueError(f"TUNE same-flank recognition AUC is undefined for {', '.join(missing)} head(s)")
    results.update({
        "ordinary": best_matrix["ordinary"],
        "flank_aware": best_matrix["flank_aware"],
        "ordinary_epoch": np.asarray(best_epoch["ordinary"], dtype=np.int32),
        "flank_aware_epoch": np.asarray(best_epoch["flank_aware"], dtype=np.int32),
        "ordinary_history": np.asarray(histories["ordinary"], dtype=np.float64),
        "flank_aware_history": np.asarray(histories["flank_aware"], dtype=np.float64),
        "ordinary_loss_history": np.asarray(loss_histories["ordinary"], dtype=np.float64),
        "flank_aware_loss_history": np.asarray(loss_histories["flank_aware"], dtype=np.float64),
    })
    return results


def train(plan: Mapping[str, Any], features: Mapping[str, Any], tune_pairs: Sequence[Mapping[str, Any]],
          fit_predictions: Mapping[str, Mapping[str, Any]],
          predictions: Mapping[str, Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Fit Q4 heads from confident FIT OOF predictions, selecting epochs on TUNE only."""
    if not tune_pairs or any(pair["role"] != "TUNE" or pair["pair_class"] not in
                             ("SAME_IDENTITY", "DIFFERENT_IDENTITY") for pair in tune_pairs):
        raise ValueError("Q4 epoch selection requires TUNE main pairs only")
    fit_ids = [image for image, entry in sorted(plan["images"].items())
               if entry["role"] == "FIT" and image in features]
    if not fit_ids:
        raise ValueError("no FIT MiewID features are available for centering")
    fit_normalized = np.stack([_unit(features[image], image=image) for image in fit_ids])
    if fit_normalized.shape[1] != FEATURE_DIM:
        raise ValueError(f"Q4 training expects {FEATURE_DIM}-dimension MiewID features")
    mean = np.mean(fit_normalized, axis=0, dtype=np.float32)
    eligible_ids, eligible, identities, sides = eligible_fit_rows(plan, features, fit_predictions)
    fit_centered = eligible - mean
    tune_ids = {pair[key] for pair in tune_pairs for key in ("image_a", "image_b")}
    missing = sorted(tune_ids - features.keys())
    if missing:
        raise ValueError(f"TUNE MiewID features are missing for {missing[:5]}")
    tune_features = {image: features[image] for image in tune_ids}
    trained = fit_heads(fit_centered, identities, sides, tune_features, tune_pairs, predictions, mean)
    return {
        "schema_version": np.asarray(HEADS_SCHEMA),
        "mean": mean,
        "fit_centering_images": np.asarray(len(fit_ids), dtype=np.int32),
        "fit_training_images": np.asarray(len(eligible_ids), dtype=np.int32),
        "fit_training_identities": np.asarray(len(np.unique(identities)), dtype=np.int32),
        **trained,
    }


def score_pairs(features: Mapping[str, Any], heads: Mapping[str, Any],
                pairs: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Return frozen raw pair scores and both projected cosine scores in input pair order."""
    mean = np.asarray(heads["mean"], dtype=np.float32)
    ordinary = np.asarray(heads["ordinary"], dtype=np.float32)
    flank_aware = np.asarray(heads["flank_aware"], dtype=np.float32)
    if mean.ndim != 1 or ordinary.ndim != 2 or flank_aware.shape != ordinary.shape \
            or ordinary.shape[0] != mean.size:
        raise ValueError("Q4 heads have incompatible dimensions")
    _, normalized, endpoint_a, endpoint_b = _pair_feature_matrix(features, pairs)
    centered = normalized - mean
    raw = np.asarray([pair["score"] for pair in pairs], dtype=np.float64)
    return {
        "raw": raw,
        "ordinary": _projected_pair_scores(centered, ordinary, endpoint_a, endpoint_b),
        "flank_aware": _projected_pair_scores(centered, flank_aware, endpoint_a, endpoint_b),
    }


def save_heads(path: str | Path, heads: Mapping[str, np.ndarray]) -> None:
    """Write array-only head data to a compressed NPZ at exactly path."""
    arrays = {}
    for key, value in heads.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError(f"head value {key!r} must not use object dtype")
        arrays[key] = array
    with Path(path).open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def load_heads(path: str | Path) -> dict[str, np.ndarray]:
    """Load copied, non-pickle head arrays from a compressed NPZ."""
    with np.load(Path(path), allow_pickle=False) as archive:
        heads = {key: archive[key].copy() for key in archive.files}
    required = {"schema_version", "mean", "ordinary", "flank_aware"}
    missing = required - heads.keys()
    if missing:
        raise ValueError(f"Q4 heads are missing arrays: {sorted(missing)}")
    if heads["schema_version"].item() != HEADS_SCHEMA:
        raise ValueError(f"unsupported Q4 heads schema {heads['schema_version'].item()!r}")
    return heads


def matched_recall_threshold(raw_positive, learned_positive) -> float:
    """Empirical TUNE quantile matching the raw count under an inclusive threshold."""
    raw = np.asarray(raw_positive, dtype=float)
    learned = np.asarray(learned_positive, dtype=float)
    if (raw.ndim != 1 or not raw.size or raw.shape != learned.shape
            or not np.isfinite(raw).all() or not np.isfinite(learned).all()):
        raise ValueError("matched recall needs finite aligned same-identity SAME_FLANK TUNE scores")
    count = int(np.count_nonzero(raw >= q2_gate.THRESHOLD))
    if count == 0:
        return float(np.nextafter(np.max(learned), np.inf))
    threshold = float(np.quantile(learned, (len(raw) - count) / len(raw)))
    if np.count_nonzero(learned >= threshold) != count:
        # Quantile interpolation may land exactly on a tied lower neighbour.
        threshold = float(np.partition(learned, -count)[-count])
        if np.count_nonzero(learned >= threshold) != count:
            raise ValueError("tied TUNE scores make exact matched recall impossible")
    return threshold


def q2_rerun(tables, aware_scores):
    """Calibrate the head on FIT while preserving the raw proposal on both decision branches."""
    fit = replace(tables["FIT"], score=aware_scores["FIT"])
    calibrations = q2_gate.category_calibration(fit)
    values = {}
    for role in ("TUNE", "HOLDOUT"):
        table = tables[role]
        same = q2_gate._same_probability(calibrations, table.category, aware_scores[role])
        values[role] = np.where(table.proposal_same, same, 1 - same)
    rule = q2_gate.select_rule(q2_gate.POSTERIOR, values["TUNE"], tables["TUNE"])
    accept = q2_gate.accepted(q2_gate.POSTERIOR, rule, values["HOLDOUT"], tables["HOLDOUT"])
    evaluation = q2_gate._point_summaries({"d": accept}, tables["HOLDOUT"], ["d"])["d"]
    return {"label": "Q2 method (d), second look at HOLDOUT", "raw_proposal_threshold": q2_gate.THRESHOLD,
            "rule": q2_gate._clean(rule), "evaluation": evaluation}


def outcome(intervals):
    h1, h2, h3 = (intervals[key] for key in ("H1", "H2", "H3"))
    if h1 is None or h2 is None or h1[0] <= 0 or h2[1] >= 0:
        return "NOT_SUPPORTED"
    return "SUPPORTED" if h3 is not None and h3[1] < 0 else "PARTIAL"


def _same_flank_stats(scores, positive, thresholds, weights):
    negative = ~positive
    denominator = weights[negative].sum()
    auc, false_merge = {}, {}
    for name, values in scores.items():
        auc[name] = weighted_auc(values, positive, weights)
        errors = negative & (values >= thresholds[name])
        false_merge[name] = float(weights[errors].sum() / denominator) if denominator else None
    differences = {
        "H1": q2_gate._difference(auc["flank_aware"], auc["raw"]),
        "H2": q2_gate._difference(false_merge["flank_aware"], false_merge["raw"]),
        "H3": q2_gate._difference(false_merge["flank_aware"], false_merge["ordinary"]),
    }
    return auc, false_merge, differences


def evaluate(plan, features, pairs, fit_predictions, predictions, heads, *,
             replicates=q2_gate.DEFAULT_REPLICATES, seed=q2_gate.DEFAULT_SEED):
    """One held-out development evaluation of frozen heads, thresholds and Q2 method (d)."""
    q2_gate.validate_score_roles(pairs, plan["identity_roles"])
    scores = score_pairs(features, heads, pairs)
    roles = np.array([pair["role"] for pair in pairs])
    role_scores, role_pairs, tables = {}, {}, {}
    # Method (d) needs only category and scores; sharpness is unmeasured here.
    sharpness = dict.fromkeys(features)
    for role in ("FIT", "TUNE", "HOLDOUT"):
        mask = roles == role
        role_pairs[role] = [pairs[i] for i in np.flatnonzero(mask)]
        role_scores[role] = {name: np.asarray(values[mask], dtype=float) for name, values in scores.items()}
        records = fit_predictions if role == "FIT" else predictions
        evidence = {image: ([r["side_probabilities"][side] for side in q2_gate.SIDE_CLASSES],
                            r["flank_yes_probability"]) for image, r in records.items()}
        tables[role] = q2_gate.pair_table(role_pairs[role], evidence, sharpness, source=role)

    same_flank = q2_gate.CATEGORIES.index(q2_gate.SAME_FLANK)
    tune = tables["TUNE"]
    tune_positives = tune.same & (tune.category == same_flank)
    raw = tune.score[tune_positives]
    thresholds = {"raw": q2_gate.THRESHOLD}
    for name in ("ordinary", "flank_aware"):
        thresholds[name] = matched_recall_threshold(raw, role_scores["TUNE"][name][tune_positives])

    holdout = tables["HOLDOUT"]
    selected = holdout.category == same_flank
    subset = {name: values[selected] for name, values in role_scores["HOLDOUT"].items()}
    positive = holdout.same[selected]
    auc, false_merge, point = _same_flank_stats(subset, positive, thresholds, np.ones(positive.size))
    # Draw from every HOLDOUT identity, including those without a SAME_FLANK pair.
    a, b, n_id = q2_gate._identity_codes(holdout)
    a, b = a[selected], b[selected]
    rng = np.random.default_rng(seed)
    draws = {key: np.empty(replicates) for key in point}
    for i in range(replicates):
        counts = np.bincount(rng.integers(n_id, size=n_id), minlength=n_id)
        weights = q2_gate.pigeonhole_weights(counts, a, b)
        _, _, differences = _same_flank_stats(subset, positive, thresholds, weights)
        for key, value in differences.items():
            draws[key][i] = np.nan if value is None else value
    hypotheses = {key: {"point": value, **q2_gate._interval_block(draws[key])} for key, value in point.items()}

    methods = {}
    for name, values in role_scores["HOLDOUT"].items():
        rescored = [dict(pair, score=float(value)) for pair, value in zip(role_pairs["HOLDOUT"], values)]
        methods[name] = {
            "tune_threshold": thresholds[name], "same_flank_auc": auc[name],
            "same_flank_false_merge_rate": false_merge[name],
            "flank_shortcut": shortcut_statistic(rescored, predictions, seed=seed, replicates=replicates),
        }
    return {
        "label": "Held-out development evaluation on previously used HOLDOUT identities",
        "seed": seed, "replicates": replicates, "holdout_identities": n_id,
        "tune_same_identity_same_flank_pairs": int(raw.size),
        "tune_matched_recall": float(np.mean(raw >= q2_gate.THRESHOLD)),
        "holdout_same_flank_pairs": {"same_identity": int(positive.sum()), "different_identity": int((~positive).sum())},
        "methods": methods, "hypotheses": hypotheses,
        "outcome": outcome({key: h["interval_95"] for key, h in hypotheses.items()}),
        "q2_gate": q2_rerun(tables, {role: s["flank_aware"] for role, s in role_scores.items()}),
    }
