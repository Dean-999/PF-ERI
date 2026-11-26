"""Flank-shortcut replication on Leopard ID 2022 (docs/prd.md, "Flank shortcut").

Model-free parts only: lateral annotations from the COCO file, the frozen pair design, box crops and scoring.
MiewID extraction runs owner-locally in scripts/leopard_replication.py.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pferi.flank_shortcut import DIFFERENT_IDENTITY, SAME_IDENTITY, flank_shortcut

SEED = 20261112
SAME_IDENTITY_CAP = 100
SIDES = {"left": "LEFT", "right": "RIGHT"}
IDENTITY_KEY = "name"
VIEWPOINT_KEY = "viewpoint"


def lateral_annotations(coco: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Named LEFT or RIGHT annotations, sorted by annotation ID, with counts of every viewpoint value."""
    annotations = coco["annotations"]
    if annotations and not {IDENTITY_KEY, VIEWPOINT_KEY} <= set(annotations[0]):
        raise ValueError(f"annotations lack {IDENTITY_KEY!r} or {VIEWPOINT_KEY!r}; keys are {sorted(annotations[0])}")
    file_names = {image["id"]: image["file_name"] for image in coco["images"]}
    viewpoints = Counter(str(annotation.get(VIEWPOINT_KEY)) for annotation in annotations)
    records, unnamed = [], 0
    for annotation in annotations:
        name = annotation.get(IDENTITY_KEY)
        if not isinstance(name, str) or not name.strip():
            unnamed += 1
            continue
        side = SIDES.get(annotation.get(VIEWPOINT_KEY))
        if side is not None:
            records.append({"annotation_id": str(annotation["id"]), "image_id": str(annotation["image_id"]),
                            "file_name": file_names[annotation["image_id"]], "bbox": list(annotation["bbox"]),
                            "identity": name, "side": side})
    records.sort(key=lambda record: record["annotation_id"])
    counts = {"annotations": len(annotations), "unnamed": unnamed, "lateral_named": len(records),
              "viewpoint_values": dict(sorted(viewpoints.items()))}
    return records, counts


def build_pairs(records: Sequence[Mapping[str, Any]], *, seed: int = SEED, cap: int = SAME_IDENTITY_CAP,
                separate: str = "image_id", separate_different: bool = False) -> list[dict[str, Any]]:
    """Same-identity OPPOSITE_FLANK pairs and an equal number of different-identity SAME_FLANK pairs.

    Same-identity pairs need different values of record[separate]. With separate_different, a
    different-identity draw whose two records share that value is redrawn as well.
    """
    rng = np.random.default_rng(seed)
    by_identity: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: {"LEFT": [], "RIGHT": []})
    for record in records:
        by_identity[record["identity"]][record["side"]].append(record)

    def entry(first, second, pair_class):
        return {"image_a": first["annotation_id"], "image_b": second["annotation_id"],
                "identity_a": first["identity"], "identity_b": second["identity"], "pair_class": pair_class}

    pairs = []
    for identity in sorted(by_identity):
        candidates = [(left, right) for left in by_identity[identity]["LEFT"]
                      for right in by_identity[identity]["RIGHT"] if left[separate] != right[separate]]
        if len(candidates) > cap:
            candidates = [candidates[index] for index in sorted(rng.choice(len(candidates), cap, replace=False))]
        pairs.extend(entry(left, right, SAME_IDENTITY) for left, right in candidates)

    if not pairs:
        raise ValueError(f"no individual has both a LEFT and a RIGHT annotation with different {separate}")
    owners = {side: sorted(identity for identity, sides in by_identity.items() if sides[side]) for side in ("LEFT", "RIGHT")}
    if min(len(owners["LEFT"]), len(owners["RIGHT"])) < 2:
        raise ValueError("each side needs at least two individuals to draw different-identity pairs")
    target, seen = 2 * len(pairs), {frozenset((pair["image_a"], pair["image_b"])) for pair in pairs}
    while len(pairs) < target:
        side = ("LEFT", "RIGHT")[int(rng.integers(2))]
        first, second = rng.choice(len(owners[side]), 2, replace=False)
        members = [by_identity[owners[side][index]][side] for index in (first, second)]
        chosen = [group[int(rng.integers(len(group)))] for group in members]
        key = frozenset(record["annotation_id"] for record in chosen)
        if separate_different and chosen[0][separate] == chosen[1][separate]:
            continue
        if key not in seen:
            seen.add(key)
            pairs.append(entry(chosen[0], chosen[1], DIFFERENT_IDENTITY))
    return pairs


def different_opposite_pairs(records: Sequence[Mapping[str, Any]], count: int, *,
                             seed: int = SEED + 1) -> list[dict[str, Any]]:
    """count different-identity OPPOSITE_FLANK pairs, drawn like the SAME_FLANK draw but one individual per side."""
    rng = np.random.default_rng(seed)
    by_identity: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: {"LEFT": [], "RIGHT": []})
    for record in records:
        by_identity[record["identity"]][record["side"]].append(record)
    owners = {side: sorted(identity for identity, sides in by_identity.items() if sides[side]) for side in ("LEFT", "RIGHT")}
    if not owners["LEFT"] or not owners["RIGHT"] or set(owners["LEFT"]) | set(owners["RIGHT"]) == {owners["LEFT"][0]}:
        raise ValueError("different-identity OPPOSITE_FLANK pairs need two individuals on opposite sides")
    pairs, seen = [], set()
    while len(pairs) < count:
        side = ("LEFT", "RIGHT")[int(rng.integers(2))]
        other = "RIGHT" if side == "LEFT" else "LEFT"
        first = owners[side][int(rng.integers(len(owners[side])))]
        second = owners[other][int(rng.integers(len(owners[other])))]
        if first == second:
            continue
        chosen = [group[int(rng.integers(len(group)))] for group in (by_identity[first][side], by_identity[second][other])]
        key = frozenset(record["annotation_id"] for record in chosen)
        if key not in seen:
            seen.add(key)
            pairs.append({"image_a": chosen[0]["annotation_id"], "image_b": chosen[1]["annotation_id"],
                          "identity_a": first, "identity_b": second, "pair_class": DIFFERENT_IDENTITY})
    return pairs


def crop_box(image, bbox: Sequence[float]):
    """Native pixels inside the axis-aligned COCO box [x, y, width, height], clipped to the image."""
    x, y, width, height = bbox
    left, top = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    right, bottom = min(image.width, int(np.ceil(x + width))), min(image.height, int(np.ceil(y + height)))
    if right <= left or bottom <= top:
        raise ValueError(f"empty box {list(bbox)} on a {image.width}x{image.height} image")
    return image.crop((left, top, right, bottom))


def score_and_summarise(plan: Mapping[str, Any], features: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Cosine scores from L2-normalized features, then the flank-shortcut summary with human sides."""
    normalized = {key: value / np.linalg.norm(value) for key, value in features.items()}
    pairs = [dict(pair, score=float(np.dot(normalized[pair["image_a"]], normalized[pair["image_b"]])))
             for pair in plan["pairs"]]
    side_records = {}
    for record in plan["annotations"]:
        probabilities = {"LEFT": 0.0, "RIGHT": 0.0, "FRONT": 0.0, "REAR": 0.0, "OTHER": 0.0}
        probabilities[record["side"]] = 1.0
        side_records[record["annotation_id"]] = {"side_probabilities": probabilities, "flank_yes_probability": 1.0}
    return flank_shortcut(pairs, side_records)
