"""Flank-shortcut replication on Melops corkwing wrasse (docs/prd.md, "Flank shortcut").

Model-free parts only: eligible images from the metadata table, the precondition sheet draw and the pair plan.
The pair design and scoring are shared with the leopard replication.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from pferi.leopard_replication import SAME_IDENTITY_CAP, SEED, SIDES, build_pairs

SHEET_INDIVIDUALS = 12


def eligible_records(rows: Iterable[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Tagged, not tag-loss-suspected, sharp images with a left or right side, sorted by image ID."""
    records = [
        {"annotation_id": row["filename_year"], "identity": row["ID"], "side": SIDES[row["side"]],
         "date": row["date"]}
        for row in rows
        if row["tagged"] == "1" and row["suspected_tagloss"] == "0" and row["blurry"] == "0"
        and row["side"] in SIDES
    ]
    return sorted(records, key=lambda record: record["annotation_id"])


def melops_pairs(records: Sequence[Mapping[str, Any]], *, seed: int = SEED) -> list[dict[str, Any]]:
    """The frozen leopard design with capture dates separating both pair groups.

    Different-identity pairs are drawn from the images of the same-identity pairs only, so both groups share
    one image set.
    """
    first = build_pairs(records, seed=seed, separate="date", separate_different=True)
    used = {pair[key] for pair in first if pair["pair_class"] == "SAME_IDENTITY" for key in ("image_a", "image_b")}
    pool = [record for record in records if record["annotation_id"] in used]
    return build_pairs(pool, seed=seed, separate="date", separate_different=True) + control_pairs(pool, seed=seed)


def control_pairs(records: Sequence[Mapping[str, Any]], *, seed: int = SEED, cap: int = SAME_IDENTITY_CAP,
                  separate: str = "date") -> list[dict[str, Any]]:
    """Same-identity SAME_FLANK pairs with different record[separate], at most cap per individual (seeded)."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["identity"]].append(record)
    pairs = []
    for identity in sorted(groups):
        members = groups[identity]
        candidates = [(first, second) for position, first in enumerate(members) for second in members[position + 1:]
                      if first["side"] == second["side"] and first[separate] != second[separate]]
        if len(candidates) > cap:
            candidates = [candidates[index] for index in sorted(rng.choice(len(candidates), cap, replace=False))]
        pairs.extend({"image_a": first["annotation_id"], "image_b": second["annotation_id"],
                      "identity_a": identity, "identity_b": identity, "pair_class": "SAME_IDENTITY"}
                     for first, second in candidates)
    return pairs


def sheet_draw(records: Sequence[Mapping[str, Any]], *, seed: int = SEED,
               count: int = SHEET_INDIVIDUALS) -> list[tuple[str, str]]:
    """(left image, right image) of seeded individuals photographed on both sides on one date."""
    occasions: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: {"LEFT": [], "RIGHT": []})
    for record in records:
        occasions[(record["identity"], record["date"])][record["side"]].append(record["annotation_id"])
    by_identity: dict[str, tuple[str, str]] = {}
    for (identity, _), sides in sorted(occasions.items()):
        if sides["LEFT"] and sides["RIGHT"] and identity not in by_identity:
            by_identity[identity] = (sides["LEFT"][0], sides["RIGHT"][0])
    identities = sorted(by_identity)
    chosen = np.random.default_rng(seed).choice(len(identities), min(count, len(identities)), replace=False)
    return [by_identity[identities[index]] for index in sorted(chosen)]
