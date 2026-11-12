"""Census of native-frame silhouette contacts in the frozen FIT groups."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from pferi.data.core import image_id, read_source, sha256_file, source_path
from pferi.mask_qa import decode_mask

WALL_SECONDS = 1200
EDGES = ("top", "bottom", "left", "right")


def _bound_json(folder: Path, name: str, inputs: dict) -> tuple[dict, dict]:
    run_path = folder / "run.json"
    run_bytes = run_path.read_bytes()
    run = json.loads(run_bytes)
    path = folder / name
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if run["status"] != "COMPLETED" or digest != run["artifacts_sha256"][name]:
        raise ValueError(f"unbound or incomplete input: {path}")
    inputs[str(run_path)] = hashlib.sha256(run_bytes).hexdigest()
    inputs[str(path)] = digest
    return json.loads(data), run


def _measure(path: Path, mask: str) -> dict:
    try:
        with Image.open(path) as image:
            width, height = image.size
    except FileNotFoundError as error:
        return {"status": "MISSING_IMAGE", "detail": str(error)}
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return {"status": "UNREADABLE_HEADER", "detail": str(error)}

    try:
        payload = json.loads(mask)
        size = payload.get("size") if isinstance(payload, dict) else None
        if (not isinstance(size, list) or len(size) != 2
                or any(type(v) is not int or v <= 0 for v in size)):
            raise ValueError("mask size must contain two positive integers")
        if size != [height, width]:
            return {"status": "DIMENSION_MISMATCH", "native_size": [width, height], "mask_size": size}
        support = decode_mask(mask)
    except (TypeError, ValueError) as error:
        return {"status": "MALFORMED_MASK", "detail": str(error)}
    if not support.any():
        return {"status": "EMPTY_MASK"}
    sides = support[0, :], support[-1, :], support[:, 0], support[:, -1]
    return {
        "status": "VALID",
        "native_size": [width, height],
        "edges": [edge for edge, side in zip(EDGES, sides, strict=True) if side.any()],
    }


def _summarize(rows: list[dict], sources: list[str]) -> tuple[dict, list[dict]]:
    summary = {
        s: dict.fromkeys(("attempted_images", "valid_images", "failed_images", "contact_images",
                         *EDGES, "valid_encounters", "lead_encounters", "lead_pairs"), 0)
        for s in sources
    }
    encounters = defaultdict(lambda: {"left": [], "right": []})
    valid_encounters = set()
    for row in rows:
        source = row["source"]
        counts = summary[source]
        counts["attempted_images"] += 1
        if row["status"] != "VALID":
            counts["failed_images"] += 1
            continue
        counts["valid_images"] += 1
        key = source, row["individual_id"], row["encounter_id"]
        valid_encounters.add(key)
        edges = row["edges"]
        counts["contact_images"] += bool(edges)
        for edge in edges:
            counts[edge] += 1
        horizontal = [edge for edge in edges if edge in ("left", "right")]
        if len(horizontal) == 1:
            encounters[key][horizontal[0]].append(row["image_id"])
    for source, _, _ in valid_encounters:
        summary[source]["valid_encounters"] += 1
    leads = []
    for (source, individual, encounter), ends in sorted(encounters.items()):
        if ends["left"] and ends["right"]:
            pair_count = len(ends["left"]) * len(ends["right"])
            summary[source]["lead_encounters"] += 1
            summary[source]["lead_pairs"] += pair_count
            leads.append({"source": source, "individual_id": individual, "encounter_id": encounter,
                          "left": ends["left"], "right": ends["right"], "pair_count": pair_count})
    return summary, leads


def census(risk_folder: Path, started: float) -> dict:
    inputs = {}
    catalog, catalog_run = _bound_json(risk_folder / "catalog", "catalog.json", inputs)
    plan, _ = _bound_json(risk_folder / "scores", "plan.json", inputs)
    metadata = catalog["input_manifest"]["metadata_csv"]
    provider_path = Path(metadata["path"])
    provider_digest = sha256_file(provider_path)
    if metadata != catalog_run["input_manifest"]["metadata_csv"] or provider_digest != metadata["sha256"]:
        raise ValueError("provider CSV does not match the frozen catalog")
    inputs[str(provider_path)] = provider_digest

    fit = {group for group, role in plan["group_roles"].items() if role == "FIT"}
    selected = sorted(
        (row for row in catalog["images"] if row["metadata_eligible"] and row["group_id"] in fit),
        key=lambda row: row["image_id"],
    )
    if (not fit or {row["group_id"] for row in selected} != fit
            or len({row["image_id"] for row in selected}) != len(selected)):
        raise ValueError("frozen FIT catalog membership is incomplete or duplicated")
    provider = dict(read_source(provider_path))
    for row in selected:
        record = provider[row["provider_row"]]
        path = source_path(record["path"])
        expected = row["image_id"], row["individual_id"], row["source"], row["encounter_id"], row["source_path"]
        actual = image_id(path), record["unique_name"], record["source"], record["encounter"], path
        if actual != expected or any(value.strip().lower() in {"", "unknown", "na", "n/a"} for value in actual):
            raise ValueError(f"invalid frozen provider row binding: {row['image_id']}")

    root = Path(catalog["image_root"])
    rows = []
    for row in selected:
        if time.monotonic() - started >= WALL_SECONDS:
            break
        result = _measure(root / row["source_path"], provider[row["provider_row"]]["mask"])
        rows.append({**{k: row[k] for k in ("image_id", "source_path", "group_id", "source",
                                           "individual_id", "encounter_id")}, **result})
    if sha256_file(provider_path) != provider_digest:
        raise ValueError("provider CSV changed during the census")

    sources = sorted({row["source"] for row in selected})
    counts, leads = _summarize(rows, sources)
    for source in sources:
        counts[source]["planned_images"] = sum(row["source"] == source for row in selected)
    failures = sum(c["failed_images"] for c in counts.values())
    elapsed = time.monotonic() - started
    complete = len(rows) == len(selected) and not failures and elapsed < WALL_SECONDS
    status = ("LEADS_FOUND" if leads else "NO_LEADS") if complete else "INCONCLUSIVE"
    return {"status": status, "elapsed_seconds": elapsed, "planned_images": len(selected),
            "attempted_images": len(rows), "fit_groups": len(fit), "failed_images": failures,
            "inputs": inputs, "by_source": counts, "leads": leads, "images": rows}
