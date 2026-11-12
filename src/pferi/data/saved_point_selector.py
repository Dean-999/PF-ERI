"""Matched-coverage comparison on the frozen point predictions."""

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from pferi.data.core import sha256_file
from pferi.data.saved_point_comparison import DIRECTIONS, SOURCES, TARGETS, digest
from pferi.saved_point_selection import acceptance_probabilities, point_scores

POINT_REPORT = Path("outputs/m2/saved_point_comparison/report.json")
REPORT_SHA256 = "632c64343b336685151b6eb699408e306ac5657ede6c384b709958fe25da4eda"
METHODS = ("cost", "forward", "reciprocal")
COVERAGES = (Fraction(1, 4), Fraction(1, 2))
CONFIG = {
    "wall_seconds": 120, "methods": list(METHODS), "coverage": ["1/4", "1/2"],
    "boundary": "EQUAL_PROBABILITY", "reference": "FROZEN_PROVIDER_POINT",
    "point_report_sha256": REPORT_SHA256,
}


def _load_units(path: Path, inputs: dict) -> list[dict]:
    if sha256_file(path) != REPORT_SHA256:
        raise ValueError("point report differs from the elected input")
    inputs[str(path)] = REPORT_SHA256
    report = json.loads(path.read_bytes())
    manifest = report["input_manifest"]
    if (report["status"] != "CONSISTENT_DESCRIPTIVE_LEAD"
            or digest(manifest) != report["input_manifest_sha256"]):
        raise ValueError("point report is incomplete or its input manifest is invalid")
    for filename, expected in manifest.items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError(f"point input digest mismatch: {filename}")
        inputs[filename] = expected
    costs_path, = (Path(name) for name in manifest if Path(name).name == "features.npz")
    with np.load(costs_path, allow_pickle=False) as archive:
        ids = archive["pair_ids"]
        images = archive["image_ids"]
        endpoints = archive["pair_indices"]
        matrices = archive["costs"]
    if (ids.ndim != 1 or ids.dtype.kind != "U" or len(set(ids)) != len(ids)
            or images.ndim != 1 or images.dtype.kind != "U" or len(set(images)) != len(images)
            or matrices.shape != (len(ids), 64, 64) or matrices.dtype != np.float64
            or endpoints.shape != (len(ids), 2) or endpoints.dtype != np.int64
            or np.any(endpoints < 0) or np.any(endpoints >= len(images))):
        raise ValueError("saved cost axes do not match the frozen schema")
    index = {pair: i for i, pair in enumerate(ids.tolist())}
    units = {}
    for row in report["rows"]:
        i = index[row["pair_id"]]
        direction = row["direction"]
        if direction not in DIRECTIONS or row["source"] not in SOURCES or row["landmark"] not in TARGETS:
            raise ValueError("saved point row has an unsupported stratum")
        reverse = direction == "B_TO_A"
        expected = images[endpoints[i]].tolist()
        if row["image_ids"] != (expected[::-1] if reverse else expected):
            raise ValueError(f"ordered endpoints differ for {row['pair_id']}/{direction}")
        source, reference, visual = (row[k] for k in ("source_cell", "reference_cell", "visual_cell"))
        if any(type(cell) is not int or not 0 <= cell < 64 for cell in (source, reference, visual)):
            raise ValueError("saved point cell is outside the cost grid")
        key = row["pair_id"], direction, source, reference
        if key in units:
            unit = units[key]
            if any(unit[k] != row[k] for k in ("image_ids", "groups", "source", "visual_cell")):
                raise ValueError(f"conflicting annotations on saved point {key}")
            unit["landmarks"].append(row["landmark"])
            continue
        matrix = matrices[i].T if reverse else matrices[i]
        if not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError(f"invalid saved visual costs for {row['pair_id']}")
        scores = point_scores(matrix, source, visual)
        units[key] = {
            **{k: row[k] for k in ("pair_id", "image_ids", "groups", "source", "direction",
                                   "source_cell", "reference_cell", "visual_cell")},
            "landmarks": [row["landmark"]], "scores": scores, "error": visual != reference,
        }
    if len(report["rows"]) != 936 or len(units) != 936:
        raise ValueError("distinct reference count differs from the elected 936 units")
    return list(units.values())


def _metrics(units: list[dict], method: str, coverage: Fraction) -> dict:
    probabilities = acceptance_probabilities([r["scores"][method] for r in units], coverage)
    hits_available = sum(not r["error"] for r in units)
    accepted = sum(probabilities, Fraction(0))
    errors = sum((p for r, p in zip(units, probabilities, strict=True) if r["error"]), Fraction(0))
    if accepted != coverage * len(units):
        raise ArithmeticError("acceptance probabilities do not match the coverage")
    by_name = {}
    for name in TARGETS:
        subset = [(row, p) for row, p in zip(units, probabilities, strict=True)
                  if name in row["landmarks"]]
        name_accepted = sum((p for _, p in subset), Fraction(0))
        name_errors = sum((p for row, p in subset if row["error"]), Fraction(0))
        by_name[name] = {
            "units": len(subset), "accepted_exact": str(name_accepted), "errors_exact": str(name_errors),
            "error_rate": float(name_errors / name_accepted) if name_accepted else None,
        }
    return {"accepted_exact": str(accepted), "errors_exact": str(errors),
            "error_rate": float(errors / accepted) if accepted else None,
            "oracle_hits_upper_exact": str(min(accepted, hits_available)), "by_landmark": by_name}


def _points(units: list[dict]) -> dict:
    return {str(c): {m: _metrics(units, m, c) for m in METHODS} for c in COVERAGES}


def compare(path: Path, inputs: dict) -> dict:
    units = _load_units(path, inputs)
    grouped = defaultdict(list)
    for unit in units:
        grouped[unit["source"], unit["direction"]].append(unit)
    strata = []
    gate = []
    for source in SOURCES:
        for direction in DIRECTIONS:
            subset = grouped[source, direction]
            groups = sorted({g for u in subset for g in u["groups"]})
            points = _points(subset)
            strata.append({
                "source": source, "direction": direction, "reference_units": len(subset),
                "endpoint_groups": len(groups), "points": points,
                "leave_one_group_out": {
                    g: _points([u for u in subset if g not in u["groups"]]) for g in groups
                },
            })
            if subset:
                for coverage, methods in points.items():
                    candidate = Fraction(methods["reciprocal"]["errors_exact"])
                    for baseline in METHODS[:2]:
                        delta = candidate - Fraction(methods[baseline]["errors_exact"])
                        gate.append({"source": source, "direction": direction,
                                     "coverage": coverage, "baseline": baseline,
                                     "reciprocal_minus_baseline_errors_exact": str(delta),
                                     "passes": delta < 0 if coverage == "1/4" else delta <= 0})
    if any(not grouped[s, d] for s in ("foe_carpaths", "snpa") for d in DIRECTIONS):
        status = "INCONCLUSIVE"
    elif all(r["passes"] for r in gate):
        status = "CONSISTENT_DESCRIPTIVE_LEAD"
    elif any(Fraction(r["reciprocal_minus_baseline_errors_exact"]) < 0 for r in gate):
        status = "MIXED_DESCRIPTIVE_RESULT"
    else:
        status = "NO_DESCRIPTIVE_LEAD"
    for unit in units:
        unit["scores"] = {name: str(value) for name, value in unit["scores"].items()}
    return {"status": status, "strata": strata, "gate": gate, "rows": units}
