"""Compute the flank-shortcut statistic on the FIT and TUNE main pairs (docs/prd.md, "Flank shortcut").

FIT uses out-of-fold S1 predictions and TUNE the adopted S1 predictions, as in Q2. HOLDOUT is not analysed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import flank_shortcut  # noqa: E402
from pferi.io import _atomic_write_json  # noqa: E402

DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_OUTPUT = ROOT / "outputs/m2/flank_shortcut/report.json"
REPORT_SCHEMA = "pferi.flank_shortcut_report.1"
METHOD_VERSION = "pferi.flank_shortcut_method.1"
ROLES = ("FIT", "TUNE")


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def robustness(args, parser) -> int:
    """R1-R4 of the PRD flank-shortcut section, each with the frozen outcome rule."""
    import glob

    import numpy as np

    output = DEFAULT_OUTPUT.parent / "robustness.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing report: {output}")
    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "targets": ROOT / "outputs/m2/risk_preparation/targets/targets.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items()}
    pairs_by_role = {role: [p for p in docs["scores"]["pairs"] if p["role"] == role] for role in ("FIT", "TUNE", "HOLDOUT")}
    s1 = {record["image_id"]: record for record in docs["predictions"]["predictions"]}
    s1_fit = {record["image_id"]: record for record in docs["out_of_fold"]["predictions"]}
    s1_by_role = {"FIT": s1_fit, "TUNE": s1, "HOLDOUT": s1}
    trap = {image: row["trap_id"] for image, row in docs["plan"]["images"].items()}

    analyses = {"R1_holdout": flank_shortcut.flank_shortcut(pairs_by_role["HOLDOUT"], s1)}

    human = flank_shortcut.human_side_records(docs["labels"]["labels"])
    nominated = [{"image_a": p["image_a"], "image_b": p["image_b"], "score": p["score"],
                  "identity_a": p["image_a"].split("_", 1)[1], "identity_b": p["image_b"].split("_", 1)[1],
                  "pair_class": "SAME_IDENTITY" if p["identity_reference"] == 1 else "DIFFERENT_IDENTITY"}
                 for p in docs["targets"]["pairs"]]
    if any((p["pair_class"] == "SAME_IDENTITY") != (p["identity_a"] == p["identity_b"]) for p in nominated):
        raise ValueError("identity_reference disagrees with the identities in the image IDs")
    analyses["R2_human_categories"] = flank_shortcut.flank_shortcut(nominated, human)

    for role in ("FIT", "TUNE", "HOLDOUT"):
        different_trap = [p for p in pairs_by_role[role] if trap[p["image_a"]] != trap[p["image_b"]]]
        analyses[f"R3_different_traps_{role}"] = flank_shortcut.flank_shortcut(different_trap, s1_by_role[role])

    dino = {}
    for shard in sorted(glob.glob(str(ROOT / "outputs/m2/pair_scoring/features/features_*.npz"))):
        with np.load(shard, allow_pickle=False) as stored:
            for image, vector in zip(stored["image_ids"].tolist(), stored["dino_cls"].astype(np.float64)):
                dino[image] = vector / np.linalg.norm(vector)
    for role in ("FIT", "TUNE"):
        rescored = [dict(p, score=float(dino[p["image_a"]] @ dino[p["image_b"]])) for p in pairs_by_role[role]]
        analyses[f"R4_dinov2_{role}"] = flank_shortcut.flank_shortcut(rescored, s1_by_role[role])

    for result in analyses.values():
        result["outcome"] = flank_shortcut.outcome(result)
    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    report = {"schema_version": "pferi.flank_shortcut_robustness.1", "method_version": METHOD_VERSION,
              "analyses": analyses,
              "provenance": {"git_commit": _git("rev-parse", "HEAD").strip(),
                             "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
                             "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "input_manifest_sha256": _digest(inputs), "inputs": inputs}}
    _atomic_write_json(report, output)
    print(json.dumps({name: {"shortcut": r["point"], "interval_95": r["interval_95"],
                             "control": r["control"]["point"] if r["control"] else None,
                             "control_interval_95": r["control"]["interval_95"] if r["control"] else None,
                             "identities": r["identities"], "outcome": r["outcome"]}
                      for name, r in analyses.items()}, indent=2))
    return 0


def decomposition(args, parser) -> int:
    """Identity-by-flank decomposition of the PRD section of that name, on cached scores and features only."""
    import glob

    import numpy as np

    from pferi import leopard_replication
    from pferi.melops_replication import control_pairs
    from pferi.q2_gate import THRESHOLD

    output = DEFAULT_OUTPUT.parent / "decomposition.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing report: {output}")
    leopard_dir = ROOT / "outputs/m2/leopard_replication"
    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "targets": ROOT / "outputs/m2/risk_preparation/targets/targets.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json",
             "leopard_plan": leopard_dir / "plan.json", "leopard_features": leopard_dir / "features.npz"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items() if name != "leopard_features"}
    s1 = {record["image_id"]: record for record in docs["predictions"]["predictions"]}
    s1_by_role = {"FIT": {record["image_id"]: record for record in docs["out_of_fold"]["predictions"]}, "TUNE": s1}
    pairs_by_role = {role: [p for p in docs["scores"]["pairs"] if p["role"] == role] for role in ROLES}
    trap = {image: row["trap_id"] for image, row in docs["plan"]["images"].items()}

    def run(pairs, predictions, threshold=THRESHOLD):
        categories = flank_shortcut.most_probable_categories(pairs, predictions)
        return flank_shortcut.decomposition(pairs, categories, threshold=threshold)

    analyses = {f"primary_{role}": run(pairs_by_role[role], s1_by_role[role]) for role in ROLES}

    human = flank_shortcut.human_side_records(docs["labels"]["labels"])
    nominated = [{"image_a": p["image_a"], "image_b": p["image_b"], "score": p["score"],
                  "identity_a": p["image_a"].split("_", 1)[1], "identity_b": p["image_b"].split("_", 1)[1],
                  "pair_class": "SAME_IDENTITY" if p["identity_reference"] == 1 else "DIFFERENT_IDENTITY"}
                 for p in docs["targets"]["pairs"]]
    analyses["human_categories"] = run(nominated, human)
    for role in ROLES:
        different_trap = [p for p in pairs_by_role[role] if trap[p["image_a"]] != trap[p["image_b"]]]
        analyses[f"different_traps_{role}"] = run(different_trap, s1_by_role[role])

    dino = {}
    for shard in sorted(glob.glob(str(ROOT / "outputs/m2/pair_scoring/features/features_*.npz"))):
        with np.load(shard, allow_pickle=False) as stored:
            for image, vector in zip(stored["image_ids"].tolist(), stored["dino_cls"].astype(np.float64)):
                dino[image] = vector / np.linalg.norm(vector)
    for role in ROLES:
        rescored = [dict(p, score=float(dino[p["image_a"]] @ dino[p["image_b"]])) for p in pairs_by_role[role]]
        analyses[f"dinov2_{role}"] = run(rescored, s1_by_role[role], threshold=None)

    plan = docs["leopard_plan"]
    with np.load(paths["leopard_features"], allow_pickle=False) as stored:
        features = dict(zip(stored["annotation_ids"].tolist(), stored["miewid"].astype(np.float64)))
    normalized = {key: value / np.linalg.norm(value) for key, value in features.items()}
    different_same = sum(p["pair_class"] == "DIFFERENT_IDENTITY" for p in plan["pairs"])
    leopard_pairs = (plan["pairs"] + control_pairs(plan["annotations"], separate="image_id")
                     + leopard_replication.different_opposite_pairs(plan["annotations"], different_same))
    side = {record["annotation_id"]: record["side"] for record in plan["annotations"]}
    scored = [dict(p, score=float(normalized[p["image_a"]] @ normalized[p["image_b"]])) for p in leopard_pairs]
    categories = [flank_shortcut.SAME_FLANK if side[p["image_a"]] == side[p["image_b"]] else flank_shortcut.OPPOSITE_FLANK
                  for p in scored]
    analyses["leopard"] = flank_shortcut.decomposition(scored, categories, threshold=None)

    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    report = {"schema_version": "pferi.flank_decomposition.1", "method_version": METHOD_VERSION,
              "analyses": analyses,
              "provenance": {"git_commit": _git("rev-parse", "HEAD").strip(),
                             "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
                             "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "input_manifest_sha256": _digest(inputs), "inputs": inputs}}
    _atomic_write_json(report, output)

    def short(entry):
        return f"{entry['point']:.3f} [{entry['interval_95'][0]:.3f}, {entry['interval_95'][1]:.3f}]"

    for name, result in analyses.items():
        line = {"outcome": result["outcome"], "pairs": result["pairs"],
                "A_flank": short(result["rank"]["flank_among_strangers"]),
                "A_id_opp": short(result["rank"]["cross_flank_identity"])}
        if "decision" in result:
            line["DS-DO"] = short(result["decision"]["flank_among_strangers"])
        print(name, json.dumps(line))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--robustness", action="store_true",
                        help="write the frozen robustness analyses R1-R4 to outputs/m2/flank_shortcut/robustness.json")
    parser.add_argument("--decomposition", action="store_true",
                        help="write the identity-by-flank decomposition to outputs/m2/flank_shortcut/decomposition.json")
    args = parser.parse_args(argv)
    if args.decomposition:
        return decomposition(args, parser)
    if args.robustness:
        return robustness(args, parser)
    if os.path.lexists(args.output):
        parser.error(f"refusing to overwrite existing report: {args.output}")

    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    documents = {name: json.loads(content) for name, content in raw.items()}
    sources = {"FIT": documents["out_of_fold"], "TUNE": documents["predictions"]}

    roles = {}
    for role in ROLES:
        pairs = [pair for pair in documents["scores"]["pairs"] if pair["role"] == role]
        predictions = {record["image_id"]: record for record in sources[role]["predictions"]}
        roles[role] = flank_shortcut.flank_shortcut(pairs, predictions)

    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    report = {
        "schema_version": REPORT_SCHEMA,
        "method_version": METHOD_VERSION,
        "roles": roles,
        "provenance": {
            "git_commit": _git("rev-parse", "HEAD").strip(),
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "input_manifest_sha256": _digest(inputs),
            "inputs": inputs,
            "source_sha256": {
                "src/pferi/flank_shortcut.py": hashlib.sha256(Path(flank_shortcut.__file__).read_bytes()).hexdigest(),
                "scripts/flank_shortcut.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        },
    }
    _atomic_write_json(report, args.output)
    print(json.dumps({role: {"point": result["point"], "interval_95": result["interval_95"],
                             "identities": result["identities"]} for role, result in roles.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
