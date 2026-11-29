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


def pose_decomposition(args, parser) -> int:
    """Decomposition with sides from the provider skeletons instead of S1 (PRD, matcher-independent sides)."""
    from pferi import side_estimator
    from pferi.data.core import image_id
    from pferi.data.image_attributes import _read_provider
    from pferi.q2_gate import THRESHOLD

    output = DEFAULT_OUTPUT.parent / "pose_decomposition.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing report: {output}")
    paths = {"scores": args.scores, "provider": ROOT / "local_data/czechlynx/czechlynx_real.csv",
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    plan = json.loads(raw["plan"])
    if hashlib.sha256(raw["provider"]).hexdigest() != plan["inputs"]["metadata_csv"]["sha256"]:
        parser.error("provider table differs from the metadata table bound by the pair plan")
    sides = {}
    for row in _read_provider(paths["provider"]):
        side = side_estimator.pose_side(side_estimator.parse_pose(row["pose"]))
        if side is not None:
            sides[image_id(row["path"])] = side
    pairs = [p for p in json.loads(raw["scores"])["pairs"] if p["role"] in ROLES]

    def categories(selected):
        return [flank_shortcut.LIMITED if p["image_a"] not in sides or p["image_b"] not in sides
                else flank_shortcut.SAME_FLANK if sides[p["image_a"]] == sides[p["image_b"]]
                else flank_shortcut.OPPOSITE_FLANK for p in selected]

    analyses = {"FIT_and_TUNE": flank_shortcut.decomposition(pairs, categories(pairs), threshold=THRESHOLD)}
    for role in ROLES:
        selected = [p for p in pairs if p["role"] == role]
        analyses[role] = flank_shortcut.decomposition(selected, categories(selected), threshold=THRESHOLD)
    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    report = {"schema_version": "pferi.flank_pose_decomposition.1", "method_version": METHOD_VERSION,
              "planned_images_with_pose_side": sum(image in sides for image in plan["images"]),
              "planned_images": len(plan["images"]), "analyses": analyses,
              "provenance": {"git_commit": _git("rev-parse", "HEAD").strip(),
                             "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
                             "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "input_manifest_sha256": _digest(inputs), "inputs": inputs}}
    _atomic_write_json(report, output)
    for name, result in analyses.items():
        bonus, decision = result["rank"]["flank_among_strangers"], result["decision"]["flank_among_strangers"]
        print(name, json.dumps({"outcome": result["outcome"], "pairs": result["pairs"],
                                "A_flank": [round(bonus["point"], 3), [round(v, 3) for v in bonus["interval_95"]]],
                                "DS-DO": [round(decision["point"], 3), [round(v, 3) for v in decision["interval_95"]]]}))
    return 0


def erasure(args, parser) -> int:
    """Erase one side direction from the embeddings and recompute the decomposition (PRD, side-direction erasure)."""
    import glob

    import numpy as np

    from pferi import side_estimator
    from pferi.data.core import image_id
    from pferi.data.image_attributes import _read_provider

    output = DEFAULT_OUTPUT.parent / "erasure.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing report: {output}")
    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json",
             "provider": ROOT / "local_data/czechlynx/czechlynx_real.csv"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(raw[name]) for name in ("scores", "predictions", "out_of_fold", "plan", "labels")}
    plan = docs["plan"]["images"]
    if hashlib.sha256(raw["provider"]).hexdigest() != docs["plan"]["inputs"]["metadata_csv"]["sha256"]:
        parser.error("provider table differs from the metadata table bound by the pair plan")
    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}
    pose = {}
    for row in _read_provider(paths["provider"]):
        side = side_estimator.pose_side(side_estimator.parse_pose(row["pose"]))
        if side is not None:
            pose[image_id(row["path"])] = side

    def load(pattern, key):
        vectors, hashes = {}, {}
        for shard in sorted(glob.glob(str(ROOT / pattern))):
            hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
            with np.load(shard, allow_pickle=False) as stored:
                for image, vector in zip(stored["image_ids"].tolist(), stored[key].astype(np.float64)):
                    vectors[image] = vector / np.linalg.norm(vector)
        return vectors, hashes

    matchers = {"MiewID": load("outputs/m2/pair_scoring/features/features_*.npz", "miewid"),
                "MegaDescriptor": load("outputs/m2/second_matcher/features/shard_*.npz", "embeddings")}
    strengths = (1.0, 0.75, 0.5, 0.25)
    analyses = {}
    for matcher, (vectors, _) in matchers.items():
        for direction_role, evaluation_role in (("FIT", "TUNE"), ("TUNE", "FIT")):
            pairs = [p for p in docs["scores"]["pairs"] if p["role"] == evaluation_role
                     and p["image_a"] in vectors and p["image_b"] in vectors]
            categories = flank_shortcut.most_probable_categories(pairs, s1_by_role[evaluation_role])
            endpoints = sorted({p[key] for p in pairs for key in ("image_a", "image_b")})
            row = {image: position for position, image in enumerate(endpoints)}
            endpoint_matrix = np.stack([vectors[image] for image in endpoints])
            evaluation_labelled = [image for image in human if plan[image]["role"] == evaluation_role
                                   and image in vectors]
            for supervision, sides in (("human", human), ("skeleton", pose)):
                labelled = sorted(image for image in sides if image in plan and plan[image]["role"] == direction_role
                                  and image in vectors)
                matrix = np.stack([vectors[image] for image in labelled])
                side_list = [sides[image] for image in labelled]
                identity_list = [plan[image]["identity"] for image in labelled]
                means = flank_shortcut.side_means(matrix, side_list, identity_list)
                u = flank_shortcut.side_direction(means)

                index_a = np.array([row[p["image_a"]] for p in pairs])
                index_b = np.array([row[p["image_b"]] for p in pairs])

                def cosines(projected):
                    unit = projected / np.linalg.norm(projected, axis=1, keepdims=True)
                    return np.einsum("ij,ij->i", unit[index_a], unit[index_b]).tolist()

                columns = {"raw": cosines(endpoint_matrix)}
                for strength in strengths:
                    columns[f"erased_{strength}"] = cosines(flank_shortcut.project(endpoint_matrix, u, strength))
                contrasts = flank_shortcut.paired_rank_contrasts(pairs, categories, columns, "raw")
                evaluation_matrix = np.stack([vectors[image] for image in evaluation_labelled])
                evaluation_sides = [human[image] for image in evaluation_labelled]
                projected_means = {side: flank_shortcut.project(mean[None, :], u)[0] for side, mean in means.items()}
                separability = {
                    "before": flank_shortcut.nearest_mean_balanced_accuracy(evaluation_matrix, evaluation_sides, means),
                    "after": flank_shortcut.nearest_mean_balanced_accuracy(
                        flank_shortcut.project(evaluation_matrix, u), evaluation_sides, projected_means)}
                centered = endpoint_matrix - endpoint_matrix.mean(axis=0)
                variance_share = float(np.sum((centered @ u) ** 2) / np.sum(centered ** 2))
                raw_point = flank_shortcut.flank_point(pairs, categories, columns["raw"])
                control = np.array([raw_point - flank_shortcut.flank_point(
                    pairs, categories, cosines(flank_shortcut.project(endpoint_matrix, direction)))
                    for direction in flank_shortcut.control_directions(matrix, 1000, 20261127)])
                difference = contrasts["difference_from_reference"]["erased_1.0"]["flank_among_strangers"]
                delta = {"point": -difference["point"],
                         "interval_95": None if difference["interval_95"] is None
                         else sorted(-value for value in difference["interval_95"])}
                observed = delta["point"]
                entry = {"direction_images": len(labelled), "direction_identities": len(set(identity_list)),
                         "evaluation_separability_images": len(evaluation_labelled),
                         "contrasts": contrasts, "delta_flank_raw_minus_erased": delta,
                         "separability": separability, "variance_share_along_direction": variance_share,
                         "control": {"directions": 1000, "seed": 20261127,
                                     "delta_99th_percentile": float(np.percentile(control, 99)),
                                     "share_at_or_above_observed": float(np.mean(control >= observed))}}
                if matcher == "MiewID" and supervision == "human":
                    entry["outcome"] = flank_shortcut.erasure_outcome(
                        delta["interval_95"], observed, contrasts["residual_flank_share"]["erased_1.0"],
                        entry["control"]["delta_99th_percentile"])
                analyses[f"{matcher}_{supervision}_{direction_role}_to_{evaluation_role}"] = entry

    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    for matcher, (_, hashes) in matchers.items():
        inputs[f"{matcher}_features"] = {"sha256_by_shard": hashes}
    report = {"schema_version": "pferi.flank_erasure.1", "method_version": METHOD_VERSION, "analyses": analyses,
              "provenance": {"git_commit": _git("rev-parse", "HEAD").strip(),
                             "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
                             "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "input_manifest_sha256": _digest(inputs), "inputs": inputs}}
    _atomic_write_json(report, output)

    def short(entry):
        if entry is None or entry.get("interval_95") is None:
            return "n/a"
        return f"{entry['point']:.3f} [{entry['interval_95'][0]:.3f}, {entry['interval_95'][1]:.3f}]"

    for name, entry in analyses.items():
        methods = entry["contrasts"]["methods"]
        print(name, json.dumps({
            "A_flank_raw": short(methods["raw"]["flank_among_strangers"]),
            "A_flank_erased": short(methods["erased_1.0"]["flank_among_strangers"]),
            "delta": short(entry["delta_flank_raw_minus_erased"]),
            "rho": short(entry["contrasts"]["residual_flank_share"]["erased_1.0"]),
            "control_99": round(entry["control"]["delta_99th_percentile"], 4),
            "d_recognition": short(entry["contrasts"]["difference_from_reference"]["erased_1.0"]["recognition_control"]),
            "d_cross_identity": short(entry["contrasts"]["difference_from_reference"]["erased_1.0"]["cross_flank_identity"]),
            "separability": [round(v, 3) for v in entry["separability"].values()],
            "outcome": entry.get("outcome")}))
    return 0


def erasure_replicates(args, parser) -> int:
    """Export the identity-bootstrap draws behind erasure.json (human side labels) for figures.

    The draws are recomputed with the saved seed and replicate count; nothing is written unless every saved
    point and 95% interval of the selected analyses is reproduced.
    """
    import glob

    import numpy as np

    output = DEFAULT_OUTPUT.parent / "erasure_replicates.npz"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing output: {output}")
    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json",
             "erasure": DEFAULT_OUTPUT.parent / "erasure.json"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items()}
    plan = docs["plan"]["images"]
    saved = docs["erasure"]["analyses"]
    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}

    def load(pattern, key):
        vectors, hashes = {}, {}
        for shard in sorted(glob.glob(str(ROOT / pattern))):
            hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
            with np.load(shard, allow_pickle=False) as stored:
                for image, vector in zip(stored["image_ids"].tolist(), stored[key].astype(np.float64)):
                    vectors[image] = vector / np.linalg.norm(vector)
        return vectors, hashes

    matchers = {"MiewID": load("outputs/m2/pair_scoring/features/features_*.npz", "miewid"),
                "MegaDescriptor": load("outputs/m2/second_matcher/features/shard_*.npz", "embeddings")}
    arrays = {}
    for matcher, (vectors, _) in matchers.items():
        for direction_role, evaluation_role in (("FIT", "TUNE"), ("TUNE", "FIT")):
            name = f"{matcher}_human_{direction_role}_to_{evaluation_role}"
            reference = saved[name]["contrasts"]
            pairs = [p for p in docs["scores"]["pairs"] if p["role"] == evaluation_role
                     and p["image_a"] in vectors and p["image_b"] in vectors]
            categories = flank_shortcut.most_probable_categories(pairs, s1_by_role[evaluation_role])
            endpoints = sorted({p[key] for p in pairs for key in ("image_a", "image_b")})
            row = {image: position for position, image in enumerate(endpoints)}
            endpoint_matrix = np.stack([vectors[image] for image in endpoints])
            labelled = sorted(image for image in human if image in plan and plan[image]["role"] == direction_role
                              and image in vectors)
            means = flank_shortcut.side_means(np.stack([vectors[image] for image in labelled]),
                                              [human[image] for image in labelled],
                                              [plan[image]["identity"] for image in labelled])
            u = flank_shortcut.side_direction(means)
            index_a = np.array([row[p["image_a"]] for p in pairs])
            index_b = np.array([row[p["image_b"]] for p in pairs])

            def cosines(projected):
                unit = projected / np.linalg.norm(projected, axis=1, keepdims=True)
                return np.einsum("ij,ij->i", unit[index_a], unit[index_b]).tolist()

            columns = {"raw": cosines(endpoint_matrix)}
            for strength in (1.0, 0.75, 0.5, 0.25):
                columns[f"erased_{strength}"] = cosines(flank_shortcut.project(endpoint_matrix, u, strength))
            contrasts = flank_shortcut.paired_rank_contrasts(
                pairs, categories, columns, "raw", seed=reference["seed"], replicates=reference["replicates"],
                keep_draws=True)
            for section in ("methods", "difference_from_reference"):
                for method, entries in reference[section].items():
                    for contrast, expected in entries.items():
                        observed = contrasts[section][method][contrast]
                        if not (np.isclose(observed["point"], expected["point"], rtol=0, atol=1e-12)
                                and np.allclose(observed["interval_95"], expected["interval_95"], rtol=0,
                                                atol=1e-12)):
                            parser.error(f"{name} {section} {method} {contrast} does not reproduce erasure.json: "
                                         f"saved {expected}, recomputed {observed['point']}, "
                                         f"{observed['interval_95']}")
            for method, entries in contrasts["draws"].items():
                for contrast, values in entries.items():
                    arrays[f"{name}/{method}/{contrast}"] = values
            print(f"PASS {name}: {contrasts['defined_replicates']} draws reproduce every saved point and interval")

    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    for matcher, (_, hashes) in matchers.items():
        inputs[f"{matcher}_features"] = {"sha256_by_shard": hashes}
    provenance = {"schema_version": "pferi.flank_erasure_replicates.1", "method_version": METHOD_VERSION,
                  "git_commit": _git("rev-parse", "HEAD").strip(),
                  "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
                  "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "input_manifest_sha256": _digest(inputs), "inputs": inputs}
    temporary = output.with_name(output.name + ".tmp.npz")
    np.savez_compressed(temporary, provenance=np.array(json.dumps(provenance)), **arrays)
    os.replace(temporary, output)
    print(f"Wrote {output.relative_to(ROOT)}")
    return 0


def _report(name, payload, paths, raw, parser):
    output = DEFAULT_OUTPUT.parent / name
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing report: {output}")
    inputs = {key: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[key]).hexdigest()}
              for key, path in paths.items()}
    payload["provenance"] = {"git_commit": _git("rev-parse", "HEAD").strip(),
                             "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
                             "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "input_manifest_sha256": _digest(inputs), "inputs": inputs}
    _atomic_write_json(payload, output)


def law(args, parser) -> int:
    """T1 of the PRD: the rank-level cancellation law on every reported condition."""
    import numpy as np

    paths = {"decomposition": DEFAULT_OUTPUT.parent / "decomposition.json",
             "pose": DEFAULT_OUTPUT.parent / "pose_decomposition.json",
             "erasure": DEFAULT_OUTPUT.parent / "erasure.json",
             "second_matcher": ROOT / "outputs/m2/second_matcher/report.json",
             "q6": ROOT / "outputs/m2/q6/decomposition.json", "q8": ROOT / "outputs/m2/q8/report.json",
             "scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items()}
    decomposition_runs = docs["decomposition"]["analyses"]
    mega = docs["second_matcher"]["analyses"]

    def contrasts(entry):
        return {name: entry[name]["point"] for name in ("cross_flank_identity", "flank_among_strangers", "shortcut")}

    discovery = {"MiewID S1 FIT": decomposition_runs["primary_FIT"]["rank"],
                 "MiewID S1 TUNE": decomposition_runs["primary_TUNE"]["rank"],
                 "MegaDescriptor S1 FIT": mega["s1_FIT"]["MegaDescriptor"]["rank"],
                 "MegaDescriptor S1 TUNE": mega["s1_TUNE"]["MegaDescriptor"]["rank"],
                 "Leopard MiewID": decomposition_runs["leopard"]["rank"]}
    test = {"Human categories": decomposition_runs["human_categories"]["rank"],
            "Different traps FIT": decomposition_runs["different_traps_FIT"]["rank"],
            "Different traps TUNE": decomposition_runs["different_traps_TUNE"]["rank"],
            "DINOv2 FIT": decomposition_runs["dinov2_FIT"]["rank"],
            "DINOv2 TUNE": decomposition_runs["dinov2_TUNE"]["rank"]}
    for role in ("FIT_and_TUNE", "FIT", "TUNE"):
        test[f"MiewID skeleton {role}"] = docs["pose"]["analyses"][role]["rank"]
        test[f"MegaDescriptor skeleton {role}"] = mega[f"pose_{role}"]["MegaDescriptor"]["rank"]
    test["Q6 Q4 head"] = docs["q6"]["methods"]["q4"]
    test["Q6 residual adapter"] = docs["q6"]["methods"]["residual"]
    for method, label in (("residual", "Q8 Q6 control"), ("c1", "Q8 C1"), ("c2", "Q8 C2")):
        test[label] = docs["q8"]["bonus_endpoint"]["methods"][method]
    for direction, evaluation in (("FIT", "TUNE"), ("TUNE", "FIT")):
        test[f"Erased MiewID {evaluation}"] = docs["erasure"]["analyses"][
            f"MiewID_human_{direction}_to_{evaluation}"]["contrasts"]["methods"]["erased_1.0"]

    def row(entry):
        values = contrasts(entry)
        predicted = flank_shortcut.cancellation_law(values["cross_flank_identity"], values["flank_among_strangers"])
        linear = values["cross_flank_identity"] - values["flank_among_strangers"] + 0.5
        return {**values, "phi_predicted": predicted, "error": predicted - values["shortcut"],
                "linear_predicted": linear, "linear_error": linear - values["shortcut"]}

    rows = {"discovery": {name: row(entry) for name, entry in discovery.items()},
            "test": {name: row(entry) for name, entry in test.items()}}
    outcome = flank_shortcut.law_outcome([entry["error"] for entry in rows["test"].values()])
    linear_outcome = flank_shortcut.law_outcome([entry["linear_error"] for entry in rows["test"].values()])

    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    spread = {}
    for role in ROLES:
        pairs = [p for p in docs["scores"]["pairs"] if p["role"] == role]
        categories = flank_shortcut.most_probable_categories(pairs, s1_by_role[role])
        relation = {flank_shortcut.SAME_FLANK: "S", flank_shortcut.OPPOSITE_FLANK: "O"}
        cells = {}
        for p, category in zip(pairs, categories):
            if category in relation:
                cell = ("S" if p["pair_class"] == flank_shortcut.SAME_IDENTITY else "D") + relation[category]
                cells.setdefault(cell, []).append(p["score"])
        spread[role] = {cell: float(np.std(values, ddof=1)) for cell, values in sorted(cells.items())}

    payload = {"schema_version": "pferi.flank_law.1", "method_version": METHOD_VERSION, "rows": rows,
               "outcome": outcome, "linear_comparator_outcome": linear_outcome,
               "miewid_cell_score_sd": spread}
    _report("law.json", payload, paths, raw, parser)
    for group, entries in rows.items():
        for name, entry in entries.items():
            print(f"{group:9s} {name:32s} A_id,opp {entry['cross_flank_identity']:.3f}  A_flank "
                  f"{entry['flank_among_strangers']:.3f}  Phi {entry['shortcut']:.3f}  law {entry['phi_predicted']:.3f} "
                  f"({entry['error']:+.3f})  linear {entry['linear_predicted']:.3f} ({entry['linear_error']:+.3f})")
    print("outcome", outcome, "| linear comparator", linear_outcome, "| MiewID cell SD", json.dumps(spread))
    return 0


def threshold_bound(args, parser) -> int:
    """T2 of the PRD: the hindsight-optimal flank-aware threshold rule at the global threshold's recall."""
    import numpy as np

    from pferi.p1_check import pigeonhole_weights
    from pferi.q2_gate import THRESHOLD

    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items()}
    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    roles = {}
    for role in ROLES:
        pairs = [p for p in docs["scores"]["pairs"] if p["role"] == role]
        categories = np.array(flank_shortcut.most_probable_categories(pairs, s1_by_role[role]))
        scores = np.array([p["score"] for p in pairs])
        genuine = np.array([p["pair_class"] == flank_shortcut.SAME_IDENTITY for p in pairs])
        identities = sorted({p[key] for p in pairs for key in ("identity_a", "identity_b")})
        index = {identity: position for position, identity in enumerate(identities)}
        index_a = np.array([index[p["identity_a"]] for p in pairs])
        index_b = np.array([index[p["identity_b"]] for p in pairs])

        def evaluate(weights):
            accepted = scores >= THRESHOLD
            recall = weights[accepted & genuine].sum() / weights[genuine].sum()
            fmr = weights[accepted & ~genuine].sum() / weights[~genuine].sum()
            oracle = flank_shortcut.oracle_category_thresholds(scores, genuine, categories, weights, recall)
            return fmr, oracle

        fmr, oracle = evaluate(np.ones(len(pairs)))
        rng = np.random.default_rng(20261112)
        gains = []
        for _ in range(2000):
            multiplicity = np.bincount(rng.integers(0, len(identities), size=len(identities)),
                                       minlength=len(identities))
            weights = pigeonhole_weights(multiplicity, index_a, index_b)
            if weights[genuine].sum() > 0 and weights[~genuine].sum() > 0:
                replicate_fmr, replicate_oracle = evaluate(weights)
                gains.append(replicate_fmr - replicate_oracle["false_merge_rate"])
        global_rates = {category: float(np.mean(scores[(categories == category) & ~genuine] >= THRESHOLD))
                        for category in flank_shortcut.CATEGORIES}
        likelihood = {category: flank_shortcut.binned_likelihood_ratio(scores[categories == category],
                                                                      genuine[categories == category])
                      for category in flank_shortcut.CATEGORIES}
        roles[role] = {"pairs": len(pairs), "identities": len(identities), "global_false_merge_rate": float(fmr),
                       "binned_likelihood_ratio": likelihood,
                       "global_category_false_merge_rate": global_rates, "oracle": oracle,
                       "oracle_gain": {"point": float(fmr - oracle["false_merge_rate"]),
                                       "interval_95": [float(v) for v in np.percentile(gains, [2.5, 97.5])],
                                       "defined_replicates": len(gains)}}
    upper = [roles[role]["oracle_gain"]["interval_95"][1] for role in ROLES]
    lower = [roles[role]["oracle_gain"]["interval_95"][0] for role in ROLES]
    outcome = ("THRESHOLD_LIMITED" if all(value < 0.02 for value in upper)
               else "THRESHOLD_HEADROOM" if any(value > 0.02 for value in lower) else "INCONCLUSIVE")
    payload = {"schema_version": "pferi.flank_threshold_bound.1", "method_version": METHOD_VERSION,
               "threshold": THRESHOLD, "seed": 20261112, "replicates": 2000, "roles": roles, "outcome": outcome}
    _report("threshold_bound.json", payload, paths, raw, parser)
    for role, entry in roles.items():
        gain = entry["oracle_gain"]
        print(role, json.dumps({"global_fmr": round(entry["global_false_merge_rate"], 4),
                                "oracle_fmr": round(entry["oracle"]["false_merge_rate"], 4),
                                "gain": [round(gain["point"], 4), [round(v, 4) for v in gain["interval_95"]]],
                                "global_by_category": {k: round(v, 3) for k, v in
                                                       entry["global_category_false_merge_rate"].items()},
                                "oracle_by_category": {k: None if v is None else round(v, 3) for k, v in
                                                       entry["oracle"]["category_false_merge_rate"].items()},
                                "oracle_thresholds": {k: None if v is None else round(v, 4)
                                                      for k, v in entry["oracle"]["thresholds"].items()},
                                "likelihood_non_decreasing": {k: v["non_decreasing"]
                                                              for k, v in entry["binned_likelihood_ratio"].items()}}))
    print("outcome", outcome)
    return 0


def catalogue(args, parser) -> int:
    """Catalogue replay of the PRD: cluster every planned image of a role, raw and after side-direction erasure."""
    import glob

    import numpy as np

    from pferi.q2_gate import THRESHOLD
    from pferi.side_estimator import SIDE_CLASSES

    output = args.catalogue_output
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing report: {output}")
    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items()}
    plan = docs["plan"]["images"]
    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}
    vectors, hashes = {}, {}
    for shard in sorted(glob.glob(str(ROOT / "outputs/m2/pair_scoring/features/features_*.npz"))):
        hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
        with np.load(shard, allow_pickle=False) as stored:
            for image, vector in zip(stored["image_ids"].tolist(), stored["miewid"].astype(np.float64)):
                vectors[image] = vector / np.linalg.norm(vector)

    def direction(role):
        labelled = sorted(image for image in human if plan[image]["role"] == role and image in vectors)
        means = flank_shortcut.side_means(np.stack([vectors[i] for i in labelled]), [human[i] for i in labelled],
                                          [plan[i]["identity"] for i in labelled])
        return flank_shortcut.side_direction(means)

    def erased_cut(role, u):
        """Threshold on erased scores giving the role's main-pair recall of raw scores at the frozen threshold."""
        genuine = [p for p in docs["scores"]["pairs"] if p["role"] == role
                   and p["pair_class"] == flank_shortcut.SAME_IDENTITY]
        accepted = sum(p["score"] >= THRESHOLD for p in genuine)
        projected = {image: flank_shortcut.project(vectors[image][None, :], u)[0]
                     for p in genuine for image in (p["image_a"], p["image_b"])}
        erased = sorted((float(projected[p["image_a"]] @ projected[p["image_b"]]
                               / np.linalg.norm(projected[p["image_a"]]) / np.linalg.norm(projected[p["image_b"]]))
                         for p in genuine), reverse=True)
        # The cut accepts the same number of genuine pairs as raw scores at the threshold (ties may add more).
        return erased[accepted - 1], accepted / len(genuine)

    roles = {}
    for replay_role, direction_role in (("FIT", "TUNE"), ("TUNE", "FIT")):
        images = sorted(image for image, row in plan.items() if row["role"] == replay_role and image in vectors)
        identities = np.array([plan[image]["identity"] for image in images])
        matrix = np.stack([vectors[image] for image in images])
        records = [s1_by_role[replay_role][image] for image in images]
        categories = flank_shortcut.pair_category_matrix(
            np.array([[r["side_probabilities"][name] for name in SIDE_CLASSES] for r in records]),
            np.array([r["flank_yes_probability"] for r in records]))
        u = direction(direction_role)
        cut, target = erased_cut(direction_role, u)
        variants = {"raw": (matrix, THRESHOLD), "erased": (flank_shortcut.project(matrix, u), cut)}
        point = {name: flank_shortcut.catalogue_replay(m, identities, categories, c) for name, (m, c) in variants.items()}
        distinct = sorted(set(identities))
        rng = np.random.default_rng(20261128)
        draws = []
        for _ in range(args.catalogue_replicates):
            drawn = rng.integers(0, len(distinct), size=len(distinct))
            multiplicity = {distinct[i]: int(n) for i, n in enumerate(np.bincount(drawn, minlength=len(distinct))) if n}
            keep = np.isin(identities, list(multiplicity))
            draws.append({name: flank_shortcut.catalogue_replay(m[keep], identities[keep],
                                                                categories[np.ix_(keep, keep)], c, multiplicity)
                          for name, (m, c) in variants.items()})
        metrics = ("recall", "stranger_merge_rate", "precision", "same_flank_share_of_false_merges",
                   "same_flank_share_of_strangers")

        def interval(get):
            values = [v for v in (get(d) for d in draws) if v is not None]
            return [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None

        roles[replay_role] = {
            "images": len(images), "identities": len(distinct), "direction_role": direction_role,
            "erased_cut": cut, "direction_role_recall": target,
            "point": point,
            "interval_95": {name: {metric: interval(lambda d, n=name, m=metric: d[n][metric]) for metric in metrics}
                            for name in variants},
            "erased_minus_raw": {metric: {"point": (None if point["erased"][metric] is None or point["raw"][metric] is None
                                                    else point["erased"][metric] - point["raw"][metric]),
                                          "interval_95": interval(lambda d, m=metric: None if d["erased"][m] is None
                                                                  or d["raw"][m] is None else d["erased"][m] - d["raw"][m])}
                                 for metric in metrics},
            "replicates": len(draws), "seed": 20261128}

    inputs = {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(raw[name]).hexdigest()}
              for name, path in paths.items()}
    inputs["MiewID_features"] = {"sha256_by_shard": hashes}
    report = {"schema_version": "pferi.flank_catalogue.1", "method_version": METHOD_VERSION, "roles": roles,
              "provenance": {"git_commit": _git("rev-parse", "HEAD").strip(),
                             "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
                             "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "input_manifest_sha256": _digest(inputs), "inputs": inputs}}
    _atomic_write_json(report, output)
    for role, entry in roles.items():
        for name in ("raw", "erased"):
            values = entry["point"][name]
            print(role, name, json.dumps({key: (round(value, 3) if isinstance(value, float) else value)
                                          for key, value in values.items()}),
                  json.dumps(entry["interval_95"][name]))
    return 0


def side_axis(args, parser) -> int:
    """Side axis across species (part A) and the geometry of the bonus (part B) of the PRD section of that name."""
    import glob

    import numpy as np

    from pferi import leopard_replication
    from pferi.melops_replication import control_pairs

    leopard_dir = ROOT / "outputs/m2/leopard_replication"
    paths = {"scores": args.scores, "predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json",
             "leopard_plan": leopard_dir / "plan.json", "leopard_features": leopard_dir / "features.npz"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(raw[name]) for name in ("scores", "predictions", "out_of_fold", "plan", "labels",
                                                     "leopard_plan")}
    plan = docs["plan"]["images"]
    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}

    feature_hashes = {}

    def load(pattern, key):
        """Development-role embeddings only; HOLDOUT rows are skipped unread."""
        vectors = {}
        for shard in sorted(glob.glob(str(ROOT / pattern))):
            feature_hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
            with np.load(shard, allow_pickle=False) as stored:
                ids, array = stored["image_ids"].tolist(), stored[key]
                for index in [i for i, image in enumerate(ids) if plan[image]["role"] in ROLES]:
                    vector = array[index].astype(np.float64)
                    vectors[ids[index]] = vector / np.linalg.norm(vector)
        return vectors

    lynx = {"MiewID": load("outputs/m2/pair_scoring/features/features_*.npz", "miewid"),
            "MegaDescriptor": load("outputs/m2/second_matcher/features/shard_*.npz", "embeddings")}
    development = [p for p in docs["scores"]["pairs"] if p["role"] in ROLES]
    if any(p[k] not in lynx["MiewID"] for p in development for k in ("image_a", "image_b")):
        parser.error("MiewID features are missing for some FIT or TUNE main-pair endpoints")
    with np.load(paths["leopard_features"], allow_pickle=False) as stored:
        leopard = {key: vector / np.linalg.norm(vector)
                   for key, vector in zip(stored["annotation_ids"].tolist(), stored["miewid"].astype(np.float64))}
    leopard_plan = docs["leopard_plan"]
    annotations = leopard_plan["annotations"]
    different_same = sum(p["pair_class"] == "DIFFERENT_IDENTITY" for p in leopard_plan["pairs"])
    leopard_pairs = (leopard_plan["pairs"] + control_pairs(annotations, separate="image_id")
                     + leopard_replication.different_opposite_pairs(annotations, different_same))
    leopard_side = {r["annotation_id"]: r["side"] for r in annotations}
    leopard_identity = {r["annotation_id"]: r["identity"] for r in annotations}
    leopard_categories = [flank_shortcut.SAME_FLANK if leopard_side[p["image_a"]] == leopard_side[p["image_b"]]
                          else flank_shortcut.OPPOSITE_FLANK for p in leopard_pairs]

    def means_of(vectors, images, sides, identities):
        return flank_shortcut.side_means(np.stack([vectors[i] for i in images]), [sides[i] for i in images],
                                         [identities[i] for i in images])

    def scored(pairs, vectors, u=None):
        keys = sorted({p[k] for p in pairs for k in ("image_a", "image_b")})
        row = {key: position for position, key in enumerate(keys)}
        matrix = np.stack([vectors[key] for key in keys])
        if u is not None:
            matrix = flank_shortcut.project(matrix, u)
        unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        a = np.array([row[p["image_a"]] for p in pairs])
        b = np.array([row[p["image_b"]] for p in pairs])
        return np.einsum("ij,ij->i", unit[a], unit[b]).tolist()

    def erasure_test(pairs, categories, vectors, u, control_matrix):
        columns = {"raw": scored(pairs, vectors), "erased": scored(pairs, vectors, u)}
        contrasts = flank_shortcut.paired_rank_contrasts(pairs, categories, columns, "raw")
        raw_point = flank_shortcut.flank_point(pairs, categories, columns["raw"])
        control = np.array([raw_point - flank_shortcut.flank_point(pairs, categories, scored(pairs, vectors, d))
                            for d in flank_shortcut.control_directions(control_matrix, 1000, 20261127)])
        difference = contrasts["difference_from_reference"]["erased"]["flank_among_strangers"]
        delta = {"point": -difference["point"], "interval_95": sorted(-v for v in difference["interval_95"])}
        return {"contrasts": contrasts, "delta_flank_raw_minus_erased": delta,
                "residual_share": contrasts["residual_flank_share"]["erased"],
                "control_99th_percentile": float(np.percentile(control, 99)),
                "control_share_at_or_above_observed": float(np.mean(control >= delta["point"]))}

    # Part A.
    lynx_labelled = sorted(i for i in human if plan[i]["role"] in ROLES and i in lynx["MiewID"])
    lynx_identity = {i: plan[i]["identity"] for i in lynx_labelled}
    u_lynx = flank_shortcut.side_direction(means_of(lynx["MiewID"], lynx_labelled, human, lynx_identity))
    leopard_keys = sorted(leopard)
    leopard_means = means_of(leopard, leopard_keys, leopard_side, leopard_identity)
    u_leopard = flank_shortcut.side_direction(leopard_means)
    leopard_matrix = np.stack([leopard[k] for k in leopard_keys])
    null = np.abs(flank_shortcut.control_directions(leopard_matrix, 1000, 20261127) @ u_lynx)
    identities = sorted(set(leopard_identity.values()))
    order = np.random.default_rng(20261130).permutation(len(identities))
    halves = [set(identities[i] for i in order[:len(order) // 2]), set(identities[i] for i in order[len(order) // 2:])]
    half_means = [means_of(leopard, [k for k in leopard_keys if leopard_identity[k] in half], leopard_side,
                           leopard_identity) for half in halves]
    half_directions = [flank_shortcut.side_direction(m) for m in half_means]
    transfer = erasure_test(leopard_pairs, leopard_categories, leopard, u_lynx, leopard_matrix)
    alignment = float(u_lynx @ u_leopard)
    part_a = {"lynx_direction_images": len(lynx_labelled), "leopard_direction_images": len(leopard_keys),
              "alignment_cosine": alignment, "null_abs_cosine_99th_percentile": float(np.percentile(null, 99)),
              "leopard_half_reliability_cosine": float(half_directions[0] @ half_directions[1]),
              "transfer_lynx_direction_on_leopard": transfer}
    part_a["outcome"] = flank_shortcut.axis_outcome(
        alignment, part_a["null_abs_cosine_99th_percentile"], transfer["delta_flank_raw_minus_erased"]["interval_95"],
        transfer["delta_flank_raw_minus_erased"]["point"], transfer["control_99th_percentile"],
        transfer["residual_share"])
    lynx_labelled_matrix = np.stack([lynx["MiewID"][i] for i in lynx_labelled])
    part_a["reverse_leopard_direction_on_lynx"] = {}
    for role in ROLES:
        pairs = [p for p in docs["scores"]["pairs"] if p["role"] == role]
        categories = flank_shortcut.most_probable_categories(pairs, s1_by_role[role])
        part_a["reverse_leopard_direction_on_lynx"][role] = erasure_test(pairs, categories, lynx["MiewID"],
                                                                         u_leopard, lynx_labelled_matrix)
    own_pairs, own_categories, own_scores = [], [], {"raw": [], "erased": []}
    for half, u in ((halves[0], half_directions[1]), (halves[1], half_directions[0])):
        selected = [(p, c) for p, c in zip(leopard_pairs, leopard_categories)
                    if p["identity_a"] in half and p["identity_b"] in half]
        own_pairs += [p for p, _ in selected]
        own_categories += [c for _, c in selected]
        own_scores["raw"] += scored([p for p, _ in selected], leopard)
        own_scores["erased"] += scored([p for p, _ in selected], leopard, u)
    own = flank_shortcut.paired_rank_contrasts(own_pairs, own_categories, own_scores, "raw")
    part_a["own_species_cross_fitted_leopard"] = {"contrasts": own,
                                                  "residual_share": own["residual_flank_share"]["erased"]}

    # Part B.
    def geometry(pairs, categories, vectors, means):
        u = flank_shortcut.side_direction(means)
        predicted = float(np.linalg.norm(means["LEFT"] - means["RIGHT"]) ** 2 / 2)
        products = [float((vectors[p["image_a"]] @ u) * (vectors[p["image_b"]] @ u)) for p in pairs]
        return flank_shortcut.axis_bonus_terms(pairs, categories, scored(pairs, vectors), products, predicted)

    part_b = {}
    for matcher, vectors in lynx.items():
        for direction_role, evaluation_role in (("FIT", "TUNE"), ("TUNE", "FIT")):
            labelled = sorted(i for i in human if plan[i]["role"] == direction_role and i in vectors)
            means = means_of(vectors, labelled, human, {i: plan[i]["identity"] for i in labelled})
            pairs = [p for p in docs["scores"]["pairs"] if p["role"] == evaluation_role
                     and p["image_a"] in vectors and p["image_b"] in vectors]
            categories = flank_shortcut.most_probable_categories(pairs, s1_by_role[evaluation_role])
            entry = geometry(pairs, categories, vectors, means)
            if matcher == "MiewID":
                entry["outcome"] = flank_shortcut.geometry_outcome(entry["predicted_over_bonus"]["interval_95"])
            else:
                entry["predicted_over_bonus"] = None  # B is near zero for MegaDescriptor (PRD): ratio not reported
                entry["axis_share"] = None
            part_b[f"{matcher}_{direction_role}_to_{evaluation_role}"] = entry
    leopard_geometry = []
    for half, means in ((halves[0], half_means[1]), (halves[1], half_means[0])):
        selected = [(p, c) for p, c in zip(leopard_pairs, leopard_categories)
                    if p["identity_a"] in half and p["identity_b"] in half]
        leopard_geometry.append(geometry([p for p, _ in selected], [c for _, c in selected], leopard, means))
    part_b["leopard_cross_fitted_halves"] = leopard_geometry

    payload = {"schema_version": "pferi.flank_side_axis.1", "method_version": METHOD_VERSION,
               "part_a": part_a, "part_b": part_b, "feature_shard_sha256": feature_hashes}
    _report("side_axis.json", payload, paths, raw, parser)

    def short(entry):
        if entry is None or entry.get("interval_95") is None:
            return "n/a"
        return f"{entry['point']:.3f} [{entry['interval_95'][0]:.3f}, {entry['interval_95'][1]:.3f}]"

    methods = transfer["contrasts"]["methods"]
    print("A alignment", round(alignment, 3), "null99", round(part_a["null_abs_cosine_99th_percentile"], 3),
          "leopard halves", round(part_a["leopard_half_reliability_cosine"], 3))
    print("A transfer on leopard: A_flank", short(methods["raw"]["flank_among_strangers"]), "->",
          short(methods["erased"]["flank_among_strangers"]), "delta", short(transfer["delta_flank_raw_minus_erased"]),
          "rho", short(transfer["residual_share"]), "control99", round(transfer["control_99th_percentile"], 4),
          "outcome", part_a["outcome"])
    for role, entry in part_a["reverse_leopard_direction_on_lynx"].items():
        m = entry["contrasts"]["methods"]
        print("A reverse on lynx", role, short(m["raw"]["flank_among_strangers"]), "->",
              short(m["erased"]["flank_among_strangers"]), "rho", short(entry["residual_share"]))
    m = own["methods"]
    print("A own leopard", short(m["raw"]["flank_among_strangers"]), "->", short(m["erased"]["flank_among_strangers"]),
          "rho", short(part_a["own_species_cross_fitted_leopard"]["residual_share"]))
    for name, entry in part_b.items():
        for item in (entry if isinstance(entry, list) else [entry]):
            print("B", name, "pred", round(item["predicted_bonus"], 4), "B", short(item["bonus"]),
                  "axis", short(item["axis_term"]), "share", short(item["axis_share"]),
                  "pred/B", short(item["predicted_over_bonus"]), item.get("outcome", ""))
    return 0


def retrieval(args, parser) -> int:
    """Ranked retrieval, raw and after side-direction erasure (PRD, erasure as a training-free correction, R)."""
    import glob

    import numpy as np

    from pferi.side_estimator import SIDE_CLASSES

    paths = {"predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items()}
    plan = docs["plan"]["images"]
    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}
    vectors, hashes = {}, {}
    for shard in sorted(glob.glob(str(ROOT / "outputs/m2/pair_scoring/features/features_*.npz"))):
        hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
        with np.load(shard, allow_pickle=False) as stored:
            ids, array = stored["image_ids"].tolist(), stored["miewid"]
            for index in [i for i, image in enumerate(ids) if plan[image]["role"] in ROLES]:
                vector = array[index].astype(np.float64)
                vectors[ids[index]] = vector / np.linalg.norm(vector)
    # The PRD population is the planned development images with cached features.
    planned = [image for image, row in plan.items() if row["role"] in ROLES and image in vectors]

    roles = {}
    for role, direction_role in (("FIT", "TUNE"), ("TUNE", "FIT")):
        images = sorted(image for image in planned if plan[image]["role"] == role)
        identities = [plan[image]["identity"] for image in images]
        encounters = [plan[image]["encounter"] for image in images]
        matrix = np.stack([vectors[image] for image in images])
        records = [s1_by_role[role][image] for image in images]
        categories = flank_shortcut.pair_category_matrix(
            np.array([[r["side_probabilities"][name] for name in SIDE_CLASSES] for r in records]),
            np.array([r["flank_yes_probability"] for r in records]))
        labelled = sorted(i for i in human if plan[i]["role"] == direction_role)
        u = flank_shortcut.side_direction(flank_shortcut.side_means(
            np.stack([vectors[i] for i in labelled]), [human[i] for i in labelled],
            [plan[i]["identity"] for i in labelled]))
        outcomes = {"raw": flank_shortcut.retrieval_outcomes(matrix, identities, encounters, categories),
                    "erased": flank_shortcut.retrieval_outcomes(flank_shortcut.project(matrix, u), identities,
                                                                encounters, categories)}
        if not np.array_equal(outcomes["raw"]["query"], outcomes["erased"]["query"]):
            raise ValueError("raw and erased retrieval must use the same queries")
        query_identities = [identities[q] for q in outcomes["raw"]["query"]]
        roles[role] = {"images": len(images), "direction_role": direction_role,
                       **flank_shortcut.retrieval_summary(outcomes, query_identities, "raw", seed=20261131)}
    outcome = flank_shortcut.retrieval_outcome(
        [roles[role]["difference_from_reference"]["erased"]["top1"]["interval_95"] for role in ROLES])
    payload = {"schema_version": "pferi.flank_retrieval.1", "method_version": METHOD_VERSION, "roles": roles,
               "outcome": outcome, "feature_shard_sha256": hashes}
    _report("retrieval.json", payload, paths, raw, parser)

    def short(entry):
        return f"{entry['point']:.3f} [{entry['interval_95'][0]:.3f}, {entry['interval_95'][1]:.3f}]"

    for role, entry in roles.items():
        print(role, entry["queries"], "queries,", entry["identities"], "identities")
        for name in ("raw", "erased"):
            print("  ", name, {k: short(v) for k, v in entry["methods"][name].items()})
        print("   erased - raw", {k: short(v) for k, v in entry["difference_from_reference"]["erased"].items()})
    print("outcome", outcome)
    return 0


def holdout_erasure(args, parser) -> int:
    """One held-out check of the erasure (PRD, held-out check, budget and label-free; H). Run once."""
    import glob

    import numpy as np

    from pferi import q8_bonus
    from pferi.q2_gate import THRESHOLD

    output = DEFAULT_OUTPUT.parent / "holdout_erasure.json"
    marker = DEFAULT_OUTPUT.parent / "holdout_erasure.started"
    if os.path.lexists(output) or os.path.lexists(marker):
        parser.error(f"the held-out check has already been started or run: {marker}")
    # One run only: the marker is created exclusively before any input, HOLDOUT included, is read.
    with open(marker, "x") as handle:
        handle.write(datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n")
    paths = {"scores": args.scores, "predictions": args.predictions,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    # Inputs must be byte-identical to those of the frozen development analyses (decomposition and erasure).
    frozen = {"scores": "72b3b1059af362310fb6c84006bdefb0831232cc8c34690c161c7585cecd9bf3",
              "predictions": "408e37ca6dcc52ec0c3b7093c9db6e10516f9718bdff13c882d1bfe3c738b525",
              "plan": "04d5fadae150094d835f81a6c2e930b6e5b328e861670f36dd335d2344743000",
              "labels": "6e37667233bea61350c09f13c8599f33d50609b043bf1be875ff0ecb4add9782"}
    changed = [name for name in frozen if hashlib.sha256(raw[name]).hexdigest() != frozen[name]]
    if changed:
        parser.error(f"inputs differ from the frozen development analyses: {changed}")
    frozen_shards = json.loads((DEFAULT_OUTPUT.parent / "erasure.json").read_bytes())[
        "provenance"]["inputs"]["MiewID_features"]["sha256_by_shard"]
    docs = {name: json.loads(content) for name, content in raw.items()}
    plan = docs["plan"]["images"]
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}
    vectors, hashes = {}, {}
    for shard in sorted(glob.glob(str(ROOT / "outputs/m2/pair_scoring/features/features_*.npz"))):
        hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
        with np.load(shard, allow_pickle=False) as stored:
            ids, array = stored["image_ids"].tolist(), stored["miewid"]
            for index, image in enumerate(ids):
                vector = array[index].astype(np.float64)
                vectors[image] = vector / np.linalg.norm(vector)

    if hashes != frozen_shards:
        parser.error("MiewID feature shards differ from those of the frozen erasure analysis")
    # Direction and threshold are fixed from FIT and TUNE before any HOLDOUT score is computed.
    labelled = sorted(i for i in human if plan[i]["role"] in ROLES)
    if len(labelled) != 817:
        parser.error(f"expected the frozen 817 labelled FIT and TUNE images, found {len(labelled)}")
    u = flank_shortcut.side_direction(flank_shortcut.side_means(
        np.stack([vectors[i] for i in labelled]), [human[i] for i in labelled],
        [plan[i]["identity"] for i in labelled]))

    def scored(pairs, erased):
        keys = sorted({p[k] for p in pairs for k in ("image_a", "image_b")})
        row = {key: position for position, key in enumerate(keys)}
        matrix = np.stack([vectors[key] for key in keys])
        if erased:
            matrix = flank_shortcut.project(matrix, u)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not (np.isfinite(matrix).all() and (norms > 0).all()):
            raise ValueError("an embedding is zero or undefined after projection; no score can be computed")
        unit = matrix / norms
        a = np.array([row[p["image_a"]] for p in pairs])
        b = np.array([row[p["image_b"]] for p in pairs])
        return np.einsum("ij,ij->i", unit[a], unit[b])

    development = [p for p in docs["scores"]["pairs"] if p["role"] in ROLES]
    holdout = [p for p in docs["scores"]["pairs"] if p["role"] == "HOLDOUT"]
    if len(holdout) != 21752 or any(plan[p[k]]["role"] != "HOLDOUT" for p in holdout for k in ("image_a", "image_b")):
        parser.error("HOLDOUT main pairs differ from the frozen population of 21,752 pairs")
    if any(plan[p[k]]["role"] not in ROLES for p in development for k in ("image_a", "image_b")):
        parser.error("a development pair has an endpoint outside FIT and TUNE")
    same_development = np.array([p["pair_class"] == flank_shortcut.SAME_IDENTITY for p in development])
    calibration = {"raw": np.array([p["score"] for p in development]), "erasure": scored(development, True)}
    if not all(np.isfinite(column).all() for column in calibration.values()):
        raise ValueError("calibration scores must be finite")
    s1 = {r["image_id"]: r for r in docs["predictions"]["predictions"]}
    categories = flank_shortcut.most_probable_categories(holdout, s1)
    evaluation = {"raw": np.array([p["score"] for p in holdout]), "erasure": scored(holdout, True)}
    if not np.allclose(evaluation["raw"], scored(holdout, False), atol=1e-9):
        raise ValueError("cached HOLDOUT scores differ from the cosine of cached features")
    decision = q8_bonus.decision_endpoint([(same_development, calibration, holdout, categories, evaluation)],
                                          fixed_thresholds={"raw": THRESHOLD})
    rank = flank_shortcut.paired_rank_contrasts(holdout, categories, evaluation, "raw")
    overall = decision["difference_from_raw"]["erasure"]["overall"]
    fmr, recall = overall["fmr"]["interval_95"], overall["recall"]["interval_95"]
    outcome = ("HOLDOUT_GAIN" if fmr is not None and fmr[1] < 0 and recall is not None
               and recall[0] >= -q8_bonus.MARGIN else "HOLDOUT_NO_GAIN")
    payload = {"schema_version": "pferi.flank_holdout_erasure.1", "method_version": METHOD_VERSION,
               "direction_images": len(labelled), "frozen_threshold": THRESHOLD, "decision_endpoint": decision,
               "rank_contrasts": rank, "outcome": outcome, "feature_shard_sha256": hashes}
    _report("holdout_erasure.json", payload, paths, raw, parser)

    def short(entry):
        if entry is None or entry["point"] is None:
            return "undefined"
        interval = entry["interval_95"]
        return f"{entry['point']:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"

    for method in ("raw", "erasure"):
        print(method, "P(DS > DO)", short(rank["methods"][method]["flank_among_strangers"]),
              "Phi", short(rank["methods"][method]["shortcut"]))
        for group in ("overall", *flank_shortcut.CATEGORIES):
            print("   ", group, "FMR", short(decision["methods"][method][group]["fmr"]),
                  "change", short(decision["difference_from_raw"][method][group]["fmr"]),
                  "| recall", short(decision["methods"][method][group]["recall"]),
                  "change", short(decision["difference_from_raw"][method][group]["recall"]))
    print("thresholds", decision["rotations"][0]["thresholds"], "outcome", outcome)
    return 0


def probe(args, parser) -> int:
    """Strong linear side probe for MiewID and MegaDescriptor (PRD, strong linear side probe)."""
    import glob

    import numpy as np

    paths = {"plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(content) for name, content in raw.items()}
    plan = docs["plan"]["images"]
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT") and plan[image]["role"] in ROLES}
    hashes = {}

    def load(pattern, key):
        vectors = {}
        for shard in sorted(glob.glob(str(ROOT / pattern))):
            hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
            with np.load(shard, allow_pickle=False) as stored:
                ids, array = stored["image_ids"].tolist(), stored[key]
                for index in [i for i, image in enumerate(ids) if image in human]:
                    vector = array[index].astype(np.float64)
                    vectors[ids[index]] = vector / np.linalg.norm(vector)
        return vectors

    matchers = {"MiewID": load("outputs/m2/pair_scoring/features/features_*.npz", "miewid"),
                "MegaDescriptor": load("outputs/m2/second_matcher/features/shard_*.npz", "embeddings")}
    analyses = {}
    for matcher, vectors in matchers.items():
        for direction_role, evaluation_role in (("FIT", "TUNE"), ("TUNE", "FIT")):
            fit_images = sorted(i for i in vectors if plan[i]["role"] == direction_role)
            test_images = sorted(i for i in vectors if plan[i]["role"] == evaluation_role)
            fit_matrix = np.stack([vectors[i] for i in fit_images])
            test_matrix = np.stack([vectors[i] for i in test_images])
            fit_sides, test_sides = [human[i] for i in fit_images], [human[i] for i in test_images]
            fit_ids, test_ids = [plan[i]["identity"] for i in fit_images], [plan[i]["identity"] for i in test_images]
            entry = {"direction_images": len(fit_images), "evaluation_images": len(test_images)}
            u = flank_shortcut.side_direction(flank_shortcut.side_means(fit_matrix, fit_sides, fit_ids))
            for name, train, test in (("raw", fit_matrix, test_matrix),
                                      ("after_erasure", flank_shortcut.project(fit_matrix, u),
                                       flank_shortcut.project(test_matrix, u))):
                chosen = flank_shortcut.choose_probe_penalty(train, fit_sides, fit_ids, seed=20261133)
                w, b = flank_shortcut.fit_side_probe(train, fit_sides, fit_ids, chosen["penalty"])
                correct = np.where(test @ w + b > 0, "LEFT", "RIGHT") == np.array(test_sides)
                entry[name] = {**chosen, "balanced_accuracy": flank_shortcut.balanced_accuracy_interval(
                    correct, test_sides, test_ids, seed=20261112)}
            analyses[f"{matcher}_{direction_role}_to_{evaluation_role}"] = entry
    outcome = flank_shortcut.probe_outcome(
        [analyses[f"MiewID_{a}_to_{b}"]["raw"]["balanced_accuracy"]["interval_95"] for a, b in (("FIT", "TUNE"), ("TUNE", "FIT"))],
        [analyses[f"MegaDescriptor_{a}_to_{b}"]["raw"]["balanced_accuracy"]["interval_95"]
         for a, b in (("FIT", "TUNE"), ("TUNE", "FIT"))])
    payload = {"schema_version": "pferi.flank_probe.1", "method_version": METHOD_VERSION, "analyses": analyses,
               "outcome": outcome, "feature_shard_sha256": hashes}
    _report("probe.json", payload, paths, raw, parser)
    for name, entry in analyses.items():
        print(name, {key: (entry[key]["penalty"], round(entry[key]["balanced_accuracy"]["point"], 3),
                           [round(v, 3) for v in entry[key]["balanced_accuracy"]["interval_95"]])
                     for key in ("raw", "after_erasure")})
    print("outcome", outcome)
    return 0


def cross_flank(args, parser) -> int:
    """Cross-flank retrieval, raw and after side-direction erasure (PRD section of that name)."""
    import glob

    import numpy as np

    from pferi import side_estimator
    from pferi.data.core import image_id
    from pferi.data.image_attributes import _read_provider
    from pferi.side_estimator import SIDE_CLASSES

    paths = {"predictions": args.predictions, "out_of_fold": args.out_of_fold,
             "plan": ROOT / "outputs/m2/pair_scoring/plan.json",
             "labels": ROOT / "local_data/annotations/image_attributes/private/collected/labels.json",
             "provider": ROOT / "local_data/czechlynx/czechlynx_real.csv"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(raw[name]) for name in ("predictions", "out_of_fold", "plan", "labels")}
    if hashlib.sha256(raw["provider"]).hexdigest() != docs["plan"]["inputs"]["metadata_csv"]["sha256"]:
        parser.error("provider table differs from the metadata table bound by the pair plan")
    plan = docs["plan"]["images"]
    s1_by_role = {"FIT": {r["image_id"]: r for r in docs["out_of_fold"]["predictions"]},
                  "TUNE": {r["image_id"]: r for r in docs["predictions"]["predictions"]}}
    human = {image: label["side"] for image, label in docs["labels"]["labels"].items()
             if label["side"] in ("LEFT", "RIGHT")}
    skeleton = {}
    for row in _read_provider(paths["provider"]):
        side = side_estimator.pose_side(side_estimator.parse_pose(row["pose"]))
        if side is not None:
            skeleton[image_id(row["path"])] = side
    vectors, hashes = {}, {}
    for shard in sorted(glob.glob(str(ROOT / "outputs/m2/pair_scoring/features/features_*.npz"))):
        hashes[os.path.relpath(shard, ROOT)] = hashlib.sha256(Path(shard).read_bytes()).hexdigest()
        with np.load(shard, allow_pickle=False) as stored:
            ids, array = stored["image_ids"].tolist(), stored["miewid"]
            for index in [i for i, image in enumerate(ids) if plan[image]["role"] in ROLES]:
                vector = array[index].astype(np.float64)
                vectors[ids[index]] = vector / np.linalg.norm(vector)

    def estimator_side(record):
        side = SIDE_CLASSES[int(np.argmax([record["side_probabilities"][name] for name in SIDE_CLASSES]))]
        return side if side in ("LEFT", "RIGHT") and record["flank_yes_probability"] >= 0.5 else None

    analyses = {}
    for role, direction_role in (("FIT", "TUNE"), ("TUNE", "FIT")):
        images = sorted(i for i in vectors if plan[i]["role"] == role)
        identities = [plan[i]["identity"] for i in images]
        encounters = [plan[i]["encounter"] for i in images]
        matrix = np.stack([vectors[i] for i in images])
        labelled = sorted(i for i in human if plan[i]["role"] == direction_role and i in vectors)
        u = flank_shortcut.side_direction(flank_shortcut.side_means(
            np.stack([vectors[i] for i in labelled]), [human[i] for i in labelled],
            [plan[i]["identity"] for i in labelled]))
        erased = flank_shortcut.project(matrix, u)
        for source, sides in (("side_estimator", [estimator_side(s1_by_role[role][i]) for i in images]),
                              ("skeleton", [skeleton.get(i) for i in images])):
            outcomes = {"raw": flank_shortcut.cross_flank_outcomes(matrix, identities, encounters, sides),
                        "erased": flank_shortcut.cross_flank_outcomes(erased, identities, encounters, sides)}
            if not np.array_equal(outcomes["raw"]["query"], outcomes["erased"]["query"]):
                raise ValueError("raw and erased cross-flank retrieval must use the same queries")
            query_identities = [identities[q] for q in outcomes["raw"]["query"]]
            analyses[f"{source}_{role}"] = {
                "images": len(images), "direction_role": direction_role,
                "gallery_sides": {side: sum(s == side for s in sides) for side in ("LEFT", "RIGHT")},
                **flank_shortcut.weighted_metric_summary(outcomes, ("top1", "top5", "chance"), query_identities,
                                                         "raw", seed=20261134)}
    outcome = flank_shortcut.cross_flank_outcome(
        [analyses[f"side_estimator_{role}"]["difference_from_reference"]["erased"]["top1"]["interval_95"]
         for role in ROLES])
    payload = {"schema_version": "pferi.flank_cross_flank.1", "method_version": METHOD_VERSION,
               "analyses": analyses, "outcome": outcome, "feature_shard_sha256": hashes}
    _report("cross_flank.json", payload, paths, raw, parser)

    def short(entry):
        return f"{entry['point']:.3f} [{entry['interval_95'][0]:.3f}, {entry['interval_95'][1]:.3f}]"

    for name, entry in analyses.items():
        print(name, entry["queries"], "queries,", entry["identities"], "identities")
        for method in ("raw", "erased"):
            print("  ", method, {k: short(v) for k, v in entry["methods"][method].items()})
        print("   erased - raw", {k: short(v) for k, v in entry["difference_from_reference"]["erased"].items()})
    print("outcome", outcome)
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
    parser.add_argument("--pose-decomposition", action="store_true",
                        help="write the decomposition with provider-skeleton sides to pose_decomposition.json")
    parser.add_argument("--erasure", action="store_true",
                        help="erase one side direction and write outputs/m2/flank_shortcut/erasure.json")
    parser.add_argument("--law", action="store_true", help="T1: test the cancellation law, writing law.json")
    parser.add_argument("--threshold-bound", action="store_true",
                        help="T2: hindsight-optimal flank-aware thresholds, writing threshold_bound.json")
    parser.add_argument("--catalogue", action="store_true", help="catalogue replay, writing catalogue.json")
    parser.add_argument("--catalogue-replicates", type=int, default=500)
    parser.add_argument("--catalogue-output", type=Path, default=DEFAULT_OUTPUT.parent / "catalogue.json")
    parser.add_argument("--side-axis", action="store_true",
                        help="side axis across species and bonus geometry, writing side_axis.json")
    parser.add_argument("--retrieval", action="store_true", help="ranked retrieval, writing retrieval.json")
    parser.add_argument("--holdout-erasure", action="store_true",
                        help="one held-out check of the erasure, writing holdout_erasure.json (run once)")
    parser.add_argument("--probe", action="store_true", help="strong linear side probe, writing probe.json")
    parser.add_argument("--cross-flank", action="store_true",
                        help="cross-flank retrieval, writing cross_flank.json")
    parser.add_argument("--erasure-replicates", action="store_true",
                        help="export the bootstrap draws behind erasure.json, writing erasure_replicates.npz")
    args = parser.parse_args(argv)
    if args.erasure_replicates:
        return erasure_replicates(args, parser)
    if args.cross_flank:
        return cross_flank(args, parser)
    if args.probe:
        return probe(args, parser)
    if args.holdout_erasure:
        return holdout_erasure(args, parser)
    if args.retrieval:
        return retrieval(args, parser)
    if args.side_axis:
        return side_axis(args, parser)
    if args.catalogue:
        return catalogue(args, parser)
    if args.law:
        return law(args, parser)
    if args.threshold_bound:
        return threshold_bound(args, parser)
    if args.erasure:
        return erasure(args, parser)
    if args.pose_decomposition:
        return pose_decomposition(args, parser)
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
