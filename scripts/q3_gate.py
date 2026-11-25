"""Run the frozen Q3 simulation, development partitions, or exposed HOLDOUT reading."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import pair_scoring, q1_decomposition, q2_gate, q3_gate  # noqa: E402
from pferi.p1_check import validate_labels  # noqa: E402

DEFAULT_PLAN = ROOT / "outputs/m2/pair_scoring/plan.json"
DEFAULT_SCORES = ROOT / "outputs/m2/pair_scoring/scores.json"
DEFAULT_FEATURES = ROOT / "outputs/m2/pair_scoring/features"
DEFAULT_LABELS = ROOT / "local_data/annotations/image_attributes/private/collected/labels.json"
DEFAULT_PREDICTIONS = ROOT / "outputs/m2/side_estimator/predictions.json"
DEFAULT_OUT_OF_FOLD = ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json"
DEFAULT_CATALOG = ROOT / "outputs/m2/risk_preparation/catalog/catalog.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/m2/q3"

SEED = 20261124
FORMAL_PARTITIONS = 500
DEVELOPMENT_IDENTITIES = 146
SIMULATION_IDENTITIES = 44
SIMULATION_DATASETS = 300
SIMULATION_REPLICATES = 1000
SIMULATION_LIMIT = 0.15
SIMULATION_RISKS = (0.03, 0.05, 0.08)
SIMULATION_GRID = tuple(float(t) for t in q3_gate.THRESHOLDS)  # Q3b: the rank grid 0.00..1.00


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _digest(value: object) -> str:
    return _sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _source_hashes() -> dict[str, str]:
    files = {
        "scripts/q3_gate.py": Path(__file__).resolve(),
        "src/pferi/q3_gate.py": Path(q3_gate.__file__).resolve(),
        "src/pferi/q2_gate.py": Path(q2_gate.__file__).resolve(),
        "src/pferi/q1_decomposition.py": Path(q1_decomposition.__file__).resolve(),
        "src/pferi/pair_scoring.py": Path(pair_scoring.__file__).resolve(),
        "src/pferi/p1_check.py": Path(q2_gate.__file__).resolve().with_name("p1_check.py"),
        "src/pferi/data/image_attributes.py": Path(pair_scoring.__file__).resolve().parent / "data/image_attributes.py",
    }
    return {name: _sha256_file(path) for name, path in files.items()}


def _provenance(inputs: dict, config: dict, schema: str, evaluation_seconds: float, command_started: float) -> dict:
    return {
        "pipeline": q3_gate.METHOD_VERSION,
        "schema_version": schema,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip(),
        "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"],
                                          cwd=ROOT, capture_output=True, text=True, check=True).stdout),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_manifest_sha256": _digest(inputs),
        "inputs": inputs,
        "config_sha256": _digest(config),
        "source_sha256": _source_hashes(),
        "evaluation_elapsed_seconds": evaluation_seconds,
        "command_elapsed_seconds": time.perf_counter() - command_started,
    }


def _write_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _plan_metadata(path: Path) -> tuple[dict, bytes]:
    """Read only the anchored top-level plan metadata used by Q3; never decode either pair array."""
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    schema = re.search(r'(?m)^  "schema_version": "([^"]+)"[,]?$', text)
    if not schema or schema.group(1) != pair_scoring.PLAN_SCHEMA:
        raise ValueError(f"plan schema mismatch: {path}")
    decoder, result = json.JSONDecoder(), {}
    for key in ("identity_roles", "images"):
        match = re.search(rf'(?m)^  "{key}": ', text)
        if not match:
            raise ValueError(f"plan lacks top-level {key}: {path}")
        result[key], _ = decoder.raw_decode(text, match.end())
    return result, raw


def _score_pairs(path: Path, roles: set[str]) -> tuple[list[dict], bytes]:
    """Use the frozen pretty JSON layout and test role before decoding a pair record."""
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    schema = re.search(r'(?m)^  "schema_version": "([^"]+)"[,]?$', text)
    section = re.search(r'(?m)^  "pairs": \[$', text)
    if not schema or schema.group(1) != pair_scoring.SCORES_SCHEMA or not section:
        raise ValueError(f"scores schema or pretty JSON pairs section mismatch: {path}")
    lines = text[section.end():].splitlines()
    records, current = [], None
    role_line = re.compile(r'(?m)^      "role": "(FIT|TUNE|HOLDOUT)",?$')
    for line in lines:
        if line == "  ],":
            break
        if line == "    {":
            if current is not None:
                raise ValueError(f"nested pair records in {path}")
            current = [line]
        elif current is not None:
            current.append(line)
            if line in ("    },", "    }"):
                record_text = "\n".join(current).rstrip(",")
                role = role_line.search(record_text)
                if not role:
                    raise ValueError(f"pair record role is missing at the expected indentation in {path}")
                if role.group(1) in roles:
                    record = json.loads(record_text)
                    if record.get("role") != role.group(1):
                        raise ValueError(f"pair role mismatch in {path}")
                    records.append(record)
                current = None
    if current is not None:
        raise ValueError(f"unterminated pair record in {path}")
    records.sort(key=lambda pair: pair["pair_id"])
    return records, raw


def _role_universe(plan: dict) -> tuple[dict[str, set[str]], dict[str, str]]:
    roles = {role: set() for role in ("FIT", "TUNE", "HOLDOUT")}
    image_identity = {}
    for image, record in plan["images"].items():
        role, identity = record.get("role"), record.get("identity")
        if role not in roles or not isinstance(identity, str):
            raise ValueError(f"invalid role or identity for planned image {image!r}")
        if plan["identity_roles"].get(identity) != role:
            raise ValueError(f"planned image {image!r} disagrees with identity_roles")
        if record.get("representative"):
            roles[role].add(identity)
        image_identity[image] = identity
    if len(roles["FIT"] | roles["TUNE"]) != DEVELOPMENT_IDENTITIES:
        raise ValueError("Q3 requires 146 representative FIT and TUNE identities")
    return roles, image_identity


def _groups(catalog: dict, identities: set[str], identity_roles: dict[str, str]) -> list[list[str]]:
    if not isinstance(catalog.get("groups"), list):
        raise ValueError("risk catalog has no groups list")
    groups, counts = [], dict.fromkeys(identities, 0)
    for group in catalog["groups"]:
        members = group["identity_ids"]
        if len(members) != len(set(members)):
            raise ValueError("risk catalog group repeats an identity")
        overlap = sorted(set(members) & identities)
        if not overlap:
            continue
        if len({identity_roles.get(identity) for identity in overlap}) != 1:
            raise ValueError("a catalog identity group crosses frozen plan roles")
        groups.append(overlap)
        for identity in overlap:
            counts[identity] += 1
    missing_or_repeated = sorted(identity for identity, count in counts.items() if count != 1)
    if missing_or_repeated:
        raise ValueError(f"catalog groups do not cover the 146 development identities exactly once: "
                         f"{missing_or_repeated[:20]}")
    return groups


def _load_features(folder: Path, needed: set[str]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    features, hashes, seen = {}, {}, set()
    for path in sorted(folder.glob("features_*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            ids = [str(image) for image in archive["image_ids"]]
            values = np.asarray(archive["miewid"])
        if values.shape != (len(ids), pair_scoring.FEATURE_DIMENSION) or values.dtype != np.dtype("float32"):
            raise ValueError(f"invalid MiewID feature array in {path}")
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate feature IDs within {path.name}")
        duplicates = seen.intersection(ids)
        if duplicates:
            raise ValueError(f"duplicate feature image IDs: {sorted(duplicates)[:20]}")
        seen.update(ids)
        for index, image in enumerate(ids):
            if image in needed:
                if not np.isfinite(values[index]).all():
                    raise ValueError(f"nonfinite MiewID feature for {image!r}")
                features[image] = values[index]
        if needed.intersection(ids):
            hashes[path.name] = _sha256_file(path)
    return features, hashes


def _prepare(args, roles_to_read: set[str]):
    plan, plan_raw = _plan_metadata(args.plan)
    role_universe, plan_image_identity = _role_universe(plan)
    pairs, scores_raw = _score_pairs(args.scores, roles_to_read)
    if not pairs:
        raise ValueError(f"no score pairs for roles {sorted(roles_to_read)}")
    q2_gate.validate_score_roles(pairs, plan["identity_roles"])
    for pair in pairs:
        for end in ("a", "b"):
            image, identity = pair[f"image_{end}"], pair[f"identity_{end}"]
            if plan_image_identity.get(image) != identity or identity not in role_universe[pair["role"]]:
                raise ValueError(f"score pair {pair['pair_id']!r} is outside its plan role universe")

    labels_raw = args.labels.read_bytes()
    labels = validate_labels(json.loads(labels_raw))
    development = role_universe["FIT"] | role_universe["TUNE"]
    dev_labels = {image: value for image, value in labels.items()
                  if image in plan_image_identity and plan_image_identity[image] in development}
    lateral_readable = {image for image, label in dev_labels.items()
                        if label["side"] in ("LEFT", "RIGHT") and label["flank"] == "YES"}
    pair_images = {pair[f"image_{end}"] for pair in pairs for end in ("a", "b")}
    needed = pair_images | lateral_readable
    features, feature_hashes = _load_features(args.features, needed)
    missing_pairs, missing_labels = pair_images - features.keys(), lateral_readable - features.keys()
    if missing_pairs or missing_labels:
        raise ValueError(f"missing MiewID features: {len(missing_pairs)} pair images and "
                         f"{len(missing_labels)} labelled lateral/readable development images; "
                         f"label examples={sorted(missing_labels)[:20]}")
    image_identities = {image: plan_image_identity[image] for image in needed}

    predictions_raw = args.predictions.read_bytes()
    predictions_doc = json.loads(predictions_raw)
    adopted = q1_decomposition._prediction_map(predictions_doc)
    out_of_fold_raw = args.out_of_fold.read_bytes()
    oof = q2_gate._out_of_fold_map(json.loads(out_of_fold_raw), predictions_doc)
    predictions = {}
    for pair in pairs:
        source = oof if pair["role"] == "FIT" else adopted
        for end in ("a", "b"):
            image = pair[f"image_{end}"]
            if image not in source:
                raise ValueError(f"missing {pair['role']} S1 prediction for {image!r}")
            predictions[image] = source[image]
    data = q3_gate.prepare_data(pairs, features, dev_labels, predictions, image_identities=image_identities)

    catalog_raw = args.catalog.read_bytes()
    catalog = json.loads(catalog_raw)
    inputs = {
        "plan": {"path": str(args.plan.resolve()), "sha256": _sha256_bytes(plan_raw)},
        "scores": {"path": str(args.scores.resolve()), "sha256": _sha256_bytes(scores_raw),
                   "decoded_roles": sorted(roles_to_read)},
        "features": {"folder": str(args.features.resolve()), "sha256": feature_hashes},
        "labels": {"path": str(args.labels.resolve()), "sha256": _sha256_bytes(labels_raw)},
        "predictions": {"path": str(args.predictions.resolve()), "sha256": _sha256_bytes(predictions_raw)},
        "out_of_fold": {"path": str(args.out_of_fold.resolve()), "sha256": _sha256_bytes(out_of_fold_raw)},
        "catalog": {"path": str(args.catalog.resolve()), "sha256": _sha256_bytes(catalog_raw)},
    }
    population = {"identity_universe": "representative identities in plan.images",
                  "development_identities": len(development), "holdout_identities": len(role_universe["HOLDOUT"]),
                  "development_lateral_readable_images": len(lateral_readable),
                  "pair_images": len(pair_images), "pairs": len(pairs)}
    return data, role_universe, plan["identity_roles"], catalog, inputs, population


def _simulation_pass(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    report = json.loads(raw)
    if report.get("schema_version") != q3_gate.SIMULATION_SCHEMA:
        raise ValueError(f"simulation schema must be {q3_gate.SIMULATION_SCHEMA!r}")
    if (report.get("identities") != SIMULATION_IDENTITIES
            or report.get("datasets_per_scenario", 0) < SIMULATION_DATASETS
            or report.get("bootstrap_replicates") != SIMULATION_REPLICATES
            or report.get("seed") != SEED):
        raise ValueError("simulation parameters differ from the frozen Q3 pre-run check")
    if report.get("procedure") != "Pi1":
        raise ValueError("simulation report does not identify Π1")
    if report.get("status") != "PASS":
        raise ValueError("Q3 partitions require a passing pre-run simulation")
    if report.get("limits") != {"false_merge_rate": 0.05, "false_split_rate": 0.1,
                                 "bootstrap_level": 0.9, "over_limit_fraction": SIMULATION_LIMIT}:
        raise ValueError("simulation limits differ from the frozen Q3 pre-run check")
    scenarios = report.get("scenarios", {})
    required = {"constant_0.03", "constant_0.05", "constant_0.08", "decreasing_crossing"}
    if set(scenarios) != required:
        raise ValueError("simulation report lacks the frozen constant-risk and decreasing-crossing scenarios")
    fractions = []
    fixed_risks = []
    for name, scenario in scenarios.items():
        count, fraction = scenario.get("over_limit_count"), scenario.get("over_limit_fraction")
        simulations = scenario.get("simulations")
        if type(simulations) is not int or simulations < SIMULATION_DATASETS or type(count) is not int \
                or not 0 <= count <= simulations or not isinstance(fraction, (int, float)) \
                or not np.isclose(fraction, count / simulations, atol=1e-12):
            raise ValueError(f"simulation scenario {name!r} has inconsistent trial counts")
        risks = scenario.get("true_risk_by_threshold")
        counts = scenario.get("selected_threshold_counts")
        labels = {f"{threshold:.2f}" for threshold in SIMULATION_GRID}
        if not isinstance(risks, dict) or set(risks) != labels or not isinstance(counts, dict) \
                or set(counts) != labels | {"NO_RULE"}:
            raise ValueError(f"simulation scenario {name!r} lacks the declared threshold grid")
        risk_values = [float(value) for value in risks.values()]
        if name.startswith("constant_"):
            expected = float(name.removeprefix("constant_"))
            if any(not np.isclose(value, expected, atol=1e-12) for value in risk_values):
                raise ValueError(f"simulation scenario {name!r} has the wrong true risk")
            fixed_risks.append(expected)
        selected_count = 0
        recomputed_exceedances = 0
        for threshold in labels:
            number = counts[threshold]
            risk = float(risks[threshold])
            if type(number) is not int or number < 0 or not 0 <= risk <= 1:
                raise ValueError(f"simulation scenario {name!r} has invalid threshold counts or risks")
            selected_count += number
            recomputed_exceedances += number * (risk > 0.05)
        no_rule = counts["NO_RULE"]
        if type(no_rule) is not int or no_rule < 0 or no_rule != scenario.get("no_rule") \
                or selected_count + no_rule != simulations \
                or scenario.get("selected_risk_defined") != selected_count \
                or recomputed_exceedances != count:
            raise ValueError(f"simulation scenario {name!r} histogram does not reproduce its exceedance count")
        if fraction > SIMULATION_LIMIT:
            raise ValueError(f"Π1 exceeds the frozen 15% limit in scenario {name!r}")
        fractions.append(fraction)
    curve = scenarios["decreasing_crossing"]["true_risk_by_threshold"]
    curve = sorted((float(threshold), float(risk)) for threshold, risk in curve.items())
    curve_values = [risk for _, risk in curve]
    if (not np.isclose(curve_values[0], 0.08) or not np.isclose(curve_values[-1], 0.01)
            or any(right > left for left, right in zip(curve_values, curve_values[1:]))
            or not any(value > 0.05 for value in curve_values)
            or not any(value <= 0.05 for value in curve_values)):
        raise ValueError("decreasing-crossing simulation risk curve is invalid")
    decision = report.get("decision", {})
    if (decision.get("passes") is not True or not np.isclose(decision.get("limit"), SIMULATION_LIMIT)
            or not np.isclose(decision.get("worst_scenario_over_limit_fraction"), max(fractions))):
        raise ValueError("simulation decision does not match the passing scenario counts")
    if not all(any(np.isclose(risk, target) for risk in fixed_risks) for target in SIMULATION_RISKS):
        raise ValueError("simulation report misses one of the frozen true-risk levels")
    if report.get("provenance", {}).get("source_sha256") != _source_hashes():
        raise ValueError("simulation source hashes do not match the current Q3 sources")
    return report, raw


def main(argv=None) -> int:
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("simulate", help="run the frozen synthetic Π1 validity check")
    sim.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "simulation.json")

    def inputs(command):
        command.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
        command.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
        command.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
        command.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
        command.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
        command.add_argument("--out-of-fold", type=Path, default=DEFAULT_OUT_OF_FOLD)
        command.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
        command.add_argument("--simulation-report", type=Path, required=True)
        command.add_argument("--output", type=Path)

    partitions = commands.add_parser("partitions", help="run development identity-group partitions")
    inputs(partitions)
    partitions.add_argument("--debug-partitions", type=int)
    holdout = commands.add_parser("holdout", help="run one exposed descriptive HOLDOUT reading")
    inputs(holdout)
    holdout.add_argument("--confirm-exposed-holdout", action="store_true",
                         help="required before HOLDOUT score records are decoded")

    args = parser.parse_args(argv)
    if args.command == "holdout" and not args.confirm_exposed_holdout:
        parser.error("holdout requires --confirm-exposed-holdout before any inputs are read")
    if args.command == "partitions" and args.debug_partitions is not None \
            and not 1 <= args.debug_partitions < FORMAL_PARTITIONS:
        parser.error("--debug-partitions must be 1..499; omit it for the formal 500 partitions")
    if args.command == "simulate":
        output = args.output
    elif args.output:
        output = args.output
    elif args.command == "partitions":
        output = DEFAULT_OUTPUT_DIR / ("partitions_debug.json" if args.debug_partitions else "partitions.json")
    else:
        output = DEFAULT_OUTPUT_DIR / "holdout.json"
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing report: {output}")

    evaluation_started = time.perf_counter()
    if args.command == "simulate":
        result = q3_gate.simulate()
        if result.get("schema_version") != q3_gate.SIMULATION_SCHEMA:
            raise ValueError("q3_gate.simulate returned an unexpected schema")
        report = {**result, "mode": "PRE_RUN_SIMULATION"}
        report["status"] = "PASS" if result["decision"]["passes"] else "SELECTION_NOT_VALID"
        report["provenance"] = _provenance({}, {"seed": SEED, "identities": SIMULATION_IDENTITIES,
                                                 "datasets": SIMULATION_DATASETS,
                                                 "bootstrap_replicates": SIMULATION_REPLICATES},
                                            q3_gate.SIMULATION_SCHEMA, time.perf_counter() - evaluation_started,
                                            started)
        _write_new(output, report)
        print(json.dumps({"report": str(output.resolve()), "simulation_decision": report["decision"]}, indent=2))
        return 0

    simulation, simulation_raw = _simulation_pass(args.simulation_report)
    roles_to_read = {"FIT", "TUNE"} | ({"HOLDOUT"} if args.command == "holdout" else set())
    data, role_universe, identity_roles, catalog, input_manifest, population = _prepare(args, roles_to_read)
    development = role_universe["FIT"] | role_universe["TUNE"]
    groups = _groups(catalog, development, identity_roles)
    input_manifest["simulation_report"] = {"path": str(args.simulation_report.resolve()),
                                           "sha256": _sha256_bytes(simulation_raw)}

    if args.command == "partitions":
        count = args.debug_partitions or FORMAL_PARTITIONS
        results, rng = [], np.random.default_rng(SEED)
        for index in range(count):
            calibration, selection, evaluation = q3_gate.partition_groups(groups, rng, (0.4, 0.3, 0.3))
            bootstrap_seed = SEED + index
            methods = q3_gate.evaluate_partition(data, calibration, selection, evaluation, seed=bootstrap_seed)
            results.append({"partition": index + 1, "bootstrap_seed": bootstrap_seed,
                            "calibration_identities": calibration, "selection_identities": selection,
                            "evaluation_identities": evaluation, "methods": methods})
            print(f"Q3 partition {index + 1}/{count}", file=sys.stderr, flush=True)
        summary = q3_gate.summarize([result["methods"] for result in results])
        formal = count == FORMAL_PARTITIONS
        if not formal:
            summary.pop("outcome", None)
        report = {"schema_version": q3_gate.REPORT_SCHEMA, "method_version": q3_gate.METHOD_VERSION,
                  "mode": "DEVELOPMENT_PARTITIONS", "formal": formal, "seed": SEED,
                  "partition_count": count, "results": results, "summary": summary,
                  "outcome": summary.get("outcome") if formal else None,
                  "population": population, "simulation_decision": simulation["decision"]}
        config = {"seed": SEED, "partitions": count, "fractions": [0.4, 0.3, 0.3], "formal": formal}
    else:
        calibration, selection = q3_gate.partition_groups(groups, np.random.default_rng(SEED), (0.57, 0.43))
        evaluation = sorted(role_universe["HOLDOUT"])
        methods = q3_gate.evaluate_partition(data, calibration, selection, evaluation, seed=SEED)
        report = {"schema_version": q3_gate.REPORT_SCHEMA, "method_version": q3_gate.METHOD_VERSION,
                  "mode": "EXPOSED_HOLDOUT_DESCRIPTIVE", "formal": False,
                  "calibration_identities": calibration, "selection_identities": selection,
                  "evaluation_identities": evaluation, "methods": methods, "population": population,
                  "simulation_decision": simulation["decision"],
                  "claim_boundary": "EXPOSED_DEVELOPMENT_EVALUATION_NOT_INDEPENDENT_CONFIRMATION"}
        config = {"seed": SEED, "fractions": [0.57, 0.43], "evaluation_role": "HOLDOUT", "exposed": True}
    report["provenance"] = _provenance(input_manifest, config, q3_gate.REPORT_SCHEMA,
                                       time.perf_counter() - evaluation_started, started)
    _write_new(output, report)
    print(json.dumps({"report": str(output.resolve()), "mode": report["mode"],
                      "outcome": report.get("outcome")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
