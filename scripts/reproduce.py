"""Regenerate model-free stages from canonical inputs and compare their outputs."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi.io import _atomic_write_json  # noqa: E402
from pferi.reproduction import compare_artifact, overall_status  # noqa: E402

CANONICAL = ROOT / "outputs/m2"
FEATURES = CANONICAL / "pair_scoring/features"
COUNTERFACTUAL = CANONICAL / "pair_scoring/counterfactual"
TARGETS = CANONICAL / "risk_preparation/targets/targets.json"
PROVIDER = ROOT / "local_data/czechlynx/czechlynx_real.csv"
ANNOTATIONS = ROOT / "local_data/annotations/image_attributes/private"
LABELS = ANNOTATIONS / "collected/labels.json"
HOLDOUT = ("--confirm-one-time-holdout",)


def _pipeline(scratch: Path, include_holdout: bool, include_learned: bool):
    stages, skipped = [], []
    learned_inputs = {}

    def add(name, script, arguments, *artifacts):
        command = [sys.executable, f"scripts/{script}.py", *map(str, arguments)]
        stages.append((name, command, artifacts))

    def output(name):
        return ("--output", scratch / name)

    plan = "pair_scoring/plan.json"
    scores = "pair_scoring/scores.json"
    counterfactual = "pair_scoring/counterfactual_scores.json"
    diagnostic = "pair_scoring/holdout_diagnostic_scores.json"
    predictions = "side_estimator/predictions.json"
    out_of_fold = "side_estimator/fit_out_of_fold.json"
    checkpoint = "side_estimator/checkpoint.npz"
    plan_inputs = ("--plan", CANONICAL / plan, "--features", FEATURES)
    analysis = (*plan_inputs, "--scores", CANONICAL / scores, "--predictions", CANONICAL / predictions)
    q2 = (*analysis, "--out-of-fold", CANONICAL / out_of_fold)
    labels = ("--labels", LABELS)
    targets = ("--targets", TARGETS)
    provider = ("--provider", PROVIDER)

    add(
        "pair_plan", "score_pairs",
        ("plan", "--metadata", PROVIDER, "--exposure", ROOT / "configs/recorded_exposure.json",
         "--risk-plan", CANONICAL / "risk_preparation/scores/plan.json", "--preparation",
         ANNOTATIONS / "preparation.json", *output(plan)),
        plan,
    )
    add("pair_scores", "score_pairs", ("score", *plan_inputs, *output(scores)), scores)
    for name, command, artifact in (
        ("counterfactual_scores", "score-counterfactual", counterfactual),
        ("holdout_diagnostic_scores", "score-holdout-diagnostic", diagnostic),
    ):
        add(name, "score_pairs", (command, *plan_inputs, "--counterfactual", COUNTERFACTUAL, *output(artifact)), artifact)
    add("p1", "check_p1", (*targets, *labels, *output("p1_check/report.json")), "p1_check/report.json")
    side = (*plan_inputs, *labels, *provider)
    add("side_estimator", "estimate_sides", (*side, *output("side_estimator"), *targets),
        "side_estimator/report.json", predictions)
    add("side_cross_fit", "estimate_sides", (*side, *output("side_cross_fit"), "--cross-fit"), out_of_fold)
    side_checkpoint = (*side, *output("side_estimator"), "--checkpoint", scratch / checkpoint)
    add("side_save_checkpoint", "estimate_sides", (*side_checkpoint, "--save-checkpoint"), checkpoint)
    add("side_verify_checkpoint", "estimate_sides", (*side_checkpoint, "--verify-checkpoint"))

    for role in ("FIT", "TUNE", "HOLDOUT"):
        name = f"q1_{role.lower()}"
        if role == "HOLDOUT" and not include_holdout:
            skipped.append(name)
            continue
        confirmation = HOLDOUT if role == "HOLDOUT" else ()
        artifact = f"q1/{role}.json"
        add(
            name, "decompose_q1",
            ("--role", role, *confirmation, *analysis, "--counterfactual-scores", CANONICAL / counterfactual,
             "--holdout-diagnostic", CANONICAL / diagnostic, *labels, *targets, *output(artifact)),
            artifact,
        )

    for name, flags in (("learned", ()), ("learned_balanced", ("--class-balanced",))):
        artifact = f"q2/{name}.json"
        if include_learned:
            add(f"q2_{name}", "fit_q2_learned", (*q2, *labels, *provider, *flags, *output(artifact)), artifact)
        else:
            skipped.append(f"q2_{name}")

    for name, role, learned in (
        ("TUNE", "TUNE", "learned"),
        ("HOLDOUT", "HOLDOUT", "learned"),
        ("HOLDOUT_p4_balanced", "HOLDOUT", "learned_balanced"),
    ):
        stage = f"q2_{name.lower()}"
        if role == "HOLDOUT" and not include_holdout:
            skipped.append(stage)
            continue
        artifact = f"q2/{name}.json"
        learned_path = CANONICAL / f"q2/{learned}.json"
        learned_inputs[stage] = {
            "path": str(learned_path),
            "source": "canonical",
        }
        confirmation = HOLDOUT if role == "HOLDOUT" else ()
        add(stage, "compare_gates", ("--role", role, *confirmation, *q2, "--learned", learned_path, *output(artifact)),
            artifact)
    return stages, skipped, learned_inputs


DEDICATED_SCRATCH = "outputs/m2/reproduction"


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True, help="new or empty scratch folder")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--include-holdout", action="store_true", help="run the confirmatory HOLDOUT reports")
    parser.add_argument("--include-learned", action="store_true", help="refit both learned gate variants")
    args = parser.parse_args(argv)

    requested = args.scratch.absolute()
    scratch = requested.resolve()
    # The one location inside outputs is the dedicated reproduction folder, whose manifest is the R6 record.
    dedicated = (ROOT / DEDICATED_SCRATCH).resolve()
    for name in ("outputs", "local_data"):
        protected = ROOT / name
        inside = requested.is_relative_to(protected) or scratch.is_relative_to(protected.resolve())
        if inside and scratch != dedicated:
            parser.error(f"scratch folder must be {DEDICATED_SCRATCH} or outside outputs and local_data")
    if scratch.exists() and (not scratch.is_dir() or any(scratch.iterdir())):
        parser.error(f"scratch folder is not empty or is not a directory: {scratch}")
    commit = _git("rev-parse", "HEAD")
    clean = not _git("status", "--porcelain", "--untracked-files=all")
    if not clean and not args.allow_dirty:
        parser.error("working tree is dirty; use --allow-dirty to proceed")

    pipeline, skipped, learned_inputs = _pipeline(scratch, args.include_holdout, args.include_learned)
    manifest = {
        "overall_status": "NOT_REPRODUCED",
        "reproduction_mode": "STAGE_WISE",
        "reproduction_note": (
            "Each stage is regenerated from canonical inputs and compared with its canonical output. "
            "If every stage matches, the canonical chain is reproducible up to volatile fields. "
            "Feature extraction is not rerun. The scoring parity check supplies the evidence for that stage. "
            "Cross-fit reads canonical predictions through a temporary link in its scratch directory. "
            "Checkpoint save and verification use the predictions regenerated by the side estimator. "
            "The gate comparison always uses canonical learned files, including when refits are compared."
        ),
        "git_commit": commit,
        "working_tree_clean": clean,
        "stages": [],
        "skipped_stages": skipped,
        "learned_inputs": learned_inputs,
        "artifacts": [],
    }
    scratch.mkdir(parents=True, exist_ok=True)
    manifest_path = scratch / "manifest.json"
    try:
        with manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
    except FileExistsError:
        parser.error(f"scratch folder is not empty: {scratch}")

    for index, (name, command, artifacts) in enumerate(pipeline):
        print(shlex.join(command), flush=True)
        started = perf_counter()
        stage = {"stage": name, "command": command, "status": "PASS"}
        manifest["stages"].append(stage)
        cross_fit_output = scratch / "side_cross_fit" if name == "side_cross_fit" else None
        try:
            if cross_fit_output is None:
                subprocess.run(command, cwd=ROOT, check=True)
            else:
                # The cross-fit CLI reads predictions from its output directory.
                cross_fit_output.mkdir()
                predictions_link = cross_fit_output / "predictions.json"
                predictions_link.symlink_to(CANONICAL / "side_estimator/predictions.json")
                try:
                    subprocess.run(command, cwd=ROOT, check=True)
                finally:
                    predictions_link.unlink()
        except (OSError, subprocess.CalledProcessError) as error:
            stage.update(status="FAILED", error=str(error))
        stage["elapsed_seconds"] = perf_counter() - started
        for artifact in artifacts:
            regenerated = scratch / artifact if cross_fit_output is None else cross_fit_output / Path(artifact).name
            if stage["status"] == "FAILED" and not regenerated.exists():
                continue
            record = compare_artifact(CANONICAL / artifact, regenerated)
            record.update(stage=name, elapsed_seconds=stage["elapsed_seconds"])
            manifest["artifacts"].append(record)
            if "errors" in record and stage["status"] == "PASS":
                stage.update(status="FAILED", error=f"could not compare {artifact}: {record['errors']}")
        if stage["status"] == "FAILED":
            print(f"{name}: {stage['error']}", file=sys.stderr)
            skipped.extend(later[0] for later in pipeline[index + 1:])
            break

    status = overall_status(manifest["artifacts"], manifest["stages"])
    manifest["overall_status"] = status
    _atomic_write_json(manifest, manifest_path)
    print(json.dumps({**manifest, "artifacts": [
        {key: value for key, value in record.items() if key != "ignored_key_paths"}
        for record in manifest["artifacts"]
    ]}, indent=2))
    print(f"Manifest: {manifest_path}")
    return int(status != "REPRODUCED")


if __name__ == "__main__":
    raise SystemExit(main())
