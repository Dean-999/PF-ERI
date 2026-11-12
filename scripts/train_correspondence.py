"""Prepare, execute locally, or replay the fixed correspondence-adapter comparison."""

import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi import correspondence_training as training
from pferi.data import correspondence_training as preparation
from pferi.data.core import sha256_file
from pferi.io import _atomic_write_json


@contextmanager
def deadline(seconds):
    def expired(_signal, _frame):
        raise TimeoutError("correspondence stage exceeded its fixed wall budget")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def fresh_output(output: Path, plan_path: Path, plan: dict) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    resolved = output.resolve()
    protected = [plan_path.resolve()]
    if "raw_cache" in plan:
        protected.append(Path(plan["raw_cache"]).resolve().parent)
    protected.extend(Path(p).resolve() for p in plan["input_manifest"])
    for path in protected:
        if resolved == path or resolved in path.parents or path in resolved.parents:
            raise ValueError(f"adapter output overlaps protected input {path}")


def run(plan_path: Path, output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    with deadline(preparation.PRESERVATION_CONFIG["prepare_max_seconds"]):
        plan = preparation.validate_plan(plan_path, reconstruct=True)
    if plan["schema_version"] == "pferi.correspondence_preservation_plan.1":
        return run_preservation(plan_path, output, plan)
    if plan["schema_version"] == "pferi.correspondence_backbone_plan.1":
        return run_backbone(plan_path, output, plan)
    fresh_output(output, plan_path, plan)
    output.mkdir(parents=True, exist_ok=False)
    receipt = {**preparation.provenance(plan), "schema_version": "pferi.correspondence_learning_run.1", "status": "RUNNING",
               "plan_sha256": sha256_file(plan_path), "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "fit_completed_count": 0, "artifacts_sha256": {}, "stage": "baseline"}
    _atomic_write_json(receipt, output / "run.json")
    try:
        overhead_started = time.monotonic()
        with deadline(plan["config"]["report_max_seconds"]):
            from pferi.risk_training import _numerical_runtime
            receipt["runtime"] = _numerical_runtime(configure=True)
            features = training.load_tokens(plan)
            baseline = training.evaluate(None, features, plan["pairs"])
            preparation.write_json(output / "baseline.json", {"rows": baseline})
            del features, baseline
            gc.collect()
        overhead_elapsed = time.monotonic() - overhead_started
        receipt["baseline_resources"] = training.check_resources(output, plan["config"])
        receipt["artifacts_sha256"]["baseline.json"] = sha256_file(output / "baseline.json")
        for seed in plan["config"]["seeds"]:
            for arm in plan["config"]["arms"]:
                sub = output / f"{arm}_{seed}"
                receipt.update(stage="fit", arm=arm, seed=seed)
                _atomic_write_json(receipt, output / "run.json")
                print(json.dumps({"stage": "fit_start", "arm": arm, "seed": seed}), flush=True)
                child_started = time.monotonic()
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "_fit", "--plan", str(plan_path),
                                "--output", str(sub), "--arm", arm, "--seed", str(seed),
                                "--plan-sha", receipt["plan_sha256"]],
                               check=True, timeout=plan["config"]["fit_max_seconds"])
                receipt.setdefault("fit_wall_seconds", {})[sub.name] = time.monotonic()-child_started
                for name in ("fit.json", "predictions.json", "model.safetensors"):
                    receipt["artifacts_sha256"][f"{sub.name}/{name}"] = sha256_file(sub / name)
                receipt["fit_completed_count"] += 1
                _atomic_write_json(receipt, output / "run.json")
        receipt.update(status="COMPLETED", stage="report", completed_at_utc=datetime.now(timezone.utc).isoformat())
        _atomic_write_json(receipt, output / "run.json")
        remaining = plan["config"]["report_max_seconds"] - overhead_elapsed
        if remaining <= 0:
            raise TimeoutError("baseline exhausted the shared baseline/report budget")
        with deadline(remaining):
            result = training.report(plan_path, output)
            preparation.write_json(output / "report.json", result)
        return result
    except Exception as error:
        receipt.update(status="INCOMPLETE", error={"type": type(error).__name__, "detail": str(error)},
                       failed_at_utc=datetime.now(timezone.utc).isoformat())
        if receipt["stage"] == "fit":
            progress = output / f"{receipt['arm']}_{receipt['seed']}" / "progress.json"
            if progress.is_file():
                receipt["last_fit_progress"] = json.loads(progress.read_bytes())
                receipt["update_observation"] = "LAST_DURABLE_EPOCH_LOWER_BOUND"
        _atomic_write_json(receipt, output / "run.json")
        raise


def _record_fit_artifacts(receipt: dict, output: Path, sub: Path, names: tuple[str, ...]) -> None:
    for name in names:
        receipt["artifacts_sha256"][(sub / name).relative_to(output).as_posix()] = sha256_file(sub / name)


def run_preservation(plan_path: Path, output: Path, plan: dict) -> dict:
    config = plan["config"]
    fresh_output(output, plan_path, plan)
    output.mkdir(parents=True, exist_ok=False)
    plan_sha = sha256_file(plan_path)
    receipt = {**preparation.provenance(plan),
               "schema_version": "pferi.correspondence_preservation_run.1", "condition": "preservation",
               "status": "RUNNING", "plan_sha256": plan_sha,
               "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "selection_fit_completed_count": 0, "final_fit_completed_count": 0,
               "fit_completed_count": 0, "artifacts_sha256": {}, "stage": "selection"}
    _atomic_write_json(receipt, output / "run.json")
    current_sub = None
    try:
        jobs = []
        for arm in config["arms"]:
            for coefficient in config["coefficients"]:
                for fold in plan["folds"]:
                    current_sub = training._selection_fit_path(output, arm, coefficient, fold["fold"])
                    receipt.update(stage="selection_fit", arm=arm, coefficient=coefficient, fold=fold["fold"])
                    _atomic_write_json(receipt, output / "run.json")
                    command = [sys.executable, str(Path(__file__).resolve()), "_fit",
                               "--condition", "preservation", "--phase", "selection",
                               "--plan", str(plan_path), "--output", str(current_sub), "--arm", arm,
                               "--seed", str(config["selection_seed"]), "--fold", str(fold["fold"]),
                               "--coefficient", str(coefficient), "--plan-sha", plan_sha]
                    subprocess.run(command, check=True, timeout=config["selection_fit_max_seconds"])
                    record = training._selection_fit_record(plan, plan_sha, output, arm, coefficient, fold)
                    jobs.append(record)
                    _record_fit_artifacts(receipt, output, current_sub,
                                          ("fit.json", "validation.json", "model.safetensors", "progress.json"))
                    receipt["selection_fit_completed_count"] += 1
                    receipt["fit_completed_count"] += 1
                    receipt["selection_progress"] = [
                        {"arm": item["arm"], "coefficient": item["coefficient"], "fold": item["fold"],
                         "fit_path": item["fit_path"], "fit_sha256": item["fit_sha256"],
                         "status": item["fit"]["status"]} for item in jobs]
                    if record["fit"]["status"] != "COMPLETED":
                        receipt.update(status="INCONCLUSIVE", stage="selection",
                                       selection_status="INCONCLUSIVE",
                                       reason="OPTIMIZATION_NOT_ESTABLISHED",
                                       completed_at_utc=datetime.now(timezone.utc).isoformat())
                        _atomic_write_json(receipt, output / "run.json")
                        with deadline(config["report_max_seconds"]):
                            report = training.report(plan_path, output)
                            preparation.write_json(output / "report.json", report)
                            return report
                    _atomic_write_json(receipt, output / "run.json")

        selection = training._selection_payload(plan, plan_sha, jobs)
        if selection["status"] != "COMPLETED":
            receipt.update(status="INCONCLUSIVE", stage="selection", selection_status="INCONCLUSIVE",
                           reason="SELECTION_SCORE_UNAVAILABLE",
                           completed_at_utc=datetime.now(timezone.utc).isoformat())
            _atomic_write_json(receipt, output / "run.json")
            with deadline(config["report_max_seconds"]):
                report = training.report(plan_path, output)
                preparation.write_json(output / "report.json", report)
                return report
        preparation.write_json(output / "selection.json", selection)
        receipt["artifacts_sha256"]["selection.json"] = sha256_file(output / "selection.json")
        if selection["decision"]["status"] == "NO_SELECTED_PRESERVATION":
            receipt.update(status="NO_SELECTED_PRESERVATION", stage="selection_closed",
                           completed_at_utc=datetime.now(timezone.utc).isoformat())
            _atomic_write_json(receipt, output / "run.json")
            with deadline(config["report_max_seconds"]):
                report = training.report(plan_path, output)
                preparation.write_json(output / "report.json", report)
                return report

        selection_sha = sha256_file(output / "selection.json")
        for arm in config["arms"]:
            coefficient = selection["selected"][arm]
            for seed in config["seeds"]:
                current_sub = output / "refit" / f"{arm}_{seed}"
                receipt.update(stage="refit", arm=arm, seed=seed, coefficient=coefficient)
                _atomic_write_json(receipt, output / "run.json")
                command = [sys.executable, str(Path(__file__).resolve()), "_fit",
                           "--condition", "preservation", "--phase", "final",
                           "--plan", str(plan_path), "--output", str(current_sub), "--arm", arm,
                           "--seed", str(seed), "--coefficient", str(coefficient),
                           "--selection-sha", selection_sha, "--plan-sha", plan_sha]
                subprocess.run(command, check=True, timeout=config["final_fit_max_seconds"])
                _record_fit_artifacts(receipt, output, current_sub,
                                      ("fit.json", "predictions.json", "model.safetensors", "progress.json"))
                receipt["final_fit_completed_count"] += 1
                receipt["fit_completed_count"] += 1
                fit = json.loads((current_sub / "fit.json").read_bytes())
                if fit["status"] != "COMPLETED":
                    receipt.update(status="INCONCLUSIVE", stage="refit",
                                   reason="OPTIMIZATION_NOT_ESTABLISHED",
                                   completed_at_utc=datetime.now(timezone.utc).isoformat())
                    _atomic_write_json(receipt, output / "run.json")
                    with deadline(config["report_max_seconds"]):
                        report = training.report(plan_path, output)
                        preparation.write_json(output / "report.json", report)
                        return report
                if arm == "linear" and coefficient == 0:
                    frozen = Path(plan["original_run_folder"]) / f"linear_{seed}" / "predictions.json"
                    current = json.loads((current_sub / "predictions.json").read_bytes())
                    if current != json.loads(frozen.read_bytes()):
                        raise ValueError("zero-coefficient final linear predictions differ from the frozen fit")
                _atomic_write_json(receipt, output / "run.json")

        current_sub = None
        receipt.update(stage="baseline_diagnostics")
        _atomic_write_json(receipt, output / "run.json")
        overhead_started = time.monotonic()
        with deadline(config["report_max_seconds"]):
            from pferi.risk_training import _numerical_runtime
            receipt["runtime"] = _numerical_runtime(configure=True)
            features = training.load_tokens(plan)
            raw = training.evaluate(None, features, plan["pairs"])
            preparation.write_json(output / "baseline.json", {"rows": raw})
            _record_fit_artifacts(receipt, output, output, ("baseline.json",))
            frozen_folder = Path(plan["original_run_folder"])
            frozen_raw = json.loads((frozen_folder / "baseline.json").read_bytes())["rows"]
            if raw != frozen_raw:
                raise ValueError("raw baseline differs from the frozen original predictions")
            fit_pairs = [pair for pair in plan["pairs"] if pair["role"] == "FIT"]
            diagnostic_seeds = {}
            for seed in config["seeds"]:
                selected_metrics, unregularized_metrics = {}, {}
                for arm in config["arms"]:
                    selected_fit = json.loads((output / "refit" / f"{arm}_{seed}" / "fit.json").read_bytes())
                    selected_metrics[arm] = selected_fit["fit_teacher_response"]
                    frozen_sub = frozen_folder / f"{arm}_{seed}"
                    frozen_fit = json.loads((frozen_sub / "fit.json").read_bytes())
                    frozen_model = training.load_adapter(frozen_sub / "model.safetensors",
                                                         frozen_fit["checkpoint_metadata"])
                    unregularized_metrics[arm] = training.teacher_response_metrics(
                        frozen_model, features, fit_pairs, config)
                entropy_by_source = {
                    source: next(iter({item["by_source"][source]["teacher_entropy"]
                                       for item in [*selected_metrics.values(),
                                                    *unregularized_metrics.values()]}))
                    for source in training.SUPPORTED_SOURCES
                }
                if any(len({item["by_source"][source]["teacher_entropy"]
                            for item in [*selected_metrics.values(), *unregularized_metrics.values()]}) != 1
                       for source in training.SUPPORTED_SOURCES):
                    raise ValueError("fixed teacher entropy differs across checkpoints")
                diagnostic_seeds[str(seed)] = {"fixed_teacher_entropy_by_source": entropy_by_source,
                                               "selected": selected_metrics,
                                               "unregularized": unregularized_metrics}
            del features
            gc.collect()
            diagnostics = {"schema_version": "pferi.correspondence_preservation_diagnostics.1",
                           "plan_sha256": plan_sha, "selection_sha256": selection_sha,
                           "seeds": diagnostic_seeds,
                           "interpretation": "Teacher-response CE and entropy diagnose preservation only."}
            preparation.write_json(output / "diagnostics.json", diagnostics)
            _record_fit_artifacts(receipt, output, output, ("diagnostics.json",))
            receipt.update(status="COMPLETED", stage="report",
                           completed_at_utc=datetime.now(timezone.utc).isoformat(),
                           baseline_resources=training.check_resources(output, config),
                           report_overhead_seconds=time.monotonic() - overhead_started)
            _atomic_write_json(receipt, output / "run.json")
            report = training.report(plan_path, output)
            preparation.write_json(output / "report.json", report)
            return report
    except Exception as error:
        receipt.update(status="INCOMPLETE",
                       error={"type": type(error).__name__, "detail": str(error)},
                       failed_at_utc=datetime.now(timezone.utc).isoformat())
        if current_sub is not None:
            progress = current_sub / "progress.json"
            if progress.is_file():
                receipt["last_fit_progress"] = json.loads(progress.read_bytes())
                receipt["update_observation"] = "LAST_DURABLE_EPOCH_LOWER_BOUND"
            for name in ("fit.json", "validation.json", "predictions.json", "model.safetensors",
                         "failure.json", "progress.json"):
                if (current_sub / name).is_file():
                    _record_fit_artifacts(receipt, output, current_sub, (name,))
        _atomic_write_json(receipt, output / "run.json")
        raise


BACKBONE_FIT_FILES = ("fit.json", "validation.json", "predictions.json", "model.safetensors", "progress.json")


def run_backbone(plan_path: Path, output: Path, plan: dict) -> dict:
    config = plan["config"]
    fresh_output(output, plan_path, plan)
    output.mkdir(parents=True, exist_ok=False)
    plan_sha = sha256_file(plan_path)
    seed = config["seeds"][0]
    cache = output / "cache"
    receipt = {**preparation.provenance(plan),
               "schema_version": "pferi.correspondence_backbone_run.1", "condition": "backbone",
               "status": "RUNNING", "plan_sha256": plan_sha, "model_spec": plan["model_spec"],
               "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "cache_completed": False, "fit_completed_count": 0, "artifacts_sha256": {}, "stage": "cache"}
    _atomic_write_json(receipt, output / "run.json")
    current = None
    try:
        current = cache
        command = [sys.executable, str(Path(__file__).resolve()), "_cache",
                   "--plan", str(plan_path), "--output", str(cache), "--plan-sha", plan_sha]
        subprocess.run(command, check=True, timeout=config["cache_max_seconds"])
        current = None
        receipt["cache_completed"] = True
        _record_fit_artifacts(receipt, output, cache, ("cache.json", "features.npz", "progress.json"))
        training.check_resources(output, config)
        _atomic_write_json(receipt, output / "run.json")

        from pferi.risk_training import _numerical_runtime
        overhead_started = time.monotonic()
        receipt.update(stage="baseline")
        _atomic_write_json(receipt, output / "run.json")
        with deadline(config["report_max_seconds"]):
            receipt["runtime"] = _numerical_runtime(configure=True)
            rows, _cross_entropy = training.backbone_raw_baseline(plan, cache, plan_sha)
            preparation.write_json(output / "baseline.json", {
                "schema_version": "pferi.correspondence_backbone_baseline.1",
                "plan_sha256": plan_sha, "rows": rows})
        overhead_elapsed = time.monotonic() - overhead_started
        _record_fit_artifacts(receipt, output, output, ("baseline.json",))
        training.check_resources(output, config)
        _atomic_write_json(receipt, output / "run.json")

        for record in plan["folds"]:
            for arm in config["arms"]:
                sub = output / f"fold_{record['fold']}" / arm
                current = sub
                receipt.update(stage="fit", fold=record["fold"], arm=arm, seed=seed)
                _atomic_write_json(receipt, output / "run.json")
                command = [sys.executable, str(Path(__file__).resolve()), "_fit",
                           "--condition", "backbone", "--phase", "backbone",
                           "--plan", str(plan_path), "--output", str(sub), "--arm", arm,
                           "--seed", str(seed), "--fold", str(record["fold"]),
                           "--cache-folder", str(cache), "--plan-sha", plan_sha]
                subprocess.run(command, check=True, timeout=config["fit_max_seconds_by_arm"][arm])
                current = None
                _record_fit_artifacts(receipt, output, sub, BACKBONE_FIT_FILES)
                receipt["fit_completed_count"] += 1
                training.check_resources(output, config)
                _atomic_write_json(receipt, output / "run.json")

        receipt.update(status="COMPLETED", stage="report", completed_at_utc=datetime.now(timezone.utc).isoformat())
        _atomic_write_json(receipt, output / "run.json")
        remaining = config["report_max_seconds"] - overhead_elapsed
        if remaining <= 0:
            raise TimeoutError("baseline exhausted the shared baseline/report budget")
        with deadline(remaining):
            result = training.report(plan_path, output)
            preparation.write_json(output / "report.json", result)
        return result
    except Exception as error:
        failure = {"type": type(error).__name__, "detail": str(error)}
        if receipt["status"] == "COMPLETED":
            # Every child finished; only the model-free report failed and can be regenerated by `report`.
            receipt.update(report_status="INCOMPLETE", report_error=failure,
                           report_failed_at_utc=datetime.now(timezone.utc).isoformat())
            _atomic_write_json(receipt, output / "run.json")
            raise
        receipt.update(status="INCOMPLETE", failed_stage=receipt["stage"], error=failure,
                       failed_at_utc=datetime.now(timezone.utc).isoformat())
        if current is not None:
            progress = current / "progress.json"
            if progress.is_file():
                receipt["last_durable_progress"] = json.loads(progress.read_bytes())
                receipt["progress_observation"] = "LAST_DURABLE_PROGRESS_LOWER_BOUND"
            if (current / "failure.json").is_file():
                _record_fit_artifacts(receipt, output, current, ("failure.json",))
        _atomic_write_json(receipt, output / "run.json")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "report", "capacity", "_fit", "_cache"),
                        metavar="{prepare,run,report,capacity}")
    parser.add_argument("--condition", choices=("original", "preservation", "backbone"), default="original")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=(*preparation.CONFIG["arms"], "backbone"), help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--plan-sha", help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("original", "selection", "final", "backbone"), default="original",
                        help=argparse.SUPPRESS)
    parser.add_argument("--fold", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--coefficient", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--selection-sha", help=argparse.SUPPRESS)
    parser.add_argument("--cache-folder", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    args.plan = args.plan or (preparation.PRESERVATION_PLAN if args.condition == "preservation"
                              else preparation.BACKBONE_PLAN if args.condition == "backbone"
                              else preparation.PLAN)
    args.output = args.output or (
        ROOT / "outputs/m2/correspondence_learning/backbone/capacity.json" if args.stage == "capacity"
        else preparation.PRESERVATION_PLAN.parent / "run" if args.condition == "preservation"
        else preparation.BACKBONE_PLAN.parent / "run" if args.condition == "backbone"
        else ROOT / "outputs/m2/correspondence_learning/run")
    config = (preparation.PRESERVATION_CONFIG if args.condition == "preservation"
              else preparation.BACKBONE_CONFIG if args.condition == "backbone" else preparation.CONFIG)
    args.plan, args.output = args.plan.absolute(), args.output.absolute()
    if args.stage == "capacity":
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        with deadline(120):
            result = preparation.prepare_backbone_capacity()
            preparation.write_json(args.output, result)
        summary = {k: result[k] for k in ("status", "frame_images", "frame_groups",
                                         "crop_train_name_images", "crop_train_name_groups")}
        summary["capacity_path"] = str(args.output)
    elif args.stage == "prepare":
        if args.plan.exists() or args.plan.is_symlink():
            raise FileExistsError(f"refusing to overwrite {args.plan}")
        with deadline(config["prepare_max_seconds"]):
            result = preparation.prepare_payload(args.condition)
            preparation.write_json(args.plan, result)
        summary = {k: result[k] for k in ("status", "pair_counts", "conflicting_train_query_count")}
        summary["plan_path"] = str(args.plan)
    elif args.stage == "_cache":
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        try:
            result = training.cache_backbone_features(args.plan, args.output, args.plan_sha)
        except Exception as error:
            if args.output.is_dir():
                preparation.write_json(args.output / "failure.json", {
                    "status": "INCOMPLETE", "type": type(error).__name__, "detail": str(error),
                    "traceback": traceback.format_exc()})
            raise
        summary = {"image_count": len(result["image_ids"]), "elapsed_seconds": result["elapsed_seconds"],
                   "cache_folder": str(args.output)}
    elif args.stage == "_fit":
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        try:
            result = training.fit(args.plan, args.output, args.arm, args.seed, args.plan_sha,
                                  phase=args.phase, fold=args.fold, coefficient=args.coefficient,
                                  selection_sha256=args.selection_sha, cache_folder=args.cache_folder)
        except Exception as error:
            if args.output.is_dir():
                preparation.write_json(args.output / "failure.json", {
                    "status": "INCOMPLETE", "type": type(error).__name__, "detail": str(error),
                    "traceback": traceback.format_exc()})
            raise
        summary = {k: result[k] for k in ("status", "arm", "seed", "updates", "elapsed_seconds")}
    else:
        if args.stage == "run":
            result = run(args.plan, args.output)
        else:
            raw_plan = json.loads(args.plan.read_bytes())
            if (args.condition == "original" and raw_plan.get("schema_version")
                    == "pferi.correspondence_learning_plan.1" and not raw_plan.get("synthetic_fixture")):
                _result, completed = training.replay_original_report(args.plan, args.output)
                print(completed.stdout, end="", flush=True)
                return
            if (raw_plan.get("schema_version") == "pferi.correspondence_preservation_plan.1"
                    and not raw_plan.get("synthetic_fixture")):
                from pferi.correspondence_archive import PRESERVATION_PLAN_SHA256
                if sha256_file(args.plan) == PRESERVATION_PLAN_SHA256:
                    _result, completed = training.replay_preservation_report(args.plan, args.output)
                    print(completed.stdout, end="", flush=True)
                    return
            with deadline(config["report_max_seconds"]):
                result = training.report(args.plan, args.output)
            saved = args.output / "report.json"
            if saved.exists():
                if json.loads(saved.read_bytes()) != result:
                    raise ValueError("saved adapter report differs from its replay")
            else:
                preparation.write_json(saved, result)
        keys = (("status", "reason", "fit_completed_count", "synthetic_fixture")
                if result.get("schema_version") == "pferi.correspondence_backbone_report.1"
                else ("status", "fit_completed_count", "producer_kind", "synthetic_fixture"))
        summary = {k: result[k] for k in keys}
        summary["report_path"] = str(args.output / "report.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
