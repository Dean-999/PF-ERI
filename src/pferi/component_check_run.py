"""Bounded, FIT-only component compatibility check; never an evidence evaluation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from pferi.data.core import sha256_file, source_path
from pferi.data.feature_cache import _safe_cache_file
from pferi.io import _atomic_write_json
from pferi.risk_preparation import _canonical_hash, _git_commit, _root, _timestamp


VERSION = "pferi.component_check.1"
CONFIG = {
    "crop_count": 6, "translation_xy": [8, 8], "device": "cpu",
    "top_k": 4096, "detection_threshold": 0.05,
    "min_cossim": 0.82, "ratio_threshold": 0.95,
    "backend_seconds": 600, "overall_seconds": 1800,
    "rss_limit_bytes": 4 * 1024**3, "output_limit_bytes": 512 * 1024**2,
    "semantic_evaluation": False, "training_admitted": False,
}
ASSET_NAMES = ("xfeat_checkpoint", "animalpose_config", "animalpose_checkpoint")
PACKAGES = ("torch", "tqdm", "mmpose", "mmcv", "mmengine")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _binding(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256_file(path)}


def _implementations():
    root = _root()
    paths = [root / name for name in (
        "src/pferi/component_check.py", "src/pferi/component_check_run.py",
        "src/pferi/local_matching.py", "src/pferi/pose.py",
        "src/pferi/data/core.py", "src/pferi/data/feature_cache.py",
        "src/pferi/risk_preparation.py", "src/pferi/io.py",
        "scripts/check_components.py",
    )]
    for directory in ("xfeat", "kornia_matching"):
        paths.extend(p for p in (root / "src/pferi/_vendor" / directory).rglob("*")
                     if p.is_file() and (p.suffix in (".py", ".json") or p.name == "LICENSE"))
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(paths)}


def _metadata(stage, manifest):
    return {
        "schema_version": VERSION, "pipeline_version": VERSION, "stage": stage,
        "generated_at": _timestamp(), "git_commit": _git_commit(_root()),
        "config": CONFIG, "config_sha256": _canonical_hash(CONFIG),
        "input_manifest": manifest, "input_manifest_sha256": _canonical_hash(manifest),
        "implementation_sha256": _implementations(),
        "scientific_benefit": "NOT_EVALUATED",
    }


def _fresh_output(output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"component output already exists: {output}")
    allowed = (_root() / "outputs/m2/component_check").resolve()
    if not output.resolve().is_relative_to(allowed):
        raise ValueError(f"component output must be below {allowed}")
    output.mkdir(parents=True, exist_ok=False)
    return output


def prepare_component_check(output, *, nomination=None, scores=None):
    """Reuse bound native FIT pixels; no model, new role, or annotation is created."""
    import numpy as np
    from PIL import Image

    from pferi.component_check import translate_crop

    root = _root()
    nomination = Path(nomination or root / "outputs/m2/risk_preparation/nomination/selection.json")
    scores = Path(scores or root / "outputs/m2/risk_preparation/scores").resolve(strict=True)
    selection, source_plan = _read(nomination), _read(scores / "plan.json")
    saved_run, metadata = _read(scores / "run.json"), _read(scores / "image_metadata.json")
    if saved_run["stage"] != "extract" or saved_run["status"] != "COMPLETED":
        raise ValueError("component inputs require the completed native score extraction")
    if selection["group_roles"] != source_plan["group_roles"]:
        raise ValueError("nomination and saved native inputs have different role allocations")
    fields = ("pair_id", "image_a", "image_b", "weight")
    if ([tuple(p[k] for k in fields) for p in selection["pairs"]]
            != [tuple(p[k] for k in fields) for p in source_plan["pairs"]]):
        raise ValueError("nomination differs from saved native endpoint pairs")
    for name in ("plan.json", "image_metadata.json"):
        if sha256_file(scores / name) != saved_run["artifacts_sha256"][name]:
            raise ValueError(f"saved native metadata changed: {name}")
    by_id = {item["image_id"]: item for item in metadata["images"]}
    if len(by_id) != len(metadata["images"]):
        raise ValueError("native metadata contains duplicate image IDs")
    endpoints = sorted({p[k] for p in selection["pairs"] for k in ("image_a", "image_b")})
    selected, groups, excluded = [], set(), []
    for image_id in endpoints:
        image = source_plan["images"][image_id]
        group = image["group_id"]
        if source_plan["group_roles"][group] != "FIT":
            continue
        if image["role"] != "FIT":
            raise ValueError("image and group roles disagree")
        if group in groups:
            continue
        item = by_id[image_id]
        if min(item["crop_size"]) < 32:
            excluded.append({"image_id": image_id, "reason": "CROP_SMALLER_THAN_32"})
            continue
        raw = Path(source_plan["image_root"]) / source_path(image["source_path"])
        if not raw.is_file() or not (scores / item["crop_artifact"]).is_file():
            excluded.append({"image_id": image_id, "reason": "NATIVE_PIXELS_UNAVAILABLE"})
            continue
        crop_path = _safe_cache_file(scores, item["crop_artifact"], "component crop")
        expected = item["crop_artifact_sha256"]
        if (saved_run["artifacts_sha256"][item["crop_artifact"]] != expected
                or sha256_file(crop_path) != expected):
            raise ValueError(f"bound native crop changed: {image_id}")
        binding = item["source_binding"]
        mask_hash = hashlib.sha256(image["mask_text"].encode("utf-8")).hexdigest()
        if (sha256_file(raw) != image["source_image_sha256"]
                or binding["source_image_sha256"] != image["source_image_sha256"]
                or binding["source_mask_rle_sha256"] != mask_hash
                or image["mask_sha256"] != mask_hash):
            raise ValueError(f"native source binding changed: {image_id}")
        selected.append((image_id, group, item, crop_path, raw))
        groups.add(group)
        if len(selected) == CONFIG["crop_count"]:
            break
    if len(selected) != CONFIG["crop_count"]:
        raise ValueError(f"FIT capacity shortfall: {len(selected)} of six eligible groups")
    folder = _fresh_output(output)
    manifest = {name: _binding(path) for name, path in (
        ("nomination", nomination), ("native_plan", scores / "plan.json"),
        ("native_run", scores / "run.json"), ("native_metadata", scores / "image_metadata.json"),
    )}
    images = []
    for index, (image_id, group, item, crop_path, raw) in enumerate(selected):
        with Image.open(crop_path) as opened:
            if opened.mode != "RGB":
                raise ValueError("bound native crop must already be RGB")
            crop = opened.copy()
        pixels = np.asarray(crop)
        binding = item["source_binding"]
        bbox = binding["bbox_xyxy_exclusive"]
        if (list(crop.size) != item["crop_size"]
                or list(crop.size) != [bbox[2] - bbox[0], bbox[3] - bbox[1]]
                or hashlib.sha256(pixels.tobytes()).hexdigest() != binding["crop_rgb_sha256"]):
            raise ValueError(f"native crop pixel/frame binding changed: {image_id}")
        shifted, valid = translate_crop(crop)
        shift_path, mask_path = folder / f"translated_{index:02d}.png", folder / f"valid_{index:02d}.png"
        shifted.save(shift_path)
        Image.fromarray(valid.astype(np.uint8) * 255).save(mask_path)
        manifest.update({
            f"original:{index}": _binding(crop_path), f"source:{index}": _binding(raw),
            f"translated:{index}": _binding(shift_path), f"valid_mask:{index}": _binding(mask_path),
        })
        images.append({
            "image_id": image_id, "group_id": group, "role": "FIT",
            "original": str(crop_path), "translated": str(shift_path),
            "valid_mask": str(mask_path), "native_size": list(crop.size),
            "source_binding": binding,
        })
    plan = {**_metadata("prepare", manifest), "status": "PREPARED",
            "images": images, "selection_exclusions": excluded,
            "input_condition": "BOUND_NATIVE_MASK_RECTANGLE_RGB_AND_GENERATED_TRANSLATION"}
    _atomic_write_json(plan, folder / "plan.json")
    return plan


def _load_plan(folder):
    plan = _read(Path(folder) / "plan.json")
    if (plan["schema_version"] != VERSION or plan["status"] != "PREPARED"
            or plan["config"] != CONFIG or plan["config_sha256"] != _canonical_hash(CONFIG)
            or plan["implementation_sha256"] != _implementations()
            or plan["input_manifest_sha256"] != _canonical_hash(plan["input_manifest"])):
        raise ValueError("component plan, config or implementation changed")
    for name, binding in plan["input_manifest"].items():
        if _binding(binding["path"]) != binding:
            raise ValueError(f"component input changed: {name}")
    return plan


def component_preflight(assets=None):
    """Inspect installed distributions and declared local assets without importing models."""
    problems, packages, manifest = [], {}, {}
    distributions_by_module = importlib.metadata.packages_distributions()
    for name in PACKAGES:
        present = importlib.util.find_spec(name) is not None
        version = None
        if present:
            distributions = distributions_by_module.get(name, [])
            version = {d: importlib.metadata.version(d) for d in distributions}
        else:
            problems.append(f"missing Python module: {name}")
        packages[name] = {"present": present, "distribution_versions": version}
    if assets is None:
        problems.append("missing asset manifest: local checkpoint/config paths and provenance required")
    else:
        assets = Path(assets).resolve(strict=True)
        declarations = _read(assets)
        if set(declarations) != set(ASSET_NAMES):
            raise ValueError(f"asset manifest requires exactly {ASSET_NAMES}")
        manifest["asset_manifest"] = _binding(assets)
        for name in ASSET_NAMES:
            entry = declarations[name]
            for key in ("path", "sha256", "source_url", "revision", "license"):
                if not isinstance(entry.get(key), str) or not entry[key].strip():
                    raise ValueError(f"asset {name} requires a nonempty {key}")
            path = (assets.parent / entry["path"]).resolve()
            if not path.is_file():
                problems.append(f"missing local asset: {name}: {path}")
                continue
            actual = _binding(path)
            if actual["sha256"] != entry["sha256"]:
                raise ValueError(f"asset hash differs from declaration: {name}")
            manifest[name] = actual
    device = "NOT_CHECKED"
    if not problems:
        import torch

        device = "CUDA" if torch.cuda.is_available() else "CPU"
        if device != "CPU":
            problems.append("XFeat automatic device is CUDA; this condition requires CPU")
    return {**_metadata("preflight", manifest),
            "status": "BLOCKED" if problems else "STATIC_READY_RUNTIME_UNVERIFIED",
            "packages": packages, "problems": problems, "input_manifest": manifest,
            "python_version": sys.version, "python_executable": sys.executable,
            "xfeat_automatic_device": device,
            "runtime_compatibility": "NOT_EXECUTED", "model_calls": 0}


def _folder_bytes(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file())


def _group_rss_bytes(pid):
    result = subprocess.run(["ps", "-axo", "pid=,pgid=,rss="], capture_output=True,
                            text=True, check=True, timeout=2)
    rows = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
    return 1024 * sum(rss for process, group, rss in rows if group == pid or process == os.getpid())


def _bounded_process(command, folder, seconds, *, rss_limit=None, output_limit=None):
    """Interrupt the process group on observed limits; retain stdout/stderr and first failure."""
    rss_limit = CONFIG["rss_limit_bytes"] if rss_limit is None else rss_limit
    output_limit = CONFIG["output_limit_bytes"] if output_limit is None else output_limit
    start, peak = time.monotonic(), 0
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[name] = "1"
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (Path(folder) / "stdout.log").open("xb") as stdout, (Path(folder) / "stderr.log").open("xb") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                                   start_new_session=True, env=environment)
        try:
            while process.poll() is None:
                if time.monotonic() - start >= seconds:
                    raise TimeoutError(f"component worker exceeded {seconds:.3f} seconds")
                peak = max(peak, _group_rss_bytes(process.pid))
                if peak > rss_limit:
                    raise MemoryError("component process-group plus supervisor RSS exceeded limit")
                if _folder_bytes(Path(folder).parent) > output_limit:
                    raise OSError("component output exceeded byte limit")
                time.sleep(0.1)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    if process.returncode:
        raise RuntimeError(f"component worker exited {process.returncode}; see {folder}/stderr.log")
    elapsed = time.monotonic() - start
    if elapsed > seconds:
        raise TimeoutError(f"component worker completion observed after {seconds:.3f} seconds")
    if _folder_bytes(Path(folder).parent) > output_limit:
        raise OSError("component output exceeded byte limit")
    return {"elapsed_seconds": elapsed,
            "observed_group_plus_supervisor_peak_rss_bytes": peak,
            "monitor_interval_seconds": 0.1}


def _pack(record, arrays, prefix):
    import numpy as np

    metadata = {}
    for name, value in record.items():
        if isinstance(value, np.ndarray):
            key = f"{prefix}_{name}"
            arrays[key] = value
            metadata[name] = {"array_key": key}
        else:
            metadata[name] = value
    return metadata


def _unpack(record, arrays):
    return {name: arrays[value["array_key"]] if isinstance(value, dict) and "array_key" in value
            else value for name, value in record.items()}


def component_worker(plan_folder, assets_path, backend, output):
    """User-local only: one load and twelve extraction calls, followed by six comparisons."""
    receipt = _read(Path(output).parent / "run.json")
    if (receipt["status"] != "RUNNING" or receipt["active_backend"] != backend
            or os.getppid() != receipt["supervisor_pid"]):
        raise ValueError("component worker requires its active parent supervisor")
    expected = Path(receipt["output_directory"]) / backend
    if Path(output).resolve() != expected.resolve() or any(
            (Path(output) / name).exists() for name in ("arrays.npz", "raw.json")):
        raise ValueError("component worker requires its fresh supervised backend directory")
    import resource
    import numpy as np
    import torch
    from PIL import Image

    from pferi import local_matching, pose

    plan = _load_plan(plan_folder)
    if _binding(assets_path) != receipt["input_manifest"]["asset_manifest"]:
        raise ValueError("component asset manifest changed before loading")
    declarations = _read(assets_path)
    paths = {name: (Path(assets_path).resolve().parent / declarations[name]["path"]).resolve()
             for name in ASSET_NAMES}
    for name, path in paths.items():
        if _binding(path) != receipt["input_manifest"][name]:
            raise ValueError(f"component asset changed before loading: {name}")
    if torch.cuda.is_available():
        raise ValueError("CPU-only check requires XFeat automatic device selection to be CPU")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    crops = []
    for item in plan["images"]:
        for field in ("original", "translated"):
            with Image.open(item[field]) as image:
                crops.append(image.copy())
    arrays, raw = {}, {"schema_version": VERSION, "backend": backend, "images": [], "pairs": []}
    started = time.monotonic()
    with torch.inference_mode():
        if backend == "xfeat":
            model = local_matching.load_xfeat(paths["xfeat_checkpoint"], top_k=CONFIG["top_k"],
                                              detection_threshold=CONFIG["detection_threshold"])
            records = local_matching.extract_xfeat_features(model, crops)
            for index in range(6):
                left, right = records[2 * index:2 * index + 2]
                pairs = {
                    "mnn": local_matching.match_xfeat_features(model, left, right,
                                                               min_cossim=CONFIG["min_cossim"]),
                    "smnn": local_matching.match_smnn_xfeat_features(left, right,
                                                                     ratio_threshold=CONFIG["ratio_threshold"]),
                }
                raw["pairs"].append({name: _pack(value, arrays, f"pair_{index}_{name}")
                                     for name, value in pairs.items()})
        elif backend == "animalpose":
            model = pose.load_animalpose(paths["animalpose_config"], paths["animalpose_checkpoint"], device="cpu")
            records = pose.extract_animalpose_keypoints(model, crops)
            raw["effective_config"] = model.cfg.pretty_text
        else:
            raise ValueError("unknown component backend")
    raw["images"] = [_pack(record, arrays, f"image_{index}") for index, record in enumerate(records)]
    raw["model_elapsed_seconds"] = time.monotonic() - started
    raw["runtime"] = {name: importlib.metadata.version(name) for name in
                      ("torch", "numpy", "Pillow")}
    output = Path(output)
    np.savez(output / "arrays.npz", **arrays)
    raw["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    _atomic_write_json(raw, output / "raw.json")


def _diagnostics(folder, backend):
    import numpy as np

    from pferi.component_check import matching_diagnostics, pose_diagnostics

    raw = _read(Path(folder) / "raw.json")
    if raw["backend"] != backend or len(raw["images"]) != 12:
        raise ValueError("component raw output does not match its twelve-input condition")
    with np.load(Path(folder) / "arrays.npz", allow_pickle=False) as arrays:
        images = [_unpack(record, arrays) for record in raw["images"]]
        result = []
        for index in range(6):
            left, right = images[2 * index:2 * index + 2]
            if backend == "xfeat":
                result.append({name: matching_diagnostics(left, _unpack(record, arrays))
                               for name, record in raw["pairs"][index].items()})
            else:
                result.append(pose_diagnostics(left, right))
    return {"diagnostics": result, "raw_peak_rss_bytes": raw["peak_rss_bytes"],
            "interpretation": "CONDITIONAL_TRANSLATION_CONSISTENCY_NOT_ANATOMICAL_ACCURACY"}


def regenerate_component_report(folder):
    folder = Path(folder)
    run = _read(folder / "run.json")
    for name, expected in run["artifacts_sha256"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError(f"saved component output changed: {name}")
    if run["implementation_sha256"] != _implementations():
        raise ValueError("component report implementation changed")
    report = {key: value for key, value in run.items() if key not in ("input_manifest", "implementation_sha256")}
    report["backends"] = {name: _diagnostics(folder / name, name) for name in run["completed_backends"]}
    report["assessment"] = ("EXECUTION_COMPLETED_MEASUREMENT_UNVALIDATED" if run["status"] == "COMPLETED"
                            else "EXECUTION_NOT_COMPLETED")
    report["useful_feature_status"] = "NOT_ESTABLISHED"
    _atomic_write_json(report, folder / "report.json")
    return report


def run_component_check(plan_folder, assets, output):
    started = time.monotonic()
    plan = _load_plan(plan_folder)
    preflight = component_preflight(assets)
    if preflight["status"] == "BLOCKED":
        raise ValueError(f"component preflight blocked: {preflight['problems']}")
    manifest = {"plan": _binding(Path(plan_folder) / "plan.json"), **plan["input_manifest"],
                **preflight["input_manifest"]}
    folder = _fresh_output(output)
    run = {**_metadata("run", manifest), "status": "RUNNING", "preflight": preflight,
           "supervisor_pid": os.getpid(), "output_directory": str(folder),
           "image_ids": [item["image_id"] for item in plan["images"]],
           "completed_backends": [], "artifacts_sha256": {}, "resource_observations": {}}
    _atomic_write_json(run, folder / "run.json")
    try:
        for backend in ("xfeat", "animalpose"):
            remaining = CONFIG["overall_seconds"] - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("component overall ceiling exceeded")
            child = folder / backend
            child.mkdir()
            run["active_backend"] = backend
            _atomic_write_json(run, folder / "run.json")
            command = [sys.executable, str(_root() / "scripts/check_components.py"), "run",
                       "--plan", str(Path(plan_folder).resolve()), "--assets", str(Path(assets).resolve()),
                       "--backend-worker", backend, "--output", str(child)]
            run["resource_observations"][backend] = _bounded_process(
                command, child, min(CONFIG["backend_seconds"], remaining))
            if _read(child / "raw.json")["peak_rss_bytes"] > CONFIG["rss_limit_bytes"]:
                raise MemoryError("component worker recorded an RSS ceiling excursion")
            _diagnostics(child, backend)
            run["completed_backends"].append(backend)
        if time.monotonic() - started > CONFIG["overall_seconds"]:
            raise TimeoutError("component overall ceiling exceeded")
        run["status"] = "COMPLETED"
    except BaseException as error:
        run["status"] = "INCOMPLETE" if isinstance(error, (TimeoutError, KeyboardInterrupt)) else "FAILED"
        run["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        run["elapsed_seconds"] = time.monotonic() - started
        run["artifacts_sha256"] = {str(p.relative_to(folder)): sha256_file(p)
                                   for p in folder.rglob("*") if p.is_file() and p.name not in ("run.json", "report.json")}
        _atomic_write_json(run, folder / "run.json")
        report = regenerate_component_report(folder)
        run["elapsed_seconds"] = time.monotonic() - started
        closing_error = None
        if run["status"] == "COMPLETED":
            if run["elapsed_seconds"] > CONFIG["overall_seconds"]:
                closing_error = TimeoutError("component overall ceiling exceeded during report persistence")
            elif _folder_bytes(folder) > CONFIG["output_limit_bytes"]:
                closing_error = OSError("component output exceeded byte limit during report persistence")
        if closing_error is not None:
            run["status"] = "INCOMPLETE" if isinstance(closing_error, TimeoutError) else "FAILED"
            run["error"] = {"type": type(closing_error).__name__, "message": str(closing_error)}
        _atomic_write_json(run, folder / "run.json")
        if closing_error is not None:
            regenerate_component_report(folder)
            raise closing_error
        report["elapsed_seconds"] = run["elapsed_seconds"]
        _atomic_write_json(report, folder / "report.json")
    return _read(folder / "report.json")
