"""Fit, persist and replay the fixed cached-feature correspondence comparison."""

import hashlib
import importlib.metadata
import json
import math
import resource
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .correspondence_learning import build_adapter, build_patch_backbone_candidate, normalize_descriptors
from .correspondence_objectives import sparse_correspondence_loss
from .correspondence_distillation import symmetric_distillation_loss
from .data import correspondence_training as preparation
from .data.core import sha256_file
from .data.saved_point_comparison import DIRECTIONS, SOURCES, digest
from .saved_fine_grid_scoring import fine_prediction

SUPPORTED_SOURCES = tuple(source for source in SOURCES if source != "foe_bohemia")


def check_resources(folder: Path, config: dict) -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = int(rss if sys.platform == "darwin" else rss * 1024)
    if rss > config["rss_limit_bytes"]:
        raise MemoryError(f"adapter RSS ceiling exceeded: {rss}")
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    if size > config["output_limit_bytes"]:
        raise OSError("adapter output ceiling exceeded")
    return {"observed_peak_process_rss_bytes": rss, "observed_output_bytes": size}


def load_tokens(plan: dict, pairs: list[dict] | None = None) -> dict:
    # NPZ is compressed as one array; only active-pair rows become feature tensors.
    needed = {image for pair in (plan["pairs"] if pairs is None else pairs) for image in pair["image_ids"]}
    with np.load(plan["raw_cache"], allow_pickle=False) as archive:
        ids, values = archive["image_ids"].tolist(), archive["patch_features"]
    if (ids != plan["raw_image_ids"] or len(set(ids)) != len(ids)
            or values.shape != (len(ids), 1024, 384) or values.dtype != np.float32
            or not np.isfinite(values).all() or not needed <= set(ids)):
        raise ValueError("adapter raw token cache axes, dtype or values differ")
    return {image: torch.from_numpy(values[ids.index(image)]).to(dtype=torch.float64)
            for image in sorted(needed)}


def pair_components(model, features: dict, pair: dict, config: dict, *, teacher_entropy: bool = False):
    a, b = pair["image_ids"]
    left = normalize_descriptors(model(features[a]))
    right = normalize_descriptors(model(features[b]))
    source = torch.tensor([pair["tokens"][name][0] for name in config["train_names"]], dtype=torch.long)
    target = torch.tensor([pair["tokens"][name][1] for name in config["train_names"]], dtype=torch.long)
    supervised = sparse_correspondence_loss(left, right, source, target, temperature=config["temperature"])
    weight = config.get("preservation_weight", 0)
    if weight == 0:
        return supervised, None, supervised, None
    teacher_left = normalize_descriptors(features[a])
    teacher_right = normalize_descriptors(features[b])
    teacher_similarity = teacher_left @ teacher_right.T
    preservation = symmetric_distillation_loss(left @ right.T, teacher_similarity,
                                               temperature=config["temperature"])
    entropy = (symmetric_distillation_loss(teacher_similarity, teacher_similarity,
                                          temperature=config["temperature"])
               if teacher_entropy else None)
    return supervised, preservation, supervised + weight * preservation, entropy


def pair_loss(model, features: dict, pair: dict, config: dict):
    return pair_components(model, features, pair, config)[2]


def fit_engine(model, features: dict, pairs: list[dict], config: dict, seed: int,
               progress=None) -> dict:
    """Fit only the explicitly supplied FIT pairs and training landmark names."""
    if not pairs or any(pair["role"] != "FIT" for pair in pairs):
        raise ValueError("adapter fitting requires nonempty FIT-only pairs")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    order_hash = hashlib.sha256()
    updates = 0

    preservation_weight = config.get("preservation_weight", 0)
    preservation_condition = "preservation_weight" in config

    def complete_loss(*, collect_teacher_entropy=False):
        model.eval()
        with torch.no_grad():
            if preservation_weight == 0:
                supervised = math.fsum(float(pair_loss(model, features, pair, config))
                                       for pair in pairs) / len(pairs)
                metrics = {"fit_cross_entropy": supervised}
                if preservation_condition:
                    metrics["fit_joint_objective"] = supervised
            else:
                parts = [pair_components(model, features, pair, config,
                                         teacher_entropy=collect_teacher_entropy) for pair in pairs]
                metrics = {"fit_cross_entropy": math.fsum(float(row[0]) for row in parts) / len(parts),
                           "fit_preservation_cross_entropy": math.fsum(float(row[1]) for row in parts) / len(parts),
                           "fit_joint_objective": math.fsum(float(row[2]) for row in parts) / len(parts)}
                if collect_teacher_entropy:
                    metrics["fit_teacher_entropy"] = math.fsum(float(row[3]) for row in parts) / len(parts)
        if any(not math.isfinite(value) for value in metrics.values()):
            raise ValueError("complete FIT objective is not finite")
        return metrics

    initial = complete_loss(collect_teacher_entropy=preservation_weight > 0)
    curves = [{"epoch": 0, **initial, "updates": updates}]
    if progress:
        progress(curves[-1])
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = torch.randperm(len(pairs), generator=generator).numpy().astype("<i8")
        order_hash.update(order.tobytes())
        for index in order:
            optimizer.zero_grad(set_to_none=True)
            loss = pair_loss(model, features, pairs[int(index)], config)
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in trainable):
                raise ValueError("adapter gradient is missing or nonfinite")
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in trainable):
                raise ValueError("adapter parameter became nonfinite")
            updates += 1
        curves.append({"epoch": epoch, **complete_loss(), "updates": updates})
        if progress:
            progress(curves[-1])
    optimization_metric = "fit_joint_objective" if preservation_condition else "fit_cross_entropy"
    checks = {"supervised_cross_entropy_decreased": curves[-1]["fit_cross_entropy"] < curves[0]["fit_cross_entropy"]}
    if preservation_condition:
        checks["joint_objective_decreased"] = curves[-1]["fit_joint_objective"] < curves[0]["fit_joint_objective"]
    result = {"status": "COMPLETED" if all(checks.values()) else "OPTIMIZATION_NOT_ESTABLISHED",
              "curves": curves, "updates": updates,
              "pair_order_sha256": order_hash.hexdigest(), "train_names": config["train_names"]}
    if preservation_condition:
        result.update(optimization_metric=optimization_metric, optimization_checks=checks)
    return result


def reference_queries(pairs: list[dict]) -> list[dict]:
    queries = []
    for pair in pairs:
        for direction, source, target in ((DIRECTIONS[0], 0, 1), (DIRECTIONS[1], 1, 0)):
            for name in preparation.LANDMARKS:
                queries.append({"pair_id": pair["pair_id"], "role": pair["role"], "source": pair["source"],
                                "direction": direction, "landmark": name, "groups": pair["groups"],
                                "image_ids": [pair["image_ids"][source], pair["image_ids"][target]],
                                "source_token": pair["tokens"][name][source],
                                "reference_cell": pair["reference_cells"][name][target],
                                "reference_xy": pair["reference_xy"][name][target],
                                "target_size": pair["native_sizes"][target],
                                "frozen_baseline_token": pair["baseline_tokens"][direction].get(name)})
    return queries


def evaluate(model, features: dict, pairs: list[dict]) -> list[dict]:
    encoded = {}
    with torch.no_grad():
        for image, raw in features.items():
            # Score in float64; float32 backbone descriptors widen exactly, and the fine-grid contract requires float64.
            values = (raw if model is None else model(raw)).detach().cpu().numpy().astype(np.float64)
            norms = np.linalg.norm(values, axis=1)
            if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError("adapter evaluation descriptors have invalid norms")
            encoded[image] = values / norms[:, None]
    rows = []
    for query in reference_queries(pairs):
        a, b = query["image_ids"]
        token, cell = fine_prediction(encoded[a], encoded[b], query["source_token"])
        if model is None and query["frozen_baseline_token"] is not None and token != query["frozen_baseline_token"]:
            raise ValueError("raw baseline differs from the frozen fine prediction")
        y, x = divmod(token, 32)
        xy = [(x + 0.5) / 32, (y + 0.5) / 32]
        ref, size = query["reference_xy"], query["target_size"]
        error = math.hypot((xy[0]-ref[0])*size[0], (xy[1]-ref[1])*size[1]) / math.hypot(*size)
        rows.append({**query, "target_token": token, "parent_cell": cell,
                     "normalized_xy": xy, "normalized_native_error": error})
    return rows


def save_adapter(model, path: Path, metadata: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(path), metadata={"pferi": json.dumps(metadata, sort_keys=True)})


def load_adapter(path: Path, expected: dict):
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = json.loads(handle.metadata()["pferi"])
    if metadata != expected:
        raise ValueError("adapter checkpoint metadata differs from its receipt")
    model = build_adapter(metadata["arm"], feature_dim=metadata["feature_dim"],
                          bottleneck_dim=metadata["bottleneck_dim"]).double()
    state = load_file(path, device="cpu")
    expected_state = model.state_dict()
    if state.keys() != expected_state.keys() or any(
        v.shape != expected_state[k].shape or v.dtype != expected_state[k].dtype or not torch.isfinite(v).all()
        for k, v in state.items()
    ):
        raise ValueError("adapter checkpoint tensor schema or values differ")
    model.load_state_dict(state, strict=True)
    return model.eval()


def fit(plan_path: Path, folder: Path, arm: str, seed: int, expected_plan_sha: str, *,
        phase: str = "original", fold: int | None = None, coefficient: int | None = None,
        selection_sha256: str | None = None, cache_folder: Path | None = None) -> dict:
    started = time.monotonic()
    if sha256_file(plan_path) != expected_plan_sha:
        raise ValueError("adapter plan changed between parent and fit worker")
    plan = preparation.validate_plan(plan_path)
    if plan["schema_version"] == "pferi.correspondence_backbone_plan.1":
        return _fit_backbone(plan_path, folder, plan, arm, seed, expected_plan_sha,
                             phase=phase, fold=fold, coefficient=coefficient,
                             selection_sha256=selection_sha256, cache_folder=cache_folder,
                             started=started)
    if plan["schema_version"] == "pferi.correspondence_preservation_plan.1":
        return _fit_preservation(plan_path, folder, plan, arm, seed, expected_plan_sha,
                                 phase=phase, fold=fold, coefficient=coefficient,
                                 selection_sha256=selection_sha256, started=started)
    if phase != "original" or fold is not None or coefficient is not None or selection_sha256 is not None:
        raise ValueError("original adapter fits do not accept preservation arguments")
    config = plan["config"]
    if arm not in config["arms"] or seed not in config["seeds"]:
        raise ValueError("adapter arm or seed is outside the frozen condition")
    folder.mkdir(parents=True, exist_ok=False)
    from .risk_training import _numerical_runtime, _runtime_versions
    runtime = _numerical_runtime(configure=True)
    torch.manual_seed(seed)
    model = build_adapter(arm, feature_dim=config["feature_dim"], bottleneck_dim=config["bottleneck_dim"]).double()
    count = sum(p.numel() for p in model.parameters())
    if count != config["parameter_counts"][arm]:
        raise ValueError("adapter trainable parameter count differs from the plan")
    features = load_tokens(plan)

    def progress(record):
        from .io import _atomic_write_json
        _atomic_write_json({"schema_version": "pferi.correspondence_learning_progress.1", "arm": arm,
                            "seed": seed, **record}, folder / "progress.json")
        check_resources(folder.parent, config)
        print(json.dumps({"stage": "epoch", "arm": arm, "seed": seed, **record}), flush=True)

    fitted = fit_engine(model, features, [p for p in plan["pairs"] if p["role"] == "FIT"], config, seed, progress)
    model.eval()
    metadata = {"schema_version": "pferi.correspondence_adapter.1", "arm": arm, "seed": seed,
                "feature_dim": config["feature_dim"], "bottleneck_dim": config["bottleneck_dim"],
                "plan_sha256": expected_plan_sha, "dtype": "float64"}
    save_adapter(model, folder / "model.safetensors", metadata)
    rows = evaluate(model, features, plan["pairs"])
    reloaded = load_adapter(folder / "model.safetensors", metadata)
    if rows != evaluate(reloaded, features, plan["pairs"]):
        raise ValueError("reloaded checkpoint does not reproduce evaluation predictions")
    preparation.write_json(folder / "predictions.json", {"rows": rows})
    receipt = {**preparation.provenance(plan), "schema_version": "pferi.correspondence_learning_fit.1", "arm": arm, "seed": seed,
               "plan_sha256": expected_plan_sha, "config_sha256": plan["config_sha256"],
               "implementation_sha256": plan["implementation_sha256"], "parameter_count": count,
               "checkpoint_metadata": metadata, **fitted, "checkpoint_replay": "EXACT",
               "elapsed_seconds": time.monotonic()-started, "runtime": runtime,
               "resources": check_resources(folder.parent, config),
               "runtime_versions": _runtime_versions(),
               "artifacts_sha256": {name: sha256_file(folder / name)
                                     for name in ("model.safetensors", "predictions.json")}}
    preparation.write_json(folder / "fit.json", receipt)
    check_resources(folder.parent, config)
    return receipt


class _CachedPrefixTail(nn.Module):
    def __init__(self, candidate: nn.Module):
        super().__init__()
        self.candidate = candidate

    def forward(self, prefix_tokens: torch.Tensor) -> torch.Tensor:
        return self.candidate.forward_tail(prefix_tokens.unsqueeze(0))[0]


def _backbone_plan(plan_path: Path, expected_plan_sha: str) -> dict:
    if sha256_file(plan_path) != expected_plan_sha:
        raise ValueError("backbone plan changed between parent and worker")
    plan = preparation.validate_plan(plan_path)
    if plan.get("schema_version") != "pferi.correspondence_backbone_plan.1":
        raise ValueError("backbone worker requires the frozen backbone plan")
    return plan


def _backbone_fold(plan: dict, fold: int) -> tuple[dict, list[dict], list[dict]]:
    records = [item for item in plan["folds"] if item["fold"] == fold]
    if len(records) != 1:
        raise ValueError("backbone fold is outside the frozen plan")
    record = records[0]
    train, validation = record["train_pairs"], record["validation_pairs"]
    if (not train or not validation or any(pair["role"] != "FIT" for pair in train)
            or any(pair["role"] != "FIT_VALIDATION" for pair in validation)
            or set(record["train_groups"]) & set(record["validation_groups"])):
        raise ValueError("backbone fold has invalid roles or overlapping endpoint groups")
    images = plan["images"]
    for pairs, groups in ((train, set(record["train_groups"])),
                          (validation, set(record["validation_groups"]))):
        for pair in pairs:
            if len(pair["image_ids"]) != 2 or len(pair["groups"]) != 2 or pair["groups"][0] == pair["groups"][1]:
                raise ValueError("backbone pair does not join two distinct endpoint groups")
            if any(image not in images for image in pair["image_ids"]):
                raise ValueError("backbone pair references an image outside the frozen plan")
            if (pair["groups"] != [images[image]["group_id"] for image in pair["image_ids"]]
                    or any(group not in groups for group in pair["groups"])
                    or any(images[image]["source"] != pair["source"] for image in pair["image_ids"])
                    or pair["role"] not in ("FIT", "FIT_VALIDATION")):
                raise ValueError("backbone pair source, group or role differs from its frozen image pool")
    sources = set(plan["sources"])
    if any({pair["source"] for pair in pairs} != sources for pairs in (train, validation)):
        raise ValueError("backbone fold lacks a supported source")
    return record, train, validation


def _load_dinov2_backbone(model_spec: dict):
    from .matcher import load_dinov2_correspondence_backbone
    return load_dinov2_correspondence_backbone(model_spec["cache_dir"])


def _backbone_runtime_versions() -> dict:
    from PIL import __version__ as pillow_version
    from .risk_training import _runtime_versions
    return {**_runtime_versions(), "transformers": importlib.metadata.version("transformers"),
            "pillow": pillow_version}


def _backbone_input(plan: dict, image_id: str):
    import io
    from PIL import Image
    from .matcher import dinov2_correspondence_input
    from .data.core import source_path

    row = plan["images"][image_id]
    root = Path(plan["image_root"]).resolve(strict=True)
    path = (root / source_path(row["source_path"])).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("backbone source image escapes its frozen image root")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["source_image_sha256"]:
        raise ValueError(f"backbone source image changed: {image_id}")
    box = row["bbox_xyxy_exclusive"]
    if (len(box) != 4 or any(type(value) is not int for value in box)
            or box[0] < 0 or box[1] < 0 or box[2] > row["native_size"][0]
            or box[3] > row["native_size"][1] or box[2] <= box[0] or box[3] <= box[1]
            or row["crop_size"] != [box[2] - box[0], box[3] - box[1]]):
        raise ValueError(f"backbone crop binding is invalid: {image_id}")
    with Image.open(io.BytesIO(payload)) as source:
        source.load()
        if list(source.size) != row["native_size"]:
            raise ValueError(f"backbone source dimensions changed: {image_id}")
        crop = source.convert("RGB").crop(tuple(box))
    raw = dinov2_correspondence_input(crop)
    if raw["native_size"] != row["crop_size"]:
        raise ValueError(f"backbone crop dimensions differ from their frozen binding: {image_id}")
    pixels = raw["pixel_values"]
    if pixels.shape != (3, 448, 448) or pixels.dtype != torch.float32 or not torch.isfinite(pixels).all():
        raise ValueError(f"backbone preprocessor returned invalid pixels: {image_id}")
    binding = {key: (value.tolist() if isinstance(value, np.ndarray) else value)
               for key, value in raw.items() if key != "pixel_values"}
    return pixels, binding


def cache_backbone_features(plan_path: Path, folder: Path, expected_plan_sha: str) -> dict:
    """Extract raw patch tokens and detached pre-tail states for FIT images only."""
    started = time.monotonic()
    plan = _backbone_plan(plan_path, expected_plan_sha)
    config = plan["config"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    from .risk_training import _numerical_runtime, _runtime_versions
    runtime = _numerical_runtime(configure=True)
    torch.manual_seed(config["seeds"][0])
    backbone = _load_dinov2_backbone(plan["model_spec"])
    candidate = build_patch_backbone_candidate(backbone).to(dtype=torch.float32).eval()
    if (getattr(backbone.config, "hidden_size", None) != config["feature_dim"]
            or getattr(backbone.config, "num_hidden_layers", None) != 12):
        raise ValueError("loaded backbone architecture differs from the pinned small model")

    image_ids = sorted(plan["images"])
    if not image_ids or any(row.get("role") not in (None, "FIT") for row in plan["images"].values()):
        raise ValueError("backbone cache contains a non-FIT image")
    dimension = config["feature_dim"]
    prefix_tokens = np.empty((len(image_ids), 1025, dimension), dtype=np.float32)
    patch_features = np.empty((len(image_ids), 1024, dimension), dtype=np.float32)
    input_bindings = {}
    for index, image_id in enumerate(image_ids):
        pixels, input_bindings[image_id] = _backbone_input(plan, image_id)
        pixels = pixels.unsqueeze(0)
        with torch.no_grad():
            prefix = candidate.frozen_prefix(pixels)
            patches = candidate.forward_tail(prefix)
            if index == 0:
                full = backbone(pixel_values=pixels).last_hidden_state
                if not isinstance(full, torch.Tensor) or full[:, 1:, :].shape != patches.shape:
                    raise ValueError("full backbone output shape differs from the cached-prefix tail")
                if not torch.equal(full[:, 1:, :], patches):
                    difference = (full[:, 1:, :] - patches).abs().max().item()
                    raise ValueError("full backbone and cached-prefix tail outputs differ; "
                                     f"maximum absolute difference {difference!r}")
        if (prefix.shape != (1, 1025, dimension) or patches.shape != (1, 1024, dimension)
                or prefix.dtype != torch.float32 or patches.dtype != torch.float32
                or prefix.device.type != "cpu" or patches.device.type != "cpu"
                or not torch.isfinite(prefix).all() or not torch.isfinite(patches).all()):
            raise ValueError(f"backbone cache tensors are invalid: {image_id}")
        prefix_tokens[index] = prefix[0].cpu().numpy()
        patch_features[index] = patches[0].cpu().numpy()
        from .io import _atomic_write_json
        _atomic_write_json({"schema_version": "pferi.correspondence_backbone_cache_progress.1",
                            "processed_images": index + 1, "planned_images": len(image_ids),
                            "last_image_id": image_id}, folder / "progress.json")
        check_resources(folder.parent, config)

    feature_path = folder / "features.npz"
    with feature_path.open("xb") as handle:
        np.savez(handle, image_ids=np.asarray(image_ids), prefix_tokens=prefix_tokens,
                 patch_features=patch_features)
    cache = {
        "schema_version": "pferi.correspondence_backbone_cache.1",
        "plan_sha256": expected_plan_sha, "config_sha256": plan["config_sha256"],
        "input_manifest_sha256": plan["input_manifest_sha256"],
        "implementation_sha256": plan["implementation_sha256"],
        "model_spec": plan["model_spec"], "image_ids": image_ids,
        "source_image_sha256": {image: plan["images"][image]["source_image_sha256"] for image in image_ids},
        "input_bindings": input_bindings,
        "array_shapes": {"prefix_tokens": list(prefix_tokens.shape),
                         "patch_features": list(patch_features.shape)},
        "dtype": "float32", "prefix_includes_cls": True,
        "first_image_full_tail_parity": "EXACT", "model_calls": len(image_ids) + 1,
        "feature_extraction_calls": len(image_ids),
        "files_sha256": {"features.npz": sha256_file(feature_path)},
        "runtime": runtime, "runtime_versions": _backbone_runtime_versions(),
        "elapsed_seconds": time.monotonic() - started,
        "resources": check_resources(folder.parent, config),
    }
    preparation.write_json(folder / "cache.json", cache)
    return cache


def _verify_backbone_cache(plan: dict, folder: Path, expected_plan_sha: str) -> tuple[dict, np.ndarray, np.ndarray]:
    folder = Path(folder)
    cache_path, feature_path = folder / "cache.json", folder / "features.npz"
    if (folder.is_symlink() or not folder.is_dir() or cache_path.is_symlink()
            or feature_path.is_symlink() or not cache_path.is_file() or not feature_path.is_file()):
        raise ValueError("backbone feature cache is incomplete or unsafe")
    cache = json.loads(cache_path.read_bytes())
    expected_ids = sorted(plan["images"])
    if (cache.get("schema_version") != "pferi.correspondence_backbone_cache.1"
            or cache.get("plan_sha256") != expected_plan_sha):
        raise ValueError("backbone cache metadata is not bound to its plan")
    # Compare plan bindings before reading the compressed feature arrays.
    if (cache.get("config_sha256") != plan["config_sha256"]
            or cache.get("input_manifest_sha256") != plan["input_manifest_sha256"]
            or cache.get("implementation_sha256") != plan["implementation_sha256"]
            or cache.get("model_spec") != plan["model_spec"]
            or cache.get("image_ids") != expected_ids
            or cache.get("source_image_sha256") != {
                image: plan["images"][image]["source_image_sha256"] for image in expected_ids}
            or set(cache.get("input_bindings", {})) != set(expected_ids)
            or cache.get("files_sha256") != {"features.npz": sha256_file(feature_path)}):
        raise ValueError("backbone cache plan or source bindings differ")
    dimension = plan["config"]["feature_dim"]
    with np.load(feature_path, allow_pickle=False) as archive:
        if set(archive.files) != {"image_ids", "prefix_tokens", "patch_features"}:
            raise ValueError("backbone cache arrays have an unexpected schema")
        ids, prefix, patches = archive["image_ids"], archive["prefix_tokens"], archive["patch_features"]
    if (ids.ndim != 1 or ids.dtype.kind != "U" or ids.tolist() != expected_ids
            or prefix.shape != (len(ids), 1025, dimension)
            or patches.shape != (len(ids), 1024, dimension)
            or prefix.dtype != np.float32 or patches.dtype != np.float32
            or not np.isfinite(prefix).all() or not np.isfinite(patches).all()
            or cache.get("array_shapes") != {"prefix_tokens": list(prefix.shape),
                                              "patch_features": list(patches.shape)}
            or cache.get("dtype") != "float32" or cache.get("prefix_includes_cls") is not True
            or cache.get("first_image_full_tail_parity") != "EXACT"):
        raise ValueError("backbone cache axes, dtype, values or parity receipt differ")
    return cache, prefix, patches


def _backbone_features(plan: dict, folder: Path, pairs: list[dict], arm: str,
                       expected_plan_sha: str) -> dict:
    _cache, prefixes, patches = _verify_backbone_cache(plan, folder, expected_plan_sha)
    ids = sorted(plan["images"])
    indexes = {image: index for index, image in enumerate(ids)}
    needed = {image for pair in pairs for image in pair["image_ids"]}
    if not needed <= indexes.keys():
        raise ValueError("backbone pairs reference an image outside the feature cache")
    source = prefixes if arm == "backbone" else patches
    return {image: torch.from_numpy(source[indexes[image]].copy()) for image in sorted(needed)}


def _backbone_loss(model, features: dict, pairs: list[dict], config: dict) -> float:
    if not pairs:
        raise ValueError("backbone validation requires nonempty pairs")
    values = []
    with torch.no_grad():
        for pair in pairs:
            left, right = (features[image] for image in pair["image_ids"])
            if model is not None:
                left, right = model(left), model(right)
            source = torch.tensor([pair["tokens"][name][0] for name in config["train_names"]],
                                 dtype=torch.long)
            target = torch.tensor([pair["tokens"][name][1] for name in config["train_names"]],
                                 dtype=torch.long)
            value = sparse_correspondence_loss(normalize_descriptors(left), normalize_descriptors(right),
                                               source, target, temperature=config["temperature"])
            values.append(float(value))
    result = math.fsum(values) / len(values)
    if not math.isfinite(result) or result < 0:
        raise ValueError("backbone validation cross entropy is invalid")
    return result


def _new_backbone_fit_model(plan: dict, arm: str):
    config = plan["config"]
    if arm == "bottleneck":
        return build_adapter("bottleneck", feature_dim=config["feature_dim"],
                             bottleneck_dim=config["bottleneck_dim"]).float()
    if arm == "backbone":
        backbone = _load_dinov2_backbone(plan["model_spec"])
        candidate = build_patch_backbone_candidate(backbone).to(dtype=torch.float32)
        return _CachedPrefixTail(candidate)
    raise ValueError("backbone arm is outside the frozen condition")


def _fit_parameter_map(model: nn.Module) -> dict[str, nn.Parameter]:
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            name = name.removeprefix("candidate.")
            result[name] = parameter
    return result


def _backbone_checkpoint_metadata(plan: dict, arm: str, fold: int, seed: int,
                                  parameter_names: list[str], parameter_count: int,
                                  expected_plan_sha: str) -> dict:
    return {"schema_version": "pferi.correspondence_backbone_checkpoint.1",
            "arm": arm, "fold": fold, "seed": seed,
            "plan_sha256": expected_plan_sha,
            "config_sha256": plan["config_sha256"],
            "implementation_sha256": plan["implementation_sha256"],
            "base_weights_sha256": plan["model_spec"]["weights"]["sha256"],
            "dtype": "float32", "parameter_names": parameter_names,
            "parameter_count": parameter_count}


def _fit_backbone(plan_path: Path, folder: Path, plan: dict, arm: str, seed: int,
                  expected_plan_sha: str, *, phase: str, fold: int | None,
                  coefficient: int | None, selection_sha256: str | None,
                  cache_folder: Path | None, started: float) -> dict:
    config = plan["config"]
    if (phase != "backbone" or fold is None or coefficient is not None or selection_sha256 is not None
            or cache_folder is None or arm not in config["arms"] or seed not in config["seeds"]):
        raise ValueError("backbone fit arguments are outside the frozen condition")
    record, train_pairs, validation_pairs = _backbone_fold(plan, fold)
    if any(pair["role"] != "FIT" for pair in train_pairs) or any(
        pair["role"] != "FIT_VALIDATION" for pair in validation_pairs
    ):
        raise ValueError("backbone fit includes a non-FIT role")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    from .risk_training import _numerical_runtime
    runtime = _numerical_runtime(configure=True)
    torch.manual_seed(seed)
    features = _backbone_features(plan, cache_folder, train_pairs + validation_pairs,
                                  arm, expected_plan_sha)
    model = _new_backbone_fit_model(plan, arm)
    parameters = _fit_parameter_map(model)
    count = sum(parameter.numel() for parameter in parameters.values())
    if count != config["parameter_counts"][arm]:
        raise ValueError("backbone trainable parameter count differs from the plan")
    initial_validation_ce = _backbone_loss(model, features, validation_pairs, config)
    initial_rows = [{**row, "fold": fold} for row in evaluate(model, features, validation_pairs)]

    def progress(curve):
        from .io import _atomic_write_json
        _atomic_write_json({"schema_version": "pferi.correspondence_backbone_progress.1",
                            "arm": arm, "fold": fold, "seed": seed,
                            "initial_validation_cross_entropy": initial_validation_ce, **curve},
                           folder / "progress.json")
        check_resources(folder.parent.parent, config)
        print(json.dumps({"stage": "epoch", "arm": arm, "fold": fold, "seed": seed, **curve}), flush=True)

    fitted = fit_engine(model, features, train_pairs, config, seed, progress)
    model.eval()
    final_validation_ce = _backbone_loss(model, features, validation_pairs, config)
    rows = [{**row, "fold": fold} for row in evaluate(model, features, validation_pairs)]
    metadata = _backbone_checkpoint_metadata(plan, arm, fold, seed, sorted(parameters), count,
                                             expected_plan_sha)
    checkpoint = folder / "model.safetensors"
    save_file({name: parameter.detach().cpu().contiguous() for name, parameter in parameters.items()},
              str(checkpoint), metadata={"pferi": json.dumps(metadata, sort_keys=True)})
    reloaded = _new_backbone_fit_model(plan, arm)
    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        if json.loads(handle.metadata()["pferi"]) != metadata or set(handle.keys()) != set(parameters):
            raise ValueError("backbone checkpoint metadata or parameter names differ")
    state = load_file(checkpoint, device="cpu")
    target = _fit_parameter_map(reloaded)
    if state.keys() != target.keys() or any(
        state[name].shape != target[name].shape or state[name].dtype != torch.float32
        or not torch.isfinite(state[name]).all() for name in target
    ):
        raise ValueError("backbone checkpoint tensor schema or values differ")
    with torch.no_grad():
        for name, parameter in target.items():
            parameter.copy_(state[name])
    reloaded.eval()
    if (rows != [{**row, "fold": fold} for row in evaluate(reloaded, features, validation_pairs)]
            or final_validation_ce != _backbone_loss(reloaded, features, validation_pairs, config)):
        raise ValueError("reloaded backbone checkpoint does not reproduce validation outputs")
    preparation.write_json(folder / "validation.json", {
        "schema_version": "pferi.correspondence_backbone_validation.1", "arm": arm, "fold": fold,
        "initial_validation_cross_entropy": initial_validation_ce,
        "initial_rows": initial_rows, "final_validation_cross_entropy": final_validation_ce,
    })
    preparation.write_json(folder / "predictions.json", {"rows": rows})
    artifacts = {name: sha256_file(folder / name)
                 for name in ("model.safetensors", "validation.json", "predictions.json", "progress.json")}
    receipt = {**preparation.provenance(plan),
               "schema_version": "pferi.correspondence_backbone_fit.1", "arm": arm,
               "fold": fold, "seed": seed, "plan_sha256": expected_plan_sha,
               "config_sha256": plan["config_sha256"],
               "implementation_sha256": plan["implementation_sha256"],
               "model_spec": plan["model_spec"], "train_groups": record["train_groups"],
               "validation_groups": record["validation_groups"],
               "train_pair_ids_sha256": digest([pair["pair_id"] for pair in train_pairs]),
               "validation_pair_ids_sha256": digest([pair["pair_id"] for pair in validation_pairs]),
               "train_pair_count": len(train_pairs), "validation_pair_count": len(validation_pairs),
               "initial_validation_cross_entropy": initial_validation_ce,
               "final_validation_cross_entropy": final_validation_ce,
               "parameter_count": count, "checkpoint_metadata": metadata,
               **fitted, "checkpoint_replay": "EXACT",
               "elapsed_seconds": time.monotonic() - started, "runtime": runtime,
               "runtime_versions": _backbone_runtime_versions(),
               "resources": check_resources(folder.parent.parent, config),
               "artifacts_sha256": artifacts}
    preparation.write_json(folder / "fit.json", receipt)
    check_resources(folder.parent.parent, config)
    return receipt


def verify_backbone_cache(plan: dict, folder: Path, expected_plan_sha: str) -> dict:
    return _verify_backbone_cache(plan, folder, expected_plan_sha)[0]


def load_backbone_features(plan: dict, folder: Path, pairs: list[dict], arm: str,
                           expected_plan_sha: str) -> dict:
    return _backbone_features(plan, folder, pairs, arm, expected_plan_sha)


def _fold_pairs(plan: dict, fold: int) -> tuple[dict, list[dict], list[dict]]:
    records = [item for item in plan["folds"] if item["fold"] == fold]
    if len(records) != 1:
        raise ValueError("preservation fold is outside the frozen plan")
    record = records[0]
    by_id = {pair["pair_id"]: pair for pair in plan["pairs"]}
    train = [by_id[pair_id] for pair_id in record["train_pair_ids"]]
    validation = [by_id[pair_id] for pair_id in record["validation_pair_ids"]]
    if (not train or not validation or any(pair["role"] != "FIT" for pair in train + validation)
            or {image for pair in train + validation for image in pair["image_ids"]}
            != set(record["train_image_ids"]) | set(record["validation_image_ids"])
            or set(record["train_image_ids"]) & set(record["validation_image_ids"])):
        raise ValueError("preservation fold contains non-FIT or overlapping endpoint records")
    return record, train, validation


def teacher_response_metrics(model, features: dict, pairs: list[dict], config: dict) -> dict:
    by_source = {}
    for pair in pairs:
        a, b = pair["image_ids"]
        teacher_left = normalize_descriptors(features[a])
        teacher_right = normalize_descriptors(features[b])
        teacher_similarity = teacher_left @ teacher_right.T
        with torch.no_grad():
            student_left = normalize_descriptors(model(features[a]))
            student_right = normalize_descriptors(model(features[b]))
            response = float(symmetric_distillation_loss(student_left @ student_right.T, teacher_similarity,
                                                         temperature=config["temperature"]))
            entropy = float(symmetric_distillation_loss(teacher_similarity, teacher_similarity,
                                                        temperature=config["temperature"]))
        bucket = by_source.setdefault(pair["source"], {"pairs": 0, "response": [], "entropy": []})
        bucket["pairs"] += 1
        bucket["response"].append(response)
        bucket["entropy"].append(entropy)
    sources = {source: {"pairs": item["pairs"],
                        "teacher_response_cross_entropy": math.fsum(item["response"]) / item["pairs"],
                        "teacher_entropy": math.fsum(item["entropy"]) / item["pairs"]}
               for source, item in sorted(by_source.items())}
    total = sum(item["pairs"] for item in sources.values())
    return {"pairs": total,
            "teacher_response_cross_entropy": math.fsum(
                item["teacher_response_cross_entropy"] * item["pairs"] for item in sources.values()) / total,
            "teacher_entropy": math.fsum(item["teacher_entropy"] * item["pairs"] for item in sources.values()) / total,
            "by_source": sources}


def _fit_preservation(plan_path: Path, folder: Path, plan: dict, arm: str, seed: int,
                      expected_plan_sha: str, *, phase: str, fold: int | None,
                      coefficient: int | None, selection_sha256: str | None,
                      started: float) -> dict:
    config = plan["config"]
    if arm not in config["arms"] or phase not in ("selection", "final"):
        raise ValueError("preservation arm or phase is outside the frozen condition")
    if coefficient not in config["coefficients"]:
        raise ValueError("preservation coefficient is outside the frozen grid")
    if phase == "selection":
        if seed != config["selection_seed"] or fold is None:
            raise ValueError("selection fits require the fixed seed and a frozen fold")
        fold_record, train_pairs, validation_pairs = _fold_pairs(plan, fold)
        if selection_sha256 is not None:
            raise ValueError("selection fits cannot depend on a selection receipt")
        active_pairs = train_pairs + validation_pairs
    else:
        if fold is not None or seed not in config["seeds"]:
            raise ValueError("final fits require an original seed and no fold")
        selection_path = folder.parent.parent / "selection.json"
        if (selection_sha256 is None or sha256_file(selection_path) != selection_sha256):
            raise ValueError("final fit requires the immutable selection receipt")
        selection = json.loads(selection_path.read_bytes())
        if (selection.get("schema_version") != "pferi.correspondence_preservation_selection.1"
                or selection.get("status") != "COMPLETED"
                or selection.get("decision", {}).get("status") != "SELECTED_PRESERVATION"
                or selection.get("plan_sha256") != expected_plan_sha
                or selection.get("config_sha256") != plan["config_sha256"]
                or selection.get("folds_sha256") != plan["selection_folds_sha256"]
                or selection.get("selected", {}).get(arm) != coefficient):
            raise ValueError("final fit differs from the sealed arm selection")
        train_pairs = [pair for pair in plan["pairs"] if pair["role"] == "FIT"]
        validation_pairs = []
        active_pairs = plan["pairs"]
    folder.mkdir(parents=True, exist_ok=False)
    run_root = folder.parent.parent
    from .risk_training import _numerical_runtime, _runtime_versions
    runtime = _numerical_runtime(configure=True)
    torch.manual_seed(seed)
    model = build_adapter(arm, feature_dim=config["feature_dim"], bottleneck_dim=config["bottleneck_dim"]).double()
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != config["parameter_counts"][arm]:
        raise ValueError("adapter trainable parameter count differs from the plan")
    features = load_tokens(plan, active_pairs)
    fit_config = {**config, "preservation_weight": coefficient}
    initial_validation_rows = []
    if phase == "selection":
        model.eval()
        supervised_config = {**config, "preservation_weight": 0}
        with torch.no_grad():
            initial_validation_rows = [
                {"pair_id": pair["pair_id"], "source": pair["source"],
                 "cross_entropy": float(pair_loss(model, features, pair, supervised_config))}
                for pair in validation_pairs
            ]

    def progress(record):
        from .io import _atomic_write_json
        _atomic_write_json({"schema_version": "pferi.correspondence_learning_progress.1",
                            "phase": phase, "arm": arm, "seed": seed,
                            "fold": fold, "coefficient": coefficient, **record}, folder / "progress.json")
        check_resources(run_root, config)
        print(json.dumps({"stage": "epoch", "phase": phase, "arm": arm, "seed": seed,
                          "fold": fold, "coefficient": coefficient, **record}), flush=True)

    fitted = fit_engine(model, features, train_pairs, fit_config, seed, progress)
    model.eval()
    metadata = {"schema_version": "pferi.correspondence_preservation_adapter.1", "arm": arm,
                "seed": seed, "phase": phase, "fold": fold, "coefficient": coefficient,
                "feature_dim": config["feature_dim"], "bottleneck_dim": config["bottleneck_dim"],
                "plan_sha256": expected_plan_sha, "dtype": "float64"}
    if phase == "final":
        metadata["selection_sha256"] = selection_sha256
    save_adapter(model, folder / "model.safetensors", metadata)
    reloaded = load_adapter(folder / "model.safetensors", metadata)
    files = ["model.safetensors"]
    receipt_extra = {}
    if phase == "selection":
        def validation_rows(checkpoint):
            with torch.no_grad():
                return [{"pair_id": pair["pair_id"], "source": pair["source"],
                         "cross_entropy": float(pair_loss(checkpoint, features, pair, supervised_config))}
                        for pair in validation_pairs]
        rows = validation_rows(model)
        if rows != validation_rows(reloaded):
            raise ValueError("reloaded checkpoint does not reproduce validation losses")
        validation_path = folder / "validation.json"
        preparation.write_json(validation_path, {"fold": fold, "pair_ids": [p["pair_id"] for p in validation_pairs],
                                                 "initial_rows": initial_validation_rows, "rows": rows})
        files.append("validation.json")
        receipt_extra = {"fold": fold, "fold_counts": fold_record["counts"],
                         "train_pair_ids": [p["pair_id"] for p in train_pairs],
                         "validation_pair_ids": [p["pair_id"] for p in validation_pairs],
                         "initial_validation_cross_entropy": initial_validation_rows,
                         "validation_cross_entropy": rows}
    else:
        rows = evaluate(reloaded, features, plan["pairs"])
        if rows != evaluate(model, features, plan["pairs"]):
            raise ValueError("reloaded checkpoint does not reproduce evaluation predictions")
        predictions_path = folder / "predictions.json"
        preparation.write_json(predictions_path, {"rows": rows})
        files.append("predictions.json")
        receipt_extra = {"train_pair_ids": [pair["pair_id"] for pair in train_pairs],
                         "predictions_sha256": sha256_file(predictions_path),
                         "fit_teacher_response": teacher_response_metrics(reloaded, features,
                                                                           train_pairs, config)}
    receipt = {**preparation.provenance(plan),
               "schema_version": "pferi.correspondence_preservation_fit.1", "phase": phase,
               "arm": arm, "seed": seed, "fold": fold, "coefficient": coefficient,
               "plan_sha256": expected_plan_sha, "config_sha256": plan["config_sha256"],
               "implementation_sha256": plan["implementation_sha256"], "parameter_count": count,
               "selection_sha256": selection_sha256,
               "checkpoint_metadata": metadata, **fitted, **receipt_extra, "checkpoint_replay": "EXACT",
               "elapsed_seconds": time.monotonic() - started, "runtime": runtime,
               "resources": check_resources(run_root, config), "runtime_versions": _runtime_versions(),
               "artifacts_sha256": {name: sha256_file(folder / name) for name in files}}
    preparation.write_json(folder / "fit.json", receipt)
    check_resources(run_root, config)
    return receipt


def _selection_fit_path(folder: Path, arm: str, coefficient: int, fold: int) -> Path:
    return folder / "selection" / f"{arm}_coefficient_{coefficient}_fold_{fold}"


def _selection_payload(plan: dict, plan_sha256: str, fits: list[dict]) -> dict:
    expected_count = len(plan["config"]["arms"]) * len(plan["config"]["coefficients"]) * len(plan["folds"])
    complete = len(fits) == expected_count and all(
        record.get("fit", {}).get("status") == "COMPLETED" for record in fits
    )
    candidates = []
    selected = {}
    raw_validation = None
    decision = {"status": "INCONCLUSIVE", "reason": "INCOMPLETE_SELECTION"}
    if complete:
        raw_folds = []
        for fold in plan["folds"]:
            representatives = [record for record in fits if record["fold"] == fold["fold"]]
            if len({record["fit"].get("pair_order_sha256") for record in representatives}) != 1:
                raise ValueError("candidate fits used different pair orders within a selection fold")
            initial_rows = representatives[0]["validation"]["initial_rows"]
            if any(record["validation"]["initial_rows"] != initial_rows for record in representatives[1:]):
                raise ValueError("identity initialization validation differs across arms or coefficients")
            raw_folds.append({"fold": fold["fold"], "rows": initial_rows})
        raw_source_losses = {source: [row["cross_entropy"] for fold in raw_folds
                                      for row in fold["rows"] if row["source"] == source]
                             for source in SUPPORTED_SOURCES}
        if any(not values for values in raw_source_losses.values()):
            complete = False
        else:
            raw_by_source = {source: {"pairs": len(values),
                                      "mean_cross_entropy": math.fsum(values) / len(values)}
                             for source, values in raw_source_losses.items()}
            raw_score = math.fsum(raw_by_source[source]["mean_cross_entropy"]
                                  for source in SUPPORTED_SOURCES) / len(SUPPORTED_SOURCES)
            raw_validation = {"score": raw_score, "by_source": raw_by_source, "folds": raw_folds}
        for arm in plan["config"]["arms"]:
            if not complete:
                break
            arm_scores = []
            for coefficient in plan["config"]["coefficients"]:
                fold_scores = []
                source_losses = {source: [] for source in SUPPORTED_SOURCES}
                for fold in plan["folds"]:
                    record = next(item for item in fits if (item["arm"], item["coefficient"], item["fold"])
                                  == (arm, coefficient, fold["fold"]))
                    rows = record["validation"]["rows"]
                    by_source = {source: [row["cross_entropy"] for row in rows if row["source"] == source]
                                 for source in SUPPORTED_SOURCES}
                    fold_scores.append({"fold": fold["fold"], "pair_count": len(rows),
                                        "by_source": {source: ({"pairs": len(values),
                                                                 "mean_cross_entropy": math.fsum(values) / len(values)}
                                                                if values else {"pairs": 0,
                                                                                "mean_cross_entropy": None})
                                                        for source, values in by_source.items()}})
                    for source in SUPPORTED_SOURCES:
                        source_losses[source].extend(by_source[source])
                if any(not values for values in source_losses.values()):
                    complete = False
                    break
                pooled = {source: {"pairs": len(values),
                                   "mean_cross_entropy": math.fsum(values) / len(values)}
                          for source, values in source_losses.items()}
                score = math.fsum(pooled[source]["mean_cross_entropy"]
                                  for source in SUPPORTED_SOURCES) / len(SUPPORTED_SOURCES)
                if not math.isfinite(score):
                    complete = False
                    break
                arm_scores.append({"coefficient": coefficient, "score": score,
                                   "by_source": pooled, "folds": fold_scores})
            if not complete:
                break
            candidates.append({"arm": arm, "coefficients": arm_scores})
            selected[arm] = min(arm_scores, key=lambda item: (item["score"], item["coefficient"]))["coefficient"]
        if complete:
            bottleneck_score = next(candidate for candidate in candidates if candidate["arm"] == "bottleneck")
            bottleneck_score = next(item["score"] for item in bottleneck_score["coefficients"]
                                    if item["coefficient"] == selected["bottleneck"])
            if selected["bottleneck"] == 0:
                decision = {"status": "NO_SELECTED_PRESERVATION", "reason": "SELECTED_ZERO",
                            "bottleneck_score": bottleneck_score, "raw_score": raw_validation["score"]}
            elif bottleneck_score >= raw_validation["score"]:
                decision = {"status": "NO_SELECTED_PRESERVATION", "reason": "NOT_BETTER_THAN_RAW_VALIDATION",
                            "bottleneck_score": bottleneck_score, "raw_score": raw_validation["score"]}
            else:
                decision = {"status": "SELECTED_PRESERVATION", "reason": "STRICTLY_BETTER_THAN_RAW_VALIDATION",
                            "bottleneck_score": bottleneck_score, "raw_score": raw_validation["score"]}
    status = "COMPLETED" if complete else "INCONCLUSIVE"
    return {"schema_version": "pferi.correspondence_preservation_selection.1",
            "status": status, "plan_sha256": plan_sha256,
            "config_sha256": plan["config_sha256"], "seed": plan["config"]["selection_seed"],
            "folds_sha256": plan["selection_folds_sha256"], "fits": fits,
            "raw_validation": raw_validation if complete else None,
            "candidates": candidates if complete else [], "selected": selected if complete else {},
            "decision": decision if complete else {"status": "INCONCLUSIVE", "reason": "INCOMPLETE_SELECTION"}}


def _selection_fit_record(plan: dict, plan_sha256: str, folder: Path,
                          arm: str, coefficient: int, fold: dict) -> dict:
    sub = _selection_fit_path(folder, arm, coefficient, fold["fold"])
    fit_path, validation_path = sub / "fit.json", sub / "validation.json"
    fit = json.loads(fit_path.read_bytes())
    validation = json.loads(validation_path.read_bytes())
    _, train_pairs, validation_pairs = _fold_pairs(plan, fold["fold"])
    config = plan["config"]
    expected_updates = config["epochs"] * len(train_pairs)
    curves = fit.get("curves")
    if not isinstance(curves, list) or not curves or any(not isinstance(curve, dict) for curve in curves):
        raise ValueError("preservation selection fit curve is missing")
    checks = {"supervised_cross_entropy_decreased": curves[-1].get("fit_cross_entropy", 0)
              < curves[0].get("fit_cross_entropy", 0),
              "joint_objective_decreased": curves[-1].get("fit_joint_objective", 0)
              < curves[0].get("fit_joint_objective", 0)}
    if (fit.get("schema_version") != "pferi.correspondence_preservation_fit.1"
            or fit.get("phase") != "selection" or fit.get("arm") != arm
            or fit.get("seed") != config["selection_seed"] or fit.get("fold") != fold["fold"]
            or fit.get("coefficient") != coefficient or fit.get("plan_sha256") != plan_sha256
            or fit.get("config_sha256") != plan["config_sha256"]
            or fit.get("config") != plan["config"]
            or fit.get("input_manifest") != plan["input_manifest"]
            or fit.get("input_manifest_sha256") != plan["input_manifest_sha256"]
            or fit.get("implementation_sha256") != plan["implementation_sha256"]
            or fit.get("git_commit") != plan["git_commit"]
            or fit.get("pipeline_version") != plan["pipeline_version"]
            or fit.get("producer_kind") != plan["producer_kind"]
            or fit.get("synthetic_fixture") != plan["synthetic_fixture"]
            or fit.get("parameter_count") != config["parameter_counts"][arm]
            or fit.get("train_names") != config["train_names"] or fit.get("updates") != expected_updates
            or fit.get("optimization_metric") != "fit_joint_objective"
            or fit.get("optimization_checks") != checks
            or fit.get("train_pair_ids") != [pair["pair_id"] for pair in train_pairs]
            or fit.get("validation_pair_ids") != [pair["pair_id"] for pair in validation_pairs]
            or fit.get("fold_counts") != fold["counts"]
            or fit.get("checkpoint_replay") != "EXACT"
            or set(fit.get("artifacts_sha256", {})) != {"model.safetensors", "validation.json"}
            or validation.get("fold") != fold["fold"]
            or validation.get("pair_ids") != [pair["pair_id"] for pair in validation_pairs]
            or validation.get("initial_rows") != fit.get("initial_validation_cross_entropy")
            or validation.get("rows") != fit.get("validation_cross_entropy")):
        raise ValueError("preservation selection fit differs from its frozen fold")
    if (len(curves) != config["epochs"] + 1 or any(
        curve.get("epoch") != epoch or curve.get("updates") != epoch * len(train_pairs)
        or not math.isfinite(curve.get("fit_cross_entropy", math.nan))
        or curve["fit_cross_entropy"] < 0
        or not math.isfinite(curve.get("fit_joint_objective", math.nan))
        or curve["fit_joint_objective"] < 0
        or (coefficient > 0 and (not math.isfinite(curve.get("fit_preservation_cross_entropy", math.nan))
                                or curve["fit_preservation_cross_entropy"] < 0))
        for epoch, curve in enumerate(curves))):
        raise ValueError("preservation selection fit curve is incomplete or nonfinite")
    for curve in curves:
        expected_joint = curve["fit_cross_entropy"] + coefficient * curve.get("fit_preservation_cross_entropy", 0.0)
        if not math.isclose(curve["fit_joint_objective"], expected_joint, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("preservation joint objective differs from its recorded components")
    if coefficient > 0 and (not math.isfinite(curves[0].get("fit_teacher_entropy", math.nan))
                            or curves[0]["fit_teacher_entropy"] < 0):
        raise ValueError("preservation teacher entropy diagnostic is missing or nonfinite")
    expected_status = ("COMPLETED" if fit["optimization_checks"]["supervised_cross_entropy_decreased"]
                       and fit["optimization_checks"]["joint_objective_decreased"]
                       else "OPTIMIZATION_NOT_ESTABLISHED")
    if fit["status"] != expected_status:
        raise ValueError("preservation selection optimization status is inconsistent")
    expected_validation = [{"pair_id": pair["pair_id"], "source": pair["source"],
                            "cross_entropy": row["cross_entropy"]}
                           for pair, row in zip(validation_pairs, validation["rows"], strict=True)]
    expected_initial = [{"pair_id": pair["pair_id"], "source": pair["source"],
                         "cross_entropy": row["cross_entropy"]}
                        for pair, row in zip(validation_pairs, validation["initial_rows"], strict=True)]
    if (validation["rows"] != expected_validation or validation["initial_rows"] != expected_initial
            or any(
        not math.isfinite(row["cross_entropy"]) or row["cross_entropy"] < 0
        for row in validation["rows"] + validation["initial_rows"]
    )):
        raise ValueError("preservation validation losses do not match the FIT-only pair order")
    metadata = fit.get("checkpoint_metadata", {})
    if metadata != {"schema_version": "pferi.correspondence_preservation_adapter.1", "arm": arm,
                    "seed": config["selection_seed"], "phase": "selection", "fold": fold["fold"],
                    "coefficient": coefficient, "feature_dim": config["feature_dim"],
                    "bottleneck_dim": config["bottleneck_dim"], "plan_sha256": plan_sha256,
                    "dtype": "float64"}:
        raise ValueError("preservation selection checkpoint metadata differs")
    _verify_checkpoint_metadata(sub / "model.safetensors", metadata)
    if (fit["artifacts_sha256"]["model.safetensors"] != sha256_file(sub / "model.safetensors")
            or fit["artifacts_sha256"]["validation.json"] != sha256_file(validation_path)):
        raise ValueError("preservation selection fit artifact hashes differ")
    return {"arm": arm, "coefficient": coefficient, "fold": fold["fold"],
            "fit_path": fit_path.relative_to(folder).as_posix(),
            "fit_sha256": sha256_file(fit_path),
            "validation_path": validation_path.relative_to(folder).as_posix(),
            "validation_sha256": sha256_file(validation_path),
            "progress_path": (sub / "progress.json").relative_to(folder).as_posix(),
            "progress_sha256": sha256_file(sub / "progress.json"),
            "checkpoint_path": (sub / "model.safetensors").relative_to(folder).as_posix(),
            "checkpoint_sha256": sha256_file(sub / "model.safetensors"),
            "fit": fit, "validation": validation}


def _preservation_selection(plan: dict, plan_path: Path, folder: Path, run: dict) -> dict:
    selection_path = folder / "selection.json"
    if not selection_path.is_file() or run["artifacts_sha256"].get("selection.json") != sha256_file(selection_path):
        raise ValueError("preservation selection receipt is missing or unbound")
    saved = json.loads(selection_path.read_bytes())
    fits = []
    for record in saved.get("fits", []):
        if "fit_path" not in record:
            fits.append(record)
            continue
        for key in ("fit_path", "validation_path", "progress_path", "checkpoint_path"):
            path = Path(record[key])
            if path.is_absolute() or ".." in path.parts or path.as_posix() != record[key]:
                raise ValueError("preservation selection artifact path is unsafe")
        for key in ("fit_path", "validation_path", "progress_path", "checkpoint_path"):
            if sha256_file(folder / record[key]) != record[key.replace("path", "sha256")]:
                raise ValueError(f"preservation selection artifact changed: {record[key]}")
        expected_fold = next((fold for fold in plan["folds"] if fold["fold"] == record["fold"]), None)
        if expected_fold is None:
            raise ValueError("preservation selection references an unknown fold")
        fits.append(_selection_fit_record(plan, sha256_file(plan_path), folder,
                                          record["arm"], record["coefficient"], expected_fold))
    expected = _selection_payload(plan, sha256_file(plan_path), fits)
    if expected != saved:
        raise ValueError("preservation selection scores differ from the exact FIT-only recomputation")
    return saved


def _metrics(rows: dict, *, arms: tuple[str, ...] = ("raw", "linear", "bottleneck"),
             controls: tuple[str, ...] = ("raw", "linear")) -> dict:
    count = len(rows[arms[0]])
    hits = {arm: sum(r["parent_cell"] == r["reference_cell"] for r in rows[arm]) for arm in arms}
    errors = {arm: math.fsum(r["normalized_native_error"] for r in rows[arm])/count if count else None
              for arm in arms}
    return {"queries": count, "hits": hits, "mean_normalized_native_error": errors,
            "contrasts": {arm: {
                "net_hits": hits["bottleneck"]-hits[arm],
                "gained": sum(c["parent_cell"] == c["reference_cell"] and b["parent_cell"] != b["reference_cell"]
                              for c, b in zip(rows["bottleneck"], rows[arm], strict=True)),
                "lost": sum(c["parent_cell"] != c["reference_cell"] and b["parent_cell"] == b["reference_cell"]
                            for c, b in zip(rows["bottleneck"], rows[arm], strict=True)),
            } for arm in controls}}


def summarize(predictions: dict, config: dict, *, arms: tuple[str, ...] = ("raw", "linear", "bottleneck"),
              controls: tuple[str, ...] = ("raw", "linear"), gate: bool = False) -> dict:
    strata = []
    for role, source, direction in product(("FIT", "TUNE"), SOURCES, DIRECTIONS):
        full = {arm: [r for r in rows if (r["role"], r["source"], r["direction"]) == (role, source, direction)]
                for arm, rows in predictions.items()}
        selected = {arm: [r for r in rows if r["landmark"] in config["check_names"]] for arm, rows in full.items()}
        groups = sorted({g for r in selected["raw"] for g in r["groups"]})
        leave_out = {g: _metrics({arm: [r for r in rows if g not in r["groups"]]
                                  for arm, rows in selected.items()}, arms=arms, controls=controls)
                     for g in groups}
        stratum = {"role": role, "source": source, "direction": direction,
                   **_metrics(selected, arms=arms, controls=controls),
                   "by_landmark": {
                       name: _metrics({arm: [r for r in rows if r["landmark"] == name]
                                       for arm, rows in full.items()}, arms=arms, controls=controls)
                       for name in preparation.LANDMARKS},
                   "leave_one_group_out": leave_out}
        if gate and role == "TUNE" and source in SUPPORTED_SOURCES:
            stratum["gate_comparisons"] = {
                arm: {"strict_hit_improvement": stratum["hits"]["bottleneck"] > stratum["hits"][arm],
                      "error_nonincrease": (stratum["mean_normalized_native_error"]["bottleneck"] is not None
                          and stratum["mean_normalized_native_error"][arm] is not None
                          and stratum["mean_normalized_native_error"]["bottleneck"]
                          <= stratum["mean_normalized_native_error"][arm]),
                      "no_group_reversal": all(item["hits"]["bottleneck"] >= item["hits"][arm]
                                                for item in leave_out.values())}
                for arm in controls}
            for values in stratum["gate_comparisons"].values():
                values["passed"] = all(values.values())
        strata.append(stratum)
    primary = [s for s in strata if s["role"] == "TUNE" and s["source"] != "foe_bohemia"]
    supported = all(s["queries"] and all(x["queries"] for x in s["leave_one_group_out"].values()) for s in primary)
    if gate:
        passed = supported and all(
            comparison["passed"] for stratum in primary
            for comparison in stratum["gate_comparisons"].values())
    else:
        passed = supported and all(
            s["hits"]["bottleneck"] > s["hits"][arm]
            and s["mean_normalized_native_error"]["bottleneck"] <= s["mean_normalized_native_error"][arm]
            and all(x["hits"]["bottleneck"] >= x["hits"][arm] for x in s["leave_one_group_out"].values())
            for s in primary for arm in controls)
    return {"status": "INCONCLUSIVE" if not supported else "ADVANCE_DEVELOPMENT_CANDIDATE" if passed
            else "NO_CONSISTENT_DEVELOPMENT_GAIN", "strata": strata}


def _report_original(plan_path: Path, folder: Path) -> dict:
    plan = preparation.validate_plan(plan_path)
    run = json.loads((folder / "run.json").read_bytes())
    if run["status"] != "COMPLETED" or run["plan_sha256"] != sha256_file(plan_path):
        raise ValueError("adapter run is incomplete or bound to a different plan")
    expected_queries = reference_queries(plan["pairs"])
    hashes = run["artifacts_sha256"]
    expected_artifacts = {"baseline.json"} | {
        f"{arm}_{seed}/{name}" for arm in plan["config"]["arms"] for seed in plan["config"]["seeds"]
        for name in ("fit.json", "predictions.json", "model.safetensors")}
    if set(hashes) != expected_artifacts or run["fit_completed_count"] != len(plan["config"]["arms"]) * len(plan["config"]["seeds"]):
        raise ValueError("adapter run lacks the complete fixed fit/artifact set")
    for name, sha in hashes.items():
        if sha256_file(folder / name) != sha:
            raise ValueError(f"adapter run artifact differs: {name}")
    raw = json.loads((folder / "baseline.json").read_bytes())["rows"]
    def checked(rows):
        if len(rows) != len(expected_queries) or any(
            any(row[k] != v for k, v in query.items()) for row, query in zip(rows, expected_queries, strict=True)
        ):
            raise ValueError("adapter prediction references differ from the full plan")
        for row in rows:
            token = row["target_token"]
            if type(token) is not int or not 0 <= token < 1024:
                raise ValueError("adapter prediction token is outside the full grid")
            y, x = divmod(token, 32)
            xy = [(x + 0.5) / 32, (y + 0.5) / 32]
            ref, size = row["reference_xy"], row["target_size"]
            error = math.hypot((xy[0]-ref[0])*size[0], (xy[1]-ref[1])*size[1]) / math.hypot(*size)
            if (row["parent_cell"] != (y//4)*8+x//4 or row["normalized_xy"] != xy
                    or row["normalized_native_error"] != error):
                raise ValueError("adapter prediction metrics disagree with its saved token")
        return rows
    checked(raw)
    if any(r["frozen_baseline_token"] is not None and r["target_token"] != r["frozen_baseline_token"] for r in raw):
        raise ValueError("saved raw baseline differs from the frozen fine predictions")
    results, receipts = [], []
    for seed in plan["config"]["seeds"]:
        predictions = {"raw": raw}
        for arm in plan["config"]["arms"]:
            sub = folder / f"{arm}_{seed}"
            receipt = json.loads((sub / "fit.json").read_bytes())
            if (receipt["arm"] != arm or receipt["seed"] != seed or receipt["plan_sha256"] != run["plan_sha256"]
                    or receipt["config_sha256"] != plan["config_sha256"]
                    or receipt["implementation_sha256"] != plan["implementation_sha256"]
                    or receipt["train_names"] != plan["config"]["train_names"]
                    or receipt["parameter_count"] != plan["config"]["parameter_counts"][arm]
                    or receipt["updates"] != plan["config"]["epochs"] * plan["pair_counts"]["FIT"]
                    or receipt["checkpoint_replay"] != "EXACT"):
                raise ValueError("adapter fit receipt differs from the complete condition")
            curves = receipt["curves"]
            if (len(curves) != plan["config"]["epochs"]+1 or any(
                c["epoch"] != epoch or c["updates"] != epoch*plan["pair_counts"]["FIT"]
                or not math.isfinite(c["fit_cross_entropy"]) or c["fit_cross_entropy"] < 0
                for epoch, c in enumerate(curves))):
                raise ValueError("adapter fit does not contain the complete finite epoch curve")
            expected_status = ("COMPLETED" if curves[-1]["fit_cross_entropy"] < curves[0]["fit_cross_entropy"]
                               else "OPTIMIZATION_NOT_ESTABLISHED")
            if receipt["status"] != expected_status or set(receipt["artifacts_sha256"]) != {"model.safetensors", "predictions.json"}:
                raise ValueError("adapter optimization status or artifact list is inconsistent")
            for name, sha in receipt["artifacts_sha256"].items():
                if sha256_file(sub / name) != sha:
                    raise ValueError(f"adapter fit artifact changed: {sub / name}")
            predictions[arm] = checked(json.loads((sub / "predictions.json").read_bytes())["rows"])
            receipts.append(receipt)
        if receipts[-1]["pair_order_sha256"] != receipts[-2]["pair_order_sha256"]:
            raise ValueError("learned arms did not use the same pair order")
        results.append({"seed": seed, **summarize(predictions, plan["config"])})
    if any(r["status"] != "COMPLETED" for r in receipts) or any(r["status"] == "INCONCLUSIVE" for r in results):
        status = "INCONCLUSIVE"
    elif all(r["status"] == "ADVANCE_DEVELOPMENT_CANDIDATE" for r in results):
        status = "ADVANCE_DEVELOPMENT_CANDIDATE"
    else:
        status = "NO_CONSISTENT_DEVELOPMENT_GAIN"
    return {"schema_version": "pferi.correspondence_learning_report.1", "pipeline_version": "correspondence_learning_1",
            "status": status, "generated_at_utc": run["completed_at_utc"], "git_commit": plan["git_commit"],
            "plan_sha256": run["plan_sha256"], "run_sha256": sha256_file(folder / "run.json"),
            "config": plan["config"], "config_sha256": plan["config_sha256"],
            "input_manifest": plan["input_manifest"], "input_manifest_sha256": plan["input_manifest_sha256"],
            "implementation_sha256": plan["implementation_sha256"], "fit_completed_count": len(receipts),
            "producer_kind": plan["producer_kind"], "synthetic_fixture": plan["synthetic_fixture"],
            "seeds": results, "fits": receipts, "feature_extraction_calls": 0, "backbone_calls": 0}


def _checked_prediction_rows(plan: dict, rows: list[dict]) -> list[dict]:
    expected_queries = reference_queries(plan["pairs"])
    if ((not plan["synthetic_fixture"] and len(expected_queries) != 2240)
            or len(rows) != len(expected_queries)
            or any(any(row.get(key) != value for key, value in query.items())
                   for row, query in zip(rows, expected_queries, strict=True))):
        raise ValueError("preservation predictions do not cover the exact full cohort")
    for row in rows:
        token = row.get("target_token")
        if type(token) is not int or not 0 <= token < 1024:
            raise ValueError("preservation prediction token is outside the full grid")
        y, x = divmod(token, 32)
        xy = [(x + 0.5) / 32, (y + 0.5) / 32]
        ref, size = row["reference_xy"], row["target_size"]
        error = math.hypot((xy[0] - ref[0]) * size[0], (xy[1] - ref[1]) * size[1]) / math.hypot(*size)
        if (row.get("parent_cell") != (y // 4) * 8 + x // 4 or row.get("normalized_xy") != xy
                or row.get("normalized_native_error") != error or not math.isfinite(error)):
            raise ValueError("preservation prediction metrics disagree with the saved token")
    return rows


def _verify_run_artifacts(folder: Path, run: dict) -> None:
    artifacts = run.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("preservation run artifact hashes are missing")
    for name, expected in artifacts.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
            raise ValueError("preservation run artifact path is unsafe")
        path = folder / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"preservation run artifact changed: {name}")


def _verify_checkpoint_metadata(path: Path, expected: dict) -> None:
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = json.loads(handle.metadata()["pferi"])
    if metadata != expected:
        raise ValueError("preservation checkpoint metadata differs from its receipt")


def _validate_final_fit(plan: dict, plan_path: Path, folder: Path, run: dict,
                        arm: str, seed: int, selection_sha256: str) -> tuple[dict, list[dict]]:
    config = plan["config"]
    coefficient = json.loads((folder / "selection.json").read_bytes())["selected"][arm]
    sub = folder / "refit" / f"{arm}_{seed}"
    receipt = json.loads((sub / "fit.json").read_bytes())
    fit_pairs = [pair for pair in plan["pairs"] if pair["role"] == "FIT"]
    if (receipt.get("schema_version") != "pferi.correspondence_preservation_fit.1"
            or receipt.get("phase") != "final" or receipt.get("arm") != arm
            or receipt.get("seed") != seed or receipt.get("fold") is not None
            or receipt.get("coefficient") != coefficient
            or receipt.get("plan_sha256") != sha256_file(plan_path)
            or receipt.get("config_sha256") != plan["config_sha256"]
            or receipt.get("config") != plan["config"]
            or receipt.get("input_manifest") != plan["input_manifest"]
            or receipt.get("input_manifest_sha256") != plan["input_manifest_sha256"]
            or receipt.get("implementation_sha256") != plan["implementation_sha256"]
            or receipt.get("git_commit") != plan["git_commit"]
            or receipt.get("pipeline_version") != plan["pipeline_version"]
            or receipt.get("producer_kind") != plan["producer_kind"]
            or receipt.get("synthetic_fixture") != plan["synthetic_fixture"]
            or receipt.get("parameter_count") != config["parameter_counts"][arm]
            or receipt.get("train_pair_ids") != [pair["pair_id"] for pair in fit_pairs]
            or receipt.get("updates") != config["epochs"] * len(fit_pairs)
            or receipt.get("train_names") != config["train_names"]
            or receipt.get("selection_sha256") != selection_sha256
            or receipt.get("checkpoint_replay") != "EXACT"
            or set(receipt.get("artifacts_sha256", {})) != {"model.safetensors", "predictions.json"}):
        raise ValueError("preservation final fit receipt differs from the selected condition")
    curves = receipt.get("curves")
    if (not isinstance(curves, list) or len(curves) != config["epochs"] + 1 or any(
        not isinstance(curve, dict) or curve.get("epoch") != epoch
        or curve.get("updates") != epoch * len(fit_pairs)
        or not math.isfinite(curve.get("fit_cross_entropy", math.nan)) or curve["fit_cross_entropy"] < 0
        or not math.isfinite(curve.get("fit_joint_objective", math.nan)) or curve["fit_joint_objective"] < 0
        or (coefficient > 0 and (not math.isfinite(curve.get("fit_preservation_cross_entropy", math.nan))
                                or curve["fit_preservation_cross_entropy"] < 0))
        for epoch, curve in enumerate(curves))):
        raise ValueError("preservation final fit curve is incomplete or nonfinite")
    for curve in curves:
        expected_joint = curve["fit_cross_entropy"] + coefficient * curve.get("fit_preservation_cross_entropy", 0.0)
        if not math.isclose(curve["fit_joint_objective"], expected_joint, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("preservation final joint objective differs from its recorded components")
    if coefficient > 0 and (not math.isfinite(curves[0].get("fit_teacher_entropy", math.nan))
                            or curves[0]["fit_teacher_entropy"] < 0):
        raise ValueError("preservation final teacher entropy diagnostic is missing or nonfinite")
    checks = {"supervised_cross_entropy_decreased": curves[-1]["fit_cross_entropy"] < curves[0]["fit_cross_entropy"],
              "joint_objective_decreased": curves[-1]["fit_joint_objective"] < curves[0]["fit_joint_objective"]}
    if receipt.get("optimization_checks") != checks or receipt.get("status") != (
        "COMPLETED" if all(checks.values()) else "OPTIMIZATION_NOT_ESTABLISHED"
    ):
        raise ValueError("preservation final optimization status is inconsistent")
    metadata = receipt.get("checkpoint_metadata", {})
    if metadata != {"schema_version": "pferi.correspondence_preservation_adapter.1", "arm": arm,
                    "seed": seed, "phase": "final", "fold": None, "coefficient": coefficient,
                    "feature_dim": config["feature_dim"], "bottleneck_dim": config["bottleneck_dim"],
                    "plan_sha256": sha256_file(plan_path), "dtype": "float64",
                    "selection_sha256": selection_sha256}:
        raise ValueError("preservation final checkpoint metadata differs")
    checkpoint = sub / "model.safetensors"
    predictions_path = sub / "predictions.json"
    if (receipt["artifacts_sha256"]["model.safetensors"] != sha256_file(checkpoint)
            or receipt["artifacts_sha256"]["predictions.json"] != sha256_file(predictions_path)):
        raise ValueError("preservation final fit artifact hashes differ")
    _verify_checkpoint_metadata(checkpoint, metadata)
    rows = _checked_prediction_rows(plan, json.loads(predictions_path.read_bytes())["rows"])
    return receipt, rows


def _report_preservation(plan_path: Path, folder: Path) -> dict:
    plan = preparation.validate_plan(plan_path)
    if plan["schema_version"] != "pferi.correspondence_preservation_plan.1":
        raise ValueError("preservation report requires the preservation condition")
    run = json.loads((folder / "run.json").read_bytes())
    plan_sha256 = sha256_file(plan_path)
    if (run.get("schema_version") != "pferi.correspondence_preservation_run.1"
            or run.get("condition") != "preservation" or run.get("plan_sha256") != plan_sha256
            or run.get("pipeline_version") != plan["pipeline_version"]
            or run.get("git_commit") != plan["git_commit"]
            or run.get("config") != plan["config"]
            or run.get("config_sha256") != plan["config_sha256"]
            or run.get("input_manifest") != plan["input_manifest"]
            or run.get("implementation_sha256") != plan["implementation_sha256"]
            or run.get("input_manifest_sha256") != plan["input_manifest_sha256"]
            or run.get("producer_kind") != plan["producer_kind"]
            or run.get("synthetic_fixture") != plan["synthetic_fixture"]):
        raise ValueError("preservation run is bound to a different plan or implementation")
    _verify_run_artifacts(folder, run)
    if run.get("status") == "INCOMPLETE":
        raise ValueError("preservation run is incomplete; inspect its durable run receipt")
    selection_path = folder / "selection.json"
    if not selection_path.exists():
        if (run.get("status") != "INCONCLUSIVE" or run.get("stage") != "selection"
                or run.get("final_fit_completed_count") != 0
                or any(name in run["artifacts_sha256"] for name in ("baseline.json", "diagnostics.json"))
                or any(name.startswith("refit/") for name in run["artifacts_sha256"])):
            raise ValueError("selection receipt is missing outside a durable inconclusive selection")
        progress = run.get("selection_progress", [])
        checked = []
        by_fold = {}
        for item in progress:
            fold = next((candidate for candidate in plan["folds"] if candidate["fold"] == item["fold"]), None)
            if fold is None or item.get("status") not in ("COMPLETED", "OPTIMIZATION_NOT_ESTABLISHED"):
                raise ValueError("partial selection progress has an invalid fit")
            record = _selection_fit_record(plan, plan_sha256, folder, item["arm"], item["coefficient"], fold)
            if record["fit_path"] != item["fit_path"] or record["fit_sha256"] != item["fit_sha256"]:
                raise ValueError("partial selection progress differs from its fit receipt")
            initial = record["validation"]["initial_rows"]
            if fold["fold"] in by_fold and by_fold[fold["fold"]] != initial:
                raise ValueError("identity initialization validation differs across selection fits")
            by_fold[fold["fold"]] = initial
            checked.append({"arm": item["arm"], "coefficient": item["coefficient"],
                            "fold": item["fold"], "status": item["status"],
                            "fit_path": item["fit_path"], "fit_sha256": item["fit_sha256"],
                            "validation_path": record["validation_path"],
                            "validation_sha256": record["validation_sha256"],
                            "checkpoint_path": record["checkpoint_path"],
                            "checkpoint_sha256": record["checkpoint_sha256"],
                            "progress_path": record["progress_path"],
                            "progress_sha256": record["progress_sha256"]})
        if (run.get("selection_fit_completed_count") != len(checked)
                or run.get("fit_completed_count") != len(checked)):
            raise ValueError("partial selection fit count differs from its durable progress")
        expected_partial_artifacts = {
            path for item in checked for path in
            (item["fit_path"], item["validation_path"], item["progress_path"], item["checkpoint_path"])
        }
        if set(run["artifacts_sha256"]) != expected_partial_artifacts:
            raise ValueError("partial selection artifact set differs from its progress")
        partial = {"status": "INCONCLUSIVE", "reason": run.get("reason", "SELECTION_INCOMPLETE"),
                   "fits": checked, "candidate_scores": None}
        return {"schema_version": "pferi.correspondence_preservation_report.1",
                "pipeline_version": plan["pipeline_version"], "status": "INCONCLUSIVE",
                "plan_sha256": plan_sha256, "run_sha256": sha256_file(folder / "run.json"),
                "git_commit": plan["git_commit"], "generated_at_utc": run["completed_at_utc"],
                "config": plan["config"], "config_sha256": plan["config_sha256"],
                "input_manifest": plan["input_manifest"],
                "input_manifest_sha256": plan["input_manifest_sha256"],
                "implementation_sha256": plan["implementation_sha256"],
                "producer_kind": plan["producer_kind"], "synthetic_fixture": plan["synthetic_fixture"],
                "selection": partial, "selection_fit_completed_count": len(checked),
                "final_fit_completed_count": 0, "fit_completed_count": len(checked),
                "seeds": [], "fits": [],
                "feature_extraction_calls": 0, "backbone_calls": 0}
    selection = _preservation_selection(plan, plan_path, folder, run)
    successful_selection_fits = sum("fit" in item for item in selection["fits"])
    if run.get("selection_fit_completed_count") != successful_selection_fits:
        raise ValueError("preservation selection fit count differs from its receipt")
    base = {"schema_version": "pferi.correspondence_preservation_report.1",
            "pipeline_version": plan["pipeline_version"], "plan_sha256": plan_sha256,
            "run_sha256": sha256_file(folder / "run.json"), "config": plan["config"],
            "git_commit": plan["git_commit"], "generated_at_utc": run["completed_at_utc"],
            "config_sha256": plan["config_sha256"], "input_manifest": plan["input_manifest"],
            "input_manifest_sha256": plan["input_manifest_sha256"],
            "implementation_sha256": plan["implementation_sha256"],
            "producer_kind": plan["producer_kind"], "synthetic_fixture": plan["synthetic_fixture"],
            "selection": selection, "selection_fit_completed_count": successful_selection_fits,
            "fit_completed_count": run.get("fit_completed_count", successful_selection_fits),
            "feature_extraction_calls": 0, "backbone_calls": 0}
    if selection["status"] == "INCONCLUSIVE":
        if (run.get("status") != "INCONCLUSIVE" or run.get("final_fit_completed_count", 0)
                or any(name in run["artifacts_sha256"] for name in ("baseline.json", "diagnostics.json"))):
            raise ValueError("incomplete selection advanced into final fitting or TUNE evaluation")
        return {**base, "status": "INCONCLUSIVE", "reason": selection["decision"]["reason"],
                "final_fit_completed_count": 0, "seeds": [], "fits": []}
    if selection["decision"]["status"] == "NO_SELECTED_PRESERVATION":
        if (run.get("status") != "NO_SELECTED_PRESERVATION" or run.get("final_fit_completed_count") != 0
                or any(name in run["artifacts_sha256"] for name in ("baseline.json", "diagnostics.json"))
                or any(name.startswith("refit/") for name in run["artifacts_sha256"])):
            raise ValueError("zero or nonimproving selection has final or TUNE artifacts")
        expected_selection_artifacts = {"selection.json"} | {
            name for item in selection["fits"] for name in
            (item["fit_path"], item["validation_path"], item["progress_path"], item["checkpoint_path"])
        }
        if set(run["artifacts_sha256"]) != expected_selection_artifacts:
            raise ValueError("NO_SELECTED_PRESERVATION run has an incomplete selection artifact set")
        return {**base, "status": "NO_SELECTED_PRESERVATION",
                "reason": selection["decision"]["reason"], "selected": selection["selected"],
                "final_fit_completed_count": 0, "seeds": [], "fits": []}
    if selection["decision"]["status"] != "SELECTED_PRESERVATION":
        raise ValueError("preservation selection has an unsupported disposition")

    expected_final_count = len(plan["config"]["arms"]) * len(plan["config"]["seeds"])
    if run.get("status") == "INCONCLUSIVE":
        final_receipts = [Path(name) for name in run["artifacts_sha256"]
                          if name.startswith("refit/") and name.endswith("/fit.json")]
        if (run.get("final_fit_completed_count") != len(final_receipts)
                or run.get("fit_completed_count") != successful_selection_fits + len(final_receipts)
                or any(name in run["artifacts_sha256"] for name in ("baseline.json", "diagnostics.json"))):
            raise ValueError("inconclusive final run has an inconsistent receipt")
        for path in final_receipts:
            if len(path.parts) != 3 or path.parts[0] != "refit":
                raise ValueError("inconclusive final fit path is malformed")
            arm, seed_text = path.parts[1].rsplit("_", 1)
            if arm not in plan["config"]["arms"] or not seed_text.isdigit():
                raise ValueError("inconclusive final fit identity is malformed")
            _validate_final_fit(plan, plan_path, folder, run, arm, int(seed_text),
                                sha256_file(folder / "selection.json"))
        expected_partial_artifacts = {"selection.json"}
        for item in selection["fits"]:
            expected_partial_artifacts.update((item["fit_path"], item["validation_path"],
                                               item["progress_path"], item["checkpoint_path"]))
        for path in final_receipts:
            prefix = path.parent.as_posix()
            expected_partial_artifacts.update(f"{prefix}/{name}"
                                              for name in ("fit.json", "predictions.json",
                                                           "model.safetensors", "progress.json"))
        if set(run["artifacts_sha256"]) != expected_partial_artifacts:
            raise ValueError("inconclusive refit artifact set differs from its durable receipts")
        return {**base, "status": "INCONCLUSIVE",
                "reason": run.get("reason", run.get("error", {}).get("detail", "FINAL_FIT_INCOMPLETE")),
                "selected": selection["selected"], "final_fit_completed_count": len(final_receipts),
                "seeds": [], "fits": []}
    if (run.get("status") != "COMPLETED" or run.get("final_fit_completed_count") != expected_final_count
            or run.get("fit_completed_count") != successful_selection_fits + expected_final_count):
        raise ValueError("preservation final fit set is incomplete")
    expected_artifacts = {"selection.json", "baseline.json", "diagnostics.json"}
    for item in selection["fits"]:
        expected_artifacts.update((item["fit_path"], item["validation_path"],
                                   item["progress_path"], item["checkpoint_path"]))
    for arm in plan["config"]["arms"]:
        for seed in plan["config"]["seeds"]:
            expected_artifacts.update(f"refit/{arm}_{seed}/{name}"
                                      for name in ("fit.json", "predictions.json", "model.safetensors", "progress.json"))
    if set(run["artifacts_sha256"]) != expected_artifacts:
        raise ValueError("preservation run lacks the complete final artifact set")

    raw = _checked_prediction_rows(plan, json.loads((folder / "baseline.json").read_bytes())["rows"])
    frozen_folder = Path(plan["original_run_folder"])
    frozen_raw = json.loads((frozen_folder / "baseline.json").read_bytes())["rows"]
    if raw != frozen_raw or any(row["frozen_baseline_token"] is not None
                                and row["target_token"] != row["frozen_baseline_token"] for row in raw):
        raise ValueError("preservation raw predictions differ from the frozen original baseline")
    diagnostics = json.loads((folder / "diagnostics.json").read_bytes())
    if (diagnostics.get("schema_version") != "pferi.correspondence_preservation_diagnostics.1"
            or diagnostics.get("plan_sha256") != plan_sha256
            or diagnostics.get("selection_sha256") != sha256_file(folder / "selection.json")
            or set(diagnostics.get("seeds", {})) != {str(seed) for seed in plan["config"]["seeds"]}):
        raise ValueError("preservation teacher-response diagnostics are not bound to selection")
    fit_counts = {source: sum(pair["role"] == "FIT" and pair["source"] == source for pair in plan["pairs"])
                  for source in SUPPORTED_SOURCES}
    results, receipts = [], []
    for seed in plan["config"]["seeds"]:
        predictions = {"raw": raw}
        old_predictions = {}
        for arm in plan["config"]["arms"]:
            old_sub = frozen_folder / f"{arm}_{seed}"
            old_predictions[arm] = _checked_prediction_rows(
                plan, json.loads((old_sub / "predictions.json").read_bytes())["rows"])
            predictions[f"unregularized_{arm}"] = old_predictions[arm]
            receipt, rows = _validate_final_fit(plan, plan_path, folder, run, arm, seed,
                                                sha256_file(folder / "selection.json"))
            predictions[arm] = rows
            if arm == "linear" and selection["selected"][arm] == 0 and rows != old_predictions[arm]:
                raise ValueError("zero-coefficient final linear predictions differ from the frozen unregularized fit")
            receipts.append(receipt)
        results.append({"seed": seed, **summarize(
            predictions, plan["config"],
            arms=("raw", "linear", "bottleneck", "unregularized_linear", "unregularized_bottleneck"),
            controls=tuple(plan["config"]["comparison_arms"]), gate=True)})
        seed_diagnostics = diagnostics.get("seeds", {}).get(str(seed))
        if not isinstance(seed_diagnostics, dict):
            raise ValueError("preservation teacher-response diagnostics omit a seed")
        for arm in plan["config"]["arms"]:
            selected = next(receipt for receipt in receipts if receipt["seed"] == seed and receipt["arm"] == arm)
            if seed_diagnostics.get("selected", {}).get(arm) != selected.get("fit_teacher_response"):
                raise ValueError("selected checkpoint diagnostics differ from the final fit receipt")
        all_metrics = [*seed_diagnostics.get("selected", {}).values(),
                       *seed_diagnostics.get("unregularized", {}).values()]
        if (set(seed_diagnostics.get("selected", {})) != set(plan["config"]["arms"])
                or set(seed_diagnostics.get("unregularized", {})) != set(plan["config"]["arms"])
                or set(seed_diagnostics.get("fixed_teacher_entropy_by_source", {})) != set(SUPPORTED_SOURCES)
                or any(item.get("pairs") != plan["pair_counts"]["FIT"]
                       or set(item.get("by_source", {})) != set(SUPPORTED_SOURCES)
                       or any(item["by_source"][source].get("pairs") != fit_counts[source]
                              or not math.isfinite(item["by_source"][source].get("teacher_response_cross_entropy", math.nan))
                              or not math.isfinite(item["by_source"][source].get("teacher_entropy", math.nan))
                              or item["by_source"][source]["teacher_response_cross_entropy"] < 0
                              or item["by_source"][source]["teacher_entropy"] < 0
                              for source in SUPPORTED_SOURCES)
                       for item in all_metrics)):
            raise ValueError("preservation teacher-response diagnostics are incomplete or nonfinite")
        for source in SUPPORTED_SOURCES:
            entropies = {item["by_source"][source]["teacher_entropy"] for item in all_metrics}
            if (len(entropies) != 1 or seed_diagnostics["fixed_teacher_entropy_by_source"][source]
                    != next(iter(entropies))):
                raise ValueError("fixed teacher entropy differs across checkpoints")
    if any(receipt["status"] != "COMPLETED" for receipt in receipts):
        status = "INCONCLUSIVE"
    elif any(result["status"] == "INCONCLUSIVE" for result in results):
        status = "INCONCLUSIVE"
    elif all(result["status"] == "ADVANCE_DEVELOPMENT_CANDIDATE" for result in results):
        status = "ADVANCE_DEVELOPMENT_CANDIDATE"
    else:
        status = "NO_CONSISTENT_DEVELOPMENT_GAIN"
    return {**base, "status": status, "selected": selection["selected"],
            "final_fit_completed_count": len(receipts), "seeds": results, "fits": receipts,
            "teacher_response_diagnostics": diagnostics,
            "interpretation": "Teacher-response CE and entropy diagnose preservation only; they do not establish transfer efficacy."}


def _backbone_checked_rows(plan: dict, pairs: list[dict], rows: list[dict], fold: int) -> list[dict]:
    expected = [{**query, "fold": fold} for query in reference_queries(pairs)]
    if (len(rows) != len(expected)
            or any(any(row.get(key) != value for key, value in query.items())
                   for row, query in zip(rows, expected, strict=True))):
        raise ValueError("backbone predictions differ from the frozen validation pair graph")
    for row in rows:
        token = row.get("target_token")
        if type(token) is not int or not 0 <= token < 1024:
            raise ValueError("backbone prediction token is outside the full grid")
        y, x = divmod(token, 32)
        point = [(x + 0.5) / 32, (y + 0.5) / 32]
        ref, size = row["reference_xy"], row["target_size"]
        error = math.hypot((point[0] - ref[0]) * size[0], (point[1] - ref[1]) * size[1]) / math.hypot(*size)
        if (row.get("parent_cell") != (y // 4) * 8 + x // 4
                or row.get("normalized_xy") != point
                or row.get("normalized_native_error") != error
                or not math.isfinite(error)):
            raise ValueError("backbone prediction metrics differ from its saved token")
    return rows


def _backbone_score(rows: list[dict]) -> dict:
    if not rows:
        return {"queries": 0, "parent_cell_hits": None, "parent_cell_hit_rate": None,
                "mean_normalized_native_error": None}
    hits = sum(row["parent_cell"] == row["reference_cell"] for row in rows)
    return {"queries": len(rows), "parent_cell_hits": hits,
            "parent_cell_hit_rate": hits / len(rows),
            "mean_normalized_native_error": math.fsum(row["normalized_native_error"] for row in rows) / len(rows)}


def _backbone_checkpoint(plan: dict, plan_sha: str, arm: str, fold: int, seed: int,
                         fit: dict, path: Path) -> dict:
    metadata = fit.get("checkpoint_metadata")
    expected = {"schema_version": "pferi.correspondence_backbone_checkpoint.1",
                "arm": arm, "fold": fold, "seed": seed, "plan_sha256": plan_sha,
                "config_sha256": plan["config_sha256"],
                "implementation_sha256": plan["implementation_sha256"],
                "base_weights_sha256": plan["model_spec"]["weights"]["sha256"], "dtype": "float32"}
    with safe_open(path, framework="pt", device="cpu") as handle:
        saved_metadata = json.loads(handle.metadata()["pferi"])
        names = sorted(handle.keys())
        tensors = {name: handle.get_tensor(name) for name in names}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("backbone checkpoint header differs from its frozen fit")
    if metadata.get("parameter_names") != names or fit.get("parameter_count") != metadata.get("parameter_count"):
        raise ValueError("backbone checkpoint parameter names differ from its receipt")
    if (saved_metadata != metadata or any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
                                          for tensor in tensors.values())):
        raise ValueError("backbone checkpoint tensors or metadata are invalid")
    if arm == "bottleneck":
        dimension, bottleneck = plan["config"]["feature_dim"], plan["config"]["bottleneck_dim"]
        shapes = {"down.weight": (bottleneck, dimension), "down.bias": (bottleneck,),
                  "up.weight": (dimension, bottleneck), "up.bias": (dimension,)}
        if {name: tuple(tensor.shape) for name, tensor in tensors.items()} != shapes:
            raise ValueError("bottleneck checkpoint tensors differ from the frozen adapter")
    elif (not names or any(not name.startswith(("backbone.encoder.layer.10.",
                                                 "backbone.encoder.layer.11.",
                                                 "backbone.layernorm.")) for name in names)):
        raise ValueError("backbone checkpoint contains a frozen or unexpected parameter")
    count = sum(tensor.numel() for tensor in tensors.values())
    if count != plan["config"]["parameter_counts"][arm]:
        raise ValueError("backbone checkpoint parameter count differs from the plan")
    return metadata


def backbone_raw_baseline(plan: dict, cache_folder: Path, expected_plan_sha: str) -> tuple[list[dict], dict]:
    """Raw patch-descriptor validation rows and per-fold cross entropy on the frozen pair graph."""
    config = plan["config"]
    validation_by_fold = {record["fold"]: _backbone_fold(plan, record["fold"])[2] for record in plan["folds"]}
    all_validation = [pair for pairs in validation_by_fold.values() for pair in pairs]
    features = _backbone_features(plan, cache_folder, all_validation, "bottleneck", expected_plan_sha)
    rows, cross_entropy = [], {}
    for fold, validation_pairs in validation_by_fold.items():
        rows.extend({**row, "fold": fold} for row in evaluate(None, features, validation_pairs))
        cross_entropy[fold] = _backbone_loss(None, features, validation_pairs, config)
    return rows, cross_entropy


def _backbone_decision(config: dict, sources: list[str], fold_numbers: list[int],
                       predictions: dict, optimization_failures: list[dict]) -> dict:
    """Descriptive source, fold and single-group gate from checked out-of-group rows."""
    arms = ("raw", "bottleneck", "backbone")
    pooled, fold_primary, heldout = {}, {}, {}
    source_gate = {}
    supported = True
    for source in sources:
        primary_rows = {arm: [row for row in predictions[arm]
                              if row["source"] == source and row["landmark"] in config["train_names"]]
                        for arm in arms}
        heldout_rows = {arm: [row for row in predictions[arm]
                              if row["source"] == source and row["landmark"] in config["check_names"]]
                        for arm in arms}
        primary_metrics = {arm: _backbone_score(primary_rows[arm]) for arm in arms}
        heldout_metrics = {arm: _backbone_score(heldout_rows[arm]) for arm in arms}
        if (not primary_metrics["raw"]["queries"] or not heldout_metrics["raw"]["queries"]):
            supported = False
        pooled[source] = {"primary": primary_metrics, "heldout_guard": heldout_metrics}
        heldout[source] = {"backbone_not_worse_hits_vs_raw": (
                                heldout_metrics["backbone"]["parent_cell_hits"]
                                >= heldout_metrics["raw"]["parent_cell_hits"])
                            if heldout_metrics["raw"]["queries"] else False,
                            "backbone_not_worse_hits_vs_bottleneck": (
                                heldout_metrics["backbone"]["parent_cell_hits"]
                                >= heldout_metrics["bottleneck"]["parent_cell_hits"])
                            if heldout_metrics["bottleneck"]["queries"] else False,
                            "backbone_error_not_higher_vs_raw": (
                                heldout_metrics["backbone"]["mean_normalized_native_error"]
                                <= heldout_metrics["raw"]["mean_normalized_native_error"])
                            if heldout_metrics["raw"]["queries"] else False,
                            "backbone_error_not_higher_vs_bottleneck": (
                                heldout_metrics["backbone"]["mean_normalized_native_error"]
                                <= heldout_metrics["bottleneck"]["mean_normalized_native_error"])
                            if heldout_metrics["bottleneck"]["queries"] else False}
        heldout[source]["passed"] = all(heldout[source].values())
        source_gate[source] = {
            "backbone_strictly_more_primary_hits_vs_raw": (
                primary_metrics["backbone"]["parent_cell_hits"] > primary_metrics["raw"]["parent_cell_hits"])
                if primary_metrics["raw"]["queries"] else False,
            "backbone_strictly_more_primary_hits_vs_bottleneck": (
                primary_metrics["backbone"]["parent_cell_hits"] > primary_metrics["bottleneck"]["parent_cell_hits"])
                if primary_metrics["bottleneck"]["queries"] else False,
            "backbone_primary_error_not_higher_vs_raw": (
                primary_metrics["backbone"]["mean_normalized_native_error"]
                <= primary_metrics["raw"]["mean_normalized_native_error"])
                if primary_metrics["raw"]["queries"] else False,
            "backbone_primary_error_not_higher_vs_bottleneck": (
                primary_metrics["backbone"]["mean_normalized_native_error"]
                <= primary_metrics["bottleneck"]["mean_normalized_native_error"])
                if primary_metrics["bottleneck"]["queries"] else False,
            "heldout_guard_passed": heldout[source]["passed"],
        }
    for fold in fold_numbers:
        for source in sources:
            rows = {arm: [row for row in predictions[arm]
                          if row["fold"] == fold and row["source"] == source
                          and row["landmark"] in config["train_names"]] for arm in arms}
            metrics = {arm: _backbone_score(rows[arm]) for arm in arms}
            if not metrics["raw"]["queries"]:
                supported = False
            fold_primary[f"{fold}:{source}"] = {
                "metrics": metrics,
                "backbone_not_worse_hits_vs_raw": metrics["backbone"]["parent_cell_hits"]
                                                   >= metrics["raw"]["parent_cell_hits"]
                                                   if metrics["raw"]["queries"] else False,
                "backbone_not_worse_hits_vs_bottleneck": metrics["backbone"]["parent_cell_hits"]
                                                          >= metrics["bottleneck"]["parent_cell_hits"]
                                                          if metrics["bottleneck"]["queries"] else False,
            }
    group_deletions, group_gate_passed = {}, True
    for source in sources:
        source_rows = [row for row in predictions["raw"]
                       if row["source"] == source and row["landmark"] in config["train_names"]]
        for group in sorted({group for row in source_rows for group in row["groups"]}):
            retained = {arm: [row for row in predictions[arm]
                              if row["source"] == source and row["landmark"] in config["train_names"]
                              and group not in row["groups"]] for arm in arms}
            metrics = {arm: _backbone_score(retained[arm]) for arm in arms}
            passed = bool(metrics["raw"]["queries"] and metrics["backbone"]["parent_cell_hits"]
                          >= metrics["raw"]["parent_cell_hits"]
                          and metrics["backbone"]["parent_cell_hits"]
                          >= metrics["bottleneck"]["parent_cell_hits"])
            group_gate_passed &= passed
            group_deletions[f"{source}:{group}"] = {"omitted_group": group, "source": source,
                                                     "metrics": metrics,
                                                     "backbone_not_worse_hits_vs_both": passed}
    for values in source_gate.values():
        values["passed"] = all(values.values())
    fold_gate_passed = all(item["backbone_not_worse_hits_vs_raw"]
                           and item["backbone_not_worse_hits_vs_bottleneck"]
                           for item in fold_primary.values())
    gate = {"source_pooled_primary_passed": all(item["passed"] for item in source_gate.values()),
            "no_primary_fold_hit_regression": fold_gate_passed,
            "no_negative_single_group_omission_contrast": group_gate_passed,
            "passed": all(item["passed"] for item in source_gate.values())
                      and fold_gate_passed and group_gate_passed}
    if optimization_failures or not supported:
        status, reason = "INCONCLUSIVE", (
            "OPTIMIZATION_NOT_ESTABLISHED" if optimization_failures else "VALIDATION_SUPPORT_INSUFFICIENT")
    else:
        status = "ADVANCE_BACKBONE_DEVELOPMENT" if gate["passed"] else "NO_CONSISTENT_BACKBONE_GAIN"
        reason = None
    return {"pooled": pooled, "fold_primary": fold_primary, "heldout": heldout,
            "single_group_omission": group_deletions, "gate": gate,
            "status": status, "reason": reason}


def _report_backbone(plan_path: Path, folder: Path) -> dict:
    plan = preparation.validate_plan(plan_path, reconstruct=True)
    plan_sha = sha256_file(plan_path)
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_bytes())
    config = plan["config"]
    if (run.get("schema_version") != "pferi.correspondence_backbone_run.1"
            or run.get("condition") != "backbone" or run.get("status") == "INCOMPLETE"
            or run.get("plan_sha256") != plan_sha or run.get("config") != config
            or run.get("config_sha256") != plan["config_sha256"]
            or run.get("input_manifest") != plan["input_manifest"]
            or run.get("input_manifest_sha256") != plan["input_manifest_sha256"]
            or run.get("implementation_sha256") != plan["implementation_sha256"]
            or run.get("model_spec") != plan["model_spec"]):
        raise ValueError("backbone run is incomplete or bound to a different plan")
    if (run.get("status") != "COMPLETED" or run.get("cache_completed") is not True
            or run.get("fit_completed_count") != len(plan["folds"]) * len(config["arms"])):
        raise ValueError("backbone run lacks all required cache and fold fits")
    expected_artifacts = {"baseline.json", "cache/cache.json", "cache/features.npz", "cache/progress.json"}
    for record in plan["folds"]:
        for arm in config["arms"]:
            expected_artifacts.update(f"fold_{record['fold']}/{arm}/{name}"
                                      for name in ("fit.json", "validation.json", "predictions.json",
                                                   "model.safetensors", "progress.json"))
    if set(run.get("artifacts_sha256", {})) != expected_artifacts:
        raise ValueError("backbone run artifact set differs from the frozen condition")
    for name, expected_sha in run["artifacts_sha256"].items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha:
            raise ValueError(f"backbone run artifact changed: {name}")

    cache, _prefixes, _patches = _verify_backbone_cache(plan, folder / "cache", plan_sha)
    all_validation = []
    folds = {}
    for record in plan["folds"]:
        checked, train_pairs, validation_pairs = _backbone_fold(plan, record["fold"])
        if checked != record:
            raise ValueError("backbone fold differs from its frozen record")
        folds[record["fold"]] = (train_pairs, validation_pairs)
        all_validation.extend(validation_pairs)
    if any(pair["role"] != "FIT_VALIDATION" for pair in all_validation):
        raise ValueError("backbone report includes a non-validation role")

    raw_rows, raw_ce = backbone_raw_baseline(plan, folder / "cache", plan_sha)
    baseline = json.loads((folder / "baseline.json").read_bytes())
    if (baseline.get("schema_version") != "pferi.correspondence_backbone_baseline.1"
            or baseline.get("plan_sha256") != plan_sha
            or baseline.get("rows") != raw_rows):
        raise ValueError("saved raw backbone baseline differs from the frozen patch cache")
    predictions = {"raw": raw_rows, "bottleneck": [], "backbone": []}
    fit_summaries, optimization_failures = [], []
    record_by_fold = {record["fold"]: record for record in plan["folds"]}
    for fold, (train_pairs, validation_pairs) in folds.items():
        baseline_fold = [row for row in raw_rows if row["fold"] == fold]
        for arm in config["arms"]:
            sub = folder / f"fold_{fold}" / arm
            fit = json.loads((sub / "fit.json").read_bytes())
            validation = json.loads((sub / "validation.json").read_bytes())
            fit_path = [pair["pair_id"] for pair in train_pairs]
            validation_path = [pair["pair_id"] for pair in validation_pairs]
            if (fit.get("schema_version") != "pferi.correspondence_backbone_fit.1"
                    or fit.get("plan_sha256") != plan_sha or fit.get("config_sha256") != plan["config_sha256"]
                    or fit.get("implementation_sha256") != plan["implementation_sha256"]
                    or fit.get("model_spec") != plan["model_spec"] or fit.get("arm") != arm
                    or fit.get("fold") != fold or fit.get("seed") != config["seeds"][0]
                    or fit.get("train_groups") != record_by_fold[fold]["train_groups"]
                    or fit.get("validation_groups") != record_by_fold[fold]["validation_groups"]
                    or fit.get("train_pair_ids_sha256") != digest(fit_path)
                    or fit.get("validation_pair_ids_sha256") != digest(validation_path)
                    or fit.get("train_pair_count") != len(train_pairs)
                    or fit.get("validation_pair_count") != len(validation_pairs)
                    or fit.get("train_names") != config["train_names"]
                    or fit.get("updates") != config["epochs"] * len(train_pairs)
                    or fit.get("checkpoint_replay") != "EXACT"):
                raise ValueError("backbone fit receipt differs from its frozen fold")
            curves = fit.get("curves")
            if (not isinstance(curves, list) or len(curves) != config["epochs"] + 1 or any(
                not isinstance(curve, dict) or curve.get("epoch") != epoch
                or curve.get("updates") != epoch * len(train_pairs)
                or not math.isfinite(curve.get("fit_cross_entropy", math.nan))
                or curve["fit_cross_entropy"] < 0
                for epoch, curve in enumerate(curves))):
                raise ValueError("backbone FIT curve is incomplete or nonfinite")
            status = ("COMPLETED" if curves[-1]["fit_cross_entropy"] < curves[0]["fit_cross_entropy"]
                      else "OPTIMIZATION_NOT_ESTABLISHED")
            if fit.get("status") != status:
                raise ValueError("backbone optimization status differs from its FIT curve")
            if status != "COMPLETED":
                optimization_failures.append({"arm": arm, "fold": fold})
            if (validation.get("schema_version") != "pferi.correspondence_backbone_validation.1"
                    or validation.get("arm") != arm or validation.get("fold") != fold
                    or validation.get("initial_validation_cross_entropy") != fit.get("initial_validation_cross_entropy")
                    or validation.get("final_validation_cross_entropy") != fit.get("final_validation_cross_entropy")
                    or not math.isfinite(validation.get("final_validation_cross_entropy", math.nan))
                    or validation.get("initial_rows") != baseline_fold):
                raise ValueError("backbone initial or final validation record differs")
            if not math.isclose(validation["initial_validation_cross_entropy"], raw_ce[fold],
                                rel_tol=0, abs_tol=1e-7):
                raise ValueError("backbone initial validation differs from the raw identity baseline")
            pred_file = json.loads((sub / "predictions.json").read_bytes())
            rows = _backbone_checked_rows(plan, validation_pairs, pred_file.get("rows", []), fold)
            predictions[arm].extend(rows)
            metadata = _backbone_checkpoint(plan, plan_sha, arm, fold, config["seeds"][0],
                                            fit, sub / "model.safetensors")
            expected_fit_artifacts = {name: sha256_file(sub / name)
                                      for name in ("model.safetensors", "validation.json",
                                                   "predictions.json", "progress.json")}
            if fit.get("artifacts_sha256") != expected_fit_artifacts:
                raise ValueError("backbone fit artifact bindings differ")
            fit_summaries.append({"arm": arm, "fold": fold, "seed": fit["seed"],
                                  "status": status, "updates": fit["updates"],
                                  "curves": curves, "initial_validation_cross_entropy": raw_ce[fold],
                                  "final_validation_cross_entropy": validation["final_validation_cross_entropy"],
                                  "parameter_count": fit["parameter_count"],
                                  "parameter_names": metadata["parameter_names"],
                                  "artifacts_sha256": expected_fit_artifacts})

    sources = plan["sources"]
    arms = ("raw", "bottleneck", "backbone")
    decision = _backbone_decision(config, sources, list(folds), predictions, optimization_failures)
    primary_details = {}
    for fold, (_train, validation) in folds.items():
        for source in sources:
            for direction in DIRECTIONS:
                for name in preparation.LANDMARKS:
                    key = f"{fold}:{source}:{direction}:{name}"
                    primary_details[key] = {arm: _backbone_score([
                        row for row in predictions[arm]
                        if row["fold"] == fold and row["source"] == source
                        and row["direction"] == direction and row["landmark"] == name])
                        for arm in arms}
    run_path = folder / "run.json"
    return {"schema_version": "pferi.correspondence_backbone_report.1",
            "pipeline_version": plan["pipeline_version"],
            "status": decision["status"], "reason": decision["reason"],
            "plan_sha256": plan_sha, "run_sha256": sha256_file(run_path),
            "generated_at_utc": run["completed_at_utc"], "git_commit": plan["git_commit"],
            "config": config, "config_sha256": plan["config_sha256"],
            "input_manifest": plan["input_manifest"], "input_manifest_sha256": plan["input_manifest_sha256"],
            "implementation_sha256": plan["implementation_sha256"], "model_spec": plan["model_spec"],
            "producer_kind": plan["producer_kind"], "synthetic_fixture": plan["synthetic_fixture"],
            "sources": sources, "unsupported_sources": plan["unsupported_sources"],
            "cache": {"image_count": len(cache["image_ids"]), "first_image_full_tail_parity": "EXACT",
                      "model_calls": cache["model_calls"],
                      "feature_extraction_calls": cache["feature_extraction_calls"],
                      "runtime_versions": cache["runtime_versions"]},
            "fit_completed_count": len(fit_summaries),
            "updates": sum(item["updates"] for item in fit_summaries), "fits": fit_summaries,
            "primary_strata_by_fold_source_direction_name": primary_details,
            "pooled_by_source": decision["pooled"], "heldout_source_guard": decision["heldout"],
            "primary_fold_guard": decision["fold_primary"],
            "single_group_omission": decision["single_group_omission"],
            "gate": decision["gate"],
            "interpretation": "Provider-nominal FIT validation describes development transfer only; "
                              "it does not establish anatomical validity, independent generalization, "
                              "fixed-matcher utility, or a complete evidence model."}


def replay_original_report(plan_path: Path, folder: Path):
    from .correspondence_archive import replay_report
    completed = replay_report(plan_path, folder, preparation.IMPLEMENTATION_ARCHIVE,
                              expected_sha256=preparation.IMPLEMENTATION_ARCHIVE_SHA256,
                              timeout=preparation.CONFIG["report_max_seconds"])
    return json.loads((folder / "report.json").read_bytes()), completed


def replay_preservation_report(plan_path: Path, folder: Path):
    from .correspondence_archive import (
        PRESERVATION_ARCHIVE, PRESERVATION_ARCHIVE_SHA256, replay_report,
    )
    completed = replay_report(plan_path, folder, PRESERVATION_ARCHIVE,
                              expected_sha256=PRESERVATION_ARCHIVE_SHA256,
                              timeout=preparation.PRESERVATION_CONFIG["report_max_seconds"])
    return json.loads((folder / "report.json").read_bytes()), completed


def report(plan_path: Path, folder: Path) -> dict:
    raw_plan = json.loads(Path(plan_path).read_bytes())
    if raw_plan.get("schema_version") == "pferi.correspondence_preservation_plan.1":
        from .correspondence_archive import PRESERVATION_PLAN_SHA256
        if sha256_file(plan_path) == PRESERVATION_PLAN_SHA256:
            return replay_preservation_report(plan_path, folder)[0]
        return _report_preservation(plan_path, folder)
    if raw_plan.get("schema_version") == "pferi.correspondence_backbone_plan.1":
        return _report_backbone(plan_path, folder)
    if raw_plan.get("schema_version") == "pferi.correspondence_learning_plan.1" and not raw_plan.get("synthetic_fixture"):
        return replay_original_report(plan_path, folder)[0]
    return _report_original(plan_path, folder)
