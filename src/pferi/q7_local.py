"""Frozen Q7 local marking matches and MiewID fusion."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import expit

from pferi import flank_shortcut, q2_gate, q2_learned, q3_gate, q4_rescoring as q4, q5_development as q5, q6_heads as q6
from pferi import pair_scoring
from pferi.data.core import sha256_file
from pferi.io import _atomic_write_json


PIPELINE_VERSION = "pferi.q7_local.1"
FEATURE_SCHEMA = "pferi.q7_local_features.1"
PAIR_COUNT_SCHEMA = "pferi.q7_local_pair_counts.1"
IMAGE_SIZE = 512
MAX_KEYPOINTS = 256
MATCH_CONFIDENCE = 0.5
FEATURE_CHANNELS = ("aliked", "disk")
FEATURE_BATCH_SIZE = 8
PAIR_BATCH_SIZE = 256
_TRANSFORM = {
    "crop": "native-mask-bounding-box-rgb",
    "image_size": [IMAGE_SIZE, IMAGE_SIZE],
    "image_resampling": "BILINEAR",
    "mask_resampling": "NEAREST",
    "mask": "native-mask-bounding-box",
    "pixel_range": [0.0, 1.0],
}


_digest = pair_scoring._canonical_sha256


@lru_cache(maxsize=1)
def _cache_source():
    source = Path(__file__).resolve()
    revision = pair_scoring.current_source_revision(source.parents[2])
    revision["implementation_sha256"]["src/pferi/q7_local.py"] = sha256_file(source)
    return revision


def _kornia_version():
    try:
        return importlib.metadata.version("kornia")
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def _channels(channels):
    channels = tuple(FEATURE_CHANNELS if channels is None else channels)
    if not channels or len(set(channels)) != len(channels) or any(ch not in FEATURE_CHANNELS for ch in channels):
        raise ValueError(f"channels must be a nonempty subset of {FEATURE_CHANNELS}")
    return tuple(ch for ch in FEATURE_CHANNELS if ch in channels)


def _default_model_config(channel):
    if channel == "aliked":
        extractor = {
            "model": "aliked-n16", "weights": "Shiaoming/ALIKED/models/aliked-n16.pth",
            "max_num_keypoints": MAX_KEYPOINTS, "detection_threshold": 0.2, "nms_radius": 2,
        }
    elif channel == "disk":
        extractor = {
            "checkpoint": "depth", "weights": "cvlab-epfl/disk/depth-save.pth",
            "window_size": 5, "score_threshold": 0.0, "max_num_keypoints": MAX_KEYPOINTS,
            "selection": "stable-descending-detection-score",
        }
    else:
        raise ValueError(f"unknown local feature channel: {channel}")
    return {
        "kornia_version": _kornia_version(),
        "device": "cpu",
        "transform": _TRANSFORM,
        "extractor": extractor,
        "matcher": {"features": channel, "weights": f"cvg/LightGlue/v0.1_arxiv/{channel}_lightglue.pth"},
        "match_confidence_strictly_above": MATCH_CONFIDENCE,
    }


def _model_config(models, channel):
    model = models[channel]
    config = {**_default_model_config(channel), **model.get("config", {})}
    if "device" in model:
        config["device"] = str(model["device"])
    return config


def _state_sha256(module):
    """Identify the loaded weights even when Kornia's checkpoint URL follows a branch."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, array.dtype.str, array.shape]).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_models(channels=FEATURE_CHANNELS, device="cpu"):
    """Load only the requested pretrained local channels; this function is owner-local."""
    channels = _channels(channels)
    import torch
    from kornia.feature import ALIKED, DISK, LightGlue

    version = _kornia_version()
    if version != "0.8.3":
        raise RuntimeError(f"Q7 requires Kornia 0.8.3, found {version}")
    target = torch.device(device)
    models = {}
    for channel in channels:
        if channel == "aliked":
            extractor = ALIKED.from_pretrained(
                model_name="aliked-n16", max_num_keypoints=MAX_KEYPOINTS, device=target,
            )
        else:
            # DISK.forward defaults to n=None, avoiding kthvalue(k=0) on an empty detection.
            extractor = DISK.from_pretrained("depth", device=target)

        matcher = LightGlue(channel).to(target).eval()
        models[channel] = {
            "extractor": extractor, "matcher": matcher, "device": str(target),
            "config": {"kornia_version": version, "device": str(target),
                       "extractor_state_sha256": _state_sha256(extractor),
                       "matcher_state_sha256": _state_sha256(matcher)},
        }
    return models


def _image_cache_key(plan, image_id, channel, config, binding):
    image = plan["images"][image_id]
    return _digest({
        "pipeline_version": PIPELINE_VERSION, "image_id": image_id,
        "image_sha256": image["source_image_sha256"], "mask_sha256": image["mask_sha256"],
        "transform": _TRANSFORM, "native_crop_binding": binding,
        "channel": channel, "model_config": config,
    })


def _feature_path(folder, index):
    return Path(folder) / f"features_{index}.npz"


def _feature_record_path(folder, index):
    return Path(folder) / f"features_{index}.json"


def _pair_count_path(folder, index):
    return Path(folder) / f"pair_counts_{index}.npz"


def _pair_count_record_path(folder, index):
    return Path(folder) / f"pair_counts_{index}.json"


def _read_record(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _read_npz(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {name: np.asarray(archive[name]) for name in archive.files}
    except (OSError, ValueError, EOFError, KeyError):
        return None


def _check_channels(models, channels, need_extractor=False):
    channels = _channels(channels)
    missing = [ch for ch in channels if ch not in models]
    if missing:
        raise ValueError(f"models do not provide selected channels: {missing}")
    for channel in channels:
        model = models[channel]
        required = ("extractor", "matcher") if need_extractor else ("matcher",)
        if any(not callable(model.get(name)) for name in required):
            raise ValueError(f"models[{channel!r}] must provide callable {required}")
    return channels


def _image_keys(plan, image_ids, channels, configs, bindings):
    return {channel: [_image_cache_key(plan, image_id, channel, configs[channel], bindings.get(image_id))
                      for image_id in image_ids]
            for channel in channels}


def _expected_pair_keys(pairs, features, channels, configs):
    return {
        channel: [
            _digest({
                "pipeline_version": PIPELINE_VERSION, "pair_id": pair["pair_id"],
                "image_a": pair["image_a"], "image_b": pair["image_b"],
                "feature_a": features[pair["image_a"]][f"{channel}_cache_key"],
                "feature_b": features[pair["image_b"]][f"{channel}_cache_key"],
                "feature_result_a": features[pair["image_a"]][f"{channel}_result_sha256"],
                "feature_result_b": features[pair["image_b"]][f"{channel}_result_sha256"],
                "model_config": configs[channel], "confidence_strictly_above": MATCH_CONFIDENCE,
            })
            for pair in pairs
        ]
        for channel in channels
    }


def _mask_texts(plan, image_ids, supplied):
    if supplied is None:
        return pair_scoring._mask_texts(plan, image_ids)
    texts = {}
    for image_id in image_ids:
        text = supplied[image_id]
        if pair_scoring._sha256_text(text) != plan["images"][image_id]["mask_sha256"]:
            raise ValueError(f"mask of planned image {image_id} differs from its binding")
        texts[image_id] = text
    return texts


def prepare_crop(image_file, planned_sha256, mask_text):
    """Return the resized RGB tensor, resized mask support, and actual native crop binding."""
    from PIL import Image
    import torch

    crop, binding, mask = pair_scoring._decode_crop(Path(image_file), planned_sha256, mask_text)
    resized = crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    resized_mask = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST,
    )
    pixels = np.asarray(resized, dtype=np.uint8).copy()
    image = torch.from_numpy(pixels).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
    return image, (np.asarray(resized_mask) > 0), binding


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _feature_parts(feature):
    points = _numpy(feature["keypoints"] if isinstance(feature, dict) else feature.keypoints)
    descriptors = _numpy(feature["descriptors"] if isinstance(feature, dict) else feature.descriptors)
    scores_value = (
        feature.get("keypoint_scores", feature.get("detection_scores"))
        if isinstance(feature, dict)
        else getattr(feature, "keypoint_scores", getattr(feature, "detection_scores", None))
    )
    if scores_value is None:
        raise ValueError("local detector output is missing keypoint scores")
    scores = _numpy(scores_value)
    if points.ndim != 2 or points.shape[1] != 2 or descriptors.ndim != 2 or descriptors.shape[0] != len(points) \
            or scores.shape != (len(points),):
        raise ValueError("local detector returned misaligned keypoints, descriptors or scores")
    if any(array.dtype != np.dtype("float32") for array in (points, descriptors, scores)) \
            or not all(np.isfinite(array).all() for array in (points, descriptors, scores)):
        raise ValueError("local detector outputs must be finite float32 arrays")
    return points, descriptors, scores


def _filter_feature(feature, mask):
    points, descriptors, scores = _feature_parts(feature)
    if len(points) > MAX_KEYPOINTS:
        order = np.argsort(-scores, kind="stable")[:MAX_KEYPOINTS]
        points, descriptors, scores = points[order], descriptors[order], scores[order]
    before = len(points)
    x, y = points[:, 0], points[:, 1]
    inside = (x >= 0) & (x < IMAGE_SIZE) & (y >= 0) & (y < IMAGE_SIZE)
    candidates = np.flatnonzero(inside)
    ix, iy = np.floor(points[candidates] + 0.5).astype(np.intp).T
    on_grid = (ix < IMAGE_SIZE) & (iy < IMAGE_SIZE)
    kept = candidates[on_grid][mask[iy[on_grid], ix[on_grid]]]
    points, descriptors, scores = points[kept], descriptors[kept], scores[kept]
    return points.copy(), descriptors.copy(), scores.copy(), before, len(points)


def _empty_feature(width=0):
    return {"keypoints": np.empty((0, 2), dtype=np.float32),
            "descriptors": np.empty((0, width), dtype=np.float32),
            "scores": np.empty((0,), dtype=np.float32),
            "points_before": 0, "points_after": 0}


def _extract_feature_shard(plan, index, image_ids, output_folder, mask_texts, models, channels, configs,
                           shard_size, provenance):
    import torch

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    record_path, feature_path = _feature_record_path(output_folder, index), _feature_path(output_folder, index)
    record_path.unlink(missing_ok=True)
    started = time.perf_counter()
    timings = {"decode_seconds": 0.0, **{f"{channel}_seconds": 0.0 for channel in channels}}
    image_rows = {image_id: {"image_status": "OK", "image_error": ""} for image_id in image_ids}
    features = {channel: {image_id: {**_empty_feature(), "status": "OK", "error": ""} for image_id in image_ids}
                for channel in channels}
    bindings = {image_id: None for image_id in image_ids}
    image_root_value = plan["inputs"]["image_root"]
    image_root = Path(image_root_value.get("path") if isinstance(image_root_value, dict) else image_root_value)

    for start in range(0, len(image_ids), FEATURE_BATCH_SIZE):
        batch_ids = image_ids[start:start + FEATURE_BATCH_SIZE]
        valid_ids, tensors, masks = [], {}, {}
        for image_id in batch_ids:
            entry = plan["images"][image_id]
            began = time.perf_counter()
            try:
                tensor, mask, binding = prepare_crop(
                    image_root / entry["path"], entry["source_image_sha256"], mask_texts[image_id],
                )
            except pair_scoring._CropFailure as error:
                status = f"{error.stage.upper()}_FAILURE"
                image_rows[image_id] = {"image_status": status, "image_error": str(error)}
                for channel in channels:
                    features[channel][image_id] = {**_empty_feature(), "status": status, "error": str(error)}
            else:
                valid_ids.append(image_id)
                tensors[image_id] = tensor
                masks[image_id] = mask
                bindings[image_id] = binding
            timings["decode_seconds"] += time.perf_counter() - began
        if not valid_ids:
            continue
        for channel in channels:
            for image_id in valid_ids:
                began = time.perf_counter()
                try:
                    device = models[channel].get("device", "cpu")
                    with torch.inference_mode():
                        detected = models[channel]["extractor"](tensors[image_id].unsqueeze(0).to(device))
                    if len(detected) != 1:
                        raise ValueError(f"{channel} extractor returned {len(detected)} rows for one image")
                    points, descriptors, scores, before, after = _filter_feature(detected[0], masks[image_id])
                except Exception as error:
                    features[channel][image_id] = {
                        **_empty_feature(), "status": "EXTRACTION_FAILURE",
                        "error": f"{type(error).__name__}: {error}",
                    }
                else:
                    features[channel][image_id] = {
                        "keypoints": points, "descriptors": descriptors, "scores": scores,
                        "points_before": before, "points_after": after, "status": "OK", "error": "",
                    }
                timings[f"{channel}_seconds"] += time.perf_counter() - began

    arrays = {
        "image_ids": np.asarray(image_ids, dtype=np.str_),
        "image_status": np.asarray([image_rows[i]["image_status"] for i in image_ids], dtype=np.str_),
        "image_error": np.asarray([image_rows[i]["image_error"] for i in image_ids], dtype=np.str_),
    }
    cache_keys = _image_keys(plan, image_ids, channels, configs, bindings)
    for channel in channels:
        rows = [features[channel][image_id] for image_id in image_ids]
        lengths = np.asarray([len(row["keypoints"]) for row in rows], dtype=np.int32)
        offsets = np.r_[np.int64(0), np.cumsum(lengths, dtype=np.int64)]
        widths = [row["descriptors"].shape[1] for row in rows]
        width = max(widths, default=0)
        if any(len(row["keypoints"]) and row["descriptors"].shape[1] != width for row in rows):
            raise ValueError(f"{channel} descriptor width changed within a feature shard")
        descriptors = [
            row["descriptors"] if row["descriptors"].shape[1] == width
            else np.empty((0, width), dtype=np.float32)
            for row in rows
        ]
        arrays[f"{channel}_offsets"] = offsets
        arrays[f"{channel}_keypoints"] = (
            np.concatenate([row["keypoints"] for row in rows], axis=0)
            if offsets[-1] else np.empty((0, 2), dtype=np.float32)
        )
        arrays[f"{channel}_descriptors"] = (
            np.concatenate(descriptors, axis=0)
            if offsets[-1] else np.empty((0, width), dtype=np.float32)
        )
        arrays[f"{channel}_scores"] = (
            np.concatenate([row["scores"] for row in rows], axis=0)
            if offsets[-1] else np.empty((0,), dtype=np.float32)
        )
        arrays[f"{channel}_points_before"] = np.asarray([row["points_before"] for row in rows], dtype=np.int32)
        arrays[f"{channel}_points_after"] = lengths
        arrays[f"{channel}_status"] = np.asarray([row["status"] for row in rows], dtype=np.str_)
        arrays[f"{channel}_error"] = np.asarray([row["error"] for row in rows], dtype=np.str_)
        arrays[f"{channel}_cache_keys"] = np.asarray(cache_keys[channel], dtype=np.str_)

    write_started = time.perf_counter()
    pair_scoring._atomic_write_npz(feature_path, **arrays)
    timings["write_seconds"] = time.perf_counter() - write_started
    timings["wall_seconds"] = time.perf_counter() - started
    record = {
        "schema_version": FEATURE_SCHEMA, "pipeline_version": PIPELINE_VERSION,
        "shard_index": index, "shard_size": shard_size, "expected_image_ids": list(image_ids),
        "channels": list(channels), "model_configs": configs, "cache_keys": cache_keys, "bindings": bindings,
        "features_file": feature_path.name, "features_sha256": sha256_file(feature_path),
        "image_failures": {i: image_rows[i] for i in image_ids if image_rows[i]["image_status"] != "OK"},
        "feature_failures": {ch: {i: features[ch][i]["error"] for i in image_ids
                                  if features[ch][i]["status"] == "EXTRACTION_FAILURE"} for ch in channels},
        "timings": timings, "generated_at_utc": pair_scoring._timestamp(),
        **provenance, "input_manifest_sha256": _digest(cache_keys),
    }
    _atomic_write_json(record, record_path)
    return record


def _validate_feature_arrays(arrays, record, image_ids, channels, plan):
    n = len(image_ids)
    ids = arrays.get("image_ids")
    image_statuses, image_errors = arrays.get("image_status"), arrays.get("image_error")
    bindings = record.get("bindings", {})
    if (not isinstance(ids, np.ndarray) or not np.array_equal(ids, np.asarray(image_ids, dtype=np.str_))
            or any(not isinstance(values, np.ndarray) or values.shape != (n,)
                   for values in (image_statuses, image_errors))
            or not isinstance(bindings, dict)
            or any(image_id not in bindings for image_id in image_ids)):
        return None
    result = {}
    keys = record.get("cache_keys", {})
    configs = record.get("model_configs", {})
    if (not isinstance(keys, dict) or not isinstance(configs, dict)
            or any(channel not in keys or not isinstance(keys[channel], list) or len(keys[channel]) != n
                   or channel not in configs for channel in channels)):
        return None
    for index, image_id in enumerate(image_ids):
        row = {
            "image_id": image_id,
            "image_status": str(image_statuses[index]),
            "image_error": str(image_errors[index]),
            "binding": bindings[image_id],
        }
        for channel in channels:
            offsets = arrays.get(f"{channel}_offsets")
            points = arrays.get(f"{channel}_keypoints")
            desc = arrays.get(f"{channel}_descriptors")
            scores = arrays.get(f"{channel}_scores")
            before = arrays.get(f"{channel}_points_before")
            after = arrays.get(f"{channel}_points_after")
            status = arrays.get(f"{channel}_status")
            error = arrays.get(f"{channel}_error")
            cache_key = arrays.get(f"{channel}_cache_keys")
            channel_keys = keys.get(channel)
            if (not isinstance(offsets, np.ndarray) or offsets.shape != (n + 1,)
                    or offsets.dtype.kind not in "iu" or offsets[0] != 0 or np.any(np.diff(offsets) < 0)
                    or not isinstance(points, np.ndarray) or points.dtype != np.dtype("float32")
                    or points.shape != (int(offsets[-1]), 2)
                    or not isinstance(desc, np.ndarray) or desc.dtype != np.dtype("float32")
                    or desc.ndim != 2 or desc.shape[0] != len(points)
                    or not isinstance(scores, np.ndarray) or scores.dtype != np.dtype("float32")
                    or scores.shape != (len(points),)
                    or not np.isfinite(points).all() or not np.isfinite(desc).all() or not np.isfinite(scores).all()
                    or any(not isinstance(a, np.ndarray) or a.shape != (n,)
                           for a in (before, after, status, error, cache_key))
                    or not isinstance(channel_keys, list) or len(channel_keys) != n
                    or channel not in configs):
                return None
            binding = bindings[image_id]
            if str(image_statuses[index]) == "OK" and not isinstance(binding, dict):
                return None
            expected_key = _image_cache_key(plan, image_id, channel, configs[channel], binding)
            if (str(cache_key[index]) != expected_key or channel_keys[index] != expected_key
                    or int(after[index]) != int(offsets[index + 1] - offsets[index])
                    or int(before[index]) < int(after[index])):
                return None
            lo, hi = int(offsets[index]), int(offsets[index + 1])
            point_row, desc_row, score_row = points[lo:hi].copy(), desc[lo:hi].copy(), scores[lo:hi].copy()
            status_value, error_value = str(status[index]), str(error[index])
            if status_value == "OK" and error_value:
                return None
            result_hash = hashlib.sha256()
            for payload in (point_row.tobytes(), desc_row.tobytes(), score_row.tobytes(),
                            expected_key.encode("ascii"), status_value.encode("utf-8"),
                            error_value.encode("utf-8"), _digest(binding).encode("ascii")):
                result_hash.update(payload)
            row.update({
                f"{channel}_keypoints": point_row,
                f"{channel}_descriptors": desc_row,
                f"{channel}_scores": score_row,
                f"{channel}_points_before": int(before[index]),
                f"{channel}_points_after": int(after[index]),
                f"{channel}_status": status_value, f"{channel}_error": error_value,
                f"{channel}_cache_key": expected_key,
                f"{channel}_result_sha256": result_hash.hexdigest(),
            })
        result[image_id] = row
    return result


def _load_feature_shard(plan, folder, index, image_ids, channels, model_configs=None):
    record_path, feature_path = _feature_record_path(folder, index), _feature_path(folder, index)
    record = _read_record(record_path)
    if (record is None or record.get("schema_version") != FEATURE_SCHEMA
            or record.get("implementation_sha256") != _cache_source()["implementation_sha256"]
            or record.get("shard_index") != index or record.get("expected_image_ids") != list(image_ids)
            or not set(channels).issubset(record.get("channels", []))
            or record.get("features_file") != feature_path.name or not feature_path.is_file()
            or sha256_file(feature_path) != record.get("features_sha256")):
        return None
    configs = record.get("model_configs", {})
    if model_configs is not None and any(configs.get(ch) != model_configs[ch] for ch in channels):
        return None
    arrays = _read_npz(feature_path)
    if arrays is None:
        return None
    return _validate_feature_arrays(arrays, record, image_ids, channels, plan)


def _image_shards(plan, shard_size):
    return [plan["extraction_order"][start:start + shard_size]
            for start in range(0, len(plan["extraction_order"]), shard_size)]


def _indices(count, selected, label):
    indices = list(range(count)) if selected is None else sorted(set(selected))
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= count for i in indices):
        raise ValueError(f"{label} indices must lie in 0..{count - 1}")
    return indices


def extract_features(plan, output_folder, *, models, channels=FEATURE_CHANNELS, shard_size=8,
                     shard_indices=None, mask_texts=None, log=None):
    """Extract requested channels in atomic, resumable NPZ shards."""
    channels = _check_channels(models, channels, need_extractor=True)
    if isinstance(shard_size, bool) or not isinstance(shard_size, int) or shard_size <= 0:
        raise ValueError("feature shard size must be a positive integer")
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    shards = _image_shards(plan, shard_size)
    indices = _indices(len(shards), shard_indices, "feature shard")
    configs = {channel: _model_config(models, channel) for channel in channels}
    pending = []
    for index in indices:
        image_ids = shards[index]
        if _load_feature_shard(plan, output_folder, index, image_ids, channels, configs) is None:
            pending.append(index)
        elif log is not None:
            log(f"feature shard {index + 1}/{len(shards)}: already complete, skipped")
    if not pending:
        return []
    pending_ids = [image_id for index in pending for image_id in shards[index]]
    texts = _mask_texts(plan, pending_ids, mask_texts)
    provenance = {**_cache_source(), "config_sha256": _digest(configs)}
    records = []
    for index in pending:
        image_ids = shards[index]
        shard_texts = {image_id: texts[image_id] for image_id in image_ids}
        record = _extract_feature_shard(plan, index, image_ids, output_folder, shard_texts, models, channels,
                                        configs, shard_size, provenance)
        records.append(record)
        if log is not None:
            log(f"feature shard {index + 1}/{len(shards)}: {len(image_ids)} images, "
                f"{len(record['image_failures'])} image failures, {record['timings']['wall_seconds']:.1f} s")
    return records


def load_features(plan, output_folder, channels=None, *, shard_size=FEATURE_BATCH_SIZE, index_only=False,
                  model_configs=None):
    """Load verified cached features indexed by image ID; no model is loaded."""
    if isinstance(shard_size, bool) or not isinstance(shard_size, int) or shard_size <= 0:
        raise ValueError("feature shard size must be a positive integer")
    shards = _image_shards(plan, shard_size)
    folder = Path(output_folder)
    requested = _channels(channels) if channels is not None else None
    if requested is None and shards:
        first_record = _read_record(_feature_record_path(folder, 0))
        requested = tuple(ch for ch in FEATURE_CHANNELS
                          if first_record and ch in first_record.get("channels", []))
        if not requested:
            raise ValueError("feature shard 0 is missing or invalid")
    result = {}
    for index, image_ids in enumerate(shards):
        loaded = _load_feature_shard(plan, folder, index, image_ids, requested, model_configs)
        if loaded is None:
            raise ValueError(f"feature shard {index} is missing or invalid")
        if any(image_id in result for image_id in image_ids):
            raise ValueError("feature cache contains an image more than once")
        if index_only:
            loaded = {image: {key: value for key, value in row.items()
                              if key.endswith(("_cache_key", "_result_sha256"))}
                      for image, row in loaded.items()}
        result.update(loaded)
    if set(result) != set(plan["extraction_order"]):
        raise ValueError("feature cache does not cover the planned extraction images")
    return result


def _lightglue_features(row, channel, device):
    import torch

    keypoints = torch.as_tensor(row[f"{channel}_keypoints"], dtype=torch.float32, device=device).unsqueeze(0)
    descriptors = torch.as_tensor(row[f"{channel}_descriptors"], dtype=torch.float32, device=device).unsqueeze(0)
    return {
        "keypoints": keypoints, "descriptors": descriptors,
        "image_size": torch.tensor([[IMAGE_SIZE, IMAGE_SIZE]], dtype=torch.float32, device=device),
    }


def _one_batch(value, label):
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"LightGlue {label} must contain one pair result")
        value = value[0]
    array = _numpy(value)
    if array.ndim == 2 and array.shape[0] == 1 and label == "scores":
        array = array[0]
    elif array.ndim == 3 and array.shape[0] == 1 and label == "matches":
        array = array[0]
    return array


def match_features(models, channel, feature_a, feature_b):
    """Match two cached rows; an empty successful feature set has score/count zero."""
    if channel not in FEATURE_CHANNELS or channel not in models:
        raise ValueError(f"models do not provide channel {channel!r}")
    for row in (feature_a, feature_b):
        if row.get(f"{channel}_status") != "OK":
            message = row.get(f"{channel}_error", "")
            return {"count": -1, "status": "FEATURE_FAILURE", "seconds": 0.0, "error": message}
    if not len(feature_a[f"{channel}_keypoints"]) or not len(feature_b[f"{channel}_keypoints"]):
        return {"count": 0, "status": "OK", "seconds": 0.0, "error": ""}
    import torch

    device = models[channel].get("device", "cpu")
    started = time.perf_counter()
    try:
        data = {
            "image0": _lightglue_features(feature_a, channel, device),
            "image1": _lightglue_features(feature_b, channel, device),
        }
        with torch.inference_mode():
            output = models[channel]["matcher"](data)
        matches = _one_batch(output["matches"], "matches")
        scores = _one_batch(output["scores"], "scores")
        if matches.ndim != 2 or matches.shape[1] != 2 or scores.ndim != 1 or len(scores) != len(matches):
            raise ValueError("LightGlue returned misaligned matches and confidence scores")
        if not np.isfinite(scores).all():
            raise ValueError("LightGlue returned non-finite confidence scores")
        count = int(np.count_nonzero(scores > MATCH_CONFIDENCE))
        return {"count": count, "status": "OK", "seconds": time.perf_counter() - started, "error": ""}
    except Exception as error:
        return {
            "count": -1, "status": "MATCH_FAILURE", "seconds": time.perf_counter() - started,
            "error": f"{type(error).__name__}: {error}",
        }


def _plan_pairs(plan):
    pairs = list(plan.get("pairs", []))
    ids = [pair["pair_id"] for pair in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("Q7 plan contains duplicate pair IDs")
    return pairs


def _pair_shards(plan, shard_size):
    pairs = _plan_pairs(plan)
    return [pairs[start:start + shard_size] for start in range(0, len(pairs), shard_size)]


def _pair_cache_arrays(pairs, features, models, channels):
    arrays = {
        "pair_ids": np.asarray([pair["pair_id"] for pair in pairs], dtype=np.str_),
        "image_a": np.asarray([pair["image_a"] for pair in pairs], dtype=np.str_),
        "image_b": np.asarray([pair["image_b"] for pair in pairs], dtype=np.str_),
    }
    results = {channel: [] for channel in channels}
    for pair in pairs:
        for channel in channels:
            results[channel].append(match_features(
                models, channel, features[pair["image_a"]], features[pair["image_b"]],
            ))
    for channel in channels:
        rows = results[channel]
        arrays[f"{channel}_count"] = np.asarray([row["count"] for row in rows], dtype=np.int32)
        arrays[f"{channel}_status"] = np.asarray([row["status"] for row in rows], dtype=np.str_)
        arrays[f"{channel}_seconds"] = np.asarray([row["seconds"] for row in rows], dtype=np.float64)
        arrays[f"{channel}_error"] = np.asarray([row["error"] for row in rows], dtype=np.str_)
        for endpoint, field in (("a", "image_a"), ("b", "image_b")):
            arrays[f"{channel}_points_{endpoint}_before"] = np.asarray(
                [features[pair[field]][f"{channel}_points_before"] for pair in pairs], dtype=np.int32,
            )
            arrays[f"{channel}_points_{endpoint}_after"] = np.asarray(
                [features[pair[field]][f"{channel}_points_after"] for pair in pairs], dtype=np.int32,
            )
    return arrays


def _validate_pair_arrays(arrays, record, pairs, channels, features):
    ids = [pair["pair_id"] for pair in pairs]
    if (not np.array_equal(arrays.get("pair_ids"), np.asarray(ids, dtype=np.str_))
            or not np.array_equal(arrays.get("image_a"), np.asarray([p["image_a"] for p in pairs], dtype=np.str_))
            or not np.array_equal(arrays.get("image_b"), np.asarray([p["image_b"] for p in pairs], dtype=np.str_))):
        return None
    configs, keys = record.get("model_configs", {}), record.get("cache_keys", {})
    if (not isinstance(configs, dict) or not isinstance(keys, dict)
            or any(channel not in configs or channel not in keys for channel in channels)):
        return None
    expected_keys = _expected_pair_keys(pairs, features, channels, configs)
    result = {}
    for index, pair in enumerate(pairs):
        row = {"pair_id": pair["pair_id"], "image_a": pair["image_a"], "image_b": pair["image_b"]}
        for channel in channels:
            cache_key = expected_keys[channel][index]
            values = {name: arrays.get(f"{channel}_{name}") for name in
                      ("count", "status", "seconds", "error",
                       "points_a_before", "points_a_after", "points_b_before", "points_b_after")}
            channel_keys = keys.get(channel)
            if (any(not isinstance(value, np.ndarray) or value.shape != (len(pairs),)
                    for value in values.values())
                    or not isinstance(channel_keys, list) or len(channel_keys) != len(pairs)):
                return None
            if int(values["count"][index]) < -1 or str(values["status"][index]) not in (
                    "OK", "FEATURE_FAILURE", "MATCH_FAILURE"):
                return None
            if (str(values["status"][index]) == "OK") != (int(values["count"][index]) >= 0):
                return None
            if not np.isfinite(values["seconds"]).all() or np.any(values["seconds"] < 0):
                return None
            if channel_keys[index] != cache_key:
                return None
            row.update({
                f"{channel}_count": int(values["count"][index]),
                f"{channel}_status": str(values["status"][index]),
                f"{channel}_seconds": float(values["seconds"][index]),
                f"{channel}_error": str(values["error"][index]),
                f"{channel}_points_a_before": int(values["points_a_before"][index]),
                f"{channel}_points_a_after": int(values["points_a_after"][index]),
                f"{channel}_points_b_before": int(values["points_b_before"][index]),
                f"{channel}_points_b_after": int(values["points_b_after"][index]),
                f"{channel}_cache_key": cache_key,
                f"{channel}_result_a": features[pair["image_a"]][f"{channel}_result_sha256"],
                f"{channel}_result_b": features[pair["image_b"]][f"{channel}_result_sha256"],
                channel: float(values["count"][index]) if int(values["count"][index]) >= 0 else np.nan,
            })
        result[pair["pair_id"]] = row
    return result


def _load_pair_shard(plan, feature_rows, folder, index, pairs, channels, model_configs=None):
    record_path, count_path = _pair_count_record_path(folder, index), _pair_count_path(folder, index)
    record = _read_record(record_path)
    if (record is None or record.get("schema_version") != PAIR_COUNT_SCHEMA
            or record.get("implementation_sha256") != _cache_source()["implementation_sha256"]
            or record.get("shard_index") != index
            or record.get("expected_pair_ids") != [pair["pair_id"] for pair in pairs]
            or not set(channels).issubset(record.get("channels", []))
            or record.get("counts_file") != count_path.name or not count_path.is_file()
            or sha256_file(count_path) != record.get("counts_sha256")):
        return None
    configs = record.get("model_configs", {})
    if model_configs is not None and any(configs.get(ch) != model_configs[ch] for ch in channels):
        return None
    arrays = _read_npz(count_path)
    return None if arrays is None else _validate_pair_arrays(arrays, record, pairs, channels, feature_rows)


def match_pair_counts(plan, feature_folder, output_folder, *, models, channels=FEATURE_CHANNELS,
                      shard_size=PAIR_BATCH_SIZE, feature_shard_size=FEATURE_BATCH_SIZE,
                      pair_indices=None, log=None):
    """Cache each planned main-pair count once for reuse across folds."""
    channels = _check_channels(models, channels)
    if isinstance(shard_size, bool) or not isinstance(shard_size, int) or shard_size <= 0:
        raise ValueError("pair shard size must be a positive integer")
    configs = {channel: _model_config(models, channel) for channel in channels}
    read_start = time.perf_counter()
    feature_rows = load_features(plan, feature_folder, channels, shard_size=feature_shard_size, model_configs=configs)
    feature_read_seconds = time.perf_counter() - read_start
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    shards = _pair_shards(plan, shard_size)
    indices = _indices(len(shards), pair_indices, "pair shard")
    provenance = {**_cache_source(), "config_sha256": _digest(configs)}
    records = []
    for index in indices:
        pairs = shards[index]
        if _load_pair_shard(plan, feature_rows, output_folder, index, pairs, channels, configs) is not None:
            if log is not None:
                log(f"pair shard {index + 1}/{len(shards)}: already complete, skipped")
            continue
        record_path = _pair_count_record_path(output_folder, index)
        record_path.unlink(missing_ok=True)
        started = time.perf_counter()
        arrays = _pair_cache_arrays(pairs, feature_rows, models, channels)
        cache_keys = _expected_pair_keys(pairs, feature_rows, channels, configs)
        count_path = _pair_count_path(output_folder, index)
        pair_scoring._atomic_write_npz(count_path, **arrays)
        record = {
            "schema_version": PAIR_COUNT_SCHEMA, "pipeline_version": PIPELINE_VERSION,
            "shard_index": index, "shard_size": shard_size,
            "expected_pair_ids": [pair["pair_id"] for pair in pairs],
            "channels": list(channels), "model_configs": configs, "cache_keys": cache_keys,
            "counts_file": count_path.name, "counts_sha256": sha256_file(count_path),
            "timings": {
                **{f"{channel}_seconds": float(arrays[f"{channel}_seconds"].sum()) for channel in channels},
                "feature_cache_read_seconds": feature_read_seconds if not records else 0.,
                "wall_seconds": time.perf_counter() - started,
            },
            "generated_at_utc": pair_scoring._timestamp(), **provenance, "input_manifest_sha256": _digest(cache_keys),
        }
        _atomic_write_json(record, record_path)
        records.append(record)
        if log is not None:
            log(f"pair shard {index + 1}/{len(shards)}: {len(pairs)} pairs, "
                f"{record['timings']['wall_seconds']:.1f} s")
    return records


def load_pair_counts(plan, feature_folder, pair_folder, channels=None, *, pair_shard_size=PAIR_BATCH_SIZE,
                     feature_shard_size=FEATURE_BATCH_SIZE, model_configs=None):
    """Load verified pair counts indexed by pair ID; no matcher is loaded."""
    channels = _channels(channels)
    features = load_features(plan, feature_folder, channels, shard_size=feature_shard_size,
                             index_only=True, model_configs=model_configs)
    shards = _pair_shards(plan, pair_shard_size)
    result = {}
    for index, pairs in enumerate(shards):
        loaded = _load_pair_shard(plan, features, pair_folder, index, pairs, channels, model_configs)
        if loaded is None:
            raise ValueError(f"pair-count shard {index} is missing or invalid")
        if result.keys() & loaded.keys():
            raise ValueError("pair-count cache contains a pair more than once")
        result.update(loaded)
    if set(result) != {pair["pair_id"] for pair in _plan_pairs(plan)}:
        raise ValueError("pair-count cache does not cover every planned pair")
    return result


def fit_map(values, labels):
    """Class-balanced PAV with monotone cubic interpolation and constant tails."""
    x, y = np.asarray(values, dtype=float), np.asarray(labels, dtype=bool)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or not (y.any() and (~y).any()):
        raise ValueError("Q7 calibration requires finite aligned values from both identity classes")
    grid = np.unique(x)
    p = q2_gate.isotonic_predict(q2_gate.isotonic_fit(x, y), grid)
    # Constant per-class weights multiply every block's odds by the same factor.
    # Thus PAV pools the same blocks before and after class balancing.
    positive = p * (~y).sum()
    levels = positive / (positive + (1 - p) * y.sum())
    if grid.size == 1:
        return lambda v: np.where(np.isnan(v), np.nan, levels[0])
    curve = PchipInterpolator(grid, levels)
    return lambda v: curve(np.clip(v, grid[0], grid[-1]))


def routed_scores(table, global_values, calibrated_locals):
    """Use raw scores outside SAME_FLANK and calibrated global on technical failure."""
    channels = np.column_stack([global_values, *calibrated_locals])
    mean = np.mean(channels, axis=1)
    return np.where(table.category == q6.SAME, np.where(np.isfinite(mean), mean, global_values), table.score)


def decision(intervals, operating):
    references = ("raw", "residual")
    ranking = all(q6.primary_decision(intervals[r]["equal_recall_fmr"], intervals[r]["auc"], 0)
                  == "ADOPTED" for r in references)
    fusion = operating["fusion"]
    improved = (ranking and fusion["operating_recall"] >= operating["raw"]["operating_recall"]
                and all(fusion["operating_fmr"] < operating[r]["operating_fmr"] for r in references))
    return {"ranking": "RANKING_IMPROVEMENT" if ranking else "INCONCLUSIVE",
            "decision": "OPERATING_IMPROVEMENT" if improved else "RANKING_ONLY" if ranking else "INCONCLUSIVE"}


def _count_arrays(data, counts, channels, *, holdout=False):
    plan, _, records, pairs, table = data
    if not holdout:
        q6._require_development(plan["images"], pairs)
    if not np.array_equal(table.pair_id, [p["pair_id"] for p in pairs]):
        raise ValueError("Q7 pair IDs differ from table order")
    if not np.array_equal(np.asarray(q2_gate.CATEGORIES)[table.category],
                          flank_shortcut.most_probable_categories(pairs, records)):
        raise ValueError("Q7 categories disagree with S1 predictions")
    same = table.category == q6.SAME
    if set(counts) != set(table.pair_id[same]):
        raise ValueError("Q7 requires a cached result for every eligible main pair")
    arrays = {}
    for name in channels:
        a = np.full(len(pairs), np.nan)
        a[same] = [counts[p][name] for p in table.pair_id[same]]
        observed = a[~np.isnan(a)]
        if not np.all((observed >= 0) & (observed <= MAX_KEYPOINTS) & (observed == np.floor(observed))):
            raise ValueError(f"invalid successful {name} correspondence count")
        arrays[name] = a
    return arrays


def _calibrate(table, train, values, *, local=False):
    use = train & (table.category == q6.SAME) & np.isfinite(values)
    if local and np.unique(table.same[use]).size < 2:
        return np.full(len(table), np.nan)
    return fit_map(values[use], table.same[use])(values)


def _baselines(data, fit_ids, pairs, raw, seed):
    plan, features, records, _, _ = data
    eligible, identity, side = q6._fit_rows(plan, features, records, fit_ids)
    head = q5.train_head(plan, features, records, fit_ids, seed=seed)
    _, vectors, a, b = q4._pair_feature_matrix(features, pairs)
    mean = head["mean"]
    heads = q6._fit_heads(eligible - mean, eligible, identity, side, vectors, a, b, raw, seed=seed)
    return (q6._pair_residual_scores(vectors, a, b, *heads["residual"]),
            q4._projected_pair_scores(vectors - mean, head["flank_aware"], a, b))


def _rotation_scores(data, counts, fit_folds, seed):
    _, _, _, pairs, table = data
    train_ids = sorted(i for fold in fit_folds for i in fold)
    train = q6._within(table, train_ids)
    residual, incumbent = _baselines(data, train_ids, pairs, table.score, seed)
    oof = np.full(len(pairs), np.nan)
    for j, held in enumerate(fit_folds):
        use = q6._within(table, held) & (table.category == q6.SAME)
        if use.any():
            inner_fit = sorted(set(train_ids).difference(held))
            oof[use], _ = _baselines(data, inner_fit, [pairs[i] for i in np.flatnonzero(use)],
                                     table.score[use], seed - 3 + j)
    global_cal = _calibrate(table, train, table.score)
    local = {k: _calibrate(table, train, v, local=True) for k, v in counts.items()}
    scores = {"raw": table.score, "q4": incumbent, "residual": residual,
              "global_only": routed_scores(table, global_cal, []),
              "fusion": routed_scores(table, global_cal, local.values())}
    for k, v in local.items():
        scores["global_plus_" + k] = routed_scores(table, global_cal, [v])
    local_matrix = np.column_stack(list(local.values()))
    complete = (table.category == q6.SAME) & np.isfinite(local_matrix).all(axis=1)
    scores["local_only"] = scores["global_only"].copy()
    scores["local_only"][complete] = local_matrix[complete].mean(axis=1)
    valid = np.isfinite(oof)
    if np.unique(table.same[valid]).size == 2:
        adapter_map = fit_map(oof[valid], table.same[valid])
        scores["fusion_plus_adapter"] = routed_scores(table, global_cal, [*local.values(), adapter_map(residual)])
    else:
        scores["fusion_plus_adapter"] = np.where(table.category == q6.SAME, np.nan, table.score)

    # Fit the descriptive stack on within-inner-fold pairs only. Both endpoints were held out.
    design = np.column_stack([table.score, *counts.values(), oof])
    use = valid & complete
    y = table.same[use]
    if not y.any() or not (~y).any():
        scores["ridge_logistic"] = np.where(table.category == q6.SAME, np.nan, table.score)
        return scores, "INSUFFICIENT_COMPLETE_OOF_CLASSES"
    mean, sd = design[use].mean(axis=0), design[use].std(axis=0)
    scale = np.where(sd > 0, sd, 1.)
    head = q2_learned.fit_pair_head((design[use] - mean) / scale, y, lam=0.01, class_balanced=True)
    if not head.converged:
        scores["ridge_logistic"] = np.where(table.category == q6.SAME, np.nan, table.score)
        return scores, "OPTIMIZATION_FAILURE"
    design[:, -1] = residual
    scores["ridge_logistic"] = scores["global_only"].copy()
    scores["ridge_logistic"][complete] = expit(((design[complete] - mean) / scale) @ head.weights + head.bias)
    return scores, "FITTED"


def _local_diagnostics(table, counts, subset):
    eligible = subset & (table.category == q6.SAME)
    rows = {}
    for name, a in counts.items():
        observed = eligible & np.isfinite(a)
        genuine = observed & table.same
        zeros = int(np.sum(genuine & (a == 0)))
        rows[name] = {"eligible": int(eligible.sum()), "failures": int((eligible & ~observed).sum()),
                      "stranger_successful": int((observed & ~table.same).sum()),
                      "genuine_successful": int(genuine.sum()), "genuine_zero": zeros,
                      "genuine_zero_fraction": q2_gate._ratio(zeros, genuine.sum())}
    matrix = np.column_stack(list(counts.values()))
    success = eligible & np.isfinite(matrix).all(axis=1)
    genuine = success & table.same
    zeros = int(np.sum(genuine & (matrix == 0).all(axis=1)))
    rows["joint"] = {"eligible": int(eligible.sum()), "failures": int((eligible & ~success).sum()),
                     "genuine_successful": int(genuine.sum()), "genuine_zero": zeros,
                     "genuine_zero_fraction": q2_gate._ratio(zeros, genuine.sum())}
    return rows


def _stratum_metrics(table, scores, rules, use):
    use = use & (table.category == q6.SAME)
    weights = np.ones((1, np.count_nonzero(use)))
    result = {}
    for name, values in scores.items():
        rule = rules[name]
        valid = np.isfinite(values[use])
        point = q6._metrics_rows(values[use][valid], table.same[use][valid], table.score[use][valid], weights[:, valid],
                                 rule["threshold"], rule["boundary_accept_fraction"])
        result[name] = q6._report_metrics(point)
    return {"same_flank_pairs": int(use.sum()), "genuine": int((use & table.same).sum()), "metrics": result}


def evaluate(data, groups, counts, channels, *, holdout=False):
    plan, _, _, pairs, table = data
    local = _count_arrays(data, counts, channels, holdout=holdout)
    if holdout:
        roles = {role: sorted({v["identity"] for v in plan["images"].values()
                               if v["role"] == role and v["representative"]})
                 for role in ("FIT", "TUNE", "HOLDOUT")}
        train_ids = set(roles["FIT"])
        inner = q3_gate.partition_groups([g for g in groups if set(g) <= train_ids],
                                         np.random.default_rng(q6.SEED), (1/3,) * 3)
        if set(i for fold in inner for i in fold) != train_ids:
            raise ValueError("Q7 inner folds do not cover the frozen FIT identities")
        splits = [(inner, roles["TUNE"], roles["HOLDOUT"])]
    else:
        folds = q6.make_folds(groups)
        splits = [([folds[k] for k in range(5) if k not in (j, (j+1) % 5)],
                   folds[(j+1) % 5], folds[j]) for j in range(5)]
    traps = q2_gate.same_trap_mask(pairs, plan["images"])
    rows, samples = [], []
    for j, (fitting, calibration, evaluation) in enumerate(splits):
        seed = q6.SEED + 4*j + 3
        scores, ridge_status = _rotation_scores(data, local, fitting, seed)
        cal, ev = (q6._within(table, ids) for ids in (calibration, evaluation))
        sub = q2_gate._subset(table, ev)
        sub_scores = {k: v[ev] for k, v in scores.items()}
        estimates, rules = q6.fold_estimates(sub, sub_scores, evaluation, seed=seed, replicates=q6.REPLICATES,
                                             calibration=(q2_gate._subset(table, cal),
                                                          {k: v[cal] for k, v in scores.items()}))
        samples.append({k: estimates[k, k] for k in scores})
        rows.append({"rotation": j, "seed": seed, "fit_folds": fitting, "calibration": calibration,
                     "evaluation": evaluation, "thresholds": rules, "ridge_status": ridge_status,
                     "metrics": {k: q6._report_metrics(v) for k, v in samples[-1].items()},
                     "fitting_local": _local_diagnostics(table, local, q6._within(table, [i for fold in fitting for i in fold])),
                     "local": _local_diagnostics(table, local, ev),
                     "trap_strata": {k: _stratum_metrics(sub, sub_scores, rules, mask)
                                    for k, mask in (("same_trap", traps[ev]), ("different_trap", ~traps[ev]))}})
    means = {k: np.mean([s[k] for s in samples], axis=0) for k in samples[0]}
    summary = {k: q6._report_metrics(v) for k, v in means.items()}
    contrasts = {k: q6._report_metrics(means["fusion"] - means[k], bootstrap=True)
                 for k in ("raw", "residual", "q4")}
    intervals = {k: {m: c["interval_95"] for m, c in v.items()} for k, v in contrasts.items()}
    adverse = {k: [m for m, bound, sign in (("equal_recall_fmr", 0, 1), ("auc", 1, -1))
                   if v[m] is not None and sign*v[m][bound] > 0] for k, v in intervals.items()}
    return {**decision(intervals, summary), "adverse_ranking": adverse, "rotations": rows,
            "population": "held-out development evaluation" if holdout else "FIT and TUNE",
            "replicates": q6.REPLICATES, "summary": summary, "fusion_minus_comparator": contrasts,
            "local_counts": _local_diagnostics(table, local, ev if holdout else np.ones(len(table), bool)),
            "ridge": {"lambda": 0.01, "class_balanced": True, "inputs": ["raw", *channels, "oof_residual"],
                      "standardization": "fitting rows only"}}


def gate(data, groups, counts, channels):
    from scripts import q5_development as protocol

    table = data[-1]
    local = _count_arrays(data, counts, channels)
    rows = []
    for j, (fitting, selection, evaluation) in enumerate(protocol.partitions(groups, protocol.FORMAL_PARTITIONS)):
        train, select, ev = (q6._within(table, ids) for ids in (fitting, selection, evaluation))
        global_cal = _calibrate(table, train, table.score)
        mapped = [_calibrate(table, train, v, local=True) for v in local.values()]
        fused = routed_scores(table, global_cal, mapped)
        # Q5 accepts high support for the raw proposal on either branch.
        value = np.where(table.proposal_same, fused, 1 - fused)
        review = (table.category == q6.SAME) & ~np.isfinite(np.column_stack(mapped)).all(axis=1)
        usable = select & ~review
        seed = protocol.SEED + j
        draws = q5._bootstrap_multiplicity(selection, seed=seed, replicates=q5.SELECTION_REPLICATES)
        if usable.any():
            rule = q5.robust_select_rule(value[usable], q2_gate._subset(table, usable), draws, selection)
        else:
            rule = {"status": q2_gate.INFEASIBLE, "reason": "NO_USABLE_SELECTION_PAIRS"}
        row = {"partition": j + 1, "seed": seed, "fit_ids": fitting, "selection_ids": selection,
               "evaluation_ids": evaluation, "rule": rule}
        for role, mask in (("selection", select), ("evaluation", ev)):
            sub = q2_gate._subset(table, mask)
            accept = q2_gate.accepted(q2_gate.POSTERIOR, rule, value[mask], sub) & ~review[mask]
            row[role] = {**q3_gate.metrics(sub.same, sub.proposal_same, accept),
                         "technical_reviews": int(review[mask].sum())}
        rows.append(row)
    # Apply the same Q5 exceedance denominators, quartiles and inclusive freeze bounds to one candidate.
    coverage = [r["evaluation"]["coverage"] for r in rows]
    q1, median, q3 = np.percentile(coverage, [25, 50, 75])
    summary = {"coverage": {"q1": q1, "median": median, "q3": q3},
               "no_rule_partitions": sum(r["rule"]["status"] == q2_gate.INFEASIBLE for r in rows)}
    passes = median >= q5.FREEZE_COVERAGE
    for metric, limit in (("false_merge_rate", q2_gate.FMR_LIMIT), ("false_split_rate", q2_gate.FSR_LIMIT)):
        rates = [r["evaluation"][metric] for r in rows if r["evaluation"][metric] is not None]
        above = sum(v > limit for v in rates)
        fraction = above / len(rows)
        summary[metric] = {"limit": limit, "defined": len(rates), "undefined": len(rows) - len(rates),
                           "exceeded": above, "fraction_of_partitions_above": fraction}
        passes = passes and fraction <= q5.FREEZE_EXCEEDANCE_FRACTION
    return {"partitions": rows, "summary": summary, "freeze_decision":
            "FROZEN" if passes else "BELOW_LIMIT_NOT_REACHED_IN_DEVELOPMENT"}
