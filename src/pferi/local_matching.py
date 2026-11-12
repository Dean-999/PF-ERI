"""Local-checkpoint XFeat extraction and sparse pair matching."""

import math
from numbers import Integral, Real

XFEAT_METHOD_VERSION = "pferi.xfeat_sparse.1"
XFEAT_UPSTREAM_COMMIT = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
SMNN_METHOD_VERSION = "pferi.xfeat_smnn_ratio.1"


def _validate_real_range(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and in [{minimum}, {maximum}]")


def load_xfeat(checkpoint, *, top_k=4096, detection_threshold=0.05):
    """Construct XFeat from a local checkpoint with validated extraction settings."""
    if isinstance(top_k, bool) or not isinstance(top_k, Integral):
        raise TypeError("top_k must be a positive integer")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")
    _validate_real_range(detection_threshold, "detection_threshold", 0.0, 1.0)

    from pathlib import Path

    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"XFeat checkpoint is not a local file: {checkpoint}")

    from ._vendor.xfeat.xfeat import XFeat

    return XFeat(
        weights=str(checkpoint), top_k=top_k, detection_threshold=detection_threshold,
    )


def extract_xfeat_features(extractor, crops):
    """Extract one reusable native-coordinate XFeat record per delivered RGB crop."""
    import numpy as np
    import torch
    from PIL import Image

    if not isinstance(crops, list) or not crops:
        raise ValueError("XFeat extraction requires a nonempty list of PIL RGB crops")

    records = []
    for crop in crops:
        if not isinstance(crop, Image.Image):
            raise TypeError("XFeat crops must be PIL images")
        if crop.mode != "RGB" or crop.width < 32 or crop.height < 32:
            raise ValueError("XFeat crops must be RGB and at least 32x32 pixels")

        pixels = np.asarray(crop, dtype=np.float32) / np.float32(255.0)
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
        output = extractor.detectAndCompute(tensor)
        if not isinstance(output, list) or len(output) != 1 or not isinstance(output[0], dict):
            raise ValueError("XFeat detectAndCompute must return one feature dictionary per crop")

        item = output[0]
        fields = {}
        for name, shape in (
            ("keypoints", (None, 2)),
            ("scores", (None,)),
            ("descriptors", (None, 64)),
        ):
            value = item.get(name)
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise TypeError(f"XFeat {name} must be a floating-point torch.Tensor")
            if value.ndim != len(shape) or any(
                expected is not None and actual != expected
                for actual, expected in zip(value.shape, shape)
            ):
                raise ValueError(f"XFeat {name} must have shape N by its declared dimensions")
            if not torch.isfinite(value).all():
                raise ValueError(f"XFeat {name} must be finite")
            fields[name] = value.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            if not np.isfinite(fields[name]).all():
                raise ValueError(f"XFeat {name} must remain finite as float32")

        count = len(fields["keypoints"])
        if len(fields["scores"]) != count or len(fields["descriptors"]) != count:
            raise ValueError("XFeat scores, keypoints, and descriptors must have equal length")
        keypoints = fields["keypoints"]
        if ((keypoints[:, 0] < 0).any() or (keypoints[:, 0] >= crop.width).any()
                or (keypoints[:, 1] < 0).any() or (keypoints[:, 1] >= crop.height).any()):
            raise ValueError("XFeat keypoints must be inside the delivered crop's native bounds")

        records.append({
            "method_version": XFEAT_METHOD_VERSION,
            "upstream_commit": XFEAT_UPSTREAM_COMMIT,
            "coordinate_frame": "DELIVERED_CROP_XY",
            "native_size": [crop.width, crop.height],
            **fields,
        })
    return records


def _pair_result(status, left, right, pair_indices, left_points, right_points, scores):
    return {
        "method_version": XFEAT_METHOD_VERSION,
        "upstream_commit": XFEAT_UPSTREAM_COMMIT,
        "coordinate_frame": "DELIVERED_CROP_XY",
        "status": status,
        "left_native_size": list(left["native_size"]),
        "right_native_size": list(right["native_size"]),
        "pair_indices": pair_indices,
        "left_keypoints": left_points,
        "right_keypoints": right_points,
        "upstream_cosine_scores": scores,
    }


def match_xfeat_features(extractor, left, right, *, min_cossim=0.82):
    """Match trusted extraction records; min_cossim <= 0 disables upstream cutoff filtering.

    Scores are the selected descriptor dot products used by upstream matching. Upstream
    XFeat normalizes descriptors, so these are cosine similarities, not calibrated confidence.
    Empty results are not anatomical absence or identity labels.
    """
    _validate_real_range(min_cossim, "min_cossim", -1.0, 1.0)
    import numpy as np

    empty_pairs = np.empty((0, 2), dtype=np.int64)
    empty_points = np.empty((0, 2), dtype=np.float32)
    empty_scores = np.empty((0,), dtype=np.float32)
    if len(left["keypoints"]) == 0 or len(right["keypoints"]) == 0:
        return _pair_result(
            "NO_KEYPOINTS", left, right, empty_pairs, empty_points.copy(),
            empty_points.copy(), empty_scores,
        )

    import torch

    left_descriptors = torch.as_tensor(left["descriptors"], device=extractor.dev)
    right_descriptors = torch.as_tensor(right["descriptors"], device=extractor.dev)
    indices = extractor.match(left_descriptors, right_descriptors, min_cossim=min_cossim)
    if (not isinstance(indices, tuple) or len(indices) != 2
            or any(not isinstance(index, torch.Tensor) for index in indices)):
        raise TypeError("XFeat match must return a pair of torch index tensors")
    left_indices, right_indices = indices
    if (left_indices.ndim != 1 or right_indices.ndim != 1
            or left_indices.shape != right_indices.shape
            or left_indices.dtype != torch.long or right_indices.dtype != torch.long):
        raise ValueError("XFeat match indices must be equal-length one-dimensional int64 tensors")
    if (left_indices.numel() and (
            (left_indices < 0).any() or (left_indices >= len(left["keypoints"])).any()
            or (right_indices < 0).any() or (right_indices >= len(right["keypoints"])).any())):
        raise ValueError("XFeat match returned an out-of-range feature index")

    if left_indices.numel() == 0:
        return _pair_result(
            "NO_MATCHES", left, right, empty_pairs, empty_points.copy(),
            empty_points.copy(), empty_scores,
        )

    scores = (left_descriptors[left_indices] * right_descriptors[right_indices]).sum(dim=1)
    scores = scores.detach().cpu().numpy().astype(np.float32, copy=True)
    if not np.isfinite(scores).all():
        raise ValueError("XFeat matched upstream cosine scores must be finite")
    left_indices = left_indices.detach().cpu().numpy()
    right_indices = right_indices.detach().cpu().numpy()
    return _pair_result(
        "MATCHED", left, right, np.column_stack((left_indices, right_indices)),
        left["keypoints"][left_indices].copy(), right["keypoints"][right_indices].copy(),
        scores,
    )


def match_smnn_xfeat_features(left, right, *, ratio_threshold=0.95):
    """Match trusted XFeat records with Kornia's symmetric nearest-neighbor ratio.

    `distance_ratios` reports the larger directional L2 ratio. Results contain
    selected matches only, not a complete ambiguity map or identity labels.
    """
    _validate_real_range(ratio_threshold, "ratio_threshold", 0.0, 1.0)
    import numpy as np

    empty_pairs = np.empty((0, 2), dtype=np.int64)
    empty_points = np.empty((0, 2), dtype=np.float32)
    empty_ratios = np.empty((0,), dtype=np.float32)
    left_descriptors = left["descriptors"]
    right_descriptors = right["descriptors"]
    if len(left_descriptors) < 2 or len(right_descriptors) < 2:
        status = "INSUFFICIENT_NEIGHBORS"
        pair_indices, left_points, right_points, ratios = (
            empty_pairs, empty_points.copy(), empty_points.copy(), empty_ratios,
        )
    else:
        import torch

        from ._vendor.kornia_matching.matching import match_smnn

        left_tensor = torch.as_tensor(left_descriptors, dtype=torch.float32, device="cpu")
        right_tensor = torch.as_tensor(right_descriptors, dtype=torch.float32, device="cpu")
        distance_ratios, indices = match_smnn(left_tensor, right_tensor, ratio_threshold)
        pair_indices = indices.detach().cpu().numpy().copy()
        ratios = distance_ratios.detach().cpu().numpy().reshape(-1).copy()
        if indices.numel() == 0:
            status = "NO_MATCHES"
            left_points, right_points = empty_points.copy(), empty_points.copy()
        else:
            status = "MATCHED"
            left_points = left["keypoints"][pair_indices[:, 0]].copy()
            right_points = right["keypoints"][pair_indices[:, 1]].copy()

    return {
        "method_version": SMNN_METHOD_VERSION,
        "coordinate_frame": "DELIVERED_CROP_XY",
        "status": status,
        "left_native_size": list(left["native_size"]),
        "right_native_size": list(right["native_size"]),
        "pair_indices": pair_indices,
        "left_keypoints": left_points,
        "right_keypoints": right_points,
        "distance_ratios": ratios,
    }
