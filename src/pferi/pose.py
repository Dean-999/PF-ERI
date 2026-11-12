"""Thin AnimalPose20 adapter; it does not identify a particular runtime or checkpoint."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image


POSE_METHOD_VERSION = "pferi.animalpose20_adapter.1"
ANIMALPOSE_KEYPOINT_NAMES = (
    "L_Eye", "R_Eye", "L_EarBase", "R_EarBase", "Nose", "Throat",
    "TailBase", "Withers", "L_F_Elbow", "R_F_Elbow", "L_B_Elbow",
    "R_B_Elbow", "L_F_Knee", "R_F_Knee", "L_B_Knee", "R_B_Knee",
    "L_F_Paw", "R_F_Paw", "L_B_Paw", "R_B_Paw",
)


def _validate_animalpose_model(model) -> None:
    dataset_meta = getattr(model, "dataset_meta", None)
    if isinstance(dataset_meta, Mapping):
        keypoint_id2name = dataset_meta.get("keypoint_id2name")
    else:
        keypoint_id2name = getattr(dataset_meta, "keypoint_id2name", None)

    if (not isinstance(keypoint_id2name, Mapping)
            or set(keypoint_id2name) != set(range(len(ANIMALPOSE_KEYPOINT_NAMES)))
            or tuple(keypoint_id2name[index]
                     for index in range(len(ANIMALPOSE_KEYPOINT_NAMES)))
            != ANIMALPOSE_KEYPOINT_NAMES):
        raise ValueError(
            "model dataset_meta.keypoint_id2name must match the ordered AnimalPose20 taxonomy"
        )

    try:
        bgr_to_rgb = model.cfg["model"]["data_preprocessor"]["bgr_to_rgb"]
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(
            "model cfg must declare model.data_preprocessor.bgr_to_rgb"
        ) from error
    if bgr_to_rgb is not True:
        raise ValueError("model cfg model.data_preprocessor.bgr_to_rgb must be True")


def load_animalpose(config_path, checkpoint_path, *, device="cpu"):
    """Load MMPose from explicit local files and require its exact AnimalPose20 taxonomy."""
    config = Path(config_path).expanduser()
    checkpoint = Path(checkpoint_path).expanduser()
    if not config.is_file():
        raise FileNotFoundError(f"AnimalPose config is not a local file: {config}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"AnimalPose checkpoint is not a local file: {checkpoint}")

    from mmpose.apis import init_model

    model = init_model(str(config), str(checkpoint), device=device)
    _validate_animalpose_model(model)
    return model


def _output_array(value, field, shape):
    if not isinstance(value, np.ndarray) and hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if not isinstance(value, np.ndarray):
        raise TypeError(f"AnimalPose {field} must be a NumPy array or tensor")
    if value.shape != shape:
        raise ValueError(f"AnimalPose {field} must have shape {shape}, got {value.shape}")
    if not np.issubdtype(value.dtype, np.floating):
        raise TypeError(f"AnimalPose {field} must contain floating-point values")
    if not np.isfinite(value).all():
        raise ValueError(f"AnimalPose {field} must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        result = value.astype(np.float32, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"AnimalPose {field} must remain finite as float32")
    return result[0]


def extract_animalpose_keypoints(model, crops, *, inference=None):
    """Return ordered points and scores in each delivered RGB crop's pixel frame."""
    _validate_animalpose_model(model)
    if not isinstance(crops, list):
        raise TypeError("AnimalPose crops must be a list of PIL RGB images")
    if not crops:
        raise ValueError("AnimalPose extraction requires at least one crop")
    for crop in crops:
        if not isinstance(crop, Image.Image):
            raise TypeError("AnimalPose crops must be PIL images")
        if crop.mode != "RGB" or crop.width <= 0 or crop.height <= 0:
            raise ValueError("AnimalPose crops must be nonempty RGB images")

    if inference is None:
        from mmpose.apis import inference_topdown

        inference = inference_topdown

    records = []
    for crop in crops:
        width, height = crop.size
        image_bgr = np.asarray(crop, dtype=np.uint8)[:, :, ::-1].copy()
        bboxes = np.asarray([[0, 0, width, height]], dtype=np.float32)
        samples = inference(model, image_bgr, bboxes=bboxes, bbox_format="xyxy")
        if not isinstance(samples, (list, tuple)) or len(samples) != 1:
            raise ValueError("MMPose inference_topdown must return exactly one sample per crop")
        pred_instances = getattr(samples[0], "pred_instances", None)
        if pred_instances is None:
            raise ValueError("MMPose sample is missing pred_instances")
        keypoints = _output_array(
            getattr(pred_instances, "keypoints", None), "keypoints", (1, 20, 2),
        )
        scores = _output_array(
            getattr(pred_instances, "keypoint_scores", None), "keypoint_scores", (1, 20),
        )
        in_frame = ((keypoints[:, 0] >= 0) & (keypoints[:, 0] < width)
                    & (keypoints[:, 1] >= 0) & (keypoints[:, 1] < height))
        records.append({
            "method_version": POSE_METHOD_VERSION,
            "coordinate_frame": "DELIVERED_CROP_XY",
            "native_size": [width, height],
            "keypoint_names": list(ANIMALPOSE_KEYPOINT_NAMES),
            "keypoints": keypoints,
            "scores": scores,
            "in_frame": in_frame,
        })
    return records
