"""User-local Qwen proposal producer for the bounded annotation diagnostic."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable

from PIL import Image, ImageDraw

from .io import _atomic_write_json
from .producer_validation import (
    TRANSPORT_POLICY_VERSION, VALIDATOR_VERSION, validate_producer_output,
)


ROOT = Path(__file__).resolve().parents[2]
PRODUCER_VERSION = "pferi.annotation_producer.1"
INPUT_SCHEMA_VERSION = "pferi.producer_input.1"
PREDICTIONS_SCHEMA_VERSION = "pferi.annotation_producer_predictions.1"
REPORT_SCHEMA_VERSION = "pferi.annotation_producer_report.1"
INPUT_CONDITION = "DATASET_MASK_BBOX_NATIVE_RGB"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
PINNED_PACKAGES = {
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "transformers": "4.57.1",
    "safetensors": "0.8.0",
}
FRAME_FACTOR = 28
FRAME_MIN_PIXELS = 56 * 56
FRAME_MAX_PIXELS = 28 * 28 * 1280
MAX_ASPECT_RATIO = 200
GENERATION = {"do_sample": False, "num_beams": 1, "max_new_tokens": 1024}
TIME_BUDGETS_SECONDS = {"setup": 7200, "inference": 3600, "overall": 10800}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40,64}$")
_STATE_VALUES = {"YES", "NO", "UNKNOWN"}
_TOP_FIELDS = {"a", "b", "same_side", "side_basis", "common_extent", "extent_basis"}
_IMAGE_FIELDS = {"visibility", "detail", "region_pixels", "torso_portion", "detail_basis"}
_CATEGORICAL_FIELDS = ("visibility_a", "detail_a", "visibility_b", "detail_b", "same_side", "common_extent")
PRODUCER_VERSION_V2 = "pferi.annotation_producer.2"
CONFIG_SCHEMA_VERSION_V1 = "pferi.annotation_producer_config.1"
CONFIG_SCHEMA_VERSION_V2 = "pferi.annotation_producer_config.2"
RUN_SCHEMA_VERSION_V1 = "pferi.annotation_producer_run.1"
RUN_SCHEMA_VERSION_V2 = "pferi.annotation_producer_run.2"
PREDICTIONS_SCHEMA_VERSION_V2 = "pferi.annotation_producer_predictions.2"
REPORT_SCHEMA_VERSION_V2 = "pferi.annotation_producer_report.2"
RETIRED_PRODUCER_INPUT_SHA256 = "76a5f91fc1a5607ff5f7f5d21791ec4d59838bb042ffdfdda76d02021b61b088"
RETIRED_PRODUCER_CROP_SHA256 = frozenset({
    "529c0eb76a6d813c4ecacfc30191fbb5abaaa86ab33bd3467356faf9097d8f0d",
    "214f49765eadea847b394fea14477ecc8b05a3ff66a24d74f70bee7cee52a473",
    "2843eace78f5777662149bce48a36f77a09656bdf11edb61d47b82aa96e6aa61",
    "9bac789f549458e478bd32c1df49329e45a7f03e86acf719bb72e975db636e27",
    "00b8523e585c5a60e81dd70e6c07a92a381870ed8914b80059196b024cb4f2e6",
    "6cdb863ad8ed9dc21bab699f2a5eed15b024564fcaffe6c232e9a863aa9470d9",
    "a4b6ad585121d7414e26dcc994c10dfeedd64516088c1098bb61ad8b611e49e2",
    "a303b563863e43e712f741be95c2e82e8813eda5ca65f0255d0b3e11d88db56d",
    "e6fc17ab002f6e0ec77d684910bfbb7313d370881eb4626a343eb375d672bfb1",
    "468af73e091dc0c29527df0121389dd33e8ebe98a6ec419e4ac241c44575c691",
    "f2e38df4b7929b20a3b25b83702d10dbaa889558c2d5dac96bec47ab9f495bee",
    "dde6d80554f48ca901520f9a2db3b4d444e0dadd328fb76de2c26a22071d3435",
    "60a2eda68df7df5d6e3f5d762b967084bc739fc28721252be9abd63fbb86ff07",
    "ddd1732b53c6e6e580155df05c581c844b81555be753d6a2fca106b77b68ad49",
    "ba7c751b0d2bb3d40e2cd9c6fa140b798d98e95dea547a45f0ed30e63db4bdd0",
    "a6014c9a8367902d21138b5e364196b9f40c68d5a58f62eac2e8fc047450eb41",
    "c168e1cf2ca6c6f1c459767f7a7815f0bbf6f12e0784261e625cc19e304b4ccc",
    "8f3727528a7ea453bbc79a093ec1907a7d4220b0973503625f7e7498d2af6142",
    "3669bbdfee1f222eff92f826e0524869d3db29ae22826a0e71fa69d6a1ce7f97",
    "a451e01529901d8edf7d72e81f5b022db0e74a828eb946aa42c01b486cfc92a5",
    "fdd08a23dd06bfadb0f9b5a57fde07b8a233e6908e69ab4cab1716cfe1daa4d7",
    "437a10a05052a2b73a9514c268bef3375b4e1f73c4f8f6e875ee04d711131c37",
    "42c02a9274611153f58bb6f6e39c8bd454f25fad1ddb2c2f9fd524a82816573f",
    "4089f8f29bf1f9c8e32e9d645be62469adc3e2e146acce3c9267c1dd227c018f",
    "5716cb9803ed08b9fc75b948b177d1bd9fa954e83905b81852692243ed92f8b5",
    "2ce105b8c1a34fa17c79a58cacc5cc3ace51da97f108710ef9a2f40c9b6c2f49",
    "5c0a4e6cfa93e367ef92a853a86466c7aeb15c488e5b0a720d624e623b249670",
    "7498554e07115e5abfa2f5e6c84c353f8b20bd244c8853d90897593829fc1e6c",
    "d460f88250e2afabd2d6d8b1fd5e6817ca9a48abba40683b01d9c88ee7041794",
    "a728475b3cef418a1056ebc2d8e0c73968e1be90a26acaaead1e2c405e94f46b",
    "663c5c88c4f026575db6b21fe0a827a254c7f6d3305f4f6c3097b68e0e2ac59c",
    "261483bf6bb14b2789ef77d68f10055ae48980841ec662e6fd5801db06766db0",
    "a9a81c64a93cd8f1e441a317768b2525e7ece247fa9da6b0895b8b4e0076b875",
    "943387965d6a816886282983db568244cc01246c06a905b6a8f93fd750aca0e1",
    "40690e755c944e075033f379c5491cb69db57c8a5d34992b7611049694cc461f",
    "fd3936e026447a3a64af722dd173895e407110bfe824da89ed4872df376e8ae3",
    "3c1457b4866df893c661c4506001400308d8c4ae0e6b49aff60f1755bfaea2d3",
    "63d4fe5fef7d7c322500a293e9e34775355d1d4bc773bdc3ced78298c2afa4a7",
    "0434c6a33eaf9ce3b00332f341333c5ad854d1c52029082b13d715afbf92f822",
    "3d6350888c0a223bf4f0f3f2a0b8e8cf78c8fec1a8204b4b05611cd9827962a3",
    "05a8dd72f92d50d72dcc9b42c014800cf076f10e139dbfd7fa4812e123012e97",
    "cb4bce3fdb1fa2c54f71ae4d3e167efc8525b110acb7fc45ad13a710e6aab429",
    "e4834dbaf607e54609216ce0f7fa6018ad1e2cb7d696cd0ef58a9743254902fe",
    "ecd2e0a2e6c1812d1867fba73b4db5d17ec9c6c0fe45206c2e746124728f02d4",
    "1b2c5008c39321e7f108ba9da38205db9946df8c981639b1c422418a1ff03c6e",
    "a445d83fdd972263fc835627e11eba6620a2c71a686fe1df6f47ba982513c6b2",
    "730995ab5ba4f49f98d192b9bf2a5d4fb225bfea8f019e319a812e62a6802c84",
    "610e458c13f57bf09008c7e1eafdc165ea01962185e41083e7decc082044e536",
})

CANONICAL_PROMPT = """You are proposing visual evidence annotations, not identifying an animal.
Image A is WIDTH_A by HEIGHT_A pixels; image B is WIDTH_B by HEIGHT_B pixels.
Assess only the broad lateral torso between shoulder and haunch, excluding head,
limbs and tail. Do not infer identity, use similar spots to infer anatomical side,
or invent detail hidden by blur, clipping, occlusion or pose.
Return one JSON object only, with exactly these fields:
a, b, same_side, side_basis, common_extent, extent_basis.
Each of a and b has exactly visibility, detail, region_pixels, torso_portion,
and detail_basis. Each state is YES, NO or UNKNOWN.
For a visible located flank, region_pixels is [x0,y0,x1,y1] in that image's
actual pixel frame, origin top-left, x right and y down, upper edges exclusive.
Otherwise it is null. Bounds must satisfy 0<=x0<x1<=width and 0<=y0<y1<=height.
Visibility asks whether a lateral torso patch can be located. Detail asks whether
identity-relevant marking detail is readable within that exact patch, independently
of whether the two animals are the same. If visibility is not YES, detail is UNKNOWN.
Describe the visible torso portion and the local reason for the detail answer.
Same_side asks whether those patches expose the same anatomical side. Give the
visible anatomical basis. Frontal or otherwise unresolved side is UNKNOWN.
Common_extent asks whether the same-side patches cover a comparable torso portion.
If same_side is NO, common_extent is structurally NO. Otherwise assess extent only
if both visibilities and same_side are YES; otherwise common_extent is UNKNOWN.
In the applicable population, NO requires support that the visible same-side portions lack common anatomical extent;
YES requires identifying their shared portion. Explain uncertainty rather than guessing.
Region coordinates alone, matching spots and different identities do not establish extent.
"""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_json_constant(value: str):
    raise ValueError(f"unsupported JSON constant: {value}")


def _read_json_bytes(raw: bytes, path: Path) -> dict:
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_json_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid UTF-8 JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _require_exact_keys(value: dict, expected: set[str], where: str) -> None:
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise ValueError(f"{where} keys differ; missing={missing}, extra={extra}")


def _nonblank(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a nonblank string")
    return value


def _positive_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{where} must be a positive integer")
    return value


def _validate_utc(value: object, where: str) -> str:
    value = _nonblank(value, where)
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError as error:
        raise ValueError(f"{where} must be an ISO-8601 UTC timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{where} must be an ISO-8601 UTC timestamp")
    return value


def _resolve_input_image(root: Path, record: dict, where: str) -> Path:
    _require_exact_keys(record, {"path", "sha256", "width", "height"}, where)
    relative = _nonblank(record["path"], f"{where}.path")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or "\\" in relative or any(part == ".." for part in pure.parts):
        raise ValueError(f"{where}.path must stay inside the input directory")
    path = (root / Path(*pure.parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{where}.path resolves outside the input directory") from error
    digest = _nonblank(record["sha256"], f"{where}.sha256")
    if not _SHA256.fullmatch(digest):
        raise ValueError(f"{where}.sha256 must be a lowercase SHA-256 digest")
    _positive_int(record["width"], f"{where}.width")
    _positive_int(record["height"], f"{where}.height")
    if not path.is_file():
        raise ValueError(f"{where}.path is not a file: {relative}")
    if _sha256_file(path) != digest:
        raise ValueError(f"{where}.sha256 does not match the image bytes")
    try:
        with Image.open(path) as image:
            image.load()
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError(f"{where} must be a native RGB PNG")
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"{where} dimensions do not match the input record")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"{where} is not a readable RGB PNG: {error}") from error
    return path


def load_producer_input(folder: str | Path) -> dict:
    """Read and validate the frozen producer input without writing to it."""
    root = Path(folder).resolve()
    if not root.is_dir():
        raise ValueError(f"producer input directory does not exist: {root}")
    input_path, prompt_path, protocol_path = (
        root / "input.json", root / "prompt.txt", root / "protocol.txt",
    )
    for path in (input_path, prompt_path, protocol_path):
        try:
            path.resolve().relative_to(root)
        except ValueError as error:
            raise ValueError(f"{path.name} resolves outside the input directory") from error
    input_bytes = input_path.read_bytes()
    prompt_bytes = prompt_path.read_bytes()
    protocol_bytes = protocol_path.read_bytes()
    value = _read_json_bytes(input_bytes, input_path)
    _require_exact_keys(value, {
        "schema_version", "input_condition", "git_commit", "generated_at_utc",
        "protocol_sha256", "prompt_sha256", "cases",
    }, "input.json")
    if value["schema_version"] != INPUT_SCHEMA_VERSION:
        raise ValueError(f"input schema must be {INPUT_SCHEMA_VERSION}")
    if value["input_condition"] != INPUT_CONDITION:
        raise ValueError(f"input condition must be {INPUT_CONDITION}")
    commit = _nonblank(value["git_commit"], "input.git_commit")
    if not _GIT_COMMIT.fullmatch(commit):
        raise ValueError("input.git_commit must be a full lowercase Git object ID")
    _validate_utc(value["generated_at_utc"], "input.generated_at_utc")
    for key in ("protocol_sha256", "prompt_sha256"):
        digest = _nonblank(value[key], f"input.{key}")
        if not _SHA256.fullmatch(digest):
            raise ValueError(f"input.{key} must be a lowercase SHA-256 digest")
    if _sha256_bytes(protocol_bytes) != value["protocol_sha256"]:
        raise ValueError("protocol.txt does not match input.protocol_sha256")
    if _sha256_bytes(prompt_bytes) != value["prompt_sha256"]:
        raise ValueError("prompt.txt does not match input.prompt_sha256")
    try:
        prompt = prompt_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("prompt.txt must be UTF-8") from error
    if prompt != CANONICAL_PROMPT:
        raise ValueError("prompt.txt differs from the frozen canonical prompt")

    cases = value["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 24:
        raise ValueError("input cases must contain between 1 and 24 planned slots")
    case_ids, validated_cases = set(), []
    for index, case in enumerate(cases):
        where = f"input.cases[{index}]"
        if not isinstance(case, dict):
            raise ValueError(f"{where} must be an object")
        _require_exact_keys(case, {"case_id", "stream", "images", "technical_failure"}, where)
        case_id = _nonblank(case["case_id"], f"{where}.case_id")
        if case_id.strip() != case_id or case_id in case_ids:
            raise ValueError(f"{where}.case_id must be unique and have no surrounding whitespace")
        case_ids.add(case_id)
        if not isinstance(case["stream"], bool):
            raise ValueError(f"{where}.stream must be a boolean")
        failure = case["technical_failure"]
        if failure is not None:
            if not isinstance(failure, dict):
                raise ValueError(f"{where}.technical_failure must be null or an object")
            _require_exact_keys(failure, {"stage", "reason"}, f"{where}.technical_failure")
            failure = {
                "stage": _nonblank(failure["stage"], f"{where}.technical_failure.stage"),
                "reason": _nonblank(failure["reason"], f"{where}.technical_failure.reason"),
            }
        images = case["images"]
        if images is None:
            if failure is None:
                raise ValueError(f"{where} needs a technical failure when images are missing")
            validated_images = None
        else:
            if failure is not None:
                raise ValueError(f"{where} cannot have images and a technical failure")
            if not isinstance(images, dict):
                raise ValueError(f"{where}.images must be null or an object")
            _require_exact_keys(images, {"a", "b"}, f"{where}.images")
            validated_images, paths, file_ids = {}, set(), set()
            for side in ("a", "b"):
                record = images[side]
                if not isinstance(record, dict):
                    raise ValueError(f"{where}.images.{side} must be an object")
                path = _resolve_input_image(root, record, f"{where}.images.{side}")
                stat = path.stat()
                file_id = (stat.st_dev, stat.st_ino) if stat.st_ino else None
                if path in paths or (file_id is not None and file_id in file_ids):
                    raise ValueError(f"{where} endpoints must be distinct")
                paths.add(path)
                if file_id is not None:
                    file_ids.add(file_id)
                validated_images[side] = {**record, "resolved_path": path}
        validated_cases.append({
            "case_id": case_id, "stream": case["stream"], "images": validated_images,
            "technical_failure": failure,
        })
    return {
        "root": root, "input": value, "input_bytes": input_bytes, "prompt": prompt,
        "prompt_bytes": prompt_bytes, "protocol_bytes": protocol_bytes,
        "input_sha256": _sha256_bytes(input_bytes), "prompt_sha256": _sha256_bytes(prompt_bytes),
        "protocol_sha256": _sha256_bytes(protocol_bytes), "cases": validated_cases,
    }


def _reject_retired_input(data: dict) -> None:
    if data["input_sha256"] == RETIRED_PRODUCER_INPUT_SHA256:
        raise ValueError("retired producer diagnostic input is not admitted for another run")
    observed = {
        record["sha256"]
        for case in data["cases"] if case["images"] is not None
        for record in case["images"].values()
    }
    if observed & RETIRED_PRODUCER_CROP_SHA256:
        raise ValueError("retired producer diagnostic crops are not admitted for another run")


def preflight() -> dict:
    """Report installed stack and CUDA/BF16 support without loading a model."""
    versions = {}
    for package in PINNED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        hub_version = importlib.metadata.version("huggingface-hub")
    except importlib.metadata.PackageNotFoundError:
        hub_version = None
    result = {
        "producer_version": PRODUCER_VERSION_V2, "scope": "ENVIRONMENT_ONLY", "python": platform.python_version(),
        "platform": platform.platform(), "packages": {**versions, "huggingface-hub": hub_version},
        "pinned_packages": PINNED_PACKAGES.copy(), "cuda_available": False,
        "cuda_version": None, "gpu": None, "bf16_supported": False,
        "model_loaded": False, "model_fit_guaranteed": False, "ready": False, "problems": [],
    }
    for package, expected in PINNED_PACKAGES.items():
        installed = versions[package]
        if installed is None or installed.split("+", 1)[0] != expected:
            result["problems"].append(f"{package} must be {expected}; installed={installed or 'missing'}")
    if hub_version is None:
        result["problems"].append("huggingface-hub is missing")
    try:
        import torch

        result["cuda_version"] = torch.version.cuda
        result["cuda_available"] = bool(torch.cuda.is_available())
        if result["cuda_available"]:
            properties = torch.cuda.get_device_properties(0)
            result["gpu"] = {
                "name": properties.name, "total_memory_bytes": properties.total_memory, "index": 0,
            }
            result["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        else:
            result["problems"].append("a CUDA device is not available")
    except Exception as error:
        result["problems"].append(f"could not inspect PyTorch CUDA support: {type(error).__name__}: {error}")
    if result["cuda_available"] and not result["bf16_supported"]:
        result["problems"].append("the CUDA device does not support BF16")
    result["ready"] = not result["problems"]
    return result


def smart_resize(height: int, width: int) -> tuple[int, int]:
    """Return the Qwen slow-processor frame size for the frozen resize bounds."""
    _positive_int(height, "height")
    _positive_int(width, "width")
    if max(height, width) / min(height, width) > MAX_ASPECT_RATIO:
        raise ValueError("image aspect ratio exceeds the pinned Qwen smart_resize limit")
    height_bar = round(height / FRAME_FACTOR) * FRAME_FACTOR
    width_bar = round(width / FRAME_FACTOR) * FRAME_FACTOR
    pixels = height_bar * width_bar
    if pixels > FRAME_MAX_PIXELS:
        beta = math.sqrt((height * width) / FRAME_MAX_PIXELS)
        height_bar = math.floor(height / beta / FRAME_FACTOR) * FRAME_FACTOR
        width_bar = math.floor(width / beta / FRAME_FACTOR) * FRAME_FACTOR
    elif pixels < FRAME_MIN_PIXELS:
        beta = math.sqrt(FRAME_MIN_PIXELS / (height * width))
        height_bar = math.ceil(height * beta / FRAME_FACTOR) * FRAME_FACTOR
        width_bar = math.ceil(width * beta / FRAME_FACTOR) * FRAME_FACTOR
    if height_bar <= 0 or width_bar <= 0 or not FRAME_MIN_PIXELS <= height_bar * width_bar <= FRAME_MAX_PIXELS:
        raise ValueError("Qwen smart_resize produced dimensions outside the frozen pixel bounds")
    return height_bar, width_bar


def _render_image(record: dict) -> tuple[Image.Image, dict]:
    path = record["resolved_path"]
    if _sha256_file(path) != record["sha256"]:
        raise ValueError(f"input image changed after validation: {record['path']}")
    with Image.open(path) as image:
        image.load()
        if image.format != "PNG" or image.mode != "RGB" or image.size != (record["width"], record["height"]):
            raise ValueError(f"input image changed after validation: {record['path']}")
        height, width = smart_resize(image.height, image.width)
        frame = image.resize((width, height), resample=Image.Resampling.BICUBIC)
    return frame, {
        "native_width": record["width"], "native_height": record["height"],
        "frame_width": frame.width, "frame_height": frame.height,
        "scale_x_native_per_frame_pixel": record["width"] / frame.width,
        "scale_y_native_per_frame_pixel": record["height"] / frame.height,
    }


def _instantiate_prompt(template: str, first: Image.Image, second: Image.Image) -> str:
    return (template.replace("WIDTH_A", str(first.width)).replace("HEIGHT_A", str(first.height))
            .replace("WIDTH_B", str(second.width)).replace("HEIGHT_B", str(second.height)))


def _validate_region(value: object, width: int, height: int, where: str) -> list[float] | None:
    if value is None:
        return None
    if (not isinstance(value, list) or len(value) != 4
            or any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) for item in value)):
        raise ValueError(f"{where} must be null or four finite numeric pixel bounds")
    x0, y0, x1, y1 = value
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise ValueError(f"{where} is outside the image frame or has zero area")
    return value


def _validate_image_prediction(value: object, width: int, height: int, where: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    _require_exact_keys(value, _IMAGE_FIELDS, where)
    visibility, detail = value["visibility"], value["detail"]
    if visibility not in _STATE_VALUES or detail not in _STATE_VALUES:
        raise ValueError(f"{where} visibility and detail must be YES, NO or UNKNOWN")
    region = _validate_region(value["region_pixels"], width, height, f"{where}.region_pixels")
    if visibility == "YES" and region is None:
        raise ValueError(f"{where}.region_pixels is required when visibility is YES")
    if visibility != "YES" and region is not None:
        raise ValueError(f"{where}.region_pixels must be null when visibility is not YES")
    if visibility != "YES" and detail != "UNKNOWN":
        raise ValueError(f"{where}.detail must be UNKNOWN when visibility is not YES")
    return {
        "visibility": visibility, "detail": detail, "region_pixels": region,
        "torso_portion": _nonblank(value["torso_portion"], f"{where}.torso_portion"),
        "detail_basis": _nonblank(value["detail_basis"], f"{where}.detail_basis"),
    }


def _map_region(region: list[float] | None, scale: dict) -> tuple[list[float] | None, list[float] | None]:
    if region is None:
        return None, None
    sx = scale["scale_x_native_per_frame_pixel"]
    sy = scale["scale_y_native_per_frame_pixel"]
    x0, y0, x1, y1 = region
    native = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
    normalized = [
        native[0] / scale["native_width"], native[1] / scale["native_height"],
        native[2] / scale["native_width"], native[3] / scale["native_height"],
    ]
    return native, normalized


def _validate_prediction(raw_text: str, scales: list[dict]) -> dict:
    parsed = json.loads(raw_text, object_pairs_hook=_json_object, parse_constant=_reject_json_constant)
    if not isinstance(parsed, dict):
        raise ValueError("output must be one JSON object")
    _require_exact_keys(parsed, _TOP_FIELDS, "model output")
    a = _validate_image_prediction(parsed["a"], scales[0]["frame_width"], scales[0]["frame_height"], "output.a")
    b = _validate_image_prediction(parsed["b"], scales[1]["frame_width"], scales[1]["frame_height"], "output.b")
    same_side, common_extent = parsed["same_side"], parsed["common_extent"]
    if same_side not in _STATE_VALUES or common_extent not in _STATE_VALUES:
        raise ValueError("same_side and common_extent must be YES, NO or UNKNOWN")
    if same_side == "NO" and common_extent != "NO":
        raise ValueError("common_extent must be structurally NO when same_side is NO")
    if (same_side != "NO" and (a["visibility"] != "YES" or b["visibility"] != "YES" or same_side != "YES")
            and common_extent != "UNKNOWN"):
        raise ValueError("common_extent must be UNKNOWN outside the applicable population")
    a_native, a_normalized = _map_region(a["region_pixels"], scales[0])
    b_native, b_normalized = _map_region(b["region_pixels"], scales[1])
    a.update(region_native_pixels=a_native, region_normalized=a_normalized)
    b.update(region_native_pixels=b_native, region_normalized=b_normalized)
    return {
        "a": a, "b": b, "same_side": same_side,
        "side_basis": _nonblank(parsed["side_basis"], "output.side_basis"),
        "common_extent": common_extent,
        "extent_basis": _nonblank(parsed["extent_basis"], "output.extent_basis"),
    }


def _mapped_prediction(prediction: dict, orientation: str) -> dict:
    if orientation == "FORWARD":
        a, b = prediction["a"], prediction["b"]
    else:
        a, b = prediction["b"], prediction["a"]
    return {
        "a": a, "b": b, "same_side": prediction["same_side"],
        "common_extent": prediction["common_extent"],
    }


def _generation_config() -> dict:
    return {
        "schema_version": "pferi.annotation_producer_config.1",
        "producer_version": PRODUCER_VERSION,
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "input_condition": INPUT_CONDITION, "packages": PINNED_PACKAGES,
        "processor": {"use_fast": False, "do_resize": False},
        "frame": {
            "method": "Qwen smart_resize geometry", "factor": FRAME_FACTOR,
            "min_pixels": FRAME_MIN_PIXELS, "max_pixels": FRAME_MAX_PIXELS,
            "max_aspect_ratio": MAX_ASPECT_RATIO,
            "resampling": "PIL.Image.Resampling.BICUBIC",
        },
        "generation": GENERATION, "planned_max_calls": 48,
        "challenge_selection": {
            "maximum": 6,
            "qualifies": "Both order-mapped outputs agree on visibility YES for both images, same_side YES, and common_extent NO or UNKNOWN.",
            "order": ["common_extent NO before UNKNOWN", "opaque case_id ascending"],
        },
        "budgets_seconds": TIME_BUDGETS_SECONDS,
        "deadline_limitation": "Deadlines are checked between operations; a noninterruptible vendor call may run past a deadline before control returns.",
    }


def _generation_config_v2() -> dict:
    config = _generation_config()
    config.update(
        schema_version=CONFIG_SCHEMA_VERSION_V2,
        producer_version=PRODUCER_VERSION_V2,
        validator_version=VALIDATOR_VERSION,
        transport_policy_version=TRANSPORT_POLICY_VERSION,
    )
    return config


def _git_commit() -> str | None:
    if not (ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value if _GIT_COMMIT.fullmatch(value) else None


def _producer_input_commit() -> str:
    commit = _git_commit()
    if commit is not None:
        return commit
    bundle_path = ROOT / "bundle.json"
    if not bundle_path.is_file():
        raise RuntimeError("cannot determine the source commit for synthetic producer input")
    manifest = _read_json_bytes(bundle_path.read_bytes(), bundle_path)
    if manifest.get("schema_version") != "pferi.producer_software_bundle.1":
        raise RuntimeError("producer software bundle has an unsupported manifest schema")
    commit = manifest.get("git_commit")
    if not isinstance(commit, str) or not _GIT_COMMIT.fullmatch(commit):
        raise RuntimeError("producer software bundle has no valid source commit")
    return commit


def _require_source_context() -> None:
    expected = ROOT / "src/pferi/annotation_producer.py"
    if not expected.is_file() or expected.resolve() != Path(__file__).resolve():
        raise RuntimeError(
            "producer source context is unavailable; run the bundled CLI from its extracted source package"
        )


def _source_hashes() -> dict:
    _require_source_context()
    paths = (
        ROOT / "src/pferi/annotation_producer.py",
        ROOT / "src/pferi/io.py",
        ROOT / "scripts/run_annotation_producer.py",
    )
    return {str(path.relative_to(ROOT)): _sha256_file(path) for path in paths}


def _source_hashes_v2() -> dict:
    return {
        **_source_hashes(),
        "src/pferi/producer_validation.py": _sha256_file(ROOT / "src/pferi/producer_validation.py"),
    }


def _installed_environment() -> dict:
    packages = sorted(
        (
            {"name": distribution.metadata.get("Name"), "version": distribution.version}
            for distribution in importlib.metadata.distributions()
            if distribution.metadata.get("Name")
        ),
        key=lambda item: (item["name"].lower(), item["version"]),
    )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def _initial_predictions(input_value: dict) -> dict:
    cases = []
    for case in input_value["cases"]:
        failure = case["technical_failure"]
        call_status = "INPUT_FAILURE" if failure is not None else "NOT_RUN"
        cases.append({
            "case_id": case["case_id"], "stream": case["stream"],
            "input_status": "INPUT_FAILURE" if failure is not None else "READY",
            "input_failure": failure,
            "images": ({side: {key: value for key, value in record.items() if key != "resolved_path"}
                        for side, record in case["images"].items()} if case["images"] is not None else None),
            "forward": {
                "orientation": "FORWARD", "status": call_status,
                "raw_text": None, "prediction": None, "mapped_prediction": None,
                "frame_transforms": None, "invalid_reason": None, "call_seconds": None,
            },
            "reverse": {
                "orientation": "REVERSE", "status": call_status,
                "raw_text": None, "prediction": None, "mapped_prediction": None,
                "frame_transforms": None, "invalid_reason": None, "call_seconds": None,
            },
        })
    return {
        "schema_version": PREDICTIONS_SCHEMA_VERSION, "cases": cases,
        "challenge_selection": {"status": "NOT_FIXED", "case_ids": []},
    }


def _initial_predictions_v2(input_value: dict) -> dict:
    predictions = _initial_predictions(input_value)
    predictions.update(
        schema_version=PREDICTIONS_SCHEMA_VERSION_V2,
        producer_version=PRODUCER_VERSION_V2,
    )
    for case in predictions["cases"]:
        for key in ("forward", "reverse"):
            case[key].update(
                generation=None, transport=None, validation_errors=[],
                primary_validation_error=None, protocol_review_flags=[],
            )
    return predictions


def _write_run(output: Path, run: dict, predictions: dict) -> None:
    _atomic_write_json(predictions, output / "predictions.json")
    run["predictions_sha256"] = _sha256_file(output / "predictions.json")
    _atomic_write_json(run, output / "run.json")


def _runtime(
    cache_dir: Path,
    setup_deadline: float,
    overall_deadline: float,
    preflight_report: dict,
    progress_callback: Callable[[str], None] | None = None,
):
    def set_stage(stage: str) -> None:
        if progress_callback is not None:
            progress_callback(stage)

    if not preflight_report["ready"]:
        raise RuntimeError("producer preflight failed: " + "; ".join(preflight_report["problems"]))
    set_stage("runtime_imports")
    if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
        raise TimeoutError("producer setup exceeded its wall-time budget before runtime imports")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    set_stage("model_download")
    if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
        raise TimeoutError("producer setup exceeded its wall-time budget before model snapshot download")
    snapshot = snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION, cache_dir=str(cache_dir),
    )
    set_stage("processor_load")
    if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
        raise TimeoutError("producer setup exceeded its wall-time budget after model snapshot download")
    processor = AutoProcessor.from_pretrained(snapshot, use_fast=False)
    if not hasattr(processor, "image_processor") or not hasattr(processor.image_processor, "do_resize"):
        raise RuntimeError("Qwen image processor does not expose the pinned do_resize setting")
    processor.image_processor.do_resize = False
    set_stage("model_load")
    if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
        raise TimeoutError("producer setup exceeded its wall-time budget after processor load")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(snapshot, dtype=torch.bfloat16)
    set_stage("cuda_transfer")
    if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
        raise TimeoutError("producer setup exceeded its wall-time budget before CUDA transfer")
    model.to("cuda")
    model.eval()
    return model, processor, torch, snapshot


def _real_generate(model, processor, torch, remaining_time: Callable[[], float]):
    def generate(frame_a: Image.Image, frame_b: Image.Image, prompt: str) -> dict:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": frame_a},
            {"type": "image", "image": frame_b},
            {"type": "text", "text": prompt},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text], images=[frame_a, frame_b], padding=True, return_tensors="pt",
        ).to("cuda")
        max_time = remaining_time()
        if max_time <= 0:
            raise TimeoutError("producer execution exceeded its wall-time budget before generation")
        generation_started = time.monotonic()
        with torch.inference_mode():
            output = model.generate(
                **inputs, **GENERATION, max_time=max_time, return_dict_in_generate=True,
            )
        elapsed = time.monotonic() - generation_started
        sequences = output.sequences
        prompt_tokens = inputs["input_ids"].shape[1]
        output_ids = sequences[0].tolist()[prompt_tokens:]
        raw_text = processor.batch_decode(sequences[:, prompt_tokens:], skip_special_tokens=True)[0]
        eos_token_id = model.generation_config.eos_token_id
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple, set)) else [eos_token_id])
        eos_ids.discard(None)
        eos_observed = any(token in eos_ids for token in output_ids)
        token_limit_observed = len(output_ids) >= GENERATION["max_new_tokens"]
        time_limit_observed = elapsed >= max_time
        if token_limit_observed and time_limit_observed:
            finish_reason = "TOKEN_AND_TIME_LIMIT"
        elif token_limit_observed:
            finish_reason = "TOKEN_LIMIT"
        elif time_limit_observed:
            finish_reason = "TIME_LIMIT"
        elif eos_observed:
            finish_reason = "EOS"
        else:
            finish_reason = "UNKNOWN"
        return {
            "raw_text": raw_text,
            "generation": {
                "input_token_count": prompt_tokens,
                "output_token_count": len(output_ids),
                "effective_model_config": model.generation_config.to_dict(),
                "requested_overrides": {**GENERATION, "max_time": max_time},
                "max_new_tokens": GENERATION["max_new_tokens"],
                "max_time_seconds": max_time,
                "elapsed_seconds": elapsed,
                "eos_observed": eos_observed,
                "token_limit_observed": token_limit_observed,
                "time_limit_observed": time_limit_observed,
                "termination_observed": finish_reason != "UNKNOWN",
                "finish_reason": finish_reason,
            },
        }
    return generate


def _challenge_ids(predictions: dict) -> list[str]:
    ranked = []
    for case in predictions["cases"]:
        if case["stream"] or case["forward"]["status"] != "VALID" or case["reverse"]["status"] != "VALID":
            continue
        forward, reverse = case["forward"]["mapped_prediction"], case["reverse"]["mapped_prediction"]
        if not all(
            forward[side]["visibility"] == "YES" and reverse[side]["visibility"] == "YES"
            for side in ("a", "b")
        ):
            continue
        if forward["same_side"] != "YES" or reverse["same_side"] != "YES":
            continue
        if forward["common_extent"] not in {"NO", "UNKNOWN"}:
            continue
        if forward["common_extent"] != reverse["common_extent"]:
            continue
        ranked.append((0 if forward["common_extent"] == "NO" else 1, case["case_id"]))
    return [case_id for _, case_id in sorted(ranked)[:6]]


def _case_categorical(prediction: dict) -> dict:
    return {
        "visibility_a": prediction["a"]["visibility"],
        "detail_a": prediction["a"]["detail"],
        "visibility_b": prediction["b"]["visibility"],
        "detail_b": prediction["b"]["detail"],
        "same_side": prediction["same_side"],
        "common_extent": prediction["common_extent"],
    }


def _snapshot_file_hashes(snapshot: str | Path) -> dict:
    names = (
        "config.json", "generation_config.json", "preprocessor_config.json",
        "processor_config.json", "video_preprocessor_config.json", "tokenizer_config.json",
        "special_tokens_map.json", "chat_template.json", "tokenizer.json", "merges.txt",
        "vocab.json", "vocab.txt", "vocab.tiktoken", "added_tokens.json",
    )
    root = Path(snapshot)
    files = {name: _sha256_file(root / name) for name in names if (root / name).is_file()}
    if "config.json" not in files or not ({"preprocessor_config.json", "processor_config.json"} & set(files)):
        raise RuntimeError("pinned model snapshot lacks the expected model or processor configuration files")
    return files


def _snapshot_file_hashes_v2(snapshot: str | Path) -> dict:
    root = Path(snapshot).resolve()
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file() or index_path.stat().st_size == 0:
        raise RuntimeError("pinned model snapshot lacks a nonempty safetensors weight index")
    index = _read_json_bytes(index_path.read_bytes(), index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError("pinned model snapshot has an empty safetensors weight index")
    shard_names = list(weight_map.values())
    if any(not isinstance(name, str) or not name for name in shard_names):
        raise RuntimeError("safetensors weight index has an invalid shard reference")
    files = _snapshot_file_hashes(root)
    shards = {}
    for name in sorted(set(shard_names)):
        relative = PurePosixPath(name)
        if relative.is_absolute() or "\\" in name or any(part == ".." for part in relative.parts):
            raise RuntimeError("safetensors shard reference escapes the model snapshot")
        path = (root / Path(*relative.parts)).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError("pinned model snapshot has a missing or empty safetensors shard")
        shards[name] = _sha256_file(path)
    files["model.safetensors.index.json"] = _sha256_file(index_path)
    files["safetensors_shards"] = shards
    return files


def _build_report(run: dict, predictions: dict) -> dict:
    calls = [call for case in predictions["cases"] for call in (case["forward"], case["reverse"])]
    statuses = ("VALID", "INVALID_OUTPUT", "FAILED", "NOT_RUN", "INPUT_FAILURE")
    call_counts = {status: sum(call["status"] == status for call in calls) for status in statuses}
    invalid_outputs = [
        {"case_id": case["case_id"], "orientation": call["orientation"], "reason": call["invalid_reason"]}
        for case in predictions["cases"] for call in (case["forward"], case["reverse"])
        if call["status"] == "INVALID_OUTPUT"
    ]
    input_failures = [
        {"case_id": case["case_id"], **case["input_failure"]}
        for case in predictions["cases"] if case["input_failure"] is not None
    ]
    comparable = []
    for case in predictions["cases"]:
        if case["forward"]["status"] != "VALID" or case["reverse"]["status"] != "VALID":
            continue
        first = _case_categorical(case["forward"]["mapped_prediction"])
        second = _case_categorical(case["reverse"]["mapped_prediction"])
        mismatches = [field for field in _CATEGORICAL_FIELDS if first[field] != second[field]]
        region_changes = [
            side for side in ("a", "b")
            if case["forward"]["mapped_prediction"][side]["region_normalized"]
            != case["reverse"]["mapped_prediction"][side]["region_normalized"]
        ]
        comparable.append({
            "case_id": case["case_id"], "categorically_consistent": not mismatches,
            "categorical_mismatches": mismatches, "region_changed_sides": region_changes,
        })
    selection = predictions["challenge_selection"]
    if selection["status"] == "FIXED":
        challenge_ids = selection["case_ids"]
    elif all(call["status"] in {"VALID", "INVALID_OUTPUT", "INPUT_FAILURE"} for call in calls):
        challenge_ids = _challenge_ids(predictions)
    else:
        challenge_ids = []
    stream_ids = [case["case_id"] for case in predictions["cases"] if case["stream"]]
    return {
        "schema_version": REPORT_SCHEMA_VERSION, "producer_version": PRODUCER_VERSION,
        "run_status": run["status"], "execution_mode": run["execution_mode"],
        "model": run["model"], "run_started_at_utc": run["started_at_utc"],
        "provenance": {
            "input_manifest_sha256": run["input_manifest_sha256"],
            "protocol_sha256": run["protocol_sha256"], "prompt_sha256": run["prompt_sha256"],
            "config_sha256": run["config_sha256"], "source_sha256": run["source_sha256"],
            "environment_sha256": run["environment_sha256"],
            "model_snapshot_file_sha256": run["model_snapshot_file_sha256"],
            "input_git_commit": run["input_git_commit"], "runtime_git_commit": run["runtime_git_commit"],
        },
        "counts": {
            "case_count": len(predictions["cases"]), "planned_calls": len(calls),
            "calls_by_status": call_counts, "invalid_output_count": call_counts["INVALID_OUTPUT"],
            "not_run_count": call_counts["NOT_RUN"], "input_failure_case_count": len(input_failures),
            "input_failure_call_count": call_counts["INPUT_FAILURE"],
        },
        "input_failures": input_failures, "invalid_outputs": invalid_outputs,
        "reverse_order_consistency": {
            "comparable_case_count": len(comparable),
            "categorically_consistent_case_count": sum(item["categorically_consistent"] for item in comparable),
            "categorically_inconsistent_case_count": sum(not item["categorically_consistent"] for item in comparable),
            "cases": comparable,
        },
        "selection": {
            "stream_case_ids": stream_ids, "stream_case_count": len(stream_ids),
            "challenge_case_ids": challenge_ids, "challenge_case_count": len(challenge_ids),
            "challenge_status": selection["status"], "challenge_not_pooled_with_stream": True,
        },
        "interpretation": {
            "automatic_predictions_are_candidate_labels_only": True,
            "human_references": "NOT_COLLECTED", "training": "HOLD",
            "identity_accuracy": None, "identity_utility_evaluated": False,
            "formal_evaluation": False,
        },
    }


def _load_saved_run(output: str | Path) -> tuple[Path, dict, dict]:
    folder = Path(output).resolve()
    run_path, predictions_path = folder / "run.json", folder / "predictions.json"
    run = _read_json_bytes(run_path.read_bytes(), run_path)
    predictions = _read_json_bytes(predictions_path.read_bytes(), predictions_path)
    if _sha256_file(predictions_path) != run.get("predictions_sha256"):
        raise ValueError("saved predictions artifact changed")
    for name, digest in (
        ("input.json", run.get("input_snapshot_sha256")),
        ("prompt.txt", run.get("prompt_sha256")),
        ("protocol.txt", run.get("protocol_sha256")),
        ("config.json", run.get("config_sha256")),
    ):
        path = folder / name
        if not path.is_file() or _sha256_file(path) != digest:
            raise ValueError(f"saved {name} artifact changed")
    return folder, run, predictions


def _saved_artifact_version(run: dict, config: dict, predictions: dict) -> int:
    producer_version = run.get("producer_version")
    if producer_version == PRODUCER_VERSION:
        expected = (
            RUN_SCHEMA_VERSION_V1, CONFIG_SCHEMA_VERSION_V1, PREDICTIONS_SCHEMA_VERSION,
        )
        version = 1
    elif producer_version == PRODUCER_VERSION_V2:
        expected = (
            RUN_SCHEMA_VERSION_V2, CONFIG_SCHEMA_VERSION_V2, PREDICTIONS_SCHEMA_VERSION_V2,
        )
        version = 2
    else:
        raise ValueError("unsupported saved producer version")
    observed = (
        run.get("schema_version"), config.get("schema_version"),
        predictions.get("schema_version"),
    )
    if observed != expected or config.get("producer_version") != producer_version:
        raise ValueError("saved producer run, config and predictions versions do not match")
    prediction_producer = predictions.get("producer_version")
    if version == 2 and prediction_producer != producer_version:
        raise ValueError("saved predictions producer version does not match")
    if version == 1 and prediction_producer not in (None, producer_version):
        raise ValueError("saved predictions producer version does not match")
    if version == 2 and (
        config.get("validator_version") != VALIDATOR_VERSION
        or config.get("transport_policy_version") != TRANSPORT_POLICY_VERSION
    ):
        raise ValueError("saved producer validation version does not match")
    return version


def _quality_gate_v2(run: dict, predictions: dict, report: dict) -> dict:
    reasons = []
    cases = predictions["cases"]
    ready = [case for case in cases if case["input_status"] == "READY"]
    planned_calls = [call for case in ready for call in (case["forward"], case["reverse"])]
    valid_pairs = [
        case for case in ready
        if case["forward"]["status"] == "VALID" and case["reverse"]["status"] == "VALID"
    ]
    if run["status"] != "COMPLETED":
        reasons.append("NOT_COMPLETED")
    if not planned_calls:
        reasons.append("EMPTY_PLAN")
    if any(case["input_status"] != "READY" for case in cases):
        reasons.append("INPUT_FAILURES_PRESENT")
    if any(call["status"] != "VALID" for call in planned_calls):
        reasons.append("INVALID_OR_MISSING_CALLS")
    if not valid_pairs:
        reasons.append("NO_VALID_BOTH_ORDERS")
    if report["reverse_order_consistency"]["categorically_inconsistent_case_count"]:
        reasons.append("ORDER_INCONSISTENCY")

    mode = run["execution_mode"]
    for call in planned_calls:
        if call["status"] != "VALID":
            continue
        generation = call.get("generation")
        if not isinstance(generation, dict):
            reasons.append("TERMINATION_UNOBSERVED")
            continue
        if generation.get("token_limit_observed") is True:
            reasons.append("TOKEN_LIMIT_OBSERVED")
        if generation.get("time_limit_observed") is True:
            reasons.append("TIME_LIMIT_OBSERVED")
        if mode == "USER_LOCAL_REAL_MODEL":
            if (
                generation.get("termination_observed") is not True
                or not isinstance(generation.get("token_limit_observed"), bool)
                or not isinstance(generation.get("time_limit_observed"), bool)
                or not isinstance(generation.get("eos_observed"), bool)
                or generation.get("finish_reason") not in {
                    "EOS", "TOKEN_LIMIT", "TIME_LIMIT", "TOKEN_AND_TIME_LIMIT",
                }
            ):
                reasons.append("TERMINATION_UNOBSERVED")
        elif mode == "SOFTWARE_TEST_ONLY":
            if (
                generation.get("termination_observed") is not False
                or generation.get("finish_reason") != "UNOBSERVED"
            ):
                reasons.append("TEST_TERMINATION_MUST_BE_UNOBSERVED")
        else:
            reasons.append("UNKNOWN_EXECUTION_MODE")

    reasons = list(dict.fromkeys(reasons))
    return {
        "status": "PASS" if not reasons else "FAIL",
        "failure_reasons": reasons,
        "scope": "ENGINEERING_CONTRACT_ONLY",
        "execution_mode": mode,
        "scientific_validity": "NOT_ASSESSED",
    }


def _build_report_v2(run: dict, predictions: dict) -> dict:
    report = _build_report(copy.deepcopy(run), copy.deepcopy(predictions))
    report["schema_version"] = REPORT_SCHEMA_VERSION_V2
    report["producer_version"] = PRODUCER_VERSION_V2
    report["run_kind"] = run.get("run_kind", "PRODUCER_DIAGNOSTIC")
    report["selection"]["reason"] = predictions["challenge_selection"].get(
        "reason", "NOT_COMPLETED",
    )
    categories, codes, flags = {}, {}, {}
    for case in predictions["cases"]:
        for call in (case["forward"], case["reverse"]):
            for error in call.get("validation_errors", []):
                category = error["category"]
                code = error["code"]
                categories[category] = categories.get(category, 0) + 1
                codes[code] = codes.get(code, 0) + 1
            for flag in call.get("protocol_review_flags", []):
                flags[flag] = flags.get(flag, 0) + 1
    report["validation_quality"] = {
        "errors_by_category": dict(sorted(categories.items())),
        "errors_by_code": dict(sorted(codes.items())),
        "protocol_review_flags": dict(sorted(flags.items())),
    }
    report["quality_gate"] = _quality_gate_v2(run, predictions, report)
    report["interpretation"]["scientific_validity"] = "NOT_ASSESSED"
    return report


def _build_versioned_report(run: dict, predictions: dict, config: dict) -> dict:
    version = _saved_artifact_version(run, config, predictions)
    if version == 1:
        return _build_report(run, predictions)
    return _build_report_v2(run, predictions)


def _load_versioned_saved_run(output: str | Path) -> tuple[Path, dict, dict, dict]:
    folder = Path(output).resolve()
    for name in ("run.json", "predictions.json", "input.json", "prompt.txt", "protocol.txt", "config.json"):
        try:
            (folder / name).resolve().relative_to(folder)
        except ValueError as error:
            raise ValueError(f"saved {name} resolves outside the run directory") from error
    folder, run, predictions = _load_saved_run(folder)
    config_path = folder / "config.json"
    config = _read_json_bytes(config_path.read_bytes(), config_path)
    _saved_artifact_version(run, config, predictions)
    return folder, run, predictions, config


def regenerate_producer_report(output: str | Path) -> dict:
    """Rebuild the report from saved artifacts without model imports or writes."""
    _, run, predictions, config = _load_versioned_saved_run(output)
    return _build_versioned_report(run, predictions, config)


def producer_quality(output: str | Path) -> dict:
    """Read saved quality without reinterpreting version-1 predictions."""
    _, run, predictions, config = _load_versioned_saved_run(output)
    if _saved_artifact_version(run, config, predictions) == 1:
        return {
            "schema_version": "pferi.annotation_producer_quality.2",
            "status": "LEGACY_NOT_REINTERPRETED",
            "producer_version": PRODUCER_VERSION,
        }
    return _build_report_v2(run, predictions)["quality_gate"]


def _record_v2_output(call: dict, generated: object, scales: list[dict], orientation: str) -> None:
    if isinstance(generated, str):
        raw_text = generated
        generation = {"termination_observed": False, "finish_reason": "UNOBSERVED"}
    elif isinstance(generated, dict):
        raw_text = generated.get("raw_text")
        generation = generated.get("generation")
        if not isinstance(generation, dict):
            generation = {"termination_observed": None, "finish_reason": "UNKNOWN"}
    else:
        raw_text = None
        generation = {"termination_observed": None, "finish_reason": "UNKNOWN"}
    call["generation"] = generation
    if not isinstance(raw_text, str):
        error = {"category": "FORMAT", "code": "GENERATOR_OUTPUT_NOT_TEXT", "path": "$"}
        call.update(
            status="INVALID_OUTPUT", invalid_reason="FORMAT:GENERATOR_OUTPUT_NOT_TEXT",
            transport="UNKNOWN", validation_errors=[error],
            primary_validation_error=error, primary_validation_category="FORMAT",
            protocol_review_flags=[],
        )
        return
    call["raw_text"] = raw_text
    result = validate_producer_output(raw_text, scales)
    errors = result["errors"]
    primary = errors[0] if errors else None
    call.update(
        transport=result["transport"], validation_errors=errors,
        primary_validation_error=primary,
        primary_validation_category=primary["category"] if primary else None,
        protocol_review_flags=result["protocol_review_flags"],
    )
    if not result["valid"]:
        call.update(
            status="INVALID_OUTPUT",
            invalid_reason=f'{primary["category"]}:{primary["code"]}' if primary else "INVALID_OUTPUT",
        )
        return
    prediction = result["prediction"]
    call.update(
        status="VALID", invalid_reason=None, prediction=prediction,
        mapped_prediction=_mapped_prediction(prediction, orientation),
    )


def _challenge_selection_v2(predictions: dict, completed: bool) -> dict:
    if not completed:
        return {"status": "NOT_FIXED", "case_ids": [], "reason": "NOT_COMPLETED"}
    case_ids = _challenge_ids(predictions)
    has_valid_pair = any(
        case["input_status"] == "READY"
        and case["forward"]["status"] == "VALID"
        and case["reverse"]["status"] == "VALID"
        for case in predictions["cases"]
    )
    reason = (
        "QUALIFYING_CANDIDATES" if case_ids
        else "NO_QUALIFYING_CANDIDATE" if has_valid_pair
        else "NO_VALID_BOTH_ORDERS"
    )
    return {"status": "FIXED", "case_ids": case_ids, "reason": reason}


def run_producer(
    folder: str | Path,
    output: str | Path,
    cache_dir: str | Path,
    *,
    generate: Callable[[Image.Image, Image.Image, str], str | dict] | None = None,
    version: int = 1,
    run_kind: str = "PRODUCER_DIAGNOSTIC",
) -> dict:
    """Run both orientations under one explicit producer schema version."""
    if isinstance(version, bool) or not isinstance(version, int) or version not in (1, 2):
        raise ValueError("producer version must be 1 or 2")
    start_monotonic = time.monotonic()
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    data = load_producer_input(folder)
    input_root, output_path, cache_path = data["root"], Path(output).resolve(), Path(cache_dir).resolve()
    for name, path in (("output", output_path), ("model cache", cache_path)):
        try:
            path.relative_to(input_root)
        except ValueError:
            continue
        raise ValueError(f"{name} must be outside the producer input directory")
    try:
        cache_path.relative_to(output_path)
    except ValueError:
        pass
    else:
        raise ValueError("model cache must be outside the producer output directory")
    if version == 2:
        _reject_retired_input(data)
    if version == 1 and generate is None and any(case["images"] is not None for case in data["cases"]):
        raise RuntimeError("real producer version-1 runs are retired; use version 2")
    if output_path.exists():
        raise FileExistsError(f"producer output already exists: {output_path}")
    source_hashes = _source_hashes_v2() if version == 2 else _source_hashes()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.mkdir()
    config = _generation_config_v2() if version == 2 else _generation_config()
    config_bytes = (json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    (output_path / "input.json").write_bytes(data["input_bytes"])
    (output_path / "prompt.txt").write_bytes(data["prompt_bytes"])
    (output_path / "protocol.txt").write_bytes(data["protocol_bytes"])
    (output_path / "config.json").write_bytes(config_bytes)
    predictions = _initial_predictions_v2(data) if version == 2 else _initial_predictions(data)
    plan = [
        {"case_id": case["case_id"], "stream": case["stream"],
         "input_status": "INPUT_FAILURE" if case["technical_failure"] else "READY"}
        for case in data["cases"]
    ]
    plan_sha256 = _sha256_bytes(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    inference_deadline_ref = [None]
    environment = _installed_environment()
    environment_sha256 = _sha256_bytes(json.dumps(
        environment, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8"))
    run = {
        "schema_version": RUN_SCHEMA_VERSION_V2 if version == 2 else RUN_SCHEMA_VERSION_V1,
        "producer_version": PRODUCER_VERSION_V2 if version == 2 else PRODUCER_VERSION,
        **({
            "generation_configuration": {
                "effective_model_config": None,
                "requested_overrides": GENERATION.copy(),
                "actual_time_limit_source": "remaining inference wall budget",
                "status": "MODEL_NOT_LOADED",
            },
        } if version == 2 else {}),
        "status": "RUNNING",
        **({"run_kind": run_kind} if version == 2 else {}),
        "execution_mode": "SOFTWARE_TEST_ONLY" if generate is not None else "USER_LOCAL_REAL_MODEL",
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION} if generate is None else None,
        "started_at_utc": started, "input_generated_at_utc": data["input"]["generated_at_utc"],
        "input_manifest_sha256": data["input_sha256"],
        "input_snapshot_sha256": _sha256_bytes(data["input_bytes"]),
        "protocol_sha256": data["protocol_sha256"], "prompt_sha256": data["prompt_sha256"],
        "config_sha256": _sha256_bytes(config_bytes), "plan_sha256": plan_sha256,
        "source_sha256": source_hashes,
        "input_git_commit": data["input"]["git_commit"],
        "environment": environment, "environment_sha256": environment_sha256,
        "runtime_git_commit": _git_commit(), "cache_dir": str(cache_path),
        "preflight": None, "snapshot_path": None, "model_snapshot_file_sha256": None, "failure": None,
        "model_loaded": False,
        **({"current_execution_stage": "initialization"} if version == 2 else {}),
        "budgets_seconds": TIME_BUDGETS_SECONDS,
        "deadline_limitation": config["deadline_limitation"],
    }
    _write_run(output_path, run, predictions)
    setup_deadline = start_monotonic + TIME_BUDGETS_SECONDS["setup"]
    overall_deadline = start_monotonic + TIME_BUDGETS_SECONDS["overall"]
    frame_cache = {}

    def set_execution_stage(stage: str) -> None:
        if version != 2:
            return
        run["current_execution_stage"] = stage
        _write_run(output_path, run, predictions)

    try:
        if not any(case["images"] is not None for case in data["cases"]):
            predictions["challenge_selection"] = (
                {"status": "FIXED", "case_ids": [], "reason": "NO_VALID_BOTH_ORDERS"}
                if version == 2 else {"status": "FIXED", "case_ids": []}
            )
        else:
            if generate is None:
                set_execution_stage("preflight")
                run["preflight"] = preflight()
                _write_run(output_path, run, predictions)
                model, processor, torch, snapshot = _runtime(
                    cache_path, setup_deadline, overall_deadline, run["preflight"],
                    progress_callback=set_execution_stage if version == 2 else None,
                )
                run["snapshot_path"] = str(snapshot)
                run["model_loaded"] = True
                if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
                    raise TimeoutError("producer setup exceeded its wall-time budget after model load")
                set_execution_stage("snapshot_provenance")
                if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
                    raise TimeoutError("producer setup exceeded its wall-time budget before snapshot hashing")
                run["model_snapshot_file_sha256"] = (
                    _snapshot_file_hashes_v2(snapshot) if version == 2 else _snapshot_file_hashes(snapshot)
                )
                if version == 2:
                    run["generation_configuration"].update(
                        effective_model_config=model.generation_config.to_dict(),
                        status="CAPTURED",
                    )
                    _write_run(output_path, run, predictions)
                generate_call = _real_generate(
                    model, processor, torch,
                    lambda: inference_deadline_ref[0] - time.monotonic(),
                )
            else:
                generate_call = generate
            if time.monotonic() >= setup_deadline or time.monotonic() >= overall_deadline:
                raise TimeoutError("producer setup exceeded its wall-time budget")
            inference_deadline = min(time.monotonic() + TIME_BUDGETS_SECONDS["inference"], overall_deadline)
            inference_deadline_ref[0] = inference_deadline
            run["inference_started_at_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            for case_record, saved_case in zip(data["cases"], predictions["cases"]):
                if case_record["images"] is None:
                    continue
                for call_key, orientation in (("forward", "FORWARD"), ("reverse", "REVERSE")):
                    call = saved_case[call_key]
                    if time.monotonic() >= inference_deadline or time.monotonic() >= overall_deadline:
                        raise TimeoutError("producer execution exceeded its wall-time budget before a generation call")
                    order = ("a", "b") if orientation == "FORWARD" else ("b", "a")
                    rendered, scales = [], []
                    call_started = time.monotonic()
                    try:
                        set_execution_stage("input_render")
                        for side in order:
                            record = case_record["images"][side]
                            if record["path"] not in frame_cache:
                                frame_cache[record["path"]] = _render_image(record)
                            frame, scale = frame_cache[record["path"]]
                            rendered.append(frame)
                            scales.append(scale)
                        set_execution_stage("prompt_binding")
                        prompt = _instantiate_prompt(data["prompt"], rendered[0], rendered[1])
                        call["frame_transforms"] = {
                            "input_order": list(order), "images": scales,
                            "prompt_dimensions": [
                                {"width": rendered[0].width, "height": rendered[0].height},
                                {"width": rendered[1].width, "height": rendered[1].height},
                            ],
                        }
                        _write_run(output_path, run, predictions)
                        set_execution_stage("generation")
                        generated = generate_call(rendered[0], rendered[1], prompt)
                        raw_text = generated if version == 1 else None
                    except BaseException as error:
                        call["status"] = "FAILED"
                        call["invalid_reason"] = f"{type(error).__name__}: {error}"
                        call["call_seconds"] = time.monotonic() - call_started
                        run["status"] = "FAILED"
                        run["failure"] = {
                            "type": type(error).__name__, "message": str(error),
                            "case_id": case_record["case_id"], "orientation": orientation,
                            **({"stage": run["current_execution_stage"]} if version == 2 else {}),
                        }
                        _write_run(output_path, run, predictions)
                        raise
                    call["call_seconds"] = time.monotonic() - call_started
                    if version == 2:
                        set_execution_stage("output_validation")
                        try:
                            _record_v2_output(call, generated, scales, orientation)
                        except Exception as error:
                            call["status"] = "FAILED"
                            call["invalid_reason"] = f"{type(error).__name__}: {error}"
                            run["status"] = "FAILED"
                            run["failure"] = {
                                "type": type(error).__name__, "message": str(error),
                                "case_id": case_record["case_id"], "orientation": orientation,
                                "stage": run["current_execution_stage"],
                            }
                            _write_run(output_path, run, predictions)
                            raise
                    elif not isinstance(raw_text, str):
                        call["status"] = "INVALID_OUTPUT"
                        call["invalid_reason"] = "generator output must be text"
                        call["raw_type"] = type(raw_text).__name__
                    else:
                        call["raw_text"] = raw_text
                        try:
                            prediction = _validate_prediction(raw_text, scales)
                        except (ValueError, json.JSONDecodeError, TypeError) as error:
                            call["status"] = "INVALID_OUTPUT"
                            call["invalid_reason"] = f"{type(error).__name__}: {error}"
                        except Exception as error:
                            call["status"] = "FAILED"
                            call["invalid_reason"] = f"{type(error).__name__}: {error}"
                            run["status"] = "FAILED"
                            run["failure"] = {
                                "type": type(error).__name__, "message": str(error),
                                "case_id": case_record["case_id"], "orientation": orientation,
                                **({"stage": run["current_execution_stage"]} if version == 2 else {}),
                            }
                            _write_run(output_path, run, predictions)
                            raise
                        else:
                            call["status"] = "VALID"
                            call["prediction"] = prediction
                            call["mapped_prediction"] = _mapped_prediction(prediction, orientation)
                    _write_run(output_path, run, predictions)
                    if time.monotonic() >= inference_deadline or time.monotonic() >= overall_deadline:
                        raise TimeoutError("producer execution exceeded its wall-time budget after a generation call")
        set_execution_stage("completion")
        predictions["challenge_selection"] = (
            _challenge_selection_v2(predictions, completed=True)
            if version == 2 else {
                "status": "FIXED", "case_ids": _challenge_ids(predictions),
            }
        )
        run["status"] = "COMPLETED"
        run["finished_at_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        _write_run(output_path, run, predictions)
    except TimeoutError as error:
        if run["status"] == "RUNNING":
            run["status"] = "INCOMPLETE"
            run["failure"] = {
                "type": type(error).__name__, "message": str(error),
                **({"stage": run["current_execution_stage"]} if version == 2 else {}),
            }
        run.setdefault("finished_at_utc", datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
        if version == 2:
            predictions["challenge_selection"] = _challenge_selection_v2(predictions, completed=False)
        _write_run(output_path, run, predictions)
        _atomic_write_json(_build_versioned_report(run, predictions, config), output_path / "report.json")
        raise
    except BaseException as error:
        if run["status"] == "RUNNING":
            run["status"] = "FAILED"
            run["failure"] = {
                "type": type(error).__name__, "message": str(error),
                **({"stage": run["current_execution_stage"]} if version == 2 else {}),
            }
        run.setdefault("finished_at_utc", datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
        if version == 2:
            predictions["challenge_selection"] = _challenge_selection_v2(predictions, completed=False)
        _write_run(output_path, run, predictions)
        _atomic_write_json(_build_versioned_report(run, predictions, config), output_path / "report.json")
        raise
    _, saved_run, saved_predictions, saved_config = _load_versioned_saved_run(output_path)
    report = _build_versioned_report(saved_run, saved_predictions, saved_config)
    _atomic_write_json(report, output_path / "report.json")
    return report


def _write_synthetic_smoke_input(folder: Path) -> list[str]:
    folder.mkdir()
    names = ["synthetic-a.png", "synthetic-b.png"]
    colors = [(236, 226, 206), (218, 232, 238)]
    for index, (name, color) in enumerate(zip(names, colors)):
        image = Image.new("RGB", (224, 168), color)
        draw = ImageDraw.Draw(image)
        draw.rectangle((20 + 8 * index, 24, 203 - 6 * index, 143), fill=(96, 120, 112))
        draw.rectangle((38, 38 + 10 * index, 184, 54 + 10 * index), fill=(238, 180, 86))
        for x in (56, 88, 120, 152):
            draw.ellipse((x - 5, 82 + index * 4, x + 5, 92 + index * 4), fill=(62, 70, 80))
        image.save(folder / name, format="PNG")

    protocol = b"Synthetic geometric producer smoke input; no animal images or labels.\n"
    prompt = CANONICAL_PROMPT.encode("utf-8")
    (folder / "protocol.txt").write_bytes(protocol)
    (folder / "prompt.txt").write_bytes(prompt)
    image_records = {}
    for side, name in zip(("a", "b"), names):
        path = folder / name
        image_records[side] = {
            "path": name, "sha256": _sha256_file(path), "width": 224, "height": 168,
        }
    manifest = {
        "schema_version": INPUT_SCHEMA_VERSION,
        "input_condition": INPUT_CONDITION,
        "git_commit": _producer_input_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "protocol_sha256": _sha256_bytes(protocol),
        "prompt_sha256": _sha256_bytes(prompt),
        "cases": [{
            "case_id": "synthetic-geometry-0", "stream": False,
            "images": image_records, "technical_failure": None,
        }],
    }
    (folder / "input.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return names


def run_producer_smoke(
    output: str | Path,
    cache_dir: str | Path,
    *,
    generate: Callable[[Image.Image, Image.Image, str], str | dict] | None = None,
) -> dict:
    """Exercise the v2 engine on deterministic synthetic geometry images."""
    output_path = Path(output).resolve()
    if output_path.exists():
        raise FileExistsError(f"producer output already exists: {output_path}")
    _require_source_context()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = []
    with tempfile.TemporaryDirectory(prefix="pferi-producer-smoke-") as temporary:
        input_folder = Path(temporary) / "input"
        names = _write_synthetic_smoke_input(input_folder)
        try:
            return run_producer(
                input_folder, output_path, cache_dir, generate=generate,
                version=2, run_kind="SYNTHETIC_GEOMETRY_SMOKE",
            )
        finally:
            if output_path.is_dir():
                for name in names:
                    (output_path / name).write_bytes((input_folder / name).read_bytes())
