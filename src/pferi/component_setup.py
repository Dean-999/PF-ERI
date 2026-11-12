"""Build and qualify one isolated CPU component runtime; never run a model."""

from __future__ import annotations

import hashlib
import difflib
import copy
import json
import os
import shutil
import stat
import tempfile
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from pferi.component_check_run import _binding, _bounded_process
from pferi.data.core import sha256_file
from pferi.io import _atomic_write_json
from pferi.risk_preparation import _canonical_hash, _git_commit, _root, _timestamp


PIPELINE_VERSION = "pferi.component_setup.1"
CONSTRAINTS = {
    "torch": "2.1.2", "torchvision": "0.16.2", "numpy": "1.26.4",
    "mmcv": "2.1.0", "mmengine": "0.10.7", "mmpose": "1.3.2",
    "opencv-python": "4.10.0.84",
}
FRAMEWORK_DEPENDENCIES = {"mmdet": "3.2.0"}
MMPose_REVISION = "759b39c13fea6ba094afc1fa932f51dc1b11cbf9"
ASSET_SPECS = {
    "mmpose_source": {
        "source_url": f"https://github.com/open-mmlab/mmpose/archive/{MMPose_REVISION}.tar.gz",
        "revision": MMPose_REVISION,
        "license": "Apache-2.0 MMPose source repository",
    },
    "xfeat_checkpoint": {
        "source_url": "https://raw.githubusercontent.com/verlab/accelerated_features/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/weights/xfeat.pt",
        "revision": "e92685f57f8318b18725c5c8c0bd28c7fe188d9a",
        "size_bytes": 6247949,
        "git_blob_sha1": "9da942e9c7406b8add3746bf98d4b1840233cd92",
        "license": "Apache-2.0 repository; no separate checkpoint statement located; checkpoint-specific terms UNKNOWN",
    },
    "animalpose_config": {
        "source_url": f"https://raw.githubusercontent.com/open-mmlab/mmpose/{MMPose_REVISION}/configs/animal_2d_keypoint/topdown_heatmap/animalpose/td-hm_hrnet-w32_8xb64-210e_animalpose-256x256.py",
        "revision": MMPose_REVISION,
        "git_blob_sha1": "2680fe8956e7b1cbf186b1c536204917478d721f",
        "license": "Apache-2.0 MMPose source repository",
    },
    "animalpose_checkpoint": {
        "source_url": "https://download.openmmlab.com/mmpose/animal/hrnet/hrnet_w32_animalpose_256x256-1aa7f075_20210426.pth",
        "revision": "official MMPose model-index URL; publisher revision not supplied",
        "size_bytes": 114597603,
        "license": "UNKNOWN; the official index provides no independent checkpoint-license grant",
    },
}
SETUP_CONFIG = {
    "python_version": "3.11",
    "package_index": "https://pypi.org/simple",
    "packages": CONSTRAINTS,
    "build_tools": {
        "pip": "25.3", "setuptools": "69.5.1", "wheel": "0.45.1",
        "ninja": "<2", "Cython": "0.29.37", "psutil": "unconstrained",
    },
    "sources": ASSET_SPECS,
    "overall_seconds": 1800,
    "rss_limit_bytes": 4 * 1024**3,
    "runtime_directory_limit_bytes": 8 * 1024**3,
    "compiler_jobs": 2,
    "models_constructed": False,
    "checkpoints_loaded": False,
    "inference_or_training": False,
}
BUILD_ENV = {
    "MAX_JOBS": "2", "CMAKE_BUILD_PARALLEL_LEVEL": "2",
    "MMCV_WITH_OPS": "1", "FORCE_CUDA": "0", "MMCV_WITH_MPS": "0",
    "UV_HTTP_RETRIES": "0", "UV_CONCURRENT_BUILDS": "1",
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
}
SETUP_CONFIG["build_environment"] = BUILD_ENV
IMPLEMENTATION_FILES = (
    "src/pferi/component_setup.py", "scripts/setup_components.py",
    "src/pferi/component_check_run.py", "src/pferi/pose.py",
    "src/pferi/risk_preparation.py", "src/pferi/data/core.py", "src/pferi/io.py",
)
ANIMALPOSE_CONFIG_RELATIVE = Path(
    "configs/animal_2d_keypoint/topdown_heatmap/animalpose/"
    "td-hm_hrnet-w32_8xb64-210e_animalpose-256x256.py"
)
ANIMALPOSE_BASE_RELATIVE = Path("configs/_base_")
HEADER_FIX_COMMIT = "e8662e836a84a6a72deda4ab0d3c0ff4f996ffab"
INVALID_SPECIALIZATION = (
    "template <typename T, typename Tag, typename ... M>\n"
    "struct is_arithmetic<::strong::type<T, Tag, M...>>\n"
    "  : is_base_of<::strong::arithmetic::modifier<::strong::type<T, Tag, M...>>,\n"
    "               ::strong::type<T, Tag, M...>>\n"
    "{\n};\n"
)


def header_repair_candidate(original: str) -> str:
    """Prepare the exact upstream deletion, without modifying any installed file."""
    if original.count(INVALID_SPECIALIZATION) != 1:
        raise ValueError("installed header does not contain exactly one upstream repair target")
    return original.replace(INVALID_SPECIALIZATION, "", 1)


def prepare_header_repair() -> dict:
    root = _root()
    folder = root / "outputs/m2/component_check"
    paths = (folder / "header_repair.json", folder / "header_repair.patch")
    if any(path.exists() for path in paths):
        raise FileExistsError("header repair proposal already exists")
    setup_path = folder / "setup.json"
    setup = json.loads(setup_path.read_text())
    if setup["status"] != "FAILED" or setup["failure_stage"] != "mmcv_build":
        raise ValueError("header proposal requires the observed failed MMCV build")
    log = Path(setup["steps"][-1]["stderr_log"])
    if "'is_arithmetic' cannot be specialized" not in log.read_text():
        raise ValueError("build did not report the matching upstream header error")
    header = (Path(setup["runtime_directory"]) / "environment/lib/python3.11/site-packages/torch"
              / "include/c10/util/strong_type.h")
    original = header.read_bytes().decode("utf-8")
    candidate = header_repair_candidate(original)
    patch_text = "".join(difflib.unified_diff(
        original.splitlines(keepends=True), candidate.splitlines(keepends=True),
        fromfile="a/torch/include/c10/util/strong_type.h",
        tofile="b/torch/include/c10/util/strong_type.h"))
    paths[1].write_text(patch_text)
    manifest = {"failed_setup": _binding(setup_path), "compiler_log": _binding(log),
                "installed_header": _binding(header)}
    config = {"upstream_commit": HEADER_FIX_COMMIT, "deleted_lines": 6,
              "added_lines": 0, "compiler_warning_suppression": False,
              "full_rebuild_admitted": False}
    proposal = {
        "schema_version": "pferi.component_header_repair.1",
        "pipeline_version": PIPELINE_VERSION, "git_commit": _git_commit(root),
        "generated_at": _timestamp(), "status": "PROPOSED_NOT_APPLIED",
        "config": config, "config_sha256": _canonical_hash(config),
        "source_url": f"https://github.com/pytorch/pytorch/commit/{HEADER_FIX_COMMIT}",
        "input_manifest": manifest, "input_manifest_sha256": _canonical_hash(manifest),
        "candidate_header_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
        "patch": _binding(paths[1]), "model_calls": 0,
        "interpretation": "UPSTREAM_SOURCE_REPAIR_REQUIRES_A_SEPARATE_BUILD_AND_QUALIFICATION",
    }
    _atomic_write_json(proposal, paths[0])
    return proposal


def _git_blob_sha1(path: Path) -> str:
    size = path.stat().st_size
    digest = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_binding(path: Path) -> dict[str, str]:
    return {**_binding(path), "git_blob_sha1": _git_blob_sha1(path)}


def _verify_constraints(path: Path) -> None:
    found: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, version = line.split("==", 1)
        found.setdefault(name.lower().replace("_", "-"), set()).add(version)
    missing = {name: version for name, version in CONSTRAINTS.items()
               if found.get(name) != {version}}
    if missing:
        raise ValueError(f"component runtime constraints do not match required pins: {missing}")


def _qualification_program(*, include_declared_framework_dependencies=True) -> str:
    program = r'''import hashlib, importlib.metadata, json, platform, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
output = Path(sys.argv[2])
from mmengine import Config
from mmpose.apis import init_model, inference_topdown
from mmpose.datasets.datasets.utils import parse_pose_metainfo
from mmcv.ops import nms
import mmpose, torch
from pferi.pose import ANIMALPOSE_KEYPOINT_NAMES
package = Path(mmpose.__file__).resolve().parent
config = package / '.mim' / 'configs' / 'animal_2d_keypoint' / 'topdown_heatmap' / 'animalpose' / 'td-hm_hrnet-w32_8xb64-210e_animalpose-256x256.py'
default_runtime = package / '.mim' / 'configs' / '_base_' / 'default_runtime.py'
dataset_metainfo = package / '.mim' / 'configs' / '_base_' / 'datasets' / 'animalpose.py'
cfg = Config.fromfile(str(config))
meta = parse_pose_metainfo({'from_file': str(dataset_metainfo)})
names = [meta['keypoint_id2name'][i] for i in range(meta['num_keypoints'])]
if names != list(ANIMALPOSE_KEYPOINT_NAMES):
    raise RuntimeError('AnimalPose metainfo differs from the fixed AnimalPose20 taxonomy')
if (cfg.model.backbone.type != 'HRNet' or cfg.model.head.out_channels != 20
        or cfg.model.data_preprocessor.bgr_to_rgb is not True):
    raise RuntimeError('AnimalPose config differs from the nominated HRNet-W32/20/RGB condition')
boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=torch.float32, device='cpu')
scores = torch.tensor([0.9, 0.8], dtype=torch.float32, device='cpu')
_, keep = nms(boxes, scores, iou_threshold=0.5)
if keep.device.type != 'cpu' or keep.tolist() != [0]:
    raise RuntimeError('MMCV native CPU NMS operator returned an unexpected result')
def binding(path):
    data = path.read_bytes()
    digest = hashlib.sha1(b'blob ' + str(len(data)).encode('ascii') + b'\0' + data).hexdigest()
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(data).hexdigest(), 'git_blob_sha1': digest}
packages = {name: importlib.metadata.version(name) for name in (
    'torch', 'torchvision', 'numpy', 'mmcv', 'mmengine', 'mmpose'__FRAMEWORK_PACKAGE__, 'opencv-python',
    'Pillow', 'PyYAML', 'pandas', 'tqdm', 'pytest', 'pip', 'setuptools', 'wheel',
    'ninja', 'Cython', 'psutil')}
expected = {'torch': '2.1.2', 'torchvision': '0.16.2', 'numpy': '1.26.4',
            'mmcv': '2.1.0', 'mmengine': '0.10.7', 'mmpose': '1.3.2',
            'opencv-python': '4.10.0.84'__FRAMEWORK_EXPECTED__}
if any(packages[name] != version for name, version in expected.items()):
    raise RuntimeError('installed candidate versions differ from the pinned setup contract')
record = {
    'status': 'QUALIFIED_SOFTWARE_ONLY',
    'model_calls': 0, 'models_constructed': 0, 'checkpoints_loaded': 0,
    'inference_calls': 0, 'training_calls': 0,
    'api_imports': ['mmpose.apis.init_model', 'mmpose.apis.inference_topdown'],
    'runtime': {'python': sys.version, 'executable': sys.executable,
                'platform': platform.platform(), 'machine': platform.machine(),
                'packages': packages},
    'mmpose_package_dir': str(package),
    'config': {**binding(config), 'backbone_type': cfg.model.backbone.type,
               'head_type': cfg.model.head.type, 'head_out_channels': cfg.model.head.out_channels,
               'bgr_to_rgb': cfg.model.data_preprocessor.bgr_to_rgb},
    'animalpose_metainfo': {**binding(dataset_metainfo), 'dataset_name': meta['dataset_name'],
                            'num_keypoints': meta['num_keypoints'], 'keypoint_names': names},
    'inherited_source_bindings': {'default_runtime': binding(default_runtime),
                                  'animalpose_dataset_metainfo': binding(dataset_metainfo)},
    'cpu_operator': {'status': 'PASS', 'name': 'mmcv.ops.nms', 'device': 'cpu',
                     'keep_indices': keep.tolist()},
}
output.write_text(json.dumps(record, sort_keys=True, indent=2) + '\n', encoding='utf-8')
'''
    framework_package = ", 'mmdet'" if include_declared_framework_dependencies else ""
    framework_expected = ", 'mmdet': '3.2.0'" if include_declared_framework_dependencies else ""
    return program.replace("__FRAMEWORK_PACKAGE__", framework_package).replace(
        "__FRAMEWORK_EXPECTED__", framework_expected)


def _runtime_bytes(runtime: Path) -> int:
    return sum(path.stat().st_size for path in runtime.rglob("*") if path.is_file())


def _incomplete(error: BaseException) -> bool:
    return (isinstance(error, (TimeoutError, MemoryError, KeyboardInterrupt))
            or isinstance(error, OSError) and (
                "component output exceeded byte limit" in str(error)
                or "runtime directory exceeded 8 GiB" in str(error)
            ))


def _metadata_preflight_program() -> str:
    packages = sorted({
        *(name for name in CONSTRAINTS if name in {"torch", "torchvision", "numpy"}),
        *SETUP_CONFIG["build_tools"].keys(),
    })
    return (
        "import importlib.metadata, json, sys\n"
        f"names = {packages!r}\n"
        "print(json.dumps({'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'packages': {name: importlib.metadata.version(name) for name in names}}))\n"
    )


def _validate_runtime_metadata(record: dict) -> None:
    if not record.get("python_version", "").startswith("3.11."):
        raise RuntimeError("isolated runtime is not using Python 3.11")
    versions = record.get("packages", {})
    expected = {
        **{name: version for name, version in CONSTRAINTS.items()
           if name in {"torch", "torchvision", "numpy"}},
        **{name: version for name, version in SETUP_CONFIG["build_tools"].items()
           if version not in {"<2", "unconstrained"}},
    }
    if any(versions.get(name) != version for name, version in expected.items()):
        raise RuntimeError("installed core or build-tool versions differ from the setup contract")
    ninja = versions.get("ninja", "")
    if not ninja or int(ninja.split(".", 1)[0]) >= 2 or not versions.get("psutil"):
        raise RuntimeError("installed ninja or psutil version differs from the setup contract")


def _atomic_replace_bytes(path: Path, content: bytes, mode: int) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _validate_header_repair(root: Path, runtime: Path) -> dict:
    folder = root / "outputs/m2/component_check"
    setup_path = folder / "setup.json"
    proposal_path = folder / "header_repair.json"
    patch_path = folder / "header_repair.patch"
    receipt_path = folder / "header_repair/run.json"
    backup_directory = runtime / "header_repair"
    if any(path.exists() or path.is_symlink() for path in (receipt_path.parent, backup_directory)):
        raise FileExistsError("header rebuild receipt or archive already exists; rebuild cannot be repeated")

    prior = json.loads(setup_path.read_text(encoding="utf-8"))
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    if (prior.get("schema_version") != PIPELINE_VERSION
            or prior.get("pipeline_version") != PIPELINE_VERSION
            or prior.get("status") != "FAILED" or prior.get("failure_stage") != "mmcv_build"
            or prior.get("runtime_directory") != str(runtime)
            or not prior.get("steps") or prior["steps"][-1].get("stage") != "mmcv_build"
            or prior["steps"][-1].get("status") != "FAILED"
            or prior.get("config") not in (
                SETUP_CONFIG,
                {**SETUP_CONFIG, "declared_framework_dependencies": FRAMEWORK_DEPENDENCIES},
            )
            or prior.get("config_sha256") != _canonical_hash(prior.get("config"))
            or prior.get("input_manifest_sha256") != _canonical_hash(prior.get("input_manifest"))
            or set(prior.get("implementation_sha256", {})) != set(IMPLEMENTATION_FILES)):
        raise ValueError("header rebuild requires the exact recorded failed MMCV setup inputs")

    inputs = prior["input_manifest"]
    constraints_path = root / "configs/component_runtime.in"
    constraints = _binding(constraints_path)
    if inputs.get("constraints") != constraints:
        raise ValueError("canonical runtime constraints changed since the failed setup")
    protected = inputs.get("protected_project_files", {})
    expected_protected = {
        "uv_lock": _binding(root / "uv.lock"),
        "original_venv_config": _binding(root / ".venv/pyvenv.cfg"),
    }
    if protected != expected_protected:
        raise ValueError("protected project files changed since the failed setup")
    if inputs.get("mmpose_source_declaration") != ASSET_SPECS["mmpose_source"]:
        raise ValueError("pinned MMPose source declaration changed since the failed setup")

    header = (runtime / "environment/lib/python3.11/site-packages/torch/include/c10/util/strong_type.h")
    try:
        header.resolve(strict=True).relative_to(runtime.resolve(strict=True))
    except ValueError:
        raise ValueError("installed header is not the expected file under the isolated runtime")
    original_bytes = header.read_bytes()
    original_text = original_bytes.decode("utf-8")
    candidate_text = header_repair_candidate(original_text)
    candidate_bytes = candidate_text.encode("utf-8")
    header_binding = _binding(header)

    last_step = prior["steps"][-1]
    compiler_log = Path(last_step["stderr_log"])
    if ("error: 'is_arithmetic' cannot be specialized:" not in compiler_log.read_text(encoding="utf-8")
            or Path(proposal["input_manifest"]["compiler_log"]["path"]).resolve() != compiler_log.resolve()):
        raise ValueError("failed MMCV log does not contain the exact upstream specialization diagnostic")
    expected_manifest = {
        "failed_setup": _binding(setup_path),
        "compiler_log": _binding(compiler_log),
        "installed_header": header_binding,
    }
    config = {"upstream_commit": HEADER_FIX_COMMIT, "deleted_lines": 6,
              "added_lines": 0, "compiler_warning_suppression": False,
              "full_rebuild_admitted": False}
    patch_text = "".join(difflib.unified_diff(
        original_text.splitlines(keepends=True), candidate_text.splitlines(keepends=True),
        fromfile="a/torch/include/c10/util/strong_type.h",
        tofile="b/torch/include/c10/util/strong_type.h"))
    if (proposal.get("schema_version") != "pferi.component_header_repair.1"
            or proposal.get("status") != "PROPOSED_NOT_APPLIED"
            or proposal.get("pipeline_version") != PIPELINE_VERSION
            or proposal.get("git_commit") != prior.get("git_commit")
            or proposal.get("source_url") != f"https://github.com/pytorch/pytorch/commit/{HEADER_FIX_COMMIT}"
            or proposal.get("model_calls") != 0
            or proposal.get("config") != config
            or proposal.get("config_sha256") != _canonical_hash(config)
            or proposal.get("input_manifest") != expected_manifest
            or proposal.get("input_manifest_sha256") != _canonical_hash(expected_manifest)
            or proposal.get("candidate_header_sha256") != hashlib.sha256(candidate_bytes).hexdigest()
            or proposal.get("patch") != _binding(patch_path)
            or patch_path.read_text(encoding="utf-8") != patch_text):
        raise ValueError("header proposal or full patch differs from the exact prepared upstream deletion")
    if inputs.get("python_executable") is None:
        raise ValueError("failed setup does not bind its Python executable")

    return {
        "prior": prior, "proposal": proposal, "setup_path": setup_path,
        "proposal_path": proposal_path, "patch_path": patch_path,
        "receipt_path": receipt_path, "backup_directory": backup_directory,
        "constraints_path": constraints_path, "protected": expected_protected,
        "compiler_log": compiler_log, "header": header,
        "original_bytes": original_bytes, "candidate_bytes": candidate_bytes,
        "header_binding": header_binding, "candidate_sha256": hashlib.sha256(candidate_bytes).hexdigest(),
        "setup_binding": _binding(setup_path), "proposal_binding": _binding(proposal_path),
        "patch_binding": _binding(patch_path), "compiler_log_binding": _binding(compiler_log),
        "constraints_binding": constraints,
    }


def _mmcv_native_artifacts(runtime: Path) -> dict:
    cache = runtime / "cache/sdists-v9/pypi/mmcv/2.1.0"
    builds = sorted(cache.glob("*/src/build/lib*/mmcv/_ext*.so"))
    installed = sorted((runtime / "environment/lib/python3.11/site-packages/mmcv").glob("_ext*.so"))
    if len(builds) != 1 or len(installed) != 1:
        raise ValueError("expected one retained MMCV build artifact and one installed native extension")
    build_binding, installed_binding = _binding(builds[0]), _binding(installed[0])
    if build_binding["sha256"] != installed_binding["sha256"]:
        raise ValueError("installed MMCV extension differs from its retained native build artifact")
    return {"build_artifact": build_binding, "installed_extension": installed_binding}


def _validate_declared_dependency_completion(root: Path, runtime: Path) -> dict:
    receipt_path = root / "outputs/m2/component_check/header_repair/run.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"header repair receipt is missing: {receipt_path}")
    prior = json.loads(receipt_path.read_text(encoding="utf-8"))
    if prior.get("declared_dependency_completion") is not None:
        raise FileExistsError("declared-dependency completion was already attempted")
    if (prior.get("status") != "FAILED" or prior.get("failure_stage") != "software_qualification"
            or prior.get("runtime_directory") != str(runtime)):
        raise ValueError("declared-dependency completion requires the failed header qualification run")
    expected_steps = [
        ("existing_runtime_metadata_preflight", "COMPLETED"), ("uv_version", "COMPLETED"),
        ("mmcv_build", "COMPLETED"), ("mmpose_source_download", "COMPLETED"),
        ("mmpose_install", "COMPLETED"), ("xfeat_checkpoint_download", "COMPLETED"),
        ("animalpose_checkpoint_download", "COMPLETED"), ("software_qualification", "FAILED"),
    ]
    if ([(step.get("stage"), step.get("status")) for step in prior.get("steps", [])] != expected_steps
            or set(prior.get("implementation_sha256", {})) != set(IMPLEMENTATION_FILES)
            or prior.get("input_manifest_sha256") != _canonical_hash(prior.get("input_manifest"))
            or any(prior.get(key) != 0 for key in (
                "model_calls", "models_constructed", "checkpoints_loaded", "inference_calls", "training_calls"))):
        raise ValueError("declared-dependency completion requires the exact eight-step failed run")

    receipt_inputs = prior["input_manifest"]
    folder = root / "outputs/m2/component_check"
    for name, path in (
            ("failed_setup", folder / "setup.json"),
            ("header_repair_proposal", folder / "header_repair.json"),
            ("header_repair_patch", folder / "header_repair.patch")):
        if receipt_inputs.get(name) != _binding(path):
            raise ValueError(f"frozen header-repair input changed: {name}")
    for name in ("failed_compiler_log", "constraints", "python_executable", "runtime_python", "uv_executable",
                 "mmpose_source_archive", "xfeat_checkpoint", "animalpose_checkpoint"):
        binding = receipt_inputs[name]
        if _binding(Path(binding["path"])) != {key: binding[key] for key in ("path", "sha256")}:
            raise ValueError(f"header setup input changed before declared-dependency completion: {name}")
    constraints_path = root / "configs/component_runtime.in"
    _verify_constraints(constraints_path)
    if receipt_inputs["constraints"] != _binding(constraints_path):
        raise ValueError("canonical runtime constraints changed before dependency completion")
    if receipt_inputs["mmpose_source_declaration"] != ASSET_SPECS["mmpose_source"]:
        raise ValueError("pinned MMPose source declaration changed before dependency completion")
    for name, path in (("uv_lock", root / "uv.lock"),
                       ("original_venv_config", root / ".venv/pyvenv.cfg")):
        expected = receipt_inputs["protected_project_files"][name]
        if _binding(path) != expected or prior["protected_project_files"][name] != {**expected, "unchanged": True}:
            raise ValueError(f"protected project file changed before dependency completion: {name}")

    repair = prior["header_repair"]
    archive_binding = receipt_inputs["installed_header_before"]
    archive = Path(archive_binding["path"])
    header = Path(repair["installed_header_before"]["path"])
    expected_archive = runtime / "header_repair/strong_type.h"
    expected_header = (runtime / "environment/lib/python3.11/site-packages/torch/include/c10/util/strong_type.h")
    if (archive.resolve(strict=True) != expected_archive.resolve(strict=True)
            or header.resolve(strict=True) != expected_header.resolve(strict=True)):
        raise ValueError("header completion paths differ from the archived and installed runtime targets")
    if (_binding(archive) != archive_binding
            or repair.get("archived_original_header") != archive_binding
            or repair.get("status") != "APPLIED_THEN_CHANGED"
            or repair.get("source_commit") != HEADER_FIX_COMMIT
            or repair.get("installed_header_after") != _binding(header)
            or _binding(header)["sha256"] != archive_binding["sha256"]):
        raise ValueError("runtime header no longer matches the exact archived original header state")
    original_text = archive.read_bytes().decode("utf-8")
    candidate_hash = hashlib.sha256(header_repair_candidate(original_text).encode("utf-8")).hexdigest()
    before_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    upstream_repair = {
        "commit": HEADER_FIX_COMMIT,
        "header_sha256_before": before_hash,
        "header_sha256_after": candidate_hash,
    }
    base_config = {**SETUP_CONFIG, "declared_framework_dependencies": FRAMEWORK_DEPENDENCIES,
                   "upstream_header_repair": upstream_repair}
    legacy_config = {**SETUP_CONFIG, "upstream_header_repair": upstream_repair}
    if (prior.get("config") not in (legacy_config, base_config)
            or prior.get("config_sha256") != _canonical_hash(prior["config"])):
        raise ValueError("header rebuild config differs from the exact declared setup conditions")

    mmpose_install = prior["steps"][4]
    install_log = (Path(mmpose_install["stdout_log"]).read_text(encoding="utf-8")
                   + Path(mmpose_install["stderr_log"]).read_text(encoding="utf-8"))
    if "~ torch==2.1.2" not in install_log:
        raise ValueError("Torch header restoration is not bound to the observed same-version reinstall")
    failure = prior["steps"][-1]
    failure_log = Path(failure["stderr_log"]).read_text(encoding="utf-8")
    expected_error = "ModuleNotFoundError: No module named 'mmdet'"
    if (failure.get("error", {}).get("type") != prior.get("error", {}).get("type")
            or failure.get("error", {}).get("message") != prior.get("error", {}).get("message")
            or failure.get("error", {}).get("type") != "RuntimeError"
            or expected_error not in failure_log
            or not failure_log.rstrip().endswith(expected_error)):
        raise ValueError("software qualification did not fail only on the missing declared MMDetection package")
    qualification_commands = {
        (str(runtime / "environment/bin/python"), "-c", _qualification_program(),
         str(root / "src"), str(runtime / "qualification.json")),
        (str(runtime / "environment/bin/python"), "-c",
         _qualification_program(include_declared_framework_dependencies=False),
         str(root / "src"), str(runtime / "qualification.json")),
    }
    if tuple(failure.get("command", ())) not in qualification_commands:
        raise ValueError("recorded missing-MMDetection failure is not the pinned qualification command")
    for name in ("qualification.json", "asset_manifest.json", "dependencies.freeze"):
        path = runtime / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"completion output already exists: {path}")

    mmcv_step = prior["steps"][2]
    if ("mmcv==2.1.0" not in mmcv_step["command"]
            or datetime.fromisoformat(repair["applied_at"]) >= datetime.fromisoformat(mmcv_step["started_at"])):
        raise ValueError("patched header was not recorded before the successful MMCV native build")
    native = _mmcv_native_artifacts(runtime)
    recorded_native = prior.get("mmcv_native_build")
    if recorded_native is not None:
        build_header = recorded_native.get("build_time_header", {})
        if (recorded_native.get("status") != "CAPTURED_AFTER_SUCCESSFUL_MMCV_BUILD"
                or Path(build_header.get("path", "")).resolve(strict=True)
                != expected_header.resolve(strict=True)
                or build_header.get("sha256") != candidate_hash
                or recorded_native.get("archived_original_header") != archive_binding
                or recorded_native.get("build_artifact") != native["build_artifact"]
                or recorded_native.get("installed_extension") != native["installed_extension"]):
            raise ValueError("recorded MMCV build bindings differ from retained runtime artifacts")
        native_build = recorded_native
    else:
        native_build = {
            "status": "RECOVERED_FROM_RETAINED_BUILDOUTPUT",
            "recovered_at": _timestamp(), "build_time_header_sha256": candidate_hash,
            "archived_original_header": archive_binding, **native,
        }
    completion_age = (datetime.now(timezone.utc) - datetime.fromisoformat(prior["generated_at"])).total_seconds()
    if completion_age >= SETUP_CONFIG["overall_seconds"]:
        raise TimeoutError("original 1800-second setup budget is exhausted")
    return {
        "prior": prior, "receipt_path": receipt_path, "runtime_header_state": "ORIGINAL_HEADER_RESTORED_BY_TORCH_REINSTALL",
        "native_artifacts": native, "archived_original_header": archive_binding,
        "build_time_header_sha256": candidate_hash, "mmcv_native_build": native_build,
        "completion_age_seconds": completion_age,
        "config": base_config,
    }


def _qualify_and_freeze(root, runtime, env_python, uv, receipt, run_step, add_input,
                        check_budget, check_protected) -> None:
    qualification_path = runtime / "qualification.json"
    run_step("software_qualification", [str(env_python), "-c", _qualification_program(),
                                        str(root / "src"), str(qualification_path)])
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    if (qualification.get("status") != "QUALIFIED_SOFTWARE_ONLY"
            or any(qualification.get(key) != 0 for key in (
                "model_calls", "models_constructed", "checkpoints_loaded", "inference_calls", "training_calls"))
            or qualification.get("cpu_operator", {}).get("status") != "PASS"
            or qualification.get("cpu_operator", {}).get("keep_indices") != [0]):
        raise ValueError("software qualification did not satisfy the model-free CPU contract")

    package = Path(qualification["mmpose_package_dir"]).resolve(strict=True)
    config_path = package / ".mim" / ANIMALPOSE_CONFIG_RELATIVE
    default_runtime = package / ".mim" / ANIMALPOSE_BASE_RELATIVE / "default_runtime.py"
    dataset_metainfo = package / ".mim" / ANIMALPOSE_BASE_RELATIVE / "datasets/animalpose.py"
    archive_input = receipt["input_manifest"]["mmpose_source_archive"]
    archive_path = Path(archive_input["path"])
    expected_archive_path = runtime / f"sources/mmpose-{MMPose_REVISION}.tar.gz"
    if (receipt["input_manifest"].get("mmpose_source_declaration") != ASSET_SPECS["mmpose_source"]
            or archive_input.get("source_url") != ASSET_SPECS["mmpose_source"]["source_url"]
            or archive_input.get("revision") != MMPose_REVISION
            or archive_path.resolve(strict=True) != expected_archive_path.resolve(strict=True)
            or _binding(archive_path) != {key: archive_input[key] for key in ("path", "sha256")}):
        raise ValueError("MMPose source archive differs from its pinned input binding")
    source_root = f"mmpose-{MMPose_REVISION}"
    source_paths = {
        "animalpose_config": f"{source_root}/{ANIMALPOSE_CONFIG_RELATIVE.as_posix()}",
        "default_runtime": f"{source_root}/configs/_base_/default_runtime.py",
        "animalpose_dataset_metainfo": f"{source_root}/configs/_base_/datasets/animalpose.py",
    }
    try:
        with tarfile.open(archive_path, "r:gz") as source_archive:
            source_bytes = {}
            for name, member_path in source_paths.items():
                member = source_archive.getmember(member_path)
                extracted = source_archive.extractfile(member) if member.isfile() else None
                if extracted is None:
                    raise ValueError(f"pinned MMPose source archive is missing {member_path}")
                source_bytes[name] = extracted.read()
    except (OSError, tarfile.TarError, KeyError) as error:
        raise ValueError("could not read the pinned MMPose source files from its recorded archive") from error
    installed_sources = {
        "animalpose_config": config_path.read_bytes(),
        "default_runtime": default_runtime.read_bytes(),
        "animalpose_dataset_metainfo": dataset_metainfo.read_bytes(),
    }
    if installed_sources != source_bytes:
        raise ValueError("installed AnimalPose config or inherited MMPose files differ from the pinned archive")
    expected_config_binding = _source_binding(config_path)
    if (expected_config_binding["git_blob_sha1"] != ASSET_SPECS["animalpose_config"]["git_blob_sha1"]
            or qualification.get("config", {}).get("git_blob_sha1")
            != ASSET_SPECS["animalpose_config"]["git_blob_sha1"]):
        raise ValueError("installed AnimalPose config does not match the pinned upstream Git blob")
    inherited = {
        "default_runtime": _source_binding(default_runtime),
        "animalpose_dataset_metainfo": _source_binding(dataset_metainfo),
    }
    if qualification.get("inherited_source_bindings") != inherited:
        raise ValueError("qualified inherited MMPose source bindings differ from installed files")
    config_input = {
        **_binding(config_path), **ASSET_SPECS["animalpose_config"],
        "git_blob_sha1": expected_config_binding["git_blob_sha1"],
    }
    previous_config_input = receipt["input_manifest"].get("animalpose_config")
    previous_inherited = receipt["input_manifest"].get("mmpose_inherited_source_bindings")
    if ((previous_config_input is not None and previous_config_input != config_input)
            or (previous_inherited is not None and previous_inherited != inherited)):
        raise ValueError("qualified MMPose source bindings differ from the existing input manifest")
    add_input("animalpose_config", config_input)
    add_input("mmpose_inherited_source_bindings", inherited)

    xfeat = receipt["input_manifest"]["xfeat_checkpoint"]
    animal_checkpoint = receipt["input_manifest"]["animalpose_checkpoint"]
    xfeat_binding = {key: xfeat[key] for key in ("path", "sha256")}
    animal_binding = {key: animal_checkpoint[key] for key in ("path", "sha256")}
    if (_binding(Path(xfeat_binding["path"])) != xfeat_binding
            or _binding(Path(animal_binding["path"])) != animal_binding):
        raise ValueError("downloaded checkpoint changed before software qualification")
    declarations = {
        "xfeat_checkpoint": {
            "path": "assets/xfeat.pt", "sha256": xfeat_binding["sha256"],
            **{key: ASSET_SPECS["xfeat_checkpoint"][key]
               for key in ("source_url", "revision", "license")},
            "git_blob_sha1": xfeat["git_blob_sha1"],
        },
        "animalpose_config": {
            "path": config_path.relative_to(runtime).as_posix(),
            "sha256": expected_config_binding["sha256"],
            **{key: ASSET_SPECS["animalpose_config"][key]
               for key in ("source_url", "revision", "license")},
            "git_blob_sha1": expected_config_binding["git_blob_sha1"],
        },
        "animalpose_checkpoint": {
            "path": "assets/animalpose_checkpoint.pth", "sha256": animal_binding["sha256"],
            **{key: ASSET_SPECS["animalpose_checkpoint"][key]
               for key in ("source_url", "revision", "license")},
            "sha256_basis": "derived locally; publisher checksum not supplied",
        },
    }
    asset_manifest_path = runtime / "asset_manifest.json"
    _atomic_write_json(declarations, asset_manifest_path)
    receipt["asset_manifest"] = _binding(asset_manifest_path)
    receipt["inherited_source_bindings"] = inherited
    receipt["qualification"] = qualification
    receipt["qualification_artifact"] = _binding(qualification_path)

    freeze_folder = run_step("dependency_freeze", [uv, "pip", "freeze", "--python", str(env_python)])
    freeze_path = runtime / "dependencies.freeze"
    freeze_path.write_text((freeze_folder / "stdout.log").read_text(encoding="utf-8"), encoding="utf-8")
    receipt["resolved_dependencies"] = _binding(freeze_path)
    check_budget()
    check_protected()
    receipt["protected_project_files"] = {
        name: {**binding, "unchanged": True} for name, binding in receipt["protected_project_files"].items()
    }
    receipt["runtime_packages"] = qualification["runtime"]["packages"]


def _verify_header_runtime_state(runtime: Path, receipt: dict,
                                 expected_state: str | None = None) -> str:
    repair = receipt["config"]["upstream_header_repair"]
    header = Path(receipt["header_repair"]["installed_header_before"]["path"])
    archive = Path(receipt["input_manifest"]["installed_header_before"]["path"])
    before, candidate = repair["header_sha256_before"], repair["header_sha256_after"]
    archive_binding, current_binding = _binding(archive), _binding(header)
    artifacts = _mmcv_native_artifacts(runtime)
    expected_artifacts = receipt["mmcv_native_build"]
    build_header_sha = expected_artifacts.get("build_time_header", {}).get(
        "sha256", expected_artifacts.get("build_time_header_sha256"))
    if (build_header_sha != candidate
            or archive_binding != expected_artifacts["archived_original_header"]
            or artifacts["build_artifact"] != expected_artifacts["build_artifact"]
            or artifacts["installed_extension"] != expected_artifacts["installed_extension"]):
        raise RuntimeError("archived header or retained MMCV native build artifact changed")
    if current_binding["sha256"] == candidate:
        state = "PATCHED_HEADER_RETAINED"
    elif current_binding["sha256"] == before and current_binding["sha256"] == archive_binding["sha256"]:
        mmpose_install = next(step for step in receipt["steps"] if step["stage"] == "mmpose_install")
        install_log = (Path(mmpose_install["stdout_log"]).read_text(encoding="utf-8")
                       + Path(mmpose_install["stderr_log"]).read_text(encoding="utf-8"))
        if "~ torch==2.1.2" not in install_log:
            raise RuntimeError("original Torch header returned without the recorded same-version reinstall")
        state = "ORIGINAL_HEADER_RESTORED_BY_TORCH_REINSTALL"
    else:
        raise RuntimeError("runtime header matches neither the built candidate nor recorded original archive")
    if expected_state is not None and state != expected_state:
        raise RuntimeError("runtime header state changed during declared-dependency completion")
    receipt["header_repair"]["runtime_header_state"] = state
    receipt["header_repair"]["installed_header_after"] = current_binding
    receipt["header_repair"]["status"] = (
        "APPLIED_FOR_BUILD_RESTORED_BY_DEPENDENCY_INSTALL"
        if state == "ORIGINAL_HEADER_RESTORED_BY_TORCH_REINSTALL" else "APPLIED")
    return state


def setup_components(python_executable: str | None = None, *, command_runner=None,
                     repair_constraint_path=False, apply_header_repair: bool = False,
                     complete_declared_dependency: bool = False) -> dict:
    """Provision or make the one explicitly admitted continuation of a failed software check."""
    started = time.monotonic()
    root = _root().resolve()
    runtime = root / "local_data/engineering/component_runtime"
    receipt_path = root / "outputs/m2/component_check/setup.json"
    prior = None
    header_context = None
    completion_context = None
    if sum((repair_constraint_path, apply_header_repair, complete_declared_dependency)) > 1:
        raise ValueError("setup repair and continuation modes are separate operations")
    if complete_declared_dependency:
        completion_context = _validate_declared_dependency_completion(root, runtime)
        prior = None
        receipt_path = completion_context["receipt_path"]
        started -= completion_context["completion_age_seconds"]
    elif apply_header_repair:
        header_context = _validate_header_repair(root, runtime)
        receipt_path = header_context["receipt_path"]
    elif repair_constraint_path:
        prior = json.loads(receipt_path.read_text(encoding="utf-8"))
        failed = prior["steps"][-1]
        constraints = str(root / "configs/component_runtime.in")
        expected_error = f"error: File not found: `{constraints.split()[0]}`"
        if (prior["status"] != "FAILED" or prior["failure_stage"] != "core_packages"
                or len(prior["steps"]) != 4 or failed["stage"] != "core_packages"
                or [(step["stage"], step["status"]) for step in prior["steps"][:3]] != [
                    ("python_preflight", "COMPLETED"), ("uv_version", "COMPLETED"), ("venv", "COMPLETED")]
                or failed["command"][failed["command"].index("--constraints") + 1] != constraints
                or Path(failed["stderr_log"]).read_text().strip() != expected_error
                or prior["config_sha256"] != _canonical_hash(SETUP_CONFIG)
                or prior.get("command_repair") is not None):
            raise ValueError("constraint-path repair requires the exact first parser failure")
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(prior["generated_at"])).total_seconds()
        started -= age
        if age >= SETUP_CONFIG["overall_seconds"]:
            raise TimeoutError("original setup budget exhausted; no command repair was executed")
    elif runtime.exists() or runtime.is_symlink() or receipt_path.exists() or receipt_path.is_symlink():
        raise FileExistsError("component setup already exists; only the explicit parser-defect repair can continue")

    candidate = shutil.which(python_executable or "python3.11")
    if candidate is None:
        raise FileNotFoundError("an existing Python 3.11 executable is required; use --python")
    python = Path(candidate).resolve(strict=True)
    uv = shutil.which("uv")
    curl = None if completion_context is not None else shutil.which("curl")
    if uv is None or completion_context is None and curl is None:
        raise FileNotFoundError("existing uv and required runtime commands are required")
    if prior is not None and uv != prior["steps"][1]["command"][0]:
        raise ValueError("UV executable changed before the recorded command repair")
    if header_context is not None:
        if (_binding(python) != header_context["prior"]["input_manifest"]["python_executable"]
                or uv != next(step["command"][0] for step in header_context["prior"]["steps"]
                              if step["stage"] == "uv_version")):
            raise ValueError("Python or UV executable changed since the failed setup")
    if completion_context is not None:
        old_run = completion_context["prior"]
        if (_binding(python) != old_run["input_manifest"]["python_executable"]
                or uv != next(step["command"][0] for step in old_run["steps"]
                              if step["stage"] == "uv_version")):
            raise ValueError("Python or UV executable changed since the failed qualification run")
    constraints_path = root / "configs/component_runtime.in"
    if not constraints_path.is_file():
        raise FileNotFoundError(f"component runtime constraints are missing: {constraints_path}")
    _verify_constraints(constraints_path)

    protected = {
        "uv_lock": _binding(root / "uv.lock"),
        "original_venv_config": _binding(root / ".venv/pyvenv.cfg"),
    }
    if completion_context is not None:
        if protected != completion_context["prior"]["input_manifest"]["protected_project_files"]:
            raise ValueError("protected project files changed before dependency completion")
        initial_inputs = completion_context["prior"]["input_manifest"]
    elif header_context is not None:
        if (protected != header_context["protected"]
                or _binding(constraints_path) != header_context["constraints_binding"]):
            raise ValueError("protected project files or canonical constraints changed before rebuild")
        initial_inputs = {
            "failed_setup": header_context["setup_binding"],
            "header_repair_proposal": header_context["proposal_binding"],
            "header_repair_patch": header_context["patch_binding"],
            "failed_compiler_log": header_context["compiler_log_binding"],
            "installed_header_before": header_context["header_binding"],
            "constraints": _binding(constraints_path),
            "mmpose_source_declaration": ASSET_SPECS["mmpose_source"],
            "protected_project_files": protected,
            "python_executable": _binding(python),
            "runtime_python": _binding(runtime / "environment/bin/python"),
            "uv_executable": _binding(Path(uv)),
            "baseline_implementation_sha256": header_context["prior"]["implementation_sha256"],
        }
    else:
        initial_inputs = {
            "python_executable": _binding(python),
            "constraints": _binding(constraints_path),
            "mmpose_source_declaration": ASSET_SPECS["mmpose_source"],
            "protected_project_files": protected,
        }
    environment = {
        **BUILD_ENV,
        "UV_CACHE_DIR": str(runtime / "cache"),
        "MPLCONFIGDIR": str(runtime / "matplotlib"),
        "TMPDIR": str(runtime / "tmp"),
    }
    config = {**SETUP_CONFIG, "declared_framework_dependencies": FRAMEWORK_DEPENDENCIES}
    if header_context is not None:
        config = {
            **SETUP_CONFIG,
            "declared_framework_dependencies": FRAMEWORK_DEPENDENCIES,
            "upstream_header_repair": {
                "commit": HEADER_FIX_COMMIT,
                "header_sha256_before": header_context["header_binding"]["sha256"],
                "header_sha256_after": header_context["candidate_sha256"],
            },
        }
    implementations = {relative: sha256_file(root / relative) for relative in IMPLEMENTATION_FILES}
    if completion_context is not None:
        receipt = completion_context["prior"]
        receipt["declared_dependency_completion"] = {
            "status": "RUNNING", "started_at": _timestamp(),
            "dependency": FRAMEWORK_DEPENDENCIES,
            "original_status": receipt["status"],
            "original_failure_stage": receipt["failure_stage"],
            "original_error": copy.deepcopy(receipt["error"]),
            "original_implementation_sha256": copy.deepcopy(receipt["implementation_sha256"]),
            "original_config_sha256": receipt["config_sha256"],
            "original_completed_at": receipt.get("completed_at"),
            "original_header_repair": copy.deepcopy(receipt["header_repair"]),
            "runtime_header_state_at_start": completion_context["runtime_header_state"],
        }
        receipt["config"] = config = completion_context["config"]
        receipt["config_sha256"] = _canonical_hash(config)
        receipt["implementation_sha256"] = implementations
        receipt["mmcv_native_build"] = completion_context["mmcv_native_build"]
        receipt["status"] = "RUNNING"
        receipt.pop("failure_stage", None)
        receipt.pop("error", None)
        receipt.pop("completed_at", None)
    else:
        receipt = {
            "schema_version": ("pferi.component_header_rebuild.1"
                               if header_context is not None else PIPELINE_VERSION),
            "pipeline_version": PIPELINE_VERSION,
            "generated_at": _timestamp(), "git_commit": _git_commit(root),
            "config": config, "config_sha256": _canonical_hash(config),
            "implementation_sha256": implementations,
            "input_manifest": initial_inputs,
            "input_manifest_sha256": _canonical_hash(initial_inputs),
            "runtime_directory": str(runtime), "environment": environment,
            "protected_project_files": {
                name: {**binding, "unchanged": None} for name, binding in protected.items()
            },
            "status": "RUNNING", "scientific_benefit": "NOT_EVALUATED",
            "model_calls": 0, "models_constructed": 0, "checkpoints_loaded": 0,
            "inference_calls": 0, "training_calls": 0,
            "steps": [], "total_elapsed_seconds": 0.0,
        }
        if header_context is not None:
            receipt.update({
                "condition": "UPSTREAM_HEADER_REPAIR",
                "header_repair": {
                    "status": "PENDING", "source_commit": HEADER_FIX_COMMIT,
                    "source_url": f"https://github.com/pytorch/pytorch/commit/{HEADER_FIX_COMMIT}",
                    "proposal": header_context["proposal_binding"],
                    "patch": header_context["patch_binding"],
                    "installed_header_before": header_context["header_binding"],
                },
            })
    if prior is not None:
        for name, expected in prior["input_manifest"]["protected_project_files"].items():
            if _binding(Path(expected["path"])) != expected:
                raise ValueError(f"protected project file changed before command repair: {name}")
        if prior["input_manifest"] != initial_inputs:
            raise ValueError("setup inputs changed before command repair")
        receipt["generated_at"] = prior["generated_at"]
        receipt["steps"] = prior["steps"]
        receipt["uv_version"] = prior["uv_version"]
        receipt["command_repair"] = {
            "reason": "UV constraints parser split a space-containing path; use a file URI",
            "started_at": _timestamp(), "original_status": prior["status"],
            "original_failure_stage": prior["failure_stage"], "original_error": prior["error"],
            "original_implementation_sha256": prior["implementation_sha256"],
            "original_completed_at": prior["completed_at"],
            "repeated_venv_creation": False, "candidate_versions_changed": False,
        }
    elif header_context is None and completion_context is None:
        runtime.mkdir(parents=True, exist_ok=False)
        (runtime / "cache").mkdir()
        (runtime / "matplotlib").mkdir()
        (runtime / "tmp").mkdir()
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
    elif header_context is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(receipt, receipt_path)
    runner = _bounded_process if command_runner is None else command_runner
    active_stage = "declared_dependency_completion" if completion_context is not None else "runtime preparation"

    def refresh() -> None:
        receipt["input_manifest_sha256"] = _canonical_hash(receipt["input_manifest"])
        receipt["total_elapsed_seconds"] = time.monotonic() - started
        _atomic_write_json(receipt, receipt_path)

    def check_budget() -> None:
        elapsed = time.monotonic() - started
        if elapsed >= SETUP_CONFIG["overall_seconds"]:
            raise TimeoutError("component setup exceeded 1800 seconds overall")
        if _runtime_bytes(runtime) > SETUP_CONFIG["runtime_directory_limit_bytes"]:
            raise OSError("component setup runtime directory exceeded 8 GiB")

    def check_protected() -> None:
        for name, expected in protected.items():
            actual = _binding(Path(expected["path"]))
            if actual != expected:
                raise RuntimeError(f"protected project file changed during setup: {name}")
            receipt["protected_project_files"][name]["unchanged"] = True

    def run_step(stage: str, command: list[str]) -> Path:
        nonlocal active_stage
        active_stage = stage
        step_started = time.monotonic()
        check_budget()
        index = len(receipt["steps"]) + 1
        prefix = "header_" if header_context is not None or completion_context is not None else ""
        folder = runtime / f"{prefix}step_{index:02d}_{stage.replace(' ', '_')}"
        folder.mkdir()
        step = {
            "stage": stage, "command": command, "environment": environment,
            "status": "RUNNING", "started_at": _timestamp(),
            "stdout_log": str(folder / "stdout.log"),
            "stderr_log": str(folder / "stderr.log"),
        }
        receipt["steps"].append(step)
        refresh()
        remaining = SETUP_CONFIG["overall_seconds"] - (time.monotonic() - started)
        try:
            with patch.dict(os.environ, environment):
                result = runner(command, folder, remaining,
                                rss_limit=SETUP_CONFIG["rss_limit_bytes"],
                                output_limit=SETUP_CONFIG["runtime_directory_limit_bytes"])
            check_budget()
            check_protected()
            step.update(result)
            step["status"] = "COMPLETED"
            step["completed_at"] = _timestamp()
            refresh()
        except BaseException as error:
            step["status"] = "INCOMPLETE" if _incomplete(error) else "FAILED"
            step["elapsed_seconds"] = time.monotonic() - step_started
            step["error"] = {"type": type(error).__name__, "message": str(error)}
            refresh()
            raise
        return folder

    def add_input(name: str, details: dict) -> None:
        receipt["input_manifest"][name] = details
        refresh()

    try:
        runtime_env = runtime / "environment"
        env_python = runtime_env / "bin/python"
        if completion_context is not None:
            run_step("declared_dependency_install", [
                uv, "pip", "install", "--index-url", SETUP_CONFIG["package_index"],
                "--no-build-isolation", "--constraints", constraints_path.resolve().as_uri(),
                "--python", str(env_python), "mmdet==3.2.0",
            ])
            _qualify_and_freeze(root, runtime, env_python, uv, receipt,
                                run_step, add_input, check_budget, check_protected)
            active_stage = "declared_dependency_completion_verification"
            _verify_header_runtime_state(runtime, receipt,
                                         expected_state=completion_context["runtime_header_state"])
            receipt["declared_dependency_completion"]["status"] = "COMPLETED"
            receipt["declared_dependency_completion"]["completed_at"] = _timestamp()
            receipt["status"] = "QUALIFIED_SOFTWARE_ONLY"
            receipt["completed_at"] = _timestamp()
            refresh()
            return receipt
        if header_context is not None:
            metadata_log = run_step("existing_runtime_metadata_preflight",
                                    [str(env_python), "-c", _metadata_preflight_program()])
            _validate_runtime_metadata(json.loads(
                (metadata_log / "stdout.log").read_text(encoding="utf-8")))
            uv_log = run_step("uv_version", [uv, "--version"])
            receipt["uv_version"] = (uv_log / "stdout.log").read_text(encoding="utf-8").strip()
            if receipt["uv_version"] != header_context["prior"].get("uv_version"):
                raise RuntimeError("UV version changed since the failed setup")
            refresh()

            active_stage = "header_archive"
            header = header_context["header"]
            if _binding(header) != header_context["header_binding"]:
                raise ValueError("installed header changed after the prepared proposal was verified")
            mode = stat.S_IMODE(header.stat().st_mode)
            header_context["backup_directory"].mkdir(exist_ok=False)
            archived_header = header_context["backup_directory"] / "strong_type.h"
            _atomic_replace_bytes(archived_header, header_context["original_bytes"], mode)
            archived_binding = _binding(archived_header)
            if (archived_binding["sha256"] != header_context["header_binding"]["sha256"]
                    or _binding(header) != header_context["header_binding"]):
                raise RuntimeError("original header changed during archival; prepared patch was not applied")
            receipt["header_repair"]["archived_original_header"] = archived_binding
            receipt["input_manifest"]["installed_header_before"] = archived_binding
            refresh()

            active_stage = "header_application"
            _atomic_replace_bytes(header, header_context["candidate_bytes"], mode)
            installed_header_after = _binding(header)
            if (installed_header_after["sha256"] != header_context["candidate_sha256"]
                    or stat.S_IMODE(header.stat().st_mode) != mode):
                raise RuntimeError("atomic upstream header replacement did not preserve the exact candidate")
            receipt["header_repair"]["installed_header_after"] = installed_header_after
            receipt["header_repair"]["status"] = "APPLIED"
            receipt["header_repair"]["applied_at"] = _timestamp()
            refresh()
        elif prior is None:
            python_log = run_step("python_preflight", [str(python), "--version"])
            python_version = ((python_log / "stdout.log").read_text(encoding="utf-8")
                              + (python_log / "stderr.log").read_text(encoding="utf-8"))
            if "Python 3.11." not in python_version:
                raise RuntimeError(f"candidate interpreter is not Python 3.11: {python_version.strip()}")
            uv_log = run_step("uv_version", [uv, "--version"])
            receipt["uv_version"] = (uv_log / "stdout.log").read_text(encoding="utf-8").strip()
            run_step("venv", [uv, "venv", "--no-project", "--seed",
                               "--default-index", SETUP_CONFIG["package_index"], "--no-python-downloads",
                               "--python", str(python), str(runtime_env)])
        if not env_python.is_file():
            raise FileNotFoundError(f"isolated runtime interpreter was not created: {env_python}")
        constraint_args = ["--constraints", constraints_path.resolve().as_uri()]
        build_tools = ["pip==25.3", "setuptools==69.5.1", "wheel==0.45.1",
                       "ninja<2", "Cython==0.29.37", "psutil"]
        core = [f"{name}=={version}" for name, version in CONSTRAINTS.items()
                if name in {"torch", "torchvision", "numpy"}]
        if header_context is None:
            run_step("core_packages", [uv, "pip", "install", "--index-url", SETUP_CONFIG["package_index"],
                                        "--python", str(env_python),
                                        *constraint_args, *build_tools, *core])
        run_step("mmcv_build", [uv, "pip", "install", "--index-url", SETUP_CONFIG["package_index"],
                                "--python", str(env_python),
                                *constraint_args, "--no-build-isolation",
                                "mmcv==2.1.0", "mmengine==0.10.7"])
        if header_context is not None:
            active_stage = "mmcv_build_provenance"
            build_header = _binding(header_context["header"])
            if build_header["sha256"] != header_context["candidate_sha256"]:
                raise RuntimeError("MMCV build did not observe the exact patched header")
            native_artifacts = _mmcv_native_artifacts(runtime)
            receipt["mmcv_native_build"] = {
                "status": "CAPTURED_AFTER_SUCCESSFUL_MMCV_BUILD",
                "captured_at": _timestamp(), "build_time_header": build_header,
                "archived_original_header": _binding(header_context["backup_directory"] / "strong_type.h"),
                **native_artifacts,
            }
            refresh()

        sources = runtime / "sources"
        assets = runtime / "assets"
        sources.mkdir()
        assets.mkdir()
        mmpose_archive = sources / "mmpose-759b39c13fea6ba094afc1fa932f51dc1b11cbf9.tar.gz"
        run_step("mmpose_source_download", [curl, "-fL", "--proto", "=https", "--max-time", "120",
                                             "--output", str(mmpose_archive),
                                             ASSET_SPECS["mmpose_source"]["source_url"]])
        if not mmpose_archive.is_file():
            raise FileNotFoundError("MMPose source archive download produced no file")
        add_input("mmpose_source_archive", {
            **_binding(mmpose_archive), **ASSET_SPECS["mmpose_source"],
            "sha256_basis": "downloaded archive bytes; commit is pinned by the source URL",
        })
        run_step("mmpose_install", [uv, "pip", "install", "--index-url", SETUP_CONFIG["package_index"],
                                    "--python", str(env_python),
                                    *constraint_args, "--no-build-isolation", mmpose_archive.resolve().as_uri(),
                                    "Pillow", "PyYAML", "pandas", "tqdm", "pytest",
                                    "mmdet==3.2.0"])

        xfeat_path = assets / "xfeat.pt"
        run_step("xfeat_checkpoint_download", [curl, "-fL", "--proto", "=https", "--max-time", "120",
                                                "--output", str(xfeat_path),
                                                ASSET_SPECS["xfeat_checkpoint"]["source_url"]])
        if not xfeat_path.is_file() or xfeat_path.stat().st_size != ASSET_SPECS["xfeat_checkpoint"]["size_bytes"]:
            raise ValueError("XFeat checkpoint byte size differs from the pinned source")
        xfeat_blob = _git_blob_sha1(xfeat_path)
        if xfeat_blob != ASSET_SPECS["xfeat_checkpoint"]["git_blob_sha1"]:
            raise ValueError("XFeat checkpoint Git blob SHA-1 differs from the pinned source")
        xfeat_binding = _binding(xfeat_path)
        add_input("xfeat_checkpoint", {
            **xfeat_binding, **ASSET_SPECS["xfeat_checkpoint"],
            "sha256_basis": "locally computed; Git blob SHA-1 checked against pinned source",
        })

        animal_checkpoint = assets / "animalpose_checkpoint.pth"
        run_step("animalpose_checkpoint_download", [curl, "-fL", "--proto", "=https", "--max-time", "120",
                                                     "--output", str(animal_checkpoint),
                                                     ASSET_SPECS["animalpose_checkpoint"]["source_url"]])
        if (not animal_checkpoint.is_file()
                or animal_checkpoint.stat().st_size != ASSET_SPECS["animalpose_checkpoint"]["size_bytes"]):
            raise ValueError("AnimalPose checkpoint byte size differs from the official URL expectation")
        animal_binding = _binding(animal_checkpoint)
        add_input("animalpose_checkpoint", {
            **animal_binding, **ASSET_SPECS["animalpose_checkpoint"],
            "sha256_basis": "derived locally; publisher checksum not supplied",
        })

        _qualify_and_freeze(root, runtime, env_python, uv, receipt,
                            run_step, add_input, check_budget, check_protected)
        if header_context is not None:
            active_stage = "header_repair_completion"
            _verify_header_runtime_state(runtime, receipt)
        receipt["status"] = "QUALIFIED_SOFTWARE_ONLY"
        receipt["completed_at"] = _timestamp()
        refresh()
        return receipt
    except BaseException as error:
        if receipt["status"] == "RUNNING":
            receipt["status"] = "INCOMPLETE" if _incomplete(error) else "FAILED"
            receipt["failure_stage"] = active_stage
            receipt["error"] = {
                "type": type(error).__name__, "message": str(error),
                "elapsed_seconds": time.monotonic() - started,
            }
            receipt["completed_at"] = _timestamp()
            if header_context is not None:
                header = header_context["header"]
                archived_header = header_context["backup_directory"] / "strong_type.h"
                if archived_header.is_file():
                    archived_binding = _binding(archived_header)
                    receipt["header_repair"]["archived_original_header"] = archived_binding
                    if archived_binding["sha256"] == header_context["header_binding"]["sha256"]:
                        receipt["input_manifest"]["installed_header_before"] = archived_binding
                try:
                    installed_binding = _binding(header)
                    if installed_binding["sha256"] == header_context["candidate_sha256"]:
                        receipt["header_repair"]["status"] = "APPLIED"
                        receipt["header_repair"]["installed_header_after"] = installed_binding
                    elif receipt["header_repair"]["status"] == "APPLIED":
                        receipt["header_repair"]["status"] = "APPLIED_THEN_CHANGED"
                        receipt["header_repair"]["installed_header_after"] = installed_binding
                    else:
                        receipt["header_repair"]["status"] = "NOT_APPLIED"
                except OSError:
                    receipt["header_repair"]["status"] = "UNKNOWN"
            if completion_context is not None:
                receipt["declared_dependency_completion"]["status"] = receipt["status"]
                receipt["declared_dependency_completion"]["completed_at"] = receipt["completed_at"]
            for name, expected in protected.items():
                try:
                    actual = _binding(Path(expected["path"]))
                    receipt["protected_project_files"][name]["unchanged"] = actual == expected
                except OSError:
                    receipt["protected_project_files"][name]["unchanged"] = False
            refresh()
        raise
