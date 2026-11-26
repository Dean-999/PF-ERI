"""Owner-local MegaDescriptor extraction and matched-pair flank decomposition."""

from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from pferi import flank_shortcut, pair_scoring
from pferi.data.core import sha256_file
from pferi.io import _atomic_write_json
from pferi.p1_check import pair_category

REPO_ID = "BVRA/MegaDescriptor-L-384"
REVISION = "33b3c6f4ee0c386a4126cc3dcd23843920613fa1"
ARCHITECTURE = "swin_large_patch4_window12_384"
IMAGE_SIZE = 384
SHARD_SIZE = 64
SHARD_SCHEMA = "pferi.second_matcher_shard.1"
PIPELINE_VERSION = "pferi.second_matcher.1"
ROLES = pair_scoring.DIAGNOSTIC_ROLES


def load_model():
    """Load the pinned, strictly matching checkpoint on float32 CPU."""
    import timm
    import torch
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(REPO_ID, revision=REVISION))
    config = snapshot / "config.json"
    weights = snapshot / "pytorch_model.bin"
    model = timm.create_model(ARCHITECTURE, pretrained=False,
                              num_classes=pair_scoring._read_json(config)["num_classes"])
    from timm.models import swin_transformer

    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    # The published file is a training checkpoint in timm's older Swin layout. timm's own converter, which
    # timm applies when it loads Swin weights itself, takes the "model" entry, drops non-persistent buffers and
    # moves each downsample layer to the stage that now owns it. The strict load then checks every tensor.
    state_dict = swin_transformer.checkpoint_filter_fn(checkpoint, model)
    model.load_state_dict(state_dict, strict=True)
    provenance = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "architecture": ARCHITECTURE,
        "snapshot_sha256": {path.name: sha256_file(path) for path in (config, weights)},
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
    }
    return model.cpu().float().eval(), provenance


def preprocess(crop: Image.Image):
    """Resize the native RGB crop and apply the model card's channel normalization."""
    import torch

    resized = crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    pixels = np.array(resized, dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(255).sub_(0.5).div_(0.5)


def _image_embedder(plan, mask_texts, model):
    import torch

    root = Path(plan["inputs"]["image_root"])

    def embed(image_id):
        entry = plan["images"][image_id]
        crop, _, _ = pair_scoring._decode_crop(root / entry["path"], entry["source_image_sha256"],
                                               mask_texts[image_id])
        with torch.inference_mode():
            output = model(preprocess(crop).unsqueeze(0))
        if output.shape != (1, model.num_features):
            raise ValueError(f"expected model output of shape (1, {model.num_features}), got {tuple(output.shape)}")
        return output.numpy()

    return embed


def shard_paths(folder: Path, index: int) -> tuple[Path, Path]:
    return folder / f"shard_{index:05d}.npz", folder / f"shard_{index:05d}.json"


def _completed_shard(folder, index, image_ids, inputs_sha256):
    features_path, record_path = shard_paths(folder, index)
    if not record_path.exists():
        return None
    record = pair_scoring._read_json(record_path)
    expected = {
        "schema_version": SHARD_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "inputs_sha256": inputs_sha256,
        "shard_index": index,
        "expected_image_ids": image_ids,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"completion record does not match the extraction plan: {record_path}")
    if not features_path.is_file() or sha256_file(features_path) != record["features_sha256"]:
        raise ValueError(f"missing or mismatched feature file sha256: {features_path}")
    return record


def extract_shard(folder, index, image_ids, embed, model_provenance, inputs_sha256):
    """Persist one shard, with a completion record written after the hashed arrays."""
    record = _completed_shard(folder, index, image_ids, inputs_sha256)
    if record is not None:
        if record["model_provenance"] != model_provenance:
            raise ValueError(f"model provenance differs from completed shard {index}")
        return record

    started = perf_counter()
    kept, rows, failures = [], [], {}
    for image_id in image_ids:
        try:
            row = np.asarray(embed(image_id), dtype=np.float32)
            width = rows[0].shape[1] if rows else (row.shape[1] if row.ndim == 2 else 0)
            pair_scoring._checked_feature_rows(row, 1, width, "MegaDescriptor", nonzero_norm=True)
        except (OSError, RuntimeError, ValueError) as error:
            failures[image_id] = {
                "status": "FAILED",
                "stage": getattr(error, "stage", "source_read" if isinstance(error, OSError) else "embedding"),
                "reason": str(error),
            }
        else:
            kept.append(image_id)
            rows.append(row)

    features_path, record_path = shard_paths(folder, index)
    embeddings = np.concatenate(rows) if rows else np.empty((0, 0), dtype=np.float32)
    pair_scoring._atomic_write_npz(features_path, image_ids=np.asarray(kept, dtype=np.str_), embeddings=embeddings)
    record = {
        "schema_version": SHARD_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "shard_index": index,
        "inputs_sha256": inputs_sha256,
        "expected_image_ids": image_ids,
        "feature_image_ids": kept,
        "failures": failures,
        "features_sha256": sha256_file(features_path),
        "model_provenance": model_provenance,
        "timings": {"wall_seconds": perf_counter() - started, "images": len(image_ids)},
        "peak_rss_bytes": pair_scoring._peak_rss_bytes(),
        "completed_at": pair_scoring._timestamp(),
    }
    _atomic_write_json(record, record_path)
    return record


def _consistent_model(previous, record):
    provenance = record["model_provenance"]
    if previous is not None and previous != provenance:
        raise ValueError(f"model provenance differs across shards at index {record['shard_index']}")
    return provenance


def extract_images(plan, image_ids, folder, inputs_sha256, *, log=print):
    """Extract pending fixed-size shards, initializing the model only when needed."""
    model = provenance = None

    def is_complete(index):
        nonlocal provenance
        ids = shards[index]
        record = _completed_shard(folder, index, ids, inputs_sha256)
        if record is None:
            return False
        provenance = _consistent_model(provenance, record)
        return True

    def extract_one(index, ids, mask_texts):
        nonlocal model, provenance
        if model is None:
            model, loaded_provenance = load_model()
            if provenance is not None and loaded_provenance != provenance:
                raise ValueError("loaded model provenance differs from the completed shards")
            provenance = loaded_provenance
        return extract_shard(folder, index, ids, _image_embedder(plan, mask_texts, model), provenance, inputs_sha256)

    selected_plan = dict(plan, extraction_order=image_ids)
    shards = pair_scoring.shard_plan(selected_plan, SHARD_SIZE)
    return pair_scoring._run_shards(selected_plan, shard_size=SHARD_SIZE, shard_indices=None,
                                     is_complete=is_complete, extract_one=extract_one, log=log)


def load_shards(folder, image_ids, inputs_sha256):
    """Verify coverage, hashes, embedding arrays and consistent model provenance."""
    embeddings, failures, records = {}, {}, []
    provenance = width = None
    for index, ids in enumerate(pair_scoring.shard_plan({"extraction_order": image_ids}, SHARD_SIZE)):
        features_path, record_path = shard_paths(folder, index)
        record = _completed_shard(folder, index, ids, inputs_sha256)
        if record is None:
            raise ValueError(f"missing completion record: {record_path}")
        provenance = _consistent_model(provenance, record)
        with np.load(features_path, allow_pickle=False) as archive:
            kept = archive["image_ids"].tolist()
            rows = archive["embeddings"]
        failed = record["failures"]
        if (not failed.keys() <= set(ids)
                or any(value["status"] != "FAILED" for value in failed.values())
                or kept != record["feature_image_ids"]
                or kept != [image_id for image_id in ids if image_id not in failed]):
            raise ValueError(f"shard does not account for exactly its planned images: {record_path}")
        if kept and width is None and rows.ndim == 2 and rows.shape[1] > 0:
            width = rows.shape[1]
        expected_width = width if kept and width is not None else 0
        pair_scoring._checked_feature_rows(rows, len(kept), expected_width, str(features_path), nonzero_norm=True)
        embeddings.update(zip(kept, rows))
        failures.update(failed)
        records.append(record)
    return embeddings, failures, provenance, records


def score_pairs(pairs, embeddings, failures):
    """Score planned pairs by cosine, counting pairs with explicitly failed endpoints."""
    unit = {}
    for image_id, embedding in embeddings.items():
        values = embedding.astype(np.float64)
        unit[image_id] = values / np.linalg.norm(values)

    known = unit.keys() | failures.keys()
    scored = []
    for pair in pairs:
        first, second = pair["image_a"], pair["image_b"]
        if first not in known or second not in known:
            raise ValueError(f"pair has an unaccounted endpoint: {first}, {second}")
        if first not in failures and second not in failures:
            scored.append(dict(pair, score=float(unit[first] @ unit[second])))
    return scored, {"planned": len(pairs), "scored": len(scored), "failed_endpoint": len(pairs) - len(scored)}


def _rank_decomposition(pairs, categories):
    result = flank_shortcut.decomposition(pairs, categories, threshold=None)
    interval = result["rank"]["flank_among_strangers"]["interval_95"]
    if interval is not None and interval[0] > 0.5:
        result["outcome"] = "FLANK_BONUS_PRESENT"
    elif interval is not None and interval[1] < 0.5:
        result["outcome"] = "NOT_PRESENT"
    else:
        result["outcome"] = "INCONCLUSIVE"
    return result


def decompose(pairs, embeddings, failures, s1_by_role, pose_sides):
    """Compare both matchers on identical pairs and side categories."""
    scores, counts = score_pairs(pairs, embeddings, failures)
    miewid = {pair["pair_id"]: pair for pair in pairs}
    analyses = {}

    def compare(name, selected, categories):
        cached = [miewid[pair["pair_id"]] for pair in selected]
        analyses[name] = {
            "MegaDescriptor": _rank_decomposition(selected, categories),
            "MiewID": _rank_decomposition(cached, categories),
        }

    for role in ROLES:
        selected = [pair for pair in scores if pair["role"] == role]
        categories = flank_shortcut.most_probable_categories(selected, s1_by_role[role]) if selected else []
        compare(f"s1_{role}", selected, categories)

    # A measured skeleton side supplies a lateral label without a readability check.
    pose_labels = {image_id: {"side": side, "flank": "YES"} for image_id, side in pose_sides.items()}
    pose_pairs = [(pair, pair_category(pose_labels[pair["image_a"]], pose_labels[pair["image_b"]]))
                  for pair in scores if pair["image_a"] in pose_labels and pair["image_b"] in pose_labels]
    for role in ("FIT_and_TUNE", *ROLES):
        selected = [(pair, category) for pair, category in pose_pairs
                    if role == "FIT_and_TUNE" or pair["role"] == role]
        compare(f"pose_{role}", [pair for pair, _ in selected], [category for _, category in selected])

    counts_by_role = {}
    for role in ROLES:
        planned = sum(pair["role"] == role for pair in pairs)
        scored = sum(pair["role"] == role for pair in scores)
        counts_by_role[role] = {"planned": planned, "scored": scored, "failed_endpoint": planned - scored}
    return analyses, {"FIT_and_TUNE": counts, **counts_by_role}
