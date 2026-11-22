import csv
import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pferi import matcher
from pferi import pair_scoring as ps
from pferi.data.core import sha256_file
from pferi.mask_qa import decode_mask


ROOT = Path(__file__).resolve().parents[1]
IMAGE_HEIGHT, IMAGE_WIDTH = 30, 24
RECORDED = {"00002_lynx_f1_0", "00103_lynx_f2_0"}
MASK_MISSING = {"00204_lynx_f3_0"}
GRAYSCALE = {"00411_lynx_t3_0"}
NOMINATED = ["00203_lynx_f3_0", "00501_lynx_t2_0"]
LABELLED = [("00101_lynx_f2_0", "FIT", "foe_bohemia"), ("00401_lynx_t1_0", "TUNE", "foe_bohemia")]
# identity, source, trap, {encounter: images per encounter}
ENTRIES = [
    ("lynx_f1", "foe_bohemia", "trapA", {e: 1 for e in range(1, 17)}),
    ("lynx_f2", "foe_bohemia", "trapA", {101: 2, 102: 2, 103: 1}),
    ("lynx_f3", "snpa", "trapB", {201: 1, 202: 1, 203: 1, 204: 1}),
    ("lynx_f4", "foe_bohemia", "trapB", {301: 1}),
    ("lynx_f4", "snpa", "trapB", {302: 1}),
    ("lynx_f4", "snpa", "trapA", {303: 1}),
    ("lynx_f5", "foe_bohemia", "trapC", {131: 1, 132: 1, 133: 1}),
    ("lynx_f6", "foe_bohemia", "trapA", {141: 1, 142: 1, 143: 1}),
    ("lynx_t1", "foe_bohemia", "trapA", {401: 1, 402: 1, 403: 1}),
    ("lynx_t3", "foe_bohemia", "trapC", {411: 1, 412: 2}),
    ("lynx_t2", "snpa", "trapC", {501: 1, 502: 1, 503: 1}),
    ("lynx_t4", "snpa", "trapA", {511: 1, 512: 1}),
    ("lynx_h1", "foe_carpaths", "trapA", {601: 1, 602: 1, 603: 1}),
    ("lynx_h3", "foe_carpaths", "trapB", {611: 1, 612: 1}),
    ("lynx_h2", "snpa", "trapB", {701: 1, 702: 1}),
    ("lynx_h4", "snpa", "trapA", {711: 1, 712: 1}),
]
GROUP_ROLES = {
    "rg_lynx_f1": "FIT", "rg_lynx_f2": "FIT", "rg_lynx_f3": "FIT", "rg_lynx_f4": "FIT",
    "rg_lynx_f5": "FIT", "rg_lynx_f6": "FIT",
    "rg_lynx_t1": "TUNE", "rg_lynx_t2": "TUNE", "rg_lynx_t3": "TUNE", "rg_lynx_t4": "TUNE",
}
EXPECTED_ROLES = {
    **{identity: "FIT" for identity in ("lynx_f1", "lynx_f2", "lynx_f3", "lynx_f4", "lynx_f5", "lynx_f6")},
    **{identity: "TUNE" for identity in ("lynx_t1", "lynx_t2", "lynx_t3", "lynx_t4")},
    **{identity: "HOLDOUT" for identity in ("lynx_h1", "lynx_h2", "lynx_h3", "lynx_h4")},
}


def _rle(mask):
    """Uncompressed COCO RLE in column-major order, matching decode_mask."""
    height, width = mask.shape
    counts, current, run = [], False, 0
    for value in mask.reshape(-1, order="F"):
        if bool(value) != current:
            counts.append(run)
            run, current = 0, not current
        run += 1
    counts.append(run)
    return json.dumps({"size": [height, width], "counts": counts})


def _seed(text):
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")


def _pixels(image_id):
    return np.random.default_rng(_seed(image_id)).integers(
        0, 256, size=(IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)


def _mask(image_id, height):
    rng = np.random.default_rng(_seed("mask:" + image_id))
    top, left = int(rng.integers(0, 8)), int(rng.integers(0, 6))
    bottom = top + int(rng.integers(10, 20))
    right = left + int(rng.integers(8, 16))
    mask = np.zeros((height, IMAGE_WIDTH), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _crop_vectors(crops, width, salt):
    rows = []
    for crop in crops:
        digest = hashlib.sha256(salt + np.asarray(crop).tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        rows.append(rng.standard_normal(width).astype(np.float32))
    return np.stack(rows)


def _fake_miewid(crops):
    return _crop_vectors(crops, 2152, b"miewid")


def _fake_dino(crops):
    return _crop_vectors(crops, 384, b"dino_cls"), _crop_vectors(crops, 384, b"dino_mean")


def _native_crop(image_file, mask_text):
    image = Image.open(image_file).convert("RGB")
    _, crop = matcher.native_mask_rectangle_rgb(image, decode_mask(mask_text))
    return crop


def _write_metadata(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "encounter", "unique_name", "path",
                                                    "trap_id", "mask", "pose"])
        writer.writeheader()
        writer.writerows(rows)


def _make_world(root, *, nominated_extra=None, canvas_mismatch=frozenset(), frozen_offset=0.0,
                catalog_merges=None):
    """Write a synthetic CzechLynx-like world: images, RLE masks, metadata and frozen risk outputs."""
    root.mkdir(parents=True, exist_ok=True)
    image_root = root / "czechlynx"
    rows, masks, sources, identities = [], {}, {}, {}
    for identity, source, trap, encounters in ENTRIES:
        for encounter, copies in encounters.items():
            for copy in range(copies):
                image_id = f"{encounter:05d}_{identity}_{copy}"
                relative = f"CzechLynx/{source}/{identity}/{image_id}.png"
                pixels = _pixels(image_id)
                image = Image.fromarray(pixels[..., 0]) if image_id in GRAYSCALE else Image.fromarray(pixels)
                file = image_root / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                image.save(file, format="PNG")
                if image_id in MASK_MISSING:
                    mask_text = ""
                else:
                    height = IMAGE_HEIGHT + (1 if image_id in canvas_mismatch else 0)
                    mask_text = _rle(_mask(image_id, height))
                masks[image_id] = mask_text
                sources[image_id] = source
                identities[image_id] = identity
                rows.append({"source": source, "encounter": str(encounter), "unique_name": identity,
                             "path": relative, "trap_id": trap, "mask": mask_text, "pose": ""})
    metadata = root / "metadata.csv"
    _write_metadata(metadata, rows)
    exposure = root / "exposure.json"
    exposure.write_text(json.dumps({"schema_version": "pferi.recorded_exposure.1",
                                    "image_ids": sorted(RECORDED)}), encoding="utf-8")
    preparation = root / "preparation.json"
    preparation.write_text(json.dumps({"items": [
        {"image_id": image, "group_role": role, "source": source, "group": f"rg_{identities[image]}"}
        for image, role, source in LABELLED]}), encoding="utf-8")

    nominated = {image: None for image in NOMINATED}
    nominated.update(nominated_extra or {})
    risk_dir = root / "risk"
    risk_dir.mkdir()
    entries, frozen_ids = {}, []
    for image, role in nominated.items():
        relative = f"CzechLynx/{sources[image]}/{identities[image]}/{image}.png"
        entries[image] = {
            "role": role or GROUP_ROLES[f"rg_{identities[image]}"],
            "individual_id": identities[image], "group_id": f"rg_{identities[image]}",
            "source": sources[image], "source_path": relative, "encounter_id": str(int(image[:5])),
            "source_image_sha256": sha256_file(image_root / relative),
            "mask_sha256": _sha256_text(masks[image]),
        }
        frozen_ids.append(image)
    crops = [_native_crop(image_root / entries[image]["source_path"], masks[image]) for image in frozen_ids]
    frozen_features = _fake_miewid(crops)
    np.savez(risk_dir / "features.npz", image_ids=np.asarray(frozen_ids, dtype=np.str_),
             features=frozen_features + np.float32(frozen_offset))
    first, second = frozen_features[0].astype(np.float64), frozen_features[1].astype(np.float64)
    cosine = float(np.dot(first / np.linalg.norm(first), second / np.linalg.norm(second)))
    (risk_dir / "scores.json").write_text(json.dumps({
        "schema_version": "pferi.risk_pair_scores.1",
        "pairs": [{"pair_id": "frozen_0", "image_a": frozen_ids[0], "image_b": frozen_ids[1],
                   "score": cosine}],
    }), encoding="utf-8")
    catalog_dir = root / "catalog"
    catalog_dir.mkdir()
    grouped = {member: leader for leader, members in (catalog_merges or {}).items() for member in members}
    groups = defaultdict(list)
    for identity in sorted({row["unique_name"] for row in rows}):
        groups[f"rg_{grouped.get(identity, identity)}"].append(identity)
    (catalog_dir / "catalog.json").write_text(json.dumps({"groups": [
        {"group_id": group, "identity_ids": sorted(members)} for group, members in sorted(groups.items())
    ]}), encoding="utf-8")
    risk_plan = risk_dir / "plan.json"
    risk_plan.write_text(json.dumps({
        "schema_version": "pferi.risk_pair_plan.1", "input_condition": "DATASET_MASK_BBOX_NATIVE_RGB",
        "image_root": str(image_root), "model_cache": str(root / "cache"),
        "group_roles": GROUP_ROLES, "images": entries,
    }), encoding="utf-8")
    return {"root": root, "image_root": image_root, "metadata": metadata, "exposure": exposure,
            "preparation": preparation, "risk_plan": risk_plan, "masks": masks, "rows": rows}


def _build(world, *, metadata=None):
    return ps.build_plan(
        metadata_csv=metadata or world["metadata"], exposure_json=world["exposure"],
        risk_plan_json=world["risk_plan"], preparation_json=world["preparation"],
        source_revision={"git_commit": "test", "git_clean": True, "implementation_sha256": {}},
    )


def _extract(plan, folder, *, shard_size=1000, miewid=_fake_miewid, dino=_fake_dino, shard_indices=None):
    return ps.extract_shards(plan, folder, shard_size=shard_size, shard_indices=shard_indices,
                             miewid_fn=miewid, dino_fn=dino, model_provenance={"test": True})


def _shard_record(folder, index):
    return json.loads((folder / f"shard_{index}.json").read_text(encoding="utf-8"))


def test_plan_is_independent_of_metadata_row_order(tmp_path):
    world = _make_world(tmp_path / "world")
    reversed_csv = tmp_path / "reversed.csv"
    _write_metadata(reversed_csv, list(reversed(world["rows"])))
    plan = _build(world)
    other = _build(world, metadata=reversed_csv)
    for key in ("images", "pairs", "diagnostic_pairs", "extraction_order", "identity_roles", "counts"):
        assert plan[key] == other[key]


def test_recorded_use_images_are_excluded_from_every_role(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    assert plan["counts"]["exclusions"] == {"recorded_use": len(RECORDED), "mask_missing": len(MASK_MISSING)}
    assert not RECORDED & set(plan["images"])
    used = {pair[key] for pair in plan["pairs"] + plan["diagnostic_pairs"] for key in ("image_a", "image_b")}
    assert not RECORDED & used
    assert not any(value["identity"] == "lynx_f2" and value["encounter"] == "103"
                   for value in plan["images"].values())


def test_same_identity_pairs_are_capped_and_enumerated_when_small(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    same = [pair for pair in plan["pairs"] if pair["pair_class"] == "SAME_IDENTITY"]

    def same_for(identity):
        return [pair for pair in same if pair["identity_a"] == identity]

    capped = same_for("lynx_f1")
    assert len(capped) == 100
    assert len({(pair["image_a"], pair["image_b"]) for pair in capped}) == 100
    assert len(same_for("lynx_f2")) == 1
    assert len(same_for("lynx_f4")) == 3


def test_different_pairs_match_same_pair_counts_per_role_and_stratum(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    for role in ("FIT", "TUNE", "HOLDOUT"):
        same = Counter(pair["stratum"] for pair in plan["pairs"]
                       if pair["role"] == role and pair["pair_class"] == "SAME_IDENTITY")
        different = Counter(pair["stratum"] for pair in plan["pairs"]
                            if pair["role"] == role and pair["pair_class"] == "DIFFERENT_IDENTITY")
        assert same == different
    assert all(pair["identity_a"] != pair["identity_b"] for pair in plan["pairs"]
               if pair["pair_class"] == "DIFFERENT_IDENTITY")


def test_pairs_stay_within_one_role_and_identities_have_one_role(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    assert plan["identity_roles"] == EXPECTED_ROLES
    for pair in plan["pairs"] + plan["diagnostic_pairs"]:
        for image_key, identity_key in (("image_a", "identity_a"), ("image_b", "identity_b")):
            image = plan["images"][pair[image_key]]
            assert image["role"] == pair["role"] == plan["identity_roles"][pair[identity_key]]


def test_identity_in_a_merged_catalog_group_takes_that_group_role(tmp_path):
    # lynx_h2 and lynx_h4 (snpa) share an encounter group led by lynx_f3, so they follow its FIT role.
    plan = _build(_make_world(tmp_path / "world", catalog_merges={"lynx_f3": ["lynx_h2", "lynx_h4"]}))
    assert plan["identity_roles"]["lynx_h2"] == plan["identity_roles"]["lynx_h4"] == "FIT"
    roles = {plan["images"][image]["role"] for image in plan["images"]
             if plan["images"][image]["identity"] in ("lynx_h2", "lynx_h4")}
    assert roles == {"FIT"}


def test_same_trap_diagnostics_are_fit_or_tune_and_cross_identity_on_one_trap(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    diagnostics = plan["diagnostic_pairs"]
    assert diagnostics
    assert {pair["role"] for pair in diagnostics} <= {"FIT", "TUNE"}
    for pair in diagnostics:
        first, second = plan["images"][pair["image_a"]], plan["images"][pair["image_b"]]
        assert first["identity"] != second["identity"]
        assert first["trap_id"] == second["trap_id"] == pair["trap_id"]


def test_same_trap_sampling_respects_the_cap_and_stays_cross_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "DIAGNOSTIC_PAIRS_PER_ROLE", 3)
    plan = _build(_make_world(tmp_path / "world"))
    fit = [pair for pair in plan["diagnostic_pairs"] if pair["role"] == "FIT"]
    assert len(fit) == 3
    assert len({(pair["image_a"], pair["image_b"]) for pair in fit}) == 3
    for pair in fit:
        first, second = plan["images"][pair["image_a"]], plan["images"][pair["image_b"]]
        assert first["identity"] != second["identity"] and first["trap_id"] == second["trap_id"]


def test_different_pairs_fail_visibly_when_a_stratum_has_only_one_identity():
    reps = [{"image_id": f"img{index}", "identity": "lynx_x", "source": "snpa"} for index in range(3)]
    with pytest.raises(ValueError, match="needs 1 different-identity pairs"):
        ps._different_identity_pairs("FIT", reps, "snpa", 1, 7)


def test_nominated_image_whose_role_conflicts_with_its_identity_fails_loudly(tmp_path):
    world = _make_world(tmp_path / "world", nominated_extra={"00601_lynx_h1_0": "FIT"})
    with pytest.raises(ValueError, match="lynx_h1"):
        _build(world)


def test_extracted_crop_is_native_mask_rectangle_of_the_rgb_converted_image(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    captured = []

    def recording_miewid(crops):
        captured.extend(np.asarray(crop).copy() for crop in crops)
        return _fake_miewid(crops)

    _extract(plan, tmp_path / "features", miewid=recording_miewid)
    expected = [
        np.asarray(_native_crop(world["image_root"] / plan["images"][image]["path"], world["masks"][image]))
        for image in plan["extraction_order"]
    ]
    assert any(image in GRAYSCALE for image in plan["extraction_order"])
    assert len(captured) == len(expected)
    for got, want in zip(captured, expected):
        assert got.shape == want.shape and np.array_equal(got, want)


def test_extraction_order_puts_nominated_images_first_and_shards_cover_each_image_once(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    order = plan["extraction_order"]
    assert order[:len(NOMINATED)] == sorted(NOMINATED)
    shards = ps.shard_plan(plan, 7)
    assert [image for shard in shards for image in shard] == order
    assert len(set(order)) == len(order)


def test_shard_resume_skips_complete_shards_and_recomputes_a_tampered_one(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    folder = tmp_path / "features"
    calls = []

    def counting_miewid(crops):
        calls.append(len(crops))
        return _fake_miewid(crops)

    _extract(plan, folder, shard_size=10, miewid=counting_miewid)
    assert sum(calls) == len(plan["extraction_order"])
    completed_calls = len(calls)
    _extract(plan, folder, shard_size=10, miewid=counting_miewid)
    assert len(calls) == completed_calls
    before, _, _ = ps.load_features(plan, folder)

    (folder / "features_1.npz").write_bytes(b"tampered")
    _extract(plan, folder, shard_size=10, miewid=counting_miewid)
    recomputed = sum(calls[completed_calls:])
    assert recomputed == len(ps.shard_plan(plan, 10)[1])
    after, provenance, incomplete = ps.load_features(plan, folder)
    assert incomplete == []
    assert after.keys() == before.keys()
    assert all(np.array_equal(after[image], before[image]) for image in before)
    assert len(provenance) == len(ps.shard_plan(plan, 10))


def test_crashed_shard_leaves_no_completion_record(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "features"
    state = {"calls": 0}

    def failing_dino(crops):
        state["calls"] += 1
        if state["calls"] == 2:
            raise RuntimeError("simulated crash")
        return _fake_dino(crops)

    with pytest.raises(RuntimeError, match="simulated crash"):
        _extract(plan, folder, shard_size=1000, dino=failing_dino)
    assert not (folder / "shard_0.json").exists()
    assert not (folder / "features_0.npz").exists()


def test_failed_images_are_recorded_without_features_and_block_scoring(tmp_path):
    world = _make_world(tmp_path / "world", canvas_mismatch={"00202_lynx_f3_0"})
    (world["image_root"] / "CzechLynx/snpa/lynx_f3/00201_lynx_f3_0.png").write_bytes(b"not an image")
    plan = _build(world)
    changed = world["image_root"] / "CzechLynx/foe_bohemia/lynx_f4/00301_lynx_f4_0.png"
    Image.fromarray(_pixels("changed after planning")).save(changed, format="PNG")
    folder = tmp_path / "features"
    _extract(plan, folder)

    record = _shard_record(folder, 0)
    assert {image: failure["stage"] for image, failure in record["failures"].items()} == {
        "00201_lynx_f3_0": "source_decode",
        "00202_lynx_f3_0": "mask_validation",
        "00301_lynx_f4_0": "source_integrity",
    }
    features, _, _ = ps.load_features(plan, folder)
    assert not {"00201_lynx_f3_0", "00202_lynx_f3_0", "00301_lynx_f4_0"} & set(features)
    assert ps.parity_check(plan, folder)["status"] == "PASS"
    with pytest.raises(ValueError, match="lack features") as error:
        ps.score_pairs(plan, folder)
    assert "00201_lynx_f3_0" in str(error.value)


def test_parity_passes_on_matching_features(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    folder = tmp_path / "features"
    _extract(plan, folder)
    report = ps.parity_check(plan, folder)
    assert report["status"] == "PASS"
    assert report["max_abs_feature_diff"] == 0.0
    assert report["max_abs_score_diff"] <= ps.SCORE_TOLERANCE
    assert report["missing_nominated_features"] == []


def test_parity_fails_on_perturbed_frozen_features(tmp_path):
    world = _make_world(tmp_path / "world", frozen_offset=1e-3)
    plan = _build(world)
    folder = tmp_path / "features"
    _extract(plan, folder)
    report = ps.parity_check(plan, folder)
    assert report["status"] == "FAIL"
    assert report["max_abs_feature_diff"] == pytest.approx(1e-3, abs=1e-5)


def test_scores_equal_the_cosine_of_normalized_features(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "features"
    _extract(plan, folder)
    result = ps.score_pairs(plan, folder)
    assert result["parity"]["status"] == "PASS"
    assert result["shards"]
    features, _, _ = ps.load_features(plan, folder)
    for pair in result["pairs"] + result["diagnostic_pairs"]:
        first = features[pair["image_a"]].astype(np.float64)
        second = features[pair["image_b"]].astype(np.float64)
        expected = float(np.dot(first / np.linalg.norm(first), second / np.linalg.norm(second)))
        assert pair["score"] == pytest.approx(expected, abs=1e-12)


def test_dinov2_summary_takes_cls_token_and_mean_of_patch_tokens(tmp_path):
    torch = pytest.importorskip("torch")

    class Backbone(torch.nn.Module):
        def forward(self, pixel_values):
            batch = pixel_values.shape[0]
            base = pixel_values.mean(dim=(1, 2, 3)).reshape(batch, 1, 1)
            ramp = torch.arange(1025 * 384, dtype=torch.float32).reshape(1, 1025, 384) / 1000.0
            return SimpleNamespace(last_hidden_state=ramp + base)

    crops = [Image.fromarray(_pixels("crop one")), Image.fromarray(_pixels("crop two"))]
    cls, mean = ps.dinov2_summary_features(Backbone(), crops)
    batch = torch.stack([matcher.dinov2_correspondence_input(crop)["pixel_values"] for crop in crops])
    hidden = Backbone()(pixel_values=batch).last_hidden_state.numpy()
    assert cls.dtype == np.float32 and mean.dtype == np.float32
    assert cls.shape == mean.shape == (2, 384)
    np.testing.assert_allclose(cls, hidden[:, 0, :], rtol=0, atol=0)
    np.testing.assert_allclose(mean, hidden[:, 1:, :].mean(axis=1), rtol=1e-5, atol=1e-4)


def _load_script():
    spec = importlib.util.spec_from_file_location("score_pairs_script", ROOT / "scripts" / "score_pairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plan_and_score_refuse_to_overwrite_an_existing_output(tmp_path):
    script = _load_script()
    existing = tmp_path / "existing.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        script.main(["plan", "--output", str(existing)])
    with pytest.raises(FileExistsError):
        script.main(["score", "--plan", str(tmp_path / "missing.json"), "--features", str(tmp_path),
                     "--output", str(existing)])


def _mean_colour_miewid(crops):
    """Encode each crop's mean RGB in the first three dimensions, so variant rows are predictable."""
    rows = np.ones((len(crops), 2152), dtype=np.float32)
    for index, crop in enumerate(crops):
        rows[index, :3] = np.asarray(crop, dtype=np.float32).mean(axis=(0, 1))
    return rows


def _extract_counterfactual(plan, folder, *, shard_size=1000, miewid=_fake_miewid, shard_indices=None,
                            log=None, deadline_seconds=ps.DEFAULT_SHARD_DEADLINE_SECONDS):
    return ps.extract_counterfactual_shards(plan, folder, shard_size=shard_size, shard_indices=shard_indices,
                                            miewid_fn=miewid, model_provenance={"test": True}, log=log,
                                            deadline_seconds=deadline_seconds)


def _counterfactual_record(folder, index):
    return json.loads((folder / f"counterfactual_{index}.json").read_text(encoding="utf-8"))


def _cosine(first, second):
    a, b = first.astype(np.float64), second.astype(np.float64)
    return float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)))


def _notched_mask(height, width):
    """A box-filling mask with a background corner, so the mask box holds both kinds of pixel."""
    mask = np.zeros((height, width), dtype=bool)
    mask[4:height - 3, 3:width - 2] = True
    mask[4:height // 2, 3:width // 2] = False
    return mask


def test_variants_keep_mask_pixels_and_fill_the_rest_of_the_box(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    image = plan["extraction_order"][0]
    entry = plan["images"][image]
    crop, _, mask_crop = ps._decode_crop(world["image_root"] / entry["path"], entry["source_image_sha256"],
                                         _rle(_notched_mask(IMAGE_HEIGHT, IMAGE_WIDTH)))
    original = np.asarray(crop)
    inside = mask_crop
    assert inside.any() and not inside.all()
    variants = ps._counterfactual_variants(crop, mask_crop)
    fill = np.asarray(ps.FILL_RGB, dtype=np.uint8)
    assert np.array_equal(variants["foreground"][inside], original[inside])
    assert np.all(variants["foreground"][~inside] == fill)
    assert np.all(variants["background"][inside] == fill)
    assert np.array_equal(variants["background"][~inside], original[~inside])


def test_full_box_mask_gives_an_all_fill_background_without_failure(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    image = plan["extraction_order"][0]
    full = _rle(np.ones((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool))
    folder = tmp_path / "counterfactual"
    record = ps.extract_counterfactual_shard(plan, 0, [image], folder, shard_size=1, mask_texts={image: full},
                                             miewid_fn=_mean_colour_miewid, model_provenance={"test": True})
    assert record["failures"] == {}
    assert record["bindings"][image]["mask_pixel_fraction"] == 1.0
    with np.load(folder / "counterfactual_0.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["miewid_background"][0][:3], ps.FILL_RGB, atol=1e-3)


def test_notched_mask_crops_reach_miewid_as_variants_not_originals(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    image = plan["extraction_order"][0]
    height, width = IMAGE_HEIGHT, IMAGE_WIDTH
    mask = _notched_mask(height, width)
    pixels = np.asarray(Image.open(world["image_root"] / plan["images"][image]["path"]).convert("RGB"))
    original = pixels[4:height - 3, 3:width - 2]
    inside = mask[4:height - 3, 3:width - 2]
    expected_foreground = original.copy()
    expected_foreground[~inside] = ps.FILL_RGB
    expected_background = original.copy()
    expected_background[inside] = ps.FILL_RGB
    calls = []

    def recording_miewid(crops):
        calls.append([np.asarray(crop).copy() for crop in crops])
        return _mean_colour_miewid(crops)

    folder = tmp_path / "counterfactual"
    record = ps.extract_counterfactual_shard(plan, 0, [image], folder, shard_size=1, mask_texts={image: _rle(mask)},
                                             miewid_fn=recording_miewid, model_provenance={"test": True})
    passed = [crop for call in calls for crop in call]
    assert len(passed) == 2
    assert any(np.array_equal(crop, expected_foreground) for crop in passed)
    assert any(np.array_equal(crop, expected_background) for crop in passed)
    assert not any(np.array_equal(crop, original) for crop in passed)
    assert record["bindings"][image]["mask_pixel_fraction"] == pytest.approx(inside.mean())
    with np.load(folder / "counterfactual_0.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["miewid_foreground"][0][:3], expected_foreground.reshape(-1, 3).mean(0),
                                   atol=1e-3)
        np.testing.assert_allclose(archive["miewid_background"][0][:3], expected_background.reshape(-1, 3).mean(0),
                                   atol=1e-3)


def test_counterfactual_extraction_sends_at_most_eight_crops_per_call_in_planned_order(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    calls = []

    def recording_miewid(crops):
        calls.append(len(crops))
        return _mean_colour_miewid(crops)

    folder = tmp_path / "counterfactual"
    _extract_counterfactual(plan, folder, miewid=recording_miewid)
    order = plan["extraction_order"]
    assert max(calls) <= ps.BATCH_SIZE
    assert len(calls) == 2 * math.ceil(len(order) / ps.BATCH_SIZE)
    rows = ps.load_counterfactual_features(plan, folder)
    fill = np.asarray(ps.FILL_RGB, dtype=np.float32)
    for image in order:
        # The synthetic masks are rectangles, so the box is fully masked: foreground is the original crop
        # and background is all fill.
        original = np.asarray(_native_crop(world["image_root"] / plan["images"][image]["path"],
                                           world["masks"][image]), dtype=np.float32)
        np.testing.assert_allclose(rows["foreground"][image][:3], original.mean(axis=(0, 1)), atol=1e-3)
        np.testing.assert_allclose(rows["background"][image][:3], fill, atol=1e-3)


def test_crashed_counterfactual_shard_leaves_no_completion_record(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "counterfactual"
    state = {"calls": 0}

    def failing_miewid(crops):
        state["calls"] += 1
        if state["calls"] == 3:
            raise RuntimeError("simulated crash")
        return _fake_miewid(crops)

    with pytest.raises(RuntimeError, match="simulated crash"):
        _extract_counterfactual(plan, folder, miewid=failing_miewid)
    assert not (folder / "counterfactual_0.json").exists()
    assert not (folder / "counterfactual_0.npz").exists()


def test_missing_source_image_stops_extraction_without_a_completion_record(tmp_path):
    world = _make_world(tmp_path / "world")
    plan = _build(world)
    missing = plan["extraction_order"][3]
    (world["image_root"] / plan["images"][missing]["path"]).unlink()
    with pytest.raises(FileNotFoundError):
        _extract_counterfactual(plan, tmp_path / "counterfactual")
    assert not (tmp_path / "counterfactual" / "counterfactual_0.json").exists()
    with pytest.raises(FileNotFoundError):
        ps.extract_shards(plan, tmp_path / "original", miewid_fn=_fake_miewid, dino_fn=_fake_dino,
                          model_provenance={})
    assert not (tmp_path / "original" / "shard_0.json").exists()


def test_counterfactual_shard_past_its_deadline_raises_and_leaves_no_record(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "counterfactual"
    with pytest.raises(TimeoutError):
        _extract_counterfactual(plan, folder, deadline_seconds=-1.0)
    assert not (folder / "counterfactual_0.json").exists()


def test_completed_counterfactual_record_binds_its_features_and_schema(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "counterfactual"
    _extract_counterfactual(plan, folder)
    record = _counterfactual_record(folder, 0)
    assert record["schema_version"] == ps.COUNTERFACTUAL_SHARD_SCHEMA
    assert record["plan_sha256"] == ps.plan_sha256(plan)
    assert record["features_file"] == "counterfactual_0.npz"
    assert record["features_sha256"] == sha256_file(folder / "counterfactual_0.npz")
    assert record["feature_image_ids"] == plan["extraction_order"]


def test_counterfactual_resume_skips_complete_shards_and_recomputes_a_corrupted_one(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "counterfactual"
    calls = []

    def counting_miewid(crops):
        calls.append(len(crops))
        return _fake_miewid(crops)

    messages = []
    shards = ps.shard_plan(plan, 10)
    _extract_counterfactual(plan, folder, shard_size=10, miewid=counting_miewid, log=messages.append)
    assert sum(calls) == 2 * len(plan["extraction_order"])
    completed = len(calls)
    messages.clear()
    _extract_counterfactual(plan, folder, shard_size=10, miewid=counting_miewid, log=messages.append)
    assert len(calls) == completed
    assert messages == [f"shard {index}: already complete, skipped" for index in range(len(shards))]
    before = ps.load_counterfactual_features(plan, folder)

    (folder / "counterfactual_1.npz").write_bytes(b"tampered")
    messages.clear()
    _extract_counterfactual(plan, folder, shard_size=10, miewid=counting_miewid, log=messages.append)
    assert sum(calls[completed:]) == 2 * len(shards[1])
    assert messages[:-1] == [f"shard {index}: already complete, skipped" for index in range(len(shards)) if index != 1]
    assert messages[-1].startswith("shard 1: ")
    after = ps.load_counterfactual_features(plan, folder)
    for variant in ("foreground", "background"):
        assert after[variant].keys() == before[variant].keys()
        assert all(np.array_equal(after[variant][image], before[variant][image]) for image in before[variant])


def test_counterfactual_loader_refuses_an_incomplete_shard(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "counterfactual"
    _extract_counterfactual(plan, folder, shard_size=10, shard_indices=[0])
    with pytest.raises(ValueError, match="incomplete"):
        ps.load_counterfactual_features(plan, folder)


def test_counterfactual_loader_refuses_mixed_shard_sizes(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    folder = tmp_path / "counterfactual"
    _extract_counterfactual(plan, folder, shard_size=10)
    _extract_counterfactual(plan, folder, shard_size=1000, shard_indices=[0])
    with pytest.raises(ValueError, match="exactly one size"):
        ps.load_counterfactual_features(plan, folder)


def test_counterfactual_loader_refuses_an_image_in_two_shards(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    order = plan["extraction_order"]
    duplicated = {**plan, "extraction_order": [*order, order[0]]}
    folder = tmp_path / "counterfactual"
    _extract_counterfactual(duplicated, folder, shard_size=len(order))
    with pytest.raises(ValueError, match="more than one shard"):
        ps.load_counterfactual_features(duplicated, folder)


def test_counterfactual_scores_match_score_pairs_and_cosine_the_counterfactual_rows(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    original, counterfactual = tmp_path / "features", tmp_path / "counterfactual"
    _extract(plan, original)
    _extract_counterfactual(plan, counterfactual, shard_size=10)
    reference = ps.score_pairs(plan, original)
    result = ps.score_counterfactual_pairs(plan, original, counterfactual)
    assert result["schema_version"] == ps.COUNTERFACTUAL_SCORES_SCHEMA
    assert result["fill_rgb"] == list(ps.FILL_RGB)
    assert result["parity"]["status"] == "PASS"
    assert [shard["shard_index"] for shard in result["counterfactual_shards"]] == list(
        range(len(ps.shard_plan(plan, 10))))
    rows = ps.load_counterfactual_features(plan, counterfactual)
    assert set(rows["foreground"]) == set(rows["background"]) == set(plan["images"])
    sources = plan["pairs"] + plan["diagnostic_pairs"]
    references = reference["pairs"] + reference["diagnostic_pairs"]
    scored = result["pairs"] + result["diagnostic_pairs"]
    assert [pair["pair_id"] for pair in scored] == [pair["pair_id"] for pair in sources]
    for pair, source, reference_pair in zip(scored, sources, references):
        first, second = source["image_a"], source["image_b"]
        assert (pair["role"], pair["pair_class"]) == (source["role"], source["pair_class"])
        assert pair["score_original"] == reference_pair["score"]
        assert pair["score_foreground"] == pytest.approx(
            _cosine(rows["foreground"][first], rows["foreground"][second]), abs=1e-12)
        assert pair["score_background"] == pytest.approx(
            _cosine(rows["background"][first], rows["background"][second]), abs=1e-12)


def test_counterfactual_scoring_fails_loudly_when_a_planned_image_has_no_rows(tmp_path):
    world = _make_world(tmp_path / "world", canvas_mismatch={"00202_lynx_f3_0"})
    (world["image_root"] / "CzechLynx/snpa/lynx_f3/00201_lynx_f3_0.png").write_bytes(b"not an image")
    plan = _build(world)
    original, counterfactual = tmp_path / "features", tmp_path / "counterfactual"
    _extract(plan, original)
    _extract_counterfactual(plan, counterfactual)
    with pytest.raises(ValueError, match="lack original or counterfactual features") as error:
        ps.score_counterfactual_pairs(plan, original, counterfactual)
    assert "00201_lynx_f3_0" in str(error.value)


def test_score_counterfactual_refuses_to_overwrite_an_existing_output(tmp_path):
    script = _load_script()
    existing = tmp_path / "existing.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        script.main(["score-counterfactual", "--plan", str(tmp_path / "missing.json"),
                     "--features", str(tmp_path), "--counterfactual", str(tmp_path), "--output", str(existing)])


@pytest.mark.parametrize("cap", [None, 3])
def test_same_trap_rebuild_matches_the_plan_for_fit_and_tune(tmp_path, monkeypatch, cap):
    if cap is not None:
        monkeypatch.setattr(ps, "DIAGNOSTIC_PAIRS_PER_ROLE", cap)
    plan = _build(_make_world(tmp_path / "world"))
    for role in ("FIT", "TUNE"):
        expected = [pair for pair in plan["diagnostic_pairs"] if pair["role"] == role]
        assert expected
        assert ps.same_trap_diagnostic_pairs(plan, role) == expected


def test_holdout_same_trap_rebuild_equals_an_enumeration_of_same_trap_cross_identity_representatives(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    representatives = sorted(
        image for image, entry in plan["images"].items()
        if entry["representative"] and entry["role"] == "HOLDOUT")
    expected = {
        (first, second)
        for index, first in enumerate(representatives) for second in representatives[index + 1:]
        if plan["images"][first]["identity"] != plan["images"][second]["identity"]
        and plan["images"][first]["trap_id"] == plan["images"][second]["trap_id"]
    }
    pairs = ps.same_trap_diagnostic_pairs(plan, "HOLDOUT")
    # Hand count for the synthetic world: trapA holds lynx_h1 (3 encounters) and lynx_h4 (2), trapB holds
    # lynx_h3 (2) and lynx_h2 (2), so 3*2 + 2*2 = 10 cross-identity pairs.
    assert len(pairs) == len(expected) == 10
    assert {(pair["image_a"], pair["image_b"]) for pair in pairs} == expected
    assert [pair["pair_id"] for pair in pairs] == [f"HOLDOUT_SAME_TRAP_{index:05d}" for index in range(1, 11)]
    assert {pair["role"] for pair in pairs} == {"HOLDOUT"}


def test_holdout_diagnostic_scores_equal_the_cosines_of_the_fake_rows(tmp_path):
    plan = _build(_make_world(tmp_path / "world"))
    original, counterfactual = tmp_path / "features", tmp_path / "counterfactual"
    _extract(plan, original)
    _extract_counterfactual(plan, counterfactual, shard_size=10)
    result = ps.score_holdout_diagnostic(plan, original, counterfactual)
    assert result["schema_version"] == ps.HOLDOUT_DIAGNOSTIC_SCHEMA
    assert result["plan_sha256"] == ps.plan_sha256(plan)
    assert result["fill_rgb"] == list(ps.FILL_RGB)
    assert result["parity"]["status"] == "PASS"
    assert [shard["shard_index"] for shard in result["counterfactual_shards"]] == list(
        range(len(ps.shard_plan(plan, 10))))
    features, _, _ = ps.load_features(plan, original)
    rows = ps.load_counterfactual_features(plan, counterfactual)
    expected = ps.same_trap_diagnostic_pairs(plan, "HOLDOUT")
    assert [pair["pair_id"] for pair in result["pairs"]] == [pair["pair_id"] for pair in expected]
    for pair, source in zip(result["pairs"], expected):
        first, second = source["image_a"], source["image_b"]
        assert (pair["image_a"], pair["image_b"], pair["pair_class"]) == (first, second, source["pair_class"])
        assert pair["score_original"] == pytest.approx(_cosine(features[first], features[second]), abs=1e-12)
        assert pair["score_foreground"] == pytest.approx(
            _cosine(rows["foreground"][first], rows["foreground"][second]), abs=1e-12)
        assert pair["score_background"] == pytest.approx(
            _cosine(rows["background"][first], rows["background"][second]), abs=1e-12)


def test_holdout_diagnostic_fails_loudly_when_a_diagnostic_image_has_no_rows(tmp_path):
    probe = _build(_make_world(tmp_path / "probe"))
    victim = ps.same_trap_diagnostic_pairs(probe, "HOLDOUT")[0]["image_a"]
    world = _make_world(tmp_path / "world")
    (world["image_root"] / probe["images"][victim]["path"]).write_bytes(b"not an image")
    plan = _build(world)
    original, counterfactual = tmp_path / "features", tmp_path / "counterfactual"
    _extract(plan, original)
    _extract_counterfactual(plan, counterfactual)
    with pytest.raises(ValueError, match="lack original or counterfactual features") as error:
        ps.score_holdout_diagnostic(plan, original, counterfactual)
    assert victim in str(error.value)


def test_holdout_diagnostic_cli_writes_the_scores_and_refuses_to_overwrite(tmp_path):
    script = _load_script()
    plan = _build(_make_world(tmp_path / "world"))
    original, counterfactual = tmp_path / "features", tmp_path / "counterfactual"
    _extract(plan, original)
    _extract_counterfactual(plan, counterfactual)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    output = tmp_path / "holdout_diagnostic_scores.json"
    script.main(["score-holdout-diagnostic", "--plan", str(plan_path), "--features", str(original),
                 "--counterfactual", str(counterfactual), "--output", str(output)])
    written = json.loads(output.read_text(encoding="utf-8"))
    direct = ps.score_holdout_diagnostic(plan, original, counterfactual)
    assert written["pairs"] == direct["pairs"]
    assert written["schema_version"] == ps.HOLDOUT_DIAGNOSTIC_SCHEMA
    with pytest.raises(FileExistsError):
        script.main(["score-holdout-diagnostic", "--plan", str(tmp_path / "missing.json"),
                     "--features", str(tmp_path), "--counterfactual", str(tmp_path), "--output", str(output)])
