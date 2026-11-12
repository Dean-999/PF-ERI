"""CPU-only qualification helpers for producer output constraints."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


CONSTRAINTS_VERSION = "pferi.producer_constraints.1"
_TOKENIZER_METADATA_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "chat_template.json")


def producer_tokenizer_info(tokenizer, vocab_size: int, stop_token_ids: list[int]):
    """Build XGrammar's byte-level tokenizer info from slow Hugging Face vocab IDs."""
    if getattr(tokenizer, "is_fast", True):
        raise ValueError("producer constraints require the slow byte-level tokenizer")
    byte_decoder = getattr(tokenizer, "byte_decoder", None)
    if not isinstance(byte_decoder, dict):
        raise ValueError("producer tokenizer does not expose a byte-level decoder")

    vocab = tokenizer.get_vocab()
    encoded_vocab = [None] * len(tokenizer)
    for token, token_id in vocab.items():
        if isinstance(token_id, bool) or not isinstance(token_id, int) or not 0 <= token_id < len(encoded_vocab):
            raise ValueError("producer tokenizer vocabulary has an invalid token ID")
        if encoded_vocab[token_id] is not None:
            raise ValueError("producer tokenizer vocabulary maps multiple tokens to one ID")
        encoded_vocab[token_id] = token
    if any(token is None for token in encoded_vocab):
        raise ValueError("producer tokenizer vocabulary has missing token IDs")

    stop_ids = list(stop_token_ids)
    special_ids = set(tokenizer.all_special_ids)
    if any(
        isinstance(token_id, bool) or not isinstance(token_id, int) or not 0 <= token_id < vocab_size
        for token_id in stop_ids
    ):
        raise ValueError("producer generation stop IDs are outside the model vocabulary")
    if any(token_id not in range(len(encoded_vocab)) for token_id in special_ids):
        raise ValueError("producer tokenizer special IDs are outside its vocabulary")
    for token_id in special_ids - set(stop_ids):
        encoded_vocab[token_id] = ""

    import xgrammar

    info = xgrammar.TokenizerInfo(
        encoded_vocab,
        xgrammar.VocabType.BYTE_LEVEL,
        vocab_size=vocab_size,
        stop_token_ids=stop_ids,
        add_prefix_space=False,
    )
    decoded_vocab = info.decoded_vocab
    for token_id, token in enumerate(encoded_vocab):
        if token_id in special_ids:
            continue
        try:
            expected = bytes(byte_decoder[char] for char in token)
        except KeyError as error:
            raise ValueError(f"producer byte decoder lacks vocabulary character {error.args[0]!r}") from error
        if decoded_vocab[token_id] != expected:
            raise ValueError(f"XGrammar byte decoding differs at tokenizer ID {token_id}")
    return info


def constraint_messages(frame_a, frame_b, prompt: str) -> list[dict]:
    """Build candidate-qualification messages with dimensions beside each image."""
    from .annotation_producer import _instantiate_prompt

    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": f"Image A (Picture 1) is {frame_a.width} by {frame_a.height} pixels:"},
            {"type": "image", "image": frame_a},
            {"type": "text", "text": f"Image B (Picture 2) is {frame_b.width} by {frame_b.height} pixels:"},
            {"type": "image", "image": frame_b},
            {"type": "text", "text": _instantiate_prompt(prompt, frame_a, frame_b)},
        ],
    }]


def _read_bound_metadata(tokenizer_folder: Path, run_record_path: Path) -> tuple[dict, dict, dict]:
    run_bytes = run_record_path.read_bytes()
    run = json.loads(run_bytes)
    from .annotation_producer import MODEL_ID, MODEL_REVISION

    if run["model"]["id"] != MODEL_ID or run["model"]["revision"] != MODEL_REVISION:
        raise ValueError("producer run record does not bind the fixed model revision")
    from .data.core import sha256_file

    expected_hashes = run["model_snapshot_file_sha256"]
    local_hashes = {}
    for filename in _TOKENIZER_METADATA_FILES:
        path = tokenizer_folder / filename
        expected = expected_hashes[filename]
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"local producer tokenizer metadata hash mismatch: {filename}")
        local_hashes[filename] = actual

    config = json.loads((tokenizer_folder / "config.json").read_text(encoding="utf-8"))
    generation = json.loads((tokenizer_folder / "generation_config.json").read_text(encoding="utf-8"))
    run_eos = run["generation_configuration"]["effective_model_config"]["eos_token_id"]
    if generation["eos_token_id"] != run_eos:
        raise ValueError("local generation EOS IDs differ from the hash-bound run record")
    return run, config, {"run_record_sha256": hashlib.sha256(run_bytes).hexdigest(), **local_hashes}


def _sample_payload() -> dict:
    image_a = {
        "visibility": "YES", "detail": "YES", "region_pixels": [0.25, 1.75, 99.5, 79.25],
        "torso_portion": "lateral torso", "detail_basis": "separate visible markings",
    }
    image_b = {
        "visibility": "YES", "detail": "YES", "region_pixels": [0.25, 1.75, 119.5, 89.25],
        "torso_portion": "lateral torso", "detail_basis": "separate visible markings",
    }
    return {
        "a": image_a, "b": image_b, "same_side": "YES",
        "side_basis": "both show the same flank orientation",
        "common_extent": "YES",
        "extent_basis": "both include the shoulder-to-mid-torso segment",
    }


def qualify_producer_constraints(tokenizer_folder: str | Path, run_record_path: str | Path) -> dict:
    """Qualify schema and local Hugging Face/XGrammar wiring without loading model weights."""
    tokenizer_folder = Path(tokenizer_folder).resolve()
    run_record_path = Path(run_record_path).resolve()
    run, config, tokenizer_hashes = _read_bound_metadata(tokenizer_folder, run_record_path)

    from .annotation_producer import MODEL_ID, MODEL_REVISION, PINNED_PACKAGES

    versions = {"xgrammar": importlib.metadata.version("xgrammar"), **{
        package: importlib.metadata.version(package) for package in PINNED_PACKAGES
    }, "tokenizers": importlib.metadata.version("tokenizers")}
    expected_versions = {"xgrammar": "0.2.8", **PINNED_PACKAGES}
    recorded_versions = {item["name"].lower(): item["version"] for item in run["environment"]["packages"]}
    expected_versions["tokenizers"] = recorded_versions["tokenizers"]
    if versions != expected_versions:
        raise RuntimeError(f"producer constraints require pinned packages {expected_versions}; found {versions}")
    versions.update({package: importlib.metadata.version(package) for package in ("apache-tvm-ffi", "pydantic")})

    import torch
    import xgrammar
    from PIL import Image
    from transformers import AutoProcessor

    from .producer_validation import producer_output_schema, validate_producer_output
    from .data.core import sha256_file

    processor = AutoProcessor.from_pretrained(
        str(tokenizer_folder), local_files_only=True, use_fast=False, trust_remote_code=False,
    )
    tokenizer = processor.tokenizer
    vocab_size = config["vocab_size"]
    stop_token_ids = run["generation_configuration"]["effective_model_config"]["eos_token_id"]
    tokenizer_info = producer_tokenizer_info(tokenizer, vocab_size, stop_token_ids)

    scales = [
        {"frame_width": 100, "frame_height": 80, "native_width": 100, "native_height": 80,
         "scale_x_native_per_frame_pixel": 1.0, "scale_y_native_per_frame_pixel": 1.0},
        {"frame_width": 120, "frame_height": 90, "native_width": 120, "native_height": 90,
         "scale_x_native_per_frame_pixel": 1.0, "scale_y_native_per_frame_pixel": 1.0},
    ]
    schema = producer_output_schema(scales)
    compiler = xgrammar.GrammarCompiler(tokenizer_info, max_threads=1, cache_enabled=False)
    compiled = compiler.compile_json_schema(schema)

    def accepts(value: dict) -> bool:
        return xgrammar.GrammarMatcher(compiled).accept_string(json.dumps(value, separators=(",", ":")))

    sample = _sample_payload()
    schema_cases = {"complete": accepts(sample)}
    for name, mutate, expected in (
        ("wrong_type", lambda value: value["a"].update(detail=4), False),
        ("invalid_enum", lambda value: value["a"].update(detail="MAYBE"), False),
        ("empty_text", lambda value: value.update(side_basis=""), False),
        ("extra_field", lambda value: value.update(extra=True), False),
        ("null_region", lambda value: value["a"].update(region_pixels=None), True),
        ("out_of_bounds", lambda value: value["a"]["region_pixels"].__setitem__(2, 100.25), False),
        ("six_decimal_fixed_point", lambda value: value["a"]["region_pixels"].__setitem__(0, 0.123456), True),
        ("seven_decimal_rejected", lambda value: value["a"]["region_pixels"].__setitem__(0, 0.1234567), False),
    ):
        value = deepcopy(sample)
        mutate(value)
        schema_cases[name] = accepts(value) is expected
    fractional = deepcopy(sample)
    fractional["a"]["region_pixels"] = [0.125, 0.25, 99.875, 79.75]
    fractional["b"]["region_pixels"] = [0.125, 0.25, 119.875, 89.75]
    schema_cases["fractional_axis_bounds"] = accepts(fractional)
    axis_cases = {}
    for side, scale in zip(("a", "b"), scales):
        for index, axis in enumerate(("frame_width", "frame_height", "frame_width", "frame_height")):
            outside = deepcopy(sample)
            outside[side]["region_pixels"][index] = scale[axis] + 0.25
            axis_cases[f"{side}.{index}"] = not accepts(outside)
    schema_cases["all_axis_upper_bounds"] = all(axis_cases.values())
    missing_cases = {}
    for field in ("a", "b", "same_side", "side_basis", "common_extent", "extent_basis"):
        missing = deepcopy(sample)
        del missing[field]
        missing_cases[field] = not accepts(missing)
    for side in ("a", "b"):
        for field in ("visibility", "detail", "region_pixels", "torso_portion", "detail_basis"):
            missing = deepcopy(sample)
            del missing[side][field]
            missing_cases[f"{side}.{field}"] = not accepts(missing)
    schema_cases["missing_required_fields"] = all(missing_cases.values())

    exponent_text = json.dumps(sample, separators=(",", ":")).replace("0.25", "1.25e-1", 1)
    schema_cases["exponent_notation_rejected"] = not xgrammar.GrammarMatcher(compiled).accept_string(exponent_text)

    token_text = json.dumps(sample, separators=(",", ":"))
    token_ids = tokenizer.encode(token_text, add_special_tokens=False)
    token_matcher = xgrammar.GrammarMatcher(compiled)
    token_acceptance = all(token_matcher.accept_token(int(token_id)) for token_id in token_ids)
    decoded_text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    strict_result = validate_producer_output(decoded_text, scales)
    token_roundtrip = token_acceptance and token_matcher.is_completed() and decoded_text == token_text
    strict_validation = strict_result["valid"]

    strict_cases = {}
    for name, mutate in (
        ("zero_width", lambda value: value["a"].update(region_pixels=[5.5, 6.5, 5.5, 8.5])),
        ("whitespace_basis", lambda value: value.update(side_basis="   ")),
        ("visibility_detail_contradiction", lambda value: value["a"].update(visibility="NO", detail="YES", region_pixels=None)),
        ("side_extent_contradiction", lambda value: value.update(same_side="NO", common_extent="YES")),
    ):
        value = deepcopy(sample)
        mutate(value)
        strict_cases[name] = accepts(value) and not validate_producer_output(json.dumps(value), scales)["valid"]

    from xgrammar.contrib.hf import LogitsProcessor

    def apply_cpu_processor(logits_processor, input_ids):
        logits = torch.zeros((1, vocab_size), dtype=torch.float32, device="cpu")
        output = logits_processor(input_ids, logits)
        return output

    first_processor = LogitsProcessor(compiled)
    prefill_scores = apply_cpu_processor(first_processor, torch.tensor([[0]], dtype=torch.long, device="cpu"))
    prefix_ids = tokenizer.encode(
        '{"a":{"visibility":"YES","detail":"YES","region_pixels":[0.25,1.75,99.5,79.25],"torso_portion":"lateral',
        add_special_tokens=False,
    )
    mid_scores = prefill_scores
    for index, token_id in enumerate(prefix_ids, start=1):
        input_ids = torch.tensor([[0, *prefix_ids[:index]]], dtype=torch.long, device="cpu")
        mid_scores = apply_cpu_processor(first_processor, input_ids)
    non_eos_special_ids = sorted(set(tokenizer.all_special_ids) - set(stop_token_ids))
    pad_start = len(tokenizer)
    mask_checks = {
        "scores_shape": list(mid_scores.shape) == [1, vocab_size],
        "scores_cpu": mid_scores.device.type == "cpu",
        "eos_masked_mid_string": all(torch.isneginf(mid_scores[0, token_id]).item() for token_id in stop_token_ids),
        "non_eos_specials_masked": all(torch.isneginf(mid_scores[0, token_id]).item() for token_id in non_eos_special_ids),
        "all_model_padding_ids_masked": bool(torch.isneginf(mid_scores[0, pad_start:]).all().item()),
        "some_grammar_tokens_allowed": bool(torch.isfinite(mid_scores[0, :pad_start]).any().item()),
        "model_tokenizer_vocab_sizes": (vocab_size, len(tokenizer)) == (152064, 151665),
        "expected_eos_ids": stop_token_ids == [151645, 151643],
        "expected_special_count": len(non_eos_special_ids) == 12,
        "expected_padding_count": vocab_size - pad_start == 399,
        "add_prefix_space_false": tokenizer_info.add_prefix_space is False,
    }
    complete_processor = LogitsProcessor(compiled)
    complete_scores = apply_cpu_processor(complete_processor, torch.tensor([[0]], dtype=torch.long, device="cpu"))
    for index, token_id in enumerate(token_ids, start=1):
        input_ids = torch.tensor([[0, *token_ids[:index]]], dtype=torch.long, device="cpu")
        complete_scores = apply_cpu_processor(complete_processor, input_ids)
    mask_checks["eos_allowed_after_complete"] = (
        complete_processor.matchers[0].is_completed()
        and all(torch.isfinite(complete_scores[0, token_id]).item() for token_id in stop_token_ids)
        and torch.isfinite(complete_scores[0]).sum().item() == len(stop_token_ids)
    )
    mask_checks["fresh_processor_per_request"] = (
        first_processor is not complete_processor
        and first_processor.matchers is not complete_processor.matchers
        and complete_scores.shape == (1, vocab_size)
    )

    dimensions = ((56, 112), (112, 56), (84, 56), (56, 84))
    frames = [Image.new("RGB", size, color=(index * 31, index * 17, index * 7)) for index, size in enumerate(dimensions, 1)]
    image_scenarios = []
    patch_size = processor.image_processor.patch_size
    for pair_index, (frame_a, frame_b) in enumerate(((frames[0], frames[1]), (frames[2], frames[3])), 1):
        for orientation, ordered in (("forward", (frame_a, frame_b)), ("reverse", (frame_b, frame_a))):
            messages = constraint_messages(*ordered, prompt="Return the requested JSON object.")
            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            processed = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                return_tensors="pt", do_resize=False,
            )
            actual_grid = processed["image_grid_thw"].tolist()
            expected_grid = [[1, frame.height // patch_size, frame.width // patch_size] for frame in ordered]
            label_a = f"Image A (Picture 1) is {ordered[0].width} by {ordered[0].height} pixels:"
            label_b = f"Image B (Picture 2) is {ordered[1].width} by {ordered[1].height} pixels:"
            positions = [rendered.find(label_a), rendered.find("<|image_pad|>"),
                         rendered.find(label_b), rendered.rfind("<|image_pad|>")]
            scenario_ok = (
                actual_grid == expected_grid
                and all(position >= 0 for position in positions)
                and positions == sorted(positions)
                and processed["pixel_values"].device.type == "cpu"
            )
            image_scenarios.append({
                "pair": pair_index, "orientation": orientation,
                "picture_dimensions": [[frame.width, frame.height] for frame in ordered],
                "image_grid_thw": actual_grid, "expected_image_grid_thw": expected_grid,
                "prompt_labels_adjacent_to_images": positions == sorted(positions) and all(position >= 0 for position in positions),
                "passed": scenario_ok,
            })

    source_hashes = {}
    for relative in (
        "src/pferi/producer_constraints.py", "src/pferi/producer_validation.py",
        "src/pferi/annotation_producer.py", "scripts/run_annotation_producer.py",
        "pyproject.toml", "uv.lock",
    ):
        source_hashes[relative] = sha256_file(Path(__file__).resolve().parents[2] / relative)

    schema_passed = all(schema_cases.values())
    checks = {
        "schema_acceptance": {"passed": schema_passed, "cases": schema_cases,
                              "missing_required_fields": missing_cases, "axis_upper_bounds": axis_cases},
        "tokenizer_token_roundtrip": {
            "passed": token_roundtrip and strict_validation,
            "token_count": len(token_ids), "all_tokens_accepted": token_acceptance,
            "completed": token_matcher.is_completed(), "decoded_exactly": decoded_text == token_text,
            "strict_validator_accepts": strict_validation,
        },
        "strict_validator_rules": {"passed": all(strict_cases.values()), "cases": strict_cases},
        "hf_logits_processor": {
            "passed": all(mask_checks.values()), "checks": mask_checks,
            "model_vocab_size": vocab_size, "tokenizer_vocab_size": len(tokenizer),
            "padding_token_count": vocab_size - len(tokenizer),
            "non_eos_special_ids": non_eos_special_ids,
            "generation_eos_ids": stop_token_ids,
        },
        "processor_images": {"passed": len(image_scenarios) == 4 and all(s["passed"] for s in image_scenarios),
                              "patch_size": patch_size, "scenarios": image_scenarios},
    }
    limits = [
        "XGrammar 0.2.8 bounded-number output accepts fixed-point values through six decimal places and rejects greater precision or exponent notation. Coordinates are never rounded; this is a bounded output subset, not full JSON number-language coverage.",
        "This CPU-only qualification covers local metadata, schema matching, token masking, and synthetic preprocessing. It does not qualify prospective GPU integration or model accuracy.",
    ]
    passed = all(check["passed"] for check in checks.values())
    return {
        "schema_version": CONSTRAINTS_VERSION,
        "status": "PASS_WITH_LIMITS" if passed else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "run_record": {"path": str(run_record_path), "sha256": tokenizer_hashes.pop("run_record_sha256")},
        "tokenizer": {
            "path": str(tokenizer_folder), "is_fast": tokenizer.is_fast,
            "vocab_type": str(tokenizer_info.vocab_type), "tokenizer_vocab_size": len(tokenizer),
            "regular_token_bytes_verified": len(tokenizer) - len(tokenizer.all_special_ids),
            "add_prefix_space": tokenizer_info.add_prefix_space,
            "model_vocab_size": vocab_size, "padding_token_count": vocab_size - len(tokenizer),
            "generation_eos_ids": stop_token_ids,
            "excluded_non_eos_hf_special_ids": non_eos_special_ids,
            "metadata_sha256": tokenizer_hashes,
        },
        "software": {
            "python": platform.python_version(),
            **versions,
        },
        "source_sha256": source_hashes,
        "runtime_admitted": False,
        "execution": {"device": "cpu", "runtime_admitted": False, "model_calls": 0, "weights_loaded": False},
        "qualification_fixture": "Synthetic asymmetric frame scales and four synthetic images; no source frame, crop, or photograph is used.",
        "checks": checks,
        "limitations": limits,
    }
