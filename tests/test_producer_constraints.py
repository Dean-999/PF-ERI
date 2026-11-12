import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from pferi.producer_constraints import (
    _TOKENIZER_METADATA_FILES,
    _read_bound_metadata,
    constraint_messages,
    producer_tokenizer_info,
)


def _stub_model_constants(monkeypatch):
    module = ModuleType("pferi.annotation_producer")
    module.MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
    module.MODEL_REVISION = "fixed-revision"
    monkeypatch.setitem(sys.modules, "pferi.annotation_producer", module)


def test_producer_tokenizer_info_keeps_ids_eos_and_caches_decoded_vocab(monkeypatch):
    class FakeTokenizerInfo:
        def __init__(self, vocab, vocab_type, *, vocab_size, stop_token_ids, add_prefix_space):
            self.encoded_vocab = vocab
            self.vocab_type = vocab_type
            self.vocab_size = vocab_size
            self.stop_token_ids = stop_token_ids
            self.add_prefix_space = add_prefix_space
            self.decoded_reads = 0

        @property
        def decoded_vocab(self):
            self.decoded_reads += 1
            return [b"a", b" b", b"", b""]

    fake_xgrammar = ModuleType("xgrammar")
    fake_xgrammar.TokenizerInfo = FakeTokenizerInfo
    fake_xgrammar.VocabType = SimpleNamespace(BYTE_LEVEL="byte-level")
    monkeypatch.setitem(sys.modules, "xgrammar", fake_xgrammar)
    class FakeTokenizer:
        is_fast = False
        byte_decoder = {"a": 97, "Ġ": 32, "b": 98}
        all_special_ids = [2, 3]

        def __len__(self):
            return 4

        def get_vocab(self):
            return {"a": 0, "Ġb": 1, "<|eos|>": 2, "<|other|>": 3}

    tokenizer = FakeTokenizer()

    info = producer_tokenizer_info(tokenizer, 8, [2])

    assert info.encoded_vocab == ["a", "Ġb", "<|eos|>", ""]
    assert info.vocab_type == "byte-level"
    assert info.vocab_size == 8
    assert info.stop_token_ids == [2]
    assert info.add_prefix_space is False
    assert info.decoded_reads == 1


def test_constraint_messages_put_picture_labels_and_dimensions_before_each_image():
    frame_a, frame_b = SimpleNamespace(width=84, height=56), SimpleNamespace(width=56, height=112)

    messages = constraint_messages(frame_a, frame_b, "Image A is WIDTH_A by HEIGHT_A; Image B is WIDTH_B by HEIGHT_B.")

    content = messages[0]["content"]
    assert messages[0]["role"] == "user"
    assert [item["type"] for item in content] == ["text", "image", "text", "image", "text"]
    assert content[0]["text"] == "Image A (Picture 1) is 84 by 56 pixels:"
    assert content[1]["image"] is frame_a
    assert content[2]["text"] == "Image B (Picture 2) is 56 by 112 pixels:"
    assert content[3]["image"] is frame_b
    assert content[4]["text"] == "Image A is 84 by 56; Image B is 56 by 112."


def test_bound_metadata_rejects_a_different_model_revision(tmp_path, monkeypatch):
    _stub_model_constants(monkeypatch)
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps({"model": {"id": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": "wrong"}}))

    with pytest.raises(ValueError, match="fixed model revision"):
        _read_bound_metadata(tokenizer_dir, run_path)


def test_bound_metadata_rejects_local_tokenizer_hash_mismatch(tmp_path, monkeypatch):
    _stub_model_constants(monkeypatch)
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    hashes = {}
    for filename in _TOKENIZER_METADATA_FILES:
        content = filename.encode("utf-8")
        (tokenizer_dir / filename).write_bytes(content)
        hashes[filename] = hashlib.sha256(content).hexdigest()
    hashes["config.json"] = "0" * 64
    core = ModuleType("pferi.data.core")
    core.sha256_file = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(sys.modules, "pferi.data.core", core)

    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps({
        "model": {"id": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": "fixed-revision"},
        "model_snapshot_file_sha256": hashes,
    }))

    with pytest.raises(ValueError, match="hash mismatch: config.json"):
        _read_bound_metadata(tokenizer_dir, run_path)
