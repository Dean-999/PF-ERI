import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_review_archive.py"
spec = importlib.util.spec_from_file_location("build_review_archive", SCRIPT)
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


def test_repository_paths_become_relative_and_pass_the_anonymity_check():
    text = '{"path": "%s/outputs/m2/plan.json", "root": "%s"}' % (archive.ROOT, archive.ROOT)
    redacted = archive.redact(text)
    assert redacted == '{"path": "outputs/m2/plan.json", "root": "."}'
    archive.check_clean("record.json", redacted)


@pytest.mark.parametrize("leak", ["/Users/someone/cache", "/home/someone/data", "Darlington School"])
def test_a_remaining_local_path_or_affiliation_stops_the_build(leak):
    with pytest.raises(SystemExit, match="identifying text"):
        archive.check_clean("record.json", '{"cache": "%s"}' % leak)


def test_text_arrays_in_npz_files_are_redacted_and_numbers_kept(tmp_path):
    source = tmp_path / "draws.npz"
    values = np.arange(6, dtype=np.float64).reshape(2, 3)
    np.savez_compressed(source, provenance=np.array(f'{{"path": "{archive.ROOT}/outputs/a.json"}}'), draws=values)
    with np.load(io.BytesIO(archive.npz_bytes("draws.npz", source))) as result:
        assert str(result["provenance"]) == '{"path": "outputs/a.json"}'
        np.testing.assert_array_equal(result["draws"], values)


def test_an_npz_without_local_paths_is_copied_byte_for_byte(tmp_path):
    source = tmp_path / "shard.npz"
    np.savez(source, image_ids=np.array(["00001_lynx_001"]), miewid=np.ones((1, 4), dtype=np.float32))
    assert archive.npz_bytes("shard.npz", source) == source.read_bytes()



def test_without_embeddings_leaves_out_every_embedding_file_and_keeps_the_rest(tmp_path, monkeypatch):
    for pattern in archive.MEMBERS:
        path = tmp_path / pattern.replace("**/", "").replace("*", "0")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    full = set(archive.members(include_embeddings=True))
    slim = set(archive.members(include_embeddings=False))
    embedding = {p for p in full if p.suffix == ".npz" and "features" in p.as_posix()}
    assert len(embedding) == len(archive.EMBEDDINGS)
    assert full - slim == embedding
