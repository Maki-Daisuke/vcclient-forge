from pathlib import Path

import faiss
import numpy as np
import pytest

from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import (
    RVCPipeline,
    _reconstruct_faiss_queries,
)


@pytest.mark.parametrize("dirname", ["plain", "棗イロハ - UXAaArLBU43j"])
def test_load_index_returns_reconstructable_flat_index(tmp_path: Path, dirname: str):
    """_load_index loads IndexFlatL2 without duplicating vectors and supports reconstruct_batch."""
    vectors = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    source = faiss.IndexFlatL2(2)
    source.add(vectors)
    index_dir = tmp_path / dirname
    index_dir.mkdir(parents=True, exist_ok=True)
    index_file = index_dir / "added.index"
    index_file.write_bytes(bytes(faiss.serialize_index(source)))

    pipeline = RVCPipeline.__new__(RVCPipeline)
    index = pipeline._load_index(index_file)

    assert isinstance(index, faiss.Index)
    assert index.ntotal == 3
    reconstructed = np.empty_like(vectors)
    index.reconstruct_batch(np.arange(3, dtype=np.int64), reconstructed)
    np.testing.assert_array_equal(reconstructed, vectors)


def test_load_index_enables_direct_map_for_ivf_index(tmp_path: Path):
    """_load_index calls make_direct_map() on IndexIVF so reconstruct_batch works in-place."""
    rng = np.random.default_rng(7)
    vectors = rng.standard_normal((128, 16), dtype=np.float32)
    quantizer = faiss.IndexFlatL2(16)
    ivf_source = faiss.IndexIVFFlat(quantizer, 16, 4)
    ivf_source.train(vectors)
    ivf_source.add(vectors)
    # Serialized RVC IVF indexes default to NoMap (direct_map disabled on disk).
    index_file = tmp_path / "ivf_nomap.index"
    index_file.write_bytes(bytes(faiss.serialize_index(ivf_source)))

    pipeline = RVCPipeline.__new__(RVCPipeline)
    index = pipeline._load_index(index_file)

    assert index.ntotal == 128
    keys = np.array([127, 0, 42, 19], dtype=np.int64)
    dest = np.empty((keys.shape[0], 16), dtype=np.float32)
    index.reconstruct_batch(keys, dest)
    np.testing.assert_array_equal(dest, vectors[keys])


def test_load_index_raises_for_missing_file(tmp_path: Path):
    """A missing index file raises RuntimeError."""
    pipeline = RVCPipeline.__new__(RVCPipeline)

    with pytest.raises(RuntimeError):
        pipeline._load_index(tmp_path / "missing.index")


def test_load_index_streams_multi_chunk_index(tmp_path: Path):
    """_load_index streams indexes larger than BufferedIOReader's 1 MiB buffer without truncation."""
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((300, 1024), dtype=np.float32)  # > 1.2 MiB
    source = faiss.IndexFlatL2(1024)
    source.add(vectors)
    index_dir = tmp_path / "棗イロハ - UXAaArLBU43j"
    index_dir.mkdir(parents=True, exist_ok=True)
    index_file = index_dir / "large.index"
    index_file.write_bytes(bytes(faiss.serialize_index(source)))

    pipeline = RVCPipeline.__new__(RVCPipeline)
    index = pipeline._load_index(index_file)

    assert index.ntotal == 300
    reconstructed = np.empty_like(vectors)
    index.reconstruct_batch(np.arange(300, dtype=np.int64), reconstructed)
    np.testing.assert_array_equal(reconstructed, vectors)


def test_load_index_raises_for_corrupt_file(tmp_path: Path):
    """A corrupt index file wraps FAISS deserialization failures in RuntimeError."""
    corrupt_file = tmp_path / "corrupt.index"
    corrupt_file.write_bytes(b"not a valid faiss index")
    pipeline = RVCPipeline.__new__(RVCPipeline)

    with pytest.raises(RuntimeError, match="Failed to load index"):
        pipeline._load_index(corrupt_file)


def test_reconstruct_faiss_queries_leaves_unmatched_negative_keys_unblended():
    """Unmatched (-1) FAISS keys fall back to raw query features instead of reading out-of-bounds."""
    vectors = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype=np.float32)
    index = faiss.IndexFlatL2(2)
    index.add(vectors)

    queries = np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]], dtype=np.float32)
    i_buf = np.array([[2], [-1], [0]], dtype=np.int64)
    dest = np.full((3, 2), np.nan, dtype=np.float32)

    _reconstruct_faiss_queries(index, int(index.ntotal), i_buf, queries, dest)

    expected = np.array([[50.0, 60.0], [3.5, 4.5], [10.0, 20.0]], dtype=np.float32)
    np.testing.assert_array_equal(dest, expected)
