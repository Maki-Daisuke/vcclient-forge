"""In-graph INT8 (SQ8) FAISS index conversion, budget checks, external-data caching, and ONNX builder.

Supports static-shape `IndexIVFFlat` (`nprobe == 1`, `METRIC_L2`) and small `IndexFlat` (`METRIC_L2`)
indexes inside Boost Mode's monolithic ONNX session (`BoostFusedRunner`):
- Quantizes vectors per-dimension to signed `INT8` (`[-128, 127]`, ~1/4 of FP32 size) and stores
  64-byte aligned arrays in a shared binary file (`index_sq8_<hash>.bin` + `.meta.json`) inside
  `BoostOnnxCacheDir`.
- Enforces per-device memory budgets (10% of discrete VRAM or 5% of shared/host RAM, capped at
  512 MiB) plus cluster-skew guards so oversized or unsupported indexes fall back cleanly to
  index-free Boost Mode.
- Supports two table delivery modes over the same shared `.bin`:
  - `external_index_inputs=True` (`CUDA`, `TensorRT-RTX`): bound once as fixed GPU `OrtValue`
    graph inputs, avoiding TensorRT's `INT8` constant -> `Gather` restriction and engine bloat.
  - `external_index_inputs=False` (`DirectML`, `CPU`, `OpenVINO`, `MLX`, `WebGPU`): referenced via
    `TensorProto.EXTERNAL` initializers so multiple Boost `.onnx` variants share one `.bin`.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import onnx
from onnx import TensorProto, helper

from vcclient.logger import logger

from .data_types import DeviceConfig

if TYPE_CHECKING:
    import faiss

BOOST_INDEX_RECIPE_VERSION = "v1"
BOOST_INDEX_CACHE_MAX_ENTRIES = 2
BOOST_INDEX_DISCRETE_VRAM_FRACTION = 0.10
BOOST_INDEX_SHARED_RAM_FRACTION = 0.05
BOOST_INDEX_MIN_BUDGET_BYTES = 16 * 1024 * 1024
BOOST_INDEX_MAX_BYTES_CAP = 512 * 1024 * 1024
BOOST_INDEX_MAX_CLUSTER_LEN = 1024
BOOST_INDEX_MAX_CIDS_BYTES = 32 * 1024 * 1024
BOOST_INDEX_FLAT_MAX_VECTORS = 2048
_ALIGN_BYTES = 64
_FALLBACK_SYSTEM_RAM_BYTES = 8 * 1024 * 1024 * 1024

BoostIndexSkipReason = Literal["zero_ratio", "too_large", "unsupported"]
BoostIndexMode = Literal["ivf", "flat"]

_DTYPE_SPEC: dict[str, tuple[int, np.dtype[Any]]] = {
    "int8": (TensorProto.INT8, np.dtype(np.int8)),
    "float16": (TensorProto.FLOAT16, np.dtype(np.float16)),
    "float32": (TensorProto.FLOAT, np.dtype(np.float32)),
    "int32": (TensorProto.INT32, np.dtype(np.int32)),
}

_NP_TO_DTYPE_NAME: dict[np.dtype[Any], str] = {spec[1]: name for name, spec in _DTYPE_SPEC.items()}


@dataclass(frozen=True)
class BoostIndexTensorSpec:
    """Layout metadata for one tensor slice stored inside a shared SQ8 `.bin` file."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    length: int

    @property
    def onnx_dtype(self) -> int:
        return _DTYPE_SPEC[self.dtype][0]

    @property
    def numpy_dtype(self) -> np.dtype[Any]:
        return _DTYPE_SPEC[self.dtype][1]


@dataclass(frozen=True)
class BoostIndexArtifact:
    """Validated, cached SQ8 binary index ready to bind or reference from a Boost ONNX graph."""

    cache_key: str
    bin_path: Path
    meta_path: Path
    mode: BoostIndexMode
    ntotal: int
    dim: int
    nlist: int
    lmax: int
    total_bytes: int
    tensors: dict[str, BoostIndexTensorSpec]


def _default_cache_dir() -> Path:
    return Path(tempfile.gettempdir()) / "vcclient" / "boost_onnx_cache"


def _get_system_ram_bytes() -> int:
    """Return total physical host RAM in bytes across Windows, Linux, and macOS."""
    if sys.platform == "win32":
        try:

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                status = _MemoryStatusEx()
                status.dwLength = ctypes.sizeof(_MemoryStatusEx)
                if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    total = int(status.ullTotalPhys)
                    if total > 0:
                        return total
        except Exception as exc:
            logger.debug("GlobalMemoryStatusEx failed: %s", exc)
        return _FALLBACK_SYSTEM_RAM_BYTES

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            total = int(out)
            if total > 0:
                return total
        except Exception as exc:
            logger.debug("sysctl hw.memsize failed: %s", exc)

    sysconf = getattr(os, "sysconf", None)
    if callable(sysconf):
        try:
            pages = int(sysconf("SC_PHYS_PAGES"))
            page_size = int(sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_size > 0:
                return pages * page_size
        except OSError, ValueError:
            pass
    return _FALLBACK_SYSTEM_RAM_BYTES


def compute_boost_index_budget_bytes(device: DeviceConfig) -> int:
    """Compute the maximum SQ8 index byte budget allowed for `device`.

    Discrete GPUs with reported dedicated VRAM receive 10% of VRAM (clamped to 16..512 MiB).
    CPU, Apple Silicon unified memory (`mlx`), and shared-memory iGPUs receive 5% of host RAM
    (clamped to 16..512 MiB).
    """
    is_shared_memory = (
        device.is_cpu()
        or device.provider == "mlx"
        or device.metadata.get("discrete") is False
        or int(device.adapter_ram) <= 0
    )
    if is_shared_memory:
        raw_budget = int(_get_system_ram_bytes() * BOOST_INDEX_SHARED_RAM_FRACTION)
    else:
        raw_budget = int(int(device.adapter_ram) * BOOST_INDEX_DISCRETE_VRAM_FRACTION)
    return max(BOOST_INDEX_MIN_BUDGET_BYTES, min(BOOST_INDEX_MAX_BYTES_CAP, raw_budget))


def _aligned_size(nbytes: int) -> int:
    rem = nbytes % _ALIGN_BYTES
    return nbytes if rem == 0 else nbytes + (_ALIGN_BYTES - rem)


def _estimate_total_bin_bytes(tensor_byte_sizes: list[int]) -> int:
    total = 0
    for size in tensor_byte_sizes:
        total = _aligned_size(total) + size
    return total


def _file_fingerprint(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return (str(path.resolve()), int(st.st_size), int(st.st_mtime_ns))


def _compute_index_cache_key(index_path: Path, emb_channels: int) -> str:
    payload = {
        "version": BOOST_INDEX_RECIPE_VERSION,
        "index": _file_fingerprint(index_path),
        "emb_channels": emb_channels,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _load_cached_artifact(
    cache_key: str,
    bin_path: Path,
    meta_path: Path,
    *,
    emb_channels: int,
) -> BoostIndexArtifact | None:
    if not bin_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") != BOOST_INDEX_RECIPE_VERSION or meta.get("cache_key") != cache_key:
            return None
        if int(meta["dim"]) != emb_channels:
            return None
        mode = meta["mode"]
        if mode not in ("ivf", "flat"):
            return None
        total_bytes = int(meta["total_bytes"])
        if int(bin_path.stat().st_size) != total_bytes:
            return None
        tensors: dict[str, BoostIndexTensorSpec] = {}
        for name, item in meta["tensors"].items():
            dtype = str(item["dtype"])
            if dtype not in _DTYPE_SPEC:
                return None
            shape = tuple(int(dim) for dim in item["shape"])
            offset = int(item["offset"])
            length = int(item["length"])
            if offset < 0 or length < 0 or offset + length > total_bytes:
                return None
            tensors[name] = BoostIndexTensorSpec(
                name=name,
                dtype=dtype,
                shape=shape,
                offset=offset,
                length=length,
            )
        return BoostIndexArtifact(
            cache_key=cache_key,
            bin_path=bin_path,
            meta_path=meta_path,
            mode=cast(BoostIndexMode, mode),
            ntotal=int(meta["ntotal"]),
            dim=int(meta["dim"]),
            nlist=int(meta["nlist"]),
            lmax=int(meta["lmax"]),
            total_bytes=total_bytes,
            tensors=tensors,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logger.debug("Ignoring stale or invalid Boost SQ8 index cache %s: %s", meta_path.name, exc)
        return None


def _write_sq8_artifact_atomic(
    *,
    cache_key: str,
    bin_path: Path,
    meta_path: Path,
    mode: BoostIndexMode,
    ntotal: int,
    dim: int,
    nlist: int,
    lmax: int,
    arrays: dict[str, np.ndarray],
) -> BoostIndexArtifact:
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = bin_path.parent / f".{bin_path.name}.{uuid.uuid4().hex}.tmp"
    tmp_meta = meta_path.parent / f".{meta_path.name}.{uuid.uuid4().hex}.tmp"
    tensors: dict[str, BoostIndexTensorSpec] = {}
    offset = 0
    try:
        with tmp_bin.open("wb") as fh:
            for name, arr in arrays.items():
                contig = np.ascontiguousarray(arr)
                dtype_name = _NP_TO_DTYPE_NAME[contig.dtype]
                aligned = _aligned_size(offset)
                if aligned > offset:
                    fh.write(b"\x00" * (aligned - offset))
                    offset = aligned
                raw = memoryview(contig).cast("B")
                fh.write(raw)
                length = len(raw)
                tensors[name] = BoostIndexTensorSpec(
                    name=name,
                    dtype=dtype_name,
                    shape=tuple(int(d) for d in contig.shape),
                    offset=offset,
                    length=length,
                )
                offset += length
        meta_payload = {
            "version": BOOST_INDEX_RECIPE_VERSION,
            "cache_key": cache_key,
            "mode": mode,
            "ntotal": ntotal,
            "dim": dim,
            "nlist": nlist,
            "lmax": lmax,
            "total_bytes": offset,
            "tensors": {
                name: {
                    "dtype": spec.dtype,
                    "shape": list(spec.shape),
                    "offset": spec.offset,
                    "length": spec.length,
                }
                for name, spec in tensors.items()
            },
        }
        tmp_meta.write_text(json.dumps(meta_payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_bin, bin_path)
        os.replace(tmp_meta, meta_path)
    finally:
        for tmp in (tmp_bin, tmp_meta):
            if tmp.exists():
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
    return BoostIndexArtifact(
        cache_key=cache_key,
        bin_path=bin_path,
        meta_path=meta_path,
        mode=mode,
        ntotal=ntotal,
        dim=dim,
        nlist=nlist,
        lmax=lmax,
        total_bytes=offset,
        tensors=tensors,
    )


def _read_faiss_index(index_path: Path) -> faiss.Index:
    """Read a FAISS index via Python file I/O to support non-ASCII Windows paths."""
    import faiss

    with index_path.open("rb") as fh:
        callback_reader = cast(
            faiss.IOReader,
            faiss.PyCallbackIOReader(fh.read),  # type: ignore[attr-defined]
        )
        buffered_reader = faiss.BufferedIOReader(callback_reader)
        return faiss.read_index(buffered_reader)


def _quantize_vectors_sq8(
    vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `[N, D]` FP32 vectors per dimension to signed `INT8` (`[-128, 127]`).

    Returns `(v_i8, v_bias, vscale, vzero)` where `v_hat = v_i8.astype(f32) * vscale + vzero`
    and `v_bias = -0.5 * sum(v_hat^2, axis=1)`.
    """
    vmin = vecs.min(axis=0).astype(np.float32)
    vmax = vecs.max(axis=0).astype(np.float32)
    span = vmax - vmin
    vscale = np.where(span > np.float32(1e-12), span / np.float32(255.0), np.float32(1.0)).astype(np.float32)
    vzero = (vmin + np.float32(128.0) * vscale).astype(np.float32)

    ntotal, dim = vecs.shape
    v_i8 = np.empty((ntotal, dim), dtype=np.int8)
    v_bias = np.empty((ntotal,), dtype=np.float32)
    # Chunk quantization to keep peak temporary memory small on large indexes (e.g. 300k x 768).
    chunk_rows = 16384
    for start in range(0, ntotal, chunk_rows):
        end = min(ntotal, start + chunk_rows)
        block = vecs[start:end]
        q_i32 = np.clip(np.rint((block - vmin) / vscale), 0.0, 255.0).astype(np.int32) - 128
        block_i8 = q_i32.astype(np.int8)
        v_i8[start:end] = block_i8
        v_hat = block_i8.astype(np.float32) * vscale + vzero
        v_bias[start:end] = np.float32(-0.5) * np.einsum("ij,ij->i", v_hat, v_hat, dtype=np.float32)
    return v_i8, v_bias, vscale, vzero


def _validate_artifact_against_budget(
    artifact: BoostIndexArtifact,
    budget_bytes: int,
) -> BoostIndexSkipReason | None:
    if artifact.mode == "ivf":
        if artifact.lmax <= 0 or artifact.lmax > BOOST_INDEX_MAX_CLUSTER_LEN:
            return "too_large"
        c_ids_spec = artifact.tensors.get("__idx_c_ids")
        if c_ids_spec is None or c_ids_spec.length > BOOST_INDEX_MAX_CIDS_BYTES:
            return "too_large"
    elif artifact.ntotal > BOOST_INDEX_FLAT_MAX_VECTORS:
        return "too_large"
    if artifact.total_bytes > budget_bytes:
        return "too_large"
    return None


def resolve_boost_index_for_device(
    index_path: Path,
    *,
    device: DeviceConfig,
    emb_channels: int,
    cache_dir: Path | None = None,
) -> tuple[BoostIndexArtifact | None, BoostIndexSkipReason | None]:
    """Validate and convert/reuse a FAISS `.index` as a shared SQ8 binary artifact for `device`.

    Returns `(artifact, None)` when eligible, or `(None, "too_large" | "unsupported")` otherwise.
    """
    if not index_path.is_file():
        return (None, "unsupported")

    budget_bytes = compute_boost_index_budget_bytes(device)
    file_size = int(index_path.stat().st_size)
    if file_size > budget_bytes * 5:
        logger.info(
            "Skipping Boost in-graph index for %s: file size %.1f MiB exceeds device budget %.1f MiB (%s).",
            index_path.name,
            file_size / (1024 * 1024),
            budget_bytes / (1024 * 1024),
            device.canonical_id,
        )
        return (None, "too_large")

    target_dir = _default_cache_dir() if cache_dir is None else cache_dir
    cache_key = _compute_index_cache_key(index_path, emb_channels)
    bin_path = target_dir / f"index_sq8_{cache_key}.bin"
    meta_path = target_dir / f"index_sq8_{cache_key}.meta.json"

    cached = _load_cached_artifact(cache_key, bin_path, meta_path, emb_channels=emb_channels)
    if cached is not None:
        skip = _validate_artifact_against_budget(cached, budget_bytes)
        if skip is not None:
            logger.info(
                "Skipping cached Boost SQ8 index %s (%.1f MiB) for %s: budget %.1f MiB.",
                bin_path.name,
                cached.total_bytes / (1024 * 1024),
                device.canonical_id,
                budget_bytes / (1024 * 1024),
            )
            return (None, skip)
        try:
            os.utime(bin_path, None)
            os.utime(meta_path, None)
        except OSError:
            pass
        return (cached, None)

    import faiss

    try:
        raw_index = _read_faiss_index(index_path)
        index = faiss.downcast_index(raw_index)  # type: ignore[attr-defined]
    except Exception as exc:
        logger.warning("Failed to inspect FAISS index %s for Boost Mode: %s", index_path.name, exc)
        return (None, "unsupported")

    ntotal = int(index.ntotal)
    dim = int(index.d)
    if ntotal <= 0 or dim != emb_channels or int(index.metric_type) != int(faiss.METRIC_L2):
        logger.info(
            "Skipping Boost in-graph index for %s: unsupported metadata (ntotal=%d, dim=%d, expected_dim=%d, metric=%s).",
            index_path.name,
            ntotal,
            dim,
            emb_channels,
            index.metric_type,
        )
        return (None, "unsupported")

    if isinstance(index, faiss.IndexIVFFlat):
        if int(index.nprobe) != 1:
            logger.info(
                "Skipping Boost in-graph index for %s: unsupported nprobe=%d (only nprobe=1 is supported).",
                index_path.name,
                int(index.nprobe),
            )
            return (None, "unsupported")
        nlist = int(index.nlist)
        invlists = index.invlists
        if nlist <= 0 or invlists is None:
            return (None, "unsupported")
        list_sizes = [int(invlists.list_size(c)) for c in range(nlist)]
        lmax = max(list_sizes, default=0)
        actual_total = sum(list_sizes)
        if lmax <= 0 or actual_total <= 0:
            return (None, "unsupported")
        if lmax > BOOST_INDEX_MAX_CLUSTER_LEN:
            logger.info(
                "Skipping Boost in-graph index for %s: max cluster size %d exceeds limit %d.",
                index_path.name,
                lmax,
                BOOST_INDEX_MAX_CLUSTER_LEN,
            )
            return (None, "too_large")
        c_ids_bytes = nlist * lmax * 4
        if c_ids_bytes > BOOST_INDEX_MAX_CIDS_BYTES:
            logger.info(
                "Skipping Boost in-graph index for %s: cluster ID table %.1f MiB exceeds limit %.1f MiB.",
                index_path.name,
                c_ids_bytes / (1024 * 1024),
                BOOST_INDEX_MAX_CIDS_BYTES / (1024 * 1024),
            )
            return (None, "too_large")
        est_bytes = _estimate_total_bin_bytes(
            [
                (actual_total + 1) * dim * 1,  # __idx_V
                (actual_total + 1) * 4,  # __idx_v_bias
                dim * 4,  # __idx_vscale
                dim * 4,  # __idx_vzero
                dim * nlist * 2,  # __idx_CT16
                nlist * 4,  # __idx_c_bias
                c_ids_bytes,  # __idx_c_ids
            ]
        )
        if est_bytes > budget_bytes:
            logger.info(
                "Skipping Boost in-graph index for %s: SQ8 size %.1f MiB exceeds device budget %.1f MiB (%s).",
                index_path.name,
                est_bytes / (1024 * 1024),
                budget_bytes / (1024 * 1024),
                device.canonical_id,
            )
            return (None, "too_large")

        raw_vecs = np.empty((actual_total, dim), dtype=np.float32)
        c_ids = np.full((nlist, lmax), actual_total, dtype=np.int32)
        cursor = 0
        for c, sz in enumerate(list_sizes):
            if sz == 0:
                continue
            codes_ptr = invlists.get_codes(c)
            try:
                cluster_vecs = (
                    faiss.rev_swig_ptr(codes_ptr, sz * dim * 4)  # type: ignore[attr-defined]
                    .view(np.float32)
                    .reshape(sz, dim)
                )
                np.copyto(raw_vecs[cursor : cursor + sz], cluster_vecs)
            finally:
                invlists.release_codes(c, codes_ptr)
            c_ids[c, :sz] = np.arange(cursor, cursor + sz, dtype=np.int32)
            cursor += sz

        centroids = np.ascontiguousarray(index.quantizer.reconstruct_n(0, nlist), dtype=np.float32)
        v_i8_body, v_bias_body, vscale, vzero = _quantize_vectors_sq8(raw_vecs)
        del raw_vecs

        v_i8 = np.zeros((actual_total + 1, dim), dtype=np.int8)
        v_i8[:actual_total] = v_i8_body
        del v_i8_body

        v_bias = np.empty((actual_total + 1,), dtype=np.float32)
        v_bias[:actual_total] = v_bias_body
        v_bias[actual_total] = np.float32(-1e30)
        del v_bias_body

        ct16 = np.ascontiguousarray(centroids.T.astype(np.float16))
        c_bias = (np.float32(-0.5) * np.einsum("ij,ij->i", centroids, centroids, dtype=np.float32)).reshape(1, nlist)

        artifact = _write_sq8_artifact_atomic(
            cache_key=cache_key,
            bin_path=bin_path,
            meta_path=meta_path,
            mode="ivf",
            ntotal=actual_total,
            dim=dim,
            nlist=nlist,
            lmax=lmax,
            arrays={
                "__idx_V": v_i8,
                "__idx_v_bias": v_bias,
                "__idx_vscale": vscale,
                "__idx_vzero": vzero,
                "__idx_CT16": ct16,
                "__idx_c_bias": c_bias,
                "__idx_c_ids": c_ids,
            },
        )
        logger.info(
            "Built Boost SQ8 IVF index cache %s (ntotal=%d, dim=%d, nlist=%d, lmax=%d, size=%.2f MiB, budget=%.1f MiB).",
            bin_path.name,
            actual_total,
            dim,
            nlist,
            lmax,
            artifact.total_bytes / (1024 * 1024),
            budget_bytes / (1024 * 1024),
        )
        return (artifact, None)

    if isinstance(index, faiss.IndexFlat):
        if ntotal > BOOST_INDEX_FLAT_MAX_VECTORS:
            logger.info(
                "Skipping Boost in-graph Flat index for %s: ntotal=%d exceeds limit %d.",
                index_path.name,
                ntotal,
                BOOST_INDEX_FLAT_MAX_VECTORS,
            )
            return (None, "too_large")
        est_bytes = _estimate_total_bin_bytes(
            [
                ntotal * dim * 1,  # __idx_V
                ntotal * 4,  # __idx_v_bias
                dim * 4,  # __idx_vscale
                dim * 4,  # __idx_vzero
            ]
        )
        if est_bytes > budget_bytes:
            return (None, "too_large")

        raw_vecs = np.ascontiguousarray(index.reconstruct_n(0, ntotal), dtype=np.float32)
        v_i8_flat, v_bias_1d, vscale, vzero = _quantize_vectors_sq8(raw_vecs)
        del raw_vecs
        v_bias_flat = v_bias_1d.reshape(1, ntotal)

        artifact = _write_sq8_artifact_atomic(
            cache_key=cache_key,
            bin_path=bin_path,
            meta_path=meta_path,
            mode="flat",
            ntotal=ntotal,
            dim=dim,
            nlist=0,
            lmax=0,
            arrays={
                "__idx_V": v_i8_flat,
                "__idx_v_bias": v_bias_flat,
                "__idx_vscale": vscale,
                "__idx_vzero": vzero,
            },
        )
        logger.info(
            "Built Boost SQ8 Flat index cache %s (ntotal=%d, dim=%d, size=%.2f MiB).",
            bin_path.name,
            ntotal,
            dim,
            artifact.total_bytes / (1024 * 1024),
        )
        return (artifact, None)

    logger.info(
        "Skipping Boost in-graph index for %s: unsupported FAISS index class %s.",
        index_path.name,
        type(index).__name__,
    )
    return (None, "unsupported")


def load_boost_index_arrays(artifact: BoostIndexArtifact) -> dict[str, np.ndarray]:
    """Load all SQ8 index arrays from `artifact.bin_path` as contiguous NumPy arrays."""
    arrays: dict[str, np.ndarray] = {}
    with artifact.bin_path.open("rb") as fh:
        for name, spec in artifact.tensors.items():
            fh.seek(spec.offset)
            raw = fh.read(spec.length)
            if len(raw) != spec.length:
                raise OSError(f"Truncated SQ8 index cache {artifact.bin_path.name} for tensor {name}.")
            arrays[name] = np.frombuffer(raw, dtype=spec.numpy_dtype).reshape(spec.shape).copy()
    return arrays


def make_external_tensor_proto(
    name: str,
    bin_name: str,
    offset: int,
    length: int,
    shape: tuple[int, ...],
    onnx_dtype: int,
) -> TensorProto:
    """Create an external-data `TensorProto` referencing `(bin_name, offset, length)` without copying bytes."""
    tensor = TensorProto()
    tensor.name = name
    tensor.data_type = onnx_dtype
    tensor.dims.extend(int(d) for d in shape)
    tensor.data_location = TensorProto.EXTERNAL
    for key, val in (("location", bin_name), ("offset", str(offset)), ("length", str(length))):
        entry = tensor.external_data.add()
        entry.key = key
        entry.value = val
    return tensor


def append_boost_index_nodes(
    nodes: list[onnx.NodeProto],
    inits: list[TensorProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    *,
    artifact: BoostIndexArtifact,
    input_name: str,
    output_name: str,
    emb_out_frames: int,
    query_len: int,
    apply_fp16_patch: bool,
    external_index_inputs: bool,
    prefix: str = "__idx",
) -> None:
    """Splice static SQ8 IVF/Flat retrieval, rolling history, and valid-mask blending into a Boost graph."""
    dim = artifact.dim
    eff_q = min(emb_out_frames, max(1, query_len))
    rem = emb_out_frames - eff_q

    inputs.extend(
        [
            helper.make_tensor_value_info("prev_retr_feats", TensorProto.FLOAT, [1, emb_out_frames, dim]),
            helper.make_tensor_value_info("retr_valid_mask", TensorProto.FLOAT, [1, emb_out_frames, 1]),
            helper.make_tensor_value_info("index_ratio", TensorProto.FLOAT, [1]),
        ]
    )
    outputs.append(helper.make_tensor_value_info("next_retr_feats", TensorProto.FLOAT, [1, emb_out_frames, dim]))

    for name, spec in artifact.tensors.items():
        if external_index_inputs:
            inputs.append(helper.make_tensor_value_info(name, spec.onnx_dtype, list(spec.shape)))
        else:
            inits.append(
                make_external_tensor_proto(
                    name=name,
                    bin_name=artifact.bin_path.name,
                    offset=spec.offset,
                    length=spec.length,
                    shape=spec.shape,
                    onnx_dtype=spec.onnx_dtype,
                )
            )

    inits.extend(
        [
            helper.make_tensor(f"{prefix}_q2d_shape", TensorProto.INT64, [2], [eff_q, dim]),
            helper.make_tensor(f"{prefix}_tail3d_shape", TensorProto.INT64, [3], [1, eff_q, dim]),
        ]
    )

    if rem == 0:
        nodes.append(
            helper.make_node("Reshape", [input_name, f"{prefix}_q2d_shape"], [f"{prefix}_q"], name=f"{prefix}_q_flat")
        )
    else:
        inits.extend(
            [
                helper.make_tensor(f"{prefix}_q_start", TensorProto.INT64, [1], [rem]),
                helper.make_tensor(f"{prefix}_q_end", TensorProto.INT64, [1], [emb_out_frames]),
                helper.make_tensor(f"{prefix}_ax1", TensorProto.INT64, [1], [1]),
            ]
        )
        nodes.extend(
            [
                helper.make_node(
                    "Slice",
                    [input_name, f"{prefix}_q_start", f"{prefix}_q_end", f"{prefix}_ax1"],
                    [f"{prefix}_q3d"],
                    name=f"{prefix}_q_slice",
                ),
                helper.make_node(
                    "Reshape",
                    [f"{prefix}_q3d", f"{prefix}_q2d_shape"],
                    [f"{prefix}_q"],
                    name=f"{prefix}_q_flat",
                ),
            ]
        )

    if artifact.mode == "ivf":
        lmax = artifact.lmax
        if apply_fp16_patch:
            nodes.extend(
                [
                    helper.make_node(
                        "Cast", [f"{prefix}_q"], [f"{prefix}_q16"], to=TensorProto.FLOAT16, name=f"{prefix}_q_f16"
                    ),
                    helper.make_node(
                        "MatMul", [f"{prefix}_q16", "__idx_CT16"], [f"{prefix}_cdot16"], name=f"{prefix}_c_mm"
                    ),
                    helper.make_node(
                        "Cast",
                        [f"{prefix}_cdot16"],
                        [f"{prefix}_cdot"],
                        to=TensorProto.FLOAT,
                        name=f"{prefix}_c_f32",
                    ),
                ]
            )
        else:
            nodes.extend(
                [
                    helper.make_node(
                        "Cast", ["__idx_CT16"], [f"{prefix}_ct32"], to=TensorProto.FLOAT, name=f"{prefix}_ct_f32"
                    ),
                    helper.make_node(
                        "MatMul", [f"{prefix}_q", f"{prefix}_ct32"], [f"{prefix}_cdot"], name=f"{prefix}_c_mm"
                    ),
                ]
            )

        inits.extend(
            [
                helper.make_tensor(f"{prefix}_unsq_ax1", TensorProto.INT64, [1], [1]),
                helper.make_tensor(f"{prefix}_fdot_shape", TensorProto.INT64, [2], [eff_q, lmax]),
                helper.make_tensor(f"{prefix}_lmax_i64", TensorProto.INT64, [], [lmax]),
                helper.make_tensor(f"{prefix}_flat1d_shape", TensorProto.INT64, [1], [-1]),
            ]
        )

        nodes.extend(
            [
                helper.make_node(
                    "Add", [f"{prefix}_cdot", "__idx_c_bias"], [f"{prefix}_c_scores"], name=f"{prefix}_c_bias_add"
                ),
                helper.make_node(
                    "ArgMax",
                    [f"{prefix}_c_scores"],
                    [f"{prefix}_best_c"],
                    axis=1,
                    keepdims=0,
                    name=f"{prefix}_c_argmax",
                ),
                helper.make_node(
                    "Gather",
                    ["__idx_c_ids", f"{prefix}_best_c"],
                    [f"{prefix}_cand_ids"],
                    axis=0,
                    name=f"{prefix}_g_cids",
                ),
                helper.make_node(
                    "Gather",
                    ["__idx_V", f"{prefix}_cand_ids"],
                    [f"{prefix}_cand_i8"],
                    axis=0,
                    name=f"{prefix}_g_cand",
                ),
                helper.make_node(
                    "Cast",
                    [f"{prefix}_cand_i8"],
                    [f"{prefix}_cand_f32"],
                    to=TensorProto.FLOAT,
                    name=f"{prefix}_cand_f32",
                ),
                helper.make_node(
                    "Mul",
                    [f"{prefix}_cand_f32", "__idx_vscale"],
                    [f"{prefix}_cand_scaled"],
                    name=f"{prefix}_cand_scale",
                ),
                helper.make_node(
                    "Add",
                    [f"{prefix}_cand_scaled", "__idx_vzero"],
                    [f"{prefix}_cand_vecs"],
                    name=f"{prefix}_cand_zero",
                ),
                helper.make_node(
                    "Unsqueeze",
                    [f"{prefix}_q", f"{prefix}_unsq_ax1"],
                    [f"{prefix}_q_exp"],
                    name=f"{prefix}_q_unsq",
                ),
                helper.make_node(
                    "Transpose",
                    [f"{prefix}_cand_vecs"],
                    [f"{prefix}_cand_t"],
                    perm=[0, 2, 1],
                    name=f"{prefix}_cand_tr",
                ),
            ]
        )

        if apply_fp16_patch:
            nodes.extend(
                [
                    helper.make_node(
                        "Cast",
                        [f"{prefix}_q_exp"],
                        [f"{prefix}_q_exp16"],
                        to=TensorProto.FLOAT16,
                        name=f"{prefix}_qexp_f16",
                    ),
                    helper.make_node(
                        "Cast",
                        [f"{prefix}_cand_t"],
                        [f"{prefix}_cand_t16"],
                        to=TensorProto.FLOAT16,
                        name=f"{prefix}_candt_f16",
                    ),
                    helper.make_node(
                        "MatMul",
                        [f"{prefix}_q_exp16", f"{prefix}_cand_t16"],
                        [f"{prefix}_fdot16"],
                        name=f"{prefix}_f_mm",
                    ),
                    helper.make_node(
                        "Cast",
                        [f"{prefix}_fdot16"],
                        [f"{prefix}_fdot3d"],
                        to=TensorProto.FLOAT,
                        name=f"{prefix}_f_f32",
                    ),
                ]
            )
        else:
            nodes.append(
                helper.make_node(
                    "MatMul",
                    [f"{prefix}_q_exp", f"{prefix}_cand_t"],
                    [f"{prefix}_fdot3d"],
                    name=f"{prefix}_f_mm",
                )
            )

        nodes.extend(
            [
                helper.make_node(
                    "Reshape",
                    [f"{prefix}_fdot3d", f"{prefix}_fdot_shape"],
                    [f"{prefix}_fdot"],
                    name=f"{prefix}_fdot_2d",
                ),
                helper.make_node(
                    "Gather",
                    ["__idx_v_bias", f"{prefix}_cand_ids"],
                    [f"{prefix}_fbias"],
                    axis=0,
                    name=f"{prefix}_g_vbias",
                ),
                helper.make_node(
                    "Add", [f"{prefix}_fdot", f"{prefix}_fbias"], [f"{prefix}_f_scores"], name=f"{prefix}_f_bias_add"
                ),
                helper.make_node(
                    "ArgMax",
                    [f"{prefix}_f_scores"],
                    [f"{prefix}_local_idx"],
                    axis=1,
                    keepdims=0,
                    name=f"{prefix}_f_argmax",
                ),
                # Pick winning vector ID with 1D Gather instead of GatherElements for universal EP compatibility.
                helper.make_node(
                    "Mul",
                    [f"{prefix}_best_c", f"{prefix}_lmax_i64"],
                    [f"{prefix}_c_off"],
                    name=f"{prefix}_c_off",
                ),
                helper.make_node(
                    "Add",
                    [f"{prefix}_c_off", f"{prefix}_local_idx"],
                    [f"{prefix}_flat_off"],
                    name=f"{prefix}_flat_off",
                ),
                helper.make_node(
                    "Reshape",
                    ["__idx_c_ids", f"{prefix}_flat1d_shape"],
                    [f"{prefix}_c_ids_flat"],
                    name=f"{prefix}_cids_flat",
                ),
                helper.make_node(
                    "Gather",
                    [f"{prefix}_c_ids_flat", f"{prefix}_flat_off"],
                    [f"{prefix}_win_id"],
                    axis=0,
                    name=f"{prefix}_g_win_id",
                ),
                helper.make_node(
                    "Gather",
                    ["__idx_V", f"{prefix}_win_id"],
                    [f"{prefix}_win_i8"],
                    axis=0,
                    name=f"{prefix}_g_win",
                ),
                helper.make_node(
                    "Cast",
                    [f"{prefix}_win_i8"],
                    [f"{prefix}_win_f32"],
                    to=TensorProto.FLOAT,
                    name=f"{prefix}_win_f32",
                ),
                helper.make_node(
                    "Mul",
                    [f"{prefix}_win_f32", "__idx_vscale"],
                    [f"{prefix}_win_scaled"],
                    name=f"{prefix}_win_scale",
                ),
                helper.make_node(
                    "Add",
                    [f"{prefix}_win_scaled", "__idx_vzero"],
                    [f"{prefix}_win_vecs"],
                    name=f"{prefix}_win_zero",
                ),
                helper.make_node(
                    "Reshape",
                    [f"{prefix}_win_vecs", f"{prefix}_tail3d_shape"],
                    [f"{prefix}_retr_tail"],
                    name=f"{prefix}_tail_3d",
                ),
            ]
        )
    else:
        nodes.extend(
            [
                helper.make_node(
                    "Cast", ["__idx_V"], [f"{prefix}_v_f32"], to=TensorProto.FLOAT, name=f"{prefix}_v_f32"
                ),
                helper.make_node(
                    "Mul", [f"{prefix}_v_f32", "__idx_vscale"], [f"{prefix}_v_scaled"], name=f"{prefix}_v_scale"
                ),
                helper.make_node(
                    "Add", [f"{prefix}_v_scaled", "__idx_vzero"], [f"{prefix}_v_hat"], name=f"{prefix}_v_zero"
                ),
                helper.make_node(
                    "Transpose", [f"{prefix}_v_hat"], [f"{prefix}_v_hat_t"], perm=[1, 0], name=f"{prefix}_v_tr"
                ),
            ]
        )
        if apply_fp16_patch:
            nodes.extend(
                [
                    helper.make_node(
                        "Cast", [f"{prefix}_q"], [f"{prefix}_q16"], to=TensorProto.FLOAT16, name=f"{prefix}_q_f16"
                    ),
                    helper.make_node(
                        "Cast",
                        [f"{prefix}_v_hat_t"],
                        [f"{prefix}_vt16"],
                        to=TensorProto.FLOAT16,
                        name=f"{prefix}_vt_f16",
                    ),
                    helper.make_node(
                        "MatMul", [f"{prefix}_q16", f"{prefix}_vt16"], [f"{prefix}_dot16"], name=f"{prefix}_f_mm"
                    ),
                    helper.make_node(
                        "Cast", [f"{prefix}_dot16"], [f"{prefix}_dot"], to=TensorProto.FLOAT, name=f"{prefix}_f_f32"
                    ),
                ]
            )
        else:
            nodes.append(
                helper.make_node(
                    "MatMul", [f"{prefix}_q", f"{prefix}_v_hat_t"], [f"{prefix}_dot"], name=f"{prefix}_f_mm"
                )
            )
        nodes.extend(
            [
                helper.make_node(
                    "Add", [f"{prefix}_dot", "__idx_v_bias"], [f"{prefix}_scores"], name=f"{prefix}_bias_add"
                ),
                helper.make_node(
                    "ArgMax",
                    [f"{prefix}_scores"],
                    [f"{prefix}_best_id"],
                    axis=1,
                    keepdims=0,
                    name=f"{prefix}_argmax",
                ),
                helper.make_node(
                    "Gather",
                    [f"{prefix}_v_hat", f"{prefix}_best_id"],
                    [f"{prefix}_win_vecs"],
                    axis=0,
                    name=f"{prefix}_g_win",
                ),
                helper.make_node(
                    "Reshape",
                    [f"{prefix}_win_vecs", f"{prefix}_tail3d_shape"],
                    [f"{prefix}_retr_tail"],
                    name=f"{prefix}_tail_3d",
                ),
            ]
        )

    if rem == 0:
        inits.append(helper.make_tensor(f"{prefix}_zero_f32", TensorProto.FLOAT, [], [0.0]))
        nodes.extend(
            [
                helper.make_node(
                    "Mul", ["prev_retr_feats", f"{prefix}_zero_f32"], [f"{prefix}_prev_zero"], name=f"{prefix}_p_zero"
                ),
                helper.make_node(
                    "Add", [f"{prefix}_prev_zero", f"{prefix}_retr_tail"], ["next_retr_feats"], name=f"{prefix}_roll"
                ),
            ]
        )
    else:
        inits.extend(
            [
                helper.make_tensor(f"{prefix}_p_start", TensorProto.INT64, [1], [eff_q]),
                helper.make_tensor(f"{prefix}_p_end", TensorProto.INT64, [1], [emb_out_frames]),
            ]
        )
        nodes.extend(
            [
                helper.make_node(
                    "Slice",
                    ["prev_retr_feats", f"{prefix}_p_start", f"{prefix}_p_end", f"{prefix}_ax1"],
                    [f"{prefix}_prev_shift"],
                    name=f"{prefix}_prev_slice",
                ),
                helper.make_node(
                    "Concat",
                    [f"{prefix}_prev_shift", f"{prefix}_retr_tail"],
                    ["next_retr_feats"],
                    axis=1,
                    name=f"{prefix}_roll_concat",
                ),
            ]
        )

    nodes.extend(
        [
            helper.make_node("Sub", ["next_retr_feats", input_name], [f"{prefix}_diff"], name=f"{prefix}_blend_sub"),
            helper.make_node(
                "Mul", ["retr_valid_mask", "index_ratio"], [f"{prefix}_eff_ratio"], name=f"{prefix}_blend_mask"
            ),
            helper.make_node(
                "Mul", [f"{prefix}_diff", f"{prefix}_eff_ratio"], [f"{prefix}_delta"], name=f"{prefix}_blend_mul"
            ),
            helper.make_node("Add", [input_name, f"{prefix}_delta"], [output_name], name=f"{prefix}_blend_add"),
        ]
    )


__all__ = [
    "BOOST_INDEX_CACHE_MAX_ENTRIES",
    "BOOST_INDEX_DISCRETE_VRAM_FRACTION",
    "BOOST_INDEX_FLAT_MAX_VECTORS",
    "BOOST_INDEX_MAX_BYTES_CAP",
    "BOOST_INDEX_MAX_CIDS_BYTES",
    "BOOST_INDEX_MAX_CLUSTER_LEN",
    "BOOST_INDEX_MIN_BUDGET_BYTES",
    "BOOST_INDEX_RECIPE_VERSION",
    "BOOST_INDEX_SHARED_RAM_FRACTION",
    "BoostIndexArtifact",
    "BoostIndexMode",
    "BoostIndexSkipReason",
    "BoostIndexTensorSpec",
    "append_boost_index_nodes",
    "compute_boost_index_budget_bytes",
    "load_boost_index_arrays",
    "make_external_tensor_proto",
    "resolve_boost_index_for_device",
]
