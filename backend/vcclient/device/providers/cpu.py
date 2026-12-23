from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import onnx
import onnxruntime

from vcclient.logger import logger

MAX_CPU_INTRA_OP_THREADS = 8
CpuOnnxCacheDir = Path(tempfile.gettempdir()) / "vcclient" / "cpu_onnx_cache"
CPU_EMBEDDER_QUANT_VERSION = "v1"
CPU_EMBEDDER_CACHE_MAX_ENTRIES = 2


def get_default_cpu_intra_op_num_threads() -> int:
    """Return default intra-op thread count for CPUExecutionProvider sessions.

    Capped at `MAX_CPU_INTRA_OP_THREADS` (`8`), where RVC's `batch=1` fine-grained operator
    parallelism saturates and client CPU single-L3 / P-core clusters peak.
    """
    return max(1, min(MAX_CPU_INTRA_OP_THREADS, (os.cpu_count() or 2) // 2))


def configure_cpu_session_options(
    so: onnxruntime.SessionOptions,
    *,
    allow_spinning: bool = False,
) -> None:
    """Configure SessionOptions tuned for CPU inference."""
    so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = get_default_cpu_intra_op_num_threads()
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")


def resolve_cpu_provider() -> tuple[list[str], list[dict[str, Any]]]:
    """Return default CPUExecutionProvider configuration."""
    return ["CPUExecutionProvider"], [{}]


def _is_quantizable_hubert_embedder(model: onnx.ModelProto) -> bool:
    has_feature_extractor = any("feature_extractor" in (n.name or "") for n in model.graph.node)
    has_matmul = any(n.op_type == "MatMul" for n in model.graph.node)
    return has_feature_extractor and has_matmul


def _evict_cpu_embedder_cache_lru(cache_dir: Path, keep_path: Path, max_entries: int) -> None:
    if max_entries < 1 or not cache_dir.is_dir():
        return
    entries: list[tuple[int, Path]] = []
    for entry in cache_dir.glob("embedder_quint8_*.onnx"):
        if entry == keep_path:
            continue
        try:
            entries.append((int(entry.stat().st_mtime_ns), entry))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0])
    while len(entries) >= max_entries:
        _, oldest = entries.pop(0)
        try:
            oldest.unlink(missing_ok=True)
            logger.debug("Evicted old CPU QUInt8 embedder cache: %s", oldest.name)
        except OSError:
            continue


def resolve_or_build_cpu_embedder_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path | None = None,
    max_entries: int = CPU_EMBEDDER_CACHE_MAX_ENTRIES,
) -> Path | str | bytes:
    """Return a cached per-channel QUInt8 dynamic-quantized ONNX path for HuBERT/ContentVec embedders on CPU."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    target_dir = CpuOnnxCacheDir if cache_dir is None else cache_dir
    if isinstance(model_source, bytes):
        model = onnx.load_model_from_string(model_source)
        if not _is_quantizable_hubert_embedder(model):
            return model_source
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_path = Path(tmp_dir) / "embedder_in.onnx"
            out_path = Path(tmp_dir) / "embedder_out.onnx"
            in_path.write_bytes(model_source)
            quantize_dynamic(
                str(in_path),
                str(out_path),
                op_types_to_quantize=["MatMul"],
                per_channel=True,
                weight_type=QuantType.QUInt8,
            )
            onnx.checker.check_model(str(out_path))
            return out_path.read_bytes()

    src_path = Path(model_source)
    if not src_path.is_file():
        return model_source

    st = src_path.stat()
    key_payload = [str(src_path.resolve()), int(st.st_size), int(st.st_mtime_ns), CPU_EMBEDDER_QUANT_VERSION]
    digest = hashlib.sha256(json.dumps(key_payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    cache_path = target_dir / f"embedder_quint8_{digest}.onnx"

    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_cpu_embedder_cache_lru(target_dir, cache_path, max_entries=max_entries)
        logger.info("Reusing cached CPU QUInt8 embedder graph: %s", cache_path.name)
        return cache_path

    model = onnx.load(str(src_path), load_external_data=False)
    if not _is_quantizable_hubert_embedder(model):
        return model_source

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = target_dir / f".tmp_{uuid.uuid4().hex}_{cache_path.name}"
    try:
        quantize_dynamic(
            str(src_path),
            str(tmp_path),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            weight_type=QuantType.QUInt8,
        )
        onnx.checker.check_model(str(tmp_path))
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    _evict_cpu_embedder_cache_lru(target_dir, cache_path, max_entries=max_entries)
    logger.info("Built and cached CPU QUInt8 embedder graph: %s", cache_path.name)
    return cache_path


def prepare_cpu_model(
    model_payload: str | bytes | Path,
    patch_type: str | None = None,
    *,
    cache_dir: Path | None = None,
) -> str | bytes | Path:
    """Prepare CPU-specific derived ONNX graphs (per-channel QUInt8 dynamic quantization for embedders)."""
    if patch_type == "embedder":
        return resolve_or_build_cpu_embedder_payload(model_payload, cache_dir=cache_dir)
    return model_payload


__all__ = [
    "CPU_EMBEDDER_CACHE_MAX_ENTRIES",
    "CPU_EMBEDDER_QUANT_VERSION",
    "CpuOnnxCacheDir",
    "MAX_CPU_INTRA_OP_THREADS",
    "configure_cpu_session_options",
    "get_default_cpu_intra_op_num_threads",
    "prepare_cpu_model",
    "resolve_cpu_provider",
    "resolve_or_build_cpu_embedder_payload",
]
