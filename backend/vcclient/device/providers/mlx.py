from __future__ import annotations

import collections
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import onnx
import onnxruntime

from vcclient.logger import logger

if TYPE_CHECKING:
    from ..data_types import DeviceConfig

MLX_EP_NAME = "MLXExecutionProvider"
MLX_PATCH_VERSION = "v1"
MLX_CACHE_MAX_ENTRIES = 2
_DEFAULT_WIRED_LIMIT_BYTES = 2 * 1024 * 1024 * 1024
_QOS_CLASS_USER_INTERACTIVE = 0x21

MlxCacheDir = Path(tempfile.gettempdir()) / "vcclient" / "mlx_cache"

_mlx_runtime_initialized = False
_metal_device_available: bool | None = None


def _has_metal_device() -> bool:
    """Return True when macOS Metal reports an available system default GPU device."""
    global _metal_device_available
    if _metal_device_available is not None:
        return _metal_device_available
    if sys.platform != "darwin":
        _metal_device_available = False
        return False
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        create_dev = metal.MTLCreateSystemDefaultDevice
        create_dev.argtypes = []
        create_dev.restype = ctypes.c_void_p
        dev_ptr = create_dev()
        if dev_ptr:
            try:
                objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
                objc.objc_release.argtypes = [ctypes.c_void_p]
                objc.objc_release.restype = None
                objc.objc_release(dev_ptr)
            except Exception:
                pass
            _metal_device_available = True
        else:
            _metal_device_available = False
    except Exception as exc:
        logger.debug("Metal default device probe failed: %s", exc)
        _metal_device_available = False
    return _metal_device_available


def _get_mlx_ep_module() -> Any | None:
    try:
        import onnxruntime_ep_mlx as ep

        return ep
    except ImportError:
        return None
    except Exception as exc:
        logger.debug("Failed to import onnxruntime_ep_mlx: %s", exc)
        return None


def setup_mlx_runtime() -> None:
    """Register MLXExecutionProvider plugin and ensure cache directory exists."""
    global _mlx_runtime_initialized
    if _mlx_runtime_initialized:
        return
    _mlx_runtime_initialized = True

    try:
        MlxCacheDir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.debug("Failed to create MLX cache dir: %s", exc)

    if sys.platform != "darwin":
        return

    ep = _get_mlx_ep_module()
    if ep is None:
        return

    try:
        ep.register_execution_provider_library()
    except Exception as exc:
        logger.debug("Failed to register MLX EP library: %s", exc)


def find_mlx_ep_devices() -> list[Any]:
    """Return all registered MLXExecutionProvider OrtEpDevice entries when Metal is available."""
    setup_mlx_runtime()
    if not _has_metal_device() or not hasattr(onnxruntime, "get_ep_devices"):
        return []
    try:
        return [d for d in onnxruntime.get_ep_devices() if getattr(d, "ep_name", "") == MLX_EP_NAME]
    except Exception as exc:
        logger.debug("Failed to inspect MLX ep_devices: %s", exc)
        return []


def find_mlx_ep_device(device_index: int = 0) -> Any | None:
    """Locate the MLXExecutionProvider OrtEpDevice for the given index."""
    devices = find_mlx_ep_devices()
    if not devices:
        return None
    if 0 <= device_index < len(devices):
        return devices[device_index]
    return devices[0]


def is_mlx_available() -> bool:
    """Check if MLXExecutionProvider is registered with an accessible Metal GPU."""
    return len(find_mlx_ep_devices()) > 0


def detect_mlx_devices() -> list[DeviceConfig]:
    """Detect Apple Silicon GPUs supported by MLXExecutionProvider."""
    from ..data_types import DeviceConfig

    if platform.system() != "Darwin" or not is_mlx_available():
        return []

    devices: list[DeviceConfig] = []
    try:
        result = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            data = json.loads(result.stdout.strip())
            displays = data.get("SPDisplaysDataType", [])
            for idx, item in enumerate(displays):
                raw_name = item.get("sppci_model") or item.get("_name") or "Apple Silicon GPU"
                vram_str = str(item.get("spdisplays_vram", ""))
                vram = 0
                if "GB" in vram_str:
                    try:
                        vram = int(vram_str.replace("GB", "").strip()) * 1024 * 1024 * 1024
                    except ValueError:
                        vram = 0
                name = raw_name if str(raw_name).startswith("[MLX]") else f"[MLX] {raw_name}"
                devices.append(
                    DeviceConfig(
                        id=0,
                        canonical_id=f"mlx:{idx}",
                        provider="mlx",
                        device_index=idx,
                        device_type="GPU",
                        name=name,
                        adapter_ram=vram,
                    )
                )
    except Exception as exc:
        logger.debug("macOS system_profiler GPU lookup skipped: %s", exc)

    if not devices:
        devices.append(
            DeviceConfig(
                id=0,
                canonical_id="mlx:0",
                provider="mlx",
                device_index=0,
                device_type="GPU",
                name="[MLX] Apple Silicon GPU",
                adapter_ram=0,
            )
        )
    return devices


def resolve_mlx_device_provider(device: DeviceConfig) -> tuple[list[str], list[dict[str, Any]]]:
    """Resolve MLXExecutionProvider with CPU fallback for a typed DeviceConfig."""
    del device
    return ([MLX_EP_NAME, "CPUExecutionProvider"], [{}, {}])


def configure_mlx_session_options(
    so: onnxruntime.SessionOptions,
    *,
    patch_type: str | None = None,
) -> None:
    """Configure SessionOptions with Metal residency wired-memory budget for MLX."""
    del patch_type
    try:
        so.add_session_config_entry("ep.mlx.wired_limit_bytes", str(_DEFAULT_WIRED_LIMIT_BYTES))
    except Exception as exc:
        logger.debug("Failed to set MLX session config entry: %s", exc)


def _evict_cache_glob_lru(cache_dir: Path, pattern: str, keep_path: Path, max_entries: int) -> None:
    if max_entries < 1 or not cache_dir.is_dir():
        return
    entries: list[tuple[int, Path]] = []
    for entry in cache_dir.glob(pattern):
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
            logger.debug("Evicted old MLX cache graph: %s", oldest.name)
        except OSError:
            continue


def _payload_fingerprint(model_source: Path | str | bytes, extra_tag: str) -> str:
    if isinstance(model_source, bytes):
        h = hashlib.sha256()
        h.update(extra_tag.encode("utf-8"))
        h.update(b"\x00")
        h.update(model_source)
        return h.hexdigest()[:16]

    src_path = Path(model_source)
    st = src_path.stat()
    key_payload = [str(src_path.resolve()), int(st.st_size), int(st.st_mtime_ns), extra_tag]
    return hashlib.sha256(json.dumps(key_payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _load_onnx_model(model_source: Path | str | bytes) -> onnx.ModelProto:
    if isinstance(model_source, bytes):
        return onnx.load_model_from_string(model_source)
    return onnx.load(str(model_source), load_external_data=False)


def _save_atomic_onnx(model: onnx.ModelProto, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.parent / f".{cache_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        onnx.save(model, str(tmp_path))
        onnx.checker.check_model(str(tmp_path))
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _prepare_mlx_fcpe_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path,
) -> Path | str | bytes:
    from ..fp16_patch import FP16_PATCH_VERSION, convert_fcpe_to_selective_fp16
    from ..rvc_boost import fold_fcpe_squeeze_if, rewrite_stft_nodes_to_conv1d

    if not isinstance(model_source, bytes) and not Path(model_source).is_file():
        return model_source

    digest = _payload_fingerprint(model_source, f"fcpe:{FP16_PATCH_VERSION}:{MLX_PATCH_VERSION}")
    cache_path = cache_dir / f"fcpe_mlx_fp16_{digest}.onnx"
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_cache_glob_lru(cache_dir, "fcpe_mlx_fp16_*.onnx", cache_path, max_entries=1)
        logger.info("Reusing cached MLX FP16 FCPE graph: %s", cache_path.name)
        return cache_path

    model = _load_onnx_model(model_source)
    folded = fold_fcpe_squeeze_if(model.graph)
    model, converted_nodes = convert_fcpe_to_selective_fp16(model)
    rewritten_stft = rewrite_stft_nodes_to_conv1d(model.graph)
    if folded == 0 and converted_nodes == 0 and rewritten_stft == 0:
        return model_source

    _save_atomic_onnx(model, cache_path)
    _evict_cache_glob_lru(cache_dir, "fcpe_mlx_fp16_*.onnx", cache_path, max_entries=1)
    logger.info(
        "Built and cached MLX FP16 FCPE graph: %s (fp16_nodes=%d, stft_rewritten=%d)",
        cache_path.name,
        converted_nodes,
        rewritten_stft,
    )
    return cache_path


def _prepare_mlx_astraf0_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path,
) -> Path | str | bytes:
    from ..fp16_patch import FP16_PATCH_VERSION, convert_astraf0_to_selective_fp16
    from ..rvc_boost import rewrite_stft_nodes_to_conv1d

    if not isinstance(model_source, bytes) and not Path(model_source).is_file():
        return model_source

    digest = _payload_fingerprint(model_source, f"astraf0:{FP16_PATCH_VERSION}:{MLX_PATCH_VERSION}")
    cache_path = cache_dir / f"astraf0_mlx_fp16_{digest}.onnx"
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_cache_glob_lru(cache_dir, "astraf0_mlx_fp16_*.onnx", cache_path, max_entries=1)
        logger.info("Reusing cached MLX FP16 AstraF0 graph: %s", cache_path.name)
        return cache_path

    model = _load_onnx_model(model_source)
    model, converted_nodes = convert_astraf0_to_selective_fp16(model)
    rewritten_stft = rewrite_stft_nodes_to_conv1d(model.graph)
    if converted_nodes == 0 and rewritten_stft == 0:
        return model_source

    _save_atomic_onnx(model, cache_path)
    _evict_cache_glob_lru(cache_dir, "astraf0_mlx_fp16_*.onnx", cache_path, max_entries=1)
    logger.info(
        "Built and cached MLX FP16 AstraF0 graph: %s (fp16_nodes=%d, stft_rewritten=%d)",
        cache_path.name,
        converted_nodes,
        rewritten_stft,
    )
    return cache_path


def _prepare_mlx_rmvpe_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path,
) -> Path | str | bytes:
    from ..rvc_boost import rewrite_stft_nodes_to_conv1d
    from ..tensorrt_rtx_patch import TRT_RTX_RMVPE_PATCH_VERSION, _convert_rmvpe_resunet_to_fp16

    if not isinstance(model_source, bytes) and not Path(model_source).is_file():
        return model_source

    digest = _payload_fingerprint(model_source, f"rmvpe:{TRT_RTX_RMVPE_PATCH_VERSION}:{MLX_PATCH_VERSION}")
    cache_path = cache_dir / f"rmvpe_mlx_fp16_{digest}.onnx"
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_cache_glob_lru(cache_dir, "rmvpe_mlx_fp16_*.onnx", cache_path, max_entries=1)
        logger.info("Reusing cached MLX FP16 RMVPE graph: %s", cache_path.name)
        return cache_path

    model = _load_onnx_model(model_source)
    model, converted_nodes = _convert_rmvpe_resunet_to_fp16(model)
    rewritten_stft = rewrite_stft_nodes_to_conv1d(model.graph)
    if converted_nodes == 0 and rewritten_stft == 0:
        return model_source

    _save_atomic_onnx(model, cache_path)
    _evict_cache_glob_lru(cache_dir, "rmvpe_mlx_fp16_*.onnx", cache_path, max_entries=1)
    logger.info(
        "Built and cached MLX FP16 RMVPE graph: %s (fp16_nodes=%d, stft_rewritten=%d)",
        cache_path.name,
        converted_nodes,
        rewritten_stft,
    )
    return cache_path


def _prepare_mlx_rvc_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path,
    max_entries: int = MLX_CACHE_MAX_ENTRIES,
) -> Path | str | bytes:
    from ..fp16_patch import FP16_PATCH_VERSION, convert_rvc_to_selective_fp16

    if not isinstance(model_source, bytes) and not Path(model_source).is_file():
        return model_source

    digest = _payload_fingerprint(model_source, f"rvc:{FP16_PATCH_VERSION}:{MLX_PATCH_VERSION}")
    cache_path = cache_dir / f"rvc_mlx_fp16_{digest}.onnx"
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_cache_glob_lru(cache_dir, "rvc_mlx_fp16_*.onnx", cache_path, max_entries=max_entries)
        logger.info("Reusing cached MLX FP16 RVC graph: %s", cache_path.name)
        return cache_path

    model = _load_onnx_model(model_source)
    converted_model, converted_nodes = convert_rvc_to_selective_fp16(model)
    if converted_nodes == 0:
        return model_source

    _save_atomic_onnx(converted_model, cache_path)
    _evict_cache_glob_lru(cache_dir, "rvc_mlx_fp16_*.onnx", cache_path, max_entries=max_entries)
    logger.info(
        "Built and cached MLX FP16 RVC graph: %s (%d nodes converted)",
        cache_path.name,
        converted_nodes,
    )
    return cache_path


def prepare_mlx_model(
    model_payload: str | bytes | Path,
    patch_type: str | None = None,
) -> str | bytes | Path:
    """Prepare Standard Mode ONNX graphs for MLX (selective FP16 and STFT->Conv1D rewrite)."""
    if not is_mlx_available():
        return model_payload

    if patch_type == "embedder":
        from ..fp16_patch import resolve_or_build_trt_rtx_embedder_payload

        return resolve_or_build_trt_rtx_embedder_payload(model_payload, cache_dir=MlxCacheDir)

    if patch_type == "fcpe":
        return _prepare_mlx_fcpe_payload(model_payload, cache_dir=MlxCacheDir)

    if patch_type == "astraf0":
        return _prepare_mlx_astraf0_payload(model_payload, cache_dir=MlxCacheDir)

    if patch_type == "rmvpe":
        return _prepare_mlx_rmvpe_payload(model_payload, cache_dir=MlxCacheDir)

    if patch_type == "rvc":
        return _prepare_mlx_rvc_payload(model_payload, cache_dir=MlxCacheDir)

    return model_payload


class _MlxCallerSlot:
    """Reusable per-caller-thread request/response slot for zero-allocation MLX dispatch."""

    __slots__ = (
        "arg0",
        "arg1",
        "done",
        "exc",
        "is_iobinding",
        "result",
        "run_options",
        "session",
    )

    def __init__(self) -> None:
        self.done = threading.Event()
        self.is_iobinding = False
        self.session: Any = None
        self.arg0: Any = None
        self.arg1: Any = None
        self.run_options: Any = None
        self.result: Any = None
        self.exc: BaseException | None = None


_mlx_worker_init_lock = threading.Lock()
_mlx_work_lock = threading.Lock()
_mlx_work_deque: collections.deque[_MlxCallerSlot] = collections.deque()
_mlx_work_sem = threading.Semaphore(0)
_mlx_caller_tls = threading.local()
_mlx_worker_thread: threading.Thread | None = None
_mlx_worker_ident: int | None = None


def _set_macos_user_interactive_qos() -> None:
    if sys.platform != "darwin":
        return
    try:
        libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        set_qos = libsystem.pthread_set_qos_class_self_np
        set_qos.argtypes = [ctypes.c_uint, ctypes.c_int]
        set_qos.restype = ctypes.c_int
        set_qos(_QOS_CLASS_USER_INTERACTIVE, 0)
    except Exception as exc:
        logger.debug("Failed to set QOS_CLASS_USER_INTERACTIVE on MLX worker thread: %s", exc)


def _mlx_worker_loop(ready_event: threading.Event) -> None:
    global _mlx_worker_ident
    _mlx_worker_ident = threading.get_ident()
    _set_macos_user_interactive_qos()
    ready_event.set()
    while True:
        _mlx_work_sem.acquire()
        with _mlx_work_lock:
            slot = _mlx_work_deque.popleft()
        try:
            if slot.is_iobinding:
                slot.session.run_with_iobinding(slot.arg0, slot.run_options)
            else:
                slot.result = slot.session.run(slot.arg0, slot.arg1, slot.run_options)
        except BaseException as exc:
            slot.exc = exc
        finally:
            slot.session = None
            slot.done.set()


def _ensure_mlx_worker() -> None:
    global _mlx_worker_thread
    if _mlx_worker_thread is not None and _mlx_worker_thread.is_alive():
        return
    with _mlx_worker_init_lock:
        if _mlx_worker_thread is not None and _mlx_worker_thread.is_alive():
            return
        ready = threading.Event()
        worker = threading.Thread(
            target=_mlx_worker_loop,
            args=(ready,),
            name="mlx-execution-worker",
            daemon=True,
        )
        worker.start()
        ready.wait()
        _mlx_worker_thread = worker


def _get_caller_slot() -> _MlxCallerSlot:
    slot = getattr(_mlx_caller_tls, "slot", None)
    if slot is None:
        slot = _MlxCallerSlot()
        _mlx_caller_tls.slot = slot
    return slot


class MlxInferenceSession:
    """Thread-affinity proxy routing all `Run()` calls for an MLX `InferenceSession` onto one worker thread.

    `onnxruntime-ep-mlx` binds each `InferenceSession` to the OS thread ID that executes its first
    `Run()`. Routing `run()` and `run_with_iobinding()` through `mlx-execution-worker` preserves
    single-thread Metal stream ownership across startup warmup, FastAPI probes, and re-spawned
    real-time audio conversion threads with zero steady-state Python heap allocations.
    """

    __slots__ = ("_session",)

    def __init__(self, session: onnxruntime.InferenceSession) -> None:
        _ensure_mlx_worker()
        self._session = session

    @property
    def inner_session(self) -> onnxruntime.InferenceSession:
        return self._session

    def run(
        self,
        output_names: Any,
        input_feed: dict[str, Any],
        run_options: Any = None,
    ) -> Any:
        if threading.get_ident() == _mlx_worker_ident:
            return self._session.run(output_names, input_feed, run_options)

        slot = _get_caller_slot()
        slot.done.clear()
        slot.is_iobinding = False
        slot.session = self._session
        slot.arg0 = output_names
        slot.arg1 = input_feed
        slot.run_options = run_options
        slot.result = None
        slot.exc = None
        with _mlx_work_lock:
            _mlx_work_deque.append(slot)
        _mlx_work_sem.release()
        slot.done.wait()
        exc = slot.exc
        res = slot.result
        slot.arg0 = None
        slot.arg1 = None
        slot.run_options = None
        slot.result = None
        slot.exc = None
        if exc is not None:
            raise exc
        return res

    def run_with_iobinding(self, iobinding: Any, run_options: Any = None) -> None:
        if threading.get_ident() == _mlx_worker_ident:
            self._session.run_with_iobinding(iobinding, run_options)
            return

        slot = _get_caller_slot()
        slot.done.clear()
        slot.is_iobinding = True
        slot.session = self._session
        slot.arg0 = iobinding
        slot.arg1 = None
        slot.run_options = run_options
        slot.result = None
        slot.exc = None
        with _mlx_work_lock:
            _mlx_work_deque.append(slot)
        _mlx_work_sem.release()
        slot.done.wait()
        exc = slot.exc
        slot.arg0 = None
        slot.run_options = None
        slot.exc = None
        if exc is not None:
            raise exc

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def wrap_mlx_session(session: onnxruntime.InferenceSession) -> onnxruntime.InferenceSession:
    """Wrap `session` in `MlxInferenceSession` when `MLXExecutionProvider` is active."""
    if isinstance(session, MlxInferenceSession):
        return cast("onnxruntime.InferenceSession", session)
    try:
        providers = session.get_providers()
    except Exception:
        return session
    if isinstance(providers, (list, tuple)) and MLX_EP_NAME in providers:
        return cast("onnxruntime.InferenceSession", MlxInferenceSession(session))
    return session


__all__ = [
    "MLX_CACHE_MAX_ENTRIES",
    "MLX_EP_NAME",
    "MLX_PATCH_VERSION",
    "MlxCacheDir",
    "MlxInferenceSession",
    "configure_mlx_session_options",
    "detect_mlx_devices",
    "find_mlx_ep_device",
    "find_mlx_ep_devices",
    "is_mlx_available",
    "prepare_mlx_model",
    "resolve_mlx_device_provider",
    "setup_mlx_runtime",
    "wrap_mlx_session",
]
