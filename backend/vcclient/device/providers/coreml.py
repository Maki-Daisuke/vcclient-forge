from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vcclient.logger import logger
from vcclient.voice_changer.data_types.data_types import GPUInfo

if TYPE_CHECKING:
    from ..data_types import DeviceConfig

CoreMLCacheDir = Path(tempfile.gettempdir()) / "vcclient" / "coreml_cache"
CoreMLCacheDir.mkdir(parents=True, exist_ok=True)

_coreml_runtime_initialized = False


def setup_coreml_runtime() -> None:
    """Setup CoreML runtime environment and ensure cache directory exists."""
    global _coreml_runtime_initialized
    if _coreml_runtime_initialized:
        return
    _coreml_runtime_initialized = True

    try:
        CoreMLCacheDir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.debug("Failed to create CoreML cache dir: %s", e)


def detect_macos_gpus() -> list[GPUInfo]:
    """Detect available GPUs on macOS via system_profiler."""
    gpu_list: list[GPUInfo] = []
    try:
        cmd = ["system_profiler", "SPDisplaysDataType", "-json"]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            data = json.loads(result.stdout.strip())
            displays = data.get("SPDisplaysDataType", [])
            for idx, item in enumerate(displays):
                name = item.get("sppci_model") or item.get("_name", "Apple GPU")
                vram_str = item.get("spdisplays_vram", "")
                vram = 0
                if "GB" in vram_str:
                    try:
                        vram = int(vram_str.replace("GB", "").strip()) * 1024 * 1024 * 1024
                    except Exception:
                        pass
                gpu_list.append(
                    GPUInfo(
                        name=f"[CoreML] {name} (ANE + GPU + CPU)",
                        device_id=str(idx * 2),
                        adapter_ram=vram,
                        device_id_int=idx * 2,
                    )
                )
                gpu_list.append(
                    GPUInfo(
                        name=f"[CoreML] {name} (GPU + CPU)",
                        device_id=str(idx * 2 + 1),
                        adapter_ram=vram,
                        device_id_int=idx * 2 + 1,
                    )
                )
    except Exception as e:
        logger.debug("macOS GPU detection skipped: %s", e)
    return gpu_list


def _tensor_io_signature(
    value_infos: Any,
    *,
    exclude: set[str] | None = None,
) -> list[tuple[str, int, tuple[int | str, ...]]]:
    signature: list[tuple[str, int, tuple[int | str, ...]]] = []
    for vi in value_infos:
        if exclude and vi.name in exclude:
            continue
        dims = tuple(
            d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in vi.type.tensor_type.shape.dim
        )
        signature.append((vi.name, vi.type.tensor_type.elem_type, dims))
    return signature


def _compute_onnx_io_signature_hash(model_payload: str | bytes | Path) -> str | None:
    """Compute a short deterministic hash of the ONNX graph input/output tensor signature."""
    try:
        import onnx

        model = (
            onnx.load_model_from_string(model_payload)
            if isinstance(model_payload, bytes)
            else onnx.load(str(model_payload), load_external_data=False)
        )
        init_names = {init.name for init in model.graph.initializer}
        payload = (
            _tensor_io_signature(model.graph.input, exclude=init_names),
            _tensor_io_signature(model.graph.output),
        )
        return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:12]
    except Exception as e:
        logger.debug("Failed to compute CoreML ONNX I/O signature hash: %s", e)
        return None


def resolve_coreml_device_provider(
    device: DeviceConfig,
    model_format: str = "NeuralNetwork",
    require_static_shapes: bool = False,
    target_frames: int | None = None,
    flow_frames: int | None = None,
    dec_frames: int | None = None,
    cache_key_suffix: str | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Resolve CoreMLExecutionProvider options for a typed DeviceConfig."""
    compute_units = device.metadata.get("compute_units", "ALL")
    coreml_options: dict[str, Any] = {
        "ModelFormat": model_format,
        "MLComputeUnits": compute_units,
        "RequireStaticInputShapes": "1" if require_static_shapes else "0",
        "EnableOnSubgraphs": "0",
    }
    try:
        unit_key = compute_units.lower()
        format_key = model_format.lower()
        if require_static_shapes and target_frames is not None:
            if dec_frames is not None and flow_frames is not None and dec_frames < target_frames:
                shape_key = f"frames_{target_frames}_f{flow_frames}_d{dec_frames}"
            else:
                shape_key = f"frames_{target_frames}"
        else:
            shape_key = "dynamic"
        dir_name = f"{unit_key}_{format_key}_{shape_key}"
        if cache_key_suffix:
            dir_name = f"{dir_name}_{cache_key_suffix}"
        cache_dir = CoreMLCacheDir / dir_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        coreml_options["ModelCacheDirectory"] = str(cache_dir.resolve())
    except Exception as e:
        logger.debug("Failed to set CoreML cache dir: %s", e)
    return (["CoreMLExecutionProvider", "CPUExecutionProvider"], [coreml_options, {}])


def prepare_coreml_model(
    device: DeviceConfig,
    model_payload: str | bytes | Path,
    patch_type: str | None = None,
    *,
    target_frames: int | None = None,
    dec_frames: int | None = None,
    flow_frames: int | None = None,
    upsample_rate: int = 400,
) -> tuple[str | bytes | Path, dict[str, Any]]:
    """Apply CoreML static shape optimizations and determine MLProgram/NeuralNetwork format."""
    model_format = "NeuralNetwork"
    require_static_shapes = False

    if patch_type in ("rvc", "rvc_boost_fused") and target_frames is not None:
        from ..coreml_patch import COREML_CONV_MEMORY_LIMIT, patch_rvc_model_for_coreml

        effective_dec_frames = dec_frames if (dec_frames is not None and dec_frames < target_frames) else target_frames
        output_samples = effective_dec_frames * upsample_rate
        if output_samples <= COREML_CONV_MEMORY_LIMIT:
            if patch_type == "rvc":
                logger.info(
                    "Applying CoreML MLProgram static shape patch (target_frames=%d, dec_frames=%d, output_samples=%d <= %d)",
                    target_frames,
                    effective_dec_frames,
                    output_samples,
                    COREML_CONV_MEMORY_LIMIT,
                )
                try:
                    model_payload = patch_rvc_model_for_coreml(model_payload, target_frames)
                    model_format = "MLProgram"
                    require_static_shapes = True
                except Exception as e:
                    logger.warning("Failed to apply CoreML static shape patch: %s; falling back to NeuralNetwork", e)
            else:
                logger.info(
                    "Using CoreML MLProgram with pre-specialized Boost graph (target_frames=%d, dec_frames=%d, output_samples=%d <= %d)",
                    target_frames,
                    effective_dec_frames,
                    output_samples,
                    COREML_CONV_MEMORY_LIMIT,
                )
                model_format = "MLProgram"
                require_static_shapes = True
        else:
            logger.info(
                "RVC output length (%d samples) exceeds CoreML limit (%d); using dynamic NeuralNetwork fallback",
                output_samples,
                COREML_CONV_MEMORY_LIMIT,
            )

    cache_key_suffix = _compute_onnx_io_signature_hash(model_payload)

    return model_payload, {
        "model_format": model_format,
        "require_static_shapes": require_static_shapes,
        "target_frames": target_frames if require_static_shapes else None,
        "flow_frames": flow_frames if require_static_shapes else None,
        "dec_frames": dec_frames if require_static_shapes else None,
        "cache_key_suffix": cache_key_suffix,
    }
