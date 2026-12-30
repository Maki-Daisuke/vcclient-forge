from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from pathlib import Path

    import onnxruntime

    from .rvc_trim_patch import RvcTrimPlan

ExecutionProviderType = Literal[
    "cpu",
    "cuda",
    "tensorrt_rtx",
    "directml",
    "openvino",
    "mlx",
    "webgpu",
]

DeviceType = Literal["CPU", "GPU", "NPU"]


class DeviceConfig(BaseModel):
    """Unified, provider-agnostic compute device descriptor."""

    id: int = Field(
        ...,
        description="Sequential zero-based catalog index (0 for CPU, 1..N for accelerators).",
    )
    canonical_id: str = Field(
        ...,
        description="Deterministic string identifier (e.g. 'cpu', 'cuda:0', 'dml:0', 'openvino:gpu:0', 'openvino:npu:0').",
    )
    provider: ExecutionProviderType = Field(
        ...,
        description="Target execution provider backend.",
    )
    device_index: int = Field(
        default=0,
        description="Physical hardware/adapter index within the provider space.",
    )
    device_type: DeviceType = Field(
        default="GPU",
        description="Hardware execution classification (CPU, GPU, or NPU).",
    )
    name: str = Field(
        default="",
        description="Human-readable display name with provider prefix (e.g. '[DirectML] Intel(R) Arc(TM) Graphics').",
    )
    adapter_ram: int = Field(
        default=0,
        description="Dedicated video/adapter memory in bytes (0 for host-shared/unified memory).",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider-specific metadata (DXGI LUID, OpenVINO 'ov_device', discrete GPU flag, etc.).",
    )

    def is_cpu(self) -> bool:
        return self.provider == "cpu" or self.device_type == "CPU"

    def is_openvino_cpu(self) -> bool:
        return self.provider == "openvino" and self.device_type == "CPU"

    def _fallback_to_cpu(self, requested_ep: str) -> tuple[list[str], list[dict[str, Any]]]:
        from vcclient.logger import logger

        from .providers.cpu import resolve_cpu_provider

        logger.warning(
            "%s requested for %s but execution provider not available, falling back to CPU",
            requested_ep,
            self.canonical_id,
        )
        return resolve_cpu_provider()

    def _resolve_provider(
        self,
        model_format: str = "NeuralNetwork",
        require_static_shapes: bool = False,
        target_frames: int | None = None,
        enable_cuda_graph: bool = False,
        **kwargs: Any,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Resolve ONNX Runtime execution provider and options for this device descriptor."""
        if self.provider == "cpu":
            from .providers.cpu import resolve_cpu_provider

            return resolve_cpu_provider()

        if self.provider == "cuda":
            from .providers.cuda import resolve_cuda_device_provider

            return resolve_cuda_device_provider(self, enable_cuda_graph=enable_cuda_graph)

        if self.provider == "directml":
            from .providers.directml import resolve_dml_device_provider

            return resolve_dml_device_provider(self)

        if self.provider == "openvino":
            from .providers.openvino import is_openvino_available, resolve_openvino_device_provider

            if not is_openvino_available():
                if self.is_openvino_cpu():
                    raise RuntimeError("OpenVINO CPU device unavailable")
                return self._fallback_to_cpu("OpenVINOExecutionProvider")
            return resolve_openvino_device_provider(self)

        if self.provider == "mlx":
            from .providers.mlx import is_mlx_available, resolve_mlx_device_provider

            if not is_mlx_available():
                return self._fallback_to_cpu("MLXExecutionProvider")
            return resolve_mlx_device_provider(self)

        if self.provider == "tensorrt_rtx":
            from .providers.tensorrt_rtx import is_tensorrt_rtx_available

            if not is_tensorrt_rtx_available():
                return self._fallback_to_cpu("NvTensorRTRTXExecutionProvider")
            # Options are bound via add_provider_for_devices in configure_tensorrt_rtx_session_options.
            return ["NvTensorRTRTXExecutionProvider", "CPUExecutionProvider"], [{}, {}]

        if self.provider == "webgpu":
            from .providers.webgpu import is_webgpu_available

            if not is_webgpu_available():
                return self._fallback_to_cpu("WebGpuExecutionProvider")
            # Options are bound via add_provider_for_devices in configure_webgpu_session_options.
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"], [{}, {}]

        from .providers.cpu import resolve_cpu_provider

        return resolve_cpu_provider()

    def _configure_session_options(
        self,
        so: onnxruntime.SessionOptions | None = None,
        *,
        patch_type: str | None = None,
        providers_list: list[str] | None = None,
    ) -> onnxruntime.SessionOptions:
        """Configure SessionOptions with hardware/EP-specific performance and stability flags."""
        import onnxruntime as ort

        if so is None:
            so = ort.SessionOptions()
            so.log_severity_level = 3

        if self.provider == "cpu" or providers_list == ["CPUExecutionProvider"]:
            from .providers.cpu import configure_cpu_session_options

            configure_cpu_session_options(so)
            return so

        if self.provider == "cuda":
            from .providers.cuda import configure_cuda_session_options

            configure_cuda_session_options(so, patch_type=patch_type)
        elif self.provider == "directml":
            from .providers.directml import configure_directml_session_options

            configure_directml_session_options(so)
        elif self.provider == "openvino":
            from .providers.openvino import configure_openvino_session_options

            configure_openvino_session_options(so, device=self)
        elif self.provider == "tensorrt_rtx":
            from .providers.tensorrt_rtx import configure_tensorrt_rtx_session_options

            configure_tensorrt_rtx_session_options(so, device=self, patch_type=patch_type)
        elif self.provider == "mlx":
            from .providers.mlx import configure_mlx_session_options

            configure_mlx_session_options(so, patch_type=patch_type)
        elif self.provider == "webgpu":
            from .providers.webgpu import configure_webgpu_session_options

            configure_webgpu_session_options(so, device=self, patch_type=patch_type)
        return so

    def create_session(
        self,
        model_payload: str | bytes | Path,
        patch_type: str | None = None,
        so: onnxruntime.SessionOptions | None = None,
        *,
        target_frames: int | None = None,
        upsample_rate: int = 400,
        trim_plan: RvcTrimPlan | None = None,
    ) -> tuple[onnxruntime.InferenceSession, list[str], list[dict[str, Any]]]:
        """Create an ONNX InferenceSession optimized for this compute device descriptor.

        Delegates provider-specific model preparation, shape specialization,
        and fallback routing to respective provider modules.
        """
        from pathlib import Path

        import onnxruntime as ort

        from vcclient.logger import logger

        target_device = self
        extra_resolve_kwargs: dict[str, Any] = {}

        del upsample_rate
        if patch_type == "rvc" and trim_plan is not None and trim_plan.is_trimmed:
            from .rvc_trim_patch import patch_rvc_model_for_progressive_trim

            model_payload, _ = patch_rvc_model_for_progressive_trim(model_payload, trim_plan)

        # 1. Delegate provider-specific device/model preparation
        if target_device.is_openvino_cpu():
            from .providers.openvino_cpu import prepare_model

            model_payload = prepare_model(target_device, model_payload, patch_type, target_frames)
        elif target_device.provider == "openvino":
            from .providers.openvino import prepare_openvino_model

            target_device, model_payload = prepare_openvino_model(target_device, model_payload, patch_type)
        elif target_device.provider == "tensorrt_rtx":
            from .providers.tensorrt_rtx import prepare_tensorrt_rtx_model

            model_payload, patch_type = prepare_tensorrt_rtx_model(model_payload, patch_type)
        elif target_device.provider == "mlx":
            if patch_type == "astraf0":
                target_device = DeviceConfig(
                    id=0,
                    canonical_id="cpu",
                    provider="cpu",
                    device_index=0,
                    device_type="CPU",
                    name="CPU",
                    adapter_ram=0,
                )
            else:
                from .providers.mlx import prepare_mlx_model

                model_payload = prepare_mlx_model(model_payload, patch_type)

        if target_device.provider == "cuda" and patch_type == "rvc_boost_fused":
            extra_resolve_kwargs["enable_cuda_graph"] = True

        # 2. Resolve provider options and configure session options
        providers_list, provider_options = target_device._resolve_provider(**extra_resolve_kwargs)
        if patch_type in ("embedder", "fcpe", "astraf0") and (
            target_device.provider == "cpu" or providers_list == ["CPUExecutionProvider"]
        ):
            from .providers.cpu import prepare_cpu_model

            model_payload = prepare_cpu_model(model_payload, patch_type)
        so = target_device._configure_session_options(so, patch_type=patch_type, providers_list=providers_list)

        # 3. Instantiate InferenceSession
        path_or_bytes = str(model_payload) if isinstance(model_payload, Path) else model_payload

        # When SessionOptions has already been configured with providers (e.g. via add_provider_for_devices),
        # passing providers or provider_options to InferenceSession causes ONNX Runtime to override
        # and discard the SessionOptions configuration, leading to silent CPU fallback for dynamic plugins like OpenVINO.
        if hasattr(so, "has_providers") and so.has_providers():
            session = ort.InferenceSession(path_or_bytes, sess_options=so)
        else:
            session = ort.InferenceSession(
                path_or_bytes,
                sess_options=so,
                providers=providers_list,
                provider_options=provider_options,
            )

        if target_device.is_openvino_cpu():
            session.disable_fallback()
            if "OpenVINOExecutionProvider" not in session.get_providers():
                raise RuntimeError("OpenVINO CPU session unavailable")
        if target_device.provider == "mlx":
            from .providers.mlx import wrap_mlx_session

            session = wrap_mlx_session(session)

        name = (
            model_payload.name
            if isinstance(model_payload, Path)
            else (model_payload if isinstance(model_payload, str) else "<bytes>")
        )
        logger.info("ONNX session initialized for %s with active providers: %s", name, session.get_providers())
        return session, providers_list, provider_options
