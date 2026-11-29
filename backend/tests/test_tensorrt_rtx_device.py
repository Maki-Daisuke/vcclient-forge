from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from onnx import TensorProto
from onnx.helper import make_graph, make_model, make_node, make_opsetid, make_tensor_value_info

from vcclient.device.data_types import DeviceConfig
from vcclient.device.device_manager import find_tensorrt_rtx_ep_device, reload_device_catalog
from vcclient.device.providers.tensorrt_rtx import (
    TENSORRT_RTX_EP_NAME,
    configure_tensorrt_rtx_session_options,
    detect_tensorrt_rtx_devices,
    is_tensorrt_rtx_available,
)


def _fake_ep_device(
    ep_name: str,
    description: str = "NVIDIA GeForce RTX 4090",
    vram: str = "24138 MB",
    discrete: str = "1",
    arch: str = "sm89",
) -> SimpleNamespace:
    return SimpleNamespace(
        ep_name=ep_name,
        device=SimpleNamespace(
            metadata={
                "Description": description,
                "DxgiVideoMemory": vram,
                "Discrete": discrete,
            }
        ),
        ep_metadata={"target_architecture": arch},
    )


def test_detect_tensorrt_rtx_devices_filters_other_eps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.setup_tensorrt_rtx_runtime", lambda: None)
    ep_devices = [
        _fake_ep_device("CUDAExecutionProvider", description="NVIDIA GeForce RTX 4090"),
        _fake_ep_device(TENSORRT_RTX_EP_NAME, description="NVIDIA GeForce RTX 4090", vram="24138 MB", arch="sm89"),
        _fake_ep_device(TENSORRT_RTX_EP_NAME, description="NVIDIA GeForce RTX 3080", vram="10240 MB", arch="sm86"),
    ]
    monkeypatch.setattr("onnxruntime.get_ep_devices", lambda: ep_devices)

    assert is_tensorrt_rtx_available() is True
    assert find_tensorrt_rtx_ep_device(0) is ep_devices[1]
    assert find_tensorrt_rtx_ep_device(1) is ep_devices[2]

    devices = detect_tensorrt_rtx_devices()
    assert [(d.canonical_id, d.device_index, d.provider, d.name, d.adapter_ram) for d in devices] == [
        ("tensorrt_rtx:0", 0, "tensorrt_rtx", "[TensorRT-RTX] NVIDIA GeForce RTX 4090", 24138 * 1024 * 1024),
        ("tensorrt_rtx:1", 1, "tensorrt_rtx", "[TensorRT-RTX] NVIDIA GeForce RTX 3080", 10240 * 1024 * 1024),
    ]
    assert devices[0].metadata == {"discrete": True, "target_architecture": "sm89"}


def test_is_tensorrt_rtx_available_false_when_no_supported_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.setup_tensorrt_rtx_runtime", lambda: None)
    # Unsupported GPUs (e.g. Turing / RTX 20) appear only under CUDAExecutionProvider, not TensorRT-RTX.
    monkeypatch.setattr(
        "onnxruntime.get_ep_devices",
        lambda: [_fake_ep_device("CUDAExecutionProvider", description="NVIDIA GeForce RTX 2080")],
    )

    assert is_tensorrt_rtx_available() is False
    assert detect_tensorrt_rtx_devices() == []


def test_tensorrt_rtx_provider_resolution_and_session_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = DeviceConfig(
        id=1,
        canonical_id="tensorrt_rtx:0",
        provider="tensorrt_rtx",
        device_index=0,
        device_type="GPU",
        name="[TensorRT-RTX] NVIDIA GeForce RTX 4090",
    )

    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.is_tensorrt_rtx_available", lambda: True)
    providers, _ = dev._resolve_provider()
    assert providers == [TENSORRT_RTX_EP_NAME, "CPUExecutionProvider"]

    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.is_tensorrt_rtx_available", lambda: False)
    fb_providers, _ = dev._resolve_provider()
    assert fb_providers == ["CPUExecutionProvider"]

    ep_dev = _fake_ep_device(TENSORRT_RTX_EP_NAME)
    cache_dir = tmp_path / "trt_cache"
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", cache_dir)
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.setup_tensorrt_rtx_runtime", lambda: None)
    monkeypatch.setattr("onnxruntime.get_ep_devices", lambda: [ep_dev])

    so = MagicMock()
    configure_tensorrt_rtx_session_options(so, device=dev, patch_type="embedder")
    so.add_provider_for_devices.assert_called_once_with(
        [ep_dev],
        {
            "enable_cuda_graph": "1",
            "nv_runtime_cache_path": str(cache_dir.resolve()),
            "nv_profile_min_shapes": "audio:1x1600",
            "nv_profile_opt_shapes": "audio:1x32000",
            "nv_profile_max_shapes": "audio:1x160000",
        },
    )

    so_rmvpe = MagicMock()
    configure_tensorrt_rtx_session_options(so_rmvpe, device=dev, patch_type="rmvpe")
    so_rmvpe.add_provider_for_devices.assert_called_once_with(
        [ep_dev],
        {
            "enable_cuda_graph": "1",
            "nv_runtime_cache_path": str(cache_dir.resolve()),
            "nv_profile_min_shapes": "waveform:1x1600,threshold:1",
            "nv_profile_opt_shapes": "waveform:1x15200,threshold:1",
            "nv_profile_max_shapes": "waveform:1x163680,threshold:1",
        },
    )

    so_fcpe = MagicMock()
    configure_tensorrt_rtx_session_options(so_fcpe, device=dev, patch_type="fcpe")
    so_fcpe.add_provider_for_devices.assert_called_once_with(
        [ep_dev],
        {
            "enable_cuda_graph": "1",
            "nv_runtime_cache_path": str(cache_dir.resolve()),
            "nv_profile_min_shapes": "audio:1x3200x1",
            "nv_profile_opt_shapes": "audio:1x16000x1",
            "nv_profile_max_shapes": "audio:1x160000x1",
        },
    )


def test_device_config_create_session_uses_configured_tensorrt_rtx_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = DeviceConfig(
        id=1,
        canonical_id="tensorrt_rtx:0",
        provider="tensorrt_rtx",
        device_index=0,
        device_type="GPU",
        name="[TensorRT-RTX] NVIDIA GeForce RTX 4090",
    )
    ep_dev = _fake_ep_device(TENSORRT_RTX_EP_NAME)
    cache_dir = tmp_path / "trt_cache"
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", cache_dir)
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.setup_tensorrt_rtx_runtime", lambda: None)
    monkeypatch.setattr("onnxruntime.get_ep_devices", lambda: [ep_dev])

    mock_so = MagicMock()
    mock_so.has_providers.return_value = True
    mock_session = MagicMock()
    mock_session.get_providers.return_value = [TENSORRT_RTX_EP_NAME, "CPUExecutionProvider"]

    with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_cls:
        sess, providers, _opts = dev.create_session("dummy.onnx", so=mock_so)
        assert sess is mock_session
        assert providers == [TENSORRT_RTX_EP_NAME, "CPUExecutionProvider"]
        mock_so.add_provider_for_devices.assert_called_once_with(
            [ep_dev],
            {
                "enable_cuda_graph": "1",
                "nv_runtime_cache_path": str(cache_dir.resolve()),
            },
        )
        # Must pass sess_options without overriding providers/provider_options kwargs.
        mock_cls.assert_called_once_with("dummy.onnx", sess_options=mock_so)


def test_device_catalog_includes_tensorrt_rtx() -> None:
    mock_trt = [
        DeviceConfig(
            id=0,
            canonical_id="tensorrt_rtx:0",
            provider="tensorrt_rtx",
            device_index=0,
            device_type="GPU",
            name="[TensorRT-RTX] NVIDIA GeForce RTX 4090",
            adapter_ram=24138 * 1024 * 1024,
            metadata={"discrete": True, "target_architecture": "sm89"},
        )
    ]

    with (
        patch("vcclient.device.device_manager.is_tensorrt_rtx_available", return_value=True),
        patch("vcclient.device.providers.tensorrt_rtx.detect_tensorrt_rtx_devices", return_value=mock_trt),
        patch("vcclient.device.device_manager.is_cuda_available", return_value=False),
        patch("platform.system", return_value="Windows"),
        patch("vcclient.device.providers.directml.detect_windows_gpus", return_value=[]),
        patch("vcclient.device.device_manager.is_openvino_available", return_value=False),
        patch("vcclient.device.device_manager.is_webgpu_available", return_value=False),
    ):
        catalog = reload_device_catalog()
        assert [d.canonical_id for d in catalog] == ["cpu", "tensorrt_rtx:0"]
        assert catalog[1].id == 1
        assert catalog[1].provider == "tensorrt_rtx"
        assert catalog[1].adapter_ram == 24138 * 1024 * 1024


@pytest.mark.skipif(not is_tensorrt_rtx_available(), reason="TensorRT-RTX EP device not available")
def test_tensorrt_rtx_real_session_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", tmp_path / "trt_cache")
    dev = detect_tensorrt_rtx_devices()[0]
    inp = make_tensor_value_info("audio", TensorProto.FLOAT, [1, None])
    out = make_tensor_value_info("out", TensorProto.FLOAT, [1, None])
    node = make_node("Sin", inputs=["audio"], outputs=["out"])
    graph = make_graph([node], "sine_check", [inp], [out])
    model = make_model(graph, ir_version=9, opset_imports=[make_opsetid("", 20)])

    session, _, _ = dev.create_session(model.SerializeToString(), patch_type="embedder")
    try:
        assert TENSORRT_RTX_EP_NAME in session.get_providers()
        session.disable_fallback()
        for samples in (3200, 48000):
            x = np.random.default_rng(42).standard_normal((1, samples), dtype=np.float32)
            result = session.run(["out"], {"audio": x})[0]
            assert np.allclose(result, np.sin(x), atol=1e-4)
    finally:
        del session
