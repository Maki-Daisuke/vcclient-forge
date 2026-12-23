from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import onnx
import pytest
from onnx import TensorProto, helper

from vcclient.device import device_manager as dm_module
from vcclient.device.data_types import DeviceConfig
from vcclient.device.device_manager import (
    get_device,
    get_device_catalog,
    reload_device_catalog,
)
from vcclient.voice_changer.data_types.data_types import GPUInfo


def test_device_config_model_serialization() -> None:
    """Verify DeviceConfig schema and JSON serialization."""
    dev = DeviceConfig(
        id=2,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_index=0,
        device_type="GPU",
        name="[OpenVINO] Intel Arc Graphics",
        adapter_ram=0,
        metadata={"ov_device": "GPU.0"},
    )

    dumped = dev.model_dump()
    assert dumped["id"] == 2
    assert dumped["canonical_id"] == "openvino:gpu:0"
    assert "device_id_int" not in dumped
    assert "device_id" not in dumped
    assert not dev.is_cpu()

    parsed = json.loads(dev.model_dump_json())
    assert parsed["id"] == 2
    assert parsed["canonical_id"] == "openvino:gpu:0"
    assert "device_id_int" not in parsed
    assert "device_id" not in parsed

    cpu_dev = DeviceConfig(
        id=0,
        canonical_id="cpu",
        provider="cpu",
        device_index=0,
        device_type="CPU",
        name="CPU",
    )
    assert cpu_dev.is_cpu()


def test_device_catalog_index_0_is_strictly_cpu() -> None:
    """Verify that catalog index 0 is host CPU."""
    catalog = get_device_catalog()
    assert len(catalog) >= 1
    cpu = catalog[0]
    assert cpu.id == 0
    assert cpu.canonical_id == "cpu"
    assert cpu.provider == "cpu"
    assert cpu.device_type == "CPU"
    assert cpu.is_cpu()


@pytest.mark.parametrize("index", [0, -1, 99999])
def test_get_device_bounds_and_fallbacks(index: int) -> None:
    """Verify O(1) lookup and out-of-bounds fallback to CPU (index 0)."""
    cpu = get_device_catalog()[0]
    assert get_device(index) == cpu


def test_catalog_enumeration_with_mock_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sequential IDs are assigned across heterogeneous backends."""
    monkeypatch.setattr(dm_module, "_device_catalog", list(dm_module._device_catalog))
    mock_nvidia = [
        GPUInfo(name="[CUDA] NVIDIA GeForce RTX 4090", device_id="0", adapter_ram=24000000000, device_id_int=0),
    ]
    mock_ov_devices = [
        DeviceConfig(
            id=0,
            canonical_id="openvino:gpu:0",
            provider="openvino",
            device_index=0,
            device_type="GPU",
            name="[OpenVINO] Intel(R) Arc(TM) 140V GPU",
            metadata={"ov_device": "GPU.0"},
        ),
        DeviceConfig(
            id=0,
            canonical_id="openvino:npu:0",
            provider="openvino",
            device_index=0,
            device_type="NPU",
            name="[OpenVINO] Intel(R) AI Boost",
            metadata={"ov_device": "NPU"},
        ),
    ]

    with (
        patch("vcclient.device.device_manager.is_tensorrt_rtx_available", return_value=False),
        patch("vcclient.device.device_manager.is_cuda_available", return_value=True),
        patch("vcclient.device.providers.cuda.detect_nvidia_gpus", return_value=mock_nvidia),
        patch("platform.system", return_value="Windows"),
        patch("vcclient.device.providers.directml.detect_windows_gpus", return_value=[]),
        patch("vcclient.device.device_manager.is_openvino_available", return_value=True),
        patch("vcclient.device.providers.openvino.detect_openvino_devices", return_value=mock_ov_devices),
        patch("vcclient.device.device_manager.is_webgpu_available", return_value=False),
    ):
        catalog = reload_device_catalog()
        assert [(d.id, d.canonical_id) for d in catalog] == [
            (0, "cpu"),
            (1, "cuda:0"),
            (2, "openvino:gpu:0"),
            (3, "openvino:npu:0"),
        ]


@pytest.mark.parametrize(
    ("dev", "available_providers", "ov_available", "expected_providers", "expected_first_opt"),
    [
        (
            DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU"),
            ["CPUExecutionProvider"],
            False,
            ["CPUExecutionProvider"],
            {},
        ),
        (
            DeviceConfig(
                id=1,
                canonical_id="cuda:0",
                provider="cuda",
                device_index=0,
                device_type="GPU",
                name="NVIDIA GPU",
            ),
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            False,
            ["CUDAExecutionProvider"],
            {"device_id": 0, "cudnn_conv1d_pad_to_nc1d": 1},
        ),
        (
            DeviceConfig(
                id=2,
                canonical_id="dml:1",
                provider="directml",
                device_index=1,
                device_type="GPU",
                name="DirectML GPU",
            ),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
            False,
            ["DmlExecutionProvider", "CPUExecutionProvider"],
            {"device_id": 1},
        ),
        (
            DeviceConfig(
                id=3,
                canonical_id="openvino:npu:0",
                provider="openvino",
                device_index=0,
                device_type="NPU",
                name="Intel AI Boost",
                metadata={"ov_device": "NPU"},
            ),
            ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            True,
            ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            {"device_type": "NPU"},
        ),
    ],
)
def test_device_config_resolve_provider(
    dev: DeviceConfig,
    available_providers: list[str],
    ov_available: bool,
    expected_providers: list[str],
    expected_first_opt: dict[str, Any],
) -> None:
    """Verify execution provider options resolved by DeviceConfig._resolve_provider()."""
    with (
        patch("onnxruntime.get_available_providers", return_value=available_providers),
        patch("vcclient.device.providers.openvino.is_openvino_available", return_value=ov_available),
    ):
        providers, opts = dev._resolve_provider()
        assert providers == expected_providers
        if expected_first_opt == {}:
            assert opts == [{}]
        else:
            for k, v in expected_first_opt.items():
                assert opts[0][k] == v


def test_device_config_create_session_npu_rvc_fallback() -> None:
    """Verify that NPU target deterministically falls back to CPU for RVC vocoder sessions."""
    npu_dev = DeviceConfig(
        id=3,
        canonical_id="openvino:npu:0",
        provider="openvino",
        device_index=0,
        device_type="NPU",
        name="Intel AI Boost",
        metadata={"ov_device": "NPU"},
    )

    with (
        patch("onnxruntime.InferenceSession") as mock_session_cls,
        patch("vcclient.device.device_manager.get_device_catalog") as mock_catalog,
        patch("vcclient.device.providers.openvino.is_openvino_available", return_value=True),
    ):
        mock_cpu = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")
        mock_catalog.return_value = [mock_cpu, npu_dev]
        mock_session = MagicMock()
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]
        mock_session_cls.return_value = mock_session

        _, providers, _ = npu_dev.create_session(
            model_payload="dummy.onnx",
            patch_type="rvc",
        )
        assert providers == ["CPUExecutionProvider"]

        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
        node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
        graph = helper.make_graph([node], "rmvpe_dummy", [x], [y])
        rmvpe_bytes = onnx.helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        ).SerializeToString()

        mock_session.get_providers.return_value = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        _, providers_rmvpe, _ = npu_dev.create_session(
            model_payload=rmvpe_bytes,
            patch_type="rmvpe",
        )
        assert providers_rmvpe == ["OpenVINOExecutionProvider", "CPUExecutionProvider"]


@pytest.mark.parametrize(
    ("dml_available", "expected_canonical_ids"),
    [
        (False, ["cpu"]),
        (True, ["cpu", "dml:0"]),
    ],
    ids=["directml_unavailable", "directml_available"],
)
def test_catalog_windows_directml_gating(
    monkeypatch: pytest.MonkeyPatch,
    dml_available: bool,
    expected_canonical_ids: list[str],
) -> None:
    """Verify Windows catalog skips DirectML detection when DmlExecutionProvider is unavailable."""
    monkeypatch.setattr(dm_module, "_device_catalog", list(dm_module._device_catalog))
    mock_dml_gpu = GPUInfo(
        name="[DirectML] NVIDIA GeForce RTX 4090",
        device_id="0",
        adapter_ram=24138 * 1024 * 1024,
        device_id_int=0,
        discrete=True,
    )
    detect_dml = MagicMock(return_value=[mock_dml_gpu])

    with (
        patch("vcclient.device.device_manager.is_tensorrt_rtx_available", return_value=False),
        patch("vcclient.device.device_manager.is_cuda_available", return_value=False),
        patch("platform.system", return_value="Windows"),
        patch("vcclient.device.device_manager.is_directml_available", return_value=dml_available),
        patch("vcclient.device.providers.directml.detect_windows_gpus", detect_dml),
        patch("vcclient.device.device_manager.is_openvino_available", return_value=False),
        patch("vcclient.device.device_manager.is_webgpu_available", return_value=False),
    ):
        catalog = reload_device_catalog()

    assert [d.canonical_id for d in catalog] == expected_canonical_ids
    if dml_available:
        detect_dml.assert_called_once()
        assert catalog[1].provider == "directml"
        assert catalog[1].device_index == 0
        assert catalog[1].metadata == {"discrete": True}
    else:
        detect_dml.assert_not_called()


@pytest.mark.parametrize(
    ("mlx_available", "expected_canonical_ids"),
    [
        (False, ["cpu"]),
        (True, ["cpu", "mlx:0"]),
    ],
    ids=["mlx_unavailable", "mlx_available"],
)
def test_catalog_macos_mlx_gating(
    monkeypatch: pytest.MonkeyPatch,
    mlx_available: bool,
    expected_canonical_ids: list[str],
) -> None:
    """Verify macOS catalog skips MLX detection when MLXExecutionProvider / Metal is unavailable."""
    monkeypatch.setattr(dm_module, "_device_catalog", list(dm_module._device_catalog))
    mock_mlx_dev = DeviceConfig(
        id=0,
        canonical_id="mlx:0",
        provider="mlx",
        device_index=0,
        device_type="GPU",
        name="[MLX] Apple M2",
    )
    detect_mlx = MagicMock(return_value=[mock_mlx_dev])

    with (
        patch("vcclient.device.device_manager.is_tensorrt_rtx_available", return_value=False),
        patch("vcclient.device.device_manager.is_cuda_available", return_value=False),
        patch("platform.system", return_value="Darwin"),
        patch("vcclient.device.device_manager.is_mlx_available", return_value=mlx_available),
        patch("vcclient.device.providers.mlx.detect_mlx_devices", detect_mlx),
        patch("vcclient.device.device_manager.is_openvino_available", return_value=False),
        patch("vcclient.device.device_manager.is_webgpu_available", return_value=False),
    ):
        catalog = reload_device_catalog()

    assert [d.canonical_id for d in catalog] == expected_canonical_ids
    if mlx_available:
        detect_mlx.assert_called_once()
        assert catalog[1].id == 1
        assert catalog[1].provider == "mlx"
        assert catalog[1].name == "[MLX] Apple M2"
    else:
        detect_mlx.assert_not_called()
