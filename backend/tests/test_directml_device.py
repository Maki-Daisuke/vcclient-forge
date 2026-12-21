import subprocess
from types import SimpleNamespace

import onnxruntime as ort
import pytest

from vcclient.device.data_types import DeviceConfig
from vcclient.device.providers.directml import (
    _filter_directml_devices,
    configure_directml_session_options,
    detect_windows_gpus,
    is_directml_available,
)
from vcclient.device.providers.util import parse_vram_string


def test_parse_vram_string():
    test_cases = [
        ("128 MB", 128 * 1024 * 1024),
        ("24138 MB", 24138 * 1024 * 1024),
        ("16 GB", 16 * 1024 * 1024 * 1024),
        ("0 B", 0),
        ("", 0),
        (None, 0),
    ]
    for raw, expected in test_cases:
        assert parse_vram_string(raw) == expected


def test_filter_directml_devices_deduplication():
    # Case 1: 1 physical discrete GPU + 2 virtual compute nodes (the user's setup)
    raw_setup = [
        {
            "Description": "NVIDIA GeForce RTX 4090",
            "Discrete": "1",
            "DxgiAdapterNumber": "0",
            "DxgiHighPerformanceIndex": "0",
            "DxgiVideoMemory": "24138 MB",
            "LUID": "75725",
        },
        {
            "Description": "NVIDIA GeForce RTX 4090",
            "DxgiAdapterNumber": "1",
            "DxgiHighPerformanceIndex": "3",
            "DxgiVideoMemory": "24138 MB",
            "LUID": "359505787",
        },
        {
            "Description": "NVIDIA GeForce RTX 4090",
            "DxgiAdapterNumber": "2",
            "DxgiHighPerformanceIndex": "2",
            "DxgiVideoMemory": "24138 MB",
            "LUID": "139991",
        },
    ]
    filtered = _filter_directml_devices(raw_setup)
    assert len(filtered) == 1
    assert filtered[0]["DxgiAdapterNumber"] == "0"
    assert filtered[0]["LUID"] == "75725"

    # Case 2: Multi-GPU setup (2 distinct physical GPUs with different LUIDs)
    multi_gpu_setup = [
        {
            "Description": "NVIDIA GeForce RTX 4090",
            "Discrete": "1",
            "DxgiAdapterNumber": "0",
            "DxgiHighPerformanceIndex": "0",
            "LUID": "11111",
        },
        {
            "Description": "NVIDIA GeForce RTX 4090",
            "Discrete": "1",
            "DxgiAdapterNumber": "1",
            "DxgiHighPerformanceIndex": "1",
            "LUID": "22222",
        },
    ]
    filtered_multi = _filter_directml_devices(multi_gpu_setup)
    assert len(filtered_multi) == 2
    assert {it["LUID"] for it in filtered_multi} == {"11111", "22222"}

    # Case 3: Integrated GPU without Discrete flag
    igpu_setup = [
        {
            "Description": "AMD Radeon(TM) Graphics",
            "DxgiAdapterNumber": "1",
            "DxgiHighPerformanceIndex": "1",
            "LUID": "33333",
        },
        {
            "Description": "AMD Radeon(TM) Graphics",
            "DxgiAdapterNumber": "2",
            "DxgiHighPerformanceIndex": "2",
            "LUID": "44444",
        },
    ]
    filtered_igpu = _filter_directml_devices(igpu_setup)
    assert len(filtered_igpu) == 1
    assert filtered_igpu[0]["DxgiAdapterNumber"] == "1"


@pytest.mark.parametrize(
    ("available_providers", "ep_devices", "expected"),
    [
        (["DmlExecutionProvider", "CPUExecutionProvider"], [], True),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], [], False),
        (["CPUExecutionProvider"], [SimpleNamespace(ep_name="DmlExecutionProvider")], True),
    ],
    ids=["in_available_providers", "cuda_only_without_ep_devices", "in_ep_devices_only"],
)
def test_is_directml_available(
    monkeypatch: pytest.MonkeyPatch,
    available_providers: list[str],
    ep_devices: list[SimpleNamespace],
    expected: bool,
) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: available_providers)
    monkeypatch.setattr(ort, "get_ep_devices", lambda: ep_devices)
    assert is_directml_available() is expected


def test_detect_windows_gpus_skips_powershell_when_dml_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "get_ep_devices", lambda: [])

    def fail_subprocess_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("subprocess.run must not be called when DmlExecutionProvider is unavailable")

    monkeypatch.setattr(subprocess, "run", fail_subprocess_run)
    assert detect_windows_gpus() == []


def test_detect_windows_gpus_uses_native_ep_devices_when_dml_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    fake_ep_devices = [
        SimpleNamespace(
            ep_name="CPUExecutionProvider",
            device=SimpleNamespace(metadata={"Description": "CPU"}),
        ),
        SimpleNamespace(
            ep_name="DmlExecutionProvider",
            device=SimpleNamespace(
                metadata={
                    "Description": "NVIDIA GeForce RTX 4090",
                    "Discrete": "1",
                    "DxgiAdapterNumber": "0",
                    "DxgiHighPerformanceIndex": "0",
                    "DxgiVideoMemory": "24138 MB",
                    "LUID": "75725",
                }
            ),
        ),
        SimpleNamespace(
            ep_name="DmlExecutionProvider",
            device=SimpleNamespace(
                metadata={
                    "Description": "NVIDIA GeForce RTX 4090",
                    "DxgiAdapterNumber": "1",
                    "DxgiHighPerformanceIndex": "3",
                    "DxgiVideoMemory": "24138 MB",
                    "LUID": "359505787",
                }
            ),
        ),
        SimpleNamespace(
            ep_name="DmlExecutionProvider",
            device=SimpleNamespace(
                metadata={
                    "Description": "AMD Radeon(TM) Graphics",
                    "DxgiAdapterNumber": "2",
                    "DxgiHighPerformanceIndex": "1",
                    "DxgiVideoMemory": "512 MB",
                    "LUID": "33333",
                }
            ),
        ),
        SimpleNamespace(
            ep_name="DmlExecutionProvider",
            device=SimpleNamespace(
                metadata={
                    "Description": "AMD Radeon(TM) Graphics",
                    "DxgiAdapterNumber": "3",
                    "DxgiHighPerformanceIndex": "2",
                    "DxgiVideoMemory": "512 MB",
                    "LUID": "44444",
                }
            ),
        ),
    ]
    monkeypatch.setattr(ort, "get_ep_devices", lambda: fake_ep_devices)

    def fail_subprocess_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("subprocess.run must not be called when native DirectML EP devices are present")

    monkeypatch.setattr(subprocess, "run", fail_subprocess_run)

    gpus = detect_windows_gpus()
    assert len(gpus) == 2
    assert [(g.name, g.device_id_int, g.adapter_ram, g.discrete) for g in gpus] == [
        ("[DirectML] NVIDIA GeForce RTX 4090", 0, 24138 * 1024 * 1024, True),
        ("[DirectML] AMD Radeon(TM) Graphics", 2, 512 * 1024 * 1024, False),
    ]


def test_configure_directml_session_options() -> None:
    so = ort.SessionOptions()
    so.enable_mem_pattern = True
    so.execution_mode = ort.ExecutionMode.ORT_PARALLEL

    configure_directml_session_options(so)

    assert so.enable_mem_pattern is False
    assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL


def test_device_config_configure_session_options_directml() -> None:
    dev_dml = DeviceConfig(
        id=1,
        canonical_id="dml:0",
        provider="directml",
        device_index=0,
        device_type="GPU",
        name="[DirectML] Test GPU",
    )
    so_dml = dev_dml._configure_session_options()
    assert so_dml.enable_mem_pattern is False
    assert so_dml.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL

    dev_cpu = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")
    so_cpu = dev_cpu._configure_session_options()
    assert so_cpu.enable_mem_pattern is True
