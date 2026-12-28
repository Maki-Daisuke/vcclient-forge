import onnxruntime as ort
import pytest

from vcclient.device.data_types import DeviceConfig
from vcclient.device.providers import cuda as cuda_module
from vcclient.device.providers.cuda import (
    configure_cuda_session_options,
    detect_nvidia_gpus,
    is_cuda_available,
    resolve_cuda_device_provider,
)


def test_is_cuda_available(monkeypatch: pytest.MonkeyPatch):
    # When CUDAExecutionProvider is present in available providers
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert is_cuda_available() is True

    # When CUDAExecutionProvider is not present (standard edition)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "get_ep_devices", lambda: [])
    assert is_cuda_available() is False


def test_detect_nvidia_gpus_respects_cuda_availability(monkeypatch: pytest.MonkeyPatch):
    # When CUDA EP is unavailable, detect_nvidia_gpus must return [] even if nvidia-smi exists
    monkeypatch.setattr(cuda_module, "is_cuda_available", lambda: False)
    assert detect_nvidia_gpus() == []


def test_detect_nvidia_gpus_handles_na_vram(monkeypatch: pytest.MonkeyPatch):
    """Ensure GPUs reporting [N/A] memory (e.g. Unified Memory GB10) don't crash nvidia-smi parsing."""
    import subprocess
    from unittest.mock import MagicMock

    monkeypatch.setattr(cuda_module, "is_cuda_available", lambda: True)
    # Force native detection to fail so it falls back to nvidia-smi
    monkeypatch.setattr(ort, "get_ep_devices", lambda: (_ for _ in ()).throw(RuntimeError("fail")))

    fake_stdout = "0, NVIDIA GB10, [N/A]\n1, NVIDIA RTX 4090, 24576\n"
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=fake_stdout, stderr=""))
    monkeypatch.setattr(subprocess, "run", mock_run)

    gpus = detect_nvidia_gpus()
    assert len(gpus) == 2
    assert gpus[0].name == "[CUDA] NVIDIA GB10"
    assert gpus[0].adapter_ram == 0
    assert gpus[0].device_id_int == 0
    assert gpus[1].name == "[CUDA] NVIDIA RTX 4090"
    assert gpus[1].adapter_ram == 24576 * 1024 * 1024
    assert gpus[1].device_id_int == 1


@pytest.mark.parametrize(
    ("ep_metadatas", "expected_ids"),
    [
        # Hybrid laptop (iGPU at DXGI 0, single NVIDIA dGPU at DXGI 1) must still map CUDA ordinal to 0
        ([{"Description": "NVIDIA GeForce RTX 3050 Laptop GPU", "DxgiAdapterNumber": "1"}], [0]),
        # Multi-GPU with iGPU at DXGI 0
        (
            [
                {"Description": "NVIDIA GeForce RTX 4090", "DxgiAdapterNumber": "1"},
                {"Description": "NVIDIA GeForce RTX 3060", "DxgiAdapterNumber": "2"},
            ],
            [0, 1],
        ),
        # Linux / environments without DxgiAdapterNumber
        ([{"Description": "NVIDIA GeForce RTX 4090"}], [0]),
    ],
)
def test_detect_nvidia_gpus_uses_cuda_ordinal_not_dxgi_adapter(
    monkeypatch: pytest.MonkeyPatch,
    ep_metadatas: list[dict[str, str]],
    expected_ids: list[int],
):
    from types import SimpleNamespace

    monkeypatch.setattr(cuda_module, "is_cuda_available", lambda: True)
    fake_eps = [
        SimpleNamespace(ep_name="CPUExecutionProvider", device=SimpleNamespace(metadata={"Description": "CPU"})),
        *[
            SimpleNamespace(ep_name="CUDAExecutionProvider", device=SimpleNamespace(metadata=meta))
            for meta in ep_metadatas
        ],
    ]
    monkeypatch.setattr(ort, "get_ep_devices", lambda: fake_eps)

    gpus = detect_nvidia_gpus()
    assert [g.device_id_int for g in gpus] == expected_ids
    assert [g.device_id for g in gpus] == [str(i) for i in expected_ids]


@pytest.mark.parametrize(
    ("available_providers", "device_index", "enable_cuda_graph", "expected_providers", "expected_option_subset"),
    [
        (
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            0,
            False,
            ["CUDAExecutionProvider"],
            {"device_id": 0, "cudnn_conv1d_pad_to_nc1d": 1},
        ),
        (
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            1,
            False,
            ["CUDAExecutionProvider"],
            {"device_id": 1, "cudnn_conv1d_pad_to_nc1d": 1},
        ),
        (
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            0,
            True,
            ["CUDAExecutionProvider"],
            {"device_id": 0, "cudnn_conv1d_pad_to_nc1d": 1, "enable_cuda_graph": 1},
        ),
        (
            ["CPUExecutionProvider"],
            0,
            True,
            ["CPUExecutionProvider"],
            None,
        ),
    ],
)
def test_resolve_cuda_device_provider_options(
    monkeypatch: pytest.MonkeyPatch,
    available_providers: list[str],
    device_index: int,
    enable_cuda_graph: bool,
    expected_providers: list[str],
    expected_option_subset: dict[str, int] | None,
):
    monkeypatch.setattr(ort, "get_available_providers", lambda: available_providers)
    dev = DeviceConfig(
        id=1,
        canonical_id=f"cuda:{device_index}",
        provider="cuda",
        device_index=device_index,
        device_type="GPU",
        name="NVIDIA GPU",
    )

    providers, opts = resolve_cuda_device_provider(dev, enable_cuda_graph=enable_cuda_graph)
    assert providers == expected_providers
    if expected_option_subset is None:
        assert opts == [{}]
    else:
        assert opts == [expected_option_subset]


@pytest.mark.parametrize(
    ("patch_type", "expected_cuda_graph"),
    [
        (None, False),
        ("rvc", False),
        ("rvc_boost_fused", True),
    ],
)
def test_cuda_create_session_enables_cuda_graph_only_for_boost_fused(
    monkeypatch: pytest.MonkeyPatch,
    patch_type: str | None,
    expected_cuda_graph: bool,
):
    from unittest.mock import MagicMock

    seen_flags: list[bool] = []
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def _spy_resolve(dev: DeviceConfig, *, enable_cuda_graph: bool = False):
        seen_flags.append(enable_cuda_graph)
        opts = {"device_id": dev.device_index, "cudnn_conv1d_pad_to_nc1d": 1}
        if enable_cuda_graph:
            opts["enable_cuda_graph"] = 1
        return ["CUDAExecutionProvider"], [opts]

    fake_session = MagicMock()
    fake_session.get_providers.return_value = ["CUDAExecutionProvider"]
    monkeypatch.setattr(cuda_module, "resolve_cuda_device_provider", _spy_resolve)
    monkeypatch.setattr(ort, "InferenceSession", lambda *_args, **_kwargs: fake_session)

    dev = DeviceConfig(
        id=1,
        canonical_id="cuda:0",
        provider="cuda",
        device_index=0,
        device_type="GPU",
        name="[CUDA] NVIDIA RTX 4090",
    )
    _sess, _provs, opts = dev.create_session(b"dummy", patch_type=patch_type)
    assert seen_flags == [expected_cuda_graph]
    assert ("enable_cuda_graph" in opts[0]) is expected_cuda_graph


def test_get_cudart_memcpy_d2d_caches_and_checks_return_code(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    calls: list[tuple[int, int, int, int]] = []

    def _fake_cuda_memcpy(dst: int, src: int, nbytes: int, kind: int) -> int:
        calls.append((dst, src, nbytes, kind))
        return 0 if dst != 0 else 1

    fake_lib = MagicMock()
    fake_lib.cudaMemcpy = _fake_cuda_memcpy
    monkeypatch.setattr(cuda_module, "_cudart_memcpy_d2d_resolved", False)
    monkeypatch.setattr(cuda_module, "_cudart_memcpy_d2d_fn", None)
    monkeypatch.setattr(cuda_module, "setup_cuda_runtime", lambda: None)
    monkeypatch.setattr(cuda_module, "_iter_cudart_candidates", lambda: ["fake_cudart.dll"])
    monkeypatch.setattr("ctypes.CDLL", lambda _name: fake_lib)

    fn = cuda_module.get_cudart_memcpy_d2d()
    assert fn is not None
    assert cuda_module.get_cudart_memcpy_d2d() is fn
    fn(200, 100, 192)
    assert calls == [(200, 100, 192, cuda_module._CUDA_MEMCPY_DEVICE_TO_DEVICE)]
    with pytest.raises(RuntimeError, match="cudaMemcpy\\(DeviceToDevice\\) failed"):
        fn(0, 100, 192)


@pytest.mark.parametrize(
    ("patch_type", "expected_single_thread"),
    [
        (None, False),
        ("embedder", False),
        ("rvc", False),
        ("rvc_boost_fused", True),
    ],
)
def test_cuda_session_options_disables_threading_only_for_boost_fused(
    monkeypatch: pytest.MonkeyPatch,
    patch_type: str | None,
    expected_single_thread: bool,
) -> None:
    from unittest.mock import MagicMock

    so = MagicMock()
    configure_cuda_session_options(so, patch_type=patch_type)
    if expected_single_thread:
        assert so.intra_op_num_threads == 1
        assert so.inter_op_num_threads == 1
        so.add_session_config_entry.assert_called_once_with("session.intra_op.allow_spinning", "0")
    else:
        so.add_session_config_entry.assert_not_called()

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    fake_session = MagicMock()
    fake_session.get_providers.return_value = ["CUDAExecutionProvider"]
    monkeypatch.setattr(ort, "InferenceSession", lambda *_args, **_kwargs: fake_session)

    dev = DeviceConfig(
        id=1,
        canonical_id="cuda:0",
        provider="cuda",
        device_index=0,
        device_type="GPU",
        name="[CUDA] NVIDIA RTX 4090",
    )
    so_via_create = MagicMock()
    so_via_create.has_providers.return_value = False
    dev.create_session(b"dummy", patch_type=patch_type, so=so_via_create)
    if expected_single_thread:
        assert so_via_create.intra_op_num_threads == 1
        assert so_via_create.inter_op_num_threads == 1
        so_via_create.add_session_config_entry.assert_called_once_with("session.intra_op.allow_spinning", "0")
    else:
        so_via_create.add_session_config_entry.assert_not_called()
