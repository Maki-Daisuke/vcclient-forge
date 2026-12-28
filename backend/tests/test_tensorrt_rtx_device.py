from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, numpy_helper
from onnx.helper import make_graph, make_model, make_node, make_opsetid, make_tensor_value_info

from tests.conftest import build_synthetic_rmvpe_onnx
from vcclient.device.data_types import DeviceConfig
from vcclient.device.device_manager import find_tensorrt_rtx_ep_device, reload_device_catalog
from vcclient.device.providers.tensorrt_rtx import (
    TENSORRT_RTX_EP_NAME,
    configure_tensorrt_rtx_session_options,
    detect_tensorrt_rtx_devices,
    is_tensorrt_rtx_available,
)
from vcclient.device.tensorrt_rtx_patch import (
    patch_rmvpe_model_for_tensorrt_rtx,
    resolve_or_build_trt_rtx_rmvpe_payload,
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


@pytest.mark.parametrize(
    ("patch_type", "expected_single_thread"),
    [
        (None, False),
        ("embedder", False),
        ("rmvpe", False),
        ("fcpe", False),
        ("rvc_boost_fused", True),
    ],
)
def test_tensorrt_rtx_session_options_disables_threading_only_for_boost_fused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patch_type: str | None,
    expected_single_thread: bool,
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
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", tmp_path / "trt_cache")
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.setup_tensorrt_rtx_runtime", lambda: None)
    monkeypatch.setattr("onnxruntime.get_ep_devices", lambda: [ep_dev])

    so = MagicMock()
    configure_tensorrt_rtx_session_options(so, device=dev, patch_type=patch_type)
    if expected_single_thread:
        assert so.intra_op_num_threads == 1
        assert so.inter_op_num_threads == 1
        so.add_session_config_entry.assert_called_once_with("session.intra_op.allow_spinning", "0")
    else:
        so.add_session_config_entry.assert_not_called()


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


def _build_structured_rmvpe_onnx(path: Path) -> Path:
    """Build an RMVPE-structured ONNX with Mel Log, Shape-derived Pad, ResU-Net, GRU, and decode head."""
    rng = np.random.default_rng(7)
    waveform = make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
    threshold = make_tensor_value_info("threshold", TensorProto.FLOAT, [1])
    pitchf = make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "frames"])

    mel_w = rng.standard_normal((16, 1, 1024)).astype(np.float32) * 0.05
    conv_w = rng.standard_normal((8, 1, 3, 3)).astype(np.float32) * 0.1
    deconv_w = rng.standard_normal((8, 2, 1, 1)).astype(np.float32) * 0.1
    bn_scale = np.ones(8, dtype=np.float32)
    bn_bias = np.zeros(8, dtype=np.float32)
    bn_mean = np.zeros(8, dtype=np.float32)
    bn_var = np.ones(8, dtype=np.float32)
    gru_w = rng.standard_normal((1, 24, 32)).astype(np.float32) * 0.05
    gru_r = rng.standard_normal((1, 24, 8)).astype(np.float32) * 0.05
    fc_w = rng.standard_normal((8, 1)).astype(np.float32) * 0.5
    hz_scale = np.array([440.0], dtype=np.float32)

    inits = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="ax1"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="idx2"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="ax0"),
        numpy_helper.from_array(np.array([0, 0, 512, 0, 0, 512], dtype=np.int64), name="mel_pads"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0], dtype=np.int64), name="pad_prefix5"),
        numpy_helper.from_array(np.array([1e-5], dtype=np.float32), name="eps"),
        numpy_helper.from_array(np.array([0, 0, 32], dtype=np.int64), name="gru_flat_shape"),
        numpy_helper.from_array(mel_w, name="mel_w"),
        numpy_helper.from_array(conv_w, name="conv_w"),
        numpy_helper.from_array(bn_scale, name="bn_scale"),
        numpy_helper.from_array(bn_bias, name="bn_bias"),
        numpy_helper.from_array(bn_mean, name="bn_mean"),
        numpy_helper.from_array(bn_var, name="bn_var"),
        numpy_helper.from_array(deconv_w, name="deconv_w"),
        numpy_helper.from_array(gru_w, name="gru_w"),
        numpy_helper.from_array(gru_r, name="gru_r"),
        numpy_helper.from_array(fc_w, name="fc_w"),
        numpy_helper.from_array(hz_scale, name="hz_scale"),
    ]

    nodes = [
        make_node("Unsqueeze", ["waveform", "ax1"], ["wave_3d"]),
        make_node("Pad", ["wave_3d", "mel_pads"], ["wave_padded"]),
        make_node("Conv", ["wave_padded", "mel_w"], ["mel_conv"], kernel_shape=[1024], strides=[160]),
        make_node("Abs", ["mel_conv"], ["mel_abs"]),
        make_node("Add", ["mel_abs", "eps"], ["mel_pos"]),
        make_node("Log", ["mel_pos"], ["/rmvpe/mel_extractor/Log_output_0"], name="/rmvpe/mel_extractor/Log"),
        make_node("Shape", ["/rmvpe/mel_extractor/Log_output_0"], ["mel_shape"]),
        make_node("Gather", ["mel_shape", "idx2"], ["mel_t"], axis=0),
        make_node("Sub", ["mel_t", "mel_t"], ["pad_zero"]),
        make_node("Concat", ["pad_prefix5", "pad_zero"], ["pad_spec"], axis=0),
        make_node("Pad", ["/rmvpe/mel_extractor/Log_output_0", "pad_spec"], ["mel_pad"]),
        make_node("Unsqueeze", ["mel_pad", "ax1"], ["unet_in"]),
        make_node("Conv", ["unet_in", "conv_w"], ["unet_c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        make_node("BatchNormalization", ["unet_c", "bn_scale", "bn_bias", "bn_mean", "bn_var"], ["unet_bn"]),
        make_node("Relu", ["unet_bn"], ["unet_r"]),
        make_node("ConvTranspose", ["unet_r", "deconv_w"], ["unet_ct"], kernel_shape=[1, 1]),
        make_node("Transpose", ["unet_ct"], ["unet_tr"], perm=[0, 3, 1, 2]),
        make_node("Reshape", ["unet_tr", "gru_flat_shape"], ["unet_flat"]),
        make_node(
            "Transpose",
            ["unet_flat"],
            ["/rmvpe/model/fc/fc.0/gru/Transpose_output_0"],
            perm=[1, 0, 2],
            name="/rmvpe/model/fc/fc.0/gru/Transpose",
        ),
        make_node(
            "GRU",
            ["/rmvpe/model/fc/fc.0/gru/Transpose_output_0", "gru_w", "gru_r"],
            ["gru_out"],
            hidden_size=8,
            direction="forward",
            name="/rmvpe/model/fc/fc.0/gru/GRU",
        ),
        make_node("Squeeze", ["gru_out", "ax1"], ["gru_sq"]),
        make_node("MatMul", ["gru_sq", "fc_w"], ["fc_out"]),
        make_node("Sigmoid", ["fc_out"], ["salience"]),
        make_node("Mul", ["salience", "hz_scale"], ["hz_raw"]),
        make_node("Mul", ["hz_raw", "threshold"], ["hz_masked"]),
        make_node("Transpose", ["hz_masked"], ["pitchf"], perm=[1, 0]),
    ]
    # Squeeze axis=1 produces [T, 1, 8]; squeeze axes [1, 2] cleanly.
    nodes[20] = make_node("Squeeze", ["gru_out", "sq_axes"], ["gru_sq"])
    inits.append(numpy_helper.from_array(np.array([1, 2], dtype=np.int64), name="sq_axes"))
    # Wait: gru_out is [T, 1, 1, 8] -> Squeeze([1, 2]) gives [T, 8] -> MatMul [8, 1] -> [T, 1] -> Transpose([1,0]) -> [1, T]
    # Update fc_out transpose: [T, 1] -> Transpose([1, 0]) -> [1, T].
    model = make_model(
        make_graph(nodes, "structured_rmvpe_test", [waveform, threshold], [pitchf], initializer=inits),
        ir_version=8,
        opset_imports=[make_opsetid("", 17)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def test_trt_rtx_rmvpe_patch_converts_only_resunet_to_fp16_and_caches(
    tmp_path: Path,
) -> None:
    rmvpe_path = _build_structured_rmvpe_onnx(tmp_path / "rmvpe_struct.onnx")
    cache_dir = tmp_path / "trt_cache"
    cache_dir.mkdir()
    stale = cache_dir / "rmvpe_unet_fp16_0000000000000000.onnx"
    stale.write_bytes(b"stale")

    payload = resolve_or_build_trt_rtx_rmvpe_payload(rmvpe_path, cache_dir=cache_dir)
    cached_files = sorted(p.name for p in cache_dir.glob("rmvpe_unet_fp16_*.onnx"))
    assert len(cached_files) == 1
    assert not stale.exists()

    assert isinstance(payload, Path)
    patched = onnx.load(str(payload))
    wf_dim = patched.graph.input[0].type.tensor_type.shape.dim[1]
    assert wf_dim.dim_param == "samples"

    onnx.checker.check_model(patched)
    node_names = {n.name for n in patched.graph.node}
    assert "/rmvpe/cast_unet_fp16" in node_names
    assert "/rmvpe/cast_unet_fp32" in node_names

    inits = {t.name: t.data_type for t in patched.graph.initializer}
    assert inits["mel_w"] == TensorProto.FLOAT
    assert inits["conv_w"] == TensorProto.FLOAT16
    assert inits["deconv_w"] == TensorProto.FLOAT16
    assert inits["gru_w"] == TensorProto.FLOAT
    assert inits["fc_w"] == TensorProto.FLOAT
    assert inits["pad_prefix5"] == TensorProto.INT64

    # Validate numerical agreement against FP32 CPU reference.
    wav = np.random.default_rng(1).standard_normal((1, 4960), dtype=np.float32) * 0.1
    th = np.array([0.3], dtype=np.float32)
    ref_out = ort.InferenceSession(str(rmvpe_path), providers=["CPUExecutionProvider"]).run(
        ["pitchf"], {"waveform": wav, "threshold": th}
    )[0]
    pat_out = ort.InferenceSession(str(payload), providers=["CPUExecutionProvider"]).run(
        ["pitchf"], {"waveform": wav, "threshold": th}
    )[0]
    np.testing.assert_allclose(pat_out, ref_out, rtol=1e-2, atol=1e-2)
    assert len(patch_rmvpe_model_for_tensorrt_rtx(rmvpe_path)) > 0


def test_trt_rtx_rmvpe_patch_leaves_synthetic_non_resunet_graph_valid(tmp_path: Path) -> None:
    synth_path = build_synthetic_rmvpe_onnx(tmp_path / "synth_rmvpe.onnx")
    cache_dir = tmp_path / "trt_cache"

    payload_dyn = resolve_or_build_trt_rtx_rmvpe_payload(synth_path, cache_dir=cache_dir)
    assert payload_dyn == synth_path
    assert list(cache_dir.glob("rmvpe_unet_fp16_*.onnx")) == []


@pytest.mark.parametrize(
    ("trt_available", "expect_dynamic_profile", "expect_fp16_cast"),
    [
        (True, True, True),
        (False, False, False),
    ],
    ids=["trt_standard_dynamic", "trt_unavailable_cpu_fallback"],
)
def test_device_config_create_session_rmvpe_tensorrt_rtx_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trt_available: bool,
    expect_dynamic_profile: bool,
    expect_fp16_cast: bool,
) -> None:
    rmvpe_path = _build_structured_rmvpe_onnx(tmp_path / "rmvpe_opts.onnx")
    cache_dir = tmp_path / "trt_cache"
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", cache_dir)
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.setup_tensorrt_rtx_runtime", lambda: None)
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.is_tensorrt_rtx_available", lambda: trt_available)

    ep_dev = _fake_ep_device(TENSORRT_RTX_EP_NAME)
    monkeypatch.setattr("onnxruntime.get_ep_devices", lambda: [ep_dev] if trt_available else [])

    dev = DeviceConfig(
        id=1,
        canonical_id="tensorrt_rtx:0",
        provider="tensorrt_rtx",
        device_index=0,
        device_type="GPU",
        name="[TensorRT-RTX] NVIDIA GeForce RTX 4090",
    )
    mock_so = MagicMock()
    mock_so.has_providers.return_value = trt_available
    mock_session = MagicMock()
    mock_session.get_providers.return_value = (
        [TENSORRT_RTX_EP_NAME, "CPUExecutionProvider"] if trt_available else ["CPUExecutionProvider"]
    )

    with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_cls:
        dev.create_session(rmvpe_path, patch_type="rmvpe", so=mock_so)

    loaded_arg = mock_cls.call_args.args[0]
    if trt_available:
        opts = mock_so.add_provider_for_devices.call_args.args[1]
        assert ("nv_profile_min_shapes" in opts) is expect_dynamic_profile
        model = onnx.load_model_from_string(loaded_arg) if isinstance(loaded_arg, bytes) else onnx.load(loaded_arg)
        assert ("/rmvpe/cast_unet_fp16" in {n.name for n in model.graph.node}) is expect_fp16_cast
    else:
        assert loaded_arg == str(rmvpe_path)
        assert list(cache_dir.glob("rmvpe_unet_fp16_*.onnx")) == []


@pytest.mark.skipif(not is_tensorrt_rtx_available(), reason="TensorRT-RTX EP device not available")
def test_tensorrt_rtx_real_rmvpe_fp16_resunet_standard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    rmvpe_path = repo_root / "modules" / "rmvpe" / "rmvpe_20231006.onnx"
    if not rmvpe_path.is_file():
        pytest.skip(f"Real RMVPE model not present at {rmvpe_path}")

    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", tmp_path / "trt_cache")
    dev = detect_tensorrt_rtx_devices()[0]
    cpu_ref = ort.InferenceSession(str(rmvpe_path), providers=["CPUExecutionProvider"])
    th = np.array([0.3], dtype=np.float32)

    t = np.arange(10080, dtype=np.float32) / 16000.0
    voiced_wave = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    # Standard Mode: dynamic profile accepts both 32-frame-aligned and non-aligned lengths.
    std_sess, _, _ = dev.create_session(rmvpe_path, patch_type="rmvpe")
    try:
        assert TENSORRT_RTX_EP_NAME in std_sess.get_providers()
        std_sess.disable_fallback()
        for n_samples in (4960, 7000):
            x = voiced_wave[:n_samples].reshape(1, n_samples)
            actual = std_sess.run(["pitchf"], {"waveform": x, "threshold": th})[0]
            expected = cpu_ref.run(["pitchf"], {"waveform": x, "threshold": th})[0]
            assert actual.shape == expected.shape
            np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=0.5)
    finally:
        del std_sess


def test_prepare_tensorrt_rtx_model_routes_embedder_to_fp16_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcclient.device.providers.tensorrt_rtx import prepare_tensorrt_rtx_model

    cache_dir = tmp_path / "trt_cache"
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", cache_dir)
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.is_tensorrt_rtx_available", lambda: True)

    fake_emb = tmp_path / "contentvec_like.onnx"
    fake_emb.write_bytes(b"placeholder")
    patched_path = cache_dir / "embedder_fp16_mock.onnx"

    seen: list[tuple[Path, Path]] = []

    def _fake_resolve(model_source, *, cache_dir: Path, max_entries: int = 2):
        seen.append((Path(model_source), cache_dir))
        return patched_path

    monkeypatch.setattr(
        "vcclient.device.fp16_patch.resolve_or_build_trt_rtx_embedder_payload",
        _fake_resolve,
    )
    payload, out_patch_type = prepare_tensorrt_rtx_model(fake_emb, patch_type="embedder")
    assert payload == patched_path
    assert out_patch_type == "embedder"
    assert seen == [(fake_emb, cache_dir.resolve())]
