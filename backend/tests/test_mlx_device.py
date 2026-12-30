from __future__ import annotations

import gc
import json
import subprocess
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from tests.conftest import MinimalRvcOnnxModels
from tests.test_rvc_progressive_trim import _build_structured_rvc_onnx
from vcclient.device import device_selector
from vcclient.device.data_types import DeviceConfig
from vcclient.device.fp16_patch import convert_rvc_to_selective_fp16
from vcclient.device.providers import cpu as cpu_provider
from vcclient.device.providers import mlx as mlx_provider
from vcclient.device.providers.mlx import (
    MLX_EP_NAME,
    MlxInferenceSession,
    configure_mlx_session_options,
    detect_mlx_devices,
    is_mlx_available,
    prepare_mlx_model,
    wrap_mlx_session,
)
from vcclient.device.rvc_boost import (
    _build_boost_fused_file,
    rewrite_1d_conv_transpose_to_2d,
    rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul,
    rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul,
    rewrite_rvc_enc_flow_conv1d_to_im2col_matmul,
    try_build_boost_fused_runner,
)
from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan
from vcclient.device.tensorrt_rtx_patch import _convert_rmvpe_resunet_to_fp16
from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_f0 import RVCInferencerOnnxF0
from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_nof0 import RVCInferencerOnnxNoF0


def _mlx_device(device_index: int = 0) -> DeviceConfig:
    return DeviceConfig(
        id=1,
        canonical_id=f"mlx:{device_index}",
        provider="mlx",
        device_index=device_index,
        device_type="GPU",
        name="[MLX] Apple M2",
    )


@pytest.mark.parametrize(
    ("mlx_available", "expected_providers"),
    [
        (True, [MLX_EP_NAME, "CPUExecutionProvider"]),
        (False, ["CPUExecutionProvider"]),
    ],
    ids=["mlx_available", "mlx_unavailable_fallback"],
)
def test_mlx_provider_resolution_and_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    mlx_available: bool,
    expected_providers: list[str],
) -> None:
    monkeypatch.setattr(mlx_provider, "is_mlx_available", lambda: mlx_available)
    dev = _mlx_device()
    providers, opts = dev._resolve_provider()
    assert providers == expected_providers
    assert len(opts) == len(expected_providers)
    assert all(opt == {} for opt in opts)


@pytest.mark.parametrize(
    ("profiler_payload", "expected_devices"),
    [
        (
            {
                "SPDisplaysDataType": [
                    {"sppci_model": "Apple M2", "spdisplays_vram": "16 GB"},
                ]
            },
            [("mlx:0", "[MLX] Apple M2", 16 * 1024 * 1024 * 1024)],
        ),
        (
            {"SPDisplaysDataType": []},
            [("mlx:0", "[MLX] Apple Silicon GPU", 0)],
        ),
    ],
    ids=["apple_m2_16gb", "empty_profiler_fallback"],
)
def test_detect_mlx_devices_parses_system_profiler_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    profiler_payload: dict[str, Any],
    expected_devices: list[tuple[str, str, int]],
) -> None:
    monkeypatch.setattr(mlx_provider.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(mlx_provider, "is_mlx_available", lambda: True)
    fake_proc = subprocess.CompletedProcess(
        args=["system_profiler", "SPDisplaysDataType", "-json"],
        returncode=0,
        stdout=json.dumps(profiler_payload),
        stderr="",
    )
    monkeypatch.setattr(mlx_provider.subprocess, "run", lambda *_, **__: fake_proc)

    detected = detect_mlx_devices()
    assert [(d.canonical_id, d.name, d.adapter_ram) for d in detected] == expected_devices
    assert all(d.provider == "mlx" and d.device_type == "GPU" for d in detected)


def test_configure_mlx_session_options_sets_wired_limit() -> None:
    so = MagicMock(spec=ort.SessionOptions)
    configure_mlx_session_options(so, patch_type="rvc")
    so.add_session_config_entry.assert_called_once_with(
        "ep.mlx.wired_limit_bytes",
        str(2 * 1024 * 1024 * 1024),
    )


def test_mlx_inference_session_routes_cross_thread_calls_to_single_worker_zero_alloc() -> None:
    seen_thread_ids: list[int] = []

    class ThreadAffineStubSession:
        def __init__(self) -> None:
            self._bound_tid: int | None = None

        def get_providers(self) -> list[str]:
            return [MLX_EP_NAME, "CPUExecutionProvider"]

        def _check_thread(self) -> None:
            tid = threading.get_ident()
            seen_thread_ids.append(tid)
            if self._bound_tid is None:
                self._bound_tid = tid
            elif self._bound_tid != tid:
                raise RuntimeError(f"Thread affinity violated: {self._bound_tid} != {tid}")

        def run(self, output_names: Any, input_feed: dict[str, Any], run_options: Any = None) -> list[np.ndarray]:
            del output_names, run_options
            self._check_thread()
            if input_feed.get("fail"):
                raise ValueError("expected test failure")
            return [input_feed["x"]]

        def run_with_iobinding(self, iobinding: Any, run_options: Any = None) -> None:
            del iobinding, run_options
            self._check_thread()

    stub = ThreadAffineStubSession()
    wrapped = wrap_mlx_session(stub)  # type: ignore[arg-type]
    assert isinstance(wrapped, MlxInferenceSession)
    assert wrap_mlx_session(wrapped) is wrapped
    assert wrapped.get_providers() == [MLX_EP_NAME, "CPUExecutionProvider"]

    sample = np.ones((1, 4), dtype=np.float32)
    feed = {"x": sample}
    dummy_iob = object()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(wrapped.run, None, feed) for _ in range(8)]
        futures.extend(pool.submit(wrapped.run_with_iobinding, dummy_iob) for _ in range(8))
        for fut in futures:
            fut.result()

    assert len(seen_thread_ids) == 16
    assert len(set(seen_thread_ids)) == 1
    assert seen_thread_ids[0] != threading.get_ident()

    with pytest.raises(ValueError, match="expected test failure"):
        wrapped.run(None, {"fail": True})

    # Verify steady-state cross-thread run_with_iobinding allocates ~0 bytes on Python heap.
    wrapped.run_with_iobinding(dummy_iob)
    was_gc_enabled = gc.isenabled()
    gc.disable()
    tracemalloc.start()
    try:
        wrapped.run_with_iobinding(dummy_iob)
        tracemalloc.reset_peak()
        for _ in range(16):
            wrapped.run_with_iobinding(dummy_iob)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if was_gc_enabled:
            gc.enable()

    assert peak_bytes < 1024


def test_prepare_mlx_model_caches_selective_fp16_and_stft_rewrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mlx_provider, "is_mlx_available", lambda: True)
    monkeypatch.setattr(mlx_provider, "MlxCacheDir", tmp_path / "mlx_cache")

    # 1. Synthetic minimal identity graph with 0 qualifying compute/STFT nodes passes through unchanged.
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    noop_bytes = helper.make_model(
        helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "noop", [x_vi], [y_vi]),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    ).SerializeToString()
    assert prepare_mlx_model(noop_bytes, "fcpe") == noop_bytes

    # 2. Structured RVC graph converts eligible Conv/ConvTranspose nodes to FP16 and caches on disk.
    rvc_src = _build_structured_rvc_onnx(tmp_path / "struct_rvc.onnx", is_f0=True, channels=8, upsample_rate=4)
    rvc_cached_1 = prepare_mlx_model(rvc_src, "rvc")
    assert isinstance(rvc_cached_1, Path) and rvc_cached_1.is_file()
    rvc_model = onnx.load(str(rvc_cached_1))
    assert any(init.data_type == TensorProto.FLOAT16 for init in rvc_model.graph.initializer)
    assert prepare_mlx_model(rvc_src, "rvc") == rvc_cached_1

    # 3. STFT-containing FCPE graph rewrites STFT -> Conv1D and caches on disk.
    sig_in = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 64])
    stft_out = helper.make_tensor_value_info("spec", TensorProto.FLOAT, [1, 5, 5, 2])
    step_init = helper.make_tensor("hop", TensorProto.INT64, [], [8])
    win_init = helper.make_tensor("win", TensorProto.FLOAT, [8], [1.0] * 8)
    nfft_init = helper.make_tensor("nfft", TensorProto.INT64, [], [8])
    stft_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("STFT", ["audio", "hop", "win", "nfft"], ["spec"], name="test_stft", onesided=1)],
            "fcpe_stft",
            [sig_in],
            [stft_out],
            initializer=[step_init, win_init, nfft_init],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    fcpe_src = tmp_path / "fcpe_stft.onnx"
    onnx.save(stft_model, fcpe_src)
    fcpe_cached = prepare_mlx_model(fcpe_src, "fcpe")
    assert isinstance(fcpe_cached, Path) and fcpe_cached.is_file()
    rewritten_fcpe = onnx.load(str(fcpe_cached))
    assert not any(n.op_type == "STFT" for n in rewritten_fcpe.graph.node)
    assert any(n.op_type == "Conv" for n in rewritten_fcpe.graph.node)


def _build_synthetic_rmvpe_resunet_onnx(
    *,
    spatial_h: int,
    spatial_w: int = 4,
    c_in: int = 8,
    c_out: int = 8,
    has_bias: bool = True,
    seed: int = 7,
) -> onnx.ModelProto:
    """Build a minimal ResU-Net + GRU ONNX graph matching RMVPE's intermediate Conv names."""
    rng = np.random.default_rng(seed)
    x_vi = helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, c_in, spatial_h, spatial_w])
    y_vi = helper.make_tensor_value_info("gru_out", TensorProto.FLOAT, [1, spatial_h * spatial_w, 4])

    w3_arr = rng.standard_normal((c_out, c_in, 3, 3), dtype=np.float32) * 0.2
    w1_arr = rng.standard_normal((c_out, c_in, 1, 1), dtype=np.float32) * 0.2
    gru_w_arr = rng.standard_normal((2, 12, c_out), dtype=np.float32) * 0.1
    gru_r_arr = rng.standard_normal((2, 12, 4), dtype=np.float32) * 0.1
    gru_b_arr = np.zeros((2, 24), dtype=np.float32)

    inits = [
        numpy_helper.from_array(w3_arr, name="w3"),
        numpy_helper.from_array(w1_arr, name="w1"),
        numpy_helper.from_array(gru_w_arr, name="gru_w"),
        numpy_helper.from_array(gru_r_arr, name="gru_r"),
        numpy_helper.from_array(gru_b_arr, name="gru_b"),
        helper.make_tensor("flat_shape", TensorProto.INT64, [3], [1, c_out, spatial_h * spatial_w]),
        helper.make_tensor("ax0", TensorProto.INT64, [1], [0]),
        helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("mean_ax", TensorProto.INT64, [1], [1]),
    ]
    conv3_inputs = ["mel_log_out", "w3"]
    if has_bias:
        b3_arr = rng.standard_normal((c_out,), dtype=np.float32) * 0.1
        inits.append(numpy_helper.from_array(b3_arr, name="b3"))
        conv3_inputs.append("b3")

    nodes = [
        helper.make_node("Identity", ["mel"], ["/rmvpe/mel_extractor/Log_output_0"], name="/rmvpe/mel_extractor/Log"),
        helper.make_node(
            "Conv",
            conv3_inputs,
            ["conv3_out"],
            name="/rmvpe/model/unet/intermediate/0/conv/0/Conv",
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node(
            "Conv",
            ["mel_log_out", "w1"],
            ["conv1_out"],
            name="/rmvpe/model/unet/intermediate/0/shortcut/Conv",
            kernel_shape=[1, 1],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
        ),
        helper.make_node("Add", ["conv3_out", "conv1_out"], ["res_out"], name="/rmvpe/model/unet/intermediate/0/Add"),
        helper.make_node("Reshape", ["res_out", "flat_shape"], ["res_flat"]),
        helper.make_node("Transpose", ["res_flat"], ["gru_in"], perm=[2, 0, 1]),
        helper.make_node(
            "GRU",
            ["gru_in", "gru_w", "gru_r", "gru_b"],
            ["gru_y"],
            name="/rmvpe/model/fc/gru/GRU",
            direction="bidirectional",
            hidden_size=4,
            linear_before_reset=1,
        ),
        helper.make_node("ReduceMean", ["gru_y", "mean_ax"], ["gru_mean"], keepdims=0),
        helper.make_node("Transpose", ["gru_mean"], ["gru_out"], perm=[1, 0, 2]),
    ]
    nodes[1].input[0] = "/rmvpe/mel_extractor/Log_output_0"
    nodes[2].input[0] = "/rmvpe/mel_extractor/Log_output_0"
    graph = helper.make_graph(nodes, "synthetic_rmvpe_resunet", [x_vi], [y_vi], initializer=inits)
    return helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])


def test_mlx_boost_mode_fuses_rmvpe_fcpe_and_nof0(
    tmp_path: Path,
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vcclient.device.rvc_boost.BoostOnnxCacheDir", tmp_path / "boost_cache")
    mlx_dev = _mlx_device()
    plan = calculate_rvc_trim_plan(chunk_sec=0.08, extra_frame_sec=0.40, max_formant_shift=0.0)
    rvc_f0 = _build_structured_rvc_onnx(
        tmp_path / "boost_f0.onnx",
        is_f0=True,
        channels=768,
        upsample_rate=400,
    )
    rvc_nof0 = _build_structured_rvc_onnx(
        tmp_path / "boost_nof0.onnx",
        is_f0=False,
        channels=768,
        upsample_rate=400,
    )

    real_create_session = ort.InferenceSession

    def fake_create_mlx_session(
        self: DeviceConfig,
        model_payload: str | bytes | Path,
        patch_type: str | None = None,
        so: ort.SessionOptions | None = None,
        **kwargs: Any,
    ) -> tuple[Any, list[str], list[dict[str, Any]]]:
        del self, patch_type, kwargs
        cpu_sess = real_create_session(
            str(model_payload) if isinstance(model_payload, Path) else model_payload,
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

        class FakeMlxBackedSession:
            def get_providers(self) -> list[str]:
                return [MLX_EP_NAME, "CPUExecutionProvider"]

            def __getattr__(self, attr: str) -> Any:
                return getattr(cpu_sess, attr)

        return (
            wrap_mlx_session(FakeMlxBackedSession()),  # type: ignore[arg-type]
            [MLX_EP_NAME, "CPUExecutionProvider"],
            [{}, {}],
        )

    monkeypatch.setattr(DeviceConfig, "create_session", fake_create_mlx_session)

    cases = [
        (True, "rmvpe", synthetic_rvc_modules.rmvpe, rvc_f0),
        (True, "fcpe", synthetic_rvc_modules.fcpe, rvc_f0),
        (False, "fcpe", None, rvc_nof0),
    ]
    for is_f0, pitch_type, pitch_path, rvc_path in cases:
        runner = try_build_boost_fused_runner(
            device=mlx_dev,
            embedder_path=synthetic_rvc_modules.embedder,
            embedder_output_name="unit12",
            emb_channels=768,
            pitch_path=pitch_path,
            pitch_estimator_type=pitch_type,
            rvc_path=rvc_path,
            is_f0=is_f0,
            convert_size=8320,
            hop_frames=8,
            extra_frame_sec=0.40,
            sample_rate=40000,
            trim_plan=plan,
            formant_shift=0.0,
        )
        assert runner is not None
        input_names = {inp.name for inp in runner.onnx_session.get_inputs()}
        assert "p_len" not in input_names
        out = runner.run(np.zeros((8320,), dtype=np.float32), pitch_shift=0)
        assert out.shape == (plan.dec_frames * 400,)


@pytest.mark.parametrize(
    ("spatial_h", "has_bias", "expected_k_mult"),
    [
        (1, True, 3),
        (1, False, 3),
        (2, True, 9),
        (3, False, 9),
    ],
    ids=["H1_bias", "H1_nobias", "H2_bias", "H3_nobias"],
)
def test_rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul(
    spatial_h: int,
    has_bias: bool,
    expected_k_mult: int,
) -> None:
    c_in, c_out, spatial_w = 8, 8, 4
    orig_model = _build_synthetic_rmvpe_resunet_onnx(
        spatial_h=spatial_h,
        spatial_w=spatial_w,
        c_in=c_in,
        c_out=c_out,
        has_bias=has_bias,
    )
    rewritten = onnx.ModelProto()
    rewritten.CopyFrom(orig_model)
    lowered = rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul(rewritten.graph, spatial_h=spatial_h)
    assert lowered == 1
    onnx.checker.check_model(rewritten)

    # 3x3 intermediate Conv lowered to MatMul; 1x1 shortcut Conv remains intact.
    conv_names = [n.name for n in rewritten.graph.node if n.op_type == "Conv"]
    assert conv_names == ["/rmvpe/model/unet/intermediate/0/shortcut/Conv"]
    init_map = {init.name: init for init in rewritten.graph.initializer}
    assert "w3" not in init_map
    assert list(init_map["__im2col_0_W_mm"].dims) == [expected_k_mult * c_in, c_out]

    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, c_in, spatial_h, spatial_w), dtype=np.float32)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    ref_out = ort.InferenceSession(orig_model.SerializeToString(), so, providers=["CPUExecutionProvider"]).run(
        None, {"mel": x}
    )[0]
    im2col_out = ort.InferenceSession(rewritten.SerializeToString(), so, providers=["CPUExecutionProvider"]).run(
        None, {"mel": x}
    )[0]
    np.testing.assert_allclose(im2col_out, ref_out, atol=1e-5)

    # Chaining selective FP16 conversion converts __im2col_0_W_mm cleanly.
    fp16_model, converted = _convert_rmvpe_resunet_to_fp16(rewritten)
    assert converted > 0
    onnx.checker.check_model(fp16_model)
    fp16_inits = {init.name: init for init in fp16_model.graph.initializer}
    assert fp16_inits["__im2col_0_W_mm"].data_type == TensorProto.FLOAT16
    fp16_out = ort.InferenceSession(fp16_model.SerializeToString(), so, providers=["CPUExecutionProvider"]).run(
        None, {"mel": x}
    )[0]
    np.testing.assert_allclose(fp16_out, ref_out, atol=1e-2)


def test_build_boost_fused_file_scopes_rmvpe_im2col_to_opt_in(
    tmp_path: Path,
    synthetic_rvc_modules: MinimalRvcOnnxModels,
) -> None:
    rmvpe_src = tmp_path / "rmvpe_3x3.onnx"
    waveform = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
    threshold = helper.make_tensor_value_info("threshold", TensorProto.FLOAT, [1])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "frames"])
    rng = np.random.default_rng(1)
    w_arr = rng.standard_normal((4, 4, 3, 3), dtype=np.float32) * 0.1
    inits = [
        numpy_helper.from_array(w_arr, name="w3"),
        helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0]),
        helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("ax23", TensorProto.INT64, [2], [2, 3]),
        helper.make_tensor("in_shp", TensorProto.INT64, [4], [1, 4, 2, 4]),
        helper.make_tensor("pad_spec", TensorProto.INT64, [4], [0, 80, 0, 80]),
        helper.make_tensor("pad_val", TensorProto.FLOAT, [], [0.0]),
        helper.make_tensor("out_shp", TensorProto.INT64, [1], [-1]),
        helper.make_tensor("div_c", TensorProto.FLOAT, [1], [1.0]),
    ]
    nodes = [
        helper.make_node("Abs", ["waveform"], ["abs_w"]),
        helper.make_node("Pad", ["abs_w", "pad_spec", "pad_val"], ["abs_pad"]),
        helper.make_node("Unsqueeze", ["abs_pad", "ax1"], ["w3d"]),
        helper.make_node("AveragePool", ["w3d"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Squeeze", ["pooled", "ax1"], ["frames_2d"]),
        helper.make_node(
            "ConstantOfShape", ["in_shp"], ["conv_in"], value=helper.make_tensor("v", TensorProto.FLOAT, [1], [0.1])
        ),
        helper.make_node(
            "Conv",
            ["conv_in", "w3"],
            ["conv_out"],
            name="/rmvpe/model/unet/intermediate/0/conv/0/Conv",
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("ReduceMean", ["conv_out", "ax23"], ["conv_rm"], keepdims=0),
        helper.make_node("ReduceMean", ["conv_rm", "ax1"], ["conv_scalar"], keepdims=1),
        helper.make_node("Mul", ["conv_scalar", "zero_f"], ["conv_zero"]),
        helper.make_node("Mul", ["threshold", "zero_f"], ["th_zero"]),
        helper.make_node("Add", ["frames_2d", "conv_zero"], ["p0"]),
        helper.make_node("Add", ["p0", "th_zero"], ["pitchf"]),
    ]
    graph = helper.make_graph(nodes, "rmvpe_im2col_scope", [waveform, threshold], [pitchf], initializer=inits)
    onnx.save(helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)]), rmvpe_src)

    plan = calculate_rvc_trim_plan(chunk_sec=0.08, extra_frame_sec=0.50, max_formant_shift=0.0)
    rvc_f0 = _build_structured_rvc_onnx(tmp_path / "rvc_f0.onnx", is_f0=True, channels=768, upsample_rate=400)

    out_off = tmp_path / "fused_no_im2col.onnx"
    _build_boost_fused_file(
        out_off,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=rmvpe_src,
        pitch_estimator_type="rmvpe",
        rvc_path=rvc_f0,
        is_f0=True,
        convert_size=10080,
        hop_frames=8,
        extra_frame_sec=0.50,
        trim_plan=plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        rewrite_rmvpe_im2col=False,
    )
    m_off = onnx.load(str(out_off), load_external_data=False)
    assert any(
        n.op_type == "Conv" and "/rmvpe/model/unet/intermediate/0/conv/0/Conv" in (n.name or "")
        for n in m_off.graph.node
    )

    out_on = tmp_path / "fused_im2col.onnx"
    _build_boost_fused_file(
        out_on,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=rmvpe_src,
        pitch_estimator_type="rmvpe",
        rvc_path=rvc_f0,
        is_f0=True,
        convert_size=10080,
        hop_frames=8,
        extra_frame_sec=0.50,
        trim_plan=plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        rewrite_rmvpe_im2col=True,
    )
    m_on = onnx.load(str(out_on), load_external_data=False)
    assert not any(
        n.op_type == "Conv" and "/rmvpe/model/unet/intermediate/0/conv/0/Conv" in (n.name or "")
        for n in m_on.graph.node
    )
    assert any(
        n.op_type == "MatMul" and "/rmvpe/model/unet/intermediate/0/conv/0/Conv_MatMul" in (n.name or "")
        for n in m_on.graph.node
    )


def test_rvc_inferencer_static_shape_padding_and_slicing(tmp_path: Path) -> None:
    def build_static_rvc_onnx(path: Path, *, target_frames: int, is_f0: bool) -> Path:
        feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, target_frames, 768])
        p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
        sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
        audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, target_frames])
        ax2 = helper.make_tensor("ax2", TensorProto.INT64, [1], [2])
        zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])

        nodes = [
            helper.make_node("ReduceMean", ["feats", "ax2"], ["f_mean"], keepdims=1),
            helper.make_node("Cast", ["p_len"], ["pl_f"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["pl_f", "sid_f"], ["m1"]),
            helper.make_node("Mul", ["m1", "zero"], ["mz"]),
        ]
        if is_f0:
            pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, target_frames])
            pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, target_frames])
            inputs = [feats, p_len, pitch, pitchf, sid]
            nodes.extend(
                [
                    helper.make_node("Cast", ["pitch"], ["p_f"], to=TensorProto.FLOAT),
                    helper.make_node("Add", ["p_f", "pitchf"], ["p_sum"]),
                    helper.make_node("Mul", ["p_sum", "zero"], ["pz"]),
                    helper.make_node("Unsqueeze", ["pz", "ax2"], ["pz_3d"]),
                    helper.make_node("Add", ["f_mean", "pz_3d"], ["fm1"]),
                    helper.make_node("Add", ["fm1", "mz"], ["fm2"]),
                    helper.make_node("Transpose", ["fm2"], ["audio"], perm=[0, 2, 1]),
                ]
            )
        else:
            inputs = [feats, p_len, sid]
            nodes.extend(
                [
                    helper.make_node("Add", ["f_mean", "mz"], ["fm2"]),
                    helper.make_node("Transpose", ["fm2"], ["audio"], perm=[0, 2, 1]),
                ]
            )
        graph = helper.make_graph(nodes, "static_rvc", inputs, [audio], initializer=[ax2, zero])
        model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
        onnx.save(model, path)
        return path

    f0_path = build_static_rvc_onnx(tmp_path / "static_f0_30.onnx", target_frames=30, is_f0=True)
    inf_f0 = RVCInferencerOnnxF0().load_model(
        f0_path, device=0, inferencer_type_version="v2.2", target_frames=30, sample_rate=40000
    )

    feats_short = np.full((1, 25, 768), 0.5, dtype=np.float32)
    pitch_short = np.ones((1, 25), dtype=np.int64)
    pitchf_short = np.ones((1, 25), dtype=np.float32)
    out_short = inf_f0.infer(feats_short, np.array([25]), pitch_short, pitchf_short, np.array([0]))
    assert out_short.shape == (30,)
    np.testing.assert_allclose(out_short[:25], 0.5)
    np.testing.assert_allclose(out_short[25:], 0.0)

    feats_long = np.linspace(0.1, 0.8, 35, dtype=np.float32)[None, :, None].repeat(768, axis=2)
    pitch_long = np.ones((1, 35), dtype=np.int64)
    pitchf_long = np.ones((1, 35), dtype=np.float32)
    out_long = inf_f0.infer(feats_long, np.array([35]), pitch_long, pitchf_long, np.array([0]))
    assert out_long.shape == (30,)
    np.testing.assert_allclose(out_long, feats_long[0, :30, 0], atol=1e-5)

    nof0_path = build_static_rvc_onnx(tmp_path / "static_nof0_20.onnx", target_frames=20, is_f0=False)
    inf_nof0 = RVCInferencerOnnxNoF0().load_model(
        nof0_path, device=0, inferencer_type_version="v2.2", target_frames=20, sample_rate=40000
    )
    out_nof0 = inf_nof0.infer(feats_short, np.array([25]), pitch_short, pitchf_short, np.array([0]))
    assert out_nof0.shape == (20,)
    np.testing.assert_allclose(out_nof0, 0.5)


@pytest.mark.skipif(not is_mlx_available(), reason="Requires macOS Apple Silicon with Metal GPU and MLX EP")
def test_live_mlx_execution_across_threads() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])
    two = helper.make_tensor("two", TensorProto.FLOAT, [1], [2.0])
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [1], [0.5])
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["x", "two"], ["mx"]),
            helper.make_node("Add", ["mx", "bias"], ["y"]),
        ],
        "mlx_live_smoke",
        [x_vi],
        [y_vi],
        initializer=[two, bias],
    )
    model_bytes = helper.make_model(
        graph,
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    ).SerializeToString()

    session, providers, _ = _mlx_device().create_session(model_bytes)
    assert MLX_EP_NAME in providers
    assert MLX_EP_NAME in session.get_providers()

    x = np.arange(16, dtype=np.float32).reshape(1, 16)
    expected = x * 2.0 + 0.5
    out_main = session.run(None, {"x": x})[0]
    np.testing.assert_allclose(out_main, expected, atol=1e-5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: session.run(None, {"x": x})[0], range(4)))
    for res in results:
        np.testing.assert_allclose(res, expected, atol=1e-5)


def _build_synthetic_rvc_enc_flow_onnx(
    *,
    k_enc: int,
    k_flow: int,
    dil_flow: int,
    has_bias: bool,
    channels: int = 8,
    seed: int = 19,
) -> onnx.ModelProto:
    """Build a minimal graph covering `/enc_p/`, `/flow/`, `cond_layer`, and `/dec/` 1D Convs."""
    rng = np.random.default_rng(seed)
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, channels, "seq"])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, channels, "seq"])

    w_q = rng.standard_normal((channels, channels, 1), dtype=np.float32) * 0.2
    w_enc = rng.standard_normal((channels, channels, k_enc), dtype=np.float32) * 0.2
    w_flow = rng.standard_normal((channels, channels, k_flow), dtype=np.float32) * 0.2
    w_cond = rng.standard_normal((channels, channels, 1), dtype=np.float32) * 0.2
    w_dec = rng.standard_normal((channels, channels, 3), dtype=np.float32) * 0.2

    inits = [
        numpy_helper.from_array(w_q, name="w_q"),
        numpy_helper.from_array(w_enc, name="w_enc"),
        numpy_helper.from_array(w_flow, name="w_flow"),
        numpy_helper.from_array(w_cond, name="w_cond"),
        numpy_helper.from_array(w_dec, name="w_dec"),
    ]
    q_ins = ["x", "w_q"]
    enc_ins = ["q_out", "w_enc"]
    flow_ins = ["enc_out", "w_flow"]
    if has_bias:
        for bname in ("b_q", "b_enc", "b_flow"):
            inits.append(numpy_helper.from_array(rng.standard_normal((channels,), dtype=np.float32) * 0.1, name=bname))
        q_ins.append("b_q")
        enc_ins.append("b_enc")
        flow_ins.append("b_flow")

    pad_enc = k_enc // 2
    pad_flow = dil_flow * (k_flow // 2)
    nodes = [
        helper.make_node(
            "Conv",
            q_ins,
            ["q_out"],
            name="/enc_p/attn/conv_q/Conv",
            kernel_shape=[1],
            strides=[1],
            pads=[0, 0],
        ),
        helper.make_node(
            "Conv",
            enc_ins,
            ["enc_out"],
            name="/enc_p/ffn/conv_1/Conv",
            kernel_shape=[k_enc],
            strides=[1],
            pads=[pad_enc, pad_enc],
        ),
        helper.make_node(
            "Conv",
            flow_ins,
            ["flow_out"],
            name="/flow/wn/in_layers/Conv",
            kernel_shape=[k_flow],
            strides=[1],
            dilations=[dil_flow],
            pads=[pad_flow, pad_flow],
        ),
        helper.make_node(
            "Conv",
            ["flow_out", "w_cond"],
            ["cond_out"],
            name="/flow/wn/cond_layer/Conv",
            kernel_shape=[1],
            strides=[1],
            pads=[0, 0],
        ),
        helper.make_node(
            "Conv",
            ["cond_out", "w_dec"],
            ["y"],
            name="/dec/resblock/Conv",
            kernel_shape=[3],
            strides=[1],
            pads=[1, 1],
        ),
    ]
    graph = helper.make_graph(nodes, "synthetic_rvc_enc_flow", [x_vi], [y_vi], initializer=inits)
    return helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])


@pytest.mark.parametrize(
    ("k_enc", "k_flow", "dil_flow", "has_bias"),
    [
        (3, 5, 1, True),
        (3, 5, 1, False),
        (3, 3, 2, True),
    ],
    ids=["k3_k5_bias", "k3_k5_nobias", "k3_k3d2_bias"],
)
def test_rewrite_rvc_enc_flow_conv1d_to_im2col_matmul(
    k_enc: int,
    k_flow: int,
    dil_flow: int,
    has_bias: bool,
) -> None:
    orig_model = _build_synthetic_rvc_enc_flow_onnx(
        k_enc=k_enc,
        k_flow=k_flow,
        dil_flow=dil_flow,
        has_bias=has_bias,
    )
    rewritten = onnx.ModelProto()
    rewritten.CopyFrom(orig_model)
    lowered = rewrite_rvc_enc_flow_conv1d_to_im2col_matmul(rewritten.graph)
    assert lowered == 3
    onnx.checker.check_model(rewritten)

    conv_names = [n.name for n in rewritten.graph.node if n.op_type == "Conv"]
    assert conv_names == ["/flow/wn/cond_layer/Conv", "/dec/resblock/Conv"]
    init_names = {init.name for init in rewritten.graph.initializer}
    assert {"w_q", "w_enc", "w_flow"}.isdisjoint(init_names)
    assert {"w_cond", "w_dec"}.issubset(init_names)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    ref_sess = ort.InferenceSession(orig_model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    im_sess = ort.InferenceSession(rewritten.SerializeToString(), so, providers=["CPUExecutionProvider"])
    fp16_model, converted = convert_rvc_to_selective_fp16(rewritten)
    assert converted > 0
    onnx.checker.check_model(fp16_model)
    fp16_inits = {init.name: init for init in fp16_model.graph.initializer}
    im_weight_inits = [v for k, v in fp16_inits.items() if "__im1d_W_mm" in k]
    assert len(im_weight_inits) == 3
    assert all(init.data_type == TensorProto.FLOAT16 for init in im_weight_inits)
    assert fp16_inits["w_cond"].data_type == TensorProto.FLOAT
    fp16_sess = ort.InferenceSession(fp16_model.SerializeToString(), so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(77)
    for seq_len in (12, 42):
        x = rng.standard_normal((1, 8, seq_len), dtype=np.float32)
        ref_out = ref_sess.run(None, {"x": x})[0]
        im_out = im_sess.run(None, {"x": x})[0]
        fp16_out = fp16_sess.run(None, {"x": x})[0]
        np.testing.assert_allclose(im_out, ref_out, atol=1e-5)
        np.testing.assert_allclose(fp16_out, ref_out, atol=1e-2)


def test_build_boost_fused_file_scopes_rvc_enc_flow_im2col_to_opt_in(
    tmp_path: Path,
    synthetic_rvc_modules: MinimalRvcOnnxModels,
) -> None:
    rvc_src = tmp_path / "rvc_enc_flow.onnx"
    channels, upsample = 8, 400
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "time", channels])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "time"])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "time"])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "samples"])

    rng = np.random.default_rng(11)
    inits = [
        numpy_helper.from_array(rng.standard_normal((channels, channels, 3), dtype=np.float32) * 0.1, name="w_enc"),
        numpy_helper.from_array(rng.standard_normal((channels, channels, 5), dtype=np.float32) * 0.1, name="w_flow"),
        numpy_helper.from_array(rng.standard_normal((channels, channels, 1), dtype=np.float32) * 0.1, name="w_cond"),
        numpy_helper.from_array(rng.standard_normal((channels, channels, 3), dtype=np.float32) * 0.1, name="w_dec"),
        helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0]),
        helper.make_tensor("tile_reps", TensorProto.INT64, [3], [1, 1, upsample]),
        helper.make_tensor("out_shp", TensorProto.INT64, [3], [1, 1, -1]),
    ]
    nodes = [
        helper.make_node("Transpose", ["feats"], ["f_ncl"], perm=[0, 2, 1]),
        helper.make_node(
            "Conv",
            ["f_ncl", "w_enc"],
            ["enc_out"],
            name="/enc_p/ffn/conv_1/Conv",
            kernel_shape=[3],
            strides=[1],
            pads=[1, 1],
        ),
        helper.make_node(
            "Conv",
            ["enc_out", "w_flow"],
            ["flow_out"],
            name="/flow/wn/in_layers/Conv",
            kernel_shape=[5],
            strides=[1],
            pads=[2, 2],
        ),
        helper.make_node(
            "Conv",
            ["flow_out", "w_cond"],
            ["cond_out"],
            name="/flow/wn/cond_layer/Conv",
            kernel_shape=[1],
            strides=[1],
            pads=[0, 0],
        ),
        helper.make_node(
            "Conv",
            ["cond_out", "w_dec"],
            ["dec_out"],
            name="/dec/resblock/Conv",
            kernel_shape=[3],
            strides=[1],
            pads=[1, 1],
        ),
        helper.make_node("ReduceMean", ["dec_out", "ax1"], ["mean_1"], keepdims=1),
        helper.make_node("Cast", ["p_len"], ["pl_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["pl_f", "sid_f"], ["ps_sum"]),
        helper.make_node("Mul", ["ps_sum", "zero_f"], ["ps_z"]),
        helper.make_node("Cast", ["pitch"], ["p_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["p_f", "pitchf"], ["pf_sum"]),
        helper.make_node("Mul", ["pf_sum", "zero_f"], ["pf_z"]),
        helper.make_node("Unsqueeze", ["pf_z", "ax1"], ["pf_3d"]),
        helper.make_node("Add", ["mean_1", "pf_3d"], ["m1"]),
        helper.make_node("Add", ["m1", "ps_z"], ["m2"]),
        helper.make_node("Tile", ["m2", "tile_reps"], ["tiled"]),
        helper.make_node("Reshape", ["tiled", "out_shp"], ["audio"]),
    ]
    graph = helper.make_graph(
        nodes, "rvc_enc_flow_scope", [feats, p_len, pitch, pitchf, sid], [audio_out], initializer=inits
    )
    onnx.save(helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)]), rvc_src)

    plan = calculate_rvc_trim_plan(chunk_sec=0.08, extra_frame_sec=0.31, max_formant_shift=0.0)

    out_off = tmp_path / "fused_rvc_no_im2col.onnx"
    _build_boost_fused_file(
        out_off,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=channels,
        pitch_path=synthetic_rvc_modules.fcpe,
        pitch_estimator_type="fcpe",
        rvc_path=rvc_src,
        is_f0=True,
        convert_size=7040,
        hop_frames=8,
        extra_frame_sec=0.31,
        trim_plan=plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        rewrite_rvc_enc_flow_im2col=False,
    )
    m_off = onnx.load(str(out_off), load_external_data=False)
    off_convs = [n.name for n in m_off.graph.node if n.op_type == "Conv" and (n.name or "").startswith("rvc_/")]
    assert "rvc_/enc_p/ffn/conv_1/Conv" in off_convs
    assert "rvc_/flow/wn/in_layers/Conv" in off_convs
    assert "rvc_/flow/wn/cond_layer/Conv" in off_convs
    assert "rvc_/dec/resblock/Conv" in off_convs

    out_on = tmp_path / "fused_rvc_im2col.onnx"
    _build_boost_fused_file(
        out_on,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=channels,
        pitch_path=synthetic_rvc_modules.fcpe,
        pitch_estimator_type="fcpe",
        rvc_path=rvc_src,
        is_f0=True,
        convert_size=7040,
        hop_frames=8,
        extra_frame_sec=0.31,
        trim_plan=plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        rewrite_rvc_enc_flow_im2col=True,
    )
    m_on = onnx.load(str(out_on), load_external_data=False)
    on_convs = [n.name for n in m_on.graph.node if n.op_type == "Conv" and (n.name or "").startswith("rvc_/")]
    assert on_convs == ["rvc_/flow/wn/cond_layer/Conv", "rvc_/dec/resblock/Conv"]
    on_mms = [n.name for n in m_on.graph.node if n.op_type == "MatMul" and "__im1d_mm" in (n.name or "")]
    assert on_mms == ["rvc_/enc_p/ffn/conv_1/Conv__im1d_mm", "rvc_/flow/wn/in_layers/Conv__im1d_mm"]


@pytest.mark.skipif(not is_mlx_available(), reason="Requires macOS Apple Silicon with Metal GPU and MLX EP")
@pytest.mark.parametrize("spatial_h", [1, 2], ids=["H1", "H2"])
def test_live_mlx_rmvpe_im2col_fp16_parity(spatial_h: int) -> None:
    orig_model = _build_synthetic_rmvpe_resunet_onnx(spatial_h=spatial_h, spatial_w=4, c_in=8, c_out=8, has_bias=True)
    patched = onnx.ModelProto()
    patched.CopyFrom(orig_model)
    assert rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul(patched.graph, spatial_h=spatial_h) == 1
    patched, _ = _convert_rmvpe_resunet_to_fp16(patched)

    rng = np.random.default_rng(100 + spatial_h)
    x = rng.standard_normal((1, 8, spatial_h, 4), dtype=np.float32)
    so_cpu = ort.SessionOptions()
    so_cpu.log_severity_level = 3
    ref_out = ort.InferenceSession(orig_model.SerializeToString(), so_cpu, providers=["CPUExecutionProvider"]).run(
        None, {"mel": x}
    )[0]

    mlx_sess, providers, _ = _mlx_device().create_session(patched.SerializeToString())
    assert MLX_EP_NAME in providers
    assert MLX_EP_NAME in mlx_sess.get_providers()
    mlx_out = mlx_sess.run(None, {"mel": x})[0]
    np.testing.assert_allclose(mlx_out, ref_out, atol=1e-2)


@pytest.mark.skipif(not is_mlx_available(), reason="Requires macOS Apple Silicon with Metal GPU and MLX EP")
@pytest.mark.parametrize("seq_len", [12, 42], ids=["L12", "L42"])
def test_live_mlx_rvc_enc_flow_im2col_fp16_parity(seq_len: int) -> None:
    orig_model = _build_synthetic_rvc_enc_flow_onnx(k_enc=3, k_flow=5, dil_flow=1, has_bias=True)
    patched = onnx.ModelProto()
    patched.CopyFrom(orig_model)
    assert rewrite_rvc_enc_flow_conv1d_to_im2col_matmul(patched.graph) == 3
    patched, _ = convert_rvc_to_selective_fp16(patched)

    rng = np.random.default_rng(200 + seq_len)
    x = rng.standard_normal((1, 8, seq_len), dtype=np.float32)
    so_cpu = ort.SessionOptions()
    so_cpu.log_severity_level = 3
    ref_out = ort.InferenceSession(orig_model.SerializeToString(), so_cpu, providers=["CPUExecutionProvider"]).run(
        None, {"x": x}
    )[0]

    mlx_sess, providers, _ = _mlx_device().create_session(patched.SerializeToString())
    assert MLX_EP_NAME in providers
    assert MLX_EP_NAME in mlx_sess.get_providers()
    mlx_out = mlx_sess.run(None, {"x": x})[0]
    np.testing.assert_allclose(mlx_out, ref_out, atol=1e-2)


def _build_synthetic_rvc_dec_resblock_onnx(
    *,
    k: int = 3,
    dil: int = 1,
    has_bias: bool = True,
    high_ch: int = 16,
    low_ch: int = 8,
    include_conv_transpose: bool = False,
    seed: int = 31,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    pad = (k - 1) * dil // 2
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, high_ch, "time"])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, low_ch, "out_time"])

    inits = [
        numpy_helper.from_array(rng.standard_normal((high_ch, high_ch, k), dtype=np.float32) * 0.1, name="w_rb0"),
        numpy_helper.from_array(rng.standard_normal((high_ch, high_ch, 1), dtype=np.float32) * 0.1, name="w_cond"),
        numpy_helper.from_array(rng.standard_normal((low_ch, high_ch, 1), dtype=np.float32) * 0.1, name="w_down"),
        numpy_helper.from_array(rng.standard_normal((low_ch, low_ch, 3), dtype=np.float32) * 0.1, name="w_rb3"),
    ]
    rb0_inputs = ["x", "w_rb0"]
    if has_bias:
        inits.append(numpy_helper.from_array(rng.standard_normal((high_ch,), dtype=np.float32) * 0.1, name="b_rb0"))
        rb0_inputs.append("b_rb0")

    nodes = [
        helper.make_node(
            "Conv",
            rb0_inputs,
            ["h0"],
            name="/dec/resblocks.0/convs1.0/Conv",
            kernel_shape=[k],
            strides=[1],
            pads=[pad, pad],
            dilations=[dil],
        ),
        helper.make_node(
            "Conv",
            ["h0", "w_cond"],
            ["h_cond"],
            name="/dec/cond/Conv",
            kernel_shape=[1],
            strides=[1],
            pads=[0, 0],
        ),
    ]
    down_in = "h_cond"
    if include_conv_transpose:
        inits.append(
            numpy_helper.from_array(rng.standard_normal((high_ch, low_ch, 4), dtype=np.float32) * 0.1, name="w_up")
        )
        nodes.append(
            helper.make_node(
                "ConvTranspose",
                [down_in, "w_up"],
                ["h_down"],
                name="/dec/ups.0/ConvTranspose",
                kernel_shape=[4],
                strides=[2],
                pads=[1, 1],
            )
        )
    else:
        nodes.append(
            helper.make_node(
                "Conv",
                [down_in, "w_down"],
                ["h_down"],
                name="/dec/down/Conv",
                kernel_shape=[1],
                strides=[1],
                pads=[0, 0],
            )
        )
    nodes.append(
        helper.make_node(
            "Conv",
            ["h_down", "w_rb3"],
            ["y"],
            name="/dec/resblocks.3/convs1.0/Conv",
            kernel_shape=[3],
            strides=[1],
            pads=[1, 1],
        )
    )
    graph = helper.make_graph(nodes, "synthetic_rvc_dec_rb", [x_vi], [y_vi], initializer=inits)
    return helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])


@pytest.mark.parametrize(
    ("k", "dil", "has_bias"),
    [
        (3, 1, True),
        (7, 3, True),
        (11, 5, False),
    ],
    ids=["k3_d1_bias", "k7_d3_bias", "k11_d5_nobias"],
)
def test_rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul(
    k: int,
    dil: int,
    has_bias: bool,
) -> None:
    orig_model = _build_synthetic_rvc_dec_resblock_onnx(k=k, dil=dil, has_bias=has_bias, high_ch=16, low_ch=8)
    rewritten = onnx.ModelProto()
    rewritten.CopyFrom(orig_model)
    lowered = rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul(rewritten.graph, min_channels=16)
    assert lowered == 1
    onnx.checker.check_model(rewritten)

    assert not any(n.op_type == "Transpose" for n in rewritten.graph.node)
    conv_names = [n.name for n in rewritten.graph.node if n.op_type == "Conv"]
    assert conv_names == ["/dec/cond/Conv", "/dec/down/Conv", "/dec/resblocks.3/convs1.0/Conv"]
    init_names = {init.name for init in rewritten.graph.initializer}
    assert "w_rb0" not in init_names
    if has_bias:
        assert "b_rb0" not in init_names
    assert {"w_cond", "w_down", "w_rb3"}.issubset(init_names)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    ref_sess = ort.InferenceSession(orig_model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    im_sess = ort.InferenceSession(rewritten.SerializeToString(), so, providers=["CPUExecutionProvider"])
    fp16_model, converted = convert_rvc_to_selective_fp16(rewritten)
    assert converted > 0
    onnx.checker.check_model(fp16_model)
    fp16_inits = {init.name: init for init in fp16_model.graph.initializer}
    im_w = [v for name, v in fp16_inits.items() if "__im1d_W_mm" in name]
    assert len(im_w) == 1 and im_w[0].data_type == TensorProto.FLOAT16
    if has_bias:
        im_b = [v for name, v in fp16_inits.items() if "__im1d_b_col" in name]
        assert len(im_b) == 1 and im_b[0].data_type == TensorProto.FLOAT16
    assert fp16_inits["w_cond"].data_type == TensorProto.FLOAT
    fp16_sess = ort.InferenceSession(fp16_model.SerializeToString(), so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(19 + k + dil)
    for seq_len in (24, 60):
        x = rng.standard_normal((1, 16, seq_len), dtype=np.float32)
        ref_out = ref_sess.run(None, {"x": x})[0]
        im_out = im_sess.run(None, {"x": x})[0]
        fp16_out = fp16_sess.run(None, {"x": x})[0]
        np.testing.assert_allclose(im_out, ref_out, atol=1e-5)
        np.testing.assert_allclose(fp16_out, ref_out, atol=1e-2)


@pytest.mark.skipif(not is_mlx_available(), reason="Requires macOS Apple Silicon with Metal GPU and MLX EP")
def test_live_mlx_rvc_dec_im2col_and_ct2d_fp16_parity() -> None:
    orig_model = _build_synthetic_rvc_dec_resblock_onnx(
        k=7, dil=3, has_bias=True, high_ch=16, low_ch=8, include_conv_transpose=True
    )
    patched = onnx.ModelProto()
    patched.CopyFrom(orig_model)
    assert rewrite_1d_conv_transpose_to_2d(patched.graph) == 1
    assert rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul(patched.graph, min_channels=16) == 1
    patched, _ = convert_rvc_to_selective_fp16(patched)

    rng = np.random.default_rng(209)
    x = rng.standard_normal((1, 16, 40), dtype=np.float32)
    so_cpu = ort.SessionOptions()
    so_cpu.log_severity_level = 3
    ref_out = ort.InferenceSession(orig_model.SerializeToString(), so_cpu, providers=["CPUExecutionProvider"]).run(
        None, {"x": x}
    )[0]

    mlx_sess, providers, _ = _mlx_device().create_session(patched.SerializeToString())
    assert MLX_EP_NAME in providers
    assert MLX_EP_NAME in mlx_sess.get_providers()
    mlx_out = mlx_sess.run(None, {"x": x})[0]
    np.testing.assert_allclose(mlx_out, ref_out, atol=1e-2)


def test_mlx_boost_mode_promotes_ct2d_and_gates_dec_im2col(
    tmp_path: Path,
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vcclient.device.rvc_boost.BoostOnnxCacheDir", tmp_path / "boost_cache")
    mlx_dev = _mlx_device()
    rng = np.random.default_rng(55)

    # Synthetic AstraF0 graph containing a 1D grouped ConvTranspose (/network/up/ConvTranspose).
    astra_src = tmp_path / "astraf0_ct1d.onnx"
    wav_in = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
    f0_out = helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames"])
    astra_inits = [
        helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        numpy_helper.from_array(rng.standard_normal((4, 1, 4), dtype=np.float32) * 0.1, name="w_astra_ct"),
        helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0]),
        helper.make_tensor("hz_base", TensorProto.FLOAT, [1], [220.0]),
    ]
    astra_nodes = [
        helper.make_node("Unsqueeze", ["waveform", "ax1"], ["w3d"]),
        helper.make_node("AveragePool", ["w3d"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Concat", ["pooled", "pooled", "pooled", "pooled"], ["tiled_c4"], axis=1),
        helper.make_node(
            "ConvTranspose",
            ["tiled_c4", "w_astra_ct"],
            ["ct_out"],
            name="/network/up/ConvTranspose",
            kernel_shape=[4],
            strides=[1],
            pads=[1, 1],
            group=4,
        ),
        helper.make_node("ReduceMean", ["ct_out", "ax1"], ["ct_mean"], keepdims=0),
        helper.make_node("Mul", ["ct_mean", "zero_f"], ["ct_z"]),
        helper.make_node("Slice", ["ct_z", "s0", "e_inf", "ax1"], ["ct_trim"]),
        helper.make_node("Add", ["ct_trim", "hz_base"], ["f0_hz"]),
    ]
    astra_inits.extend(
        [
            helper.make_tensor("s0", TensorProto.INT64, [1], [0]),
            helper.make_tensor("e_inf", TensorProto.INT64, [1], [2147483647]),
        ]
    )
    astra_graph = helper.make_graph(astra_nodes, "astraf0_ct1d", [wav_in], [f0_out], initializer=astra_inits)
    onnx.save(helper.make_model(astra_graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)]), astra_src)

    # Synthetic RVC graph with 256-ch /dec/resblocks.0/convs1.0/Conv and 1D ConvTranspose (/dec/ups.0/ConvTranspose).
    rvc_src = tmp_path / "rvc_ct2d_dec256.onnx"
    emb_ch, dec_ch, upsample = 768, 256, 400
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "time", emb_ch])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "time"])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "time"])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "samples"])
    rvc_inits = [
        numpy_helper.from_array(rng.standard_normal((dec_ch, emb_ch, 1), dtype=np.float32) * 0.05, name="w_pre"),
        numpy_helper.from_array(rng.standard_normal((dec_ch, dec_ch, 3), dtype=np.float32) * 0.05, name="w_rb0"),
        numpy_helper.from_array(rng.standard_normal((dec_ch, 1, 3), dtype=np.float32) * 0.05, name="w_rvc_ct"),
        helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0]),
        helper.make_tensor("tile_reps", TensorProto.INT64, [3], [1, 1, upsample]),
        helper.make_tensor("out_shp", TensorProto.INT64, [3], [1, 1, -1]),
    ]
    rvc_nodes = [
        helper.make_node("Transpose", ["feats"], ["f_ncl"], perm=[0, 2, 1]),
        helper.make_node(
            "Conv", ["f_ncl", "w_pre"], ["h_pre"], name="/dec/conv_pre/Conv", kernel_shape=[1], strides=[1], pads=[0, 0]
        ),
        helper.make_node(
            "Conv",
            ["h_pre", "w_rb0"],
            ["h_rb0"],
            name="/dec/resblocks.0/convs1.0/Conv",
            kernel_shape=[3],
            strides=[1],
            pads=[1, 1],
        ),
        helper.make_node(
            "ConvTranspose",
            ["h_rb0", "w_rvc_ct"],
            ["h_up"],
            name="/dec/ups.0/ConvTranspose",
            kernel_shape=[3],
            strides=[1],
            pads=[1, 1],
        ),
        helper.make_node("Slice", ["h_up", "s0", "e_inf", "ax2"], ["h_up_t"]),
        helper.make_node("Cast", ["p_len"], ["pl_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["pl_f", "sid_f"], ["ps_sum"]),
        helper.make_node("Mul", ["ps_sum", "zero_f"], ["ps_z"]),
        helper.make_node("Cast", ["pitch"], ["p_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["p_f", "pitchf"], ["pf_sum"]),
        helper.make_node("Mul", ["pf_sum", "zero_f"], ["pf_z"]),
        helper.make_node("Unsqueeze", ["pf_z", "ax1"], ["pf_3d"]),
        helper.make_node("Add", ["h_up_t", "pf_3d"], ["m1"]),
        helper.make_node("Add", ["m1", "ps_z"], ["m2"]),
        helper.make_node("Tile", ["m2", "tile_reps"], ["tiled"]),
        helper.make_node("Reshape", ["tiled", "out_shp"], ["audio"]),
    ]
    rvc_inits.extend(
        [
            helper.make_tensor("s0", TensorProto.INT64, [1], [0]),
            helper.make_tensor("e_inf", TensorProto.INT64, [1], [2147483647]),
            helper.make_tensor("ax2", TensorProto.INT64, [1], [2]),
        ]
    )
    rvc_graph = helper.make_graph(
        rvc_nodes, "rvc_ct2d_dec256", [feats, p_len, pitch, pitchf, sid], [audio_out], initializer=rvc_inits
    )
    onnx.save(helper.make_model(rvc_graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)]), rvc_src)

    real_create_session = ort.InferenceSession

    def fake_create_mlx_session(
        self: DeviceConfig,
        model_payload: str | bytes | Path,
        patch_type: str | None = None,
        so: ort.SessionOptions | None = None,
        **kwargs: Any,
    ) -> tuple[Any, list[str], list[dict[str, Any]]]:
        del self, patch_type, kwargs
        cpu_sess = real_create_session(
            str(model_payload) if isinstance(model_payload, Path) else model_payload,
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

        class FakeMlxBackedSession:
            def get_providers(self) -> list[str]:
                return [MLX_EP_NAME, "CPUExecutionProvider"]

            def __getattr__(self, attr: str) -> Any:
                return getattr(cpu_sess, attr)

        return (
            wrap_mlx_session(FakeMlxBackedSession()),  # type: ignore[arg-type]
            [MLX_EP_NAME, "CPUExecutionProvider"],
            [{}, {}],
        )

    monkeypatch.setattr(DeviceConfig, "create_session", fake_create_mlx_session)

    # Short chunk (dec_frames <= 32): promotes both ConvTranspose nodes to 4D and lowers /dec/resblocks.0/.
    short_plan = calculate_rvc_trim_plan(chunk_sec=0.08, extra_frame_sec=0.31, max_formant_shift=0.0)
    assert short_plan.dec_frames <= 32
    short_runner = try_build_boost_fused_runner(
        device=mlx_dev,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=emb_ch,
        pitch_path=astra_src,
        pitch_estimator_type="astraf0",
        rvc_path=rvc_src,
        is_f0=True,
        convert_size=7040,
        hop_frames=8,
        extra_frame_sec=0.31,
        sample_rate=40000,
        trim_plan=short_plan,
        formant_shift=0.0,
    )
    assert short_runner is not None
    m_short = onnx.load(str(short_runner.cache_path), load_external_data=False)
    init_short = {t.name: t for t in m_short.graph.initializer}
    ct_short = [n for n in m_short.graph.node if n.op_type == "ConvTranspose"]
    assert len(ct_short) == 2
    assert all(len(init_short[n.input[1]].dims) == 4 for n in ct_short)
    assert any("__im1d_mm" in (n.name or "") and "resblocks.0" in (n.name or "") for n in m_short.graph.node)
    assert not any(n.op_type == "Conv" and "resblocks.0" in (n.name or "") for n in m_short.graph.node)

    # Long chunk (dec_frames > 32): keeps ConvTranspose 2D promotion, skips /dec/resblocks.0/ Im2Col.
    long_plan = calculate_rvc_trim_plan(chunk_sec=0.50, extra_frame_sec=0.31, max_formant_shift=0.0)
    assert long_plan.dec_frames > 32
    long_runner = try_build_boost_fused_runner(
        device=mlx_dev,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=emb_ch,
        pitch_path=astra_src,
        pitch_estimator_type="astraf0",
        rvc_path=rvc_src,
        is_f0=True,
        convert_size=13600,
        hop_frames=50,
        extra_frame_sec=0.31,
        sample_rate=40000,
        trim_plan=long_plan,
        formant_shift=0.0,
    )
    assert long_runner is not None
    m_long = onnx.load(str(long_runner.cache_path), load_external_data=False)
    init_long = {t.name: t for t in m_long.graph.initializer}
    ct_long = [n for n in m_long.graph.node if n.op_type == "ConvTranspose"]
    assert len(ct_long) == 2
    assert all(len(init_long[n.input[1]].dims) == 4 for n in ct_long)
    assert any(n.op_type == "Conv" and "resblocks.0" in (n.name or "") for n in m_long.graph.node)
    assert not any("__im1d_mm" in (n.name or "") and "resblocks.0" in (n.name or "") for n in m_long.graph.node)


def test_mlx_standard_mode_routes_astraf0_to_cpu_conv1d(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu_cache = tmp_path / "cpu_cache"
    mlx_cache = tmp_path / "mlx_cache"
    monkeypatch.setattr(cpu_provider, "CpuOnnxCacheDir", cpu_cache)
    monkeypatch.setattr(mlx_provider, "MlxCacheDir", mlx_cache)
    monkeypatch.setattr(mlx_provider, "is_mlx_available", lambda: True)

    sig_in = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 64])
    stft_out = helper.make_tensor_value_info("spec", TensorProto.FLOAT, [1, 5, 5, 2])
    stft_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("STFT", ["audio", "hop", "win", "nfft"], ["spec"], name="test_stft", onesided=1)],
            "astra_stft",
            [sig_in],
            [stft_out],
            initializer=[
                helper.make_tensor("hop", TensorProto.INT64, [], [8]),
                helper.make_tensor("win", TensorProto.FLOAT, [8], [1.0] * 8),
                helper.make_tensor("nfft", TensorProto.INT64, [], [8]),
            ],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    astra_src = tmp_path / "astraf0_stft.onnx"
    onnx.save(stft_model, astra_src)

    mlx_dev = _mlx_device()
    sess, providers, _ = mlx_dev.create_session(astra_src, patch_type="astraf0")
    assert not isinstance(sess, MlxInferenceSession)
    assert providers == ["CPUExecutionProvider"]
    assert sess.get_providers() == ["CPUExecutionProvider"]
    cached_files = list((cpu_cache / "astraf0").glob("*.onnx"))
    assert len(cached_files) == 1
    rewritten = onnx.load(str(cached_files[0]))
    assert not any(n.op_type == "STFT" for n in rewritten.graph.node)
    assert any(n.op_type == "Conv" for n in rewritten.graph.node)
    assert not mlx_cache.exists() or not list(mlx_cache.glob("astraf0_*.onnx"))

    # _verify_device_sessions allows CPUExecutionProvider for Standard Mode AstraF0 pitch session on MLX.
    class _StubSession:
        def __init__(self, provs: list[str]) -> None:
            self._provs = provs
            self.fallback_disabled = False

        def get_providers(self) -> list[str]:
            return self._provs

        def disable_fallback(self) -> None:
            self.fallback_disabled = True

    pitch_stub = _StubSession(["CPUExecutionProvider"])
    emb_stub = _StubSession([MLX_EP_NAME, "CPUExecutionProvider"])
    rvc_stub = _StubSession([MLX_EP_NAME, "CPUExecutionProvider"])
    pipe_stub = MagicMock()
    pipe_stub._boost_fused_runner = None
    pipe_stub.pitch_estimator_type = "astraf0"
    pipe_stub.pitch_estimator.onnx_session = pitch_stub
    pipe_stub.get_onnx_sessions.return_value = [pitch_stub, emb_stub, rvc_stub]

    device_selector._verify_device_sessions(pipe_stub, mlx_dev)
    assert pitch_stub.fallback_disabled and emb_stub.fallback_disabled and rvc_stub.fallback_disabled

    # Embedder on CPU must still fail verification.
    emb_bad = _StubSession(["CPUExecutionProvider"])
    pipe_stub.get_onnx_sessions.return_value = [pitch_stub, emb_bad, rvc_stub]
    with pytest.raises(RuntimeError, match="MLXExecutionProvider"):
        device_selector._verify_device_sessions(pipe_stub, mlx_dev)

    # Pitch session on MLX (not CPU) when pitch_estimator_type == "astraf0" in Standard Mode must fail.
    pitch_mlx = _StubSession([MLX_EP_NAME, "CPUExecutionProvider"])
    pipe_stub.pitch_estimator.onnx_session = pitch_mlx
    pipe_stub.get_onnx_sessions.return_value = [pitch_mlx, emb_stub, rvc_stub]
    with pytest.raises(RuntimeError, match="CPUExecutionProvider"):
        device_selector._verify_device_sessions(pipe_stub, mlx_dev)
