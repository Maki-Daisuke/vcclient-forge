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
from vcclient.device.data_types import DeviceConfig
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
    rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul,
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
