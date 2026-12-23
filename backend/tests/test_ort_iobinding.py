from __future__ import annotations

import gc
import tracemalloc
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from vcclient.device import DeviceConfig, OrtSingleOutputRunner, get_device_catalog
from vcclient.voice_changer.voice_change_manager.embedders.contentvec_onnx import ContentvecOnnx
from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer import extract_onnx_audio_output
from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_f0 import RVCInferencerOnnxF0
from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_nof0 import RVCInferencerOnnxNoF0
from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxfcpe_pitch_estimator import FCPEOnnxPitchEstimator
from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxrmvpe_pitch_estimator import (
    RMVPEOnnxPitchEstimator,
)

DETECTED_DEVICES: list[DeviceConfig] = get_device_catalog()
# Client NPUs (e.g. Intel AI Boost `openvino:npu:*`) require static input dimensions and reject
# unbounded symbolic `"T"` dimensions; static IOBinding runs across all `DETECTED_DEVICES`, while
# dynamic-shape pipeline models run across `DETECTED_PIPELINE_DEVICES` (matching `device_selector.py`).
DETECTED_PIPELINE_DEVICES: list[DeviceConfig] = [d for d in DETECTED_DEVICES if d.device_type != "NPU"]


@pytest.fixture(autouse=True)
def _release_device_sessions_between_tests() -> Iterator[None]:
    """Ensure ORT sessions and IOBindings are collected before switching hardware adapters (required by WebGPU)."""
    yield
    gc.collect()


def _build_two_input_onnx_bytes(*, seq_dim: int | str) -> bytes:
    """Build a portable float32 ONNX graph `y = feats * scale + feats` supported across CPU, GPU, and NPU EPs."""
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, seq_dim, 64])
    scale = helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, seq_dim, 64])
    scaled = helper.make_node("Mul", ["feats", "scale"], ["scaled"])
    added = helper.make_node("Add", ["scaled", "feats"], ["out"])
    graph = helper.make_graph([scaled, added], "two_input_scale_add", [feats, scale], [out])
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    return model.SerializeToString()


def _build_synthetic_rvc_onnx_file(path: Path, *, is_f0: bool, channels: int = 32) -> Path:
    """Build a deterministic RVC-signature ONNX model producing `(1, 1, T)` float32 audio."""
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "T", channels])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "T"])

    axes_init = helper.make_tensor("reduce_axes", TensorProto.INT64, [1], [2])
    zero_f32 = helper.make_tensor("zero_f32", TensorProto.FLOAT, [1], [0.0])

    nodes = [
        # Average across feature channels -> [1, T, 1]
        helper.make_node("ReduceMean", ["feats", "reduce_axes"], ["feat_mean"], keepdims=1),
        # Touch p_len and sid so no EP prunes required RVC inputs
        helper.make_node("Cast", ["p_len"], ["p_len_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["p_len_f", "sid_f"], ["meta_sum"]),
        helper.make_node("Mul", ["meta_sum", "zero_f32"], ["meta_zero"]),
    ]

    if is_f0:
        pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "T"])
        pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "T"])
        pitch_scale = helper.make_tensor("pitch_scale", TensorProto.FLOAT, [1], [0.001])
        unsq_axes = helper.make_tensor("unsq_axes", TensorProto.INT64, [1], [2])
        initializers = [axes_init, zero_f32, pitch_scale, unsq_axes]
        inputs = [feats, p_len, pitch, pitchf, sid]
        nodes.extend(
            [
                helper.make_node("Cast", ["pitch"], ["pitch_f"], to=TensorProto.FLOAT),
                helper.make_node("Add", ["pitch_f", "pitchf"], ["pitch_combined"]),
                helper.make_node("Mul", ["pitch_combined", "pitch_scale"], ["pitch_scaled"]),
                helper.make_node("Unsqueeze", ["pitch_scaled", "unsq_axes"], ["pitch_3d"]),
                helper.make_node("Add", ["feat_mean", "pitch_3d"], ["combined_3d"]),
                helper.make_node("Add", ["combined_3d", "meta_zero"], ["combined_meta"]),
                helper.make_node("Transpose", ["combined_meta"], ["audio"], perm=[0, 2, 1]),
            ]
        )
    else:
        initializers = [axes_init, zero_f32]
        inputs = [feats, p_len, sid]
        nodes.extend(
            [
                helper.make_node("Add", ["feat_mean", "meta_zero"], ["combined_meta"]),
                helper.make_node("Transpose", ["combined_meta"], ["audio"], perm=[0, 2, 1]),
            ]
        )

    graph = helper.make_graph(nodes, "synthetic_rvc", inputs, [audio_out], initializer=initializers)
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


def _measure_peak_bytes(fn) -> int:
    was_gc_enabled = gc.isenabled()
    if was_gc_enabled:
        gc.disable()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        fn()
        _, peak = tracemalloc.get_traced_memory()
        return max(0, peak - before)
    finally:
        if not was_tracing:
            tracemalloc.stop()
        if was_gc_enabled:
            gc.enable()


@pytest.mark.parametrize("device", DETECTED_DEVICES, ids=lambda d: d.canonical_id)
def test_ort_runner_static_multi_input_parity_and_double_buffering(device: DeviceConfig) -> None:
    rng = np.random.default_rng(77)
    raw_model = _build_two_input_onnx_bytes(seq_dim=256)
    session, _, _ = device.create_session(raw_model)
    runner = OrtSingleOutputRunner(max_cached_shapes=2)

    # Cold run (discovers output shape & binds 2 OrtValue buffers) + 3 warm runs with distinct inputs
    inputs_256 = [
        {
            "feats": rng.standard_normal((1, 256, 64), dtype=np.float32),
            "scale": np.array([float(step + 1) * 0.5], dtype=np.float32),
        }
        for step in range(4)
    ]
    refs_256 = [session.run(["out"], feed)[0] for feed in inputs_256]

    out0 = runner.run(session, "out", inputs_256[0])
    np.testing.assert_allclose(out0, refs_256[0], rtol=1e-3, atol=1e-3)

    out1 = runner.run(session, "out", inputs_256[1])
    np.testing.assert_allclose(out1, refs_256[1], rtol=1e-3, atol=1e-3)
    # Double-buffering: consecutive outputs must not alias and out0 must remain intact after out1 runs!
    assert out0.ctypes.data != out1.ctypes.data
    np.testing.assert_allclose(out0, refs_256[0], rtol=1e-3, atol=1e-3)

    out2 = runner.run(session, "out", inputs_256[2])
    np.testing.assert_allclose(out2, refs_256[2], rtol=1e-3, atol=1e-3)
    # Slot 0 is reused on the 3rd call without allocating a new 64 KiB output tensor
    assert out2.ctypes.data == out0.ctypes.data

    # Warm allocation check: output tensor is 1 * 256 * 64 * 4 = 65,536 bytes; peak delta must stay far below it.
    holder: list[np.ndarray] = []
    warm_peak = _measure_peak_bytes(lambda: holder.append(runner.run(session, "out", inputs_256[3])))
    np.testing.assert_allclose(holder[0], refs_256[3], rtol=1e-3, atol=1e-3)
    assert warm_peak < 4096


@pytest.mark.parametrize("device", DETECTED_PIPELINE_DEVICES, ids=lambda d: d.canonical_id)
def test_ort_runner_dynamic_shapes_and_lru_eviction(device: DeviceConfig) -> None:
    rng = np.random.default_rng(99)
    raw_model = _build_two_input_onnx_bytes(seq_dim="T")
    session, _, _ = device.create_session(raw_model)
    runner = OrtSingleOutputRunner(max_cached_shapes=2)

    for t_len in (256, 128, 64, 256):
        feed = {
            "feats": rng.standard_normal((1, t_len, 64), dtype=np.float32),
            "scale": np.array([1.75], dtype=np.float32),
        }
        expected = session.run(["out"], feed)[0]
        actual = runner.run(session, "out", feed)
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
        assert runner.cached_shape_count <= 2


@pytest.mark.parametrize("device", DETECTED_PIPELINE_DEVICES, ids=lambda d: d.canonical_id)
@pytest.mark.parametrize("stage", ["contentvec", "rinna_hubert_l12", "rmvpe", "fcpe"])
def test_real_embedder_and_pitch_estimators_iobinding_across_devices(
    device: DeviceConfig,
    stage: str,
) -> None:
    modules_root = Path("modules")
    t = np.arange(11200, dtype=np.float32) / 16000.0
    wave_220 = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    wave_440 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wave_zero = np.zeros(11200, dtype=np.float32)

    if stage in ("contentvec", "rinna_hubert_l12"):
        is_rinna = stage == "rinna_hubert_l12"
        model_path = (
            modules_root / "rinna_hubert" / "rinna_hubert_base-f.onnx"
            if is_rinna
            else modules_root / "contentvec" / "contentvec-f.onnx"
        )
        if not model_path.is_file():
            pytest.skip(f"{model_path} is not present")
        layers = (12,) if is_rinna else (9, 12)
        embedder = ContentvecOnnx().load_model(
            model_path,
            device,
            layer=layers[0],
            embedder_type="japanese-hubert-base" if is_rinna else "contentvec",
        )
        assert isinstance(embedder, ContentvecOnnx)

        # Share the compiled `contentvec-f.onnx` session across both `units9` (layer 9) and `unit12` (layer 12).
        for layer in layers:
            out_name = "units9" if layer == 9 else "unit12"
            embedder.layer = layer
            embedder._output_names = [out_name]
            if embedder._ort_runner is not None:
                embedder._ort_runner.clear()

            # Run 1 (cold) -> Run 2 (warm 440 Hz) -> Run 3 (warm silence)
            feat_220 = embedder.extract_features(wave_220).copy()
            feat_440 = embedder.extract_features(wave_440).copy()
            feat_zero = embedder.extract_features(wave_zero).copy()

            ref_440 = embedder.onnx_session.run([out_name], {"audio": wave_440.reshape(1, -1)})[0]
            ref_zero = embedder.onnx_session.run([out_name], {"audio": wave_zero.reshape(1, -1)})[0]

            # GPU EPs (e.g. CUDA cuDNN EXHAUSTIVE search with TF32 atomic reductions) can exhibit up to
            # ~3.9e-3 single-element run-to-run jitter across 26k elements while keeping mean diff < 5e-4.
            np.testing.assert_allclose(feat_440, ref_440, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(feat_zero, ref_zero, rtol=1e-2, atol=1e-2)
            assert float(np.mean(np.abs(feat_440 - ref_440))) < 1e-3
            assert float(np.mean(np.abs(feat_zero - ref_zero))) < 1e-3
            assert float(np.max(np.abs(feat_440 - feat_220))) > 1e-2
            assert float(np.max(np.abs(feat_440 - feat_zero))) > 1e-2
        return

    if stage == "rmvpe":
        model_path = modules_root / "rmvpe" / "rmvpe_20231006.onnx"
        if not model_path.is_file():
            pytest.skip("modules/rmvpe/rmvpe_20231006.onnx is not present")
        estimator = RMVPEOnnxPitchEstimator("rmvpe", model_path, device=device)
        _, p_220 = estimator.estimate(wave_220, sample_rate=16000, window_length=160, silence_front_sec=0.2)
        p_220 = p_220.copy()
        _, p_440 = estimator.estimate(wave_440, sample_rate=16000, window_length=160, silence_front_sec=0.2)
        p_440 = p_440.copy()
        _, p_zero = estimator.estimate(wave_zero, sample_rate=16000, window_length=160, silence_front_sec=0.2)

        assert 205.0 < float(np.median(p_220[0, -30:])) < 235.0
        assert 420.0 < float(np.median(p_440[0, -30:])) < 460.0
        assert float(np.max(p_zero)) == 0.0
        return

    model_path = modules_root / "fcpe" / "fcpe.onnx"
    if not model_path.is_file():
        pytest.skip("modules/fcpe/fcpe.onnx is not present")
    fcpe = FCPEOnnxPitchEstimator("fcpe", model_path, device=device)
    _, p_220 = fcpe.estimate(wave_220, sample_rate=16000, window_length=160, silence_front_sec=0.2)
    p_220 = p_220.copy()
    _, p_440 = fcpe.estimate(wave_440, sample_rate=16000, window_length=160, silence_front_sec=0.2)
    p_440 = p_440.copy()
    _, p_zero = fcpe.estimate(wave_zero, sample_rate=16000, window_length=160, silence_front_sec=0.2)

    assert 205.0 < float(np.median(p_220[0, -30:])) < 235.0
    assert 420.0 < float(np.median(p_440[0, -30:])) < 460.0
    assert float(np.max(p_zero)) < 1.0


@pytest.mark.parametrize("device", DETECTED_PIPELINE_DEVICES, ids=lambda d: d.canonical_id)
@pytest.mark.parametrize("is_f0", [True, False], ids=["f0", "nof0"])
def test_rvc_inferencers_f0_and_nof0_iobinding_across_devices(
    tmp_path: Path,
    device: DeviceConfig,
    is_f0: bool,
) -> None:
    rng = np.random.default_rng(314)
    target_frames = 24
    channels = 32
    model_file = _build_synthetic_rvc_onnx_file(
        tmp_path / f"rvc_{'f0' if is_f0 else 'nof0'}.onnx",
        is_f0=is_f0,
        channels=channels,
    )

    inferencer = (RVCInferencerOnnxF0() if is_f0 else RVCInferencerOnnxNoF0()).load_model(
        model_file,
        device=device,
        inferencer_type_version="v2",
        target_frames=target_frames,
        sample_rate=40000,
    )

    p_len = np.array([target_frames], dtype=np.int64)
    sid = np.array([0], dtype=np.int64)
    outputs: list[np.ndarray] = []
    expected_outputs: list[np.ndarray] = []

    for step in range(3):
        feats = rng.uniform(-0.8, 0.8, (1, target_frames, channels)).astype(np.float32) * (step + 1)
        pitch = np.full((1, target_frames), 100 + step * 20, dtype=np.int64)
        pitchf = np.full((1, target_frames), 200.0 + step * 50.0, dtype=np.float32)

        feed: dict[str, np.ndarray] = {"feats": feats, "p_len": p_len, "sid": sid}
        if is_f0:
            feed["pitch"] = pitch
            feed["pitchf"] = pitchf
        ref_raw = inferencer.onnx_session.run(["audio"], feed)[0].copy()
        expected_outputs.append(extract_onnx_audio_output(ref_raw).copy())

        out = inferencer.infer(feats, p_len, pitch, pitchf, sid)
        assert out.ndim == 1
        assert out.dtype == np.float32
        assert bool(np.all(np.isfinite(out)))
        assert float(np.max(np.abs(out))) <= 1.0
        outputs.append(out)

    # Verify consecutive warm outputs (step 1 and step 2) do not overwrite each other and match session.run
    assert outputs[1].ctypes.data != outputs[2].ctypes.data
    np.testing.assert_allclose(outputs[1], expected_outputs[1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(outputs[2], expected_outputs[2], rtol=1e-4, atol=1e-4)
    assert not np.allclose(outputs[1], outputs[2])


@pytest.mark.parametrize("device", DETECTED_DEVICES, ids=lambda d: d.canonical_id)
def test_ort_runner_mru_handles_non_contiguous_views_reordered_keys_and_clear(device: DeviceConfig) -> None:
    rng = np.random.default_rng(123)
    raw_model = _build_two_input_onnx_bytes(seq_dim=64)
    session, _, _ = device.create_session(raw_model)
    runner = OrtSingleOutputRunner(max_cached_shapes=2)

    wide_feats = rng.standard_normal((1, 128, 64), dtype=np.float32)
    sliced_feats = wide_feats[:, ::2, :]
    assert not sliced_feats.flags.c_contiguous
    contiguous_feats = np.ascontiguousarray(sliced_feats)
    scale = np.array([2.25], dtype=np.float32)

    # Cold run + warm MRU hit with C-contiguous inputs
    _ = runner.run(session, "out", {"feats": contiguous_feats, "scale": scale}).copy()
    warm_mru = runner.run(session, "out", {"feats": contiguous_feats, "scale": scale}).copy()
    expected = session.run(["out"], {"feats": contiguous_feats, "scale": scale})[0]
    np.testing.assert_allclose(warm_mru, expected, rtol=1e-3, atol=1e-3)

    # (a) Non-contiguous sliced input view after warm MRU hit
    out_sliced = runner.run(session, "out", {"feats": sliced_feats, "scale": scale}).copy()
    np.testing.assert_allclose(out_sliced, expected, rtol=1e-3, atol=1e-3)

    # (b) Reordered dict keys {"scale": ..., "feats": ...}
    scale_alt = np.array([-0.75], dtype=np.float32)
    reordered_feed = {"scale": scale_alt, "feats": contiguous_feats}
    expected_reordered = session.run(["out"], {"feats": contiguous_feats, "scale": scale_alt})[0]
    out_reordered = runner.run(session, "out", reordered_feed).copy()
    np.testing.assert_allclose(out_reordered, expected_reordered, rtol=1e-3, atol=1e-3)

    # (c) runner.clear() resets cached shapes and MRU state cleanly
    runner.clear()
    assert runner.cached_shape_count == 0
    out_after_clear_cold = runner.run(session, "out", {"feats": contiguous_feats, "scale": scale_alt}).copy()
    out_after_clear_warm = runner.run(session, "out", {"feats": contiguous_feats, "scale": scale_alt}).copy()
    assert runner.cached_shape_count == 1
    np.testing.assert_allclose(out_after_clear_cold, expected_reordered, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(out_after_clear_warm, expected_reordered, rtol=1e-3, atol=1e-3)


def test_ort_runner_trt_rtx_gpu_iobinding_fast_path_and_double_buffering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onnxruntime as ort

    from vcclient.device.providers import cuda as cuda_mod

    class _FakeGpuValue:
        def __init__(self, shape: list[int], dtype_type: type) -> None:
            self.arr = np.zeros(shape, dtype=dtype_type)

        def update_inplace(self, data: np.ndarray) -> None:
            np.copyto(self.arr, data)

        def data_ptr(self) -> int:
            return int(self.arr.ctypes.data)

        def numpy(self) -> np.ndarray:
            return self.arr

    class _FakeBinding:
        def __init__(self) -> None:
            self.inputs: dict[str, _FakeGpuValue] = {}
            self.output: _FakeGpuValue | None = None
            self.sync_calls = 0

        def bind_ortvalue_input(self, name: str, val: _FakeGpuValue) -> None:
            self.inputs[name] = val

        def bind_ortvalue_output(self, _name: str, val: _FakeGpuValue) -> None:
            self.output = val

        def synchronize_outputs(self) -> None:
            self.sync_calls += 1

    class _FakeTrtSession:
        def __init__(self) -> None:
            self.bindings: list[_FakeBinding] = []
            self.run_iobinding_calls = 0

        def get_providers(self) -> list[str]:
            return ["NvTensorRTRTXExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outputs: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [feed["x"] * 2.0]

        def io_binding(self) -> _FakeBinding:
            b = _FakeBinding()
            self.bindings.append(b)
            return b

        def run_with_iobinding(self, binding: _FakeBinding) -> None:
            self.run_iobinding_calls += 1
            assert binding.output is not None
            np.copyto(binding.output.arr, binding.inputs["x"].arr * 2.0)

    memcpy_calls: list[int] = []

    def _fake_memcpy(dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        memcpy_calls.append(nbytes)
        import ctypes

        ctypes.memmove(dst_ptr, src_ptr, nbytes)

    monkeypatch.setattr(
        ort.OrtValue,
        "ortvalue_from_shape_and_type",
        staticmethod(lambda shape, dtype_type, _dev, _idx: _FakeGpuValue(shape, dtype_type)),
    )
    monkeypatch.setattr(cuda_mod, "get_cudart_memcpy_d2h", lambda: _fake_memcpy)

    sess = _FakeTrtSession()
    runner = OrtSingleOutputRunner(device_index=0)
    x0 = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    x1 = np.array([[4.0, 5.0, 6.0]], dtype=np.float32)
    x2 = np.array([[7.0, 8.0, 9.0]], dtype=np.float32)

    out0 = runner.run(sess, "out", {"x": x0})
    out1 = runner.run(sess, "out", {"x": x1})
    out2 = runner.run(sess, "out", {"x": x2})

    assert sess.run_iobinding_calls == 2
    assert len(memcpy_calls) == 2 and all(n == x0.nbytes for n in memcpy_calls)
    assert out0.ctypes.data != out1.ctypes.data
    assert out2.ctypes.data != out1.ctypes.data
    np.testing.assert_allclose(out1, x1 * 2.0)
    np.testing.assert_allclose(out2, x2 * 2.0)
    # 4th run reuses slot 1 (matching double-buffering cycle: 0 -> 1 -> 0 -> 1).
    out3 = runner.run(sess, "out", {"x": x0})
    assert out3.ctypes.data == out1.ctypes.data
    assert out2.ctypes.data == out0.ctypes.data
    np.testing.assert_allclose(out2, x2 * 2.0)
    np.testing.assert_allclose(out3, x0 * 2.0)


def test_ort_runner_trt_rtx_falls_back_to_host_iobinding_when_cuda_alloc_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onnxruntime as ort

    raw_model = _build_two_input_onnx_bytes(seq_dim=16)
    session = ort.InferenceSession(raw_model, providers=["CPUExecutionProvider"])
    orig_get_providers = session.get_providers
    monkeypatch.setattr(session, "get_providers", lambda: ["NvTensorRTRTXExecutionProvider", *orig_get_providers()])

    def _raise_cuda_alloc(*_args, **_kwargs):
        raise RuntimeError("cuda allocator unavailable")

    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_shape_and_type", staticmethod(_raise_cuda_alloc))
    runner = OrtSingleOutputRunner(device_index=0)
    rng = np.random.default_rng(5)
    feed = {
        "feats": rng.standard_normal((1, 16, 64), dtype=np.float32),
        "scale": np.array([1.5], dtype=np.float32),
    }
    expected = session.run(["out"], feed)[0]
    out0 = runner.run(session, "out", feed)
    out1 = runner.run(session, "out", feed)
    entry = next(iter(runner._cache.values()))
    assert entry.gpu_binding is None
    np.testing.assert_allclose(out0, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out1, expected, rtol=1e-4, atol=1e-4)
