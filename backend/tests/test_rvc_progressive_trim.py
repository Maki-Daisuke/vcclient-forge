from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from tests.conftest import MinimalRvcOnnxModels
from vcclient.device.coreml_patch import patch_rvc_model_for_coreml
from vcclient.device.openvino_patch import patch_rvc_model_for_openvino
from vcclient.device.rvc_trim_patch import (
    FLOW_LEFT_RECEPTIVE_FIELD_FRAMES,
    RvcTrimPlan,
    calculate_rvc_trim_plan,
    patch_rvc_model_for_progressive_trim,
)
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxrmvpe_pitch_estimator import (
    RMVPEOnnxPitchEstimator,
)
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import (
    MAX_FORMANT_SHIFT,
    RVCPipeline,
)


def _build_structured_rvc_onnx(
    path: Path,
    *,
    is_f0: bool = True,
    channels: int = 8,
    upsample_rate: int = 4,
    with_rate_input: bool = False,
) -> Path:
    """Build a minimal ONNX graph matching real RVC `enc_p.proj.weight` / `x_mask` / `dec.conv_pre.weight` boundaries."""
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "time", channels])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "samples"])

    proj_w = helper.make_tensor(
        "enc_p.proj.weight",
        TensorProto.FLOAT,
        [2, channels, 1],
        np.ones((2, channels, 1), dtype=np.float32).flatten().tolist(),
    )
    dec_w = helper.make_tensor(
        "dec.conv_pre.weight",
        TensorProto.FLOAT,
        [1, 2, 1],
        np.array([1.0, 0.0], dtype=np.float32).tolist(),
    )
    ones_mask = helper.make_tensor("mask_scale", TensorProto.FLOAT, [1, 1, 1], [1.0])
    zero_f = helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0])
    ax2 = helper.make_tensor("ax2", TensorProto.INT64, [1], [2])
    up_scales = helper.make_tensor("up_scales", TensorProto.FLOAT, [3], [1.0, 1.0, float(upsample_rate)])

    inputs = [feats, p_len, sid]
    inits = [proj_w, dec_w, ones_mask, zero_f, ax2, up_scales]
    nodes = [
        helper.make_node("Transpose", ["feats"], ["feats_nct"], perm=[0, 2, 1]),
        helper.make_node("Cast", ["p_len"], ["plen_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["plen_f", "sid_f"], ["meta"]),
        helper.make_node("Mul", ["meta", "zero_f"], ["meta_z"]),
        helper.make_node("ReduceMean", ["feats_nct"], ["feat_mean"], axes=[1], keepdims=1),
        helper.make_node("Mul", ["feat_mean", "zero_f"], ["mask_zero"]),
        helper.make_node("Add", ["mask_zero", "mask_scale"], ["x_mask"]),
        helper.make_node("Conv", ["feats_nct", "enc_p.proj.weight"], ["proj_out"], name="/enc_p/proj"),
        helper.make_node("Mul", ["proj_out", "x_mask"], ["flow_in"], name="/Mul_flow_in"),
        helper.make_node("Mul", ["flow_in", "x_mask"], ["flow_out"], name="/flow/Mul_end"),
        helper.make_node("Conv", ["flow_out", "dec.conv_pre.weight"], ["dec_pre"], name="/dec/conv_pre"),
    ]
    if with_rate_input:
        inputs.append(helper.make_tensor_value_info("rate", TensorProto.FLOAT, [1]))
        nodes.append(helper.make_node("Mul", ["rate", "zero_f"], ["rate_z"]))
        nodes.append(helper.make_node("Add", ["dec_pre", "rate_z"], ["dec_base"]))
    else:
        nodes.append(helper.make_node("Add", ["dec_pre", "meta_z"], ["dec_base"]))

    if is_f0:
        pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "time"])
        pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "time"])
        inputs.extend([pitch, pitchf])
        idx_db = next(i for i, n in enumerate(nodes) if n.output == ["dec_base"])
        nodes[idx_db].output[0] = "dec_base_raw"
        nodes.extend(
            [
                helper.make_node("Cast", ["pitch"], ["pitch_f"], to=TensorProto.FLOAT),
                helper.make_node("Mul", ["pitch_f", "zero_f"], ["pitch_z"]),
                helper.make_node("ReduceSum", ["pitch_z"], ["pitch_z_sum"], keepdims=0),
                helper.make_node("Add", ["dec_base_raw", "pitch_z_sum"], ["dec_base"]),
                helper.make_node("Unsqueeze", ["pitchf", "ax2"], ["pf_3d"], name="/dec/m_source/l_sin_gen/Unsqueeze"),
                helper.make_node("Transpose", ["pf_3d"], ["pf_nct"], perm=[0, 2, 1]),
                helper.make_node(
                    "Resize",
                    ["pf_nct", "", "up_scales"],
                    ["pf_up"],
                    mode="linear",
                    name="/dec/m_source/l_sin_gen/Resize",
                ),
                helper.make_node("Resize", ["dec_base", "", "up_scales"], ["dec_up"], mode="nearest"),
                helper.make_node("Add", ["dec_up", "pf_up"], ["audio"]),
            ]
        )
    else:
        nodes.append(helper.make_node("Resize", ["dec_base", "", "up_scales"], ["audio"], mode="nearest"))

    graph = helper.make_graph(nodes, "structured_rvc", inputs, [audio_out], initializer=inits)
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def _build_echo_rmvpe_onnx(path: Path) -> Path:
    """Build a real ORT RMVPE model returning `pitchf[t] = 100 + mean(waveform[160*t : 160*(t+1)])` + 1 tail frame."""
    waveform = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
    threshold = helper.make_tensor_value_info("threshold", TensorProto.FLOAT, [1])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "frames"])

    ax1 = helper.make_tensor("ax1", TensorProto.INT64, [1], [1])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    base_f0 = helper.make_tensor("base_f0", TensorProto.FLOAT, [1], [100.0])
    pad_spec = helper.make_tensor("pad_spec", TensorProto.INT64, [4], [0, 80, 0, 80])

    nodes = [
        helper.make_node("Pad", ["waveform", "pad_spec", "zero"], ["padded_wave"]),
        helper.make_node("Unsqueeze", ["padded_wave", "ax1"], ["wave_3d"]),
        helper.make_node("AveragePool", ["wave_3d"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Squeeze", ["pooled", "ax1"], ["frame_mean"]),
        helper.make_node("Mul", ["threshold", "zero"], ["th_zero"]),
        helper.make_node("Add", ["frame_mean", "base_f0"], ["shifted"]),
        helper.make_node("Add", ["shifted", "th_zero"], ["pitchf"]),
    ]
    graph = helper.make_graph(
        nodes,
        "echo_rmvpe",
        [waveform, threshold],
        [pitchf],
        initializer=[ax1, zero, base_f0, pad_spec],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


@pytest.mark.parametrize(
    ("chunk_sec", "extra_sec", "max_fs", "expected_enc", "expected_dec"),
    [
        (0.05, 0.0, 0.0, 11, 11),
        (0.05, 0.0, MAX_FORMANT_SHIFT, 12, 12),
        (0.058, 0.40, 0.0, 48, 12),
        (0.08, 0.0, 0.0, 14, 14),
        (0.08, 0.0, MAX_FORMANT_SHIFT, 16, 16),
        (0.08, 0.40, 0.0, 52, 14),
        (0.08, 0.40, MAX_FORMANT_SHIFT, 52, 16),
        (0.08, 0.44, 0.0, 56, 14),
        (0.10, 0.40, 0.0, 54, 16),
        (0.10, 0.40, MAX_FORMANT_SHIFT, 54, 18),
        (0.108, 0.40, 0.0, 54, 17),
        (0.12, 0.40, 0.0, 56, 18),
        (0.20, 0.40, 0.0, 64, 26),
        (0.50, 0.34, 0.0, 88, 56),
        (0.50, 5.00, MAX_FORMANT_SHIFT, 554, 66),
    ],
)
def test_calculate_rvc_trim_plan_margins_and_invariants(
    chunk_sec: float,
    extra_sec: float,
    max_fs: float,
    expected_enc: int,
    expected_dec: int,
) -> None:
    plan = calculate_rvc_trim_plan(chunk_sec, extra_sec, max_formant_shift=max_fs)
    assert plan.enc_frames >= plan.flow_frames >= plan.dec_frames >= 1
    assert plan.flow_frames == min(plan.enc_frames, plan.dec_frames + FLOW_LEFT_RECEPTIVE_FIELD_FRAMES)
    assert plan.enc_frames == expected_enc
    assert plan.dec_frames == expected_dec

    out_ms = (chunk_sec + min(chunk_sec, 0.03) + 0.012) * 1000.0
    assert plan.dec_frames * 10.0 - out_ms >= 18.0 - 1e-6
    if max_fs > 0.0:
        alpha = 2.0 ** (max_fs / 12.0)
        assert plan.dec_frames * 10.0 - out_ms * alpha >= 10.0 - 1e-6


@pytest.mark.parametrize("is_f0", [True, False])
@pytest.mark.parametrize(
    "plan",
    [
        RvcTrimPlan(enc_frames=52, flow_frames=40, dec_frames=16),
        RvcTrimPlan(enc_frames=32, flow_frames=32, dec_frames=16),
        RvcTrimPlan(enc_frames=16, flow_frames=16, dec_frames=16),
    ],
    ids=["trim_flow_and_dec", "trim_dec_only", "noop_untrimmed"],
)
def test_patch_rvc_model_for_progressive_trim_and_ep_coexistence(
    tmp_path: Path,
    is_f0: bool,
    plan: RvcTrimPlan,
) -> None:
    upsample = 4
    model_path = _build_structured_rvc_onnx(
        tmp_path / f"struct_{'f0' if is_f0 else 'nof0'}.onnx",
        is_f0=is_f0,
        channels=8,
        upsample_rate=upsample,
    )
    payload, was_trimmed = patch_rvc_model_for_progressive_trim(model_path, plan)
    assert was_trimmed is plan.is_trimmed

    if was_trimmed:
        assert isinstance(payload, bytes)
        onnx.checker.check_model(onnx.load_model_from_string(payload))
        ov_bytes = patch_rvc_model_for_openvino(payload)
        onnx.checker.check_model(onnx.load_model_from_string(ov_bytes))
        cm_bytes = patch_rvc_model_for_coreml(payload, target_frames=plan.enc_frames)
        onnx.checker.check_model(onnx.load_model_from_string(cm_bytes))

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(payload) if isinstance(payload, Path) else payload, so, ["CPUExecutionProvider"])
    feats = np.arange(plan.enc_frames, dtype=np.float32)[None, :, None].repeat(8, axis=2)
    feed = {
        "feats": feats,
        "p_len": np.array([plan.enc_frames], dtype=np.int64),
        "sid": np.array([0], dtype=np.int64),
    }
    if is_f0:
        feed["pitch"] = np.zeros((1, plan.enc_frames), dtype=np.int64)
        feed["pitchf"] = np.arange(100, 100 + plan.enc_frames, dtype=np.float32)[None, :]

    out = sess.run(["audio"], feed)[0].reshape(-1)
    assert out.shape == (plan.dec_frames * upsample,)

    expected_dec = np.arange(plan.enc_frames - plan.dec_frames, plan.enc_frames, dtype=np.float32) * 8.0
    expected_up = np.repeat(expected_dec, upsample)
    if is_f0:
        pf_tail = feed["pitchf"][0, -plan.dec_frames :]
        assert np.all(out >= expected_up + pf_tail[0] - 1.0)
        assert np.all(out <= expected_up + pf_tail[-1] + 1.0)
    else:
        np.testing.assert_allclose(out, expected_up, atol=1e-5)


def test_patch_rvc_model_skips_applio_rate_and_synthetic_models(
    tmp_path: Path,
    synthetic_rvc_modules: MinimalRvcOnnxModels,
) -> None:
    applio_path = _build_structured_rvc_onnx(tmp_path / "applio.onnx", is_f0=True, with_rate_input=True)
    plan = RvcTrimPlan(enc_frames=52, flow_frames=40, dec_frames=16)

    payload_applio, trimmed_applio = patch_rvc_model_for_progressive_trim(applio_path, plan)
    assert trimmed_applio is False
    assert payload_applio == applio_path

    payload_min, trimmed_min = patch_rvc_model_for_progressive_trim(synthetic_rvc_modules.rvc_f0_768, plan)
    assert trimmed_min is False
    assert payload_min == synthetic_rvc_modules.rvc_f0_768


def test_rolling_raw_f0_history_preserves_context_live_shift_gate_and_switch(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    echo_rmvpe = _build_echo_rmvpe_onnx(tmp_path / "echo_rmvpe.onnx")
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="rolling_f0",
        voice_changer_type="RVC",
        model_file=synthetic_rvc_modules.rvc_f0_768,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
    )
    snapshot_holder = [
        SessionSnapshot(
            model_id="rolling_f0",
            chunk_sec=0.08,
            extra_frame_sec=0.60,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.0,
            formant_shift=0.0,
        )
    ]
    pipeline = RVCPipeline(slot, device=0, extra_frame_sec=0.60, snapshot_getter=lambda: snapshot_holder[0])
    pipeline.pitch_estimator = RMVPEOnnxPitchEstimator("rmvpe", echo_rmvpe, device=0)

    captured_pitchf: list[np.ndarray] = []
    raw_lengths: list[int] = []
    orig_infer = pipeline.rvc.infer
    orig_estimate_raw = pipeline.pitch_estimator.estimate_raw

    def spy_infer(feats, feats_len, pitch_coarse, pitchf, sid, convert_length=None):
        captured_pitchf.append(pitchf.copy())
        return orig_infer(feats, feats_len, pitch_coarse, pitchf, sid, convert_length=convert_length)

    def spy_estimate_raw(*args, **kwargs):
        out = orig_estimate_raw(*args, **kwargs)
        raw_lengths.append(int(out.shape[0]))
        return out

    monkeypatch.setattr(pipeline.rvc, "infer", spy_infer)
    monkeypatch.setattr(pipeline.pitch_estimator, "estimate_raw", spy_estimate_raw)

    # 10 chunks of 80 ms (1280 samples = 8 frames each): audio_buffer is 11,680 samples (enc_frames = 72)
    # while RMVPE's 32-frame-aligned window is 10,080 samples (64 frames), trimming the oldest 8 frames.
    chunks = [np.full(1280, 0.05 * (idx + 1), dtype=np.float32) for idx in range(10)]
    for ch in chunks:
        pipeline.run(ch, real_crossfade_sec=0.03)

    assert raw_lengths[-1] == 64

    # Oldest 8 frames (trimmed by 32-frame alignment) must still carry real raw Hz values, not zeros.
    # Centered 80-sample padding averages the boundary frame with the neighboring chunk/zero pad, so check interior frames.
    assert pipeline.pitchf_buffer is not None
    raw_hist = pipeline.pitchf_buffer[0]
    assert raw_hist.shape[0] == pipeline.trim_plan.enc_frames
    assert float(raw_hist[3]) == pytest.approx(100.0 + 0.05 * 2, abs=1e-4)
    assert float(raw_hist[-2]) == pytest.approx(100.0 + 0.05 * 10, abs=1e-4)

    # Live pitch_shift applies uniformly across the entire window without mutating raw pitchf_buffer.
    before_raw = raw_hist.copy()
    snapshot_holder[0] = snapshot_holder[0].model_copy(update={"pitch_shift": 12})
    pipeline.run(np.full(1280, 0.55, dtype=np.float32), real_crossfade_sec=0.03)
    assert pipeline.pitchf_buffer is not None
    assert float(pipeline.pitchf_buffer[0, -2]) == pytest.approx(100.55, abs=1e-4)
    assert float(captured_pitchf[-1][0, -2]) == pytest.approx(201.10, abs=1e-3)
    assert float(captured_pitchf[-1][0, -10]) == pytest.approx(before_raw[-2] * 2.0, abs=1e-3)

    # Closed noise gate shifts pitchf_buffer left and zero-fills the trailing 8 frames.
    snapshot_holder[0] = snapshot_holder[0].model_copy(update={"noise_gate": -1.0})
    for _ in range(10):
        pipeline.run(np.zeros(1280, dtype=np.float32), real_crossfade_sec=0.03)
        if not pipeline.is_gate_open:
            break
    assert pipeline.is_gate_open is False
    assert bool(np.all(pipeline.pitchf_buffer[0, -8:] == 0.0))

    # Switching estimator preserves raw Hz history until reset_buffers().
    prev_nonzero = float(np.max(pipeline.pitchf_buffer[0]))
    assert prev_nonzero > 100.0
    pipeline.set_pitch_estimator_type("fcpe")
    assert float(np.max(pipeline.pitchf_buffer[0])) == pytest.approx(prev_nonzero, abs=1e-4)
    pipeline.reset_buffers()
    assert not np.any(pipeline.pitchf_buffer)


def test_rolling_pure_faiss_cache_prevents_decay_prefix_attenuation_and_stale_reuse(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dim = 256
    # Deterministic retrieved vectors far from raw features so decay / attenuation are immediately visible.
    retrieved_vec = np.full(dim, 10.0, dtype=np.float32)
    index = faiss.IndexFlatL2(dim)
    index.add(retrieved_vec.reshape(1, dim))
    index_path = tmp_path / "const_256.index"
    index_path.write_bytes(bytes(faiss.serialize_index(index)))

    slot = RVCSlotInfo(
        slot_index=0,
        model_id="pure_faiss",
        voice_changer_type="RVC",
        inferencer_type="onnxRVCNono",
        model_file=synthetic_rvc_modules.rvc_nof0_256,
        index_file=index_path,
        is_f0=False,
        sample_rate=40000,
        emb_channels=dim,
        index_ratio=0.5,
        chunk_sec=0.2,
    )
    snapshot_holder = [
        SessionSnapshot(
            model_id="pure_faiss",
            chunk_sec=0.2,
            extra_frame_sec=0.4,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.5,
            formant_shift=0.0,
        )
    ]
    pipeline = RVCPipeline(slot, device=0, extra_frame_sec=0.4, snapshot_getter=lambda: snapshot_holder[0])

    raw_val = 2.0
    monkeypatch.setattr(
        pipeline.embedder,
        "extract_features",
        lambda audio: np.full((1, (audio.shape[0] - 80) // 320, dim), raw_val, dtype=np.float32),
    )
    captured_feats: list[np.ndarray] = []
    orig_infer = pipeline.rvc.infer

    def spy_infer(feats, feats_len, pitch_coarse, pitchf, sid, convert_length=None):
        captured_feats.append(feats.copy())
        return orig_infer(feats, feats_len, pitch_coarse, pitchf, sid, convert_length=convert_length)

    monkeypatch.setattr(pipeline.rvc, "infer", spy_infer)
    chunk = np.full(3200, 0.2, dtype=np.float32)

    # First chunk: uncached prefix must stay unattenuated (== raw_val), trailing 10 50-fps frames blended to 0.5*10 + 0.5*2 = 6.0.
    pipeline.run(chunk, real_crossfade_sec=0.03)
    f0 = captured_feats[-1][0, :, 0]
    np.testing.assert_allclose(f0[:-20], raw_val, atol=1e-5)
    np.testing.assert_allclose(f0[-20:], 6.0, atol=1e-5)

    # Next 3 chunks: previously retrieved frames must stay 6.0 (no r^k decay).
    for _ in range(3):
        pipeline.run(chunk, real_crossfade_sec=0.03)
    f3 = captured_feats[-1][0, :, 0]
    np.testing.assert_allclose(f3, 6.0, atol=1e-5)

    # Live index_ratio change applies uniformly across the entire window: 0.2*10 + 0.8*2 = 3.6.
    snapshot_holder[0] = snapshot_holder[0].model_copy(update={"index_ratio": 0.2})
    pipeline.run(chunk, real_crossfade_sec=0.03)
    np.testing.assert_allclose(captured_feats[-1][0, :, 0], 3.6, atol=1e-5)

    # Toggling index_ratio 0.2 -> 0.0 -> 0.2 marks the skipped chunk invalid (unattenuated raw_val).
    snapshot_holder[0] = snapshot_holder[0].model_copy(update={"index_ratio": 0.0})
    pipeline.run(chunk, real_crossfade_sec=0.03)
    np.testing.assert_allclose(captured_feats[-1][0, :, 0], raw_val, atol=1e-5)

    snapshot_holder[0] = snapshot_holder[0].model_copy(update={"index_ratio": 0.2})
    pipeline.run(chunk, real_crossfade_sec=0.03)
    f_after = captured_feats[-1][0, :, 0]
    np.testing.assert_allclose(f_after[-40:-20], raw_val, atol=1e-5)
    np.testing.assert_allclose(f_after[-20:], 3.6, atol=1e-5)

    # Noise-gate closure advances validity mask by query_len.
    snapshot_holder[0] = snapshot_holder[0].model_copy(update={"noise_gate": -1.0})
    for _ in range(10):
        pipeline.run(np.zeros(3200, dtype=np.float32), real_crossfade_sec=0.03)
    assert pipeline.is_gate_open is False
    assert pipeline._faiss_history_buf is not None
    assert (pipeline._faiss_valid_bits >> (pipeline._faiss_history_buf.shape[0] - 10)) == 0

    pipeline.reset_buffers()
    assert pipeline._faiss_valid_bits == 0
