from __future__ import annotations

import os
import time
from pathlib import Path

import faiss
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from tests.conftest import MinimalRvcOnnxModels
from tests.test_rvc_progressive_trim import _build_structured_rvc_onnx
from vcclient.device import (
    DeviceConfig,
    rvc_boost,
)
from vcclient.device.rvc_boost import (
    BOOST_CACHE_MAX_ENTRIES,
    prefix_graph,
    prune_dead_nodes,
    resolve_or_build_cached_onnx,
)
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline
from vcclient.voice_changer.voice_changer_const import PitchEstimatorType


def _build_structured_rvc_for_boost(
    path: Path,
    *,
    is_f0: bool = True,
    emb_channels: int = 768,
    sample_rate: int = 40000,
    with_rate_input: bool = False,
) -> Path:
    """Build a structured RVC ONNX matching real `enc_p.proj.weight` / `dec.conv_pre.weight` boundaries."""
    upsample_rate = max(1, sample_rate // 100)
    return _build_structured_rvc_onnx(
        path,
        is_f0=is_f0,
        channels=emb_channels,
        upsample_rate=upsample_rate,
        with_rate_input=with_rate_input,
    )


def _build_if_subgraph_fcpe_onnx(path: Path) -> Path:
    """Build an FCPE-like ONNX containing an `If` control-flow subgraph capturing an outer tensor."""
    audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples", 1])
    f0_hz = helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames", 1])

    amp_th = helper.make_tensor("amp_th", TensorProto.FLOAT, [1], [0.003])
    cond_val = helper.make_tensor("cond_val", TensorProto.BOOL, [], [True])
    f0_voiced = helper.make_tensor("f0_voiced", TensorProto.FLOAT, [1], [220.0])
    f0_silent = helper.make_tensor("f0_silent", TensorProto.FLOAT, [1], [0.0])

    then_graph = helper.make_graph(
        [helper.make_node("Where", ["voiced_mask", "f0_voiced", "f0_silent"], ["then_out"])],
        "then_branch",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, [1, "frames", 1])],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Where", ["voiced_mask", "f0_silent", "f0_silent"], ["else_out"])],
        "else_branch",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, [1, "frames", 1])],
    )

    nodes = [
        helper.make_node("Abs", ["audio"], ["abs_audio"]),
        helper.make_node("Transpose", ["abs_audio"], ["nchw"], perm=[0, 2, 1]),
        helper.make_node("AveragePool", ["nchw"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Transpose", ["pooled"], ["nhwc"], perm=[0, 2, 1]),
        helper.make_node("Greater", ["nhwc", "amp_th"], ["voiced_mask"]),
        helper.make_node("If", ["cond_val"], ["f0_hz"], then_branch=then_graph, else_branch=else_graph),
    ]
    graph = helper.make_graph(
        nodes,
        "fcpe_if_test",
        [audio],
        [f0_hz],
        initializer=[amp_th, cond_val, f0_voiced, f0_silent],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def _make_dummy_index(path: Path, dim: int) -> Path:
    index = faiss.IndexFlatL2(dim)
    index.add(np.full((1, dim), 9.0, dtype=np.float32))
    path.write_bytes(bytes(faiss.serialize_index(index)))
    return path


@pytest.mark.parametrize(
    ("is_f0", "emb_channels", "pitch_estimator", "chunk_sec", "extra_sec", "formant_shift"),
    [
        (True, 768, "rmvpe", 0.08, 0.40, 0.0),
        (True, 256, "rmvpe", 0.08, 0.40, 0.0),
        (True, 768, "fcpe", 0.08, 0.40, 0.0),
        (True, 768, "astraf0", 0.08, 0.40, 0.0),
        (True, 768, "rmvpe", 0.08, 0.40, 1.5),
        (True, 768, "rmvpe", 0.08, 0.40, -1.2),
        (False, 768, "rmvpe", 0.08, 0.40, 0.0),
        (False, 256, "rmvpe", 0.08, 0.40, 0.0),
        (True, 768, "rmvpe", 0.05, 0.01, 0.0),
        (True, 768, "fcpe", 0.05, 0.01, 0.0),
        (True, 768, "astraf0", 0.05, 0.01, 0.0),
    ],
    ids=[
        "f0_768_rmvpe",
        "f0_256_rmvpe",
        "f0_768_fcpe",
        "f0_768_astraf0",
        "f0_768_rmvpe_fs_pos",
        "f0_768_rmvpe_fs_neg",
        "nof0_768",
        "nof0_256",
        "f0_768_rmvpe_short_pad",
        "f0_768_fcpe_short_pad",
        "f0_768_astraf0_short_pad",
    ],
)
def test_boost_fused_matches_standard_pipeline_without_index(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_f0: bool,
    emb_channels: int,
    pitch_estimator: str,
    chunk_sec: float,
    extra_sec: float,
    formant_shift: float,
) -> None:
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "boost_cache")

    if pitch_estimator == "fcpe":
        if_fcpe = _build_if_subgraph_fcpe_onnx(tmp_path / "fcpe_if.onnx")
        from vcclient.voice_changer.module_manager import module_manager as mm_mod

        patched_modules = [
            m.model_copy(update={"save_to": if_fcpe}) if m.id == "fcpe.onnx" else m for m in mm_mod.REGISTERED_MODULES
        ]
        monkeypatch.setattr(mm_mod, "REGISTERED_MODULES", patched_modules)
        monkeypatch.setattr(mm_mod, "_status_initialized", False)
    elif pitch_estimator == "astraf0":
        from vcclient.voice_changer.module_manager import module_manager as mm_mod

        astra_path = tmp_path / "astraf0_synth.onnx"
        w_in = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
        f0_out = helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames"])
        ax1 = helper.make_tensor("ax1", TensorProto.INT64, [1], [1])
        base_f0 = helper.make_tensor("base_f0", TensorProto.FLOAT, [1], [220.0])
        pad_spec = helper.make_tensor("pad_spec", TensorProto.INT64, [4], [0, 0, 80, 80])
        zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
        astra_graph = helper.make_graph(
            [
                helper.make_node("Pad", ["waveform", "pad_spec", "zero"], ["padded"]),
                helper.make_node("Unsqueeze", ["padded", "ax1"], ["w3"]),
                helper.make_node("AveragePool", ["w3"], ["pooled"], kernel_shape=[160], strides=[160]),
                helper.make_node("Squeeze", ["pooled", "ax1"], ["mean"]),
                helper.make_node("Add", ["mean", "base_f0"], ["f0_hz"]),
            ],
            "astraf0_synth",
            [w_in],
            [f0_out],
            initializer=[ax1, base_f0, pad_spec, zero],
        )
        onnx.save(helper.make_model(astra_graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)]), astra_path)
        monkeypatch.setattr(mm_mod, "get_bundled_astraf0_filepath", lambda: astra_path)

    model_path = _build_structured_rvc_for_boost(
        tmp_path / f"rvc_{'f0' if is_f0 else 'nof0'}_{emb_channels}.onnx",
        is_f0=is_f0,
        emb_channels=emb_channels,
    )
    index_path = _make_dummy_index(tmp_path / f"dummy_{emb_channels}.index", emb_channels)
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="boost_eq",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC" if is_f0 else "onnxRVCNono",
        model_file=model_path,
        index_file=index_path,
        is_f0=is_f0,
        sample_rate=40000,
        emb_channels=emb_channels,
        chunk_sec=chunk_sec,
        pitch_estimator=pitch_estimator,  # type: ignore[arg-type]
        index_ratio=0.75,
        formant_shift=formant_shift,
    )

    std_snap = [
        SessionSnapshot(
            model_id="boost_eq",
            chunk_sec=chunk_sec,
            extra_frame_sec=extra_sec,
            boost_mode=False,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.0,
            formant_shift=formant_shift,
            pitch_estimator=pitch_estimator,  # type: ignore[arg-type]
        )
    ]
    boost_snap = [
        SessionSnapshot(
            model_id="boost_eq",
            chunk_sec=chunk_sec,
            extra_frame_sec=extra_sec,
            boost_mode=True,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.0,  # Plan B: starting at 0% builds an index-free Boost graph
            formant_shift=formant_shift,
            pitch_estimator=pitch_estimator,  # type: ignore[arg-type]
        )
    ]

    std_pipe = RVCPipeline(slot, device=0, extra_frame_sec=extra_sec, snapshot_getter=lambda: std_snap[0])
    boost_pipe = RVCPipeline(slot, device=0, extra_frame_sec=extra_sec, snapshot_getter=lambda: boost_snap[0])

    assert boost_pipe.boost_mode is True
    assert boost_pipe.index_data is None
    assert boost_pipe.boost_index_active is False
    assert boost_pipe.boost_index_skip_reason == "zero_ratio"
    assert boost_pipe._boost_fused_runner is not None
    assert not hasattr(boost_pipe, "embedder")
    assert not hasattr(boost_pipe, "rvc")

    info = boost_pipe.get_pipeline_info()
    assert info.inferencer_info.onnx_providers == ["CPUExecutionProvider"]

    chunk_samples = int(round(chunk_sec * 16000))
    rng = np.random.default_rng(42)
    chunks = [rng.uniform(0.05, 0.35, chunk_samples).astype(np.float32) for _ in range(6)]
    silent_chunks = [np.zeros(chunk_samples, dtype=np.float32) for _ in range(4)]

    # Active speech, live pitch shift change, then silence gate progression.
    for idx, ch in enumerate(chunks + silent_chunks):
        if idx == 3:
            std_snap[0] = std_snap[0].model_copy(update={"pitch_shift": 5})
            boost_snap[0] = boost_snap[0].model_copy(update={"pitch_shift": 5})
        if idx == 5:
            # Verify live formant_shift / locked index_ratio mutation on snapshot is ignored by zero-ratio Boost pipeline.
            boost_snap[0] = boost_snap[0].model_copy(update={"formant_shift": -2.5, "index_ratio": 0.75})
        std_out = std_pipe.run(ch, real_crossfade_sec=min(0.03, chunk_sec))
        boost_out = boost_pipe.run(ch, real_crossfade_sec=min(0.03, chunk_sec))
        assert boost_out.shape == std_out.shape
        assert np.all(np.isfinite(boost_out))
        np.testing.assert_allclose(boost_out, std_out, atol=2e-4, rtol=1e-4)

    boost_pipe.reset_buffers()
    assert boost_pipe.pitchf_buffer is None or not np.any(boost_pipe.pitchf_buffer)
    assert boost_pipe._pitch_executor is None


def test_boost_mode_gracefully_falls_back_for_applio_rate_graph(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "boost_cache")
    applio_path = _build_structured_rvc_for_boost(
        tmp_path / "applio_rate.onnx",
        is_f0=True,
        emb_channels=768,
        with_rate_input=True,
    )
    assert rvc_boost.is_standard_boostable_rvc_graph(onnx.load(str(applio_path)), is_f0=True) is False
    cpu_dev = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_index=0, device_type="CPU", name="CPU")
    assert (
        rvc_boost.try_build_boost_fused_runner(
            device=cpu_dev,
            embedder_path=synthetic_rvc_modules.embedder,
            embedder_output_name="unit12",
            emb_channels=768,
            pitch_path=synthetic_rvc_modules.rmvpe,
            pitch_estimator_type="rmvpe",
            rvc_path=applio_path,
            is_f0=True,
            convert_size=8480,
            hop_frames=8,
            extra_frame_sec=0.40,
            sample_rate=40000,
            trim_plan=rvc_boost.RvcTrimPlan(enc_frames=52, flow_frames=38, dec_frames=14),
            formant_shift=0.0,
        )
        is None
    )

    # Also verify runtime fallback in RVCPipeline keeps index disabled and formant locked.
    monkeypatch.setattr(rvc_boost, "is_standard_boostable_rvc_graph", lambda *_args, **_kwargs: False)
    index_path = _make_dummy_index(tmp_path / "fallback.index", 768)
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="fallback_boost",
        voice_changer_type="RVC",
        model_file=synthetic_rvc_modules.rvc_f0_768,
        index_file=index_path,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        index_ratio=0.8,
        formant_shift=0.0,
    )
    snap = SessionSnapshot(
        model_id="fallback_boost",
        chunk_sec=0.08,
        extra_frame_sec=0.40,
        boost_mode=True,
        index_ratio=0.8,
        formant_shift=0.0,
    )
    pipe = RVCPipeline(slot, device=0, extra_frame_sec=0.40, snapshot_getter=lambda: snap)
    assert pipe._boost_fused_runner is None
    assert pipe.index_data is not None
    assert pipe.boost_index_active is False
    assert pipe.boost_index_skip_reason is None
    assert pipe.trim_plan.dec_frames == 14
    out = pipe.run(np.full(1280, 0.2, dtype=np.float32), real_crossfade_sec=0.03)
    assert np.all(np.isfinite(out))
    assert pipe._pitch_executor is None


def test_boost_cpu_session_stops_spinning_after_run() -> None:
    cpu_dev = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_index=0, device_type="CPU", name="CPU")
    options = cpu_dev._configure_session_options(patch_type="rvc_boost_fused")
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "1"
    assert options.get_session_config_entry("session.force_spinning_stop") == "1"


def test_boost_cache_hit_reuse_and_lru_eviction(tmp_path: Path) -> None:
    cache_dir = tmp_path / "lru_cache"
    build_count = 0

    def _make_builder(val: float):
        def _build(dest: Path) -> None:
            nonlocal build_count
            build_count += 1
            graph = helper.make_graph(
                [helper.make_node("Add", ["x", "c"], ["y"])],
                "tiny",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
                initializer=[helper.make_tensor("c", TensorProto.FLOAT, [1], [val])],
            )
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(dest))

        return _build

    p1 = resolve_or_build_cached_onnx({"kind": "fused", "id": 1}, _make_builder(1.0), cache_dir=cache_dir)
    p1_again = resolve_or_build_cached_onnx({"kind": "fused", "id": 1}, _make_builder(1.0), cache_dir=cache_dir)
    assert p1 == p1_again
    assert build_count == 1

    time.sleep(0.02)
    p2 = resolve_or_build_cached_onnx({"kind": "fused", "id": 2}, _make_builder(2.0), cache_dir=cache_dir)
    # Touch p1 so p2 becomes least-recently-used before adding p3.
    time.sleep(0.02)
    os.utime(p1, None)
    p3 = resolve_or_build_cached_onnx({"kind": "fused", "id": 3}, _make_builder(3.0), cache_dir=cache_dir)

    remaining = sorted(p.name for p in cache_dir.glob("*.onnx"))
    assert len(remaining) == BOOST_CACHE_MAX_ENTRIES
    assert p1.exists()
    assert p3.exists()
    assert not p2.exists()
    assert build_count == 3


def test_prune_and_prefix_preserve_if_subgraph_outer_references(tmp_path: Path) -> None:
    model_path = _build_if_subgraph_fcpe_onnx(tmp_path / "fcpe_if.onnx")
    model = onnx.load(str(model_path))
    removed = prune_dead_nodes(model.graph)
    assert removed == 0
    prefix_graph(model.graph, "f0_")
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    out = sess.run(["f0_f0_hz"], {"f0_audio": np.full((1, 3200, 1), 0.1, dtype=np.float32)})[0]
    assert out.shape[1] == 20
    np.testing.assert_allclose(out, 220.0)


def test_boost_openvino_patch_produces_valid_fused_graph(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "ov_cache"
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", cache_dir)
    model_path = _build_structured_rvc_for_boost(tmp_path / "ov_rvc.onnx", is_f0=True, emb_channels=768)
    out_file = tmp_path / "ov_fused.onnx"
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    trim_plan = calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0)
    up_frames, out_samples = rvc_boost._build_boost_fused_file(
        out_file,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=synthetic_rvc_modules.rmvpe,
        pitch_estimator_type="rmvpe",
        rvc_path=model_path,
        is_f0=True,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=True,
    )
    assert up_frames == 52
    assert out_samples > 0
    onnx.checker.check_model(str(out_file))
    loaded = onnx.load(str(out_file))
    resize_ops = [n for n in loaded.graph.node if n.op_type == "Resize" and "m_source" in n.name]
    assert len(resize_ops) == 1
    assert any(n.op_type == "Unsqueeze" and n.output[0] == resize_ops[0].input[0] for n in loaded.graph.node)


def _flatten_rvc_output_to_1d(src_path: Path, dst_path: Path) -> Path:
    model = onnx.load(str(src_path))
    orig_out = model.graph.output[0].name
    model.graph.initializer.append(helper.make_tensor("__test_flat_shape", TensorProto.INT64, [1], [-1]))
    model.graph.node.append(helper.make_node("Reshape", [orig_out, "__test_flat_shape"], ["audio_1d"]))
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("audio_1d", TensorProto.FLOAT, ["samples"]))
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_path))
    return dst_path


@pytest.mark.parametrize(
    ("output_rank", "is_f0"),
    [
        (1, True),
        (3, True),
        (1, False),
        (3, False),
    ],
)
def test_boost_fused_normalizes_1d_and_3d_rvc_outputs(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    output_rank: int,
    is_f0: bool,
) -> None:
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    base_3d = _build_structured_rvc_for_boost(
        tmp_path / f"base_3d_{'f0' if is_f0 else 'nof0'}.onnx",
        is_f0=is_f0,
        emb_channels=768,
    )
    model_path = (
        _flatten_rvc_output_to_1d(base_3d, tmp_path / f"base_1d_{'f0' if is_f0 else 'nof0'}.onnx")
        if output_rank == 1
        else base_3d
    )
    trim_plan = calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0)
    convert_size = 8480
    hop_frames = 8

    out_path = tmp_path / f"fused_r{output_rank}_{'f0' if is_f0 else 'nof0'}.onnx"
    ref_path = tmp_path / f"fused_ref_{'f0' if is_f0 else 'nof0'}.onnx"
    up_out, out_samples = rvc_boost._build_boost_fused_file(
        out_path,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=synthetic_rvc_modules.rmvpe if is_f0 else None,
        pitch_estimator_type="rmvpe" if is_f0 else None,
        rvc_path=model_path,
        is_f0=is_f0,
        convert_size=convert_size,
        hop_frames=hop_frames,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
    )
    up_ref, ref_samples = rvc_boost._build_boost_fused_file(
        ref_path,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=synthetic_rvc_modules.rmvpe if is_f0 else None,
        pitch_estimator_type="rmvpe" if is_f0 else None,
        rvc_path=base_3d,
        is_f0=is_f0,
        convert_size=convert_size,
        hop_frames=hop_frames,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
    )
    assert up_out == up_ref > 0
    assert out_samples == ref_samples > 0
    onnx.checker.check_model(str(out_path))

    rng = np.random.default_rng(1234)
    audio = rng.standard_normal((1, convert_size), dtype=np.float32) * 0.1
    p_len = np.array([trim_plan.enc_frames], dtype=np.int64)
    prev_pf = np.zeros((1, up_out), dtype=np.float32)
    pitch_scale = np.array([1.0], dtype=np.float32)

    def _run_1d(onnx_file: Path) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        out_meta = sess.get_outputs()
        assert out_meta[0].name == "audio_out"
        assert list(out_meta[0].shape) == [out_samples]
        out_buf = np.empty((out_samples,), dtype=np.float32)
        ov_out = ort.OrtValue.ortvalue_from_numpy(out_buf)
        io = sess.io_binding()
        io.bind_cpu_input("audio", audio)
        io.bind_cpu_input("p_len", p_len)
        if is_f0:
            io.bind_cpu_input("prev_pitchf", prev_pf)
            io.bind_cpu_input("pitch_scale", pitch_scale)
            io.bind_ortvalue_output("next_pitchf", ort.OrtValue.ortvalue_from_numpy(np.empty((1, up_out), np.float32)))
        io.bind_ortvalue_output("audio_out", ov_out)
        sess.run_with_iobinding(io)
        io.synchronize_outputs()
        return out_buf

    actual = _run_1d(out_path)
    expected = _run_1d(ref_path)
    assert actual.shape == (out_samples,)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def _build_conformer_glu_fcpe_onnx(path: Path) -> Path:
    """Build an FCPE-like ONNX with `If` guard + Conformer GLU `Conv -> Split(axis=1) -> Sigmoid -> Mul`."""
    audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples", 1])
    f0_hz = helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames", 1])

    cond_val = helper.make_tensor("cond_val", TensorProto.BOOL, [], [True])
    then_graph = helper.make_graph(
        [helper.make_node("Identity", ["pooled_t"], ["then_out"])],
        "then_branch",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, [1, 16, "frames"])],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Identity", ["pooled_t"], ["else_out"])],
        "else_branch",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, [1, 16, "frames"])],
    )

    conv_in_w = np.full((16, 1, 1), 1.0, dtype=np.float32)
    conv_glu_w = np.full((32, 16, 1), 0.1, dtype=np.float32)
    conv_glu_b = np.full((32,), 0.5, dtype=np.float32)
    scale_hz = helper.make_tensor("scale_hz", TensorProto.FLOAT, [1], [220.0])

    nodes = [
        helper.make_node("Abs", ["audio"], ["abs_audio"]),
        helper.make_node("Transpose", ["abs_audio"], ["nchw"], perm=[0, 2, 1]),
        helper.make_node("AveragePool", ["nchw"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Conv", ["pooled", "conv_in_w"], ["pooled_t"], kernel_shape=[1]),
        helper.make_node("If", ["cond_val"], ["if_out"], then_branch=then_graph, else_branch=else_graph),
        helper.make_node("Conv", ["if_out", "conv_glu_w", "conv_glu_b"], ["glu_pre"], kernel_shape=[1]),
        helper.make_node("Split", ["glu_pre"], ["glu_a", "glu_b"], axis=1),
        helper.make_node("Sigmoid", ["glu_b"], ["glu_sig"]),
        helper.make_node("Mul", ["glu_a", "glu_sig"], ["glu_out"]),
        helper.make_node("ReduceMean", ["glu_out"], ["glu_mean"], axes=[1], keepdims=1),
        helper.make_node("Mul", ["glu_mean", "scale_hz"], ["f0_nct"]),
        helper.make_node("Transpose", ["f0_nct"], ["f0_hz"], perm=[0, 2, 1]),
    ]
    graph = helper.make_graph(
        nodes,
        "fcpe_conformer_glu_test",
        [audio],
        [f0_hz],
        initializer=[
            cond_val,
            helper.make_tensor("conv_in_w", TensorProto.FLOAT, conv_in_w.shape, conv_in_w.flatten().tolist()),
            helper.make_tensor("conv_glu_w", TensorProto.FLOAT, conv_glu_w.shape, conv_glu_w.flatten().tolist()),
            helper.make_tensor("conv_glu_b", TensorProto.FLOAT, conv_glu_b.shape, conv_glu_b.flatten().tolist()),
            scale_hz,
        ],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def test_boost_fcpe_conformer_glu_split_rewritten_for_directml(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    fcpe_path = _build_conformer_glu_fcpe_onnx(tmp_path / "fcpe_glu.onnx")
    rvc_path = _build_structured_rvc_for_boost(tmp_path / "rvc_glu.onnx", is_f0=True, emb_channels=768)
    out_file = tmp_path / "fused_glu.onnx"

    trim_plan = calculate_rvc_trim_plan(0.08, 0.311, max_formant_shift=0.0)
    up_frames, out_samples = rvc_boost._build_boost_fused_file(
        out_file,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=fcpe_path,
        pitch_estimator_type="fcpe",
        rvc_path=rvc_path,
        is_f0=True,
        convert_size=7200,
        hop_frames=8,
        extra_frame_sec=0.311,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
    )
    assert out_samples > 0
    onnx.checker.check_model(str(out_file))
    fused = onnx.load(str(out_file))
    f0_splits = [n for n in fused.graph.node if n.op_type == "Split" and n.name.startswith("f0_")]
    assert f0_splits == []

    rng = np.random.default_rng(7)
    feed = {
        "audio": rng.uniform(0.05, 0.25, (1, 7200)).astype(np.float32),
        "p_len": np.array([trim_plan.enc_frames], dtype=np.int64),
        "prev_pitchf": np.zeros((1, up_frames), dtype=np.float32),
        "pitch_scale": np.array([1.0], dtype=np.float32),
    }
    cpu_sess = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
    cpu_audio, cpu_pf = cpu_sess.run(None, feed)
    assert float(cpu_pf.mean()) > 100.0
    assert np.all(np.isfinite(cpu_audio))

    # End-to-end equivalence against Standard RVCPipeline on CPU.
    from vcclient.voice_changer.module_manager import module_manager as mm_mod

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "glu_cache")
    patched_modules = [
        m.model_copy(update={"save_to": fcpe_path}) if m.id == "fcpe.onnx" else m for m in mm_mod.REGISTERED_MODULES
    ]
    monkeypatch.setattr(mm_mod, "REGISTERED_MODULES", patched_modules)
    monkeypatch.setattr(mm_mod, "_status_initialized", False)
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="glu_eq",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        model_file=rvc_path,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        pitch_estimator="fcpe",
        index_ratio=0.0,
        formant_shift=0.0,
    )
    std_snap = SessionSnapshot(
        model_id="glu_eq",
        chunk_sec=0.08,
        extra_frame_sec=0.311,
        boost_mode=False,
        noise_gate=-100.0,
        pitch_shift=0,
        index_ratio=0.0,
        formant_shift=0.0,
        pitch_estimator="fcpe",
    )
    boost_snap = std_snap.model_copy(update={"boost_mode": True})
    std_pipe = RVCPipeline(slot, device=0, extra_frame_sec=0.311, snapshot_getter=lambda: std_snap)
    boost_pipe = RVCPipeline(slot, device=0, extra_frame_sec=0.311, snapshot_getter=lambda: boost_snap)
    for _ in range(4):
        ch = rng.uniform(0.05, 0.25, 1280).astype(np.float32)
        np.testing.assert_allclose(
            boost_pipe.run(ch, real_crossfade_sec=0.03),
            std_pipe.run(ch, real_crossfade_sec=0.03),
            atol=2e-4,
            rtol=1e-4,
        )

    if "DmlExecutionProvider" in ort.get_available_providers():
        dml_sess = ort.InferenceSession(str(out_file), providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        _dml_audio, dml_pf = dml_sess.run(None, feed)
        assert float(dml_pf.mean()) > 100.0
        np.testing.assert_allclose(dml_pf, cpu_pf, atol=5e-2, rtol=1e-3)


def test_boost_fused_runner_fixed_gpu_iobinding_d2d_and_silence_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from vcclient.device.providers import cuda as cuda_mod

    class _FakeGpuValue:
        def __init__(self, shape: list[int], dtype: type, ptr: int) -> None:
            self.arr = np.zeros(shape, dtype=dtype)
            self._ptr = ptr

        def update_inplace(self, arr: np.ndarray) -> None:
            np.copyto(self.arr, arr)

        def data_ptr(self) -> int:
            return self._ptr

        def numpy(self) -> np.ndarray:
            return self.arr.copy()

    created: list[_FakeGpuValue] = []
    next_ptr = [1000]

    def _fake_alloc(shape: list[int], dtype: type, device_type: str, device_id: int) -> _FakeGpuValue:
        assert device_type == "cuda" and device_id == 0
        val = _FakeGpuValue(shape, dtype, next_ptr[0])
        next_ptr[0] += 100
        created.append(val)
        return val

    d2h_calls: list[tuple[int, int, int]] = []
    d2d_calls: list[tuple[int, int, int]] = []

    def _fake_d2h(dst: int, src: int, nbytes: int) -> None:
        import ctypes

        d2h_calls.append((dst, src, nbytes))
        src_ov = next(ov for ov in created if ov.data_ptr() == src)
        ctypes.memmove(dst, src_ov.arr.ctypes.data, nbytes)

    def _fake_d2d(dst: int, src: int, nbytes: int) -> None:
        d2d_calls.append((dst, src, nbytes))
        src_ov = next(ov for ov in created if ov.data_ptr() == src)
        dst_ov = next(ov for ov in created if ov.data_ptr() == dst)
        np.copyto(dst_ov.arr, src_ov.arr)

    fake_io = MagicMock()
    bound_inputs: dict[str, _FakeGpuValue] = {}
    bound_outputs: dict[str, _FakeGpuValue] = {}
    fake_io.bind_ortvalue_input.side_effect = lambda name, val: bound_inputs.__setitem__(name, val)
    fake_io.bind_ortvalue_output.side_effect = lambda name, val: bound_outputs.__setitem__(name, val)

    fake_sess = MagicMock()
    fake_sess.io_binding.return_value = fake_io

    def _fake_run_with_iobinding(io: object) -> None:
        assert io is fake_io
        bound_outputs["next_pitchf"].arr.fill(220.0)
        bound_outputs["audio_out"].arr.fill(0.25)

    fake_sess.run_with_iobinding.side_effect = _fake_run_with_iobinding

    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_shape_and_type", _fake_alloc)
    monkeypatch.setattr(cuda_mod, "get_cudart_memcpy_d2h", lambda: _fake_d2h)
    monkeypatch.setattr(cuda_mod, "get_cudart_memcpy_d2d", lambda: _fake_d2d)

    runner = rvc_boost.BoostFusedRunner(
        session=fake_sess,
        providers_list=["NvTensorRTRTXExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{}, {}],
        cache_path=Path("dummy.onnx"),
        convert_size=32,
        enc_frames=8,
        up_frames=6,
        out_samples=16,
        is_f0=True,
        cuda_graph_enabled=False,
        fixed_gpu_iobinding=True,
        device_index=0,
    )
    assert runner._fixed_gpu_iobinding is True
    assert runner._io_bindings[0] is runner._io_bindings[1]
    assert set(bound_inputs) == {"audio", "p_len", "prev_pitchf", "pitch_scale"}
    assert set(bound_outputs) == {"audio_out", "next_pitchf"}

    audio = np.ones((32,), dtype=np.float32) * 0.1
    runner.run(audio, pitch_shift=0)
    pf_prev, pf_next = bound_inputs["prev_pitchf"], bound_outputs["next_pitchf"]
    assert d2d_calls == [(pf_prev.data_ptr(), pf_next.data_ptr(), 6 * 4)]
    assert np.all(pf_prev.arr == 220.0)
    assert len(d2h_calls) == 2

    # Advance silence on both slot=1 and slot=0: fixed GPU mode must always update pf_prev (_gpu_pitchf[0]).
    runner.advance_pitch_history_silence(2)
    assert np.array_equal(pf_prev.arr, np.array([[220.0, 220.0, 220.0, 220.0, 0.0, 0.0]], dtype=np.float32))
    runner.advance_pitch_history_silence(2)
    assert np.array_equal(pf_prev.arr, np.array([[220.0, 220.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    runner.advance_pitch_history_silence(6)
    assert not np.any(pf_prev.arr)


def test_boost_fused_runner_fixed_gpu_iobinding_falls_back_to_host_when_cuda_alloc_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    def _raise_no_cuda(*_args, **_kwargs):
        raise RuntimeError("CUDA allocator unavailable")

    fake_sess = MagicMock()
    fake_sess.io_binding.side_effect = lambda: MagicMock()
    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_shape_and_type", _raise_no_cuda)

    runner = rvc_boost.BoostFusedRunner(
        session=fake_sess,
        providers_list=["NvTensorRTRTXExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{}, {}],
        cache_path=Path("dummy.onnx"),
        convert_size=32,
        enc_frames=8,
        up_frames=6,
        out_samples=16,
        is_f0=True,
        cuda_graph_enabled=False,
        fixed_gpu_iobinding=True,
        device_index=0,
    )
    assert runner._fixed_gpu_iobinding is False
    assert runner._ov_out is not None
    assert runner._ov_pitchf is not None


def test_try_build_boost_fused_runner_trt_rtx_sets_fp16_and_checks_provider(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    seen_keys: list[dict[str, object]] = []
    fake_cache = tmp_path / "trt_fused.onnx"
    fake_cache.write_bytes(b"placeholder")

    def _fake_resolve(key_payload, _builder_fn, **_kwargs):
        seen_keys.append(dict(key_payload))
        return fake_cache

    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["CPUExecutionProvider"]
    fake_out = MagicMock()
    fake_out.shape = [5600]
    fake_sess.get_outputs.return_value = [fake_out]

    trt_dev = DeviceConfig(
        id=1,
        canonical_id="tensorrt_rtx:0",
        provider="tensorrt_rtx",
        device_index=0,
        device_type="GPU",
        name="[TensorRT-RTX] Mock GPU",
    )
    monkeypatch.setattr(rvc_boost, "resolve_or_build_cached_onnx", _fake_resolve)
    monkeypatch.setattr(
        DeviceConfig, "create_session", lambda *_args, **_kwargs: (fake_sess, ["NvTensorRTRTXExecutionProvider"], [{}])
    )

    runner = rvc_boost.try_build_boost_fused_runner(
        device=trt_dev,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=None,
        pitch_estimator_type=None,
        rvc_path=synthetic_rvc_modules.rvc_nof0_768,
        is_f0=False,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        sample_rate=40000,
        trim_plan=calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0),
        formant_shift=0.0,
    )
    assert runner is None
    assert len(seen_keys) == 1
    assert seen_keys[0]["fp16"] is True
    assert "fcpe_fp16" not in seen_keys[0]
    assert seen_keys[0]["cpu_emb_q8"] is None
    assert seen_keys[0]["cuda_cg"] is False


def _build_stft_test_model(*, window_source: str, onesided: int = 1, n_fft: int = 64, hop: int = 16) -> onnx.ModelProto:
    from onnx import numpy_helper

    hann = np.hanning(n_fft).astype(np.float64)
    inits: list[onnx.TensorProto] = [helper.make_tensor("hop", TensorProto.INT64, [], [hop])]
    nodes: list[onnx.NodeProto] = []
    win_input = "win"
    if window_source == "initializer":
        inits.append(numpy_helper.from_array(hann.astype(np.float32), name="win"))
    elif window_source == "constant_cast":
        nodes.append(
            helper.make_node(
                "Constant",
                [],
                ["win_f64"],
                name="win_const",
                value=numpy_helper.from_array(hann, name="win_f64_t"),
            )
        )
        nodes.append(helper.make_node("Cast", ["win_f64"], ["win"], name="win_cast", to=TensorProto.FLOAT))
    elif window_source == "missing":
        win_input = "runtime_win"
    else:
        raise AssertionError(f"Unexpected window_source: {window_source}")

    inputs = [helper.make_tensor_value_info("sig", TensorProto.FLOAT, [1, "samples"])]
    if window_source == "missing":
        inputs.append(helper.make_tensor_value_info("runtime_win", TensorProto.FLOAT, [n_fft]))

    nodes.append(helper.make_node("STFT", ["sig", "hop", win_input], ["spec"], name="test_stft", onesided=onesided))
    graph = helper.make_graph(
        nodes,
        "stft_rewrite_test",
        inputs,
        [helper.make_tensor_value_info("spec", TensorProto.FLOAT, [1, "frames", n_fft // 2 + 1, 2])],
        initializer=inits,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    return model


@pytest.mark.parametrize("window_source", ["initializer", "constant_cast"])
def test_rewrite_stft_nodes_to_conv1d_matches_ort_stft(window_source: str) -> None:
    model = _build_stft_test_model(window_source=window_source, n_fft=64, hop=16)
    ref_bytes = model.SerializeToString()

    rewritten = rvc_boost.rewrite_stft_nodes_to_conv1d(model.graph)
    assert rewritten == 1
    assert not any(n.op_type == "STFT" for n in model.graph.node)
    onnx.checker.check_model(model)
    if window_source == "constant_cast":
        assert not any(n.op_type in ("Constant", "Cast") for n in model.graph.node)

    rng = np.random.default_rng(19)
    sig = rng.standard_normal((1, 320), dtype=np.float32)
    ref_out = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, {"sig": sig})[0]
    new_out = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"sig": sig}
    )[0]
    assert new_out.shape == ref_out.shape
    np.testing.assert_allclose(new_out, ref_out, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize(
    ("window_source", "onesided", "match"),
    [
        ("missing", 1, "unresolvable window"),
        ("initializer", 0, "onesided=0"),
    ],
)
def test_rewrite_stft_nodes_to_conv1d_rejects_unsupported_nodes(
    window_source: str,
    onesided: int,
    match: str,
) -> None:
    model = _build_stft_test_model(window_source=window_source, onesided=onesided)
    with pytest.raises(ValueError, match=match):
        rvc_boost.rewrite_stft_nodes_to_conv1d(model.graph)


def _build_stft_pitch_onnx(path: Path, *, estimator_type: str) -> Path:
    """Build a minimal RMVPE/FCPE-compatible pitch estimator containing an `STFT` node."""
    from onnx import numpy_helper

    n_fft = 64
    hop = 160
    hann = np.hanning(n_fft).astype(np.float64)
    inits = [
        helper.make_tensor("hop", TensorProto.INT64, [], [hop]),
        helper.make_tensor("f0_base", TensorProto.FLOAT, [], [200.0]),
        helper.make_tensor("f0_scale", TensorProto.FLOAT, [], [400.0]),
    ]
    if estimator_type == "rmvpe":
        in_info = [
            helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"]),
            helper.make_tensor_value_info("threshold", TensorProto.FLOAT, [1]),
        ]
        out_info = [helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "frames"])]
        sig_in = "waveform"
        out_name = "pitchf"
        tail_nodes = [
            helper.make_node("ReduceMean", ["mag"], ["frame_e"], name="rm_mag", axes=[2], keepdims=0),
            helper.make_node("Mul", ["frame_e", "f0_scale"], ["scaled"], name="mul_s"),
            helper.make_node("Add", ["scaled", "f0_base"], [out_name], name="add_b"),
        ]
    else:
        in_info = [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples", 1])]
        out_info = [helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames", 1])]
        sig_in = "audio_2d"
        out_name = "f0_hz"
        inits.append(helper.make_tensor("shape_2d", TensorProto.INT64, [2], [1, -1]))
        tail_nodes = [
            helper.make_node("ReduceMean", ["mag"], ["frame_e"], name="rm_mag", axes=[2], keepdims=1),
            helper.make_node("Mul", ["frame_e", "f0_scale"], ["scaled"], name="mul_s"),
            helper.make_node("Add", ["scaled", "f0_base"], [out_name], name="add_b"),
        ]

    nodes: list[onnx.NodeProto] = []
    if estimator_type == "fcpe":
        nodes.append(helper.make_node("Reshape", ["audio", "shape_2d"], ["audio_2d"], name="in_2d"))
    nodes.extend(
        [
            helper.make_node(
                "Constant",
                [],
                ["win_f64"],
                name="win_const",
                value=numpy_helper.from_array(hann, name="win_f64_t"),
            ),
            helper.make_node("Cast", ["win_f64"], ["win_f32"], name="win_cast", to=TensorProto.FLOAT),
            helper.make_node("STFT", [sig_in, "hop", "win_f32"], ["spec"], name="pitch_stft", onesided=1),
            helper.make_node("Abs", ["spec"], ["spec_abs"], name="spec_abs_n"),
            helper.make_node("ReduceMean", ["spec_abs"], ["mag"], name="rm_ri", axes=[3], keepdims=0),
            *tail_nodes,
        ]
    )
    graph = helper.make_graph(nodes, f"stft_{estimator_type}", in_info, out_info, initializer=inits)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize("pitch_estimator_type", ["fcpe", "rmvpe"])
def test_cpu_pitch_session_rewrites_only_fcpe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pitch_estimator_type: str
) -> None:
    from vcclient.device.providers import cpu

    monkeypatch.setattr(cpu, "CpuOnnxCacheDir", tmp_path / "cpu")
    device = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU")
    pitch_path = _build_stft_pitch_onnx(tmp_path / "pitch.onnx", estimator_type=pitch_estimator_type)
    optimized_path = tmp_path / "optimized.onnx"
    options = ort.SessionOptions()
    options.optimized_model_filepath = str(optimized_path)
    session, providers, _ = device.create_session(pitch_path, patch_type=pitch_estimator_type, so=options)

    expected_rewrite = pitch_estimator_type == "fcpe"
    assert providers == ["CPUExecutionProvider"]
    has_stft = any(node.op_type == "STFT" for node in onnx.load(optimized_path).graph.node)
    assert has_stft == (not expected_rewrite)
    assert len(list((tmp_path / "cpu" / "fcpe").glob("*.onnx"))) == int(expected_rewrite)
    assert any(node.op_type == "STFT" for node in onnx.load(pitch_path).graph.node)

    audio = np.random.default_rng(19).standard_normal((1, 4960), dtype=np.float32)
    inputs = (
        {"audio": audio[:, :, None]}
        if expected_rewrite
        else {"waveform": audio, "threshold": np.array([0.3], dtype=np.float32)}
    )
    reference, _, _ = device.create_session(pitch_path)
    np.testing.assert_allclose(session.run(None, inputs)[0], reference.run(None, inputs)[0], rtol=1e-5, atol=2e-4)


@pytest.mark.parametrize("pitch_estimator_type", ["fcpe", "rmvpe"])
def test_cpu_boost_rewrites_only_fcpe(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pitch_estimator_type: PitchEstimatorType,
) -> None:
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    boost_cache = tmp_path / "boost"
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", boost_cache)
    pitch_path = _build_stft_pitch_onnx(tmp_path / "pitch.onnx", estimator_type=pitch_estimator_type)
    rvc_path = _build_structured_rvc_for_boost(tmp_path / "rvc.onnx", is_f0=True, emb_channels=768)
    device = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU")
    runner = rvc_boost.try_build_boost_fused_runner(
        device=device,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type=pitch_estimator_type,
        rvc_path=rvc_path,
        is_f0=True,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.4,
        sample_rate=40000,
        trim_plan=calculate_rvc_trim_plan(0.08, 0.4, max_formant_shift=0.0),
        formant_shift=0.0,
    )
    assert runner is not None
    assert runner.onnx_session.get_providers() == ["CPUExecutionProvider"]
    (fused_path,) = boost_cache.glob("*.onnx")
    pitch_nodes = [node for node in onnx.load(fused_path).graph.node if "pitch_stft" in node.name]
    assert any(node.op_type == ("Conv" if pitch_estimator_type == "fcpe" else "STFT") for node in pitch_nodes)
    assert np.isfinite(runner.run(np.full(8480, 0.2, dtype=np.float32), pitch_shift=0)).all()


@pytest.mark.parametrize(
    ("is_f0", "pitch_estimator_type"),
    [
        (True, "rmvpe"),
        (True, "fcpe"),
        (False, None),
    ],
)
def test_boost_fused_cuda_graph_patch_bakes_plen_and_rewrites_stft(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    is_f0: bool,
    pitch_estimator_type: str | None,
) -> None:
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    rvc_path = _build_structured_rvc_for_boost(
        tmp_path / f"cg_rvc_{'f0' if is_f0 else 'nof0'}.onnx", is_f0=is_f0, emb_channels=768
    )
    pitch_path = (
        _build_stft_pitch_onnx(tmp_path / f"cg_{pitch_estimator_type}.onnx", estimator_type=pitch_estimator_type)
        if is_f0 and pitch_estimator_type is not None
        else None
    )
    trim_plan = calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0)
    stock_out = tmp_path / "fused_stock.onnx"
    cg_out = tmp_path / "fused_cg.onnx"

    up_s, samples_s = rvc_boost._build_boost_fused_file(
        stock_out,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type=pitch_estimator_type,
        rvc_path=rvc_path,
        is_f0=is_f0,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=False,
    )
    up_c, samples_c = rvc_boost._build_boost_fused_file(
        cg_out,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type=pitch_estimator_type,
        rvc_path=rvc_path,
        is_f0=is_f0,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=True,
    )
    assert (up_c, samples_c) == (up_s, samples_s)
    onnx.checker.check_model(str(cg_out))
    cg_model = onnx.load(str(cg_out))
    assert "p_len" not in [inp.name for inp in cg_model.graph.input]
    assert not any(n.op_type == "STFT" for n in cg_model.graph.node)

    rng = np.random.default_rng(101)
    audio = rng.uniform(-0.2, 0.2, (1, 8480)).astype(np.float32)
    stock_feed: dict[str, np.ndarray] = {"audio": audio, "p_len": np.array([trim_plan.enc_frames], dtype=np.int64)}
    cg_feed: dict[str, np.ndarray] = {"audio": audio}
    if is_f0:
        pf = np.zeros((1, up_c), dtype=np.float32)
        ps = np.array([1.0], dtype=np.float32)
        stock_feed["prev_pitchf"] = pf
        stock_feed["pitch_scale"] = ps
        cg_feed["prev_pitchf"] = pf
        cg_feed["pitch_scale"] = ps

    stock_res = ort.InferenceSession(str(stock_out), providers=["CPUExecutionProvider"]).run(None, stock_feed)
    cg_res = ort.InferenceSession(str(cg_out), providers=["CPUExecutionProvider"]).run(None, cg_feed)
    for actual, expected in zip(cg_res, stock_res):
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-4)


@pytest.mark.skipif(
    "CUDAExecutionProvider" not in ort.get_available_providers(),
    reason="CUDAExecutionProvider not available in current ONNX Runtime environment",
)
@pytest.mark.parametrize(
    ("is_f0", "pitch_estimator_type"),
    [(True, "rmvpe"), (True, "fcpe"), (False, None)],
    ids=["f0_rmvpe_stft", "f0_fcpe_if_stft", "nof0"],
)
def test_boost_fused_cuda_graph_end_to_end_pipeline_and_zero_alloc(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_f0: bool,
    pitch_estimator_type: str | None,
) -> None:
    import tracemalloc

    from vcclient.device import reload_device_catalog
    from vcclient.voice_changer.module_manager import module_manager as mm_mod

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "cuda_cg_cache")
    if is_f0 and pitch_estimator_type == "rmvpe":
        stft_rmvpe = _build_stft_pitch_onnx(tmp_path / "rmvpe_stft.onnx", estimator_type="rmvpe")
        patched_modules = [
            m.model_copy(update={"save_to": stft_rmvpe}) if m.id == "rmvpe_20231006.onnx" else m
            for m in mm_mod.REGISTERED_MODULES
        ]
        monkeypatch.setattr(mm_mod, "REGISTERED_MODULES", patched_modules)
        monkeypatch.setattr(mm_mod, "_status_initialized", False)
    elif is_f0 and pitch_estimator_type == "fcpe":
        fcpe_stft = _build_fcpe_conformer_if_stft_onnx(tmp_path / "fcpe_if_stft.onnx")
        patched_modules = [
            m.model_copy(update={"save_to": fcpe_stft}) if m.id == "fcpe.onnx" else m for m in mm_mod.REGISTERED_MODULES
        ]
        monkeypatch.setattr(mm_mod, "REGISTERED_MODULES", patched_modules)
        monkeypatch.setattr(mm_mod, "_status_initialized", False)

    catalog = reload_device_catalog()
    cuda_dev = next((d for d in catalog if d.provider == "cuda"), None)
    if cuda_dev is None:
        pytest.skip("No CUDA device detected in device catalog")

    pitch_name = pitch_estimator_type or "rmvpe"
    rvc_path = _build_structured_rvc_for_boost(
        tmp_path / f"cuda_rvc_{'f0' if is_f0 else 'nof0'}.onnx", is_f0=is_f0, emb_channels=768
    )
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="cuda_cg_eq",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC" if is_f0 else "onnxRVCNono",
        model_file=rvc_path,
        is_f0=is_f0,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        pitch_estimator=pitch_name,
        index_ratio=0.0,
        formant_shift=0.0,
    )
    cpu_snap = [
        SessionSnapshot(
            model_id="cuda_cg_eq",
            chunk_sec=0.08,
            extra_frame_sec=0.40,
            boost_mode=True,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.0,
            formant_shift=0.0,
            pitch_estimator=pitch_name,
        )
    ]
    cuda_snap = [cpu_snap[0].model_copy()]

    cpu_pipe = RVCPipeline(slot, device=0, extra_frame_sec=0.40, snapshot_getter=lambda: cpu_snap[0])
    cuda_pipe = RVCPipeline(slot, device=cuda_dev.id, extra_frame_sec=0.40, snapshot_getter=lambda: cuda_snap[0])

    assert cuda_pipe._boost_fused_runner is not None
    assert cuda_pipe._boost_fused_runner.cuda_graph_enabled is True
    assert "CUDAExecutionProvider" in cuda_pipe.get_pipeline_info().inferencer_info.onnx_providers
    fused_model = onnx.load(str(cuda_pipe._boost_fused_runner.cache_path))
    assert any(init.data_type == TensorProto.FLOAT16 for init in fused_model.graph.initializer)
    if pitch_estimator_type == "fcpe":
        assert not any(n.op_type == "If" for n in fused_model.graph.node)
        assert not any(n.op_type == "STFT" for n in fused_model.graph.node)
        assert "f0_w_net__fp16" in {init.name for init in fused_model.graph.initializer}

    rng = np.random.default_rng(77)
    active = [rng.uniform(0.05, 0.3, 1280).astype(np.float32) for _ in range(6)]
    silent = [np.zeros(1280, dtype=np.float32) for _ in range(3)]
    resumed = [rng.uniform(0.05, 0.3, 1280).astype(np.float32) for _ in range(3)]

    for idx, ch in enumerate(active + silent + resumed):
        if idx == 3:
            cpu_snap[0] = cpu_snap[0].model_copy(update={"pitch_shift": 5})
            cuda_snap[0] = cuda_snap[0].model_copy(update={"pitch_shift": 5})
        cpu_out = cpu_pipe.run(ch, real_crossfade_sec=0.03)
        cuda_out = cuda_pipe.run(ch, real_crossfade_sec=0.03)
        assert cuda_out.shape == cpu_out.shape
        assert np.all(np.isfinite(cuda_out))
        np.testing.assert_allclose(cuda_out, cpu_out, atol=5e-4, rtol=5e-4)

    cuda_pipe.reset_buffers()
    assert cuda_pipe.pitchf_buffer is None or not np.any(cuda_pipe.pitchf_buffer)

    # Steady-state zero-alloc check after graph capture warmup (both ping-pong graph IDs).
    steady_chunk = rng.uniform(0.05, 0.3, 1280).astype(np.float32)
    for _ in range(4):
        cuda_pipe.run(steady_chunk, real_crossfade_sec=0.03)
    tracemalloc.start()
    try:
        for _ in range(6):
            cuda_pipe.run(steady_chunk, real_crossfade_sec=0.03)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2048, f"Expected CUDA Graph steady-state peak < 2048 B, got {peak} B"


@pytest.mark.skipif(
    "CUDAExecutionProvider" not in ort.get_available_providers(),
    reason="CUDAExecutionProvider not available for TensorRT-RTX fixed GPU IOBinding",
)
@pytest.mark.parametrize(
    ("is_f0", "pitch_estimator_type"),
    [(True, "rmvpe"), (True, "fcpe"), (False, None)],
    ids=["f0_rmvpe", "f0_fcpe_if_stft", "nof0"],
)
def test_boost_fused_tensorrt_rtx_end_to_end_and_zero_alloc(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_f0: bool,
    pitch_estimator_type: str | None,
) -> None:
    import gc
    import tracemalloc

    from vcclient.device import is_tensorrt_rtx_available, reload_device_catalog
    from vcclient.device.providers.tensorrt_rtx import TENSORRT_RTX_EP_NAME
    from vcclient.voice_changer.module_manager import module_manager as mm_mod

    if not is_tensorrt_rtx_available():
        pytest.skip("TensorRT-RTX EP device not available")

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "trt_fused_cache")
    monkeypatch.setattr("vcclient.device.providers.tensorrt_rtx.TensorrtRtxCacheDir", tmp_path / "trt_rt_cache")
    if is_f0 and pitch_estimator_type == "fcpe":
        fcpe_stft = _build_fcpe_conformer_if_stft_onnx(tmp_path / "trt_fcpe_if_stft.onnx")
        patched_modules = [
            m.model_copy(update={"save_to": fcpe_stft}) if m.id == "fcpe.onnx" else m for m in mm_mod.REGISTERED_MODULES
        ]
        monkeypatch.setattr(mm_mod, "REGISTERED_MODULES", patched_modules)
        monkeypatch.setattr(mm_mod, "_status_initialized", False)

    catalog = reload_device_catalog()
    trt_dev = next((d for d in catalog if d.provider == "tensorrt_rtx"), None)
    if trt_dev is None:
        pytest.skip("No TensorRT-RTX device detected in device catalog")

    pitch_name = pitch_estimator_type or "rmvpe"
    rvc_path = _build_structured_rvc_for_boost(
        tmp_path / f"trt_rvc_{'f0' if is_f0 else 'nof0'}.onnx", is_f0=is_f0, emb_channels=768
    )
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="trt_fused_e2e",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC" if is_f0 else "onnxRVCNono",
        model_file=rvc_path,
        is_f0=is_f0,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        pitch_estimator=pitch_name,
        index_ratio=0.0,
        formant_shift=0.0,
    )
    snap = [
        SessionSnapshot(
            model_id="trt_fused_e2e",
            chunk_sec=0.08,
            extra_frame_sec=0.40,
            boost_mode=True,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.0,
            formant_shift=0.0,
            pitch_estimator=pitch_name,
        )
    ]
    pipe = RVCPipeline(slot, device=trt_dev.id, extra_frame_sec=0.40, snapshot_getter=lambda: snap[0])
    assert pipe._boost_fused_runner is not None
    assert pipe._boost_fused_runner._fixed_gpu_iobinding is True
    assert len(pipe.get_onnx_sessions()) == 1
    assert TENSORRT_RTX_EP_NAME in pipe.get_pipeline_info().inferencer_info.onnx_providers
    if pitch_estimator_type == "fcpe":
        fused_model = onnx.load(str(pipe._boost_fused_runner.cache_path))
        assert not any(n.op_type == "If" for n in fused_model.graph.node)
        assert "f0_w_net__fp16" in {init.name for init in fused_model.graph.initializer}

    rng = np.random.default_rng(88)
    active = [rng.uniform(0.05, 0.3, 1280).astype(np.float32) for _ in range(5)]
    silent = [np.zeros(1280, dtype=np.float32) for _ in range(3)]
    resumed = [rng.uniform(0.05, 0.3, 1280).astype(np.float32) for _ in range(3)]

    for idx, ch in enumerate(active + silent + resumed):
        if idx == 2:
            snap[0] = snap[0].model_copy(update={"pitch_shift": 5})
        out = pipe.run(ch, real_crossfade_sec=0.03)
        assert np.all(np.isfinite(out))

    pipe.reset_buffers()
    assert pipe.pitchf_buffer is None or not np.any(pipe.pitchf_buffer)

    steady_chunk = rng.uniform(0.05, 0.3, 1280).astype(np.float32)
    for _ in range(4):
        pipe.run(steady_chunk, real_crossfade_sec=0.03)

    gc.disable()
    tracemalloc.start()
    try:
        for _ in range(6):
            pipe.run(steady_chunk, real_crossfade_sec=0.03)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.enable()
    assert peak < 4096, f"Expected TRT-RTX Boost fused steady-state peak < 4096 B, got {peak} B"


@pytest.mark.parametrize(
    ("is_f0", "pitch_estimator_type"),
    [
        (True, "rmvpe"),
        (True, "fcpe"),
        (False, None),
    ],
)
def test_boost_fused_bake_p_len_without_stft_rewrite(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    is_f0: bool,
    pitch_estimator_type: str | None,
) -> None:
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    rvc_path = _build_structured_rvc_for_boost(
        tmp_path / f"bake_rvc_{'f0' if is_f0 else 'nof0'}.onnx", is_f0=is_f0, emb_channels=768
    )
    pitch_path = (
        _build_stft_pitch_onnx(tmp_path / f"bake_{pitch_estimator_type}.onnx", estimator_type=pitch_estimator_type)
        if is_f0 and pitch_estimator_type is not None
        else None
    )
    trim_plan = calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0)
    stock_out = tmp_path / "fused_stock_bake.onnx"
    baked_out = tmp_path / "fused_baked_only.onnx"

    up_s, samples_s = rvc_boost._build_boost_fused_file(
        stock_out,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type=pitch_estimator_type,
        rvc_path=rvc_path,
        is_f0=is_f0,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=False,
        bake_p_len=False,
    )
    up_b, samples_b = rvc_boost._build_boost_fused_file(
        baked_out,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type=pitch_estimator_type,
        rvc_path=rvc_path,
        is_f0=is_f0,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=False,
        bake_p_len=True,
    )
    assert (up_b, samples_b) == (up_s, samples_s)
    onnx.checker.check_model(str(baked_out))
    baked_model = onnx.load(str(baked_out))
    assert "p_len" not in [inp.name for inp in baked_model.graph.input]
    assert "rvc_p_len" in [init.name for init in baked_model.graph.initializer]
    if is_f0:
        assert any(n.op_type == "STFT" for n in baked_model.graph.node)

    rng = np.random.default_rng(109)
    audio = rng.uniform(-0.2, 0.2, (1, 8480)).astype(np.float32)
    stock_feed: dict[str, np.ndarray] = {"audio": audio, "p_len": np.array([trim_plan.enc_frames], dtype=np.int64)}
    baked_feed: dict[str, np.ndarray] = {"audio": audio}
    if is_f0:
        pf = np.zeros((1, up_b), dtype=np.float32)
        ps = np.array([1.0], dtype=np.float32)
        stock_feed["prev_pitchf"] = pf
        stock_feed["pitch_scale"] = ps
        baked_feed["prev_pitchf"] = pf
        baked_feed["pitch_scale"] = ps

    stock_res = ort.InferenceSession(str(stock_out), providers=["CPUExecutionProvider"]).run(None, stock_feed)
    baked_res = ort.InferenceSession(str(baked_out), providers=["CPUExecutionProvider"]).run(None, baked_feed)
    for actual, expected in zip(baked_res, stock_res):
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-4)


def _build_fcpe_conformer_if_stft_onnx(path: Path) -> Path:
    """Build a minimal FCPE-compatible graph with reflect-pad `/model/If`, `STFT`, and Conformer prefixes."""
    from onnx import numpy_helper

    n_fft = 64
    freq_bins = n_fft // 2 + 1
    hop = 160
    rng = np.random.default_rng(29)
    hann = np.hanning(n_fft).astype(np.float64)
    w_in = rng.standard_normal((4, freq_bins, 3), dtype=np.float32) * 0.05
    w_net = rng.standard_normal((4, 4), dtype=np.float32) * 0.05
    w_out = rng.standard_normal((4, 4), dtype=np.float32) * 0.05
    w_dec = rng.standard_normal((4, 1), dtype=np.float32) * 0.05

    then_graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["sq_ax"],
                name="/model/Constant_14",
                value=numpy_helper.from_array(np.array([1], dtype=np.int64), name="sq_ax_t"),
            ),
            helper.make_node("Squeeze", ["padded", "sq_ax"], ["then_out"], name="/model/Squeeze_1"),
        ],
        "then_branch",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, None)],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Identity", ["padded"], ["else_out"], name="/model/Identity")],
        "else_branch",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, None)],
    )
    nodes = [
        helper.make_node("Reshape", ["audio", "shape_2d"], ["audio_2d"], name="/model/Reshape_in"),
        helper.make_node("Unsqueeze", ["audio_2d", "ax1"], ["unsq"], name="/model/Unsqueeze"),
        helper.make_node("Pad", ["unsq", "pads"], ["padded"], name="/model/Pad", mode="reflect"),
        helper.make_node("Shape", ["padded"], ["shp"], name="/model/Shape"),
        helper.make_node("Gather", ["shp", "ax1"], ["dim1"], name="/model/Gather"),
        helper.make_node("Equal", ["dim1", "one"], ["cond"], name="/model/Equal"),
        helper.make_node(
            "If",
            ["cond"],
            ["sig_2d"],
            name="/model/If",
            then_branch=then_graph,
            else_branch=else_graph,
        ),
        helper.make_node(
            "Constant",
            [],
            ["win_f64"],
            name="/model/win_const",
            value=numpy_helper.from_array(hann, name="win_f64_t"),
        ),
        helper.make_node("Cast", ["win_f64"], ["win_f32"], name="/model/win_cast", to=TensorProto.FLOAT),
        helper.make_node("STFT", ["sig_2d", "hop", "win_f32"], ["spec"], name="/model/pitch_stft", onesided=1),
        helper.make_node("Abs", ["spec"], ["spec_abs"], name="/model/spec_abs"),
        helper.make_node("ReduceMean", ["spec_abs"], ["mag"], name="/model/rm_ri", axes=[3], keepdims=0),
        helper.make_node("Transpose", ["mag"], ["mag_cft"], name="/model/mel_t", perm=[0, 2, 1]),
        helper.make_node(
            "Conv",
            ["mag_cft", "w_in"],
            ["in_h"],
            name="/model/input_stack/0/Conv",
            kernel_shape=[3],
            pads=[1, 1],
        ),
        helper.make_node("Transpose", ["in_h"], ["in_t"], name="/model/net/Transpose", perm=[0, 2, 1]),
        helper.make_node("MatMul", ["in_t", "w_net"], ["net_h"], name="/model/net/layers.0/MatMul"),
        helper.make_node("MatMul", ["net_h", "w_out"], ["logits"], name="/model/output_proj/MatMul"),
        helper.make_node("MatMul", ["logits", "w_dec"], ["f0_raw"], name="/model/Mul_decode"),
        helper.make_node("Abs", ["f0_raw"], ["f0_abs"], name="/model/f0_abs"),
        helper.make_node("Add", ["f0_abs", "f0_base"], ["f0_hz"], name="/model/f0_add"),
    ]
    inits = [
        helper.make_tensor("shape_2d", TensorProto.INT64, [2], [1, -1]),
        helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("one", TensorProto.INT64, [1], [1]),
        helper.make_tensor("pads", TensorProto.INT64, [6], [0, 0, n_fft // 2, 0, 0, n_fft // 2]),
        helper.make_tensor("hop", TensorProto.INT64, [], [hop]),
        helper.make_tensor("f0_base", TensorProto.FLOAT, [], [200.0]),
        numpy_helper.from_array(w_in, name="w_in"),
        numpy_helper.from_array(w_net, name="w_net"),
        numpy_helper.from_array(w_out, name="w_out"),
        numpy_helper.from_array(w_dec, name="w_dec"),
    ]
    graph = helper.make_graph(
        nodes,
        "fcpe_conformer_if_stft",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples", 1])],
        [helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames", 1])],
        initializer=inits,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize("apply_cuda_graph_patch", [False, True], ids=["stock_stft", "conv1d_stft"])
def test_boost_fused_fcpe_fp16_folds_if_and_converts_backbone_only(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    apply_cuda_graph_patch: bool,
) -> None:
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    rvc_path = _build_structured_rvc_for_boost(tmp_path / "fcpe_fp16_rvc.onnx", is_f0=True, emb_channels=768)
    pitch_path = _build_fcpe_conformer_if_stft_onnx(tmp_path / "fcpe_if_stft.onnx")
    trim_plan = calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0)
    fp32_out = tmp_path / "fcpe_fused_fp32.onnx"
    fp16_out = tmp_path / "fcpe_fused_fp16.onnx"

    up32, samples32 = rvc_boost._build_boost_fused_file(
        fp32_out,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type="fcpe",
        rvc_path=rvc_path,
        is_f0=True,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=apply_cuda_graph_patch,
        apply_fp16_patch=False,
    )
    up16, samples16 = rvc_boost._build_boost_fused_file(
        fp16_out,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type="fcpe",
        rvc_path=rvc_path,
        is_f0=True,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=apply_cuda_graph_patch,
        apply_fp16_patch=True,
    )
    assert (up16, samples16) == (up32, samples32)
    onnx.checker.check_model(str(fp16_out))
    model16 = onnx.load(str(fp16_out))
    assert not any(n.op_type == "If" for n in model16.graph.node)
    if apply_cuda_graph_patch:
        assert not any(n.op_type == "STFT" for n in model16.graph.node)
    else:
        assert any(n.op_type == "STFT" for n in model16.graph.node)

    init_dtypes = {init.name: int(init.data_type) for init in model16.graph.initializer}
    assert init_dtypes["f0_w_in__fp16"] == TensorProto.FLOAT16
    assert init_dtypes["f0_w_net__fp16"] == TensorProto.FLOAT16
    assert init_dtypes["f0_w_out__fp16"] == TensorProto.FLOAT16
    assert init_dtypes["f0_w_dec"] == TensorProto.FLOAT
    assert "f0_w_dec__fp16" not in init_dtypes

    rng = np.random.default_rng(131)
    audio = rng.uniform(-0.2, 0.2, (1, 8480)).astype(np.float32)
    feed: dict[str, np.ndarray] = {
        "audio": audio,
        "prev_pitchf": np.zeros((1, up16), dtype=np.float32),
        "pitch_scale": np.array([1.0], dtype=np.float32),
    }
    if not apply_cuda_graph_patch:
        feed["p_len"] = np.array([trim_plan.enc_frames], dtype=np.int64)

    ref_res = ort.InferenceSession(str(fp32_out), providers=["CPUExecutionProvider"]).run(None, feed)
    fp16_res = ort.InferenceSession(str(fp16_out), providers=["CPUExecutionProvider"]).run(None, feed)
    for actual, expected in zip(fp16_res, ref_res):
        np.testing.assert_allclose(actual, expected, atol=1e-2, rtol=1e-2)


def test_fold_fcpe_squeeze_if_folds_reflect_pad_guard_and_matches_ort() -> None:
    from onnx import numpy_helper

    then_graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["sq_ax"],
                name="/model/Constant_14",
                value=numpy_helper.from_array(np.array([1], dtype=np.int64), name="sq_ax_t"),
            ),
            helper.make_node("Squeeze", ["padded", "sq_ax"], ["then_out"], name="/model/Squeeze_1"),
        ],
        "then_branch",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, None)],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Identity", ["padded"], ["else_out"], name="/model/Identity")],
        "else_branch",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, None)],
    )
    graph = helper.make_graph(
        [
            helper.make_node("Unsqueeze", ["x", "ax1"], ["unsq"], name="/model/Unsqueeze"),
            helper.make_node("Pad", ["unsq", "pads"], ["padded"], name="/model/Pad", mode="reflect"),
            helper.make_node("Shape", ["padded"], ["shp"], name="/model/Shape"),
            helper.make_node("Gather", ["shp", "ax1"], ["dim1"], name="/model/Gather"),
            helper.make_node("Equal", ["dim1", "one"], ["cond"], name="/model/Equal"),
            helper.make_node(
                "If",
                ["cond"],
                ["y"],
                name="/model/If",
                then_branch=then_graph,
                else_branch=else_graph,
            ),
        ],
        "fcpe_if_fold_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "samples"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, None])],
        initializer=[
            helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
            helper.make_tensor("one", TensorProto.INT64, [1], [1]),
            helper.make_tensor("pads", TensorProto.INT64, [6], [0, 0, 2, 0, 0, 2]),
        ],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    ref_bytes = model.SerializeToString()

    folded = rvc_boost.fold_fcpe_squeeze_if(model.graph)
    assert folded == 1
    assert not any(n.op_type == "If" for n in model.graph.node)
    assert not any(n.op_type in ("Shape", "Gather", "Equal") for n in model.graph.node)
    onnx.checker.check_model(model)

    x = np.arange(1, 9, dtype=np.float32).reshape(1, 8)
    ref_out = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    new_out = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.array_equal(new_out, ref_out)


@pytest.mark.parametrize(
    ("strides", "pads", "output_padding"),
    [
        ([10], [3, 3], None),
        ([2], [1, 1], None),
        ([4], [2, 2], [1]),
    ],
)
def test_rewrite_1d_conv_transpose_to_2d_matches_ort_and_prunes_3d_weights(
    strides: list[int],
    pads: list[int],
    output_padding: list[int] | None,
) -> None:
    from onnx import numpy_helper

    rng = np.random.default_rng(123)
    weight = rng.standard_normal((8, 4, 6)).astype(np.float32) * 0.2
    bias = rng.standard_normal((4,)).astype(np.float32) * 0.1
    attrs: dict[str, object] = {
        "kernel_shape": [6],
        "strides": strides,
        "pads": pads,
        "dilations": [1],
        "group": 1,
    }
    if output_padding is not None:
        attrs["output_padding"] = output_padding

    graph = helper.make_graph(
        [helper.make_node("ConvTranspose", ["x", "w", "b"], ["y"], name="/dec/ups.0/ConvTranspose", **attrs)],
        "ct1d_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 12])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, None])],
        initializer=[numpy_helper.from_array(weight, name="w"), numpy_helper.from_array(bias, name="b")],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    ref_bytes = model.SerializeToString()

    rewritten = rvc_boost.rewrite_1d_conv_transpose_to_2d(model.graph)
    assert rewritten == 1
    onnx.checker.check_model(model)
    init_map = {init.name: init for init in model.graph.initializer}
    assert "w" not in init_map
    ct_node = next(n for n in model.graph.node if n.op_type == "ConvTranspose")
    assert ct_node.name == "/dec/ups.0/ConvTranspose"
    assert list(init_map[ct_node.input[1]].dims) == [8, 4, 6, 1]

    # Calling again on an already-2D ConvTranspose is a no-op.
    assert rvc_boost.rewrite_1d_conv_transpose_to_2d(model.graph) == 0

    x = rng.standard_normal((1, 8, 12)).astype(np.float32)
    ref_out = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    new_out = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(new_out, ref_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("seq_len", "with_bias", "h0_mode", "with_unused_yh"),
    [
        (1, False, "none", False),
        (8, True, "init", False),
        (32, True, "constant_of_shape_zero", True),
    ],
)
def test_rewrite_static_bigru_to_unrolled_matches_ort_and_respects_fan_limit(
    seq_len: int,
    with_bias: bool,
    h0_mode: str,
    with_unused_yh: bool,
) -> None:
    from onnx import numpy_helper

    rng = np.random.default_rng(42)
    input_size = 16
    hidden_size = 8
    w = (rng.standard_normal((2, 3 * hidden_size, input_size)) * 0.1).astype(np.float32)
    r = (rng.standard_normal((2, 3 * hidden_size, hidden_size)) * 0.1).astype(np.float32)
    inits = [numpy_helper.from_array(w, name="w"), numpy_helper.from_array(r, name="r")]
    gru_inputs = ["x", "w", "r"]
    nodes: list[onnx.NodeProto] = []

    if with_bias:
        b = (rng.standard_normal((2, 6 * hidden_size)) * 0.05).astype(np.float32)
        inits.append(numpy_helper.from_array(b, name="b"))
        gru_inputs.append("b")
    else:
        gru_inputs.append("")

    gru_inputs.append("")  # sequence_lens omitted

    if h0_mode == "init":
        h0 = (rng.standard_normal((2, 1, hidden_size)) * 0.05).astype(np.float32)
        inits.append(numpy_helper.from_array(h0, name="h0"))
        gru_inputs.append("h0")
    elif h0_mode == "constant_of_shape_zero":
        inits.append(numpy_helper.from_array(np.array([2, 1, hidden_size], dtype=np.int64), name="h0_shape"))
        nodes.append(
            helper.make_node(
                "ConstantOfShape",
                ["h0_shape"],
                ["h0"],
                value=helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0]),
            )
        )
        gru_inputs.append("h0")

    gru_outputs = ["y", "yh"] if with_unused_yh else ["y"]
    nodes.append(
        helper.make_node(
            "GRU",
            gru_inputs,
            gru_outputs,
            name="/rmvpe/gru/GRU",
            hidden_size=hidden_size,
            direction="bidirectional",
            linear_before_reset=1,
        )
    )

    graph = helper.make_graph(
        nodes,
        "bigru_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [seq_len, 1, input_size])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [seq_len, 2, 1, hidden_size])],
        initializer=inits,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    ref_bytes = model.SerializeToString()

    rewritten = rvc_boost.rewrite_static_bigru_to_unrolled(model.graph, seq_len=seq_len)
    assert rewritten == 1
    onnx.checker.check_model(model)
    assert not any(n.op_type == "GRU" for n in model.graph.node)
    assert all(len(n.output) <= 8 for n in model.graph.node if n.op_type == "Split")
    assert all(len(n.input) <= 8 for n in model.graph.node if n.op_type == "Concat")
    init_names = {init.name for init in model.graph.initializer}
    assert "w" not in init_names
    assert "r" not in init_names
    assert "b" not in init_names

    x = (rng.standard_normal((seq_len, 1, input_size)) * 0.2).astype(np.float32)
    ref_out = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    new_out = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(new_out, ref_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "case",
    ["forward", "lbr0", "consumed_yh", "nonzero_h0", "seq_too_long"],
)
def test_rewrite_static_bigru_to_unrolled_skips_unsupported_graphs(case: str) -> None:
    from onnx import numpy_helper

    rng = np.random.default_rng(7)
    seq_len = 4
    input_size = 6
    hidden_size = 4
    dirs = 1 if case == "forward" else 2
    w = (rng.standard_normal((dirs, 3 * hidden_size, input_size)) * 0.1).astype(np.float32)
    r = (rng.standard_normal((dirs, 3 * hidden_size, hidden_size)) * 0.1).astype(np.float32)
    inits = [numpy_helper.from_array(w, name="w"), numpy_helper.from_array(r, name="r")]
    gru_inputs = ["x", "w", "r"]
    nodes: list[onnx.NodeProto] = []
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [seq_len, dirs, 1, hidden_size])]
    gru_outputs = ["y"]

    if case == "consumed_yh":
        gru_outputs.append("yh")
        outputs.append(helper.make_tensor_value_info("yh", TensorProto.FLOAT, [dirs, 1, hidden_size]))
    elif case == "nonzero_h0":
        inits.append(numpy_helper.from_array(np.array([dirs, 1, hidden_size], dtype=np.int64), name="h0_shape"))
        nodes.append(
            helper.make_node(
                "ConstantOfShape",
                ["h0_shape"],
                ["h0"],
                value=helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0]),
            )
        )
        gru_inputs.extend(["", "", "h0"])

    nodes.append(
        helper.make_node(
            "GRU",
            gru_inputs,
            gru_outputs,
            name="/rmvpe/gru/GRU",
            hidden_size=hidden_size,
            direction="forward" if case == "forward" else "bidirectional",
            linear_before_reset=0 if case == "lbr0" else 1,
        )
    )
    graph = helper.make_graph(
        nodes,
        "bigru_skip",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [seq_len, 1, input_size])],
        outputs,
        initializer=inits,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    rewritten = rvc_boost.rewrite_static_bigru_to_unrolled(
        model.graph,
        seq_len=seq_len,
        max_seq_len=2 if case == "seq_too_long" else 256,
    )
    assert rewritten == 0
    assert any(n.op_type == "GRU" for n in model.graph.node)


@pytest.mark.parametrize(
    ("dtype", "trans_b", "shared_reshape"),
    [
        (np.float32, 0, False),
        (np.float32, 1, True),
        (np.float16, 0, True),
    ],
)
def test_fuse_embedder_qkv_gemms_matches_ort_and_prunes_duplicates(
    dtype: type[np.floating],
    trans_b: int,
    shared_reshape: bool,
) -> None:
    from onnx import numpy_helper

    rng = np.random.default_rng(17)
    seq_len, dim = 6, 8
    elem_type = TensorProto.FLOAT16 if dtype is np.float16 else TensorProto.FLOAT
    w_shape = (dim, dim)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    if shared_reshape:
        inits.append(numpy_helper.from_array(np.array([seq_len, dim], dtype=np.int64), name="rs_shape"))
        inp_names = []
        for idx, proj in enumerate(("q_proj", "k_proj", "v_proj")):
            r_out = f"x_2d_{idx}"
            nodes.append(helper.make_node("Reshape", ["x_3d", "rs_shape"], [r_out], name=f"rs_{proj}"))
            inp_names.append(r_out)
        graph_in = helper.make_tensor_value_info("x_3d", elem_type, [1, seq_len, dim])
        feed = {"x_3d": (rng.standard_normal((1, seq_len, dim)) * 0.2).astype(dtype)}
    else:
        inp_names = ["x_2d", "x_2d", "x_2d"]
        graph_in = helper.make_tensor_value_info("x_2d", elem_type, [seq_len, dim])
        feed = {"x_2d": (rng.standard_normal((seq_len, dim)) * 0.2).astype(dtype)}

    outputs = []
    for proj, inp_name in zip(("q_proj", "k_proj", "v_proj"), inp_names, strict=True):
        w = (rng.standard_normal(w_shape) * 0.1).astype(dtype)
        b = (rng.standard_normal((dim,)) * 0.05).astype(dtype)
        w_name, b_name, out_name = f"w_{proj}", f"b_{proj}", f"out_{proj}"
        inits.extend([numpy_helper.from_array(w, name=w_name), numpy_helper.from_array(b, name=b_name)])
        nodes.append(
            helper.make_node(
                "Gemm",
                [inp_name, w_name, b_name],
                [out_name],
                name=f"/hubert/encoder/layers.0/attention/{proj}/MatMul/MatMulAddFusion",
                alpha=1.0,
                beta=1.0,
                transA=0,
                transB=trans_b,
            )
        )
        outputs.append(helper.make_tensor_value_info(out_name, elem_type, [seq_len, dim]))

    graph = helper.make_graph(nodes, "emb_qkv_test", [graph_in], outputs, initializer=inits)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    ref_bytes = model.SerializeToString()

    fused = rvc_boost.fuse_embedder_qkv_gemms(model.graph)
    assert fused == 1
    onnx.checker.check_model(model)
    assert sum(1 for n in model.graph.node if n.op_type == "Gemm") == 1
    assert sum(1 for n in model.graph.node if n.op_type == "Split") == 1
    if shared_reshape:
        assert sum(1 for n in model.graph.node if n.op_type == "Reshape") == 1
    init_names = {init.name for init in model.graph.initializer}
    assert not any(name.startswith(("w_", "b_")) for name in init_names)

    ref_outs = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, feed)
    new_outs = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)
    tol = 1e-3 if dtype is np.float16 else 1e-5
    for ref_arr, new_arr in zip(ref_outs, new_outs, strict=True):
        np.testing.assert_allclose(new_arr, ref_arr, atol=tol, rtol=tol)


@pytest.mark.parametrize("case", ["mismatch_input", "mismatch_transb"])
def test_fuse_embedder_qkv_gemms_skips_incompatible_groups(case: str) -> None:
    from onnx import numpy_helper

    rng = np.random.default_rng(19)
    dim = 4
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    inputs = [helper.make_tensor_value_info("x0", TensorProto.FLOAT, [3, dim])]
    if case == "mismatch_input":
        inputs.append(helper.make_tensor_value_info("x1", TensorProto.FLOAT, [3, dim]))
    outputs = []
    for proj in ("q_proj", "k_proj", "v_proj"):
        w_name, b_name, out_name = f"w_{proj}", f"b_{proj}", f"out_{proj}"
        inits.extend(
            [
                numpy_helper.from_array((rng.standard_normal((dim, dim)) * 0.1).astype(np.float32), name=w_name),
                numpy_helper.from_array((rng.standard_normal((dim,)) * 0.05).astype(np.float32), name=b_name),
            ]
        )
        inp = "x1" if (case == "mismatch_input" and proj == "v_proj") else "x0"
        trans_b = 1 if (case == "mismatch_transb" and proj == "k_proj") else 0
        nodes.append(
            helper.make_node(
                "Gemm",
                [inp, w_name, b_name],
                [out_name],
                name=f"/hubert/encoder/layers.0/attention/{proj}/MatMul/MatMulAddFusion",
                transB=trans_b,
            )
        )
        outputs.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [3, dim]))

    graph = helper.make_graph(nodes, "emb_qkv_skip", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    assert rvc_boost.fuse_embedder_qkv_gemms(model.graph) == 0
    assert sum(1 for n in model.graph.node if n.op_type == "Gemm") == 3


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_fuse_rvc_enc_p_qkv_convs_matches_ort_and_prunes_weights(dtype: type[np.floating]) -> None:
    from onnx import numpy_helper

    rng = np.random.default_rng(23)
    c_in, c_out, length = 8, 6, 10
    elem_type = TensorProto.FLOAT16 if dtype is np.float16 else TensorProto.FLOAT
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    outputs = []
    for proj in ("conv_q", "conv_k", "conv_v"):
        w_name, b_name, out_name = f"w_{proj}", f"b_{proj}", f"out_{proj}"
        inits.extend(
            [
                numpy_helper.from_array((rng.standard_normal((c_out, c_in, 1)) * 0.1).astype(dtype), name=w_name),
                numpy_helper.from_array((rng.standard_normal((c_out,)) * 0.05).astype(dtype), name=b_name),
            ]
        )
        nodes.append(
            helper.make_node(
                "Conv",
                ["x", w_name, b_name],
                [out_name],
                name=f"/enc_p/encoder/attn_layers.0/{proj}/Conv",
                kernel_shape=[1],
                strides=[1],
                pads=[0, 0],
                dilations=[1],
                group=1,
            )
        )
        outputs.append(helper.make_tensor_value_info(out_name, elem_type, [1, c_out, length]))

    graph = helper.make_graph(
        nodes,
        "enc_p_qkv_test",
        [helper.make_tensor_value_info("x", elem_type, [1, c_in, length])],
        outputs,
        initializer=inits,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    ref_bytes = model.SerializeToString()

    fused = rvc_boost.fuse_rvc_enc_p_qkv_convs(model.graph)
    assert fused == 1
    onnx.checker.check_model(model)
    assert sum(1 for n in model.graph.node if n.op_type == "Conv") == 1
    assert sum(1 for n in model.graph.node if n.op_type == "Split") == 1
    init_names = {init.name for init in model.graph.initializer}
    assert not any(name.startswith(("w_", "b_")) for name in init_names)

    if dtype is np.float32:
        feed = {"x": (rng.standard_normal((1, c_in, length)) * 0.2).astype(np.float32)}
        ref_outs = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, feed)
        new_outs = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)
        for ref_arr, new_arr in zip(ref_outs, new_outs, strict=True):
            np.testing.assert_allclose(new_arr, ref_arr, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("case", ["kernel3", "mismatch_input"])
def test_fuse_rvc_enc_p_qkv_convs_skips_incompatible_groups(case: str) -> None:
    from onnx import numpy_helper

    rng = np.random.default_rng(29)
    c_in, c_out, length = 4, 4, 6
    k = 3 if case == "kernel3" else 1
    pad = 1 if case == "kernel3" else 0
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    inputs = [helper.make_tensor_value_info("x0", TensorProto.FLOAT, [1, c_in, length])]
    if case == "mismatch_input":
        inputs.append(helper.make_tensor_value_info("x1", TensorProto.FLOAT, [1, c_in, length]))
    outputs = []
    for proj in ("conv_q", "conv_k", "conv_v"):
        w_name, b_name, out_name = f"w_{proj}", f"b_{proj}", f"out_{proj}"
        inits.extend(
            [
                numpy_helper.from_array((rng.standard_normal((c_out, c_in, k)) * 0.1).astype(np.float32), name=w_name),
                numpy_helper.from_array((rng.standard_normal((c_out,)) * 0.05).astype(np.float32), name=b_name),
            ]
        )
        inp = "x1" if (case == "mismatch_input" and proj == "conv_v") else "x0"
        nodes.append(
            helper.make_node(
                "Conv",
                [inp, w_name, b_name],
                [out_name],
                name=f"/enc_p/encoder/attn_layers.0/{proj}/Conv",
                kernel_shape=[k],
                strides=[1],
                pads=[pad, pad],
                dilations=[1],
                group=1,
            )
        )
        outputs.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, c_out, length]))

    graph = helper.make_graph(nodes, "enc_p_qkv_skip", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    assert rvc_boost.fuse_rvc_enc_p_qkv_convs(model.graph) == 0
    assert sum(1 for n in model.graph.node if n.op_type == "Conv") == 3


@pytest.mark.parametrize(
    ("provider", "device_type", "ep_name", "is_f0", "pitch_estimator_type", "expected_rewrite_stft"),
    [
        ("openvino", "GPU", "OpenVINOExecutionProvider", False, None, False),
        ("openvino", "GPU", "OpenVINOExecutionProvider", True, "rmvpe", False),
        ("openvino", "GPU", "OpenVINOExecutionProvider", True, "fcpe", True),
        ("openvino", "CPU", "OpenVINOExecutionProvider", True, "fcpe", False),
        ("openvino", "CPU", "OpenVINOExecutionProvider", True, "rmvpe", False),
        ("directml", "GPU", "DmlExecutionProvider", False, None, False),
        ("directml", "GPU", "DmlExecutionProvider", True, "fcpe", False),
        ("cuda", "GPU", "CUDAExecutionProvider", True, "fcpe", True),
        ("tensorrt_rtx", "GPU", "NvTensorRTRTXExecutionProvider", True, "fcpe", False),
        ("webgpu", "GPU", "WebGpuExecutionProvider", False, None, False),
        ("webgpu", "GPU", "WebGpuExecutionProvider", True, "rmvpe", True),
        ("webgpu", "GPU", "WebGpuExecutionProvider", True, "fcpe", True),
    ],
)
def test_boost_provider_graph_options(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    device_type: str,
    ep_name: str,
    is_f0: bool,
    pitch_estimator_type: str | None,
    expected_rewrite_stft: bool,
) -> None:
    from unittest.mock import MagicMock

    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    if device_type == "CPU":
        monkeypatch.setattr("vcclient.device.providers.openvino_cpu.OpenVinoCacheDir", tmp_path)
    seen_keys: list[dict[str, object]] = []
    fake_cache = tmp_path / f"{provider}_{pitch_estimator_type or 'nof0'}_fused.onnx"
    fake_cache.write_bytes(b"placeholder")

    def _fake_resolve(key_payload, _builder_fn, **_kwargs):
        seen_keys.append(dict(key_payload))
        return fake_cache

    bound_inputs: list[str] = []
    fake_io = MagicMock()
    fake_io.bind_cpu_input.side_effect = lambda name, _arr: bound_inputs.append(name)

    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = [ep_name, "CPUExecutionProvider"]
    fake_out = MagicMock()
    fake_out.shape = [5600]
    fake_sess.get_outputs.return_value = [fake_out]
    fake_pf_in = MagicMock()
    fake_pf_in.name = "prev_pitchf"
    fake_pf_in.shape = [1, 52]
    fake_sess.get_inputs.return_value = [fake_pf_in] if is_f0 else []
    fake_sess.io_binding.return_value = fake_io

    dev = DeviceConfig(
        id=1,
        canonical_id=f"{provider}:0",
        provider=provider,  # type: ignore[arg-type]
        device_index=0,
        device_type=device_type,  # type: ignore[arg-type]
        name=f"[{provider}] Mock GPU",
    )
    monkeypatch.setattr(rvc_boost, "resolve_or_build_cached_onnx", _fake_resolve)
    monkeypatch.setattr(
        DeviceConfig,
        "create_session",
        lambda *_args, **_kwargs: (fake_sess, [ep_name, "CPUExecutionProvider"], [{}, {}]),
    )
    if provider in ("cuda", "webgpu"):
        monkeypatch.setattr(
            rvc_boost,
            "BoostFusedRunner",
            lambda **kwargs: MagicMock(
                _has_p_len_input=not (
                    kwargs["cuda_graph_enabled"] or kwargs["webgpu_graph_enabled"] or kwargs["bake_p_len"]
                ),
                _cuda_graph_enabled=kwargs["cuda_graph_enabled"],
                _webgpu_graph_enabled=kwargs["webgpu_graph_enabled"],
            ),
        )

    rvc_path = synthetic_rvc_modules.rvc_f0_768 if is_f0 else synthetic_rvc_modules.rvc_nof0_768
    pitch_path = (
        (synthetic_rvc_modules.fcpe if pitch_estimator_type == "fcpe" else synthetic_rvc_modules.rmvpe)
        if is_f0
        else None
    )
    runner = rvc_boost.try_build_boost_fused_runner(
        device=dev,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type=pitch_estimator_type,
        rvc_path=rvc_path,
        is_f0=is_f0,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        sample_rate=40000,
        trim_plan=calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0),
        formant_shift=0.0,
    )
    assert runner is not None
    assert len(seen_keys) == 1
    assert seen_keys[0]["fp16"] is (device_type == "GPU")
    assert seen_keys[0]["bake_p_len"] is (provider in ("cuda", "openvino", "directml", "webgpu"))
    assert seen_keys[0]["rewrite_stft"] is expected_rewrite_stft
    assert seen_keys[0]["promote_ct2d"] is (
        device_type == "CPU" or (provider == "openvino" and is_f0 and pitch_estimator_type == "rmvpe")
    )
    assert seen_keys[0]["unroll_bigru"] is (provider == "webgpu" and is_f0 and pitch_estimator_type == "rmvpe")
    assert "fcpe_fp16" not in seen_keys[0]
    assert seen_keys[0]["cpu_emb_q8"] is None
    assert seen_keys[0]["cuda_cg"] is (provider == "cuda")
    assert seen_keys[0]["webgpu_cg"] is (provider == "webgpu")
    assert seen_keys[0]["ov_patch"] == ("resize" if provider == "openvino" and device_type == "GPU" else False)
    assert runner._has_p_len_input is (provider == "tensorrt_rtx")

    if provider == "webgpu":
        assert runner._webgpu_graph_enabled is True
    elif provider == "cuda":
        assert runner._cuda_graph_enabled is True
    elif provider in ("openvino", "directml"):
        runner.run(np.zeros(8480, dtype=np.float32), pitch_shift=0)
        assert "audio" in bound_inputs
        assert "p_len" not in bound_inputs


@pytest.mark.parametrize("provider", ["directml", "openvino"])
def test_boost_fused_intel_arc_directml_and_openvino_end_to_end(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    import gc
    import tracemalloc

    from vcclient.device import reload_device_catalog
    from vcclient.device.providers.openvino import is_openvino_available

    if provider == "directml" and "DmlExecutionProvider" not in ort.get_available_providers():
        pytest.skip("DmlExecutionProvider not available in current ONNX Runtime environment")
    if provider == "openvino" and not is_openvino_available():
        pytest.skip("OpenVINOExecutionProvider not available in current ONNX Runtime environment")

    catalog = reload_device_catalog()
    target_dev = next((d for d in catalog if d.provider == provider and d.device_type == "GPU"), None)
    if target_dev is None:
        pytest.skip(f"No {provider} GPU device detected in device catalog")

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / f"{provider}_boost_cache")
    rvc_path = _build_structured_rvc_for_boost(tmp_path / f"{provider}_rvc_f0.onnx", is_f0=True, emb_channels=768)
    slot = RVCSlotInfo(
        slot_index=0,
        model_id=f"{provider}_boost_e2e",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        model_file=rvc_path,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        pitch_estimator="rmvpe",
        index_ratio=0.0,
        formant_shift=0.0,
    )
    snap = [
        SessionSnapshot(
            model_id=f"{provider}_boost_e2e",
            chunk_sec=0.08,
            extra_frame_sec=0.40,
            boost_mode=True,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.0,
            formant_shift=0.0,
            pitch_estimator="rmvpe",
        )
    ]
    pipe = RVCPipeline(slot, device=target_dev.id, extra_frame_sec=0.40, snapshot_getter=lambda: snap[0])
    assert pipe._boost_fused_runner is not None
    assert pipe._boost_fused_runner._has_p_len_input is False
    fused_model = onnx.load(str(pipe._boost_fused_runner.cache_path))
    assert "p_len" not in [inp.name for inp in fused_model.graph.input]
    assert "rvc_p_len" in [init.name for init in fused_model.graph.initializer]
    assert any(init.data_type == TensorProto.FLOAT16 for init in fused_model.graph.initializer)

    rng = np.random.default_rng(91)
    for _ in range(4):
        out = pipe.run(rng.uniform(0.05, 0.25, 1280).astype(np.float32), real_crossfade_sec=0.03)
        assert np.all(np.isfinite(out))

    steady_chunk = rng.uniform(0.05, 0.25, 1280).astype(np.float32)
    for _ in range(4):
        pipe.run(steady_chunk, real_crossfade_sec=0.03)

    gc.disable()
    tracemalloc.start()
    try:
        for _ in range(6):
            pipe.run(steady_chunk, real_crossfade_sec=0.03)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.enable()
    assert peak < 4096, f"Expected {provider} Boost steady-state peak < 4096 B, got {peak} B"


def _build_hubert_like_boost_embedder(path: Path) -> Path:
    """Build a minimal HuBERT-compatible embedder with `feature_extractor` and 256/768-ch MatMul heads."""
    from onnx import numpy_helper

    rng = np.random.default_rng(41)
    fe_w = rng.standard_normal((4, 1, 320), dtype=np.float32) * 0.01
    in_scale = np.ones((4,), dtype=np.float32)
    in_bias = np.zeros((4,), dtype=np.float32)
    w9 = rng.standard_normal((4, 256), dtype=np.float32) * 0.02
    w12 = rng.standard_normal((256, 768), dtype=np.float32) * 0.02

    nodes = [
        helper.make_node("Unsqueeze", ["audio", "ax1"], ["aud_3d"], name="/hubert/feature_extractor/Unsqueeze"),
        helper.make_node(
            "Conv",
            ["aud_3d", "fe_w"],
            ["fe_conv"],
            name="/hubert/feature_extractor/conv_layers.0/conv/Conv",
            kernel_shape=[320],
            strides=[320],
        ),
        helper.make_node(
            "InstanceNormalization",
            ["fe_conv", "in_scale", "in_bias"],
            ["fe_norm"],
            name="/hubert/feature_extractor/conv_layers.0/layer_norm/InstanceNorm",
        ),
        helper.make_node("Transpose", ["fe_norm"], ["enc_in"], name="/hubert/encoder/Transpose", perm=[0, 2, 1]),
        helper.make_node("MatMul", ["enc_in", "w9"], ["units9"], name="/hubert/encoder/layers.8/MatMul"),
        helper.make_node("MatMul", ["units9", "w12"], ["unit12"], name="/hubert/encoder/layers.11/MatMul"),
    ]
    inits = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="ax1"),
        numpy_helper.from_array(fe_w, name="fe_w"),
        numpy_helper.from_array(in_scale, name="in_scale"),
        numpy_helper.from_array(in_bias, name="in_bias"),
        numpy_helper.from_array(w9, name="w9"),
        numpy_helper.from_array(w12, name="w12"),
    ]
    graph = helper.make_graph(
        nodes,
        "hubert_boost_q8",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples"])],
        [
            helper.make_tensor_value_info("units9", TensorProto.FLOAT, [1, "frames", 256]),
            helper.make_tensor_value_info("unit12", TensorProto.FLOAT, [1, "frames", 768]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize(
    ("embedder_output_name", "emb_channels"),
    [
        ("unit12", 768),
        ("units9", 256),
    ],
)
def test_try_build_boost_fused_runner_cpu_uses_shared_quint8_embedder_cache(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    embedder_output_name: str,
    emb_channels: int,
) -> None:
    from vcclient.device.providers import cpu as cpu_mod
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    cpu_cache = tmp_path / "cpu_q8_cache"
    boost_cache = tmp_path / "boost_cache"
    monkeypatch.setattr(cpu_mod, "CpuOnnxCacheDir", cpu_cache)
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", boost_cache)

    emb_path = _build_hubert_like_boost_embedder(tmp_path / "hubert_boost.onnx")
    rvc_path = _build_structured_rvc_for_boost(
        tmp_path / f"cpu_q8_rvc_{emb_channels}.onnx", is_f0=False, emb_channels=emb_channels
    )
    trim_plan = calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0)
    cpu_dev = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")

    runner = rvc_boost.try_build_boost_fused_runner(
        device=cpu_dev,
        embedder_path=emb_path,
        embedder_output_name=embedder_output_name,
        emb_channels=emb_channels,
        pitch_path=None,
        pitch_estimator_type=None,
        rvc_path=rvc_path,
        is_f0=False,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        sample_rate=40000,
        trim_plan=trim_plan,
        formant_shift=0.0,
    )
    assert runner is not None
    cached_embs = list(cpu_cache.glob("embedder_quint8_*.onnx"))
    assert len(cached_embs) == 1
    first_mtime = cached_embs[0].stat().st_mtime_ns

    fused_model = onnx.load(str(runner.cache_path))
    onnx.checker.check_model(fused_model)
    op_types = {n.op_type for n in fused_model.graph.node}
    assert "DynamicQuantizeLinear" in op_types
    assert "MatMulInteger" in op_types
    node_names = [n.name or "" for n in fused_model.graph.node]
    if embedder_output_name == "units9":
        assert not any("layers.11" in name for name in node_names)
    else:
        assert any("layers.11" in name for name in node_names)

    # Rebuild with a separate Boost cache directory to verify CpuOnnxCacheDir reuse without re-quantizing.
    boost_cache_2 = tmp_path / "boost_cache_2"
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", boost_cache_2)
    runner_2 = rvc_boost.try_build_boost_fused_runner(
        device=cpu_dev,
        embedder_path=emb_path,
        embedder_output_name=embedder_output_name,
        emb_channels=emb_channels,
        pitch_path=None,
        pitch_estimator_type=None,
        rvc_path=rvc_path,
        is_f0=False,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        sample_rate=40000,
        trim_plan=trim_plan,
        formant_shift=0.0,
    )
    assert runner_2 is not None
    cached_embs_after = list(cpu_cache.glob("embedder_quint8_*.onnx"))
    assert len(cached_embs_after) == 1
    assert cached_embs_after[0].name == cached_embs[0].name
    assert cached_embs_after[0].stat().st_mtime_ns >= first_mtime

    # Compare quantized Boost runner output against an FP32 Boost fused build on CPU.
    fp32_fused = tmp_path / f"cpu_fp32_fused_{emb_channels}.onnx"
    rvc_boost._build_boost_fused_file(
        fp32_fused,
        embedder_path=emb_path,
        embedder_output_name=embedder_output_name,
        emb_channels=emb_channels,
        pitch_path=None,
        pitch_estimator_type=None,
        rvc_path=rvc_path,
        is_f0=False,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cpu_embedder_quant=False,
    )
    audio = np.random.default_rng(53).uniform(-0.2, 0.2, (8480,)).astype(np.float32)
    q_out = runner.run(audio, pitch_shift=0)
    ref_out = ort.InferenceSession(str(fp32_fused), providers=["CPUExecutionProvider"]).run(
        None, {"audio": audio.reshape(1, 8480), "p_len": np.array([trim_plan.enc_frames], dtype=np.int64)}
    )[0]
    assert np.all(np.isfinite(q_out))
    np.testing.assert_allclose(q_out, ref_out, atol=5e-2, rtol=5e-2)


def _make_ivf_index(path: Path, dim: int, ntotal: int = 128, nlist: int = 8, *, nprobe: int = 1) -> Path:
    rng = np.random.default_rng(123)
    vecs = rng.normal(0.0, 0.5, (ntotal, dim)).astype(np.float32)
    quantizer = faiss.IndexFlatL2(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
    index.train(vecs)
    index.add(vecs)
    index.nprobe = nprobe
    path.write_bytes(bytes(faiss.serialize_index(index)))
    return path


def test_boost_index_budget_calculation(monkeypatch: pytest.MonkeyPatch) -> None:
    from vcclient.device import boost_index as bi

    gib = 1024 * 1024 * 1024
    mib = 1024 * 1024
    monkeypatch.setattr(bi, "_get_system_ram_bytes", lambda: 16 * gib)

    rtx_4gb = DeviceConfig(
        id=1, canonical_id="cuda:0", provider="cuda", device_type="GPU", name="RTX 3050", adapter_ram=4 * gib
    )
    rtx_24gb = DeviceConfig(
        id=2, canonical_id="cuda:1", provider="cuda", device_type="GPU", name="RTX 4090", adapter_ram=24 * gib
    )
    tiny_gpu = DeviceConfig(
        id=3, canonical_id="cuda:2", provider="cuda", device_type="GPU", name="Tiny GPU", adapter_ram=64 * mib
    )
    igpu = DeviceConfig(
        id=4,
        canonical_id="dml:0",
        provider="directml",
        device_type="GPU",
        name="Arc iGPU",
        adapter_ram=128 * mib,
        metadata={"discrete": False},
    )
    cpu_dev = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU", adapter_ram=0)
    mlx_dev = DeviceConfig(
        id=5, canonical_id="mlx:0", provider="mlx", device_type="GPU", name="Apple M2", adapter_ram=0
    )

    assert bi.compute_boost_index_budget_bytes(rtx_4gb) == int(4 * gib * 0.10)
    assert bi.compute_boost_index_budget_bytes(rtx_24gb) == 512 * mib
    assert bi.compute_boost_index_budget_bytes(tiny_gpu) == 16 * mib
    assert bi.compute_boost_index_budget_bytes(igpu) == 512 * mib  # 5% of 16 GiB = 819 MiB -> capped at 512 MiB
    assert bi.compute_boost_index_budget_bytes(cpu_dev) == 512 * mib
    assert bi.compute_boost_index_budget_bytes(mlx_dev) == 512 * mib

    monkeypatch.setattr(bi, "_get_system_ram_bytes", lambda: 4 * gib)
    assert bi.compute_boost_index_budget_bytes(cpu_dev) == int(4 * gib * 0.05)


def test_resolve_boost_index_for_device_modes_and_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcclient.device import boost_index as bi

    cache_dir = tmp_path / "idx_cache"
    cpu_dev = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")

    ivf_path = _make_ivf_index(tmp_path / "valid_ivf.index", dim=256, ntotal=96, nlist=6, nprobe=1)
    art, reason = bi.resolve_boost_index_for_device(ivf_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir)
    assert reason is None and art is not None
    assert art.mode == "ivf" and art.ntotal == 96 and art.nlist == 6 and art.bin_path.is_file()

    # Second call reuses the cached SQ8 artifact without invoking FAISS reader.
    def _fail_read(_path: Path) -> object:
        raise AssertionError("FAISS index should not be re-read on SQ8 cache hit")

    monkeypatch.setattr(bi, "_read_faiss_index", _fail_read)
    art2, reason2 = bi.resolve_boost_index_for_device(ivf_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir)
    assert reason2 is None and art2 is not None and art2.bin_path == art.bin_path
    arrays = bi.load_boost_index_arrays(art2)
    assert arrays["__idx_V"].dtype == np.int8
    assert arrays["__idx_V"].shape == (97, 256)
    assert arrays["__idx_CT16"].dtype == np.float16
    assert arrays["__idx_c_ids"].dtype == np.int32
    monkeypatch.undo()

    # Valid Flat index.
    flat_path = _make_dummy_index(tmp_path / "valid_flat.index", dim=256)
    flat_art, flat_reason = bi.resolve_boost_index_for_device(
        flat_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir
    )
    assert flat_reason is None and flat_art is not None and flat_art.mode == "flat"

    # Rejections: nprobe > 1, dimension mismatch, inner product metric, non-IVFFlat/Flat (IVFPQ).
    nprobe4_path = _make_ivf_index(tmp_path / "nprobe4.index", dim=256, ntotal=64, nlist=4, nprobe=4)
    assert bi.resolve_boost_index_for_device(nprobe4_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir) == (
        None,
        "unsupported",
    )
    assert bi.resolve_boost_index_for_device(ivf_path, device=cpu_dev, emb_channels=768, cache_dir=cache_dir) == (
        None,
        "unsupported",
    )

    ip_index = faiss.IndexFlatIP(256)
    ip_index.add(np.ones((8, 256), dtype=np.float32))
    ip_path = tmp_path / "ip.index"
    ip_path.write_bytes(bytes(faiss.serialize_index(ip_index)))
    assert bi.resolve_boost_index_for_device(ip_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir) == (
        None,
        "unsupported",
    )

    pq_quantizer = faiss.IndexFlatL2(256)
    pq_index = faiss.IndexIVFPQ(pq_quantizer, 256, 4, 8, 8)
    pq_vecs = np.random.default_rng(7).normal(0.0, 1.0, (256, 256)).astype(np.float32)
    pq_index.train(pq_vecs)
    pq_index.add(pq_vecs)
    pq_path = tmp_path / "ivfpq.index"
    pq_path.write_bytes(bytes(faiss.serialize_index(pq_index)))
    assert bi.resolve_boost_index_for_device(pq_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir) == (
        None,
        "unsupported",
    )

    # Rejections: oversized budget and cluster skew limit.
    monkeypatch.setattr(bi, "compute_boost_index_budget_bytes", lambda _dev: 1024)
    assert bi.resolve_boost_index_for_device(ivf_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir) == (
        None,
        "too_large",
    )
    monkeypatch.undo()

    monkeypatch.setattr(bi, "BOOST_INDEX_MAX_CLUSTER_LEN", 4)
    skewed_path = _make_ivf_index(tmp_path / "skewed.index", dim=256, ntotal=64, nlist=2, nprobe=1)
    assert bi.resolve_boost_index_for_device(skewed_path, device=cpu_dev, emb_channels=256, cache_dir=cache_dir) == (
        None,
        "too_large",
    )


@pytest.mark.parametrize(
    ("index_kind", "is_f0", "emb_channels", "formant_shift"),
    [
        ("ivf", True, 768, 0.0),
        ("ivf", False, 256, 0.0),
        ("flat", True, 768, 0.0),
        ("ivf", True, 768, 1.2),
    ],
    ids=["ivf_f0_768", "ivf_nof0_256", "flat_f0_768", "ivf_f0_768_formant"],
)
def test_boost_fused_in_graph_index_parity_live_ratio_and_silence(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index_kind: str,
    is_f0: bool,
    emb_channels: int,
    formant_shift: float,
) -> None:
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "boost_cache")

    model_path = _build_structured_rvc_for_boost(
        tmp_path / f"rvc_idx_{index_kind}_{'f0' if is_f0 else 'nof0'}_{emb_channels}.onnx",
        is_f0=is_f0,
        emb_channels=emb_channels,
    )
    if index_kind == "ivf":
        index_path = _make_ivf_index(tmp_path / f"ivf_{emb_channels}.index", emb_channels, ntotal=96, nlist=6)
    else:
        rng_i = np.random.default_rng(77)
        flat_idx = faiss.IndexFlatL2(emb_channels)
        flat_idx.add(rng_i.normal(0.0, 0.5, (24, emb_channels)).astype(np.float32))
        index_path = tmp_path / f"flat_{emb_channels}.index"
        index_path.write_bytes(bytes(faiss.serialize_index(flat_idx)))

    chunk_sec = 0.08
    extra_sec = 0.40
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="boost_idx_eq",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC" if is_f0 else "onnxRVCNono",
        model_file=model_path,
        index_file=index_path,
        is_f0=is_f0,
        sample_rate=40000,
        emb_channels=emb_channels,
        chunk_sec=chunk_sec,
        pitch_estimator="rmvpe",
        index_ratio=0.75,
        formant_shift=formant_shift,
    )
    std_snap = [
        SessionSnapshot(
            model_id="boost_idx_eq",
            chunk_sec=chunk_sec,
            extra_frame_sec=extra_sec,
            boost_mode=False,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.75,
            formant_shift=formant_shift,
            pitch_estimator="rmvpe",
        )
    ]
    boost_snap = [std_snap[0].model_copy(update={"boost_mode": True})]

    std_pipe = RVCPipeline(slot, device=0, extra_frame_sec=extra_sec, snapshot_getter=lambda: std_snap[0])
    boost_pipe = RVCPipeline(slot, device=0, extra_frame_sec=extra_sec, snapshot_getter=lambda: boost_snap[0])

    assert boost_pipe._boost_fused_runner is not None
    assert boost_pipe.boost_index_active is True
    assert boost_pipe.boost_index_skip_reason is None
    assert boost_pipe.index_data is None

    chunk_samples = int(round(chunk_sec * 16000))
    rng = np.random.default_rng(101)
    speech_a = [rng.uniform(0.05, 0.35, chunk_samples).astype(np.float32) for _ in range(6)]
    silence = [np.zeros(chunk_samples, dtype=np.float32) for _ in range(3)]
    speech_b = [rng.uniform(0.05, 0.35, chunk_samples).astype(np.float32) for _ in range(4)]

    # Live ratio changes (0.75 -> 0.30 -> 0.0 -> 0.80), gated silence, and recovery.
    ratio_schedule = {2: 0.30, 4: 0.0, 9: 0.80}
    for step, ch in enumerate(speech_a + silence + speech_b):
        if step in ratio_schedule:
            r = ratio_schedule[step]
            std_snap[0] = std_snap[0].model_copy(update={"index_ratio": r})
            boost_snap[0] = boost_snap[0].model_copy(update={"index_ratio": r})
        std_out = std_pipe.run(ch, real_crossfade_sec=0.03)
        boost_out = boost_pipe.run(ch, real_crossfade_sec=0.03)
        assert boost_out.shape == std_out.shape
        assert np.all(np.isfinite(boost_out))
        if step == 4:
            # Live index_ratio=0.0 must match unindexed output tightly.
            np.testing.assert_allclose(boost_out, std_out, atol=3e-4, rtol=2e-4)
        elif step < 4 or step >= 10:
            # Active SQ8 retrieval matches FP32 FAISS within quantization tolerance.
            np.testing.assert_allclose(boost_out, std_out, atol=2e-2, rtol=2e-2)

    # Reset clears rolling retrieval history cleanly.
    std_pipe.reset_buffers()
    boost_pipe.reset_buffers()
    std_snap[0] = std_snap[0].model_copy(update={"index_ratio": 0.6})
    boost_snap[0] = boost_snap[0].model_copy(update={"index_ratio": 0.6})
    fresh_chunk = rng.uniform(0.05, 0.35, chunk_samples).astype(np.float32)
    np.testing.assert_allclose(
        boost_pipe.run(fresh_chunk, real_crossfade_sec=0.03),
        std_pipe.run(fresh_chunk, real_crossfade_sec=0.03),
        atol=2e-2,
        rtol=2e-2,
    )


def test_boost_fused_oversized_index_skips_cleanly_in_pipeline(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcclient.device import boost_index as bi

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "boost_cache")
    monkeypatch.setattr(bi, "compute_boost_index_budget_bytes", lambda _dev: 1024)

    model_path = _build_structured_rvc_for_boost(tmp_path / "rvc_bigidx.onnx", is_f0=True, emb_channels=768)
    index_path = _make_ivf_index(tmp_path / "big.index", dim=768, ntotal=96, nlist=6)
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="big_idx",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        model_file=model_path,
        index_file=index_path,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        pitch_estimator="rmvpe",
        index_ratio=0.7,
        formant_shift=0.0,
    )
    snap = SessionSnapshot(
        model_id="big_idx",
        chunk_sec=0.08,
        extra_frame_sec=0.40,
        boost_mode=True,
        index_ratio=0.7,
        formant_shift=0.0,
    )
    pipe = RVCPipeline(slot, device=0, extra_frame_sec=0.40, snapshot_getter=lambda: snap)
    assert pipe._boost_fused_runner is not None
    assert pipe.boost_index_active is False
    assert pipe.boost_index_skip_reason == "too_large"
    assert pipe.index_data is None
    out = pipe.run(np.full(1280, 0.2, dtype=np.float32), real_crossfade_sec=0.03)
    assert np.all(np.isfinite(out))


def test_boost_cache_lru_protects_referenced_sq8_bin(tmp_path: Path) -> None:
    cache_dir = tmp_path / "lru_idx_cache"
    cache_dir.mkdir(parents=True)

    def _make_bin(name: str, mtime: int) -> Path:
        b = cache_dir / name
        m = b.with_suffix(".meta.json")
        b.write_bytes(b"0" * 64)
        m.write_text("{}", encoding="utf-8")
        os.utime(b, ns=(mtime, mtime))
        os.utime(m, ns=(mtime, mtime))
        return b

    def _make_onnx(name: str, mtime: int, bin_ref: str | None) -> Path:
        p = cache_dir / name
        p.write_bytes(b"onnx")
        os.utime(p, ns=(mtime, mtime))
        if bin_ref is not None:
            p.with_suffix(".idxref").write_text(bin_ref, encoding="utf-8")
        return p

    bin_a = _make_bin("index_sq8_aaa.bin", 100)
    bin_b = _make_bin("index_sq8_bbb.bin", 200)
    bin_c = _make_bin("index_sq8_ccc.bin", 300)
    _make_onnx("fused_old.onnx", 100, "index_sq8_bbb.bin")
    _make_onnx("fused_keep1.onnx", 200, "index_sq8_aaa.bin")
    _make_onnx("fused_keep2.onnx", 300, "index_sq8_ccc.bin")

    # Evicting fused_old leaves fused_keep1 (referencing oldest bin_a) and fused_keep2 (bin_c).
    # bin_a MUST stay protected while unreferenced bin_b is evicted!
    rvc_boost._evict_boost_cache_lru(cache_dir, max_entries=2)
    assert bin_a.is_file()
    assert bin_c.is_file()
    assert not bin_b.exists()
    assert not bin_b.with_suffix(".meta.json").exists()


def test_boost_fused_runner_gpu_index_iobinding_cuda_graph_and_fixed_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes
    from unittest.mock import MagicMock

    from vcclient.device.providers import cuda as cuda_mod

    class _FakeGpuValue:
        def __init__(self, arr: np.ndarray, ptr: int) -> None:
            self.arr = arr.copy()
            self._ptr = ptr
            self.update_count = 0

        def update_inplace(self, arr: np.ndarray) -> None:
            np.copyto(self.arr, arr)
            self.update_count += 1

        def data_ptr(self) -> int:
            return self._ptr

        def numpy(self) -> np.ndarray:
            return self.arr.copy()

    created: list[_FakeGpuValue] = []
    next_ptr = [1000]

    def _fake_alloc(shape: list[int], dtype: type, device_type: str, device_id: int) -> _FakeGpuValue:
        assert device_type == "cuda" and device_id == 0
        val = _FakeGpuValue(np.zeros(shape, dtype=dtype), next_ptr[0])
        next_ptr[0] += 100
        created.append(val)
        return val

    def _fake_from_numpy(arr: np.ndarray, device_type: str = "cpu", device_id: int = 0) -> _FakeGpuValue:
        assert device_type == "cuda" and device_id == 0
        val = _FakeGpuValue(arr, next_ptr[0])
        next_ptr[0] += 100
        created.append(val)
        return val

    d2d_calls: list[tuple[int, int, int]] = []

    def _fake_d2h(dst: int, src: int, nbytes: int) -> None:
        src_ov = next(ov for ov in created if ov.data_ptr() == src)
        ctypes.memmove(dst, src_ov.arr.ctypes.data, nbytes)

    def _fake_d2d(dst: int, src: int, nbytes: int) -> None:
        d2d_calls.append((dst, src, nbytes))
        src_ov = next(ov for ov in created if ov.data_ptr() == src)
        dst_ov = next(ov for ov in created if ov.data_ptr() == dst)
        np.copyto(dst_ov.arr, src_ov.arr)

    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_shape_and_type", staticmethod(_fake_alloc))
    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_numpy", staticmethod(_fake_from_numpy))
    monkeypatch.setattr(cuda_mod, "get_cudart_memcpy_d2h", lambda: _fake_d2h)
    monkeypatch.setattr(cuda_mod, "get_cudart_memcpy_d2d", lambda: _fake_d2d)

    tables = {"__idx_V": np.ones((5, 4), dtype=np.int8), "__idx_vscale": np.ones((4,), dtype=np.float32)}

    # 1. CUDA Graph mode with noF0 + index: must create dual gpu_graph_id ("0", "1") ping-pong bindings.
    cg_bindings: list[dict[str, _FakeGpuValue]] = []

    def _make_io() -> MagicMock:
        rec: dict[str, _FakeGpuValue] = {}
        cg_bindings.append(rec)
        io = MagicMock()
        io.bind_ortvalue_input.side_effect = lambda name, ov: rec.__setitem__(f"in:{name}", ov)
        io.bind_ortvalue_output.side_effect = lambda name, ov: rec.__setitem__(f"out:{name}", ov)
        return io

    cg_session = MagicMock()
    cg_session.io_binding.side_effect = _make_io
    cg_runner = rvc_boost.BoostFusedRunner(
        session=cg_session,
        providers_list=["CUDAExecutionProvider"],
        provider_options=[{}],
        cache_path=Path("dummy.onnx"),
        convert_size=64,
        enc_frames=8,
        up_frames=8,
        out_samples=16,
        is_f0=False,
        cuda_graph_enabled=True,
        emb_out_frames=4,
        emb_channels=4,
        has_index=True,
        index_query_len=2,
        index_arrays=tables,
    )
    assert len(cg_bindings) == 2
    assert cg_bindings[0]["in:prev_retr_feats"] is cg_bindings[1]["out:next_retr_feats"]
    assert cg_bindings[1]["in:prev_retr_feats"] is cg_bindings[0]["out:next_retr_feats"]
    assert "__idx_V" in cg_runner._gpu_index_tables

    # Run 4 chunks with constant ratio: mask saturates on step 2, so step 3 & 4 do 0 mask/ratio H2D uploads.
    audio = np.zeros(64, dtype=np.float32)
    assert cg_runner._gpu_valid_mask is not None and cg_runner._gpu_index_ratio is not None
    cg_runner.run(audio, 0, index_ratio=0.5)
    cg_runner.run(audio, 0, index_ratio=0.5)
    mask_uploads_at_2 = cg_runner._gpu_valid_mask.update_count
    ratio_uploads_at_2 = cg_runner._gpu_index_ratio.update_count
    cg_runner.run(audio, 0, index_ratio=0.5)
    cg_runner.run(audio, 0, index_ratio=0.5)
    assert cg_runner._gpu_valid_mask.update_count == mask_uploads_at_2
    assert cg_runner._gpu_index_ratio.update_count == ratio_uploads_at_2

    # 2. Fixed GPU IOBinding (TRT-RTX) with F0 + index: verifies D2D retr copy and advance_silence sync.
    trt_bindings: list[dict[str, _FakeGpuValue]] = []

    def _make_trt_io() -> MagicMock:
        rec: dict[str, _FakeGpuValue] = {}
        trt_bindings.append(rec)
        io = MagicMock()
        io.bind_ortvalue_input.side_effect = lambda name, ov: rec.__setitem__(f"in:{name}", ov)
        io.bind_ortvalue_output.side_effect = lambda name, ov: rec.__setitem__(f"out:{name}", ov)
        return io

    trt_session = MagicMock()
    trt_session.io_binding.side_effect = _make_trt_io
    trt_runner = rvc_boost.BoostFusedRunner(
        session=trt_session,
        providers_list=["NvTensorRTRTXExecutionProvider"],
        provider_options=[{}],
        cache_path=Path("dummy_trt.onnx"),
        convert_size=64,
        enc_frames=8,
        up_frames=8,
        out_samples=16,
        is_f0=True,
        fixed_gpu_iobinding=True,
        emb_out_frames=4,
        emb_channels=4,
        has_index=True,
        index_query_len=2,
        index_arrays=tables,
    )
    assert trt_runner._fixed_gpu_iobinding is True
    assert trt_runner._gpu_retr is not None
    trt_runner._gpu_retr[1].arr[:] = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    d2d_calls.clear()
    trt_runner.run(audio, 0, index_ratio=0.6)
    assert len(d2d_calls) == 2  # pitchf D2D + retr_feats D2D
    np.testing.assert_array_equal(trt_runner._gpu_retr[0].arr, trt_runner._gpu_retr[1].arr)
    trt_runner.advance_silence(hop_frames=2, query_len=2)
    assert trt_runner._retr_valid_bits == 0b0011
    np.testing.assert_array_equal(trt_runner._gpu_retr[0].arr[0, :2], trt_runner._gpu_retr[1].arr[0, 2:])
    np.testing.assert_array_equal(trt_runner._gpu_retr[0].arr[0, 2:], 0.0)


@pytest.mark.parametrize("mode", ["cuda_graph", "fixed_gpu"])
def test_boost_fused_runner_advance_silence_skips_gpu_transfers_when_zeroed(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes
    from unittest.mock import MagicMock

    import onnxruntime as ort

    from vcclient.device.providers import cuda as cuda_mod

    class _FakeGpuValue:
        def __init__(self, arr: np.ndarray, ptr: int) -> None:
            self.arr = np.array(arr, copy=True)
            self._ptr = ptr
            self.update_count = 0

        def data_ptr(self) -> int:
            return self._ptr

        def update_inplace(self, arr: np.ndarray) -> None:
            self.update_count += 1
            np.copyto(self.arr, arr)

        def numpy(self) -> np.ndarray:
            return self.arr.copy()

    created: list[_FakeGpuValue] = []
    next_ptr = [0x30000]
    d2h_ptrs: list[int] = []

    def _fake_alloc(shape: list[int], dtype: object, device_type: str, device_id: int) -> _FakeGpuValue:
        assert device_type == "cuda" and device_id == 0
        val = _FakeGpuValue(np.zeros(shape, dtype=dtype), next_ptr[0])
        next_ptr[0] += 0x100
        created.append(val)
        return val

    def _fake_from_numpy(arr: np.ndarray, device_type: str = "cpu", device_id: int = 0) -> _FakeGpuValue:
        assert device_type == "cuda" and device_id == 0
        val = _FakeGpuValue(arr, next_ptr[0])
        next_ptr[0] += 0x100
        created.append(val)
        return val

    def _fake_d2h(dst: int, src: int, nbytes: int) -> None:
        d2h_ptrs.append(src)
        src_ov = next(ov for ov in created if ov.data_ptr() == src)
        ctypes.memmove(dst, src_ov.arr.ctypes.data, nbytes)

    def _fake_d2d(dst: int, src: int, _nbytes: int) -> None:
        src_ov = next(ov for ov in created if ov.data_ptr() == src)
        dst_ov = next(ov for ov in created if ov.data_ptr() == dst)
        np.copyto(dst_ov.arr, src_ov.arr)

    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_shape_and_type", staticmethod(_fake_alloc))
    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_numpy", staticmethod(_fake_from_numpy))
    monkeypatch.setattr(cuda_mod, "get_cudart_memcpy_d2h", lambda: _fake_d2h)
    monkeypatch.setattr(cuda_mod, "get_cudart_memcpy_d2d", lambda: _fake_d2d)

    session = MagicMock()
    session.io_binding.side_effect = lambda: MagicMock()

    is_cg = mode == "cuda_graph"
    runner = rvc_boost.BoostFusedRunner(
        session=session,
        providers_list=["CUDAExecutionProvider" if is_cg else "NvTensorRTRTXExecutionProvider"],
        provider_options=[{}],
        cache_path=Path(f"dummy_{mode}.onnx"),
        convert_size=64,
        enc_frames=8,
        up_frames=8,
        out_samples=16,
        is_f0=True,
        cuda_graph_enabled=is_cg,
        fixed_gpu_iobinding=not is_cg,
        emb_out_frames=4,
        emb_channels=4,
        has_index=True,
        index_query_len=2,
        index_arrays={"__idx_V": np.ones((5, 4), dtype=np.int8), "__idx_vscale": np.ones((4,), dtype=np.float32)},
    )
    assert runner._gpu_pitchf is not None and runner._gpu_retr is not None
    pf_gpu = runner._gpu_pitchf
    retr_gpu = runner._gpu_retr
    audio = np.zeros(64, dtype=np.float32)

    def _reset_counts() -> None:
        d2h_ptrs.clear()
        for ov in (*pf_gpu, *retr_gpu):
            ov.update_count = 0

    def _counts() -> tuple[int, int, int]:
        return (
            sum(ov.update_count for ov in pf_gpu),
            sum(ov.update_count for ov in retr_gpu),
            len(d2h_ptrs),
        )

    # Immediately after init and reset_buffers, silence must issue 0 GPU transfers.
    _reset_counts()
    runner.advance_silence(hop_frames=2, query_len=2)
    assert _counts() == (0, 0, 0)
    runner.reset_buffers()
    _reset_counts()
    runner.advance_silence(hop_frames=2, query_len=2)
    assert _counts() == (0, 0, 0)

    # Populate GPU outputs as if a voiced chunk ran.
    out_slot = 1
    pf_gpu[out_slot].arr[:] = np.array([[100.0, 200.0, 300.0, 400.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    retr_gpu[out_slot].arr[:] = np.arange(1, 17, dtype=np.float32).reshape(1, 4, 4)
    runner.run(audio, 0, index_ratio=0.5)
    target_slot = 0 if not is_cg else runner._slot

    # First silent chunk: D2H retr once, upload shifted pitchf + retr.
    _reset_counts()
    runner.advance_silence(hop_frames=2, query_len=2)
    assert _counts() == (1, 1, 1)
    assert d2h_ptrs == [retr_gpu[target_slot].data_ptr()]
    np.testing.assert_array_equal(
        pf_gpu[target_slot].arr, np.array([[300.0, 400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(retr_gpu[target_slot].arr[0, 2:], 0.0)

    # Second silent chunk drains both buffers to all zeros: no second D2H, final zero upload for each.
    _reset_counts()
    runner.advance_silence(hop_frames=2, query_len=2)
    assert _counts() == (1, 1, 0)
    assert not np.any(pf_gpu[target_slot].arr)
    assert not np.any(retr_gpu[target_slot].arr)

    # Subsequent silent chunks must issue 0 GPU transfers.
    _reset_counts()
    runner.advance_silence(hop_frames=2, query_len=2)
    runner.advance_silence(hop_frames=2, query_len=2)
    assert _counts() == (0, 0, 0)

    # Speech resumes with unvoiced (all-zero) F0: pitchf skips upload immediately, retr still drains once.
    pf_gpu[0].arr.fill(0.0)
    pf_gpu[1].arr.fill(0.0)
    retr_gpu[0].arr.fill(0.0)
    retr_gpu[1].arr.fill(2.0)
    runner.run(audio, 0, index_ratio=0.5)
    target_slot = 0 if not is_cg else runner._slot
    _reset_counts()
    runner.advance_silence(hop_frames=2, query_len=4)
    assert _counts() == (0, 1, 0)
    assert runner._pitchf_zeroed is True
    assert runner._retr_zeroed is True
    assert not np.any(retr_gpu[target_slot].arr)

    # Silence stays silent (0 transfers) until the next run().
    _reset_counts()
    runner.advance_silence(hop_frames=2, query_len=2)
    assert _counts() == (0, 0, 0)


def test_rewrite_webgpu_cpu_fallback_nodes_replaces_random_ops_with_gpu_prng() -> None:
    from onnx import numpy_helper

    ru_out = helper.make_tensor_value_info("ru_out", TensorProto.FLOAT, [1, 8, 2])
    rn_out = helper.make_tensor_value_info("rn_out", TensorProto.FLOAT, [1, 32, 64])
    inits = [
        numpy_helper.from_array(np.zeros((1, 8, 2), dtype=np.float32), "ru_tmpl"),
        numpy_helper.from_array(np.zeros((1, 32, 64), dtype=np.float32), "rn_tmpl"),
    ]
    nodes = [
        helper.make_node("RandomUniformLike", ["ru_tmpl"], ["ru_out"], low=0.25, high=0.75, dtype=TensorProto.FLOAT),
        helper.make_node("RandomNormalLike", ["rn_tmpl"], ["rn_out"], mean=0.5, scale=2.0, dtype=TensorProto.FLOAT),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "wgpu_fallback_test", [], [ru_out, rn_out], initializer=inits),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    onnx.checker.check_model(model)

    n_rng = rvc_boost.rewrite_webgpu_cpu_fallback_nodes(model)
    assert n_rng == 2
    onnx.checker.check_model(model)
    assert not any(
        n.op_type in ("RandomNormalLike", "RandomUniformLike", "RandomNormal", "RandomUniform")
        for n in model.graph.node
    )
    assert "prev_rng_phase" in [i.name for i in model.graph.input]
    assert "next_rng_phase" in [o.name for o in model.graph.output]

    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ru1, rn1, ph1 = sess.run(None, {"prev_rng_phase": np.array([0.13], dtype=np.float32)})
    ru2, rn2, ph2 = sess.run(None, {"prev_rng_phase": ph1})

    assert float(ru1.min()) >= 0.25 and float(ru1.max()) < 0.75
    assert not np.allclose(ru1, ru2)
    assert not np.allclose(rn1, rn2)
    assert not np.allclose(ph1, ph2)
    assert abs(float(rn1.mean()) - 0.5) < 0.25
    assert 1.5 < float(rn1.std()) < 2.5

    # Graph with no Random* ops is a clean no-op.
    noop_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "wgpu_noop",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert rvc_boost.rewrite_webgpu_cpu_fallback_nodes(noop_model) == 0


def test_boost_fused_runner_webgpu_graph_capture_ping_pong_and_lazy_silence_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    class _FakeWgpuValue:
        def __init__(self, shape: list[int], dtype: type) -> None:
            self.arr = np.zeros(shape, dtype=dtype)
            self.update_count = 0

        def update_inplace(self, arr: np.ndarray) -> None:
            np.copyto(self.arr, arr)
            self.update_count += 1

        def numpy(self) -> np.ndarray:
            raise AssertionError("WebGPU OrtValue.numpy() must not be called directly")

    class _FakeCpuValue:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

    copy_calls: list[tuple[int, list[object]]] = []

    def _fake_copy(src: list[_FakeWgpuValue], dst: list[_FakeCpuValue]) -> None:
        copy_calls.append((len(src), list(src)))
        for s, d in zip(src, dst, strict=True):
            np.copyto(d.arr, s.arr)

    monkeypatch.setattr(rvc_boost, "_copy_webgpu_tensors", _fake_copy)
    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_numpy", staticmethod(lambda arr: _FakeCpuValue(arr)))

    bindings: list[dict[str, _FakeWgpuValue]] = []

    def _make_io() -> MagicMock:
        rec: dict[str, _FakeWgpuValue] = {}
        bindings.append(rec)
        io = MagicMock()
        io.bind_ortvalue_input.side_effect = lambda name, ov: rec.__setitem__(f"in:{name}", ov)
        io.bind_ortvalue_output.side_effect = lambda name, ov: rec.__setitem__(f"out:{name}", ov)
        return io

    fake_sess = MagicMock()
    fake_sess.io_binding.side_effect = _make_io
    fake_sess.create_ortvalue_from_shape_and_type.side_effect = lambda shape, dtype, dev_type, dev_id: (
        _FakeWgpuValue(shape, dtype) if dev_type == "webgpu" and dev_id == 0 else None
    )
    rng_in = MagicMock()
    rng_in.name = "prev_rng_phase"
    fake_sess.get_inputs.return_value = [rng_in]

    runner = rvc_boost.BoostFusedRunner(
        session=fake_sess,
        providers_list=["WebGpuExecutionProvider"],
        provider_options=[{}],
        cache_path=Path("dummy_wgpu.onnx"),
        convert_size=64,
        enc_frames=8,
        up_frames=8,
        out_samples=16,
        is_f0=True,
        webgpu_graph_enabled=True,
        bake_p_len=True,
        emb_out_frames=4,
        emb_channels=4,
        has_index=True,
        index_query_len=2,
    )
    assert runner._webgpu_graph_enabled is True
    assert len(bindings) == 2
    assert bindings[0]["in:prev_pitchf"] is bindings[1]["out:next_pitchf"]
    assert bindings[1]["in:prev_pitchf"] is bindings[0]["out:next_pitchf"]
    assert bindings[0]["in:prev_rng_phase"] is bindings[1]["out:next_rng_phase"]
    assert bindings[0]["in:prev_retr_feats"] is bindings[1]["out:next_retr_feats"]

    # Active run transfers ONLY audio_out (single D2H tensor) and marks pitchf dirty.
    audio = np.zeros(64, dtype=np.float32)
    assert runner._gpu_pitchf is not None and runner._gpu_retr is not None and runner._gpu_out is not None
    runner._gpu_out.arr.fill(0.5)
    runner._gpu_pitchf[1].arr[:] = np.arange(8, dtype=np.float32).reshape(1, 8) + 100.0
    runner._gpu_retr[1].arr[:] = np.arange(16, dtype=np.float32).reshape(1, 4, 4)

    out = runner.run(audio, pitch_shift=0, index_ratio=0.5)
    assert len(copy_calls) == 1
    assert copy_calls[0][1] == [runner._gpu_out]
    np.testing.assert_allclose(out, 0.5)
    assert runner._gpu_pitchf_dirty is True

    # Silence transition lazily syncs pitchf and retr_feats from the active GPU slot.
    copy_calls.clear()
    runner.advance_silence(hop_frames=2, query_len=2)
    assert len(copy_calls) == 2
    assert runner._gpu_pitchf_dirty is False
    assert runner._gpu_retr_dirty is False
    np.testing.assert_array_equal(runner._gpu_pitchf[1].arr[0, :6], np.arange(2, 8, dtype=np.float32) + 100.0)
    np.testing.assert_array_equal(runner._gpu_pitchf[1].arr[0, 6:], 0.0)
    np.testing.assert_array_equal(runner._gpu_retr[1].arr[0, :2], np.arange(8, 16, dtype=np.float32).reshape(2, 4))
    np.testing.assert_array_equal(runner._gpu_retr[1].arr[0, 2:], 0.0)

    # Draining to all zeros avoids repeated D2H copies and stops GPU uploads once zeroed.
    copy_calls.clear()
    pf_uploads_before = runner._gpu_pitchf[1].update_count
    retr_uploads_before = runner._gpu_retr[1].update_count
    runner.advance_silence(hop_frames=6, query_len=2)
    assert copy_calls == []
    assert runner._gpu_pitchf[1].update_count == pf_uploads_before + 1
    assert runner._gpu_retr[1].update_count == retr_uploads_before + 1
    assert runner._pitchf_zeroed is True
    assert runner._retr_zeroed is True

    pf_uploads_drained = runner._gpu_pitchf[1].update_count
    retr_uploads_drained = runner._gpu_retr[1].update_count
    runner.advance_silence(hop_frames=2, query_len=2)
    runner.advance_silence(hop_frames=2, query_len=2)
    assert copy_calls == []
    assert runner._gpu_pitchf[1].update_count == pf_uploads_drained
    assert runner._gpu_retr[1].update_count == retr_uploads_drained

    runner.close()
    assert fake_sess.release_captured_graph.call_args_list == [((0,),), ((1,),)]
    runner.close()
    assert fake_sess.release_captured_graph.call_count == 2


def test_boost_fused_webgpu_graph_capture_end_to_end(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import json
    import tracemalloc

    from vcclient.device import reload_device_catalog
    from vcclient.device.providers.webgpu import is_webgpu_available
    from vcclient.voice_changer.module_manager import module_manager as mm_mod

    if not is_webgpu_available():
        pytest.skip("WebGpuExecutionProvider not available in current ONNX Runtime environment")

    catalog = reload_device_catalog()
    webgpu_dev = next((d for d in catalog if d.provider == "webgpu"), None)
    if webgpu_dev is None:
        pytest.skip("No WebGPU device detected in device catalog")

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "webgpu_boost_cache")
    rmvpe_stft = _build_stft_pitch_onnx(tmp_path / "rmvpe_stft_wgpu.onnx", estimator_type="rmvpe")
    patched_modules = [
        m.model_copy(update={"save_to": rmvpe_stft}) if m.id == "rmvpe_20231006.onnx" else m
        for m in mm_mod.REGISTERED_MODULES
    ]
    monkeypatch.setattr(mm_mod, "REGISTERED_MODULES", patched_modules)
    monkeypatch.setattr(mm_mod, "_status_initialized", False)

    # Inject a RandomNormalLike node into the RVC graph to verify GPU PRNG replacement end-to-end.
    rvc_path = _build_structured_rvc_for_boost(tmp_path / "webgpu_rvc_f0.onnx", is_f0=True, emb_channels=768)
    rvc_model = onnx.load(str(rvc_path))
    last_node = rvc_model.graph.node[-1]
    raw_out = last_node.output[0]
    tmp_out = f"{raw_out}_pre_rng"
    last_node.output[0] = tmp_out
    noise_scale = onnx.numpy_helper.from_array(np.array([1e-3], dtype=np.float32), "rng_test_scale")
    rvc_model.graph.initializer.append(noise_scale)
    rvc_model.graph.node.extend(
        [
            helper.make_node("RandomNormalLike", [tmp_out], ["rng_test_noise"], dtype=TensorProto.FLOAT),
            helper.make_node("Mul", ["rng_test_noise", "rng_test_scale"], ["rng_test_scaled"]),
            helper.make_node("Add", [tmp_out, "rng_test_scaled"], [raw_out]),
        ]
    )
    onnx.checker.check_model(rvc_model)
    onnx.save(rvc_model, str(rvc_path))

    index_path = _make_ivf_index(tmp_path / "webgpu_idx.index", dim=768, ntotal=64, nlist=4)
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="webgpu_boost_e2e",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        model_file=rvc_path,
        index_file=index_path,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        pitch_estimator="rmvpe",
        index_ratio=0.6,
        formant_shift=0.0,
    )
    snap = [
        SessionSnapshot(
            model_id="webgpu_boost_e2e",
            chunk_sec=0.08,
            extra_frame_sec=0.40,
            boost_mode=True,
            noise_gate=-40.0,
            pitch_shift=0,
            index_ratio=0.6,
            formant_shift=0.0,
            pitch_estimator="rmvpe",
        )
    ]
    pipe = RVCPipeline(slot, device=webgpu_dev.id, extra_frame_sec=0.40, snapshot_getter=lambda: snap[0])
    runner = pipe._boost_fused_runner
    assert runner is not None
    assert runner._webgpu_graph_enabled is True
    assert runner.has_index is True
    assert pipe.boost_index_active is True

    cached_model = onnx.load(str(runner.cache_path), load_external_data=False)
    assert "p_len" not in [i.name for i in cached_model.graph.input]
    assert "prev_rng_phase" in [i.name for i in cached_model.graph.input]
    assert not any(
        n.op_type in ("RandomNormalLike", "RandomUniformLike", "STFT", "GRU") for n in cached_model.graph.node
    )
    cached_inits = {i.name: i for i in cached_model.graph.initializer}
    conv_nodes = [n for n in cached_model.graph.node if n.op_type in ("Conv", "ConvTranspose")]
    assert conv_nodes
    for conv_node in conv_nodes:
        w_init = cached_inits.get(conv_node.input[1])
        if w_init is not None:
            assert len(w_init.dims) == 4, (
                f"Expected 4D OIHW weight for {conv_node.name} on WebGPU Boost, got {list(w_init.dims)}"
            )

    # Active, pitch-shifted, silence-gated, and reset execution.
    rng = np.random.default_rng(77)
    for step in range(4):
        if step == 2:
            snap[0] = snap[0].model_copy(update={"pitch_shift": 3})
        out = pipe.run(rng.uniform(0.05, 0.25, 1280).astype(np.float32), real_crossfade_sec=0.03)
        assert np.all(np.isfinite(out))

    snap[0] = snap[0].model_copy(update={"noise_gate": -1.0})
    for _ in range(10):
        sil_out = pipe.run(np.zeros(1280, dtype=np.float32), real_crossfade_sec=0.03)
        assert np.all(np.isfinite(sil_out))
        if not pipe.is_gate_open:
            break
    assert pipe.is_gate_open is False

    pipe.reset_buffers()
    snap[0] = snap[0].model_copy(update={"noise_gate": -40.0, "pitch_shift": 0})
    steady_chunk = rng.uniform(0.05, 0.25, 1280).astype(np.float32)
    for _ in range(4):
        out = pipe.run(steady_chunk, real_crossfade_sec=0.03)
        assert np.all(np.isfinite(out))

    gc.disable()
    tracemalloc.start()
    try:
        for _ in range(6):
            pipe.run(steady_chunk, real_crossfade_sec=0.03)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.enable()
    assert peak < 4096, f"Expected WebGPU Boost steady-state peak < 4096 B, got {peak} B"

    # Profile a separate non-captured session on the cached graph to verify 0 CPUExecutionProvider nodes.
    from vcclient.device.providers.webgpu import find_webgpu_ep_device

    ep_dev = find_webgpu_ep_device()
    assert ep_dev is not None
    so_prof = ort.SessionOptions()
    so_prof.log_severity_level = 3
    so_prof.enable_profiling = True
    so_prof.profile_file_prefix = str(tmp_path / "wgpu_e2e_prof")
    so_prof.add_provider_for_devices(
        [ep_dev],
        {
            "adapterIndex": str(webgpu_dev.device_index),
            "powerPreference": "high-performance",
            "validationMode": "disabled",
            "enableFeatures": "subgroupMatrix",
            "enableInt64": "1",
        },
    )
    prof_sess = ort.InferenceSession(str(runner.cache_path), sess_options=so_prof)
    prof_feed: dict[str, np.ndarray] = {}
    for inp in prof_sess.get_inputs():
        shp = [int(d) for d in inp.shape]
        prof_feed[inp.name] = np.zeros(shp, dtype=np.float32)
    prof_sess.run(None, prof_feed)
    prof_path = prof_sess.end_profiling()
    events = json.loads(Path(prof_path).read_text(encoding="utf-8"))
    cpu_nodes = [
        e["name"]
        for e in events
        if e.get("cat") == "Node" and e.get("args", {}).get("provider") == "CPUExecutionProvider"
    ]
    assert cpu_nodes == [], f"Unexpected CPU fallback nodes on WebGPU Boost graph: {cpu_nodes}"
    runner.close()
    del prof_sess, pipe, runner
    gc.collect()


def test_boost_fused_promotes_astraf0_1d_conv_transpose_to_2d_with_fp16(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
) -> None:
    """Verify `_build_boost_fused_file` rewrites AstraF0 STFT and promotes 1D grouped ConvTranspose to 2D FP16."""
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    rng = np.random.default_rng(13)
    n_fft = 16
    hop = 4
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    w_ct = rng.standard_normal((4, 1, 4), dtype=np.float32) * 0.1
    b_ct = np.zeros((4,), dtype=np.float32)
    w_mm = rng.standard_normal((4, 4), dtype=np.float32) * 0.1

    astra_path = tmp_path / "astraf0_ct1d.onnx"
    nodes = [
        helper.make_node("STFT", ["waveform", "hop_t", "win_t", "nfft_t"], ["spec"], onesided=1, name="/mel/STFT"),
        helper.make_node("Slice", ["spec", "s0", "s1", "ax3"], ["real_4d"], name="/mel/SliceRe"),
        helper.make_node("Slice", ["real_4d", "f0", "f4", "ax2"], ["real_4"], name="/mel/SliceFreq"),
        helper.make_node("Transpose", ["real_4"], ["real_t"], perm=[0, 2, 1, 3], name="/mel/Transpose"),
        helper.make_node("Reshape", ["real_t", "sh_ct"], ["ct_in"], name="/network/Reshape"),
        helper.make_node(
            "ConvTranspose",
            ["ct_in", "w_ct", "b_ct"],
            ["ct_out"],
            name="/network/up/ConvTranspose",
            kernel_shape=[4],
            strides=[4],
            pads=[0, 0],
            group=4,
        ),
        helper.make_node("Transpose", ["ct_out"], ["mm_in"], perm=[0, 2, 1], name="/network/Transpose"),
        helper.make_node("MatMul", ["mm_in", "w_mm"], ["mm_out"], name="/network/out/MatMul"),
        helper.make_node("ReduceMean", ["mm_out", "ax2"], ["f0_hz"], keepdims=0, name="/out/ReduceMean"),
    ]
    inits = [
        numpy_helper.from_array(np.array(hop, dtype=np.int64), "hop_t"),
        numpy_helper.from_array(window, "win_t"),
        numpy_helper.from_array(np.array(n_fft, dtype=np.int64), "nfft_t"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "s0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "s1"),
        numpy_helper.from_array(np.array([3], dtype=np.int64), "ax3"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "f0"),
        numpy_helper.from_array(np.array([4], dtype=np.int64), "f4"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "ax2"),
        numpy_helper.from_array(np.array([1, 4, -1], dtype=np.int64), "sh_ct"),
        numpy_helper.from_array(w_ct, "w_ct"),
        numpy_helper.from_array(b_ct, "b_ct"),
        numpy_helper.from_array(w_mm, "w_mm"),
    ]
    astra_model = helper.make_model(
        helper.make_graph(
            nodes,
            "astraf0_ct1d",
            [helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])],
            [helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames"])],
            initializer=inits,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(astra_model)
    onnx.save(astra_model, str(astra_path))

    out_path = tmp_path / "fused_astra_ov.onnx"
    trim_plan = calculate_rvc_trim_plan(0.08, 0.31)
    rvc_boost._build_boost_fused_file(
        out_path,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=astra_path,
        pitch_estimator_type="astraf0",
        rvc_path=synthetic_rvc_modules.rvc_f0_768,
        is_f0=True,
        convert_size=7040,
        hop_frames=8,
        extra_frame_sec=0.31,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=True,
        apply_fp16_patch=True,
        bake_p_len=True,
        rewrite_stft=True,
        promote_conv_transpose_2d=True,
    )

    fused = onnx.load(str(out_path))
    onnx.checker.check_model(fused)
    init_map = {t.name: t for t in fused.graph.initializer}
    assert not any(n.op_type == "STFT" for n in fused.graph.node)
    assert not any(n.op_type == "IsNaN" for n in fused.graph.node)
    ct_nodes = [n for n in fused.graph.node if n.op_type == "ConvTranspose"]
    assert ct_nodes
    for ct_node in ct_nodes:
        w_init = init_map[ct_node.input[1]]
        assert len(w_init.dims) == 4, f"Expected 4D ConvTranspose weight for {ct_node.name}, got {w_init.dims}"
    astra_ct = next(n for n in fused.graph.node if n.name == "f0_/network/up/ConvTranspose")
    assert init_map[astra_ct.input[1]].data_type == TensorProto.FLOAT16


def test_boost_f0_sanitizer_zeros_nonfinite_and_negative_after_where(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
) -> None:
    """Verify Boost F0 sanitization keeps finite positive Hz and zeros NaN/+Inf/-Inf/<=0 after `Where`."""
    from vcclient.device import get_device_catalog
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    # 8-frame output matching convert_size=1280 -> padded to 1600 -> AveragePool produces 10 frames;
    # keep convert_size=1600 (10 frames) and emit `[220, -5, nan, +inf, -inf, 0, 330, 110, 0, 440]` via Where.
    convert_size = 1600
    raw_vals = np.array([[220.0, -5.0, np.nan, np.inf, -np.inf, 0.0, 330.0, 110.0, 0.0, 440.0]], dtype=np.float32)
    cond_vals = np.array([[True, True, True, True, True, False, True, True, False, True]], dtype=bool)
    expected = np.array([[220.0, 0.0, 0.0, 0.0, 0.0, 0.0, 330.0, 110.0, 0.0, 440.0]], dtype=np.float32)

    astra_path = tmp_path / "astraf0_where_edge.onnx"
    nodes = [
        helper.make_node("Unsqueeze", ["waveform", "ax1"], ["w3"]),
        helper.make_node("AveragePool", ["w3"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Squeeze", ["pooled", "ax1"], ["mean"]),
        helper.make_node("Add", ["mean", "raw_vals"], ["cand"]),
        helper.make_node("Where", ["cond_vals", "cand", "zero_vec"], ["f0_hz"]),
    ]
    inits = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), "ax1"),
        numpy_helper.from_array(raw_vals, "raw_vals"),
        numpy_helper.from_array(cond_vals, "cond_vals"),
        numpy_helper.from_array(np.zeros_like(raw_vals), "zero_vec"),
    ]
    astra_model = helper.make_model(
        helper.make_graph(
            nodes,
            "astraf0_where_edge",
            [helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])],
            [helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames"])],
            initializer=inits,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(astra_model)
    onnx.save(astra_model, str(astra_path))

    out_path = tmp_path / "fused_sanitize_edge.onnx"
    trim_plan = calculate_rvc_trim_plan(0.08, 0.01)
    up_frames, _ = rvc_boost._build_boost_fused_file(
        out_path,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=astra_path,
        pitch_estimator_type="astraf0",
        rvc_path=synthetic_rvc_modules.rvc_f0_768,
        is_f0=True,
        convert_size=convert_size,
        hop_frames=8,
        extra_frame_sec=0.01,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_fp16_patch=False,
        bake_p_len=True,
    )
    fused = onnx.load(str(out_path))
    assert not any(n.op_type == "IsNaN" for n in fused.graph.node)
    assert not any(n.op_type == "Greater" and n.name.startswith("__f0_astra_") for n in fused.graph.node)

    feeds = {
        "audio": np.zeros((1, convert_size), dtype=np.float32),
        "prev_pitchf": np.zeros((1, up_frames), dtype=np.float32),
        "pitch_scale": np.array([1.0], dtype=np.float32),
    }
    cpu_sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    cpu_pf = cpu_sess.run(["next_pitchf"], feeds)[0]
    np.testing.assert_allclose(cpu_pf[0, -10:], expected[0, -10:], atol=1e-5)

    ov_cpu = next((d for d in get_device_catalog() if d.is_openvino_cpu()), None)
    if ov_cpu is not None:
        ov_sess, _, _ = ov_cpu.create_session(out_path, patch_type="rvc_boost_fused")
        ov_pf = ov_sess.run(["next_pitchf"], feeds)[0]
        np.testing.assert_allclose(ov_pf[0, -10:], expected[0, -10:], atol=1e-5)


@pytest.mark.parametrize(
    ("seq_len", "pads", "dtype", "expect_trimmed", "expect_k", "expect_pads"),
    [
        (1, [64, 64], np.float32, 1, 2, [1, 1]),
        (21, [64, 64], np.float32, 1, 42, [21, 21]),
        (21, [64, 64], np.float16, 1, 42, [21, 21]),
        (21, [64, 63], np.float32, 1, 41, [20, 20]),
        (64, [64, 64], np.float32, 0, 128, [64, 64]),
    ],
)
def test_trim_static_pos_conv_embed_matches_ort_and_prunes_weights(
    seq_len: int,
    pads: list[int],
    dtype: type[np.floating],
    expect_trimmed: int,
    expect_k: int,
    expect_pads: list[int],
) -> None:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((16, 8, 128)) * 0.1).astype(dtype)
    b = (rng.standard_normal((16,)) * 0.05).astype(dtype)
    tensor_dt = TensorProto.FLOAT16 if dtype is np.float16 else TensorProto.FLOAT
    l_out = seq_len + pads[0] + pads[1] - 128 + 1

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Conv",
                    ["x", "pos_w", "pos_b"],
                    ["y"],
                    name="emb_/hubert/encoder/pos_conv_embed/conv/Conv",
                    kernel_shape=[128],
                    pads=pads,
                    strides=[1],
                    dilations=[1],
                    group=2,
                )
            ],
            "pos_conv_trim_test",
            [helper.make_tensor_value_info("x", tensor_dt, [1, 16, seq_len])],
            [helper.make_tensor_value_info("y", tensor_dt, [1, 16, l_out])],
            initializer=[
                numpy_helper.from_array(w, name="pos_w"),
                numpy_helper.from_array(b, name="pos_b"),
            ],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    onnx.checker.check_model(model)
    ref_bytes = model.SerializeToString()

    trimmed = rvc_boost.trim_static_pos_conv_embed(model.graph, seq_len=seq_len)
    assert trimmed == expect_trimmed
    onnx.checker.check_model(model)

    init_map = {init.name: init for init in model.graph.initializer}
    conv_node = model.graph.node[0]
    assert list(init_map[conv_node.input[1]].dims) == [16, 8, expect_k]
    attrs = {a.name: helper.get_attribute_value(a) for a in conv_node.attribute}
    assert list(attrs["kernel_shape"]) == [expect_k]
    assert list(attrs["pads"]) == expect_pads
    if expect_trimmed:
        assert "pos_w" not in init_map

    # Calling again is a clean no-op.
    assert rvc_boost.trim_static_pos_conv_embed(model.graph, seq_len=seq_len) == 0

    x = rng.standard_normal((1, 16, seq_len)).astype(dtype)
    ref_out = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    new_out = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    atol = 1e-2 if dtype is np.float16 else 1e-5
    rtol = 1e-2 if dtype is np.float16 else 1e-5
    np.testing.assert_allclose(new_out, ref_out, atol=atol, rtol=rtol)


def test_promote_1d_conv_islands_to_2d_propagates_contiguous_islands_and_matches_ort() -> None:
    rng = np.random.default_rng(19)
    w0 = (rng.standard_normal((8, 4, 3)) * 0.1).astype(np.float32)
    b0 = (rng.standard_normal((8,)) * 0.05).astype(np.float32)
    w_ct = (rng.standard_normal((8, 8, 4)) * 0.1).astype(np.float32)
    b_ct = (rng.standard_normal((8,)) * 0.05).astype(np.float32)
    w1 = (rng.standard_normal((4, 8, 3)) * 0.1).astype(np.float32)
    b1 = (rng.standard_normal((4,)) * 0.05).astype(np.float32)

    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["c0"], name="/dec/c0", kernel_shape=[3], pads=[1, 1], group=2),
        helper.make_node("LeakyRelu", ["c0"], ["lr0"], alpha=0.1, name="/dec/lr0"),
        helper.make_node(
            "ConvTranspose",
            ["lr0", "w_ct", "b_ct"],
            ["ct0"],
            name="/dec/ct0",
            kernel_shape=[4],
            strides=[2],
            pads=[1, 1],
        ),
        # Non-4D consumer forces ct0 materialization via Squeeze while ct0 stays 4D inside the island.
        helper.make_node("Transpose", ["ct0"], ["side_t"], perm=[0, 2, 1], name="/dec/side_t"),
        helper.make_node("Pad", ["ct0", "pad3d"], ["padded"], name="/dec/pad"),
        helper.make_node("Slice", ["padded", "sl_st", "sl_en", "sl_ax"], ["sliced"], name="/dec/slice"),
        helper.make_node("Split", ["sliced", "sp_sz"], ["sp_a", "sp_b"], axis=1, name="/dec/split"),
        helper.make_node("Tanh", ["sp_a"], ["th_a"], name="/dec/tanh"),
        helper.make_node("Sigmoid", ["sp_b"], ["sg_b"], name="/dec/sigmoid"),
        helper.make_node("Mul", ["th_a", "sg_b"], ["gated"], name="/dec/mul"),
        helper.make_node("Concat", ["gated", "gated"], ["cat"], axis=1, name="/dec/concat"),
        helper.make_node("Add", ["cat", "ct0"], ["res"], name="/dec/add"),
        helper.make_node("Conv", ["res", "w1", "b1"], ["y"], name="/dec/c1", kernel_shape=[3], pads=[1, 1]),
    ]
    inits = [
        numpy_helper.from_array(w0, name="w0"),
        numpy_helper.from_array(b0, name="b0"),
        numpy_helper.from_array(w_ct, name="w_ct"),
        numpy_helper.from_array(b_ct, name="b_ct"),
        numpy_helper.from_array(w1, name="w1"),
        numpy_helper.from_array(b1, name="b1"),
        numpy_helper.from_array(np.array([0, 0, 1, 0, 0, 1], dtype=np.int64), name="pad3d"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="sl_st"),
        numpy_helper.from_array(np.array([25], dtype=np.int64), name="sl_en"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="sl_ax"),
        numpy_helper.from_array(np.array([4, 4], dtype=np.int64), name="sp_sz"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "island_2d_test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 12])],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 24]),
                helper.make_tensor_value_info("side_t", TensorProto.FLOAT, [1, 24, 8]),
            ],
            initializer=inits,
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    onnx.checker.check_model(model)
    ref_bytes = model.SerializeToString()

    promoted = rvc_boost.promote_1d_conv_islands_to_2d(model)
    assert promoted == 3
    onnx.checker.check_model(model)

    init_map = {init.name: init for init in model.graph.initializer}
    assert "w0" not in init_map and "w_ct" not in init_map and "w1" not in init_map
    for node in model.graph.node:
        if node.op_type in ("Conv", "ConvTranspose"):
            assert len(init_map[node.input[1]].dims) == 4
    # Exactly 1 Unsqueeze at island entry and 2 boundary Squeezes (side_t + graph output y).
    assert sum(1 for n in model.graph.node if n.op_type == "Unsqueeze") == 1
    assert sum(1 for n in model.graph.node if n.op_type == "Squeeze") == 2

    # Idempotent on an already-2D graph.
    assert rvc_boost.promote_1d_conv_islands_to_2d(model) == 0

    x = rng.standard_normal((1, 8, 12)).astype(np.float32)
    ref_y, ref_side = ort.InferenceSession(ref_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x})
    new_y, new_side = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"x": x}
    )
    np.testing.assert_allclose(new_y, ref_y, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(new_side, ref_side, atol=1e-5, rtol=1e-5)


def test_promote_1d_conv_islands_to_2d_skips_external_initializers() -> None:
    rng = np.random.default_rng(23)
    w0 = (rng.standard_normal((4, 4, 3)) * 0.1).astype(np.float32)
    ext_tensor = onnx.TensorProto(name="ext_tbl", data_type=TensorProto.INT8, dims=[8, 4])
    ext_tensor.data_location = TensorProto.EXTERNAL
    ext_tensor.external_data.append(onnx.StringStringEntryProto(key="location", value="nonexistent_index.bin"))

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["x", "w0"], ["y"], name="/dec/c0", kernel_shape=[3], pads=[1, 1]),
                helper.make_node("Gather", ["ext_tbl", "idx"], ["g"], axis=0, name="/idx/gather"),
            ],
            "ext_init_island_test",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8]),
                helper.make_tensor_value_info("idx", TensorProto.INT64, [1]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8]),
                helper.make_tensor_value_info("g", TensorProto.INT8, [1, 4]),
            ],
            initializer=[numpy_helper.from_array(w0, name="w0"), ext_tensor],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )

    assert rvc_boost.promote_1d_conv_islands_to_2d(model) == 1
    init_map = {init.name: init for init in model.graph.initializer}
    assert init_map["ext_tbl"].data_location == TensorProto.EXTERNAL
    conv_node = next(n for n in model.graph.node if n.op_type == "Conv")
    assert len(init_map[conv_node.input[1]].dims) == 4


@pytest.mark.parametrize("gru_supported", [False, True])
def test_boost_openvino_gpu_unrolls_rmvpe_bigru_when_unsupported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gru_supported: bool,
) -> None:
    from typing import Any
    from unittest.mock import MagicMock

    from vcclient.device.data_types import DeviceConfig
    from vcclient.device.providers import openvino
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    seen_keys: list[dict[str, Any]] = []

    def _fake_resolve(key_payload: dict[str, Any], _builder: Any, **_kwargs: Any) -> Path:
        seen_keys.append(dict(key_payload))
        fake_path = tmp_path / "fused.onnx"
        fake_path.write_bytes(b"fake")
        return fake_path

    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
    fake_out = MagicMock()
    fake_out.shape = [5600]
    fake_sess.get_outputs.return_value = [fake_out]
    fake_pf_in = MagicMock()
    fake_pf_in.name = "prev_pitchf"
    fake_pf_in.shape = [1, 52]
    fake_sess.get_inputs.return_value = [fake_pf_in]

    dev = DeviceConfig(
        id=1,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_index=0,
        device_type="GPU",
        name="[OpenVINO] Mock GPU",
        metadata={"ov_device": "GPU"},
    )
    monkeypatch.setattr(openvino, "supports_openvino_gpu_gru", lambda _ov_dev: gru_supported)
    monkeypatch.setattr(rvc_boost, "resolve_or_build_cached_onnx", _fake_resolve)
    monkeypatch.setattr(
        DeviceConfig,
        "create_session",
        lambda *_args, **_kwargs: (fake_sess, ["OpenVINOExecutionProvider", "CPUExecutionProvider"], [{}, {}]),
    )

    dummy_file = tmp_path / "m.onnx"
    tiny_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["feats"], ["audio"])],
            "tiny_rvc",
            [
                helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "T", 768]),
                helper.make_tensor_value_info("p_len", TensorProto.INT64, [1]),
                helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "T"]),
                helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "T"]),
                helper.make_tensor_value_info("sid", TensorProto.INT64, [1]),
            ],
            [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "T"])],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    onnx.save(tiny_model, dummy_file)
    runner = rvc_boost.try_build_boost_fused_runner(
        device=dev,
        embedder_path=dummy_file,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=dummy_file,
        pitch_estimator_type="rmvpe",
        rvc_path=dummy_file,
        is_f0=True,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        sample_rate=40000,
        trim_plan=calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0),
        formant_shift=0.0,
    )
    assert runner is not None
    assert len(seen_keys) == 1
    assert seen_keys[0]["unroll_bigru"] is (not gru_supported)
