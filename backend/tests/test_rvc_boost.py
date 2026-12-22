from __future__ import annotations

import os
import time
from pathlib import Path

import faiss
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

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
        (True, 768, "rmvpe", 0.08, 0.40, 1.5),
        (True, 768, "rmvpe", 0.08, 0.40, -1.2),
        (False, 768, "rmvpe", 0.08, 0.40, 0.0),
        (False, 256, "rmvpe", 0.08, 0.40, 0.0),
        (True, 768, "rmvpe", 0.05, 0.01, 0.0),
        (True, 768, "fcpe", 0.05, 0.01, 0.0),
    ],
    ids=[
        "f0_768_rmvpe",
        "f0_256_rmvpe",
        "f0_768_fcpe",
        "f0_768_rmvpe_fs_pos",
        "f0_768_rmvpe_fs_neg",
        "nof0_768",
        "nof0_256",
        "f0_768_rmvpe_short_pad",
        "f0_768_fcpe_short_pad",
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
            index_ratio=0.75,  # Boost Mode must ignore index_ratio
            formant_shift=formant_shift,
            pitch_estimator=pitch_estimator,  # type: ignore[arg-type]
        )
    ]

    std_pipe = RVCPipeline(slot, device=0, extra_frame_sec=extra_sec, snapshot_getter=lambda: std_snap[0])
    boost_pipe = RVCPipeline(slot, device=0, extra_frame_sec=extra_sec, snapshot_getter=lambda: boost_snap[0])

    assert boost_pipe.boost_mode is True
    assert boost_pipe.index_data is None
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
            # Verify live formant_shift mutation on snapshot is ignored by Boost pipeline.
            boost_snap[0] = boost_snap[0].model_copy(update={"formant_shift": -2.5})
        std_out = std_pipe.run(ch, real_crossfade_sec=min(0.03, chunk_sec))
        boost_out = boost_pipe.run(ch, real_crossfade_sec=min(0.03, chunk_sec))
        assert boost_out.shape == std_out.shape
        assert np.all(np.isfinite(boost_out))
        np.testing.assert_allclose(boost_out, std_out, atol=2e-4, rtol=1e-4)

    boost_pipe.reset_buffers()
    assert boost_pipe.pitchf_buffer is None or not np.any(boost_pipe.pitchf_buffer)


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
    assert pipe.index_data is None
    assert pipe.trim_plan.dec_frames == 14
    out = pipe.run(np.full(1280, 0.2, dtype=np.float32), real_crossfade_sec=0.03)
    assert np.all(np.isfinite(out))


def test_boost_cpu_session_options_enable_spinning_only_for_fused_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str | None, bool]] = []
    from vcclient.device.providers import cpu as cpu_mod

    orig = cpu_mod.configure_cpu_session_options

    def spy(so, *, allow_spinning=False):
        seen.append((None, allow_spinning))
        return orig(so, allow_spinning=allow_spinning)

    monkeypatch.setattr(cpu_mod, "configure_cpu_session_options", spy)
    cpu_dev = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_index=0, device_type="CPU", name="CPU")

    so_std = cpu_dev._configure_session_options(patch_type="rvc")
    so_fused = cpu_dev._configure_session_options(patch_type="rvc_boost_fused")

    assert seen == [(None, False), (None, True)]
    assert so_std.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert so_fused.get_session_config_entry("session.intra_op.allow_spinning") == "1"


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
def test_boost_rvc_2x_normalizes_1d_and_3d_rvc_outputs(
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
    emb_out_frames = 26

    out_path = tmp_path / f"rvc2x_r{output_rank}_{'f0' if is_f0 else 'nof0'}.onnx"
    ref_path = tmp_path / f"rvc2x_ref_{'f0' if is_f0 else 'nof0'}.onnx"
    out_samples = rvc_boost._build_boost_rvc_2x_file(
        out_path,
        rvc_path=model_path,
        is_f0=is_f0,
        emb_out_frames=emb_out_frames,
        emb_channels=768,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
    )
    ref_samples = rvc_boost._build_boost_rvc_2x_file(
        ref_path,
        rvc_path=base_3d,
        is_f0=is_f0,
        emb_out_frames=emb_out_frames,
        emb_channels=768,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
    )
    assert out_samples == ref_samples > 0
    onnx.checker.check_model(str(out_path))

    rng = np.random.default_rng(1234)
    feats_50 = rng.standard_normal((1, emb_out_frames, 768), dtype=np.float32)
    p_len = np.array([trim_plan.enc_frames], dtype=np.int64)
    pitch = np.full((1, trim_plan.enc_frames), 120, dtype=np.int64)
    pitchf = np.full((1, trim_plan.enc_frames), 220.0, dtype=np.float32)

    def _run_1d(onnx_file: Path) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        out_meta = sess.get_outputs()
        assert len(out_meta) == 1
        assert out_meta[0].name == "audio_out"
        assert list(out_meta[0].shape) == [out_samples]
        out_buf = np.empty((out_samples,), dtype=np.float32)
        ov_out = ort.OrtValue.ortvalue_from_numpy(out_buf)
        io = sess.io_binding()
        io.bind_cpu_input("feats_50", feats_50)
        io.bind_cpu_input("p_len", p_len)
        if is_f0:
            io.bind_cpu_input("pitch", pitch)
            io.bind_cpu_input("pitchf", pitchf)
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
