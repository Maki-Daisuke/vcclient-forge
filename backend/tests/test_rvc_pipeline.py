from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event, get_ident

import faiss
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from tests.conftest import MinimalRvcOnnxModels
from vcclient.device import DeviceConfig
from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan
from vcclient.voice_changer import voice_changer_const
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.model_catalog import model_catalog_manager
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.vc_pipelines import rvc_pipeline
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import (
    MAX_FORMANT_SHIFT,
    WARMUP_ITERATIONS,
    RVCPipeline,
    _reconstruct_faiss_queries,
)


def _build_harmonic_formant_rvc_onnx(path: Path, *, sample_rate: int = 40000) -> Path:
    """Build a real ONNX F0 vocoder synthesizing harmonics 1..12 shaped by a fixed 1 kHz formant resonance."""
    upsample = sample_rate // 100
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "time", 768])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "time"])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "time"])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "samples"])

    harmonics = np.arange(1, 13, dtype=np.float32).reshape(12, 1)
    base_weights = np.where(harmonics == 1.0, 0.6, 1.0).astype(np.float32)
    is_fundamental = (harmonics == 1.0).astype(np.float32)
    is_overtone = (harmonics > 1.0).astype(np.float32)

    initializers = [
        helper.make_tensor("ax2", TensorProto.INT64, [1], [2]),
        helper.make_tensor("rep_up", TensorProto.INT64, [3], [1, 1, upsample]),
        helper.make_tensor("shape_2d", TensorProto.INT64, [2], [1, -1]),
        helper.make_tensor("shape_out", TensorProto.INT64, [3], [1, 1, -1]),
        helper.make_tensor("phase_step", TensorProto.FLOAT, [1], [float(2.0 * math.pi / sample_rate)]),
        helper.make_tensor("axis_1", TensorProto.INT32, [], [1]),
        helper.make_tensor("harmonics", TensorProto.FLOAT, [12, 1], harmonics.flatten().tolist()),
        helper.make_tensor("center_hz", TensorProto.FLOAT, [1], [1000.0]),
        helper.make_tensor("inv_bw", TensorProto.FLOAT, [1], [1.0 / 120.0]),
        helper.make_tensor("neg_half", TensorProto.FLOAT, [1], [-0.5]),
        helper.make_tensor("base_weights", TensorProto.FLOAT, [12, 1], base_weights.flatten().tolist()),
        helper.make_tensor("is_fund", TensorProto.FLOAT, [12, 1], is_fundamental.flatten().tolist()),
        helper.make_tensor("is_over", TensorProto.FLOAT, [12, 1], is_overtone.flatten().tolist()),
        helper.make_tensor("sum_axis0", TensorProto.INT64, [1], [0]),
        helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0]),
    ]

    nodes = [
        helper.make_node("ReduceMean", ["feats", "ax2"], ["feat_mean"], keepdims=0),
        helper.make_node("Cast", ["pitch"], ["pitch_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["p_len"], ["plen_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["feat_mean", "pitch_f"], ["aux_1"]),
        helper.make_node("Add", ["plen_f", "sid_f"], ["aux_2"]),
        helper.make_node("Mul", ["aux_1", "zero_f"], ["aux_1z"]),
        helper.make_node("Mul", ["aux_2", "zero_f"], ["aux_2z"]),
        helper.make_node("Add", ["pitchf", "aux_1z"], ["pf_t1"]),
        helper.make_node("Add", ["pf_t1", "aux_2z"], ["pf_clean"]),
        helper.make_node("Unsqueeze", ["pf_clean", "ax2"], ["pf_3d"]),
        helper.make_node("Tile", ["pf_3d", "rep_up"], ["pf_tiled"]),
        helper.make_node("Reshape", ["pf_tiled", "shape_2d"], ["f0_samples"]),
        helper.make_node("Mul", ["f0_samples", "phase_step"], ["dphase"]),
        helper.make_node("CumSum", ["dphase", "axis_1"], ["phase"]),
        helper.make_node("Mul", ["harmonics", "f0_samples"], ["h_freq"]),
        helper.make_node("Mul", ["harmonics", "phase"], ["h_phase"]),
        helper.make_node("Sin", ["h_phase"], ["h_sin"]),
        helper.make_node("Sub", ["h_freq", "center_hz"], ["dfreq"]),
        helper.make_node("Mul", ["dfreq", "inv_bw"], ["norm_df"]),
        helper.make_node("Mul", ["norm_df", "norm_df"], ["norm_sq"]),
        helper.make_node("Mul", ["norm_sq", "neg_half"], ["exp_arg"]),
        helper.make_node("Exp", ["exp_arg"], ["gauss"]),
        helper.make_node("Mul", ["is_fund", "base_weights"], ["fund_env"]),
        helper.make_node("Mul", ["is_over", "gauss"], ["over_env"]),
        helper.make_node("Add", ["fund_env", "over_env"], ["env"]),
        helper.make_node("Mul", ["env", "h_sin"], ["weighted_sin"]),
        helper.make_node("ReduceSum", ["weighted_sin", "sum_axis0"], ["summed_1d"], keepdims=1),
        helper.make_node("Reshape", ["summed_1d", "shape_out"], ["audio"]),
    ]
    graph = helper.make_graph(
        nodes,
        "harmonic_formant_rvc",
        [feats, p_len, pitch, pitchf, sid],
        [audio_out],
        initializer=initializers,
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


def _make_real_pipeline(
    models: MinimalRvcOnnxModels,
    *,
    is_f0: bool = True,
    emb_channels: int = 768,
    sample_rate: int = 40000,
    chunk_sec: float = 0.2,
    extra_frame_sec: float = 0.2,
    formant_shift: float = 0.0,
    index_file: Path | None = None,
    index_ratio: float = 0.0,
    model_file: Path | None = None,
    noise_gate: float = -100.0,
    device: DeviceConfig | int = 0,
) -> RVCPipeline:
    chosen_model = model_file or (
        (models.rvc_f0_768 if emb_channels == 768 else models.rvc_f0_256)
        if is_f0
        else (models.rvc_nof0_768 if emb_channels == 768 else models.rvc_nof0_256)
    )
    slot_info = RVCSlotInfo(
        slot_index=0,
        model_id="test-rvc-model",
        voice_changer_type="RVC",
        model_file=chosen_model,
        index_file=index_file,
        is_onnx=True,
        inferencer_type="onnxRVC" if is_f0 else "onnxRVCNono",
        is_f0=is_f0,
        sample_rate=sample_rate,
        emb_channels=emb_channels,
        pitch_estimator="rmvpe",
        version="v2.1" if emb_channels == 768 else "v1.1",
        chunk_sec=chunk_sec,
        formant_shift=formant_shift,
        index_ratio=index_ratio,
    )
    snapshot = SessionSnapshot(
        model_id="test-rvc-model",
        chunk_sec=chunk_sec,
        extra_frame_sec=extra_frame_sec,
        formant_shift=formant_shift,
        index_ratio=index_ratio,
        noise_gate=noise_gate,
    )
    return RVCPipeline(slot_info, device=device, extra_frame_sec=extra_frame_sec, snapshot_getter=lambda: snapshot)


@pytest.mark.parametrize("feature_extraction_fails", [False, True])
def test_cpu_standard_overlaps_pitch_and_joins_before_releasing_audio(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
    feature_extraction_fails: bool,
) -> None:
    pipeline = _make_real_pipeline(synthetic_rvc_modules, chunk_sec=0.08)
    audio = np.full(1280, 0.2, dtype=np.float32)
    pitch_started = Event()
    allow_pitch_to_finish = Event()
    features_finished = Event()
    estimate_raw = pipeline.pitch_estimator.estimate_raw
    extract_features = pipeline.embedder.extract_features
    pitch_threads: list[int] = []

    def blocked_estimate_raw(*args, **kwargs):
        pitch_threads.append(get_ident())
        pitch_started.set()
        assert allow_pitch_to_finish.wait(5)
        return estimate_raw(*args, **kwargs)

    def checked_extract_features(input_audio):
        assert pitch_started.wait(5)
        assert pitch_threads[-1] != get_ident()
        result = extract_features(input_audio)
        features_finished.set()
        if feature_extraction_fails:
            raise ValueError("feature extraction failed")
        return result

    monkeypatch.setattr(pipeline.pitch_estimator, "estimate_raw", blocked_estimate_raw)
    monkeypatch.setattr(pipeline.embedder, "extract_features", checked_extract_features)
    try:
        with ThreadPoolExecutor(max_workers=1) as converter:
            conversion = converter.submit(pipeline.run, audio, 0.03)
            try:
                assert features_finished.wait(5)
                with pytest.raises(TimeoutError):
                    conversion.result(timeout=0.05)
            finally:
                allow_pitch_to_finish.set()
            if feature_extraction_fails:
                with pytest.raises(ValueError, match="feature extraction failed"):
                    conversion.result(timeout=5)
            else:
                assert np.isfinite(conversion.result(timeout=5)).all()

        worker = pipeline._pitch_executor
        assert worker is not None
        pipeline.stop_pitch_worker()
        assert pipeline._pitch_executor is None
        with pytest.raises(RuntimeError, match="after shutdown"):
            worker.submit(estimate_raw, audio)

        monkeypatch.setattr(pipeline.embedder, "extract_features", extract_features)
        pipeline.reset_buffers()
        pipeline.run(audio, 0.03)
        assert pipeline._pitch_executor is not None and pipeline._pitch_executor is not worker
    finally:
        pipeline.stop_pitch_worker()


@pytest.mark.parametrize("uses_f0", [False, True], ids=["cpu-no-f0", "cuda-falls-back-to-cpu"])
def test_pitch_worker_is_only_used_with_selected_cpu_and_f0(
    synthetic_rvc_modules: MinimalRvcOnnxModels, monkeypatch: pytest.MonkeyPatch, uses_f0: bool
) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    device = DeviceConfig(id=1, canonical_id="cuda:0", provider="cuda") if uses_f0 else 0
    pipeline = _make_real_pipeline(synthetic_rvc_modules, device=device, is_f0=uses_f0, chunk_sec=0.08)
    pipeline.run(np.full(1280, 0.2, dtype=np.float32), 0.03)
    assert pipeline._pitch_executor is None


def test_warmup_runs_real_sessions_and_resets_buffers_including_on_error(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _make_real_pipeline(synthetic_rvc_modules, chunk_sec=0.2, extra_frame_sec=0.1)
    observed: list[np.ndarray] = []
    orig_run = pipeline.run
    iob_calls: dict[str, list[int]] = {"pitch": [], "embedder": [], "rvc": []}

    for label, comp in (
        ("pitch", pipeline.pitch_estimator),
        ("embedder", pipeline.embedder),
        ("rvc", pipeline.rvc),
    ):
        orig_iob = comp.onnx_session.run_with_iobinding

        def tracked_iob(iobinding, _orig=orig_iob, _lbl=label):
            iob_calls[_lbl].append(id(iobinding))
            return _orig(iobinding)

        monkeypatch.setattr(comp.onnx_session, "run_with_iobinding", tracked_iob)

    def tracked_run(audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        observed.append(audio.copy())
        out = orig_run(audio, real_crossfade_sec=real_crossfade_sec)
        pipeline.is_gate_open = False
        return out

    monkeypatch.setattr(pipeline, "run", tracked_run)
    pipeline.warmup()

    assert WARMUP_ITERATIONS == 3
    assert len(observed) == WARMUP_ITERATIONS
    for chunk in observed:
        assert chunk.shape == (3200,)
        assert chunk.dtype == np.float32
        assert float(np.max(np.abs(chunk))) > 0.05
    for label, comp in (
        ("pitch", pipeline.pitch_estimator),
        ("embedder", pipeline.embedder),
        ("rvc", pipeline.rvc),
    ):
        runner = getattr(comp, "_ort_runner")
        assert runner is not None
        assert runner.cached_shape_count == 1
        entry = next(iter(runner._cache.values()))
        assert entry.next_slot == 1
        assert iob_calls[label] == [id(entry.bindings[1]), id(entry.bindings[0])]
    assert bool(np.all(pipeline.audio_buffer == 0.0))
    assert pipeline.is_gate_open is True
    assert pipeline.noise_gate_below_threshold_samples == 0

    def failing_run(audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        del audio, real_crossfade_sec
        pipeline.audio_buffer.fill(42.0)
        pipeline.is_gate_open = False
        raise RuntimeError("Simulated inference engine failure")

    monkeypatch.setattr(pipeline, "run", failing_run)
    with pytest.raises(RuntimeError, match="Simulated inference engine failure"):
        pipeline.warmup()
    assert bool(np.all(pipeline.audio_buffer == 0.0))
    assert pipeline.is_gate_open is True


@pytest.mark.parametrize("search_fails", [False, True])
def test_warmup_tunes_faiss_threads_even_when_index_ratio_is_zero(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    search_fails: bool,
) -> None:
    index_src = faiss.IndexFlatL2(768)
    index_src.add(np.ones((32, 768), dtype=np.float32))
    index_path = tmp_path / "flat.index"
    index_path.write_bytes(bytes(faiss.serialize_index(index_src)))

    pipeline = _make_real_pipeline(
        synthetic_rvc_modules,
        chunk_sec=0.2,
        extra_frame_sec=0.1,
        index_file=index_path,
        index_ratio=0.0,
    )
    assert pipeline.index_data is not None

    active_threads = 8
    clock_ns = 0
    measurements: list[int] = []

    def set_threads(count: int) -> None:
        nonlocal active_threads
        active_threads = count

    def search(vectors: np.ndarray, top_k: int):
        nonlocal clock_ns
        assert vectors.shape == (10, 768)
        assert vectors.dtype == np.float32
        assert top_k == 1
        measurements.append(active_threads)
        if search_fails and active_threads == 2:
            raise RuntimeError("FAISS search failed")
        clock_ns += {1: 1_000_000, 2: 350_000, 4: 300_000, 6: 400_000}[active_threads]

    monkeypatch.setattr(pipeline.index_data, "search", search)
    monkeypatch.setattr(rvc_pipeline.os, "process_cpu_count", lambda: 6)
    monkeypatch.setattr(rvc_pipeline.faiss, "omp_get_max_threads", lambda: active_threads)
    monkeypatch.setattr(rvc_pipeline.faiss, "omp_set_num_threads", set_threads)
    monkeypatch.setattr(rvc_pipeline, "perf_counter_ns", lambda: clock_ns)

    pipeline.warmup()
    assert active_threads == 8
    if search_fails:
        assert pipeline._faiss_thread_count is None
        assert measurements == [1, 1, 1, 1, 2]
    else:
        assert pipeline._faiss_thread_count == 2
        pipeline.warmup()
        assert measurements == [1] * 4 + [2] * 4 + [4] * 4 + [6] * 4


def test_rvc_pipeline_reset_buffers_clears_streaming_state(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
) -> None:
    pipeline = _make_real_pipeline(synthetic_rvc_modules)
    pipeline.audio_buffer = np.ones(16384, dtype=np.float32)
    pipeline.pitchf_buffer = np.full((1, 8), 220.0, dtype=np.float32)
    pipeline.feature_buffer = np.ones((1, 8, 768), dtype=np.float32)
    pipeline.is_gate_open = False
    pipeline.noise_gate_below_threshold_samples = 3200

    pipeline.reset_buffers()

    assert pipeline.audio_buffer.dtype == np.float32
    assert pipeline.audio_buffer.shape == (16384,)
    assert not np.any(pipeline.audio_buffer)
    assert pipeline.pitchf_buffer is not None and pipeline.pitchf_buffer.shape == (1, 1)
    assert not np.any(pipeline.pitchf_buffer)
    assert pipeline.feature_buffer.shape == (1, 1, 768)
    assert not np.any(pipeline.feature_buffer)
    assert pipeline.is_gate_open is True
    assert pipeline.noise_gate_below_threshold_samples == 0


def test_pipeline_rejects_invalid_audio_contracts_and_handles_zero_crossfade(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
) -> None:
    pipeline = _make_real_pipeline(
        synthetic_rvc_modules,
        is_f0=False,
        sample_rate=16000,
        chunk_sec=0.25,
        extra_frame_sec=0.05,
    )

    with pytest.raises(ValueError, match="1d"):
        pipeline.run(np.zeros((1, 8), dtype=np.float32), real_crossfade_sec=0.0)
    with pytest.raises(TypeError, match="float32 or float64"):
        pipeline.run(np.zeros(8, dtype=np.int16), real_crossfade_sec=0.0)

    audio = np.full(4000, 0.2, dtype=np.float32)
    _, _, _, _, input_volume, _ = pipeline._generate_inputs(
        audio=audio,
        crossfade_overlap_sec=0.0,
        extra_frame_sec=0.02,
    )
    assert np.isfinite(input_volume)
    assert np.isclose(input_volume, 0.2, atol=1e-5)

    output = pipeline.run(audio, real_crossfade_sec=0.0)
    expected_samples = 4000 + int(0.012 * 16000)
    assert output.shape == (expected_samples,)
    assert bool(np.all(np.isfinite(output)))
    # Synthetic RVC vocoder outputs `mean(feats) + 0.05 = 0.2 + 0.05 = 0.25`, scaled by `sqrt(0.2)`.
    np.testing.assert_allclose(output, 0.25 * math.sqrt(0.2), atol=1e-3)


def test_volume_sqrt_scaling_and_nonfinite_output_sanitization(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _make_real_pipeline(
        synthetic_rvc_modules,
        is_f0=False,
        sample_rate=16000,
        chunk_sec=0.25,
        extra_frame_sec=0.05,
    )
    audio = np.full(4000, 0.25, dtype=np.float32)
    out = pipeline.run(audio, real_crossfade_sec=0.0)
    # Synthetic vocoder outputs `0.25 + 0.05 = 0.30`; `0.30 * sqrt(0.25) = 0.15`.
    np.testing.assert_allclose(out, 0.15, atol=1e-3)

    def nonfinite_infer(feats, feats_len, pitch_coarse, pitchf, sid, convert_length=None):
        del feats, feats_len, pitch_coarse, pitchf, sid
        ret = np.full(convert_length or 4192, 0.2, dtype=np.float32)
        ret[10:20] = np.nan
        ret[20:30] = np.inf
        ret[30:40] = -np.inf
        return ret

    monkeypatch.setattr(pipeline.rvc, "infer", nonfinite_infer)
    cleaned = pipeline.run(audio, real_crossfade_sec=0.0)
    assert bool(np.all(np.isfinite(cleaned)))
    assert bool(np.all(cleaned[10:40] == 0.0))
    assert bool(np.all(np.isfinite(np.square(cleaned))))


def test_formant_shift_target_frames_and_unwarped_history(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
) -> None:
    assert calculate_rvc_trim_plan(0.5, 0.34, max_formant_shift=MAX_FORMANT_SHIFT).enc_frames == 88
    chunk = np.full(8000, 0.2, dtype=np.float32)

    for shift in (-3.0, 0.0, 3.0):
        pipeline = _make_real_pipeline(
            synthetic_rvc_modules,
            is_f0=True,
            chunk_sec=0.5,
            extra_frame_sec=0.34,
            formant_shift=shift,
        )
        out = pipeline.run(chunk, real_crossfade_sec=0.03)
        assert pipeline.target_frames == 88
        assert pipeline.trim_plan.dec_frames == 66
        assert out.shape == (21680,)
        assert pipeline.feature_buffer.shape == (1, 88, 768)
        assert pipeline.pitchf_buffer is not None and pipeline.pitchf_buffer.shape == (1, 88)

    p_nof0_zero = _make_real_pipeline(
        synthetic_rvc_modules, is_f0=False, chunk_sec=0.5, extra_frame_sec=0.34, formant_shift=0.0
    )
    p_nof0_shift = _make_real_pipeline(
        synthetic_rvc_modules, is_f0=False, chunk_sec=0.5, extra_frame_sec=0.34, formant_shift=2.5
    )
    assert p_nof0_shift.target_frames == 88
    assert p_nof0_shift.trim_plan.dec_frames == 56
    np.testing.assert_allclose(
        p_nof0_shift.run(chunk, real_crossfade_sec=0.03),
        p_nof0_zero.run(chunk, real_crossfade_sec=0.03),
    )


def test_formant_shift_preserves_f0_and_shifts_formant_centroid_and_voicing_edges(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
) -> None:
    harmonic_onnx = _build_harmonic_formant_rvc_onnx(tmp_path / "harmonic_rvc.onnx", sample_rate=40000)
    chunk = np.full(8000, 0.2, dtype=np.float32)
    centroids: dict[float, float] = {}

    for shift in (-3.0, 0.0, 3.0):
        pipeline = _make_real_pipeline(
            synthetic_rvc_modules,
            is_f0=True,
            chunk_sec=0.5,
            extra_frame_sec=0.34,
            formant_shift=shift,
            model_file=harmonic_onnx,
        )
        out = pipeline.run(chunk, real_crossfade_sec=0.03)
        assert out.shape == (21680,)
        spectrum = np.abs(np.fft.rfft(out * np.hanning(out.shape[0])))
        freqs = np.fft.rfftfreq(out.shape[0], d=1.0 / 40000.0)
        f0_mask = (freqs >= 140.0) & (freqs <= 320.0)
        f0_peak = float(freqs[f0_mask][int(np.argmax(spectrum[f0_mask]))])
        # Synthetic RMVPE outputs 220 Hz on voiced audio; fundamental peak must remain ~220 Hz across shifts.
        assert f0_peak == pytest.approx(220.0, abs=4.0)
        formant_mask = (freqs >= 600.0) & (freqs <= 1600.0)
        weights = spectrum[formant_mask]
        centroids[shift] = float(np.sum(freqs[formant_mask] * weights) / np.sum(weights))

    assert centroids[-3.0] < centroids[0.0] - 100.0
    assert centroids[3.0] > centroids[0.0] + 100.0

    # Voiced/unvoiced boundary stays discrete in `_warp_formant_into` rather than interpolating toward 0 Hz.
    pipeline = _make_real_pipeline(synthetic_rvc_modules, is_f0=True, chunk_sec=0.5, extra_frame_sec=0.34)
    feats = np.ones((1, 58, 768), dtype=np.float32)
    pitch = np.concatenate([np.zeros(20, dtype=np.float32), np.full(38, 240.0, dtype=np.float32)])[np.newaxis, :]
    _, pitch_coarse, pitch_warped = pipeline._warp_formant_into(feats, pitch, 2.5, target_frames=69)
    nonzero = pitch_warped[pitch_warped > 0.0]
    assert nonzero.size > 0
    np.testing.assert_allclose(nonzero, 240.0 / (2.0 ** (2.5 / 12.0)), atol=1e-3)
    assert bool(np.all(pitch_coarse[pitch_warped == 0.0] == 1))


@pytest.mark.parametrize(
    ("dirname", "use_ivf", "num_vecs", "dim"),
    [
        ("plain", False, 3, 2),
        ("棗イロハ - UXAaArLBU43j", False, 300, 1024),
        ("ivf_dir", True, 128, 16),
    ],
)
def test_load_index_supports_unicode_paths_large_streams_and_ivf_direct_map(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    dirname: str,
    use_ivf: bool,
    num_vecs: int,
    dim: int,
) -> None:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((num_vecs, dim), dtype=np.float32)
    if use_ivf:
        source: faiss.Index = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 4)
        source.train(vectors)
    else:
        source = faiss.IndexFlatL2(dim)
    source.add(vectors)

    index_dir = tmp_path / dirname
    index_dir.mkdir(parents=True, exist_ok=True)
    index_file = index_dir / "model.index"
    index_file.write_bytes(bytes(faiss.serialize_index(source)))

    pipeline = _make_real_pipeline(synthetic_rvc_modules)
    loaded = pipeline._load_index(index_file)
    assert loaded.ntotal == num_vecs
    reconstructed = np.empty_like(vectors)
    loaded.reconstruct_batch(np.arange(num_vecs, dtype=np.int64), reconstructed)
    np.testing.assert_array_equal(reconstructed, vectors)


def test_load_index_errors_and_unmatched_key_fallback(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
) -> None:
    pipeline = _make_real_pipeline(synthetic_rvc_modules)
    with pytest.raises(RuntimeError):
        pipeline._load_index(tmp_path / "missing.index")

    corrupt_file = tmp_path / "corrupt.index"
    corrupt_file.write_bytes(b"not a valid faiss index")
    with pytest.raises(RuntimeError, match="Failed to load index"):
        pipeline._load_index(corrupt_file)

    vectors = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype=np.float32)
    index = faiss.IndexFlatL2(2)
    index.add(vectors)
    queries = np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]], dtype=np.float32)
    i_buf = np.array([[2], [-1], [0]], dtype=np.int64)
    dest = np.full((3, 2), np.nan, dtype=np.float32)
    _reconstruct_faiss_queries(index, int(index.ntotal), i_buf, queries, dest)
    np.testing.assert_array_equal(dest, np.array([[50.0, 60.0], [3.5, 4.5], [10.0, 20.0]], dtype=np.float32))


def test_pipeline_pitch_estimator_switch_and_dynamic_slot_info_sync(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_slot = RVCSlotInfo(
        slot_index=-1,
        model_id="test_model_99",
        voice_changer_type="RVC",
        model_file=synthetic_rvc_modules.rvc_f0_768,
        pitch_estimator="rmvpe",
        index_ratio=0.25,
    )
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", voice_changer_const.ModelDir)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {"test_model_99": initial_slot})

    pipeline = RVCPipeline(initial_slot, device=0, extra_frame_sec=0.1)
    assert pipeline.pitch_estimator_type == "rmvpe"
    assert pipeline.slot_info.index_ratio == 0.25

    pipeline.set_pitch_estimator_type("fcpe")
    assert pipeline.pitch_estimator_type == "fcpe"
    assert pipeline.pitch_estimator.get_info().pitch_estimator_type == "fcpe"

    updated_slot = initial_slot.model_copy(update={"pitch_estimator": "fcpe", "index_ratio": 0.75})
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {"test_model_99": updated_slot})
    assert pipeline.slot_info.index_ratio == 0.75
    assert pipeline.slot_info.pitch_estimator == "fcpe"
