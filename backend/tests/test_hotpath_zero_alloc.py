from __future__ import annotations

import gc
import math
import tracemalloc
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.crossfade_processor import CrossfadeProcessor
from vcclient.voice_changer.voice_change_manager.embedders.contentvec_onnx import ContentvecOnnx
from vcclient.voice_changer.voice_change_manager.local_voice_changer_interface import LocalVoiceChangerInterface
from vcclient.voice_changer.voice_change_manager.pitch_estimator.pitch_estimator import quantize_f0_mel_inplace
from vcclient.voice_changer.voice_change_manager.rnnoise_processor import RnnoiseProcessor
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import IO_RESAMPLER_CONVERTER, VoiceChanger


def _measure_peak_alloc_bytes(fn) -> int:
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


def _reference_quantize_f0(f0: np.ndarray) -> np.ndarray:
    f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    positive = f0_mel > 0.0
    f0_mel[positive] = (f0_mel[positive] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64)


def _reference_sola_apply(
    prev_rest: np.ndarray,
    prev_strength: np.ndarray,
    cur_strength: np.ndarray,
    audio_with_overlap: np.ndarray,
    output_size: int,
    crossfade_size: int,
    sola_search_frame: int,
) -> tuple[np.ndarray, np.ndarray]:
    cor_nom = np.convolve(
        audio_with_overlap[: crossfade_size + sola_search_frame],
        np.flip(prev_rest),
        "valid",
    )
    cor_den = np.sqrt(
        np.convolve(
            audio_with_overlap[: crossfade_size + sola_search_frame] ** 2,
            np.ones(crossfade_size),
            "valid",
        )
        + 0.001
    )
    sola_offset = int(np.argmax(cor_nom / cor_den))
    sola_end = sola_offset + output_size
    out = audio_with_overlap[sola_offset:sola_end].astype(np.float32)
    blended_prev = prev_rest * prev_strength
    out[:crossfade_size] = out[:crossfade_size] * cur_strength + blended_prev
    if sola_offset < sola_search_frame:
        offset = -1 * (sola_search_frame + crossfade_size - sola_offset)
        end = -1 * (sola_search_frame - sola_offset)
        next_prev = audio_with_overlap[offset:end].astype(np.float32).copy()
    else:
        next_prev = audio_with_overlap[-crossfade_size:].astype(np.float32).copy()
    return out, next_prev


@pytest.mark.parametrize(
    ("callback_name", "queue_attr", "channels", "gain"),
    [
        ("audio_output_callback", "out_queue", 1, 1.0),
        ("audio_output_callback", "out_queue", 2, 0.75),
        ("audio_monitor_callback", "monitor_queue", 2, 1.25),
    ],
)
def test_playback_callbacks_write_in_place_without_buffer_allocations(
    callback_name: str,
    queue_attr: str,
    channels: int,
    gain: float,
) -> None:
    snapshot = SessionSnapshot(model_id="test", output_gain=gain, realtime_output_status_enabled=True)
    interface = LocalVoiceChangerInterface()
    interface.vc = SimpleNamespace(_active_snapshot=snapshot)
    interface.split_length = 4
    q: Queue[np.ndarray] = Queue()
    setattr(interface, queue_attr, q)

    block = np.linspace(-0.5, 0.5, 480, dtype=np.float32)
    block.flags.writeable = False  # Must never mutate queued blocks (e.g. shared read-only preroll block)
    outdata = np.zeros((480, channels), dtype=np.float32)
    cb = getattr(interface, callback_name)

    # Warm up once
    q.put(block)
    cb(outdata, 480, None, None)

    q.put(block)
    peak_bytes = _measure_peak_alloc_bytes(lambda: cb(outdata, 480, None, None))

    expected = block * gain
    for ch in range(channels):
        np.testing.assert_allclose(outdata[:, ch], expected, atol=1e-6)
    # 480-frame stereo float32 copy previously allocated >= 3,840 bytes; 1D fast-loop stays < 1 KB.
    assert peak_bytes < 1024


def test_realtime_meter_energy_accumulator_matches_calc_vol_without_list_copies() -> None:
    snapshot = SessionSnapshot(
        model_id="test",
        input_gain=1.5,
        output_gain=0.8,
        realtime_output_status_enabled=True,
    )
    interface = LocalVoiceChangerInterface()
    interface.vc = SimpleNamespace(
        _active_snapshot=snapshot,
        convert_chunk_bulk=lambda _mono: (None, None),
    )
    interface.output_block_size = 480
    interface.split_length = 2
    emitted: list[dict[str, float]] = []
    interface.on("status", lambda _evt, data: emitted.append(data))

    rng = np.random.default_rng(10)
    in_blocks = [rng.uniform(-0.4, 0.4, (480, 1)).astype(np.float32) for _ in range(4)]
    out_blocks = [rng.uniform(-0.4, 0.4, 480).astype(np.float32) for _ in range(4)]
    outdata = np.zeros((480, 2), dtype=np.float32)

    for in_b, out_b in zip(in_blocks, out_blocks, strict=True):
        interface.out_queue.put(out_b)
        interface.audio_input_callback(in_b, 480, None, None)
        interface.audio_output_callback(outdata, 480, None, None)

    interface.calculate_and_send_realtime_output_status()
    assert len(emitted) == 1
    assert interface.input_volume_calculation_buffer == []
    assert interface.output_volume_calculation_buffer == []

    ref_in = np.concatenate([b[:, 0] * 1.5 for b in in_blocks])
    ref_out = np.concatenate([b * 0.8 for b in out_blocks])
    assert emitted[0]["inputRms"] == pytest.approx(interface.calc_vol(ref_in, 0.0), rel=1e-5)
    assert emitted[0]["outputRms"] == pytest.approx(interface.calc_vol(ref_out, 0.0), rel=1e-5)


@pytest.mark.parametrize(
    ("output_size", "crossfade_size", "sola_search"),
    [
        (4000, 1200, 480),
        (2000, 600, 240),
        (480, 80, 32),
    ],
)
def test_crossfade_processor_cumsum_sola_matches_reference_and_reuses_pool(
    output_size: int,
    crossfade_size: int,
    sola_search: int,
) -> None:
    rng = np.random.default_rng(42)
    processor = CrossfadeProcessor()
    total_in = output_size + crossfade_size + sola_search
    t = np.arange(total_in, dtype=np.float32)

    outputs: list[np.ndarray] = []
    ref_prev: np.ndarray | None = None
    for step in range(8):
        chunk = (
            0.5 * np.sin(2.0 * np.pi * (t + step * 17) / 67.0) + 0.15 * rng.standard_normal(total_in, dtype=np.float32)
        ).astype(np.float32)

        if step == 0:
            actual = processor.apply(chunk, output_size, crossfade_size, 0.0, 1.0, sola_search)
            ref_prev = np.zeros(crossfade_size, dtype=np.float32)
            expected, ref_prev = _reference_sola_apply(
                ref_prev,
                processor.np_prev_strength,
                processor.np_cur_strength,
                chunk,
                output_size,
                crossfade_size,
                sola_search,
            )
        else:
            assert ref_prev is not None
            expected, ref_prev = _reference_sola_apply(
                ref_prev,
                processor.np_prev_strength,
                processor.np_cur_strength,
                chunk,
                output_size,
                crossfade_size,
                sola_search,
            )
            if step == 7:
                holder: list[np.ndarray] = []
                peak = _measure_peak_alloc_bytes(
                    lambda: holder.append(processor.apply(chunk, output_size, crossfade_size, 0.0, 1.0, sola_search))
                )
                actual = holder[0]
                # Only cor_nom ((sola_search + 1) * 4 bytes) is allocated; output/ones/square buffers are 0.
                assert peak < (sola_search + 1) * 8 + 2048
            else:
                actual = processor.apply(chunk, output_size, crossfade_size, 0.0, 1.0, sola_search)

        np.testing.assert_allclose(actual, expected, atol=1e-5)
        outputs.append(actual)

    # All 8 pooled slots must hold distinct memory addresses so queued chunks do not alias.
    assert len({arr.ctypes.data for arr in outputs}) == 8


@pytest.mark.parametrize("chunk_size", [960, 4800, 1000])
def test_rnnoise_copy_output_false_matches_copied_and_preserves_readonly_input(chunk_size: int) -> None:
    rng = np.random.default_rng(2026)
    proc_ref = RnnoiseProcessor()
    proc_fast = RnnoiseProcessor()
    try:
        for step in range(4):
            raw = rng.normal(0.0, 0.08, chunk_size).astype(np.float32)
            raw_expected = raw.copy()
            raw.flags.writeable = False

            ref = proc_ref.process(raw, 48000, copy_output=True)
            if step == 3 and chunk_size % 480 == 0:
                holder: list[np.ndarray] = []
                peak = _measure_peak_alloc_bytes(
                    lambda: holder.append(proc_fast.process(raw, 48000, copy_output=False))
                )
                fast = holder[0]
                assert peak < 512
            else:
                fast = proc_fast.process(raw, 48000, copy_output=False)

            np.testing.assert_array_equal(raw, raw_expected)
            np.testing.assert_allclose(fast, ref, atol=1e-7)
    finally:
        proc_ref.close()
        proc_fast.close()


@pytest.mark.parametrize("packet_size", [480, 2048])
def test_rnnoise_process_streaming_steady_state_zero_alloc(packet_size: int) -> None:
    rng = np.random.default_rng(2027)
    proc = RnnoiseProcessor()
    try:
        for step in range(6):
            raw = rng.normal(0.0, 0.05, packet_size).astype(np.float32)
            raw.flags.writeable = False
            if step == 5:
                peak = _measure_peak_alloc_bytes(lambda: proc.process_streaming(raw, 48000, copy_output=False))
                assert peak < 512
            else:
                proc.process_streaming(raw, 48000, copy_output=False)
    finally:
        proc.close()


@pytest.mark.parametrize("enable_noise_suppression", [False, True])
def test_convert_chunk_bulk_accumulates_readonly_views_without_quadratic_concat(
    enable_noise_suppression: bool,
) -> None:
    vc = VoiceChanger()
    ref_rnnoise = RnnoiseProcessor()
    try:
        vc._active_snapshot = SessionSnapshot(
            model_id="test-bulk",
            enable_noise_suppression=enable_noise_suppression,
            enable_performance_monitor=False,
            realtime_process_status_enabled=False,
        )
        vc.vc_info.bulk_process_start_flag = True
        vc.vc_info.monitor_enabled = False
        vc.input_sample_rate = 48000
        vc.reset_client_stream_buffers()

        vc.vc_pipeline = SimpleNamespace(get_chunk_sec=lambda: 0.5)  # type: ignore[assignment]

        full_signal = np.linspace(-0.2, 0.2, 24000, dtype=np.float32)
        raw_packets = [full_signal[i : i + 480].tobytes() for i in range(0, 24000, 480)]

        # Prime internal staging buffer (and RNNoise work buffer when enabled) on block 0
        first_view = np.frombuffer(raw_packets[0], dtype=np.float32)
        vc._accumulate_bulk_input(first_view, 24000)
        assert vc._bulk_in_buf is not None
        staging_ptr = vc._bulk_in_buf.ctypes.data
        rnnoise_work_ptr = vc.rnnoise_processor._work_buf.ctypes.data if enable_noise_suppression else None

        # Blocks 1..48 accumulate into pre-allocated staging buffer without reallocating
        for pkt in raw_packets[1:49]:
            vc._accumulate_bulk_input(np.frombuffer(pkt, dtype=np.float32), 24000)
            assert vc._bulk_in_buf.ctypes.data == staging_ptr
            assert vc.waveform_rest.base is vc._bulk_in_buf
            if rnnoise_work_ptr is not None:
                assert vc.rnnoise_processor._work_buf.ctypes.data == rnnoise_work_ptr
        assert len(vc.waveform_rest) == 49 * 480
        assert vc.convert_chunk_bulk_queue_in.empty()

        # Block 49 completes the 24,000-sample chunk
        vc._accumulate_bulk_input(np.frombuffer(raw_packets[49], dtype=np.float32), 24000)
        assert len(vc.waveform_rest) == 0
        assembled = vc.convert_chunk_bulk_queue_in.get_nowait()
        if enable_noise_suppression:
            expected = ref_rnnoise.process(full_signal, 48000)
            assert float(np.max(np.abs(assembled - expected))) == 0.0
        else:
            np.testing.assert_array_equal(assembled, full_signal)

        # Callback ingress (`convert_chunk_bulk`) reuses the pre-allocated 16-slot pool without reallocating
        vc.convert_chunk_bulk(first_view)
        assert vc._prep_subchunk_pool is not None
        pool_ref = vc._prep_subchunk_pool
        pool_ptrs = {slot.ctypes.data for slot in pool_ref}
        for pkt in raw_packets[1:11]:
            vc.convert_chunk_bulk(np.frombuffer(pkt, dtype=np.float32))
            assert vc._prep_subchunk_pool is pool_ref

        queued_ptrs: list[int] = []
        for idx in range(11):
            sub = vc._prep_queue_in.get_nowait()
            assert sub is not None
            assert sub.ctypes.data in pool_ptrs
            queued_ptrs.append(sub.ctypes.data)
            np.testing.assert_array_equal(sub, np.frombuffer(raw_packets[idx], dtype=np.float32))
        assert len(set(queued_ptrs)) == 11
    finally:
        vc.vc_info.bulk_process_start_flag = False
        vc.rnnoise_processor.close()
        ref_rnnoise.close()


def test_unity_ratio_resamplers_bypass_libsamplerate() -> None:
    vc = VoiceChanger()
    try:
        vc.vc_info.resample_ratio_in = 1.0
        vc.vc_info.resample_ratio_out = 1.0
        vc.vc_info.resample_ratio_monitor = 1.0
        vc.vc_info.resample_ratio_pass_through_in_out = 1.0
        vc.vc_info.resample_ratio_pass_through_in_monitor = 1.0

        fail = MagicMock(side_effect=AssertionError("libsamplerate should be bypassed when ratio == 1.0"))
        vc.resampler_in = SimpleNamespace(process=fail)  # type: ignore[assignment]
        vc.resampler_out = SimpleNamespace(process=fail)  # type: ignore[assignment]
        vc.resampler_monitor = SimpleNamespace(process=fail)  # type: ignore[assignment]

        samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        assert vc._exec_resample_in(samples) is samples
        assert vc._exec_resample_out(samples) is samples
        assert vc._exec_resample_monitor(samples) is samples
        assert vc._exec_resample_pass_through_in_out(samples) is samples
        assert vc._exec_resample_pass_through_in_monitor(samples) is samples
    finally:
        vc.rnnoise_processor.close()


def test_io_resamplers_use_sinc_medium_on_init_and_rate_update() -> None:
    assert IO_RESAMPLER_CONVERTER == "sinc_medium"
    in_chunk = np.zeros(3840, dtype=np.float32)  # 80 ms @ 48 kHz
    out_chunk = np.zeros(3200, dtype=np.float32)  # 80 ms @ 40 kHz
    vc = VoiceChanger()
    try:
        assert vc.resampler_in.process(in_chunk, 16000 / 48000, end_of_input=False).shape[0] == 1234
        assert vc.resampler_out.process(out_chunk, 48000 / 40000, end_of_input=False).shape[0] == 3784
        assert vc.resampler_monitor.process(out_chunk, 48000 / 40000, end_of_input=False).shape[0] == 3784

        vc.vc_info.slot_index = 0
        vc.vc_info.input_sample_rate = 48000
        vc.vc_info.output_sample_rate = 48000
        vc.vc_info.monitor_sample_rate = 48000
        vc.vc_info.vc_input_sample_rate = 16000
        vc.vc_info.vc_output_sample_rate = 40000
        vc._set_io_sample_rate()

        assert vc.resampler_in.process(in_chunk, 16000 / 48000, end_of_input=False).shape[0] == 1234
        assert vc.resampler_out.process(out_chunk, 48000 / 40000, end_of_input=False).shape[0] == 3784
        assert vc.resampler_monitor.process(out_chunk, 48000 / 40000, end_of_input=False).shape[0] == 3784
    finally:
        vc.rnnoise_processor.close()


def test_quantize_f0_mel_inplace_matches_reference_across_full_range() -> None:
    f0 = np.array(
        [[-25.0, 0.0, 12.5, 49.999, 50.0, 50.001, 110.0, 220.0, 440.0, 880.0, 1100.0, 2500.0]], dtype=np.float32
    )
    mel_scratch = np.empty_like(f0, dtype=np.float64)
    coarse_out = np.empty_like(f0, dtype=np.int64)

    quantize_f0_mel_inplace(f0, mel_scratch, coarse_out)
    peak = _measure_peak_alloc_bytes(lambda: quantize_f0_mel_inplace(f0, mel_scratch, coarse_out))

    np.testing.assert_array_equal(coarse_out, _reference_quantize_f0(f0.astype(np.float64)))
    assert peak < 512


@pytest.mark.parametrize(("layer", "expected_channels"), [(9, 256), (12, 768)])
def test_contentvec_requests_only_needed_output_tensor(
    minimal_rvc_onnx_models,
    layer: int,
    expected_channels: int,
) -> None:
    embedder = ContentvecOnnx().load_model(minimal_rvc_onnx_models.embedder, device=0, layer=layer)
    assert isinstance(embedder, ContentvecOnnx)

    audio = np.full(3280, 0.25, dtype=np.float32)
    cold = embedder.extract_features(audio)
    assert cold.shape == (1, 10, expected_channels)
    peak = _measure_peak_alloc_bytes(lambda: embedder.extract_features(audio))

    assert peak < 1024


def test_rvc_pipeline_sliding_buffer_and_faiss_blending_match_reference(
    synthetic_rvc_modules,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import faiss

    from vcclient.voice_changer.session_manager.data_types import SessionSnapshot

    rng = np.random.default_rng(1234)
    vectors = rng.standard_normal((160, 256), dtype=np.float32)
    quantizer = faiss.IndexFlatL2(256)
    index = faiss.IndexIVFFlat(quantizer, 256, 4)
    index.train(vectors)
    index.add(vectors)
    index_path = tmp_path / "ivf_256.index"
    index_path.write_bytes(bytes(faiss.serialize_index(index)))

    slot_info = RVCSlotInfo(
        slot_index=0,
        model_id="test_m",
        voice_changer_type="RVC",
        inferencer_type="onnxRVCNono",
        model_file=synthetic_rvc_modules.rvc_nof0_256,
        index_file=index_path,
        is_f0=False,
        sample_rate=40000,
        emb_channels=256,
        index_ratio=0.6,
        chunk_sec=0.2,
    )
    snapshot = SessionSnapshot(
        model_id="test_m",
        extra_frame_sec=0.2,
        noise_gate=-100.0,
        pitch_shift=0,
        index_ratio=0.6,
        formant_shift=0.0,
        chunk_sec=0.2,
        pitch_estimator="rmvpe",
    )
    pipeline = RVCPipeline(slot_info, device=0, extra_frame_sec=0.2, snapshot_getter=lambda: snapshot)
    assert pipeline.index_data is not None

    captured_raw_feats: list[np.ndarray] = []
    captured_feats_in: list[np.ndarray] = []
    capture_enabled = True
    orig_extract = pipeline.embedder.extract_features
    orig_infer = pipeline.rvc.infer

    def spy_extract(audio: np.ndarray) -> np.ndarray:
        out = orig_extract(audio)
        if capture_enabled:
            captured_raw_feats.append(out.copy())
        return out

    def spy_infer(feats, feats_len, pitch_coarse, pitchf, sid, convert_length=None):
        if capture_enabled:
            captured_feats_in.append(feats.copy())
        return orig_infer(feats, feats_len, pitch_coarse, pitchf, sid, convert_length=convert_length)

    monkeypatch.setattr(pipeline.embedder, "extract_features", spy_extract)
    monkeypatch.setattr(pipeline.rvc, "infer", spy_infer)

    chunks = [rng.uniform(0.05, 0.35, 3200).astype(np.float32) for _ in range(5)]
    pipeline.run(chunks[0], real_crossfade_sec=0.03)
    ptr_after_first = pipeline.audio_buffer.ctypes.data
    pipeline.run(chunks[1], real_crossfade_sec=0.03)
    assert pipeline.audio_buffer.ctypes.data == ptr_after_first

    assert pipeline._faiss_history_buf is not None
    prev_hist_ref = pipeline._faiss_history_buf.copy()
    prev_valid_bits = pipeline._faiss_valid_bits
    prev_valid_ref = np.array(
        [bool((prev_valid_bits >> i) & 1) for i in range(prev_hist_ref.shape[0])],
        dtype=np.bool_,
    )
    pipeline.run(chunks[2], real_crossfade_sec=0.03)
    assert pipeline.audio_buffer.ctypes.data == ptr_after_first

    raw_f = captured_raw_feats[2]
    latest_len = round(3200 / 320)
    rem = raw_f.shape[1] - latest_len
    _, ix_ref = pipeline.index_data.search(raw_f[0, -latest_len:, :], 1)
    retrieved_prefix = np.where(
        prev_valid_ref[latest_len:, np.newaxis],
        prev_hist_ref[latest_len:],
        raw_f[0, :rem],
    )
    retrieved_ref = np.concatenate([retrieved_prefix, vectors[ix_ref.squeeze()]], axis=0)
    blended_ref = retrieved_ref[np.newaxis, :] * 0.6 + 0.4 * raw_f
    upsampled_ref = np.repeat(blended_ref, 2, axis=1)
    expected_feats_in = upsampled_ref[:, -pipeline.target_frames :, :]

    np.testing.assert_allclose(captured_feats_in[2], expected_feats_in, atol=1e-6)

    # Steady-state real ORT + FAISS direct-map reconstruct_batch must not allocate a per-chunk feature matrix.
    # Pin OpenMP threads to 1 so concurrent FAISS worker threads do not add nondeterministic 928 B transient peaks.
    capture_enabled = False
    orig_omp_threads = faiss.omp_get_max_threads()
    was_gc_enabled = gc.isenabled()
    if was_gc_enabled:
        gc.disable()
    faiss.omp_set_num_threads(1)
    try:
        pipeline.run(chunks[3], real_crossfade_sec=0.03)
        peak = _measure_peak_alloc_bytes(lambda: pipeline.run(chunks[4], real_crossfade_sec=0.03))
    finally:
        faiss.omp_set_num_threads(orig_omp_threads)
        if was_gc_enabled:
            gc.enable()
    assert peak < 6144


def test_rvc_pipeline_f0_rolling_history_steady_state_zero_alloc(synthetic_rvc_modules) -> None:
    from vcclient.voice_changer.session_manager.data_types import SessionSnapshot

    rng = np.random.default_rng(7)
    slot_info = RVCSlotInfo(
        slot_index=0,
        model_id="test_f0_alloc",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        model_file=synthetic_rvc_modules.rvc_f0_768,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
    )
    snapshot = SessionSnapshot(
        model_id="test_f0_alloc",
        extra_frame_sec=0.4,
        noise_gate=-100.0,
        pitch_shift=3,
        index_ratio=0.0,
        formant_shift=0.0,
        chunk_sec=0.08,
        pitch_estimator="rmvpe",
    )
    pipeline = RVCPipeline(slot_info, device=0, extra_frame_sec=0.4, snapshot_getter=lambda: snapshot)
    chunks = [rng.uniform(0.05, 0.35, 1280).astype(np.float32) for _ in range(4)]

    for ch in chunks[:3]:
        pipeline.run(ch, real_crossfade_sec=0.03)
    peak = _measure_peak_alloc_bytes(lambda: pipeline.run(chunks[3], real_crossfade_sec=0.03))
    assert peak < 6144


def test_rvc_pipeline_boost_fused_steady_state_zero_alloc(
    synthetic_rvc_modules,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_rvc_progressive_trim import _build_structured_rvc_onnx
    from vcclient.device import rvc_boost
    from vcclient.voice_changer.session_manager.data_types import SessionSnapshot

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "boost_cache")
    model_path = _build_structured_rvc_onnx(tmp_path / "boost_alloc.onnx", is_f0=True, channels=768, upsample_rate=400)
    rng = np.random.default_rng(11)
    slot_info = RVCSlotInfo(
        slot_index=0,
        model_id="test_boost_alloc",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        model_file=model_path,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
    )
    snapshot = SessionSnapshot(
        model_id="test_boost_alloc",
        extra_frame_sec=0.4,
        boost_mode=True,
        noise_gate=-100.0,
        pitch_shift=3,
        index_ratio=0.0,
        formant_shift=0.0,
        chunk_sec=0.08,
        pitch_estimator="rmvpe",
    )
    pipeline = RVCPipeline(slot_info, device=0, extra_frame_sec=0.4, snapshot_getter=lambda: snapshot)
    assert pipeline._boost_fused_runner is not None
    chunks = [rng.uniform(0.05, 0.35, 1280).astype(np.float32) for _ in range(4)]

    for ch in chunks[:3]:
        pipeline.run(ch, real_crossfade_sec=0.03)
    peak = _measure_peak_alloc_bytes(lambda: pipeline.run(chunks[3], real_crossfade_sec=0.03))
    assert peak < 6144
