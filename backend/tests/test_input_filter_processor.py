from __future__ import annotations

import gc
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from vcclient.voice_changer.voice_change_manager.input_filter_processor import InputFilterProcessor
from vcclient.voice_changer.voice_change_manager.vc_pipelines.vc_pipeline import VCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


class _StubPipeline(VCPipeline):
    def get_gpu_device_id(self) -> int:
        return 0

    def set_pitch_estimator_type(self, pitch_estimator_type: str) -> None:
        return None

    def get_pitch_estimator_type(self) -> str:
        return "rmvpe"

    def get_input_sample_rate(self) -> int:
        return 16000

    def get_output_sample_rate(self) -> int:
        return 48000

    def get_input_bitdepth(self):
        return np.float32

    def get_output_bitdepth(self):
        return np.float32

    def get_chunk_sec(self) -> float:
        return 0.1

    def needs_crossfade(self) -> bool:
        return False

    def get_pipeline_info(self):
        return None

    def run(self, audio: np.ndarray, real_crossfade_sec: float = 0.0) -> np.ndarray:
        return np.zeros(4800, dtype=np.float32)


def _make_snapshot(
    *,
    enable_high_pass_filter: bool,
    high_pass_filter_cutoff: float = 100.0,
    enable_low_pass_filter: bool,
    low_pass_filter_cutoff: float = 8000.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_id="filter-test-model",
        compute_device_id=0,
        input_mode="client",
        audio_monitor_device_index=-1,
        input_pitch_shift=0,
        enable_noise_suppression=False,
        enable_high_pass_filter=enable_high_pass_filter,
        high_pass_filter_cutoff=high_pass_filter_cutoff,
        enable_low_pass_filter=enable_low_pass_filter,
        low_pass_filter_cutoff=low_pass_filter_cutoff,
        noise_gate=-100.0,
        pass_through=True,
        recording=False,
        enable_performance_monitor=False,
        realtime_process_status_enabled=False,
    )


@pytest.mark.parametrize(
    ("enable_hpf", "enable_lpf"),
    [
        (True, False),
        (False, True),
        (True, True),
    ],
    ids=["hpf_only", "lpf_only", "hpf_and_lpf"],
)
@pytest.mark.parametrize("chunk_size", [240, 960, 4800], ids=["5ms", "20ms", "100ms"])
def test_streaming_chunks_match_continuous_single_buffer_without_boundary_steps(
    enable_hpf: bool,
    enable_lpf: bool,
    chunk_size: int,
) -> None:
    sample_rate = 48000
    total_samples = 24000
    t = np.arange(total_samples, dtype=np.float32) / sample_rate
    signal_full = (
        0.12
        + 0.15 * np.sin(2.0 * np.pi * 35.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t + 0.4)
        + 0.10 * np.sin(2.0 * np.pi * 14000.0 * t + 1.1)
    ).astype(np.float32)

    ref_filter = InputFilterProcessor()
    expected = ref_filter.process(
        signal_full,
        input_sample_rate=sample_rate,
        enable_high_pass=enable_hpf,
        high_cutoff=120.0,
        enable_low_pass=enable_lpf,
        low_cutoff=6000.0,
    )
    assert expected.dtype == np.float32

    stream_filter = InputFilterProcessor()
    chunks_out: list[np.ndarray] = []
    for offset in range(0, total_samples, chunk_size):
        chunk_out = stream_filter.process(
            signal_full[offset : offset + chunk_size],
            input_sample_rate=sample_rate,
            enable_high_pass=enable_hpf,
            high_cutoff=120.0,
            enable_low_pass=enable_lpf,
            low_cutoff=6000.0,
        )
        assert chunk_out.dtype == np.float32
        chunks_out.append(chunk_out)

    actual = np.concatenate(chunks_out)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("enable_hpf", "high_hz", "enable_lpf", "low_hz", "expect_low_attenuated", "expect_high_attenuated"),
    [
        (True, 50.0, False, 12000.0, True, False),
        (True, 120.0, False, 12000.0, True, False),
        (False, 100.0, True, 4000.0, False, True),
        (True, 120.0, True, 4000.0, True, True),
    ],
    ids=["hpf_50hz_low_pole_stability", "hpf_120hz", "lpf_4000hz", "band_120_4000hz"],
)
def test_frequency_response_and_low_cutoff_float32_stability(
    enable_hpf: bool,
    high_hz: float,
    enable_lpf: bool,
    low_hz: float,
    expect_low_attenuated: bool,
    expect_high_attenuated: bool,
) -> None:
    sample_rate = 48000
    n = 48000  # 1.0 s; inspect final 0.5 s steady-state response
    t = np.arange(n, dtype=np.float32) / sample_rate
    low_comp = (0.25 + 0.20 * np.sin(2.0 * np.pi * 15.0 * t)).astype(np.float32)
    voice_comp = (0.20 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    high_comp = (0.20 * np.sin(2.0 * np.pi * 15000.0 * t)).astype(np.float32)

    proc = InputFilterProcessor()
    out_low = proc.process(
        low_comp,
        input_sample_rate=sample_rate,
        enable_high_pass=enable_hpf,
        high_cutoff=high_hz,
        enable_low_pass=enable_lpf,
        low_cutoff=low_hz,
    )
    proc.reset()
    out_voice = proc.process(
        voice_comp,
        input_sample_rate=sample_rate,
        enable_high_pass=enable_hpf,
        high_cutoff=high_hz,
        enable_low_pass=enable_lpf,
        low_cutoff=low_hz,
    )
    proc.reset()
    out_high = proc.process(
        high_comp,
        input_sample_rate=sample_rate,
        enable_high_pass=enable_hpf,
        high_cutoff=high_hz,
        enable_low_pass=enable_lpf,
        low_cutoff=low_hz,
    )

    for arr in (out_low, out_voice, out_high):
        assert arr.dtype == np.float32
        assert bool(np.all(np.isfinite(arr)))

    tail = slice(n // 2, n)
    voice_rms = float(np.sqrt(np.mean(np.square(out_voice[tail]))))
    expected_voice_rms = 0.20 / np.sqrt(2.0)
    assert abs(voice_rms - expected_voice_rms) < 0.005

    low_rms = float(np.sqrt(np.mean(np.square(out_low[tail]))))
    if expect_low_attenuated:
        assert low_rms < 0.005
    else:
        assert low_rms > 0.25

    high_rms = float(np.sqrt(np.mean(np.square(out_high[tail]))))
    if expect_high_attenuated:
        assert high_rms < 0.005
    else:
        assert abs(high_rms - expected_voice_rms) < 0.01


def test_voice_changer_live_filter_transitions_preserve_active_stage_and_reset_cleanly() -> None:
    vc = VoiceChanger()
    stub = _StubPipeline()
    try:
        # 1. Start with HPF enabled on a signal with strong +0.30 DC offset + 440 Hz tone.
        vc.configure_for_session(
            _make_snapshot(enable_high_pass_filter=True, high_pass_filter_cutoff=100.0, enable_low_pass_filter=False),
            stub,
            input_sample_rate=48000,
            output_sample_rate=48000,
            monitor_sample_rate=None,
        )
        t1 = np.arange(4800, dtype=np.float32) / 48000.0
        t2 = np.arange(4800, 9600, dtype=np.float32) / 48000.0
        chunk1 = (0.30 + 0.10 * np.sin(2.0 * np.pi * 440.0 * t1)).astype(np.float32)
        chunk2 = (0.30 + 0.10 * np.sin(2.0 * np.pi * 440.0 * t2)).astype(np.float32)

        out1, _ = vc._convert_chunk(chunk1)
        assert vc.input_filter_processor._zi_high is not None
        assert vc.input_filter_processor._zi_low is None
        assert abs(float(np.mean(out1[2400:]))) < 0.01

        # 2. Toggle LPF ON mid-stream: HPF delay state stays intact without a DC step jump at chunk2[0].
        vc.apply_live_snapshot(
            _make_snapshot(
                enable_high_pass_filter=True,
                high_pass_filter_cutoff=100.0,
                enable_low_pass_filter=True,
                low_pass_filter_cutoff=8000.0,
            )
        )
        out2, _ = vc._convert_chunk(chunk2)
        assert vc.input_filter_processor._zi_high is not None
        assert vc.input_filter_processor._zi_low is not None
        assert float(np.max(np.abs(out2))) < 0.13

        # 3. Disable both filters -> state clears so future re-enable starts clean.
        vc.apply_live_snapshot(_make_snapshot(enable_high_pass_filter=False, enable_low_pass_filter=False))
        out3, _ = vc._convert_chunk(chunk2)
        assert vc.input_filter_processor._zi_high is None
        assert vc.input_filter_processor._zi_low is None
        np.testing.assert_allclose(out3, chunk2, rtol=1e-6, atol=1e-6)

        # 4. 16 kHz input session with disabled HPF cutoff > Nyquist (8 kHz) still configures & runs LPF cleanly.
        vc.configure_for_session(
            _make_snapshot(
                enable_high_pass_filter=False,
                high_pass_filter_cutoff=9000.0,
                enable_low_pass_filter=True,
                low_pass_filter_cutoff=12000.0,
            ),
            stub,
            input_sample_rate=16000,
            output_sample_rate=16000,
            monitor_sample_rate=None,
        )
        t16 = np.arange(1600, dtype=np.float32) / 16000.0
        chunk_16k = (0.15 * np.sin(2.0 * np.pi * 440.0 * t16)).astype(np.float32)
        out_16k, _ = vc._convert_chunk(chunk_16k)
        assert out_16k.dtype == np.float32
        assert vc.input_filter_processor._zi_low is not None

        vc.reset_client_stream_buffers()
        assert vc.input_filter_processor._zi_high is None
        assert vc.input_filter_processor._zi_low is None
    finally:
        vc.rnnoise_processor.close()


def test_sosfilt_steady_state_stays_float32_single_buffer_budget() -> None:
    proc = InputFilterProcessor()
    x = (0.1 * np.sin(2.0 * np.pi * 440.0 * np.arange(4800, dtype=np.float32) / 48000.0)).astype(np.float32)
    proc.process(
        x,
        input_sample_rate=48000,
        enable_high_pass=True,
        high_cutoff=100.0,
        enable_low_pass=True,
        low_cutoff=12000.0,
    )

    was_gc_enabled = gc.isenabled()
    if was_gc_enabled:
        gc.disable()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        out = proc.process(
            x,
            input_sample_rate=48000,
            enable_high_pass=True,
            high_cutoff=100.0,
            enable_low_pass=True,
            low_cutoff=12000.0,
        )
        _, peak = tracemalloc.get_traced_memory()
        peak_delta = max(0, peak - before)
    finally:
        if not was_tracing:
            tracemalloc.stop()
        if was_gc_enabled:
            gc.enable()

    assert out.dtype == np.float32
    # 4800 float32 samples = 19,200 bytes; single-pass float32 sosfilt must stay under 24 KiB (vs ~110 KiB for filtfilt)
    assert peak_delta < 24576
