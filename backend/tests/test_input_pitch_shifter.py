from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vcclient.voice_changer.data_types.voice_changer_data_types import PipelineInfo
from vcclient.voice_changer.voice_change_manager.input_pitch_shifter import (
    MAX_INPUT_PITCH_SHIFT,
    MIN_INPUT_PITCH_SHIFT,
    InputPitchShifter,
)
from vcclient.voice_changer.voice_change_manager.vc_pipelines.vc_pipeline import VCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


def _make_harmonic_tone(sample_rate: int, duration_sec: float, f0_hz: float = 150.0) -> np.ndarray:
    t = np.arange(int(round(sample_rate * duration_sec)), dtype=np.float32) / sample_rate
    return (
        0.5 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.2 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    ).astype(np.float32)


def _dominant_freq_near(signal: np.ndarray, sample_rate: int, target_hz: float) -> float:
    windowed = signal * np.hanning(signal.shape[0])
    freqs = np.fft.rfftfreq(signal.shape[0], 1.0 / sample_rate)
    mag = np.abs(np.fft.rfft(windowed))
    mask = (freqs >= target_hz * 0.8) & (freqs <= target_hz * 1.2)
    return float(freqs[mask][int(np.argmax(mag[mask]))])


@pytest.mark.parametrize("semitones", [-12, -7, -3, 0, 3, 7, 12])
def test_input_pitch_shifter_accuracy_and_zero_bypass(semitones: int) -> None:
    sample_rate = 48000
    chunk_size = 4800
    f0_hz = 150.0
    tone = _make_harmonic_tone(sample_rate, 2.0, f0_hz=f0_hz)

    shifter = InputPitchShifter()
    outputs = [
        shifter.process(tone[i : i + chunk_size], sample_rate, semitones) for i in range(0, len(tone), chunk_size)
    ]
    y = np.concatenate(outputs)

    assert y.shape == tone.shape
    assert y.dtype == np.float32
    assert np.all(np.isfinite(y))

    if semitones == 0:
        np.testing.assert_array_equal(y, tone)
        assert shifter._sample_rate is None
    else:
        expected_f0 = f0_hz * (2.0 ** (semitones / 12.0))
        measured_f0 = _dominant_freq_near(y[sample_rate:], sample_rate, expected_f0)
        assert abs(measured_f0 - expected_f0) <= 2.0


@pytest.mark.parametrize("sample_rate", [16000, 44100, 48000])
@pytest.mark.parametrize("chunk_size", [128, 480, 735, 4800])
def test_input_pitch_shifter_sample_rates_and_chunk_sizes(sample_rate: int, chunk_size: int) -> None:
    tone = _make_harmonic_tone(sample_rate, 0.5, f0_hz=180.0)
    shifter = InputPitchShifter()

    total = 0
    for i in range(0, len(tone), chunk_size):
        chunk = tone[i : i + chunk_size]
        out = shifter.process(chunk, sample_rate, 5)
        assert out.shape == chunk.shape
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        total += out.shape[0]
    assert total == tone.shape[0]


def test_input_pitch_shifter_live_jumps_preserve_exact_buffer_invariant() -> None:
    sample_rate = 48000
    tone = _make_harmonic_tone(sample_rate, 1.0, f0_hz=150.0)
    rng = np.random.default_rng(42)
    shifter = InputPitchShifter()

    nonzero_semitones = [k for k in range(MIN_INPUT_PITCH_SHIFT, MAX_INPUT_PITCH_SHIFT + 1) if k != 0]
    for _ in range(250):
        semi = int(rng.choice(nonzero_semitones))
        size = int(rng.integers(1, 9600))
        chunk = tone[:size]
        out = shifter.process(chunk, sample_rate, semi)
        assert out.shape == (size,)
        assert np.all(np.isfinite(out))
        assert (shifter._in_buf.shape[0] - shifter._nominal_in) + shifter._out_fifo.shape[0] == shifter._lookahead

    shifter.reset()
    assert shifter._sample_rate is None
    assert shifter._out_fifo.shape[0] == 0


@pytest.mark.parametrize("bad_semitones", [MIN_INPUT_PITCH_SHIFT - 1, MAX_INPUT_PITCH_SHIFT + 1])
def test_input_pitch_shifter_rejects_out_of_range_semitones(bad_semitones: int) -> None:
    shifter = InputPitchShifter()
    with pytest.raises(ValueError, match="semitones"):
        shifter.process(np.zeros(480, dtype=np.float32), 48000, bad_semitones)


class _RecordingStubPipeline(VCPipeline):
    def __init__(self) -> None:
        self.received: list[np.ndarray] = []

    def get_input_sample_rate(self) -> int:
        return 16000

    def get_output_sample_rate(self) -> int:
        return 16000

    def get_input_bitdepth(self) -> type[np.floating]:
        return np.float32

    def get_output_bitdepth(self) -> type[np.floating]:
        return np.float32

    def needs_crossfade(self) -> bool:
        return False

    def get_chunk_sec(self) -> float:
        return 0.5

    def get_pitch_estimator_type(self) -> str:
        return "rmvpe"

    def get_gpu_device_id(self) -> int:
        return 0

    def set_pitch_estimator_type(self, pitch_estimator_type) -> None:
        pass

    def get_pipeline_info(self) -> PipelineInfo:
        return PipelineInfo(slot_index=-1, input_sample_rate=16000, output_sample_rate=16000, chunk_sec=0.5)

    def run(self, audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        self.received.append(audio.copy())
        return audio.copy()


def _make_snapshot(*, input_pitch_shift: int, pass_through: bool) -> SimpleNamespace:
    return SimpleNamespace(
        model_id="m1",
        compute_device_id=0,
        input_mode="client",
        audio_monitor_device_index=-1,
        input_pitch_shift=input_pitch_shift,
        enable_noise_suppression=False,
        enable_high_pass_filter=False,
        high_pass_filter_cutoff=100.0,
        enable_low_pass_filter=False,
        low_pass_filter_cutoff=12000.0,
        noise_gate=-100.0,
        pass_through=pass_through,
        recording=False,
        realtime_process_status_enabled=False,
        enable_performance_monitor=False,
    )


def test_voice_changer_convert_chunk_applies_input_pitch_shift_and_resets() -> None:
    tone = _make_harmonic_tone(48000, 1.5, f0_hz=150.0)
    chunks = [tone[i : i + 24000] for i in range(0, len(tone), 24000)]

    vc = VoiceChanger()
    stub = _RecordingStubPipeline()
    try:
        # 1. Bypass when input_pitch_shift == 0
        vc.configure_for_session(
            _make_snapshot(input_pitch_shift=0, pass_through=False),
            stub,
            input_sample_rate=48000,
            output_sample_rate=48000,
            monitor_sample_rate=None,
        )
        for chunk in chunks:
            vc._convert_chunk(chunk)
        assert vc._input_pitch_active is False
        bypass_16k = np.concatenate(stub.received)
        assert abs(_dominant_freq_near(bypass_16k[16000:], 16000, 150.0) - 150.0) <= 2.0

        # 2. Shift +12 semitones before pipeline (150 Hz -> 300 Hz)
        stub.received.clear()
        vc.apply_live_snapshot(_make_snapshot(input_pitch_shift=12, pass_through=False))
        for chunk in chunks:
            vc._convert_chunk(chunk)
        assert vc._input_pitch_active is True
        shifted_16k = np.concatenate(stub.received)
        assert abs(_dominant_freq_near(shifted_16k[16000:], 16000, 300.0) - 300.0) <= 2.0

        # 3. Revert to 0 clears active state cleanly
        vc.apply_live_snapshot(_make_snapshot(input_pitch_shift=0, pass_through=False))
        vc._convert_chunk(chunks[0])
        assert vc._input_pitch_active is False
        assert vc.input_pitch_shifter._sample_rate is None
    finally:
        vc.rnnoise_processor.close()


def test_voice_changer_passthrough_applies_input_pitch_shift() -> None:
    tone = _make_harmonic_tone(48000, 1.5, f0_hz=150.0)
    chunks = [tone[i : i + 24000] for i in range(0, len(tone), 24000)]

    vc = VoiceChanger()
    stub = _RecordingStubPipeline()
    try:
        vc.configure_for_session(
            _make_snapshot(input_pitch_shift=-12, pass_through=True),
            stub,
            input_sample_rate=48000,
            output_sample_rate=48000,
            monitor_sample_rate=None,
        )
        outs = [vc._convert_chunk(chunk)[0] for chunk in chunks]
        assert stub.received == []
        merged = np.concatenate(outs)
        assert abs(_dominant_freq_near(merged[48000:], 48000, 75.0) - 75.0) <= 2.0
    finally:
        vc.rnnoise_processor.close()
