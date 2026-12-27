from __future__ import annotations

import importlib.abc
import sys
from pathlib import Path

import numpy as np
import pytest

from vcclient.voice_changer.data_types.voice_changer_data_types import PipelineInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.rnnoise_processor import (
    RnnoiseProcessor,
    _shared_library_filename,
    resolve_rnnoise_library_path,
)
from vcclient.voice_changer.voice_change_manager.vc_pipelines.vc_pipeline import VCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger
from vcclient.voice_changer.voice_changer_const import VoiceChangerInputMode


class _ForbiddenModuleFinder(importlib.abc.MetaPathFinder):
    def __init__(self, forbidden: tuple[str, ...]) -> None:
        self._forbidden = forbidden

    def find_spec(self, fullname: str, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in self._forbidden:
            raise ImportError(f"{fullname} must not be imported by RnnoiseProcessor")
        return None


def test_rnnoise_loads_without_importing_pyrnnoise_or_heavy_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    forbidden = ("pyrnnoise", "audiolab", "av", "matplotlib")
    for mod_name in [k for k in sys.modules if k.split(".", 1)[0] in forbidden]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_ForbiddenModuleFinder(forbidden), *sys.meta_path])

    proc = RnnoiseProcessor()
    try:
        out = proc.process(np.zeros(960, dtype=np.float32), 48000)
    finally:
        proc.close()

    assert out.shape == (960,)
    for mod in forbidden:
        assert mod not in sys.modules


def test_resolve_rnnoise_library_prefers_frozen_meipass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib_name = _shared_library_filename()
    frozen_lib = tmp_path / "pyrnnoise" / lib_name
    frozen_lib.parent.mkdir(parents=True)
    frozen_lib.write_bytes(b"stub")
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert resolve_rnnoise_library_path() == frozen_lib


@pytest.mark.parametrize(
    ("sample_rate", "chunk_sizes", "exact_length"),
    [
        (48000, [480, 1440, 1440], True),
        (48000, [1000, 1000, 137], True),
        (48000, [3600, 3600], True),
        (44100, [4410, 4410], False),
        (16000, [3200, 3200], False),
    ],
)
def test_rnnoise_processor_streaming_shapes_and_dtypes(
    sample_rate: int,
    chunk_sizes: list[int],
    exact_length: bool,
) -> None:
    rng = np.random.default_rng(7)
    processor = RnnoiseProcessor()
    try:
        for size in chunk_sizes:
            chunk = rng.normal(0.0, 0.05, size).astype(np.float32)
            out = processor.process(chunk, sample_rate)
            assert out.dtype == np.float32
            assert out.ndim == 1
            assert bool(np.all(np.isfinite(out)))
            if exact_length:
                assert out.shape == (size,)
            else:
                assert abs(out.shape[0] - size) <= 32
    finally:
        processor.close()


def test_rnnoise_processor_handles_peaks_above_unity_without_assertion_or_nan() -> None:
    processor = RnnoiseProcessor()
    try:
        t = np.arange(4800, dtype=np.float32) / 48000.0
        loud = (1.6 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        out = processor.process(loud, 48000)
        assert out.shape == loud.shape
        assert bool(np.all(np.isfinite(out)))
        assert float(np.max(np.abs(out))) > 1.0
    finally:
        processor.close()


def test_rnnoise_processor_attenuates_stationary_broadband_noise() -> None:
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.05, 19200).astype(np.float32)
    processor = RnnoiseProcessor()
    try:
        out = processor.process(noise, 48000)
    finally:
        processor.close()

    in_rms = float(np.sqrt(np.mean(np.square(noise[4800:]))))
    out_rms = float(np.sqrt(np.mean(np.square(out[4800:]))))
    assert out_rms < in_rms * 0.1


class _RecordingStubPipeline(VCPipeline):
    def __init__(self, *, sample_rate: int = 16000, chunk_sec: float = 0.3) -> None:
        self.sample_rate = sample_rate
        self.chunk_sec = chunk_sec
        self.received: list[np.ndarray] = []

    def get_input_sample_rate(self) -> int:
        return self.sample_rate

    def get_output_sample_rate(self) -> int:
        return self.sample_rate

    def get_input_bitdepth(self) -> type[np.generic]:
        return np.float32

    def get_output_bitdepth(self) -> type[np.generic]:
        return np.float32

    def get_chunk_sec(self) -> float:
        return self.chunk_sec

    def needs_crossfade(self) -> bool:
        return False

    def get_pitch_estimator_type(self):
        return "rmvpe"

    def get_gpu_device_id(self) -> int:
        return 0

    def set_pitch_estimator_type(self, pitch_estimator_type) -> None:
        pass

    def get_pipeline_info(self) -> PipelineInfo:
        return PipelineInfo(
            slot_index=-1,
            input_sample_rate=self.sample_rate,
            output_sample_rate=self.sample_rate,
            chunk_sec=self.chunk_sec,
        )

    def run(self, audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        self.received.append(audio.copy())
        return audio.copy()


def _make_snapshot(
    *,
    enable_noise_suppression: bool,
    input_pitch_shift: int = 0,
    pass_through: bool = False,
    input_mode: VoiceChangerInputMode = "client",
    audio_monitor_device_index: int = -1,
    enable_high_pass_filter: bool = False,
    high_pass_filter_cutoff: float = 100.0,
    enable_low_pass_filter: bool = False,
    low_pass_filter_cutoff: float = 12000.0,
    noise_gate: float = -100.0,
) -> SessionSnapshot:
    return SessionSnapshot(
        model_id="m1",
        compute_device_id=0,
        input_mode=input_mode,
        audio_monitor_device_index=audio_monitor_device_index,
        input_pitch_shift=input_pitch_shift,
        enable_noise_suppression=enable_noise_suppression,
        enable_high_pass_filter=enable_high_pass_filter,
        high_pass_filter_cutoff=high_pass_filter_cutoff,
        enable_low_pass_filter=enable_low_pass_filter,
        low_pass_filter_cutoff=low_pass_filter_cutoff,
        noise_gate=noise_gate,
        pass_through=pass_through,
        recording=False,
        realtime_process_status_enabled=False,
        enable_performance_monitor=False,
    )


def test_voice_changer_convert_chunk_applies_and_resets_rnnoise(voice_changer: VoiceChanger) -> None:
    rng = np.random.default_rng(99)
    noisy_chunk = rng.normal(0.0, 0.05, 14400).astype(np.float32)
    stub = _RecordingStubPipeline()

    voice_changer.configure_for_session(
        _make_snapshot(enable_noise_suppression=False),
        stub,
        input_sample_rate=48000,
        output_sample_rate=48000,
        monitor_sample_rate=None,
    )
    voice_changer._convert_chunk(noisy_chunk)
    voice_changer._convert_chunk(noisy_chunk)
    raw_16k_rms = float(np.sqrt(np.mean(np.square(stub.received[-1]))))
    assert voice_changer._rnnoise_active is False

    stub.received.clear()
    voice_changer.apply_live_snapshot(_make_snapshot(enable_noise_suppression=True))
    voice_changer._convert_chunk(noisy_chunk)
    voice_changer._convert_chunk(noisy_chunk)
    denoised_16k_rms = float(np.sqrt(np.mean(np.square(stub.received[-1]))))
    assert voice_changer._rnnoise_active is True
    assert denoised_16k_rms < raw_16k_rms * 0.1

    voice_changer.apply_live_snapshot(_make_snapshot(enable_noise_suppression=False))
    voice_changer._convert_chunk(noisy_chunk)
    assert voice_changer._rnnoise_active is False
    assert voice_changer.rnnoise_processor._state is None


def test_voice_changer_passthrough_applies_rnnoise_filters_and_noise_gate(voice_changer: VoiceChanger) -> None:
    rng = np.random.default_rng(77)
    noisy_chunk = rng.normal(0.0, 0.05, 14400).astype(np.float32)
    stub = _RecordingStubPipeline()

    voice_changer.configure_for_session(
        _make_snapshot(
            enable_noise_suppression=False,
            pass_through=True,
            input_mode="server",
            audio_monitor_device_index=0,
            noise_gate=-100.0,
        ),
        stub,
        input_sample_rate=48000,
        output_sample_rate=48000,
        monitor_sample_rate=48000,
    )

    raw_out, raw_mon = voice_changer._convert_chunk(noisy_chunk)
    assert raw_mon is not None
    assert stub.received == []
    raw_rms = float(np.sqrt(np.mean(np.square(raw_out[4800:]))))

    voice_changer.apply_live_snapshot(
        _make_snapshot(enable_noise_suppression=True, pass_through=True, noise_gate=-100.0)
    )
    voice_changer._convert_chunk(noisy_chunk)
    clean_out, clean_mon = voice_changer._convert_chunk(noisy_chunk)
    assert clean_mon is not None
    assert float(np.sqrt(np.mean(np.square(clean_out[4800:])))) < raw_rms * 0.1
    assert float(np.sqrt(np.mean(np.square(clean_mon[4800:])))) < raw_rms * 0.1

    t = np.arange(14400, dtype=np.float32) / 48000.0
    tone_10k = (0.2 * np.sin(2.0 * np.pi * 10000.0 * t)).astype(np.float32)
    voice_changer.apply_live_snapshot(
        _make_snapshot(
            enable_noise_suppression=False,
            pass_through=True,
            enable_high_pass_filter=True,
            high_pass_filter_cutoff=200.0,
            enable_low_pass_filter=True,
            low_pass_filter_cutoff=2000.0,
            noise_gate=-100.0,
        )
    )
    filtered_out, _ = voice_changer._convert_chunk(tone_10k)
    assert float(np.sqrt(np.mean(np.square(filtered_out)))) < 0.01

    voice_changer.apply_live_snapshot(
        _make_snapshot(enable_noise_suppression=False, pass_through=True, noise_gate=-35.0)
    )
    quiet_chunk = np.full(12000, 10 ** (-50.0 / 20.0), dtype=np.float32)
    first_quiet, _ = voice_changer._convert_chunk(quiet_chunk)
    assert np.any(first_quiet)
    gated_out, gated_mon = voice_changer._convert_chunk(quiet_chunk)
    assert not np.any(gated_out[512:])
    assert gated_mon is not None and not np.any(gated_mon[512:])

    loud_chunk = np.full(12000, 10 ** (-20.0 / 20.0), dtype=np.float32)
    reopened_out, _ = voice_changer._convert_chunk(loud_chunk)
    assert float(np.sqrt(np.mean(np.square(reopened_out)))) > 0.05
    assert stub.received == []


@pytest.mark.parametrize(
    "packet_sizes",
    [
        [480] * 40,
        [2048] * 10,
        [1000, 333, 507, 1920] * 5,
    ],
)
def test_rnnoise_process_streaming_48k_matches_reference_without_cushion(packet_sizes: list[int]) -> None:
    rng = np.random.default_rng(202612)
    total = sum(packet_sizes)
    signal = (
        0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(total, dtype=np.float32) / 48000.0)
        + rng.normal(0.0, 0.04, total).astype(np.float32)
    ).astype(np.float32)

    aligned_len = (total // 480) * 480
    expected_rem = total - aligned_len

    ref_proc = RnnoiseProcessor()
    stream_proc = RnnoiseProcessor()
    try:
        ref_parts = [
            ref_proc.process(signal[i : min(i + 3840, aligned_len)], 48000) for i in range(0, aligned_len, 3840)
        ]
        ref_out = np.concatenate(ref_parts)[:aligned_len]

        pos = 0
        out_parts: list[np.ndarray] = []
        for size in packet_sizes:
            part = stream_proc.process_streaming(signal[pos : pos + size], 48000, copy_output=True)
            out_parts.append(part)
            pos += size
            assert stream_proc._cushioned is False

        stream_out = np.concatenate(out_parts)
        assert stream_out.shape == (aligned_len,)
        assert float(np.max(np.abs(stream_out - ref_out))) == 0.0

        flushed = stream_proc.flush_and_reset()
        assert flushed.shape == (expected_rem,)
        if expected_rem > 0:
            np.testing.assert_array_equal(flushed, signal[aligned_len:])
        assert stream_proc._state is None
        assert stream_proc._cushioned is False
    finally:
        ref_proc.close()
        stream_proc.close()


@pytest.mark.parametrize(
    ("sample_rate", "packet_sizes", "exact_callback_len"),
    [
        (44100, [441] * 40, True),
        (44100, [2048] * 10, False),
        (32000, [320] * 40, True),
    ],
)
def test_rnnoise_process_streaming_non_48k_attenuates_noise_and_aligns_callbacks(
    sample_rate: int,
    packet_sizes: list[int],
    exact_callback_len: bool,
) -> None:
    rng = np.random.default_rng(4410)
    total = sum(packet_sizes)
    noise = rng.normal(0.0, 0.05, total).astype(np.float32)

    proc = RnnoiseProcessor()
    try:
        pos = 0
        outs: list[np.ndarray] = []
        for size in packet_sizes:
            outs.append(proc.process_streaming(noise[pos : pos + size], sample_rate, copy_output=True))
            pos += size
            assert proc._cushioned is False
        merged = np.concatenate(outs)
        assert merged.dtype == np.float32
        assert bool(np.all(np.isfinite(merged)))
        warmup = sample_rate // 10
        in_rms = float(np.sqrt(np.mean(np.square(noise[warmup:]))))
        out_rms = float(np.sqrt(np.mean(np.square(merged[warmup:]))))
        assert out_rms < in_rms * 0.1
        flushed = proc.flush_and_reset()
        assert flushed.dtype == np.float32
        assert bool(np.all(np.isfinite(flushed)))
        assert proc._state is None
        if exact_callback_len:
            assert [part.shape[0] for part in outs] == packet_sizes
            assert flushed.shape == (0,)
        else:
            assert abs(merged.shape[0] + flushed.shape[0] - total) <= 1
    finally:
        proc.close()


@pytest.mark.parametrize(
    ("chunk_sec", "packet_size"),
    [
        (0.08, 480),
        (0.08, 2048),
        (0.118, 480),
        (0.118, 2048),
    ],
)
def test_voice_changer_bulk_streams_rnnoise_without_cushion_or_double_denoise(
    voice_changer: VoiceChanger,
    chunk_sec: float,
    packet_size: int,
) -> None:
    chunk_size = int(round(48000 * chunk_sec))
    packet_count = max(8, (chunk_size * 3 + packet_size - 1) // packet_size)
    total = packet_count * packet_size
    rng = np.random.default_rng(12345)
    signal = (
        0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(total, dtype=np.float32) / 48000.0)
        + rng.normal(0.0, 0.04, total).astype(np.float32)
    ).astype(np.float32)

    stub = _RecordingStubPipeline(sample_rate=48000, chunk_sec=chunk_sec)
    voice_changer.configure_for_session(
        _make_snapshot(enable_noise_suppression=True, pass_through=False),
        stub,
        input_sample_rate=48000,
        output_sample_rate=48000,
        monitor_sample_rate=None,
    )

    ref_proc = RnnoiseProcessor()
    try:
        voice_changer.start_convert_chunk_bulk()
        for pos in range(0, total, packet_size):
            voice_changer.convert_chunk_bulk(signal[pos : pos + packet_size])

        expected_emitted = (total // 480) * 480
        expected_chunks = expected_emitted // chunk_size
        import time

        deadline = time.monotonic() + 5.0
        while len(stub.received) < expected_chunks and time.monotonic() < deadline:
            time.sleep(0.005)
        voice_changer.stop_convert_chunk_bulk()

        assert voice_changer.rnnoise_processor._cushioned is False
        assert len(stub.received) == expected_chunks
        got = np.concatenate(stub.received)

        ref_parts = [ref_proc.process(signal[i : i + 480], 48000) for i in range(0, expected_emitted, 480)]
        ref = np.concatenate(ref_parts)[: got.shape[0]]
        assert float(np.max(np.abs(got - ref))) == 0.0
    finally:
        voice_changer.stop_convert_chunk_bulk()
        ref_proc.close()


def test_voice_changer_bulk_live_rnnoise_toggle_flushes_remainder_without_loss(
    voice_changer: VoiceChanger,
) -> None:
    import time

    packet_size = 2048
    chunk_sec = 0.08
    chunk_size = int(round(48000 * chunk_sec))
    rng = np.random.default_rng(777)
    stub = _RecordingStubPipeline(sample_rate=48000, chunk_sec=chunk_sec)
    voice_changer.configure_for_session(
        _make_snapshot(enable_noise_suppression=True, pass_through=False),
        stub,
        input_sample_rate=48000,
        output_sample_rate=48000,
        monitor_sample_rate=None,
    )

    def _wait_dequeued(target: int) -> None:
        deadline = time.monotonic() + 5.0
        while voice_changer._prep_dequeued_samples < target and time.monotonic() < deadline:
            time.sleep(0.005)
        assert voice_changer._prep_dequeued_samples == target

    try:
        voice_changer.start_convert_chunk_bulk()

        # Phase 1: ON (5 * 2048 = 10240 -> 160-sample remainder buffered in FIFO)
        for _ in range(5):
            voice_changer.convert_chunk_bulk(rng.normal(0.0, 0.04, packet_size).astype(np.float32))
        _wait_dequeued(5 * packet_size)
        assert voice_changer._rnnoise_active is True

        # Phase 2: OFF (flushes the 160-sample remainder, then passes 4 * 2048 raw)
        voice_changer.apply_live_snapshot(_make_snapshot(enable_noise_suppression=False, pass_through=False))
        for _ in range(4):
            voice_changer.convert_chunk_bulk(rng.normal(0.0, 0.04, packet_size).astype(np.float32))
        _wait_dequeued(9 * packet_size)
        assert voice_changer._rnnoise_active is False
        assert voice_changer.rnnoise_processor._state is None

        # Phase 3: ON again (3 * 2048 = 6144 -> 384-sample remainder buffered)
        voice_changer.apply_live_snapshot(_make_snapshot(enable_noise_suppression=True, pass_through=False))
        for _ in range(3):
            voice_changer.convert_chunk_bulk(rng.normal(0.0, 0.04, packet_size).astype(np.float32))
        _wait_dequeued(12 * packet_size)
        assert voice_changer._rnnoise_active is True

        total_sent = 12 * packet_size
        # Only the 384-sample tail from Phase 3 remains inside RNNoise FIFO
        expected_prepared = total_sent - 384
        expected_chunks = expected_prepared // chunk_size
        deadline = time.monotonic() + 5.0
        while len(stub.received) < expected_chunks and time.monotonic() < deadline:
            time.sleep(0.005)
        voice_changer.stop_convert_chunk_bulk()

        assert len(stub.received) == expected_chunks
        assert len(stub.received) * chunk_size + len(voice_changer.waveform_rest) == expected_prepared
    finally:
        voice_changer.stop_convert_chunk_bulk()
