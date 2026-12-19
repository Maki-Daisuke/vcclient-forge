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
    def __init__(self) -> None:
        self.received: list[np.ndarray] = []

    def get_input_sample_rate(self) -> int:
        return 16000

    def get_output_sample_rate(self) -> int:
        return 16000

    def get_input_bitdepth(self) -> type[np.generic]:
        return np.float32

    def get_output_bitdepth(self) -> type[np.generic]:
        return np.float32

    def get_chunk_sec(self) -> float:
        return 0.3

    def needs_crossfade(self) -> bool:
        return False

    def get_pitch_estimator_type(self):
        return "rmvpe"

    def get_gpu_device_id(self) -> int:
        return 0

    def set_pitch_estimator_type(self, pitch_estimator_type) -> None:
        pass

    def get_pipeline_info(self) -> PipelineInfo:
        return PipelineInfo(slot_index=-1, input_sample_rate=16000, output_sample_rate=16000, chunk_sec=0.3)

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
