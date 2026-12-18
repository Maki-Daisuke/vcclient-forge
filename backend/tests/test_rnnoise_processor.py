from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vcclient.voice_changer.data_types.voice_changer_data_types import PipelineInfo
from vcclient.voice_changer.voice_change_manager.rnnoise_processor import (
    RnnoiseProcessor,
    _shared_library_filename,
    resolve_rnnoise_library_path,
)
from vcclient.voice_changer.voice_change_manager.vc_pipelines.vc_pipeline import VCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


def test_rnnoise_loads_without_importing_pyrnnoise_or_heavy_dependencies() -> None:
    code = (
        "import sys, numpy as np\n"
        "from vcclient.voice_changer.voice_change_manager.rnnoise_processor import RnnoiseProcessor\n"
        "proc = RnnoiseProcessor()\n"
        "out = proc.process(np.zeros(960, dtype=np.float32), 48000)\n"
        "proc.close()\n"
        "assert out.shape == (960,)\n"
        "for mod in ('pyrnnoise', 'audiolab', 'av', 'matplotlib'):\n"
        "    assert mod not in sys.modules, f'{mod} should not be imported'\n"
    )
    backend_dir = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=backend_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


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
        (48000, [480, 2400, 2400], True),
        (48000, [1000, 1000, 1000, 137], True),
        (48000, [6000, 6000, 6000], True),
        (44100, [22050, 22050], False),
        (16000, [8000, 8000], False),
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
    noise = rng.normal(0.0, 0.05, 48000).astype(np.float32)
    processor = RnnoiseProcessor()
    try:
        out = processor.process(noise, 48000)
    finally:
        processor.close()

    in_rms = float(np.sqrt(np.mean(np.square(noise[9600:]))))
    out_rms = float(np.sqrt(np.mean(np.square(out[9600:]))))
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
        return 0.5

    def needs_crossfade(self) -> bool:
        return False

    def get_pitch_estimator_type(self):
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


def _make_snapshot(
    *,
    enable_noise_suppression: bool,
    input_pitch_shift: int = 0,
    pass_through: bool = False,
    input_mode: str = "client",
    audio_monitor_device_index: int = -1,
    enable_high_pass_filter: bool = False,
    high_pass_filter_cutoff: float = 100.0,
    enable_low_pass_filter: bool = False,
    low_pass_filter_cutoff: float = 12000.0,
    noise_gate: float = -100.0,
) -> SimpleNamespace:
    return SimpleNamespace(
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


def test_voice_changer_convert_chunk_applies_and_resets_rnnoise() -> None:
    rng = np.random.default_rng(99)
    noisy_chunk = rng.normal(0.0, 0.05, 24000).astype(np.float32)

    vc = VoiceChanger()
    stub = _RecordingStubPipeline()
    try:
        vc.configure_for_session(
            _make_snapshot(enable_noise_suppression=False),
            stub,
            input_sample_rate=48000,
            output_sample_rate=48000,
            monitor_sample_rate=None,
        )
        vc._convert_chunk(noisy_chunk)
        vc._convert_chunk(noisy_chunk)
        raw_16k_rms = float(np.sqrt(np.mean(np.square(stub.received[-1]))))
        assert vc._rnnoise_active is False

        stub.received.clear()
        vc.apply_live_snapshot(_make_snapshot(enable_noise_suppression=True))
        vc._convert_chunk(noisy_chunk)
        vc._convert_chunk(noisy_chunk)
        denoised_16k_rms = float(np.sqrt(np.mean(np.square(stub.received[-1]))))
        assert vc._rnnoise_active is True
        assert denoised_16k_rms < raw_16k_rms * 0.1

        # Disabling live resets active flag and internal native state on the next chunk.
        vc.apply_live_snapshot(_make_snapshot(enable_noise_suppression=False))
        vc._convert_chunk(noisy_chunk)
        assert vc._rnnoise_active is False
        assert vc.rnnoise_processor._state is None
    finally:
        vc.rnnoise_processor.close()


def test_voice_changer_passthrough_applies_rnnoise_filters_and_noise_gate() -> None:
    rng = np.random.default_rng(77)
    noisy_chunk = rng.normal(0.0, 0.05, 24000).astype(np.float32)

    vc = VoiceChanger()
    stub = _RecordingStubPipeline()
    try:
        vc.configure_for_session(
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

        # 1. RNNoise attenuates broadband noise in passthrough (and monitor) output without calling pipeline.run.
        raw_out, raw_mon = vc._convert_chunk(noisy_chunk)
        assert raw_mon is not None
        assert stub.received == []
        raw_rms = float(np.sqrt(np.mean(np.square(raw_out[9600:]))))

        vc.apply_live_snapshot(_make_snapshot(enable_noise_suppression=True, pass_through=True, noise_gate=-100.0))
        vc._convert_chunk(noisy_chunk)
        clean_out, clean_mon = vc._convert_chunk(noisy_chunk)
        assert clean_mon is not None
        clean_rms = float(np.sqrt(np.mean(np.square(clean_out[9600:]))))
        assert clean_rms < raw_rms * 0.1
        assert float(np.sqrt(np.mean(np.square(clean_mon[9600:])))) < raw_rms * 0.1

        # 2. High-pass / low-pass filters attenuate out-of-band frequencies in passthrough output.
        t = np.arange(24000, dtype=np.float32) / 48000.0
        tone_10k = (0.2 * np.sin(2.0 * np.pi * 10000.0 * t)).astype(np.float32)
        vc.apply_live_snapshot(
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
        filtered_out, _ = vc._convert_chunk(tone_10k)
        assert float(np.sqrt(np.mean(np.square(filtered_out)))) < 0.01

        # 3. Noise gate closes on sub-threshold audio after the 200ms hold and reopens above threshold.
        vc.apply_live_snapshot(_make_snapshot(enable_noise_suppression=False, pass_through=True, noise_gate=-35.0))
        quiet_chunk = np.full(12000, 10 ** (-50.0 / 20.0), dtype=np.float32)
        first_quiet, _ = vc._convert_chunk(quiet_chunk)
        assert np.any(first_quiet)  # held open for 200ms
        gated_out, gated_mon = vc._convert_chunk(quiet_chunk)
        # Skip libsamplerate sinc_best's 286-sample FIR tail from first_quiet before asserting digital silence.
        assert not np.any(gated_out[512:])
        assert gated_mon is not None and not np.any(gated_mon[512:])

        loud_chunk = np.full(12000, 10 ** (-20.0 / 20.0), dtype=np.float32)
        reopened_out, _ = vc._convert_chunk(loud_chunk)
        assert float(np.sqrt(np.mean(np.square(reopened_out)))) > 0.05
        assert stub.received == []
    finally:
        vc.rnnoise_processor.close()
