from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.voice_changer_data_types import PipelineInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager import voice_changer as voice_changer_mod
from vcclient.voice_changer.voice_change_manager.vc_pipelines.vc_pipeline import VCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


class _HalfScalePipeline(VCPipeline):
    def __init__(self, chunk_sec: float = 16 / 48000) -> None:
        self.chunk_sec = chunk_sec

    def get_input_sample_rate(self) -> int:
        return 48000

    def get_output_sample_rate(self) -> int:
        return 48000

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
            model_id="rec-test",
            input_sample_rate=48000,
            output_sample_rate=48000,
            chunk_sec=self.chunk_sec,
        )

    def run(self, audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        del real_crossfade_sec
        return (audio * np.float32(0.5)).astype(np.float32)


def _snapshot(*, pass_through: bool, recording: bool = False) -> SessionSnapshot:
    return SessionSnapshot(
        model_id="rec-test",
        pass_through=pass_through,
        recording=recording,
        enable_noise_suppression=False,
        enable_high_pass_filter=False,
        enable_low_pass_filter=False,
        noise_gate=-100.0,
        enable_performance_monitor=False,
        realtime_process_status_enabled=False,
    )


@pytest.fixture
def recorder(
    voice_changer: VoiceChanger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[VoiceChanger, _HalfScalePipeline, Path]:
    monkeypatch.setattr(voice_changer_mod, "SERVER_IO_RECORDING_FILE_OUT", str(tmp_path / "OUT.wav"))
    pipeline = _HalfScalePipeline()
    voice_changer.configure_for_session(
        _snapshot(pass_through=False),
        pipeline,
        input_sample_rate=48000,
        output_sample_rate=48000,
        monitor_sample_rate=48000,
    )
    return voice_changer, pipeline, tmp_path


@pytest.mark.parametrize("modes", [(True,), (False, True, False), (True, False, True)])
def test_recording_preserves_output_across_passthrough_changes(
    recorder: tuple[VoiceChanger, _HalfScalePipeline, Path],
    modes: tuple[bool, ...],
) -> None:
    vc, _, path = recorder
    vc.start_recording()
    expected_output = []
    for index, passthrough in enumerate(modes, start=1):
        vc.apply_live_snapshot(_snapshot(pass_through=passthrough, recording=True))
        chunk = np.full(16, index / 10, dtype=np.float32)
        vc._convert_chunk(chunk)
        expected_output.append(chunk if passthrough else chunk * np.float32(0.5))
    vc.stop_recording()
    output_rate, output_audio = wavfile.read(path / "OUT.wav")
    assert output_rate == 48000
    np.testing.assert_allclose(output_audio, np.concatenate(expected_output))
    assert vc.vc_info.recording_start_flag is False


def test_int16_input_preserves_audio_level_across_passthrough_changes(
    recorder: tuple[VoiceChanger, _HalfScalePipeline, Path],
) -> None:
    vc, _, path = recorder
    chunk = np.full(16, 16384, dtype=np.int16)
    vc.start_recording()
    for passthrough in (True, False, True):
        vc.apply_live_snapshot(_snapshot(pass_through=passthrough, recording=True))
        vc._convert_chunk(chunk)
    vc.stop_recording()
    _, output = wavfile.read(path / "OUT.wav")
    np.testing.assert_allclose(output, np.concatenate([np.full(16, level) for level in (0.5, 0.25, 0.5)]))


def test_recording_armed_before_worker_starts_records_passthrough(
    recorder: tuple[VoiceChanger, _HalfScalePipeline, Path],
) -> None:
    vc, pipeline, path = recorder
    pipeline.chunk_sec = 0.1
    vc.apply_live_snapshot(_snapshot(pass_through=True, recording=True))
    vc.start_convert_chunk_bulk()
    try:
        chunk = np.full(4800, 0.25, dtype=np.float32)
        vc.convert_chunk_bulk(chunk)
        output = vc.convert_chunk_bulk_queue_out.get(timeout=5)
        np.testing.assert_array_equal(output, chunk)
    finally:
        vc.stop_convert_chunk_bulk()
    vc.stop_recording()
    _, saved = wavfile.read(path / "OUT.wav")
    np.testing.assert_array_equal(saved, chunk)


@pytest.mark.parametrize("passthrough", [True, False])
def test_records_accumulate_only_while_recording_is_active(
    recorder: tuple[VoiceChanger, _HalfScalePipeline, Path],
    passthrough: bool,
) -> None:
    vc, _, _ = recorder
    vc.vc_info.monitor_enabled = True
    vc.apply_live_snapshot(_snapshot(pass_through=passthrough, recording=False))
    chunk = np.zeros(16, dtype=np.float32)

    for _ in range(3):
        vc._convert_chunk(chunk)
    assert len(vc.output_record) == 0

    vc.apply_live_snapshot(_snapshot(pass_through=passthrough, recording=True))
    for _ in range(3):
        vc._convert_chunk(chunk)
    assert len(vc.output_record) == 3


def test_empty_recording_writes_empty_wav_without_reusing_previous_output(
    recorder: tuple[VoiceChanger, _HalfScalePipeline, Path],
) -> None:
    vc, _, path = recorder
    (path / "OUT.wav").write_bytes(b"previous recording")
    vc.start_recording()
    vc.stop_recording()
    rate, samples = wavfile.read(path / "OUT.wav")
    assert rate == 48000
    assert samples.size == 0
    assert vc.vc_info.recording_start_flag is False


def test_empty_recording_before_audio_initialization_uses_configured_rates(
    voice_changer: VoiceChanger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_changer_mod, "SERVER_IO_RECORDING_FILE_OUT", str(tmp_path / "OUT.wav"))
    conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
    conf.input_sample_rate = 44100
    conf.output_sample_rate = 48000
    voice_changer.start_recording()
    voice_changer.stop_recording()
    assert wavfile.read(tmp_path / "OUT.wav")[0] == 48000
