from __future__ import annotations

import time
from threading import get_ident

import faiss
import numpy as np
import pytest

from tests.conftest import MinimalRvcOnnxModels
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


@pytest.mark.parametrize(
    ("output_values", "monitor_values", "input_rate", "input_size", "expected_output", "expected_monitor"),
    [
        # Two 100 ms silent chunks are retained, then silence is skipped; sound resets the delay.
        ([0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], 10, 1, [0, 1, 3, 4, 5], [0, 1, 3, 4, 5]),
        # The main and monitor streams track silence independently.
        ([0, 0, 0, 0, 0], [0, 1, 0, 0, 0], 10, 1, [0, 1], [0, 1, 2, 3]),
        # A whole chunk crossing 200 ms is retained.
        ([0, 0, 0], [0, 0, 0], 20, 3, [0, 1], [0, 1]),
        # Even very small nonzero samples reset the timer.
        ([0, 0, 0.000001, 0, 0, 0], [0, 0, 0.000001, 0, 0, 0], 10, 1, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]),
    ],
)
def test_worker_delays_silence_skipping(
    voice_changer: VoiceChanger,
    monkeypatch: pytest.MonkeyPatch,
    output_values: list[float],
    monitor_values: list[float],
    input_rate: int,
    input_size: int,
    expected_output: list[int],
    expected_monitor: list[int],
) -> None:
    voice_changer.vc_info.bulk_process_start_flag = True
    voice_changer.input_sample_rate = input_rate
    output_queue = voice_changer.convert_chunk_bulk_queue_out
    monitor_queue = voice_changer.convert_chunk_bulk_queue_monitor
    for _ in output_values:
        voice_changer.convert_chunk_bulk_queue_in.put(np.ones(input_size, dtype=np.float32))
    index = 0

    def convert(_waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal index
        output = np.array([output_values[index]], dtype=np.float32)
        monitor = np.array([monitor_values[index]], dtype=np.float32)
        index += 1
        if index == len(output_values):
            voice_changer.vc_info.bulk_process_start_flag = False
        return output, monitor

    monkeypatch.setattr(voice_changer, "convert_chunk", convert)
    voice_changer.convert_chunk_bulk_internal()

    for idx in expected_output:
        audio = output_queue.get_nowait()
        np.testing.assert_allclose(audio, [output_values[idx]])
    assert output_queue.empty()
    for idx in expected_monitor:
        audio = monitor_queue.get_nowait()
        np.testing.assert_allclose(audio, [monitor_values[idx]])
    assert monitor_queue.empty()


def test_worker_applies_faiss_threads_once_before_conversion(
    voice_changer: VoiceChanger,
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slot_info = RVCSlotInfo(
        slot_index=-1,
        model_id="faiss-thread-test",
        voice_changer_type="RVC",
        inferencer_type="onnxRVCNono",
        model_file=synthetic_rvc_modules.rvc_nof0_768,
        is_f0=False,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.1,
    )
    pipeline = RVCPipeline(slot_info, device=0, extra_frame_sec=0.1)
    pipeline._faiss_thread_count = 4

    voice_changer.configure_for_session(
        SessionSnapshot(
            model_id="faiss-thread-test",
            chunk_sec=0.1,
            extra_frame_sec=0.1,
            enable_noise_suppression=False,
            enable_high_pass_filter=False,
            enable_low_pass_filter=False,
            noise_gate=-100.0,
            enable_performance_monitor=False,
            realtime_process_status_enabled=False,
        ),
        pipeline,
        input_sample_rate=16000,
        output_sample_rate=40000,
        monitor_sample_rate=None,
    )
    output_queue = voice_changer.convert_chunk_bulk_queue_out
    events: list[tuple[int | str, int]] = []

    orig_convert = voice_changer.convert_chunk

    def tracked_convert(waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        events.append(("convert", get_ident()))
        return orig_convert(waveform)

    monkeypatch.setattr(faiss, "omp_set_num_threads", lambda count: events.append((count, get_ident())))
    monkeypatch.setattr(voice_changer, "convert_chunk", tracked_convert)
    for _ in range(2):
        voice_changer.convert_chunk_bulk_queue_in.put(np.full(1600, 0.2, dtype=np.float32))

    voice_changer.start_convert_chunk_bulk()
    assert voice_changer.bulk_process is not None
    worker_id = voice_changer.bulk_process.ident
    assert worker_id is not None and worker_id != get_ident()
    for _ in range(2):
        output_queue.get(timeout=5)
    voice_changer.stop_convert_chunk_bulk()

    assert events == [(4, worker_id), ("convert", worker_id), ("convert", worker_id)]


def test_stop_convert_chunk_bulk_wakes_idle_worker_immediately(voice_changer: VoiceChanger) -> None:
    voice_changer._active_snapshot = SessionSnapshot(
        model_id="test-model",
        pass_through=True,
        enable_noise_suppression=False,
        enable_high_pass_filter=False,
        enable_low_pass_filter=False,
        enable_performance_monitor=False,
        realtime_process_status_enabled=False,
    )
    voice_changer.input_sample_rate = 48000
    voice_changer.vc_info.resample_ratio_pass_through_in_out = 1.0
    output_queue = voice_changer.convert_chunk_bulk_queue_out
    sample = np.full(480, 0.25, dtype=np.float32)
    voice_changer.convert_chunk_bulk_queue_in.put(sample)

    voice_changer.start_convert_chunk_bulk()
    worker = voice_changer.bulk_process
    assert worker is not None

    converted = output_queue.get(timeout=2)
    np.testing.assert_array_equal(converted, sample)
    time.sleep(0.02)
    assert worker.is_alive()

    start = time.perf_counter()
    voice_changer.stop_convert_chunk_bulk()
    elapsed = time.perf_counter() - start

    assert elapsed < 0.1
    assert not worker.is_alive()
    assert voice_changer.convert_chunk_bulk_queue_in.empty()
