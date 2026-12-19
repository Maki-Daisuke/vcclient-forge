import time
from queue import Queue
from threading import get_ident
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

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
    output_values, monitor_values, input_rate, input_size, expected_output, expected_monitor
):
    voice_changer = VoiceChanger.__new__(VoiceChanger)
    voice_changer.bulk_process = None
    voice_changer.vc_info = SimpleNamespace(bulk_process_start_flag=True)
    voice_changer.vc_pipeline = None
    voice_changer.input_sample_rate = input_rate
    voice_changer.convert_chunk_bulk_queue_in = Queue()
    voice_changer.convert_chunk_bulk_queue_out = Queue()
    voice_changer.convert_chunk_bulk_queue_monitor = Queue()
    output_queue = voice_changer.convert_chunk_bulk_queue_out
    monitor_queue = voice_changer.convert_chunk_bulk_queue_monitor
    for _ in output_values:
        voice_changer.convert_chunk_bulk_queue_in.put(np.ones(input_size))
    index = 0

    def convert(_waveform):
        nonlocal index
        output = np.array([output_values[index]])
        monitor = np.array([monitor_values[index]])
        index += 1
        if index == len(output_values):
            voice_changer.vc_info.bulk_process_start_flag = False
        return output, monitor

    voice_changer.convert_chunk = convert
    voice_changer.convert_chunk_bulk_internal()

    for index in expected_output:
        audio = output_queue.get_nowait()
        np.testing.assert_array_equal(audio, [output_values[index]])
    assert output_queue.empty()
    for index in expected_monitor:
        audio = monitor_queue.get_nowait()
        np.testing.assert_array_equal(audio, [monitor_values[index]])
    assert monitor_queue.empty()


def test_worker_applies_faiss_threads_once_before_conversion(monkeypatch):
    voice_changer = VoiceChanger()
    pipeline = RVCPipeline.__new__(RVCPipeline)
    pipeline._faiss_thread_count = 4
    voice_changer.vc_pipeline = pipeline
    voice_changer.input_sample_rate = 16000
    voice_changer.convert_chunk_bulk_queue_in = Queue()
    voice_changer.convert_chunk_bulk_queue_out = Queue()
    voice_changer.convert_chunk_bulk_queue_monitor = Queue()
    output_queue = voice_changer.convert_chunk_bulk_queue_out
    events = []

    def convert(waveform):
        events.append(("convert", get_ident()))
        return waveform, None

    monkeypatch.setattr(faiss, "omp_set_num_threads", lambda count: events.append((count, get_ident())))
    monkeypatch.setattr(voice_changer, "check_and_update_pipeline", lambda: None)
    monkeypatch.setattr(voice_changer, "convert_chunk", convert)
    for _ in range(2):
        voice_changer.convert_chunk_bulk_queue_in.put(np.ones(1600))

    voice_changer.start_convert_chunk_bulk()
    try:
        worker_id = voice_changer.bulk_process.ident
        assert worker_id != get_ident()
        for _ in range(2):
            output_queue.get(timeout=5)
        assert events == [(4, worker_id), ("convert", worker_id), ("convert", worker_id)]
    finally:
        voice_changer.stop_convert_chunk_bulk()


def test_stop_convert_chunk_bulk_wakes_idle_worker_immediately():
    voice_changer = VoiceChanger()
    try:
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
    finally:
        voice_changer.stop_convert_chunk_bulk()
        voice_changer.rnnoise_processor.close()
