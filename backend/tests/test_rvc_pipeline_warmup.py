from unittest.mock import MagicMock

import numpy as np
import pytest

from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.voice_change_manager.vc_pipelines import pipeline_manager, rvc_pipeline
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline


@pytest.fixture
def mock_rvc_pipeline():
    pipeline = RVCPipeline.__new__(RVCPipeline)
    slot_info = RVCSlotInfo(
        slot_index=9999,
        voice_changer_type="RVC",
        model_file="dummy.onnx",
        chunk_sec=0.2,
        embedder="auto",
        emb_channels=768,
        pitch_estimator="rmvpe",
    )
    pipeline._slot_info = slot_info
    pipeline.slot_index = 9999
    pipeline.model_id = None
    pipeline.gpu_device_id = 0
    pipeline.pitch_estimator_type = "rmvpe"
    pipeline.embedder = MagicMock()
    pipeline.rvc = MagicMock()
    pipeline.pitch_estimator = MagicMock()
    pipeline.index_data = None
    pipeline.reset_buffers()
    return pipeline


def test_warmup_invokes_run_with_synthetic_audio(mock_rvc_pipeline: RVCPipeline):
    """Verify that warmup generates a 440Hz sine wave matching chunk_sec and calls run()."""
    executed_audio: list[np.ndarray] = []

    def mock_run(audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        executed_audio.append(audio.copy())
        # Simulate dirty buffers during inference
        mock_rvc_pipeline.audio_buffer = np.ones(16384, dtype=float) * 999.0
        mock_rvc_pipeline.is_gate_open = False
        return np.zeros(100, dtype=float)

    mock_rvc_pipeline.run = mock_run

    mock_rvc_pipeline.warmup()

    assert len(executed_audio) == 1
    audio = executed_audio[0]
    expected_sample_count = int(round(0.2 * 16000))  # 3200 samples
    assert len(audio) == expected_sample_count
    assert audio.dtype == np.float32
    # Ensure it's not silent (e.g. max amplitude near 0.1)
    assert np.max(np.abs(audio)) > 0.05

    # Verify that buffers were fully reset after warmup
    assert np.all(mock_rvc_pipeline.audio_buffer == 0.0)
    assert mock_rvc_pipeline.is_gate_open is True
    assert mock_rvc_pipeline.noise_gate_below_threshold_samples == 0


def test_warmup_propagates_error_and_resets_buffers(mock_rvc_pipeline: RVCPipeline):
    """Verify that a failed warmup resets buffers and reports the error to the caller."""

    def mock_run_fail(audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        mock_rvc_pipeline.audio_buffer = np.ones(16384, dtype=float) * 42.0
        raise RuntimeError("Simulated inference engine failure")

    mock_rvc_pipeline.run = mock_run_fail

    with pytest.raises(RuntimeError, match="Simulated inference engine failure"):
        mock_rvc_pipeline.warmup()

    # Buffers must still be reset
    assert np.all(mock_rvc_pipeline.audio_buffer == 0.0)
    assert mock_rvc_pipeline.is_gate_open is True


def test_warmup_skips_when_pipeline_incomplete():
    """Verify that warmup safely skips when pipeline components are not yet initialized."""
    pipeline = RVCPipeline.__new__(RVCPipeline)
    # Does not have embedder, rvc, etc.
    pipeline.warmup()  # Must not crash


@pytest.mark.parametrize("search_fails", [False, True])
def test_warmup_tunes_faiss_with_index_ratio_zero(mock_rvc_pipeline, monkeypatch, search_fails):
    import faiss

    pipeline = mock_rvc_pipeline
    assert pipeline.slot_info.index_ratio == 0
    pipeline.run = MagicMock()
    index = faiss.IndexFlatL2(768)
    index.add(np.ones((32, 768), dtype=np.float32))
    pipeline.index_data = index

    active_threads = 8
    clock_ns = 0
    measurements = []

    def set_threads(count):
        nonlocal active_threads
        active_threads = count

    def search(vectors, top_k):
        nonlocal clock_ns
        assert vectors.shape == (10, 768)
        assert vectors.dtype == np.float32
        assert top_k == 1
        measurements.append(active_threads)
        if search_fails and active_threads == 2:
            raise RuntimeError("FAISS search failed")
        clock_ns += {1: 1_000_000, 2: 350_000, 4: 300_000, 6: 400_000}[active_threads]

    monkeypatch.setattr(index, "search", search)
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
        pipeline.reset_buffers()
        pipeline.warmup()
        assert measurements == [1] * 4 + [2] * 4 + [4] * 4 + [6] * 4


@pytest.mark.parametrize("warmup_error", [False, True])
def test_pipeline_manager_warms_up_after_construction(monkeypatch, warmup_error):
    class FakePipeline:
        def __init__(self, slot):
            self.slot = slot
            self.warmup = MagicMock(side_effect=RuntimeError("warmup failed") if warmup_error else None)

    monkeypatch.setattr(pipeline_manager, "RVCPipeline", FakePipeline)
    slot = RVCSlotInfo(slot_index=0, model_file="model.onnx")
    pipeline = pipeline_manager.PipelineManager.get_pipeline(slot)
    assert pipeline.slot is slot
    pipeline.warmup.assert_called_once_with()
