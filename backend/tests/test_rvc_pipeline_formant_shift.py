import math
from types import SimpleNamespace

import numpy as np
import pytest

from vcclient.device.coreml_patch import calculate_target_feats_length
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import (
    MAX_FORMANT_SHIFT,
    RVCPipeline,
    _prepare_formant_shifted_inputs,
    _quantize_f0_coarse,
)


def _make_stub_pipeline(
    *,
    is_f0: bool = True,
    chunk_sec: float = 0.5,
    extra_frame_sec: float = 0.34,
    formant_shift: float = 0.0,
    output_sr: int = 40000,
) -> tuple[RVCPipeline, list[dict[str, object]]]:
    pipeline = RVCPipeline.__new__(RVCPipeline)
    slot_info = RVCSlotInfo(
        slot_index=0,
        voice_changer_type="RVC",
        model_file="dummy.onnx",
        is_f0=is_f0,
        sample_rate=output_sr,
        emb_channels=768,
        pitch_estimator="rmvpe",
        version="v2",
        chunk_sec=chunk_sec,
        formant_shift=formant_shift,
    )
    pipeline._slot_info = slot_info
    pipeline.slot_index = 0
    pipeline.model_id = None
    pipeline.gpu_device_id = 0
    pipeline.emb_channels = 768
    pipeline.pitch_estimator_type = "rmvpe"
    pipeline.index_data = None
    pipeline._fixed_extra_frame_sec = extra_frame_sec
    pipeline.target_frames = pipeline._calculate_target_feats_length()

    calls: list[dict[str, object]] = []

    def extract_features(audio: np.ndarray) -> np.ndarray:
        frames_50fps = (audio.shape[0] - 80) // 320
        ramp = np.linspace(0.0, 1.0, frames_50fps, dtype=np.float32)[np.newaxis, :, np.newaxis]
        return np.broadcast_to(ramp, (1, frames_50fps, 768)).copy()

    def estimate(
        audio: np.ndarray,
        prev_pitch: np.ndarray | None,
        pitch_shift: int,
        sample_rate: int,
        processing_window: int,
        eff_extra_frame_sec: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        del prev_pitch, pitch_shift, sample_rate, processing_window
        frames_50fps = (audio.shape[0] - 80) // 320
        npy_offset = math.floor(eff_extra_frame_sec * 16000) // 360
        frames_100fps = frames_50fps * 2 - npy_offset * 2
        f0 = np.full((1, frames_100fps), 200.0, dtype=np.float32)
        coarse = _quantize_f0_coarse(f0[0])[np.newaxis, :]
        return coarse, f0

    def infer(
        feats: np.ndarray,
        feats_len: np.ndarray,
        pitch_coarse: np.ndarray,
        pitchf: np.ndarray,
        sid: np.ndarray,
        convert_length: int | None = None,
    ) -> np.ndarray:
        del sid
        calls.append(
            {
                "feats_shape": feats.shape,
                "feats_len": feats_len.copy(),
                "pitch_coarse_shape": pitch_coarse.shape,
                "pitchf_shape": pitchf.shape,
                "pitchf": pitchf.copy(),
                "convert_length": convert_length,
            }
        )
        samples_per_frame = output_sr // 100
        if is_f0 and pitchf.size > 0:
            f0_samples = np.repeat(pitchf[0].astype(np.float64), samples_per_frame)
            phase = 2.0 * np.pi * np.cumsum(f0_samples / float(output_sr))
            out = 0.6 * np.sin(phase)
            for harmonic in range(2, 13):
                freq = harmonic * f0_samples
                envelope = np.exp(-0.5 * ((freq - 1000.0) / 120.0) ** 2)
                out = out + envelope * np.sin(harmonic * phase)
            return out.astype(np.float32)
        total_samples = feats.shape[1] * samples_per_frame
        t = np.arange(total_samples, dtype=np.float32) / float(output_sr)
        return (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    pipeline.embedder = SimpleNamespace(extract_features=extract_features)
    pipeline.pitch_estimator = SimpleNamespace(estimate=estimate)
    pipeline.rvc = SimpleNamespace(infer=infer)

    snap = SimpleNamespace(
        extra_frame_sec=extra_frame_sec,
        noise_gate=-100.0,
        pitch_shift=0,
        index_ratio=0.0,
        formant_shift=formant_shift,
        chunk_sec=chunk_sec,
        pitch_estimator="rmvpe",
    )
    pipeline._snapshot_getter = lambda: snap
    pipeline.reset_buffers()
    return pipeline, calls


def _measure_f0_and_formant_centroid(audio: np.ndarray, sample_rate: int) -> tuple[float, float]:
    window = np.hanning(audio.shape[0])
    spectrum = np.abs(np.fft.rfft(audio * window))
    freqs = np.fft.rfftfreq(audio.shape[0], d=1.0 / sample_rate)

    f0_mask = (freqs >= 120.0) & (freqs <= 320.0)
    f0_peak = float(freqs[f0_mask][int(np.argmax(spectrum[f0_mask]))])

    formant_mask = (freqs >= 600.0) & (freqs <= 1600.0)
    weights = spectrum[formant_mask]
    centroid = float(np.sum(freqs[formant_mask] * weights) / np.sum(weights))
    return f0_peak, centroid


def test_formant_shift_keeps_target_frames_fixed_and_preserves_unwarped_buffers() -> None:
    expected_target = calculate_target_feats_length(0.5, 0.34, max_formant_shift=MAX_FORMANT_SHIFT)
    assert expected_target == 69

    chunk = np.full(8000, 0.2, dtype=np.float32)
    for shift in (-3.0, -1.5, 0.0, 1.5, 3.0):
        pipeline, calls = _make_stub_pipeline(is_f0=True, formant_shift=shift)
        out = pipeline.run(chunk, real_crossfade_sec=0.03)
        assert pipeline.target_frames == 69
        assert len(calls) == 1
        assert calls[0]["feats_shape"] == (1, 69, 768)
        assert list(calls[0]["feats_len"]) == [69]  # type: ignore[arg-type]
        assert calls[0]["pitch_coarse_shape"] == (1, 69)
        assert calls[0]["pitchf_shape"] == (1, 69)
        assert out.shape[0] == 21680
        # Buffers stay at unwarped 100fps source frame count (58) for FAISS/pitch history continuity.
        assert pipeline.feature_buffer.shape == (1, 58, 768)
        assert pipeline.pitchf_buffer is not None
        assert pipeline.pitchf_buffer.shape == (1, 58)


def test_formant_shift_preserves_f0_and_shifts_formant_centroid() -> None:
    chunk = np.full(8000, 0.2, dtype=np.float32)
    results: dict[float, tuple[float, float]] = {}

    for shift in (-3.0, 0.0, 3.0):
        pipeline, _ = _make_stub_pipeline(is_f0=True, formant_shift=shift, output_sr=40000)
        out = pipeline.run(chunk, real_crossfade_sec=0.03)
        assert out.shape[0] == 21680
        results[shift] = _measure_f0_and_formant_centroid(out, 40000)

    for shift, (f0_peak, _centroid) in results.items():
        assert f0_peak == pytest.approx(200.0, abs=4.0), f"F0 drifted at shift={shift}: {f0_peak}"

    _, low_centroid = results[-3.0]
    _, mid_centroid = results[0.0]
    _, high_centroid = results[3.0]
    assert low_centroid < mid_centroid - 100.0
    assert high_centroid > mid_centroid + 100.0


def test_formant_shift_keeps_voiced_unvoiced_boundary_discrete() -> None:
    feats = np.ones((1, 58, 4), dtype=np.float32)
    pitch = np.concatenate([np.zeros(20, dtype=np.float32), np.full(38, 240.0, dtype=np.float32)])[np.newaxis, :]
    shift = 2.5
    expected_f0 = 240.0 / (2.0 ** (shift / 12.0))

    _, pitch_coarse, pitch_warped = _prepare_formant_shifted_inputs(feats, pitch, shift, target_frames=69)

    assert pitch_warped.shape == (1, 69)
    assert pitch_coarse.shape == (1, 69)
    nonzero = pitch_warped[pitch_warped > 0.0]
    assert nonzero.size > 0
    assert np.allclose(nonzero, expected_f0, atol=1e-3)
    assert np.all(pitch_coarse[pitch_warped == 0.0] == 1)


def test_non_f0_pipeline_ignores_formant_shift_and_keeps_base_frames() -> None:
    chunk = np.full(8000, 0.2, dtype=np.float32)
    p_zero, calls_zero = _make_stub_pipeline(is_f0=False, formant_shift=0.0)
    p_shift, calls_shift = _make_stub_pipeline(is_f0=False, formant_shift=2.5)

    out_zero = p_zero.run(chunk, real_crossfade_sec=0.03)
    out_shift = p_shift.run(chunk, real_crossfade_sec=0.03)

    assert p_shift.target_frames == 58
    assert calls_shift[0]["feats_shape"] == (1, 58, 768)
    assert calls_zero[0]["feats_shape"] == (1, 58, 768)
    assert np.allclose(out_shift, out_zero)
