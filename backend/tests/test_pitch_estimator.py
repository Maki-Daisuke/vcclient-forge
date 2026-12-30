from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from tests.conftest import SyntheticAstraF0ExportSuite
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxastraf0_pitch_estimator import (
    AstraF0OnnxPitchEstimator,
)
from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxfcpe_pitch_estimator import (
    FCPEOnnxPitchEstimator,
)
from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxrmvpe_pitch_estimator import (
    RMVPEOnnxPitchEstimator,
)


def _build_echo_frame_rmvpe_onnx(path: Path) -> Path:
    """Build a real ORT RMVPE model returning `pitchf[t] = 100 + mean(waveform[160*t : 160*(t+1)])` plus 1 tail frame."""
    waveform = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
    threshold = helper.make_tensor_value_info("threshold", TensorProto.FLOAT, [1])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "frames"])

    ax1 = helper.make_tensor("ax1", TensorProto.INT64, [1], [1])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    base_f0 = helper.make_tensor("base_f0", TensorProto.FLOAT, [1], [100.0])
    pad_spec = helper.make_tensor("pad_spec", TensorProto.INT64, [4], [0, 0, 80, 80])

    nodes = [
        helper.make_node("Pad", ["waveform", "pad_spec", "zero"], ["padded_wave"]),
        helper.make_node("Unsqueeze", ["padded_wave", "ax1"], ["wave_3d"]),
        helper.make_node("AveragePool", ["wave_3d"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Squeeze", ["pooled", "ax1"], ["frame_mean"]),
        helper.make_node("Mul", ["threshold", "zero"], ["th_zero"]),
        helper.make_node("Add", ["frame_mean", "base_f0"], ["shifted"]),
        helper.make_node("Add", ["shifted", "th_zero"], ["pitchf"]),
    ]
    graph = helper.make_graph(
        nodes,
        "echo_frame_rmvpe",
        [waveform, threshold],
        [pitchf],
        initializer=[ax1, zero, base_f0, pad_spec],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


@pytest.fixture(scope="module")
def echo_rmvpe_onnx(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_echo_frame_rmvpe_onnx(tmp_path_factory.mktemp("echo_rmvpe") / "echo_rmvpe.onnx")


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("rmvpe", "rmvpe"),
        ("fcpe", "fcpe"),
        ("astraf0", "astraf0"),
        ("harvest", "astraf0"),
        ("dio", "astraf0"),
        ("crepe", "astraf0"),
        ("pm", "astraf0"),
        ("rmvpe_onnx", "astraf0"),
        ("unknown_something", "astraf0"),
    ],
)
def test_normalize_pitch_estimator_whitelist(raw_value: str, expected: str) -> None:
    from vcclient.voice_changer.model_catalog.data_types import StoredModelParams

    assert RVCSlotInfo.normalize_pitch_estimator(raw_value) == expected
    assert StoredModelParams.normalize_pitch_estimator(raw_value) == expected


def test_pitch_estimator_manager_falls_back_to_astraf0(synthetic_rvc_modules: object) -> None:
    from vcclient.voice_changer.voice_change_manager.pitch_estimator.pitch_estimator_manager import (
        PitchEstimatorManager,
    )

    rmvpe = PitchEstimatorManager.load_pitch_estimator("rmvpe", device=0)
    assert rmvpe.get_info().pitch_estimator_type == "rmvpe"
    fcpe = PitchEstimatorManager.load_pitch_estimator("fcpe", device=0)
    assert fcpe.get_info().pitch_estimator_type == "fcpe"
    fallback = PitchEstimatorManager.load_pitch_estimator("harvest", device=0)  # type: ignore[arg-type]
    assert fallback.get_info().pitch_estimator_type == "astraf0"


def test_rmvpe_onnx_estimation_handles_short_audio() -> None:
    """Verify RMVPE handles ultra-short audio (< 0.139s / 2224 samples) and estimates 440 Hz accurately."""
    rmvpe_path = Path("modules/rmvpe/rmvpe_20231006.onnx")
    if not rmvpe_path.exists():
        pytest.skip("modules/rmvpe/rmvpe_20231006.onnx is not present")

    estimator = RMVPEOnnxPitchEstimator(pitch_estimator_type="rmvpe", file=rmvpe_path, device=0)
    sr = 16000
    for duration in (0.05, 0.12, 0.5):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        pitch_coarse, pitch = estimator.estimate(
            audio=audio,
            prev_pitch=None,
            up_key=0,
            sample_rate=sr,
            window_length=160,
            silence_front_sec=0.0,
        )
        expected_frames = len(audio) // 160
        assert pitch_coarse.shape == (1, expected_frames)
        assert pitch.shape == (1, expected_frames)
        if duration == 0.5:
            assert 430.0 < float(pitch[0, expected_frames // 2]) < 450.0


def test_fcpe_onnx_estimation_handles_short_audio_and_440hz() -> None:
    """Verify FCPE handles ultra-short audio chunks and estimates 440 Hz pitch within range."""
    fcpe_path = Path("modules/fcpe/fcpe.onnx")
    if not fcpe_path.exists():
        pytest.skip("modules/fcpe/fcpe.onnx is not present")

    estimator = FCPEOnnxPitchEstimator(pitch_estimator_type="fcpe", file=fcpe_path, device=0)
    sr = 16000
    for duration in (0.05, 0.12, 0.5):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        pitch_coarse, pitch = estimator.estimate(
            audio=audio,
            prev_pitch=None,
            up_key=0,
            sample_rate=sr,
            window_length=160,
            silence_front_sec=0.0,
        )
        expected_frames = len(audio) // 160
        assert pitch_coarse.shape == (1, expected_frames)
        assert pitch.shape == (1, expected_frames)
        if duration == 0.5:
            valid_f0 = pitch[0, pitch[0] > 0]
            assert valid_f0.size > 0
            assert 430.0 < float(np.median(valid_f0)) < 450.0


def test_astraf0_exporter_matches_pytorch_on_synthetic_weights(
    synthetic_astraf0_export_suite: SyntheticAstraF0ExportSuite,
) -> None:
    """Verify synthetic AstraF0 ONNX export matches PyTorch output across 4-multiple and non-4-multiple lengths."""
    import onnxruntime as ort

    assert "torch" not in sys.modules
    sess = ort.InferenceSession(str(synthetic_astraf0_export_suite.onnx_path), providers=["CPUExecutionProvider"])

    with np.load(synthetic_astraf0_export_suite.cases_npz) as cases:
        for samples in synthetic_astraf0_export_suite.sample_lengths:
            wave = cases[f"wave_{samples}"]
            expected = cases[f"expected_{samples}"]
            actual = sess.run(["f0_hz"], {"waveform": wave})[0]
            assert actual.shape == expected.shape
            np.testing.assert_array_equal(actual > 0, expected > 0)
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=5e-2)


def test_astraf0_onnx_estimation_handles_short_audio_and_440hz() -> None:
    """Verify bundled AstraF0 handles ultra-short audio chunks and estimates 440 Hz pitch within range."""
    from vcclient.voice_changer.module_manager import get_module_filepath

    astraf0_path = get_module_filepath("astraf0.onnx")
    if not astraf0_path.exists():
        pytest.skip("astraf0.onnx is not present")

    estimator = AstraF0OnnxPitchEstimator(pitch_estimator_type="astraf0", file=astraf0_path, device=0)
    sr = 16000
    for duration in (0.05, 0.12, 0.5):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        pitch_coarse, pitch = estimator.estimate(
            audio=audio,
            prev_pitch=None,
            up_key=0,
            sample_rate=sr,
            window_length=160,
            silence_front_sec=0.0,
        )
        expected_frames = len(audio) // 160
        assert pitch_coarse.shape == (1, expected_frames)
        assert pitch.shape == (1, expected_frames)
        if duration == 0.5:
            valid_f0 = pitch[0, pitch[0] > 0]
            assert valid_f0.size > 0
            assert 425.0 < float(np.median(valid_f0)) < 455.0


@pytest.mark.parametrize(
    ("samples", "silence_front_sec", "aligned_samples"),
    [
        (160, 0.32, 4960),
        (3200, 0.32, 4960),
        (4800, 0.32, 4960),
        (4960, 0.32, 4960),
        (4961, 0.32, 4960),
        (5120, 0.32, 4960),
        (10080, 0.32, 10080),
        (10240, 0.32, 10080),
        (18080, 1.0, 15200),
        (34080, 2.0, 30560),
    ],
)
def test_rmvpe_aligns_mel_frames_preserving_latest_audio_and_pitch(
    echo_rmvpe_onnx: Path,
    samples: int,
    silence_front_sec: float,
    aligned_samples: int,
) -> None:
    estimator = RMVPEOnnxPitchEstimator("rmvpe", echo_rmvpe_onnx, device=0)
    audio = (np.arange(samples, dtype=np.float32) + 1.0) * 0.01

    raw = estimator.estimate_raw(audio, sample_rate=16000, window_length=160, silence_front_sec=silence_front_sec)
    coarse, pitch = estimator.estimate(audio, sample_rate=16000, window_length=160, silence_front_sec=silence_front_sec)

    assert (aligned_samples // 160 + 1) % 32 == 0
    retained = min(samples, aligned_samples)
    aligned_wave = np.zeros(aligned_samples, dtype=np.float32)
    aligned_wave[-retained:] = audio[-retained:]
    ref_raw = estimator.onnx_session.run(
        ["pitchf"],
        {
            "waveform": aligned_wave.reshape(1, aligned_samples),
            "threshold": np.array([0.3], dtype=np.float32),
        },
    )[0].reshape(-1)
    expected_frames = samples // 160
    expected = (
        np.pad(ref_raw, (expected_frames - len(ref_raw), 0))
        if len(ref_raw) < expected_frames
        else ref_raw[-expected_frames:]
    )
    assert raw.shape == (min(len(ref_raw), expected_frames),)
    np.testing.assert_allclose(raw, expected[-raw.shape[0] :], rtol=1e-5, atol=1e-5)
    assert coarse.shape == pitch.shape == (1, expected_frames)
    np.testing.assert_allclose(pitch[0], expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("extra_sec", "expected_samples"), [(0.0, 10080), (0.009, 10080), (0.01, 4960)])
def test_rmvpe_preserves_current_chunk_when_extra_is_too_short(
    echo_rmvpe_onnx: Path,
    extra_sec: float,
    expected_samples: int,
) -> None:
    estimator = RMVPEOnnxPitchEstimator("rmvpe", echo_rmvpe_onnx, device=0)
    audio = (np.arange(5120, dtype=np.float32) + 1.0) * 0.01

    _, pitch = estimator.estimate(audio, sample_rate=16000, window_length=160, silence_front_sec=extra_sec)

    retained = min(len(audio), expected_samples)
    aligned_wave = np.zeros(expected_samples, dtype=np.float32)
    aligned_wave[-retained:] = audio[-retained:]
    ref_raw = estimator.onnx_session.run(
        ["pitchf"],
        {
            "waveform": aligned_wave.reshape(1, expected_samples),
            "threshold": np.array([0.3], dtype=np.float32),
        },
    )[0].reshape(-1)
    expected_frames = len(audio) // 160
    np.testing.assert_allclose(pitch[0], ref_raw[-expected_frames:], rtol=1e-5, atol=1e-5)
