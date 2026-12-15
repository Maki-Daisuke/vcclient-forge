import numpy as np
import pytest

from vcclient.voice_changer.voice_change_manager.crossfade_processor import CrossfadeProcessor


def test_crossfade_processor_zero_size_does_not_raise():
    """Verify that crossfade_size=0 does not raise ValueError: v cannot be empty in convolve,

    and returns the expected output size.
    """
    processor = CrossfadeProcessor()
    output_audio_size = 480
    audio_buffer = np.linspace(-1.0, 1.0, 1000, dtype=np.float32)

    # Calling apply with crossfade_size=0 (previously raised ValueError in np.convolve)
    result = processor.apply(
        audio_with_overlap_buffer=audio_buffer,
        output_audio_size=output_audio_size,
        crossfade_size=0,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=100,
    )

    assert isinstance(result, np.ndarray)
    assert result.shape == (output_audio_size,)
    assert not np.isnan(result).any()
    # When crossfade is zero, it should safely slice the trailing output_audio_size samples
    assert np.allclose(result, audio_buffer[-output_audio_size:])


def test_crossfade_processor_negative_size():
    """Verify that negative crossfade_size is safely handled without raising."""
    processor = CrossfadeProcessor()
    output_audio_size = 256
    audio_buffer = np.ones(500, dtype=np.float32)

    result = processor.apply(
        audio_with_overlap_buffer=audio_buffer,
        output_audio_size=output_audio_size,
        crossfade_size=-10,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=50,
    )

    assert result.shape == (output_audio_size,)
    assert not np.isnan(result).any()


def test_crossfade_processor_normal_positive_crossfade():
    """Verify that positive crossfade_size executes crossfade as expected."""
    processor = CrossfadeProcessor()
    output_audio_size = 480
    crossfade_size = 48
    sola_search_frame = 24
    audio_buffer = np.sin(np.linspace(0, 10, 1000, dtype=np.float32))

    result = processor.apply(
        audio_with_overlap_buffer=audio_buffer,
        output_audio_size=output_audio_size,
        crossfade_size=crossfade_size,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=sola_search_frame,
    )

    assert result.shape == (output_audio_size,)
    assert not np.isnan(result).any()


def test_crossfade_processor_oversized_crossfade_clamped():
    """Verify that crossfade_size > output_audio_size does not raise broadcasting ValueError and safely clamps."""
    processor = CrossfadeProcessor()
    output_audio_size = 200
    oversized_crossfade = 400
    sola_search_frame = 50
    audio_buffer = np.sin(np.linspace(0, 10, 1000, dtype=np.float32))

    result = processor.apply(
        audio_with_overlap_buffer=audio_buffer,
        output_audio_size=output_audio_size,
        crossfade_size=oversized_crossfade,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=sola_search_frame,
    )

    assert result.shape == (output_audio_size,)
    assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "envelope_kind",
    ["rising_step", "rising_ramp", "falling_ramp"],
)
def test_crossfade_processor_unwindowed_correlation_envelope_transitions(envelope_kind: str):
    """Verify unwindowed SOLA correlation finds the true offset across amplitude transitions."""
    output_audio_size = 400
    crossfade_size = 200
    sola_search_frame = 48
    true_offset = 24
    t = np.arange(2000, dtype=np.float32)

    if envelope_kind == "rising_step":
        env = np.where(t < output_audio_size + int(crossfade_size * 0.4), 0.3, 1.0)
    elif envelope_kind == "rising_ramp":
        env = np.clip((t - (output_audio_size - 50)) / 300.0, 0.1, 1.0)
    else:
        env = np.clip(1.0 - (t - (output_audio_size - 50)) / 300.0, 0.1, 1.0)

    sig = (env * np.sin(2 * np.pi * t / 20.0)).astype(np.float32)
    chunk1 = sig[: output_audio_size + crossfade_size + sola_search_frame].copy()
    chunk2 = sig[
        output_audio_size - true_offset : output_audio_size
        - true_offset
        + output_audio_size
        + crossfade_size
        + sola_search_frame
    ].copy()

    processor = CrossfadeProcessor()
    processor.apply(
        audio_with_overlap_buffer=chunk1,
        output_audio_size=output_audio_size,
        crossfade_size=crossfade_size,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=sola_search_frame,
    )
    out2 = processor.apply(
        audio_with_overlap_buffer=chunk2,
        output_audio_size=output_audio_size,
        crossfade_size=crossfade_size,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=sola_search_frame,
    )

    assert out2.shape == (output_audio_size,)
    assert out2.dtype == np.float32
    assert np.allclose(out2, sig[output_audio_size : 2 * output_audio_size], atol=1e-5)


def test_crossfade_processor_stores_raw_copy_and_preserves_unity_gain():
    """Verify prev_rest_buffer stores an unwindowed float32 copy and blending sums to unity gain."""
    output_audio_size = 200
    crossfade_size = 80
    sola_search_frame = 24
    buf_len = output_audio_size + crossfade_size + sola_search_frame

    processor = CrossfadeProcessor()
    chunk1 = np.ones(buf_len, dtype=np.float32)
    processor.apply(
        audio_with_overlap_buffer=chunk1,
        output_audio_size=output_audio_size,
        crossfade_size=crossfade_size,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=sola_search_frame,
    )
    chunk1.fill(0.0)

    assert processor.prev_rest_buffer.dtype == np.float32
    assert processor.prev_rest_buffer.shape == (crossfade_size,)
    assert np.allclose(processor.prev_rest_buffer, 1.0, atol=1e-6)

    prev_buf = processor.prev_rest_buffer
    prev_data_ptr = prev_buf.ctypes.data

    chunk2 = np.ones(buf_len, dtype=np.float32)
    out2 = processor.apply(
        audio_with_overlap_buffer=chunk2,
        output_audio_size=output_audio_size,
        crossfade_size=crossfade_size,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=sola_search_frame,
    )

    assert np.allclose(out2, 1.0, atol=1e-6)
    assert processor.prev_rest_buffer is prev_buf
    assert processor.prev_rest_buffer.ctypes.data == prev_data_ptr

    chunk3 = np.zeros(buf_len, dtype=np.float64)
    processor.apply(
        audio_with_overlap_buffer=chunk3,
        output_audio_size=output_audio_size,
        crossfade_size=crossfade_size,
        crossfade_offset=0.0,
        crossfade_end=1.0,
        sola_search_frame=sola_search_frame,
    )

    assert processor.prev_rest_buffer is prev_buf
    assert processor.prev_rest_buffer.ctypes.data == prev_data_ptr
    assert processor.prev_rest_buffer.dtype == np.float32
    assert np.allclose(processor.prev_rest_buffer, 0.0)
