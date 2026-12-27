from __future__ import annotations

import ctypes
import importlib.util
import math
import platform
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import samplerate as sr

from vcclient.logger import logger

RNNOISE_SAMPLE_RATE = 48000
RNNOISE_FRAME_SIZE = 480
_PCM_SCALE = np.float32(32768.0)
_INV_PCM_SCALE = np.float32(1.0 / 32768.0)
_FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
_FLOAT_SIZE = ctypes.sizeof(ctypes.c_float)

_lib_lock = threading.Lock()
_cached_lib: ctypes.CDLL | None = None


def _shared_library_filename(system_name: str | None = None) -> str:
    system = system_name if system_name is not None else platform.system()
    if system == "Windows":
        return "rnnoise.dll"
    if system == "Darwin":
        return "librnnoise.dylib"
    if system == "Linux":
        return "librnnoise.so"
    raise OSError(f"Unsupported operating system for RNNoise: {system}")


def resolve_rnnoise_library_path() -> Path:
    """Locate the native RNNoise shared library without importing `pyrnnoise`."""
    lib_name = _shared_library_filename()

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        frozen_candidate = Path(meipass) / "pyrnnoise" / lib_name
        if frozen_candidate.is_file():
            return frozen_candidate

    spec = importlib.util.find_spec("pyrnnoise")
    if spec is not None and spec.submodule_search_locations:
        for location in spec.submodule_search_locations:
            candidate = Path(location) / lib_name
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(f"RNNoise shared library '{lib_name}' was not found.")


def _get_rnnoise_lib() -> ctypes.CDLL:
    global _cached_lib
    if _cached_lib is not None:
        return _cached_lib

    with _lib_lock:
        if _cached_lib is not None:
            return _cached_lib
        lib_path = resolve_rnnoise_library_path()
        lib = ctypes.CDLL(str(lib_path))
        lib.rnnoise_get_frame_size.argtypes = []
        lib.rnnoise_get_frame_size.restype = ctypes.c_int
        lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        lib.rnnoise_create.restype = ctypes.c_void_p
        lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        lib.rnnoise_destroy.restype = None
        lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, _FLOAT_PTR, _FLOAT_PTR]
        lib.rnnoise_process_frame.restype = ctypes.c_float

        frame_size = int(lib.rnnoise_get_frame_size())
        assert frame_size == RNNOISE_FRAME_SIZE, f"Unexpected RNNoise frame size: {frame_size}"
        logger.info("Loaded RNNoise native library: %s (frame_size=%d)", lib_path.name, frame_size)
        _cached_lib = lib
        return lib


def _sanitize_nonfinite_1d(buf: np.ndarray) -> None:
    if buf.size > 0 and not math.isfinite(float(np.dot(buf, buf))):
        np.nan_to_num(buf, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _process_frames_in_place(
    lib: ctypes.CDLL,
    state: int,
    ptrs: tuple[Any, ...],
    frame_count: int,
) -> None:
    for idx in range(frame_count):
        ptr = ptrs[idx]
        lib.rnnoise_process_frame(state, ptr, ptr)


class RnnoiseProcessor:
    """Stateful streaming RNNoise wrapper operating directly on float32 audio."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: int | None = None
        self._last_sample_rate: int | None = None
        self._cushioned: bool = False
        self._resample_primed: bool = False
        self._up_resample_primed: bool = False
        self._up_in_accum: int = 0
        self._down_48k_accum: int = 0
        self._work_buf: np.ndarray = np.empty(0, dtype=np.float32)
        self._work_ptrs: tuple[Any, ...] = ()
        self._out_view_buf: np.ndarray = np.empty(0, dtype=np.float32)
        self._resample_in_buf: np.ndarray = np.empty(0, dtype=np.float32)
        self._in_fifo_buf: np.ndarray = np.empty(0, dtype=np.float32)
        self._in_start: int = 0
        self._in_end: int = 0
        self._out_fifo_buf: np.ndarray = np.empty(0, dtype=np.float32)
        self._out_start: int = 0
        self._out_end: int = 0
        self._resampler_to_48k: sr.Resampler | None = None
        self._resampler_from_48k: sr.Resampler | None = None
        self._empty_f32: np.ndarray = np.empty(0, dtype=np.float32)
        self._empty_f32.flags.writeable = False

    def _ensure_work_buf_locked(self, min_samples: int) -> np.ndarray:
        if self._work_buf.shape[0] < min_samples:
            frames = (max(min_samples, 24000) + RNNOISE_FRAME_SIZE - 1) // RNNOISE_FRAME_SIZE
            cap = frames * RNNOISE_FRAME_SIZE
            buf = np.empty(cap, dtype=np.float32)
            base_addr = buf.ctypes.data
            step_bytes = RNNOISE_FRAME_SIZE * _FLOAT_SIZE
            self._work_ptrs = tuple(ctypes.cast(base_addr + idx * step_bytes, _FLOAT_PTR) for idx in range(frames))
            self._work_buf = buf
        return self._work_buf

    @staticmethod
    def _ensure_fifo_space(
        buf: np.ndarray,
        start: int,
        end: int,
        add_len: int,
    ) -> tuple[np.ndarray, int, int]:
        if end + add_len <= buf.shape[0]:
            return buf, start, end
        active = end - start
        if active + add_len <= buf.shape[0]:
            if active > 0:
                buf[:active] = buf[start:end]
            return buf, 0, active
        new_cap = max(buf.shape[0] * 2, (active + add_len) * 2, RNNOISE_FRAME_SIZE * 8)
        new_buf = np.empty(new_cap, dtype=np.float32)
        if active > 0:
            new_buf[:active] = buf[start:end]
        return new_buf, 0, active

    def _ensure_state_locked(self) -> tuple[ctypes.CDLL, int]:
        lib = _get_rnnoise_lib()
        if self._state is None:
            raw_state = lib.rnnoise_create(None)
            if not raw_state:
                raise RuntimeError("rnnoise_create returned NULL")
            self._state = int(raw_state)
        return (lib, self._state)

    def _reset_locked(self) -> None:
        if self._state is not None and _cached_lib is not None:
            _cached_lib.rnnoise_destroy(self._state)
        self._state = None
        self._last_sample_rate = None
        self._cushioned = False
        self._resample_primed = False
        self._up_resample_primed = False
        self._up_in_accum = 0
        self._down_48k_accum = 0
        self._in_start = 0
        self._in_end = 0
        self._out_start = 0
        self._out_end = 0
        self._resampler_to_48k = None
        self._resampler_from_48k = None

    def ensure_loaded(self) -> None:
        """Eagerly load the native RNNoise library and allocate state."""
        if self._state is not None and _cached_lib is not None:
            return
        with self._lock:
            self._ensure_state_locked()

    def reset(self) -> None:
        """Reset GRU hidden state, frame FIFOs, and resamplers."""
        with self._lock:
            self._reset_locked()

    def close(self) -> None:
        """Destroy native RNNoise state."""
        self.reset()

    def __del__(self) -> None:
        try:
            if getattr(self, "_state", None) is not None and _cached_lib is not None:
                _cached_lib.rnnoise_destroy(self._state)
                self._state = None
        except Exception:
            pass

    def _process_48k_locked(
        self,
        lib: ctypes.CDLL,
        state: int,
        samples_48k: np.ndarray,
        *,
        sanitize: bool,
        copy_output: bool,
    ) -> np.ndarray:
        n = int(samples_48k.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.float32)

        if not self._cushioned and n % RNNOISE_FRAME_SIZE == 0:
            buf = self._ensure_work_buf_locked(n)[:n]
            np.copyto(buf, samples_48k, casting="unsafe")
            if sanitize:
                _sanitize_nonfinite_1d(buf)
            buf *= _PCM_SCALE
            _process_frames_in_place(lib, state, self._work_ptrs, n // RNNOISE_FRAME_SIZE)
            buf *= _INV_PCM_SCALE
            return buf.copy() if copy_output else buf

        if not self._cushioned:
            self._in_fifo_buf, self._in_start, self._in_end = self._ensure_fifo_space(
                self._in_fifo_buf, 0, 0, RNNOISE_FRAME_SIZE + n
            )
            self._in_fifo_buf[:RNNOISE_FRAME_SIZE].fill(0.0)
            self._in_end = RNNOISE_FRAME_SIZE
            self._cushioned = True

        self._in_fifo_buf, self._in_start, self._in_end = self._ensure_fifo_space(
            self._in_fifo_buf, self._in_start, self._in_end, n
        )
        dst_in = self._in_fifo_buf[self._in_end : self._in_end + n]
        np.copyto(dst_in, samples_48k, casting="unsafe")
        if sanitize:
            _sanitize_nonfinite_1d(dst_in)
        dst_in *= _PCM_SCALE
        self._in_end += n

        avail_in = self._in_end - self._in_start
        frame_count = avail_in // RNNOISE_FRAME_SIZE
        if frame_count > 0:
            full_len = frame_count * RNNOISE_FRAME_SIZE
            work = self._ensure_work_buf_locked(full_len)[:full_len]
            np.copyto(work, self._in_fifo_buf[self._in_start : self._in_start + full_len])
            self._in_start += full_len
            if self._in_start == self._in_end:
                self._in_start = 0
                self._in_end = 0
            _process_frames_in_place(lib, state, self._work_ptrs, frame_count)
            work *= _INV_PCM_SCALE
            self._out_fifo_buf, self._out_start, self._out_end = self._ensure_fifo_space(
                self._out_fifo_buf, self._out_start, self._out_end, full_len
            )
            np.copyto(self._out_fifo_buf[self._out_end : self._out_end + full_len], work)
            self._out_end += full_len

        assert self._out_end - self._out_start >= n, "RNNoise cushioned FIFO invariant violated"
        src_out = self._out_fifo_buf[self._out_start : self._out_start + n]
        if copy_output:
            out = src_out.copy()
        else:
            if self._out_view_buf.shape[0] < n:
                self._out_view_buf = np.empty(max(n, 24000), dtype=np.float32)
            out = self._out_view_buf[:n]
            np.copyto(out, src_out)
        self._out_start += n
        if self._out_start == self._out_end:
            self._out_start = 0
            self._out_end = 0
        return out

    def _process_48k_streaming_locked(
        self,
        lib: ctypes.CDLL,
        state: int,
        samples_48k: np.ndarray,
        *,
        sanitize: bool,
        copy_output: bool,
    ) -> np.ndarray:
        n = int(samples_48k.shape[0])
        if n == 0:
            return self._empty_f32.copy() if copy_output else self._empty_f32

        if self._in_start == self._in_end and n % RNNOISE_FRAME_SIZE == 0:
            buf = self._ensure_work_buf_locked(n)[:n]
            np.copyto(buf, samples_48k, casting="unsafe")
            if sanitize:
                _sanitize_nonfinite_1d(buf)
            buf *= _PCM_SCALE
            _process_frames_in_place(lib, state, self._work_ptrs, n // RNNOISE_FRAME_SIZE)
            buf *= _INV_PCM_SCALE
            return buf.copy() if copy_output else buf

        self._in_fifo_buf, self._in_start, self._in_end = self._ensure_fifo_space(
            self._in_fifo_buf, self._in_start, self._in_end, n
        )
        dst_in = self._in_fifo_buf[self._in_end : self._in_end + n]
        np.copyto(dst_in, samples_48k, casting="unsafe")
        if sanitize:
            _sanitize_nonfinite_1d(dst_in)
        self._in_end += n

        avail_in = self._in_end - self._in_start
        frame_count = avail_in // RNNOISE_FRAME_SIZE
        if frame_count == 0:
            return self._empty_f32.copy() if copy_output else self._empty_f32

        full_len = frame_count * RNNOISE_FRAME_SIZE
        work = self._ensure_work_buf_locked(full_len)[:full_len]
        np.copyto(work, self._in_fifo_buf[self._in_start : self._in_start + full_len])
        self._in_start += full_len
        if self._in_start == self._in_end:
            self._in_start = 0
            self._in_end = 0
        work *= _PCM_SCALE
        _process_frames_in_place(lib, state, self._work_ptrs, frame_count)
        work *= _INV_PCM_SCALE
        return work.copy() if copy_output else work

    def process_streaming(self, waveform: np.ndarray, sample_rate: int, *, copy_output: bool = False) -> np.ndarray:
        """Denoise a 1D mono stream without adding a 480-sample cushion delay.

        Emits only complete 10 ms (480-sample @ 48 kHz) frames and retains any
        partial remainder in the internal FIFO for the next call or `flush_and_reset()`.
        """
        if waveform.ndim != 1:
            raise ValueError(f"RNNoise expects a 1D mono waveform, got shape {waveform.shape}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if waveform.size == 0:
            return self._empty_f32.copy() if copy_output else self._empty_f32

        with self._lock:
            if (self._last_sample_rate is not None and self._last_sample_rate != sample_rate) or self._cushioned:
                self._reset_locked()
            self._last_sample_rate = sample_rate
            lib, state = self._ensure_state_locked()

            if sample_rate == RNNOISE_SAMPLE_RATE:
                return self._process_48k_streaming_locked(lib, state, waveform, sanitize=True, copy_output=copy_output)

            n = waveform.shape[0]
            if self._resample_in_buf.shape[0] < n:
                self._resample_in_buf = np.empty(max(n, 24000), dtype=np.float32)
            samples = self._resample_in_buf[:n]
            np.copyto(samples, waveform, casting="unsafe")
            _sanitize_nonfinite_1d(samples)

            if self._resampler_to_48k is None or self._resampler_from_48k is None:
                self._resampler_to_48k = sr.Resampler("sinc_fastest", channels=1)
                self._resampler_from_48k = sr.Resampler("sinc_fastest", channels=1)

            upsampled = np.asarray(
                self._resampler_to_48k.process(
                    samples,
                    RNNOISE_SAMPLE_RATE / float(sample_rate),
                    end_of_input=False,
                ),
                dtype=np.float32,
            )
            if not self._up_resample_primed:
                self._up_in_accum += n
                if upsampled.shape[0] > 0:
                    self._up_resample_primed = True
                    expected_48k = int(round(self._up_in_accum * RNNOISE_SAMPLE_RATE / float(sample_rate)))
                    deficit_up = expected_48k - int(upsampled.shape[0])
                    if deficit_up > 0:
                        self._in_fifo_buf, self._in_start, self._in_end = self._ensure_fifo_space(
                            self._in_fifo_buf, self._in_start, self._in_end, deficit_up
                        )
                        self._in_fifo_buf[self._in_end : self._in_end + deficit_up].fill(0.0)
                        self._in_end += deficit_up
            denoised_48k = self._process_48k_streaming_locked(lib, state, upsampled, sanitize=False, copy_output=False)
            if denoised_48k.size == 0:
                return self._empty_f32.copy() if copy_output else self._empty_f32
            resampled_back = np.asarray(
                self._resampler_from_48k.process(
                    denoised_48k,
                    float(sample_rate) / RNNOISE_SAMPLE_RATE,
                    end_of_input=False,
                ),
                dtype=np.float32,
            )
            if not self._resample_primed:
                self._down_48k_accum += int(denoised_48k.shape[0])
                if resampled_back.shape[0] > 0:
                    self._resample_primed = True
                    expected_out = int(round(self._down_48k_accum * float(sample_rate) / RNNOISE_SAMPLE_RATE))
                    deficit_down = expected_out - int(resampled_back.shape[0])
                    if deficit_down > 0:
                        resampled_back = np.concatenate((np.zeros(deficit_down, dtype=np.float32), resampled_back))
            return resampled_back

    def flush_and_reset(self) -> np.ndarray:
        """Flush any partial uncushioned remainder and reset RNNoise state."""
        with self._lock:
            if self._in_end <= self._in_start or self._cushioned:
                self._reset_locked()
                return np.empty(0, dtype=np.float32)
            tail_48k = self._in_fifo_buf[self._in_start : self._in_end].copy()
            if (
                self._last_sample_rate is not None
                and self._last_sample_rate != RNNOISE_SAMPLE_RATE
                and self._resampler_from_48k is not None
            ):
                flushed = np.asarray(
                    self._resampler_from_48k.process(
                        tail_48k,
                        float(self._last_sample_rate) / RNNOISE_SAMPLE_RATE,
                        end_of_input=not self._resample_primed,
                    ),
                    dtype=np.float32,
                )
            else:
                flushed = tail_48k
            self._reset_locked()
            return flushed

    def process(self, waveform: np.ndarray, sample_rate: int, *, copy_output: bool = True) -> np.ndarray:
        """Denoise a 1D mono audio chunk at `sample_rate` and return float32 audio."""
        if waveform.ndim != 1:
            raise ValueError(f"RNNoise expects a 1D mono waveform, got shape {waveform.shape}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if waveform.size == 0:
            return np.empty(0, dtype=np.float32)

        with self._lock:
            if (self._last_sample_rate is not None and self._last_sample_rate != sample_rate) or (
                not self._cushioned and (self._in_end > self._in_start or self._up_resample_primed)
            ):
                self._reset_locked()
            self._last_sample_rate = sample_rate
            lib, state = self._ensure_state_locked()

            if sample_rate == RNNOISE_SAMPLE_RATE:
                return self._process_48k_locked(lib, state, waveform, sanitize=True, copy_output=copy_output)

            n = waveform.shape[0]
            if self._resample_in_buf.shape[0] < n:
                self._resample_in_buf = np.empty(max(n, 24000), dtype=np.float32)
            samples = self._resample_in_buf[:n]
            np.copyto(samples, waveform, casting="unsafe")
            _sanitize_nonfinite_1d(samples)

            if self._resampler_to_48k is None or self._resampler_from_48k is None:
                self._resampler_to_48k = sr.Resampler("sinc_fastest", channels=1)
                self._resampler_from_48k = sr.Resampler("sinc_fastest", channels=1)

            upsampled = np.asarray(
                self._resampler_to_48k.process(
                    samples,
                    RNNOISE_SAMPLE_RATE / float(sample_rate),
                    end_of_input=False,
                ),
                dtype=np.float32,
            )
            denoised_48k = self._process_48k_locked(lib, state, upsampled, sanitize=False, copy_output=False)
            resampled_back = np.asarray(
                self._resampler_from_48k.process(
                    denoised_48k,
                    float(sample_rate) / RNNOISE_SAMPLE_RATE,
                    end_of_input=False,
                ),
                dtype=np.float32,
            )
            if not self._resample_primed:
                self._resample_primed = True
                if resampled_back.shape[0] < samples.shape[0]:
                    pad = np.zeros(samples.shape[0] - resampled_back.shape[0], dtype=np.float32)
                    resampled_back = np.concatenate((pad, resampled_back))
            return resampled_back
