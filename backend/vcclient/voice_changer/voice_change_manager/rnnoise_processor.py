from __future__ import annotations

import ctypes
import importlib.util
import platform
import sys
import threading
from pathlib import Path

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


def _process_frames_in_place(lib: ctypes.CDLL, state: int, buf: np.ndarray, frame_count: int) -> None:
    base_addr = buf.ctypes.data
    step_bytes = RNNOISE_FRAME_SIZE * _FLOAT_SIZE
    for idx in range(frame_count):
        ptr = ctypes.cast(base_addr + idx * step_bytes, _FLOAT_PTR)
        lib.rnnoise_process_frame(state, ptr, ptr)


class RnnoiseProcessor:
    """Stateful streaming RNNoise wrapper operating directly on float32 audio."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: int | None = None
        self._last_sample_rate: int | None = None
        self._cushioned: bool = False
        self._resample_primed: bool = False
        self._in_fifo: np.ndarray = np.empty(0, dtype=np.float32)
        self._out_fifo: np.ndarray = np.empty(0, dtype=np.float32)
        self._resampler_to_48k: sr.Resampler | None = None
        self._resampler_from_48k: sr.Resampler | None = None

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
        self._in_fifo = np.empty(0, dtype=np.float32)
        self._out_fifo = np.empty(0, dtype=np.float32)
        self._resampler_to_48k = None
        self._resampler_from_48k = None

    def ensure_loaded(self) -> None:
        """Eagerly load the native RNNoise library and allocate state."""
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

    def _process_48k_locked(self, lib: ctypes.CDLL, state: int, samples_48k: np.ndarray) -> np.ndarray:
        n = int(samples_48k.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.float32)

        if not self._cushioned and n % RNNOISE_FRAME_SIZE == 0:
            buf = np.ascontiguousarray(samples_48k * _PCM_SCALE, dtype=np.float32)
            _process_frames_in_place(lib, state, buf, n // RNNOISE_FRAME_SIZE)
            buf *= _INV_PCM_SCALE
            return buf

        if not self._cushioned:
            self._in_fifo = np.zeros(RNNOISE_FRAME_SIZE, dtype=np.float32)
            self._cushioned = True

        scaled = np.ascontiguousarray(samples_48k * _PCM_SCALE, dtype=np.float32)
        self._in_fifo = np.concatenate((self._in_fifo, scaled)) if self._in_fifo.size else scaled
        frame_count = int(self._in_fifo.shape[0]) // RNNOISE_FRAME_SIZE
        if frame_count > 0:
            full_len = frame_count * RNNOISE_FRAME_SIZE
            work = np.ascontiguousarray(self._in_fifo[:full_len], dtype=np.float32)
            self._in_fifo = self._in_fifo[full_len:].copy()
            _process_frames_in_place(lib, state, work, frame_count)
            work *= _INV_PCM_SCALE
            self._out_fifo = np.concatenate((self._out_fifo, work)) if self._out_fifo.size else work

        assert self._out_fifo.shape[0] >= n, "RNNoise cushioned FIFO invariant violated"
        out = self._out_fifo[:n].copy()
        self._out_fifo = self._out_fifo[n:].copy()
        return out

    def process(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Denoise a 1D mono audio chunk at `sample_rate` and return float32 audio."""
        if waveform.ndim != 1:
            raise ValueError(f"RNNoise expects a 1D mono waveform, got shape {waveform.shape}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if waveform.size == 0:
            return np.empty(0, dtype=np.float32)

        samples = np.nan_to_num(
            np.asarray(waveform, dtype=np.float32),
            copy=True,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        with self._lock:
            if self._last_sample_rate is not None and self._last_sample_rate != sample_rate:
                self._reset_locked()
            self._last_sample_rate = sample_rate
            lib, state = self._ensure_state_locked()

            if sample_rate == RNNOISE_SAMPLE_RATE:
                return self._process_48k_locked(lib, state, samples)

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
            denoised_48k = self._process_48k_locked(lib, state, upsampled)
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
