from abc import abstractmethod
from typing import Any

import numpy as np

from ...data_types.voice_changer_data_types import RVCInferencerInfo
from .inferencer import Inferencer

INT64_DTYPE: np.dtype[np.int64] = np.dtype(np.int64)
FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype(np.float32)


def ensure_c_contiguous(arr: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    """Return `arr` unchanged when already C-contiguous with `dtype`, otherwise convert."""
    if arr.dtype == dtype and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=dtype)


def extract_onnx_audio_output(raw_output: np.ndarray) -> np.ndarray:
    """Normalize 1D, (1, N), or (1, 1, N) ONNX vocoder output into a clipped 1D waveform."""
    audio = np.asarray(raw_output)
    if audio.ndim == 1:
        view = audio
    elif audio.ndim == 2 and audio.shape[0] == 1:
        view = audio[0]
    elif audio.ndim == 3 and audio.shape[0] == 1 and audio.shape[1] == 1:
        view = audio[0, 0]
    else:
        raise ValueError(f"Unexpected ONNX audio output shape: {audio.shape}")

    if view.flags.writeable and np.issubdtype(view.dtype, np.floating):
        np.clip(view, -1.0, 1.0, out=view)
        return view
    return np.clip(view, -1.0, 1.0)


class RVCInferencer(Inferencer):
    @abstractmethod
    def get_info(self) -> RVCInferencerInfo:
        pass

    @abstractmethod
    def infer(
        self,
        feats: np.ndarray,
        pitch_length: np.ndarray,
        pitch: np.ndarray,
        pitchf: np.ndarray,
        sid: np.ndarray,
        convert_length: int | None = None,
    ) -> np.ndarray:
        """音声を推論する (純粋 NumPy / ONNX)"""
        pass
