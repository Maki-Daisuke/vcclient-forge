import math
from abc import ABC, abstractmethod

import numpy as np

from vcclient.voice_changer.data_types.voice_changer_data_types import PitchEstimatorInfo

RVC_F0_MIN = 50.0
RVC_F0_MAX = 1100.0
RVC_F0_MEL_MIN = 1127.0 * math.log(1.0 + RVC_F0_MIN / 700.0)
RVC_F0_MEL_MAX = 1127.0 * math.log(1.0 + RVC_F0_MAX / 700.0)
RVC_F0_MEL_SCALE = 254.0 / (RVC_F0_MEL_MAX - RVC_F0_MEL_MIN)


def sanitize_nonfinite_inplace(arr: np.ndarray) -> None:
    """Zero out NaN and +/-Inf in-place without allocating 5 boolean mask arrays when already finite."""
    flat = arr.reshape(-1)
    if flat.size > 0 and not math.isfinite(float(np.dot(flat, flat))):
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def quantize_f0_mel_inplace(pitch: np.ndarray, mel_scratch: np.ndarray, coarse_out: np.ndarray) -> None:
    """Quantize continuous Hz pitch into RVC coarse mel bins 1..255 without allocating temporary arrays."""
    np.copyto(mel_scratch, pitch)
    np.maximum(mel_scratch, 0.0, out=mel_scratch)
    mel_scratch /= 700.0
    np.log1p(mel_scratch, out=mel_scratch)
    mel_scratch *= 1127.0
    mel_scratch -= RVC_F0_MEL_MIN
    mel_scratch *= RVC_F0_MEL_SCALE
    mel_scratch += 1.0
    np.maximum(mel_scratch, 1.0, out=mel_scratch)
    np.minimum(mel_scratch, 255.0, out=mel_scratch)
    np.rint(mel_scratch, out=mel_scratch)
    np.copyto(coarse_out, mel_scratch, casting="unsafe")


class PitchEstimator(ABC):
    @abstractmethod
    def estimate(
        self,
        audio: np.ndarray,
        prev_pitch: np.ndarray | None = None,
        up_key: int = 0,
        sample_rate: int = 16000,
        window_length: int = 0,
        silence_front_sec: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """音声データから10msごとのf0を抽出する

        Args:
            audio: 音声データ (np.ndarray, float32, 1D: [n])
            prev_pitch: 前回までに抽出したF0 (np.ndarray, float32/float64, 2D: [1, m])
            up_key: 音程の上昇キー (半音単位)
            sample_rate: サンプリング周波数 (Hz)
            window_length: 窓長
            silence_front_sec: 音声の前の無音長 (秒)

        Returns:
            pitch_coarse: メル尺度表現を整数に正規化したもの (np.ndarray, int, [1, n])
            pitch: 累積F0 (np.ndarray, float32/float64, [1, n])
        """
        ...

    def estimate_raw(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        window_length: int = 160,
        silence_front_sec: float = 0.0,
    ) -> np.ndarray:
        """音声データから10msごとの未シフト生F0 (Hz, 1D float32) を抽出する。"""
        _, pitch = self.estimate(
            audio,
            prev_pitch=None,
            up_key=0,
            sample_rate=sample_rate,
            window_length=window_length,
            silence_front_sec=silence_front_sec,
        )
        return pitch[0]

    @abstractmethod
    def get_info(self) -> PitchEstimatorInfo:
        """ピッチ推定器の情報を取得する"""
        ...
