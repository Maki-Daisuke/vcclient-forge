from __future__ import annotations

from pathlib import Path

import numpy as np

from vcclient.device import DeviceConfig, OrtSingleOutputRunner, get_device

from ...data_types.voice_changer_data_types import PitchEstimatorInfo
from ...voice_changer_const import PitchEstimatorType
from .pitch_estimator import PitchEstimator, quantize_f0_mel_inplace


class RMVPEOnnxPitchEstimator(PitchEstimator):
    _THRESHOLD: np.ndarray = np.array([0.3], dtype=np.float32)
    _waveform_buf: np.ndarray | None = None
    _pitch_bufs: tuple[np.ndarray, np.ndarray] | None = None
    _coarse_bufs: tuple[np.ndarray, np.ndarray] | None = None
    _mel_scratch: np.ndarray | None = None
    _buf_slot: int = 0
    _ort_runner: OrtSingleOutputRunner | None = None

    def __init__(
        self,
        pitch_estimator_type: PitchEstimatorType,
        file: Path,
        device: DeviceConfig | int | None = None,
        *,
        device_id: DeviceConfig | int | None = None,
        rmvpe_samples: int | None = None,
    ):
        super().__init__()
        target = device if device is not None else (device_id if device_id is not None else 0)
        self.device = get_device(target) if isinstance(target, int) else target
        self.device_id = self.device.id
        self.file = file
        self.pitch_estimator_type = pitch_estimator_type
        self._fixed_rmvpe_samples: int | None = (
            int(rmvpe_samples) if (rmvpe_samples is not None and rmvpe_samples > 0) else None
        )

        self.f0_min = 50
        self.f0_max = 1100
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)

        self.onnx_session, self.candidate_onnx_providers, self.candidate_onnx_provider_options = (
            self.device.create_session(self.file, patch_type="rmvpe", rmvpe_samples=self._fixed_rmvpe_samples)
        )

    def _acquire_output_buffers(self, pitch_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (
            self._pitch_bufs is None
            or self._coarse_bufs is None
            or self._mel_scratch is None
            or self._pitch_bufs[0].shape[1] != pitch_length
        ):
            self._pitch_bufs = (
                np.empty((1, pitch_length), dtype=np.float32),
                np.empty((1, pitch_length), dtype=np.float32),
            )
            self._coarse_bufs = (
                np.empty((1, pitch_length), dtype=np.int64),
                np.empty((1, pitch_length), dtype=np.int64),
            )
            self._mel_scratch = np.empty((1, pitch_length), dtype=np.float64)
        slot = self._buf_slot
        self._buf_slot = slot ^ 1
        return self._coarse_bufs[slot], self._pitch_bufs[slot], self._mel_scratch

    def estimate_raw(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        window_length: int = 160,
        silence_front_sec: float = 0.0,
    ) -> np.ndarray:
        try:
            if not isinstance(audio, np.ndarray):
                raise TypeError(f"audio should be np.ndarray, got {type(audio)}")
            if audio.ndim != 1:
                raise RuntimeError(
                    f"Exception in {self.__class__.__name__} audio.ndim is not 1 (size: {audio.ndim}, {audio.shape})"
                )

            pitch_length = audio.shape[0] // window_length

            fixed_samples = self._fixed_rmvpe_samples
            if fixed_samples is not None:
                if audio.shape[0] >= fixed_samples:
                    tail = audio[audio.shape[0] - fixed_samples :]
                    if tail.dtype == np.float32 and tail.flags.c_contiguous:
                        waveform_2d = tail.reshape(1, fixed_samples)
                    else:
                        if self._waveform_buf is None or self._waveform_buf.shape[1] != fixed_samples:
                            self._waveform_buf = np.empty((1, fixed_samples), dtype=np.float32)
                        np.copyto(self._waveform_buf[0], tail, casting="unsafe")
                        waveform_2d = self._waveform_buf
                else:
                    if self._waveform_buf is None or self._waveform_buf.shape[1] != fixed_samples:
                        self._waveform_buf = np.empty((1, fixed_samples), dtype=np.float32)
                    pad_len = fixed_samples - audio.shape[0]
                    self._waveform_buf[0, :pad_len].fill(0.0)
                    np.copyto(self._waveform_buf[0, pad_len:], audio, casting="unsafe")
                    waveform_2d = self._waveform_buf
            else:
                # Centered STFT produces floor(samples / 160) + 1 mel frames.
                # The RMVPE checkpoint trainer recommends a multiple of 32 mel
                # frames to avoid degradation from padding inside the model:
                # https://github.com/w-okada/voice-changer/issues/930
                # Trim only Extra context to a multiple of 32 mel frames. If that
                # would remove current audio, pad instead to preserve the chunk.
                hop_samples = 160
                block_samples = 32 * hop_samples
                aligned_samples = ((audio.shape[0] + hop_samples) // block_samples) * block_samples - hop_samples
                minimum_samples = block_samples - hop_samples
                extra_samples = max(0, int(silence_front_sec * sample_rate))
                required_samples = max(0, audio.shape[0] - extra_samples)
                if aligned_samples >= max(minimum_samples, required_samples):
                    tail = audio[audio.shape[0] - aligned_samples :]
                    if tail.dtype == np.float32 and tail.flags.c_contiguous:
                        waveform_2d = tail.reshape(1, aligned_samples)
                    else:
                        if self._waveform_buf is None or self._waveform_buf.shape[1] != aligned_samples:
                            self._waveform_buf = np.empty((1, aligned_samples), dtype=np.float32)
                        np.copyto(self._waveform_buf[0], tail, casting="unsafe")
                        waveform_2d = self._waveform_buf
                else:
                    padded_samples = (
                        (audio.shape[0] + hop_samples + block_samples - 1) // block_samples
                    ) * block_samples - hop_samples
                    if self._waveform_buf is None or self._waveform_buf.shape[1] != padded_samples:
                        self._waveform_buf = np.empty((1, padded_samples), dtype=np.float32)
                    pad_len = padded_samples - audio.shape[0]
                    self._waveform_buf[0, :pad_len].fill(0.0)
                    np.copyto(self._waveform_buf[0, pad_len:], audio, casting="unsafe")
                    waveform_2d = self._waveform_buf

            runner = self._ort_runner
            if runner is None:
                runner = OrtSingleOutputRunner(
                    device_index=(self.device.device_index if self.device is not None else 0)
                )
                self._ort_runner = runner
            raw_pitch = runner.run(
                self.onnx_session,
                "pitchf",
                {
                    "waveform": waveform_2d,
                    "threshold": self._THRESHOLD,
                },
            )
            f0 = np.asarray(raw_pitch).reshape(-1)
            if pitch_length == 0:
                return f0[:0]
            if f0.shape[0] > pitch_length:
                return f0[f0.shape[0] - pitch_length :]
            return f0
        except Exception as e:
            raise RuntimeError(f"Exception in {self.__class__.__name__}: {e}") from e

    def estimate(
        self,
        audio: np.ndarray,
        prev_pitch: np.ndarray | None = None,
        up_key: int = 0,
        sample_rate: int = 16000,
        window_length: int = 0,
        silence_front_sec: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        try:
            if not isinstance(audio, np.ndarray):
                raise TypeError(f"audio should be np.ndarray, got {type(audio)}")
            if prev_pitch is not None and not isinstance(prev_pitch, np.ndarray):
                raise TypeError(f"prev_pitch should be np.ndarray, got {type(prev_pitch)}")

            if audio.ndim != 1:
                raise RuntimeError(
                    f"Exception in {self.__class__.__name__} audio.ndim is not 1 (size: {audio.ndim}, {audio.shape})"
                )
            if prev_pitch is not None and prev_pitch.ndim != 2:
                raise RuntimeError(
                    f"Exception in {self.__class__.__name__} prev_pitch.ndim is not 2 (size: {prev_pitch.ndim}, {prev_pitch.shape})"
                )

            pitch_length = audio.shape[0] // window_length
            f0 = self.estimate_raw(
                audio,
                sample_rate=sample_rate,
                window_length=window_length,
                silence_front_sec=silence_front_sec,
            )
            f0_coarse, pitch, mel_scratch = self._acquire_output_buffers(pitch_length)
            pitch_row = pitch[0]
            if f0.shape[0] < pitch_length:
                pad = pitch_length - f0.shape[0]
                pitch_row[:pad].fill(0.0)
                np.copyto(pitch_row[pad:], f0, casting="unsafe")
            elif pitch_length > 0:
                np.copyto(pitch_row, f0[f0.shape[0] - pitch_length :], casting="unsafe")

            if up_key != 0:
                pitch *= pow(2.0, up_key / 12.0)

            quantize_f0_mel_inplace(pitch, mel_scratch, f0_coarse)

        except Exception as e:
            raise RuntimeError(f"Exception in {self.__class__.__name__}: {e}") from e

        return f0_coarse, pitch

    def get_info(self) -> PitchEstimatorInfo:
        return PitchEstimatorInfo(
            pitch_estimator_type=self.pitch_estimator_type,
            model_file=self.file,
            device_id=self.device_id,
            candidate_onnx_providers=self.candidate_onnx_providers,
            candidate_onnx_provider_options=str(self.candidate_onnx_provider_options),
            onnx_providers=self.onnx_session.get_providers(),
            onnx_provider_options=str(self.onnx_session.get_provider_options()),
        )
