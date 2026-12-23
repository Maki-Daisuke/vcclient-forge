from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime

from vcclient.device import DeviceConfig, OrtSingleOutputRunner, get_device
from vcclient.logger import logger

from ...data_types.voice_changer_data_types import EmbedderInfo
from ...voice_changer_const import EmbedderType
from .embedder import Embedder


class ContentvecOnnx(Embedder):
    model_file: Path
    embedder_type: EmbedderType = "contentvec"
    deviceId: int = 0
    layer: int = 12
    candidate_onnx_providers: list[str] = []
    candidate_onnx_provider_options: Any = None
    onnx_session: onnxruntime.InferenceSession
    isHalf: bool | None = None
    device: DeviceConfig | None = None
    _output_names: list[str] | None = None
    _input_buf: np.ndarray | None = None
    _ort_runner: OrtSingleOutputRunner | None = None

    def load_model(
        self,
        model_file: Path,
        device: DeviceConfig | int = 0,
        layer: int = 12,
        *,
        device_id: DeviceConfig | int | None = None,
        embedder_type: EmbedderType = "contentvec",
    ) -> Embedder:
        target = device if device_id is None else device_id
        self.device = get_device(target) if isinstance(target, int) else target
        self.model_file = model_file
        self.embedder_type = embedder_type
        self.deviceId = self.device.id
        self.layer = layer
        self._output_names = ["units9"] if layer == 9 else ["unit12"]
        if self._ort_runner is not None:
            self._ort_runner.clear()
            self._ort_runner = None

        self.onnx_session, self.candidate_onnx_providers, self.candidate_onnx_provider_options = (
            self.device.create_session(model_file, patch_type="embedder")
        )

        first_input_type = self.onnx_session.get_inputs()[0].type
        if first_input_type == "tensor(float)":
            self.isHalf = False
        else:
            self.isHalf = None

        logger.info(
            "Embedder ONNX model loaded: %s (embedder_type=%s, layer=%d, providers=%s)",
            self.model_file,
            self.embedder_type,
            self.layer,
            self.onnx_session.get_providers(),
        )
        return self

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        try:
            if not isinstance(audio, np.ndarray):
                raise TypeError(f"audio must be a numpy array, got {type(audio).__name__}")
            if audio.ndim != 1:
                logger.error(
                    "Exception in %s audio.ndim is not 1 (size: %s, %s)",
                    self.__class__.__name__,
                    audio.ndim,
                    audio.shape,
                )
                raise RuntimeError(
                    f"Exeption in {self.__class__.__name__} audio.ndim is not 1 (size :{audio.ndim}, {audio.shape})"
                )
            target_dtype = np.dtype(np.float16 if self.isHalf else np.float32)
            n = audio.shape[0]
            if audio.dtype == target_dtype and audio.flags.c_contiguous:
                audio_2d = audio.reshape(1, n)
            else:
                if self._input_buf is None or self._input_buf.shape != (1, n) or self._input_buf.dtype != target_dtype:
                    self._input_buf = np.empty((1, n), dtype=target_dtype)
                np.copyto(self._input_buf[0], audio, casting="unsafe")
                audio_2d = self._input_buf

            output_name = (
                self._output_names[0] if self._output_names is not None else ("units9" if self.layer == 9 else "unit12")
            )
            runner = self._ort_runner
            if runner is None:
                runner = OrtSingleOutputRunner(
                    device_index=(self.device.device_index if self.device is not None else 0)
                )
                self._ort_runner = runner
            return runner.run(self.onnx_session, output_name, {"audio": audio_2d})
        except Exception as e:
            raise RuntimeError(f"Exeption in {self.__class__.__name__}", e)

    def get_info(self):
        return EmbedderInfo(
            embedder_type=self.embedder_type,
            model_file=self.model_file,
            device_id=self.deviceId,
            candidate_onnx_providers=self.candidate_onnx_providers,
            candidate_onnx_provider_options=str(self.candidate_onnx_provider_options),
            onnx_providers=self.onnx_session.get_providers(),
            onnx_provider_options=str(self.onnx_session.get_provider_options()),
        )
