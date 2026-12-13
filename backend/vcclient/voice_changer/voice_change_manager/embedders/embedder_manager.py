from __future__ import annotations

from vcclient.device import DeviceConfig
from vcclient.logger import logger

from ...module_manager import get_module_filepath
from ...slot_manager.embedder_metadata import get_channel_layer_config
from ...voice_changer_const import EmbedderType
from .contentvec_onnx import ContentvecOnnx
from .embedder import Embedder

_EMBEDDER_MODULE_FILES: dict[EmbedderType, str] = {
    "contentvec": "contentvec-f.onnx",
    "japanese-hubert-base": "rinna_hubert_base-f.onnx",
}


class EmbedderManager:
    @classmethod
    def get_embedder(
        cls,
        embedder_type: EmbedderType,
        device: DeviceConfig | int | None = None,
        *,
        emb_channels: int = 768,
        device_id: DeviceConfig | int | None = None,
    ) -> Embedder:
        target = device if device is not None else (device_id if device_id is not None else 0)
        try:
            return cls.load_embedder(embedder_type, target, emb_channels=emb_channels)
        except Exception as e:
            logger.error("load embedder failed. %s", e)
            raise RuntimeError(f"{e}")

    @classmethod
    def load_embedder(
        cls,
        embedder_type: EmbedderType,
        device: DeviceConfig | int | None = None,
        *,
        emb_channels: int = 768,
        device_id: DeviceConfig | int | None = None,
    ) -> Embedder:
        target = device if device is not None else (device_id if device_id is not None else 0)
        if embedder_type not in _EMBEDDER_MODULE_FILES:
            raise RuntimeError(f"Unknown Embedder {embedder_type}")
        layer, _ = get_channel_layer_config(emb_channels)
        file = get_module_filepath(_EMBEDDER_MODULE_FILES[embedder_type])
        return ContentvecOnnx().load_model(file, target, layer, embedder_type=embedder_type)
