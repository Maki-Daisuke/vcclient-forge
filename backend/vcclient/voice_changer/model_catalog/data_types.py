from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, PrivateAttr, field_validator

from ..voice_changer_const import (
    EmbedderSelection,
    InferencerType,
    PitchEstimatorType,
    VoiceChangerType,
)


class StoredModelParams(BaseModel):
    """Per-model metadata and default conversion settings stored in `params.json`."""

    model_config = ConfigDict(protected_namespaces=())

    id: str
    voice_changer_type: VoiceChangerType = "RVC"
    name: str = ""
    model_file: str | None = None
    index_file: str | None = None
    icon_file: str | None = None
    icon_revision: int = 0
    is_onnx: bool = True
    inferencer_type: InferencerType = "onnxRVC"
    sample_rate: int = -1
    is_f0: bool = True
    embedder: EmbedderSelection = "auto"
    metadata_embedder: str | None = None
    emb_channels: int = 768
    pitch_estimator: PitchEstimatorType = "astraf0"
    version: str = ""
    chunk_sec: float = 0.5
    input_pitch_shift: int = 0
    pitch_shift: int = 0
    index_ratio: float = 0.0
    formant_shift: float = 0.0
    boost_mode: bool = False

    _onnx_migrated: bool = PrivateAttr(default=True)
    _legacy_raw_embedder: object = PrivateAttr(default=None)
    _legacy_raw_emb_channels: object = PrivateAttr(default=None)

    def mark_onnx_migration_pending(self, *, raw_embedder: object, raw_emb_channels: object) -> None:
        """Keep unmigrated raw `params.json` fields until ONNX metadata inspection succeeds."""
        self._onnx_migrated = False
        self._legacy_raw_embedder = raw_embedder
        self._legacy_raw_emb_channels = raw_emb_channels

    def mark_onnx_migrated(self) -> None:
        """Mark ONNX metadata migration as complete so all fields persist to `params.json`."""
        self._onnx_migrated = True
        self._legacy_raw_embedder = None
        self._legacy_raw_emb_channels = None

    def dump_params_json(self) -> str:
        """Serialize `params.json`, omitting unconfirmed migration fields when ONNX was unreadable."""
        if self._onnx_migrated:
            return self.model_dump_json(indent=4)
        payload = self.model_dump(exclude={"metadata_embedder", "emb_channels"})
        if self._legacy_raw_embedder is not None:
            payload["embedder"] = self._legacy_raw_embedder
        else:
            payload.pop("embedder", None)
        if self._legacy_raw_emb_channels is not None:
            payload["emb_channels"] = self._legacy_raw_emb_channels
        return json.dumps(payload, indent=4)

    @field_validator("emb_channels", mode="before")
    @classmethod
    def validate_emb_channels(cls, value: object) -> int:
        if value not in (256, 768):
            raise ValueError("emb_channels must be 256 or 768")
        return int(value)

    @field_validator("metadata_embedder", mode="before")
    @classmethod
    def normalize_metadata_embedder(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("metadata_embedder must be a string or null")
        trimmed = value.strip()
        return trimmed if trimmed and trimmed.lower() != "none" else None

    @field_validator("pitch_estimator", mode="before")
    @classmethod
    def normalize_pitch_estimator(cls, value: str) -> str:
        if value not in ("rmvpe", "fcpe", "astraf0"):
            return "astraf0"
        return value

    @field_validator("inferencer_type", mode="before")
    @classmethod
    def normalize_inferencer_type(cls, value: str) -> str:
        if value in ("onnxRVC", "onnxRVCNono"):
            return value
        if isinstance(value, str) and "Nono" in value:
            return "onnxRVCNono"
        return "onnxRVC"

    def to_model(self, model_dir_has_icon: bool | None = None) -> Model:
        """Convert stored params to the clean wire `Model` DTO."""
        has_icon = model_dir_has_icon if model_dir_has_icon is not None else (self.icon_file is not None)
        return Model(
            id=self.id,
            name=self.name,
            sample_rate=self.sample_rate,
            supports_f0=self.is_f0,
            has_index=self.index_file is not None and self.index_file.strip() != "",
            embedder=self.embedder,
            metadata_embedder=self.metadata_embedder,
            emb_channels=self.emb_channels,
            version=self.version,
            has_icon=has_icon,
            icon_revision=self.icon_revision,
            input_pitch_shift=self.input_pitch_shift,
            pitch_shift=self.pitch_shift,
            index_ratio=self.index_ratio,
            formant_shift=self.formant_shift,
            chunk_sec=self.chunk_sec,
            pitch_estimator=self.pitch_estimator,
            boost_mode=self.boost_mode,
        )


class Model(BaseModel):
    """Domain API model catalog entry."""

    id: str
    name: str
    sample_rate: int
    supports_f0: bool
    has_index: bool
    embedder: EmbedderSelection
    metadata_embedder: str | None = None
    emb_channels: int = 768
    version: str
    has_icon: bool
    icon_revision: int
    input_pitch_shift: int = 0
    pitch_shift: int
    index_ratio: float
    formant_shift: float = 0.0
    chunk_sec: float
    pitch_estimator: PitchEstimatorType
    boost_mode: bool = False


class ModelUpdate(BaseModel):
    """Mutable catalog metadata and per-model conversion defaults accepted by `PUT /api/models/{id}`."""

    name: str | None = None
    embedder: EmbedderSelection | None = None
    input_pitch_shift: int | None = None
    pitch_shift: int | None = None
    index_ratio: float | None = None
    formant_shift: float | None = None
    chunk_sec: float | None = None
    pitch_estimator: PitchEstimatorType | None = None
    boost_mode: bool | None = None


class ModelOrder(BaseModel):
    """Explicit catalog display ordering payload for `PUT /api/models/order`."""

    model_ids: list[str]
