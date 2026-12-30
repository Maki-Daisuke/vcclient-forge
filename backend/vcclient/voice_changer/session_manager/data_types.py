from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from vcclient.server.api_common import ApiErrorResponse

from ..voice_changer_const import PitchEstimatorType, VoiceChangerInputMode

SessionStatus: TypeAlias = Literal["stopped", "starting", "running"]
BoostIndexDisabledReason: TypeAlias = Literal["zero_ratio", "too_large", "unsupported"]

LOCKED_SESSION_FIELDS: tuple[str, ...] = (
    "model_id",
    "chunk_sec",
    "pitch_estimator",
    "extra_frame_sec",
    "boost_mode",
    "compute_device_id",
    "input_mode",
    "audio_input_device_index",
    "audio_input_device_channel",
    "audio_output_device_index",
    "audio_monitor_device_index",
    "audio_input_device_sample_rate",
    "audio_output_device_sample_rate",
    "audio_monitor_device_sample_rate",
    "audio_input_wasapi_exclusive",
    "audio_output_wasapi_exclusive",
    "audio_monitor_wasapi_exclusive",
)


class SessionSnapshot(BaseModel):
    """Self-contained immutable runtime configuration snapshot for a conversion session."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    model_id: str
    input_pitch_shift: int = 0
    pitch_shift: int = 0
    index_ratio: float = 0.0
    formant_shift: float = 0.0
    chunk_sec: float = 0.5
    pitch_estimator: PitchEstimatorType = "astraf0"
    extra_frame_sec: float = 0.5
    boost_mode: bool = False
    compute_device_id: int = Field(
        default=0,
        validation_alias=AliasChoices("compute_device_id", "gpu_device_id_int"),
    )
    input_mode: VoiceChangerInputMode = Field(
        default="client",
        validation_alias=AliasChoices("input_mode", "voice_changer_input_mode"),
    )
    audio_input_device_index: int = -1
    audio_input_device_channel: int = Field(default=1, ge=1)
    audio_output_device_index: int = -1
    audio_monitor_device_index: int = -1
    audio_input_device_sample_rate: int = -1
    audio_output_device_sample_rate: int = -1
    audio_monitor_device_sample_rate: int = -1
    audio_input_wasapi_exclusive: bool = False
    audio_output_wasapi_exclusive: bool = False
    audio_monitor_wasapi_exclusive: bool = False
    input_gain: float = Field(
        default=2.0,
        validation_alias=AliasChoices("input_gain", "audio_input_device_gain"),
    )
    output_gain: float = Field(
        default=1.0,
        validation_alias=AliasChoices("output_gain", "audio_output_device_gain"),
    )
    enable_high_pass_filter: bool = False
    high_pass_filter_cutoff: float = 100.0
    enable_low_pass_filter: bool = False
    low_pass_filter_cutoff: float = 12000.0
    enable_noise_suppression: bool = True
    noise_gate: float = -60.0
    pass_through: bool = False
    recording: bool = Field(
        default=False,
        validation_alias=AliasChoices("recording", "recording_started"),
    )
    enable_performance_monitor: bool = True
    realtime_process_status_enabled: bool = True
    realtime_output_status_enabled: bool = True


class SessionState(BaseModel):
    """Canonical lifecycle state returned by GET / PUT / DELETE /api/session."""

    status: SessionStatus = "stopped"
    snapshot: SessionSnapshot | None = None
    locked_fields: list[str] = Field(default_factory=lambda: list(LOCKED_SESSION_FIELDS))
    input_sample_rate: int | None = None
    output_sample_rate: int | None = None
    monitor_sample_rate: int | None = None
    boost_index_disabled_reason: BoostIndexDisabledReason | None = None
    last_error: ApiErrorResponse | None = None
