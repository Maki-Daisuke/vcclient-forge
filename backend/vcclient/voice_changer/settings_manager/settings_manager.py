from __future__ import annotations

import json
import math
import threading
import uuid
from pathlib import Path

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from vcclient.device import (
    DeviceConfig,
    format_compute_device_key,
    get_device_catalog,
    reconcile_persisted_compute_device,
)
from vcclient.server.api_common import DomainApiError, compute_etag, verify_if_match

from .. import voice_changer_const
from ..data_types.data_types import load_audio_settings_json
from ..voice_changer_const import VoiceChangerInputMode


class UserSettings(BaseModel):
    """Persisted user default settings managed purely without runtime side effects."""

    model_config = ConfigDict(populate_by_name=True)

    model_id: str | None = None
    input_mode: VoiceChangerInputMode = Field(
        default="client",
        validation_alias=AliasChoices("input_mode", "voice_changer_input_mode"),
    )
    compute_device_id: int = Field(
        default=0,
        validation_alias=AliasChoices("compute_device_id", "gpu_device_id_int"),
    )
    compute_device_key: str | None = None
    default_chunk_sec: float | None = None
    extra_frame_sec: float = 0.5
    boost_mode: bool = False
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
    enable_performance_monitor: bool = True
    realtime_process_status_enabled: bool = True
    realtime_output_status_enabled: bool = True


def _validate_finite_range(name: str, value: float, low: float, high: float) -> None:
    if not math.isfinite(value) or not (low <= value <= high):
        raise DomainApiError(422, "validation_error", f"{name} must be between {low} and {high}.")


def validate_user_settings(settings: UserSettings) -> None:
    """Validate domain constraints for UserSettings before persisting."""
    catalog = get_device_catalog()
    if not (0 <= settings.compute_device_id < len(catalog)):
        raise DomainApiError(
            422,
            "invalid_compute_device",
            f"Compute device ID {settings.compute_device_id} does not exist in catalog.",
            {"compute_device_id": settings.compute_device_id},
        )

    _validate_finite_range("extra_frame_sec", settings.extra_frame_sec, 0.01, 2.0)
    if settings.default_chunk_sec is not None:
        _validate_finite_range("default_chunk_sec", settings.default_chunk_sec, 0.05, 5.0)
    if not math.isfinite(settings.input_gain) or settings.input_gain < 0.0:
        raise DomainApiError(422, "validation_error", "input_gain must be non-negative.")
    if not math.isfinite(settings.output_gain) or settings.output_gain < 0.0:
        raise DomainApiError(422, "validation_error", "output_gain must be non-negative.")
    _validate_finite_range("noise_gate", settings.noise_gate, -100.0, 0.0)

    if not math.isfinite(settings.high_pass_filter_cutoff) or not (1.0 <= settings.high_pass_filter_cutoff <= 24000.0):
        raise DomainApiError(
            422,
            "invalid_filter_cutoff",
            "high_pass_filter_cutoff must be between 1 and 24000 Hz.",
            {"field": "high_pass_filter_cutoff"},
        )
    if not math.isfinite(settings.low_pass_filter_cutoff) or not (1.0 <= settings.low_pass_filter_cutoff <= 24000.0):
        raise DomainApiError(
            422,
            "invalid_filter_cutoff",
            "low_pass_filter_cutoff must be between 1 and 24000 Hz.",
            {"field": "low_pass_filter_cutoff"},
        )
    if settings.high_pass_filter_cutoff >= settings.low_pass_filter_cutoff:
        raise DomainApiError(
            422,
            "invalid_filter_cutoff",
            "high_pass_filter_cutoff must be strictly less than low_pass_filter_cutoff.",
        )

    for role, rate in (
        ("input", settings.audio_input_device_sample_rate),
        ("output", settings.audio_output_device_sample_rate),
        ("monitor", settings.audio_monitor_device_sample_rate),
    ):
        if rate != -1 and rate <= 0:
            raise DomainApiError(
                422,
                "invalid_audio_device",
                f"Invalid {role} sample rate {rate}; specify a positive rate or -1 for default.",
                {"role": role, "sample_rate": rate},
            )

    input_rate = (
        voice_changer_const.CLIENT_AUDIO_SAMPLE_RATE
        if settings.input_mode == "client"
        else settings.audio_input_device_sample_rate
    )
    if input_rate > 0:
        nyquist = input_rate / 2.0
        if settings.enable_high_pass_filter and settings.high_pass_filter_cutoff >= nyquist:
            raise DomainApiError(
                422,
                "invalid_filter_cutoff",
                f"high_pass_filter_cutoff must be below Nyquist frequency ({nyquist} Hz).",
                {"field": "high_pass_filter_cutoff", "nyquist": nyquist},
            )
        if settings.enable_low_pass_filter and settings.low_pass_filter_cutoff >= nyquist:
            raise DomainApiError(
                422,
                "invalid_filter_cutoff",
                f"low_pass_filter_cutoff must be below Nyquist frequency ({nyquist} Hz).",
                {"field": "low_pass_filter_cutoff", "nyquist": nyquist},
            )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


_lock = threading.RLock()


def _config_path() -> Path:
    return Path(voice_changer_const.ConfigFile)


def _sync_configuration_manager(
    compute_device_id: int,
    compute_device_key: str | None,
    default_chunk_sec: float | None,
    boost_mode: bool,
) -> None:
    from ..configuration_manager.configuration_manager import ConfigurationManager

    cm = ConfigurationManager._instance
    if cm is not None:
        cm.voice_changer_configuration.gpu_device_id_int = compute_device_id
        cm.voice_changer_configuration.compute_device_key = compute_device_key
        cm.voice_changer_configuration.default_chunk_sec = default_chunk_sec
        cm.voice_changer_configuration.boost_mode = boost_mode


def _read_settings_locked() -> UserSettings:
    config_path = _config_path()
    if not config_path.exists():
        return UserSettings()
    raw = load_audio_settings_json(config_path.read_text(encoding="utf-8"))
    settings = UserSettings.model_validate(raw)
    catalog = get_device_catalog()
    next_id, next_key, next_chunk = reconcile_persisted_compute_device(
        raw,
        settings.compute_device_id,
        settings.compute_device_key,
        settings.default_chunk_sec,
        catalog=catalog,
    )
    settings.compute_device_id = next_id
    settings.compute_device_key = next_key
    settings.default_chunk_sec = next_chunk
    return settings


def _load_or_init_for_persist_locked() -> UserSettings:
    config_path = _config_path()
    if config_path.exists():
        return _read_settings_locked()
    from ..configuration_manager.configuration_manager import ConfigurationManager

    cm = ConfigurationManager._instance
    if cm is not None:
        return UserSettings.model_validate(cm.voice_changer_configuration.model_dump())
    return UserSettings()


def get_settings() -> tuple[UserSettings, str]:
    """Load persisted UserSettings and its ETag without mutating runtime audio state."""
    with _lock:
        settings = _read_settings_locked()
        return settings, compute_etag(settings.model_dump())


def update_settings(
    new_settings: UserSettings,
    *,
    if_match: str | None = None,
) -> tuple[UserSettings, str]:
    """Validate and persist UserSettings atomically without triggering pipeline rebuilds."""
    with _lock:
        current = _read_settings_locked()
        verify_if_match(if_match, compute_etag(current.model_dump()))
        validate_user_settings(new_settings)
        catalog = get_device_catalog()
        target_key = format_compute_device_key(catalog[new_settings.compute_device_id])
        if new_settings.compute_device_id != current.compute_device_id or new_settings.default_chunk_sec is not None:
            new_settings.compute_device_key = target_key
        elif current.compute_device_key is not None and new_settings.compute_device_key is None:
            new_settings.compute_device_key = target_key
        _atomic_write_text(_config_path(), new_settings.model_dump_json(indent=4))
        _sync_configuration_manager(
            new_settings.compute_device_id,
            new_settings.compute_device_key,
            new_settings.default_chunk_sec,
            new_settings.boost_mode,
        )
        return new_settings, compute_etag(new_settings.model_dump())


def persist_auto_selected_compute_device(device: DeviceConfig, default_chunk_sec: float) -> None:
    """Persist auto-selected compute device ID, hardware key, and measured default chunk duration."""
    _validate_finite_range("default_chunk_sec", default_chunk_sec, 0.05, 5.0)
    device_key = format_compute_device_key(device)
    with _lock:
        settings = _load_or_init_for_persist_locked()
        settings.compute_device_id = device.id
        settings.compute_device_key = device_key
        settings.default_chunk_sec = default_chunk_sec
        _atomic_write_text(_config_path(), settings.model_dump_json(indent=4))
        _sync_configuration_manager(
            settings.compute_device_id,
            settings.compute_device_key,
            settings.default_chunk_sec,
            settings.boost_mode,
        )


def persist_measured_default_chunk_sec(device: DeviceConfig, default_chunk_sec: float) -> None:
    """Persist measured default chunk duration and hardware key without changing compute_device_id."""
    _validate_finite_range("default_chunk_sec", default_chunk_sec, 0.05, 5.0)
    device_key = format_compute_device_key(device)
    with _lock:
        settings = _load_or_init_for_persist_locked()
        settings.compute_device_key = device_key
        settings.default_chunk_sec = default_chunk_sec
        _atomic_write_text(_config_path(), settings.model_dump_json(indent=4))
        _sync_configuration_manager(
            settings.compute_device_id,
            settings.compute_device_key,
            settings.default_chunk_sec,
            settings.boost_mode,
        )


def clear_model_id_if_matches(model_id: str) -> None:
    """Clear persisted model_id when a model directory is deleted."""
    with _lock:
        config_path = _config_path()
        if not config_path.exists():
            return
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("model_id") == model_id:
            raw["model_id"] = None
            if "current_slot_index" in raw:
                raw["current_slot_index"] = -1
            _atomic_write_text(config_path, json.dumps(raw, indent=4))
