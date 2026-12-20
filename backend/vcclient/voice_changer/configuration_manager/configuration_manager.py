from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

from ...device import get_device, reconcile_persisted_compute_device
from ...exception import (
    ERROR_CODE_LOCAL_INPUT_DEVICE_CANNOT_BE_NONE,
    ERROR_CODE_LOCAL_INPUT_DEVICE_SAMPLE_RATE_CHECK_FAILED,
    ERROR_CODE_LOCAL_MONITOR_DEVICE_SAMPLE_RATE_CHECK_FAILED,
    ERROR_CODE_LOCAL_OUTPUT_DEVICE_CANNOT_BE_NONE,
    ERROR_CODE_LOCAL_OUTPUT_DEVICE_SAMPLE_RATE_CHECK_FAILED,
    ERROR_CODE_LOCAL_VOICE_CHANGER_INTERFACE_ACTIVE,
    VCClientError,
)
from .. import voice_changer_const
from ..audio_device_manager import check_available_sample_rate, get_audio_input_device, get_audio_output_device
from ..data_types.data_types import AudioDevice, VoiceChangerConfiguration, load_audio_settings_json
from ..voice_changer_const import AudioDeviceType, ConfigFile

_INITIAL_CONFIG_FILE = ConfigFile


def _resolve_config_file() -> Path:
    if ConfigFile != _INITIAL_CONFIG_FILE:
        return Path(ConfigFile)
    return Path(voice_changer_const.ConfigFile)


class ConfigurationManager:
    _instance: ConfigurationManager | None = None
    voice_changer_configuration: VoiceChangerConfiguration

    @classmethod
    def get_instance(cls, *, defer_initial_save: bool = False) -> ConfigurationManager:
        if cls._instance is None:
            cls._instance = cls(defer_initial_save=defer_initial_save)
        return cls._instance

    def __init__(self, *, defer_initial_save: bool = False) -> None:
        self.reload(defer_initial_save=defer_initial_save)
        self.voice_changer_configuration.recording_started = False
        self.voice_changer_configuration.pass_through = False

    def reload(self, *, defer_initial_save: bool = False) -> None:
        config_path = _resolve_config_file()
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                raw = load_audio_settings_json(f.read())
            self.voice_changer_configuration = VoiceChangerConfiguration.model_validate(raw)
            saved_state = (
                self.voice_changer_configuration.gpu_device_id_int,
                self.voice_changer_configuration.compute_device_key,
                self.voice_changer_configuration.default_chunk_sec,
            )
            next_id, next_key, next_chunk = reconcile_persisted_compute_device(
                raw,
                saved_state[0],
                saved_state[1],
                saved_state[2],
            )
            self.voice_changer_configuration.gpu_device_id_int = next_id
            self.voice_changer_configuration.compute_device_key = next_key
            self.voice_changer_configuration.default_chunk_sec = next_chunk
            self.voice_changer_configuration.recording_started = False
            self.voice_changer_configuration.pass_through = False
            had_device_key = isinstance(raw, dict) and "compute_device_key" in raw
            if (not had_device_key or (next_id, next_key, next_chunk) != saved_state) and not defer_initial_save:
                self.save_voice_changer_configuration()
            return None

        self.voice_changer_configuration = VoiceChangerConfiguration()
        if not defer_initial_save:
            self.save_voice_changer_configuration()

    def get_voice_changer_configuration(self) -> VoiceChangerConfiguration:
        return self.voice_changer_configuration

    def set_voice_changer_configuration(self, conf: VoiceChangerConfiguration) -> None:
        conf.gpu_device_id_int = get_device(conf.gpu_device_id_int).id
        from ..voice_change_manager.local_voice_changer_interface import (
            LocalVoiceChangerInterface,
            local_voice_changer_loop_interval_sec,
        )

        if self.voice_changer_configuration.voice_changer_input_mode != conf.voice_changer_input_mode:
            local_voice_changer_interface = LocalVoiceChangerInterface.get_instance()
            if local_voice_changer_interface.stop_flag is False:
                raise VCClientError(ERROR_CODE_LOCAL_VOICE_CHANGER_INTERFACE_ACTIVE)

        if conf.recording_started and not self.voice_changer_configuration.recording_started:
            from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger

            vc = VoiceChanger.get_instance()
            vc.start_recording()
        elif not conf.recording_started and self.voice_changer_configuration.recording_started:
            from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger

            if (vc_existing := VoiceChanger.peek_instance()) is not None:
                vc_existing.stop_recording()

        change_audio = False
        if (
            conf.audio_input_device_index != self.voice_changer_configuration.audio_input_device_index
            or conf.audio_input_device_sample_rate != self.voice_changer_configuration.audio_input_device_sample_rate
            or conf.audio_output_device_index != self.voice_changer_configuration.audio_output_device_index
            or conf.audio_output_device_sample_rate != self.voice_changer_configuration.audio_output_device_sample_rate
            or conf.audio_monitor_device_index != self.voice_changer_configuration.audio_monitor_device_index
            or conf.audio_monitor_device_sample_rate
            != self.voice_changer_configuration.audio_monitor_device_sample_rate
            or conf.audio_input_wasapi_exclusive != self.voice_changer_configuration.audio_input_wasapi_exclusive
            or conf.audio_output_wasapi_exclusive != self.voice_changer_configuration.audio_output_wasapi_exclusive
            or conf.audio_monitor_wasapi_exclusive != self.voice_changer_configuration.audio_monitor_wasapi_exclusive
        ):
            change_audio = True

        if change_audio is True:
            local_voice_changer_interface = LocalVoiceChangerInterface.get_instance()
            if local_voice_changer_interface.local_voice_changer_enabled is True:
                active_flag = True
            else:
                active_flag = False

            if active_flag == True:
                if conf.audio_input_device_index == -1:
                    raise VCClientError(ERROR_CODE_LOCAL_INPUT_DEVICE_CANNOT_BE_NONE)
                if conf.audio_output_device_index == -1:
                    raise VCClientError(ERROR_CODE_LOCAL_OUTPUT_DEVICE_CANNOT_BE_NONE)

            if active_flag:
                local_voice_changer_interface.stop()
                time.sleep(local_voice_changer_loop_interval_sec * 2)

            try:
                stream_checks: tuple[
                    tuple[int, int, AudioDeviceType, Callable[[int], AudioDevice | None], bool, int],
                    ...,
                ] = (
                    (
                        conf.audio_input_device_index,
                        conf.audio_input_device_sample_rate,
                        "audioinput",
                        get_audio_input_device,
                        conf.audio_input_wasapi_exclusive,
                        ERROR_CODE_LOCAL_INPUT_DEVICE_SAMPLE_RATE_CHECK_FAILED,
                    ),
                    (
                        conf.audio_output_device_index,
                        conf.audio_output_device_sample_rate,
                        "audiooutput",
                        get_audio_output_device,
                        conf.audio_output_wasapi_exclusive,
                        ERROR_CODE_LOCAL_OUTPUT_DEVICE_SAMPLE_RATE_CHECK_FAILED,
                    ),
                    (
                        conf.audio_monitor_device_index,
                        conf.audio_monitor_device_sample_rate,
                        "audiooutput",
                        get_audio_output_device,
                        conf.audio_monitor_wasapi_exclusive,
                        ERROR_CODE_LOCAL_MONITOR_DEVICE_SAMPLE_RATE_CHECK_FAILED,
                    ),
                )
                for device_index, sample_rate, device_type, lookup, want_exclusive, error_code in stream_checks:
                    if device_index != -1 and sample_rate != -1:
                        device = lookup(device_index)
                        exclusive = device is not None and device.uses_wasapi_exclusive(want_exclusive)
                        if not check_available_sample_rate(device_index, sample_rate, device_type, exclusive=exclusive):
                            raise VCClientError(error_code)
            finally:
                if active_flag:
                    local_voice_changer_interface.setup()
                    local_voice_changer_interface.start()

        input_sample_rate = self.voice_changer_configuration.input_sample_rate
        output_sample_rate = self.voice_changer_configuration.output_sample_rate
        monitor_sample_rate = self.voice_changer_configuration.monitor_sample_rate
        self.voice_changer_configuration = conf
        self.voice_changer_configuration.input_sample_rate = input_sample_rate
        self.voice_changer_configuration.output_sample_rate = output_sample_rate
        self.voice_changer_configuration.monitor_sample_rate = monitor_sample_rate
        self.save_voice_changer_configuration()

    def save_voice_changer_configuration(self) -> None:
        config_path = _resolve_config_file()
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(
                self.voice_changer_configuration.model_dump_json(
                    indent=4,
                    exclude={"pass_through", "recording_started"},
                )
            )
