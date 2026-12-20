import json

import pytest

from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.data_types import (
    AudioDevice,
    VoiceChangerConfiguration,
    load_audio_settings_json,
)


def test_transient_states_excluded_from_saved_config(tmp_path, monkeypatch):
    test_conf_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr(
        "vcclient.voice_changer.configuration_manager.configuration_manager.ConfigFile",
        str(test_conf_path),
    )

    # Initialize fresh instance
    cm = ConfigurationManager()
    cm.voice_changer_configuration = VoiceChangerConfiguration()
    cm.voice_changer_configuration.pass_through = True
    cm.voice_changer_configuration.recording_started = True

    # Save to disk
    cm.save_voice_changer_configuration()

    assert test_conf_path.exists()
    saved_data = json.loads(test_conf_path.read_text(encoding="utf-8"))

    # Transient runtime states must NOT be persisted to disk
    assert "pass_through" not in saved_data
    assert "recording_started" not in saved_data


def test_reload_resets_transient_states_even_if_present_in_legacy_file(tmp_path, monkeypatch):
    test_conf_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr(
        "vcclient.voice_changer.configuration_manager.configuration_manager.ConfigFile",
        str(test_conf_path),
    )

    # Create a legacy config containing pass_through and recording_started set to True
    legacy_conf = VoiceChangerConfiguration().model_dump()
    legacy_conf["pass_through"] = True
    legacy_conf["recording_started"] = True
    test_conf_path.write_text(json.dumps(legacy_conf), encoding="utf-8")

    # Reload from disk
    cm = ConfigurationManager()
    assert cm.voice_changer_configuration.pass_through is False
    assert cm.voice_changer_configuration.recording_started is False


def test_gpu_device_id_normalization(tmp_path, monkeypatch):
    test_conf_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr(
        "vcclient.voice_changer.configuration_manager.configuration_manager.ConfigFile",
        str(test_conf_path),
    )

    # Legacy config with gpu_device_id_int = -1
    legacy_conf = VoiceChangerConfiguration().model_dump()
    legacy_conf["gpu_device_id_int"] = -1
    test_conf_path.write_text(json.dumps(legacy_conf), encoding="utf-8")

    cm = ConfigurationManager()
    # -1 should normalize to index 0 (CPU)
    assert cm.voice_changer_configuration.gpu_device_id_int == 0
    assert json.loads(test_conf_path.read_text(encoding="utf-8"))["gpu_device_id_int"] == 0

    # Set configuration with out-of-bounds id
    new_conf = VoiceChangerConfiguration()
    new_conf.gpu_device_id_int = 9999
    cm.set_voice_changer_configuration(new_conf)
    assert cm.voice_changer_configuration.gpu_device_id_int == 0


def test_configuration_ignores_legacy_removed_fields(tmp_path, monkeypatch):
    """Verify removed fields are absent from model and legacy configs with them are parsed without error."""
    test_conf_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr(
        "vcclient.voice_changer.configuration_manager.configuration_manager.ConfigFile",
        str(test_conf_path),
    )

    data = VoiceChangerConfiguration().model_dump()
    assert "crossfade_sec" not in data
    assert "sio_broadcast" not in data
    assert "audio_monitor_device_gain" not in data
    assert "sola_search_frame_sec" not in data
    assert "volume_tuning_type" not in data
    assert "server_device_trancate_buffer_ratio" not in data
    assert "realtime_process_status_send_interval_sec" not in data
    assert "realtime_output_status_send_interval_sec" not in data
    assert "wasapi_exclude_emabled" not in data
    assert data["audio_input_wasapi_exclusive"] is False

    # Add legacy removed fields and verify deserialization ignores them safely
    data["crossfade_sec"] = 0.052
    data["sio_broadcast"] = True
    data["audio_monitor_device_gain"] = 0.75
    data["sola_search_frame_sec"] = 0.012
    data["volume_tuning_type"] = "linear"
    data["server_device_trancate_buffer_ratio"] = 2.0
    data["realtime_process_status_send_interval_sec"] = 0.5
    data["realtime_output_status_send_interval_sec"] = 0.5
    data.pop("audio_input_wasapi_exclusive")
    data["audio_monitor_wasapi_exclusive"] = None
    data["wasapi_exclude_emabled"] = True
    test_conf_path.write_text(json.dumps(data), encoding="utf-8")

    cm = ConfigurationManager()
    assert not hasattr(cm.voice_changer_configuration, "crossfade_sec")
    assert not hasattr(cm.voice_changer_configuration, "sio_broadcast")
    assert not hasattr(cm.voice_changer_configuration, "audio_monitor_device_gain")
    assert not hasattr(cm.voice_changer_configuration, "sola_search_frame_sec")
    assert not hasattr(cm.voice_changer_configuration, "volume_tuning_type")
    assert not hasattr(cm.voice_changer_configuration, "server_device_trancate_buffer_ratio")
    assert not hasattr(cm.voice_changer_configuration, "realtime_process_status_send_interval_sec")
    assert not hasattr(cm.voice_changer_configuration, "realtime_output_status_send_interval_sec")
    assert not hasattr(cm.voice_changer_configuration, "wasapi_exclude_emabled")
    assert cm.voice_changer_configuration.audio_input_wasapi_exclusive is True
    assert cm.voice_changer_configuration.audio_output_wasapi_exclusive is False
    assert cm.voice_changer_configuration.audio_monitor_wasapi_exclusive is True


@pytest.mark.parametrize(
    ("raw_payload", "expected"),
    [
        ({"wasapi_exclusive_enabled": None}, False),
        ({"wasapi_exclusive_enabled": None, "wasapi_exclude_emabled": True}, True),
    ],
)
def test_load_audio_settings_json_skips_none_legacy_exclusive(raw_payload: dict[str, object], expected: bool) -> None:
    loaded = load_audio_settings_json(json.dumps(raw_payload))
    conf = VoiceChangerConfiguration.model_validate(loaded)
    assert conf.audio_input_wasapi_exclusive is expected
    assert conf.audio_output_wasapi_exclusive is expected
    assert conf.audio_monitor_wasapi_exclusive is expected


@pytest.mark.parametrize(
    ("host_api", "expected_exclusive"),
    [("Windows WASAPI", [True, False, True]), ("MME", [False, False, False])],
)
def test_set_configuration_passes_effective_wasapi_exclusive_to_sample_rate_checks(
    tmp_path, monkeypatch, host_api: str, expected_exclusive: list[bool]
) -> None:
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.configuration_manager import configuration_manager as cm_mod

    test_conf_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ConfigFile", test_conf_path)
    monkeypatch.setattr(cm_mod, "ConfigFile", str(test_conf_path))
    monkeypatch.setattr(ConfigurationManager, "_instance", None)

    in_dev = AudioDevice(kind="audioinput", index=1, name="Mic", host_api=host_api, default_samplerate=48000)
    out_dev = AudioDevice(kind="audiooutput", index=2, name="Speaker", host_api=host_api, default_samplerate=48000)
    mon_dev = AudioDevice(kind="audiooutput", index=3, name="Monitor", host_api=host_api, default_samplerate=48000)

    recorded: list[tuple[int, int, str, bool]] = []

    def fake_check(device_id: int, rate: int, kind: str, *, exclusive: bool = False) -> bool:
        recorded.append((device_id, rate, kind, exclusive))
        return True

    monkeypatch.setattr(cm_mod, "get_audio_input_device", lambda idx: in_dev if idx == 1 else None)
    monkeypatch.setattr(
        cm_mod, "get_audio_output_device", lambda idx: out_dev if idx == 2 else (mon_dev if idx == 3 else None)
    )
    monkeypatch.setattr(cm_mod, "check_available_sample_rate", fake_check)

    cm = ConfigurationManager.get_instance()
    updated = VoiceChangerConfiguration(
        audio_input_device_index=1,
        audio_output_device_index=2,
        audio_monitor_device_index=3,
        audio_input_device_sample_rate=48000,
        audio_output_device_sample_rate=48000,
        audio_monitor_device_sample_rate=44100,
        audio_input_wasapi_exclusive=True,
        audio_output_wasapi_exclusive=False,
        audio_monitor_wasapi_exclusive=True,
    )
    cm.set_voice_changer_configuration(updated)

    assert recorded == [
        (1, 48000, "audioinput", expected_exclusive[0]),
        (2, 48000, "audiooutput", expected_exclusive[1]),
        (3, 44100, "audiooutput", expected_exclusive[2]),
    ]


@pytest.mark.parametrize(
    ("raw_rates", "expected_rates"),
    [
        ((0, 0, 0), (-1, -1, -1)),
        ((-2, -1, 48000), (-1, -1, 48000)),
        ((44100, 96000, 48000), (44100, 96000, 48000)),
    ],
)
def test_load_audio_settings_json_normalizes_nonpositive_sample_rates(
    raw_rates: tuple[int, int, int],
    expected_rates: tuple[int, int, int],
) -> None:
    payload = {
        "audio_input_device_sample_rate": raw_rates[0],
        "audio_output_device_sample_rate": raw_rates[1],
        "audio_monitor_device_sample_rate": raw_rates[2],
    }
    loaded = load_audio_settings_json(json.dumps(payload))
    conf = VoiceChangerConfiguration.model_validate(loaded)
    assert (
        conf.audio_input_device_sample_rate,
        conf.audio_output_device_sample_rate,
        conf.audio_monitor_device_sample_rate,
    ) == expected_rates


def test_load_audio_settings_json_does_not_coerce_bool_sample_rate() -> None:
    loaded = load_audio_settings_json(json.dumps({"audio_input_device_sample_rate": False}))
    assert isinstance(loaded, dict)
    assert loaded["audio_input_device_sample_rate"] is False


def test_patching_voice_changer_const_config_file_redirects_configuration_manager(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.configuration_manager import configuration_manager as cm_mod

    sentinel_file = tmp_path / "workspace_sentinel" / "vc_conf.json"
    sentinel_file.parent.mkdir(parents=True, exist_ok=True)
    sentinel_bytes = b'{"model_id": "keep-me-intact"}\n'
    sentinel_file.write_bytes(sentinel_bytes)

    # Restore cm_mod.ConfigFile to its initial import-time sentinel while patching only voice_changer_const.ConfigFile.
    monkeypatch.setattr(cm_mod, "ConfigFile", cm_mod._INITIAL_CONFIG_FILE)
    redirected_file = tmp_path / "nested_test_dir" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ConfigFile", redirected_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)

    cm = ConfigurationManager.get_instance()
    cm.voice_changer_configuration.model_id = "test-model-xyz"
    cm.save_voice_changer_configuration()

    assert redirected_file.is_file()
    assert json.loads(redirected_file.read_text(encoding="utf-8"))["model_id"] == "test-model-xyz"
    assert sentinel_file.read_bytes() == sentinel_bytes


@pytest.mark.parametrize(
    ("raw_config", "expected_id", "expected_key", "expected_chunk"),
    [
        (
            {"gpu_device_id_int": 1, "compute_device_key": "cuda:0|GPU A", "default_chunk_sec": 0.2},
            1,
            "cuda:0|GPU A",
            0.2,
        ),
        (
            {"gpu_device_id_int": 1, "compute_device_key": "dml:0|GPU B", "default_chunk_sec": 0.35},
            2,
            "dml:0|GPU B",
            0.35,
        ),
        (
            {"gpu_device_id_int": 1, "compute_device_key": "tensorrt_rtx:0|Other PC", "default_chunk_sec": 0.15},
            0,
            None,
            None,
        ),
        (
            {"gpu_device_id_int": 1},
            1,
            "cuda:0|GPU A",
            None,
        ),
        (
            {"gpu_device_id_int": 0, "compute_device_key": None, "default_chunk_sec": None},
            0,
            None,
            None,
        ),
    ],
    ids=["exact_match", "index_shifted", "cross_machine_mismatch", "legacy_060_without_key", "fresh_070_unprobed"],
)
def test_reconcile_compute_device_key_and_default_chunk_across_managers(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    raw_config: dict[str, object],
    expected_id: int,
    expected_key: str | None,
    expected_chunk: float | None,
) -> None:
    from vcclient.device import DeviceConfig, device_manager
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.configuration_manager import configuration_manager as cm_mod
    from vcclient.voice_changer.settings_manager import settings_manager

    catalog = [
        DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU"),
        DeviceConfig(id=1, canonical_id="cuda:0", provider="cuda", device_type="GPU", name="GPU A"),
        DeviceConfig(id=2, canonical_id="dml:0", provider="directml", device_type="GPU", name="GPU B"),
    ]
    monkeypatch.setattr(device_manager, "get_device_catalog", lambda: catalog)
    monkeypatch.setattr(settings_manager, "get_device_catalog", lambda: catalog)

    test_conf_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ConfigFile", test_conf_path)
    monkeypatch.setattr(cm_mod, "ConfigFile", str(test_conf_path))
    monkeypatch.setattr(ConfigurationManager, "_instance", None)

    test_conf_path.write_text(json.dumps(raw_config), encoding="utf-8")

    settings, _ = settings_manager.get_settings()
    assert (settings.compute_device_id, settings.compute_device_key, settings.default_chunk_sec) == (
        expected_id,
        expected_key,
        expected_chunk,
    )

    cm = ConfigurationManager()
    conf = cm.get_voice_changer_configuration()
    assert (conf.gpu_device_id_int, conf.compute_device_key, conf.default_chunk_sec) == (
        expected_id,
        expected_key,
        expected_chunk,
    )
    saved_disk = json.loads(test_conf_path.read_text(encoding="utf-8"))
    assert saved_disk["gpu_device_id_int"] == expected_id
    assert saved_disk["compute_device_key"] == expected_key
    assert saved_disk["default_chunk_sec"] == expected_chunk
