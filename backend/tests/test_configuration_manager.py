import json

from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.data_types import VoiceChangerConfiguration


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


def test_api_put_settings_accepts_legacy_removed_fields(tmp_path, monkeypatch):
    """Verify FastAPI PUT /api/settings accepts payloads containing removed fields."""
    from starlette.testclient import TestClient

    from vcclient.server.vcserver_rest_api import get_rest_api
    from vcclient.voice_changer import voice_changer_const

    test_conf_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ConfigFile", test_conf_path)
    monkeypatch.setattr(
        "vcclient.voice_changer.configuration_manager.configuration_manager.ConfigFile",
        str(test_conf_path),
    )
    monkeypatch.setattr(ConfigurationManager, "_instance", None)

    app = get_rest_api()
    test_client = TestClient(app)

    get_res = test_client.get("/api/settings")
    assert get_res.status_code == 200
    config_dict = get_res.json()
    assert "crossfade_sec" not in config_dict
    assert "sio_broadcast" not in config_dict
    assert "audio_monitor_device_gain" not in config_dict
    assert "sola_search_frame_sec" not in config_dict
    assert "volume_tuning_type" not in config_dict
    assert "server_device_trancate_buffer_ratio" not in config_dict
    assert "realtime_process_status_send_interval_sec" not in config_dict
    assert "realtime_output_status_send_interval_sec" not in config_dict
    assert "wasapi_exclude_emabled" not in config_dict
    assert "wasapi_exclusive_enabled" not in config_dict

    # Simulate legacy payload sending removed fields and legacy spelling in PUT
    config_dict["crossfade_sec"] = 0.052
    config_dict["sio_broadcast"] = True
    config_dict["audio_monitor_device_gain"] = 0.75
    config_dict["sola_search_frame_sec"] = 0.012
    config_dict["volume_tuning_type"] = "linear"
    config_dict["server_device_trancate_buffer_ratio"] = 2.0
    config_dict["realtime_process_status_send_interval_sec"] = 0.5
    config_dict["realtime_output_status_send_interval_sec"] = 0.5
    config_dict.pop("audio_input_wasapi_exclusive")
    config_dict["wasapi_exclude_emabled"] = True
    put_res = test_client.put("/api/settings", json=config_dict)
    assert put_res.status_code == 200
    assert "wasapi_exclusive_enabled" not in put_res.json()
    assert put_res.json()["audio_input_wasapi_exclusive"] is False
