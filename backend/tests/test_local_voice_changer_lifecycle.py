import threading
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from vcclient.voice_changer.audio_device_manager import run_on_audio_device_thread
from vcclient.voice_changer.data_types.data_types import AudioDevice, VoiceChangerConfiguration
from vcclient.voice_changer.voice_change_manager.local_voice_changer_interface import LocalVoiceChangerInterface
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


def test_run_does_not_start_after_stop(monkeypatch):
    interface = LocalVoiceChangerInterface()
    started = []
    monkeypatch.setattr(interface, "setup", lambda: started.append(True))
    interface.run()
    assert not started
    assert not interface.stream_running


def test_run_reports_stream_until_launch_returns(monkeypatch):
    interface = LocalVoiceChangerInterface()
    interface.local_voice_changer_enabled = True
    entered, release = Event(), Event()
    monkeypatch.setattr(interface, "setup", lambda: None)

    def launch():
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(interface, "launch_converter", launch)
    worker = Thread(target=interface.run)
    worker.start()
    try:
        assert entered.wait(5)
        assert interface.stream_running
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert not interface.stream_running


def test_run_launches_converter_on_audio_device_thread(monkeypatch):
    interface = LocalVoiceChangerInterface()
    interface.local_voice_changer_enabled = True
    worker_ident = run_on_audio_device_thread(threading.get_ident)
    launch_threads: list[int] = []
    monkeypatch.setattr(interface, "setup", lambda: None)
    monkeypatch.setattr(interface, "launch_converter", lambda: launch_threads.append(threading.get_ident()))
    interface.run()
    assert worker_ident != threading.get_ident()
    assert launch_threads == [worker_ident]
    assert not interface.stream_running


@pytest.mark.parametrize(
    ("host_api", "expected_exclusive"),
    [("Windows WASAPI", [True, False, True]), ("MME", [False, False, False])],
)
def test_setup_fallback_passes_effective_wasapi_exclusive_to_default_sample_rate(
    monkeypatch, host_api: str, expected_exclusive: list[bool]
) -> None:
    from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
    from vcclient.voice_changer.voice_change_manager import local_voice_changer_interface as lvci_mod

    conf = VoiceChangerConfiguration(
        audio_input_device_index=1,
        audio_output_device_index=2,
        audio_monitor_device_index=3,
        audio_input_device_sample_rate=-1,
        audio_output_device_sample_rate=-1,
        audio_monitor_device_sample_rate=-1,
        audio_input_wasapi_exclusive=True,
        audio_output_wasapi_exclusive=False,
        audio_monitor_wasapi_exclusive=True,
    )
    fake_cm = SimpleNamespace(get_voice_changer_configuration=lambda: conf)
    monkeypatch.setattr(lvci_mod.ConfigurationManager, "get_instance", lambda: fake_cm)

    fake_vc = SimpleNamespace(
        start_convert_chunk_bulk=lambda: None,
        get_voice_changer_information=lambda: SimpleNamespace(chunk_sec=0.5),
        set_monitor_enable=lambda _enabled: None,
    )
    monkeypatch.setattr(lvci_mod.VoiceChanger, "get_instance", lambda: fake_vc)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)

    in_dev = AudioDevice(kind="audioinput", index=1, name="Mic", host_api=host_api, default_samplerate=48000)
    out_dev = AudioDevice(kind="audiooutput", index=2, name="Speaker", host_api=host_api, default_samplerate=48000)
    mon_dev = AudioDevice(kind="audiooutput", index=3, name="Monitor", host_api=host_api, default_samplerate=44100)
    monkeypatch.setattr(lvci_mod, "get_audio_input_device", lambda idx: in_dev if idx == 1 else None)
    monkeypatch.setattr(
        lvci_mod, "get_audio_output_device", lambda idx: out_dev if idx == 2 else (mon_dev if idx == 3 else None)
    )

    recorded_probes: list[tuple[int, str, bool]] = []

    def fake_get_default_rate(device_id: int, kind: str, *, exclusive: bool = False) -> float:
        recorded_probes.append((device_id, kind, exclusive))
        return 44100.0 if device_id == 3 else 48000.0

    monkeypatch.setattr(lvci_mod, "get_default_sample_rate", fake_get_default_rate)
    monkeypatch.setattr(lvci_mod.sd, "WasapiSettings", lambda *, exclusive: ("wasapi", exclusive))

    interface = LocalVoiceChangerInterface()
    interface.setup()

    assert recorded_probes == [
        (1, "audioinput", expected_exclusive[0]),
        (2, "audiooutput", expected_exclusive[1]),
        (3, "audiooutput", expected_exclusive[2]),
    ]
    assert interface.input_extra_settings == (("wasapi", True) if expected_exclusive[0] else None)
    assert interface.output_extra_settings == (("wasapi", True) if expected_exclusive[1] else None)
    assert interface.monitor_extra_settings == (("wasapi", True) if expected_exclusive[2] else None)


def test_stop_is_noop_when_voice_changer_not_instantiated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(VoiceChanger, "_instance", None)

    def fail_init(_self: object) -> None:
        raise AssertionError("LocalVoiceChangerInterface.stop must not instantiate VoiceChanger")

    monkeypatch.setattr(VoiceChanger, "__init__", fail_init)

    interface = LocalVoiceChangerInterface()
    interface.local_voice_changer_enabled = True
    interface.stop()

    assert interface.local_voice_changer_enabled is False
    assert VoiceChanger.peek_instance() is None
    assert not hasattr(interface, "vc")
