import ctypes
import logging
import sys
from types import SimpleNamespace

import pytest

from vcclient import process_priority
from vcclient.logger import logger
from vcclient.process_priority import (
    disable_power_throttling,
    realtime_audio_thread,
    set_above_normal_priority,
)
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


@pytest.fixture
def capture_vcclient_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> pytest.LogCaptureFixture:
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.WARNING)
    return caplog


def test_disable_power_throttling_matches_platform(capture_vcclient_warnings: pytest.LogCaptureFixture) -> None:
    result = disable_power_throttling()

    assert result is (sys.platform == "win32")
    assert capture_vcclient_warnings.records == []


def test_disable_power_throttling_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process_priority.sys, "platform", "linux")

    assert disable_power_throttling() is False


def test_realtime_audio_thread_context(capture_vcclient_warnings: pytest.LogCaptureFixture) -> None:
    entered = False
    with realtime_audio_thread():
        entered = True

    assert entered is True
    assert capture_vcclient_warnings.records == []


def test_realtime_audio_thread_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process_priority.sys, "platform", "linux")
    entered = False
    with realtime_audio_thread():
        entered = True

    assert entered is True


def test_convert_chunk_bulk_internal_runs_inside_realtime_audio_thread(
    capture_vcclient_warnings: pytest.LogCaptureFixture,
) -> None:
    voice_changer = VoiceChanger.__new__(VoiceChanger)
    voice_changer.vc_info = SimpleNamespace(bulk_process_start_flag=False)
    voice_changer.vc_pipeline = None

    voice_changer.convert_chunk_bulk_internal()

    assert voice_changer.convert_chunk_bulk_queue_in.empty()
    assert voice_changer.convert_chunk_bulk_queue_out.empty()
    assert voice_changer.convert_chunk_bulk_queue_monitor.empty()
    assert capture_vcclient_warnings.records == []


def test_set_above_normal_priority_matches_platform(capture_vcclient_warnings: pytest.LogCaptureFixture) -> None:
    if sys.platform != "win32":
        assert set_above_normal_priority() is False
        assert capture_vcclient_warnings.records == []
        return

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetPriorityClass.argtypes = [ctypes.c_void_p]
    kernel32.GetPriorityClass.restype = ctypes.c_uint32
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass.restype = ctypes.c_int

    handle = kernel32.GetCurrentProcess()
    original_priority = kernel32.GetPriorityClass(handle)
    assert original_priority != 0
    try:
        assert kernel32.SetPriorityClass(handle, 0x00000020)
        assert set_above_normal_priority() is True
        assert kernel32.GetPriorityClass(handle) == 0x00008000
        assert capture_vcclient_warnings.records == []

        assert kernel32.SetPriorityClass(handle, 0x00000080)
        assert set_above_normal_priority() is True
        assert kernel32.GetPriorityClass(handle) == 0x00000080
        assert capture_vcclient_warnings.records == []
    finally:
        kernel32.SetPriorityClass(handle, original_priority)


def test_set_above_normal_priority_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process_priority.sys, "platform", "linux")

    assert set_above_normal_priority() is False
