from __future__ import annotations

import ctypes
import logging
import sys

import numpy as np
import pytest

from vcclient import process_priority
from vcclient.logger import logger
from vcclient.process_priority import (
    disable_power_throttling,
    realtime_audio_thread,
    set_above_normal_priority,
)
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


@pytest.fixture
def capture_vcclient_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> pytest.LogCaptureFixture:
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.WARNING)
    return caplog


@pytest.mark.parametrize("simulated_platform", [None, "linux"])
def test_disable_power_throttling_and_realtime_thread_by_platform(
    capture_vcclient_warnings: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    simulated_platform: str | None,
) -> None:
    if simulated_platform is not None:
        monkeypatch.setattr(process_priority.sys, "platform", simulated_platform)
    expected_win = (simulated_platform or sys.platform) == "win32"

    assert disable_power_throttling() is expected_win
    entered = False
    with realtime_audio_thread():
        entered = True
    assert entered is True
    assert capture_vcclient_warnings.records == []


def test_convert_chunk_bulk_internal_runs_inside_realtime_audio_thread(
    voice_changer: VoiceChanger,
    capture_vcclient_warnings: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered: list[bool] = []
    orig_ctx = process_priority.realtime_audio_thread

    def tracked_ctx():
        entered.append(True)
        return orig_ctx()

    monkeypatch.setattr(
        "vcclient.voice_changer.voice_change_manager.voice_changer.realtime_audio_thread",
        tracked_ctx,
    )
    voice_changer._active_snapshot = SessionSnapshot(
        model_id="priority-test",
        pass_through=True,
        enable_noise_suppression=False,
        enable_high_pass_filter=False,
        enable_low_pass_filter=False,
        enable_performance_monitor=False,
        realtime_process_status_enabled=False,
    )
    voice_changer.input_sample_rate = 48000
    voice_changer.vc_info.resample_ratio_pass_through_in_out = 1.0
    out_q = voice_changer.convert_chunk_bulk_queue_out
    voice_changer.convert_chunk_bulk_queue_in.put(np.full(480, 0.1, dtype=np.float32))

    voice_changer.start_convert_chunk_bulk()
    converted = out_q.get(timeout=2)
    voice_changer.stop_convert_chunk_bulk()

    assert entered == [True, True]
    assert converted.shape == (480,)
    assert voice_changer.convert_chunk_bulk_queue_in.empty()
    assert voice_changer.convert_chunk_bulk_queue_out.empty()
    assert voice_changer.convert_chunk_bulk_queue_monitor.empty()
    assert [record.getMessage() for record in capture_vcclient_warnings.records] == ["start_convert_chunk_bulk called"]


@pytest.mark.parametrize("simulated_platform", [None, "linux"])
def test_set_above_normal_priority_matches_platform(
    capture_vcclient_warnings: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    simulated_platform: str | None,
) -> None:
    if simulated_platform is not None:
        monkeypatch.setattr(process_priority.sys, "platform", simulated_platform)

    if (simulated_platform or sys.platform) != "win32":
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
        for initial, expected in ((0x00000020, 0x00008000), (0x00000080, 0x00000080)):
            assert kernel32.SetPriorityClass(handle, initial)
            assert set_above_normal_priority() is True
            assert kernel32.GetPriorityClass(handle) == expected
            assert capture_vcclient_warnings.records == []
    finally:
        kernel32.SetPriorityClass(handle, original_priority)
