import ctypes
import sys
from contextlib import contextmanager
from typing import Iterator

from vcclient.logger import logger

_PROCESS_POWER_THROTTLING_INFO_CLASS = 4
_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
_PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4
_ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
_HIGH_PRIORITY_CLASS = 0x00000080
_REALTIME_PRIORITY_CLASS = 0x00000100
_HIGHER_OR_EQUAL_PRIORITIES = (
    _ABOVE_NORMAL_PRIORITY_CLASS,
    _HIGH_PRIORITY_CLASS,
    _REALTIME_PRIORITY_CLASS,
)
_TIMER_RESOLUTION_MS = 1
_MMCSS_TASK_NAME = "Pro Audio"
_MACOS_QOS_CLASS_USER_INTERACTIVE = 0x21


class _ProcessPowerThrottlingState(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_uint32),
        ("ControlMask", ctypes.c_uint32),
        ("StateMask", ctypes.c_uint32),
    ]


def disable_power_throttling() -> bool:
    """Opt the current process out of Windows 11 Power Throttling and EcoQoS.

    Applies EXECUTION_SPEED and IGNORE_TIMER_RESOLUTION separately so partial
    support on older Windows builds still disables execution speed throttling.
    """
    if sys.platform != "win32":
        return False

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = ctypes.c_void_p

        set_process_information = kernel32.SetProcessInformation
        set_process_information.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        set_process_information.restype = ctypes.c_int
    except (AttributeError, OSError) as exc:
        logger.warning("Failed to resolve Windows power throttling APIs: %s", exc)
        return False

    process_handle = get_current_process()
    all_succeeded = True
    for flag in (
        _PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        _PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
    ):
        state = _ProcessPowerThrottlingState(
            Version=_PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask=flag,
            StateMask=0,
        )
        ok = set_process_information(
            process_handle,
            _PROCESS_POWER_THROTTLING_INFO_CLASS,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
        if not ok:
            err = ctypes.get_last_error()
            logger.warning("SetProcessInformation(mask=0x%x) failed with Win32 error %d", flag, err)
            all_succeeded = False

    return all_succeeded


def set_above_normal_priority() -> bool:
    """Raise the current Windows process priority to ABOVE_NORMAL without downgrading higher classes."""
    if sys.platform != "win32":
        return False

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = ctypes.c_void_p

        get_priority_class = kernel32.GetPriorityClass
        get_priority_class.argtypes = [ctypes.c_void_p]
        get_priority_class.restype = ctypes.c_uint32

        set_priority_class = kernel32.SetPriorityClass
        set_priority_class.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        set_priority_class.restype = ctypes.c_int
    except (AttributeError, OSError) as exc:
        logger.warning("Failed to resolve Windows process priority APIs: %s", exc)
        return False

    process_handle = get_current_process()
    current_priority = get_priority_class(process_handle)
    if current_priority in _HIGHER_OR_EQUAL_PRIORITIES:
        return True
    if current_priority == 0:
        err = ctypes.get_last_error()
        logger.warning("GetPriorityClass failed with Win32 error %d", err)

    ok = set_priority_class(process_handle, _ABOVE_NORMAL_PRIORITY_CLASS)
    if not ok:
        err = ctypes.get_last_error()
        logger.warning("SetPriorityClass(0x%x) failed with Win32 error %d", _ABOVE_NORMAL_PRIORITY_CLASS, err)
        return False

    return True


@contextmanager
def realtime_audio_thread() -> Iterator[None]:
    """Raise current thread to real-time scheduling QoS ('Pro Audio' MMCSS on Windows, User-Interactive QoS on macOS)."""
    if sys.platform == "darwin":
        libsystem = None
        prev_qos: tuple[int, int] | None = None
        try:
            libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libsystem.pthread_self.argtypes = []
            libsystem.pthread_self.restype = ctypes.c_void_p
            libsystem.pthread_get_qos_class_np.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_int),
            ]
            libsystem.pthread_get_qos_class_np.restype = ctypes.c_int
            libsystem.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint, ctypes.c_int]
            libsystem.pthread_set_qos_class_self_np.restype = ctypes.c_int

            qos_val = ctypes.c_uint(0)
            rel_val = ctypes.c_int(0)
            if (
                libsystem.pthread_get_qos_class_np(
                    libsystem.pthread_self(), ctypes.byref(qos_val), ctypes.byref(rel_val)
                )
                == 0
                and qos_val.value != 0
            ):
                prev_qos = (int(qos_val.value), int(rel_val.value))
            libsystem.pthread_set_qos_class_self_np(_MACOS_QOS_CLASS_USER_INTERACTIVE, 0)
        except (AttributeError, OSError) as exc:
            logger.debug("Failed to set macOS thread QoS class: %s", exc)
        try:
            yield
        finally:
            if libsystem is not None and prev_qos is not None:
                try:
                    libsystem.pthread_set_qos_class_self_np(prev_qos[0], prev_qos[1])
                except (AttributeError, OSError) as exc:
                    logger.debug("Failed to restore macOS thread QoS class: %s", exc)
        return

    if sys.platform != "win32":
        yield
        return

    winmm = None
    avrt = None
    timer_active = False
    mmcss_handle = None

    try:
        winmm = ctypes.WinDLL("winmm", use_last_error=True)
        winmm.timeBeginPeriod.argtypes = [ctypes.c_uint32]
        winmm.timeBeginPeriod.restype = ctypes.c_uint32
        winmm.timeEndPeriod.argtypes = [ctypes.c_uint32]
        winmm.timeEndPeriod.restype = ctypes.c_uint32

        timer_res = winmm.timeBeginPeriod(_TIMER_RESOLUTION_MS)
        if timer_res == 0:
            timer_active = True
        else:
            logger.warning("timeBeginPeriod(%d) failed with MMRESULT %d", _TIMER_RESOLUTION_MS, timer_res)
    except (AttributeError, OSError) as exc:
        logger.warning("Failed to initialize Windows timer resolution APIs: %s", exc)

    try:
        avrt = ctypes.WinDLL("avrt", use_last_error=True)
        avrt.AvSetMmThreadCharacteristicsW.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
        avrt.AvSetMmThreadCharacteristicsW.restype = ctypes.c_void_p
        avrt.AvRevertMmThreadCharacteristics.argtypes = [ctypes.c_void_p]
        avrt.AvRevertMmThreadCharacteristics.restype = ctypes.c_int

        task_index = ctypes.c_uint32(0)
        mmcss_handle = avrt.AvSetMmThreadCharacteristicsW(_MMCSS_TASK_NAME, ctypes.byref(task_index))
        if not mmcss_handle:
            err = ctypes.get_last_error()
            logger.warning("AvSetMmThreadCharacteristicsW(%s) failed with Win32 error %d", _MMCSS_TASK_NAME, err)
    except (AttributeError, OSError) as exc:
        logger.warning("Failed to initialize Windows MMCSS APIs: %s", exc)

    try:
        yield
    finally:
        if mmcss_handle is not None and avrt is not None:
            if not avrt.AvRevertMmThreadCharacteristics(mmcss_handle):
                err = ctypes.get_last_error()
                logger.warning("AvRevertMmThreadCharacteristics failed with Win32 error %d", err)
        if timer_active and winmm is not None:
            end_res = winmm.timeEndPeriod(_TIMER_RESOLUTION_MS)
            if end_res != 0:
                logger.warning("timeEndPeriod(%d) failed with MMRESULT %d", _TIMER_RESOLUTION_MS, end_res)
