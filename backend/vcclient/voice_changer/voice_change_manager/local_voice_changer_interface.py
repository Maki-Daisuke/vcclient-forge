from __future__ import annotations

from queue import Empty, Queue
from threading import RLock
from typing import TYPE_CHECKING, Any

import numpy as np

from vcclient.app_status import is_app_stopping, wait_for_stop
from vcclient.logger import logger

from ...exception import (
    ERROR_CODE_AUDIO_INPUT_DEVICE_NOT_SELECTED,
    ERROR_CODE_AUDIO_OUTPUT_DEVICE_NOT_SELECTED,
    VCClientError,
)
from ..audio_device_manager import (
    get_audio_input_device,
    get_audio_output_device,
    get_default_sample_rate,
    run_on_audio_device_thread,
)
from ..configuration_manager.configuration_manager import ConfigurationManager
from ..event_emitter import EventEmitter
from ..sounddevice_loader import sounddevice as sd
from ..voice_changer_const import REALTIME_OUTPUT_STATUS_SEND_INTERVAL_SEC
from .voice_changer import VoiceChanger

if TYPE_CHECKING:
    import sounddevice as sd_types

local_voice_changer_callback_chunk_sec = 0.01
local_voice_changer_loop_interval_sec = 0.2
local_voice_changer_min_preroll_sec = 0.02
local_voice_changer_preroll_chunk_ratio = 0.1


class LocalVoiceChangerInterface(EventEmitter):
    _instance: LocalVoiceChangerInterface | None = None
    stop_flag: bool
    local_voice_changer_enabled: bool
    out_queue: Queue[np.ndarray]
    monitor_queue: Queue[np.ndarray]
    waveform_rest_output: np.ndarray
    waveform_rest_monitor: np.ndarray
    split_length: int
    output_preroll_needed: bool
    monitor_preroll_needed: bool
    audio_input_device_sample_rate: float
    audio_output_device_sample_rate: float
    audio_monitor_device_sample_rate: float
    input_block_size: int
    output_block_size: int
    monitor_block_size: int
    input_extra_settings: sd_types.WasapiSettings | None
    output_extra_settings: sd_types.WasapiSettings | None
    monitor_extra_settings: sd_types.WasapiSettings | None
    _input_cb_bufs: tuple[np.ndarray, np.ndarray] | None = None
    _input_cb_slot: int = 0
    _output_scale_buf: np.ndarray | None = None
    _monitor_scale_buf: np.ndarray | None = None
    _preroll_zero_block: np.ndarray | None = None
    _input_energy_sum: float = 0.0
    _input_energy_count: int = 0
    _output_energy_sum: float = 0.0
    _output_energy_count: int = 0

    @classmethod
    def get_instance(cls) -> LocalVoiceChangerInterface:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        super().__init__()
        self.stop_flag = True
        self.local_voice_changer_enabled = False
        self.lifecycle_lock = RLock()
        self.stream_running = False
        self.input_channels: int | None = None
        self.out_queue = Queue()
        self.monitor_queue = Queue()
        self.waveform_rest_output = np.array([], dtype=np.float32)
        self.waveform_rest_monitor = np.array([], dtype=np.float32)
        self.split_length = 0
        self.output_preroll_needed = True
        self.monitor_preroll_needed = True
        self.input_volume: float = 0.0
        self.input_volume_calculation_buffer: list[np.ndarray] = []
        self.output_volume: float = 0.0
        self.output_volume_calculation_buffer: list[np.ndarray] = []
        self._input_energy_sum = 0.0
        self._input_energy_count = 0
        self._output_energy_sum = 0.0
        self._output_energy_count = 0
        self.process_call_counter: int = 0

    def _get_preroll_block_count(self) -> int:
        """Compute target preroll block count from the active inference chunk duration."""
        raw_chunk_sec = getattr(getattr(self, "vc", None), "vc_chunk_sec", None)
        if isinstance(raw_chunk_sec, (int, float)) and raw_chunk_sec > 0:
            chunk_sec = float(raw_chunk_sec)
            self.vc_chunk_sec = chunk_sec
        else:
            fallback_chunk_sec = getattr(self, "vc_chunk_sec", 0.0)
            chunk_sec = float(fallback_chunk_sec) if isinstance(fallback_chunk_sec, (int, float)) else 0.0
        preroll_sec = max(
            local_voice_changer_min_preroll_sec,
            chunk_sec * local_voice_changer_preroll_chunk_ratio,
        )
        return max(2, int(round(preroll_sec / local_voice_changer_callback_chunk_sec)))

    def _enqueue_preroll(self, queue: Queue[np.ndarray], block_size: int, dtype: np.dtype[Any]) -> None:
        """Pad the front of an output queue up to the target preroll block count with silence."""
        missing_blocks = max(0, self._get_preroll_block_count() - queue.qsize())
        if missing_blocks <= 0:
            return
        zero_block = self._preroll_zero_block
        if zero_block is None or zero_block.shape[0] != block_size or zero_block.dtype != dtype:
            zero_block = np.zeros(block_size, dtype=dtype)
            zero_block.flags.writeable = False
            self._preroll_zero_block = zero_block
        for _ in range(missing_blocks):
            queue.put(zero_block)

    def _enqueue_stream_blocks(
        self,
        waveform: np.ndarray,
        rest_attr: str,
        block_size: int,
        queue: Queue[np.ndarray],
        preroll_attr: str,
    ) -> None:
        """Split a converted chunk into callback blocks and replenish preroll after silence."""
        rest: np.ndarray = getattr(self, rest_attr)
        if rest.dtype != waveform.dtype or rest.size == 0:
            combined = waveform
        else:
            combined = np.concatenate([rest, waveform])

        total_len = len(combined)
        full_blocks = total_len // block_size
        full_end = full_blocks * block_size
        has_tail = full_end < total_len
        self.split_length = full_blocks + (1 if has_tail else 0)
        if has_tail:
            setattr(self, rest_attr, combined[full_end:].copy())
        elif rest.size > 0:
            setattr(self, rest_attr, np.empty(0, dtype=waveform.dtype))

        if full_blocks > 0:
            if getattr(self, preroll_attr) and bool(np.any(combined[:full_end])):
                self._enqueue_preroll(queue, block_size, waveform.dtype)
            last_block = combined[full_end - block_size : full_end]
            setattr(self, preroll_attr, not bool(np.any(last_block)))
            for i in range(0, full_end, block_size):
                queue.put(combined[i : i + block_size])
        elif not np.any(waveform):
            setattr(self, preroll_attr, True)

    def calc_vol(self, data: np.ndarray, prev_vol: float) -> float:
        if len(data) == 0:
            return prev_vol
        sum_val = float(np.dot(data, data))
        rms = float(np.sqrt(sum_val / len(data)))
        return max(rms, prev_vol * 0.5)

    def calculate_and_send_realtime_output_status(self) -> None:
        if self._input_energy_count > 0 and self._output_energy_count > 0:
            in_rms = float(np.sqrt(self._input_energy_sum / self._input_energy_count))
            out_rms = float(np.sqrt(self._output_energy_sum / self._output_energy_count))
            self.input_volume = max(in_rms, self.input_volume * 0.5)
            self.output_volume = max(out_rms, self.output_volume * 0.5)
            self._input_energy_sum = 0.0
            self._input_energy_count = 0
            self._output_energy_sum = 0.0
            self._output_energy_count = 0
        elif len(self.input_volume_calculation_buffer) > 0 and len(self.output_volume_calculation_buffer) > 0:
            input_combined_data = np.concatenate(self.input_volume_calculation_buffer)
            output_combined_data = np.concatenate(self.output_volume_calculation_buffer)
            self.input_volume = self.calc_vol(input_combined_data, self.input_volume)
            self.output_volume = self.calc_vol(output_combined_data, self.output_volume)
            self.input_volume_calculation_buffer = []
            self.output_volume_calculation_buffer = []
        else:
            return

        realtime_output_status_data = {
            "realtimeOutputStatusSendIntervalSec": REALTIME_OUTPUT_STATUS_SEND_INTERVAL_SEC,
            "outputBufferSize": self.out_queue.qsize() * getattr(self, "output_block_size", 0),
            "inputRms": float(self.input_volume),
            "outputRms": float(self.output_volume),
        }
        self.emit("status", "realtime_output_status", realtime_output_status_data)

    def _get_active_config(self) -> tuple[Any, bool]:
        vc = getattr(self, "vc", None) or VoiceChanger.peek_instance()
        snap = getattr(vc, "_active_snapshot", None) if vc is not None else None
        if snap is not None:
            return (snap, True)
        return (ConfigurationManager.get_instance().get_voice_changer_configuration(), False)

    def start(self, *, input_channels: int | None = None) -> None:
        with self.lifecycle_lock:
            cfg, is_session = self._get_active_config()
            if not is_session:
                if cfg.audio_input_device_index == -1:
                    raise VCClientError(ERROR_CODE_AUDIO_INPUT_DEVICE_NOT_SELECTED)
                if cfg.audio_output_device_index == -1:
                    raise VCClientError(ERROR_CODE_AUDIO_OUTPUT_DEVICE_NOT_SELECTED)
            self.input_channels = input_channels
            self.local_voice_changer_enabled = True

    def stop(self) -> None:
        with self.lifecycle_lock:
            self.local_voice_changer_enabled = False
            vc = getattr(self, "vc", None) or VoiceChanger.peek_instance()
            if vc is not None and getattr(vc, "_active_snapshot", None) is not None:
                self.vc = vc
            else:
                self.vc = VoiceChanger.get_instance()
            self.vc.stop_convert_chunk_bulk()

    def run(self) -> None:
        with self.lifecycle_lock:
            if not self.local_voice_changer_enabled:
                return
            self.stream_running = True
            try:
                self.setup()
            except BaseException:
                self.stream_running = False
                raise
        try:
            # Open and start PortAudio streams on the worker thread that initialized PortAudio (Windows COM/WASAPI).
            run_on_audio_device_thread(self.launch_converter)
        finally:
            with self.lifecycle_lock:
                self.stream_running = False

    def setup(self) -> None:
        cfg, is_session = self._get_active_config()
        if cfg.audio_input_device_index == -1:
            raise VCClientError(ERROR_CODE_AUDIO_INPUT_DEVICE_NOT_SELECTED)
        if cfg.audio_output_device_index == -1:
            raise VCClientError(ERROR_CODE_AUDIO_OUTPUT_DEVICE_NOT_SELECTED)
        if is_session:
            vc = getattr(self, "vc", None) or VoiceChanger.peek_instance()
            if vc is None:
                vc = VoiceChanger.get_or_create_raw()
            self.vc = vc
        else:
            self.vc = VoiceChanger.get_instance()
        self.vc.start_convert_chunk_bulk()
        self.vc_info = self.vc.get_voice_changer_information()
        self.vc_chunk_sec = self.vc_info.chunk_sec
        self.output_preroll_needed = True
        self.monitor_preroll_needed = True

        input_audio_device = get_audio_input_device(cfg.audio_input_device_index)
        output_audio_device = get_audio_output_device(cfg.audio_output_device_index)
        monitor_audio_device = get_audio_output_device(cfg.audio_monitor_device_index)
        input_exclusive = input_audio_device is not None and input_audio_device.uses_wasapi_exclusive(
            cfg.audio_input_wasapi_exclusive
        )
        output_exclusive = output_audio_device is not None and output_audio_device.uses_wasapi_exclusive(
            cfg.audio_output_wasapi_exclusive
        )
        monitor_exclusive = monitor_audio_device is not None and monitor_audio_device.uses_wasapi_exclusive(
            cfg.audio_monitor_wasapi_exclusive
        )

        if cfg.audio_input_device_sample_rate == -1:
            if is_session and self.vc_info.input_sample_rate > 0:
                self.audio_input_device_sample_rate = self.vc_info.input_sample_rate
            else:
                self.audio_input_device_sample_rate = get_default_sample_rate(
                    cfg.audio_input_device_index, "audioinput", exclusive=input_exclusive
                )
        else:
            self.audio_input_device_sample_rate = cfg.audio_input_device_sample_rate

        if cfg.audio_output_device_sample_rate == -1:
            if is_session and self.vc_info.output_sample_rate > 0:
                self.audio_output_device_sample_rate = self.vc_info.output_sample_rate
            else:
                self.audio_output_device_sample_rate = get_default_sample_rate(
                    cfg.audio_output_device_index, "audiooutput", exclusive=output_exclusive
                )
        else:
            self.audio_output_device_sample_rate = cfg.audio_output_device_sample_rate

        if cfg.audio_monitor_device_index != -1 and cfg.audio_monitor_device_sample_rate == -1:
            if is_session and self.vc_info.monitor_sample_rate > 0:
                self.audio_monitor_device_sample_rate = self.vc_info.monitor_sample_rate
            else:
                self.audio_monitor_device_sample_rate = get_default_sample_rate(
                    cfg.audio_monitor_device_index, "audiooutput", exclusive=monitor_exclusive
                )
        else:
            self.audio_monitor_device_sample_rate = cfg.audio_monitor_device_sample_rate

        logger.info("audio input device:%s, sr:%s", cfg.audio_input_device_index, self.audio_input_device_sample_rate)
        logger.info(
            "audio output device:%s, sr:%s", cfg.audio_output_device_index, self.audio_output_device_sample_rate
        )
        logger.info(
            "audio monitor device:%s, sr:%s", cfg.audio_monitor_device_index, self.audio_monitor_device_sample_rate
        )

        if not is_session:
            conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
            conf.input_sample_rate = round(self.audio_input_device_sample_rate)
            conf.output_sample_rate = round(self.audio_output_device_sample_rate)
            conf.monitor_sample_rate = round(self.audio_monitor_device_sample_rate)
        self.input_block_size = int(round(local_voice_changer_callback_chunk_sec * self.audio_input_device_sample_rate))
        self.output_block_size = int(
            round(local_voice_changer_callback_chunk_sec * self.audio_output_device_sample_rate)
        )
        self.monitor_block_size = int(
            round(local_voice_changer_callback_chunk_sec * self.audio_monitor_device_sample_rate)
        )
        logger.info("block size:%s, %s, %s", self.input_block_size, self.output_block_size, self.monitor_block_size)

        self.input_extra_settings = sd.WasapiSettings(exclusive=True) if input_exclusive else None
        self.output_extra_settings = sd.WasapiSettings(exclusive=True) if output_exclusive else None
        self.monitor_extra_settings = sd.WasapiSettings(exclusive=True) if monitor_exclusive else None

        if monitor_audio_device is not None:
            self.vc.set_monitor_enable(True)
        else:
            self.vc.set_monitor_enable(False)

    def launch_converter(self) -> None:
        cfg, _ = self._get_active_config()
        stop_check_counter = 0
        if self.audio_input_device_sample_rate < 0:
            return None
        with sd.InputStream(
            device=cfg.audio_input_device_index,
            callback=self.audio_input_callback,
            samplerate=self.audio_input_device_sample_rate,
            channels=self.input_channels,
            dtype="float32",
            blocksize=self.input_block_size,
            extra_settings=self.input_extra_settings,
        ) as input_stream:
            with sd.OutputStream(
                device=cfg.audio_output_device_index,
                callback=self.audio_output_callback,
                samplerate=self.audio_output_device_sample_rate,
                dtype="float32",
                blocksize=self.output_block_size,
                extra_settings=self.output_extra_settings,
            ) as output_stream:
                if cfg.audio_monitor_device_index != -1:
                    with sd.OutputStream(
                        device=cfg.audio_monitor_device_index,
                        callback=self.audio_monitor_callback,
                        samplerate=self.audio_monitor_device_sample_rate,
                        dtype="float32",
                        blocksize=self.monitor_block_size,
                        extra_settings=self.monitor_extra_settings,
                    ) as monitor_stream:
                        from ..session_manager.session_manager import notify_audio_started

                        notify_audio_started()
                        logger.info(
                            "Start Local Voice Changer(2way), sr:[%s, %s, %s], ch:[%s, %s, %s], depth:[%s, %s, %s]",
                            input_stream.samplerate,
                            output_stream.samplerate,
                            monitor_stream.samplerate,
                            input_stream.channels,
                            output_stream.channels,
                            monitor_stream.channels,
                            input_stream.dtype,
                            output_stream.dtype,
                            monitor_stream.dtype,
                        )
                        while not is_app_stopping():
                            wait_for_stop(local_voice_changer_loop_interval_sec)
                            stop_check_counter += 1
                            if self.local_voice_changer_enabled is False:
                                break
                            if stop_check_counter % 100 == 0:
                                logger.debug(
                                    "Start Local Voice Changer(2way) counter:%s, sr:[%s, %s, %s], ch:[%s, %s, %s], depth:[%s, %s, %s]",
                                    stop_check_counter,
                                    input_stream.samplerate,
                                    output_stream.samplerate,
                                    monitor_stream.samplerate,
                                    input_stream.channels,
                                    output_stream.channels,
                                    monitor_stream.channels,
                                    input_stream.dtype,
                                    output_stream.dtype,
                                    monitor_stream.dtype,
                                )
                else:
                    from ..session_manager.session_manager import notify_audio_started

                    notify_audio_started()
                    logger.info(
                        "Start Local Voice Changer(1way), sr:[%s, %s], ch:[%s, %s], depth:[%s, %s]",
                        input_stream.samplerate,
                        output_stream.samplerate,
                        input_stream.channels,
                        output_stream.channels,
                        input_stream.dtype,
                        output_stream.dtype,
                    )
                    while not is_app_stopping():
                        wait_for_stop(local_voice_changer_loop_interval_sec)
                        stop_check_counter += 1
                        if self.local_voice_changer_enabled is False:
                            break
                        if stop_check_counter % 100 == 0:
                            logger.info(
                                "Start Local Voice Changer(1way) counter:%s, sr:[%s, %s], ch:[%s, %s], depth:[%s, %s]",
                                stop_check_counter,
                                input_stream.samplerate,
                                output_stream.samplerate,
                                input_stream.channels,
                                output_stream.channels,
                                input_stream.dtype,
                                output_stream.dtype,
                            )
        logger.info("Local Voice Changer main thread stopped")

    @staticmethod
    def _write_scaled_mono_to_outdata(
        out_wav: np.ndarray,
        outdata: np.ndarray,
        gain: float,
        scale_buf: np.ndarray | None,
    ) -> np.ndarray | None:
        min_len = min(out_wav.shape[0], outdata.shape[0])
        channels = outdata.shape[1]
        if min_len > 0 and channels > 0:
            gain_scalar = np.float32(gain) if outdata.dtype == np.float32 else gain
            if channels == 1:
                np.multiply(out_wav[:min_len], gain_scalar, out=outdata[:min_len, 0])
            else:
                if scale_buf is None or scale_buf.shape[0] < min_len or scale_buf.dtype != outdata.dtype:
                    scale_buf = np.empty(max(min_len, outdata.shape[0]), dtype=outdata.dtype)
                scaled = scale_buf[:min_len]
                np.multiply(out_wav[:min_len], gain_scalar, out=scaled)
                for ch in range(channels):
                    outdata[:min_len, ch] = scaled
        if min_len < outdata.shape[0]:
            outdata[min_len:, :].fill(0)
        return scale_buf

    def audio_input_callback(self, indata: np.ndarray, frames: int, times: Any, status: sd_types.CallbackFlags) -> None:
        cfg, is_session = self._get_active_config()
        gain = cfg.input_gain if is_session else cfg.audio_input_device_gain
        try:
            n = indata.shape[0]
            if (
                self._input_cb_bufs is None
                or self._input_cb_bufs[0].shape[0] != n
                or self._input_cb_bufs[0].dtype != indata.dtype
            ):
                self._input_cb_bufs = (
                    np.empty(n, dtype=indata.dtype),
                    np.empty(n, dtype=indata.dtype),
                )
            slot = self._input_cb_slot
            self._input_cb_slot = slot ^ 1
            mono = self._input_cb_bufs[slot]
            np.multiply(indata[:, cfg.audio_input_device_channel - 1], gain, out=mono)
            if cfg.realtime_output_status_enabled and n > 0:
                self._input_energy_sum += float(np.dot(mono, mono))
                self._input_energy_count += n
            converted, converted_for_monitor = self.vc.convert_chunk_bulk(mono)

            if converted is not None:
                self._enqueue_stream_blocks(
                    converted, "waveform_rest_output", self.output_block_size, self.out_queue, "output_preroll_needed"
                )

            if converted_for_monitor is not None:
                self._enqueue_stream_blocks(
                    converted_for_monitor,
                    "waveform_rest_monitor",
                    self.monitor_block_size,
                    self.monitor_queue,
                    "monitor_preroll_needed",
                )
        except Exception as e:
            logger.error("audio input callback ex: %s", e, exc_info=True)

    def audio_output_callback(
        self, outdata: np.ndarray, frames: int, times: Any, status: sd_types.CallbackFlags
    ) -> None:
        cfg, is_session = self._get_active_config()
        gain = cfg.output_gain if is_session else cfg.audio_output_device_gain
        try:
            buffer_for_trancate = max(self.split_length, 3)

            if self.out_queue.qsize() > self.split_length + buffer_for_trancate:
                drop_count = self.out_queue.qsize()
                logger.info("audio_output_callback trancate queue: %s", drop_count)
                out_wav = None
                for _ in range(drop_count):
                    try:
                        out_wav = self.out_queue.get_nowait()
                    except Empty:
                        break
                if out_wav is None:
                    outdata.fill(0)
                    return
            else:
                out_wav = self.out_queue.get_nowait()

            self._output_scale_buf = self._write_scaled_mono_to_outdata(out_wav, outdata, gain, self._output_scale_buf)
        except Empty:
            outdata.fill(0)
        except Exception as e:
            outdata.fill(0)
            logger.error("audio output callback ex: %s", e, exc_info=True)
        finally:
            if cfg.realtime_output_status_enabled and outdata.shape[0] > 0 and outdata.shape[1] > 0:
                ch0 = outdata[:, 0]
                self._output_energy_sum += float(np.dot(ch0, ch0))
                self._output_energy_count += ch0.shape[0]
                self.process_call_counter += 1
                if self.process_call_counter >= (
                    REALTIME_OUTPUT_STATUS_SEND_INTERVAL_SEC / local_voice_changer_callback_chunk_sec
                ):
                    self.calculate_and_send_realtime_output_status()
                    self.process_call_counter = 0

    def audio_monitor_callback(
        self, outdata: np.ndarray, frames: int, times: Any, status: sd_types.CallbackFlags
    ) -> None:
        cfg, is_session = self._get_active_config()
        gain = cfg.output_gain if is_session else cfg.audio_output_device_gain
        try:
            buffer_for_trancate = max(self.split_length, 3)

            if self.monitor_queue.qsize() > self.split_length + buffer_for_trancate:
                drop_count = self.monitor_queue.qsize()
                out_wav = None
                for _ in range(drop_count):
                    try:
                        out_wav = self.monitor_queue.get_nowait()
                    except Empty:
                        break
                if out_wav is None:
                    outdata.fill(0)
                    return
            else:
                out_wav = self.monitor_queue.get_nowait()

            self._monitor_scale_buf = self._write_scaled_mono_to_outdata(
                out_wav, outdata, gain, self._monitor_scale_buf
            )
        except Empty:
            outdata.fill(0)
        except Exception as e:
            outdata.fill(0)
            logger.error("audio monitor callback ex: %s", e, exc_info=True)
