import gc
import threading
import time
from queue import Empty, Queue
from typing import Any

import numpy as np
import samplerate as sr
from scipy.io import wavfile

from vcclient.logger import logger
from vcclient.process_priority import realtime_audio_thread

from ...const import SERVER_IO_RECORDING_FILE_OUT
from ...exception import (
    ERROR_CODE_MODEL_UPDATE_FAILED,
    ERROR_CODE_PIPELINE_IS_NOT_INITIALIZED,
    ERROR_CODE_RECORDING_FAILED,
    VCClientError,
)
from ..configuration_manager.configuration_manager import ConfigurationManager
from ..data_types.data_types import PerformanceData
from ..data_types.slot_manager_data_types import RVCSlotInfo, SlotInfoMember
from ..data_types.voice_changer_data_types import VoiceChangerInformation
from ..event_emitter import EventEmitter
from ..voice_changer_const import (
    CROSSFADE_SEC,
    GET_GPU_DEVICE_ID_IS_NOT_AVAILABLE,
    REALTIME_PROCESS_STATUS_SEND_INTERVAL_SEC,
    SOLA_SEARCH_FRAME_SEC,
    PitchEstimatorType,
)
from .crossfade_processor import CrossfadeProcessor
from .input_filter_processor import InputFilterProcessor
from .input_pitch_shifter import InputPitchShifter
from .noise_gate import evaluate_chunk_noise_gate
from .rnnoise_processor import RnnoiseProcessor
from .vc_pipelines.pipeline_manager import PipelineManager
from .vc_pipelines.rvc_pipeline import RVCPipeline
from .vc_pipelines.vc_pipeline import VCPipeline

SILENCE_SKIP_DELAY_SEC = 0.2
IO_RESAMPLER_CONVERTER = "sinc_medium"


class VoiceChanger(EventEmitter):
    _instance: VoiceChanger | None = None

    vc_info: VoiceChangerInformation
    crossfade_processor: CrossfadeProcessor
    rnnoise_processor: RnnoiseProcessor
    _rnnoise_active: bool
    input_pitch_shifter: InputPitchShifter
    _input_pitch_active: bool
    prep_process: threading.Thread | None = None
    bulk_process: threading.Thread | None
    _prep_lock: threading.Lock
    _prep_queue_in: Queue[np.ndarray | None]
    _prep_subchunk_pool: tuple[np.ndarray, ...] | None = None
    _prep_subchunk_pool_idx: int = 0
    _prep_enqueued_samples: int = 0
    _prep_dequeued_samples: int = 0
    _prep_f32_buf: np.ndarray
    _prep_i16_buf: np.ndarray
    vc_pipeline: VCPipeline | None
    output_record: list[np.ndarray]
    resampler_in: sr.Resampler
    resampler_out: sr.Resampler
    resampler_monitor: sr.Resampler
    # Set lazily once device rates, filters, or chunking are known; callers probe them with hasattr().
    input_sample_rate: int
    output_sample_rate: int
    monitor_sample_rate: int
    vc_chunk_sec: float
    chunk_size: int
    input_filter_processor: InputFilterProcessor
    _active_snapshot: Any
    _passthrough_gate_active: bool
    _passthrough_gate_open: bool
    _passthrough_gate_below_samples: int

    @classmethod
    def peek_instance(cls) -> VoiceChanger | None:
        return cls._instance

    @classmethod
    def get_instance(cls) -> VoiceChanger:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def check_and_update_pipeline(self) -> None:
        if getattr(self, "_active_snapshot", None) is not None:
            return None
        logger.info("[check_and_update_pipeline]")
        self._check_reload_model_is_required_and_update()
        self._check_and_update_pitch_estimator()
        self._check_and_update_sample_rate()
        self._check_and_update_filter()

    def __init__(self) -> None:
        super().__init__()
        self.initialize()
        self.realtime_process_status_send_counter = 0

    def initialize(self) -> None:
        self.vc_info = VoiceChangerInformation()
        self.crossfade_processor = CrossfadeProcessor()
        self.rnnoise_processor = RnnoiseProcessor()
        self._rnnoise_active = False
        self.input_pitch_shifter = InputPitchShifter()
        self._input_pitch_active = False
        self.input_filter_processor = InputFilterProcessor()
        self.prep_process = None
        self.bulk_process = None
        self._prep_lock = threading.Lock()
        self._prep_queue_in = Queue()
        self._prep_subchunk_pool = None
        self._prep_subchunk_pool_idx = 0
        self._prep_enqueued_samples = 0
        self._prep_dequeued_samples = 0
        self._prep_f32_buf = np.empty(0, dtype=np.float32)
        self._prep_i16_buf = np.empty(0, dtype=np.int16)
        self.vc_pipeline = None
        self._active_snapshot = None
        self.output_record = []
        self.resampler_in = sr.Resampler(IO_RESAMPLER_CONVERTER, channels=1)
        self.resampler_out = sr.Resampler(IO_RESAMPLER_CONVERTER, channels=1)
        self.resampler_monitor = sr.Resampler(IO_RESAMPLER_CONVERTER, channels=1)
        self._passthrough_gate_active = False
        self._passthrough_gate_open = True
        self._passthrough_gate_below_samples = 0
        self.waveform_rest = np.array([], dtype=np.float32)
        self.convert_chunk_bulk_queue_in = Queue()
        self.convert_chunk_bulk_queue_out = Queue()
        self.convert_chunk_bulk_queue_monitor = Queue()

    def _require_pipeline(self) -> VCPipeline:
        if self.vc_pipeline is None:
            raise VCClientError(ERROR_CODE_PIPELINE_IS_NOT_INITIALIZED, "Voice changer pipeline is not initialized.")
        return self.vc_pipeline

    def _apply_slot_info(self, slot_info: SlotInfoMember) -> None:
        if (
            self.vc_pipeline is not None
            and getattr(getattr(self.vc_pipeline, "device", None), "provider", None) == "webgpu"
        ):
            self.vc_pipeline = None
            gc.collect()
        pipeline = PipelineManager.get_pipeline(slot_info)
        self.vc_pipeline = pipeline
        self.vc_info.voice_changer_type = slot_info.voice_changer_type
        self.vc_info.vc_input_sample_rate = pipeline.get_input_sample_rate()
        self.vc_info.vc_output_sample_rate = pipeline.get_output_sample_rate()
        self.vc_info.pitch_estimator_type = pipeline.get_pitch_estimator_type()
        self.vc_info.gpu_device_index = pipeline.get_gpu_device_id()

    def _update_model_by_id(self, model_id: str) -> None:
        try:
            from ..model_catalog import get_slot_info_by_model_id

            slot_info = get_slot_info_by_model_id(model_id)
            if slot_info is None:
                raise VCClientError(ERROR_CODE_MODEL_UPDATE_FAILED, f"Model '{model_id}' not found.")
            self._apply_slot_info(slot_info)
            logger.info(
                "model_id Changed: %s, gpu_device_index: %s",
                model_id,
                self.vc_info.gpu_device_index,
            )
        except Exception as e:
            logger.warning("Failed to update model '%s': %s", model_id, e)
            if isinstance(e, VCClientError):
                raise
            raise VCClientError(ERROR_CODE_MODEL_UPDATE_FAILED, f"Failed to update model:{e}")

    def _check_reload_model_is_required_and_update(self) -> None:
        conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
        shape_changed = (
            isinstance(self.vc_pipeline, RVCPipeline)
            and self.vc_pipeline.trim_plan != self.vc_pipeline._calculate_trim_plan()
        )
        gpu_changed = (
            self.vc_info.gpu_device_index != conf.gpu_device_id_int
            and self.vc_info.gpu_device_index != GET_GPU_DEVICE_ID_IS_NOT_AVAILABLE
        )
        target_model_id = getattr(conf, "model_id", None)
        current_model_id = getattr(self.vc_info, "model_id", None)

        if target_model_id is not None:
            if current_model_id != target_model_id or gpu_changed or shape_changed or self.vc_pipeline is None:
                logger.info(
                    "model_id: %s -> %s, gpu_device_index: %s -> %s",
                    current_model_id,
                    target_model_id,
                    self.vc_info.gpu_device_index,
                    conf.gpu_device_id_int,
                )
                prev_model_id = current_model_id
                prev_gpu_index = self.vc_info.gpu_device_index
                try:
                    self._update_model_by_id(target_model_id)
                    self.vc_info.model_id = target_model_id
                    self.vc_info.slot_index = -1
                    self.vc_info.gpu_device_index = conf.gpu_device_id_int
                    self._set_io_sample_rate()
                except Exception as e:
                    logger.error("Failed to switch model to '%s': %s", target_model_id, e)
                    self.vc_info.model_id = prev_model_id
                    self.vc_info.gpu_device_index = prev_gpu_index
                    if shape_changed and target_model_id == prev_model_id and conf.gpu_device_id_int == prev_gpu_index:
                        raise
                    conf.model_id = prev_model_id
                    ConfigurationManager.get_instance().set_voice_changer_configuration(conf)
            return None

        if current_model_id is not None or self.vc_pipeline is not None:
            self.vc_pipeline = None
            self.vc_info.model_id = None
            self.vc_info.slot_index = -1
            self.vc_info.voice_changer_type = None
            self.vc_info.pitch_estimator_type = None
            self.vc_info.pipeline_info = None
        return None

    def _set_pitch_estimator(self, pitch_estimator: PitchEstimatorType) -> None:
        pipeline = self._require_pipeline()
        pipeline.set_pitch_estimator_type(pitch_estimator)
        PipelineManager.warmup(pipeline)

    def _check_and_update_pitch_estimator(self) -> None:
        current_model_id = getattr(self.vc_info, "model_id", None)
        if current_model_id is None:
            return None
        from ..model_catalog import get_slot_info_by_model_id

        slot_info = get_slot_info_by_model_id(current_model_id)
        if not isinstance(slot_info, RVCSlotInfo):
            return None

        if self.vc_info.pitch_estimator_type != slot_info.pitch_estimator:
            self.vc_info.pitch_estimator_type = slot_info.pitch_estimator
            self._set_pitch_estimator(slot_info.pitch_estimator)
            return None

    def _set_io_sample_rate(self) -> None:
        if self.vc_info.input_sample_rate == -1 or self.vc_info.output_sample_rate == -1:
            logger.warning("Input or output sample rate is not set")
            return None

        if self.vc_info.slot_index == -1 and getattr(self.vc_info, "model_id", None) is None:
            logger.warning("Slot index is not set")
            return None

        self.input_sample_rate = self.vc_info.input_sample_rate
        self.output_sample_rate = self.vc_info.output_sample_rate
        self.monitor_sample_rate = (
            self.vc_info.monitor_sample_rate if self.vc_info.monitor_sample_rate > 0 else self.output_sample_rate
        )
        self.vc_info.resample_ratio_in = self.vc_info.vc_input_sample_rate / self.input_sample_rate
        self.vc_info.resample_ratio_out = self.output_sample_rate / self.vc_info.vc_output_sample_rate
        self.vc_info.resample_ratio_monitor = self.monitor_sample_rate / self.vc_info.vc_output_sample_rate

        self.vc_info.resample_ratio_pass_through_in_out = self.output_sample_rate / self.input_sample_rate

        self.vc_info.resample_ratio_pass_through_in_monitor = self.monitor_sample_rate / self.input_sample_rate

        logger.info(
            "resample_ratio_in:%s, resample_ratio_out:%s, resample_ratio_monitor:%s",
            self.vc_info.resample_ratio_in,
            self.vc_info.resample_ratio_out,
            self.vc_info.resample_ratio_monitor,
        )

        logger.info(
            "  self.vc_info.vc_input_sample_rate:%s, self.input_sample_rate:%s",
            self.vc_info.vc_input_sample_rate,
            self.input_sample_rate,
        )

        logger.info(
            "  self.vc_info.vc_output_sample_rate:%s, self.output_sample_rate:%s",
            self.vc_info.vc_output_sample_rate,
            self.output_sample_rate,
        )

        logger.info(
            "  self.vc_monitor_sample_rate:%s, self.monitor_sample_rate:%s",
            self.vc_info.vc_output_sample_rate,
            self.monitor_sample_rate,
        )

        self.resampler_in = sr.Resampler(IO_RESAMPLER_CONVERTER, channels=1)

        self.resampler_out = sr.Resampler(IO_RESAMPLER_CONVERTER, channels=1)

        self.resampler_monitor = sr.Resampler(IO_RESAMPLER_CONVERTER, channels=1)

    def _check_and_update_sample_rate(self) -> None:
        conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
        input_sample_rate = conf.input_sample_rate
        output_sample_rate = conf.output_sample_rate
        moniotr_sample_rate = conf.monitor_sample_rate
        if (
            self.vc_info.input_sample_rate != input_sample_rate
            or self.vc_info.output_sample_rate != output_sample_rate
            or self.vc_info.monitor_sample_rate != moniotr_sample_rate
        ):
            self.vc_info.input_sample_rate = input_sample_rate
            self.vc_info.output_sample_rate = output_sample_rate
            self.vc_info.monitor_sample_rate = moniotr_sample_rate
            self._set_io_sample_rate()
            return None

    def _get_input_filter_processor(self) -> InputFilterProcessor:
        processor = getattr(self, "input_filter_processor", None)
        if processor is None:
            processor = InputFilterProcessor()
            self.input_filter_processor = processor
        return processor

    def _generate_filter(self) -> None:
        if hasattr(self, "input_sample_rate") is False:
            return None

        conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
        self._get_input_filter_processor().prepare_coefficients(
            self.input_sample_rate, conf.high_pass_filter_cutoff, conf.low_pass_filter_cutoff
        )

    def reset_client_stream_buffers(self) -> None:
        while True:
            try:
                self._prep_queue_in.get_nowait()
            except Empty:
                break
        with self._prep_lock:
            self._bulk_in_buf = None
            self._bulk_in_len = 0
            self.waveform_rest = np.empty(0, dtype=np.float32)
            self._prep_dequeued_samples = self._prep_enqueued_samples
            self.rnnoise_processor.reset()
            self._rnnoise_active = False
        self.input_pitch_shifter.reset()
        self._input_pitch_active = False
        self._get_input_filter_processor().reset()
        self._passthrough_gate_active = False
        self._passthrough_gate_open = True
        self._passthrough_gate_below_samples = 0
        for queue_obj in (
            self.convert_chunk_bulk_queue_in,
            self.convert_chunk_bulk_queue_out,
            self.convert_chunk_bulk_queue_monitor,
        ):
            while True:
                try:
                    queue_obj.get_nowait()
                except Empty:
                    break

    def configure_for_session(
        self,
        snapshot: Any,
        pipeline: VCPipeline,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        monitor_sample_rate: int | None,
    ) -> None:
        self.vc_pipeline = pipeline
        self.vc_info.model_id = snapshot.model_id
        self.vc_info.slot_index = -1
        self.vc_info.gpu_device_index = snapshot.compute_device_id
        slot_meta = getattr(pipeline, "_slot_info", None)
        self.vc_info.voice_changer_type = getattr(slot_meta, "voice_changer_type", "RVC")
        self.vc_info.vc_input_sample_rate = pipeline.get_input_sample_rate()
        self.vc_info.vc_output_sample_rate = pipeline.get_output_sample_rate()
        self.vc_info.pitch_estimator_type = pipeline.get_pitch_estimator_type()
        self.vc_info.chunk_sec = pipeline.get_chunk_sec()
        self.vc_info.input_sample_rate = input_sample_rate
        self.vc_info.output_sample_rate = output_sample_rate
        self.vc_info.monitor_sample_rate = monitor_sample_rate if monitor_sample_rate is not None else -1
        self.vc_info.monitor_enabled = (
            snapshot.input_mode == "server"
            and monitor_sample_rate is not None
            and snapshot.audio_monitor_device_index != -1
        )
        self.vc_info.enable_high_pass_filter = snapshot.enable_high_pass_filter
        self.vc_info.high_pass_filter_cutoff = snapshot.high_pass_filter_cutoff
        self.vc_info.enable_low_pass_filter = snapshot.enable_low_pass_filter
        self.vc_info.low_pass_filter_cutoff = snapshot.low_pass_filter_cutoff
        self.vc_info.enable_noise_suppression = snapshot.enable_noise_suppression
        self._set_io_sample_rate()
        self._get_input_filter_processor().prepare_coefficients(
            self.input_sample_rate,
            snapshot.high_pass_filter_cutoff,
            snapshot.low_pass_filter_cutoff,
        )
        self.crossfade_processor = CrossfadeProcessor()
        self.reset_client_stream_buffers()
        if snapshot.enable_noise_suppression:
            self.rnnoise_processor.ensure_loaded()
        self.vc_info.pipeline_info = pipeline.get_pipeline_info()
        self._active_snapshot = snapshot

    def apply_live_snapshot(self, snapshot: Any) -> None:
        prev = getattr(self, "_active_snapshot", None)
        filter_processor = self._get_input_filter_processor()
        if (
            prev is None
            or prev.high_pass_filter_cutoff != snapshot.high_pass_filter_cutoff
            or prev.low_pass_filter_cutoff != snapshot.low_pass_filter_cutoff
            or filter_processor._coeffs is None
        ):
            filter_processor.prepare_coefficients(
                self.input_sample_rate,
                snapshot.high_pass_filter_cutoff,
                snapshot.low_pass_filter_cutoff,
            )
        if snapshot.enable_noise_suppression:
            self.rnnoise_processor.ensure_loaded()
        self.vc_info.enable_high_pass_filter = snapshot.enable_high_pass_filter
        self.vc_info.high_pass_filter_cutoff = snapshot.high_pass_filter_cutoff
        self.vc_info.enable_low_pass_filter = snapshot.enable_low_pass_filter
        self.vc_info.low_pass_filter_cutoff = snapshot.low_pass_filter_cutoff
        self.vc_info.enable_noise_suppression = snapshot.enable_noise_suppression
        self._active_snapshot = snapshot
        if snapshot.recording and not self.vc_info.recording_start_flag:
            self.start_recording()
        elif not snapshot.recording and self.vc_info.recording_start_flag:
            self.stop_recording()

    def clear_session_snapshot(self) -> None:
        self._active_snapshot = None

    def _check_and_update_filter(self) -> None:
        conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
        self.vc_info.enable_noise_suppression = conf.enable_noise_suppression
        if (
            self.vc_info.enable_high_pass_filter != conf.enable_high_pass_filter
            or self.vc_info.high_pass_filter_cutoff != conf.high_pass_filter_cutoff
            or self.vc_info.enable_low_pass_filter != conf.enable_low_pass_filter
            or self.vc_info.low_pass_filter_cutoff != conf.low_pass_filter_cutoff
        ):
            self.vc_info.enable_high_pass_filter = conf.enable_high_pass_filter
            self.vc_info.high_pass_filter_cutoff = conf.high_pass_filter_cutoff
            self.vc_info.enable_low_pass_filter = conf.enable_low_pass_filter
            self.vc_info.low_pass_filter_cutoff = conf.low_pass_filter_cutoff
            self._generate_filter()
            return None

    def _exec_resample_in(self, waveform: np.ndarray) -> np.ndarray:
        ratio = self.vc_info.resample_ratio_in
        if abs(ratio - 1.0) < 1e-9:
            return np.asarray(waveform, dtype=np.float32)
        return self.resampler_in.process(waveform, ratio, end_of_input=False)

    def _exec_resample_out(self, waveform: np.ndarray) -> np.ndarray:
        ratio = self.vc_info.resample_ratio_out
        if abs(ratio - 1.0) < 1e-9:
            return np.asarray(waveform, dtype=np.float32)
        return self.resampler_out.process(waveform, ratio, end_of_input=False)

    def _exec_resample_monitor(self, waveform: np.ndarray) -> np.ndarray:
        ratio = self.vc_info.resample_ratio_monitor
        if abs(ratio - 1.0) < 1e-9:
            return np.asarray(waveform, dtype=np.float32)
        return self.resampler_monitor.process(waveform, ratio, end_of_input=False)

    def _exec_resample_pass_through_in_out(self, waveform: np.ndarray) -> np.ndarray:
        ratio = self.vc_info.resample_ratio_pass_through_in_out
        if abs(ratio - 1.0) < 1e-9:
            return np.asarray(waveform, dtype=np.float32)
        return self.resampler_out.process(waveform, ratio, end_of_input=False)

    def _exec_resample_pass_through_in_monitor(self, waveform: np.ndarray) -> np.ndarray:
        ratio = self.vc_info.resample_ratio_pass_through_in_monitor
        if abs(ratio - 1.0) < 1e-9:
            return np.asarray(waveform, dtype=np.float32)
        return self.resampler_monitor.process(waveform, ratio, end_of_input=False)

    def get_voice_changer_information(self) -> VoiceChangerInformation:
        if getattr(self, "_active_snapshot", None) is not None:
            if self.vc_pipeline is not None:
                self.vc_info.chunk_sec = self.vc_pipeline.get_chunk_sec()
                self.vc_info.pipeline_info = self.vc_pipeline.get_pipeline_info()
            return self.vc_info
        self._check_reload_model_is_required_and_update()
        if self.vc_pipeline is None:
            logger.warning("vc_pipeline is None, returning default vc_info")
            return self.vc_info

        self._check_and_update_pitch_estimator()
        self._check_and_update_sample_rate()
        self._check_and_update_filter()
        pipeline = self._require_pipeline()
        self.vc_info.chunk_sec = pipeline.get_chunk_sec()
        self.vc_info.pipeline_info = pipeline.get_pipeline_info()
        return self.vc_info

    def set_monitor_enable(self, enable: bool) -> None:
        """ローカルマイクでのモニタリング。ブラウザ経由ではブラウザ上でやるので無視してよい。"""
        self.vc_info.monitor_enabled = enable

    def start_recording(self) -> None:
        if self.vc_info.recording_start_flag is True:
            logger.warning("recording process is already started.")
            return None
        self.output_record = []
        self.vc_info.recording_start_flag = True

    def stop_recording(self) -> None:
        if self.vc_info.recording_start_flag is False:
            logger.warning("recording process is already stopped.")
            return None
        self.vc_info.recording_start_flag = False
        self._save_record()

    def _save_record(self) -> None:
        def audio(chunks: list[np.ndarray]) -> np.ndarray:
            if not chunks:
                return np.empty(0, dtype=np.float32)
            return np.concatenate(
                [chunk.astype(np.float32) / 32768 if chunk.dtype == np.int16 else chunk for chunk in chunks]
            )

        try:
            sample_rate = getattr(self, "output_sample_rate", None)
            if not isinstance(sample_rate, int) or sample_rate <= 0:
                sample_rate = ConfigurationManager.get_instance().get_voice_changer_configuration().output_sample_rate
            wavfile.write(
                SERVER_IO_RECORDING_FILE_OUT,
                sample_rate,
                audio(self.output_record),
            )
        except Exception as e:
            logger.warning("Failed to save recording: %s", e, exc_info=True)
            raise VCClientError(ERROR_CODE_RECORDING_FAILED, f"Failed to save recording:{e}")

    waveform_rest: np.ndarray = np.array([], dtype=np.float32)
    _bulk_in_buf: np.ndarray | None = None
    _bulk_in_len: int = 0
    _bulk_chunk_pool: tuple[np.ndarray, ...] | None = None
    _bulk_chunk_pool_idx: int = 0
    convert_chunk_bulk_queue_in: Queue[np.ndarray | None] = Queue()
    convert_chunk_bulk_queue_out: Queue[np.ndarray] = Queue()
    convert_chunk_bulk_queue_monitor: Queue[np.ndarray] = Queue()

    def _acquire_prep_subchunk(self, size: int, dtype: np.dtype[Any]) -> np.ndarray:
        if self._prep_queue_in.qsize() >= 14:
            return np.empty(size, dtype=dtype)
        if (
            self._prep_subchunk_pool is None
            or self._prep_subchunk_pool[0].shape[0] != size
            or self._prep_subchunk_pool[0].dtype != dtype
        ):
            self._prep_subchunk_pool = tuple(np.empty(size, dtype=dtype) for _ in range(16))
            self._prep_subchunk_pool_idx = 0
        idx = self._prep_subchunk_pool_idx
        self._prep_subchunk_pool_idx = (idx + 1) & 15
        return self._prep_subchunk_pool[idx]

    def _acquire_bulk_input_chunk(self, chunk_size: int, dtype: np.dtype[Any]) -> np.ndarray:
        if self.convert_chunk_bulk_queue_in.qsize() >= 6:
            return np.empty(chunk_size, dtype=dtype)
        if (
            self._bulk_chunk_pool is None
            or self._bulk_chunk_pool[0].shape[0] != chunk_size
            or self._bulk_chunk_pool[0].dtype != dtype
        ):
            self._bulk_chunk_pool = tuple(np.empty(chunk_size, dtype=dtype) for _ in range(8))
            self._bulk_chunk_pool_idx = 0
        idx = self._bulk_chunk_pool_idx
        self._bulk_chunk_pool_idx = (idx + 1) & 7
        return self._bulk_chunk_pool[idx]

    @staticmethod
    def _drain_bulk_output_queue(queue_obj: Queue[np.ndarray]) -> np.ndarray | None:
        ready_size = queue_obj.qsize()
        if ready_size <= 0:
            return None
        if ready_size == 1:
            try:
                return queue_obj.get_nowait()
            except Empty:
                return None
        chunks: list[np.ndarray] = []
        for _ in range(ready_size):
            try:
                chunks.append(queue_obj.get_nowait())
            except Empty:
                break
        if not chunks:
            return None
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    def is_convert_chunk_bulk_started(self) -> bool:
        return self.vc_info.bulk_process_start_flag

    def start_convert_chunk_bulk(self) -> None:
        logger.warning("start_convert_chunk_bulk called")
        if self.vc_info.bulk_process_start_flag is True:
            logger.warning("bulk conversion process is already started.")
            return None
        self.check_and_update_pipeline()
        self.vc_info.bulk_process_start_flag = True
        self.prep_process = threading.Thread(target=self._convert_chunk_prep_internal)
        self.bulk_process = threading.Thread(target=self.convert_chunk_bulk_internal)
        self.prep_process.start()
        self.bulk_process.start()

    def stop_convert_chunk_bulk(self) -> None:
        prep_alive = self.prep_process is not None and self.prep_process.is_alive()
        bulk_alive = self.bulk_process is not None and self.bulk_process.is_alive()
        if self.vc_info.bulk_process_start_flag is False and not prep_alive and not bulk_alive:
            logger.debug("bulk conversion process is already stopped.")
            return None
        self.vc_info.bulk_process_start_flag = False
        if prep_alive and self.prep_process is not None:
            self._prep_queue_in.put_nowait(None)
            self.prep_process.join()
        self.prep_process = None
        if bulk_alive and self.bulk_process is not None:
            self.convert_chunk_bulk_queue_in.put_nowait(None)
            self.bulk_process.join()
        self.bulk_process = None
        if isinstance(self.vc_pipeline, RVCPipeline):
            self.vc_pipeline.stop_pitch_worker()
        self._prep_queue_in = Queue()
        self._prep_enqueued_samples = 0
        self._prep_dequeued_samples = 0
        self.convert_chunk_bulk_queue_in = Queue()
        self.convert_chunk_bulk_queue_out = Queue()
        self.convert_chunk_bulk_queue_monitor = Queue()

    def _convert_float32_to_int16(self, samples: np.ndarray) -> np.ndarray:
        n = int(samples.shape[0])
        if self._prep_i16_buf.shape[0] < n:
            self._prep_i16_buf = np.empty(max(n, 24000), dtype=np.int16)
        out = self._prep_i16_buf[:n]
        if self._prep_f32_buf.shape[0] < n:
            self._prep_f32_buf = np.empty(max(n, 24000), dtype=np.float32)
        tmp = self._prep_f32_buf[:n]
        np.multiply(samples, np.float32(32768.0), out=tmp)
        np.clip(tmp, np.float32(-32768.0), np.float32(32767.0), out=tmp)
        np.copyto(out, tmp, casting="unsafe")
        return out

    def _append_prepared_samples_locked(self, incoming: np.ndarray, chunk_size: int) -> None:
        buf = self._bulk_in_buf
        n = int(incoming.shape[0])
        if (
            n == 0
            and buf is not None
            and buf.dtype == incoming.dtype
            and buf.shape[0] >= chunk_size
            and self.waveform_rest.base is buf
            and self.waveform_rest.shape[0] == self._bulk_in_len
        ):
            return

        if (
            buf is None
            or buf.dtype != incoming.dtype
            or buf.shape[0] < chunk_size
            or self.waveform_rest.base is not buf
            or self.waveform_rest.shape[0] != self._bulk_in_len
        ):
            old_rest = (
                self.waveform_rest
                if self.waveform_rest.dtype == incoming.dtype and self.waveform_rest.size > 0
                else np.empty(0, dtype=incoming.dtype)
            )
            cap = max(chunk_size * 2, old_rest.shape[0] + n, 4096)
            buf = np.empty(cap, dtype=incoming.dtype)
            if old_rest.shape[0] > 0:
                np.copyto(buf[: old_rest.shape[0]], old_rest)
            self._bulk_in_buf = buf
            self._bulk_in_len = old_rest.shape[0]

        if self._bulk_in_len + n < chunk_size:
            if n > 0:
                np.copyto(buf[self._bulk_in_len : self._bulk_in_len + n], incoming)
                self._bulk_in_len += n
            self.waveform_rest = buf[: self._bulk_in_len]
        else:
            pos = 0
            if self._bulk_in_len > 0:
                need = chunk_size - self._bulk_in_len
                chunk_buf = self._acquire_bulk_input_chunk(chunk_size, incoming.dtype)
                np.copyto(chunk_buf[: self._bulk_in_len], buf[: self._bulk_in_len])
                np.copyto(chunk_buf[self._bulk_in_len :], incoming[:need])
                self.convert_chunk_bulk_queue_in.put(chunk_buf)
                pos = need
                self._bulk_in_len = 0

            while n - pos >= chunk_size:
                chunk_buf = self._acquire_bulk_input_chunk(chunk_size, incoming.dtype)
                np.copyto(chunk_buf, incoming[pos : pos + chunk_size])
                self.convert_chunk_bulk_queue_in.put(chunk_buf)
                pos += chunk_size

            rem = n - pos
            if rem > 0:
                np.copyto(buf[:rem], incoming[pos:])
            self._bulk_in_len = rem
            self.waveform_rest = buf[:rem]

    def _accumulate_bulk_input(self, waveform: np.ndarray, chunk_size: int) -> None:
        snap = getattr(self, "_active_snapshot", None)
        conf = None if snap is not None else ConfigurationManager.get_instance().get_voice_changer_configuration()
        source = snap if snap is not None else conf
        assert source is not None
        enable_noise_suppression = bool(source.enable_noise_suppression)
        input_sr = self._get_effective_input_sample_rate(conf)

        with self._prep_lock:
            if enable_noise_suppression:
                if not hasattr(self, "rnnoise_processor"):
                    self.rnnoise_processor = RnnoiseProcessor()
                self._rnnoise_active = True
                if waveform.dtype == np.int16:
                    n = int(waveform.shape[0])
                    if self._prep_f32_buf.shape[0] < n:
                        self._prep_f32_buf = np.empty(max(n, 24000), dtype=np.float32)
                    in_f32 = self._prep_f32_buf[:n]
                    np.multiply(waveform, np.float32(1.0 / 32768.0), out=in_f32)
                    denoised_f32 = self.rnnoise_processor.process_streaming(in_f32, input_sr, copy_output=False)
                    prepared = (
                        self._convert_float32_to_int16(denoised_f32)
                        if denoised_f32.size > 0
                        else np.empty(0, dtype=np.int16)
                    )
                else:
                    in_f32 = waveform.astype(np.float32, copy=False)
                    prepared = self.rnnoise_processor.process_streaming(in_f32, input_sr, copy_output=False)
                self._append_prepared_samples_locked(prepared, chunk_size)
            else:
                if getattr(self, "_rnnoise_active", False):
                    self._rnnoise_active = False
                    if hasattr(self, "rnnoise_processor"):
                        flushed = self.rnnoise_processor.flush_and_reset()
                        if flushed.size > 0:
                            flushed_prepared = (
                                self._convert_float32_to_int16(flushed) if waveform.dtype == np.int16 else flushed
                            )
                            self._append_prepared_samples_locked(flushed_prepared, chunk_size)
                self._append_prepared_samples_locked(waveform, chunk_size)

    def _convert_chunk_prep_internal(self) -> None:
        with realtime_audio_thread():
            while True:
                try:
                    if self.vc_info.bulk_process_start_flag is False:
                        logger.debug("bulk preparation process awared the stop operation.")
                        return None
                    sub = self._prep_queue_in.get(timeout=0.5)
                    if sub is None or self.vc_info.bulk_process_start_flag is False:
                        return None
                    self._prep_dequeued_samples += int(sub.shape[0])
                    chunk_size = getattr(self, "chunk_size", 0)
                    if chunk_size <= 0:
                        chunk_sec = self._require_pipeline().get_chunk_sec()
                        chunk_size = int(round(self._get_effective_input_sample_rate() * chunk_sec))
                        self.chunk_size = chunk_size
                    self._accumulate_bulk_input(sub, chunk_size)
                except Empty:
                    pass
                except Exception as e:
                    logger.warning("Failed to _convert_chunk_prep_internal: %s", e, exc_info=True)

    def convert_chunk_bulk(self, waveform: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        try:
            if self.vc_info.bulk_process_start_flag is False:
                logger.debug("bulk conversion process is not started.")
                return (None, None)
            self.vc_chunk_sec = self._require_pipeline().get_chunk_sec()
            chunk_size = int(round(self.input_sample_rate * self.vc_chunk_sec))
            self.chunk_size = chunk_size

            n = int(waveform.shape[0])
            if n > 0:
                sub_buf = self._acquire_prep_subchunk(n, waveform.dtype)
                np.copyto(sub_buf, waveform)
                self._prep_enqueued_samples += n
                self._prep_queue_in.put_nowait(sub_buf)

            output = self._drain_bulk_output_queue(self.convert_chunk_bulk_queue_out)
            monitor = (
                self._drain_bulk_output_queue(self.convert_chunk_bulk_queue_monitor)
                if self.vc_info.monitor_enabled is True
                else None
            )
            return (output, monitor)
        except Exception as e:
            logger.warning("Failed to convert_chunk_bulk: %s", e, exc_info=True)
            raise e

    def convert_chunk_bulk_internal(self) -> None:
        with realtime_audio_thread():
            if isinstance(self.vc_pipeline, RVCPipeline):
                self.vc_pipeline.apply_faiss_thread_count()
            silent_input_samples = 0
            monitor_silent_input_samples = 0
            while True:
                try:
                    if self.vc_info.bulk_process_start_flag is False:
                        logger.debug("bulk conversion process awared the stop operation.")
                        self.convert_chunk_bulk_queue_in = Queue()
                        self.convert_chunk_bulk_queue_out = Queue()
                        self.convert_chunk_bulk_queue_monitor = Queue()
                        return None
                    w = self.convert_chunk_bulk_queue_in.get(timeout=0.5)
                    if w is None or self.vc_info.bulk_process_start_flag is False:
                        continue
                    converted, converted_for_monitor = self.convert_chunk(w)
                    silence_delay_samples = round(self.input_sample_rate * SILENCE_SKIP_DELAY_SEC)
                    if np.any(converted):
                        silent_input_samples = 0
                        self.convert_chunk_bulk_queue_out.put(converted)
                    else:
                        if silent_input_samples < silence_delay_samples:
                            self.convert_chunk_bulk_queue_out.put(converted)
                        silent_input_samples += len(w)

                    if converted_for_monitor is None:
                        monitor_silent_input_samples = 0
                    elif np.any(converted_for_monitor):
                        monitor_silent_input_samples = 0
                        self.convert_chunk_bulk_queue_monitor.put(converted_for_monitor)
                    else:
                        if monitor_silent_input_samples < silence_delay_samples:
                            self.convert_chunk_bulk_queue_monitor.put(converted_for_monitor)
                        monitor_silent_input_samples += len(w)
                except Empty:
                    pass
                except Exception as e:
                    logger.warning("Failed to convert_chunk_bulk_internal: %s", e, exc_info=True)

    def convert_chunk(self, waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Convert waveform.

        Args:
            waveform (np.ndarray): waveform data. int16 or float32. shape: (n,)

        Returns:
            np.ndarray: converted waveform. int16 or float32. shape: (n,)
            np.ndarray: converted waveform for monitor. int16 or float32. shape: (n,)
        """
        snap = getattr(self, "_active_snapshot", None)
        if snap is not None:
            perf_enabled = snap.realtime_process_status_enabled and snap.enable_performance_monitor
        else:
            conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
            perf_enabled = conf.realtime_process_status_enabled and conf.enable_performance_monitor
        if perf_enabled is True:
            self.realtime_process_status_send_counter += 1
            chunk_sec = self.vc_chunk_sec if hasattr(self, "vc_chunk_sec") and self.vc_chunk_sec > 0 else 0.1
            if self.realtime_process_status_send_counter >= REALTIME_PROCESS_STATUS_SEND_INTERVAL_SEC / chunk_sec:
                self.realtime_process_status_send_counter = 0
                start_time = time.time()
                (output, monitor) = self._convert_chunk(waveform)
                end_time = time.time()
                elapsed_time = round(end_time - start_time, 3)
                input_size = len(waveform)
                in_qsize = (
                    self.convert_chunk_bulk_queue_in.qsize() if hasattr(self, "convert_chunk_bulk_queue_in") else 0
                )
                chunk_sz = self.chunk_size if hasattr(self, "chunk_size") and self.chunk_size > 0 else input_size
                rest_len = len(self.waveform_rest) if hasattr(self, "waveform_rest") else 0
                prep_pending = max(
                    0,
                    getattr(self, "_prep_enqueued_samples", 0) - getattr(self, "_prep_dequeued_samples", 0),
                )
                input_buffer_size = prep_pending + rest_len + in_qsize * chunk_sz

                performance_data = PerformanceData(
                    inputBufferSize=input_buffer_size,
                    elapsedTime=elapsed_time,
                )

                self.emit("status", "realtime_process_status", performance_data.model_dump(by_alias=True))

                return (output, monitor)

            (output, monitor) = self._convert_chunk(waveform)
            return (output, monitor)

        (output, monitor) = self._convert_chunk(waveform)
        return (output, monitor)

    def _get_effective_input_sample_rate(self, conf: Any | None = None) -> int:
        sr_attr = getattr(self, "input_sample_rate", -1)
        if isinstance(sr_attr, int) and sr_attr > 0:
            return sr_attr
        if conf is not None:
            conf_sr = getattr(conf, "input_sample_rate", -1)
            if isinstance(conf_sr, int) and conf_sr > 0:
                return conf_sr
        return 48000

    def _apply_input_filters(
        self,
        waveform: np.ndarray,
        *,
        input_sample_rate: int,
        enable_high_pass: bool,
        high_cutoff: float,
        enable_low_pass: bool,
        low_cutoff: float,
    ) -> np.ndarray:
        return self._get_input_filter_processor().process(
            waveform,
            input_sample_rate=input_sample_rate,
            enable_high_pass=enable_high_pass,
            high_cutoff=high_cutoff,
            enable_low_pass=enable_low_pass,
            low_cutoff=low_cutoff,
        )

    def _convert_chunk(self, waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Convert waveform.

        Args:
            waveform (np.ndarray): waveform data. int16 or float32. shape: (n,)

        Returns:
            np.ndarray: converted waveform. int16 or float32. shape: (n,)
            np.ndarray: converted waveform for monitor. int16 or float32. shape: (n,)
        """
        snap = getattr(self, "_active_snapshot", None)
        conf = None if snap is not None else ConfigurationManager.get_instance().get_voice_changer_configuration()
        source = snap if snap is not None else conf
        assert source is not None
        pass_through = bool(source.pass_through)
        enable_noise_suppression = bool(source.enable_noise_suppression)
        enable_high_pass_filter = bool(source.enable_high_pass_filter)
        high_pass_cutoff = float(source.high_pass_filter_cutoff)
        enable_low_pass_filter = bool(source.enable_low_pass_filter)
        low_pass_cutoff = float(source.low_pass_filter_cutoff)
        noise_gate = float(source.noise_gate)
        if snap is not None:
            input_pitch_shift = int(snap.input_pitch_shift)
        else:
            slot_info = getattr(getattr(self, "vc_pipeline", None), "slot_info", None)
            input_pitch_shift = slot_info.input_pitch_shift if isinstance(slot_info, RVCSlotInfo) else 0
        input_sr = self._get_effective_input_sample_rate(conf)

        input_data_type = waveform.dtype
        float_waveform = (
            waveform.astype(np.float32) / 32768.0
            if input_data_type == np.int16
            else waveform.astype(np.float32, copy=False)
        )

        if not self.vc_info.bulk_process_start_flag:
            if enable_noise_suppression:
                if not hasattr(self, "rnnoise_processor"):
                    self.rnnoise_processor = RnnoiseProcessor()
                self._rnnoise_active = True
                float_waveform = self.rnnoise_processor.process(float_waveform, input_sr, copy_output=pass_through)
            elif getattr(self, "_rnnoise_active", False):
                self._rnnoise_active = False
                if hasattr(self, "rnnoise_processor"):
                    self.rnnoise_processor.reset()

        filtered_waveform = self._apply_input_filters(
            float_waveform,
            input_sample_rate=input_sr,
            enable_high_pass=enable_high_pass_filter,
            high_cutoff=high_pass_cutoff,
            enable_low_pass=enable_low_pass_filter,
            low_cutoff=low_pass_cutoff,
        )

        if input_pitch_shift != 0:
            if not hasattr(self, "input_pitch_shifter"):
                self.input_pitch_shifter = InputPitchShifter()
            self._input_pitch_active = True
            filtered_waveform = self.input_pitch_shifter.process(
                filtered_waveform,
                input_sr,
                input_pitch_shift,
            )
        elif getattr(self, "_input_pitch_active", False):
            self._input_pitch_active = False
            if hasattr(self, "input_pitch_shifter"):
                self.input_pitch_shifter.reset()

        if pass_through or getattr(self, "vc_pipeline", None) is None:
            if not getattr(self, "_passthrough_gate_active", False):
                self._passthrough_gate_active = True
                self._passthrough_gate_open = True
                self._passthrough_gate_below_samples = 0
            gate_open, below_samples = evaluate_chunk_noise_gate(
                filtered_waveform,
                noise_gate,
                input_sr,
                is_gate_open=getattr(self, "_passthrough_gate_open", True),
                below_threshold_samples=getattr(self, "_passthrough_gate_below_samples", 0),
            )
            self._passthrough_gate_open = gate_open
            self._passthrough_gate_below_samples = below_samples
            gated_waveform = filtered_waveform if gate_open else np.zeros_like(filtered_waveform)
            passthrough_input = (
                np.clip(gated_waveform * 32768.0, -32768.0, 32767.0).astype(np.int16)
                if input_data_type == np.int16
                else gated_waveform
            )
            waveform_out = self._exec_resample_pass_through_in_out(passthrough_input)
            if self.vc_info.recording_start_flag is True:
                self.output_record.append(
                    (waveform_out / 32768).copy() if input_data_type == np.int16 else waveform_out.copy()
                )
            if self.vc_info.monitor_enabled is True:
                waveform_monitor = self._exec_resample_pass_through_in_monitor(passthrough_input)
                return (waveform_out, waveform_monitor)
            return (waveform_out, None)

        if getattr(self, "_passthrough_gate_active", False):
            self._passthrough_gate_active = False
            self._passthrough_gate_open = True
            self._passthrough_gate_below_samples = 0

        pipeline = self._require_pipeline()
        vc_chunk_sec = pipeline.get_chunk_sec()
        vc_input_bitdepth = pipeline.get_input_bitdepth()
        vc_output_bitdepth = pipeline.get_output_bitdepth()
        vc_needs_crossfade = pipeline.needs_crossfade()

        input_size = int(self.vc_info.vc_input_sample_rate * vc_chunk_sec)
        output_size = int(self.vc_info.vc_output_sample_rate * vc_chunk_sec)

        pipeline_input = (
            np.clip(filtered_waveform * 32768.0, -32768.0, 32767.0).astype(np.int16)
            if vc_input_bitdepth == np.int16
            else filtered_waveform
        )
        resampled_waveform = self._exec_resample_in(pipeline_input)
        if resampled_waveform.shape[0] < input_size:
            original_shape = resampled_waveform.shape
            resampled_waveform = np.concatenate(
                [resampled_waveform, np.zeros(input_size - resampled_waveform.shape[0])]
            )
            padded_shape = resampled_waveform.shape
            logger.debug("data type resampled is short. padded.: %s, shape: %s", original_shape, padded_shape)

        if hasattr(self, "vc_info") and self.vc_info.vc_output_sample_rate > 0 and output_size > 0:
            actual_chunk_sec = output_size / self.vc_info.vc_output_sample_rate
        else:
            actual_chunk_sec = vc_chunk_sec

        real_crossfade_sec = min(CROSSFADE_SEC, actual_chunk_sec)
        converted_waveform = pipeline.run(resampled_waveform, real_crossfade_sec=real_crossfade_sec)
        if vc_needs_crossfade is True:
            crossfade_frame = int(round(real_crossfade_sec * self.vc_info.vc_output_sample_rate))
            sola_search_frame = int(round(SOLA_SEARCH_FRAME_SEC * self.vc_info.vc_output_sample_rate))
            crossfaded_waveform = self.crossfade_processor.apply(
                converted_waveform, output_size, crossfade_frame, 0, 1, sola_search_frame
            )
        else:
            crossfaded_waveform = converted_waveform

        resampled_waveform_out = self._exec_resample_out(crossfaded_waveform)
        if vc_output_bitdepth != input_data_type:
            if input_data_type == np.int16:
                resampled_waveform_out = (resampled_waveform_out * 32768).astype(np.int16)
            elif input_data_type == np.float32:
                resampled_waveform_out = (resampled_waveform_out / 32768).astype(np.float32)

        if self.vc_info.recording_start_flag is True:
            self.output_record.append(resampled_waveform_out.copy())

        # Read monitor_enabled once: another thread may toggle it during conversion.
        resampled_waveform_monitor: np.ndarray | None = None
        if self.vc_info.monitor_enabled is True:
            resampled_waveform_monitor = self._exec_resample_monitor(crossfaded_waveform)
            if vc_output_bitdepth != input_data_type:
                if input_data_type == np.int16:
                    resampled_waveform_monitor = (resampled_waveform_monitor * 32768).astype(np.int16)
                elif input_data_type == np.float32:
                    resampled_waveform_monitor = (resampled_waveform_monitor / 32768).astype(np.float32)

        return (resampled_waveform_out, resampled_waveform_monitor)

    def __del__(self) -> None:
        logger.info("VoiceChanger is deleting.")
        if self.vc_info.bulk_process_start_flag is True:
            logger.info("bulk_process is stopping.")
            self.stop_convert_chunk_bulk()
        if hasattr(self, "rnnoise_processor"):
            self.rnnoise_processor.close()
        logger.info("VoiceChanger is deleted.")
