import math
import os
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any, cast

import faiss
import numpy as np
import samplerate as sr

from vcclient.device import (
    DeviceConfig,
    get_device,
)
from vcclient.logger import logger

from ...configuration_manager.configuration_manager import ConfigurationManager
from ...data_types.slot_manager_data_types import RVCSlotInfo, SlotInfoMember
from ...data_types.voice_changer_data_types import RVCPipelineInfo
from ...slot_manager.embedder_metadata import resolve_effective_embedder
from ...slot_manager.model_importer.rvc_model_estimator.rvc_model_estimator import estimate_rvc_model
from ...voice_changer_const import (
    CROSSFADE_SEC,
    SOLA_SEARCH_FRAME_SEC,
    EmbedderType,
    ModelDir,
    PitchEstimatorType,
    RVCInferencerOnnxVersion,
)
from ..embedders.embedder_manager import EmbedderManager
from ..inferencer.inferencer_manager import InferencerManager
from ..inferencer.rvc_inferencer import RVCInferencer
from ..noise_gate import (
    has_noise_gate_onset,
    update_noise_gate_state,
)
from ..pitch_estimator.pitch_estimator_manager import PitchEstimatorManager
from .vc_pipeline import VCPipeline

EMBEDDER_HOP_SAMPLES = 320
FAISS_TUNING_REPETITIONS = 3
MIN_FORMANT_SHIFT = -3.0
MAX_FORMANT_SHIFT = 3.0
_RVC_F0_MIN = 50.0
_RVC_F0_MAX = 1100.0
_RVC_F0_MEL_MIN = 1127.0 * math.log(1.0 + _RVC_F0_MIN / 700.0)
_RVC_F0_MEL_MAX = 1127.0 * math.log(1.0 + _RVC_F0_MAX / 700.0)


def _quantize_f0_coarse(f0: np.ndarray) -> np.ndarray:
    """Quantize continuous Hz pitch into RVC coarse mel bins 1..255."""
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    positive = f0_mel > 0.0
    f0_mel[positive] = (f0_mel[positive] - _RVC_F0_MEL_MIN) * 254.0 / (_RVC_F0_MEL_MAX - _RVC_F0_MEL_MIN) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64)


def _align_right_frames(
    feats: np.ndarray,
    pitch: np.ndarray | None,
    pitch_coarse: np.ndarray | None,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Pad on the left or trim from the left so the newest frame stays right-aligned at target_frames."""
    current_frames = feats.shape[1]
    if current_frames == target_frames:
        return feats, pitch, pitch_coarse
    if current_frames < target_frames:
        pad = target_frames - current_frames
        feats = np.pad(feats, ((0, 0), (pad, 0), (0, 0)), mode="edge")
        if pitch is not None:
            pitch = np.pad(pitch, ((0, 0), (pad, 0)), mode="edge")
        if pitch_coarse is not None:
            pitch_coarse = np.pad(pitch_coarse, ((0, 0), (pad, 0)), mode="edge")
        return feats, pitch, pitch_coarse
    feats = feats[:, -target_frames:, :]
    if pitch is not None:
        pitch = pitch[:, -target_frames:]
    if pitch_coarse is not None:
        pitch_coarse = pitch_coarse[:, -target_frames:]
    return feats, pitch, pitch_coarse


def _prepare_formant_shifted_inputs(
    feats: np.ndarray,
    pitch: np.ndarray,
    formant_shift: float,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-warp features and inversely shift continuous/coarse F0 into fixed target_frames."""
    alpha = 2.0 ** (formant_shift / 12.0)
    src_frames = feats.shape[1]
    if src_frames <= 1:
        src_positions = np.zeros(target_frames, dtype=np.float64)
    else:
        src_positions = (src_frames - 1) - (target_frames - 1 - np.arange(target_frames, dtype=np.float64)) / alpha
        src_positions = np.clip(src_positions, 0.0, float(src_frames - 1))

    idx_low = np.floor(src_positions).astype(np.intp)
    idx_high = np.minimum(idx_low + 1, src_frames - 1)
    frac = src_positions - idx_low

    feat_weight = frac.astype(feats.dtype, copy=False)[np.newaxis, :, np.newaxis]
    feats_warped = (1.0 - feat_weight) * feats[:, idx_low, :] + feat_weight * feats[:, idx_high, :]

    f0_src = pitch[0] / alpha
    p_low = f0_src[idx_low]
    p_high = f0_src[idx_high]
    both_voiced = (p_low > 0.0) & (p_high > 0.0)
    # Keep voiced/unvoiced edges discrete rather than interpolating toward 0 Hz.
    nearest = np.where(frac < 0.5, p_low, p_high)
    f0_warped = np.where(both_voiced, (1.0 - frac) * p_low + frac * p_high, nearest)
    pitch_warped = f0_warped.astype(pitch.dtype, copy=False)[np.newaxis, :]
    pitch_coarse_warped = _quantize_f0_coarse(f0_warped)[np.newaxis, :]
    return feats_warped, pitch_coarse_warped, pitch_warped


def _resample_formant_output(converted: np.ndarray, real_output_size: int, alpha: float) -> np.ndarray:
    """Resample vocoder audio by 1/alpha so formant shifts cleanly while preserving duration and pitch."""
    resampled = sr.resample(converted, 1.0 / alpha, converter_type="sinc_fastest")
    if resampled.shape[0] < real_output_size:
        return np.pad(resampled, (real_output_size - resampled.shape[0], 0))
    return resampled[-real_output_size:]


class RVCPipeline(VCPipeline):
    processing_window: int = 160
    rvc: RVCInferencer
    slot_index: int
    model_id: str | None
    gpu_device_id: int
    device: DeviceConfig
    pitch_estimator_type: PitchEstimatorType
    index_data: tuple[faiss.Index, np.ndarray] | None
    _faiss_thread_count: int | None = None
    pitchf_buffer: np.ndarray | None
    feature_buffer: np.ndarray
    is_gate_open: bool = True

    def __init__(
        self,
        slot_info: SlotInfoMember,
        *,
        device: DeviceConfig | int | None = None,
        extra_frame_sec: float | None = None,
        snapshot_getter: Callable[[], Any] | None = None,
    ) -> None:
        if not isinstance(slot_info, RVCSlotInfo):
            raise TypeError(f"slot_info must be RVCSlotInfo, got {type(slot_info).__name__}")
        self._slot_info = slot_info
        self._snapshot_getter = snapshot_getter
        self._fixed_extra_frame_sec = extra_frame_sec
        self.slot_index = slot_info.slot_index
        self.model_id = getattr(slot_info, "model_id", None)
        if device is not None:
            target_device = get_device(device) if isinstance(device, int) else device
        else:
            conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
            target_device = get_device(conf.gpu_device_id_int)
        self.device = target_device
        self.gpu_device_id = target_device.id
        self.pitch_estimator_type = slot_info.pitch_estimator
        if slot_info.model_file is None:
            raise ValueError(f"RVC slot {slot_info.slot_index} has no model file configured.")
        target_frames = self._calculate_target_feats_length()
        self.target_frames = target_frames
        model_path = (
            slot_info.model_file
            if slot_info.model_file.is_absolute()
            else ModelDir / str(slot_info.slot_index) / slot_info.model_file
        )

        if slot_info.emb_channels in (256, 768):
            emb_channels = slot_info.emb_channels
        else:
            estimated = estimate_rvc_model(model_path)
            emb_channels = estimated.emb_channels

        resolved = resolve_effective_embedder(slot_info.embedder, slot_info.metadata_embedder, emb_channels)
        if resolved.fallback:
            logger.warning(
                "Unsupported embedder %r for model %s; falling back to %s at runtime.",
                resolved.metadata_embedder or slot_info.embedder,
                model_path.name,
                resolved.embedder,
            )

        self.embedder_type: EmbedderType = resolved.embedder
        self.emb_channels: int = emb_channels
        logger.info(
            "construct new pipelinepitch: slot_index:%s, model_id:%s, gpu_device_id:%s pitch_estimator: %s, embedder: %s (metadata=%s, resolved=%s, channels=%d)",
            self.slot_index,
            self.model_id,
            self.gpu_device_id,
            self.pitch_estimator_type,
            slot_info.embedder,
            slot_info.metadata_embedder,
            resolved.embedder,
            emb_channels,
        )
        self.pitch_estimator = PitchEstimatorManager.get_pitch_estimator(slot_info.pitch_estimator, self.device)
        self.embedder = EmbedderManager.get_embedder(resolved.embedder, self.device, emb_channels=emb_channels)
        self.rvc = cast(
            RVCInferencer,
            InferencerManager.get_inferencer(
                slot_info.inferencer_type,
                model_path,
                self.device,
                inferencer_type_version=cast(RVCInferencerOnnxVersion, slot_info.version),
                target_frames=target_frames,
                sample_rate=self.get_output_sample_rate(),
            ),
        )
        if slot_info.index_file is not None:
            index_path = (
                slot_info.index_file
                if slot_info.index_file.is_absolute()
                else ModelDir / str(slot_info.slot_index) / slot_info.index_file
            )
            self.index_data = self._load_index(index_path)
        else:
            self.index_data = None
        self.reset_buffers()

    def reset_buffers(self) -> None:
        """Reset streaming audio, pitch, feature, and noise-gate buffers."""
        self.audio_buffer = np.zeros([16384], dtype=float)
        self.pitchf_buffer = np.zeros([1, 1], dtype=np.float64)
        emb_channels = getattr(self, "emb_channels", None)
        if emb_channels not in (256, 768):
            slot_channels = getattr(self.slot_info, "emb_channels", 768)
            emb_channels = slot_channels if slot_channels in (256, 768) else 768
        self.feature_buffer = np.zeros((1, 1, emb_channels), dtype=np.float64)
        self.is_gate_open = True
        self.noise_gate_below_threshold_samples = 0

    def warmup(self) -> None:
        """Warm up ONNX sessions with a realistic audio chunk to trigger AOT/JIT compilation."""
        if not (hasattr(self, "embedder") and hasattr(self, "rvc") and hasattr(self, "pitch_estimator")):
            return

        try:
            chunk_sec = self.get_chunk_sec()
            input_sample_rate = self.get_input_sample_rate()
            sample_count = int(round(chunk_sec * input_sample_rate))
            if sample_count <= 0:
                sample_count = 8000

            real_crossfade_sec = min(chunk_sec, CROSSFADE_SEC)

            # Generate synthetic audio (440Hz sine wave) with sufficient amplitude to open noise gate
            t = np.arange(sample_count, dtype=np.float32) / input_sample_rate
            dummy_audio = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

            logger.info(
                "Warming up RVCPipeline ONNX sessions (slot=%s, chunk_sec=%.2f, samples=%d)...",
                self.slot_index,
                chunk_sec,
                sample_count,
            )
            self.run(dummy_audio, real_crossfade_sec=real_crossfade_sec)
            self._tune_faiss_threads(sample_count)
            logger.info("RVCPipeline warmup complete.")
        finally:
            self.reset_buffers()

    def _tune_faiss_threads(self, sample_count: int) -> None:
        if self.index_data is None or self._faiss_thread_count is not None:
            return
        index, vectors = self.index_data
        if len(vectors) == 0:
            return

        original_threads = faiss.omp_get_max_threads()
        max_threads = min(original_threads, os.process_cpu_count() or 1)
        if max_threads == 1:
            self._faiss_thread_count = 1
            return
        candidates = [1 << exponent for exponent in range(max_threads.bit_length())]
        if candidates[-1] != max_threads:
            candidates.append(max_threads)

        # Sample the reconstructed vectors to exercise the index without another embedder run.
        query_count = max(1, round(sample_count / EMBEDDER_HOP_SAMPLES))
        positions = np.linspace(0, len(vectors) - 1, FAISS_TUNING_REPETITIONS * query_count, dtype=np.intp)
        batches = vectors[positions].reshape(FAISS_TUNING_REPETITIONS, query_count, index.d)
        median_times: dict[int, float] = {}
        try:
            for thread_count in candidates:
                faiss.omp_set_num_threads(thread_count)
                index.search(batches[0], 1)
                elapsed_ns = []
                for batch in batches:
                    started_ns = perf_counter_ns()
                    index.search(batch, 1)
                    elapsed_ns.append(perf_counter_ns() - started_ns)
                median_times[thread_count] = median(elapsed_ns)
        except RuntimeError, ValueError:
            logger.warning(
                "Failed to tune FAISS threads for model %s. Using the OpenMP default.", self.model_id, exc_info=True
            )
            return
        finally:
            faiss.omp_set_num_threads(original_threads)

        fastest_ns = min(median_times.values())
        # Prefer fewer threads when the time saved is within 0.1 ms or 5% of the fastest median.
        tolerance_ns = max(100_000, fastest_ns * 0.05)
        self._faiss_thread_count = next(
            thread_count for thread_count in candidates if median_times[thread_count] <= fastest_ns + tolerance_ns
        )
        logger.info("Selected %d FAISS search threads for model %s.", self._faiss_thread_count, self.model_id)

    def apply_faiss_thread_count(self) -> None:
        """Apply the selected OpenMP limit on the thread that runs conversion."""
        if self._faiss_thread_count is not None:
            faiss.omp_set_num_threads(self._faiss_thread_count)

    @property
    def slot_info(self) -> RVCSlotInfo:
        getter = getattr(self, "_snapshot_getter", None)
        if getter is not None:
            snap = getter()
            if snap is not None:
                return self._slot_info.model_copy(
                    update={
                        "chunk_sec": snap.chunk_sec,
                        "pitch_estimator": snap.pitch_estimator,
                        "pitch_shift": snap.pitch_shift,
                        "index_ratio": snap.index_ratio,
                        "formant_shift": snap.formant_shift,
                    }
                )
        model_id = getattr(self, "model_id", None)
        if model_id is not None:
            try:
                from ...model_catalog import get_slot_info_by_model_id

                info = get_slot_info_by_model_id(model_id, use_cache_only=True)
                if info is not None:
                    return info
            except Exception:
                pass
        return self._slot_info

    def _load_index(self, index_file: Path) -> tuple[faiss.Index, np.ndarray]:
        try:
            # Stream via Python file I/O + PyCallbackIOReader because faiss::FileIOReader uses narrow C fopen
            # and fails on non-ASCII Windows paths, without reading the whole file into memory at once.
            with Path(index_file).open("rb") as f:
                # Keep callback_reader referenced alongside buffered_reader; cast because
                # faiss.__init__.pyi omits PyCallbackIOReader (exported from swigfaiss).
                callback_reader = cast(
                    faiss.IOReader,
                    faiss.PyCallbackIOReader(f.read),  # type: ignore[attr-defined]
                )
                buffered_reader = faiss.BufferedIOReader(callback_reader)
                index = faiss.read_index(buffered_reader)
        except Exception as e:
            logger.error("load index failed. %s", index_file)
            raise RuntimeError(f"Failed to load index '{index_file}': {e}") from e
        big_npy = index.reconstruct_n(0, index.ntotal)
        return index, big_npy

    def get_input_sample_rate(self) -> int:
        return 16000

    def get_output_sample_rate(self) -> int:
        return self.slot_info.sample_rate

    def get_input_bitdepth(self) -> type[np.generic]:
        return np.float32

    def get_output_bitdepth(self) -> type[np.generic]:
        return np.float32

    def get_chunk_sec(self) -> float:
        getter = getattr(self, "_snapshot_getter", None)
        if getter is not None:
            snap = getter()
            if snap is not None:
                return float(snap.chunk_sec)
        return self.slot_info.chunk_sec

    def _calculate_target_feats_length(self) -> int:
        from vcclient.device.coreml_patch import calculate_target_feats_length

        fixed_extra = getattr(self, "_fixed_extra_frame_sec", None)
        if fixed_extra is not None:
            extra_frame_sec = float(fixed_extra)
        else:
            getter = getattr(self, "_snapshot_getter", None)
            snap = getter() if getter is not None else None
            if snap is not None:
                extra_frame_sec = float(snap.extra_frame_sec)
            else:
                extra_frame_sec = ConfigurationManager.get_instance().get_voice_changer_configuration().extra_frame_sec
        chunk_sec = self.get_chunk_sec()
        return calculate_target_feats_length(
            chunk_sec=chunk_sec,
            extra_frame_sec=extra_frame_sec,
            max_formant_shift=MAX_FORMANT_SHIFT if self._slot_info.is_f0 else 0.0,
        )

    def needs_crossfade(self) -> bool:
        return True

    def get_pitch_estimator_type(self) -> PitchEstimatorType:
        return self.pitch_estimator_type

    def get_gpu_device_id(self) -> int:
        return self.gpu_device_id

    def set_pitch_estimator_type(self, pitch_estimator_type: PitchEstimatorType) -> None:
        logger.info("pitch estimator is changed: %s -> %s", self.pitch_estimator_type, pitch_estimator_type)
        target = self.device if hasattr(self, "device") else self.gpu_device_id
        self.pitch_estimator = PitchEstimatorManager.get_pitch_estimator(pitch_estimator_type, target)
        self.pitch_estimator_type = pitch_estimator_type
        if hasattr(self, "_slot_info") and self._slot_info is not None:
            self._slot_info.pitch_estimator = pitch_estimator_type
        logger.info("pitch estimator is changed: done")

    def _generate_inputs(
        self, audio: np.ndarray, crossfade_overlap_sec: float, extra_frame_sec: float
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int, float, int]:
        new_frame_size = audio.shape[0]
        crossfade_overlap_size = int(crossfade_overlap_sec * self.get_input_sample_rate())
        sola_search_frame_size = int(SOLA_SEARCH_FRAME_SEC * self.get_input_sample_rate())
        extra_frame_size = int(extra_frame_sec * self.get_input_sample_rate())

        self.audio_buffer = np.concatenate([self.audio_buffer, audio], 0)
        convert_size = new_frame_size + crossfade_overlap_size + sola_search_frame_size + extra_frame_size
        embedder_hop_size = self.processing_window * 1
        hop_mod = convert_size % embedder_hop_size
        if hop_mod != 0:
            convert_size = convert_size + (embedder_hop_size - hop_mod)

        real_convert_size = (new_frame_size + crossfade_overlap_size + sola_search_frame_size) * (
            self.get_output_sample_rate() / self.get_input_sample_rate()
        )
        real_convert_size = int(round(real_convert_size))

        if self.audio_buffer.shape[0] < convert_size:
            self.audio_buffer = np.concatenate([np.zeros([convert_size]), self.audio_buffer])
        self.audio_buffer = self.audio_buffer[-1 * convert_size :]

        crop_offset = -1 * (new_frame_size + crossfade_overlap_size)
        crop_end = -1 * crossfade_overlap_size if crossfade_overlap_size > 0 else None
        crop = self.audio_buffer[crop_offset:crop_end]
        input_volume = float(np.sqrt(np.square(crop).mean())) if crop.size > 0 else 0.0

        return (
            self.audio_buffer,
            self.pitchf_buffer,
            self.feature_buffer,
            convert_size,
            input_volume,
            real_convert_size,
        )

    def _update_noise_gate(self, vol_db: float, threshold_db: float, sample_count: int) -> None:
        self.is_gate_open, self.noise_gate_below_threshold_samples = update_noise_gate_state(
            vol_db,
            threshold_db,
            sample_count,
            self.get_input_sample_rate(),
            is_gate_open=self.is_gate_open,
            below_threshold_samples=self.noise_gate_below_threshold_samples,
        )

    def _has_input_onset(self, samples: np.ndarray, threshold_db: float) -> bool:
        """Check short RMS windows through the newest input, including the crossfade region."""
        return has_noise_gate_onset(samples, threshold_db, self.get_input_sample_rate())

    def run(self, audio: np.ndarray, real_crossfade_sec: float) -> np.ndarray:
        if not isinstance(audio, np.ndarray):
            raise TypeError(f"audio must be a numpy array, got {type(audio).__name__}")
        if audio.ndim != 1:
            raise ValueError(f"audio should be 1d, got shape {audio.shape}.")
        if audio.dtype not in (np.float32, np.float64):
            raise TypeError(f"audio should be float32 or float64, got {audio.dtype}.")
        input_sample_num = audio.shape[0]
        getter = getattr(self, "_snapshot_getter", None)
        snap = getter() if getter is not None else None
        if snap is not None:
            extra_frame_sec = float(snap.extra_frame_sec)
            noise_gate = float(snap.noise_gate)
            pitch_shift = int(snap.pitch_shift)
            index_ratio = float(snap.index_ratio)
            formant_shift = float(snap.formant_shift)
            is_f0 = bool(self._slot_info.is_f0)
        else:
            slot_info = self.slot_info
            conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
            extra_frame_sec = conf.extra_frame_sec
            noise_gate = conf.noise_gate
            pitch_shift = slot_info.pitch_shift
            index_ratio = slot_info.index_ratio
            formant_shift = float(slot_info.formant_shift)
            is_f0 = slot_info.is_f0
        crossfacde_overlap_sec = real_crossfade_sec
        index_data = self.index_data

        new_audio = audio
        data = self._generate_inputs(audio, crossfacde_overlap_sec, extra_frame_sec)
        audio, prev_pitch, prev_feature, convert_size, vol, real_output_size = data

        reference_volume = 1
        if vol < 1e-06:
            vol_db = -np.inf
        else:
            vol_db = 20 * np.log10(vol / reference_volume)

        self._update_noise_gate(vol_db, noise_gate, input_sample_num)
        if not self.is_gate_open and self._has_input_onset(new_audio, noise_gate):
            self.is_gate_open = True
            self.noise_gate_below_threshold_samples = 0

        if not self.is_gate_open:
            logger.debug(
                "noise gate closed (vol_db=%s < open=%s, close=%s)",
                vol_db,
                noise_gate,
                noise_gate - 5.0,
            )
            return np.zeros(real_output_size).astype(float)

        if is_f0:
            pitch_coarse, pitch = self.pitch_estimator.estimate(
                audio,
                prev_pitch,
                pitch_shift,
                self.get_input_sample_rate(),
                self.processing_window,
                extra_frame_sec,
            )
        else:
            pitch_coarse, pitch = None, None

        feats = self.embedder.extract_features(audio)
        if index_data is not None and index_ratio > 0:
            index, big_npy = index_data
            new_feats = feats[0]
            feats_length = new_feats.shape[0]
            feats_channels = new_feats.shape[1]
            latest_audio_feats_length = round(input_sample_num / EMBEDDER_HOP_SAMPLES)
            new_feats = new_feats[-1 * latest_audio_feats_length :, :]
            if new_feats.dtype != np.float32:
                new_feats = new_feats.astype("float32")
            _, ix = index.search(new_feats, 1)
            new_feats_retrieved = big_npy[ix.squeeze()]
            new_feats_retrieved = np.concatenate(
                [
                    np.zeros((feats_length, feats_channels), dtype=np.float32),
                    prev_feature.squeeze(axis=0)[::2].astype("float32"),
                    new_feats_retrieved,
                ]
            )[-1 * feats_length :]
            feats = new_feats_retrieved[np.newaxis, :] * index_ratio + (1 - index_ratio) * feats

        # Upsample 50fps embedder features 2x along time to match the 100fps RVC vocoder input.
        feats = np.repeat(feats, 2, axis=1)

        npy_offset = math.floor(extra_frame_sec * 16000) // 360
        feats = feats[:, npy_offset * 2 :, :]
        if pitch is not None and pitch_coarse is not None:
            pitch = pitch[:, -feats.shape[1] :]
            pitch_coarse = pitch_coarse[:, -feats.shape[1] :]

        unshifted_feats = feats
        unshifted_pitch = pitch

        target_frames = getattr(self, "target_frames", None) or feats.shape[1]
        apply_formant_shift = is_f0 and pitch is not None and abs(formant_shift) >= 1e-6
        feats_in: np.ndarray
        pitch_in: np.ndarray | None
        pitch_coarse_in: np.ndarray | None
        if apply_formant_shift:
            assert pitch is not None
            alpha = 2.0 ** (formant_shift / 12.0)
            feats_in, pitch_coarse_in, pitch_in = _prepare_formant_shifted_inputs(
                feats,
                pitch,
                formant_shift,
                target_frames,
            )
            convert_length = math.ceil(real_output_size * alpha) + 64
        else:
            alpha = 1.0
            feats_in, pitch_in, pitch_coarse_in = _align_right_frames(feats, pitch, pitch_coarse, target_frames)
            convert_length = real_output_size

        feats_len_np = np.array([feats_in.shape[1]], dtype=np.int64)
        sid = np.array([0], dtype=np.int64)
        pitch_coarse_input = pitch_coarse_in if pitch_coarse_in is not None else np.empty(0, dtype=np.int64)
        pitchf_input = pitch_in if pitch_in is not None else np.empty(0, dtype=np.float32)
        converted = self.rvc.infer(
            feats_in, feats_len_np, pitch_coarse_input, pitchf_input, sid, convert_length=convert_length
        )
        if apply_formant_shift:
            converted = _resample_formant_output(converted, real_output_size, alpha)
        else:
            converted = converted[-real_output_size:]
        self.pitchf_buffer = unshifted_pitch
        self.feature_buffer = unshifted_feats

        converted = converted * np.sqrt(vol)

        converted = np.nan_to_num(converted, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return converted

    def get_pipeline_info(self) -> RVCPipelineInfo:
        inferencer_info = self.rvc.get_info()
        return RVCPipelineInfo(
            slot_index=self.slot_index,
            model_id=getattr(self, "model_id", None),
            input_sample_rate=self.get_input_sample_rate(),
            output_sample_rate=self.get_output_sample_rate(),
            chunk_sec=self.get_chunk_sec(),
            slot_info=self.slot_info.model_dump(),
            embedder_info=self.embedder.get_info(),
            pitch_estimator_info=self.pitch_estimator.get_info(),
            inferencer_info=inferencer_info,
        )
