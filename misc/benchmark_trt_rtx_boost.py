"""Benchmark unified Boost Mode (`BoostFusedRunner`) on TensorRT-RTX vs CUDA (and optional Standard Mode).

Uses the production `try_build_boost_fused_runner()` path for both `tensorrt_rtx` (selective FP16,
runtime `p_len`, fixed `"cuda"` `OrtValue` `IOBinding`, and `cudart` D2D pitch-history copy) and
`cuda` (selective FP16, baked `rvc_p_len`, `STFT -> Conv1D` DFT rewrite, and `enable_cuda_graph=1`),
with optional NVML live clock/P-state tracing and persistent cache reuse across clock sweeps.

Usage:
    uv run --project backend python misc/benchmark_trt_rtx_boost.py --include-cuda-boost
    uv run --project backend python misc/benchmark_trt_rtx_boost.py --include-cuda-boost --include-trt-standard
    uv run --project backend python misc/benchmark_trt_rtx_boost.py --quick --include-cuda-boost
    uv run --project backend python misc/benchmark_trt_rtx_boost.py --include-cuda-boost --wait-idle-sec 20 --record-clock-trace
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import ctypes
import gc
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx

IN_SAMPLE_RATE = 16_000
SOLA_SEARCH_FRAME_SEC = 0.012
EMBEDDER_HOP_SAMPLES = 160
SUPPORTED_SCENARIOS = ("f0_rmvpe", "f0_fcpe", "nof0")


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent.parent, Path.cwd()):
        if (parent / "backend").is_dir():
            return parent
    return Path.cwd()


def _ensure_backend_importable(repo_root: Path) -> None:
    backend_dir = str((repo_root / "backend").resolve())
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_").lower()
    return cleaned or "gpu"


def _query_nvidia_smi(device_index: int) -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                (
                    "--query-gpu=name,driver_version,pstate,clocks.current.graphics,clocks.current.memory,"
                    "clocks.max.graphics,clocks.max.memory,memory.total"
                ),
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError, OSError, subprocess.SubprocessError:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 8:
        return {"raw": line}
    return {
        "name": parts[0],
        "driver_version": parts[1],
        "pstate": parts[2],
        "clock_graphics_cur": parts[3],
        "clock_memory_cur": parts[4],
        "clock_graphics_max": parts[5],
        "clock_memory_max": parts[6],
        "memory_total": parts[7],
    }


def _get_trt_rtx_ep_version() -> str | None:
    for pkg_name in ("onnxruntime-ep-nv-tensorrt-rtx", "onnxruntime_ep_nv_tensorrt_rtx"):
        try:
            return importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _inspect_rvc_onnx(path: Path) -> dict[str, Any] | None:
    try:
        model = onnx.load(str(path), load_external_data=False)
    except OSError, ValueError, onnx.onnx_cpp2py_export.checker.ValidationError:
        return None
    input_names = [inp.name for inp in model.graph.input]
    feats_input = next((inp for inp in model.graph.input if inp.name == "feats"), None)
    if feats_input is None:
        return None
    emb_channels = 768
    dims = feats_input.type.tensor_type.shape.dim
    if len(dims) >= 3 and dims[2].dim_value in (256, 768):
        emb_channels = int(dims[2].dim_value)
    is_f0 = "pitch" in input_names and "pitchf" in input_names
    sample_rate = 40_000
    for prop in model.metadata_props:
        if prop.key == "sample_rate":
            try:
                sample_rate = int(prop.value)
            except ValueError:
                pass
    return {
        "path": path,
        "input_names": input_names,
        "emb_channels": emb_channels,
        "is_f0": is_f0,
        "sample_rate": sample_rate,
    }


def _discover_rvc_models(
    repo_root: Path,
    f0_arg: str | None,
    nof0_arg: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    f0_info: dict[str, Any] | None = None
    nof0_info: dict[str, Any] | None = None

    if f0_arg:
        f0_path = Path(f0_arg)
        if not f0_path.is_file():
            raise FileNotFoundError(f"F0 model not found: {f0_path}")
        f0_info = _inspect_rvc_onnx(f0_path)
        if f0_info is None or not f0_info["is_f0"]:
            raise ValueError(f"--f0-model is not a valid F0 RVC ONNX model: {f0_path}")

    if nof0_arg:
        nof0_path = Path(nof0_arg)
        if not nof0_path.is_file():
            raise FileNotFoundError(f"noF0 model not found: {nof0_path}")
        nof0_info = _inspect_rvc_onnx(nof0_path)
        if nof0_info is None or nof0_info["is_f0"]:
            raise ValueError(f"--nof0-model is not a valid noF0 RVC ONNX model: {nof0_path}")

    if f0_info is not None and nof0_info is not None:
        return f0_info, nof0_info

    model_dir = repo_root / "model_dir"
    if not model_dir.is_dir():
        return f0_info, nof0_info

    f0_candidates: list[dict[str, Any]] = []
    nof0_candidates: list[dict[str, Any]] = []
    for candidate in sorted(model_dir.rglob("*.onnx")):
        info = _inspect_rvc_onnx(candidate)
        if info is None:
            continue
        if info["is_f0"]:
            f0_candidates.append(info)
        else:
            nof0_candidates.append(info)

    if f0_info is None and f0_candidates:
        f0_candidates.sort(key=lambda item: (0 if item["emb_channels"] == 768 else 1, str(item["path"]).lower()))
        f0_info = f0_candidates[0]
    if nof0_info is None and nof0_candidates:
        nof0_candidates.sort(key=lambda item: (0 if item["emb_channels"] == 768 else 1, str(item["path"]).lower()))
        nof0_info = nof0_candidates[0]
    return f0_info, nof0_info


def _calculate_convert_size(chunk_sec: float, crossfade_sec: float, extra_frame_sec: float) -> int:
    new_frame_size = round(chunk_sec * IN_SAMPLE_RATE)
    crossfade_overlap_size = round(min(chunk_sec, crossfade_sec) * IN_SAMPLE_RATE)
    sola_search_frame_size = round(SOLA_SEARCH_FRAME_SEC * IN_SAMPLE_RATE)
    extra_frame_size = round(extra_frame_sec * IN_SAMPLE_RATE)
    convert_size = new_frame_size + crossfade_overlap_size + sola_search_frame_size + extra_frame_size
    hop_mod = convert_size % EMBEDDER_HOP_SAMPLES
    if hop_mod != 0:
        convert_size += EMBEDDER_HOP_SAMPLES - hop_mod
    return convert_size


def _linear_resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, round(samples.size * dst_sr / src_sr))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def _load_audio_16k(repo_root: Path, audio_arg: str | None) -> tuple[np.ndarray, str]:
    target = Path(audio_arg) if audio_arg else repo_root / "misc" / "context-study" / "audio" / "jvs003.wav"
    if target.is_file():
        try:
            with wave.open(str(target), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                src_sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
            if channels > 1:
                pcm = pcm.reshape(-1, channels).mean(axis=1)
            return _linear_resample(pcm, src_sr, IN_SAMPLE_RATE), str(target)
        except OSError, ValueError, wave.Error:
            try:
                import soundfile as sf  # type: ignore[import-untyped]

                data, src_sr = sf.read(str(target), dtype="float32", always_2d=False)
                if data.ndim > 1:
                    data = data.mean(axis=1)
                return _linear_resample(np.asarray(data, dtype=np.float32), int(src_sr), IN_SAMPLE_RATE), str(target)
            except Exception as exc:
                if audio_arg:
                    raise RuntimeError(f"Failed to load audio file {target}: {exc}") from exc

    # Deterministic multi-harmonic speech-like waveform (~4 seconds at 16 kHz).
    duration_sec = 4.0
    t = np.arange(int(IN_SAMPLE_RATE * duration_sec), dtype=np.float64) / IN_SAMPLE_RATE
    f0 = 190.0 + 45.0 * np.sin(2.0 * np.pi * 1.1 * t) + 15.0 * np.sin(2.0 * np.pi * 2.7 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / IN_SAMPLE_RATE
    sig = (
        0.50 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.14 * np.sin(3.0 * phase)
        + 0.08 * np.sin(4.0 * phase)
        + 0.04 * np.sin(5.0 * phase)
    )
    envelope = 0.65 + 0.35 * np.sin(2.0 * np.pi * 2.3 * t)
    audio = (0.18 * sig * envelope).astype(np.float32)
    return audio, "synthetic_multi_harmonic_4s"


def _build_windows(audio: np.ndarray, convert_size: int, hop_samples: int, count: int) -> list[np.ndarray]:
    if audio.size < convert_size:
        reps = (convert_size + audio.size - 1) // max(1, audio.size)
        audio = np.tile(audio, reps)
    max_start = audio.size - convert_size
    windows: list[np.ndarray] = []
    for idx in range(count):
        start = (idx * hop_samples) % (max_start + 1) if max_start > 0 else 0
        windows.append(np.ascontiguousarray(audio[start : start + convert_size], dtype=np.float32))
    return windows


class _NvmlClockProbe:
    """Zero-overhead live GPU clock / P-state sampler backed by NVML via ctypes."""

    _CLOCK_GRAPHICS = 0
    _CLOCK_MEM = 2

    def __init__(self, device_index: int = 0) -> None:
        self._nvml: Any | None = None
        self._handle: ctypes.c_void_p | None = None
        self._gfx = ctypes.c_uint()
        self._mem = ctypes.c_uint()
        self._pstate = ctypes.c_uint()
        self._power_mw = ctypes.c_uint()

        lib_names = ("nvml.dll",) if sys.platform == "win32" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
        for lib_name in lib_names:
            try:
                lib = ctypes.WinDLL(lib_name) if sys.platform == "win32" else ctypes.CDLL(lib_name)
                if lib.nvmlInit_v2() != 0:
                    continue
                handle = ctypes.c_void_p()
                if lib.nvmlDeviceGetHandleByIndex_v2(int(device_index), ctypes.byref(handle)) != 0:
                    lib.nvmlShutdown()
                    continue
                self._nvml = lib
                self._handle = handle
                break
            except AttributeError, OSError:
                continue

    @property
    def available(self) -> bool:
        return self._nvml is not None and self._handle is not None

    def sample(self) -> tuple[int, int, int, int] | None:
        if self._nvml is None or self._handle is None:
            return None
        try:
            rc_p = self._nvml.nvmlDeviceGetPerformanceState(self._handle, ctypes.byref(self._pstate))
            rc_g = self._nvml.nvmlDeviceGetClockInfo(self._handle, self._CLOCK_GRAPHICS, ctypes.byref(self._gfx))
            rc_m = self._nvml.nvmlDeviceGetClockInfo(self._handle, self._CLOCK_MEM, ctypes.byref(self._mem))
            if rc_p != 0 or rc_g != 0 or rc_m != 0:
                return None
            power_mw = 0
            try:
                if self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(self._power_mw)) == 0:
                    power_mw = int(self._power_mw.value)
            except AttributeError, OSError:
                power_mw = 0
            return (int(self._pstate.value), int(self._gfx.value), int(self._mem.value), power_mw)
        except AttributeError, OSError:
            return None

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except AttributeError, OSError:
                pass
            self._nvml = None
            self._handle = None


def _summarize_mhz_dist(values: list[int]) -> dict[str, int | float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "p10": round(float(np.percentile(arr, 10)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "max": int(arr.max()),
    }


def _summarize_clocks(
    pre_samples: list[tuple[int, int, int, int]],
    post_samples: list[tuple[int, int, int, int]],
) -> dict[str, Any] | None:
    if not pre_samples and not post_samples:
        return None
    summary: dict[str, Any] = {}
    if pre_samples:
        pre_counts = collections.Counter(f"P{s[0]}" for s in pre_samples)
        summary["pre_pstate_counts"] = dict(sorted(pre_counts.items()))
        summary["pre_gfx_mhz"] = _summarize_mhz_dist([s[1] for s in pre_samples])
        summary["pre_mem_mhz"] = _summarize_mhz_dist([s[2] for s in pre_samples])
    if post_samples:
        post_counts = collections.Counter(f"P{s[0]}" for s in post_samples)
        summary["post_pstate_counts"] = dict(sorted(post_counts.items()))
        summary["post_gfx_mhz"] = _summarize_mhz_dist([s[1] for s in post_samples])
        summary["post_mem_mhz"] = _summarize_mhz_dist([s[2] for s in post_samples])
        post_powers = [s[3] / 1000.0 for s in post_samples if s[3] > 0]
        if post_powers:
            summary["post_power_w_p50"] = round(float(np.percentile(post_powers, 50)), 2)
    return summary


def _wait_for_idle_p8(
    clock_probe: _NvmlClockProbe,
    max_wait_sec: float,
) -> tuple[float, dict[str, Any] | None]:
    t0 = time.perf_counter()
    consecutive = 0
    last: tuple[int, int, int, int] | None = None
    while True:
        last = clock_probe.sample()
        if last is not None and last[0] == 8:
            consecutive += 1
            if consecutive >= 4:
                break
        else:
            consecutive = 0
        if (time.perf_counter() - t0) >= max_wait_sec:
            break
        time.sleep(0.25)
    waited_s = round(time.perf_counter() - t0, 2)
    start_clk = {"pstate": f"P{last[0]}", "gfx_mhz": last[1], "mem_mhz": last[2]} if last is not None else None
    return waited_s, start_clk


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def _run_timed_loop(
    step_fn: Callable[[int], np.ndarray],
    *,
    warmup: int,
    iters: int,
    pace_sec: float,
    clock_probe: _NvmlClockProbe | None = None,
    wait_idle_sec: float = 0.0,
    record_clock_trace: bool = False,
) -> dict[str, Any]:
    idle_wait_s: float | None = None
    idle_start_clock: dict[str, Any] | None = None
    if wait_idle_sec > 0.0 and pace_sec > 0.0 and clock_probe is not None and clock_probe.available:
        idle_wait_s, idle_start_clock = _wait_for_idle_p8(clock_probe, wait_idle_sec)

    trace: list[list[Any]] = []
    want_trace = record_clock_trace and pace_sec > 0.0
    for i in range(warmup):
        if want_trace:
            time.sleep(pace_sec)
            pre_w = clock_probe.sample() if clock_probe is not None else None
            t0_w = time.perf_counter()
            step_fn(i)
            elapsed_w_ms = (time.perf_counter() - t0_w) * 1000.0
            post_w = clock_probe.sample() if clock_probe is not None else None
            if pre_w is not None and post_w is not None:
                trace.append(
                    [
                        i - warmup,
                        round(elapsed_w_ms, 3),
                        f"P{pre_w[0]}",
                        pre_w[1],
                        pre_w[2],
                        f"P{post_w[0]}",
                        post_w[1],
                        post_w[2],
                    ]
                )
        else:
            step_fn(i)

    totals_ms: list[float] = []
    pre_clocks: list[tuple[int, int, int, int]] = []
    post_clocks: list[tuple[int, int, int, int]] = []
    last_out: np.ndarray | None = None
    all_finite = True
    rms_values: list[float] = []

    for i in range(iters):
        if pace_sec > 0.0:
            time.sleep(pace_sec)
        pre = clock_probe.sample() if clock_probe is not None else None
        if pre is not None:
            pre_clocks.append(pre)
        t0 = time.perf_counter()
        out = step_fn(warmup + i)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        post = clock_probe.sample() if clock_probe is not None else None
        if post is not None:
            post_clocks.append(post)
        if want_trace and pre is not None and post is not None:
            trace.append([i, round(elapsed_ms, 3), f"P{pre[0]}", pre[1], pre[2], f"P{post[0]}", post[1], post[2]])
        totals_ms.append(elapsed_ms)
        last_out = out
        if not bool(np.all(np.isfinite(out))):
            all_finite = False
        rms_values.append(float(np.sqrt(np.mean(np.square(out, dtype=np.float64)))))

    result: dict[str, Any] = {
        **_summarize_ms(totals_ms),
        "all_finite": all_finite,
        "rms_mean": round(float(np.mean(rms_values)), 6) if rms_values else 0.0,
        "out_samples": int(last_out.shape[0]) if last_out is not None else 0,
    }
    clocks = _summarize_clocks(pre_clocks, post_clocks)
    if clocks is not None:
        result["clocks"] = clocks
    if idle_wait_s is not None:
        result["idle_wait_s"] = idle_wait_s
        result["idle_start_clock"] = idle_start_clock
    if trace:
        result["trace"] = trace
    return result


def _bench_boost_fused(
    *,
    device: Any,
    embedder_path: Path,
    embedder_output_name: str,
    emb_channels: int,
    pitch_path: Path | None,
    pitch_type: str | None,
    rvc_info: dict[str, Any],
    is_f0: bool,
    convert_size: int,
    hop_frames: int,
    extra_sec: float,
    trim_plan: Any,
    windows: list[np.ndarray],
    chunk_sec: float,
    warmup: int,
    iters: int,
    paced_warmup: int,
    paced_iters: int,
    cache_dir: Path,
    clock_probe: _NvmlClockProbe | None = None,
    wait_idle_sec: float = 0.0,
    record_clock_trace: bool = False,
) -> dict[str, Any]:
    import vcclient.device.rvc_boost as boost_mod

    orig_cache = boost_mod.BoostOnnxCacheDir
    boost_mod.BoostOnnxCacheDir = cache_dir
    try:
        t0 = time.perf_counter()
        runner = boost_mod.try_build_boost_fused_runner(
            device=device,
            embedder_path=embedder_path,
            embedder_output_name=embedder_output_name,
            emb_channels=emb_channels,
            pitch_path=pitch_path,
            pitch_estimator_type=pitch_type,
            rvc_path=rvc_info["path"],
            is_f0=is_f0,
            convert_size=convert_size,
            hop_frames=hop_frames,
            extra_frame_sec=extra_sec,
            sample_rate=rvc_info["sample_rate"],
            trim_plan=trim_plan,
            formant_shift=0.0,
        )
        cold_init_s = time.perf_counter() - t0
    finally:
        boost_mod.BoostOnnxCacheDir = orig_cache

    if runner is None:
        raise RuntimeError(f"try_build_boost_fused_runner returned None on {device.provider} for {rvc_info['path']}")

    fused_mb = runner.cache_path.stat().st_size / (1024 * 1024)
    providers = list(runner.onnx_session.get_providers())
    cuda_graph_enabled = bool(runner.cuda_graph_enabled)
    fixed_gpu_iobinding = bool(runner._fixed_gpu_iobinding)
    cudart_d2h = runner._cuda_memcpy_d2h is not None
    cudart_d2d = runner._cuda_memcpy_d2d is not None if (fixed_gpu_iobinding and is_f0) else None

    def _step(idx: int) -> np.ndarray:
        return runner.run(windows[idx % len(windows)], 0)

    runner.reset_buffers()
    unpaced = _run_timed_loop(_step, warmup=warmup, iters=iters, pace_sec=0.0, clock_probe=clock_probe)
    runner.reset_buffers()
    paced = _run_timed_loop(
        _step,
        warmup=paced_warmup,
        iters=paced_iters,
        pace_sec=chunk_sec,
        clock_probe=clock_probe,
        wait_idle_sec=wait_idle_sec,
        record_clock_trace=record_clock_trace,
    )

    pitchf_nonzero_ratio: float | None = None
    if is_f0 and runner.pitchf_buffer is not None:
        pitchf_nonzero_ratio = round(float(np.mean(runner.pitchf_buffer > 0.0)), 4)

    return {
        "providers": providers,
        "cuda_graph_enabled": cuda_graph_enabled,
        "fixed_gpu_iobinding": fixed_gpu_iobinding,
        "cudart_d2h": cudart_d2h,
        "cudart_d2d": cudart_d2d,
        "fused_mb": round(fused_mb, 2),
        "cold_init_s": round(cold_init_s, 3),
        "pitchf_nonzero_ratio": pitchf_nonzero_ratio,
        "unpaced": unpaced,
        "paced": paced,
    }


def _bench_trt_standard(
    *,
    trt_dev: Any,
    rvc_info: dict[str, Any],
    is_f0: bool,
    pitch_type: str | None,
    audio_chunks: list[np.ndarray],
    chunk_sec: float,
    extra_sec: float,
    crossfade_sec: float,
    warmup: int,
    iters: int,
    paced_warmup: int,
    paced_iters: int,
    clock_probe: _NvmlClockProbe | None = None,
    wait_idle_sec: float = 0.0,
    record_clock_trace: bool = False,
) -> dict[str, Any]:
    from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
    from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
    from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline

    eff_pitch = pitch_type if pitch_type is not None else "rmvpe"
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="bench_std",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC" if is_f0 else "onnxRVCNono",
        model_file=rvc_info["path"],
        is_f0=is_f0,
        sample_rate=rvc_info["sample_rate"],
        emb_channels=int(rvc_info["emb_channels"]),
        chunk_sec=chunk_sec,
        pitch_estimator=eff_pitch,  # type: ignore[arg-type]
        index_ratio=0.0,
        formant_shift=0.0,
    )
    snap = SessionSnapshot(
        model_id="bench_std",
        chunk_sec=chunk_sec,
        extra_frame_sec=extra_sec,
        boost_mode=False,
        noise_gate=-100.0,
        pitch_shift=0,
        index_ratio=0.0,
        formant_shift=0.0,
        pitch_estimator=eff_pitch,  # type: ignore[arg-type]
    )
    t0 = time.perf_counter()
    pipe = RVCPipeline(slot, device=trt_dev, extra_frame_sec=extra_sec, snapshot_getter=lambda: snap)
    init_s = time.perf_counter() - t0

    def _step(idx: int) -> np.ndarray:
        return pipe.run(audio_chunks[idx % len(audio_chunks)], real_crossfade_sec=crossfade_sec)

    pipe.reset_buffers()
    unpaced = _run_timed_loop(_step, warmup=warmup, iters=iters, pace_sec=0.0, clock_probe=clock_probe)
    pipe.reset_buffers()
    paced = _run_timed_loop(
        _step,
        warmup=paced_warmup,
        iters=paced_iters,
        pace_sec=chunk_sec,
        clock_probe=clock_probe,
        wait_idle_sec=wait_idle_sec,
        record_clock_trace=record_clock_trace,
    )
    return {
        "init_s": round(init_s, 3),
        "unpaced": unpaced,
        "paced": paced,
    }


def _fmt_clock(block: dict[str, Any]) -> str:
    clocks = block.get("clocks")
    if not clocks:
        return "—"
    gfx = clocks.get("post_gfx_mhz")
    mem = clocks.get("post_mem_mhz")
    counts = clocks.get("post_pstate_counts") or {}
    if not gfx or not mem:
        return "—"
    pst = ",".join(f"{k}:{v}" for k, v in counts.items())
    return f"{pst} {gfx['p50']:.0f}({gfx['min']}-{gfx['max']})/{mem['p50']:.0f}({mem['min']}-{mem['max']})"


def _print_summary_table(results: dict[str, Any]) -> None:
    has_cuda = any(isinstance(entry, dict) and "cuda_boost" in entry for entry in results.values())
    has_std = any(isinstance(entry, dict) and "trt_rtx_standard" in entry for entry in results.values())
    headers = ["Scenario", "TRT-RTX Boost u", "TRT-RTX Boost p"]
    if has_cuda:
        headers.extend(["CUDA Boost u", "CUDA Boost p"])
    if has_std:
        headers.extend(["TRT-RTX Std u", "TRT-RTX Std p"])
    headers.append("Clocks (post paced `MHz`)")
    print("\n| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] + ["---:"] * (len(headers) - 2) + ["---"]) + " |")
    for name, entry in results.items():
        if entry.get("skipped"):
            cols = [f"`{name}`", f"SKIPPED ({entry['reason']})"] + ["—"] * (len(headers) - 2)
            print("| " + " | ".join(cols) + " |")
            continue
        r_trt = entry["trt_rtx_boost"]
        cols = [
            f"`{name}`",
            f"{r_trt['unpaced']['p50_ms']:.2f} / {r_trt['unpaced']['p95_ms']:.2f}",
            f"{r_trt['paced']['p50_ms']:.2f} / {r_trt['paced']['p95_ms']:.2f}",
        ]
        clocks = [f"TRT:{_fmt_clock(r_trt['paced'])}"]
        if has_cuda:
            r_cu = entry.get("cuda_boost")
            if r_cu:
                cols.extend(
                    [
                        f"{r_cu['unpaced']['p50_ms']:.2f} / {r_cu['unpaced']['p95_ms']:.2f}",
                        f"{r_cu['paced']['p50_ms']:.2f} / {r_cu['paced']['p95_ms']:.2f}",
                    ]
                )
                clocks.append(f"CUDA:{_fmt_clock(r_cu['paced'])}")
            else:
                cols.extend(["—", "—"])
        if has_std:
            r_std = entry.get("trt_rtx_standard")
            if r_std:
                cols.extend(
                    [
                        f"{r_std['unpaced']['p50_ms']:.2f} / {r_std['unpaced']['p95_ms']:.2f}",
                        f"{r_std['paced']['p50_ms']:.2f} / {r_std['paced']['p95_ms']:.2f}",
                    ]
                )
            else:
                cols.extend(["—", "—"])
        cols.append(" / ".join(clocks))
        print("| " + " | ".join(cols) + " |")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark unified Boost Mode on TensorRT-RTX vs CUDA.")
    parser.add_argument("--f0-model", default=None, help="Path to an F0 RVC .onnx model.")
    parser.add_argument("--nof0-model", default=None, help="Path to a noF0 RVC .onnx model.")
    parser.add_argument("--contentvec", default=None, help="Path to contentvec-f.onnx.")
    parser.add_argument("--rmvpe", default=None, help="Path to rmvpe_20231006.onnx.")
    parser.add_argument("--fcpe", default=None, help="Path to fcpe.onnx.")
    parser.add_argument("--audio", default=None, help="Path to input WAV audio (defaults to jvs003.wav or synthetic).")
    parser.add_argument("--chunk-sec", type=float, default=0.08, help="Chunk duration in seconds (default: 0.08).")
    parser.add_argument(
        "--extra-sec", type=float, default=0.40, help="Extra context duration in seconds (default: 0.40)."
    )
    parser.add_argument(
        "--crossfade-sec", type=float, default=0.03, help="Crossfade duration in seconds (default: 0.03)."
    )
    parser.add_argument(
        "--scenarios",
        default=",".join(SUPPORTED_SCENARIOS),
        help="Comma-separated scenarios from: f0_rmvpe,f0_fcpe,nof0.",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Unpaced warmup iterations (default: 10).")
    parser.add_argument("--iters", type=int, default=60, help="Unpaced timed iterations (default: 60).")
    parser.add_argument("--paced-warmup", type=int, default=5, help="Paced warmup iterations (default: 5).")
    parser.add_argument("--paced-iters", type=int, default=40, help="Paced timed iterations (default: 40).")
    parser.add_argument("--quick", action="store_true", help="Use reduced iteration counts (5/20 unpaced, 3/15 paced).")
    parser.add_argument("--device-index", type=int, default=0, help="TensorRT-RTX device index (default: 0).")
    parser.add_argument(
        "--include-cuda-boost",
        action="store_true",
        help="Also benchmark CUDA EP Boost Mode (monolithic FP16 fused + CUDA Graph).",
    )
    parser.add_argument(
        "--include-trt-standard",
        action="store_true",
        help="Also benchmark 3-session TensorRT-RTX Standard Mode via RVCPipeline.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Persistent cache directory to reuse compiled engines across runs (e.g., clock sweeps).",
    )
    parser.add_argument(
        "--wait-idle-sec",
        type=float,
        default=0.0,
        help="Wait up to this many seconds for GPU P8 idle before each paced run (default: 0).",
    )
    parser.add_argument(
        "--record-clock-trace",
        action="store_true",
        help="Record per-chunk pre/post GPU/VRAM clock and P-state trace during paced runs.",
    )
    parser.add_argument("--output", default=None, help="Output JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    repo_root = _find_repo_root()
    _ensure_backend_importable(repo_root)

    scenarios = [s.strip().lower() for s in args.scenarios.split(",") if s.strip()]
    invalid = [s for s in scenarios if s not in SUPPORTED_SCENARIOS]
    if invalid:
        raise ValueError(f"Unknown scenario(s): {invalid}. Supported: {SUPPORTED_SCENARIOS}")

    warmup, iters = (5, 20) if args.quick else (args.warmup, args.iters)
    paced_warmup, paced_iters = (3, 15) if args.quick else (args.paced_warmup, args.paced_iters)

    import onnxruntime as ort

    import vcclient.device.providers.tensorrt_rtx as trt_mod
    from vcclient.device import reload_device_catalog
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan

    catalog = reload_device_catalog()
    trt_devices = [d for d in catalog if d.provider == "tensorrt_rtx"]
    if not trt_devices:
        print("ERROR: NvTensorRTRTXExecutionProvider is not available in this environment.", file=sys.stderr)
        sys.exit(1)
    trt_dev = next((d for d in trt_devices if d.device_index == args.device_index), trt_devices[0])
    cuda_dev: Any | None = None
    if args.include_cuda_boost:
        cuda_devices = [d for d in catalog if d.provider == "cuda"]
        if not cuda_devices:
            print("ERROR: CUDAExecutionProvider is not available for --include-cuda-boost.", file=sys.stderr)
            sys.exit(1)
        cuda_dev = next((d for d in cuda_devices if d.device_index == trt_dev.device_index), cuda_devices[0])

    contentvec_path = (
        Path(args.contentvec) if args.contentvec else repo_root / "modules" / "contentvec" / "contentvec-f.onnx"
    )
    rmvpe_path = Path(args.rmvpe) if args.rmvpe else repo_root / "modules" / "rmvpe" / "rmvpe_20231006.onnx"
    fcpe_path = Path(args.fcpe) if args.fcpe else repo_root / "modules" / "fcpe" / "fcpe.onnx"
    if not contentvec_path.is_file():
        raise FileNotFoundError(f"ContentVec model not found: {contentvec_path}")

    f0_info, nof0_info = _discover_rvc_models(repo_root, args.f0_model, args.nof0_model)
    convert_size = _calculate_convert_size(args.chunk_sec, args.crossfade_sec, args.extra_sec)
    hop_samples = round(args.chunk_sec * IN_SAMPLE_RATE)
    hop_frames = max(0, round(hop_samples / EMBEDDER_HOP_SAMPLES))
    trim_plan = calculate_rvc_trim_plan(args.chunk_sec, args.extra_sec, max_formant_shift=0.0)

    audio, audio_source = _load_audio_16k(repo_root, args.audio)
    max_iters = max(warmup + iters, paced_warmup + paced_iters, 16)
    windows = _build_windows(audio, convert_size, hop_samples, max_iters)
    audio_chunks = _build_windows(audio, hop_samples, hop_samples, max_iters)
    nvidia_smi = _query_nvidia_smi(trt_dev.device_index)

    env_info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "onnxruntime_ep_nv_tensorrt_rtx": _get_trt_rtx_ep_version(),
        "device_name": trt_dev.name,
        "device_index": trt_dev.device_index,
        "adapter_ram": trt_dev.adapter_ram,
        "device_metadata": trt_dev.metadata,
        "nvidia_smi": nvidia_smi,
    }
    print("ENV:", json.dumps(env_info, ensure_ascii=False), flush=True)
    print(
        f"CONFIG: chunk={args.chunk_sec}s, extra={args.extra_sec}s, crossfade={args.crossfade_sec}s, "
        f"convert_size={convert_size}, hop_frames={hop_frames}, trim=(enc={trim_plan.enc_frames}, "
        f"flow={trim_plan.flow_frames}, dec={trim_plan.dec_frames}), audio={audio_source}, "
        f"warmup/iters={warmup}/{iters}, paced={paced_warmup}/{paced_iters}",
        flush=True,
    )

    orig_trt_cache = trt_mod.TensorrtRtxCacheDir
    results: dict[str, Any] = {}
    clock_probe = _NvmlClockProbe(trt_dev.device_index)
    nvml_available = bool(clock_probe.available)

    if args.cache_dir is not None:
        base_dir = Path(args.cache_dir).resolve()
        base_dir.mkdir(parents=True, exist_ok=True)
        cache_ctx: contextlib.AbstractContextManager[str] = contextlib.nullcontext(str(base_dir))
    else:
        cache_ctx = tempfile.TemporaryDirectory(prefix="vcclient_trt_rtx_bench_")

    with cache_ctx as td:
        td_path = Path(td)
        trt_mod.TensorrtRtxCacheDir = td_path / "trt_rtx_cache"
        try:
            for scenario in scenarios:
                print(f"\n=== Scenario: {scenario} ===", flush=True)
                if scenario in ("f0_rmvpe", "f0_fcpe"):
                    if f0_info is None:
                        results[scenario] = {"skipped": True, "reason": "no F0 RVC model found"}
                        print("  skipped: no F0 RVC model found", flush=True)
                        continue
                    rvc_info = f0_info
                    is_f0 = True
                    if scenario == "f0_rmvpe":
                        if not rmvpe_path.is_file():
                            results[scenario] = {"skipped": True, "reason": f"missing {rmvpe_path}"}
                            print(f"  skipped: missing {rmvpe_path}", flush=True)
                            continue
                        pitch_type: str | None = "rmvpe"
                        pitch_path: Path | None = rmvpe_path
                    else:
                        if not fcpe_path.is_file():
                            results[scenario] = {"skipped": True, "reason": f"missing {fcpe_path}"}
                            print(f"  skipped: missing {fcpe_path}", flush=True)
                            continue
                        pitch_type = "fcpe"
                        pitch_path = fcpe_path
                else:
                    if nof0_info is None:
                        results[scenario] = {"skipped": True, "reason": "no noF0 RVC model found"}
                        print("  skipped: no noF0 RVC model found", flush=True)
                        continue
                    rvc_info = nof0_info
                    is_f0 = False
                    pitch_type = None
                    pitch_path = None

                emb_channels = int(rvc_info["emb_channels"])
                emb_out_name = "units9" if emb_channels == 256 else "unit12"

                print(f"  running TRT-RTX Boost (fused FP16) on {rvc_info['path'].name}...", flush=True)
                res_trt = _bench_boost_fused(
                    device=trt_dev,
                    embedder_path=contentvec_path,
                    embedder_output_name=emb_out_name,
                    emb_channels=emb_channels,
                    pitch_path=pitch_path,
                    pitch_type=pitch_type,
                    rvc_info=rvc_info,
                    is_f0=is_f0,
                    convert_size=convert_size,
                    hop_frames=hop_frames,
                    extra_sec=args.extra_sec,
                    trim_plan=trim_plan,
                    windows=windows,
                    chunk_sec=args.chunk_sec,
                    warmup=warmup,
                    iters=iters,
                    paced_warmup=paced_warmup,
                    paced_iters=paced_iters,
                    cache_dir=td_path / "trt_rtx_boost_cache" / scenario,
                    clock_probe=clock_probe,
                    wait_idle_sec=args.wait_idle_sec,
                    record_clock_trace=args.record_clock_trace,
                )
                gc.collect()
                print(
                    f"    TRT-RTX Boost: unpaced={res_trt['unpaced']['p50_ms']:.2f}/{res_trt['unpaced']['p95_ms']:.2f} ms, "
                    f"paced={res_trt['paced']['p50_ms']:.2f}/{res_trt['paced']['p95_ms']:.2f} ms, "
                    f"fused={res_trt['fused_mb']:.1f}MB init={res_trt['cold_init_s']:.1f}s "
                    f"clocks={_fmt_clock(res_trt['paced'])}",
                    flush=True,
                )

                entry_data: dict[str, Any] = {
                    "skipped": False,
                    "rvc_model": rvc_info["path"].name,
                    "emb_channels": emb_channels,
                    "sample_rate": rvc_info["sample_rate"],
                    "trt_rtx_boost": res_trt,
                }

                if args.include_cuda_boost and cuda_dev is not None:
                    print(f"  running CUDA Boost (fused+CG+FP16) on {rvc_info['path'].name}...", flush=True)
                    res_cuda = _bench_boost_fused(
                        device=cuda_dev,
                        embedder_path=contentvec_path,
                        embedder_output_name=emb_out_name,
                        emb_channels=emb_channels,
                        pitch_path=pitch_path,
                        pitch_type=pitch_type,
                        rvc_info=rvc_info,
                        is_f0=is_f0,
                        convert_size=convert_size,
                        hop_frames=hop_frames,
                        extra_sec=args.extra_sec,
                        trim_plan=trim_plan,
                        windows=windows,
                        chunk_sec=args.chunk_sec,
                        warmup=warmup,
                        iters=iters,
                        paced_warmup=paced_warmup,
                        paced_iters=paced_iters,
                        cache_dir=td_path / "cuda_boost_cache" / scenario,
                        clock_probe=clock_probe,
                        wait_idle_sec=args.wait_idle_sec,
                        record_clock_trace=args.record_clock_trace,
                    )
                    gc.collect()
                    print(
                        f"    CUDA Boost:    unpaced={res_cuda['unpaced']['p50_ms']:.2f}/{res_cuda['unpaced']['p95_ms']:.2f} ms, "
                        f"paced={res_cuda['paced']['p50_ms']:.2f}/{res_cuda['paced']['p95_ms']:.2f} ms, "
                        f"fused={res_cuda['fused_mb']:.1f}MB init={res_cuda['cold_init_s']:.1f}s "
                        f"clocks={_fmt_clock(res_cuda['paced'])}",
                        flush=True,
                    )
                    entry_data["cuda_boost"] = res_cuda

                if args.include_trt_standard:
                    print(f"  running TRT-RTX Standard (3-session) on {rvc_info['path'].name}...", flush=True)
                    res_std = _bench_trt_standard(
                        trt_dev=trt_dev,
                        rvc_info=rvc_info,
                        is_f0=is_f0,
                        pitch_type=pitch_type,
                        audio_chunks=audio_chunks,
                        chunk_sec=args.chunk_sec,
                        extra_sec=args.extra_sec,
                        crossfade_sec=args.crossfade_sec,
                        warmup=warmup,
                        iters=iters,
                        paced_warmup=paced_warmup,
                        paced_iters=paced_iters,
                        clock_probe=clock_probe,
                        wait_idle_sec=args.wait_idle_sec,
                        record_clock_trace=args.record_clock_trace,
                    )
                    gc.collect()
                    print(
                        f"    TRT-RTX Std:   unpaced={res_std['unpaced']['p50_ms']:.2f}/{res_std['unpaced']['p95_ms']:.2f} ms, "
                        f"paced={res_std['paced']['p50_ms']:.2f}/{res_std['paced']['p95_ms']:.2f} ms, "
                        f"init={res_std['init_s']:.1f}s",
                        flush=True,
                    )
                    entry_data["trt_rtx_standard"] = res_std

                results[scenario] = entry_data
        finally:
            clock_probe.close()
            trt_mod.TensorrtRtxCacheDir = orig_trt_cache

    _print_summary_table(results)

    gpu_label = nvidia_smi["name"] if (nvidia_smi and "name" in nvidia_smi) else trt_dev.name
    out_path = (
        Path(args.output) if args.output else repo_root / "misc" / f"trt-rtx-boost-bench-{_slugify(gpu_label)}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "env": env_info,
        "config": {
            "chunk_sec": args.chunk_sec,
            "extra_sec": args.extra_sec,
            "crossfade_sec": args.crossfade_sec,
            "convert_size": convert_size,
            "hop_frames": hop_frames,
            "trim_plan": {
                "enc_frames": trim_plan.enc_frames,
                "flow_frames": trim_plan.flow_frames,
                "dec_frames": trim_plan.dec_frames,
            },
            "audio_source": audio_source,
            "warmup": warmup,
            "iters": iters,
            "paced_warmup": paced_warmup,
            "paced_iters": paced_iters,
            "include_cuda_boost": bool(args.include_cuda_boost),
            "include_trt_standard": bool(args.include_trt_standard),
            "cache_dir": args.cache_dir,
            "wait_idle_sec": args.wait_idle_sec,
            "record_clock_trace": bool(args.record_clock_trace),
            "nvml_available": nvml_available,
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
