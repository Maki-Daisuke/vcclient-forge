"""Benchmark TensorRT-RTX Boost Mode Candidate 1A (gpu_chain) vs 1B (monolithic FP16 fused).

Compares the two TensorRT-RTX Boost execution paths on the same NVIDIA RTX GPU:
  - 1A (`gpu_chain`): 3 shared sessions (FP16 ContentVec, static RMVPE / FCPE, FP16 rvc2x)
    with pre-bound CUDA OrtValues and cudart D2H copy (current production path).
  - 1B (`monolithic_fp16_fixed_d2d`): 1 monolithic FP16 fused session with fixed CUDA OrtValue
    addresses and a small cudaMemcpyDeviceToDevice copy (`next_pitchf -> prev_pitchf`) on F0 models.

Usage:
    uv run --project backend python misc/benchmark_trt_rtx_boost.py
    uv run --project backend python misc/benchmark_trt_rtx_boost.py --quick
    uv run --project backend python misc/benchmark_trt_rtx_boost.py --include-pingpong-check
    uv run --project backend python misc/benchmark_trt_rtx_boost.py --f0-model path/to/f0.onnx --nof0-model path/to/nof0.onnx
"""

from __future__ import annotations

import argparse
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
CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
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
        # Prefer 768-ch v2 models when available.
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


def _get_cudart_memcpy_d2d() -> Callable[[int, int, int], None] | None:
    from vcclient.device.providers.cuda import _iter_cudart_candidates, setup_cuda_runtime

    setup_cuda_runtime()
    for candidate in _iter_cudart_candidates():
        try:
            lib = ctypes.CDLL(candidate)
            func = lib.cudaMemcpy
            func.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            func.restype = ctypes.c_int

            def _memcpy_d2d(dst_ptr: int, src_ptr: int, nbytes: int, _func: Any = func) -> None:
                rc = int(_func(dst_ptr, src_ptr, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE))
                if rc != 0:
                    raise RuntimeError(f"cudaMemcpy(DeviceToDevice) failed with cudaError_t={rc}")

            return _memcpy_d2d
        except OSError, AttributeError:
            continue
    return None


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
    step_fn: Callable[[int], tuple[np.ndarray, dict[str, float] | None]],
    *,
    warmup: int,
    iters: int,
    pace_sec: float,
) -> dict[str, Any]:
    for i in range(warmup):
        step_fn(i)

    totals_ms: list[float] = []
    stage_buckets: dict[str, list[float]] = {}
    last_out: np.ndarray | None = None
    all_finite = True
    rms_values: list[float] = []

    for i in range(iters):
        if pace_sec > 0.0:
            time.sleep(pace_sec)
        t0 = time.perf_counter()
        out, stages = step_fn(warmup + i)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        totals_ms.append(elapsed_ms)
        if stages is not None:
            for key, val in stages.items():
                stage_buckets.setdefault(key, []).append(val)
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
    if stage_buckets:
        result["stages_p50_ms"] = {key: round(float(np.percentile(vals, 50)), 3) for key, vals in stage_buckets.items()}
    return result


def _bench_1a_gpu_chain(
    *,
    trt_dev: Any,
    embedder_path: Path,
    embedder_output_name: str,
    emb_channels: int,
    embedder_session: Any,
    pitch_estimator: Any | None,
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
) -> dict[str, Any]:
    from vcclient.device.rvc_boost import try_build_boost_gpu_chain_runner
    from vcclient.voice_changer.voice_change_manager.pitch_estimator.pitch_estimator import quantize_f0_mel_inplace

    t0 = time.perf_counter()
    runner = try_build_boost_gpu_chain_runner(
        device=trt_dev,
        embedder_session=embedder_session,
        embedder_path=embedder_path,
        embedder_output_name=embedder_output_name,
        emb_channels=emb_channels,
        rvc_path=rvc_info["path"],
        is_f0=is_f0,
        convert_size=convert_size,
        sample_rate=rvc_info["sample_rate"],
        trim_plan=trim_plan,
        formant_shift=0.0,
    )
    rvc2x_cold_s = time.perf_counter() - t0
    if runner is None:
        raise RuntimeError(f"try_build_boost_gpu_chain_runner returned None for {rvc_info['path'].name}")

    rvc2x_mb = runner.cache_path.stat().st_size / (1024 * 1024)
    rvc2x_cache_path = runner.cache_path
    rvc2x_providers = list(runner.onnx_session.get_providers())
    cudart_d2h = runner._cuda_memcpy_d2h is not None

    # Measure warm reload of rvc2x from TensorRT-RTX runtime cache.
    upsample_rate = rvc_info["sample_rate"] // 100 if rvc_info["sample_rate"] > 0 else 400
    del runner
    gc.collect()
    t1 = time.perf_counter()
    warm_sess, _, _ = trt_dev.create_session(
        rvc2x_cache_path,
        patch_type="rvc_boost_2x",
        target_frames=trim_plan.enc_frames,
        upsample_rate=upsample_rate,
        trim_plan=trim_plan,
    )
    rvc2x_warm_s = time.perf_counter() - t1
    del warm_sess
    gc.collect()

    # Rebuild active runner (hits warm runtime cache) for timing.
    active_runner = try_build_boost_gpu_chain_runner(
        device=trt_dev,
        embedder_session=embedder_session,
        embedder_path=embedder_path,
        embedder_output_name=embedder_output_name,
        emb_channels=emb_channels,
        rvc_path=rvc_info["path"],
        is_f0=is_f0,
        convert_size=convert_size,
        sample_rate=rvc_info["sample_rate"],
        trim_plan=trim_plan,
        formant_shift=0.0,
    )
    if active_runner is None:
        raise RuntimeError("Failed to recreate 1A runner after warm reload probe.")

    up_frames = active_runner.up_frames
    enc_frames = active_runner.enc_frames
    pf_bufs = (np.zeros((1, up_frames), dtype=np.float32), np.zeros((1, up_frames), dtype=np.float32))
    pf_slot = [0]
    shifted_buf = np.empty((1, up_frames), dtype=np.float32)
    coarse_buf = np.empty((1, up_frames), dtype=np.int64)
    mel_scratch = np.empty((1, up_frames), dtype=np.float64)
    aligned_pitch = np.empty((1, enc_frames), dtype=np.float32)
    aligned_coarse = np.empty((1, enc_frames), dtype=np.int64)

    def _reset() -> None:
        pf_bufs[0].fill(0.0)
        pf_bufs[1].fill(0.0)
        pf_slot[0] = 0
        active_runner.reset_buffers()

    def _step(idx: int) -> tuple[np.ndarray, dict[str, float]]:
        win = windows[idx % len(windows)]
        t_a = time.perf_counter()
        active_runner.run_embedder_to_gpu(win)
        t_b = time.perf_counter()

        stages: dict[str, float] = {"emb": (t_b - t_a) * 1000.0}
        if is_f0:
            assert pitch_estimator is not None
            raw_f0_tail = pitch_estimator.estimate_raw(win, IN_SAMPLE_RATE, EMBEDDER_HOP_SAMPLES, extra_sec)
            if hop_frames > 0:
                if hop_frames >= up_frames:
                    pf_bufs[pf_slot[0]].fill(0.0)
                else:
                    src = pf_bufs[pf_slot[0]]
                    nxt = pf_slot[0] ^ 1
                    dst = pf_bufs[nxt]
                    keep = up_frames - hop_frames
                    np.copyto(dst[0, :keep], src[0, hop_frames:])
                    dst[0, keep:].fill(0.0)
                    pf_slot[0] = nxt
            cur_pf = pf_bufs[pf_slot[0]]
            copy_len = min(up_frames, raw_f0_tail.shape[0])
            if copy_len > 0:
                np.copyto(cur_pf[0, up_frames - copy_len :], raw_f0_tail[raw_f0_tail.shape[0] - copy_len :])
            np.copyto(shifted_buf, cur_pf)
            quantize_f0_mel_inplace(shifted_buf, mel_scratch, coarse_buf)
            if up_frames == enc_frames:
                pc_in, pf_in = coarse_buf, shifted_buf
            elif up_frames > enc_frames:
                start = up_frames - enc_frames
                pc_in, pf_in = coarse_buf[:, start:], shifted_buf[:, start:]
            else:
                pad = enc_frames - up_frames
                aligned_pitch[0, :pad] = shifted_buf[0, 0]
                np.copyto(aligned_pitch[0, pad:], shifted_buf[0])
                aligned_coarse[0, :pad] = coarse_buf[0, 0]
                np.copyto(aligned_coarse[0, pad:], coarse_buf[0])
                pc_in, pf_in = aligned_coarse, aligned_pitch
            t_c = time.perf_counter()
            stages["f0"] = (t_c - t_b) * 1000.0
            out = active_runner.run_rvc(pc_in, pf_in)
            t_d = time.perf_counter()
            stages["rvc2x"] = (t_d - t_c) * 1000.0
        else:
            out = active_runner.run_rvc(None, None)
            t_d = time.perf_counter()
            stages["rvc2x"] = (t_d - t_b) * 1000.0
        return out, stages

    _reset()
    unpaced = _run_timed_loop(_step, warmup=warmup, iters=iters, pace_sec=0.0)
    _reset()
    paced = _run_timed_loop(_step, warmup=paced_warmup, iters=paced_iters, pace_sec=chunk_sec)

    return {
        "providers": rvc2x_providers,
        "cudart_d2h": cudart_d2h,
        "rvc2x_mb": round(rvc2x_mb, 2),
        "rvc2x_cold_s": round(rvc2x_cold_s, 3),
        "rvc2x_warm_s": round(rvc2x_warm_s, 3),
        "unpaced": unpaced,
        "paced": paced,
    }


def _bench_1b_monolithic(
    *,
    trt_dev: Any,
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
    temp_dir: Path,
    scenario_name: str,
    include_pingpong_check: bool,
) -> dict[str, Any]:
    import onnxruntime as ort

    from vcclient.device.providers.cuda import get_cudart_memcpy_d2h
    from vcclient.device.providers.tensorrt_rtx import configure_tensorrt_rtx_session_options
    from vcclient.device.rvc_boost import _build_boost_fused_file

    fused_path = temp_dir / f"fused_{scenario_name}.onnx"
    t_build0 = time.perf_counter()
    up_frames, out_samples = _build_boost_fused_file(
        fused_path,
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
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=False,
        apply_fp16_patch=True,
    )
    build_onnx_s = time.perf_counter() - t_build0
    fused_mb = fused_path.stat().st_size / (1024 * 1024)

    def _open_session() -> Any:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        configure_tensorrt_rtx_session_options(so, device=trt_dev, patch_type="rvc_boost_fused")
        return ort.InferenceSession(str(fused_path), sess_options=so)

    t_cold0 = time.perf_counter()
    sess = _open_session()
    cold_session_s = time.perf_counter() - t_cold0
    providers = list(sess.get_providers())
    del sess
    gc.collect()

    t_warm0 = time.perf_counter()
    active_sess = _open_session()
    warm_session_s = time.perf_counter() - t_warm0

    cuda_d2h = get_cudart_memcpy_d2h()
    cuda_d2d = _get_cudart_memcpy_d2d()
    dev_idx = int(trt_dev.device_index)

    p_len_arr = np.array([trim_plan.enc_frames], dtype=np.int64)
    p_scale_arr = np.array([1.0], dtype=np.float32)
    host_out = np.empty((out_samples,), dtype=np.float32)

    g_aud = ort.OrtValue.ortvalue_from_shape_and_type([1, convert_size], np.float32, "cuda", dev_idx)
    g_plen = ort.OrtValue.ortvalue_from_numpy(p_len_arr, "cuda", dev_idx)
    g_out = ort.OrtValue.ortvalue_from_shape_and_type([out_samples], np.float32, "cuda", dev_idx)

    io_fixed = active_sess.io_binding()
    io_fixed.bind_ortvalue_input("audio", g_aud)
    io_fixed.bind_ortvalue_input("p_len", g_plen)
    io_fixed.bind_ortvalue_output("audio_out", g_out)

    g_pscale = None
    g_pf_prev = None
    g_pf_next = None
    pf_nbytes = up_frames * 4
    if is_f0:
        g_pscale = ort.OrtValue.ortvalue_from_numpy(p_scale_arr, "cuda", dev_idx)
        g_pf_prev = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, up_frames), dtype=np.float32), "cuda", dev_idx)
        g_pf_next = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, up_frames), dtype=np.float32), "cuda", dev_idx)
        io_fixed.bind_ortvalue_input("pitch_scale", g_pscale)
        io_fixed.bind_ortvalue_input("prev_pitchf", g_pf_prev)
        io_fixed.bind_ortvalue_output("next_pitchf", g_pf_next)

    zeros_pf = np.zeros((1, up_frames), dtype=np.float32)

    def _reset_fixed() -> None:
        if is_f0 and g_pf_prev is not None and g_pf_next is not None:
            g_pf_prev.update_inplace(zeros_pf)
            g_pf_next.update_inplace(zeros_pf)

    def _step_fixed(idx: int) -> tuple[np.ndarray, None]:
        win = windows[idx % len(windows)].reshape(1, convert_size)
        g_aud.update_inplace(win)
        active_sess.run_with_iobinding(io_fixed)
        io_fixed.synchronize_outputs()
        if is_f0 and g_pf_prev is not None and g_pf_next is not None:
            if cuda_d2d is not None:
                cuda_d2d(int(g_pf_prev.data_ptr()), int(g_pf_next.data_ptr()), pf_nbytes)
            else:
                g_pf_prev.update_inplace(g_pf_next.numpy())
        if cuda_d2h is not None:
            cuda_d2h(int(host_out.ctypes.data), int(g_out.data_ptr()), int(host_out.nbytes))
        else:
            np.copyto(host_out, g_out.numpy())
        return host_out, None

    _reset_fixed()
    unpaced = _run_timed_loop(_step_fixed, warmup=warmup, iters=iters, pace_sec=0.0)
    _reset_fixed()
    paced = _run_timed_loop(_step_fixed, warmup=paced_warmup, iters=paced_iters, pace_sec=chunk_sec)

    pitchf_nonzero_ratio: float | None = None
    if is_f0 and g_pf_prev is not None:
        pf_vals = np.asarray(g_pf_prev.numpy(), dtype=np.float32)
        pitchf_nonzero_ratio = round(float(np.mean(pf_vals > 0.0)), 4)

    result: dict[str, Any] = {
        "providers": providers,
        "cudart_d2h": cuda_d2h is not None,
        "cudart_d2d": cuda_d2d is not None if is_f0 else None,
        "fused_mb": round(fused_mb, 2),
        "build_onnx_s": round(build_onnx_s, 3),
        "cold_session_s": round(cold_session_s, 3),
        "warm_session_s": round(warm_session_s, 3),
        "pitchf_nonzero_ratio": pitchf_nonzero_ratio,
        "unpaced": unpaced,
        "paced": paced,
    }

    if include_pingpong_check and is_f0 and g_pscale is not None and g_pf_prev is not None and g_pf_next is not None:
        io_a = active_sess.io_binding()
        io_a.bind_ortvalue_input("audio", g_aud)
        io_a.bind_ortvalue_input("p_len", g_plen)
        io_a.bind_ortvalue_input("pitch_scale", g_pscale)
        io_a.bind_ortvalue_input("prev_pitchf", g_pf_prev)
        io_a.bind_ortvalue_output("audio_out", g_out)
        io_a.bind_ortvalue_output("next_pitchf", g_pf_next)

        io_b = active_sess.io_binding()
        io_b.bind_ortvalue_input("audio", g_aud)
        io_b.bind_ortvalue_input("p_len", g_plen)
        io_b.bind_ortvalue_input("pitch_scale", g_pscale)
        io_b.bind_ortvalue_input("prev_pitchf", g_pf_next)
        io_b.bind_ortvalue_output("audio_out", g_out)
        io_b.bind_ortvalue_output("next_pitchf", g_pf_prev)

        pp_slot = [0]

        def _step_pingpong(idx: int) -> tuple[np.ndarray, None]:
            win = windows[idx % len(windows)].reshape(1, convert_size)
            g_aud.update_inplace(win)
            io = io_a if (pp_slot[0] & 1) == 0 else io_b
            pp_slot[0] += 1
            active_sess.run_with_iobinding(io)
            io.synchronize_outputs()
            if cuda_d2h is not None:
                cuda_d2h(int(host_out.ctypes.data), int(g_out.data_ptr()), int(host_out.nbytes))
            else:
                np.copyto(host_out, g_out.numpy())
            return host_out, None

        _reset_fixed()
        pp_unpaced = _run_timed_loop(_step_pingpong, warmup=warmup, iters=iters, pace_sec=0.0)
        _reset_fixed()
        pp_paced = _run_timed_loop(_step_pingpong, warmup=paced_warmup, iters=paced_iters, pace_sec=chunk_sec)
        result["pingpong_check"] = {"unpaced": pp_unpaced, "paced": pp_paced}
        del io_a, io_b

    fused_path.unlink(missing_ok=True)
    return result


def _print_summary_table(results: dict[str, Any]) -> None:
    print(
        "\n| Scenario | 1A unpaced (`p50/p95`) | 1B unpaced (`p50/p95`) | Δu (`p50`) | 1A paced (`p50/p95`) | 1B paced (`p50/p95`) | Δp (`p50`) | Cache MB (1A/1B) | Cold/Warm s (1A rvc2x / 1B) | RMS (1A/1B) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, entry in results.items():
        if entry.get("skipped"):
            print(f"| `{name}` | SKIPPED ({entry['reason']}) | — | — | — | — | — | — | — | — |")
            continue
        r1a = entry["candidate_1a"]
        r1b = entry["candidate_1b"]
        du = r1b["unpaced"]["p50_ms"] - r1a["unpaced"]["p50_ms"]
        dp = r1b["paced"]["p50_ms"] - r1a["paced"]["p50_ms"]
        print(
            f"| `{name}` "
            f"| {r1a['unpaced']['p50_ms']:.2f} / {r1a['unpaced']['p95_ms']:.2f} "
            f"| {r1b['unpaced']['p50_ms']:.2f} / {r1b['unpaced']['p95_ms']:.2f} "
            f"| {du:+.2f} "
            f"| {r1a['paced']['p50_ms']:.2f} / {r1a['paced']['p95_ms']:.2f} "
            f"| {r1b['paced']['p50_ms']:.2f} / {r1b['paced']['p95_ms']:.2f} "
            f"| {dp:+.2f} "
            f"| {r1a['rvc2x_mb']:.1f} / {r1b['fused_mb']:.1f} "
            f"| {r1a['rvc2x_cold_s']:.1f}/{r1a['rvc2x_warm_s']:.1f} vs {r1b['cold_session_s']:.1f}/{r1b['warm_session_s']:.1f} "
            f"| {r1a['unpaced']['rms_mean']:.5f} / {r1b['unpaced']['rms_mean']:.5f} |"
        )
        if "pingpong_check" in r1b:
            pp = r1b["pingpong_check"]
            print(
                f"  - `{name}` 1B dual-IOBinding ping-pong check: "
                f"unpaced={pp['unpaced']['p50_ms']:.2f}/{pp['unpaced']['p95_ms']:.2f} ms, "
                f"paced={pp['paced']['p50_ms']:.2f}/{pp['paced']['p95_ms']:.2f} ms"
            )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark TensorRT-RTX Boost Mode 1A vs 1B.")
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
        "--include-pingpong-check",
        action="store_true",
        help="Also benchmark 1B with dual-IOBinding GPU pointer swapping on F0 models.",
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
    import vcclient.device.rvc_boost as boost_mod
    from vcclient.device import reload_device_catalog
    from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan
    from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxfcpe_pitch_estimator import (
        FCPEOnnxPitchEstimator,
    )
    from vcclient.voice_changer.voice_change_manager.pitch_estimator.onnxrmvpe_pitch_estimator import (
        RMVPEOnnxPitchEstimator,
    )

    catalog = reload_device_catalog()
    trt_devices = [d for d in catalog if d.provider == "tensorrt_rtx"]
    if not trt_devices:
        print("ERROR: NvTensorRTRTXExecutionProvider is not available in this environment.", file=sys.stderr)
        sys.exit(1)
    trt_dev = next((d for d in trt_devices if d.device_index == args.device_index), trt_devices[0])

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
    _, rmvpe_samples = boost_mod.compute_rmvpe_window_spec(convert_size, args.extra_sec, IN_SAMPLE_RATE)

    audio, audio_source = _load_audio_16k(repo_root, args.audio)
    max_iters = max(warmup + iters, paced_warmup + paced_iters, 16)
    windows = _build_windows(audio, convert_size, hop_samples, max_iters)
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
        f"flow={trim_plan.flow_frames}, dec={trim_plan.dec_frames}), rmvpe_samples={rmvpe_samples}, "
        f"audio={audio_source}, warmup/iters={warmup}/{iters}, paced={paced_warmup}/{paced_iters}",
        flush=True,
    )

    orig_trt_cache = trt_mod.TensorrtRtxCacheDir
    orig_boost_cache = boost_mod.BoostOnnxCacheDir
    results: dict[str, Any] = {}
    shared_load: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="vcclient_trt_rtx_bench_") as td:
        td_path = Path(td)
        trt_mod.TensorrtRtxCacheDir = td_path / "trt_rtx_cache"
        boost_mod.BoostOnnxCacheDir = td_path / "boost_onnx_cache"
        try:
            # Shared ContentVec FP16 session (cold & warm timing).
            t_ec0 = time.perf_counter()
            emb_sess, _, _ = trt_dev.create_session(contentvec_path, patch_type="embedder")
            emb_cold_s = time.perf_counter() - t_ec0
            emb_providers = list(emb_sess.get_providers())
            del emb_sess
            gc.collect()

            t_ew0 = time.perf_counter()
            emb_sess, _, _ = trt_dev.create_session(contentvec_path, patch_type="embedder")
            emb_warm_s = time.perf_counter() - t_ew0
            shared_load["embedder"] = {
                "model": contentvec_path.name,
                "providers": emb_providers,
                "cold_s": round(emb_cold_s, 3),
                "warm_s": round(emb_warm_s, 3),
            }
            print(
                f"[shared] embedder ({contentvec_path.name}): providers={emb_providers}, "
                f"cold={emb_cold_s:.2f}s, warm={emb_warm_s:.2f}s",
                flush=True,
            )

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
                        pitch_type = "rmvpe"
                        pitch_path = rmvpe_path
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

                pitch_estimator: Any | None = None
                pitch_load_info: dict[str, Any] | None = None
                if is_f0 and pitch_type == "rmvpe" and pitch_path is not None:
                    t_pc0 = time.perf_counter()
                    pe_tmp = RMVPEOnnxPitchEstimator("rmvpe", pitch_path, device=trt_dev, rmvpe_samples=rmvpe_samples)
                    p_cold = time.perf_counter() - t_pc0
                    p_providers = list(pe_tmp.onnx_session.get_providers())
                    del pe_tmp
                    gc.collect()
                    t_pw0 = time.perf_counter()
                    pitch_estimator = RMVPEOnnxPitchEstimator(
                        "rmvpe", pitch_path, device=trt_dev, rmvpe_samples=rmvpe_samples
                    )
                    p_warm = time.perf_counter() - t_pw0
                    pitch_load_info = {
                        "model": pitch_path.name,
                        "providers": p_providers,
                        "cold_s": round(p_cold, 3),
                        "warm_s": round(p_warm, 3),
                        "rmvpe_samples": rmvpe_samples,
                    }
                elif is_f0 and pitch_type == "fcpe" and pitch_path is not None:
                    t_pc0 = time.perf_counter()
                    pe_tmp = FCPEOnnxPitchEstimator("fcpe", pitch_path, device=trt_dev)
                    p_cold = time.perf_counter() - t_pc0
                    p_providers = list(pe_tmp.onnx_session.get_providers())
                    del pe_tmp
                    gc.collect()
                    t_pw0 = time.perf_counter()
                    pitch_estimator = FCPEOnnxPitchEstimator("fcpe", pitch_path, device=trt_dev)
                    p_warm = time.perf_counter() - t_pw0
                    pitch_load_info = {
                        "model": pitch_path.name,
                        "providers": p_providers,
                        "cold_s": round(p_cold, 3),
                        "warm_s": round(p_warm, 3),
                    }

                print(f"  running 1A (gpu_chain) on {rvc_info['path'].name}...", flush=True)
                res_1a = _bench_1a_gpu_chain(
                    trt_dev=trt_dev,
                    embedder_path=contentvec_path,
                    embedder_output_name=emb_out_name,
                    emb_channels=emb_channels,
                    embedder_session=emb_sess,
                    pitch_estimator=pitch_estimator,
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
                )
                gc.collect()
                print(
                    f"    1A: unpaced={res_1a['unpaced']['p50_ms']:.2f}/{res_1a['unpaced']['p95_ms']:.2f} ms, "
                    f"paced={res_1a['paced']['p50_ms']:.2f}/{res_1a['paced']['p95_ms']:.2f} ms, "
                    f"stages={res_1a['unpaced'].get('stages_p50_ms')}, "
                    f"rvc2x={res_1a['rvc2x_mb']:.1f}MB cold={res_1a['rvc2x_cold_s']:.1f}s warm={res_1a['rvc2x_warm_s']:.1f}s",
                    flush=True,
                )

                del pitch_estimator
                gc.collect()

                print(f"  running 1B (monolithic FP16 fixed+D2D) on {rvc_info['path'].name}...", flush=True)
                res_1b = _bench_1b_monolithic(
                    trt_dev=trt_dev,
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
                    temp_dir=td_path,
                    scenario_name=scenario,
                    include_pingpong_check=args.include_pingpong_check,
                )
                gc.collect()
                print(
                    f"    1B: unpaced={res_1b['unpaced']['p50_ms']:.2f}/{res_1b['unpaced']['p95_ms']:.2f} ms, "
                    f"paced={res_1b['paced']['p50_ms']:.2f}/{res_1b['paced']['p95_ms']:.2f} ms, "
                    f"fused={res_1b['fused_mb']:.1f}MB build={res_1b['build_onnx_s']:.1f}s "
                    f"cold={res_1b['cold_session_s']:.1f}s warm={res_1b['warm_session_s']:.1f}s",
                    flush=True,
                )

                results[scenario] = {
                    "skipped": False,
                    "rvc_model": rvc_info["path"].name,
                    "emb_channels": emb_channels,
                    "sample_rate": rvc_info["sample_rate"],
                    "pitch_load": pitch_load_info,
                    "candidate_1a": res_1a,
                    "candidate_1b": res_1b,
                }

            del emb_sess
            gc.collect()
        finally:
            trt_mod.TensorrtRtxCacheDir = orig_trt_cache
            boost_mod.BoostOnnxCacheDir = orig_boost_cache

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
            "rmvpe_samples": rmvpe_samples,
            "audio_source": audio_source,
            "warmup": warmup,
            "iters": iters,
            "paced_warmup": paced_warmup,
            "paced_iters": paced_iters,
            "include_pingpong_check": bool(args.include_pingpong_check),
        },
        "shared_load": shared_load,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
