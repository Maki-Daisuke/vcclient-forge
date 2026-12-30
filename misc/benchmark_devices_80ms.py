"""Portable paced real-time benchmark across all detected execution providers.

Measures end-to-end `VoiceChanger.convert_chunk()` latency (including 48 kHz I/O
resampling, with RNNoise and Noise Gate disabled) in isolated child processes
so GPU/ORT/thread-pool state never leaks between devices or modes.

Default conditions:
  - Model: auto-detected Amitaro (`あみたろ`) ONNX model in `model_dir/`
  - Chunk: 80 ms, Extra: 310 ms
  - Index: OFF (0%), Formant shift: 0, Pitch / Input pitch shift: 0
  - RNNoise: OFF, Noise Gate: OFF (-100 dB), HPF/LPF: OFF
  - Input / Output sample rate: 48 kHz (monitor disabled)
  - Paced real-time interval (80 ms per chunk; pass `--unpaced` for back-to-back peak throughput)

Examples:
  uv run --project backend --no-sync python misc/benchmark_devices_80ms.py --list-devices
  uv run --project backend --no-sync python misc/benchmark_devices_80ms.py
  uv run --project backend --no-sync python misc/benchmark_devices_80ms.py --unpaced --devices mlx:0
  uv run --project backend --no-sync python misc/benchmark_devices_80ms.py fcpe --devices cuda:0 cpu
  uv run --project backend --no-sync python misc/benchmark_devices_80ms.py --machine-label "Ryzen 9 7950X + RTX 4090 (Win11)"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from vcclient.device import DeviceConfig, get_device_catalog
from vcclient.device.device_selector import _verify_device_sessions
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.module_manager import download_rvc_modules, is_rvc_ready
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.slot_manager.model_importer.rvc_model_estimator.rvc_model_estimator import (
    estimate_rvc_model,
)
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger

BENCH_CACHE_DIR = ROOT / "tmp_dir" / "benchmarks"
BENCH_MODEL_CACHE_DIR = BENCH_CACHE_DIR / "models"
SAMPLE_MODELS_JSON = ROOT / "frontend" / "src" / "lib" / "sample-models.json"
AMITARO_SAMPLE_ID = "Amitaro_o"
AMITARO_FILENAME = "amitaro_v2_40k_e100_float.onnx"
JVS_LOCAL_DIR = ROOT / "misc" / "context-study" / "audio"
JVS_LOCAL_FILES: tuple[str, ...] = ("jvs002.wav", "jvs003.wav")

ORT_PACKAGES = (
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-directml",
    "onnxruntime-ep-nv-tensorrt-rtx-cu13",
    "onnxruntime-ep-openvino",
    "onnxruntime-ep-mlx",
    "onnxruntime-ep-webgpu",
)

PROVIDER_ORDER: dict[tuple[str, str], int] = {
    ("tensorrt_rtx", "GPU"): 0,
    ("cuda", "GPU"): 1,
    ("openvino", "GPU"): 2,
    ("directml", "GPU"): 3,
    ("webgpu", "GPU"): 4,
    ("mlx", "GPU"): 5,
    ("openvino", "NPU"): 6,
    ("openvino", "CPU"): 7,
    ("cpu", "CPU"): 8,
}

EP_LABELS: dict[tuple[str, str], str] = {
    ("tensorrt_rtx", "GPU"): "TensorRT-RTX",
    ("cuda", "GPU"): "CUDA",
    ("directml", "GPU"): "DirectML",
    ("openvino", "GPU"): "OpenVINO (GPU)",
    ("openvino", "CPU"): "OpenVINO (CPU)",
    ("openvino", "NPU"): "OpenVINO (NPU)",
    ("webgpu", "GPU"): "WebGPU",
    ("mlx", "GPU"): "MLX",
    ("cpu", "CPU"): "CPU",
}


def _installed_ort_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ORT_PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            continue
    return versions


def _detect_os_label() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            build = int(platform.version().split(".")[-1])
        except ValueError:
            build = 0
        return "Win11" if build >= 22000 else f"Win{platform.release()}"
    if sys_name == "Darwin":
        ver = platform.mac_ver()[0]
        return f"macOS {ver}" if ver else "macOS"
    if sys_name == "Linux":
        try:
            os_release = platform.freedesktop_os_release()
            pretty = os_release.get("PRETTY_NAME") or os_release.get("NAME")
            if pretty:
                return pretty
        except OSError:
            pass
        return f"Linux {platform.machine()}"
    return sys_name


def _detect_cpu_label() -> str:
    try:
        import onnxruntime as ort

        for ep_dev in ort.get_ep_devices():
            hw = getattr(ep_dev, "device", None)
            if hw is None:
                continue
            hw_type = str(getattr(hw, "type", "")).upper()
            if "CPU" in hw_type:
                meta = getattr(hw, "metadata", None) or {}
                desc = str(meta.get("Description", "")).strip()
                if desc:
                    return desc
    except Exception:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _probe_nvidia_clocks() -> list[str]:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return []
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,pstate,clocks.current.graphics,clocks.max.graphics,clocks.current.memory,clocks.max.memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _detect_machine_label() -> str:
    return f"{_detect_cpu_label()} ({_detect_os_label()})"


def _format_ep_label(device: DeviceConfig) -> str:
    return EP_LABELS.get((device.provider, device.device_type), f"{device.provider} ({device.device_type})")


def _sort_devices(devices: list[DeviceConfig]) -> list[DeviceConfig]:
    return sorted(
        devices,
        key=lambda d: (PROVIDER_ORDER.get((d.provider, d.device_type), 99), d.device_index, d.canonical_id),
    )


def _filter_devices(
    devices: list[DeviceConfig],
    filters: list[str] | None,
    *,
    include_npu: bool,
) -> list[DeviceConfig]:
    selected = [d for d in _sort_devices(devices) if include_npu or d.device_type != "NPU"]
    if not filters:
        return selected
    lowered = [f.lower() for f in filters]
    matched: list[DeviceConfig] = []
    for dev in selected:
        hay_id = dev.canonical_id.lower()
        hay_name = dev.name.lower()
        hay_ep = _format_ep_label(dev).lower()
        if any(f == hay_id or f in hay_id or f in hay_name or f in hay_ep for f in lowered):
            matched.append(dev)
    return matched


def _load_model_spec(model_path: Path, params_path: Path | None) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if params_path is not None and params_path.is_file():
        params = json.loads(params_path.read_text(encoding="utf-8"))

    if all(k in params for k in ("sample_rate", "is_f0", "emb_channels")):
        sample_rate = int(params["sample_rate"])
        is_f0 = bool(params["is_f0"])
        emb_channels = int(params["emb_channels"])
        ver = str(params.get("version", ""))
        embedder = str(params.get("embedder", "auto"))
        metadata_embedder = params.get("metadata_embedder")
        name = str(params.get("name") or model_path.stem)
    else:
        est = estimate_rvc_model(model_path)
        sample_rate = int(est.sample_rate)
        is_f0 = bool(est.is_f0)
        emb_channels = int(est.emb_channels)
        ver = str(est.version)
        embedder = "auto"
        metadata_embedder = est.embedder_model
        name = model_path.stem

    return {
        "model_path": str(model_path.resolve()),
        "name": name,
        "sample_rate": sample_rate,
        "is_f0": is_f0,
        "emb_channels": emb_channels,
        "version": ver,
        "embedder": embedder,
        "metadata_embedder": metadata_embedder,
    }


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().lower()


def _ensure_rvc_modules(*, allow_download: bool) -> None:
    if is_rvc_ready():
        return
    if not allow_download:
        raise FileNotFoundError("Required RVC modules are missing in modules/ and --no-download was specified.")
    print("Downloading missing RVC runtime modules into modules/ ...", flush=True)
    last_pct: dict[str, int] = {}

    def on_progress(statuses: list[Any]) -> None:
        for st in statuses:
            if st.status == "error":
                print(f"  [ERROR] {st.id}: {st.error_message}", file=sys.stderr, flush=True)
            elif st.status == "done" and last_pct.get(st.id) != 100:
                last_pct[st.id] = 100
                print(f"  [DONE]  {st.id}", flush=True)
            else:
                pct = int(round(st.progress * 100))
                prev = last_pct.get(st.id, -10)
                if pct >= prev + 25:
                    last_pct[st.id] = pct
                    print(f"  [{pct:3d}%]  {st.id}", flush=True)

    download_rvc_modules(on_progress)
    if not is_rvc_ready():
        raise RuntimeError("Failed to download all required RVC modules.")


def _download_amitaro_model() -> Path:
    entries = json.loads(SAMPLE_MODELS_JSON.read_text(encoding="utf-8"))
    meta = next((item for item in entries if item.get("id") == AMITARO_SAMPLE_ID), None)
    if meta is None:
        raise RuntimeError(f"Sample model {AMITARO_SAMPLE_ID!r} not found in {SAMPLE_MODELS_JSON}")
    expected_sha = str(meta["sha256"]).lower()
    urls = [str(u) for u in meta["downloadUrl"]]
    BENCH_MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = BENCH_MODEL_CACHE_DIR / AMITARO_FILENAME
    if dest.is_file() and _sha256_file(dest) == expected_sha:
        return dest

    last_exc: Exception | None = None
    for url in urls:
        part = dest.with_name(f".{dest.name}.{os.getpid()}.part")
        try:
            print(f"Downloading Amitaro model to {dest} ...", flush=True)
            hasher = hashlib.sha256()
            with requests.get(url, stream=True, allow_redirects=True, timeout=(10.0, 120.0)) as resp:
                resp.raise_for_status()
                with part.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        out.write(chunk)
                        hasher.update(chunk)
            actual_sha = hasher.hexdigest().lower()
            if actual_sha != expected_sha:
                raise ValueError(f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
            part.replace(dest)
            return dest
        except Exception as exc:
            last_exc = exc
            part.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download Amitaro model: {last_exc}")


def _discover_model(explicit_model: Path | None, *, allow_download: bool = True) -> dict[str, Any]:
    if explicit_model is not None:
        if not explicit_model.is_file():
            raise FileNotFoundError(f"Model file not found: {explicit_model}")
        sibling_params = explicit_model.parent / "params.json"
        return _load_model_spec(explicit_model, sibling_params if sibling_params.is_file() else None)

    model_dir = ROOT / "model_dir"
    if model_dir.is_dir():
        matches = sorted(model_dir.rglob("*amitaro*.onnx"))
        if matches:
            chosen = matches[0]
            sibling_params = chosen.parent / "params.json"
            return _load_model_spec(chosen, sibling_params if sibling_params.is_file() else None)

        for params_path in sorted(model_dir.rglob("params.json")):
            try:
                params = json.loads(params_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            name = str(params.get("name", ""))
            model_file = params.get("model_file")
            if not model_file:
                continue
            if "あみたろ" in name or "amitaro" in name.lower():
                candidate = params_path.parent / str(model_file)
                if candidate.is_file():
                    return _load_model_spec(candidate, params_path)

    cached = BENCH_MODEL_CACHE_DIR / AMITARO_FILENAME
    if cached.is_file():
        return _load_model_spec(cached, None)

    if allow_download:
        downloaded = _download_amitaro_model()
        return _load_model_spec(downloaded, None)

    raise FileNotFoundError(
        f"Could not find Amitaro ONNX model under {model_dir} or {cached}; pass --model explicitly."
    )


def _generate_synthetic_speech(sample_rate: int, total_samples: int) -> np.ndarray:
    """Generate a deterministic voiced multi-harmonic signal well above noise gate."""
    t = np.arange(total_samples, dtype=np.float64) / float(sample_rate)
    # Smooth pitch contour between ~175 Hz and ~235 Hz so pitch estimators track live speech-like motion.
    f0 = 205.0 + 30.0 * np.sin(2.0 * np.pi * 1.1 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sample_rate)
    signal = np.zeros(total_samples, dtype=np.float64)
    for harmonic, amp in ((1, 0.45), (2, 0.30), (3, 0.22), (4, 0.14), (5, 0.09), (6, 0.05)):
        signal += amp * np.sin(harmonic * phase)
    envelope = 0.75 + 0.25 * np.sin(2.0 * np.pi * 2.7 * t)
    wave = signal * envelope
    peak = float(np.max(np.abs(wave)))
    if peak > 0.0:
        wave = wave * (0.18 / peak)
    return wave.astype(np.float32)


def _resolve_audio_inputs(args: argparse.Namespace) -> tuple[list[Path] | None, str]:
    if args.synthetic_audio:
        return None, "synthetic"
    if args.audio:
        for path in args.audio:
            if not path.is_file():
                raise FileNotFoundError(f"Audio file not found: {path}")
        return list(args.audio), ",".join(p.name for p in args.audio)

    local_paths = [JVS_LOCAL_DIR / name for name in JVS_LOCAL_FILES]
    if all(p.is_file() for p in local_paths):
        return local_paths, "jvs002+jvs003"

    return None, "synthetic"


def _load_audio_chunks(
    audio_paths: list[Path] | None,
    sample_rate: int,
    chunk_samples: int,
    num_chunks: int,
) -> np.ndarray:
    total_samples = chunk_samples * num_chunks
    if not audio_paths:
        wave = _generate_synthetic_speech(sample_rate, total_samples)
        return wave.reshape(num_chunks, chunk_samples)

    clips: list[np.ndarray] = []
    for path in audio_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        samples, src_rate = sf.read(path, dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1, dtype=np.float32)
        if src_rate != sample_rate:
            samples = soxr.resample(samples, src_rate, sample_rate).astype(np.float32)
        clips.append(samples)

    combined = np.concatenate(clips)
    if combined.size == 0:
        raise ValueError("Input audio is empty.")
    if combined.size < total_samples:
        repeats = (total_samples + combined.size - 1) // combined.size
        combined = np.tile(combined, repeats)
    combined = combined[:total_samples].astype(np.float32, copy=False)
    return combined.reshape(num_chunks, chunk_samples)


def _is_unsupported_arm(device: DeviceConfig, boost: bool, pitch: str) -> str | None:
    del pitch
    if device.provider == "openvino" and device.device_type == "NPU" and boost:
        return "OpenVINO NPU does not support monolithic Boost fusion"
    return None


def _run_arm_in_process(
    device: DeviceConfig,
    model_spec: dict[str, Any],
    pitch: str,
    boost: bool,
    chunks: np.ndarray,
    *,
    chunk_ms: int,
    extra_ms: int,
    sample_rate: int,
    warmup: int,
    paced: bool = True,
) -> dict[str, Any]:
    chunk_sec = chunk_ms / 1000.0
    extra_sec = extra_ms / 1000.0
    chunk_samples = chunks.shape[1]

    snap = SessionSnapshot(
        model_id="bench",
        compute_device_id=device.id,
        chunk_sec=chunk_sec,
        extra_frame_sec=extra_sec,
        pitch_estimator=pitch,  # type: ignore[arg-type]
        boost_mode=boost,
        input_pitch_shift=0,
        pitch_shift=0,
        index_ratio=0.0,
        formant_shift=0.0,
        enable_noise_suppression=False,
        noise_gate=-100.0,
        enable_high_pass_filter=False,
        enable_low_pass_filter=False,
        input_gain=1.0,
        output_gain=1.0,
        enable_performance_monitor=False,
    )
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="bench",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC" if model_spec["is_f0"] else "onnxRVCNono",
        model_file=Path(model_spec["model_path"]),
        index_file=None,
        is_onnx=True,
        sample_rate=model_spec["sample_rate"],
        is_f0=model_spec["is_f0"],
        embedder=model_spec["embedder"],
        metadata_embedder=model_spec["metadata_embedder"],
        emb_channels=model_spec["emb_channels"],
        pitch_estimator=pitch,  # type: ignore[arg-type]
        version=model_spec["version"],
        chunk_sec=chunk_sec,
        input_pitch_shift=0,
        pitch_shift=0,
        index_ratio=0.0,
        formant_shift=0.0,
        boost_mode=boost,
    )

    pipe: RVCPipeline | None = None
    vc = VoiceChanger()
    try:
        pipe = RVCPipeline(slot, device=device, extra_frame_sec=extra_sec, snapshot_getter=lambda: snap)
        if (pipe._boost_fused_runner is not None) != boost:
            raise RuntimeError(f"Expected boost_mode={boost}, got fused_runner={pipe._boost_fused_runner is not None}")
        _verify_device_sessions(pipe, device)

        pipe.reset_buffers()
        vc.configure_for_session(
            snap,
            pipe,
            input_sample_rate=sample_rate,
            output_sample_rate=sample_rate,
            monitor_sample_rate=None,
        )

        for x in chunks[:warmup]:
            vc.convert_chunk(x.copy())

        times: list[float] = []
        responses: list[float] = []
        start = time.perf_counter()
        for i, x in enumerate(chunks[warmup:]):
            due = start + i * chunk_sec
            if paced:
                wait = due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            before = time.perf_counter()
            y, _ = vc.convert_chunk(x.copy())
            end = time.perf_counter()
            if not pipe.is_gate_open or len(y) != chunk_samples or not np.isfinite(y).all() or not np.any(y):
                raise RuntimeError(
                    f"Invalid output at chunk {i}: gate_open={pipe.is_gate_open}, "
                    f"len={len(y)}, expected={chunk_samples}, max_abs={float(np.max(np.abs(y))) if len(y) else 0.0}"
                )
            times.append((end - before) * 1000.0)
            if paced:
                responses.append((end - due) * 1000.0)

        p50, p95, p99 = (float(v) for v in np.percentile(times, [50, 95, 99]))
        return {
            "status": "ok",
            "canonical_id": device.canonical_id,
            "device_name": device.name,
            "ep_label": _format_ep_label(device),
            "boost": boost,
            "pitch": pitch,
            "paced": paced,
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "p99_ms": round(p99, 2),
            "mean_ms": round(float(np.mean(times)), 2),
            "min_ms": round(float(np.min(times)), 2),
            "max_ms": round(float(np.max(times)), 2),
            "over_chunk": sum(t > chunk_ms for t in times),
            "missed_deadline": sum(r > chunk_ms for r in responses) if paced else None,
            "times_ms": [round(t, 3) for t in times],
            "response_ms": [round(r, 3) for r in responses] if paced else [],
        }
    finally:
        if pipe is not None:
            pipe.stop_pitch_worker()
        vc.rnnoise_processor.close()


def _run_arm_subprocess(
    canonical_id: str,
    model_path: Path,
    pitch: str,
    boost: bool,
    resolved_audio: list[Path] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            pitch,
            "--worker",
            "--worker-device",
            canonical_id,
            "--worker-boost",
            "on" if boost else "off",
            "--worker-out",
            str(out_path),
            "--model",
            str(model_path),
            "--no-download",
            "--chunk-ms",
            str(args.chunk_ms),
            "--extra-ms",
            str(args.extra_ms),
            "--sample-rate",
            str(args.sample_rate),
            "--warmup",
            str(args.warmup),
            "--count",
            str(args.count),
        ]
        if args.unpaced:
            cmd.append("--unpaced")
        if resolved_audio:
            cmd.extend(["--audio", *(str(p) for p in resolved_audio)])
        else:
            cmd.append("--synthetic-audio")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True, encoding="utf-8", errors="replace")
        if out_path.is_file() and out_path.stat().st_size > 0:
            return json.loads(out_path.read_text(encoding="utf-8"))
        return {
            "status": "error",
            "canonical_id": canonical_id,
            "boost": boost,
            "pitch": pitch,
            "error": f"Worker exited with code {proc.returncode} without writing output",
        }
    finally:
        out_path.unlink(missing_ok=True)


def _format_cell(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "-"
    status = entry.get("status")
    if status == "ok":
        return f"{entry['p50_ms']:.1f} / {entry['p95_ms']:.1f}"
    if status == "unsupported":
        return "N/A"
    return "ERR"


def _print_markdown_table(
    machine_label: str,
    devices: list[DeviceConfig],
    results: list[dict[str, Any]],
    pitches: list[str],
    modes: list[str],
) -> None:
    by_key: dict[tuple[str, bool, str], dict[str, Any]] = {}
    for entry in results:
        by_key[(entry["canonical_id"], bool(entry["boost"]), str(entry["pitch"]))] = entry

    labels = {"rmvpe": "RMVPE", "fcpe": "FCPE", "astraf0": "AstraF0"}
    columns = [(mode == "on", pitch) for mode in modes for pitch in pitches]
    headers = [f"Boost {'ON' if is_boost else 'OFF'} ({labels.get(pitch, pitch.upper())})" for is_boost, pitch in columns]
    print()
    print("| Machine / OS | EP | " + " | ".join(headers) + " |")
    print("| --- | --- | " + " | ".join("---:" for _ in columns) + " |")
    for idx, dev in enumerate(devices):
        machine_col = machine_label if idx == 0 else ""
        ep_col = _format_ep_label(dev)
        cells = [_format_cell(by_key.get((dev.canonical_id, is_boost, pitch))) for is_boost, pitch in columns]
        print(f"| {machine_col} | {ep_col} | " + " | ".join(cells) + " |")
    print()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "pitches",
        nargs="*",
        choices=["rmvpe", "fcpe", "astraf0"],
        help="Pitch estimator(s) to benchmark (default: rmvpe and fcpe).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["off", "on"],
        default=["off", "on"],
        help="Boost Mode states to measure (default: off on).",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        help="Filter devices by canonical_id or case-insensitive substring match on name/EP.",
    )
    parser.add_argument("--include-npu", action="store_true", help="Include NPU devices in the benchmark matrix.")
    parser.add_argument("--list-devices", action="store_true", help="List detected compute devices and exit.")
    parser.add_argument("--model", type=Path, help="Path to RVC ONNX model (default: auto-discover Amitaro).")
    parser.add_argument(
        "--audio",
        nargs="+",
        type=Path,
        help="Input WAV path(s). Defaults to local jvs002+jvs003 if present, otherwise deterministic synthetic voiced audio.",
    )
    parser.add_argument(
        "--synthetic-audio",
        action="store_true",
        help="Always use deterministic synthetic voiced audio instead of JVS WAVs.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download missing RVC modules or the Amitaro model.",
    )
    parser.add_argument("--chunk-ms", type=int, default=80, help="Chunk duration in ms (default: 80).")
    parser.add_argument("--extra-ms", type=int, default=310, help="Extra frame duration in ms (default: 310).")
    parser.add_argument("--sample-rate", type=int, default=48000, help="I/O sample rate in Hz (default: 48000).")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup chunks per arm (default: 10).")
    parser.add_argument("--count", type=int, default=60, help="Timed chunks per arm (default: 60).")
    parser.add_argument(
        "--unpaced",
        action="store_true",
        help="Run chunks back-to-back without inter-chunk sleep to measure peak throughput without idle DVFS downclocking.",
    )
    parser.add_argument("--machine-label", help="Override the Machine / OS label in the Markdown table.")
    parser.add_argument("--output", type=Path, help="Output JSON path (default: tmp_dir/benchmarks/...).")
    parser.add_argument("--in-process", action="store_true", help="Run all arms in the current process.")

    # Internal subprocess worker flags
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-device", help=argparse.SUPPRESS)
    parser.add_argument("--worker-boost", choices=["off", "on"], help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def _worker_main(args: argparse.Namespace) -> int:
    assert args.worker_device and args.worker_boost and args.worker_out
    pitch = args.pitches[0]
    boost = args.worker_boost == "on"
    catalog = get_device_catalog()
    device = next((d for d in catalog if d.canonical_id == args.worker_device), None)
    if device is None:
        result: dict[str, Any] = {
            "status": "error",
            "canonical_id": args.worker_device,
            "boost": boost,
            "pitch": pitch,
            "error": f"Device {args.worker_device!r} not found in catalog",
        }
        args.worker_out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return 1

    try:
        model_spec = _discover_model(args.model, allow_download=False)
        chunk_samples = round(args.sample_rate * args.chunk_ms / 1000.0)
        resolved_audio, audio_source = _resolve_audio_inputs(args)
        chunks = _load_audio_chunks(resolved_audio, args.sample_rate, chunk_samples, args.warmup + args.count)
        result = _run_arm_in_process(
            device,
            model_spec,
            pitch,
            boost,
            chunks,
            chunk_ms=args.chunk_ms,
            extra_ms=args.extra_ms,
            sample_rate=args.sample_rate,
            warmup=args.warmup,
            paced=not args.unpaced,
        )
        result["audio_source"] = audio_source
        args.worker_out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as exc:
        result = {
            "status": "error",
            "canonical_id": device.canonical_id,
            "device_name": device.name,
            "ep_label": _format_ep_label(device),
            "boost": boost,
            "pitch": pitch,
            "error": f"{type(exc).__name__}: {exc}",
        }
        args.worker_out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return 1


def main() -> int:
    args = _parse_args()
    if args.worker:
        return _worker_main(args)

    pitches: list[str] = args.pitches or ["rmvpe", "fcpe"]
    catalog = _sort_devices(get_device_catalog())

    if args.list_devices:
        print(f"Machine: {_detect_machine_label()}")
        print(f"Packages: {_installed_ort_versions()}")
        nvidia_clocks = _probe_nvidia_clocks()
        if nvidia_clocks:
            for line in nvidia_clocks:
                print(f"NVIDIA:  {line}")
        for dev in catalog:
            print(f"  {dev.canonical_id:<18} | {_format_ep_label(dev):<16} | {dev.name}")
        return 0

    devices = _filter_devices(catalog, args.devices, include_npu=args.include_npu)
    if not devices:
        print("No matching compute devices found.", file=sys.stderr)
        return 1

    _ensure_rvc_modules(allow_download=not args.no_download)
    model_spec = _discover_model(args.model, allow_download=not args.no_download)
    chunk_samples = round(args.sample_rate * args.chunk_ms / 1000.0)
    resolved_audio, audio_source = _resolve_audio_inputs(args)
    chunks = _load_audio_chunks(resolved_audio, args.sample_rate, chunk_samples, args.warmup + args.count)

    machine_label = args.machine_label or _detect_machine_label()
    ort_versions = _installed_ort_versions()
    nvidia_clocks = _probe_nvidia_clocks()
    host_slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in platform.node().lower()).strip("_")
    pacing_tag = "unpaced_" if args.unpaced else ""
    out_path = args.output or (
        ROOT / "tmp_dir" / "benchmarks" / f"devices_{args.chunk_ms}ms_{pacing_tag}{host_slug or 'host'}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Machine: {machine_label}")
    print(f"Model:   {model_spec['name']} ({Path(model_spec['model_path']).name})")
    print(
        f"Config:  chunk={args.chunk_ms} ms, extra={args.extra_ms} ms, sr={args.sample_rate} Hz, "
        f"index=0%, formant=0, pitch=0/0, rnnoise=OFF, noise_gate=OFF, audio={audio_source}, "
        f"pacing={'unpaced' if args.unpaced else f'{args.chunk_ms}ms'}, "
        f"warmup={args.warmup}, count={args.count}, isolation={'in-process' if args.in_process else 'subprocess'}"
    )
    print(f"ORT:     {ort_versions}")
    if nvidia_clocks:
        for line in nvidia_clocks:
            print(f"NVIDIA:  {line}")
    print(f"Output:  {out_path}")
    print(flush=True)

    results: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "machine_label": machine_label,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ort_packages": ort_versions,
        "nvidia_smi_clocks": nvidia_clocks,
        "model": model_spec,
        "conditions": {
            "chunk_ms": args.chunk_ms,
            "extra_ms": args.extra_ms,
            "sample_rate": args.sample_rate,
            "index_ratio": 0.0,
            "formant_shift": 0.0,
            "pitch_shift": 0,
            "input_pitch_shift": 0,
            "enable_noise_suppression": False,
            "noise_gate": -100.0,
            "audio_source": audio_source,
            "warmup": args.warmup,
            "count": args.count,
            "paced": not args.unpaced,
        },
        "results": results,
    }

    for dev in devices:
        for mode in args.modes:
            boost = mode == "on"
            for pitch in pitches:
                label = (
                    f"{_format_ep_label(dev)} [{dev.canonical_id}] | Boost {'ON' if boost else 'OFF'} | {pitch.upper()}"
                )
                reason = _is_unsupported_arm(dev, boost, pitch)
                if reason is not None:
                    print(f"SKIP {label}: {reason}", flush=True)
                    results.append(
                        {
                            "status": "unsupported",
                            "canonical_id": dev.canonical_id,
                            "device_name": dev.name,
                            "ep_label": _format_ep_label(dev),
                            "boost": boost,
                            "pitch": pitch,
                            "reason": reason,
                        }
                    )
                    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                    continue

                print(f"RUN  {label} ...", flush=True)
                if args.in_process:
                    try:
                        entry = _run_arm_in_process(
                            dev,
                            model_spec,
                            pitch,
                            boost,
                            chunks,
                            chunk_ms=args.chunk_ms,
                            extra_ms=args.extra_ms,
                            sample_rate=args.sample_rate,
                            warmup=args.warmup,
                            paced=not args.unpaced,
                        )
                        entry["audio_source"] = audio_source
                    except Exception as exc:
                        entry = {
                            "status": "error",
                            "canonical_id": dev.canonical_id,
                            "device_name": dev.name,
                            "ep_label": _format_ep_label(dev),
                            "boost": boost,
                            "pitch": pitch,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                else:
                    entry = _run_arm_subprocess(
                        dev.canonical_id,
                        Path(model_spec["model_path"]),
                        pitch,
                        boost,
                        resolved_audio,
                        args,
                    )
                    entry.setdefault("device_name", dev.name)
                    entry.setdefault("ep_label", _format_ep_label(dev))

                if entry.get("status") == "ok":
                    if args.unpaced:
                        print(
                            f"OK   {label}: p50={entry['p50_ms']:.2f} ms, p95={entry['p95_ms']:.2f} ms, "
                            f"p99={entry['p99_ms']:.2f} ms, over={entry['over_chunk']} (unpaced)",
                            flush=True,
                        )
                    else:
                        print(
                            f"OK   {label}: p50={entry['p50_ms']:.2f} ms, p95={entry['p95_ms']:.2f} ms, "
                            f"p99={entry['p99_ms']:.2f} ms, over={entry['over_chunk']}, missed={entry['missed_deadline']}",
                            flush=True,
                        )
                else:
                    print(f"ERR  {label}: {entry.get('error', 'unknown error')}", flush=True)

                results.append(entry)
                out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_markdown_table(machine_label, devices, results, pitches, args.modes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
