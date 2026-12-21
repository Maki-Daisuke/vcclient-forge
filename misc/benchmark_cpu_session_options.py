"""Standalone cross-platform CPU SessionOptions benchmark for VCClient Forge.

Requires only Python stdlib, numpy, and onnxruntime (no vcclient, scipy, or soundfile).
Measures thread-count scaling, allow_spinning, and spin_duration_us across Forge's
3-session RVC CPU pipeline (ContentVec -> RMVPE -> RVC) using deterministic audio.

Usage:
    uv run --project backend python misc/benchmark_cpu_session_options.py
    uv run --project backend python misc/benchmark_cpu_session_options.py --quick
    python misc/benchmark_cpu_session_options.py --model path/to/model.onnx --output result.json
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

IN_SAMPLE_RATE = 16_000
CROSSFADE_SEC = 0.03
SOLA_SEARCH_SEC = 0.012
EXTRA_FRAME_SEC = 0.4
MAX_FORMANT_SHIFT = 3.0
RMVPE_THRESHOLD = np.array([0.3], dtype=np.float32)


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent.parent, Path.cwd()):
        if (parent / "modules").is_dir() or (parent / "model_dir").is_dir():
            return parent
    return Path.cwd()


def _discover_models(
    repo_root: Path,
    contentvec_arg: str | None,
    rmvpe_arg: str | None,
    model_arg: str | None,
) -> tuple[Path, Path, Path]:
    contentvec = Path(contentvec_arg) if contentvec_arg else repo_root / "modules" / "contentvec" / "contentvec-f.onnx"
    rmvpe = Path(rmvpe_arg) if rmvpe_arg else repo_root / "modules" / "rmvpe" / "rmvpe_20231006.onnx"

    if model_arg:
        rvc_model = Path(model_arg)
    else:
        candidates: list[Path] = []
        model_dir = repo_root / "model_dir"
        if model_dir.is_dir():
            candidates.extend(sorted(model_dir.rglob("*.onnx")))
        bench_fallback = repo_root / "tmp_dir" / "v3-forge-bench" / "amitaro.onnx"
        if bench_fallback.is_file():
            candidates.append(bench_fallback)
        if not candidates:
            raise FileNotFoundError(
                "No RVC .onnx model found under model_dir/. Pass --model path/to/model.onnx explicitly."
            )
        rvc_model = candidates[0]

    for label, path in (("contentvec", contentvec), ("rmvpe", rmvpe), ("rvc", rvc_model)):
        if not path.is_file():
            raise FileNotFoundError(f"Required {label} model not found: {path}")
    return contentvec, rmvpe, rvc_model


def _parse_cpu_list(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            cpus.extend(range(int(start_s), int(end_s) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _detect_windows_topology(topo: dict[str, Any]) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    relation_processor_core = 0
    relation_cache = 2
    error_insufficient_buffer = 122

    class GroupAffinity(ctypes.Structure):
        _fields_ = [
            ("Mask", ctypes.c_size_t),
            ("Group", wintypes.WORD),
            ("Reserved", wintypes.WORD * 3),
        ]

    class ProcessorRelationship(ctypes.Structure):
        _fields_ = [
            ("Flags", ctypes.c_ubyte),
            ("EfficiencyClass", ctypes.c_ubyte),
            ("Reserved", ctypes.c_ubyte * 20),
            ("GroupCount", wintypes.WORD),
            ("GroupMask", GroupAffinity * 1),
        ]

    class CacheRelationship(ctypes.Structure):
        _fields_ = [
            ("Level", ctypes.c_ubyte),
            ("Associativity", ctypes.c_ubyte),
            ("LineSize", wintypes.WORD),
            ("CacheSize", wintypes.DWORD),
            ("Type", ctypes.c_int),
            ("Reserved", ctypes.c_ubyte * 18),
            ("GroupCount", wintypes.WORD),
            ("GroupMask", GroupAffinity),
        ]

    def query(relation: int) -> bytes:
        length = wintypes.DWORD(0)
        ok = kernel32.GetLogicalProcessorInformationEx(relation, None, ctypes.byref(length))
        err = ctypes.get_last_error()
        if ok or err != error_insufficient_buffer or length.value == 0:
            raise OSError(err, f"GetLogicalProcessorInformationEx sizing failed for relation={relation}")
        buf = ctypes.create_string_buffer(length.value)
        ok = kernel32.GetLogicalProcessorInformationEx(relation, buf, ctypes.byref(length))
        if not ok:
            raise OSError(ctypes.get_last_error(), f"GetLogicalProcessorInformationEx failed for relation={relation}")
        return buf.raw[: length.value]

    def iter_records(raw: bytes) -> list[tuple[int, int]]:
        records: list[tuple[int, int]] = []
        offset = 0
        total = len(raw)
        while offset + 8 <= total:
            rel = ctypes.c_uint32.from_buffer_copy(raw, offset).value
            size = ctypes.c_uint32.from_buffer_copy(raw, offset + 4).value
            if size < 8 or offset + size > total:
                break
            records.append((rel, offset + 8))
            offset += size
        return records

    raw_cores = query(relation_processor_core)
    core_masks: list[tuple[int, int, int]] = []
    eff_classes: dict[int, int] = {}
    for rel, off in iter_records(raw_cores):
        if rel != relation_processor_core:
            continue
        pr = ProcessorRelationship.from_buffer_copy(raw_cores, off)
        eff = int(pr.EfficiencyClass)
        eff_classes[eff] = eff_classes.get(eff, 0) + 1
        core_masks.append((int(pr.GroupMask[0].Group), int(pr.GroupMask[0].Mask), eff))

    raw_caches = query(relation_cache)
    l3_domains: list[dict[str, Any]] = []
    for rel, off in iter_records(raw_caches):
        if rel != relation_cache:
            continue
        cr = CacheRelationship.from_buffer_copy(raw_caches, off)
        if int(cr.Level) != 3 or int(cr.Type) not in (0, 2):
            continue
        grp = int(cr.GroupMask.Group)
        mask = int(cr.GroupMask.Mask)
        cores_in_cache = sum(1 for cg, cm, _ in core_masks if cg == grp and (cm & mask) != 0)
        l3_domains.append(
            {
                "group": grp,
                "size_mb": round(int(cr.CacheSize) / (1024 * 1024), 2),
                "physical_cores": cores_in_cache,
            }
        )

    topo["physical_cores"] = len(core_masks)
    topo["efficiency_classes"] = {str(k): v for k, v in sorted(eff_classes.items())}
    if len(eff_classes) > 1:
        # On Windows, higher EfficiencyClass corresponds to higher-performance (P) cores.
        topo["p_cores"] = eff_classes[max(eff_classes)]
    topo["l3_domains"] = l3_domains
    if l3_domains:
        topo["physical_cores_per_l3"] = [d["physical_cores"] for d in l3_domains]

    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            topo["cpu_name"] = out.splitlines()[0].strip()
    except Exception:
        pass


def _detect_macos_topology(topo: dict[str, Any]) -> None:
    def sysctl_str(key: str) -> str | None:
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", key],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            return out or None
        except Exception:
            return None

    def sysctl_int(key: str) -> int | None:
        val = sysctl_str(key)
        return int(val) if val is not None and val.isdigit() else None

    brand = sysctl_str("machdep.cpu.brand_string")
    if brand:
        topo["cpu_name"] = brand
    logical = sysctl_int("hw.logicalcpu")
    physical = sysctl_int("hw.physicalcpu")
    if logical is not None:
        topo["os_cpu_count"] = logical
    if physical is not None:
        topo["physical_cores"] = physical

    # On Apple Silicon, perflevel0 is Performance cores and perflevel1 is Efficiency cores.
    p_name = sysctl_str("hw.perflevel0.name")
    p_cores = sysctl_int("hw.perflevel0.physicalcpu")
    e_name = sysctl_str("hw.perflevel1.name")
    e_cores = sysctl_int("hw.perflevel1.physicalcpu")
    if p_cores is not None:
        topo["perf_levels"] = {p_name or "level0": p_cores}
        if e_cores is not None:
            topo["perf_levels"][e_name or "level1"] = e_cores
            topo["p_cores"] = p_cores

    l3 = sysctl_int("hw.l3cachesize")
    l2_p = sysctl_int("hw.perflevel0.l2cachesize")
    if l3 is not None and l3 > 0:
        topo["l3_cache_mb"] = round(l3 / (1024 * 1024), 2)
    if l2_p is not None and l2_p > 0:
        topo["perflevel0_l2_cache_mb"] = round(l2_p / (1024 * 1024), 2)


def _detect_linux_topology(topo: dict[str, Any]) -> None:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf8", errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                topo["cpu_name"] = line.split(":", 1)[1].strip()
                break

    sys_cpu = Path("/sys/devices/system/cpu")
    if not sys_cpu.is_dir():
        return

    cpu_dirs = sorted(
        (d for d in sys_cpu.iterdir() if d.name.startswith("cpu") and d.name[3:].isdigit()),
        key=lambda d: int(d.name[3:]),
    )
    physical_reps: dict[tuple[str, str], int] = {}
    core_perf: dict[int, int] = {}
    l3_sets: dict[tuple[str, ...], float] = {}

    for cpu_dir in cpu_dirs:
        cpu_id = int(cpu_dir.name[3:])
        topo_dir = cpu_dir / "topology"
        pkg_file = topo_dir / "physical_package_id"
        sib_file = topo_dir / "thread_siblings_list"
        if pkg_file.is_file() and sib_file.is_file():
            pkg = pkg_file.read_text(encoding="utf8").strip()
            sibs = tuple(sorted(_parse_cpu_list(sib_file.read_text(encoding="utf8"))))
            key = (pkg, ",".join(str(s) for s in sibs))
            if key not in physical_reps:
                physical_reps[key] = cpu_id
        else:
            physical_reps[(str(cpu_id), str(cpu_id))] = cpu_id

        cap_file = cpu_dir / "cpu_capacity"
        freq_file = cpu_dir / "cpufreq" / "cpuinfo_max_freq"
        if cap_file.is_file():
            try:
                core_perf[cpu_id] = int(cap_file.read_text(encoding="utf8").strip())
            except ValueError:
                pass
        elif freq_file.is_file():
            try:
                core_perf[cpu_id] = int(freq_file.read_text(encoding="utf8").strip())
            except ValueError:
                pass

        cache_dir = cpu_dir / "cache"
        if cache_dir.is_dir():
            for idx_dir in cache_dir.glob("index*"):
                level_file = idx_dir / "level"
                type_file = idx_dir / "type"
                shared_file = idx_dir / "shared_cpu_list"
                size_file = idx_dir / "size"
                if not (level_file.is_file() and shared_file.is_file()):
                    continue
                if level_file.read_text(encoding="utf8").strip() != "3":
                    continue
                ctype = type_file.read_text(encoding="utf8").strip().lower() if type_file.is_file() else "unified"
                if ctype not in ("unified", "data"):
                    continue
                shared = tuple(str(c) for c in sorted(_parse_cpu_list(shared_file.read_text(encoding="utf8"))))
                size_mb = 0.0
                if size_file.is_file():
                    raw_size = size_file.read_text(encoding="utf8").strip().upper()
                    if raw_size.endswith("K"):
                        size_mb = round(int(raw_size[:-1]) / 1024.0, 2)
                    elif raw_size.endswith("M"):
                        size_mb = float(raw_size[:-1])
                l3_sets[shared] = size_mb

    rep_ids = sorted(physical_reps.values())
    topo["physical_cores"] = len(rep_ids)

    perf_classes: dict[int, int] = {}
    for cid in rep_ids:
        if cid in core_perf:
            perf_classes[core_perf[cid]] = perf_classes.get(core_perf[cid], 0) + 1
    if len(perf_classes) > 1:
        topo["perf_classes"] = {str(k): v for k, v in sorted(perf_classes.items())}
        topo["p_cores"] = perf_classes[max(perf_classes)]

    if l3_sets:
        rep_set = set(rep_ids)
        domains = [
            {
                "size_mb": size_mb,
                "physical_cores": sum(1 for s in shared if int(s) in rep_set),
            }
            for shared, size_mb in sorted(l3_sets.items())
        ]
        topo["l3_domains"] = domains
        topo["physical_cores_per_l3"] = [d["physical_cores"] for d in domains]


def detect_cpu_topology() -> dict[str, Any]:
    topo: dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_name": platform.processor() or "unknown",
        "python": platform.python_version(),
        "ort_version": ort.__version__,
        "os_cpu_count": os.cpu_count(),
        "physical_cores": None,
    }
    try:
        if sys.platform == "win32":
            _detect_windows_topology(topo)
        elif sys.platform == "darwin":
            _detect_macos_topology(topo)
        elif sys.platform.startswith("linux"):
            _detect_linux_topology(topo)
    except Exception as exc:
        topo["topology_error"] = f"{type(exc).__name__}: {exc}"
    return topo


def build_thread_candidates(topo: dict[str, Any]) -> list[int]:
    physical = topo.get("physical_cores") or topo.get("os_cpu_count") or 4
    candidates: set[int] = {0}
    for n in (2, 4, 6, 8, 10, 12, 16):
        if n <= physical:
            candidates.add(n)
    candidates.add(physical)
    p_cores = topo.get("p_cores")
    if isinstance(p_cores, int) and 1 <= p_cores <= physical:
        candidates.add(p_cores)
    per_l3 = topo.get("physical_cores_per_l3")
    if isinstance(per_l3, list):
        for c in per_l3:
            if isinstance(c, int) and 1 <= c <= physical:
                candidates.add(c)
    return sorted(candidates)


def calculate_window_params(chunk_ms: int, extra_sec: float = EXTRA_FRAME_SEC) -> dict[str, int]:
    chunk_sec = chunk_ms / 1000.0
    new_size = round(chunk_sec * IN_SAMPLE_RATE)
    xfade_size = round(min(chunk_sec, CROSSFADE_SEC) * IN_SAMPLE_RATE)
    sola_size = round(SOLA_SEARCH_SEC * IN_SAMPLE_RATE)
    extra_size = round(extra_sec * IN_SAMPLE_RATE)
    convert_size = new_size + xfade_size + sola_size + extra_size
    hop = 160
    rem = convert_size % hop
    if rem != 0:
        convert_size += hop - rem

    c_len = (convert_size - 80) // 320
    upscaled = c_len * 2
    npy_offset = math.floor(extra_sec * IN_SAMPLE_RATE) // 360
    base_frames = upscaled - npy_offset * 2
    output_frames = (new_size + xfade_size + sola_size) / 160.0
    formant_frames = math.ceil(output_frames * (2.0 ** (MAX_FORMANT_SHIFT / 12.0))) + 4
    target_frames = max(base_frames, formant_frames)

    # RMVPE 32-mel-frame alignment on non-extra portion (matching Forge's RMVPEOnnxPitchEstimator).
    block_samples = 32 * hop
    rmvpe_raw = new_size + xfade_size + sola_size + extra_size
    aligned = ((rmvpe_raw + hop) // block_samples) * block_samples - hop
    min_samples = block_samples - hop
    required = max(0, rmvpe_raw - extra_size)
    if aligned >= max(min_samples, required):
        rmvpe_samples = aligned
    else:
        rmvpe_samples = ((rmvpe_raw + hop + block_samples - 1) // block_samples) * block_samples - hop

    return {
        "new_size": new_size,
        "convert_size": convert_size,
        "npy_offset": npy_offset,
        "target_frames": target_frames,
        "rmvpe_samples": rmvpe_samples,
    }


def make_synthetic_speech_like_signal(num_samples: int, sample_rate: int = IN_SAMPLE_RATE) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    f0 = 180.0 + 45.0 * np.sin(2.0 * math.pi * 1.7 * t)
    phase = 2.0 * math.pi * np.cumsum(f0) / float(sample_rate)
    sig = 0.25 * np.sin(phase) + 0.15 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)
    env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 3.1 * t)
    return (sig * env).astype(np.float32)


def quantize_f0_mel_inplace(f0: np.ndarray, mel_scratch: np.ndarray, out_coarse: np.ndarray) -> None:
    f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
    scale = 254.0 / (f0_mel_max - f0_mel_min)
    np.divide(f0, 700.0, out=mel_scratch)
    np.log1p(mel_scratch, out=mel_scratch)
    mel_scratch *= 1127.0
    positive = mel_scratch > 0.0
    mel_scratch -= f0_mel_min
    mel_scratch *= scale
    mel_scratch += 1.0
    mel_scratch[~positive] = 1.0
    np.clip(mel_scratch, 1.0, 255.0, out=mel_scratch)
    np.rint(mel_scratch, out=mel_scratch)
    np.copyto(out_coarse, mel_scratch, casting="unsafe")


def make_session_options(
    intra: int,
    *,
    exec_mode: str = "sequential",
    inter: int = 0,
    allow_spinning: str | None = None,
    spin_duration_us: str | None = None,
    denormal_as_zero: bool = False,
) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = intra
    if exec_mode == "parallel":
        so.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        if inter > 0:
            so.inter_op_num_threads = inter
    else:
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if allow_spinning is not None:
        so.add_session_config_entry("session.intra_op.allow_spinning", allow_spinning)
    if spin_duration_us is not None:
        so.add_session_config_entry("session.intra_op.spin_duration_us", spin_duration_us)
    if denormal_as_zero:
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
    return so


def inspect_rvc_model(rvc_path: Path) -> dict[str, Any]:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(rvc_path), sess_options=so, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in sess.get_inputs()]
    feats_input = next(inp for inp in sess.get_inputs() if inp.name == "feats")
    emb_channels = (
        feats_input.shape[2] if len(feats_input.shape) >= 3 and isinstance(feats_input.shape[2], int) else 768
    )
    is_f0 = "pitch" in input_names and "pitchf" in input_names
    return {"emb_channels": emb_channels, "is_f0": is_f0, "input_names": input_names}


def summarize(values: list[float]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def run_pipeline_bench(
    *,
    label: str,
    contentvec_path: Path,
    rmvpe_path: Path,
    rvc_path: Path,
    rvc_meta: dict[str, Any],
    chunk_ms: int,
    intra: int,
    exec_mode: str = "sequential",
    inter: int = 0,
    allow_spinning: str | None,
    spin_duration_us: str | None,
    denormal_as_zero: bool = False,
    paced: bool,
    warmup: int,
    count: int,
) -> dict[str, Any]:
    gc.collect()
    params = calculate_window_params(chunk_ms)
    convert_size = params["convert_size"]
    rmvpe_samples = params["rmvpe_samples"]
    npy_offset = params["npy_offset"]
    target_frames = params["target_frames"]
    emb_channels = int(rvc_meta["emb_channels"])
    is_f0 = bool(rvc_meta["is_f0"])

    def build_session(path: Path) -> ort.InferenceSession:
        so = make_session_options(
            intra,
            exec_mode=exec_mode,
            inter=inter,
            allow_spinning=allow_spinning,
            spin_duration_us=spin_duration_us,
            denormal_as_zero=denormal_as_zero,
        )
        return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

    emb_sess = build_session(contentvec_path)
    pitch_sess = build_session(rmvpe_path) if is_f0 else None
    rvc_sess = build_session(rvc_path)

    emb_outputs = emb_sess.get_outputs()
    emb_output_names = [o.name for o in emb_outputs]
    preferred_names = ("units9", "unit9") if emb_channels == 256 else ("unit12", "units12")
    emb_out_name = next((name for name in preferred_names if name in emb_output_names), None)
    if emb_out_name is None:
        emb_out_name = next(
            (o.name for o in emb_outputs if len(o.shape) >= 3 and o.shape[-1] == emb_channels),
            emb_output_names[0],
        )

    signal = make_synthetic_speech_like_signal(convert_size + (warmup + count) * params["new_size"])
    p_len = np.array([target_frames], dtype=np.int64)
    sid = np.array([0], dtype=np.int64)
    pitch_buf = np.empty((1, target_frames), dtype=np.float32)
    coarse_buf = np.empty((1, target_frames), dtype=np.int64)
    mel_scratch = np.empty((1, target_frames), dtype=np.float64)
    feats_buf = np.empty((1, target_frames, emb_channels), dtype=np.float32)

    stage_times: dict[str, list[float]] = {"embedder": [], "pitch": [], "rvc": []}
    total_times: list[float] = []
    chunk_sec = chunk_ms / 1000.0
    new_size = params["new_size"]

    try:
        t_wall_start = 0.0
        t_cpu_start = 0.0
        anchor = 0.0
        for idx in range(warmup + count):
            if idx == warmup:
                anchor = time.perf_counter()
                t_wall_start = anchor
                t_cpu_start = time.process_time()
            elif idx > warmup and paced:
                target = anchor + (idx - warmup) * chunk_sec
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)

            offset = idx * new_size
            window = signal[offset : offset + convert_size]
            t0 = time.perf_counter()

            # 1. Embedder (ContentVec)
            t_e0 = time.perf_counter()
            raw_feats = emb_sess.run([emb_out_name], {"audio": window[None]})[0]
            t_e1 = time.perf_counter()

            # 2. Pitch estimator (RMVPE)
            t_p0 = t_e1
            if pitch_sess is not None:
                rmvpe_in = window[-rmvpe_samples:][None]
                raw_pitch = pitch_sess.run(["pitchf"], {"waveform": rmvpe_in, "threshold": RMVPE_THRESHOLD})[0].reshape(
                    -1
                )
            else:
                raw_pitch = None
            t_p1 = time.perf_counter()

            # 3. Trim + 2x upsample + right-align
            kept_50 = raw_feats[:, npy_offset:, :]
            upsampled = np.repeat(kept_50, 2, axis=1)
            cur = upsampled.shape[1]
            if cur >= target_frames:
                feats_in = np.ascontiguousarray(upsampled[:, cur - target_frames :, :])
            else:
                pad = target_frames - cur
                feats_buf[0, :pad, :] = upsampled[0, 0:1, :]
                np.copyto(feats_buf[0, pad:, :], upsampled[0])
                feats_in = feats_buf

            rvc_inputs: dict[str, np.ndarray] = {"feats": feats_in, "p_len": p_len, "sid": sid}
            if raw_pitch is not None:
                if raw_pitch.shape[0] >= target_frames:
                    np.copyto(pitch_buf[0], raw_pitch[raw_pitch.shape[0] - target_frames :])
                else:
                    pad_p = target_frames - raw_pitch.shape[0]
                    pitch_buf[0, :pad_p].fill(0.0)
                    np.copyto(pitch_buf[0, pad_p:], raw_pitch)
                quantize_f0_mel_inplace(pitch_buf, mel_scratch, coarse_buf)
                rvc_inputs["pitch"] = coarse_buf
                rvc_inputs["pitchf"] = pitch_buf

            # 4. RVC synthesis
            t_r0 = time.perf_counter()
            audio = rvc_sess.run(["audio"], rvc_inputs)[0]
            t_r1 = time.perf_counter()

            if idx == 0:
                assert np.isfinite(audio).all() and audio.size > 0

            if idx >= warmup:
                total_times.append((t_r1 - t0) * 1000.0)
                stage_times["embedder"].append((t_e1 - t_e0) * 1000.0)
                stage_times["pitch"].append((t_p1 - t_p0) * 1000.0)
                stage_times["rvc"].append((t_r1 - t_r0) * 1000.0)

        delta_wall = max(time.perf_counter() - t_wall_start, 1e-9)
        delta_cpu = time.process_time() - t_cpu_start
        return {
            "label": label,
            "chunk_ms": chunk_ms,
            "paced": paced,
            "intra": intra,
            "exec_mode": exec_mode,
            "inter": inter,
            "allow_spinning": allow_spinning,
            "spin_duration_us": spin_duration_us,
            "denormal_as_zero": denormal_as_zero,
            "target_frames": target_frames,
            "cpu_cores_equiv": round(delta_cpu / delta_wall, 2),
            "total": summarize(total_times),
            "stages_p50_ms": {k: round(float(np.median(v)), 2) if v else 0.0 for k, v in stage_times.items()},
        }
    finally:
        del rvc_sess, pitch_sess, emb_sess
        gc.collect()


def _spin_key(row: dict[str, Any]) -> str:
    if row["spin_duration_us"] is not None:
        return f"u{row['spin_duration_us']}"
    if row["allow_spinning"] is not None:
        return f"s{row['allow_spinning']}"
    return "-"


def print_matrix_table(candidates: list[int], rows: list[dict[str, Any]]) -> None:
    cols = ("s1", "s0", "u100")
    lookup = {(int(r["intra"]), _spin_key(r)): r for r in rows}
    print("\n### 80 ms Paced Matrix (`p50 / p99 ms (CPU cores)`)")
    print("| intra | `s1` (`allow_spinning=1`) | `s0` (`allow_spinning=0`) | `u100` (`spin_duration_us=100`) |")
    print("| :---: | :---: | :---: | :---: |")
    for intra in candidates:
        cells: list[str] = []
        for col in cols:
            r = lookup.get((intra, col))
            if r is None:
                cells.append("-")
            else:
                t = r["total"]
                cells.append(f"{t['p50_ms']:.2f} / {t['p99_ms']:.2f} ({r['cpu_cores_equiv']:.2f})")
        print(f"| {intra} | {cells[0]} | {cells[1]} | {cells[2]} |")


def print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n### {title}")
    print(
        "| Label | chunk | intra | mode | spin | daz | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | CPU cores | emb/pitch/rvc |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        t = r["total"]
        s = r["stages_p50_ms"]
        mode = f"par({r['inter']})" if r["exec_mode"] == "parallel" else "seq"
        daz = "1" if r["denormal_as_zero"] else "0"
        print(
            f"| `{r['label']}` | {r['chunk_ms']} | {r['intra']} | {mode} | {_spin_key(r)} | {daz} | "
            f"{t['p50_ms']:.2f} | {t['p95_ms']:.2f} | {t['p99_ms']:.2f} | {t['max_ms']:.2f} | "
            f"{r['cpu_cores_equiv']:.2f} | {s['embedder']:.1f}/{s['pitch']:.1f}/{s['rvc']:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU SessionOptions for VCClient Forge.")
    parser.add_argument("--contentvec", help="Path to contentvec-f.onnx")
    parser.add_argument("--rmvpe", help="Path to rmvpe_20231006.onnx")
    parser.add_argument("--model", help="Path to an RVC .onnx model")
    parser.add_argument("--output", help="Path to save JSON report")
    parser.add_argument("--quick", action="store_true", help="Run fewer iterations for a fast sanity check")
    args = parser.parse_args()

    repo_root = _find_repo_root()
    contentvec_path, rmvpe_path, rvc_path = _discover_models(repo_root, args.contentvec, args.rmvpe, args.model)
    rvc_meta = inspect_rvc_model(rvc_path)
    topo = detect_cpu_topology()
    candidates = build_thread_candidates(topo)

    print("TOPOLOGY:", json.dumps(topo, ensure_ascii=False), flush=True)
    print(
        f"MODELS: contentvec={contentvec_path.name}, rmvpe={rmvpe_path.name}, rvc={rvc_path.name} {rvc_meta}",
        flush=True,
    )
    print(f"THREAD CANDIDATES: {candidates}", flush=True)

    wm, cm = (2, 8) if args.quick else (5, 25)
    wf, cf = (2, 6) if args.quick else (4, 16)

    def run(**kwargs: Any) -> dict[str, Any]:
        res = run_pipeline_bench(
            contentvec_path=contentvec_path,
            rmvpe_path=rmvpe_path,
            rvc_path=rvc_path,
            rvc_meta=rvc_meta,
            **kwargs,
        )
        print(
            f"  done {res['label']:22s} -> p50={res['total']['p50_ms']:6.2f} ms, "
            f"p99={res['total']['p99_ms']:6.2f} ms, cpu={res['cpu_cores_equiv']:5.2f} cores",
            flush=True,
        )
        return res

    spin_specs: tuple[tuple[str | None, str | None, str], ...] = (
        ("1", None, "s1"),
        ("0", None, "s0"),
        (None, "100", "u100"),
    )

    # Full 80 ms paced intra x spin matrix (ORT_SEQUENTIAL)
    print(f"\nMatrix: 80 ms paced ({len(candidates)} intra x {len(spin_specs)} spin)", flush=True)
    matrix_80ms: list[dict[str, Any]] = []
    for intra in candidates:
        for allow_spin, spin_us, suffix in spin_specs:
            matrix_80ms.append(
                run(
                    label=f"m80_i{intra}_{suffix}",
                    chunk_ms=80,
                    intra=intra,
                    allow_spinning=allow_spin,
                    spin_duration_us=spin_us,
                    paced=True,
                    warmup=wm,
                    count=cm,
                )
            )

    best_overall = min(matrix_80ms, key=lambda r: float(r["total"]["p50_ms"]))
    best_s0 = min(
        (r for r in matrix_80ms if r["allow_spinning"] == "0"),
        key=lambda r: float(r["total"]["p50_ms"]),
    )
    best_intra = int(best_overall["intra"])
    print(
        f"  => best_overall: {best_overall['label']} (p50={best_overall['total']['p50_ms']:.2f} ms, "
        f"cpu={best_overall['cpu_cores_equiv']:.2f} cores)",
        flush=True,
    )
    print(
        f"  => best_s0:      {best_s0['label']} (p50={best_s0['total']['p50_ms']:.2f} ms, "
        f"cpu={best_s0['cpu_cores_equiv']:.2f} cores)",
        flush=True,
    )

    # Compact follow-up checks (200 ms paced + ORT_PARALLEL / denormal_as_zero spot checks)
    print(f"\nFollow-up: 200 ms paced & spot checks on best_overall ({best_overall['label']})", flush=True)
    followup: list[dict[str, Any]] = [
        run(
            label="f200_base_i0_s1",
            chunk_ms=200,
            intra=0,
            allow_spinning="1",
            spin_duration_us=None,
            paced=True,
            warmup=wf,
            count=cf,
        )
    ]
    for allow_spin, spin_us, suffix in spin_specs:
        followup.append(
            run(
                label=f"f200_i{best_intra}_{suffix}",
                chunk_ms=200,
                intra=best_intra,
                allow_spinning=allow_spin,
                spin_duration_us=spin_us,
                paced=True,
                warmup=wf,
                count=cf,
            )
        )
    followup.append(
        run(
            label="f80_best_par_e2",
            chunk_ms=80,
            intra=best_intra,
            exec_mode="parallel",
            inter=2,
            allow_spinning=best_overall["allow_spinning"],
            spin_duration_us=best_overall["spin_duration_us"],
            paced=True,
            warmup=wm,
            count=cm,
        )
    )
    followup.append(
        run(
            label="f80_best_denormal0",
            chunk_ms=80,
            intra=best_intra,
            allow_spinning=best_overall["allow_spinning"],
            spin_duration_us=best_overall["spin_duration_us"],
            denormal_as_zero=True,
            paced=True,
            warmup=wm,
            count=cm,
        )
    )

    print_matrix_table(candidates, matrix_80ms)
    print_table("80 ms Paced Matrix Details", matrix_80ms)
    print_table("Follow-up Checks (200 ms paced & spot checks)", followup)

    if args.output:
        out_path = Path(args.output)
    else:
        slug_sys = platform.system().lower() or "unknown"
        slug_mach = platform.machine().lower() or "unknown"
        out_path = repo_root / "misc" / f"cpu-bench-{slug_sys}-{slug_mach}.json"

    payload = {
        "topology": topo,
        "models": {
            "contentvec": contentvec_path.name,
            "rmvpe": rmvpe_path.name,
            "rvc": rvc_path.name,
            "rvc_meta": rvc_meta,
        },
        "thread_candidates": candidates,
        "best_overall": best_overall,
        "best_s0": best_s0,
        "quick": args.quick,
        "matrix_80ms": matrix_80ms,
        "followup": followup,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"\nSaved JSON report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
