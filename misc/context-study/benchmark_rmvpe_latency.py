"""Measure aligned RMVPE session.run latency, including input/output transfers."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--provider", choices=("CPUExecutionProvider", "CUDAExecutionProvider"), required=True)
parser.add_argument("--iterations", type=int, default=100)
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()

if args.provider not in ort.get_available_providers():
    raise RuntimeError(f"{args.provider} unavailable: {ort.get_available_providers()}")
if args.provider == "CUDAExecutionProvider" and hasattr(ort, "preload_dlls"):
    ort.preload_dlls(directory="")
options = ort.SessionOptions()
options.intra_op_num_threads = 8
if args.profile:
    options.enable_profiling = True
    options.profile_file_prefix = "misc/context-study/rmvpe-profile"
session = ort.InferenceSession(
    "modules/rmvpe/rmvpe_20231006.onnx", sess_options=options,
    providers=[args.provider] if args.provider == "CPUExecutionProvider" else [args.provider, "CPUExecutionProvider"],
)
if session.get_providers()[0] != args.provider:
    raise RuntimeError(f"Unexpected providers: {session.get_providers()}")

rate = 16000
rng = np.random.default_rng(42)
wave = rng.normal(0, 0.05, size=rate * 3).astype(np.float32)
threshold = np.array([0.3], dtype=np.float32)
if args.profile:
    session.run(["pitchf"], {"waveform": wave[:25440][None, :], "threshold": threshold})
    profile_path = session.end_profiling()
    counts = {}
    for event in json.loads(Path(profile_path).read_text()):
        provider = event.get("args", {}).get("provider")
        if provider:
            counts[provider] = counts.get(provider, 0) + 1
    print(f"Node execution counts: {counts}; profile: {profile_path}")
    raise SystemExit
results = []
for chunk in (0.1, 0.2, 0.3):
    for past in (0.0, 1.5):
        blocks = max(1, round(((chunk + past) * rate / 160 + 1) / 32))
        samples = 160 * (32 * blocks - 1)
        inputs = {"waveform": wave[:samples][None, :], "threshold": threshold}
        for _ in range(20):
            session.run(["pitchf"], inputs)
        durations = []
        for _ in range(args.iterations):
            start = time.perf_counter_ns()
            session.run(["pitchf"], inputs)
            durations.append((time.perf_counter_ns() - start) / 1_000_000)
        durations.sort()
        results.append({"chunk_sec": chunk, "target_past_sec": past, "input_sec": samples / rate,
                        "actual_past_sec": samples / rate - chunk, "mean_ms": statistics.mean(durations),
                        "median_ms": statistics.median(durations), "p95_ms": durations[math.ceil(len(durations) * .95) - 1]})
        print(json.dumps(results[-1]), flush=True)

out = {"provider": args.provider, "session_providers": session.get_providers(), "ort_version": ort.__version__,
       "threads": 8, "iterations": args.iterations, "warmup": 20, "results": results}
Path(f"misc/context-study/rmvpe-latency-{args.provider}.json").write_text(json.dumps(out, indent=2))
