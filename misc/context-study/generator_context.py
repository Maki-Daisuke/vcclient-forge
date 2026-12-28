"""Compare generator context lengths with fixed upstream features and pitch."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly, stft

parser = argparse.ArgumentParser()
parser.add_argument("--generator-provider", choices=("CUDAExecutionProvider", "CPUExecutionProvider"),
                    default="CUDAExecutionProvider")
parser.add_argument("--timing-only", action="store_true")
parser.add_argument("--extended-timing", action="store_true")
parser.add_argument("--inspect-input", action="store_true")
parser.add_argument("--verify-execution", action="store_true")
parser.add_argument("--save-audio", action="store_true")
args = parser.parse_args()
if args.extended_timing and not args.timing_only:
    parser.error("--extended-timing requires --timing-only")

ort.preload_dlls(directory="")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 8
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise RuntimeError("CUDAExecutionProvider unavailable")
content = ort.InferenceSession("modules/contentvec/contentvec-f.onnx", opts, providers=providers)
pitch_model = ort.InferenceSession("modules/rmvpe/rmvpe_20231006.onnx", opts, providers=providers)
generator = ort.InferenceSession("model_dir/3/amitaro_v2_40k_e100_float.onnx", opts,
                                 providers=[args.generator_provider, "CPUExecutionProvider"]
                                 if args.generator_provider == "CUDAExecutionProvider" else ["CPUExecutionProvider"])
for session in (content, pitch_model):
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"Unexpected providers: {session.get_providers()}")
if generator.get_providers()[0] != args.generator_provider:
    raise RuntimeError(f"Unexpected generator providers: {generator.get_providers()}")

chunk_frames = 10
extras = (0, 10, 20, 50, 100, 200)
reference_extra = 200
records = []
timing_inputs = None


def run_generator(generator_session, features, pitch, coarse_pitch, extra):
    frames = chunk_frames + extra
    inputs = {"feats": features[:, -frames:, :].astype(np.float32), "p_len": np.array([frames], np.int64),
              "pitch": coarse_pitch[:, -frames:], "pitchf": pitch[:, -frames:], "sid": np.array([0], np.int64)}
    start = time.perf_counter()
    output = generator_session.run(["audio"], inputs)[0].reshape(-1)[-4000:]
    return output, (time.perf_counter() - start) * 1000


for path in sorted(Path("misc/context-study/audio").glob("*.wav")):
    if args.timing_only and path.name != "jvs001.wav":
        continue
    audio, rate = sf.read(path, dtype="float32")
    audio = resample_poly(audio, 16000, rate).astype(np.float32)
    for end_sec in (5.5, 6.0, 6.5, 7.0):
        if args.timing_only and end_sec != 6.0:
            continue
        end = round(end_sec * 16000)
        if end > len(audio):
            continue
        # All conditions use exactly the same 5.11-second analysis window.
        length = 160 * (32 * 16 - 1)
        waveform = audio[end - length:end][None, :]
        features = content.run(["unit12"], {"audio": waveform})[0]
        features = np.repeat(features, 2, axis=1)
        f0 = pitch_model.run(["pitchf"], {"waveform": waveform, "threshold": np.array([0.3], dtype=np.float32)})[0]
        frames = min(features.shape[1], f0.shape[1])
        features = features[:, -frames:, :]
        f0 = f0[:, -frames:].astype(np.float32)
        mel_min = 1127 * np.log(1 + 50 / 700)
        mel_max = 1127 * np.log(1 + 1100 / 700)
        mel = 1127 * np.log(1 + f0 / 700)
        mel = np.where(mel > 0, (mel - mel_min) * 254 / (mel_max - mel_min) + 1, 1)
        coarse = np.rint(np.clip(mel, 1, 255)).astype(np.int64)

        if path.name == "jvs001.wav" and end_sec == 6.0:
            timing_inputs = (features, f0, coarse)

        if args.timing_only:
            continue

        ref, _ = run_generator(generator, features, f0, coarse, reference_extra)
        def spectrum(x):
            return np.abs(stft(x, fs=40000, nperseg=1024, noverlap=624, boundary=None)[2])
        ref_spec = spectrum(ref)
        floor = max(float(ref_spec.max()) * 0.001, 1e-8)
        def distance(x):
            return float(np.mean(np.abs(20 * np.log10(np.maximum(spectrum(x), floor)) -
                                        20 * np.log10(np.maximum(ref_spec, floor)))))
        for extra in extras:
            out, _ = run_generator(generator, features, f0, coarse, extra)
            records.append({"file": path.name, "end_sec": end_sec, "extra_sec": extra / 100,
                            "repeat_reference": extra == reference_extra, "spectral_db_difference": distance(out),
                            "output_rms": float(np.sqrt(np.mean(ref ** 2)))})
    print(f"Completed {path.name}", flush=True)
result = {"model": "model_dir/3/amitaro_v2_40k_e100_float.onnx", "provider": generator.get_providers(),
          "note": "Exploratory; 100 ms raw generator tail, fixed 5.11 s upstream window, per-bin log spectral difference.",
          "records": records}
for extra in extras:
    rows = [r for r in records if r["extra_sec"] == extra / 100]
    if rows:
        print(f"extra={extra / 100:.1f}s n={len(rows)} spectral difference={np.mean([r['spectral_db_difference'] for r in rows]):.3f}dB")

# Time each shape after warmup using the explicitly selected input window.
if timing_inputs is None:
    raise RuntimeError("Timing input jvs001.wav at 6.0 seconds was not found")
timings = []
timing_extras = (0, 50, 100, 200, 300, 400, 500, 600, 800, 1000) if args.extended_timing else extras
if args.extended_timing:
    # Repeat the same extracted features and pitch to create longer timing inputs.
    repeats = int(np.ceil((chunk_frames + max(timing_extras)) / timing_inputs[0].shape[1]))
    timing_inputs = (np.tile(timing_inputs[0], (1, repeats, 1)),
                     np.tile(timing_inputs[1], (1, repeats)), np.tile(timing_inputs[2], (1, repeats)))
if args.inspect_input:
    for extra in timing_extras:
        n = chunk_frames + extra
        feat = timing_inputs[0][:, -n:, :]
        pitch = timing_inputs[1][:, -n:]
        print(json.dumps({"input_sec": n / 100, "shape": feat.shape,
                          "feature_zero_fraction": float(np.mean(feat == 0)),
                          "feature_near_zero_fraction": float(np.mean(np.abs(feat) < 1e-6)),
                          "feature_mean_abs": float(np.mean(np.abs(feat))),
                          "pitch_zero_fraction": float(np.mean(pitch == 0))}), flush=True)
    raise SystemExit
if args.verify_execution:
    for _ in range(10):
        run_generator(generator, *timing_inputs, 300)
    verification_times = [run_generator(generator, *timing_inputs, 300)[1] for _ in range(30)]
    profile_options = ort.SessionOptions()
    profile_options.intra_op_num_threads = 8
    profile_options.enable_profiling = True
    profile_options.profile_file_prefix = "misc/context-study/generator-profile"
    profiled = ort.InferenceSession("model_dir/3/amitaro_v2_40k_e100_float.onnx", profile_options,
                                    providers=[args.generator_provider, "CPUExecutionProvider"])
    frames = 310
    features, f0, coarse = timing_inputs
    model_inputs = {"feats": features[:, -frames:, :].astype(np.float32), "p_len": np.array([frames], np.int64),
                    "pitch": coarse[:, -frames:], "pitchf": f0[:, -frames:], "sid": np.array([0], np.int64)}
    output = profiled.run(["audio"], model_inputs)[0]
    if args.save_audio:
        sf.write("misc/context-study/generator-output-3.1s.wav", output.reshape(-1), 40000)
        sf.write("misc/context-study/generator-input-3.1s.wav", waveform[0, -49600:], 16000)
    profile_file = profiled.end_profiling()
    provider_counts = {}
    for event in json.loads(Path(profile_file).read_text()):
        provider = event.get("args", {}).get("provider")
        if provider:
            provider_counts[provider] = provider_counts.get(provider, 0) + 1
    print(json.dumps({"input_frames": frames, "output_shape": output.shape,
                      "output_rms": float(np.sqrt(np.mean(output ** 2))),
                      "output_peak": float(np.max(np.abs(output))), "provider_node_events": provider_counts,
                      "median_ms": float(np.median(verification_times)),
                      "p95_ms": float(np.quantile(verification_times, 0.95)),
                      "profile": profile_file}), flush=True)
    raise SystemExit
for extra in timing_extras:
    for _ in range(10):
        run_generator(generator, *timing_inputs, extra)
    samples = [run_generator(generator, *timing_inputs, extra)[1] for _ in range(30)]
    timings.append({"extra_sec": extra / 100, "median_ms": float(np.median(samples)),
                    "p95_ms": float(np.quantile(samples, 0.95))})
    print(f"timing extra={extra / 100:.1f}s median={np.median(samples):.1f}ms", flush=True)
result["warmed_timings"] = timings
result["timing_input"] = {"file": "jvs001.wav", "end_sec": 6.0, "warmup_runs": 10, "measured_runs": 30}
result["timing_input"]["features_repeated_for_length"] = args.extended_timing
output_file = ("generator-context-cuda-extended-timing.json" if args.extended_timing else
               "generator-context-cpu-timing.json" if args.timing_only else "generator-context.json")
Path("misc/context-study", output_file).write_text(json.dumps(result, indent=2))
