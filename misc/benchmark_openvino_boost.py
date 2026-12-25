"""Compare OpenVINO CPU Boost with parallel sessions. Run from the repository root."""

import argparse
import json
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import benchmark_openvino_cpu as b
import numpy as np
import onnx
import soxr
from benchmark_openvino_pipeline import MODEL, RATE, ROOT, run_block
from vcclient.device.rvc_boost import BoostFusedRunner, _build_boost_fused_file


def build(ms, pitch, qdq, cal, tmp):
    n = b.calculate_window_params(ms)["convert_size"]
    windows = [cal[i : i + n][None] for i in np.linspace(0, len(cal) - n, 24, dtype=int)]
    emb_path = ROOT / "modules" / b.MODELS["C1"]
    pitch_path = ROOT / "modules" / b.MODELS["R1" if pitch == "rmvpe" else "F1"]
    emb = b.prepare(emb_path, "C1", "unit12", [], ms, None)["pruned"]
    if pitch == "rmvpe":
        _, length = b.compute_rmvpe_window_spec(n, 0.4)
        feeds = [{"waveform": x[:, -length:], "threshold": np.array([0.3], np.float32)} for x in windows]
        prefix = "/rmvpe/model/unet/decoder/"
    else:
        feeds = [{"audio": x[:, :, None]} for x in windows]
        prefix = "/model/net/encoder_layers."
    f0 = b.prepare(pitch_path, "R1", None, feeds, ms, None)["fixed"]
    if qdq:
        emb = b.quantized(emb, [{"audio": x} for x in windows], "/hubert/encoder/layers.")
        f0 = b.quantized(f0, feeds, prefix)
    sessions = {}

    def add(key, payload):
        s = b.session(payload)
        sessions[key] = (s, s.get_providers(), [])

    mode = "q" if qdq else "o"
    add(("embedder", mode), emb)
    add((pitch, mode), f0)
    static = onnx.load_model_from_string(emb)
    static.graph.input[0].type.tensor_type.shape.dim[1].dim_value = n
    add(("fixed", mode), static.SerializeToString())
    del static
    if pitch == "fcpe":
        m = onnx.load_model_from_string(f0)
        # Match the builder's best-effort rewrite. QDQ can hide the preceding Conv.
        count = b.rewrite_fcpe_splits_to_slices(m.graph)
        print("FCPE splits rewritten", count, flush=True)
        if count:
            add(("sliced", mode), m.SerializeToString())
        else:
            sessions["sliced", mode] = sessions[pitch, mode]
    emb_path = tmp / "embedder.onnx"
    pitch_path = tmp / "pitch.onnx"
    emb_path.write_bytes(emb)
    pitch_path.write_bytes(f0)
    del emb, f0
    for shift, key in [(3, "standard"), (0, "trim")]:
        plan = b.calculate_rvc_trim_plan(ms / 1000, 0.4, max_formant_shift=shift)
        print(key, plan, flush=True)
        payload, trimmed = b.patch_rvc_model_for_progressive_trim(MODEL, plan)
        assert trimmed
        model = onnx.load_model_from_string(payload)
        for inp in model.graph.input:
            if inp.name in ("feats", "pitch", "pitchf"):
                inp.type.tensor_type.shape.dim[1].dim_value = plan.enc_frames
        if b.rewrite_1d_conv_transpose_to_2d(model.graph) != 4:
            raise ValueError("Upsampler count")
        add(key, model.SerializeToString())
        del model, payload
    out = tmp / "boost.onnx"
    start = time.perf_counter()
    up, samples = _build_boost_fused_file(
        out,
        embedder_path=emb_path,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=pitch_path,
        pitch_estimator_type=pitch,
        rvc_path=MODEL,
        is_f0=True,
        convert_size=n,
        hop_frames=ms // 10,
        extra_frame_sec=0.4,
        trim_plan=plan,
        formant_shift=0,
        apply_openvino_patch=False,
        bake_p_len=True,
        promote_conv_transpose_2d=True,
    )
    onnx.checker.check_model(str(out))
    s = b.session(out)
    print("Boost ready", s.get_providers(), flush=True)
    runner = BoostFusedRunner(
        session=s,
        providers_list=s.get_providers(),
        provider_options=[],
        cache_path=out,
        convert_size=n,
        enc_frames=plan.enc_frames,
        up_frames=up,
        out_samples=samples,
        is_f0=True,
        bake_p_len=True,
    )
    return sessions, runner, round(time.perf_counter() - start, 2)


def run(args, ms, pitch, cal, speech, tmp):
    sessions, runner, build_s = build(ms, pitch, args.qdq, cal, tmp)
    route = "qqo" if args.qdq else "ooo"
    result = dict(
        ms=ms,
        pitch=pitch,
        route=route,
        build_s=build_s,
        runs=[],
        ort=b.ort.__version__,
        plugin=version("onnxruntime-ep-openvino"),
        args=vars(args),
    )
    modes = ["standard", "trim", "boost"]
    size = ms * RATE // 1000
    last = len(speech) - (args.count + args.warmup) * size
    assert last >= 0
    for i, offset in enumerate(np.linspace(0, last, args.blocks, dtype=int)):
        chunks = speech[offset : offset + (args.count + args.warmup) * size].reshape(-1, size)
        histories = {}
        for label in modes:
            staged = sessions.copy()
            staged["rvc", "o"] = sessions["standard" if label == "standard" else "trim"]
            if label == "trim":
                staged["embedder", route[0]] = sessions["fixed", route[0]]
                if pitch == "fcpe":
                    staged[pitch, route[1]] = sessions["sliced", route[1]]
            history = []
            stats = run_block(
                ms,
                pitch,
                route,
                staged,
                chunks,
                args.warmup,
                fused=runner if label == "boost" else None,
                history=history,
            )
            histories[label] = np.stack(history)
            result["runs"].append(dict(block=i, label=label, **stats))
            print(label, flush=True)
        a, c = histories["trim"], histories["boost"]
        print("F0", a.shape, c.shape, np.max(np.abs(a - c)), flush=True)
        result.setdefault("pitch_check", []).append(b.quality("R", a, c))
        modes = modes[1:] + modes[:1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, nargs="+", default=[100, 150], choices=[100, 150])
    parser.add_argument("--pitch", nargs="+", default=["rmvpe", "fcpe"], choices=["rmvpe", "fcpe"])
    parser.add_argument("--qdq", action="store_true")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--name", default="boost")
    args = parser.parse_args()
    if min(args.blocks, args.count, args.warmup) < 1:
        parser.error("Use positive counts")
    b.ov.setup_openvino_runtime()
    paths = [ROOT / f"misc/context-study/audio/jvs00{i}.wav" for i in (1, 2, 3)]
    cal = b.speech(paths[:1])
    speech = soxr.resample(b.speech(paths[1:]), 16000, RATE)
    for ms in args.chunks:
        for pitch in args.pitch:
            with tempfile.TemporaryDirectory() as tmp:
                result = run(args, ms, pitch, cal, speech, Path(tmp))
            path = ROOT / f"tmp_dir/ov-cpu/{args.name}-{ms}-{pitch}-{result['route']}.json"
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
