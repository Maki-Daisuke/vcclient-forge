"""Compare Arc 140V Boost providers, graph choices and idle gaps. Run from repo root."""

import argparse
import json
import time
from unittest.mock import patch

import benchmark_devices_80ms as bench
import numpy as np
import onnx
import onnxruntime as ort
from benchmark_devices_80ms import p
from vcclient.device import get_device_catalog, rvc_boost
from vcclient.device.providers import openvino as ov

ROOT = p.ROOT / "tmp_dir/ov-cpu/arc"


def build(label, gpu, dml, pitch, stock):
    if label in ("ov", "dml"):
        return bench.setup(gpu if label == "ov" else dml, pitch, True)
    if label in ("basic", "thread", "spin"):
        configure = ov.configure_openvino_session_options

        def options(so, device):
            configure(so, device)
            if label == "basic":
                so.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                )
            elif label == "spin":
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            else:
                so.intra_op_num_threads = 1

        with patch.object(ov, "configure_openvino_session_options", options):
            return bench.setup(gpu, pitch, True)
    if label == "qkv":
        convert = rvc_boost.convert_embedder_to_selective_fp16

        def packed(model):
            p.bench.pack_qkv(model.graph, 12)
            # The fused graph may use Split-18, which needs explicit sizes.
            for node in model.graph.node:
                if node.op_type == "Split" and node.input[0].endswith("packed_biased"):
                    key = node.input[0] + "_sizes"
                    model.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array([768] * 3, np.int64), key)
                    )
                    node.input.append(key)
            return convert(model)

        with (
            patch.object(rvc_boost, "BoostOnnxCacheDir", ROOT / label),
            patch.object(rvc_boost, "convert_embedder_to_selective_fp16", packed),
        ):
            return bench.setup(gpu, pitch, True)
    if label in ("swap", "stft", "ct"):
        build_file = rvc_boost._build_boost_fused_file

        def variant(path, **kw):
            if label == "swap":
                kw.update(rewrite_stft=False, promote_conv_transpose_2d=False)
            if label == "stft":
                kw.update(rewrite_stft=True)
            if label == "ct":
                kw.update(promote_conv_transpose_2d=True)
            return build_file(path, **kw)

        with (
            patch.object(rvc_boost, "BoostOnnxCacheDir", ROOT / label),
            patch.object(rvc_boost, "_build_boost_fused_file", variant),
        ):
            return bench.setup(gpu, pitch, True)

    def config(ov_device, cache_dir):
        cfg = json.loads(original(ov_device, cache_dir))
        cfg[ov_device].update(PERFORMANCE_HINT="LATENCY", NUM_STREAMS="1")
        if label == "queue":
            cfg[ov_device].update(GPU_QUEUE_PRIORITY="HIGH", GPU_QUEUE_THROTTLE="HIGH")
        return json.dumps(cfg)

    original = ov._build_openvino_load_config
    with (
        patch.object(ov, "_build_openvino_load_config", config),
        patch.object(rvc_boost, "resolve_or_build_cached_onnx", return_value=stock),
    ):
        pair = bench.setup(dml if label == "same" else gpu, pitch, True)
        assert pair[0]._boost_fused_runner.cache_path == stock
        return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pitch", choices=["fcpe", "rmvpe"])
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--name", default="compare")
    parser.add_argument("--pace-runner", action="store_true")
    args = parser.parse_args()
    pitch = args.pitch
    ds = get_device_catalog()
    gpu, dml = [
        next(
            d
            for d in ds
            if d.provider == ep and d.device_type == "GPU" and "140V" in d.name
        )
        for ep in ("openvino", "directml")
    ]
    speech = p.bench.speech(
        [p.ROOT / f"misc/context-study/audio/jvs00{i}.wav" for i in (2, 3)]
    )
    audio = p.soxr.resample(speech, 16000, p.RATE)
    chunks = audio[: len(audio) // bench.N * bench.N].reshape(-1, bench.N)
    ROOT.mkdir(exist_ok=True, parents=True)
    output = ROOT / f"{args.name}-{pitch}.json"
    active = {}
    stock = None
    for label in args.cases or [
        "ov",
        "same",
        "dml",
        "latency",
        "queue",
        "stft" if pitch == "rmvpe" else "ct",
        "swap",
    ]:
        print("build", label, flush=True)
        try:
            pair = build(label, gpu, dml, pitch, stock)
            runner = pair[0]._boost_fused_runner
            if label == "ov":
                stock = runner.cache_path
            print(label, runner.cache_path.name, flush=True)
            active[label] = pair
        except (RuntimeError, ValueError, AssertionError) as exc:
            if label == "ov":
                raise
            print("ERROR", label, str(exc)[:600], flush=True)
    order = list(active)
    runs = []
    seq = bench.WARM + bench.COUNT
    for block, offset in enumerate(np.linspace(0, len(chunks) - seq, 4, dtype=int)):
        for label in order:
            pipe, snap = active[label]
            runner = pipe._boost_fused_runner
            frames = speech[
                offset * 1280 : offset * 1280 + runner.convert_size + (seq - 1) * 1280
            ]
            if len(frames) < runner.convert_size + (seq - 1) * 1280:
                frames = speech[-(runner.convert_size + (seq - 1) * 1280) :]
            burst, pf = run_graph(runner, frames, seq, False)
            paced = run_graph(runner, frames, seq, True)[0] if args.pace_runner else []
            assert np.isfinite(pf).all() and max(pf) > 0
            cpu_start = time.process_time()
            stats = bench.measure(pipe, snap, chunks[offset : offset + seq].copy())
            stats["cpu_with_warmup_ms"] = (time.process_time() - cpu_start) * 1000 / seq
            print(
                block,
                label,
                round(np.median(burst), 2),
                np.round(np.percentile(stats["times"], [50, 95]), 2),
                flush=True,
            )
            runs.append(
                dict(block=block, label=label, burst=burst, paced=paced, pf=pf, **stats)
            )
            output.write_text(json.dumps(runs))
        order = (
            order[::-1]
            if block % 2 == 0
            else order[len(order) // 2 :] + order[: len(order) // 2]
        )
    for label in active:
        rows = [r for r in runs if r["label"] == label]
        for metric in ("burst", "paced", "times"):
            if rows[0][metric]:
                print(
                    label,
                    metric,
                    np.percentile([r[metric] for r in rows], [50, 95]).round(2),
                )
    for pipe, _ in active.values():
        pipe.stop_pitch_worker()


def run_graph(runner, frames, seq, pace):
    runner.reset_buffers()
    times = []
    pf = []
    anchor = time.perf_counter()
    for i in range(seq):
        x = frames[1280 * i : 1280 * i + runner.convert_size]
        if pace:
            delay = anchor + i * 0.08 - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        start = time.perf_counter()
        y = runner.run(x, 0)
        elapsed = (time.perf_counter() - start) * 1000
        assert np.isfinite(y).all()
        if i >= bench.WARM:
            times.append(elapsed)
            pf.extend(runner.pitchf_buffer[0, -8:].tolist())
    return times, pf


if __name__ == "__main__":
    main()
