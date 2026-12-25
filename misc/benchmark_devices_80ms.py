"""Paced 80 ms comparison using the real device catalog, one pitch estimator per process."""

import argparse
import json
import time
from pathlib import Path

import benchmark_openvino_pipeline as p
import numpy as np
import onnx
import soxr
from vcclient.device import get_device_catalog
from vcclient.device.device_selector import _verify_device_sessions

N = 3840
WARM = 8
COUNT = 30


def setup(device, pitch, boost):
    print("Loading", device.name, pitch, boost, flush=True)
    snap = p.SessionSnapshot(
        model_id="bench",
        compute_device_id=device.id,
        chunk_sec=0.08,
        extra_frame_sec=0.4,
        pitch_estimator=pitch,
        boost_mode=boost,
        noise_gate=-100,
        enable_noise_suppression=False,
        enable_performance_monitor=False,
    )
    slot = p.RVCSlotInfo(
        slot_index=0,
        model_id="bench",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        version="v3.0",
        model_file=p.MODEL,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.08,
        pitch_estimator=pitch,
        index_ratio=0,
        formant_shift=0,
    )
    pipe = p.RVCPipeline(slot, device=device, snapshot_getter=lambda: snap)
    assert (pipe._boost_fused_runner is not None) == boost
    _verify_device_sessions(pipe, device)
    if device.is_openvino_cpu():
        expected = [175 if pitch == "rmvpe" else 72, 192]
        sessions = pipe.get_onnx_sessions()
        for session, count in zip(
            sessions[:2], [sum(expected)] if boost else expected, strict=True
        ):
            graph = onnx.load(session._model_path).graph
            assert sum(n.op_type == "DequantizeLinear" for n in graph.node) == count
    return pipe, snap


def measure(pipe, snap, chunks):
    pipe.reset_buffers()
    vc = p.VoiceChanger()
    vc.configure_for_session(
        snap,
        pipe,
        input_sample_rate=p.RATE,
        output_sample_rate=p.RATE,
        monitor_sample_rate=None,
    )
    for x in chunks[:WARM]:
        vc.convert_chunk(x)
    times, response = [], []
    start = time.perf_counter()
    for i, x in enumerate(chunks[WARM:]):
        due = start + i * 0.08
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        before = time.perf_counter()
        y, _ = vc.convert_chunk(x)
        end = time.perf_counter()
        if (
            not pipe.is_gate_open
            or len(y) != N
            or not np.isfinite(y).all()
            or not np.any(y)
        ):
            raise ValueError((i, pipe.is_gate_open, len(y), np.max(abs(y))))
        times.append((end - before) * 1000)
        response.append((end - due) * 1000)
    return {"times": times, "response": response}


def fp32_control(device, pitch):
    """Keep Boost fusion, static lengths and binding. Isolate the selective FP16 recipe."""
    from unittest.mock import patch

    from vcclient.device import rvc_boost

    def fp32(model):
        return model, 0

    with (
        patch.object(
            rvc_boost, "BoostOnnxCacheDir", p.ROOT / "tmp_dir/ov-cpu/dml-fp32-control"
        ),
        patch.object(rvc_boost, "convert_embedder_to_selective_fp16", fp32),
        patch.object(rvc_boost, "convert_rvc_to_selective_fp16", fp32),
        patch.object(rvc_boost, "convert_fcpe_to_selective_fp16", fp32),
        patch.object(rvc_boost, "_convert_rmvpe_resunet_to_fp16", fp32),
    ):
        pipe, snap = setup(device, pitch, True)
    graph = onnx.load(pipe._boost_fused_runner.cache_path).graph
    assert not any(t.data_type == onnx.TensorProto.FLOAT16 for t in graph.initializer)
    return pipe, snap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pitch", choices=["fcpe", "rmvpe"])
    parser.add_argument("--output-dir", default=p.ROOT / "tmp_dir/ov-cpu", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gpu-boost", action="store_true")
    modes.add_argument("--dml-control", action="store_true")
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
    if args.dml_control:
        prefix, configs = "dml-control80", {"dml": dml, "fp32": dml, "boost": dml}
    elif args.gpu_boost:
        prefix, configs = "gpu-boost80", {"gpu": gpu, "dml": dml}
    else:
        cpu = next(d for d in ds if d.provider == "cpu")
        ov = next(d for d in ds if d.is_openvino_cpu())
        prefix, configs = (
            "fan80",
            {"cpu": cpu, "ov": ov, "boost": ov, "gpu": gpu, "dml": dml},
        )
    speech = soxr.resample(
        p.bench.speech(
            [p.ROOT / f"misc/context-study/audio/jvs00{i}.wav" for i in (2, 3)]
        ),
        16000,
        p.RATE,
    )
    chunks = speech[: len(speech) // N * N].reshape(-1, N)
    path = args.output_dir / f"{prefix}-{pitch}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    records = []
    active = {}
    try:
        for label, device in configs.items():
            active[label] = (
                fp32_control(device, pitch)
                if label == "fp32"
                else setup(device, pitch, args.gpu_boost or label == "boost")
            )
        order = list(active)
        for block, offset in enumerate(
            np.linspace(0, len(chunks) - WARM - COUNT, 5, dtype=int)
        ):
            for label in order:
                stats = measure(
                    *active[label], chunks[offset : offset + WARM + COUNT].copy()
                )
                print(
                    block,
                    label,
                    np.round(np.percentile(stats["times"], [50, 95]), 2),
                    sum(v > 80 for v in stats["response"]),
                    flush=True,
                )
                records.append(dict(label=label, block=block, **stats))
                path.write_text(json.dumps(records))
            order = order[1:] + order[:1]
    finally:
        for pipe, _ in active.values():
            pipe.stop_pitch_worker()


if __name__ == "__main__":
    main()
