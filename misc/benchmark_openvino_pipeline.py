"""Paced VoiceChanger benchmark. Run from the repository root with backend Python."""

import argparse
import json
import time
from importlib.metadata import version

import benchmark_openvino_cpu as bench
import numpy as np
import onnxruntime as ort
import soxr
from vcclient.device import DeviceConfig
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger

# ContentVec, pitch, synthesis. c = shipped CPU EP, o = OpenVINO FP32, q = OpenVINO static QDQ.
ROUTES = ("ccc", "cco", "coo", "cqo", "ooo", "qoo", "qqo")
ROOT = bench.ROOT
MODEL = next((ROOT / "model_dir").rglob("amitaro_v2_40k_e100_float.onnx"))
RATE = 48000


def build_sessions(ms, calibration, routes, pitches, *, synth_transform=None):
    n = bench.calculate_window_params(ms)["convert_size"]
    windows = [calibration[i : i + n][None] for i in np.linspace(0, len(calibration) - n, 24, dtype=int)]
    sessions = {}

    def add(stage, mode, payload):
        ort_session = bench.session(payload)
        sessions[stage, mode] = (ort_session, ort_session.get_providers(), [])

    if any(r[2] == "o" for r in routes):
        frames = bench.calculate_rvc_trim_plan(ms / 1000, 0.4, max_formant_shift=3).enc_frames
        shapes = {key: np.empty((1, frames)) for key in ("feats", "pitch", "pitchf")}
        graph = bench.prepare(MODEL, "S3", "audio", [shapes], ms, None)
        payload = graph["conv2d"]
        add("rvc", "o", synth_transform(payload, frames) if synth_transform else payload)
        del graph
    for pitch in pitches:
        if all(r[1] == "c" for r in routes):
            continue
        if pitch == "rmvpe":
            _, length = bench.compute_rmvpe_window_spec(n, 0.4)
            feeds = [{"waveform": x[:, -length:], "threshold": np.array([0.3], np.float32)} for x in windows]
            prefix = "/rmvpe/model/unet/decoder/"
            key = "R1"
        else:
            feeds = [{"audio": x[:, :, None]} for x in windows]
            prefix = "/model/net/encoder_layers."
            key = "F1"
        fixed = bench.prepare(ROOT / "modules" / bench.MODELS[key], key, None, feeds, ms, None)["fixed"]
        if any(r[1] == "o" for r in routes):
            add(pitch, "o", fixed)
        if any(r[1] == "q" for r in routes):
            add(pitch, "q", bench.quantized(fixed, feeds, prefix))
    if any(r[0] != "c" for r in routes):
        emb = bench.prepare(ROOT / "modules" / bench.MODELS["C1"], "C1", "unit12", [], ms, None)["pruned"]
        if any(r[0] == "o" for r in routes):
            add("embedder", "o", emb)
        if any(r[0] == "q" for r in routes):
            add("embedder", "q", bench.quantized(emb, [{"audio": x} for x in windows], "/hubert/encoder/layers."))
    return sessions


class BenchDevice(DeviceConfig):
    """Route only session creation. Keep Forge's normal CPU parallelism and CPU fallback controls."""

    route: str
    sessions: dict

    def create_session(self, model_payload, patch_type=None, so=None, **kwargs):
        mode = self.route[{"embedder": 0, "rmvpe": 1, "fcpe": 1, "rvc": 2}[patch_type]]
        key = (patch_type, mode)
        if key not in self.sessions:
            if mode != "c":
                raise ValueError(key)
            self.sessions[key] = super().create_session(model_payload, patch_type, so, **kwargs)
        return self.sessions[key]


def run_block(ms, pitch, route, sessions, chunks, warmup, *, fused=None, history=None, capture=None):
    sec = ms / 1000
    snap = SessionSnapshot(
        model_id="bench",
        chunk_sec=sec,
        extra_frame_sec=0.4,
        pitch_estimator=pitch,
        boost_mode=fused is not None,
        enable_noise_suppression=False,
        noise_gate=-100,
        enable_performance_monitor=False,
    )
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="bench",
        voice_changer_type="RVC",
        inferencer_type="onnxRVC",
        version="v3.0",
        model_file=MODEL,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=sec,
        pitch_estimator=pitch,
        index_ratio=0,
        formant_shift=0,
    )
    device = BenchDevice(
        id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU", route=route, sessions=sessions
    )
    if fused is None:
        pipe = RVCPipeline(slot, device=device, snapshot_getter=lambda: snap)
    else:
        # Only substitute the benchmark's precompiled CPU recipe during construction.
        from unittest.mock import patch

        with patch(f"{RVCPipeline.__module__}.try_build_boost_fused_runner", return_value=fused):
            pipe = RVCPipeline(slot, device=device, snapshot_getter=lambda: snap)
        assert pipe._boost_fused_runner is fused and pipe.boost_mode and not pipe._parallel_pitch_enabled
    sessions.update(device.sessions)
    vc = VoiceChanger()
    try:
        vc.configure_for_session(snap, pipe, input_sample_rate=RATE, output_sample_rate=RATE, monitor_sample_rate=None)
        assert pipe.needs_crossfade()
        if fused is None:
            assert pipe._parallel_pitch_enabled and not pipe.boost_mode
            for mode, stage in zip(route, [pipe.embedder, pipe.pitch_estimator, pipe.rvc], strict=True):
                assert stage.onnx_session.get_providers()[0] == (
                    "CPUExecutionProvider" if mode == "c" else "OpenVINOExecutionProvider"
                )
        else:
            assert fused.onnx_session.get_providers()[0] == "OpenVINOExecutionProvider"
        latency = []
        response = []
        outputs = []
        for i, x in enumerate(chunks):
            if i == warmup:
                anchor = time.perf_counter()
                cpu_start = time.process_time()
            if i >= warmup:
                due = anchor + (i - warmup) * sec
                delay = due - time.perf_counter()
                if delay > 0 and capture is None:
                    time.sleep(delay)
            start = time.perf_counter()
            y, _ = vc.convert_chunk(x)
            end = time.perf_counter()
            if i >= warmup and ((capture is None and not pipe.is_gate_open) or y.size != x.size):
                raise RuntimeError((pipe.is_gate_open, y.size, x.size))
            if i >= warmup:
                latency.append((end - start) * 1000)
                response.append((end - due) * 1000)
                outputs.append(y.copy())
                if history is not None:
                    history.append(pipe.pitchf_buffer.copy())
        cpu_ms = 1000 * (time.process_time() - cpu_start) / len(latency)
        output = np.stack(outputs)
        if not np.isfinite(output).all() or not np.any(output):
            raise RuntimeError("Invalid audio")
        if capture is not None:
            capture.append(output.flatten())
        stats = bench.summarize(latency)
        stats.update(
            route=route,
            pitch=pitch,
            ms=ms,
            cpu_ms=round(cpu_ms, 2),
            over=sum(x > ms for x in latency),
            missed=sum(x > ms for x in response),
            max_lag_ms=round(max(0, max(response) - ms), 2),
        )
        print(ms, pitch, route, stats["p50_ms"], stats["p95_ms"], stats["over"], stats["missed"], flush=True)
        return dict(**stats, times=latency, response=response)
    finally:
        pipe.stop_pitch_worker()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", nargs="+", type=int, choices=[100, 150], default=[100, 150])
    parser.add_argument("--routes", nargs="+", choices=(*ROUTES, "qco"), default=ROUTES)
    parser.add_argument("--pitch", nargs="+", choices=["rmvpe", "fcpe"], default=["rmvpe", "fcpe"])
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Rotate routes across short blocks to balance order within each pitch estimator",
    )
    parser.add_argument("--name", default="pipeline")
    args = parser.parse_args()
    bench.ov.setup_openvino_runtime()
    dev = bench.ov.find_openvino_ep_device(preferred_ov_device="CPU")
    if dev is None:
        parser.error("OpenVINO CPU unavailable")
    audio = [ROOT / f"misc/context-study/audio/jvs00{i}.wav" for i in (1, 2, 3)]
    cal = bench.speech(audio[:1])
    speech = soxr.resample(bench.speech(audio[1:]), 16000, RATE)
    if args.count < 1 or args.warmup < 1:
        parser.error("Use at least one timed and one warmup chunk")
    for ms in args.chunks:
        path = ROOT / f"tmp_dir/ov-cpu/{args.name}-{ms}.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        result = {
            "cpu": dev.ep_metadata["FULL_DEVICE_NAME"],
            "ort": ort.__version__,
            "ov": version("onnxruntime-ep-openvino"),
            "args": vars(args),
            "runs": [],
        }
        size = ms * RATE // 1000
        sessions = build_sessions(ms, cal, args.routes, args.pitch)
        last = len(speech) - (args.count + args.warmup) * size
        if last < 0:
            parser.error("Insufficient evaluation speech")
        order = [(pitch, route) for route in args.routes for pitch in args.pitch]
        blocks = [(0, order), (last, order[::-1])]
        if args.rotate:
            blocks = []
            for i, offset in enumerate(np.linspace(0, last, len(args.routes), dtype=int)):
                routes = args.routes[i:] + args.routes[:i]
                pitches = args.pitch[::-1] if i % 2 else args.pitch
                blocks.append((offset, [(p, r) for r in routes for p in pitches]))
        for offset, sequence in blocks:
            chunks = speech[offset : offset + size * (args.count + args.warmup)].reshape(-1, size)
            for pitch, route in sequence:
                result["runs"].append(run_block(ms, pitch, route, sessions, chunks, args.warmup))
                path.write_text(json.dumps(result, indent=2))
        sessions.clear()


if __name__ == "__main__":
    main()
