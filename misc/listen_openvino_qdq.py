"""Render matched OpenVINO CPU listening samples from the local JVS recordings."""

from unittest.mock import patch

import benchmark_openvino_pipeline as p
import numpy as np
import onnx
import soundfile as sf
import soxr
from vcclient.device.ort_runner import OrtSingleOutputRunner

b = p.bench
out = p.ROOT / "tmp_dir/ov-cpu/listen"
routes = ("ooo", "qqo", "qoo", "oqo")
pitches = ("fcpe", "rmvpe")


def main():
    out.mkdir(parents=True, exist_ok=True)
    b.ov.setup_openvino_runtime()
    paths = [p.ROOT / f"misc/context-study/audio/jvs00{i}.wav" for i in (1, 2, 3)]
    specs = {}

    def expose_noise(payload, frames):
        model = onnx.load_model_from_string(payload)
        g = model.graph
        nodes = [n for n in g.node if n.op_type in ("RandomNormalLike", "RandomUniformLike")]
        assert len(nodes) == 3
        for n in nodes:
            g.output.append(onnx.helper.make_tensor_value_info(n.output[0], onnx.TensorProto.FLOAT, None))
        probe = b.session(model.SerializeToString(), cpu_ep=True)
        feed = dict(
            feats=np.zeros((1, frames, 768), np.float32),
            p_len=np.array([frames], np.int64),
            pitch=np.ones((1, frames), np.int64),
            pitchf=np.zeros((1, frames), np.float32),
            sid=np.array([0], np.int64),
        )
        values = probe.run([n.output[0] for n in nodes], feed)
        del g.output[-len(nodes) :]
        del g.value_info[:]
        for n, value in zip(nodes, values, strict=True):
            name = n.output[0]
            specs[name] = (n.op_type, value.shape)
            g.input.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, value.shape))
            g.node.remove(n)
        b.prune_dead_nodes(g)
        return model.SerializeToString()

    sessions = p.build_sessions(150, b.speech(paths[:1]), routes, pitches, synth_transform=expose_noise)
    original = OrtSingleOutputRunner.run

    def replay(self, session, output_name, inputs):
        if session is sessions["rvc", "o"][0]:
            for key, (kind, shape) in specs.items():
                sample = rng.standard_normal if kind == "RandomNormalLike" else rng.random
                inputs[key] = sample(shape, dtype=np.float32)
        return original(self, session, output_name, inputs)

    size = p.RATE * 150 // 1000
    with patch.object(OrtSingleOutputRunner, "run", replay):
        for i, path in enumerate(paths[1:], 2):
            x = soxr.resample(b.speech([path]), 16000, p.RATE)
            chunks = np.pad(x, (0, (-len(x)) % size + size * 2)).reshape(-1, size)
            chunks = np.vstack([chunks[:1], chunks])
            for pitch in pitches:
                audio = {}
                for route in (*routes, "ooo"):
                    rng = np.random.default_rng(i)
                    capture = []
                    p.run_block(150, pitch, route, sessions, chunks.copy(), 1, capture=capture)
                    y = capture[0]
                    if route in audio:
                        print("repeat max", np.max(np.abs(audio[route] - y)))
                        np.testing.assert_allclose(audio[route], y, rtol=0, atol=1e-5)
                    audio[route] = y
                gain = 0.89 / max(np.max(np.abs(y)) for y in audio.values())
                for route, y in audio.items():
                    sf.write(out / f"{i}-{pitch}-{route}.wav", gain * y, p.RATE)
                gap = np.zeros(p.RATE // 2, dtype=np.float32)
                sf.write(out / f"{i}-{pitch}-AB.wav", gain * np.concatenate([audio["ooo"], gap, audio["qqo"]]), p.RATE)


if __name__ == "__main__":
    main()
