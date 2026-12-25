"""Compare OpenVINO GPU workarounds with CPU references on local speech."""

import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import benchmark_devices_80ms as bench
import numpy as np
from benchmark_devices_80ms import p
from vcclient.device import openvino_patch as fixes
from vcclient.device import rvc_boost as boost

b = p.bench


def gpu_session(device, payload):
    so = b.ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = device.create_session(payload, so=so)[0]
    session.disable_fallback()
    assert session.get_providers()[0] == "OpenVINOExecutionProvider"
    return session


def report(label, a, y):
    assert a.shape == y.shape and np.isfinite(y).all() and np.any(y)
    print(
        label,
        a.shape,
        "max abs",
        float(abs(a - y).max()),
        "rel L2",
        float(np.linalg.norm(a - y) / np.linalg.norm(a)),
        "nonzero flips",
        np.count_nonzero((a != 0) != (y != 0)),
        flush=True,
    )


def evaluate(device, raw, patched, feeds):
    def run(sess):
        return np.concatenate([sess.run(None, f)[0].reshape(-1) for f in feeds])

    ref = run(b.session(raw, cpu_ep=True))
    old = None
    try:
        old = run(gpu_session(device, patched))
        report("patched vs CPU", ref, old)
    except Exception as exc:  # noqa: BLE001
        print("PATCHED FAILED", str(exc)[:800], flush=True)
    try:
        new = run(gpu_session(device, raw))
        report("raw vs CPU", ref, new)
        if old is not None:
            report("raw vs patched", old, new)
    except Exception as exc:  # noqa: BLE001
        print("RAW FAILED", str(exc)[:1200], flush=True)


def standard(device, windows):
    path = p.ROOT / "modules" / b.MODELS["R1"]
    feeds = [
        {"waveform": x[:, -n:], "threshold": np.array([0.3], np.float32)}
        for n in [4960, 10080]
        for x in windows
    ]
    print("RMVPE", flush=True)
    evaluate(
        device, path.read_bytes(), fixes.patch_rmvpe_model_for_openvino(path), feeds
    )
    for ms in (80, 150):
        print("RVC", ms, flush=True)
        n = b.calculate_window_params(ms)["convert_size"]
        feeds = b.synthesis_inputs([x[:, -n:] for x in windows], ms, False)
        plan = b.calculate_rvc_trim_plan(ms / 1000, 0.4, max_formant_shift=3)
        raw, trimmed = b.patch_rvc_model_for_progressive_trim(p.MODEL, plan)
        assert trimmed
        for label, payload in [
            ("patched", fixes.patch_rvc_model_for_openvino(raw)),
            ("raw", raw),
        ]:
            try:
                s = gpu_session(device, payload)
                y = np.stack([s.run(None, f)[0] for f in feeds])
                assert np.isfinite(y).all() and np.any(y)
                print(label, y.shape, "rms", np.sqrt(np.mean(y * y)), flush=True)
                del s
            except Exception as exc:  # noqa: BLE001
                print(label, "FAILED", str(exc)[:800], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--boost", nargs="+", choices=["stock", "clip", "resize", "both"]
    )
    args = parser.parse_args()
    device = next(
        d
        for d in bench.get_device_catalog()
        if d.provider == "openvino" and d.device_type == "GPU"
    )
    print(version("onnxruntime-ep-openvino"), device.name)
    speech = b.speech(
        [p.ROOT / f"misc/context-study/audio/jvs00{i}.wav" for i in (2, 3)]
    )
    windows = [
        speech[i : i + 10080][None]
        for i in np.linspace(0, len(speech) - 10080, 24, dtype=int)
    ]
    if not args.boost:
        standard(device, windows)
        return
    build = boost._build_boost_fused_file
    for label in dict.fromkeys(["stock", *args.boost]):
        print("omit", label, flush=True)

        def variant(path, *, label=label, **options):
            if label in ("stock", "resize"):
                patched = path.parent.parent / "rmvpe-clip.onnx"
                patched.write_bytes(
                    fixes.patch_rmvpe_model_for_openvino(options["pitch_path"])
                )
                options["pitch_path"] = patched
            options["apply_openvino_patch"] = label not in ("resize", "both")
            return build(path, **options)

        try:
            with (
                TemporaryDirectory() as folder,
                patch.object(boost, "BoostOnnxCacheDir", Path(folder) / "graphs"),
                patch.object(boost, "_build_boost_fused_file", variant),
            ):
                pipe, _ = bench.setup(device, "rmvpe", True)
            runner = pipe._boost_fused_runner
            histories = []
            for x in windows:
                y = runner.run(x[0, -runner.convert_size :], 0)
                assert np.any(y) and np.isfinite(y).all()
                histories.append(runner.pitchf_buffer.copy())
            pf = np.stack(histories)
            if label == "stock":
                ref = pf
            report(label, ref, pf)
            del runner, pipe
        except Exception as exc:
            if label == "stock":
                raise
            print("FAILED", label, repr(exc)[:600], flush=True)


if __name__ == "__main__":
    main()
