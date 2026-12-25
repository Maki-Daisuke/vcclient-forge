"""Run from repo root with backend Python. Example: python misc/benchmark_openvino_cpu.py C1 H1"""

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import soxr
from benchmark_cpu_session_options import (
    calculate_window_params,
    quantize_f0_mel_inplace,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from vcclient.device.openvino_patch import patch_rvc_model_for_openvino
from vcclient.device.providers import cpu
from vcclient.device.providers import openvino as ov
from vcclient.device.rvc_boost import (
    compute_rmvpe_window_spec,
    fold_fcpe_squeeze_if,
    prune_dead_nodes,
    rewrite_1d_conv_transpose_to_2d,
    rewrite_fcpe_splits_to_slices,
    rewrite_stft_nodes_to_conv1d,
)
from vcclient.device.rvc_trim_patch import (
    calculate_rvc_trim_plan,
    patch_rvc_model_for_progressive_trim,
)

MODELS = {
    "C1": "contentvec/contentvec-f.onnx",
    "H1": "rinna_hubert/rinna_hubert_base-f.onnx",
    "R1": "rmvpe/rmvpe_20231006.onnx",
    "F1": "fcpe/fcpe.onnx",
    "S1": None,
}
MODELS.update({k[0] + r: v for k, v in MODELS.items() for r in ("2", "3", "4")})
MODELS["S5"] = None
MODELS["H2Q"] = MODELS["H1"]
MODELS["H4F"] = MODELS["H1"]
CONFIG = {
    "CPU": {
        "PERFORMANCE_HINT": "LATENCY",
        "EXECUTION_MODE_HINT": "ACCURACY",
        "NUM_STREAMS": "1",
    }
}


def speech(paths):
    clips = []
    for path in paths:
        samples, rate = sf.read(path, dtype="float32")
        if samples.ndim != 1:
            raise ValueError(f"Expected mono speech: {path}")
        clips.append(soxr.resample(samples, rate, 16000))
    return np.concatenate(clips)


def session(payload, profile=None, *, cpu_ep=False):
    options = ort.SessionOptions()
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = profile
    if cpu_ep:
        cpu.configure_cpu_session_options(options)
        return ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    device = ov.find_openvino_ep_device(preferred_ov_device="CPU")
    options.add_provider_for_devices([device], {"load_config": json.dumps(CONFIG)})
    runner = ort.InferenceSession(payload, options)
    runner.disable_fallback()
    if device.ep_name not in runner.get_providers():
        raise RuntimeError(runner.get_providers())
    return runner


def pack_qkv(graph, layers):
    """Combine equal-width attention projections in the local HuBERT exports."""
    nodes = {n.name: n for n in graph.node}
    weights = {v.name: v for v in graph.initializer}
    for i in range(layers):
        prefix = f"/hubert/encoder/layers.{i}/attention/"
        mm = [nodes[f"{prefix}{q}_proj/MatMul"] for q in "qkv"]
        adds = [nodes[f"{prefix}{q}_proj/Add"] for q in "qkv"]
        x = mm[0].input[0]
        for m, a in zip(mm, adds, strict=True):
            if (
                m.input[0] != x
                or a.input[1] != m.output[0]
                or sum(m.output[0] in n.input for n in graph.node) != 1
                or list(weights[m.input[1]].dims) != [768, 768]
                or list(weights[a.input[0]].dims) != [768]
            ):
                raise ValueError(f"Unexpected projection: {m.name}")
        w, b, raw, biased = [prefix + "packed_" + s for s in ("w", "b", "raw", "biased")]
        for names, dest in (([m.input[1] for m in mm], w), ([a.input[0] for a in adds], b)):
            packed = np.concatenate([onnx.numpy_helper.to_array(weights[k]) for k in names], axis=-1)
            graph.initializer.append(onnx.numpy_helper.from_array(packed, dest))
        pos = next(j for j, n in enumerate(graph.node) if n.name == mm[0].name)
        for a in adds:
            graph.node.remove(a)
        graph.node.insert(pos, onnx.helper.make_node("MatMul", [x, w], [raw]))
        graph.node.insert(pos + 1, onnx.helper.make_node("Add", [raw, b], [biased]))
        graph.node.insert(pos + 2, onnx.helper.make_node("Split", [biased], [a.output[0] for a in adds], axis=-1))
    prune_dead_nodes(graph)


def fuse_layer_norm(graph):
    """Match the exact last-axis population variance pattern in the rinna export."""
    weights = {v.name: v for v in graph.initializer}
    pattern = "ReduceMean Sub Pow ReduceMean Add Sqrt Div Mul Add".split()
    count = 0
    for i in reversed(range(len(graph.node) - 8)):
        block = graph.node[i : i + 9]
        if [n.op_type for n in block] != pattern:
            continue
        mean, sub, pow2, var, add, sqrt, div, mul, bias = block
        x = mean.input[0]
        if any(
            {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute} != {"axes": [-1]} for n in (mean, var)
        ):
            raise ValueError("Unexpected reduction axes")
        expected = [
            [x, mean.output[0]],
            [sub.output[0], pow2.input[1]],
            [pow2.output[0]],
            [var.output[0], add.input[1]],
            [add.output[0]],
            [sub.output[0], sqrt.output[0]],
            [div.output[0], mul.input[1]],
            [mul.output[0], bias.input[1]],
        ]
        if [list(n.input) for n in block[1:]] != expected or onnx.numpy_helper.to_array(
            weights[pow2.input[1]]
        ).item() != 2:
            raise ValueError("Unexpected LayerNorm pattern")
        eps = onnx.numpy_helper.to_array(weights[add.input[1]]).item()
        fused = onnx.helper.make_node(
            "LayerNormalization", [x, mul.input[1], bias.input[1]], list(bias.output), axis=-1, epsilon=eps
        )
        del graph.node[i : i + 9]
        graph.node.insert(i, fused)
        count += 1
    if any(n.op_type == "ReduceMean" for n in graph.node) or not count:
        raise ValueError(f"Incomplete LayerNorm rewrite ({count} matched)")
    prune_dead_nodes(graph)


def fold_decoder_bn(graph):
    """Fold inference BN into RMVPE's bias-free, ungrouped 2D transposed convolutions."""
    weights = {t.name: t for t in graph.initializer}
    producers = {n.output[0]: n for n in graph.node if n.op_type == "ConvTranspose"}
    count = 0
    for bn in list(graph.node):
        if bn.op_type != "BatchNormalization" or bn.input[0] not in producers:
            continue
        conv = producers[bn.input[0]]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in bn.attribute}
        if (
            attrs.get("training_mode", 0)
            or len(conv.input) != 2
            or any(a.name == "group" and a.i != 1 for a in conv.attribute)
            or sum(bn.input[0] in n.input for n in graph.node) != 1
        ):
            raise ValueError(f"Unsupported BN pattern {bn.name}")
        gamma, beta, mean, var = (onnx.numpy_helper.to_array(weights[k]).astype(np.float64) for k in bn.input[1:])
        scale = gamma / np.sqrt(var + attrs.get("epsilon", 1e-5))
        w = onnx.numpy_helper.to_array(weights[conv.input[1]])
        weight = onnx.numpy_helper.from_array((w * scale[None, :, None, None]).astype(np.float32), conv.name + "_w")
        bias = onnx.numpy_helper.from_array((beta - mean * scale).astype(np.float32), conv.name + "_b")
        graph.initializer.extend([weight, bias])
        conv.input[1] = weight.name
        conv.input.append(bias.name)
        conv.output[0] = bn.output[0]
        graph.node.remove(bn)
        count += 1
    prune_dead_nodes(graph)
    return count


def quantized(payload, calibration, prefix, *, ffn_only=False):
    """Static U8/S8 QDQ, restricted to named constant-weight projections."""
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.data = iter(calibration)

        def get_next(self):
            return next(self.data, None)

    model = onnx.load_model_from_string(payload)
    weights = {t.name for t in model.graph.initializer}
    selected = [
        n.name
        for n in model.graph.node
        if n.op_type in ("Conv", "MatMul")
        and n.name.startswith(prefix)
        and n.input[1] in weights
        and (not ffn_only or "/feed_forward/" in n.name)
    ]
    if not selected:
        raise ValueError(prefix)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "qdq.onnx"
        quantize_static(
            model,
            dest,
            Reader(),
            nodes_to_quantize=selected,
            op_types_to_quantize=sorted({n.op_type for n in model.graph.node if n.name in selected}),
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibration_providers=["CPUExecutionProvider"],
        )
        result = onnx.load(dest)
    dq = {n.output[0] for n in result.graph.node if n.op_type == "DequantizeLinear"}
    if {n.name for n in result.graph.node if n.name in selected and n.input[1] in dq} != set(selected):
        raise ValueError("Missing quantized weights")
    print("QDQ", prefix, len(selected), flush=True)
    return result.SerializeToString()


def prepare(path, case, output, feeds, chunk, calibration):
    source = path.read_bytes()
    if case.startswith("S"):
        plan = calculate_rvc_trim_plan(chunk / 1000, 0.4, max_formant_shift=3)
        source, trimmed = patch_rvc_model_for_progressive_trim(source, plan)
        if not trimmed:
            raise ValueError("Trim pattern missing")
    model = onnx.load_model_from_string(source)
    graph = model.graph
    variants = {"original": source}
    if case[0] in "CH":
        if case in ("C2", "H2"):
            graph.input[0].type.tensor_type.shape.dim[1].dim_value = feeds[0]["audio"].shape[1]
            variants["fixed"] = model.SerializeToString()
            model = onnx.load_model_from_string(source)
            graph = model.graph
        kept = [o for o in graph.output if o.name == output]
        del graph.output[:]
        graph.output.extend(kept)
        if not kept or not prune_dead_nodes(graph):
            raise ValueError("No prunable branch")
        variants["pruned"] = model.SerializeToString()
        if case in ("C4", "H4", "H4F"):
            del variants["original"]
            variants["qdq"] = quantized(
                variants["pruned"], calibration, "/hubert/encoder/layers.", ffn_only=case == "H4F"
            )
            variants["cpu_dynamic"] = cpu.prepare_cpu_model(source, "embedder")
        if case == "H3":
            del variants["original"]
            model = onnx.version_converter.convert_version(model, 17)
            variants["opset17"] = model.SerializeToString()
            fuse_layer_norm(model.graph)
            variants["layernorm"] = model.SerializeToString()
        if case in ("H2Q", "C3"):
            del variants["original"]
            pack_qkv(graph, 9 if output == "units9" else 12)
            variants["packed"] = model.SerializeToString()
        if case in ("C2", "H2"):
            graph.input[0].type.tensor_type.shape.dim[1].dim_value = feeds[0]["audio"].shape[1]
            variants["pruned_fixed"] = model.SerializeToString()
    else:
        for inp in graph.input:
            if inp.name in ("waveform", "audio", "feats", "pitch", "pitchf"):
                inp.type.tensor_type.shape.dim[1].dim_value = feeds[0][inp.name].shape[1]
        variants["fixed"] = model.SerializeToString()
        if case in ("R4", "F4", "S4", "S5"):
            del variants["original"]
            fixed = variants["fixed"]
            if case == "S4":
                variants["resize4d"] = patch_rvc_model_for_openvino(fixed)
                if variants["resize4d"] == fixed:
                    raise ValueError("SineGen Resize not found")
            elif case == "R4":
                for block in ("encoder", "decoder"):
                    variants[block] = quantized(fixed, calibration, f"/rmvpe/model/unet/{block}/")
            else:
                prefix = "/model/net/encoder_layers." if case == "F4" else "/enc_p/"
                variants["qdq"] = quantized(fixed, calibration, prefix)
        if case in ("R3", "F3", "S3"):
            del variants["original"]
            label, rewrite, expected = {
                "R3": ("fold_bn", fold_decoder_bn, 5),
                "F3": ("slices", rewrite_fcpe_splits_to_slices, 6),
                "S3": ("conv2d", rewrite_1d_conv_transpose_to_2d, 4),
            }[case]
            if rewrite(graph) != expected:
                raise ValueError(f"Expected {expected} rewrites for {case}")
            variants[label] = model.SerializeToString()
        if case == "S2":
            del variants["original"]
            if any(f["p_len"].item() != plan.enc_frames for f in feeds):
                raise ValueError("Mask specialization requires full-length features")
            # Check the original masks before replacing them. Keep the input ABI intact.
            probe = onnx.load_model_from_string(variants["fixed"])
            del probe.graph.output[:]
            for name, width in (("/enc_p/Cast_1", plan.enc_frames), ("__vcforge_trim_slice_mask", plan.flow_frames)):
                node = next(n for n in graph.node if n.name == name)
                probe.graph.output.append(
                    onnx.helper.make_tensor_value_info(node.output[0], onnx.TensorProto.FLOAT, [1, 1, width])
                )
                graph.initializer.append(
                    onnx.numpy_helper.from_array(np.ones((1, 1, width), np.float32), node.output[0])
                )
                graph.node.remove(node)
            prune_dead_nodes(probe.graph)
            masks = session(probe.SerializeToString(), cpu_ep=True)
            for feed in feeds[:2]:
                for mask, width in zip(masks.run(None, feed), (plan.enc_frames, plan.flow_frames), strict=True):
                    np.testing.assert_array_equal(mask, np.ones((1, 1, width), np.float32))
            prune_dead_nodes(graph)
            if any("p_len" in n.input or n.name == "/enc_p/Less" for n in graph.node):
                raise ValueError("Unexpected length-dependent path")
            variants["mask"] = model.SerializeToString()
        if case in ("R2", "F2"):
            del variants["original"]
            if rewrite_stft_nodes_to_conv1d(graph) != 1:
                raise ValueError("Expected a single STFT")
            variants["conv"] = model.SerializeToString()
            if case == "F2":
                variants["cpu_conv"] = cpu.prepare_cpu_model(source, "fcpe")
        if case == "F1":
            if fold_fcpe_squeeze_if(graph) != 1:
                raise ValueError("Expected a single FCPE If")
            variants["folded"] = model.SerializeToString()
    return variants


def measure(runner, output, feeds, chunk):
    names = [output]
    for feed in feeds[:10]:
        runner.run(names, feed)
    outputs, times = [], []
    start = time.process_time()
    for feed in feeds:
        t = time.perf_counter()
        y = runner.run(names, feed)[0]
        times.append((time.perf_counter() - t) * 1000)
        outputs.append(y)
    cpu_ms = (time.process_time() - start) * 1000 / len(feeds)
    values = np.stack(outputs)
    stats = dict(**summarize(times), late=sum(t > chunk for t in times), cpu_ms=round(cpu_ms, 2))
    if output == "f0_hz":
        # Mirror FCPE estimate_raw after timing, retaining evidence of invalid raw bins.
        stats["nonfinite_raw"] = int(np.count_nonzero(~np.isfinite(values)))
        frames = feeds[0]["audio"].shape[1] // 160
        values = values.reshape(len(feeds), -1)[:, -frames:]
        stats["nonfinite_kept"] = int(np.count_nonzero(~np.isfinite(values)))
        np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(values, 0, out=values)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite output")
    return stats, values


def quality(case, a, b):
    if a.shape != b.shape:
        raise ValueError((a.shape, b.shape))
    diff = {"max_abs": float(np.abs(a - b).max())}
    if case[0] in "CH":
        dot = np.sum(a * b, axis=-1)
        norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        diff["cosine"] = float(np.mean(dot[norm > 0] / norm[norm > 0]))
        diff["cosine_p05"] = float(np.percentile(dot[norm > 0] / norm[norm > 0], 5))
    elif case[0] in "RF":
        both = (a > 0) & (b > 0)
        diff["voicing_flips"] = int(np.count_nonzero((a > 0) != (b > 0)))
        cents = np.abs(1200 * np.log2(a[both] / b[both]))
        diff.update(
            max_cents=float(cents.max(initial=0)),
            p95_cents=float(np.percentile(cents, 95)) if cents.size else None,
            voiced=int(cents.size),
            frames=int(a.size),
            octave_errors=int(np.sum(cents > 1100)),
        )
    else:
        diff["rms_db"] = float(10 * np.log10(np.mean(b * b) / np.mean(a * a)))

        def bands(x):
            power = np.mean(np.abs(np.fft.rfft(x.reshape(len(x), -1))) ** 2, axis=0)
            return np.array([arr.sum() for arr in np.array_split(power, 4)])

        diff["band_db"] = (10 * np.log10(bands(b) / bands(a))).round(4).tolist()
    return diff


def intermediate_check(variants, feeds, op="Log", variant="conv"):
    """Probe rank-three activations separately so additional outputs cannot affect timings."""
    results = {}
    silent = {k: np.zeros_like(v) if k != "threshold" else v for k, v in feeds[0].items()}
    for label in ("fixed", variant):
        model = onnx.load_model_from_string(variants[label])
        graph = model.graph
        key = next(n.input[0] for n in graph.node if n.op_type == op)
        graph.output.append(onnx.helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, [None] * 3))
        runner = session(model.SerializeToString())
        values = np.stack([runner.run([key], feed)[0] for feed in [silent, *feeds]])
        if not np.isfinite(values).all():
            raise ValueError("Non-finite intermediate values")
        results[label] = values
    delta = np.abs(results["fixed"] - results[variant])
    return {
        "max_abs": float(delta.max()),
        "silence_max_abs": float(delta[0].max()),
        "relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(results["fixed"])),
    }


def check_alignment(variants, feeds, *, quantized=False):
    """Replay identical random tensors in untimed copies of the two synthesis graphs."""
    outputs = []
    for payload in variants.values():
        model = onnx.load_model_from_string(payload)
        graph = model.graph
        for node in list(graph.node):
            if node.op_type not in ("RandomNormalLike", "RandomUniformLike"):
                continue
            # Keep the Like shape and replace the random op with a deterministic test input.
            graph.input.append(onnx.helper.make_tensor_value_info(node.output[0], onnx.TensorProto.FLOAT, None))
            graph.node.remove(node)
        prune_dead_nodes(graph)
        outputs.append(model)
    source = onnx.load_model_from_string(variants["fixed"])
    keys = [n.output[0] for n in source.graph.node if n.op_type in ("RandomNormalLike", "RandomUniformLike")]
    for key in keys:
        source.graph.output.append(onnx.helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, None))
    randoms = session(source.SerializeToString(), cpu_ep=True).run(keys, feeds[0])
    extra = dict(zip(keys, randoms, strict=True))
    values = []
    for model in outputs:
        # Quantization may reorder random nodes. Bind by tensor name, not by position.
        del model.graph.value_info[:]
        for inp in model.graph.input:
            if inp.name in extra:
                inp.CopyFrom(
                    onnx.helper.make_tensor_value_info(inp.name, onnx.TensorProto.FLOAT, extra[inp.name].shape)
                )
        runner = session(model.SerializeToString())
        values.append(np.stack([runner.run(["audio"], {**f, **extra})[0] for f in feeds[::10]]))
    a, b = values
    if not quantized:
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4, equal_nan=False)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid synthesis comparison")
    return {
        "samples": int(a[0].size),
        **quality("S", a, b),
        "relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(a)),
    }


def retrieval_check(index_path, runners, feeds):
    """Compare top-1 IDs outside the timed runs using a matching ContentVec v1 index."""
    import faiss

    index = faiss.deserialize_index(np.fromfile(index_path, dtype=np.uint8))
    if index.d != 256 or not index.ntotal:
        raise ValueError("Expected a populated 256-channel ContentVec index")
    ids = {}
    for label, runner in runners.items():
        features = np.concatenate([runner.run(["units9"], feed)[0][0] for feed in feeds])
        ids[label] = index.search(features, 1)[1]
    valid = ids["pruned"] >= 0
    return {
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "queries": int(valid.size),
        "valid": int(valid.sum()),
        "agreement": {k: float(np.mean(v[valid] == ids["pruned"][valid])) for k, v in ids.items()},
    }


def compare(case, path, output, feeds, chunk, reverse=False, calibration=None, index_path=None):
    variants = prepare(path, case, output, feeds, chunk, calibration)
    if reverse:
        variants = dict(reversed(variants.items()))
    report = {
        "case": case,
        "model": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "output": output,
        "chunk": chunk,
        "feed": {k: v.shape for k, v in feeds[0].items()},
        "sessions": {},
        "runs": [],
    }
    runners = {}
    for label, payload in variants.items():
        onnx.checker.check_model(payload)
        t = time.perf_counter()
        runner = session(payload, cpu_ep=label.startswith("cpu_"))
        t1 = time.perf_counter()
        runner.run([output], feeds[0])
        report["sessions"][label] = {
            "build_ms": round((t1 - t) * 1000),
            "first_ms": round((time.perf_counter() - t1) * 1000),
        }
        runners[label] = runner
    ref = None
    for label in [*runners, *reversed(runners)]:
        stats, values = measure(runners[label], output, feeds, chunk)
        if ref is None:
            ref = values
        row = dict(label=label, **stats, **quality(case, ref, values))
        print(
            case,
            chunk,
            output,
            label,
            stats["p50_ms"],
            stats["p95_ms"],
            row["max_abs"],
            flush=True,
        )
        report["runs"].append(row)
    if index_path and case == "C4" and output == "units9":
        report["retrieval"] = retrieval_check(index_path, runners, feeds)
    runners.clear()
    del runner
    with tempfile.TemporaryDirectory() as temp:
        for label, payload in variants.items():
            probe = session(payload, str(Path(temp) / label), cpu_ep=label.startswith("cpu_"))
            probe.run([output], feeds[0])
            events = json.loads(Path(probe.end_profiling()).read_text())
            eps = [e["args"]["provider"] for e in events if e.get("args", {}).get("provider")]
            if set(eps) != {"CPUExecutionProvider" if label.startswith("cpu_") else "OpenVINOExecutionProvider"}:
                raise RuntimeError(eps)
            report["sessions"][label]["provider"] = eps[0]
            report["sessions"][label]["kernel_events"] = len(eps)
            del probe
    if case in ("R2", "F2"):
        report["pre_log_mel"] = intermediate_check(variants, feeds)
    if case == "R3":
        report["pre_gru"] = intermediate_check(variants, feeds, "GRU", "fold_bn")
    if case in ("S3", "S4", "S5"):
        report["alignment"] = check_alignment(variants, feeds, quantized=case == "S5")
    return report


def synthesis_inputs(windows, chunk, vary_sid):
    """Replay a fixed sequence of CPU-derived features and rolling F0 in both arms."""

    def cpu_session(case):
        options = ort.SessionOptions()
        cpu.configure_cpu_session_options(options)
        path = ROOT / "modules" / MODELS[case]
        if case == "C1":
            path = cpu.prepare_cpu_model(path, "embedder")
        return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    emb, pitch = cpu_session("C1"), cpu_session("R1")
    frames = calculate_rvc_trim_plan(chunk / 1000, 0.4, max_formant_shift=3).enc_frames
    _, length = compute_rmvpe_window_spec(windows[0].size, 0.4)
    hz = np.zeros((1, frames), np.float32)
    feeds = []
    for i, x in enumerate(windows):
        feats = emb.run(["unit12"], {"audio": x})[0].repeat(2, axis=1)
        assert feats.shape[1] == frames
        tail = pitch.run(
            ["pitchf"],
            {"waveform": x[:, -length:], "threshold": np.array([0.3], np.float32)},
        )[0].reshape(-1)
        hz = np.roll(hz, -(chunk // 10), axis=1)
        hz[0, -len(tail) :] = tail
        coarse = np.empty_like(hz, dtype=np.int64)
        quantize_f0_mel_inplace(hz, np.empty_like(hz, dtype=np.float64), coarse)
        feeds.append(
            {
                "feats": feats,
                "pitchf": hz,
                "pitch": coarse,
                "p_len": np.array([frames], np.int64),
                "sid": np.array([i % 2 if vary_sid else 0], np.int64),
            }
        )
    return feeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=MODELS)
    parser.add_argument("--chunks", nargs="+", type=int, default=[100, 150], choices=[100, 150])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument(
        "--index", type=Path, help="C4 units9 only: compare nearest neighbors on a local 256-channel ContentVec index"
    )
    parser.add_argument(
        "--reverse", action="store_true", help="Start with the last variant for a separate counterbalanced run"
    )
    parser.add_argument(
        "--audio",
        nargs="+",
        type=Path,
        default=[ROOT / f"misc/context-study/audio/jvs00{i}.wav" for i in (1, 2, 3)],
        help="Local mono speech files (default: JVS 001–003)",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "tmp_dir/ov-cpu")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    ov.setup_openvino_runtime()
    device = ov.find_openvino_ep_device(preferred_ov_device="CPU")
    if device is None:
        raise RuntimeError("OpenVINO CPU unavailable")
    env = {
        "cpu": device.ep_metadata["FULL_DEVICE_NAME"],
        "ort": ort.__version__,
        "plugin": version("onnxruntime-ep-openvino"),
        "os": platform.platform(),
        "config": CONFIG,
    }
    if args.count < 1:
        parser.error("--count must be positive")
    round4 = any(c[1] in "45" for c in args.cases)
    if round4 and not all(c[1] in "45" for c in args.cases):
        parser.error("Run held-out experiments separately from earlier rounds")
    if round4 and (len(args.audio) < 2 or args.audio[0].resolve() in [p.resolve() for p in args.audio[1:]]):
        parser.error("Use a separate first calibration speaker and held-out evaluation speech")
    signal = speech(args.audio[1:] if round4 else args.audio)
    if round4:
        cal = speech(args.audio[:1])
        env["calibration_sha256"] = hashlib.sha256(cal).hexdigest()
    if signal.size < calculate_window_params(max(args.chunks))["convert_size"]:
        parser.error("Speech is shorter than one input window")
    env["speech_sha256"] = hashlib.sha256(signal).hexdigest()
    for case in args.cases:
        path = (
            ROOT / "modules" / MODELS[case]
            if MODELS[case]
            else next((ROOT / "model_dir").rglob("amitaro_v2_40k_e100_float.onnx"))
        )
        for chunk in args.chunks:
            params = calculate_window_params(chunk)
            n = params["convert_size"]
            step = params["new_size"]
            starts = (np.arange(args.count) * step) % (len(signal) - n + 1)
            windows = [signal[i : i + n][None] for i in starts]
            if round4:
                if len(cal) < n:
                    parser.error("Calibration clip too short")
                windows = [cal[i : i + n][None] for i in np.linspace(0, len(cal) - n, 24, dtype=int)] + windows
            if case[0] in "CH":
                feeds = [{"audio": x} for x in windows]
                outputs = ["units9"] if args.index and case == "C4" else ["units9", "unit12"]
            elif case.startswith("R"):
                mode, length = compute_rmvpe_window_spec(n, 0.4)
                assert mode == "slice"
                feeds = [
                    {
                        "waveform": x[:, -length:],
                        "threshold": np.array([0.3], np.float32),
                    }
                    for x in windows
                ]
                outputs = ["pitchf"]
            elif case.startswith("F"):
                feeds = [{"audio": x[:, :, None]} for x in windows]
                outputs = ["f0_hz"]
            else:
                if round4:
                    feeds = synthesis_inputs(windows[:24], chunk, False) + synthesis_inputs(windows[24:], chunk, False)
                else:
                    feeds = synthesis_inputs(windows, chunk, case == "S2")
                outputs = ["audio"]
            calibration = None
            if round4:
                calibration, feeds = feeds[:24], feeds[24:]
            for output in outputs:
                result = compare(case, path, output, feeds, chunk, args.reverse, calibration, args.index)
                suffix = "-reverse" if args.reverse else ""
                if args.index and case == "C4":
                    suffix += "-index"
                (args.output / f"{case}-{chunk}-{output}{suffix}.json").write_text(
                    json.dumps(dict(env=env, **result), indent=2)
                )


if __name__ == "__main__":
    main()
