from pathlib import Path

import onnxruntime as ort
import pytest

from vcclient.device import DeviceConfig
from vcclient.device.providers.coreml import CoreMLCacheDir


def test_device_manager_coreml_provider_configuration(monkeypatch: pytest.MonkeyPatch):
    dev_ane = DeviceConfig(
        id=1,
        canonical_id="coreml:ane:0",
        provider="coreml",
        device_index=0,
        device_type="NPU",
        name="[CoreML] Apple M2 (ANE + GPU + CPU)",
        metadata={"compute_units": "ALL"},
    )
    dev_gpu = DeviceConfig(
        id=2,
        canonical_id="coreml:gpu:0",
        provider="coreml",
        device_index=0,
        device_type="GPU",
        name="[CoreML] Apple M2 (GPU + CPU)",
        metadata={"compute_units": "CPUAndGPU"},
    )

    # 1. When CoreMLExecutionProvider is available (e.g. on macOS)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    providers, provider_options = dev_ane._resolve_provider()

    assert "CoreMLExecutionProvider" in providers
    assert "CPUExecutionProvider" in providers
    assert len(provider_options) == 2
    assert provider_options[0]["ModelFormat"] == "NeuralNetwork"
    assert provider_options[0]["MLComputeUnits"] == "ALL"
    assert provider_options[0]["RequireStaticInputShapes"] == "0"
    assert provider_options[0]["EnableOnSubgraphs"] == "0"
    assert provider_options[0]["ModelCacheDirectory"] == str((CoreMLCacheDir / "all_neuralnetwork_dynamic").resolve())

    # 1b. When GPU preferred, MLComputeUnits should be CPUAndGPU
    providers_gpu, provider_options_gpu = dev_gpu._resolve_provider()
    assert provider_options_gpu[0]["MLComputeUnits"] == "CPUAndGPU"
    assert provider_options_gpu[0]["ModelCacheDirectory"] == str(
        (CoreMLCacheDir / "cpuandgpu_neuralnetwork_dynamic").resolve()
    )

    # 2. When CoreMLExecutionProvider is unavailable, fallback safely to CPU
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    providers_fallback, _ = dev_ane._resolve_provider()
    assert "CoreMLExecutionProvider" not in providers_fallback
    assert "CPUExecutionProvider" in providers_fallback


def test_coreml_two_tier_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    dev = DeviceConfig(
        id=2,
        canonical_id="coreml:gpu:0",
        provider="coreml",
        device_index=0,
        device_type="GPU",
        name="[CoreML] Apple M2 (GPU + CPU)",
        metadata={"compute_units": "CPUAndGPU"},
    )
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])

    # Tier 1: MLProgram with static shapes
    providers_tier1, opts_tier1 = dev._resolve_provider(model_format="MLProgram", require_static_shapes=True)
    assert opts_tier1[0]["ModelFormat"] == "MLProgram"
    assert opts_tier1[0]["RequireStaticInputShapes"] == "1"
    assert opts_tier1[0]["MLComputeUnits"] == "CPUAndGPU"

    # Tier 2: NeuralNetwork with dynamic shapes
    providers_tier2, opts_tier2 = dev._resolve_provider(model_format="NeuralNetwork", require_static_shapes=False)
    assert opts_tier2[0]["ModelFormat"] == "NeuralNetwork"
    assert opts_tier2[0]["RequireStaticInputShapes"] == "0"
    assert opts_tier2[0]["MLComputeUnits"] == "CPUAndGPU"


def test_calculate_target_feats_length():
    from vcclient.device.coreml_patch import calculate_target_feats_length

    # Table driven tests for standard chunk configurations (full enc_frames without legacy // 360 trim)
    cases = [
        (0.15, 52),
        (0.25, 62),
        (0.30, 68),
        (0.35, 72),
        (0.40, 78),
        (0.50, 88),
    ]
    for chunk_sec, expected_frames in cases:
        frames = calculate_target_feats_length(chunk_sec, extra_frame_sec=0.34)
        assert frames == expected_frames, f"chunk_sec={chunk_sec} expected {expected_frames}, got {frames}"


def test_patch_rvc_model_for_coreml():
    import onnx
    from onnx import TensorProto, helper

    from vcclient.device.coreml_patch import patch_rvc_model_for_coreml

    # Construct a minimal RVC-like graph with dynamic time dimensions
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, None, 768])
    pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, None])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, None])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [None])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [None])
    out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [None])

    # Simple Identity node
    node = helper.make_node("Identity", inputs=["pitchf"], outputs=["audio"])
    graph = helper.make_graph([node], "test_rvc", [feats, pitch, pitchf, p_len, sid], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)

    patched_bytes = patch_rvc_model_for_coreml(model.SerializeToString(), target_frames=34)
    patched_model = onnx.load_model_from_string(patched_bytes)

    inps = {inp.name: inp for inp in patched_model.graph.input}
    assert inps["feats"].type.tensor_type.shape.dim[0].dim_value == 1
    assert inps["feats"].type.tensor_type.shape.dim[1].dim_value == 34
    assert inps["feats"].type.tensor_type.shape.dim[2].dim_value == 768

    assert inps["pitch"].type.tensor_type.shape.dim[1].dim_value == 34
    assert inps["pitchf"].type.tensor_type.shape.dim[1].dim_value == 34
    assert inps["p_len"].type.tensor_type.shape.dim[0].dim_value == 1
    assert inps["sid"].type.tensor_type.shape.dim[0].dim_value == 1


def test_device_config_create_session_coreml_two_tier(monkeypatch: pytest.MonkeyPatch):
    from onnx import TensorProto, helper

    dev = DeviceConfig(
        id=2,
        canonical_id="coreml:gpu:0",
        provider="coreml",
        device_index=0,
        device_type="GPU",
        name="[CoreML] Apple M2 (GPU + CPU)",
        metadata={"compute_units": "CPUAndGPU"},
    )
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])

    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, None, 768])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, None])
    out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [None])
    node = helper.make_node("Identity", inputs=["pitchf"], outputs=["audio"])
    graph = helper.make_graph([node], "test_rvc", [feats, pitchf], [out])
    model_bytes = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    ).SerializeToString()

    recorded_options = []

    class DummySession:
        def __init__(self, path_or_bytes, providers=None, provider_options=None, sess_options=None):
            recorded_options.append((providers, provider_options))

        def get_providers(self):
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", DummySession)

    # 1. Tier 1: target_frames=24 * 400 = 9600 <= 16384 -> MLProgram
    dev.create_session(model_bytes, patch_type="rvc", target_frames=24, upsample_rate=400)
    assert len(recorded_options) == 1
    providers, opts = recorded_options[-1]
    assert opts[0]["ModelFormat"] == "MLProgram"
    assert opts[0]["RequireStaticInputShapes"] == "1"
    assert "frames_24" in opts[0]["ModelCacheDirectory"]

    # 2. Tier 2: target_frames=60 * 400 = 24000 > 16384 -> NeuralNetwork fallback
    dev.create_session(model_bytes, patch_type="rvc", target_frames=60, upsample_rate=400)
    assert len(recorded_options) == 2
    providers2, opts2 = recorded_options[-1]
    assert opts2[0]["ModelFormat"] == "NeuralNetwork"
    assert opts2[0]["RequireStaticInputShapes"] == "0"
    assert "dynamic" in opts2[0]["ModelCacheDirectory"]


def test_device_config_create_session_coreml_uses_trimmed_dec_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_rvc_progressive_trim import _build_structured_rvc_onnx
    from vcclient.device.rvc_trim_patch import RvcTrimPlan

    dev = DeviceConfig(
        id=2,
        canonical_id="coreml:gpu:0",
        provider="coreml",
        device_index=0,
        device_type="GPU",
        name="[CoreML] Apple M2 (GPU + CPU)",
        metadata={"compute_units": "CPUAndGPU"},
    )
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])

    recorded_options = []

    class DummySession:
        def __init__(self, path_or_bytes, providers=None, provider_options=None, sess_options=None):
            recorded_options.append((providers, provider_options))

        def get_providers(self):
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", DummySession)

    struct_path = _build_structured_rvc_onnx(tmp_path / "struct_f0.onnx", is_f0=True, channels=8, upsample_rate=4)
    trim_plan = RvcTrimPlan(enc_frames=60, flow_frames=40, dec_frames=16)
    dev.create_session(struct_path, patch_type="rvc", target_frames=60, upsample_rate=400, trim_plan=trim_plan)

    assert len(recorded_options) == 1
    _, opts = recorded_options[0]
    assert opts[0]["ModelFormat"] == "MLProgram"
    assert opts[0]["RequireStaticInputShapes"] == "1"
    assert "frames_60_f40_d16" in opts[0]["ModelCacheDirectory"]


def test_rvc_inferencer_static_shape_padding_and_slicing(tmp_path: Path) -> None:
    # Run against real ORT static-shape graphs on CPUExecutionProvider (portable across Windows/Linux/macOS;
    # ORT strictly enforces static input dimensions `[1, target_frames, 768]` identically to CoreML static graphs).
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_f0 import RVCInferencerOnnxF0
    from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_nof0 import RVCInferencerOnnxNoF0

    def build_static_rvc_onnx(path: Path, *, target_frames: int, is_f0: bool) -> Path:
        feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, target_frames, 768])
        p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
        sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
        audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, target_frames])
        ax2 = helper.make_tensor("ax2", TensorProto.INT64, [1], [2])
        zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])

        nodes = [
            helper.make_node("ReduceMean", ["feats", "ax2"], ["f_mean"], keepdims=1),
            helper.make_node("Cast", ["p_len"], ["pl_f"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["pl_f", "sid_f"], ["m1"]),
            helper.make_node("Mul", ["m1", "zero"], ["mz"]),
        ]
        if is_f0:
            pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, target_frames])
            pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, target_frames])
            inputs = [feats, p_len, pitch, pitchf, sid]
            nodes.extend(
                [
                    helper.make_node("Cast", ["pitch"], ["p_f"], to=TensorProto.FLOAT),
                    helper.make_node("Add", ["p_f", "pitchf"], ["p_sum"]),
                    helper.make_node("Mul", ["p_sum", "zero"], ["pz"]),
                    helper.make_node("Unsqueeze", ["pz", "ax2"], ["pz_3d"]),
                    helper.make_node("Add", ["f_mean", "pz_3d"], ["fm1"]),
                    helper.make_node("Add", ["fm1", "mz"], ["fm2"]),
                    helper.make_node("Transpose", ["fm2"], ["audio"], perm=[0, 2, 1]),
                ]
            )
        else:
            inputs = [feats, p_len, sid]
            nodes.extend(
                [
                    helper.make_node("Add", ["f_mean", "mz"], ["fm2"]),
                    helper.make_node("Transpose", ["fm2"], ["audio"], perm=[0, 2, 1]),
                ]
            )
        graph = helper.make_graph(nodes, "static_rvc", inputs, [audio], initializer=[ax2, zero])
        model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
        onnx.save(model, path)
        return path

    f0_path = build_static_rvc_onnx(tmp_path / "static_f0_30.onnx", target_frames=30, is_f0=True)
    inf_f0 = RVCInferencerOnnxF0().load_model(
        f0_path, device=0, inferencer_type_version="v2.2", target_frames=30, sample_rate=40000
    )

    feats_short = np.full((1, 25, 768), 0.5, dtype=np.float32)
    pitch_short = np.ones((1, 25), dtype=np.int64)
    pitchf_short = np.ones((1, 25), dtype=np.float32)
    out_short = inf_f0.infer(feats_short, np.array([25]), pitch_short, pitchf_short, np.array([0]))
    assert out_short.shape == (30,)
    np.testing.assert_allclose(out_short[:25], 0.5)
    np.testing.assert_allclose(out_short[25:], 0.0)

    feats_long = np.linspace(0.1, 0.8, 35, dtype=np.float32)[None, :, None].repeat(768, axis=2)
    pitch_long = np.ones((1, 35), dtype=np.int64)
    pitchf_long = np.ones((1, 35), dtype=np.float32)
    out_long = inf_f0.infer(feats_long, np.array([35]), pitch_long, pitchf_long, np.array([0]))
    assert out_long.shape == (30,)
    np.testing.assert_allclose(out_long, feats_long[0, :30, 0], atol=1e-5)

    nof0_path = build_static_rvc_onnx(tmp_path / "static_nof0_20.onnx", target_frames=20, is_f0=False)
    inf_nof0 = RVCInferencerOnnxNoF0().load_model(
        nof0_path, device=0, inferencer_type_version="v2.2", target_frames=20, sample_rate=40000
    )
    out_nof0 = inf_nof0.infer(feats_short, np.array([25]), pitch_short, pitchf_short, np.array([0]))
    assert out_nof0.shape == (20,)
    np.testing.assert_allclose(out_nof0, 0.5)


def test_device_config_create_session_coreml_isolates_cache_by_io_shape_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from onnx import TensorProto, helper

    dev = DeviceConfig(
        id=2,
        canonical_id="coreml:gpu:0",
        provider="coreml",
        device_index=0,
        device_type="GPU",
        name="[CoreML] Apple M2 (GPU + CPU)",
        metadata={"compute_units": "CPUAndGPU"},
    )
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])

    def build_model(seq_dim: int | str) -> bytes:
        feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, seq_dim, 64])
        scale = helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1])
        out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, seq_dim, 64])
        nodes = [
            helper.make_node("Mul", ["feats", "scale"], ["scaled"]),
            helper.make_node("Add", ["scaled", "feats"], ["out"]),
        ]
        graph = helper.make_graph(nodes, "two_input_scale_add", [feats, scale], [out])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
        return model.SerializeToString()

    cache_dirs: list[str] = []

    class DummySession:
        def __init__(self, path_or_bytes, providers=None, provider_options=None, sess_options=None):
            cache_dirs.append(provider_options[0]["ModelCacheDirectory"])

        def get_providers(self):
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", DummySession)

    dev.create_session(build_model(256))
    dev.create_session(build_model("T"))
    dev.create_session(build_model(64))
    dev.create_session(build_model(256))

    assert len(cache_dirs) == 4
    assert all("dynamic" in path for path in cache_dirs)
    assert len(set(cache_dirs[:3])) == 3
    assert cache_dirs[3] == cache_dirs[0]


def test_device_config_create_session_coreml_boost_fallback_isolates_cache_by_io_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from onnx import TensorProto, helper

    dev = DeviceConfig(
        id=2,
        canonical_id="coreml:gpu:0",
        provider="coreml",
        device_index=0,
        device_type="GPU",
        name="[CoreML] Apple M2 (GPU + CPU)",
        metadata={"compute_units": "CPUAndGPU"},
    )
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])

    def build_model(audio_len: int) -> bytes:
        audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, audio_len])
        out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, audio_len])
        graph = helper.make_graph([helper.make_node("Identity", ["audio"], ["out"])], "boost_fused", [audio], [out])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
        return model.SerializeToString()

    recorded_opts: list[dict[str, str]] = []

    class DummySession:
        def __init__(self, path_or_bytes, providers=None, provider_options=None, sess_options=None):
            recorded_opts.append(provider_options[0])

        def get_providers(self):
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", DummySession)

    dev.create_session(build_model(16000), patch_type="rvc_boost_fused", target_frames=60, upsample_rate=400)
    dev.create_session(build_model(24000), patch_type="rvc_boost_fused", target_frames=60, upsample_rate=400)

    assert len(recorded_opts) == 2
    for opts in recorded_opts:
        assert opts["ModelFormat"] == "NeuralNetwork"
        assert opts["RequireStaticInputShapes"] == "0"
    assert recorded_opts[0]["ModelCacheDirectory"] != recorded_opts[1]["ModelCacheDirectory"]
