from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

import onnx
import pytest
from onnx import TensorProto, helper

from vcclient.voice_changer import voice_changer_const
from vcclient.voice_changer.configuration_manager import configuration_manager as configuration_manager_mod
from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.data_types import ModuleInfo
from vcclient.voice_changer.module_manager import module_manager as module_manager_mod
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_workspace_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from reading or overwriting workspace `settings/vc_conf.json` or `upload_dir/`."""
    isolated_conf = tmp_path / "isolated_settings" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ConfigFile", isolated_conf)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", isolated_conf)
    monkeypatch.setattr(voice_changer_const, "UploadDir", tmp_path / "isolated_upload", raising=False)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)


@pytest.fixture
def voice_changer() -> Iterator[VoiceChanger]:
    """Provide a real `VoiceChanger` instance and clean up its worker thread and native RNNoise handle."""
    vc = VoiceChanger()
    try:
        yield vc
    finally:
        vc.stop_convert_chunk_bulk()
        vc.rnnoise_processor.close()


def build_synthetic_embedder_onnx(path: Path) -> Path:
    """Build a minimal ContentVec/HuBERT-compatible ONNX graph outputting both `units9` (256) and `unit12` (768)."""
    audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples"])
    units9 = helper.make_tensor_value_info("units9", TensorProto.FLOAT, [1, "frames", 256])
    unit12 = helper.make_tensor_value_info("unit12", TensorProto.FLOAT, [1, "frames", 768])

    unsq_axes = helper.make_tensor("unsq_axes", TensorProto.INT64, [1], [1])
    rep_256 = helper.make_tensor("rep_256", TensorProto.INT64, [3], [1, 1, 256])
    rep_768 = helper.make_tensor("rep_768", TensorProto.INT64, [3], [1, 1, 768])

    nodes = [
        helper.make_node("Unsqueeze", ["audio", "unsq_axes"], ["audio_3d"]),
        helper.make_node("AveragePool", ["audio_3d"], ["pooled"], kernel_shape=[320], strides=[320]),
        helper.make_node("Transpose", ["pooled"], ["frames_1"], perm=[0, 2, 1]),
        helper.make_node("Tile", ["frames_1", "rep_256"], ["units9"]),
        helper.make_node("Tile", ["frames_1", "rep_768"], ["unit12"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_embedder",
        [audio],
        [units9, unit12],
        initializer=[unsq_axes, rep_256, rep_768],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


def build_synthetic_rmvpe_onnx(path: Path) -> Path:
    """Build a minimal RMVPE-compatible ONNX graph outputting 220 Hz on voiced frames and 0 Hz on silence."""
    waveform = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
    threshold = helper.make_tensor_value_info("threshold", TensorProto.FLOAT, [1])
    pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "frames"])

    ax1 = helper.make_tensor("ax1", TensorProto.INT64, [1], [1])
    th_scale = helper.make_tensor("th_scale", TensorProto.FLOAT, [1], [0.01])
    f0_voiced = helper.make_tensor("f0_voiced", TensorProto.FLOAT, [1], [220.0])
    f0_silent = helper.make_tensor("f0_silent", TensorProto.FLOAT, [1], [0.0])

    nodes = [
        helper.make_node("Abs", ["waveform"], ["abs_wave"]),
        helper.make_node("Unsqueeze", ["abs_wave", "ax1"], ["wave_3d"]),
        helper.make_node("AveragePool", ["wave_3d"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Squeeze", ["pooled", "ax1"], ["frame_amp"]),
        helper.make_node("Mul", ["threshold", "th_scale"], ["scaled_th"]),
        helper.make_node("Greater", ["frame_amp", "scaled_th"], ["voiced_mask"]),
        helper.make_node("Where", ["voiced_mask", "f0_voiced", "f0_silent"], ["pitchf"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_rmvpe",
        [waveform, threshold],
        [pitchf],
        initializer=[ax1, th_scale, f0_voiced, f0_silent],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


def build_synthetic_astraf0_onnx(path: Path) -> Path:
    """Build a minimal AstraF0-compatible ONNX graph outputting 220 Hz on voiced frames and 0 Hz on silence."""
    waveform = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])
    f0_hz = helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames"])

    ax1 = helper.make_tensor("ax1", TensorProto.INT64, [1], [1])
    amp_th = helper.make_tensor("amp_th", TensorProto.FLOAT, [1], [0.003])
    f0_voiced = helper.make_tensor("f0_voiced", TensorProto.FLOAT, [1], [220.0])
    f0_silent = helper.make_tensor("f0_silent", TensorProto.FLOAT, [1], [0.0])

    nodes = [
        helper.make_node("Abs", ["waveform"], ["abs_wave"]),
        helper.make_node("Unsqueeze", ["abs_wave", "ax1"], ["wave_3d"]),
        helper.make_node("AveragePool", ["wave_3d"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Squeeze", ["pooled", "ax1"], ["frame_amp"]),
        helper.make_node("Greater", ["frame_amp", "amp_th"], ["voiced_mask"]),
        helper.make_node("Where", ["voiced_mask", "f0_voiced", "f0_silent"], ["f0_hz"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_astraf0",
        [waveform],
        [f0_hz],
        initializer=[ax1, amp_th, f0_voiced, f0_silent],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


def build_synthetic_fcpe_onnx(path: Path) -> Path:
    """Build a minimal FCPE-compatible ONNX graph outputting `[1, frames, 1]` Hz values."""
    audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples", 1])
    f0_hz = helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames", 1])

    amp_th = helper.make_tensor("amp_th", TensorProto.FLOAT, [1], [0.003])
    f0_voiced = helper.make_tensor("f0_voiced", TensorProto.FLOAT, [1], [220.0])
    f0_silent = helper.make_tensor("f0_silent", TensorProto.FLOAT, [1], [0.0])

    nodes = [
        helper.make_node("Abs", ["audio"], ["abs_audio"]),
        helper.make_node("Transpose", ["abs_audio"], ["nchw"], perm=[0, 2, 1]),
        helper.make_node("AveragePool", ["nchw"], ["pooled"], kernel_shape=[160], strides=[160]),
        helper.make_node("Transpose", ["pooled"], ["nhwc"], perm=[0, 2, 1]),
        helper.make_node("Greater", ["nhwc", "amp_th"], ["voiced_mask"]),
        helper.make_node("Where", ["voiced_mask", "f0_voiced", "f0_silent"], ["f0_hz"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_fcpe",
        [audio],
        [f0_hz],
        initializer=[amp_th, f0_voiced, f0_silent],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


def build_synthetic_rvc_onnx(
    path: Path,
    *,
    is_f0: bool,
    emb_channels: int = 768,
    sample_rate: int = 40000,
    embedder: str = "contentvec",
    dtype: int = TensorProto.FLOAT,
) -> Path:
    """Build a minimal VC_CLIENT v2.1 RVC ONNX vocoder producing `[1, 1, T * (sample_rate // 100)]` audio."""
    upsample_rate = max(1, sample_rate // 100)
    feats = helper.make_tensor_value_info("feats", dtype, [1, "time", emb_channels])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "samples"])

    reduce_axes = helper.make_tensor("reduce_axes", TensorProto.INT64, [1], [2])
    zero_f32 = helper.make_tensor("zero_f32", TensorProto.FLOAT, [1], [0.0])
    bias_f32 = helper.make_tensor("bias_f32", TensorProto.FLOAT, [1], [0.05])
    tile_reps = helper.make_tensor("tile_reps", TensorProto.INT64, [3], [1, 1, upsample_rate])
    out_shape = helper.make_tensor("out_shape", TensorProto.INT64, [3], [1, 1, -1])

    feats_f32_name = "feats"
    nodes: list[onnx.NodeProto] = []
    if dtype != TensorProto.FLOAT:
        nodes.append(helper.make_node("Cast", ["feats"], ["feats_f32"], to=TensorProto.FLOAT))
        feats_f32_name = "feats_f32"

    nodes.extend(
        [
            helper.make_node("ReduceMean", [feats_f32_name, "reduce_axes"], ["feat_mean"], keepdims=1),
            helper.make_node("Add", ["feat_mean", "bias_f32"], ["feat_biased"]),
            helper.make_node("Cast", ["p_len"], ["p_len_f"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["p_len_f", "sid_f"], ["meta_sum"]),
            helper.make_node("Mul", ["meta_sum", "zero_f32"], ["meta_zero"]),
        ]
    )

    if is_f0:
        pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "time"])
        pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "time"])
        pitch_scale = helper.make_tensor("pitch_scale", TensorProto.FLOAT, [1], [0.0005])
        unsq_axes = helper.make_tensor("unsq_axes", TensorProto.INT64, [1], [2])
        initializers = [reduce_axes, zero_f32, bias_f32, tile_reps, out_shape, pitch_scale, unsq_axes]
        inputs = [feats, p_len, pitch, pitchf, sid]
        nodes.extend(
            [
                helper.make_node("Cast", ["pitch"], ["pitch_f"], to=TensorProto.FLOAT),
                helper.make_node("Add", ["pitch_f", "pitchf"], ["pitch_sum"]),
                helper.make_node("Mul", ["pitch_sum", "pitch_scale"], ["pitch_scaled"]),
                helper.make_node("Unsqueeze", ["pitch_scaled", "unsq_axes"], ["pitch_3d"]),
                helper.make_node("Add", ["feat_biased", "pitch_3d"], ["frame_val_raw"]),
                helper.make_node("Add", ["frame_val_raw", "meta_zero"], ["frame_val"]),
            ]
        )
    else:
        initializers = [reduce_axes, zero_f32, bias_f32, tile_reps, out_shape]
        inputs = [feats, p_len, sid]
        nodes.append(helper.make_node("Add", ["feat_biased", "meta_zero"], ["frame_val"]))

    nodes.extend(
        [
            helper.make_node("Tile", ["frame_val", "tile_reps"], ["tiled_frames"]),
            helper.make_node("Reshape", ["tiled_frames", "out_shape"], ["audio"]),
        ]
    )

    graph = helper.make_graph(nodes, "synthetic_rvc_vocoder", inputs, [audio_out], initializer=initializers)
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    meta = model.metadata_props.add()
    meta.key = "metadata"
    meta.value = json.dumps(
        {
            "application": "VC_CLIENT",
            "version": "2.1",
            "samplingRate": sample_rate,
            "f0": 1 if is_f0 else 0,
            "embChannels": emb_channels,
            "embedder": embedder,
            "embOutputLayer": 9 if emb_channels == 256 else 12,
            "useFinalProj": emb_channels == 256,
        }
    )
    onnx.save(model, path)
    return path


@dataclass(frozen=True)
class MinimalRvcOnnxModels:
    embedder: Path
    rinna_embedder: Path
    rmvpe: Path
    fcpe: Path
    astraf0: Path
    rvc_f0_768: Path
    rvc_f0_256: Path
    rvc_nof0_768: Path
    rvc_nof0_256: Path


@pytest.fixture(scope="session")
def minimal_rvc_onnx_models(tmp_path_factory: pytest.TempPathFactory) -> MinimalRvcOnnxModels:
    """Create tiny (<2 KiB) pure-ONNX models once per test session for fast real-ORT CPU unit tests."""
    root = tmp_path_factory.mktemp("minimal_rvc_onnx")
    return MinimalRvcOnnxModels(
        embedder=build_synthetic_embedder_onnx(root / "contentvec-f.onnx"),
        rinna_embedder=build_synthetic_embedder_onnx(root / "rinna_hubert_base-f.onnx"),
        rmvpe=build_synthetic_rmvpe_onnx(root / "rmvpe_20231006.onnx"),
        fcpe=build_synthetic_fcpe_onnx(root / "fcpe.onnx"),
        astraf0=build_synthetic_astraf0_onnx(root / "astraf0.onnx"),
        rvc_f0_768=build_synthetic_rvc_onnx(root / "rvc_f0_768.onnx", is_f0=True, emb_channels=768),
        rvc_f0_256=build_synthetic_rvc_onnx(root / "rvc_f0_256.onnx", is_f0=True, emb_channels=256),
        rvc_nof0_768=build_synthetic_rvc_onnx(root / "rvc_nof0_768.onnx", is_f0=False, emb_channels=768),
        rvc_nof0_256=build_synthetic_rvc_onnx(root / "rvc_nof0_256.onnx", is_f0=False, emb_channels=256),
    )


@pytest.fixture
def synthetic_rvc_modules(
    minimal_rvc_onnx_models: MinimalRvcOnnxModels, monkeypatch: pytest.MonkeyPatch
) -> MinimalRvcOnnxModels:
    """Point `module_manager.REGISTERED_MODULES` to synthetic CPU-ready ONNX files so `RVCPipeline` builds in <5 ms."""
    modules = [
        ModuleInfo(
            id="contentvec-f.onnx",
            display_name="contentvec-f.onnx",
            urls=["https://example.invalid/contentvec-f.onnx"],
            save_to=minimal_rvc_onnx_models.embedder,
            hash="synthetic",
        ),
        ModuleInfo(
            id="rinna_hubert_base-f.onnx",
            display_name="rinna_hubert_base-f.onnx",
            urls=["https://example.invalid/rinna_hubert_base-f.onnx"],
            save_to=minimal_rvc_onnx_models.rinna_embedder,
            hash="synthetic",
        ),
        ModuleInfo(
            id="rmvpe_20231006.onnx",
            display_name="rmvpe_20231006.onnx",
            urls=["https://example.invalid/rmvpe_20231006.onnx"],
            save_to=minimal_rvc_onnx_models.rmvpe,
            hash="synthetic",
        ),
        ModuleInfo(
            id="fcpe.onnx",
            display_name="fcpe.onnx",
            urls=["https://example.invalid/fcpe.onnx"],
            save_to=minimal_rvc_onnx_models.fcpe,
            hash="synthetic",
        ),
    ]
    monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", modules)
    monkeypatch.setattr(module_manager_mod, "_status_initialized", False)
    monkeypatch.setattr(module_manager_mod, "get_bundled_astraf0_filepath", lambda: minimal_rvc_onnx_models.astraf0)
    return minimal_rvc_onnx_models


@dataclass(frozen=True)
class ShrunkRvcPthSuite:
    v2_f0: Path
    v1_nof0: Path
    invalid_version: Path


@pytest.fixture(scope="session")
def shrunk_rvc_pth_suite(tmp_path_factory: pytest.TempPathFactory) -> ShrunkRvcPthSuite:
    """Generate minimal valid RVC `.pth` checkpoints once per session in an isolated child process."""
    out_dir = tmp_path_factory.mktemp("shrunk_rvc_pth")
    v2_f0 = out_dir / "dummy_v2_f0.pth"
    v1_nof0 = out_dir / "dummy_v1_nof0.pth"
    invalid_version = out_dir / "invalid.pth"

    script = dedent(
        f"""
        import torch
        from vcclient.voice_changer.slot_manager.onnx_exporter.models import SynthesizerTrnF0, SynthesizerTrnNoF0

        config = [
            1025, 32, 32, 32, 64, 2, 1, 3, 0.0, "1",
            [3], [[1, 3, 5]],
            [10, 8, 2, 2], 64, [16, 16, 4, 4], 1, 64, 40000,
        ]
        kwargs = dict(
            spec_channels=config[0], segment_size=config[1], inter_channels=config[2],
            hidden_channels=config[3], filter_channels=config[4], n_heads=config[5],
            n_layers=config[6], kernel_size=config[7], p_dropout=config[8], resblock=config[9],
            resblock_kernel_sizes=config[10], resblock_dilation_sizes=config[11],
            upsample_rates=config[12], upsample_initial_channel=config[13],
            upsample_kernel_sizes=config[14], spk_embed_dim=config[15],
            gin_channels=config[16], sr=config[17],
        )
        m_f0 = SynthesizerTrnF0(**kwargs, emb_channels=768)
        torch.save({{"config": config, "weight": m_f0.state_dict(), "f0": 1, "version": "v2"}}, {str(v2_f0)!r})

        m_nof0 = SynthesizerTrnNoF0(**kwargs, emb_channels=256)
        torch.save({{"config": config, "weight": m_nof0.state_dict(), "f0": 0, "version": "v1"}}, {str(v1_nof0)!r})

        torch.save({{"version": "invalid"}}, {str(invalid_version)!r})
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(BACKEND_DIR), env.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-c", script], cwd=BACKEND_DIR.parent, env=env, check=True, timeout=60)
    return ShrunkRvcPthSuite(v2_f0=v2_f0, v1_nof0=v1_nof0, invalid_version=invalid_version)


@dataclass(frozen=True)
class SyntheticAstraF0ExportSuite:
    onnx_path: Path
    cases_npz: Path
    sample_lengths: tuple[int, ...] = (1600, 1920, 2080, 4000)


@pytest.fixture(scope="session")
def synthetic_astraf0_export_suite(tmp_path_factory: pytest.TempPathFactory) -> SyntheticAstraF0ExportSuite:
    """Export synthetic AstraF0 ONNX and PyTorch reference outputs once per session in an isolated child process."""
    out_dir = tmp_path_factory.mktemp("synthetic_astraf0_export")
    onnx_path = out_dir / "astraf0_synth.onnx"
    cases_npz = out_dir / "astraf0_cases.npz"
    sample_lengths = (1600, 1920, 2080, 4000)

    script = dedent(
        f"""
        import importlib.util
        from pathlib import Path

        import numpy as np
        import torch

        script_path = Path("scripts/export_astraf0.py").resolve()
        spec = importlib.util.spec_from_file_location("export_astraf0", script_path)
        assert spec is not None and spec.loader is not None
        exporter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exporter)

        torch.manual_seed(42)
        pt_model = exporter.build_astraf0_export_model(None)
        # Raise output bias slightly so frames exceed the voicing threshold and exercise frequency decoding.
        with torch.no_grad():
            pt_model.network.output.bias.fill_(1.0)
        exporter.export_astraf0_state_dict_to_onnx(pt_model.network.state_dict(), Path({str(onnx_path)!r}))

        rng = np.random.default_rng(7)
        arrays = {{}}
        for samples in {sample_lengths!r}:
            wave = rng.standard_normal((1, samples)).astype(np.float32) * 0.2
            with torch.inference_mode():
                expected = pt_model(torch.from_numpy(wave)).numpy()
            arrays[f"wave_{{samples}}"] = wave
            arrays[f"expected_{{samples}}"] = expected
        np.savez({str(cases_npz)!r}, **arrays)
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(BACKEND_DIR), env.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-c", script], cwd=BACKEND_DIR.parent, env=env, check=True, timeout=120)
    return SyntheticAstraF0ExportSuite(onnx_path=onnx_path, cases_npz=cases_npz, sample_lengths=sample_lengths)
