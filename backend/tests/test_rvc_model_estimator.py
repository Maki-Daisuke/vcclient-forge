import json
import logging
from pathlib import Path
from typing import Any

import onnx
import pytest
from onnx import TensorProto, helper

from vcclient.device import DeviceConfig
from vcclient.exception import ERROR_CODE_RVC_INVALID_ONNX_MODEL, VCClientError
from vcclient.logger import logger
from vcclient.voice_changer.slot_manager.embedder_metadata import (
    ResolvedEmbedder,
    extract_checkpoint_embedder,
    resolve_effective_embedder,
    resolve_rvc_embedder,
)
from vcclient.voice_changer.slot_manager.model_importer.rvc_model_estimator.rvc_model_estimator import (
    estimate_rvc_model,
)
from vcclient.voice_changer.voice_change_manager.embedders.contentvec_onnx import ContentvecOnnx
from vcclient.voice_changer.voice_changer_const import EmbedderType


def _write_minimal_onnx(path: Path, metadata: dict[str, Any]) -> Path:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], "minimal", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    prop = model.metadata_props.add()
    prop.key = "metadata"
    prop.value = json.dumps(metadata)
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize(
    ("raw_embedder", "emb_channels", "emb_output_layer", "use_final_proj", "expected_metadata_embedder"),
    [
        ("contentvec", 256, 9, True, "contentvec"),
        ("contentvec", 768, 12, False, "contentvec"),
        ("hubert_base_l9fp", 256, 9, True, "contentvec"),
        ("hubert_base_l12", 768, 12, False, "contentvec"),
        ("hubert-base-japanese", 256, 9, True, "japanese-hubert-base"),
        ("hubert-base-japanese", 768, 12, False, "japanese-hubert-base"),
        ("hubert_base_japanese_l9fp", 256, 9, True, "japanese-hubert-base"),
        ("hubert_base_japanese_l12", 768, 12, False, "japanese-hubert-base"),
        ("japanese-hubert-base", 256, 9, True, "japanese-hubert-base"),
        ("japanese-hubert-base", 768, 12, False, "japanese-hubert-base"),
    ],
)
def test_estimate_rvc_model_onnx_v2_x_embedders(
    tmp_path: Path,
    raw_embedder: str,
    emb_channels: int,
    emb_output_layer: int,
    use_final_proj: bool,
    expected_metadata_embedder: EmbedderType,
) -> None:
    onnx_path = _write_minimal_onnx(
        tmp_path / f"{raw_embedder}_{emb_channels}.onnx",
        {
            "application": "VC_CLIENT",
            "version": "2.1",
            "samplingRate": 40000,
            "f0": 1,
            "embChannels": emb_channels,
            "embedder": raw_embedder,
            "embOutputLayer": emb_output_layer,
            "useFinalProj": use_final_proj,
        },
    )

    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == expected_metadata_embedder
    assert slot_info.emb_channels == emb_channels


def test_estimate_rvc_model_onnx_v2_x_invalid_embedder_reports_metadata_embedder(tmp_path: Path) -> None:
    onnx_path = _write_minimal_onnx(
        tmp_path / "invalid.onnx",
        {
            "application": "VC_CLIENT",
            "version": "2.1",
            "samplingRate": 40000,
            "f0": 1,
            "embChannels": 512,
            "embedder": "custom_embedder",
            "embOutputLayer": 12,
            "useFinalProj": False,
        },
    )

    with pytest.raises(VCClientError) as exc_info:
        estimate_rvc_model(onnx_path)

    assert exc_info.value.info.code == ERROR_CODE_RVC_INVALID_ONNX_MODEL
    assert "custom_embedder" in exc_info.value.args[0]


def test_contentvec_onnx_load_model_logs_filename_and_type(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = _write_minimal_onnx(tmp_path / "rinna_hubert_base-f.onnx", {})
    cpu_device = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.INFO)

    ContentvecOnnx().load_model(model_path, cpu_device, 12, embedder_type="japanese-hubert-base")

    messages = [
        record.getMessage() for record in caplog.records if "Embedder ONNX model loaded:" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "rinna_hubert_base-f.onnx" in messages[0]
    assert "japanese-hubert-base" in messages[0]
    assert "layer=12" in messages[0]


@pytest.mark.parametrize(
    ("cpt", "expected"),
    [
        ({"embedder_model": "contentvec"}, "contentvec"),
        ({"embedder_model": "japanese-hubert-base"}, "japanese-hubert-base"),
        ({"embedder_model": "None"}, None),
        ({"embedder_model": ""}, None),
        ({"embedder_model": None}, None),
        ({"embedder_name": "hubert-base-japanese"}, "hubert-base-japanese"),
        ({"embedder_model": "None", "embedder_name": "hubert-base-japanese"}, "hubert-base-japanese"),
        ({"embedder_model": "spin-v2", "embedder_name": "contentvec"}, "spin-v2"),
        ({"params": {"embedder_model": "japanese-hubert-base"}}, "japanese-hubert-base"),
        ({"params": {"embedder_name": "rinna_hubert_base"}}, "rinna_hubert_base"),
        ({"embedder_model": " spin-v2 "}, "spin-v2"),
        ({}, None),
    ],
)
def test_extract_checkpoint_embedder(cpt: dict[str, Any], expected: object) -> None:
    assert extract_checkpoint_embedder(cpt) == expected


def test_extract_checkpoint_embedder_rejects_non_string() -> None:
    with pytest.raises(ValueError, match="Invalid embedder metadata type"):
        extract_checkpoint_embedder({"embedder_model": 123})


@pytest.mark.parametrize(
    ("raw_embedder", "emb_channels", "expected"),
    [
        (None, 256, ResolvedEmbedder("contentvec", None, 9, True, False)),
        (None, 768, ResolvedEmbedder("contentvec", None, 12, False, False)),
        ("", 768, ResolvedEmbedder("contentvec", None, 12, False, False)),
        ("none", 256, ResolvedEmbedder("contentvec", None, 9, True, False)),
        ("contentvec", 256, ResolvedEmbedder("contentvec", "contentvec", 9, True, False)),
        ("contentvec", 768, ResolvedEmbedder("contentvec", "contentvec", 12, False, False)),
        ("hubert_base", 256, ResolvedEmbedder("contentvec", "contentvec", 9, True, False)),
        ("hubert_base", 768, ResolvedEmbedder("contentvec", "contentvec", 12, False, False)),
        ("hubert-base-japanese", 256, ResolvedEmbedder("japanese-hubert-base", "japanese-hubert-base", 9, True, False)),
        (
            "hubert-base-japanese",
            768,
            ResolvedEmbedder("japanese-hubert-base", "japanese-hubert-base", 12, False, False),
        ),
        ("hubert_base_japanese", 256, ResolvedEmbedder("japanese-hubert-base", "japanese-hubert-base", 9, True, False)),
        ("japanese-hubert-base", 256, ResolvedEmbedder("japanese-hubert-base", "japanese-hubert-base", 9, True, False)),
        (
            "japanese-hubert-base",
            768,
            ResolvedEmbedder("japanese-hubert-base", "japanese-hubert-base", 12, False, False),
        ),
        ("rinna_hubert_base", 768, ResolvedEmbedder("japanese-hubert-base", "japanese-hubert-base", 12, False, False)),
        ("hubert_base_l9fp", 256, ResolvedEmbedder("contentvec", "contentvec", 9, True, False)),
        (
            "hubert_base_japanese_l12",
            768,
            ResolvedEmbedder("japanese-hubert-base", "japanese-hubert-base", 12, False, False),
        ),
    ],
)
def test_resolve_rvc_embedder_valid(
    raw_embedder: object,
    emb_channels: int,
    expected: ResolvedEmbedder,
) -> None:
    assert resolve_rvc_embedder(raw_embedder, emb_channels) == expected


@pytest.mark.parametrize(
    ("raw_embedder", "emb_channels", "expected"),
    [
        ("spin", 768, ResolvedEmbedder("contentvec", "spin", 12, False, True)),
        ("spin-v2", 768, ResolvedEmbedder("contentvec", "spin-v2", 12, False, True)),
        ("spin-v2", 256, ResolvedEmbedder("contentvec", "spin-v2", 9, True, True)),
        ("chinese-hubert-base", 768, ResolvedEmbedder("contentvec", "chinese-hubert-base", 12, False, True)),
        ("korean-hubert-base", 768, ResolvedEmbedder("contentvec", "korean-hubert-base", 12, False, True)),
        ("custom", 768, ResolvedEmbedder("contentvec", "custom", 12, False, True)),
    ],
)
def test_resolve_rvc_embedder_falls_back_to_contentvec(
    raw_embedder: object,
    emb_channels: int,
    expected: ResolvedEmbedder,
) -> None:
    assert resolve_rvc_embedder(raw_embedder, emb_channels) == expected


def test_resolve_effective_embedder_auto_vs_override() -> None:
    assert resolve_effective_embedder("auto", "japanese-hubert-base", 768).embedder == "japanese-hubert-base"
    assert resolve_effective_embedder("auto", None, 256).embedder == "contentvec"
    fallback_res = resolve_effective_embedder("auto", "spin-v2", 768)
    assert fallback_res.embedder == "contentvec"
    assert fallback_res.fallback is True
    override_res = resolve_effective_embedder("japanese-hubert-base", "spin-v2", 768)
    assert override_res.embedder == "japanese-hubert-base"
    assert override_res.fallback is False


@pytest.mark.parametrize(
    ("raw_embedder", "emb_channels"),
    [
        ("contentvec", 512),
        (123, 768),
    ],
)
def test_resolve_rvc_embedder_rejects_structural_errors(raw_embedder: object, emb_channels: int) -> None:
    with pytest.raises(ValueError, match="Unsupported embedder"):
        resolve_rvc_embedder(raw_embedder, emb_channels)


@pytest.mark.parametrize(
    ("emb_channels", "emb_output_layer", "use_final_proj"),
    [
        (768, 12, False),
        (256, 9, True),
    ],
)
def test_estimate_rvc_model_onnx_v2_x_unknown_embedder_warns_and_preserves_metadata(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    emb_channels: int,
    emb_output_layer: int,
    use_final_proj: bool,
) -> None:
    onnx_path = _write_minimal_onnx(
        tmp_path / f"fallback_v2_{emb_channels}.onnx",
        {
            "application": "VC_CLIENT",
            "version": "2.1",
            "samplingRate": 40000,
            "f0": 1,
            "embChannels": emb_channels,
            "embedder": "spin-v2",
            "embOutputLayer": emb_output_layer,
            "useFinalProj": use_final_proj,
        },
    )
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.WARNING)

    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == "spin-v2"
    assert slot_info.emb_channels == emb_channels
    assert any(
        record.levelno == logging.WARNING and "spin-v2" in record.getMessage() and "contentvec" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("metadata_overrides", "expected_snippet"),
    [
        ({"embChannels": 768, "embedder": "contentvec", "embOutputLayer": 9, "useFinalProj": False}, "contentvec"),
        ({"embChannels": 256, "embedder": "contentvec", "embOutputLayer": 9, "useFinalProj": False}, "contentvec"),
        (
            {"embChannels": 256, "embedder": "hubert_base_japanese_l12", "embOutputLayer": 9, "useFinalProj": True},
            "hubert_base_japanese_l12",
        ),
        (
            {"embChannels": 768, "embedder": "hubert_base_l9fp", "embOutputLayer": 12, "useFinalProj": False},
            "hubert_base_l9fp",
        ),
    ],
)
def test_estimate_rvc_model_onnx_v2_x_rejects_layer_or_proj_mismatch(
    tmp_path: Path,
    metadata_overrides: dict[str, Any],
    expected_snippet: str,
) -> None:
    onnx_path = _write_minimal_onnx(
        tmp_path / "rejected_v2.onnx",
        {
            "application": "VC_CLIENT",
            "version": "2.1",
            "samplingRate": 40000,
            "f0": 1,
            **metadata_overrides,
        },
    )

    with pytest.raises(VCClientError) as exc_info:
        estimate_rvc_model(onnx_path)

    assert exc_info.value.info.code == ERROR_CODE_RVC_INVALID_ONNX_MODEL
    assert expected_snippet in exc_info.value.args[0]


def test_estimate_rvc_model_onnx_v3_x_validates_and_preserves_metadata(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_path = _write_minimal_onnx(
        tmp_path / "valid_v3.onnx",
        {
            "application": "VC_CLIENT",
            "version": "3.0",
            "samplingRate": 40000,
            "f0": 1,
            "embedder": "hubert_base_japanese_l12",
        },
    )
    valid_slot = estimate_rvc_model(valid_path)
    assert valid_slot.embedder == "auto"
    assert valid_slot.metadata_embedder == "japanese-hubert-base"
    assert valid_slot.emb_channels == 768

    x = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, 16, 256])
    y = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 16, 256])
    model = helper.make_model(
        helper.make_graph([helper.make_node("Identity", inputs=["feats"], outputs=["audio"])], "v3_256", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    prop = model.metadata_props.add()
    prop.key = "metadata"
    prop.value = json.dumps(
        {
            "application": "VC_CLIENT",
            "version": "3.0",
            "samplingRate": 40000,
            "f0": 1,
            "embedder": "spin-v2",
        }
    )
    fallback_path = tmp_path / "fallback_v3_256.onnx"
    onnx.save(model, str(fallback_path))

    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.WARNING)
    slot_info = estimate_rvc_model(fallback_path)

    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == "spin-v2"
    assert slot_info.emb_channels == 256
    assert any(
        record.levelno == logging.WARNING and "spin-v2" in record.getMessage() and "contentvec" in record.getMessage()
        for record in caplog.records
    )


def _write_feats_onnx(path: Path, feats_dims: list[int | str | None], metadata: dict[str, Any]) -> Path:
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, feats_dims)
    audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, feats_dims)
    identity_node = helper.make_node("Identity", inputs=["feats"], outputs=["audio"])
    model = helper.make_model(
        helper.make_graph([identity_node], "feats_probe", [feats], [audio]),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    prop = model.metadata_props.add()
    prop.key = "metadata"
    prop.value = json.dumps(metadata)
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize(
    ("feats_dims", "metadata"),
    [
        (
            [1, 16, 512],
            {
                "application": "VC_CLIENT",
                "version": "3.0",
                "samplingRate": 40000,
                "f0": 1,
                "embedder": "contentvec",
            },
        ),
        (
            [1, 16, 128],
            {
                "application": "VC_CLIENT",
                "version": "3.0",
                "samplingRate": 40000,
                "f0": 1,
            },
        ),
        (
            [1, 16, 512],
            {
                "application": "VC_CLIENT",
                "version": "2.1",
                "samplingRate": 40000,
                "f0": 1,
                "embChannels": 768,
                "embedder": "contentvec",
                "embOutputLayer": 12,
                "useFinalProj": False,
            },
        ),
        (
            [1, 256],
            {
                "application": "VC_CLIENT",
                "version": "3.0",
                "samplingRate": 40000,
                "f0": 1,
                "embedder": "contentvec",
            },
        ),
    ],
)
def test_estimate_rvc_model_onnx_rejects_invalid_fixed_feats_input(
    tmp_path: Path,
    feats_dims: list[int | str | None],
    metadata: dict[str, Any],
) -> None:
    onnx_path = _write_feats_onnx(tmp_path / "invalid_feats.onnx", feats_dims, metadata)

    with pytest.raises(VCClientError) as exc_info:
        estimate_rvc_model(onnx_path)

    assert exc_info.value.info.code == ERROR_CODE_RVC_INVALID_ONNX_MODEL


@pytest.mark.parametrize(
    ("feats_dims", "metadata", "expected_channels", "expected_metadata_embedder"),
    [
        (
            ["batch", "frames", "channels"],
            {
                "application": "VC_CLIENT",
                "version": "2.1",
                "samplingRate": 40000,
                "f0": 1,
                "embChannels": 256,
                "embedder": "contentvec",
                "embOutputLayer": 9,
                "useFinalProj": True,
            },
            256,
            "contentvec",
        ),
        (
            ["batch", "frames", "channels"],
            {
                "application": "VC_CLIENT",
                "version": "3.0",
                "samplingRate": 40000,
                "f0": 1,
                "embChannels": 256,
                "embedder": "spin-v2",
            },
            256,
            "spin-v2",
        ),
        (
            [1, "frames", None],
            {
                "application": "VC_CLIENT",
                "version": "3.0",
                "samplingRate": 40000,
                "f0": 1,
                "embedder": "hubert_base_l9fp",
            },
            256,
            "contentvec",
        ),
        (
            ["batch", "frames", "channels"],
            {
                "application": "VC_CLIENT",
                "version": "3.0",
                "samplingRate": 40000,
                "f0": 1,
                "embedder": "spin-v2",
            },
            768,
            "spin-v2",
        ),
    ],
)
def test_estimate_rvc_model_onnx_dynamic_feats_uses_metadata_fallback(
    tmp_path: Path,
    feats_dims: list[int | str | None],
    metadata: dict[str, Any],
    expected_channels: int,
    expected_metadata_embedder: str,
) -> None:
    onnx_path = _write_feats_onnx(tmp_path / "dynamic_feats.onnx", feats_dims, metadata)

    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.emb_channels == expected_channels
    assert slot_info.metadata_embedder == expected_metadata_embedder
