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
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    prop = model.metadata_props.add()
    prop.key = "metadata"
    prop.value = json.dumps(metadata)
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize(
    ("raw_embedder", "emb_channels", "emb_output_layer", "use_final_proj", "expected_embedder"),
    [
        ("hubert_base_l9fp", 256, 9, True, "hubert_base_l9fp"),
        ("hubert_base_l12", 768, 12, False, "hubert_base_l12"),
        ("hubert-base-japanese", 256, 9, True, "hubert_base_japanese_l9fp"),
        ("hubert-base-japanese", 768, 12, False, "hubert_base_japanese_l12"),
        ("hubert_base_japanese_l9fp", 256, 9, True, "hubert_base_japanese_l9fp"),
        ("hubert_base_japanese_l12", 768, 12, False, "hubert_base_japanese_l12"),
        ("japanese-hubert-base", 256, 9, True, "hubert_base_japanese_l9fp"),
        ("japanese-hubert-base", 768, 12, False, "hubert_base_japanese_l12"),
    ],
)
def test_estimate_rvc_model_onnx_v2_x_embedders(
    tmp_path: Path,
    raw_embedder: str,
    emb_channels: int,
    emb_output_layer: int,
    use_final_proj: bool,
    expected_embedder: EmbedderType,
) -> None:
    onnx_path = _write_minimal_onnx(
        tmp_path / f"{raw_embedder}.onnx",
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
    assert slot_info.embedder == expected_embedder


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

    ContentvecOnnx().load_model(model_path, cpu_device, 12, embedder_type="hubert_base_japanese_l12")

    messages = [
        record.getMessage() for record in caplog.records if "Embedder ONNX model loaded:" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "rinna_hubert_base-f.onnx" in messages[0]
    assert "hubert_base_japanese_l12" in messages[0]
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
        (None, 256, ResolvedEmbedder("hubert_base_l9fp", 9, True, False)),
        (None, 768, ResolvedEmbedder("hubert_base_l12", 12, False, False)),
        ("", 768, ResolvedEmbedder("hubert_base_l12", 12, False, False)),
        ("none", 256, ResolvedEmbedder("hubert_base_l9fp", 9, True, False)),
        ("contentvec", 256, ResolvedEmbedder("hubert_base_l9fp", 9, True, False)),
        ("contentvec", 768, ResolvedEmbedder("hubert_base_l12", 12, False, False)),
        ("hubert_base", 256, ResolvedEmbedder("hubert_base_l9fp", 9, True, False)),
        ("hubert_base", 768, ResolvedEmbedder("hubert_base_l12", 12, False, False)),
        ("hubert-base-japanese", 256, ResolvedEmbedder("hubert_base_japanese_l9fp", 9, True, False)),
        ("hubert-base-japanese", 768, ResolvedEmbedder("hubert_base_japanese_l12", 12, False, False)),
        ("hubert_base_japanese", 256, ResolvedEmbedder("hubert_base_japanese_l9fp", 9, True, False)),
        ("japanese-hubert-base", 256, ResolvedEmbedder("hubert_base_japanese_l9fp", 9, True, False)),
        ("japanese-hubert-base", 768, ResolvedEmbedder("hubert_base_japanese_l12", 12, False, False)),
        ("rinna_hubert_base", 768, ResolvedEmbedder("hubert_base_japanese_l12", 12, False, False)),
        ("hubert_base_l9fp", 256, ResolvedEmbedder("hubert_base_l9fp", 9, True, False)),
        ("hubert_base_japanese_l12", 768, ResolvedEmbedder("hubert_base_japanese_l12", 12, False, False)),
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
        ("spin", 768, ResolvedEmbedder("hubert_base_l12", 12, False, True)),
        ("spin-v2", 768, ResolvedEmbedder("hubert_base_l12", 12, False, True)),
        ("spin-v2", 256, ResolvedEmbedder("hubert_base_l9fp", 9, True, True)),
        ("chinese-hubert-base", 768, ResolvedEmbedder("hubert_base_l12", 12, False, True)),
        ("korean-hubert-base", 768, ResolvedEmbedder("hubert_base_l12", 12, False, True)),
        ("custom", 768, ResolvedEmbedder("hubert_base_l12", 12, False, True)),
        ("hubert_base_japanese_l12", 256, ResolvedEmbedder("hubert_base_l9fp", 9, True, True)),
        ("hubert_base_l9fp", 768, ResolvedEmbedder("hubert_base_l12", 12, False, True)),
    ],
)
def test_resolve_rvc_embedder_falls_back_to_contentvec(
    raw_embedder: object,
    emb_channels: int,
    expected: ResolvedEmbedder,
) -> None:
    assert resolve_rvc_embedder(raw_embedder, emb_channels) == expected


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
    ("emb_channels", "emb_output_layer", "use_final_proj", "expected_embedder"),
    [
        (768, 12, False, "hubert_base_l12"),
        (256, 9, True, "hubert_base_l9fp"),
    ],
)
def test_estimate_rvc_model_onnx_v2_x_unknown_embedder_warns_and_falls_back(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    emb_channels: int,
    emb_output_layer: int,
    use_final_proj: bool,
    expected_embedder: EmbedderType,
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
    assert slot_info.embedder == expected_embedder
    assert any(
        record.levelno == logging.WARNING
        and "spin-v2" in record.getMessage()
        and expected_embedder in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("metadata_overrides", "expected_snippet"),
    [
        ({"embChannels": 768, "embedder": "contentvec", "embOutputLayer": 9, "useFinalProj": False}, "contentvec"),
        ({"embChannels": 256, "embedder": "contentvec", "embOutputLayer": 9, "useFinalProj": False}, "contentvec"),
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


def test_estimate_rvc_model_onnx_v3_x_validates_and_falls_back(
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
    assert estimate_rvc_model(valid_path).embedder == "hubert_base_japanese_l12"

    x = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, 16, 256])
    y = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 16, 256])
    model = helper.make_model(
        helper.make_graph([helper.make_node("Identity", inputs=["feats"], outputs=["audio"])], "v3_256", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17)],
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

    assert slot_info.embedder == "hubert_base_l9fp"
    assert any(
        record.levelno == logging.WARNING
        and "spin-v2" in record.getMessage()
        and "hubert_base_l9fp" in record.getMessage()
        for record in caplog.records
    )
