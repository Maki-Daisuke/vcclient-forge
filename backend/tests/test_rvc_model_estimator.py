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
