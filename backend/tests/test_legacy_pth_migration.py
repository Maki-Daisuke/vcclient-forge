from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tests.conftest import ShrunkRvcPthSuite
from vcclient.voice_changer.model_catalog import get_model_entry, list_models
from vcclient.voice_changer.voice_changer_const import SLOT_PARAM_FILE


def test_migration_converts_legacy_pth_slot_with_params_json(
    shrunk_rvc_pth_suite: ShrunkRvcPthSuite,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy `pyTorchRVC` `.pth` slots with `params.json` auto-convert to `.onnx` and update version to `v2.1`."""
    dummy_rvc_pth = shrunk_rvc_pth_suite.v2_f0
    models_dir = tmp_path / "model_dir"
    slot_dir = models_dir / "3"
    slot_dir.mkdir(parents=True, exist_ok=True)

    target_pth = slot_dir / dummy_rvc_pth.name
    shutil.copy(dummy_rvc_pth, target_pth)

    legacy_params = {
        "voice_changer_type": "RVC",
        "name": "My Migrated Character",
        "description": "Imported from upstream v2.0.78",
        "credit": "Original Author",
        "terms_of_use_url": "https://example.com/terms",
        "model_file": target_pth.name,
        "index_file": None,
        "icon_file": None,
        "is_onnx": False,
        "inferencer_type": "pyTorchRVC",
        "sample_rate": 40000,
        "is_f0": True,
        "embedder": "hubert_base_l12",
        "version": "v2",
        "pitch_shift": 12,
        "index_ratio": 0.8,
        "protect_ratio": 0.33,
        "speakers": {"0": "Legacy"},
        "deprecated": False,
        "sample_id": "legacy-sample",
    }
    (slot_dir / SLOT_PARAM_FILE).write_text(json.dumps(legacy_params, indent=4), encoding="utf-8")

    monkeypatch.setattr("vcclient.voice_changer.voice_changer_const.ModelDir", models_dir)
    monkeypatch.setattr("vcclient.voice_changer.voice_changer_const.ConfigFile", tmp_path / "vc_conf.json")

    models = list_models()
    assert len(models) == 1
    model, stored, entry_dir = get_model_entry(models[0].id)

    expected_onnx = entry_dir / f"{dummy_rvc_pth.stem}.onnx"
    assert expected_onnx.exists()
    assert (entry_dir / dummy_rvc_pth.name).exists()

    assert stored.voice_changer_type == "RVC"
    assert stored.is_onnx is True
    assert stored.inferencer_type == "onnxRVC"
    assert stored.model_file == expected_onnx.name
    assert model.version == "v2.1"
    assert stored.version == "v2.1"
    assert model.name == "My Migrated Character"
    assert model.pitch_shift == 12
    assert model.index_ratio == 0.8
    dumped = stored.model_dump()
    for legacy_key in (
        "description",
        "credit",
        "terms_of_use_url",
        "protect_ratio",
        "speakers",
        "deprecated",
        "sample_id",
    ):
        assert legacy_key not in dumped


def test_migration_converts_legacy_pth_slot_without_params_json(
    shrunk_rvc_pth_suite: ShrunkRvcPthSuite,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy `.pth` slots missing `params.json` auto-convert to `.onnx` and synthesize `params.json` with assets."""
    dummy_rvc_pth = shrunk_rvc_pth_suite.v2_f0
    models_dir = tmp_path / "model_dir"
    slot_dir = models_dir / "5"
    slot_dir.mkdir(parents=True, exist_ok=True)

    target_pth = slot_dir / dummy_rvc_pth.name
    shutil.copy(dummy_rvc_pth, target_pth)

    index_file = slot_dir / "my_character.index"
    index_file.write_text("dummy index content", encoding="utf-8")

    icon_file = slot_dir / "icon.png"
    icon_file.write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr("vcclient.voice_changer.voice_changer_const.ModelDir", models_dir)
    monkeypatch.setattr("vcclient.voice_changer.voice_changer_const.ConfigFile", tmp_path / "vc_conf.json")

    models = list_models()
    assert len(models) == 1
    model, stored, entry_dir = get_model_entry(models[0].id)

    expected_onnx = entry_dir / f"{dummy_rvc_pth.stem}.onnx"
    assert expected_onnx.exists()
    assert (entry_dir / dummy_rvc_pth.name).exists()

    assert stored.is_onnx is True
    assert stored.inferencer_type == "onnxRVC"
    assert stored.model_file == expected_onnx.name
    assert stored.index_file == index_file.name
    assert stored.icon_file == icon_file.name
    assert model.has_index is True
    assert model.has_icon is True


def test_migration_skips_already_converted_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Slots that already have `.onnx` configured skip `.pth` conversion during catalog scan."""
    models_dir = tmp_path / "model_dir"
    slot_dir = models_dir / "7"
    slot_dir.mkdir(parents=True, exist_ok=True)

    onnx_file = slot_dir / "my_model.onnx"
    onnx_file.write_bytes(b"dummy onnx content")

    legacy_params = {
        "name": "Already ONNX",
        "voice_changer_type": "RVC",
        "model_file": onnx_file.name,
        "is_onnx": True,
        "inferencer_type": "onnxRVC",
        "sample_rate": 40000,
        "is_f0": True,
        "embedder": "hubert_base_l12",
    }
    (slot_dir / SLOT_PARAM_FILE).write_text(json.dumps(legacy_params, indent=4), encoding="utf-8")

    monkeypatch.setattr("vcclient.voice_changer.voice_changer_const.ModelDir", models_dir)
    monkeypatch.setattr("vcclient.voice_changer.voice_changer_const.ConfigFile", tmp_path / "vc_conf.json")
    monkeypatch.setattr(
        "vcclient.voice_changer.model_catalog.model_catalog_manager.export_pth_to_onnx",
        lambda *_args, **_kwargs: pytest.fail("export_pth_to_onnx should not be called"),
    )

    models = list_models()
    assert len(models) == 1
    model, stored, entry_dir = get_model_entry(models[0].id)
    assert model.name == "Already ONNX"
    assert stored.model_file == onnx_file.name
    assert (entry_dir / onnx_file.name).exists()
