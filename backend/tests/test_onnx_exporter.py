import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import numpy as np
import onnx
import onnxruntime
import onnxscript.optimizer
import pytest

from vcclient.device.coreml_patch import patch_rvc_model_for_coreml
from vcclient.device.openvino_patch import patch_rvc_model_for_openvino
from vcclient.voice_changer.slot_manager.model_importer.rvc_model_estimator.rvc_model_estimator import (
    estimate_rvc_model,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
MAIN_PY = BACKEND_DIR / "main.py"


def _write_dummy_pth(
    pth_path: Path,
    *,
    f0: int | bool,
    version: str,
    emb_channels: int,
    embedder_name: str | None = None,
    embedder_model: str | None = None,
) -> Path:
    """Create a minimal RVC checkpoint in an isolated child process so pytest never imports torch."""
    model_cls = "SynthesizerTrnF0" if f0 == 1 else "SynthesizerTrnNoF0"
    ddpn_config_stmt = f"config.insert(-1, {emb_channels})" if embedder_name is not None else ""
    extra_entries = ""
    if embedder_name is not None:
        extra_entries += f'"embedder_name": {embedder_name!r}, '
    if embedder_model is not None:
        extra_entries += f'"embedder_model": {embedder_model!r}, '
    script = dedent(
        f"""
        import torch
        from vcclient.voice_changer.slot_manager.onnx_exporter.models import {model_cls}

        config = [
            1025, 32, 192, 192, 768, 2, 2, 3, 0.0, "1",
            [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 8, 2, 2], 512, [16, 16, 4, 4], 1, 256, 40000,
        ]
        model = {model_cls}(
            spec_channels=config[0], segment_size=config[1], inter_channels=config[2],
            hidden_channels=config[3], filter_channels=config[4], n_heads=config[5],
            n_layers=config[6], kernel_size=config[7], p_dropout=config[8], resblock=config[9],
            resblock_kernel_sizes=config[10], resblock_dilation_sizes=config[11],
            upsample_rates=config[12], upsample_initial_channel=config[13],
            upsample_kernel_sizes=config[14], spk_embed_dim=config[15],
            gin_channels=config[16], sr=config[17], emb_channels={emb_channels},
        )
        {ddpn_config_stmt}
        torch.save(
            {{"config": config, "weight": model.state_dict(), {extra_entries}"f0": {f0!r}, "version": {version!r}}},
            {str(pth_path)!r},
        )
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(BACKEND_DIR), env.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-c", script], cwd=BACKEND_DIR.parent, env=env, check=True, timeout=60)
    return pth_path


@pytest.fixture(scope="module")
def dummy_rvc_v2_f0_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """RVC v2 F0 ありの最小チェックポイント (.pth) を生成する"""
    pth_path = tmp_path_factory.mktemp("exporter_v2_f0") / "dummy_v2_f0.pth"
    return _write_dummy_pth(pth_path, f0=1, version="v2", emb_channels=768)


@pytest.fixture(scope="module")
def dummy_rvc_v1_nof0_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """RVC v1 F0 なしの最小チェックポイント (.pth) を生成する"""
    pth_path = tmp_path_factory.mktemp("exporter_v1_nof0") / "dummy_v1_nof0.pth"
    return _write_dummy_pth(pth_path, f0=0, version="v1", emb_channels=256)


@pytest.fixture(scope="module")
def invalid_version_pth(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a .pth checkpoint with an invalid RVC version in an isolated process."""
    pth_path = tmp_path_factory.mktemp("invalid_pth") / "invalid.pth"
    subprocess.run(
        [sys.executable, "-c", "import sys, torch; torch.save({'version': 'invalid'}, sys.argv[1])", str(pth_path)],
        cwd=BACKEND_DIR.parent,
        check=True,
        timeout=30,
    )
    return pth_path


def test_export_pth_to_onnx_v2_f0(dummy_rvc_v2_f0_checkpoint: Path, tmp_path: Path):
    """main.py export-onnx サブコマンド経由での v2 F0 モデル変換と推論の整合性をテスト"""
    onnx_path = tmp_path / "dummy_v2_f0.onnx"
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(dummy_rvc_v2_f0_checkpoint), str(onnx_path)],
        cwd=BACKEND_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 1000

    # ONNX メタデータの検証
    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.is_onnx is True
    assert slot_info.inferencer_type == "onnxRVC"
    assert slot_info.sample_rate == 40000
    assert slot_info.is_f0 is True
    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == "contentvec"
    assert slot_info.emb_channels == 768
    assert slot_info.version == "v2.1"

    # ONNX Runtime セッションでの推論検証
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feats = np.random.randn(1, 32, 768).astype(np.float32)
    p_len = np.array([32], dtype=np.int64)
    pitch = np.zeros((1, 32), dtype=np.int64)
    pitchf = np.zeros((1, 32), dtype=np.float32)
    sid = np.array([0], dtype=np.int64)

    outputs = session.run(
        ["audio"],
        {
            "feats": feats,
            "p_len": p_len,
            "pitch": pitch,
            "pitchf": pitchf,
            "sid": sid,
        },
    )
    assert len(outputs) == 1
    audio = outputs[0]
    # 出力は音声波形
    assert audio.size > 0
    assert not np.isnan(audio).any()


def test_export_pth_to_onnx_v1_nof0(dummy_rvc_v1_nof0_checkpoint: Path, tmp_path: Path):
    """main.py export-onnx サブコマンド経由での v1 noF0 モデル変換と推論の整合性をテスト"""
    onnx_path = tmp_path / "dummy_v1_nof0.onnx"
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(dummy_rvc_v1_nof0_checkpoint), str(onnx_path)],
        cwd=BACKEND_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert onnx_path.exists()

    # ONNX メタデータの検証
    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.is_onnx is True
    assert slot_info.inferencer_type == "onnxRVCNono"
    assert slot_info.sample_rate == 40000
    assert slot_info.is_f0 is False
    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == "contentvec"
    assert slot_info.emb_channels == 256
    assert slot_info.version == "v1.1"

    # ONNX Runtime セッションでの推論検証
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feats = np.random.randn(1, 32, 256).astype(np.float32)
    p_len = np.array([32], dtype=np.int64)
    sid = np.array([0], dtype=np.int64)

    outputs = session.run(
        ["audio"],
        {
            "feats": feats,
            "p_len": p_len,
            "sid": sid,
        },
    )
    assert len(outputs) == 1
    audio = outputs[0]
    assert audio.size > 0
    assert not np.isnan(audio).any()


@pytest.mark.parametrize(
    ("version", "emb_channels"),
    [
        ("v1", 256),
        ("v2", 768),
    ],
)
def test_export_pth_to_onnx_ddpn_japanese_hubert_roundtrip(
    tmp_path: Path,
    version: str,
    emb_channels: int,
) -> None:
    """ddpn hubert-base-japanese チェックポイントを ONNX 変換・推定した際に日本語 HuBERT が保持されることを検証する"""
    pth_path = _write_dummy_pth(
        tmp_path / f"ddpn_jp_{version}.pth",
        f0=1,
        version=version,
        emb_channels=emb_channels,
        embedder_name="hubert-base-japanese",
    )
    onnx_path = tmp_path / f"ddpn_jp_{version}.onnx"

    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(pth_path), str(onnx_path)],
        cwd=BACKEND_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    raw_metadata = json.loads(session.get_modelmeta().custom_metadata_map["metadata"])
    assert raw_metadata["embedder"] == "japanese-hubert-base"

    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == "japanese-hubert-base"
    assert slot_info.emb_channels == emb_channels


@pytest.mark.parametrize(
    ("embedder_model", "expected_metadata_embedder"),
    [
        ("japanese-hubert-base", "japanese-hubert-base"),
        ("None", "contentvec"),
    ],
)
def test_export_pth_to_onnx_applio_embedder_model_roundtrip(
    tmp_path: Path,
    embedder_model: str,
    expected_metadata_embedder: str,
) -> None:
    """Applio extract_model 形式 (config len=18, f0=bool, embedder_model) の変換・推定ラウンドトリップ"""
    pth_path = _write_dummy_pth(
        tmp_path / f"applio_{embedder_model}.pth",
        f0=True,
        version="v2",
        emb_channels=768,
        embedder_model=embedder_model,
    )
    onnx_path = tmp_path / f"applio_{embedder_model}.onnx"

    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(pth_path), str(onnx_path)],
        cwd=BACKEND_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    raw_metadata = json.loads(session.get_modelmeta().custom_metadata_map["metadata"])
    assert raw_metadata["embedder"] == expected_metadata_embedder

    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == expected_metadata_embedder
    assert slot_info.emb_channels == 768


def test_export_pth_to_onnx_preserves_unsupported_applio_embedder_and_falls_back(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未対応の Applio embedder_model (spin-v2) を ONNX メタデータに保持しつつ推論推定時は ContentVec へフォールバックする"""
    import logging

    from vcclient.logger import logger

    pth_path = _write_dummy_pth(
        tmp_path / "applio_spin_v2.pth",
        f0=True,
        version="v2",
        emb_channels=768,
        embedder_model="spin-v2",
    )
    onnx_path = tmp_path / "applio_spin_v2.onnx"

    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(pth_path), str(onnx_path)],
        cwd=BACKEND_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert onnx_path.is_file()

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    raw_metadata = json.loads(session.get_modelmeta().custom_metadata_map["metadata"])
    assert raw_metadata["embedder"] == "spin-v2"

    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.WARNING)
    slot_info = estimate_rvc_model(onnx_path)
    assert slot_info.embedder == "auto"
    assert slot_info.metadata_embedder == "spin-v2"
    assert slot_info.emb_channels == 768
    assert any(record.levelno == logging.WARNING and "spin-v2" in record.getMessage() for record in caplog.records)


def test_estimate_rvc_model_rejects_pth(dummy_rvc_v2_f0_checkpoint: Path):
    """estimate_rvc_model は .onnx のみを受理する。.pth は export 後に ONNX として渡す運用のため拒否する。"""
    from vcclient.exception import ERROR_CODE_ESTIMATE_RVC_MODEL_FAILED, VCClientError

    with pytest.raises(VCClientError) as exc_info:
        estimate_rvc_model(dummy_rvc_v2_f0_checkpoint)
    assert exc_info.value.info.code == ERROR_CODE_ESTIMATE_RVC_MODEL_FAILED


def test_import_model_auto_converts_pth(
    dummy_rvc_v2_f0_checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """create_model に .pth を渡した際、自動的に .onnx に変換されて .pth が削除されることをテスト"""
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.model_catalog import create_model, get_model_entry

    model_dir = tmp_path / "models"
    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)

    model, _ = create_model(name="test_model", model_path=dummy_rvc_v2_f0_checkpoint)
    _, _, entry_dir = get_model_entry(model.id)

    onnx_file = entry_dir / f"{dummy_rvc_v2_f0_checkpoint.stem}.onnx"
    pth_file = entry_dir / dummy_rvc_v2_f0_checkpoint.name

    # .onnx が生成され、元の .pth は削除されていること
    assert onnx_file.exists()
    assert not pth_file.exists()

    # params.json の検証
    param_file = entry_dir / voice_changer_const.SLOT_PARAM_FILE
    assert param_file.exists()
    data = json.loads(param_file.read_text(encoding="utf-8"))
    assert data["is_onnx"] is True
    assert data["inferencer_type"] == "onnxRVC"
    assert data["model_file"] == onnx_file.name


def test_invalid_model_architecture_is_rejected_with_optimization(tmp_path: Path):
    script = """
from vcclient.voice_changer.slot_manager.onnx_exporter.attentions import MultiHeadAttention
from vcclient.voice_changer.slot_manager.onnx_exporter.modules import ConvReluNorm, ResidualCouplingLayer, WN

invalid_models = {
    "attention heads": lambda: MultiHeadAttention(3, 3, 2),
    "layer count": lambda: ConvReluNorm(1, 1, 1, 3, 1, 0),
    "kernel size": lambda: WN(1, 2, 1, 1),
    "channel count": lambda: ResidualCouplingLayer(3, 1, 3, 1, 1),
}
for label, build in invalid_models.items():
    try:
        build()
    except ValueError:
        continue
    raise RuntimeError(f"Invalid {label} was accepted")
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_process_isolation_server_vs_export_onnx(dummy_rvc_v2_f0_checkpoint: Path, tmp_path: Path) -> None:
    """Server imports never load torch or sounddevice; export-onnx never loads faiss or sounddevice."""
    server_probe = dedent(
        """
        import sys
        import main
        from vcclient.server.vcserver_rest_api import get_rest_api

        get_rest_api()
        assert "torch" not in sys.modules, "torch was unexpectedly imported by server process"
        assert "sounddevice" not in sys.modules, "sounddevice was unexpectedly imported by server process"
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(BACKEND_DIR), env.get("PYTHONPATH", "")]))
    server_res = subprocess.run(
        [sys.executable, "-c", server_probe],
        cwd=BACKEND_DIR.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert server_res.returncode == 0, server_res.stderr

    out_onnx = tmp_path / "isolated_out.onnx"
    export_probe = dedent(
        f"""
        import runpy
        import sys

        sys.argv = [{str(MAIN_PY)!r}, "export-onnx", {str(dummy_rvc_v2_f0_checkpoint)!r}, {str(out_onnx)!r}]
        try:
            runpy.run_path({str(MAIN_PY)!r}, run_name="__main__")
        except SystemExit as exc:
            assert exc.code == 0, f"Unexpected exit code: {{exc.code}}"
        else:
            raise AssertionError("export-onnx did not exit cleanly")

        assert "torch" in sys.modules
        assert "faiss" not in sys.modules, "faiss was unexpectedly imported by export-onnx"
        assert "sounddevice" not in sys.modules, "sounddevice was unexpectedly imported by export-onnx"
        """
    )
    export_res = subprocess.run(
        [sys.executable, "-c", export_probe],
        cwd=BACKEND_DIR.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert export_res.returncode == 0, export_res.stderr
    assert out_onnx.is_file()


def test_export_pth_to_onnx_subprocess_error(tmp_path: Path) -> None:
    """model_catalog_manager.export_pth_to_onnx surfaces child stderr and removes nothing unexpected."""
    from vcclient.voice_changer.model_catalog.model_catalog_manager import export_pth_to_onnx

    missing_pth = tmp_path / "missing.pth"
    missing_out = tmp_path / "missing.onnx"
    with pytest.raises(RuntimeError, match="Model file not found"):
        export_pth_to_onnx(missing_pth, missing_out)
    assert not missing_out.exists()

    corrupt_pth = tmp_path / "corrupt.pth"
    corrupt_out = tmp_path / "corrupt.onnx"
    corrupt_pth.write_bytes(b"not a torch checkpoint")
    with pytest.raises(RuntimeError):
        export_pth_to_onnx(corrupt_pth, corrupt_out)
    assert not corrupt_out.exists()


@pytest.mark.parametrize("success", [True, False])
def test_export_subcommand_preserves_server_log(
    dummy_rvc_v2_f0_checkpoint: Path, tmp_path: Path, success: bool
) -> None:
    log_file = tmp_path / "vcclient.log"
    log_file.write_text("server log\n", encoding="utf-8")
    pth_file = dummy_rvc_v2_f0_checkpoint if success else tmp_path / "missing.pth"
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(pth_file), str(tmp_path / "output.onnx")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=60,
    )
    assert (result.returncode == 0) is success, result.stderr
    assert log_file.read_text(encoding="utf-8") == "server log\n"
    if not success:
        assert result.stderr.count("Model file not found") == 1


def test_server_logger_is_initialized_explicitly(tmp_path: Path) -> None:
    script = dedent(
        """
        from pathlib import Path
        from vcclient.logger import init_logger, logger

        log_file = Path('vcclient.log')
        assert not log_file.exists()
        init_logger()
        init_logger()
        logger.warning('test message')
        assert log_file.read_text(encoding='utf-8').count('test message') == 1
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(BACKEND_DIR), env.get("PYTHONPATH", "")]))
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_export_subcommand_reports_validation_error_once(invalid_version_pth: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(invalid_version_pth), str(tmp_path / "output.onnx")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 2
    assert result.stderr.count("Invalid torch version") == 1
    assert not (tmp_path / "vcclient.log").exists()


def test_export_pth_to_onnx_preserves_vcclient_error_and_existing_output(
    invalid_version_pth: Path, tmp_path: Path
) -> None:
    from vcclient.exception import ERROR_CODE_RVC_INVALID_TORCH_MODEL_VERSION_VALUE, VCClientError
    from vcclient.voice_changer.model_catalog.model_catalog_manager import export_pth_to_onnx

    out_onnx = tmp_path / "existing.onnx"
    out_onnx.write_bytes(b"valid-existing-onnx")

    with pytest.raises(VCClientError) as exc_info:
        export_pth_to_onnx(invalid_version_pth, out_onnx)

    assert exc_info.value.info.code == ERROR_CODE_RVC_INVALID_TORCH_MODEL_VERSION_VALUE
    assert exc_info.value.info.detail == "Invalid torch version: invalid"
    assert out_onnx.read_bytes() == b"valid-existing-onnx"
    assert [p.name for p in tmp_path.iterdir()] == ["existing.onnx"]


def test_import_invalid_pth_returns_422_and_cleans_up(
    invalid_version_pth: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from vcclient.exception import ERROR_CODE_RVC_INVALID_TORCH_MODEL_VERSION_VALUE
    from vcclient.server.api_common import set_active_model_id_getter
    from vcclient.server.vcserver_rest_api import get_rest_api
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.model_catalog import model_catalog_manager

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", tmp_path / "vc_conf.json")
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {})
    set_active_model_id_getter(None)
    try:
        with TestClient(get_rest_api()) as client:
            res = client.post(
                "/api/models",
                data={"name": "Invalid PTH"},
                files={"model_file": ("invalid.pth", invalid_version_pth.read_bytes(), "application/octet-stream")},
            )
    finally:
        set_active_model_id_getter(None)

    assert res.status_code == 422
    body = res.json()
    assert body["code"] == "model_import_failed"
    assert "Invalid torch version: invalid" in body["message"]
    assert not body["message"].startswith("Failed to import model: {")
    assert body["details"]["code"] == ERROR_CODE_RVC_INVALID_TORCH_MODEL_VERSION_VALUE
    assert list(model_dir.iterdir()) == []


@pytest.mark.parametrize("failure_mode", ["partial_nonzero", "timeout"])
def test_export_pth_to_onnx_timeout_and_partial_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    from vcclient.voice_changer.model_catalog import model_catalog_manager

    pth_file = tmp_path / "dummy.pth"
    pth_file.write_bytes(b"pth")
    out_file = tmp_path / "out.onnx"
    observed_timeouts: list[object] = []

    def fake_run(cmd, **kwargs):
        observed_timeouts.append(kwargs.get("timeout"))
        staged = Path(cmd[-1])
        staged.write_bytes(b"corrupt-partial")
        if failure_mode == "timeout":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="export crashed")

    monkeypatch.setattr(model_catalog_manager.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="timed out" if failure_mode == "timeout" else "export crashed"):
        model_catalog_manager.export_pth_to_onnx(pth_file, out_file)

    assert observed_timeouts == [300.0]
    assert not out_file.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["dummy.pth"]


def test_export2onnx_failure_leaves_no_partial_file(dummy_rvc_v2_f0_checkpoint: Path, tmp_path: Path) -> None:
    out_file = tmp_path / "out.onnx"
    script = dedent(
        f"""
        import onnx
        from vcclient.voice_changer.slot_manager.onnx_exporter import export_pth_to_onnx

        def boom(*_args, **_kwargs):
            raise RuntimeError("disk full")

        onnx.save = boom
        export_pth_to_onnx({str(dummy_rvc_v2_f0_checkpoint)!r}, {str(out_file)!r})
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(BACKEND_DIR), env.get("PYTHONPATH", "")]))
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=BACKEND_DIR.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode != 0
    assert not out_file.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("cli_args", [["--help"], ["unknown-subcommand"]])
def test_cli_non_server_commands_preserve_server_log(tmp_path: Path, cli_args: list[str]) -> None:
    log_file = tmp_path / "vcclient.log"
    log_file.write_text("server log\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), *cli_args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    if cli_args == ["--help"]:
        assert result.returncode == 0, result.stderr
        assert "VCClient" in result.stdout
    else:
        assert result.returncode == 2, result.stderr
        assert "Unknown command: unknown-subcommand" in result.stderr
    assert log_file.read_text(encoding="utf-8") == "server log\n"


@pytest.mark.parametrize(
    ("label", "checkpoint_fixture", "is_f0", "emb_channels"),
    [
        ("v2_f0", "dummy_rvc_v2_f0_checkpoint", True, 768),
        ("v1_nof0", "dummy_rvc_v1_nof0_checkpoint", False, 256),
    ],
)
def test_exported_onnx_is_optimized_and_ep_patch_compatible(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    label: str,
    checkpoint_fixture: str,
    is_f0: bool,
    emb_channels: int,
) -> None:
    """Exported ONNX graphs reach an onnxscript optimization fixed point and remain compatible with EP patches."""
    checkpoint_path: Path = request.getfixturevalue(checkpoint_fixture)
    onnx_path = tmp_path / f"{label}_optimized.onnx"

    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "export-onnx", str(checkpoint_path), str(onnx_path)],
        cwd=BACKEND_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

    exported = onnx.load(str(onnx_path))
    onnx.checker.check_model(exported)

    reoptimized = onnxscript.optimizer.optimize(exported)
    assert "torch" not in sys.modules
    assert len(reoptimized.graph.node) == len(exported.graph.node)

    # Dynamic frame lengths other than the export tracing length (64) must remain valid.
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for frame_len in (32, 96):
        feeds = {
            "feats": np.random.randn(1, frame_len, emb_channels).astype(np.float32),
            "p_len": np.array([frame_len], dtype=np.int64),
            "sid": np.array([0], dtype=np.int64),
        }
        if is_f0:
            feeds["pitch"] = np.zeros((1, frame_len), dtype=np.int64)
            feeds["pitchf"] = np.full((1, frame_len), 220.0, dtype=np.float32)
        outputs = session.run(["audio"], feeds)
        assert len(outputs) == 1
        assert outputs[0].size > 0
        assert not np.isnan(outputs[0]).any()

    if is_f0:
        ov_bytes = patch_rvc_model_for_openvino(onnx_path)
        ov_model = onnx.load_model_from_string(ov_bytes)
        onnx.checker.check_model(ov_model)
        assert len(ov_model.graph.node) > len(exported.graph.node)

    target_frames = 32
    coreml_bytes = patch_rvc_model_for_coreml(onnx_path, target_frames=target_frames)
    coreml_model = onnx.load_model_from_string(coreml_bytes)
    inputs_by_name = {inp.name: inp for inp in coreml_model.graph.input}
    feats_dims = [d.dim_value for d in inputs_by_name["feats"].type.tensor_type.shape.dim]
    assert feats_dims == [1, target_frames, emb_channels]
    if is_f0:
        for name in ("pitch", "pitchf"):
            dims = [d.dim_value for d in inputs_by_name[name].type.tensor_type.shape.dim]
            assert dims == [1, target_frames]
