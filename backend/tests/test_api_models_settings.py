from __future__ import annotations

import json
from collections.abc import Callable, Generator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from starlette.testclient import TestClient

from vcclient.device import DeviceConfig, device_manager
from vcclient.server.api_common import set_active_model_id_getter
from vcclient.server.vcserver_rest_api import get_rest_api
from vcclient.voice_changer import voice_changer_const
from vcclient.voice_changer.configuration_manager import configuration_manager as configuration_manager_mod
from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.data_types import VoiceChangerConfiguration
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.model_catalog import model_catalog_manager, sanitize_model_dirname
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.settings_manager import UserSettings, settings_manager
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


@pytest.fixture
def domain_env(
    synthetic_rvc_modules: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, Path, Path]]:
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    config_file = tmp_path / "settings" / "vc_conf.json"

    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
    set_active_model_id_getter(None)

    def fake_estimate(model_path: Path) -> RVCSlotInfo:
        return RVCSlotInfo(
            slot_index=-1,
            voice_changer_type="RVC",
            name="",
            model_file=Path(model_path.name),
            is_onnx=True,
            inferencer_type="onnxRVC",
            sample_rate=40000,
            is_f0=True,
            embedder="auto",
            metadata_embedder="contentvec",
            emb_channels=768,
            pitch_estimator="rmvpe",
            version="v2",
            chunk_sec=0.5,
            pitch_shift=0,
            index_ratio=0.0,
        )

    def fake_export(pth_path: Path, onnx_path: Path) -> None:
        onnx_path.write_bytes(b"exported:" + pth_path.read_bytes())

    monkeypatch.setattr(model_catalog_manager, "estimate_rvc_model", fake_estimate)
    monkeypatch.setattr(model_catalog_manager, "export_pth_to_onnx", fake_export)
    test_devices = [
        DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU"),
        DeviceConfig(id=1, canonical_id="cuda:0", provider="cuda", device_type="GPU", name="GPU"),
    ]
    monkeypatch.setattr(device_manager, "_device_catalog", list(test_devices))
    monkeypatch.setattr(settings_manager, "get_device_catalog", lambda: test_devices)
    monkeypatch.setattr("vcclient.device.device_selector.get_device_catalog", lambda: test_devices)

    try:
        with TestClient(get_rest_api()) as client:
            yield client, model_dir, config_file
    finally:
        set_active_model_id_getter(None)


def _upload_model(
    client: TestClient,
    *,
    name: str,
    model_name: str = "voice.onnx",
    model_bytes: bytes = b"onnx-payload",
    index_bytes: bytes | None = None,
    icon_bytes: bytes | None = None,
    embedder: str | None = None,
):
    files: list[tuple[str, tuple[str, bytes, str]]] = [
        ("model_file", (model_name, model_bytes, "application/octet-stream")),
    ]
    if index_bytes is not None:
        files.append(("index_file", ("voice.index", index_bytes, "application/octet-stream")))
    if icon_bytes is not None:
        files.append(("icon_file", ("avatar.png", icon_bytes, "image/png")))
    data = {"name": name}
    if embedder is not None:
        data["embedder"] = embedder
    return client.post("/api/models", data=data, files=files)


def test_sanitize_model_dirname() -> None:
    assert sanitize_model_dirname('  My<Voice>:Test*?"/\\|  ') == "My_Voice_Test_"
    assert sanitize_model_dirname("CON") == "Model"
    assert sanitize_model_dirname("...  ...") == "Model"
    assert len(sanitize_model_dirname("A" * 100)) == 64


def test_legacy_slot_and_config_migration(domain_env: tuple[TestClient, Path, Path]) -> None:
    client, model_dir, config_file = domain_env

    slot0 = model_dir / "0"
    slot0.mkdir()
    (slot0 / "voice0.onnx").write_bytes(b"onnx-0")
    (slot0 / "portrait.png").write_bytes(b"png-0")
    (slot0 / "params.json").write_text(
        json.dumps(
            {
                "slot_index": 0,
                "voice_changer_type": "RVC",
                "name": "Alpha",
                "model_file": "voice0.onnx",
                "icon_file": "C:\\old\\portrait.png",
                "is_onnx": True,
                "sample_rate": 40000,
                "is_f0": True,
                "embedder": "contentvec",
                "pitch_shift": 3,
                "index_ratio": 0.4,
            }
        ),
        encoding="utf-8",
    )

    # Empty slot placeholder should be left untouched without failing migration.
    (model_dir / "1").mkdir()

    slot2 = model_dir / "2"
    slot2.mkdir()
    (slot2 / "voice2.pth").write_bytes(b"pth-2")
    (slot2 / "voice2.index").write_bytes(b"index-2")
    (slot2 / "params.json").write_text(
        json.dumps(
            {
                "slot_index": 2,
                "voice_changer_type": "RVC",
                "name": "Beta:V2",
                "model_file": "voice2.pth",
                "index_file": "voice2.index",
                "is_onnx": False,
                "inferencer_type": "pyTorchRVC",
                "sample_rate": 40000,
                "is_f0": True,
            }
        ),
        encoding="utf-8",
    )

    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        json.dumps(
            {
                "current_slot_index": 2,
                "voice_changer_input_mode": "server",
                "gpu_device_id_int": 1,
                "wasapi_exclude_emabled": True,
                "audio_input_device_gain": 1.5,
                "audio_output_device_gain": 0.75,
            }
        ),
        encoding="utf-8",
    )

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    models = models_res.json()
    assert [m["name"] for m in models] == ["Alpha", "Beta:V2"]

    first, second = models
    assert first["embedder"] == "auto"
    assert first["metadata_embedder"] == "contentvec"
    assert first["has_icon"] is True
    assert first["icon_revision"] == 1
    assert first["pitch_shift"] == 3
    assert second["has_index"] is True
    assert second["has_icon"] is False

    assert not slot0.exists()
    assert not slot2.exists()
    assert (model_dir / "1").exists()
    assert (model_dir / f"Alpha - {first['id']}").is_dir()
    migrated_second_dir = model_dir / f"Beta_V2 - {second['id']}"
    assert migrated_second_dir.is_dir()
    assert (migrated_second_dir / "voice2.onnx").is_file()

    catalog = json.loads((model_dir / "catalog.json").read_text(encoding="utf-8"))
    assert catalog == {"order": [first["id"], second["id"]]}

    settings_res = client.get("/api/settings")
    assert settings_res.status_code == 200
    settings_body = settings_res.json()
    assert settings_body["model_id"] == second["id"]
    assert settings_body["input_mode"] == "server"
    assert settings_body["compute_device_id"] == 1
    assert "wasapi_exclusive_enabled" not in settings_body
    assert settings_body["audio_input_wasapi_exclusive"] is True
    assert settings_body["audio_output_wasapi_exclusive"] is True
    assert settings_body["audio_monitor_wasapi_exclusive"] is True
    assert settings_body["input_gain"] == 1.5
    assert settings_body["output_gain"] == 0.75


def test_model_crud_rename_order_and_active_guards(domain_env: tuple[TestClient, Path, Path]) -> None:
    client, model_dir, _ = domain_env

    bad_upload = _upload_model(client, name="   ")
    assert bad_upload.status_code == 422
    assert bad_upload.json()["code"] == "validation_error"

    res1 = _upload_model(
        client,
        name="  First<Model>  ",
        index_bytes=b"idx",
        icon_bytes=b"png-bytes",
    )
    assert res1.status_code == 201
    assert "ETag" in res1.headers
    model1 = res1.json()
    id1 = model1["id"]
    assert model1["name"] == "First<Model>"
    assert model1["has_index"] is True
    assert model1["has_icon"] is True
    assert model1["icon_revision"] == 1
    assert (model_dir / f"First_Model_ - {id1}").is_dir()

    res2 = _upload_model(
        client,
        name="Second",
        model_name="second.pth",
        model_bytes=b"raw-pth",
        embedder="japanese-hubert-base",
    )
    assert res2.status_code == 201
    model2 = res2.json()
    id2 = model2["id"]
    assert model2["embedder"] == "japanese-hubert-base"
    dir2 = model_dir / f"Second - {id2}"
    assert (dir2 / "second.onnx").is_file() or any(p.suffix == ".onnx" for p in dir2.iterdir())
    assert not any(p.suffix == ".pth" for p in dir2.iterdir())

    missing_res = client.get("/api/models/nonexistent123")
    assert missing_res.status_code == 404
    assert missing_res.json()["code"] == "model_not_found"

    # Parameter updates and renaming work even when running; delete fails with 409 model_in_use.
    set_active_model_id_getter(lambda: id1)

    assert "boost_mode" not in client.get("/api/settings").json()
    assert client.get(f"/api/models/{id1}").json()["boost_mode"] is False

    param_put = client.put(
        f"/api/models/{id1}",
        json={
            "input_pitch_shift": -4,
            "pitch_shift": 5,
            "formant_shift": -1.5,
            "index_ratio": 0.6,
            "chunk_sec": 0.25,
            "pitch_estimator": "fcpe",
            "boost_mode": True,
        },
    )
    assert param_put.status_code == 200
    assert param_put.json()["input_pitch_shift"] == -4
    assert param_put.json()["pitch_shift"] == 5
    assert param_put.json()["formant_shift"] == -1.5
    assert param_put.json()["pitch_estimator"] == "fcpe"
    assert param_put.json()["boost_mode"] is True
    assert client.get(f"/api/models/{id1}").json()["boost_mode"] is True

    for invalid_input_pitch in (-13, 13):
        bad_input_pitch = client.put(f"/api/models/{id1}", json={"input_pitch_shift": invalid_input_pitch})
        assert bad_input_pitch.status_code == 422
        assert bad_input_pitch.json()["code"] == "validation_error"

    for invalid_formant in (-3.1, 3.1):
        bad_formant = client.put(f"/api/models/{id1}", json={"formant_shift": invalid_formant})
        assert bad_formant.status_code == 422
        assert bad_formant.json()["code"] == "validation_error"

    rename_active = client.put(f"/api/models/{id1}", json={"name": "RenamedWhileActive"})
    assert rename_active.status_code == 200
    assert rename_active.json()["name"] == "RenamedWhileActive"
    assert (model_dir / f"RenamedWhileActive - {id1}").is_dir()
    assert not (model_dir / f"First_Model_ - {id1}").exists()

    rename_back = client.put(f"/api/models/{id1}", json={"name": "First<Model>"})
    assert rename_back.status_code == 200
    assert (model_dir / f"First_Model_ - {id1}").is_dir()
    etag1 = rename_back.headers["ETag"]

    delete_blocked = client.delete(f"/api/models/{id1}")
    assert delete_blocked.status_code == 409
    assert delete_blocked.json()["code"] == "model_in_use"

    # Reordering only touches catalog.json and succeeds while session is active.
    order_res = client.put("/api/models/order", json={"model_ids": [id2, id1]})
    assert order_res.status_code == 200
    order_etag = order_res.headers["ETag"]
    assert order_res.json() == {"model_ids": [id2, id1]}
    assert [m["id"] for m in client.get("/api/models").json()] == [id2, id1]

    bad_order = client.put("/api/models/order", json={"model_ids": [id1]})
    assert bad_order.status_code == 409
    assert bad_order.json()["code"] == "catalog_mismatch"

    stale_order = client.put(
        "/api/models/order",
        json={"model_ids": [id1, id2]},
        headers={"If-Match": '"stale-etag"'},
    )
    assert stale_order.status_code == 409
    assert stale_order.json()["code"] == "etag_mismatch"

    ok_order = client.put(
        "/api/models/order",
        json={"model_ids": [id1, id2]},
        headers={"If-Match": order_etag},
    )
    assert ok_order.status_code == 200

    # Clear active model so rename and delete are permitted.
    set_active_model_id_getter(None)

    stale_put = client.put(
        f"/api/models/{id1}",
        json={"name": "NewName"},
        headers={"If-Match": '"wrong-etag"'},
    )
    assert stale_put.status_code == 409
    assert stale_put.json()["code"] == "etag_mismatch"

    renamed_res = client.put(
        f"/api/models/{id1}",
        json={"name": "RenamedModel"},
        headers={"If-Match": etag1},
    )
    assert renamed_res.status_code == 200
    assert renamed_res.json()["name"] == "RenamedModel"
    assert not (model_dir / f"First_Model_ - {id1}").exists()
    assert (model_dir / f"RenamedModel - {id1}").is_dir()

    # Point settings.model_id at id1, then delete id1 and confirm it is cleared.
    settings_put = client.put("/api/settings", json={"model_id": id1})
    assert settings_put.status_code == 200

    del_res = client.delete(f"/api/models/{id1}", headers={"If-Match": renamed_res.headers["ETag"]})
    assert del_res.status_code == 204
    assert not (model_dir / f"RenamedModel - {id1}").exists()
    assert client.get(f"/api/models/{id1}").status_code == 404
    assert [m["id"] for m in client.get("/api/models").json()] == [id2]
    assert client.get("/api/settings").json()["model_id"] is None


def test_model_icon_lifecycle(domain_env: tuple[TestClient, Path, Path]) -> None:
    client, model_dir, _ = domain_env

    create_res = _upload_model(client, name="IconVoice")
    assert create_res.status_code == 201
    model = create_res.json()
    model_id = model["id"]
    etag = create_res.headers["ETag"]
    assert model["has_icon"] is False
    assert model["icon_revision"] == 0

    missing_icon = client.get(f"/api/models/{model_id}/icon")
    assert missing_icon.status_code == 404
    assert missing_icon.json()["code"] == "icon_not_found"

    # Raw image/* PUT
    put_raw = client.put(
        f"/api/models/{model_id}/icon",
        content=b"png-raw-1",
        headers={"Content-Type": "image/png", "If-Match": etag},
    )
    assert put_raw.status_code == 200
    assert put_raw.json()["has_icon"] is True
    assert put_raw.json()["icon_revision"] == 1

    get_icon = client.get(f"/api/models/{model_id}/icon")
    assert get_icon.status_code == 200
    assert get_icon.content == b"png-raw-1"
    assert get_icon.headers.get("content-type") == "image/png"

    # Multipart PUT replaces previous icon file on disk and increments revision.
    put_multi = client.put(
        f"/api/models/{model_id}/icon",
        files={"icon_file": ("next.webp", b"webp-raw-2", "image/webp")},
        headers={"If-Match": put_raw.headers["ETag"]},
    )
    assert put_multi.status_code == 200
    assert put_multi.json()["icon_revision"] == 2
    model_folder = model_dir / f"IconVoice - {model_id}"
    assert len([p for p in model_folder.iterdir() if p.suffix in (".png", ".webp")]) == 1

    get_icon_2 = client.get(f"/api/models/{model_id}/icon")
    assert get_icon_2.status_code == 200
    assert get_icon_2.content == b"webp-raw-2"

    del_icon = client.delete(
        f"/api/models/{model_id}/icon",
        headers={"If-Match": put_multi.headers["ETag"]},
    )
    assert del_icon.status_code == 200
    assert del_icon.json()["has_icon"] is False
    assert del_icon.json()["icon_revision"] == 3
    assert client.get(f"/api/models/{model_id}/icon").status_code == 404

    # Deleting again is idempotent.
    del_again = client.delete(f"/api/models/{model_id}/icon")
    assert del_again.status_code == 200
    assert del_again.json()["icon_revision"] == 3


def test_post_model_validation_error_with_binary_multipart_payload(
    domain_env: tuple[TestClient, Path, Path],
) -> None:
    client, _, _ = domain_env
    res = client.post(
        "/api/models",
        files={"model_file": ("v.onnx", b"\xff\xfe\x00\x81onnx", "application/octet-stream")},
    )
    assert res.status_code == 422
    assert res.json()["code"] == "validation_error"


def test_settings_validation_etag_and_no_side_effects(
    domain_env: tuple[TestClient, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, config_file = domain_env

    pipeline_spy = MagicMock()
    monkeypatch.setattr(VoiceChanger, "check_and_update_pipeline", pipeline_spy)

    get_res = client.get("/api/settings")
    assert get_res.status_code == 200
    initial = get_res.json()
    etag = get_res.headers["ETag"]
    assert initial["input_mode"] == "client"

    stale = client.put("/api/settings", json={**initial, "input_gain": 3.0}, headers={"If-Match": '"stale"'})
    assert stale.status_code == 409
    assert stale.json()["code"] == "etag_mismatch"

    bad_device = client.put("/api/settings", json={**initial, "compute_device_id": 99})
    assert bad_device.status_code == 422
    assert bad_device.json()["code"] == "invalid_compute_device"

    bad_cutoff_order = client.put(
        "/api/settings",
        json={**initial, "high_pass_filter_cutoff": 5000, "low_pass_filter_cutoff": 4000},
    )
    assert bad_cutoff_order.status_code == 422
    assert bad_cutoff_order.json()["code"] == "invalid_filter_cutoff"

    bad_nyquist = client.put(
        "/api/settings",
        json={
            **initial,
            "input_mode": "server",
            "audio_input_device_sample_rate": 16000,
            "enable_low_pass_filter": True,
            "low_pass_filter_cutoff": 9000,
        },
    )
    assert bad_nyquist.status_code == 422
    assert bad_nyquist.json()["code"] == "invalid_filter_cutoff"

    ok_res = client.put(
        "/api/settings",
        json={
            **initial,
            "input_gain": 1.25,
            "noise_gate": -45.0,
            "audio_input_wasapi_exclusive": True,
            "audio_input_device_sample_rate": 16000,
            "enable_low_pass_filter": True,
            "low_pass_filter_cutoff": 9000,
        },
        headers={"If-Match": etag},
    )
    assert ok_res.status_code == 200
    assert ok_res.headers["ETag"] != etag
    assert ok_res.json()["input_gain"] == 1.25
    assert ok_res.json()["noise_gate"] == -45.0
    assert ok_res.json()["audio_input_wasapi_exclusive"] is True
    assert ok_res.json()["audio_input_device_sample_rate"] == 16000
    assert config_file.is_file()
    pipeline_spy.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "audio_input_device_sample_rate",
        "audio_output_device_sample_rate",
        "audio_monitor_device_sample_rate",
    ],
)
@pytest.mark.parametrize("bad_rate", [0, -2])
def test_settings_rejects_invalid_sample_rates(
    domain_env: tuple[TestClient, Path, Path],
    field: str,
    bad_rate: int,
) -> None:
    client, _, _ = domain_env
    initial = client.get("/api/settings").json()
    res = client.put("/api/settings", json={**initial, field: bad_rate})
    assert res.status_code == 422
    assert res.json()["code"] == "invalid_audio_device"


def test_settings_normalizes_legacy_nonpositive_sample_rates_on_read(
    domain_env: tuple[TestClient, Path, Path],
) -> None:
    client, _, config_file = domain_env
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        json.dumps(
            {
                "input_mode": "server",
                "audio_input_device_sample_rate": -2,
                "audio_output_device_sample_rate": 0,
                "audio_monitor_device_sample_rate": 0,
            }
        ),
        encoding="utf-8",
    )

    get_res = client.get("/api/settings")
    assert get_res.status_code == 200
    body = get_res.json()
    assert body["audio_input_device_sample_rate"] == -1
    assert body["audio_output_device_sample_rate"] == -1
    assert body["audio_monitor_device_sample_rate"] == -1

    put_res = client.put(
        "/api/settings",
        json={**body, "input_mode": "client"},
        headers={"If-Match": get_res.headers["ETag"]},
    )
    assert put_res.status_code == 200
    updated = put_res.json()
    assert updated["input_mode"] == "client"
    assert updated["audio_input_device_sample_rate"] == -1
    assert updated["audio_output_device_sample_rate"] == -1
    assert updated["audio_monitor_device_sample_rate"] == -1
    persisted = json.loads(config_file.read_text(encoding="utf-8"))
    assert persisted["audio_output_device_sample_rate"] == -1


def test_voice_changer_uses_model_catalog_nanoid(
    synthetic_rvc_modules,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    from fastapi.testclient import TestClient

    from tests.conftest import build_synthetic_rvc_onnx
    from vcclient.server import api_common
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.configuration_manager import configuration_manager as configuration_manager_mod
    from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
    from vcclient.voice_changer.model_catalog import model_catalog_manager
    from vcclient.voice_changer.session_manager import reset_session_state
    from vcclient.voice_changer.session_manager import session_manager as session_manager_mod
    from vcclient.voice_changer.voice_change_manager.inferencer.inferencer_manager import InferencerManager
    from vcclient.voice_changer.voice_change_manager.local_voice_changer_interface import (
        LocalVoiceChangerInterface,
    )
    from vcclient.voice_changer.voice_change_manager.vc_pipelines import rvc_pipeline as rvc_pipeline_mod
    from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir(parents=True, exist_ok=True)
    config_file = tmp_path / "vc_conf.json"

    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    if hasattr(rvc_pipeline_mod, "ModelDir"):
        monkeypatch.setattr(rvc_pipeline_mod, "ModelDir", model_dir)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
    monkeypatch.setattr(VoiceChanger, "_instance", None)
    monkeypatch.setattr(LocalVoiceChangerInterface, "_instance", None)
    monkeypatch.setattr(api_common, "_active_model_id_getter", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {})
    cpu_catalog = [DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")]
    monkeypatch.setattr(session_manager_mod, "get_device_catalog", lambda: cpu_catalog)
    monkeypatch.setattr(settings_manager, "get_device_catalog", lambda: cpu_catalog)
    monkeypatch.setattr("vcclient.device.device_selector.get_device_catalog", lambda: cpu_catalog)

    captured_model_paths: list[Path] = []
    warmup_calls: list[int] = []
    orig_get_inferencer = InferencerManager.get_inferencer
    orig_warmup = rvc_pipeline_mod.RVCPipeline.warmup

    def _spy_get_inferencer(cls, inferencer_type: str, model_path: Path, *args: object, **kwargs: object):
        captured_model_paths.append(model_path)
        return orig_get_inferencer(inferencer_type, model_path, *args, **kwargs)  # type: ignore[arg-type]

    def _spy_warmup(self) -> None:
        warmup_calls.append(1)
        orig_warmup(self)

    monkeypatch.setattr(InferencerManager, "get_inferencer", classmethod(_spy_get_inferencer))
    monkeypatch.setattr(rvc_pipeline_mod.RVCPipeline, "warmup", _spy_warmup)

    def _wait_session_running(client: TestClient) -> dict[str, object]:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            body = client.get("/api/session").json()
            if body["status"] != "starting":
                assert body["status"] == "running", body
                return body
            time.sleep(0.01)
        raise AssertionError("Timed out waiting for session to reach running")

    src_rvc = build_synthetic_rvc_onnx(tmp_path / "seed_256.onnx", is_f0=True, emb_channels=256)

    reset_session_state()
    try:
        onnx_bytes = src_rvc.read_bytes()
        with TestClient(get_rest_api()) as client:
            create_1 = client.post(
                "/api/models",
                data={"name": "Model One"},
                files={"model_file": ("one.onnx", onnx_bytes, "application/octet-stream")},
            )
            assert create_1.status_code == 201, create_1.text
            id1 = create_1.json()["id"]

            create_2 = client.post(
                "/api/models",
                data={"name": "Model Two"},
                files={"model_file": ("two.onnx", onnx_bytes, "application/octet-stream")},
            )
            assert create_2.status_code == 201, create_2.text
            id2 = create_2.json()["id"]
            assert len(captured_model_paths) == 1
            captured_model_paths.clear()

            start_1 = client.put("/api/session", json={"model_id": id1, "input_mode": "client", "compute_device_id": 0})
            assert start_1.status_code == 202, start_1.text
            _wait_session_running(client)

            vc = VoiceChanger.peek_instance()
            assert vc is not None
            assert vc.vc_info.model_id == id1
            assert vc.vc_pipeline is not None
            assert getattr(vc.vc_pipeline, "model_id", None) == id1
            assert len(captured_model_paths) == 1
            assert captured_model_paths[0].is_file(), f"Missing model path: {captured_model_paths[0]}"
            assert id1 in str(captured_model_paths[0].parent)

            # Live parameter updates flow through session snapshot without recreating pipeline
            live_put = client.put(
                "/api/session",
                json={
                    "model_id": id1,
                    "input_mode": "client",
                    "compute_device_id": 0,
                    "pitch_shift": 5,
                    "index_ratio": 0.65,
                },
            )
            assert live_put.status_code == 200, live_put.text
            assert vc.vc_pipeline.slot_info.pitch_shift == 5
            assert vc.vc_pipeline.slot_info.index_ratio == 0.65
            assert len(captured_model_paths) == 1

            # Updating chunk_sec via PUT /api/models/{id} is pure persistence; next session start rebuilds/warms up
            assert client.delete("/api/session").status_code == 200
            warmup_before = len(warmup_calls)
            paths_before_chunk = len(captured_model_paths)
            patch_chunk = client.put(f"/api/models/{id1}", json={"chunk_sec": 0.8})
            assert patch_chunk.status_code == 200, patch_chunk.text
            assert len(warmup_calls) == warmup_before

            restart_1 = client.put(
                "/api/session",
                json={"model_id": id1, "input_mode": "client", "compute_device_id": 0, "chunk_sec": 0.8},
            )
            assert restart_1.status_code == 202, restart_1.text
            _wait_session_running(client)
            assert len(warmup_calls) > warmup_before
            assert client.delete("/api/session").status_code == 200

            # Switching session to second NanoID loads second model
            start_2 = client.put("/api/session", json={"model_id": id2, "input_mode": "client", "compute_device_id": 0})
            assert start_2.status_code == 202, start_2.text
            _wait_session_running(client)
            assert vc.vc_info.model_id == id2
            assert len(captured_model_paths) > paths_before_chunk
            assert captured_model_paths[-1].is_file(), f"Missing model path: {captured_model_paths[-1]}"
            assert id2 in str(captured_model_paths[-1].parent)
            assert client.delete("/api/session").status_code == 200

            # Deleting the selected model while stopped clears persisted settings and pipeline
            assert client.put("/api/settings", json={"model_id": id2}).status_code == 200
            del_res = client.delete(f"/api/models/{id2}")
            assert del_res.status_code == 204, del_res.text
            assert client.get("/api/settings").json()["model_id"] is None
            assert vc.vc_pipeline is None
    finally:
        reset_session_state()


def test_user_settings_and_voice_changer_configuration_roundtrip_and_delete_preserves_settings(
    domain_env: tuple[TestClient, Path, Path],
) -> None:
    # 1. Bidirectional round-trip conversion between UserSettings and VoiceChangerConfiguration
    user_settings = UserSettings(
        model_id="test_model_id",
        input_mode="server",
        compute_device_id=3,
        input_gain=7.0,
        output_gain=1.5,
        audio_input_wasapi_exclusive=True,
        enable_noise_suppression=False,
    )
    for conf in (
        VoiceChangerConfiguration.model_validate(user_settings.model_dump()),
        VoiceChangerConfiguration.model_validate_json(user_settings.model_dump_json()),
    ):
        assert conf.model_id == "test_model_id"
        assert conf.voice_changer_input_mode == "server"
        assert conf.gpu_device_id_int == 3
        assert conf.audio_input_device_gain == 7.0
        assert conf.audio_output_device_gain == 1.5
        assert conf.audio_input_wasapi_exclusive is True
        assert conf.enable_noise_suppression is False

    vc_conf = VoiceChangerConfiguration(
        model_id="test_model_id",
        voice_changer_input_mode="server",
        gpu_device_id_int=3,
        audio_input_device_gain=7.0,
        audio_output_device_gain=1.5,
        audio_input_wasapi_exclusive=True,
        enable_noise_suppression=False,
    )
    for rt_settings in (
        UserSettings.model_validate(vc_conf.model_dump()),
        UserSettings.model_validate_json(vc_conf.model_dump_json()),
    ):
        assert rt_settings.model_id == "test_model_id"
        assert rt_settings.input_mode == "server"
        assert rt_settings.compute_device_id == 3
        assert rt_settings.input_gain == 7.0
        assert rt_settings.output_gain == 1.5
        assert rt_settings.audio_input_wasapi_exclusive is True
        assert rt_settings.enable_noise_suppression is False

    # 2. Deleting selected model preserves existing VoiceChangerConfiguration fields and keys on reload
    client, _, config_file = domain_env
    create_res = _upload_model(client, name="Model Preserve", model_name="preserve.onnx")
    assert create_res.status_code == 201, create_res.text
    created_id = create_res.json()["id"]

    persisted_conf = VoiceChangerConfiguration(
        current_slot_index=2,
        model_id=created_id,
        voice_changer_input_mode="server",
        gpu_device_id_int=1,
        audio_input_device_gain=7.0,
        audio_output_device_gain=1.5,
        audio_input_wasapi_exclusive=True,
    )
    config_file.write_text(persisted_conf.model_dump_json(indent=4), encoding="utf-8")

    del_res = client.delete(f"/api/models/{created_id}")
    assert del_res.status_code == 204, del_res.text

    raw_after = json.loads(config_file.read_text(encoding="utf-8"))
    assert raw_after["model_id"] is None
    assert raw_after["current_slot_index"] == -1
    assert raw_after["voice_changer_input_mode"] == "server"
    assert raw_after["gpu_device_id_int"] == 1
    assert raw_after["audio_input_device_gain"] == 7.0
    assert raw_after["audio_output_device_gain"] == 1.5
    assert raw_after["audio_input_wasapi_exclusive"] is True

    ConfigurationManager._instance = None
    reloaded = ConfigurationManager.get_instance().get_voice_changer_configuration()
    assert reloaded.model_id is None
    assert reloaded.voice_changer_input_mode == "server"
    assert reloaded.gpu_device_id_int == 1
    assert reloaded.audio_input_device_gain == 7.0
    assert reloaded.audio_output_device_gain == 1.5
    assert reloaded.audio_input_wasapi_exclusive is True


def test_model_embedder_update_validation_persistence_and_active_guard(
    domain_env: tuple[TestClient, Path, Path],
) -> None:
    from vcclient.server.api_common import set_active_model_id_getter
    from vcclient.voice_changer.model_catalog import get_slot_info_by_model_id

    client, model_dir, _ = domain_env
    create_res = _upload_model(
        client,
        name="EmbedderTest",
        model_name="embedder_test.onnx",
    )
    assert create_res.status_code == 201
    created = create_res.json()
    assert created["embedder"] == "auto"
    assert created["metadata_embedder"] == "contentvec"
    model_id = created["id"]
    entry_dir = model_dir / f"EmbedderTest - {model_id}"
    initial_params = json.loads((entry_dir / "params.json").read_text(encoding="utf-8"))
    assert initial_params["embedder"] == "auto"

    # Override to japanese-hubert-base while stopped, then reset back to auto.
    ok_put = client.put(f"/api/models/{model_id}", json={"embedder": "japanese-hubert-base"})
    assert ok_put.status_code == 200
    assert ok_put.json()["embedder"] == "japanese-hubert-base"
    assert ok_put.json()["metadata_embedder"] == "contentvec"
    params = json.loads((entry_dir / "params.json").read_text(encoding="utf-8"))
    assert params["embedder"] == "japanese-hubert-base"
    slot_info = get_slot_info_by_model_id(model_id)
    assert slot_info is not None and slot_info.embedder == "japanese-hubert-base"

    auto_put = client.put(f"/api/models/{model_id}", json={"embedder": "auto"})
    assert auto_put.status_code == 200
    assert auto_put.json()["embedder"] == "auto"
    assert auto_put.json()["metadata_embedder"] == "contentvec"

    # Re-apply override for active-guard testing.
    assert client.put(f"/api/models/{model_id}", json={"embedder": "japanese-hubert-base"}).status_code == 200

    # Reject unknown embedder literal.
    bad_embedder = client.put(f"/api/models/{model_id}", json={"embedder": "unknown_embedder"})
    assert bad_embedder.status_code == 422
    assert bad_embedder.json()["code"] == "validation_error"

    # Block embedder change while active, while still allowing unchanged embedder + rename.
    set_active_model_id_getter(lambda: model_id)
    blocked_put = client.put(f"/api/models/{model_id}", json={"embedder": "auto"})
    assert blocked_put.status_code == 409
    assert blocked_put.json()["code"] == "model_in_use"

    noop_embedder_put = client.put(
        f"/api/models/{model_id}",
        json={"name": "EmbedderStillActive", "embedder": "japanese-hubert-base"},
    )
    assert noop_embedder_put.status_code == 200
    assert noop_embedder_put.json()["name"] == "EmbedderStillActive"
    assert noop_embedder_put.json()["embedder"] == "japanese-hubert-base"


def test_concurrent_model_embedder_update_and_session_start_no_deadlock(
    synthetic_rvc_modules,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    from vcclient.server import api_common
    from vcclient.server.api_common import DomainApiError
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.configuration_manager import configuration_manager as configuration_manager_mod
    from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
    from vcclient.voice_changer.model_catalog import create_model, model_catalog_manager, update_model
    from vcclient.voice_changer.model_catalog.data_types import ModelUpdate
    from vcclient.voice_changer.session_manager import (
        SessionSnapshot,
        delete_session,
        get_session_state,
        put_session,
        reset_session_state,
    )
    from vcclient.voice_changer.session_manager import session_manager as session_manager_mod
    from vcclient.voice_changer.voice_change_manager.local_voice_changer_interface import (
        LocalVoiceChangerInterface,
    )
    from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger
    from vcclient.voice_changer.voice_changer_const import EmbedderSelection

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir(parents=True, exist_ok=True)
    config_file = tmp_path / "vc_conf.json"

    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
    monkeypatch.setattr(VoiceChanger, "_instance", None)
    monkeypatch.setattr(LocalVoiceChangerInterface, "_instance", None)
    monkeypatch.setattr(api_common, "_active_model_id_getter", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {})
    cpu_catalog = [DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")]
    monkeypatch.setattr(session_manager_mod, "get_device_catalog", lambda: cpu_catalog)
    monkeypatch.setattr(settings_manager, "get_device_catalog", lambda: cpu_catalog)
    monkeypatch.setattr("vcclient.device.device_selector.get_device_catalog", lambda: cpu_catalog)

    src_onnx = synthetic_rvc_modules.rvc_f0_768

    reset_session_state()
    try:
        created, _ = create_model(name="LockOrderTest", model_path=src_onnx)
        model_id = created.id
        current_embedder: EmbedderSelection = "auto"

        for _ in range(6):
            target_embedder: EmbedderSelection = "japanese-hubert-base" if current_embedder == "auto" else "auto"
            barrier = threading.Barrier(2)
            update_result: dict[str, object] = {}
            start_result: dict[str, object] = {}

            def _run_update() -> None:
                try:
                    barrier.wait(timeout=2.0)
                    updated_model, _ = update_model(model_id, ModelUpdate(embedder=target_embedder))
                    update_result["ok"] = updated_model.embedder
                except Exception as exc:
                    update_result["err"] = exc

            def _run_start() -> None:
                try:
                    barrier.wait(timeout=2.0)
                    state, _, status_code = put_session(
                        SessionSnapshot(model_id=model_id, input_mode="client", compute_device_id=0)
                    )
                    start_result["status_code"] = status_code
                    start_result["state"] = state
                except Exception as exc:
                    start_result["err"] = exc

            t_update = threading.Thread(target=_run_update)
            t_start = threading.Thread(target=_run_start)
            t_update.start()
            t_start.start()
            t_update.join(timeout=5.0)
            t_start.join(timeout=5.0)
            assert not t_update.is_alive(), "Deadlock detected in update_model thread"
            assert not t_start.is_alive(), "Deadlock detected in put_session thread"

            assert "err" not in start_result, start_result["err"]
            assert start_result["status_code"] == 202

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                state, _ = get_session_state()
                if state.status != "starting":
                    assert state.status == "running"
                    break
                time.sleep(0.01)

            vc = VoiceChanger.peek_instance()
            assert vc is not None and vc.vc_pipeline is not None
            started_embedder = vc.vc_pipeline.slot_info.embedder

            if "ok" in update_result:
                assert update_result["ok"] == target_embedder
                assert started_embedder == target_embedder
                current_embedder = target_embedder
            else:
                err = update_result["err"]
                assert isinstance(err, DomainApiError)
                assert err.status_code == 409 and err.code == "model_in_use"
                assert started_embedder == current_embedder

            delete_session()
    finally:
        reset_session_state()
        ConfigurationManager._instance = None
        VoiceChanger._instance = None
        LocalVoiceChangerInterface._instance = None
        model_catalog_manager._cached_model_dir = None
        model_catalog_manager._cached_slot_infos = {}


def test_model_channel_validation_uses_model_onnx_body_on_create_and_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from onnx import TensorProto, helper

    from vcclient.server import api_common
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.model_catalog import model_catalog_manager
    from vcclient.voice_changer.slot_manager import embedder_metadata

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    config_file = tmp_path / "settings" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
    monkeypatch.setattr(api_common, "_active_model_id_getter", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {})
    # Simulate an embedder that only supports 768 channels so model-body channel checks are exercised directly.
    monkeypatch.setattr(
        embedder_metadata,
        "EMBEDDER_SUPPORTED_CHANNELS",
        {
            "contentvec": frozenset({256, 768}),
            "japanese-hubert-base": frozenset({768}),
        },
    )

    graph = helper.make_graph(
        [helper.make_node("Identity", ["feats"], ["out"])],
        "rvc_256",
        [helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, 16, 256])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 16, 256])],
    )
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    meta = model_proto.metadata_props.add()
    meta.key = "metadata"
    meta.value = json.dumps(
        {
            "application": "VC_CLIENT",
            "version": "2.1",
            "f0": 1,
            "samplingRate": 40000,
            "embChannels": 256,
            "embedder": "contentvec",
            "embOutputLayer": 9,
            "useFinalProj": True,
        }
    )
    onnx_256_bytes = model_proto.SerializeToString()

    try:
        with TestClient(get_rest_api()) as client:
            # Explicit 768ch-only embedder against a 256ch ONNX model must be rejected at registration time.
            bad_create = _upload_model(
                client,
                name="MismatchOnCreate",
                model_name="m256.onnx",
                model_bytes=onnx_256_bytes,
                embedder="japanese-hubert-base",
            )
            assert bad_create.status_code == 422, bad_create.text
            assert bad_create.json()["code"] == "validation_error"
            assert list(model_dir.iterdir()) == []

            ok_create = _upload_model(
                client,
                name="Model256",
                model_name="m256.onnx",
                model_bytes=onnx_256_bytes,
            )
            assert ok_create.status_code == 201, ok_create.text
            created = ok_create.json()
            assert created["embedder"] == "auto"
            assert created["metadata_embedder"] == "contentvec"
            assert created["emb_channels"] == 256

            # Even if params.json had emb_channels corrupted to 768, update_model inspects the ONNX body (256ch).
            entry_dir = model_dir / f"Model256 - {created['id']}"
            params_path = entry_dir / "params.json"
            params_data = json.loads(params_path.read_text(encoding="utf-8"))
            params_data["emb_channels"] = 768
            params_path.write_text(json.dumps(params_data, indent=4), encoding="utf-8")
            model_catalog_manager._cached_model_dir = None

            rejected_768 = client.put(
                f"/api/models/{created['id']}",
                json={"embedder": "japanese-hubert-base"},
            )
            assert rejected_768.status_code == 422, rejected_768.text
            assert rejected_768.json()["code"] == "validation_error"

            repaired = client.put(
                f"/api/models/{created['id']}",
                json={"embedder": "contentvec"},
            )
            assert repaired.status_code == 200, repaired.text
            assert repaired.json()["embedder"] == "contentvec"
            assert repaired.json()["emb_channels"] == 256
    finally:
        model_catalog_manager._cached_model_dir = None
        model_catalog_manager._cached_slot_infos = {}


def test_unsupported_embedder_preserved_in_metadata_with_auto_reset_runtime_fallback_and_migration(
    synthetic_rvc_modules,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    import onnx

    from tests.conftest import build_synthetic_rvc_onnx
    from vcclient.logger import logger
    from vcclient.server import api_common
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.model_catalog import get_slot_info_by_model_id, model_catalog_manager
    from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    config_file = tmp_path / "settings" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
    monkeypatch.setattr(api_common, "_active_model_id_getter", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {})

    spin_onnx_path = build_synthetic_rvc_onnx(tmp_path / "spin_seed.onnx", is_f0=True, emb_channels=768)
    model_proto = onnx.load(str(spin_onnx_path))
    model_proto.metadata_props[0].value = json.dumps(
        {
            "application": "VC_CLIENT",
            "version": "3.0",
            "f0": 1,
            "samplingRate": 40000,
            "embedder": "spin-v2",
        }
    )
    spin_onnx_bytes = model_proto.SerializeToString()

    try:
        with TestClient(get_rest_api()) as client:
            # 1. No explicit embedder -> embedder='auto', metadata_embedder='spin-v2'.
            create_preserved = _upload_model(
                client,
                name="SpinModel",
                model_name="spin.onnx",
                model_bytes=spin_onnx_bytes,
            )
            assert create_preserved.status_code == 201, create_preserved.text
            preserved = create_preserved.json()
            assert preserved["embedder"] == "auto"
            assert preserved["metadata_embedder"] == "spin-v2"
            assert preserved["emb_channels"] == 768

            # Overriding to japanese-hubert-base and resetting back to auto preserves spin-v2 metadata.
            overridden = client.put(
                f"/api/models/{preserved['id']}",
                json={"embedder": "japanese-hubert-base"},
            ).json()
            assert overridden["embedder"] == "japanese-hubert-base"
            assert overridden["metadata_embedder"] == "spin-v2"

            restored = client.put(
                f"/api/models/{preserved['id']}",
                json={"embedder": "auto"},
            ).json()
            assert restored["embedder"] == "auto"
            assert restored["metadata_embedder"] == "spin-v2"

            # 2. Constructing RVCPipeline resolves runtime fallback (contentvec, 768ch) + warns.
            monkeypatch.setattr(logger, "propagate", True)
            caplog.set_level(logging.WARNING)

            slot_info = get_slot_info_by_model_id(preserved["id"])
            assert slot_info is not None
            pipeline = RVCPipeline(slot_info, device=0)
            assert pipeline.embedder.get_info().embedder_type == "contentvec"
            assert pipeline.emb_channels == 768
            assert pipeline.feature_buffer.shape == (1, 1, 768)
            assert any(
                record.levelno == logging.WARNING
                and "spin-v2" in record.getMessage()
                and "contentvec" in record.getMessage()
                for record in caplog.records
            )

            # 3. Explicit selection on upload overrides ONNX metadata and persists across scans.
            create_explicit = _upload_model(
                client,
                name="ExplicitJapanese",
                model_name="spin.onnx",
                model_bytes=spin_onnx_bytes,
                embedder="japanese-hubert-base",
            )
            assert create_explicit.status_code == 201, create_explicit.text
            assert create_explicit.json()["embedder"] == "japanese-hubert-base"
            assert create_explicit.json()["metadata_embedder"] == "spin-v2"

            # 4. Legacy numeric slot migration preserves explicit overrides (slot 0) while migrating
            # untouched/unsupported entries to 'auto' with metadata_embedder intact (slot 1).
            slot0 = model_dir / "0"
            slot0.mkdir()
            (slot0 / "spin.onnx").write_bytes(spin_onnx_bytes)
            (slot0 / "params.json").write_text(
                json.dumps(
                    {
                        "voice_changer_type": "RVC",
                        "name": "LegacyExplicit",
                        "model_file": "spin.onnx",
                        "sample_rate": 40000,
                        "is_f0": True,
                        "embedder": "hubert_base_japanese_l12",
                    }
                ),
                encoding="utf-8",
            )
            slot1 = model_dir / "1"
            slot1.mkdir()
            (slot1 / "spin.onnx").write_bytes(spin_onnx_bytes)
            (slot1 / "params.json").write_text(
                json.dumps(
                    {
                        "voice_changer_type": "RVC",
                        "name": "LegacySpin",
                        "model_file": "spin.onnx",
                    }
                ),
                encoding="utf-8",
            )
            model_catalog_manager._cached_model_dir = None
            migrated = client.get("/api/models").json()
            by_name = {item["name"]: item for item in migrated}
            assert by_name["LegacyExplicit"]["embedder"] == "japanese-hubert-base"
            assert by_name["LegacyExplicit"]["metadata_embedder"] == "spin-v2"
            assert by_name["LegacySpin"]["embedder"] == "auto"
            assert by_name["LegacySpin"]["metadata_embedder"] == "spin-v2"
            assert by_name["LegacySpin"]["emb_channels"] == 768
    finally:
        model_catalog_manager._cached_model_dir = None
        model_catalog_manager._cached_slot_infos = {}


def test_create_model_rejects_fixed_512ch_v3_onnx_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from onnx import TensorProto, helper

    from vcclient.server import api_common
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.model_catalog import model_catalog_manager

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    config_file = tmp_path / "settings" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
    monkeypatch.setattr(api_common, "_active_model_id_getter", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {})

    graph = helper.make_graph(
        [helper.make_node("Identity", ["feats"], ["out"])],
        "rvc_invalid_512",
        [helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, 16, 512])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 16, 512])],
    )
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    meta = model_proto.metadata_props.add()
    meta.key = "metadata"
    meta.value = json.dumps(
        {
            "application": "VC_CLIENT",
            "version": "3.0",
            "f0": 1,
            "samplingRate": 40000,
            "embedder": "contentvec",
        }
    )

    try:
        with TestClient(get_rest_api()) as client:
            resp = _upload_model(
                client,
                name="Bad512",
                model_name="bad512.onnx",
                model_bytes=model_proto.SerializeToString(),
            )
            assert resp.status_code == 422, resp.text
            assert resp.json()["code"] == "model_import_failed"
            assert [p for p in model_dir.iterdir() if p.is_dir()] == []
    finally:
        model_catalog_manager._cached_model_dir = None
        model_catalog_manager._cached_slot_infos = {}


def test_unreadable_onnx_keeps_entry_eligible_for_migration_until_file_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from onnx import TensorProto, helper

    from vcclient.server import api_common
    from vcclient.voice_changer import voice_changer_const
    from vcclient.voice_changer.model_catalog import model_catalog_manager

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    config_file = tmp_path / "settings" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
    monkeypatch.setattr(api_common, "_active_model_id_getter", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_model_dir", None)
    monkeypatch.setattr(model_catalog_manager, "_cached_slot_infos", {})

    graph = helper.make_graph(
        [helper.make_node("Identity", ["feats"], ["out"])],
        "rvc_spin_256",
        [helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, 16, 256])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 16, 256])],
    )
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    meta = model_proto.metadata_props.add()
    meta.key = "metadata"
    meta.value = json.dumps(
        {
            "application": "VC_CLIENT",
            "version": "3.0",
            "f0": 1,
            "samplingRate": 40000,
            "embedder": "spin-v2",
        }
    )
    spin_256_bytes = model_proto.SerializeToString()

    default_dir = model_dir / "Spin256Default - spin_def_1"
    default_dir.mkdir()
    default_params = default_dir / "params.json"
    default_params.write_text(
        json.dumps(
            {
                "id": "spin_def_1",
                "voice_changer_type": "RVC",
                "name": "Spin256Default",
                "model_file": "spin256.onnx",
                "sample_rate": 40000,
                "is_f0": True,
            }
        ),
        encoding="utf-8",
    )

    override_dir = model_dir / "Spin256Override - spin_ovr_2"
    override_dir.mkdir()
    override_params = override_dir / "params.json"
    (override_dir / "spin256.onnx").write_bytes(b"temporarily-unreadable-onnx")
    override_params.write_text(
        json.dumps(
            {
                "id": "spin_ovr_2",
                "voice_changer_type": "RVC",
                "name": "Spin256Override",
                "model_file": "spin256.onnx",
                "sample_rate": 40000,
                "is_f0": True,
                "embedder": "hubert_base_japanese_l9fp",
            }
        ),
        encoding="utf-8",
    )

    try:
        with TestClient(get_rest_api()) as client:
            # 1. Initial scan while ONNX files cannot be read uses memory fallbacks,
            # but must NOT finalize migration in params.json.
            first_list = {item["id"]: item for item in client.get("/api/models").json()}
            assert first_list["spin_def_1"]["metadata_embedder"] is None
            assert first_list["spin_def_1"]["emb_channels"] == 768
            assert first_list["spin_ovr_2"]["embedder"] == "auto"
            assert first_list["spin_ovr_2"]["metadata_embedder"] == "japanese-hubert-base"
            assert first_list["spin_ovr_2"]["emb_channels"] == 256

            raw_default = json.loads(default_params.read_text(encoding="utf-8"))
            raw_override = json.loads(override_params.read_text(encoding="utf-8"))
            assert "metadata_embedder" not in raw_default
            assert "embedder" not in raw_default
            assert "metadata_embedder" not in raw_override
            assert raw_override["embedder"] == "hubert_base_japanese_l9fp"

            # An unrelated settings edit while ONNX is still unreadable also keeps migration pending.
            get_one = client.get("/api/models/spin_def_1")
            etag = get_one.headers["etag"]
            patched = client.put(
                "/api/models/spin_def_1",
                headers={"If-Match": etag},
                json={"pitch_shift": 3},
            )
            assert patched.status_code == 200
            raw_default_after_put = json.loads(default_params.read_text(encoding="utf-8"))
            assert raw_default_after_put["pitch_shift"] == 3
            assert "metadata_embedder" not in raw_default_after_put

            # 2. Restore the real 256ch spin-v2 ONNX files and reload the catalog.
            (default_dir / "spin256.onnx").write_bytes(spin_256_bytes)
            (override_dir / "spin256.onnx").write_bytes(spin_256_bytes)

            second_list = {item["id"]: item for item in client.get("/api/models").json()}
            assert second_list["spin_def_1"]["embedder"] == "auto"
            assert second_list["spin_def_1"]["metadata_embedder"] == "spin-v2"
            assert second_list["spin_def_1"]["emb_channels"] == 256
            assert second_list["spin_def_1"]["pitch_shift"] == 3

            assert second_list["spin_ovr_2"]["embedder"] == "japanese-hubert-base"
            assert second_list["spin_ovr_2"]["metadata_embedder"] == "spin-v2"
            assert second_list["spin_ovr_2"]["emb_channels"] == 256

            persisted_default = json.loads(default_params.read_text(encoding="utf-8"))
            persisted_override = json.loads(override_params.read_text(encoding="utf-8"))
            assert persisted_default["embedder"] == "auto"
            assert persisted_default["metadata_embedder"] == "spin-v2"
            assert persisted_default["emb_channels"] == 256
            assert persisted_override["embedder"] == "japanese-hubert-base"
            assert persisted_override["metadata_embedder"] == "spin-v2"
            assert persisted_override["emb_channels"] == 256
    finally:
        model_catalog_manager._cached_model_dir = None
        model_catalog_manager._cached_slot_infos = {}


@pytest.mark.parametrize(
    "factory",
    [
        VoiceChangerConfiguration,
        settings_manager.UserSettings,
        lambda: SessionSnapshot(model_id="m1"),
    ],
    ids=["VoiceChangerConfiguration", "UserSettings", "SessionSnapshot"],
)
def test_default_noise_and_filter_settings(
    factory: Callable[[], VoiceChangerConfiguration | settings_manager.UserSettings | SessionSnapshot],
) -> None:
    instance = factory()
    assert instance.enable_noise_suppression is True
    assert instance.noise_gate == -60.0
    assert instance.enable_high_pass_filter is False
    assert instance.high_pass_filter_cutoff == 100.0
    assert instance.enable_low_pass_filter is False
    assert instance.low_pass_filter_cutoff == 12000.0


def test_default_settings_allow_low_sample_rate_server_input_without_lpf_nyquist_error(
    domain_env: tuple[TestClient, Path, Path],
) -> None:
    client, _, _ = domain_env
    initial = client.get("/api/settings").json()
    assert initial["enable_noise_suppression"] is True
    assert initial["noise_gate"] == -60.0
    assert initial["enable_high_pass_filter"] is False
    assert initial["enable_low_pass_filter"] is False

    res = client.put(
        "/api/settings",
        json={**initial, "input_mode": "server", "audio_input_device_sample_rate": 16000},
    )
    assert res.status_code == 200


def test_create_model_auto_benchmarks_chunk_sec_across_lifecycle_states(
    domain_env: tuple[TestClient, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcclient.device import device_selector
    from vcclient.voice_changer.session_manager import session_manager as session_manager_mod

    client, _, config_file = domain_env
    gpu_dev = DeviceConfig(id=1, canonical_id="cuda:0", provider="cuda", device_type="GPU", name="GPU")

    recommend_calls: list[float] = []
    measure_calls: list[tuple[int | DeviceConfig, float]] = []

    def fake_recommend(*, slot: RVCSlotInfo | None = None) -> tuple[DeviceConfig, float]:
        assert slot is not None
        recommend_calls.append(slot.chunk_sec)
        return (gpu_dev, 0.20)

    def fake_measure(device: DeviceConfig | int, slot: RVCSlotInfo | None = None) -> float:
        assert slot is not None
        measure_calls.append((device, slot.chunk_sec))
        return 0.35

    monkeypatch.setattr(device_selector, "recommend_compute_device_and_chunk", fake_recommend)
    monkeypatch.setattr(device_selector, "measure_recommended_chunk_sec_for_device", fake_measure)

    # 1. Fresh 0-model install (compute_device_key=None, default_chunk_sec=None):
    #    First upload runs full device auto-select + chunk measurement; second upload reuses persisted default.
    r1 = _upload_model(client, name="FirstImported")
    assert r1.status_code == 201
    assert r1.json()["chunk_sec"] == 0.20
    assert len(recommend_calls) == 1
    assert len(measure_calls) == 0

    after_first = client.get("/api/settings").json()
    assert after_first["compute_device_id"] == 1
    assert after_first["compute_device_key"] == "cuda:0|GPU"
    assert after_first["default_chunk_sec"] == 0.20

    r2 = _upload_model(client, name="SecondImported")
    assert r2.status_code == 201
    assert r2.json()["chunk_sec"] == 0.20
    assert len(recommend_calls) == 1
    assert len(measure_calls) == 0

    # 2. Manual device switch (or <=0.6.0 upgrade): compute_device_key is set, default_chunk_sec is None.
    #    Next upload measures chunk duration on the user's chosen device without changing compute_device_id.
    switched = client.put("/api/settings", json={**after_first, "compute_device_id": 0, "default_chunk_sec": None})
    assert switched.status_code == 200
    assert switched.json()["compute_device_id"] == 0
    assert switched.json()["compute_device_key"] == "cpu|CPU"
    assert switched.json()["default_chunk_sec"] is None

    r3 = _upload_model(client, name="ThirdAfterSwitch")
    assert r3.status_code == 201
    assert r3.json()["chunk_sec"] == 0.35
    assert len(recommend_calls) == 1
    assert len(measure_calls) == 1
    assert measure_calls[0][0] == 0

    after_third = client.get("/api/settings").json()
    assert after_third["compute_device_id"] == 0
    assert after_third["compute_device_key"] == "cpu|CPU"
    assert after_third["default_chunk_sec"] == 0.35

    # 3. Active session while default_chunk_sec is None: skips benchmark and preserves 0.5 & default_chunk_sec=None.
    config_file.write_text(
        json.dumps({"compute_device_id": 0, "compute_device_key": None, "default_chunk_sec": None}),
        encoding="utf-8",
    )
    monkeypatch.setattr(session_manager_mod, "_status", "running")
    r4 = _upload_model(client, name="DuringActiveSession")
    assert r4.status_code == 201
    assert r4.json()["chunk_sec"] == 0.5
    assert len(recommend_calls) == 1
    assert len(measure_calls) == 1
    assert client.get("/api/settings").json()["default_chunk_sec"] is None


def test_settings_put_validates_default_chunk_sec_and_manages_device_key(
    domain_env: tuple[TestClient, Path, Path],
) -> None:
    client, _, _ = domain_env
    initial = client.get("/api/settings").json()
    assert initial["compute_device_key"] is None
    assert initial["default_chunk_sec"] is None

    # Non-device edits before first model keep compute_device_key as None so first import still auto-selects.
    edited_noise = client.put("/api/settings", json={**initial, "noise_gate": -55.0})
    assert edited_noise.status_code == 200
    assert edited_noise.json()["compute_device_key"] is None
    assert edited_noise.json()["default_chunk_sec"] is None

    for bad_chunk in (0.04, 5.1):
        bad_res = client.put("/api/settings", json={**edited_noise.json(), "default_chunk_sec": bad_chunk})
        assert bad_res.status_code == 422
        assert bad_res.json()["code"] == "validation_error"

    auto_saved = client.put(
        "/api/settings",
        json={**edited_noise.json(), "compute_device_id": 1, "default_chunk_sec": 0.2},
    )
    assert auto_saved.status_code == 200
    assert auto_saved.json()["compute_device_key"] == "cuda:0|GPU"
    assert auto_saved.json()["default_chunk_sec"] == 0.2


def test_default_and_migrated_pitch_estimator_behavior(
    domain_env: tuple[TestClient, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, model_dir, _ = domain_env

    # Newly imported models default to "astraf0" when using the real RVCSlotInfo default.
    def fake_estimate_default(model_path: Path) -> RVCSlotInfo:
        return RVCSlotInfo(
            slot_index=-1,
            voice_changer_type="RVC",
            name="",
            model_file=Path(model_path.name),
            is_onnx=True,
            inferencer_type="onnxRVC",
            sample_rate=40000,
            is_f0=True,
            embedder="auto",
            metadata_embedder="contentvec",
            emb_channels=768,
            version="v2",
            chunk_sec=0.5,
            pitch_shift=0,
            index_ratio=0.0,
        )

    monkeypatch.setattr(model_catalog_manager, "estimate_rvc_model", fake_estimate_default)
    uploaded = _upload_model(client, name="NewDefaultModel")
    assert uploaded.status_code == 201
    assert uploaded.json()["pitch_estimator"] == "astraf0"

    # Existing params.json values are preserved, while missing or unsupported legacy values migrate to "astraf0".
    cases = [
        ("KeepRmvpe", "rmvpe_keep", {"pitch_estimator": "rmvpe"}, "rmvpe"),
        ("KeepFcpe", "fcpe_keep", {"pitch_estimator": "fcpe"}, "fcpe"),
        ("MissingPitch", "missing_pe", {}, "astraf0"),
        ("LegacyHarvest", "legacy_hv", {"pitch_estimator": "harvest"}, "astraf0"),
    ]
    for dir_name, model_id, extra, expected in cases:
        slot_dir = model_dir / f"{dir_name} - {model_id}"
        slot_dir.mkdir()
        (slot_dir / "voice.onnx").write_bytes(b"onnx-payload")
        payload = {
            "id": model_id,
            "voice_changer_type": "RVC",
            "name": dir_name,
            "model_file": "voice.onnx",
            "is_onnx": True,
            "inferencer_type": "onnxRVC",
            "sample_rate": 40000,
            "is_f0": True,
            "embedder": "auto",
            "metadata_embedder": "contentvec",
            "emb_channels": 768,
            "version": "v2",
            **extra,
        }
        (slot_dir / "params.json").write_text(json.dumps(payload), encoding="utf-8")

    # Force catalog rescan from disk via GET /api/models.
    models = {m["id"]: m for m in client.get("/api/models").json()}
    for _dir_name, model_id, _extra, expected in cases:
        assert models[model_id]["pitch_estimator"] == expected
        saved_params = json.loads(
            next((model_dir / f"{_dir_name} - {model_id}").glob("params.json")).read_text(encoding="utf-8")
        )
        assert saved_params["pitch_estimator"] == expected
