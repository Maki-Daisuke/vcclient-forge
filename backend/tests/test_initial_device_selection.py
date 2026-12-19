from __future__ import annotations

import weakref
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.conftest import MinimalRvcOnnxModels
from vcclient.device import DeviceConfig, device_selector
from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.data_types import VoiceChangerConfiguration
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.voice_change_manager.vc_pipelines import rvc_pipeline
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline


def _device(
    index: int,
    provider: str,
    device_index: int = 0,
    device_type: str = "GPU",
    metadata: dict[str, object] | None = None,
) -> DeviceConfig:
    return DeviceConfig(
        id=index,
        canonical_id=f"{provider}:{device_index}",
        provider=provider,
        device_index=device_index,
        device_type=device_type,  # type: ignore[arg-type]
        name=f"{provider}-{device_index}",
        metadata=metadata or {},
    )


@pytest.mark.parametrize(
    ("devices", "expected_ids"),
    [
        (
            [
                _device(0, "cpu", device_type="CPU"),
                _device(1, "directml", 0),
                _device(2, "directml", 1),
                _device(3, "openvino", 0),
                _device(4, "openvino", 1),
                _device(5, "openvino", 0, "NPU"),
                _device(6, "coreml", 1, metadata={"compute_units": "CPUAndGPU"}),
                _device(7, "coreml", 0, "NPU", {"compute_units": "ALL"}),
                _device(8, "cuda", 0),
                _device(9, "cuda", 1),
                _device(10, "webgpu", 1),
                _device(11, "webgpu", 0),
                _device(12, "tensorrt_rtx", 0),
                _device(13, "tensorrt_rtx", 1),
            ],
            [13, 12, 9, 8, 7, 4, 3, 2, 1, 11, 10, 0],
        ),
        (
            [
                _device(1, "openvino", 0, metadata={"ov_device": "GPU.0"}),
                _device(2, "webgpu", 0, metadata={"discrete": True}),
                _device(3, "directml", 0, metadata={"discrete": True}),
                _device(4, "openvino", 1, metadata={"ov_device": "GPU.1", "discrete": True}),
            ],
            [4, 3, 2, 1],
        ),
        (
            [
                _device(1, "openvino", 0, metadata={"ov_device": "GPU.1"}),
                _device(2, "openvino", 1, metadata={"ov_device": "GPU.0"}),
            ],
            [1, 2],
        ),
    ],
)
def test_initial_device_candidate_ordering(devices: list[DeviceConfig], expected_ids: list[int]) -> None:
    assert [item.id for item in device_selector._initial_device_candidates(devices)] == expected_ids


def test_failed_pipeline_is_collected_before_next_device(monkeypatch: pytest.MonkeyPatch) -> None:
    class CyclicPipeline:
        def __init__(self) -> None:
            self.self_ref = self

        def warmup(self) -> None:
            raise RuntimeError("device failed")

    refs: list[weakref.ReferenceType[CyclicPipeline]] = []

    def probe(_slot):
        assert all(ref() is None for ref in refs)
        pipeline = CyclicPipeline()
        refs.append(weakref.ref(pipeline))
        return pipeline

    monkeypatch.setattr(
        device_selector,
        "get_device_catalog",
        lambda: [_device(0, "cpu", device_type="CPU"), _device(1, "webgpu", 0), _device(2, "webgpu", 1)],
    )
    monkeypatch.setattr(rvc_pipeline, "RVCPipeline", probe)
    monkeypatch.setattr(device_selector, "_verify_device_sessions", lambda *_: None)
    monkeypatch.setattr(device_selector.logger, "warning", lambda *_, **__: None)
    with pytest.raises(RuntimeError, match="No inference device"):
        device_selector._probe_first_working_device(VoiceChangerConfiguration(), MagicMock())
    assert len(refs) == 3


def test_first_start_tries_next_device_without_saving_and_raises_when_all_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = VoiceChangerConfiguration()
    manager = MagicMock()
    manager.get_voice_changer_configuration.return_value = config
    monkeypatch.setattr(ConfigurationManager, "get_instance", lambda: manager)
    monkeypatch.setattr(
        device_selector,
        "_get_probe_slot",
        lambda _preferred=None: RVCSlotInfo(slot_index=-1, model_id="model_1", model_file="model.onnx"),
    )
    monkeypatch.setattr(
        device_selector,
        "get_device_catalog",
        lambda: [_device(0, "cpu", device_type="CPU"), _device(1, "cuda", 0), _device(2, "cuda", 1)],
    )
    attempted: list[int] = []

    def probe(_slot):
        assert not manager.save_voice_changer_configuration.called
        attempted.append(config.gpu_device_id_int)
        pipeline = MagicMock()
        if config.gpu_device_id_int == 2:
            pipeline.warmup.side_effect = RuntimeError("device failed")
        return pipeline

    monkeypatch.setattr(rvc_pipeline, "RVCPipeline", probe)
    verify = MagicMock()
    monkeypatch.setattr(device_selector, "_verify_device_sessions", verify)
    selected = device_selector.recommend_compute_device()
    assert selected.id == 1
    assert attempted == [2, 1]
    assert config.gpu_device_id_int == 0
    assert verify.call_count == 3
    manager.save_voice_changer_configuration.assert_not_called()

    monkeypatch.setattr(device_selector, "get_device_catalog", lambda: [_device(0, "cpu", device_type="CPU")])
    monkeypatch.setattr(rvc_pipeline, "RVCPipeline", MagicMock(side_effect=RuntimeError("failure")))
    with pytest.raises(RuntimeError, match="No inference device"):
        device_selector.recommend_compute_device()
    manager.save_voice_changer_configuration.assert_not_called()


def test_deferred_first_configuration_is_not_saved_until_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "vc_conf.json"
    monkeypatch.setattr("vcclient.voice_changer.configuration_manager.configuration_manager.ConfigFile", config_path)
    manager = ConfigurationManager(defer_initial_save=True)
    assert not config_path.exists()
    manager.save_voice_changer_configuration()
    assert config_path.exists()


@pytest.mark.parametrize(
    ("target_provider", "session_providers", "expect_error"),
    [
        ("cuda", ["CPUExecutionProvider"], "CUDAExecutionProvider"),
        ("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"], None),
        ("webgpu", ["WebGpuExecutionProvider", "CPUExecutionProvider"], None),
    ],
)
def test_pipeline_verification_provider_checks_and_fallback_disabling(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
    target_provider: str,
    session_providers: list[str],
    expect_error: str | None,
) -> None:
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="verify-test",
        voice_changer_type="RVC",
        model_file=synthetic_rvc_modules.rvc_f0_768,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
    )
    pipeline = RVCPipeline(slot, device=0, extra_frame_sec=0.1)
    target_dev = _device(1, target_provider)
    disable_calls: list[str] = []

    for label, comp in (
        ("pitch", pipeline.pitch_estimator),
        ("embedder", pipeline.embedder),
        ("rvc", pipeline.rvc),
    ):
        monkeypatch.setattr(comp.onnx_session, "get_providers", lambda: session_providers)
        monkeypatch.setattr(comp.onnx_session, "disable_fallback", lambda lbl=label: disable_calls.append(lbl))

    if expect_error is not None:
        with pytest.raises(RuntimeError, match=expect_error):
            device_selector._verify_device_sessions(pipeline, target_dev)
    else:
        device_selector._verify_device_sessions(pipeline, target_dev)
        assert len(disable_calls) == 3
