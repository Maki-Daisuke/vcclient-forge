from __future__ import annotations

import weakref
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.conftest import MinimalRvcOnnxModels
from vcclient.device import (
    BENCHMARK_ITERATIONS,
    PROBE_CHUNK_SEC,
    DeviceConfig,
    device_selector,
    format_compute_device_key,
    resolve_device_by_key,
    select_recommended_chunk_sec,
)
from vcclient.voice_changer import voice_changer_const
from vcclient.voice_changer.configuration_manager import configuration_manager as configuration_manager_mod
from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.data_types import VoiceChangerConfiguration
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.model_catalog import create_model, get_probe_slot_info, set_order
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

    def probe(_slot, *, boost_mode: bool = False):
        assert boost_mode is False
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

    def probe(_slot, *, boost_mode: bool = False):
        assert boost_mode is False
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


@pytest.mark.parametrize(
    ("elapsed_sec", "expected_chunk_sec"),
    [
        (0.0, 0.15),
        (0.060, 0.15),
        (0.0601, 0.20),
        (0.080, 0.20),
        (0.0801, 0.35),
        (0.115, 0.35),
        (0.1151, 0.50),
        (0.400, 0.50),
    ],
)
def test_select_recommended_chunk_sec_thresholds(elapsed_sec: float, expected_chunk_sec: float) -> None:
    assert select_recommended_chunk_sec(elapsed_sec) == expected_chunk_sec


@pytest.mark.parametrize(
    ("saved_id", "saved_key", "expected_id", "expected_matched"),
    [
        (1, None, 1, True),
        (99, None, 0, False),
        (1, "cuda:0|cuda-0", 1, True),
        (1, "directml:0|directml-0", 2, True),
        (2, "tensorrt_rtx:0|RTX 4090", 0, False),
    ],
)
def test_resolve_device_by_key(
    saved_id: int,
    saved_key: str | None,
    expected_id: int,
    expected_matched: bool,
) -> None:
    catalog = [
        _device(0, "cpu", device_type="CPU"),
        _device(1, "cuda", 0),
        _device(2, "directml", 0),
    ]
    assert format_compute_device_key(catalog[1]) == "cuda:0|cuda-0"
    resolved, matched = resolve_device_by_key(saved_id, saved_key, catalog=catalog)
    assert resolved.id == expected_id
    assert matched is expected_matched


def test_recommend_and_measure_chunk_sec_probe_at_020_and_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    config = VoiceChangerConfiguration()
    manager = MagicMock()
    manager.get_voice_changer_configuration.return_value = config
    monkeypatch.setattr(ConfigurationManager, "get_instance", lambda: manager)

    base_slot = RVCSlotInfo(slot_index=-1, model_id="m1", model_file=Path("model.onnx"), chunk_sec=0.5)
    monkeypatch.setattr(device_selector, "_get_probe_slot", lambda _preferred=None: base_slot)
    catalog = [_device(0, "cpu", device_type="CPU"), _device(1, "cuda", 0)]
    monkeypatch.setattr(device_selector, "get_device_catalog", lambda: catalog)
    monkeypatch.setattr(device_selector, "get_device", lambda idx: catalog[idx])
    monkeypatch.setattr(device_selector, "_verify_device_sessions", lambda *_: None)

    clock_values = iter([0.0, 0.095, 1.0, 1.072, 2.0, 2.075])
    monkeypatch.setattr(device_selector.time, "perf_counter", lambda: next(clock_values))

    probed_chunks: list[float] = []
    pipelines: list[MagicMock] = []

    def fake_pipeline(
        slot: RVCSlotInfo,
        *,
        device: DeviceConfig | int | None = None,
        boost_mode: bool = False,
    ) -> MagicMock:
        assert boost_mode is False
        probed_chunks.append(slot.chunk_sec)
        p = MagicMock()
        p.bound_device = device
        pipelines.append(p)
        return p

    monkeypatch.setattr(rvc_pipeline, "RVCPipeline", fake_pipeline)

    selected_dev, rec_chunk = device_selector.recommend_compute_device_and_chunk()
    assert selected_dev.id == 1
    assert rec_chunk == 0.20
    assert probed_chunks == [PROBE_CHUNK_SEC]
    assert pipelines[0].warmup.call_count == 1
    assert pipelines[0].run.call_count == BENCHMARK_ITERATIONS
    assert pipelines[0].reset_buffers.call_count == 1
    assert config.gpu_device_id_int == 0

    clock_values_2 = iter([0.0, 0.090, 1.0, 1.092, 2.0, 2.110])
    monkeypatch.setattr(device_selector.time, "perf_counter", lambda: next(clock_values_2))
    measured = device_selector.measure_recommended_chunk_sec_for_device(0, slot=base_slot)
    assert measured == 0.35
    assert probed_chunks == [PROBE_CHUNK_SEC, PROBE_CHUNK_SEC]
    assert pipelines[1].bound_device == catalog[0]
    assert pipelines[1].run.call_count == BENCHMARK_ITERATIONS


@pytest.mark.parametrize(
    ("specs", "preferred_index", "expected_index", "expected_is_f0"),
    [
        ([], None, None, None),
        ([("nof0-a", False), ("f0-b", True)], None, 1, True),
        ([("nof0-a", False), ("f0-b", True)], 0, 1, True),
        ([("f0-a", True), ("f0-b", True)], 1, 1, True),
        ([("nof0-a", False), ("nof0-b", False)], None, 0, False),
        ([("nof0-a", False), ("nof0-b", False)], 1, 1, False),
    ],
)
def test_get_probe_slot_info_prefers_f0_models_with_nof0_fallback(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    specs: list[tuple[str, bool]],
    preferred_index: int | None,
    expected_index: int | None,
    expected_is_f0: bool | None,
) -> None:
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    config_file = tmp_path / "settings" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ModelDir", model_dir)
    monkeypatch.setattr(voice_changer_const, "ConfigFile", config_file)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", config_file)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)

    created_ids: list[str] = []
    for name, is_f0 in specs:
        src = synthetic_rvc_modules.rvc_f0_768 if is_f0 else synthetic_rvc_modules.rvc_nof0_768
        model, _ = create_model(name=name, model_path=src, auto_benchmark_chunk=False)
        created_ids.append(model.id)

    if created_ids:
        set_order(created_ids)

    preferred_id = created_ids[preferred_index] if preferred_index is not None else None
    slot = get_probe_slot_info(preferred_id)
    if expected_index is None:
        assert slot is None
    else:
        assert slot is not None
        assert slot.model_id == created_ids[expected_index]
        assert slot.is_f0 is expected_is_f0


def test_recommend_and_measure_with_real_pipeline_when_boost_mode_enabled(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcclient.device import rvc_boost

    boost_cache = tmp_path / "boost_cache"
    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", boost_cache)

    config = VoiceChangerConfiguration(boost_mode=True)
    manager = MagicMock()
    manager.get_voice_changer_configuration.return_value = config
    monkeypatch.setattr(ConfigurationManager, "get_instance", lambda: manager)

    cpu_device = _device(0, "cpu", device_type="CPU")
    monkeypatch.setattr(device_selector, "get_device_catalog", lambda: [cpu_device])
    monkeypatch.setattr(device_selector, "get_device", lambda _idx: cpu_device)

    slot = RVCSlotInfo(
        slot_index=0,
        model_id="boost-probe",
        voice_changer_type="RVC",
        model_file=synthetic_rvc_modules.rvc_f0_768,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
    )
    selected_device, rec_chunk = device_selector.recommend_compute_device_and_chunk(slot=slot)
    measured_chunk = device_selector.measure_recommended_chunk_sec_for_device(0, slot=slot)

    assert selected_device.id == 0
    assert rec_chunk in (0.15, 0.20, 0.35, 0.50)
    assert measured_chunk in (0.15, 0.20, 0.35, 0.50)
    assert config.boost_mode is True
    assert not list(boost_cache.glob("*.onnx")) if boost_cache.exists() else True


def test_verify_device_sessions_supports_boost_fused_and_gpu_chain_pipelines(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_rvc_progressive_trim import _build_structured_rvc_onnx
    from vcclient.device import rvc_boost

    monkeypatch.setattr(rvc_boost, "BoostOnnxCacheDir", tmp_path / "boost_cache")
    model_path = _build_structured_rvc_onnx(
        tmp_path / "boost_verify.onnx",
        is_f0=True,
        channels=768,
        upsample_rate=400,
    )
    slot = RVCSlotInfo(
        slot_index=0,
        model_id="boost-verify",
        voice_changer_type="RVC",
        model_file=model_path,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
    )

    fused_pipeline = RVCPipeline(slot, device=0, extra_frame_sec=0.1, boost_mode=True)
    assert fused_pipeline._boost_fused_runner is not None
    assert not hasattr(fused_pipeline, "rvc")
    assert len(fused_pipeline.get_onnx_sessions()) == 1
    device_selector._verify_device_sessions(fused_pipeline, _device(0, "cpu", device_type="CPU"))
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        device_selector._verify_device_sessions(fused_pipeline, _device(1, "cuda"))

    std_pipeline = RVCPipeline(slot, device=0, extra_frame_sec=0.1, boost_mode=False)
    fake_gpu_runner = MagicMock()
    fake_gpu_runner.onnx_session = std_pipeline.rvc.onnx_session
    del std_pipeline.rvc
    std_pipeline._boost_gpu_chain_runner = fake_gpu_runner
    assert len(std_pipeline.get_onnx_sessions()) == 3
    device_selector._verify_device_sessions(std_pipeline, _device(0, "cpu", device_type="CPU"))
