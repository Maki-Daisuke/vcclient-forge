from __future__ import annotations

import pytest

from tests.conftest import MinimalRvcOnnxModels
from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan
from vcclient.voice_changer import model_catalog
from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.voice_change_manager.vc_pipelines.pipeline_manager import PipelineManager
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


@pytest.fixture
def configured_shape_vc(
    voice_changer: VoiceChanger,
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[VoiceChanger, RVCSlotInfo]:
    slot = RVCSlotInfo(
        slot_index=-1,
        model_id="model_1",
        voice_changer_type="RVC",
        model_file=synthetic_rvc_modules.rvc_f0_768,
        is_f0=True,
        sample_rate=40000,
        emb_channels=768,
        chunk_sec=0.5,
    )
    conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
    conf.model_id = "model_1"
    conf.gpu_device_id_int = 0
    conf.extra_frame_sec = 5.0
    conf.input_sample_rate = 48000
    conf.output_sample_rate = 48000
    monkeypatch.setattr(
        model_catalog,
        "get_slot_info_by_model_id",
        lambda model_id: slot if model_id == "model_1" else None,
    )
    monkeypatch.setattr(PipelineManager, "warmup", staticmethod(lambda _pipeline: None))
    voice_changer._check_reload_model_is_required_and_update()
    return voice_changer, slot


def test_rebuilds_when_inference_frame_count_changes(
    configured_shape_vc: tuple[VoiceChanger, RVCSlotInfo],
) -> None:
    vc, slot = configured_shape_vc
    conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
    first_pipeline = vc.vc_pipeline
    assert first_pipeline is not None
    assert first_pipeline.target_frames == 554

    vc._check_reload_model_is_required_and_update()
    assert vc.vc_pipeline is first_pipeline

    slot.chunk_sec = 0.1
    vc._check_reload_model_is_required_and_update()
    second_pipeline = vc.vc_pipeline
    assert second_pipeline is not None and second_pipeline is not first_pipeline
    assert second_pipeline.target_frames == 514

    slot.chunk_sec = 0.5
    vc._check_reload_model_is_required_and_update()
    third_pipeline = vc.vc_pipeline
    assert third_pipeline is not None and third_pipeline is not second_pipeline
    assert third_pipeline.target_frames == 554

    conf.extra_frame_sec = 0.34
    vc._check_reload_model_is_required_and_update()
    fourth_pipeline = vc.vc_pipeline
    assert fourth_pipeline is not None and fourth_pipeline is not third_pipeline
    assert fourth_pipeline.target_frames == 88
    assert calculate_rvc_trim_plan(0.5, 0.34, max_formant_shift=0.0).enc_frames == 88

    # Same enc_frames (56) with different dec_frames must still trigger a rebuild.
    slot.chunk_sec = 0.08
    conf.extra_frame_sec = 0.44
    vc._check_reload_model_is_required_and_update()
    fifth_pipeline = vc.vc_pipeline
    assert fifth_pipeline is not None and fifth_pipeline is not fourth_pipeline
    assert fifth_pipeline.trim_plan.enc_frames == 56

    slot.chunk_sec = 0.12
    conf.extra_frame_sec = 0.40
    vc._check_reload_model_is_required_and_update()
    sixth_pipeline = vc.vc_pipeline
    assert sixth_pipeline is not None and sixth_pipeline is not fifth_pipeline
    assert sixth_pipeline.trim_plan.enc_frames == 56
    assert sixth_pipeline.trim_plan.dec_frames != fifth_pipeline.trim_plan.dec_frames

    vc._check_reload_model_is_required_and_update()
    assert vc.vc_pipeline is sixth_pipeline


def test_failed_shape_rebuild_does_not_silently_use_old_pipeline(
    configured_shape_vc: tuple[VoiceChanger, RVCSlotInfo],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vc, slot = configured_shape_vc
    conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
    slot.chunk_sec = 0.1
    monkeypatch.setattr(
        PipelineManager,
        "get_pipeline",
        staticmethod(lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("model load failed"))),
    )

    with pytest.raises(Exception, match="model load failed"):
        vc._check_reload_model_is_required_and_update()

    assert vc.vc_pipeline is not None
    assert vc.vc_pipeline.target_frames == 554
    assert conf.model_id == "model_1"
