from __future__ import annotations

import numpy as np
import pytest

from vcclient.exception import ERROR_CODE_PIPELINE_IS_NOT_INITIALIZED, VCClientError
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger


def test_convert_chunk_bulk_reports_missing_pipeline(voice_changer: VoiceChanger) -> None:
    voice_changer.input_sample_rate = 48000
    voice_changer.vc_pipeline = None
    voice_changer.vc_info.bulk_process_start_flag = True

    with pytest.raises(VCClientError) as exc_info:
        voice_changer.convert_chunk_bulk(np.ones(480, dtype=np.float32))

    assert exc_info.value.info.code == ERROR_CODE_PIPELINE_IS_NOT_INITIALIZED


def test_stop_convert_chunk_bulk_without_worker_thread(voice_changer: VoiceChanger) -> None:
    voice_changer.vc_info.bulk_process_start_flag = True
    voice_changer.bulk_process = None
    voice_changer.convert_chunk_bulk_queue_in.put(np.ones(480, dtype=np.float32))

    voice_changer.stop_convert_chunk_bulk()

    assert voice_changer.vc_info.bulk_process_start_flag is False
    assert voice_changer.convert_chunk_bulk_queue_in.empty()
