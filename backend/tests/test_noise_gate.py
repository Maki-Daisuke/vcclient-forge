from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import MinimalRvcOnnxModels
from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
from vcclient.voice_changer.session_manager.data_types import SessionSnapshot
from vcclient.voice_changer.voice_change_manager.noise_gate import (
    evaluate_chunk_noise_gate,
    has_noise_gate_onset,
    update_noise_gate_state,
)
from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline


@pytest.mark.parametrize(
    ("steps", "threshold_db", "expected_states"),
    [
        # Threshold <= -100 dB disables the gate and resets accumulated below-threshold count.
        (
            [(-120.0, 1600)],
            -100.0,
            [(True, 0)],
        ),
        # OBS-style 5 dB hysteresis + 200 ms (3200 samples @ 16 kHz) hold before closing.
        (
            [
                (-50.0, 4000),  # closed -> stays closed
                (-42.0, 4000),  # closed in hysteresis band [-45, -40) -> stays closed
                (-35.0, 4000),  # >= -40 dB -> opens
                (-42.0, 4000),  # open in hysteresis band -> stays open, 0 below samples
                (-48.0, 4000),  # < -45 dB -> held open (below=4000 >= 3200 on next check)
                (-48.0, 4000),  # hold exceeded -> closes
            ],
            -40.0,
            [
                (False, 0),
                (False, 0),
                (True, 0),
                (True, 0),
                (True, 4000),
                (False, 0),
            ],
        ),
        # Recovery into hysteresis band resets hold timer; requires full 200 ms below close threshold afterward.
        (
            [
                (-40.0, 1600),  # open
                (-50.0, 1600),  # below=1600
                (-42.0, 1600),  # recovers -> below=0
                (-50.0, 1600),  # below=1600 (held)
                (-50.0, 1600),  # below=3200 (held)
                (-50.0, 1600),  # closes
                (-42.0, 1600),  # still closed in hysteresis band
                (-40.0, 1600),  # reopens at threshold
            ],
            -40.0,
            [
                (True, 0),
                (True, 1600),
                (True, 0),
                (True, 1600),
                (True, 3200),
                (False, 0),
                (False, 0),
                (True, 0),
            ],
        ),
    ],
)
def test_update_noise_gate_state_transitions(
    steps: list[tuple[float, int]],
    threshold_db: float,
    expected_states: list[tuple[bool, int]],
) -> None:
    is_open = False
    below_samples = 0
    observed: list[tuple[bool, int]] = []
    for vol_db, sample_count in steps:
        is_open, below_samples = update_noise_gate_state(
            vol_db,
            threshold_db,
            sample_count,
            16000,
            is_gate_open=is_open,
            below_threshold_samples=below_samples,
        )
        observed.append((is_open, below_samples))
    assert observed == expected_states


def test_disabling_noise_gate_resets_accumulated_hold_samples() -> None:
    is_open, below = update_noise_gate_state(-50.0, -40.0, 1600, 16000, is_gate_open=True, below_threshold_samples=0)
    assert (is_open, below) == (True, 1600)
    is_open, below = update_noise_gate_state(
        -100.0, -100.0, 1600, 16000, is_gate_open=is_open, below_threshold_samples=below
    )
    assert (is_open, below) == (True, 0)


@pytest.mark.parametrize(("size", "burst_start"), [(1600, 160), (1600, 1440), (1664, 1504)])
def test_short_onset_window_reopens_closed_gate(size: int, burst_start: int) -> None:
    background = np.full(size, 0.001, dtype=np.float32)
    assert has_noise_gate_onset(background, -35.0, 16000) is False
    is_open, _ = evaluate_chunk_noise_gate(background, -35.0, 16000, is_gate_open=False, below_threshold_samples=0)
    assert is_open is False

    burst = background.copy()
    burst[burst_start : burst_start + 160] = 0.02
    assert has_noise_gate_onset(burst, -35.0, 16000) is True
    is_open, below = evaluate_chunk_noise_gate(burst, -35.0, 16000, is_gate_open=False, below_threshold_samples=800)
    assert (is_open, below) == (True, 0)


def test_real_rvc_pipeline_applies_noise_gate_hold_and_onset_reopen(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
) -> None:
    slot_info = RVCSlotInfo(
        slot_index=0,
        model_id="gate-test",
        voice_changer_type="RVC",
        inferencer_type="onnxRVCNono",
        model_file=synthetic_rvc_modules.rvc_nof0_768,
        is_f0=False,
        sample_rate=16000,
        emb_channels=768,
        chunk_sec=0.25,
    )
    snapshot = SessionSnapshot(model_id="gate-test", chunk_sec=0.25, extra_frame_sec=0.1, noise_gate=-35.0)
    pipeline = RVCPipeline(slot_info, device=0, extra_frame_sec=0.1, snapshot_getter=lambda: snapshot)

    silent = np.zeros(4000, dtype=np.float32)
    pipeline.run(silent, real_crossfade_sec=0.0)
    assert pipeline.is_gate_open is True  # held open for 200 ms

    closed_out = pipeline.run(silent, real_crossfade_sec=0.0)
    assert pipeline.is_gate_open is False
    assert not np.any(closed_out)

    onset = np.full(1664, 0.001, dtype=np.float32)
    onset[1504:1664] = 0.05
    reopened_out = pipeline.run(onset, real_crossfade_sec=0.03)
    assert pipeline.is_gate_open is True
    assert float(np.max(np.abs(reopened_out))) > 0.0
