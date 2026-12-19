from __future__ import annotations

import math

import numpy as np

NOISE_GATE_HOLD_SEC = 0.2
NOISE_GATE_ATTACK_WINDOW_SEC = 0.01


def update_noise_gate_state(
    vol_db: float,
    threshold_db: float,
    sample_count: int,
    sample_rate: int,
    *,
    is_gate_open: bool,
    below_threshold_samples: int,
) -> tuple[bool, int]:
    """Update OBS-style hysteresis gate state and return `(is_open, below_threshold_samples)`."""
    if threshold_db <= -100.0:
        return (True, 0)
    if not is_gate_open:
        if vol_db >= threshold_db:
            return (True, 0)
        return (False, below_threshold_samples)
    if vol_db < threshold_db - 5.0:
        hold_samples = round(NOISE_GATE_HOLD_SEC * sample_rate)
        if below_threshold_samples >= hold_samples:
            return (False, 0)
        return (True, below_threshold_samples + sample_count)
    return (True, 0)


def has_noise_gate_onset(samples: np.ndarray, threshold_db: float, sample_rate: int) -> bool:
    """Check short RMS windows so a new onset reopens a closed gate immediately."""
    if threshold_db <= -100.0:
        return True
    if samples.size == 0:
        return False
    window = max(1, round(NOISE_GATE_ATTACK_WINDOW_SEC * sample_rate))
    full_size = samples.size // window * window
    threshold_power = 10.0 ** (threshold_db / 10.0)
    if full_size:
        blocks = samples[:full_size].reshape(-1, window)
        if bool(np.any(np.einsum("ij,ij->i", blocks, blocks) >= threshold_power * window)):
            return True
    if full_size < samples.size:
        # Overlap the last window so a short remainder cannot trigger on a single sample.
        tail = samples[-window:]
        return float(np.dot(tail, tail)) >= threshold_power * tail.shape[0]
    return False


def evaluate_chunk_noise_gate(
    samples: np.ndarray,
    threshold_db: float,
    sample_rate: int,
    *,
    is_gate_open: bool,
    below_threshold_samples: int,
) -> tuple[bool, int]:
    """Evaluate OBS-style noise gate state for a 1D float chunk and return `(is_open, below_samples)`."""
    vol = math.sqrt(float(np.dot(samples, samples)) / samples.size) if samples.size > 0 else 0.0
    vol_db = -np.inf if vol < 1e-06 else 20.0 * math.log10(vol)
    next_open, next_below = update_noise_gate_state(
        vol_db,
        threshold_db,
        samples.shape[0],
        sample_rate,
        is_gate_open=is_gate_open,
        below_threshold_samples=below_threshold_samples,
    )
    if not next_open and has_noise_gate_onset(samples, threshold_db, sample_rate):
        return (True, 0)
    return (next_open, next_below)
