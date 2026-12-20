from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from vcclient.logger import logger

_BUTTERWORTH_ORDER = 5
_SECTIONS_PER_STAGE = (_BUTTERWORTH_ORDER + 1) // 2  # 3 biquad sections for 5th-order high/low
_ZERO_ZI_STAGE: np.ndarray = np.zeros((_SECTIONS_PER_STAGE, 2), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class _SosFilterCoeffs:
    key: tuple[int, float, float]
    high_key: tuple[int, float]
    low_key: tuple[int, float]
    sos_high: np.ndarray | None
    zi_high_unit: np.ndarray | None
    sos_low: np.ndarray | None
    zi_low_unit: np.ndarray | None
    sos_band: np.ndarray | None


def _build_sos_filter_coeffs(
    input_sample_rate: int,
    high_cutoff: float,
    low_cutoff: float,
) -> _SosFilterCoeffs:
    if input_sample_rate <= 0:
        raise ValueError(f"input_sample_rate must be positive, got {input_sample_rate}")
    nyquist = input_sample_rate / 2.0
    high_hz = float(high_cutoff)
    raw_low_hz = float(low_cutoff)
    clamped_low_hz = min(raw_low_hz, nyquist * 0.9)

    sos_high: np.ndarray | None = None
    zi_high_unit: np.ndarray | None = None
    if 0.0 < high_hz < nyquist:
        sos_h_f64 = signal.butter(N=_BUTTERWORTH_ORDER, Wn=high_hz, btype="high", fs=input_sample_rate, output="sos")
        zi_h_f64 = signal.sosfilt_zi(sos_h_f64)
        sos_high = np.ascontiguousarray(sos_h_f64, dtype=np.float32)
        zi_high_unit = np.ascontiguousarray(zi_h_f64, dtype=np.float32)

    sos_low: np.ndarray | None = None
    zi_low_unit: np.ndarray | None = None
    if 0.0 < clamped_low_hz < nyquist:
        sos_l_f64 = signal.butter(
            N=_BUTTERWORTH_ORDER,
            Wn=clamped_low_hz,
            btype="low",
            fs=input_sample_rate,
            output="sos",
        )
        zi_l_f64 = signal.sosfilt_zi(sos_l_f64)
        sos_low = np.ascontiguousarray(sos_l_f64, dtype=np.float32)
        zi_low_unit = np.ascontiguousarray(zi_l_f64, dtype=np.float32)

    sos_band: np.ndarray | None = None
    if sos_high is not None and sos_low is not None:
        sos_band = np.ascontiguousarray(np.vstack((sos_high, sos_low)), dtype=np.float32)

    return _SosFilterCoeffs(
        key=(input_sample_rate, high_hz, raw_low_hz),
        high_key=(input_sample_rate, high_hz),
        low_key=(input_sample_rate, clamped_low_hz),
        sos_high=sos_high,
        zi_high_unit=zi_high_unit,
        sos_low=sos_low,
        zi_low_unit=zi_low_unit,
        sos_band=sos_band,
    )


class InputFilterProcessor:
    """Stateful causal float32 Butterworth HPF/LPF input filter using second-order sections (`sosfilt`).

    Maintains independent per-stage biquad delay states (`_zi_high`, `_zi_low`) across streaming chunks
    to avoid chunk-boundary discontinuities while executing combined HPF + LPF in a single `sosfilt` pass.
    `prepare_coefficients()` only replaces an immutable `_SosFilterCoeffs` reference so control-plane
    snapshot updates never race with the audio worker thread's delay-line state.
    """

    def __init__(self) -> None:
        self._coeffs: _SosFilterCoeffs | None = None
        self._zi_high: np.ndarray | None = None
        self._zi_high_key: tuple[int, float] | None = None
        self._zi_low: np.ndarray | None = None
        self._zi_low_key: tuple[int, float] | None = None
        self._zi_band_scratch: np.ndarray = np.empty((_SECTIONS_PER_STAGE * 2, 2), dtype=np.float32)

    def reset(self) -> None:
        """Reset streaming biquad delay states while keeping cached SOS coefficients."""
        self._zi_high = None
        self._zi_high_key = None
        self._zi_low = None
        self._zi_low_key = None

    def prepare_coefficients(
        self,
        input_sample_rate: int,
        high_cutoff: float,
        low_cutoff: float,
    ) -> _SosFilterCoeffs:
        key = (input_sample_rate, float(high_cutoff), float(low_cutoff))
        coeffs = self._coeffs
        if coeffs is not None and coeffs.key == key:
            return coeffs
        coeffs = _build_sos_filter_coeffs(input_sample_rate, high_cutoff, low_cutoff)
        self._coeffs = coeffs
        return coeffs

    def process(
        self,
        waveform: np.ndarray,
        *,
        input_sample_rate: int,
        enable_high_pass: bool,
        high_cutoff: float,
        enable_low_pass: bool,
        low_cutoff: float,
    ) -> np.ndarray:
        if not enable_high_pass and not enable_low_pass:
            if self._zi_high is not None or self._zi_low is not None:
                self.reset()
            return waveform

        if waveform.size == 0:
            return waveform if waveform.dtype == np.float32 else np.asarray(waveform, dtype=np.float32)

        try:
            x = waveform if waveform.dtype == np.float32 else np.asarray(waveform, dtype=np.float32)
            coeffs = self.prepare_coefficients(input_sample_rate, high_cutoff, low_cutoff)

            if enable_high_pass and enable_low_pass:
                if coeffs.sos_band is None or coeffs.zi_high_unit is None or coeffs.zi_low_unit is None:
                    raise ValueError(
                        f"Filter cutoffs ({high_cutoff}, {low_cutoff}) out of range for fs={input_sample_rate}"
                    )
                if self._zi_high is None or self._zi_high_key != coeffs.high_key:
                    zi_h = coeffs.zi_high_unit * x[0]
                else:
                    zi_h = self._zi_high
                if self._zi_low is None or self._zi_low_key != coeffs.low_key:
                    zi_l = _ZERO_ZI_STAGE
                else:
                    zi_l = self._zi_low

                self._zi_band_scratch[:_SECTIONS_PER_STAGE] = zi_h
                self._zi_band_scratch[_SECTIONS_PER_STAGE:] = zi_l
                filtered, zf = signal.sosfilt(coeffs.sos_band, x, zi=self._zi_band_scratch)
                self._zi_high = zf[:_SECTIONS_PER_STAGE]
                self._zi_high_key = coeffs.high_key
                self._zi_low = zf[_SECTIONS_PER_STAGE:]
                self._zi_low_key = coeffs.low_key
                return filtered

            if enable_high_pass:
                if coeffs.sos_high is None or coeffs.zi_high_unit is None:
                    raise ValueError(f"High-pass cutoff {high_cutoff} out of range for fs={input_sample_rate}")
                self._zi_low = None
                self._zi_low_key = None
                if self._zi_high is None or self._zi_high_key != coeffs.high_key:
                    zi_h = coeffs.zi_high_unit * x[0]
                else:
                    zi_h = self._zi_high
                filtered, zf = signal.sosfilt(coeffs.sos_high, x, zi=zi_h)
                self._zi_high = zf
                self._zi_high_key = coeffs.high_key
                return filtered

            if coeffs.sos_low is None or coeffs.zi_low_unit is None:
                raise ValueError(f"Low-pass cutoff {low_cutoff} out of range for fs={input_sample_rate}")
            self._zi_high = None
            self._zi_high_key = None
            if self._zi_low is None or self._zi_low_key != coeffs.low_key:
                zi_l = coeffs.zi_low_unit * x[0]
            else:
                zi_l = self._zi_low
            filtered, zf = signal.sosfilt(coeffs.sos_low, x, zi=zi_l)
            self._zi_low = zf
            self._zi_low_key = coeffs.low_key
            return filtered
        except Exception as e:
            logger.warning("Failed to filter_in(ignored): %s", e)
            return waveform
