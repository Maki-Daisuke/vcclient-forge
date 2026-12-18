from __future__ import annotations

import numpy as np
import samplerate as sr

MIN_INPUT_PITCH_SHIFT = -12
MAX_INPUT_PITCH_SHIFT = 12

_OVERLAP_SEC = 0.008
_SEEK_SEC = 0.013
_BASE_HOP_SEC = 0.010
_MIN_SAMPLES = 16
_TARGET_COARSE_SR = 12000
_SILENCE_ENERGY_THRESHOLD = 1e-10
_ENERGY_EPS = 1e-8
_MAX_ZERO_OUT_ITERS = 32


class InputPitchShifter:
    """Streaming time-domain WSOLA + resampling pitch shifter (shifts pitch & formants together)."""

    def __init__(self) -> None:
        self._sample_rate: int | None = None
        self._ov = 0
        self._seek = 0
        self._base_hop = 0
        self._decim = 1
        self._fade_in = np.empty(0, dtype=np.float32)
        self._fade_out = np.empty(0, dtype=np.float32)
        self._ones_ov = np.empty(0, dtype=np.float32)
        self._ones_ref_d = np.empty(0, dtype=np.float32)
        self._max_L = 0
        self._lookahead = 0
        self._in_storage = np.empty(0, dtype=np.float32)
        self._in_start = 0
        self._in_end = 0
        self._in_buf = np.empty(0, dtype=np.float32)
        self._nominal_in = 0
        self._prev_tail = np.empty(0, dtype=np.float32)
        self._grain_buf = np.empty(0, dtype=np.float32)
        self._blend_buf = np.empty(0, dtype=np.float32)
        self._blend_tmp = np.empty(0, dtype=np.float32)
        self._out_fifo = np.empty(0, dtype=np.float32)
        self._resampler: sr.Resampler | None = None

    def _configure(self, sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self._sample_rate = sample_rate
        self._ov = max(_MIN_SAMPLES, int(round(_OVERLAP_SEC * sample_rate)))
        self._seek = max(_MIN_SAMPLES, int(round(_SEEK_SEC * sample_rate)))
        self._base_hop = max(_MIN_SAMPLES, int(round(_BASE_HOP_SEC * sample_rate)))
        self._decim = max(1, sample_rate // _TARGET_COARSE_SR)

        t = np.linspace(0.0, np.pi, self._ov, endpoint=False, dtype=np.float32)
        self._fade_in = (0.5 * (1.0 - np.cos(t))).astype(np.float32)
        self._fade_out = (1.0 - self._fade_in).astype(np.float32)
        self._ones_ov = np.ones(self._ov, dtype=np.float32)

        self._max_L = self._base_hop + self._ov
        self._lookahead = self._max_L + 2
        init_len = self._seek + self._lookahead
        self._in_storage = np.zeros(max(65536, init_len * 4), dtype=np.float32)
        self._in_start = 0
        self._in_end = init_len
        self._in_buf = self._in_storage[:init_len]
        self._nominal_in = self._seek
        self._prev_tail = np.zeros(self._ov, dtype=np.float32)
        self._grain_buf = np.empty(self._max_L, dtype=np.float32)
        self._blend_buf = np.empty(self._ov, dtype=np.float32)
        self._blend_tmp = np.empty(self._ov, dtype=np.float32)
        self._ones_ref_d = np.ones(len(self._prev_tail[:: self._decim]), dtype=np.float32)
        self._out_fifo = np.empty(0, dtype=np.float32)
        self._resampler = sr.Resampler("sinc_fastest", channels=1)

    def reset(self) -> None:
        """Clear internal streaming buffers and resampler state."""
        self._sample_rate = None
        self._in_start = 0
        self._in_end = 0
        self._in_buf = np.empty(0, dtype=np.float32)
        self._nominal_in = 0
        self._prev_tail = np.empty(0, dtype=np.float32)
        self._out_fifo = np.empty(0, dtype=np.float32)
        self._resampler = None

    def _grain_hop(self, ratio: float) -> int:
        if ratio >= 1.0:
            return self._base_hop
        return max(_MIN_SAMPLES, int(round(self._base_hop * ratio)))

    def process(self, waveform: np.ndarray, sample_rate: int, semitones: int) -> np.ndarray:
        """Pitch-shift a mono waveform chunk by `semitones` while preserving chunk length."""
        if waveform.ndim != 1:
            raise ValueError(f"waveform must be 1D, got shape {waveform.shape}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if not (MIN_INPUT_PITCH_SHIFT <= semitones <= MAX_INPUT_PITCH_SHIFT):
            raise ValueError(
                f"semitones must be between {MIN_INPUT_PITCH_SHIFT} and {MAX_INPUT_PITCH_SHIFT}, got {semitones}"
            )

        n = waveform.shape[0]
        if n == 0 or semitones == 0:
            return waveform.astype(np.float32, copy=False)

        if self._sample_rate != sample_rate or self._resampler is None:
            self._configure(sample_rate)

        resampler = self._resampler
        assert resampler is not None

        active_len = self._in_end - self._in_start
        if self._in_end + n > self._in_storage.shape[0]:
            if active_len + n <= self._in_storage.shape[0]:
                if active_len > 0:
                    self._in_storage[:active_len] = self._in_storage[self._in_start : self._in_end]
            else:
                new_cap = max(self._in_storage.shape[0] * 2, (active_len + n) * 2)
                new_storage = np.empty(new_cap, dtype=np.float32)
                if active_len > 0:
                    new_storage[:active_len] = self._in_storage[self._in_start : self._in_end]
                self._in_storage = new_storage
            self._in_start = 0
            self._in_end = active_len
        np.copyto(self._in_storage[self._in_end : self._in_end + n], waveform, casting="unsafe")
        self._in_end += n
        self._in_buf = self._in_storage[self._in_start : self._in_end]

        ratio = float(2.0 ** (semitones / 12.0))
        hop_s = self._grain_hop(ratio)
        grain_len = hop_s + self._ov
        inv_ratio = 1.0 / ratio
        ov = self._ov
        seek = self._seek
        decim = self._decim

        chunks: list[np.ndarray] = []
        available = self._out_fifo.shape[0]
        if available > 0:
            chunks.append(self._out_fifo)

        zero_out_iters = 0
        while available < n:
            base = self._nominal_in
            if base + grain_len > self._in_buf.shape[0]:
                break

            search_start = max(0, base - seek)
            search_span = base - search_start
            if search_span > 0 and float(np.dot(self._prev_tail, self._prev_tail)) > _SILENCE_ENERGY_THRESHOLD:
                cand = self._in_buf[search_start : base + ov]
                cand_d = cand[::decim]
                ref_d = self._prev_tail[::decim]
                corr = np.correlate(cand_d, ref_d, mode="valid")
                energy = np.sqrt(np.correlate(cand_d * cand_d, self._ones_ref_d, mode="valid") + _ENERGY_EPS)
                coarse = int(np.argmax(corr / energy)) * decim
                lo = max(0, coarse - decim)
                hi = min(search_span, coarse + decim)
                if hi > lo:
                    fine_cand = cand[lo : hi + ov]
                    fcorr = np.correlate(fine_cand, self._prev_tail, mode="valid")
                    fenergy = np.sqrt(np.correlate(fine_cand * fine_cand, self._ones_ov, mode="valid") + _ENERGY_EPS)
                    best = lo + int(np.argmax(fcorr / fenergy))
                else:
                    best = lo
                pos = search_start + best
            else:
                pos = base

            grain = self._in_buf[pos : pos + grain_len]
            out_grain = self._grain_buf[:hop_s]
            np.multiply(self._prev_tail, self._fade_out, out=self._blend_buf)
            np.multiply(grain[:ov], self._fade_in, out=self._blend_tmp)
            self._blend_buf += self._blend_tmp
            if hop_s >= ov:
                out_grain[:ov] = self._blend_buf
                out_grain[ov:] = grain[ov:hop_s]
                np.copyto(self._prev_tail, grain[hop_s:grain_len])
            else:
                out_grain[:] = self._blend_buf[:hop_s]
                rem = ov - hop_s
                self._prev_tail[:rem] = self._blend_buf[hop_s:]
                self._prev_tail[rem:] = grain[ov:grain_len]

            resampled = np.asarray(resampler.process(out_grain, inv_ratio), dtype=np.float32)
            m = resampled.shape[0]
            if m > 0:
                zero_out_iters = 0
                self._nominal_in += m
                chunks.append(resampled)
                available += m
            else:
                zero_out_iters += 1
                if zero_out_iters >= _MAX_ZERO_OUT_ITERS:
                    break

        trim = max(0, self._nominal_in - seek)
        if trim > 0:
            self._in_start += trim
            self._in_buf = self._in_storage[self._in_start : self._in_end]
            self._nominal_in -= trim

        if not chunks:
            self._out_fifo = np.empty(0, dtype=np.float32)
            return np.zeros(n, dtype=np.float32)

        merged = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        if merged.shape[0] >= n:
            out = merged[:n]
            self._out_fifo = merged[n:]
            return out

        out = np.zeros(n, dtype=np.float32)
        out[-merged.shape[0] :] = merged
        self._out_fifo = np.empty(0, dtype=np.float32)
        return out
