import numpy as np

from vcclient.logger import logger

_OUTPUT_POOL_SIZE = 8


class CrossfadeProcessor:
    crossfade_size: int = 0
    crossfade_offset: float = 0.0
    crossfade_end: float = 1.0
    np_prev_strength: np.ndarray = np.array([0], dtype=np.float32)
    np_cur_strength: np.ndarray = np.array([0], dtype=np.float32)
    prev_rest_buffer: np.ndarray = np.array([0], dtype=np.float32)
    _search_f32_buf: np.ndarray | None = None
    _sq_buf: np.ndarray | None = None
    _csum_buf: np.ndarray | None = None
    _nom_buf: np.ndarray | None = None
    _den_buf: np.ndarray | None = None
    _output_pool: tuple[np.ndarray, ...] | None = None
    _output_pool_idx: int = 0

    def _generate_strength(self, crossfade_size: int, crossfade_offset: float, crossfade_end: float) -> None:
        self.crossfade_size = crossfade_size
        self.crossfade_offset = crossfade_offset
        self.crossfade_end = crossfade_end

        if crossfade_size <= 0:
            self.np_prev_strength = np.array([], dtype=np.float32)
            self.np_cur_strength = np.array([], dtype=np.float32)
            self.prev_rest_buffer = np.array([], dtype=np.float32)
            return

        cf_offset = int(crossfade_size * crossfade_offset)
        cf_end = int(crossfade_size * crossfade_end)
        cf_range = cf_end - cf_offset

        if cf_range <= 0:
            self.np_prev_strength = np.zeros(crossfade_size, dtype=np.float32)
            self.np_cur_strength = np.ones(crossfade_size, dtype=np.float32)
            self.prev_rest_buffer = np.zeros(crossfade_size, dtype=np.float32)
            return

        percent = np.arange(cf_range) / cf_range
        np_prev_strength = np.cos(percent * 0.5 * np.pi) ** 2
        np_cur_strength = np.cos((1 - percent) * 0.5 * np.pi) ** 2

        self.np_prev_strength = np.concatenate(
            [np.ones(cf_offset), np_prev_strength, np.zeros(crossfade_size - cf_offset - len(np_prev_strength))]
        ).astype(np.float32)
        self.np_cur_strength = np.concatenate(
            [np.zeros(cf_offset), np_cur_strength, np.ones(crossfade_size - cf_offset - len(np_cur_strength))]
        ).astype(np.float32)

        logger.info(
            "Generated Strengths: for prev:%s, for cur:%s", self.np_prev_strength.shape, self.np_cur_strength.shape
        )
        self.prev_rest_buffer = np.zeros(crossfade_size, dtype=np.float32)

    def _acquire_output_buffer(self, size: int) -> np.ndarray:
        if self._output_pool is None or self._output_pool[0].shape[0] != size:
            self._output_pool = tuple(np.empty(size, dtype=np.float32) for _ in range(_OUTPUT_POOL_SIZE))
            self._output_pool_idx = 0
        idx = self._output_pool_idx
        self._output_pool_idx = (idx + 1) & (_OUTPUT_POOL_SIZE - 1)
        return self._output_pool[idx]

    def apply(
        self,
        audio_with_overlap_buffer: np.ndarray,
        output_audio_size: int,
        crossfade_size: int,
        crossfade_offset: float,
        crossfade_end: float,
        sola_search_frame: int,
    ) -> np.ndarray:
        if crossfade_size <= 0:
            self.crossfade_size = 0
            self.prev_rest_buffer = np.array([], dtype=np.float32)
            if output_audio_size <= 0:
                return np.empty(0, dtype=np.float32)
            result = self._acquire_output_buffer(output_audio_size)
            in_len = audio_with_overlap_buffer.shape[0]
            if in_len >= output_audio_size:
                np.copyto(result, audio_with_overlap_buffer[in_len - output_audio_size :], casting="unsafe")
                return result
            result.fill(0.0)
            if in_len > 0:
                np.copyto(result[output_audio_size - in_len :], audio_with_overlap_buffer, casting="unsafe")
            return result

        # Ensure crossfade_size never exceeds output_audio_size
        crossfade_size = min(crossfade_size, output_audio_size)

        if (
            self.crossfade_size != crossfade_size
            or self.crossfade_offset != crossfade_offset
            or self.crossfade_end != crossfade_end
        ):
            self._generate_strength(crossfade_size, crossfade_offset, crossfade_end)

        raw_region = audio_with_overlap_buffer[: crossfade_size + sola_search_frame]
        region_len = raw_region.shape[0]
        if raw_region.dtype == np.float32:
            search_f32 = raw_region
        else:
            if self._search_f32_buf is None or self._search_f32_buf.shape[0] < region_len:
                self._search_f32_buf = np.empty(region_len, dtype=np.float32)
            search_f32 = self._search_f32_buf[:region_len]
            np.copyto(search_f32, raw_region, casting="unsafe")

        cor_nom = np.correlate(search_f32, self.prev_rest_buffer, mode="valid")
        num_lags = cor_nom.shape[0]
        if self._sq_buf is None or self._sq_buf.shape[0] < region_len:
            self._sq_buf = np.empty(region_len, dtype=np.float64)
            self._csum_buf = np.empty(region_len + 1, dtype=np.float64)
        if self._den_buf is None or self._den_buf.shape[0] < num_lags:
            self._nom_buf = np.empty(num_lags, dtype=np.float64)
            self._den_buf = np.empty(num_lags, dtype=np.float64)
        assert self._csum_buf is not None and self._nom_buf is not None

        sq_view = self._sq_buf[:region_len]
        csum_view = self._csum_buf[: region_len + 1]
        nom_view = self._nom_buf[:num_lags]
        den_view = self._den_buf[:num_lags]

        csum_view[0] = 0.0
        np.copyto(sq_view, search_f32)
        sq_view *= sq_view
        np.cumsum(sq_view, out=csum_view[1:])
        np.subtract(csum_view[crossfade_size : crossfade_size + num_lags], csum_view[:num_lags], out=den_view)
        den_view += 0.001
        np.sqrt(den_view, out=den_view)
        np.copyto(nom_view, cor_nom)
        np.divide(nom_view, den_view, out=den_view)

        sola_offset = int(np.argmax(den_view))
        sola_end = sola_offset + output_audio_size

        selected = audio_with_overlap_buffer[sola_offset:sola_end]
        output_wav = self._acquire_output_buffer(selected.shape[0])
        np.copyto(output_wav, selected, casting="unsafe")

        self.prev_rest_buffer *= self.np_prev_strength
        output_wav[:crossfade_size] *= self.np_cur_strength
        output_wav[:crossfade_size] += self.prev_rest_buffer

        if sola_offset < sola_search_frame:
            offset = -1 * (sola_search_frame + crossfade_size - sola_offset)
            end = -1 * (sola_search_frame - sola_offset)
            np.copyto(self.prev_rest_buffer, audio_with_overlap_buffer[offset:end], casting="unsafe")
            return output_wav

        np.copyto(
            self.prev_rest_buffer,
            audio_with_overlap_buffer[audio_with_overlap_buffer.shape[0] - crossfade_size :],
            casting="unsafe",
        )
        return output_wav
