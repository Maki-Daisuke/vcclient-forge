from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnxruntime as ort

_DEFAULT_MAX_CACHED_SHAPES = 4
type _InputSpec = tuple[str, tuple[int, ...], np.dtype[Any]]
type _ShapeKey = tuple[str, tuple[_InputSpec, ...]]


@dataclass(slots=True)
class _DoubleBufferedBinding:
    bindings: tuple[Any, Any]
    ort_values: tuple[ort.OrtValue, ort.OrtValue]
    buffers: tuple[np.ndarray, np.ndarray]
    next_slot: int = 0


class OrtSingleOutputRunner:
    """Reusable double-buffered IOBinding runner for single-output ONNX sessions across all EPs.

    On the first invocation for a `(output_name, input_shapes_and_dtypes)` key (typically during
    `RVCPipeline.warmup()`), executes `session.run()` once to resolve the concrete output tensor
    shape and dtype, then binds two pre-allocated host NumPy `OrtValue` output buffers.
    Subsequent steady-state invocations clear previous input bindings, bind C-contiguous CPU
    inputs via `bind_cpu_input`, execute `run_with_iobinding`, and call `synchronize_outputs()`
    so asynchronous GPU/NPU execution providers complete device-to-host transfers before Python
    reads the pre-allocated output array—eliminating per-chunk output array allocations.
    """

    def __init__(self, max_cached_shapes: int = _DEFAULT_MAX_CACHED_SHAPES) -> None:
        assert max_cached_shapes >= 1, f"max_cached_shapes must be >= 1, got {max_cached_shapes}"
        self._max_cached_shapes = max_cached_shapes
        self._bound_session_id: int | None = None
        self._cache: OrderedDict[_ShapeKey, _DoubleBufferedBinding] = OrderedDict()

    @property
    def cached_shape_count(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        """Clear cached IOBinding instances and output buffers."""
        self._cache.clear()
        self._bound_session_id = None

    def run(
        self,
        session: Any,
        output_name: str,
        inputs: dict[str, np.ndarray],
    ) -> np.ndarray:
        sess_id = id(session)
        if self._bound_session_id != sess_id:
            self._cache.clear()
            self._bound_session_id = sess_id

        if all(arr.flags.c_contiguous for arr in inputs.values()):
            contiguous_inputs = inputs
        else:
            contiguous_inputs = {
                name: (arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)) for name, arr in inputs.items()
            }

        key: _ShapeKey = (
            output_name,
            tuple((name, arr.shape, arr.dtype) for name, arr in contiguous_inputs.items()),
        )

        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
            slot = entry.next_slot
            entry.next_slot = slot ^ 1
            io = entry.bindings[slot]
            out_buf = entry.buffers[slot]
            io.clear_binding_inputs()
            for name, arr in contiguous_inputs.items():
                io.bind_cpu_input(name, arr)
            session.run_with_iobinding(io)
            io.synchronize_outputs()
            return out_buf

        raw_out = np.asarray(session.run([output_name], contiguous_inputs)[0])
        buf0 = np.empty(raw_out.shape, dtype=raw_out.dtype)
        buf1 = np.empty(raw_out.shape, dtype=raw_out.dtype)
        np.copyto(buf0, raw_out)

        ov0 = ort.OrtValue.ortvalue_from_numpy(buf0)
        ov1 = ort.OrtValue.ortvalue_from_numpy(buf1)
        io0 = session.io_binding()
        io1 = session.io_binding()
        io0.bind_ortvalue_output(output_name, ov0)
        io1.bind_ortvalue_output(output_name, ov1)

        if len(self._cache) >= self._max_cached_shapes:
            self._cache.popitem(last=False)
        self._cache[key] = _DoubleBufferedBinding(
            bindings=(io0, io1),
            ort_values=(ov0, ov1),
            buffers=(buf0, buf1),
            next_slot=1,
        )
        return buf0


__all__ = ["OrtSingleOutputRunner"]
