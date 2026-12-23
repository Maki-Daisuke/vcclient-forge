from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnxruntime as ort

_DEFAULT_MAX_CACHED_SHAPES = 4
_TRT_RTX_EP_NAME = "NvTensorRTRTXExecutionProvider"
type _InputSpec = tuple[str, tuple[int, ...], np.dtype[Any]]
type _ShapeKey = tuple[str, tuple[_InputSpec, ...]]


@dataclass(slots=True)
class _DoubleBufferedBinding:
    bindings: tuple[Any, Any]
    ort_values: tuple[ort.OrtValue, ort.OrtValue]
    buffers: tuple[np.ndarray, np.ndarray]
    next_slot: int = 0
    gpu_binding: Any | None = None
    gpu_inputs: dict[str, ort.OrtValue] | None = None
    gpu_output: ort.OrtValue | None = None
    memcpy_d2h: Callable[[int, int, int], None] | None = None


class OrtSingleOutputRunner:
    """Reusable double-buffered IOBinding runner for single-output ONNX sessions across all EPs.

    On the first invocation for a `(output_name, input_shapes_and_dtypes)` key (typically during
    `RVCPipeline.warmup()`), executes `session.run()` once to resolve the concrete output tensor
    shape and dtype, then binds two pre-allocated host NumPy `OrtValue` output buffers (or, on
    `NvTensorRTRTXExecutionProvider` when the `"cuda"` allocator is available, pre-bound `"cuda"`
    `OrtValue` inputs/output copied into the double-buffered host arrays via `cudart` D2H).
    Subsequent steady-state invocations reuse those bindings without per-chunk output allocations.
    """

    def __init__(self, max_cached_shapes: int = _DEFAULT_MAX_CACHED_SHAPES, *, device_index: int = 0) -> None:
        assert max_cached_shapes >= 1, f"max_cached_shapes must be >= 1, got {max_cached_shapes}"
        self._max_cached_shapes = max_cached_shapes
        self._device_index = device_index
        self._bound_session_id: int | None = None
        self._cache: OrderedDict[_ShapeKey, _DoubleBufferedBinding] = OrderedDict()
        self._mru_output_name: str | None = None
        self._mru_specs: tuple[_InputSpec, ...] | None = None
        self._mru_entry: _DoubleBufferedBinding | None = None

    @property
    def cached_shape_count(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        """Clear cached IOBinding instances and output buffers."""
        self._cache.clear()
        self._bound_session_id = None
        self._mru_output_name = None
        self._mru_specs = None
        self._mru_entry = None

    def _run_cached_entry(
        self,
        session: Any,
        entry: _DoubleBufferedBinding,
        contiguous_inputs: dict[str, np.ndarray],
    ) -> np.ndarray:
        slot = entry.next_slot
        entry.next_slot = slot ^ 1
        out_buf = entry.buffers[slot]
        if entry.gpu_binding is not None and entry.gpu_inputs is not None and entry.gpu_output is not None:
            for name, gpu_val in entry.gpu_inputs.items():
                gpu_val.update_inplace(contiguous_inputs[name])
            session.run_with_iobinding(entry.gpu_binding)
            entry.gpu_binding.synchronize_outputs()
            if entry.memcpy_d2h is not None:
                entry.memcpy_d2h(int(out_buf.ctypes.data), int(entry.gpu_output.data_ptr()), int(out_buf.nbytes))
            else:
                np.copyto(out_buf, entry.gpu_output.numpy())
            return out_buf

        io = entry.bindings[slot]
        io.clear_binding_inputs()
        for name, arr in contiguous_inputs.items():
            io.bind_cpu_input(name, arr)
        session.run_with_iobinding(io)
        io.synchronize_outputs()
        return out_buf

    def run(
        self,
        session: Any,
        output_name: str,
        inputs: dict[str, np.ndarray],
    ) -> np.ndarray:
        sess_id = id(session)
        if self._bound_session_id != sess_id:
            self.clear()
            self._bound_session_id = sess_id

        if (
            self._mru_entry is not None
            and self._mru_specs is not None
            and self._mru_output_name == output_name
            and len(inputs) == len(self._mru_specs)
        ):
            for spec_name, spec_shape, spec_dtype in self._mru_specs:
                arr = inputs.get(spec_name)
                if arr is None or arr.shape != spec_shape or arr.dtype != spec_dtype or not arr.flags.c_contiguous:
                    break
            else:
                return self._run_cached_entry(session, self._mru_entry, inputs)

        contiguous_inputs = inputs
        for arr in inputs.values():
            if not arr.flags.c_contiguous:
                contiguous_inputs = {
                    name: (val if val.flags.c_contiguous else np.ascontiguousarray(val)) for name, val in inputs.items()
                }
                break

        specs: tuple[_InputSpec, ...] = tuple([(name, arr.shape, arr.dtype) for name, arr in contiguous_inputs.items()])
        key: _ShapeKey = (output_name, specs)

        if (entry := self._cache.get(key)) is not None:
            self._cache.move_to_end(key)
            self._mru_output_name = output_name
            self._mru_specs = specs
            self._mru_entry = entry
            return self._run_cached_entry(session, entry, contiguous_inputs)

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

        gpu_binding: Any | None = None
        gpu_inputs: dict[str, ort.OrtValue] | None = None
        gpu_output: ort.OrtValue | None = None
        memcpy_d2h: Callable[[int, int, int], None] | None = None
        if (
            hasattr(session, "get_providers")
            and _TRT_RTX_EP_NAME in (session.get_providers() or [])
            and raw_out.size > 0
            and all(arr.size > 0 for arr in contiguous_inputs.values())
        ):
            try:
                from .providers.cuda import get_cudart_memcpy_d2h

                gpu_inputs = {
                    name: ort.OrtValue.ortvalue_from_shape_and_type(
                        list(arr.shape), arr.dtype.type, "cuda", self._device_index
                    )
                    for name, arr in contiguous_inputs.items()
                }
                gpu_output = ort.OrtValue.ortvalue_from_shape_and_type(
                    list(raw_out.shape), raw_out.dtype.type, "cuda", self._device_index
                )
                gpu_io = session.io_binding()
                for name, gpu_val in gpu_inputs.items():
                    gpu_io.bind_ortvalue_input(name, gpu_val)
                gpu_io.bind_ortvalue_output(output_name, gpu_output)
                gpu_binding = gpu_io
                memcpy_d2h = get_cudart_memcpy_d2h()
            except Exception:
                gpu_binding = None
                gpu_inputs = None
                gpu_output = None
                memcpy_d2h = None

        if len(self._cache) >= self._max_cached_shapes:
            self._cache.popitem(last=False)
        entry = _DoubleBufferedBinding(
            bindings=(io0, io1),
            ort_values=(ov0, ov1),
            buffers=(buf0, buf1),
            next_slot=1,
            gpu_binding=gpu_binding,
            gpu_inputs=gpu_inputs,
            gpu_output=gpu_output,
            memcpy_d2h=memcpy_d2h,
        )
        self._cache[key] = entry
        self._mru_output_name = output_name
        self._mru_specs = specs
        self._mru_entry = entry
        return buf0


__all__ = ["OrtSingleOutputRunner"]
