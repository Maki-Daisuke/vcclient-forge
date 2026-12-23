from __future__ import annotations

import os
from typing import Any

import onnxruntime

MAX_CPU_INTRA_OP_THREADS = 8


def get_default_cpu_intra_op_num_threads() -> int:
    """Return default intra-op thread count for CPUExecutionProvider sessions.

    Capped at `MAX_CPU_INTRA_OP_THREADS` (`8`), where RVC's `batch=1` fine-grained operator
    parallelism saturates and client CPU single-L3 / P-core clusters peak.
    """
    return max(1, min(MAX_CPU_INTRA_OP_THREADS, (os.cpu_count() or 2) // 2))


def configure_cpu_session_options(
    so: onnxruntime.SessionOptions,
    *,
    allow_spinning: bool = False,
) -> None:
    """Configure SessionOptions tuned for CPU inference."""
    so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = get_default_cpu_intra_op_num_threads()
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")


def resolve_cpu_provider() -> tuple[list[str], list[dict[str, Any]]]:
    """Return default CPUExecutionProvider configuration."""
    return ["CPUExecutionProvider"], [{}]


__all__ = [
    "MAX_CPU_INTRA_OP_THREADS",
    "configure_cpu_session_options",
    "get_default_cpu_intra_op_num_threads",
    "resolve_cpu_provider",
]
